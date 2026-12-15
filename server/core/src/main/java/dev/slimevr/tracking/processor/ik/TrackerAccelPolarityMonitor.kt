package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.udp.UDPDevice
import io.eiren.util.logging.LogManager
import kotlin.math.*

/**
 * Runtime 50 Hz, zero-allocation, yaw-invariant accelerometer polarity monitor.
 *
 * Live Stage 1/2 detection searches the 4-op `R_z(k*90)` group (`0 = I, 1 = Rz(+90), 2 = Rz(180),
 * 3 = Rz(270)`), while [seedCalibratedPolarity] and rebind preservation support the full 24-op
 * proper octahedral group `O_24` (`0..23`) seeded from batch calibration across resets and swaps.
 *
 * Stage 1 runs a 54-ch sensor bank (`[b0, b1, b2, ax, ay, az]` x 9 slots) against HMD `p_neck`
 * vertical accel (`sharedBus.ahF`). Quarantined slots allocate a lazy 21-ch `WorldSvfBank`
 * (suspect `u0, u90, u_z` + 4 body neighbors) and use exact SVF4 linearity to verify the
 * candidate op against healthy peers (or HMD fallback) before commit.
 */
class TrackerAccelPolarityMonitor {

	companion object {
		const val NUM_SLOTS = IkDefaults.NUM_IMUS
		internal const val SLOT_CH_STRIDE = 6
		const val RZ_OP_COUNT = 4
		const val STAGE_MONITORING = 0
		const val STAGE_QUARANTINED = 1
		const val STAGE_CONFIRMED = 2
		const val STAGE_UNRESOLVABLE = 3

		private const val PERIOD_NS = 20_000_000L
		private const val MAX_DT_S = 0.25
		private const val WC = 2.0 * PI * 3.0
		private const val HP_WC = 2.0 * PI * 0.30
		private const val SVF_WARMUP_S = 0.60
		private const val EVAL_INTERVAL_S = 1.0

		// Stage-1 thresholds (strict 0-FP floor on healthy trackers)
		private const val EXC_AY_HMD_MIN = 0.35
		private const val MAX_W_HMD_DEG_S = 180.0
		private const val MAX_A_SENS_MPS2 = 40.0
		private const val MAG_GATE_MPS2 = 0.20
		private const val MIN_MAG_FRAMES = 50
		private const val MIN_MAG_RATIO = 0.25
		private const val MIN_CORR_MAG = 0.35
		private const val MIN_EXC_FRAMES = 100
		private const val MIN_BOUTS = 2
		private const val MIN_BOUT_FRAMES = 35
		private const val BOUT_SEP_S = 2.0
		private const val HEALTHY_R0_SKIP = 0.25
		private const val HEALTHY_PEER_R0_MIN = 0.50
		private const val MIN_MEAN_GXY = 0.45
		private const val GXY_TIER_A_MIN = 0.70

		private const val RZ180_MAX_R0 = -0.25
		private const val RZ180_MIN_R = 0.60
		private const val RZ180_MIN_GAIN = 0.50
		private const val RZ180_MIN_MARGIN = 0.25
		private const val RZ90_MAX_R0 = 0.25
		private const val RZ90_MIN_R = 0.70
		private const val RZ90_MIN_GAIN = 0.50
		private const val RZ90_MIN_MARGIN = 0.30

		// Stage-2 3D peer-edge confirmation
		private const val STAGE2_MIN_FRAMES = 100
		private const val STAGE2_MAX_FRAMES = 300
		private const val STAGE2_MIN_PEER_EXC = 0.50
		private const val STAGE2_MIN_EXC = 0.20
		private const val STAGE2_RATIO_MIN = 0.40
		private const val STAGE2_RATIO_MAX = 2.50
		private const val STAGE2_REPROBE_COOLDOWN_S = 10.0
		private const val STAGE2_MIN_R3D = 0.65
		private const val STAGE2_MIN_R3D_GAIN = 0.40
		private const val STAGE2_MIN_RMS_DROP = 0.35
		private const val STAGE2_FALSE_ALARM_R0 = 0.55

		private const val BODY_PEERS_4 = 4
		private const val STAGE2_PEERS = BODY_PEERS_4 + 1
		private const val WORLD_BANK_CHANNELS = 9 + BODY_PEERS_4 * 3
		private const val S2_STRIDE = 7 // dot0, normJ0, normP, diff0, dotC, normJC, diffC

		private val RZ_C0 = doubleArrayOf(1.0, 0.0, -1.0, 0.0)
		private val RZ_C1 = doubleArrayOf(0.0, 1.0, 0.0, -1.0)
		private val PEER_NEIGHBORS = arrayOf(
			intArrayOf(2, 1, 3, 4), intArrayOf(2, 0, -1, -1), intArrayOf(0, 1, 7, 8),
			intArrayOf(0, 5, -1, -1), intArrayOf(0, 6, -1, -1), intArrayOf(3, -1, -1, -1),
			intArrayOf(4, -1, -1, -1), intArrayOf(2, -1, -1, -1), intArrayOf(2, -1, -1, -1),
		)
		private val SLOT_LABELS = arrayOf("HIP", "WAIST", "CHEST", "L_THIGH", "R_THIGH", "L_SHIN", "R_SHIN", "L_UA", "R_UA")
	}

	private class SvfHp1Bank(channels: Int) {
		val xPrev = DoubleArray(channels)
		val y1 = DoubleArray(channels)
		val y2 = DoubleArray(channels)
		val y3 = DoubleArray(channels)
		val y4 = DoubleArray(channels)
		val hp1 = DoubleArray(channels)
		val bpOut = DoubleArray(channels)

		fun seed(src: DoubleArray, srcOff: Int, dstBase: Int, count: Int) {
			for (c in 0 until count) {
				val v = src[srcOff + c]
				val i = dstBase + c
				xPrev[i] = v
				y1[i] = v
				y2[i] = v
				y3[i] = v
				y4[i] = v
				hp1[i] = v
				bpOut[i] = 0.0
			}
		}

		fun step(src: DoubleArray, srcOff: Int, dstBase: Int, count: Int, a: Double, e: Double, a2: Double, a3: Double, eh: Double, oneMinusEh: Double) {
			DspFilters.stepSvf4Hp1Range(src, srcOff, xPrev, y1, y2, y3, y4, hp1, bpOut, dstBase, count, a, e, a2, a3, eh, oneMinusEh)
		}
	}

	private class RzStatsBank {
		val nExc = IntArray(NUM_SLOTS)
		val nBouts = IntArray(NUM_SLOTS)
		val curBout = IntArray(NUM_SLOTS)
		val lastBoutEndS = DoubleArray(NUM_SLOTS) { -1e9 }
		val acc = DoubleArray(NUM_SLOTS * 9) // sH, c0, c1, c2, g0(b0^2), g1(b1^2), g2(b0*b2), g3(b1*b2), g4(b2^2)

		fun add(j: Int, ayHmd: Double, b0: Double, b1: Double, b2: Double, simTimeS: Double) {
			nExc[j]++
			val o = j * 9
			acc[o] += ayHmd * ayHmd
			acc[o + 1] += ayHmd * b0
			acc[o + 2] += ayHmd * b1
			acc[o + 3] += ayHmd * b2
			acc[o + 4] += b0 * b0
			acc[o + 5] += b1 * b1
			acc[o + 6] += b0 * b2
			acc[o + 7] += b1 * b2
			acc[o + 8] += b2 * b2
			if (nBouts[j] == 0 || (simTimeS - lastBoutEndS[j]) >= BOUT_SEP_S) {
				if (++curBout[j] >= MIN_BOUT_FRAMES) {
					nBouts[j]++
					lastBoutEndS[j] = simTimeS
					curBout[j] = 0
				}
			}
		}

		fun corr(j: Int, op: Int): Double {
			val o = j * 9
			val sh = acc[o]
			if (sh <= 1e-12) return 0.0
			val sgn = if ((op and 2) == 0) 1.0 else -1.0
			val h = op and 1
			val num = sgn * acc[o + 1 + h] + acc[o + 3]
			val den = acc[o + 4 + h] + acc[o + 8] + 2.0 * sgn * acc[o + 6 + h]
			if (den <= 1e-12) return 0.0
			val r = num / sqrt(sh * den)
			return if (r.isFinite()) r.coerceIn(-1.0, 1.0) else 0.0
		}

		fun clearSlot(j: Int) {
			nExc[j] = 0
			nBouts[j] = 0
			curBout[j] = 0
			lastBoutEndS[j] = -1e9
			acc.fill(0.0, j * 9, (j + 1) * 9)
		}
	}

	private class WorldSvfBank {
		val svf = SvfHp1Bank(WORLD_BANK_CHANNELS)
		var suspectInit = false
		var suspectWarmupS = SVF_WARMUP_S
		val peerInit = BooleanArray(BODY_PEERS_4)
		val peerWarmupS = DoubleArray(BODY_PEERS_4) { SVF_WARMUP_S }
		var peerWarmedMask = 0
		val inBuf9 = DoubleArray(9)
		val count = IntArray(STAGE2_PEERS)
		val acc = DoubleArray(STAGE2_PEERS * S2_STRIDE)

		fun clearFilterContinuity() {
			suspectInit = false
			suspectWarmupS = SVF_WARMUP_S
			peerInit.fill(false)
			peerWarmupS.fill(SVF_WARMUP_S)
			peerWarmedMask = 0
		}

		fun clearAccumulators() {
			count.fill(0)
			acc.fill(0.0)
		}

		fun resetAll() {
			clearFilterContinuity()
			clearAccumulators()
		}

		fun accumulatePeer(pi: Int, j0x: Double, j0y: Double, j0z: Double, nJ0: Double, jcx: Double, jcy: Double, jcz: Double, nJC: Double, px: Double, py: Double, pz: Double, nP: Double) {
			count[pi]++
			val o = pi * S2_STRIDE
			acc[o] += j0x * px + j0y * py + j0z * pz
			acc[o + 1] += nJ0
			acc[o + 2] += nP
			acc[o + 3] += (j0x - px) * (j0x - px) + (j0y - py) * (j0y - py) + (j0z - pz) * (j0z - pz)
			acc[o + 4] += jcx * px + jcy * py + jcz * pz
			acc[o + 5] += nJC
			acc[o + 6] += (jcx - px) * (jcx - px) + (jcy - py) * (jcy - py) + (jcz - pz) * (jcz - pz)
		}
	}

	@Volatile
	var enabled: Boolean = true

	@Volatile
	var accelTrustedMask: Int = 0x1FF
		private set

	private var lastStepNs = 0L
	private var deadlineNs = 0L
	private var simTimeS = 0.0
	private var lastEvalS = 0.0
	private var cA = 0.0
	private var cE = 1.0
	private var cA2 = 0.0
	private var cA3 = 0.0
	private var cEh = 1.0
	private var cOneMinusEh = 0.0

	private val boundTracker = arrayOfNulls<Tracker>(NUM_SLOTS)
	private val boundProtoVer = IntArray(NUM_SLOTS) { -1 }
	private val boundHwGen = LongArray(NUM_SLOTS) { -1L }
	private val resolvedOp = IntArray(NUM_SLOTS)
	private val candidateOp = IntArray(NUM_SLOTS)
	private val slotStage = IntArray(NUM_SLOTS)
	private val slotTrusted = BooleanArray(NUM_SLOTS) { true }
	private val lastR0 = DoubleArray(NUM_SLOTS) { Double.NaN }
	private val s2RetryAfterS = DoubleArray(NUM_SLOTS)

	private var hmdHpInit = false
	private var hmdWarmupS = SVF_WARMUP_S
	private val ahHp1 = DoubleArray(3)
	private val aHmdBp = DoubleArray(3)
	private var wHmdEmaDegS = 0.0

	private val sensorBank = SvfHp1Bank(NUM_SLOTS * SLOT_CH_STRIDE)
	private val slotSvfInit = BooleanArray(NUM_SLOTS)
	private val slotWarmupS = DoubleArray(NUM_SLOTS) { SVF_WARMUP_S }

	private val rzAll = RzStatsBank()
	private val rzHi = RzStatsBank()
	private val sumGxy = DoubleArray(NUM_SLOTS)
	private val magN = IntArray(NUM_SLOTS)
	private val magStats = DoubleArray(NUM_SLOTS * 5) // sumH, sumS, sumHH, sumSS, sumHS

	private var activeStage2Slot = -1
	private var worldBank: WorldSvfBank? = null

	private val liveQRaw36 = DoubleArray(NUM_SLOTS * 4)
	private val liveASens27 = DoubleArray(NUM_SLOTS * 3)
	private val liveQWorldFix36 = DoubleArray(NUM_SLOTS * 4)
	private val liveTrackers = arrayOfNulls<Tracker>(NUM_SLOTS)
	private val scratchIn6 = DoubleArray(SLOT_CH_STRIDE)
	private val scratchRot3 = DoubleArray(3)
	private val scratchCand3 = DoubleArray(3)
	private val scratchR4 = DoubleArray(RZ_OP_COUNT)
	private val peelSlots = IntArray(NUM_SLOTS)
	private val peelR0BySlot = DoubleArray(NUM_SLOTS)
	private val peelRBestBySlot = DoubleArray(NUM_SLOTS)

	fun getResolvedOp(slot: Int): Int = if (slot in 0 until NUM_SLOTS) resolvedOp[slot] else 0

	fun isSlotTrusted(slot: Int): Boolean = if (slot in 0 until NUM_SLOTS) slotTrusted[slot] else true

	fun getStage(slot: Int): Int = if (slot in 0 until NUM_SLOTS) slotStage[slot] else STAGE_MONITORING

	fun getCandidateOp(slot: Int): Int = if (slot in 0 until NUM_SLOTS) candidateOp[slot] else 0

	internal fun isWorldSvfAllocated(): Boolean = worldBank != null

	fun updateFromSkeleton(skeleton: HumanSkeleton, nowNs: Long, sharedBus: FrontEndSignalBus): Int {
		if (!enabled || skeleton.getPauseTracking()) return 0
		if (lastStepNs != 0L && nowNs >= lastStepNs && nowNs < deadlineNs) return 0

		for (i in 0 until NUM_SLOTS) {
			val tr = sharedBus.sensor(i)
			liveTrackers[i] = if (tr != null && IkDefaults.isPhysicalImuWithAccel(tr)) tr else null
		}

		var syncChangedMask = 0
		var connMask = 0
		var freshMask = 0
		var worldFixMask = 0

		for (j in 0 until NUM_SLOTS) {
			val tr = liveTrackers[j]
			if (tr !== boundTracker[j]) {
				syncChangedMask = syncChangedMask or onSlotTrackerBound(j, tr)
			} else if (tr != null) {
				val hwGen = tr.accelPolarityHwGen
				val proto = (tr.device as? UDPDevice)?.protocolVersion ?: -1
				val protoChanged = boundProtoVer[j] > 0 && proto > 0 && boundProtoVer[j] != proto
				val hwGenChanged = boundHwGen[j] != hwGen
				if (protoChanged || hwGenChanged) {
					if (protoChanged && !hwGenChanged) {
						tr.resetAccelPolarity()
					}
					boundProtoVer[j] = if (proto > 0) proto else -1
					boundHwGen[j] = tr.accelPolarityHwGen
					resetSingleSlot(j)
					syncChangedMask = syncChangedMask or (1 shl j)
				} else if (boundProtoVer[j] <= 0 && proto > 0) {
					boundProtoVer[j] = proto
				}
			}
			if (tr == null || !tr.status.sendData) continue
			connMask = connMask or (1 shl j)
			val limit = IkDefaults.hardPacketAgeMs(tr)
			val ldt = tr.lastDataTickNs
			if (ldt <= 0L || max(0.0, (nowNs - ldt) * 1e-6) > limit) continue
			val accNs = tr.accelReceiptTickNs()
			if (accNs <= 0L || max(0.0, (nowNs - accNs) * 1e-6) > limit) continue
			val qRaw = tr.getRawRotation()
			val aSens = tr.getRawSensorAcceleration()
			if (!IkMath.isFiniteNonZeroQuat(qRaw) || !IkMath.isFiniteVec3(aSens)) continue
			pack4(liveQRaw36, j * 4, qRaw.x, qRaw.y, qRaw.z, qRaw.w)
			pack3(liveASens27, j * 3, aSens.x, aSens.y, aSens.z)
			freshMask = freshMask or (1 shl j)
			if (tr.allowReset && !tr.needReset) {
				val qWf = tr.resetsHandler.getWorldHeadingFix()
				if (IkMath.isFiniteNonZeroQuat(qWf)) {
					pack4(liveQWorldFix36, j * 4, qWf.x, qWf.y, qWf.z, qWf.w)
					worldFixMask = worldFixMask or (1 shl j)
				}
			}
		}

		val stepChanged = ingestDirect(
			nowNs,
			liveQRaw36,
			liveASens27,
			freshMask,
			connMask,
			liveQWorldFix36,
			worldFixMask,
			sharedBus,
		)
		val totalChanged = syncChangedMask or stepChanged
		if (totalChanged != 0) {
			for (j in 0 until NUM_SLOTS) {
				if ((totalChanged and (1 shl j)) == 0) continue
				val tr = liveTrackers[j] ?: continue
				if (tr.accelPolarityOp != resolvedOp[j]) tr.accelPolarityOp = resolvedOp[j]
				if (tr.accelPolarityTrusted != slotTrusted[j]) tr.accelPolarityTrusted = slotTrusted[j]
				if ((stepChanged and (1 shl j)) != 0) {
					val st = slotStage[j]
					if ((st == STAGE_CONFIRMED || st == STAGE_MONITORING) && tr.accelPolarityConfirmedQuarantine) {
						tr.accelPolarityConfirmedQuarantine = false
					}
				}
			}
		}
		return totalChanged
	}

	fun ingestDirect(
		nowNs: Long,
		qRaw36: DoubleArray,
		aSens27: DoubleArray,
		freshMask: Int,
		connMask: Int,
		qWorldFix36: DoubleArray?,
		worldFixMask: Int,
		sharedBus: FrontEndSignalBus,
	): Int {
		if (!enabled) return 0
		val dt: Double
		if (lastStepNs == 0L) {
			lastStepNs = nowNs
			dt = 0.02
		} else {
			val dNs = nowNs - lastStepNs
			if (dNs >= 0L && nowNs < deadlineNs) return 0
			lastStepNs = nowNs
			dt = dNs * 1e-9
		}
		if (!dt.isFinite() || dt <= 0.0 || dt > MAX_DT_S) {
			clearSvfContinuity()
			lastStepNs = nowNs
			return 0
		}
		deadlineNs = DspFilters.nextDeadlineNs(nowNs, deadlineNs, PERIOD_NS)
		simTimeS += dt

		cA = WC * dt
		cE = exp(-cA)
		cA2 = 0.5 * cA * cA
		cA3 = cA2 * cA / 3.0
		cEh = exp(-HP_WC * dt)
		cOneMinusEh = 1.0 - cEh

		val hmdUsable = stepHmdNeck(dt, sharedBus)
		val ayHmd = aHmdBp[1]
		val mHmd = sqrt(aHmdBp[0] * aHmdBp[0] + ayHmd * ayHmd + aHmdBp[2] * aHmdBp[2])
		val hmdCalm = hmdUsable && wHmdEmaDegS <= MAX_W_HMD_DEG_S
		val hmdExcitedY = hmdCalm && abs(ayHmd) > EXC_AY_HMD_MIN

		stepBodySlotsStage1(dt, qRaw36, aSens27, freshMask, connMask, hmdCalm, hmdExcitedY, mHmd, ayHmd)
		if (activeStage2Slot >= 0) {
			stepStage2(activeStage2Slot, dt, qRaw36, aSens27, freshMask, connMask, qWorldFix36, worldFixMask, hmdCalm, mHmd, ayHmd)
		}
		if ((simTimeS - lastEvalS) >= EVAL_INTERVAL_S) {
			lastEvalS = simTimeS
			return evaluateDecisionGates()
		}
		return 0
	}

	private fun stepHmdNeck(dt: Double, sharedBus: FrontEndSignalBus): Boolean {
		val ahSrc = sharedBus.ahF
		val wEma = sharedBus.wHmdEmaDegS
		val rawReady = sharedBus.hmdSvfUsable && sharedBus.hmdFresh
		if (rawReady && (ahSrc[0] + ahSrc[1] + ahSrc[2]).isFinite()) {
			wHmdEmaDegS = if (wEma.isFinite()) wEma else 0.0
			if (!hmdHpInit) {
				ahHp1.fill(0.0)
				aHmdBp.fill(0.0)
				hmdHpInit = true
				hmdWarmupS = SVF_WARMUP_S
				return false
			}
			for (i in 0 until 3) {
				val ah = ahSrc[i]
				val hp = DspFilters.flushDenormal(cEh * ahHp1[i] + cOneMinusEh * ah)
				ahHp1[i] = hp
				aHmdBp[i] = ah - hp
			}
			hmdWarmupS = max(0.0, hmdWarmupS - dt)
			return hmdWarmupS <= 0.0
		}
		hmdHpInit = false
		hmdWarmupS = SVF_WARMUP_S
		ahHp1.fill(0.0)
		aHmdBp.fill(0.0)
		wHmdEmaDegS = 0.0
		return false
	}

	private fun isSensorSlotValid(j: Int, qRaw36: DoubleArray, aSens27: DoubleArray, freshMask: Int, connMask: Int): Boolean {
		val bit = 1 shl j
		if ((connMask and bit) == 0 || (freshMask and bit) == 0) return false
		val qOff = j * 4
		val aOff = j * 3
		if (!IkMath.isFiniteNonZeroQuat4(qRaw36, qOff) || !IkMath.isFiniteVec3Arr(aSens27, aOff)) return false
		val ax = aSens27[aOff]
		val ay = aSens27[aOff + 1]
		val az = aSens27[aOff + 2]
		return (ax * ax + ay * ay + az * az) <= MAX_A_SENS_MPS2 * MAX_A_SENS_MPS2
	}

	private fun stepBodySlotsStage1(dt: Double, qRaw36: DoubleArray, aSens27: DoubleArray, freshMask: Int, connMask: Int, hmdCalm: Boolean, hmdExcitedY: Boolean, mHmd: Double, ayHmd: Double) {
		for (j in 0 until NUM_SLOTS) {
			if (!isSensorSlotValid(j, qRaw36, aSens27, freshMask, connMask)) {
				slotSvfInit[j] = false
				slotWarmupS[j] = SVF_WARMUP_S
				continue
			}
			val aOff = j * 3
			val qOff = j * 4
			val ax = aSens27[aOff]
			val ay = aSens27[aOff + 1]
			val az = aSens27[aOff + 2]
			if (!IkMath.computeGpcbFromQuat(qRaw36[qOff], qRaw36[qOff + 1], qRaw36[qOff + 2], qRaw36[qOff + 3], scratchRot3)) continue
			val gx = scratchRot3[0]
			val gy = scratchRot3[1]
			val gz = scratchRot3[2]

			// Compact 3-ch linear R_z basis (exact by SVF4 linearity) + 3-ch raw sensor accel.
			// When a calibration-seeded non-R_z O_24 op (4..23) is confirmed on slot j, rotate
			// (ax, ay, az) by resolvedOp[j] into the basis so lastR0[j] reflects the corrected stream.
			val ropBasis = resolvedOp[j]
			val bx: Double
			val by: Double
			val bz: Double
			if (ropBasis >= RZ_OP_COUNT && ropBasis < IkDefaults.O24_COUNT) {
				IkDefaults.applyO24Into(ropBasis, ax, ay, az, scratchCand3, 0)
				bx = scratchCand3[0]
				by = scratchCand3[1]
				bz = scratchCand3[2]
			} else {
				bx = ax
				by = ay
				bz = az
			}
			scratchIn6[0] = gx * bx + gy * by
			scratchIn6[1] = -gx * by + gy * bx
			scratchIn6[2] = gz * bz
			scratchIn6[3] = ax
			scratchIn6[4] = ay
			scratchIn6[5] = az

			val chBase = j * SLOT_CH_STRIDE
			if (!slotSvfInit[j]) {
				sensorBank.seed(scratchIn6, 0, chBase, SLOT_CH_STRIDE)
				slotSvfInit[j] = true
				slotWarmupS[j] = SVF_WARMUP_S
				continue
			}
			sensorBank.step(scratchIn6, 0, chBase, SLOT_CH_STRIDE, cA, cE, cA2, cA3, cEh, cOneMinusEh)
			if (slotWarmupS[j] > 0.0) {
				slotWarmupS[j] = max(0.0, slotWarmupS[j] - dt)
				continue
			}
			if (hmdCalm && (slotStage[j] == STAGE_MONITORING || slotStage[j] == STAGE_CONFIRMED)) {
				val bp = sensorBank.bpOut
				val sx = bp[chBase + 3]
				val sy = bp[chBase + 4]
				val sz = bp[chBase + 5]
				val mSens = sqrt(sx * sx + sy * sy + sz * sz)
				if (mHmd > MAG_GATE_MPS2 || mSens > MAG_GATE_MPS2) {
					magN[j]++
					val mo = j * 5
					magStats[mo] += mHmd
					magStats[mo + 1] += mSens
					magStats[mo + 2] += mHmd * mHmd
					magStats[mo + 3] += mSens * mSens
					magStats[mo + 4] += mHmd * mSens
				}
				if (hmdExcitedY) {
					val gxy = hypot(gx, gy)
					val b0 = bp[chBase]
					val b1 = bp[chBase + 1]
					val b2 = bp[chBase + 2]
					sumGxy[j] += gxy
					rzAll.add(j, ayHmd, b0, b1, b2, simTimeS)
					if (gxy >= GXY_TIER_A_MIN) rzHi.add(j, ayHmd, b0, b1, b2, simTimeS)
				}
			}
		}
	}

	private fun computeCorrMag(slot: Int): Double {
		val n = magN[slot]
		if (n < 2) return 0.0
		val mo = slot * 5
		val invN = 1.0 / n
		val meanH = magStats[mo] * invN
		val meanS = magStats[mo + 1] * invN
		if (meanS < MAG_GATE_MPS2 || meanS < MIN_MAG_RATIO * meanH) return 0.0
		val varH = magStats[mo + 2] - n * meanH * meanH
		val varS = magStats[mo + 3] - n * meanS * meanS
		if (varH <= 1e-12 || varS <= 1e-12) return 0.0
		val r = (magStats[mo + 4] - n * meanH * meanS) / sqrt(varH * varS)
		return if (r.isFinite()) r.coerceIn(-1.0, 1.0) else 0.0
	}

	private fun selectStage1Candidate(slot: Int, bank: RzStatsBank, r0: Double): Int {
		scratchR4[0] = r0
		var bestOp = 1
		var bestVal = -2.0
		for (k in 1 until RZ_OP_COUNT) {
			val rk = bank.corr(slot, k)
			scratchR4[k] = rk
			if (rk > bestVal) {
				bestVal = rk
				bestOp = k
			}
		}
		var secondVal = -2.0
		for (k in 0 until RZ_OP_COUNT) {
			if (k != bestOp && scratchR4[k] > secondVal) secondVal = scratchR4[k]
		}
		val is180 = bestOp == IkDefaults.O24_RZ_180
		val maxR0 = if (is180) RZ180_MAX_R0 else RZ90_MAX_R0
		val minR = if (is180) RZ180_MIN_R else RZ90_MIN_R
		val minGain = if (is180) RZ180_MIN_GAIN else RZ90_MIN_GAIN
		val minMargin = if (is180) RZ180_MIN_MARGIN else RZ90_MIN_MARGIN
		return if (r0 < maxR0 && bestVal >= minR && (bestVal - r0) >= minGain && (bestVal - secondVal) >= minMargin) bestOp else 0
	}

	private fun evalStage1Bank(j: Int, bank: RzStatsBank): Int {
		if (bank.nExc[j] < MIN_EXC_FRAMES || bank.nBouts[j] < MIN_BOUTS) return 0
		val r0 = bank.corr(j, 0)
		return if (r0 < HEALTHY_R0_SKIP) selectStage1Candidate(j, bank, r0) else 0
	}

	private fun evaluateDecisionGates(): Int {
		var changedMask = 0
		var nPeel = 0
		for (j in 0 until NUM_SLOTS) {
			if (rzAll.nExc[j] >= 50) {
				val rop = resolvedOp[j]
				lastR0[j] = rzAll.corr(j, if (rop in 0 until RZ_OP_COUNT) rop else 0)
			}
			if (slotStage[j] != STAGE_MONITORING || magN[j] < MIN_MAG_FRAMES || computeCorrMag(j) < MIN_CORR_MAG) continue
			var cand = evalStage1Bank(j, rzHi)
			if (cand == 0 && (sumGxy[j] / max(1, rzAll.nExc[j])) >= MIN_MEAN_GXY) cand = evalStage1Bank(j, rzAll)
			if (cand > 0) {
				candidateOp[j] = cand
				peelR0BySlot[j] = scratchR4[0]
				peelRBestBySlot[j] = scratchR4[cand]
				peelSlots[nPeel++] = j
			}
		}
		for (i in 1 until nPeel) {
			val sKey = peelSlots[i]
			val r0Key = peelR0BySlot[sKey]
			var p = i - 1
			while (p >= 0 && peelR0BySlot[peelSlots[p]] > r0Key) {
				peelSlots[p + 1] = peelSlots[p]
				p--
			}
			peelSlots[p + 1] = sKey
		}
		for (i in 0 until nPeel) {
			val j = peelSlots[i]
			slotStage[j] = STAGE_QUARANTINED
			slotTrusted[j] = false
			changedMask = changedMask or (1 shl j)
			logStage1Quarantine(j, candidateOp[j], peelR0BySlot[j], peelRBestBySlot[j])
		}
		if (nPeel > 0) {
			rebuildTrustedMask()
			if (activeStage2Slot < 0 || slotStage[activeStage2Slot] == STAGE_UNRESOLVABLE) selectNextStage2Slot()
		} else if (activeStage2Slot < 0) {
			for (j in 0 until NUM_SLOTS) {
				if (slotStage[j] == STAGE_UNRESOLVABLE && candidateOp[j] > 0 && simTimeS >= s2RetryAfterS[j]) {
					selectNextStage2Slot()
					break
				}
			}
		}
		if (activeStage2Slot >= 0) changedMask = changedMask or evaluateStage2(activeStage2Slot)
		return changedMask
	}

	private fun isWorldSlotValid(j: Int, qRaw36: DoubleArray, aSens27: DoubleArray, freshMask: Int, connMask: Int, qWorldFix36: DoubleArray?, worldFixMask: Int): Boolean = (worldFixMask and (1 shl j)) != 0 &&
		(qWorldFix36 == null || IkMath.isFiniteNonZeroQuat4(qWorldFix36, j * 4)) &&
		isSensorSlotValid(j, qRaw36, aSens27, freshMask, connMask)

	private fun rotateFullInto(qRaw36: DoubleArray, qWorldFix36: DoubleArray?, qOff: Int, vx: Double, vy: Double, vz: Double, dst: DoubleArray, dstOff: Int) {
		IkMath.rotateVecByQuatNormInto(qRaw36[qOff], qRaw36[qOff + 1], qRaw36[qOff + 2], qRaw36[qOff + 3], vx, vy, vz, scratchRot3)
		if (qWorldFix36 != null) {
			IkMath.rotateVecByQuatNormInto(qWorldFix36[qOff], qWorldFix36[qOff + 1], qWorldFix36[qOff + 2], qWorldFix36[qOff + 3], scratchRot3[0], scratchRot3[1], scratchRot3[2], scratchRot3)
		}
		dst[dstOff] = scratchRot3[0]
		dst[dstOff + 1] = scratchRot3[1]
		dst[dstOff + 2] = scratchRot3[2]
	}

	private fun stepStage2(slot: Int, dt: Double, qRaw36: DoubleArray, aSens27: DoubleArray, freshMask: Int, connMask: Int, qWorldFix36: DoubleArray?, worldFixMask: Int, hmdCalm: Boolean, mHmd: Double, ayHmd: Double) {
		val wb = worldBank ?: return
		if (isWorldSlotValid(slot, qRaw36, aSens27, freshMask, connMask, qWorldFix36, worldFixMask)) {
			val qOff = slot * 4
			val aOff = slot * 3
			val ax = aSens27[aOff]
			val ay = aSens27[aOff + 1]
			val az = aSens27[aOff + 2]
			rotateFullInto(qRaw36, qWorldFix36, qOff, ax, ay, 0.0, wb.inBuf9, 0)
			rotateFullInto(qRaw36, qWorldFix36, qOff, -ay, ax, 0.0, wb.inBuf9, 3)
			rotateFullInto(qRaw36, qWorldFix36, qOff, 0.0, 0.0, az, wb.inBuf9, 6)
			if (!wb.suspectInit) {
				wb.svf.seed(wb.inBuf9, 0, 0, 9)
				wb.suspectInit = true
				wb.suspectWarmupS = SVF_WARMUP_S
			} else {
				wb.svf.step(wb.inBuf9, 0, 0, 9, cA, cE, cA2, cA3, cEh, cOneMinusEh)
				wb.suspectWarmupS = max(0.0, wb.suspectWarmupS - dt)
			}
		} else {
			wb.suspectInit = false
			wb.suspectWarmupS = SVF_WARMUP_S
		}

		val neighbors = PEER_NEIGHBORS[slot]
		var warmedPeers = 0
		for (pi in 0 until BODY_PEERS_4) {
			val pSlot = neighbors[pi]
			if (pSlot < 0 || !slotTrusted[pSlot] || !isWorldSlotValid(pSlot, qRaw36, aSens27, freshMask, connMask, qWorldFix36, worldFixMask)) {
				wb.peerInit[pi] = false
				wb.peerWarmupS[pi] = SVF_WARMUP_S
				continue
			}
			val pAOff = pSlot * 3
			IkDefaults.applyO24Into(resolvedOp[pSlot], aSens27[pAOff], aSens27[pAOff + 1], aSens27[pAOff + 2], scratchCand3, 0)
			rotateFullInto(qRaw36, qWorldFix36, pSlot * 4, scratchCand3[0], scratchCand3[1], scratchCand3[2], wb.inBuf9, 0)
			val chOff = 9 + pi * 3
			if (!wb.peerInit[pi]) {
				wb.svf.seed(wb.inBuf9, 0, chOff, 3)
				wb.peerInit[pi] = true
				wb.peerWarmupS[pi] = SVF_WARMUP_S
			} else {
				wb.svf.step(wb.inBuf9, 0, chOff, 3, cA, cE, cA2, cA3, cEh, cOneMinusEh)
				wb.peerWarmupS[pi] = max(0.0, wb.peerWarmupS[pi] - dt)
				if (wb.peerWarmupS[pi] <= 0.0) warmedPeers = warmedPeers or (1 shl pi)
			}
		}
		wb.peerWarmedMask = warmedPeers
		if (!wb.suspectInit || wb.suspectWarmupS > 0.0 || !hmdCalm) return

		val bp = wb.svf.bpOut
		val candOp = candidateOp[slot].coerceIn(0, RZ_OP_COUNT - 1)
		val c0 = RZ_C0[candOp]
		val c1 = RZ_C1[candOp]
		val j0x = bp[0] + bp[6]
		val j0y = bp[1] + bp[7]
		val j0z = bp[2] + bp[8]
		val jcx = c0 * bp[0] + c1 * bp[3] + bp[6]
		val jcy = c0 * bp[1] + c1 * bp[4] + bp[7]
		val jcz = c0 * bp[2] + c1 * bp[5] + bp[8]
		val nJ0 = j0x * j0x + j0y * j0y + j0z * j0z
		val nJC = jcx * jcx + jcy * jcy + jcz * jcz
		val nJ = max(nJ0, nJC)
		val minExc2 = STAGE2_MIN_EXC * STAGE2_MIN_EXC
		if (nJ < minExc2) return

		val minPeerExc2 = STAGE2_MIN_PEER_EXC * STAGE2_MIN_PEER_EXC
		for (pi in 0 until BODY_PEERS_4) {
			if ((warmedPeers and (1 shl pi)) == 0) continue
			val pSlot = neighbors[pi]
			if (pSlot < 0 || !isHealthyStage2Peer(pSlot)) continue
			val pOff = 9 + pi * 3
			val px = bp[pOff]
			val py = bp[pOff + 1]
			val pz = bp[pOff + 2]
			val nP = px * px + py * py + pz * pz
			if ((nP < minPeerExc2 && abs(ayHmd) <= EXC_AY_HMD_MIN) || nP < minExc2) continue
			val ratio = sqrt(nJ / nP)
			if (ratio >= STAGE2_RATIO_MIN && ratio <= STAGE2_RATIO_MAX) {
				wb.accumulatePeer(pi, j0x, j0y, j0z, nJ0, jcx, jcy, jcz, nJC, px, py, pz, nP)
			}
		}
		if (mHmd >= EXC_AY_HMD_MIN) {
			val nH = mHmd * mHmd
			val ratioH = sqrt(nJ / nH)
			if (ratioH >= STAGE2_RATIO_MIN && ratioH <= STAGE2_RATIO_MAX) {
				wb.accumulatePeer(BODY_PEERS_4, j0x, j0y, j0z, nJ0, jcx, jcy, jcz, nJC, aHmdBp[0], aHmdBp[1], aHmdBp[2], nH)
			}
		}
	}

	private fun evaluateStage2(slot: Int): Int {
		val wb = worldBank ?: return 0
		val neighbors = PEER_NEIGHBORS[slot]
		var eligible = 0
		for (pi in 0 until BODY_PEERS_4) {
			val pSlot = neighbors[pi]
			if ((wb.peerWarmedMask and (1 shl pi)) != 0 && pSlot >= 0 && isHealthyStage2Peer(pSlot)) {
				eligible = eligible or (1 shl pi)
			}
		}
		if (eligible == 0) eligible = 1 shl BODY_PEERS_4

		var bestPi = -1
		var bestRC = -2.0
		var bestR0 = 0.0
		var bestRms0 = 0.0
		var bestRmsC = 0.0
		var maxCount = 0
		for (pi in 0 until STAGE2_PEERS) {
			if ((eligible and (1 shl pi)) == 0) continue
			val cnt = wb.count[pi]
			if (cnt > maxCount) maxCount = cnt
			if (cnt < STAGE2_MIN_FRAMES) continue
			val o = pi * S2_STRIDE
			val r0 = wb.acc[o] / sqrt(max(1e-12, wb.acc[o + 1] * wb.acc[o + 2]))
			val rC = wb.acc[o + 4] / sqrt(max(1e-12, wb.acc[o + 5] * wb.acc[o + 2]))
			if (rC.isFinite() && r0.isFinite() && rC > bestRC) {
				bestRC = rC
				bestR0 = r0
				bestRms0 = sqrt(wb.acc[o + 3] / cnt)
				bestRmsC = sqrt(wb.acc[o + 6] / cnt)
				bestPi = pi
			}
		}

		if (bestPi >= 0) {
			val rmsDrop = if (bestRms0 > 1e-6) 1.0 - bestRmsC / bestRms0 else 0.0
			if (bestRC >= STAGE2_MIN_R3D && (bestRC - bestR0) >= STAGE2_MIN_R3D_GAIN && rmsDrop >= STAGE2_MIN_RMS_DROP) {
				val op = candidateOp[slot]
				resolvedOp[slot] = op
				slotTrusted[slot] = true
				slotStage[slot] = STAGE_CONFIRMED
				lastR0[slot] = if (rzAll.nExc[slot] >= 50) rzAll.corr(slot, op) else bestRC
				rebuildTrustedMask()
				logStage2Commit(slot, op, bestR0, bestRC, rmsDrop)
				selectNextStage2Slot()
				return 1 shl slot
			}
		}

		if (maxCount >= STAGE2_MAX_FRAMES) {
			if (bestPi >= 0 && bestR0 >= STAGE2_FALSE_ALARM_R0 && bestRms0 < bestRmsC) {
				resolvedOp[slot] = 0
				candidateOp[slot] = 0
				slotTrusted[slot] = true
				slotStage[slot] = STAGE_MONITORING
				s2RetryAfterS[slot] = 0.0
				clearSlotStage1Stats(slot)
				rebuildTrustedMask()
				selectNextStage2Slot()
				return 1 shl slot
			}
			resolvedOp[slot] = 0
			slotTrusted[slot] = false
			slotStage[slot] = STAGE_UNRESOLVABLE
			s2RetryAfterS[slot] = simTimeS + STAGE2_REPROBE_COOLDOWN_S
			rebuildTrustedMask()
			selectNextStage2Slot()
		}
		return 0
	}

	private fun isHealthyStage2Peer(pSlot: Int): Boolean = slotTrusted[pSlot] && lastR0[pSlot].isFinite() && lastR0[pSlot] >= HEALTHY_PEER_R0_MIN

	private fun selectNextStage2Slot() {
		var bestSlot = -1
		var bestKey = Double.POSITIVE_INFINITY
		for (j in 0 until NUM_SLOTS) {
			if (slotStage[j] == STAGE_QUARANTINED) {
				val r = if (lastR0[j].isFinite()) lastR0[j] else 0.0
				if (r < bestKey) {
					bestKey = r
					bestSlot = j
				}
			}
		}
		if (bestSlot < 0) {
			for (j in 0 until NUM_SLOTS) {
				if (slotStage[j] == STAGE_UNRESOLVABLE && candidateOp[j] > 0 && simTimeS >= s2RetryAfterS[j] && s2RetryAfterS[j] < bestKey) {
					bestKey = s2RetryAfterS[j]
					bestSlot = j
				}
			}
		}
		if (bestSlot >= 0) {
			activeStage2Slot = bestSlot
			val wb = worldBank
			if (wb == null) worldBank = WorldSvfBank() else wb.resetAll()
		} else {
			activeStage2Slot = -1
			worldBank = null
		}
	}

	fun onPauseTracking() = clearSvfContinuity()

	/**
	 * Seeds a calibration-verified `O_24` accelerometer polarity state onto [slot] and [tracker].
	 *
	 * - If `!evaluated`: preserves any existing confirmed/seeded op on [slot] untouched.
	 * - If `quarantined`: sets `op = 0`, `trusted = false`, and marks [slot] `STAGE_UNRESOLVABLE`
	 *   so live estimators isolate unresolvable/improper (`det = -1`) accelerometer streams.
	 * - Else if `ikDefaultsOp in 1 until 24`: commits the `O_24` op onto [tracker] and marks [slot]
	 *   `STAGE_CONFIRMED` with `trusted = true`.
	 * - Else (`ikDefaultsOp == 0 && evaluated && !quarantined`): clears any stale fault state and
	 *   restores `op = 0`, `trusted = true`, `STAGE_MONITORING`.
	 */
	fun seedCalibratedPolarity(
		slot: Int,
		tracker: Tracker?,
		ikDefaultsOp: Int,
		quarantined: Boolean,
		evaluated: Boolean,
	) {
		if (slot !in 0 until NUM_SLOTS || !evaluated || tracker == null) return
		boundTracker[slot] = tracker
		boundHwGen[slot] = tracker.accelPolarityHwGen
		val udp = tracker.device as? UDPDevice
		boundProtoVer[slot] = udp?.protocolVersion ?: -1
		clearSlotStage1Stats(slot)
		slotSvfInit[slot] = false
		slotWarmupS[slot] = SVF_WARMUP_S
		lastR0[slot] = Double.NaN
		s2RetryAfterS[slot] = 0.0
		invalidateWorldNeighbor(slot)
		if (quarantined) {
			tracker.accelPolarityOp = IkDefaults.O24_IDENTITY
			tracker.accelPolarityTrusted = false
			tracker.accelPolarityConfirmedQuarantine = true
			resolvedOp[slot] = IkDefaults.O24_IDENTITY
			candidateOp[slot] = 0
			slotStage[slot] = STAGE_UNRESOLVABLE
			slotTrusted[slot] = false
		} else if (ikDefaultsOp in 1 until IkDefaults.O24_COUNT) {
			tracker.accelPolarityOp = ikDefaultsOp
			tracker.accelPolarityTrusted = true
			tracker.accelPolarityConfirmedQuarantine = false
			resolvedOp[slot] = ikDefaultsOp
			candidateOp[slot] = ikDefaultsOp
			slotStage[slot] = STAGE_CONFIRMED
			slotTrusted[slot] = true
		} else {
			tracker.accelPolarityOp = IkDefaults.O24_IDENTITY
			tracker.accelPolarityTrusted = true
			tracker.accelPolarityConfirmedQuarantine = false
			resolvedOp[slot] = IkDefaults.O24_IDENTITY
			candidateOp[slot] = 0
			slotStage[slot] = STAGE_MONITORING
			slotTrusted[slot] = true
		}
		if (activeStage2Slot == slot) {
			selectNextStage2Slot()
		}
		rebuildTrustedMask()
	}

	/**
	 * Called on Full/Mounting/Yaw reset or playspace shift: resets SVF4 continuity and any
	 * in-progress Stage-2 world-aligned verification buffer while preserving confirmed hardware ops
	 * and calibration-seeded quarantine isolation.
	 */
	fun onFullReset() {
		clearSvfContinuity()
		for (j in 0 until NUM_SLOTS) {
			if (slotStage[j] == STAGE_UNRESOLVABLE && candidateOp[j] > 0) s2RetryAfterS[j] = simTimeS
		}
		worldBank?.clearAccumulators()
	}

	fun onMountingReset() = onFullReset()

	/**
	 * Immediately synchronizes per-slot tracker bindings from [skeleton] without stepping filters,
	 * ensuring role-swapped slots drop stale polarity state from trackers that moved away even if
	 * Stage 0B left a slot inconclusive (`evaluated == false`).
	 */
	fun syncBindingsFromSkeleton(skeleton: HumanSkeleton): Int {
		if (!enabled) return 0
		var changed = 0
		for (j in 0 until NUM_SLOTS) {
			val raw = IkDefaults.sensor(skeleton, j)
			val tr = if (raw != null && IkDefaults.isPhysicalImuWithAccel(raw)) raw else null
			liveTrackers[j] = tr
			if (tr !== boundTracker[j]) {
				changed = changed or onSlotTrackerBound(j, tr)
			}
		}
		return changed
	}

	fun reset() {
		lastStepNs = 0L
		simTimeS = 0.0
		lastEvalS = 0.0
		activeStage2Slot = -1
		worldBank = null
		clearSvfContinuity()
		for (j in 0 until NUM_SLOTS) {
			boundTracker[j] = null
			boundProtoVer[j] = -1
			boundHwGen[j] = -1L
			resetSlotStateOnly(j)
		}
		accelTrustedMask = 0x1FF
	}

	private fun pack4(dst: DoubleArray, off: Int, x: Float, y: Float, z: Float, w: Float) {
		dst[off] = x.toDouble()
		dst[off + 1] = y.toDouble()
		dst[off + 2] = z.toDouble()
		dst[off + 3] = w.toDouble()
	}

	private fun pack3(dst: DoubleArray, off: Int, x: Float, y: Float, z: Float) {
		dst[off] = x.toDouble()
		dst[off + 1] = y.toDouble()
		dst[off + 2] = z.toDouble()
	}

	private fun invalidateWorldNeighbor(slot: Int) {
		val s2 = activeStage2Slot
		val wb = worldBank ?: return
		if (s2 < 0) return
		val nbrs = PEER_NEIGHBORS[s2]
		for (pi in 0 until BODY_PEERS_4) {
			if (nbrs[pi] == slot) {
				wb.count[pi] = 0
				wb.acc.fill(0.0, pi * S2_STRIDE, (pi + 1) * S2_STRIDE)
				wb.peerInit[pi] = false
				wb.peerWarmupS[pi] = SVF_WARMUP_S
				wb.peerWarmedMask = wb.peerWarmedMask and (1 shl pi).inv()
			}
		}
	}

	private fun onSlotTrackerBound(slot: Int, tr: Tracker?): Int {
		val prevOp = resolvedOp[slot]
		val prevTrusted = slotTrusted[slot]
		boundTracker[slot] = tr
		boundHwGen[slot] = tr?.accelPolarityHwGen ?: -1L
		boundProtoVer[slot] = (tr?.device as? UDPDevice)?.protocolVersion ?: -1
		resetSlotStateOnly(slot)
		invalidateWorldNeighbor(slot)
		if (tr == null) {
			if (activeStage2Slot == slot) selectNextStage2Slot()
			rebuildTrustedMask()
			return if (prevOp != 0 || !prevTrusted) (1 shl slot) else 0
		}
		val op = if (tr.accelPolarityOp in 0 until IkDefaults.O24_COUNT) tr.accelPolarityOp else 0
		val trusted = tr.accelPolarityTrusted
		val confirmedQuar = tr.accelPolarityConfirmedQuarantine
		if (confirmedQuar) {
			// Confirmed improper reflection (det = -1) quarantine follows the physical tracker
			// across manual role reassignment and mounting resets (never reprobed by 4-op Stage 2).
			resolvedOp[slot] = 0
			candidateOp[slot] = 0
			slotStage[slot] = STAGE_UNRESOLVABLE
			slotTrusted[slot] = false
			if (tr.accelPolarityOp != 0) tr.accelPolarityOp = 0
			if (tr.accelPolarityTrusted) tr.accelPolarityTrusted = false
		} else if (op == 0 && !trusted) {
			// Unconfirmed transient Stage-1 quarantine rebind: restore trusted monitoring so
			// downstream modules resync and Stage 1 can re-detect cleanly.
			resolvedOp[slot] = 0
			candidateOp[slot] = 0
			slotStage[slot] = STAGE_MONITORING
			slotTrusted[slot] = true
			tr.accelPolarityTrusted = true
		} else {
			val effTrusted = (op != 0) || trusted
			resolvedOp[slot] = op
			candidateOp[slot] = op
			slotTrusted[slot] = effTrusted
			slotStage[slot] = if (op != 0) STAGE_CONFIRMED else STAGE_MONITORING
			if (op != 0 && !trusted) tr.accelPolarityTrusted = true
		}
		if (activeStage2Slot == slot) selectNextStage2Slot()
		rebuildTrustedMask()
		return if (prevOp != resolvedOp[slot] || prevTrusted != slotTrusted[slot]) (1 shl slot) else 0
	}

	private fun resetSingleSlot(slot: Int) {
		resetSlotStateOnly(slot)
		invalidateWorldNeighbor(slot)
		if (activeStage2Slot == slot) selectNextStage2Slot()
		rebuildTrustedMask()
	}

	private fun resetSlotStateOnly(slot: Int) {
		clearSlotStage1Stats(slot)
		slotSvfInit[slot] = false
		slotWarmupS[slot] = SVF_WARMUP_S
		resolvedOp[slot] = 0
		candidateOp[slot] = 0
		slotStage[slot] = STAGE_MONITORING
		slotTrusted[slot] = true
		lastR0[slot] = Double.NaN
		s2RetryAfterS[slot] = 0.0
	}

	private fun clearSvfContinuity() {
		deadlineNs = 0L
		lastStepNs = 0L
		wHmdEmaDegS = 0.0
		hmdHpInit = false
		hmdWarmupS = SVF_WARMUP_S
		ahHp1.fill(0.0)
		aHmdBp.fill(0.0)
		slotSvfInit.fill(false)
		slotWarmupS.fill(SVF_WARMUP_S)
		worldBank?.clearFilterContinuity()
	}

	private fun clearSlotStage1Stats(j: Int) {
		rzAll.clearSlot(j)
		rzHi.clearSlot(j)
		sumGxy[j] = 0.0
		magN[j] = 0
		magStats.fill(0.0, j * 5, (j + 1) * 5)
	}

	private fun rebuildTrustedMask() {
		var mask = 0
		for (j in 0 until NUM_SLOTS) {
			if (slotTrusted[j]) mask = mask or (1 shl j)
		}
		accelTrustedMask = mask
	}

	private fun protoSuffix(slot: Int): String {
		val tr = boundTracker[slot]
		val udp = tr?.device as? UDPDevice
		return if (udp != null && udp.protocolVersion in 1..21) " (UDP protocolVersion=${udp.protocolVersion} < 22, trackerNum=${tr.trackerNum})" else ""
	}

	private fun logStage1Quarantine(slot: Int, candOp: Int, r0: Double, rBest: Double) {
		LogManager.warning(
			"[TrackerAccelPolarityMonitor] Quarantined slot ${SLOT_LABELS[slot]}: candidate=${IkDefaults.o24Label(candOp)} " +
				"(r_I=${fmt3(r0)}, r_cand=${fmt3(rBest)})${protoSuffix(slot)} - awaiting 3D peer confirmation",
		)
	}

	private fun logStage2Commit(slot: Int, op: Int, r3d0: Double, r3dC: Double, rmsDrop: Double) {
		LogManager.info(
			"[TrackerAccelPolarityMonitor] Committed R_z accel polarity fix on ${SLOT_LABELS[slot]}: op=${IkDefaults.o24Label(op)} " +
				"(r_3d ${fmt3(r3d0)} -> ${fmt3(r3dC)}, rmsDrop=${fmt3(rmsDrop * 100.0)}%)${protoSuffix(slot)}",
		)
	}

	private fun fmt3(v: Double): String = "${round(v * 1000.0) / 1000.0}"
}

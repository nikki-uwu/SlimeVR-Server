package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import io.github.axisangles.ktmath.Quaternion
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Shared 200 Hz yaw-invariant posture and standing-height state (Batch 2 B2.3).
 *
 * Unifies the 4 previously duplicated `yStand` + 2.5 s Guardian step-reanchor trackers across
 * `OnlineTrackerPositionEstimator`, `AutoHeadingRecovery`, `OnlineMountingEstimator`, and
 * `AnalyticalSmoothSpine` onto one pure-leaf, 0 B/tick state.
 *
 * All inputs (`pHmd`, `qHmd`, body slot world `+Y` projections `rUpY[0..6]`, and `meanCosKnee`)
 * are strictly invariant to world-Y heading yaw `R_y(psi)`, preserving the `ONE-WAY FIREWALL`
 * (`CHECKLIST.md` L1.6) when read by both pre-heading and downstream consumers.
 *
 * Consumer-specific hysteresis/blends remain inside each consumer:
 *  - OTPE: pre-lock non-upright E0 bootstrap (`e0DisturbCooldownS`)
 *  - AHR: 5 Hz `uprightFrac`, `PAUSED_POSTURE` HOLD, post-sit rings, `lastHmdOffHead`
 *  - OME: `lastUprightSec` (`<= 5.0 s`, `maxOm < 60 deg/s`, `resetCooldownS <= 0`)
 *  - Spine: `FloorDamper` asymmetric `0.15 s / 0.55 s` EMA, `gNotLying`, `chairSuppress`
 *  - K9: `exp(-(aTorso_k9 / 4.5)^2)` + `0.20 s` LP1
 *  - LegTweaks: `isNonStandingPosture()` + `0.25 s` `standingBlend` (SHARK=OFF safe)
 */
class PostureAndStandingState {
	companion object {
		const val NUM_BODY_SLOTS = 7
		const val Y_STAND_TAU_S = 15.0
		const val Y_STEP_FRAC = 0.12
		const val Y_STEP_CLUSTER_M = 0.12
		const val Y_STEP_DWELL_S = 2.5
		const val Y_STEP_MIN_MOVES = 2
		const val VERY_UPRIGHT_THRESH = 0.93
		const val OH_5HZ_CAP = 75
		const val OH_25HZ_CAP = 375
		const val OH_5HZ_DT_S = 0.195
		const val OH_25HZ_DT_S = 0.039

		@JvmStatic
		fun smoothstep(t: Double): Double {
			val c = t.coerceIn(0.0, 1.0)
			return c * c * (3.0 - 2.0 * c)
		}

		@JvmStatic
		fun quatUpY(q: Quaternion): Double {
			val x = q.x.toDouble()
			val y = q.y.toDouble()
			val z = q.z.toDouble()
			val w = q.w.toDouble()
			val n2 = x * x + y * y + z * z + w * w
			if (!n2.isFinite() || n2 <= 1e-12) return 0.0
			return 1.0 - 2.0 * (x * x + z * z) / n2
		}

		@JvmStatic
		fun computePLyingOrient(rHipY: Double, rChY: Double, rLthY: Double, rRthY: Double): Double {
			val hpY = abs(rHipY)
			val chY = abs(rChY)
			val thY = 0.5 * (abs(rLthY) + abs(rRthY))
			val hHip = smoothstep((0.55 - hpY) / 0.25)
			val hCh = smoothstep((0.80 - chY) / 0.35)
			val hLegs = smoothstep((0.68 - thY) / 0.28)
			val upVeto = smoothstep((hpY - 0.65) / 0.15) * smoothstep((thY - 0.65) / 0.15)
			return (hHip * max(hCh, 0.85 * hLegs) * (1.0 - upVeto)).coerceIn(0.0, 1.0)
		}

		@JvmStatic
		fun expectedEyeHeightFromSkeleton(skeleton: HumanSkeleton): Double {
			val hpm = skeleton.humanPoseManager
			val upperLeg = max(0.10, hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG).toDouble())
			val lowerLeg = max(0.10, hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG).toDouble())
			val hip = max(0.02, hpm.getOffset(SkeletonConfigOffsets.HIP).toDouble())
			val waist = max(0.05, hpm.getOffset(SkeletonConfigOffsets.WAIST).toDouble())
			val chest = max(0.05, hpm.getOffset(SkeletonConfigOffsets.CHEST).toDouble())
			val upperChest = max(0.0, hpm.getOffset(SkeletonConfigOffsets.UPPER_CHEST).toDouble())
			val neck = hpm.getOffset(SkeletonConfigOffsets.NECK).toDouble().coerceIn(0.0, 0.25)
			return (upperLeg + lowerLeg + hip + waist + chest + upperChest + neck + 0.02).coerceIn(1.10, 2.20)
		}
	}

	// Unified standing height & Guardian step-reanchor state
	var yStandM: Double = 1.60
		private set
	var expectedEyeHM: Double = 1.60
		private set
	var yStandSamples: Int = 0
		private set
	val yStandValid: Boolean
		get() = yStandSamples >= 5
	var hmdYDropM: Double = 0.0
		private set
	var hmdHeightRatio: Double = 1.0
		private set

	// Unified HMD motion gate
	var hmdMoveClockS: Double = 0.0
		private set
	var lastHmdMoveClockS: Double = -1e9
		private set
	var hmdSpdLatest: Double = 0.0
		private set
	var hmdRotDegSLatest: Double = 0.0
		private set
	var hmdLive: Boolean = false
		private set
	var hmdMovingNow: Boolean = false
		private set
	var hmdMovedRecently: Boolean = false
		private set

	@Volatile
	var hmdOffHead: Boolean = false
		private set

	// Unified yaw-invariant body posture metrics
	val rUpY = DoubleArray(NUM_BODY_SLOTS) { 1.0 }
	var meanCosKnee: Double = 1.0
		private set
	var strictUpright: Boolean = false
		private set
	var veryUpright: Boolean = false
		private set
	var uprightOtpe: Boolean = false
		private set
	var uprightAhr: Boolean = false
		private set
	var pLyingOrient: Double = 0.0
		private set

	var lastTickNs: Long = 0L
		private set
	var stepSeq: Long = 0L
		private set

	// Internal anchor & step-reanchor scratch (0 allocations)
	private var hasHmdAnchor: Boolean = false
	private val hmdAnchorPos = DoubleArray(3)
	private val hmdAnchorQ = doubleArrayOf(0.0, 0.0, 0.0, 1.0)

	private var hasHmdVelAnchor: Boolean = false
	private val hmdVelAnchorPos = DoubleArray(3)
	private val hmdVelAnchorQ = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
	private var hmdVelAnchorClockS: Double = 0.0

	private var yStepDwellS: Double = 0.0
	private var yStepFrozenS: Double = 0.0
	private var yStepSumY: Double = 0.0
	private var yStepCount: Int = 0
	private var yStepDistinctMoves: Int = 0

	// Scratch rotation matrices for knee cosine (0 allocations)
	private val rScratch = DoubleArray(9 * 4)

	// Native 0-alloc off-head ring buffers (5 Hz pose + 25 Hz bus SVF4 -> 1 Hz evaluator)
	private val oh5HzP = DoubleArray(OH_5HZ_CAP * 3)
	private val oh5HzQh = DoubleArray(OH_5HZ_CAP * 4)
	private val oh5HzRb = DoubleArray(OH_5HZ_CAP * 4 * 9)
	private val oh25HzA2 = DoubleArray(OH_25HZ_CAP * 2)
	private var oh5HzAccS: Double = 0.0
	private var oh25HzAccS: Double = 0.0
	private var oh5HzW: Int = 0
	private var oh25HzW: Int = 0

	internal fun getOh5HzWForTest(): Int = oh5HzW

	internal fun getOh25HzWForTest(): Int = oh25HzW

	internal fun getOh5HzAccSForTest(): Double = oh5HzAccS

	internal fun getOh25HzAccSForTest(): Double = oh25HzAccS

	fun setExpectedEyeHeightM(eyeHM: Double) {
		if (eyeHM.isFinite() && eyeHM > 0.5) {
			expectedEyeHM = eyeHM.coerceIn(1.10, 2.20)
		}
	}

	fun setHmdOffHead(offHead: Boolean) {
		hmdOffHead = offHead
	}

	/**
	 * Clears transient motion anchors and step-reanchor candidate dwell on pause, recenter,
	 * or reset while preserving converged `yStandM` across mid-session resets.
	 */
	fun onPauseOrRecenter() {
		lastTickNs = 0L
		lastHmdMoveClockS = -1e9
		hmdMovingNow = false
		hmdMovedRecently = false
		hasHmdAnchor = false
		hasHmdVelAnchor = false
		hmdSpdLatest = 0.0
		hmdRotDegSLatest = 0.0
		oh5HzAccS = 0.0
		oh25HzAccS = 0.0
		oh5HzW = 0
		oh25HzW = 0
		hmdLive = false
		hmdOffHead = false
		resetYStepCandidate()
	}

	/** Full cold reset including standing height reference (called on Reset Learned State). */
	fun reset() {
		onPauseOrRecenter()
		yStandM = expectedEyeHM
		yStandSamples = 0
		hmdYDropM = 0.0
		hmdHeightRatio = 1.0
		hmdMoveClockS = 0.0
		lastHmdMoveClockS = -1e9
		hmdMovingNow = false
		hmdMovedRecently = false
		hmdOffHead = false
		rUpY.fill(1.0)
		meanCosKnee = 1.0
		strictUpright = false
		veryUpright = false
		uprightOtpe = false
		uprightAhr = false
		pLyingOrient = 0.0
		stepSeq = 0L
	}

	private fun resetYStepCandidate() {
		yStepDwellS = 0.0
		yStepFrozenS = 0.0
		yStepSumY = 0.0
		yStepCount = 0
		yStepDistinctMoves = 0
	}

	/**
	 * Live 200 Hz entry point called once per tick in `IkHeadingManager.onSkeletonPreUpdate`.
	 * Strictly yaw-invariant and zero heap allocations per tick.
	 */
	@JvmOverloads
	fun updateFromSkeleton(
		skeleton: HumanSkeleton,
		nowNs: Long = System.nanoTime(),
		hmdOffHeadIn: Boolean? = null,
		sharedBus: FrontEndSignalBus? = null,
	): Boolean {
		if (skeleton.getPauseTracking()) return false
		setExpectedEyeHeightM(expectedEyeHeightFromSkeleton(skeleton))
		var offH = hmdOffHeadIn ?: hmdOffHead

		val dt = if (lastTickNs == 0L) {
			lastTickNs = nowNs
			0.0
		} else {
			val d = (nowNs - lastTickNs) * 1e-9
			lastTickNs = nowNs
			d
		}
		if (!dt.isFinite() || dt < 0.0 || dt > 0.5) {
			onPauseOrRecenter()
			lastTickNs = nowNs
			return false
		}

		// Read HMD kinematics (reuse sharedBus if already packed this tick)
		var phX = 0.0
		var phY = 0.0
		var phZ = 0.0
		var qhX = 0.0
		var qhY = 0.0
		var qhZ = 0.0
		var qhW = 1.0
		var hasQHmd = false
		var hmdAgeOk = false
		if (sharedBus != null && sharedBus.stepSeq > 0L) {
			phX = sharedBus.pHmd[0]
			phY = sharedBus.pHmd[1]
			phZ = sharedBus.pHmd[2]
			hasQHmd = sharedBus.hasQHmd
			if (hasQHmd) {
				qhX = sharedBus.qHmd[0]
				qhY = sharedBus.qHmd[1]
				qhZ = sharedBus.qHmd[2]
				qhW = sharedBus.qHmd[3]
			}
			hmdAgeOk = sharedBus.hmdFresh
		} else {
			val head = skeleton.headTracker
			if (head != null && head.status.sendData && head.hasPosition && head.hasRotation) {
				val ldt = head.lastDataTickNs
				val ageMs = if (ldt > 0L) max(0.0, (nowNs - ldt) * 1e-6) else 0.0
				val ph = head.position
				val qh = head.getRotation()
				if (IkMath.isFiniteVec3(ph) && IkMath.isFiniteNonZeroQuat(qh)) {
					phX = ph.x.toDouble()
					phY = ph.y.toDouble()
					phZ = ph.z.toDouble()
					qhX = qh.x.toDouble()
					qhY = qh.y.toDouble()
					qhZ = qh.z.toDouble()
					qhW = qh.w.toDouble()
					hasQHmd = true
					hmdAgeOk = ageMs <= IkDefaults.hardPacketAgeMs(head)
				}
			}
		}

		val hipLive = IkDefaults.liveTracker(skeleton.hipTracker)
		val waistLive = IkDefaults.liveTracker(skeleton.waistTracker)
		val pelvis = hipLive ?: waistLive ?: skeleton.hipTracker ?: skeleton.waistTracker
		val waist = if (hipLive != null) waistLive else null
		val chest = skeleton.chestTracker ?: skeleton.upperChestTracker
		val lTh = skeleton.leftUpperLegTracker
		val rTh = skeleton.rightUpperLegTracker
		val lSh = skeleton.leftLowerLegTracker
		val rSh = skeleton.rightLowerLegTracker

		if (pelvis == null || chest == null || lTh == null || rTh == null || lSh == null || rSh == null) {
			return false
		}

		val useBusR = sharedBus != null && sharedBus.stepSeq > 0L
		val rHipY: Double
		val rWaistY: Double
		val rChY: Double
		val rLthY: Double
		val rRthY: Double
		val rLshY: Double
		val rRshY: Double
		val cosKnee: Double

		if (useBusR) {
			val rArr = sharedBus.rAdjLatest
			val hipOk = rArr[0 * 9 + 4] != 0.0 || rArr[0 * 9 + 1] != 0.0 || rArr[0 * 9 + 7] != 0.0
			val chOk = rArr[2 * 9 + 4] != 0.0 || rArr[2 * 9 + 1] != 0.0 || rArr[2 * 9 + 7] != 0.0
			val lThOk = rArr[3 * 9 + 4] != 0.0 || rArr[3 * 9 + 1] != 0.0 || rArr[3 * 9 + 7] != 0.0
			val rThOk = rArr[4 * 9 + 4] != 0.0 || rArr[4 * 9 + 1] != 0.0 || rArr[4 * 9 + 7] != 0.0
			val lShOk = rArr[5 * 9 + 4] != 0.0 || rArr[5 * 9 + 1] != 0.0 || rArr[5 * 9 + 7] != 0.0
			val rShOk = rArr[6 * 9 + 4] != 0.0 || rArr[6 * 9 + 1] != 0.0 || rArr[6 * 9 + 7] != 0.0
			rHipY = if (hipOk) rArr[0 * 9 + 4] else quatUpY(pelvis.getPhysicsRotation())
			rWaistY = if (waist != null) {
				val wOk = rArr[1 * 9 + 4] != 0.0 || rArr[1 * 9 + 1] != 0.0 || rArr[1 * 9 + 7] != 0.0
				if (wOk) rArr[1 * 9 + 4] else quatUpY(waist.getPhysicsRotation())
			} else {
				rHipY
			}
			rChY = if (chOk) rArr[2 * 9 + 4] else quatUpY(chest.getPhysicsRotation())
			rLthY = if (lThOk) rArr[3 * 9 + 4] else quatUpY(lTh.getPhysicsRotation())
			rRthY = if (rThOk) rArr[4 * 9 + 4] else quatUpY(rTh.getPhysicsRotation())
			rLshY = if (lShOk) rArr[5 * 9 + 4] else quatUpY(lSh.getPhysicsRotation())
			rRshY = if (rShOk) rArr[6 * 9 + 4] else quatUpY(rSh.getPhysicsRotation())
			cosKnee = if (lThOk && rThOk && lShOk && rShOk) {
				val cosL = rArr[3 * 9 + 1] * rArr[5 * 9 + 1] + rArr[3 * 9 + 4] * rArr[5 * 9 + 4] + rArr[3 * 9 + 7] * rArr[5 * 9 + 7]
				val cosR = rArr[4 * 9 + 1] * rArr[6 * 9 + 1] + rArr[4 * 9 + 4] * rArr[6 * 9 + 4] + rArr[4 * 9 + 7] * rArr[6 * 9 + 7]
				0.5 * (cosL + cosR)
			} else {
				computeMeanCosKneeFromTrackers(lTh, rTh, lSh, rSh)
			}
		} else {
			rHipY = quatUpY(pelvis.getPhysicsRotation())
			rWaistY = if (waist != null) quatUpY(waist.getPhysicsRotation()) else rHipY
			rChY = quatUpY(chest.getPhysicsRotation())
			rLthY = quatUpY(lTh.getPhysicsRotation())
			rRthY = quatUpY(rTh.getPhysicsRotation())
			rLshY = quatUpY(lSh.getPhysicsRotation())
			rRshY = quatUpY(rSh.getPhysicsRotation())
			cosKnee = computeMeanCosKneeFromTrackers(lTh, rTh, lSh, rSh)
		}

		if (hmdOffHeadIn == null && useBusR) {
			offH = stepOffHead(
				dtS = dt,
				phX = phX,
				phY = phY,
				phZ = phZ,
				hasQHmd = hasQHmd,
				qhX = qhX,
				qhY = qhY,
				qhZ = qhZ,
				qhW = qhW,
				hmdAgeOk = hmdAgeOk,
				rAdj81 = sharedBus.rAdjLatest,
				aF27 = sharedBus.aF,
				ahF3 = sharedBus.ahF,
				chUsable = sharedBus.slotUsable[2],
				hmdUsable = sharedBus.hmdSvfUsable,
			)
		}

		stepDirect(
			dtS = dt,
			phX = phX,
			phY = phY,
			phZ = phZ,
			hasQHmd = hasQHmd,
			qhX = qhX,
			qhY = qhY,
			qhZ = qhZ,
			qhW = qhW,
			hmdAgeOk = hmdAgeOk,
			rHipY = rHipY,
			rWaistY = rWaistY,
			rChY = rChY,
			rLthY = rLthY,
			rRthY = rRthY,
			rLshY = rLshY,
			rRshY = rRshY,
			meanCosKneeIn = cosKnee,
			hmdOffHeadIn = offH,
		)
		return true
	}

	private fun rot3AngDeg(buf: DoubleArray, offA: Int, offB: Int): Double {
		var tr = 0.0
		for (m in 0 until 9) {
			tr += buf[offA + m] * buf[offB + m]
		}
		val c = (0.5 * (tr - 1.0)).coerceIn(-1.0, 1.0)
		return acos(c) * IkDefaults.RAD_TO_DEG
	}

	/**
	 * Native acyclic front-end HMD off-head detector (5 Hz pose + 25 Hz bus SVF4 -> 1 Hz eval).
	 * Strictly 0 B/tick heap allocations and flushed automatically when `dtS > 0.5 s` or non-finite.
	 */
	fun stepOffHead(
		dtS: Double,
		phX: Double,
		phY: Double,
		phZ: Double,
		hasQHmd: Boolean,
		qhX: Double,
		qhY: Double,
		qhZ: Double,
		qhW: Double,
		hmdAgeOk: Boolean,
		rAdj81: DoubleArray,
		aF27: DoubleArray,
		ahF3: DoubleArray,
		chUsable: Boolean,
		hmdUsable: Boolean,
	): Boolean {
		if (!dtS.isFinite() || dtS < 0.0 || dtS > 0.5) {
			oh5HzAccS = 0.0
			oh25HzAccS = 0.0
			oh5HzW = 0
			oh25HzW = 0
			hmdOffHead = false
			return false
		}
		val dt = dtS.coerceIn(0.0, 0.5)
		oh5HzAccS += dt
		oh25HzAccS += dt

		if (chUsable && hmdUsable) {
			val w25 = oh25HzW
			if (w25 == 0 || oh25HzAccS >= OH_25HZ_DT_S) {
				val cx = aF27[6]
				val cy = aF27[7]
				val cz = aF27[8]
				val hx = ahF3[0]
				val hy = ahF3[1]
				val hz = ahF3[2]
				if ((cx + cy + cz + hx + hy + hz).isFinite()) {
					oh25HzAccS = 0.0
					val sl25 = w25 % OH_25HZ_CAP
					oh25HzA2[sl25 * 2 + 0] = cx * cx + cy * cy + cz * cz
					oh25HzA2[sl25 * 2 + 1] = hx * hx + hy * hy + hz * hz
					oh25HzW = w25 + 1
				}
			}
		}

		val qn2 = qhX * qhX + qhY * qhY + qhZ * qhZ + qhW * qhW
		val hmdOk = hmdAgeOk &&
			hasQHmd &&
			(phX + phY + phZ + qhX + qhY + qhZ + qhW).isFinite() &&
			qn2.isFinite() &&
			qn2 > 1e-12
		if (hmdOk) {
			val w5 = oh5HzW
			if (w5 == 0 || oh5HzAccS >= OH_5HZ_DT_S) {
				var rOk = true
				for (bi in 0 until 4) {
					val slB = if (bi == 0) 0 else (bi + 1)
					val ro = slB * 9
					var s2 = 0.0
					for (m in 0 until 9) {
						val v = rAdj81[ro + m]
						if (!v.isFinite()) {
							rOk = false
							break
						}
						s2 += v * v
					}
					if (!rOk || s2 < 1.0) {
						rOk = false
						break
					}
				}
				if (rOk) {
					oh5HzAccS = 0.0
					val sl5 = w5 % OH_5HZ_CAP
					val pOff = sl5 * 3
					oh5HzP[pOff + 0] = phX
					oh5HzP[pOff + 1] = phY
					oh5HzP[pOff + 2] = phZ
					val invQ = 1.0 / sqrt(qn2)
					val qOff = sl5 * 4
					oh5HzQh[qOff + 0] = qhX * invQ
					oh5HzQh[qOff + 1] = qhY * invQ
					oh5HzQh[qOff + 2] = qhZ * invQ
					oh5HzQh[qOff + 3] = qhW * invQ
					for (bi in 0 until 4) {
						val slB = if (bi == 0) 0 else (bi + 1)
						val ro = slB * 9
						val dst = (sl5 * 4 + bi) * 9
						for (m in 0 until 9) {
							oh5HzRb[dst + m] = rAdj81[ro + m]
						}
					}
					val w5Next = w5 + 1
					oh5HzW = w5Next
					if (w5Next >= 25 && (w5Next % 5) == 0) {
						val n5 = if (w5Next < OH_5HZ_CAP) w5Next else OH_5HZ_CAP
						val r0 = (w5Next - n5) % OH_5HZ_CAP
						val p0Off = r0 * 3
						val px0 = oh5HzP[p0Off + 0]
						val py0 = oh5HzP[p0Off + 1]
						val pz0 = oh5HzP[p0Off + 2]
						val q0Off = r0 * 4
						val qh0x = oh5HzQh[q0Off + 0]
						val qh0y = oh5HzQh[q0Off + 1]
						val qh0z = oh5HzQh[q0Off + 2]
						val qh0w = oh5HzQh[q0Off + 3]
						var hd = 0.0
						var hr = 0.0
						var br = 0.0
						for (i in 1 until n5) {
							var r = r0 + i
							if (r >= OH_5HZ_CAP) r -= OH_5HZ_CAP
							val prOff = r * 3
							val dx = oh5HzP[prOff + 0] - px0
							val dy = oh5HzP[prOff + 1] - py0
							val dz = oh5HzP[prOff + 2] - pz0
							val dH = sqrt(dx * dx + dy * dy + dz * dz)
							if (dH > hd) hd = dH
							val qrOff = r * 4
							val aH = IkMath.quatAngleDeg(
								qh0x,
								qh0y,
								qh0z,
								qh0w,
								oh5HzQh[qrOff + 0],
								oh5HzQh[qrOff + 1],
								oh5HzQh[qrOff + 2],
								oh5HzQh[qrOff + 3],
							)
							if (aH > hr) hr = aH
							for (bi in 0 until 4) {
								val aB = rot3AngDeg(oh5HzRb, (r0 * 4 + bi) * 9, (r * 4 + bi) * 9)
								if (aB > br) br = aB
							}
						}
						val w25Tot = oh25HzW
						val n25 = if (w25Tot < OH_25HZ_CAP) w25Tot else OH_25HZ_CAP
						val cRms: Double
						val aRms: Double
						if (n25 >= 25) {
							val s25 = (w25Tot - n25) % OH_25HZ_CAP
							var scSq = 0.0
							var saSq = 0.0
							for (j in 0 until n25) {
								var rj = s25 + j
								if (rj >= OH_25HZ_CAP) rj -= OH_25HZ_CAP
								scSq += oh25HzA2[rj * 2 + 0]
								saSq += oh25HzA2[rj * 2 + 1]
							}
							cRms = sqrt(scSq / n25.toDouble())
							aRms = sqrt(saSq / n25.toDouble())
						} else {
							cRms = 0.0
							aRms = 0.0
						}
						hmdOffHead = (hd < 0.03 && hr < 2.0 && (cRms >= 0.18 || br > 12.0)) ||
							(n25 >= 25 && cRms >= 0.25 && aRms < 0.04)
					}
				}
			}
		}
		return hmdOffHead
	}

	/**
	 * Deterministic acyclic direct step reading body `rAdj81` and `FrontEndSignalBus` SVF4 outputs.
	 */
	fun stepFromRAdjAndBus(
		dtS: Double,
		phX: Double,
		phY: Double,
		phZ: Double,
		hasQHmd: Boolean,
		qhX: Double,
		qhY: Double,
		qhZ: Double,
		qhW: Double,
		hmdAgeOk: Boolean,
		rAdj81: DoubleArray,
		hasWaist: Boolean,
		sharedBus: FrontEndSignalBus,
	) {
		val offH = stepOffHead(
			dtS = dtS,
			phX = phX,
			phY = phY,
			phZ = phZ,
			hasQHmd = hasQHmd,
			qhX = qhX,
			qhY = qhY,
			qhZ = qhZ,
			qhW = qhW,
			hmdAgeOk = hmdAgeOk,
			rAdj81 = rAdj81,
			aF27 = sharedBus.aF,
			ahF3 = sharedBus.ahF,
			chUsable = sharedBus.slotUsable[2],
			hmdUsable = sharedBus.hmdSvfUsable,
		)
		val rHipY = rAdj81[4]
		val rWaistY = if (hasWaist) rAdj81[13] else rHipY
		val rChY = rAdj81[22]
		val rLthY = rAdj81[31]
		val rRthY = rAdj81[40]
		val rLshY = rAdj81[49]
		val rRshY = rAdj81[58]
		val cosL = rAdj81[28] * rAdj81[46] + rAdj81[31] * rAdj81[49] + rAdj81[34] * rAdj81[52]
		val cosR = rAdj81[37] * rAdj81[55] + rAdj81[40] * rAdj81[58] + rAdj81[43] * rAdj81[61]
		stepDirect(
			dtS = dtS,
			phX = phX,
			phY = phY,
			phZ = phZ,
			hasQHmd = hasQHmd,
			qhX = qhX,
			qhY = qhY,
			qhZ = qhZ,
			qhW = qhW,
			hmdAgeOk = hmdAgeOk,
			rHipY = rHipY,
			rWaistY = rWaistY,
			rChY = rChY,
			rLthY = rLthY,
			rRthY = rRthY,
			rLshY = rLshY,
			rRshY = rRshY,
			meanCosKneeIn = 0.5 * (cosL + cosR),
			hmdOffHeadIn = offH,
		)
	}

	private fun computeMeanCosKneeFromTrackers(
		lTh: dev.slimevr.tracking.trackers.Tracker,
		rTh: dev.slimevr.tracking.trackers.Tracker,
		lSh: dev.slimevr.tracking.trackers.Tracker,
		rSh: dev.slimevr.tracking.trackers.Tracker,
	): Double {
		IkMath.quatToMat3(lTh.getPhysicsRotation(), rScratch, 0)
		IkMath.quatToMat3(rTh.getPhysicsRotation(), rScratch, 9)
		IkMath.quatToMat3(lSh.getPhysicsRotation(), rScratch, 18)
		IkMath.quatToMat3(rSh.getPhysicsRotation(), rScratch, 27)
		val cosL = rScratch[1] * rScratch[19] + rScratch[4] * rScratch[22] + rScratch[7] * rScratch[25]
		val cosR = rScratch[10] * rScratch[28] + rScratch[13] * rScratch[31] + rScratch[16] * rScratch[34]
		return 0.5 * (cosL + cosR)
	}

	/**
	 * Deterministic yaw-invariant step used by both live `updateFromSkeleton` and standalone unit tests.
	 */
	@JvmOverloads
	fun stepDirect(
		dtS: Double,
		phX: Double,
		phY: Double,
		phZ: Double,
		hasQHmd: Boolean,
		qhX: Double,
		qhY: Double,
		qhZ: Double,
		qhW: Double,
		hmdAgeOk: Boolean,
		rHipY: Double,
		rWaistY: Double,
		rChY: Double,
		rLthY: Double,
		rRthY: Double,
		rLshY: Double,
		rRshY: Double,
		meanCosKneeIn: Double = 1.0,
		hmdOffHeadIn: Boolean = hmdOffHead,
	) {
		hmdOffHead = hmdOffHeadIn
		rUpY[0] = if (rHipY.isFinite()) rHipY else 0.0
		rUpY[1] = if (rWaistY.isFinite()) rWaistY else rUpY[0]
		rUpY[2] = if (rChY.isFinite()) rChY else 0.0
		rUpY[3] = if (rLthY.isFinite()) rLthY else 0.0
		rUpY[4] = if (rRthY.isFinite()) rRthY else 0.0
		rUpY[5] = if (rLshY.isFinite()) rLshY else 0.0
		rUpY[6] = if (rRshY.isFinite()) rRshY else 0.0
		meanCosKnee = if (meanCosKneeIn.isFinite()) meanCosKneeIn.coerceIn(-1.0, 1.0) else 1.0

		val dt = if (dtS.isFinite()) dtS.coerceIn(0.0, 0.5) else 0.0
		hmdMoveClockS += dt

		val qn2 = qhX * qhX + qhY * qhY + qhZ * qhZ + qhW * qhW
		val qValid = hasQHmd &&
			qhX.isFinite() &&
			qhY.isFinite() &&
			qhZ.isFinite() &&
			qhW.isFinite() &&
			qn2.isFinite() &&
			qn2 > 1e-12
		val pFinite = phX.isFinite() && phY.isFinite() && phZ.isFinite()

		var anchorMovedThisTick = false
		if (pFinite && hmdAgeOk) {
			if (!hasHmdAnchor) {
				hmdAnchorPos[0] = phX
				hmdAnchorPos[1] = phY
				hmdAnchorPos[2] = phZ
				if (qValid) {
					hmdAnchorQ[0] = qhX
					hmdAnchorQ[1] = qhY
					hmdAnchorQ[2] = qhZ
					hmdAnchorQ[3] = qhW
				} else {
					hmdAnchorQ[0] = 0.0
					hmdAnchorQ[1] = 0.0
					hmdAnchorQ[2] = 0.0
					hmdAnchorQ[3] = 1.0
				}
				hasHmdAnchor = true
			} else {
				val dx = phX - hmdAnchorPos[0]
				val dy = phY - hmdAnchorPos[1]
				val dz = phZ - hmdAnchorPos[2]
				val dist = sqrt(dx * dx + dy * dy + dz * dz)
				val angDeg = if (qValid) {
					IkMath.quatAngleDeg(
						qhX,
						qhY,
						qhZ,
						qhW,
						hmdAnchorQ[0],
						hmdAnchorQ[1],
						hmdAnchorQ[2],
						hmdAnchorQ[3],
					)
				} else {
					0.0
				}
				if (dist > 0.002 || angDeg > 0.5) {
					hmdAnchorPos[0] = phX
					hmdAnchorPos[1] = phY
					hmdAnchorPos[2] = phZ
					if (qValid) {
						hmdAnchorQ[0] = qhX
						hmdAnchorQ[1] = qhY
						hmdAnchorQ[2] = qhZ
						hmdAnchorQ[3] = qhW
					}
					lastHmdMoveClockS = hmdMoveClockS
					anchorMovedThisTick = true
				}
			}

			if (!hasHmdVelAnchor) {
				setVelAnchor(phX, phY, phZ, qValid, qhX, qhY, qhZ, qhW)
				hmdSpdLatest = 0.0
				hmdRotDegSLatest = 0.0
			} else {
				val dWin = hmdMoveClockS - hmdVelAnchorClockS
				if (dWin >= 0.20) {
					val dx = phX - hmdVelAnchorPos[0]
					val dy = phY - hmdVelAnchorPos[1]
					val dz = phZ - hmdVelAnchorPos[2]
					hmdSpdLatest = sqrt(dx * dx + dy * dy + dz * dz) / dWin
					hmdRotDegSLatest = if (qValid) {
						IkMath.quatAngleDeg(
							qhX,
							qhY,
							qhZ,
							qhW,
							hmdVelAnchorQ[0],
							hmdVelAnchorQ[1],
							hmdVelAnchorQ[2],
							hmdVelAnchorQ[3],
						) /
							dWin
					} else {
						0.0
					}
					setVelAnchor(phX, phY, phZ, qValid, qhX, qhY, qhZ, qhW)
				}
			}
		}

		val sinceMove = hmdMoveClockS - lastHmdMoveClockS
		hmdMovedRecently = sinceMove <= 2.0
		hmdMovingNow = sinceMove <= 0.60
		hmdLive = hmdAgeOk && (hmdRotDegSLatest > 0.8 || hmdSpdLatest > 0.015)

		val hmdPosValid = pFinite &&
			(phX * phX + phY * phY + phZ * phZ > 1e-6) &&
			(phY > 0.8 || hmdMovedRecently || hmdLive)

		val rh = rUpY[0]
		val rc = rUpY[2]
		val rlt = rUpY[3]
		val rrt = rUpY[4]
		val rls = rUpY[5]
		val rrs = rUpY[6]

		strictUpright = (rh > 0.90 && rc > 0.90 && rlt > 0.88 && rrt > 0.88 && rls > 0.80 && rrs > 0.80)
		veryUpright = (
			rh > VERY_UPRIGHT_THRESH &&
				rc > VERY_UPRIGHT_THRESH &&
				rlt > VERY_UPRIGHT_THRESH &&
				rrt > VERY_UPRIGHT_THRESH &&
				rls > 0.85 &&
				rrs > 0.85
			)
		pLyingOrient = computePLyingOrient(rh, rc, rlt, rrt)

		val eye = expectedEyeHM
		val stepBand = Y_STEP_FRAC * eye

		// Unified tau = 15 s standing height EMA (cold start + steady adaptation)
		if (hmdAgeOk && hmdPosValid && !hmdOffHead && veryUpright) {
			if (yStandSamples < 50) {
				if ((yStandSamples < 5 && phY > 0.25) || hmdMovedRecently || hmdLive) {
					yStandM = if (yStandSamples == 0) phY else 0.9 * yStandM + 0.1 * phY
					yStandSamples++
				}
			} else if ((hmdMovedRecently || hmdLive) && phY >= yStandM - stepBand) {
				val alpha = (1.0 - exp(-dt / Y_STAND_TAU_S)).coerceIn(0.0, 0.05)
				yStandM += alpha * (phY - yStandM)
			}
		}

		// Unified Guardian-floor step-reanchor (tightest AHR guard: 2.5 s dwell + distinctMoves >= 2)
		if (yStandSamples >= 5) {
			if (!hmdAgeOk || !hmdPosValid || !strictUpright || hmdOffHead || abs(phY - yStandM) <= stepBand) {
				resetYStepCandidate()
			} else if (!hmdMovingNow) {
				yStepFrozenS += dt
				if (yStepFrozenS > 1.0) {
					resetYStepCandidate()
				}
			} else {
				yStepFrozenS = 0.0
				if (veryUpright) {
					if (yStepCount > 0 && abs(phY - yStepSumY / yStepCount) > Y_STEP_CLUSTER_M) {
						yStepDwellS = dt
						yStepSumY = phY
						yStepCount = 1
						yStepDistinctMoves = if (anchorMovedThisTick) 1 else 0
					} else {
						yStepDwellS += dt
						yStepSumY += phY
						yStepCount++
						if (anchorMovedThisTick) {
							yStepDistinctMoves++
						}
					}
					if (yStepDwellS >= Y_STEP_DWELL_S && yStepCount > 0 && yStepDistinctMoves >= Y_STEP_MIN_MOVES) {
						yStandM = yStepSumY / yStepCount
						yStandSamples = max(yStandSamples, 50)
						resetYStepCandidate()
					}
				}
			}
		} else {
			resetYStepCandidate()
		}

		hmdYDropM = if (pFinite) yStandM - phY else 0.0
		hmdHeightRatio = if (yStandValid && pFinite) 1.0 - (yStandM - phY) / eye else 1.0

		// Consumer upright predicates
		val otpeHeightOk = !yStandValid || (pFinite && phY >= yStandM - 0.16 * eye)
		val minUpperUp = min(min(rh, rc), min(rlt, rrt))
		val maxShinUp = max(rls, rrs)
		uprightOtpe = otpeHeightOk && minUpperUp >= 0.65 && maxShinUp >= 0.45

		val ahrBaseOk = pFinite && (phY >= yStandM - 0.22 * eye) && rc >= 0.78 && rh >= 0.78
		val bothLegs = (min(rlt, rrt) >= 0.65) && (max(rls, rrs) >= 0.45)
		val oneLegStance = pFinite &&
			(phY >= yStandM - 0.12 * eye) &&
			((rlt >= 0.80 && rls >= 0.65) || (rrt >= 0.80 && rrs >= 0.65))
		uprightAhr = ahrBaseOk && (bothLegs || oneLegStance)

		stepSeq++
	}

	private fun setVelAnchor(
		phX: Double,
		phY: Double,
		phZ: Double,
		qValid: Boolean,
		qhX: Double,
		qhY: Double,
		qhZ: Double,
		qhW: Double,
	) {
		hmdVelAnchorPos[0] = phX
		hmdVelAnchorPos[1] = phY
		hmdVelAnchorPos[2] = phZ
		if (qValid) {
			hmdVelAnchorQ[0] = qhX
			hmdVelAnchorQ[1] = qhY
			hmdVelAnchorQ[2] = qhZ
			hmdVelAnchorQ[3] = qhW
		} else {
			hmdVelAnchorQ[0] = 0.0
			hmdVelAnchorQ[1] = 0.0
			hmdVelAnchorQ[2] = 0.0
			hmdVelAnchorQ[3] = 1.0
		}
		hmdVelAnchorClockS = hmdMoveClockS
		hasHmdVelAnchor = true
	}
}

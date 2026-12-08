package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

/**
 * Shared 200 Hz strictly pre-heading front-end signal bus (Batch 2 B2.2 + B2.4 partial).
 *
 * Computes once per pose tick (0 B/tick heap allocations, pure leaf in `ik` package):
 *  - Cervical neck pivot `p_neck = p_hmd + headShift * R_h[:,2] - neckLength * R_h[:,1]`
 *  - 40 ms HMD angular-rate EMA `wHmdEmaDegS` and `hmdTurnOk = (wHmdEmaDegS <= 180 deg/s)`
 *  - Exact 4-pole critically-damped 3.0 Hz SVF4 on HMD `p_neck` (`ahF[3]`)
 *  - Exact 4-pole critically-damped 3.0 Hz SVF4 on 9 pre-heading body slots (`aF[27]`, `kF[81]`)
 *
 * Physics boundaries (STRICT):
 *  - HMD `p_neck` SVF4 and `wHmdEmaDegS` step independently of body-slot staleness so a stale
 *    body tracker never starves `TrackerAccelPolarityMonitor`.
 *  - Strictly pre-heading (`Tracker.getPhysicsRotation()` + `getWorldAdjustedAccel()`):
 *    `HighDisturbanceTrackerFilter` (post-heading K9Svf4Bank + curRNk), `OnlineMountingEstimator`
 *    (50 Hz Butterworth TPT-SVF), and `BackgroundReferenceEstimator` (lazy arena `p_nk`) remain
 *    physically decoupled.
 */
class FrontEndSignalBus {
	companion object {
		const val NUM_SLOTS = 9
		const val CHANNELS_PER_SLOT = 12
		const val TOTAL_CHANNELS = NUM_SLOTS * CHANNELS_PER_SLOT

		const val FC_HZ = 3.0
		const val WC = 2.0 * PI * FC_HZ
		const val WC2 = WC * WC

		const val MAX_DT_S = 0.25
		const val MAX_AGE_MS = 50.0
		const val STALE_RECOVERY_WARMUP_S = 0.25
		const val MAX_W_HMD_DEG_S = 180.0
		private const val DENORMAL_FLUSH_THRESH = 1e-20

		@JvmStatic
		fun rateAdaptiveHardAgeMs(dtS: Double): Double {
			if (!dtS.isFinite() || dtS <= 0.0 || dtS > MAX_DT_S) return MAX_AGE_MS
			return (3.0 * (dtS * 1000.0) + 20.0).coerceIn(MAX_AGE_MS, 120.0)
		}

		private fun flushDenormal(v: Double): Double = if (abs(v) < DENORMAL_FLUSH_THRESH) 0.0 else v
	}

	// Head-neck geometry (metres)
	var headShiftM: Double = 0.10
		private set
	var neckLengthM: Double = 0.10
		private set

	// HMD front-end kinematics & 3.0 Hz Crit4 SVF4 state
	var wHmdEmaDegS: Double = 0.0
		private set
	var hmdStaleHoldDtS: Double = 0.0
		private set
	var hmdWarmupRemainingS: Double = 0.0
		private set
	var hmdMaxAgeMs: Double = MAX_AGE_MS
		private set
	var hmdAgeMs: Double = 0.0
		private set
	var hmdSvfInitialized: Boolean = false
		private set
	var hasPrevHmdOmegaQ: Boolean = false
		private set
	var hmdTurnOk: Boolean = false
		private set
	var hmdSvfUsable: Boolean = false
		private set
	var hmdFresh: Boolean = false
		private set
	var hasQHmd: Boolean = false
		private set
	var hasPositionalHmd: Boolean = false
		private set
	var hmdInvalidInput: Boolean = false
		private set

	val rHmd = DoubleArray(9)
	val pHmd = DoubleArray(3)
	val pNeck = DoubleArray(3)
	val qHmd = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
	private val prevHmdOmegaQ = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
	private val phPrev = DoubleArray(3)
	private val py1 = DoubleArray(3)
	private val py2 = DoubleArray(3)
	private val py3 = DoubleArray(3)
	private val py4 = DoubleArray(3)
	val ahF = DoubleArray(3)

	// Body 9-slot pre-heading 3.0 Hz Crit4 SVF4 state
	var lastTickNs: Long = 0L
		private set
	var lastStepDtS: Double = 0.0
		private set
	var stepSeq: Long = 0L
		private set
	var svfUsableSlotMask: Int = 0
		private set
	var hasWaist: Boolean = true
		private set
	var hasLeftArm: Boolean = false
		private set
	var hasRightArm: Boolean = false
		private set
	var anyCoreFresh: Boolean = false
		private set
	var anyActiveCoreStale: Boolean = false
		private set
	var hasInvalidInput: Boolean = false
		private set

	val xNow = DoubleArray(TOTAL_CHANNELS)
	private val xPrev = DoubleArray(TOTAL_CHANNELS)
	private val y1 = DoubleArray(TOTAL_CHANNELS)
	private val y2 = DoubleArray(TOTAL_CHANNELS)
	private val y3 = DoubleArray(TOTAL_CHANNELS)
	private val y4 = DoubleArray(TOTAL_CHANNELS)
	val aF = DoubleArray(NUM_SLOTS * 3)
	val kF = DoubleArray(NUM_SLOTS * 9)
	val rAdjLatest = DoubleArray(NUM_SLOTS * 9)

	val slotAgeMs = DoubleArray(NUM_SLOTS)
	val slotMaxAgeMs = DoubleArray(NUM_SLOTS) { MAX_AGE_MS }
	val slotStaleHoldDtS = DoubleArray(NUM_SLOTS)
	val slotWarmupRemainingS = DoubleArray(NUM_SLOTS)
	val slotInitialized = BooleanArray(NUM_SLOTS)
	val slotFresh = BooleanArray(NUM_SLOTS)
	val slotUsable = BooleanArray(NUM_SLOTS)
	val slotExcludedFromRigStale = BooleanArray(NUM_SLOTS)

	init {
		reset()
	}

	fun setHeadNeckOffsets(headShift: Double, neckLength: Double) {
		if (headShift.isFinite() && headShift in 0.0..0.25) {
			headShiftM = headShift
		}
		if (neckLength.isFinite() && neckLength in 0.0..0.25) {
			neckLengthM = neckLength
		}
	}

	fun reset() {
		resetContinuity()
		headShiftM = 0.10
		neckLengthM = 0.10
		hasWaist = true
		hasLeftArm = false
		hasRightArm = false
	}

	fun resetContinuity() {
		lastTickNs = 0L
		lastStepDtS = 0.0
		stepSeq = 0L

		wHmdEmaDegS = 0.0
		hmdStaleHoldDtS = 0.0
		hmdWarmupRemainingS = 0.0
		hmdMaxAgeMs = MAX_AGE_MS
		hmdAgeMs = 0.0
		hmdSvfInitialized = false
		hasPrevHmdOmegaQ = false
		hmdTurnOk = false
		hmdSvfUsable = false
		hmdFresh = false
		hasQHmd = false
		hasPositionalHmd = false
		hmdInvalidInput = false

		rHmd.fill(0.0)
		rHmd[0] = 1.0
		rHmd[4] = 1.0
		rHmd[8] = 1.0
		pHmd.fill(0.0)
		pNeck.fill(0.0)
		qHmd[0] = 0.0
		qHmd[1] = 0.0
		qHmd[2] = 0.0
		qHmd[3] = 1.0
		prevHmdOmegaQ[0] = 0.0
		prevHmdOmegaQ[1] = 0.0
		prevHmdOmegaQ[2] = 0.0
		prevHmdOmegaQ[3] = 1.0
		phPrev.fill(0.0)
		py1.fill(0.0)
		py2.fill(0.0)
		py3.fill(0.0)
		py4.fill(0.0)
		ahF.fill(0.0)

		svfUsableSlotMask = 0
		anyCoreFresh = false
		anyActiveCoreStale = false
		hasInvalidInput = false
		xNow.fill(0.0)
		xPrev.fill(0.0)
		y1.fill(0.0)
		y2.fill(0.0)
		y3.fill(0.0)
		y4.fill(0.0)
		aF.fill(0.0)
		kF.fill(0.0)
		rAdjLatest.fill(0.0)
		slotAgeMs.fill(0.0)
		slotMaxAgeMs.fill(MAX_AGE_MS)
		slotStaleHoldDtS.fill(0.0)
		slotWarmupRemainingS.fill(0.0)
		slotInitialized.fill(false)
		slotFresh.fill(false)
		slotUsable.fill(false)
		slotExcludedFromRigStale.fill(false)
	}

	/**
	 * Resets SVF4 continuity and outputs for a single body slot (e.g. on runtime accel polarity
	 * quarantine or fix commit) without disturbing healthy unrelated slots or HMD continuity.
	 */
	fun resetSlot(slot: Int) {
		if (slot !in 0 until NUM_SLOTS) return
		val base = slot * CHANNELS_PER_SLOT
		xNow.fill(0.0, base, base + CHANNELS_PER_SLOT)
		xPrev.fill(0.0, base, base + CHANNELS_PER_SLOT)
		y1.fill(0.0, base, base + CHANNELS_PER_SLOT)
		y2.fill(0.0, base, base + CHANNELS_PER_SLOT)
		y3.fill(0.0, base, base + CHANNELS_PER_SLOT)
		y4.fill(0.0, base, base + CHANNELS_PER_SLOT)
		aF.fill(0.0, slot * 3, (slot + 1) * 3)
		kF.fill(0.0, slot * 9, (slot + 1) * 9)
		slotInitialized[slot] = false
		slotStaleHoldDtS[slot] = 0.0
		slotWarmupRemainingS[slot] = STALE_RECOVERY_WARMUP_S
		slotUsable[slot] = false
		svfUsableSlotMask = svfUsableSlotMask and (1 shl slot).inv()
	}

	/**
	 * Steps ONLY the HMD cervical `p_neck`, 40 ms omega EMA, and 3.0 Hz Crit4 SVF4.
	 * Runs independently of body-slot staleness (also used as standalone fallback by
	 * `TrackerAccelPolarityMonitor`).
	 */
	fun stepHmdOnly(
		dt: Double,
		pHmd3: DoubleArray,
		hasQHmdIn: Boolean,
		qhX: Double,
		qhY: Double,
		qhZ: Double,
		qhW: Double,
		hmdFreshIn: Boolean,
		hmdAgeMsIn: Double = 0.0,
	): Boolean {
		hmdAgeMs = hmdAgeMsIn
		val pValid = pHmd3.size >= 3 &&
			pHmd3[0].isFinite() &&
			pHmd3[1].isFinite() &&
			pHmd3[2].isFinite()
		val qValid = if (hasQHmdIn) {
			val qn2 = qhX * qhX + qhY * qhY + qhZ * qhZ + qhW * qhW
			qhX.isFinite() && qhY.isFinite() && qhZ.isFinite() && qhW.isFinite() && qn2.isFinite() && qn2 > 1e-24
		} else {
			true
		}
		val freshOk = hmdFreshIn && pValid && qValid && dt.isFinite() && dt >= 0.0
		hmdFresh = freshOk
		hasQHmd = hasQHmdIn && qValid

		if (!freshOk) {
			if (hmdSvfInitialized && dt.isFinite() && dt > 0.0) {
				hmdStaleHoldDtS = min(MAX_DT_S + 1.0, hmdStaleHoldDtS + dt)
			}
			if (hmdStaleHoldDtS > MAX_DT_S || !dt.isFinite() || dt < 0.0) {
				hmdSvfInitialized = false
				hasPrevHmdOmegaQ = false
				wHmdEmaDegS = 0.0
				hmdWarmupRemainingS = STALE_RECOVERY_WARMUP_S
			}
			hmdSvfUsable = false
			hmdTurnOk = false
			return false
		}

		pHmd[0] = pHmd3[0]
		pHmd[1] = pHmd3[1]
		pHmd[2] = pHmd3[2]
		if (hasQHmd) {
			qHmd[0] = qhX
			qHmd[1] = qhY
			qHmd[2] = qhZ
			qHmd[3] = qhW
			IkMath.quatToMat3(qhX, qhY, qhZ, qhW, rHmd, 0)
			pNeck[0] = pHmd[0] + headShiftM * rHmd[2] - neckLengthM * rHmd[1]
			pNeck[1] = pHmd[1] + headShiftM * rHmd[5] - neckLengthM * rHmd[4]
			pNeck[2] = pHmd[2] + headShiftM * rHmd[8] - neckLengthM * rHmd[7]
		} else {
			rHmd.fill(0.0)
			rHmd[0] = 1.0
			rHmd[4] = 1.0
			rHmd[8] = 1.0
			pNeck[0] = pHmd[0]
			pNeck[1] = pHmd[1]
			pNeck[2] = pHmd[2]
		}

		val holdDt = hmdStaleHoldDtS
		hmdStaleHoldDtS = 0.0
		val hmdDt = if (holdDt > 0.0) dt + holdDt else dt
		val needSeed = !hmdSvfInitialized || hmdDt <= 0.0 || hmdDt > MAX_DT_S

		if (hasQHmd) {
			if (needSeed || !hasPrevHmdOmegaQ) {
				prevHmdOmegaQ[0] = qhX
				prevHmdOmegaQ[1] = qhY
				prevHmdOmegaQ[2] = qhZ
				prevHmdOmegaQ[3] = qhW
				hasPrevHmdOmegaQ = true
				wHmdEmaDegS = 0.0
			} else if (hmdDt > 1e-4) {
				val instDegS = min(
					2000.0,
					IkMath.quatAngleDeg(
						qhX,
						qhY,
						qhZ,
						qhW,
						prevHmdOmegaQ[0],
						prevHmdOmegaQ[1],
						prevHmdOmegaQ[2],
						prevHmdOmegaQ[3],
					) /
						hmdDt,
				)
				prevHmdOmegaQ[0] = qhX
				prevHmdOmegaQ[1] = qhY
				prevHmdOmegaQ[2] = qhZ
				prevHmdOmegaQ[3] = qhW
				val alpha = hmdDt / (0.04 + hmdDt)
				wHmdEmaDegS += alpha * (instDegS - wHmdEmaDegS)
			}
			hmdTurnOk = wHmdEmaDegS <= MAX_W_HMD_DEG_S
		} else {
			hasPrevHmdOmegaQ = false
			wHmdEmaDegS = 0.0
			hmdTurnOk = true
		}

		if (needSeed) {
			for (i in 0 until 3) {
				val v = pNeck[i]
				phPrev[i] = v
				py1[i] = v
				py2[i] = v
				py3[i] = v
				py4[i] = v
				ahF[i] = 0.0
			}
			hmdSvfInitialized = true
			hmdWarmupRemainingS = STALE_RECOVERY_WARMUP_S
			hmdSvfUsable = false
			return false
		}

		val a = WC * hmdDt
		val e = exp(-a)
		val a2 = 0.5 * a * a
		val a3 = a2 * a / 3.0
		for (i in 0 until 3) {
			val pn = pNeck[i]
			val pu = 0.5 * (phPrev[i] + pn)
			phPrev[i] = pn
			val pe1 = py1[i] - pu
			val pe2 = py2[i] - pu
			val pe3 = py3[i] - pu
			val pe4 = py4[i] - pu
			val ny1 = flushDenormal(pu + e * pe1)
			val ny2 = flushDenormal(pu + e * (pe2 + a * pe1))
			val ny3 = flushDenormal(pu + e * (pe3 + a * pe2 + a2 * pe1))
			val ny4 = flushDenormal(pu + e * (pe4 + a * pe3 + a2 * pe2 + a3 * pe1))
			py1[i] = ny1
			py2[i] = ny2
			py3[i] = ny3
			py4[i] = ny4
			ahF[i] = flushDenormal(WC2 * (ny2 - 2.0 * ny3 + ny4))
		}
		if (hmdWarmupRemainingS > 0.0) {
			hmdWarmupRemainingS = max(0.0, hmdWarmupRemainingS - dt)
		}
		hmdSvfUsable = hmdWarmupRemainingS <= 0.0
		return hmdSvfUsable
	}

	/**
	 * Live 200 Hz entry point called once per tick in `IkHeadingManager.onSkeletonPreUpdate`.
	 * Strictly pre-heading and zero heap allocations per tick.
	 */
	@JvmOverloads
	fun updateFromSkeleton(skeleton: HumanSkeleton, nowNs: Long = System.nanoTime()): Boolean {
		if (skeleton.getPauseTracking()) return false
		val hpm = skeleton.humanPoseManager
		setHeadNeckOffsets(
			headShift = hpm.getOffset(SkeletonConfigOffsets.HEAD).toDouble(),
			neckLength = hpm.getOffset(SkeletonConfigOffsets.NECK).toDouble(),
		)

		val dt = if (lastTickNs == 0L) {
			lastTickNs = nowNs
			0.0
		} else {
			val d = (nowNs - lastTickNs) * 1e-9
			lastTickNs = nowNs
			d
		}
		lastStepDtS = dt
		if (!dt.isFinite() || dt < 0.0) {
			resetContinuity()
			lastTickNs = nowNs
			return false
		}

		// 1. Pack & step HMD independently of body tracker staleness
		val head = skeleton.headTracker
		hmdMaxAgeMs = if (head != null) IkDefaults.hardPacketAgeMs(head) else MAX_AGE_MS
		hasPositionalHmd = (head != null && head.status.sendData && head.hasPosition && head.hasRotation)
		var hAgeMs = if (hasPositionalHmd) {
			val ldt = head!!.lastDataTickNs
			if (ldt > 0L) max(0.0, (nowNs - ldt) * 1e-6) else 0.0
		} else {
			1e9
		}
		var hasQ = false
		var qx = 0.0
		var qy = 0.0
		var qz = 0.0
		var qw = 1.0
		var hInvalid = false
		if (head != null) {
			val ph = head.position
			val qh = head.getRotation()
			val phValid = IkMath.isFiniteVec3(ph)
			val qhValid = IkMath.isFiniteNonZeroQuat(qh)
			if (qhValid) {
				hasQ = true
				qx = qh.x.toDouble()
				qy = qh.y.toDouble()
				qz = qh.z.toDouble()
				qw = qh.w.toDouble()
			}
			if (phValid && qhValid) {
				pHmd[0] = ph.x.toDouble()
				pHmd[1] = ph.y.toDouble()
				pHmd[2] = ph.z.toDouble()
			} else {
				hInvalid = true
				if (hasPositionalHmd) hAgeMs = 1e9
			}
		} else {
			pHmd[0] = 0.0
			pHmd[1] = 0.0
			pHmd[2] = 0.0
		}
		hmdInvalidInput = hInvalid
		val hFresh = hasPositionalHmd && !hInvalid && (hAgeMs <= hmdMaxAgeMs)
		stepHmdOnly(dt, pHmd, hasQ, qx, qy, qz, qw, hFresh, hAgeMs)

		// 2. Pack & step 9 body slots (B2.7 liveTracker guard on WAIST disconnect)
		val hipLive = IkDefaults.liveTracker(skeleton.hipTracker)
		val waistLive = IkDefaults.liveTracker(skeleton.waistTracker)
		val pelvis = hipLive ?: waistLive ?: skeleton.hipTracker ?: skeleton.waistTracker
		val waist = if (hipLive != null) waistLive else null
		val chest = skeleton.chestTracker ?: skeleton.upperChestTracker
		val lTh = skeleton.leftUpperLegTracker
		val rTh = skeleton.rightUpperLegTracker
		val lSh = skeleton.leftLowerLegTracker
		val rSh = skeleton.rightLowerLegTracker
		val lUa = skeleton.leftUpperArmTracker
		val rUa = skeleton.rightUpperArmTracker

		val hasCore = pelvis != null && chest != null && lTh != null && rTh != null && lSh != null && rSh != null
		val sepWaist = (hipLive != null && waistLive != null)
		val lUaReady = (lUa != null && !lUa.needReset && lUa.status.sendData)
		val rUaReady = (rUa != null && !rUa.needReset && rUa.status.sendData)
		hasWaist = sepWaist
		hasLeftArm = lUaReady
		hasRightArm = rUaReady
		hasInvalidInput = hInvalid

		if (!hasCore) {
			anyCoreFresh = false
			anyActiveCoreStale = false
			slotFresh.fill(false)
			slotUsable.fill(false)
			svfUsableSlotMask = if (hmdSvfUsable) (1 shl 9) else 0
			stepSeq++
			return hmdSvfUsable
		}

		packBodySlot(0, pelvis, nowNs)
		packBodySlot(1, if (sepWaist && waist != null) waist else pelvis, nowNs)
		packBodySlot(2, chest, nowNs)
		packBodySlot(3, lTh, nowNs)
		packBodySlot(4, rTh, nowNs)
		packBodySlot(5, lSh, nowNs)
		packBodySlot(6, rSh, nowNs)
		if (lUaReady) packBodySlot(7, lUa, nowNs) else packAbsentBodySlot(7)
		if (rUaReady) packBodySlot(8, rUa, nowNs) else packAbsentBodySlot(8)

		stepBodySlots(dt, inputsPrevalidated = true)
		stepSeq++
		return (svfUsableSlotMask != 0)
	}

	/**
	 * Deterministic direct step for unit tests and offline verification.
	 */
	@JvmOverloads
	fun stepDirect(
		dt: Double,
		aWorld9x3: DoubleArray,
		rAdj9x9: DoubleArray,
		pHmd3: DoubleArray? = null,
		qHmd4: DoubleArray? = null,
		hmdFreshIn: Boolean = (pHmd3 != null),
		ageMs9: DoubleArray? = null,
		hmdAgeMsIn: Double = 0.0,
		hasWaistIn: Boolean = true,
		hasLeftArmIn: Boolean = true,
		hasRightArmIn: Boolean = true,
	): Boolean {
		lastStepDtS = dt
		if (!dt.isFinite() || dt < 0.0) {
			resetContinuity()
			return false
		}
		hasWaist = hasWaistIn
		hasLeftArm = hasLeftArmIn
		hasRightArm = hasRightArmIn
		val effMaxAgeMs = rateAdaptiveHardAgeMs(dt)
		slotMaxAgeMs.fill(effMaxAgeMs)
		slotExcludedFromRigStale.fill(false)
		hmdMaxAgeMs = effMaxAgeMs

		var invalid = false
		if (pHmd3 != null && (pHmd3.size < 3 || !pHmd3[0].isFinite() || !pHmd3[1].isFinite() || !pHmd3[2].isFinite())) {
			invalid = true
		}
		val hasQ = qHmd4 != null && qHmd4.size >= 4
		val qx = if (hasQ) qHmd4[0] else 0.0
		val qy = if (hasQ) qHmd4[1] else 0.0
		val qz = if (hasQ) qHmd4[2] else 0.0
		val qw = if (hasQ) qHmd4[3] else 1.0
		if (hasQ && !IkMath.isFiniteNonZeroQuat4(qHmd4, 0)) {
			invalid = true
		}
		hmdInvalidInput = invalid
		hasPositionalHmd = pHmd3 != null
		val hFresh = hmdFreshIn && pHmd3 != null && !invalid && (hmdAgeMsIn <= hmdMaxAgeMs)
		if (pHmd3 != null && pHmd3.size >= 3) {
			stepHmdOnly(dt, pHmd3, hasQ, qx, qy, qz, qw, hFresh, hmdAgeMsIn)
		} else {
			stepHmdOnly(dt, pHmd, false, 0.0, 0.0, 0.0, 1.0, false, 1e9)
		}

		for (i in 0 until NUM_SLOTS) {
			val aOff = i * 3
			val rOff = i * 9
			val base = i * CHANNELS_PER_SLOT
			val age = ageMs9?.get(i) ?: 0.0
			slotAgeMs[i] = age
			var finiteOk = aWorld9x3[aOff].isFinite() && aWorld9x3[aOff + 1].isFinite() && aWorld9x3[aOff + 2].isFinite()
			if (finiteOk) {
				for (m in 0 until 9) {
					if (!rAdj9x9[rOff + m].isFinite()) {
						finiteOk = false
						break
					}
				}
			}
			if (!finiteOk) {
				invalid = true
				rAdjLatest.fill(0.0, rOff, rOff + 9)
				slotAgeMs[i] = 1e9
			} else if (!(age <= effMaxAgeMs)) {
				rAdjLatest.fill(0.0, rOff, rOff + 9)
			} else {
				xNow[base + 0] = aWorld9x3[aOff + 0]
				xNow[base + 1] = aWorld9x3[aOff + 1]
				xNow[base + 2] = aWorld9x3[aOff + 2]
				System.arraycopy(rAdj9x9, rOff, xNow, base + 3, 9)
				System.arraycopy(rAdj9x9, rOff, rAdjLatest, rOff, 9)
			}
		}
		hasInvalidInput = invalid
		stepBodySlots(dt, inputsPrevalidated = !invalid)
		stepSeq++
		return (svfUsableSlotMask != 0)
	}

	private fun packAbsentBodySlot(idx: Int) {
		val base = idx * CHANNELS_PER_SLOT
		xNow[base + 0] = 0.0
		xNow[base + 1] = 0.0
		xNow[base + 2] = 0.0
		for (i in 0 until 9) {
			val v = if (i == 0 || i == 4 || i == 8) 1.0 else 0.0
			xNow[base + 3 + i] = v
			rAdjLatest[idx * 9 + i] = v
		}
		slotMaxAgeMs[idx] = MAX_AGE_MS
		slotExcludedFromRigStale[idx] = true
		slotAgeMs[idx] = 0.0
	}

	private fun packBodySlot(idx: Int, tracker: Tracker, nowNs: Long) {
		val off = idx * 9
		val maxAge = IkDefaults.hardPacketAgeMs(tracker)
		slotMaxAgeMs[idx] = maxAge
		if (!tracker.status.sendData) {
			slotExcludedFromRigStale[idx] = true
			rAdjLatest.fill(0.0, off, off + 9)
			slotAgeMs[idx] = 1e9
			return
		}
		val excluded = !IkDefaults.isPhysicalImuWithAccel(tracker) || !tracker.accelPolarityTrusted
		slotExcludedFromRigStale[idx] = excluded
		val q = tracker.getPhysicsRotation()
		if (!IkMath.isFiniteNonZeroQuat(q)) {
			rAdjLatest.fill(0.0, off, off + 9)
			slotAgeMs[idx] = 1e9
			return
		}
		val ldt = tracker.lastDataTickNs
		val ageMs = if (ldt > 0L) max(0.0, (nowNs - ldt) * 1e-6) else 0.0
		if (excluded) {
			if (ageMs <= maxAge) {
				IkMath.quatToMat3(q, rAdjLatest, off)
			} else {
				rAdjLatest.fill(0.0, off, off + 9)
			}
			slotAgeMs[idx] = 1e9
			return
		}
		val aW = tracker.resetsHandler.getWorldAdjustedAccel(tracker.getAcceleration())
		if (!IkMath.isFiniteVec3(aW)) {
			rAdjLatest.fill(0.0, off, off + 9)
			slotAgeMs[idx] = 1e9
			return
		}
		slotAgeMs[idx] = ageMs
		if (!(ageMs <= maxAge)) {
			rAdjLatest.fill(0.0, off, off + 9)
			return
		}
		val base = idx * CHANNELS_PER_SLOT
		xNow[base + 0] = aW.x.toDouble()
		xNow[base + 1] = aW.y.toDouble()
		xNow[base + 2] = aW.z.toDouble()
		IkMath.quatToMat3(q, xNow, base + 3)
		System.arraycopy(xNow, base + 3, rAdjLatest, off, 9)
	}

	private fun stepBodySlots(dt: Double, inputsPrevalidated: Boolean) {
		var coreFresh = false
		var activeCoreStale = false
		for (t in 0 until NUM_SLOTS) {
			val active = when (t) {
				1 -> hasWaist
				7 -> hasLeftArm
				8 -> hasRightArm
				else -> true
			}
			val age = slotAgeMs[t]
			var f = active && age.isFinite() && age <= slotMaxAgeMs[t]
			if (f && !inputsPrevalidated) {
				val base = t * CHANNELS_PER_SLOT
				for (c in 0 until CHANNELS_PER_SLOT) {
					if (!xNow[base + c].isFinite()) {
						f = false
						break
					}
				}
			}
			slotFresh[t] = f
			if (t < 7 && active) {
				if (f) {
					coreFresh = true
				} else if (!slotExcludedFromRigStale[t]) {
					activeCoreStale = true
				}
			}
		}
		anyCoreFresh = coreFresh
		anyActiveCoreStale = activeCoreStale

		val validDt = dt.isFinite() && dt > 0.0 && dt <= MAX_DT_S
		val a = if (validDt) WC * dt else 0.0
		val e = if (validDt) exp(-a) else 1.0
		val a2 = 0.5 * a * a
		val a3 = a2 * a / 3.0

		val activeSlots = when {
			hasWaist && hasLeftArm && hasRightArm -> 9
			hasWaist && hasLeftArm -> 8
			hasWaist && !hasRightArm -> 7
			else -> -1
		}
		var contiguousSteady = validDt && activeSlots > 0
		if (contiguousSteady) {
			for (t in 0 until activeSlots) {
				if (!slotFresh[t] || !slotInitialized[t] || slotStaleHoldDtS[t] > 0.0 || slotWarmupRemainingS[t] > 0.0) {
					contiguousSteady = false
					break
				}
			}
		}

		var mask = 0
		if (contiguousSteady) {
			for (t in activeSlots until NUM_SLOTS) {
				if (slotInitialized[t]) {
					slotStaleHoldDtS[t] = min(MAX_DT_S + 1.0, slotStaleHoldDtS[t] + dt)
				}
				slotUsable[t] = false
				val aOff = t * 3
				val kOff = t * 9
				aF[aOff + 0] = 0.0
				aF[aOff + 1] = 0.0
				aF[aOff + 2] = 0.0
				for (m in 0 until 9) kF[kOff + m] = 0.0
			}
			stepSvf4ChannelRange(0, activeSlots * CHANNELS_PER_SLOT, a, e, a2, a3)
			for (t in 0 until activeSlots) {
				slotUsable[t] = true
				val base = t * CHANNELS_PER_SLOT
				val aOff = t * 3
				val kOff = t * 9
				aF[aOff + 0] = y4[base + 0]
				aF[aOff + 1] = y4[base + 1]
				aF[aOff + 2] = y4[base + 2]
				for (m in 0 until 9) {
					val c = base + 3 + m
					kF[kOff + m] = flushDenormal(WC2 * (y2[c] - 2.0 * y3[c] + y4[c]))
				}
			}
			mask = (1 shl activeSlots) - 1
		} else {
			for (t in 0 until NUM_SLOTS) {
				stepSingleBodySlot(t, dt, validDt, a, e, a2, a3)
				val u = slotFresh[t] && slotInitialized[t] && (slotWarmupRemainingS[t] <= 0.0) && validDt
				slotUsable[t] = u
				val aOff = t * 3
				val kOff = t * 9
				if (u) {
					mask = mask or (1 shl t)
					val base = t * CHANNELS_PER_SLOT
					aF[aOff + 0] = y4[base + 0]
					aF[aOff + 1] = y4[base + 1]
					aF[aOff + 2] = y4[base + 2]
					for (m in 0 until 9) {
						val c = base + 3 + m
						kF[kOff + m] = flushDenormal(WC2 * (y2[c] - 2.0 * y3[c] + y4[c]))
					}
				} else {
					aF[aOff + 0] = 0.0
					aF[aOff + 1] = 0.0
					aF[aOff + 2] = 0.0
					for (m in 0 until 9) kF[kOff + m] = 0.0
				}
			}
		}
		if (hmdSvfUsable) {
			mask = mask or (1 shl 9)
		}
		svfUsableSlotMask = mask
	}

	private fun stepSingleBodySlot(
		slot: Int,
		dt: Double,
		validDt: Boolean,
		a: Double,
		e: Double,
		a2: Double,
		a3: Double,
	) {
		val base = slot * CHANNELS_PER_SLOT
		if (!slotFresh[slot]) {
			if (slotInitialized[slot] && dt.isFinite() && dt > 0.0) {
				slotStaleHoldDtS[slot] = min(MAX_DT_S + 1.0, slotStaleHoldDtS[slot] + dt)
			}
			return
		}
		if (!slotInitialized[slot] || !validDt) {
			System.arraycopy(xNow, base, xPrev, base, CHANNELS_PER_SLOT)
			System.arraycopy(xNow, base, y1, base, CHANNELS_PER_SLOT)
			System.arraycopy(xNow, base, y2, base, CHANNELS_PER_SLOT)
			System.arraycopy(xNow, base, y3, base, CHANNELS_PER_SLOT)
			System.arraycopy(xNow, base, y4, base, CHANNELS_PER_SLOT)
			slotInitialized[slot] = true
			slotStaleHoldDtS[slot] = 0.0
			slotWarmupRemainingS[slot] = STALE_RECOVERY_WARMUP_S
			return
		}
		val holdDt = slotStaleHoldDtS[slot]
		slotStaleHoldDtS[slot] = 0.0
		val slotDt = if (holdDt > 0.0) dt + holdDt else dt
		if (holdDt > 0.0 && slotDt > MAX_DT_S) {
			System.arraycopy(xNow, base, xPrev, base, CHANNELS_PER_SLOT)
			System.arraycopy(xNow, base, y1, base, CHANNELS_PER_SLOT)
			System.arraycopy(xNow, base, y2, base, CHANNELS_PER_SLOT)
			System.arraycopy(xNow, base, y3, base, CHANNELS_PER_SLOT)
			System.arraycopy(xNow, base, y4, base, CHANNELS_PER_SLOT)
			slotWarmupRemainingS[slot] = STALE_RECOVERY_WARMUP_S
			return
		}
		val aa: Double
		val ee: Double
		val aa2: Double
		val aa3: Double
		if (holdDt > 0.0) {
			aa = WC * slotDt
			ee = exp(-aa)
			aa2 = 0.5 * aa * aa
			aa3 = aa2 * aa / 3.0
		} else {
			aa = a
			ee = e
			aa2 = a2
			aa3 = a3
		}
		stepSvf4ChannelRange(base, base + CHANNELS_PER_SLOT, aa, ee, aa2, aa3)
		if (slotWarmupRemainingS[slot] > 0.0) {
			slotWarmupRemainingS[slot] = max(0.0, slotWarmupRemainingS[slot] - dt)
		}
	}

	private fun stepSvf4ChannelRange(
		startCh: Int,
		endCh: Int,
		a: Double,
		e: Double,
		a2: Double,
		a3: Double,
	) {
		for (i in startCh until endCh) {
			val xn = xNow[i]
			val u = 0.5 * (xPrev[i] + xn)
			xPrev[i] = xn
			val e1 = y1[i] - u
			val e2 = y2[i] - u
			val e3 = y3[i] - u
			val e4 = y4[i] - u
			y1[i] = flushDenormal(u + e * e1)
			y2[i] = flushDenormal(u + e * (e2 + a * e1))
			y3[i] = flushDenormal(u + e * (e3 + a * e2 + a2 * e1))
			y4[i] = flushDenormal(u + e * (e4 + a * e3 + a2 * e2 + a3 * e1))
		}
	}
}

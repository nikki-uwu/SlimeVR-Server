package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import kotlin.math.PI
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

/**
 * Shared 200 Hz strictly pre-heading front-end signal bus (`alpha/v2`).
 * Computes HMD cervical `p_neck` + 3.0 Hz SVF4 and 9-slot body 3.0 Hz SVF4 once per tick (0 B/tick),
 * delegating SVF4 updates and `1e-20` FTZ to [DspFilters].
 */
class FrontEndSignalBus {
	companion object {
		const val NUM_SLOTS = 9
		const val CHANNELS_PER_SLOT = 12
		const val TOTAL_CHANNELS = NUM_SLOTS * CHANNELS_PER_SLOT

		const val FC_HZ = 3.0
		const val WC = 2.0 * PI * FC_HZ
		const val WC2 = WC * WC

		const val MAX_ACC_MPS2 = 35.0
		const val MAX_K_FROB = 250.0
		const val MAX_DT_S = 0.25
		const val MAX_AGE_MS = 50.0
		const val STALE_RECOVERY_WARMUP_S = 0.25
		const val MAX_W_HMD_DEG_S = 180.0

		@JvmStatic
		fun rateAdaptiveHardAgeMs(dtS: Double): Double {
			if (!dtS.isFinite() || dtS <= 0.0 || dtS > MAX_DT_S) return MAX_AGE_MS
			return (3.0 * (dtS * 1000.0) + 20.0).coerceIn(MAX_AGE_MS, 120.0)
		}
	}

	var headShiftM: Double = 0.10
		private set
	var neckLengthM: Double = 0.10
		private set

	var wHmdEmaDegS: Double = 0.0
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

	// Keep assignments through outages. A display fallback has no authority over sensor history.
	private val assigned = arrayOfNulls<Tracker>(NUM_SLOTS)
	private val lastSource = arrayOfNulls<Tracker>(NUM_SLOTS)
	private var headSource: Tracker? = null
	private val rotation = FloatArray(4)
	val slotSampleNs = LongArray(NUM_SLOTS)
	val slotAccelSampleNs = LongArray(NUM_SLOTS)
	var hmdSampleNs = 0L
		private set
	var orientationFreshMask = 0
		private set
	var slotChangedMask = 0
		private set

	fun sensor(slot: Int): Tracker? = assigned[slot]

	var lastTickNs: Long = 0L
		private set
	var lastStepDtS: Double = 0.0
		private set
	var stepSeq: Long = 0L
		private set
	var svfUsableSlotMask: Int = 0
		private set
	var slotOpticalMask: Int = 0
		private set
	var slotAccelTrustedMask: Int = 0
		private set
	var anyCoreNeedReset: Boolean = false
		private set
	var hasWaist: Boolean = true
		private set
	var hasLeftArm: Boolean = false
		private set
	var hasRightArm: Boolean = false
		private set
	var anyCoreFresh: Boolean = false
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
	val kNorm = DoubleArray(NUM_SLOTS)
	val rAdjLatest = DoubleArray(NUM_SLOTS * 9)

	// Same unfiltered, adjusted orientation as rAdjLatest, in XYZW order. Valid by orientationFreshMask.
	val qAdjLatest = DoubleArray(NUM_SLOTS * 4)

	val slotAgeMs = DoubleArray(NUM_SLOTS)
	val slotMaxAgeMs = DoubleArray(NUM_SLOTS) { MAX_AGE_MS }
	val slotWarmupRemainingS = DoubleArray(NUM_SLOTS)
	val slotInitialized = BooleanArray(NUM_SLOTS)
	val slotFresh = BooleanArray(NUM_SLOTS)
	val slotUsable = BooleanArray(NUM_SLOTS)

	init {
		reset()
	}

	fun setHeadNeckOffsets(headShift: Double, neckLength: Double) {
		if (headShift.isFinite() && headShift in 0.0..0.25) headShiftM = headShift
		if (neckLength.isFinite() && neckLength in 0.0..0.25) neckLengthM = neckLength
	}

	fun reset() {
		resetContinuity()
		headShiftM = 0.10
		neckLengthM = 0.10
		hasWaist = true
		hasLeftArm = false
		hasRightArm = false
	}

	internal fun bindCalibratedSources(s: HumanSkeleton, changed: Int) {
		for (k in lastSource.indices) {
			if (changed and (1 shl k) != 0) lastSource[k] = IkDefaults.sensor(s, k)
		}
	}

	fun resetContinuity() {
		lastTickNs = 0L
		lastStepDtS = 0.0
		stepSeq = 0L
		slotSampleNs.fill(0L)
		slotAccelSampleNs.fill(0L)
		hmdSampleNs = 0L
		orientationFreshMask = 0
		slotChangedMask = 0
		wHmdEmaDegS = 0.0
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

		setIdentityMat3(rHmd, 0)
		pHmd.fill(0.0)
		pNeck.fill(0.0)
		setIdentityQuat4(qHmd)
		setIdentityQuat4(prevHmdOmegaQ)
		phPrev.fill(0.0)
		py1.fill(0.0)
		py2.fill(0.0)
		py3.fill(0.0)
		py4.fill(0.0)
		ahF.fill(0.0)

		svfUsableSlotMask = 0
		slotOpticalMask = 0
		slotAccelTrustedMask = 0
		anyCoreNeedReset = false
		anyCoreFresh = false
		hasInvalidInput = false
		xNow.fill(0.0)
		xPrev.fill(0.0)
		y1.fill(0.0)
		y2.fill(0.0)
		y3.fill(0.0)
		y4.fill(0.0)
		aF.fill(0.0)
		kF.fill(0.0)
		kNorm.fill(0.0)
		rAdjLatest.fill(0.0)
		qAdjLatest.fill(0.0)
		slotAgeMs.fill(0.0)
		slotMaxAgeMs.fill(MAX_AGE_MS)
		slotWarmupRemainingS.fill(0.0)
		slotInitialized.fill(false)
		slotFresh.fill(false)
		slotUsable.fill(false)
	}

	fun resetSlot(slot: Int) {
		if (slot !in 0 until NUM_SLOTS) return
		val base = slot * CHANNELS_PER_SLOT
		xNow.fill(0.0, base, base + CHANNELS_PER_SLOT)
		xPrev.fill(0.0, base, base + CHANNELS_PER_SLOT)
		y1.fill(0.0, base, base + CHANNELS_PER_SLOT)
		y2.fill(0.0, base, base + CHANNELS_PER_SLOT)
		y3.fill(0.0, base, base + CHANNELS_PER_SLOT)
		y4.fill(0.0, base, base + CHANNELS_PER_SLOT)
		zeroSlotOutputs(slot)
		slotInitialized[slot] = false
		slotFresh[slot] = false
		slotWarmupRemainingS[slot] = STALE_RECOVERY_WARMUP_S
		slotUsable[slot] = false
		svfUsableSlotMask = svfUsableSlotMask and (1 shl slot).inv()
	}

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
		val pValid = pHmd3.size >= 3 && pHmd3[0].isFinite() && pHmd3[1].isFinite() && pHmd3[2].isFinite()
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
			hmdSvfInitialized = false
			hasPrevHmdOmegaQ = false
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
			setIdentityMat3(rHmd, 0)
			pNeck[0] = pHmd[0]
			pNeck[1] = pHmd[1]
			pNeck[2] = pHmd[2]
		}

		val needSeed = !hmdSvfInitialized || dt <= 0.0 || dt > MAX_DT_S

		if (hasQHmd) {
			if (needSeed || !hasPrevHmdOmegaQ) {
				prevHmdOmegaQ[0] = qhX
				prevHmdOmegaQ[1] = qhY
				prevHmdOmegaQ[2] = qhZ
				prevHmdOmegaQ[3] = qhW
				hasPrevHmdOmegaQ = true
				wHmdEmaDegS = 0.0
			} else if (dt > 1e-4) {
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
						dt,
				)
				prevHmdOmegaQ[0] = qhX
				prevHmdOmegaQ[1] = qhY
				prevHmdOmegaQ[2] = qhZ
				prevHmdOmegaQ[3] = qhW
				wHmdEmaDegS += (dt / (0.04 + dt)) * (instDegS - wHmdEmaDegS)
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

		val a = WC * dt
		val e = exp(-a)
		val a2 = 0.5 * a * a
		val a3 = a2 * a / 3.0
		DspFilters.stepSvf4ChannelRange(pNeck, phPrev, py1, py2, py3, py4, 0, 3, a, e, a2, a3)
		for (i in 0 until 3) {
			ahF[i] = DspFilters.flushDenormal(WC2 * (py2[i] - 2.0 * py3[i] + py4[i]))
		}
		if (hmdWarmupRemainingS > 0.0) hmdWarmupRemainingS = max(0.0, hmdWarmupRemainingS - dt)
		hmdSvfUsable = hmdWarmupRemainingS <= 0.0
		return hmdSvfUsable
	}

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

		val head = skeleton.headTracker
		if (head !== headSource) {
			headSource = head
			hmdSvfInitialized = false
			hasPrevHmdOmegaQ = false
			hmdSampleNs = 0L
		}
		hmdMaxAgeMs = if (head != null) IkDefaults.hardPacketAgeMs(head) else MAX_AGE_MS
		hasPositionalHmd = (head != null && head.status.sendData && head.hasPosition && head.hasRotation)
		var hAgeMs = if (hasPositionalHmd) {
			val ldt = head!!.lastDataTickNs
			if (ldt > 0L && ldt >= hmdSampleNs) {
				hmdSampleNs = ldt
				max(0.0, (nowNs - ldt) * 1e-6)
			} else {
				1e9
			}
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
			head.writeRotationXyzw(rotation, 0)
			qx = rotation[0].toDouble()
			qy = rotation[1].toDouble()
			qz = rotation[2].toDouble()
			qw = rotation[3].toDouble()
			val n2 = qx * qx + qy * qy + qz * qz + qw * qw
			val qhValid = n2.isFinite() && n2 > 1e-24
			hasQ = qhValid
			if (IkMath.isFiniteVec3(ph) && qhValid) {
				pHmd[0] = ph.x.toDouble()
				pHmd[1] = ph.y.toDouble()
				pHmd[2] = ph.z.toDouble()
			} else {
				hInvalid = true
				if (hasPositionalHmd) hAgeMs = 1e9
			}
		} else {
			pHmd.fill(0.0)
		}
		hmdInvalidInput = hInvalid
		stepHmdOnly(dt, pHmd, hasQ, qx, qy, qz, qw, hasPositionalHmd && !hInvalid && hAgeMs <= hmdMaxAgeMs, hAgeMs)

		for (i in 0 until NUM_SLOTS) assigned[i] = IkDefaults.sensor(skeleton, i)
		hasWaist = assigned[1] != null
		hasLeftArm = assigned[7] != null
		hasRightArm = assigned[8] != null
		hasInvalidInput = hInvalid
		orientationFreshMask = 0
		slotChangedMask = 0
		slotOpticalMask = 0
		slotAccelTrustedMask = 0
		anyCoreNeedReset = false
		for (i in 0 until NUM_SLOTS) {
			val tr = assigned[i]
			if (tr != null && lastSource[i] !== tr) {
				if (lastSource[i] != null) {
					slotChangedMask = slotChangedMask or (1 shl i)
					resetSlot(i)
				}
				lastSource[i] = tr
				slotSampleNs[i] = 0L
				slotAccelSampleNs[i] = 0L
			}
			packBodySlot(i, tr, nowNs)
		}
		stepBodySlots(dt)
		stepSeq++
		return (svfUsableSlotMask != 0)
	}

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
		orientationFreshMask = 0
		slotChangedMask = 0
		hasWaist = hasWaistIn
		hasLeftArm = hasLeftArmIn
		hasRightArm = hasRightArmIn
		slotOpticalMask = 0
		slotAccelTrustedMask = 0
		anyCoreNeedReset = false
		val effMaxAgeMs = rateAdaptiveHardAgeMs(dt)
		slotMaxAgeMs.fill(effMaxAgeMs)
		hmdMaxAgeMs = effMaxAgeMs

		var invalid = pHmd3 != null && (pHmd3.size < 3 || !pHmd3[0].isFinite() || !pHmd3[1].isFinite() || !pHmd3[2].isFinite())
		val hasQ = qHmd4 != null && qHmd4.size >= 4
		val qx = if (hasQ) qHmd4[0] else 0.0
		val qy = if (hasQ) qHmd4[1] else 0.0
		val qz = if (hasQ) qHmd4[2] else 0.0
		val qw = if (hasQ) qHmd4[3] else 1.0
		if (hasQ && !IkMath.isFiniteNonZeroQuat4(qHmd4, 0)) invalid = true
		hmdInvalidInput = invalid
		hasPositionalHmd = pHmd3 != null
		val hFresh = hmdFreshIn && pHmd3 != null && !invalid && (hmdAgeMsIn >= 0.0 && hmdAgeMsIn <= hmdMaxAgeMs)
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
			rAdjLatest.fill(0.0, rOff, rOff + 9)
			qAdjLatest.fill(0.0, i * 4, i * 4 + 4)
			if (!(age >= 0.0 && age <= effMaxAgeMs) || (i == 1 && !hasWaist) || (i == 7 && !hasLeftArm) || (i == 8 && !hasRightArm)) {
				slotAgeMs[i] = 1e9
				continue
			}
			var norm2 = 0.0
			for (m in 0 until 9) {
				val x = rAdj9x9[rOff + m]
				norm2 += x * x
			}
			if (!norm2.isFinite() || norm2 <= 1e-24) {
				invalid = true
				slotAgeMs[i] = 1e9
				continue
			}
			orientationFreshMask = orientationFreshMask or (1 shl i)
			System.arraycopy(rAdj9x9, rOff, rAdjLatest, rOff, 9)
			IkMath.mat3ToQuatInto(rAdj9x9, rOff, qAdjLatest, i * 4)
			if (!aWorld9x3[aOff].isFinite() || !aWorld9x3[aOff + 1].isFinite() || !aWorld9x3[aOff + 2].isFinite()) {
				invalid = true
				slotAgeMs[i] = 1e9
				continue
			}
			slotAccelTrustedMask = slotAccelTrustedMask or (1 shl i)
			System.arraycopy(aWorld9x3, aOff, xNow, base, 3)
			System.arraycopy(rAdj9x9, rOff, xNow, base + 3, 9)
		}
		hasInvalidInput = invalid
		stepBodySlots(dt)
		stepSeq++
		return (svfUsableSlotMask != 0)
	}

	internal fun slotAccelStampNs(slot: Int): Long = slotAccelSampleNs[slot]

	private fun packBodySlot(idx: Int, tracker: Tracker?, nowNs: Long) {
		val bit = 1 shl idx
		val off = idx * 9
		rAdjLatest.fill(0.0, off, off + 9)
		qAdjLatest.fill(0.0, idx * 4, idx * 4 + 4)
		slotAgeMs[idx] = 1e9
		if (tracker == null) {
			slotSampleNs[idx] = 0L
			slotAccelSampleNs[idx] = 0L
			return
		}
		val optical = IkDefaults.isExternal6DofOptical(tracker)
		if (optical) slotOpticalMask = slotOpticalMask or bit
		if (!tracker.status.sendData || !tracker.hasRotation) {
			slotAccelSampleNs[idx] = 0L
			return
		}
		if (!optical && tracker.needReset) {
			if (idx < 7) anyCoreNeedReset = true
			slotAccelSampleNs[idx] = 0L
			return
		}
		val trusted = IkDefaults.isPhysicalImuWithAccel(tracker) && tracker.accelPolarityTrusted
		if (trusted) slotAccelTrustedMask = slotAccelTrustedMask or bit
		val stamp = tracker.lastDataTickNs
		if (stamp <= 0L || stamp < slotSampleNs[idx]) return
		slotSampleNs[idx] = stamp
		val rotAge = max(0.0, (nowNs - stamp) * 1e-6)
		val limit = IkDefaults.hardPacketAgeMs(tracker)
		slotMaxAgeMs[idx] = limit
		if (rotAge > limit) return
		if (!tracker.writePhysicsRotationXyzw(rotation, 0)) return
		val qOff = idx * 4
		for (j in 0..3) qAdjLatest[qOff + j] = rotation[j].toDouble()
		IkMath.quatToMat3(qAdjLatest[qOff], qAdjLatest[qOff + 1], qAdjLatest[qOff + 2], qAdjLatest[qOff + 3], rAdjLatest, off)
		orientationFreshMask = orientationFreshMask or bit
		if (!trusted) {
			slotAccelSampleNs[idx] = 0L
			return
		}
		val accelStamp = tracker.accelReceiptTickNs()
		if (accelStamp <= 0L || accelStamp < slotAccelSampleNs[idx]) return
		slotAccelSampleNs[idx] = accelStamp
		val accelAge = max(0.0, (nowNs - accelStamp) * 1e-6)
		if (accelAge > limit) return
		val base = idx * CHANNELS_PER_SLOT
		if (!tracker.writeWorldAcceleration(xNow, base)) return
		slotAgeMs[idx] = max(rotAge, accelAge)
		System.arraycopy(rAdjLatest, off, xNow, base + 3, 9)
	}

	private fun stepBodySlots(dt: Double) {
		anyCoreFresh = false
		val validDt = dt.isFinite() && dt > 0.0 && dt <= MAX_DT_S
		val a = if (validDt) WC * dt else 0.0
		val e = if (validDt) exp(-a) else 1.0
		var mask = if (hmdSvfUsable) (1 shl 9) else 0
		for (t in 0 until NUM_SLOTS) {
			val active = when (t) {
				1 -> hasWaist
				7 -> hasLeftArm
				8 -> hasRightArm
				else -> true
			}
			val age = slotAgeMs[t]
			val fresh = active && age >= 0.0 && age <= slotMaxAgeMs[t]
			slotFresh[t] = fresh
			if (t < 7 && fresh) anyCoreFresh = true
			val base = t * CHANNELS_PER_SLOT
			if (!fresh) {
				slotInitialized[t] = false
			} else if (!slotInitialized[t] || !validDt) {
				seedSlot(t, base)
				slotInitialized[t] = true
				slotWarmupRemainingS[t] = STALE_RECOVERY_WARMUP_S
			} else {
				DspFilters.stepSvf4ChannelRange(xNow, xPrev, y1, y2, y3, y4, base, base + CHANNELS_PER_SLOT, a, e)
				slotWarmupRemainingS[t] = max(0.0, slotWarmupRemainingS[t] - dt)
			}
			val usable = fresh && validDt && slotWarmupRemainingS[t] <= 0.0 && emitSlotOutputs(t)
			slotUsable[t] = usable
			if (usable) mask = mask or (1 shl t) else zeroSlotOutputs(t)
		}
		svfUsableSlotMask = mask
	}

	private fun seedSlot(slot: Int, base: Int) {
		System.arraycopy(xNow, base, xPrev, base, CHANNELS_PER_SLOT)
		System.arraycopy(xNow, base, y1, base, CHANNELS_PER_SLOT)
		System.arraycopy(xNow, base, y2, base, CHANNELS_PER_SLOT)
		System.arraycopy(xNow, base, y3, base, CHANNELS_PER_SLOT)
		System.arraycopy(xNow, base, y4, base, CHANNELS_PER_SLOT)
		slotUsable[slot] = false
	}

	private fun emitSlotOutputs(slot: Int): Boolean {
		val base = slot * CHANNELS_PER_SLOT
		val aOff = slot * 3
		val kOff = slot * 9
		aF[aOff] = y4[base]
		aF[aOff + 1] = y4[base + 1]
		aF[aOff + 2] = y4[base + 2]
		var k2 = 0.0
		for (m in 0 until 9) {
			val c = base + 3 + m
			kF[kOff + m] = DspFilters.flushDenormal(WC2 * (y2[c] - 2.0 * y3[c] + y4[c]))
			k2 += kF[kOff + m] * kF[kOff + m]
		}
		val a2 = aF[aOff] * aF[aOff] + aF[aOff + 1] * aF[aOff + 1] + aF[aOff + 2] * aF[aOff + 2]
		kNorm[slot] = kotlin.math.sqrt(k2)
		return a2 <= MAX_ACC_MPS2 * MAX_ACC_MPS2 && k2 <= MAX_K_FROB * MAX_K_FROB
	}

	private fun zeroSlotOutputs(slot: Int) {
		kNorm[slot] = 0.0
		aF.fill(0.0, slot * 3, (slot + 1) * 3)
		kF.fill(0.0, slot * 9, (slot + 1) * 9)
	}

	private fun setIdentityMat3(dst: DoubleArray, off: Int) {
		dst.fill(0.0, off, off + 9)
		dst[off] = 1.0
		dst[off + 4] = 1.0
		dst[off + 8] = 1.0
	}

	private fun setIdentityQuat4(dst: DoubleArray) {
		dst[0] = 0.0
		dst[1] = 0.0
		dst[2] = 0.0
		dst[3] = 1.0
	}
}

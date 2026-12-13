package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Shared 50 Hz / 2048-frame pre-heading raw pose ring feeding `PostureAndStandingState` (off-head),
 * `SessionShiftDetector`, and `LiveSwapMonitor` from one zero-allocation pose-thread writer.
 */
class SharedRawPoseRing @JvmOverloads constructor(val minDtS: Double = DEFAULT_MIN_DT_S) {
	companion object {
		const val CAP = 2048
		const val CAP_MASK = CAP - 1
		const val NUM_SLOTS = 9
		const val CORE_SLOTS = 7
		const val DEFAULT_MIN_DT_S = 0.020
		const val GAP_DT_S = 0.10
		const val SWAP_GAP_RESET_S = 5.0
		const val FLAG_HMD_VALID: Byte = 1
		const val FLAG_HAS_WAIST: Byte = 2
		const val FLAG_GAP_BEFORE: Byte = 4

		private const val STALE_IMU_NS = 100_000_000L
		private const val MOTION_DP2_THRESH = 1.024e-5f
		private const val MOTION_QDOT_THRESH = 3.2e-6f
		private const val MOTION_A2_THRESH = 0.09f
	}

	internal val rawRingLock = Any()
	val swapEpochAtomic = AtomicLong(0L)

	@Volatile
	var quarantinedSlotMask: Int = 0

	var count: Int = 0
		private set
	var totalWritten: Long = 0L
		private set
	var ohMinSeq: Long = 0L
		private set
	var shiftMinSeq: Long = 0L
		private set
	var swapMinSeq: Long = 0L
		private set
	private var swapMotionNs = 0L
	val swapMotionCount: Int
		get() = (swapMotionNs / 20_000_000L).toInt()
	var swapStartNs: Long = 0L
		private set

	val tSec = DoubleArray(CAP)
	val ph = FloatArray(CAP * 3)
	val hmdRot = FloatArray(CAP * 4)
	val connMask = IntArray(CAP)
	val freshMask = IntArray(CAP)
	val qRaw = FloatArray(CAP * 36)
	val aRaw = FloatArray(CAP * 27)
	val qPhys7 = FloatArray(CAP * 28)
	val handPosL = FloatArray(CAP * 3)
	val handPosR = FloatArray(CAP * 3)
	val hasHandL = BooleanArray(CAP)
	val hasHandR = BooleanArray(CAP)
	private val motionNs = LongArray(CAP)
	val flags = ByteArray(CAP)

	private val minDtNs: Long = max(1L, (minDtS * 1e9).toLong())
	private var deadlineNs = 0L
	private var prevMotionMask = 0
	private var hasLastWriteNs: Boolean = false
	private var lastWriteNs: Long = 0L
	private var hasSwapStartNs: Boolean = false
	private var pendingGapBefore: Boolean = true

	private var hasPrevMotionSample: Boolean = false
	private val prevMotionHmdPos = FloatArray(3)
	private val prevMotionHmdRot = FloatArray(4)
	private val prevMotionQRaw = FloatArray(NUM_SLOTS * 4)

	// Pose-thread-only scratch filled before acquiring rawRingLock
	private val scratchTrackers = arrayOfNulls<Tracker>(NUM_SLOTS)
	private val scratchQRaw36 = FloatArray(NUM_SLOTS * 4)
	private val scratchARaw27 = FloatArray(NUM_SLOTS * 3)
	private val scratchQPhys28 = FloatArray(CORE_SLOTS * 4)
	private val handCache = HandFallbackCache()

	fun ringIdx(seq: Long): Int = (seq and CAP_MASK.toLong()).toInt()

	fun oldestSeq(): Long = (totalWritten - count.toLong()).coerceAtLeast(0L)

	fun availableFor(minSeq: Long): Int {
		val lo = maxOf(oldestSeq(), minSeq)
		return (totalWritten - lo).coerceAtLeast(0L).toInt()
	}

	@JvmOverloads
	fun ingestFromSkeleton(skeleton: HumanSkeleton, nowNs: Long = System.nanoTime()): Boolean {
		if (skeleton.getPauseTracking()) return false
		if (hasLastWriteNs) {
			val rawDtNs = nowNs - lastWriteNs
			if (rawDtNs >= 0L && nowNs < deadlineNs) return false
		}

		val head = skeleton.headTracker
		if (head == null || !head.status.sendData || !head.hasPosition || !head.hasRotation) {
			markPendingGap()
			return false
		}
		val headTickNs = head.lastDataTickNs
		val headMaxAgeNs = max(STALE_IMU_NS, (IkDefaults.hardPacketAgeMs(head) * 1_000_000.0).toLong())
		if (headTickNs <= 0L || (nowNs - headTickNs) > headMaxAgeNs) {
			markPendingGap()
			return false
		}
		val hp = head.position
		val hq = head.getRotation()
		if (!IkMath.isFiniteVec3(hp) || !IkMath.isFiniteNonZeroQuat(hq)) {
			markPendingGap()
			return false
		}

		var replaced = false
		for (i in 0 until NUM_SLOTS) {
			val tr = IkDefaults.sensor(skeleton, i)
			if (scratchTrackers[i] !== tr && count > 0) replaced = true
			scratchTrackers[i] = tr
		}
		if (replaced) onFullOrMountingReset()
		val hasWaist = scratchTrackers[1] != null

		var conn = 0
		var fresh = 0
		var qMask = 0
		for (k in 0 until NUM_SLOTS) {
			val tr = scratchTrackers[k]
			val qOff = k * 4
			val aOff = k * 3
			var ok = false
			if (tr != null && tr.status.sendData && IkDefaults.isPhysicalBodyImuBase(tr)) {
				val qr = tr.getRawRotation()
				if (IkMath.isFiniteNonZeroQuat(qr)) {
					ok = true
					conn = conn or (1 shl k)
					if (tr.hasAcceleration && !tr.accelPolarityTrusted) qMask = qMask or (1 shl k)
					val tickNs = tr.lastDataTickNs
					val maxAgeNs = (IkDefaults.hardPacketAgeMs(tr) * 1_000_000.0).toLong()
					if (tickNs > 0L && (nowNs - tickNs) <= maxAgeNs) fresh = fresh or (1 shl k)
					scratchQRaw36[qOff] = qr.x
					scratchQRaw36[qOff + 1] = qr.y
					scratchQRaw36[qOff + 2] = qr.z
					scratchQRaw36[qOff + 3] = qr.w
					val accTickNs = tr.accelReceiptTickNs()
					val accelFresh = tr.hasAcceleration && tr.accelPolarityTrusted && accTickNs > 0L && (nowNs - accTickNs) <= maxAgeNs
					if (accelFresh) {
						val acc = tr.getAcceleration()
						if (IkMath.isFiniteVec3(acc)) {
							scratchARaw27[aOff] = acc.x
							scratchARaw27[aOff + 1] = acc.y
							scratchARaw27[aOff + 2] = acc.z
						} else {
							scratchARaw27[aOff] = Float.NaN
							scratchARaw27[aOff + 1] = Float.NaN
							scratchARaw27[aOff + 2] = Float.NaN
						}
					} else {
						scratchARaw27[aOff] = Float.NaN
						scratchARaw27[aOff + 1] = Float.NaN
						scratchARaw27[aOff + 2] = Float.NaN
					}
					if (k < CORE_SLOTS && (tr.needReset || !tr.writePhysicsRotationXyzw(scratchQPhys28, qOff))) {
						zeroQuat(scratchQPhys28, qOff)
					}
				}
			}
			if (!ok) {
				writeIdQuat(scratchQRaw36, qOff)
				scratchARaw27[aOff] = 0f
				scratchARaw27[aOff + 1] = 0f
				scratchARaw27[aOff + 2] = 0f
				if (k < CORE_SLOTS) zeroQuat(scratchQPhys28, qOff)
			}
		}

		handCache.resolve(skeleton, nowNs)
		val lHand = handCache.resolvedL
		val rHand = handCache.resolvedR
		var hasHL = false
		var hlX = 0f
		var hlY = 0f
		var hlZ = 0f
		if (lHand != null && lHand.hasPosition && lHand.status.sendData) {
			val p = lHand.position
			if (IkMath.isFiniteVec3(p)) {
				hasHL = true
				hlX = p.x
				hlY = p.y
				hlZ = p.z
			}
		}
		var hasHR = false
		var hrX = 0f
		var hrY = 0f
		var hrZ = 0f
		if (rHand != null && rHand.hasPosition && rHand.status.sendData) {
			val p = rHand.position
			if (IkMath.isFiniteVec3(p)) {
				hasHR = true
				hrX = p.x
				hrY = p.y
				hrZ = p.z
			}
		}

		return synchronized(rawRingLock) {
			commitSampleLocked(
				nowNs, hp.x, hp.y, hp.z, hq.x, hq.y, hq.z, hq.w, true, hasWaist, conn, fresh,
				scratchQRaw36, scratchARaw27, scratchQPhys28,
				hasHL, hlX, hlY, hlZ, hasHR, hrX, hrY, hrZ, qMask,
			)
		}
	}

	@JvmOverloads
	fun ingestDirect(
		nowNs: Long,
		phX: Float,
		phY: Float,
		phZ: Float,
		hmdW: Float,
		hmdX: Float,
		hmdY: Float,
		hmdZ: Float,
		hmdValid: Boolean,
		hasWaist: Boolean,
		conn: Int,
		fresh: Int,
		qRaw36: FloatArray,
		aRaw27: FloatArray,
		qPhys28: FloatArray,
		hasHL: Boolean = false,
		hlX: Float = 0f,
		hlY: Float = 0f,
		hlZ: Float = 0f,
		hasHR: Boolean = false,
		hrX: Float = 0f,
		hrY: Float = 0f,
		hrZ: Float = 0f,
		quarantinedMask: Int = 0,
	): Boolean {
		if (hasLastWriteNs) {
			val rawDtNs = nowNs - lastWriteNs
			if (rawDtNs >= 0L && nowNs < deadlineNs) return false
		}
		return synchronized(rawRingLock) {
			commitSampleLocked(
				nowNs, phX, phY, phZ, hmdX, hmdY, hmdZ, hmdW, hmdValid, hasWaist, conn, fresh,
				qRaw36, aRaw27, qPhys28,
				hasHL, hlX, hlY, hlZ, hasHR, hrX, hrY, hrZ, quarantinedMask,
			)
		}
	}

	fun onFullOrMountingReset() = synchronized(rawRingLock) { onFullOrMountingResetLocked() }

	fun onPauseOrUnpause() = synchronized(rawRingLock) { onPauseOrUnpauseLocked() }

	fun onYawResetOrRecenter() = synchronized(rawRingLock) { onYawResetOrRecenterLocked() }

	internal fun updateQuarantine(mask: Int) = synchronized(rawRingLock) {
		if (mask != quarantinedSlotMask) {
			resetSwapWindowLocked()
			quarantinedSlotMask = mask
		}
	}

	fun onPolarityChanged() = synchronized(rawRingLock) { resetSwapWindowLocked() }

	fun resetSwapWindow() = synchronized(rawRingLock) { resetSwapWindowLocked() }

	fun snapshotForSwap(
		minMotionFrames: Int,
		outTSec: DoubleArray,
		outPh: FloatArray,
		outHmdRot: FloatArray,
		outConnMask: IntArray,
		outFreshMask: IntArray,
		outQRaw: FloatArray,
		outARaw: FloatArray,
		outHasHandL: BooleanArray,
		outHandPosL: FloatArray,
		outHasHandR: BooleanArray,
		outHandPosR: FloatArray,
		outMeta: IntArray,
	): Long = synchronized(rawRingLock) {
		snapshotForSwapLocked(
			minMotionFrames, outTSec, outPh, outHmdRot, outConnMask, outFreshMask,
			outQRaw, outARaw, outHasHandL, outHandPosL, outHasHandR, outHandPosR, outMeta,
		)
	}

	private fun writeIdQuat(dst: FloatArray, off: Int) {
		dst[off] = 0f
		dst[off + 1] = 0f
		dst[off + 2] = 0f
		dst[off + 3] = 1f
	}

	private fun zeroQuat(dst: FloatArray, off: Int) {
		dst[off] = 0f
		dst[off + 1] = 0f
		dst[off + 2] = 0f
		dst[off + 3] = 0f
	}

	private fun markPendingGap() {
		if (!pendingGapBefore) synchronized(rawRingLock) { pendingGapBefore = true }
	}

	private fun onFullOrMountingResetLocked() {
		count = 0
		ohMinSeq = totalWritten
		shiftMinSeq = totalWritten
		swapMinSeq = totalWritten
		swapMotionNs = 0L
		swapStartNs = 0L
		hasSwapStartNs = false
		hasLastWriteNs = false
		lastWriteNs = 0L
		pendingGapBefore = true
		hasPrevMotionSample = false
		quarantinedSlotMask = 0
		handCache.clear()
		swapEpochAtomic.incrementAndGet()
	}

	private fun onPauseOrUnpauseLocked() {
		pendingGapBefore = true
		ohMinSeq = totalWritten
		swapMinSeq = totalWritten
		swapMotionNs = 0L
		hasPrevMotionSample = false
		hasLastWriteNs = false
		lastWriteNs = 0L
		quarantinedSlotMask = 0
		handCache.clear()
		swapEpochAtomic.incrementAndGet()
	}

	private fun onYawResetOrRecenterLocked() {
		// The headset can jump to a new coordinate frame, unlike raw PCB motion.
		resetSwapWindowLocked()
		pendingGapBefore = true
		ohMinSeq = totalWritten
	}

	private fun resetSwapWindowLocked() {
		swapMinSeq = totalWritten
		swapMotionNs = 0L
		hasPrevMotionSample = false
		quarantinedSlotMask = 0
		swapEpochAtomic.incrementAndGet()
	}

	private fun commitSampleLocked(
		nowNs: Long,
		phX: Float,
		phY: Float,
		phZ: Float,
		hmdX: Float,
		hmdY: Float,
		hmdZ: Float,
		hmdW: Float,
		hmdValid: Boolean,
		hasWaist: Boolean,
		conn: Int,
		fresh: Int,
		qRaw36: FloatArray,
		aRaw27: FloatArray,
		qPhys28: FloatArray,
		hasHL: Boolean,
		hlX: Float,
		hlY: Float,
		hlZ: Float,
		hasHR: Boolean,
		hrX: Float,
		hrY: Float,
		hrZ: Float,
		quarantinedMask: Int,
	): Boolean {
		if (qRaw36.size < 36 || aRaw27.size < 27 || qPhys28.size < 28) return false
		if (hasLastWriteNs) {
			val dtNs = nowNs - lastWriteNs
			if (dtNs >= 0L && nowNs < deadlineNs) return false
			val dtS = dtNs * 1e-9
			if (dtS < -0.1) {
				count = 0
				ohMinSeq = totalWritten
				shiftMinSeq = totalWritten
				swapMinSeq = totalWritten
				swapMotionNs = 0L
				swapStartNs = nowNs
				hasSwapStartNs = true
				pendingGapBefore = true
				hasPrevMotionSample = false
				swapEpochAtomic.incrementAndGet()
			} else if (dtNs < 0L) {
				return false
			} else {
				if (dtS > GAP_DT_S) pendingGapBefore = true
				if (dtS > 0.5) ohMinSeq = totalWritten
				if (dtS > SWAP_GAP_RESET_S) {
					swapMinSeq = totalWritten
					swapMotionNs = 0L
					hasPrevMotionSample = false
					swapEpochAtomic.incrementAndGet()
				}
			}
		}
		if (quarantinedMask != quarantinedSlotMask) resetSwapWindowLocked()
		if (!hasSwapStartNs) {
			swapStartNs = nowNs
			hasSwapStartNs = true
		}

		val seq = totalWritten
		val idx = (seq and CAP_MASK.toLong()).toInt()
		if (count == CAP) {
			val evictedSeq = seq - CAP.toLong()
			if (evictedSeq >= swapMinSeq) swapMotionNs -= motionNs[idx]
		}

		tSec[idx] = (nowNs - swapStartNs) * 1e-9
		val i3 = idx * 3
		val i4 = idx * 4
		ph[i3] = phX
		ph[i3 + 1] = phY
		ph[i3 + 2] = phZ
		hmdRot[i4] = hmdX
		hmdRot[i4 + 1] = hmdY
		hmdRot[i4 + 2] = hmdZ
		hmdRot[i4 + 3] = hmdW
		connMask[idx] = if (hmdValid) conn else 0
		freshMask[idx] = fresh
		System.arraycopy(qRaw36, 0, qRaw, idx * 36, 36)
		System.arraycopy(aRaw27, 0, aRaw, idx * 27, 27)
		System.arraycopy(qPhys28, 0, qPhys7, idx * 28, 28)
		hasHandL[idx] = hasHL
		handPosL[i3] = hlX
		handPosL[i3 + 1] = hlY
		handPosL[i3 + 2] = hlZ
		hasHandR[idx] = hasHR
		handPosR[i3] = hrX
		handPosR[i3 + 1] = hrY
		handPosR[i3 + 2] = hrZ

		var f = 0
		if (hmdValid) f = f or FLAG_HMD_VALID.toInt()
		if (hasWaist) f = f or FLAG_HAS_WAIST.toInt()
		if (pendingGapBefore) f = f or FLAG_GAP_BEFORE.toInt()
		flags[idx] = f.toByte()
		if (pendingGapBefore) hasPrevMotionSample = false
		val span = if (hasPrevMotionSample) nowNs - lastWriteNs else 0L
		val ratio = span.toFloat() / 20_000_000f
		val moving = detectMotionFrame(phX, phY, phZ, hmdX, hmdY, hmdZ, hmdW, conn, fresh, qRaw36, aRaw27, ratio * ratio)
		motionNs[idx] = if (moving) span else 0L
		swapMotionNs += motionNs[idx]
		deadlineNs = DspFilters.nextDeadlineNs(nowNs, if (pendingGapBefore) 0L else deadlineNs, minDtNs)
		pendingGapBefore = false

		quarantinedSlotMask = quarantinedMask
		totalWritten = seq + 1L
		if (count < CAP) count++
		lastWriteNs = nowNs
		hasLastWriteNs = true
		return true
	}

	private fun detectMotionFrame(
		phX: Float,
		phY: Float,
		phZ: Float,
		qhX: Float,
		qhY: Float,
		qhZ: Float,
		qhW: Float,
		conn: Int,
		fresh: Int,
		qRaw36: FloatArray,
		aRaw27: FloatArray,
		timeScaleSq: Float,
	): Boolean {
		var moving = false
		if (hasPrevMotionSample) {
			val dx = phX - prevMotionHmdPos[0]
			val dy = phY - prevMotionHmdPos[1]
			val dz = phZ - prevMotionHmdPos[2]
			if (dx * dx + dy * dy + dz * dz > MOTION_DP2_THRESH * timeScaleSq) moving = true
			val hDot = abs(qhX * prevMotionHmdRot[0] + qhY * prevMotionHmdRot[1] + qhZ * prevMotionHmdRot[2] + qhW * prevMotionHmdRot[3])
			if (1.0f - hDot > MOTION_QDOT_THRESH * timeScaleSq) moving = true
		}

		val activeMask = conn and fresh
		for (k in 0 until NUM_SLOTS) {
			val qo = k * 4
			val qx = qRaw36[qo]
			val qy = qRaw36[qo + 1]
			val qz = qRaw36[qo + 2]
			val qw = qRaw36[qo + 3]
			if ((activeMask and (1 shl k)) != 0) {
				val ao = k * 3
				val ax = aRaw27[ao]
				val ay = aRaw27[ao + 1]
				val az = aRaw27[ao + 2]
				if (ax * ax + ay * ay + az * az > MOTION_A2_THRESH) moving = true
				if (hasPrevMotionSample && (prevMotionMask and (1 shl k)) != 0) {
					val dot = abs(qx * prevMotionQRaw[qo] + qy * prevMotionQRaw[qo + 1] + qz * prevMotionQRaw[qo + 2] + qw * prevMotionQRaw[qo + 3])
					if (1.0f - dot > MOTION_QDOT_THRESH * timeScaleSq) moving = true
				}
			}
			prevMotionQRaw[qo] = qx
			prevMotionQRaw[qo + 1] = qy
			prevMotionQRaw[qo + 2] = qz
			prevMotionQRaw[qo + 3] = qw
		}

		prevMotionHmdPos[0] = phX
		prevMotionHmdPos[1] = phY
		prevMotionHmdPos[2] = phZ
		prevMotionHmdRot[0] = qhX
		prevMotionHmdRot[1] = qhY
		prevMotionHmdRot[2] = qhZ
		prevMotionHmdRot[3] = qhW
		prevMotionMask = activeMask
		hasPrevMotionSample = true
		return moving
	}

	private fun snapshotForSwapLocked(
		minMotionFrames: Int,
		outTSec: DoubleArray,
		outPh: FloatArray,
		outHmdRot: FloatArray,
		outConnMask: IntArray,
		outFreshMask: IntArray,
		outQRaw: FloatArray,
		outARaw: FloatArray,
		outHasHandL: BooleanArray,
		outHandPosL: FloatArray,
		outHasHandR: BooleanArray,
		outHandPosR: FloatArray,
		outMeta: IntArray,
	): Long {
		val lo = maxOf(oldestSeq(), swapMinSeq)
		val avail = (totalWritten - lo).coerceAtLeast(0L).toInt()
		if (avail <= 0 || avail < minMotionFrames || swapMotionCount < minMotionFrames) {
			if (outMeta.size >= 3) {
				outMeta[0] = 0
				outMeta[1] = quarantinedSlotMask
				outMeta[2] = swapMotionCount
			}
			return -1L
		}
		val n = min(avail, min(CAP, outTSec.size))
		val startIdx = ((totalWritten - n.toLong()) and CAP_MASK.toLong()).toInt()
		val firstLen = min(n, CAP - startIdx)
		val secondLen = n - firstLen
		copySwapSlice(
			startIdx, 0, firstLen, outTSec, outPh, outHmdRot, outConnMask, outFreshMask,
			outQRaw, outARaw, outHasHandL, outHandPosL, outHasHandR, outHandPosR,
		)
		if (secondLen > 0) {
			copySwapSlice(
				0, firstLen, secondLen, outTSec, outPh, outHmdRot, outConnMask, outFreshMask,
				outQRaw, outARaw, outHasHandL, outHandPosL, outHasHandR, outHandPosR,
			)
		}
		if (outMeta.size >= 3) {
			outMeta[0] = n
			outMeta[1] = quarantinedSlotMask
			outMeta[2] = swapMotionCount
		}
		return swapEpochAtomic.get()
	}

	private fun copySwapSlice(
		src: Int,
		dst: Int,
		len: Int,
		outTSec: DoubleArray,
		outPh: FloatArray,
		outHmdRot: FloatArray,
		outConnMask: IntArray,
		outFreshMask: IntArray,
		outQRaw: FloatArray,
		outARaw: FloatArray,
		outHasHandL: BooleanArray,
		outHandPosL: FloatArray,
		outHasHandR: BooleanArray,
		outHandPosR: FloatArray,
	) {
		System.arraycopy(tSec, src, outTSec, dst, len)
		System.arraycopy(ph, src * 3, outPh, dst * 3, len * 3)
		System.arraycopy(hmdRot, src * 4, outHmdRot, dst * 4, len * 4)
		System.arraycopy(connMask, src, outConnMask, dst, len)
		System.arraycopy(freshMask, src, outFreshMask, dst, len)
		System.arraycopy(qRaw, src * 36, outQRaw, dst * 36, len * 36)
		System.arraycopy(aRaw, src * 27, outARaw, dst * 27, len * 27)
		System.arraycopy(hasHandL, src, outHasHandL, dst, len)
		System.arraycopy(handPosL, src * 3, outHandPosL, dst * 3, len * 3)
		System.arraycopy(hasHandR, src, outHasHandR, dst, len)
		System.arraycopy(handPosR, src * 3, outHandPosR, dst * 3, len * 3)
	}
}

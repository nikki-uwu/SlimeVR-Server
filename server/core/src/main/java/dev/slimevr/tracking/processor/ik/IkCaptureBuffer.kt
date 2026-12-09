package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.skeleton.HighRateRecorder
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import kotlin.math.max
import kotlin.math.min

/**
 * Shared lazy-allocated Structure-of-Arrays (SoA) capture buffer for `160-200 Hz` IK calibration
 * ([ContinuousMountingCalibrator], [PhysicsProportionsCalibrator], [FirstTimeSetupCalibrator]).
 * Allocates zero heap memory when idle and grows geometrically (`1.5x`) up to [maxFrames].
 */
internal class IkCaptureBuffer(
	val kSlots: Int = IkDefaults.NUM_IMUS,
	val useBitmasks: Boolean = true,
	val trackFreshMask: Boolean = true,
	val includeHandRotAndReset: Boolean = true,
	val initialCap: Int = DEFAULT_INITIAL_CAP,
	val maxFrames: Int = DEFAULT_MAX_FRAMES,
) {
	companion object {
		const val DEFAULT_INITIAL_CAP = 2048
		const val DEFAULT_MAX_FRAMES = 24_000
	}

	var count: Int = 0
		private set
	var capacity: Int = 0
		private set
	val kAlloc: Int = max(1, kSlots)
	var tSec: DoubleArray? = null
		private set
	var hmdPos: FloatArray? = null
		private set
	var hmdRot: FloatArray? = null
		private set
	var connMask: IntArray? = null
		private set
	var freshMask: IntArray? = null
		private set
	var connPerSlot: BooleanArray? = null
		private set
	var freshPerSlot: BooleanArray? = null
		private set
	var qRaw: FloatArray? = null
		private set
	var aRaw: FloatArray? = null
		private set
	var hasHandL: BooleanArray? = null
		private set
	var handPosL: FloatArray? = null
		private set
	var hasHandR: BooleanArray? = null
		private set
	var handPosR: FloatArray? = null
		private set
	var hasHandRotL: BooleanArray? = null
		private set
	var handRotL: FloatArray? = null
		private set
	var handNeedResetL: BooleanArray? = null
		private set
	var hasHandRotR: BooleanArray? = null
		private set
	var handRotR: FloatArray? = null
		private set
	var handNeedResetR: BooleanArray? = null
		private set

	fun ensureAllocated() {
		if (tSec != null) return
		val cap = min(max(1, maxFrames), max(1, initialCap))
		capacity = cap
		tSec = DoubleArray(cap)
		hmdPos = FloatArray(cap * 3)
		hmdRot = FloatArray(cap * 4)
		if (useBitmasks) {
			connMask = IntArray(cap)
			if (trackFreshMask) freshMask = IntArray(cap)
		} else {
			connPerSlot = BooleanArray(cap * kAlloc)
			if (trackFreshMask) freshPerSlot = BooleanArray(cap * kAlloc)
		}
		qRaw = FloatArray(cap * kAlloc * 4)
		aRaw = FloatArray(cap * kAlloc * 3)
		hasHandL = BooleanArray(cap)
		handPosL = FloatArray(cap * 3)
		hasHandR = BooleanArray(cap)
		handPosR = FloatArray(cap * 3)
		if (includeHandRotAndReset) {
			hasHandRotL = BooleanArray(cap)
			handRotL = FloatArray(cap * 4)
			handNeedResetL = BooleanArray(cap)
			hasHandRotR = BooleanArray(cap)
			handRotR = FloatArray(cap * 4)
			handNeedResetR = BooleanArray(cap)
		}
	}

	fun ensureCapacity(needed: Int): Boolean {
		if (needed <= capacity) return true
		if (capacity >= maxFrames || needed > maxFrames) return false
		if (tSec == null) {
			ensureAllocated()
			if (needed <= capacity) return true
		}
		val grown = capacity.toLong() + max(initialCap, capacity / 2).toLong()
		val newCap = min(maxFrames.toLong(), max(needed.toLong(), grown)).toInt()
		if (newCap <= capacity) return false
		tSec = tSec?.copyOf(newCap)
		hmdPos = hmdPos?.copyOf(newCap * 3)
		hmdRot = hmdRot?.copyOf(newCap * 4)
		connMask = connMask?.copyOf(newCap)
		freshMask = freshMask?.copyOf(newCap)
		connPerSlot = connPerSlot?.copyOf(newCap * kAlloc)
		freshPerSlot = freshPerSlot?.copyOf(newCap * kAlloc)
		qRaw = qRaw?.copyOf(newCap * kAlloc * 4)
		aRaw = aRaw?.copyOf(newCap * kAlloc * 3)
		hasHandL = hasHandL?.copyOf(newCap)
		handPosL = handPosL?.copyOf(newCap * 3)
		hasHandR = hasHandR?.copyOf(newCap)
		handPosR = handPosR?.copyOf(newCap * 3)
		hasHandRotL = hasHandRotL?.copyOf(newCap)
		handRotL = handRotL?.copyOf(newCap * 4)
		handNeedResetL = handNeedResetL?.copyOf(newCap)
		hasHandRotR = hasHandRotR?.copyOf(newCap)
		handRotR = handRotR?.copyOf(newCap * 4)
		handNeedResetR = handNeedResetR?.copyOf(newCap)
		capacity = newCap
		return true
	}

	fun release() {
		count = 0
		capacity = 0
		tSec = null
		hmdPos = null
		hmdRot = null
		connMask = null
		freshMask = null
		connPerSlot = null
		freshPerSlot = null
		qRaw = null
		aRaw = null
		hasHandL = null
		handPosL = null
		hasHandR = null
		handPosR = null
		hasHandRotL = null
		handRotL = null
		handNeedResetL = null
		hasHandRotR = null
		handRotR = null
		handNeedResetR = null
	}

	private fun prepareAppendIndex(): Int {
		val idx = count
		if (idx >= maxFrames) return -1
		ensureAllocated()
		if (idx >= capacity && !ensureCapacity(idx + 1)) return -1
		return idx
	}

	private fun prepareBitmaskIndex(cMask: Int, fMask: Int): Int {
		if (!useBitmasks) throw IllegalStateException("appendBitmask requires useBitmasks=true")
		val idx = prepareAppendIndex()
		if (idx < 0) return -1
		connMask!![idx] = cMask
		freshMask?.set(idx, fMask)
		return idx
	}

	private fun writeCommonFrame(idx: Int, t: Double, hPos3: FloatArray, hRot4: FloatArray, qRawFlat: FloatArray, aRawFlat: FloatArray, hasL: Boolean, hPosL3: FloatArray, hasR: Boolean, hPosR3: FloatArray) {
		tSec!![idx] = t
		System.arraycopy(hPos3, 0, hmdPos!!, idx * 3, 3)
		System.arraycopy(hRot4, 0, hmdRot!!, idx * 4, 4)
		val qCopy = min(kAlloc * 4, qRawFlat.size)
		if (qCopy > 0) System.arraycopy(qRawFlat, 0, qRaw!!, idx * kAlloc * 4, qCopy)
		val aCopy = min(kAlloc * 3, aRawFlat.size)
		if (aCopy > 0) System.arraycopy(aRawFlat, 0, aRaw!!, idx * kAlloc * 3, aCopy)
		hasHandL!![idx] = hasL
		System.arraycopy(hPosL3, 0, handPosL!!, idx * 3, 3)
		hasHandR!![idx] = hasR
		System.arraycopy(hPosR3, 0, handPosR!!, idx * 3, 3)
	}

	private fun writeQuat4OrIdentity(dst: FloatArray, dstOff: Int, src4: FloatArray?) {
		if (src4 != null) {
			System.arraycopy(src4, 0, dst, dstOff, 4)
		} else {
			dst[dstOff + 0] = 0f
			dst[dstOff + 1] = 0f
			dst[dstOff + 2] = 0f
			dst[dstOff + 3] = 1f
		}
	}

	private fun writeHandRotAndReset(idx: Int, hasRotL: Boolean, hRotL4: FloatArray?, needRstL: Boolean, hasRotR: Boolean, hRotR4: FloatArray?, needRstR: Boolean) {
		if (!includeHandRotAndReset) return
		hasHandRotL!![idx] = hasRotL
		writeQuat4OrIdentity(handRotL!!, idx * 4, hRotL4)
		handNeedResetL!![idx] = needRstL
		hasHandRotR!![idx] = hasRotR
		writeQuat4OrIdentity(handRotR!!, idx * 4, hRotR4)
		handNeedResetR!![idx] = needRstR
	}

	fun appendFromHelper(t: Double, helper: IkSkeletonCaptureHelper, cMask: Int, fMask: Int, hmL: Int, hmR: Int) {
		val idx = prepareAppendIndex()
		if (idx < 0) return
		if (useBitmasks) {
			connMask!![idx] = cMask
			freshMask?.set(idx, fMask)
		} else {
			val sConn = helper.scratchConn
			val connCopy = min(kAlloc, sConn.size)
			if (connCopy > 0) System.arraycopy(sConn, 0, connPerSlot!!, idx * kAlloc, connCopy)
			val fPerSlot = freshPerSlot
			if (fPerSlot != null) {
				val sFresh = helper.scratchFresh
				val freshCopy = min(kAlloc, sFresh.size)
				if (freshCopy > 0) System.arraycopy(sFresh, 0, fPerSlot, idx * kAlloc, freshCopy)
			}
		}
		writeCommonFrame(
			idx, t, helper.scratchHmdPos3, helper.scratchHmdRot4, helper.scratchQRaw, helper.scratchARaw,
			(hmL and IkSkeletonCaptureHelper.HAND_BIT_POS) != 0, helper.scratchHandPosL3,
			(hmR and IkSkeletonCaptureHelper.HAND_BIT_POS) != 0, helper.scratchHandPosR3,
		)
		writeHandRotAndReset(
			idx,
			(hmL and IkSkeletonCaptureHelper.HAND_BIT_ROT) != 0,
			helper.scratchHandRotL4,
			(hmL and IkSkeletonCaptureHelper.HAND_BIT_NEED_RESET) != 0,
			(hmR and IkSkeletonCaptureHelper.HAND_BIT_ROT) != 0,
			helper.scratchHandRotR4,
			(hmR and IkSkeletonCaptureHelper.HAND_BIT_NEED_RESET) != 0,
		)
		count = idx + 1
	}

	fun appendBitmask(t: Double, cMask: Int, hPos3: FloatArray, hRot4: FloatArray, qRawFlat: FloatArray, aRawFlat: FloatArray, hasL: Boolean, hPosL3: FloatArray, hasR: Boolean, hPosR3: FloatArray) {
		val idx = prepareBitmaskIndex(cMask, cMask)
		if (idx < 0) return
		writeCommonFrame(idx, t, hPos3, hRot4, qRawFlat, aRawFlat, hasL, hPosL3, hasR, hPosR3)
		writeHandRotAndReset(idx, false, null, !hasL, false, null, !hasR)
		count = idx + 1
	}

	fun appendBitmask(t: Double, cMask: Int, fMask: Int, hPos3: FloatArray, hRot4: FloatArray, qRawFlat: FloatArray, aRawFlat: FloatArray, hasL: Boolean, hPosL3: FloatArray, hasRotL: Boolean, hRotL4: FloatArray, needRstL: Boolean, hasR: Boolean, hPosR3: FloatArray, hasRotR: Boolean, hRotR4: FloatArray, needRstR: Boolean) {
		val idx = prepareBitmaskIndex(cMask, fMask)
		if (idx < 0) return
		writeCommonFrame(idx, t, hPos3, hRot4, qRawFlat, aRawFlat, hasL, hPosL3, hasR, hPosR3)
		writeHandRotAndReset(idx, hasRotL, hRotL4, needRstL, hasRotR, hRotR4, needRstR)
		count = idx + 1
	}

	/**
	 * Zero-allocation in-place 2x compaction keeping even-indexed frames (`0, 2, 4, ...`).
	 * Keeps memory strictly bounded at `<= maxFrames` for long calibrations under `-Xmx128M`.
	 */
	fun compactHalfInPlace(): Int {
		if (count <= 1) return count
		val newCount = (count + 1) / 2
		compactDouble1(tSec, newCount)
		compactFloatStride(hmdPos, 3, newCount)
		compactFloatStride(hmdRot, 4, newCount)
		compactInt1(connMask, newCount)
		compactInt1(freshMask, newCount)
		compactBoolStride(connPerSlot, kAlloc, newCount)
		compactBoolStride(freshPerSlot, kAlloc, newCount)
		compactFloatStride(qRaw, kAlloc * 4, newCount)
		compactFloatStride(aRaw, kAlloc * 3, newCount)
		compactBoolStride(hasHandL, 1, newCount)
		compactFloatStride(handPosL, 3, newCount)
		compactBoolStride(hasHandR, 1, newCount)
		compactFloatStride(handPosR, 3, newCount)
		compactBoolStride(hasHandRotL, 1, newCount)
		compactFloatStride(handRotL, 4, newCount)
		compactBoolStride(handNeedResetL, 1, newCount)
		compactBoolStride(hasHandRotR, 1, newCount)
		compactFloatStride(handRotR, 4, newCount)
		compactBoolStride(handNeedResetR, 1, newCount)
		count = newCount
		return newCount
	}

	private fun compactDouble1(arr: DoubleArray?, newCount: Int) {
		if (arr == null) return
		for (d in 1 until newCount) arr[d] = arr[d shl 1]
	}

	private fun compactInt1(arr: IntArray?, newCount: Int) {
		if (arr == null) return
		for (d in 1 until newCount) arr[d] = arr[d shl 1]
	}

	private fun compactBoolStride(arr: BooleanArray?, stride: Int, newCount: Int) {
		if (arr == null) return
		if (stride == 1) {
			for (d in 1 until newCount) arr[d] = arr[d shl 1]
		} else {
			for (d in 1 until newCount) {
				System.arraycopy(arr, (d shl 1) * stride, arr, d * stride, stride)
			}
		}
	}

	private fun compactFloatStride(arr: FloatArray?, stride: Int, newCount: Int) {
		if (arr == null) return
		for (d in 1 until newCount) {
			System.arraycopy(arr, (d shl 1) * stride, arr, d * stride, stride)
		}
	}
}

/** Zero-allocation hand/controller fallback resolver shared across 200 Hz IK loops and [LiveSwapMonitor]. */
internal class HandFallbackCache {
	companion object {
		const val FALLBACK_LOOKUP_INTERVAL_NS = 500_000_000L
	}

	private var cachedFallbackL: Tracker? = null
	private var cachedFallbackR: Tracker? = null
	private var lastCtrlLookupNs: Long = 0L
	private var hasCtrlLookup: Boolean = false
	var resolvedL: Tracker? = null
		private set
	var resolvedR: Tracker? = null
		private set

	fun clear() {
		cachedFallbackL = null
		cachedFallbackR = null
		lastCtrlLookupNs = 0L
		hasCtrlLookup = false
		resolvedL = null
		resolvedR = null
	}

	fun resolve(skeleton: HumanSkeleton, nowNs: Long) {
		var lHand = skeleton.leftHandTracker
		var rHand = skeleton.rightHandTracker
		if (lHand == null || rHand == null) {
			val fbList = skeleton.highRateRecorder.fallbackTrackersOverride
			if (fbList != null) {
				if (lHand == null) lHand = HighRateRecorder.resolveControllerTracker(skeleton, wantLeft = true, exclude = rHand, allTrackersOverride = fbList)
				if (rHand == null) rHand = HighRateRecorder.resolveControllerTracker(skeleton, wantLeft = false, exclude = lHand, allTrackersOverride = fbList)
			} else {
				if (cachedFallbackL?.status?.sendData != true) cachedFallbackL = null
				if (cachedFallbackR?.status?.sendData != true) cachedFallbackR = null
				if (!hasCtrlLookup || (nowNs - lastCtrlLookupNs) >= FALLBACK_LOOKUP_INTERVAL_NS) {
					lastCtrlLookupNs = nowNs
					hasCtrlLookup = true
					if (lHand == null) cachedFallbackL = HighRateRecorder.resolveControllerTracker(skeleton, wantLeft = true, exclude = rHand)
					if (rHand == null) cachedFallbackR = HighRateRecorder.resolveControllerTracker(skeleton, wantLeft = false, exclude = lHand ?: cachedFallbackL)
				}
				if (lHand == null) lHand = cachedFallbackL
				if (rHand == null) rHand = cachedFallbackR
			}
		}
		resolvedL = lHand
		resolvedR = rHand
	}
}

/** Preallocated zero-allocation tick gating, timestamp tracking, hand resolution, and scratch packing helper. */
internal class IkSkeletonCaptureHelper(initialMaxTrackers: Int = IkDefaults.NUM_IMUS) {
	companion object {
		const val DEFAULT_MIN_SAMPLE_INTERVAL_NS = 5_000_000L
		const val MAX_SAMPLE_INTERVAL_NS = 40_000_000L
		const val MIN_SAMPLE_INTERVAL_NS = DEFAULT_MIN_SAMPLE_INTERVAL_NS
		const val HEARTBEAT_INTERVAL_NS = 40_000_000L
		const val STALE_IMU_NS = 100_000_000L
		const val HAND_BIT_POS = 1
		const val HAND_BIT_ROT = 2
		const val HAND_BIT_NEED_RESET = 4
	}

	var minSampleIntervalNs: Long = DEFAULT_MIN_SAMPLE_INTERVAL_NS
	private val initialSlots = max(1, initialMaxTrackers)
	var prevTickTrackerNs: LongArray = LongArray(initialSlots)
		private set
	var prevHeadTickNs: Long = 0L
		private set
	var prevHandLTickNs: Long = 0L
		private set
	var prevHandRTickNs: Long = 0L
		private set
	var lastSampleNs: Long = 0L
		private set
	var hasLastSample: Boolean = false
		private set
	val handCache = HandFallbackCache()
	val scratchHmdPos3 = FloatArray(3)
	val scratchHmdRot4 = floatArrayOf(0f, 0f, 0f, 1f)
	var scratchQRaw: FloatArray = FloatArray(initialSlots * 4)
		private set
	var scratchARaw: FloatArray = FloatArray(initialSlots * 3)
		private set
	var scratchConn: BooleanArray = BooleanArray(initialSlots)
		private set
	var scratchFresh: BooleanArray = BooleanArray(initialSlots)
		private set
	val scratchHandPosL3 = FloatArray(3)
	val scratchHandRotL4 = floatArrayOf(0f, 0f, 0f, 1f)
	val scratchHandPosR3 = FloatArray(3)
	val scratchHandRotR4 = floatArrayOf(0f, 0f, 0f, 1f)
	var resolvedHandL: Tracker? = null
		private set
	var resolvedHandR: Tracker? = null
		private set

	fun ensureSlotCapacity(kSlots: Int) {
		val needed = max(1, kSlots)
		if (prevTickTrackerNs.size < needed) prevTickTrackerNs = prevTickTrackerNs.copyOf(needed)
		if (scratchQRaw.size < needed * 4) scratchQRaw = FloatArray(needed * 4)
		if (scratchARaw.size < needed * 3) scratchARaw = FloatArray(needed * 3)
		if (scratchConn.size < needed) scratchConn = BooleanArray(needed)
		if (scratchFresh.size < needed) scratchFresh = BooleanArray(needed)
	}

	fun resetTickStampsOnly() {
		lastSampleNs = 0L
		hasLastSample = false
		prevTickTrackerNs.fill(0L)
		prevHeadTickNs = 0L
		prevHandLTickNs = 0L
		prevHandRTickNs = 0L
	}

	fun clearTickTiming() {
		resetTickStampsOnly()
		handCache.clear()
		resolvedHandL = null
		resolvedHandR = null
	}

	fun resetTiming() {
		clearTickTiming()
		minSampleIntervalNs = DEFAULT_MIN_SAMPLE_INTERVAL_NS
	}

	fun doubleSampleInterval(): Long {
		minSampleIntervalNs = min(MAX_SAMPLE_INTERVAL_NS, minSampleIntervalNs * 2L)
		return minSampleIntervalNs
	}

	fun isTickReady200Hz(nowNs: Long, trackers: Array<out Tracker?>, nTrackers: Int, head: Tracker?): Boolean {
		val elapsedNs = if (!hasLastSample) Long.MAX_VALUE else nowNs - lastSampleNs
		if (elapsedNs < minSampleIntervalNs) return false
		val limit = min(max(0, nTrackers), trackers.size)
		if (limit > prevTickTrackerNs.size) ensureSlotCapacity(limit)
		var hasAnyDataTick = false
		var anyAdvanced = false
		for (k in 0 until limit) {
			val tr = trackers[k] ?: continue
			val tick = tr.lastDataTickNs
			if (tick != 0L) {
				hasAnyDataTick = true
				if (tick != prevTickTrackerNs[k]) anyAdvanced = true
			}
		}
		val headTick = head?.lastDataTickNs ?: 0L
		if (headTick != 0L) {
			hasAnyDataTick = true
			if (headTick != prevHeadTickNs) anyAdvanced = true
		}
		return !hasLastSample || elapsedNs >= HEARTBEAT_INTERVAL_NS || anyAdvanced || !hasAnyDataTick
	}

	fun resolveHands(skeleton: HumanSkeleton, nowNs: Long) {
		handCache.resolve(skeleton, nowNs)
		resolvedHandL = handCache.resolvedL
		resolvedHandR = handCache.resolvedR
	}

	fun recordTickTimestamps(trackers: Array<out Tracker?>, nTrackers: Int, head: Tracker?, lHand: Tracker?, rHand: Tracker?, nowNs: Long) {
		val limit = min(max(0, nTrackers), trackers.size)
		if (limit > prevTickTrackerNs.size) ensureSlotCapacity(limit)
		for (k in 0 until limit) prevTickTrackerNs[k] = trackers[k]?.lastDataTickNs ?: 0L
		prevHeadTickNs = head?.lastDataTickNs ?: 0L
		prevHandLTickNs = lHand?.lastDataTickNs ?: 0L
		prevHandRTickNs = rHand?.lastDataTickNs ?: 0L
		lastSampleNs = nowNs
		hasLastSample = true
	}

	fun packHand(hand: Tracker?, isLeft: Boolean, skeleton: HumanSkeleton, requireFinite: Boolean, absentNeedReset: Boolean): Int {
		val posOut = if (isLeft) scratchHandPosL3 else scratchHandPosR3
		val rotOut = if (isLeft) scratchHandRotL4 else scratchHandRotR4
		if (hand != null && hand.hasPosition && hand.status.sendData) {
			val p = hand.position
			if (!requireFinite || IkMath.isFiniteXYZ(p.x, p.y, p.z)) {
				var mask = HAND_BIT_POS
				posOut[0] = p.x
				posOut[1] = p.y
				posOut[2] = p.z
				var hasValidRot = false
				if (hand.hasRotation) {
					val q = hand.getRotation()
					if (!requireFinite || IkMath.isFiniteNonZeroQuat(q, 1e-24)) {
						hasValidRot = true
						mask = mask or HAND_BIT_ROT
						rotOut[0] = q.x
						rotOut[1] = q.y
						rotOut[2] = q.z
						rotOut[3] = q.w
					}
				}
				if (!hasValidRot) {
					rotOut[0] = 0f
					rotOut[1] = 0f
					rotOut[2] = 0f
					rotOut[3] = 1f
				}
				val trackingFromCtrl = if (isLeft) skeleton.isTrackingLeftArmFromController else skeleton.isTrackingRightArmFromController
				if (!trackingFromCtrl || hand.needReset) mask = mask or HAND_BIT_NEED_RESET
				return mask
			}
		}
		posOut[0] = 0f
		posOut[1] = 0f
		posOut[2] = 0f
		rotOut[0] = 0f
		rotOut[1] = 0f
		rotOut[2] = 0f
		rotOut[3] = 1f
		return if (absentNeedReset) HAND_BIT_NEED_RESET else 0
	}
}

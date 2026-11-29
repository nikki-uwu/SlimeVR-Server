package dev.slimevr.tracking.processor.ik

import dev.slimevr.config.ArmsResetModes
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.skeleton.HighRateRecorder
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import io.github.axisangles.ktmath.Quaternion
import kotlin.math.PI
import kotlin.math.acos
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Unified First-Time Setup calibrator combining:
 *  - Blind physical IMU discovery (assigned + unassigned body IMUs across 6T/7T/9T)
 *  - Zero-alloc full-rate (`200 Hz`) SoA capture of raw IMUs, HMD, and hand controllers
 *  - [BlindTrackerAutoId] automatic assignment & swap detection (`SNR_LR >= 15.0`)
 *  - [PhysicsProportionsCalibrator] proportions + SmartStand mounting + `zpSVF4` strap warm-start
 *  - Re-solving on `"apply"` when tracker swaps are accepted, synchronous skeleton/VRServer update
 */
class FirstTimeSetupCalibrator {

	enum class SetupState {
		IDLE,
		CAPTURING,
		SOLVED,
		ERROR,
	}

	companion object {
		const val INITIAL_CAP = PhysicsProportionsCalibrator.INITIAL_CAP
		const val MAX_FRAMES = PhysicsProportionsCalibrator.MAX_FRAMES
		const val MIN_SAMPLE_INTERVAL_NS = PhysicsProportionsCalibrator.MIN_SAMPLE_INTERVAL_NS
		const val HEARTBEAT_INTERVAL_NS = PhysicsProportionsCalibrator.HEARTBEAT_INTERVAL_NS
		const val READY_MIN_FRAMES = 150
		const val READY_MIN_SEC = 5.0
		const val SNR_LR_CONFIDENT = 15.0

		private const val STALE_IMU_NS = 100_000_000L
		private const val RAD_TO_DEG = 180.0 / PI
		private const val MAX_LIVE_SCAN = 64

		fun isPhysicalBodyImu(tr: Tracker): Boolean = !tr.isInternal &&
			!tr.isHmd &&
			!tr.isComputed &&
			!tr.hasPosition &&
			tr.hasRotation &&
			tr.status.sendData

		fun slotForTrackerPosition(pos: TrackerPosition?, hasChestTracker: Boolean): Int = when (pos) {
			TrackerPosition.HIP -> IkDefaults.IMU_HIP
			TrackerPosition.WAIST -> IkDefaults.IMU_WAIST
			TrackerPosition.CHEST -> IkDefaults.IMU_CHEST
			TrackerPosition.UPPER_CHEST -> if (!hasChestTracker) IkDefaults.IMU_CHEST else -1
			TrackerPosition.LEFT_UPPER_LEG -> IkDefaults.IMU_L_THIGH
			TrackerPosition.RIGHT_UPPER_LEG -> IkDefaults.IMU_R_THIGH
			TrackerPosition.LEFT_LOWER_LEG -> IkDefaults.IMU_L_SHIN
			TrackerPosition.RIGHT_LOWER_LEG -> IkDefaults.IMU_R_SHIN
			TrackerPosition.LEFT_UPPER_ARM -> IkDefaults.IMU_L_UA
			TrackerPosition.RIGHT_UPPER_ARM -> IkDefaults.IMU_R_UA
			else -> -1
		}

		fun trackerPositionForSlot(slot: Int): TrackerPosition = when (slot) {
			IkDefaults.IMU_HIP -> TrackerPosition.HIP
			IkDefaults.IMU_WAIST -> TrackerPosition.WAIST
			IkDefaults.IMU_CHEST -> TrackerPosition.CHEST
			IkDefaults.IMU_L_THIGH -> TrackerPosition.LEFT_UPPER_LEG
			IkDefaults.IMU_R_THIGH -> TrackerPosition.RIGHT_UPPER_LEG
			IkDefaults.IMU_L_SHIN -> TrackerPosition.LEFT_LOWER_LEG
			IkDefaults.IMU_R_SHIN -> TrackerPosition.RIGHT_LOWER_LEG
			IkDefaults.IMU_L_UA -> TrackerPosition.LEFT_UPPER_ARM
			IkDefaults.IMU_R_UA -> TrackerPosition.RIGHT_UPPER_ARM
			else -> throw IllegalArgumentException("Invalid body IMU slot: $slot")
		}

		private fun isTorsoTier(tier: BoneTier): Boolean = tier == BoneTier.HIP ||
			tier == BoneTier.WAIST ||
			tier == BoneTier.CHEST

		private fun isTorsoSlot(slot: Int): Boolean = slot == IkDefaults.IMU_HIP ||
			slot == IkDefaults.IMU_WAIST ||
			slot == IkDefaults.IMU_CHEST

		private fun angSpeedDegFlat(rA: DoubleArray, offA: Int, rB: DoubleArray, offB: Int, dt: Double): Double {
			var tr = 0.0
			for (c in 0 until 9) {
				tr += rA[offA + c] * rB[offB + c]
			}
			val cosA = ((tr - 1.0) * 0.5).coerceIn(-1.0, 1.0)
			return acos(cosA) * RAD_TO_DEG / max(dt, 1e-3)
		}

		private fun cosTiltRelativeFlat(curR: DoubleArray, offCur: Int, refR: DoubleArray, offRef: Int): Double = (
			curR[offCur + 3] *
				refR[offRef + 3] +
				curR[offCur + 4] *
				refR[offRef + 4] +
				curR[offCur + 5] *
				refR[offRef + 5]
			).coerceIn(-1.0, 1.0)

		private fun skeletonTrackerAtIndex(skeleton: HumanSkeleton, idx: Int): Tracker? = when (idx) {
			0 -> skeleton.headTracker
			1 -> skeleton.neckTracker
			2 -> skeleton.upperChestTracker
			3 -> skeleton.chestTracker
			4 -> skeleton.waistTracker
			5 -> skeleton.hipTracker
			6 -> skeleton.leftUpperLegTracker
			7 -> skeleton.rightUpperLegTracker
			8 -> skeleton.leftLowerLegTracker
			9 -> skeleton.rightLowerLegTracker
			10 -> skeleton.leftFootTracker
			11 -> skeleton.rightFootTracker
			12 -> skeleton.leftUpperArmTracker
			13 -> skeleton.rightUpperArmTracker
			14 -> skeleton.leftLowerArmTracker
			15 -> skeleton.rightLowerArmTracker
			16 -> skeleton.leftHandTracker
			17 -> skeleton.rightHandTracker
			18 -> skeleton.leftShoulderTracker
			19 -> skeleton.rightShoulderTracker
			else -> null
		}

		private const val SKELETON_TRACKER_SLOTS = 20

		internal fun collectAllTrackersForSync(
			skeleton: HumanSkeleton,
			extraTrackers: List<Tracker>,
		): List<Tracker> {
			val out = ArrayList<Tracker>(24)
			fun addUnique(tr: Tracker?) {
				if (tr == null) return
				for (i in 0 until out.size) {
					if (out[i] === tr) return
				}
				out.add(tr)
			}
			for (i in 0 until SKELETON_TRACKER_SLOTS) {
				addUnique(skeletonTrackerAtIndex(skeleton, i))
			}
			for (i in 0 until extraTrackers.size) {
				addUnique(extraTrackers[i])
			}
			return out
		}
	}

	@Volatile
	var captureState: SetupState = SetupState.IDLE
		private set

	val isCapturing: Boolean
		get() = captureState == SetupState.CAPTURING

	val isIdle: Boolean
		get() = captureState == SetupState.IDLE

	private fun isFiniteXYZ(x: Float, y: Float, z: Float): Boolean = x.isFinite() && y.isFinite() && z.isFinite()

	private fun isFiniteNonZeroQuat(q: Quaternion): Boolean {
		val x = q.x.toDouble()
		val y = q.y.toDouble()
		val z = q.z.toDouble()
		val w = q.w.toDouble()
		val n2 = x * x + y * y + z * z + w * w
		return n2.isFinite() && n2 > 1e-24
	}

	// Zero-alloc live IMU counting scratch
	private val liveCountsOut3 = IntArray(3)
	private val scanSeenTrackers = arrayOfNulls<Tracker>(MAX_LIVE_SCAN)

	// Snapshotted trackers for the active capture/solve session
	private var kTotal: Int = 0
	private var capturedTrackers: Array<Tracker> = emptyArray()
	private var initialSlots: IntArray = IntArray(0)
	private var snapAssignedCount: Int = 0
	private var snapUnassignedCount: Int = 0
	private var snapshotPoolTrackers: List<Tracker> = emptyList()

	// SoA capture buffers (allocated dynamically from INITIAL_CAP up to MAX_FRAMES, nulled on apply/cancel/error/shutdown)
	private var frameCount: Int = 0
	private var capCapacity: Int = 0
	private var bufKTotal: Int = 0
	private var bufTSec: DoubleArray? = null
	private var bufHmdPos: FloatArray? = null
	private var bufHmdRot: FloatArray? = null
	private var bufConn: BooleanArray? = null
	private var bufFresh: BooleanArray? = null
	private var bufQRaw: FloatArray? = null
	private var bufARaw: FloatArray? = null
	private var bufHasHandL: BooleanArray? = null
	private var bufHasHandRotL: BooleanArray? = null
	private var bufHandPosL: FloatArray? = null
	private var bufHandRotL: FloatArray? = null
	private var bufHandNeedResetL: BooleanArray? = null
	private var bufHasHandR: BooleanArray? = null
	private var bufHasHandRotR: BooleanArray? = null
	private var bufHandPosR: FloatArray? = null
	private var bufHandRotR: FloatArray? = null
	private var bufHandNeedResetR: BooleanArray? = null

	// Preallocated capture tick scratch (zero allocation per tick)
	private var prevTickTrackerNs: LongArray = LongArray(0)
	private var prevHeadTickNs: Long = 0L
	private var prevHandLTickNs: Long = 0L
	private var prevHandRTickNs: Long = 0L
	private var liveCurRawMats: DoubleArray = DoubleArray(0)
	private var livePrevRawMats: DoubleArray = DoubleArray(0)
	private var liveRefRawMats: DoubleArray = DoubleArray(0)
	private val liveCurHmdMat = DoubleArray(9)
	private val livePrevHmdMat = DoubleArray(9)
	private val livePrevHmdPos = FloatArray(3)
	private var hasLivePrev: Boolean = false
	private var hasLiveRef: Boolean = false
	private var prevLiveTSec: Double = 0.0
	private var standYRef: Double = 0.0
	private var standStillAccumS: Double = 0.0
	private var cachedFallbackL: Tracker? = null
	private var cachedFallbackR: Tracker? = null
	private var lastCtrlLookupNs: Long = 0L

	private var startNs: Long = 0L
	private var lastSampleNs: Long = 0L
	private var lastElapsedSec: Double = 0.0
	private var liveHeadTurnFrames: Int = 0
	private var liveSquatBendFrames: Int = 0
	private var liveStandLocked: Boolean = false

	// Solve state retained between stop and apply
	private var pendingPropCal: PhysicsProportionsCalibrator? = null
	private var pendingProp: PhysicsProportionsCalibrator.CalibrationProposal? = null
	private var pendingAutoId: AutoIdResult? = null
	private var pendingSwapCandidates: List<SwapCandidate> = emptyList()
	private var pendingCanonicalSlots: IntArray = IntArray(0)
	private var pendingArmsMode: ArmsResetModes = ArmsResetModes.BACK

	@Volatile
	private var lastSummary: IkHeadingManager.SetupSummaryView? = null

	@Volatile
	private var lastError: String? = null

	private fun scanPhysicalImus(
		skeleton: HumanSkeleton,
		outTrackers: MutableList<Tracker>?,
		outSlots: MutableList<Int>?,
		outPool: MutableList<Tracker>?,
		outCounts3: IntArray,
	) {
		val srv = skeleton.humanPoseManager.server
		val fb = skeleton.highRateRecorder.fallbackTrackersOverride
		val listPool = srv?.allTrackers ?: fb

		var poolCount = 0
		var hasChestPos = (skeleton.chestTracker != null)
		if (listPool != null) {
			val sz = listPool.size
			for (i in 0 until sz) {
				val tr = listPool[i]
				if (outPool != null) outPool.add(tr)
				if (isPhysicalBodyImu(tr) && tr.trackerPosition == TrackerPosition.CHEST) {
					hasChestPos = true
				}
			}
			poolCount = sz
		} else {
			for (i in 0 until SKELETON_TRACKER_SLOTS) {
				val tr = skeletonTrackerAtIndex(skeleton, i) ?: continue
				if (outPool != null) outPool.add(tr)
				if (isPhysicalBodyImu(tr) && tr.trackerPosition == TrackerPosition.CHEST) {
					hasChestPos = true
				}
			}
			poolCount = SKELETON_TRACKER_SLOTS
		}

		var seenCount = 0
		var usedSlotMask = 0
		var total = 0
		var assigned = 0
		var unassigned = 0

		for (i in 0 until poolCount) {
			val tr = if (listPool != null) listPool[i] else skeletonTrackerAtIndex(skeleton, i)
			if (tr == null || !isPhysicalBodyImu(tr)) continue
			var dup = false
			for (s in 0 until seenCount) {
				if (scanSeenTrackers[s] === tr) {
					dup = true
					break
				}
			}
			if (dup) continue
			if (seenCount < MAX_LIVE_SCAN) {
				scanSeenTrackers[seenCount++] = tr
			}

			val pos = tr.trackerPosition
			if (pos == null) {
				total++
				unassigned++
				outTrackers?.add(tr)
				outSlots?.add(-1)
			} else {
				val slot = slotForTrackerPosition(pos, hasChestPos)
				if (slot < 0) continue
				if ((usedSlotMask and (1 shl slot)) != 0) continue
				usedSlotMask = usedSlotMask or (1 shl slot)
				total++
				assigned++
				outTrackers?.add(tr)
				outSlots?.add(slot)
			}
		}

		for (s in 0 until seenCount) {
			scanSeenTrackers[s] = null
		}
		outCounts3[0] = total
		outCounts3[1] = assigned
		outCounts3[2] = unassigned
	}

	private fun allocateBuffers(k: Int) {
		val kAlloc = max(1, k)
		val cap = INITIAL_CAP
		bufKTotal = kAlloc
		capCapacity = cap
		bufTSec = DoubleArray(cap)
		bufHmdPos = FloatArray(cap * 3)
		bufHmdRot = FloatArray(cap * 4)
		bufConn = BooleanArray(cap * kAlloc)
		bufFresh = BooleanArray(cap * kAlloc)
		bufQRaw = FloatArray(cap * kAlloc * 4)
		bufARaw = FloatArray(cap * kAlloc * 3)
		bufHasHandL = BooleanArray(cap)
		bufHasHandRotL = BooleanArray(cap)
		bufHandPosL = FloatArray(cap * 3)
		bufHandRotL = FloatArray(cap * 4)
		bufHandNeedResetL = BooleanArray(cap)
		bufHasHandR = BooleanArray(cap)
		bufHasHandRotR = BooleanArray(cap)
		bufHandPosR = FloatArray(cap * 3)
		bufHandRotR = FloatArray(cap * 4)
		bufHandNeedResetR = BooleanArray(cap)

		prevTickTrackerNs = LongArray(kAlloc)
		liveCurRawMats = DoubleArray(kAlloc * 9)
		livePrevRawMats = DoubleArray(kAlloc * 9)
		liveRefRawMats = DoubleArray(kAlloc * 9)
	}

	private fun ensureCaptureCapacity(needed: Int) {
		if (needed <= capCapacity) return
		val newCap = kotlin.math.min(
			MAX_FRAMES,
			max(needed, capCapacity + max(INITIAL_CAP, capCapacity / 2)),
		)
		val kAlloc = max(1, bufKTotal)
		bufTSec = bufTSec!!.copyOf(newCap)
		bufHmdPos = bufHmdPos!!.copyOf(newCap * 3)
		bufHmdRot = bufHmdRot!!.copyOf(newCap * 4)
		bufConn = bufConn!!.copyOf(newCap * kAlloc)
		bufFresh = bufFresh!!.copyOf(newCap * kAlloc)
		bufQRaw = bufQRaw!!.copyOf(newCap * kAlloc * 4)
		bufARaw = bufARaw!!.copyOf(newCap * kAlloc * 3)
		bufHasHandL = bufHasHandL!!.copyOf(newCap)
		bufHasHandRotL = bufHasHandRotL!!.copyOf(newCap)
		bufHandPosL = bufHandPosL!!.copyOf(newCap * 3)
		bufHandRotL = bufHandRotL!!.copyOf(newCap * 4)
		bufHandNeedResetL = bufHandNeedResetL!!.copyOf(newCap)
		bufHasHandR = bufHasHandR!!.copyOf(newCap)
		bufHasHandRotR = bufHasHandRotR!!.copyOf(newCap)
		bufHandPosR = bufHandPosR!!.copyOf(newCap * 3)
		bufHandRotR = bufHandRotR!!.copyOf(newCap * 4)
		bufHandNeedResetR = bufHandNeedResetR!!.copyOf(newCap)
		capCapacity = newCap
	}

	private fun releaseCaptureFrames() {
		frameCount = 0
		capCapacity = 0
		bufKTotal = 0
		bufTSec = null
		bufHmdPos = null
		bufHmdRot = null
		bufConn = null
		bufFresh = null
		bufQRaw = null
		bufARaw = null
		bufHasHandL = null
		bufHasHandRotL = null
		bufHandPosL = null
		bufHandRotL = null
		bufHandNeedResetL = null
		bufHasHandR = null
		bufHasHandRotR = null
		bufHandPosR = null
		bufHandRotR = null
		bufHandNeedResetR = null
		prevTickTrackerNs = LongArray(0)
		liveCurRawMats = DoubleArray(0)
		livePrevRawMats = DoubleArray(0)
		liveRefRawMats = DoubleArray(0)
		cachedFallbackL = null
		cachedFallbackR = null
		lastCtrlLookupNs = 0L
	}

	private fun clearPendingSolve() {
		pendingPropCal = null
		pendingProp = null
		pendingAutoId = null
		pendingSwapCandidates = emptyList()
		pendingCanonicalSlots = IntArray(0)
		snapshotPoolTrackers = emptyList()
	}

	@Synchronized
	fun start(skeleton: HumanSkeleton) {
		releaseCaptureFrames()
		clearPendingSolve()
		lastSummary = null
		lastError = null

		val trackersList = ArrayList<Tracker>(12)
		val slotsList = ArrayList<Int>(12)
		val poolList = ArrayList<Tracker>(24)
		scanPhysicalImus(skeleton, trackersList, slotsList, poolList, liveCountsOut3)

		kTotal = trackersList.size
		capturedTrackers = trackersList.toTypedArray()
		initialSlots = IntArray(kTotal) { slotsList[it] }
		snapAssignedCount = liveCountsOut3[1]
		snapUnassignedCount = liveCountsOut3[2]
		snapshotPoolTrackers = poolList

		pendingArmsMode = skeleton.leftUpperArmTracker?.resetsHandler?.armsResetMode
			?: skeleton.rightUpperArmTracker?.resetsHandler?.armsResetMode
			?: ArmsResetModes.BACK

		allocateBuffers(kTotal)

		startNs = 0L
		lastSampleNs = 0L
		lastElapsedSec = 0.0
		prevHeadTickNs = 0L
		prevHandLTickNs = 0L
		prevHandRTickNs = 0L
		hasLivePrev = false
		hasLiveRef = false
		prevLiveTSec = 0.0
		standYRef = 0.0
		standStillAccumS = 0.0
		liveHeadTurnFrames = 0
		liveSquatBendFrames = 0
		liveStandLocked = false
		captureState = SetupState.CAPTURING
	}

	@Synchronized
	fun cancel() {
		releaseCaptureFrames()
		clearPendingSolve()
		kTotal = 0
		capturedTrackers = emptyArray()
		initialSlots = IntArray(0)
		snapAssignedCount = 0
		snapUnassignedCount = 0
		lastElapsedSec = 0.0
		liveHeadTurnFrames = 0
		liveSquatBendFrames = 0
		liveStandLocked = false
		lastSummary = null
		lastError = null
		captureState = SetupState.IDLE
	}

	@Synchronized
	fun shutdown() {
		cancel()
	}

	@JvmOverloads
	@Synchronized
	fun captureTickFromSkeleton(skeleton: HumanSkeleton, nowNs: Long = System.nanoTime()) {
		if (captureState != SetupState.CAPTURING) return
		if (frameCount >= MAX_FRAMES) return

		val elapsedNs = if (lastSampleNs == 0L) Long.MAX_VALUE else nowNs - lastSampleNs
		if (elapsedNs < MIN_SAMPLE_INTERVAL_NS) return

		val head = skeleton.headTracker ?: return
		if (!head.status.sendData || !head.hasPosition || !head.hasRotation) return

		var hasAnyDataTick = false
		var anyAdvanced = false
		for (bi in 0 until kTotal) {
			val tick = capturedTrackers[bi].lastDataTickNs
			if (tick != 0L) {
				hasAnyDataTick = true
				if (tick != prevTickTrackerNs[bi]) anyAdvanced = true
			}
		}
		val headTick = head.lastDataTickNs
		if (headTick != 0L) {
			hasAnyDataTick = true
			if (headTick != prevHeadTickNs) anyAdvanced = true
		}

		val shouldSample = (lastSampleNs == 0L) ||
			(elapsedNs >= HEARTBEAT_INTERVAL_NS) ||
			(anyAdvanced || !hasAnyDataTick)
		if (!shouldSample) return

		var lHand = skeleton.leftHandTracker
		var rHand = skeleton.rightHandTracker
		if (lHand == null || rHand == null) {
			val fbList = skeleton.highRateRecorder.fallbackTrackersOverride
			if (fbList != null) {
				if (lHand == null) lHand = HighRateRecorder.resolveControllerTracker(skeleton, wantLeft = true, allTrackersOverride = fbList)
				if (rHand == null) rHand = HighRateRecorder.resolveControllerTracker(skeleton, wantLeft = false, exclude = lHand, allTrackersOverride = fbList)
			} else {
				if (cachedFallbackL?.status?.sendData != true) cachedFallbackL = null
				if (cachedFallbackR?.status?.sendData != true) cachedFallbackR = null
				if (lastCtrlLookupNs == 0L || (nowNs - lastCtrlLookupNs) >= 500_000_000L) {
					lastCtrlLookupNs = nowNs
					if (lHand == null) cachedFallbackL = HighRateRecorder.resolveControllerTracker(skeleton, wantLeft = true)
					if (rHand == null) cachedFallbackR = HighRateRecorder.resolveControllerTracker(skeleton, wantLeft = false, exclude = lHand ?: cachedFallbackL)
				}
				if (lHand == null) lHand = cachedFallbackL
				if (rHand == null) rHand = cachedFallbackR
			}
		}

		val ph = head.position
		val qh = head.getRotation()
		if (!isFiniteXYZ(ph.x, ph.y, ph.z) || !isFiniteNonZeroQuat(qh)) return

		for (bi in 0 until kTotal) {
			prevTickTrackerNs[bi] = capturedTrackers[bi].lastDataTickNs
		}
		prevHeadTickNs = headTick
		prevHandLTickNs = lHand?.lastDataTickNs ?: 0L
		prevHandRTickNs = rHand?.lastDataTickNs ?: 0L

		if (startNs == 0L) startNs = nowNs
		lastSampleNs = nowNs
		val tS = (nowNs - startNs) * 1e-9
		lastElapsedSec = tS

		val idx = frameCount
		if (idx >= capCapacity) ensureCaptureCapacity(idx + 1)
		bufTSec!![idx] = tS

		val phOff = idx * 3
		val qhOff = idx * 4
		val bHmdP = bufHmdPos!!
		val bHmdR = bufHmdRot!!
		bHmdP[phOff + 0] = ph.x
		bHmdP[phOff + 1] = ph.y
		bHmdP[phOff + 2] = ph.z
		bHmdR[qhOff + 0] = qh.x
		bHmdR[qhOff + 1] = qh.y
		bHmdR[qhOff + 2] = qh.z
		bHmdR[qhOff + 3] = qh.w
		OnlineTrackerPositionEstimator.quatToRowMajor3x3(qh, liveCurHmdMat, 0)

		val bConn = bufConn!!
		val bFresh = bufFresh!!
		val bQ = bufQRaw!!
		val bA = bufARaw!!
		for (bi in 0 until kTotal) {
			val tr = capturedTrackers[bi]
			val dstIdx = idx * kTotal + bi
			val qo = dstIdx * 4
			val ao = dstIdx * 3
			val qr = if (tr.status.sendData && tr.hasRotation) tr.getRawRotation() else Quaternion.IDENTITY
			val acc = if (tr.status.sendData && tr.hasRotation) tr.getAcceleration() else null
			val isOk = tr.status.sendData &&
				tr.hasRotation &&
				acc != null &&
				isFiniteNonZeroQuat(qr) &&
				isFiniteXYZ(acc.x, acc.y, acc.z)
			bConn[dstIdx] = isOk
			if (isOk) {
				val tickNs = tr.lastDataTickNs
				bFresh[dstIdx] = (tickNs == 0L || (nowNs - tickNs) <= STALE_IMU_NS)
				bQ[qo + 0] = qr.x
				bQ[qo + 1] = qr.y
				bQ[qo + 2] = qr.z
				bQ[qo + 3] = qr.w
				bA[ao + 0] = acc.x
				bA[ao + 1] = acc.y
				bA[ao + 2] = acc.z
				OnlineTrackerPositionEstimator.quatToRowMajor3x3(qr, liveCurRawMats, bi * 9)
			} else {
				bFresh[dstIdx] = false
				bQ[qo + 0] = 0f
				bQ[qo + 1] = 0f
				bQ[qo + 2] = 0f
				bQ[qo + 3] = 1f
				bA[ao + 0] = 0f
				bA[ao + 1] = 0f
				bA[ao + 2] = 0f
				val mOff = bi * 9
				liveCurRawMats.fill(0.0, mOff, mOff + 9)
				liveCurRawMats[mOff + 0] = 1.0
				liveCurRawMats[mOff + 4] = 1.0
				liveCurRawMats[mOff + 8] = 1.0
			}
		}

		val bHasL = bufHasHandL!!
		val bHasRotL = bufHasHandRotL!!
		val bPosL = bufHandPosL!!
		val bRotL = bufHandRotL!!
		val bNeedL = bufHandNeedResetL!!
		val pL = if (lHand != null && lHand.hasPosition && lHand.status.sendData) lHand.position else null
		if (lHand != null && pL != null && isFiniteXYZ(pL.x, pL.y, pL.z)) {
			bHasL[idx] = true
			bPosL[phOff + 0] = pL.x
			bPosL[phOff + 1] = pL.y
			bPosL[phOff + 2] = pL.z
			val qL = if (lHand.hasRotation) lHand.getRotation() else Quaternion.IDENTITY
			val validRotL = lHand.hasRotation && isFiniteNonZeroQuat(qL)
			bHasRotL[idx] = validRotL
			if (validRotL) {
				bRotL[qhOff + 0] = qL.x
				bRotL[qhOff + 1] = qL.y
				bRotL[qhOff + 2] = qL.z
				bRotL[qhOff + 3] = qL.w
			} else {
				bRotL[qhOff + 0] = 0f
				bRotL[qhOff + 1] = 0f
				bRotL[qhOff + 2] = 0f
				bRotL[qhOff + 3] = 1f
			}
			bNeedL[idx] = !skeleton.isTrackingLeftArmFromController || lHand.needReset
		} else {
			bHasL[idx] = false
			bHasRotL[idx] = false
			bPosL[phOff + 0] = 0f
			bPosL[phOff + 1] = 0f
			bPosL[phOff + 2] = 0f
			bRotL[qhOff + 0] = 0f
			bRotL[qhOff + 1] = 0f
			bRotL[qhOff + 2] = 0f
			bRotL[qhOff + 3] = 1f
			bNeedL[idx] = true
		}

		val bHasR = bufHasHandR!!
		val bHasRotR = bufHasHandRotR!!
		val bPosR = bufHandPosR!!
		val bRotR = bufHandRotR!!
		val bNeedR = bufHandNeedResetR!!
		val pR = if (rHand != null && rHand.hasPosition && rHand.status.sendData) rHand.position else null
		if (rHand != null && pR != null && isFiniteXYZ(pR.x, pR.y, pR.z)) {
			bHasR[idx] = true
			bPosR[phOff + 0] = pR.x
			bPosR[phOff + 1] = pR.y
			bPosR[phOff + 2] = pR.z
			val qR = if (rHand.hasRotation) rHand.getRotation() else Quaternion.IDENTITY
			val validRotR = rHand.hasRotation && isFiniteNonZeroQuat(qR)
			bHasRotR[idx] = validRotR
			if (validRotR) {
				bRotR[qhOff + 0] = qR.x
				bRotR[qhOff + 1] = qR.y
				bRotR[qhOff + 2] = qR.z
				bRotR[qhOff + 3] = qR.w
			} else {
				bRotR[qhOff + 0] = 0f
				bRotR[qhOff + 1] = 0f
				bRotR[qhOff + 2] = 0f
				bRotR[qhOff + 3] = 1f
			}
			bNeedR[idx] = !skeleton.isTrackingRightArmFromController || rHand.needReset
		} else {
			bHasR[idx] = false
			bHasRotR[idx] = false
			bPosR[phOff + 0] = 0f
			bPosR[phOff + 1] = 0f
			bPosR[phOff + 2] = 0f
			bRotR[qhOff + 0] = 0f
			bRotR[qhOff + 1] = 0f
			bRotR[qhOff + 2] = 0f
			bRotR[qhOff + 3] = 1f
			bNeedR[idx] = true
		}

		updateLiveProgress(tS, ph.x, ph.y, ph.z)
		frameCount = idx + 1
	}

	private fun updateLiveProgress(tS: Double, phX: Float, phY: Float, phZ: Float) {
		if (!hasLivePrev) {
			System.arraycopy(liveCurRawMats, 0, livePrevRawMats, 0, kTotal * 9)
			System.arraycopy(liveCurHmdMat, 0, livePrevHmdMat, 0, 9)
			livePrevHmdPos[0] = phX
			livePrevHmdPos[1] = phY
			livePrevHmdPos[2] = phZ
			prevLiveTSec = tS
			hasLivePrev = true
			return
		}
		val dt = max(tS - prevLiveTSec, 1e-3)
		val wh = angSpeedDegFlat(livePrevHmdMat, 0, liveCurHmdMat, 0, dt)
		val dx = (phX - livePrevHmdPos[0]).toDouble()
		val dy = (phY - livePrevHmdPos[1]).toDouble()
		val dz = (phZ - livePrevHmdPos[2]).toDouble()
		val hmdSpeed = sqrt(dx * dx + dy * dy + dz * dz) / dt

		var maxBodyOmega = 0.0
		for (bi in 0 until kTotal) {
			val w = angSpeedDegFlat(livePrevRawMats, bi * 9, liveCurRawMats, bi * 9, dt)
			if (w > maxBodyOmega) maxBodyOmega = w
		}

		if (!liveStandLocked) {
			if (tS >= 1.0 && wh < 6.0 && hmdSpeed < 0.12 && maxBodyOmega < 5.0) {
				standStillAccumS += dt
				if (standStillAccumS >= 0.8) {
					liveStandLocked = true
				}
			} else {
				standStillAccumS = 0.0
			}
		}

		if (!hasLiveRef && max(wh, maxBodyOmega) < 15.0) {
			System.arraycopy(liveCurRawMats, 0, liveRefRawMats, 0, kTotal * 9)
			standYRef = phY.toDouble()
			hasLiveRef = true
		}

		if (wh > 25.0 && maxBodyOmega < 15.0) {
			liveHeadTurnFrames++
		}

		if (hasLiveRef) {
			var minCos = 1.0
			for (bi in 0 until kTotal) {
				val c = cosTiltRelativeFlat(liveCurRawMats, bi * 9, liveRefRawMats, bi * 9)
				if (c < minCos) minCos = c
			}
			if (minCos < 0.94 || (standYRef - phY.toDouble()) >= 0.15) {
				liveSquatBendFrames++
			}
		}

		System.arraycopy(liveCurRawMats, 0, livePrevRawMats, 0, kTotal * 9)
		System.arraycopy(liveCurHmdMat, 0, livePrevHmdMat, 0, 9)
		livePrevHmdPos[0] = phX
		livePrevHmdPos[1] = phY
		livePrevHmdPos[2] = phZ
		prevLiveTSec = tS
	}

	@Synchronized
	fun stopAndSolve(
		skeleton: HumanSkeleton,
		trackerPositionEstimator: OnlineTrackerPositionEstimator,
	): IkHeadingManager.FirstTimeSetupView {
		if (captureState != SetupState.CAPTURING) {
			return snapshot(skeleton)
		}

		val nFrames = frameCount
		val tSec = bufTSec
		if (nFrames < 60 || lastElapsedSec < 2.3 || tSec == null) {
			val msg = "Not enough frames captured ($nFrames). Record at least 5 seconds of standing, head turns, and squats/bends."
			return failStop(skeleton, msg)
		}

		try {
			// Step 2 confirms VR floor is properly calibrated, so ignore stale pre-reset legTweaks.floorLevel
			val floorY = 0.0
			val uNom = buildUNomPriors(trackerPositionEstimator, useLearned = (snapUnassignedCount == 0))

			if (snapUnassignedCount > 0) {
				if (kTotal != 6 && kTotal != 7 && kTotal != 9) {
					val msg = "Blind Auto-ID requires 6, 7, or 9 connected physical body IMUs (found $kTotal)."
					return failStop(skeleton, msg)
				}

				val autoId = BlindTrackerAutoId.solveFromCapture(
					n = nFrames,
					k = kTotal,
					tSec = tSec,
					ph = bufHmdPos!!,
					hmdRot = bufHmdRot!!,
					qBlind = bufQRaw!!,
					aBlind = bufARaw!!,
					freshBlind = bufFresh!!,
					hasHandL = bufHasHandL,
					handPosL = bufHandPosL,
					hasHandR = bufHasHandR,
					handPosR = bufHandPosR,
					yFloorM = floorY,
					assignedRoles = null,
				)
				if (!autoId.ok) {
					val msg = autoId.promptMessage ?: "Unable to identify tracker roles from capture."
					return failStop(skeleton, msg)
				}

				val canonicalSlots = IntArray(kTotal) { bi -> autoId.predictedRoles[bi] }
				val swapCands = buildMixedSwapCandidates(autoId, canonicalSlots)

				val propCal = PhysicsProportionsCalibrator()
				val prop = solveWithSlotMapping(
					propCal = propCal,
					skeleton = skeleton,
					slotMapping = canonicalSlots,
					floorY = floorY,
					uNom = uNom,
					usingLearnedU = false,
					runAssignedSwaps = false,
				)

				val mappings = buildUnassignedMappings(autoId, assignedApplied = false)
				val lrConf = autoId.lrConfident
				val summary = buildSummaryView(
					skeleton = skeleton,
					prop = prop,
					canonicalSlots = canonicalSlots,
					unassignedMappings = mappings,
					swapCandidates = swapCands,
					snrLr = autoId.snrLr,
					lrConfident = lrConf,
					extraMsg = if (!lrConf) {
						"Low turn excitation (SNR_LR=${"%.1f".format(autoId.snrLr)}): torso confident; take 2 steps or turn slightly to confirm L/R limbs."
					} else {
						null
					},
				)
				lastSummary = summary

				if (!prop.ok) {
					lastError = prop.message
					captureState = SetupState.ERROR
					clearPendingSolve()
					releaseCaptureFrames()
					return snapshot(skeleton)
				}

				pendingPropCal = propCal
				pendingProp = prop
				pendingAutoId = autoId
				pendingSwapCandidates = swapCands
				pendingCanonicalSlots = canonicalSlots
				lastError = null
				captureState = SetupState.SOLVED
				return snapshot(skeleton)
			}

			// All IMUs already assigned
			var presentMask = 0
			for (bi in 0 until kTotal) {
				val s = initialSlots[bi]
				if (s in 0 until IkDefaults.NUM_IMUS) {
					presentMask = presentMask or (1 shl s)
				}
			}
			val requiredCoreMask = (1 shl IkDefaults.IMU_HIP) or
				(1 shl IkDefaults.IMU_CHEST) or
				(1 shl IkDefaults.IMU_L_THIGH) or
				(1 shl IkDefaults.IMU_R_THIGH) or
				(1 shl IkDefaults.IMU_L_SHIN) or
				(1 shl IkDefaults.IMU_R_SHIN)
			if ((presentMask and requiredCoreMask) != requiredCoreMask) {
				return failStop(
					skeleton,
					"First-Time Setup requires Hip, Chest, and all 4 leg trackers (6T/7T/9T) connected and assigned.",
				)
			}

			val canonicalSlots = initialSlots.copyOf()
			val usingLearnedU = (0..3).count { idx ->
				val e = 2 + idx
				trackerPositionEstimator.isEdgeGreen(e) || trackerPositionEstimator.warmStarted
			} == 4

			val propCal = PhysicsProportionsCalibrator()
			val prop = solveWithSlotMapping(
				propCal = propCal,
				skeleton = skeleton,
				slotMapping = canonicalSlots,
				floorY = floorY,
				uNom = uNom,
				usingLearnedU = usingLearnedU,
				runAssignedSwaps = true,
			)

			val swapCands = prop.swapCandidates
			val snrLr = prop.swapSnrLr
			val lrConf = prop.swapLrConfident

			val summary = buildSummaryView(
				skeleton = skeleton,
				prop = prop,
				canonicalSlots = canonicalSlots,
				unassignedMappings = emptyList(),
				swapCandidates = swapCands,
				snrLr = snrLr,
				lrConfident = lrConf,
				extraMsg = null,
			)
			lastSummary = summary

			if (!prop.ok) {
				lastError = prop.message
				captureState = SetupState.ERROR
				clearPendingSolve()
				releaseCaptureFrames()
				return snapshot(skeleton)
			}

			pendingPropCal = propCal
			pendingProp = prop
			pendingAutoId = null
			pendingSwapCandidates = swapCands
			pendingCanonicalSlots = canonicalSlots
			lastError = null
			captureState = SetupState.SOLVED
			return snapshot(skeleton)
		} finally {
			val canReSolve = (captureState == SetupState.SOLVED) &&
				(snapUnassignedCount > 0 || pendingSwapCandidates.isNotEmpty())
			if (!canReSolve) {
				if (captureState == SetupState.CAPTURING) {
					lastError = lastError ?: "First-time setup calibration failed unexpectedly."
					captureState = SetupState.ERROR
					clearPendingSolve()
				}
				releaseCaptureFrames()
			}
		}
	}

	@Synchronized
	fun apply(
		skeleton: HumanSkeleton,
		trackerPositionEstimator: OnlineTrackerPositionEstimator,
		applyMounting: Boolean,
		applySwaps: Boolean?,
		onMountingApplied: () -> Unit,
		onNoMountingApplied: () -> Unit,
	) {
		if (captureState != SetupState.SOLVED) return
		val curCal = pendingPropCal
		val curProp = pendingProp
		val curSummary = lastSummary
		if (curCal == null || curProp == null || curSummary == null || !curProp.ok) {
			cancel()
			return
		}

		try {
			val doSwaps = applySwaps ?: curSummary.defaultApplySwaps
			val autoId = pendingAutoId
			val targetSlots = pendingCanonicalSlots.copyOf()
			val modifiedTrackers = ArrayList<Tracker>(kTotal)

			if (autoId != null) {
				// Mixed or blind unassigned mode
				val finalAssign = IntArray(kTotal) { -1 }
				val occupiedByKeptPre = BooleanArray(IkDefaults.NUM_IMUS)

				if (doSwaps) {
					// Apply confident pre-assigned corrections and assign unassigned trackers
					for (bi in 0 until kTotal) {
						val initR = initialSlots[bi]
						val predR = autoId.predictedRoles[bi]
						val tier = autoId.boneTiers[bi]
						if (initR >= 0) {
							val usePred = isConfidentRoleDisagreement(initR, predR, autoId)
							finalAssign[bi] = if (usePred) predR else initR
							occupiedByKeptPre[finalAssign[bi]] = true
						} else {
							val canAssign = isTorsoTier(tier) || autoId.lrConfident || doSwaps
							if (canAssign) {
								finalAssign[bi] = predR
							}
						}
					}
					// Guard against collisions if one pre-assigned tracker kept initR on non-confident L/R
					val usedMask = BooleanArray(IkDefaults.NUM_IMUS)
					for (bi in 0 until kTotal) {
						val s = finalAssign[bi]
						if (initSlotKept(bi, s)) {
							usedMask[s] = true
						}
					}
					for (bi in 0 until kTotal) {
						if (initialSlots[bi] >= 0 && !initSlotKept(bi, finalAssign[bi])) {
							val s = finalAssign[bi]
							if (s >= 0 && usedMask[s]) {
								finalAssign[bi] = initialSlots[bi]
							}
							if (finalAssign[bi] >= 0) usedMask[finalAssign[bi]] = true
						}
					}
					for (bi in 0 until kTotal) {
						if (initialSlots[bi] < 0) {
							val s = finalAssign[bi]
							if (s >= 0 && usedMask[s]) {
								finalAssign[bi] = findFreeRoleForTier(autoId.boneTiers[bi], usedMask)
							}
							if (finalAssign[bi] >= 0) usedMask[finalAssign[bi]] = true
						}
					}
				} else {
					// Keep all pre-assigned trackers at their initial slots; assign confident unassigned trackers
					val usedMask = BooleanArray(IkDefaults.NUM_IMUS)
					for (bi in 0 until kTotal) {
						if (initialSlots[bi] >= 0) {
							finalAssign[bi] = initialSlots[bi]
							usedMask[initialSlots[bi]] = true
						}
					}
					for (bi in 0 until kTotal) {
						if (initialSlots[bi] < 0) {
							val tier = autoId.boneTiers[bi]
							val canAssign = isTorsoTier(tier) || autoId.lrConfident
							if (canAssign) {
								var s = autoId.predictedRoles[bi]
								if (usedMask[s]) {
									s = findFreeRoleForTier(tier, usedMask)
								}
								finalAssign[bi] = s
								if (s >= 0) usedMask[s] = true
							}
						}
					}
				}

				for (bi in 0 until kTotal) {
					val target = finalAssign[bi]
					val tr = capturedTrackers[bi]
					if (target >= 0 && target != initialSlots[bi]) {
						tr.trackerPosition = trackerPositionForSlot(target)
						modifiedTrackers.add(tr)
					}
					targetSlots[bi] = if (target >= 0) target else pendingCanonicalSlots[bi]
				}
			} else {
				// All IMUs already assigned
				for (bi in 0 until kTotal) {
					targetSlots[bi] = initialSlots[bi]
				}
				if (doSwaps && pendingSwapCandidates.isNotEmpty()) {
					val swappedSlot = BooleanArray(IkDefaults.NUM_IMUS)
					var legHalfSwapped = false
					for (i in 0 until pendingSwapCandidates.size) {
						val cand = pendingSwapCandidates[i]
						val ra = cand.roleA
						val rb = cand.roleB
						if (ra !in 0 until IkDefaults.NUM_IMUS || rb !in 0 until IkDefaults.NUM_IMUS) continue
						if (swappedSlot[ra] || swappedSlot[rb]) continue
						val isSingleLegPair = (ra == IkDefaults.IMU_L_THIGH && rb == IkDefaults.IMU_R_THIGH) ||
							(ra == IkDefaults.IMU_L_SHIN && rb == IkDefaults.IMU_R_SHIN)
						if (isSingleLegPair && legHalfSwapped && !cand.reason.startsWith("Paired full-leg")) {
							continue
						}
						val biA = targetSlots.indexOfFirst { it == ra }
						val biB = targetSlots.indexOfFirst { it == rb }
						if (biA < 0 || biB < 0 || biA == biB) continue
						val trA = capturedTrackers[biA]
						val trB = capturedTrackers[biB]
						val posA = trA.trackerPosition
						val posB = trB.trackerPosition
						trA.trackerPosition = posB
						trB.trackerPosition = posA
						targetSlots[biA] = rb
						targetSlots[biB] = ra
						swappedSlot[ra] = true
						swappedSlot[rb] = true
						if (isSingleLegPair) legHalfSwapped = true
						modifiedTrackers.add(trA)
						modifiedTrackers.add(trB)
					}
				}
			}

			// Sync skeleton synchronously and persist tracker assignments if VRServer is active
			if (modifiedTrackers.isNotEmpty()) {
				val srv = skeleton.humanPoseManager.server
				val fb = skeleton.highRateRecorder.fallbackTrackersOverride
				val syncList = srv?.allTrackers
					?: fb
					?: collectAllTrackersForSync(skeleton, snapshotPoolTrackers)
				skeleton.setTrackersFromList(syncList)
				if (srv != null) {
					for (i in 0 until modifiedTrackers.size) {
						val tr = modifiedTrackers[i]
						srv.humanPoseManager.trackerUpdated(tr)
						srv.configManager.vrConfig.writeTrackerConfig(tr)
					}
					srv.refreshTrackersDriftCompensationEnabled()
					srv.configManager.saveConfig()
					srv.updateSkeletonModel()
				}
			}

			// Re-solve proportions + mounting + zpSVF4 warm-start whenever slots changed from stop's canonical order
			val needReSolve = (modifiedTrackers.isNotEmpty() && !targetSlots.contentEquals(pendingCanonicalSlots))
			val effectiveCal: PhysicsProportionsCalibrator
			val effectiveProp: PhysicsProportionsCalibrator.CalibrationProposal
			if (needReSolve) {
				if (bufTSec == null || frameCount <= 0) {
					lastError = "Capture buffers unavailable for re-solve."
					captureState = SetupState.ERROR
					return
				}
				// Step 2 confirms VR floor is properly calibrated, so ignore stale pre-reset legTweaks.floorLevel
				val floorY = 0.0
				val uNom = buildUNomPriors(trackerPositionEstimator, useLearned = false)
				val reCal = PhysicsProportionsCalibrator()
				val reProp = solveWithSlotMapping(
					propCal = reCal,
					skeleton = skeleton,
					slotMapping = targetSlots,
					floorY = floorY,
					uNom = uNom,
					usingLearnedU = false,
					runAssignedSwaps = false,
				)
				if (!reProp.ok) {
					lastError = reProp.message
					lastSummary = buildSummaryView(
						skeleton = skeleton,
						prop = reProp,
						canonicalSlots = targetSlots,
						unassignedMappings = buildMappingsAfterApply(autoId),
						swapCandidates = if (doSwaps) emptyList() else pendingSwapCandidates,
						snrLr = curSummary.snrLr,
						lrConfident = curSummary.lrConfident,
						extraMsg = null,
					)
					captureState = SetupState.ERROR
					return
				}
				effectiveCal = reCal
				effectiveProp = reProp
			} else {
				effectiveCal = curCal
				effectiveProp = curProp
			}

			val warmStart = effectiveProp.solvedStrapWarmStart
			val applied = effectiveCal.applyLastProposal(skeleton, applyMounting = applyMounting)
			if (applied) {
				trackerPositionEstimator.setNominalPriorsFromSkeleton(skeleton)
				if (applyMounting && effectiveProp.mountingAvailable) {
					if (warmStart != null && warmStart.isNotEmpty()) {
						trackerPositionEstimator.loadWarmStartDoubleArrays(warmStart)
					}
					onMountingApplied()
				} else {
					onNoMountingApplied()
				}
			}

			lastSummary = buildSummaryView(
				skeleton = skeleton,
				prop = effectiveProp,
				canonicalSlots = targetSlots,
				unassignedMappings = buildMappingsAfterApply(autoId),
				swapCandidates = if (doSwaps) emptyList() else pendingSwapCandidates,
				snrLr = curSummary.snrLr,
				lrConfident = curSummary.lrConfident,
				extraMsg = curSummary.message.takeIf { !curSummary.lrConfident && autoId != null && !doSwaps },
			)
			lastError = null
			captureState = SetupState.IDLE
		} catch (t: Throwable) {
			lastError = t.message ?: "First-time setup apply failed (${t.javaClass.simpleName})."
			captureState = SetupState.ERROR
			throw t
		} finally {
			clearPendingSolve()
			releaseCaptureFrames()
		}
	}

	@Synchronized
	fun snapshot(skeleton: HumanSkeleton): IkHeadingManager.FirstTimeSetupView {
		val st = captureState
		val totalImus: Int
		val assignedImus: Int
		val unassignedImus: Int
		if (st == SetupState.CAPTURING || st == SetupState.SOLVED) {
			totalImus = kTotal
			assignedImus = snapAssignedCount
			unassignedImus = snapUnassignedCount
		} else {
			scanPhysicalImus(skeleton, null, null, null, liveCountsOut3)
			totalImus = liveCountsOut3[0]
			assignedImus = liveCountsOut3[1]
			unassignedImus = liveCountsOut3[2]
		}
		val ready = (st == SetupState.CAPTURING) &&
			frameCount >= READY_MIN_FRAMES &&
			lastElapsedSec >= READY_MIN_SEC
		return IkHeadingManager.FirstTimeSetupView(
			state = st.name,
			connectedImuCount = totalImus,
			assignedImuCount = assignedImus,
			unassignedImuCount = unassignedImus,
			elapsedSec = lastElapsedSec,
			frameCount = frameCount,
			headTurnFrames = liveHeadTurnFrames,
			squatBendFrames = liveSquatBendFrames,
			standLocked = liveStandLocked,
			readyToSolve = ready,
			errorMessage = lastError,
			summary = lastSummary,
		)
	}

	private fun initSlotKept(bi: Int, assignedSlot: Int): Boolean = initialSlots[bi] >= 0 && assignedSlot == initialSlots[bi]

	private fun findFreeRoleForTier(tier: BoneTier, usedMask: BooleanArray): Int = when (tier) {
		BoneTier.HIP -> if (!usedMask[IkDefaults.IMU_HIP]) IkDefaults.IMU_HIP else -1

		BoneTier.WAIST -> if (!usedMask[IkDefaults.IMU_WAIST]) IkDefaults.IMU_WAIST else -1

		BoneTier.CHEST -> if (!usedMask[IkDefaults.IMU_CHEST]) IkDefaults.IMU_CHEST else -1

		BoneTier.THIGH -> when {
			!usedMask[IkDefaults.IMU_L_THIGH] -> IkDefaults.IMU_L_THIGH
			!usedMask[IkDefaults.IMU_R_THIGH] -> IkDefaults.IMU_R_THIGH
			else -> -1
		}

		BoneTier.SHIN -> when {
			!usedMask[IkDefaults.IMU_L_SHIN] -> IkDefaults.IMU_L_SHIN
			!usedMask[IkDefaults.IMU_R_SHIN] -> IkDefaults.IMU_R_SHIN
			else -> -1
		}

		BoneTier.UPPER_ARM -> when {
			!usedMask[IkDefaults.IMU_L_UA] -> IkDefaults.IMU_L_UA
			!usedMask[IkDefaults.IMU_R_UA] -> IkDefaults.IMU_R_UA
			else -> -1
		}
	}

	private fun isConfidentRoleDisagreement(
		initSlot: Int,
		predSlot: Int,
		autoId: AutoIdResult,
	): Boolean {
		if (initSlot == predSlot) return false
		val initTier = BlindTrackerAutoId.roleToBoneTier(initSlot)
		val predTier = BlindTrackerAutoId.roleToBoneTier(predSlot)
		if (initTier != predTier || isTorsoSlot(initSlot) || isTorsoSlot(predSlot)) {
			return true
		}
		if (initTier == BoneTier.THIGH || initTier == BoneTier.SHIN) {
			return autoId.lrConfident
		}
		if (initTier == BoneTier.UPPER_ARM) {
			return autoId.lrConfident || autoId.armLrConfident
		}
		return false
	}

	private fun buildMixedSwapCandidates(
		autoId: AutoIdResult,
		canonicalSlots: IntArray,
	): List<SwapCandidate> {
		if (snapAssignedCount == 0) return emptyList()
		val out = ArrayList<SwapCandidate>(4)
		val seenPairs = ArrayList<Long>(4)
		for (bi in 0 until kTotal) {
			val initR = initialSlots[bi]
			if (initR < 0) continue
			val predR = autoId.predictedRoles[bi]
			if (initR == predR) continue
			if (!isConfidentRoleDisagreement(initR, predR, autoId)) {
				// Keep pre-assigned L/R when L/R turning confidence is below threshold
				if (canonicalSlots[bi] != initR) {
					val partnerBi = canonicalSlots.indexOfFirst { it == initR }
					if (partnerBi >= 0 && partnerBi != bi) {
						canonicalSlots[partnerBi] = canonicalSlots[bi]
						canonicalSlots[bi] = initR
					}
				}
				continue
			}
			val ra = minOf(initR, predR)
			val rb = maxOf(initR, predR)
			val key = (ra.toLong() shl 8) or rb.toLong()
			if (seenPairs.contains(key)) continue
			seenPairs.add(key)
			val label = "${BlindTrackerAutoId.roleLabel(ra)}<->${BlindTrackerAutoId.roleLabel(rb)}"
			val reason = "Auto-ID disagreement (snrLr=${"%.1f".format(autoId.snrLr)})"
			out.add(SwapCandidate(ra, rb, label, 1.0, reason))
		}
		return out
	}

	private fun buildUnassignedMappings(
		autoId: AutoIdResult,
		assignedApplied: Boolean,
	): List<IkHeadingManager.UnassignedMappingView> {
		val list = ArrayList<IkHeadingManager.UnassignedMappingView>(kTotal)
		for (bi in 0 until kTotal) {
			if (initialSlots[bi] >= 0) continue
			val tr = capturedTrackers[bi]
			val role = autoId.predictedRoles[bi]
			val tier = autoId.boneTiers[bi]
			val conf = isTorsoTier(tier) || autoId.lrConfident
			list.add(
				IkHeadingManager.UnassignedMappingView(
					trackerId = tr.id,
					trackerName = tr.name,
					predictedRole = BlindTrackerAutoId.roleLabel(role),
					predictedRoleIndex = role,
					bodyPart = trackerPositionForSlot(role).name,
					boneTier = tier.name,
					confident = conf,
					assigned = assignedApplied && tr.trackerPosition != null,
				),
			)
		}
		return list
	}

	private fun buildMappingsAfterApply(autoId: AutoIdResult?): List<IkHeadingManager.UnassignedMappingView> {
		if (autoId == null) return emptyList()
		return buildUnassignedMappings(autoId, assignedApplied = true)
	}

	private fun buildUNomPriors(
		est: OnlineTrackerPositionEstimator,
		useLearned: Boolean,
	): Array<DoubleArray> = Array(OnlineTrackerPositionEstimator.NUM_EDGES) { e ->
		DoubleArray(6).also { dst ->
			if (useLearned && (e in 2..5) && (est.isEdgeGreen(e) || est.warmStarted)) {
				est.copyEdgeU(e, dst)
			} else {
				est.copyEdgePrior(e, dst)
			}
		}
	}

	private fun solveWithSlotMapping(
		propCal: PhysicsProportionsCalibrator,
		skeleton: HumanSkeleton,
		slotMapping: IntArray,
		floorY: Double,
		uNom: Array<DoubleArray>,
		usingLearnedU: Boolean,
		runAssignedSwaps: Boolean,
	): PhysicsProportionsCalibrator.CalibrationProposal {
		val nFrames = frameCount
		val tSec = bufTSec!!
		val hmdP = bufHmdPos!!
		val hmdR = bufHmdRot!!
		val bConn = bufConn!!
		val bFresh = bufFresh!!
		val bQ = bufQRaw!!
		val bA = bufARaw!!
		val bHasL = bufHasHandL!!
		val bHasRotL = bufHasHandRotL!!
		val bPosL = bufHandPosL!!
		val bRotL = bufHandRotL!!
		val bNeedL = bufHandNeedResetL!!
		val bHasR = bufHasHandR!!
		val bHasRotR = bufHasHandRotR!!
		val bPosR = bufHandPosR!!
		val bRotR = bufHandRotR!!
		val bNeedR = bufHandNeedResetR!!

		val connMaskArr = IntArray(nFrames)
		val freshMaskArr = IntArray(nFrames)
		val qCanon = FloatArray(nFrames * 36)
		val aCanon = FloatArray(nFrames * 27)
		for (i in 0 until nFrames) {
			for (s in 0 until IkDefaults.NUM_IMUS) {
				qCanon[i * 36 + s * 4 + 3] = 1f
			}
			var cm = 0
			var fm = 0
			for (bi in 0 until kTotal) {
				val slot = slotMapping[bi]
				if (slot !in 0 until IkDefaults.NUM_IMUS) continue
				val srcIdx = i * kTotal + bi
				if (bConn[srcIdx]) {
					cm = cm or (1 shl slot)
					if (bFresh[srcIdx]) fm = fm or (1 shl slot)
					val qo = srcIdx * 4
					val dstQ = i * 36 + slot * 4
					qCanon[dstQ + 0] = bQ[qo + 0]
					qCanon[dstQ + 1] = bQ[qo + 1]
					qCanon[dstQ + 2] = bQ[qo + 2]
					qCanon[dstQ + 3] = bQ[qo + 3]
					val ao = srcIdx * 3
					val dstA = i * 27 + slot * 3
					aCanon[dstA + 0] = bA[ao + 0]
					aCanon[dstA + 1] = bA[ao + 1]
					aCanon[dstA + 2] = bA[ao + 2]
				}
			}
			connMaskArr[i] = cm
			freshMaskArr[i] = fm
		}

		return propCal.solveFromCanonicalArrays(
			nFrames = nFrames,
			tSec = tSec,
			hmdPosArr = hmdP,
			hmdRotArr = hmdR,
			connMaskArr = connMaskArr,
			freshMaskArr = freshMaskArr,
			hasRawImu = true,
			qRawArr = qCanon,
			aRawArr = aCanon,
			rDirArr = null,
			hasHandLArr = bHasL,
			hasHandRotLArr = bHasRotL,
			handPosLArr = bPosL,
			handRotLArr = bRotL,
			handNeedRstLArr = bNeedL,
			hasHandRArr = bHasR,
			hasHandRotRArr = bHasRotR,
			handPosRArr = bPosR,
			handRotRArr = bRotR,
			handNeedRstRArr = bNeedR,
			armsCopy = Array(IkDefaults.NUM_IMUS) { pendingArmsMode },
			hpm = skeleton.humanPoseManager,
			yFloorM = floorY,
			uNomPriors = uNom,
			usingLearnedU = usingLearnedU,
			liveHeadTurnCount = liveHeadTurnFrames,
			liveSquatBendCount = liveSquatBendFrames,
			runAssignedSwaps = runAssignedSwaps,
		)
	}

	private fun buildSummaryView(
		skeleton: HumanSkeleton,
		prop: PhysicsProportionsCalibrator.CalibrationProposal,
		canonicalSlots: IntArray,
		unassignedMappings: List<IkHeadingManager.UnassignedMappingView>,
		swapCandidates: List<SwapCandidate>,
		snrLr: Double,
		lrConfident: Boolean,
		extraMsg: String?,
	): IkHeadingManager.SetupSummaryView {
		var hasWaist = false
		var hasLeftArm = false
		var hasRightArm = false
		for (s in canonicalSlots) {
			when (s) {
				IkDefaults.IMU_WAIST -> hasWaist = true
				IkDefaults.IMU_L_UA -> hasLeftArm = true
				IkDefaults.IMU_R_UA -> hasRightArm = true
			}
		}
		val totalEdges = (if (hasWaist) 2 else 1) + 4 + (if (hasLeftArm) 1 else 0) + (if (hasRightArm) 1 else 0)
		var readyEdges = 0
		val warmMap = prop.solvedStrapWarmStart
		if (prop.ok && warmMap != null && warmMap.isNotEmpty()) {
			val tmpEst = OnlineTrackerPositionEstimator()
			val pm = prop.proposedMeters
			val hpm = skeleton.humanPoseManager
			tmpEst.setActiveTopology(hasWaist, hasLeftArm, hasRightArm)
			tmpEst.setNominalPriors(
				upperChestLen = (pm[SkeletonConfigOffsets.UPPER_CHEST] ?: hpm.getOffset(SkeletonConfigOffsets.UPPER_CHEST)).toDouble(),
				chestLen = (pm[SkeletonConfigOffsets.CHEST] ?: hpm.getOffset(SkeletonConfigOffsets.CHEST)).toDouble(),
				waistLen = (pm[SkeletonConfigOffsets.WAIST] ?: hpm.getOffset(SkeletonConfigOffsets.WAIST)).toDouble(),
				hipLen = (pm[SkeletonConfigOffsets.HIP] ?: hpm.getOffset(SkeletonConfigOffsets.HIP)).toDouble(),
				upperLegLen = (pm[SkeletonConfigOffsets.UPPER_LEG] ?: hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG)).toDouble(),
				lowerLegLen = (pm[SkeletonConfigOffsets.LOWER_LEG] ?: hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG)).toDouble(),
				upperArmLen = (pm[SkeletonConfigOffsets.UPPER_ARM] ?: hpm.getOffset(SkeletonConfigOffsets.UPPER_ARM)).toDouble(),
				hipsWidth = (pm[SkeletonConfigOffsets.HIPS_WIDTH] ?: hpm.getOffset(SkeletonConfigOffsets.HIPS_WIDTH)).toDouble(),
				shouldersWidth = (pm[SkeletonConfigOffsets.SHOULDERS_WIDTH] ?: hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_WIDTH)).toDouble(),
				useAnatomicalColdPriors = true,
			)
			readyEdges = tmpEst.loadWarmStartDoubleArrays(warmMap)
		}
		val msg = if (extraMsg.isNullOrBlank()) prop.message else "${prop.message}; $extraMsg"
		return IkHeadingManager.SetupSummaryView(
			ok = prop.ok,
			message = msg,
			eyeHeightCm = prop.eyeHeightCm,
			estimatedFullHeightCm = prop.estimatedFullHeightCm,
			footSlideOldCm = prop.footSlideOldCm,
			footSlideNewCm = prop.footSlideNewCm,
			mountingAppliedCount = prop.mountingAppliedCount,
			mountingTotalCount = prop.mountingTotalCount,
			mountingSummary = prop.mountingSummary,
			strapWarmStartReadyCount = readyEdges,
			strapWarmStartTotalCount = totalEdges,
			armsSolved = prop.armsSolved,
			armSummary = prop.armSummary,
			floorMismatchDetected = prop.floorMismatchDetected,
			estimatedFloorOffsetCm = prop.estimatedFloorOffsetCm,
			unassignedDetectedCount = unassignedMappings.size,
			unassignedMappings = unassignedMappings,
			swapDetected = swapCandidates.isNotEmpty(),
			snrLr = snrLr,
			lrConfident = lrConfident,
			defaultApplySwaps = (snrLr >= SNR_LR_CONFIDENT),
			swapCandidates = swapCandidates,
			diffs = prop.diffs,
		)
	}

	private fun failStop(skeleton: HumanSkeleton, msg: String): IkHeadingManager.FirstTimeSetupView {
		lastError = msg
		lastSummary = IkHeadingManager.SetupSummaryView(
			ok = false,
			message = msg,
			eyeHeightCm = 0.0,
			estimatedFullHeightCm = 0.0,
			footSlideOldCm = 0.0,
			footSlideNewCm = 0.0,
			mountingAppliedCount = 0,
			mountingTotalCount = 0,
			mountingSummary = "",
			strapWarmStartReadyCount = 0,
			strapWarmStartTotalCount = 0,
			armsSolved = false,
			armSummary = "",
			floorMismatchDetected = false,
			estimatedFloorOffsetCm = 0.0,
			unassignedDetectedCount = snapUnassignedCount,
			unassignedMappings = emptyList(),
			swapDetected = false,
			snrLr = 0.0,
			lrConfident = false,
			defaultApplySwaps = false,
			swapCandidates = emptyList(),
			diffs = emptyList(),
		)
		captureState = SetupState.ERROR
		clearPendingSolve()
		releaseCaptureFrames()
		return snapshot(skeleton)
	}
}

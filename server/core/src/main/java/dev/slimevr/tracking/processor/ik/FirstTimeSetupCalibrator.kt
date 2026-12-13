package dev.slimevr.tracking.processor.ik

import dev.slimevr.config.ArmsResetModes
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import io.github.axisangles.ktmath.Quaternion
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Unified First-Time Setup calibrator combining:
 *  - Blind physical IMU discovery (assigned + unassigned body IMUs across 6T/7T/9T)
 *  - Zero-alloc full-rate (`200 Hz`) SoA capture of raw IMUs, HMD, and hand controllers
 *  - [UnifiedCalibrationSolver] single-pass blind auto-assignment & swap verification (`SNR_LR >= 15.0`)
 *  - [PhysicsProportionsCalibrator] proportions + SmartStand mounting + `zpSVF4` strap warm-start
 *  - Direct canonical apply or un-permuted mounting + filtered warm-start on `"apply"`, with synchronous skeleton/VRServer update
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
		const val MAX_FRAMES = IkCaptureBuffer.DEFAULT_MAX_FRAMES
		const val MIN_SAMPLE_INTERVAL_NS = PhysicsProportionsCalibrator.MIN_SAMPLE_INTERVAL_NS
		const val HEARTBEAT_INTERVAL_NS = PhysicsProportionsCalibrator.HEARTBEAT_INTERVAL_NS
		const val READY_MIN_FRAMES = 150
		const val READY_MIN_SEC = 5.0
		const val SNR_LR_CONFIDENT = 15.0

		private const val STALE_IMU_NS = 100_000_000L
		private const val MAX_LIVE_SCAN = 64
		private const val MAX_RETAINED_SOLVE_FRAMES = 16_000

		fun isPhysicalBodyImu(tr: Tracker): Boolean = IkDefaults.isPhysicalImuWithAccel(tr) && tr.status.sendData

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

	@Volatile
	var lastAppliedStrapGamma: DoubleArray? = null
		private set

	@Volatile
	var lastAppliedPolarityO24Idx: IntArray? = null
		private set

	@Volatile
	var lastAppliedPolarityQuarantinedMask: Int = 0
		private set

	@Volatile
	var lastAppliedPolarityEvaluatedMask: Int = 0
		private set

	@Volatile
	var lastAppliedPolarityRawSlotForCanonical: IntArray? = null
		private set

	@Volatile
	var lastAppliedPolarityRolesSwapped: Boolean = false
		private set

	@Volatile
	var lastAppliedPolarityBindingSnapshot: PolarityBindingSnapshot? = null
		private set

	val isCapturing: Boolean
		get() = captureState == SetupState.CAPTURING

	val isIdle: Boolean
		get() = captureState == SetupState.IDLE

	// Zero-alloc live IMU counting scratch ([0]=core+unassigned, [1]=assigned core, [2]=unassigned, [3]=assigned extra)
	private val liveCountsOut4 = IntArray(4)
	private val scanSeenTrackers = arrayOfNulls<Tracker>(MAX_LIVE_SCAN)

	// Snapshotted trackers for the active capture/solve session
	private var kTotal: Int = 0
	private var capturedTrackers: Array<Tracker> = emptyArray()
	private var initialSlots: IntArray = IntArray(0)
	private var snapAssignedCount: Int = 0
	private var snapUnassignedCount: Int = 0
	private var snapAssignedExtraCount: Int = 0
	private var snapshotPoolTrackers: List<Tracker> = emptyList()

	// SoA capture buffers (allocated dynamically from INITIAL_CAP up to MAX_FRAMES, nulled on apply/cancel/error/shutdown)
	internal var capBuf: IkCaptureBuffer? = null
		private set
	internal val captureHelper = IkSkeletonCaptureHelper(IkDefaults.NUM_IMUS)

	// Preallocated capture tick scratch (zero allocation per tick)
	private var liveCurRawMats: DoubleArray = DoubleArray(0)
	private var livePrevRawMats: DoubleArray = DoubleArray(0)
	private var liveRefRawMats: DoubleArray = DoubleArray(0)
	private val liveCurHmdMat = DoubleArray(9)
	private val livePrevHmdMat = DoubleArray(9)
	private val livePrevHmdPos = FloatArray(3)
	internal var hasLivePrev: Boolean = false
		private set
	private var hasLiveRef: Boolean = false
	private var prevLiveTSec: Double = 0.0
	private var standYRef: Double = 0.0
	private var standStillAccumS: Double = 0.0

	private var startNs: Long = 0L
	private var lastElapsedSec: Double = 0.0
	private var liveHeadTurnFrames: Int = 0
	private var liveSquatBendFrames: Int = 0
	private var liveStandLocked: Boolean = false

	// Solve state retained between stop and apply
	private var pendingPropCal: PhysicsProportionsCalibrator? = null
	private var pendingProp: PhysicsProportionsCalibrator.CalibrationProposal? = null
	private var pendingBlindMode: Boolean = false
	private var pendingLrConfident: Boolean = false
	private var pendingSwapCandidates: List<SwapCandidate> = emptyList()
	private var pendingInitialCanonicalSlots: IntArray = IntArray(0)
	private var pendingPredictedSlots: IntArray = IntArray(0)
	private var pendingRawSlotForCanonical: IntArray = IntArray(0)
	private var pendingArmsMode: ArmsResetModes = ArmsResetModes.BACK
	private var polaritySnapshot: PolarityBindingSnapshot? = null

	@Volatile
	private var lastSummary: IkHeadingManager.SetupSummaryView? = null

	@Volatile
	private var lastError: String? = null

	private fun scanPhysicalImus(
		skeleton: HumanSkeleton,
		outTrackers: MutableList<Tracker>?,
		outSlots: MutableList<Int>?,
		outPool: MutableList<Tracker>?,
		outCounts4: IntArray,
	) {
		val srv = skeleton.humanPoseManager.server
		val fb = skeleton.highRateRecorder.fallbackTrackersOverride
		val listPool = srv?.allTrackers ?: fb

		var poolCount = 0
		var hasChestPos = (skeleton.chestTracker != null && skeleton.chestTracker!!.status.sendData)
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
		var assignedExtra = 0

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
				if (slot < 0) {
					assignedExtra++
					continue
				}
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
		outCounts4[0] = total
		outCounts4[1] = assigned
		outCounts4[2] = unassigned
		outCounts4[3] = assignedExtra
	}

	private fun releaseCaptureFrames() {
		capBuf?.release()
		capBuf = null
		captureHelper.resetTiming()
		liveCurRawMats = DoubleArray(0)
		livePrevRawMats = DoubleArray(0)
		liveRefRawMats = DoubleArray(0)
	}

	private fun clearPendingSolve() {
		pendingPropCal = null
		pendingProp = null
		pendingBlindMode = false
		pendingLrConfident = false
		pendingSwapCandidates = emptyList()
		pendingInitialCanonicalSlots = IntArray(0)
		pendingPredictedSlots = IntArray(0)
		pendingRawSlotForCanonical = IntArray(0)
		polaritySnapshot = null
		snapshotPoolTrackers = emptyList()
	}

	@Synchronized
	fun start(skeleton: HumanSkeleton) {
		releaseCaptureFrames()
		clearPendingSolve()
		lastAppliedStrapGamma = null
		lastSummary = null
		lastError = null

		val trackersList = ArrayList<Tracker>(12)
		val slotsList = ArrayList<Int>(12)
		val poolList = ArrayList<Tracker>(24)
		scanPhysicalImus(skeleton, trackersList, slotsList, poolList, liveCountsOut4)

		kTotal = trackersList.size
		capturedTrackers = trackersList.toTypedArray()
		initialSlots = IntArray(kTotal) { slotsList[it] }
		polaritySnapshot = snapshotPriorPolarity(capturedTrackers)
		lastAppliedPolarityBindingSnapshot = null
		snapAssignedCount = liveCountsOut4[1]
		snapUnassignedCount = liveCountsOut4[2]
		snapAssignedExtraCount = liveCountsOut4[3]
		snapshotPoolTrackers = poolList

		pendingArmsMode = skeleton.leftUpperArmTracker?.resetsHandler?.armsResetMode
			?: skeleton.rightUpperArmTracker?.resetsHandler?.armsResetMode
			?: ArmsResetModes.BACK

		val kAlloc = max(1, kTotal)
		captureHelper.ensureSlotCapacity(kTotal)
		captureHelper.resetTiming()
		liveCurRawMats = DoubleArray(kAlloc * 9)
		livePrevRawMats = DoubleArray(kAlloc * 9)
		liveRefRawMats = DoubleArray(kAlloc * 9)
		capBuf = IkCaptureBuffer(kSlots = kTotal, useBitmasks = false, trackFreshMask = true, includeHandRotAndReset = true, initialCap = INITIAL_CAP, maxFrames = MAX_FRAMES).also { it.ensureAllocated() }

		startNs = 0L
		lastElapsedSec = 0.0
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
		snapAssignedExtraCount = 0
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

	@Synchronized
	fun onTrackingPausedOrHmdOutage() {
		if (captureState == SetupState.CAPTURING) {
			captureHelper.clearTickTiming()
			hasLivePrev = false
		}
	}

	@JvmOverloads
	@Synchronized
	fun captureTickFromSkeleton(skeleton: HumanSkeleton, nowNs: Long = System.nanoTime()) {
		if (captureState != SetupState.CAPTURING) return
		val buf = capBuf ?: return
		if (skeleton.getPauseTracking()) {
			onTrackingPausedOrHmdOutage()
			return
		}

		val head = skeleton.headTracker
		val headTickNs = head?.lastDataTickNs ?: 0L
		if (head == null ||
			!head.status.sendData ||
			!head.hasPosition ||
			!head.hasRotation ||
			(headTickNs > 0L && (nowNs - headTickNs) > STALE_IMU_NS)
		) {
			onTrackingPausedOrHmdOutage()
			return
		}
		val ph = head.position
		val qh = head.getRotation()
		if (!IkMath.isFiniteXYZ(ph.x, ph.y, ph.z) || !IkMath.isFiniteNonZeroQuat(qh, 1e-24)) {
			onTrackingPausedOrHmdOutage()
			return
		}
		if (!captureHelper.isTickReady200Hz(nowNs, capturedTrackers, kTotal, head)) return

		captureHelper.resolveHands(skeleton, nowNs)
		val lHand = captureHelper.resolvedHandL
		val rHand = captureHelper.resolvedHandR

		captureHelper.recordTickTimestamps(capturedTrackers, kTotal, head, lHand, rHand, nowNs)

		if (startNs == 0L) startNs = nowNs
		val tS = (nowNs - startNs) * 1e-9
		lastElapsedSec = tS

		val hPos3 = captureHelper.scratchHmdPos3
		hPos3[0] = ph.x
		hPos3[1] = ph.y
		hPos3[2] = ph.z
		val hRot4 = captureHelper.scratchHmdRot4
		hRot4[0] = qh.x
		hRot4[1] = qh.y
		hRot4[2] = qh.z
		hRot4[3] = qh.w
		IkMath.quatToMat3(qh, liveCurHmdMat, 0)

		val sConn = captureHelper.scratchConn
		val sFresh = captureHelper.scratchFresh
		val sQ = captureHelper.scratchQRaw
		val sA = captureHelper.scratchARaw
		for (bi in 0 until kTotal) {
			val tr = capturedTrackers[bi]
			val qo = bi * 4
			val ao = bi * 3
			val isOptical = IkDefaults.isExternal6DofOptical(tr)
			val liveRot = tr.status.sendData && tr.hasRotation
			val qr = if (liveRot) tr.getRawRotation() else Quaternion.IDENTITY
			val hasImuAcc = liveRot &&
				!isOptical &&
				IkDefaults.isPhysicalImuWithAccel(tr)
			val acc = if (hasImuAcc) tr.getRawAcceleration() else null
			val isOk = liveRot &&
				IkMath.isFiniteNonZeroQuat(qr) &&
				(acc == null || IkMath.isFiniteXYZ(acc.x, acc.y, acc.z))
			sConn[bi] = isOk
			if (isOk) {
				val tickNs = tr.lastDataTickNs
				val maxAgeNs = if (isOptical) {
					STALE_IMU_NS
				} else {
					max(STALE_IMU_NS, (IkDefaults.hardPacketAgeMs(tr) * 1_000_000.0).toLong())
				}
				sFresh[bi] = tickNs == 0L || (nowNs - tickNs) <= maxAgeNs
				sQ[qo + 0] = qr.x
				sQ[qo + 1] = qr.y
				sQ[qo + 2] = qr.z
				sQ[qo + 3] = qr.w
				if (acc != null) {
					sA[ao + 0] = acc.x
					sA[ao + 1] = acc.y
					sA[ao + 2] = acc.z
				} else {
					sA[ao + 0] = 0f
					sA[ao + 1] = 0f
					sA[ao + 2] = 0f
				}
				IkMath.quatToMat3(qr, liveCurRawMats, bi * 9)
			} else {
				sFresh[bi] = false
				sQ[qo + 0] = 0f
				sQ[qo + 1] = 0f
				sQ[qo + 2] = 0f
				sQ[qo + 3] = 1f
				sA[ao + 0] = 0f
				sA[ao + 1] = 0f
				sA[ao + 2] = 0f
				val mOff = bi * 9
				liveCurRawMats.fill(0.0, mOff, mOff + 9)
				liveCurRawMats[mOff + 0] = 1.0
				liveCurRawMats[mOff + 4] = 1.0
				liveCurRawMats[mOff + 8] = 1.0
			}
		}

		val hmL = captureHelper.packHand(lHand, isLeft = true, skeleton = skeleton, requireFinite = true, absentNeedReset = true)
		val hmR = captureHelper.packHand(rHand, isLeft = false, skeleton = skeleton, requireFinite = true, absentNeedReset = true)
		if (buf.count >= MAX_FRAMES) {
			buf.compactHalfInPlace()
			captureHelper.doubleSampleInterval()
		}
		buf.appendFromHelper(tS, captureHelper, 0, 0, hmL, hmR)

		updateLiveProgress(tS, ph.x, ph.y, ph.z)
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
		val wh = IkMath.angSpeedDegFlat(livePrevHmdMat, 0, liveCurHmdMat, 0, dt)
		val dx = (phX - livePrevHmdPos[0]).toDouble()
		val dy = (phY - livePrevHmdPos[1]).toDouble()
		val dz = (phZ - livePrevHmdPos[2]).toDouble()
		val hmdSpeed = sqrt(dx * dx + dy * dy + dz * dz) / dt

		var maxBodyOmega = 0.0
		for (bi in 0 until kTotal) {
			val w = IkMath.angSpeedDegFlat(livePrevRawMats, bi * 9, liveCurRawMats, bi * 9, dt)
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
				val c = IkMath.cosTiltRelativeFlat(liveCurRawMats, bi * 9, liveRefRawMats, bi * 9)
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

		val buf = capBuf
		val nFrames = buf?.count ?: 0
		val tSec = buf?.tSec
		if (buf == null || nFrames < 60 || lastElapsedSec < 2.3 || tSec == null) {
			val msg = "Not enough frames captured ($nFrames). Record at least 5 seconds of standing, head turns, and squats/bends."
			return failStop(skeleton, msg)
		}

		try {
			// Step 2 confirms VR floor is properly calibrated, so ignore stale pre-reset legTweaks.floorLevel
			val floorY = 0.0
			val uNom = buildUNomPriors(trackerPositionEstimator, useLearned = (snapUnassignedCount == 0))

			if (snapUnassignedCount > 0) {
				if (kTotal != 6 && kTotal != 7 && kTotal != 9) {
					val msg = if (kTotal == 8 || kTotal > 9) {
						if (snapUnassignedCount == kTotal) {
							"Found $kTotal unassigned IMUs. Assign Foot / extra trackers first (or turn them off during Blind Auto-ID); Blind Auto-ID identifies 6, 7, or 9 core body IMUs."
						} else {
							"Found $kTotal IMUs ($snapUnassignedCount unassigned). Assign Foot / extra trackers first (or turn them off during Blind Auto-ID); Blind Auto-ID identifies 6, 7, or 9 core body IMUs."
						}
					} else {
						"Blind Auto-ID requires 6, 7, or 9 connected physical body IMUs (found $kTotal)."
					}
					return failStop(skeleton, msg)
				}

				val seedSlots = buildBlindSeedSlots()
				val propCal = PhysicsProportionsCalibrator()
				val prop = solveWithSlotMapping(
					propCal = propCal,
					skeleton = skeleton,
					slotMapping = seedSlots,
					floorY = floorY,
					uNom = uNom,
					usingLearnedU = false,
					runAssignedSwaps = true,
					blindUnassignedMode = true,
				)
				if (!prop.ok) {
					val msg = prop.message.ifBlank { "Unable to identify tracker roles from capture." }
					return failStop(skeleton, msg)
				}

				val verifiedList = prop.verifiedRoleSlots
				if (verifiedList == null ||
					verifiedList.size < kTotal ||
					(0 until kTotal).any { verifiedList[it] !in 0 until IkDefaults.NUM_IMUS }
				) {
					return failStop(
						skeleton,
						"Unable to identify all $kTotal tracker roles from capture.",
					)
				}
				val predictedSlots = IntArray(kTotal) { bi -> verifiedList[bi] }
				val snrLr = prop.swapSnrLr
				val lrConf = prop.swapLrConfident
				val swapCands = buildMixedSwapCandidates(predictedSlots, snrLr, lrConf)
				val mappings = buildUnassignedMappings(predictedSlots, lrConf, assignedApplied = false)
				val summary = buildSummaryView(
					skeleton = skeleton,
					prop = prop,
					canonicalSlots = predictedSlots,
					unassignedMappings = mappings,
					swapCandidates = swapCands,
					snrLr = snrLr,
					lrConfident = lrConf,
					extraMsg = if (!lrConf) {
						"Low turn excitation (SNR_LR=${"%.1f".format(snrLr)}): torso confident; take 2 steps or turn slightly to confirm L/R limbs."
					} else {
						null
					},
				)
				lastSummary = summary

				val origAssignedCanon = IntArray(kTotal) { bi ->
					if (initialSlots[bi] >= 0) seedSlots[bi] else -1
				}
				pendingPropCal = propCal
				pendingProp = prop
				pendingBlindMode = true
				pendingLrConfident = lrConf
				pendingSwapCandidates = swapCands
				pendingInitialCanonicalSlots = origAssignedCanon
				pendingPredictedSlots = predictedSlots
				pendingRawSlotForCanonical = buildOrigSlotForCanonical(origAssignedCanon, predictedSlots)
				lastError = null
				captureState = SetupState.SOLVED
				return snapshot(skeleton)
			}

			// All IMUs already assigned (assigned feet / extra IMUs are cleanly passed through)
			var presentMask = 0
			for (bi in 0 until kTotal) {
				val s = initialSlots[bi]
				if (s in 0 until IkDefaults.NUM_IMUS) {
					presentMask = presentMask or (1 shl s)
				}
			}
			val hasHip = (presentMask and (1 shl IkDefaults.IMU_HIP)) != 0
			val hasWaist = (presentMask and (1 shl IkDefaults.IMU_WAIST)) != 0
			val requiredNonPelvisMask = (1 shl IkDefaults.IMU_CHEST) or
				(1 shl IkDefaults.IMU_L_THIGH) or
				(1 shl IkDefaults.IMU_R_THIGH) or
				(1 shl IkDefaults.IMU_L_SHIN) or
				(1 shl IkDefaults.IMU_R_SHIN)
			if ((!hasHip && !hasWaist) || (presentMask and requiredNonPelvisMask) != requiredNonPelvisMask) {
				return failStop(
					skeleton,
					"First-Time Setup requires Hip/Waist, Chest, and all 4 leg trackers (6T/7T/9T) connected and assigned.",
				)
			}

			val initialCanonicalSlots = IntArray(kTotal) { bi ->
				val s = initialSlots[bi]
				if (!hasHip && s == IkDefaults.IMU_WAIST) IkDefaults.IMU_HIP else s
			}
			val otpeCtx = ContinuousMountingCalibrator.extractOtpePriorContext(trackerPositionEstimator)
			val propCal = PhysicsProportionsCalibrator()
			val prop = solveWithSlotMapping(
				propCal = propCal,
				skeleton = skeleton,
				slotMapping = initialCanonicalSlots,
				floorY = floorY,
				uNom = uNom,
				usingLearnedU = otpeCtx.usingLearnedU,
				runAssignedSwaps = true,
				blindUnassignedMode = false,
				priorValidMask = otpeCtx.priorValidMask,
				priorRRightOldQ4 = otpeCtx.priorRRightOldQ4,
				priorHasMnt = otpeCtx.priorHasMnt,
			)

			val swapCands = prop.swapCandidates
			val snrLr = prop.swapSnrLr
			val lrConf = prop.swapLrConfident
			val verifiedList = prop.verifiedRoleSlots
			val predictedSlots = if (verifiedList != null &&
				verifiedList.size >= kTotal &&
				(0 until kTotal).all { verifiedList[it] in 0 until IkDefaults.NUM_IMUS }
			) {
				IntArray(kTotal) { bi -> verifiedList[bi] }
			} else {
				initialCanonicalSlots.copyOf()
			}

			val summary = buildSummaryView(
				skeleton = skeleton,
				prop = prop,
				canonicalSlots = predictedSlots,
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
			pendingBlindMode = false
			pendingLrConfident = lrConf
			pendingSwapCandidates = swapCands
			pendingInitialCanonicalSlots = initialCanonicalSlots
			pendingPredictedSlots = predictedSlots
			pendingRawSlotForCanonical = buildOrigSlotForCanonical(initialCanonicalSlots, predictedSlots)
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
			val blindMode = pendingBlindMode
			val lrConf = pendingLrConfident
			val predictedSlots = pendingPredictedSlots
			val targetSlots = if (blindMode) {
				predictedSlots.copyOf()
			} else {
				pendingInitialCanonicalSlots.copyOf()
			}
			val modifiedTrackers = ArrayList<Tracker>(kTotal)

			if (blindMode) {
				// Mixed or blind unassigned mode (solved in a single pass by UnifiedCalibrationSolver)
				val finalAssign = IntArray(kTotal) { -1 }
				val equiv6TWaistAsHip = (kTotal == 6 && !hasPreAssignedHip())

				if (doSwaps) {
					// Apply confident pre-assigned corrections and assign unassigned trackers
					for (bi in 0 until kTotal) {
						val initR = initialSlots[bi]
						val predR = predictedSlots[bi]
						if (initR >= 0) {
							val usePred = isConfidentRoleDisagreement(initR, predR, lrConf)
							finalAssign[bi] = if (usePred) predR else initR
						} else {
							finalAssign[bi] = predR
						}
					}
					// Guard against collisions if one pre-assigned tracker kept initR on non-confident L/R
					val usedMask = BooleanArray(IkDefaults.NUM_IMUS)
					for (bi in 0 until kTotal) {
						val s = finalAssign[bi]
						if (initSlotKept(bi, s)) {
							usedMask[s] = true
							if (equiv6TWaistAsHip && s == IkDefaults.IMU_WAIST) {
								usedMask[IkDefaults.IMU_HIP] = true
							}
						}
					}
					for (bi in 0 until kTotal) {
						if (initialSlots[bi] >= 0 && !initSlotKept(bi, finalAssign[bi])) {
							val s = finalAssign[bi]
							if (s >= 0 && usedMask[s]) {
								finalAssign[bi] = initialSlots[bi]
							}
							val finalS = finalAssign[bi]
							if (finalS >= 0) {
								usedMask[finalS] = true
								if (equiv6TWaistAsHip && finalS == IkDefaults.IMU_WAIST) {
									usedMask[IkDefaults.IMU_HIP] = true
								}
							}
						}
					}
					for (bi in 0 until kTotal) {
						if (initialSlots[bi] < 0) {
							val s = finalAssign[bi]
							if (s >= 0 && usedMask[s]) {
								val tier = BlindTrackerAutoId.roleToBoneTier(predictedSlots[bi])
								finalAssign[bi] = findFreeRoleForTier(tier, usedMask)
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
							if (equiv6TWaistAsHip && initialSlots[bi] == IkDefaults.IMU_WAIST) {
								usedMask[IkDefaults.IMU_HIP] = true
							}
						}
					}
					for (bi in 0 until kTotal) {
						if (initialSlots[bi] < 0) {
							val predR = predictedSlots[bi]
							val tier = BlindTrackerAutoId.roleToBoneTier(predR)
							val canAssign = isTorsoTier(tier) || lrConf
							if (canAssign) {
								var s = predR
								if (usedMask[s]) {
									s = findFreeRoleForTier(tier, usedMask)
								}
								finalAssign[bi] = s
								if (s >= 0) usedMask[s] = true
							}
						}
					}
				}

				var finalHasHip = false
				for (bi in 0 until kTotal) {
					if (finalAssign[bi] == IkDefaults.IMU_HIP) {
						finalHasHip = true
						break
					}
				}
				val usedTargetMask = BooleanArray(IkDefaults.NUM_IMUS)
				for (bi in 0 until kTotal) {
					val target = finalAssign[bi]
					val tr = capturedTrackers[bi]
					if (target >= 0 && target != initialSlots[bi]) {
						tr.trackerPosition = trackerPositionForSlot(target)
						modifiedTrackers.add(tr)
					}
					val canonicalTarget = if (!finalHasHip && target == IkDefaults.IMU_WAIST) {
						IkDefaults.IMU_HIP
					} else {
						target
					}
					if (canonicalTarget >= 0) {
						targetSlots[bi] = canonicalTarget
						if (canonicalTarget in usedTargetMask.indices) {
							usedTargetMask[canonicalTarget] = true
						}
					} else {
						targetSlots[bi] = -1
					}
				}
				// Fill any unassigned slots without collisions so re-solve (if triggered) always sees a valid bijection
				for (bi in 0 until kTotal) {
					if (targetSlots[bi] >= 0) continue
					val predR = predictedSlots[bi]
					var fallbackSlot = if (predR in usedTargetMask.indices && !usedTargetMask[predR]) {
						predR
					} else {
						findFreeRoleForTier(BlindTrackerAutoId.roleToBoneTier(predR), usedTargetMask)
					}
					if (fallbackSlot < 0) {
						for (s in predictedSlots) {
							if (s in usedTargetMask.indices && !usedTargetMask[s]) {
								fallbackSlot = s
								break
							}
						}
					}
					targetSlots[bi] = if (fallbackSlot >= 0) fallbackSlot else predR
					if (targetSlots[bi] in usedTargetMask.indices) {
						usedTargetMask[targetSlots[bi]] = true
					}
				}
			} else {
				// All IMUs already assigned
				if (doSwaps && pendingSwapCandidates.isNotEmpty()) {
					if (isValidSlotPermutation(predictedSlots, pendingInitialCanonicalSlots)) {
						val origPosByCanSlot = arrayOfNulls<TrackerPosition>(IkDefaults.NUM_IMUS)
						for (bi in 0 until kTotal) {
							val initCan = pendingInitialCanonicalSlots[bi]
							if (initCan in 0 until IkDefaults.NUM_IMUS) {
								origPosByCanSlot[initCan] = capturedTrackers[bi].trackerPosition
							}
						}
						for (bi in 0 until kTotal) {
							val initCan = pendingInitialCanonicalSlots[bi]
							val predCan = predictedSlots[bi]
							targetSlots[bi] = predCan
							if (predCan != initCan) {
								val tr = capturedTrackers[bi]
								tr.trackerPosition = origPosByCanSlot[predCan] ?: trackerPositionForSlot(predCan)
								modifiedTrackers.add(tr)
							}
						}
					} else {
						val swappedSlot = BooleanArray(IkDefaults.NUM_IMUS)
						for (i in 0 until pendingSwapCandidates.size) {
							val cand = pendingSwapCandidates[i]
							val ra = cand.roleA
							val rb = cand.roleB
							if (ra !in 0 until IkDefaults.NUM_IMUS || rb !in 0 until IkDefaults.NUM_IMUS) continue
							if (swappedSlot[ra] || swappedSlot[rb]) continue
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
							modifiedTrackers.add(trA)
							modifiedTrackers.add(trB)
						}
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

			val matchesSolvedCanonical = (predictedSlots.size == kTotal) &&
				targetSlots.contentEquals(predictedSlots)
			val keepAssignedUnswapped = !blindMode &&
				modifiedTrackers.isEmpty() &&
				!matchesSolvedCanonical

			// Skip duplicate re-solve when skeleton matches UCS's already-solved canonical order (Case 2)
			// or when keeping original unswapped assigned roles with un-permuted mounting + filtered warm-start (Case 1).
			// Re-solve only when targetSlots genuinely differs from what UCS already solved (Case 3).
			val needReSolve = !matchesSolvedCanonical && !keepAssignedUnswapped
			val effectiveCal: PhysicsProportionsCalibrator
			val effectiveProp: PhysicsProportionsCalibrator.CalibrationProposal
			if (needReSolve) {
				if (capBuf?.tSec == null || capBuf!!.count <= 0) {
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
					blindUnassignedMode = false,
					releaseBufAfterExtract = true,
				)
				if (!reProp.ok) {
					lastError = reProp.message
					lastSummary = buildSummaryView(
						skeleton = skeleton,
						prop = reProp,
						canonicalSlots = targetSlots,
						unassignedMappings = buildMappingsAfterApply(),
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

			val rolesSwappedToCanonical = needReSolve || !keepAssignedUnswapped
			val rawWarmStart = effectiveProp.solvedStrapWarmStart
			val effectiveWarmStart = if (!needReSolve && keepAssignedUnswapped) {
				ContinuousMountingCalibrator.filterStrapWarmStartForUnswapped(
					rawWarmStart,
					pendingRawSlotForCanonical,
				)
			} else {
				rawWarmStart
			}
			val applied = effectiveCal.applyLastProposal(
				skeleton,
				applyMounting = applyMounting,
				rolesSwappedToCanonical = rolesSwappedToCanonical,
			)
			if (applied) {
				lastAppliedPolarityO24Idx = effectiveProp.accelPolarityO24Idx.copyOf()
				lastAppliedPolarityQuarantinedMask = effectiveProp.accelPolarityQuarantinedMask
				lastAppliedPolarityEvaluatedMask = effectiveProp.accelPolarityEvaluatedMask
				lastAppliedPolarityRawSlotForCanonical = if (rolesSwappedToCanonical) {
					null
				} else {
					pendingRawSlotForCanonical.copyOf()
				}
				lastAppliedPolarityRolesSwapped = rolesSwappedToCanonical
				var handoffSnap: PolarityBindingSnapshot? = null
				val srcSnap = polaritySnapshot
				if (srcSnap != null) {
					val hs = makeEmptyPolaritySnapshot(UnifiedCalibrationSolver.MAX_BODY_SLOTS)
					val lim = min(srcSnap.trackers.size, targetSlots.size)
					for (bi in 0 until lim) {
						val dstS = targetSlots[bi]
						if (dstS in 0 until UnifiedCalibrationSolver.MAX_BODY_SLOTS) {
							hs.trackers[dstS] = srcSnap.trackers[bi]
							hs.hwGen[dstS] = srcSnap.hwGen[bi]
							hs.protoVer[dstS] = srcSnap.protoVer[bi]
							hs.priorO24IkMath[dstS] = srcSnap.priorO24IkMath[bi]
							hs.priorConfirmedQuar[dstS] = srcSnap.priorConfirmedQuar[bi]
						}
					}
					handoffSnap = hs
				}
				lastAppliedPolarityBindingSnapshot = handoffSnap
				trackerPositionEstimator.setNominalPriorsFromSkeleton(skeleton)
				if (applyMounting && effectiveProp.mountingAvailable) {
					val effGam = effectiveProp.solvedStrapGamma
					lastAppliedStrapGamma = effGam?.copyOf()
					val mntOut = effectiveCal.getLastMountingOutcomeForMerge()
					if (mntOut != null) {
						val origForKeep = if (needReSolve) {
							buildOrigSlotForCanonical(pendingInitialCanonicalSlots, targetSlots)
						} else {
							pendingRawSlotForCanonical
						}
						val mntOutEff = mntOut.copy(rawSlotForCanonical = origForKeep.copyOf())
						ContinuousMountingCalibrator.mergeOtpeWarmStartFromOutcome(
							trackerPositionEstimator = trackerPositionEstimator,
							skeleton = skeleton,
							outcome = mntOutEff,
							warmStart = effectiveWarmStart,
							rolesSwappedToCanonical = rolesSwappedToCanonical,
							preserveColdWarmStart = true,
						)
					} else if ((effectiveWarmStart != null && effectiveWarmStart.isNotEmpty()) || effGam != null) {
						val qMask = effectiveProp.accelPolarityQuarantinedMask
						val origForKeep = if (needReSolve) {
							buildOrigSlotForCanonical(pendingInitialCanonicalSlots, targetSlots)
						} else {
							pendingRawSlotForCanonical
						}
						val keepMask = ContinuousMountingCalibrator.buildAllowKeepMask(
							rawSlotForCanonical = origForKeep,
							rolesSwappedToCanonical = rolesSwappedToCanonical,
							accelPolarityQuarantinedMask = qMask,
						)
						if (effGam != null) {
							trackerPositionEstimator.mergeWarmStartPerEdgeGuarded(
								savedOffsets = effectiveWarmStart,
								strapGamma = effGam,
								skeleton = skeleton,
								allowKeepMask = keepMask,
							)
						} else if (effectiveWarmStart != null && effectiveWarmStart.isNotEmpty()) {
							trackerPositionEstimator.loadWarmStartDoubleArrays(effectiveWarmStart)
							trackerPositionEstimator.captureCurrentMountRotFix(skeleton)
						}
					}
					onMountingApplied()
				} else {
					lastAppliedStrapGamma = null
					onNoMountingApplied()
				}
			}

			lastSummary = buildSummaryView(
				skeleton = skeleton,
				prop = effectiveProp,
				canonicalSlots = targetSlots,
				unassignedMappings = buildMappingsAfterApply(),
				swapCandidates = if (doSwaps) emptyList() else pendingSwapCandidates,
				snrLr = curSummary.snrLr,
				lrConfident = curSummary.lrConfident,
				extraMsg = curSummary.message.takeIf { !curSummary.lrConfident && blindMode && !doSwaps },
				useWarmStartOverride = true,
				warmStartOverride = effectiveWarmStart,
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
			scanPhysicalImus(skeleton, null, null, null, liveCountsOut4)
			totalImus = liveCountsOut4[0]
			assignedImus = liveCountsOut4[1]
			unassignedImus = liveCountsOut4[2]
		}
		val curFrames = capBuf?.count ?: 0
		val ready = (st == SetupState.CAPTURING) &&
			curFrames >= READY_MIN_FRAMES &&
			lastElapsedSec >= READY_MIN_SEC
		return IkHeadingManager.FirstTimeSetupView(
			state = st.name,
			connectedImuCount = totalImus,
			assignedImuCount = assignedImus,
			unassignedImuCount = unassignedImus,
			elapsedSec = lastElapsedSec,
			frameCount = curFrames,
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

	private fun hasPreAssignedHip(): Boolean {
		for (bi in 0 until kTotal) {
			if (initialSlots[bi] == IkDefaults.IMU_HIP) return true
		}
		return false
	}

	private fun isEquivalent6TWaistAsHip(initSlot: Int, predSlot: Int): Boolean = kTotal == 6 && !hasPreAssignedHip() && initSlot == IkDefaults.IMU_WAIST && predSlot == IkDefaults.IMU_HIP

	private fun buildBlindSeedSlots(): IntArray {
		val targetSet = when (kTotal) {
			6 -> intArrayOf(
				IkDefaults.IMU_HIP,
				IkDefaults.IMU_CHEST,
				IkDefaults.IMU_L_THIGH,
				IkDefaults.IMU_R_THIGH,
				IkDefaults.IMU_L_SHIN,
				IkDefaults.IMU_R_SHIN,
			)

			7 -> intArrayOf(
				IkDefaults.IMU_HIP,
				IkDefaults.IMU_WAIST,
				IkDefaults.IMU_CHEST,
				IkDefaults.IMU_L_THIGH,
				IkDefaults.IMU_R_THIGH,
				IkDefaults.IMU_L_SHIN,
				IkDefaults.IMU_R_SHIN,
			)

			else -> intArrayOf(
				IkDefaults.IMU_HIP,
				IkDefaults.IMU_WAIST,
				IkDefaults.IMU_CHEST,
				IkDefaults.IMU_L_THIGH,
				IkDefaults.IMU_R_THIGH,
				IkDefaults.IMU_L_SHIN,
				IkDefaults.IMU_R_SHIN,
				IkDefaults.IMU_L_UA,
				IkDefaults.IMU_R_UA,
			)
		}
		val allowed = BooleanArray(IkDefaults.NUM_IMUS)
		for (s in targetSet) allowed[s] = true
		val used = BooleanArray(IkDefaults.NUM_IMUS)
		val seed = IntArray(kTotal) { -1 }
		val equiv6TWaistAsHip = (kTotal == 6 && !hasPreAssignedHip())
		for (bi in 0 until kTotal) {
			val initR = initialSlots[bi]
			if (initR < 0) continue
			val mapped = if (equiv6TWaistAsHip && initR == IkDefaults.IMU_WAIST) IkDefaults.IMU_HIP else initR
			if (mapped in 0 until IkDefaults.NUM_IMUS && allowed[mapped] && !used[mapped]) {
				seed[bi] = mapped
				used[mapped] = true
			}
		}
		var nextTarget = 0
		for (bi in 0 until kTotal) {
			if (seed[bi] >= 0) continue
			while (nextTarget < targetSet.size && used[targetSet[nextTarget]]) {
				nextTarget++
			}
			if (nextTarget < targetSet.size) {
				val s = targetSet[nextTarget]
				seed[bi] = s
				used[s] = true
				nextTarget++
			}
		}
		return seed
	}

	private fun buildOrigSlotForCanonical(
		initCanonicalSlots: IntArray,
		predictedSlots: IntArray,
	): IntArray {
		val out = IntArray(UnifiedCalibrationSolver.MAX_BODY_SLOTS) { -1 }
		val k = minOf(initCanonicalSlots.size, predictedSlots.size)
		for (bi in 0 until k) {
			val canSlot = predictedSlots[bi]
			val origCanSlot = initCanonicalSlots[bi]
			if (canSlot in out.indices && origCanSlot >= 0) {
				out[canSlot] = origCanSlot
			}
		}
		return out
	}

	private fun isValidSlotPermutation(predicted: IntArray, initial: IntArray): Boolean {
		if (predicted.size != kTotal || initial.size != kTotal) return false
		var initMask = 0
		var predMask = 0
		for (bi in 0 until kTotal) {
			val ic = initial[bi]
			val pc = predicted[bi]
			if (ic !in 0 until IkDefaults.NUM_IMUS || pc !in 0 until IkDefaults.NUM_IMUS) return false
			val iBit = 1 shl ic
			val pBit = 1 shl pc
			if ((initMask and iBit) != 0 || (predMask and pBit) != 0) return false
			initMask = initMask or iBit
			predMask = predMask or pBit
		}
		return initMask == predMask
	}

	private fun isConfidentRoleDisagreement(
		initSlot: Int,
		predSlot: Int,
		lrConfident: Boolean,
	): Boolean {
		if (initSlot == predSlot || isEquivalent6TWaistAsHip(initSlot, predSlot)) return false
		val initTier = BlindTrackerAutoId.roleToBoneTier(initSlot)
		val predTier = BlindTrackerAutoId.roleToBoneTier(predSlot)
		if (initTier != predTier || isTorsoSlot(initSlot) || isTorsoSlot(predSlot)) {
			return true
		}
		if (initTier == BoneTier.THIGH || initTier == BoneTier.SHIN || initTier == BoneTier.UPPER_ARM) {
			return lrConfident
		}
		return false
	}

	private fun buildMixedSwapCandidates(
		predictedSlots: IntArray,
		snrLr: Double,
		lrConfident: Boolean,
	): List<SwapCandidate> {
		if (snapAssignedCount == 0) return emptyList()
		val out = ArrayList<SwapCandidate>(4)
		val seenPairs = ArrayList<Long>(4)
		for (bi in 0 until kTotal) {
			val initR = initialSlots[bi]
			if (initR < 0) continue
			val predR = predictedSlots[bi]
			if (initR == predR || isEquivalent6TWaistAsHip(initR, predR)) continue
			if (!isConfidentRoleDisagreement(initR, predR, lrConfident)) continue
			val ra = minOf(initR, predR)
			val rb = maxOf(initR, predR)
			val key = (ra.toLong() shl 8) or rb.toLong()
			if (seenPairs.contains(key)) continue
			seenPairs.add(key)
			val label = "${BlindTrackerAutoId.roleLabel(ra)}<->${BlindTrackerAutoId.roleLabel(rb)}"
			val reason = "UnifiedSysID role disagreement (snrLr=${"%.1f".format(snrLr)})"
			out.add(SwapCandidate(ra, rb, label, 1.0, reason))
		}
		return out
	}

	private fun buildUnassignedMappings(
		predictedSlots: IntArray,
		lrConfident: Boolean,
		assignedApplied: Boolean,
	): List<IkHeadingManager.UnassignedMappingView> {
		val list = ArrayList<IkHeadingManager.UnassignedMappingView>(kTotal)
		for (bi in 0 until kTotal) {
			if (initialSlots[bi] >= 0) continue
			val tr = capturedTrackers[bi]
			val role = predictedSlots[bi]
			val tier = BlindTrackerAutoId.roleToBoneTier(role)
			val conf = isTorsoTier(tier) || lrConfident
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

	private fun buildMappingsAfterApply(): List<IkHeadingManager.UnassignedMappingView> {
		if (!pendingBlindMode || pendingPredictedSlots.size < kTotal) return emptyList()
		return buildUnassignedMappings(pendingPredictedSlots, pendingLrConfident, assignedApplied = true)
	}

	private fun buildUNomPriors(
		est: OnlineTrackerPositionEstimator,
		useLearned: Boolean,
	): Array<DoubleArray> = Array(IkDefaults.TOTAL_EDGE_SLOTS) { e ->
		DoubleArray(6).also { dst ->
			if (useLearned && (est.isEdgeGreen(e) || est.isEdgeWarmTrusted(e))) {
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
		blindUnassignedMode: Boolean = false,
		releaseBufAfterExtract: Boolean = false,
		priorValidMask: Int = 0,
		priorRRightOldQ4: DoubleArray? = null,
		priorHasMnt: BooleanArray? = null,
	): PhysicsProportionsCalibrator.CalibrationProposal {
		if (!releaseBufAfterExtract && capBuf!!.count > MAX_RETAINED_SOLVE_FRAMES) {
			capBuf!!.compactHalfInPlace()
		}
		val nFrames = capBuf!!.count
		val tSec = capBuf!!.tSec!!
		val hmdP = capBuf!!.hmdPos!!
		val hmdR = capBuf!!.hmdRot!!
		val bConn = capBuf!!.connPerSlot!!
		val bFresh = capBuf!!.freshPerSlot!!
		val bQ = capBuf!!.qRaw!!
		val bA = capBuf!!.aRaw!!
		val bHasL = capBuf!!.hasHandL!!
		val bHasRotL = capBuf!!.hasHandRotL!!
		val bPosL = capBuf!!.handPosL!!
		val bRotL = capBuf!!.handRotL!!
		val bNeedL = capBuf!!.handNeedResetL!!
		val bHasR = capBuf!!.hasHandR!!
		val bHasRotR = capBuf!!.hasHandRotR!!
		val bPosR = capBuf!!.handPosR!!
		val bRotR = capBuf!!.handRotR!!
		val bNeedR = capBuf!!.handNeedResetR!!

		val isImuFlags = BooleanArray(kTotal) { bi ->
			val tr = capturedTrackers.getOrNull(bi)
			if (tr != null) !IkDefaults.isExternal6DofOptical(tr) && IkDefaults.isPhysicalBodyImuBase(tr) else true
		}
		val hasAccelFlags = BooleanArray(kTotal) { bi ->
			val tr = capturedTrackers.getOrNull(bi)
			if (tr != null) isImuFlags[bi] && IkDefaults.isPhysicalImuWithAccel(tr) else true
		}
		if (releaseBufAfterExtract) {
			releaseCaptureFrames()
		}

		var priorO24: IntArray? = null
		var priorQuar: BooleanArray? = null
		val snap = polaritySnapshot
		if (snap != null) {
			revalidatePolaritySnapshotInPlace(snap, capturedTrackers)
			priorO24 = snap.priorO24IkMath.copyOf()
			priorQuar = snap.priorConfirmedQuar.copyOf()
		}

		return propCal.solveFromCanonicalArrays(
			nFrames = nFrames,
			tSec = tSec,
			hmdPosArr = hmdP,
			hmdRotArr = hmdR,
			connMaskArr = null,
			freshMaskArr = null,
			qRawArr = bQ,
			aRawArr = bA,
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
			blindUnassignedMode = blindUnassignedMode,
			kSlots = kTotal,
			connPerSlot = bConn,
			freshPerSlot = bFresh,
			slotMapping = slotMapping,
			isImuFlags = isImuFlags,
			hasAccelerationFlags = hasAccelFlags,
			priorValidMask = priorValidMask,
			priorRRightOldQ4 = priorRRightOldQ4,
			priorHasMnt = priorHasMnt,
			priorPolarityO24Idx = priorO24,
			priorPolarityQuarantined = priorQuar,
			polarityBindingSnapshot = snap,
		)
	}

	internal fun buildSummaryView(
		skeleton: HumanSkeleton,
		prop: PhysicsProportionsCalibrator.CalibrationProposal,
		canonicalSlots: IntArray,
		unassignedMappings: List<IkHeadingManager.UnassignedMappingView>,
		swapCandidates: List<SwapCandidate>,
		snrLr: Double,
		lrConfident: Boolean,
		extraMsg: String?,
		useWarmStartOverride: Boolean = false,
		warmStartOverride: Map<String, DoubleArray>? = null,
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
		val warmMap = if (useWarmStartOverride) warmStartOverride else prop.solvedStrapWarmStart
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
			defaultApplySwaps = BlindTrackerAutoId.defaultApplySwapsForCandidates(
				candidates = swapCandidates,
				snrLr = snrLr,
				hasUnassigned = unassignedMappings.isNotEmpty(),
			),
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

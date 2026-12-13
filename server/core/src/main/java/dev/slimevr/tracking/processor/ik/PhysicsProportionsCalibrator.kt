package dev.slimevr.tracking.processor.ik

import dev.slimevr.VRServer
import dev.slimevr.config.ArmsResetModes
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import io.github.axisangles.ktmath.Quaternion
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Unified Continuous Full-Rate (`160-200 Hz`) Zero-Phase Auto-Proportions, Arbitrary-`SO(3)`
 * Auto-Mounting, Floor-Offset Estimation, Role Verification, `O_24` Accel Polarity Quarantine,
 * and 3D Strap Lever-Arm Warm-Start Calibrator backed by [UnifiedCalibrationSolver].
 *
 * Key properties:
 *  1. Captures raw IMU/optical orientations (`tracker.getRawRotation()` & `getAcceleration()`),
 *     HMD, optional foot trackers (up to 11 body slots), and assigned/unassigned controllers at
 *     native packet arrival (up to `200 Hz`, capped at `IkCaptureBuffer.DEFAULT_MAX_FRAMES = 24,000`
 *     with in-place compaction) in a lazy dynamically grown `-Xmx128M` SoA [IkCaptureBuffer],
 *     releasing capture arrays immediately on solve/cancel/error.
 *  2. Jointly solves skeleton proportions, arbitrary 3D `SO(3)` tracker mounting orientations,
 *     continuous playspace floor offset `yFloorM`, 3D strap lever arms `uHat`, and per-IMU
 *     yaw-drift splines via [UnifiedCalibrationSolver] (`fixedBoneLengths = false`) with smooth
 *     Bayesian MAP priors (zero arbitrary `"not enough bend"` rejection cliffs) and honest
 *     Huber-White sandwich Laplace observability metrics (`boneGamma`, `boneSigmaCm`, `mountGamma`,
 *     `mountSigmaDeg`).
 *  3. Gates external 6-DoF optical trackers (`!isOpticalSafeImu(tr)`) out of `O_24` polarity
 *     checks, `zpSVF4` accel edges, and drift splines while keeping full kinematic participation.
 *  4. Preserves previously `CALIBRATED` `SHOULDERS_WIDTH` untouched and keeps `OTPE` warm-start ->
 *     `captureCurrentMountRotFix()` -> `onMountingReset()` ordering intact via [IkHeadingManager].
 */
class PhysicsProportionsCalibrator {

	enum class ProportionsStatus {
		RAW_DEFAULT,
		HEIGHT_SCALED_ONLY,
		CALIBRATED,
	}

	enum class CaptureState {
		IDLE,
		CAPTURING,
		SOLVED,
		ERROR,
	}

	data class DetectorResult(
		val status: ProportionsStatus,
		val maxDiffRawCm: Double,
		val maxDiffScaledCm: Double,
		val currentHeightCm: Double,
	)

	data class OffsetDiff(
		val key: String,
		val oldCm: Double,
		val proposedCm: Double,
		val deltaCm: Double,
	)

	data class AccelPolarityDiagnostic(
		val slot: Int,
		val bodyPart: String,
		/** Uses [IkMath] O_24 ordering (0=I, 1=Rx180, 2=Ry180, 3=Rz180); never pass directly into Tracker.accelPolarityOp (which uses [IkDefaults] ordering). */
		val o24Index: Int,
		val label: String,
		val votes: Int,
		val r2: Double,
		val vertCorr: Double,
	)

	data class CalibrationProposal(
		val ok: Boolean,
		val message: String,
		val hmdHeightCm: Double,
		val eyeHeightCm: Double,
		val estimatedFullHeightCm: Double,
		val footSlideOldCm: Double,
		val footSlideNewCm: Double,
		val headTurnFrames: Int,
		val squatBendFrames: Int,
		val mountingAvailable: Boolean,
		val mountingAppliedCount: Int,
		val mountingTotalCount: Int,
		val mountingSkippedParts: List<String>,
		val mountingMermaidRefined: Boolean,
		val mountingSummary: String,
		val armsSolved: Boolean,
		val armFrames: Int,
		val armSphereRmsCm: Double,
		val armSummary: String,
		val floorMismatchDetected: Boolean,
		val estimatedFloorOffsetCm: Double,
		val diffs: List<OffsetDiff>,
		val proposedMeters: Map<SkeletonConfigOffsets, Float>,
		val solvedStrapWarmStart: Map<String, DoubleArray>? = null,
		val solvedStrapGamma: DoubleArray? = null,
		val swapCandidates: List<SwapCandidate> = emptyList(),
		val swapSnrLr: Double = 0.0,
		val swapLrConfident: Boolean = false,
		val boneGamma: Map<String, Double>? = null,
		val boneSigmaCm: Map<String, Double>? = null,
		val rawFloorOffsetM: Double = 0.0,
		val yFloorM: Double = 0.0,
		val yFloorSigmaCm: Double = 0.0,
		val accelPolarityFaults: List<AccelPolarityDiagnostic> = emptyList(),
		val mountGamma: Map<String, Double>? = null,
		val mountSigmaDeg: Map<String, Double>? = null,
		val verifiedRoleSlots: List<Int>? = null,
		val swapDetected: Boolean = swapCandidates.isNotEmpty(),
		val swapCount: Int = swapCandidates.size,
		val defaultApplySwaps: Boolean = BlindTrackerAutoId.defaultApplySwapsForCandidates(
			candidates = swapCandidates,
			snrLr = swapSnrLr,
			hasUnassigned = false,
		),
		val accelPolarityQuarantinedMask: Int = 0,
		val strapVerifiedMask: Int = 0,
		val strapShiftedMask: Int = 0,
		val strapFitReport: StrapPriorFitReport? = null,
		val accelPolarityO24Idx: IntArray = IntArray(ContinuousMountingCalibrator.MAX_SLOTS),
		val accelPolarityFaultMask: Int = 0,
		val accelPolarityEvaluatedMask: Int = 0,
		val polarityBindingSnapshot: PolarityBindingSnapshot? = null,
	)

	data class CalibratorSnapshot(
		val status: String,
		val captureState: String,
		val maxDiffRawCm: Double,
		val maxDiffScaledCm: Double,
		val currentHeightCm: Double,
		val eyeHeightCm: Double,
		val estimatedFullHeightCm: Double,
		val elapsedSec: Double,
		val frameCount: Int,
		val headTurnFrames: Int,
		val squatBendFrames: Int,
		val readyToSolve: Boolean,
		val proposal: CalibrationProposal?,
		val errorMessage: String?,
	)

	companion object {
		const val DEFAULT_HEIGHT_M = 1.58 // 0.10 + 0.16 + 0.16 + 0.20 + 0.04 + 0.42 + 0.50
		const val EYE_HEIGHT_TO_FULL_RATIO = 0.936
		const val INITIAL_CAP = 2048
		const val MAX_FRAMES = IkCaptureBuffer.DEFAULT_MAX_FRAMES
		const val MIN_SAMPLE_INTERVAL_NS = 5_000_000L // 200 Hz cap
		const val HEARTBEAT_INTERVAL_NS = 40_000_000L // 25 Hz heartbeat
		const val SAMPLE_INTERVAL_NS = MIN_SAMPLE_INTERVAL_NS

		private const val NUM_TRACKERS = ContinuousMountingCalibrator.NUM_TRACKERS
		private const val MAX_SLOTS = UnifiedCalibrationSolver.MAX_BODY_SLOTS
		private const val STALE_IMU_NS = 100_000_000L // 100 ms

		private val BODY_PARTS_11 = arrayOf(
			"HIP",
			"WAIST",
			"CHEST",
			"LEFT_UPPER_LEG",
			"RIGHT_UPPER_LEG",
			"LEFT_LOWER_LEG",
			"RIGHT_LOWER_LEG",
			"LEFT_UPPER_ARM",
			"RIGHT_UPPER_ARM",
			"LEFT_FOOT",
			"RIGHT_FOOT",
		)

		private val BONE_KEYS_13 = arrayOf(
			"headShift",
			"neckLength",
			"upperChestLength",
			"chestLength",
			"waistLength",
			"hipLength",
			"upperLegLength",
			"lowerLegLength",
			"hipsWidth",
			"shouldersWidth",
			"shouldersDistance",
			"upperArmLength",
			"lowerArmLength",
		)

		private val SCALABLE_KEYS = arrayOf(
			SkeletonConfigOffsets.NECK,
			SkeletonConfigOffsets.UPPER_CHEST,
			SkeletonConfigOffsets.CHEST,
			SkeletonConfigOffsets.WAIST,
			SkeletonConfigOffsets.HIP,
			SkeletonConfigOffsets.UPPER_LEG,
			SkeletonConfigOffsets.LOWER_LEG,
			SkeletonConfigOffsets.UPPER_ARM,
			SkeletonConfigOffsets.LOWER_ARM,
		)

		private val FIXED_KEYS = arrayOf(
			SkeletonConfigOffsets.HEAD,
			SkeletonConfigOffsets.HIPS_WIDTH,
			SkeletonConfigOffsets.SHOULDERS_WIDTH,
			SkeletonConfigOffsets.SHOULDERS_DISTANCE,
		)

		/**
		 * Optical-safe physical IMU predicate aligned with [IkDefaults]: admits physical body
		 * rotation IMUs (including headless mock IMUs) while excluding external 6-DoF optical,
		 * internal, HMD, computed, and positional trackers.
		 */
		internal fun isOpticalSafeImu(tr: Tracker): Boolean = !IkDefaults.isExternal6DofOptical(tr) && IkDefaults.isPhysicalBodyImuBase(tr)

		fun detectStatus(hpm: HumanPoseManager): DetectorResult {
			val heightM = hpm.getOffset(SkeletonConfigOffsets.NECK).toDouble() +
				hpm.getOffset(SkeletonConfigOffsets.UPPER_CHEST).toDouble() +
				hpm.getOffset(SkeletonConfigOffsets.CHEST).toDouble() +
				hpm.getOffset(SkeletonConfigOffsets.WAIST).toDouble() +
				hpm.getOffset(SkeletonConfigOffsets.HIP).toDouble() +
				hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG).toDouble() +
				hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG).toDouble()
			val scale = if (DEFAULT_HEIGHT_M > 0.1) heightM / DEFAULT_HEIGHT_M else 1.0

			var maxRawCm = 0.0
			var maxScaledCm = 0.0
			for (k in SCALABLE_KEYS) {
				val v = hpm.getOffset(k).toDouble()
				val d = k.defaultValue.toDouble()
				maxRawCm = max(maxRawCm, abs(v - d) * 100.0)
				maxScaledCm = max(maxScaledCm, abs(v - d * scale) * 100.0)
			}
			for (k in FIXED_KEYS) {
				val v = hpm.getOffset(k).toDouble()
				val d = k.defaultValue.toDouble()
				maxRawCm = max(maxRawCm, abs(v - d) * 100.0)
				maxScaledCm = max(maxScaledCm, abs(v - d) * 100.0)
			}
			val status = when {
				maxRawCm < 0.3 -> ProportionsStatus.RAW_DEFAULT
				maxScaledCm < 0.8 -> ProportionsStatus.HEIGHT_SCALED_ONLY
				else -> ProportionsStatus.CALIBRATED
			}
			return DetectorResult(
				status = status,
				maxDiffRawCm = maxRawCm,
				maxDiffScaledCm = maxScaledCm,
				currentHeightCm = heightM * 100.0,
			)
		}

		fun detectStatusFromMap(offsets: Map<SkeletonConfigOffsets, Double>): DetectorResult {
			fun get(k: SkeletonConfigOffsets): Double = offsets[k] ?: k.defaultValue.toDouble()
			val heightM = get(SkeletonConfigOffsets.NECK) +
				get(SkeletonConfigOffsets.UPPER_CHEST) +
				get(SkeletonConfigOffsets.CHEST) +
				get(SkeletonConfigOffsets.WAIST) +
				get(SkeletonConfigOffsets.HIP) +
				get(SkeletonConfigOffsets.UPPER_LEG) +
				get(SkeletonConfigOffsets.LOWER_LEG)
			val scale = if (DEFAULT_HEIGHT_M > 0.1) heightM / DEFAULT_HEIGHT_M else 1.0

			var maxRawCm = 0.0
			var maxScaledCm = 0.0
			for (k in SCALABLE_KEYS) {
				val v = get(k)
				val d = k.defaultValue.toDouble()
				maxRawCm = max(maxRawCm, abs(v - d) * 100.0)
				maxScaledCm = max(maxScaledCm, abs(v - d * scale) * 100.0)
			}
			for (k in FIXED_KEYS) {
				val v = get(k)
				val d = k.defaultValue.toDouble()
				maxRawCm = max(maxRawCm, abs(v - d) * 100.0)
				maxScaledCm = max(maxScaledCm, abs(v - d) * 100.0)
			}

			val status = when {
				maxRawCm < 0.3 -> ProportionsStatus.RAW_DEFAULT
				maxScaledCm < 0.8 -> ProportionsStatus.HEIGHT_SCALED_ONLY
				else -> ProportionsStatus.CALIBRATED
			}
			return DetectorResult(
				status = status,
				maxDiffRawCm = maxRawCm,
				maxDiffScaledCm = maxScaledCm,
				currentHeightCm = heightM * 100.0,
			)
		}

		/**
		 * Computes default-proportion height scale from standing HMD height after subtracting any
		 * known floor offset [yFloorM] so Guardian/SteamVR floor shifts never bias prior scaling.
		 */
		@JvmOverloads
		fun estimateFloorCorrectedHeightScale(phYStand: Double, yFloorM: Double = 0.0): Double {
			val measuredAboveFloorM = phYStand - yFloorM
			return if (DEFAULT_HEIGHT_M > 0.1 && measuredAboveFloorM > 0.1) {
				measuredAboveFloorM / DEFAULT_HEIGHT_M
			} else {
				1.0
			}
		}

		private fun isNonIdentityQuat(q: Quaternion): Boolean = abs(q.x) > 1e-4f || abs(q.y) > 1e-4f || abs(q.z) > 1e-4f || abs(abs(q.w) - 1f) > 1e-4f
	}

	// Zero-GC 11-slot SoA capture buffers (allocated lazily and grown dynamically from INITIAL_CAP up to MAX_FRAMES; nulled immediately on release)
	internal val capBuf = IkCaptureBuffer(
		kSlots = MAX_SLOTS,
		useBitmasks = true,
		trackFreshMask = true,
		includeHandRotAndReset = true,
		initialCap = INITIAL_CAP,
		maxFrames = MAX_FRAMES,
	)
	internal val captureHelper = IkSkeletonCaptureHelper(MAX_SLOTS)

	private val armsResetModes = Array(MAX_SLOTS) { ArmsResetModes.BACK }
	private val slotIsImuFlags = BooleanArray(MAX_SLOTS) { true }
	private val slotHasAccelFlags = BooleanArray(MAX_SLOTS) { true }
	private val slotAllowMountingFlags = BooleanArray(MAX_SLOTS) { true }

	// Preallocated zero-alloc capture tick scratch
	private val scratchTrackers = arrayOfNulls<Tracker>(MAX_SLOTS)
	private val liveCurRawMatsFlat = DoubleArray(NUM_TRACKERS * 9)
	private val livePrevRawMatsFlat = DoubleArray(NUM_TRACKERS * 9)
	private val liveRawRefMatsFlat = DoubleArray(NUM_TRACKERS * 9)
	private val liveCurHmdMat = DoubleArray(9)
	private val livePrevHmdMat = DoubleArray(9)
	internal var hasLivePrev: Boolean = false
		private set
	private var hasLiveRawRef: Boolean = false
	private var prevLiveTSec: Double = 0.0

	@Volatile
	var captureState: CaptureState = CaptureState.IDLE
		private set

	@Volatile
	var lastProposal: CalibrationProposal? = null
		private set

	@Volatile
	var lastError: String? = null
		private set

	private var pendingMountingOutcome: ContinuousMountingCalibrator.SolveOutcome? = null
	private var lastMountOutcomeForMerge: ContinuousMountingCalibrator.SolveOutcome? = null
	private var lastCanonicalStrapWarmStart: Map<String, DoubleArray>? = null
	private var lastCanonicalStrapGamma: DoubleArray? = null
	private var lastRawSlotForCanonical: IntArray = IntArray(MAX_SLOTS) { it }
	private var polaritySnapshot: PolarityBindingSnapshot = makeEmptyPolaritySnapshot(MAX_SLOTS)

	private var startNs: Long = 0L
	private var liveHeadTurnFrames: Int = 0
	private var liveSquatBendFrames: Int = 0
	private var directSampleStride: Int = 1
	private var directSampleIndex: Long = 0L

	private fun releaseCaptureFrames() {
		capBuf.release()
		captureHelper.resetTiming()
		directSampleStride = 1
		directSampleIndex = 0L
		hasLivePrev = false
		hasLiveRawRef = false
		prevLiveTSec = 0.0
	}

	/**
	 * Overrides per-slot IMU and acceleration capability flags (primarily for direct-sample tests
	 * simulating mixed 6-DoF optical + IMU topologies).
	 */
	@Synchronized
	fun setSlotImuFlags(isImu: BooleanArray, hasAcceleration: BooleanArray) {
		val nImu = min(isImu.size, MAX_SLOTS)
		val nAcc = min(hasAcceleration.size, MAX_SLOTS)
		for (k in 0 until nImu) {
			slotIsImuFlags[k] = isImu[k]
			slotAllowMountingFlags[k] = isImu[k]
		}
		for (k in 0 until nAcc) slotHasAccelFlags[k] = slotIsImuFlags[k] && hasAcceleration[k]
	}

	private fun beginCaptureLocked() {
		releaseCaptureFrames()
		capBuf.ensureAllocated()
		armsResetModes.fill(ArmsResetModes.BACK)
		slotIsImuFlags.fill(true)
		slotHasAccelFlags.fill(true)
		slotAllowMountingFlags.fill(true)
		pendingMountingOutcome = null
		lastMountOutcomeForMerge = null
		lastCanonicalStrapWarmStart = null
		lastCanonicalStrapGamma = null
		lastRawSlotForCanonical = IntArray(MAX_SLOTS) { it }
		polaritySnapshot = makeEmptyPolaritySnapshot(MAX_SLOTS)
		lastProposal = null
		lastError = null
		startNs = 0L
		liveHeadTurnFrames = 0
		liveSquatBendFrames = 0
		captureState = CaptureState.CAPTURING
	}

	@Synchronized
	fun startCapture() {
		beginCaptureLocked()
	}

	@Synchronized
	fun cancelCapture() {
		releaseCaptureFrames()
		slotIsImuFlags.fill(true)
		slotHasAccelFlags.fill(true)
		slotAllowMountingFlags.fill(true)
		armsResetModes.fill(ArmsResetModes.BACK)
		pendingMountingOutcome = null
		lastMountOutcomeForMerge = null
		lastCanonicalStrapWarmStart = null
		lastCanonicalStrapGamma = null
		lastRawSlotForCanonical = IntArray(MAX_SLOTS) { it }
		polaritySnapshot = makeEmptyPolaritySnapshot(MAX_SLOTS)
		lastProposal = null
		captureState = CaptureState.IDLE
		lastError = null
		startNs = 0L
	}

	@Synchronized
	fun onTrackingPausedOrHmdOutage() {
		if (captureState == CaptureState.CAPTURING) {
			captureHelper.clearTickTiming()
			hasLivePrev = false
		}
	}

	@JvmOverloads
	@Synchronized
	fun captureTickFromSkeleton(skeleton: HumanSkeleton, nowNs: Long = System.nanoTime()) {
		if (captureState != CaptureState.CAPTURING) return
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
		val hip = skeleton.hipTracker ?: skeleton.waistTracker ?: return
		val waist = skeleton.waistTracker ?: hip
		val chest = skeleton.chestTracker ?: skeleton.upperChestTracker ?: return
		val lTh = skeleton.leftUpperLegTracker ?: return
		val rTh = skeleton.rightUpperLegTracker ?: return
		val lSh = skeleton.leftLowerLegTracker ?: return
		val rSh = skeleton.rightLowerLegTracker ?: return

		// 11-slot canonical packing with 6T WAIST+CHEST pelvis fallback (slot 0 = hip ?: waist)
		scratchTrackers[0] = skeleton.hipTracker ?: skeleton.waistTracker
		scratchTrackers[1] = if (skeleton.hipTracker != null) skeleton.waistTracker else null
		scratchTrackers[2] = skeleton.chestTracker ?: skeleton.upperChestTracker
		scratchTrackers[3] = lTh
		scratchTrackers[4] = rTh
		scratchTrackers[5] = lSh
		scratchTrackers[6] = rSh
		scratchTrackers[7] = skeleton.leftUpperArmTracker
		scratchTrackers[8] = skeleton.rightUpperArmTracker
		scratchTrackers[9] = skeleton.leftFootTracker
		scratchTrackers[10] = skeleton.rightFootTracker

		if (!captureHelper.isTickReady200Hz(nowNs, scratchTrackers, MAX_SLOTS, head)) return

		captureHelper.resolveHands(skeleton, nowNs)
		val lHand = captureHelper.resolvedHandL
		val rHand = captureHelper.resolvedHandR
		captureHelper.recordTickTimestamps(scratchTrackers, MAX_SLOTS, head, lHand, rHand, nowNs)

		if (startNs == 0L) startNs = nowNs
		val tS = (nowNs - startNs) * 1e-9

		val qRawScratch = captureHelper.scratchQRaw
		val aRawScratch = captureHelper.scratchARaw
		val hmdPosScratch = captureHelper.scratchHmdPos3
		val hmdRotScratch = captureHelper.scratchHmdRot4

		var connMask = 0
		var freshMask = 0
		for (k in 0 until MAX_SLOTS) {
			val tr = scratchTrackers[k]
			if (tr != null && tr.status.sendData) {
				connMask = connMask or (1 shl k)
				armsResetModes[k] = tr.resetsHandler.armsResetMode
				val isOptical = IkDefaults.isExternal6DofOptical(tr)
				val isImuSlot = !isOptical && IkDefaults.isPhysicalBodyImuBase(tr)
				val hasImuAcc = isImuSlot && IkDefaults.isPhysicalImuWithAccel(tr)
				slotIsImuFlags[k] = isImuSlot
				slotHasAccelFlags[k] = hasImuAcc
				slotAllowMountingFlags[k] = tr.allowMounting && !isOptical
				val tickNs = tr.lastDataTickNs
				val maxAgeNs = if (isOptical) {
					STALE_IMU_NS
				} else {
					max(STALE_IMU_NS, (IkDefaults.hardPacketAgeMs(tr) * 1_000_000.0).toLong())
				}
				if (tickNs == 0L || (nowNs - tickNs) <= maxAgeNs) {
					freshMask = freshMask or (1 shl k)
				}
				val qr = tr.getRawRotation()
				qRawScratch[k * 4 + 0] = qr.x
				qRawScratch[k * 4 + 1] = qr.y
				qRawScratch[k * 4 + 2] = qr.z
				qRawScratch[k * 4 + 3] = qr.w
				if (hasImuAcc) {
					recordPolaritySnapshotSlot(polaritySnapshot, k, tr)
					val acc = tr.getRawAcceleration()
					aRawScratch[k * 3 + 0] = acc.x
					aRawScratch[k * 3 + 1] = acc.y
					aRawScratch[k * 3 + 2] = acc.z
				} else {
					aRawScratch[k * 3 + 0] = 0f
					aRawScratch[k * 3 + 1] = 0f
					aRawScratch[k * 3 + 2] = 0f
				}
				if (k < NUM_TRACKERS) {
					IkMath.quatToMat3(qr, liveCurRawMatsFlat, k * 9)
				}
			} else {
				qRawScratch[k * 4 + 0] = 0f
				qRawScratch[k * 4 + 1] = 0f
				qRawScratch[k * 4 + 2] = 0f
				qRawScratch[k * 4 + 3] = 1f
				aRawScratch[k * 3 + 0] = 0f
				aRawScratch[k * 3 + 1] = 0f
				aRawScratch[k * 3 + 2] = 0f
				if (k < NUM_TRACKERS) {
					val fb = when (k) {
						0 -> hip
						1 -> waist
						2 -> chest
						3 -> lTh
						4 -> rTh
						5 -> lSh
						6 -> rSh
						else -> null
					}
					if (fb != null && fb.status.sendData) {
						IkMath.quatToMat3(fb.getRawRotation(), liveCurRawMatsFlat, k * 9)
					} else {
						val o = k * 9
						liveCurRawMatsFlat.fill(0.0, o, o + 9)
						liveCurRawMatsFlat[o + 0] = 1.0
						liveCurRawMatsFlat[o + 4] = 1.0
						liveCurRawMatsFlat[o + 8] = 1.0
					}
				}
			}
		}

		hmdPosScratch[0] = ph.x
		hmdPosScratch[1] = ph.y
		hmdPosScratch[2] = ph.z
		hmdRotScratch[0] = qh.x
		hmdRotScratch[1] = qh.y
		hmdRotScratch[2] = qh.z
		hmdRotScratch[3] = qh.w
		IkMath.quatToMat3(qh, liveCurHmdMat, 0)

		val hmL = captureHelper.packHand(
			hand = lHand,
			isLeft = true,
			skeleton = skeleton,
			requireFinite = false,
			absentNeedReset = false,
		)
		val hmR = captureHelper.packHand(
			hand = rHand,
			isLeft = false,
			skeleton = skeleton,
			requireFinite = false,
			absentNeedReset = false,
		)

		if (capBuf.count >= MAX_FRAMES) {
			capBuf.compactHalfInPlace()
			captureHelper.doubleSampleInterval()
		}
		capBuf.appendFromHelper(tS, captureHelper, connMask, freshMask, hmL, hmR)
		updateLiveCounters(tS)
	}

	/**
	 * Full v2/v3 direct sample injection with raw IMU quaternions/accels (9-slot or 11-slot),
	 * tracker connectivity mask, optional upper-arm/foot trackers, and optional SteamVR hand
	 * controller telemetry.
	 */
	@Synchronized
	fun addDirectSampleV2(
		tS: Double,
		connectedMask: Int,
		phX: Double,
		phY: Double,
		phZ: Double,
		qH: Quaternion,
		qRaw9x4: FloatArray,
		aRaw9x3: FloatArray = FloatArray(NUM_TRACKERS * 3),
		freshMask: Int = connectedMask,
		hasHandL: Boolean = false,
		handPosL: DoubleArray = DoubleArray(3),
		qHandL: Quaternion = Quaternion.IDENTITY,
		handRawNeedResetL: Boolean = true,
		hasHandR: Boolean = false,
		handPosR: DoubleArray = DoubleArray(3),
		qHandR: Quaternion = Quaternion.IDENTITY,
		handRawNeedResetR: Boolean = true,
		armsMode: ArmsResetModes = ArmsResetModes.BACK,
		hasHandRotL: Boolean? = null,
		hasHandRotR: Boolean? = null,
	) {
		if (captureState != CaptureState.CAPTURING) {
			beginCaptureLocked()
		}
		val seq = directSampleIndex++
		if (directSampleStride > 1 && (seq and (directSampleStride - 1).toLong()) != 0L) return
		capBuf.ensureAllocated()
		if (capBuf.count >= MAX_FRAMES) {
			capBuf.compactHalfInPlace()
			directSampleStride = min(1024, directSampleStride shl 1)
			if ((seq and (directSampleStride - 1).toLong()) != 0L) return
		}

		val qRawScratch = captureHelper.scratchQRaw
		val aRawScratch = captureHelper.scratchARaw
		for (k in 0 until MAX_SLOTS) {
			val qo = k * 4
			qRawScratch[qo + 0] = 0f
			qRawScratch[qo + 1] = 0f
			qRawScratch[qo + 2] = 0f
			qRawScratch[qo + 3] = 1f
			val ao = k * 3
			aRawScratch[ao + 0] = 0f
			aRawScratch[ao + 1] = 0f
			aRawScratch[ao + 2] = 0f
		}
		val qCopy = min(qRaw9x4.size, MAX_SLOTS * 4)
		if (qCopy > 0) System.arraycopy(qRaw9x4, 0, qRawScratch, 0, qCopy)
		val aCopy = min(aRaw9x3.size, MAX_SLOTS * 3)
		if (aCopy > 0) System.arraycopy(aRaw9x3, 0, aRawScratch, 0, aCopy)

		for (k in 0 until MAX_SLOTS) {
			if ((connectedMask and (1 shl k)) != 0) {
				armsResetModes[k] = armsMode
				if (k < NUM_TRACKERS) {
					val o = k * 4
					IkMath.quatToMat3(
						qRawScratch[o + 0].toDouble(),
						qRawScratch[o + 1].toDouble(),
						qRawScratch[o + 2].toDouble(),
						qRawScratch[o + 3].toDouble(),
						liveCurRawMatsFlat,
						k * 9,
					)
				}
			} else if (k < NUM_TRACKERS) {
				val mOff = k * 9
				liveCurRawMatsFlat.fill(0.0, mOff, mOff + 9)
				liveCurRawMatsFlat[mOff + 0] = 1.0
				liveCurRawMatsFlat[mOff + 4] = 1.0
				liveCurRawMatsFlat[mOff + 8] = 1.0
			}
		}
		IkMath.quatToMat3(qH, liveCurHmdMat, 0)

		val hmdPosScratch = captureHelper.scratchHmdPos3
		val hmdRotScratch = captureHelper.scratchHmdRot4
		val handPosLScratch = captureHelper.scratchHandPosL3
		val handRotLScratch = captureHelper.scratchHandRotL4
		val handPosRScratch = captureHelper.scratchHandPosR3
		val handRotRScratch = captureHelper.scratchHandRotR4
		hmdPosScratch[0] = phX.toFloat()
		hmdPosScratch[1] = phY.toFloat()
		hmdPosScratch[2] = phZ.toFloat()
		hmdRotScratch[0] = qH.x
		hmdRotScratch[1] = qH.y
		hmdRotScratch[2] = qH.z
		hmdRotScratch[3] = qH.w
		val effHasHandRotL = hasHandL && (hasHandRotL ?: isNonIdentityQuat(qHandL))
		val effHasHandRotR = hasHandR && (hasHandRotR ?: isNonIdentityQuat(qHandR))
		if (hasHandL) {
			handPosLScratch[0] = handPosL[0].toFloat()
			handPosLScratch[1] = handPosL[1].toFloat()
			handPosLScratch[2] = handPosL[2].toFloat()
			if (effHasHandRotL) {
				handRotLScratch[0] = qHandL.x
				handRotLScratch[1] = qHandL.y
				handRotLScratch[2] = qHandL.z
				handRotLScratch[3] = qHandL.w
			} else {
				handRotLScratch[0] = 0f
				handRotLScratch[1] = 0f
				handRotLScratch[2] = 0f
				handRotLScratch[3] = 1f
			}
		} else {
			handPosLScratch.fill(0f)
			handRotLScratch[0] = 0f
			handRotLScratch[1] = 0f
			handRotLScratch[2] = 0f
			handRotLScratch[3] = 1f
		}
		if (hasHandR) {
			handPosRScratch[0] = handPosR[0].toFloat()
			handPosRScratch[1] = handPosR[1].toFloat()
			handPosRScratch[2] = handPosR[2].toFloat()
			if (effHasHandRotR) {
				handRotRScratch[0] = qHandR.x
				handRotRScratch[1] = qHandR.y
				handRotRScratch[2] = qHandR.z
				handRotRScratch[3] = qHandR.w
			} else {
				handRotRScratch[0] = 0f
				handRotRScratch[1] = 0f
				handRotRScratch[2] = 0f
				handRotRScratch[3] = 1f
			}
		} else {
			handPosRScratch.fill(0f)
			handRotRScratch[0] = 0f
			handRotRScratch[1] = 0f
			handRotRScratch[2] = 0f
			handRotRScratch[3] = 1f
		}

		capBuf.appendBitmask(
			tS,
			connectedMask,
			freshMask,
			captureHelper.scratchHmdPos3,
			captureHelper.scratchHmdRot4,
			qRawScratch,
			aRawScratch,
			hasHandL,
			captureHelper.scratchHandPosL3,
			effHasHandRotL,
			captureHelper.scratchHandRotL4,
			handRawNeedResetL,
			hasHandR,
			captureHelper.scratchHandPosR3,
			effHasHandRotR,
			captureHelper.scratchHandRotR4,
			handRawNeedResetR,
		)
		updateLiveCounters(tS)
	}

	private fun updateLiveCounters(tS: Double) {
		if (!hasLivePrev) {
			System.arraycopy(liveCurRawMatsFlat, 0, livePrevRawMatsFlat, 0, 81)
			System.arraycopy(liveCurHmdMat, 0, livePrevHmdMat, 0, 9)
			prevLiveTSec = tS
			hasLivePrev = true
			return
		}
		val dt = max(tS - prevLiveTSec, 1e-3)
		val wh = IkMath.angSpeedDegFlat(livePrevHmdMat, 0, liveCurHmdMat, 0, dt)
		val wc = IkMath.angSpeedDegFlat(livePrevRawMatsFlat, 2 * 9, liveCurRawMatsFlat, 2 * 9, dt)
		val whip = IkMath.angSpeedDegFlat(livePrevRawMatsFlat, 0, liveCurRawMatsFlat, 0, dt)
		val wlth = IkMath.angSpeedDegFlat(livePrevRawMatsFlat, 3 * 9, liveCurRawMatsFlat, 3 * 9, dt)
		val wrth = IkMath.angSpeedDegFlat(livePrevRawMatsFlat, 4 * 9, liveCurRawMatsFlat, 4 * 9, dt)

		if (!hasLiveRawRef && max(wh, max(wc, max(whip, max(wlth, wrth)))) < 15.0) {
			System.arraycopy(liveCurRawMatsFlat, 0, liveRawRefMatsFlat, 0, 81)
			hasLiveRawRef = true
		}

		val refArr = if (hasLiveRawRef) liveRawRefMatsFlat else null
		val upChest = IkMath.cosTiltRelativeFlat(liveCurRawMatsFlat, 2 * 9, refArr, 2 * 9)
		val upHip = IkMath.cosTiltRelativeFlat(liveCurRawMatsFlat, 0 * 9, refArr, 0 * 9)
		val upLTh = IkMath.cosTiltRelativeFlat(liveCurRawMatsFlat, 3 * 9, refArr, 3 * 9)
		val upRTh = IkMath.cosTiltRelativeFlat(liveCurRawMatsFlat, 4 * 9, refArr, 4 * 9)
		val upLSh = IkMath.cosTiltRelativeFlat(liveCurRawMatsFlat, 5 * 9, refArr, 5 * 9)
		val upRSh = IkMath.cosTiltRelativeFlat(liveCurRawMatsFlat, 6 * 9, refArr, 6 * 9)

		val upright = (upChest > 0.92 && upLTh > 0.92 && upRTh > 0.92)
		if (upright && wh > 25.0 && wc < 15.0 && whip < 12.0) {
			liveHeadTurnFrames++
		}
		val bentOrSquat = (upChest < 0.94 || upLTh < 0.94 || upRTh < 0.94) &&
			(upHip > -0.25 && upLSh > 0.45 && upRSh > 0.45)
		if (bentOrSquat) {
			liveSquatBendFrames++
		}

		System.arraycopy(liveCurRawMatsFlat, 0, livePrevRawMatsFlat, 0, 81)
		System.arraycopy(liveCurHmdMat, 0, livePrevHmdMat, 0, 9)
		prevLiveTSec = tS
	}

	private fun captureDurationSec(): Double {
		val n = capBuf.count
		val t = capBuf.tSec
		return if (t != null && n >= 2) (t[n - 1] - t[0]) else 0.0
	}

	private fun detachCaptureInputBox(
		armsCopy: Array<ArmsResetModes>,
		imuFlagsCopy: BooleanArray,
		hasAccFlagsCopy: BooleanArray,
		priorO24Copy: IntArray? = null,
		priorQuarCopy: BooleanArray? = null,
	): Array<UnifiedCalibrationSolver.CaptureInput?>? {
		val nFrames = capBuf.count
		val bufKSlots = capBuf.kSlots
		val tSec = capBuf.tSec
		val hmdPosArr = capBuf.hmdPos
		val hmdRotArr = capBuf.hmdRot
		val connMaskArr = capBuf.connMask
		val freshMaskArr = capBuf.freshMask
		val qRawArr = capBuf.qRaw
		val aRawArr = capBuf.aRaw
		val hasHandLArr = capBuf.hasHandL
		val hasHandRotLArr = capBuf.hasHandRotL
		val handPosLArr = capBuf.handPosL
		val handRotLArr = capBuf.handRotL
		val handNeedRstLArr = capBuf.handNeedResetL
		val hasHandRArr = capBuf.hasHandR
		val hasHandRotRArr = capBuf.hasHandRotR
		val handPosRArr = capBuf.handPosR
		val handRotRArr = capBuf.handRotR
		val handNeedRstRArr = capBuf.handNeedResetR
		releaseCaptureFrames()
		if (tSec == null ||
			hmdPosArr == null ||
			hmdRotArr == null ||
			connMaskArr == null ||
			freshMaskArr == null ||
			qRawArr == null ||
			aRawArr == null ||
			hasHandLArr == null ||
			hasHandRotLArr == null ||
			handPosLArr == null ||
			handRotLArr == null ||
			handNeedRstLArr == null ||
			hasHandRArr == null ||
			hasHandRotRArr == null ||
			handPosRArr == null ||
			handRotRArr == null ||
			handNeedRstRArr == null
		) {
			return null
		}
		return arrayOf(
			UnifiedCalibrationSolver.CaptureInput(
				nFrames = nFrames,
				kSlots = bufKSlots,
				tSec = tSec,
				hmdPos = hmdPosArr,
				hmdRot = hmdRotArr,
				connMask = connMaskArr,
				freshMask = freshMaskArr,
				connPerSlot = null,
				freshPerSlot = null,
				qRaw = qRawArr,
				aRaw = aRawArr,
				hasHandL = hasHandLArr,
				handPosL = handPosLArr,
				hasHandRotL = hasHandRotLArr,
				handRotL = handRotLArr,
				handNeedResetL = handNeedRstLArr,
				hasHandR = hasHandRArr,
				handPosR = handPosRArr,
				hasHandRotR = hasHandRotRArr,
				handRotR = handRotRArr,
				handNeedResetR = handNeedRstRArr,
				armsResetModes = armsCopy,
				slotMapping = null,
				isImu = imuFlagsCopy,
				hasAcceleration = hasAccFlagsCopy,
				priorPolarityO24Idx = priorO24Copy,
				priorPolarityQuarantined = priorQuarCopy,
			),
		)
	}

	private fun takeCaptureInput(
		box: Array<UnifiedCalibrationSolver.CaptureInput?>,
	): UnifiedCalibrationSolver.CaptureInput {
		val ci = box[0]!!
		box[0] = null
		return ci
	}

	@JvmOverloads
	@Synchronized
	fun stopAndSolve(
		hpm: HumanPoseManager,
		yFloorM: Double = 0.0,
		uNomPriors: Array<DoubleArray>? = null,
		usingLearnedU: Boolean = false,
		blindUnassignedMode: Boolean = false,
		priorValidMask: Int = 0,
		priorRRightOldQ4: DoubleArray? = null,
		priorHasMnt: BooleanArray? = null,
		priorPolarityO24Idx: IntArray? = null,
		priorPolarityQuarantined: BooleanArray? = null,
		polarityBindingSnapshot: PolarityBindingSnapshot? = null,
	): CalibrationProposal {
		if (captureState != CaptureState.CAPTURING) {
			lastProposal?.let { return it }
			return failedProposal(lastError ?: "Proportions capture is not active.")
		}
		pendingMountingOutcome = null
		val nFrames = capBuf.count
		val totalDurS = captureDurationSec()
		if (nFrames < 8 || totalDurS < 0.25) {
			return failSolve(
				"Not enough frames captured ($nFrames). Record at least 1 second of motion.",
			)
		}

		val armsCopy = armsResetModes.copyOf()
		val imuFlagsCopy = slotIsImuFlags.copyOf()
		val hasAccFlagsCopy = slotHasAccelFlags.copyOf()
		val mountableFlagsCopy = BooleanArray(MAX_SLOTS) { k -> slotIsImuFlags[k] && slotAllowMountingFlags[k] }
		val headUsedCount = liveHeadTurnFrames
		val squatUsedCount = liveSquatBendFrames
		val polSnap = polaritySnapshot
		val curT11 = ContinuousMountingCalibrator.getSkeletonTrackers11(hpm.skeleton)
		revalidatePolaritySnapshotInPlace(polSnap, curT11)
		val hasSnap = polSnap.trackers.any { it != null }
		val priorO24Copy = if (hasSnap) polSnap.priorO24IkMath.copyOf() else null
		val priorQuarCopy = if (hasSnap) polSnap.priorConfirmedQuar.copyOf() else null
		val snapOut = if (hasSnap) polSnap else null
		polaritySnapshot = makeEmptyPolaritySnapshot(MAX_SLOTS)

		// Detach capture arrays into a single releasable box and immediately clear capBuf so no
		// duplicate array references remain pinned on this stack frame during UnifiedCalibrationSolver.solve().
		val inputBox = detachCaptureInputBox(armsCopy, imuFlagsCopy, hasAccFlagsCopy, priorO24Copy, priorQuarCopy)
			?: return failSolve(
				"Not enough frames captured ($nFrames). Record at least 1 second of motion.",
			)

		return solveFromCaptureInputBox(
			nFrames = nFrames,
			totalDurS = totalDurS,
			inputBox = inputBox,
			hpm = hpm,
			yFloorM = yFloorM,
			uNomPriors = uNomPriors,
			usingLearnedU = usingLearnedU,
			liveHeadTurnCount = headUsedCount,
			liveSquatBendCount = squatUsedCount,
			runAssignedSwaps = true,
			blindUnassignedMode = blindUnassignedMode,
			slotMapping = null,
			slotMountableFlags = mountableFlagsCopy,
			priorValidMask = priorValidMask,
			priorRRightOldQ4 = priorRRightOldQ4,
			priorHasMnt = priorHasMnt,
			polarityBindingSnapshot = snapOut,
		)
	}

	@Synchronized
	internal fun solveFromCanonicalArrays(
		nFrames: Int,
		tSec: DoubleArray,
		hmdPosArr: FloatArray,
		hmdRotArr: FloatArray,
		connMaskArr: IntArray?,
		freshMaskArr: IntArray?,
		qRawArr: FloatArray,
		aRawArr: FloatArray,
		hasHandLArr: BooleanArray,
		hasHandRotLArr: BooleanArray,
		handPosLArr: FloatArray,
		handRotLArr: FloatArray,
		handNeedRstLArr: BooleanArray,
		hasHandRArr: BooleanArray,
		hasHandRotRArr: BooleanArray,
		handPosRArr: FloatArray,
		handRotRArr: FloatArray,
		handNeedRstRArr: BooleanArray,
		armsCopy: Array<ArmsResetModes>,
		hpm: HumanPoseManager,
		yFloorM: Double = 0.0,
		uNomPriors: Array<DoubleArray>? = null,
		usingLearnedU: Boolean = false,
		liveHeadTurnCount: Int = liveHeadTurnFrames,
		liveSquatBendCount: Int = liveSquatBendFrames,
		runAssignedSwaps: Boolean = true,
		kSlots: Int = NUM_TRACKERS,
		connPerSlot: BooleanArray? = null,
		freshPerSlot: BooleanArray? = null,
		slotMapping: IntArray? = null,
		isImuFlags: BooleanArray? = null,
		hasAccelerationFlags: BooleanArray? = null,
		blindUnassignedMode: Boolean = false,
		priorValidMask: Int = 0,
		priorRRightOldQ4: DoubleArray? = null,
		priorHasMnt: BooleanArray? = null,
		priorPolarityO24Idx: IntArray? = null,
		priorPolarityQuarantined: BooleanArray? = null,
		polarityBindingSnapshot: PolarityBindingSnapshot? = null,
	): CalibrationProposal {
		val totalDurS = if (nFrames >= 2) (tSec[nFrames - 1] - tSec[0]) else 0.0
		if (nFrames < 8 || totalDurS < 0.25) {
			return failSolve(
				"Not enough frames captured ($nFrames). Record at least 1 second of motion.",
			)
		}
		val inputBox = arrayOf<UnifiedCalibrationSolver.CaptureInput?>(
			UnifiedCalibrationSolver.CaptureInput(
				nFrames = nFrames,
				kSlots = kSlots,
				tSec = tSec,
				hmdPos = hmdPosArr,
				hmdRot = hmdRotArr,
				connMask = connMaskArr,
				freshMask = freshMaskArr,
				connPerSlot = connPerSlot,
				freshPerSlot = freshPerSlot,
				qRaw = qRawArr,
				aRaw = aRawArr,
				hasHandL = hasHandLArr,
				handPosL = handPosLArr,
				hasHandRotL = hasHandRotLArr,
				handRotL = handRotLArr,
				handNeedResetL = handNeedRstLArr,
				hasHandR = hasHandRArr,
				handPosR = handPosRArr,
				hasHandRotR = hasHandRotRArr,
				handRotR = handRotRArr,
				handNeedResetR = handNeedRstRArr,
				armsResetModes = armsCopy,
				slotMapping = slotMapping,
				isImu = isImuFlags,
				hasAcceleration = hasAccelerationFlags,
				priorPolarityO24Idx = priorPolarityO24Idx,
				priorPolarityQuarantined = priorPolarityQuarantined,
			),
		)
		return solveFromCaptureInputBox(
			nFrames = nFrames,
			totalDurS = totalDurS,
			inputBox = inputBox,
			hpm = hpm,
			yFloorM = yFloorM,
			uNomPriors = uNomPriors,
			usingLearnedU = usingLearnedU,
			liveHeadTurnCount = liveHeadTurnCount,
			liveSquatBendCount = liveSquatBendCount,
			runAssignedSwaps = runAssignedSwaps,
			blindUnassignedMode = blindUnassignedMode,
			slotMapping = slotMapping,
			slotMountableFlags = isImuFlags,
			priorValidMask = priorValidMask,
			priorRRightOldQ4 = priorRRightOldQ4,
			priorHasMnt = priorHasMnt,
			polarityBindingSnapshot = polarityBindingSnapshot,
		)
	}

	private fun solveFromCaptureInputBox(
		nFrames: Int,
		totalDurS: Double,
		inputBox: Array<UnifiedCalibrationSolver.CaptureInput?>,
		hpm: HumanPoseManager,
		yFloorM: Double,
		uNomPriors: Array<DoubleArray>?,
		usingLearnedU: Boolean,
		liveHeadTurnCount: Int,
		liveSquatBendCount: Int,
		runAssignedSwaps: Boolean,
		blindUnassignedMode: Boolean,
		slotMapping: IntArray?,
		slotMountableFlags: BooleanArray?,
		priorValidMask: Int = 0,
		priorRRightOldQ4: DoubleArray? = null,
		priorHasMnt: BooleanArray? = null,
		polarityBindingSnapshot: PolarityBindingSnapshot? = null,
	): CalibrationProposal {
		pendingMountingOutcome = null
		liveHeadTurnFrames = liveHeadTurnCount
		liveSquatBendFrames = liveSquatBendCount
		if (nFrames < 8 || totalDurS < 0.25) {
			inputBox[0] = null
			return failSolve(
				"Not enough frames captured ($nFrames). Record at least 1 second of motion.",
			)
		}

		var solvedCleanly = false
		try {
			val detBefore = detectStatus(hpm)
			val curHeadShift = hpm.getOffset(SkeletonConfigOffsets.HEAD).toDouble()
			val curNeck = hpm.getOffset(SkeletonConfigOffsets.NECK).toDouble()
			val curUch = hpm.getOffset(SkeletonConfigOffsets.UPPER_CHEST).toDouble()
			val curCh = hpm.getOffset(SkeletonConfigOffsets.CHEST).toDouble()
			val curWaist = hpm.getOffset(SkeletonConfigOffsets.WAIST).toDouble()
			val curHip = hpm.getOffset(SkeletonConfigOffsets.HIP).toDouble()
			val curUleg = hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG).toDouble()
			val curLleg = hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG).toDouble()
			val curHipsW = hpm.getOffset(SkeletonConfigOffsets.HIPS_WIDTH).toDouble()
			val curShWidth = hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_WIDTH).toDouble()
			val curShDist = hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_DISTANCE).toDouble()
			val curUarm = hpm.getOffset(SkeletonConfigOffsets.UPPER_ARM).toDouble()
			val curLarm = hpm.getOffset(SkeletonConfigOffsets.LOWER_ARM).toDouble()
			val handOffsetY = hpm.getOffset(SkeletonConfigOffsets.HAND_Y).toDouble()
			val handOffsetZ = hpm.getOffset(SkeletonConfigOffsets.HAND_Z).toDouble()

			val initBones = DoubleArray(UnifiedCalibrationSolver.NUM_BONES)
			initBones[UnifiedCalibrationSolver.BONE_HEAD] = curHeadShift
			initBones[UnifiedCalibrationSolver.BONE_NECK] = curNeck
			initBones[UnifiedCalibrationSolver.BONE_UPPER_CHEST] = curUch
			initBones[UnifiedCalibrationSolver.BONE_CHEST] = curCh
			initBones[UnifiedCalibrationSolver.BONE_WAIST] = curWaist
			initBones[UnifiedCalibrationSolver.BONE_HIP] = curHip
			initBones[UnifiedCalibrationSolver.BONE_UPPER_LEG] = curUleg
			initBones[UnifiedCalibrationSolver.BONE_LOWER_LEG] = curLleg
			initBones[UnifiedCalibrationSolver.BONE_HIPS_WIDTH] = curHipsW
			initBones[UnifiedCalibrationSolver.BONE_SHOULDERS_WIDTH] = curShWidth
			initBones[UnifiedCalibrationSolver.BONE_SHOULDERS_DISTANCE] = curShDist
			initBones[UnifiedCalibrationSolver.BONE_UPPER_ARM] = curUarm
			initBones[UnifiedCalibrationSolver.BONE_LOWER_ARM] = curLarm

			val solveConfig = UnifiedCalibrationSolver.SolveConfig(
				fixedBoneLengths = false,
				initialBoneLengthsM = initBones,
				priorStatus = detBefore.status,
				yFloorHintM = yFloorM,
				uNomPriors = uNomPriors,
				usingLearnedU = usingLearnedU,
				enableO24PolarityCheck = true,
				enableRoleVerification = runAssignedSwaps,
				blindUnassignedMode = blindUnassignedMode,
				enableDriftSplines = true,
				computeStrapWarmStart = true,
				handOffsetY = handOffsetY,
				handOffsetZ = handOffsetZ,
			)

			val effPriorMask = if (priorValidMask != 0) {
				priorValidMask
			} else if (usingLearnedU && uNomPriors != null) {
				ContinuousMountingCalibrator.computePriorValidMask(uNomPriors)
			} else {
				0
			}
			val (res, fitReport) = UnifiedCalibrationSolver.solveWithStrapFit(
				input = takeCaptureInput(inputBox),
				config = solveConfig,
				priorUInBnew = if (effPriorMask != 0) uNomPriors else null,
				priorValidMask = effPriorMask,
				priorRRightOldQ4 = priorRRightOldQ4,
				priorHasMnt = priorHasMnt,
			)
			if (!res.solved) {
				solvedCleanly = true
				return failSolve(res.message)
			}

			val b = res.boneLengthsM
			val solvedHeadShift = b[UnifiedCalibrationSolver.BONE_HEAD]
			val solvedNeck = b[UnifiedCalibrationSolver.BONE_NECK]
			val solvedUch = b[UnifiedCalibrationSolver.BONE_UPPER_CHEST]
			val solvedCh = b[UnifiedCalibrationSolver.BONE_CHEST]
			val solvedWaist = b[UnifiedCalibrationSolver.BONE_WAIST]
			val solvedHip = b[UnifiedCalibrationSolver.BONE_HIP]
			val solvedUleg = b[UnifiedCalibrationSolver.BONE_UPPER_LEG]
			val solvedLleg = b[UnifiedCalibrationSolver.BONE_LOWER_LEG]
			val solvedHipsW = b[UnifiedCalibrationSolver.BONE_HIPS_WIDTH]
			val solvedShWidth = b[UnifiedCalibrationSolver.BONE_SHOULDERS_WIDTH]
			val solvedShDist = b[UnifiedCalibrationSolver.BONE_SHOULDERS_DISTANCE]
			val solvedUarm = b[UnifiedCalibrationSolver.BONE_UPPER_ARM]
			val solvedLarm = b[UnifiedCalibrationSolver.BONE_LOWER_ARM]

			val proposedMap = LinkedHashMap<SkeletonConfigOffsets, Float>(13)
			proposedMap[SkeletonConfigOffsets.HEAD] = solvedHeadShift.toFloat()
			proposedMap[SkeletonConfigOffsets.NECK] = solvedNeck.toFloat()
			proposedMap[SkeletonConfigOffsets.UPPER_CHEST] = solvedUch.toFloat()
			proposedMap[SkeletonConfigOffsets.CHEST] = solvedCh.toFloat()
			proposedMap[SkeletonConfigOffsets.WAIST] = solvedWaist.toFloat()
			proposedMap[SkeletonConfigOffsets.HIP] = solvedHip.toFloat()
			proposedMap[SkeletonConfigOffsets.UPPER_LEG] = solvedUleg.toFloat()
			proposedMap[SkeletonConfigOffsets.LOWER_LEG] = solvedLleg.toFloat()
			proposedMap[SkeletonConfigOffsets.HIPS_WIDTH] = solvedHipsW.toFloat()

			val diffs = ArrayList<OffsetDiff>(13)
			diffs.add(makeDiff("headShift", curHeadShift, solvedHeadShift))
			diffs.add(makeDiff("neckLength", curNeck, solvedNeck))
			diffs.add(makeDiff("upperChestLength", curUch, solvedUch))
			diffs.add(makeDiff("chestLength", curCh, solvedCh))
			diffs.add(makeDiff("waistLength", curWaist, solvedWaist))
			diffs.add(makeDiff("hipLength", curHip, solvedHip))
			diffs.add(makeDiff("upperLegLength", curUleg, solvedUleg))
			diffs.add(makeDiff("lowerLegLength", curLleg, solvedLleg))
			diffs.add(makeDiff("hipsWidth", curHipsW, solvedHipsW))
			if (res.armsSolved) {
				proposedMap[SkeletonConfigOffsets.UPPER_ARM] = solvedUarm.toFloat()
				proposedMap[SkeletonConfigOffsets.LOWER_ARM] = solvedLarm.toFloat()
				proposedMap[SkeletonConfigOffsets.SHOULDERS_DISTANCE] = solvedShDist.toFloat()
				diffs.add(makeDiff("upperArmLength", curUarm, solvedUarm))
				diffs.add(makeDiff("lowerArmLength", curLarm, solvedLarm))
				diffs.add(makeDiff("shouldersDistance", curShDist, solvedShDist))
				if (!UnifiedCalibrationSolver.isCustomCalibratedShouldersWidth(detBefore.status, curShWidth) &&
					abs(solvedShWidth - curShWidth) > 1e-4
				) {
					proposedMap[SkeletonConfigOffsets.SHOULDERS_WIDTH] = solvedShWidth.toFloat()
					diffs.add(makeDiff("shouldersWidth", curShWidth, solvedShWidth))
				}
			}

			var appliedCount = 0
			var totalCount = 0
			val skippedParts = ArrayList<String>(MAX_SLOTS)
			for (k in 0 until MAX_SLOTS) {
				if (res.connected[k]) {
					val rawSlot = res.rawSlotForCanonical.getOrElse(k) { k }
					val isMountable = if (slotMountableFlags != null && rawSlot in slotMountableFlags.indices) {
						slotMountableFlags[rawSlot]
					} else {
						true
					}
					if (!isMountable) continue
					totalCount++
					if (res.mountConfident[k]) {
						appliedCount++
					} else {
						skippedParts.add(BODY_PARTS_11[k])
					}
				}
			}
			val mountingAvailable = appliedCount > 0
			val mountingSummary = if (skippedParts.isEmpty()) {
				"Unified SysID mounting $appliedCount/$totalCount"
			} else {
				"Unified SysID mounting $appliedCount/$totalCount (weak: ${skippedParts.joinToString(", ")})"
			}

			val footOutcomes = LinkedHashMap<TrackerPosition, ContinuousMountingCalibrator.FootMountOutcome>(2)
			if (res.connected[UnifiedCalibrationSolver.SLOT_L_FOOT]) {
				val k = UnifiedCalibrationSolver.SLOT_L_FOOT
				footOutcomes[TrackerPosition.LEFT_FOOT] = ContinuousMountingCalibrator.FootMountOutcome(
					qRawStand = res.qRawStandEff[k],
					phiRad = -res.alphaRad[k],
					endDriftRad = res.endDriftRad[k],
					confident = res.mountConfident[k],
				)
			}
			if (res.connected[UnifiedCalibrationSolver.SLOT_R_FOOT]) {
				val k = UnifiedCalibrationSolver.SLOT_R_FOOT
				footOutcomes[TrackerPosition.RIGHT_FOOT] = ContinuousMountingCalibrator.FootMountOutcome(
					qRawStand = res.qRawStandEff[k],
					phiRad = -res.alphaRad[k],
					endDriftRad = res.endDriftRad[k],
					confident = res.mountConfident[k],
				)
			}

			val polarityDiagnostics = res.accelPolarityFaults.map { f ->
				AccelPolarityDiagnostic(
					slot = f.slot,
					bodyPart = BODY_PARTS_11.getOrElse(f.slot) { "SLOT_${f.slot}" },
					o24Index = f.o24Index,
					label = f.label,
					votes = f.votes,
					r2 = f.r2,
					vertCorr = f.vertCorr,
				)
			}
			val rawSlotMapCopy = IntArray(ContinuousMountingCalibrator.MAX_SLOTS) { c ->
				val origRaw = res.rawSlotForCanonical.getOrElse(c) { -1 }
				if (slotMapping != null) {
					if (origRaw in slotMapping.indices) slotMapping[origRaw] else -1
				} else {
					origRaw
				}
			}

			val mountResult = ContinuousMountingCalibrator.MountingResult(
				appliedCount = appliedCount,
				totalCount = totalCount,
				skippedParts = skippedParts,
				mermaidRefined = res.mermaidRefined,
				summary = mountingSummary,
			)
			val mountOutcome = ContinuousMountingCalibrator.SolveOutcome(
				valid = mountingAvailable,
				standLocked = res.standLocked,
				qRawStand = Array(NUM_TRACKERS) { res.qRawStandEff[it] },
				hmdYawStandRad = res.worldYawStandRad,
				phiRad = DoubleArray(NUM_TRACKERS) { -res.alphaRad[it] },
				peakTiltDeg = DoubleArray(NUM_TRACKERS) { res.peakTiltDeg[it] },
				planarity = DoubleArray(NUM_TRACKERS) { res.planarity[it] },
				confident = BooleanArray(NUM_TRACKERS) { res.mountConfident[it] },
				connected = BooleanArray(NUM_TRACKERS) { res.connected[it] },
				mermaidRefined = res.mermaidRefined,
				mermaidDeltaDeg = DoubleArray(NUM_TRACKERS) { res.mermaidDeltaDeg[it] },
				walkFwdSamples = res.walkFwdSamples,
				result = mountResult,
				solvedStrapWarmStart = res.strapWarmStart,
				solvedStrapGamma = res.strapGamma.copyOf(IkDefaults.TOTAL_EDGE_SLOTS),
				endDriftRad = DoubleArray(NUM_TRACKERS) { res.endDriftRad[it] },
				footOutcomes = if (footOutcomes.isNotEmpty()) footOutcomes else null,
				accelPolarityQuarantinedMask = res.accelPolarityQuarantinedMask,
				mountSigmaDeg = DoubleArray(NUM_TRACKERS) { res.mountSigmaDeg[it] },
				mountGamma = DoubleArray(NUM_TRACKERS) { res.mountGamma[it] },
				swapCandidates = res.swapCandidates,
				verifiedRoleSlots = res.predictedSlots.toList(),
				accelPolarityFaults = polarityDiagnostics,
				rawSlotForCanonical = rawSlotMapCopy,
				stanceDyRad = DoubleArray(NUM_TRACKERS) { res.stanceDyRad[it] },
				strapFitStatus = fitReport.statusCode.copyOf(),
				strapVerifiedMask = fitReport.verifiedMask,
				strapShiftedMask = fitReport.shiftedMask,
				strapFitReport = fitReport,
				accelPolarityO24Idx = res.accelPolarityO24Idx.copyOf(MAX_SLOTS),
				accelPolarityFaultMask = res.accelPolarityFaultMask,
				accelPolarityEvaluatedMask = res.accelPolarityEvaluatedMask,
				polarityBindingSnapshot = polarityBindingSnapshot,
			)

			val boneGammaMap = LinkedHashMap<String, Double>(UnifiedCalibrationSolver.NUM_BONES)
			val boneSigmaCmMap = LinkedHashMap<String, Double>(UnifiedCalibrationSolver.NUM_BONES)
			for (j in 0 until UnifiedCalibrationSolver.NUM_BONES) {
				boneGammaMap[BONE_KEYS_13[j]] = res.boneGamma[j]
				boneSigmaCmMap[BONE_KEYS_13[j]] = res.boneSigmaM[j] * 100.0
			}
			val mountGammaMap = LinkedHashMap<String, Double>(totalCount)
			val mountSigmaDegMap = LinkedHashMap<String, Double>(totalCount)
			for (k in 0 until MAX_SLOTS) {
				if (res.connected[k]) {
					mountGammaMap[BODY_PARTS_11[k]] = res.mountGamma[k]
					mountSigmaDegMap[BODY_PARTS_11[k]] = res.mountSigmaDeg[k]
				}
			}

			val eyeHeightCm = res.eyeHeightM * 100.0
			val estimatedFullHeightCm = res.estimatedFullHeightM * 100.0
			val hmdHeightCm = if (res.floorMismatchDetected) {
				eyeHeightCm
			} else {
				(res.hmdStandYM - yFloorM) * 100.0
			}
			val headUsed = if (res.headTurnFrames > 0) res.headTurnFrames else liveHeadTurnCount
			val squatUsed = if (res.squatBendFrames > 0) res.squatBendFrames else liveSquatBendCount

			val summaryMsg = buildString {
				append("Unified SysID solved from $nFrames frames (iters=${res.lmIterations}, branch=${res.floorBranch}")
				append(", headTurns=$headUsed, squats/bends=$squatUsed")
				if (mountingAvailable) append(", mounting=$appliedCount/$totalCount")
				if (res.armsSolved) {
					append(", arms=${"%.1f".format(solvedUarm * 100.0)}/${"%.1f".format(solvedLarm * 100.0)} cm")
				}
				append(", llGamma=${"%.2f".format(res.boneGamma[UnifiedCalibrationSolver.BONE_LOWER_LEG])})")
			}

			val prop = CalibrationProposal(
				ok = true,
				message = summaryMsg,
				hmdHeightCm = hmdHeightCm,
				eyeHeightCm = eyeHeightCm,
				estimatedFullHeightCm = estimatedFullHeightCm,
				footSlideOldCm = res.footSlideOldCm,
				footSlideNewCm = res.footSlideNewCm,
				headTurnFrames = headUsed,
				squatBendFrames = squatUsed,
				mountingAvailable = mountingAvailable,
				mountingAppliedCount = appliedCount,
				mountingTotalCount = totalCount,
				mountingSkippedParts = skippedParts,
				mountingMermaidRefined = res.mermaidRefined,
				mountingSummary = mountingSummary,
				armsSolved = res.armsSolved,
				armFrames = res.armFrames,
				armSphereRmsCm = res.armRmsCm,
				armSummary = res.armSummary,
				floorMismatchDetected = res.floorMismatchDetected,
				estimatedFloorOffsetCm = res.rawFloorOffsetM * 100.0,
				diffs = diffs,
				proposedMeters = proposedMap,
				solvedStrapWarmStart = res.strapWarmStart,
				solvedStrapGamma = res.strapGamma.copyOf(IkDefaults.TOTAL_EDGE_SLOTS),
				swapCandidates = res.swapCandidates,
				swapSnrLr = res.swapSnrLr,
				swapLrConfident = res.swapLrConfident,
				boneGamma = boneGammaMap,
				boneSigmaCm = boneSigmaCmMap,
				rawFloorOffsetM = res.rawFloorOffsetM,
				yFloorM = res.yFloorM,
				yFloorSigmaCm = res.yFloorSigmaM * 100.0,
				accelPolarityFaults = polarityDiagnostics,
				mountGamma = mountGammaMap,
				mountSigmaDeg = mountSigmaDegMap,
				verifiedRoleSlots = res.predictedSlots.toList(),
				swapDetected = res.swapCandidates.isNotEmpty(),
				swapCount = res.swapCandidates.size,
				defaultApplySwaps = BlindTrackerAutoId.defaultApplySwapsForCandidates(
					candidates = res.swapCandidates,
					snrLr = res.swapSnrLr,
					hasUnassigned = false,
				),
				accelPolarityQuarantinedMask = res.accelPolarityQuarantinedMask,
				strapVerifiedMask = fitReport.verifiedMask,
				strapShiftedMask = fitReport.shiftedMask,
				strapFitReport = fitReport,
				accelPolarityO24Idx = res.accelPolarityO24Idx.copyOf(MAX_SLOTS),
				accelPolarityFaultMask = res.accelPolarityFaultMask,
				accelPolarityEvaluatedMask = res.accelPolarityEvaluatedMask,
				polarityBindingSnapshot = polarityBindingSnapshot,
			)

			pendingMountingOutcome = mountOutcome
			lastMountOutcomeForMerge = mountOutcome
			lastCanonicalStrapWarmStart = res.strapWarmStart
			lastCanonicalStrapGamma = res.strapGamma.copyOf(IkDefaults.TOTAL_EDGE_SLOTS)
			lastRawSlotForCanonical = rawSlotMapCopy
			lastProposal = prop
			captureState = CaptureState.SOLVED
			lastError = null
			solvedCleanly = true
			return prop
		} finally {
			inputBox[0] = null
			if (!solvedCleanly) {
				if (captureState == CaptureState.CAPTURING) {
					captureState = CaptureState.IDLE
				}
				lastError = lastError ?: "Proportions calibration failed unexpectedly."
				lastProposal = null
				pendingMountingOutcome = null
				lastMountOutcomeForMerge = null
				lastCanonicalStrapWarmStart = null
				lastCanonicalStrapGamma = null
				lastRawSlotForCanonical = IntArray(MAX_SLOTS) { it }
			}
			releaseCaptureFrames()
			slotIsImuFlags.fill(true)
			slotHasAccelFlags.fill(true)
			slotAllowMountingFlags.fill(true)
			armsResetModes.fill(ArmsResetModes.BACK)
			startNs = 0L
		}
	}

	@Synchronized
	@JvmOverloads
	fun getLastSolvedStrapWarmStart(
		rolesSwappedToCanonical: Boolean = false,
	): Map<String, DoubleArray>? {
		val rawWarmStart = pendingMountingOutcome?.solvedStrapWarmStart
			?: lastCanonicalStrapWarmStart
			?: lastProposal?.solvedStrapWarmStart
			?: return null
		if (rolesSwappedToCanonical) return rawWarmStart
		val rawMap = pendingMountingOutcome?.rawSlotForCanonical ?: lastRawSlotForCanonical
		return ContinuousMountingCalibrator.filterStrapWarmStartForUnswapped(rawWarmStart, rawMap)
	}

	@Synchronized
	fun getLastSolvedStrapGamma(): DoubleArray? {
		val gam = pendingMountingOutcome?.solvedStrapGamma
			?: lastCanonicalStrapGamma
			?: lastProposal?.solvedStrapGamma
			?: return null
		return gam.copyOf()
	}

	@Synchronized
	fun getLastRawSlotForCanonical(): IntArray {
		val rawMap = pendingMountingOutcome?.rawSlotForCanonical ?: lastRawSlotForCanonical
		return rawMap.copyOf()
	}

	@Synchronized
	fun getLastAccelPolarityQuarantinedMask(): Int = pendingMountingOutcome?.accelPolarityQuarantinedMask
		?: lastProposal?.accelPolarityQuarantinedMask
		?: 0

	@Synchronized
	fun getLastPolarityBindingSnapshot(): PolarityBindingSnapshot? = pendingMountingOutcome?.polarityBindingSnapshot
		?: lastProposal?.polarityBindingSnapshot

	@Volatile
	var lastAppliedRolesSwapped: Boolean = false
		private set

	@Synchronized
	fun getLastMountingOutcomeForMerge(): ContinuousMountingCalibrator.SolveOutcome? = lastMountOutcomeForMerge

	@Synchronized
	fun applyLastProposal(hpm: HumanPoseManager): Boolean = applyLastProposalInternal(
		hpm,
		hpm.skeleton,
		applyMounting = true,
		rolesSwappedToCanonical = false,
		applySwaps = false,
	)

	@JvmOverloads
	@Synchronized
	fun applyLastProposal(
		skeleton: HumanSkeleton,
		applyMounting: Boolean = true,
		rolesSwappedToCanonical: Boolean = false,
		applySwaps: Boolean = false,
	): Boolean = applyLastProposalInternal(
		skeleton.humanPoseManager,
		skeleton,
		applyMounting = applyMounting,
		rolesSwappedToCanonical = rolesSwappedToCanonical,
		applySwaps = applySwaps,
	)

	private fun applyLastProposalInternal(
		hpm: HumanPoseManager,
		skeleton: HumanSkeleton?,
		applyMounting: Boolean,
		rolesSwappedToCanonical: Boolean,
		applySwaps: Boolean,
	): Boolean {
		val prop = lastProposal ?: return false
		if (!prop.ok || prop.proposedMeters.isEmpty()) return false
		for ((key, value) in prop.proposedMeters) {
			hpm.setOffset(key, value)
		}
		hpm.updateNodeOffsetsInSkeleton()

		val srv = hpm.server
		if (srv != null && prop.eyeHeightCm > 40.0) {
			val skelCfg = srv.configManager.vrConfig.skeleton
			skelCfg.hmdHeight = (prop.eyeHeightCm / 100.0).toFloat()
			skelCfg.floorHeight = 0f
		}
		if (VRServer.instanceInitialized) {
			hpm.saveConfig()
			srv?.configManager?.saveConfig()
		}

		val mntOutcome = pendingMountingOutcome
		pendingMountingOutcome = null
		val rawMap = mntOutcome?.rawSlotForCanonical ?: lastRawSlotForCanonical
		var effectiveRolesSwapped = rolesSwappedToCanonical
		var updatedProp = prop
		if (applySwaps && !effectiveRolesSwapped && skeleton != null && prop.swapCandidates.isNotEmpty()) {
			if (ContinuousMountingCalibrator.applyCanonicalRolePermutationToSkeleton(skeleton, rawMap)) {
				effectiveRolesSwapped = true
				lastRawSlotForCanonical = IntArray(MAX_SLOTS) { it }
				updatedProp = prop.copy(
					swapCandidates = emptyList(),
					swapDetected = false,
					swapCount = 0,
					defaultApplySwaps = false,
				)
				lastProposal = updatedProp
			}
		}
		lastAppliedRolesSwapped = effectiveRolesSwapped
		if (!effectiveRolesSwapped && updatedProp.solvedStrapWarmStart != null) {
			val filteredWs = ContinuousMountingCalibrator.filterStrapWarmStartForUnswapped(
				updatedProp.solvedStrapWarmStart,
				rawMap,
			)
			if (filteredWs !== updatedProp.solvedStrapWarmStart) {
				lastProposal = updatedProp.copy(solvedStrapWarmStart = filteredWs)
			}
		}
		if (skeleton != null) {
			if (applyMounting && mntOutcome != null && mntOutcome.valid) {
				ContinuousMountingCalibrator.applyOutcomeToSkeleton(
					outcome = mntOutcome,
					skeleton = skeleton,
					resetSource = "PhysicsProportionsV2",
					rolesSwappedToCanonical = effectiveRolesSwapped,
				)
			} else {
				if (!skeleton.localizer.getEnabled()) {
					skeleton.legTweaks.resetFloorLevel()
				}
				skeleton.legTweaks.resetBuffer()
				skeleton.localizer.reset()
			}
		}

		captureState = CaptureState.IDLE
		return true
	}

	@Synchronized
	fun snapshot(hpm: HumanPoseManager): CalibratorSnapshot {
		val det = detectStatus(hpm)
		val nF = capBuf.count
		val tSec = capBuf.tSec
		val elapsed = if (tSec != null && nF >= 2) tSec[nF - 1] - tSec[0] else 0.0
		val ready = captureState == CaptureState.CAPTURING &&
			nF >= 150 &&
			elapsed >= 5.0 &&
			(liveSquatBendFrames >= 25 || liveHeadTurnFrames >= 20)
		return CalibratorSnapshot(
			status = det.status.name,
			captureState = captureState.name,
			maxDiffRawCm = det.maxDiffRawCm,
			maxDiffScaledCm = det.maxDiffScaledCm,
			currentHeightCm = det.currentHeightCm,
			eyeHeightCm = det.currentHeightCm,
			estimatedFullHeightCm = det.currentHeightCm / EYE_HEIGHT_TO_FULL_RATIO,
			elapsedSec = elapsed,
			frameCount = nF,
			headTurnFrames = liveHeadTurnFrames,
			squatBendFrames = liveSquatBendFrames,
			readyToSolve = ready,
			proposal = lastProposal,
			errorMessage = lastError,
		)
	}

	private fun failedProposal(reason: String, headUsed: Int = liveHeadTurnFrames): CalibrationProposal = CalibrationProposal(
		ok = false,
		message = reason,
		hmdHeightCm = 0.0,
		eyeHeightCm = 0.0,
		estimatedFullHeightCm = 0.0,
		footSlideOldCm = 0.0,
		footSlideNewCm = 0.0,
		headTurnFrames = headUsed,
		squatBendFrames = liveSquatBendFrames,
		mountingAvailable = false,
		mountingAppliedCount = 0,
		mountingTotalCount = 0,
		mountingSkippedParts = emptyList(),
		mountingMermaidRefined = false,
		mountingSummary = "",
		armsSolved = false,
		armFrames = 0,
		armSphereRmsCm = 0.0,
		armSummary = "",
		floorMismatchDetected = false,
		estimatedFloorOffsetCm = 0.0,
		diffs = emptyList(),
		proposedMeters = emptyMap(),
	)

	private fun failSolve(reason: String, headUsed: Int = liveHeadTurnFrames): CalibrationProposal {
		captureState = CaptureState.ERROR
		lastError = reason
		lastProposal = null
		pendingMountingOutcome = null
		lastMountOutcomeForMerge = null
		lastCanonicalStrapWarmStart = null
		lastCanonicalStrapGamma = null
		lastRawSlotForCanonical = IntArray(MAX_SLOTS) { it }
		releaseCaptureFrames()
		return failedProposal(reason, headUsed)
	}

	private fun makeDiff(key: String, oldM: Double, newM: Double): OffsetDiff = OffsetDiff(
		key = key,
		oldCm = oldM * 100.0,
		proposedCm = newM * 100.0,
		deltaCm = (newM - oldM) * 100.0,
	)
}

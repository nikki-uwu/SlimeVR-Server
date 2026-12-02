package dev.slimevr.tracking.processor.ik

import com.fasterxml.jackson.annotation.JsonProperty
import dev.slimevr.VRServer
import dev.slimevr.filtering.TrackerFilters
import dev.slimevr.tracking.processor.Bone
import dev.slimevr.tracking.processor.BoneType
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.skeleton.HighRateRecorder
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import io.eiren.util.logging.LogManager
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import java.nio.ByteBuffer
import java.nio.file.Path
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.PI
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Unified coordinator for all Phase 4 Pure-Kotlin IK & Heading Recovery modules:
 *  - [IkHeadingConfigManager] (atomic sibling `ik_heading_config.yml`)
 *  - [OnlineTrackerPositionEstimator] (Track 1 SVF4 + 8-edge Cholesky + GREEN/READY)
 *  - [AutoHeadingRecovery] (Track 2b `FusSafe_Kotlin` on `Thread.MIN_PRIORITY` daemon)
 *  - [HighDisturbanceTrackerFilter] (loose high-disturbance tracker filter)
 *  - [AnalyticalSmoothSpine] (closed-form zero-weight smooth-spine IK)
 *  - [HmdRecenterGuard] (playspace recenter auto-yaw-shift & HMD tracking-loss guard)
 *  - [PhysicsProportionsCalibrator] (detector + Better AutoBone Gauss-Newton solver)
 *  - [SessionShiftDetector], [LiveSwapMonitor], and [FirstTimeSetupCalibrator]
 *
 * Publishes an immutable 4 Hz `@Volatile` [IkStatusSnapshot] for [IkSidebandServer]
 * with ZERO locks and ZERO allocations on the 200+ Hz `VRServer` hot loop.
 */
class IkHeadingManager(
	val skeleton: HumanSkeleton,
	configPath: Path = defaultConfigPath(skeleton),
	private val startBackgroundWorker: Boolean = (skeleton.humanPoseManager.server != null),
) {
	data class ConfigView(
		val autoHeadingEnabled: Boolean,
		val strapAdaptationEnabled: Boolean,
		val rigidSpineIkEnabled: Boolean,
		val spineIkMode: String,
		val warmStartStraps: Boolean,
		val proportionsPromptDismissed: Boolean,
		val lowImpactScheduling: Boolean,
		val poseDisagreementGuardEnabled: Boolean = true,
		val onlineMountingEnabled: Boolean = true,
		val seatedDriftEnabled: Boolean = true,
		val backgroundReferenceEstimatorEnabled: Boolean = true,
	)

	data class SeatedDriftView(
		val enabled: Boolean,
		val seatedPostureActive: Boolean,
		val activeSeatedCount: Int,
		val estDriftDpm: DoubleArray,
		val appliedSeatedDeg: DoubleArray,
		val learnedAxisCount: IntArray,
		val bPcbNormDpm: DoubleArray,
		val bWalkDpm: DoubleArray,
	)

	data class SessionShiftView(
		val shiftDetected: Boolean,
		val dismissed: Boolean,
		val evaluated: Boolean,
		val maxShiftDeg: Double,
		val dominantCue: String,
		val activeElapsedS: Double,
		val thresholdDeg: Double,
	)

	data class LiveSwapView(
		val active: Boolean,
		val dismissed: Boolean,
		val message: String?,
		val primaryLabel: String?,
		val roleA: Int,
		val roleB: Int,
		val snrLr: Double,
		val wSignedCm: Double,
		val treeGapScore: Double,
		val candidates: List<SwapCandidate>,
	)

	data class UnassignedMappingView(
		val trackerId: Int,
		val trackerName: String,
		val predictedRole: String,
		val predictedRoleIndex: Int,
		val bodyPart: String,
		val boneTier: String,
		val confident: Boolean,
		val assigned: Boolean,
	)

	data class SetupSummaryView(
		val ok: Boolean,
		val message: String,
		val eyeHeightCm: Double,
		val estimatedFullHeightCm: Double,
		val footSlideOldCm: Double,
		val footSlideNewCm: Double,
		val mountingAppliedCount: Int,
		val mountingTotalCount: Int,
		val mountingSummary: String,
		val strapWarmStartReadyCount: Int,
		val strapWarmStartTotalCount: Int,
		val armsSolved: Boolean,
		val armSummary: String,
		val floorMismatchDetected: Boolean,
		val estimatedFloorOffsetCm: Double,
		val unassignedDetectedCount: Int,
		val unassignedMappings: List<UnassignedMappingView>,
		val swapDetected: Boolean,
		val snrLr: Double,
		val lrConfident: Boolean,
		val defaultApplySwaps: Boolean,
		val swapCandidates: List<SwapCandidate>,
		val diffs: List<PhysicsProportionsCalibrator.OffsetDiff>,
	)

	data class FirstTimeSetupView(
		val state: String,
		val connectedImuCount: Int,
		val assignedImuCount: Int,
		val unassignedImuCount: Int,
		val elapsedSec: Double,
		val frameCount: Int,
		val headTurnFrames: Int,
		val squatBendFrames: Int,
		val standLocked: Boolean,
		val readyToSolve: Boolean,
		val errorMessage: String?,
		val summary: SetupSummaryView?,
	)

	data class OnlineMountingView(
		val enabled: Boolean,
		val active: Boolean,
		val acceptedSec: Double,
		val maxOffsetDeg: Double,
		val offsetsDeg: FloatArray,
	)

	data class HighDisturbanceTrackerFilterView(
		val enabled: Boolean,
		val active: Boolean,
		val minW: Double,
		val dampedCount: Int,
		val dampedNode: String?,
	)

	data class RigidSpineView(
		val enabled: Boolean,
		val active: Boolean,
		val mode: String,
		val pausedForAutoBone: Boolean,
		val lastStepMs: Double,
		val fsHz: Double,
		val latestDeltasDeg: DoubleArray,
	)

	data class RecorderView(
		val recording: Boolean,
		val elapsedSec: Double,
		val framesWritten: Long,
		val lastFileName: String?,
	)

	data class ProportionsView(
		val status: String,
		val shouldPrompt: Boolean,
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
		val proposal: PhysicsProportionsCalibrator.CalibrationProposal?,
		val errorMessage: String?,
	)

	data class TrackerVisualView(
		val bodyPart: String,
		val boneType: String,
		val connected: Boolean,
		val learned: Boolean,
		val localOffsetMeters: DoubleArray,
		val worldPos: DoubleArray,
		val worldRot: DoubleArray,
		val pcbLocalRot: DoubleArray,
		val appliedYawDeg: Double,
	)

	data class IkStatusSnapshot(
		val schemaVersion: Int,
		val serverVersion: String,
		val timestampMs: Long,
		val config: ConfigView,
		val autoHeading: AutoHeadingRecovery.HeadingSnapshot,
		@get:JsonProperty("strapSelfId")
		@field:JsonProperty("strapSelfId")
		val trackerPositionEstimator: OnlineTrackerPositionEstimator.StrapSnapshot,
		val rigidSpineIk: RigidSpineView,
		@get:JsonProperty("poseDisagreementGuard")
		@field:JsonProperty("poseDisagreementGuard")
		val highDisturbanceFilter: HighDisturbanceTrackerFilterView,
		val proportions: ProportionsView,
		val recorder: RecorderView,
		val mounting: ContinuousMountingCalibrator.MountingSnapshot,
		val onlineMounting: OnlineMountingView,
		val trackerVisuals: List<TrackerVisualView>,
		val seatedDrift: SeatedDriftView,
		val sessionShift: SessionShiftView,
		val liveSwap: LiveSwapView,
		val firstTimeSetup: FirstTimeSetupView,
		val backgroundReference: BackgroundReferenceEstimator.BackgroundReferenceSnapshot,
		val filteringWarning: Boolean,
	)

	companion object {
		private const val SNAPSHOT_INTERVAL_NS = 250_000_000L // 4 Hz
		private const val RAD_TO_DEG = 180.0 / PI
		private val FILTER_NODE_LABELS = arrayOf(
			"HIP",
			"WAIST",
			"CHEST",
			"L_THIGH",
			"R_THIGH",
			"L_SHIN",
			"R_SHIN",
			"L_UA",
			"R_UA",
		)

		private fun defaultConfigPath(skeleton: HumanSkeleton): Path {
			val srv = skeleton.humanPoseManager.server
			return if (srv != null) {
				IkHeadingConfigManager.resolveSiblingPath(srv.configManager.configPath)
			} else {
				java.nio.file.Paths.get(
					System.getProperty("java.io.tmpdir"),
					"slimevr_headless_ik_heading_${System.nanoTime()}.yml",
				)
			}
		}
	}

	val configManager = IkHeadingConfigManager(configPath)
	val trackerAccelPolarityMonitor = TrackerAccelPolarityMonitor()
	val trackerPositionEstimator = OnlineTrackerPositionEstimator()
	val autoHeading = AutoHeadingRecovery(trackerPositionEstimator)
	val highDisturbanceFilter = HighDisturbanceTrackerFilter()
	val analyticalSpine = AnalyticalSmoothSpine(
		skeleton,
		autoHeadingProvider = { autoHeading },
		disturbanceFilterProvider = { highDisturbanceFilter },
	)
	val hmdRecenterGuard = HmdRecenterGuard()
	val proportions = PhysicsProportionsCalibrator()
	val mounting = ContinuousMountingCalibrator()
	val onlineMounting = OnlineMountingEstimator()
	val sessionShiftDetector = SessionShiftDetector()
	val liveSwapMonitor = LiveSwapMonitor()
	val firstTimeSetup = FirstTimeSetupCalibrator()
	val backgroundReferenceEstimator = BackgroundReferenceEstimator(startBackgroundWorker = startBackgroundWorker)

	@Volatile
	var spineIkMode: String = IkDefaults.SPINE_MODE_ANALYTICAL
		private set

	@Volatile
	private var mountingResetGen: Int = 0

	@Volatile
	private var strapResetGen: Int = 0

	@Volatile
	private var liveSwapDismissed: Boolean = false
	private var hmdGuardResetClean: Boolean = true
	private var pausedByAutoBone: Boolean = false
	private var pausedByMounting: Boolean = false
	private var lastSnapshotNs: Long = 0L
	private var prevPreUpdateNs: Long = 0L
	private var emaTickDtNs: Long = 0L
	private var preUpdateTickSamples: Int = 0
	private var lastSwapDispatchNs: Long = 0L
	private var swapSeenSchedGen: Int = -1
	private val swapEvalInFlight = AtomicBoolean(false)
	private val deltasScratch = FloatArray(IkDefaults.SPINE_OUT_DIM)
	private val u6Scratch = DoubleArray(6)
	private val bodyTrackersScratch = ArrayList<Tracker>(16)
	private val persistExecutor = Executors.newSingleThreadExecutor { r ->
		Thread(r, "IkConfigPersist").apply {
			isDaemon = true
			priority = Thread.MIN_PRIORITY
		}
	}
	private val swapEvalExecutor: ExecutorService? = if (startBackgroundWorker) {
		Executors.newSingleThreadExecutor { r ->
			Thread(r, "IkSwapMonitor").apply {
				isDaemon = true
				priority = Thread.MIN_PRIORITY
			}
		}
	} else {
		null
	}

	init {
		val cfg = configManager.load()
		trackerPositionEstimator.setNominalPriorsFromSkeleton(skeleton)
		backgroundReferenceEstimator.setBoneOffsetsFromSkeleton(skeleton)
		trackerPositionEstimator.setPersistCallback { offsetsMap ->
			persistOffsetsMapAsync(
				offsetsMap,
				"[OnlineTrackerPositionEstimator] All active edges GREEN - persisted warm-start offsets to ik_heading_config.yml",
			)
		}
		if (cfg.warmStartStraps && cfg.savedStrapOffsets.isNotEmpty()) {
			val nLoaded = trackerPositionEstimator.loadWarmStartPerEdgeGuarded(cfg.savedStrapOffsets)
			if (nLoaded > 0) {
				LogManager.info("[OnlineTrackerPositionEstimator] Loaded $nLoaded warm-start strap edges from ik_heading_config.yml")
			} else {
				LogManager.warning("[OnlineTrackerPositionEstimator] Discarding corrupted warm-start strap offsets from ik_heading_config.yml")
				configManager.update {
					it.savedStrapOffsets.clear()
					it.savedStrapTimestampMs = 0L
				}
			}
		}
		trackerPositionEstimator.captureCurrentMountRotFix(skeleton)
		onlineMounting.setPersistCallback { offsetsArr ->
			val listCopy = ArrayList<Double>(offsetsArr.size)
			for (v in offsetsArr) listCopy.add(v)
			val savedAtMs = System.currentTimeMillis()
			val gen = mountingResetGen
			try {
				persistExecutor.execute {
					if (mountingResetGen != gen) return@execute
					configManager.update { cfg ->
						if (mountingResetGen != gen) return@update
						cfg.savedMountingOffsetsDeg = listCopy
						cfg.savedMountingTimestampMs = savedAtMs
					}
					LogManager.info("[OnlineMountingEstimator] Persisted learned mounting offsets to ik_heading_config.yml")
				}
			} catch (_: RejectedExecutionException) {
				// Shutdown already in progress; ignore late persistence request cleanly.
			}
		}
		if (cfg.savedMountingOffsetsDeg.isNotEmpty()) {
			val okMount = onlineMounting.loadSavedOffsetsDeg(cfg.savedMountingOffsetsDeg)
			if (okMount) {
				LogManager.info("[OnlineMountingEstimator] Loaded saved mounting offsets from ik_heading_config.yml")
			} else {
				LogManager.warning("[OnlineMountingEstimator] Discarding corrupted saved mounting offsets from ik_heading_config.yml")
				configManager.update {
					it.savedMountingOffsetsDeg.clear()
					it.savedMountingTimestampMs = 0L
				}
			}
		}
		applyConfigToModules(cfg)
		if (startBackgroundWorker) {
			autoHeading.startWorker()
			if (backgroundReferenceEstimator.enabled) {
				backgroundReferenceEstimator.startWorker()
			}
		}
	}

	@Volatile
	var latestSnapshot: IkStatusSnapshot = buildSnapshot()
		private set

	private fun persistOffsetsMapAsync(offsetsMap: Map<String, List<Double>>, logMsg: String) {
		val snapshotCopy = LinkedHashMap<String, List<Double>>(offsetsMap.size)
		for ((k, v) in offsetsMap) {
			snapshotCopy[k] = v.toList()
		}
		val savedAtMs = System.currentTimeMillis()
		val gen = strapResetGen
		try {
			persistExecutor.execute {
				if (strapResetGen != gen) return@execute
				configManager.update {
					if (strapResetGen != gen) return@update
					it.savedStrapOffsets = snapshotCopy
					it.savedStrapTimestampMs = savedAtMs
				}
				LogManager.info(logMsg)
			}
		} catch (_: RejectedExecutionException) {
			// Shutdown already in progress; ignore late persistence request cleanly.
		}
	}

	private fun persistWarmStartOffsetsAsync() {
		val offsetsMap = trackerPositionEstimator.exportOffsetsMap()
		if (!IkHeadingConfigManager.isValidSavedStrapOffsets(offsetsMap)) return
		persistOffsetsMapAsync(
			offsetsMap,
			"[OnlineTrackerPositionEstimator] Persisted warm-start strap offsets to ik_heading_config.yml",
		)
	}

	fun applyConfigToModules(cfg: IkHeadingConfig) {
		IkThreadSchedulerHook.setLowImpactEnabled(cfg.lowImpactScheduling)
		if (autoHeading.enabled != cfg.autoHeadingEnabled) {
			autoHeading.setEnabledState(cfg.autoHeadingEnabled)
		}
		autoHeading.setSeatedDriftEnabledState(cfg.seatedDriftEnabled)
		autoHeading.seatedLyingDrift.torsoSafetyFenceEnabled = cfg.seatedTorsoFenceEnabled
		trackerPositionEstimator.enabled = cfg.strapAdaptationEnabled
		spineIkMode = IkHeadingConfig.sanitizeSpineMode(cfg.spineIkMode)
		analyticalSpine.enabled = cfg.rigidSpineIkEnabled
		highDisturbanceFilter.enabled = cfg.poseDisagreementGuardEnabled
		onlineMounting.enabled = cfg.onlineMountingEnabled
		val bgEffectiveEnabled = cfg.backgroundReferenceEstimatorEnabled &&
			(cfg.autoHeadingEnabled || cfg.strapAdaptationEnabled || cfg.onlineMountingEnabled)
		backgroundReferenceEstimator.setEnabledState(bgEffectiveEnabled)
		if (!bgEffectiveEnabled) {
			autoHeading.clearBackgroundDelta()
			trackerPositionEstimator.clearBackgroundState()
			onlineMounting.clearBackgroundState()
		}
	}

	/**
	 * Suppress stock StayAligned ONLY when AutoHeading is truly operational (enabled, not paused,
	 * weights loaded, and all required 9 IMUs + 6-DoF HEAD tracker present).
	 */
	fun shouldPauseStockStayAligned(): Boolean = autoHeading.isOperational(skeleton)

	/**
	 * Zero-allocation per-slot ownership check: true iff SHARK AutoHeading actively owns [tracker].
	 * Non-SHARK trackers (feet, forearms, shoulders, neck, separate upper chest when chest is live,
	 * IMU hands, inactive upper arms, and external 6-DoF optical trackers) return false so stock
	 * StayAligned continues aligning them cleanly without conflict.
	 */
	fun isTrackerControlledByShark(tracker: Tracker?): Boolean {
		if (tracker == null || !tracker.status.sendData || !shouldPauseStockStayAligned()) return false
		return isTrackerControlledBySharkOperational(tracker)
	}

	internal fun isTrackerControlledBySharkOperational(tracker: Tracker): Boolean {
		if (!tracker.status.sendData) return false
		if (IkDefaults.isExternal6DofOptical(tracker)) return false
		if (tracker === skeleton.hipTracker ||
			tracker === skeleton.waistTracker ||
			tracker === skeleton.chestTracker ||
			tracker === skeleton.leftUpperLegTracker ||
			tracker === skeleton.rightUpperLegTracker ||
			tracker === skeleton.leftLowerLegTracker ||
			tracker === skeleton.rightLowerLegTracker
		) {
			return true
		}
		val chestLive = skeleton.chestTracker != null && skeleton.chestTracker!!.status.sendData
		if (!chestLive && tracker === skeleton.upperChestTracker) return true
		if (tracker === skeleton.leftUpperArmTracker &&
			autoHeading.hasLeftArm &&
			!tracker.needReset
		) {
			return true
		}
		if (tracker === skeleton.rightUpperArmTracker &&
			autoHeading.hasRightArm &&
			!tracker.needReset
		) {
			return true
		}
		return false
	}

	/**
	 * Zero-allocation lookup of SHARK AutoHeading's currently applied downstream bone yaw (rad)
	 * for [tracker]'s canonical slot, or 0f if inactive or non-SHARK. Allows StayAligned on
	 * non-SHARK child/neighbor slots (feet, neck, separate upper chest) to see SHARK-corrected
	 * parent headings.
	 */
	fun getDownstreamYawRadForTracker(tracker: Tracker?): Float {
		if (tracker == null || !tracker.status.sendData || !autoHeading.isApplyingLive()) return 0f
		if (IkDefaults.isExternal6DofOptical(tracker)) return 0f
		val slot = when {
			tracker === skeleton.hipTracker -> IkDefaults.IMU_HIP

			tracker === skeleton.waistTracker -> {
				if (skeleton.hipTracker != null && skeleton.hipTracker!!.status.sendData) {
					IkDefaults.IMU_WAIST
				} else {
					IkDefaults.IMU_HIP
				}
			}

			tracker === skeleton.chestTracker -> IkDefaults.IMU_CHEST

			tracker === skeleton.upperChestTracker &&
				(skeleton.chestTracker == null || !skeleton.chestTracker!!.status.sendData) -> IkDefaults.IMU_CHEST

			tracker === skeleton.leftUpperLegTracker -> IkDefaults.IMU_L_THIGH

			tracker === skeleton.rightUpperLegTracker -> IkDefaults.IMU_R_THIGH

			tracker === skeleton.leftLowerLegTracker -> IkDefaults.IMU_L_SHIN

			tracker === skeleton.rightLowerLegTracker -> IkDefaults.IMU_R_SHIN

			tracker === skeleton.leftUpperArmTracker && autoHeading.hasLeftArm -> IkDefaults.IMU_L_UA

			tracker === skeleton.rightUpperArmTracker && autoHeading.hasRightArm -> IkDefaults.IMU_R_UA

			else -> -1
		}
		return if (slot >= 0) autoHeading.getAppliedYawRad(slot) else 0f
	}

	/**
	 * Pre-pose update called on the 200+ Hz `VRServer` loop BEFORE `updateTransforms()`:
	 * feeds pure pre-autoheading tracker state into Track 1 SVF4, Track 2b rolling buffers,
	 * seated/lying PCB drift estimation, session shift / live swap monitors, and setup capture.
	 */
	@JvmOverloads
	fun preUpdatePose(nowNs: Long = System.nanoTime()) {
		var tickDtS = 0.0
		if (prevPreUpdateNs != 0L) {
			val dtNs = nowNs - prevPreUpdateNs
			if (dtNs > 0L) {
				tickDtS = (dtNs * 1e-9).coerceIn(0.0, 0.25)
			}
			if (dtNs in 200_000L..250_000_000L) {
				emaTickDtNs = if (preUpdateTickSamples == 0) dtNs else ((emaTickDtNs * 15L + dtNs) ushr 4)
				if (preUpdateTickSamples < 2) preUpdateTickSamples++
			}
		}
		prevPreUpdateNs = nowNs

		if (skeleton.getPauseTracking()) {
			hmdRecenterGuard.reset()
			highDisturbanceFilter.reset()
			trackerAccelPolarityMonitor.onPauseTracking()
			autoHeading.setPausedForTrackingState(true)
			backgroundReferenceEstimator.setPausedForTrackingState(true)
			mounting.onTrackingPausedOrHmdOutage()
			return
		}
		if (autoHeading.pausedForTracking) {
			onUnpauseTracking()
		}
		val setupCapturing = firstTimeSetup.isCapturing
		val anyPrePoseEnabled = autoHeading.enabled ||
			trackerPositionEstimator.enabled ||
			highDisturbanceFilter.enabled ||
			onlineMounting.enabled
		if (anyPrePoseEnabled) {
			hmdGuardResetClean = false
			val wasStabilizing = hmdRecenterGuard.isStabilizing
			val bodyTrackers = fillBodyTrackersScratch()
			val recenterEv = hmdRecenterGuard.update(skeleton.headTracker, bodyTrackers, nowNs)
			if (recenterEv == HmdRecenterGuard.Event.RECENTER_SHIFT) {
				trackerAccelPolarityMonitor.onFullReset()
				trackerPositionEstimator.onYawReset(warmupS = HmdRecenterGuard.RETURN_DEBOUNCE_S)
				autoHeading.onPlayspaceYawShift()
				backgroundReferenceEstimator.onRecenterShift()
				sessionShiftDetector.onPlayspaceYawShift()
				highDisturbanceFilter.onYawOrRecenterReset()
				onlineMounting.onYawOrRecenterPause()
			} else if (recenterEv != HmdRecenterGuard.Event.NONE && !wasStabilizing) {
				trackerAccelPolarityMonitor.onPauseTracking()
				trackerPositionEstimator.onYawReset(warmupS = HmdRecenterGuard.RETURN_DEBOUNCE_S)
				highDisturbanceFilter.onYawOrRecenterReset()
				onlineMounting.onYawOrRecenterPause()
			} else if (hmdRecenterGuard.isStabilizing && !wasStabilizing) {
				trackerAccelPolarityMonitor.onPauseTracking()
				highDisturbanceFilter.onYawOrRecenterReset()
				onlineMounting.onYawOrRecenterPause()
			}
		} else {
			if (!hmdGuardResetClean) {
				hmdRecenterGuard.reset()
				autoHeading.onHmdStabilizing(false)
				backgroundReferenceEstimator.setHmdStabilizingState(false)
				hmdGuardResetClean = true
			}
			if (!mounting.isActive &&
				proportions.captureState != PhysicsProportionsCalibrator.CaptureState.CAPTURING &&
				!setupCapturing
			) {
				return
			}
		}

		val hmdStabilizing = hmdRecenterGuard.isStabilizing
		autoHeading.onHmdStabilizing(hmdStabilizing)
		backgroundReferenceEstimator.setHmdStabilizingState(hmdStabilizing)

		if (mounting.isActive) {
			val head = skeleton.headTracker
			val hmdLiveOk = head != null &&
				head.status.sendData &&
				head.hasPosition &&
				head.hasRotation &&
				(head.lastDataTickNs <= 0L || (nowNs - head.lastDataTickNs) * 1e-6 <= 100.0)
			if (!hmdStabilizing && hmdLiveOk) {
				mounting.tickFromSkeleton(skeleton, nowNs)
			} else {
				mounting.onTrackingPausedOrHmdOutage()
			}
		} else {
			if (anyPrePoseEnabled && !hmdStabilizing && !pausedByAutoBone && !pausedByMounting && !setupCapturing) {
				val polarityChangedMask = trackerAccelPolarityMonitor.updateFromSkeleton(skeleton, nowNs)
				if (polarityChangedMask != 0) {
					onAccelPolarityStateChanged(polarityChangedMask)
				}
			}
			if (autoHeading.enabled) {
				autoHeading.ingestPreHeadingFromSkeleton(skeleton, nowNs)
			}
			if (!hmdStabilizing) {
				val needSvf = autoHeading.enabled || trackerPositionEstimator.enabled
				if (needSvf) {
					trackerPositionEstimator.updateFromSkeleton(skeleton, nowNs)
				}
				if (onlineMounting.enabled && !pausedByAutoBone && !pausedByMounting && !setupCapturing) {
					onlineMounting.ingestFromSkeleton(
						skeleton = skeleton,
						nowNs = nowNs,
						autoHeading = autoHeading,
						disturbanceFilter = highDisturbanceFilter,
						trackerPositionEstimator = trackerPositionEstimator,
					)
				}
				if (backgroundReferenceEstimator.enabled && !pausedByAutoBone && !pausedByMounting && !setupCapturing) {
					backgroundReferenceEstimator.ingestFromSkeleton(
						skeleton = skeleton,
						nowNs = nowNs,
						hasCleanResetFlag = trackerPositionEstimator.hasCleanReset,
						hmdStabilizingFlag = hmdStabilizing,
					)
					val bgRes = backgroundReferenceEstimator.getLatestResult()
					if (bgRes.valid) {
						if (trackerPositionEstimator.enabled) {
							trackerPositionEstimator.applyBackgroundStrapEstimate(bgRes)
						}
						if (autoHeading.enabled && tickDtS > 0.0) {
							autoHeading.stepBackgroundHeadingFusion(
								bgRes = bgRes,
								nowSec = backgroundReferenceEstimator.getSimTimeSec(nowNs),
								dtS = tickDtS,
							)
						}
						if (onlineMounting.enabled && tickDtS > 0.0) {
							onlineMounting.applyBackgroundMountEstimate(bgRes, tickDtS, true)
						}
					}
				}
			}
			if (anyPrePoseEnabled && !pausedByAutoBone && !pausedByMounting && !setupCapturing) {
				val setupState = firstTimeSetup.captureState
				if (setupState != FirstTimeSetupCalibrator.SetupState.CAPTURING &&
					setupState != FirstTimeSetupCalibrator.SetupState.SOLVED
				) {
					sessionShiftDetector.ingestFromSkeleton(skeleton, nowNs, hmdRecenterGuard)
				}
				if (!hmdStabilizing) {
					liveSwapMonitor.ingestFromSkeleton(skeleton, nowNs)
					if (startBackgroundWorker &&
						!liveSwapDismissed &&
						liveSwapMonitor.motionSampleCount >= LiveSwapMonitor.DEFAULT_MIN_MOTION_FRAMES &&
						(lastSwapDispatchNs == 0L || (nowNs - lastSwapDispatchNs) >= 5_000_000_000L) &&
						swapEvalInFlight.compareAndSet(false, true)
					) {
						lastSwapDispatchNs = nowNs
						val evalS = nowNs * 1e-9
						val floorY = skeleton.legTweaks.floorLevel.toDouble()
						try {
							swapEvalExecutor?.execute {
								val curGen = IkThreadSchedulerHook.configGeneration.get()
								if (curGen != swapSeenSchedGen) {
									swapSeenSchedGen = curGen
									// Route periodic swap detection to EcoQoS / IDLE (-15) / SCHED_IDLE so VRServer
									// and games are never preempted by background evaluation slices.
									IkThreadSchedulerHook.applyToCurrentThread(IkThreadSchedulerHook.ThreadRole.BACKGROUND_SMOOTHER)
								}
								try {
									liveSwapMonitor.evaluateIfDue(evalS, yFloorM = floorY, paceEnabled = true)
								} catch (e: Exception) {
									LogManager.warning("[LiveSwapMonitor] Evaluation warning: ${e.message}")
								} finally {
									swapEvalInFlight.set(false)
								}
							} ?: swapEvalInFlight.set(false)
						} catch (_: RejectedExecutionException) {
							swapEvalInFlight.set(false)
						}
					}
				}
			}
		}
		if (proportions.captureState == PhysicsProportionsCalibrator.CaptureState.CAPTURING && !hmdStabilizing) {
			proportions.captureTickFromSkeleton(skeleton, nowNs)
		}
		if (setupCapturing && !hmdStabilizing) {
			firstTimeSetup.captureTickFromSkeleton(skeleton, nowNs)
		}
	}

	private fun onAccelPolarityStateChanged(changedMask: Int) {
		for (j in 0 until IkDefaults.NUM_IMUS) {
			if ((changedMask and (1 shl j)) == 0) continue
			trackerPositionEstimator.resetEdgesTouchingSlot(j)
			highDisturbanceFilter.clearSlotState(j)
		}
		trackerPositionEstimator.bumpMountEpochForPolarityFix()
		autoHeading.onMountingReset(yawResetIncluded = false)
		backgroundReferenceEstimator.onMountingReset(yawResetIncluded = false)
		liveSwapMonitor.reset()
		onlineMounting.onYawOrRecenterPause()
	}

	private fun addLivePhysicalBodyTracker(t: Tracker?) {
		if (t != null && t.status.sendData && !IkDefaults.isExternal6DofOptical(t)) {
			bodyTrackersScratch.add(t)
		}
	}

	private fun fillBodyTrackersScratch(): List<Tracker> {
		bodyTrackersScratch.clear()
		addLivePhysicalBodyTracker(skeleton.hipTracker)
		addLivePhysicalBodyTracker(skeleton.waistTracker)
		addLivePhysicalBodyTracker(skeleton.chestTracker)
		addLivePhysicalBodyTracker(skeleton.upperChestTracker)
		addLivePhysicalBodyTracker(skeleton.leftUpperLegTracker)
		addLivePhysicalBodyTracker(skeleton.rightUpperLegTracker)
		addLivePhysicalBodyTracker(skeleton.leftLowerLegTracker)
		addLivePhysicalBodyTracker(skeleton.rightLowerLegTracker)
		addLivePhysicalBodyTracker(skeleton.leftFootTracker)
		addLivePhysicalBodyTracker(skeleton.rightFootTracker)
		addLivePhysicalBodyTracker(skeleton.leftUpperArmTracker)
		addLivePhysicalBodyTracker(skeleton.rightUpperArmTracker)
		addLivePhysicalBodyTracker(skeleton.leftLowerArmTracker)
		addLivePhysicalBodyTracker(skeleton.rightLowerArmTracker)
		return bodyTrackersScratch
	}

	/**
	 * Strictly downstream AutoHeading yaw + causal High-Disturbance Tracker Filter application called
	 * right AFTER `updateTransforms()` and BEFORE `updateBones()` and `applySpineIk()`.
	 */
	@JvmOverloads
	fun applyAutoHeadingDownstream(nowNs: Long = System.nanoTime()) {
		if (!autoHeading.enabled && !highDisturbanceFilter.enabled && !onlineMounting.enabled) {
			return
		}
		val stabilizing = hmdRecenterGuard.isStabilizing
		if (stabilizing && (highDisturbanceFilter.latestDampedCount > 0 || highDisturbanceFilter.isActive)) {
			highDisturbanceFilter.clearDampedState()
		}
		autoHeading.applyDownstreamWithDisturbanceFilter(
			skeleton = skeleton,
			disturbanceFilter = highDisturbanceFilter,
			trackerPositionEstimator = trackerPositionEstimator,
			nowNs = nowNs,
			runDisturbanceFilter = !stabilizing,
			onlineMounting = onlineMounting,
		)
	}

	fun onPauseTracking() {
		trackerAccelPolarityMonitor.onPauseTracking()
		autoHeading.setPausedForTrackingState(true)
		backgroundReferenceEstimator.onPauseTracking()
		mounting.onTrackingPausedOrHmdOutage()
	}

	fun onUnpauseTracking() {
		hmdRecenterGuard.reset()
		highDisturbanceFilter.reset()
		trackerAccelPolarityMonitor.onPauseTracking()
		trackerPositionEstimator.onYawReset()
		autoHeading.onUnpauseTracking()
		backgroundReferenceEstimator.onUnpauseTracking()
		sessionShiftDetector.onUnpauseTracking()
		onlineMounting.onYawOrRecenterPause()
		mounting.onTrackingPausedOrHmdOutage()
	}

	@JvmOverloads
	fun applySpineIk(nowNs: Long = System.nanoTime()) {
		if (skeleton.getPauseTracking()) return
		analyticalSpine.update(nowNs)
	}

	fun isSpineIkActive(): Boolean = analyticalSpine.isActive

	/** True only when [applySpineIk] modified spine bones on the latest tick (skips redundant 2nd constraint walk when idle). */
	fun didSpineIkModifyBones(): Boolean = analyticalSpine.didModifyBonesLastTick

	fun writeActiveSpineDeltasTo(buf: ByteBuffer) {
		analyticalSpine.writeSolvedDeltasTo(buf)
	}

	/**
	 * Post-pose 4 Hz immutable snapshot refresh (called at end of `HumanSkeleton.updatePose()`).
	 */
	@JvmOverloads
	fun postUpdatePose(nowNs: Long = System.nanoTime()) {
		if (lastSnapshotNs == 0L || (nowNs - lastSnapshotNs) >= SNAPSHOT_INTERVAL_NS) {
			lastSnapshotNs = nowNs
			latestSnapshot = buildSnapshot()
		}
	}

	fun forceRefreshSnapshot(): IkStatusSnapshot {
		if (!startBackgroundWorker && !liveSwapDismissed) {
			val evalNs = if (prevPreUpdateNs != 0L) prevPreUpdateNs else System.nanoTime()
			liveSwapMonitor.evaluateIfDue(
				nowS = evalNs * 1e-9,
				yFloorM = skeleton.legTweaks.floorLevel.toDouble(),
			)
		}
		val snap = buildSnapshot()
		latestSnapshot = snap
		return snap
	}

	fun evaluateLiveAlertsNow(
		nowNs: Long = if (prevPreUpdateNs != 0L) prevPreUpdateNs else System.nanoTime(),
	): IkStatusSnapshot {
		if (!liveSwapDismissed) {
			liveSwapMonitor.evaluateIfDue(
				nowS = nowNs * 1e-9,
				minEvalIntervalS = 0.0,
				yFloorM = skeleton.legTweaks.floorLevel.toDouble(),
			)
		}
		val snap = buildSnapshot()
		latestSnapshot = snap
		return snap
	}

	fun onFullReset() {
		trackerAccelPolarityMonitor.onFullReset()
		trackerPositionEstimator.onMountingOrFullReset(skeleton)
		autoHeading.onFullReset()
		backgroundReferenceEstimator.setBoneOffsetsFromSkeleton(skeleton)
		backgroundReferenceEstimator.onFullReset()
		sessionShiftDetector.onFullReset()
		liveSwapMonitor.reset()
		liveSwapDismissed = false
		lastSwapDispatchNs = 0L
		highDisturbanceFilter.reset()
		analyticalSpine.reset()
		mounting.clearLastResult()
		mountingResetGen++
		onlineMounting.reset()
		clearSavedMountingOffsets()
		latestSnapshot = buildSnapshot()
	}

	@JvmOverloads
	fun onMountingReset(yawResetIncluded: Boolean = true) {
		onMountingReset(clearMountingResult = true, yawResetIncluded = yawResetIncluded)
	}

	private fun onMountingReset(clearMountingResult: Boolean, yawResetIncluded: Boolean) {
		trackerAccelPolarityMonitor.onFullReset()
		trackerPositionEstimator.onMountingOrFullReset(skeleton)
		autoHeading.onMountingReset(yawResetIncluded = yawResetIncluded)
		backgroundReferenceEstimator.setBoneOffsetsFromSkeleton(skeleton)
		backgroundReferenceEstimator.onMountingReset(yawResetIncluded = yawResetIncluded)
		sessionShiftDetector.onMountingReset()
		liveSwapMonitor.reset()
		liveSwapDismissed = false
		lastSwapDispatchNs = 0L
		highDisturbanceFilter.reset()
		analyticalSpine.reset()
		if (clearMountingResult) {
			if (mounting.isActive) {
				mounting.cancel()
				pausedByMounting = false
				syncCalibrationPause()
			}
			mounting.clearLastResult()
		}
		mountingResetGen++
		onlineMounting.reset()
		clearSavedMountingOffsets()
		latestSnapshot = buildSnapshot()
	}

	private fun clearSavedMountingOffsets() {
		val cur = configManager.config
		if (cur.savedMountingOffsetsDeg.isNotEmpty() || cur.savedMountingTimestampMs != 0L) {
			configManager.update { cfg ->
				cfg.savedMountingOffsetsDeg.clear()
				cfg.savedMountingTimestampMs = 0L
			}
		}
	}

	fun onYawReset() {
		trackerAccelPolarityMonitor.onFullReset()
		trackerPositionEstimator.onYawReset()
		autoHeading.onYawReset()
		backgroundReferenceEstimator.onYawReset()
		sessionShiftDetector.onYawReset()
		highDisturbanceFilter.onYawOrRecenterReset()
		onlineMounting.onYawOrRecenterPause()
		latestSnapshot = buildSnapshot()
	}

	fun setPausedForAutoBone(paused: Boolean) {
		pausedByAutoBone = paused
		syncCalibrationPause()
	}

	private fun syncCalibrationPause() {
		val paused = pausedByAutoBone || pausedByMounting
		if (paused) {
			trackerAccelPolarityMonitor.onPauseTracking()
		}
		analyticalSpine.pausedForAutoBone = paused
		autoHeading.setPausedForCalibrationState(paused)
		backgroundReferenceEstimator.setPausedForCalibrationState(paused)
		highDisturbanceFilter.pausedForCalibration = paused
	}

	@JvmOverloads
	fun updateConfigPatch(
		autoHeadingEnabled: Boolean? = null,
		strapAdaptationEnabled: Boolean? = null,
		rigidSpineIkEnabled: Boolean? = null,
		warmStartStraps: Boolean? = null,
		proportionsPromptDismissed: Boolean? = null,
		lowImpactScheduling: Boolean? = null,
		spineIkMode: String? = null,
		poseDisagreementGuardEnabled: Boolean? = null,
		onlineMountingEnabled: Boolean? = null,
		seatedDriftEnabled: Boolean? = null,
		backgroundReferenceEstimatorEnabled: Boolean? = null,
	): IkStatusSnapshot {
		val updated = configManager.update { cfg ->
			if (autoHeadingEnabled != null) cfg.autoHeadingEnabled = autoHeadingEnabled
			if (strapAdaptationEnabled != null) cfg.strapAdaptationEnabled = strapAdaptationEnabled
			if (rigidSpineIkEnabled != null) cfg.rigidSpineIkEnabled = rigidSpineIkEnabled
			if (warmStartStraps != null) cfg.warmStartStraps = warmStartStraps
			if (proportionsPromptDismissed != null) cfg.proportionsPromptDismissed = proportionsPromptDismissed
			if (lowImpactScheduling != null) cfg.lowImpactScheduling = lowImpactScheduling
			if (spineIkMode != null) cfg.spineIkMode = IkHeadingConfig.sanitizeSpineMode(spineIkMode)
			if (poseDisagreementGuardEnabled != null) cfg.poseDisagreementGuardEnabled = poseDisagreementGuardEnabled
			if (onlineMountingEnabled != null) cfg.onlineMountingEnabled = onlineMountingEnabled
			if (seatedDriftEnabled != null) cfg.seatedDriftEnabled = seatedDriftEnabled
			if (backgroundReferenceEstimatorEnabled != null) {
				cfg.backgroundReferenceEstimatorEnabled = backgroundReferenceEstimatorEnabled
			}
		}
		applyConfigToModules(updated)
		return forceRefreshSnapshot()
	}

	fun resetStrapsCold(): IkStatusSnapshot {
		strapResetGen++
		trackerPositionEstimator.resetCold(skeleton)
		backgroundReferenceEstimator.onStrapColdReset()
		configManager.update { cfg ->
			cfg.savedStrapOffsets.clear()
			cfg.savedStrapTimestampMs = 0L
		}
		return forceRefreshSnapshot()
	}

	@JvmOverloads
	fun handleProportionsAction(action: String, applyMounting: Boolean = true): IkStatusSnapshot {
		when (action.lowercase()) {
			"start" -> {
				if (mounting.isActive) {
					mounting.cancel()
					pausedByMounting = false
				}
				if (!firstTimeSetup.isIdle) {
					firstTimeSetup.cancel()
				}
				setPausedForAutoBone(true)
				proportions.startCapture()
			}

			"stop" -> {
				try {
					// Ignore stale pre-reset legTweaks.floorLevel (from uncalibrated feet); VR floor is 0.0 (matches FirstTimeSetupCalibrator)
					val floorY = 0.0
					var learnedLegCount = 0
					val uNom = Array(OnlineTrackerPositionEstimator.NUM_EDGES) { e ->
						DoubleArray(6).also { dst ->
							val useLearned = (e in 2..5) &&
								(trackerPositionEstimator.isEdgeGreen(e) || trackerPositionEstimator.warmStarted)
							if (useLearned) {
								trackerPositionEstimator.copyEdgeU(e, dst)
								learnedLegCount++
							} else {
								trackerPositionEstimator.copyEdgePrior(e, dst)
							}
						}
					}
					proportions.stopAndSolve(
						hpm = skeleton.humanPoseManager,
						yFloorM = floorY,
						uNomPriors = uNom,
						usingLearnedU = (learnedLegCount == 4),
					)
				} finally {
					setPausedForAutoBone(false)
				}
			}

			"cancel" -> {
				proportions.cancelCapture()
				setPausedForAutoBone(false)
				sessionShiftDetector.onUnpauseTracking()
			}

			"apply" -> {
				val prop = proportions.lastProposal
				val warmStart = prop?.solvedStrapWarmStart
				val hadMount = prop?.mountingAvailable == true
				if (proportions.applyLastProposal(skeleton, applyMounting = applyMounting)) {
					trackerPositionEstimator.setNominalPriorsFromSkeleton(skeleton)
					backgroundReferenceEstimator.setBoneOffsetsFromSkeleton(skeleton)
					if (applyMounting && hadMount) {
						if (warmStart != null && warmStart.isNotEmpty()) {
							trackerPositionEstimator.loadWarmStartDoubleArrays(warmStart)
							trackerPositionEstimator.captureCurrentMountRotFix(skeleton)
						}
						onMountingReset(yawResetIncluded = true)
						sessionShiftDetector.markCalibratedThisSession()
						if (warmStart != null && warmStart.isNotEmpty()) {
							persistWarmStartOffsetsAsync()
						}
					} else {
						analyticalSpine.reset()
					}
				}
			}

			"dismiss" -> {
				configManager.update { it.proportionsPromptDismissed = true }
			}
		}
		return forceRefreshSnapshot()
	}

	fun handleRecorderAction(action: String): IkStatusSnapshot {
		when (action.lowercase()) {
			"start" -> skeleton.highRateRecorder.startRecording()
			"stop" -> skeleton.highRateRecorder.stopRecording()
		}
		return forceRefreshSnapshot()
	}

	fun handleMountingAction(action: String): IkStatusSnapshot {
		when (action.lowercase()) {
			"start" -> {
				if (proportions.captureState == PhysicsProportionsCalibrator.CaptureState.CAPTURING) {
					proportions.cancelCapture()
					pausedByAutoBone = false
				}
				if (!firstTimeSetup.isIdle) {
					firstTimeSetup.cancel()
					pausedByAutoBone = false
				}
				pausedByMounting = true
				syncCalibrationPause()
				mounting.start()
			}

			"stop" -> {
				var appliedValid = false
				val outcome = try {
					val res = mounting.stopAndApply(skeleton, trackerPositionEstimator)
					if (res.valid) {
						// Reset SHARK modules strictly BEFORE unpausing calibration so no pre-reset tick
						// or worker wake runs between apply and reset, and BgRef records the mount split cleanly.
						onMountingReset(clearMountingResult = false, yawResetIncluded = true)
						sessionShiftDetector.markCalibratedThisSession()
						appliedValid = true
					}
					res
				} finally {
					pausedByMounting = false
					syncCalibrationPause()
					if (!appliedValid) {
						sessionShiftDetector.onUnpauseTracking()
					}
				}
				if (outcome.valid) {
					val warmStart = outcome.solvedStrapWarmStart
					if (warmStart != null && warmStart.isNotEmpty()) {
						persistWarmStartOffsetsAsync()
					}
				}
			}

			"cancel" -> {
				mounting.cancel()
				pausedByMounting = false
				syncCalibrationPause()
				sessionShiftDetector.onUnpauseTracking()
			}
		}
		return forceRefreshSnapshot()
	}

	@JvmOverloads
	fun handleFirstTimeSetupAction(
		action: String,
		applyMounting: Boolean = true,
		applySwaps: Boolean? = null,
	): IkStatusSnapshot {
		when (action.lowercase()) {
			"start" -> {
				if (mounting.isActive) {
					mounting.cancel()
					pausedByMounting = false
				}
				if (proportions.captureState == PhysicsProportionsCalibrator.CaptureState.CAPTURING) {
					proportions.cancelCapture()
				}
				setPausedForAutoBone(true)
				firstTimeSetup.start(skeleton)
			}

			"stop" -> {
				try {
					firstTimeSetup.stopAndSolve(skeleton, trackerPositionEstimator)
				} finally {
					setPausedForAutoBone(false)
				}
			}

			"cancel" -> {
				firstTimeSetup.cancel()
				setPausedForAutoBone(false)
				sessionShiftDetector.onUnpauseTracking()
			}

			"apply" -> {
				firstTimeSetup.apply(
					skeleton = skeleton,
					trackerPositionEstimator = trackerPositionEstimator,
					applyMounting = applyMounting,
					applySwaps = applySwaps,
					onMountingApplied = {
						onMountingReset(clearMountingResult = false, yawResetIncluded = true)
						sessionShiftDetector.markCalibratedThisSession()
						persistWarmStartOffsetsAsync()
					},
					onNoMountingApplied = {
						liveSwapMonitor.reset()
						liveSwapDismissed = false
						lastSwapDispatchNs = 0L
						analyticalSpine.reset()
						backgroundReferenceEstimator.setBoneOffsetsFromSkeleton(skeleton)
					},
				)
			}
		}
		return forceRefreshSnapshot()
	}

	fun dismissShiftAlert(): IkStatusSnapshot {
		sessionShiftDetector.dismiss()
		return forceRefreshSnapshot()
	}

	fun dismissSwapAlert(): IkStatusSnapshot {
		liveSwapMonitor.dismiss()
		liveSwapDismissed = true
		return forceRefreshSnapshot()
	}

	fun applyLiveSwapFix(): IkStatusSnapshot {
		val alert = liveSwapMonitor.activeAlert ?: return forceRefreshSnapshot()
		val primary = alert.primary
		val roleA = primary.roleA
		val roleB = primary.roleB
		if (roleA in 0 until IkDefaults.NUM_IMUS && roleB in 0 until IkDefaults.NUM_IMUS && roleA != roleB) {
			val trackersArr = ContinuousMountingCalibrator.getSkeletonTrackers(skeleton)
			val trA = trackersArr[roleA]
			val trB = trackersArr[roleB]
			if (trA != null &&
				trB != null &&
				trA !== trB &&
				trA.status.sendData &&
				trB.status.sendData &&
				IkDefaults.isPhysicalImuWithAccel(trA) &&
				IkDefaults.isPhysicalImuWithAccel(trB)
			) {
				val posA = trA.trackerPosition
				val posB = trB.trackerPosition
				trA.trackerPosition = posB
				trB.trackerPosition = posA

				val srv = skeleton.humanPoseManager.server
				val fb = skeleton.highRateRecorder.fallbackTrackersOverride
				val syncList = srv?.allTrackers
					?: fb
					?: FirstTimeSetupCalibrator.collectAllTrackersForSync(skeleton, listOf(trA, trB))
				skeleton.setTrackersFromList(syncList)
				if (srv != null) {
					srv.humanPoseManager.trackerUpdated(trA)
					srv.humanPoseManager.trackerUpdated(trB)
					srv.configManager.vrConfig.writeTrackerConfig(trA)
					srv.configManager.vrConfig.writeTrackerConfig(trB)
					srv.refreshTrackersDriftCompensationEnabled()
					srv.configManager.saveConfig()
					srv.updateSkeletonModel()
				}
				onMountingReset(clearMountingResult = true, yawResetIncluded = true)
			}
		}
		return forceRefreshSnapshot()
	}

	fun shutdown() {
		mounting.cancel()
		proportions.cancelCapture()
		firstTimeSetup.shutdown()
		trackerAccelPolarityMonitor.reset()
		autoHeading.stopWorker()
		backgroundReferenceEstimator.shutdown()
		skeleton.highRateRecorder.shutdown()
		swapEvalExecutor?.shutdown()
		persistExecutor.shutdown()
		try {
			swapEvalExecutor?.awaitTermination(2L, TimeUnit.SECONDS)
			persistExecutor.awaitTermination(2L, TimeUnit.SECONDS)
		} catch (_: InterruptedException) {
			Thread.currentThread().interrupt()
		}
		liveSwapMonitor.releaseWorkspace()
	}

	private fun isTrackerFiltered(tr: Tracker?): Boolean = tr != null && tr.allowFiltering && tr.filteringHandler.filteringEnabled

	private fun computeFilteringWarning(): Boolean {
		val srv = skeleton.humanPoseManager.server
		if (srv != null) {
			return TrackerFilters.getByConfigkey(srv.configManager.vrConfig.filters.type) != TrackerFilters.NONE ||
				srv.configManager.vrConfig.resetsConfig.yawResetSmoothTime > 0.01f
		}
		return isTrackerFiltered(skeleton.hipTracker) ||
			isTrackerFiltered(skeleton.waistTracker) ||
			isTrackerFiltered(skeleton.chestTracker) ||
			isTrackerFiltered(skeleton.upperChestTracker) ||
			isTrackerFiltered(skeleton.leftUpperLegTracker) ||
			isTrackerFiltered(skeleton.rightUpperLegTracker) ||
			isTrackerFiltered(skeleton.leftLowerLegTracker) ||
			isTrackerFiltered(skeleton.rightLowerLegTracker) ||
			isTrackerFiltered(skeleton.leftFootTracker) ||
			isTrackerFiltered(skeleton.rightFootTracker) ||
			isTrackerFiltered(skeleton.leftUpperArmTracker) ||
			isTrackerFiltered(skeleton.rightUpperArmTracker) ||
			isTrackerFiltered(skeleton.leftLowerArmTracker) ||
			isTrackerFiltered(skeleton.rightLowerArmTracker)
	}

	private fun buildSnapshot(): IkStatusSnapshot {
		val cfg = configManager.config
		val ahSnap = autoHeading.refreshSnapshot()
		val stSnap = trackerPositionEstimator.lastSnapshot
		val propSnap = proportions.snapshot(skeleton.humanPoseManager)
		val shouldPrompt = !cfg.proportionsPromptDismissed &&
			propSnap.status != PhysicsProportionsCalibrator.ProportionsStatus.CALIBRATED.name

		analyticalSpine.copyLatestDeltas(deltasScratch)
		val deltasDeg = DoubleArray(IkDefaults.SPINE_OUT_DIM) { i -> deltasScratch[i].toDouble() * RAD_TO_DEG }

		val measuredFs = if (preUpdateTickSamples >= 2 && emaTickDtNs > 0L) {
			kotlin.math.round((1_000_000_000.0 / emaTickDtNs) * 10.0) / 10.0
		} else {
			200.0
		}
		val rec = skeleton.highRateRecorder
		val pgSlot = highDisturbanceFilter.latestDampedSlot
		val pgActive = highDisturbanceFilter.enabled &&
			!highDisturbanceFilter.pausedForCalibration &&
			highDisturbanceFilter.latestDampedCount > 0 &&
			highDisturbanceFilter.latestMinW < 0.999
		val pgNode = if (pgSlot in FILTER_NODE_LABELS.indices) FILTER_NODE_LABELS[pgSlot] else null
		val seatedTel = autoHeading.getSeatedDriftTelemetry()
		val shiftSnap = sessionShiftDetector.snapshot()
		val swapAlert = liveSwapMonitor.activeAlert
		val swapPrim = swapAlert?.primary
		return IkStatusSnapshot(
			schemaVersion = 1,
			serverVersion = HighRateRecorder.serverVersion,
			timestampMs = System.currentTimeMillis(),
			config = ConfigView(
				autoHeadingEnabled = cfg.autoHeadingEnabled,
				strapAdaptationEnabled = cfg.strapAdaptationEnabled,
				rigidSpineIkEnabled = cfg.rigidSpineIkEnabled,
				spineIkMode = spineIkMode,
				warmStartStraps = cfg.warmStartStraps,
				proportionsPromptDismissed = cfg.proportionsPromptDismissed,
				lowImpactScheduling = cfg.lowImpactScheduling,
				poseDisagreementGuardEnabled = cfg.poseDisagreementGuardEnabled,
				onlineMountingEnabled = cfg.onlineMountingEnabled,
				seatedDriftEnabled = cfg.seatedDriftEnabled,
				backgroundReferenceEstimatorEnabled = cfg.backgroundReferenceEstimatorEnabled,
			),
			autoHeading = ahSnap,
			trackerPositionEstimator = stSnap,
			rigidSpineIk = RigidSpineView(
				enabled = analyticalSpine.enabled,
				active = analyticalSpine.isActive,
				mode = spineIkMode,
				pausedForAutoBone = analyticalSpine.pausedForAutoBone,
				lastStepMs = analyticalSpine.lastStepMs,
				fsHz = measuredFs,
				latestDeltasDeg = deltasDeg,
			),
			highDisturbanceFilter = HighDisturbanceTrackerFilterView(
				enabled = highDisturbanceFilter.enabled,
				active = pgActive,
				minW = highDisturbanceFilter.latestMinW,
				dampedCount = highDisturbanceFilter.latestDampedCount,
				dampedNode = pgNode,
			),
			proportions = ProportionsView(
				status = propSnap.status,
				shouldPrompt = shouldPrompt,
				captureState = propSnap.captureState,
				maxDiffRawCm = propSnap.maxDiffRawCm,
				maxDiffScaledCm = propSnap.maxDiffScaledCm,
				currentHeightCm = propSnap.currentHeightCm,
				eyeHeightCm = propSnap.eyeHeightCm,
				estimatedFullHeightCm = propSnap.estimatedFullHeightCm,
				elapsedSec = propSnap.elapsedSec,
				frameCount = propSnap.frameCount,
				headTurnFrames = propSnap.headTurnFrames,
				squatBendFrames = propSnap.squatBendFrames,
				readyToSolve = propSnap.readyToSolve,
				proposal = propSnap.proposal,
				errorMessage = propSnap.errorMessage,
			),
			recorder = RecorderView(
				recording = rec.isRecording,
				elapsedSec = rec.getElapsedSec(),
				framesWritten = rec.getFramesWritten(),
				lastFileName = rec.getLastFileName(),
			),
			mounting = mounting.snapshot(),
			onlineMounting = run {
				val offs = onlineMounting.offsetsDeg
				val maxDeg = onlineMounting.maxOffsetDeg()
				OnlineMountingView(
					enabled = onlineMounting.enabled,
					active = onlineMounting.enabled && maxDeg > 0.05,
					acceptedSec = onlineMounting.acceptedSec,
					maxOffsetDeg = maxDeg,
					offsetsDeg = offs,
				)
			},
			trackerVisuals = buildTrackerVisuals(ahSnap),
			seatedDrift = SeatedDriftView(
				enabled = seatedTel.enabled,
				seatedPostureActive = seatedTel.seatedPostureActive,
				activeSeatedCount = seatedTel.activeSeatedCount,
				estDriftDpm = seatedTel.estDriftDpm,
				appliedSeatedDeg = seatedTel.appliedSeatedDeg,
				learnedAxisCount = seatedTel.learnedAxisCount,
				bPcbNormDpm = seatedTel.bPcbNormDpm,
				bWalkDpm = seatedTel.bWalkDpm,
			),
			sessionShift = SessionShiftView(
				shiftDetected = shiftSnap.shiftDetected,
				dismissed = shiftSnap.dismissed,
				evaluated = shiftSnap.evaluated,
				maxShiftDeg = shiftSnap.maxShiftDeg,
				dominantCue = shiftSnap.dominantCue,
				activeElapsedS = shiftSnap.activeElapsedS,
				thresholdDeg = shiftSnap.thresholdDeg,
			),
			liveSwap = LiveSwapView(
				active = swapAlert != null && !liveSwapDismissed,
				dismissed = liveSwapDismissed,
				message = swapAlert?.message,
				primaryLabel = swapPrim?.label,
				roleA = swapPrim?.roleA ?: -1,
				roleB = swapPrim?.roleB ?: -1,
				snrLr = swapAlert?.snrLr ?: 0.0,
				wSignedCm = swapAlert?.wSignedCm ?: 0.0,
				treeGapScore = swapAlert?.treeGapScore ?: 0.0,
				candidates = swapAlert?.candidates ?: emptyList(),
			),
			firstTimeSetup = firstTimeSetup.snapshot(skeleton),
			backgroundReference = backgroundReferenceEstimator.getSnapshot(),
			filteringWarning = computeFilteringWarning(),
		)
	}

	/**
	 * Computes bone-local 3D learned strap offsets (relative to each bone's head joint),
	 * exact physical PCB orientation (`pcbLocalRot` / `worldRot`), and current world pose for all 9
	 * physical IMUs so Wave 2B's Three.js SkeletonVisualizer renders each tracker box directly on
	 * the user's exact physical height, skin side, and PCB tilt/rotation at native 60 fps.
	 *
	 * Keeps [OnlineTrackerPositionEstimator]'s underlying raw `u_hat` 100% untouched for physics & heading!
	 */
	private fun buildTrackerVisuals(ahSnap: AutoHeadingRecovery.HeadingSnapshot): List<TrackerVisualView> {
		val hpm = skeleton.humanPoseManager
		val chestLen = hpm.getOffset(SkeletonConfigOffsets.CHEST).toDouble()
		val lWa = hpm.getOffset(SkeletonConfigOffsets.WAIST).toDouble()
		val lHi = hpm.getOffset(SkeletonConfigOffsets.HIP).toDouble()
		val lTh = hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG).toDouble()
		val lSn = hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG).toDouble()
		val lUa = hpm.getOffset(SkeletonConfigOffsets.UPPER_ARM).toDouble()
		val wh = 0.5 * hpm.getOffset(SkeletonConfigOffsets.HIPS_WIDTH).toDouble()
		val warm = trackerPositionEstimator.warmStarted

		val out = ArrayList<TrackerVisualView>(9)

		// 0: HIP (prefer well-conditioned E2/E3 HIP->L/R_THIGH over E0 HIP->WAIST; fallback to E0 only if neither thigh edge is learned)
		run {
			val gW = trackerPositionEstimator.isEdgeGreen(0)
			val gL = trackerPositionEstimator.isEdgeGreen(2)
			val gR = trackerPositionEstimator.isEdgeGreen(3)
			val useL = gL || warm
			val useR = gR || warm
			val learned = useL || useR || gW
			val rawLoc = if (useL || useR) {
				var sx = 0.0
				var sy = 0.0
				var sz = 0.0
				var c = 0
				if (useL) {
					trackerPositionEstimator.copyEdgeU(2, u6Scratch)
					sx += -wh - u6Scratch[0]
					sy += -lHi - u6Scratch[1]
					sz += -u6Scratch[2]
					c++
				}
				if (useR) {
					trackerPositionEstimator.copyEdgeU(3, u6Scratch)
					sx += +wh - u6Scratch[0]
					sy += -lHi - u6Scratch[1]
					sz += -u6Scratch[2]
					c++
				}
				doubleArrayOf(sx / c, sy / c, sz / c)
			} else if (gW) {
				trackerPositionEstimator.copyEdgeU(0, u6Scratch)
				doubleArrayOf(-u6Scratch[0], -u6Scratch[1], -u6Scratch[2])
			} else {
				doubleArrayOf(0.0, -0.5 * lHi, +0.055)
			}
			out.add(
				makeVisual(
					"HIP", BoneType.HIP, skeleton.hipBone, skeleton.hipTracker,
					learned, rawLoc, rMin = 0.035, rDefault = 0.055, rMax = 0.090,
					nomZ = +0.055, ahSnap.appliedYawDeg[0],
				),
			)
		}

		// 1: WAIST (bone head = WAIST->CHEST joint -> localOffset = -u_p(edge 1))
		run {
			val learned = trackerPositionEstimator.isEdgeGreen(1) || warm
			val rawLoc = if (learned) {
				trackerPositionEstimator.copyEdgeU(1, u6Scratch)
				doubleArrayOf(-u6Scratch[0], -u6Scratch[1], -u6Scratch[2])
			} else {
				doubleArrayOf(0.0, -0.5 * lWa, +0.060)
			}
			out.add(
				makeVisual(
					"WAIST", BoneType.WAIST, skeleton.waistBone, skeleton.waistTracker,
					learned, rawLoc, rMin = 0.040, rDefault = 0.060, rMax = 0.110,
					nomZ = +0.060, ahSnap.appliedYawDeg[1],
				),
			)
		}

		// 2: CHEST (chestBone head is chestLen above WAIST->CHEST joint -> localOffset = [0,-chestLen,0] - u_c(edge 1))
		run {
			val learned = trackerPositionEstimator.isEdgeGreen(1) || warm
			val rawLoc = if (learned) {
				trackerPositionEstimator.copyEdgeU(1, u6Scratch)
				doubleArrayOf(-u6Scratch[3], -chestLen - u6Scratch[4], -u6Scratch[5])
			} else {
				doubleArrayOf(0.0, -0.5 * chestLen, -0.100)
			}
			val chTracker = if (IkDefaults.isTrackerLive(skeleton.chestTracker)) {
				skeleton.chestTracker
			} else {
				skeleton.upperChestTracker
			}
			out.add(
				makeVisual(
					"CHEST", BoneType.CHEST, skeleton.chestBone, chTracker,
					learned, rawLoc, rMin = 0.060, rDefault = 0.100, rMax = 0.150,
					nomZ = -0.100, ahSnap.appliedYawDeg[2],
				),
			)
		}

		// 3: LEFT_UPPER_LEG (bone head = L hip -> localOffset = -u_c(edge 2))
		out.add(
			makeChildEdgeVisual(
				"LEFT_UPPER_LEG", BoneType.LEFT_UPPER_LEG, skeleton.leftUpperLegBone,
				skeleton.leftUpperLegTracker, 2, warm,
				doubleArrayOf(0.0, -0.5 * lTh, -0.055),
				rMin = 0.035, rDefault = 0.055, rMax = 0.095, nomZ = -0.055,
				ahSnap.appliedYawDeg[3],
			),
		)

		// 4: RIGHT_UPPER_LEG (bone head = R hip -> localOffset = -u_c(edge 3))
		out.add(
			makeChildEdgeVisual(
				"RIGHT_UPPER_LEG", BoneType.RIGHT_UPPER_LEG, skeleton.rightUpperLegBone,
				skeleton.rightUpperLegTracker, 3, warm,
				doubleArrayOf(0.0, -0.5 * lTh, -0.055),
				rMin = 0.035, rDefault = 0.055, rMax = 0.095, nomZ = -0.055,
				ahSnap.appliedYawDeg[4],
			),
		)

		// 5: LEFT_LOWER_LEG (bone head = L knee -> localOffset = -u_c(edge 4))
		out.add(
			makeChildEdgeVisual(
				"LEFT_LOWER_LEG", BoneType.LEFT_LOWER_LEG, skeleton.leftLowerLegBone,
				skeleton.leftLowerLegTracker, 4, warm,
				doubleArrayOf(0.0, -0.5 * lSn, -0.035),
				rMin = 0.025, rDefault = 0.035, rMax = 0.065, nomZ = -0.035,
				ahSnap.appliedYawDeg[5],
			),
		)

		// 6: RIGHT_LOWER_LEG (bone head = R knee -> localOffset = -u_c(edge 5))
		out.add(
			makeChildEdgeVisual(
				"RIGHT_LOWER_LEG", BoneType.RIGHT_LOWER_LEG, skeleton.rightLowerLegBone,
				skeleton.rightLowerLegTracker, 5, warm,
				doubleArrayOf(0.0, -0.5 * lSn, -0.035),
				rMin = 0.025, rDefault = 0.035, rMax = 0.065, nomZ = -0.035,
				ahSnap.appliedYawDeg[6],
			),
		)

		// 7: LEFT_UPPER_ARM (bone head = L shoulder -> localOffset = -u_c(edge 6))
		out.add(
			makeChildEdgeVisual(
				"LEFT_UPPER_ARM", BoneType.LEFT_UPPER_ARM, skeleton.leftUpperArmBone,
				skeleton.leftUpperArmTracker, 6, warm,
				doubleArrayOf(-0.065, -0.45 * lUa, 0.0),
				rMin = 0.035, rDefault = 0.065, rMax = 0.095, nomZ = +0.065,
				ahSnap.appliedYawDeg[7],
			),
		)

		// 8: RIGHT_UPPER_ARM (bone head = R shoulder -> localOffset = -u_c(edge 7))
		out.add(
			makeChildEdgeVisual(
				"RIGHT_UPPER_ARM", BoneType.RIGHT_UPPER_ARM, skeleton.rightUpperArmBone,
				skeleton.rightUpperArmTracker, 7, warm,
				doubleArrayOf(+0.065, -0.45 * lUa, 0.0),
				rMin = 0.035, rDefault = 0.065, rMax = 0.095, nomZ = +0.065,
				ahSnap.appliedYawDeg[8],
			),
		)

		return out
	}

	private fun makeChildEdgeVisual(
		bodyPart: String,
		boneType: BoneType,
		bone: Bone,
		tracker: dev.slimevr.tracking.trackers.Tracker?,
		edgeIndex: Int,
		warm: Boolean,
		nominal: DoubleArray,
		rMin: Double,
		rDefault: Double,
		rMax: Double,
		nomZ: Double,
		appliedYawDeg: Double,
	): TrackerVisualView {
		val learned = trackerPositionEstimator.isEdgeGreen(edgeIndex) || warm
		val rawLoc = if (learned) {
			trackerPositionEstimator.copyEdgeU(edgeIndex, u6Scratch)
			doubleArrayOf(-u6Scratch[3], -u6Scratch[4], -u6Scratch[5])
		} else {
			nominal
		}
		return makeVisual(bodyPart, boneType, bone, tracker, learned, rawLoc, rMin, rDefault, rMax, nomZ, appliedYawDeg)
	}

	private fun makeVisual(
		bodyPart: String,
		boneType: BoneType,
		bone: Bone,
		tracker: dev.slimevr.tracking.trackers.Tracker?,
		learned: Boolean,
		rawLocalOffset: DoubleArray,
		rMin: Double,
		rDefault: Double,
		rMax: Double,
		nomZ: Double,
		appliedYawDeg: Double,
	): TrackerVisualView {
		val headPos = bone.getPosition()
		val boneRot = bone.getGlobalRotation()
		val connected = tracker != null && tracker.status.sendData
		val pcbWorldRot: Quaternion
		val pcbLocalRot: Quaternion
		if (tracker != null) {
			pcbWorldRot = (tracker.resetsHandler.getWorldHeadingFix() * tracker.getRawRotation()).unit()
			pcbLocalRot = (boneRot.inv() * pcbWorldRot).unit()
		} else {
			pcbWorldRot = boneRot
			pcbLocalRot = Quaternion.IDENTITY
		}

		// Keep exact axial height y from OnlineTrackerPositionEstimator and direct radial (x, z) along pcbLocalRot's outward +Z horizontal normal n_xz.
		val visOffset = if (tracker != null) {
			val pcbNormal = pcbLocalRot.sandwich(Vector3(0f, 0f, 1f))
			var nx = pcbNormal.x.toDouble()
			var nz = pcbNormal.z.toDouble()
			val nLen = hypot(nx, nz)
			if (nLen > 1e-4) {
				nx /= nLen
				nz /= nLen
			} else {
				nx = 0.0
				nz = if (nomZ >= 0.0) 1.0 else -1.0
			}
			val dot = rawLocalOffset[0] * nx + rawLocalOffset[2] * nz
			val rVis = if (learned && dot > 0.0) {
				max(rMin, min(rMax, dot))
			} else {
				rDefault
			}
			doubleArrayOf(rVis * nx, rawLocalOffset[1], rVis * nz)
		} else {
			rawLocalOffset
		}

		val worldOffset = boneRot.sandwich(
			Vector3(visOffset[0].toFloat(), visOffset[1].toFloat(), visOffset[2].toFloat()),
		)
		val wp = headPos + worldOffset
		return TrackerVisualView(
			bodyPart = bodyPart,
			boneType = boneType.name,
			connected = connected,
			learned = learned,
			localOffsetMeters = visOffset,
			worldPos = doubleArrayOf(wp.x.toDouble(), wp.y.toDouble(), wp.z.toDouble()),
			worldRot = doubleArrayOf(
				pcbWorldRot.x.toDouble(),
				pcbWorldRot.y.toDouble(),
				pcbWorldRot.z.toDouble(),
				pcbWorldRot.w.toDouble(),
			),
			pcbLocalRot = doubleArrayOf(
				pcbLocalRot.x.toDouble(),
				pcbLocalRot.y.toDouble(),
				pcbLocalRot.z.toDouble(),
				pcbLocalRot.w.toDouble(),
			),
			appliedYawDeg = appliedYawDeg,
		)
	}
}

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
import dev.slimevr.tracking.trackers.udp.UDPDevice
import io.eiren.util.logging.LogManager
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import java.io.File
import java.nio.ByteBuffer
import java.nio.file.Path
import java.util.IdentityHashMap
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.PI
import kotlin.math.abs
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
		val savedRecordingPath: String? = null,
		val savedRecordingName: String? = null,
		val savedRecordingBytes: Long = 0L,
		val autoStoppedAtLimit: Boolean = false,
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

	internal data class CalibRecMeta(val path: String? = null, val name: String? = null, val bytes: Long = 0L, val autoStopped: Boolean = false)

	companion object {
		const val MAX_CALIB_DURATION_NS = 300_000_000_000L
		private val EMPTY_REC_META = CalibRecMeta()
		private const val SNAPSHOT_INTERVAL_NS = 250_000_000L // 4 Hz
		internal val FILTER_NODE_LABELS = arrayOf(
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
	val frontEndBus = FrontEndSignalBus()
	val postureState = PostureAndStandingState()
	val trackerAccelPolarityMonitor = TrackerAccelPolarityMonitor()
	val trackerPositionEstimator = OnlineTrackerPositionEstimator()
	val autoHeading = AutoHeadingRecovery(trackerPositionEstimator)
	val highDisturbanceFilter = HighDisturbanceTrackerFilter()
	val analyticalSpine = AnalyticalSmoothSpine(
		skeleton,
		autoHeadingProvider = { autoHeading },
		disturbanceFilterProvider = { highDisturbanceFilter },
		onlineMountingProvider = { onlineMounting },
		postureStateProvider = { postureState },
	)
	val hmdRecenterGuard = HmdRecenterGuard()
	private var hrgCachedLeftHand: Tracker? = null
	private var hrgCachedRightHand: Tracker? = null
	private var hrgLastCtrlResolveNs: Long = 0L
	private var hrgLastFallbackRef: List<Tracker>? = null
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
	internal var maxCalibDurationNsForTest: Long = MAX_CALIB_DURATION_NS

	@Volatile
	internal var autoCalibDirOverrideForTest: File? = null

	@Volatile
	private var sharkMasterEnabled: Boolean = true

	fun isSharkMasterEnabled(): Boolean = sharkMasterEnabled

	@Volatile
	private var sharkMountingCalibrated: Boolean = false

	fun isSharkMountingCalibrated(): Boolean = sharkMountingCalibrated

	@Volatile
	private var mountingResetGen: Int = 0

	@Volatile
	private var strapResetGen: Int = 0

	@Volatile
	internal var liveSwapDismissed: Boolean = false

	@Volatile
	internal var propRecMeta: CalibRecMeta = EMPTY_REC_META

	@Volatile
	internal var mountRecMeta: CalibRecMeta = EMPTY_REC_META

	@Volatile
	internal var setupRecMeta: CalibRecMeta = EMPTY_REC_META

	private val trackerIdLock = Any()
	private var trackerIdSaltCache: String = ""
	private val trackerIdMapCache = LinkedHashMap<String, String>()
	private var calibStartNs: Long = 0L
	private var activeCalibKind: String? = null
	private var hmdGuardResetClean: Boolean = true
	private var pausedByAutoBone: Boolean = false
	private var pausedByMounting: Boolean = false
	private var lastSnapshotNs: Long = 0L
	private var prevPreUpdateNs: Long = 0L
	internal var emaTickDtNs: Long = 0L
	private val otpeOnlineUHatBuf = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS * 6)
	private val omYcFloatScratch7 = FloatArray(OnlineMountingEstimator.NUM_SLOTS)
	private val omYcScratch7 = DoubleArray(OnlineMountingEstimator.NUM_SLOTS)
	private val otpeGreenMinEigScratch9 = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS)
	private var lastSyncedOnlineStrapVer: Long = -1L
	internal var preUpdateTickSamples: Int = 0
	private var lastSwapDispatchNs: Long = 0L
	private var swapSeenSchedGen: Int = -1
	private val swapEvalInFlight = AtomicBoolean(false)
	internal val deltasScratch = FloatArray(IkDefaults.SPINE_OUT_DIM)
	internal val u6Scratch = DoubleArray(6)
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
		autoHeading.backgroundRefEstimator = backgroundReferenceEstimator
		val cfg = configManager.load()
		synchronized(trackerIdLock) {
			trackerIdSaltCache = cfg.trackerIdSalt
			trackerIdMapCache.clear()
			trackerIdMapCache.putAll(cfg.trackerIdMap)
		}
		skeleton.highRateRecorder.trackerIdResolver = { tr -> resolveAnonymizedTrackerId(tr) }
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
				updateConfig {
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
					updateConfig { cfg ->
						if (mountingResetGen != gen) return@updateConfig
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
				updateConfig {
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

	private fun syncTrackerIdsInto(cfg: IkHeadingConfig) {
		synchronized(trackerIdLock) {
			cfg.trackerIdSalt = trackerIdSaltCache
			cfg.trackerIdMap = LinkedHashMap(trackerIdMapCache)
		}
	}

	private fun updateConfig(mutator: (IkHeadingConfig) -> Unit): IkHeadingConfig = configManager.update { cfg ->
		mutator(cfg)
		syncTrackerIdsInto(cfg)
	}

	internal fun resolveAnonymizedTrackerId(tr: Tracker): String {
		val rawKey = HighRateRecorder.buildRawTrackerIdentityKey(tr)
		val res: IkHeadingConfigManager.TrackerIdAssignResult
		synchronized(trackerIdLock) {
			res = IkHeadingConfigManager.resolveOrAssignTrackerId(trackerIdSaltCache, trackerIdMapCache, rawKey)
			trackerIdSaltCache = res.salt
		}
		if (res.mutated) {
			try {
				persistExecutor.execute { updateConfig {} }
			} catch (_: RejectedExecutionException) {
				// Shutdown already in progress
			}
		}
		return res.id
	}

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
				updateConfig {
					if (strapResetGen != gen) return@updateConfig
					it.savedStrapOffsets = snapshotCopy
					it.savedStrapTimestampMs = savedAtMs
				}
				LogManager.info(logMsg)
			}
		} catch (_: RejectedExecutionException) {
			// Shutdown already in progress; ignore late persistence request cleanly.
		}
	}

	/**
	 * Selective persistence of warm-start strap offsets to `ik_heading_config.yml`.
	 * When [strapGamma] is provided, only edges with strong Wave 3 observability
	 * (`strapGamma[e] >= STRAP_GAMMA_OVERWRITE_THRESH`) OR edges that OTPE explicitly kept
	 * from an already-trusted learned state during the last guarded merge
	 * (`isEdgeKeptInLastMerge(e)`) may overwrite existing saved disk straps; weak Auto-Mount
	 * edges (`strapGamma[e] < 0.65`) on cold or overwritten edges NEVER overwrite existing
	 * saved disk straps (even after [onMountingReset] promotes `edgeWarmTrusted` to
	 * `edgeGreen` in memory), and only seed edges that have no saved entry on disk yet.
	 */
	internal fun persistWarmStartOffsetsAsync(strapGamma: DoubleArray? = null) {
		val offsetsMap = trackerPositionEstimator.exportOffsetsMap()
		if (strapGamma == null) {
			if (!IkHeadingConfigManager.isValidSavedStrapOffsets(offsetsMap)) return
			persistOffsetsMapAsync(
				offsetsMap,
				"[OnlineTrackerPositionEstimator] Persisted warm-start strap offsets to ik_heading_config.yml",
			)
			return
		}
		val overwriteCopy = LinkedHashMap<String, List<Double>>(offsetsMap.size)
		val seedIfMissingCopy = LinkedHashMap<String, List<Double>>(offsetsMap.size)
		for (ed in OnlineTrackerPositionEstimator.ALL_EDGES) {
			val vals = offsetsMap[ed.name] ?: continue
			val e = ed.index
			val gam = if (e < strapGamma.size && strapGamma[e].isFinite()) strapGamma[e] else 0.0
			val keptTrusted = trackerPositionEstimator.isEdgeKeptInLastMerge(e)
			if (gam >= OnlineTrackerPositionEstimator.STRAP_GAMMA_OVERWRITE_THRESH || keptTrusted) {
				overwriteCopy[ed.name] = vals.toList()
			} else if (trackerPositionEstimator.isEdgeWarmTrusted(e) || trackerPositionEstimator.isEdgeGreen(e)) {
				seedIfMissingCopy[ed.name] = vals.toList()
			}
		}
		if (overwriteCopy.isEmpty() && seedIfMissingCopy.isEmpty()) return
		val savedAtMs = System.currentTimeMillis()
		val gen = strapResetGen
		try {
			persistExecutor.execute {
				if (strapResetGen != gen) return@execute
				updateConfig { cfg ->
					if (strapResetGen != gen) return@updateConfig
					val merged = LinkedHashMap<String, List<Double>>(cfg.savedStrapOffsets)
					var changed = false
					for ((k, v) in overwriteCopy) {
						merged[k] = v
						changed = true
					}
					for ((k, v) in seedIfMissingCopy) {
						if (!merged.containsKey(k)) {
							merged[k] = v
							changed = true
						}
					}
					if (changed && IkHeadingConfigManager.isValidSavedStrapOffsets(merged)) {
						cfg.savedStrapOffsets = merged
						cfg.savedStrapTimestampMs = savedAtMs
					}
				}
				LogManager.info("[OnlineTrackerPositionEstimator] Selectively persisted warm-start strap offsets to ik_heading_config.yml")
			}
		} catch (_: RejectedExecutionException) {
			// Shutdown already in progress; ignore late persistence request cleanly.
		}
	}

	private fun forEachLiveTracker(action: (Tracker) -> Unit) {
		skeleton.humanPoseManager.server?.allTrackers?.forEach(action)
		fillBodyTrackersScratch().forEach(action)
	}

	private fun resetAllKnownTrackersAccelPolarity(
		restoreStayAligned: Boolean,
		hideStayAligned: Boolean = false,
	) {
		val seen = IdentityHashMap<Tracker, Boolean>()
		fun handle(t: Tracker?) {
			if (t == null || seen.put(t, java.lang.Boolean.TRUE) != null) return
			if (t.accelPolarityOp != 0 || !t.accelPolarityTrusted || t.accelPolarityConfirmedQuarantine) {
				t.resetAccelPolarity()
			}
			if (restoreStayAligned) {
				t.stayAligned.hideCorrection = hideStayAligned
			}
		}
		skeleton.humanPoseManager.server?.allTrackers?.forEach { handle(it) }
		skeleton.highRateRecorder.fallbackTrackersOverride?.forEach { handle(it) }
		handle(skeleton.hipTracker)
		handle(skeleton.waistTracker)
		handle(skeleton.chestTracker)
		handle(skeleton.upperChestTracker)
		handle(skeleton.leftUpperLegTracker)
		handle(skeleton.rightUpperLegTracker)
		handle(skeleton.leftLowerLegTracker)
		handle(skeleton.rightLowerLegTracker)
		handle(skeleton.leftFootTracker)
		handle(skeleton.rightFootTracker)
		handle(skeleton.leftUpperArmTracker)
		handle(skeleton.rightUpperArmTracker)
		handle(skeleton.leftLowerArmTracker)
		handle(skeleton.rightLowerArmTracker)
		handle(skeleton.leftShoulderTracker)
		handle(skeleton.rightShoulderTracker)
		handle(skeleton.neckTracker)
		handle(skeleton.leftHandTracker)
		handle(skeleton.rightHandTracker)
	}

	internal fun syncCalibratedMountingMode(calibrated: Boolean) {
		sharkMountingCalibrated = calibrated
		autoHeading.setCalibratedMountingMode(calibrated)
		backgroundReferenceEstimator.setCalibratedMountingMode(calibrated)
	}

	private fun syncOnlineMountingEnableState() {
		if (!onlineMounting.enabled) {
			if (autoHeading.hasOmYawComp()) {
				autoHeading.setOmYawCompRad7(null)
			}
			if (backgroundReferenceEstimator.hasOmYawComp) {
				backgroundReferenceEstimator.setOmYawCompRad7(-1, null)
			}
		}
	}

	private fun copyOmYcToScratch7(): DoubleArray? {
		if (!onlineMounting.enabled) return null
		val mask = onlineMounting.copyYawCompRad7(omYcFloatScratch7)
		if (mask == 0) return null
		for (k in 0 until OnlineMountingEstimator.NUM_SLOTS) {
			omYcScratch7[k] = if ((mask and (1 shl k)) != 0) omYcFloatScratch7[k].toDouble() else 0.0
		}
		return omYcScratch7
	}

	fun applyConfigToModules(cfg: IkHeadingConfig) {
		IkThreadSchedulerHook.setLowImpactEnabled(cfg.lowImpactScheduling)
		val master = cfg.sharkEnabled
		sharkMasterEnabled = master
		val ahEn = master && cfg.autoHeadingEnabled
		val stEn = master && cfg.strapAdaptationEnabled
		val omEn = master && cfg.onlineMountingEnabled
		if (autoHeading.enabled != ahEn) autoHeading.setEnabledState(ahEn)
		autoHeading.setSeatedDriftEnabledState(master && cfg.seatedDriftEnabled)
		autoHeading.seatedLyingDrift.torsoSafetyFenceEnabled = master && cfg.seatedTorsoFenceEnabled
		if (trackerPositionEstimator.enabled != stEn) {
			trackerPositionEstimator.enabled = stEn
			trackerPositionEstimator.refreshSnapshot()
		}
		spineIkMode = IkHeadingConfig.sanitizeSpineMode(cfg.spineIkMode)
		analyticalSpine.enabled = master && cfg.rigidSpineIkEnabled
		highDisturbanceFilter.enabled = master && cfg.poseDisagreementGuardEnabled
		onlineMounting.enabled = omEn
		if (!omEn) {
			autoHeading.setOmYawCompRad7(null)
			backgroundReferenceEstimator.setOmYawCompRad7(-1, null)
		}
		trackerAccelPolarityMonitor.enabled = master
		val bgEffectiveEnabled = master && cfg.backgroundReferenceEstimatorEnabled && (ahEn || stEn || omEn)
		backgroundReferenceEstimator.setEnabledState(bgEffectiveEnabled)
		syncCalibratedMountingMode(cfg.sharkMountingCalibrated)
		if (!bgEffectiveEnabled) {
			autoHeading.clearBackgroundDelta()
			trackerPositionEstimator.clearBackgroundState()
			onlineMounting.clearBackgroundState()
			lastSyncedOnlineStrapVer = -1L
		}
		if (!master) {
			frontEndBus.resetContinuity()
			postureState.onPauseOrRecenter()
			highDisturbanceFilter.clearDampedState()
			analyticalSpine.reset()
			hmdRecenterGuard.reset()
			trackerAccelPolarityMonitor.reset()
			val hide = skeleton.humanPoseManager.server?.configManager?.vrConfig?.stayAlignedConfig?.hideYawCorrection ?: false
			resetAllKnownTrackersAccelPolarity(restoreStayAligned = true, hideStayAligned = hide)
		} else if (!(ahEn || stEn || omEn || cfg.poseDisagreementGuardEnabled)) {
			frontEndBus.resetContinuity()
			postureState.reset()
		}
	}

	/**
	 * Suppress stock StayAligned ONLY when AutoHeading is truly operational (enabled, not paused,
	 * weights loaded, and all required 9 IMUs + 6-DoF HEAD tracker present).
	 */
	fun shouldPauseStockStayAligned(): Boolean = sharkMasterEnabled && autoHeading.isOperational(skeleton)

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
	 * Zero-allocation lookup of [OnlineMountingEstimator]'s currently applied mounting yaw offset
	 * (rad) for [tracker]'s canonical slot `0..6`, used during calibrated `resetTrackersYaw` so
	 * `resetYaw` injects `mHat` into `yawFix` without mutating `yawResetOffsetRad`.
	 */
	fun getOnlineMountYawResetOffsetRad(tracker: Tracker?): Float {
		if (!sharkMasterEnabled || tracker == null || !tracker.status.sendData || !onlineMounting.enabled) return 0f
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

			else -> -1
		}
		if (slot < 0) return 0f
		val rad = (onlineMounting.getAppliedMountOffsetDeg(slot) * IkDefaults.DEG_TO_RAD).toFloat()
		return if (abs(rad) > 1e-5f) rad else 0f
	}

	/**
	 * Zero-allocation lookup of SHARK AutoHeading + OnlineMounting yaw-compensation currently
	 * applied downstream bone yaw (rad) for [tracker]'s canonical slot, or 0f if inactive or
	 * non-SHARK. Allows StayAligned on non-SHARK child/neighbor slots (feet, neck, separate
	 * upper chest) to see SHARK-corrected parent headings.
	 */
	fun getDownstreamYawRadForTracker(tracker: Tracker?): Float {
		if (!sharkMasterEnabled || tracker == null || !tracker.status.sendData) return 0f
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
		if (slot < 0) return 0f
		val ahRad = if (autoHeading.isApplyingLive()) autoHeading.getAppliedYawRad(slot) else 0f
		val omRad = if (slot < OnlineMountingEstimator.NUM_SLOTS) onlineMounting.getYawCompRad(slot) else 0f
		return ahRad + omRad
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
		syncOnlineMountingEnableState()

		if (skeleton.getPauseTracking()) {
			hmdRecenterGuard.reset()
			highDisturbanceFilter.reset()
			frontEndBus.resetContinuity()
			postureState.onPauseOrRecenter()
			trackerAccelPolarityMonitor.onPauseTracking()
			liveSwapMonitor.setPausedForTracking(true)
			autoHeading.setPausedForTrackingState(true)
			backgroundReferenceEstimator.setPausedForTrackingState(true)
			mounting.onTrackingPausedOrHmdOutage()
			proportions.onTrackingPausedOrHmdOutage()
			firstTimeSetup.onTrackingPausedOrHmdOutage()
			return
		}
		if (autoHeading.pausedForTracking) {
			onUnpauseTracking()
		}
		var setupCapturing = firstTimeSetup.isCapturing
		val sharkMaster = sharkMasterEnabled
		val anyPrePoseEnabled = sharkMaster &&
			(
				autoHeading.enabled ||
					trackerPositionEstimator.enabled ||
					highDisturbanceFilter.enabled ||
					onlineMounting.enabled
				)
		if (anyPrePoseEnabled) {
			stepHmdRecenterGuard(nowNs)
		} else {
			if (!hmdGuardResetClean) {
				hmdRecenterGuard.reset()
				autoHeading.onHmdStabilizing(false)
				backgroundReferenceEstimator.setHmdStabilizingState(false)
				hmdGuardResetClean = true
			}
			if (!mounting.isActive &&
				proportions.captureState != PhysicsProportionsCalibrator.CaptureState.CAPTURING &&
				!setupCapturing &&
				activeCalibKind == null
			) {
				return
			}
		}

		val calibKind = activeCalibKind
		if (calibKind != null) {
			if (calibStartNs == 0L) calibStartNs = nowNs
			if (nowNs - calibStartNs >= maxCalibDurationNsForTest) {
				triggerAutoStopCalibration(calibKind)
				setupCapturing = firstTimeSetup.isCapturing
			}
		}

		val hmdStabilizing = hmdRecenterGuard.isStabilizing
		autoHeading.onHmdStabilizing(hmdStabilizing)
		backgroundReferenceEstimator.setHmdStabilizingState(hmdStabilizing)

		val head = skeleton.headTracker
		val hmdLiveOk = !hmdStabilizing &&
			head != null &&
			head.status.sendData &&
			head.hasPosition &&
			head.hasRotation &&
			(head.lastDataTickNs <= 0L || (nowNs - head.lastDataTickNs) * 1e-6 <= 100.0)
		if (mounting.isActive) {
			if (hmdLiveOk) {
				mounting.tickFromSkeleton(skeleton, nowNs)
			} else {
				mounting.onTrackingPausedOrHmdOutage()
			}
		} else if (sharkMaster) {
			if (!hmdStabilizing) {
				if (anyPrePoseEnabled) {
					frontEndBus.updateFromSkeleton(skeleton, nowNs)
					postureState.updateFromSkeleton(
						skeleton = skeleton,
						nowNs = nowNs,
						hmdOffHeadIn = null,
						sharedBus = frontEndBus,
					)
				}
				if (anyPrePoseEnabled && !pausedByAutoBone && !pausedByMounting && !setupCapturing) {
					val polarityChangedMask = trackerAccelPolarityMonitor.updateFromSkeleton(
						skeleton = skeleton,
						nowNs = nowNs,
						sharedBus = frontEndBus,
					)
					if (polarityChangedMask != 0) {
						onAccelPolarityStateChanged(polarityChangedMask)
					}
				}
				val needSvf = autoHeading.enabled || trackerPositionEstimator.enabled
				if (needSvf) {
					trackerPositionEstimator.updateFromSkeleton(
						skeleton = skeleton,
						nowNs = nowNs,
						sharedBus = frontEndBus,
						sharedPosture = postureState,
					)
				}
				if (autoHeading.enabled) {
					autoHeading.ingestPreHeadingFromSkeleton(
						skeleton = skeleton,
						nowNs = nowNs,
						sharedPosture = postureState,
					)
				}
				if (onlineMounting.enabled && !pausedByAutoBone && !pausedByMounting && !setupCapturing) {
					onlineMounting.ingestFromSkeleton(
						skeleton = skeleton,
						nowNs = nowNs,
						autoHeading = autoHeading,
						disturbanceFilter = highDisturbanceFilter,
						trackerPositionEstimator = trackerPositionEstimator,
						sharedPosture = postureState,
					)
				}
				if (backgroundReferenceEstimator.enabled && !pausedByAutoBone && !pausedByMounting && !setupCapturing) {
					if (trackerPositionEstimator.enabled) {
						syncOnlineStrapSnapshotToBgRefIfNeeded()
					}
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
							val reanchorMask = trackerPositionEstimator.consumePendingBgPriorReanchorMask()
							if (reanchorMask != 0) {
								backgroundReferenceEstimator.requestStrapPriorReanchor(reanchorMask)
								syncOnlineStrapSnapshotToBgRefIfNeeded()
							}
						}
						if (autoHeading.enabled && tickDtS > 0.0) {
							trackerPositionEstimator.copyOnlineGreenMinEig9(otpeGreenMinEigScratch9)
							autoHeading.stepBackgroundHeadingFusion(
								bgRes = bgRes,
								nowSec = backgroundReferenceEstimator.getSimTimeSec(nowNs),
								dtS = tickDtS,
								otpeGreenMinEig = otpeGreenMinEigScratch9,
								omYcRad7 = copyOmYcToScratch7(),
							)
						}
						if (onlineMounting.enabled && tickDtS > 0.0) {
							onlineMounting.applyBackgroundMountEstimate(bgRes, tickDtS, true)
						}
					}
				}
			} else if (autoHeading.enabled) {
				autoHeading.ingestPreHeadingFromSkeleton(
					skeleton = skeleton,
					nowNs = nowNs,
					sharedPosture = postureState,
				)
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
		if (proportions.captureState == PhysicsProportionsCalibrator.CaptureState.CAPTURING) {
			if (hmdLiveOk) {
				proportions.captureTickFromSkeleton(skeleton, nowNs)
			} else {
				proportions.onTrackingPausedOrHmdOutage()
			}
		}
		if (setupCapturing) {
			if (hmdLiveOk) {
				firstTimeSetup.captureTickFromSkeleton(skeleton, nowNs)
			} else {
				firstTimeSetup.onTrackingPausedOrHmdOutage()
			}
		}
	}

	private fun syncOnlineStrapSnapshotToBgRefIfNeeded() {
		val curVer = trackerPositionEstimator.getOnlineStrapVersion()
		if (curVer != lastSyncedOnlineStrapVer) {
			val lockedMask = trackerPositionEstimator.copyOnlineStrapSnapshot(otpeOnlineUHatBuf)
			backgroundReferenceEstimator.setFrozenOnlineStrapEstimates(otpeOnlineUHatBuf, lockedMask)
			lastSyncedOnlineStrapVer = curVer
		}
	}

	internal fun onAccelPolarityStateChanged(changedMask: Int) {
		val sepWaist = IkDefaults.liveTracker(skeleton.hipTracker) != null &&
			IkDefaults.liveTracker(skeleton.waistTracker) != null
		for (j in 0 until IkDefaults.NUM_IMUS) {
			if ((changedMask and (1 shl j)) == 0) continue
			frontEndBus.resetSlot(j)
			if (j == 0 && !sepWaist) {
				frontEndBus.resetSlot(1)
			}
			trackerPositionEstimator.resetEdgesTouchingSlot(j, preservePrior = true)
			highDisturbanceFilter.clearSlotState(j)
		}
		trackerPositionEstimator.bumpMountEpochForPolarityFix()
		autoHeading.onMountingReset(yawResetIncluded = false)
		backgroundReferenceEstimator.onMountingReset(yawResetIncluded = false)
		lastSyncedOnlineStrapVer = -1L
		liveSwapMonitor.reset()
		onlineMounting.onYawOrRecenterPause()
	}

	private fun stepHmdRecenterGuard(nowNs: Long) {
		hmdGuardResetClean = false
		val wasStabilizing = hmdRecenterGuard.isStabilizing
		val bodyTrackers = fillBodyTrackersScratch()
		var hrgLHand = skeleton.leftHandTracker
		var hrgRHand = skeleton.rightHandTracker
		if (hrgCachedLeftHand?.status?.sendData != true) hrgCachedLeftHand = null
		if (hrgCachedRightHand?.status?.sendData != true) hrgCachedRightHand = null
		val fbRef = skeleton.highRateRecorder.fallbackTrackersOverride
		val needResolve = (hrgLHand == null || hrgRHand == null) &&
			(fbRef !== hrgLastFallbackRef || hrgLastCtrlResolveNs == 0L || nowNs < hrgLastCtrlResolveNs || (nowNs - hrgLastCtrlResolveNs) >= 1_000_000_000L)
		if (needResolve) {
			hrgLastFallbackRef = fbRef
			hrgLastCtrlResolveNs = nowNs
			if (fbRef != null || skeleton.humanPoseManager.server != null) {
				val resolvedL = if (hrgLHand == null) {
					HighRateRecorder.resolveControllerTracker(skeleton, wantLeft = true, exclude = hrgRHand)
				} else {
					null
				}
				hrgCachedLeftHand = resolvedL
				val resolvedR = if (hrgRHand == null) {
					HighRateRecorder.resolveControllerTracker(skeleton, wantLeft = false, exclude = hrgLHand ?: resolvedL)
				} else {
					null
				}
				hrgCachedRightHand = resolvedR
			} else {
				hrgCachedLeftHand = null
				hrgCachedRightHand = null
			}
		}
		if (hrgLHand == null) hrgLHand = hrgCachedLeftHand
		if (hrgRHand == null) hrgRHand = hrgCachedRightHand
		if (hrgLHand != null && hrgLHand === hrgRHand) hrgRHand = null

		val recenterEv = hmdRecenterGuard.update(skeleton.headTracker, bodyTrackers, nowNs, hrgLHand, hrgRHand)
		if (recenterEv == HmdRecenterGuard.Event.RECENTER_SHIFT) {
			skeleton.highRateRecorder.onRecenterShiftEvent(
				deltaYawDeg = hmdRecenterGuard.lastDeltaYawRad * (180.0 / PI),
				dpM = hmdRecenterGuard.lastCommitDpM,
				dRotDeg = hmdRecenterGuard.lastCommitDRotDeg,
				shiftedImuCount = hmdRecenterGuard.lastCommitShiftedCount,
				source = "HmdRecenterGuard",
			)
			frontEndBus.resetContinuity()
			postureState.onPauseOrRecenter()
			trackerAccelPolarityMonitor.onFullReset()
			trackerPositionEstimator.onYawReset(warmupS = HmdRecenterGuard.RETURN_DEBOUNCE_S)
			autoHeading.onPlayspaceYawShift()
			backgroundReferenceEstimator.onRecenterShift()
			sessionShiftDetector.onPlayspaceYawShift()
			highDisturbanceFilter.onYawOrRecenterReset()
			onlineMounting.onYawOrRecenterPause()
		} else if (recenterEv != HmdRecenterGuard.Event.NONE && !wasStabilizing) {
			frontEndBus.resetContinuity()
			postureState.onPauseOrRecenter()
			trackerAccelPolarityMonitor.onPauseTracking()
			trackerPositionEstimator.onYawReset(warmupS = HmdRecenterGuard.RETURN_DEBOUNCE_S)
			highDisturbanceFilter.onYawOrRecenterReset()
			onlineMounting.onYawOrRecenterPause()
		} else if (hmdRecenterGuard.isStabilizing && !wasStabilizing) {
			frontEndBus.resetContinuity()
			postureState.onPauseOrRecenter()
			trackerAccelPolarityMonitor.onPauseTracking()
			highDisturbanceFilter.onYawOrRecenterReset()
			onlineMounting.onYawOrRecenterPause()
		}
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
		if (!sharkMasterEnabled || (!autoHeading.enabled && !highDisturbanceFilter.enabled && !onlineMounting.enabled)) {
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
		frontEndBus.resetContinuity()
		postureState.onPauseOrRecenter()
		trackerAccelPolarityMonitor.onPauseTracking()
		liveSwapMonitor.setPausedForTracking(true)
		autoHeading.setPausedForTrackingState(true)
		backgroundReferenceEstimator.onPauseTracking()
		mounting.onTrackingPausedOrHmdOutage()
		proportions.onTrackingPausedOrHmdOutage()
		firstTimeSetup.onTrackingPausedOrHmdOutage()
	}

	fun onUnpauseTracking() {
		hmdRecenterGuard.reset()
		highDisturbanceFilter.reset()
		frontEndBus.resetContinuity()
		postureState.onPauseOrRecenter()
		trackerAccelPolarityMonitor.onPauseTracking()
		trackerPositionEstimator.onYawReset()
		autoHeading.onUnpauseTracking()
		backgroundReferenceEstimator.onUnpauseTracking()
		sessionShiftDetector.onUnpauseTracking()
		liveSwapMonitor.onUnpauseTracking()
		onlineMounting.onYawOrRecenterPause()
		mounting.onTrackingPausedOrHmdOutage()
		proportions.onTrackingPausedOrHmdOutage()
		firstTimeSetup.onTrackingPausedOrHmdOutage()
	}

	@JvmOverloads
	fun applySpineIk(nowNs: Long = System.nanoTime()) {
		if (!sharkMasterEnabled || skeleton.getPauseTracking()) return
		analyticalSpine.update(nowNs)
	}

	fun isSpineIkActive(): Boolean = sharkMasterEnabled && analyticalSpine.isActive

	/** True only when [applySpineIk] modified spine bones on the latest tick (skips redundant 2nd constraint walk when idle). */
	fun didSpineIkModifyBones(): Boolean = sharkMasterEnabled && analyticalSpine.didModifyBonesLastTick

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
		syncCalibratedMountingMode(false)
		frontEndBus.resetContinuity()
		postureState.onPauseOrRecenter()
		trackerAccelPolarityMonitor.onFullReset()
		trackerPositionEstimator.onMountingOrFullReset(skeleton)
		autoHeading.onFullReset()
		backgroundReferenceEstimator.setBoneOffsetsFromSkeleton(skeleton)
		backgroundReferenceEstimator.onFullReset()
		lastSyncedOnlineStrapVer = -1L
		sessionShiftDetector.onFullReset()
		liveSwapMonitor.reset()
		liveSwapDismissed = false
		lastSwapDispatchNs = 0L
		highDisturbanceFilter.reset()
		analyticalSpine.reset()
		mounting.clearLastResult()
		mountRecMeta = EMPTY_REC_META
		mountingResetGen++
		onlineMounting.reset()
		clearSavedMountingOffsetsAndSetProvenance(false)
		latestSnapshot = buildSnapshot()
	}

	@JvmOverloads
	fun onMountingReset(yawResetIncluded: Boolean = true) {
		onMountingReset(clearMountingResult = true, yawResetIncluded = yawResetIncluded, sharkCalibrated = false)
	}

	internal fun onMountingReset(
		clearMountingResult: Boolean,
		yawResetIncluded: Boolean,
		sharkCalibrated: Boolean,
	) {
		// Sync calibrated mounting provenance BEFORE module reset hooks so AutoHeadingRecovery
		// and BackgroundReferenceEstimator enter the new mounting epoch in strict lockstep.
		syncCalibratedMountingMode(sharkCalibrated)
		frontEndBus.resetContinuity()
		postureState.onPauseOrRecenter()
		trackerAccelPolarityMonitor.onFullReset()
		trackerPositionEstimator.onMountingOrFullReset(skeleton)
		autoHeading.onMountingReset(yawResetIncluded = yawResetIncluded)
		backgroundReferenceEstimator.setBoneOffsetsFromSkeleton(skeleton)
		backgroundReferenceEstimator.onMountingReset(yawResetIncluded = yawResetIncluded)
		lastSyncedOnlineStrapVer = -1L
		sessionShiftDetector.onMountingReset()
		liveSwapMonitor.reset()
		liveSwapDismissed = false
		lastSwapDispatchNs = 0L
		highDisturbanceFilter.reset()
		analyticalSpine.reset()
		if (clearMountingResult) {
			if (mounting.isActive) {
				if (activeCalibKind == "mounting") stopAndFlushAutoCalib()
				mounting.cancel()
				pausedByMounting = false
				syncCalibrationPause()
			}
			mounting.clearLastResult()
			mountRecMeta = EMPTY_REC_META
		}
		mountingResetGen++
		onlineMounting.reset()
		clearSavedMountingOffsetsAndSetProvenance(sharkCalibrated)
		latestSnapshot = buildSnapshot()
	}

	private fun clearSavedMountingOffsetsAndSetProvenance(sharkCalibrated: Boolean) {
		val cur = configManager.config
		if (cur.savedMountingOffsetsDeg.isNotEmpty() ||
			cur.savedMountingTimestampMs != 0L ||
			cur.sharkMountingCalibrated != sharkCalibrated
		) {
			updateConfig { cfg ->
				cfg.savedMountingOffsetsDeg.clear()
				cfg.savedMountingTimestampMs = 0L
				cfg.sharkMountingCalibrated = sharkCalibrated
			}
		}
	}

	fun onYawReset() {
		frontEndBus.resetContinuity()
		postureState.onPauseOrRecenter()
		trackerAccelPolarityMonitor.onFullReset()
		trackerPositionEstimator.onYawReset()
		autoHeading.onYawReset()
		backgroundReferenceEstimator.onYawReset()
		sessionShiftDetector.onYawReset()
		highDisturbanceFilter.onYawOrRecenterReset()
		onlineMounting.onYawReset(latchYawComp = !sharkMountingCalibrated)
		val yc7 = copyOmYcToScratch7()
		autoHeading.setOmYawCompRad7(yc7)
		backgroundReferenceEstimator.setOmYawCompRad7(backgroundReferenceEstimator.currentRc, yc7)
		latestSnapshot = buildSnapshot()
	}

	@JvmOverloads
	fun onTapImpulse(slot: Int, holdSec: Double = 1.5) {
		highDisturbanceFilter.onTapImpulse(slot, holdSec)
	}

	fun setPausedForAutoBone(paused: Boolean) {
		pausedByAutoBone = paused
		syncCalibrationPause()
	}

	private var lastCalibrationPaused: Boolean = false

	private fun syncCalibrationPause() {
		val paused = pausedByAutoBone || pausedByMounting
		if (paused) {
			frontEndBus.resetContinuity()
			postureState.onPauseOrRecenter()
			trackerAccelPolarityMonitor.onPauseTracking()
		} else if (lastCalibrationPaused) {
			frontEndBus.resetContinuity()
			postureState.onPauseOrRecenter()
		}
		lastCalibrationPaused = paused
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
		sharkEnabled: Boolean? = null,
	): IkStatusSnapshot {
		val updated = updateConfig { cfg ->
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
			if (sharkEnabled != null) cfg.sharkEnabled = sharkEnabled
		}
		applyConfigToModules(updated)
		return forceRefreshSnapshot()
	}

	fun resetStrapsCold(): IkStatusSnapshot {
		strapResetGen++
		trackerPositionEstimator.resetCold(skeleton)
		backgroundReferenceEstimator.onStrapColdReset()
		lastSyncedOnlineStrapVer = -1L
		updateConfig { cfg ->
			cfg.savedStrapOffsets.clear()
			cfg.savedStrapTimestampMs = 0L
		}
		return forceRefreshSnapshot()
	}

	private fun cancelOtherCalibrations(except: String? = null) {
		if (except != "mounting" && mounting.isActive) {
			mounting.cancel()
			pausedByMounting = false
		}
		if (except != "proportions" && proportions.captureState == PhysicsProportionsCalibrator.CaptureState.CAPTURING) {
			proportions.cancelCapture()
			pausedByAutoBone = false
		}
		if (except != "setup" && !firstTimeSetup.isIdle) {
			firstTimeSetup.cancel()
			pausedByAutoBone = false
		}
	}

	fun resetAllLearnedState(): IkStatusSnapshot {
		stopAndFlushAutoCalib()
		cancelOtherCalibrations()
		proportions.cancelCapture()
		firstTimeSetup.cancel()
		pausedByAutoBone = false
		pausedByMounting = false
		syncCalibrationPause()
		propRecMeta = EMPTY_REC_META
		mountRecMeta = EMPTY_REC_META
		setupRecMeta = EMPTY_REC_META
		strapResetGen++
		mountingResetGen++
		updateConfig { cfg ->
			cfg.savedStrapTimestampMs = 0L
			cfg.savedStrapOffsets.clear()
			cfg.savedMountingTimestampMs = 0L
			cfg.savedMountingOffsetsDeg.clear()
			cfg.sharkMountingCalibrated = false
		}
		syncCalibratedMountingMode(false)
		liveSwapDismissed = false
		lastSwapDispatchNs = 0L
		trackerPositionEstimator.resetCold(skeleton)
		trackerPositionEstimator.captureCurrentMountRotFix(skeleton)
		autoHeading.onFullReset()
		backgroundReferenceEstimator.setBoneOffsetsFromSkeleton(skeleton)
		backgroundReferenceEstimator.onFullReset()
		lastSyncedOnlineStrapVer = -1L
		onlineMounting.reset()
		highDisturbanceFilter.reset()
		analyticalSpine.resetAllIncludingStandingHeight()
		sessionShiftDetector.resetSession()
		liveSwapMonitor.reset()
		hmdRecenterGuard.reset()
		frontEndBus.reset()
		postureState.reset()
		trackerAccelPolarityMonitor.reset()
		resetAllKnownTrackersAccelPolarity(restoreStayAligned = false)
		mounting.clearLastResult()
		return forceRefreshSnapshot()
	}

	fun buildSupportSummary(): String {
		val cfg = configManager.config
		val vrCfg = skeleton.humanPoseManager.server?.configManager?.vrConfig
		val rawFt = vrCfg?.filters?.type ?: "unknown"
		val filterType = if (rawFt == "none" || rawFt == "smoothing" || rawFt == "prediction" || rawFt == "unknown") rawFt else "other"
		val filterAmount = String.format(Locale.US, "%.2f", vrCfg?.filters?.amount ?: 0f)
		val yawSmooth = String.format(Locale.US, "%.2f", vrCfg?.resetsConfig?.yawResetSmoothTime ?: 0f)
		val filterWarn = computeFilteringWarning()
		val imus = ContinuousMountingCalibrator.getSkeletonTrackers(skeleton)
		val activeImus = imus.count { it != null && it.status.sendData }
		val fb = skeleton.highRateRecorder.fallbackTrackersOverride ?: skeleton.humanPoseManager.server?.allTrackers
		val head = skeleton.headTracker?.takeIf { it.status.sendData }
		val lHand = HighRateRecorder.resolveControllerTracker(skeleton, true, skeleton.rightHandTracker, fb)
		val rHand = HighRateRecorder.resolveControllerTracker(skeleton, false, lHand, fb)
		fun modelOf(tr: Tracker?) = if (tr == null) "none" else HighRateRecorder.classifyDeviceModel(tr.displayName, tr.name, tr.device?.name, tr.device?.manufacturer)
		val bgSnap = backgroundReferenceEstimator.getSnapshot()
		val bgState = if (!bgSnap.enabled) {
			"OFF"
		} else if (bgSnap.valid) {
			"VALID"
		} else if (bgSnap.running) {
			"WARMING"
		} else {
			"IDLE"
		}
		val safeServerVersion = HighRateRecorder.serverVersion.trim().let { raw ->
			if (raw.isEmpty()) {
				"unknown"
			} else {
				buildString(raw.length) {
					for (ch in raw) {
						append(if (ch.code in 0x20..0x7E) ch else '_')
					}
				}
			}
		}
		val quarantined = Integer.bitCount(trackerAccelPolarityMonitor.accelTrustedMask.inv() and 0x1FF)
		return buildString(1024) {
			appendLine("SHARK Support Summary")
			appendLine("serverVersion=$safeServerVersion recorderVersion=${HighRateRecorder.RECORDER_VERSION} osFamily=${HighRateRecorder.classifyOsFamily()}")
			appendLine("settings: sharkEnabled=${cfg.sharkEnabled} autoHeading=${cfg.autoHeadingEnabled} strapAdapt=${cfg.strapAdaptationEnabled} spineIk=${cfg.rigidSpineIkEnabled} k9Guard=${cfg.poseDisagreementGuardEnabled} onlineMount=${cfg.onlineMountingEnabled} seatedDrift=${cfg.seatedDriftEnabled} bgRef=${cfg.backgroundReferenceEstimatorEnabled} lowImpact=${cfg.lowImpactScheduling} stayAligned=${vrCfg?.stayAlignedConfig?.enabled ?: false}")
			appendLine("filtering: type=$filterType amount=$filterAmount yawResetSmoothTime=$yawSmooth warning=$filterWarn")
			appendLine("topology: activeImus=$activeImus hmd=${modelOf(head)} leftController=${modelOf(lHand)} rightController=${modelOf(rHand)}")
			appendLine("imuTrackers:")
			for (i in 0 until HighRateRecorder.N_IMU) {
				val tr = imus[i]?.takeIf { it.status.sendData } ?: continue
				val dev = tr.device
				val proto = (dev as? UDPDevice)?.protocolVersion ?: 0
				appendLine("  slot=$i role=${HighRateRecorder.IMU_NAMES[i]} trackerId=${resolveAnonymizedTrackerId(tr)} connClass=${HighRateRecorder.classifyConnectionClass(dev)} imuType=${tr.imuType?.name ?: "UNKNOWN"} magStatus=${tr.magStatus.name} boardClass=${HighRateRecorder.classifyBoardClass(dev?.boardType)} fw=${HighRateRecorder.sanitizeFirmwareVersion(dev?.firmwareVersion)} proto=$proto trackerNum=${tr.trackerNum}")
			}
			append("status: ahOperational=${shouldPauseStockStayAligned()} bgRefState=$bgState shiftDetected=${sessionShiftDetector.snapshot().shiftDetected} swapDetected=${liveSwapMonitor.activeAlert != null && !liveSwapDismissed} accelPolarityQuarantined=$quarantined filteringWarning=$filterWarn")
		}
	}

	private fun toCalibRecMeta(info: HighRateRecorder.CalibRecordingInfo?, autoStopped: Boolean): CalibRecMeta = if (info == null && !autoStopped) EMPTY_REC_META else CalibRecMeta(info?.path, info?.fileName, info?.bytes ?: 0L, autoStopped)

	private fun startAutoCalibTracking(kind: String) {
		stopAndFlushAutoCalib()
		when (kind) {
			"proportions" -> propRecMeta = EMPTY_REC_META
			"mounting" -> mountRecMeta = EMPTY_REC_META
			"setup" -> setupRecMeta = EMPTY_REC_META
		}
		activeCalibKind = kind
		calibStartNs = 0L
		val dirOverride = autoCalibDirOverrideForTest
		if (skeleton.humanPoseManager.server != null || dirOverride != null) {
			skeleton.highRateRecorder.startCalibRecording(kind, dirOverride ?: skeleton.highRateRecorder.outputDir)
		}
	}

	private fun stopAndFlushAutoCalib(): HighRateRecorder.CalibRecordingInfo? {
		activeCalibKind = null
		calibStartNs = 0L
		return skeleton.highRateRecorder.stopCalibRecording()
	}

	private fun triggerAutoStopCalibration(kind: String) {
		try {
			when (kind) {
				"proportions" -> stopProportionsInternal(autoStopped = true)
				"mounting" -> stopMountingInternal(autoStopped = true)
				"setup" -> stopFirstTimeSetupInternal(autoStopped = true)
				else -> stopAndFlushAutoCalib()
			}
			forceRefreshSnapshot()
		} catch (t: Throwable) {
			LogManager.severe("[IkHeadingManager] Auto-stop calibration ($kind) failed: ${t.message}")
			runCatching { stopAndFlushAutoCalib() }
			pausedByAutoBone = false
			pausedByMounting = false
			syncCalibrationPause()
		}
	}

	private fun stopProportionsInternal(autoStopped: Boolean) {
		if (proportions.captureState != PhysicsProportionsCalibrator.CaptureState.CAPTURING) return
		val recInfo = stopAndFlushAutoCalib()
		propRecMeta = toCalibRecMeta(recInfo, autoStopped)
		try {
			// Ignore stale pre-reset legTweaks.floorLevel (from uncalibrated feet); VR floor is 0.0 (matches FirstTimeSetupCalibrator)
			val floorY = 0.0
			val otpeCtx = ContinuousMountingCalibrator.extractOtpePriorContext(trackerPositionEstimator)
			proportions.stopAndSolve(
				hpm = skeleton.humanPoseManager,
				yFloorM = floorY,
				uNomPriors = otpeCtx.uNomPriors,
				usingLearnedU = otpeCtx.usingLearnedU,
				priorValidMask = otpeCtx.priorValidMask,
				priorRRightOldQ4 = otpeCtx.priorRRightOldQ4,
				priorHasMnt = otpeCtx.priorHasMnt,
			)
		} finally {
			setPausedForAutoBone(false)
		}
	}

	private fun seedLiveAccelPolarityFromCalibration(
		o24Idx: IntArray?,
		quarantinedMask: Int,
		evaluatedMask: Int,
		rawSlotForCanonical: IntArray?,
		rolesSwappedToCanonical: Boolean,
		bindingSnapshot: PolarityBindingSnapshot? = null,
	): Int {
		if (!sharkMasterEnabled) return 0
		var changedMask = if (rolesSwappedToCanonical) {
			trackerAccelPolarityMonitor.syncBindingsFromSkeleton(skeleton)
		} else {
			0
		}
		if (o24Idx == null || evaluatedMask == 0) return changedMask
		val skelTrackers = ContinuousMountingCalibrator.getSkeletonTrackers11(skeleton)
		val maxC = min(o24Idx.size, skelTrackers.size)
		for (c in 0 until maxC) {
			val bit = 1 shl c
			if ((evaluatedMask and bit) == 0) continue
			val targetSlot = if (rolesSwappedToCanonical || rawSlotForCanonical == null || c !in rawSlotForCanonical.indices) {
				c
			} else {
				rawSlotForCanonical[c]
			}
			if (targetSlot !in skelTrackers.indices) continue
			val tr = skelTrackers[targetSlot] ?: continue
			if (!IkDefaults.isPhysicalImuWithAccel(tr)) continue
			val rawIdx = if (rawSlotForCanonical != null && c in rawSlotForCanonical.indices) rawSlotForCanonical[c] else c
			if (bindingSnapshot != null && rawIdx in bindingSnapshot.trackers.indices) {
				val snapTr = bindingSnapshot.trackers[rawIdx]
				if (snapTr != null &&
					(
						snapTr !== tr ||
							tr.accelPolarityHwGen != bindingSnapshot.hwGen[rawIdx] ||
							trackerProtocolVersion(tr) != bindingSnapshot.protoVer[rawIdx]
						)
				) {
					continue
				}
			}
			val isQuar = (quarantinedMask and bit) != 0
			val ikDefaultsOp = if (isQuar) IkDefaults.O24_IDENTITY else IkDefaults.ikMathO24ToIkDefaultsO24(o24Idx[c])
			val prevOp = tr.accelPolarityOp
			val prevTrusted = tr.accelPolarityTrusted
			val prevCQuar = tr.accelPolarityConfirmedQuarantine
			if (targetSlot < IkDefaults.NUM_IMUS) {
				trackerAccelPolarityMonitor.seedCalibratedPolarity(
					slot = targetSlot,
					tracker = tr,
					ikDefaultsOp = ikDefaultsOp,
					quarantined = isQuar,
					evaluated = true,
				)
				if (tr.accelPolarityOp != prevOp ||
					tr.accelPolarityTrusted != prevTrusted ||
					tr.accelPolarityConfirmedQuarantine != prevCQuar
				) {
					changedMask = changedMask or (1 shl targetSlot)
				}
			} else {
				tr.accelPolarityOp = ikDefaultsOp
				tr.accelPolarityTrusted = !isQuar
				tr.accelPolarityConfirmedQuarantine = isQuar
			}
		}
		return changedMask
	}

	@JvmOverloads
	fun handleProportionsAction(
		action: String,
		applyMounting: Boolean = true,
		applySwaps: Boolean = false,
	): IkStatusSnapshot {
		when (action.lowercase()) {
			"start" -> {
				cancelOtherCalibrations("proportions")
				setPausedForAutoBone(true)
				proportions.startCapture()
				startAutoCalibTracking("proportions")
			}

			"stop" -> stopProportionsInternal(autoStopped = false)

			"cancel" -> {
				stopAndFlushAutoCalib()
				propRecMeta = EMPTY_REC_META
				proportions.cancelCapture()
				setPausedForAutoBone(false)
				sessionShiftDetector.onUnpauseTracking()
			}

			"apply" -> {
				val prop = proportions.lastProposal
				val doSwaps = applySwaps && (prop?.swapCandidates?.isNotEmpty() == true)
				val warmStart = proportions.getLastSolvedStrapWarmStart(rolesSwappedToCanonical = doSwaps)
				val strapGamma = proportions.getLastSolvedStrapGamma()
				val rawSlotMap = proportions.getLastRawSlotForCanonical()
				val qMask = proportions.getLastAccelPolarityQuarantinedMask()
				val o24Idx = prop?.accelPolarityO24Idx
				val evalMask = prop?.accelPolarityEvaluatedMask ?: 0
				val polSnap = proportions.getLastPolarityBindingSnapshot()
				val hadMount = prop?.mountingAvailable == true
				val preSlots = if (doSwaps) ContinuousMountingCalibrator.getSkeletonTrackers(skeleton) else null
				if (proportions.applyLastProposal(skeleton, applyMounting = applyMounting, applySwaps = doSwaps)) {
					val didSwap = proportions.lastAppliedRolesSwapped
					propRecMeta = EMPTY_REC_META
					trackerPositionEstimator.setNominalPriorsFromSkeleton(skeleton)
					backgroundReferenceEstimator.setBoneOffsetsFromSkeleton(skeleton)
					val didMountingReset = (applyMounting && hadMount) || didSwap
					if (applyMounting && hadMount) {
						val mntOut = proportions.getLastMountingOutcomeForMerge()
						applySolvedStrapWarmStartAndPersist(warmStart, strapGamma, rawSlotMap, didSwap, qMask, mntOut)
					} else if (didSwap) {
						if (preSlots != null) {
							val postSlots = ContinuousMountingCalibrator.getSkeletonTrackers(skeleton)
							for (k in preSlots.indices) {
								if (preSlots[k] !== postSlots[k]) {
									trackerPositionEstimator.resetEdgesTouchingSlot(k)
								}
							}
						}
						onMountingReset(clearMountingResult = true, yawResetIncluded = true, sharkCalibrated = false)
					} else {
						analyticalSpine.reset()
					}
					val polChangedMask = seedLiveAccelPolarityFromCalibration(o24Idx, qMask, evalMask, rawSlotMap, didSwap, polSnap)
					if (!didMountingReset && polChangedMask != 0) {
						onAccelPolarityStateChanged(polChangedMask)
					}
				}
			}

			"dismiss" -> {
				updateConfig { it.proportionsPromptDismissed = true }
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

	private fun stopMountingInternal(autoStopped: Boolean, applySwaps: Boolean = false) {
		if (!mounting.isActive) return
		val recInfo = stopAndFlushAutoCalib()
		mountRecMeta = toCalibRecMeta(recInfo, autoStopped)
		var appliedValid = false
		val outcome = try {
			val res = mounting.stopAndApply(skeleton, trackerPositionEstimator, applySwaps = applySwaps)
			if (res.valid) {
				// Reset SHARK modules strictly BEFORE unpausing calibration so no pre-reset tick
				// or worker wake runs between apply and reset, and BgRef records the mount split cleanly.
				onMountingReset(clearMountingResult = false, yawResetIncluded = true, sharkCalibrated = true)
				seedLiveAccelPolarityFromCalibration(
					o24Idx = res.accelPolarityO24Idx,
					quarantinedMask = res.accelPolarityQuarantinedMask,
					evaluatedMask = res.accelPolarityEvaluatedMask,
					rawSlotForCanonical = res.rawSlotForCanonical,
					rolesSwappedToCanonical = res.rolesSwappedToCanonical,
					bindingSnapshot = res.polarityBindingSnapshot,
				)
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
			val strapGamma = outcome.solvedStrapGamma
			if ((warmStart != null && warmStart.isNotEmpty()) || strapGamma != null) {
				persistWarmStartOffsetsAsync(strapGamma)
			}
		}
	}

	@JvmOverloads
	fun handleMountingAction(action: String, applySwaps: Boolean = false): IkStatusSnapshot {
		when (action.lowercase()) {
			"start" -> {
				cancelOtherCalibrations("mounting")
				pausedByMounting = true
				syncCalibrationPause()
				mounting.start()
				startAutoCalibTracking("mounting")
			}

			"stop" -> stopMountingInternal(autoStopped = false, applySwaps = applySwaps)

			"apply" -> {
				val res = mounting.applyLastOutcomeSwaps(skeleton, trackerPositionEstimator, applySwaps = applySwaps)
				if (applySwaps && res != null && res.valid) {
					onMountingReset(clearMountingResult = false, yawResetIncluded = true, sharkCalibrated = true)
					seedLiveAccelPolarityFromCalibration(
						o24Idx = res.accelPolarityO24Idx,
						quarantinedMask = res.accelPolarityQuarantinedMask,
						evaluatedMask = res.accelPolarityEvaluatedMask,
						rawSlotForCanonical = res.rawSlotForCanonical,
						rolesSwappedToCanonical = res.rolesSwappedToCanonical,
						bindingSnapshot = res.polarityBindingSnapshot,
					)
					sessionShiftDetector.markCalibratedThisSession()
					val warmStart = res.solvedStrapWarmStart
					val strapGamma = res.solvedStrapGamma
					if ((warmStart != null && warmStart.isNotEmpty()) || strapGamma != null) {
						persistWarmStartOffsetsAsync(strapGamma)
					}
				}
			}

			"cancel" -> {
				stopAndFlushAutoCalib()
				mountRecMeta = EMPTY_REC_META
				mounting.cancel()
				pausedByMounting = false
				syncCalibrationPause()
				sessionShiftDetector.onUnpauseTracking()
			}
		}
		return forceRefreshSnapshot()
	}

	private fun stopFirstTimeSetupInternal(autoStopped: Boolean) {
		if (!firstTimeSetup.isCapturing) return
		val recInfo = stopAndFlushAutoCalib()
		setupRecMeta = toCalibRecMeta(recInfo, autoStopped)
		try {
			firstTimeSetup.stopAndSolve(skeleton, trackerPositionEstimator)
		} finally {
			setPausedForAutoBone(false)
		}
	}

	@JvmOverloads
	fun handleFirstTimeSetupAction(
		action: String,
		applyMounting: Boolean = true,
		applySwaps: Boolean? = null,
	): IkStatusSnapshot {
		when (action.lowercase()) {
			"start" -> {
				cancelOtherCalibrations("setup")
				setPausedForAutoBone(true)
				firstTimeSetup.start(skeleton)
				startAutoCalibTracking("setup")
			}

			"stop" -> stopFirstTimeSetupInternal(autoStopped = false)

			"cancel" -> {
				stopAndFlushAutoCalib()
				setupRecMeta = EMPTY_REC_META
				firstTimeSetup.cancel()
				setPausedForAutoBone(false)
				sessionShiftDetector.onUnpauseTracking()
			}

			"apply" -> {
				val preSlots = ContinuousMountingCalibrator.getSkeletonTrackers(skeleton)
				firstTimeSetup.apply(
					skeleton = skeleton,
					trackerPositionEstimator = trackerPositionEstimator,
					applyMounting = applyMounting,
					applySwaps = applySwaps,
					onMountingApplied = {
						onMountingReset(clearMountingResult = false, yawResetIncluded = true, sharkCalibrated = true)
						seedLiveAccelPolarityFromCalibration(
							o24Idx = firstTimeSetup.lastAppliedPolarityO24Idx,
							quarantinedMask = firstTimeSetup.lastAppliedPolarityQuarantinedMask,
							evaluatedMask = firstTimeSetup.lastAppliedPolarityEvaluatedMask,
							rawSlotForCanonical = firstTimeSetup.lastAppliedPolarityRawSlotForCanonical,
							rolesSwappedToCanonical = firstTimeSetup.lastAppliedPolarityRolesSwapped,
							bindingSnapshot = firstTimeSetup.lastAppliedPolarityBindingSnapshot,
						)
						sessionShiftDetector.markCalibratedThisSession()
						persistWarmStartOffsetsAsync(firstTimeSetup.lastAppliedStrapGamma)
					},
					onNoMountingApplied = {
						val postSlots = ContinuousMountingCalibrator.getSkeletonTrackers(skeleton)
						var rolesChanged = false
						for (k in preSlots.indices) {
							if (preSlots[k] !== postSlots[k]) {
								rolesChanged = true
								trackerPositionEstimator.resetEdgesTouchingSlot(k)
							}
						}
						if (rolesChanged) {
							onMountingReset(clearMountingResult = true, yawResetIncluded = true, sharkCalibrated = false)
						} else {
							liveSwapMonitor.reset()
							liveSwapDismissed = false
							lastSwapDispatchNs = 0L
							analyticalSpine.reset()
							backgroundReferenceEstimator.setBoneOffsetsFromSkeleton(skeleton)
						}
						val polChangedMask = seedLiveAccelPolarityFromCalibration(
							o24Idx = firstTimeSetup.lastAppliedPolarityO24Idx,
							quarantinedMask = firstTimeSetup.lastAppliedPolarityQuarantinedMask,
							evaluatedMask = firstTimeSetup.lastAppliedPolarityEvaluatedMask,
							rawSlotForCanonical = firstTimeSetup.lastAppliedPolarityRawSlotForCanonical,
							rolesSwappedToCanonical = firstTimeSetup.lastAppliedPolarityRolesSwapped,
							bindingSnapshot = firstTimeSetup.lastAppliedPolarityBindingSnapshot,
						)
						if (!rolesChanged && polChangedMask != 0) {
							onAccelPolarityStateChanged(polChangedMask)
						}
					},
				)
				if (firstTimeSetup.isIdle) setupRecMeta = EMPTY_REC_META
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
				onMountingReset(clearMountingResult = true, yawResetIncluded = true, sharkCalibrated = false)
			}
		}
		return forceRefreshSnapshot()
	}

	fun shutdown() {
		stopAndFlushAutoCalib()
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
}

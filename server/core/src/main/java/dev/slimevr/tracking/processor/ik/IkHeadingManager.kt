package dev.slimevr.tracking.processor.ik

import com.fasterxml.jackson.annotation.JsonProperty
import dev.slimevr.VRServer
import dev.slimevr.filtering.TrackerFilters
import dev.slimevr.tracking.processor.Bone
import dev.slimevr.tracking.processor.BoneType
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.CalibLifecycle.Mode
import dev.slimevr.tracking.processor.skeleton.HighRateRecorder
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.udp.UDPDevice
import io.eiren.util.logging.LogManager
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import java.nio.ByteBuffer
import java.nio.file.Path
import java.util.IdentityHashMap
import java.util.Locale
import java.util.concurrent.CompletableFuture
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
 *  - [HeadingActuator] (fast joint alignment + background fusion + bounded 200 Hz slew)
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
		val autoHeading: HeadingActuator.HeadingSnapshot,
		@get:JsonProperty("strapSelfId")
		@field:JsonProperty("strapSelfId")
		val trackerPositionEstimator: OnlineTrackerPositionEstimator.StrapSnapshot,
		val rigidSpineIk: RigidSpineView,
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
		val customDriverPromptShown: Boolean = false,
		val customSteamVrDriverActive: Boolean = false,
	)

	internal class CalibRecMeta(
		private val save: CompletableFuture<HighRateRecorder.CalibRecordingInfo?>? = null,
		val autoStopped: Boolean = false,
	) {
		val info get() = save?.getNow(null)
	}

	companion object {
		const val MAX_CALIB_DURATION_NS = 300_000_000_000L
		private val EMPTY_REC_META = CalibRecMeta()
		private const val SNAPSHOT_INTERVAL_NS = 250_000_000L // 4 Hz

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
	val sharedRawPoseRing = SharedRawPoseRing()
	val postureState = PostureAndStandingState()
	val yawGaugeLedger = YawGaugeLedger()
	val trackerAccelPolarityMonitor = TrackerAccelPolarityMonitor()
	val trackerPositionEstimator = OnlineTrackerPositionEstimator()
	val seatedLyingDrift = SeatedLyingDriftEstimator()
	val backgroundReferenceEstimator = BackgroundReferenceEstimator(startBackgroundWorker = startBackgroundWorker)
	val autoHeading = HeadingActuator(
		strapEstimator = trackerPositionEstimator,
		yawGaugeLedger = yawGaugeLedger,
		seatedDriftEstimator = seatedLyingDrift,
		backgroundRef = backgroundReferenceEstimator,
	)
	val analyticalSpine = AnalyticalSmoothSpine(
		skeleton = skeleton,
		postureState = postureState,
		autoHeadingProvider = { autoHeading },
		onlineMountingProvider = { onlineMounting },
		hmdRecenterGuardProvider = { hmdRecenterGuard },
	)
	val hmdRecenterGuard = HmdRecenterGuard()
	private var hrgCachedLeftHand: Tracker? = null
	private var hrgCachedRightHand: Tracker? = null
	private var hrgLastCtrlResolveNs: Long = 0L
	private var hrgLastFallbackRef: List<Tracker>? = null
	val proportions = PhysicsProportionsCalibrator()
	val mounting = ContinuousMountingCalibrator()
	val onlineMounting = OnlineMountingEstimator(yawGaugeLedger)
	val sessionShiftDetector = SessionShiftDetector(boundRing = sharedRawPoseRing)
	val liveSwapMonitor = LiveSwapMonitor(sharedRawPoseRing)
	val firstTimeSetup = FirstTimeSetupCalibrator()
	internal val calibration = CalibLifecycle(this)

	@Volatile
	var spineIkMode: String = IkDefaults.SPINE_MODE_ANALYTICAL
		private set

	@Volatile
	private var sharkMasterEnabled: Boolean = true

	fun isSharkMasterEnabled(): Boolean = sharkMasterEnabled

	@Volatile
	private var sharkMountingCalibrated: Boolean = false

	fun isSharkMountingCalibrated(): Boolean = sharkMountingCalibrated

	@Volatile
	private var savedArmCalibratedMask: Int = 0

	@Volatile
	private var savedArmGripRayAndDist: DoubleArray? = null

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
	private var hmdGuardResetClean: Boolean = true
	private var pausedByAutoBone: Boolean = false
	private var lastSnapshotNs: Long = 0L
	private var prevPreUpdateNs: Long = 0L
	internal var emaTickDtNs: Long = 0L
	private val otpeOnlineUHatBuf = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS * 6)
	private var lastSyncedOnlineStrapVer: Long = -1L
	internal var preUpdateTickSamples: Int = 0
	private var lastSwapDispatchNs: Long = 0L
	private var lastSvfDispatchNs: Long = 0L
	private var auxSeenSchedGen: Int = -1
	private val swapEvalInFlight = AtomicBoolean(false)
	private val svfEvalInFlight = AtomicBoolean(false)
	internal val deltasScratch = FloatArray(IkDefaults.SPINE_OUT_DIM)
	internal val u6Scratch = DoubleArray(6)
	private val bodyTrackersScratch = ArrayList<Tracker>(16)
	private val persistExecutor = Executors.newSingleThreadExecutor { r ->
		Thread(r, "IkConfigPersist").apply {
			isDaemon = true
			priority = Thread.MIN_PRIORITY
		}
	}
	private val bgAuxExecutor: ExecutorService? = if (startBackgroundWorker) {
		Executors.newSingleThreadExecutor { r ->
			Thread(r, "IkAux-Worker").apply {
				isDaemon = true
				priority = Thread.MIN_PRIORITY
			}
		}
	} else {
		null
	}
	private val svfObserverRunnable = Runnable {
		val curGen = IkThreadSchedulerHook.configGeneration.get()
		if (curGen != auxSeenSchedGen) {
			auxSeenSchedGen = curGen
			IkThreadSchedulerHook.applyToCurrentThread(IkThreadSchedulerHook.ThreadRole.BACKGROUND_SMOOTHER)
		}
		try {
			autoHeading.runFastObserverCycleOnce(true)
		} catch (e: Exception) {
			LogManager.warning("[HeadingActuator] Fast observer cycle warning: ${e.message}")
		} finally {
			svfEvalInFlight.set(false)
		}
	}

	init {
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
			val nLoaded = trackerPositionEstimator.mergeWarmStartPerEdgeGuarded(
				cfg.savedStrapOffsets.mapValues { it.value.toDoubleArray() },
				measuredArmMask = cfg.savedArmMeasurementMask,
			)
			if (nLoaded > 0) {
				LogManager.info("[OnlineTrackerPositionEstimator] Loaded $nLoaded warm-start strap edges from ik_heading_config.yml")
			} else {
				LogManager.warning("[OnlineTrackerPositionEstimator] Discarding corrupted warm-start strap offsets from ik_heading_config.yml")
				updateConfig {
					it.savedStrapOffsets.clear()
					it.savedArmMeasurementMask = 0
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
			if (cfg.sharkMountingCalibrated) {
				LogManager.info("[OnlineMountingEstimator] Clearing stale saved mounting offsets while sharkMountingCalibrated=true")
				updateConfig {
					it.savedMountingOffsetsDeg.clear()
					it.savedMountingTimestampMs = 0L
				}
			} else {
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
		}
		applyConfigToModules(cfg)
		val initArmMask = if (cfg.sharkMountingCalibrated) (cfg.savedArmCalibratedMask and 3) else 0
		syncCalibratedArmContext(
			initArmMask,
			IkHeadingConfigManager.toValidatedArmGripArray(cfg.savedArmGripRayAndDist),
		)
		if (startBackgroundWorker && backgroundReferenceEstimator.enabled) {
			backgroundReferenceEstimator.startWorker()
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
					it.savedArmMeasurementMask = OnlineTrackerPositionEstimator.armMaskOf(snapshotCopy)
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
						val added = seedIfMissingCopy.filterKeys { it !in cfg.savedStrapOffsets }
						cfg.savedArmMeasurementMask = cfg.savedArmMeasurementMask or
							OnlineTrackerPositionEstimator.armMaskOf(overwriteCopy) or
							OnlineTrackerPositionEstimator.armMaskOf(added)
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
		yawGaugeLedger.setCalibratedMode(calibrated)
		autoHeading.setCalibratedMountingMode(calibrated)
		backgroundReferenceEstimator.setCalibratedMountingMode(calibrated)
		onlineMounting.setCalibratedMountingMode(calibrated)
	}

	private fun syncCalibratedArmContext(armCalMask: Int, gripRayAndDist: DoubleArray?) {
		val cleanMask = armCalMask and 3
		val cleanGrip = if (gripRayAndDist != null && gripRayAndDist.size == 8) {
			gripRayAndDist.copyOf().also { BackgroundArmV2.normalizeLegacyArmGripArrayInPlace(it) }
		} else {
			null
		}
		savedArmCalibratedMask = cleanMask
		savedArmGripRayAndDist = cleanGrip
		backgroundReferenceEstimator.setCalibratedArmContext(cleanMask, cleanGrip)
	}

	private fun mergeCalibratedArmGripRay(
		existing: DoubleArray?,
		incoming: DoubleArray?,
		armCalMask: Int,
	): DoubleArray? {
		val out = existing?.copyOf() ?: DoubleArray(8)
		if (incoming != null && incoming.size >= 8) {
			for (side in 0..1) {
				if ((armCalMask and (1 shl side)) == 0) continue
				val off = side * 4
				val cx = incoming[off + 0]
				val cy = incoming[off + 1]
				val cz = incoming[off + 2]
				val dEff = incoming[off + 3]
				val n2 = cx * cx + cy * cy + cz * cz
				if (cx.isFinite() &&
					cy.isFinite() &&
					cz.isFinite() &&
					dEff.isFinite() &&
					n2 > 0.0 &&
					kotlin.math.abs(kotlin.math.sqrt(n2) - 1.0) <= 0.05 &&
					dEff >= 0.20 &&
					dEff <= 0.55
				) {
					out[off + 0] = cx
					out[off + 1] = cy
					out[off + 2] = cz
					out[off + 3] = dEff
				}
			}
		}
		var anyNonZero = false
		for (side in 0..1) {
			val d = out[side * 4 + 3]
			if (d.isFinite() && d >= 0.20 && d <= 0.55) {
				anyNonZero = true
				break
			}
		}
		return if (anyNonZero) out else null
	}

	private fun syncOnlineMountingEnableState() {
		if (!onlineMounting.enabled) {
			if (yawGaugeLedger.hasNonZeroComp) {
				yawGaugeLedger.onFullOrMountingReset(newCalibratedMode = sharkMountingCalibrated, clearMHat = false)
			}
			if (backgroundReferenceEstimator.hasOmYawComp) {
				backgroundReferenceEstimator.setOmYawCompRad7(-1, null)
			}
		}
	}

	fun applyConfigToModules(cfg: IkHeadingConfig) {
		IkThreadSchedulerHook.setLowImpactEnabled(cfg.lowImpactScheduling)
		val master = cfg.sharkEnabled
		if (sharkMasterEnabled != master) calibration.invalidate()
		sharkMasterEnabled = master
		val ahEn = master && cfg.autoHeadingEnabled
		val stEn = master && cfg.strapAdaptationEnabled
		val omEn = master && cfg.onlineMountingEnabled
		if (autoHeading.enabled != ahEn) autoHeading.setEnabledState(ahEn)
		autoHeading.setSeatedDriftEnabledState(master && cfg.seatedDriftEnabled)
		seatedLyingDrift.torsoSafetyFenceEnabled = master && cfg.seatedTorsoFenceEnabled
		if (trackerPositionEstimator.enabled != stEn) {
			trackerPositionEstimator.enabled = stEn
			trackerPositionEstimator.refreshSnapshot()
		}
		spineIkMode = IkHeadingConfig.sanitizeSpineMode(cfg.spineIkMode)
		analyticalSpine.enabled = master && cfg.rigidSpineIkEnabled
		onlineMounting.enabled = omEn
		if (!omEn) {
			yawGaugeLedger.onFullOrMountingReset(newCalibratedMode = cfg.sharkMountingCalibrated, clearMHat = false)
			backgroundReferenceEstimator.setOmYawCompRad7(-1, null)
		}
		trackerAccelPolarityMonitor.enabled = master
		val bgEffectiveEnabled = master && cfg.backgroundReferenceEstimatorEnabled && (ahEn || stEn || omEn)
		backgroundReferenceEstimator.setEnabledState(bgEffectiveEnabled)
		syncCalibratedMountingMode(cfg.sharkMountingCalibrated)
		if (!bgEffectiveEnabled) {
			autoHeading.clearBackgroundDelta()
			trackerPositionEstimator.clearBackgroundState()
			lastSyncedOnlineStrapVer = -1L
		}
		if (!master) {
			frontEndBus.resetContinuity()
			sharedRawPoseRing.onPauseOrUnpause()
			postureState.onPauseOrRecenter()
			analyticalSpine.reset()
			hmdRecenterGuard.reset()
			trackerAccelPolarityMonitor.reset()
			val hide = skeleton.humanPoseManager.server?.configManager?.vrConfig?.stayAlignedConfig?.hideYawCorrection ?: false
			resetAllKnownTrackersAccelPolarity(restoreStayAligned = true, hideStayAligned = hide)
		} else if (!(ahEn || stEn || omEn)) {
			frontEndBus.resetContinuity()
			sharedRawPoseRing.onPauseOrUnpause()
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
		val chestLive = skeleton.chestTracker != null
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
				if (skeleton.hipTracker != null) {
					IkDefaults.IMU_WAIST
				} else {
					IkDefaults.IMU_HIP
				}
			}

			tracker === skeleton.chestTracker -> IkDefaults.IMU_CHEST

			tracker === skeleton.upperChestTracker &&
				skeleton.chestTracker == null -> IkDefaults.IMU_CHEST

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
				if (skeleton.hipTracker != null) {
					IkDefaults.IMU_WAIST
				} else {
					IkDefaults.IMU_HIP
				}
			}

			tracker === skeleton.chestTracker -> IkDefaults.IMU_CHEST

			tracker === skeleton.upperChestTracker &&
				skeleton.chestTracker == null -> IkDefaults.IMU_CHEST

			tracker === skeleton.leftUpperLegTracker -> IkDefaults.IMU_L_THIGH

			tracker === skeleton.rightUpperLegTracker -> IkDefaults.IMU_R_THIGH

			tracker === skeleton.leftLowerLegTracker -> IkDefaults.IMU_L_SHIN

			tracker === skeleton.rightLowerLegTracker -> IkDefaults.IMU_R_SHIN

			tracker === skeleton.leftUpperArmTracker && autoHeading.hasLeftArm -> IkDefaults.IMU_L_UA

			tracker === skeleton.rightUpperArmTracker && autoHeading.hasRightArm -> IkDefaults.IMU_R_UA

			else -> -1
		}
		if (slot < 0) return 0f
		val ahRad = if (autoHeading.isApplyingLive()) autoHeading.getAppliedYawRad(slot).toFloat() else 0f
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
			frontEndBus.resetContinuity()
			sharedRawPoseRing.onPauseOrUnpause()
			postureState.onPauseOrRecenter()
			trackerAccelPolarityMonitor.onPauseTracking()
			sessionShiftDetector.onResetOrPause()
			liveSwapMonitor.setPausedForTracking(true)
			autoHeading.onPauseTrackingChanged(true)
			backgroundReferenceEstimator.setPausedForTrackingState(true)
			calibration.tick(nowNs, false)
			return
		}
		if (autoHeading.pausedForTracking) {
			onUnpauseTracking()
		}
		val sharkMaster = sharkMasterEnabled
		val anyPrePoseEnabled = sharkMaster &&
			(
				autoHeading.enabled ||
					trackerPositionEstimator.enabled ||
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
			if (!calibration.paused) return
		}

		val hmdStabilizing = hmdRecenterGuard.isStabilizing
		autoHeading.onHmdStabilizing(hmdStabilizing)
		backgroundReferenceEstimator.setHmdStabilizingState(hmdStabilizing)

		if (calibration.paused) {
			calibration.tick(nowNs, !hmdStabilizing)
			return
		}
		if (sharkMaster) {
			if (!hmdStabilizing) {
				if (anyPrePoseEnabled) {
					frontEndBus.updateFromSkeleton(skeleton, nowNs)
					onSensorBindingsChanged(frontEndBus.slotChangedMask)
					sharedRawPoseRing.ingestFromSkeleton(skeleton, nowNs)
					postureState.updateFromSkeleton(skeleton, nowNs, frontEndBus, sharedRawPoseRing)
				}
				if (anyPrePoseEnabled && !pausedByAutoBone) {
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
						bus = frontEndBus,
						posture = postureState,
					)
					if (startBackgroundWorker &&
						!autoHeading.pausedForTracking &&
						!autoHeading.pausedForCalibration &&
						!pausedByAutoBone &&
						(lastSvfDispatchNs == 0L || nowNs < lastSvfDispatchNs || (nowNs - lastSvfDispatchNs) >= HeadingActuator.SVF_DISPATCH_INTERVAL_NS) &&
						svfEvalInFlight.compareAndSet(false, true)
					) {
						lastSvfDispatchNs = nowNs
						try {
							bgAuxExecutor?.execute(svfObserverRunnable) ?: svfEvalInFlight.set(false)
						} catch (_: RejectedExecutionException) {
							svfEvalInFlight.set(false)
						}
					}
				}
				if (onlineMounting.enabled && !onlineMounting.calibratedMountingMode && !pausedByAutoBone) {
					onlineMounting.stepFromBus(
						nowNs = nowNs,
						bus = frontEndBus,
						posture = postureState,
						autoHeading = autoHeading,
					)
				}
				var publication: BackgroundReferenceEstimator.BackgroundReferenceResult? = null
				var lyingArmPub: BackgroundReferenceEstimator.LyingArmResult? = null
				if (backgroundReferenceEstimator.enabled && !pausedByAutoBone) {
					beforeBackgroundIngest()
					backgroundReferenceEstimator.ingestFromSkeleton(
						skeleton = skeleton,
						nowNs = nowNs,
						hasCleanResetFlag = trackerPositionEstimator.hasCleanReset,
						hmdStabilizingFlag = hmdStabilizing,
					)
					publication = backgroundReferenceEstimator.getLatestResult()
					acceptBackgroundResult(publication)
					lyingArmPub = backgroundReferenceEstimator.getLatestLyingArmResult()
				}
				if (autoHeading.enabled) {
					autoHeading.stepHeading(publication, backgroundReferenceEstimator.getSimTimeSec(nowNs), tickDtS, lyingArmPub)
				}
			} else if (autoHeading.enabled) {
				autoHeading.ingestPreHeadingFromSkeleton(
					skeleton = skeleton,
					nowNs = nowNs,
					bus = frontEndBus,
					posture = postureState,
				)
			}
			if (anyPrePoseEnabled && !pausedByAutoBone) {
				val setupState = firstTimeSetup.captureState
				if (!hmdStabilizing) {
					if (setupState != FirstTimeSetupCalibrator.SetupState.CAPTURING &&
						setupState != FirstTimeSetupCalibrator.SetupState.SOLVED
					) {
						sessionShiftDetector.stepFromSharedRing(sharedRawPoseRing, postureState, nowNs)
					}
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
							bgAuxExecutor?.execute {
								val curGen = IkThreadSchedulerHook.configGeneration.get()
								if (curGen != auxSeenSchedGen) {
									auxSeenSchedGen = curGen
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
				} else {
					sessionShiftDetector.onResetOrPause()
				}
			}
		}
	}

	fun onSensorBindingsChanged(changedMask: Int) {
		if (changedMask == 0) return
		trackerPositionEstimator.onSensorBindingsChanged(changedMask)
		for (k in 0 until IkDefaults.NUM_IMUS) {
			if (changedMask and (1 shl k) == 0) continue
			seatedLyingDrift.resetSlot(k)
			if (k < 7) onlineMounting.resetSlot(k)
		}
		autoHeading.onSensorBindingsChanged(changedMask)
		backgroundReferenceEstimator.onSensorReplacement(changedMask)
		if ((changedMask and (128 or 256)) != 0) {
			val clearBits = (changedMask shr 7) and 3
			val nextMask = savedArmCalibratedMask and clearBits.inv()
			syncCalibratedArmContext(nextMask, savedArmGripRayAndDist)
			val mountGen = mountingResetGen
			try {
				persistExecutor.execute {
					updateConfig { cfg ->
						if (mountGen != mountingResetGen) return@updateConfig
						cfg.savedArmCalibratedMask = cfg.savedArmCalibratedMask and clearBits.inv()
					}
				}
			} catch (_: RejectedExecutionException) {
				// Shutdown already in progress; ignore late persistence request cleanly.
			}
		}
		lastSyncedOnlineStrapVer = -1L
	}

	fun acceptBackgroundResult(result: BackgroundReferenceEstimator.BackgroundReferenceResult) {
		if (!result.valid ||
			!trackerPositionEstimator.enabled ||
			result.solveEpoch != backgroundReferenceEstimator.solveEpoch() ||
			result.rc != backgroundReferenceEstimator.currentRc
		) {
			return
		}
		trackerPositionEstimator.applyBackgroundStrapEstimate(result)
		val reanchor = trackerPositionEstimator.consumePendingBgPriorReanchorMask()
		if (reanchor != 0) {
			backgroundReferenceEstimator.requestStrapPriorReanchor(reanchor)
			beforeBackgroundIngest()
		}
	}

	fun beforeBackgroundIngest() {
		if (!trackerPositionEstimator.enabled) return
		val curVer = trackerPositionEstimator.getOnlineStrapVersion()
		if (curVer != lastSyncedOnlineStrapVer) {
			val lockedMask = trackerPositionEstimator.copyOnlineStrapSnapshot(otpeOnlineUHatBuf)
			val armMeasuredMask = trackerPositionEstimator.getArmStrapMeasuredMask()
			backgroundReferenceEstimator.setFrozenOnlineStrapEstimates(otpeOnlineUHatBuf, lockedMask, armMeasuredMask)
			lastSyncedOnlineStrapVer = curVer
		}
	}

	internal fun onAccelPolarityStateChanged(changedMask: Int) {
		if (changedMask == 0) return
		val sepWaist = IkDefaults.liveTracker(skeleton.hipTracker) != null &&
			IkDefaults.liveTracker(skeleton.waistTracker) != null
		for (j in 0 until IkDefaults.NUM_IMUS) {
			if ((changedMask and (1 shl j)) == 0) continue
			frontEndBus.resetSlot(j)
			if (j == 0 && !sepWaist) {
				frontEndBus.resetSlot(1)
			}
			trackerPositionEstimator.resetEdgesTouchingSlot(j, preservePrior = true)
		}
		trackerPositionEstimator.bumpMountEpochForPolarityFix()
		autoHeading.onMountingReset(yawResetIncluded = false)
		backgroundReferenceEstimator.onMountingReset(yawResetIncluded = false)
		lastSyncedOnlineStrapVer = -1L
		sharedRawPoseRing.onPolarityChanged()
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
			calibration.invalidate()
			skeleton.highRateRecorder.onRecenterShiftEvent(
				deltaYawDeg = hmdRecenterGuard.lastDeltaYawRad * (180.0 / PI),
				dpM = hmdRecenterGuard.lastCommitDpM,
				dRotDeg = hmdRecenterGuard.lastCommitDRotDeg,
				shiftedImuCount = hmdRecenterGuard.lastCommitShiftedCount,
				source = "HmdRecenterGuard",
			)
			frontEndBus.resetContinuity()
			sharedRawPoseRing.onYawResetOrRecenter()
			postureState.onPauseOrRecenter()
			trackerAccelPolarityMonitor.onFullReset()
			trackerPositionEstimator.onYawReset(warmupS = HmdRecenterGuard.RETURN_DEBOUNCE_S)
			autoHeading.onHmdRecenterShift()
			backgroundReferenceEstimator.onRecenterShift()
			sessionShiftDetector.onPlayspaceYawShift()
			onlineMounting.onYawOrRecenterPause()
		} else if (recenterEv != HmdRecenterGuard.Event.NONE && !wasStabilizing) {
			frontEndBus.resetContinuity()
			sharedRawPoseRing.onYawResetOrRecenter()
			postureState.onPauseOrRecenter()
			trackerAccelPolarityMonitor.onPauseTracking()
			trackerPositionEstimator.onYawReset(warmupS = HmdRecenterGuard.RETURN_DEBOUNCE_S)
			sessionShiftDetector.onResetOrPause()
			onlineMounting.onYawOrRecenterPause()
		} else if (hmdRecenterGuard.isStabilizing && !wasStabilizing) {
			frontEndBus.resetContinuity()
			sharedRawPoseRing.onYawResetOrRecenter()
			postureState.onPauseOrRecenter()
			trackerAccelPolarityMonitor.onPauseTracking()
			sessionShiftDetector.onResetOrPause()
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
	 * Strictly downstream AutoHeading yaw + online mounting application called
	 * right AFTER `updateTransforms()` and BEFORE `updateBones()` and `applySpineIk()`.
	 */
	@JvmOverloads
	fun applyAutoHeadingDownstream(@Suppress("UNUSED_PARAMETER") nowNs: Long = System.nanoTime()) {
		if (!sharkMasterEnabled || (!autoHeading.enabled && !onlineMounting.enabled)) {
			return
		}
		autoHeading.applyDownstream(skeleton, onlineMounting)
	}

	fun onPauseTracking() {
		frontEndBus.resetContinuity()
		sharedRawPoseRing.onPauseOrUnpause()
		postureState.onPauseOrRecenter()
		trackerAccelPolarityMonitor.onPauseTracking()
		sessionShiftDetector.onResetOrPause()
		liveSwapMonitor.setPausedForTracking(true)
		autoHeading.onPauseTrackingChanged(true)
		backgroundReferenceEstimator.setPausedForTrackingState(true)
		calibration.gap()
	}

	fun onUnpauseTracking() {
		hmdRecenterGuard.reset()
		frontEndBus.resetContinuity()
		sharedRawPoseRing.onPauseOrUnpause()
		postureState.onPauseOrRecenter()
		trackerAccelPolarityMonitor.onPauseTracking()
		trackerPositionEstimator.onYawReset()
		autoHeading.onPauseTrackingChanged(false)
		lastSvfDispatchNs = 0L
		backgroundReferenceEstimator.setPausedForTrackingState(false)
		sessionShiftDetector.onUnpauseTracking()
		liveSwapMonitor.onUnpauseTracking()
		onlineMounting.onYawOrRecenterPause()
		calibration.gap()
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
		if (!startBackgroundWorker && !liveSwapDismissed && !calibration.paused) {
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
		calibration.invalidate()
		syncCalibratedMountingMode(false)
		frontEndBus.resetContinuity()
		sharedRawPoseRing.onFullOrMountingReset()
		postureState.onPauseOrRecenter()
		trackerAccelPolarityMonitor.onFullReset()
		trackerPositionEstimator.onMountingOrFullReset(skeleton)
		autoHeading.onFullReset()
		backgroundReferenceEstimator.setBoneOffsetsFromSkeleton(skeleton)
		backgroundReferenceEstimator.onFullReset()
		syncCalibratedArmContext(0, null)
		lastSyncedOnlineStrapVer = -1L
		sessionShiftDetector.onFullReset()
		liveSwapMonitor.reset()
		liveSwapDismissed = false
		lastSwapDispatchNs = 0L
		lastSvfDispatchNs = 0L
		analyticalSpine.reset()
		mountRecMeta = EMPTY_REC_META
		mountingResetGen++
		onlineMounting.reset()
		clearSavedMountingOffsetsAndSetProvenance(false, armCalMask = 0, armGripRayAndDist = null)
		latestSnapshot = buildSnapshot()
	}

	@JvmOverloads
	fun onMountingReset(yawResetIncluded: Boolean = true) {
		calibration.invalidate()
		mountRecMeta = EMPTY_REC_META
		onMountingReset(yawResetIncluded = yawResetIncluded, sharkCalibrated = false)
	}

	internal fun onMountingReset(
		yawResetIncluded: Boolean,
		sharkCalibrated: Boolean,
		changedSlots: Int = 0,
		armCalMask: Int = 0,
		armGripRayAndDist: DoubleArray? = null,
	) {
		// Sync calibrated mounting provenance BEFORE module reset hooks so HeadingActuator
		// and BackgroundReferenceEstimator enter the new mounting epoch in strict lockstep.
		syncCalibratedMountingMode(sharkCalibrated)
		frontEndBus.resetContinuity()
		sharedRawPoseRing.onFullOrMountingReset()
		postureState.onPauseOrRecenter()
		trackerAccelPolarityMonitor.onFullReset()
		trackerPositionEstimator.onMountingOrFullReset(skeleton)
		autoHeading.onMountingReset(yawResetIncluded = yawResetIncluded, changedSlots = changedSlots)
		backgroundReferenceEstimator.setBoneOffsetsFromSkeleton(skeleton)
		backgroundReferenceEstimator.onMountingReset(yawResetIncluded = yawResetIncluded)
		val nextArmMask = if (sharkCalibrated) (armCalMask and 3) else 0
		val nextArmGrip = if (sharkCalibrated) {
			mergeCalibratedArmGripRay(savedArmGripRayAndDist, armGripRayAndDist, nextArmMask)
		} else {
			savedArmGripRayAndDist
		}
		syncCalibratedArmContext(nextArmMask, nextArmGrip)
		lastSyncedOnlineStrapVer = -1L
		sessionShiftDetector.onMountingReset()
		liveSwapMonitor.reset()
		liveSwapDismissed = false
		lastSwapDispatchNs = 0L
		lastSvfDispatchNs = 0L
		analyticalSpine.reset()
		mountingResetGen++
		onlineMounting.reset()
		clearSavedMountingOffsetsAndSetProvenance(
			sharkCalibrated = sharkCalibrated,
			armCalMask = nextArmMask,
			armGripRayAndDist = if (sharkCalibrated) nextArmGrip else null,
		)
		latestSnapshot = buildSnapshot()
	}

	private fun clearSavedMountingOffsetsAndSetProvenance(
		sharkCalibrated: Boolean,
		armCalMask: Int = 0,
		armGripRayAndDist: DoubleArray? = null,
	) {
		val cur = configManager.config
		val cleanArmMask = armCalMask and 3
		val gripArr = if (sharkCalibrated && armGripRayAndDist != null && armGripRayAndDist.size == 8) armGripRayAndDist else null
		var gripChanged = false
		if (gripArr != null) {
			if (cur.savedArmGripRayAndDist.size != 8) {
				gripChanged = true
			} else {
				for (i in 0 until 8) {
					if (cur.savedArmGripRayAndDist[i] != gripArr[i]) {
						gripChanged = true
						break
					}
				}
			}
		}
		if (cur.savedMountingOffsetsDeg.isNotEmpty() ||
			cur.savedMountingTimestampMs != 0L ||
			cur.sharkMountingCalibrated != sharkCalibrated ||
			cur.savedArmCalibratedMask != cleanArmMask ||
			gripChanged
		) {
			val gripList = if (gripArr != null) {
				ArrayList<Double>(8).also { list -> for (v in gripArr) list.add(v) }
			} else {
				null
			}
			updateConfig { cfg ->
				cfg.savedMountingOffsetsDeg.clear()
				cfg.savedMountingTimestampMs = 0L
				cfg.sharkMountingCalibrated = sharkCalibrated
				cfg.savedArmCalibratedMask = cleanArmMask
				if (gripList != null) {
					cfg.savedArmGripRayAndDist = ArrayList(gripList)
				}
			}
		}
	}

	fun onYawReset() {
		calibration.invalidate()
		frontEndBus.resetContinuity()
		sharedRawPoseRing.onYawResetOrRecenter()
		postureState.onPauseOrRecenter()
		trackerAccelPolarityMonitor.onFullReset()
		trackerPositionEstimator.onYawReset()
		autoHeading.onYawReset()
		lastSvfDispatchNs = 0L
		backgroundReferenceEstimator.onYawReset()
		sessionShiftDetector.onYawReset()
		onlineMounting.onYawReset(latchYawComp = !sharkMountingCalibrated)
		backgroundReferenceEstimator.setOmYawCompFromLedger(backgroundReferenceEstimator.currentRc, yawGaugeLedger)
		latestSnapshot = buildSnapshot()
	}

	fun setPausedForAutoBone(paused: Boolean) {
		pausedByAutoBone = paused
		syncCalibrationPause()
	}

	private var lastCalibrationPaused: Boolean = false

	internal fun syncCalibrationPause() {
		val paused = pausedByAutoBone || calibration.paused
		if (paused) {
			frontEndBus.resetContinuity()
			sharedRawPoseRing.onPauseOrUnpause()
			postureState.onPauseOrRecenter()
			trackerAccelPolarityMonitor.onPauseTracking()
			sessionShiftDetector.onResetOrPause()
		} else if (lastCalibrationPaused) {
			frontEndBus.resetContinuity()
			sharedRawPoseRing.onPauseOrUnpause()
			postureState.onPauseOrRecenter()
			sessionShiftDetector.onResetOrPause()
		}
		lastCalibrationPaused = paused
		analyticalSpine.pausedForAutoBone = paused
		autoHeading.setPausedForCalibrationState(paused)
		backgroundReferenceEstimator.setPausedForCalibrationState(paused)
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
		calibration.invalidate()
		strapResetGen++
		trackerPositionEstimator.resetCold(skeleton)
		backgroundReferenceEstimator.onStrapColdReset()
		lastSyncedOnlineStrapVer = -1L
		updateConfig { cfg ->
			cfg.savedStrapOffsets.clear()
			cfg.savedArmMeasurementMask = 0
			cfg.savedStrapTimestampMs = 0L
		}
		return forceRefreshSnapshot()
	}

	fun resetAllLearnedState(): IkStatusSnapshot {
		calibration.invalidate()
		propRecMeta = EMPTY_REC_META
		mountRecMeta = EMPTY_REC_META
		setupRecMeta = EMPTY_REC_META
		strapResetGen++
		mountingResetGen++
		updateConfig { cfg ->
			cfg.savedStrapTimestampMs = 0L
			cfg.savedStrapOffsets.clear()
			cfg.savedArmMeasurementMask = 0
			cfg.savedMountingTimestampMs = 0L
			cfg.savedMountingOffsetsDeg.clear()
			cfg.sharkMountingCalibrated = false
			cfg.savedArmCalibratedMask = 0
			cfg.savedArmGripRayAndDist.clear()
		}
		syncCalibratedMountingMode(false)
		liveSwapDismissed = false
		lastSwapDispatchNs = 0L
		lastSvfDispatchNs = 0L
		trackerPositionEstimator.resetCold(skeleton)
		trackerPositionEstimator.captureCurrentMountRotFix(skeleton)
		autoHeading.onFullReset(headingAligned = false)
		backgroundReferenceEstimator.setBoneOffsetsFromSkeleton(skeleton)
		backgroundReferenceEstimator.onFullReset()
		syncCalibratedArmContext(0, null)
		lastSyncedOnlineStrapVer = -1L
		onlineMounting.reset()
		analyticalSpine.reset()
		sharedRawPoseRing.onFullOrMountingReset()
		sessionShiftDetector.resetSession()
		liveSwapMonitor.reset()
		hmdRecenterGuard.reset()
		frontEndBus.reset()
		postureState.reset()
		trackerAccelPolarityMonitor.reset()
		resetAllKnownTrackersAccelPolarity(restoreStayAligned = false)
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
			appendLine("settings: sharkEnabled=${cfg.sharkEnabled} autoHeading=${cfg.autoHeadingEnabled} strapAdapt=${cfg.strapAdaptationEnabled} spineIk=${cfg.rigidSpineIkEnabled} onlineMount=${cfg.onlineMountingEnabled} seatedDrift=${cfg.seatedDriftEnabled} bgRef=${cfg.backgroundReferenceEstimatorEnabled} lowImpact=${cfg.lowImpactScheduling} stayAligned=${vrCfg?.stayAlignedConfig?.enabled ?: false}")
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

	/**
	 * Seeds calibration-verified `O_24` accelerometer polarity ops and quarantine masks onto live
	 * trackers and [trackerAccelPolarityMonitor] (slots `0..8` via monitor, slots `9..10` feet
	 * directly on [Tracker]).
	 *
	 * Returns the bitmask of body IMU slots (`0..8`) whose `accelPolarityOp` or
	 * `accelPolarityTrusted` changed.
	 */
	internal fun seedLiveAccelPolarityFromCalibration(
		o24Idx: IntArray?,
		quarantinedMask: Int,
		evaluatedMask: Int,
		rawSlotForCanonical: IntArray?,
		rolesSwappedToCanonical: Boolean,
	): Int {
		if (!sharkMasterEnabled) return 0
		var changedMask = if (rolesSwappedToCanonical) {
			trackerAccelPolarityMonitor.syncBindingsFromSkeleton(skeleton)
		} else {
			0
		}
		if (o24Idx == null || evaluatedMask == 0) return changedMask
		val skelTrackers = arrayOfNulls<Tracker>(ContinuousMountingCalibrator.MAX_SLOTS)
		ContinuousMountingCalibrator.fillSkeletonTrackers11(skeleton, skelTrackers)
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

	/**
	 * Applies calibration-verified `O_24` accelerometer polarity handoff across all calibration
	 * apply paths (First-Time Setup, Continuous Auto-Mount, Physics Proportions) and notifies live
	 * estimators via [onAccelPolarityStateChanged] when polarity changed on a non-`onMountingReset`
	 * apply path.
	 */
	internal fun applyCalibAccelPolarityHandoff(
		o24Idx: IntArray?,
		quarantinedMask: Int,
		evaluatedMask: Int,
		rawSlotForCanonical: IntArray?,
		rolesSwappedToCanonical: Boolean,
		didMountingReset: Boolean,
	): Int {
		val polChangedMask = seedLiveAccelPolarityFromCalibration(
			o24Idx = o24Idx,
			quarantinedMask = quarantinedMask,
			evaluatedMask = evaluatedMask,
			rawSlotForCanonical = rawSlotForCanonical,
			rolesSwappedToCanonical = rolesSwappedToCanonical,
		)
		if (!didMountingReset && polChangedMask != 0) {
			onAccelPolarityStateChanged(polChangedMask)
		}
		return polChangedMask
	}

	internal fun completeCalibration(
		applied: CalibCommit,
		changed: Int = 0,
		polarityO24Idx: IntArray? = null,
		polarityQuarantinedMask: Int = 0,
		polarityEvaluatedMask: Int = 0,
		polarityRawSlotForCanonical: IntArray? = null,
		polarityRolesSwappedToCanonical: Boolean = false,
	) {
		if (changed != 0) {
			// Acknowledge the new physical owners once. Do not clear the just-verified
			// straps again on the first frame after the mounting reset.
			frontEndBus.bindCalibratedSources(skeleton, changed)
			for (k in 0 until IkDefaults.NUM_IMUS) {
				if (changed and (1 shl k) == 0) continue
				seatedLyingDrift.resetSlot(k)
				if (!applied.mounted) trackerPositionEstimator.resetEdgesTouchingSlot(k)
			}
			forgetReassignedStraps(changed, clearArmCalBits = !applied.mounted)
		}
		trackerPositionEstimator.setNominalPriorsFromSkeleton(skeleton)
		val didMountingReset = applied.mounted || applied.reassigned || changed != 0
		if (didMountingReset) {
			// A reassignment and its mounting result share one frame boundary across all estimators.
			onMountingReset(
				yawResetIncluded = applied.mounted,
				sharkCalibrated = applied.mounted,
				changedSlots = changed,
				armCalMask = if (applied.mounted) applied.armCalMask else 0,
				armGripRayAndDist = if (applied.mounted) applied.armGripRayAndDist else null,
			)
			if (applied.mounted) {
				sessionShiftDetector.markCalibratedThisSession()
				persistWarmStartOffsetsAsync(applied.gamma)
			}
		} else {
			backgroundReferenceEstimator.setBoneOffsetsFromSkeleton(skeleton)
			analyticalSpine.reset()
		}
		val syncChangedMask = if (sharkMasterEnabled && (applied.reassigned || changed != 0) && !polarityRolesSwappedToCanonical) {
			trackerAccelPolarityMonitor.syncBindingsFromSkeleton(skeleton)
		} else {
			0
		}
		val polChangedMask = syncChangedMask or applyCalibAccelPolarityHandoff(
			o24Idx = polarityO24Idx,
			quarantinedMask = polarityQuarantinedMask,
			evaluatedMask = polarityEvaluatedMask,
			rawSlotForCanonical = polarityRawSlotForCanonical,
			rolesSwappedToCanonical = polarityRolesSwappedToCanonical,
			didMountingReset = didMountingReset,
		)
		if (polChangedMask != 0 || polarityEvaluatedMask != 0) {
			latestSnapshot = buildSnapshot()
		}
	}

	private fun forgetReassignedStraps(changed: Int, clearArmCalBits: Boolean = true) {
		strapResetGen++
		val gen = strapResetGen
		val clearArmMask = if (clearArmCalBits) {
			(if ((changed and (1 shl 7)) != 0) 1 else 0) or
				(if ((changed and (1 shl 8)) != 0) 2 else 0)
		} else {
			0
		}
		if (clearArmMask != 0) {
			syncCalibratedArmContext(savedArmCalibratedMask and clearArmMask.inv(), savedArmGripRayAndDist)
		}
		val mountGen = mountingResetGen
		persistExecutor.execute {
			updateConfig { cfg ->
				if (gen != strapResetGen) return@updateConfig
				for (edge in OnlineTrackerPositionEstimator.ALL_EDGES) {
					if (((1 shl edge.parent) or (1 shl edge.child)) and changed == 0) continue
					cfg.savedStrapOffsets.remove(edge.name)
					cfg.savedArmMeasurementMask = cfg.savedArmMeasurementMask and (1 shl edge.index).inv()
				}
				if (clearArmMask != 0 && mountGen == mountingResetGen) {
					cfg.savedArmCalibratedMask = cfg.savedArmCalibratedMask and clearArmMask.inv()
				}
			}
		}
	}

	@JvmOverloads
	fun handleProportionsAction(action: String, applyMounting: Boolean = true, applySwaps: Boolean = false): IkStatusSnapshot {
		if (action.equals("dismiss", true)) {
			updateConfig { it.proportionsPromptDismissed = true }
		} else {
			calibration.action(Mode.PROPORTIONS, action.lowercase(), applyMounting, applySwaps)
		}
		return forceRefreshSnapshot()
	}

	@JvmOverloads
	fun handleMountingAction(action: String, applySwaps: Boolean = false): IkStatusSnapshot {
		calibration.action(Mode.MOUNTING, action.lowercase(), swaps = applySwaps)
		return forceRefreshSnapshot()
	}

	@JvmOverloads
	fun handleFirstTimeSetupAction(action: String, applyMounting: Boolean = true, applySwaps: Boolean? = null): IkStatusSnapshot {
		calibration.action(Mode.SETUP, action.lowercase(), applyMounting, applySwaps)
		return forceRefreshSnapshot()
	}

	fun handleRecorderAction(action: String): IkStatusSnapshot {
		when (action.lowercase()) {
			"start" -> skeleton.highRateRecorder.startRecording()
			"stop" -> skeleton.highRateRecorder.stopRecording()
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

	fun dismissCustomDriverPrompt(): IkStatusSnapshot {
		updateConfig { cfg ->
			cfg.customDriverPromptShown = true
		}
		return forceRefreshSnapshot()
	}

	fun applyLiveSwapFix(): IkStatusSnapshot {
		val alert = liveSwapMonitor.activeAlert ?: return forceRefreshSnapshot()
		if (!liveSwapDismissed && !calibration.paused) {
			val before = CalibBindings(skeleton)
			if (CalibRoles.permute(skeleton, alert.rawSlotForCanonical)) {
				calibration.invalidate()
				completeCalibration(CalibCommit(false, true, null), before.changedSlots())
			}
		}
		return forceRefreshSnapshot()
	}

	fun shutdown() {
		calibration.shutdown()
		trackerAccelPolarityMonitor.reset()
		autoHeading.shutdown()
		backgroundReferenceEstimator.shutdown()
		skeleton.highRateRecorder.shutdown()
		bgAuxExecutor?.shutdown()
		persistExecutor.shutdown()
		try {
			bgAuxExecutor?.awaitTermination(2L, TimeUnit.SECONDS)
			persistExecutor.awaitTermination(2L, TimeUnit.SECONDS)
		} catch (_: InterruptedException) {
			Thread.currentThread().interrupt()
		}
		liveSwapMonitor.releaseWorkspace()
	}
}

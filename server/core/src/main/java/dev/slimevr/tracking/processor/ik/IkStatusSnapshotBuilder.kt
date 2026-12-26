package dev.slimevr.tracking.processor.ik

import dev.slimevr.filtering.TrackerFilters
import dev.slimevr.tracking.processor.Bone
import dev.slimevr.tracking.processor.BoneType
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.skeleton.HighRateRecorder
import dev.slimevr.tracking.trackers.Tracker
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.tanh

data class ConfigView(
	val autoHeadingEnabled: Boolean,
	val strapAdaptationEnabled: Boolean,
	val rigidSpineIkEnabled: Boolean,
	val spineIkMode: String,
	val warmStartStraps: Boolean,
	val proportionsPromptDismissed: Boolean,
	val lowImpactScheduling: Boolean,
	val onlineMountingEnabled: Boolean = true,
	val seatedDriftEnabled: Boolean = true,
	val backgroundReferenceEstimatorEnabled: Boolean = true,
	val sharkEnabled: Boolean = true,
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

data class OnlineMountingView(
	val enabled: Boolean,
	val active: Boolean,
	val acceptedSec: Double,
	val maxOffsetDeg: Double,
	val offsetsDeg: FloatArray,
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
	val savedRecordingPath: String? = null,
	val savedRecordingName: String? = null,
	val savedRecordingBytes: Long = 0L,
	val autoStoppedAtLimit: Boolean = false,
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

private fun IkHeadingManager.isTrackerFiltered(tr: Tracker?): Boolean = tr != null && tr.allowFiltering && tr.filteringHandler.filteringEnabled

internal fun IkHeadingManager.computeFilteringWarning(): Boolean {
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

private fun isActiveOpenVrOptical(tr: Tracker?): Boolean = tr != null && tr.status.sendData && tr.opticalOpenVrActive

internal fun IkHeadingManager.computeCustomSteamVrDriverActive(): Boolean {
	if (isActiveOpenVrOptical(skeleton.headTracker) ||
		isActiveOpenVrOptical(skeleton.leftHandTracker) ||
		isActiveOpenVrOptical(skeleton.rightHandTracker)
	) {
		return true
	}
	val allTrackers = skeleton.humanPoseManager.server?.allTrackers
	if (allTrackers != null) {
		for (i in 0 until allTrackers.size) {
			if (isActiveOpenVrOptical(allTrackers[i])) return true
		}
	}
	val fallback = skeleton.highRateRecorder.fallbackTrackersOverride
	if (fallback != null && fallback !== allTrackers) {
		for (i in 0 until fallback.size) {
			if (isActiveOpenVrOptical(fallback[i])) return true
		}
	}
	return false
}

internal fun IkHeadingManager.buildSnapshot(): IkHeadingManager.IkStatusSnapshot {
	val cfg = configManager.config
	val ahSnap = autoHeading.refreshSnapshot()
	val stSnap = trackerPositionEstimator.lastSnapshot
	val propSnap = proportions.snapshot(skeleton.humanPoseManager)
	val shouldPrompt = !cfg.proportionsPromptDismissed &&
		propSnap.status != PhysicsProportionsCalibrator.ProportionsStatus.CALIBRATED.name

	analyticalSpine.copyLatestDeltas(deltasScratch)
	val deltasDeg = DoubleArray(IkDefaults.SPINE_OUT_DIM) { i -> deltasScratch[i].toDouble() * IkDefaults.RAD_TO_DEG }

	val measuredFs = if (preUpdateTickSamples >= 2 && emaTickDtNs > 0L) {
		kotlin.math.round((1_000_000_000.0 / emaTickDtNs) * 10.0) / 10.0
	} else {
		200.0
	}
	val rec = skeleton.highRateRecorder
	val seatedTel = seatedLyingDrift.getTelemetry()
	val shiftSnap = sessionShiftDetector.snapshot()
	val swapAlert = liveSwapMonitor.activeAlert
	val swapPrim = swapAlert?.primary
	val prm = propRecMeta
	val mrm = mountRecMeta
	val srm = setupRecMeta
	// Read each result once. A late save cannot change another capture's banner.
	val propFile = prm.info
	val mountFile = mrm.info
	val setupFile = srm.info
	return IkHeadingManager.IkStatusSnapshot(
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
			onlineMountingEnabled = cfg.onlineMountingEnabled,
			seatedDriftEnabled = cfg.seatedDriftEnabled,
			backgroundReferenceEstimatorEnabled = cfg.backgroundReferenceEstimatorEnabled,
			sharkEnabled = cfg.sharkEnabled,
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
			savedRecordingPath = propFile?.path,
			savedRecordingName = propFile?.fileName,
			savedRecordingBytes = propFile?.bytes ?: 0L,
			autoStoppedAtLimit = prm.autoStopped,
		),
		recorder = RecorderView(
			recording = rec.isRecording,
			elapsedSec = rec.getElapsedSec(),
			framesWritten = rec.getFramesWritten(),
			lastFileName = rec.getLastFileName(),
		),
		mounting = mounting.snapshot().copy(savedRecordingPath = mountFile?.path, savedRecordingName = mountFile?.fileName, savedRecordingBytes = mountFile?.bytes ?: 0L, autoStoppedAtLimit = mrm.autoStopped),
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
		liveSwap = IkHeadingManager.LiveSwapView(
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
		firstTimeSetup = firstTimeSetup.snapshot(skeleton).copy(savedRecordingPath = setupFile?.path, savedRecordingName = setupFile?.fileName, savedRecordingBytes = setupFile?.bytes ?: 0L, autoStoppedAtLimit = srm.autoStopped),
		backgroundReference = backgroundReferenceEstimator.getSnapshot(),
		filteringWarning = computeFilteringWarning(),
		customDriverPromptShown = cfg.customDriverPromptShown,
		customSteamVrDriverActive = computeCustomSteamVrDriverActive(),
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
private fun IkHeadingManager.buildTrackerVisuals(ahSnap: HeadingActuator.HeadingSnapshot): List<TrackerVisualView> {
	val hpm = skeleton.humanPoseManager
	val chestLen = hpm.getOffset(SkeletonConfigOffsets.CHEST).toDouble()
	val lWa = hpm.getOffset(SkeletonConfigOffsets.WAIST).toDouble()
	val lHi = hpm.getOffset(SkeletonConfigOffsets.HIP).toDouble()
	val lTh = hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG).toDouble()
	val lSn = hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG).toDouble()
	val lUa = hpm.getOffset(SkeletonConfigOffsets.UPPER_ARM).toDouble()
	val wh = 0.5 * hpm.getOffset(SkeletonConfigOffsets.HIPS_WIDTH).toDouble()

	val out = ArrayList<TrackerVisualView>(9)
	val isWaistInPelvisSlot0 = skeleton.hipTracker == null && skeleton.waistTracker != null
	val gE8 = trackerPositionEstimator.isEdgeGreen(IkDefaults.EDGE_HIP_CHEST_DIRECT) ||
		trackerPositionEstimator.isEdgeWarmTrusted(IkDefaults.EDGE_HIP_CHEST_DIRECT)

	// 0: HIP (prefer well-conditioned E2/E3 for axial Y, and spine-centerline E0/E8 for horizontal XZ so HIP shares WAIST's depth frame)
	run {
		val gW = trackerPositionEstimator.isEdgeGreen(0) || trackerPositionEstimator.isEdgeWarmTrusted(0)
		val useL = trackerPositionEstimator.isEdgeGreen(2) || trackerPositionEstimator.isEdgeWarmTrusted(2)
		val useR = trackerPositionEstimator.isEdgeGreen(3) || trackerPositionEstimator.isEdgeWarmTrusted(3)
		val learned = !isWaistInPelvisSlot0 && (useL || useR || gW || gE8)
		val rawLoc = if (!learned) {
			doubleArrayOf(0.0, -0.5 * lHi, +0.055)
		} else if (useL || useR) {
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
			var rx = sx / c
			val ry = sy / c
			var rz = sz / c
			if (gW) {
				trackerPositionEstimator.copyEdgeU(0, u6Scratch)
				rx = -u6Scratch[0]
				rz = -u6Scratch[2]
			} else if (gE8) {
				trackerPositionEstimator.copyEdgeU(IkDefaults.EDGE_HIP_CHEST_DIRECT, u6Scratch)
				rx = -u6Scratch[0]
				rz = -u6Scratch[2]
			}
			doubleArrayOf(rx, ry, rz)
		} else if (gW) {
			trackerPositionEstimator.copyEdgeU(0, u6Scratch)
			doubleArrayOf(-u6Scratch[0], -u6Scratch[1], -u6Scratch[2])
		} else {
			trackerPositionEstimator.copyEdgeU(IkDefaults.EDGE_HIP_CHEST_DIRECT, u6Scratch)
			doubleArrayOf(-u6Scratch[0], +0.5 * lWa - u6Scratch[1], -u6Scratch[2])
		}
		out.add(
			makeVisual(
				"HIP", BoneType.HIP, skeleton.hipBone, skeleton.hipTracker,
				learned, rawLoc, rMin = 0.035, rDefault = 0.055, rMax = 0.090,
				nomZ = +0.055, ahSnap.appliedYawDeg[0],
			),
		)
	}

	// 1: WAIST (bone head = WAIST->CHEST joint; in 6T WAIST+CHEST waist occupies OTPE slot 0 -> E2/E3 axial Y with E8 spine-centerline XZ)
	run {
		val learned: Boolean
		val rawLoc: DoubleArray
		val waistYawDeg: Double
		if (isWaistInPelvisSlot0) {
			val useL = trackerPositionEstimator.isEdgeGreen(2) || trackerPositionEstimator.isEdgeWarmTrusted(2)
			val useR = trackerPositionEstimator.isEdgeGreen(3) || trackerPositionEstimator.isEdgeWarmTrusted(3)
			learned = useL || useR || gE8
			rawLoc = if (useL || useR) {
				var sx = 0.0
				var sy = 0.0
				var sz = 0.0
				var c = 0
				if (useL) {
					trackerPositionEstimator.copyEdgeU(2, u6Scratch)
					sx += -wh - u6Scratch[0]
					sy += -(lWa + lHi) - u6Scratch[1]
					sz += -u6Scratch[2]
					c++
				}
				if (useR) {
					trackerPositionEstimator.copyEdgeU(3, u6Scratch)
					sx += +wh - u6Scratch[0]
					sy += -(lWa + lHi) - u6Scratch[1]
					sz += -u6Scratch[2]
					c++
				}
				var rx = sx / c
				val ry = sy / c
				var rz = sz / c
				if (gE8) {
					trackerPositionEstimator.copyEdgeU(IkDefaults.EDGE_HIP_CHEST_DIRECT, u6Scratch)
					rx = -u6Scratch[0]
					rz = -u6Scratch[2]
				}
				doubleArrayOf(rx, ry, rz)
			} else if (gE8) {
				trackerPositionEstimator.copyEdgeU(IkDefaults.EDGE_HIP_CHEST_DIRECT, u6Scratch)
				doubleArrayOf(-u6Scratch[0], -u6Scratch[1], -u6Scratch[2])
			} else {
				doubleArrayOf(0.0, -0.5 * lWa, +0.060)
			}
			waistYawDeg = ahSnap.appliedYawDeg[0]
		} else {
			learned = trackerPositionEstimator.isEdgeGreen(1) || trackerPositionEstimator.isEdgeWarmTrusted(1)
			rawLoc = if (learned) {
				trackerPositionEstimator.copyEdgeU(1, u6Scratch)
				doubleArrayOf(-u6Scratch[0], -u6Scratch[1], -u6Scratch[2])
			} else {
				doubleArrayOf(0.0, -0.5 * lWa, +0.060)
			}
			waistYawDeg = ahSnap.appliedYawDeg[1]
		}
		out.add(
			makeVisual(
				"WAIST", BoneType.WAIST, skeleton.waistBone, skeleton.waistTracker,
				learned, rawLoc, rMin = 0.040, rDefault = 0.060, rMax = 0.110,
				nomZ = +0.060, waistYawDeg,
			),
		)
	}

	// 2: CHEST (chestBone head is chestLen above WAIST->CHEST joint; fall back to 6T E8 HIP->CHEST when E1 is absent)
	run {
		val gE1 = trackerPositionEstimator.isEdgeGreen(1) || trackerPositionEstimator.isEdgeWarmTrusted(1)
		val learned = gE1 || gE8
		val rawLoc = if (gE1) {
			trackerPositionEstimator.copyEdgeU(1, u6Scratch)
			doubleArrayOf(-u6Scratch[3], -chestLen - u6Scratch[4], -u6Scratch[5])
		} else if (gE8) {
			trackerPositionEstimator.copyEdgeU(IkDefaults.EDGE_HIP_CHEST_DIRECT, u6Scratch)
			val chestE8ShiftY = if (isWaistInPelvisSlot0) 0.0 else 0.5 * lWa
			doubleArrayOf(-u6Scratch[3], -chestLen - chestE8ShiftY - u6Scratch[4], -u6Scratch[5])
		} else {
			doubleArrayOf(0.0, -0.5 * chestLen, -0.100)
		}
		val chTracker = IkDefaults.sensor(skeleton, IkDefaults.IMU_CHEST)
		out.add(
			makeVisual(
				"CHEST", BoneType.CHEST, skeleton.chestBone, chTracker,
				learned, rawLoc, rMin = 0.060, rDefault = 0.100, rMax = 0.150,
				nomZ = -0.100, ahSnap.appliedYawDeg[2],
			),
		)
	}

	// 3: LEFT_UPPER_LEG (bone head = L hip -> -u_c(E2), fallback to knee edge E4 -> [0, -lTh, 0] - u_p(E4))
	out.add(
		makeThighEdgeVisual(
			"LEFT_UPPER_LEG", BoneType.LEFT_UPPER_LEG, skeleton.leftUpperLegBone,
			skeleton.leftUpperLegTracker, hipEdgeIndex = 2, kneeEdgeIndex = 4, lTh = lTh,
			nominal = doubleArrayOf(0.0, -0.5 * lTh, -0.055),
			rMin = 0.035, rDefault = 0.055, rMax = 0.095, nomZ = -0.055,
			appliedYawDeg = ahSnap.appliedYawDeg[3],
		),
	)

	// 4: RIGHT_UPPER_LEG (bone head = R hip -> -u_c(E3), fallback to knee edge E5 -> [0, -lTh, 0] - u_p(E5))
	out.add(
		makeThighEdgeVisual(
			"RIGHT_UPPER_LEG", BoneType.RIGHT_UPPER_LEG, skeleton.rightUpperLegBone,
			skeleton.rightUpperLegTracker, hipEdgeIndex = 3, kneeEdgeIndex = 5, lTh = lTh,
			nominal = doubleArrayOf(0.0, -0.5 * lTh, -0.055),
			rMin = 0.035, rDefault = 0.055, rMax = 0.095, nomZ = -0.055,
			appliedYawDeg = ahSnap.appliedYawDeg[4],
		),
	)

	// 5: LEFT_LOWER_LEG (bone head = L knee -> localOffset = -u_c(edge 4))
	out.add(
		makeChildEdgeVisual(
			"LEFT_LOWER_LEG", BoneType.LEFT_LOWER_LEG, skeleton.leftLowerLegBone,
			skeleton.leftLowerLegTracker, 4,
			doubleArrayOf(0.0, -0.5 * lSn, -0.035),
			rMin = 0.025, rDefault = 0.035, rMax = 0.065, nomZ = -0.035,
			ahSnap.appliedYawDeg[5],
		),
	)

	// 6: RIGHT_LOWER_LEG (bone head = R knee -> localOffset = -u_c(edge 5))
	out.add(
		makeChildEdgeVisual(
			"RIGHT_LOWER_LEG", BoneType.RIGHT_LOWER_LEG, skeleton.rightLowerLegBone,
			skeleton.rightLowerLegTracker, 5,
			doubleArrayOf(0.0, -0.5 * lSn, -0.035),
			rMin = 0.025, rDefault = 0.035, rMax = 0.065, nomZ = -0.035,
			ahSnap.appliedYawDeg[6],
		),
	)

	// 7: LEFT_UPPER_ARM (bone head = L shoulder -> localOffset = -u_c(edge 6))
	out.add(
		makeChildEdgeVisual(
			"LEFT_UPPER_ARM", BoneType.LEFT_UPPER_ARM, skeleton.leftUpperArmBone,
			skeleton.leftUpperArmTracker, 6,
			doubleArrayOf(-0.065, -0.45 * lUa, 0.0),
			rMin = 0.035, rDefault = 0.065, rMax = 0.095, nomZ = +0.065,
			ahSnap.appliedYawDeg[7],
		),
	)

	// 8: RIGHT_UPPER_ARM (bone head = R shoulder -> localOffset = -u_c(edge 7))
	out.add(
		makeChildEdgeVisual(
			"RIGHT_UPPER_ARM", BoneType.RIGHT_UPPER_ARM, skeleton.rightUpperArmBone,
			skeleton.rightUpperArmTracker, 7,
			doubleArrayOf(+0.065, -0.45 * lUa, 0.0),
			rMin = 0.035, rDefault = 0.065, rMax = 0.095, nomZ = +0.065,
			ahSnap.appliedYawDeg[8],
		),
	)

	return out
}

private fun IkHeadingManager.makeThighEdgeVisual(
	bodyPart: String,
	boneType: BoneType,
	bone: Bone,
	tracker: dev.slimevr.tracking.trackers.Tracker?,
	hipEdgeIndex: Int,
	kneeEdgeIndex: Int,
	lTh: Double,
	nominal: DoubleArray,
	rMin: Double,
	rDefault: Double,
	rMax: Double,
	nomZ: Double,
	appliedYawDeg: Double,
): TrackerVisualView {
	val hipLearned = trackerPositionEstimator.isEdgeGreen(hipEdgeIndex) ||
		trackerPositionEstimator.isEdgeWarmTrusted(hipEdgeIndex)
	val kneeLearned = !hipLearned &&
		(trackerPositionEstimator.isEdgeGreen(kneeEdgeIndex) || trackerPositionEstimator.isEdgeWarmTrusted(kneeEdgeIndex))
	val learned = hipLearned || kneeLearned
	val rawLoc = if (hipLearned) {
		trackerPositionEstimator.copyEdgeU(hipEdgeIndex, u6Scratch)
		doubleArrayOf(-u6Scratch[3], -u6Scratch[4], -u6Scratch[5])
	} else if (kneeLearned) {
		trackerPositionEstimator.copyEdgeU(kneeEdgeIndex, u6Scratch)
		doubleArrayOf(-u6Scratch[0], -lTh - u6Scratch[1], -u6Scratch[2])
	} else {
		nominal
	}
	return makeVisual(bodyPart, boneType, bone, tracker, learned, rawLoc, rMin, rDefault, rMax, nomZ, appliedYawDeg)
}

private fun IkHeadingManager.makeChildEdgeVisual(
	bodyPart: String,
	boneType: BoneType,
	bone: Bone,
	tracker: dev.slimevr.tracking.trackers.Tracker?,
	edgeIndex: Int,
	nominal: DoubleArray,
	rMin: Double,
	rDefault: Double,
	rMax: Double,
	nomZ: Double,
	appliedYawDeg: Double,
): TrackerVisualView {
	val learned = trackerPositionEstimator.isEdgeGreen(edgeIndex) ||
		trackerPositionEstimator.isEdgeWarmTrusted(edgeIndex)
	val rawLoc = if (learned) {
		trackerPositionEstimator.copyEdgeU(edgeIndex, u6Scratch)
		doubleArrayOf(-u6Scratch[3], -u6Scratch[4], -u6Scratch[5])
	} else {
		nominal
	}
	return makeVisual(bodyPart, boneType, bone, tracker, learned, rawLoc, rMin, rDefault, rMax, nomZ, appliedYawDeg)
}

private fun IkHeadingManager.makeVisual(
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
		// Match the bone's downstream world yaw before deriving both the PCB pose and
		// its radial offset. The local mounting twist belongs to the bone alone.
		val stockPcb = tracker.resetsHandler.getWorldHeadingFix() * tracker.getRawRotation()
		val armAwaitingReset = tracker.needReset &&
			(tracker === skeleton.leftUpperArmTracker || tracker === skeleton.rightUpperArmTracker)
		val controllerArm = (tracker === skeleton.leftUpperArmTracker && skeleton.isTrackingLeftArmFromController) ||
			(tracker === skeleton.rightUpperArmTracker && skeleton.isTrackingRightArmFromController)
		// Paused tracking retains the corrected body pose and its last delivered yaw.
		val yaw = if (armAwaitingReset || controllerArm) 0f else getDownstreamYawRadForTracker(tracker)
		pcbWorldRot = if (abs(yaw) > 1e-5f) {
			val half = 0.5 * yaw
			(Quaternion(cos(half).toFloat(), 0f, sin(half).toFloat(), 0f) * stockPcb).unit()
		} else {
			stockPcb.unit()
		}
		pcbLocalRot = (boneRot.inv() * pcbWorldRot).unit()
	} else {
		pcbWorldRot = boneRot
		pcbLocalRot = Quaternion.IDENTITY
	}

	// Keep exact axial height y from OnlineTrackerPositionEstimator. Project horizontal offset
	// u_xz onto the PCB +Z normal n_xz (clamped to [rMin, rMax] with smooth tanh sign flip).
	// For learned shins with posterior tibial bow (uz > 0): when anterior-facing (nz < 0), blend
	// negative sDot smoothly toward rDefault when outer-facing or laterally aligned with n_xz;
	// when lateral-facing with posterior tilt (nz > 0) and outer-side offset (outerSign * ux > 0),
	// remove the spurious posterior-bow cross-term (uz * nz) so bow skew never flips the preview inward.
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
		val ux = rawLocalOffset[0]
		val uz = rawLocalOffset[2]
		val isShin = bodyPart == "LEFT_LOWER_LEG" || bodyPart == "RIGHT_LOWER_LEG"
		if (isShin) {
			if (!learned) {
				doubleArrayOf(rDefault * nx, rawLocalOffset[1], rDefault * nz)
			} else {
				val outerSign = if (bodyPart == "LEFT_LOWER_LEG") -1.0 else 1.0
				val tOuter = ((outerSign * nx - 0.02) / 0.80).coerceIn(0.0, 1.0)
				val wOuter = tOuter * tOuter * (3.0 - 2.0 * tOuter)
				val tLat = ((ux * nx - 0.002) / 0.010).coerceIn(0.0, 1.0)
				val wLat = tLat * tLat * (3.0 - 2.0 * tLat)
				val tAnt = (-nz / 0.04).coerceIn(0.0, 1.0)
				val wAnt = tAnt * tAnt * (3.0 - 2.0 * tAnt)
				val tBow = (uz / 0.045).coerceIn(0.0, 1.0)
				val wBow = tBow * tBow * (3.0 - 2.0 * tBow)
				val wBowKeep = wAnt * wBow * max(wOuter, wLat)
				val tLatN = ((abs(nx) - 0.30) / 0.50).coerceIn(0.0, 1.0)
				val wLatN = tLatN * tLatN * (3.0 - 2.0 * tLatN)
				val tOutU = ((outerSign * ux) / 0.004).coerceIn(0.0, 1.0)
				val wOutU = tOutU * tOutU * (3.0 - 2.0 * tOutU)
				val bowPosBias = if (nz > 0.0 && uz > 0.0) (uz * nz) * wLatN * wOutU else 0.0
				val sDot = ux * nx + uz * nz - bowPosBias
				val sDotEff = sDot + wBowKeep * max(0.0, rDefault - sDot)
				val rMag = max(rMin, min(rMax, abs(sDotEff)))
				val rVisOffset = rMag * tanh(sDotEff / 0.010)
				doubleArrayOf(rVisOffset * nx, rawLocalOffset[1], rVisOffset * nz)
			}
		} else {
			val sDot = ux * nx + uz * nz
			val rVisOffset = if (!learned) {
				rDefault
			} else {
				val rMag = max(rMin, min(rMax, abs(sDot)))
				rMag * tanh(sDot / 0.004)
			}
			doubleArrayOf(rVisOffset * nx, rawLocalOffset[1], rVisOffset * nz)
		}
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

package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import kotlin.math.abs
import kotlin.math.max
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator as Mount
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver as Solver

/** Lengths and mounts come from the same observation. Only the approved fields are committed. */
class PhysicsProportionsCalibrator {
	enum class ProportionsStatus {
		RAW_DEFAULT,
		HEIGHT_SCALED_ONLY,
		CALIBRATED,
	}

	enum class CaptureState {
		IDLE,
		CAPTURING,
		SOLVING,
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
		val o24Index: Int,
		val label: String,
		val votes: Int,
		val r2: Double,
		val vertCorr: Double,
	) {
		val polarityOp: Int
			get() = o24Index
	}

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
		val defaultApplySwaps: Boolean = TrackerRoles.defaultApplySwapsForCandidates(
			candidates = swapCandidates,
			snrLr = swapSnrLr,
			hasUnassigned = false,
			lrConfident = swapLrConfident,
		),
		val accelPolarityQuarantinedMask: Int = 0,
		val strapVerifiedMask: Int = 0,
		val strapShiftedMask: Int = 0,
		val strapFitReport: StrapPriorFitReport? = null,
		val accelPolarityO24Idx: IntArray = IntArray(Mount.MAX_SLOTS),
		val accelPolarityFaultMask: Int = 0,
		val accelPolarityEvaluatedMask: Int = 0,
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
		const val DEFAULT_HEIGHT_M = 1.58
		const val EYE_HEIGHT_TO_FULL_RATIO = 0.936
		const val MAX_FRAMES = IkCaptureBuffer.DEFAULT_MAX_FRAMES

		fun detectStatus(hpm: HumanPoseManager) = classify(DoubleArray(boneOffsets.size) { hpm.getOffset(boneOffsets[it]).toDouble() })

		internal fun classify(bones: DoubleArray): DetectorResult {
			var height = 0.0
			for (i in Solver.BONE_NECK..Solver.BONE_LOWER_LEG) height += bones[i]
			val scale = height / DEFAULT_HEIGHT_M
			var raw = 0.0
			var scaled = 0.0
			for (i in bones.indices) {
				val d = boneOffsets[i].defaultValue.toDouble()
				val longitudinal = i in Solver.BONE_NECK..Solver.BONE_LOWER_LEG || i >= Solver.BONE_UPPER_ARM
				raw = max(raw, abs(bones[i] - d) * 100.0)
				scaled = max(scaled, abs(bones[i] - if (longitudinal) d * scale else d) * 100.0)
			}
			val status = when {
				raw < 0.3 -> ProportionsStatus.RAW_DEFAULT
				scaled < 0.8 -> ProportionsStatus.HEIGHT_SCALED_ONLY
				else -> ProportionsStatus.CALIBRATED
			}
			return DetectorResult(status, raw, scaled, height * 100.0)
		}

		internal fun proposal(
			r: Solver.SolveResult,
			g: CalibGeometry,
			mount: Mount.SolveOutcome,
			n: Int,
			floor: Double,
			turns: Int,
			bends: Int,
		): CalibrationProposal {
			val proposed = LinkedHashMap<SkeletonConfigOffsets, Float>()
			val diffs = ArrayList<OffsetDiff>()
			val gamma = LinkedHashMap<String, Double>()
			val sigma = LinkedHashMap<String, Double>()
			for (i in boneOffsets.indices) {
				val key = boneOffsets[i]
				val before = g.bones[i]
				val after = r.boneLengthsM[i]
				gamma[key.configKey] = r.boneGamma[i]
				sigma[key.configKey] = r.boneSigmaM[i] * 100.0
				if (i >= Solver.BONE_SHOULDERS_WIDTH && !r.armsSolved) continue
				if (i == Solver.BONE_SHOULDERS_WIDTH && (Solver.isCustomCalibratedShouldersWidth(g.status, before) || abs(after - before) <= 1e-4)) continue
				if (!after.isFinite()) return failure("Invalid length for ${key.configKey}")
				proposed[key] = after.toFloat()
				diffs.add(OffsetDiff(key.configKey, 100 * before, 100 * after, 100 * (after - before)))
			}
			val active = r.connected.indices.filter { r.connected[it] }
			val info = mount.result
			return CalibrationProposal(
				ok = true,
				message = "Solved from $n frames. ${info.summary}",
				hmdHeightCm = (if (r.floorMismatchDetected) r.eyeHeightM else r.hmdStandYM - floor) * 100.0,
				eyeHeightCm = r.eyeHeightM * 100.0,
				estimatedFullHeightCm = r.estimatedFullHeightM * 100.0,
				footSlideOldCm = r.footSlideOldCm,
				footSlideNewCm = r.footSlideNewCm,
				headTurnFrames = r.headTurnFrames.takeIf { it > 0 } ?: turns,
				squatBendFrames = r.squatBendFrames.takeIf { it > 0 } ?: bends,
				mountingAvailable = mount.valid,
				mountingAppliedCount = info.appliedCount,
				mountingTotalCount = info.totalCount,
				mountingSkippedParts = info.skippedParts,
				mountingSummary = info.summary,
				armsSolved = r.armsSolved, armFrames = r.armFrames, armSphereRmsCm = r.armRmsCm, armSummary = r.armSummary,
				floorMismatchDetected = r.floorMismatchDetected, estimatedFloorOffsetCm = 100.0 * r.rawFloorOffsetM,
				diffs = diffs, proposedMeters = proposed,
				solvedStrapWarmStart = mount.solvedStrapWarmStart, solvedStrapGamma = mount.solvedStrapGamma,
				swapCandidates = r.swapCandidates, swapSnrLr = r.swapSnrLr, swapLrConfident = r.swapLrConfident,
				boneGamma = gamma, boneSigmaCm = sigma,
				rawFloorOffsetM = r.rawFloorOffsetM, yFloorM = r.yFloorM, yFloorSigmaCm = r.yFloorSigmaM * 100.0,
				accelPolarityFaults = mount.accelPolarityFaults,
				mountGamma = active.associate { Mount.BODY_PARTS[it] to r.mountGamma[it] },
				mountSigmaDeg = active.associate { Mount.BODY_PARTS[it] to r.mountSigmaDeg[it] },
				verifiedRoleSlots = mount.verifiedRoleSlots, accelPolarityQuarantinedMask = mount.accelPolarityQuarantinedMask,
				strapVerifiedMask = mount.strapVerifiedMask, strapShiftedMask = mount.strapShiftedMask, strapFitReport = mount.strapFitReport,
				accelPolarityO24Idx = r.accelPolarityO24Idx.copyOf(Mount.MAX_SLOTS),
				accelPolarityFaultMask = r.accelPolarityFaultMask,
				accelPolarityEvaluatedMask = r.accelPolarityEvaluatedMask,
			)
		}

		internal fun failure(message: String) = CalibrationProposal(
			false, message, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, false,
			0, 0, emptyList(), "", false, 0, 0.0, "", false, 0.0, emptyList(), emptyMap(),
		)

		internal fun applyLengths(s: HumanSkeleton, p: CalibrationProposal, hasMount: Boolean) {
			val hpm = s.humanPoseManager
			for ((k, v) in p.proposedMeters) hpm.setOffset(k, v)
			hpm.updateNodeOffsetsInSkeleton()
			hpm.server?.let { server ->
				if (p.eyeHeightCm > 40.0) {
					server.configManager.vrConfig.skeleton.hmdHeight = (p.eyeHeightCm / 100.0).toFloat()
					server.configManager.vrConfig.skeleton.floorHeight = 0f
				}
				hpm.saveConfig()
				server.configManager.saveConfig()
			}
			if (!s.localizer.getEnabled()) s.legTweaks.resetFloorLevel()
			if (!hasMount) {
				s.legTweaks.resetBuffer()
				s.localizer.reset()
			}
		}
	}

	var captureState = CaptureState.IDLE
		private set
	var lastProposal: CalibrationProposal? = null
		private set
	var lastError: String? = null
		private set

	@Volatile
	private var lastPolarity = CalibPolarityHandoff()

	val lastAppliedRolesSwapped: Boolean get() = lastPolarity.rolesSwappedToCanonical
	val lastAppliedPolarityO24Idx: IntArray? get() = lastPolarity.o24Idx
	val lastAppliedPolarityQuarantinedMask: Int get() = lastPolarity.quarantinedMask
	val lastAppliedPolarityEvaluatedMask: Int get() = lastPolarity.evaluatedMask
	val lastAppliedPolarityRawSlotForCanonical: IntArray? get() = lastPolarity.rawSlotForCanonical

	private val slots = arrayOfNulls<Tracker>(Mount.MAX_SLOTS)
	internal var frames: IkCaptureBuffer? = null
		private set
	private var pending: Mount.SolveOutcome? = null

	fun startCapture() {
		cancelCapture()
		frames = IkCaptureBuffer()
		captureState = CaptureState.CAPTURING
	}

	fun cancelCapture() {
		frames = null
		slots.fill(null)
		lastError = null
		lastProposal = null
		pending = null
		captureState = CaptureState.IDLE
	}

	fun captureTickFromSkeleton(skeleton: HumanSkeleton, nowNs: Long = System.nanoTime()) {
		val b = frames ?: return
		Mount.fillSkeletonTrackers11(skeleton, slots)
		b.read(skeleton, slots, nowNs)
	}

	internal fun freeze(g: CalibGeometry, priors: Mount.Companion.OtpePriorContext, floor: Double = 0.0): CalibBatch {
		val b = checkNotNull(frames)
		frames = null
		slots.fill(null)
		captureState = CaptureState.SOLVING
		return CalibBatch(b, g, priors, false, floor = floor)
	}

	internal fun finish(value: CalibResult): CalibrationProposal {
		val prop = checkNotNull(value.proportions)
		if (prop.ok) {
			lastProposal = prop
			pending = value.mount
			captureState = CaptureState.SOLVED
		} else {
			lastError = prop.message
			captureState = CaptureState.ERROR
		}
		return prop
	}

	@JvmOverloads
	fun stopAndSolve(hpm: HumanPoseManager, yFloorM: Double = 0.0): CalibrationProposal {
		if (frames == null) return lastProposal ?: failure(lastError ?: "No active capture")
		return finish(freeze(CalibGeometry(hpm), Mount.Companion.OtpePriorContext(), yFloorM).solve())
	}

	@JvmOverloads
	fun applyLastProposal(
		skeleton: HumanSkeleton,
		applyMounting: Boolean = true,
		applySwaps: Boolean = false,
	): Boolean = commit(skeleton, null, applyMounting, applySwaps) != null

	internal fun commit(
		skeleton: HumanSkeleton,
		est: OnlineTrackerPositionEstimator?,
		applyMounting: Boolean,
		applySwaps: Boolean,
	): CalibCommit? {
		val p = lastProposal ?: return null
		val m = pending ?: return null
		pending = null
		val swapped = applySwaps && p.swapDetected && CalibRoles.permute(skeleton, m.rawSlotForCanonical)
		val mounted = applyMounting && m.valid && Mount.applyOutcomeToSkeleton(m, skeleton, "PhysicsProportionsV2", swapped) > 0
		applyLengths(skeleton, p, mounted)
		val warm = if (swapped) m.solvedStrapWarmStart else Mount.filterStrapWarmStartForUnswapped(m.solvedStrapWarmStart, m.rawSlotForCanonical)
		if (est != null && mounted) Mount.mergeOtpeWarmStartFromOutcome(est, skeleton, m, warm, swapped, true)
		val polarity = CalibPolarityHandoff.fromOutcome(m, swapped, if (swapped) null else m.rawSlotForCanonical)
		lastPolarity = polarity
		lastProposal = p.copy(solvedStrapWarmStart = warm, swapCandidates = emptyList(), swapDetected = false, swapCount = 0, defaultApplySwaps = false)
		captureState = CaptureState.IDLE
		val commitArmCalMask = if (mounted) Mount.effectiveArmCalMask(m, swapped) else 0
		return CalibCommit(
			mounted,
			swapped,
			m.solvedStrapGamma,
			polarity,
			armCalMask = commitArmCalMask,
			armGripRayAndDist = if (commitArmCalMask != 0) m.armGripRayAndDist else null,
		)
	}

	fun snapshot(hpm: HumanPoseManager): CalibratorSnapshot {
		val d = detectStatus(hpm)
		val b = frames
		// readyToSolve only unlocks Stop after a minimum capture window; physical observability is checked on solve.
		val canStop = captureState == CaptureState.CAPTURING && b != null && b.count >= 150 && b.duration >= 5.0
		return CalibratorSnapshot(
			d.status.name, captureState.name, d.maxDiffRawCm, d.maxDiffScaledCm, d.currentHeightCm,
			d.currentHeightCm, d.currentHeightCm / EYE_HEIGHT_TO_FULL_RATIO, b?.duration ?: 0.0, b?.count ?: 0,
			b?.turns ?: 0, b?.bends ?: 0, canStop, lastProposal, lastError,
		)
	}
}

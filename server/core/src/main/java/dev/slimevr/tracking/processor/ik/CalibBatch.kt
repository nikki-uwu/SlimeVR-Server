package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets as Offset
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator.Companion as Mount
import dev.slimevr.tracking.processor.ik.PhysicsProportionsCalibrator.Companion as Proportions
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver as Solver

internal val boneOffsets = arrayOf(
	Offset.HEAD, Offset.NECK, Offset.UPPER_CHEST, Offset.CHEST, Offset.WAIST, Offset.HIP,
	Offset.UPPER_LEG, Offset.LOWER_LEG, Offset.HIPS_WIDTH, Offset.SHOULDERS_WIDTH,
	Offset.SHOULDERS_DISTANCE, Offset.UPPER_ARM, Offset.LOWER_ARM,
)

internal class CalibGeometry(hpm: HumanPoseManager? = null, custom: DoubleArray? = null) {
	val bones = custom?.copyOf() ?: DoubleArray(boneOffsets.size) { i ->
		val key = boneOffsets[i]
		(hpm?.getOffset(key) ?: key.defaultValue).toDouble()
	}
	val handY = hpm?.getOffset(Offset.HAND_Y)?.toDouble() ?: 0.035
	val handZ = hpm?.getOffset(Offset.HAND_Z)?.toDouble() ?: 0.13
	val status = Proportions.classify(bones).status

	fun matches(hpm: HumanPoseManager): Boolean {
		for (i in bones.indices) if (bones[i] != hpm.getOffset(boneOffsets[i]).toDouble()) return false
		return handY == hpm.getOffset(Offset.HAND_Y).toDouble() && handZ == hpm.getOffset(Offset.HAND_Z).toDouble()
	}
}

internal class CalibResult(
	val mount: ContinuousMountingCalibrator.SolveOutcome,
	val proportions: PhysicsProportionsCalibrator.CalibrationProposal?,
	val armSidesKnown: Boolean = false,
)

/**
 * The foreground relinquishes its arrays when creating this job. All state reachable
 * here is privately owned data, including the frame, role and calibration priors.
 */
internal class CalibBatch(
	buffer: IkCaptureBuffer,
	private val geometry: CalibGeometry,
	private val priors: ContinuousMountingCalibrator.Companion.OtpePriorContext,
	private val fixedLengths: Boolean,
	private val anchor: Solver.StandAnchorInput? = null,
	private val floor: Double = 0.0,
	private val mapping: IntArray? = null,
	private val blind: Boolean = false,
	private val error: String? = null,
) {
	private val duration = buffer.duration
	private val turns = buffer.turns
	private val bends = buffer.bends
	private val mountable = buffer.mountable
	private val input = buffer.input(mapping)

	fun solve(): CalibResult {
		val reason = when {
			error != null -> error
			input.nFrames < 8 || duration < 0.25 -> "Not enough frames captured (${input.nFrames}). Record at least 1 second of motion."
			else -> null
		}
		if (reason != null) return failure(reason)
		val config = Solver.SolveConfig(
			fixedBoneLengths = fixedLengths,
			initialBoneLengthsM = geometry.bones,
			priorStatus = geometry.status,
			yFloorHintM = floor,
			standAnchor = anchor,
			uNomPriors = priors.uNomPriors,
			usingLearnedU = priors.priorValidMask != 0,
			blindUnassignedMode = blind,
			handOffsetY = geometry.handY,
			handOffsetZ = geometry.handZ,
		)
		val solved = Solver.solveWithStrapFitAndSpliceFlag(
			input = input,
			config = config,
			priorUInBnew = if (priors.priorValidMask != 0) priors.uNomPriors else null,
			priorValidMask = priors.priorValidMask,
			priorRRightOldQ4 = priors.priorRRightOldQ4,
			priorHasMnt = priors.priorHasMnt,
		)
		val r = solved.result
		if (!r.solved) return failure(r.message)
		val mount = Mount.outcome(r, mountable, duration, solved.hasSpliceBreaks, solved.fitReport, mapping)
		val prop = if (fixedLengths) null else Proportions.proposal(r, geometry, mount, input.nFrames, floor, turns, bends)
		return CalibResult(mount, prop, r.armSidesKnown)
	}

	private fun failure(reason: String) = CalibResult(
		Mount.invalid(reason, anchor != null),
		if (fixedLengths) null else Proportions.failure(reason),
	)
}

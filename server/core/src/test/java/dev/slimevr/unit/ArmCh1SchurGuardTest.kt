package dev.slimevr.unit

import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator
import dev.slimevr.tracking.processor.ik.IkMath
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Right-arm sphere controls in room coordinates. Tangential displacement controls the
 * derivative of reach with respect to yaw. Repeating one slope makes reach and yaw
 * indistinguishable. Varying it within a bin supplies independent evidence.
 * Tier 1, one window per run. No direct writes into filter, likelihood or history state.
 */
internal fun armSweep(
	yaw: Double,
	mean: Double,
	spread: Double,
	held: Double = 0.0,
	anchored: Boolean = false,
	reverse: Boolean = false,
	bins: Int = 10,
): BackgroundReferenceEstimator.BackgroundReferenceResult {
	val upper = 0.28
	val radius = 0.36
	val offsets = mapOf(
		SkeletonConfigOffsets.HEAD to 0.08f,
		SkeletonConfigOffsets.NECK to 0.145f,
		SkeletonConfigOffsets.SHOULDERS_WIDTH to 0.35f,
		SkeletonConfigOffsets.SHOULDERS_DISTANCE to 0.08f,
		SkeletonConfigOffsets.UPPER_ARM to upper.toFloat(),
		SkeletonConfigOffsets.LOWER_ARM to 0.265f,
	)
	val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
	BackgroundSequence(BackgroundInput(left = false, offsets = offsets), bg).use { run ->
		bg.setBoneOffsetsFromSkeleton(run.input.skeleton)
		bg.setAppliedArmState(0.0, held, false, anchored)
		val tilt = Math.toRadians(38.0)
		val sinTilt = sin(tilt)
		val q = DoubleArray(36) { if (it % 4 == 3) 1.0 else 0.0 }
		val a = DoubleArray(27)
		val head = doubleArrayOf(0.0, 1.70, 0.0)
		val right = DoubleArray(3)
		val frames = 400 * bins
		repeat(frames) { i ->
			val t = i * 0.02
			// Supply a measured room reference without rotating the shoulders.
			val w = 2 * PI * 0.68
			head[0] = 0.07 * sin(w * t)
			head[2] = 0.07 * cos(w * t)
			for (k in 0..6) {
				a[k * 3] = -w * w * head[0]
				a[k * 3 + 2] = -w * w * head[2]
			}
			val az = 0.45 * sin(2 * PI * 0.35 * t)
			val measure = az + Math.toRadians(yaw)
			// Shortest rotation from +Y to the measured upper-arm axis.
			q[32] = sin(tilt / 2) * sin(measure)
			q[34] = -sin(tilt / 2) * cos(measure)
			q[35] = cos(tilt / 2)
			val radial = -(0.12 + 0.07 * cos(2 * PI * 0.21 * t)) / sinTilt
			val center = if (reverse && i >= frames / 2) -mean else mean
			val tangent = -(center + spread * sqrt(2.0) * sin(2 * PI * 0.29 * t)) / sinTilt
			val delta = radial + upper * sinTilt
			val h2 = radius * radius - delta * delta - tangent * tangent
			check(h2 >= 0.0)
			right[0] = head[0] + 0.175 + radial * cos(az) - tangent * sin(az)
			right[1] = head[1] - 0.145 - 0.08 - upper * cos(tilt) + sqrt(h2)
			right[2] = head[2] + 0.08 + radial * sin(az) + tangent * cos(az)
			check(run.input.send(bg, run.ns, q, a, head, q, right = right))
			run.frame++
		}
		val r = run.solve()
		check(r.obsState[2] != 0 && r.sigmaBgDeg[2] <= 15.0 && r.hasRightArm)
		return r
	}
}

class ArmCh1SchurGuardTest {
	@Test
	fun weakColdCurlDoesNotMoveTheArm() {
		val result = armSweep(5.5, 0.12, 0.05)
		assertEquals(0, result.armCtrlActiveMask)
		assertEquals(0.0, result.armDiagPrec[1])
		assertEquals(0, result.obsState[8])
	}

	@Test
	fun changingTheSlopePreservesASmallRescue() {
		val result = armSweep(4.8, 0.10, 0.073)
		assertEquals(2, result.armCtrlActiveMask)
		assertTrue(abs(IkMath.wrapDeg(result.psiBgDeg[8] - 4.8)) < 1.5)
	}

	@Test
	fun compareSmallAndLargeTurnsAcrossTheBranchCut() {
		val large = armSweep(-172.0, 0.12, 0.05, held = 173.0)
		assertEquals(2, large.armCtrlActiveMask)
		assertTrue(abs(IkMath.wrapDeg(large.psiBgDeg[8] + 172.0)) < 1.5)
		val small = armSweep(-177.0, 0.12, 0.05, held = 178.0)
		assertEquals(0, small.armCtrlActiveMask)
	}
}

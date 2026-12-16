package dev.slimevr.tracking.processor.ik

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

/** Tier 1, parallel-safe, 1 core, <128 MiB. Check the projection and eligibility on real predictions. */
class SeatedTorsoLimitTest {

	companion object {
		private const val DEG_TO_RAD = PI / 180.0

		private class TickBuf {
			val rawQx = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
			val rawQy = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
			val rawQz = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
			val rawQw = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS) { 1.0 }
			val acc = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS) { 0.02 }
			val fresh = BooleanArray(SeatedLyingDriftEstimator.NUM_IMUS) { true }
			val adjYaw = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
			val adjUpY = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS) { 1.0 }
			val curApplied = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
			val deltaApplied = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
			val onlineDelta = DoubleArray(7)

			fun setYaw(slot: Int, deg: Double) {
				val half = 0.5 * deg * DEG_TO_RAD
				rawQx[slot] = 0.0
				rawQy[slot] = sin(half)
				rawQz[slot] = 0.0
				rawQw[slot] = cos(half)
				adjYaw[slot] = IkMath.wrapDeg(deg)
				adjUpY[slot] = 1.0
			}
		}

		private fun step(
			est: SeatedLyingDriftEstimator,
			b: TickBuf,
			dt: Double,
			seated: Boolean = true,
			hasWaist: Boolean = true,
			hasArms: Boolean = true,
			opticalMask: Int = 0,
		) {
			est.stepTick(
				dtS = dt,
				seatedPosture = seated,
				hasWaist = hasWaist,
				hasLeftArm = hasArms,
				hasRightArm = hasArms,
				rawQx = b.rawQx,
				rawQy = b.rawQy,
				rawQz = b.rawQz,
				rawQw = b.rawQw,
				accNormMps2 = b.acc,
				freshMask = b.fresh,
				adjYawDeg = b.adjYaw,
				adjUpY = b.adjUpY,
				curAppliedYawDeg = b.curApplied,
				outDeltaAppliedDeg = b.deltaApplied,
				opticalSlotMask = opticalMask,
				outOnlineDeltaDeg7 = b.onlineDelta,
			)
		}
	}

	/** Scalar projection must commute with yaw, reflection, tracker relabeling and common motion. */
	@Test
	fun boundedProjectionUsesBothPeersOnOneShortArc() {
		for (k in 0..2) {
			for (sign in doubleArrayOf(-1.0, 1.0)) {
				for (origin in doubleArrayOf(-179.0, 179.0)) {
					fun checkProjection(angle: Double, peer: Double, delta: Double, a: Double, b: Double, expected: Double) {
						val yaw = DoubleArray(3) { origin }
						yaw[k] = IkMath.wrapDeg(origin + sign * angle)
						yaw[(k + 2) % 3] = IkMath.wrapDeg(origin + sign * peer)
						val proposed = DoubleArray(3)
						proposed[k] = delta * sign
						proposed[(k + 1) % 3] = a * sign
						proposed[(k + 2) % 3] = b * sign
						val result = SeatedLyingDriftEstimator.boundedTorsoDelta(k, yaw, proposed)
						if (delta == 0.0) assertEquals(0.0, result, 0.0) else assertTrue(result / proposed[k] in 0.0..1.0)
						assertEquals(sign * expected, result, 1e-12)
					}
					checkProjection(42.0, 10.0, 0.0, 0.01, 0.02, 0.0)
					checkProjection(42.0, 10.0, 0.02, 0.0, 0.0, 0.0)
					checkProjection(42.0, 10.0, -0.02, 0.0, 0.0, -0.02)
					checkProjection(42.0, 10.0, 0.02, 0.02, 0.02, 0.02)
					checkProjection(42.0, 10.0, 0.02, 0.0, 0.01, 0.01)
					checkProjection(24.99, -10.0, 0.02, 0.0, 0.0, 0.01)
					checkProjection(70.0, 35.0, 0.02, 0.0, 0.0, 0.02)
					checkProjection(179.99, 2.0, 0.02, 0.0, 0.0, 0.02)
					checkProjection(179.0, -2.0, 0.02, 0.0, 0.0, 0.02)
				}
			}
		}
	}

	/** A missing peer releases a real outward prediction. Return never pays back suppressed increments, and online[] stays 0. */
	@Test
	fun test6_OnlyEligiblePeersCanLimitOutwardPrediction() {
		val est = SeatedLyingDriftEstimator()
		val control = SeatedLyingDriftEstimator().also { it.torsoSafetyFenceEnabled = false }
		val b = TickBuf()
		val c = TickBuf()
		val chest = IkDefaults.IMU_CHEST
		// A hypothetical historical display offset places this sensor outside the band.
		b.curApplied[chest] = 45.0
		c.curApplied[chest] = 45.0
		val bDelivered = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
		val cDelivered = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
		val bRate = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
		val cRate = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
		val torsoY = DoubleArray(3)
		val torsoProp = DoubleArray(3)
		var passed = 0.0
		var blocked = 0.0
		for (i in 0..(120 * 25)) {
			val t = i / 25.0
			val mode = i / 250
			val hasWaist = mode != 8
			val mask = if (mode == 7) 1 else 0
			b.setYaw(chest, -t * 5.0 / 60.0)
			b.setYaw(0, 0.0)
			b.fresh[0] = mode != 5
			if (mode == 4) b.rawQw[0] = 0.0
			if (mode == 6) b.adjUpY[0] = 0.2
			if (mode == 9) b.adjYaw[0] = Double.NaN
			c.setYaw(chest, -t * 5.0 / 60.0)
			step(est, b, 0.04, hasWaist = hasWaist, opticalMask = mask)
			c.rawQw[0] = b.rawQw[0]
			c.fresh[0] = b.fresh[0]
			c.adjUpY[0] = b.adjUpY[0]
			c.adjYaw[0] = b.adjYaw[0]
			step(control, c, 0.04, hasWaist = hasWaist, opticalMask = mask)

			// Stage 2 stepTick never leaks HOLD steps into outOnlineDeltaDeg7.
			assertEquals(0.0, b.onlineDelta[chest], 0.0)

			// Mirror HeadingActuator.stepStage2HoldDrift: evaluate HOLD steps, then apply boundedTorsoDelta before commit.
			val holdMask = ((1 shl SeatedLyingDriftEstimator.NUM_IMUS) - 1) and mask.inv() and (if (hasWaist) -1 else (1 shl 1).inv())
			val bFreshEff = BooleanArray(SeatedLyingDriftEstimator.NUM_IMUS) { k ->
				b.fresh[k] && (b.rawQx[k] * b.rawQx[k] + b.rawQy[k] * b.rawQy[k] + b.rawQz[k] * b.rawQz[k] + b.rawQw[k] * b.rawQw[k] > 1e-12)
			}
			est.evaluateStage2HoldSteps(0.04, holdMask, bFreshEff, bDelivered, b.deltaApplied, bRate)
			control.evaluateStage2HoldSteps(0.04, holdMask, bFreshEff, cDelivered, c.deltaApplied, cRate)
			if (est.torsoSafetyFenceEnabled && hasWaist && (mask and 7) == 0 && bFreshEff[0] && bFreshEff[1] && bFreshEff[2]) {
				var fenceOk = true
				for (k in 0..2) {
					val minUp = if (k == IkDefaults.IMU_CHEST) SeatedLyingDriftEstimator.FENCE_R_CHEST_Y_MIN else SeatedLyingDriftEstimator.FENCE_R_HIP_Y_MIN
					val yEff = b.adjYaw[k] + b.curApplied[k]
					if (!b.adjUpY[k].isFinite() || b.adjUpY[k] <= minUp || !yEff.isFinite()) {
						fenceOk = false
						break
					}
					torsoY[k] = IkMath.wrapDeg(yEff)
					torsoProp[k] = b.deltaApplied[k]
				}
				if (fenceOk) {
					for (k in 0..2) b.deltaApplied[k] = SeatedLyingDriftEstimator.boundedTorsoDelta(k, torsoY, torsoProp)
				}
			}
			est.recordStage2CommittedSteps(hasWaist, b.deltaApplied, bRate)
			control.recordStage2CommittedSteps(hasWaist, c.deltaApplied, cRate)

			val proposal = c.deltaApplied[chest]
			if (mode in 4..9) {
				assertTrue(b.deltaApplied[chest] >= 0.0)
				if (proposal > 0.0) assertTrue(b.deltaApplied[chest] > 0.0)
				passed += b.deltaApplied[chest]
			} else {
				assertEquals(0.0, b.deltaApplied[chest], 1e-12, "Unexpected correction at $t")
				blocked += proposal
			}
			if (t >= 45.0) assertTrue(proposal > 0.0, "Expected positive Stage 2 proposal at $t s, got $proposal")
			b.curApplied[chest] += b.deltaApplied[chest]
			bDelivered[chest] += b.deltaApplied[chest]
			c.curApplied[chest] += proposal
			cDelivered[chest] += proposal
		}
		assertTrue(passed > 3.0 && blocked > 2.0, "Expected passed > 3 and blocked > 2, got passed=$passed blocked=$blocked")
		assertEquals(passed, est.getTelemetry().appliedSeatedDeg[chest], 1e-9)
		assertEquals(-passed, est.getThetaPredDeg(chest), 1e-9)
		est.onRecenterShift()
		bDelivered.fill(0.0)
		assertEquals(passed, est.getTelemetry().appliedSeatedDeg[chest], 1e-9)
		step(est, b, 0.04)
		est.evaluateStage2HoldSteps(0.04, (1 shl SeatedLyingDriftEstimator.NUM_IMUS) - 1, b.fresh, bDelivered, b.deltaApplied, bRate)
		assertEquals(0.0, b.deltaApplied[chest], 0.0)
	}
}

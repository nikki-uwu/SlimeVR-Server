package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.Companion.OBS_BRIDGED
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.Companion.OBS_OBSERVED
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.Companion.OBS_UNOBSERVABLE
import dev.slimevr.tracking.processor.ik.HeadingActuatorTest.ActuatorRig
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

/** Tier 1. Independent rigs, one core, <128 MB heap, no GPU. */
class HeadingEvidenceTest {
	@Test
	fun largeMeasuredReversalAcquiresInEitherDirectionAndStopsOnAGlance() {
		val rig = ActuatorRig(attachBg = true)
		try {
			rig.seedConvergedStraps()
			rig.ampScale = 0.10
			rig.actuator.seedRefEqualizeState(doubleArrayOf(0.0, 0.0, 0.0, 0.0, 0.0, -2.0, 2.0, 0.0, 0.0), true)
			rig.yawDriftDeg[5] = 25.0
			rig.yawDriftDeg[6] = -25.0
			rig.stepTicks(2100, runObserverEvery = 700)
			rig.publishSyntheticBg(rig.yawDriftDeg, sigmaBodyDeg = 3.0)
			val before = rig.actuator.getAppliedYawDeg(5)
			rig.stepTicks(200)
			assertEquals(25.0, rig.actuator.getSvfObsDeg(5), 1.0)
			assertEquals(-25.0, rig.actuator.getSvfObsDeg(6), 1.0)
			val reached = rig.actuator.getAppliedYawDeg(5)
			assertTrue(reached - before in 2.0..3.51)
			assertTrue(rig.actuator.getAppliedYawDeg(6) < 0.0)
			rig.hmdYawDeg = 35.0
			rig.stepTicks(200)
			assertEquals(reached, rig.actuator.getAppliedYawDeg(5))
		} finally {
			rig.shutdown()
		}
	}

	@Test
	fun neckTranslationSeparatesLargeChestDriftFromARealGlance() {
		val rig = ActuatorRig(attachBg = true)
		try {
			rig.seedConvergedStraps()
			rig.ampScale = 0.08
			rig.yawDriftDeg.fill(40.0)
			rig.actuator.onFullReset(headingAligned = false)
			rig.stepTicks(2800, runObserverEvery = 700)
			rig.publishSyntheticBg(DoubleArray(7) { 40.0 })
			rig.stepTicks(400)
			val reached = rig.actuator.getAppliedYawDeg(2)
			assertTrue(reached > 2.0)
			// A real sideways look cancels the raw drift numerically.
			rig.hmdYawDeg = -40.0
			rig.stepTicks(100)
			assertEquals(reached, rig.actuator.getAppliedYawDeg(2))
		} finally {
			rig.shutdown()
		}
	}

	@Test
	fun measuredZeroAndLostEvidenceAreDifferent() {
		val rig = ActuatorRig(attachBg = true)
		try {
			rig.seedConvergedStraps()
			rig.ampScale = 0.08
			rig.actuator.seedRefEqualizeState(DoubleArray(9) { if (it == 5) 9.0 else 0.0 }, true)
			rig.stepTicks(500)
			fun publish(state: Int, sigma: Double) {
				rig.publishSyntheticBg(
					DoubleArray(7),
					IntArray(7) { if (it == 5) state else OBS_OBSERVED },
					sigma,
					1.0 / (sigma * sigma * IkDefaults.DEG_TO_RAD * IkDefaults.DEG_TO_RAD),
				)
				rig.stepTicks(100)
			}
			publish(OBS_UNOBSERVABLE, 3.0)
			publish(OBS_BRIDGED, 3.0)
			publish(OBS_OBSERVED, 14.0)
			assertEquals(9.0, rig.actuator.getAppliedYawDeg(5), 1e-10)
			publish(OBS_OBSERVED, 6.0)
			val progress = rig.actuator.getAppliedYawDeg(5)
			assertTrue(progress < 9.0 && progress > 8.0)
			rig.hmdYawDeg = 45.0
			publish(OBS_OBSERVED, 2.0)
			assertEquals(progress, rig.actuator.getAppliedYawDeg(5))
		} finally {
			rig.shutdown()
		}
	}

	@Test
	fun freshFastObservationCanReplaceLostBackgroundHeading() {
		val rig = ActuatorRig(attachBg = true)
		try {
			rig.seedConvergedStraps()
			rig.ampScale = 0.08
			rig.yawDriftDeg.fill(12.0)
			rig.actuator.onFullReset(headingAligned = false)
			rig.stepTicks(500)
			rig.publishSyntheticBg(DoubleArray(7) { 12.0 })
			rig.stepTicks(200)
			val reached = rig.actuator.getAppliedYawDeg(3)
			assertTrue(reached > 0.0)
			rig.publication = null
			rig.publishSyntheticBg(DoubleArray(7), IntArray(7) { OBS_UNOBSERVABLE })
			rig.stepTicks(200)
			assertEquals(reached, rig.actuator.getAppliedYawDeg(3))
			rig.stepTicks(2800, runObserverEvery = 700)
			assertTrue(rig.actuator.getAppliedYawDeg(3) > reached + 0.5)
		} finally {
			rig.shutdown()
		}
	}
}

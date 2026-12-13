package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.Companion.OBS_BRIDGED
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.Companion.OBS_UNOBSERVABLE
import dev.slimevr.tracking.processor.ik.HeadingActuatorTest.ActuatorRig
import dev.slimevr.tracking.trackers.TrackerStatus
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

/**
 * Tier 1. Independent rigs, one core, <128 MB heap, no GPU.
 * A hold preserves both the reached angle and the displayed target.
 */
class ArmHeadingHoldTest {
	private fun ActuatorRig.start(scale: Double = 0.08) {
		seedConvergedStraps()
		ampScale = scale
		stepTicks(500)
		publishSyntheticBg(DoubleArray(7), armMask = 3, psiArmL = 18.0, psiArmR = -18.0)
		stepTicks(100)
	}

	private fun ActuatorRig.assertHeld(slot: Int, angle: Double) {
		val state = actuator.refreshSnapshot()
		assertEquals(angle, state.appliedYawDeg[slot])
		assertEquals(angle, state.targetSafeDeg[slot])
	}

	@Test
	fun withdrawalDuringAGlanceRetiresOnlyThatSideUntilNewEvidence() {
		val rig = ActuatorRig(attachBg = true)
		try {
			rig.start()
			val left = rig.actuator.getAppliedYawDeg(7)
			val right = rig.actuator.getAppliedYawDeg(8)
			assertTrue(left > 0.0 && right < 0.0)
			val observed = rig.publication!!.armEvidenceSec[0]
			rig.hmdYawDeg = 45.0
			rig.stepTicks(100)
			rig.assertHeld(7, left)
			rig.publishSyntheticBg(DoubleArray(7), armMask = 2, psiArmR = -18.0)
			rig.stepTicks(100)
			rig.assertHeld(8, right)
			rig.hmdYawDeg = 0.0
			rig.stepTicks(40)
			rig.assertHeld(8, right)
			rig.stepTicks(160)
			rig.assertHeld(7, left)
			assertTrue(rig.actuator.getAppliedYawDeg(8) < right)

			// A later solve of the same hand samples cannot renew a command.
			rig.publishSyntheticBg(DoubleArray(7), armMask = 1, psiArmL = -18.0)
			rig.publication!!.armEvidenceSec[0] = observed
			rig.stepTicks(100)
			rig.assertHeld(7, left)
			rig.publishSyntheticBg(DoubleArray(7), armMask = 1, psiArmL = 0.0)
			rig.stepTicks(100)
			val reduced = rig.actuator.getAppliedYawDeg(7)
			assertTrue(reduced > 0.0 && reduced < left)
		} finally {
			rig.shutdown()
		}
	}

	@Test
	fun movingOneArmCanUseItsOwnAnchorWhileTheRestOfTheBodyIsQuiet() {
		val rig = ActuatorRig(attachBg = true)
		try {
			rig.start(scale = 0.0)
			rig.assertHeld(7, 0.0)
			rig.assertHeld(8, 0.0)
			assertFalse(rig.lastUsed)
			assertEquals(0L, rig.actuator.getBgSolvesApplied())
			rig.leftArmSwing = 0.25
			var peak = 0.0
			repeat(300) {
				val before = rig.actuator.getAppliedYawDeg(7)
				rig.stepTicks(1)
				val step = rig.actuator.getAppliedYawDeg(7) - before
				assertTrue(step >= 0.0 && step <= 3.5 * 0.005 + 1e-10)
				peak = maxOf(peak, step)
			}
			assertTrue(peak > 1.75 * 0.005)
			val left = rig.actuator.getAppliedYawDeg(7)
			assertTrue(left > 0.0)
			rig.assertHeld(8, 0.0)
			assertEquals(1L, rig.actuator.getBgSolvesApplied())
			rig.hmdYawDeg = 45.0
			rig.stepTicks(100)
			rig.assertHeld(7, left)
			rig.leftArmSwing = 0.0
			rig.stepTicks(200) // Drain the causal 3 Hz response before looking forward.
			rig.hmdYawDeg = 0.0
			rig.stepTicks(300)
			rig.assertHeld(7, left)
			assertFalse(rig.lastUsed)
		} finally {
			rig.shutdown()
		}
	}

	@Test
	fun unavailableTrackerOrRejectedObservationCannotSpendAnEarlierTurn() {
		val rig = ActuatorRig(attachBg = true)
		try {
			rig.start()
			val left = rig.actuator.getAppliedYawDeg(7)
			assertTrue(left > 0.0)
			rig.bodyTrackers[7]!!.status = TrackerStatus.TIMED_OUT
			rig.stepTicks(80)
			rig.assertHeld(7, left)
			rig.publishSyntheticBg(DoubleArray(7), armMask = 3, psiArmL = 18.0, psiArmR = -18.0)
			rig.publication!!.armGuardHeldMask = 1
			rig.publication!!.obsState[8] = OBS_UNOBSERVABLE
			val right = rig.actuator.getAppliedYawDeg(8)
			rig.bodyTrackers[7]!!.status = TrackerStatus.OK
			rig.stepTicks(120)
			rig.assertHeld(7, left)
			rig.assertHeld(8, right)
			rig.publishSyntheticBg(DoubleArray(7), armMask = 3, psiArmL = 18.0, psiArmR = -18.0)
			rig.publication!!.apply {
				armEvidenceSec[0] = tPubSec + 0.05
				armDiagPrec[1] = Double.NaN
			}
			rig.stepTicks(100)
			rig.assertHeld(7, left)
			rig.assertHeld(8, right)
		} finally {
			rig.shutdown()
		}
	}

	@Test
	fun aRecentSolveDoesNotRefreshAnOldHandOrFreezeUncertainty() {
		val rig = ActuatorRig(attachBg = true)
		try {
			rig.sessionStartS = 290.0
			rig.seedConvergedStraps()
			rig.ampScale = 0.08
			rig.stepTicks(500)
			rig.publishSyntheticBg(DoubleArray(7), armMask = 3, psiArmL = 18.0, psiArmR = -18.0)
			rig.publication!!.apply {
				windowDurSec = 290.0
				obsState[7] = OBS_BRIDGED
				obsState[8] = OBS_BRIDGED
				armEvidenceSec[0] = 100.0
				armEvidenceSec[1] = 153.0
				sigmaBgDeg[7] = 12.5
				sigmaBgDeg[8] = 12.5
			}
			rig.stepTicks(100)
			rig.assertHeld(7, 0.0)
			assertTrue(rig.actuator.getAppliedYawDeg(8) < 0.0)
			// The right observation reaches 15 deg uncertainty after
			// (15^2 - 12.5^2) / 0.70^2 = 140.31 s of unsupported time.
			rig.stepTicks(200)
			val right = rig.actuator.getAppliedYawDeg(8)
			rig.stepTicks(100)
			rig.assertHeld(8, right)
		} finally {
			rig.shutdown()
		}
	}
}

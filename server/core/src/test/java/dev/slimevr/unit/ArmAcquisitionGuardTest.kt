package dev.slimevr.unit

import dev.slimevr.tracking.processor.ik.IkMath
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.abs

/** Tier 1, one independent window and no live worker. */
class ArmAcquisitionGuardTest {
	@Test
	fun armAccelerationQuarantinePreservesTheOpticalObservation() {
		BackgroundSequence().use { run ->
			run.rig.psiDriftDeg[7] = -24.0
			run.rig.psiDriftDeg[8] = 25.0
			run.input.imu[7]!!.accelPolarityTrusted = false
			run.feed(2800, 3)
			assertFalse(run.input.bus.slotFresh[7])
			assertTrue(run.input.bus.orientationFreshMask and 128 != 0)
			val r = run.solve()
			assertEquals(3, r.armCtrlActiveMask)
			assertEquals(0, r.armGuardHeldMask)
			for (side in 0..1) {
				assertTrue(r.armDiagPrec[side] > 0.0)
				assertTrue(r.armEvidenceSec[side] in 0.0..r.tSolveSec)
				assertTrue(abs(IkMath.wrapDeg(r.psiBgDeg[7 + side] - run.rig.psiDriftDeg[7 + side])) < 3.0)
			}
		}
	}

	@Test
	fun losingOneHandCannotRenewItsTimestampOrStarveTheOtherArm() {
		BackgroundSequence().use { run ->
			run.rig.psiDriftDeg[7] = -24.0
			run.rig.psiDriftDeg[8] = 25.0
			run.feed(2800, 3)
			val previous = run.solve()
			assertEquals(3, previous.armCtrlActiveMask)
			val lastLeft = previous.armEvidenceSec[0]
			run.feed(1000, 2)
			val now = run.solve()
			assertTrue(now.armEvidenceSec[0] <= lastLeft)
			assertTrue(now.armEvidenceSec[1] > previous.armEvidenceSec[1])
			assertEquals(2, now.armCtrlActiveMask and 2)
		}
	}

	@Test
	fun aPendingArmPublicationCannotBridgeAChangedMountOrRestart() {
		BackgroundSequence().use { run ->
			run.rig.psiDriftDeg[7] = -24.0
			run.feed(2800, 1)
			assertTrue(run.bg.solveWindowSyncForReplay(run.ns, 0.5))
			run.bg.setPausedForCalibrationState(true)
			run.bg.onMountingReset(false)
			run.bg.setPausedForCalibrationState(false)
			run.feed(900)
			assertFalse(run.bg.advanceReplayPublish(run.ns))
			val r = run.solve()
			assertEquals(0, r.armCtrlActiveMask)
			assertEquals(0.0, r.armDiagPrec[0])
			assertFalse(r.armEvidenceSec[0].isFinite())
		}
	}
}

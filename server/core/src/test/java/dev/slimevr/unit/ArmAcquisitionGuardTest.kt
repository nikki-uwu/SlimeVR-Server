package dev.slimevr.unit

import dev.slimevr.tracking.processor.ik.ArmAcquisitionGuard
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.BackgroundReferenceResult
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.sin

class ArmAcquisitionGuardTest {
	/** Choose packed sphere coefficients so a coherent set of bins fits the controller prior at a known angle. */
	private fun holds(ideal: Double, count: Int): Boolean {
		val guard = ArmAcquisitionGuard(DoubleArray(ArmAcquisitionGuard.SCRATCH_DOUBLES))
		val packed = FloatArray(5 * 12)
		val basis = FloatArray(6)
		val neck = FloatArray(3)
		basis[0] = 1f
		basis[4] = 1f
		val length = 0.30
		val forearm = 0.27
		val radius = forearm + 0.095
		val b = -0.18
		val c = radius * radius + 2 * length * b * sin(Math.toRadians(ideal))
		for (i in 0 until 5) {
			packed[12 * i + 2] = b.toFloat()
			packed[12 * i + 3] = c.toFloat()
		}
		val indices = IntArray(5) { it }
		guard.begin()
		repeat(count) {
			guard.addBin(packed, basis, neck, 3, 12, indices, 5, 1.0, 0.15, 0.05, length, 0.0)
		}
		return guard.prefersHolding(packed, length, forearm, 0.0, 11.0, 0.055, 0.04) { false }
	}

	@Test
	fun requiresRepeatedEvidenceFavoringTheHeldHeading() {
		assertFalse(holds(0.0, 1))
		assertTrue(holds(0.0, 5))
		assertFalse(holds(11.0, 5))
	}

	@Test
	fun testsTheCircularDisplacementAgainstTheNativeWidth() {
		assertTrue(ArmAcquisitionGuard.isUnresolved(179.0, -170.0, 9.4))
		assertFalse(ArmAcquisitionGuard.isUnresolved(0.0, 20.05, 9.78))
	}

	@Test
	fun delayedPublicationCarriesTheDecisionWithoutReplacingTheRawHeading() {
		val pending = BackgroundReferenceResult()
		pending.armCtrlActiveMask = 2
		pending.psiBgDeg[8] = 11.11
		pending.armGuardHeldMask = 2
		pending.armGuardHeldYawDeg = 0.25
		pending.armSolveEpoch = 5
		val live = BackgroundReferenceResult()
		live.copyFrom(pending)
		assertEquals(11.11, live.psiBgDeg[8])
		assertEquals(2, live.armGuardHeldMask)
		assertEquals(0.25, live.armGuardHeldYawDeg)
		assertEquals(5L, live.armSolveEpoch)
		live.clear()
		assertEquals(0, live.armGuardHeldMask)
		assertEquals(-1L, live.armSolveEpoch)
	}
}

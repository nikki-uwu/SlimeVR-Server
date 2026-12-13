package dev.slimevr.tracking.processor.ik

import dev.slimevr.unit.armSweep
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.abs

/** Tier 1, independent 50 Hz controls, one background arena at a time. */
class ArmBlockSchurAndG8NcTest {
	@Test
	fun oppositeSlopesBetweenBinsCannotStandInForDiversityWithinABin() {
		val cold = armSweep(-18.0, 0.15, 0.005, reverse = true)
		assertEquals(0, cold.armCtrlActiveMask)
		assertEquals(0.0, cold.armDiagPrec[1])
		val warm = armSweep(-18.0, 0.15, 0.005, reverse = true, anchored = true)
		assertEquals(2, warm.armCtrlActiveMask, "Identical motion with a previous anchor must survive")
		assertTrue(warm.armDiagPrec[1] > 0.0)
	}

	@Test
	fun diverseBentElbowMotionPermitsAnUnambiguousTurn() {
		val result = armSweep(14.0, 0.0, 0.105, bins = 6)
		assertEquals(2, result.armCtrlActiveMask)
		assertTrue(result.armCtrlSigmaDeg[1] in 0f..13f)
		assertTrue(abs(IkMath.wrapDeg(result.psiBgDeg[8] - 14.0)) < 3.0)
	}
}

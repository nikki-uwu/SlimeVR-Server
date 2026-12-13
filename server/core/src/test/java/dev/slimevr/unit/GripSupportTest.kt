package dev.slimevr.unit

import dev.slimevr.tracking.processor.ik.BgWindow
import dev.slimevr.tracking.processor.ik.gripBinCoverage
import dev.slimevr.tracking.processor.ik.gripBinSupport
import dev.slimevr.tracking.processor.ik.gripConfidence
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test
import java.util.concurrent.atomic.AtomicLong

/** Tier 1. One caller, one independent 6.5 MiB window at a time, no GPU. */
class GripSupportTest {
	@Test
	fun oneGestureSplitBetweenBinsKeepsItsPartialSupport() {
		assertEquals(0.0, gripBinSupport(0))
		assertEquals(0.9, gripBinSupport(9), 1e-12)
		assertEquals(gripBinSupport(10), gripBinSupport(4) + gripBinSupport(6), 1e-12)
		assertEquals(gripBinSupport(10), gripBinSupport(150))
	}

	@Test
	fun onlyMeasuredCoverageStrengthensTheProfile() {
		fun weight(vararg rows: Int) = gripConfidence(rows.sumOf { gripBinCoverage(it) }, exit = false)
		assertEquals(0.0, weight(0, 0))
		assertEquals(weight(70, 27), weight(70, 0, 0, 0, 27), 1e-12)
		assertEquals(3.0 * 97 / 70, weight(35, 0, 35, 27), 1e-12)
		assertEquals(3.0, weight(150))
		assertEquals(9.0, weight(70, 70, 70))
		assertEquals(12.0, weight(70, 70, 70, 70))
		assertEquals(12.0, weight(70, 70, 70, 70, 70))
		assertEquals(3.0, gripConfidence(2.0, exit = true))
	}

	@Test
	fun missingHandAgesOnlyTheExitingGripPrior() {
		val w = BgWindow(AtomicLong())
		val prior = w.next.arms[0]
		prior.weight = 2.0
		prior.gripLoss[1] = 0.125
		prior.lastEvidence = 12.0
		w.exit = 15.0
		w.arms.estimate()
		w.next.until = w.exit
		w.exit = 30.0
		w.arms.estimate()
		w.next.until = w.exit
		w.arms.estimate() // No additional history has left the window.
		assertEquals(2.0 * 0.98, prior.weight, 1e-12)
		assertEquals(0.125 * 0.98, prior.gripLoss[1], 1e-12)
		assertEquals(12.0, prior.lastEvidence)
		assertEquals(0.0, w.next.arms[1].weight)
		assertEquals(0, w.result.armCtrlActiveMask)
	}

	// Three 15 s visits with two gaps. Only the hand disappears between visits.
	// Keep body and arm motion running at 50 Hz throughout the missing intervals.
	private fun measure(gap: Int, first: Double, second: Double, frames: Int): Float {
		BackgroundSequence().use { run ->
			run.rig.psiDriftDeg[7] = -22.0
			run.rig.armDeffM[0] = first
			repeat(3) { visit ->
				if (visit > 0) run.feed(gap)
				run.feed(750, 1)
			}
			val initial = run.solve()
			assertEquals(1, initial.armCtrlActiveMask)
			val radius = initial.armCtrlDeffM[0]
			assertEquals(first.toFloat(), radius, 0.025f)
			run.rig.armDeffM[0] = second
			run.feed(frames, 1)
			val changed = run.solve()
			assertEquals(1, changed.armCtrlActiveMask)
			assertEquals(second.toFloat(), changed.armCtrlDeffM[0], 0.025f)
			assertEquals(-22.0, changed.psiBgDeg[7], 3.0)
			return radius
		}
	}

	@Test
	fun longerHandOutagesDoNotStrengthenTheMeasuredGrip() {
		// 7.5 vs 30 s gaps with the same six groups of controller motion.
		// Different motion phases allow sub-millimetre variation in the fit.
		val short = measure(375, 0.38, 0.27, 1500)
		val long = measure(1500, 0.38, 0.27, 1500)
		assertEquals(short, long, 0.001f)
	}

	@Test
	fun aLongerControllerGripCanReplaceTheOpticalHandAfterGaps() {
		measure(1500, 0.27, 0.36, 4500)
	}
}

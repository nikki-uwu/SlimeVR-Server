package dev.slimevr.unit

import dev.slimevr.tracking.processor.ik.BgSamples
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

/** Tier 1. One caller and at most two background rings, less than 16 MiB per test. */
class BackgroundSupportTest {
	@Test
	fun shortBurstsCannotImpersonateFilteredAccelerations() {
		BackgroundSequence().use { run ->
			val valid = BooleanArray(9) { true }
			repeat(1900) { i ->
				// Six-packet bursts are too short to filter, even though most polls are valid.
				valid[5] = i % 7 != 6
				assertTrue(run.push(healthy = valid))
			}
			val result = run.solve()
			assertEquals(0, result.obsState[5])
			assertEquals(0.0, result.minEigBg[4])
			assertTrue(result.minEigBg[5] > 12.0)
		}
	}

	@Test
	fun repeatedReceiptCanDriveTheFilterButIsNotNewEvidence() {
		BackgroundInput().use { source ->
			val samples = BgSamples()
			val q = DoubleArray(36) { if (it % 4 == 3) 1.0 else 0.0 }
			val a = DoubleArray(27)
			val p = doubleArrayOf(0.0, 1.65, 0.0)
			val hand = doubleArrayOf(0.35, 1.2, -0.3)
			val start = 1_000_000_000L
			for (i in 0..3) {
				val ns = start + i * 20_000_000L
				p[0] = 0.001 * i
				source.packet(ns, q, a, p, q, right = hand)
				if (i < 3) {
					BackgroundInput.mark(source.imu[5]!!, start)
					BackgroundInput.mark(source.hands[1], start)
				}
				source.bus.updateFromSkeleton(source.skeleton, ns)
				samples.ingest(source.skeleton, source.bus, ns, i * 0.02, source.skeleton.ikHeadingManager.onlineMounting)
			}
			val repeated = (1 shl 5) or (1 shl 11)
			assertEquals(repeated, samples.flags[2] and repeated)
			assertEquals(0, samples.measured[2].toInt() and repeated)
			assertEquals(repeated, samples.measured[3].toInt() and repeated)
			assertTrue(samples.measured[2].toInt() and (1 shl 6) != 0)
		}
	}
}

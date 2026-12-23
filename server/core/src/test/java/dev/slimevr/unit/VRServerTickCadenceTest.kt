package dev.slimevr.unit

import dev.slimevr.VRServer
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class VRServerTickCadenceTest {

	@Test
	fun testRemainingTickSleepNs() {
		assertEquals(4_000_000L, VRServer.TICK_PERIOD_NS)

		// Under budget: positive remainder
		assertEquals(2_750_000L, VRServer.remainingTickSleepNs(1_000_000_000L, 1_001_250_000L))
		assertTrue(VRServer.remainingTickSleepNs(10_000_000L, 10_000_000L) == 4_000_000L)

		// Exact budget: zero remainder
		assertEquals(0L, VRServer.remainingTickSleepNs(1_000_000_000L, 1_004_000_000L))

		// Overrun: negative remainder (caller skips sleep)
		assertEquals(-1_500_000L, VRServer.remainingTickSleepNs(1_000_000_000L, 1_005_500_000L))
		assertTrue(VRServer.remainingTickSleepNs(1_000_000_000L, 1_020_000_000L) < 0L)
	}
}

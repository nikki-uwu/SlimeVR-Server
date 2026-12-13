package dev.slimevr.unit

import dev.slimevr.tracking.processor.ik.BgGeometry
import dev.slimevr.tracking.processor.ik.BgReset
import dev.slimevr.tracking.processor.ik.BgWindow
import dev.slimevr.tracking.processor.ik.ShoulderMount
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.util.concurrent.atomic.AtomicLong

/** Tier 1. One private background window, one caller, under 8 MiB. */
class ShoulderMountHistoryTest {
	@Test
	fun lostMotionIsNotAChangedAttachment() {
		val w = BgWindow(AtomicLong())
		val mount = ShoulderMount(w)
		w.prior.shoulderMount = 0.0
		w.ring.reset(BgReset.YAW, 1)
		w.snapshot(BgGeometry(), false, 15.0, false)
		w.chestMount = 0.08
		w.result.mountObserved = true
		assertEquals(0.0, mount.estimate())
		assertFalse(w.result.mountObserved)
		assertEquals(0, w.result.armCtrlActiveMask)

		w.next.chestShift(30.0)
		w.chestMount = Double.NaN
		assertTrue(mount.estimate().isNaN())
		w.next.shoulderMount = -0.07
		w.next.chestShift(30.0)
		w.next.retire(1 shl 7)
		assertEquals(-0.07, mount.estimate())
		w.next.retire(1 shl 2)
		assertTrue(mount.estimate().isNaN())

		w.next.shoulderMount = 0.09
		w.next.clear()
		assertTrue(mount.estimate().isNaN())
	}
}

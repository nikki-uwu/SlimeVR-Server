package dev.slimevr.tracking.trackers.hid

import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerStatus
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertNotEquals
import org.junit.jupiter.api.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Tier 1, one core, <1 MiB. A malformed Q15 packet cannot update any sensor or its receipt time. */
class HIDPacketValidityTest {
	@Test
	fun rejectWholePacketBeforePublishingDataOrWakingTracker() {
		val device = HIDDevice(1)
		val tracker = Tracker(device, 1, "imu", trackerPosition = null, hasRotation = true, hasAcceleration = true, isInternal = true)
		device.trackers[0] = tracker
		tracker.status = TrackerStatus.OK

		fun send(type: Int, vararg q: Int) {
			val packet = ByteBuffer.allocate(HIDCommon.PACKET_SIZE).order(ByteOrder.LITTLE_ENDIAN)
			packet.position(2)
			for (component in q) packet.putShort(component.toShort())
			packet.putShort(10, if (q.lastOrNull() == 32767) 64 else 128)
			HIDCommon.processPacket(packet.array(), 0, type, device, IntArray(4), IntArray(3), IntArray(3)) {}
		}

		send(1, 0, 0, 0, 32767)
		val rotation = tracker.getRawRotation()
		val accel = tracker.getRawAcceleration()
		val mag = tracker.getMagVector()
		val dataTime = tracker.lastDataTickNs
		val accelTime = tracker.lastAccelTickNs
		assertNotEquals(0L, dataTime)
		assertNotEquals(0L, accelTime)
		tracker.status = TrackerStatus.TIMED_OUT

		// Inverse axis conversion of the recorded 230708 arm and 064735 hip samples.
		send(1, -17356, -4754, 8245, 2287)
		send(1, 16332, -15061, -21978, 30445)
		send(4, -32768, -32768, -32768, -32768)
		send(4, 0, 0, 0, 0)
		assertEquals(TrackerStatus.TIMED_OUT, tracker.status)
		assertEquals(rotation, tracker.getRawRotation())
		assertEquals(accel, tracker.getRawAcceleration())
		assertEquals(mag, tracker.getMagVector())
		assertEquals(dataTime, tracker.lastDataTickNs)
		assertEquals(accelTime, tracker.lastAccelTickNs)

		// A valid half turn, including the negative Q15 endpoint, is not corruption.
		send(4, -32768, 0, 0, 0)
		assertEquals(TrackerStatus.OK, tracker.status)
		assertNotEquals(rotation, tracker.getRawRotation())
		assertNotEquals(mag, tracker.getMagVector())
		assertEquals(accelTime, tracker.lastAccelTickNs)

		// Types 2 and 7 carry a compressed exponential map instead of Q15.
		for (type in intArrayOf(2, 7)) {
			val before = tracker.lastAccelTickNs
			send(type)
			assertNotEquals(before, tracker.lastAccelTickNs)
		}
	}
}

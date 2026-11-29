package dev.slimevr.desktop

import dev.slimevr.desktop.platform.ProtobufBridge
import dev.slimevr.desktop.platform.ProtobufMessages
import dev.slimevr.tracking.processor.ik.HmdRecenterGuard
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerRole
import dev.slimevr.tracking.trackers.TrackerStatus
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class ProtobufBridgeVelocityTest {

	private class HarnessBridge(private val hmd: Tracker) : ProtobufBridge("test-vel-bridge") {
		init {
			val mapFld = ProtobufBridge::class.java.getDeclaredField("remoteTrackersByTrackerId").apply {
				isAccessible = true
			}

			@Suppress("UNCHECKED_CAST")
			val map = mapFld.get(this) as MutableMap<Int, Tracker>
			map[hmd.id] = hmd
		}

		fun feedPosition(msg: ProtobufMessages.Position) {
			positionReceived(msg)
		}

		override fun signalSend() = Unit
		override fun sendMessageReal(message: ProtobufMessages.ProtobufMessage?): Boolean = true
		override fun createNewTracker(trackerAdded: ProtobufMessages.TrackerAdded): Tracker = hmd
		override fun startBridge() = Unit
		override fun stopBridge() = Unit
		override fun isConnected(): Boolean = true
		override fun getShareSetting(role: TrackerRole): Boolean = false
		override fun changeShareSettings(role: TrackerRole?, share: Boolean) = Unit
		override fun updateShareSettingsAutomatically(): Boolean = false
		override fun getAutomaticSharedTrackers(): Boolean = false
		override fun setAutomaticSharedTrackers(value: Boolean) = Unit
		override fun getBridgeConfigKey(): String = "test_vel_bridge"
	}

	@Test
	fun testOmittedVelocityClearsStaleVelocityAndPreventsFalseHmdLost() {
		val hmd = Tracker(
			device = null,
			id = 7,
			name = "pb_hmd",
			displayName = "PB HMD",
			trackerPosition = TrackerPosition.HEAD,
			hasPosition = true,
			hasRotation = true,
			hasAcceleration = false,
			isComputed = true,
			allowReset = true,
			allowVelocity = true,
			isHmd = true,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
		}

		val bridge = HarnessBridge(hmd)
		// 1. Packet WITH velocity sets hasVelocity = true
		val withVel = ProtobufMessages.Position.newBuilder()
			.setTrackerId(7)
			.setX(0f)
			.setY(1.65f)
			.setZ(0f)
			.setQx(0f)
			.setQy(0f)
			.setQz(0f)
			.setQw(1f)
			.setVx(0.25f)
			.setVy(0.0f)
			.setVz(-0.10f)
			.build()
		bridge.feedPosition(withVel)
		assertTrue(hmd.hasVelocity, "Packet with vx/vy/vz must set hasVelocity=true")

		// 2. Subsequent packets WITHOUT vx/vy/vz must clear hasVelocity=false so HmdRecenterGuard never trips VEL_SILENCE_S!
		val guard = HmdRecenterGuard()
		var tNs = 1_000_000_000L
		for (i in 0 until 16) {
			val noVel = ProtobufMessages.Position.newBuilder()
				.setTrackerId(7)
				.setX(0.001f * i)
				.setY(1.65f)
				.setZ(0f)
				.setQx(0f)
				.setQy(0f)
				.setQz(0f)
				.setQw(1f)
				.build()
			bridge.feedPosition(noVel)
			assertFalse(hmd.hasVelocity, "Omitted velocity must clear stale velocity (hasVelocity=false)")
			val ev = guard.update(hmd, emptyList(), tNs)
			assertEquals(
				HmdRecenterGuard.Event.NONE,
				ev,
				"Bridge omitting velocity must never trigger false HMD_LOST after 0.10 s",
			)
			tNs += 10_000_000L
		}
		assertFalse(guard.isHmdLost)
	}
}

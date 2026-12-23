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
		var suppressPose: Boolean = false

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

		override fun shouldSuppressDriverPose(tracker: Tracker, positionMessage: ProtobufMessages.Position): Boolean = suppressPose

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

	@Test
	fun testRawOpticalVelocityStoredWithoutAllowVelocityAndSuppressionWorks() {
		val ctrl = Tracker(
			device = null,
			id = 9,
			name = "pb_ctrl",
			displayName = "PB Ctrl",
			trackerPosition = TrackerPosition.LEFT_HAND,
			hasPosition = true,
			hasRotation = true,
			hasAcceleration = false,
			isComputed = true,
			allowReset = true,
			allowVelocity = false,
			isHmd = false,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
		}
		val bridge = HarnessBridge(ctrl)
		val msg = ProtobufMessages.Position.newBuilder()
			.setTrackerId(9)
			.setX(1f)
			.setY(2f)
			.setZ(3f)
			.setQx(0f)
			.setQy(0f)
			.setQz(0f)
			.setQw(1f)
			.setVx(0.4f)
			.setVy(-0.2f)
			.setVz(0.8f)
			.build()
		bridge.feedPosition(msg)
		assertFalse(ctrl.hasVelocity)
		assertEquals(0.4f, ctrl.rawOptLinVelX, 1e-6f)
		assertEquals(-0.2f, ctrl.rawOptLinVelY, 1e-6f)
		assertEquals(0.8f, ctrl.rawOptLinVelZ, 1e-6f)

		// Suppressed pose must not overwrite position
		bridge.suppressPose = true
		val msg2 = msg.toBuilder().setX(99f).setVx(5f).build()
		bridge.feedPosition(msg2)
		assertEquals(1f, ctrl.position.x, 1e-6f)
		assertEquals(0.4f, ctrl.rawOptLinVelX, 1e-6f)

		// Unsuppressed packet without velocity clears rawOptLinVel
		bridge.suppressPose = false
		val noVel = ProtobufMessages.Position.newBuilder()
			.setTrackerId(9)
			.setX(2f)
			.setY(2f)
			.setZ(3f)
			.setQx(0f)
			.setQy(0f)
			.setQz(0f)
			.setQw(1f)
			.build()
		bridge.feedPosition(noVel)
		assertEquals(2f, ctrl.position.x, 1e-6f)
		assertEquals(0f, ctrl.rawOptLinVelX, 1e-6f)
		assertEquals(0f, ctrl.rawOptLinVelY, 1e-6f)
		assertEquals(0f, ctrl.rawOptLinVelZ, 1e-6f)

		// OpenVR -> driver fallback clears opticalOpenVrActive and zeroes stale rawOptAngVel
		ctrl.updateOpticalFromOpenVr(
			posX = 0.1f,
			posY = 1.2f,
			posZ = -0.3f,
			qx = 0f,
			qy = 0f,
			qz = 0f,
			qw = 1f,
			vx = 0.5f,
			vy = 0.1f,
			vz = -0.2f,
			wx = 1.5f,
			wy = -0.7f,
			wz = 0.3f,
			realUpdate = true,
			nowNs = 2_000_000_000L,
		)
		assertTrue(ctrl.opticalOpenVrActive)
		assertEquals(1.5f, ctrl.rawOptAngVelX, 1e-6f)
		bridge.feedPosition(msg)
		assertFalse(ctrl.opticalOpenVrActive)
		assertEquals(0f, ctrl.rawOptAngVelX, 1e-6f)
		assertEquals(0f, ctrl.rawOptAngVelY, 1e-6f)
		assertEquals(0f, ctrl.rawOptAngVelZ, 1e-6f)
		assertEquals(0.4f, ctrl.rawOptLinVelX, 1e-6f)
	}
}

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

		fun feedPositionAt(msg: ProtobufMessages.Position, arrivalNs: Long) {
			positionReceived(msg, arrivalNs)
		}

		fun enqueueMessage(msg: ProtobufMessages.ProtobufMessage) {
			messageReceived(msg)
		}

		fun simulateDisconnect() {
			disconnected()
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

	private fun makeTracker(id: Int = 12, allowVelocity: Boolean = false): Tracker = Tracker(
		device = null,
		id = id,
		name = "pb_custom_$id",
		displayName = "PB Custom $id",
		trackerPosition = TrackerPosition.LEFT_HAND,
		hasPosition = true,
		hasRotation = true,
		hasAcceleration = false,
		isComputed = true,
		allowReset = true,
		allowVelocity = allowVelocity,
		isHmd = false,
		trackRotDirection = false,
	).apply {
		status = TrackerStatus.OK
	}

	private fun buildFullPos(
		id: Int,
		px: Float,
		py: Float,
		pz: Float,
		vx: Float,
		vy: Float,
		vz: Float,
		wx: Float,
		wy: Float,
		wz: Float,
		qx: Float = 0f,
		qy: Float = 0f,
		qz: Float = 0f,
		qw: Float = 1f,
	): ProtobufMessages.Position = ProtobufMessages.Position.newBuilder()
		.setTrackerId(id)
		.setX(px)
		.setY(py)
		.setZ(pz)
		.setQx(qx)
		.setQy(qy)
		.setQz(qz)
		.setQw(qw)
		.setVx(vx)
		.setVy(vy)
		.setVz(vz)
		.setWx(wx)
		.setWy(wy)
		.setWz(wz)
		.build()

	@Test
	fun testCustomDriverStoresRawVelocitiesAndRealSnapshotWithoutAllowVelocity() {
		val tracker = makeTracker(id = 12, allowVelocity = false)
		val bridge = HarnessBridge(tracker)
		val msg = buildFullPos(
			id = 12,
			px = 0.25f,
			py = 1.15f,
			pz = -0.45f,
			vx = 0.3f,
			vy = -0.2f,
			vz = 0.7f,
			wx = 1.1f,
			wy = -0.5f,
			wz = 0.8f,
		)
		val tNs = 5_000_000_000L
		bridge.feedPositionAt(msg, tNs)

		assertTrue(tracker.opticalOpenVrActive)
		assertFalse(tracker.hasVelocity)
		assertEquals(0.3f, tracker.rawOptLinVelX, 1e-6f)
		assertEquals(-0.2f, tracker.rawOptLinVelY, 1e-6f)
		assertEquals(0.7f, tracker.rawOptLinVelZ, 1e-6f)
		assertEquals(1.1f, tracker.rawOptAngVelX, 1e-6f)
		assertEquals(-0.5f, tracker.rawOptAngVelY, 1e-6f)
		assertEquals(0.8f, tracker.rawOptAngVelZ, 1e-6f)
		assertEquals(tNs, tracker.lastOpticalRealTickNs)

		val pos = FloatArray(3)
		val rot = FloatArray(4)
		val vel = FloatArray(3)
		val ang = FloatArray(3)
		val snapNs = tracker.copyRealOpticalSnapshot(pos, rot, vel, ang)
		assertEquals(tNs, snapNs)
		assertEquals(0.25f, pos[0], 1e-6f)
		assertEquals(1.15f, pos[1], 1e-6f)
		assertEquals(-0.45f, pos[2], 1e-6f)
		assertEquals(0.3f, vel[0], 1e-6f)
		assertEquals(-0.2f, vel[1], 1e-6f)
		assertEquals(0.7f, vel[2], 1e-6f)
		assertEquals(1.1f, ang[0], 1e-6f)
		assertEquals(-0.5f, ang[1], 1e-6f)
		assertEquals(0.8f, ang[2], 1e-6f)
	}

	@Test
	fun testVelocityChangeDedupExactThreeBranchRule() {
		val tracker = makeTracker(id = 15, allowVelocity = true)
		val bridge = HarnessBridge(tracker)
		val pos = FloatArray(3)
		val rot = FloatArray(4)
		val vel = FloatArray(3)
		val ang = FloatArray(3)

		// 1. First sample always updates snapshot & tickNs
		val t1 = 1_000_000_000L
		bridge.feedPositionAt(buildFullPos(15, 0.1f, 1.0f, 0.0f, 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.2f), t1)
		assertEquals(t1, tracker.lastOpticalRealTickNs)
		assertEquals(0.1f, tracker.position.x, 1e-6f)

		// 2. Repeated identical non-zero 6-vel with new pos/rot updates live pose but skips snapshot
		val t2 = 1_005_000_000L
		bridge.feedPositionAt(
			buildFullPos(15, 0.9f, 1.5f, -0.3f, 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.2f, qx = 0f, qy = 0.70710677f, qz = 0f, qw = 0.70710677f),
			t2,
		)
		assertEquals(0.9f, tracker.position.x, 1e-6f)
		assertEquals(0.70710677f, tracker.getRotation().y, 1e-5f)
		assertEquals(t1, tracker.lastOpticalRealTickNs)
		assertEquals(t1, tracker.copyRealOpticalSnapshot(pos, rot, vel, ang))
		assertEquals(0.1f, pos[0], 1e-6f)

		// 3a. Changing single component (wz) updates snapshot & tickNs
		val t3 = 1_010_000_000L
		bridge.feedPositionAt(buildFullPos(15, 1.2f, 1.5f, -0.3f, 0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.21f), t3)
		assertEquals(t3, tracker.lastOpticalRealTickNs)
		assertEquals(t3, tracker.copyRealOpticalSnapshot(pos, rot, vel, ang))
		assertEquals(1.2f, pos[0], 1e-6f)
		assertEquals(0.21f, ang[2], 1e-6f)

		// 3b. Changing single component (vx) updates snapshot & tickNs
		val t4 = 1_015_000_000L
		bridge.feedPositionAt(buildFullPos(15, 1.4f, 1.5f, -0.3f, 0.51f, 0.0f, 0.0f, 0.0f, 0.0f, 0.21f), t4)
		assertEquals(t4, tracker.lastOpticalRealTickNs)
		assertEquals(t4, tracker.copyRealOpticalSnapshot(pos, rot, vel, ang))
		assertEquals(1.4f, pos[0], 1e-6f)
		assertEquals(0.51f, vel[0], 1e-6f)

		// 4. All-6-zero (including -0.0f) always updates snapshot & tickNs even back-to-back
		val t5 = 1_020_000_000L
		bridge.feedPositionAt(buildFullPos(15, 2.0f, 1.0f, 0.0f, 0f, 0f, 0f, 0f, 0f, 0f), t5)
		assertEquals(t5, tracker.lastOpticalRealTickNs)
		val t6 = 1_025_000_000L
		bridge.feedPositionAt(buildFullPos(15, 2.1f, 1.0f, 0.0f, -0.0f, 0f, -0.0f, 0f, -0.0f, 0f), t6)
		assertEquals(t6, tracker.lastOpticalRealTickNs)
		assertEquals(t6, tracker.copyRealOpticalSnapshot(pos, rot, vel, ang))
		assertEquals(2.1f, pos[0], 1e-6f)
	}

	@Test
	fun testPipeArrivalTimestampStampedInMessageReceivedBeforeDataRead() {
		val tracker = makeTracker(id = 17, allowVelocity = false)
		val bridge = HarnessBridge(tracker)
		val msg = ProtobufMessages.ProtobufMessage.newBuilder()
			.setPosition(buildFullPos(17, 0.1f, 1.2f, -0.2f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f))
			.build()

		val beforeEnqueueNs = System.nanoTime()
		bridge.enqueueMessage(msg)
		val afterEnqueueNs = System.nanoTime()

		Thread.sleep(15L)

		val beforeReadNs = System.nanoTime()
		bridge.dataRead()

		val stampedNs = tracker.lastOpticalRealTickNs
		assertTrue(stampedNs >= beforeEnqueueNs, "Timestamp must not precede messageReceived")
		assertTrue(stampedNs <= afterEnqueueNs, "Timestamp must be captured during messageReceived")
		assertTrue(stampedNs < beforeReadNs, "Timestamp must precede dataRead() after 15 ms delay")
	}

	@Test
	fun testStockDriverFallbackClearsActiveAndResetsDedup() {
		val tracker = makeTracker(id = 21, allowVelocity = true)
		val bridge = HarnessBridge(tracker)
		val t1 = 2_000_000_000L
		val customMsg = buildFullPos(21, 0.3f, 1.1f, 0.2f, 0.4f, 0.1f, -0.2f, 1.0f, -0.5f, 0.25f)
		bridge.feedPositionAt(customMsg, t1)
		assertTrue(tracker.opticalOpenVrActive)
		assertEquals(1.0f, tracker.rawOptAngVelX, 1e-6f)
		assertEquals(t1, tracker.lastOpticalRealTickNs)

		// Stock driver packet omits wx/wy/wz
		val stockMsg = ProtobufMessages.Position.newBuilder()
			.setTrackerId(21)
			.setX(0.35f)
			.setY(1.1f)
			.setZ(0.2f)
			.setQx(0f)
			.setQy(0f)
			.setQz(0f)
			.setQw(1f)
			.setVx(0.4f)
			.setVy(0.1f)
			.setVz(-0.2f)
			.build()
		bridge.feedPositionAt(stockMsg, 2_010_000_000L)
		assertFalse(tracker.opticalOpenVrActive)
		assertEquals(0f, tracker.rawOptAngVelX, 1e-6f)
		assertEquals(0f, tracker.rawOptAngVelY, 1e-6f)
		assertEquals(0f, tracker.rawOptAngVelZ, 1e-6f)
		assertEquals(0.4f, tracker.rawOptLinVelX, 1e-6f)

		// Reconnecting custom driver with identical non-zero 6-vel must count as a real update
		val t3 = 2_020_000_000L
		bridge.feedPositionAt(customMsg, t3)
		assertTrue(tracker.opticalOpenVrActive)
		assertEquals(t3, tracker.lastOpticalRealTickNs)
		assertEquals(1.0f, tracker.rawOptAngVelX, 1e-6f)
	}

	@Test
	fun testNonFiniteAngularVelocityFallsBackWithoutPoisoningSnapshot() {
		val tracker = makeTracker(id = 23, allowVelocity = true)
		val bridge = HarnessBridge(tracker)
		val pos = FloatArray(3)
		val rot = FloatArray(4)
		val vel = FloatArray(3)
		val ang = FloatArray(3)

		val t1 = 3_000_000_000L
		val goodMsg = buildFullPos(23, 0.5f, 1.0f, -0.5f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f)
		bridge.feedPositionAt(goodMsg, t1)
		assertTrue(tracker.opticalOpenVrActive)

		val nanMsg = buildFullPos(23, 9.9f, 9.9f, 9.9f, 0.2f, 0.3f, 0.4f, Float.NaN, 0.6f, 0.7f)
		bridge.feedPositionAt(nanMsg, 3_005_000_000L)
		assertFalse(tracker.opticalOpenVrActive)
		assertEquals(0f, tracker.rawOptAngVelX, 1e-6f)
		assertEquals(0.2f, tracker.rawOptLinVelX, 1e-6f)
		assertEquals(t1, tracker.copyRealOpticalSnapshot(pos, rot, vel, ang))
		assertEquals(0.5f, pos[0], 1e-6f)
		assertEquals(0.5f, ang[0], 1e-6f)

		val infMsg = buildFullPos(23, 8.8f, 8.8f, 8.8f, 0.2f, 0.3f, 0.4f, 0.5f, Float.POSITIVE_INFINITY, 0.7f)
		bridge.feedPositionAt(infMsg, 3_010_000_000L)
		assertFalse(tracker.opticalOpenVrActive)
		assertEquals(t1, tracker.copyRealOpticalSnapshot(pos, rot, vel, ang))
		assertEquals(0.5f, pos[0], 1e-6f)
		assertEquals(0.6f, ang[1], 1e-6f)

		// Valid packet with identical 6-vel after fallback counts as a real update
		val t4 = 3_015_000_000L
		bridge.feedPositionAt(goodMsg, t4)
		assertTrue(tracker.opticalOpenVrActive)
		assertEquals(t4, tracker.lastOpticalRealTickNs)
	}

	@Test
	fun testDisconnectedResetsDedupState() {
		val tracker = makeTracker(id = 75, allowVelocity = false)
		val bridge = HarnessBridge(tracker)
		val msg = buildFullPos(75, 0.1f, 1.0f, 0.2f, 0.6f, -0.3f, 0.1f, 0.8f, 0.2f, -0.4f)

		val t1 = 4_000_000_000L
		bridge.feedPositionAt(msg, t1)
		assertEquals(t1, tracker.lastOpticalRealTickNs)

		// Identical 6-vel before disconnect is skipped
		bridge.feedPositionAt(msg, 4_005_000_000L)
		assertEquals(t1, tracker.lastOpticalRealTickNs)

		// Disconnect resets dedup (also covers overflow ID >= 64 path)
		bridge.simulateDisconnect()
		assertFalse(tracker.opticalOpenVrActive)

		val t3 = 4_010_000_000L
		bridge.feedPositionAt(msg, t3)
		assertTrue(tracker.opticalOpenVrActive)
		assertEquals(t3, tracker.lastOpticalRealTickNs)
	}
}

package dev.slimevr.desktop

import dev.slimevr.desktop.platform.OpenVrPoseReader
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.abs
import kotlin.math.sqrt

class OpenVrPoseReaderTest {

	private class FakeOpenVrNative : OpenVrPoseReader.OpenVrNative {
		var installed = true
		var hmdPresent = true
		val connected = BooleanArray(OpenVrPoseReader.MAX_TRACKED_DEVICES)
		val poseValid = BooleanArray(OpenVrPoseReader.MAX_TRACKED_DEVICES)
		val trackingResult = IntArray(OpenVrPoseReader.MAX_TRACKED_DEVICES) { OpenVrPoseReader.TRACKING_RESULT_RUNNING_OK }
		val deviceClass = IntArray(OpenVrPoseReader.MAX_TRACKED_DEVICES)
		val role = IntArray(OpenVrPoseReader.MAX_TRACKED_DEVICES)
		val serial = Array(OpenVrPoseReader.MAX_TRACKED_DEVICES) { "" }
		val model = Array(OpenVrPoseReader.MAX_TRACKED_DEVICES) { "" }
		val mats = Array(OpenVrPoseReader.MAX_TRACKED_DEVICES) {
			floatArrayOf(1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f, 0f)
		}
		val linVel = Array(OpenVrPoseReader.MAX_TRACKED_DEVICES) { FloatArray(3) }
		val angVel = Array(OpenVrPoseReader.MAX_TRACKED_DEVICES) { FloatArray(3) }
		var shutdownCount = 0

		override fun isRuntimeInstalled(): Boolean = installed
		override fun isHmdPresent(): Boolean = hmdPresent
		override fun initBackground(): Boolean = true
		override fun shutdown() {
			shutdownCount++
		}
		override fun getPoses(origin: Int, predictedSeconds: Float, count: Int): Boolean = origin == OpenVrPoseReader.ORIGIN_STANDING
		override fun readPoseMatrix(index: Int, out12: FloatArray) = System.arraycopy(mats[index], 0, out12, 0, 12)
		override fun readPoseLinVel(index: Int, out3: FloatArray) = System.arraycopy(linVel[index], 0, out3, 0, 3)
		override fun readPoseAngVel(index: Int, out3: FloatArray) = System.arraycopy(angVel[index], 0, out3, 0, 3)
		override fun readTrackingResult(index: Int): Int = trackingResult[index]
		override fun readPoseIsValid(index: Int): Boolean = poseValid[index]
		override fun readDeviceIsConnected(index: Int): Boolean = connected[index]
		override fun isDeviceConnected(index: Int): Boolean = connected[index]
		override fun getDeviceClass(index: Int): Int = deviceClass[index]
		override fun getControllerRole(index: Int): Int = role[index]
		override fun getStringProperty(index: Int, prop: Int): String = when (prop) {
			OpenVrPoseReader.PROP_SERIAL_NUMBER_STRING -> serial[index]
			OpenVrPoseReader.PROP_MODEL_NUMBER_STRING -> model[index]
			else -> ""
		}
	}

	private fun makeTracker(id: Int, name: String, pos: TrackerPosition?, isHmd: Boolean = false): Tracker = Tracker(
		device = null,
		id = id,
		name = name,
		displayName = name,
		trackerPosition = pos,
		hasPosition = true,
		hasRotation = true,
		isComputed = true,
		allowReset = false,
		allowVelocity = isHmd,
		isHmd = isHmd,
		trackRotDirection = false,
	).apply {
		status = TrackerStatus.OK
	}

	@Test
	fun testMatrix34ToQuatAllShepperdBranchesAndGuards() {
		val q = FloatArray(4)

		// Identity (trace > 0)
		assertTrue(OpenVrPoseReader.matrix34ToQuat(1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f, q))
		assertEquals(0f, q[0], 1e-6f)
		assertEquals(0f, q[1], 1e-6f)
		assertEquals(0f, q[2], 1e-6f)
		assertEquals(1f, q[3], 1e-6f)

		// 90 deg around Y (trace = 1)
		assertTrue(OpenVrPoseReader.matrix34ToQuat(0f, 0f, 1f, 0f, 1f, 0f, -1f, 0f, 0f, q))
		val s = (sqrt(2.0) * 0.5).toFloat()
		assertEquals(0f, q[0], 1e-5f)
		assertEquals(s, abs(q[1]), 1e-5f)
		assertEquals(0f, q[2], 1e-5f)
		assertEquals(s, abs(q[3]), 1e-5f)
		assertTrue(q[1] * q[3] > 0f)

		// 180 deg around X (r00 dominant branch)
		assertTrue(OpenVrPoseReader.matrix34ToQuat(1f, 0f, 0f, 0f, -1f, 0f, 0f, 0f, -1f, q))
		assertEquals(1f, abs(q[0]), 1e-6f)
		assertEquals(0f, q[3], 1e-6f)

		// 180 deg around Y (r11 dominant branch)
		assertTrue(OpenVrPoseReader.matrix34ToQuat(-1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, -1f, q))
		assertEquals(1f, abs(q[1]), 1e-6f)
		assertEquals(0f, q[3], 1e-6f)

		// 180 deg around Z (r22 dominant branch)
		assertTrue(OpenVrPoseReader.matrix34ToQuat(-1f, 0f, 0f, 0f, -1f, 0f, 0f, 0f, 1f, q))
		assertEquals(1f, abs(q[2]), 1e-6f)
		assertEquals(0f, q[3], 1e-6f)

		// Guards: NaN, zero matrix, reflection (det = -1)
		assertFalse(OpenVrPoseReader.matrix34ToQuat(Float.NaN, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f, q))
		assertFalse(OpenVrPoseReader.matrix34ToQuat(0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, q))
		assertFalse(OpenVrPoseReader.matrix34ToQuat(-1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f, q))
	}

	@Test
	fun testVelocityChangeTrackerThreeBranchRule() {
		val vt = OpenVrPoseReader.VelocityChangeTracker()
		// Branch 1: all-6-zero stationary -> UPDATE on every poll (including -0.0f == 0.0f)
		assertTrue(vt.isRealUpdate(0, 0f, 0f, 0f, 0f, 0f, 0f))
		assertTrue(vt.isRealUpdate(0, 0f, 0f, 0f, 0f, 0f, 0f))
		assertTrue(vt.isRealUpdate(0, -0.0f, 0f, 0f, 0f, 0f, -0.0f))

		// Branch 3: non-zero change -> UPDATE
		assertTrue(vt.isRealUpdate(0, 0.0001f, 0f, 0f, 0f, 0f, 0f))

		// Branch 2: identical non-zero (IEEE-754 ==, so -0.0f == 0.0f) -> SKIP
		assertFalse(vt.isRealUpdate(0, 0.0001f, 0f, 0f, 0f, 0f, 0f))
		assertFalse(vt.isRealUpdate(0, 0.0001f, 0f, 0f, 0f, 0f, -0.0f))

		// Branch 3: any single component changed -> UPDATE
		assertTrue(vt.isRealUpdate(0, 0.0001f, 0f, 0f, 0f, 0f, 0.002f))
		assertFalse(vt.isRealUpdate(0, 0.0001f, 0f, 0f, 0f, 0f, 0.002f))

		// Returning to all-6-zero stationary -> UPDATE every poll
		assertTrue(vt.isRealUpdate(0, 0f, 0f, 0f, 0f, 0f, 0f))
		assertTrue(vt.isRealUpdate(0, 0f, 0f, 0f, 0f, 0f, 0f))

		// Reset forces first non-zero sample to populate as UPDATE
		vt.resetDevice(0)
		assertTrue(vt.isRealUpdate(0, 0.0001f, 0f, 0f, 0f, 0f, -0.0f))
	}

	@Test
	fun testMatchDeviceSerialModelAndRolePriority() {
		val devices = listOf(
			OpenVrPoseReader.DeviceDescriptor(0, OpenVrPoseReader.DEVICE_CLASS_HMD, 0, "SER-HMD", "Virtual Desktop"),
			OpenVrPoseReader.DeviceDescriptor(1, OpenVrPoseReader.DEVICE_CLASS_CONTROLLER, OpenVrPoseReader.CONTROLLER_ROLE_INVALID, "SER-L", "Oculus Quest2 Left Controller"),
			OpenVrPoseReader.DeviceDescriptor(2, OpenVrPoseReader.DEVICE_CLASS_CONTROLLER, OpenVrPoseReader.CONTROLLER_ROLE_INVALID, "SER-R", "Oculus Quest2 Right Controller"),
			OpenVrPoseReader.DeviceDescriptor(3, OpenVrPoseReader.DEVICE_CLASS_CONTROLLER, OpenVrPoseReader.CONTROLLER_ROLE_LEFT_HAND, "SER-L2", "GenericWand"),
		)
		// Exact serial beats role/model
		assertEquals(
			2,
			OpenVrPoseReader.matchDevice("SER-R", "fallback", false, true, false, devices),
		)
		// HMD prefers index 0
		assertEquals(
			0,
			OpenVrPoseReader.matchDevice("unknown", "unknown", true, false, false, devices),
		)
		// Virtual Desktop Invalid role falls back to model name Left/Right
		assertEquals(
			1,
			OpenVrPoseReader.matchDevice("unknown", "unknown", false, true, false, devices),
		)
		assertEquals(
			2,
			OpenVrPoseReader.matchDevice("unknown", "unknown", false, false, true, devices),
		)
		// Role fallback still works when index 1 is already used
		val used = BooleanArray(OpenVrPoseReader.MAX_TRACKED_DEVICES)
		used[1] = true
		assertEquals(
			3,
			OpenVrPoseReader.matchDevice("unknown", "unknown", false, true, false, devices, used),
		)
	}

	@Test
	fun testThreeBranchRealSnapshotAndParitySuppression() {
		val fake = FakeOpenVrNative()
		// HMD @ 0
		fake.connected[0] = true
		fake.poseValid[0] = true
		fake.deviceClass[0] = OpenVrPoseReader.DEVICE_CLASS_HMD
		fake.serial[0] = "HMD-0"
		fake.mats[0] = floatArrayOf(1f, 0f, 0f, 0.10f, 0f, 1f, 0f, 1.65f, 0f, 0f, 1f, -0.20f)
		fake.linVel[0] = floatArrayOf(0.2f, 0f, -0.1f)
		fake.angVel[0] = floatArrayOf(0f, 0.5f, 0f)

		// Stationary Left controller @ 1 with Invalid role (Virtual Desktop case)
		fake.connected[1] = true
		fake.poseValid[1] = true
		fake.deviceClass[1] = OpenVrPoseReader.DEVICE_CLASS_CONTROLLER
		fake.role[1] = OpenVrPoseReader.CONTROLLER_ROLE_INVALID
		fake.serial[1] = "CTRL-L"
		fake.model[1] = "Quest 3 Left Controller"
		fake.mats[1] = floatArrayOf(1f, 0f, 0f, -0.35f, 0f, 1f, 0f, 1.10f, 0f, 0f, 1f, -0.30f)

		val hmd = makeTracker(1, "HMD-0", TrackerPosition.HEAD, isHmd = true)
		val ctrlL = makeTracker(2, "unknown-left", TrackerPosition.LEFT_HAND)
		val trackers = listOf(hmd, ctrlL)

		val reader = OpenVrPoseReader(nativeFactory = { fake })
		reader.registerTrackerSerial(hmd.id, "HMD-0")

		val snapPos = FloatArray(3)
		val snapRot = FloatArray(4)
		val snapVel = FloatArray(3)
		val snapAng = FloatArray(3)

		// Poll 0: initial valid samples populate both live pose and real snapshot
		val t0 = 1_000_000_000L
		reader.pollOnceForTest(fake, t0, trackers)
		assertTrue(hmd.opticalOpenVrActive)
		assertTrue(ctrlL.opticalOpenVrActive)
		assertEquals(t0, hmd.lastOpticalRealTickNs)
		assertEquals(t0, ctrlL.lastOpticalRealTickNs)
		assertEquals(0.2f, hmd.rawOptLinVelX, 1e-6f)
		assertEquals(0.5f, hmd.rawOptAngVelY, 1e-6f)
		assertEquals(t0, hmd.copyRealOpticalSnapshot(snapPos, snapRot, snapVel, snapAng))
		assertEquals(0.10f, snapPos[0], 1e-6f)

		// Poll 1 (+2 ms):
		// - Branch 1 (stationary all-6-zero): controller updates real snapshot & realTickNs
		// - Branch 2 (identical non-zero v, w): HMD live pose updates, real snapshot stays frozen
		val t1 = t0 + 2_000_000L
		fake.mats[0][3] = 0.105f
		fake.mats[1][3] = -0.34f
		reader.pollOnceForTest(fake, t1, trackers)
		assertEquals(t0, hmd.lastOpticalRealTickNs, "Extrapolated HMD poll must not advance lastOpticalRealTickNs")
		assertEquals(t1, hmd.lastDataTickNs, "Live HMD data tick must stay fresh")
		assertEquals(0.105f, hmd.position.x, 1e-6f, "Live HMD pose must keep updating")
		assertEquals(t0, hmd.copyRealOpticalSnapshot(snapPos, snapRot, snapVel, snapAng))
		assertEquals(0.10f, snapPos[0], 1e-6f, "Real HMD snapshot must stay frozen on extrapolated tick")
		assertEquals(0.2f, snapVel[0], 1e-6f)

		assertEquals(t1, ctrlL.lastOpticalRealTickNs, "Stationary all-zero controller must update realTickNs every poll")
		assertEquals(t1, ctrlL.lastDataTickNs, "Stationary controller must stay valid/fresh")
		assertEquals(t1, ctrlL.copyRealOpticalSnapshot(snapPos, snapRot, snapVel, snapAng))
		assertEquals(-0.34f, snapPos[0], 1e-6f)

		// Poll 2 (+12 ms):
		// - Branch 3 (changed v, w): HMD real snapshot & realTickNs advance
		val t2 = t0 + 12_000_000L
		fake.mats[0][3] = 0.118f
		fake.linVel[0][0] = 0.35f
		reader.pollOnceForTest(fake, t2, trackers)
		assertEquals(t2, hmd.lastOpticalRealTickNs)
		assertEquals(0.35f, hmd.rawOptLinVelX, 1e-6f)
		assertEquals(t2, hmd.copyRealOpticalSnapshot(snapPos, snapRot, snapVel, snapAng))
		assertEquals(0.118f, snapPos[0], 1e-6f)
		assertEquals(0.35f, snapVel[0], 1e-6f)

		// Parity suppression against driver pose offset by 2 mm
		assertTrue(
			reader.checkSuppressDriverPose(
				hmd,
				true,
				0.120f,
				1.65f,
				-0.20f,
				0f,
				0f,
				0f,
				1f,
				t2,
			),
		)
		val parity = reader.getParitySnapshot()
		assertEquals(1L, parity.samples)
		assertEquals(2.0f, parity.maxPosDiffMm, 0.05f)
		assertEquals(0.0f, parity.maxRotDiffDeg, 0.05f)

		// Unavailable native falls back cleanly
		val unavailable = OpenVrPoseReader(nativeFactory = { null })
		unavailable.start()
		Thread.sleep(100L)
		assertFalse(unavailable.isActive)
		unavailable.stop()
	}

	@Test
	fun testStopClearsActiveAndAngVelAndClearTrackersResetsDrivenState() {
		val fake = FakeOpenVrNative()
		fake.connected[0] = true
		fake.poseValid[0] = true
		fake.deviceClass[0] = OpenVrPoseReader.DEVICE_CLASS_HMD
		fake.serial[0] = "HMD-STOP"
		fake.mats[0] = floatArrayOf(1f, 0f, 0f, 0.2f, 0f, 1f, 0f, 1.6f, 0f, 0f, 1f, -0.1f)
		fake.angVel[0] = floatArrayOf(0.8f, -0.4f, 0.2f)

		val hmd = makeTracker(10, "HMD-STOP", TrackerPosition.HEAD, isHmd = true)
		val reader = OpenVrPoseReader(nativeFactory = { fake })
		reader.registerTrackerSerial(hmd.id, "HMD-STOP")
		reader.pollOnceForTest(fake, 5_000_000_000L, listOf(hmd))

		assertTrue(reader.isTrackerDrivenByOpenVr(hmd.id))
		assertTrue(hmd.opticalOpenVrActive)
		assertEquals(0.8f, hmd.rawOptAngVelX, 1e-6f)

		// stop() clears opticalOpenVrActive and zeroes stale rawOptAngVel*
		reader.stop()
		assertFalse(reader.isActive)
		assertFalse(hmd.opticalOpenVrActive)
		assertEquals(0f, hmd.rawOptAngVelX, 1e-6f)
		assertEquals(0f, hmd.rawOptAngVelY, 1e-6f)
		assertEquals(0f, hmd.rawOptAngVelZ, 1e-6f)
		assertFalse(reader.isTrackerDrivenByOpenVr(hmd.id))

		// Re-populate then clearTrackers() safely clears driven mapping and applied timestamps
		reader.registerTrackerSerial(hmd.id, "HMD-STOP")
		reader.pollOnceForTest(fake, 6_000_000_000L, listOf(hmd))
		assertTrue(reader.isTrackerDrivenByOpenVr(hmd.id))
		reader.clearTrackers()
		assertFalse(reader.isTrackerDrivenByOpenVr(hmd.id))
	}
}

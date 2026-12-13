package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.ik.FrontEndSignalBus
import dev.slimevr.tracking.processor.ik.HmdRecenterGuard
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.PostureAndStandingState
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin

class PostEtalonProposalsTest {

	companion object {
		private fun yawQ(deg: Double): Quaternion {
			val h = Math.toRadians(deg) * 0.5
			return Quaternion(cos(h).toFloat(), 0f, sin(h).toFloat(), 0f).unit()
		}

		private fun makeTracker(
			id: Int,
			pos: TrackerPosition,
			isHmd: Boolean = false,
			allowVelocity: Boolean = isHmd,
		): Tracker = Tracker(
			device = null,
			id = id,
			name = "p_$pos",
			displayName = "P $pos",
			trackerPosition = pos,
			hasPosition = isHmd,
			hasRotation = true,
			hasAcceleration = !isHmd,
			isComputed = isHmd,
			allowReset = true,
			allowMounting = !isHmd,
			allowVelocity = allowVelocity,
			isHmd = isHmd,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			setRotation(Quaternion.IDENTITY)
			if (isHmd) {
				position = Vector3(0f, 1.65f, 0f)
			}
		}

		private fun makeFull9Skeleton(): Triple<HumanSkeleton, Tracker, Map<TrackerPosition, Tracker>> {
			val positions = listOf(
				TrackerPosition.HEAD,
				TrackerPosition.HIP,
				TrackerPosition.WAIST,
				TrackerPosition.CHEST,
				TrackerPosition.LEFT_UPPER_LEG,
				TrackerPosition.RIGHT_UPPER_LEG,
				TrackerPosition.LEFT_LOWER_LEG,
				TrackerPosition.RIGHT_LOWER_LEG,
				TrackerPosition.LEFT_UPPER_ARM,
				TrackerPosition.RIGHT_UPPER_ARM,
			)
			val map = LinkedHashMap<TrackerPosition, Tracker>()
			val list = ArrayList<Tracker>()
			positions.forEachIndexed { idx, p ->
				val t = makeTracker(idx, p, isHmd = (p == TrackerPosition.HEAD))
				map[p] = t
				list.add(t)
			}
			val hpm = HumanPoseManager(list)
			return Triple(hpm.skeleton, map[TrackerPosition.HEAD]!!, map)
		}
	}

	@Test
	fun testP3_OmittedVelocityMicroDriftTurningStallVsQuietStandRecenter() {
		// 1. Exact 072652 t=2504.811 s Quest Link omitted-velocity stall:
		//    10 frames @ 162 Hz with 0.0243 deg/frame synthetic micro-drift while body turns 12.5 deg,
		//    followed by 15.294 deg snap -> MUST be STALL_HOLD (0 FALSE_RECENTER)!
		val guardStall = HmdRecenterGuard()
		val hmd = makeTracker(0, TrackerPosition.HEAD, isHmd = true, allowVelocity = false)
		val chest = makeTracker(1, TrackerPosition.CHEST, isHmd = false, allowVelocity = false)
		val dtNs = 6_160_000L // ~162 Hz
		var tNs = 1_000_000_000L
		var hmdYaw = 0.0
		var bodyYaw = 0.0

		// 10 normal live turning frames first
		for (i in 0 until 10) {
			hmdYaw += 1.25
			bodyYaw += 1.25
			hmd.position = Vector3((i * 0.002f), 1.65f, 0f)
			hmd.setRotation(yawQ(hmdYaw))
			chest.setRotation(yawQ(bodyYaw))
			assertEquals(HmdRecenterGuard.Event.NONE, guardStall.update(hmd, listOf(chest), tNs))
			tNs += dtNs
		}
		// 10 stalled micro-drift frames (0.0482 deg on first, then 0.0243 deg/frame) while chest keeps turning 1.25 deg/frame
		for (i in 0 until 10) {
			hmdYaw += if (i == 0) 0.0482 else 0.0243
			bodyYaw += 1.25
			hmd.position = Vector3((0.018f + i * 0.0001f), 1.65f, 0f)
			hmd.setRotation(yawQ(hmdYaw))
			chest.setRotation(yawQ(bodyYaw))
			assertEquals(HmdRecenterGuard.Event.NONE, guardStall.update(hmd, listOf(chest), tNs))
			tNs += dtNs
		}
		// Snap catches up (+15.294 deg, 3.12 cm) -> cumulative chest rot is ~12.5 deg >= 10 deg -> STALL_HOLD!
		hmdYaw += 15.294
		bodyYaw += 1.25
		hmd.position = Vector3(0.050f, 1.65f, 0f)
		hmd.setRotation(yawQ(hmdYaw))
		chest.setRotation(yawQ(bodyYaw))
		val evStall = guardStall.update(hmd, listOf(chest), tNs)
		assertEquals(HmdRecenterGuard.Event.STALL_HOLD, evStall, "Micro-drift turning stall must trigger STALL_HOLD")
		assertEquals(0L, guardStall.recenterCount, "Micro-drift turning stall must NEVER fire RECENTER_SHIFT")

		// 2. Longer 0.26 s omitted-velocity micro-drift turning stall (spans the 0.15 s anchor rotation step)
		val guardLong = HmdRecenterGuard()
		var tLong = 2_000_000_000L
		var hYawL = 0.0
		var bYawL = 0.0
		for (i in 0 until 6) {
			hYawL += 1.0
			bYawL += 1.0
			hmd.position = Vector3(i * 0.002f, 1.65f, 0f)
			hmd.setRotation(yawQ(hYawL))
			chest.setRotation(yawQ(bYawL))
			guardLong.update(hmd, listOf(chest), tLong)
			tLong += dtNs
		}
		// 42 micro-drift frames (~0.26 s) while body turns ~21 deg
		for (i in 0 until 42) {
			hYawL += 0.02
			bYawL += 0.50
			hmd.position = Vector3(0.010f + i * 0.00005f, 1.65f, 0f)
			hmd.setRotation(yawQ(hYawL))
			chest.setRotation(yawQ(bYawL))
			guardLong.update(hmd, listOf(chest), tLong)
			tLong += dtNs
		}
		hYawL += 22.0
		bYawL += 0.50
		hmd.setRotation(yawQ(hYawL))
		chest.setRotation(yawQ(bYawL))
		assertEquals(
			HmdRecenterGuard.Event.STALL_HOLD,
			guardLong.update(hmd, listOf(chest), tLong),
			"0.26 s micro-drift turning stall across anchor step must still trigger STALL_HOLD",
		)
		assertEquals(0L, guardLong.recenterCount)

		// 3. Quiet standing for 0.95 s (154 frames @ 162 Hz) under (0.1 mm, 0.02 deg/frame) micro-drift
		//    with still body IMUs, followed by real +45 deg playspace recenter -> MUST fire RECENTER_SHIFT!
		val guardQuiet = HmdRecenterGuard()
		var tQ = 3_000_000_000L
		var hYawQ = 0.0
		hmd.position = Vector3(0f, 1.65f, 0f)
		hmd.setRotation(Quaternion.IDENTITY)
		chest.setRotation(Quaternion.IDENTITY)
		guardQuiet.update(hmd, listOf(chest), tQ)
		tQ += dtNs
		for (i in 0 until 154) {
			hYawQ += if (i % 2 == 0) 0.02 else -0.02
			hmd.position = Vector3(if (i % 2 == 0) 0.0001f else 0f, 1.65f, 0f)
			hmd.setRotation(yawQ(hYawQ))
			chest.setRotation(yawQ(if (i % 2 == 0) 0.1 else -0.1))
			assertEquals(HmdRecenterGuard.Event.NONE, guardQuiet.update(hmd, listOf(chest), tQ))
			tQ += dtNs
		}
		// User presses Meta/SteamVR Recenter (+45 deg) while standing still -> STALL_HOLD on cut, commits at >= 90 ms!
		hmd.position = Vector3(0.25f, 1.65f, 0f)
		hmd.setRotation(yawQ(hYawQ + 45.0))
		assertEquals(
			HmdRecenterGuard.Event.STALL_HOLD,
			guardQuiet.update(hmd, listOf(chest), tQ),
			"Quiet standing recenter cut must enter STALL_HOLD pending 90 ms SE(2) settlement",
		)
		var evRec = HmdRecenterGuard.Event.NONE
		for (k in 1..20) {
			tQ += dtNs
			hmd.position = Vector3(if (k % 2 == 0) 0.2501f else 0.25f, 1.65f, 0f)
			val stepEv = guardQuiet.update(hmd, listOf(chest), tQ)
			if (stepEv == HmdRecenterGuard.Event.RECENTER_SHIFT) {
				evRec = stepEv
				break
			}
			assertEquals(HmdRecenterGuard.Event.NONE, stepEv)
		}
		assertEquals(
			HmdRecenterGuard.Event.RECENTER_SHIFT,
			evRec,
			"Quiet standing micro-drift (0.95 s) must NEVER false-freeze real +45 deg playspace recenter!",
		)
		assertEquals(1L, guardQuiet.recenterCount)
		assertEquals(45.0, guardQuiet.lastDeltaYawRad * (180.0 / PI), 0.5)

		// 4. Exact 072652 frames 406292..406302: 62.4 ms exact bit-identical HMD freeze (even while
		//    SteamVR re-sends stale packets with fresh lastDataTickNs and body rotates only 3.6 deg),
		//    followed by 15.29 deg head-turn snap -> MUST trigger STALL_HOLD (0 FALSE_RECENTER)!
		val guardBitFreeze = HmdRecenterGuard()
		var tBf = 4_000_000_000L
		for (i in 0 until 5) {
			hmd.position = Vector3(i * 0.001f, 1.65f, 0f)
			hmd.setRotation(yawQ(i * 0.2))
			chest.setRotation(yawQ(i * 0.3))
			assertEquals(HmdRecenterGuard.Event.NONE, guardBitFreeze.update(hmd, listOf(chest), tBf))
			tBf += dtNs
		}
		// 10 bit-identical frames (~61.6 ms >= 50 ms BIT_FREEZE_STALL_S) while torso turns only 3.5 deg
		for (i in 0 until 10) {
			chest.setRotation(yawQ(1.2 + i * 0.35))
			assertEquals(HmdRecenterGuard.Event.NONE, guardBitFreeze.update(hmd, listOf(chest), tBf))
			tBf += dtNs
		}
		hmd.position = Vector3(0.035f, 1.65f, 0f)
		hmd.setRotation(yawQ(16.29))
		assertEquals(
			HmdRecenterGuard.Event.STALL_HOLD,
			guardBitFreeze.update(hmd, listOf(chest), tBf),
			"62 ms bit-identical HMD stream freeze must trigger STALL_HOLD, never RECENTER_SHIFT",
		)
		assertEquals(0L, guardBitFreeze.recenterCount)
	}
}

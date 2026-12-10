package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.ik.AutoHeadingRecovery
import dev.slimevr.tracking.processor.ik.HmdRecenterGuard
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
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
	fun testP1_Fast2sPostureEntryHoldAndQuickStandResume() {
		val strap = OnlineTrackerPositionEstimator()
		val ah = AutoHeadingRecovery(strap)
		val q9 = Array(9) { Quaternion.IDENTITY }
		val pStand = Vector3(0f, 1.65f, 0f)
		val pSit = Vector3(0f, 1.10f, 0f)
		val aZero = DoubleArray(27)
		val rStand = DoubleArray(81).apply {
			for (i in 0 until 9) {
				this[i * 9 + 0] = 1.0
				this[i * 9 + 4] = 1.0
				this[i * 9 + 8] = 1.0
			}
		}
		val rSit = rStand.copyOf().apply {
			// Pitch thighs 90 deg forward (R_y = 0.0 -> non-upright sitting!)
			for (slot in intArrayOf(3, 4)) {
				this[slot * 9 + 4] = 0.0
				this[slot * 9 + 5] = -1.0
				this[slot * 9 + 7] = 1.0
				this[slot * 9 + 8] = 0.0
			}
		}
		val pStandArr = doubleArrayOf(0.0, 1.65, 0.0)
		val pSitArr = doubleArrayOf(0.0, 1.10, 0.0)

		// Fill 30 s of clean upright frames (750 @ 25 Hz, 150 @ 5 Hz)
		for (i in 0 until 750) {
			strap.stepDirect(0.04, aZero, rStand, pStandArr)
			ah.ingestDirect5HzAnd25Hz(
				q9,
				pStand,
				Quaternion.IDENTITY,
				pStand,
				Quaternion.IDENTITY,
				pStand,
				Quaternion.IDENTITY,
				push5Hz = (i % 5 == 0),
				push25Hz = true,
				dtS = 0.04,
			)
		}
		ah.setAppliedYawDegForTest(DoubleArray(9) { 4.5 })
		ah.setTargetSafeDegForTest(DoubleArray(9) { 18.0 })

		// Sit down for 2.4 s (60 frames @ 25 Hz): 30 s upFrac is still ~0.92,
		// but recent2sUpFrac drops to 0.0 < 0.30 -> MUST latch PAUSED_POSTURE HOLD in <= 2.5 s!
		for (i in 0 until 60) {
			strap.stepDirect(0.04, aZero, rSit, pSitArr)
			ah.ingestDirect5HzAnd25Hz(
				q9,
				pSit,
				Quaternion.IDENTITY,
				pSit,
				Quaternion.IDENTITY,
				pSit,
				Quaternion.IDENTITY,
				push5Hz = (i % 5 == 0),
				push25Hz = true,
				dtS = 0.04,
			)
		}
		assertEquals("PAUSED_POSTURE", ah.lastSnapshot.state, "Sit-down must enter PAUSED_POSTURE within <= 2.5 s")
		val heldApp = ah.getAppliedYawDegCopy()[0]
		for (k in 0 until 9) {
			assertEquals(heldApp, ah.getTargetSafeDegForTest()[k], 1e-6, "HOLD must freeze targetSafeDeg == appliedYawDeg")
		}
		val snapCycle = ah.runInferenceCycleOnce(allowStationarySkip = false)
		assertEquals("PAUSED_POSTURE", snapCycle.state)
		assertEquals(0.0, snapCycle.lastInferMs, 1e-9, "Fast posture gate must skip neural inference (0.0 ms)")
		for (k in 0 until 9) {
			assertEquals(heldApp, snapCycle.targetSafeDeg[k], 1e-6)
		}

		// Stand back up for 2.4 s (60 frames @ 25 Hz) -> recent2sUpFrac recovers to 1.0, next cycle resumes!
		for (i in 0 until 60) {
			strap.stepDirect(0.04, aZero, rStand, pStandArr)
			ah.ingestDirect5HzAnd25Hz(
				q9,
				pStand,
				Quaternion.IDENTITY,
				pStand,
				Quaternion.IDENTITY,
				pStand,
				Quaternion.IDENTITY,
				push5Hz = (i % 5 == 0),
				push25Hz = true,
				dtS = 0.04,
			)
		}
		val snapResume = ah.runInferenceCycleOnce(allowStationarySkip = false)
		assertTrue(
			snapResume.state != "PAUSED_POSTURE",
			"Standing back up after brief non-upright bout must resume immediately, got ${snapResume.state}",
		)
	}

	@Test
	fun testP2_PurePhysicsSoftRampIn3p2To4p0BandAndPreResetQuietStandGate() {
		// 1. 3.2 <= |svfYawDeg| < 4.0 must stay soft-ramped (CHEST high-conf softRampHcDeg(3.8) = 0.667 < 0.70,
		//    other body/legs softRampDeg(3.8) = 0.208 < 0.50, upper arms strictly 0.0).
		val svfBand = AutoHeadingRecovery.Svf4HeadingResult(
			corObsDeg = DoubleArray(9) { 3.8 },
			maskObs = BooleanArray(9) { true },
			nodeInfo = DoubleArray(9) { 600.0 },
			chInfo = 600.0,
			uprightFrac = 0.95,
			meanEdgeR = 0.94,
			tstAcRms = 0.50,
			graphSolved = true,
		)
		val fusedClamp = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
			svf = svfBand,
			upFrac = 0.95,
			calAcRms = 0.50,
			tstAcRms = 0.50,
			calLocked = true,
		)
		assertTrue(
			abs(fusedClamp.fusSafeDeg[2]) < 0.70,
			"CHEST(2) under chInfo=600 high-conf ramp at 3.8 deg must stay < 0.70 deg, got ${fusedClamp.fusSafeDeg[2]}",
		)
		for (k in intArrayOf(0, 1, 3, 4, 5, 6)) {
			assertTrue(
				abs(fusedClamp.fusSafeDeg[k]) < 0.50,
				"Slot $k in [3.2, 4.0) must stay soft-ramped < 0.50 deg, got ${fusedClamp.fusSafeDeg[k]}",
			)
		}
		assertEquals(0.0, fusedClamp.fusSafeDeg[7], 0.0, "L_UA (7) must strictly HOLD at 0.0 deg")
		assertEquals(0.0, fusedClamp.fusSafeDeg[8], 0.0, "R_UA (8) must strictly HOLD at 0.0 deg")

		// 2. Quiet standing BEFORE calLocked (calLocked = false) must output exact 0.0 deg!
		val svfQuiet = AutoHeadingRecovery.Svf4HeadingResult(
			corObsDeg = DoubleArray(9) { 0.0 },
			maskObs = BooleanArray(9) { false },
			nodeInfo = DoubleArray(9) { 0.0 },
			chInfo = 0.0,
			uprightFrac = 0.98,
			meanEdgeR = 0.0,
			tstAcRms = 0.05,
			graphSolved = true,
		)
		val fusedQuietPreCal = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
			svf = svfQuiet,
			upFrac = 0.98,
			calAcRms = 0.05,
			tstAcRms = 0.05,
			calLocked = false,
		)
		for (k in 0 until 9) {
			assertEquals(
				0.0,
				fusedQuietPreCal.fusSafeDeg[k],
				0.0,
				"Quiet standing pre-calLocked must output exact 0.0 deg on slot $k",
			)
		}

		// 3. Pre-reset gate: ingestPreHeadingFromSkeleton must skip before clean reset or while needReset == true
		val (skel, headT, tMap) = makeFull9Skeleton()
		val strap = OnlineTrackerPositionEstimator()
		val ah = AutoHeadingRecovery(strap)
		ah.setAppliedYawDegForTest(DoubleArray(9) { 0.0 })
		ah.setTargetSafeDegForTest(DoubleArray(9) { 20.0 })
		val nowNs = System.nanoTime()
		for (t in tMap.values) t.dataTick()
		headT.dataTick()
		// Before onMountingOrFullReset (hasCleanReset == false) -> MUST NOT ingest or slew!
		ah.ingestPreHeadingFromSkeleton(skel, nowNs + 5_000_000L)
		ah.ingestPreHeadingFromSkeleton(skel, nowNs + 25_000_000L)
		assertEquals(0, ah.getRing5CountForTest(), "Must not ingest before first Mounting/Full reset")
		assertEquals(0.0, ah.getAppliedYawDegCopy()[0], 1e-9, "Must not slew before first Mounting/Full reset")

		// Even after hasCleanReset == true, if an active IMU still has needReset == true -> MUST skip!
		strap.onMountingOrFullReset(skel)
		tMap[TrackerPosition.HIP]!!.needReset = true
		ah.ingestPreHeadingFromSkeleton(skel, nowNs + 30_000_000L)
		assertEquals(0, ah.getRing5CountForTest(), "Must not ingest while active IMU has needReset == true")

		// Once all active IMUs are reset (needReset == false) -> ingests cleanly!
		for (t in tMap.values) t.needReset = false
		ah.ingestPreHeadingFromSkeleton(skel, nowNs + 35_000_000L)
		assertEquals(1, ah.getRing5CountForTest(), "Clean post-reset frame must ingest normally")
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

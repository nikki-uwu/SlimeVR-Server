package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.AnalyticalSmoothSpine
import dev.slimevr.tracking.processor.ik.AutoHeadingOriKotlinNet
import dev.slimevr.tracking.processor.ik.AutoHeadingRecovery
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator
import dev.slimevr.tracking.processor.ik.HmdRecenterGuard
import dev.slimevr.tracking.processor.ik.IkHeadingConfigManager
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineMountingEstimator
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.EulerAngles
import io.github.axisangles.ktmath.EulerOrder
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.io.File
import java.nio.file.Path
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

class Round2AuditFixesTest {

	companion object {
		private val REC_105837 = File(
			"E:/Development/SlimeVR/Inverse Kinematic Heading Recovery/sessions_highrate/rec_2026-11-23_105837.slimebin",
		)
		private val REC_025130 = File(
			"E:/Development/SlimeVR/Inverse Kinematic Heading Recovery/sessions_highrate/rec_2026-11-25_025130.slimebin",
		)

		private fun yawQ(deg: Double): Quaternion {
			val h = Math.toRadians(deg) * 0.5
			return Quaternion(cos(h).toFloat(), 0f, sin(h).toFloat(), 0f).unit()
		}

		private fun pitchQ(deg: Double): Quaternion {
			val h = Math.toRadians(deg) * 0.5
			return Quaternion(cos(h).toFloat(), sin(h).toFloat(), 0f, 0f).unit()
		}

		private fun makeTracker(
			id: Int,
			pos: TrackerPosition,
			isHmd: Boolean = false,
		): Tracker = Tracker(
			device = null,
			id = id,
			name = "r2_$pos",
			displayName = "R2 $pos",
			trackerPosition = pos,
			hasPosition = isHmd,
			hasRotation = true,
			hasAcceleration = !isHmd,
			isComputed = isHmd,
			allowReset = true,
			allowMounting = !isHmd,
			allowVelocity = isHmd,
			isHmd = isHmd,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			setRotation(Quaternion.IDENTITY)
			if (isHmd) {
				position = Vector3(0f, 1.65f, 0f)
			}
		}

		private fun makeFull9Skeleton(includeUpperChest: Boolean = false): Triple<HumanSkeleton, Tracker, Map<TrackerPosition, Tracker>> {
			val positions = ArrayList<TrackerPosition>().apply {
				add(TrackerPosition.HEAD)
				add(TrackerPosition.HIP)
				add(TrackerPosition.WAIST)
				add(TrackerPosition.CHEST)
				if (includeUpperChest) add(TrackerPosition.UPPER_CHEST)
				add(TrackerPosition.LEFT_UPPER_LEG)
				add(TrackerPosition.RIGHT_UPPER_LEG)
				add(TrackerPosition.LEFT_LOWER_LEG)
				add(TrackerPosition.RIGHT_LOWER_LEG)
				add(TrackerPosition.LEFT_UPPER_ARM)
				add(TrackerPosition.RIGHT_UPPER_ARM)
			}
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
	fun testBug1_RecenterGuardPauseOffStaleImuNegQuatAndSingularity(@TempDir tmpDir: Path) {
		// 1. 180-deg pitch singularity in extractVerticalYawRad -> finite 0f (no atan2(0,0) NaN)
		val dYawSing = HmdRecenterGuard.extractVerticalYawRad(Quaternion.IDENTITY, pitchQ(180.0))
		assertTrue(dYawSing.isFinite(), "Singularity deltaYaw must be finite, got $dYawSing")
		assertEquals(0f, dYawSing, 1e-6f)

		// 2. -q hemisphere flip stays recognized as frozen pose -> subsequent jump is GLITCH_HOLD, never RECENTER_SHIFT!
		val guardNeg = HmdRecenterGuard()
		val hmd = makeTracker(0, TrackerPosition.HEAD, isHmd = true)
		val hip = makeTracker(1, TrackerPosition.HIP, isHmd = false)
		val qFixed = EulerAngles(EulerOrder.YZX, 0.1f, 0.3f, -0.05f).toQuaternion().unit()
		val qNeg = Quaternion(-qFixed.w, -qFixed.x, -qFixed.y, -qFixed.z)
		var tNs = 1_000_000_000L
		for (i in 0 until 40) {
			hmd.setRotation(if (i % 2 == 0) qFixed else qNeg)
			guardNeg.update(hmd, listOf(hip), tNs)
			tNs += 10_000_000L
		}
		hmd.position = Vector3(0.45f, 1.65f, 0f)
		hmd.setRotation(yawQ(90.0))
		val evNeg = guardNeg.update(hmd, listOf(hip), tNs)
		assertEquals(
			HmdRecenterGuard.Event.GLITCH_HOLD,
			evNeg,
			"Hemisphere-flipped -q must stay counted as frozen pose (preCutFrozenS >= 0.25 s -> GLITCH_HOLD)",
		)
		assertEquals(0L, guardNeg.recenterCount)

		// 3. 0 fresh matched body IMUs (empty list OR stale > 50 ms) must NEVER fire RECENTER_SHIFT!
		val guardEmpty = HmdRecenterGuard()
		val tNow = System.nanoTime()
		hmd.position = Vector3(0f, 1.65f, 0f)
		hmd.setRotation(Quaternion.IDENTITY)
		hmd.dataTick()
		guardEmpty.update(hmd, emptyList(), tNow)
		hmd.position = Vector3(0.01f, 1.65f, 0f)
		hmd.dataTick()
		guardEmpty.update(hmd, emptyList(), tNow + 10_000_000L)
		hmd.position = Vector3(0.50f, 1.65f, 0f)
		hmd.setRotation(yawQ(90.0))
		hmd.dataTick()
		val evEmpty = guardEmpty.update(hmd, emptyList(), tNow + 20_000_000L)
		assertEquals(HmdRecenterGuard.Event.STALL_HOLD, evEmpty, "0 body IMUs must block RECENTER_SHIFT")
		assertEquals(0L, guardEmpty.recenterCount)

		val guardStale = HmdRecenterGuard()
		val hmdFresh = makeTracker(99, TrackerPosition.HEAD, isHmd = true)
		val staleImu = makeTracker(2, TrackerPosition.HIP, isHmd = false)
		staleImu.dataTick() // timestamp = now
		val tFuture = staleImu.lastDataTickNs + 200_000_000L // IMU is 200 ms stale while hmdFresh has live frames!
		hmdFresh.position = Vector3(0f, 1.65f, 0f)
		hmdFresh.setRotation(Quaternion.IDENTITY)
		guardStale.update(hmdFresh, listOf(staleImu), tFuture)
		hmdFresh.position = Vector3(0.01f, 1.65f, 0f)
		guardStale.update(hmdFresh, listOf(staleImu), tFuture + 10_000_000L)
		hmdFresh.position = Vector3(0.50f, 1.65f, 0f)
		hmdFresh.setRotation(yawQ(90.0))
		val evStale = guardStale.update(hmdFresh, listOf(staleImu), tFuture + 20_000_000L)
		assertEquals(HmdRecenterGuard.Event.STALL_HOLD, evStale, "All-stale (>50 ms) IMUs must block RECENTER_SHIFT")
		assertEquals(0L, guardStale.recenterCount)

		// 4. Paused skeleton OR all custom features disabled -> IkHeadingManager.preUpdatePose NEVER mutates IMU yawFix!
		val (skel, headT, tMap) = makeFull9Skeleton()
		val mgr = IkHeadingManager(skel, configPath = tmpDir.resolve("ik_heading_config.yml"), startBackgroundWorker = false)
		try {
			val hipT = tMap[TrackerPosition.HIP]!!
			val yFixBefore = hipT.resetsHandler.getWorldHeadingFix()
			// 4a. Tracking paused
			skel.setPauseTracking(true, "test")
			var ns = 2_000_000_000L
			headT.position = Vector3(0f, 1.65f, 0f)
			headT.setRotation(Quaternion.IDENTITY)
			mgr.preUpdatePose(ns)
			ns += 10_000_000L
			headT.position = Vector3(0.01f, 1.65f, 0f)
			mgr.preUpdatePose(ns)
			ns += 10_000_000L
			headT.position = Vector3(0.60f, 1.65f, 0f)
			headT.setRotation(yawQ(90.0))
			mgr.preUpdatePose(ns)
			assertEquals(yFixBefore, hipT.resetsHandler.getWorldHeadingFix(), "Paused tracking must NOT mutate physical IMU yawFix")
			assertEquals(0L, mgr.hmdRecenterGuard.recenterCount)

			// 4b. Unpaused, but all custom tracking features disabled
			skel.setPauseTracking(false, "test")
			mgr.updateConfigPatch(
				autoHeadingEnabled = false,
				strapAdaptationEnabled = false,
				rigidSpineIkEnabled = false,
				poseDisagreementGuardEnabled = false,
				onlineMountingEnabled = false,
			)
			ns += 10_000_000L
			headT.position = Vector3(0f, 1.65f, 0f)
			headT.setRotation(Quaternion.IDENTITY)
			mgr.preUpdatePose(ns)
			ns += 10_000_000L
			headT.position = Vector3(0.01f, 1.65f, 0f)
			mgr.preUpdatePose(ns)
			ns += 10_000_000L
			headT.position = Vector3(0.60f, 1.65f, 0f)
			headT.setRotation(yawQ(90.0))
			mgr.preUpdatePose(ns)
			assertEquals(yFixBefore, hipT.resetsHandler.getWorldHeadingFix(), "All custom features OFF must NOT mutate physical IMU yawFix")
			assertEquals(0L, mgr.hmdRecenterGuard.recenterCount)
		} finally {
			mgr.shutdown()
		}
	}

	@Test
	fun testBug2_MonotonicClockAndTargetHoldAcrossPlayspaceRecenter() {
		val strap = OnlineTrackerPositionEstimator()
		val ah = AutoHeadingRecovery(strap)
		val q9 = Array(9) { Quaternion.IDENTITY }
		val pH = Vector3(0f, 1.65f, 0f)
		// Advance 600 ticks @ 5 Hz -> monotonicClockS = 120.0 s
		repeat(600) {
			ah.ingestDirect5HzAnd25Hz(
				q9, pH, Quaternion.IDENTITY, pH, Quaternion.IDENTITY, pH, Quaternion.IDENTITY,
				push5Hz = true, push25Hz = false, dtS = 0.2,
			)
		}
		assertEquals(120.0, ah.getMonotonicClockSForTest(), 1e-6)
		// Record a veto at t = 120.0 s and set distinct applied vs pre-recenter target
		ah.setLastSvfVetoClockSForTest(5, 120.0)
		ah.setAppliedYawDegForTest(DoubleArray(9) { 6.0 })
		ah.setTargetSafeDegForTest(DoubleArray(9) { 25.0 })

		// Trigger playspace recenter!
		ah.onPlayspaceYawShift()
		assertEquals(0, ah.getRing5CountForTest(), "Ring5 must flush on recenter")
		assertEquals(120.0, ah.getMonotonicClockSForTest(), 1e-6, "monotonicClockS must NEVER rewind on recenter!")
		// Target must HOLD at appliedYawDeg (6.0 deg), NOT stale pre-recenter 25.0 deg!
		assertEquals(6.0, ah.getTargetSafeDegForTest()[0], 1e-6, "onPlayspaceYawShift must HOLD targetSafeDeg == appliedYawDeg")

		// Advance 95 s (475 ticks @ 5 Hz) -> monotonicClockS = 215.0 s -> 215 - 120 = 95 s > 90 s (veto expired cleanly!)
		repeat(475) {
			ah.ingestDirect5HzAnd25Hz(
				q9, pH, Quaternion.IDENTITY, pH, Quaternion.IDENTITY, pH, Quaternion.IDENTITY,
				push5Hz = true, push25Hz = false, dtS = 0.2,
			)
		}
		val elapsedSinceVeto = ah.getMonotonicClockSForTest() - ah.getLastSvfVetoClockSForTest()[5]
		assertEquals(95.0, elapsedSinceVeto, 1e-6, "90 s veto must expire cleanly after recenter without ghost lockout")
	}

	@Test
	fun testBug3_StaleSlewGuardPerTrackerBurstAndWhCalmSkip() {
		// 1. Stale tracker packet (> 50 ms) must return BEFORE stepMhe (zero slew!)
		val (skel, headT, tMap) = makeFull9Skeleton()
		val strap = OnlineTrackerPositionEstimator()
		strap.onMountingOrFullReset(skel)
		for (t in tMap.values) t.needReset = false
		val ah = AutoHeadingRecovery(strap)
		ah.setAppliedYawDegForTest(DoubleArray(9) { 0.0 })
		ah.setTargetSafeDegForTest(DoubleArray(9) { 20.0 })
		val nowNs = System.nanoTime()
		for (t in tMap.values) t.dataTick()
		headT.dataTick()
		// Prime lastMheNs with a fresh tick
		ah.ingestPreHeadingFromSkeleton(skel, nowNs + 5_000_000L)
		val appAfterFresh = ah.getAppliedYawDegCopy()[0]
		// Now jump nowNs by 200 ms so all trackers are stale (> 50 ms) -> MUST NOT slew!
		ah.ingestPreHeadingFromSkeleton(skel, nowNs + 205_000_000L)
		ah.ingestPreHeadingFromSkeleton(skel, nowNs + 305_000_000L)
		assertEquals(appAfterFresh, ah.getAppliedYawDegCopy()[0], 1e-9, "Stale trackers must NEVER slew MHE")

		// 2. Per-tracker postSitBurst: CHEST (k=2) burst=true slews <= 1.5 deg/s while L_UA (k=7) burst=false stays <= 0.5 deg/s!
		val ahBurst = AutoHeadingRecovery(OnlineTrackerPositionEstimator())
		ahBurst.setAppliedYawDegForTest(DoubleArray(9) { 0.0 })
		ahBurst.setTargetSafeDegForTest(DoubleArray(9) { 25.0 })
		val burstMask = BooleanArray(9).apply { this[2] = true } // ONLY CHEST allowed burst
		ahBurst.setPostSitBurstForTest(burstMask)
		repeat(100) { ahBurst.stepMheDtForTest(0.01) } // 1.0 s
		val appBurst = ahBurst.getAppliedYawDegCopy()
		assertTrue(appBurst[2] > 1.0 && appBurst[2] <= 1.51, "Burst-eligible CHEST should slew at ~1.5 deg/s, got ${appBurst[2]}")
		assertTrue(appBurst[7] <= 0.501, "Non-burst L_UA must remain strictly capped at <= 0.5 deg/s, got ${appBurst[7]}")

		// 3. whCalm (< 25 calm frames with wHmd <= 180 deg/s) must skip dCh (infCh = 0.0) instead of accepting violent spins!
		val strapSpin = OnlineTrackerPositionEstimator()
		val ahSpin = AutoHeadingRecovery(strapSpin)
		val qId = Array(9) { Quaternion.IDENTITY }
		val aSpin = DoubleArray(27)
		val rIdent = DoubleArray(81).apply {
			for (i in 0 until 9) {
				this[i * 9 + 0] = 1.0
				this[i * 9 + 4] = 1.0
				this[i * 9 + 8] = 1.0
			}
		}
		// Violently spin HMD yaw at 360 deg/s (> 180 deg/s) on every single frame for 30 s!
		for (i in 0 until 750) {
			val tS = i * 0.04
			val qH = yawQ((tS * 360.0) % 360.0)
			val ax = 1.2 * sin(tS * 4.0)
			aSpin[2 * 3 + 0] = ax
			strapSpin.stepDirectGuarded(0.04, aSpin, rIdent, doubleArrayOf(0.05 * sin(tS * 4.0), 1.65, 0.0), qH)
			ahSpin.ingestDirect5HzAnd25Hz(
				qId, Vector3((0.05 * sin(tS * 4.0)).toFloat(), 1.65f, 0f), qH,
				Vector3(0f, 1.65f, 0f), Quaternion.IDENTITY, Vector3(0f, 1.65f, 0f), Quaternion.IDENTITY,
				push5Hz = (i % 5 == 0), push25Hz = true, dtS = 0.04,
			)
		}
		assertTrue(strapSpin.hmdInstOmegaDegS > 200.0, "Expected violent HMD spin > 200 deg/s, got ${strapSpin.hmdInstOmegaDegS}")
		ahSpin.runInferenceCycleOnce(allowStationarySkip = false)
		assertFalse(
			ahSpin.isCalChLockedForTest(),
			"Violent HMD spin (>180 deg/s, <25 calm frames) must skip dCh (infCh=0) and NOT lock calCh!",
		)
	}

	@Test
	fun testBug4_SixTrackerPersistenceNoHipDoubleCountAndActiveOnlyOriMedZf(@TempDir tmpDir: Path) {
		// 1. 6-tracker persistence roundtrip (HIP->CHEST + 4 legs = 5 edges)
		val strap6 = OnlineTrackerPositionEstimator()
		strap6.setActiveTopology(waist = false, leftArm = false, rightArm = false)
		assertEquals(5, strap6.activeEdgeCount())
		val exported6 = strap6.exportOffsetsMap()
		assertEquals(5, exported6.size, "6-tracker export must contain exact 5 active edges")
		assertTrue(exported6.containsKey("HIP->CHEST"))
		assertFalse(exported6.containsKey("HIP->WAIST"))
		assertTrue(IkHeadingConfigManager.isValidSavedStrapOffsets(exported6), "Valid 5-edge 6-tracker map must pass validation")

		val cfgMgr = IkHeadingConfigManager(tmpDir.resolve("ik_heading_6t.yml"))
		cfgMgr.update {
			it.savedStrapOffsets = LinkedHashMap(exported6)
			it.savedStrapTimestampMs = 123456L
		}
		val reloaded = IkHeadingConfigManager(tmpDir.resolve("ik_heading_6t.yml")).load()
		assertEquals(5, reloaded.savedStrapOffsets.size, "6-tracker savedStrapOffsets must survive YAML reload")
		val strap6Reload = OnlineTrackerPositionEstimator()
		strap6Reload.setActiveTopology(waist = false, leftArm = false, rightArm = false)
		assertTrue(strap6Reload.loadWarmStart(reloaded.savedStrapOffsets), "6-tracker loadWarmStart must succeed")
		strap6Reload.onMountingOrFullReset()
		assertEquals(5, strap6Reload.nGreenEdges(), "All 5 active 6-tracker edges must start GREEN pending verification")

		// 2. No HIP double-counting in activeCount & active-only oriMedZf on 6-tracker rig
		// Set ONLY HIP (k=0) and mirrored WAIST (k=1) active in SVF4, with chInfo = 50 (< 90 so hasSvfRoom requires activeCount >= 2!).
		// If WAIST were double-counted, activeCount would become 2 -> hasSvfRoom=true! With fix, activeCount=1 -> hasSvfRoom=false!
		val svf = AutoHeadingRecovery.Svf4HeadingResult(
			corObsDeg = doubleArrayOf(20.0, 20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
			maskObs = booleanArrayOf(true, true, false, false, false, false, false, false, false),
			nodeInfo = doubleArrayOf(0.0, 1000.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
			chInfo = 50.0,
			meanEdgeR = 0.95,
			tstAcRms = 0.60,
			uprightFrac = 1.0,
		)
		// Active 6 trackers all have oriZf = +12.0 deg, while dropped arms (7,8) have 0.0 and mirrored WAIST (1) has 0.0.
		// Active-only median of [+12, +12, +12, +12, +12, +12] = +12.0 -> relOnly = 0.0 on all active trackers!
		// (With old 9-slot median including 3 zeros, median could shift or leak false relative pulls!)
		val active6Mask = booleanArrayOf(true, false, true, true, true, true, true, false, false)
		val ori = AutoHeadingOriKotlinNet.InferenceResult(
			corObsDeg = doubleArrayOf(12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 0.0, 0.0),
			corZfirmDeg = doubleArrayOf(12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 12.0, 0.0, 0.0),
			maskZfirm = booleanArrayOf(true, false, true, true, true, true, true, false, false),
			relSigDeg = DoubleArray(8) { 3.0 },
			roomSigDeg = 3.0,
			activeMask = active6Mask,
		)
		val fused = AutoHeadingRecovery.fuseSvf4AndTinyOri(
			svf = svf,
			ori = ori,
			upFrac = 1.0,
			calAcRms = 0.60,
			tstAcRms = 0.60,
			calLocked = true,
			dropWaist = true,
			dropLeftArm = true,
			dropRightArm = true,
		)
		// Because chInfo=50 < 90 and mirrored WAIST is excluded, activeCount=0 -> hasSvfRoom=false,
		// AND because active-only oriMedZf = 12.0 -> relOnly = 0.0, uncorroborated room drift must NOT leak!
		assertEquals(0.0, fused.fusSafeDeg[2], 1e-6, "Uncorroborated CHEST must stay 0.0 without HIP double-counting")
		assertEquals(0.0, fused.fusSafeDeg[3], 1e-6, "Uncorroborated L_TH must stay 0.0 with active-only oriMedZf")
	}

	@Test
	fun testBug5_DedicatedUpperChestPreservedAndShortUserDamperScaling() {
		// 1. Dedicated physical UPPER_CHEST tracker rotated +35 deg yaw relative to CHEST must NOT be overwritten!
		val (skel, headT, tMap) = makeFull9Skeleton(includeUpperChest = true)
		val uchT = tMap[TrackerPosition.UPPER_CHEST]!!
		val chT = tMap[TrackerPosition.CHEST]!!
		headT.position = Vector3(0f, 1.65f, 0f)
		headT.setRotation(Quaternion.IDENTITY)
		chT.setRotation(Quaternion.IDENTITY)
		uchT.setRotation(yawQ(35.0))
		skel.updatePose() // runs updateTransforms + AnalyticalSmoothSpine.update()

		val uchRotAfter = skel.upperChestBone.getLocalRotation()
		val chRotAfter = skel.chestBone.getLocalRotation()
		val yawDiffDeg = IkMath.quatAngleDeg(uchRotAfter, chRotAfter)
		assertTrue(
			yawDiffDeg > 25.0,
			"Dedicated physical UPPER_CHEST rotation (+35 deg yaw) must be preserved, got diff=$yawDiffDeg deg",
		)

		// 2. Short 1.45 m user floor damper: 0.50 m drop (1.45 -> 0.95 m) > 0.33*1.45 (0.4785 m) must damp!
		val (skelShort, headShort, mapShort) = makeFull9Skeleton(includeUpperChest = false)
		val spineShort = AnalyticalSmoothSpine(skelShort)
		spineShort.enabled = true
		var ns = 1_000_000_000L
		// Establish standingHmdY = 1.45 m over 30 upright frames with gentle sway
		for (i in 0 until 30) {
			headShort.position = Vector3((0.02f * sin(i * 0.2)).toFloat(), 1.45f, 0f)
			headShort.setRotation(Quaternion.IDENTITY)
			for ((pos, tr) in mapShort) {
				if (pos != TrackerPosition.HEAD) tr.setRotation(Quaternion.IDENTITY)
			}
			skelShort.updatePose()
			spineShort.update(ns)
			ns += 20_000_000L
		}
		val standingGain = spineShort.floorTransitionGain
		assertTrue(standingGain > 0.95f, "Standing gain should be ~1.0, got $standingGain")

		// Drop HMD by 0.50 m (1.45 -> 0.95 m; < old 0.55 m threshold, > new 0.4785 m scaled threshold!) with bent knees
		headShort.position = Vector3(0f, 0.95f, 0f)
		mapShort[TrackerPosition.LEFT_UPPER_LEG]!!.setRotation(pitchQ(-70.0))
		mapShort[TrackerPosition.RIGHT_UPPER_LEG]!!.setRotation(pitchQ(-70.0))
		mapShort[TrackerPosition.LEFT_LOWER_LEG]!!.setRotation(pitchQ(30.0))
		mapShort[TrackerPosition.RIGHT_LOWER_LEG]!!.setRotation(pitchQ(30.0))
		for (i in 0 until 40) {
			skelShort.updatePose()
			spineShort.update(ns)
			ns += 20_000_000L
		}
		assertTrue(
			spineShort.floorTransitionGain < 0.40f,
			"Short 1.45 m user dropping 0.50 m must engage floor damper (gain < 0.40), got ${spineShort.floorTransitionGain}",
		)
	}

	@Test
	fun testBug6_UnweightedVerifyNonRetrustAndPostGreenTwoBoutSlipMonitor() {
		assumeTrue(REC_105837.exists(), "Local recording not present: ${REC_105837.path}")
		val sl = Session10HardeningTest.loadSlimebinSlice(REC_105837, 0.0, 9999.0, stride = 2)
		val postIdx = sl.t.indices.filter { sl.rc[it] >= 2 }
		assertTrue(postIdx.size > 5000)

		fun applyNikkiPriors(id: OnlineTrackerPositionEstimator) {
			id.setNominalPriors(0.19991, 0.19991, 0.18464, 0.041122817, 0.41781, 0.50828, 0.31701, 0.26, 0.35)
		}

		// Cold-learn true offsets on 105837
		val cold = OnlineTrackerPositionEstimator()
		applyNikkiPriors(cold)
		cold.onMountingOrFullReset()
		val p3 = DoubleArray(3)
		for (k in 1 until postIdx.size) {
			val i = postIdx[k]
			val ip = postIdx[k - 1]
			if (sl.rc[i] != sl.rc[ip]) cold.onYawReset()
			val dt = (sl.t[i] - sl.t[ip]).coerceIn(1e-4, 0.10)
			p3[0] = sl.pHmd[i].x.toDouble()
			p3[1] = sl.pHmd[i].y.toDouble()
			p3[2] = sl.pHmd[i].z.toDouble()
			cold.stepDirect(dt, sl.aWorldAll[i], sl.rAdjAll[i], p3)
		}
		assertEquals(8, cold.nGreenEdges())
		val trueOffsets = cold.exportOffsetsMap()

		// 1. Per-edge trust clear: fail E4 verification, then trigger a 2nd onMountingOrFullReset() -> E4 MUST NOT be re-trusted!
		val nonRetrust = OnlineTrackerPositionEstimator()
		applyNikkiPriors(nonRetrust)
		val shifted = LinkedHashMap(trueOffsets)
		val origE4 = trueOffsets["L_TH->L_SH"]!!
		val nomE4 = nonRetrust.exportOffsetsMap()["L_TH->L_SH"]!!
		val ySign = if (origE4[4] >= nomE4[4]) -1.0 else 1.0
		shifted["L_TH->L_SH"] = listOf(origE4[0], origE4[1], origE4[2], origE4[3], origE4[4] + ySign * 0.15, origE4[5])
		assertTrue(nonRetrust.loadWarmStart(shifted))
		nonRetrust.onMountingOrFullReset()
		var failedIdx = -1
		for (k in 1 until postIdx.size) {
			val i = postIdx[k]
			val ip = postIdx[k - 1]
			if (sl.rc[i] != sl.rc[ip]) nonRetrust.onYawReset()
			val dt = (sl.t[i] - sl.t[ip]).coerceIn(1e-4, 0.10)
			p3[0] = sl.pHmd[i].x.toDouble()
			p3[1] = sl.pHmd[i].y.toDouble()
			p3[2] = sl.pHmd[i].z.toDouble()
			nonRetrust.stepDirect(dt, sl.aWorldAll[i], sl.rAdjAll[i], p3)
			if (!nonRetrust.isEdgeGreen(4)) {
				failedIdx = k
				break
			}
		}
		assertTrue(failedIdx > 0, "E4 must fail unweighted verification")
		assertTrue(
			nonRetrust.getLastVerifyMinEig(4) >= OnlineTrackerPositionEstimator.VERIFY_MIN_EIG,
			"Verification must wait for verMinEig >= 12.0, got ${nonRetrust.getLastVerifyMinEig(4)}",
		)
		// Immediately press Mounting Reset a 2nd time before E4 re-learns -> E4 MUST stay untrusted (false), while other 7 stay trusted!
		nonRetrust.onMountingOrFullReset()
		assertFalse(nonRetrust.isEdgeGreen(4), "Failed edge E4 must NOT be re-trusted on a 2nd mounting reset!")
		assertEquals(7, nonRetrust.nGreenEdges(), "Unchanged 7 edges must remain trusted on 2nd mounting reset")

		// 2. Post-GREEN multi-bout slip monitor: lock 8/8 GREEN, then inject a mid-session 15 cm Y slip on E4
		//    and replay 105837 twice -> 2 separated bouts (>= 10 s) must detect slip, expose suspectedSlipEdges, and re-learn!
		val slipId = OnlineTrackerPositionEstimator()
		applyNikkiPriors(slipId)
		assertTrue(slipId.loadWarmStart(trueOffsets))
		slipId.onMountingOrFullReset()
		// First pass: verify unchanged & lock GREEN cleanly (0 false slips!)
		for (k in 1 until postIdx.size) {
			val i = postIdx[k]
			val ip = postIdx[k - 1]
			if (sl.rc[i] != sl.rc[ip]) slipId.onYawReset()
			val dt = (sl.t[i] - sl.t[ip]).coerceIn(1e-4, 0.10)
			p3[0] = sl.pHmd[i].x.toDouble()
			p3[1] = sl.pHmd[i].y.toDouble()
			p3[2] = sl.pHmd[i].z.toDouble()
			slipId.stepDirect(dt, sl.aWorldAll[i], sl.rAdjAll[i], p3)
		}
		assertTrue(slipId.isLockedGreen(), "Unchanged 105837 must lock GREEN with 0 false slips")
		assertTrue(slipId.lastSnapshot.suspectedSlipEdges.isEmpty(), "0 false slip triggers expected on unchanged 105837")

		// Simulate a physical mid-session +15 cm shin strap slip on L_SHIN (equivalent to shifting locked uHat[4] by 15 cm)
		val uHatFld = OnlineTrackerPositionEstimator::class.java.getDeclaredField("uHat").apply { isAccessible = true }

		@Suppress("UNCHECKED_CAST")
		val uHatArr = uHatFld.get(slipId) as Array<DoubleArray>
		uHatArr[4][4] = origE4[4] + ySign * 0.15

		// Continue live replay -> slip monitor must detect 2 consecutive separated bad bouts on E4, drop ONLY E4, and re-learn!
		var sawSlipDetected = false
		var otherDroppedOnSlip = false
		for (pass in 0 until 2) {
			slipId.onYawReset()
			for (k in 1 until postIdx.size) {
				val i = postIdx[k]
				val ip = postIdx[k - 1]
				if (sl.rc[i] != sl.rc[ip]) slipId.onYawReset()
				val dt = (sl.t[i] - sl.t[ip]).coerceIn(1e-4, 0.10)
				p3[0] = sl.pHmd[i].x.toDouble()
				p3[1] = sl.pHmd[i].y.toDouble()
				p3[2] = sl.pHmd[i].z.toDouble()
				slipId.stepDirect(dt, sl.aWorldAll[i], sl.rAdjAll[i], p3)
				if (slipId.isEdgeSuspectedSlip(4) && slipId.lastSnapshot.suspectedSlipEdges.contains("L_TH->L_SH")) {
					sawSlipDetected = true
				}
				for (e in 0 until 8) {
					if (e != 4 && !slipId.isEdgeGreen(e)) otherDroppedOnSlip = true
				}
			}
		}
		val relearned = slipId.exportOffsetsMap()["L_TH->L_SH"]!!
		val errCm = sqrt(
			(relearned[3] - origE4[3]) *
				(relearned[3] - origE4[3]) +
				(relearned[4] - origE4[4]) *
				(relearned[4] - origE4[4]) +
				(relearned[5] - origE4[5]) *
				(relearned[5] - origE4[5]),
		) *
			100.0
		println(
			"[Round2 Bug6 SlipMonitor] sawSlip=$sawSlipDetected, otherDropped=$otherDroppedOnSlip, " +
				"relearnErr=${"%.2f".format(errCm)} cm, finalGreen=${slipId.nGreenEdges()}/8",
		)
		assertTrue(sawSlipDetected, "Post-GREEN 2-bout slip monitor must detect real mid-session 15 cm shin slip")
		assertFalse(otherDroppedOnSlip, "Unchanged 7 edges must remain GREEN during E4 slip recovery")
		assertTrue(errCm < 3.0, "Re-learned E4 after slip detection must converge within 3 cm, got $errCm cm")

		// 3. Verify 0 false slip triggers on real 025130 Seg 1+2 (with chest hand-pokes & thigh wiggles!)
		if (REC_025130.exists()) {
			val slPoke = Session10HardeningTest.loadSlimebinSlice(REC_025130, 0.0, 780.0, stride = 3)
			val seg0 = OnlineTrackerPositionEstimator()
			applyNikkiPriors(seg0)
			seg0.onMountingOrFullReset()
			for (i in 1 until slPoke.t.size) {
				if (slPoke.rc[i] != 0) break
				val dt = (slPoke.t[i] - slPoke.t[i - 1]).coerceIn(1e-4, 0.10)
				p3[0] = slPoke.pHmd[i].x.toDouble()
				p3[1] = slPoke.pHmd[i].y.toDouble()
				p3[2] = slPoke.pHmd[i].z.toDouble()
				seg0.stepDirectGuarded(dt, slPoke.aWorldAll[i], slPoke.rAdjAll[i], p3, slPoke.qHmd[i])
			}
			val pokeId = OnlineTrackerPositionEstimator()
			applyNikkiPriors(pokeId)
			assertTrue(pokeId.loadWarmStart(seg0.exportOffsetsMap()))
			pokeId.onMountingOrFullReset()
			var prevRc = -1
			for (i in 1 until slPoke.t.size) {
				val rc = slPoke.rc[i]
				if (rc !in 1..2) continue
				if (prevRc >= 0 && rc != prevRc) pokeId.onYawReset()
				prevRc = rc
				val dt = (slPoke.t[i] - slPoke.t[i - 1]).coerceIn(1e-4, 0.10)
				p3[0] = slPoke.pHmd[i].x.toDouble()
				p3[1] = slPoke.pHmd[i].y.toDouble()
				p3[2] = slPoke.pHmd[i].z.toDouble()
				pokeId.stepDirectGuarded(dt, slPoke.aWorldAll[i], slPoke.rAdjAll[i], p3, slPoke.qHmd[i])
			}
			assertEquals(8, pokeId.nGreenEdges(), "025130 hand-pokes must produce 0 false verification/slip drops")
			assertTrue(pokeId.lastSnapshot.suspectedSlipEdges.isEmpty(), "025130 hand-pokes must produce 0 false suspectedSlipEdges")
		}
	}

	@Test
	fun testFix1_HmdOutageStallHoldClearsDampedBonesZeroFreeze() {
		val (skel, headT, tMap) = makeFull9Skeleton()
		val mgr = skel.ikHeadingManager
		try {
			mgr.updateConfigPatch(
				autoHeadingEnabled = false,
				strapAdaptationEnabled = false,
				rigidSpineIkEnabled = false,
				poseDisagreementGuardEnabled = true,
				onlineMountingEnabled = false,
			)
			val dtNs = 5_000_000L
			var nowNs = 10_000_000_000L
			headT.position = Vector3(0f, 1.65f, 0f)
			headT.setRotation(Quaternion.IDENTITY)
			for (t in tMap.values) {
				if (!t.isHmd) {
					t.setRotation(Quaternion.IDENTITY)
					t.setAcceleration(Vector3.NULL)
				}
			}
			skel.resetTrackersFull("junit")
			// 1. Warm up 2.0 s clean upright pose
			repeat(400) {
				nowNs += dtNs
				headT.position = Vector3(0f, 1.65f, 0f)
				headT.setRotation(Quaternion.IDENTITY)
				for (t in tMap.values) {
					if (!t.isHmd) {
						t.setRotation(Quaternion.IDENTITY)
						t.setAcceleration(Vector3.NULL)
					}
				}
				skel.updatePose(nowNs)
			}

			// 2. Poke CHEST +55 deg so slot 2 enters damped hold state
			val tChest = tMap[TrackerPosition.CHEST]!!
			val qPoke55 = pitchQ(55.0)
			repeat(80) { s ->
				nowNs += dtNs
				tChest.setRotation(qPoke55)
				tChest.setAcceleration(if (s < 5) Vector3(0f, 0f, 8f) else Vector3.NULL)
				skel.updatePose(nowNs)
			}
			tChest.setAcceleration(Vector3.NULL)
			assertTrue(mgr.highDisturbanceFilter.isSlotDamped(2), "CHEST must be damped before HMD outage")
			assertTrue(mgr.highDisturbanceFilter.latestDampedCount > 0)

			// 3. Simulate HMD disconnect / STALL_HOLD (head status DISCONNECTED + large teleport)
			headT.status = TrackerStatus.DISCONNECTED
			headT.position = Vector3(1.2f, 1.65f, 0f)
			headT.setRotation(yawQ(90.0))
			nowNs += dtNs
			skel.updatePose(nowNs)

			assertTrue(mgr.hmdRecenterGuard.isStabilizing, "HMD disconnect/jump must enter stabilizing state")
			assertEquals(0, mgr.highDisturbanceFilter.latestDampedCount, "STALL_HOLD must immediately clear damped count")
			assertFalse(mgr.highDisturbanceFilter.isSlotDamped(2), "CHEST damped override must clear on HMD outage (zero freeze)")
			assertFalse(mgr.highDisturbanceFilter.isActive, "Filter must not stay active across stabilization")

			// Verify chest bone is NOT stuck frozen on pre-outage ~0 deg pose when tracker moves to +30 deg
			val qLive30 = pitchQ(30.0)
			tChest.setRotation(qLive30)
			nowNs += dtNs
			skel.updatePose(nowNs)
			val chestWorld = (skel.chestBone.getGlobalRotation() * skel.chestBone.rotationOffset.inv()).unit()
			val dChestVsTracker = IkMath.quatAngleDeg(chestWorld, tChest.getRotation())
			assertTrue(dChestVsTracker < 1.0, "Chest bone must follow live tracker instead of freezing on pre-outage qEst (err=$dChestVsTracker deg)")
			assertTrue(IkMath.quatAngleDeg(chestWorld, Quaternion.IDENTITY) > 25.0, "Chest bone must actually move with live tracker")
		} finally {
			mgr.shutdown()
		}
	}

	@Test
	fun testFix2_HipDisconnectFallsBackToWaistAndRestoresCleanly() {
		val (skel, headT, tMap) = makeFull9Skeleton()
		val tHip = tMap[TrackerPosition.HIP]!!
		val tWaist = tMap[TrackerPosition.WAIST]!!
		var nowNs = 5_000_000_000L
		headT.position = Vector3(0f, 1.65f, 0f)
		headT.setRotation(Quaternion.IDENTITY)
		for (t in tMap.values) {
			if (!t.isHmd) t.setRotation(Quaternion.IDENTITY)
		}
		skel.resetTrackersFull("junit")
		skel.updatePose(nowNs)
		val hipLenPre = skel.hipBone.length
		val lHipLenPre = skel.leftHipBone.length

		// 1. HIP tracker drops RF (status = DISCONNECTED) while frozen at IDENTITY; WAIST pitches +35 deg
		tHip.status = TrackerStatus.DISCONNECTED
		tHip.setRotation(Quaternion.IDENTITY)
		val qWaist35 = pitchQ(35.0)
		tWaist.setRotation(qWaist35)
		nowNs += 5_000_000L
		skel.updatePose(nowNs)

		val hipBoneWorld = (skel.hipBone.getGlobalRotation() * skel.hipBone.rotationOffset.inv()).unit()
		val hipTrBoneWorld = (skel.hipTrackerBone.getGlobalRotation() * skel.hipTrackerBone.rotationOffset.inv()).unit()
		assertTrue(
			IkMath.quatAngleDeg(hipBoneWorld, tWaist.getRotation()) < 1.0,
			"Disconnected HIP must fall back cleanly to online WAIST (err=${IkMath.quatAngleDeg(hipBoneWorld, tWaist.getRotation())} deg)",
		)
		assertTrue(
			IkMath.quatAngleDeg(hipTrBoneWorld, tWaist.getRotation()) < 1.0,
			"hipTrackerBone must follow online WAIST during HIP dropout",
		)
		assertTrue(IkMath.quatAngleDeg(hipBoneWorld, tHip.getRotation()) > 30.0, "hipBone must move away from frozen disconnected HIP")
		assertEquals(hipLenPre, skel.hipBone.length, 1e-6f, "0.000000 mm stretch on hipBone")
		assertEquals(lHipLenPre, skel.leftHipBone.length, 1e-6f, "0.000000 mm stretch on leftHipBone")

		// 2. HIP reconnects (status = OK) and rotates to -25 deg -> pelvis seamlessly returns to HIP
		tHip.status = TrackerStatus.OK
		val qHipNeg25 = pitchQ(-25.0)
		tHip.setRotation(qHipNeg25)
		nowNs += 5_000_000L
		skel.updatePose(nowNs)

		val hipRestoredWorld = (skel.hipBone.getGlobalRotation() * skel.hipBone.rotationOffset.inv()).unit()
		assertTrue(
			IkMath.quatAngleDeg(hipRestoredWorld, tHip.getRotation()) < 1.0,
			"Reconnected HIP must restore seamlessly (err=${IkMath.quatAngleDeg(hipRestoredWorld, tHip.getRotation())} deg)",
		)
		assertEquals(hipLenPre, skel.hipBone.length, 1e-6f, "0.000000 mm stretch after HIP reconnect")
		skel.ikHeadingManager.shutdown()
	}

	@Test
	fun testFix4_PauseTrackingFreezesAllModulesAndBriefHmdLossZeroGuard() {
		val (skel, headT, tMap) = makeFull9Skeleton()
		val mgr = skel.ikHeadingManager
		try {
			mgr.updateConfigPatch(
				autoHeadingEnabled = true,
				strapAdaptationEnabled = true,
				rigidSpineIkEnabled = false,
				poseDisagreementGuardEnabled = true,
				onlineMountingEnabled = true,
			)
			val dtNs = 20_000_000L // 50 Hz
			var nowNs = 10_000_000_000L

			// Reset trackers cleanly and run 3.0 s upright walking/standing
			headT.position = Vector3(0f, 1.65f, 0f)
			headT.setRotation(Quaternion.IDENTITY)
			skel.resetTrackersFull("junit")
			for (step in 0 until 150) {
				nowNs += dtNs
				val x = (0.05 * sin(2.0 * PI * 0.5 * step * 0.02)).toFloat()
				headT.position = Vector3(x, 1.65f, -0.5f * step * 0.02f)
				headT.setRotation(Quaternion.IDENTITY)
				val qWalk = pitchQ(12.0 * sin(2.0 * PI * 1.2 * step * 0.02))
				for ((pos, t) in tMap) {
					if (!t.isHmd) {
						t.setRotation(if (pos.name.contains("LEG")) qWalk else Quaternion.IDENTITY)
						t.setAcceleration(Vector3(0.2f, 0f, 0.3f))
					}
				}
				skel.updatePose(nowNs)
			}

			// Brief < 0.25 s HMD outage fed directly to OnlineMountingEstimator: must not inject (0, 0, 0) spike
			val bodyRots = FloatArray(36) { if (it % 4 == 3) 1f else 0f }
			val bodyAccs = FloatArray(27)
			val bodyAges = FloatArray(9) { 5f }
			val bodyValid = BooleanArray(9) { true }
			val accBeforeOutage = mgr.onlineMounting.acceptedSec
			repeat(3) { k ->
				// 60 ms (< 0.25 s DT_GAP_RESET_S)
				mgr.onlineMounting.ingestPreHeading(
					nowSec = 4.0 + k * 0.02,
					hmdPos = floatArrayOf(0f, 0f, 0f),
					hmdRot = floatArrayOf(0f, 0f, 0f, 1f),
					hmdValid = false,
					bodyRots9 = bodyRots,
					bodyAccs9 = bodyAccs,
					bodyAgesMs9 = bodyAges,
					bodyValid9 = bodyValid,
					is6T = false,
				)
			}
			assertEquals(accBeforeOutage, mgr.onlineMounting.acceptedSec, 1e-6, "Brief HMD outage must not advance acceptedSec")
			for (off in mgr.onlineMounting.offsetsDeg) {
				assertTrue(off.isFinite() && abs(off) <= 45f, "Brief HMD outage must keep offsets clean, got $off")
			}

			// Also start continuous mounting capture cleanly, then PAUSE tracking
			mgr.handleMountingAction("start")
			val tBeforePauseNs = nowNs
			repeat(60) {
				nowNs += dtNs
				skel.updatePose(nowNs)
			}
			assertTrue(mgr.mounting.isActive)
			val ring5Pre = mgr.autoHeading.getRing5CountForTest()
			val ahAppPre = mgr.autoHeading.getAppliedYawDegCopy()
			val tAccumPre = mgr.trackerPositionEstimator.tAccumS
			val nUpdPre = mgr.trackerPositionEstimator.nUpdates
			val omAccPre = mgr.onlineMounting.acceptedSec
			val omOffPre = mgr.onlineMounting.offsetsDeg.copyOf()
			val mntCntPre = mgr.mounting.bufferedFrameCount
			val clockPre = mgr.autoHeading.getMonotonicClockSForTest()

			skel.setPauseTracking(true, "junit")
			assertTrue(mgr.autoHeading.pausedForTracking)
			repeat(40) {
				nowNs += dtNs
				headT.position = Vector3(5f, 0.5f, 5f)
				headT.setRotation(yawQ(110.0))
				for (t in tMap.values) {
					if (!t.isHmd) {
						t.setRotation(pitchQ(70.0))
						t.setAcceleration(Vector3(15f, -8f, 12f))
					}
				}
				skel.updatePose(nowNs)
				mgr.autoHeading.runInferenceCycleOnce()
				mgr.trackerPositionEstimator.updateFromSkeleton(skel, nowNs)
				mgr.onlineMounting.ingestFromSkeleton(skel, nowNs)
				mgr.mounting.tickFromSkeleton(skel, nowNs)
			}

			assertEquals(ring5Pre, mgr.autoHeading.getRing5CountForTest(), "AutoHeading ring5 must stay frozen while paused")
			assertEquals(clockPre, mgr.autoHeading.getMonotonicClockSForTest(), 1e-9, "AutoHeading monotonic clock must freeze while paused")
			for (k in 0 until 9) {
				assertEquals(ahAppPre[k], mgr.autoHeading.getAppliedYawDegCopy()[k], 1e-6, "AutoHeading yaw[$k] drifted while paused")
			}
			assertEquals(tAccumPre, mgr.trackerPositionEstimator.tAccumS, 1e-9, "Strap tAccumS must freeze while paused")
			assertEquals(nUpdPre, mgr.trackerPositionEstimator.nUpdates, "Strap nUpdates must freeze while paused")
			assertEquals(omAccPre, mgr.onlineMounting.acceptedSec, 1e-9, "OnlineMounting acceptedSec must freeze while paused")
			for (k in 0 until 7) {
				assertEquals(omOffPre[k], mgr.onlineMounting.offsetsDeg[k], 1e-6f, "OnlineMounting mHat[$k] mutated while paused")
			}
			assertEquals(mntCntPre, mgr.mounting.bufferedFrameCount, "ContinuousMounting frame buffer must freeze while paused")
			assertEquals(0, mgr.highDisturbanceFilter.latestDampedCount)
			mgr.mounting.cancel()

			// Unpause after brief (< 0.15 s) pose recovery: verify rings flushed cleanly and estimation resumes
			headT.position = Vector3(0f, 1.65f, 0f)
			headT.setRotation(Quaternion.IDENTITY)
			for (t in tMap.values) {
				if (!t.isHmd) {
					t.setRotation(Quaternion.IDENTITY)
					t.setAcceleration(Vector3.NULL)
				}
			}
			skel.setPauseTracking(false, "junit")
			assertFalse(mgr.autoHeading.pausedForTracking)
			assertEquals(0, mgr.autoHeading.getRing5CountForTest(), "Unpause must flush AutoHeading pre-pause ring5")
			nowNs += 5_000_000L // < 0.15 s pause gap!
			skel.updatePose(nowNs)
			// Even across < 0.15 s pause, strap SVF4 warmup resets cleanly (svfValid == false immediately on 1st unpaused frame)
			assertFalse(mgr.trackerPositionEstimator.svfValid, "Brief < 0.15 s pause must flush strap SVF4 warmup cleanly")
			assertEquals(0, mgr.highDisturbanceFilter.latestDampedCount)
			assertTrue(tBeforePauseNs < nowNs)
		} finally {
			mgr.shutdown()
		}
	}
}

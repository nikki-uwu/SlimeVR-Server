package dev.slimevr.unit

import com.sun.management.ThreadMXBean
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.AnalyticalSmoothSpine
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator
import dev.slimevr.tracking.processor.ik.FrontEndSignalBus
import dev.slimevr.tracking.processor.ik.HmdRecenterGuard
import dev.slimevr.tracking.processor.ik.IkHeadingConfigManager
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineMountingEstimator
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.PostureAndStandingState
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
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.lang.management.ManagementFactory
import java.nio.file.Path
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin

class Round2AuditFixesTest {

	companion object {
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
		assertEquals(
			5,
			strap6Reload.mergeWarmStartPerEdgeGuarded(reloaded.savedStrapOffsets.mapValues { it.value.toDoubleArray() }),
			"6-tracker mergeWarmStartPerEdgeGuarded must succeed",
		)
		strap6Reload.onMountingOrFullReset()
		assertEquals(5, strap6Reload.nGreenEdges(), "All 5 active 6-tracker edges must start GREEN pending verification")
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
			mapShort.values.stampPackets(ns)
			skelShort.updatePose(ns)
			spineShort.update(ns)
			ns += 20_000_000L
		}
		val standingGain = spineShort.floorTransitionGain
		assertTrue(standingGain > 0.95f, "Standing gain should be ~1.0, got $standingGain")

		// Drop HMD by 0.50 m (1.45 -> 0.95 m; < old 0.55 m threshold, > new 0.4785 m scaled threshold!) with bent knees
		// Reset HmdRecenterGuard across the synthetic instantaneous 0.50 m test teleport so isStabilizing does not hold spine inactive.
		skelShort.ikHeadingManager.hmdRecenterGuard.reset()
		headShort.position = Vector3(0f, 0.95f, 0f)
		mapShort[TrackerPosition.LEFT_UPPER_LEG]!!.setRotation(pitchQ(-70.0))
		mapShort[TrackerPosition.RIGHT_UPPER_LEG]!!.setRotation(pitchQ(-70.0))
		mapShort[TrackerPosition.LEFT_LOWER_LEG]!!.setRotation(pitchQ(30.0))
		mapShort[TrackerPosition.RIGHT_LOWER_LEG]!!.setRotation(pitchQ(30.0))
		for (i in 0 until 40) {
			mapShort.values.stampPackets(ns)
			skelShort.updatePose(ns)
			spineShort.update(ns)
			ns += 20_000_000L
		}
		assertTrue(
			spineShort.floorTransitionGain < 0.40f,
			"Short 1.45 m user dropping 0.50 m must engage floor damper (gain < 0.40), got ${spineShort.floorTransitionGain}",
		)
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

			// Brief < 0.25 s HMD outage fed directly to OnlineMountingEstimator via bus: must not inject (0, 0, 0) spike
			val rAdjOutage = DoubleArray(81) { idx ->
				val m = idx % 9
				if (m == 0 || m == 4 || m == 8) 1.0 else 0.0
			}
			val aWorldOutage = DoubleArray(27)
			val agesOutage = DoubleArray(9) { 5.0 }
			val accBeforeOutage = mgr.onlineMounting.acceptedSec
			repeat(3) {
				// 60 ms (< 0.25 s DT_GAP_RESET_S)
				nowNs += dtNs
				mgr.frontEndBus.stepDirect(
					dt = 0.02,
					aWorld9x3 = aWorldOutage,
					rAdj9x9 = rAdjOutage,
					pHmd3 = doubleArrayOf(0.0, 0.0, 0.0),
					qHmd4 = doubleArrayOf(0.0, 0.0, 0.0, 1.0),
					hmdFreshIn = false,
					ageMs9 = agesOutage,
					hmdAgeMsIn = 1e9,
				)
				mgr.onlineMounting.stepFromBus(nowNs, mgr.frontEndBus, mgr.postureState)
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
			mgr.autoHeading.refreshSnapshot()
			val bufFillPre = mgr.autoHeading.lastSnapshot.bufferFillSec
			val ahAppPre = DoubleArray(9)
			mgr.autoHeading.getAppliedYawDegCopy(ahAppPre)
			val tAccumPre = mgr.trackerPositionEstimator.tAccumS
			val nUpdPre = mgr.trackerPositionEstimator.nUpdates
			val omAccPre = mgr.onlineMounting.acceptedSec
			val omOffPre = mgr.onlineMounting.offsetsDeg.copyOf()
			val mntCntPre = mgr.mounting.bufferedFrameCount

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
				mgr.autoHeading.runFastObserverCycleOnce(true)
				mgr.frontEndBus.updateFromSkeleton(skel, nowNs)
				mgr.postureState.updateFromSkeleton(skel, nowNs, mgr.frontEndBus)
				mgr.trackerPositionEstimator.updateFromSkeleton(skel, nowNs, mgr.frontEndBus, mgr.postureState)
				mgr.mounting.tickFromSkeleton(skel, nowNs)
			}

			mgr.autoHeading.refreshSnapshot()
			assertEquals(bufFillPre, mgr.autoHeading.lastSnapshot.bufferFillSec, 1e-9, "HeadingActuator ring must stay frozen while paused")
			val ahAppAfter = DoubleArray(9)
			mgr.autoHeading.getAppliedYawDegCopy(ahAppAfter)
			for (k in 0 until 9) {
				assertEquals(ahAppPre[k], ahAppAfter[k], 1e-6, "HeadingActuator yaw[$k] drifted while paused")
			}
			assertEquals(tAccumPre, mgr.trackerPositionEstimator.tAccumS, 1e-9, "Strap tAccumS must freeze while paused")
			assertEquals(nUpdPre, mgr.trackerPositionEstimator.nUpdates, "Strap nUpdates must freeze while paused")
			assertEquals(omAccPre, mgr.onlineMounting.acceptedSec, 1e-9, "OnlineMounting acceptedSec must freeze while paused")
			for (k in 0 until 7) {
				assertEquals(omOffPre[k], mgr.onlineMounting.offsetsDeg[k], 1e-6f, "OnlineMounting mHat[$k] mutated while paused")
			}
			assertEquals(mntCntPre, mgr.mounting.bufferedFrameCount, "ContinuousMounting frame buffer must freeze while paused")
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
			mgr.autoHeading.refreshSnapshot()
			assertEquals(0.0, mgr.autoHeading.lastSnapshot.bufferFillSec, 1e-9, "Unpause must flush HeadingActuator pre-pause ring")
			nowNs += 5_000_000L // < 0.15 s pause gap!
			skel.updatePose(nowNs)
			// Even across < 0.15 s pause, FrontEndSignalBus SVF4 warmup resets cleanly (hmdSvfUsable == false immediately on 1st unpaused frame)
			assertFalse(mgr.frontEndBus.hmdSvfUsable, "Brief < 0.15 s pause must flush SVF4 warmup cleanly")
			assertTrue(tBeforePauseNs < nowNs)
		} finally {
			mgr.shutdown()
		}
	}

	@Test
	fun testTrackA_CyclicJacobiSymmetricParityAndZeroSteadyAlloc() {
		// Indefinite symmetric 6x6 test matrix (similar to BCLS G - B Gram difference)
		val aIndef = doubleArrayOf(
			12.5, -2.3, 0.7, 1.4, -0.9, 3.1,
			-2.3, -4.2, 1.8, -0.5, 2.2, -1.1,
			0.7, 1.8, 7.9, 2.6, -1.7, 0.4,
			1.4, -0.5, 2.6, -1.5, 0.8, -2.9,
			-0.9, 2.2, -1.7, 0.8, 5.3, 1.6,
			3.1, -1.1, 0.4, -2.9, 1.6, 0.2,
		)
		// Symmetric 6x6 matrix with repeated eigenvalues
		val aRep = doubleArrayOf(
			4.0, 0.0, 0.0, 1.0, 0.0, 0.0,
			0.0, 4.0, 0.0, 0.0, 1.0, 0.0,
			0.0, 0.0, 4.0, 0.0, 0.0, 1.0,
			1.0, 0.0, 0.0, 4.0, 0.0, 0.0,
			0.0, 1.0, 0.0, 0.0, 4.0, 0.0,
			0.0, 0.0, 1.0, 0.0, 0.0, 4.0,
		)
		val eigs = DoubleArray(6)
		val workA = DoubleArray(36)
		val vFlat = DoubleArray(36)

		for (ascending in listOf(true, false)) {
			for (mat in listOf(aIndef, aRep)) {
				val ok = IkMath.cyclicJacobiSymmetric(6, mat, 0, eigs, workA, vFlat, ascending)
				assertTrue(ok, "cyclicJacobiSymmetric must succeed on clean symmetric 6x6")
				for (i in 0 until 5) {
					if (ascending) {
						assertTrue(eigs[i] <= eigs[i + 1] + 1e-12, "Expected ascending eigenvalues")
					} else {
						assertTrue(eigs[i] >= eigs[i + 1] - 1e-12, "Expected descending eigenvalues")
					}
				}
				// Verify V^T * V = I and V * diag(eigs) * V^T = A to < 1e-12
				var maxOrthoErr = 0.0
				var maxReconErr = 0.0
				for (r in 0 until 6) {
					for (c in 0 until 6) {
						var ortho = 0.0
						var recon = 0.0
						for (k in 0 until 6) {
							ortho += vFlat[k * 6 + r] * vFlat[k * 6 + c]
							recon += vFlat[r * 6 + k] * eigs[k] * vFlat[c * 6 + k]
						}
						maxOrthoErr = max(maxOrthoErr, abs(ortho - if (r == c) 1.0 else 0.0))
						maxReconErr = max(maxReconErr, abs(recon - mat[r * 6 + c]))
					}
				}
				assertTrue(maxOrthoErr < 1e-12, "Eigenvector orthogonality error $maxOrthoErr >= 1e-12")
				assertTrue(maxReconErr < 1e-12, "Spectral reconstruction error $maxReconErr >= 1e-12")
			}
		}

		// Non-finite input guard must return false and reset outputs cleanly
		val aBad = aIndef.copyOf()
		aBad[7] = Double.NaN
		assertFalse(IkMath.cyclicJacobiSymmetric(6, aBad, 0, eigs, workA, vFlat, true))
		for (i in 0 until 6) assertEquals(0.0, eigs[i], 0.0)

		// Steady-state 0 B allocation verification
		val tmx = ManagementFactory.getThreadMXBean() as? ThreadMXBean
		if (tmx != null && tmx.isThreadAllocatedMemorySupported) {
			val tid = Thread.currentThread().id
			repeat(200) {
				IkMath.cyclicJacobiSymmetric(6, aIndef, 0, eigs, workA, vFlat, true)
			}
			val b0 = tmx.getThreadAllocatedBytes(tid)
			repeat(200) {
				IkMath.cyclicJacobiSymmetric(6, aIndef, 0, eigs, workA, vFlat, true)
			}
			val b1 = tmx.getThreadAllocatedBytes(tid)
			assertEquals(0L, b1 - b0, "cyclicJacobiSymmetric must allocate 0 B steady-state, got ${b1 - b0} B")
		}
	}

	@Test
	fun testTrackA_ProjectToSo3InPlaceParityAndZeroSteadyAlloc() {
		val workMtM = DoubleArray(9)
		val workA = DoubleArray(9)
		val workV = DoubleArray(9)
		val workEigs = DoubleArray(3)
		val out9 = DoubleArray(9)

		val cases = listOf(
			// Clean tilted rotation + slight noise
			doubleArrayOf(
				0.84, -0.31, 0.49,
				0.42, 0.91, -0.15,
				-0.37, 0.34, 0.89,
			),
			// Reflection matrix (det < 0): must flip smallest singular value to enforce det = +1
			doubleArrayOf(
				-0.78, 0.45, -0.22,
				0.52, 0.81, 0.31,
				0.19, -0.35, 0.92,
			),
			// Near-diagonal scaled matrix
			doubleArrayOf(
				1.05, 0.02, -0.01,
				-0.015, 0.97, 0.03,
				0.02, -0.025, 1.03,
			),
		)

		for (m in cases) {
			val ref = IkMath.projectToSo3(m)
			val ok = IkMath.projectToSo3InPlace(m, 0, out9, 0, workMtM, workA, workV, workEigs)
			assertTrue(ok, "projectToSo3InPlace must succeed on full-rank 3x3 matrix")
			var maxDiff = 0.0
			for (i in 0 until 9) {
				maxDiff = max(maxDiff, abs(out9[i] - ref[i]))
			}
			assertTrue(maxDiff < 1e-12, "projectToSo3InPlace vs projectToSo3 diff $maxDiff >= 1e-12")
			val det = out9[0] *
				(out9[4] * out9[8] - out9[5] * out9[7]) -
				out9[1] *
				(out9[3] * out9[8] - out9[5] * out9[6]) +
				out9[2] *
				(out9[3] * out9[7] - out9[4] * out9[6])
			assertEquals(1.0, det, 1e-12, "Projected matrix must have det = +1")

			// Verify in-place aliasing (m9 === out9, mOff == outOff)
			val aliased = m.copyOf()
			assertTrue(IkMath.projectToSo3InPlace(aliased, 0, aliased, 0, workMtM, workA, workV, workEigs))
			for (i in 0 until 9) {
				assertEquals(out9[i], aliased[i], 1e-12, "Aliased in-place output mismatch at [$i]")
			}
		}

		// Non-finite guard must return false and write identity
		val bad = cases[0].copyOf()
		bad[4] = Double.POSITIVE_INFINITY
		assertFalse(IkMath.projectToSo3InPlace(bad, 0, out9, 0, workMtM, workA, workV, workEigs))
		for (i in 0 until 9) {
			assertEquals(if (i == 0 || i == 4 || i == 8) 1.0 else 0.0, out9[i], 0.0)
		}

		// Steady-state 0 B allocation verification
		val tmx = ManagementFactory.getThreadMXBean() as? ThreadMXBean
		if (tmx != null && tmx.isThreadAllocatedMemorySupported) {
			val tid = Thread.currentThread().id
			val src = cases[1]
			repeat(200) {
				IkMath.projectToSo3InPlace(src, 0, out9, 0, workMtM, workA, workV, workEigs)
			}
			val b0 = tmx.getThreadAllocatedBytes(tid)
			repeat(200) {
				IkMath.projectToSo3InPlace(src, 0, out9, 0, workMtM, workA, workV, workEigs)
			}
			val b1 = tmx.getThreadAllocatedBytes(tid)
			assertEquals(0L, b1 - b0, "projectToSo3InPlace must allocate 0 B steady-state, got ${b1 - b0} B")
		}
	}

	@Test
	fun testTrackA_SpineDidModifyBonesA4ParityAndPrimitiveExtendedRecompute() {
		val (skel, headT, tMap) = makeFull9Skeleton()
		val mgr = skel.ikHeadingManager
		try {
			mgr.updateConfigPatch(
				autoHeadingEnabled = false,
				strapAdaptationEnabled = false,
				rigidSpineIkEnabled = true,
				onlineMountingEnabled = false,
			)
			val dtNs = 5_000_000L // 200 Hz
			var nowNs = 5_000_000_000L
			headT.position = Vector3(0f, 1.65f, 0f)
			headT.setRotation(Quaternion.IDENTITY)
			skel.resetTrackersFull("junit")

			// Upright idle ticks: AnalyticalSmoothSpine fast-exits -> didModifyBonesLastTick == false
			repeat(25) {
				nowNs += dtNs
				skel.updatePose(nowNs)
			}
			assertFalse(skel.analyticalSpine.didModifyBonesLastTick, "Upright idle pose must report didModifyBonesLastTick = false")
			assertFalse(mgr.didSpineIkModifyBones(), "IkHeadingManager.didSpineIkModifyBones must match analyticalSpine")

			// A4 parity: a redundant 2nd headBone.updateWithConstraints(false) must leave every bone position unchanged
			val prePos = skel.allHumanBones.map { it.getTailPosition() }
			val preLen = skel.allHumanBones.map { it.length }
			skel.headBone.updateWithConstraints(false)
			for (i in skel.allHumanBones.indices) {
				val b = skel.allHumanBones[i]
				val pAfter = b.getTailPosition()
				val dp = (pAfter - prePos[i]).len()
				assertTrue(dp < 1e-6f, "A4 upright skip changed ${b.boneType} tail pos by $dp m")
				assertEquals(preLen[i], b.length, 1e-6f, "0.000000 mm bone stretch violated on ${b.boneType}")
			}

			// Forward torso bend: AnalyticalSmoothSpine mutates spine bones -> didModifyBonesLastTick == true, 0.000000 mm stretch
			headT.position = Vector3(0f, 1.28f, -0.35f)
			headT.setRotation(pitchQ(35.0))
			tMap[TrackerPosition.HIP]?.setRotation(pitchQ(28.0))
			tMap[TrackerPosition.WAIST]?.setRotation(pitchQ(42.0))
			tMap[TrackerPosition.CHEST]?.setRotation(pitchQ(55.0))
			repeat(40) {
				nowNs += dtNs
				skel.updatePose(nowNs)
			}
			assertTrue(skel.analyticalSpine.didModifyBonesLastTick, "Bent pose must report didModifyBonesLastTick = true")
			assertTrue(mgr.didSpineIkModifyBones(), "IkHeadingManager.didSpineIkModifyBones must report true when bent")
			for (i in skel.allHumanBones.indices) {
				val b = skel.allHumanBones[i]
				assertEquals(preLen[i], b.length, 1e-6f, "0.000000 mm bone stretch violated during bend on ${b.boneType}")
			}

			// Reset clears didModifyBonesLastTick
			skel.analyticalSpine.reset()
			assertFalse(skel.analyticalSpine.didModifyBonesLastTick, "reset() must clear didModifyBonesLastTick")

			// A3 parity: recomputeExtendedModelsPostAutoHeadingPrimitive vs recomputeExtendedModelsPostAutoHeading
			tMap[TrackerPosition.HIP]?.setRotation(yawQ(10.0) * pitchQ(8.0))
			tMap[TrackerPosition.WAIST]?.setRotation(yawQ(12.0) * pitchQ(10.0))
			tMap[TrackerPosition.CHEST]?.setRotation(yawQ(15.0) * pitchQ(12.0))
			tMap[TrackerPosition.LEFT_UPPER_LEG]?.setRotation(yawQ(-18.0) * pitchQ(25.0))
			tMap[TrackerPosition.RIGHT_UPPER_LEG]?.setRotation(yawQ(14.0) * pitchQ(20.0))
			tMap[TrackerPosition.LEFT_LOWER_LEG]?.setRotation(yawQ(-8.0) * pitchQ(-30.0))
			tMap[TrackerPosition.RIGHT_LOWER_LEG]?.setRotation(yawQ(22.0) * pitchQ(-25.0))
			nowNs += dtNs
			skel.updatePose(nowNs)

			val yawsDeg = doubleArrayOf(5.0, -7.0, 9.0, -12.0, 14.0, -16.0, 18.0)
			val yawQuats = Array(7) { i -> yawQ(yawsDeg[i]) }
			val yawW7 = FloatArray(7) { i -> yawQuats[i].w }
			val yawY7 = FloatArray(7) { i -> yawQuats[i].y }

			skel.recomputeExtendedModelsPostAutoHeading(
				qHipYaw = yawQuats[0],
				qWaistYaw = yawQuats[1],
				qChestYaw = yawQuats[2],
				qLeftThighYaw = yawQuats[3],
				qRightThighYaw = yawQuats[4],
				qLeftShinYaw = yawQuats[5],
				qRightShinYaw = yawQuats[6],
			)
			val refLUpper = skel.leftUpperLegBone.getLocalRotation()
			val refLKnee = skel.leftKneeTrackerBone.getLocalRotation()
			val refRUpper = skel.rightUpperLegBone.getLocalRotation()
			val refRKnee = skel.rightKneeTrackerBone.getLocalRotation()

			// Reset transforms and run primitive path
			skel.updatePose(nowNs + dtNs)
			skel.recomputeExtendedModelsPostAutoHeadingPrimitive(
				useAhYaw = true,
				yawW7 = yawW7,
				yawY7 = yawY7,
			)
			assertTrue(IkMath.quatAngleDeg(refLUpper, skel.leftUpperLegBone.getLocalRotation()) < 1e-4)
			assertTrue(IkMath.quatAngleDeg(refLKnee, skel.leftKneeTrackerBone.getLocalRotation()) < 1e-4)
			assertTrue(IkMath.quatAngleDeg(refRUpper, skel.rightUpperLegBone.getLocalRotation()) < 1e-4)
			assertTrue(IkMath.quatAngleDeg(refRKnee, skel.rightKneeTrackerBone.getLocalRotation()) < 1e-4)
		} finally {
			mgr.shutdown()
		}
	}
}

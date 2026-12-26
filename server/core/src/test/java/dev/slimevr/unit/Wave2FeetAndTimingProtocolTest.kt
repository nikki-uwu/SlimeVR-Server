package dev.slimevr.unit

import com.sun.management.ThreadMXBean
import dev.slimevr.VRServer
import dev.slimevr.config.ConfigManager
import dev.slimevr.config.MountingMethods
import dev.slimevr.math.Angle
import dev.slimevr.tracking.processor.ik.BgSamples
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator
import dev.slimevr.tracking.processor.ik.FirstTimeSetupCalibrator
import dev.slimevr.tracking.processor.ik.FrontEndSignalBus
import dev.slimevr.tracking.processor.ik.HMD
import dev.slimevr.tracking.processor.ik.HmdRecenterGuard
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.LiveSwapMonitor
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.PostureAndStandingState
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.processor.stayaligned.StayAligned
import dev.slimevr.tracking.processor.stayaligned.adjust.TrackerYaw
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import dev.slimevr.tracking.trackers.udp.IMUType
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotEquals
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.lang.management.ManagementFactory
import java.nio.file.Path
import java.util.Timer
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin

/**
 * Wave 2 regression suite (Pillars 3-5):
 *  3. 8T (6T + 2 feet) mounting alignment, per-slot StayAligned, and Auto-ID / LiveSwap / FirstTimeSetup.
 *  4. Fast server rate (500 Hz) BgRef hmdFrozenAccumS and HmdRecenterGuard anchor preservation.
 *  5. 50 Hz trackers, heartbeat no-spoof contract, and single powered-off/disconnected slot isolation.
 */
class Wave2FeetAndTimingProtocolTest : Wave2ProtocolTestBase() {

	// =========================================================================
	// Pillar 3: 8T (6T + 2 Feet) Alignment, Per-Slot StayAligned, Auto-ID / FTS
	// =========================================================================

	@Test
	fun pillar3_continuousMountingApplyOutcome_8TFeetAlignmentPreservesMountAndSkipsOptical(@TempDir tmpDir: Path) {
		val head = makeHmd(40).apply { setRotation(yawQuatDeg(35.0)) }
		val coreImus = CORE_6T_POSITIONS.mapIndexed { idx, pos ->
			makePhysicalImu(id = 41 + idx, pos = pos, imuType = IMUType.BNO085).apply {
				setRotation(yawQuatDeg(35.0))
				resetsHandler.resetFull(yawQuatDeg(35.0))
			}
		}
		// Unmounted physical LEFT_FOOT (needReset = true, hasResetApplied = false)
		val leftFoot = makePhysicalImu(
			id = 47,
			pos = TrackerPosition.LEFT_FOOT,
			imuType = IMUType.BNO085,
			needResetInit = true,
		).apply {
			setRotation(eulerYzxDeg(pitchDeg = 22.0, yawDeg = -75.0, rollDeg = 14.0))
		}
		// Already-reset physical RIGHT_FOOT with custom mountRotFix (90 deg) and drifted yaw (+70 deg)
		val rightFoot = makePhysicalImu(
			id = 48,
			pos = TrackerPosition.RIGHT_FOOT,
			imuType = IMUType.BNO085,
			needResetInit = false,
		).apply {
			val customMount = yawQuatDeg(90.0)
			resetsHandler.trySetMountingReset(customMount)
			setRotation(yawQuatDeg(70.0))
			resetsHandler.resetFull(yawQuatDeg(70.0))
			// Restore custom mountRotFix after full reset to simulate previously calibrated foot mounting
			resetsHandler.trySetMountingReset(customMount)
		}
		val rightMountBefore = rightFoot.resetsHandler.mountRotFix

		val cm = ConfigManager(tmpDir.resolve("vrconfig_pillar3_mount_test.yml").toString()).apply {
			loadConfig()
			vrConfig.vrcOSC.enabled = false
			vrConfig.vmc.enabled = false
			vrConfig.oscRouter.enabled = false
		}
		val server = VRServer(configManager = cm)
		try {
			val skel = server.humanPoseManager.skeleton
			skel.setTrackersFromList(listOf(head) + coreImus + listOf(leftFoot, rightFoot))
			assertNotNull(skel.humanPoseManager.server, "Test skeleton must be backed by VRServer")
			server.trackingChecklistManager.resetMountingCompleted = false
			server.trackingChecklistManager.feetResetMountingCompleted = false

			// Build confident 6T SolveOutcome with refStand at a DIFFERENT yaw (-40 deg)
			// to verify feet align to CURRENT upright shin yaw (+35 deg), NOT stale refStand!
			val qStand9 = Array(ContinuousMountingCalibrator.NUM_TRACKERS) { Quaternion.IDENTITY }
			val phi9 = DoubleArray(ContinuousMountingCalibrator.NUM_TRACKERS)
			val peak9 = DoubleArray(ContinuousMountingCalibrator.NUM_TRACKERS) { 50.0 }
			val plan9 = DoubleArray(ContinuousMountingCalibrator.NUM_TRACKERS) { 30.0 }
			val conf9 = BooleanArray(ContinuousMountingCalibrator.NUM_TRACKERS) { idx ->
				idx in intArrayOf(0, 2, 3, 4, 5, 6)
			}
			val conn9 = conf9.copyOf()
			// Set standing raw quats so shins after apply remain upright at +35 deg yaw
			val currentShinRaw = yawQuatDeg(35.0)
			for (k in intArrayOf(0, 2, 3, 4, 5, 6)) {
				qStand9[k] = yawQuatDeg(-40.0)
			}
			// Keep shins facing +35 deg yaw relative to refStand (-40 deg): raw rotation = +35 deg
			coreImus.forEach { it.setRotation(currentShinRaw) }
			val outcome = ContinuousMountingCalibrator.SolveOutcome(
				valid = true,
				standLocked = true,
				qRawStand = qStand9,
				hmdYawStandRad = -40.0 * DEG_TO_RAD,
				phiRad = phi9,
				peakTiltDeg = peak9,
				planarity = plan9,
				confident = conf9,
				connected = conn9,
				walkFwdSamples = 0,
				result = ContinuousMountingCalibrator.MountingResult(6, 6, emptyList(), "ok"),
			)

			val applied = ContinuousMountingCalibrator.applyOutcomeToSkeleton(
				outcome = outcome,
				skeleton = skel,
			)
			assertEquals(6, applied, "All 6 core IMUs must be applied")
			assertTrue(
				server.trackingChecklistManager.resetMountingCompleted,
				"Applying continuous mounting must mark resetMountingCompleted = true on VRServer",
			)
			assertFalse(
				server.trackingChecklistManager.feetResetMountingCompleted,
				"Applying continuous mounting must NEVER set feetResetMountingCompleted = true on VRServer",
			)
			assertEquals(
				MountingMethods.AUTOMATIC,
				server.configManager.vrConfig.resetsConfig.lastMountingMethod,
				"Applying continuous mounting must persist MountingMethods.AUTOMATIC",
			)

			// Unmounted LEFT_FOOT received resetFull aligned to upright shin yaw (+35 deg)
			val expectedLShinYaw = yawOfDeg(coreImus[4].getPhysicsRotation())
			val expectedRShinYaw = yawOfDeg(coreImus[5].getPhysicsRotation())
			assertFalse(leftFoot.needReset, "Unmounted physical LEFT_FOOT must clear needReset via resetFull")
			assertTrue(leftFoot.resetsHandler.hasResetApplied, "Unmounted physical LEFT_FOOT must mark hasResetApplied")
			val lFootRot = leftFoot.getPhysicsRotation()
			assertTrue(
				lFootRot.sandwich(Vector3.POS_Y).y > 0.98f,
				"Unmounted physical LEFT_FOOT must be leveled upright by resetFull",
			)
			assertTrue(
				abs(wrapDeg(yawOfDeg(lFootRot) - expectedLShinYaw)) < 2.0,
				"LEFT_FOOT yaw (${yawOfDeg(lFootRot)}) must align to upright left shin yaw ($expectedLShinYaw)",
			)

			// Already-reset RIGHT_FOOT received resetYaw preserving existing mountRotFix
			assertTrue(
				quatAngleDeg(rightFoot.resetsHandler.mountRotFix, rightMountBefore) < 1e-4,
				"Already-reset RIGHT_FOOT must preserve existing mountRotFix bit-for-bit",
			)
			val rFootRot = rightFoot.getPhysicsRotation()
			assertTrue(
				abs(wrapDeg(yawOfDeg(rFootRot) - expectedRShinYaw)) < 2.0,
				"RIGHT_FOOT yaw (${yawOfDeg(rFootRot)}) must align to upright right shin yaw ($expectedRShinYaw)",
			)

			// Optical 6-DoF foot must be skipped cleanly without any reset or mount mutation
			val opticalFoot = makeOptical6Dof(
				id = 49,
				pos = TrackerPosition.LEFT_FOOT,
				name = "vive_left_foot",
				allowReset = true,
				allowMounting = true,
				needResetInit = true,
			).apply {
				setRotation(eulerYzxDeg(pitchDeg = 15.0, yawDeg = -110.0, rollDeg = 10.0))
			}
			val optHeadingBefore = opticalFoot.resetsHandler.getWorldHeadingFix()
			val optMountBefore = opticalFoot.resetsHandler.mountRotFix
			val skelOpt = makeSkeleton(listOf(head) + coreImus + listOf(opticalFoot))
			ContinuousMountingCalibrator.applyOutcomeToSkeleton(
				outcome = outcome,
				skeleton = skelOpt,
			)
			assertTrue(opticalFoot.needReset, "Optical 6-DoF foot needReset must remain untouched")
			assertFalse(opticalFoot.resetsHandler.hasResetApplied, "Optical 6-DoF foot must not be reset")
			assertTrue(quatAngleDeg(opticalFoot.resetsHandler.getWorldHeadingFix(), optHeadingBefore) < 1e-5)
			assertTrue(quatAngleDeg(opticalFoot.resetsHandler.mountRotFix, optMountBefore) < 1e-5)
		} finally {
			server.humanPoseManager.skeleton.ikHeadingManager.shutdown()
			try {
				val timerF = VRServer::class.java.getDeclaredField("timer")
				timerF.isAccessible = true
				(timerF.get(server) as? Timer)?.cancel()
			} catch (_: Exception) {
			}
			val instF = VRServer::class.java.getDeclaredField("instance")
			instF.isAccessible = true
			instF.set(null, null)
		}
	}

	@Test
	fun pillar3_applyOutcomeToSkeleton_unlocksServerGuardsAndTracksFootMounting(@TempDir tmpDir: Path) {
		val head = makeHmd(140).apply { setRotation(Quaternion.IDENTITY) }
		val coreImus = CORE_6T_POSITIONS.mapIndexed { idx, pos ->
			makePhysicalImu(id = 141 + idx, pos = pos, imuType = IMUType.BNO085).apply {
				setRotation(Quaternion.IDENTITY)
			}
		}
		val leftFoot = makePhysicalImu(
			id = 147,
			pos = TrackerPosition.LEFT_FOOT,
			imuType = IMUType.BNO085,
			needResetInit = true,
		).apply { setRotation(Quaternion.IDENTITY) }
		val rightFoot = makePhysicalImu(
			id = 148,
			pos = TrackerPosition.RIGHT_FOOT,
			imuType = IMUType.BNO085,
			needResetInit = true,
		).apply { setRotation(Quaternion.IDENTITY) }
		val opticalFoot = makeOptical6Dof(
			id = 149,
			pos = TrackerPosition.LEFT_FOOT,
			name = "vive_left_foot_guard_test",
			allowReset = true,
			allowMounting = true,
			needResetInit = true,
		).apply { setRotation(Quaternion.IDENTITY) }

		fun makeOutcome(confidentSlots: IntArray): ContinuousMountingCalibrator.SolveOutcome {
			val conf = BooleanArray(ContinuousMountingCalibrator.MAX_SLOTS) { it in confidentSlots }
			return ContinuousMountingCalibrator.SolveOutcome(
				valid = true,
				standLocked = true,
				qRawStand = Array(ContinuousMountingCalibrator.MAX_SLOTS) { Quaternion.IDENTITY },
				hmdYawStandRad = 0.0,
				phiRad = DoubleArray(ContinuousMountingCalibrator.MAX_SLOTS),
				peakTiltDeg = DoubleArray(ContinuousMountingCalibrator.MAX_SLOTS) { 50.0 },
				planarity = DoubleArray(ContinuousMountingCalibrator.MAX_SLOTS) { 30.0 },
				confident = conf,
				connected = conf.copyOf(),
				walkFwdSamples = 0,
				result = ContinuousMountingCalibrator.MountingResult(
					confidentSlots.size,
					confidentSlots.size,
					emptyList(),
					"ok",
				),
			)
		}

		fun resetServerGuardFlags(server: VRServer) {
			server.serverGuards.canDoYawReset = false
			server.serverGuards.canDoMounting = false
			server.trackingChecklistManager.resetMountingCompleted = false
			server.trackingChecklistManager.feetResetMountingCompleted = false
		}

		val cm = ConfigManager(tmpDir.resolve("vrconfig_server_guards_test.yml").toString()).apply {
			loadConfig()
			vrConfig.vrcOSC.enabled = false
			vrConfig.vmc.enabled = false
			vrConfig.oscRouter.enabled = false
		}
		val server = VRServer(configManager = cm)
		try {
			val skel = server.humanPoseManager.skeleton
			assertNotNull(skel.humanPoseManager.server, "Test skeleton must be backed by VRServer")

			// 1. mounted == 0 early return must NOT unlock ServerGuards or checklist flags
			skel.setTrackersFromList(listOf(head) + coreImus)
			resetServerGuardFlags(server)
			assertEquals(
				0,
				ContinuousMountingCalibrator.applyOutcomeToSkeleton(makeOutcome(intArrayOf()), skel),
			)
			assertFalse(server.serverGuards.canDoYawReset, "mounted == 0 must NOT unlock canDoYawReset")
			assertFalse(server.serverGuards.canDoMounting, "mounted == 0 must NOT unlock canDoMounting")
			assertFalse(server.trackingChecklistManager.resetMountingCompleted)
			assertFalse(server.trackingChecklistManager.feetResetMountingCompleted)

			// 2. Body IMUs only (no feet): unlocks ServerGuards & resetMountingCompleted, leaves feetResetMountingCompleted false
			resetServerGuardFlags(server)
			assertEquals(
				6,
				ContinuousMountingCalibrator.applyOutcomeToSkeleton(
					makeOutcome(intArrayOf(0, 2, 3, 4, 5, 6)),
					skel,
				),
			)
			assertTrue(server.serverGuards.canDoYawReset, "Body Auto-Mount must unlock canDoYawReset")
			assertTrue(server.serverGuards.canDoMounting, "Body Auto-Mount must unlock canDoMounting")
			assertTrue(server.trackingChecklistManager.resetMountingCompleted)
			assertFalse(
				server.trackingChecklistManager.feetResetMountingCompleted,
				"Body-only Auto-Mount must leave feetResetMountingCompleted = false",
			)

			// 3. Body IMUs + external 6-DoF optical foot: optical foot is never mounted -> feetResetMountingCompleted stays false
			skel.setTrackersFromList(listOf(head) + coreImus + listOf(opticalFoot))
			resetServerGuardFlags(server)
			assertEquals(
				6,
				ContinuousMountingCalibrator.applyOutcomeToSkeleton(
					makeOutcome(intArrayOf(0, 2, 3, 4, 5, 6, 9)),
					skel,
				),
			)
			assertTrue(server.serverGuards.canDoYawReset)
			assertTrue(server.serverGuards.canDoMounting)
			assertTrue(server.trackingChecklistManager.resetMountingCompleted)
			assertFalse(
				server.trackingChecklistManager.feetResetMountingCompleted,
				"External 6-DoF optical foot must NOT set feetResetMountingCompleted",
			)

			// 4. 8T (6 core IMUs + 2 live physical foot IMUs solved & mounted): unlocks ServerGuards + both checklist flags
			skel.setTrackersFromList(listOf(head) + coreImus + listOf(leftFoot, rightFoot))
			resetServerGuardFlags(server)
			assertEquals(
				8,
				ContinuousMountingCalibrator.applyOutcomeToSkeleton(
					makeOutcome(intArrayOf(0, 2, 3, 4, 5, 6, 9, 10)),
					skel,
				),
			)
			assertTrue(server.serverGuards.canDoYawReset, "8T Auto-Mount must unlock canDoYawReset")
			assertTrue(server.serverGuards.canDoMounting, "8T Auto-Mount must unlock canDoMounting")
			assertTrue(server.trackingChecklistManager.resetMountingCompleted)
			assertTrue(
				server.trackingChecklistManager.feetResetMountingCompleted,
				"8T Auto-Mount with mounted physical foot IMUs must set feetResetMountingCompleted = true",
			)
		} finally {
			server.humanPoseManager.skeleton.ikHeadingManager.shutdown()
			try {
				val sgTimerF = server.serverGuards.javaClass.getDeclaredField("timer")
				sgTimerF.isAccessible = true
				(sgTimerF.get(server.serverGuards) as? Timer)?.cancel()
			} catch (_: Exception) {
			}
			try {
				val tcTimerF = server.trackingChecklistManager.javaClass.getDeclaredField("updateTrackingChecklistTimer")
				tcTimerF.isAccessible = true
				(tcTimerF.get(server.trackingChecklistManager) as? Timer)?.cancel()
			} catch (_: Exception) {
			}
			try {
				val timerF = VRServer::class.java.getDeclaredField("timer")
				timerF.isAccessible = true
				(timerF.get(server) as? Timer)?.cancel()
			} catch (_: Exception) {
			}
			val instF = VRServer::class.java.getDeclaredField("instance")
			instF.isAccessible = true
			instF.set(null, null)
		}
	}

	@Test
	fun pillar3_perSlotStayAligned_8TFeetAdjustedWithSharkExtraYawAndZeroAllocOnCoreSlots(@TempDir tmpDir: Path) {
		val cm = ConfigManager(tmpDir.resolve("vrconfig_stayaligned_test.yml").toString()).apply {
			loadConfig()
			vrConfig.vrcOSC.enabled = false
			vrConfig.vmc.enabled = false
			vrConfig.oscRouter.enabled = false
		}
		val server = VRServer(configManager = cm)
		try {
			// Advance fpsTimer slightly so StayAligned sees a realistic non-zero dt (~5 ms)
			server.fpsTimer.update()
			sleepPreciseMs(5.0)
			server.fpsTimer.update()

			val head = makeHmd(50).apply { setRotation(Quaternion.IDENTITY) }
			val coreImus = CORE_6T_POSITIONS.mapIndexed { idx, pos ->
				makePhysicalImu(id = 51 + idx, pos = pos, imuType = IMUType.BNO085).apply {
					setRotation(Quaternion.IDENTITY)
					resetsHandler.resetFull(Quaternion.IDENTITY)
				}
			}
			val leftFoot = makePhysicalImu(id = 57, pos = TrackerPosition.LEFT_FOOT, imuType = IMUType.BNO085).apply {
				setRotation(yawQuatDeg(-25.0))
				resetsHandler.resetFull(Quaternion.IDENTITY)
				// Drift foot -25 deg from upright shin after reset so StayAligned has clear neighbor error
				setRotation(yawQuatDeg(-50.0))
			}
			val rightFoot = makePhysicalImu(id = 58, pos = TrackerPosition.RIGHT_FOOT, imuType = IMUType.BNO085).apply {
				setRotation(Quaternion.IDENTITY)
				resetsHandler.resetFull(Quaternion.IDENTITY)
				setRotation(yawQuatDeg(25.0))
			}

			val skel = makeSkeleton(listOf(head) + coreImus + listOf(leftFoot, rightFoot))
			val mgr = skel.ikHeadingManager
			assertTrue(mgr.shouldPauseStockStayAligned(), "SHARK AutoHeading must be operational on 6T+2T rig")

			// Seed non-zero StayAligned corrections on SHARK-managed core slots to verify they get cleared
			for (tr in coreImus) {
				assertTrue(mgr.isTrackerControlledByShark(tr), "${tr.trackerPosition} must be controlled by SHARK")
				tr.stayAligned.hideCorrection = false
				tr.stayAligned.yawCorrection = Angle.ofDeg(11f)
			}
			assertFalse(mgr.isTrackerControlledByShark(leftFoot), "LEFT_FOOT must NOT be owned by SHARK")
			assertFalse(mgr.isTrackerControlledByShark(rightFoot), "RIGHT_FOOT must NOT be owned by SHARK")

			// Inject a +20 deg SHARK downstream yaw on L_SHIN and verify extraYawRad threading
			val shinExtraDeg = 20.0
			setAhrAppliedYawForTest(mgr.autoHeading, IkDefaults.IMU_L_SHIN, shinExtraDeg)
			val lShin = coreImus[4]
			val extraRad = mgr.getDownstreamYawRadForTracker(lShin)
			assertEquals(shinExtraDeg * DEG_TO_RAD, extraRad.toDouble(), 1e-4, "SHARK downstream yaw must be exposed for L_SHIN")
			val yawWithExtra = TrackerYaw.trackerYaw(lShin) { t -> mgr.getDownstreamYawRadForTracker(t) }
			val yawWithoutExtra = TrackerYaw.trackerYaw(lShin)
			assertEquals(
				shinExtraDeg,
				(yawWithExtra - yawWithoutExtra).toDeg().toDouble(),
				0.1,
				"TrackerYaw must thread SHARK extraYawRad into neighbor yaw",
			)

			// Enable StayAligned and tick skeleton pose so SHARK clears core slots and StayAligned adjusts feet
			skel.stayAlignedConfig.enabled = true
			skel.stayAlignedConfig.hideYawCorrection = false
			skel.stayAlignedConfig.standingRelaxedPose.enabled = true
			skel.stayAlignedConfig.setupComplete = true

			for (i in 0 until 120) {
				skel.updatePose()
			}

			for (tr in coreImus) {
				assertEquals(
					Angle.ZERO,
					tr.stayAligned.yawCorrection,
					"SHARK-managed core slot ${tr.trackerPosition} must have yawCorrection == Angle.ZERO",
				)
				assertTrue(
					tr.stayAligned.hideCorrection,
					"SHARK-managed core slot ${tr.trackerPosition} must have hideCorrection == true",
				)
			}
			assertFalse(leftFoot.stayAligned.hideCorrection, "Non-SHARK LEFT_FOOT must keep StayAligned visible")
			assertFalse(rightFoot.stayAligned.hideCorrection, "Non-SHARK RIGHT_FOOT must keep StayAligned visible")
			assertTrue(
				abs(leftFoot.stayAligned.yawCorrection.toDeg()) > 0.05f,
				"StayAligned must actively adjust non-SHARK LEFT_FOOT (got ${leftFoot.stayAligned.yawCorrection.toDeg()} deg)",
			)
			assertTrue(
				abs(rightFoot.stayAligned.yawCorrection.toDeg()) > 0.05f,
				"StayAligned must actively adjust non-SHARK RIGHT_FOOT (got ${rightFoot.stayAligned.yawCorrection.toDeg()} deg)",
			)

			// Verify 0 B/tick allocations on SHARK-managed core slots through StayAligned.adjustNextTracker
			val coreOnlySkel = makeSkeleton(listOf(head) + coreImus)
			coreOnlySkel.stayAlignedConfig.enabled = true
			val coreMgr = coreOnlySkel.ikHeadingManager
			val skipFn: (Tracker) -> Boolean = { t -> coreMgr.isTrackerControlledByShark(t) }
			val extraFn: (Tracker) -> Float = { t -> coreMgr.getDownstreamYawRadForTracker(t) }
			val tSkelF = HumanSkeleton::class.java.getDeclaredField("trackerSkeleton")
			tSkelF.isAccessible = true
			val trackerSkel = tSkelF.get(coreOnlySkel) as dev.slimevr.tracking.processor.stayaligned.trackers.TrackerSkeleton

			// Warmup JIT
			for (i in 0 until 2000) {
				StayAligned.adjustNextTracker(trackerSkel, coreOnlySkel.stayAlignedConfig, skipFn, extraFn)
			}
			val bean = ManagementFactory.getThreadMXBean() as? ThreadMXBean
			if (bean != null && bean.isThreadAllocatedMemorySupported && bean.isThreadAllocatedMemoryEnabled) {
				val b0 = bean.currentThreadAllocatedBytes
				for (i in 0 until 1000) {
					StayAligned.adjustNextTracker(trackerSkel, coreOnlySkel.stayAlignedConfig, skipFn, extraFn)
				}
				val b1 = bean.currentThreadAllocatedBytes
				assertEquals(
					0L,
					b1 - b0,
					"Per-slot StayAligned skip on SHARK core slots must allocate 0 B/tick (allocated ${b1 - b0} B over 1000 ticks)",
				)
			}
		} finally {
			server.humanPoseManager.skeleton.ikHeadingManager.shutdown()
			try {
				val timerF = VRServer::class.java.getDeclaredField("timer")
				timerF.isAccessible = true
				(timerF.get(server) as? Timer)?.cancel()
			} catch (_: Exception) {
			}
			val instF = VRServer::class.java.getDeclaredField("instance")
			instF.isAccessible = true
			instF.set(null, null)
		}
	}

	@Test
	fun pillar3_8TAssignedPassesFirstTimeSetupAndLiveSwapWhileUnassigned8TPromptsActionably() {
		// Part A: Assigned 8T (6T + 2 physical feet) passes FirstTimeSetupCalibrator & LiveSwapMonitor cleanly
		val head = makeHmd(60)
		val coreImus = CORE_6T_POSITIONS.mapIndexed { idx, pos ->
			makePhysicalImu(id = 61 + idx, pos = pos, imuType = IMUType.BNO085)
		}
		val lFoot = makePhysicalImu(id = 67, pos = TrackerPosition.LEFT_FOOT, imuType = IMUType.BNO085)
		val rFoot = makePhysicalImu(id = 68, pos = TrackerPosition.RIGHT_FOOT, imuType = IMUType.BNO085)
		val all8Assigned = coreImus + listOf(lFoot, rFoot)
		val skel8Assigned = makeSkeleton(listOf(head) + all8Assigned)

		val ftsAssigned = FirstTimeSetupCalibrator()
		val otpeAssigned = OnlineTrackerPositionEstimator()
		ftsAssigned.start(skel8Assigned)

		val swapMon = LiveSwapMonitor()
		val dtS = 0.02
		val dtNs = 20_000_000L
		var nowNs = 5_000_000_000L

		// 18 s capture: 2.5 s stand, 4.5 s deep squats (x2), 2.5 s stand, 4.5 s deep torso bows (x2), 4.0 s head turns
		for (step in 0 until 900) {
			val t = step * dtS
			val sqPhase = when {
				t in 2.5..4.75 -> sin(PI * (t - 2.5) / 2.25)
				t in 4.75..7.0 -> sin(PI * (t - 4.75) / 2.25)
				else -> 0.0
			}
			val bowPhase = when {
				t in 9.5..11.75 -> sin(PI * (t - 9.5) / 2.25)
				t in 11.75..14.0 -> sin(PI * (t - 11.75) / 2.25)
				else -> 0.0
			}
			val headYaw = if (t >= 14.0) 45.0 * sin(2.0 * PI * 0.6 * (t - 14.0)) else 0.0

			val thPitch = 72.0 * sqPhase
			val shPitch = -32.0 * sqPhase
			val torsoPitch = -55.0 * bowPhase - 20.0 * sqPhase
			val thRad = thPitch * DEG_TO_RAD
			val shRad = shPitch * DEG_TO_RAD
			val torRad = torsoPitch * DEG_TO_RAD
			val hmdY = 0.45 * cos(shRad) + 0.42 * cos(thRad) + 0.66 * cos(torRad) + 0.12
			val hmdZ = -0.45 * sin(shRad) - 0.42 * sin(thRad) - 0.66 * sin(torRad)
			head.position = Vector3(0f, hmdY.toFloat(), hmdZ.toFloat())
			head.setRotation(eulerYzxDeg(pitchDeg = torsoPitch * 0.6, yawDeg = headYaw, rollDeg = 0.0))
			setLastDataTickNs(head, nowNs)

			val qByIdx = arrayOf(
				eulerYzxDeg(torsoPitch * 0.85, 0.0, 0.0), // HIP
				eulerYzxDeg(torsoPitch, 0.0, 0.0), // CHEST
				eulerYzxDeg(thPitch, 0.0, 0.0), // L_THIGH
				eulerYzxDeg(thPitch, 0.0, 0.0), // R_THIGH
				eulerYzxDeg(shPitch, 0.0, 0.0), // L_SHIN
				eulerYzxDeg(shPitch, 0.0, 0.0), // R_SHIN
				Quaternion.IDENTITY, // LEFT_FOOT
				Quaternion.IDENTITY, // RIGHT_FOOT
			)
			for (i in all8Assigned.indices) {
				val tr = all8Assigned[i]
				tr.setRotation(qByIdx[i])
				tr.setAcceleration(Vector3.NULL)
				setLastDataTickNs(tr, nowNs)
			}

			ftsAssigned.captureTickFromSkeleton(skel8Assigned, nowNs)
			swapMon.ingestFromSkeleton(skel8Assigned, nowNs)
			nowNs += dtNs
		}

		val snapAssigned = ftsAssigned.stopAndSolve(skel8Assigned, otpeAssigned)
		assertNotEquals(
			FirstTimeSetupCalibrator.SetupState.ERROR.name,
			snapAssigned.state,
			"Assigned 8T (6T + 2 feet) must pass FirstTimeSetupCalibrator without blocking, got error='${snapAssigned.errorMessage}'",
		)
		assertEquals(TrackerPosition.LEFT_FOOT, lFoot.trackerPosition, "LEFT_FOOT assignment must stay intact")
		assertEquals(TrackerPosition.RIGHT_FOOT, rFoot.trackerPosition, "RIGHT_FOOT assignment must stay intact")
		assertNull(
			swapMon.evaluateIfDue(nowS = nowNs * 1e-9, minEvalIntervalS = 0.0, minMotionFrames = 150),
			"Assigned 8T normal motion must produce 0 false LiveSwap alerts",
		)

		// Part B: Unassigned kTotal == 8 returns a clear actionable pure-ASCII prompt
		val unassigned8 = (0 until 8).map { idx ->
			makePhysicalImu(id = 71 + idx, pos = null, name = "unassigned_imu_$idx", imuType = IMUType.BNO085)
		}
		val skelUnassigned = makeSkeleton(listOf(head) + unassigned8)
		skelUnassigned.highRateRecorder.fallbackTrackersOverride = listOf(head) + unassigned8
		val ftsUnassigned = FirstTimeSetupCalibrator()
		ftsUnassigned.start(skelUnassigned)
		var tNs = 1_000_000_000L
		for (i in 0 until 150) {
			setLastDataTickNs(head, tNs)
			unassigned8.forEach { setLastDataTickNs(it, tNs) }
			ftsUnassigned.captureTickFromSkeleton(skelUnassigned, tNs)
			tNs += dtNs
		}
		val snapFail = ftsUnassigned.stopAndSolve(skelUnassigned, OnlineTrackerPositionEstimator())
		assertEquals(FirstTimeSetupCalibrator.SetupState.ERROR.name, snapFail.state)
		val errMsg = snapFail.errorMessage
		assertNotNull(errMsg)
		assertTrue(errMsg!!.contains("8"), "Prompt must mention found count 8: '$errMsg'")
		assertTrue(
			errMsg.contains("Foot", ignoreCase = true) || errMsg.contains("extra", ignoreCase = true),
			"Prompt must clearly guide user to assign Foot/extra trackers: '$errMsg'",
		)
		assertTrue(errMsg.all { it.code <= 127 }, "Prompt must be pure ASCII: '$errMsg'")
	}

	// =========================================================================
	// Pillar 4: Fast Server Rate (500 Hz) BgRef hmdFrozenAccumS & HmdRecenterGuard
	// =========================================================================

	@Test
	fun pillar4_bgRef500HzWith90HzHmdDropsOnlyActualHolds() {
		val head = makeHmd(75)
		val sensors = CORE_6T_POSITIONS.mapIndexed { i, position -> makePhysicalImu(76 + i, position) }
		val skeleton = makeSkeleton(listOf(head) + sensors)
		val manager = skeleton.ikHeadingManager
		val bus = manager.frontEndBus
		val samples = BgSamples()
		// 90 Hz display sampled by a 500 Hz server, then repeated packets for 120 ms.
		for (tick in 0 until 1620) {
			val now = 1_000_000_000L + tick * 2_000_000L
			val frame = tick * 90 / 500
			if (tick !in 1500 until 1560) {
				val t = frame / 90.0
				head.position = Vector3((0.06 * sin(4.4 * t)).toFloat(), 1.65f, (0.04 * cos(3.1 * t)).toFloat())
				head.setRotation(eulerYzxDeg(4.0 * sin(t), 18.0 * sin(0.8 * t), 0.0))
			}
			setLastDataTickNs(head, now)
			for (sensor in sensors) setLastDataTickNs(sensor, now)
			bus.updateFromSkeleton(skeleton, now)
			samples.ingest(skeleton, bus, now, tick * 0.002, manager.onlineMounting)
		}
		assertEquals(162L, samples.end)
		for (i in 0 until 150) assertTrue(samples.flags[i] and HMD != 0, "Unexpected freeze at $i")
		assertTrue(samples.flags[155] and HMD == 0, "Fresh identical packets cannot conceal a freeze")
		assertTrue(samples.flags[161] and HMD != 0, "Live motion must recover")
	}

	@Test
	fun pillar4_hmdRecenterGuard500HzWith90HzHmd_preservesAnchorAndNeverStabilizes() {
		val head = makeHmd(id = 80, allowVelocity = true)
		val bodyImus = CORE_6T_POSITIONS.mapIndexed { idx, pos ->
			makePhysicalImu(id = 81 + idx, pos = pos, imuType = IMUType.BNO085)
		}
		val guard = HmdRecenterGuard()
		val dtNs500Hz = 2_000_000L // 500 Hz
		var nowNs = 10_000_000_000L

		var lastHmdFrame = -1
		for (tick in 0 until 1000) {
			val tS = tick * 0.002
			val hmdFrame = (tS * 90.0).toInt()
			if (hmdFrame != lastHmdFrame) {
				lastHmdFrame = hmdFrame
				val th = hmdFrame / 90.0
				val vx = 0.08 * 2.0 * PI * 0.6 * cos(2.0 * PI * 0.6 * th)
				head.position = Vector3((0.08 * sin(2.0 * PI * 0.6 * th)).toFloat(), 1.65f, 0f)
				head.setRotation(yawQuatDeg(12.0 * sin(2.0 * PI * 0.4 * th)))
				head.setVelocity(Vector3(vx.toFloat(), 0f, 0f))
			}
			setLastDataTickNs(head, nowNs)
			for (tr in bodyImus) {
				tr.setRotation(Quaternion.IDENTITY)
				setLastDataTickNs(tr, nowNs)
			}

			val ev = guard.update(head, bodyImus, nowNs)
			assertEquals(HmdRecenterGuard.Event.NONE, ev, "500 Hz with 90 Hz HMD must not emit false guard event at tick $tick")
			assertFalse(guard.isStabilizing, "isStabilizing must stay false across 5-tick bit-identical 90 Hz plateaus")
			nowNs += dtNs500Hz
		}

		// Verify anchor was preserved across the bit-identical plateau by triggering a genuine
		// body-still playspace yaw jump immediately after 5 identical ticks (hasVel=true, !poseChanged)
		for (i in 0 until 5) {
			setLastDataTickNs(head, nowNs)
			bodyImus.forEach { setLastDataTickNs(it, nowNs) }
			val ev = guard.update(head, bodyImus, nowNs)
			assertEquals(HmdRecenterGuard.Event.NONE, ev)
			assertFalse(guard.isStabilizing)
			nowNs += dtNs500Hz
		}
		// Now execute a 90 deg instant playspace recenter while body IMUs remain still
		head.setRotation((head.getRotation() * yawQuatDeg(90.0)).unit())
		setLastDataTickNs(head, nowNs)
		bodyImus.forEach { setLastDataTickNs(it, nowNs) }
		val cutEv = guard.update(head, bodyImus, nowNs)
		assertEquals(
			HmdRecenterGuard.Event.STALL_HOLD,
			cutEv,
			"Preserved IMU anchor must admit body-still recenter into 90 ms settlement after 500 Hz plateau",
		)
		assertTrue(guard.isPendingRecenter)
		var jumpEv = HmdRecenterGuard.Event.NONE
		for (k in 1..60) {
			nowNs += dtNs500Hz
			if (k % 5 == 0) {
				head.position = head.position + Vector3(if (k % 10 == 0) 0.0003f else -0.0003f, 0f, 0f)
				head.setVelocity(Vector3(if (k % 10 == 0) 0.01f else -0.01f, 0f, 0f))
			}
			setLastDataTickNs(head, nowNs)
			bodyImus.forEach { setLastDataTickNs(it, nowNs) }
			val stepEv = guard.update(head, bodyImus, nowNs)
			if (stepEv == HmdRecenterGuard.Event.RECENTER_SHIFT) {
				jumpEv = stepEv
				break
			}
			assertEquals(HmdRecenterGuard.Event.NONE, stepEv)
		}
		assertEquals(
			HmdRecenterGuard.Event.RECENTER_SHIFT,
			jumpEv,
			"Preserved IMU anchor must cleanly commit a body-still recenter after 500 Hz plateau and 90 ms settlement",
		)
	}

	// =========================================================================
	// Pillar 5: 50 Hz Trackers, Heartbeat No-Spoof & Single Powered-Off Isolation
	// =========================================================================

	@Test
	fun pillar5_heartbeatNoSpoofAnd50HzNominalDataIntervalRateAdaptiveThresholds() {
		val tr = makePhysicalImu(id = 90, pos = TrackerPosition.HIP, imuType = IMUType.BNO085)
		tr.dataTick()
		val initialDataTickNs = tr.lastDataTickNs
		val initialTps = tr.tps
		assertTrue(initialDataTickNs > 0L)

		// Simulate UDPPacket10PingPong calling heartbeat() repeatedly without rotation packets (50 ms > 40 ms gap)
		for (i in 0 until 5) {
			sleepPreciseMs(10.0)
			tr.heartbeat()
		}
		assertEquals(
			initialDataTickNs,
			tr.lastDataTickNs,
			"Tracker.heartbeat() must NEVER advance lastDataTickNs (UDPPacket10PingPong no-spoof contract)",
		)
		assertEquals(
			initialTps,
			tr.tps,
			1e-5f,
			"Tracker.heartbeat() must NEVER advance BufferedTimer / tps",
		)
		assertEquals(0f, tr.nominalDataIntervalMs, 1e-5f, "heartbeat() must not populate nominalDataIntervalMs")

		// Now stream 50 Hz rotation dataTick() (~20 ms spacing) with an injected 55 ms freeze gap (> 40 ms)
		tr.dataTick()
		for (i in 0 until 8) {
			sleepPreciseMs(20.0)
			tr.dataTick()
		}
		val beforeFreezeMs = tr.nominalDataIntervalMs
		// Inject a 55 ms freeze gap (> 40 ms upper bound must be ignored by nominalDataIntervalMs)
		sleepPreciseMs(55.0)
		tr.dataTick()
		val afterFreezeMs = tr.nominalDataIntervalMs
		assertEquals(
			beforeFreezeMs,
			afterFreezeMs,
			1e-4f,
			"Freeze gaps > 40 ms must NOT dilute nominalDataIntervalMs",
		)
		assertTrue(
			afterFreezeMs in 16.0f..32.0f,
			"50 Hz nominalDataIntervalMs must accurately track ~20 ms (got $afterFreezeMs ms)",
		)
		assertTrue(
			tr.softPacketAgeMs() >= 40.0,
			"50 Hz softPacketAgeMs must be >= 40 ms (got ${tr.softPacketAgeMs()} ms)",
		)
		assertTrue(
			tr.hardPacketAgeMs() >= 75.0,
			"50 Hz hardPacketAgeMs must be >= 75 ms (got ${tr.hardPacketAgeMs()} ms)",
		)
		assertEquals(tr.softPacketAgeMs(), IkDefaults.softPacketAgeMs(tr), 1e-6)
		assertEquals(tr.hardPacketAgeMs(), IkDefaults.hardPacketAgeMs(tr), 1e-6)
	}

	@Test
	fun pillar5_50HzTrackersStayFreshAndSinglePoweredOffTrackerIsolatedAcrossSkeletonK9Otpe() {
		val head = makeHmd(95)
		val imus = CORE_6T_POSITIONS.mapIndexed { idx, pos ->
			makePhysicalImu(id = 96 + idx, pos = pos, imuType = IMUType.BNO085).apply {
				setNominalDataIntervalMs(this, 20.0f) // exact 50 Hz nominal spacing
			}
		}
		val lThigh = imus[2]
		val lShin = imus[4]
		val rShin = imus[5]
		val skel = makeSkeleton(listOf(head) + imus)
		val otpe = OnlineTrackerPositionEstimator().apply { onMountingOrFullReset(skel) }
		val bus = FrontEndSignalBus()
		val posture = PostureAndStandingState()

		val dtNs = 5_000_000L // 200 Hz server loop
		var nowNs = 20_000_000_000L
		var lastImuTickNs = nowNs

		// Phase 1: All 6 IMUs streaming at 50 Hz (packet age 0..35 ms between packets) for 1.8 s (> OTPE 1.5 s warmup)
		for (step in 0 until 360) {
			val t = step * 0.005
			val isImuPacket = (step % 6 == 0) // 30 ms packet spacing (well inside 50 Hz soft/hard bounds)
			if (isImuPacket) {
				lastImuTickNs = nowNs
			}
			val sway = 0.05 * sin(2.0 * PI * 0.8 * t)
			head.position = Vector3(sway.toFloat(), 1.65f, 0f)
			head.setRotation(Quaternion.IDENTITY)
			setLastDataTickNs(head, nowNs)
			for (tr in imus) {
				tr.setRotation(Quaternion.IDENTITY)
				tr.setAcceleration(Vector3.NULL)
				setLastDataTickNs(tr, lastImuTickNs)
			}
			bus.updateFromSkeleton(skel, nowNs)
			posture.updateFromSkeleton(skel, nowNs, bus)
			otpe.updateFromSkeleton(skel, nowNs, bus, posture)
			nowNs += dtNs
		}

		// All 6 core 50 Hz trackers must stay usable on FrontEndSignalBus
		assertEquals(
			CORE_6T_MASK,
			bus.svfUsableSlotMask and CORE_6T_MASK,
			"All 6 core 50 Hz slots must be usable in FrontEndSignalBus svfUsableSlotMask",
		)

		// Phase 2: Power off / disconnect ONLY LEFT_LOWER_LEG (slot 5) at a held pose.
		// Note: makePhysicalImu uses stock FRONT mountingOrientation (Ry(180 deg)), which flips raw pitch/roll
		// signs in tracker.getRotation(); raw +25 deg pitch on rShin yields anatomical -25 deg backward knee bend.
		val qHeldLastValid = eulerYzxDeg(pitchDeg = 0.0, yawDeg = 0.0, rollDeg = 12.0)
		val qLiveThigh = eulerYzxDeg(pitchDeg = 10.0, yawDeg = 0.0, rollDeg = 0.0)
		val qLiveRShin = eulerYzxDeg(pitchDeg = 25.0, yawDeg = 0.0, rollDeg = 0.0)

		for (deadStatus in listOf(TrackerStatus.DISCONNECTED, TrackerStatus.TIMED_OUT)) {
			// Establish last valid pose while L_SHIN is still OK, then drop status to deadStatus
			lShin.status = TrackerStatus.OK
			lShin.setRotation(qHeldLastValid)
			lThigh.setRotation(qLiveThigh)
			rShin.setRotation(qLiveRShin)
			setLastDataTickNs(lShin, nowNs)
			skel.updatePose()
			val preDropoutLLower = (skel.leftLowerLegBone.getGlobalRotation() * skel.leftLowerLegBone.rotationOffset.inv()).unit()

			lShin.status = deadStatus
			lShin.needReset = true

			for (step in 0 until 40) {
				val isImuPacket = (step % 4 == 0) // 20 ms = 50 Hz
				if (isImuPacket) lastImuTickNs = nowNs
				setLastDataTickNs(head, nowNs)
				for (tr in imus) {
					if (tr !== lShin) {
						setLastDataTickNs(tr, lastImuTickNs)
					}
				}
				skel.updatePose()
				bus.updateFromSkeleton(skel, nowNs)
				posture.updateFromSkeleton(skel, nowNs, bus)
				otpe.updateFromSkeleton(skel, nowNs, bus, posture)
				nowNs += dtNs
			}

			// 1. HumanSkeleton holds L_SHIN's last valid rotation on transient RF dropout (no 78 deg single-frame yank!),
			//    while live R_SHIN continues tracking normally.
			val lLowerBoneRot = (skel.leftLowerLegBone.getGlobalRotation() * skel.leftLowerLegBone.rotationOffset.inv()).unit()
			val rLowerBoneRot = (skel.rightLowerLegBone.getGlobalRotation() * skel.rightLowerLegBone.rotationOffset.inv()).unit()
			val qLiveRShinAdj = rShin.getRotation()
			val holdStepDeg = quatAngleDeg(lLowerBoneRot, preDropoutLLower)
			val angleRShin = quatAngleDeg(rLowerBoneRot, qLiveRShinAdj)
			assertTrue(
				holdStepDeg < 1.0,
				"HumanSkeleton must hold last valid L_SHIN rotation under $deadStatus without snapping (holdStepDeg=$holdStepDeg)",
			)
			assertTrue(
				angleRShin < 1.0 && quatAngleDeg(rLowerBoneRot, Quaternion.IDENTITY) > 20.0,
				"Live R_SHIN must continue tracking anatomical -25 deg bend normally when L_SHIN is $deadStatus (angleRShin=$angleRShin)",
			)

			// 2. FrontEndSignalBus drops ONLY bit 5 (L_SHIN) while keeping all 5 healthy core slots in svfUsableSlotMask
			val expectedHealthyMask = CORE_6T_MASK and (1 shl IkDefaults.IMU_L_SHIN).inv()
			assertEquals(
				0,
				bus.svfUsableSlotMask and (1 shl IkDefaults.IMU_L_SHIN),
				"FrontEndSignalBus must clear L_SHIN bit in svfUsableSlotMask under $deadStatus",
			)
			assertEquals(
				expectedHealthyMask,
				bus.svfUsableSlotMask and CORE_6T_MASK,
				"FrontEndSignalBus must preserve all 5 healthy core slots in svfUsableSlotMask under $deadStatus",
			)

			// 4. resetTrackersMounting must NOT be deadlocked by offline L_SHIN having needReset=true
			//    and must skip offline L_SHIN while still mounting live R_SHIN
			val qMountProbe = eulerYzxDeg(pitchDeg = 25.0, yawDeg = 0.0, rollDeg = 25.0)
			rShin.resetsHandler.clearMounting()
			lShin.resetsHandler.clearMounting()
			rShin.setRotation(qMountProbe)
			lShin.setRotation(qMountProbe)
			val rShinMountBefore = rShin.resetsHandler.mountRotFix
			val lShinMountBefore = lShin.resetsHandler.mountRotFix
			rShin.needReset = false
			skel.resetTrackersMounting("junit_offline_lshin", emptyList())
			assertEquals(lShinMountBefore, lShin.resetsHandler.mountRotFix, "Offline $deadStatus L_SHIN must be skipped by resetTrackersMounting")
			assertNotEquals(rShinMountBefore, rShin.resetsHandler.mountRotFix, "Live R_SHIN must be mounted and not deadlocked by offline L_SHIN")
			rShin.resetsHandler.clearMounting()
			lShin.needReset = false
		}
	}
}

package dev.slimevr.unit

import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator
import dev.slimevr.tracking.processor.ik.FrontEndSignalBus
import dev.slimevr.tracking.processor.ik.HmdRecenterGuard
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.OnlineMountingEstimator
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.PhysicsProportionsCalibrator
import dev.slimevr.tracking.processor.ik.PostureAndStandingState
import dev.slimevr.tracking.processor.ik.SeatedLyingDriftEstimator
import dev.slimevr.tracking.processor.ik.SessionShiftDetector
import dev.slimevr.tracking.processor.ik.SharedRawPoseRing
import dev.slimevr.tracking.processor.skeleton.HighRateRecorder
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.udp.IMUType
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotEquals
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertSame
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * Wave 2 regression suite (Pillar 6):
 *  6. External 6-DoF optical tracker isolation across AHR, OME, SeatedDrift, BgRef, Mounting,
 *     SessionShift, and HighRateRecorder controller fallback filtering.
 */
class Wave2Optical6DofIsolationTest : Wave2ProtocolTestBase() {

	// =========================================================================
	// Pillar 6: Optical 6-DoF Tracker Isolation (Vive / Tundra Mixed with Slimes)
	// =========================================================================

	@Test
	fun pillar6_mixedOptical6DofIsolation_ahrOmeSeatedDriftBgRefMountAndSessionShift() {
		// Rig M1: Optical 6-DoF Vive HIP + SlimeVR physical IMUs on CHEST & 4 legs
		val head = makeHmd(110)
		val viveHip = makeOptical6Dof(111, TrackerPosition.HIP, "vive_tracker_hip", "Vive Hip")
		val slimeChest = makePhysicalImu(112, TrackerPosition.CHEST, imuType = IMUType.BNO085)
		val slimeLTh = makePhysicalImu(113, TrackerPosition.LEFT_UPPER_LEG, imuType = IMUType.BNO085)
		val slimeRTh = makePhysicalImu(114, TrackerPosition.RIGHT_UPPER_LEG, imuType = IMUType.BNO085)
		val slimeLSh = makePhysicalImu(115, TrackerPosition.LEFT_LOWER_LEG, imuType = IMUType.BNO085)
		val slimeRSh = makePhysicalImu(116, TrackerPosition.RIGHT_LOWER_LEG, imuType = IMUType.BNO085)
		val m1Trackers = listOf(head, viveHip, slimeChest, slimeLTh, slimeRTh, slimeLSh, slimeRSh)

		assertTrue(IkDefaults.isExternal6DofOptical(viveHip))
		assertFalse(IkDefaults.isPhysicalImuWithAccel(viveHip))
		assertFalse(IkDefaults.isExternal6DofOptical(slimeChest))
		assertTrue(IkDefaults.isPhysicalImuWithAccel(slimeChest))

		val skelM1 = makeSkeleton(m1Trackers)
		val mgrM1 = skelM1.ikHeadingManager
		val ahrM1 = mgrM1.autoHeading

		// 1. AHR: mixed rig is supported, all-optical rig is rejected, optical HIP downstream yaw pinned to 0.0 deg
		assertTrue(ahrM1.isOperational(skelM1), "Mixed optical+IMU rig must be supported by AHR")
		val allOpticalTrackers = listOf(head) +
			CORE_6T_POSITIONS.mapIndexed { i, p ->
				makeOptical6Dof(120 + i, p, "vive_opt_$i")
			}
		val skelAllOpt = makeSkeleton(allOpticalTrackers)
		assertFalse(
			skelAllOpt.ikHeadingManager.autoHeading.isOperational(skelAllOpt),
			"All-optical 6T rig (0 physical IMUs) must not activate AHR",
		)

		// Run live preUpdatePose ticks so AHR learns optical6DofMask (bit 0 = HIP)
		var nowNs = 30_000_000_000L
		val dtNs = 5_000_000L
		for (step in 0 until 80) {
			setLastDataTickNs(head, nowNs)
			m1Trackers.drop(1).forEach { setLastDataTickNs(it, nowNs) }
			skelM1.updatePose(nowNs)
			nowNs += dtNs
		}
		assertNotEquals(0, mgrM1.frontEndBus.slotOpticalMask and (1 shl IkDefaults.IMU_HIP), "AHR must detect optical HIP bit")
		// Even if an upstream write attempts a yaw offset, recompute / apply pins optical HIP strictly to 0.0 deg
		setAhrAppliedYawForTest(ahrM1, IkDefaults.IMU_HIP, 25.0)
		setAhrAppliedYawForTest(ahrM1, IkDefaults.IMU_CHEST, 15.0)
		// Verify the optical tracker is excluded from a seeded correction too.
		val hipYawBefore = yawOfDeg(skelM1.hipBone.getGlobalRotation())
		ahrM1.applyDownstream(skelM1, null)
		val hipYawAfter = yawOfDeg(skelM1.hipBone.getGlobalRotation())
		assertEquals(
			hipYawBefore,
			hipYawAfter,
			1e-4,
			"AHR applyDownstreamToSkeleton must pin optical HIP yaw delta to 0.0 deg",
		)
		assertEquals(
			0f,
			mgrM1.getDownstreamYawRadForTracker(viveHip),
			1e-6f,
			"IkHeadingManager must report 0.0 rad downstream yaw for optical HIP",
		)

		// 2. SeatedLyingDriftEstimator: optical HIP stays 0.0 AND M1 (Vive HIP) walking veto falls back to CHEST
		val optHipMask = 1 shl IkDefaults.IMU_HIP
		val fresh9 = BooleanArray(9) { true }
		val adjUpY9 = DoubleArray(9) { 1.0 }
		val curApp9 = DoubleArray(9)
		val outDeltaQuiet = DoubleArray(9)
		val outDeltaWalk = DoubleArray(9)

		fun runSeatedScenario(chestAccNorm: Double, outDelta: DoubleArray): SeatedLyingDriftEstimator {
			val sd = SeatedLyingDriftEstimator()
			val rawQx = DoubleArray(9)
			val rawQy = DoubleArray(9)
			val rawQz = DoubleArray(9)
			val rawQw = DoubleArray(9) { 1.0 }
			val adjYaw9 = DoubleArray(9)
			// Seed strong prior drift on HIP (slot 0) and L_THIGH (slot 3) to verify optical HIP ignores it
			val obs = DoubleArray(9) { k -> if (k == 0 || k == IkDefaults.IMU_L_THIGH) -15.0 else 0.0 }
			val maskObs = BooleanArray(9) { k -> k in intArrayOf(0, 2, 3, 4, 5, 6) }
			val nodeInfo = DoubleArray(9) { 100.0 }
			sd.feedSvfAnchors(
				svfCorObsDeg = obs,
				svfMaskObs = maskObs,
				svfNodeInfo = nodeInfo,
				svfChInfo = 100.0,
				minEdgeInfo = 10.0,
				dropWaist = true,
				dropLeftArm = true,
				dropRightArm = true,
				opticalSlotMask = optHipMask,
			)
			// Keep optical HIP accel at 0.0, L_THIGH quiet at 0.05 m/s^2, and vary physical CHEST (M1 fallback source)
			val acc9 = DoubleArray(9) { k ->
				when (k) {
					IkDefaults.IMU_HIP -> 0.0
					IkDefaults.IMU_CHEST -> chestAccNorm
					IkDefaults.IMU_L_THIGH -> 0.05
					else -> 0.05
				}
			}
			for (step in 0 until 450) {
				// Realistic physical yaw drift on quiet L_THIGH (0.0667 deg/s = 4.0 deg/min < BLK_MAX_WY_ABS_DPM)
				val yawDeg = (4.0 / 60.0) * (step * 0.04)
				val q = yawQuatDeg(yawDeg)
				val thSlot = IkDefaults.IMU_L_THIGH
				rawQx[thSlot] = q.x.toDouble()
				rawQy[thSlot] = q.y.toDouble()
				rawQz[thSlot] = q.z.toDouble()
				rawQw[thSlot] = q.w.toDouble()
				adjYaw9[thSlot] = yawDeg
				sd.stepTick(
					dtS = 0.04,
					seatedPosture = true,
					hasWaist = false,
					hasLeftArm = false,
					hasRightArm = false,
					rawQx = rawQx,
					rawQy = rawQy,
					rawQz = rawQz,
					rawQw = rawQw,
					accNormMps2 = acc9,
					freshMask = fresh9,
					adjYawDeg = adjYaw9,
					adjUpY = adjUpY9,
					curAppliedYawDeg = curApp9,
					outDeltaAppliedDeg = outDelta,
					opticalSlotMask = optHipMask,
				)
			}
			return sd
		}

		val sdQuiet = runSeatedScenario(chestAccNorm = 0.05, outDelta = outDeltaQuiet)
		val sdWalk = runSeatedScenario(chestAccNorm = 4.5, outDelta = outDeltaWalk)
		assertEquals(0.0, outDeltaQuiet[IkDefaults.IMU_HIP], 1e-9, "SeatedDrift must never output delta on optical HIP")
		assertEquals(0.0, sdQuiet.latestTelemetry.estDriftDpm[IkDefaults.IMU_HIP], 1e-9, "SeatedDrift must keep optical HIP drift at 0")
		assertEquals(0L, sdQuiet.latestTelemetry.blk5AdmittedCount[IkDefaults.IMU_HIP], "SeatedDrift must never admit blk5 on optical HIP")
		assertEquals(0L, sdWalk.latestTelemetry.blk5AdmittedCount[IkDefaults.IMU_HIP], "SeatedDrift must never admit blk5 on optical HIP during walking")
		// Stage 2 preserves per-tracker independence: walking physical CHEST (4.5 m/s^2) blocks CHEST blk5
		// while optical HIP stays strictly 0 and quiet physical L_THIGH admits its own clean blocks.
		assertEquals(
			0L,
			sdWalk.latestTelemetry.blk5AdmittedCount[IkDefaults.IMU_CHEST],
			"Walking physical CHEST (4.5 m/s^2) must never admit blk5 seated updates",
		)
		assertTrue(
			sdQuiet.latestTelemetry.blk5AdmittedCount[IkDefaults.IMU_L_THIGH] > 0L,
			"Quiet M1 rig must admit blk5 seated updates on quiet physical L_THIGH (got ${sdQuiet.latestTelemetry.blk5AdmittedCount[IkDefaults.IMU_L_THIGH]})",
		)
		assertTrue(
			sdWalk.latestTelemetry.blk5AdmittedCount[IkDefaults.IMU_L_THIGH] > 0L,
			"Per-tracker independence: quiet physical L_THIGH must still admit blk5 while CHEST walks (got ${sdWalk.latestTelemetry.blk5AdmittedCount[IkDefaults.IMU_L_THIGH]})",
		)

		// 4. OME M2 fallback (Vive CHEST): optical CHEST keeps mHat == 0.0 while svfBand accel falls back to physical HIP
		val viveChest = makeOptical6Dof(130, TrackerPosition.CHEST, "vive_tracker_chest", "Vive Chest")
		val slimeHip = makePhysicalImu(131, TrackerPosition.HIP, imuType = IMUType.BNO085)
		val skelM2 = makeSkeleton(listOf(head, slimeHip, viveChest, slimeLTh, slimeRTh, slimeLSh, slimeRSh))
		val ome = OnlineMountingEstimator()
		val busOme = FrontEndSignalBus()
		val postureOme = PostureAndStandingState()
		var tOmeNs = 40_000_000_000L
		for (step in 0 until 200) {
			val t = step * 0.01
			head.position = Vector3((0.15 * sin(2.0 * PI * 0.8 * t)).toFloat(), 1.65f, (0.3 * t).toFloat())
			head.setRotation(Quaternion.IDENTITY)
			setLastDataTickNs(head, tOmeNs)
			viveChest.setRotation(Quaternion.IDENTITY)
			viveChest.setAcceleration(Vector3.NULL) // Optical tracker has 0 accel!
			setLastDataTickNs(viveChest, tOmeNs)
			// Physical HIP supplies lively horizontal walking acceleration (M2 fallback source)
			slimeHip.setRotation(Quaternion.IDENTITY)
			slimeHip.setAcceleration(Vector3((2.2 * sin(2.0 * PI * 1.4 * t)).toFloat(), 0f, (2.5 * cos(2.0 * PI * 1.4 * t)).toFloat()))
			setLastDataTickNs(slimeHip, tOmeNs)
			for (leg in listOf(slimeLTh, slimeRTh, slimeLSh, slimeRSh)) {
				leg.setRotation(Quaternion.IDENTITY)
				leg.setAcceleration(Vector3.NULL)
				setLastDataTickNs(leg, tOmeNs)
			}
			busOme.updateFromSkeleton(skelM2, tOmeNs)
			postureOme.updateFromSkeleton(skelM2, tOmeNs, busOme)
			ome.stepFromBus(tOmeNs, busOme, postureOme)
			tOmeNs += 10_000_000L
		}
		assertEquals(0.0, readOmeMHat(ome, IkDefaults.IMU_CHEST), 1e-9, "OME must keep optical CHEST mount delta at 0.0")
		assertTrue(
			readOmeAcChXzEma(ome) > 0.3,
			"OME M2 fallback must pull svfBand accel from physical HIP when CHEST is optical (got acChXzEma=${readOmeAcChXzEma(ome)})",
		)

		// 5. BgRef: ingest from M1 mixed rig zeros optical HIP result slot
		val bgRef = BackgroundReferenceEstimator(startBackgroundWorker = false)
		var tBgNs = 50_000_000_000L
		viveHip.setRotation(Quaternion.IDENTITY)
		for (step in 0 until 400) {
			val t = step * 0.01
			head.position = Vector3((0.1 * sin(t)).toFloat(), 1.65f, 0f)
			head.setRotation(Quaternion.IDENTITY)
			setLastDataTickNs(head, tBgNs)
			m1Trackers.drop(1).forEach {
				it.setRotation(Quaternion.IDENTITY)
				it.setAcceleration(Vector3.NULL)
				setLastDataTickNs(it, tBgNs)
			}
			mgrM1.frontEndBus.updateFromSkeleton(skelM1, tBgNs)
			assertTrue(bgRef.ingestFromSkeleton(skelM1, tBgNs, true, false))
			tBgNs += 10_000_000L
		}
		assertTrue(bgRef.solveWindowSyncForReplay(tBgNs, 0.0))
		val bgSnap = bgRef.getLatestResult()
		assertEquals(0.0, bgSnap.psiBgDeg[IkDefaults.IMU_HIP], 1e-9, "BgRef must zero psiBgDeg on optical HIP")
		assertEquals(BackgroundReferenceEstimator.OBS_UNOBSERVABLE, bgSnap.obsState[IkDefaults.IMU_HIP])
		for (i in 0..6) {
			assertEquals(0.0, bgSnap.lsPub7x7[i], 1e-9)
			assertEquals(0.0, bgSnap.lsPub7x7[i * 7], 1e-9)
		}
		bgRef.shutdown()

		// 6. ContinuousMountingCalibrator: never writes mount/reset mutations to optical HIP
		val optHipHeadingBefore = viveHip.resetsHandler.getWorldHeadingFix()
		val optHipMountBefore = viveHip.resetsHandler.mountRotFix
		val confAll = BooleanArray(ContinuousMountingCalibrator.NUM_TRACKERS) { true }
		val dummyOutcome = ContinuousMountingCalibrator.SolveOutcome(
			valid = true,
			standLocked = true,
			qRawStand = Array(ContinuousMountingCalibrator.NUM_TRACKERS) { Quaternion.IDENTITY },
			hmdYawStandRad = 0.0,
			phiRad = DoubleArray(ContinuousMountingCalibrator.NUM_TRACKERS) { 0.8 },
			peakTiltDeg = DoubleArray(ContinuousMountingCalibrator.NUM_TRACKERS) { 55.0 },
			planarity = DoubleArray(ContinuousMountingCalibrator.NUM_TRACKERS) { 25.0 },
			confident = confAll,
			connected = confAll,
			walkFwdSamples = 0,
			result = ContinuousMountingCalibrator.MountingResult(6, 6, emptyList(), "ok"),
		)
		ContinuousMountingCalibrator.applyOutcomeToSkeleton(dummyOutcome, skelM1)
		assertTrue(quatAngleDeg(viveHip.resetsHandler.getWorldHeadingFix(), optHipHeadingBefore) < 1e-5, "ContinuousMounting must not mutate optical HIP heading")
		assertTrue(quatAngleDeg(viveHip.resetsHandler.mountRotFix, optHipMountBefore) < 1e-5, "ContinuousMounting must not mutate optical HIP mountRotFix")

		// 7. SessionShiftDetector: optical HIP slot ignored even under 50 deg rotation shift
		val sharedRing = SharedRawPoseRing()
		val posture = PostureAndStandingState()
		val shiftDet = SessionShiftDetector(boundRing = sharedRing)
		var tShNs = 60_000_000_000L
		// Baseline still window
		for (step in 0 until 80) {
			head.position = Vector3(0f, 1.65f, 0f)
			head.setRotation(Quaternion.IDENTITY)
			setLastDataTickNs(head, tShNs)
			viveHip.setRotation(Quaternion.IDENTITY)
			m1Trackers.drop(1).forEach { setLastDataTickNs(it, tShNs) }
			sharedRing.ingestFromSkeleton(skelM1, tShNs)
			posture.updateFromSkeleton(skelM1, tShNs, sharedRing = sharedRing)
			shiftDet.stepFromSharedRing(sharedRing, posture, tShNs)
			tShNs += 20_000_000L
		}
		// Rotate ONLY optical HIP by 50 deg -> must never trigger shift detection on optical slot
		viveHip.setRotation(eulerYzxDeg(pitchDeg = 0.0, yawDeg = 50.0, rollDeg = 40.0))
		for (step in 0 until 120) {
			setLastDataTickNs(head, tShNs)
			m1Trackers.drop(1).forEach { setLastDataTickNs(it, tShNs) }
			sharedRing.ingestFromSkeleton(skelM1, tShNs)
			posture.updateFromSkeleton(skelM1, tShNs, sharedRing = sharedRing)
			shiftDet.stepFromSharedRing(sharedRing, posture, tShNs)
			tShNs += 20_000_000L
		}
		val shiftSnap = shiftDet.evaluateWindowNow()
		assertFalse(
			shiftSnap.shiftDetected,
			"SessionShiftDetector must NEVER alert on optical 6-DoF HIP rotation (cue=${shiftSnap.dominantCue})",
		)
	}

	@Test
	fun pillar6_mixedOpticalViveHip_physicsProportionsCaptureAndSolveCleanWithoutStrapCorruption() {
		// Rig M1: Optical 6-DoF Vive HIP (zero IMU accel) + 5 physical SlimeVR IMUs with live accel
		val head = makeHmd(132)
		val viveHip = makeOptical6Dof(133, TrackerPosition.HIP, "vive_tracker_hip_prop", "Vive Hip")
		val slimeChest = makePhysicalImu(134, TrackerPosition.CHEST, imuType = IMUType.BNO085)
		val slimeLTh = makePhysicalImu(135, TrackerPosition.LEFT_UPPER_LEG, imuType = IMUType.BNO085)
		val slimeRTh = makePhysicalImu(136, TrackerPosition.RIGHT_UPPER_LEG, imuType = IMUType.BNO085)
		val slimeLSh = makePhysicalImu(137, TrackerPosition.LEFT_LOWER_LEG, imuType = IMUType.BNO085)
		val slimeRSh = makePhysicalImu(138, TrackerPosition.RIGHT_LOWER_LEG, imuType = IMUType.BNO085)
		val bodyTrackers = listOf(viveHip, slimeChest, slimeLTh, slimeRTh, slimeLSh, slimeRSh)
		val skelM1 = makeSkeleton(listOf(head) + bodyTrackers)

		val headShift = STD_OFFSETS[SkeletonConfigOffsets.HEAD]!!.toDouble()
		val neckLen = STD_OFFSETS[SkeletonConfigOffsets.NECK]!!.toDouble()
		val lCh = STD_OFFSETS[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble() +
			STD_OFFSETS[SkeletonConfigOffsets.CHEST]!!.toDouble()
		val lWa = STD_OFFSETS[SkeletonConfigOffsets.WAIST]!!.toDouble()
		val lHi = STD_OFFSETS[SkeletonConfigOffsets.HIP]!!.toDouble()
		val lTh = STD_OFFSETS[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble()
		val lSn = STD_OFFSETS[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble()

		val n = 600 // 12.0 s @ 50 Hz
		val dt = 0.02
		val dtNs = 20_000_000L

		fun boneStateAt(t: Double): Pair<Array<Quaternion>, Array<Vector3>> {
			val torsoPitch: Double
			val thPitch: Double
			val shPitch: Double
			when {
				t < 2.0 -> {
					torsoPitch = 0.0
					thPitch = 0.0
					shPitch = 0.0
				}

				t < 5.0 -> {
					val s = 0.5 * (1.0 - cos(2.0 * PI * (t - 2.0) / 3.0))
					torsoPitch = -35.0 * s
					thPitch = 60.0 * s
					shPitch = -25.0 * s
				}

				t < 5.5 -> {
					torsoPitch = 0.0
					thPitch = 0.0
					shPitch = 0.0
				}

				t < 8.0 -> {
					val s = 0.5 * (1.0 - cos(2.0 * PI * (t - 5.5) / 2.5))
					torsoPitch = -55.0 * s
					thPitch = 8.0 * s
					shPitch = -5.0 * s
				}

				t < 8.5 -> {
					torsoPitch = 0.0
					thPitch = 0.0
					shPitch = 0.0
				}

				t < 11.0 -> {
					val s = 0.5 * (1.0 - cos(2.0 * PI * (t - 8.5) / 2.5))
					torsoPitch = -35.0 * s
					thPitch = 60.0 * s
					shPitch = -25.0 * s
				}

				else -> {
					torsoPitch = 0.0
					thPitch = 0.0
					shPitch = 0.0
				}
			}
			val qTorso = eulerYzxDeg(pitchDeg = torsoPitch, yawDeg = 0.0, rollDeg = 0.0)
			val qTh = eulerYzxDeg(pitchDeg = thPitch, yawDeg = 0.0, rollDeg = 0.0)
			val qSh = eulerYzxDeg(pitchDeg = shPitch, yawDeg = 0.0, rollDeg = 0.0)

			val uSh = qSh.sandwich(Vector3.POS_Y)
			val uTh = qTh.sandwich(Vector3.POS_Y)
			val uTo = qTorso.sandwich(Vector3.POS_Y)

			val pKnee = uSh * lSn.toFloat()
			val pHip = pKnee + uTh * lTh.toFloat()
			val pChestBase = pHip + uTo * (lHi + lWa).toFloat()
			val pNeck = pChestBase + uTo * lCh.toFloat()
			val pHmd = pNeck + Vector3(0f, neckLen.toFloat(), (-headShift).toFloat())

			val pMidSh = uSh * (0.5 * lSn).toFloat()
			val pMidTh = pKnee + uTh * (0.5 * lTh).toFloat()
			val pMidCh = pChestBase + uTo * (0.5 * lCh).toFloat()

			val quats = arrayOf(qTorso, qTorso, qTh, qTh, qSh, qSh)
			val positions = arrayOf(pHmd, pMidCh, pMidTh, pMidTh, pMidSh, pMidSh)
			return Pair(quats, positions)
		}

		val states = Array(n) { i -> boneStateAt(i * dt) }
		val cal = PhysicsProportionsCalibrator()
		cal.startCapture()
		var nowNs = 70_000_000_000L
		for (i in 0 until n) {
			val (quats, posCur) = states[i]
			val posPrev = states[max(0, i - 1)].second
			val posNext = states[min(n - 1, i + 1)].second
			val invDt2 = (1.0 / (dt * dt)).toFloat()

			head.position = posCur[0]
			head.setRotation(Quaternion.IDENTITY)
			setLastDataTickNs(head, nowNs)

			for (b in bodyTrackers.indices) {
				val tr = bodyTrackers[b]
				val qRaw = quats[b]
				tr.setRotation(qRaw)
				if (tr === viveHip) {
					tr.setAcceleration(Vector3.NULL)
				} else {
					val aWorld = (posNext[b] - posCur[b] * 2f + posPrev[b]) * invDt2
					val aSens = qRaw.inv().sandwich(aWorld)
					tr.setAcceleration(aSens)
				}
				setLastDataTickNs(tr, nowNs)
			}
			cal.captureTickFromSkeleton(skelM1, nowNs)
			nowNs += dtNs
		}

		val prop = cal.stopAndSolve(skelM1.humanPoseManager, yFloorM = 0.0)
		assertTrue(
			prop.ok,
			"Mixed-optical Vive HIP + 5 SlimeVR IMUs must solve cleanly without failing planted bouts: ${prop.message}",
		)
		assertTrue(prop.mountingAvailable, "Mixed-optical rig must solve SmartStand mounting cleanly")
		assertTrue(
			prop.swapCandidates.isEmpty(),
			"Zeroed optical HIP accel must not pollute assigned swap detection (got ${prop.swapCandidates})",
		)

		val warm = prop.solvedStrapWarmStart
		assertNotNull(warm, "Physical IMU edges must still emit strap warm-start map")
		val warmMap = warm!!
		assertTrue(warmMap.containsKey("L_TH->L_SH"), "Physical L_TH->L_SH edge must be present in warm-start")
		assertTrue(warmMap.containsKey("R_TH->R_SH"), "Physical R_TH->R_SH edge must be present in warm-start")

		val offs = prop.proposedMeters
		val expectedCold = OnlineTrackerPositionEstimator.buildAnatColdPriors(
			upperChestLen = offs[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble(),
			chestLen = offs[SkeletonConfigOffsets.CHEST]!!.toDouble(),
			waistLen = offs[SkeletonConfigOffsets.WAIST]!!.toDouble(),
			hipLen = STD_OFFSETS[SkeletonConfigOffsets.HIP]!!.toDouble(),
			upperLegLen = offs[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble(),
			lowerLegLen = offs[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble(),
			upperArmLen = STD_OFFSETS[SkeletonConfigOffsets.UPPER_ARM]!!.toDouble(),
			hipsWidth = offs[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble(),
			shouldersWidth = STD_OFFSETS[SkeletonConfigOffsets.SHOULDERS_WIDTH]!!.toDouble(),
		)
		val hipEdges = listOf(
			"HIP->L_TH" to 2,
			"HIP->R_TH" to 3,
			"HIP->CHEST" to IkDefaults.EDGE_HIP_CHEST_DIRECT,
		)
		for ((edgeName, edgeIdx) in hipEdges) {
			val solvedU = warmMap[edgeName]
			if (solvedU != null) {
				val coldU = expectedCold[edgeIdx]
				var maxDiff = 0.0
				for (c in 0 until 6) {
					val d = abs(solvedU[c] - coldU[c])
					if (d > maxDiff) maxDiff = d
				}
				assertTrue(
					maxDiff < 1e-3,
					"Optical-adjacent edge $edgeName must stay on cold prior without fitting fake zero accel (maxDiff=$maxDiff m)",
				)
			}
		}
	}

	@Test
	fun pillar6_highRateRecorderResolveFallbackController_blocksVivePucksAllowsControllers() {
		val head = makeHmd(140)
		val skel = makeSkeleton(listOf(head))

		val viveFoot = makeOptical6Dof(141, null, "HTC Vive Tracker Left Foot", "Vive Tracker Left Foot")
		val tundraWaist = makeOptical6Dof(142, null, "Tundra Tracker LHR-12345678", "Tundra Waist")
		val vivePuckLeft = makeOptical6Dof(143, null, "vive_tracker_left", "LHR-AABBCCDD")
		val steamCtrlLeft = makeOptical6Dof(144, null, "steam_ctrl_left", "SteamVR Left Controller")
		val steamCtrlRight = makeOptical6Dof(145, null, "steam_ctrl_right", "SteamVR Right Controller")

		val onlyPucks = listOf(head, viveFoot, tundraWaist, vivePuckLeft)
		assertNull(
			HighRateRecorder.resolveControllerTracker(skel, wantLeft = true, allTrackersOverride = onlyPucks),
			"resolveControllerTracker must strictly block Vive/Tundra foot and puck names",
		)
		assertNull(
			HighRateRecorder.resolveControllerTracker(skel, wantLeft = false, allTrackersOverride = onlyPucks),
			"resolveControllerTracker must strictly block Vive/Tundra foot and puck names for right hand",
		)

		val withControllers = listOf(head, viveFoot, tundraWaist, vivePuckLeft, steamCtrlLeft, steamCtrlRight)
		assertSame(
			steamCtrlLeft,
			HighRateRecorder.resolveControllerTracker(skel, wantLeft = true, allTrackersOverride = withControllers),
			"resolveControllerTracker must resolve steam_ctrl_left while ignoring Vive/Tundra pucks",
		)
		assertSame(
			steamCtrlRight,
			HighRateRecorder.resolveControllerTracker(skel, wantLeft = false, allTrackersOverride = withControllers),
			"resolveControllerTracker must resolve steam_ctrl_right while ignoring Vive/Tundra pucks",
		)
	}
}

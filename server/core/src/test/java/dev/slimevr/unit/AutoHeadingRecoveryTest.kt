package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.config.SkeletonConfigToggles
import dev.slimevr.tracking.processor.ik.AutoHeadingRecovery
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator
import dev.slimevr.tracking.processor.ik.HmdRecenterGuard
import dev.slimevr.tracking.processor.ik.IkHeadingConfig
import dev.slimevr.tracking.processor.ik.IkHeadingConfigManager
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.ik.IkMath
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
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.io.File
import java.nio.file.Path
import java.util.concurrent.CountDownLatch
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

class AutoHeadingRecoveryTest {

	/**
	 * Invariant: Retired TinyOri weights binary is absent from classpath, compact 25 s
	 * ringGaze5 (125 * 8 floats) and 1 s MIN_25HZ_WARM_FRAMES (25) constants hold, and
	 * HeadingSnapshot.oriObsDeg remains length-9 all-zero for API/JSON compatibility.
	 * Tier: Tier 1 (pure logic/state, parallel-safe, zero shared mutable state).
	 * Headroom budget: 1 CPU thread, < 64 MB RAM, 0 GPU VRAM.
	 */
	@Test
	fun testTinyOriRetiredResourceAbsentSnapshotAndConstants() {
		assertNull(
			AutoHeadingRecovery::class.java.getResourceAsStream("/ik/auto_heading_ori_weights.bin"),
			"Retired TinyOri weights resource /ik/auto_heading_ori_weights.bin must not exist on classpath",
		)
		assertEquals(125, AutoHeadingRecovery.RING_GAZE5_CAP)
		assertEquals(125, AutoHeadingRecovery.RING_5HZ_CAP)
		assertEquals(25, AutoHeadingRecovery.MIN_25HZ_WARM_FRAMES)

		val ah = AutoHeadingRecovery(OnlineTrackerPositionEstimator())
		assertEquals(AutoHeadingRecovery.RING_GAZE5_CAP * 8, ah.getRingGaze5CopyForTest().size)
		val snap = ah.refreshSnapshot()
		assertTrue(snap.enabled)
		assertTrue(snap.active)
		assertEquals("WARMING", snap.state)
		assertEquals(9, snap.oriObsDeg.size)
		for (k in 0 until 9) {
			assertEquals(0.0, snap.oriObsDeg[k], 0.0, "HeadingSnapshot.oriObsDeg[$k] must stay 0.0")
		}
	}

	@Test
	fun testNonUprightSafetyGateOutputsExactZero() {
		val dummySvf = AutoHeadingRecovery.Svf4HeadingResult(
			corObsDeg = DoubleArray(9) { 25.0 },
			maskObs = BooleanArray(9) { true },
			nodeInfo = DoubleArray(9) { 500.0 },
			chInfo = 500.0,
			uprightFrac = 0.30,
			meanEdgeR = 0.95,
			tstAcRms = 0.60,
			graphSolved = true,
		)
		val fused = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
			svf = dummySvf,
			upFrac = 0.30,
			calAcRms = 0.60,
			tstAcRms = 0.60,
		)
		assertFalse(fused.svfBandOk)
		for (i in 0 until 9) {
			assertEquals(0.0, fused.fusSafeDeg[i], 0.0, "Non-upright safety gate MUST output exact 0.00 deg when appliedYaw=0!")
			assertEquals(0.0, fused.fusObsDeg[i], 0.0)
		}

		// Non-upright posture with existing appliedYawDeg MUST hold exact appliedYawDeg with svfBandOk=false
		val heldYaw = doubleArrayOf(5.0, -4.0, 8.5, -7.0, 6.25, -3.5, 9.0, -11.0, 12.0)
		val nonUprightHold = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
			svf = dummySvf,
			upFrac = 0.20,
			calAcRms = 0.60,
			tstAcRms = 0.60,
			appliedYawDeg = heldYaw,
		)
		assertFalse(nonUprightHold.svfBandOk)
		for (i in 0 until 9) {
			assertEquals(heldYaw[i], nonUprightHold.fusSafeDeg[i], 0.0, "Non-upright posture HOLD must preserve appliedYawDeg[$i]")
			assertEquals(0.0, nonUprightHold.fusObsDeg[i], 0.0)
		}

		// Quiet standing (acRms < 0.20) must NOT trust SVF4 accel band
		val quietFused = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
			svf = dummySvf.copy(uprightFrac = 0.95, tstAcRms = 0.05),
			upFrac = 0.95,
			calAcRms = 0.05,
			tstAcRms = 0.05,
		)
		assertTrue(!quietFused.svfBandOk)
		for (i in 0 until 9) {
			assertEquals(0.0, quietFused.fusSafeDeg[i], 0.0)
		}

		// Toggle OFF zeroes applied yaw immediately
		val ah = AutoHeadingRecovery(OnlineTrackerPositionEstimator())
		ah.setEnabledState(false)
		assertTrue(!ah.isApplyingLive())
		for (i in 0 until 9) {
			assertEquals(0f, ah.getAppliedYawRad(i), 0f)
		}
	}

	@Test
	fun testFusSafeV2SidewaysHeadLookProducesZeroFalseRoomDrift() {
		// Pure-physics SVF4 arbiter: quiet (!svfBandOk) OR active sub-deadband (+/-0.40 deg) noise
		// must output exact 0.000 deg regardless of sideways gaze state.
		for (signVal in doubleArrayOf(1.0, -1.0)) {
			val svfQuiet = AutoHeadingRecovery.Svf4HeadingResult(
				corObsDeg = DoubleArray(9) { 0.35 * signVal },
				maskObs = BooleanArray(9) { true },
				nodeInfo = DoubleArray(9) { 120.0 },
				chInfo = 60.0,
				uprightFrac = 0.95,
				meanEdgeR = 0.70,
				tstAcRms = 0.12,
				graphSolved = true,
			)
			for (gaze in booleanArrayOf(false, true)) {
				val resQuiet = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
					svf = svfQuiet,
					upFrac = 0.95,
					calAcRms = 0.55,
					tstAcRms = 0.12,
					sidewaysGazeActive = gaze,
				)
				for (k in 0 until 9) {
					assertEquals(0.0, resQuiet.fusSafeDeg[k], 0.0, "Quiet SVF4 must reject sideways head-look room drift (gaze=$gaze)")
				}
			}

			val svfActiveNoisy = AutoHeadingRecovery.Svf4HeadingResult(
				corObsDeg = DoubleArray(9) { 0.40 * signVal },
				maskObs = BooleanArray(9) { true },
				nodeInfo = DoubleArray(9) { 600.0 },
				chInfo = 600.0,
				uprightFrac = 0.95,
				meanEdgeR = 0.94,
				tstAcRms = 0.55,
				graphSolved = true,
			)
			for (gaze in booleanArrayOf(false, true)) {
				val resActive = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
					svf = svfActiveNoisy,
					upFrac = 0.95,
					calAcRms = 0.55,
					tstAcRms = 0.55,
					sidewaysGazeActive = gaze,
				)
				for (k in 0 until 9) {
					assertEquals(0.0, resActive.fusSafeDeg[k], 0.0, "Active SVF4 with 0.4 deg noise must stay exact 0.0 (gaze=$gaze)")
				}
			}
		}
	}

	@Test
	fun testApplyDownstreamPreservesRotationOffsetZeroFootFlipAndHeightJump() {
		// Regression test for P0 #1 (double rotationOffset bug in rotateBoneYaw):
		// Applying non-zero yaw on HIP, L/R_LOWER_LEG (and L/R_FOOT with NO foot IMUs!)
		// MUST preserve pitch/roll (< 0.01 deg) and foot/hip Y height (0.0000 mm jump)!
		val nikkiOffsets = mapOf(
			SkeletonConfigOffsets.HEAD to 0.14266f,
			SkeletonConfigOffsets.NECK to 0.07949f,
			SkeletonConfigOffsets.UPPER_CHEST to 0.19991f,
			SkeletonConfigOffsets.CHEST to 0.19991f,
			SkeletonConfigOffsets.WAIST to 0.18464f,
			SkeletonConfigOffsets.HIP to 0.041122817f,
			SkeletonConfigOffsets.UPPER_LEG to 0.41781f,
			SkeletonConfigOffsets.LOWER_LEG to 0.50828f,
			SkeletonConfigOffsets.FOOT_LENGTH to 0.05f,
			SkeletonConfigOffsets.FOOT_SHIFT to -0.05f,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.26f,
		)

		fun makeT(id: Int, pos: TrackerPosition, isHmd: Boolean = false): Tracker = Tracker(
			device = null,
			id = id,
			name = pos.name,
			trackerPosition = pos,
			hasPosition = isHmd,
			hasRotation = true,
			hasAcceleration = !isHmd,
			isHmd = isHmd,
			allowReset = !isHmd,
			allowMounting = !isHmd,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			if (isHmd) position = Vector3(0f, 1.65f, 0f)
			setRotation(Quaternion.IDENTITY)
		}

		// Strictly 9 IMUs + HEAD (NO foot trackers -> leftFootBone/rightFootBone inherit shin rotation!)
		val trackers = listOf(
			makeT(0, TrackerPosition.HEAD, isHmd = true),
			makeT(1, TrackerPosition.HIP),
			makeT(2, TrackerPosition.WAIST),
			makeT(3, TrackerPosition.CHEST),
			makeT(4, TrackerPosition.LEFT_UPPER_LEG),
			makeT(5, TrackerPosition.RIGHT_UPPER_LEG),
			makeT(6, TrackerPosition.LEFT_LOWER_LEG),
			makeT(7, TrackerPosition.RIGHT_LOWER_LEG),
			makeT(8, TrackerPosition.LEFT_UPPER_ARM),
			makeT(9, TrackerPosition.RIGHT_UPPER_ARM),
		)

		val hpm = HumanPoseManager(trackers, nikkiOffsets)
		val skel = hpm.skeleton
		skel.analyticalSpine.enabled = false
		skel.legTweaks.enabled = false
		assertTrue(skel.leftLowerLegBone.length > 0.50f, "Expected configured lowerLeg length")
		assertTrue(skel.leftFootBone.length > 0.04f, "Expected configured foot length with +90 deg rotationOffset")

		// 1. Baseline frame with 0.0 deg AutoHeading yaw
		skel.ikHeadingManager.autoHeading.setAppliedYawDegForTest(DoubleArray(9))
		skel.updatePose()
		val baseLFootY = skel.leftFootBone.getTailPosition().y
		val baseRFootY = skel.rightFootBone.getTailPosition().y
		val baseLKneeY = skel.leftLowerLegBone.getPosition().y
		val baseRKneeY = skel.rightLowerLegBone.getPosition().y
		val baseHipY = skel.hipBone.getTailPosition().y
		val baseBones = arrayOf(
			skel.leftFootBone,
			skel.rightFootBone,
			skel.leftLowerLegBone,
			skel.rightLowerLegBone,
			skel.leftHipBone,
			skel.rightHipBone,
		)
		val baseLocalRots = Array(baseBones.size) { baseBones[it].getGlobalRotation() }

		// 2. Apply non-zero yaw on HIP (+5 deg), L_SHIN (+8 deg), R_SHIN (-6 deg)
		val yawDeg = doubleArrayOf(5.0, 0.0, 0.0, 0.0, 0.0, 8.0, -6.0, 0.0, 0.0)
		val expectedBoneYaw = doubleArrayOf(8.0, -6.0, 8.0, -6.0, 5.0, 5.0)
		skel.ikHeadingManager.autoHeading.setTargetSafeDegForTest(yawDeg)
		skel.ikHeadingManager.autoHeading.setAppliedYawDegForTest(yawDeg)
		skel.updatePose()

		// Height jump MUST be 0.0000 mm (under 0.01 mm) on feet, knees, and hip!
		assertTrue(abs(skel.leftFootBone.getTailPosition().y - baseLFootY) * 1000f < 0.01f, "Left foot height jumped!")
		assertTrue(abs(skel.rightFootBone.getTailPosition().y - baseRFootY) * 1000f < 0.01f, "Right foot height jumped!")
		assertTrue(abs(skel.leftLowerLegBone.getPosition().y - baseLKneeY) * 1000f < 0.01f, "Left knee height jumped!")
		assertTrue(abs(skel.rightLowerLegBone.getPosition().y - baseRKneeY) * 1000f < 0.01f, "Right knee height jumped!")
		assertTrue(abs(skel.hipBone.getTailPosition().y - baseHipY) * 1000f < 0.01f, "Hip height jumped!")

		// Shin-to-foot vertical length must stay exact 0.50828 m (never collapsed to 0.4657 m!)
		val lShinToFoot = (skel.leftFootBone.getTailPosition() - skel.leftLowerLegBone.getPosition()).len()
		val rShinToFoot = (skel.rightFootBone.getTailPosition() - skel.rightLowerLegBone.getPosition()).len()
		assertEquals(0.50828f, lShinToFoot, 0.0001f)
		assertEquals(0.50828f, rShinToFoot, 0.0001f)

		// Each bone's rotation MUST differ from baseline ONLY by exact world Y yaw (< 0.01 deg pitch/roll distortion)!
		for (i in baseBones.indices) {
			val qExp = (
				EulerAngles(EulerOrder.YZX, 0f, Math.toRadians(expectedBoneYaw[i]).toFloat(), 0f).toQuaternion() *
					baseLocalRots[i]
				).unit()
			val qAct = baseBones[i].getGlobalRotation().unit()
			// Compute relative angle in Double via atan2 to avoid float32 acos(1 - 1 ULP) = 0.0396 deg singularity!
			val ex = qExp.x.toDouble()
			val ey = qExp.y.toDouble()
			val ez = qExp.z.toDouble()
			val ew = qExp.w.toDouble()
			val ax = qAct.x.toDouble()
			val ay = qAct.y.toDouble()
			val az = qAct.z.toDouble()
			val aw = qAct.w.toDouble()
			val rw = abs(ew * aw + ex * ax + ey * ay + ez * az)
			val rx = ew * ax - ex * aw - ey * az + ez * ay
			val ry = ew * ay + ex * az - ey * aw - ez * ax
			val rz = ew * az - ex * ay + ey * ax - ez * aw
			val errDeg = 2.0 * kotlin.math.atan2(kotlin.math.sqrt(rx * rx + ry * ry + rz * rz), rw) * (180.0 / PI)
			assertTrue(
				errDeg < 0.01,
				"Bone ${baseBones[i].boneType} suffered $errDeg deg non-yaw distortion (double rotationOffset regression!)",
			)
		}
	}

	@Test
	fun testSidewaysHeadGuardBlocksSvfRoomMedLeakAndMheSnapsToZero() {
		// Regression test for P0 #2 (t=269.74 s +8.03 deg false multi-bone jump & 45 s MHE tail)
		val svfNoisyRoom = AutoHeadingRecovery.Svf4HeadingResult(
			corObsDeg = doubleArrayOf(8.03, 8.03, 8.03, 8.03, 8.03, 8.03, 8.03, 8.03, 8.03),
			maskObs = BooleanArray(9) { true },
			nodeInfo = DoubleArray(9) { 120.0 }, // below MIN_EDGE_INFO = 180.0
			chInfo = 110.0, // below MIN_EDGE_INFO = 180.0
			uprightFrac = 0.95,
			meanEdgeR = 0.90,
			tstAcRms = 0.50,
			graphSolved = true,
		)
		val fused = AutoHeadingRecovery.arbitrateSvf4PurePhysics(svfNoisyRoom, 0.95, 0.50, 0.50)
		for (k in 0 until 9) {
			assertEquals(0.0, fused.fusSafeDeg[k], 0.0, "Uncorroborated svfRoomMed=+8.03 leaked to IMU $k!")
		}

		// Verify MHE snap-to-zero deadband (< 0.05 deg snaps immediately to 0.0f when target == 0)
		val ah = AutoHeadingRecovery(OnlineTrackerPositionEstimator())
		ah.setAppliedYawDegForTest(DoubleArray(9) { 0.04 })
		ah.setTargetSafeDegForTest(DoubleArray(9) { 0.0 })
		ah.stepMheDtForTest(0.02)
		for (k in 0 until 9) {
			assertEquals(0f, ah.getAppliedYawRad(k), 0f, "MHE failed to snap < 0.05 deg tail to exact 0.0f!")
		}

		// Replay real rec_2026-11-23_214714.slimebin (t=240..273 s covering exact 269.74 s jump window!)
		val rec214714 = File(
			"E:/Development/SlimeVR/Inverse Kinematic Heading Recovery/sessions_highrate/rec_2026-11-23_214714.slimebin",
		)
		assumeTrue(rec214714.exists(), "Local recording not present: ${rec214714.path}")
		run {
			val sl = SlimebinTestCache.loadSlice(rec214714, 186.0, 272.5, stride = 3)
			val strap = OnlineTrackerPositionEstimator()
			val ahReplay = AutoHeadingRecovery(strap)
			val qImu = Array(9) { Quaternion.IDENTITY }
			val aW = DoubleArray(27)
			val rA = DoubleArray(81)
			val pH = DoubleArray(3)
			var last5T = -1.0
			var last25T = -1.0
			var lastInfT = -1.0
			var prevT = -1.0
			var maxJump269 = 0.0

			for (f in sl.t.indices) {
				val tSec = sl.t[f]
				val dt = if (prevT < 0.0) 0.018 else (tSec - prevT).coerceIn(0.001, 0.1)
				prevT = tSec
				val ph = sl.pHmd[f]
				val qh = sl.qHmd[f]
				pH[0] = ph.x.toDouble()
				pH[1] = ph.y.toDouble()
				pH[2] = ph.z.toDouble()
				val qaFlat = sl.qAdjFlat[f]
				val arFlat = sl.aRawFlat[f]
				for (j in 0 until 9) {
					val qOff = j * 4
					val aOff = j * 3
					val qa = Quaternion(qaFlat[qOff + 3], qaFlat[qOff], qaFlat[qOff + 1], qaFlat[qOff + 2]).unit()
					qImu[j] = qa
					IkMath.quatToMat3(qa, rA, j * 9)
					aW[aOff + 0] = arFlat[aOff + 0].toDouble()
					aW[aOff + 1] = arFlat[aOff + 1].toDouble()
					aW[aOff + 2] = arFlat[aOff + 2].toDouble()
				}
				strap.stepDirect(dt, aW, rA, pH)
				val p5 = last5T < 0.0 || (tSec - last5T) >= 0.195
				val p25 = last25T < 0.0 || (tSec - last25T) >= 0.039
				if (p5) last5T = tSec
				if (p25) last25T = tSec
				ahReplay.ingestDirect5HzAnd25Hz(qImu, ph, qh, ph, Quaternion.IDENTITY, ph, Quaternion.IDENTITY, p5, p25, dt)
				if (tSec >= 245.0 && (lastInfT < 0.0 || (tSec - lastInfT) >= 3.5)) {
					lastInfT = tSec
					val snap = ahReplay.runInferenceCycleOnce()
					if (tSec in 265.0..272.5) {
						for (k in 0 until 9) maxJump269 = max(maxJump269, abs(snap.targetSafeDeg[k]))
					}
				}
			}
			println("[AutoHeadingRecoveryTest] 214714 replay (265..272.5 s) max targetSafeDeg = ${"%.2f".format(maxJump269)} deg")
			assertTrue(maxJump269 < 4.0, "214714 t~269.74s leaked false jump: maxJump269=$maxJump269 deg")
		}
	}

	@Test
	fun testUnmountedTrackerPositionEstimatorGuardAndCorruptedConfigSanitization(@TempDir tmpDir: Path) {
		// 1. IkHeadingConfigManager.load() must reject NaN, ||u|| > 0.45 m, and radial > 0.22 m
		val cfgPath = tmpDir.resolve("ik_heading_config.yml")
		val cfgMgr = IkHeadingConfigManager(cfgPath)
		val badRadial = LinkedHashMap<String, List<Double>>()
		for (ed in OnlineTrackerPositionEstimator.EDGES) {
			badRadial[ed.name] = listOf(0.25, 0.0, 0.25, 0.0, 0.10, 0.0) // radial = 0.35 m > 0.22 m!
		}
		cfgMgr.save(IkHeadingConfig(savedStrapOffsets = badRadial, savedStrapTimestampMs = 12345L))
		val reloaded = cfgMgr.load()
		assertTrue(reloaded.savedStrapOffsets.isEmpty(), "Out-of-bounds radial strap offsets must be discarded on load!")
		assertEquals(0L, reloaded.savedStrapTimestampMs)

		// 2. Corrupted 21:43:12 pre-reset offsets (within 0.22 m radial, but 12-29 cm off nominal!) must be rejected by loadWarmStart & cleared by IkHeadingManager
		val poisoned214312 = linkedMapOf(
			"HIP->WAIST" to listOf(0.0179, 0.0023, 0.0569, 0.0158, -0.0084, 0.0589),
			"WAIST->CHEST" to listOf(0.0196, 0.0219, 0.0599, 0.0170, -0.0326, 0.0522),
			"HIP->L_TH" to listOf(-0.0112, -0.0011, 0.0539, -0.0009, 0.0652, 0.0366),
			"HIP->R_TH" to listOf(0.0509, 0.0053, 0.0569, 0.0330, 0.0708, 0.0215),
			"L_TH->L_SH" to listOf(0.0115, -0.0528, 0.0367, 0.0529, 0.1840, -0.0005),
			"R_TH->R_SH" to listOf(0.0218, 0.0626, 0.0268, -0.0415, 0.1621, 0.0235),
			"CH->L_UA" to listOf(-0.0322, 0.0022, 0.0422, 0.0576, 0.0988, 0.0078),
			"CH->R_UA" to listOf(0.0533, 0.0015, 0.0375, -0.0266, 0.0865, 0.0457),
		)
		cfgMgr.save(IkHeadingConfig(savedStrapOffsets = poisoned214312, savedStrapTimestampMs = 99999L))

		val trackers = listOf(
			Tracker(device = null, id = 0, name = "H", trackerPosition = TrackerPosition.HEAD, hasPosition = true, hasRotation = true, isHmd = true, trackRotDirection = false),
			Tracker(device = null, id = 1, name = "HIP", trackerPosition = TrackerPosition.HIP, hasRotation = true, hasAcceleration = true, allowReset = true, allowMounting = true, needReset = true, trackRotDirection = false),
			Tracker(device = null, id = 2, name = "W", trackerPosition = TrackerPosition.WAIST, hasRotation = true, hasAcceleration = true, allowReset = true, allowMounting = true, needReset = true, trackRotDirection = false),
			Tracker(device = null, id = 3, name = "C", trackerPosition = TrackerPosition.CHEST, hasRotation = true, hasAcceleration = true, allowReset = true, allowMounting = true, needReset = true, trackRotDirection = false),
			Tracker(device = null, id = 4, name = "LT", trackerPosition = TrackerPosition.LEFT_UPPER_LEG, hasRotation = true, hasAcceleration = true, allowReset = true, allowMounting = true, needReset = true, trackRotDirection = false),
			Tracker(device = null, id = 5, name = "RT", trackerPosition = TrackerPosition.RIGHT_UPPER_LEG, hasRotation = true, hasAcceleration = true, allowReset = true, allowMounting = true, needReset = true, trackRotDirection = false),
			Tracker(device = null, id = 6, name = "LS", trackerPosition = TrackerPosition.LEFT_LOWER_LEG, hasRotation = true, hasAcceleration = true, allowReset = true, allowMounting = true, needReset = true, trackRotDirection = false),
			Tracker(device = null, id = 7, name = "RS", trackerPosition = TrackerPosition.RIGHT_LOWER_LEG, hasRotation = true, hasAcceleration = true, allowReset = true, allowMounting = true, needReset = true, trackRotDirection = false),
			Tracker(device = null, id = 8, name = "LA", trackerPosition = TrackerPosition.LEFT_UPPER_ARM, hasRotation = true, hasAcceleration = true, allowReset = true, allowMounting = true, needReset = true, trackRotDirection = false),
			Tracker(device = null, id = 9, name = "RA", trackerPosition = TrackerPosition.RIGHT_UPPER_ARM, hasRotation = true, hasAcceleration = true, allowReset = true, allowMounting = true, needReset = true, trackRotDirection = false),
		).onEach { it.status = TrackerStatus.OK }

		val hpm = HumanPoseManager(trackers)
		val skel = HumanSkeleton(hpm, trackers)
		val mgr = IkHeadingManager(skel, configPath = cfgPath, startBackgroundWorker = false)
		try {
			assertFalse(mgr.trackerPositionEstimator.warmStarted, "Poisoned 21:43:12 warm-start must be rejected!")
			assertTrue(mgr.configManager.config.savedStrapOffsets.isEmpty(), "Rejected warm-start must be auto-cleared on disk!")
			assertTrue(mgr.trackerPositionEstimator.lastSnapshot.waitingForReset, "Fresh session must start in waitingForReset=true")

			// Feeding live frames BEFORE any reset must NOT ingest or accumulate Gram!
			var tNs = 1_000_000_000L
			repeat(200) {
				assertFalse(mgr.trackerPositionEstimator.updateFromSkeleton(skel, tNs))
				tNs += 20_000_000L
			}
			assertEquals(0L, mgr.trackerPositionEstimator.nUpdates)
			assertEquals(0, mgr.trackerPositionEstimator.nGreenEdges())

			// Even after onMountingReset(), if any tracker still has needReset=true, ingestion stays blocked!
			mgr.onMountingReset()
			assertFalse(mgr.trackerPositionEstimator.lastSnapshot.waitingForReset)
			assertFalse(mgr.trackerPositionEstimator.updateFromSkeleton(skel, tNs))
			assertEquals(0L, mgr.trackerPositionEstimator.nUpdates)

			// Once needReset is cleared on all trackers, ingestion activates cleanly!
			trackers.forEach { it.needReset = false }
			tNs += 20_000_000L
			mgr.trackerPositionEstimator.updateFromSkeleton(skel, tNs) // initializes SVF4
			assertFalse(mgr.trackerPositionEstimator.lastSnapshot.waitingForReset)
		} finally {
			mgr.shutdown()
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testFactorGraphBridgesBrokenWaistReconcilesCycleAndPreservesSidewaysSafety() {
		val d2r = PI / 180.0
		// 1. Broken WAIST->CHEST (E1 inf=55 < 180) in 9T is bridged automatically via simultaneous E8 (HIP->CHEST)
		val dBrokenE1 = doubleArrayOf(
			1.0 * d2r, // E0: HIP->WAIST
			99.0 * d2r, // E1: broken
			4.0 * d2r, // E2: HIP->L_TH
			-2.0 * d2r, // E3: HIP->R_TH
			1.0 * d2r, // E4: L_TH->L_SH
			-1.0 * d2r, // E5: R_TH->R_SH
			2.0 * d2r, // E6: CHEST->L_UA
			-3.0 * d2r, // E7: CHEST->R_UA
			5.0 * d2r, // E8: HIP->CHEST (+5 -> HIP = CHEST - 5)
		)
		val infBrokenE1 = doubleArrayOf(500.0, 55.0, 600.0, 600.0, 600.0, 600.0, 500.0, 500.0, 650.0)
		val svfBridge = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = dBrokenE1,
			infTst = infBrokenE1,
			rTst = DoubleArray(9) { 0.96 },
			dChTst = 15.0 * d2r,
			infChTst = 500.0,
			calLocked = false,
			calEdgeLocked = BooleanArray(9) { true },
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = DoubleArray(9) { 500.0 },
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 500.0,
			upFrac = 0.98,
			tstAcRms = 0.55,
		)
		assertTrue(svfBridge.graphSolved)
		assertTrue(svfBridge.maskObs[0] && svfBridge.maskObs[1] && svfBridge.maskObs[3] && svfBridge.maskObs[5])
		assertEquals(15.0, svfBridge.corObsDeg[2], 1e-6) // CHEST
		assertEquals(10.0, svfBridge.corObsDeg[0], 1e-6) // HIP bridged via E8 = 15 - 5 = 10
		assertEquals(11.0, svfBridge.corObsDeg[1], 1e-6) // WAIST bridged via HIP + E0 = 10 + 1 = 11
		assertEquals(14.0, svfBridge.corObsDeg[3], 1e-6) // L_TH = 10 + 4 = 14
		assertEquals(15.0, svfBridge.corObsDeg[5], 1e-6) // L_SH = 14 + 1 = 15

		// 2. Closed (HIP-WAIST-CHEST) cycle outlier reconciliation on S^1
		val dCycle = dBrokenE1.copyOf().apply {
			this[0] = 14.0 * d2r
			this[1] = 3.0 * d2r
			this[8] = 5.0 * d2r
		}
		val infCycle = doubleArrayOf(195.0, 650.0, 600.0, 600.0, 600.0, 600.0, 500.0, 500.0, 700.0)
		val rCycle = DoubleArray(9) { 0.96 }.apply { this[0] = 0.78 }
		val svfCycle = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = dCycle,
			infTst = infCycle,
			rTst = rCycle,
			dChTst = 15.0 * d2r,
			infChTst = 500.0,
			calLocked = false,
			calEdgeLocked = BooleanArray(9) { true },
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = DoubleArray(9) { 500.0 },
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 500.0,
			upFrac = 0.98,
			tstAcRms = 0.55,
		)
		assertTrue(abs(svfCycle.corObsDeg[0] - 10.0) < 1.2, "Strong E8 + E1 should resist weak E0 cycle outlier (got ${svfCycle.corObsDeg[0]})")
	}

	@Test
	fun testTrackBChestComWarmupResetAndCoherenceGuards() {
		// 1. CoM [0.25, 0.90] Hz filter obeys 2.0 s warmup and resets cleanly on onYawReset / resetCold
		val strap = OnlineTrackerPositionEstimator()
		val aW = DoubleArray(27)
		val rA = DoubleArray(81) { idx -> if (idx % 9 in setOf(0, 4, 8)) 1.0 else 0.0 }
		val pH = DoubleArray(3)
		for (i in 0 until 45) { // 45 * 0.04 = 1.80 s (> 1.5s SVF warmup, < 2.0s CoM warmup)
			strap.stepDirect(0.04, aW, rA, pH)
		}
		assertTrue(strap.svfValid, "SVF4 should be valid after 1.8 s")
		assertFalse(strap.comValid, "CoM [0.25, 0.90] Hz filter must remain invalid before 2.0 s warmup")
		for (i in 0 until 10) {
			strap.stepDirect(0.04, aW, rA, pH)
		}
		assertTrue(strap.comValid, "CoM filter should become valid after > 2.0 s warmup")
		strap.onYawReset()
		assertFalse(strap.comValid, "onYawReset must clear comValid and restart 2.0 s warmup")

		// 2. Dual-band CHEST fusion rejects low-correlation / low-info / large-disagreement CoM cues
		val zerosE = DoubleArray(9)
		val infE = DoubleArray(9)
		val rE = DoubleArray(9)
		val resGood = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = zerosE,
			infTst = infE,
			rTst = rE,
			dChTst = Math.toRadians(-14.0),
			infChTst = 300.0,
			calLocked = false,
			calEdgeLocked = BooleanArray(9),
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = DoubleArray(9),
			calChLocked = false,
			calChYaw = 0.0,
			calChInfo = 0.0,
			upFrac = 0.95,
			tstAcRms = 0.50,
			dChComRad = Math.toRadians(-12.0),
			infChCom = 150.0,
			rChCom = 0.98,
			chComOk = true,
		)
		// Weighted average: (-14*300 + -12*300) / 600 = -13.0 deg; nodeInfo[2] = 600.0
		assertEquals(-13.0, resGood.corObsDeg[2], 0.05)
		assertEquals(600.0, resGood.nodeInfo[2], 0.1)

		// Large disagreement (> 10 deg) must NOT alter CHEST 3 Hz anchor or inflate nodeInfo
		val resDisagree = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = zerosE,
			infTst = infE,
			rTst = rE,
			dChTst = Math.toRadians(-14.0),
			infChTst = 300.0,
			calLocked = false,
			calEdgeLocked = BooleanArray(9),
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = DoubleArray(9),
			calChLocked = false,
			calChYaw = 0.0,
			calChInfo = 0.0,
			upFrac = 0.95,
			tstAcRms = 0.50,
			dChComRad = Math.toRadians(25.0),
			infChCom = 200.0,
			rChCom = 0.98,
			chComOk = true,
		)
		assertEquals(-14.0, resDisagree.corObsDeg[2], 0.01)
		assertEquals(300.0, resDisagree.nodeInfo[2], 0.1)
	}

	@Test
	fun testPostAutoHeadingExtendedKneeAndSpineRecomputeAndPauseImmunity() {
		val offsets = mapOf(
			SkeletonConfigOffsets.HEAD to 0.14266f,
			SkeletonConfigOffsets.NECK to 0.07949f,
			SkeletonConfigOffsets.UPPER_CHEST to 0.19991f,
			SkeletonConfigOffsets.CHEST to 0.19991f,
			SkeletonConfigOffsets.WAIST to 0.18464f,
			SkeletonConfigOffsets.HIP to 0.04112f,
			SkeletonConfigOffsets.UPPER_LEG to 0.41781f,
			SkeletonConfigOffsets.LOWER_LEG to 0.50828f,
			SkeletonConfigOffsets.UPPER_ARM to 0.31701f,
			SkeletonConfigOffsets.LOWER_ARM to 0.29422f,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.26f,
			SkeletonConfigOffsets.SHOULDERS_WIDTH to 0.35f,
		)
		fun mkTracker(id: Int, pos: TrackerPosition, isHmd: Boolean = false): Tracker = Tracker(
			device = null,
			id = id,
			name = "b1-${pos.name}",
			trackerPosition = pos,
			hasPosition = isHmd,
			hasRotation = true,
			hasAcceleration = !isHmd,
			isHmd = isHmd,
			allowReset = false,
			allowMounting = false,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			if (isHmd) position = Vector3(0f, 1.60f, 0f)
			setRotation(Quaternion.IDENTITY)
		}
		fun wrapDeg(d: Double): Double {
			var x = (d + 180.0) % 360.0
			if (x < 0.0) x += 360.0
			return x - 180.0
		}
		fun fwdYawDeg(q: Quaternion): Double {
			val v = q.sandwich(Vector3(0f, 0f, -1f))
			return atan2(-v.x.toDouble(), -v.z.toDouble()) * (180.0 / PI)
		}
		fun maxBoneErrMm(skel: HumanSkeleton): Double {
			val bones = arrayOf(
				skel.headBone, skel.neckBone, skel.upperChestBone, skel.chestBone,
				skel.waistBone, skel.hipBone, skel.leftHipBone, skel.rightHipBone,
				skel.leftUpperLegBone, skel.leftKneeTrackerBone, skel.leftLowerLegBone,
				skel.rightUpperLegBone, skel.rightKneeTrackerBone, skel.rightLowerLegBone,
			)
			var mx = 0.0
			for (b in bones) {
				mx = max(mx, abs((b.getTailPosition() - b.getPosition()).len() - b.length).toDouble() * 1000.0)
			}
			return mx
		}

		// 1. Extended knee opposite thigh (-18.5) vs shin (+15.0) AutoHeading yaw must match pre-rotated ref (< 0.1 deg, 0.000 mm stretch)
		val rawAh = listOf(
			mkTracker(0, TrackerPosition.HEAD, isHmd = true),
			mkTracker(1, TrackerPosition.HIP),
			mkTracker(2, TrackerPosition.WAIST),
			mkTracker(3, TrackerPosition.CHEST),
			mkTracker(4, TrackerPosition.LEFT_UPPER_LEG),
			mkTracker(5, TrackerPosition.RIGHT_UPPER_LEG),
			mkTracker(6, TrackerPosition.LEFT_LOWER_LEG),
			mkTracker(7, TrackerPosition.RIGHT_LOWER_LEG),
			mkTracker(8, TrackerPosition.LEFT_UPPER_ARM),
			mkTracker(9, TrackerPosition.RIGHT_UPPER_ARM),
		)
		val rawRef = List(rawAh.size) { i ->
			mkTracker(100 + i, rawAh[i].trackerPosition!!, isHmd = rawAh[i].isHmd)
		}

		val hpmAh = HumanPoseManager(rawAh, offsets)
		val skelAh = hpmAh.skeleton
		skelAh.legTweaks.enabled = false
		skelAh.analyticalSpine.enabled = false
		skelAh.updateToggleState(SkeletonConfigToggles.EXTENDED_KNEE_MODEL, true)

		val hpmRef = HumanPoseManager(rawRef, offsets)
		val skelRef = hpmRef.skeleton
		skelRef.legTweaks.enabled = false
		skelRef.analyticalSpine.enabled = false
		skelRef.updateToggleState(SkeletonConfigToggles.EXTENDED_KNEE_MODEL, true)

		try {
			val qHead = EulerAngles(EulerOrder.YZX, 0.05f, 0.40f, -0.04f).toQuaternion().unit()
			val qHip = EulerAngles(EulerOrder.YZX, -0.10f, 0.35f, 0.05f).toQuaternion().unit()
			val qWaist = EulerAngles(EulerOrder.YZX, -0.12f, 0.38f, 0.03f).toQuaternion().unit()
			val qChest = EulerAngles(EulerOrder.YZX, -0.15f, 0.42f, 0.02f).toQuaternion().unit()
			val qLThigh = EulerAngles(EulerOrder.YZX, -0.45f, 0.25f, 0.18f).toQuaternion().unit()
			val qRThigh = EulerAngles(EulerOrder.YZX, -0.20f, 0.45f, -0.10f).toQuaternion().unit()
			val qLShin = EulerAngles(EulerOrder.YZX, 0.35f, 0.10f, -0.08f).toQuaternion().unit()
			val qRShin = EulerAngles(EulerOrder.YZX, 0.25f, 0.50f, 0.05f).toQuaternion().unit()
			val qUA = EulerAngles(EulerOrder.YZX, 0.1f, 0.4f, 0.1f).toQuaternion().unit()

			val rots = arrayOf(qHead, qHip, qWaist, qChest, qLThigh, qRThigh, qLShin, qRShin, qUA, qUA)
			for (i in rots.indices) {
				rawAh[i].setRotation(rots[i])
				rawRef[i].setRotation(rots[i])
			}

			val yawDeg = doubleArrayOf(-20.0, -40.0, +10.5, -18.5, -9.0, +15.0, -4.0, -5.0, +12.0)
			for (j in 0 until 9) {
				val qYaw = Quaternion.fromRotationVector(0f, Math.toRadians(yawDeg[j]).toFloat(), 0f)
				rawRef[1 + j].setRotation((qYaw * rots[1 + j]).unit())
			}

			skelAh.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(autoHeadingEnabled = true, rigidSpineIkEnabled = false),
			)
			skelAh.ikHeadingManager.autoHeading.setAppliedYawDegForTest(yawDeg)
			skelAh.updatePose()

			skelRef.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(autoHeadingEnabled = false, rigidSpineIkEnabled = false),
			)
			skelRef.updatePose()

			val lKneeBoneYawAh = fwdYawDeg(skelAh.leftKneeTrackerBone.getGlobalRotation() * skelAh.leftKneeTrackerBone.rotationOffset.inv())
			val lKneeBoneYawRef = fwdYawDeg(skelRef.leftKneeTrackerBone.getGlobalRotation() * skelRef.leftKneeTrackerBone.rotationOffset.inv())
			val lKneeTrkAh = skelAh.computedLeftKneeTracker!!
			val lKneeTrkRef = skelRef.computedLeftKneeTracker!!
			val diffBone = abs(wrapDeg(lKneeBoneYawAh - lKneeBoneYawRef))
			val diffTrk = abs(wrapDeg(fwdYawDeg(lKneeTrkAh.getRotation()) - fwdYawDeg(lKneeTrkRef.getRotation())))
			assertTrue(diffBone < 0.1, "Post-AutoHeading extendedKnee bone yaw diverged from ground truth by $diffBone deg")
			assertTrue(diffTrk < 0.1, "Post-AutoHeading extendedKnee computed tracker diverged by $diffTrk deg")
			assertTrue(maxBoneErrMm(skelAh) < 0.001, "Bone stretch violation: ${maxBoneErrMm(skelAh)} mm")
			// Hard Law #4: raw tracker rotations never mutated by downstream apply
			assertEquals(qLThigh, rawAh[4].getRotation())
			assertEquals(qLShin, rawAh[6].getRotation())

			// 2. pauseTracking = true must produce 0.0000 deg compounding across 100 ticks
			val lKneePaused = skelAh.leftKneeTrackerBone.getGlobalRotation()
			hpmAh.setPauseTracking(true, "unit-test")
			repeat(100) {
				hpmAh.update()
			}
			val rotAfterPause = skelAh.leftKneeTrackerBone.getGlobalRotation()
			val dotPause = abs((lKneePaused.inv() * rotAfterPause).w.toDouble()).coerceIn(0.0, 1.0)
			val pauseShiftDeg = 2.0 * acos(dotPause) * (180.0 / PI)
			assertTrue(pauseShiftDeg < 1e-4, "pauseTracking compounded extendedKnee by $pauseShiftDeg deg")

			// 3. Extended spine & extended pelvis post-AutoHeading recompute (when waist/hip trackers absent)
			val noSpineWaistAh = listOf(
				mkTracker(200, TrackerPosition.HEAD, isHmd = true),
				mkTracker(201, TrackerPosition.CHEST),
				mkTracker(202, TrackerPosition.LEFT_UPPER_LEG),
				mkTracker(203, TrackerPosition.RIGHT_UPPER_LEG),
			)
			val noSpineWaistRef = List(4) { i ->
				mkTracker(210 + i, noSpineWaistAh[i].trackerPosition!!, isHmd = noSpineWaistAh[i].isHmd)
			}
			val hpm6Ah = HumanPoseManager(noSpineWaistAh, offsets)
			val skel6Ah = hpm6Ah.skeleton
			skel6Ah.legTweaks.enabled = false
			skel6Ah.analyticalSpine.enabled = false
			skel6Ah.updateToggleState(SkeletonConfigToggles.EXTENDED_SPINE_MODEL, true)
			skel6Ah.updateToggleState(SkeletonConfigToggles.EXTENDED_PELVIS_MODEL, true)

			val hpm6Ref = HumanPoseManager(noSpineWaistRef, offsets)
			val skel6Ref = hpm6Ref.skeleton
			skel6Ref.legTweaks.enabled = false
			skel6Ref.analyticalSpine.enabled = false
			skel6Ref.updateToggleState(SkeletonConfigToggles.EXTENDED_SPINE_MODEL, true)
			skel6Ref.updateToggleState(SkeletonConfigToggles.EXTENDED_PELVIS_MODEL, true)

			val rots6 = arrayOf(qHead, qChest, qLThigh, qRThigh)
			val yaw6 = doubleArrayOf(0.0, 0.0, +18.0, -14.0, +10.0, 0.0, 0.0, 0.0, 0.0)
			val yawRawIdx = doubleArrayOf(0.0, +18.0, -14.0, +10.0)
			for (i in 0 until 4) {
				noSpineWaistAh[i].setRotation(rots6[i])
				val qY = Quaternion.fromRotationVector(0f, Math.toRadians(yawRawIdx[i]).toFloat(), 0f)
				noSpineWaistRef[i].setRotation((qY * rots6[i]).unit())
			}
			skel6Ah.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(autoHeadingEnabled = true, rigidSpineIkEnabled = false),
			)
			skel6Ah.ikHeadingManager.autoHeading.setAppliedYawDegForTest(yaw6)
			skel6Ah.updatePose()

			skel6Ref.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(autoHeadingEnabled = false, rigidSpineIkEnabled = false),
			)
			skel6Ref.updatePose()

			val diffWaist = abs(
				wrapDeg(
					fwdYawDeg(skel6Ah.waistBone.getGlobalRotation() * skel6Ah.waistBone.rotationOffset.inv()) -
						fwdYawDeg(skel6Ref.waistBone.getGlobalRotation() * skel6Ref.waistBone.rotationOffset.inv()),
				),
			)
			val diffHip = abs(
				wrapDeg(
					fwdYawDeg(skel6Ah.hipBone.getGlobalRotation() * skel6Ah.hipBone.rotationOffset.inv()) -
						fwdYawDeg(skel6Ref.hipBone.getGlobalRotation() * skel6Ref.hipBone.rotationOffset.inv()),
				),
			)
			assertTrue(diffWaist < 0.1, "Extended spine waist yaw mismatch: $diffWaist deg")
			assertTrue(diffHip < 0.1, "Extended pelvis hip yaw mismatch: $diffHip deg")
			assertTrue(maxBoneErrMm(skel6Ah) < 0.001)
			skel6Ah.ikHeadingManager.shutdown()
			skel6Ref.ikHeadingManager.shutdown()
		} finally {
			skelAh.ikHeadingManager.shutdown()
			skelRef.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testSidewaysGazeRingDetectionAndReplays234658() {
		// 1. Unit verification of compact 25 s sideways gaze ring & instantaneous forward-look overhang (e.g. 234658 t=217 s)
		val strap = OnlineTrackerPositionEstimator()
		val ah = AutoHeadingRecovery(strap)
		val tLen = AutoHeadingRecovery.RING_GAZE5_CAP // 125 frames = 25 s @ 5 Hz
		val ringGaze = FloatArray(tLen * 8)
		val ringAllForward = FloatArray(tLen * 8)
		fun putQ(arr: FloatArray, off: Int, q: Quaternion) {
			arr[off + 0] = q.x
			arr[off + 1] = q.y
			arr[off + 2] = q.z
			arr[off + 3] = q.w
		}
		val qForward = Quaternion.IDENTITY
		val qLookSide = EulerAngles(EulerOrder.YZX, 0f, Math.toRadians(-45.0).toFloat(), 0f).toQuaternion().unit()
		for (i in 0 until tLen) {
			putQ(ringGaze, i * 8 + 0, if (i in 40..70) qLookSide else qForward)
			putQ(ringGaze, i * 8 + 4, qForward)
			putQ(ringAllForward, i * 8 + 0, qForward)
			putQ(ringAllForward, i * 8 + 4, qForward)
		}
		assertTrue(
			ah.hasSidewaysGazeRing(ringGaze, 0, tLen, 0.0),
			"31/125 frames (24.8% >= 15%) at -45 deg gaze must keep sideways shield active even after snapping forward",
		)
		// If CHEST has -45 deg appliedYaw compensating raw forward, HMD - CHEST_eff is +45 deg -> must also trigger sideways!
		assertTrue(
			ah.hasSidewaysGazeRing(ringAllForward, 0, tLen, -45.0),
			"CHEST appliedYaw offset must count toward effective |HMD - CHEST| sideways gaze check",
		)
		assertFalse(
			ah.hasSidewaysGazeRing(ringAllForward, 0, tLen, 0.0),
			"Pure forward gaze (0 deg) must NOT enable sideways shield",
		)

		// 2. Real 234658 replay: sustained -30..-69 deg monitor gaze runs cleanly in pure-physics mode with finite outputs & zero online arm pull
		val f2346 = File("E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate\\rec_2026-11-26_234658.slimebin")
		assumeTrue(f2346.exists(), "Local recording not present: ${f2346.path}")
		val sl = Session10HardeningTest.loadSlimebinSlice(f2346, 0.0, 243.4, stride = 3)
		val p3 = DoubleArray(3)
		val strapLive = OnlineTrackerPositionEstimator()
		strapLive.setNominalPriors(0.19991, 0.19991, 0.18464, 0.041122817, 0.41781, 0.50828, 0.31701, 0.26, 0.35)
		strapLive.onMountingOrFullReset()
		for (k in 1 until sl.t.size) {
			val dt = (sl.t[k] - sl.t[k - 1]).coerceIn(0.002, 0.10)
			p3[0] = sl.pHmd[k].x.toDouble()
			p3[1] = sl.pHmd[k].y.toDouble()
			p3[2] = sl.pHmd[k].z.toDouble()
			strapLive.stepDirectGuarded(dt, sl.aWorldAll[k], sl.rAdjAll[k], p3, sl.qHmd[k])
		}
		val learned2346 = strapLive.exportOffsetsMap()
		strapLive.loadWarmStart(learned2346)
		strapLive.onMountingOrFullReset()
		val ahLive = AutoHeadingRecovery(strapLive)
		val calYField = AutoHeadingRecovery::class.java.getDeclaredField("calEdgeYaw").apply { isAccessible = true }
		val calIField = AutoHeadingRecovery::class.java.getDeclaredField("calEdgeInfo").apply { isAccessible = true }
		val calLField = AutoHeadingRecovery::class.java.getDeclaredField("calEdgeLocked").apply { isAccessible = true }
		val calChLField = AutoHeadingRecovery::class.java.getDeclaredField("calChLocked").apply { isAccessible = true }
		val calChIField = AutoHeadingRecovery::class.java.getDeclaredField("calChInfo").apply { isAccessible = true }
		val calLkField = AutoHeadingRecovery::class.java.getDeclaredField("calLocked").apply { isAccessible = true }
		val calAcField = AutoHeadingRecovery::class.java.getDeclaredField("calAcRms").apply { isAccessible = true }
		val elRField = AutoHeadingRecovery::class.java.getDeclaredField("elapsedSinceResetS").apply { isAccessible = true }
		val cy = calYField.get(ahLive) as DoubleArray
		val ci = calIField.get(ahLive) as DoubleArray
		val cl = calLField.get(ahLive) as BooleanArray
		val calDegReal = doubleArrayOf(+1.15, -3.74, -1.39, -2.32, +2.22, -2.90, -21.97, +18.76, -1.08)
		val calInfReal = doubleArrayOf(329.7, 281.6, 333.6, 424.2, 890.6, 1127.3, 374.4, 388.2, 291.5)
		for (e in 0 until 9) {
			cy[e] = Math.toRadians(calDegReal[e])
			ci[e] = calInfReal[e]
			cl[e] = true
		}
		calChLField.setBoolean(ahLive, true)
		calChIField.setDouble(ahLive, 500.0)
		calLkField.setBoolean(ahLive, true)
		calAcField.setDouble(ahLive, 0.438)
		elRField.setDouble(ahLive, 1947.0)
		val initApp = doubleArrayOf(-17.5, -23.3, +9.2, -18.2, -9.3, +7.8, 0.0, -5.0, -15.0)
		ahLive.setAppliedYawDegForTest(initApp)
		ahLive.setTargetSafeDegForTest(initApp)

		var last5 = -1e9
		var last25 = -1e9
		var nextInfer = sl.t[0] + 3.5
		var sawSidewaysGaze = false
		var inferCycles = 0
		for (k in 1 until sl.t.size) {
			val dt = (sl.t[k] - sl.t[k - 1]).coerceIn(0.002, 0.10)
			val ph = sl.pHmd[k]
			p3[0] = ph.x.toDouble()
			p3[1] = ph.y.toDouble()
			p3[2] = ph.z.toDouble()
			val qArr = Array(9) { j ->
				val o = j * 4
				Quaternion(sl.qAdjFlat[k][o + 3], sl.qAdjFlat[k][o], sl.qAdjFlat[k][o + 1], sl.qAdjFlat[k][o + 2]).unit()
			}
			strapLive.stepDirectGuarded(dt, sl.aWorldAll[k], sl.rAdjAll[k], p3, sl.qHmd[k])
			val push5 = (sl.t[k] - last5) >= 0.195 || last5 < 0.0
			if (push5) last5 = sl.t[k]
			val push25 = (sl.t[k] - last25) >= 0.039 || last25 < 0.0
			if (push25) last25 = sl.t[k]
			ahLive.ingestDirect5HzAnd25Hz(qArr, ph, sl.qHmd[k], sl.pLHand[k], sl.qLHand[k], sl.pRHand[k], sl.qRHand[k], push5, push25, dt)
			if (sl.t[k] >= nextInfer) {
				nextInfer += 3.5
				val snap = ahLive.runInferenceCycleOnce(0L, true)
				inferCycles++
				if (ahLive.isSidewaysGaze()) sawSidewaysGaze = true
				for (i in 0 until 9) {
					assertTrue(snap.appliedYawDeg[i].isFinite(), "Non-finite appliedYawDeg[$i] on 234658")
					assertTrue(snap.targetSafeDeg[i].isFinite(), "Non-finite targetSafeDeg[$i] on 234658")
					assertTrue(snap.svfObsDeg[i].isFinite(), "Non-finite svfObsDeg[$i] on 234658")
					assertEquals(0.0, snap.oriObsDeg[i], 0.0, "Retired oriObsDeg[$i] must remain 0.0")
				}
			}
		}
		assertTrue(inferCycles >= 10, "Expected >= 10 inference cycles over 234658 slice, got $inferCycles")
		assertTrue(sawSidewaysGaze, "Expected sustained sideways monitor gaze detection on 234658")
		val finalApp = ahLive.getAppliedYawDegCopy()
		assertEquals(-5.0, finalApp[7], 1e-6, "Online SVF4 must HOLD L_UA (7) cleanly on 234658")
		assertEquals(-15.0, finalApp[8], 1e-6, "Online SVF4 must HOLD R_UA (8) cleanly on 234658")
	}

	@Test
	fun testGraphHoldZeroBleedHighConfRshRecoveryAnd8xSidewaysSafety() {
		val d2r = PI / 180.0
		val fullCalEdgeInfo = DoubleArray(9) { 500.0 }
		val fullCalLocked = BooleanArray(9) { true }

		// 1. Upright quietStanding (!svfBandOk, tstAcRms=0.08) HOLDS appliedYawDeg with 0.000 deg bleed
		val appliedHeld = doubleArrayOf(-12.5, -9.3, -21.8, -21.7, +14.0, -8.0, -13.2, -10.5, +18.0)
		val svfQuiet = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = DoubleArray(9),
			infTst = DoubleArray(9) { 500.0 },
			rTst = DoubleArray(9) { 0.96 },
			dChTst = 0.0,
			infChTst = 500.0,
			calLocked = true,
			calEdgeLocked = fullCalLocked,
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = fullCalEdgeInfo,
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 500.0,
			upFrac = 0.96,
			tstAcRms = 0.08,
		)
		val fusedQuietHold = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
			svf = svfQuiet,
			upFrac = 0.96,
			calAcRms = 0.45,
			tstAcRms = 0.08,
			calLocked = true,
			appliedYawDeg = appliedHeld,
		)
		for (k in 0 until 9) {
			assertEquals(
				appliedHeld[k],
				fusedQuietHold.fusSafeDeg[k],
				0.0,
				"Upright quietStanding must HOLD exact appliedYawDeg[$k] with 0.000 deg bleed",
			)
		}

		// Active-walk unobservable HIP (E0/E8 below MIN_EDGE_INFO) and upper arms (k >= 7) strictly HOLD appliedYawDeg
		val svfWalkArmNoisy = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = DoubleArray(9).apply {
				this[7] = +20.0 * d2r // E7 CHEST->R_UA = +20 deg
				this[8] = +15.0 * d2r
			},
			infTst = DoubleArray(9).apply {
				fill(500.0)
				this[0] = 100.0 // weak E0/E8 so HIP stays unobservable (< 180) and tests pure-physics HOLD
				this[8] = 100.0
			},
			rTst = DoubleArray(9) { 0.96 },
			dChTst = 0.0,
			infChTst = 500.0,
			calLocked = true,
			calEdgeLocked = fullCalLocked,
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = fullCalEdgeInfo,
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 500.0,
			upFrac = 0.96,
			tstAcRms = 0.55,
		)
		val fusedUnobsAndArm = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
			svf = svfWalkArmNoisy,
			upFrac = 0.96,
			calAcRms = 0.45,
			tstAcRms = 0.55,
			calLocked = true,
			appliedYawDeg = appliedHeld,
		)
		assertEquals(
			appliedHeld[0],
			fusedUnobsAndArm.fusSafeDeg[0],
			0.0,
			"Unobservable HIP must hold appliedYawDeg without bleeding to 0",
		)
		assertEquals(
			appliedHeld[7],
			fusedUnobsAndArm.fusSafeDeg[7],
			0.0,
			"Active-walk L_UA (k=7) must HOLD appliedYawDeg[7] for BgRef 6-DoF HMM",
		)
		assertEquals(
			appliedHeld[8],
			fusedUnobsAndArm.fusSafeDeg[8],
			0.0,
			"Active-walk R_UA (k=8) must HOLD appliedYawDeg[8] for BgRef 6-DoF HMM",
		)

		// 2. High-conf SVF4 R_SH (k=6, -13.8 deg, inf=2000) recovers cleanly when strapped, holds when unstrapped or low-info
		val dHighConfRsh = DoubleArray(9).apply {
			this[3] = -8.2 * d2r // keeps R_TH at 0.0 deg when HIP = +8.2 deg
			this[5] = -13.8 * d2r // E5 R_TH->R_SH = -13.8 deg
			this[8] = -8.2 * d2r // E8 HIP->CHEST = -8.2 deg -> HIP = +8.2 deg
			this[0] = -8.2 * d2r
		}
		val infHighRsh = DoubleArray(9) { if (it == 5) 2000.0 else 520.0 }
		val svfRshAndHip = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = dHighConfRsh,
			infTst = infHighRsh,
			rTst = DoubleArray(9) { 0.96 },
			dChTst = 0.0,
			infChTst = 520.0,
			calLocked = true,
			calEdgeLocked = fullCalLocked,
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = fullCalEdgeInfo,
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 520.0,
			upFrac = 0.96,
			tstAcRms = 0.55,
		)
		assertEquals(+8.2, svfRshAndHip.corObsDeg[0], 0.1)
		assertEquals(-13.8, svfRshAndHip.corObsDeg[6], 0.1)
		val fusedRsh = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
			svf = svfRshAndHip,
			upFrac = 0.96,
			calAcRms = 0.45,
			tstAcRms = 0.55,
			calLocked = true,
			otMe9 = DoubleArray(9) { 25.0 },
		)
		assertTrue(
			fusedRsh.fusSafeDeg[6] < -10.0,
			"High-conf SVF4 R_SH (-13.8 deg, inf=2000, converged straps) must recover cleanly (got ${fusedRsh.fusSafeDeg[6]})",
		)
		val otUnstrappedRsh = DoubleArray(9) { if (it == 5) 0.0 else 25.0 }
		val fusedUnstrappedRsh = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
			svf = svfRshAndHip,
			upFrac = 0.96,
			calAcRms = 0.45,
			tstAcRms = 0.55,
			calLocked = true,
			appliedYawDeg = appliedHeld,
			otMe9 = otUnstrappedRsh,
		)
		assertEquals(
			appliedHeld[6],
			fusedUnstrappedRsh.fusSafeDeg[6],
			0.0,
			"Unstrapped R_SH (otMe[5]=0 -> wStrap[6]=0) must HOLD appliedYawDeg[6] despite inf=2000",
		)

		// 3. Unstrapped/low-info BUG-A2b hold & 8x sideways safety (sub-deadband 0.35 deg -> exact 0.000 deg)
		val infBugA2b = DoubleArray(9) { if (it == 5) 150.0 else 500.0 }
		val dBugA2b = DoubleArray(9).apply { this[5] = -25.0 * d2r }
		val svfBugA2b = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = dBugA2b,
			infTst = infBugA2b,
			rTst = DoubleArray(9) { 0.91 },
			dChTst = 0.0,
			infChTst = 500.0,
			calLocked = true,
			calEdgeLocked = fullCalLocked,
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = fullCalEdgeInfo,
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 500.0,
			upFrac = 0.72,
			tstAcRms = 0.24,
		)
		val fusedA2bZero = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
			svf = svfBugA2b,
			upFrac = 0.72,
			calAcRms = 0.45,
			tstAcRms = 0.24,
			calLocked = true,
		)
		assertEquals(
			0.0,
			fusedA2bZero.fusSafeDeg[6],
			0.0,
			"Low-info R_SH (inf=150 < MIN_EDGE_INFO) must output exact 0.000 deg",
		)

		val svfSidewaysActive = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = DoubleArray(9),
			infTst = DoubleArray(9) { 500.0 },
			rTst = DoubleArray(9) { 0.95 },
			dChTst = 0.35 * d2r,
			infChTst = 500.0,
			calLocked = true,
			calEdgeLocked = fullCalLocked,
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = fullCalEdgeInfo,
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 500.0,
			upFrac = 0.96,
			tstAcRms = 0.55,
		)
		for (gaze in booleanArrayOf(false, true)) {
			val fusedActiveLook = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
				svf = svfSidewaysActive,
				upFrac = 0.96,
				calAcRms = 0.55,
				tstAcRms = 0.55,
				calLocked = true,
				sidewaysGazeActive = gaze,
			)
			val fusedQuietLook = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
				svf = svfQuiet,
				upFrac = 0.96,
				calAcRms = 0.55,
				tstAcRms = 0.08,
				calLocked = true,
				sidewaysGazeActive = gaze,
			)
			for (k in 0 until 9) {
				assertEquals(
					0.0,
					fusedActiveLook.fusSafeDeg[k],
					0.0,
					"Active sub-deadband look (gaze=$gaze) leaked on IMU $k",
				)
				assertEquals(
					0.0,
					fusedQuietLook.fusSafeDeg[k],
					0.0,
					"Quiet look (gaze=$gaze) leaked on IMU $k",
				)
			}
		}
	}

	@Test
	fun testIkMathSpdCholeskyNonFiniteGuardAndHmdRecenterNaNSafety() {
		// 1. IkMath.solveSpdCholeskyInPlace must reject NaN/Inf in A or b, zero xOut, and return false
		val lScratch = DoubleArray(4)
		val xOut = doubleArrayOf(9.0, -7.0)
		val aNaN = doubleArrayOf(1.0, Double.NaN, Double.NaN, 1.0)
		val bValid = doubleArrayOf(1.0, 2.0)
		assertFalse(IkMath.solveSpdCholeskyInPlace(2, aNaN, bValid, xOut, lScratch))
		assertEquals(0.0, xOut[0], 0.0)
		assertEquals(0.0, xOut[1], 0.0)

		xOut[0] = 5.0
		xOut[1] = -3.0
		val aInf = doubleArrayOf(Double.POSITIVE_INFINITY, 0.0, 0.0, 1.0)
		assertFalse(IkMath.solveSpdCholeskyInPlace(2, aInf, bValid, xOut, lScratch))
		assertEquals(0.0, xOut[0], 0.0)
		assertEquals(0.0, xOut[1], 0.0)

		xOut[0] = 4.0
		xOut[1] = -2.0
		val aValid = doubleArrayOf(2.0, 0.0, 0.0, 2.0)
		val bNaN = doubleArrayOf(1.0, Double.NaN)
		assertFalse(IkMath.solveSpdCholeskyInPlace(2, aValid, bNaN, xOut, lScratch))
		assertEquals(0.0, xOut[0], 0.0)
		assertEquals(0.0, xOut[1], 0.0)

		// 2. HmdRecenterGuard: NaN IMU at snapshot time skips invalid IMU without allowing false shift or missing real body turn
		fun makeHeadTracker(): Tracker = Tracker(
			device = null,
			id = 100,
			name = "rec-hmd",
			trackerPosition = TrackerPosition.HEAD,
			hasPosition = true,
			hasRotation = true,
			isHmd = true,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			position = Vector3(0f, 1.60f, 0f)
			setRotation(Quaternion.IDENTITY)
		}

		fun makeBodyTracker(id: Int, pos: TrackerPosition): Tracker = Tracker(
			device = null,
			id = id,
			name = "rec-${pos.name}",
			trackerPosition = pos,
			hasRotation = true,
			allowReset = true,
			allowMounting = true,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			needReset = false
			resetsHandler.mountingOrientation = Quaternion.IDENTITY
			setRotation(Quaternion.IDENTITY)
		}

		// Case A: Single CHEST IMU has NaN rotation at snapshot -> HMD jump must STALL_HOLD, never RECENTER_SHIFT
		val guardA = HmdRecenterGuard()
		val headA = makeHeadTracker()
		val chestNaN = makeBodyTracker(1, TrackerPosition.CHEST).apply {
			setRotation(Quaternion(1f, 0f, Float.NaN, 0f))
		}
		var tNs = 1_000_000_000L
		val dtNs = 5_000_000L
		for (i in 0 until 6) {
			headA.position = Vector3(i * 0.002f, 1.60f, 0f)
			guardA.update(headA, listOf(chestNaN), tNs)
			tNs += dtNs
		}
		headA.setRotation(Quaternion.rotationAroundYAxis((60.0 * PI / 180.0).toFloat()))
		val evA = guardA.update(headA, listOf(chestNaN), tNs)
		assertEquals(HmdRecenterGuard.Event.STALL_HOLD, evA)
		assertEquals(0, guardA.recenterCount)

		// Case B: NaN CHEST alongside finite HIP turning 40 deg during HMD jump -> STALL_HOLD (detects HIP turn cleanly)
		val guardB = HmdRecenterGuard()
		val headB = makeHeadTracker()
		val hipB = makeBodyTracker(2, TrackerPosition.HIP)
		val chestNaNB = makeBodyTracker(3, TrackerPosition.CHEST).apply {
			setRotation(Quaternion(1f, Float.NaN, 0f, 0f))
		}
		tNs = 1_000_000_000L
		for (i in 0 until 6) {
			headB.position = Vector3(i * 0.002f, 1.60f, 0f)
			guardB.update(headB, listOf(hipB, chestNaNB), tNs)
			tNs += dtNs
		}
		headB.setRotation(Quaternion.rotationAroundYAxis((60.0 * PI / 180.0).toFloat()))
		hipB.setRotation(Quaternion.rotationAroundYAxis((40.0 * PI / 180.0).toFloat()))
		val evB = guardB.update(headB, listOf(hipB, chestNaNB), tNs)
		assertEquals(HmdRecenterGuard.Event.STALL_HOLD, evB)
		assertEquals(0, guardB.recenterCount)
	}

	@Test
	fun testNonFiniteInputImmunityAcrossAutoHeadingRecovery() {
		// Non-finite values inside Svf4HeadingResult / upFrac / otMe9 / appliedYawDeg passed to arbitrateSvf4PurePhysics
		val svfBad = AutoHeadingRecovery.Svf4HeadingResult(
			corObsDeg = DoubleArray(9) { if (it == 2) Double.NaN else 10.0 },
			maskObs = BooleanArray(9) { true },
			nodeInfo = DoubleArray(9) { if (it == 4) Double.POSITIVE_INFINITY else 500.0 },
			chInfo = 500.0,
			uprightFrac = 0.95,
			meanEdgeR = 0.95,
			tstAcRms = 0.55,
			graphSolved = true,
		)
		val otMeBad = DoubleArray(9) {
			when (it) {
				0 -> Double.NaN
				2 -> Double.POSITIVE_INFINITY
				4 -> -5.0
				else -> 25.0
			}
		}
		val appBad = DoubleArray(9) { if (it == 1) Double.NaN else 3.0 }
		val fusedSafe = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
			svf = svfBad,
			upFrac = 0.95,
			calAcRms = 0.55,
			tstAcRms = 0.55,
			appliedYawDeg = appBad,
			otMe9 = otMeBad,
		)
		val fusedBadUp = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
			svf = svfBad,
			upFrac = Double.NaN,
			calAcRms = 0.55,
			tstAcRms = 0.55,
			appliedYawDeg = appBad,
			otMe9 = otMeBad,
		)
		for (k in 0 until 9) {
			assertTrue(fusedSafe.fusObsDeg[k].isFinite())
			assertTrue(fusedSafe.fusSafeDeg[k].isFinite())
			assertTrue(fusedSafe.wStrap[k].isFinite())
			assertTrue(fusedBadUp.fusSafeDeg[k].isFinite())
			assertTrue(fusedBadUp.wStrap[k].isFinite())
		}

		// Direct ingestion + MHE step with NaN & zero quaternion
		val ah = AutoHeadingRecovery(OnlineTrackerPositionEstimator())
		val qZero = Quaternion(0f, 0f, 0f, 0f)
		val qNaN = Quaternion(0f, Float.NaN, 0f, 1f)
		val qImu = Array(9) { Quaternion.IDENTITY }
		qImu[2] = qZero
		qImu[3] = qNaN
		ah.ingestDirect5HzAnd25Hz(
			qImu9 = qImu,
			pHmd = Vector3(0f, Float.NaN, 0f),
			qHmd = Quaternion.IDENTITY,
			pLHand = Vector3.NULL,
			qLHand = Quaternion.IDENTITY,
			pRHand = Vector3.NULL,
			qRHand = Quaternion.IDENTITY,
			push5Hz = true,
			push25Hz = true,
			dtS = 0.04,
		)
		ah.setTargetSafeDegForTest(DoubleArray(9) { if (it == 2) Double.NaN else 5.0 })
		ah.stepMheDtForTest(Double.NaN)
		ah.stepMheDtForTest(0.01)
		for (k in 0 until 9) {
			assertTrue(ah.getAppliedYawDegCopy()[k].isFinite())
		}
	}

	@Test
	fun testConcurrentWorkerAndPoseResetStressNoDeadlockAndFiniteState() {
		val strap = OnlineTrackerPositionEstimator()
		val ah = AutoHeadingRecovery(strap)
		val ready = CountDownLatch(2)
		val err = AtomicReference<Throwable?>(null)
		val stop = AtomicBoolean(false)

		val poseThread = Thread({
			ready.countDown()
			ready.await()
			try {
				val qWalk = Array(9) { Quaternion.IDENTITY }
				for (i in 0 until 4000) {
					if (stop.get()) break
					val ph = i * 0.03f
					val qTilt = Quaternion.fromRotationVector(Vector3(0.15f * sin(ph), 0.05f * cos(ph), 0f)).unit()
					qWalk[2] = qTilt
					qWalk[3] = Quaternion.fromRotationVector(Vector3(0.25f * sin(ph), 0f, 0f)).unit()
					qWalk[4] = Quaternion.fromRotationVector(Vector3(-0.25f * sin(ph), 0f, 0f)).unit()
					ah.ingestDirect5HzAnd25Hz(
						qImu9 = qWalk,
						pHmd = Vector3(0.02f * sin(ph), 1.60f, 0f),
						qHmd = Quaternion.IDENTITY,
						pLHand = Vector3(-0.2f, 1.1f, 0f),
						qLHand = Quaternion.IDENTITY,
						pRHand = Vector3(0.2f, 1.1f, 0f),
						qRHand = Quaternion.IDENTITY,
						push5Hz = (i % 5 == 0),
						push25Hz = true,
						dtS = 0.04,
					)
					when (i % 320) {
						80 -> ah.onPlayspaceYawShift()
						160 -> ah.onYawReset()
						240 -> ah.setPausedForCalibrationState(true)
						250 -> ah.setPausedForCalibrationState(false)
						300 -> ah.onFullReset()
					}
					val yaws = ah.getAppliedYawDegCopy()
					for (k in 0 until 9) {
						assertTrue(yaws[k].isFinite(), "Pose thread observed non-finite appliedYawDeg[$k]")
					}
				}
			} catch (t: Throwable) {
				err.compareAndSet(null, t)
			}
		}, "test-ah-pose")

		val workerThread = Thread({
			ready.countDown()
			ready.await()
			try {
				for (i in 0 until 60) {
					if (stop.get()) break
					val snap = ah.runInferenceCycleOnce(paceSliceNs = 0L, allowStationarySkip = false)
					assertTrue(snap.uprightFrac.isFinite())
					assertTrue(snap.bufferFillSec.isFinite())
					for (k in 0 until 9) {
						assertTrue(snap.appliedYawDeg[k].isFinite())
						assertTrue(snap.targetSafeDeg[k].isFinite())
						assertTrue(snap.oriObsDeg[k].isFinite())
						assertTrue(snap.svfObsDeg[k].isFinite())
					}
					Thread.sleep(2L)
				}
			} catch (t: Throwable) {
				err.compareAndSet(null, t)
			}
		}, "test-ah-worker")

		poseThread.start()
		workerThread.start()
		workerThread.join(15_000L)
		stop.set(true)
		poseThread.join(15_000L)

		assertFalse(workerThread.isAlive, "Worker stress thread timed out (potential deadlock)")
		assertFalse(poseThread.isAlive, "Pose stress thread timed out (potential deadlock)")
		val caught = err.get()
		if (caught != null) throw caught
	}

	@Test
	fun test234953_HipObservabilityUsesHipNodeInfoAndCorroboratedChestAnchor() {
		val d2r = PI / 180.0
		val calLockedArr = BooleanArray(9) { true }
		val calEdgeInfo = doubleArrayOf(274.0, 276.0, 341.0, 372.0, 1112.0, 667.0, 369.0, 334.0, 290.0)
		val dTst = doubleArrayOf(
			-39.70 * d2r,
			+45.41 * d2r,
			-10.90 * d2r,
			+4.82 * d2r,
			+16.56 * d2r,
			-1.30 * d2r,
			0.0,
			0.0,
			+5.71 * d2r,
		)
		val infTst = doubleArrayOf(220.0, 196.0, 256.5, 259.9, 780.1, 731.5, 172.0, 175.0, 214.0)
		val rTst = doubleArrayOf(0.99, 0.96, 0.88, 0.89, 0.97, 0.95, 0.95, 0.95, 0.95)

		// Modest CHEST anchor (chInfo=133.0 in [90, 180)) alongside strong pelvis excitation (HIP nodeInfo >= 300)
		val svfModestChest = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = dTst,
			infTst = infTst,
			rTst = rTst,
			dChTst = 9.93 * d2r,
			infChTst = 133.0,
			calLocked = true,
			calEdgeLocked = calLockedArr,
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = calEdgeInfo,
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 216.0,
			upFrac = 1.0,
			tstAcRms = 0.220,
		)
		assertTrue(
			svfModestChest.nodeInfo[0] >= 300.0,
			"HIP own cycle precision should remain >= 300 even when chInfo < 180 (got ${svfModestChest.nodeInfo[0]})",
		)
		assertTrue(svfModestChest.chInfo < 180.0)

		val fused = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
			svf = svfModestChest,
			upFrac = 1.0,
			calAcRms = 0.407,
			tstAcRms = 0.220,
			calLocked = true,
			appliedYawDeg = doubleArrayOf(0.0, -29.04, 4.06, -1.75, 1.88, 7.19, 1.15, -0.50, 0.0),
		)
		assertTrue(
			fused.fusObsDeg[0] > 2.5,
			"HIP must NOT be pinned near 0 by CHEST chInfo=133 (<180); got fusObs[HIP]=${fused.fusObsDeg[0]}",
		)
		assertTrue(
			fused.fusObsDeg[4] > 8.0 && fused.fusSafeDeg[4] > 5.5,
			"R_TH must recover cleanly without CHEST/HIP zero-prior stall (obs=${fused.fusObsDeg[4]}, safe=${fused.fusSafeDeg[4]})",
		)
		assertTrue(
			fused.fusSafeDeg[6] > 5.5,
			"R_SH must recover cleanly without CHEST/HIP zero-prior stall (safe=${fused.fusSafeDeg[6]})",
		)

		// Verify HIP evaluates nodeInfo[0] >= 180 when chInfo = 133 >= 90 and graphSolved = true,
		// while graphSolved = false strictly HOLDs appliedYawDeg.
		val svfSolvedHip = AutoHeadingRecovery.Svf4HeadingResult(
			corObsDeg = DoubleArray(9) { if (it == 0) 8.5 else 0.0 },
			maskObs = BooleanArray(9) { true },
			nodeInfo = DoubleArray(9) { if (it == 0) 310.0 else 500.0 },
			chInfo = 133.0,
			uprightFrac = 1.0,
			meanEdgeR = 0.95,
			tstAcRms = 0.30,
			graphSolved = true,
		)
		val fusedHipOk = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
			svf = svfSolvedHip,
			upFrac = 1.0,
			calAcRms = 0.40,
			tstAcRms = 0.30,
			calLocked = true,
		)
		assertTrue(
			fusedHipOk.fusSafeDeg[0] > 4.0,
			"Pure-physics arbiter must use nodeInfo[0]=310 for HIP while chInfo=133>=90 (got ${fusedHipOk.fusSafeDeg[0]})",
		)
		val fusedUnsolved = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
			svf = svfSolvedHip.copy(graphSolved = false),
			upFrac = 1.0,
			calAcRms = 0.40,
			tstAcRms = 0.30,
			calLocked = true,
			appliedYawDeg = DoubleArray(9) { 3.25 },
		)
		assertEquals(
			3.25,
			fusedUnsolved.fusSafeDeg[0],
			0.0,
			"graphSolved=false must strictly HOLD appliedYawDeg[0]",
		)

		// Torso-to-room anchor < 90.0 (weak HMD->CHEST) MUST hold HIP at appliedYawDeg[0] even with strong HIP nodeInfo
		val svfWeakRoom = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = DoubleArray(9).apply { this[8] = -15.0 * d2r },
			infTst = DoubleArray(9) { 400.0 },
			rTst = DoubleArray(9) { 0.95 },
			dChTst = 0.0,
			infChTst = 60.0,
			calLocked = true,
			calEdgeLocked = calLockedArr,
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = calEdgeInfo,
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 60.0,
			upFrac = 1.0,
			tstAcRms = 0.35,
		)
		val fusedWeakRoom = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
			svf = svfWeakRoom,
			upFrac = 1.0,
			calAcRms = 0.40,
			tstAcRms = 0.35,
			calLocked = true,
			appliedYawDeg = DoubleArray(9) { 2.5 },
		)
		assertEquals(
			2.5,
			fusedWeakRoom.fusSafeDeg[0],
			0.0,
			"Weak room anchor (chInfo=60 < 90) must strictly HOLD HIP at appliedYawDeg[0]",
		)
	}

	@Test
	fun test234953_LimbSvfConfSmoothFromMinEdgeInfoWithSafetyGuards() {
		val d2r = PI / 180.0
		val calLockedArr = BooleanArray(9) { true }
		val calEdgeInfo = DoubleArray(9) { 500.0 }

		fun evalLegAndArm(legInf: Double, armInf: Double, heldArm: Double = 0.0): Pair<Double, Double> {
			val dTst = DoubleArray(9).apply {
				this[3] = 8.0 * d2r // E3 -> R_TH = +8.0 deg
				this[7] = 8.0 * d2r // E7 -> R_UA = +8.0 deg
			}
			val infTst = DoubleArray(9) { 500.0 }.apply {
				this[3] = legInf
				this[7] = armInf
			}
			val svf = AutoHeadingRecovery.buildFactorGraphSvf4Result(
				dTst = dTst,
				infTst = infTst,
				rTst = DoubleArray(9) { 0.94 },
				dChTst = 0.0,
				infChTst = 500.0,
				calLocked = true,
				calEdgeLocked = calLockedArr,
				calEdgeYaw = DoubleArray(9),
				calEdgeInfo = calEdgeInfo,
				calChLocked = true,
				calChYaw = 0.0,
				calChInfo = 500.0,
				upFrac = 1.0,
				tstAcRms = 0.45,
			)
			val fused = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
				svf = svf,
				upFrac = 1.0,
				calAcRms = 0.45,
				tstAcRms = 0.45,
				calLocked = true,
				appliedYawDeg = DoubleArray(9) { if (it == 8) heldArm else 0.0 },
			)
			return fused.fusSafeDeg[4] to fused.fusSafeDeg[8]
		}

		val (rTh180, rUa180) = evalLegAndArm(180.0, 180.0, heldArm = 4.25)
		val (rTh205, _) = evalLegAndArm(205.0, 180.0)
		val (rTh247, rUa225) = evalLegAndArm(247.4, 225.4, heldArm = 4.25)
		val (rTh251, _) = evalLegAndArm(250.6, 180.0)
		val (rTh281, rUa281) = evalLegAndArm(281.25, 281.25, heldArm = 4.25)

		assertEquals(0.0, rTh180, 1e-9, "Leg svfConf at MIN_EDGE_INFO=180.0 must be 0.0")
		assertTrue(rTh205 > 1.0, "Leg at inf=205 must not be muted by old 250 deadzone (got $rTh205)")
		assertTrue(rTh247 > rTh205 && rTh251 > rTh247 && rTh281 > rTh251, "Leg svfConf ramp must rise monotonically on 180..281.25")
		// Upper arms (k >= 7) are owned exclusively by BgRef 6-DoF HMM and always HOLD in online SVF4.
		assertEquals(4.25, rUa180, 0.0, "R_UA must strictly HOLD appliedYawDeg at inf=180")
		assertEquals(4.25, rUa225, 0.0, "R_UA must strictly HOLD appliedYawDeg at inf=225.4")
		assertEquals(4.25, rUa281, 0.0, "R_UA must strictly HOLD appliedYawDeg at inf=281.25")

		val held = doubleArrayOf(1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0)
		val svfQuiet = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = DoubleArray(9),
			infTst = DoubleArray(9) { 500.0 },
			rTst = DoubleArray(9) { 0.96 },
			dChTst = 0.0,
			infChTst = 500.0,
			calLocked = true,
			calEdgeLocked = calLockedArr,
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = calEdgeInfo,
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 500.0,
			upFrac = 0.96,
			tstAcRms = 0.08,
		)
		val fusedQuiet = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
			svf = svfQuiet,
			upFrac = 0.96,
			calAcRms = 0.45,
			tstAcRms = 0.08,
			calLocked = true,
			appliedYawDeg = held,
		)
		for (k in 0 until 9) {
			assertEquals(held[k], fusedQuiet.fusSafeDeg[k], 0.0, "Quiet stand leaked on IMU $k")
		}
	}

	@Test
	fun testChestRoomAnchorPersistsWhenHipDisconnected() {
		val d2r = PI / 180.0
		// Only CHEST(2) is room-anchored via HMD->CHEST; HIP(0) and leg edges have 0 info (roomOk[0] = false).
		// By design, svf.chInfo reflects HIP-bridged room info (0.0 when HIP is disconnected), while nodeInfo[2] holds CHEST's anchor info.
		val calLockedArr = BooleanArray(9)
		val calEdgeInfo = DoubleArray(9)
		val svf = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = DoubleArray(9),
			infTst = DoubleArray(9),
			rTst = DoubleArray(9) { 0.92 },
			dChTst = 14.0 * d2r,
			infChTst = 500.0,
			calLocked = false,
			calEdgeLocked = calLockedArr,
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = calEdgeInfo,
			calChLocked = false,
			calChYaw = 0.0,
			calChInfo = 0.0,
			upFrac = 0.90,
			tstAcRms = 0.45,
		)
		assertFalse(svf.maskObs[0], "HIP(0) should be disconnected in this topology")
		assertTrue(svf.maskObs[2], "CHEST(2) should be room-anchored")
		assertEquals(0.0, svf.chInfo, 0.0, "chInfo must stay 0.0 when HIP(0) has no path to CHEST(2)")
		assertEquals(500.0, svf.nodeInfo[2], 1e-9, "nodeInfo[CHEST(2)] must preserve HMD->CHEST anchor info")

		val fusedStrongCh = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
			svf = svf,
			upFrac = 0.90,
			calAcRms = 0.45,
			tstAcRms = 0.45,
			calLocked = false,
		)
		assertTrue(
			fusedStrongCh.fusSafeDeg[2] > 10.0,
			"CHEST(2) room recovery must remain active without HIP(0) when nodeInfo[2]=500, got ${fusedStrongCh.fusSafeDeg[2]}",
		)
		assertEquals(0.0, fusedStrongCh.fusSafeDeg[0], 1e-9, "Disconnected HIP(0) must HOLD at 0.0 deg")
		assertEquals(0.0, fusedStrongCh.fusSafeDeg[1], 1e-9, "Disconnected WAIST(1) must HOLD at 0.0 deg")
		assertEquals(0.0, fusedStrongCh.fusSafeDeg[3], 1e-9, "Disconnected L_TH(3) must HOLD at 0.0 deg")

		// Below MIN_EDGE_INFO (150 < 180), pure-physics arbiter holds CHEST(2) cleanly without uncorroborated drift.
		val svfMidCh = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = DoubleArray(9),
			infTst = DoubleArray(9),
			rTst = DoubleArray(9) { 0.92 },
			dChTst = 14.0 * d2r,
			infChTst = 150.0,
			calLocked = false,
			calEdgeLocked = calLockedArr,
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = calEdgeInfo,
			calChLocked = false,
			calChYaw = 0.0,
			calChInfo = 0.0,
			upFrac = 0.90,
			tstAcRms = 0.45,
		)
		assertEquals(150.0, svfMidCh.nodeInfo[2], 1e-9)
		val fusedMidCh = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
			svf = svfMidCh,
			upFrac = 0.90,
			calAcRms = 0.45,
			tstAcRms = 0.45,
			calLocked = false,
			appliedYawDeg = DoubleArray(9) { if (it == 2) 3.5 else 0.0 },
		)
		assertEquals(3.5, fusedMidCh.fusSafeDeg[2], 1e-9, "CHEST(2) with inf=150 < MIN_EDGE_INFO must HOLD appliedYawDeg[2]")
		assertEquals(0.0, fusedMidCh.fusSafeDeg[3], 1e-9, "Uncorroborated leg L_TH(3) must HOLD at 0.0 deg")
	}

	@Test
	fun testBodyLocalSagittalShinGateAttenuatesPureLateralSway() {
		val ah = AutoHeadingRecovery(OnlineTrackerPositionEstimator())
		val method = AutoHeadingRecovery::class.java.getDeclaredMethod(
			"computeRawEdgeYaws",
			Int::class.javaPrimitiveType,
			DoubleArray::class.java,
			DoubleArray::class.java,
			DoubleArray::class.java,
			BooleanArray::class.java,
			Array<DoubleArray>::class.java,
			DoubleArray::class.java,
			Boolean::class.javaPrimitiveType,
			Boolean::class.javaPrimitiveType,
			Boolean::class.javaPrimitiveType,
			DoubleArray::class.java,
			DoubleArray::class.java,
		)
		method.isAccessible = true

		val n25 = 100
		val up = BooleanArray(n25) { true }
		val kf = DoubleArray(n25 * 81)
		val ahf = DoubleArray(n25 * 3)
		val edgesU6 = Array(9) { DoubleArray(6) }
		val uch = DoubleArray(3)

		// Arbitrary non-axis-aligned parent thigh heading (35 deg) to verify body-local projection.
		val psi = 35.0 * PI / 180.0
		val fx = cos(psi)
		val fz = sin(psi)
		val lx = -fz
		val lz = fx
		val fwd25 = DoubleArray(n25 * 4)
		for (i in 0 until n25) {
			val off = i * 4
			fwd25[off + 0] = fx
			fwd25[off + 1] = fz
			fwd25[off + 2] = fx
			fwd25[off + 3] = fz
		}

		val shinYawRad = 15.0 * PI / 180.0
		val ct = cos(shinYawRad)
		val st = sin(shinYawRad)

		fun evalEdgeInfos(sagAmp: Double, latAmp: Double, useFwd: Boolean): DoubleArray {
			val af = DoubleArray(n25 * 27)
			for (i in 0 until n25) {
				val s = sin(2.0 * PI * 1.2 * (i / 25.0))
				val px = (sagAmp * fx + latAmp * lx) * s
				val pz = (sagAmp * fz + latAmp * lz) * s
				// Inverse yaw rotation so huber2dYawAlignInto recovers shinYawRad cleanly.
				val cx = ct * px - st * pz
				val cz = st * px + ct * pz
				for (slot in intArrayOf(0, 3, 4)) {
					val off = i * 27 + slot * 3
					af[off] = px
					af[off + 2] = pz
				}
				for (slot in intArrayOf(5, 6)) {
					val off = i * 27 + slot * 3
					af[off] = cx
					af[off + 2] = cz
				}
			}
			val raw = method.invoke(
				ah,
				n25,
				af,
				kf,
				ahf,
				up,
				edgesU6,
				uch,
				false,
				false,
				false,
				null,
				if (useFwd) fwd25 else null,
			)
			val infField = raw::class.java.getDeclaredField("infE")
			infField.isAccessible = true
			return (infField.get(raw) as DoubleArray).copyOf()
		}

		val lateralInf = evalEdgeInfos(sagAmp = 0.0, latAmp = 2.0, useFwd = true)
		val walkInf = evalEdgeInfos(sagAmp = 2.0, latAmp = 0.0, useFwd = true)
		val walkUngatedInf = evalEdgeInfos(sagAmp = 2.0, latAmp = 0.0, useFwd = false)
		// eFwd = 0.18 sits at the exact midpoint of [0.10, 0.26] smoothstep -> condFwd = 0.5.
		val midInf = evalEdgeInfos(sagAmp = 2.0 * sqrt(0.18), latAmp = 2.0 * sqrt(0.82), useFwd = true)

		assertEquals(0.0, lateralInf[4], 1e-9, "Pure lateral sway must zero L shin info, got ${lateralInf[4]}")
		assertEquals(0.0, lateralInf[5], 1e-9, "Pure lateral sway must zero R shin info, got ${lateralInf[5]}")
		assertTrue(lateralInf[2] > 100.0, "Non-shin HIP->L_THIGH edge must not be gated by shin eFwd, got ${lateralInf[2]}")

		assertTrue(walkInf[4] > 100.0 && walkInf[5] > 100.0, "Sagittal walking swing must pass shin info cleanly")
		assertEquals(walkUngatedInf[4], walkInf[4], 1e-6, "Pure sagittal walking swing must pass with condFwd == 1.0 (L)")
		assertEquals(walkUngatedInf[5], walkInf[5], 1e-6, "Pure sagittal walking swing must pass with condFwd == 1.0 (R)")

		assertEquals(0.5 * walkInf[4], midInf[4], walkInf[4] * 0.02, "Mid-sagittal eFwd=0.18 must yield ~0.5x shin info (L)")
		assertEquals(0.5 * walkInf[5], midInf[5], walkInf[5] * 0.02, "Mid-sagittal eFwd=0.18 must yield ~0.5x shin info (R)")
	}

	/**
	 * Invariant: computeOnlineStrapWeights implements smoothstep(3.0, 12.0, nodeMe) with
	 * CHEST = 1.0, upper arms (7..8) = 0.0, parent-child min chain on thighs/shins, and
	 * 6T dropWaist mirroring HIP -> WAIST.
	 * Tier: Tier 1 (pure logic/math, parallel-safe, zero shared mutable state).
	 * Headroom budget: 1 CPU thread, < 64 MB RAM, 0 GPU VRAM.
	 */
	@Test
	fun testComputeOnlineStrapWeightsSmoothstepAndParentChildChainMonotonicity() {
		// All-zero straps: CHEST=1.0, all other body/legs/arms = 0.0
		val wZero = AutoHeadingRecovery.computeOnlineStrapWeights(DoubleArray(9))
		assertEquals(1.0, wZero[2], 0.0)
		for (k in intArrayOf(0, 1, 3, 4, 5, 6, 7, 8)) {
			assertEquals(0.0, wZero[k], 0.0, "Zero otMe must yield wStrap[$k] == 0.0")
		}

		// Converged straps: body/legs = 1.0, upper arms strictly 0.0
		val wFull = AutoHeadingRecovery.computeOnlineStrapWeights(DoubleArray(9) { 100.0 })
		for (k in 0..6) assertEquals(1.0, wFull[k], 0.0, "Converged otMe must yield wStrap[$k] == 1.0")
		assertEquals(0.0, wFull[7], 0.0, "L_UA wStrap must always be 0.0")
		assertEquals(0.0, wFull[8], 0.0, "R_UA wStrap must always be 0.0")

		// null otMe defaults to converged body/legs and 0.0 arms
		val wNull = AutoHeadingRecovery.computeOnlineStrapWeights(null)
		for (k in 0..6) assertEquals(1.0, wNull[k], 0.0)
		assertEquals(0.0, wNull[7], 0.0)
		assertEquals(0.0, wNull[8], 0.0)

		// Exact smoothstep(3.0, 12.0, x) boundaries & parent-child min on shins:
		// hipMe = 25.0, L_TH edge E2 = 7.5 (exact midpoint -> 0.5), L_SH edge E4 = 25.0 -> L_SH clamped by parent L_TH to 0.5.
		// R_TH edge E3 = 25.0 -> 1.0, R_SH edge E5 = 3.0 -> 0.0.
		val otChain = doubleArrayOf(25.0, 25.0, 7.5, 25.0, 25.0, 3.0, 25.0, 25.0, 25.0)
		val wChain = AutoHeadingRecovery.computeOnlineStrapWeights(otChain)
		assertEquals(1.0, wChain[0], 1e-12)
		assertEquals(1.0, wChain[1], 1e-12)
		assertEquals(1.0, wChain[2], 1e-12)
		assertEquals(0.5, wChain[3], 1e-12, "L_TH at me=7.5 must sit at smoothstep midpoint 0.5")
		assertEquals(0.5, wChain[5], 1e-12, "L_SH must inherit parent-child min(E2=7.5, E4=25.0) -> 0.5")
		assertEquals(1.0, wChain[4], 1e-12, "R_TH at me=25.0 must be 1.0")
		assertEquals(0.0, wChain[6], 1e-12, "R_SH at me=3.0 must be 0.0")
		assertEquals(0.0, wChain[7], 0.0)
		assertEquals(0.0, wChain[8], 0.0)

		// 6T (dropWaist = true) uses E8 for both HIP and WAIST and ignores E0/E1
		val ot6t = doubleArrayOf(25.0, 25.0, 25.0, 25.0, 25.0, 25.0, 0.0, 0.0, 7.5)
		val w6t = AutoHeadingRecovery.computeOnlineStrapWeights(ot6t, dropWaist = true)
		assertEquals(0.5, w6t[0], 1e-12, "6T HIP must read E8=7.5 -> 0.5")
		assertEquals(0.5, w6t[1], 1e-12, "6T WAIST must mirror HIP -> 0.5")
		assertEquals(0.5, w6t[3], 1e-12, "6T L_TH must be bounded by hipMe=7.5 -> 0.5")
		assertEquals(0.5, w6t[5], 1e-12, "6T L_SH must be bounded by hipMe=7.5 -> 0.5")
	}

	@Test
	fun testPurePhysicsChestHoldOnWeakOrMissingAnchorAndGazeImmuneUnwind() {
		// Part A1: weak CHEST (infChTst=120 < MIN_EDGE_INFO=180) holds appliedYawDeg cleanly.
		val svfMidChZero = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = DoubleArray(9),
			infTst = DoubleArray(9),
			rTst = DoubleArray(9) { 0.94 },
			dChTst = 0.0,
			infChTst = 120.0,
			calLocked = true,
			calEdgeLocked = BooleanArray(9) { true },
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = DoubleArray(9) { 500.0 },
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 500.0,
			upFrac = 1.0,
			tstAcRms = 0.45,
		)
		val heldChest = DoubleArray(9) { if (it == 2) 12.0 else 0.0 }
		val blockedWeakCh = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
			svf = svfMidChZero,
			upFrac = 1.0,
			calAcRms = 0.45,
			tstAcRms = 0.45,
			calLocked = true,
			appliedYawDeg = heldChest,
			sidewaysGazeActive = false,
		)
		assertEquals(
			12.0,
			blockedWeakCh.fusSafeDeg[2],
			1e-9,
			"Weak CHEST (inf=120 < MIN_EDGE_INFO) must HOLD appliedYawDeg[2], got ${blockedWeakCh.fusSafeDeg[2]}",
		)

		// Part A2: missing CHEST anchor (infChTst=0) holds regardless of sidewaysGazeActive.
		val svfNoCh = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = DoubleArray(9),
			infTst = DoubleArray(9),
			rTst = DoubleArray(9) { 0.94 },
			dChTst = 0.0,
			infChTst = 0.0,
			calLocked = true,
			calEdgeLocked = BooleanArray(9) { true },
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = DoubleArray(9),
			calChLocked = false,
			calChYaw = 0.0,
			calChInfo = 0.0,
			upFrac = 1.0,
			tstAcRms = 0.45,
		)
		for (gaze in booleanArrayOf(false, true)) {
			val noChRes = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
				svf = svfNoCh,
				upFrac = 1.0,
				calAcRms = 0.45,
				tstAcRms = 0.45,
				calLocked = true,
				appliedYawDeg = heldChest,
				sidewaysGazeActive = gaze,
			)
			assertEquals(
				12.0,
				noChRes.fusSafeDeg[2],
				1e-9,
				"Uncorroborated CHEST (inf=0, gaze=$gaze) must HOLD exact appliedYawDeg[2], got ${noChRes.fusSafeDeg[2]}",
			)
		}

		// Part B: gaze-immune unwind via Polish A scz - strong SVF4 seeing 0.0 deg during sideways head glance
		// unwinds held CHEST to +0.15 deg floor when |hold| > 2.0 and straps converged, exact 0.0 when |hold| <= 2.0,
		// and holds 12.0 when torso straps are not yet converged (wStrap[0] < 1.0).
		val strongInfo = DoubleArray(9) { 800.0 }
		val svfStrongZero = AutoHeadingRecovery.buildFactorGraphSvf4Result(
			dTst = DoubleArray(9),
			infTst = strongInfo,
			rTst = DoubleArray(9) { 0.96 },
			dChTst = 0.0,
			infChTst = 800.0,
			calLocked = true,
			calEdgeLocked = BooleanArray(9) { true },
			calEdgeYaw = DoubleArray(9),
			calEdgeInfo = strongInfo,
			calChLocked = true,
			calChYaw = 0.0,
			calChInfo = 800.0,
			upFrac = 1.0,
			tstAcRms = 0.45,
		)
		val unwindDuringGaze = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
			svf = svfStrongZero,
			upFrac = 1.0,
			calAcRms = 0.45,
			tstAcRms = 0.45,
			calLocked = true,
			appliedYawDeg = heldChest,
			sidewaysGazeActive = true,
			otMe9 = DoubleArray(9) { 25.0 },
		)
		assertEquals(
			0.15,
			unwindDuringGaze.fusSafeDeg[2],
			1e-9,
			"Polish A scz must unwind held CHEST=12.0 to +0.15 deg zero-bleed floor during sideways gaze, got ${unwindDuringGaze.fusSafeDeg[2]}",
		)
		val smallHeldChest = DoubleArray(9) { if (it == 2) 1.5 else 0.0 }
		val unwindSmallDuringGaze = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
			svf = svfStrongZero,
			upFrac = 1.0,
			calAcRms = 0.45,
			tstAcRms = 0.45,
			calLocked = true,
			appliedYawDeg = smallHeldChest,
			sidewaysGazeActive = true,
			otMe9 = DoubleArray(9) { 25.0 },
		)
		assertEquals(
			0.0,
			unwindSmallDuringGaze.fusSafeDeg[2],
			1e-9,
			"Polish A scz must clear small |hold|<=2.0 CHEST cleanly to 0.0 deg during sideways gaze",
		)
		val holdUnstrappedChest = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
			svf = svfStrongZero,
			upFrac = 1.0,
			calAcRms = 0.45,
			tstAcRms = 0.45,
			calLocked = true,
			appliedYawDeg = heldChest,
			sidewaysGazeActive = true,
			otMe9 = DoubleArray(9) { 6.0 },
		)
		assertEquals(
			12.0,
			holdUnstrappedChest.fusSafeDeg[2],
			1e-9,
			"Polish A scz must NOT zero-bleed CHEST while torso strap wStrap[0] < 1.0",
		)
	}

	/**
	 * Invariant: Polish A scz zero-bleed (|hold| <= 2.0 vs |hold| > 2.0 with +/-0.15 deg floor and
	 * wStrap >= 1.0 requirement), 3.0 deg high-conf deadzone, 0.35 deg holdFloor, and high-conf ramp
	 * match canonical SHARK pure-physics arbitration.
	 * Tier: Tier 1 (pure logic/math, parallel-safe, zero shared mutable state).
	 * Headroom budget: 1 CPU thread, < 64 MB RAM, 0 GPU VRAM.
	 */
	@Test
	fun testHighConfDeadzonePolishASczZeroBleedAndHoldFloor() {
		val d2r = PI / 180.0
		val calLockedArr = BooleanArray(9) { true }
		val strongInfo = DoubleArray(9) { 1200.0 }

		fun evalHip(
			yawDeg: Double,
			holdYawDeg: Double,
			otMeVal: Double = 25.0,
			sidewaysGaze: Boolean = false,
		): Double {
			val svf = AutoHeadingRecovery.buildFactorGraphSvf4Result(
				dTst = DoubleArray(9),
				infTst = strongInfo,
				rTst = DoubleArray(9) { 0.96 },
				dChTst = yawDeg * d2r,
				infChTst = 1200.0,
				calLocked = true,
				calEdgeLocked = calLockedArr,
				calEdgeYaw = DoubleArray(9),
				calEdgeInfo = strongInfo,
				calChLocked = true,
				calChYaw = 0.0,
				calChInfo = 1200.0,
				upFrac = 1.0,
				tstAcRms = 0.45,
			)
			val fused = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
				svf = svf,
				upFrac = 1.0,
				calAcRms = 0.45,
				tstAcRms = 0.45,
				calLocked = true,
				appliedYawDeg = DoubleArray(9) { holdYawDeg },
				sidewaysGazeActive = sidewaysGaze,
				otMe9 = DoubleArray(9) { otMeVal },
			)
			return fused.fusSafeDeg[0]
		}

		// 1. Polish A |hold| <= 2.0: 2.4 deg inside 2.5 deg scz band clears cleanly to 0.0 when straps converged.
		assertEquals(
			0.0,
			evalHip(yawDeg = 2.4, holdYawDeg = 2.0),
			1e-9,
			"2.4 deg inside |hold|<=2.0 scz band must clear to 0.0",
		)

		// 2. Polish A |hold| > 2.0:
		//    - Same-sign 2.4 deg > 2.0 deg tightened band: MUST hold 8.0 deg (prevents premature zero-bleed).
		//    - Same-sign 1.8 deg <= 2.0 deg: unwinds to syK = 1.8 deg (since |syK| >= 0.15).
		//    - Tiny 0.05 deg < 0.15 deg: clamps at +/-0.15 deg floor with sign of hold!
		//    - Opposite-sign -2.5 deg <= 2.8 deg: unwinds to syK = -2.5 deg.
		//    - Unconverged strap (otMe=7.5 -> wStrap=0.5 < 1.0): scz disabled -> holds exact 8.0 deg.
		assertEquals(
			8.0,
			evalHip(yawDeg = 2.4, holdYawDeg = 8.0),
			1e-9,
			"Polish A |hold|>2.0 must reject same-sign 2.4 deg (> 2.0) and HOLD 8.0 deg",
		)
		assertEquals(
			1.8,
			evalHip(yawDeg = 1.8, holdYawDeg = 8.0),
			1e-9,
			"Polish A |hold|>2.0 scz at syK=1.8 (>=0.15) must return syK=1.8 deg",
		)
		assertEquals(
			0.15,
			evalHip(yawDeg = 0.05, holdYawDeg = 8.0),
			1e-9,
			"Polish A |hold|>2.0 scz at |syK|<0.15 must enforce +0.15 deg floor for positive hold",
		)
		assertEquals(
			-0.15,
			evalHip(yawDeg = -0.05, holdYawDeg = -8.0),
			1e-9,
			"Polish A |hold|>2.0 scz at |syK|<0.15 must enforce -0.15 deg floor for negative hold",
		)
		assertEquals(
			-2.5,
			evalHip(yawDeg = -2.5, holdYawDeg = 8.0),
			1e-9,
			"Polish A |hold|>2.0 opposite-sign syK=-2.5 (<=2.8) must unwind to -2.5 deg",
		)
		assertEquals(
			8.0,
			evalHip(yawDeg = 1.8, holdYawDeg = 8.0, otMeVal = 7.5),
			1e-9,
			"Polish A scz must require converged wStrap >= 1.0 (hold 8.0 when otMe=7.5)",
		)

		// 3. Above 2.5 deg zero-clear band but inside 3.0 deg high-conf deadzone (2.8 deg): must hold without snapping.
		assertEquals(
			2.0,
			evalHip(yawDeg = 2.8, holdYawDeg = 2.0),
			1e-9,
			"2.8 deg outside scz band must preserve holdYaw under 3.0 deg deadzone",
		)
		assertEquals(
			0.0,
			evalHip(yawDeg = 3.0, holdYawDeg = 0.0),
			1e-9,
			"High-conf ramp must stay 0.0 at 3.0 deg deadzone edge",
		)

		// 4. Unconditional holdFloor = 0.35 prevents micro-ramp sag at 3.5 deg:
		//    softRampHighConfDeg(3.5) ~= 0.259 deg < 0.35 (with rampConf == 1.0, holdYaw = 2.0)
		//    softRampDeg(3.5) ~= 0.079 deg < 0.35 (with ptz -> rampConf == 0.0, holdYaw = 6.0).
		assertEquals(
			2.0,
			evalHip(yawDeg = 3.5, holdYawDeg = 2.0),
			1e-9,
			"Unconditional holdFloor=0.35 must preserve holdYaw when high-conf ramp output (~0.26 deg) < 0.35",
		)
		assertEquals(
			6.0,
			evalHip(yawDeg = 3.5, holdYawDeg = 6.0),
			1e-9,
			"Unconditional holdFloor=0.35 must preserve holdYaw when standard ramp output (~0.08 deg) < 0.35",
		)

		// 5. Above 3.0 deg deadzone (4.5 deg), high-conf ramp yields 2.25 deg vs standard ramp (~0.71 deg when gaze disables rc).
		val highAt45 = evalHip(yawDeg = 4.5, holdYawDeg = 0.0, sidewaysGaze = false)
		val lowAt45 = evalHip(yawDeg = 4.5, holdYawDeg = 0.0, sidewaysGaze = true)
		assertEquals(2.25, highAt45, 0.05, "High-conf ramp at 4.5 deg must reach smoothstep midpoint 2.25 deg, got $highAt45")
		assertTrue(lowAt45 < 1.0, "Standard ramp at 4.5 deg must stay below 1.0 deg, got $lowAt45")
	}

	/**
	 * Invariant: Compact 25 s ringGaze5 (125 * 8 floats) matches a 600-slot reference ring identically
	 * across 700 ticks (wrap > 125 and > 600) for chApp in {0, 15, -20}, yaw reset, pause/unpause,
	 * and direct physQ9 / HMD position motion detection.
	 * Tier: Tier 1 (pure logic/state, parallel-safe, zero shared mutable state).
	 * Headroom budget: 1 CPU thread, < 64 MB RAM, 0 GPU VRAM.
	 */
	@Test
	fun testRingGaze5WrapAround700TicksResetPauseAndPhysQ9MotionDetection() {
		fun yawQuat(deg: Double): Quaternion {
			val half = Math.toRadians(deg) * 0.5
			return Quaternion(cos(half).toFloat(), 0f, sin(half).toFloat(), 0f)
		}

		fun refHasSidewaysGaze600(
			refQ5: FloatArray,
			refV5: FloatArray,
			s5: Int,
			tLen: Int,
			chApp: Double,
		): Boolean {
			var vc = 0
			var sc = 0
			var lg = 0.0
			val iStart = if (tLen < 125) 0 else tLen - 125
			for (i in iStart until tLen) {
				val r = ((s5 + i) % 600 + 600) % 600
				val vOff = r * 21
				val qOff = r * 36
				val hx = refV5[vOff + 3].toDouble()
				val hy = refV5[vOff + 4].toDouble()
				val hz = refV5[vOff + 5].toDouble()
				val hw = refV5[vOff + 6].toDouble()
				val cx = refQ5[qOff + 8].toDouble()
				val cy = refQ5[qOff + 9].toDouble()
				val cz = refQ5[qOff + 10].toDouble()
				val cw = refQ5[qOff + 11].toDouble()
				val hfx = -2.0 * (hx * hz + hw * hy)
				val hfz = -(1.0 - 2.0 * (hx * hx + hy * hy))
				val cfx = -2.0 * (cx * cz + cw * cy)
				val cfz = -(1.0 - 2.0 * (cx * cx + cy * cy))
				if (hfx * hfx + hfz * hfz >= 0.03 && cfx * cfx + cfz * cfz >= 0.03) {
					var diff = (atan2(-hfx, -hfz) * (180.0 / PI)) - (atan2(-cfx, -cfz) * (180.0 / PI) + chApp)
					while (diff > 180.0) diff -= 360.0
					while (diff <= -180.0) diff += 360.0
					lg = abs(diff)
					vc++
					if (lg > 25.0) sc++
				}
			}
			return vc > 0 && (lg > 25.0 || (sc.toDouble() / vc) >= 0.15)
		}

		val ah = AutoHeadingRecovery(OnlineTrackerPositionEstimator())
		val ring5GenField = AutoHeadingRecovery::class.java.getDeclaredField("ring5Gen").apply { isAccessible = true }
		val refQ5 = FloatArray(600 * 36)
		val refV5 = FloatArray(600 * 21)
		var refW = 0
		var refN = 0
		val qImu = Array(9) { Quaternion.IDENTITY }
		val pHmd = Vector3(0f, 1.65f, 0f)
		val chAppList = doubleArrayOf(0.0, 15.0, -20.0)

		for (tick in 0 until 700) {
			val chestDeg = 10.0 * sin(0.03 * tick)
			val hmdDeg = when (tick) {
				in 200..225 -> chestDeg + 40.0
				in 371..380 -> chestDeg + 35.0
				in 610..635 -> chestDeg - 32.0
				else -> chestDeg + 5.0
			}
			val qChest = yawQuat(chestDeg)
			val qHmd = yawQuat(hmdDeg)
			for (j in 0 until 9) qImu[j] = Quaternion.IDENTITY
			qImu[2] = qChest

			ah.ingestDirect5HzAnd25Hz(
				qImu9 = qImu,
				pHmd = pHmd,
				qHmd = qHmd,
				pLHand = Vector3.NULL,
				qLHand = Quaternion.IDENTITY,
				pRHand = Vector3.NULL,
				qRHand = Quaternion.IDENTITY,
				push5Hz = true,
				push25Hz = false,
				dtS = 0.2,
			)

			val rSlot = refW % 600
			refQ5[rSlot * 36 + 8] = qChest.x
			refQ5[rSlot * 36 + 9] = qChest.y
			refQ5[rSlot * 36 + 10] = qChest.z
			refQ5[rSlot * 36 + 11] = qChest.w
			refV5[rSlot * 21 + 3] = qHmd.x
			refV5[rSlot * 21 + 4] = qHmd.y
			refV5[rSlot * 21 + 5] = qHmd.z
			refV5[rSlot * 21 + 6] = qHmd.w
			refW++
			refN = min(refN + 1, 600)

			val w5 = ah.getRing5WriteForTest()
			val tLen = ah.getRing5CountForTest()
			assertEquals(tick + 1, w5)
			assertEquals(min(tick + 1, AutoHeadingRecovery.RING_GAZE5_CAP), tLen)
			assertEquals((tick + 1) * AutoHeadingRecovery.SAMPLE_DT_5, ah.getMonotonicClockSForTest(), 1e-9)

			val s5New = ((w5 - tLen) % AutoHeadingRecovery.RING_GAZE5_CAP + AutoHeadingRecovery.RING_GAZE5_CAP) % AutoHeadingRecovery.RING_GAZE5_CAP
			val s5Ref = ((refW - refN) % 600 + 600) % 600
			val gazeCopy = ah.getRingGaze5CopyForTest()
			for (chApp in chAppList) {
				val got = ah.hasSidewaysGazeRing(gazeCopy, s5New, tLen, chApp)
				val exp = refHasSidewaysGaze600(refQ5, refV5, s5Ref, refN, chApp)
				assertEquals(exp, got, "ringGaze5 mismatch at tick=$tick, chApp=$chApp")
			}
		}

		// Yaw reset & pause/unpause ring flush parity
		val genBefore = ring5GenField.getInt(ah)
		ah.onYawReset()
		assertEquals(0, ah.getRing5CountForTest())
		assertEquals(0, ah.getRing5WriteForTest())
		assertEquals(genBefore + 1, ring5GenField.getInt(ah))

		repeat(5) {
			ah.ingestDirect5HzAnd25Hz(qImu, pHmd, Quaternion.IDENTITY, Vector3.NULL, Quaternion.IDENTITY, Vector3.NULL, Quaternion.IDENTITY, true, false, 0.2)
		}
		assertEquals(5, ah.getRing5CountForTest())
		val genPrePause = ring5GenField.getInt(ah)
		ah.setPausedForTrackingState(true)
		assertEquals(genPrePause + 1, ring5GenField.getInt(ah))
		ah.onUnpauseTracking()
		assertEquals(0, ah.getRing5CountForTest())
		assertEquals(0, ah.getRing5WriteForTest())

		// Direct physQ9 & HMD position motion detection parity
		val ahMot = AutoHeadingRecovery(OnlineTrackerPositionEstimator())
		val qId = Array(9) { Quaternion.IDENTITY }
		ahMot.setMotionSinceLastInferForTest(false)
		ahMot.ingestDirect5HzAnd25Hz(qId, pHmd, Quaternion.IDENTITY, Vector3.NULL, Quaternion.IDENTITY, Vector3.NULL, Quaternion.IDENTITY, true, false, 0.2)
		assertTrue(ahMot.getMotionSinceLastInferForTest(), "First 5 Hz tick must set motionSinceLastInfer=true")

		ahMot.setMotionSinceLastInferForTest(false)
		ahMot.ingestDirect5HzAnd25Hz(qId, pHmd, Quaternion.IDENTITY, Vector3.NULL, Quaternion.IDENTITY, Vector3.NULL, Quaternion.IDENTITY, true, false, 0.2)
		assertFalse(ahMot.getMotionSinceLastInferForTest(), "Identical 5 Hz tick must leave motionSinceLastInfer=false")

		qId[5] = yawQuat(1.0)
		ahMot.setMotionSinceLastInferForTest(false)
		ahMot.ingestDirect5HzAnd25Hz(qId, pHmd, Quaternion.IDENTITY, Vector3.NULL, Quaternion.IDENTITY, Vector3.NULL, Quaternion.IDENTITY, true, false, 0.2)
		assertTrue(ahMot.getMotionSinceLastInferForTest(), "1 deg rotation on slot 5 must set motionSinceLastInfer=true")

		ahMot.setMotionSinceLastInferForTest(false)
		ahMot.ingestDirect5HzAnd25Hz(qId, pHmd, Quaternion.IDENTITY, Vector3.NULL, Quaternion.IDENTITY, Vector3.NULL, Quaternion.IDENTITY, true, false, 0.2)
		assertFalse(ahMot.getMotionSinceLastInferForTest(), "Repeated identical pose must leave motionSinceLastInfer=false")

		ahMot.setMotionSinceLastInferForTest(false)
		ahMot.ingestDirect5HzAnd25Hz(qId, Vector3(0.006f, 1.65f, 0f), Quaternion.IDENTITY, Vector3.NULL, Quaternion.IDENTITY, Vector3.NULL, Quaternion.IDENTITY, true, false, 0.2)
		assertTrue(ahMot.getMotionSinceLastInferForTest(), "6 mm HMD translation must set motionSinceLastInfer=true")
	}

	/**
	 * Invariant: arbitrateSvf4PurePhysics holds exact appliedYawDeg on unobservable legs,
	 * unstrapped legs, uncorroborated CHEST/HIP, upper arms (k >= 7), and posture HOLD, while
	 * recovering observable strapped R_TH cleanly.
	 * Tier: Tier 1 (pure logic/math, parallel-safe, zero shared mutable state).
	 * Headroom budget: 1 CPU thread, < 64 MB RAM, 0 GPU VRAM.
	 */
	@Test
	fun testArbitrateSvf4PurePhysicsHoldsUnobservableUnstrappedUncorroboratedAndArms() {
		val svfCor = DoubleArray(9) { 22.0 }
		val svfMask = BooleanArray(9) { true }
		val svfEok = BooleanArray(9) { true }
		val svfEcal = DoubleArray(9) { 400.0 }
		val svfEr = DoubleArray(9) { 0.96 }
		val appYaw = doubleArrayOf(4.5, -3.0, 7.25, -8.5, 5.0, 6.25, -9.75, 11.0, -12.0)
		val otMeAll = DoubleArray(9) { 25.0 }

		fun mkSvf(ni: DoubleArray, chInfo: Double): AutoHeadingRecovery.Svf4HeadingResult = AutoHeadingRecovery.Svf4HeadingResult(
			corObsDeg = svfCor,
			maskObs = svfMask,
			nodeInfo = ni,
			chInfo = chInfo,
			uprightFrac = 1.0,
			meanEdgeR = 0.96,
			tstAcRms = 0.60,
			testNodeInfo = ni,
			edgeOk = svfEok,
			edgeCalInfo = svfEcal,
			edgeR = svfEr,
			graphSolved = true,
		)

		// (a) All-unobservable legs (svfNi[3..6] = 0.0) hold exact appYaw[3..6].
		val resA = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
			svf = mkSvf(doubleArrayOf(450.0, 450.0, 450.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 450.0),
			upFrac = 1.0,
			calAcRms = 0.60,
			tstAcRms = 0.60,
			calLocked = true,
			appliedYawDeg = appYaw,
			otMe9 = otMeAll,
		)
		assertTrue(resA.svfBandOk)
		for (k in 3..6) {
			assertEquals(appYaw[k], resA.fusSafeDeg[k], 1e-12, "Unobservable leg $k drifted")
		}

		// (b) Observable R_TH (svfNi[4]=450, E3=25) recovers while unobservable L_TH (svfNi[3]=0)
		//     and unstrapped R_SH (otMe[5]=0 -> wStrap[6]=0) hold exact appYaw.
		val otMeB = doubleArrayOf(25.0, 25.0, 25.0, 25.0, 25.0, 0.0, 0.0, 0.0, 25.0)
		val resB = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
			svf = mkSvf(doubleArrayOf(450.0, 450.0, 450.0, 0.0, 450.0, 0.0, 450.0, 500.0, 500.0), 450.0),
			upFrac = 1.0,
			calAcRms = 0.60,
			tstAcRms = 0.60,
			calLocked = true,
			appliedYawDeg = appYaw,
			otMe9 = otMeB,
		)
		assertTrue(resB.svfBandOk)
		assertEquals(1.0, resB.wStrap[4], 1e-12)
		assertEquals(0.0, resB.wStrap[6], 0.0)
		assertEquals(0.0, resB.wStrap[7], 0.0)
		assertEquals(0.0, resB.wStrap[8], 0.0)
		assertTrue(resB.fusSafeDeg[4] > appYaw[4] + 10.0, "Observable R_TH did not recover: ${resB.fusSafeDeg[4]}")
		assertEquals(appYaw[3], resB.fusSafeDeg[3], 1e-12)
		assertEquals(appYaw[5], resB.fusSafeDeg[5], 1e-12)
		assertEquals(appYaw[6], resB.fusSafeDeg[6], 1e-12)
		assertEquals(appYaw[7], resB.fusSafeDeg[7], 1e-12, "L_UA must always hold exact appYaw[7]")
		assertEquals(appYaw[8], resB.fusSafeDeg[8], 1e-12, "R_UA must always hold exact appYaw[8]")

		// (c) Uncorroborated CHEST/HIP (chInfo = 0, svfNi[2] = 0) hold exact appYaw[0], appYaw[2].
		val resC = AutoHeadingRecovery.arbitrateSvf4PurePhysics(
			svf = mkSvf(doubleArrayOf(450.0, 450.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), 0.0),
			upFrac = 1.0,
			calAcRms = 0.60,
			tstAcRms = 0.60,
			calLocked = true,
			appliedYawDeg = appYaw,
			otMe9 = otMeAll,
		)
		assertTrue(resC.svfBandOk)
		assertEquals(appYaw[0], resC.fusSafeDeg[0], 1e-12, "Uncorroborated HIP drifted: ${resC.fusSafeDeg[0]}")
		assertEquals(appYaw[2], resC.fusSafeDeg[2], 1e-12, "Uncorroborated CHEST drifted: ${resC.fusSafeDeg[2]}")
	}

	/**
	 * Invariant: Pre-first-eval (!hasEvaluatedSinceReset) walking activates BgRef bodyAllowed via
	 * isPrewarmLiveMotionOk(), whereas post-first-eval (hasEvaluatedSinceReset && !lastSvfBandOk)
	 * quiet standing strictly HOLDs (stepBackgroundHeadingFusion returns false) even while ring5Count < 100.
	 * Tier: Tier 1 (pure logic/state, parallel-safe, zero shared mutable state).
	 * Headroom budget: 1 CPU thread, < 64 MB RAM, 0 GPU VRAM.
	 */
	@Test
	fun testWarmupDecouplingPreFirstEvalWalkingVsPostFirstEvalQuietStandHold() {
		val strap = OnlineTrackerPositionEstimator()
		val ah = AutoHeadingRecovery(strap)
		val rA = DoubleArray(81) { idx -> if (idx % 9 == 0 || idx % 9 == 4 || idx % 9 == 8) 1.0 else 0.0 }
		val pH = doubleArrayOf(0.0, 1.65, 0.0)
		val qImu = Array(9) { Quaternion.IDENTITY }
		val pHmd = Vector3(0f, 1.65f, 0f)
		val aWalk = DoubleArray(27)
		val aZero = DoubleArray(27)
		val dt = 0.04
		var tSec = 0.0

		// Warm SVF4 (1.5 s) + push ~62 upright walking 25 Hz frames (~0.36 m/s^2 filtered) BEFORE any eval
		// so ring25Write == 60 updates lastUprightFrac = 1.0 while ring5Count stays < MIN_5HZ_FRAMES (100).
		for (i in 0 until 100) {
			val ax = 0.45 * sin(2.0 * PI * 1.0 * tSec)
			val az = 0.45 * cos(2.0 * PI * 1.0 * tSec)
			for (s in 0 until 9) {
				aWalk[s * 3 + 0] = ax
				aWalk[s * 3 + 2] = az
			}
			strap.stepDirect(dt, aWalk, rA, pH)
			ah.ingestDirect5HzAnd25Hz(
				qImu9 = qImu,
				pHmd = pHmd,
				qHmd = Quaternion.IDENTITY,
				pLHand = Vector3.NULL,
				qLHand = Quaternion.IDENTITY,
				pRHand = Vector3.NULL,
				qRHand = Quaternion.IDENTITY,
				push5Hz = (i % 5 == 0),
				push25Hz = true,
				dtS = dt,
			)
			tSec += dt
		}
		assertTrue(strap.svfValid, "Expected SVF4 valid after 3.0 s")
		assertTrue(ah.getRing5CountForTest() < AutoHeadingRecovery.MIN_5HZ_FRAMES)

		val bgRes = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			valid = true
			solveSeq = 1L
			rc = 0
			tPubSec = 2.0
			tSolveSec = 3.0
			windowEndTSec = 3.0
			windowDurSec = 3.0
			hasLeftArm = true
			hasRightArm = true
			for (k in 0 until 7) {
				psiBgDeg[k] = 10.0
				sigmaBgDeg[k] = 4.0
				obsState[k] = BackgroundReferenceEstimator.OBS_OBSERVED
				lsPub9x9[k * 9 + k] = 50.0
			}
		}
		val otMeFull = DoubleArray(9) { 25.0 }
		val preEvalAllowed = ah.stepBackgroundHeadingFusion(
			bgRes = bgRes,
			nowSec = 4.0,
			dtS = 0.02,
			expectedRc = 0,
			otpeGreenMinEig = otMeFull,
		)
		assertTrue(
			preEvalAllowed,
			"Pre-first-eval walking must activate BgRef bodyAllowed via !hasEvaluatedSinceReset",
		)

		// Transition to quiet standing (8.0 s = 200 ticks @ 25 Hz of zero accel -> tstAcRms < 0.15 < 0.20)
		// and run first evaluation -> sets hasEvaluatedSinceReset = true, lastSvfBandOk = false.
		for (i in 0 until 200) {
			strap.stepDirect(dt, aZero, rA, pH)
			ah.ingestDirect5HzAnd25Hz(
				qImu9 = qImu,
				pHmd = pHmd,
				qHmd = Quaternion.IDENTITY,
				pLHand = Vector3.NULL,
				qLHand = Quaternion.IDENTITY,
				pRHand = Vector3.NULL,
				qRHand = Quaternion.IDENTITY,
				push5Hz = (i % 5 == 0),
				push25Hz = true,
				dtS = dt,
			)
			tSec += dt
		}
		val quietSnap = ah.runInferenceCycleOnce(0L, false)
		assertFalse(quietSnap.svfBandOk, "Quiet standing evaluation must report svfBandOk = false")
		assertTrue(
			ah.getRing5CountForTest() < AutoHeadingRecovery.MIN_5HZ_FRAMES,
			"ring5Count must still be < 100 to verify !hasEvaluatedSinceReset replaced ring5Count < MIN_5HZ_FRAMES",
		)

		// Even with fresh walking samples in ringAf before the next eval, post-eval !lastSvfBandOk strictly HOLDs.
		for (i in 0 until 25) {
			val ax = 0.45 * sin(2.0 * PI * 1.0 * tSec)
			val az = 0.45 * cos(2.0 * PI * 1.0 * tSec)
			for (s in 0 until 9) {
				aWalk[s * 3 + 0] = ax
				aWalk[s * 3 + 2] = az
			}
			strap.stepDirect(dt, aWalk, rA, pH)
			ah.ingestDirect5HzAnd25Hz(
				qImu9 = qImu,
				pHmd = pHmd,
				qHmd = Quaternion.IDENTITY,
				pLHand = Vector3.NULL,
				qLHand = Quaternion.IDENTITY,
				pRHand = Vector3.NULL,
				qRHand = Quaternion.IDENTITY,
				push5Hz = (i % 5 == 0),
				push25Hz = true,
				dtS = dt,
			)
			tSec += dt
		}
		val postEvalQuietHold = ah.stepBackgroundHeadingFusion(
			bgRes = bgRes,
			nowSec = 12.0,
			dtS = 0.02,
			expectedRc = 0,
			otpeGreenMinEig = otMeFull,
		)
		assertFalse(
			postEvalQuietHold,
			"Post-first-eval (!lastSvfBandOk) must strictly HOLD BgRef bodyAllowed instead of re-entering prewarm",
		)
	}

	/**
	 * Invariant (PR Review P1): AutoHeadingRecovery.runInferenceCycleOnce never clobbers
	 * lastHmdOffHead=true back to false across posture-hold, stationary-skip, or commit paths,
	 * holds targetSafeDeg == onlineAppliedYawDeg with svfBandOk=false and pausedPosture=true
	 * when off-head, and ingestPreHeadingFromSkeleton syncs sharedPosture.hmdOffHead before the
	 * !hmdLive / !allBodyFresh early return.
	 * Tier: Tier 1 (pure logic/state, parallel-safe, zero shared mutable state).
	 * Headroom budget: 1 CPU thread, < 64 MB RAM, 0 GPU VRAM.
	 */
	@Test
	fun testRunInferenceCycleOncePreservesHmdOffHeadAndHoldsTargetSafeDeg() {
		val strap = OnlineTrackerPositionEstimator()
		val ah = AutoHeadingRecovery(strap)
		val rA = DoubleArray(81) { idx -> if (idx % 9 == 0 || idx % 9 == 4 || idx % 9 == 8) 1.0 else 0.0 }
		val pH = doubleArrayOf(0.0, 1.65, 0.0)
		val qImu = Array(9) { Quaternion.IDENTITY }
		val pHmd = Vector3(0f, 1.65f, 0f)
		val aWalk = DoubleArray(27)
		val dt = 0.04
		var tSec = 0.0

		for (i in 0 until 100) {
			val ax = 0.45 * sin(2.0 * PI * 1.0 * tSec)
			val az = 0.45 * cos(2.0 * PI * 1.0 * tSec)
			for (s in 0 until 9) {
				aWalk[s * 3 + 0] = ax
				aWalk[s * 3 + 2] = az
			}
			strap.stepDirect(dt, aWalk, rA, pH)
			ah.ingestDirect5HzAnd25Hz(
				qImu9 = qImu,
				pHmd = pHmd,
				qHmd = Quaternion.IDENTITY,
				pLHand = Vector3.NULL,
				qLHand = Quaternion.IDENTITY,
				pRHand = Vector3.NULL,
				qRHand = Quaternion.IDENTITY,
				push5Hz = (i % 5 == 0),
				push25Hz = true,
				dtS = dt,
			)
			tSec += dt
		}

		// Seed non-zero onlineAppliedYawDeg and perturb targetSafeDeg to a distinct value
		ah.setTargetSafeDegForTest(DoubleArray(9) { 6.0 })
		ah.stepMheDtForTest(2.0)
		val heldYaw = ah.getOnlineAppliedYawDegCopyForTest()
		assertTrue(heldYaw[2] > 0.5, "Expected non-zero onlineAppliedYawDeg[2], got ${heldYaw[2]}")
		ah.setTargetSafeDegForTest(DoubleArray(9) { 18.0 })

		// 1. Off-head at inference start must preserve lastHmdOffHead=true and hold targetSafeDeg
		ah.setHmdOffHeadForTest(true)
		val snapOff = ah.runInferenceCycleOnce(paceSliceNs = 0L, allowStationarySkip = false)
		assertTrue(ah.isHmdOffHeadLatest(), "runInferenceCycleOnce must never clobber lastHmdOffHead=true")
		assertFalse(snapOff.svfBandOk, "Off-head inference must report svfBandOk=false")
		assertEquals(0.0, snapOff.uprightFrac, 0.0, "Off-head inference must report uprightFrac=0.0")
		assertTrue(ah.isPausedPosture(), "Off-head inference must publish pausedPosture=true")
		val tgtAfterOff = ah.getTargetSafeDegForTest()
		for (k in 0 until 9) {
			assertEquals(heldYaw[k], tgtAfterOff[k], 1e-9, "targetSafeDeg[$k] must hold onlineAppliedYawDeg while off-head")
		}

		// 2. Stationary-skip path must also preserve lastHmdOffHead=true
		ah.setMotionSinceLastInferForTest(false)
		ah.runInferenceCycleOnce(paceSliceNs = 0L, allowStationarySkip = true)
		assertTrue(ah.isHmdOffHeadLatest(), "Stationary skip must never clobber lastHmdOffHead=true")

		// 3. ingestPreHeadingFromSkeleton must sync sharedPosture.hmdOffHead BEFORE !hmdLive early return
		val headTr = Tracker(
			device = null,
			id = 1,
			name = "hmd",
			trackerPosition = TrackerPosition.HEAD,
			hasPosition = true,
			hasRotation = true,
			isHmd = true,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.DISCONNECTED
			position = Vector3(0f, 1.65f, 0f)
			setRotation(Quaternion.IDENTITY)
		}
		val bodyPositions = listOf(
			TrackerPosition.HIP,
			TrackerPosition.WAIST,
			TrackerPosition.CHEST,
			TrackerPosition.LEFT_UPPER_LEG,
			TrackerPosition.RIGHT_UPPER_LEG,
			TrackerPosition.LEFT_LOWER_LEG,
			TrackerPosition.RIGHT_LOWER_LEG,
		)
		val trackers = ArrayList<Tracker>(1 + bodyPositions.size)
		trackers.add(headTr)
		for ((idx, pos) in bodyPositions.withIndex()) {
			trackers.add(
				Tracker(
					device = null,
					id = 10 + idx,
					name = "tr-${pos.name}",
					trackerPosition = pos,
					hasRotation = true,
					allowReset = true,
					allowMounting = true,
					trackRotDirection = false,
				).apply {
					status = TrackerStatus.OK
					needReset = false
					setRotation(Quaternion.IDENTITY)
				},
			)
		}
		val hpm = HumanPoseManager(trackers)
		val skel = HumanSkeleton(hpm, trackers)
		try {
			val strapLive = OnlineTrackerPositionEstimator()
			strapLive.onMountingOrFullReset(skel)
			val ahLive = AutoHeadingRecovery(strapLive)
			ahLive.setEnabledState(true)
			val ps = PostureAndStandingState()
			ps.stepDirect(0.005, 0.0, 1.60, 0.0, true, 0.0, 0.0, 0.0, 1.0, true, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, true)
			assertTrue(ps.stepSeq > 0L && ps.hmdOffHead)
			ahLive.setHmdOffHeadForTest(false)
			ahLive.ingestPreHeadingFromSkeleton(skel, nowNs = 10_000_000_000L, sharedPosture = ps)
			assertTrue(
				ahLive.isHmdOffHeadLatest(),
				"ingestPreHeadingFromSkeleton must sync sharedPosture.hmdOffHead even when !hmdLive returns early",
			)
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}

	/**
	 * Invariant (PR Review P2): OnlineTrackerPositionEstimator.copyEdgeMinEigIfNotSlipSnapshot
	 * atomically copies finite positive unslipped edgeMinEig, zeroes suspected-slip / non-finite /
	 * non-positive edges and trailing output entries, and resetCold() zeroes the published snapshot.
	 * Tier: Tier 1 (pure logic/state, parallel-safe, zero shared mutable state).
	 * Headroom budget: 1 CPU thread, < 64 MB RAM, 0 GPU VRAM.
	 */
	@Test
	fun testOtpeCopyEdgeMinEigIfNotSlipSnapshotZeroesSlippedAndPreservesUnslipped() {
		val otpe = OnlineTrackerPositionEstimator()
		val meField = OnlineTrackerPositionEstimator::class.java.getDeclaredField("edgeMinEig")
		meField.isAccessible = true
		val slipField = OnlineTrackerPositionEstimator::class.java.getDeclaredField("edgeSuspectedSlip")
		slipField.isAccessible = true
		val pubMethod = OnlineTrackerPositionEstimator::class.java.getDeclaredMethod("publishHeadingSnapshot")
		pubMethod.isAccessible = true

		val meArr = meField.get(otpe) as DoubleArray
		val slipArr = slipField.get(otpe) as BooleanArray
		val seeded = doubleArrayOf(22.5, 18.0, 45.0, 50.0, 42.0, 0.0, Double.NaN, -3.0, 28.0)
		for (e in seeded.indices) meArr[e] = seeded[e]
		slipArr[3] = true
		pubMethod.invoke(otpe)

		val out = DoubleArray(12) { 99.0 }
		otpe.copyEdgeMinEigIfNotSlipSnapshot(out)
		assertEquals(22.5, out[0], 0.0)
		assertEquals(18.0, out[1], 0.0)
		assertEquals(45.0, out[2], 0.0)
		assertEquals(0.0, out[3], 0.0, "Suspected-slip edge 3 must be zeroed")
		assertEquals(42.0, out[4], 0.0)
		assertEquals(0.0, out[5], 0.0)
		assertEquals(0.0, out[6], 0.0, "NaN edgeMinEig must be zeroed")
		assertEquals(0.0, out[7], 0.0, "Negative edgeMinEig must be zeroed")
		assertEquals(28.0, out[8], 0.0)
		for (e in 9 until out.size) {
			assertEquals(0.0, out[e], 0.0, "Trailing output slot $e must be zeroed")
		}

		// resetCold() must clear snapshotEdgeMinEigIfNotSlip under headingSnapshotLock
		otpe.resetCold()
		out.fill(77.0)
		otpe.copyEdgeMinEigIfNotSlipSnapshot(out)
		for (e in out.indices) {
			assertEquals(0.0, out[e], 0.0, "resetCold() must clear snapshot slot $e to 0.0")
		}
	}

	/**
	 * Invariant (PR Re-Review P2): A mid-solve flip of lastHmdOffHead to true arriving at
	 * ringLock #2 inside <= 60 s CAL_WINDOW_MAX_S must abort early without force-locking
	 * calLocked / calEdgeLocked / calChLocked, hold targetSafeDeg == onlineAppliedYawDeg,
	 * preserve lastHmdOffHead == true, and publish pausedPosture == true and svfBandOk == false.
	 * Tier: Tier 1 (pure logic/state, parallel-safe, zero shared mutable state).
	 * Headroom budget: 1 CPU thread, < 64 MB RAM, 0 GPU VRAM.
	 */
	@Test
	fun testMidSolveOffHeadFlipAtRingLock2DoesNotForceLockCalAndHoldsTargetSafeDeg() {
		val strap = OnlineTrackerPositionEstimator()
		val ah = AutoHeadingRecovery(strap)
		val rA = DoubleArray(81) { idx -> if (idx % 9 == 0 || idx % 9 == 4 || idx % 9 == 8) 1.0 else 0.0 }
		val pH = doubleArrayOf(0.0, 1.65, 0.0)
		val qImu = Array(9) { Quaternion.IDENTITY }
		val pHmd = Vector3(0f, 1.65f, 0f)
		val aWalk = DoubleArray(27)
		val dt = 0.04
		var tSec = 0.0

		for (i in 0 until 100) {
			val ax = 0.45 * sin(2.0 * PI * 1.0 * tSec)
			val az = 0.45 * cos(2.0 * PI * 1.0 * tSec)
			for (s in 0 until 9) {
				aWalk[s * 3 + 0] = ax
				aWalk[s * 3 + 2] = az
			}
			strap.stepDirect(dt, aWalk, rA, pH)
			ah.ingestDirect5HzAnd25Hz(
				qImu9 = qImu,
				pHmd = pHmd,
				qHmd = Quaternion.IDENTITY,
				pLHand = Vector3.NULL,
				qLHand = Quaternion.IDENTITY,
				pRHand = Vector3.NULL,
				qRHand = Quaternion.IDENTITY,
				push5Hz = (i % 5 == 0),
				push25Hz = true,
				dtS = dt,
			)
			tSec += dt
		}

		// Seed non-zero onlineAppliedYawDeg, perturb targetSafeDeg, start solve on-head, then flip off-head at ringLock #2
		ah.setTargetSafeDegForTest(DoubleArray(9) { 6.0 })
		ah.stepMheDtForTest(2.0)
		val heldYaw = ah.getOnlineAppliedYawDegCopyForTest()
		assertTrue(heldYaw[2] > 0.5, "Expected non-zero onlineAppliedYawDeg[2], got ${heldYaw[2]}")
		ah.setTargetSafeDegForTest(DoubleArray(9) { 18.0 })
		ah.setHmdOffHeadForTest(false)
		assertFalse(ah.isCalLocked(), "Precondition: calLocked must start false inside <= 60 s window")

		ah.testFlipOffHeadAtRingLock2 = true
		val snapMid = ah.runInferenceCycleOnce(paceSliceNs = 0L, allowStationarySkip = false)

		assertFalse(ah.isCalLocked(), "Mid-solve off-head flip at ringLock #2 must NOT force-lock calLocked=true")
		assertFalse(ah.isCalChLockedForTest(), "Mid-solve off-head flip must NOT force-lock calChLocked=true")
		assertTrue(
			ah.getCalEdgeLockedForTest().none { it },
			"Mid-solve off-head flip must NOT force-lock any calEdgeLocked entries",
		)
		assertTrue(ah.isHmdOffHeadLatest(), "lastHmdOffHead must remain true after mid-solve abort")
		assertFalse(snapMid.svfBandOk, "Mid-solve off-head abort must report svfBandOk=false")
		assertEquals(0.0, snapMid.uprightFrac, 0.0, "Mid-solve off-head abort must report uprightFrac=0.0")
		assertTrue(ah.isPausedPosture(), "Mid-solve off-head abort must publish pausedPosture=true")
		val tgtAfter = ah.getTargetSafeDegForTest()
		for (k in 0 until 9) {
			assertEquals(heldYaw[k], tgtAfter[k], 1e-9, "targetSafeDeg[$k] must hold onlineAppliedYawDeg")
		}
	}
}

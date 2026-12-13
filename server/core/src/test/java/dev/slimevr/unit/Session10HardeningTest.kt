package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.AnalyticalSmoothSpine
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator
import dev.slimevr.tracking.processor.ik.FrontEndSignalBus
import dev.slimevr.tracking.processor.ik.IkHeadingConfig
import dev.slimevr.tracking.processor.ik.IkHeadingConfigManager
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.PhysicsProportionsCalibrator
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
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.io.File
import java.nio.file.Path
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin

class Session10HardeningTest {

	companion object {
		val REAL_SLIMEBIN_230708 = File(
			"E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate\\rec_2026-11-23_230708.slimebin",
		)
		val REAL_SLIMEBIN_032604 = File(
			"E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate\\rec_2026-11-24_032604.slimebin",
		)
		private const val RAD_TO_DEG = 180.0 / PI

		private val NIKKI_OFFSETS = mapOf(
			SkeletonConfigOffsets.HEAD to 0.14266f,
			SkeletonConfigOffsets.NECK to 0.07949f,
			SkeletonConfigOffsets.UPPER_CHEST to 0.19991f,
			SkeletonConfigOffsets.CHEST to 0.19991f,
			SkeletonConfigOffsets.WAIST to 0.18464f,
			SkeletonConfigOffsets.HIP to 0.041122817f,
			SkeletonConfigOffsets.UPPER_LEG to 0.41781f,
			SkeletonConfigOffsets.LOWER_LEG to 0.50828f,
			SkeletonConfigOffsets.UPPER_ARM to 0.31701f,
			SkeletonConfigOffsets.LOWER_ARM to 0.29422f,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.26f,
			SkeletonConfigOffsets.SHOULDERS_WIDTH to 0.35f,
		)

		class SlimebinSlice(
			val t: DoubleArray,
			val rc: IntArray,
			val pHmd: Array<Vector3>,
			val qHmd: Array<Quaternion>,
			val pLHand: Array<Vector3>,
			val qLHand: Array<Quaternion>,
			val pRHand: Array<Vector3>,
			val qRHand: Array<Quaternion>,
			val qRawFlat: Array<FloatArray>, // 36 floats (x,y,z,w) x 9
			val qAdjFlat: Array<FloatArray>, // 36 floats (x,y,z,w) x 9
			val aRawFlat: Array<FloatArray>, // 27 floats x 9
			val rAdjAll: Array<DoubleArray>, // 81 doubles x 9
			val aWorldAll: Array<DoubleArray>, // 27 doubles x 9
		)

		/**
		 * Streams ONLY the requested `[tStartS, tEndS]` time window via [SlimebinTestCache]
		 * (< 20 MB RAM, buffered & cached across tests, never loads full 853 MB file!).
		 */
		fun loadSlimebinSlice(
			file: File,
			tStartS: Double,
			tEndS: Double,
			stride: Int = 3,
		): SlimebinSlice {
			val s = SlimebinTestCache.loadSlice(file, tStartS, tEndS, stride = stride)
			return SlimebinSlice(
				t = s.t,
				rc = s.rc,
				pHmd = s.pHmd,
				qHmd = s.qHmd,
				pLHand = s.pLHand,
				qLHand = s.qLHand,
				pRHand = s.pRHand,
				qRHand = s.qRHand,
				qRawFlat = s.qRawFlat,
				qAdjFlat = s.qAdjFlat,
				aRawFlat = s.aRawFlat,
				rAdjAll = s.rAdjAll,
				aWorldAll = s.aWorldAll,
			)
		}

		private fun makeSkeleton(offsets: Map<SkeletonConfigOffsets, Float> = NIKKI_OFFSETS): Triple<HumanPoseManager, HumanSkeleton, Pair<Tracker, Array<Tracker>>> {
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
				setRotation(Quaternion.IDENTITY)
			}
			val head = makeT(0, TrackerPosition.HEAD, isHmd = true)
			val imus = arrayOf(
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
			val all = listOf(head) + imus.toList()
			val hpm = HumanPoseManager(all, offsets)
			return Triple(hpm, hpm.skeleton, head to imus)
		}

		private fun flatToQuatArray(flat36: FloatArray): Array<Quaternion> = Array(9) { j ->
			val o = j * 4
			Quaternion(flat36[o + 3], flat36[o + 0], flat36[o + 1], flat36[o + 2]).unit()
		}

		private fun applyYawToFlatQuat(flat36: FloatArray, k: Int, deg: Double): FloatArray {
			val out = flat36.copyOf()
			val half = Math.toRadians(deg) * 0.5
			val rw = cos(half).toFloat()
			val ry = sin(half).toFloat()
			val o = k * 4
			val qx = out[o + 0]
			val qy = out[o + 1]
			val qz = out[o + 2]
			val qw = out[o + 3]
			out[o + 0] = rw * qx + ry * qz
			out[o + 1] = rw * qy + ry * qw
			out[o + 2] = rw * qz - ry * qx
			out[o + 3] = rw * qw - ry * qy
			return out
		}
	}

	@Test
	fun testP0_3_WarmStartPersistenceAcceptsChestUaRadialUpTo30Cm(@TempDir tmpDir: Path) {
		val cfgPath = tmpDir.resolve("ik_heading_config.yml")
		val cfgMgr = IkHeadingConfigManager(cfgPath)

		// Realistic Nikki front-chest CH->L_UA / CH->R_UA with parent radial = 0.265 m (between old 0.22 and new 0.30 m!)
		val nikkiStrap = linkedMapOf(
			"HIP->WAIST" to listOf(0.0, 0.02, 0.04, 0.0, -0.10, 0.02),
			"WAIST->CHEST" to listOf(0.0, 0.10, 0.02, 0.0, -0.16, -0.14),
			"HIP->L_TH" to listOf(-0.13, -0.02, 0.02, 0.0, 0.21, 0.04),
			"HIP->R_TH" to listOf(0.13, -0.02, 0.02, 0.0, 0.21, 0.04),
			"L_TH->L_SH" to listOf(0.0, -0.21, 0.04, 0.0, 0.25, -0.03),
			"R_TH->R_SH" to listOf(0.0, -0.21, 0.04, 0.0, 0.25, -0.03),
			"CH->L_UA" to listOf(-0.175, 0.08, -0.199, 0.0, 0.13, 0.02), // radial = 0.265 m, norm = 0.277 m
			"CH->R_UA" to listOf(0.175, 0.08, -0.199, 0.0, 0.13, 0.02), // radial = 0.265 m, norm = 0.277 m
		)
		assertTrue(
			IkHeadingConfigManager.isValidSavedStrapOffsets(nikkiStrap),
			"Valid front-chest CH->UA radial 0.265 m MUST pass MAX_SAVED_RADIAL_M=0.30 m!",
		)
		cfgMgr.save(IkHeadingConfig(savedStrapOffsets = nikkiStrap, savedStrapTimestampMs = 424242L))
		val reloaded = cfgMgr.load()
		assertEquals(8, reloaded.savedStrapOffsets.size)
		assertEquals(424242L, reloaded.savedStrapTimestampMs)

		// Out-of-bounds radial 0.35 m MUST still be rejected!
		val badRadial = LinkedHashMap(nikkiStrap)
		badRadial["CH->L_UA"] = listOf(-0.25, 0.08, -0.25, 0.0, 0.13, 0.02) // radial = 0.354 m > 0.30 m
		assertFalse(IkHeadingConfigManager.isValidSavedStrapOffsets(badRadial))
		cfgMgr.save(IkHeadingConfig(savedStrapOffsets = badRadial, savedStrapTimestampMs = 999L))
		val reloadedBad = cfgMgr.load()
		assertTrue(reloadedBad.savedStrapOffsets.isEmpty())
		assertEquals(0L, reloadedBad.savedStrapTimestampMs)
	}

	@Test
	fun testP0_4_PhysicsProportionsCalibratorBoutSegmentationOnReal230708WalkAndSquats() {
		assumeTrue(REAL_SLIMEBIN_230708.exists(), "Local recording not present: ${REAL_SLIMEBIN_230708.path}")
		// 595..740 s includes standing, 2 Ski squats, AND walking across the room!
		val sl = loadSlimebinSlice(REAL_SLIMEBIN_230708, 595.0, 740.0, stride = 6) // ~27 Hz
		val (hpm, _, _) = makeSkeleton(NIKKI_OFFSETS)
		val propCal = PhysicsProportionsCalibrator()
		propCal.startCapture()

		for (k in sl.t.indices) {
			propCal.addDirectSampleV2(
				tS = sl.t[k] - sl.t[0],
				connectedMask = 0x1FF,
				phX = sl.pHmd[k].x.toDouble(),
				phY = sl.pHmd[k].y.toDouble(),
				phZ = sl.pHmd[k].z.toDouble(),
				qH = sl.qHmd[k],
				qRaw9x4 = sl.qRawFlat[k],
				aRaw9x3 = sl.aRawFlat[k],
			)
		}

		val res = propCal.stopAndSolve(hpm, yFloorM = 0.5518)
		val uLegCm = (res.proposedMeters[SkeletonConfigOffsets.UPPER_LEG] ?: 0f) * 100.0
		val lLegCm = (res.proposedMeters[SkeletonConfigOffsets.LOWER_LEG] ?: 0f) * 100.0
		println(
			"[Session10 P0#4 Proportions] ok=${res.ok}, hmdH=${"%.2f".format(res.hmdHeightCm)} cm, " +
				"uLeg=${"%.2f".format(uLegCm)} cm, lLeg=${"%.2f".format(lLegCm)} cm, " +
				"slide=${"%.2f".format(res.footSlideOldCm)} -> ${"%.2f".format(res.footSlideNewCm)} cm",
		)

		assertTrue(res.ok, "Proportions solve failed: ${res.message}")
		assertTrue(res.hmdHeightCm in 161.0..167.0, "Expected hmdHeight ~164.7 cm, got ${res.hmdHeightCm} cm")
		// v2 drops v1's yFloorM pin and heavy 250.0 prior so floor errors never corrupt legs; on 230708 un-remounted imu_adj_rot this gives ~38.6 cm (vs ~39.7 cm with raw smart mounting)
		assertTrue(uLegCm in 38.0..45.0, "Expected upperLegLength ~38.5-42.5 cm (not railed!), got $uLegCm cm")
		assertTrue(res.footSlideOldCm < 4.0, "Per-bout footSlideOldCm should be < 4 cm (was 65 cm!), got ${res.footSlideOldCm} cm")
		assertTrue(res.footSlideNewCm < 3.0, "Per-bout footSlideNewCm should be < 3 cm (was 65 cm!), got ${res.footSlideNewCm} cm")
	}

	@Test
	fun testP1_6_ContinuousMountGentleWalkMermaidOnReal230708CleanAndBow25() {
		assumeTrue(REAL_SLIMEBIN_230708.exists(), "Local recording not present: ${REAL_SLIMEBIN_230708.path}")
		// 603..735 s: standing (603..630) + 2 Ski squats (633..655) + gentle walk with sideways looks (655..735)!
		val sl = loadSlimebinSlice(REAL_SLIMEBIN_230708, 603.0, 735.0, stride = 3)

		// Also train OnlineTrackerPositionEstimator on early walking (0..225 s) to get real learned uHat!
		val earlySl = loadSlimebinSlice(REAL_SLIMEBIN_230708, 0.0, 225.0, stride = 3)
		val (_, skel, _) = makeSkeleton(NIKKI_OFFSETS)
		val learnedStrap = OnlineTrackerPositionEstimator().apply { setNominalPriorsFromSkeleton(skel) }
		val busLearn = FrontEndSignalBus()
		val psLearn = PostureAndStandingState()
		val phD = DoubleArray(3)
		for (k in 1 until earlySl.t.size) {
			val dt = (earlySl.t[k] - earlySl.t[k - 1]).coerceIn(0.002, 0.10)
			phD[0] = earlySl.pHmd[k].x.toDouble()
			phD[1] = earlySl.pHmd[k].y.toDouble()
			phD[2] = earlySl.pHmd[k].z.toDouble()
			busLearn.stepDirect(dt, earlySl.aWorldAll[k], earlySl.rAdjAll[k], phD)
			learnedStrap.stepFromBus(busLearn, psLearn, dt, enforceLiveGuard = false)
		}
		learnedStrap.solveAndCheckGreen(earlySl.t.last() - earlySl.t.first())
		val uLearned = Array(OnlineTrackerPositionEstimator.NUM_EDGES) { e -> DoubleArray(6).also { learnedStrap.copyEdgeU(e, it) } }
		val uNom = Array(OnlineTrackerPositionEstimator.NUM_EDGES) { e -> DoubleArray(6).also { learnedStrap.copyEdgePrior(e, it) } }

		fun runTrial(injectBowDeg: Double, uPriors: Array<DoubleArray>, usingLearnedU: Boolean): ContinuousMountingCalibrator.SolveOutcome {
			val cal = ContinuousMountingCalibrator()
			cal.start(0L)
			val t0 = sl.t[0]
			for (i in sl.t.indices) {
				var qRawUse = sl.qRawFlat[i]
				// Inject synthetic +-bow-legged thigh/shin twist ONLY during squat (631..656 s), keeping walk clean!
				if (injectBowDeg != 0.0 && sl.t[i] in 631.0..656.0) {
					qRawUse = applyYawToFlatQuat(qRawUse, 3, +injectBowDeg)
					qRawUse = applyYawToFlatQuat(qRawUse, 5, +injectBowDeg)
					qRawUse = applyYawToFlatQuat(qRawUse, 4, -injectBowDeg)
					qRawUse = applyYawToFlatQuat(qRawUse, 6, -injectBowDeg)
				}
				cal.ingestDirectSample(
					tSec = sl.t[i] - t0,
					connectedMask = 511,
					qRaw9x4 = qRawUse,
					aRaw9x3 = sl.aRawFlat[i],
					hmdPos3 = floatArrayOf(sl.pHmd[i].x, sl.pHmd[i].y, sl.pHmd[i].z),
					hmdRot4 = floatArrayOf(sl.qHmd[i].x, sl.qHmd[i].y, sl.qHmd[i].z, sl.qHmd[i].w),
				)
			}
			return cal.stopAndSolve(uPriors, usingLearnedU = usingLearnedU)
		}

		// A. Unlearned uNom fallback (relaxed meanLegR >= 0.75 when wswValid corroborates)
		val cleanNom = runTrial(0.0, uNom, usingLearnedU = false)
		val bowNom = runTrial(25.0, uNom, usingLearnedU = false)

		// B. Learned uHat (strict meanLegR >= 0.85)
		val cleanLearn = runTrial(0.0, uLearned, usingLearnedU = true)
		val bowLearn = runTrial(25.0, uLearned, usingLearnedU = true)

		assertTrue(cleanNom.valid, "Clean gentle walk (uNom) must produce a valid solve")
		assertTrue(cleanLearn.valid, "Clean gentle walk (uLearned) must produce a valid solve")
		for (k in intArrayOf(3, 4, 5, 6)) {
			assertTrue(cleanNom.confident[k], "Clean gentle walk (uNom) leg slot $k must stay confident")
			assertTrue(cleanLearn.confident[k], "Clean gentle walk (uLearned) leg slot $k must stay confident")
		}
		assertTrue(bowNom.valid && bowLearn.valid, "Bow-25 gentle walk trials must still produce valid solves")
	}
}

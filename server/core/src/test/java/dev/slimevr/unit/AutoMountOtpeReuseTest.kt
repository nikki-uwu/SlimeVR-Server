package dev.slimevr.unit

import dev.slimevr.config.ArmsResetModes
import dev.slimevr.config.ResetsConfig
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.IkHeadingConfigManager
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.PhysicsProportionsCalibrator
import dev.slimevr.tracking.processor.ik.StrapFitCode
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver
import dev.slimevr.tracking.processor.ik.captured
import dev.slimevr.tracking.processor.ik.projectStrapEdgeWarmStart
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.io.File
import java.nio.file.Path
import java.util.Random
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Track A regression tests:
 *  - MAP uEdgePrior across all 9 OTPE edges and clean 3-step strap projection (no double shrinkage / no 48.5% valley).
 *  - Per-edge strapGamma < 0.65 OTPE reuse (zero collapse) + selective ik_heading_config.yml persistence.
 *  - Full right-side mounting frame R_right room-turn invariance (> 45 deg) and > 45 deg transport with zero wipe.
 *  - Per-edge visualizer trust indicator (isEdgeWarmTrusted vs global warmStarted).
 */
class AutoMountOtpeReuseTest {

	companion object {
		private const val DEG_TO_RAD = PI / 180.0

		private val REC_044516 = SlimebinTestCache.resolveHighrateFile("rec_2026-11-29_044516.slimebin")

		private val NIKKI_BONES_13 = doubleArrayOf(
			0.14266,
			0.07949,
			0.19991,
			0.19991,
			0.18464,
			0.041122817,
			0.41781,
			0.50828,
			0.26,
			0.35,
			0.08,
			0.31701,
			0.29422,
		)

		private val NIKKI_OFFSETS = mapOf(
			SkeletonConfigOffsets.HEAD to 0.14266f,
			SkeletonConfigOffsets.NECK to 0.07949f,
			SkeletonConfigOffsets.UPPER_CHEST to 0.19991f,
			SkeletonConfigOffsets.CHEST to 0.19991f,
			SkeletonConfigOffsets.WAIST to 0.18464f,
			SkeletonConfigOffsets.HIP to 0.041122817f,
			SkeletonConfigOffsets.UPPER_LEG to 0.41781f,
			SkeletonConfigOffsets.LOWER_LEG to 0.50828f,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.26f,
			SkeletonConfigOffsets.SHOULDERS_WIDTH to 0.35f,
			SkeletonConfigOffsets.SHOULDERS_DISTANCE to 0.08f,
			SkeletonConfigOffsets.UPPER_ARM to 0.31701f,
			SkeletonConfigOffsets.LOWER_ARM to 0.29422f,
		)

		private val IMU_POSITIONS_9 = arrayOf(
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

		private fun qRotY(rad: Double): Quaternion {
			val h = 0.5 * rad
			return Quaternion(cos(h).toFloat(), 0f, sin(h).toFloat(), 0f)
		}

		private fun setArmsMode(tr: Tracker, mode: ArmsResetModes) {
			val f = tr.resetsHandler.javaClass.getDeclaredField("armsResetMode")
			f.isAccessible = true
			f.set(tr.resetsHandler, mode)
		}

		private val lastDataTickNsField = Tracker::class.java.getDeclaredField("lastDataTickNs").apply {
			isAccessible = true
		}

		private fun setLastDataTickNs(tr: Tracker, tNs: Long) {
			lastDataTickNsField.setLong(tr, tNs)
		}

		private fun setMountRotFix(tr: Tracker, q: Quaternion) {
			tr.resetsHandler.readResetConfig(ResetsConfig().apply { saveMountingReset = true })
			tr.resetsHandler.trySetMountingReset(q)
		}

		private fun makeRig9T(armsMode: ArmsResetModes = ArmsResetModes.BACK): Pair<HumanSkeleton, List<Tracker>> {
			val head = Tracker(
				device = null,
				id = 0,
				name = "HMD",
				trackerPosition = TrackerPosition.HEAD,
				hasPosition = true,
				hasRotation = true,
				hasAcceleration = false,
				isHmd = true,
				allowReset = false,
				allowMounting = false,
			).apply {
				status = TrackerStatus.OK
				position = Vector3(0f, 1.65f, 0f)
				setRotation(Quaternion.IDENTITY)
			}
			val imus = ArrayList<Tracker>(9)
			for (i in 0 until 9) {
				val tr = Tracker(
					device = null,
					id = i + 1,
					name = "TRK_$i",
					trackerPosition = IMU_POSITIONS_9[i],
					hasPosition = false,
					hasRotation = true,
					hasAcceleration = true,
					isHmd = false,
					allowReset = true,
					allowMounting = true,
				).apply {
					status = TrackerStatus.OK
					setArmsMode(this, armsMode)
					setRotation(Quaternion.IDENTITY)
				}
				imus.add(tr)
			}
			val all = listOf(head) + imus
			val hpm = HumanPoseManager(all, NIKKI_OFFSETS)
			val skel = HumanSkeleton(hpm, all)
			return skel to imus
		}

		private fun buildLearnedStraps314357(): Array<DoubleArray> {
			val anat = OnlineTrackerPositionEstimator.buildAnatColdPriors(
				upperChestLen = NIKKI_BONES_13[2],
				chestLen = NIKKI_BONES_13[3],
				waistLen = NIKKI_BONES_13[4],
				hipLen = NIKKI_BONES_13[5],
				upperLegLen = NIKKI_BONES_13[6],
				lowerLegLen = NIKKI_BONES_13[7],
				upperArmLen = NIKKI_BONES_13[11],
				hipsWidth = NIKKI_BONES_13[8],
				shouldersWidth = NIKKI_BONES_13[9],
			)
			val learned = Array(IkDefaults.TOTAL_EDGE_SLOTS) { e -> anat[e].copyOf() }
			val lTh = NIKKI_BONES_13[UnifiedCalibrationSolver.BONE_UPPER_LEG]
			learned[2][4] = 0.314
			learned[3][4] = 0.314
			learned[4][1] = -(lTh - 0.314)
			learned[5][1] = -(lTh - 0.314)
			learned[4][4] = 0.357
			learned[5][4] = 0.357
			learned[2][3] = -0.025
			learned[2][5] = 0.045
			learned[3][3] = 0.025
			learned[3][5] = 0.045
			learned[4][3] = -0.015
			learned[4][5] = -0.042
			learned[5][3] = 0.015
			learned[5][5] = -0.042
			return learned
		}

		private fun seedOtpeGreen(
			skel: HumanSkeleton,
			u9x6: Array<DoubleArray>,
		): OnlineTrackerPositionEstimator {
			val otpe = OnlineTrackerPositionEstimator()
			otpe.enabled = true
			otpe.setActiveTopology(waist = true, leftArm = true, rightArm = true)
			otpe.setNominalPriorsFromSkeleton(skel, useAnatomicalColdPriors = true)
			val warm = LinkedHashMap<String, DoubleArray>(8)
			for (e in 0 until 8) {
				warm[OnlineTrackerPositionEstimator.ALL_EDGES[e].name] = u9x6[e].copyOf()
			}
			val loaded = otpe.mergeWarmStartPerEdgeGuarded(warm)
			assertEquals(8, loaded)
			val cls = otpe.javaClass
			cls.getDeclaredField("hasCleanReset").apply { isAccessible = true }.setBoolean(otpe, true)
			val greenArr = cls.getDeclaredField("edgeGreen").apply { isAccessible = true }.get(otpe) as BooleanArray
			val eigArr = cls.getDeclaredField("edgeOnlineMinEig").apply { isAccessible = true }.get(otpe) as DoubleArray
			for (e in 0 until 8) {
				greenArr[e] = true
				eigArr[e] = 60.0
			}
			otpe.captureCurrentMountRotFix(skel)
			return otpe
		}

		private fun loadRealCaptureInput(file: File, t0: Double, t1: Double): UnifiedCalibrationSolver.CaptureInput {
			val sl = SlimebinTestCache.loadSlice(file, tStartS = t0, tEndS = t1, stride = 1)
			val n = sl.t.size
			val kSlots = UnifiedCalibrationSolver.MAX_BODY_SLOTS
			val tSec = DoubleArray(n) { i -> sl.t[i] - sl.t[0] }
			val connMask = IntArray(n) { 0x1FF }
			val qRaw = FloatArray(n * kSlots * 4)
			val aRaw = FloatArray(n * kSlots * 3)
			val hmdPos = FloatArray(n * 3)
			val hmdRot = FloatArray(n * 4)
			val lHandPos = FloatArray(n * 3)
			val rHandPos = FloatArray(n * 3)
			val lHandRot = FloatArray(n * 4)
			val rHandRot = FloatArray(n * 4)
			val lHandOk = BooleanArray(n)
			val rHandOk = BooleanArray(n)
			val resetCounter = IntArray(n) { i -> sl.rc[i] }
			for (i in 0 until n) {
				val hp = sl.pHmd[i]
				val hr = sl.qHmd[i]
				hmdPos[i * 3 + 0] = hp.x
				hmdPos[i * 3 + 1] = hp.y
				hmdPos[i * 3 + 2] = hp.z
				hmdRot[i * 4 + 0] = hr.x
				hmdRot[i * 4 + 1] = hr.y
				hmdRot[i * 4 + 2] = hr.z
				hmdRot[i * 4 + 3] = hr.w
				val fl = sl.flags[i]
				val lOk = (fl and (1 shl 1)) != 0
				val rOk = (fl and (1 shl 2)) != 0
				lHandOk[i] = lOk
				rHandOk[i] = rOk
				val pl = sl.pLHand[i]
				val ql = sl.qLHand[i]
				lHandPos[i * 3 + 0] = pl.x
				lHandPos[i * 3 + 1] = pl.y
				lHandPos[i * 3 + 2] = pl.z
				lHandRot[i * 4 + 0] = ql.x
				lHandRot[i * 4 + 1] = ql.y
				lHandRot[i * 4 + 2] = ql.z
				lHandRot[i * 4 + 3] = ql.w
				val pr = sl.pRHand[i]
				val qr = sl.qRHand[i]
				rHandPos[i * 3 + 0] = pr.x
				rHandPos[i * 3 + 1] = pr.y
				rHandPos[i * 3 + 2] = pr.z
				rHandRot[i * 4 + 0] = qr.x
				rHandRot[i * 4 + 1] = qr.y
				rHandRot[i * 4 + 2] = qr.z
				rHandRot[i * 4 + 3] = qr.w
				val qrRow = sl.qRawFlat[i]
				val arRow = sl.aRawFlat[i]
				for (k in 0 until 9) {
					val qDst = (i * kSlots + k) * 4
					qRaw[qDst + 0] = qrRow[k * 4 + 0]
					qRaw[qDst + 1] = qrRow[k * 4 + 1]
					qRaw[qDst + 2] = qrRow[k * 4 + 2]
					qRaw[qDst + 3] = qrRow[k * 4 + 3]
					val aDst = (i * kSlots + k) * 3
					aRaw[aDst + 0] = arRow[k * 3 + 0]
					aRaw[aDst + 1] = arRow[k * 3 + 1]
					aRaw[aDst + 2] = arRow[k * 3 + 2]
				}
				for (k in 9 until kSlots) {
					val qDst = (i * kSlots + k) * 4
					qRaw[qDst + 3] = 1f
				}
			}
			val isImu = BooleanArray(kSlots) { it < 9 }
			val hasAcc = BooleanArray(kSlots) { it < 9 }
			return UnifiedCalibrationSolver.CaptureInput(
				nFrames = n,
				kSlots = kSlots,
				tSec = tSec,
				hmdPos = hmdPos,
				hmdRot = hmdRot,
				connMask = connMask,
				freshMask = connMask,
				qRaw = qRaw.captured(),
				aRaw = aRaw.captured(),
				hasHandL = lHandOk,
				handPosL = lHandPos,
				hasHandRotL = lHandOk,
				handRotL = lHandRot,
				hasHandR = rHandOk,
				handPosR = rHandPos,
				hasHandRotR = rHandOk,
				handRotR = rHandRot,
				isImu = isImu,
				hasAcceleration = hasAcc,
			)
		}
	}

	@Test
	fun testProjectionBoundsNoDoubleShrinkageAndNo15cmMidpointClamp() {
		val lTh = NIKKI_BONES_13[UnifiedCalibrationSolver.BONE_UPPER_LEG]
		val lSh = NIKKI_BONES_13[UnifiedCalibrationSolver.BONE_LOWER_LEG]

		// Shin strap worn low near ankle (0.86 * L_sh = 43.7 cm -> > 15 cm away from 50% midpoint)
		val rawSh = doubleArrayOf(0.0, -0.25 * lTh, 0.04, 0.0, 0.86 * lSh, -0.04)
		val projSh = UnifiedCalibrationSolver.projectStrapEdgeWarmStart(4, rawSh, NIKKI_BONES_13)
		assertEquals(0.86 * lSh, projSh[4], 1e-12)
		assertEquals(-0.25 * lTh, projSh[1], 1e-12)

		// Out-of-bounds axial & radial values clamp cleanly into [0.10*L, 0.95*L], radial cap, and 0.44 m norm cap
		val rawOob = doubleArrayOf(0.0, -1.20 * lTh, 0.25, 0.0, 1.15 * lSh, -0.25)
		val projOob = UnifiedCalibrationSolver.projectStrapEdgeWarmStart(4, rawOob, NIKKI_BONES_13)
		assertTrue(hypot(projOob[0], projOob[2]) <= 0.13 + 1e-12)
		assertTrue(hypot(projOob[3], projOob[5]) <= 0.11 + 1e-12)
		assertTrue(projOob[1] in (-0.95 * lTh - 1e-12)..(-0.10 * lTh + 1e-12))
		assertTrue(projOob[4] in (0.10 * lSh - 1e-12)..(0.95 * lSh + 1e-12))
		val normP = sqrt(projOob[0] * projOob[0] + projOob[1] * projOob[1] + projOob[2] * projOob[2])
		val normC = sqrt(projOob[3] * projOob[3] + projOob[4] * projOob[4] + projOob[5] * projOob[5])
		assertTrue(normP <= 0.44 + 1e-12)
		assertTrue(normC <= 0.44 + 1e-12)

		// Direct hip->chest edge (8) preserves valid offset and sign
		val rawE8 = doubleArrayOf(0.0, 0.12, -0.08, 0.0, -0.22, 0.09)
		val projE8 = UnifiedCalibrationSolver.projectStrapEdgeWarmStart(
			IkDefaults.EDGE_HIP_CHEST_DIRECT,
			rawE8,
			NIKKI_BONES_13,
		)
		assertEquals(-0.22, projE8[4], 1e-12)
		assertTrue(projE8[4] < 0.0)
	}

	@Test
	fun testColdStartSkiPoseStaysNearAnatColdNoMidpointValley() {
		assumeTrue(REC_044516.isFile, "Recording not available: ${REC_044516.path}")
		val cap = loadRealCaptureInput(REC_044516, 10.9, 52.0)
		val cfg = UnifiedCalibrationSolver.SolveConfig(
			fixedBoneLengths = true,
			initialBoneLengthsM = NIKKI_BONES_13.copyOf(),
			priorStatus = PhysicsProportionsCalibrator.ProportionsStatus.CALIBRATED,
			uNomPriors = null,
			usingLearnedU = false,
		)
		val res = UnifiedCalibrationSolver.solve(cap, cfg)
		assertTrue(res.solved, "044516 ski failed to solve: ${res.message}")
		val ws = res.strapWarmStart
		assertNotNull(ws)
		val lTh = NIKKI_BONES_13[UnifiedCalibrationSolver.BONE_UPPER_LEG]
		val lSh = NIKKI_BONES_13[UnifiedCalibrationSolver.BONE_LOWER_LEG]

		for (e in intArrayOf(2, 3)) {
			val name = OnlineTrackerPositionEstimator.ALL_EDGES[e].name
			val uy = ws!![name]!![4]
			// v4.1 oracle: 044516 [10.9..52.0] has lb_mount_locked=false (Py v4.1 strapGamma 0.60..0.72; Kt edges 2,3 stay ~0.628..0.632 < 0.65).
			assertTrue(uy / lTh >= 0.50, "$name dropped toward 48.5% valley: ${uy * 100.0} cm")
			assertTrue(res.strapGamma[e] in 0.50..0.75, "$name unlocked strapGamma out of range: ${res.strapGamma[e]}")
			assertTrue(
				res.strapGamma[e] < OnlineTrackerPositionEstimator.STRAP_GAMMA_OVERWRITE_THRESH,
				"$name unlocked thigh strapGamma must stay below overwrite threshold: ${res.strapGamma[e]}",
			)
		}
		for (e in intArrayOf(4, 5)) {
			val name = OnlineTrackerPositionEstimator.ALL_EDGES[e].name
			val uy = ws!![name]!![4]
			// v4.1 oracle: 044516 [10.9..52.0] has lb_mount_locked=false (Py v4.1 strapGamma 0.60..0.72; Kt edge 4 can reach >= 0.65 overwrite thresh while edge 5 stays < 0.65).
			assertTrue(uy / lSh >= 0.60, "$name dropped toward 48.5% valley: ${uy * 100.0} cm")
			assertTrue(res.strapGamma[e] in 0.50..0.75, "$name unlocked strapGamma out of range: ${res.strapGamma[e]}")
			if (e != 4) {
				assertTrue(
					res.strapGamma[e] < OnlineTrackerPositionEstimator.STRAP_GAMMA_OVERWRITE_THRESH,
					"$name unlocked ankle strapGamma must stay below overwrite threshold: ${res.strapGamma[e]}",
				)
			}
		}
	}

	@Test
	fun testSkiPosePreSeededOtpeZeroCollapseAndSelectiveDiskPersistence(@TempDir tmpDir: Path) {
		assumeTrue(REC_044516.isFile, "Recording not available: ${REC_044516.path}")
		val (skel, _) = makeRig9T()
		val learned = buildLearnedStraps314357()
		val otpe = seedOtpeGreen(skel, learned)

		val uNom = Array(IkDefaults.TOTAL_EDGE_SLOTS) { e ->
			DoubleArray(6).also { dst ->
				if (otpe.isEdgeGreen(e) || otpe.isEdgeWarmTrusted(e)) {
					otpe.copyEdgeU(e, dst)
				} else {
					otpe.copyEdgePrior(e, dst)
				}
			}
		}
		val cap = loadRealCaptureInput(REC_044516, 10.9, 52.0)
		val cfg = UnifiedCalibrationSolver.SolveConfig(
			fixedBoneLengths = true,
			initialBoneLengthsM = NIKKI_BONES_13.copyOf(),
			priorStatus = PhysicsProportionsCalibrator.ProportionsStatus.CALIBRATED,
			uNomPriors = uNom,
			usingLearnedU = true,
		)
		val res = UnifiedCalibrationSolver.solve(cap, cfg)
		assertTrue(res.solved, "044516 ski failed: ${res.message}")
		assertNotNull(res.strapWarmStart)
		// v4.1 oracle: 044516 [10.9..52.0] has lb_mount_locked=false (Py v4.1 strapGamma 0.60..0.72; Kt edges 2,3,5 stay < 0.65 while edge 4 can reach >= 0.65).
		for (e in 2..5) {
			val g = res.strapGamma[e]
			assertTrue(g in 0.50..0.75, "Edge $e unlocked strapGamma out of range: $g")
			if (e != 4) {
				assertTrue(
					g < OnlineTrackerPositionEstimator.STRAP_GAMMA_OVERWRITE_THRESH,
					"Edge $e unlocked strapGamma must stay below overwrite threshold: $g",
				)
			}
		}

		otpe.mergeWarmStartPerEdgeGuarded(res.strapWarmStart, res.strapGamma, skel)
		otpe.onMountingOrFullReset(skel)

		val dst = DoubleArray(6)
		for (e in intArrayOf(2, 3)) {
			otpe.copyEdgeU(e, dst)
			assertTrue(otpe.isEdgeKeptInLastMerge(e), "Unlocked thigh edge $e must keep prior strap")
			assertEquals(0.314, dst[4], 1e-12, "Thigh edge $e collapsed")
			assertTrue(otpe.isEdgeGreen(e))
			assertTrue(otpe.isEdgeVerifying(e))
		}
		for (e in intArrayOf(4, 5)) {
			val name = OnlineTrackerPositionEstimator.ALL_EDGES[e].name
			otpe.copyEdgeU(e, dst)
			if (res.strapGamma[e] < OnlineTrackerPositionEstimator.STRAP_GAMMA_OVERWRITE_THRESH) {
				assertTrue(otpe.isEdgeKeptInLastMerge(e), "Unlocked ankle edge $e must keep prior strap")
				assertEquals(0.357, dst[4], 1e-12, "Ankle edge $e collapsed")
			} else {
				val expectedUy = res.strapWarmStart!![name]!![4]
				assertFalse(otpe.isEdgeKeptInLastMerge(e), "Ankle edge $e above overwrite threshold must adopt warm start")
				assertEquals(expectedUy, dst[4], 1e-12, "Ankle edge $e did not adopt warm-start strap")
				val lSh = NIKKI_BONES_13[UnifiedCalibrationSolver.BONE_LOWER_LEG]
				assertTrue(
					dst[4] / lSh >= 0.60,
					"Ankle edge $e warm-start strap collapsed toward 48.5% valley: ${dst[4] * 100.0} cm",
				)
			}
			assertTrue(otpe.isEdgeGreen(e))
			assertTrue(otpe.isEdgeVerifying(e))
		}

		// Verify selective ik_heading_config.yml persistence: weak Auto-Mount (< 0.65) on cold edge NEVER overwrites disk
		val cfgPath = tmpDir.resolve("ik_heading_config.yml")
		val preMgr = IkHeadingConfigManager(cfgPath)
		val diskStraps = LinkedHashMap<String, List<Double>>(8)
		for (e in 0 until 8) {
			diskStraps[OnlineTrackerPositionEstimator.ALL_EDGES[e].name] = learned[e].toList()
		}
		preMgr.update { c ->
			c.warmStartStraps = true
			c.savedStrapOffsets = diskStraps
			c.savedStrapTimestampMs = 12345L
		}

		val mgr = IkHeadingManager(skel, configPath = cfgPath, startBackgroundWorker = false)
		try {
			mgr.trackerPositionEstimator.setActiveTopology(waist = true, leftArm = true, rightArm = true)
			// Simulate cold OTPE overwritten locally with weak values (e.g. after resetCold) and weak strapGamma = 0.25
			mgr.trackerPositionEstimator.resetCold(skel)
			val weakMap = LinkedHashMap<String, DoubleArray>(8)
			for (e in 0 until 8) {
				val v = learned[e].copyOf()
				if (e == 2 || e == 3) v[4] = 0.21
				if (e == 4 || e == 5) v[4] = 0.22
				weakMap[OnlineTrackerPositionEstimator.ALL_EDGES[e].name] = v
			}
			val weakGamma = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS) { 0.25 }
			mgr.trackerPositionEstimator.mergeWarmStartPerEdgeGuarded(weakMap, weakGamma, skel)
			// Exact live call order: onMountingReset runs BEFORE persistWarmStartOffsetsAsync,
			// promoting edgeWarmTrusted -> edgeGreen in memory while leaving edgeKeptInLastMerge false.
			mgr.onMountingReset()
			assertTrue(mgr.trackerPositionEstimator.isEdgeGreen(2) && mgr.trackerPositionEstimator.isEdgeWarmTrusted(2))
			assertFalse(mgr.trackerPositionEstimator.isEdgeKeptInLastMerge(2))
			mgr.persistWarmStartOffsetsAsync(weakGamma)
			mgr.shutdown()

			val reloaded = IkHeadingConfigManager(cfgPath).load()
			assertEquals(0.314, reloaded.savedStrapOffsets["HIP->L_TH"]!![4], 1e-9, "Weak Auto-Mount overwrote disk L_TH!")
			assertEquals(0.357, reloaded.savedStrapOffsets["L_TH->L_SH"]!![4], 1e-9, "Weak Auto-Mount overwrote disk L_SH!")
		} finally {
			mgr.shutdown()
		}

		// Verify previously trusted but non-kept edge (allowKeepMask[4] = false) with weak strapGamma < 0.65
		// does NOT overwrite existing saved disk strap after onMountingReset, while kept edge 2 persists cleanly.
		val mgrNonKept = IkHeadingManager(skel, configPath = cfgPath, startBackgroundWorker = false)
		try {
			val otpeNk = mgrNonKept.trackerPositionEstimator
			otpeNk.setActiveTopology(waist = true, leftArm = true, rightArm = true)
			val warmFull = LinkedHashMap<String, DoubleArray>(8)
			for (e in 0 until 8) warmFull[OnlineTrackerPositionEstimator.ALL_EDGES[e].name] = learned[e].copyOf()
			otpeNk.mergeWarmStartPerEdgeGuarded(warmFull)
			otpeNk.captureCurrentMountRotFix(skel)
			val weakOverwrite = LinkedHashMap<String, DoubleArray>(8)
			for (e in 0 until 8) {
				val v = learned[e].copyOf()
				if (e == 2) v[4] = 0.211
				if (e == 4) v[4] = 0.222
				weakOverwrite[OnlineTrackerPositionEstimator.ALL_EDGES[e].name] = v
			}
			val weakGam = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS) { 0.20 }
			val keepMask = BooleanArray(OnlineTrackerPositionEstimator.ALL_EDGES.size) { e -> e != 4 }
			otpeNk.mergeWarmStartPerEdgeGuarded(weakOverwrite, weakGam, skel, allowKeepMask = keepMask)
			mgrNonKept.onMountingReset()
			assertTrue(otpeNk.isEdgeKeptInLastMerge(2), "Allowed trusted edge 2 must stay kept")
			assertFalse(otpeNk.isEdgeKeptInLastMerge(4), "Disallowed edge 4 must NOT be marked kept")
			assertTrue(otpeNk.isEdgeGreen(4) && otpeNk.isEdgeWarmTrusted(4))
			mgrNonKept.persistWarmStartOffsetsAsync(weakGam)
			mgrNonKept.shutdown()

			val reloadedNk = IkHeadingConfigManager(cfgPath).load()
			assertEquals(0.314, reloadedNk.savedStrapOffsets["HIP->L_TH"]!![4], 1e-9, "Kept edge 2 must stay 0.314")
			assertEquals(0.357, reloadedNk.savedStrapOffsets["L_TH->L_SH"]!![4], 1e-9, "Non-kept weak edge 4 overwrote disk L_SH!")
		} finally {
			mgrNonKept.shutdown()
		}

		// Verify strong strapGamma >= 0.65 DOES selectively update disk for strong edges while preserving weak disk edges
		val mgr2 = IkHeadingManager(skel, configPath = cfgPath, startBackgroundWorker = false)
		try {
			mgr2.trackerPositionEstimator.setActiveTopology(waist = true, leftArm = true, rightArm = true)
			mgr2.trackerPositionEstimator.resetCold(skel)
			val mixedMap = LinkedHashMap<String, DoubleArray>(8)
			for (e in 0 until 8) {
				val v = learned[e].copyOf()
				if (e == 2) v[4] = 0.333 // strong update
				if (e == 4) v[4] = 0.222 // weak update (must NOT overwrite disk 0.357)
				mixedMap[OnlineTrackerPositionEstimator.ALL_EDGES[e].name] = v
			}
			val mixedGamma = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS) { e -> if (e == 2) 0.85 else 0.20 }
			mgr2.trackerPositionEstimator.mergeWarmStartPerEdgeGuarded(mixedMap, mixedGamma, skel)
			mgr2.onMountingReset()
			mgr2.persistWarmStartOffsetsAsync(mixedGamma)
			mgr2.shutdown()

			val reloaded2 = IkHeadingConfigManager(cfgPath).load()
			assertEquals(0.333, reloaded2.savedStrapOffsets["HIP->L_TH"]!![4], 1e-9, "Strong edge should update disk!")
			assertEquals(0.357, reloaded2.savedStrapOffsets["L_TH->L_SH"]!![4], 1e-9, "Weak edge must keep disk strap intact!")
		} finally {
			mgr2.shutdown()
		}
	}

	@Test
	fun testTrackerRightMountRotAndRoomTurnGt45DegTransportZeroWipe() {
		val (skel, imus) = makeRig9T(armsMode = ArmsResetModes.TPOSE_DOWN)
		val rng = Random(20261208L)
		val qSensorOnBone = Array(9) { Quaternion.IDENTITY }

		for (k in 0 until 9) {
			val tr = imus[k]
			tr.resetsHandler.mountingOrientation = qRotY((30.0 * k - 90.0) * DEG_TO_RAD)
			var ax = rng.nextGaussian()
			var ay = rng.nextGaussian()
			var az = rng.nextGaussian()
			val an = max(1e-9, sqrt(ax * ax + ay * ay + az * az))
			ax /= an
			ay /= an
			az /= an
			val ang = 0.25 + rng.nextDouble() * 0.85
			val s = sin(0.5 * ang)
			val qPhysMount = Quaternion(cos(0.5 * ang).toFloat(), (ax * s).toFloat(), (ay * s).toFloat(), (az * s).toFloat()).unit()
			qSensorOnBone[k] = qPhysMount
			tr.setRotation(qPhysMount)
			tr.resetsHandler.resetFull(Quaternion.IDENTITY)
		}

		// 1. Verify exact algebraic identity: q_phys == left * q_raw * R_right
		for (k in 0 until 9) {
			val tr = imus[k]
			val qPhys = tr.getPhysicsRotation().unit()
			val qRight = tr.resetsHandler.getRightMountRot().unit()
			val qRaw = tr.getRawRotation().unit()
			// Since q_phys = L * q_raw * R_right, L = q_phys * (q_raw * R_right).inv() is invariant to q_raw changes!
			val qRightPart = (qRaw * qRight).unit()
			val qLeft = (qPhys * qRightPart.inv()).unit()
			val qDelta = qRotY(0.73)
			tr.setRotation((qDelta * qRaw).unit())
			val qPhys2 = tr.getPhysicsRotation().unit()
			val qExpected2 = (qLeft * qDelta * qRaw * qRight).unit()
			val dot = abs(qPhys2.w * qExpected2.w + qPhys2.x * qExpected2.x + qPhys2.y * qExpected2.y + qPhys2.z * qExpected2.z)
			assertTrue(dot > 1f - 1e-5f, "Slot $k R_right algebraic identity failed: |dot|=$dot")
			tr.setRotation(qRaw)
		}

		val learned = buildLearnedStraps314357()
		val otpe = seedOtpeGreen(skel, learned)
		val uBefore = Array(8) { e -> DoubleArray(6).also { otpe.copyEdgeU(e, it) } }

		// 2. +65 deg and +125 deg room turns with full reset -> ZERO wipe and < 1e-6 m perturbation!
		for (roomTurnDeg in doubleArrayOf(65.0, 125.0)) {
			val qTurn = qRotY(roomTurnDeg * DEG_TO_RAD)
			for (k in 0 until 9) {
				val qRawTurned = (qTurn * qSensorOnBone[k]).unit()
				imus[k].setRotation(qRawTurned)
				imus[k].resetsHandler.resetFull(qTurn)
			}
			otpe.onMountingOrFullReset(skel)
			assertEquals(8, (0 until 8).count { otpe.isEdgeGreen(it) }, "Room turn $roomTurnDeg deg wiped GREEN edges")
			val cur = DoubleArray(6)
			for (e in 0 until 8) {
				otpe.copyEdgeU(e, cur)
				for (c in 0 until 6) {
					assertTrue(abs(cur[c] - uBefore[e][c]) < 1e-5, "Room turn $roomTurnDeg perturbed edge $e[$c]")
				}
			}
		}

		// 3. Continuous mounting apply after +80 deg room turn -> R_right cancels gyroFix -> ZERO wipe!
		for (k in 0 until 9) {
			setArmsMode(imus[k], ArmsResetModes.BACK)
			imus[k].setRotation(qSensorOnBone[k])
			imus[k].resetsHandler.applyContinuousMountingFromStand(qSensorOnBone[k], 0f, 0.25f)
		}
		otpe.captureCurrentMountRotFix(skel)
		val uCmBefore = Array(8) { e -> DoubleArray(6).also { otpe.copyEdgeU(e, it) } }

		val qTurn80 = qRotY(80.0 * DEG_TO_RAD)
		for (k in 0 until 9) {
			val qRawTurned = (qTurn80 * qSensorOnBone[k]).unit()
			imus[k].setRotation(qRawTurned)
			imus[k].resetsHandler.applyContinuousMountingFromStand(
				qRawTurned,
				(80.0 * DEG_TO_RAD).toFloat(),
				(0.25 - 80.0 * DEG_TO_RAD).toFloat(),
			)
		}
		otpe.onMountingOrFullReset(skel)
		assertEquals(8, (0 until 8).count { otpe.isEdgeGreen(it) })
		val curCm = DoubleArray(6)
		for (e in 0 until 8) {
			otpe.copyEdgeU(e, curCm)
			for (c in 0 until 6) {
				assertTrue(abs(curCm[c] - uCmBefore[e][c]) < 1e-5)
			}
		}

		// 4. Direct +55 deg (> 45 deg, <= MOUNT_ROT_INVALIDATE_DEG=75 deg) mounting yaw correction transports uHat cleanly!
		assertTrue(OnlineTrackerPositionEstimator.MOUNT_ROT_INVALIDATE_DEG >= 75.0)
		val rth = imus[4]
		val lsh = imus[5]
		val rOldRth = DoubleArray(9).also { IkMath.quatToMat3(rth.resetsHandler.getRightMountRot(), it, 0) }
		val rOldLsh = DoubleArray(9).also { IkMath.quatToMat3(lsh.resetsHandler.getRightMountRot(), it, 0) }
		val uE3Old = DoubleArray(6).also { otpe.copyEdgeU(3, it) }
		val uE4Old = DoubleArray(6).also { otpe.copyEdgeU(4, it) }

		val qDy55 = qRotY(55.0 * DEG_TO_RAD)
		setMountRotFix(rth, (rth.resetsHandler.mountRotFix * qDy55).unit())
		setMountRotFix(lsh, (lsh.resetsHandler.mountRotFix * qDy55).unit())
		val rNewRth = DoubleArray(9).also { IkMath.quatToMat3(rth.resetsHandler.getRightMountRot(), it, 0) }
		val rNewLsh = DoubleArray(9).also { IkMath.quatToMat3(lsh.resetsHandler.getRightMountRot(), it, 0) }

		otpe.onMountingOrFullReset(skel)
		assertTrue(otpe.isEdgeGreen(3) && otpe.isEdgeVerifying(3))
		assertTrue(otpe.isEdgeGreen(4) && otpe.isEdgeVerifying(4))

		val uE3New = DoubleArray(6).also { otpe.copyEdgeU(3, it) }
		val uE4New = DoubleArray(6).also { otpe.copyEdgeU(4, it) }
		for (row in 0..2) {
			val oldR = rOldRth[row * 3] * uE3Old[3] + rOldRth[row * 3 + 1] * uE3Old[4] + rOldRth[row * 3 + 2] * uE3Old[5]
			val newR = rNewRth[row * 3] * uE3New[3] + rNewRth[row * 3 + 1] * uE3New[4] + rNewRth[row * 3 + 2] * uE3New[5]
			assertEquals(oldR, newR, 1e-5, "R_TH 55 deg transport mismatch row $row")
			val oldL = rOldLsh[row * 3] * uE4Old[3] + rOldLsh[row * 3 + 1] * uE4Old[4] + rOldLsh[row * 3 + 2] * uE4Old[5]
			val newL = rNewLsh[row * 3] * uE4New[3] + rNewLsh[row * 3 + 1] * uE4New[4] + rNewLsh[row * 3 + 2] * uE4New[5]
			assertEquals(oldL, newL, 1e-5, "L_SH 55 deg transport mismatch row $row")
		}
		assertEquals(0.314, uE3New[4], 1e-5)
		assertEquals(0.357, uE4New[4], 1e-5)
	}

	@Test
	fun testPerEdgeVisualizerTrustIndicatorUsesIsEdgeWarmTrusted(@TempDir tmpDir: Path) {
		val (skel, _) = makeRig9T()
		val mgr = IkHeadingManager(skel, configPath = tmpDir.resolve("ik_heading_config.yml"), startBackgroundWorker = false)
		try {
			val learned = buildLearnedStraps314357()
			// Warm-load ONLY edges 2 & 3 (thighs), leaving edges 0, 1, 4, 5, 6, 7 cold
			val partialWarm = mapOf(
				OnlineTrackerPositionEstimator.ALL_EDGES[2].name to learned[2],
				OnlineTrackerPositionEstimator.ALL_EDGES[3].name to learned[3],
			)
			val loaded = mgr.trackerPositionEstimator.mergeWarmStartPerEdgeGuarded(partialWarm)
			assertEquals(2, loaded)
			assertTrue(mgr.trackerPositionEstimator.warmStarted)
			assertTrue(mgr.trackerPositionEstimator.isEdgeWarmTrusted(2))
			assertFalse(mgr.trackerPositionEstimator.isEdgeWarmTrusted(4))

			val snap = mgr.forceRefreshSnapshot()
			val byPart = snap.trackerVisuals.associateBy { it.bodyPart }
			assertTrue(byPart["HIP"]!!.learned, "HIP should be learned from warm edges 2/3")
			assertTrue(byPart["LEFT_UPPER_LEG"]!!.learned, "L_TH should be learned from warm edge 2")
			assertTrue(byPart["RIGHT_UPPER_LEG"]!!.learned, "R_TH should be learned from warm edge 3")
			assertFalse(byPart["WAIST"]!!.learned, "WAIST must NOT appear learned when edge 1 is cold")
			assertFalse(byPart["CHEST"]!!.learned, "CHEST must NOT appear learned when edge 1 is cold")
			assertFalse(byPart["LEFT_LOWER_LEG"]!!.learned, "L_SH must NOT appear learned when edge 4 is cold")
			assertFalse(byPart["RIGHT_LOWER_LEG"]!!.learned, "R_SH must NOT appear learned when edge 5 is cold")
			assertFalse(byPart["LEFT_UPPER_ARM"]!!.learned, "L_UA must NOT appear learned when edge 6 is cold")
			assertFalse(byPart["RIGHT_UPPER_ARM"]!!.learned, "R_UA must NOT appear learned when edge 7 is cold")
		} finally {
			mgr.shutdown()
		}
	}

	@Test
	fun testEndToEndContinuousAutoMountStopAndApplyPreservesOtpeStraps() {
		assumeTrue(REC_044516.isFile, "Recording not available: ${REC_044516.path}")
		val (skel, imus) = makeRig9T()
		val sl = SlimebinTestCache.loadSlice(REC_044516, tStartS = 10.9, tEndS = 52.0, stride = 1)
		val cap = loadRealCaptureInput(REC_044516, 10.9, 52.0)

		// Prior session had valid mounting (solved on 044516), then user turned +60 deg in the room
		// and OTPE converged GREEN to 31.4 cm thigh / 35.7 cm shin straps.
		val priorRes = UnifiedCalibrationSolver.solve(
			cap,
			UnifiedCalibrationSolver.SolveConfig(
				fixedBoneLengths = true,
				initialBoneLengthsM = NIKKI_BONES_13.copyOf(),
				priorStatus = PhysicsProportionsCalibrator.ProportionsStatus.CALIBRATED,
			),
		)
		assertTrue(priorRes.solved, "Prior 044516 solve failed: ${priorRes.message}")
		val qTurn60 = qRotY(60.0 * DEG_TO_RAD)
		for (k in 0 until 9) {
			val qStandTurned = (qTurn60 * priorRes.qRawStandEff[k]).unit()
			imus[k].setRotation(qStandTurned)
			imus[k].resetsHandler.applyContinuousMountingFromStand(
				qStandTurned,
				(priorRes.worldYawStandRad + 60.0 * DEG_TO_RAD).toFloat(),
				(-priorRes.alphaRad[k] - 60.0 * DEG_TO_RAD).toFloat(),
			)
		}
		val learned = buildLearnedStraps314357()
		val otpe = seedOtpeGreen(skel, learned)

		val cal = ContinuousMountingCalibrator()
		val baseNs = 1_000_000_000L
		cal.start(nowNs = baseNs)
		val head = skel.headTracker!!
		val n = sl.t.size
		val t0 = sl.t[0]
		for (i in 0 until n step 2) {
			val tNs = ((sl.t[i] - t0) * 1e9).toLong() + baseNs
			head.position = sl.pHmd[i]
			head.setRotation(sl.qHmd[i])
			setLastDataTickNs(head, tNs)
			val qrRow = sl.qRawFlat[i]
			val arRow = sl.aRawFlat[i]
			for (k in 0 until 9) {
				imus[k].status = TrackerStatus.OK
				val qRawK = Quaternion(
					qrRow[k * 4 + 3],
					qrRow[k * 4 + 0],
					qrRow[k * 4 + 1],
					qrRow[k * 4 + 2],
				).unit()
				imus[k].setRotation(qRawK)
				imus[k].setAcceleration(
					qRawK.inv().sandwich(
						Vector3(
							arRow[k * 3 + 0],
							arRow[k * 3 + 1],
							arRow[k * 3 + 2],
						),
					),
				)
				setLastDataTickNs(imus[k], tNs)
			}
			cal.tickFromSkeleton(skel, nowNs = tNs)
		}

		val out = cal.stopAndApply(skel, otpe)
		assertTrue(out.valid, "Auto-Mount stopAndApply failed: ${out.result.summary}")
		val gam = out.solvedStrapGamma
		assertNotNull(gam)
		// v4.1 oracle: 044516 [10.9..52.0] has lb_mount_locked=false (Py v4.1 strapGamma 0.60..0.72; Kt edges 2,3,5 stay < 0.65 while edge 4 can reach >= 0.65).
		for (e in 2..5) {
			val g = gam!![e]
			assertTrue(g in 0.50..0.75, "Edge $e unlocked strapGamma out of range: $g")
			if (e != 4) {
				assertTrue(
					g < OnlineTrackerPositionEstimator.STRAP_GAMMA_OVERWRITE_THRESH,
					"Edge $e unlocked strapGamma must stay below overwrite threshold: $g",
				)
			}
		}

		// Live IkHeadingManager calls onMountingReset immediately after stopAndApply
		otpe.onMountingOrFullReset(skel)

		val dst = DoubleArray(6)
		val wsOut = out.solvedStrapWarmStart
		assertNotNull(wsOut)
		val statusArr = out.strapFitReport?.statusCode
		for (e in intArrayOf(2, 3)) {
			assertTrue(otpe.isEdgeGreen(e) && otpe.isEdgeVerifying(e))
			assertTrue(otpe.isEdgeKeptInLastMerge(e))
			otpe.copyEdgeU(e, dst)
			assertTrue(
				abs(dst[4] - 0.314) < 0.015,
				"End-to-end edge $e thigh drifted to ${dst[4] * 100.0} cm",
			)
		}
		for (e in intArrayOf(4, 5)) {
			val name = OnlineTrackerPositionEstimator.ALL_EDGES[e].name
			assertTrue(otpe.isEdgeGreen(e))
			assertTrue(otpe.isEdgeKeptInLastMerge(e))
			otpe.copyEdgeU(e, dst)
			if (gam!![e] >= OnlineTrackerPositionEstimator.STRAP_GAMMA_OVERWRITE_THRESH &&
				statusArr != null &&
				statusArr[e] == StrapFitCode.CONVERGED_SOLVE.code
			) {
				assertFalse(otpe.isEdgeVerifying(e), "Verified unlocked ankle edge $e must exit verifying")
				assertEquals(wsOut!![name]!![4], dst[4], 1e-5, "End-to-end edge $e ankle did not adopt converged strap")
				val lSh = NIKKI_BONES_13[UnifiedCalibrationSolver.BONE_LOWER_LEG]
				assertTrue(
					dst[4] / lSh >= 0.60,
					"End-to-end ankle edge $e converged strap collapsed toward 48.5% valley: ${dst[4] * 100.0} cm",
				)
			} else {
				assertTrue(otpe.isEdgeVerifying(e))
				assertTrue(
					abs(dst[4] - 0.357) < 0.015,
					"End-to-end edge $e ankle drifted to ${dst[4] * 100.0} cm",
				)
			}
		}
	}
}

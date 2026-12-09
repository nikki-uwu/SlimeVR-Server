package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.AutoHeadingRecovery
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Device
import dev.slimevr.tracking.trackers.DeviceOrigin
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Path
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin

class AlphaFinalPolishTest {

	companion object {
		private val REC_031027 = File(
			"E:/Development/SlimeVR/Inverse Kinematic Heading Recovery/sessions_highrate/rec_2026-11-25_031027.slimebin",
		)
		private val REC_025130 = File(
			"E:/Development/SlimeVR/Inverse Kinematic Heading Recovery/sessions_highrate/rec_2026-11-25_025130.slimebin",
		)
		private val REC_072652 = File(
			"E:/Development/SlimeVR/Inverse Kinematic Heading Recovery/sessions_highrate/rec_2026-11-25_072652.slimebin",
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
			SkeletonConfigOffsets.UPPER_ARM to 0.31701f,
			SkeletonConfigOffsets.LOWER_ARM to 0.29422f,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.26f,
			SkeletonConfigOffsets.SHOULDERS_WIDTH to 0.35f,
		)

		private val FULL_9_IMU_PLUS_HEAD = listOf(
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

		private fun pitchX(deg: Double): Quaternion {
			val r = Math.toRadians(deg) * 0.5
			return Quaternion(cos(r).toFloat(), sin(r).toFloat(), 0f, 0f)
		}

		private fun makeFullSkeleton(): Pair<HumanSkeleton, Map<TrackerPosition, Tracker>> {
			val map = LinkedHashMap<TrackerPosition, Tracker>()
			val list = ArrayList<Tracker>()
			FULL_9_IMU_PLUS_HEAD.forEachIndexed { idx, pos ->
				val isHmd = (pos == TrackerPosition.HEAD)
				val t = Tracker(
					device = null,
					id = idx,
					name = "pol_$pos",
					displayName = "Pol $pos",
					trackerPosition = pos,
					hasPosition = isHmd,
					hasRotation = true,
					hasAcceleration = !isHmd,
					isHmd = isHmd,
					isComputed = false,
					allowReset = false,
					allowMounting = false,
					trackRotDirection = false,
				).apply {
					status = TrackerStatus.OK
					setRotation(Quaternion.IDENTITY)
					if (isHmd) position = Vector3(0f, 1.65f, 0f)
				}
				map[pos] = t
				list.add(t)
			}
			val hpm = HumanPoseManager(list, NIKKI_OFFSETS)
			return hpm.skeleton to map
		}
	}

	@Test
	fun testFix1_AutoHeadingV5OptBW45OnReal031027FinalStandupKneeRaisesAndZeroSitting() {
		// 1. Unit check on standing high knee raise vs chair sitting (isUprightPosture oneLegStance)
		val strapU = OnlineTrackerPositionEstimator()
		val ahU = AutoHeadingRecovery(strapU)
		val qId = Array(9) { Quaternion.IDENTITY }
		val aZero = DoubleArray(27)
		val rIdent = DoubleArray(81).apply {
			for (i in 0 until 9) {
				this[i * 9 + 0] = 1.0
				this[i * 9 + 4] = 1.0
				this[i * 9 + 8] = 1.0
			}
		}
		// Establish yStandM = 1.65 m with 25 s live upright standing (normal micro-sway so HMD is worn)
		for (i in 0 until 125) {
			val tS = i * 0.2
			val swayX = (0.02 * sin(tS * 1.3)).toFloat()
			val qH = pitchX(3.0 * sin(tS * 1.1))
			strapU.stepDirect(0.2, aZero, rIdent, doubleArrayOf(swayX.toDouble(), 1.65, 0.0))
			ahU.ingestDirect5HzAnd25Hz(
				qId, Vector3(swayX, 1.65f, 0f), qH,
				Vector3.NULL, Quaternion.IDENTITY, Vector3.NULL, Quaternion.IDENTITY,
				push5Hz = true, push25Hz = false, dtS = 0.2,
			)
		}
		// High left-knee raise while standing upright (L_TH horizontal 85 deg, standing R_TH & R_SH upright, phY = 1.62 m >= 0.88*1.65)
		val qKnee = Array(9) { k -> if (k == 3) pitchX(-85.0) else Quaternion.IDENTITY }
		val rKnee = DoubleArray(81)
		for (k in 0 until 9) IkMath.quatToMat3(qKnee[k], rKnee, k * 9)
		for (i in 0 until 250) {
			val tS = i * 0.04
			val swayX = (0.02 * sin(tS * 1.7)).toFloat()
			val qH = pitchX(3.0 * sin(tS * 1.3))
			strapU.stepDirect(0.04, aZero, rKnee, doubleArrayOf(swayX.toDouble(), 1.62, 0.0))
			ahU.ingestDirect5HzAnd25Hz(
				qKnee, Vector3(swayX, 1.62f, 0f), qH,
				Vector3.NULL, Quaternion.IDENTITY, Vector3.NULL, Quaternion.IDENTITY,
				push5Hz = (i % 5 == 0), push25Hz = true, dtS = 0.04,
			)
		}
		val snapKnee = ahU.runInferenceCycleOnce(allowStationarySkip = false)
		assertTrue(snapKnee.uprightFrac >= 0.95, "Standing high knee raise must stay upright (>=0.95), got ${snapKnee.uprightFrac}")

		// Chair sitting with one leg extended + one vertical (phY = 1.25 m < 0.88*1.65) -> MUST stay PAUSED_POSTURE!
		for (i in 0 until 750) {
			val tS = i * 0.04
			val swayX = (0.02 * sin(tS * 1.7)).toFloat()
			val qH = pitchX(3.0 * sin(tS * 1.3))
			strapU.stepDirect(0.04, aZero, rKnee, doubleArrayOf(swayX.toDouble(), 1.25, 0.0))
			ahU.ingestDirect5HzAnd25Hz(
				qKnee, Vector3(swayX, 1.25f, 0f), qH,
				Vector3.NULL, Quaternion.IDENTITY, Vector3.NULL, Quaternion.IDENTITY,
				push5Hz = (i % 5 == 0), push25Hz = true, dtS = 0.04,
			)
		}
		val snapSit = ahU.runInferenceCycleOnce(allowStationarySkip = false)
		assertEquals("PAUSED_POSTURE", snapSit.state, "Chair sitting with stretched leg must stay PAUSED_POSTURE")
		assertEquals(0.0, snapSit.uprightFrac, 0.01)

		// 2. Real rec_2026-11-25_031027.slimebin: cal-window freeze at 60 s, 0.00 deg sitting, fast final stand-up recovery!
		assumeTrue(REC_031027.exists(), "Local recording not present: ${REC_031027.path}")
		val calSlice = Session10HardeningTest.loadSlimebinSlice(REC_031027, 0.0, 75.0, stride = 3)
		val endSlice = Session10HardeningTest.loadSlimebinSlice(REC_031027, 2740.0, 2918.0, stride = 3)

		val strap = OnlineTrackerPositionEstimator()
		strap.setNominalPriors(
			NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.CHEST]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.WAIST]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.HIP]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_ARM]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.SHOULDERS_WIDTH]!!.toDouble(),
		)
		val ah = AutoHeadingRecovery(strap)
		val pHmd3 = DoubleArray(3)
		var next5 = calSlice.t[0]
		var next25 = calSlice.t[0]
		var nextInfer = calSlice.t[0] + 3.5

		fun feedSlice(sl: Session10HardeningTest.Companion.SlimebinSlice, recordSeatedMax: Boolean, standUpStartS: Double): Triple<Double, Int, Double> {
			var maxSeatedPull = 0.0
			var seatedLeaks = 0
			var wakeDt = Double.NaN
			val q9 = Array(9) { Quaternion.IDENTITY }
			for (i in 1 until sl.t.size) {
				val t = sl.t[i]
				val dt = (t - sl.t[i - 1]).coerceIn(1e-4, 0.10)
				val ph = sl.pHmd[i]
				pHmd3[0] = ph.x.toDouble()
				pHmd3[1] = ph.y.toDouble()
				pHmd3[2] = ph.z.toDouble()
				strap.stepDirectGuarded(dt, sl.aWorldAll[i], sl.rAdjAll[i], pHmd3, sl.qHmd[i])

				val qf = sl.qAdjFlat[i]
				for (j in 0 until 9) {
					val o = j * 4
					q9[j] = Quaternion(qf[o + 3], qf[o + 0], qf[o + 1], qf[o + 2]).unit()
				}
				val do5 = t >= next5
				val do25 = t >= next25
				if (do5) next5 = t + 0.2
				if (do25) next25 = t + 0.04
				ah.ingestDirect5HzAnd25Hz(
					q9, ph, sl.qHmd[i], sl.pLHand[i], sl.qLHand[i], sl.pRHand[i], sl.qRHand[i],
					push5Hz = do5, push25Hz = do25, dtS = dt,
				)
				if (t >= nextInfer) {
					nextInfer = t + 3.5
					val sn = ah.runInferenceCycleOnce(allowStationarySkip = true)
					if (recordSeatedMax && t in (sl.t[0] + 32.0)..(standUpStartS - 2.0)) {
						var cyclePull = 0.0
						for (k in 0 until 9) {
							cyclePull = kotlin.math.max(cyclePull, abs(sn.targetSafeDeg[k] - sn.appliedYawDeg[k]))
						}
						maxSeatedPull = kotlin.math.max(maxSeatedPull, cyclePull)
						if (cyclePull > 0.05) seatedLeaks++
					}
					if (!standUpStartS.isNaN() && t >= standUpStartS && wakeDt.isNaN() && sn.targetSafeDeg.any { abs(it) > 1.0 }) {
						wakeDt = t - standUpStartS
					}
				}
			}
			return Triple(maxSeatedPull, seatedLeaks, wakeDt)
		}

		// Phase 1: initial 0..75 s -> cal locks cleanly by 63 s (never baking late 206..266 s drift!)
		feedSlice(calSlice, recordSeatedMax = false, standUpStartS = Double.NaN)
		assertTrue(ah.isCalChLockedForTest(), "CAL_WINDOW_MAX_S=60s must freeze cal lock by t=75 s")

		// Jump to seated + final stand-up window (2740..2918 s; stand-up at ~2833.4 s)
		strap.onYawReset()
		next5 = endSlice.t[0]
		next25 = endSlice.t[0]
		nextInfer = endSlice.t[0] + 3.5
		val (maxSeatedPull, seatedLeaks, wakeDt) = feedSlice(endSlice, recordSeatedMax = true, standUpStartS = 2833.4)
		val endApp = ah.getAppliedYawDegCopy()
		val trueDrift7 = doubleArrayOf(29.2, -47.7, -2.0, 22.5, 8.9, 17.5, 15.4)
		var mae7 = 0.0
		for (k in 0 until 7) mae7 += abs(IkMath.wrapDeg(endApp[k] - trueDrift7[k]))
		mae7 /= 7.0
		println(
			"[Fix1 031027 v6_clean_final] maxSeatedPull=${"%.3f".format(maxSeatedPull)} deg (leaks=$seatedLeaks), " +
				"wakeDt=${"%.2f".format(wakeDt)} s, finalMAE7=${"%.2f".format(mae7)} deg, endApp7=${(0 until 7).map { "%.1f".format(endApp[it]) }}",
		)
		assertTrue(maxSeatedPull <= 0.05, "Seated HOLD must have <= 0.05 deg pull/slew, got $maxSeatedPull deg")
		assertEquals(0, seatedLeaks, "Expected 0 seated pull leaks under PAUSED_POSTURE HOLD")
		// Pure-physics SVF4 wakes at ~18.91 s once dynamic knee-raise info arrives (bit-exact with Python 9149fd2).
		assertTrue(!wakeDt.isNaN() && wakeDt <= 22.0, "Post-sit wakeDt should be <= 22 s, got $wakeDt s")
		assertTrue(mae7 < 5.0, "Final stand-up MAE7 across all 7 body/leg trackers should be < 5.0 deg, got $mae7 deg")
	}

	@Test
	fun testFix2_Cauchy4PokeRejectionOnReal025130WarmStart21CmReloadAndE0HipCap() {
		// 1. loadWarmStart accepts valid 0.21 m front-chest CH->L/R_UA deviation while rejecting > 0.30 m
		val idW = OnlineTrackerPositionEstimator()
		idW.setNominalPriors(
			NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.CHEST]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.WAIST]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.HIP]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_ARM]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.SHOULDERS_WIDTH]!!.toDouble(),
		)
		val valid21 = LinkedHashMap(idW.exportOffsetsMap())
		// Shift CH->L_UA and CH->R_UA parent u_p by 0.21 m in Z (front sternum -> shoulder)
		val nomLua = valid21["CH->L_UA"]!!.toMutableList()
		val nomRua = valid21["CH->R_UA"]!!.toMutableList()
		nomLua[2] = 0.21
		nomRua[2] = 0.21
		valid21["CH->L_UA"] = nomLua
		valid21["CH->R_UA"] = nomRua
		assertTrue(idW.loadWarmStart(valid21), "Valid 0.21 m CH->L/R_UA front-chest warm-start must reload cleanly")

		val bad35 = LinkedHashMap(valid21)
		bad35["CH->L_UA"] = listOf(nomLua[0], nomLua[1], 0.35, nomLua[3], nomLua[4], nomLua[5])
		assertFalse(OnlineTrackerPositionEstimator().loadWarmStart(bad35), "Out-of-bounds 0.35 m radial CH->L_UA must still be rejected")

		// 2. E0 (HIP->WAIST) u_p.y capped at boneHipLen (never slides below hip sockets)
		val idCap = OnlineTrackerPositionEstimator()
		val hipLen = NIKKI_OFFSETS[SkeletonConfigOffsets.HIP]!!.toDouble()
		idCap.setNominalPriors(0.20, 0.20, 0.185, hipLen, 0.418, 0.508, 0.317, 0.26, 0.35)
		val uE0 = DoubleArray(6)
		idCap.solveAndCheckGreen(1.0)
		idCap.copyEdgeU(0, uE0)
		assertTrue(uE0[1] <= hipLen + 1e-9, "E0 u_p.y=${uE0[1]} must stay <= hipLen=$hipLen")

		// 3. Real rec_2026-11-25_025130.slimebin (Seg 1+2 pokes/wiggles: rc in 1..2): Cauchy-4 rejects pokes!
		assumeTrue(REC_025130.exists(), "Local recording not present: ${REC_025130.path}")
		val sl = Session10HardeningTest.loadSlimebinSlice(REC_025130, 0.0, 780.0, stride = 3)
		val idP = OnlineTrackerPositionEstimator()
		idP.setNominalPriors(
			NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.CHEST]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.WAIST]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.HIP]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_ARM]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.SHOULDERS_WIDTH]!!.toDouble(),
		)
		val p3 = DoubleArray(3)
		var startedSeg = false
		var prevIdx = -1
		for (i in sl.t.indices) {
			if (sl.rc[i] !in 1..2) continue
			if (!startedSeg) {
				startedSeg = true
				prevIdx = i
				continue
			}
			val dt = sl.t[i] - sl.t[prevIdx]
			val rcChanged = (sl.rc[i] != sl.rc[prevIdx])
			prevIdx = i
			if (dt <= 0.0 || dt > 0.15) continue
			if (rcChanged) {
				idP.onYawReset()
				continue
			}
			val ph = sl.pHmd[i]
			p3[0] = ph.x.toDouble()
			p3[1] = ph.y.toDouble()
			p3[2] = ph.z.toDouble()
			idP.stepDirectGuarded(dt, sl.aWorldAll[i], sl.rAdjAll[i], p3, sl.qHmd[i])
		}
		idP.solveAndCheckGreen(sl.t.last())
		val uCh = DoubleArray(6)
		val uLth = DoubleArray(6)
		val uRth = DoubleArray(6)
		idP.copyEdgeU(1, uCh)
		idP.copyEdgeU(2, uLth)
		idP.copyEdgeU(3, uRth)
		println(
			"[Fix2 025130 Cauchy-4] CH u_c.y=${"%.4f".format(uCh[4])} m (G1=${idP.isEdgeGreen(1)}), " +
				"L_TH u_c.y=${"%.4f".format(uLth[4])} m, R_TH u_c.y=${"%.4f".format(uRth[4])} m",
		)
		assertTrue(uCh[4] <= -0.14 && uCh[4] >= -0.22, "Cauchy-4 must converge accurately to CHEST sternum without poke collapse, got ${uCh[4]}")
		assertTrue(idP.isEdgeGreen(1), "Full 025130 rc 1..2 (5 min genuine walking + pokes) must lock WAIST->CHEST GREEN")
		assertTrue(uLth[4] >= 0.24, "Cauchy-4 must protect L_THIGH from wiggle collapse, got ${uLth[4]}")
		assertTrue(uRth[4] >= 0.24, "Cauchy-4 must protect R_THIGH from wiggle collapse, got ${uRth[4]}")

		// 4. Poke-only window (528..620 s in rc == 2) MUST NOT falsely lock WAIST->CHEST GREEN or corrupt u_c.y
		val idPokeOnly = OnlineTrackerPositionEstimator()
		idPokeOnly.setNominalPriors(
			NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.CHEST]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.WAIST]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.HIP]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_ARM]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.SHOULDERS_WIDTH]!!.toDouble(),
		)
		var pokeStarted = false
		var pokePrevIdx = -1
		var lastPokeT = 528.0
		for (i in sl.t.indices) {
			if (sl.rc[i] != 2 || sl.t[i] < 528.0 || sl.t[i] > 620.0) continue
			if (!pokeStarted) {
				pokeStarted = true
				pokePrevIdx = i
				continue
			}
			val dt = sl.t[i] - sl.t[pokePrevIdx]
			pokePrevIdx = i
			if (dt <= 0.0 || dt > 0.15) continue
			val ph = sl.pHmd[i]
			p3[0] = ph.x.toDouble()
			p3[1] = ph.y.toDouble()
			p3[2] = ph.z.toDouble()
			idPokeOnly.stepDirectGuarded(dt, sl.aWorldAll[i], sl.rAdjAll[i], p3, sl.qHmd[i])
			lastPokeT = sl.t[i]
		}
		idPokeOnly.solveAndCheckGreen(lastPokeT)
		val uPokeCh = DoubleArray(6)
		idPokeOnly.copyEdgeU(1, uPokeCh)
		println("[Fix2 025130 Poke-Only 528..620] CH u_c.y=${"%.4f".format(uPokeCh[4])} m, G1=${idPokeOnly.isEdgeGreen(1)}")
		assertFalse(idPokeOnly.isEdgeGreen(1), "Chest poke-only window must NOT falsely lock WAIST->CHEST GREEN")
		assertTrue(uPokeCh[4] <= -0.14, "Co-move + Cauchy-4 must protect CHEST during isolated pokes, got ${uPokeCh[4]}")
	}

	@Test
	fun testFix3_HipPreviewBoxPrefersE2E3OverE0(@TempDir tmpDir: Path) {
		val (skel, _) = makeFullSkeleton()
		skel.updatePose()
		val mgr = IkHeadingManager(skel, configPath = tmpDir.resolve("ik_heading_config.yml"), startBackgroundWorker = false)
		try {
			val lHi = NIKKI_OFFSETS[SkeletonConfigOffsets.HIP]!!.toDouble()
			val wh = 0.5 * NIKKI_OFFSETS[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble()
			// Put distinct Y in E0 (ill-conditioned +0.04 m -> -0.04 m) vs E2/E3 (-0.01 m -> -lHi + 0.01 m = -0.031 m)
			val offsets = LinkedHashMap(mgr.trackerPositionEstimator.exportOffsetsMap())
			offsets["HIP->WAIST"] = listOf(0.0, 0.040, -0.055, 0.0, -0.092, 0.0)
			offsets["HIP->L_TH"] = listOf(-wh, -0.010, -0.055, 0.0, 0.209, 0.0)
			offsets["HIP->R_TH"] = listOf(+wh, -0.010, -0.055, 0.0, 0.209, 0.0)
			assertTrue(mgr.trackerPositionEstimator.loadWarmStart(offsets))

			val snap = mgr.forceRefreshSnapshot()
			val hipVis = snap.trackerVisuals.first { it.bodyPart == "HIP" }
			val expectedYFromE2E3 = -lHi - (-0.010)
			assertEquals(expectedYFromE2E3, hipVis.localOffsetMeters[1], 1e-4, "HIP preview must prefer E2/E3 over E0")
		} finally {
			mgr.shutdown()
		}
	}

	@Test
	fun testFix4_HighRateRecorderFallbackCapturesUnassignedSteamVrControllers(@TempDir tmpDir: Path) {
		val (skel, tMap) = makeFullSkeleton()
		assertEquals(null, skel.leftHandTracker)
		assertEquals(null, skel.rightHandTracker)

		val devL = Device(DeviceOrigin.STEAMVR)
		val devR = Device(DeviceOrigin.STEAMVR)
		val ctrlL = Tracker(
			device = devL,
			id = 101,
			name = "1PASH5D1P17365_Controller_Left",
			displayName = "Controller_Left",
			trackerPosition = null, // unassigned!
			hasPosition = true,
			hasRotation = true,
			isComputed = true,
			allowReset = true,
			isHmd = false,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			position = Vector3(-0.35f, 1.10f, -0.25f)
			setRotation(Quaternion.IDENTITY)
			dataTick()
		}
		val ctrlR = Tracker(
			device = devR,
			id = 102,
			name = "1PASH5D1P17365_Controller_Right",
			displayName = "Controller_Right",
			trackerPosition = null, // unassigned!
			hasPosition = true,
			hasRotation = true,
			isComputed = true,
			allowReset = true,
			isHmd = false,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			position = Vector3(0.38f, 1.15f, -0.28f)
			setRotation(Quaternion.IDENTITY)
			dataTick()
		}

		val rec = skel.highRateRecorder
		rec.fallbackTrackersOverride = listOf(tMap[TrackerPosition.HEAD]!!, ctrlL, ctrlR)
		val binFile = rec.startSession(tmpDir.toFile())
		tMap[TrackerPosition.HEAD]!!.dataTick()
		assertTrue(rec.capturePostPose(nowNsOverride = System.nanoTime(), forceEmit = true))
		rec.stopSession()

		val bytes = binFile.readBytes()
		assertEquals(32 + 776, bytes.size)
		val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
		val flags = bb.getInt(32 + 16)
		assertTrue((flags and (1 shl 13)) != 0, "Left controller valid flag (bit 13) must be set via fallback")
		assertTrue((flags and (1 shl 14)) != 0, "Right controller valid flag (bit 14) must be set via fallback")
		// nat[1] starts at 32 + 24 + 32 = 88; nat[2] starts at 88 + 32 = 120
		assertEquals(-0.35f, bb.getFloat(32 + 56), 1e-5f)
		assertEquals(1.10f, bb.getFloat(32 + 60), 1e-5f)
		assertEquals(-0.25f, bb.getFloat(32 + 64), 1e-5f)
		assertEquals(0.38f, bb.getFloat(32 + 88), 1e-5f)
		assertEquals(1.15f, bb.getFloat(32 + 92), 1e-5f)
		assertEquals(-0.28f, bb.getFloat(32 + 96), 1e-5f)
	}

	@Test
	fun testFix5_62Min072652NeckPivotHoldAndPostCrouchSafety() {
		assumeTrue(REC_072652.exists(), "Local recording not present: ${REC_072652.path}")
		// Full 62-min session (0..3732 s, R0->R1->R2) at stride=3 (~54 Hz) matching live SlimeVR warm-start
		val sl = Session10HardeningTest.loadSlimebinSlice(REC_072652, 0.0, 3732.0, stride = 3)
		assertTrue(sl.t.size > 20000)

		val strap = OnlineTrackerPositionEstimator()
		strap.setHeadNeckOffsets(
			NIKKI_OFFSETS[SkeletonConfigOffsets.HEAD]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.NECK]!!.toDouble(),
		)
		strap.setNominalPriors(
			NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.CHEST]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.WAIST]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.HIP]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_ARM]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble(),
			NIKKI_OFFSETS[SkeletonConfigOffsets.SHOULDERS_WIDTH]!!.toDouble(),
		)
		val saved072652 = mapOf(
			"HIP->WAIST" to listOf(-0.008571528791477965, 0.026807178086042275, -0.02375954263430756, -0.01825111791673625, -0.048007256703875296, -0.02068226356082011),
			"WAIST->CHEST" to listOf(-0.003206640290549842, 0.10505409588198927, -0.06036845169149435, 0.005944288903863135, -0.160779411095687, 0.14010941605235),
			"HIP->L_TH" to listOf(-0.11772924582082814, -0.08071124334416094, -0.1448829713417372, -0.010689354917263043, 0.30999678788853025, 0.04810338986829102),
			"HIP->R_TH" to listOf(0.10016159072132493, -0.07087725096073609, -0.12880685875178263, 0.02007385110938693, 0.3109630971242605, 0.05408073464531541),
			"L_TH->L_SH" to listOf(-0.016091858797203522, -0.0841645770329856, 0.08739040577941382, 2.6666666883866364E-4, 0.36558895318304047, -0.06861894216278729),
			"R_TH->R_SH" to listOf(0.027812912016645517, -0.09966079836136775, 0.0809415132780599, 0.02158375712157048, 0.3538722896186257, -0.049307340409346895),
			"CH->L_UA" to listOf(-0.1708210234161171, 0.05033648023877622, 0.17555847921505074, 0.051512237233407566, 0.14989479513749357, -0.0357229264164045),
			"CH->R_UA" to listOf(0.1633428308347858, 0.07210274828035551, 0.20207429705459212, -0.07076055538349822, 0.13378790477614566, -0.00786917278829771),
		)
		assertTrue(strap.loadWarmStart(saved072652))
		strap.onMountingOrFullReset()
		val ah = AutoHeadingRecovery(strap)
		val pHmd3 = DoubleArray(3)
		val q9 = Array(9) { Quaternion.IDENTITY }

		var next5 = sl.t[0]
		var next25 = sl.t[0]
		var nextInfer = sl.t[0] + 3.5

		val chSvfSamples = ArrayList<Double>(512)
		var c1HoldPullMax = 0.0
		var c1EnterLSh = Double.NaN
		var c1EndLSh = Double.NaN
		var c2HoldPullMax = 0.0
		var c2EnterLT = Double.NaN
		var c2EndLT = Double.NaN
		var spike51MinOri0 = 0.0

		for (i in 1 until sl.t.size) {
			val t = sl.t[i]
			val rc = sl.rc[i]
			if (rc != sl.rc[i - 1]) {
				if (rc >= 3) break // stop cleanly right before Reset 3
				strap.onYawReset()
				ah.onUserReset()
				next5 = t
				next25 = t
				nextInfer = t + 3.5
				continue
			}
			val dt = (t - sl.t[i - 1]).coerceIn(1e-4, 0.10)
			val ph = sl.pHmd[i]
			pHmd3[0] = ph.x.toDouble()
			pHmd3[1] = ph.y.toDouble()
			pHmd3[2] = ph.z.toDouble()
			strap.stepDirectGuarded(dt, sl.aWorldAll[i], sl.rAdjAll[i], pHmd3, sl.qHmd[i])

			val qf = sl.qAdjFlat[i]
			for (j in 0 until 9) {
				val o = j * 4
				q9[j] = Quaternion(qf[o + 3], qf[o + 0], qf[o + 1], qf[o + 2]).unit()
			}
			val do5 = t >= next5
			val do25 = strap.svfValid && (t >= next25)
			if (do5) next5 = t + 0.2
			if (do25) next25 = t + 0.04
			// Match live SlimeVR (unassigned SteamVR controllers are not passed as hand trackers to AutoHeadingRecovery)
			ah.ingestDirect5HzAnd25Hz(
				q9, ph, sl.qHmd[i], ph, Quaternion.IDENTITY, ph, Quaternion.IDENTITY,
				push5Hz = do5, push25Hz = do25, dtS = dt,
			)
			if (t >= nextInfer) {
				nextInfer = t + 3.5
				val sn = ah.runInferenceCycleOnce(allowStationarySkip = true)
				if (rc == 2) {
					val isLiveActive = (sn.state == "CORRECTING" || sn.state == "MONITORING")
					if (t >= 1800.0 && sn.svfBandOk && abs(sn.svfObsDeg[2]) > 0.001) {
						chSvfSamples.add(sn.svfObsDeg[2])
					}
					// Crouch #1 (50.25..51.31 min = 3015..3079 s)
					if (t in 3015.0..3079.0) {
						if (c1EnterLSh.isNaN()) c1EnterLSh = sn.appliedYawDeg[5]
						c1EndLSh = sn.appliedYawDeg[5]
						if (sn.state == "PAUSED_POSTURE") {
							for (k in 0 until 9) {
								c1HoldPullMax = kotlin.math.max(c1HoldPullMax, abs(sn.targetSafeDeg[k] - sn.appliedYawDeg[k]))
							}
						}
					}
					// Post-crouch 51 m spike window (3078..3120 s)
					if (t in 3078.0..3120.0 && isLiveActive) {
						spike51MinOri0 = kotlin.math.min(spike51MinOri0, sn.oriObsDeg[0])
					}
					// Crouch #2 (59.60..60.06 min = 3576..3604 s)
					if (t in 3576.0..3604.0) {
						if (c2EnterLT.isNaN()) c2EnterLT = sn.appliedYawDeg[3]
						c2EndLT = sn.appliedYawDeg[3]
						if (sn.state == "PAUSED_POSTURE") {
							for (k in 0 until 9) {
								c2HoldPullMax = kotlin.math.max(c2HoldPullMax, abs(sn.targetSafeDeg[k] - sn.appliedYawDeg[k]))
							}
						}
					}
				}
			}
		}

		// Compute neck-pivot dCh noise std over 30..62 min
		assertTrue(chSvfSamples.size >= 50, "Expected >= 50 active CHEST SVF4 samples, got ${chSvfSamples.size}")
		val chMean = chSvfSamples.average()
		val chStd = kotlin.math.sqrt(chSvfSamples.sumOf { (it - chMean) * (it - chMean) } / chSvfSamples.size)

		// Compare final applied yaw against ground-truth Reset-3 drift on torso+leg slots 0..6
		// (upper arms 7..8 are owned exclusively by BgRef 6-DoF circular HMM after TinyOri retirement).
		val trueR3 = doubleArrayOf(-6.6, -3.4, -12.1, 10.0, -18.7, -21.1, 2.7, -30.0, 15.5)
		val endApp = ah.getAppliedYawDegCopy()
		var endMae7 = 0.0
		for (k in 0 until 7) endMae7 += abs(IkMath.wrapDeg(endApp[k] - trueR3[k]))
		endMae7 /= 7.0

		println(
			"[Fix5 072652 62m pure-physics] calChYaw=${"%.2f".format(ah.getCalChYawForTest())}, " +
				"dChStd=${"%.2f".format(chStd)} deg (n=${chSvfSamples.size}), " +
				"c1LSh=${"%.1f".format(c1EnterLSh)}->${"%.1f".format(c1EndLSh)} (holdPull=${"%.3f".format(c1HoldPullMax)}), " +
				"c2LT=${"%.1f".format(c2EnterLT)}->${"%.1f".format(c2EndLT)} (holdPull=${"%.3f".format(c2HoldPullMax)}), " +
				"spike51MinOri0=${"%.1f".format(spike51MinOri0)} deg, endMAE7=${"%.2f".format(endMae7)} deg",
		)
		assertEquals(0.0, ah.getCalChYawForTest(), 1e-9, "calChYaw must remain exact 0.00 deg")
		assertTrue(chStd < 3.5, "Neck-pivot CHEST SVF4 std must drop < 3.5 deg (was 8.01 deg), got $chStd deg")
		assertTrue(c1HoldPullMax <= 0.05, "Crouch #1 PAUSED_POSTURE HOLD pull must be <= 0.05 deg, got $c1HoldPullMax")
		assertTrue(c2HoldPullMax <= 0.05, "Crouch #2 PAUSED_POSTURE HOLD pull must be <= 0.05 deg, got $c2HoldPullMax")
		assertTrue(abs(c1EndLSh) >= 5.0, "Crouch #1 must HOLD L_SH yaw instead of bleeding to 0 deg (got $c1EndLSh)")
		assertTrue(abs(c2EndLT) >= 5.0, "Crouch #2 must HOLD L_TH yaw instead of bleeding to 0 deg (got $c2EndLT)")
		assertEquals(0.0, spike51MinOri0, 1e-12, "oriObsDeg[0] must remain exact 0.0 after TinyOri retirement")
		assertTrue(endMae7 <= 5.8, "Final 61-62 min body/leg MAE7 must be <= 5.8 deg (zeroMAE7 = 10.66 deg), got $endMae7 deg")
	}
}

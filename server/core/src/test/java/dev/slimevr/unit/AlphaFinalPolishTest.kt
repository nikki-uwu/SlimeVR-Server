package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.AutoHeadingRecovery
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.ik.OnlineStrapSelfID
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
		val strapU = OnlineStrapSelfID()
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
		for (k in 0 until 9) OnlineStrapSelfID.quatToRowMajor3x3(qKnee[k], rKnee, k * 9)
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

		val strap = OnlineStrapSelfID()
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

		fun feedSlice(sl: Session10HardeningTest.Companion.SlimebinSlice, recordSeatedMax: Boolean, standUpStartS: Double): Pair<Double, Double> {
			var maxSeatTgt = 0.0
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
						for (k in 0 until 9) maxSeatTgt = kotlin.math.max(maxSeatTgt, abs(sn.targetSafeDeg[k]))
					}
					if (!standUpStartS.isNaN() && t >= standUpStartS && wakeDt.isNaN() && sn.targetSafeDeg.any { abs(it) > 1.0 }) {
						wakeDt = t - standUpStartS
					}
				}
			}
			return maxSeatTgt to wakeDt
		}

		// Phase 1: initial 0..75 s -> cal locks cleanly by 63 s (never baking late 206..266 s drift!)
		feedSlice(calSlice, recordSeatedMax = false, standUpStartS = Double.NaN)
		assertTrue(ah.isCalChLockedForTest(), "CAL_WINDOW_MAX_S=60s must freeze cal lock by t=75 s")

		// Jump to seated + final stand-up window (2740..2918 s; stand-up at ~2833.4 s)
		strap.onYawReset()
		next5 = endSlice.t[0]
		next25 = endSlice.t[0]
		nextInfer = endSlice.t[0] + 3.5
		val (maxSeatTgt, wakeDt) = feedSlice(endSlice, recordSeatedMax = true, standUpStartS = 2833.4)
		val endApp = ah.getAppliedYawDegCopy()
		val trueDrift7 = doubleArrayOf(29.2, -47.7, -2.0, 22.5, 8.9, 17.5, 15.4)
		var mae7 = 0.0
		for (k in 0 until 7) mae7 += abs(endApp[k] - trueDrift7[k])
		mae7 /= 7.0
		println(
			"[Fix1 031027 v5_optB_w45] seatedMaxTgt=${"%.2f".format(maxSeatTgt)} deg, wakeDt=${"%.2f".format(wakeDt)} s, " +
				"finalMAE7=${"%.2f".format(mae7)} deg, endApp7=${(0 until 7).map { "%.1f".format(endApp[it]) }}",
		)
		assertEquals(0.0, maxSeatTgt, 1e-6, "Seated targetSafeDeg must remain exact 0.00 deg")
		assertTrue(!wakeDt.isNaN() && wakeDt <= 12.0, "Post-sit wakeDt should be <= 12 s, got $wakeDt s")
		assertTrue(mae7 < 5.0, "Final stand-up MAE7 across all 7 body/leg trackers should be < 5.0 deg, got $mae7 deg")
	}

	@Test
	fun testFix2_Cauchy4PokeRejectionOnReal025130WarmStart21CmReloadAndE0HipCap() {
		// 1. loadWarmStart accepts valid 0.21 m front-chest CH->L/R_UA deviation while rejecting > 0.30 m
		val idW = OnlineStrapSelfID()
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
		assertFalse(OnlineStrapSelfID().loadWarmStart(bad35), "Out-of-bounds 0.35 m radial CH->L_UA must still be rejected")

		// 2. E0 (HIP->WAIST) u_p.y capped at boneHipLen (never slides below hip sockets)
		val idCap = OnlineStrapSelfID()
		val hipLen = NIKKI_OFFSETS[SkeletonConfigOffsets.HIP]!!.toDouble()
		idCap.setNominalPriors(0.20, 0.20, 0.185, hipLen, 0.418, 0.508, 0.317, 0.26, 0.35)
		val uE0 = DoubleArray(6)
		idCap.solveAndCheckGreen(1.0)
		idCap.copyEdgeU(0, uE0)
		assertTrue(uE0[1] <= hipLen + 1e-9, "E0 u_p.y=${uE0[1]} must stay <= hipLen=$hipLen")

		// 3. Real rec_2026-11-25_025130.slimebin (Seg 1+2 pokes/wiggles: rc in 1..2): Cauchy-4 rejects pokes!
		assumeTrue(REC_025130.exists(), "Local recording not present: ${REC_025130.path}")
		val sl = Session10HardeningTest.loadSlimebinSlice(REC_025130, 0.0, 780.0, stride = 3)
		val idP = OnlineStrapSelfID()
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
		assertTrue(uCh[4] <= -0.14, "Cauchy-4 must protect CHEST from collapsing to -0.036 m during pokes, got ${uCh[4]}")
		assertFalse(idP.isEdgeGreen(1), "Cauchy-4 must not falsely lock WAIST->CHEST GREEN on pokes")
		assertTrue(uLth[4] >= 0.24, "Cauchy-4 must protect L_THIGH from wiggle collapse, got ${uLth[4]}")
		assertTrue(uRth[4] >= 0.24, "Cauchy-4 must protect R_THIGH from wiggle collapse, got ${uRth[4]}")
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
			val offsets = LinkedHashMap(mgr.strapSelfId.exportOffsetsMap())
			offsets["HIP->WAIST"] = listOf(0.0, 0.040, -0.055, 0.0, -0.092, 0.0)
			offsets["HIP->L_TH"] = listOf(-wh, -0.010, -0.055, 0.0, 0.209, 0.0)
			offsets["HIP->R_TH"] = listOf(+wh, -0.010, -0.055, 0.0, 0.209, 0.0)
			assertTrue(mgr.strapSelfId.loadWarmStart(offsets))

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
}

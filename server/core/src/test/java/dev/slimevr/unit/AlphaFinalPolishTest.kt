package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.FrontEndSignalBus
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.PostureAndStandingState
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
	fun testFix2_Cauchy4PokeRejectionOnReal025130WarmStart21CmReloadAndE0HipCap() {
		// 1. mergeWarmStartPerEdgeGuarded accepts valid 0.21 m front-chest CH->L/R_UA deviation while rejecting > 0.30 m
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
		val nomLua = DoubleArray(6).also { idW.copyEdgeU(6, it) }.toMutableList()
		val nomRua = DoubleArray(6).also { idW.copyEdgeU(7, it) }.toMutableList()
		nomLua[2] = 0.21
		nomRua[2] = 0.21
		valid21["CH->L_UA"] = nomLua
		valid21["CH->R_UA"] = nomRua
		assertEquals(
			8,
			idW.mergeWarmStartPerEdgeGuarded(valid21.mapValues { it.value.toDoubleArray() }, measuredArmMask = 0xC0),
			"Valid 0.21 m CH->L/R_UA front-chest warm-start must reload cleanly",
		)

		val bad35 = LinkedHashMap(valid21)
		bad35["CH->L_UA"] = listOf(nomLua[0], nomLua[1], 0.35, nomLua[3], nomLua[4], nomLua[5])
		val estBad35 = OnlineTrackerPositionEstimator()
		assertEquals(
			7,
			estBad35.mergeWarmStartPerEdgeGuarded(bad35.mapValues { it.value.toDoubleArray() }, measuredArmMask = 0xC0),
			"Out-of-bounds 0.35 m radial CH->L_UA must be rejected while valid edges load",
		)
		assertFalse(estBad35.isEdgeWarmTrusted(6), "Out-of-bounds 0.35 m radial CH->L_UA must not be warm-trusted")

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
		val qH4P = DoubleArray(4)
		val busP = FrontEndSignalBus()
		val psP = PostureAndStandingState()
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
				busP.resetContinuity()
				idP.onYawReset()
				continue
			}
			val ph = sl.pHmd[i]
			val qh = sl.qHmd[i]
			p3[0] = ph.x.toDouble()
			p3[1] = ph.y.toDouble()
			p3[2] = ph.z.toDouble()
			qH4P[0] = qh.x.toDouble()
			qH4P[1] = qh.y.toDouble()
			qH4P[2] = qh.z.toDouble()
			qH4P[3] = qh.w.toDouble()
			busP.stepDirect(dt, sl.aWorldAll[i], sl.rAdjAll[i], p3, qH4P)
			psP.updateDirect(dt, p3[0], p3[1], p3[2], true, qH4P[0], qH4P[1], qH4P[2], qH4P[3], true, sl.rAdjAll[i], true, busP)
			idP.stepFromBus(busP, psP, dt, enforceLiveGuard = true)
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
		val busPoke = FrontEndSignalBus()
		val psPoke = PostureAndStandingState()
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
			val qh = sl.qHmd[i]
			p3[0] = ph.x.toDouble()
			p3[1] = ph.y.toDouble()
			p3[2] = ph.z.toDouble()
			qH4P[0] = qh.x.toDouble()
			qH4P[1] = qh.y.toDouble()
			qH4P[2] = qh.z.toDouble()
			qH4P[3] = qh.w.toDouble()
			busPoke.stepDirect(dt, sl.aWorldAll[i], sl.rAdjAll[i], p3, qH4P)
			psPoke.updateDirect(dt, p3[0], p3[1], p3[2], true, qH4P[0], qH4P[1], qH4P[2], qH4P[3], true, sl.rAdjAll[i], true, busPoke)
			idPokeOnly.stepFromBus(busPoke, psPoke, dt, enforceLiveGuard = true)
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
			assertEquals(6, mgr.trackerPositionEstimator.mergeWarmStartPerEdgeGuarded(offsets.mapValues { it.value.toDoubleArray() }))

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
		assertEquals(32 + 884, bytes.size)
		val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
		val flags = bb.getInt(32 + 16)
		assertTrue((flags and (1 shl 13)) != 0, "Left controller valid flag (bit 13) must be set via fallback")
		assertTrue((flags and (1 shl 14)) != 0, "Right controller valid flag (bit 14) must be set via fallback")
		// nat[1] starts at 32 + 24 + 56 = 112; nat[2] starts at 112 + 56 = 168
		assertEquals(-0.35f, bb.getFloat(32 + 80), 1e-5f)
		assertEquals(1.10f, bb.getFloat(32 + 84), 1e-5f)
		assertEquals(-0.25f, bb.getFloat(32 + 88), 1e-5f)
		assertEquals(0.38f, bb.getFloat(32 + 136), 1e-5f)
		assertEquals(1.15f, bb.getFloat(32 + 140), 1e-5f)
		assertEquals(-0.28f, bb.getFloat(32 + 144), 1e-5f)
	}
}

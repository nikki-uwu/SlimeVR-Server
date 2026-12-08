package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.ik.AnalyticalSmoothSpine
import dev.slimevr.tracking.processor.ik.HighDisturbanceTrackerFilter
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.IkHeadingConfigManager
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.OtpeLegacyBatchWarmStart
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
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.io.File
import java.nio.file.Path
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

class OnlineTrackerPositionEstimatorTest {

	companion object {
		val REAL_SLIMEBIN_105837 = File(
			"E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate\\rec_2026-11-23_105837.slimebin",
		)
		val REAL_SLIMEBIN_025130 = File(
			"E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate\\rec_2026-11-25_025130.slimebin",
		)
		val REAL_SLIMEBIN_031027 = File(
			"E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate\\rec_2026-11-25_031027.slimebin",
		)
		val REAL_SLIMEBIN_234658 = File(
			"E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate\\rec_2026-11-26_234658.slimebin",
		)
		val REAL_SLIMEBIN_075537 = File(
			"E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate\\rec_2026-11-28_075537.slimebin",
		)
		val REAL_SLIMEBIN_095645 = File(
			"E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate\\rec_2026-11-23_095645.slimebin",
		)
		val REAL_SLIMEBIN_060149 = File(
			"E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate\\rec_2026-11-28_060149.slimebin",
		)
		val REAL_SLIMEBIN_231106 = File(
			"E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate\\rec_2026-11-26_231106.slimebin",
		)
		val REAL_SLIMEBIN_120851 = File(
			"E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate\\rec_2026-11-28_120851.slimebin",
		)

		private fun applyNikkiPriors(id: OnlineTrackerPositionEstimator) {
			id.setNominalPriors(
				upperChestLen = 0.19991,
				chestLen = 0.19991,
				waistLen = 0.18464,
				hipLen = 0.041122817,
				upperLegLen = 0.41781,
				lowerLegLen = 0.50828,
				upperArmLen = 0.31701,
				hipsWidth = 0.26,
				shouldersWidth = 0.35,
			)
		}

		@Volatile
		private var cached105837TrueOffsets: Map<String, List<Double>>? = null

		private fun getOrLearn105837TrueOffsets(): Map<String, List<Double>> {
			cached105837TrueOffsets?.let { return it }
			val sl1058 = SlimebinTestCache.loadSlice(REAL_SLIMEBIN_105837, 0.0, 9999.0, stride = 2)
			val postIdx = sl1058.t.indices.filter { sl1058.rc[it] >= 2 }
			val cold = OnlineTrackerPositionEstimator()
			applyNikkiPriors(cold)
			cold.onMountingOrFullReset()
			val p3 = DoubleArray(3)
			for (k in 1 until postIdx.size) {
				val i = postIdx[k]
				val ip = postIdx[k - 1]
				if (sl1058.rc[i] != sl1058.rc[ip]) cold.onYawReset()
				val dt = (sl1058.t[i] - sl1058.t[ip]).coerceIn(1e-4, 0.10)
				p3[0] = sl1058.pHmd[i].x.toDouble()
				p3[1] = sl1058.pHmd[i].y.toDouble()
				p3[2] = sl1058.pHmd[i].z.toDouble()
				cold.stepDirect(dt, sl1058.aWorldAll[i], sl1058.rAdjAll[i], p3)
			}
			assertEquals(8, cold.nGreenEdges(), "Baseline cold learn on 105837 must converge 8/8 GREEN")
			return cold.exportOffsetsMap().also { cached105837TrueOffsets = it }
		}
	}

	@Test
	fun testWorldHeadingFixExactAfterResets() {
		val tracker = Tracker(
			device = null,
			id = 1,
			name = "test-chest",
			trackerPosition = TrackerPosition.CHEST,
			hasRotation = true,
			hasAcceleration = true,
			allowReset = true,
			allowMounting = true,
		)
		tracker.status = TrackerStatus.OK

		// Arbitrary raw sensor orientation + local linear acceleration
		val qRaw0 = EulerAngles(EulerOrder.YZX, 0.25f, 1.35f, -0.18f).toQuaternion().unit()
		tracker.setRotation(qRaw0)
		val qRef = EulerAngles(EulerOrder.YZX, 0f, -0.7f, 0f).toQuaternion().unit()
		tracker.resetsHandler.resetFull(qRef)
		// Apply mounting reset at a bent pose + subsequent yaw reset
		val qMountPose = EulerAngles(EulerOrder.YZX, 0.55f, 1.35f, -0.12f).toQuaternion().unit()
		tracker.setRotation(qMountPose)
		tracker.resetsHandler.resetMounting(qRef)
		val qYawRef = EulerAngles(EulerOrder.YZX, 0f, 0.42f, 0f).toQuaternion().unit()
		tracker.resetsHandler.resetYaw(qYawRef)

		// Now rotate sensor by world-frame angular velocity omega_raw = [0.6, 0.3, -0.8] rad/s
		val dt = 0.01f
		val wRaw = Vector3(0.6f, 0.3f, -0.8f)
		val dqWorld = Quaternion.fromRotationVector(wRaw * dt)
		val qRaw1 = (dqWorld * qMountPose).unit()
		val qAdj0 = tracker.resetsHandler.getReferenceAdjustedDriftRotationFrom(qMountPose)
		val qAdj1 = tracker.resetsHandler.getReferenceAdjustedDriftRotationFrom(qRaw1)

		// Algebraically: R_adj = L * R_raw * B => dR_adj_world = qAdj1 * qAdj0.inv() == L * dqWorld * L.inv()
		val L = tracker.resetsHandler.getWorldHeadingFix()
		val dAdjExpected = (L * dqWorld * L.inv()).unit()
		val dAdjActual = (qAdj1 * qAdj0.inv()).unit()
		val dot = abs(
			dAdjExpected.x *
				dAdjActual.x +
				dAdjExpected.y *
				dAdjActual.y +
				dAdjExpected.z *
				dAdjActual.z +
				dAdjExpected.w *
				dAdjActual.w,
		)
		assertTrue(dot > 0.999999f, "getWorldHeadingFix() mismatch after full+mounting+yaw resets: dot=$dot")

		// Verify getWorldAdjustedAccel rotates raw IMU world accel into SteamVR world frame
		val aLocal = Vector3(1.5f, -0.4f, 2.2f)
		val aRawWorld = qRaw1.sandwich(aLocal)
		val aWorld = tracker.resetsHandler.getWorldAdjustedAccel(aRawWorld)
		val aExpected = (L * qRaw1).sandwich(aLocal)
		assertEquals(aExpected.x, aWorld.x, 1e-5f)
		assertEquals(aExpected.y, aWorld.y, 1e-5f)
		assertEquals(aExpected.z, aWorld.z, 1e-5f)
	}

	@Test
	fun testStationaryZeroFalseGreenAndSyntheticRecovery(@TempDir tmpDir: Path) {
		val id = OnlineTrackerPositionEstimator()
		val aZero = DoubleArray(27)
		val rIdent = DoubleArray(81)
		for (i in 0 until 9) {
			rIdent[i * 9 + 0] = 1.0
			rIdent[i * 9 + 4] = 1.0
			rIdent[i * 9 + 8] = 1.0
		}
		// 120 seconds of stationary frames with tiny sensor noise -> MUST yield 0/8 GREEN!
		val dt = 0.02
		var rng = 123456789L
		fun nextNoise(scale: Double): Double {
			rng = (rng * 6364136223846793005L + 1442695040888963407L)
			val u = ((rng ushr 11).toDouble() / (1L shl 53).toDouble()) * 2.0 - 1.0
			return u * scale
		}
		for (step in 0 until 6000) {
			for (k in 0 until 27) aZero[k] = nextNoise(0.03)
			id.stepDirect(dt, aZero, rIdent)
		}
		val snap = id.solveAndCheckGreen(120.0)
		assertEquals(0, snap.nGreen, "Stationary stream MUST produce 0/8 false-green edges")
		assertFalse(snap.allGreen)
		for (e in snap.edges) {
			assertTrue(e.minEig < 1.0, "Stationary minEig should be ~0, got ${e.minEig}")
		}

		// Config persistence roundtrip
		val cfgMgr = IkHeadingConfigManager(tmpDir.resolve("ik_heading_config.yml"))
		val offsets = id.exportOffsetsMap()
		cfgMgr.update {
			it.savedStrapOffsets = LinkedHashMap(offsets)
			it.savedStrapTimestampMs = 42L
		}
		val cfgMgr2 = IkHeadingConfigManager(tmpDir.resolve("ik_heading_config.yml"))
		val loaded = cfgMgr2.load()
		assertEquals(8, loaded.savedStrapOffsets.size)
		assertEquals(42L, loaded.savedStrapTimestampMs)
		assertTrue(id.loadWarmStart(loaded.savedStrapOffsets))
		assertTrue(id.warmStarted)
		id.resetCold()
		assertFalse(id.warmStarted)
		assertEquals(0, id.nGreenEdges())
	}

	@Test
	fun testRealSession105837ClosureAndGreenConvergence() {
		assumeTrue(REAL_SLIMEBIN_105837.exists(), "Local recording not present: ${REAL_SLIMEBIN_105837.path}")

		val slFull = SlimebinTestCache.loadSlice(REAL_SLIMEBIN_105837, 0.0, Double.POSITIVE_INFINITY, stride = 1)
		assertTrue(slFull.t.size > 20000)

		// Load post-mounting-reset frames (resetCounter >= 2)
		val postIdx = slFull.t.indices.filter { slFull.rc[it] >= 2 }
		val n = postIdx.size
		val tList = DoubleArray(n) { slFull.t[postIdx[it]] }
		val rcList = IntArray(n) { slFull.rc[postIdx[it]] }
		val rAdjAll = Array(n) { slFull.rAdjAll[postIdx[it]] }
		val aWorldAll = Array(n) { slFull.aWorldAll[postIdx[it]] }
		val phList = Array(n) {
			val p = slFull.pHmd[postIdx[it]]
			doubleArrayOf(p.x.toDouble(), p.y.toDouble(), p.z.toDouble())
		}

		// Train on first half, validate transport closure drop on disjoint second half!
		val mid = n / 2
		val strap = OnlineTrackerPositionEstimator()
		val tStartCpu = System.nanoTime()
		for (i in 1 until mid) {
			if (rcList[i] != rcList[i - 1]) strap.onYawReset()
			val dt = tList[i] - tList[i - 1]
			strap.stepDirect(dt, aWorldAll[i], rAdjAll[i], phList[i])
		}
		val stepUs = (System.nanoTime() - tStartCpu) / 1000.0 / (mid - 1)
		val midSnap = strap.solveAndCheckGreen(tList[mid - 1] - tList[0])

		// Continue through full session and measure validation closure on second half using first-half solved uHat!
		val uHalf = Array(8) { DoubleArray(6).also { midSnap.edges[it.size - 6] } }
		for (e in 0 until 8) strap.copyEdgeU(e, uHalf[e])

		val sumR0 = DoubleArray(8)
		val sumR1 = DoubleArray(8)
		var valCount = 0
		for (i in mid until n) {
			if (rcList[i] != rcList[i - 1]) strap.onYawReset()
			val dt = tList[i] - tList[i - 1]
			val ok = strap.stepDirect(dt, aWorldAll[i], rAdjAll[i], phList[i])
			if (ok) {
				for (ed in OnlineTrackerPositionEstimator.EDGES) {
					val u = uHalf[ed.index]
					for (row in 0 until 3) {
						val y = strap.aF[ed.child * 3 + row] - strap.aF[ed.parent * 3 + row]
						val pRow = ed.parent * 9 + row * 3
						val cRow = ed.child * 9 + row * 3
						val pred = (strap.kF[pRow] * u[0] + strap.kF[pRow + 1] * u[1] + strap.kF[pRow + 2] * u[2]) -
							(strap.kF[cRow] * u[3] + strap.kF[cRow + 1] * u[4] + strap.kF[cRow + 2] * u[5])
						sumR0[ed.index] += y * y
						val err = y - pred
						sumR1[ed.index] += err * err
					}
				}
				valCount++
			}
		}
		val fullSnap = strap.solveAndCheckGreen(tList[n - 1] - tList[0])
		var meanDrop = 0.0
		for (e in 0 until 8) {
			val r0 = sqrt(sumR0[e] / valCount)
			val r1 = sqrt(sumR1[e] / valCount)
			meanDrop += 100.0 * (1.0 - r1 / r0)
		}
		meanDrop /= 8.0

		println(
			"[OnlineTrackerPositionEstimatorTest] 105837 real replay: mean_closure_drop=${"%.2f".format(meanDrop)}%, " +
				"nGreen=${fullSnap.nGreen}/8, cpu=${"%.3f".format(stepUs)} us/tick",
		)
		assertTrue(meanDrop > 60.0, "Expected >60% transport closure drop on 105837, got $meanDrop%")
		assertEquals(8, fullSnap.nGreen, "Expected all 8/8 edges GREEN by end of 105837, got ${fullSnap.nGreen}/8")
		assertTrue(stepUs < 100.0, "Expected < 100 us/tick CPU, got $stepUs us/tick")

		// Verify yaw reset preserves solved u_hat & GREEN flags!
		val uBefore = strap.exportOffsetsMap()
		strap.onYawReset()
		assertEquals(8, strap.nGreenEdges(), "Yaw reset MUST preserve GREEN edges")
		assertEquals(uBefore["HIP->L_TH"], strap.exportOffsetsMap()["HIP->L_TH"])
	}

	@Test
	fun testVerifyInsteadOfWipeAcrossMountingResetsOnRealCaptures() {
		assumeTrue(
			REAL_SLIMEBIN_105837.exists(),
			"Local recording not present: ${REAL_SLIMEBIN_105837.path}",
		)

		// Load full 105837 post-reset frames (stride=2 for speed, ~100 Hz)
		val sl1058 = Session10HardeningTest.loadSlimebinSlice(REAL_SLIMEBIN_105837, 0.0, 9999.0, stride = 2)
		val postIdx = sl1058.t.indices.filter { sl1058.rc[it] >= 2 }
		assertTrue(postIdx.size > 5000)

		// 1. Cold learn on 105837 to obtain converged true offsets
		val cold = OnlineTrackerPositionEstimator()
		applyNikkiPriors(cold)
		cold.onMountingOrFullReset()
		val p3 = DoubleArray(3)
		for (k in 1 until postIdx.size) {
			val i = postIdx[k]
			val ip = postIdx[k - 1]
			if (sl1058.rc[i] != sl1058.rc[ip]) cold.onYawReset()
			val dt = (sl1058.t[i] - sl1058.t[ip]).coerceIn(1e-4, 0.10)
			p3[0] = sl1058.pHmd[i].x.toDouble()
			p3[1] = sl1058.pHmd[i].y.toDouble()
			p3[2] = sl1058.pHmd[i].z.toDouble()
			cold.stepDirect(dt, sl1058.aWorldAll[i], sl1058.rAdjAll[i], p3)
		}
		assertEquals(8, cold.nGreenEdges(), "Baseline cold learn on 105837 must converge 8/8 GREEN")
		val trueOffsets = cold.exportOffsetsMap()
		if (cached105837TrueOffsets == null) cached105837TrueOffsets = trueOffsets

		// 2. Unchanged straps across mounting reset (cold-converged -> mounting reset -> zero nominal jump!)
		cold.onMountingOrFullReset()
		assertEquals(8, cold.nGreenEdges(), "Mounting reset on converged edges must keep 8/8 GREEN immediately (no nominal flash)")
		assertTrue(cold.anyActiveEdgeVerifying(), "Trusted edges must enter verification mode after mounting reset")
		assertFalse(cold.isLockedGreen(), "Must not short-circuit isLockedGreen while edges are verifying")

		var droppedDuringUnchanged = false
		for (k in 1 until postIdx.size) {
			val i = postIdx[k]
			val ip = postIdx[k - 1]
			if (sl1058.rc[i] != sl1058.rc[ip]) cold.onYawReset()
			val dt = (sl1058.t[i] - sl1058.t[ip]).coerceIn(1e-4, 0.10)
			p3[0] = sl1058.pHmd[i].x.toDouble()
			p3[1] = sl1058.pHmd[i].y.toDouble()
			p3[2] = sl1058.pHmd[i].z.toDouble()
			cold.stepDirect(dt, sl1058.aWorldAll[i], sl1058.rAdjAll[i], p3)
			if (cold.nGreenEdges() < 8) droppedDuringUnchanged = true
		}
		val unchangedRms = (0 until 8).map { cold.getLastVerifyRelRms(it) }
		val unchangedDuCm = (0 until 8).map { cold.getLastVerifyDuM(it) * 100.0 }
		println(
			"[VerifyTest 105837 UNCHANGED] relRms=${unchangedRms.map { "%.3f".format(it) }}, " +
				"duCm=${unchangedDuCm.map { "%.1f".format(it) }}, " +
				"nGreen=${cold.nGreenEdges()}/8, anyVerifying=${cold.anyActiveEdgeVerifying()}, locked=${cold.isLockedGreen()}",
		)
		assertFalse(droppedDuringUnchanged, "No edge may drop GREEN during unchanged replay")
		assertEquals(8, cold.nGreenEdges())
		assertFalse(cold.anyActiveEdgeVerifying(), "All 8 edges should finish verifying on 105837")
		assertTrue(cold.isLockedGreen(), "All 8 verified unchanged edges must lock GREEN")
		assertEquals(trueOffsets["L_TH->L_SH"], cold.exportOffsetsMap()["L_TH->L_SH"], "Verified u_hat must stay identical")

		// 3. One strap moved (15 cm along shin Y on E4 L_TH->L_SH) -> ONLY E4 drops & re-learns!
		val movedY = OnlineTrackerPositionEstimator()
		applyNikkiPriors(movedY)
		val nomMap = movedY.exportOffsetsMap()
		val shiftedOffsets = LinkedHashMap(trueOffsets)
		val origE4 = trueOffsets["L_TH->L_SH"]!!
		val nomE4 = nomMap["L_TH->L_SH"]!!
		val ySign = if (origE4[4] >= nomE4[4]) -1.0 else 1.0
		shiftedOffsets["L_TH->L_SH"] = listOf(origE4[0], origE4[1], origE4[2], origE4[3], origE4[4] + ySign * 0.15, origE4[5])
		assertTrue(movedY.loadWarmStart(shiftedOffsets), "loadWarmStart(shiftedOffsets) must succeed")
		movedY.onMountingOrFullReset()
		assertEquals(8, movedY.nGreenEdges(), "Warm-start mounting reset starts at 8/8 GREEN pending verification")
		var e4Dropped = false
		var otherDropped = false
		for (k in 1 until postIdx.size) {
			val i = postIdx[k]
			val ip = postIdx[k - 1]
			if (sl1058.rc[i] != sl1058.rc[ip]) movedY.onYawReset()
			val dt = (sl1058.t[i] - sl1058.t[ip]).coerceIn(1e-4, 0.10)
			p3[0] = sl1058.pHmd[i].x.toDouble()
			p3[1] = sl1058.pHmd[i].y.toDouble()
			p3[2] = sl1058.pHmd[i].z.toDouble()
			movedY.stepDirect(dt, sl1058.aWorldAll[i], sl1058.rAdjAll[i], p3)
			if (!movedY.isEdgeGreen(4)) e4Dropped = true
			for (e in 0 until 8) {
				if (e != 4 && !movedY.isEdgeGreen(e)) otherDropped = true
			}
		}
		val movedYRms = (0 until 8).map { movedY.getLastVerifyRelRms(it) }
		val movedYDuCm = (0 until 8).map { movedY.getLastVerifyDuM(it) * 100.0 }
		val relearnedE4 = movedY.exportOffsetsMap()["L_TH->L_SH"]!!
		val errAfterCm = sqrt(
			(relearnedE4[3] - origE4[3]) *
				(relearnedE4[3] - origE4[3]) +
				(relearnedE4[4] - origE4[4]) *
				(relearnedE4[4] - origE4[4]) +
				(relearnedE4[5] - origE4[5]) *
				(relearnedE4[5] - origE4[5]),
		) *
			100.0
		println(
			"[VerifyTest 105837 MOVED_E4_15cmY] relRms=${movedYRms.map { "%.3f".format(it) }}, " +
				"duCm=${movedYDuCm.map { "%.1f".format(it) }}, " +
				"e4Dropped=$e4Dropped, otherDropped=$otherDropped, relearnErrCm=${"%.2f".format(errAfterCm)} cm, nGreen=${movedY.nGreenEdges()}/8",
		)
		assertTrue(e4Dropped, "Moved E4 (15 cm Y) MUST fail verification and drop out of GREEN")
		assertFalse(otherDropped, "Unchanged 7 edges MUST stay GREEN while E4 re-learns")
		assertTrue(errAfterCm < 3.0, "Re-learned E4 shin offset should converge within 3 cm of true offset, got $errAfterCm cm")

		// 4. One strap flipped Z (12 cm Z shift on E4 L_TH->L_SH) -> ONLY E4 drops & re-learns!
		val movedZ = OnlineTrackerPositionEstimator()
		applyNikkiPriors(movedZ)
		val flippedZOffsets = LinkedHashMap(trueOffsets)
		val zSign = if (origE4[5] >= 0.0) -1.0 else 1.0
		flippedZOffsets["L_TH->L_SH"] = listOf(origE4[0], origE4[1], origE4[2], origE4[3], origE4[4], origE4[5] + zSign * 0.12)
		assertTrue(movedZ.loadWarmStart(flippedZOffsets))
		movedZ.onMountingOrFullReset()
		var e4DroppedZ = false
		var otherDroppedZ = false
		for (k in 1 until postIdx.size) {
			val i = postIdx[k]
			val ip = postIdx[k - 1]
			if (sl1058.rc[i] != sl1058.rc[ip]) movedZ.onYawReset()
			val dt = (sl1058.t[i] - sl1058.t[ip]).coerceIn(1e-4, 0.10)
			p3[0] = sl1058.pHmd[i].x.toDouble()
			p3[1] = sl1058.pHmd[i].y.toDouble()
			p3[2] = sl1058.pHmd[i].z.toDouble()
			movedZ.stepDirect(dt, sl1058.aWorldAll[i], sl1058.rAdjAll[i], p3)
			if (!movedZ.isEdgeGreen(4)) e4DroppedZ = true
			for (e in 0 until 8) {
				if (e != 4 && !movedZ.isEdgeGreen(e)) otherDroppedZ = true
			}
		}
		val movedZRms = (0 until 8).map { movedZ.getLastVerifyRelRms(it) }
		val movedZDuCm = (0 until 8).map { movedZ.getLastVerifyDuM(it) * 100.0 }
		println(
			"[VerifyTest 105837 MOVED_E4_12cmZ] relRms=${movedZRms.map { "%.3f".format(it) }}, " +
				"duCm=${movedZDuCm.map { "%.1f".format(it) }}, " +
				"e4Dropped=$e4DroppedZ, otherDropped=$otherDroppedZ, nGreen=${movedZ.nGreenEdges()}/8",
		)
		assertTrue(e4DroppedZ, "Moved E4 (flipped Z) MUST fail verification and drop out of GREEN")
		assertFalse(otherDroppedZ, "Unchanged 7 edges MUST stay GREEN on flipped-Z E4")

		// 5. Real 025130 Seg 1+2 (with chest hand-pokes & thigh wiggles!) -> Cauchy-4 protects verification!
		if (REAL_SLIMEBIN_025130.exists()) {
			val slPoke = Session10HardeningTest.loadSlimebinSlice(REAL_SLIMEBIN_025130, 0.0, 780.0, stride = 3)
			// Learn clean Seg 0 offsets (rc == 0)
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
			val clean0251 = seg0.exportOffsetsMap()

			val pokeVerify = OnlineTrackerPositionEstimator()
			applyNikkiPriors(pokeVerify)
			assertTrue(pokeVerify.loadWarmStart(clean0251))
			pokeVerify.onMountingOrFullReset()
			var prevRc = -1
			for (i in 1 until slPoke.t.size) {
				val rc = slPoke.rc[i]
				if (rc !in 1..2) continue
				if (prevRc >= 0 && rc != prevRc) pokeVerify.onYawReset()
				prevRc = rc
				val dt = (slPoke.t[i] - slPoke.t[i - 1]).coerceIn(1e-4, 0.10)
				p3[0] = slPoke.pHmd[i].x.toDouble()
				p3[1] = slPoke.pHmd[i].y.toDouble()
				p3[2] = slPoke.pHmd[i].z.toDouble()
				pokeVerify.stepDirectGuarded(dt, slPoke.aWorldAll[i], slPoke.rAdjAll[i], p3, slPoke.qHmd[i])
			}
			val pokeRms = (0 until 8).map { pokeVerify.getLastVerifyRelRms(it) }
			val pokeDuCm = (0 until 8).map { pokeVerify.getLastVerifyDuM(it) * 100.0 }
			println(
				"[VerifyTest 025130 POKES] relRms=${pokeRms.map { if (it.isNaN()) "NaN" else "%.3f".format(it) }}, " +
					"duCm=${pokeDuCm.map { if (it.isNaN()) "NaN" else "%.1f".format(it) }}, " +
					"nGreen=${pokeVerify.nGreenEdges()}/8, verifying=${(0 until 8).map { pokeVerify.isEdgeVerifying(it) }}",
			)
			assertEquals(8, pokeVerify.nGreenEdges(), "Hand-pokes during 025130 Seg 1+2 must NOT falsely drop any unchanged edge!")
			assertTrue(pokeVerify.lastSnapshot.suspectedSlipEdges.isEmpty(), "025130 hand-pokes must produce 0 false suspectedSlipEdges")
		}

		// 5b. Per-edge trust clear: failed E4 verification stays untrusted across a 2nd onMountingOrFullReset()!
		val nonRetrust = OnlineTrackerPositionEstimator()
		applyNikkiPriors(nonRetrust)
		assertTrue(nonRetrust.loadWarmStart(shiftedOffsets))
		nonRetrust.onMountingOrFullReset()
		var failedIdx = -1
		for (k in 1 until postIdx.size) {
			val i = postIdx[k]
			val ip = postIdx[k - 1]
			if (sl1058.rc[i] != sl1058.rc[ip]) nonRetrust.onYawReset()
			val dt = (sl1058.t[i] - sl1058.t[ip]).coerceIn(1e-4, 0.10)
			p3[0] = sl1058.pHmd[i].x.toDouble()
			p3[1] = sl1058.pHmd[i].y.toDouble()
			p3[2] = sl1058.pHmd[i].z.toDouble()
			nonRetrust.stepDirect(dt, sl1058.aWorldAll[i], sl1058.rAdjAll[i], p3)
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
		nonRetrust.onMountingOrFullReset()
		assertFalse(nonRetrust.isEdgeGreen(4), "Failed edge E4 must NOT be re-trusted on a 2nd mounting reset!")
		assertEquals(7, nonRetrust.nGreenEdges(), "Unchanged 7 edges must remain trusted on 2nd mounting reset")

		// 6. Real 031027 unchanged check (converged Seg 0 -> mounting reset -> Seg 0 replay stays 8/8 GREEN)
		if (REAL_SLIMEBIN_031027.exists()) {
			val sl0310 = Session10HardeningTest.loadSlimebinSlice(REAL_SLIMEBIN_031027, 0.0, 260.0, stride = 3)
			val id0310 = OnlineTrackerPositionEstimator()
			applyNikkiPriors(id0310)
			id0310.onMountingOrFullReset()
			for (i in 1 until sl0310.t.size) {
				if (sl0310.rc[i] != sl0310.rc[i - 1]) id0310.onYawReset()
				val dt = (sl0310.t[i] - sl0310.t[i - 1]).coerceIn(1e-4, 0.10)
				p3[0] = sl0310.pHmd[i].x.toDouble()
				p3[1] = sl0310.pHmd[i].y.toDouble()
				p3[2] = sl0310.pHmd[i].z.toDouble()
				id0310.stepDirectGuarded(dt, sl0310.aWorldAll[i], sl0310.rAdjAll[i], p3, sl0310.qHmd[i])
			}
			val greenBefore = id0310.nGreenEdges()
			id0310.onMountingOrFullReset()
			assertEquals(greenBefore, id0310.nGreenEdges(), "Mounting reset on 031027 must preserve all previously GREEN edges")
			for (i in 1 until sl0310.t.size) {
				if (sl0310.rc[i] != sl0310.rc[i - 1]) id0310.onYawReset()
				val dt = (sl0310.t[i] - sl0310.t[i - 1]).coerceIn(1e-4, 0.10)
				p3[0] = sl0310.pHmd[i].x.toDouble()
				p3[1] = sl0310.pHmd[i].y.toDouble()
				p3[2] = sl0310.pHmd[i].z.toDouble()
				id0310.stepDirectGuarded(dt, sl0310.aWorldAll[i], sl0310.rAdjAll[i], p3, sl0310.qHmd[i])
			}
			val r0310 = (0 until 8).map { id0310.getLastVerifyRelRms(it) }
			val d0310 = (0 until 8).map { id0310.getLastVerifyDuM(it) * 100.0 }
			println(
				"[VerifyTest 031027 UNCHANGED] greenBefore=$greenBefore, greenAfter=${id0310.nGreenEdges()}/8, " +
					"relRms=${r0310.map { if (it.isNaN()) "NaN" else "%.3f".format(it) }}, " +
					"duCm=${d0310.map { if (it.isNaN()) "NaN" else "%.1f".format(it) }}",
			)
			assertTrue(id0310.nGreenEdges() >= greenBefore, "Unchanged 031027 must not lose GREEN edges on verification")
		}

		// 6. resetCold() clears all verification & GREEN state and restores nominal priors
		cold.resetCold()
		assertFalse(cold.warmStarted)
		assertEquals(0, cold.nGreenEdges())
		assertFalse(cold.anyActiveEdgeVerifying())
		assertFalse(cold.isLockedGreen())
		val nom = OnlineTrackerPositionEstimator().also { applyNikkiPriors(it) }.exportOffsetsMap()
		assertEquals(nom["L_TH->L_SH"], cold.exportOffsetsMap()["L_TH->L_SH"], "resetCold() must restore nominal priors")
	}

	@Test
	fun testSimultaneousE8LearnsIn9TWithoutBreaking8KeyContract() {
		org.junit.jupiter.api.Assumptions.assumeTrue(
			REAL_SLIMEBIN_105837.exists(),
			"Local recording not present: ${REAL_SLIMEBIN_105837.path}",
		)
		val sl1058 = Session10HardeningTest.loadSlimebinSlice(REAL_SLIMEBIN_105837, 0.0, 9999.0, stride = 2)
		val postIdx = sl1058.t.indices.filter { sl1058.rc[it] >= 2 }
		val strap = OnlineTrackerPositionEstimator()
		strap.setNominalPriors(
			upperChestLen = 0.19991,
			chestLen = 0.19991,
			waistLen = 0.18464,
			hipLen = 0.041122817,
			upperLegLen = 0.41781,
			lowerLegLen = 0.50828,
			upperArmLen = 0.31701,
			hipsWidth = 0.26,
			shouldersWidth = 0.35,
		)
		strap.onMountingOrFullReset()
		val p3 = DoubleArray(3)
		for (k in 1 until postIdx.size) {
			val i = postIdx[k]
			val ip = postIdx[k - 1]
			if (sl1058.rc[i] != sl1058.rc[ip]) strap.onYawReset()
			val dt = (sl1058.t[i] - sl1058.t[ip]).coerceIn(1e-4, 0.10)
			p3[0] = sl1058.pHmd[i].x.toDouble()
			p3[1] = sl1058.pHmd[i].y.toDouble()
			p3[2] = sl1058.pHmd[i].z.toDouble()
			strap.stepDirect(dt, sl1058.aWorldAll[i], sl1058.rAdjAll[i], p3)
		}
		val snap = strap.solveAndCheckGreen(sl1058.t[postIdx.last()] - sl1058.t[postIdx.first()])
		assertEquals(8, strap.activeEdgeCount(), "9T activeEdgeCount must stay 8")
		assertEquals(8, strap.nGreenEdges(), "9T nGreenEdges must reach 8/8")
		assertEquals(8, snap.edges.size, "9T snapshot must report 8 active edges")
		assertEquals(8, strap.exportOffsetsMap().size, "9T YAML map must stay 8-key backward-compatible")
		assertTrue(strap.isEdgeSolved(8), "Direct HIP->CHEST (E8) must be solved simultaneously in 9T")
		assertTrue(strap.isEdgeGreen(8), "Direct HIP->CHEST (E8) should converge GREEN concurrently in 9T")
	}

	@Test
	fun testYawInvariantSlipMonitorAndRelearnUnder45DegDriftAndReal234658() {
		org.junit.jupiter.api.Assumptions.assumeTrue(
			REAL_SLIMEBIN_105837.exists(),
			"Local recording not present: ${REAL_SLIMEBIN_105837.path}",
		)

		fun applyNikkiPriors(id: OnlineTrackerPositionEstimator) {
			id.setNominalPriors(
				upperChestLen = 0.19991,
				chestLen = 0.19991,
				waistLen = 0.18464,
				hipLen = 0.041122817,
				upperLegLen = 0.41781,
				lowerLegLen = 0.50828,
				upperArmLen = 0.31701,
				hipsWidth = 0.26,
				shouldersWidth = 0.35,
			)
		}

		fun rotateWorldYawInto(
			srcA: DoubleArray,
			srcR: DoubleArray,
			dstA: DoubleArray,
			dstR: DoubleArray,
			yawByTrackerRad: DoubleArray,
		) {
			for (j in 0 until 9) {
				val th = yawByTrackerRad[j]
				val c = cos(th)
				val s = sin(th)
				val ao = j * 3
				val ax = srcA[ao + 0]
				val az = srcA[ao + 2]
				dstA[ao + 0] = c * ax + s * az
				dstA[ao + 1] = srcA[ao + 1]
				dstA[ao + 2] = -s * ax + c * az
				val ro = j * 9
				for (col in 0 until 3) {
					val r0 = srcR[ro + col]
					val r2 = srcR[ro + 6 + col]
					dstR[ro + col] = c * r0 + s * r2
					dstR[ro + 3 + col] = srcR[ro + 3 + col]
					dstR[ro + 6 + col] = -s * r0 + c * r2
				}
			}
		}

		val sl1058 = Session10HardeningTest.loadSlimebinSlice(REAL_SLIMEBIN_105837, 0.0, 9999.0, stride = 2)
		val postIdx = sl1058.t.indices.filter { sl1058.rc[it] >= 2 }
		assertTrue(postIdx.size > 5000)

		val p3 = DoubleArray(3)
		val trueOffsets = getOrLearn105837TrueOffsets()
		val origE4 = trueOffsets["L_TH->L_SH"]!!

		// 1. Unchanged straps under continuous +/-45 deg parent-child yaw drift (CHEST +45, L_SH -45):
		//    must verify 8/8 GREEN, lock GREEN, emit 0 false slips, and drop 0 edges!
		val aBuf = DoubleArray(27)
		val rBuf = DoubleArray(81)
		val yawRad = DoubleArray(9)
		val unchangedDrift = OnlineTrackerPositionEstimator()
		applyNikkiPriors(unchangedDrift)
		assertTrue(unchangedDrift.loadWarmStart(trueOffsets))
		unchangedDrift.onMountingOrFullReset()
		var droppedUnderDrift = false
		for (pass in 0 until 2) {
			if (pass > 0) unchangedDrift.onYawReset()
			for (k in 1 until postIdx.size) {
				val i = postIdx[k]
				val ip = postIdx[k - 1]
				if (sl1058.rc[i] != sl1058.rc[ip]) unchangedDrift.onYawReset()
				val frac = (pass * postIdx.size + k).toDouble() / (2.0 * postIdx.size)
				yawRad[2] = Math.toRadians(45.0 * frac) // CHEST drifts to +45 deg vs WAIST/HIP
				yawRad[5] = Math.toRadians(-45.0 * frac) // L_SH drifts to -45 deg vs L_TH
				rotateWorldYawInto(sl1058.aWorldAll[i], sl1058.rAdjAll[i], aBuf, rBuf, yawRad)
				val dt = (sl1058.t[i] - sl1058.t[ip]).coerceIn(1e-4, 0.10)
				p3[0] = sl1058.pHmd[i].x.toDouble()
				p3[1] = sl1058.pHmd[i].y.toDouble()
				p3[2] = sl1058.pHmd[i].z.toDouble()
				unchangedDrift.stepDirect(dt, aBuf, rBuf, p3)
				if (unchangedDrift.nGreenEdges() < 8) droppedUnderDrift = true
			}
		}
		assertFalse(droppedUnderDrift, "45 deg continuous parent-child drift must cause 0 drops on unchanged straps")
		assertEquals(8, unchangedDrift.nGreenEdges())
		assertTrue(unchangedDrift.isLockedGreen(), "Unchanged straps under 45 deg drift must lock 8/8 GREEN")
		assertTrue(unchangedDrift.lastSnapshot.suspectedSlipEdges.isEmpty(), "45 deg drift must produce 0 false slips")

		// 2. Physical 15 cm Y & 12 cm Z slip on E4 STILL caught and re-learned < 2.0 cm even under continuous 45 deg drift!
		val nomE4 = OnlineTrackerPositionEstimator().also { applyNikkiPriors(it) }.exportOffsetsMap()["L_TH->L_SH"]!!
		val ySign = if (origE4[4] >= nomE4[4]) -1.0 else 1.0
		for ((shiftLabel, dY, dZ) in listOf(Triple("15cmY", ySign * 0.15, 0.0), Triple("12cmZ", 0.0, 0.12))) {
			val shifted = LinkedHashMap(trueOffsets)
			shifted["L_TH->L_SH"] = listOf(origE4[0], origE4[1], origE4[2], origE4[3], origE4[4] + dY, origE4[5] + dZ)
			val slipped = OnlineTrackerPositionEstimator()
			applyNikkiPriors(slipped)
			assertTrue(slipped.loadWarmStart(shifted))
			slipped.onMountingOrFullReset()
			var e4Dropped = false
			var otherDropped = false
			for (pass in 0 until 2) {
				if (pass > 0) slipped.onYawReset()
				for (k in 1 until postIdx.size) {
					val i = postIdx[k]
					val ip = postIdx[k - 1]
					if (sl1058.rc[i] != sl1058.rc[ip]) slipped.onYawReset()
					val frac = (pass * postIdx.size + k).toDouble() / (2.0 * postIdx.size)
					yawRad[2] = Math.toRadians(45.0 * frac)
					yawRad[5] = Math.toRadians(-45.0 * frac)
					rotateWorldYawInto(sl1058.aWorldAll[i], sl1058.rAdjAll[i], aBuf, rBuf, yawRad)
					val dt = (sl1058.t[i] - sl1058.t[ip]).coerceIn(1e-4, 0.10)
					p3[0] = sl1058.pHmd[i].x.toDouble()
					p3[1] = sl1058.pHmd[i].y.toDouble()
					p3[2] = sl1058.pHmd[i].z.toDouble()
					slipped.stepDirect(dt, aBuf, rBuf, p3)
					if (!slipped.isEdgeGreen(4)) e4Dropped = true
					for (e in 0 until 8) if (e != 4 && !slipped.isEdgeGreen(e)) otherDropped = true
				}
			}
			val relearned = slipped.exportOffsetsMap()["L_TH->L_SH"]!!
			val errCm = sqrt(
				(relearned[3] - origE4[3]) *
					(relearned[3] - origE4[3]) +
					(relearned[4] - origE4[4]) *
					(relearned[4] - origE4[4]) +
					(relearned[5] - origE4[5]) *
					(relearned[5] - origE4[5]),
			) *
				100.0
			println("[YawDrift45Deg $shiftLabel] e4Dropped=$e4Dropped otherDropped=$otherDropped relearnErrCm=${"%.2f".format(errCm)} nGreen=${slipped.nGreenEdges()}")
			assertTrue(e4Dropped, "Real $shiftLabel slip under 45 deg drift must still drop E4")
			assertFalse(otherDropped, "Real $shiftLabel slip under 45 deg drift must NOT drop other edges")
			assertEquals(8, slipped.nGreenEdges())
			assertTrue(errCm < 2.0, "Re-learned E4 under 45 deg drift error too large: $errCm cm")
		}

		// 3. Mid-session locked-GREEN 15 cm Y slip on E4 while L_SH drifts -45 deg -> post-GREEN slip monitor catches & re-learns < 2.0 cm!
		val postSlip = OnlineTrackerPositionEstimator()
		applyNikkiPriors(postSlip)
		assertTrue(postSlip.loadWarmStart(trueOffsets))
		postSlip.onMountingOrFullReset()
		for (k in 1 until postIdx.size) {
			val i = postIdx[k]
			val ip = postIdx[k - 1]
			if (sl1058.rc[i] != sl1058.rc[ip]) postSlip.onYawReset()
			val dt = (sl1058.t[i] - sl1058.t[ip]).coerceIn(1e-4, 0.10)
			p3[0] = sl1058.pHmd[i].x.toDouble()
			p3[1] = sl1058.pHmd[i].y.toDouble()
			p3[2] = sl1058.pHmd[i].z.toDouble()
			postSlip.stepDirect(dt, sl1058.aWorldAll[i], sl1058.rAdjAll[i], p3)
		}
		assertTrue(postSlip.isLockedGreen())
		val uHatFld = OnlineTrackerPositionEstimator::class.java.getDeclaredField("uHat").apply { isAccessible = true }

		@Suppress("UNCHECKED_CAST")
		(uHatFld.get(postSlip) as Array<DoubleArray>)[4][4] = origE4[4] + ySign * 0.15
		var sawSlipUnderDrift = false
		var otherDroppedPostSlip = false
		for (pass in 0 until 2) {
			postSlip.onYawReset()
			for (k in 1 until postIdx.size) {
				val i = postIdx[k]
				val ip = postIdx[k - 1]
				if (sl1058.rc[i] != sl1058.rc[ip]) postSlip.onYawReset()
				val frac = (pass * postIdx.size + k).toDouble() / (2.0 * postIdx.size)
				yawRad[2] = Math.toRadians(45.0 * frac)
				yawRad[5] = Math.toRadians(-45.0 * frac)
				rotateWorldYawInto(sl1058.aWorldAll[i], sl1058.rAdjAll[i], aBuf, rBuf, yawRad)
				val dt = (sl1058.t[i] - sl1058.t[ip]).coerceIn(1e-4, 0.10)
				p3[0] = sl1058.pHmd[i].x.toDouble()
				p3[1] = sl1058.pHmd[i].y.toDouble()
				p3[2] = sl1058.pHmd[i].z.toDouble()
				postSlip.stepDirect(dt, aBuf, rBuf, p3)
				if (postSlip.isEdgeSuspectedSlip(4) && postSlip.lastSnapshot.suspectedSlipEdges.contains("L_TH->L_SH")) {
					sawSlipUnderDrift = true
				}
				for (e in 0 until 8) if (e != 4 && !postSlip.isEdgeGreen(e)) otherDroppedPostSlip = true
			}
		}
		assertTrue(sawSlipUnderDrift, "Post-GREEN slip monitor must detect real 15 cm E4 slip under 45 deg drift")
		assertFalse(otherDroppedPostSlip, "Post-GREEN slip monitor must isolate E4 cleanly")
		val relearnedPost = postSlip.exportOffsetsMap()["L_TH->L_SH"]!!
		val errPostCm = sqrt(
			(relearnedPost[3] - origE4[3]) *
				(relearnedPost[3] - origE4[3]) +
				(relearnedPost[4] - origE4[4]) *
				(relearnedPost[4] - origE4[4]) +
				(relearnedPost[5] - origE4[5]) *
				(relearnedPost[5] - origE4[5]),
		) *
			100.0
		assertTrue(errPostCm < 3.0, "Re-learned E4 after post-GREEN slip detection must converge within 3 cm, got $errPostCm cm")

		// 4. Real 234658 session (32-49 deg real WAIST->CHEST & L_TH->L_SH drift): 0 false slips across entire capture!
		if (REAL_SLIMEBIN_234658.exists()) {
			val sl2346 = Session10HardeningTest.loadSlimebinSlice(REAL_SLIMEBIN_234658, 0.0, 243.4, stride = 2)
			val off2346 = mapOf(
				"HIP->WAIST" to listOf(-0.00857, 0.02681, -0.02376, -0.01825, -0.04801, -0.02068),
				"WAIST->CHEST" to listOf(0.01576, 0.12602, -0.07812, 0.01468, -0.15487, 0.14145),
				"HIP->L_TH" to listOf(-0.11773, -0.08071, -0.14488, -0.01069, 0.31000, 0.04810),
				"HIP->R_TH" to listOf(0.10016, -0.07088, -0.12881, 0.02007, 0.31096, 0.05408),
				"L_TH->L_SH" to listOf(0.02177, -0.06189, 0.04769, -0.01302, 0.33962, -0.06012),
				"R_TH->R_SH" to listOf(0.02781, -0.09966, 0.08094, 0.02158, 0.35387, -0.04931),
				"CH->L_UA" to listOf(-0.17082, 0.05034, 0.17556, 0.05151, 0.14989, -0.03572),
				"CH->R_UA" to listOf(0.16334, 0.07210, 0.20207, -0.07076, 0.13379, -0.00787),
			)
			val live2346 = OnlineTrackerPositionEstimator()
			live2346.setNominalPriors(
				0.15998197, 0.15998197, 0.27145377, 0.041122817,
				0.4125828, 0.5366389, 0.32161933, 0.26928765, 0.35,
			)
			assertTrue(live2346.loadWarmStart(off2346))
			live2346.onMountingOrFullReset()
			val greenBefore = live2346.nGreenEdges()
			var dropped2346 = false
			var anySlip2346 = false
			for (k in 1 until sl2346.t.size) {
				val dt = (sl2346.t[k] - sl2346.t[k - 1]).coerceIn(1e-4, 0.10)
				p3[0] = sl2346.pHmd[k].x.toDouble()
				p3[1] = sl2346.pHmd[k].y.toDouble()
				p3[2] = sl2346.pHmd[k].z.toDouble()
				live2346.stepDirectGuarded(dt, sl2346.aWorldAll[k], sl2346.rAdjAll[k], p3, sl2346.qHmd[k])
				if (live2346.nGreenEdges() < greenBefore) dropped2346 = true
				if (live2346.lastSnapshot.suspectedSlipEdges.isNotEmpty()) anySlip2346 = true
			}
			assertEquals(8, live2346.nGreenEdges(), "Real 234658 replay must finish 8/8 GREEN")
			assertFalse(dropped2346, "Real 234658 replay under 32-49 deg drift must drop 0 edges")
			assertFalse(anySlip2346, "Real 234658 replay under 32-49 deg drift must emit 0 false slips")
		}
	}

	@Test
	fun testStalePacketsGateSvf4AndComWithoutCorruptionAndRecoverCleanly() {
		fun fillTrajectory(
			t: Double,
			aOut: DoubleArray,
			rOut: DoubleArray,
			pHmdOut: DoubleArray,
		) {
			aOut.fill(0.0)
			for (j in 0 until 9) {
				val phase = 0.25 * j
				val yaw = 0.55 * sin(2.4 * t + phase)
				val pitch = 0.20 * cos(1.7 * t + phase)
				val q = EulerAngles(EulerOrder.YZX, pitch.toFloat(), yaw.toFloat(), 0f).toQuaternion().unit()
				IkMath.quatToMat3(q, rOut, j * 9)
				aOut[j * 3 + 0] = 1.8 * sin(4.2 * t + phase)
				aOut[j * 3 + 1] = 0.6 * cos(3.1 * t + phase)
				aOut[j * 3 + 2] = 1.4 * cos(3.7 * t + phase)
			}
			pHmdOut[0] = 0.12 * sin(2.5 * t)
			pHmdOut[1] = 1.68 + 0.04 * sin(3.0 * t)
			pHmdOut[2] = 0.10 * cos(2.1 * t)
		}

		fun readDoubleArrayField(obj: OnlineTrackerPositionEstimator, name: String): DoubleArray {
			val f = OnlineTrackerPositionEstimator::class.java.getDeclaredField(name).apply { isAccessible = true }
			return (f.get(obj) as DoubleArray).copyOf()
		}

		fun assertExactArray(expected: DoubleArray, actual: DoubleArray, label: String) {
			assertEquals(expected.size, actual.size, "$label size mismatch")
			for (i in expected.indices) {
				assertEquals(expected[i], actual[i], 0.0, "$label[$i] mutated by stale packet")
			}
		}

		val dt = 0.02
		val est = OnlineTrackerPositionEstimator()
		val ref = OnlineTrackerPositionEstimator()
		val a = DoubleArray(27)
		val r = DoubleArray(81)
		val p = DoubleArray(3)
		val aBogus = DoubleArray(27) { 28.0 }
		val rBogus = DoubleArray(81)
		val qBogus = EulerAngles(EulerOrder.YZX, 1.1f, -2.2f, 0.7f).toQuaternion().unit()
		for (j in 0 until 9) IkMath.quatToMat3(qBogus, rBogus, j * 9)
		val pBogus = doubleArrayOf(9.0, 0.2, -9.0)

		// 1. Warm up both SVF4 (1.5 s) and CoM (2.0 s) on fresh trajectory
		var stepIdx = 0
		while (stepIdx < 125) { // 2.50 s
			val t = stepIdx * dt
			fillTrajectory(t, a, r, p)
			est.stepDirect(dt, a, r, p)
			ref.stepDirect(dt, a, r, p)
			stepIdx++
		}
		assertTrue(est.svfValid, "SVF4 must be valid after 2.5 s fresh warmup")
		assertTrue(est.comValid, "CoM must be valid after 2.5 s fresh warmup")

		// Snapshot internal SVF4 + CoM filter states and public outputs
		val snapY1 = readDoubleArrayField(est, "y1")
		val snapY2 = readDoubleArrayField(est, "y2")
		val snapY3 = readDoubleArrayField(est, "y3")
		val snapY4 = readDoubleArrayField(est, "y4")
		val snapPy1 = readDoubleArrayField(est, "py1")
		val snapPy2 = readDoubleArrayField(est, "py2")
		val snapPy4 = readDoubleArrayField(est, "py4")
		val snapComY1 = readDoubleArrayField(est, "comY1")
		val snapComY4 = readDoubleArrayField(est, "comY4")
		val snapComHp1 = readDoubleArrayField(est, "comHp1")
		val snapComHp2 = readDoubleArrayField(est, "comHp2")
		val snapAf = est.aF.copyOf()
		val snapKf = est.kF.copyOf()
		val snapAhf = est.ahF.copyOf()
		val snapACom = est.aComCh.copyOf()
		val snapAhCom = est.ahCom.copyOf()
		val snapKCom = est.kComCh.copyOf()
		val snapUpdates = est.nUpdates
		val snapTAccum = est.tAccumS

		fun readGramEdge(obj: OnlineTrackerPositionEstimator, edgeIdx: Int): DoubleArray {
			val f = OnlineTrackerPositionEstimator::class.java.getDeclaredField("gram").apply { isAccessible = true }
			@Suppress("UNCHECKED_CAST")
			return ((f.get(obj) as Array<DoubleArray>)[edgeIdx]).copyOf()
		}

		fun assertExactSlice(expected: DoubleArray, actual: DoubleArray, start: Int, len: Int, label: String) {
			for (i in start until start + len) {
				assertEquals(expected[i], actual[i], 0.0, "$label[$i] mutated by stale slot packet")
			}
		}

		// 2a. Rig-wide stale barrier for active online core IMUs: a single stale active core tracker
		//     (CHEST slot 2, ageMs=95 > 80 ms rate-adaptive 50 Hz ceiling) for 2 frames (40 ms <= MAX_DT_S) must hold ALL internal
		//     SVF4 + CoM states and Gram edges bit-identically untouched (matching b6df2f9d1 phase parity)!
		val snapGramE1 = readGramEdge(est, 1) // WAIST->CHEST (touches slot 2)
		val snapGramE6 = readGramEdge(est, 6) // CHEST->L_UA (touches slot 2)
		val snapGramE7 = readGramEdge(est, 7) // CHEST->R_UA (touches slot 2)
		val snapGramE8 = readGramEdge(est, 8) // HIP->CHEST (touches slot 2)
		val staleChestAges = DoubleArray(9) { if (it == 2) 95.0 else 0.0 }
		val aMixed = DoubleArray(27)
		val rMixed = DoubleArray(81)
		for (s in 0 until 2) {
			fillTrajectory(stepIdx * dt, aMixed, rMixed, p)
			ref.stepDirect(dt, aMixed, rMixed, p)
			// Inject bogus jump ONLY on stale CHEST slot 2
			System.arraycopy(aBogus, 2 * 3, aMixed, 2 * 3, 3)
			System.arraycopy(rBogus, 2 * 9, rMixed, 2 * 9, 9)
			assertFalse(
				est.stepDirect(dt, aMixed, rMixed, p, ageMs9 = staleChestAges),
				"Single stale active online core tracker must trigger rig-wide anyStale hold",
			)
			assertFalse(est.svfValid, "svfValid must be false on active online core IMU stale packet")
			assertEquals(0, est.svfUsableSlotMask, "svfUsableSlotMask must be 0 on rig-wide stale hold")
			assertFalse(est.comValid, "comValid must be false while CHEST slot 2 is stale")
			stepIdx++
		}
		// Internal SVF4 channels, CoM state, and edges touching slot 2 must be bit-identically untouched
		assertExactSlice(snapY1, readDoubleArrayField(est, "y1"), 24, 12, "y1[slot2]")
		assertExactSlice(snapY2, readDoubleArrayField(est, "y2"), 24, 12, "y2[slot2]")
		assertExactSlice(snapY3, readDoubleArrayField(est, "y3"), 24, 12, "y3[slot2]")
		assertExactSlice(snapY4, readDoubleArrayField(est, "y4"), 24, 12, "y4[slot2]")
		assertExactArray(snapComY1, readDoubleArrayField(est, "comY1"), "comY1")
		assertExactArray(snapComY4, readDoubleArrayField(est, "comY4"), "comY4")
		assertExactArray(snapComHp1, readDoubleArrayField(est, "comHp1"), "comHp1")
		assertExactArray(snapComHp2, readDoubleArrayField(est, "comHp2"), "comHp2")
		assertExactArray(snapGramE1, readGramEdge(est, 1), "gram[E1 WAIST->CHEST]")
		assertExactArray(snapGramE6, readGramEdge(est, 6), "gram[E6 CHEST->L_UA]")
		assertExactArray(snapGramE7, readGramEdge(est, 7), "gram[E7 CHEST->R_UA]")
		assertExactArray(snapGramE8, readGramEdge(est, 8), "gram[E8 HIP->CHEST]")

		// Fresh recovery after short stale burst preserves variable-dt continuity without resetting warmup!
		fillTrajectory(stepIdx * dt, a, r, p)
		ref.stepDirect(dt, a, r, p)
		assertTrue(est.stepDirect(dt, a, r, p), "Short stale burst recovery (gap <= MAX_DT_S) must recover immediately")
		assertTrue(est.svfValid, "svfValid must stay true after brief stale burst")
		assertEquals(0x3FF, est.svfUsableSlotMask, "All slots must recover immediately after short burst")
		assertTrue(est.comValid, "comValid must resume immediately after brief stale burst")
		for (i in est.aF.indices) {
			assertTrue(abs(est.aF[i] - ref.aF[i]) < 0.35, "aF[$i] diverged from continuous ref: ${est.aF[i]} vs ${ref.aF[i]}")
		}
		for (i in est.aComCh.indices) {
			assertTrue(abs(est.aComCh[i] - ref.aComCh[i]) < 0.05, "aComCh[$i] diverged from ref: ${est.aComCh[i]} vs ${ref.aComCh[i]}")
		}
		stepIdx++

		// 2b. Whole-rig stale burst (ALL core trackers stale, ageMs=95 > 80 ms rate-adaptive 50 Hz ceiling) must return false
		//     and hold ALL internal SVF4 + CoM states and counters bit-identically untouched!
		val snapAllY1 = readDoubleArrayField(est, "y1")
		val snapAllY4 = readDoubleArrayField(est, "y4")
		val snapAllPy4 = readDoubleArrayField(est, "py4")
		val snapAllComY4 = readDoubleArrayField(est, "comY4")
		val snapAllAf = est.aF.copyOf()
		val snapAllKf = est.kF.copyOf()
		val snapAllAhf = est.ahF.copyOf()
		val snapAllUpdates = est.nUpdates
		val snapAllTAccum = est.tAccumS
		val allStaleAges = DoubleArray(9) { 95.0 }
		for (s in 0 until 2) {
			assertFalse(
				est.stepDirect(dt, aBogus, rBogus, pBogus, ageMs9 = allStaleAges),
				"All core trackers stale (ageMs=95 > 80 ms) must return false",
			)
			assertFalse(est.svfValid, "svfValid must be false when all core trackers are stale")
			assertFalse(est.comValid, "comValid must be false when all core trackers are stale")
			assertEquals(0, est.svfUsableSlotMask, "svfUsableSlotMask must be 0 when all core trackers are stale")
			stepIdx++
		}
		assertExactArray(snapAllY1, readDoubleArrayField(est, "y1"), "allStale.y1")
		assertExactArray(snapAllY4, readDoubleArrayField(est, "y4"), "allStale.y4")
		assertExactArray(snapAllPy4, readDoubleArrayField(est, "py4"), "allStale.py4")
		assertExactArray(snapAllComY4, readDoubleArrayField(est, "comY4"), "allStale.comY4")
		assertExactArray(snapAllAf, est.aF, "allStale.aF")
		assertExactArray(snapAllKf, est.kF, "allStale.kF")
		assertExactArray(snapAllAhf, est.ahF, "allStale.ahF")
		assertEquals(snapAllUpdates, est.nUpdates, "Whole-rig stale packets must not increment nUpdates")
		assertEquals(snapAllTAccum, est.tAccumS, 0.0, "Whole-rig stale packets must not advance tAccumS")

		// Short whole-rig stale burst recovers cleanly on next fresh frame
		fillTrajectory(stepIdx * dt, a, r, p)
		assertTrue(est.stepDirect(dt, a, r, p), "Short whole-rig stale burst (<= MAX_DT_S) must recover cleanly")
		assertTrue(est.svfValid && est.comValid)
		stepIdx++

		// 3. Stale HMD packet in stepDirectGuarded must trigger rig-wide anyStale hold while keeping
		//    ahF, ahCom, and hmdInstOmegaDegS bit-identically untouched!
		val guarded = OnlineTrackerPositionEstimator()
		for (k in 0 until 125) {
			val t = k * dt
			fillTrajectory(t, a, r, p)
			val qh = EulerAngles(EulerOrder.YZX, 0f, (0.3 * sin(2.0 * t)).toFloat(), 0f).toQuaternion().unit()
			guarded.stepDirectGuarded(dt, a, r, p, qh, hmdAgeMs = 0.0)
		}
		assertTrue(guarded.svfValid && guarded.comValid)
		assertEquals(0x3FF, guarded.svfUsableSlotMask)
		val gAhfBefore = guarded.ahF.copyOf()
		val gAhComBefore = guarded.ahCom.copyOf()
		val gOmegaBefore = guarded.hmdInstOmegaDegS
		fillTrajectory(125 * dt, a, r, p)
		assertFalse(
			guarded.stepDirectGuarded(dt, a, r, pBogus, qBogus, hmdAgeMs = 95.0),
			"Stale live positional HMD must trigger rig-wide anyStale hold",
		)
		assertEquals(0, guarded.svfUsableSlotMask, "svfUsableSlotMask must be 0 on stale live HMD hold")
		assertFalse(guarded.comValid, "Stale HMD must gate comValid")
		assertExactArray(gAhfBefore, guarded.ahF, "guarded.ahF")
		assertExactArray(gAhComBefore, guarded.ahCom, "guarded.ahCom")
		assertEquals(gOmegaBefore, guarded.hmdInstOmegaDegS, 0.0, "Stale HMD must not corrupt hmdInstOmegaDegS")
		// When BOTH HMD and all body IMUs are stale, stepDirectGuarded returns false
		assertFalse(
			guarded.stepDirectGuarded(dt, aBogus, rBogus, pBogus, qBogus, hmdAgeMs = 95.0, ageMs9 = allStaleAges),
			"All trackers + HMD stale must return false",
		)

		// 4a. Long active single-slot stale dropout (HIP slot 0 stale 15 frames = 300 ms > MAX_DT_S)
		//     holds rig-wide and triggers clean gap-reset warmup on recovery without derivative spikes!
		val preSingleY4 = readDoubleArrayField(est, "y4")
		val longSingleStaleAges = DoubleArray(9) { if (it == 0) 250.0 else 0.0 }
		for (s in 0 until 15) {
			fillTrajectory(stepIdx * dt, aMixed, rMixed, p)
			System.arraycopy(aBogus, 0, aMixed, 0, 3)
			System.arraycopy(rBogus, 0, rMixed, 0, 9)
			assertFalse(est.stepDirect(dt, aMixed, rMixed, p, ageMs9 = longSingleStaleAges))
			assertFalse(est.svfValid)
			assertFalse(est.comValid)
			assertEquals(0, est.svfUsableSlotMask, "svfUsableSlotMask must stay 0 during active core stale dropout")
			stepIdx++
		}
		assertExactSlice(preSingleY4, readDoubleArrayField(est, "y4"), 0, 12, "longSingleStale.y4[slot0]")
		// First fresh frame after > MAX_DT_S gap resets warmup cleanly
		fillTrajectory(stepIdx * dt, a, r, p)
		assertFalse(est.stepDirect(dt, a, r, p), "First fresh frame after > MAX_DT_S stale gap must reset warmup")
		assertEquals(0, est.svfUsableSlotMask, "svfUsableSlotMask must remain 0 during gap-reset warmup")
		stepIdx++
		for (k in 0 until 15) {
			fillTrajectory(stepIdx * dt, a, r, p)
			est.stepDirect(dt, a, r, p)
			stepIdx++
		}
		assertEquals(0x3FF, est.svfUsableSlotMask, "All slots must recover cleanly after 0.25 s settle warmup")

		// 4b. Long whole-rig Wi-Fi dropout (all 9 trackers stale 15 frames = 300 ms > MAX_DT_S) holds cleanly,
		//     resets on recovery, and warms back up!
		val preLongY4 = readDoubleArrayField(est, "y4")
		val preLongComY4 = readDoubleArrayField(est, "comY4")
		val longAllStaleAges = DoubleArray(9) { 250.0 }
		for (s in 0 until 15) {
			assertFalse(est.stepDirect(dt, aBogus, rBogus, pBogus, ageMs9 = longAllStaleAges))
			assertFalse(est.svfValid)
			assertFalse(est.comValid)
			stepIdx++
		}
		assertExactArray(preLongY4, readDoubleArrayField(est, "y4"), "longAllStale.y4")
		assertExactArray(preLongComY4, readDoubleArrayField(est, "comY4"), "longAllStale.comY4")

		// First fresh frame after > MAX_DT_S dropout resets filter cleanly (no derivative spike across gap)
		fillTrajectory(stepIdx * dt, a, r, p)
		assertFalse(est.stepDirect(dt, a, r, p), "First fresh frame after > MAX_DT_S stale gap must reset warmup")
		assertFalse(est.svfValid)
		assertFalse(est.comValid)
		stepIdx++

		// Warm back up for 2.1 s on fresh data -> SVF4 recovers at 0.25 s, CoM at 2.0 s, bounded outputs
		for (k in 0 until 105) {
			fillTrajectory(stepIdx * dt, a, r, p)
			est.stepDirect(dt, a, r, p)
			if (k == 14) { // 15 * 0.02 = 0.30 s (> 0.25 s SVF4 settle, < 2.0 s CoM warmup)
				assertTrue(est.svfValid, "SVF4 should recover after 0.25 s post-stale settle")
				assertFalse(est.comValid, "CoM bandpass must remain invalid until 2.0 s warmup completes")
			}
			stepIdx++
		}
		assertTrue(est.svfValid, "SVF4 must recover cleanly after post-dropout warmup")
		assertTrue(est.comValid, "CoM must recover cleanly after post-dropout warmup")

		// Boundary ageMs == MAX_AGE_MS (50.0) must still step cleanly
		val boundaryAges = DoubleArray(9) { OnlineTrackerPositionEstimator.MAX_AGE_MS }
		fillTrajectory(stepIdx * dt, a, r, p)
		assertTrue(est.stepDirect(dt, a, r, p, ageMs9 = boundaryAges), "ageMs == MAX_AGE_MS must be treated as fresh")
		assertTrue(est.svfValid && est.comValid)
		stepIdx++
		for (v in est.kF) assertTrue(v.isFinite() && abs(v) < 50.0, "Post-dropout kF spike/NaN: $v")
		for (v in est.aF) assertTrue(v.isFinite() && abs(v) < 10.0, "Post-dropout aF spike/NaN: $v")
		for (v in est.kComCh) assertTrue(v.isFinite() && abs(v) < 20.0, "Post-dropout kComCh spike/NaN: $v")
	}

	@Test
	fun testTorsoFastLocking075537AndQuietZeroFalseGreen095645() {
		fun applyNov28Priors(id: OnlineTrackerPositionEstimator) {
			id.setHeadNeckOffsets(headShift = 0.12575157, neckLength = 0.06319836)
			id.setNominalPriors(
				upperChestLen = 0.15998197,
				chestLen = 0.15998197,
				waistLen = 0.27145377,
				hipLen = 0.041122817,
				upperLegLen = 0.4125828,
				lowerLegLen = 0.5366389,
				upperArmLen = 0.32161933,
				hipsWidth = 0.26928765,
				shouldersWidth = 0.35,
			)
		}

		fun replaySlice(
			id: OnlineTrackerPositionEstimator,
			sl: Session10HardeningTest.Companion.SlimebinSlice,
			useGuarded: Boolean = true,
		) {
			val p3 = DoubleArray(3)
			for (i in 1 until sl.t.size) {
				if (sl.rc[i] != sl.rc[i - 1]) {
					id.onYawReset()
					continue
				}
				val dt = sl.t[i] - sl.t[i - 1]
				if (dt <= 0.0 || dt > 0.15) continue
				p3[0] = sl.pHmd[i].x.toDouble()
				p3[1] = sl.pHmd[i].y.toDouble()
				p3[2] = sl.pHmd[i].z.toDouble()
				if (useGuarded) {
					id.stepDirectGuarded(dt, sl.aWorldAll[i], sl.rAdjAll[i], p3, sl.qHmd[i])
				} else {
					id.stepDirect(dt, sl.aWorldAll[i], sl.rAdjAll[i], p3)
				}
			}
			id.solveAndCheckGreen(sl.t.last() - sl.t.first())
		}

		// 1. Synthetic noisy stationary stream: quiet BCLS measures noise floor and stays 0/8 GREEN
		val noisyQuiet = OnlineTrackerPositionEstimator()
		val rNoise = DoubleArray(81)
		val aNoise = DoubleArray(27)
		var rng = 987654321L
		fun nextGaussApprox(scale: Double): Double {
			rng = rng * 6364136223846793005L + 1442695040888963407L
			val u1 = ((rng ushr 11).toDouble() / (1L shl 53).toDouble()) - 0.5
			rng = rng * 6364136223846793005L + 1442695040888963407L
			val u2 = ((rng ushr 11).toDouble() / (1L shl 53).toDouble()) - 0.5
			return (u1 + u2) * scale
		}
		for (step in 0 until 6000) {
			for (j in 0 until 9) {
				val q = EulerAngles(
					EulerOrder.YZX,
					nextGaussApprox(0.015).toFloat(),
					nextGaussApprox(0.015).toFloat(),
					nextGaussApprox(0.015).toFloat(),
				).toQuaternion().unit()
				IkMath.quatToMat3(q, rNoise, j * 9)
				aNoise[j * 3 + 0] = nextGaussApprox(0.08)
				aNoise[j * 3 + 1] = nextGaussApprox(0.08)
				aNoise[j * 3 + 2] = nextGaussApprox(0.08)
			}
			noisyQuiet.stepDirect(0.02, aNoise, rNoise)
		}
		val nqSnap = noisyQuiet.solveAndCheckGreen(120.0)
		assertEquals(0, nqSnap.nGreen, "Noisy stationary stream MUST produce 0/8 GREEN")

		// 2. Real quiet stand (095645): both quiet 0..48 s and full capture MUST remain 0/8 GREEN
		assumeTrue(
			REAL_SLIMEBIN_095645.exists() && REAL_SLIMEBIN_075537.exists() && REAL_SLIMEBIN_060149.exists(),
			"Required real .slimebin captures not present locally",
		)

		val sl0956Q = Session10HardeningTest.loadSlimebinSlice(REAL_SLIMEBIN_095645, 0.0, 48.0, stride = 2)
		val id0956Q = OnlineTrackerPositionEstimator()
		replaySlice(id0956Q, sl0956Q, useGuarded = true)
		assertEquals(0, id0956Q.nGreenEdges(), "095645 quiet stand 0..48 s MUST stay 0/8 GREEN")

		val sl0956F = Session10HardeningTest.loadSlimebinSlice(REAL_SLIMEBIN_095645, 0.0, 70.0, stride = 2)
		val id0956F = OnlineTrackerPositionEstimator()
		replaySlice(id0956F, sl0956F, useGuarded = true)
		assertEquals(0, id0956F.nGreenEdges(), "095645 full capture MUST stay 0/8 GREEN")

		// 3. Real 075537 normal walking/bending (0..400 s, BEFORE 404 s hula circles): MUST reach 8/8 GREEN cleanly!
		val sl0755 = Session10HardeningTest.loadSlimebinSlice(REAL_SLIMEBIN_075537, 0.0, 400.0, stride = 2)
		val id0755 = OnlineTrackerPositionEstimator()
		applyNov28Priors(id0755)
		replaySlice(id0755, sl0755, useGuarded = true)
		val snap0755 = id0755.lastSnapshot
		println(
			"[Fix3 075537 <400s] nGreen=${snap0755.nGreen}/8, E0=${"%.2f".format(snap0755.edges[0].minEig)}(G=${snap0755.edges[0].green}), " +
				"E1=${"%.2f".format(snap0755.edges[1].minEig)}(G=${snap0755.edges[1].green}), slips=${snap0755.suspectedSlipEdges}",
		)
		assertEquals(8, snap0755.nGreen, "075537 normal movement before 400 s MUST lock 8/8 GREEN without hip circles")
		assertTrue(id0755.isEdgeGreen(0), "HIP->WAIST (E0) must lock GREEN before 400 s")
		assertTrue(id0755.isEdgeGreen(1), "WAIST->CHEST (E1) must lock GREEN before 400 s")
		assertTrue(snap0755.suspectedSlipEdges.isEmpty(), "075537 must emit 0 false slips")

		// 4. Real 060149 normal 99 s walk/bend capture: MUST also reach 8/8 GREEN!
		val sl0601 = Session10HardeningTest.loadSlimebinSlice(REAL_SLIMEBIN_060149, 0.0, 105.0, stride = 2)
		val id0601 = OnlineTrackerPositionEstimator()
		applyNov28Priors(id0601)
		replaySlice(id0601, sl0601, useGuarded = true)
		val snap0601 = id0601.lastSnapshot
		println(
			"[Fix3 060149 99s] nGreen=${snap0601.nGreen}/8, E0=${"%.2f".format(snap0601.edges[0].minEig)}, " +
				"E1=${"%.2f".format(snap0601.edges[1].minEig)}, slips=${snap0601.suspectedSlipEdges}",
		)
		assertEquals(8, snap0601.nGreen, "060149 normal 99 s movement MUST lock 8/8 GREEN cleanly")
	}

	@Test
	fun testAnatColdPriorsMatchSpecPassValidationAndImproveColdConvergence() {
		val uc = 0.19991
		val ch = 0.19991
		val wa = 0.18464
		val hp = 0.041122817
		val th = 0.41781
		val sn = 0.50828
		val ua = 0.31701
		val hw = 0.26
		val sw = 0.35

		val built = OnlineTrackerPositionEstimator.buildAnatColdPriors(
			upperChestLen = uc,
			chestLen = ch,
			waistLen = wa,
			hipLen = hp,
			upperLegLen = th,
			lowerLegLen = sn,
			upperArmLen = ua,
			hipsWidth = hw,
			shouldersWidth = sw,
		)
		val lCh = max(0.10, uc + ch)
		val wh = 0.5 * hw
		val ws = 0.5 * sw
		val expected = arrayOf(
			doubleArrayOf(0.0, 0.032, -0.032, 0.0, -0.062, -0.025),
			doubleArrayOf(0.0, 0.5 * wa, -0.055, 0.0, -0.5 * lCh, +0.115),
			doubleArrayOf(-0.9 * wh, -0.065, -0.105, -0.015, 0.65 * th, +0.040),
			doubleArrayOf(+0.9 * wh, -0.065, -0.105, +0.015, 0.65 * th, +0.040),
			doubleArrayOf(-0.015, -0.26 * th, +0.055, 0.0, 0.70 * sn, -0.045),
			doubleArrayOf(+0.015, -0.26 * th, +0.055, 0.0, 0.70 * sn, -0.045),
			doubleArrayOf(-0.9 * ws, +0.22 * lCh, +0.130, +0.055, 0.48 * ua, -0.025),
			doubleArrayOf(+0.9 * ws, +0.22 * lCh, +0.130, -0.055, 0.48 * ua, -0.025),
			doubleArrayOf(0.0, min(0.40, 0.5 * (hp + wa)), -0.080, 0.0, -min(0.40, 0.62 * lCh), +0.100),
		)
		for (e in 0 until 9) {
			for (i in 0 until 6) {
				assertEquals(expected[e][i], built[e][i], 1e-12, "buildAnatColdPriors[$e][$i] mismatch")
			}
		}

		// Verify setNominalPriors(..., useAnatomicalColdPriors = true) installs exact anat_cold into uNominal/uHat/uPrior and passes validation across 9T/7T/6T
		val est = OnlineTrackerPositionEstimator()
		est.setNominalPriors(uc, ch, wa, hp, th, sn, ua, hw, sw, useAnatomicalColdPriors = true)
		val map9 = est.exportOffsetsMap()
		assertEquals(8, map9.size)
		assertTrue(IkHeadingConfigManager.isValidSavedStrapOffsets(map9), "9T anat_cold map must pass config validation")
		for (ed in OnlineTrackerPositionEstimator.EDGES) {
			val actual = map9[ed.name]!!
			for (i in 0 until 6) {
				assertEquals(expected[ed.index][i], actual[i], 1e-12)
			}
		}

		// Verify default 9-arg setNominalPriors keeps legacy nominal_50 when useAnatomicalColdPriors = false
		val estLegacy = OnlineTrackerPositionEstimator()
		estLegacy.setNominalPriors(uc, ch, wa, hp, th, sn, ua, hw, sw)
		assertEquals(0.5 * sn, estLegacy.exportOffsetsMap()["L_TH->L_SH"]!![4], 1e-12)

		est.setActiveTopology(waist = true, leftArm = false, rightArm = false)
		val map7 = est.exportOffsetsMap()
		assertEquals(6, map7.size)
		assertTrue(IkHeadingConfigManager.isValidSavedStrapOffsets(map7), "7T anat_cold map must pass config validation")

		est.setActiveTopology(waist = false, leftArm = false, rightArm = false)
		val map6 = est.exportOffsetsMap()
		assertEquals(5, map6.size)
		assertTrue(IkHeadingConfigManager.isValidSavedStrapOffsets(map6), "6T anat_cold map must pass config validation")
		for (i in 0 until 6) {
			assertEquals(expected[8][i], map6["HIP->CHEST"]!![i], 1e-12)
		}
		val armColdHeading = DoubleArray(6)
		est.copyEdgeUForHeading(6, armColdHeading)
		assertEquals(-0.5 * sw, armColdHeading[0], 1e-12)
		assertEquals(0.0, armColdHeading[2], 1e-12)
		assertEquals(0.0, armColdHeading[3], 1e-12)
		assertEquals(0.5 * ua, armColdHeading[4], 1e-12)

		// Verify anat_cold sits closer to real 105837 learned straps than flat 50% nominal priors
		if (REAL_SLIMEBIN_105837.exists()) {
			val sl = Session10HardeningTest.loadSlimebinSlice(REAL_SLIMEBIN_105837, 0.0, 9999.0, stride = 2)
			val postIdx = sl.t.indices.filter { sl.rc[it] >= 2 }
			val full = OnlineTrackerPositionEstimator()
			full.setNominalPriors(uc, ch, wa, hp, th, sn, ua, hw, sw, useAnatomicalColdPriors = true)
			full.onMountingOrFullReset()
			val p3 = DoubleArray(3)
			for (k in 1 until postIdx.size) {
				val i = postIdx[k]
				val ip = postIdx[k - 1]
				if (sl.rc[i] != sl.rc[ip]) full.onYawReset()
				val dt = (sl.t[i] - sl.t[ip]).coerceIn(1e-4, 0.10)
				p3[0] = sl.pHmd[i].x.toDouble()
				p3[1] = sl.pHmd[i].y.toDouble()
				p3[2] = sl.pHmd[i].z.toDouble()
				full.stepDirect(dt, sl.aWorldAll[i], sl.rAdjAll[i], p3)
			}
			assertEquals(8, full.nGreenEdges())
			val gt = full.exportOffsetsMap()
			val flat50 = arrayOf(
				doubleArrayOf(0.0, 0.5 * hp, 0.0, 0.0, -0.5 * wa, 0.0),
				doubleArrayOf(0.0, 0.5 * wa, 0.0, 0.0, -0.5 * lCh, 0.0),
				doubleArrayOf(-wh, -0.5 * hp, 0.0, 0.0, 0.5 * th, 0.0),
				doubleArrayOf(+wh, -0.5 * hp, 0.0, 0.0, 0.5 * th, 0.0),
				doubleArrayOf(0.0, -0.5 * th, 0.0, 0.0, 0.5 * sn, 0.0),
				doubleArrayOf(0.0, -0.5 * th, 0.0, 0.0, 0.5 * sn, 0.0),
				doubleArrayOf(-ws, 0.25 * lCh, 0.0, 0.0, 0.5 * ua, 0.0),
				doubleArrayOf(+ws, 0.25 * lCh, 0.0, 0.0, 0.5 * ua, 0.0),
			)
			var errAnatSum = 0.0
			var errFlatSum = 0.0
			for (ed in OnlineTrackerPositionEstimator.EDGES) {
				val uGt = gt[ed.name]!!
				val uAnat = expected[ed.index]
				val uFlat = flat50[ed.index]
				val dpA = sqrt((uGt[0] - uAnat[0]) * (uGt[0] - uAnat[0]) + (uGt[1] - uAnat[1]) * (uGt[1] - uAnat[1]) + (uGt[2] - uAnat[2]) * (uGt[2] - uAnat[2]))
				val dcA = sqrt((uGt[3] - uAnat[3]) * (uGt[3] - uAnat[3]) + (uGt[4] - uAnat[4]) * (uGt[4] - uAnat[4]) + (uGt[5] - uAnat[5]) * (uGt[5] - uAnat[5]))
				val dpF = sqrt((uGt[0] - uFlat[0]) * (uGt[0] - uFlat[0]) + (uGt[1] - uFlat[1]) * (uGt[1] - uFlat[1]) + (uGt[2] - uFlat[2]) * (uGt[2] - uFlat[2]))
				val dcF = sqrt((uGt[3] - uFlat[3]) * (uGt[3] - uFlat[3]) + (uGt[4] - uFlat[4]) * (uGt[4] - uFlat[4]) + (uGt[5] - uFlat[5]) * (uGt[5] - uFlat[5]))
				errAnatSum += max(dpA, dcA)
				errFlatSum += max(dpF, dcF)
			}
			val meanAnatCm = (errAnatSum / 8.0) * 100.0
			val meanFlatCm = (errFlatSum / 8.0) * 100.0
			println("[AnatCold 105837] mean prior error: anat_cold=${"%.2f".format(meanAnatCm)} cm vs flat_50=${"%.2f".format(meanFlatCm)} cm")
			assertTrue(meanAnatCm < meanFlatCm, "anat_cold ($meanAnatCm cm) must beat flat 50% prior ($meanFlatCm cm)")
		}
	}

	@Test
	fun testLoadWarmStartPerEdgeFallbackAndGuardedTopologies() {
		fun newAnatColdEst(): OnlineTrackerPositionEstimator = OnlineTrackerPositionEstimator().apply {
			setNominalPriors(0.16, 0.16, 0.20, 0.04, 0.42, 0.50, 0.26, 0.26, 0.35, useAnatomicalColdPriors = true)
		}

		// 1. Single edge exceeding maxDevP (> 0.16 m) while passing isValidSavedStrapOffsets:
		//    loadWarmStart loads the other 7 edges and falls ONLY the out-of-bounds edge back to anat_cold.
		val base = newAnatColdEst()
		val nomMap = base.exportOffsetsMap()
		val oneDrifted = LinkedHashMap<String, List<Double>>(8)
		for ((k, v) in nomMap) {
			val m = v.toMutableList()
			if (k == "HIP->L_TH") {
				// Shift parent Z by -0.18 m (> 0.16 m dev, while radP = hypot(-0.117, -0.285) = 0.308? wait: keep radP <= 0.30!)
				m[0] = -0.05
				m[1] = -0.08
				m[2] = -0.28 // dp = sqrt((0.067)^2 + (-0.015)^2 + (-0.175)^2) = 0.188 > 0.16; radP = 0.284 <= 0.30; normP = 0.295 <= 0.45
			} else {
				m[2] += 0.015
			}
			oneDrifted[k] = m
		}
		assertTrue(IkHeadingConfigManager.isValidSavedStrapOffsets(oneDrifted))

		val estPartial = newAnatColdEst()
		assertTrue(estPartial.loadWarmStart(oneDrifted), "1 drifted edge must fall back per-edge instead of rejecting all 8")
		assertTrue(estPartial.warmStarted)
		estPartial.onMountingOrFullReset()
		assertEquals(7, estPartial.nGreenEdges(), "7 valid edges must enter GREEN while 1 fallback edge stays cold")
		assertFalse(estPartial.isEdgeGreen(2), "Drifted HIP->L_TH must fall back to cold anat_cold")
		val u2 = DoubleArray(6)
		estPartial.copyEdgeU(2, u2)
		for (i in 0 until 6) assertEquals(nomMap["HIP->L_TH"]!![i], u2[i], 1e-12)
		val u3 = DoubleArray(6)
		estPartial.copyEdgeU(3, u3)
		assertEquals(oneDrifted["HIP->R_TH"]!![2], u3[2], 1e-12)

		// 2. If ALL edges exceed maxDevP/maxDevC (even if valid geometry), loadWarmStart returns false without enabling warmStarted
		val allDrifted = LinkedHashMap<String, List<Double>>(8)
		for (ed in OnlineTrackerPositionEstimator.EDGES) {
			val v = nomMap[ed.name]!!.toMutableList()
			// Shift child Z away by +0.25 m (> 0.24 / 0.16) while staying <= 0.30 radial (except arms parent where maxDevP = 0.30 -> shift child!)
			if (ed.index == 1) {
				v[5] = -0.15 // dc = | -0.15 - 0.115 | = 0.265 > 0.24, rad = 0.15 <= 0.30
			} else {
				v[5] = if (v[5] >= 0.0) v[5] - 0.20 else v[5] + 0.20 // dc = 0.20 > 0.16, rad <= 0.25
			}
			allDrifted[ed.name] = v
		}
		assertTrue(IkHeadingConfigManager.isValidSavedStrapOffsets(allDrifted))
		val estNone = newAnatColdEst()
		assertFalse(estNone.loadWarmStart(allDrifted), "All edges exceeding maxDev must return false")
		assertFalse(estNone.warmStarted)

		// 3. loadWarmStartPerEdgeGuarded + loadWarmStartDoubleArrays handle mixed valid + bad-sign/bad-radial edges independently
		val mixedBad = LinkedHashMap<String, List<Double>>(8)
		for ((k, v) in nomMap) mixedBad[k] = v.toMutableList()
		mixedBad["L_TH->L_SH"] = listOf(-0.015, -0.10, 0.05, -0.02, -0.05, -0.04) // bad sign (shin y < 0)
		mixedBad["CH->L_UA"] = listOf(-0.15, 0.07, 0.35, 0.05, 0.12, -0.02) // bad radial (> 0.30)
		assertFalse(newAnatColdEst().loadWarmStart(mixedBad), "Whole-map loadWarmStart must reject invalid signs/radials")

		val guarded = newAnatColdEst()
		val nLoaded = guarded.loadWarmStartPerEdgeGuarded(mixedBad)
		assertEquals(6, nLoaded, "Per-edge guarded loader must accept 6 valid edges and reject 2 corrupt edges")
		assertTrue(guarded.warmStarted)
		guarded.onMountingOrFullReset()
		assertEquals(6, guarded.nGreenEdges())
		assertFalse(guarded.isEdgeGreen(4), "Bad-sign L_TH->L_SH must fall back to cold")
		assertFalse(guarded.isEdgeGreen(6), "Bad-radial CH->L_UA must fall back to cold")

		val guardedDbl = newAnatColdEst()
		val mixedDbl = LinkedHashMap<String, DoubleArray>(8)
		for ((k, v) in mixedBad) mixedDbl[k] = v.toDoubleArray()
		assertEquals(6, guardedDbl.loadWarmStartDoubleArrays(mixedDbl))
		assertTrue(guardedDbl.warmStarted)
		guardedDbl.onMountingOrFullReset()
		assertEquals(6, guardedDbl.nGreenEdges())

		val allBad = mapOf("L_TH->L_SH" to listOf(0.0, 0.1, 0.0, 0.0, -0.1, 0.0))
		assertEquals(0, guarded.loadWarmStartPerEdgeGuarded(allBad))
		assertFalse(guarded.warmStarted)

		// 4. 6T (E8 HIP->CHEST + 4 legs) and 7T (no E6/E7) topologies work cleanly across all loaders and reset
		val est6 = newAnatColdEst()
		est6.setActiveTopology(waist = false, leftArm = false, rightArm = false)
		val map6 = est6.exportOffsetsMap()
		assertEquals(5, map6.size)
		assertTrue(est6.loadWarmStart(map6))
		est6.onMountingOrFullReset()
		assertEquals(5, est6.activeEdgeCount())
		assertEquals(5, est6.nGreenEdges())
		assertTrue(est6.isAllGreen())
		assertTrue(est6.isEdgeGreen(8))

		val est6G = newAnatColdEst()
		est6G.setActiveTopology(waist = false, leftArm = false, rightArm = false)
		assertEquals(5, est6G.loadWarmStartPerEdgeGuarded(map6))
		est6G.onMountingOrFullReset()
		assertEquals(5, est6G.nGreenEdges())

		val est7 = newAnatColdEst()
		est7.setActiveTopology(waist = true, leftArm = false, rightArm = false)
		val map7 = est7.exportOffsetsMap()
		assertEquals(6, map7.size)
		assertTrue(est7.loadWarmStart(map7))
		est7.onMountingOrFullReset()
		assertEquals(6, est7.activeEdgeCount())
		assertEquals(6, est7.nGreenEdges())
		assertTrue(est7.isAllGreen())
		assertFalse(est7.isEdgeGreen(6))
		assertFalse(est7.isEdgeGreen(7))
	}

	@Test
	fun testSolveBatchZpSvf4WarmStartSyntheticAndReal105837() {
		// 1. Synthetic rigid-body multi-axis trajectory with known strap offsets + 1 unexcited arm (R_UA stationary -> falls back cleanly)
		val uc = 0.19991
		val ch = 0.19991
		val wa = 0.18464
		val hp = 0.041122817
		val th = 0.41781
		val sn = 0.50828
		val ua = 0.31701
		val hw = 0.26
		val sw = 0.35

		val priors = OnlineTrackerPositionEstimator.buildAnatColdPriors(uc, ch, wa, hp, th, sn, ua, hw, sw)
		val uTrue = Array(9) { e -> priors[e].copyOf() }
		uTrue[2][5] += 0.03
		uTrue[4][4] -= 0.03
		uTrue[6][2] += 0.04

		val dt = 0.01
		val nSyn = 2400 // 24 s @ 100 Hz
		val tSyn = DoubleArray(nSyn) { it * dt }
		val rSyn = DoubleArray(nSyn * 81)
		val aSyn = DoubleArray(nSyn * 27)
		val freshSyn = IntArray(nSyn) { 0x1FF }

		fun computePosAt(tS: Double, rOut: DoubleArray, pOut: DoubleArray) {
			for (k in 0 until 9) {
				if (k == 8) {
					// Leave R_UA stationary so minEig < 2.0 tests automatic anat_cold fallback!
					IkMath.quatToMat3(Quaternion.IDENTITY, rOut, k * 9)
					continue
				}
				val rx = 0.55 * sin(2.6 * tS + k * 0.31)
				val ry = 0.55 * cos(3.0 * tS + k * 0.47)
				val rz = 0.55 * sin(3.6 * tS + k * 0.63)
				val q = Quaternion.fromRotationVector(Vector3(rx.toFloat(), ry.toFloat(), rz.toFloat())).unit()
				IkMath.quatToMat3(q, rOut, k * 9)
			}
			pOut.fill(0.0)
			for (ed in OnlineTrackerPositionEstimator.EDGES) {
				val u = uTrue[ed.index]
				val pOff = ed.parent * 9
				val cOff = ed.child * 9
				val ppOff = ed.parent * 3
				val pcOff = ed.child * 3
				for (row in 0 until 3) {
					val rP = pOff + row * 3
					val rC = cOff + row * 3
					val dp = rOut[rP] * u[0] + rOut[rP + 1] * u[1] + rOut[rP + 2] * u[2]
					val dc = rOut[rC] * u[3] + rOut[rC + 1] * u[4] + rOut[rC + 2] * u[5]
					pOut[pcOff + row] = pOut[ppOff + row] + dp - dc
				}
			}
		}

		val rM = DoubleArray(81)
		val rP = DoubleArray(81)
		val rC = DoubleArray(81)
		val pM = DoubleArray(27)
		val pC = DoubleArray(27)
		val pP = DoubleArray(27)
		val invDt2 = 1.0 / (dt * dt)
		for (i in 0 until nSyn) {
			val tS = tSyn[i]
			computePosAt(tS - dt, rM, pM)
			computePosAt(tS + dt, rP, pP)
			computePosAt(tS, rC, pC)
			System.arraycopy(rC, 0, rSyn, i * 81, 81)
			for (k in 0 until 27) {
				aSyn[i * 27 + k] = (pP[k] - 2.0 * pC[k] + pM[k]) * invDt2
			}
		}
		// Mark 3 frames of L_UA non-fresh with bogus accel to verify pre-filter masking
		for (badIdx in intArrayOf(500, 501, 502)) {
			freshSyn[badIdx] = freshSyn[badIdx] and (1 shl 7).inv()
			aSyn[badIdx * 27 + 7 * 3 + 0] = 999.0
		}

		val batchSyn9 = OtpeLegacyBatchWarmStart.solveBatchZpSvf4WarmStart(
			n = nSyn, tSec = tSyn, rAligned = rSyn, aWorld = aSyn, freshMask = freshSyn,
			hasWaist = true, hasLeftArm = true, hasRightArm = true,
			upperChestLen = uc, chestLen = ch, waistLen = wa, hipLen = hp,
			upperLegLen = th, lowerLegLen = sn, upperArmLen = ua,
			hipsWidth = hw, shouldersWidth = sw,
		)
		assertEquals(8, batchSyn9.size)
		assertTrue(IkHeadingConfigManager.isValidSavedStrapOffsets(batchSyn9.mapValues { it.value.toList() }))
		// Unexcited CH->R_UA must fall back cleanly to anat_cold[7]
		for (m in 0 until 6) {
			assertEquals(priors[7][m], batchSyn9["CH->R_UA"]!![m], 1e-9, "Stationary CH->R_UA must fall back to anat_cold")
		}
		// Excited edges (e.g. HIP->L_TH, L_TH->L_SH, CH->L_UA) must recover true perturbed offsets < 1.5 cm
		for (ed in listOf(OnlineTrackerPositionEstimator.EDGES[2], OnlineTrackerPositionEstimator.EDGES[4], OnlineTrackerPositionEstimator.EDGES[6])) {
			val sol = batchSyn9[ed.name]!!
			val errP = sqrt((sol[0] - uTrue[ed.index][0]) * (sol[0] - uTrue[ed.index][0]) + (sol[1] - uTrue[ed.index][1]) * (sol[1] - uTrue[ed.index][1]) + (sol[2] - uTrue[ed.index][2]) * (sol[2] - uTrue[ed.index][2]))
			val errC = sqrt((sol[3] - uTrue[ed.index][3]) * (sol[3] - uTrue[ed.index][3]) + (sol[4] - uTrue[ed.index][4]) * (sol[4] - uTrue[ed.index][4]) + (sol[5] - uTrue[ed.index][5]) * (sol[5] - uTrue[ed.index][5]))
			assertTrue(max(errP, errC) < 0.015, "Synthetic ${ed.name} error=${max(errP, errC) * 100.0} cm")
		}

		// Loads cleanly into 9T / 7T / 6T estimators before onMountingOrFullReset() and starts 8/8, 6/6, 5/5 GREEN!
		val estSyn9 = OnlineTrackerPositionEstimator().apply {
			setNominalPriors(uc, ch, wa, hp, th, sn, ua, hw, sw, useAnatomicalColdPriors = true)
		}
		assertEquals(8, estSyn9.loadWarmStartDoubleArrays(batchSyn9))
		estSyn9.onMountingOrFullReset()
		assertEquals(8, estSyn9.nGreenEdges())

		val batchSyn6 = OtpeLegacyBatchWarmStart.solveBatchZpSvf4WarmStart(
			n = nSyn, tSec = tSyn, rAligned = rSyn, aWorld = aSyn, freshMask = freshSyn,
			hasWaist = false, hasLeftArm = false, hasRightArm = false,
			upperChestLen = uc, chestLen = ch, waistLen = wa, hipLen = hp,
			upperLegLen = th, lowerLegLen = sn, upperArmLen = ua,
			hipsWidth = hw, shouldersWidth = sw,
		)
		assertEquals(5, batchSyn6.size)
		assertTrue(batchSyn6.containsKey("HIP->CHEST"))
		val estSyn6 = OnlineTrackerPositionEstimator().apply {
			setNominalPriors(uc, ch, wa, hp, th, sn, ua, hw, sw, useAnatomicalColdPriors = true)
			setActiveTopology(waist = false, leftArm = false, rightArm = false)
		}
		assertEquals(5, estSyn6.loadWarmStartDoubleArrays(batchSyn6))
		estSyn6.onMountingOrFullReset()
		assertEquals(5, estSyn6.nGreenEdges())

		// 2. Real 105837 continuous post-mount segment: solveBatchZpSvf4WarmStart -> loadWarmStart -> 8/8 & 6/6 GREEN!
		assumeTrue(REAL_SLIMEBIN_105837.exists(), "Local recording not present: ${REAL_SLIMEBIN_105837.path}")
		val sl = Session10HardeningTest.loadSlimebinSlice(REAL_SLIMEBIN_105837, 144.0, 260.0, stride = 1)
		// Keep contiguous segment with uniform reset counter (avoid yaw-reset jump inside batch filter)
		val rcTarget = sl.rc[0]
		val nReal = sl.t.indices.takeWhile { sl.rc[it] == rcTarget }.size
		assertTrue(nReal > 3000, "Expected >3000 contiguous frames in 105837, got $nReal")
		val tReal = DoubleArray(nReal) { sl.t[it] - sl.t[0] }
		val rReal = DoubleArray(nReal * 81)
		val aReal = DoubleArray(nReal * 27)
		val freshReal = IntArray(nReal) { 0x1FF }
		for (i in 0 until nReal) {
			System.arraycopy(sl.rAdjAll[i], 0, rReal, i * 81, 81)
			System.arraycopy(sl.aWorldAll[i], 0, aReal, i * 27, 27)
		}

		val batch9 = OtpeLegacyBatchWarmStart.solveBatchZpSvf4WarmStart(
			n = nReal, tSec = tReal, rAligned = rReal, aWorld = aReal, freshMask = freshReal,
			hasWaist = true, hasLeftArm = true, hasRightArm = true,
			upperChestLen = uc, chestLen = ch, waistLen = wa, hipLen = hp,
			upperLegLen = th, lowerLegLen = sn, upperArmLen = ua,
			hipsWidth = hw, shouldersWidth = sw,
		)
		assertEquals(8, batch9.size)
		val batch9Lists = batch9.mapValues { it.value.toList() }
		assertTrue(IkHeadingConfigManager.isValidSavedStrapOffsets(batch9Lists), "105837 9T batch warm-start must pass config validation")

		val est9 = OnlineTrackerPositionEstimator().apply {
			setNominalPriors(uc, ch, wa, hp, th, sn, ua, hw, sw, useAnatomicalColdPriors = true)
		}
		assertTrue(est9.loadWarmStart(batch9Lists), "105837 9T batch warm-start must load cleanly via loadWarmStart")
		est9.onMountingOrFullReset()
		assertEquals(8, est9.nGreenEdges(), "105837 9T batch warm-start must start at 8/8 GREEN")

		val batch7 = OtpeLegacyBatchWarmStart.solveBatchZpSvf4WarmStart(
			n = nReal, tSec = tReal, rAligned = rReal, aWorld = aReal, freshMask = freshReal,
			hasWaist = true, hasLeftArm = false, hasRightArm = false,
			upperChestLen = uc, chestLen = ch, waistLen = wa, hipLen = hp,
			upperLegLen = th, lowerLegLen = sn, upperArmLen = ua,
			hipsWidth = hw, shouldersWidth = sw,
		)
		assertEquals(6, batch7.size)
		val batch7Lists = batch7.mapValues { it.value.toList() }
		assertTrue(IkHeadingConfigManager.isValidSavedStrapOffsets(batch7Lists))
		val est7 = OnlineTrackerPositionEstimator().apply {
			setNominalPriors(uc, ch, wa, hp, th, sn, ua, hw, sw, useAnatomicalColdPriors = true)
			setActiveTopology(waist = true, leftArm = false, rightArm = false)
		}
		assertTrue(est7.loadWarmStart(batch7Lists), "105837 7T batch warm-start must load cleanly")
		est7.onMountingOrFullReset()
		assertEquals(6, est7.nGreenEdges(), "105837 7T batch warm-start must start at 6/6 GREEN")

		val batch6 = OtpeLegacyBatchWarmStart.solveBatchZpSvf4WarmStart(
			n = nReal, tSec = tReal, rAligned = rReal, aWorld = aReal, freshMask = freshReal,
			hasWaist = false, hasLeftArm = false, hasRightArm = false,
			upperChestLen = uc, chestLen = ch, waistLen = wa, hipLen = hp,
			upperLegLen = th, lowerLegLen = sn, upperArmLen = ua,
			hipsWidth = hw, shouldersWidth = sw,
		)
		assertEquals(5, batch6.size)
		assertTrue(IkHeadingConfigManager.isValidSavedStrapOffsets(batch6.mapValues { it.value.toList() }))
		val est6 = OnlineTrackerPositionEstimator().apply {
			setNominalPriors(uc, ch, wa, hp, th, sn, ua, hw, sw, useAnatomicalColdPriors = true)
			setActiveTopology(waist = false, leftArm = false, rightArm = false)
		}
		assertEquals(5, est6.loadWarmStartDoubleArrays(batch6))
		est6.onMountingOrFullReset()
		assertEquals(5, est6.nGreenEdges(), "105837 6T batch warm-start must start at 5/5 GREEN")

		// Verify 105837 batch solution holds 8/8 GREEN without drops on subsequent live replay (260..320 s)
		val slPost = Session10HardeningTest.loadSlimebinSlice(REAL_SLIMEBIN_105837, 260.0, 320.0, stride = 2)
		val p3 = DoubleArray(3)
		for (i in 1 until slPost.t.size) {
			if (slPost.rc[i] != slPost.rc[i - 1]) {
				est9.onYawReset()
				continue
			}
			val dtPost = (slPost.t[i] - slPost.t[i - 1]).coerceIn(1e-4, 0.10)
			p3[0] = slPost.pHmd[i].x.toDouble()
			p3[1] = slPost.pHmd[i].y.toDouble()
			p3[2] = slPost.pHmd[i].z.toDouble()
			est9.stepDirect(dtPost, slPost.aWorldAll[i], slPost.rAdjAll[i], p3)
		}
		println("[BatchZpSvf4 105837] nReal=$nReal, post-replay nGreen=${est9.nGreenEdges()}/8, slips=${est9.lastSnapshot.suspectedSlipEdges}")
		assertEquals(8, est9.nGreenEdges(), "Post-apply live replay on 105837 must hold 8/8 GREEN")
		assertTrue(est9.lastSnapshot.suspectedSlipEdges.isEmpty(), "Post-apply live replay must emit 0 false slips")
	}

	@Test
	fun test14_DisturbanceFilterBlendAndArmHeadingIsolation() {
		val uc = 0.20
		val ch = 0.20
		val wa = 0.18
		val hp = 0.04
		val th = 0.42
		val sn = 0.50
		val ua = 0.31
		val hw = 0.26
		val sw = 0.35

		val est = OnlineTrackerPositionEstimator().apply {
			setNominalPriors(uc, ch, wa, hp, th, sn, ua, hw, sw, useAnatomicalColdPriors = true)
		}

		// Before clean reset (!hasCleanReset), copyEdgeUForDisturbanceFilter returns minimax centerline
		// even though copyEdgeU holds anat_cold priors.
		val uDist = DoubleArray(6)
		val uHat4 = DoubleArray(6)
		est.copyEdgeUForDisturbanceFilter(4, uDist)
		est.copyEdgeU(4, uHat4)
		assertEquals(0.0, uDist[0], 1e-12)
		assertEquals(-0.5 * th, uDist[1], 1e-12)
		assertEquals(0.0, uDist[2], 1e-12)
		assertEquals(0.0, uDist[3], 1e-12)
		assertEquals(0.5 * sn, uDist[4], 1e-12)
		assertEquals(0.0, uDist[5], 1e-12)
		assertTrue(abs(uHat4[4] - uDist[4]) > 0.05)

		// After clean reset and dynamic shin/thigh motion, copyEdgeUForDisturbanceFilter blends smoothly to uHat.
		est.onMountingOrFullReset()
		val dt = 0.01
		val nSteps = 2000
		val trueU = OnlineTrackerPositionEstimator.buildAnatColdPriors(uc, ch, wa, hp, th, sn, ua, hw, sw)
		val aWorld = DoubleArray(27)
		val rAdj = DoubleArray(81)
		val pHmd = doubleArrayOf(0.0, 1.65, 0.0)
		for (step in 0 until nSteps) {
			val t = step * dt
			val qHip = Quaternion.fromRotationVector(0.15f * kotlin.math.sin(2.5 * t).toFloat(), 0.2f * kotlin.math.cos(1.9 * t).toFloat(), 0.1f * kotlin.math.sin(3.1 * t).toFloat()).unit()
			val qTh = Quaternion.fromRotationVector(0.55f * kotlin.math.sin(3.0 * t).toFloat(), 0.35f * kotlin.math.cos(2.3 * t).toFloat(), 0.25f * kotlin.math.sin(4.1 * t).toFloat()).unit()
			val qSh = Quaternion.fromRotationVector((-0.65f * kotlin.math.sin(3.7 * t)).toFloat(), 0.40f * kotlin.math.cos(2.7 * t).toFloat(), 0.30f * kotlin.math.sin(5.0 * t).toFloat()).unit()
			for (k in 0 until 9) {
				val qk = when (k) {
					3 -> qTh
					5 -> qSh
					else -> qHip
				}
				IkMath.quatToMat3(qk, rAdj, k * 9)
			}
			// Rigidly couple edge 4 (L_TH -> L_SH) via angular difference so BCLS minEig climbs cleanly
			val qThNext = Quaternion.fromRotationVector(0.55f * kotlin.math.sin(3.0 * (t + 1e-3)).toFloat(), 0.35f * kotlin.math.cos(2.3 * (t + 1e-3)).toFloat(), 0.25f * kotlin.math.sin(4.1 * (t + 1e-3)).toFloat()).unit()
			val qThPrev = Quaternion.fromRotationVector(0.55f * kotlin.math.sin(3.0 * (t - 1e-3)).toFloat(), 0.35f * kotlin.math.cos(2.3 * (t - 1e-3)).toFloat(), 0.25f * kotlin.math.sin(4.1 * (t - 1e-3)).toFloat()).unit()
			val qShNext = Quaternion.fromRotationVector((-0.65f * kotlin.math.sin(3.7 * (t + 1e-3))).toFloat(), 0.40f * kotlin.math.cos(2.7 * (t + 1e-3)).toFloat(), 0.30f * kotlin.math.sin(5.0 * (t + 1e-3)).toFloat()).unit()
			val qShPrev = Quaternion.fromRotationVector((-0.65f * kotlin.math.sin(3.7 * (t - 1e-3))).toFloat(), 0.40f * kotlin.math.cos(2.7 * (t - 1e-3)).toFloat(), 0.30f * kotlin.math.sin(5.0 * (t - 1e-3)).toFloat()).unit()
			val rThP = DoubleArray(9)
			val rThM = DoubleArray(9)
			val rShP = DoubleArray(9)
			val rShM = DoubleArray(9)
			IkMath.quatToMat3(qThNext, rThP, 0)
			IkMath.quatToMat3(qThPrev, rThM, 0)
			IkMath.quatToMat3(qShNext, rShP, 0)
			IkMath.quatToMat3(qShPrev, rShM, 0)
			val inv2 = 1.0 / (1e-3 * 1e-3)
			val u4True = trueU[4]
			for (row in 0 until 3) {
				val r3 = row * 3
				val pKneeP = (rThP[r3] * u4True[0] + rThP[r3 + 1] * u4True[1] + rThP[r3 + 2] * u4True[2])
				val pKneeC = (rAdj[3 * 9 + r3] * u4True[0] + rAdj[3 * 9 + r3 + 1] * u4True[1] + rAdj[3 * 9 + r3 + 2] * u4True[2])
				val pKneeM = (rThM[r3] * u4True[0] + rThM[r3 + 1] * u4True[1] + rThM[r3 + 2] * u4True[2])
				val pShP = pKneeP - (rShP[r3] * u4True[3] + rShP[r3 + 1] * u4True[4] + rShP[r3 + 2] * u4True[5])
				val pShC = pKneeC - (rAdj[5 * 9 + r3] * u4True[3] + rAdj[5 * 9 + r3 + 1] * u4True[4] + rAdj[5 * 9 + r3 + 2] * u4True[5])
				val pShM = pKneeM - (rShM[r3] * u4True[3] + rShM[r3 + 1] * u4True[4] + rShM[r3 + 2] * u4True[5])
				// Relative acceleration a5 - a3 = d^2/dt^2 (R3 u_p - R5 u_c)
				aWorld[3 * 3 + row] = 0.0
				aWorld[5 * 3 + row] = (pShP - 2.0 * pShC + pShM) * inv2
			}
			est.stepDirect(dt, aWorld, rAdj, pHmd)
		}
		est.copyEdgeUForDisturbanceFilter(4, uDist)
		est.copyEdgeU(4, uHat4)
		for (i in 0 until 6) {
			assertEquals(uHat4[i], uDist[i], 1e-9, "Excited edge 4 disturbance filter offset[$i] must converge to uHat")
		}

		// Cold heading arm path keeps uMinimax prior instead of anat_cold (+0.130 Z) when arm is unlearned
		val estColdArm = OnlineTrackerPositionEstimator().apply {
			setNominalPriors(uc, ch, wa, hp, th, sn, ua, hw, sw, useAnatomicalColdPriors = true)
			onMountingOrFullReset()
		}
		val armHead = DoubleArray(6)
		val armHat = DoubleArray(6)
		estColdArm.copyEdgeUForHeading(6, armHead)
		estColdArm.copyEdgeU(6, armHat)
		assertEquals(0.0, armHead[2], 1e-12)
		assertEquals(+0.130, armHat[2], 1e-12)
	}

	@Test
	fun testNaNInfZeroQuatGuardsAndAtomicHeadingSnapshotRecovery() {
		// 1. OnlineTrackerPositionEstimator: atomic copyHeadingSnapshot (all 9 edges + uChHat) & NaN/Inf/zero-quat guard
		val est = OnlineTrackerPositionEstimator().apply {
			setNominalPriors(0.20, 0.20, 0.18, 0.04, 0.42, 0.50, 0.31, 0.26, 0.35, useAnatomicalColdPriors = true)
			onMountingOrFullReset()
		}
		val edges9 = Array(IkDefaults.TOTAL_EDGE_SLOTS) { DoubleArray(6) }
		val uch3 = DoubleArray(3)
		est.copyHeadingSnapshot(edges9, uch3)
		val armHead = DoubleArray(6)
		val edge8Hat = DoubleArray(6)
		est.copyEdgeUForHeading(6, armHead)
		est.copyEdgeUForHeading(IkDefaults.EDGE_HIP_CHEST_DIRECT, edge8Hat)
		for (i in 0 until 6) {
			assertEquals(armHead[i], edges9[6][i], 1e-12)
			assertEquals(edge8Hat[i], edges9[IkDefaults.EDGE_HIP_CHEST_DIRECT][i], 1e-12)
		}
		for (i in 0 until 3) {
			assertEquals(est.uChHat[i], uch3[i], 1e-12)
		}

		val aClean = DoubleArray(27)
		val rClean = DoubleArray(81)
		for (k in 0 until 9) {
			IkMath.quatToMat3(Quaternion.IDENTITY, rClean, k * 9)
		}
		val pClean = doubleArrayOf(0.0, 1.65, 0.0)
		for (step in 0 until 200) {
			est.stepDirectGuarded(0.01, aClean, rClean, pClean, Quaternion.IDENTITY)
		}
		assertTrue(est.svfValid)

		val aBad = aClean.copyOf().apply { this[2 * 3] = Double.NaN }
		val pInf = doubleArrayOf(Double.POSITIVE_INFINITY, 1.65, 0.0)
		val zeroQ = Quaternion(0f, 0f, 0f, 0f)
		assertFalse(est.stepDirectGuarded(0.01, aBad, rClean, pClean, Quaternion.IDENTITY))
		assertFalse(est.stepDirectGuarded(0.01, aClean, rClean, pInf, Quaternion.IDENTITY))
		assertFalse(est.stepDirectGuarded(0.01, aClean, rClean, pClean, zeroQ))
		assertFalse(est.svfValid)
		for (v in est.aF) assertTrue(v.isFinite(), "aF must remain finite after invalid frames")
		for (v in est.kF) assertTrue(v.isFinite(), "kF must remain finite after invalid frames")
		for (v in est.ahF) assertTrue(v.isFinite(), "ahF must remain finite after invalid frames")
		for (v in est.pHmdLatest) assertTrue(v.isFinite(), "pHmdLatest must remain finite after invalid frames")
		for (step in 0 until 200) {
			est.stepDirectGuarded(0.01, aClean, rClean, pClean, Quaternion.IDENTITY)
		}
		assertTrue(est.svfValid, "SVF must recover cleanly after transient NaN/Inf/zero-quat frames")
		for (v in est.kF) assertTrue(v.isFinite())

		// 2. HighDisturbanceTrackerFilter: NaN / Inf / zero-quat guard & recovery
		val filt = HighDisturbanceTrackerFilter()
		val qClean9 = Array(9) { Quaternion.IDENTITY }
		val qZero9 = Array(9) { Quaternion.IDENTITY }.apply { this[2] = zeroQ }
		val pHmdOk = Vector3(0f, 1.65f, 0f)
		for (step in 0 until 30) {
			filt.stepDirect(0.005, pHmdOk, Quaternion.IDENTITY, qClean9, aClean)
		}
		filt.stepDirect(0.005, pHmdOk, Quaternion.IDENTITY, qZero9, aBad)
		filt.stepDirect(0.005, Vector3(Float.NaN, 1.65f, 0f), zeroQ, qClean9, aClean)
		assertTrue(filt.latestMinW.isFinite())
		for (slot in 0 until 9) {
			val qEff = filt.getEffectiveSlotQuat(slot)
			assertTrue(qEff.w.isFinite() && qEff.x.isFinite() && qEff.y.isFinite() && qEff.z.isFinite())
		}
		for (step in 0 until 30) {
			filt.stepDirect(0.005, pHmdOk, Quaternion.IDENTITY, qClean9, aClean)
		}
		assertTrue(filt.latestMinW.isFinite())

		// 3. AnalyticalSmoothSpine: NaN HMD / zero tracker quat guard preserves finite Bones & recovers
		fun mkTr(id: Int, pos: TrackerPosition, hasPos: Boolean = false): Tracker = Tracker(
			device = null,
			id = id,
			name = "nan-spine-$id",
			trackerPosition = pos,
			hasPosition = hasPos,
			hasRotation = true,
			hasAcceleration = !hasPos,
			isHmd = hasPos,
			allowReset = false,
			allowMounting = false,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			needReset = false
			if (hasPos) position = Vector3(0f, 1.65f, 0f)
			setRotation(Quaternion.IDENTITY)
		}

		val head = mkTr(0, TrackerPosition.HEAD, hasPos = true)
		val hip = mkTr(1, TrackerPosition.HIP)
		val waist = mkTr(2, TrackerPosition.WAIST)
		val chest = mkTr(3, TrackerPosition.CHEST)
		val lTh = mkTr(4, TrackerPosition.LEFT_UPPER_LEG)
		val rTh = mkTr(5, TrackerPosition.RIGHT_UPPER_LEG)
		val lSh = mkTr(6, TrackerPosition.LEFT_LOWER_LEG)
		val rSh = mkTr(7, TrackerPosition.RIGHT_LOWER_LEG)
		val all = listOf(head, hip, waist, chest, lTh, rTh, lSh, rSh)
		val hpm = HumanPoseManager(all)
		val skel = HumanSkeleton(hpm, all)
		try {
			val spine = AnalyticalSmoothSpine(skel)

			val bentHead = EulerAngles(EulerOrder.YZX, -0.85f, 0f, 0f).toQuaternion().unit()
			val bentChest = EulerAngles(EulerOrder.YZX, -0.65f, 0f, 0f).toQuaternion().unit()
			val bentWaist = EulerAngles(EulerOrder.YZX, -0.35f, 0f, 0f).toQuaternion().unit()
			head.setRotation(bentHead)
			chest.setRotation(bentChest)
			waist.setRotation(bentWaist)
			for (step in 0 until 20) {
				skel.headBone.update()
				spine.update(1_000_000_000L + step * 5_000_000L)
			}
			assertTrue(spine.isActive)

			// Inject NaN head & zero-quat chest -> spine pauses safely without writing NaN to bones
			head.position = Vector3(Float.NaN, 1.65f, 0f)
			spine.update(1_200_000_000L)
			assertFalse(spine.isActive)
			head.position = Vector3(0f, 1.65f, 0f)
			chest.setRotation(zeroQ)
			spine.update(1_205_000_000L)
			assertFalse(spine.isActive)
			for (bone in listOf(skel.neckBone, skel.upperChestBone, skel.chestBone, skel.chestTrackerBone, skel.waistBone)) {
				val qB = bone.getLocalRotation()
				assertNotNull(qB)
				assertTrue(qB.w.isFinite() && qB.x.isFinite() && qB.y.isFinite() && qB.z.isFinite(), "Bone rotation corrupted with NaN")
			}

			// Clean frame recovers immediately
			chest.setRotation(bentChest)
			spine.update(1_210_000_000L)
			assertTrue(spine.isActive)
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testSolveBatchZpSvf4RejectsWeakSkiSquatLateralDriftAndPreservesRealAutomountWindows() {
		val uc = 0.19991
		val ch = 0.19991
		val wa = 0.18464
		val hp = 0.041122817
		val th = 0.41781
		val sn = 0.50828
		val ua = 0.31701
		val hw = 0.26
		val sw = 0.35
		val priors = OnlineTrackerPositionEstimator.buildAnatColdPriors(uc, ch, wa, hp, th, sn, ua, hw, sw)

		// 1. Planar ski-squat with small 3.5 deg lateral wobble + correlated 1.5 cm strap bounce on shins:
		//    weak lateral eigenmode (~2.5-5) must NOT drift sideways on L_TH->L_SH / R_TH->R_SH.
		val nSyn = 1000
		val dt = 0.02
		val tSyn = DoubleArray(nSyn) { it * dt }
		val rSyn = DoubleArray(nSyn * 81)
		val aSyn = DoubleArray(nSyn * 27)
		val fmSyn = IntArray(nSyn) { 0x1FF }
		val pAll = Array(nSyn) { DoubleArray(27) }
		val pTmp = DoubleArray(3)
		for (i in 0 until nSyn) {
			val t = tSyn[i]
			val act = if (t > 2.0) 1.0 else 0.0
			val sq = act * 0.5 * (1.0 - cos(2.0 * PI * (t - 2.0) / 2.2))
			val thPitch = (55.0 * sq) * (PI / 180.0)
			val shPitch = (-35.0 * sq) * (PI / 180.0)
			val wobble = act * (3.5 * sin(2.0 * PI * 1.15 * t)) * (PI / 180.0)
			val yaw = act * (4.0 * sin(2.0 * PI * 0.85 * t)) * (PI / 180.0)
			val qTh = EulerAngles(EulerOrder.YZX, thPitch.toFloat(), yaw.toFloat(), wobble.toFloat()).toQuaternion().unit()
			val qSh = EulerAngles(EulerOrder.YZX, shPitch.toFloat(), yaw.toFloat(), wobble.toFloat()).toQuaternion().unit()
			for (k in 0 until 9) {
				val qk = when (k) {
					3, 4 -> qTh
					5, 6 -> qSh
					else -> Quaternion.IDENTITY
				}
				IkMath.quatToMat3(qk, rSyn, i * 81 + k * 9)
			}
			for (leg in 0 until 2) {
				val e = 4 + leg
				val thIdx = 3 + leg
				val shIdx = 5 + leg
				val u = priors[e]
				val rThOff = i * 81 + thIdx * 9
				val rShOff = i * 81 + shIdx * 9
				for (row in 0 until 3) {
					val kneeCoord = if (row == 1) 0.85 else 0.0
					pTmp[0] = rSyn[rThOff + row * 3] * u[0] + rSyn[rThOff + row * 3 + 1] * u[1] + rSyn[rThOff + row * 3 + 2] * u[2]
					pTmp[1] = rSyn[rShOff + row * 3] * u[3] + rSyn[rShOff + row * 3 + 1] * u[4] + rSyn[rShOff + row * 3 + 2] * u[5]
					pAll[i][thIdx * 3 + row] = kneeCoord - pTmp[0]
					pAll[i][shIdx * 3 + row] = kneeCoord - pTmp[1]
				}
				pAll[i][shIdx * 3 + 0] += (if (leg == 0) -1.0 else 1.0) * act * 0.015 * sin(2.0 * PI * 1.15 * t)
			}
		}
		val invDt2 = 1.0 / (dt * dt)
		for (i in 1 until nSyn - 1) {
			for (m in 0 until 27) {
				aSyn[i * 27 + m] = (pAll[i + 1][m] - 2.0 * pAll[i][m] + pAll[i - 1][m]) * invDt2
			}
		}
		val wsSquat = OtpeLegacyBatchWarmStart.solveBatchZpSvf4WarmStart(
			n = nSyn,
			tSec = tSyn,
			rAligned = rSyn,
			aWorld = aSyn,
			freshMask = fmSyn,
			hasWaist = true,
			hasLeftArm = true,
			hasRightArm = true,
			upperChestLen = uc,
			chestLen = ch,
			waistLen = wa,
			hipLen = hp,
			upperLegLen = th,
			lowerLegLen = sn,
			upperArmLen = ua,
			hipsWidth = hw,
			shouldersWidth = sw,
		)
		for (en in listOf("L_TH->L_SH", "R_TH->R_SH")) {
			val uSh = wsSquat[en]!!
			assertTrue(abs(uSh[3]) <= 0.030, "$en weak-roll ski-squat u_c.x=${uSh[3]} must stay bounded")
			assertTrue(hypot(uSh[3], uSh[5]) <= 0.11, "$en radC must obey shin limit")
		}

		// 2. Real calib_automount captures (105837, 060149, 075537, 231106, 120851): shins accurate & <= 11 cm radius.
		val realWindows = listOf(
			Triple(REAL_SLIMEBIN_105837, 144.0 to 260.0, 2),
			Triple(REAL_SLIMEBIN_060149, 0.0 to 30.0, 0),
			Triple(REAL_SLIMEBIN_075537, 0.0 to 30.0, 0),
			Triple(REAL_SLIMEBIN_231106, 617.0 to 652.8, 1),
			Triple(REAL_SLIMEBIN_120851, 24.7 to 48.9, 1),
		)
		assumeTrue(realWindows.all { it.first.exists() }, "Required real .slimebin captures not present")
		for ((file, win, minRc) in realWindows) {
			val full = Session10HardeningTest.loadSlimebinSlice(file, 0.0, 9999.0, stride = 2)
			val gtEst = OnlineTrackerPositionEstimator().apply {
				setNominalPriors(uc, ch, wa, hp, th, sn, ua, hw, sw, useAnatomicalColdPriors = true)
				onMountingOrFullReset()
			}
			val p3 = DoubleArray(3)
			var prev = -1
			for (i in full.t.indices) {
				if (full.rc[i] < minRc) continue
				if (prev >= 0) {
					if (full.rc[i] != full.rc[prev]) gtEst.onYawReset()
					val dtStep = full.t[i] - full.t[prev]
					if (dtStep > 0.0 && dtStep <= 0.15) {
						p3[0] = full.pHmd[i].x.toDouble()
						p3[1] = full.pHmd[i].y.toDouble()
						p3[2] = full.pHmd[i].z.toDouble()
						gtEst.stepDirect(dtStep, full.aWorldAll[i], full.rAdjAll[i], p3)
					}
				}
				prev = i
			}
			gtEst.solveAndCheckGreen(full.t.last())
			val gt = gtEst.exportOffsetsMap()

			val sl = Session10HardeningTest.loadSlimebinSlice(file, win.first, win.second, stride = 3)
			val rc0 = sl.rc[0]
			val nW = sl.t.indices.takeWhile { sl.rc[it] == rc0 }.size
			val tW = DoubleArray(nW) { sl.t[it] - sl.t[0] }
			val rW = DoubleArray(nW * 81)
			val aW = DoubleArray(nW * 27)
			val fmW = IntArray(nW) { 0x1FF }
			for (i in 0 until nW) {
				System.arraycopy(sl.rAdjAll[i], 0, rW, i * 81, 81)
				System.arraycopy(sl.aWorldAll[i], 0, aW, i * 27, 27)
			}
			val ws = OtpeLegacyBatchWarmStart.solveBatchZpSvf4WarmStart(
				n = nW, tSec = tW, rAligned = rW, aWorld = aW, freshMask = fmW,
				hasWaist = true, hasLeftArm = true, hasRightArm = true,
				upperChestLen = uc, chestLen = ch, waistLen = wa, hipLen = hp,
				upperLegLen = th, lowerLegLen = sn, upperArmLen = ua, hipsWidth = hw, shouldersWidth = sw,
			)
			assertTrue(IkHeadingConfigManager.isValidSavedStrapOffsets(ws.mapValues { it.value.toList() }))
			for (en in listOf("L_TH->L_SH", "R_TH->R_SH")) {
				val u = ws[en]!!
				val g = gt[en]!!
				val errC = sqrt((u[3] - g[3]) * (u[3] - g[3]) + (u[4] - g[4]) * (u[4] - g[4]) + (u[5] - g[5]) * (u[5] - g[5])) * 100.0
				val radC = hypot(u[3], u[5])
				assertTrue(radC <= 0.11 + 1e-6, "${file.name} $en radC=${radC * 100.0} cm exceeds 11 cm")
				assertTrue(errC < 3.5, "${file.name} $en errC=$errC cm too large vs online GT")
			}
		}
	}

	@Test
	fun testClampEdgeAnatomicalUsesFullChestLenAndMatchesStatic() {
		val uc = 0.20
		val ch = 0.16
		val wa = 0.18
		val hp = 0.04
		val th = 0.42
		val sn = 0.50
		val ua = 0.28
		val lCh = uc + ch // 0.36 m, distinct from chestLen = 0.16 m

		val est = OnlineTrackerPositionEstimator().apply {
			setNominalPriors(uc, ch, wa, hp, th, sn, ua, 0.26, 0.35, useAnatomicalColdPriors = true)
		}
		val onlineClamp = OnlineTrackerPositionEstimator::class.java.getDeclaredMethod(
			"clampEdgeAnatomical",
			Int::class.javaPrimitiveType,
			DoubleArray::class.java,
		).apply { isAccessible = true }
		val staticClamp = OnlineTrackerPositionEstimator.Companion::class.java.getDeclaredMethod(
			"clampEdgeAnatomicalStatic",
			Int::class.javaPrimitiveType,
			DoubleArray::class.java,
			Double::class.javaPrimitiveType,
			Double::class.javaPrimitiveType,
			Double::class.javaPrimitiveType,
			Double::class.javaPrimitiveType,
			Double::class.javaPrimitiveType,
		).apply { isAccessible = true }

		val expectedChestMinY = -OnlineTrackerPositionEstimator.ANAT_AXIAL_FRAC * lCh
		for (edgeIdx in intArrayOf(1, IkDefaults.EDGE_HIP_CHEST_DIRECT)) {
			// u[4] = -0.030 lies between -0.15*chestLen (-0.024) and -0.15*lCh (-0.054), so only lCh catches it.
			val u = doubleArrayOf(0.0, -0.05, 0.0, 0.0, -0.030, 0.0)
			onlineClamp.invoke(est, edgeIdx, u)
			assertEquals(-0.02, u[1], 1e-12, "Edge $edgeIdx parent y min clamp mismatch")
			assertEquals(expectedChestMinY, u[4], 1e-12, "Edge $edgeIdx chest y must clamp to -ANAT_AXIAL_FRAC * boneLCh")
		}

		// Parity across all 9 edges + MAX_LEVER_M norm clamping
		val seed = doubleArrayOf(0.55, -0.50, 0.20, -0.45, 0.55, -0.35)
		for (edgeIdx in intArrayOf(0, 1, 2, 3, 4, 5, 6, 7, IkDefaults.EDGE_HIP_CHEST_DIRECT)) {
			val uOnline = seed.copyOf()
			val uStatic = seed.copyOf()
			onlineClamp.invoke(est, edgeIdx, uOnline)
			staticClamp.invoke(OnlineTrackerPositionEstimator.Companion, edgeIdx, uStatic, hp, lCh, th, sn, ua)
			for (i in 0 until 6) {
				assertEquals(uStatic[i], uOnline[i], 0.0, "Edge $edgeIdx index $i mismatch vs clampEdgeAnatomicalStatic")
			}
			val normP = sqrt(uOnline[0] * uOnline[0] + uOnline[1] * uOnline[1] + uOnline[2] * uOnline[2])
			val normC = sqrt(uOnline[3] * uOnline[3] + uOnline[4] * uOnline[4] + uOnline[5] * uOnline[5])
			assertTrue(normP <= OnlineTrackerPositionEstimator.MAX_LEVER_M + 1e-12)
			assertTrue(normC <= OnlineTrackerPositionEstimator.MAX_LEVER_M + 1e-12)
		}

		// Minimum lCh floor max(0.10, uc + ch) matches static helper
		val estMin = OnlineTrackerPositionEstimator().apply {
			setNominalPriors(0.02, 0.03, wa, hp, th, sn, ua, 0.26, 0.35, useAnatomicalColdPriors = true)
		}
		val uMin = doubleArrayOf(0.0, 0.0, 0.0, 0.0, 0.05, 0.0)
		onlineClamp.invoke(estMin, 1, uMin)
		assertEquals(-OnlineTrackerPositionEstimator.ANAT_AXIAL_FRAC * 0.10, uMin[4], 1e-12)
	}

	@Test
	fun testNonUprightE0BendAndKneelAdmitsLearningWhenUndisturbed() {
		fun mkTr(id: Int, pos: TrackerPosition, hasPos: Boolean = false): Tracker = Tracker(
			device = null,
			id = id,
			name = "e0-admit-$id",
			trackerPosition = pos,
			hasPosition = hasPos,
			hasRotation = true,
			hasAcceleration = !hasPos,
			isHmd = hasPos,
			allowReset = false,
			allowMounting = false,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			needReset = false
			if (hasPos) position = Vector3(0f, 1.65f, 0f)
			setRotation(Quaternion.IDENTITY)
		}

		fun quatHipAt(t: Double): Quaternion = EulerAngles(
			EulerOrder.YZX,
			(0.78 + 0.18 * sin(4.5 * t)).toFloat(),
			(0.28 * cos(3.6 * t)).toFloat(),
			(0.18 * sin(5.4 * t)).toFloat(),
		).toQuaternion().unit()

		fun quatWaistAt(t: Double): Quaternion = EulerAngles(
			EulerOrder.YZX,
			(0.86 + 0.18 * sin(5.1 * t)).toFloat(),
			(0.30 * cos(4.1 * t)).toFloat(),
			(0.18 * sin(6.1 * t)).toFloat(),
		).toQuaternion().unit()

		fun quatChestAt(t: Double): Quaternion = EulerAngles(
			EulerOrder.YZX,
			(0.88 + 0.10 * sin(4.2 * t)).toFloat(),
			(0.22 * cos(3.3 * t)).toFloat(),
			(0.14 * sin(5.0 * t)).toFloat(),
		).toQuaternion().unit()

		val u0True = doubleArrayOf(0.015, 0.045, -0.095, -0.012, -0.055, -0.085)
		val dt = 0.01
		val eps = 1e-3
		val invEps2 = 1.0 / (eps * eps)
		val rHpP = DoubleArray(9)
		val rHpC = DoubleArray(9)
		val rHpM = DoubleArray(9)
		val rWaP = DoubleArray(9)
		val rWaC = DoubleArray(9)
		val rWaM = DoubleArray(9)
		val weightedDtFld = OnlineTrackerPositionEstimator::class.java
			.getDeclaredField("edgeWeightedDt")
			.apply { isAccessible = true }
		val histCountFld = OnlineTrackerPositionEstimator::class.java
			.getDeclaredField("histCount")
			.apply { isAccessible = true }
		val edgeGreenFld = OnlineTrackerPositionEstimator::class.java
			.getDeclaredField("edgeGreen")
			.apply { isAccessible = true }

		fun runScenario(
			qLth: (Double) -> Quaternion,
			qRth: (Double) -> Quaternion,
			phYNonUpright: Float,
			durationS: Double,
		): Pair<OnlineTrackerPositionEstimator, DoubleArray> {
			val head = mkTr(0, TrackerPosition.HEAD, hasPos = true)
			val hip = mkTr(1, TrackerPosition.HIP)
			val waist = mkTr(2, TrackerPosition.WAIST)
			val chest = mkTr(3, TrackerPosition.CHEST)
			val lTh = mkTr(4, TrackerPosition.LEFT_UPPER_LEG)
			val rTh = mkTr(5, TrackerPosition.RIGHT_UPPER_LEG)
			val lSh = mkTr(6, TrackerPosition.LEFT_LOWER_LEG)
			val rSh = mkTr(7, TrackerPosition.RIGHT_LOWER_LEG)
			val all = listOf(head, hip, waist, chest, lTh, rTh, lSh, rSh)
			val hpm = HumanPoseManager(all)
			val skel = HumanSkeleton(hpm, all)
			try {
				skel.ikHeadingManager.updateConfigPatch(poseDisagreementGuardEnabled = true)
				val est = OnlineTrackerPositionEstimator()
				applyNikkiPriors(est)
				est.onMountingOrFullReset()
				val hd = skel.ikHeadingManager.highDisturbanceFilter
				assertTrue(hd.enabled && !hd.pausedForCalibration)
				assertTrue(hd.getSlotWeight(0) >= 0.95 && hd.getSlotWeight(1) >= 0.95)
				assertTrue(hd.getLyingProb() < 0.15)

				var nowNs = 1_000_000_000L
				// Warm up upright at standing height so SVF4 is valid and yStandRef is anchored
				for (s in 0 until 240) {
					val t = s * dt
					head.position = Vector3((0.04 * sin(2.4 * t)).toFloat(), 1.65f, 0f)
					head.setRotation(EulerAngles(EulerOrder.YZX, 0f, (0.18 * sin(2.1 * t)).toFloat(), 0f).toQuaternion().unit())
					for (tr in all) {
						if (tr !== head) {
							tr.setRotation(Quaternion.IDENTITY)
							tr.setAcceleration(Vector3.NULL)
						}
					}
					est.updateFromSkeleton(skel, nowNs)
					nowNs += 10_000_000L
				}
				assertTrue(est.svfValid, "SVF4 must be valid after upright warmup")
				val histBeforeNonUpright = histCountFld.getInt(est)

				val nSteps = (durationS / dt).toInt()
				for (s in 0 until nSteps) {
					val t = s * dt
					val qHp = quatHipAt(t)
					val qWa = quatWaistAt(t)
					val qCh = quatChestAt(t)
					val qLt = qLth(t)
					val qRt = qRth(t)
					IkMath.quatToMat3(quatHipAt(t + eps), rHpP, 0)
					IkMath.quatToMat3(qHp, rHpC, 0)
					IkMath.quatToMat3(quatHipAt(t - eps), rHpM, 0)
					IkMath.quatToMat3(quatWaistAt(t + eps), rWaP, 0)
					IkMath.quatToMat3(qWa, rWaC, 0)
					IkMath.quatToMat3(quatWaistAt(t - eps), rWaM, 0)
					var awx = 0.0
					var awy = 0.0
					var awz = 0.0
					for (row in 0 until 3) {
						val r3 = row * 3
						val pP = (rHpP[r3] * u0True[0] + rHpP[r3 + 1] * u0True[1] + rHpP[r3 + 2] * u0True[2]) -
							(rWaP[r3] * u0True[3] + rWaP[r3 + 1] * u0True[4] + rWaP[r3 + 2] * u0True[5])
						val pC = (rHpC[r3] * u0True[0] + rHpC[r3 + 1] * u0True[1] + rHpC[r3 + 2] * u0True[2]) -
							(rWaC[r3] * u0True[3] + rWaC[r3 + 1] * u0True[4] + rWaC[r3 + 2] * u0True[5])
						val pM = (rHpM[r3] * u0True[0] + rHpM[r3 + 1] * u0True[1] + rHpM[r3 + 2] * u0True[2]) -
							(rWaM[r3] * u0True[3] + rWaM[r3 + 1] * u0True[4] + rWaM[r3 + 2] * u0True[5])
						val acc = (pP - 2.0 * pC + pM) * invEps2
						when (row) {
							0 -> awx = acc
							1 -> awy = acc
							else -> awz = acc
						}
					}

					head.position = Vector3((0.04 * sin(2.4 * t)).toFloat(), phYNonUpright, 0f)
					head.setRotation(EulerAngles(EulerOrder.YZX, 0.35f, (0.18 * sin(2.1 * t)).toFloat(), 0f).toQuaternion().unit())
					hip.setRotation(qHp)
					hip.setAcceleration(Vector3.NULL)
					waist.setRotation(qWa)
					waist.setAcceleration(Vector3(awx.toFloat(), awy.toFloat(), awz.toFloat()))
					chest.setRotation(qCh)
					chest.setAcceleration(Vector3.NULL)
					lTh.setRotation(qLt)
					lTh.setAcceleration(Vector3.NULL)
					rTh.setRotation(qRt)
					rTh.setAcceleration(Vector3.NULL)
					lSh.setRotation(Quaternion.IDENTITY)
					lSh.setAcceleration(Vector3.NULL)
					rSh.setRotation(Quaternion.IDENTITY)
					rSh.setAcceleration(Vector3.NULL)

					est.updateFromSkeleton(skel, nowNs)
					nowNs += 10_000_000L
				}
				assertEquals(
					histBeforeNonUpright,
					histCountFld.getInt(est),
					"Non-upright E0 branch must defer solveAndCheckGreen() until upright posture resumes",
				)
				val wDt = (weightedDtFld.get(est) as DoubleArray).copyOf()
				return Pair(est, wDt)
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}

		// 1. Moderate forward bend / crouch: both thighs at ~55 deg (min >= 0.35, < 0.65), lowered HMD & chest <= 60 deg
		val (estBend, wDtBend) = runScenario(
			qLth = { t -> EulerAngles(EulerOrder.YZX, (0.95 + 0.08 * sin(3.9 * t)).toFloat(), 0f, 0f).toQuaternion().unit() },
			qRth = { t -> EulerAngles(EulerOrder.YZX, (0.95 + 0.08 * cos(3.7 * t)).toFloat(), 0f, 0f).toQuaternion().unit() },
			phYNonUpright = 1.05f,
			durationS = 16.0,
		)
		val snapBend = estBend.solveAndCheckGreen(20.0)
		assertTrue(
			wDtBend[0] in 1.0..4.5,
			"Non-upright bend must accumulate down-weighted (0.25x) E0 Gram weight, got ${wDtBend[0]}",
		)
		assertTrue(snapBend.edges[0].minEig > 4.0, "Undisturbed non-upright bend must excite E0 minEig > 4, got ${snapBend.edges[0].minEig}")
		for (e in 1 until IkDefaults.TOTAL_EDGE_SLOTS) {
			assertEquals(0.0, wDtBend[e], 1e-12, "Non-upright E0 branch must NOT accumulate edge $e")
		}
		val u0Prior = DoubleArray(6)
		estBend.copyEdgePrior(0, u0Prior)
		val u0Learned = DoubleArray(6)
		estBend.copyEdgeU(0, u0Learned)
		var initErrSq = 0.0
		var errSq = 0.0
		for (i in 0 until 6) {
			val di = u0Prior[i] - u0True[i]
			val dl = u0Learned[i] - u0True[i]
			initErrSq += di * di
			errSq += dl * dl
		}
		val initErrCm = sqrt(initErrSq) * 100.0
		val errCm = sqrt(errSq) * 100.0
		assertTrue(
			errCm < initErrCm - 0.8,
			"Non-upright bend E0 learning must move meaningfully toward ground truth (init=$initErrCm cm, learned=$errCm cm)",
		)

		// 2. One-knee kneel: L_TH vertical (rLthY ~ 0.96 >= 0.65), R_TH horizontal (rRthY ~ 0.08 < 0.35)
		val (estKneel, wDtKneel) = runScenario(
			qLth = { t -> EulerAngles(EulerOrder.YZX, (0.25 + 0.05 * sin(3.5 * t)).toFloat(), 0f, 0f).toQuaternion().unit() },
			qRth = { _ -> EulerAngles(EulerOrder.YZX, 1.48f, 0f, 0f).toQuaternion().unit() },
			phYNonUpright = 1.00f,
			durationS = 8.0,
		)
		val snapKneel = estKneel.solveAndCheckGreen(12.0)
		assertTrue(
			wDtKneel[0] in 0.5..2.5,
			"One-knee kneel must accumulate down-weighted (0.25x) E0 Gram weight, got ${wDtKneel[0]}",
		)
		assertTrue(snapKneel.edges[0].minEig > 1.5, "Undisturbed one-knee kneel must excite E0 minEig > 1.5, got ${snapKneel.edges[0].minEig}")
		for (e in 1 until IkDefaults.TOTAL_EDGE_SLOTS) {
			assertEquals(0.0, wDtKneel[e], 1e-12, "One-knee kneel E0 branch must NOT accumulate edge $e")
		}

		// 3. Pre-lock bootstrap gate: once edgeGreen[0] is true (even while other edges are not green),
		// non-upright bends must NOT continue feeding E0
		val head3 = mkTr(0, TrackerPosition.HEAD, hasPos = true)
		val hip3 = mkTr(1, TrackerPosition.HIP)
		val waist3 = mkTr(2, TrackerPosition.WAIST)
		val chest3 = mkTr(3, TrackerPosition.CHEST)
		val lTh3 = mkTr(4, TrackerPosition.LEFT_UPPER_LEG)
		val rTh3 = mkTr(5, TrackerPosition.RIGHT_UPPER_LEG)
		val lSh3 = mkTr(6, TrackerPosition.LEFT_LOWER_LEG)
		val rSh3 = mkTr(7, TrackerPosition.RIGHT_LOWER_LEG)
		val all3 = listOf(head3, hip3, waist3, chest3, lTh3, rTh3, lSh3, rSh3)
		val skel3 = HumanSkeleton(HumanPoseManager(all3), all3)
		try {
			val est3 = OnlineTrackerPositionEstimator()
			applyNikkiPriors(est3)
			est3.onMountingOrFullReset()
			var nowNs = 1_000_000_000L
			for (s in 0 until 240) {
				val t = s * dt
				head3.position = Vector3((0.04 * sin(2.4 * t)).toFloat(), 1.65f, 0f)
				head3.setRotation(EulerAngles(EulerOrder.YZX, 0f, (0.18 * sin(2.1 * t)).toFloat(), 0f).toQuaternion().unit())
				for (tr in all3) {
					if (tr !== head3) {
						tr.setRotation(Quaternion.IDENTITY)
						tr.setAcceleration(Vector3.NULL)
					}
				}
				est3.updateFromSkeleton(skel3, nowNs)
				nowNs += 10_000_000L
			}
			(edgeGreenFld.get(est3) as BooleanArray)[0] = true
			assertFalse(est3.isLockedGreen(), "Session must not be all-locked when only E0 is green")
			val wBefore = (weightedDtFld.get(est3) as DoubleArray)[0]
			for (s in 0 until 300) {
				val t = s * dt
				head3.position = Vector3((0.04 * sin(2.4 * t)).toFloat(), 1.05f, 0f)
				head3.setRotation(EulerAngles(EulerOrder.YZX, 0.35f, (0.18 * sin(2.1 * t)).toFloat(), 0f).toQuaternion().unit())
				hip3.setRotation(quatHipAt(t))
				waist3.setRotation(quatWaistAt(t))
				chest3.setRotation(quatChestAt(t))
				lTh3.setRotation(EulerAngles(EulerOrder.YZX, 0.95f, 0f, 0f).toQuaternion().unit())
				rTh3.setRotation(EulerAngles(EulerOrder.YZX, 0.95f, 0f, 0f).toQuaternion().unit())
				lSh3.setRotation(Quaternion.IDENTITY)
				rSh3.setRotation(Quaternion.IDENTITY)
				for (tr in all3) {
					if (tr !== head3) tr.setAcceleration(Vector3.NULL)
				}
				est3.updateFromSkeleton(skel3, nowNs)
				nowNs += 10_000_000L
			}
			assertEquals(
				wBefore,
				(weightedDtFld.get(est3) as DoubleArray)[0],
				1e-12,
				"Once E0 is already GREEN, non-upright bends must not accumulate further E0 Gram weight",
			)
		} finally {
			skel3.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testNonUprightE0StrictlyBlockedDuringLyingSeatedAndDisturbanceCooldown() {
		fun mkTr(id: Int, pos: TrackerPosition, hasPos: Boolean = false): Tracker = Tracker(
			device = null,
			id = id,
			name = "e0-block-$id",
			trackerPosition = pos,
			hasPosition = hasPos,
			hasRotation = true,
			hasAcceleration = !hasPos,
			isHmd = hasPos,
			allowReset = false,
			allowMounting = false,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			needReset = false
			if (hasPos) position = Vector3(0f, 1.65f, 0f)
			setRotation(Quaternion.IDENTITY)
		}

		val weightedDtFld = OnlineTrackerPositionEstimator::class.java
			.getDeclaredField("edgeWeightedDt")
			.apply { isAccessible = true }
		val curWFld = HighDisturbanceTrackerFilter::class.java
			.getDeclaredField("curW")
			.apply { isAccessible = true }
		val slotDampedFld = HighDisturbanceTrackerFilter::class.java
			.getDeclaredField("slotDamped")
			.apply { isAccessible = true }
		val pLyingFld = HighDisturbanceTrackerFilter::class.java
			.getDeclaredField("pLying")
			.apply { isAccessible = true }

		val dt = 0.01

		fun setupRig(): Triple<HumanSkeleton, List<Tracker>, OnlineTrackerPositionEstimator> {
			val head = mkTr(0, TrackerPosition.HEAD, hasPos = true)
			val hip = mkTr(1, TrackerPosition.HIP)
			val waist = mkTr(2, TrackerPosition.WAIST)
			val chest = mkTr(3, TrackerPosition.CHEST)
			val lTh = mkTr(4, TrackerPosition.LEFT_UPPER_LEG)
			val rTh = mkTr(5, TrackerPosition.RIGHT_UPPER_LEG)
			val lSh = mkTr(6, TrackerPosition.LEFT_LOWER_LEG)
			val rSh = mkTr(7, TrackerPosition.RIGHT_LOWER_LEG)
			val all = listOf(head, hip, waist, chest, lTh, rTh, lSh, rSh)
			val hpm = HumanPoseManager(all)
			val skel = HumanSkeleton(hpm, all)
			skel.ikHeadingManager.updateConfigPatch(poseDisagreementGuardEnabled = true)
			val est = OnlineTrackerPositionEstimator()
			applyNikkiPriors(est)
			est.onMountingOrFullReset()
			return Triple(skel, all, est)
		}

		fun warmUpUpright(
			skel: HumanSkeleton,
			all: List<Tracker>,
			est: OnlineTrackerPositionEstimator,
			startNs: Long = 1_000_000_000L,
		): Long {
			var nowNs = startNs
			val head = all[0]
			for (s in 0 until 240) {
				val t = s * dt
				head.position = Vector3((0.04 * sin(2.4 * t)).toFloat(), 1.65f, 0f)
				head.setRotation(EulerAngles(EulerOrder.YZX, 0f, (0.18 * sin(2.1 * t)).toFloat(), 0f).toQuaternion().unit())
				for (tr in all) {
					if (tr !== head) {
						tr.setRotation(Quaternion.IDENTITY)
						tr.setAcceleration(Vector3.NULL)
					}
				}
				est.updateFromSkeleton(skel, nowNs)
				nowNs += 10_000_000L
			}
			assertTrue(est.svfValid)
			assertEquals(0.0, (weightedDtFld.get(est) as DoubleArray)[0], 1e-12)
			return nowNs
		}

		fun stepPosture(
			skel: HumanSkeleton,
			all: List<Tracker>,
			est: OnlineTrackerPositionEstimator,
			startNs: Long,
			steps: Int,
			phY: Float,
			baseHipPitch: Double,
			baseWaistPitch: Double,
			baseChestPitch: Double,
			lThPitch: Float,
			rThPitch: Float,
			tOffset: Double = 0.0,
		): Long {
			var nowNs = startNs
			val head = all[0]
			val hip = all[1]
			val waist = all[2]
			val chest = all[3]
			val lTh = all[4]
			val rTh = all[5]
			val lSh = all[6]
			val rSh = all[7]
			for (s in 0 until steps) {
				val t = tOffset + s * dt
				head.position = Vector3((0.04 * sin(2.4 * t)).toFloat(), phY, 0f)
				head.setRotation(EulerAngles(EulerOrder.YZX, 0.25f, (0.18 * sin(2.1 * t)).toFloat(), 0f).toQuaternion().unit())
				hip.setRotation(
					EulerAngles(
						EulerOrder.YZX,
						(baseHipPitch + 0.16 * sin(4.5 * t)).toFloat(),
						(0.28 * cos(3.6 * t)).toFloat(),
						(0.18 * sin(5.4 * t)).toFloat(),
					).toQuaternion().unit(),
				)
				waist.setRotation(
					EulerAngles(
						EulerOrder.YZX,
						(baseWaistPitch + 0.16 * sin(5.1 * t)).toFloat(),
						(0.30 * cos(4.1 * t)).toFloat(),
						(0.18 * sin(6.1 * t)).toFloat(),
					).toQuaternion().unit(),
				)
				chest.setRotation(
					EulerAngles(
						EulerOrder.YZX,
						(baseChestPitch + 0.12 * sin(4.2 * t)).toFloat(),
						(0.22 * cos(3.3 * t)).toFloat(),
						(0.14 * sin(5.0 * t)).toFloat(),
					).toQuaternion().unit(),
				)
				lTh.setRotation(EulerAngles(EulerOrder.YZX, lThPitch, 0f, 0f).toQuaternion().unit())
				rTh.setRotation(EulerAngles(EulerOrder.YZX, rThPitch, 0f, 0f).toQuaternion().unit())
				lSh.setRotation(Quaternion.IDENTITY)
				rSh.setRotation(Quaternion.IDENTITY)
				for (tr in all) {
					if (tr !== head) tr.setAcceleration(Vector3.NULL)
				}
				est.updateFromSkeleton(skel, nowNs)
				nowNs += 10_000_000L
			}
			return nowNs
		}

		// 1. Flat lying posture (rHipY/rWaistY/rChY ~ 0.1 < 0.40/0.35/0.25) -> strictly blocked
		run {
			val (skel, all, est) = setupRig()
			try {
				val t1 = warmUpUpright(skel, all, est)
				stepPosture(
					skel, all, est, t1, steps = 400, phY = 0.25f,
					baseHipPitch = 1.48, baseWaistPitch = 1.50, baseChestPitch = 1.52,
					lThPitch = 1.50f, rThPitch = 1.50f,
				)
				assertEquals(0.0, (weightedDtFld.get(est) as DoubleArray)[0], 1e-12, "Flat lying must strictly block E0")
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}

		// 2. Seated horizontal-thigh posture (phY lowered, torso upright/bent, BOTH thighs horizontal -> max < 0.65 & min < 0.35) -> strictly blocked
		run {
			val (skel, all, est) = setupRig()
			try {
				val t1 = warmUpUpright(skel, all, est)
				stepPosture(
					skel, all, est, t1, steps = 400, phY = 1.10f,
					baseHipPitch = 0.30, baseWaistPitch = 0.35, baseChestPitch = 0.45,
					lThPitch = 1.48f, rThPitch = 1.45f,
				)
				assertEquals(0.0, (weightedDtFld.get(est) as DoubleArray)[0], 1e-12, "Seated horizontal thighs must strictly block E0")
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}

		// 3. HighDisturbanceFilter lyingProb >= 0.15 in an otherwise admissible bend -> strictly blocked
		run {
			val (skel, all, est) = setupRig()
			try {
				val t1 = warmUpUpright(skel, all, est)
				val hd = skel.ikHeadingManager.highDisturbanceFilter
				pLyingFld.setDouble(hd, 0.20)
				assertTrue(hd.getLyingProb() >= 0.15)
				stepPosture(
					skel, all, est, t1, steps = 300, phY = 1.05f,
					baseHipPitch = 0.78, baseWaistPitch = 0.86, baseChestPitch = 0.88,
					lThPitch = 0.95f, rThPitch = 0.95f,
				)
				assertEquals(0.0, (weightedDtFld.get(est) as DoubleArray)[0], 1e-12, "lyingProb >= 0.15 must strictly block E0")
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}

		// 4. Active disturbance on HIP/WAIST (curW < 0.95 & slotDamped) + 0.60 s SVF4 cooldown guard + reset hygiene
		val cooldownFld = OnlineTrackerPositionEstimator::class.java
			.getDeclaredField("e0DisturbCooldownS")
			.apply { isAccessible = true }
		run {
			val (skel, all, est) = setupRig()
			try {
				val t1 = warmUpUpright(skel, all, est)
				val hd = skel.ikHeadingManager.highDisturbanceFilter
				val curW = curWFld.get(hd) as DoubleArray
				val slotDamped = slotDampedFld.get(hd) as BooleanArray

				// 4a. HIP weight dip (curW[0] = 0.90 < 0.95) in valid bend -> strictly blocked
				curW[0] = 0.90
				val t2 = stepPosture(
					skel, all, est, t1, steps = 150, phY = 1.05f,
					baseHipPitch = 0.78, baseWaistPitch = 0.86, baseChestPitch = 0.88,
					lThPitch = 0.95f, rThPitch = 0.95f, tOffset = 0.0,
				)
				assertEquals(0.0, (weightedDtFld.get(est) as DoubleArray)[0], 1e-12, "HIP hdWeight < 0.95 must strictly block E0")

				// 4b. WAIST slotDamped = true (curW restored) -> strictly blocked & refreshes cooldown
				curW[0] = 1.0
				slotDamped[1] = true
				assertTrue(hd.isSlotDisturbed(1))
				val t3 = stepPosture(
					skel, all, est, t2, steps = 100, phY = 1.05f,
					baseHipPitch = 0.78, baseWaistPitch = 0.86, baseChestPitch = 0.88,
					lThPitch = 0.95f, rThPitch = 0.95f, tOffset = 1.50,
				)
				assertEquals(0.0, (weightedDtFld.get(est) as DoubleArray)[0], 1e-12, "WAIST isSlotDisturbed must strictly block E0")

				// 4c. Disturbance clears -> must remain strictly blocked through 0.55 s (< 0.60 s cooldown)
				slotDamped[1] = false
				assertFalse(hd.isSlotDisturbed(0) || hd.isSlotDisturbed(1))
				val t4 = stepPosture(
					skel, all, est, t3, steps = 55, phY = 1.05f,
					baseHipPitch = 0.78, baseWaistPitch = 0.86, baseChestPitch = 0.88,
					lThPitch = 0.95f, rThPitch = 0.95f, tOffset = 2.50,
				)
				assertEquals(
					0.0,
					(weightedDtFld.get(est) as DoubleArray)[0],
					1e-12,
					"E0 must remain strictly blocked during 0.60 s post-disturbance cooldown (at 0.55 s)",
				)

				// 4d. After cooldown expires (> 0.60 s clean bend), E0 resumes cleanly at 0.25x weight
				stepPosture(
					skel, all, est, t4, steps = 200, phY = 1.05f,
					baseHipPitch = 0.78, baseWaistPitch = 0.86, baseChestPitch = 0.88,
					lThPitch = 0.95f, rThPitch = 0.95f, tOffset = 3.05,
				)
				assertTrue(
					(weightedDtFld.get(est) as DoubleArray)[0] > 0.2,
					"E0 must resume learning cleanly after 0.60 s cooldown expires, got ${(weightedDtFld.get(est) as DoubleArray)[0]}",
				)

				// 4e. Reset hygiene clears disturbance cooldown cleanly
				cooldownFld.setDouble(est, 0.50)
				est.onYawReset()
				assertEquals(0.0, cooldownFld.getDouble(est), 1e-12, "onYawReset must clear e0DisturbCooldownS")
				cooldownFld.setDouble(est, 0.50)
				est.resetCold()
				assertEquals(0.0, cooldownFld.getDouble(est), 1e-12, "resetCold must clear e0DisturbCooldownS")
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}

		// 5. Extreme forward lumbar fold (chest pitch > 60 deg -> rChY < 0.50) -> strictly blocked
		run {
			val (skel, all, est) = setupRig()
			try {
				val t1 = warmUpUpright(skel, all, est)
				stepPosture(
					skel, all, est, t1, steps = 300, phY = 1.05f,
					baseHipPitch = 0.75, baseWaistPitch = 0.85, baseChestPitch = 1.25,
					lThPitch = 0.95f, rThPitch = 0.95f,
				)
				assertEquals(
					0.0,
					(weightedDtFld.get(est) as DoubleArray)[0],
					1e-12,
					"Extreme forward lumbar fold (rChY < 0.50) must strictly block E0",
				)
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}
	}
}

package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator
import dev.slimevr.tracking.processor.ik.IkHeadingConfigManager
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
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
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Path
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

class Session020547BugfixTest {

	companion object {
		private val REC_020547 = File(
			"E:/Development/SlimeVR/Inverse Kinematic Heading Recovery/sessions_highrate/rec_2026-11-25_020547.slimebin",
		)
		private const val HEADER_BYTES = 32
		private const val REC_BYTES = 776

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

		private fun rollZ(deg: Double): Quaternion {
			val r = Math.toRadians(deg) * 0.5
			return Quaternion(cos(r).toFloat(), 0f, 0f, sin(r).toFloat())
		}

		private fun makeFullSkeleton(allowReset: Boolean = false): Pair<HumanSkeleton, Map<TrackerPosition, Tracker>> {
			val map = LinkedHashMap<TrackerPosition, Tracker>()
			val list = ArrayList<Tracker>()
			FULL_9_IMU_PLUS_HEAD.forEachIndexed { idx, pos ->
				val isHmd = (pos == TrackerPosition.HEAD)
				val t = Tracker(
					device = null,
					id = idx,
					name = "s020547_$pos",
					displayName = "S020547 $pos",
					trackerPosition = pos,
					hasPosition = isHmd,
					hasRotation = true,
					hasAcceleration = !isHmd,
					isHmd = isHmd,
					isComputed = false,
					allowReset = allowReset && !isHmd,
					allowMounting = allowReset && !isHmd,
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
	fun testFix1_ChestVisualAnchorOnSternumInsideChestBone(@TempDir tmpDir: Path) {
		val (skel, _) = makeFullSkeleton()
		skel.updatePose()
		val mgr = IkHeadingManager(skel, configPath = tmpDir.resolve("ik_heading_config.yml"), startBackgroundWorker = false)
		try {
			val chestLen = NIKKI_OFFSETS[SkeletonConfigOffsets.CHEST]!!.toDouble()
			// 1. Unlearned fallback: chest box sits at -0.5 * chestLen (~-0.100 m), NOT -0.5 * (upperChest + chest) (-0.200 m)!
			val snapFallback = mgr.forceRefreshSnapshot()
			val chFallback = snapFallback.trackerVisuals.first { it.bodyPart == "CHEST" }
			assertEquals(-0.5 * chestLen, chFallback.localOffsetMeters[1], 1e-4)

			// 2. Learned warm-start offsets: WAIST->CHEST u_c.y = -0.125 m (12.5 cm above waist-chest joint)
			val offsets = LinkedHashMap(mgr.trackerPositionEstimator.exportOffsetsMap())
			offsets["WAIST->CHEST"] = listOf(0.0, 0.092, 0.0, 0.0, -0.125, 0.100)
			assertTrue(mgr.trackerPositionEstimator.loadWarmStart(offsets))

			val snapLearned = mgr.forceRefreshSnapshot()
			val chLearned = snapLearned.trackerVisuals.first { it.bodyPart == "CHEST" }
			val expectedLocalY = -chestLen - (-0.125) // -0.07491 m (sternum), NOT -0.2748 m (belly button!)
			assertEquals(expectedLocalY, chLearned.localOffsetMeters[1], 1e-4)

			val chestHeadY = skel.chestBone.getPosition().y.toDouble()
			val waistJointY = skel.chestBone.getTailPosition().y.toDouble()
			assertTrue(
				chLearned.worldPos[1] in waistJointY..chestHeadY,
				"Chest visual worldY=${chLearned.worldPos[1]} must sit inside [$waistJointY, $chestHeadY]!",
			)
		} finally {
			mgr.shutdown()
		}
	}

	@Test
	fun testFix2_TrackerPositionEstimatorEivGuardAndAnatomicalBoundsOnReal020547SquatsOnly() {
		// 1. Config validator rejects inverted / in-joint anatomical signs while accepting valid defaults
		val idValid = OnlineTrackerPositionEstimator()
		val validMap = idValid.exportOffsetsMap()
		assertTrue(IkHeadingConfigManager.isValidSavedStrapOffsets(validMap))

		val badShin = LinkedHashMap(validMap).apply {
			this["L_TH->L_SH"] = listOf(0.0, -0.20, 0.0, 0.0, -0.05, 0.0) // shin inverted above knee!
		}
		assertFalse(IkHeadingConfigManager.isValidSavedStrapOffsets(badShin))

		val badChest = LinkedHashMap(validMap).apply {
			this["WAIST->CHEST"] = listOf(0.0, 0.09, 0.0, 0.0, +0.05, 0.0) // chest inverted below waist-chest joint!
		}
		assertFalse(IkHeadingConfigManager.isValidSavedStrapOffsets(badChest))

		// 2. Real rec_2026-11-25_020547.slimebin (0..45 s squats-only): shins must NOT EIV-shrink to 17-19 cm!
		assumeTrue(REC_020547.exists(), "Local recording not present: ${REC_020547.path}")
		val slice = Session10HardeningTest.loadSlimebinSlice(REC_020547, 0.0, 45.0, stride = 1)
		assertTrue(slice.t.size > 1000)

		val id = OnlineTrackerPositionEstimator()
		id.setNominalPriors(
			upperChestLen = NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble(),
			chestLen = NIKKI_OFFSETS[SkeletonConfigOffsets.CHEST]!!.toDouble(),
			waistLen = NIKKI_OFFSETS[SkeletonConfigOffsets.WAIST]!!.toDouble(),
			hipLen = NIKKI_OFFSETS[SkeletonConfigOffsets.HIP]!!.toDouble(),
			upperLegLen = NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble(),
			lowerLegLen = NIKKI_OFFSETS[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble(),
			upperArmLen = NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_ARM]!!.toDouble(),
			hipsWidth = NIKKI_OFFSETS[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble(),
			shouldersWidth = NIKKI_OFFSETS[SkeletonConfigOffsets.SHOULDERS_WIDTH]!!.toDouble(),
		)

		val pHmd3 = DoubleArray(3)
		for (i in 1 until slice.t.size) {
			val dt = slice.t[i] - slice.t[i - 1]
			if (dt <= 0.0 || dt > 0.15) continue
			if (slice.rc[i] != slice.rc[i - 1]) {
				id.onYawReset()
				continue
			}
			val ph = slice.pHmd[i]
			pHmd3[0] = ph.x.toDouble()
			pHmd3[1] = ph.y.toDouble()
			pHmd3[2] = ph.z.toDouble()
			id.stepDirectGuarded(
				dt = dt,
				aWorld9x3 = slice.aWorldAll[i],
				rAdj9x9 = slice.rAdjAll[i],
				pHmd3 = pHmd3,
				qHmd = slice.qHmd[i],
			)
		}
		id.solveAndCheckGreen(slice.t.last())
		val uLsh = DoubleArray(6)
		val uRsh = DoubleArray(6)
		val uCh = DoubleArray(6)
		id.copyEdgeU(4, uLsh)
		id.copyEdgeU(5, uRsh)
		id.copyEdgeU(1, uCh)
		println(
			"[Fix2 020547 0..45s] L_SH u_c.y=${"%.4f".format(uLsh[4])} m, R_SH u_c.y=${"%.4f".format(uRsh[4])} m, " +
				"CHEST u_c.y=${"%.4f".format(uCh[4])} m",
		)
		assertTrue(uLsh[4] >= 0.21, "L_SH u_c.y EIV-shrank too low during 020547 squats-only: ${uLsh[4]} m")
		assertTrue(uRsh[4] >= 0.21, "R_SH u_c.y EIV-shrank too low during 020547 squats-only: ${uRsh[4]} m")
		assertTrue(uCh[4] <= -0.15 * NIKKI_OFFSETS[SkeletonConfigOffsets.CHEST]!!, "CHEST u_c.y violated axial bound: ${uCh[4]} m")
	}

	@Test
	fun testFix3_ContinuousMountingReal020547Stays9of9AndStandingArmRaisesVs3dCircles() {
		// Part A: Real rec_2026-11-25_020547.slimebin (squats + arm raises -> 3D circles -> walk)
		assumeTrue(REC_020547.exists(), "Local recording not present: ${REC_020547.path}")
		val bytes = REC_020547.readBytes()
		val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
		val nTotal = (bytes.size - HEADER_BYTES) / REC_BYTES
		val t0Ns = bb.getLong(HEADER_BYTES)

		val (skelReal, tReal) = makeFullSkeleton(allowReset = true)
		val imuPosOrder = FULL_9_IMU_PLUS_HEAD.drop(1)
		val calReal = ContinuousMountingCalibrator()
		calReal.start(t0Ns)

		var readyAt35 = 0
		var readyAt45 = 0
		var readyAtEnd = 0
		for (i in 0 until nTotal) {
			val base = HEADER_BYTES + i * REC_BYTES
			val tsNs = bb.getLong(base)
			val tSec = (tsNs - t0Ns) * 1e-9
			tReal[TrackerPosition.HEAD]!!.position = Vector3(bb.getFloat(base + 24), bb.getFloat(base + 28), bb.getFloat(base + 32))
			tReal[TrackerPosition.HEAD]!!.setRotation(
				Quaternion(bb.getFloat(base + 48), bb.getFloat(base + 36), bb.getFloat(base + 40), bb.getFloat(base + 44)).unit(),
			)
			for (j in 0 until 9) {
				val o = base + 120 + j * 48
				tReal[imuPosOrder[j]]!!.setRotation(
					Quaternion(bb.getFloat(o + 12), bb.getFloat(o + 0), bb.getFloat(o + 4), bb.getFloat(o + 8)).unit(),
				)
				tReal[imuPosOrder[j]]!!.setAcceleration(
					Vector3(bb.getFloat(o + 32), bb.getFloat(o + 36), bb.getFloat(o + 40)),
				)
			}
			calReal.tickFromSkeleton(skelReal, tsNs)
			val rCnt = calReal.snapshot().confidentCount
			if (tSec in 34.9..35.1) readyAt35 = rCnt
			if (tSec in 44.9..45.1) readyAt45 = rCnt
			readyAtEnd = rCnt
		}
		val resReal = calReal.stopAndSolve()
		val confCount = resReal.confident.count { it }
		println(
			"[Fix3 020547] live ready: t=35s -> $readyAt35/9, t=45s (post-circles) -> $readyAt45/9, " +
				"end (post-walk) -> $readyAtEnd/9 | solved confident=$confCount/9",
		)
		assertEquals(9, readyAt35, "Expected 9/9 ready after squats + arm raises (t=35s)")
		assertEquals(9, readyAt45, "Expected 9/9 ready latched across 3D arm circles (t=45s)")
		assertEquals(9, readyAtEnd, "Expected 9/9 ready latched across walking (end)")
		assertEquals(9, confCount, "Expected 9/9 confident solved on real 020547")

		// Part B1: Synthetic standing-only planar arm raises (arms 0 deg during squat, then raised straight forward while standing!)
		val (skelArm, tArm) = makeFullSkeleton(allowReset = true)
		val calArm = ContinuousMountingCalibrator()
		var tNs = 1_000_000_000L
		calArm.start(tNs)
		// 3.0 s quiet stand -> CAPTURING
		for (i in 0 until 150) {
			tArm[TrackerPosition.HEAD]!!.position = Vector3(0f, 1.65f, 0f)
			for (tr in tArm.values) tr.setRotation(Quaternion.IDENTITY)
			calArm.tickFromSkeleton(skelArm, tNs)
			tNs += 20_000_000L
		}
		assertEquals(ContinuousMountingCalibrator.State.CAPTURING, calArm.state)
		// 3.0 s squat with arms completely STILL (0 deg)
		for (i in 0 until 150) {
			val p = sin(PI * i / 150.0)
			tArm[TrackerPosition.HEAD]!!.position = Vector3(0f, (1.65 - 0.28 * p).toFloat(), 0f)
			tArm[TrackerPosition.HIP]!!.setRotation(pitchX(25.0 * p))
			tArm[TrackerPosition.WAIST]!!.setRotation(pitchX(28.0 * p))
			tArm[TrackerPosition.CHEST]!!.setRotation(pitchX(32.0 * p))
			tArm[TrackerPosition.LEFT_UPPER_LEG]!!.setRotation(pitchX(-42.0 * p))
			tArm[TrackerPosition.RIGHT_UPPER_LEG]!!.setRotation(pitchX(-42.0 * p))
			tArm[TrackerPosition.LEFT_LOWER_LEG]!!.setRotation(pitchX(26.0 * p))
			tArm[TrackerPosition.RIGHT_LOWER_LEG]!!.setRotation(pitchX(26.0 * p))
			tArm[TrackerPosition.LEFT_UPPER_ARM]!!.setRotation(Quaternion.IDENTITY)
			tArm[TrackerPosition.RIGHT_UPPER_ARM]!!.setRotation(Quaternion.IDENTITY)
			calArm.tickFromSkeleton(skelArm, tNs)
			tNs += 20_000_000L
		}
		// 3.0 s standing planar arm raises (+50 deg forward pitch, legs & torso upright)
		for (i in 0 until 150) {
			val p = sin(PI * i / 150.0)
			tArm[TrackerPosition.HEAD]!!.position = Vector3(0f, 1.65f, 0f)
			for (pos in listOf(
				TrackerPosition.HIP,
				TrackerPosition.WAIST,
				TrackerPosition.CHEST,
				TrackerPosition.LEFT_UPPER_LEG,
				TrackerPosition.RIGHT_UPPER_LEG,
				TrackerPosition.LEFT_LOWER_LEG,
				TrackerPosition.RIGHT_LOWER_LEG,
			)) {
				tArm[pos]!!.setRotation(Quaternion.IDENTITY)
			}
			tArm[TrackerPosition.LEFT_UPPER_ARM]!!.setRotation(pitchX(50.0 * p))
			tArm[TrackerPosition.RIGHT_UPPER_ARM]!!.setRotation(pitchX(50.0 * p))
			calArm.tickFromSkeleton(skelArm, tNs)
			tNs += 20_000_000L
		}
		val resArm = calArm.stopAndSolve()
		assertTrue(resArm.confident[7] && resArm.confident[8], "Standing planar arm raises must solve both upper arms cleanly")
		assertEquals(9, resArm.confident.count { it }, "Expected 9/9 confident with squat + standing planar arm raises")

		// Part B2: Pure isotropic 3D arm circles (NO planar arm raise) MUST still be rejected!
		val (skelCirc, tCirc) = makeFullSkeleton(allowReset = true)
		val calCirc = ContinuousMountingCalibrator()
		tNs = 1_000_000_000L
		calCirc.start(tNs)
		for (i in 0 until 150) {
			tCirc[TrackerPosition.HEAD]!!.position = Vector3(0f, 1.65f, 0f)
			for (tr in tCirc.values) tr.setRotation(Quaternion.IDENTITY)
			calCirc.tickFromSkeleton(skelCirc, tNs)
			tNs += 20_000_000L
		}
		// Squat with arms still
		for (i in 0 until 150) {
			val p = sin(PI * i / 150.0)
			tCirc[TrackerPosition.HEAD]!!.position = Vector3(0f, (1.65 - 0.28 * p).toFloat(), 0f)
			tCirc[TrackerPosition.HIP]!!.setRotation(pitchX(25.0 * p))
			tCirc[TrackerPosition.WAIST]!!.setRotation(pitchX(28.0 * p))
			tCirc[TrackerPosition.CHEST]!!.setRotation(pitchX(32.0 * p))
			tCirc[TrackerPosition.LEFT_UPPER_LEG]!!.setRotation(pitchX(-42.0 * p))
			tCirc[TrackerPosition.RIGHT_UPPER_LEG]!!.setRotation(pitchX(-42.0 * p))
			tCirc[TrackerPosition.LEFT_LOWER_LEG]!!.setRotation(pitchX(26.0 * p))
			tCirc[TrackerPosition.RIGHT_LOWER_LEG]!!.setRotation(pitchX(26.0 * p))
			calCirc.tickFromSkeleton(skelCirc, tNs)
			tNs += 20_000_000L
		}
		// Standing isotropic 3D arm circles (2 full revolutions at 35 deg cone -> planarity ~ 1.0 < 3.0)
		for (i in 0 until 160) {
			val ang = 2.0 * PI * 2.0 * i / 160.0
			val qCirc = (pitchX(35.0 * cos(ang)) * rollZ(35.0 * sin(ang))).unit()
			tCirc[TrackerPosition.HEAD]!!.position = Vector3(0f, 1.65f, 0f)
			for (pos in listOf(
				TrackerPosition.HIP,
				TrackerPosition.WAIST,
				TrackerPosition.CHEST,
				TrackerPosition.LEFT_UPPER_LEG,
				TrackerPosition.RIGHT_UPPER_LEG,
				TrackerPosition.LEFT_LOWER_LEG,
				TrackerPosition.RIGHT_LOWER_LEG,
			)) {
				tCirc[pos]!!.setRotation(Quaternion.IDENTITY)
			}
			tCirc[TrackerPosition.LEFT_UPPER_ARM]!!.setRotation(qCirc)
			tCirc[TrackerPosition.RIGHT_UPPER_ARM]!!.setRotation(qCirc)
			calCirc.tickFromSkeleton(skelCirc, tNs)
			tNs += 20_000_000L
		}
		val resCirc = calCirc.stopAndSolve()
		assertFalse(resCirc.confident[7], "Pure isotropic 3D arm circles must be rejected for L_UPPER_ARM")
		assertFalse(resCirc.confident[8], "Pure isotropic 3D arm circles must be rejected for R_UPPER_ARM")
		assertEquals(7, resCirc.confident.count { it }, "Body/legs should still solve 7/9 while rejecting 3D-circle arms")
	}
}

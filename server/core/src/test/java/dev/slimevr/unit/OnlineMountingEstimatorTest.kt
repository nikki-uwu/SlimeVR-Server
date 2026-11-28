package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.config.SkeletonConfigToggles
import dev.slimevr.tracking.processor.ik.IkHeadingConfig
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineMountingEstimator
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
import java.io.BufferedInputStream
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.asin
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin

class OnlineMountingEstimatorTest {

	companion object {
		private const val RAD_TO_DEG = 180.0 / PI
		private const val DEG_TO_RAD = PI / 180.0

		private val REC_060149 = File(
			"E:/Development/SlimeVR/Inverse Kinematic Heading Recovery/sessions_highrate/rec_2026-11-28_060149.slimebin",
		)
		private val REC_105837 = File(
			"E:/Development/SlimeVR/Inverse Kinematic Heading Recovery/sessions_highrate/rec_2026-11-23_105837.slimebin",
		)
		private val REC_065729 = File(
			"E:/Development/SlimeVR/Inverse Kinematic Heading Recovery/sessions_highrate/rec_2026-11-27_065729.slimebin",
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
			SkeletonConfigOffsets.FOOT_SHIFT to 0.05f,
			SkeletonConfigOffsets.UPPER_ARM to 0.31701f,
			SkeletonConfigOffsets.LOWER_ARM to 0.29422f,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.26f,
			SkeletonConfigOffsets.SHOULDERS_WIDTH to 0.35f,
		)
	}

	private fun rotYMat(rad: Double): DoubleArray {
		val c = cos(rad)
		val s = sin(rad)
		return doubleArrayOf(
			c, 0.0, s,
			0.0, 1.0, 0.0,
			-s, 0.0, c,
		)
	}

	private fun mul3(a: DoubleArray, b: DoubleArray): DoubleArray {
		val out = DoubleArray(9)
		for (r in 0..2) {
			for (c in 0..2) {
				out[r * 3 + c] =
					a[r * 3 + 0] *
					b[0 * 3 + c] +
					a[r * 3 + 1] *
					b[1 * 3 + c] +
					a[r * 3 + 2] *
					b[2 * 3 + c]
			}
		}
		return out
	}

	private fun quatFromMat3(m: DoubleArray): Quaternion = IkMath.mat3ToQuat(m)

	private fun quatRightMulY(q: Quaternion, rad: Double): Quaternion {
		val h = 0.5 * rad
		val qy = Quaternion(cos(h).toFloat(), 0f, sin(h).toFloat(), 0f)
		return (q * qy).unit()
	}

	private fun verticalYawRad(r: DoubleArray): Double = atan2(r[2] - r[6], r[0] + r[8])

	private fun replaySlimebin(
		file: File,
		estimator: OnlineMountingEstimator,
		maxSec: Double = Double.POSITIVE_INFINITY,
		injDeg: DoubleArray? = null,
		captureChestStartSec: Double = -1.0,
		captureChestEndSec: Double = -1.0,
		onStep: ((tSec: Double, chestMat: DoubleArray, estimator: OnlineMountingEstimator) -> Unit)? = null,
	) {
		val recBytes = 776
		val hdrBytes = 32
		val buf = ByteArray(recBytes)
		val bb = ByteBuffer.wrap(buf).order(ByteOrder.LITTLE_ENDIAN)

		val hmdPos = FloatArray(3)
		val hmdRot = FloatArray(4)
		val bodyRots = FloatArray(36)
		val bodyAccs = FloatArray(27)
		val bodyAges = FloatArray(9)
		val bodyValid = BooleanArray(9)
		val chMat = DoubleArray(9)

		var t0Ns = 0L
		var hasT0 = false
		var prevRc = 0
		var hasPrevRc = false

		BufferedInputStream(FileInputStream(file), 65536).use { bis ->
			val hdr = ByteArray(hdrBytes)
			var hRead = 0
			while (hRead < hdrBytes) {
				val r = bis.read(hdr, hRead, hdrBytes - hRead)
				if (r <= 0) break
				hRead += r
			}
			val totalRecs = ((file.length() - hdrBytes) / recBytes).toInt()
			for (f in 0 until totalRecs) {
				var rOff = 0
				while (rOff < recBytes) {
					val r = bis.read(buf, rOff, recBytes - rOff)
					if (r <= 0) break
					rOff += r
				}
				if (rOff < recBytes) break
				val nano = bb.getLong(0)
				if (!hasT0) {
					t0Ns = nano
					hasT0 = true
				}
				val tSec = (nano - t0Ns) * 1e-9
				if (tSec > maxSec) break

				val flags = bb.getInt(16)
				val rc = bb.getInt(20)
				if (hasPrevRc && rc != prevRc) {
					estimator.onYawOrRecenterPause()
				}
				prevRc = rc
				hasPrevRc = true

				val pauseTracking = ((flags ushr 25) and 1) != 0
				val natConn = ((flags ushr 12) and 1) != 0
				val hmdAge = bb.getFloat(52)
				val hmdValid = natConn && !pauseTracking && (hmdAge in 0f..50f)

				hmdPos[0] = bb.getFloat(24)
				hmdPos[1] = bb.getFloat(28)
				hmdPos[2] = bb.getFloat(32)
				hmdRot[0] = bb.getFloat(36)
				hmdRot[1] = bb.getFloat(40)
				hmdRot[2] = bb.getFloat(44)
				hmdRot[3] = bb.getFloat(48)

				for (j in 0 until 7) {
					val o = 120 + j * 48
					var qx = bb.getFloat(o + 16)
					var qy = bb.getFloat(o + 20)
					var qz = bb.getFloat(o + 24)
					var qw = bb.getFloat(o + 28)
					if (injDeg != null && abs(injDeg[j]) > 1e-6) {
						val qRot = quatRightMulY(Quaternion(qw, qx, qy, qz), injDeg[j] * DEG_TO_RAD)
						qx = qRot.x
						qy = qRot.y
						qz = qRot.z
						qw = qRot.w
					}
					bodyRots[j * 4 + 0] = qx
					bodyRots[j * 4 + 1] = qy
					bodyRots[j * 4 + 2] = qz
					bodyRots[j * 4 + 3] = qw
					bodyAccs[j * 3 + 0] = bb.getFloat(o + 32)
					bodyAccs[j * 3 + 1] = bb.getFloat(o + 36)
					bodyAccs[j * 3 + 2] = bb.getFloat(o + 40)
					bodyAges[j] = bb.getFloat(o + 44)
					bodyValid[j] = (((flags ushr (15 + j)) and 1) != 0) && !pauseTracking
				}
				val is6T = !bodyValid[1]

				estimator.ingestPreHeading(
					nowSec = tSec,
					hmdPos = hmdPos,
					hmdRot = hmdRot,
					hmdValid = hmdValid,
					bodyRots9 = bodyRots,
					bodyAccs9 = bodyAccs,
					bodyAgesMs9 = bodyAges,
					bodyValid9 = bodyValid,
					is6T = is6T,
				)

				if (onStep != null && tSec in captureChestStartSec..captureChestEndSec) {
					IkMath.quatToMat3(
						bodyRots[8].toDouble(),
						bodyRots[9].toDouble(),
						bodyRots[10].toDouble(),
						bodyRots[11].toDouble(),
						chMat,
						0,
					)
					onStep(tSec, chMat, estimator)
				}
			}
		}
	}

	private fun median(list: List<Double>): Double {
		if (list.isEmpty()) return 0.0
		val sorted = list.sorted()
		val mid = sorted.size / 2
		return if (sorted.size % 2 == 1) sorted[mid] else 0.5 * (sorted[mid - 1] + sorted[mid])
	}

	@Test
	fun testRightSideSo3SignParityUHatInvarianceAndZeroBoneStretch() {
		// 1. Exact SO(3) matrix parity: quatToMat3(q_meas * q_y(-m_hat)) == R_meas @ R_y(-m_hat)
		val qMeas = EulerAngles(EulerOrder.YZX, 0.42f, -0.87f, 0.25f).toQuaternion().unit()
		val mHatDeg = 14.35
		val mHatRad = mHatDeg * DEG_TO_RAD

		val rMeas = DoubleArray(9)
		IkMath.quatToMat3(qMeas, rMeas, 0)
		val rExpected = mul3(rMeas, rotYMat(-mHatRad))

		val qOut = quatRightMulY(qMeas, -mHatRad)
		val rActual = DoubleArray(9)
		IkMath.quatToMat3(qOut, rActual, 0)

		var maxMatErr = 0.0
		for (i in 0..8) {
			maxMatErr = max(maxMatErr, abs(rExpected[i] - rActual[i]))
		}
		assertTrue(maxMatErr < 1e-6, "SO(3) right-side R_y(-m_hat) sign parity failed: maxErr=$maxMatErr")

		// Verify u_hat invariance: R_corr @ (R_y(+m_hat) @ u_old) == R_meas @ u_old
		val uOld = doubleArrayOf(0.05, -0.18, 0.09)
		val rYp = rotYMat(+mHatRad)
		val uNew = doubleArrayOf(
			rYp[0] * uOld[0] + rYp[1] * uOld[1] + rYp[2] * uOld[2],
			rYp[3] * uOld[0] + rYp[4] * uOld[1] + rYp[5] * uOld[2],
			rYp[6] * uOld[0] + rYp[7] * uOld[1] + rYp[8] * uOld[2],
		)
		var maxUInvErr = 0.0
		for (row in 0..2) {
			val corrU = rActual[row * 3 + 0] * uNew[0] + rActual[row * 3 + 1] * uNew[1] + rActual[row * 3 + 2] * uNew[2]
			val measU = rMeas[row * 3 + 0] * uOld[0] + rMeas[row * 3 + 1] * uOld[1] + rMeas[row * 3 + 2] * uOld[2]
			maxUInvErr = max(maxUInvErr, abs(corrU - measU))
		}
		assertTrue(maxUInvErr < 1e-6, "u_hat invariance failed: $maxUInvErr")

		// 2. Full HumanSkeleton downstream check: 0.000000 mm bone stretch & exact bone rotation (incl. footShift rotationOffset!)
		fun mkTracker(id: Int, pos: TrackerPosition, isHmd: Boolean = false): Tracker = Tracker(
			device = null,
			id = id,
			name = "t-${pos.name}",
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

		val trackers = listOf(
			mkTracker(0, TrackerPosition.HEAD, isHmd = true),
			mkTracker(1, TrackerPosition.HIP),
			mkTracker(2, TrackerPosition.WAIST),
			mkTracker(3, TrackerPosition.CHEST),
			mkTracker(4, TrackerPosition.LEFT_UPPER_LEG),
			mkTracker(5, TrackerPosition.RIGHT_UPPER_LEG),
			mkTracker(6, TrackerPosition.LEFT_LOWER_LEG),
			mkTracker(7, TrackerPosition.RIGHT_LOWER_LEG),
		)
		val hpm = HumanPoseManager(trackers, NIKKI_OFFSETS)
		val skel = hpm.skeleton
		skel.legTweaks.enabled = false
		skel.analyticalSpine.enabled = false
		skel.updateToggleState(SkeletonConfigToggles.EXTENDED_KNEE_MODEL, true)
		skel.updateToggleState(SkeletonConfigToggles.ENFORCE_CONSTRAINTS, false)

		try {
			val qRawChest = EulerAngles(EulerOrder.YZX, -0.35f, 0.55f, 0.18f).toQuaternion().unit()
			val qRawShinL = EulerAngles(EulerOrder.YZX, 0.28f, -0.41f, -0.15f).toQuaternion().unit()
			trackers[3].setRotation(qRawChest)
			trackers[6].setRotation(qRawShinL)

			val testOffsets = floatArrayOf(5f, -4f, 14.35f, -12f, 8f, -15f, 11f)
			skel.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(autoHeadingEnabled = false, rigidSpineIkEnabled = false, poseDisagreementGuardEnabled = false, onlineMountingEnabled = true),
			)
			skel.ikHeadingManager.onlineMounting.setOffsetsDegForTest(testOffsets)
			skel.updatePose()

			// Hard Law #4: raw tracker untouched
			assertEquals(qRawChest, trackers[3].getRotation())
			assertEquals(qRawShinL, trackers[6].getRotation())

			// Verify chest bone & left shin bone (with non-identity footShift rotationOffset!) match R_meas @ R_y(-m_hat)
			val qChestBone = (skel.chestBone.getGlobalRotation() * skel.chestBone.rotationOffset.inv()).unit()
			val qChestExp = quatRightMulY(qRawChest, -testOffsets[2] * DEG_TO_RAD)
			val angErrChest = 2.0 * acos(abs((qChestBone.inv() * qChestExp).w.toDouble()).coerceIn(0.0, 1.0)) * RAD_TO_DEG
			assertTrue(angErrChest < 1e-4, "Chest bone rotation mismatch: $angErrChest deg")

			val qShinLBone = (skel.leftLowerLegBone.getGlobalRotation() * skel.leftLowerLegBone.rotationOffset.inv()).unit()
			val qShinLExp = quatRightMulY(qRawShinL, -testOffsets[5] * DEG_TO_RAD)
			val angErrShinL = 2.0 * acos(abs((qShinLBone.inv() * qShinLExp).w.toDouble()).coerceIn(0.0, 1.0)) * RAD_TO_DEG
			assertTrue(angErrShinL < 1e-4, "Left shin bone rotation mismatch: $angErrShinL deg")

			// Hard Law #1: 0.000000 mm bone stretch across all bones
			val bones = arrayOf(
				skel.headBone, skel.neckBone, skel.upperChestBone, skel.chestBone,
				skel.waistBone, skel.hipBone, skel.leftHipBone, skel.rightHipBone,
				skel.leftUpperLegBone, skel.leftKneeTrackerBone, skel.leftLowerLegBone,
				skel.rightUpperLegBone, skel.rightKneeTrackerBone, skel.rightLowerLegBone,
			)
			var maxStretchMm = 0.0
			for (b in bones) {
				maxStretchMm = max(maxStretchMm, abs((b.getTailPosition() - b.getPosition()).len() - b.length).toDouble() * 1000.0)
			}
			assertTrue(maxStretchMm < 1e-4, "Bone stretch violation: $maxStretchMm mm")

			// Lifecycle checks: onYawReset preserves onlineMounting; onFullReset / onMountingReset clears it
			skel.ikHeadingManager.onYawReset()
			assertEquals(14.35f, skel.ikHeadingManager.onlineMounting.offsetsDeg[2], 1e-3f)
			skel.ikHeadingManager.onMountingReset()
			assertEquals(0.0f, skel.ikHeadingManager.onlineMounting.offsetsDeg[2], 1e-5f)
			skel.ikHeadingManager.onlineMounting.setOffsetsDegForTest(testOffsets)
			skel.ikHeadingManager.onFullReset()
			assertEquals(0.0f, skel.ikHeadingManager.onlineMounting.offsetsDeg[2], 1e-5f)
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testReplay060149CutsChestBendRoll() {
		assumeTrue(REC_060149.exists(), "Skipping 060149 replay: ${REC_060149.absolutePath} not found")
		val est = OnlineMountingEstimator()
		val rollBeforeAtan = ArrayList<Double>()
		val rollAfterAtan = ArrayList<Double>()
		val rollBeforeAsin = ArrayList<Double>()
		val rollAfterAsin = ArrayList<Double>()
		val cos14 = cos(14.0 * DEG_TO_RAD)

		replaySlimebin(
			REC_060149,
			est,
			captureChestStartSec = 67.0,
			captureChestEndSec = 77.5,
		) { _, chMat, curEst ->
			if (chMat[4] < cos14) {
				val oyRaw = verticalYawRad(chMat)
				val chRaw = mul3(rotYMat(-oyRaw), chMat)
				rollBeforeAtan.add(abs(atan2(chRaw[1], chRaw[4]) * RAD_TO_DEG))
				rollBeforeAsin.add(abs(asin(chRaw[1].coerceIn(-1.0, 1.0)) * RAD_TO_DEG))

				val mHatChRad = curEst.offsetsDeg[OnlineMountingEstimator.SLOT_CHEST] * DEG_TO_RAD
				val rCorr = mul3(chMat, rotYMat(-mHatChRad))
				val oyCorr = verticalYawRad(rCorr)
				val chCorr = mul3(rotYMat(-oyCorr), rCorr)
				rollAfterAtan.add(abs(atan2(chCorr[1], chCorr[4]) * RAD_TO_DEG))
				rollAfterAsin.add(abs(asin(chCorr[1].coerceIn(-1.0, 1.0)) * RAD_TO_DEG))
			}
		}

		val offs = est.offsetsDeg
		val medBeforeAtan = median(rollBeforeAtan)
		val medAfterAtan = median(rollAfterAtan)
		val medBeforeAsin = median(rollBeforeAsin)
		val medAfterAsin = median(rollAfterAsin)

		println(
			"[060149] acc=${"%.2f".format(est.acceptedSec)}s act=${"%.2f".format(est.activeStandingSec)}s " +
				"offs=${offs.joinToString(",") { "%+.2f".format(it) }} " +
				"atan2=${"%.2f".format(medBeforeAtan)}->${"%.2f".format(medAfterAtan)} " +
				"asin=${"%.2f".format(medBeforeAsin)}->${"%.2f".format(medAfterAsin)}",
		)

		assertTrue(rollBeforeAtan.size >= 50, "Expected >= 50 bent frames in 060149, got ${rollBeforeAtan.size}")
		assertTrue(offs[OnlineMountingEstimator.SLOT_HIP] > 3.0f, "Expected HIP offset > 3 deg on 060149, got ${offs[0]}")
		assertTrue(offs[OnlineMountingEstimator.SLOT_WAIST] > 3.0f, "Expected WAIST offset > 3 deg on 060149, got ${offs[1]}")
		assertTrue(offs[OnlineMountingEstimator.SLOT_CHEST] > 2.0f, "Expected CHEST offset > 2 deg on 060149, got ${offs[2]}")
		assertTrue(
			medAfterAtan < medBeforeAtan * 0.5 && medAfterAtan < 3.6,
			"Expected CHEST atan2 bend roll cut sharply ($medBeforeAtan -> $medAfterAtan deg)",
		)
		assertTrue(
			medAfterAsin < medBeforeAsin * 0.5 && medAfterAsin < 1.8,
			"Expected CHEST asin bend roll cut sharply ($medBeforeAsin -> $medAfterAsin deg)",
		)
	}

	@Test
	fun testReplay105837CleanAndSyntheticRecovery() {
		assumeTrue(REC_105837.exists(), "Skipping 105837 replay: ${REC_105837.absolutePath} not found")

		// 1. Clean sham: chest & legs stay tight
		val estClean = OnlineMountingEstimator()
		replaySlimebin(REC_105837, estClean)
		val cleanOffs = estClean.offsetsDeg
		assertTrue(abs(cleanOffs[OnlineMountingEstimator.SLOT_CHEST]) <= 2.0f, "Clean 105837 CHEST drifted: ${cleanOffs[2]}")
		assertTrue(abs(cleanOffs[OnlineMountingEstimator.SLOT_L_TH]) <= 1.0f, "Clean 105837 L_TH drifted: ${cleanOffs[3]}")
		assertTrue(abs(cleanOffs[OnlineMountingEstimator.SLOT_R_TH]) <= 1.0f, "Clean 105837 R_TH drifted: ${cleanOffs[4]}")
		assertTrue(abs(cleanOffs[OnlineMountingEstimator.SLOT_L_SH]) <= 3.0f, "Clean 105837 L_SH drifted: ${cleanOffs[5]}")
		assertTrue(abs(cleanOffs[OnlineMountingEstimator.SLOT_R_SH]) <= 3.0f, "Clean 105837 R_SH drifted: ${cleanOffs[6]}")

		// 2. Synthetic offsets (+12 deg CHEST, -15 deg L_TH, +15 deg L_SH)
		val estInj = OnlineMountingEstimator()
		val inj = doubleArrayOf(0.0, 0.0, +12.0, -15.0, 0.0, +15.0, 0.0)
		replaySlimebin(REC_105837, estInj, injDeg = inj)
		val injOffs = estInj.offsetsDeg
		assertEquals(12.0, injOffs[OnlineMountingEstimator.SLOT_CHEST].toDouble(), 2.5, "CHEST +12 recovery: ${injOffs[2]}")
		assertEquals(-15.0, injOffs[OnlineMountingEstimator.SLOT_L_TH].toDouble(), 2.5, "L_TH -15 recovery: ${injOffs[3]}")
		assertEquals(15.0, injOffs[OnlineMountingEstimator.SLOT_L_SH].toDouble(), 3.0, "L_SH +15 recovery: ${injOffs[5]}")

		// Reset clears cleanly to 0.0
		estInj.reset()
		for (k in 0 until OnlineMountingEstimator.NUM_SLOTS) {
			assertEquals(0.0f, estInj.offsetsDeg[k], 1e-6f)
		}
		assertEquals(0.0, estInj.acceptedSec, 1e-6)
	}

	@Test
	fun testReplay065729BedLyingZeroDriftHold() {
		assumeTrue(REC_065729.exists(), "Skipping 065729 replay: ${REC_065729.absolutePath} not found")
		val est = OnlineMountingEstimator()
		var capturedStart = false
		val bedStartOffs = FloatArray(OnlineMountingEstimator.NUM_SLOTS)
		val bedMaxDm = DoubleArray(OnlineMountingEstimator.NUM_SLOTS)

		replaySlimebin(
			REC_065729,
			est,
			maxSec = 1605.0,
			captureChestStartSec = 1170.0,
			captureChestEndSec = 1600.0,
		) { tSec, _, curEst ->
			val cur = curEst.offsetsDeg
			if (!capturedStart && tSec >= 1170.0) {
				System.arraycopy(cur, 0, bedStartOffs, 0, OnlineMountingEstimator.NUM_SLOTS)
				capturedStart = true
			} else if (capturedStart) {
				for (k in 0 until OnlineMountingEstimator.NUM_SLOTS) {
					bedMaxDm[k] = max(bedMaxDm[k], abs(cur[k] - bedStartOffs[k]).toDouble())
				}
			}
		}

		assertTrue(capturedStart, "Did not reach bed-lying window [1170..1600 s] in 065729")
		for (k in 0 until OnlineMountingEstimator.NUM_SLOTS) {
			assertTrue(bedMaxDm[k] <= 0.01, "Bed-lying drift on slot $k: ${bedMaxDm[k]} deg")
		}
		assertFalse(est.maxOffsetDeg() > 0.5, "Unexpected offset in 065729: ${est.maxOffsetDeg()}")
	}
}

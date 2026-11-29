package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.config.SkeletonConfigToggles
import dev.slimevr.tracking.processor.ik.AutoHeadingRecovery
import dev.slimevr.tracking.processor.ik.HighDisturbanceTrackerFilter
import dev.slimevr.tracking.processor.ik.IkHeadingConfig
import dev.slimevr.tracking.processor.ik.IkHeadingConfigManager
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineMountingEstimator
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
import java.io.BufferedInputStream
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Path
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.asin
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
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
		val hmdPos = FloatArray(3)
		val hmdRot = FloatArray(4)
		val bodyRots = FloatArray(36)
		val bodyAccs = FloatArray(27)
		val bodyAges = FloatArray(9)
		val bodyValid = BooleanArray(9)
		val chMat = DoubleArray(9)

		if (maxSec <= 600.0 || file == REC_105837 || file == REC_060149) {
			val sl = SlimebinTestCache.loadSlice(file, 0.0, maxSec, stride = 1)
			var prevRc = 0
			var hasPrevRc = false
			for (f in sl.t.indices) {
				val tSec = sl.t[f]
				if (tSec > maxSec) break
				val flags = sl.flags[f]
				val rc = sl.rc[f]
				if (hasPrevRc && rc != prevRc) {
					estimator.onYawOrRecenterPause()
				}
				prevRc = rc
				hasPrevRc = true

				val pauseTracking = ((flags ushr 25) and 1) != 0
				val natConn = ((flags ushr 12) and 1) != 0
				val hmdAge = sl.hmdAgeMs[f]
				val hmdValid = natConn && !pauseTracking && (hmdAge in 0f..50f)

				hmdPos[0] = sl.pHmd[f].x
				hmdPos[1] = sl.pHmd[f].y
				hmdPos[2] = sl.pHmd[f].z
				hmdRot[0] = sl.qHmd[f].x
				hmdRot[1] = sl.qHmd[f].y
				hmdRot[2] = sl.qHmd[f].z
				hmdRot[3] = sl.qHmd[f].w

				val qa = sl.qAdjFlat[f]
				val ar = sl.aRawFlat[f]
				val ag = sl.ageMsFlat[f]
				for (j in 0 until 7) {
					val o4 = j * 4
					val o3 = j * 3
					var qx = qa[o4 + 0]
					var qy = qa[o4 + 1]
					var qz = qa[o4 + 2]
					var qw = qa[o4 + 3]
					if (injDeg != null && abs(injDeg[j]) > 1e-6) {
						val qRot = quatRightMulY(Quaternion(qw, qx, qy, qz), injDeg[j] * DEG_TO_RAD)
						qx = qRot.x
						qy = qRot.y
						qz = qRot.z
						qw = qRot.w
					}
					bodyRots[o4 + 0] = qx
					bodyRots[o4 + 1] = qy
					bodyRots[o4 + 2] = qz
					bodyRots[o4 + 3] = qw
					bodyAccs[o3 + 0] = ar[o3 + 0]
					bodyAccs[o3 + 1] = ar[o3 + 1]
					bodyAccs[o3 + 2] = ar[o3 + 2]
					bodyAges[j] = ag[j]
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
			return
		}

		val recBytes = 776
		val hdrBytes = 32
		val buf = ByteArray(recBytes)
		val bb = ByteBuffer.wrap(buf).order(ByteOrder.LITTLE_ENDIAN)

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

	private fun makeFullBenchTrackers(): Pair<HumanSkeleton, Map<TrackerPosition, Tracker>> {
		val map = LinkedHashMap<TrackerPosition, Tracker>()
		val list = ArrayList<Tracker>()
		val specs = listOf(
			TrackerPosition.HEAD to true,
			TrackerPosition.HIP to false,
			TrackerPosition.WAIST to false,
			TrackerPosition.CHEST to false,
			TrackerPosition.LEFT_UPPER_LEG to false,
			TrackerPosition.RIGHT_UPPER_LEG to false,
			TrackerPosition.LEFT_LOWER_LEG to false,
			TrackerPosition.RIGHT_LOWER_LEG to false,
			TrackerPosition.LEFT_UPPER_ARM to false,
			TrackerPosition.RIGHT_UPPER_ARM to false,
		)
		specs.forEachIndexed { idx, (pos, isHmd) ->
			val t = Tracker(
				device = null,
				id = idx + 1,
				name = "bench-${pos.name}",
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
				if (isHmd) position = Vector3(0f, 1.65f, 0f)
			}
			map[pos] = t
			list.add(t)
		}
		val hpm = HumanPoseManager(list, NIKKI_OFFSETS)
		hpm.skeleton.legTweaks.enabled = false
		hpm.skeleton.analyticalSpine.enabled = false
		return hpm.skeleton to map
	}

	@Test
	fun testMakeVisualPreservesTrue3dLateralXAndAxialPosition(@TempDir tmpDir: Path) {
		val (skel, trMap) = makeFullBenchTrackers()
		for ((_, tr) in trMap) {
			tr.resetsHandler.mountingOrientation = Quaternion.IDENTITY
		}
		// Forward-facing chest PCB yawed +25 deg toward right (+X, -Z): EulerYZX Y=155 deg -> +Z normal = (+sin 25, 0, -cos 25) = (+0.4226, 0, -0.9063)
		val chTracker = trMap[TrackerPosition.CHEST]!!
		val qPcbRot = quatRightMulY(Quaternion.IDENTITY, (180.0 - 25.0) * DEG_TO_RAD)
		chTracker.resetsHandler.mountingOrientation = qPcbRot.inv()
		chTracker.setRotation(qPcbRot)
		chTracker.resetsHandler.resetFull(Quaternion.IDENTITY)

		// Outer-front shin PCBs (left normal [-0.97, 0, -0.24], right normal [+0.99, 0, -0.05])
		val lShTracker = trMap[TrackerPosition.LEFT_LOWER_LEG]!!
		val qLShPcb = quatRightMulY(Quaternion.IDENTITY, atan2(-0.97, -0.24))
		lShTracker.resetsHandler.mountingOrientation = qLShPcb.inv()
		lShTracker.setRotation(qLShPcb)
		lShTracker.resetsHandler.resetFull(Quaternion.IDENTITY)

		val rShTracker = trMap[TrackerPosition.RIGHT_LOWER_LEG]!!
		val qRShPcb = quatRightMulY(Quaternion.IDENTITY, atan2(+0.99, -0.05))
		rShTracker.resetsHandler.mountingOrientation = qRShPcb.inv()
		rShTracker.setRotation(qRShPcb)
		rShTracker.resetsHandler.resetFull(Quaternion.IDENTITY)

		// Anterior thigh and outer-back upper arm PCBs
		val lThTracker = trMap[TrackerPosition.LEFT_UPPER_LEG]!!
		val qLThPcb = quatRightMulY(Quaternion.IDENTITY, PI)
		lThTracker.resetsHandler.mountingOrientation = qLThPcb.inv()
		lThTracker.setRotation(qLThPcb)
		lThTracker.resetsHandler.resetFull(Quaternion.IDENTITY)

		val lUaTracker = trMap[TrackerPosition.LEFT_UPPER_ARM]!!
		val qLUaPcb = quatRightMulY(Quaternion.IDENTITY, atan2(-0.86, +0.50))
		lUaTracker.resetsHandler.mountingOrientation = qLUaPcb.inv()
		lUaTracker.setRotation(qLUaPcb)
		lUaTracker.resetsHandler.resetFull(Quaternion.IDENTITY)

		skel.updatePose()

		val mgr = IkHeadingManager(
			skel,
			configPath = tmpDir.resolve("ik_heading_config.yml"),
			startBackgroundWorker = false,
		)
		try {
			val chestLen = NIKKI_OFFSETS[SkeletonConfigOffsets.CHEST]!!.toDouble()
			val offsets = LinkedHashMap(mgr.trackerPositionEstimator.exportOffsetsMap())
			// True learned CHEST offset (+5.0 cm +X, 12.5 cm above waist, -10.0 cm -Z): projects cleanly onto +25 deg forward chest pcbNormal.
			offsets["WAIST->CHEST"] = listOf(0.0, 0.092, 0.0, -0.050, -0.125, +0.100)
			// Thigh with Q-angle u_c.x leak (-3.4 cm -> -u_c.x = +3.4 cm inner) still anchors horizontally along front -Z pcbNormal.
			offsets["HIP->L_TH"] = listOf(-0.127, -0.080, -0.110, -0.034, +0.322, +0.042)
			// Shins with tibial bow / stance tilt (u_c.x = -0.062 / +0.083, u_c.z = -0.085 / -0.071 -> -u_c points INNER-BACK!)
			// must render OUTER-FRONT along pcbNormal at exact learned axial height (-0.342 / -0.350 m).
			offsets["L_TH->L_SH"] = listOf(-0.022, -0.086, +0.052, -0.0615, +0.3420, -0.0848)
			offsets["R_TH->R_SH"] = listOf(+0.015, -0.078, +0.042, +0.0827, +0.3504, -0.0708)
			// Upper arm with u_c posterior-inward projection stays on outer-back pcbNormal.
			offsets["CH->L_UA"] = listOf(-0.180, +0.070, +0.130, +0.051, +0.163, -0.042)
			assertTrue(mgr.trackerPositionEstimator.loadWarmStart(offsets))

			val snap = mgr.forceRefreshSnapshot()
			val chVis = snap.trackerVisuals.first { it.bodyPart == "CHEST" }
			val chDot = 0.050 * sin((180.0 - 25.0) * DEG_TO_RAD) + (-0.100) * cos((180.0 - 25.0) * DEG_TO_RAD)
			assertEquals(chDot * sin((180.0 - 25.0) * DEG_TO_RAD), chVis.localOffsetMeters[0], 1e-4, "Chest X follows pcbNormal")
			assertEquals(-chestLen + 0.125, chVis.localOffsetMeters[1], 1e-4, "Chest axial Y height must match")
			assertEquals(chDot * cos((180.0 - 25.0) * DEG_TO_RAD), chVis.localOffsetMeters[2], 1e-4, "Chest Z follows pcbNormal")

			val lThVis = snap.trackerVisuals.first { it.bodyPart == "LEFT_UPPER_LEG" }
			assertEquals(0.0, lThVis.localOffsetMeters[0], 1e-3, "Anterior thigh must ignore Q-angle lateral leak")
			assertEquals(-0.322, lThVis.localOffsetMeters[1], 1e-4, "Thigh axial Y height must match")
			assertEquals(-0.042, lThVis.localOffsetMeters[2], 1e-4, "Thigh front depth clamped along -Z pcbNormal")

			val lShVis = snap.trackerVisuals.first { it.bodyPart == "LEFT_LOWER_LEG" }
			val rShVis = snap.trackerVisuals.first { it.bodyPart == "RIGHT_LOWER_LEG" }
			assertTrue(lShVis.localOffsetMeters[0] < -0.025, "L_SH must render OUTER (-X), got ${lShVis.localOffsetMeters[0]}")
			assertTrue(lShVis.localOffsetMeters[2] < -0.004, "L_SH must render FRONT (-Z), got ${lShVis.localOffsetMeters[2]}")
			assertEquals(-0.3420, lShVis.localOffsetMeters[1], 1e-4, "L_SH axial ankle height must match -u_c.y")
			assertTrue(rShVis.localOffsetMeters[0] > +0.025, "R_SH must render OUTER (+X), got ${rShVis.localOffsetMeters[0]}")
			assertTrue(rShVis.localOffsetMeters[2] <= 0.0, "R_SH must render FRONT (-Z), got ${rShVis.localOffsetMeters[2]}")
			assertEquals(-0.3504, rShVis.localOffsetMeters[1], 1e-4, "R_SH axial ankle height must match -u_c.y")

			val lUaVis = snap.trackerVisuals.first { it.bodyPart == "LEFT_UPPER_ARM" }
			assertTrue(lUaVis.localOffsetMeters[0] < -0.045, "L_UA must render OUTER (-X), got ${lUaVis.localOffsetMeters[0]}")
			assertTrue(lUaVis.localOffsetMeters[2] > +0.020, "L_UA must render BACK (+Z), got ${lUaVis.localOffsetMeters[2]}")
			assertEquals(-0.163, lUaVis.localOffsetMeters[1], 1e-4, "L_UA axial height must match")

			// Excess radial magnitude clamps radially into [0.060, 0.150] strictly along pcbNormal
			offsets["WAIST->CHEST"] = listOf(0.0, 0.092, 0.0, -0.120, -0.125, +0.160)
			assertTrue(mgr.trackerPositionEstimator.loadWarmStart(offsets))
			val snapClamped = mgr.forceRefreshSnapshot()
			val chClamped = snapClamped.trackerVisuals.first { it.bodyPart == "CHEST" }
			val rHorizClamped = hypot(chClamped.localOffsetMeters[0], chClamped.localOffsetMeters[2])
			assertEquals(0.150, rHorizClamped, 1e-4)
			assertTrue(chClamped.localOffsetMeters[0] > 0.055, "Clamped X must align with +25 deg forward pcbNormal: ${chClamped.localOffsetMeters[0]}")

			// Box 3D orientation still preserves pcbLocalRot (+25 deg yaw on forward-facing chestBone)
			val qVisLocal = Quaternion(
				chVis.pcbLocalRot[3].toFloat(),
				chVis.pcbLocalRot[0].toFloat(),
				chVis.pcbLocalRot[1].toFloat(),
				chVis.pcbLocalRot[2].toFloat(),
			).unit()
			val angDeg = 2.0 * acos(abs((qVisLocal.inv() * qPcbRot).w.toDouble()).coerceIn(0.0, 1.0)) * RAD_TO_DEG
			assertTrue(angDeg < 1.0, "pcbLocalRot should match PCB orientation (err=$angDeg deg)")
		} finally {
			mgr.shutdown()
		}
	}

	@Test
	fun testMountingPersistenceSaveLoadValidationAndResetLifecycle(@TempDir tmpDir: Path) {
		// Validator bounds
		assertTrue(IkHeadingConfigManager.isValidSavedMountingOffsets(listOf(2.0, -3.5, 8.0, -12.0, 0.0, 10.5, -6.0)))
		assertFalse(IkHeadingConfigManager.isValidSavedMountingOffsets(listOf(1.0, 2.0, 3.0)))
		assertFalse(IkHeadingConfigManager.isValidSavedMountingOffsets(listOf(0.0, 0.0, Double.NaN, 0.0, 0.0, 0.0, 0.0)))
		assertFalse(IkHeadingConfigManager.isValidSavedMountingOffsets(listOf(0.0, 0.0, 35.0, 0.0, 0.0, 0.0, 0.0)))

		val cfgPath = tmpDir.resolve("ik_heading_config.yml")
		val seedCfg = IkHeadingConfigManager(cfgPath)
		seedCfg.update { cfg ->
			cfg.savedMountingOffsetsDeg = mutableListOf(2.5, -1.5, 9.0, -11.0, 4.0, 12.0, -5.0)
			cfg.savedMountingTimestampMs = 123456L
		}

		val (skel1, _) = makeFullBenchTrackers()
		val mgr1 = IkHeadingManager(skel1, configPath = cfgPath, startBackgroundWorker = false)
		try {
			assertEquals(9.0f, mgr1.onlineMounting.offsetsDeg[OnlineMountingEstimator.SLOT_CHEST], 1e-3f)
			assertEquals(-11.0f, mgr1.onlineMounting.offsetsDeg[OnlineMountingEstimator.SLOT_L_TH], 1e-3f)

			// Yaw reset preserves saved mounting offsets in memory AND on disk
			mgr1.onYawReset()
			assertEquals(9.0f, mgr1.onlineMounting.offsetsDeg[OnlineMountingEstimator.SLOT_CHEST], 1e-3f)
			assertEquals(7, IkHeadingConfigManager(cfgPath).load().savedMountingOffsetsDeg.size)

			// Mounting reset clears memory AND disk
			mgr1.onMountingReset()
			assertEquals(0.0f, mgr1.onlineMounting.offsetsDeg[OnlineMountingEstimator.SLOT_CHEST], 1e-5f)
			assertTrue(IkHeadingConfigManager(cfgPath).load().savedMountingOffsetsDeg.isEmpty())
		} finally {
			mgr1.shutdown()
		}

		// Second session loads persisted offsets on startup and Full Reset clears memory AND disk
		seedCfg.update { cfg ->
			cfg.savedMountingOffsetsDeg = mutableListOf(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0)
			cfg.savedMountingTimestampMs = 654321L
		}
		val (skel2, _) = makeFullBenchTrackers()
		val mgr2 = IkHeadingManager(skel2, configPath = cfgPath, startBackgroundWorker = false)
		try {
			assertEquals(3.0f, mgr2.onlineMounting.offsetsDeg[OnlineMountingEstimator.SLOT_CHEST], 1e-3f)
			mgr2.onFullReset()
			assertEquals(0.0f, mgr2.onlineMounting.offsetsDeg[OnlineMountingEstimator.SLOT_CHEST], 1e-5f)
			assertTrue(IkHeadingConfigManager(cfgPath).load().savedMountingOffsetsDeg.isEmpty())

			// Corrupted persisted config gets sanitized cleanly on load
			val cfgMgrRaw = IkHeadingConfigManager(cfgPath)
			cfgMgrRaw.save(
				IkHeadingConfig(
					savedMountingOffsetsDeg = mutableListOf(0.0, 0.0, 99.0, 0.0, 0.0, 0.0, 0.0),
				),
			)
			assertTrue(cfgMgrRaw.load().savedMountingOffsetsDeg.isEmpty())
		} finally {
			mgr2.shutdown()
		}
	}

	@Test
	fun testCoupledTorsoWalkRecoveryAndStrictBendRejection() {
		// 1. Strict Bend Gate must REJECT shallow-hip diagonal lean (HIP 18 deg < 28 deg, WAIST 37 deg, CHEST 56 deg)
		val estLean = OnlineMountingEstimator()
		val hmdPos = FloatArray(3)
		val hmdRot = floatArrayOf(0f, 0f, 0f, 1f)
		val bodyRots = FloatArray(36)
		val bodyAccs = FloatArray(27)
		val bodyAges = FloatArray(9) { 5f }
		val bodyValid = BooleanArray(9) { true }

		fun fillIdentityTrackers(r9: FloatArray, q0: Quaternion, q1: Quaternion, q2: Quaternion) {
			val qs = arrayOf(q0, q1, q2, Quaternion.IDENTITY, Quaternion.IDENTITY, Quaternion.IDENTITY, Quaternion.IDENTITY, Quaternion.IDENTITY, Quaternion.IDENTITY)
			for (k in 0..8) {
				r9[k * 4 + 0] = qs[k].x
				r9[k * 4 + 1] = qs[k].y
				r9[k * 4 + 2] = qs[k].z
				r9[k * 4 + 3] = qs[k].w
			}
		}

		// Warm stand baseline (2 s)
		fillIdentityTrackers(bodyRots, Quaternion.IDENTITY, Quaternion.IDENTITY, Quaternion.IDENTITY)
		for (i in 0 until 100) {
			hmdPos[0] = 0f
			hmdPos[1] = 1.65f
			hmdPos[2] = 0f
			estLean.ingestPreHeading(i * 0.02, hmdPos, hmdRot, true, bodyRots, bodyAccs, bodyAges, bodyValid, false)
		}

		// Lean phase (4 s): HIP bent only 18 deg (< 28 deg!), WAIST 37 deg, CHEST 56 deg, skewed local +8 deg
		val qHpShallow = quatRightMulY(EulerAngles(EulerOrder.YZX, (-18.0 * DEG_TO_RAD).toFloat(), 0f, 0f).toQuaternion(), 8.0 * DEG_TO_RAD)
		val qWaLean = quatRightMulY(EulerAngles(EulerOrder.YZX, (-37.0 * DEG_TO_RAD).toFloat(), 0f, 0f).toQuaternion(), 8.0 * DEG_TO_RAD)
		val qChLean = quatRightMulY(EulerAngles(EulerOrder.YZX, (-56.0 * DEG_TO_RAD).toFloat(), 0f, 0f).toQuaternion(), 8.0 * DEG_TO_RAD)
		fillIdentityTrackers(bodyRots, qHpShallow, qWaLean, qChLean)
		hmdPos[1] = 1.25f
		for (i in 100 until 300) {
			estLean.ingestPreHeading(i * 0.02, hmdPos, hmdRot, true, bodyRots, bodyAccs, bodyAges, bodyValid, false)
		}
		assertEquals(0.0f, estLean.offsetsDeg[OnlineMountingEstimator.SLOT_HIP], 1e-4f, "Shallow HIP (< 28 deg) must stay 0")
		assertEquals(0.0f, estLean.offsetsDeg[OnlineMountingEstimator.SLOT_WAIST], 1e-4f, "Shallow HIP lean must reject WAIST")
		assertEquals(0.0f, estLean.offsetsDeg[OnlineMountingEstimator.SLOT_CHEST], 1e-4f, "Shallow HIP lean must reject CHEST")

		// 2. Coupled Continuous Walking Torso Alignment (+8 deg CHEST mounting, ZERO bend):
		// Straight upright walk + rhythmic walk accel builds AH SVF4 calLocked + svfBandOk + nodeInfo,
		// and OnlineMountingEstimator recovers CHEST toward +8 deg strictly during walking!
		val (skel, trMap) = makeFullBenchTrackers()
		for ((pos, tr) in trMap) {
			if (!tr.isHmd) tr.resetsHandler.mountingOrientation = Quaternion.IDENTITY
		}
		val head = trMap[TrackerPosition.HEAD]!!
		val waist = trMap[TrackerPosition.WAIST]!!
		val chest = trMap[TrackerPosition.CHEST]!!
		val strap = OnlineTrackerPositionEstimator().apply {
			setNominalPriorsFromSkeleton(skel)
			onMountingOrFullReset(skel)
		}
		val ah = AutoHeadingRecovery(strap)
		val k9 = HighDisturbanceTrackerFilter()
		val estWalk = OnlineMountingEstimator()

		val qChMounted = quatRightMulY(Quaternion.IDENTITY, +8.0 * DEG_TO_RAD)
		val bodyAccW = DoubleArray(27)
		val bodyRMat = DoubleArray(81)
		val pHmd = DoubleArray(3)
		val age9 = DoubleArray(9) { 5.0 }
		var tSec = 0.0
		var nextInf = 3.5
		val baseNs = 1_000_000_000L
		for (step in 0 until 2200) { // 44 s @ 50 Hz smooth straight shuttle walk
			tSec = step * 0.02
			val nowNs = baseNs + (step * 20_000_000L)
			val w1 = 2.0 * PI * 1.3
			val w2 = 2.0 * PI * 1.6
			val xPos = 0.009 * sin(w1 * tSec)
			val yPos = 1.65 + 0.006 * sin(w2 * tSec)
			val zPos = -2.8 * sin(0.22 * tSec) + 0.007 * sin(w1 * tSec + 0.5)
			val ax = -0.009 * w1 * w1 * sin(w1 * tSec)
			val ay = -0.006 * w2 * w2 * sin(w2 * tSec)
			val az = 2.8 * 0.22 * 0.22 * sin(0.22 * tSec) - 0.007 * w1 * w1 * sin(w1 * tSec + 0.5)

			head.position = Vector3(xPos.toFloat(), yPos.toFloat(), zPos.toFloat())
			head.setRotation(Quaternion.IDENTITY)
			waist.setRotation(Quaternion.IDENTITY)
			chest.setRotation(qChMounted)
			trMap[TrackerPosition.HIP]!!.setRotation(Quaternion.IDENTITY)

			for (j in 0..8) {
				val posEnum = when (j) {
					0 -> TrackerPosition.HIP
					1 -> TrackerPosition.WAIST
					2 -> TrackerPosition.CHEST
					3 -> TrackerPosition.LEFT_UPPER_LEG
					4 -> TrackerPosition.RIGHT_UPPER_LEG
					5 -> TrackerPosition.LEFT_LOWER_LEG
					6 -> TrackerPosition.RIGHT_LOWER_LEG
					7 -> TrackerPosition.LEFT_UPPER_ARM
					else -> TrackerPosition.RIGHT_UPPER_ARM
				}
				val tr = trMap[posEnum]!!
				tr.setAcceleration(Vector3(ax.toFloat(), ay.toFloat(), az.toFloat()))
				val q = tr.getRotation()
				IkMath.quatToMat3(q, bodyRMat, j * 9)
				bodyRots[j * 4 + 0] = q.x
				bodyRots[j * 4 + 1] = q.y
				bodyRots[j * 4 + 2] = q.z
				bodyRots[j * 4 + 3] = q.w
				bodyAccs[j * 3 + 0] = ax.toFloat()
				bodyAccs[j * 3 + 1] = ay.toFloat()
				bodyAccs[j * 3 + 2] = az.toFloat()
				bodyAccW[j * 3 + 0] = ax
				bodyAccW[j * 3 + 1] = ay
				bodyAccW[j * 3 + 2] = az
			}
			pHmd[0] = head.position.x.toDouble()
			pHmd[1] = head.position.y.toDouble()
			pHmd[2] = head.position.z.toDouble()
			hmdPos[0] = head.position.x
			hmdPos[1] = head.position.y
			hmdPos[2] = head.position.z

			strap.stepDirectGuarded(0.02, bodyAccW, bodyRMat, pHmd, Quaternion.IDENTITY, 5.0, age9)
			ah.ingestPreHeadingFromSkeleton(skel, nowNs)
			if (tSec >= nextInf) {
				nextInf = tSec + 3.5
				ah.runInferenceCycleOnce(0L, true)
			}
			estWalk.ingestPreHeadingCoupled(
				nowSec = tSec,
				hmdPos = hmdPos,
				hmdRot = hmdRot,
				hmdValid = true,
				bodyRots9 = bodyRots,
				bodyAccs9 = bodyAccs,
				bodyAgesMs9 = bodyAges,
				bodyValid9 = bodyValid,
				is6T = false,
				autoHeading = ah,
				disturbanceFilter = k9,
				trackerPositionEstimator = strap,
			)
		}
		assertTrue(ah.isCalLocked(), "AH should be calLocked after 44 s walk")
		val chWalkHat = estWalk.offsetsDeg[OnlineMountingEstimator.SLOT_CHEST]
		val ahAppCh = ah.getAppliedYawDeg(OnlineMountingEstimator.SLOT_CHEST)
		val ahSvfCh = ah.getSvfObsDeg(OnlineMountingEstimator.SLOT_CHEST)
		val chNetDeg = chWalkHat - ahAppCh
		assertEquals(
			8.0,
			chNetDeg,
			2.5,
			"Coupled walking torso net correction (mHat - appliedYaw) should recover +8 deg CHEST without bow (mHat=$chWalkHat, ahApp=$ahAppCh, svf=$ahSvfCh)",
		)
		assertTrue(abs(estWalk.offsetsDeg[OnlineMountingEstimator.SLOT_HIP]) <= 1.5f, "HIP should stay clean (got ${estWalk.offsetsDeg[0]})")
	}

	@Test
	fun testPerTrackerDisturbanceMutingIsolatesPokedLeg() {
		// Synthetic normal indoor walk (0.55 m/s) with twisted L_TH (-14 deg) and R_TH (+14 deg).
		// Poking/damping ONLY L_TH (via kinematic angular velocity disturbance & dropout) must mute L_TH
		// individually while R_TH still converges cleanly!
		val est = OnlineMountingEstimator()
		val hmdPos = FloatArray(3)
		val hmdRot = floatArrayOf(0f, 0f, 0f, 1f)
		val bodyRots = FloatArray(36)
		val bodyAccs = FloatArray(27)
		val bodyAges = FloatArray(9) { 5f }
		val bodyValid = BooleanArray(9) { true }

		// Pre-warm standing Y
		for (i in 0 until 100) {
			hmdPos[1] = 1.65f
			for (k in 0..8) bodyRots[k * 4 + 3] = 1f
			est.ingestPreHeading(i * 0.02, hmdPos, hmdRot, true, bodyRots, bodyAccs, bodyAges, bodyValid, false)
		}

		// Straight walk for 10 s at 0.56 m/s with rhythmic leg swing; disturb L_TH (slot 3) on every third tick via dropout/age
		for (i in 100 until 600) {
			val t = i * 0.02
			val phase = 2.0 * PI * 1.45 * (t - 2.0)
			hmdPos[0] = 0f
			hmdPos[1] = (1.65 + 0.015 * sin(2.0 * phase)).toFloat()
			hmdPos[2] = (-0.56 * (t - 2.0)).toFloat()

			val qRTh = quatRightMulY(
				EulerAngles(EulerOrder.YZX, (0.48 * sin(phase + PI)).toFloat(), 0f, 0f).toQuaternion(),
				14.0 * DEG_TO_RAD,
			)
			val qRSh = EulerAngles(EulerOrder.YZX, (-0.55 * sin(phase + PI)).toFloat(), 0f, 0f).toQuaternion()
			val qLTh = quatRightMulY(
				EulerAngles(EulerOrder.YZX, (0.48 * sin(phase)).toFloat(), 0f, 0f).toQuaternion(),
				-14.0 * DEG_TO_RAD,
			)
			val qLSh = EulerAngles(EulerOrder.YZX, (-0.55 * sin(phase)).toFloat(), 0f, 0f).toQuaternion()

			val qs = arrayOf(Quaternion.IDENTITY, Quaternion.IDENTITY, Quaternion.IDENTITY, qLTh, qRTh, qLSh, qRSh)
			for (k in 0..6) {
				bodyRots[k * 4 + 0] = qs[k].x
				bodyRots[k * 4 + 1] = qs[k].y
				bodyRots[k * 4 + 2] = qs[k].z
				bodyRots[k * 4 + 3] = qs[k].w
			}
			bodyAccs[6] = 0f
			bodyAccs[7] = (0.35 * sin(phase)).toFloat()
			bodyAccs[8] = (-0.45 * cos(phase)).toFloat()
			// Repeatedly bump/disturb L_TH (slot 3 -> aged packet / high jump cooldown >= 0.6 s) while leaving R_TH clean!
			bodyValid[3] = (i % 15 != 0)
			est.ingestPreHeading(t, hmdPos, hmdRot, true, bodyRots, bodyAccs, bodyAges, bodyValid, false)
		}
		assertEquals(0.0f, est.offsetsDeg[OnlineMountingEstimator.SLOT_L_TH], 1e-4f, "Repeatedly disturbed L_TH must stay muted")
		assertTrue(est.offsetsDeg[OnlineMountingEstimator.SLOT_R_TH] > 5.0f, "Clean R_TH must continue adapting (got ${est.offsetsDeg[4]})")

		// Also verify live coupled HighDisturbanceTrackerFilter (k9) per-slot muting with valid fresh packets!
		val (skelK9, trMapK9) = makeFullBenchTrackers()
		for ((_, tr) in trMapK9) {
			if (!tr.isHmd) tr.resetsHandler.mountingOrientation = Quaternion.IDENTITY
		}
		val k9 = HighDisturbanceTrackerFilter()
		val estK9 = OnlineMountingEstimator()
		val hmdK9 = trMapK9[TrackerPosition.HEAD]!!
		val hipTr = trMapK9[TrackerPosition.HIP]!!
		val waistTr = trMapK9[TrackerPosition.WAIST]!!
		val chestTr = trMapK9[TrackerPosition.CHEST]!!
		val lThTr = trMapK9[TrackerPosition.LEFT_UPPER_LEG]!!
		val rThTr = trMapK9[TrackerPosition.RIGHT_UPPER_LEG]!!
		val lShTr = trMapK9[TrackerPosition.LEFT_LOWER_LEG]!!
		val rShTr = trMapK9[TrackerPosition.RIGHT_LOWER_LEG]!!
		val ulLen = NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble()
		val llLen = NIKKI_OFFSETS[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble()
		val hipsHalfW = 0.5 * NIKKI_OFFSETS[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble()

		fun walkEnv(tSec: Double): Double {
			if (tSec <= 2.0) return 0.0
			val u = ((tSec - 2.0) / 1.0).coerceIn(0.0, 1.0)
			return u * u * (3.0 - 2.0 * u)
		}

		fun legKinAt(tSec: Double): Array<Vector3> {
			// Compute clean world IMU orientations & C^1-smooth positions matching HighDisturbanceTrackerFilter nominal lever priors
			val env = walkEnv(tSec)
			val walking = tSec > 2.0
			val phase = if (walking) 2.0 * PI * 1.45 * (tSec - 2.0) else 0.0
			val zH = (if (walking) (-0.56 * (tSec - 2.0) * env) else 0.0) + 0.005 * env * cos(phase)
			val xH = 0.006 * env * sin(phase)
			val yH = 1.65 + 0.003 * env * sin(2.0 * phase)
			val thAmp = 0.48 * env
			val shAmp = 0.55 * env
			val qRTh = quatRightMulY(
				EulerAngles(EulerOrder.YZX, (thAmp * sin(phase + PI)).toFloat(), 0f, 0f).toQuaternion(),
				14.0 * DEG_TO_RAD,
			)
			val qRSh = EulerAngles(EulerOrder.YZX, (-shAmp * sin(phase + PI)).toFloat(), 0f, 0f).toQuaternion()
			val qLTh = quatRightMulY(
				EulerAngles(EulerOrder.YZX, (thAmp * sin(phase)).toFloat(), 0f, 0f).toQuaternion(),
				-14.0 * DEG_TO_RAD,
			)
			val qLSh = EulerAngles(EulerOrder.YZX, (-shAmp * sin(phase)).toFloat(), 0f, 0f).toQuaternion()
			val hiLen = NIKKI_OFFSETS[SkeletonConfigOffsets.HIP]!!
			val pHip = Vector3(xH.toFloat(), (yH - 0.72).toFloat(), zH.toFloat())
			val pLHip = pHip + Vector3((-hipsHalfW).toFloat(), -0.5f * hiLen, 0f)
			val pRHip = pHip + Vector3(hipsHalfW.toFloat(), -0.5f * hiLen, 0f)
			val pLTh = pLHip + qLTh.sandwich(Vector3(0f, (-0.5 * ulLen).toFloat(), 0f))
			val pRTh = pRHip + qRTh.sandwich(Vector3(0f, (-0.5 * ulLen).toFloat(), 0f))
			val pLKnee = pLHip + qLTh.sandwich(Vector3(0f, (-ulLen).toFloat(), 0f))
			val pRKnee = pRHip + qRTh.sandwich(Vector3(0f, (-ulLen).toFloat(), 0f))
			val pLSh = pLKnee + qLSh.sandwich(Vector3(0f, (-0.5 * llLen).toFloat(), 0f))
			val pRSh = pRKnee + qRSh.sandwich(Vector3(0f, (-0.5 * llLen).toFloat(), 0f))
			return arrayOf(pHip, pLTh, pRTh, pLSh, pRSh, Vector3(xH.toFloat(), yH.toFloat(), zH.toFloat()))
		}

		var everDisturbedLth = false
		var everDisturbedRth = false
		val baseNs = 2_000_000_000L
		val dtK9 = 0.01
		val invDt2K9 = 1.0f / (dtK9 * dtK9).toFloat()
		for (step in 0 until 1300) { // 13 s @ 100 Hz (0.56 m/s clean walk + sharp L_TH poke impulse every 0.35 s for t >= 3 s)
			val t = step * dtK9
			val nowNs = baseNs + step * 10_000_000L
			val env = walkEnv(t)
			val walking = t > 2.0
			val phase = if (walking) 2.0 * PI * 1.45 * (t - 2.0) else 0.0
			val pPrev = legKinAt(max(0.0, t - dtK9))
			val pCur = legKinAt(t)
			val pNext = legKinAt(t + dtK9)
			val accHip = (pNext[0] - pCur[0] * 2f + pPrev[0]) * invDt2K9
			val accLTh = (pNext[1] - pCur[1] * 2f + pPrev[1]) * invDt2K9
			val accRTh = (pNext[2] - pCur[2] * 2f + pPrev[2]) * invDt2K9
			val accLSh = (pNext[3] - pCur[3] * 2f + pPrev[3]) * invDt2K9
			val accRSh = (pNext[4] - pCur[4] * 2f + pPrev[4]) * invDt2K9

			hmdK9.position = pCur[5]
			hmdK9.setRotation(Quaternion.IDENTITY)
			hmdPos[0] = pCur[5].x
			hmdPos[1] = pCur[5].y
			hmdPos[2] = pCur[5].z

			val pokePulse = if (t >= 3.0 && (step % 35 in 0..4)) sin(2.0 * PI * 6.0 * (step % 35) * 0.01) else 0.0
			val qRTh = quatRightMulY(
				EulerAngles(EulerOrder.YZX, (0.48 * env * sin(phase + PI)).toFloat(), 0f, 0f).toQuaternion(),
				14.0 * DEG_TO_RAD,
			)
			val qRSh = EulerAngles(EulerOrder.YZX, (-0.55 * env * sin(phase + PI)).toFloat(), 0f, 0f).toQuaternion()
			val qLThBase = quatRightMulY(
				EulerAngles(EulerOrder.YZX, (0.48 * env * sin(phase)).toFloat(), 0f, 0f).toQuaternion(),
				-14.0 * DEG_TO_RAD,
			)
			val qLTh = (qLThBase * EulerAngles(EulerOrder.YZX, (0.45 * pokePulse).toFloat(), (0.35 * pokePulse).toFloat(), 0f).toQuaternion()).unit()
			val qLSh = EulerAngles(EulerOrder.YZX, (-0.55 * env * sin(phase)).toFloat(), 0f, 0f).toQuaternion()

			hipTr.setRotation(Quaternion.IDENTITY)
			waistTr.setRotation(Quaternion.IDENTITY)
			chestTr.setRotation(Quaternion.IDENTITY)
			rThTr.setRotation(qRTh)
			rShTr.setRotation(qRSh)
			lThTr.setRotation(qLTh)
			lShTr.setRotation(qLSh)

			// Tracker.getAcceleration() applies rawRot.sandwich(_acceleration) when allowReset=true
			hipTr.setAcceleration(accHip)
			waistTr.setAcceleration(accHip)
			chestTr.setAcceleration(accHip)
			rThTr.setAcceleration(qRTh.inv().sandwich(accRTh))
			rShTr.setAcceleration(qRSh.inv().sandwich(accRSh))
			lShTr.setAcceleration(qLSh.inv().sandwich(accLSh))
			lThTr.setAcceleration(qLTh.inv().sandwich(accLTh + Vector3((4.5 * pokePulse).toFloat(), 0f, 0f)))

			skelK9.updatePose(nowNs)
			k9.update(skelK9, null, null, nowNs)
			if (t >= 3.1) {
				if (k9.isSlotDisturbed(OnlineMountingEstimator.SLOT_L_TH)) everDisturbedLth = true
				if (k9.isSlotDisturbed(OnlineMountingEstimator.SLOT_R_TH)) everDisturbedRth = true
			}

			val qs = arrayOf(Quaternion.IDENTITY, Quaternion.IDENTITY, Quaternion.IDENTITY, qLTh, qRTh, qLSh, qRSh)
			for (k in 0..6) {
				bodyRots[k * 4 + 0] = qs[k].x
				bodyRots[k * 4 + 1] = qs[k].y
				bodyRots[k * 4 + 2] = qs[k].z
				bodyRots[k * 4 + 3] = qs[k].w
				bodyValid[k] = true
			}
			bodyAccs[6] = accHip.x
			bodyAccs[7] = accHip.y
			bodyAccs[8] = accHip.z
			estK9.ingestPreHeadingCoupled(
				nowSec = t,
				hmdPos = hmdPos,
				hmdRot = hmdRot,
				hmdValid = true,
				bodyRots9 = bodyRots,
				bodyAccs9 = bodyAccs,
				bodyAgesMs9 = bodyAges,
				bodyValid9 = bodyValid,
				is6T = false,
				autoHeading = null,
				disturbanceFilter = k9,
				trackerPositionEstimator = null,
			)
		}
		assertTrue(everDisturbedLth, "K9 filter should flag poked L_TH via isSlotDisturbed(3)")
		assertFalse(everDisturbedRth, "K9 filter must keep clean walking R_TH undisturbed")
		assertEquals(0.0f, estK9.offsetsDeg[OnlineMountingEstimator.SLOT_L_TH], 1e-4f, "Coupled K9 disturbance must mute poked L_TH")
		assertTrue(estK9.offsetsDeg[OnlineMountingEstimator.SLOT_R_TH] > 5.0f, "Clean R_TH must converge under K9 coupling (got ${estK9.offsetsDeg[4]})")
	}

	@Test
	fun testHmdYawRadFromMat3ContinuousThroughSteepUpAndDownZenith() {
		val est = OnlineMountingEstimator()
		val yawDeg = 42.0
		val mat = DoubleArray(9)
		for (pitchDeg in doubleArrayOf(-89.0, -85.0, -70.0, 0.0, 70.0, 85.0, 89.0)) {
			val q = EulerAngles(
				EulerOrder.YZX,
				(pitchDeg * DEG_TO_RAD).toFloat(),
				(yawDeg * DEG_TO_RAD).toFloat(),
				0f,
			).toQuaternion().unit()
			IkMath.quatToMat3(q, mat, 0)
			val extractedDeg = est.hmdYawRadFromMat3(mat) * 180.0 / PI
			val errDeg = abs(IkMath.wrapDeg(extractedDeg - yawDeg))
			assertTrue(errDeg < 1.0, "Zenith yaw flip at pitch=$pitchDeg deg: got $extractedDeg deg vs $yawDeg deg")
		}
	}
}

package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.ik.IkMath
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
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Path
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.sin

class ContinuousMountingCalibratorTest {

	companion object {
		val REAL_SLIMEBIN_105837 = File(
			"E:/Development/SlimeVR/Inverse Kinematic Heading Recovery/sessions_highrate/rec_2026-11-23_105837.slimebin",
		)
		val REAL_SLIMEBIN_095834 = File(
			"E:/Development/SlimeVR/Inverse Kinematic Heading Recovery/sessions_highrate/rec_2026-11-23_095834.slimebin",
		)
		val REAL_SLIMEBIN_120851 = File(
			"E:/Development/SlimeVR/Inverse Kinematic Heading Recovery/sessions_highrate/rec_2026-11-28_120851.slimebin",
		)
		val REAL_SLIMEBIN_020547 = File(
			"E:/Development/SlimeVR/Inverse Kinematic Heading Recovery/sessions_highrate/rec_2026-11-25_020547.slimebin",
		)

		private const val RAD_TO_DEG = 180.0 / PI
		private const val DEG_TO_RAD = PI / 180.0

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
	}

	private class Slimebin50Hz(
		val t: DoubleArray,
		val rc: IntArray,
		val qRaw: Array<FloatArray>, // [n][9*4]
		val qAdj: Array<FloatArray>, // [n][9*4]
		val aRaw: Array<FloatArray>, // [n][9*3]
		val hmdPos: Array<FloatArray>, // [n][3]
		val hmdRot: Array<FloatArray>, // [n][4]
	)

	private fun loadSlimebin50Hz(file: File): Slimebin50Hz {
		val bytes = file.readBytes()
		val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
		val recBytes = 776
		val nTotal = (bytes.size - 32) / recBytes
		val t0Ns = bb.getLong(32)

		val keepIdx = ArrayList<Int>(nTotal / 3)
		var nextTargetSec = -1e9
		for (f in 0 until nTotal) {
			val base = 32 + f * recBytes
			val tSec = (bb.getLong(base) - t0Ns) * 1e-9
			if (tSec >= nextTargetSec) {
				keepIdx.add(f)
				nextTargetSec = tSec + 0.0195 // ~50 Hz uniform decimation
			}
		}

		val n = keepIdx.size
		val t = DoubleArray(n)
		val rc = IntArray(n)
		val qRaw = Array(n) { FloatArray(36) }
		val qAdj = Array(n) { FloatArray(36) }
		val aRaw = Array(n) { FloatArray(27) }
		val hmdPos = Array(n) { FloatArray(3) }
		val hmdRot = Array(n) { FloatArray(4) }

		for (i in 0 until n) {
			val base = 32 + keepIdx[i] * recBytes
			t[i] = (bb.getLong(base) - t0Ns) * 1e-9
			rc[i] = bb.getInt(base + 20)
			hmdPos[i][0] = bb.getFloat(base + 24)
			hmdPos[i][1] = bb.getFloat(base + 28)
			hmdPos[i][2] = bb.getFloat(base + 32)
			hmdRot[i][0] = bb.getFloat(base + 36)
			hmdRot[i][1] = bb.getFloat(base + 40)
			hmdRot[i][2] = bb.getFloat(base + 44)
			hmdRot[i][3] = bb.getFloat(base + 48)
			for (j in 0 until 9) {
				val o = base + 120 + j * 48
				qRaw[i][j * 4 + 0] = bb.getFloat(o + 0)
				qRaw[i][j * 4 + 1] = bb.getFloat(o + 4)
				qRaw[i][j * 4 + 2] = bb.getFloat(o + 8)
				qRaw[i][j * 4 + 3] = bb.getFloat(o + 12)
				qAdj[i][j * 4 + 0] = bb.getFloat(o + 16)
				qAdj[i][j * 4 + 1] = bb.getFloat(o + 20)
				qAdj[i][j * 4 + 2] = bb.getFloat(o + 24)
				qAdj[i][j * 4 + 3] = bb.getFloat(o + 28)
				aRaw[i][j * 3 + 0] = bb.getFloat(o + 32)
				aRaw[i][j * 3 + 1] = bb.getFloat(o + 36)
				aRaw[i][j * 3 + 2] = bb.getFloat(o + 40)
			}
		}
		return Slimebin50Hz(t, rc, qRaw, qAdj, aRaw, hmdPos, hmdRot)
	}

	private fun mul3(a: DoubleArray, b: DoubleArray): DoubleArray {
		val out = DoubleArray(9)
		for (r in 0 until 3) {
			for (c in 0 until 3) {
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

	private fun transpose3(a: DoubleArray): DoubleArray = doubleArrayOf(
		a[0], a[3], a[6],
		a[1], a[4], a[7],
		a[2], a[5], a[8],
	)

	private fun rotYMat(rad: Double): DoubleArray {
		val c = cos(rad)
		val s = sin(rad)
		return doubleArrayOf(
			c, 0.0, s,
			0.0, 1.0, 0.0,
			-s, 0.0, c,
		)
	}

	private fun extractGroundTruthRMount(
		sess: Slimebin50Hz,
		tMnt: Double,
		rcPost: Int,
		winS: Double = 5.0,
	): Array<DoubleArray> {
		val idx = sess.t.indices.filter { i ->
			sess.rc[i] == rcPost && sess.t[i] >= tMnt + 0.08 && sess.t[i] <= tMnt + winS
		}
		assertTrue(idx.size >= 25, "Expected >= 25 post-mounting frames for ground-truth R_mount, got ${idx.size}")

		val rRawMats = Array(idx.size) { m ->
			Array(9) { j ->
				DoubleArray(9).also {
					val o = j * 4
					val q = sess.qRaw[idx[m]]
					ContinuousMountingCalibrator.quatToMat3(
						q[o].toDouble(),
						q[o + 1].toDouble(),
						q[o + 2].toDouble(),
						q[o + 3].toDouble(),
						it,
					)
				}
			}
		}
		val rAdjMats = Array(idx.size) { m ->
			Array(9) { j ->
				DoubleArray(9).also {
					val o = j * 4
					val q = sess.qAdj[idx[m]]
					ContinuousMountingCalibrator.quatToMat3(
						q[o].toDouble(),
						q[o + 1].toDouble(),
						q[o + 2].toDouble(),
						q[o + 3].toDouble(),
						it,
					)
				}
			}
		}

		// Fit exact world yaw psi_i mapping raw world -> SteamVR world via incremental angular velocity
		val rmGt = Array(9) { DoubleArray(9) }
		for (j in 0 until 9) {
			var cNum = 0.0
			var sNum = 0.0
			for (m in 1 until idx.size) {
				val rr0 = rRawMats[m - 1][j]
				val rr1 = rRawMats[m][j]
				val ra0 = rAdjMats[m - 1][j]
				val ra1 = rAdjMats[m][j]
				val wrx = 0.5 * ((rr1[6] * rr0[3] + rr1[7] * rr0[4] + rr1[8] * rr0[5]) - (rr1[3] * rr0[6] + rr1[4] * rr0[7] + rr1[5] * rr0[8]))
				val wrz = 0.5 * ((rr1[3] * rr0[0] + rr1[4] * rr0[1] + rr1[5] * rr0[2]) - (rr1[0] * rr0[3] + rr1[1] * rr0[4] + rr1[2] * rr0[5]))
				val wax = 0.5 * ((ra1[6] * ra0[3] + ra1[7] * ra0[4] + ra1[8] * ra0[5]) - (ra1[3] * ra0[6] + ra1[4] * ra0[7] + ra1[5] * ra0[8]))
				val waz = 0.5 * ((ra1[3] * ra0[0] + ra1[4] * ra0[1] + ra1[5] * ra0[2]) - (ra1[0] * ra0[3] + ra1[1] * ra0[4] + ra1[2] * ra0[5]))
				cNum += wrx * wax + wrz * waz
				sNum += wrz * wax - wrx * waz
			}
			val psi = atan2(sNum, cNum)
			val yInv = rotYMat(-psi)
			val rmList = ArrayList<DoubleArray>(idx.size)
			for (m in idx.indices) {
				// Rm = R_raw^T * Ry(-psi) * R_adj
				val rm = mul3(mul3(transpose3(rRawMats[m][j]), yInv), rAdjMats[m][j])
				rmList.add(rm)
			}
			rmGt[j] = ContinuousMountingCalibrator.meanRotationSo3(rmList)
		}
		return rmGt
	}

	private fun evalYawErrDeg(
		phiRad: DoubleArray,
		qRawStand: Array<Quaternion>,
		rmGt: Array<DoubleArray>,
	): DoubleArray {
		val errs = DoubleArray(9)
		for (k in 0 until 9) {
			val rStand = DoubleArray(9)
			ContinuousMountingCalibrator.quatToMat3(
				qRawStand[k].x.toDouble(),
				qRawStand[k].y.toDouble(),
				qRawStand[k].z.toDouble(),
				qRawStand[k].w.toDouble(),
				rStand,
			)
			val rmEst = mul3(transpose3(rStand), rotYMat(-phiRad[k]))
			val d = mul3(transpose3(rmGt[k]), rmEst)
			errs[k] = ContinuousMountingCalibrator.wrapDeg(atan2(d[2] - d[6], d[0] + d[8]) * RAD_TO_DEG)
		}
		return errs
	}

	private fun makeNineImuSkeleton(): Pair<HumanSkeleton, Pair<Tracker, Array<Tracker>>> {
		val head = Tracker(
			device = null, id = 0, name = "HEAD",
			trackerPosition = TrackerPosition.HEAD,
			hasPosition = true, hasRotation = true, isHmd = true,
			allowReset = false, allowMounting = false, trackRotDirection = false,
		).apply { status = TrackerStatus.OK }

		val positions = arrayOf(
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
		val imus = Array(9) { k ->
			Tracker(
				device = null, id = k + 1, name = positions[k].name,
				trackerPosition = positions[k],
				hasRotation = true, hasAcceleration = true,
				allowReset = true, allowMounting = true, trackRotDirection = false,
			).apply {
				status = TrackerStatus.OK
				setRotation(Quaternion.IDENTITY)
			}
		}
		val all = listOf(head) + imus.toList()
		val hpm = HumanPoseManager(all, NIKKI_OFFSETS)
		val skel = HumanSkeleton(hpm, all)
		return skel to (head to imus)
	}

	private fun quatAngleDeg(a: Quaternion, b: Quaternion): Double {
		val d = abs(a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w).toDouble().coerceIn(0.0, 1.0)
		return 2.0 * acos(d) * RAD_TO_DEG
	}

	@Test
	fun testAlgebraicExactnessOfApplyContinuousMountingFromStand() {
		val qRawStand = EulerAngles(EulerOrder.YZX, 0.31f, -1.17f, 0.44f).toQuaternion().unit()
		val qRawTest = EulerAngles(EulerOrder.YZX, -0.52f, 0.83f, -0.29f).toQuaternion().unit()
		val hmdYawStand = 0.73f
		val mountPhi = -1.24f

		// Test with BOTH identity and arbitrary non-identity manual mountingOrientation presets!
		val presets = listOf(
			Quaternion.IDENTITY,
			EulerAngles(EulerOrder.YZX, 0f, (PI / 2.0).toFloat(), 0f).toQuaternion().unit(),
			EulerAngles(EulerOrder.YZX, 0.4f, -2.1f, 0.3f).toQuaternion().unit(),
		)

		val expectedStand = EulerAngles(EulerOrder.YZX, 0f, hmdYawStand, 0f).toQuaternion().unit()
		val expectedTest = (
			EulerAngles(EulerOrder.YZX, 0f, hmdYawStand + mountPhi, 0f).toQuaternion() *
				qRawTest *
				qRawStand.inv() *
				EulerAngles(EulerOrder.YZX, 0f, -mountPhi, 0f).toQuaternion()
			).unit()
		val expectedWorldFix = EulerAngles(EulerOrder.YZX, 0f, hmdYawStand + mountPhi, 0f).toQuaternion().unit()

		for (preset in presets) {
			val tr = Tracker(
				device = null, id = 4, name = "lthigh",
				trackerPosition = TrackerPosition.LEFT_UPPER_LEG,
				hasRotation = true, hasAcceleration = true,
				allowReset = true, allowMounting = true, trackRotDirection = false,
			).apply {
				status = TrackerStatus.OK
				resetsHandler.mountingOrientation = preset
				setRotation(qRawStand)
			}

			tr.resetsHandler.applyContinuousMountingFromStand(qRawStand, hmdYawStand, mountPhi)
			assertFalse(tr.needReset, "Continuous mounting reset must clear needReset")

			// Verify standing pose maps exactly to Ry(hmdYawStand)
			assertTrue(
				quatAngleDeg(expectedStand, tr.getRotation()) < 0.02,
				"Standing pose mismatch for preset $preset: ${quatAngleDeg(expectedStand, tr.getRotation())} deg",
			)

			// Verify arbitrary subsequent pose matches exact SlimeVR conjugation formula
			tr.setRotation(qRawTest)
			assertTrue(
				quatAngleDeg(expectedTest, tr.getRotation()) < 0.02,
				"Subsequent pose mismatch for preset $preset: ${quatAngleDeg(expectedTest, tr.getRotation())} deg",
			)

			// Verify getWorldHeadingFix matches Ry(hmdYawStand + mountPhi)
			val wf = tr.resetsHandler.getWorldHeadingFix()
			assertTrue(
				quatAngleDeg(expectedWorldFix, wf) < 0.02,
				"WorldHeadingFix mismatch for preset $preset: ${quatAngleDeg(expectedWorldFix, wf)} deg",
			)
		}
	}

	@Test
	fun testReal105837And095834BlindContinuousTiltSvdParityAndLiveApply() {
		val specs = listOf(
			Triple(REAL_SLIMEBIN_105837, Triple(138.13, 143.12, 3), 137.4..145.6),
			Triple(REAL_SLIMEBIN_095834, Triple(115.33, 119.80, 7), 114.6..121.4),
		)

		for ((file, meta, range) in specs) {
			org.junit.jupiter.api.Assumptions.assumeTrue(file.exists(), "Local recording not present: ${file.path}")
			val (_, tMnt, rcPost) = meta
			val sess = loadSlimebin50Hz(file)
			val rmGt = extractGroundTruthRMount(sess, tMnt, rcPost)

			val (skel, pair) = makeNineImuSkeleton()
			val (head, imus) = pair
			val strap = OnlineTrackerPositionEstimator().apply { setNominalPriorsFromSkeleton(skel) }
			val cal = ContinuousMountingCalibrator()

			// Run through full live state machine: SETTLING (1.0 s) -> STANDING (auto-lock) -> CAPTURING
			val tStartSec = range.start - 1.05
			val tStartNs = (tStartSec * 1e9).toLong()
			cal.start(tStartNs)
			assertEquals(ContinuousMountingCalibrator.State.SETTLING, cal.state)

			for (i in sess.t.indices) {
				val ts = sess.t[i]
				if (ts < tStartSec || ts > range.endInclusive) continue
				head.position = Vector3(sess.hmdPos[i][0], sess.hmdPos[i][1], sess.hmdPos[i][2])
				head.setRotation(
					Quaternion(sess.hmdRot[i][3], sess.hmdRot[i][0], sess.hmdRot[i][1], sess.hmdRot[i][2]).unit(),
				)
				for (k in 0 until 9) {
					val qo = k * 4
					imus[k].setRotation(
						Quaternion(
							sess.qRaw[i][qo + 3],
							sess.qRaw[i][qo + 0],
							sess.qRaw[i][qo + 1],
							sess.qRaw[i][qo + 2],
						).unit(),
					)
					val ao = k * 3
					imus[k].setAcceleration(
						Vector3(sess.aRaw[i][ao], sess.aRaw[i][ao + 1], sess.aRaw[i][ao + 2]),
					)
				}
				cal.tickFromSkeleton(skel, (ts * 1e9).toLong())
			}

			val snapBeforeStop = cal.snapshot()
			assertEquals("CAPTURING", snapBeforeStop.state, "Should have auto-locked standing and entered CAPTURING on ${file.name}")
			assertTrue(snapBeforeStop.standLocked)
			assertEquals(9, snapBeforeStop.confidentCount, "All 9 trackers must reach confident state on ${file.name}")
			assertTrue(snapBeforeStop.squatPeakDeg > 45.0, "Expected squatPeakDeg > 45, got ${snapBeforeStop.squatPeakDeg}")

			val outcome = cal.stopAndApply(skel, strap)
			assertTrue(outcome.valid)
			assertEquals(9, outcome.result.appliedCount)
			assertTrue(outcome.result.skippedParts.isEmpty())
			assertEquals(ContinuousMountingCalibrator.State.IDLE, cal.state)
			assertEquals(0, cal.bufferedFrameCount, "Buffers must be cleared immediately after stopAndApply")

			val yawErrs = evalYawErrDeg(outcome.phiRad, outcome.qRawStand, rmGt)
			val all9Mae = yawErrs.map { abs(it) }.average()
			println("[ContinuousMount Parity] ${file.name}: All-9 MAE=${"%.2f".format(all9Mae)} deg, per-IMU=${yawErrs.joinToString { "%.2f".format(it) }}")
			assertTrue(
				all9Mae < 1.5,
				"All-9 Continuous_TiltSVD MAE on ${file.name} must be < 1.5 deg vs R_mount_slime, got $all9Mae deg (${yawErrs.toList()})",
			)

			// Verify live Tracker.getRotation() on a post-mounting frame matches real SlimeVR qAdj closely!
			val checkIdx = sess.t.indices.first { sess.rc[it] == rcPost && sess.t[it] >= tMnt + 1.0 }
			var liveGeoSum = 0.0
			for (k in 0 until 9) {
				val qo = k * 4
				imus[k].setRotation(
					Quaternion(
						sess.qRaw[checkIdx][qo + 3],
						sess.qRaw[checkIdx][qo + 0],
						sess.qRaw[checkIdx][qo + 1],
						sess.qRaw[checkIdx][qo + 2],
					).unit(),
				)
				val qPred = imus[k].getRotation()
				val qGt = Quaternion(
					sess.qAdj[checkIdx][qo + 3],
					sess.qAdj[checkIdx][qo + 0],
					sess.qAdj[checkIdx][qo + 1],
					sess.qAdj[checkIdx][qo + 2],
				).unit()
				liveGeoSum += quatAngleDeg(qPred, qGt)
			}
			val liveMeanGeo = liveGeoSum / 9.0
			println("[ContinuousMount LiveApply] ${file.name}: mean live qAdj diff = ${"%.2f".format(liveMeanGeo)} deg")
			assertTrue(liveMeanGeo < 3.0, "Live Tracker.getRotation() should closely match post-mounting qAdj, got $liveMeanGeo deg")
		}
	}

	@Test
	fun testShallowSquatSkipsUnconfidentTrackersNo180Flip() {
		org.junit.jupiter.api.Assumptions.assumeTrue(REAL_SLIMEBIN_105837.exists(), "Local recording not present: ${REAL_SLIMEBIN_105837.path}")
		val sess = loadSlimebin50Hz(REAL_SLIMEBIN_105837)
		val rmGt = extractGroundTruthRMount(sess, 143.12, 3)

		val (skel, pair) = makeNineImuSkeleton()
		val (head, imus) = pair
		val strap = OnlineTrackerPositionEstimator().apply { setNominalPriorsFromSkeleton(skel) }

		// Pre-populate sentinel mountRotFix on every tracker to verify unconfident trackers are NOT mutated
		val sentinelMount = Array(9) { k ->
			imus[k].resetsHandler.applyContinuousMountingFromStand(Quaternion.IDENTITY, 0f, 0.11f * (k + 1))
			imus[k].resetsHandler.mountRotFix
		}

		// Find exact standing R_stand to compute true thigh tilt so we feed ONLY shallow frames (th_tilt <= 25 deg)!
		val standIdx = sess.t.indices.filter { sess.t[it] in 137.4..138.8 }
		val rStand = Array(9) { k ->
			ContinuousMountingCalibrator.meanRotationSo3(
				standIdx.map { idx ->
					DoubleArray(9).also {
						val o = k * 4
						val q = sess.qRaw[idx]
						ContinuousMountingCalibrator.quatToMat3(
							q[o].toDouble(),
							q[o + 1].toDouble(),
							q[o + 2].toDouble(),
							q[o + 3].toDouble(),
							it,
						)
					}
				},
			)
		}

		val cal = ContinuousMountingCalibrator()
		cal.start(0L)
		var simT = 0.0
		val matTmp = DoubleArray(9)

		// 1. Feed settling (1.0 s) + standing (1.4 s) from real stand window
		for (idx in standIdx) {
			val mask = 511
			cal.ingestDirectSample(simT, mask, sess.qRaw[idx], sess.aRaw[idx], sess.hmdPos[idx], sess.hmdRot[idx])
			simT += 0.02
			if (cal.state == ContinuousMountingCalibrator.State.CAPTURING) break
		}
		// Pad standing smoothly holding last stand sample until CAPTURING (no artificial wrap discontinuity)
		var pad = 0
		val lastStandIdx = standIdx.last()
		while (cal.state != ContinuousMountingCalibrator.State.CAPTURING && pad < 150) {
			cal.ingestDirectSample(simT, 511, sess.qRaw[lastStandIdx], sess.aRaw[lastStandIdx], sess.hmdPos[lastStandIdx], sess.hmdRot[lastStandIdx])
			simT += 0.02
			pad++
		}
		assertEquals(ContinuousMountingCalibrator.State.CAPTURING, cal.state)

		// 2. Feed ONLY shallow squat frames (th_tilt in [5..25] deg) from real 105837 squat
		for (idx in sess.t.indices) {
			if (sess.t[idx] !in 139.0..145.6) continue
			var lTilt = 0.0
			var rTilt = 0.0
			for (k in intArrayOf(3, 4)) {
				val o = k * 4
				val q = sess.qRaw[idx]
				ContinuousMountingCalibrator.quatToMat3(
					q[o].toDouble(),
					q[o + 1].toDouble(),
					q[o + 2].toDouble(),
					q[o + 3].toDouble(),
					matTmp,
				)
				val rs = rStand[k]
				val vyy = matTmp[3] * rs[3] + matTmp[4] * rs[4] + matTmp[5] * rs[5]
				val deg = acos(vyy.coerceIn(-1.0, 1.0)) * RAD_TO_DEG
				if (k == 3) lTilt = deg else rTilt = deg
			}
			val thTilt = 0.5 * (lTilt + rTilt)
			if (thTilt in 5.0..25.0) {
				cal.ingestDirectSample(simT, 511, sess.qRaw[idx], sess.aRaw[idx], sess.hmdPos[idx], sess.hmdRot[idx])
				simT += 0.02
			}
		}

		val outcome = cal.stopAndApply(skel, strap)
		val yawErrs = evalYawErrDeg(outcome.phiRad, outcome.qRawStand, rmGt)
		println(
			"[ContinuousMount Shallow25] applied=${outcome.result.appliedCount}/9, skipped=${outcome.result.skippedParts}, " +
				"peaks=${outcome.peakTiltDeg.joinToString { "%.1f".format(it) }}, errs=${yawErrs.joinToString { "%.1f".format(it) }}",
		)

		// Verify strict confidence gate: every tracker with peak_tilt < 15 deg is skipped and untouched!
		var sawSkipped = false
		for (k in 0 until 9) {
			if (outcome.peakTiltDeg[k] < 15.0 || outcome.planarity[k] < 3.0) {
				assertFalse(outcome.confident[k], "${ContinuousMountingCalibrator.BODY_PARTS[k]} must NOT be confident")
				assertTrue(outcome.result.skippedParts.contains(ContinuousMountingCalibrator.BODY_PARTS[k]))
				assertTrue(
					quatAngleDeg(sentinelMount[k], imus[k].resetsHandler.mountRotFix) < 1e-4,
					"Unconfident ${ContinuousMountingCalibrator.BODY_PARTS[k]} mountRotFix must remain untouched!",
				)
				sawSkipped = true
			} else {
				assertTrue(outcome.confident[k])
				// Confident trackers must NEVER flip 180 deg!
				assertTrue(
					abs(yawErrs[k]) < 20.0,
					"Confident ${ContinuousMountingCalibrator.BODY_PARTS[k]} had excessive error ${yawErrs[k]} deg",
				)
			}
		}
		assertTrue(sawSkipped, "Expected shallow <=25 deg squat to skip at least one low-tilt tracker (shins)")
		assertEquals(0, cal.bufferedFrameCount)
	}

	@Test
	fun testBowLeggedSquatPlusWalkMermaidRefinementAndCleanWalkZeroHarm() {
		org.junit.jupiter.api.Assumptions.assumeTrue(REAL_SLIMEBIN_105837.exists(), "Local recording not present: ${REAL_SLIMEBIN_105837.path}")
		val sess = loadSlimebin50Hz(REAL_SLIMEBIN_105837)
		val rmGt = extractGroundTruthRMount(sess, 143.12, 3)

		val (skel, _) = makeNineImuSkeleton()
		val strap = OnlineTrackerPositionEstimator().apply { setNominalPriorsFromSkeleton(skel) }
		val uNom = Array(OnlineTrackerPositionEstimator.NUM_EDGES) { e -> DoubleArray(6).also { strap.copyEdgePrior(e, it) } }

		// Real 105837 Ski #1 (stand [137.4..138.8] -> squat [139.0..145.6]) + real 30 s walk [225.0..255.0]
		// (ZERO yaw reset between squat and walk; mean_leg_r ~ 0.876 >= 0.85 -> svf_band_ok = true)
		val standIdx = sess.t.indices.filter { sess.t[it] in 137.4..138.8 }
		val rStandGt = Array(9) { k ->
			ContinuousMountingCalibrator.meanRotationSo3(
				standIdx.map { idx ->
					DoubleArray(9).also {
						val o = k * 4
						val q = sess.qRaw[idx]
						ContinuousMountingCalibrator.quatToMat3(
							q[o].toDouble(),
							q[o + 1].toDouble(),
							q[o + 2].toDouble(),
							q[o + 3].toDouble(),
							it,
						)
					}
				},
			)
		}

		fun runCase(bowDeg: DoubleArray): ContinuousMountingCalibrator.SolveOutcome {
			val cal = ContinuousMountingCalibrator()
			cal.start(0L)
			var simT = 0.0

			// 1. Settling (1.0 s) + Standing (~1.2 s) without wrap discontinuity
			var kPad = 0
			while (cal.state != ContinuousMountingCalibrator.State.CAPTURING && kPad < 200) {
				val idx = if (kPad < standIdx.size) standIdx[kPad] else standIdx.last()
				cal.ingestDirectSample(simT, 511, sess.qRaw[idx], sess.aRaw[idx], sess.hmdPos[idx], sess.hmdRot[idx])
				simT += 0.02
				kPad++
			}
			assertEquals(ContinuousMountingCalibrator.State.CAPTURING, cal.state)

			// 2. Squat [139.0..145.6] with optional physical bow-legged conjugation during squat ONLY
			val rTmp = DoubleArray(9)
			for (idx in sess.t.indices) {
				if (sess.t[idx] !in 139.0..145.6) continue
				val qMod = sess.qRaw[idx].copyOf()
				for (k in 0 until 9) {
					if (bowDeg[k] != 0.0) {
						val o = k * 4
						ContinuousMountingCalibrator.quatToMat3(
							qMod[o].toDouble(),
							qMod[o + 1].toDouble(),
							qMod[o + 2].toDouble(),
							qMod[o + 3].toDouble(),
							rTmp,
						)
						// Physical bow-legged squat conjugation: R_bow = Ry(+bow) * R_raw * R_stand^T * Ry(-bow) * R_stand
						val bRad = bowDeg[k] * DEG_TO_RAD
						val dRw = mul3(rTmp, transpose3(rStandGt[k]))
						val dRwBow = mul3(mul3(rotYMat(bRad), dRw), rotYMat(-bRad))
						val rBow = mul3(dRwBow, rStandGt[k])
						val qb = ContinuousMountingCalibrator.mat3ToQuat(rBow)
						qMod[o + 0] = qb.x
						qMod[o + 1] = qb.y
						qMod[o + 2] = qb.z
						qMod[o + 3] = qb.w
					}
				}
				cal.ingestDirectSample(simT, 511, qMod, sess.aRaw[idx], sess.hmdPos[idx], sess.hmdRot[idx])
				simT += 0.02
			}

			// 3. Real 30 s walk [225.0..255.0] (with 2.5 s pre-roll [222.5..225.0] for clean SVF4 continuity)
			for (idx in sess.t.indices) {
				if (sess.t[idx] !in 222.5..255.0) continue
				cal.ingestDirectSample(simT, 511, sess.qRaw[idx], sess.aRaw[idx], sess.hmdPos[idx], sess.hmdRot[idx])
				simT += 0.02
			}
			return cal.stopAndSolve(uNom)
		}

		// Case A: Clean 0 deg squat + 30 s walk -> MUST have 0.00 deg thigh change & zero harm!
		val cleanOut = runCase(DoubleArray(9))
		val cleanErrs = evalYawErrDeg(cleanOut.phiRad, cleanOut.qRawStand, rmGt)
		val cleanThighDelta = abs(cleanOut.mermaidDeltaDeg[3]) + abs(cleanOut.mermaidDeltaDeg[4])
		val cleanLegsMae = intArrayOf(3, 4, 5, 6).map { abs(cleanErrs[it]) }.average()
		val cleanThighMae = 0.5 * (abs(cleanErrs[3]) + abs(cleanErrs[4]))
		println(
			"[ContinuousMount WalkClean] walkFwd=${cleanOut.walkFwdSamples}, mermaid=${cleanOut.mermaidRefined}, " +
				"thighDelta=${"%.2f".format(cleanThighDelta)} deg, thighsMAE=${"%.2f".format(cleanThighMae)} deg, " +
				"legsMAE=${"%.2f".format(cleanLegsMae)} deg, deltaLegs=${intArrayOf(3, 4, 5, 6).joinToString { "%.2f".format(cleanOut.mermaidDeltaDeg[it]) }}",
		)
		assertTrue(cleanOut.walkFwdSamples >= 150, "Expected >= 150 forward walk samples")
		assertEquals(0.0, cleanThighDelta, 1e-6, "Clean 0 deg walk must apply 0.00 deg thigh Mermaid-Legs correction (zero harm!)")
		assertTrue(cleanLegsMae < 1.5, "Clean 0 deg walk legs MAE must stay < 1.5 deg, got $cleanLegsMae")

		// Case B: Bow-legged +-25 deg squat + 30 s walk -> MUST trigger Mermaid-Legs and cut thigh error >= 80%!
		val bow25 = doubleArrayOf(0.0, 0.0, 0.0, +25.0, -25.0, +25.0, -25.0, 0.0, 0.0)
		val bowOut = runCase(bow25)
		val bowPhiPre = DoubleArray(9) { k ->
			ContinuousMountingCalibrator.wrapRad(bowOut.phiRad[k] - bowOut.mermaidDeltaDeg[k] * DEG_TO_RAD)
		}
		val preErrs = evalYawErrDeg(bowPhiPre, bowOut.qRawStand, rmGt)
		val postErrs = evalYawErrDeg(bowOut.phiRad, bowOut.qRawStand, rmGt)
		val preThighMae = 0.5 * (abs(preErrs[3]) + abs(preErrs[4]))
		val postThighMae = 0.5 * (abs(postErrs[3]) + abs(postErrs[4]))
		val redPct = (1.0 - postThighMae / preThighMae) * 100.0
		println(
			"[ContinuousMount WalkBow25] walkFwd=${bowOut.walkFwdSamples}, mermaid=${bowOut.mermaidRefined}, " +
				"thighMAE: ${"%.2f".format(preThighMae)} -> ${"%.2f".format(postThighMae)} deg (${"%.1f".format(redPct)}% reduction), " +
				"deltaLegs=${intArrayOf(3, 4, 5, 6).joinToString { "%.2f".format(bowOut.mermaidDeltaDeg[it]) }}",
		)
		assertTrue(bowOut.mermaidRefined, "Bow-legged +-25 deg squat + 30 s walk must trigger Mermaid-Legs walk polish")
		assertTrue(
			redPct >= 80.0,
			"Expected >= 80% thigh error reduction on bow_25deg + 30s walk, got ${"%.1f".format(redPct)}% ($preThighMae -> $postThighMae deg)",
		)
	}

	@Test
	fun testCancelAndStopLeaveZeroRetainedBuffersAndIdleState() {
		val (skel, pair) = makeNineImuSkeleton()
		val (_, imus) = pair
		val cal = ContinuousMountingCalibrator()
		imus[0].resetsHandler.applyContinuousMountingFromStand(Quaternion.IDENTITY, 0f, 0.42f)
		val sentinel = imus[0].resetsHandler.mountRotFix

		cal.start(0L)
		val q = FloatArray(36).apply { for (k in 0 until 9) this[k * 4 + 3] = 1f }
		val a = FloatArray(27)
		val hp = floatArrayOf(0f, 1.6f, 0f)
		val hr = floatArrayOf(0f, 0f, 0f, 1f)
		for (i in 0 until 200) {
			cal.ingestDirectSample(i * 0.02, 511, q, a, hp, hr)
		}
		assertTrue(cal.bufferedFrameCount > 0)
		assertEquals(ContinuousMountingCalibrator.State.CAPTURING, cal.state)

		cal.cancel()
		assertEquals(ContinuousMountingCalibrator.State.IDLE, cal.state)
		assertEquals(0, cal.bufferedFrameCount, "cancel() must clear all capture buffers immediately")
		assertTrue(quatAngleDeg(sentinel, imus[0].resetsHandler.mountRotFix) < 1e-5, "cancel() must never mutate trackers")

		// Stop during SETTLING (before stand lock) -> clean IDLE, zero mutations, valid summary
		cal.start(0L)
		cal.ingestDirectSample(0.2, 511, q, a, hp, hr)
		val out = cal.stopAndApply(skel)
		assertFalse(out.valid)
		assertEquals(ContinuousMountingCalibrator.State.IDLE, cal.state)
		assertEquals(0, cal.bufferedFrameCount)
		assertNotNull(cal.lastResult)
	}

	@Test
	fun testHmdOmegaBlocksPrematureStandLockAndIPoseArmResetSafety() {
		val (skel, pair) = makeNineImuSkeleton()
		val (_, imus) = pair
		val cal = ContinuousMountingCalibrator()
		cal.start(0L)

		val q = FloatArray(36).apply { for (k in 0 until 9) this[k * 4 + 3] = 1f }
		val a = FloatArray(27)
		val hp = floatArrayOf(0f, 1.6f, 0f)

		// 1. Feed 1.0 s settling + 7.0 s where IMUs are 100% still BUT HMD rotates rapidly (30 deg/s)!
		//    Must NOT lock at 2.5 s OR 6.0 s because HMD omegaMax >= 12 deg/s!
		var simT = 0.0
		for (i in 0 until 400) {
			val hmdYaw = Math.toRadians(30.0 * simT).toFloat()
			val qh = EulerAngles(EulerOrder.YZX, 0f, hmdYaw, 0f).toQuaternion().unit()
			val hr = floatArrayOf(qh.x, qh.y, qh.z, qh.w)
			cal.ingestDirectSample(simT, 511, q, a, hp, hr)
			simT += 0.02
		}
		assertEquals(
			ContinuousMountingCalibrator.State.STANDING,
			cal.state,
			"Moving HMD (> 12 deg/s) must prevent premature stand lock even after 6.0 s!",
		)

		// 2. Now hold HMD + IMUs still for 1.2 s -> locks cleanly into CAPTURING!
		val hrStill = floatArrayOf(0f, 0f, 0f, 1f)
		for (i in 0 until 65) {
			cal.ingestDirectSample(simT, 511, q, a, hp, hrStill)
			simT += 0.02
		}
		assertEquals(ContinuousMountingCalibrator.State.CAPTURING, cal.state)
		cal.cancel()

		// 3. Verify applyContinuousMountingFromStand treats upper arms strictly as I-pose (tposeDownFix = IDENTITY)
		val arm = imus[7] // LEFT_UPPER_ARM
		val qRawStand = EulerAngles(EulerOrder.YZX, 0.2f, -0.5f, 0.3f).toQuaternion().unit()
		arm.setRotation(qRawStand)
		arm.resetsHandler.applyContinuousMountingFromStand(qRawStand, 0.4f, -0.8f)
		val expectedStand = EulerAngles(EulerOrder.YZX, 0f, 0.4f, 0f).toQuaternion().unit()
		assertTrue(
			quatAngleDeg(expectedStand, arm.getRotation()) < 0.02,
			"Continuous mounting on arm must map I-pose stand directly to Ry(hmdYawStand), got ${quatAngleDeg(expectedStand, arm.getRotation())} deg",
		)
	}

	private fun loadSlimebinFullRateSlice(
		file: File,
		tStartS: Double,
		tEndS: Double,
		stride: Int = 1,
	): Slimebin50Hz {
		val bytes = file.readBytes()
		val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
		val recBytes = 776
		val nTotal = (bytes.size - 32) / recBytes
		val t0Ns = bb.getLong(32)

		val keepIdx = ArrayList<Int>(nTotal / maxOf(1, stride))
		var f = 0
		while (f < nTotal) {
			val base = 32 + f * recBytes
			val tSec = (bb.getLong(base) - t0Ns) * 1e-9
			if (tSec in tStartS..tEndS) {
				keepIdx.add(f)
			}
			f += maxOf(1, stride)
		}

		val n = keepIdx.size
		val t = DoubleArray(n)
		val rc = IntArray(n)
		val qRaw = Array(n) { FloatArray(36) }
		val qAdj = Array(n) { FloatArray(36) }
		val aRaw = Array(n) { FloatArray(27) }
		val hmdPos = Array(n) { FloatArray(3) }
		val hmdRot = Array(n) { FloatArray(4) }

		for (i in 0 until n) {
			val base = 32 + keepIdx[i] * recBytes
			t[i] = (bb.getLong(base) - t0Ns) * 1e-9
			rc[i] = bb.getInt(base + 20)
			hmdPos[i][0] = bb.getFloat(base + 24)
			hmdPos[i][1] = bb.getFloat(base + 28)
			hmdPos[i][2] = bb.getFloat(base + 32)
			hmdRot[i][0] = bb.getFloat(base + 36)
			hmdRot[i][1] = bb.getFloat(base + 40)
			hmdRot[i][2] = bb.getFloat(base + 44)
			hmdRot[i][3] = bb.getFloat(base + 48)
			for (j in 0 until 9) {
				val o = base + 120 + j * 48
				qRaw[i][j * 4 + 0] = bb.getFloat(o + 0)
				qRaw[i][j * 4 + 1] = bb.getFloat(o + 4)
				qRaw[i][j * 4 + 2] = bb.getFloat(o + 8)
				qRaw[i][j * 4 + 3] = bb.getFloat(o + 12)
				qAdj[i][j * 4 + 0] = bb.getFloat(o + 16)
				qAdj[i][j * 4 + 1] = bb.getFloat(o + 20)
				qAdj[i][j * 4 + 2] = bb.getFloat(o + 24)
				qAdj[i][j * 4 + 3] = bb.getFloat(o + 28)
				aRaw[i][j * 3 + 0] = bb.getFloat(o + 32)
				aRaw[i][j * 3 + 1] = bb.getFloat(o + 36)
				aRaw[i][j * 3 + 2] = bb.getFloat(o + 40)
			}
		}
		return Slimebin50Hz(t, rc, qRaw, qAdj, aRaw, hmdPos, hmdRot)
	}

	@Test
	fun testFullRate162Hz105837CleanAndBow25MermaidPlusZeroBufferRetention() {
		org.junit.jupiter.api.Assumptions.assumeTrue(REAL_SLIMEBIN_105837.exists(), "Local recording not present: ${REAL_SLIMEBIN_105837.path}")
		val fullAll = loadSlimebinFullRateSlice(REAL_SLIMEBIN_105837, 136.0, 260.0, stride = 1)
		val sess50 = loadSlimebin50Hz(REAL_SLIMEBIN_105837)
		val rmGt = extractGroundTruthRMount(sess50, 143.12, 3)

		val (skel, _) = makeNineImuSkeleton()
		val strap = OnlineTrackerPositionEstimator().apply { setNominalPriorsFromSkeleton(skel) }
		val uNom = Array(OnlineTrackerPositionEstimator.NUM_EDGES) { e -> DoubleArray(6).also { strap.copyEdgePrior(e, it) } }

		val standIdx = fullAll.t.indices.filter { fullAll.t[it] in 137.4..138.8 }
		val rStandGt = Array(9) { k ->
			ContinuousMountingCalibrator.meanRotationSo3(
				standIdx.map { idx ->
					DoubleArray(9).also {
						val o = k * 4
						val q = fullAll.qRaw[idx]
						ContinuousMountingCalibrator.quatToMat3(
							q[o].toDouble(),
							q[o + 1].toDouble(),
							q[o + 2].toDouble(),
							q[o + 3].toDouble(),
							it,
						)
					}
				},
			)
		}

		fun runCase162(bowDeg: DoubleArray): ContinuousMountingCalibrator.SolveOutcome {
			val cal = ContinuousMountingCalibrator()
			cal.start(0L)
			var simT = 0.0
			var kPad = 0
			while (cal.state != ContinuousMountingCalibrator.State.CAPTURING && kPad < 600) {
				val idx = if (kPad < standIdx.size) standIdx[kPad] else standIdx.last()
				cal.ingestDirectSample(simT, 511, fullAll.qRaw[idx], fullAll.aRaw[idx], fullAll.hmdPos[idx], fullAll.hmdRot[idx])
				simT += (1.0 / 162.0)
				kPad++
			}
			assertEquals(ContinuousMountingCalibrator.State.CAPTURING, cal.state)

			val rTmp = DoubleArray(9)
			for (idx in fullAll.t.indices) {
				if (fullAll.t[idx] !in 139.0..145.6) continue
				val qMod = fullAll.qRaw[idx].copyOf()
				for (k in 0 until 9) {
					if (bowDeg[k] != 0.0) {
						val o = k * 4
						ContinuousMountingCalibrator.quatToMat3(
							qMod[o].toDouble(),
							qMod[o + 1].toDouble(),
							qMod[o + 2].toDouble(),
							qMod[o + 3].toDouble(),
							rTmp,
						)
						val bRad = bowDeg[k] * DEG_TO_RAD
						val dRw = mul3(rTmp, transpose3(rStandGt[k]))
						val dRwBow = mul3(mul3(rotYMat(bRad), dRw), rotYMat(-bRad))
						val rBow = mul3(dRwBow, rStandGt[k])
						val qb = ContinuousMountingCalibrator.mat3ToQuat(rBow)
						qMod[o + 0] = qb.x
						qMod[o + 1] = qb.y
						qMod[o + 2] = qb.z
						qMod[o + 3] = qb.w
					}
				}
				cal.ingestDirectSample(simT, 511, qMod, fullAll.aRaw[idx], fullAll.hmdPos[idx], fullAll.hmdRot[idx])
				simT += (1.0 / 162.0)
			}

			for (idx in fullAll.t.indices) {
				if (fullAll.t[idx] !in 222.5..255.0) continue
				cal.ingestDirectSample(simT, 511, fullAll.qRaw[idx], fullAll.aRaw[idx], fullAll.hmdPos[idx], fullAll.hmdRot[idx])
				simT += (1.0 / 162.0)
			}
			assertTrue(cal.bufferedFrameCount > 4500, "Expected full 162 Hz buffer > 4500 frames, got ${cal.bufferedFrameCount}")
			val out = cal.stopAndSolve(uNom)
			assertEquals(0, cal.bufferedFrameCount, "Capture buffers MUST be cleared immediately on stopAndSolve")
			return out
		}

		val cleanOut = runCase162(DoubleArray(9))
		val cleanErrs = evalYawErrDeg(cleanOut.phiRad, cleanOut.qRawStand, rmGt)
		val cleanThighDelta = abs(cleanOut.mermaidDeltaDeg[3]) + abs(cleanOut.mermaidDeltaDeg[4])
		val cleanLegsMae = intArrayOf(3, 4, 5, 6).map { abs(cleanErrs[it]) }.average()
		println("[ContinuousMount 162Hz Clean] walkFwd=${cleanOut.walkFwdSamples}, thighDelta=${"%.2f".format(cleanThighDelta)}, legsMAE=${"%.2f".format(cleanLegsMae)}")
		assertTrue(cleanOut.walkFwdSamples >= 150)
		assertEquals(0.0, cleanThighDelta, 1e-6)
		assertTrue(cleanLegsMae < 1.5)

		val bow25 = doubleArrayOf(0.0, 0.0, 0.0, +25.0, -25.0, +25.0, -25.0, 0.0, 0.0)
		val bowOut = runCase162(bow25)
		val bowPhiPre = DoubleArray(9) { k -> ContinuousMountingCalibrator.wrapRad(bowOut.phiRad[k] - bowOut.mermaidDeltaDeg[k] * DEG_TO_RAD) }
		val preErrs = evalYawErrDeg(bowPhiPre, bowOut.qRawStand, rmGt)
		val postErrs = evalYawErrDeg(bowOut.phiRad, bowOut.qRawStand, rmGt)
		val preThighMae = 0.5 * (abs(preErrs[3]) + abs(preErrs[4]))
		val postThighMae = 0.5 * (abs(postErrs[3]) + abs(postErrs[4]))
		val redPct = (1.0 - postThighMae / preThighMae) * 100.0
		println("[ContinuousMount 162Hz Bow25] walkFwd=${bowOut.walkFwdSamples}, merm=${bowOut.mermaidRefined}, thighMAE=${"%.2f".format(preThighMae)}->${"%.2f".format(postThighMae)} (${"%.1f".format(redPct)}%)")
		assertTrue(bowOut.mermaidRefined)
		assertTrue(redPct >= 80.0)
	}

	@Test
	fun testNonSquatPureWalkZpSvf4ChainingResolves105837WalkAndRejects095645() {
		val fWalkBad = File("E:/Development/SlimeVR/Inverse Kinematic Heading Recovery/sessions_highrate/rec_2026-11-23_095645.slimebin")
		org.junit.jupiter.api.Assumptions.assumeTrue(REAL_SLIMEBIN_105837.exists() && fWalkBad.exists())

		// 1. Real 105837 pure walk [221.0..265.0] with ZERO squats -> non-squat zpSVF4 chaining solves torso+legs!
		val slWalk = loadSlimebinFullRateSlice(REAL_SLIMEBIN_105837, 221.0, 265.0, stride = 1)
		val (skel, pair) = makeNineImuSkeleton()
		val (head, imus) = pair
		val strap = OnlineTrackerPositionEstimator().apply { setNominalPriorsFromSkeleton(skel) }
		val cal = ContinuousMountingCalibrator()
		val tBaseNs = (slWalk.t[0] * 1e9).toLong()
		cal.start(tBaseNs)
		for (i in slWalk.t.indices) {
			val nowNs = (slWalk.t[i] * 1e9).toLong()
			head.position = Vector3(slWalk.hmdPos[i][0], slWalk.hmdPos[i][1], slWalk.hmdPos[i][2])
			head.setRotation(Quaternion(slWalk.hmdRot[i][3], slWalk.hmdRot[i][0], slWalk.hmdRot[i][1], slWalk.hmdRot[i][2]).unit())
			head.dataTick()
			for (k in 0 until 9) {
				val qo = k * 4
				val qRawK = Quaternion(slWalk.qRaw[i][qo + 3], slWalk.qRaw[i][qo], slWalk.qRaw[i][qo + 1], slWalk.qRaw[i][qo + 2]).unit()
				imus[k].setRotation(qRawK)
				val ao = k * 3
				val aWorld = Vector3(slWalk.aRaw[i][ao], slWalk.aRaw[i][ao + 1], slWalk.aRaw[i][ao + 2])
				imus[k].setAcceleration(qRawK.inv().sandwich(aWorld))
				imus[k].dataTick()
			}
			// Keep timestamps deterministic at true recorded spacing (~6.2 ms >= 5 ms)
			cal.tickFromSkeleton(skel, nowNs)
		}
		val out105837 = cal.stopAndApply(skel, strap)
		println("[NonSquatWalk 105837] valid=${out105837.valid}, summary=${out105837.result.summary}, walkFwd=${out105837.walkFwdSamples}")
		assertTrue(out105837.valid)
		assertTrue(out105837.result.summary.contains("ZP-SVF4 walk"), "Expected ZP-SVF4 walk fallback: ${out105837.result.summary}")
		// Core torso + legs (HIP, WAIST, CHEST, L/R THIGH, L/R SHIN) should lock cleanly
		for (k in intArrayOf(0, 1, 2, 3, 4, 5, 6)) {
			assertTrue(out105837.confident[k], "Expected ${ContinuousMountingCalibrator.BODY_PARTS[k]} locked via pure walk chaining")
		}

		// 2. Weak/gappy 095645_walk [0.0..61.7] -> strict inf >= 400 gate rejects weak hip/legs!
		val slBad = loadSlimebinFullRateSlice(fWalkBad, 0.0, 61.7, stride = 1)
		val calBad = ContinuousMountingCalibrator()
		calBad.start((slBad.t[0] * 1e9).toLong())
		for (i in slBad.t.indices) {
			val tSec = slBad.t[i] - slBad.t[0]
			calBad.ingestDirectSample(tSec, 511, slBad.qRaw[i], slBad.aRaw[i], slBad.hmdPos[i], slBad.hmdRot[i])
		}
		val outBad = calBad.stopAndSolve()
		val legLocksBad = intArrayOf(3, 4, 5, 6).count { outBad.confident[it] }
		println("[NonSquatWalk 095645] applied=${outBad.result.appliedCount}/9, legLocks=$legLocksBad, summary=${outBad.result.summary}")
		assertTrue(legLocksBad < 4 || !outBad.confident[0], "Weak/gappy 095645 must NOT falsely lock full torso+legs!")
		assertEquals(0, calBad.bufferedFrameCount)
	}

	@Test
	fun testWindowedStandLockRateInvariantAcrossJitterAndRejectsMotion() {
		// (a) Rate invariance across 50 Hz, 100 Hz, and 162 Hz under realistic 0.033 deg/tick
		//     IMU jitter (~5.35 deg/s raw 6 ms frame-to-frame delta at 162 Hz, which stalled the old 1-tick gate).
		val aZero = FloatArray(27)
		val hrStill = floatArrayOf(0f, 0f, 0f, 1f)
		for (hz in intArrayOf(50, 100, 162)) {
			val cal = ContinuousMountingCalibrator()
			cal.start(0L)
			val dt = 1.0 / hz
			val nSteps = (3.5 * hz).toInt()
			var lockTimeAfterSettling = Double.NaN
			for (i in 0 until nSteps) {
				val tSec = i * dt
				// Inject +/-0.0165 deg multi-axis alternating jitter (0.033 deg/tick = 5.35 deg/s at 162 Hz)
				val sign = if ((i and 1) == 0) 1.0 else -1.0
				val qJitter = FloatArray(36)
				for (k in 0 until 9) {
					val ax = (0.012 * sign * (if (k % 2 == 0) 1.0 else -1.0)).toFloat()
					val az = (0.0113 * sign * (if (k % 3 == 0) 1.0 else -1.0)).toFloat()
					val q = EulerAngles(EulerOrder.YZX, Math.toRadians(ax.toDouble()).toFloat(), 0f, Math.toRadians(az.toDouble()).toFloat()).toQuaternion().unit()
					qJitter[k * 4 + 0] = q.x
					qJitter[k * 4 + 1] = q.y
					qJitter[k * 4 + 2] = q.z
					qJitter[k * 4 + 3] = q.w
				}
				val hp = floatArrayOf(0f, (1.60 + 0.001 * sin(2.0 * PI * 0.25 * tSec)).toFloat(), 0f)
				cal.ingestDirectSample(tSec, 511, qJitter, aZero, hp, hrStill)
				if (lockTimeAfterSettling.isNaN() && cal.state == ContinuousMountingCalibrator.State.CAPTURING) {
					lockTimeAfterSettling = tSec - ContinuousMountingCalibrator.SETTLING_SEC
				}
			}
			assertEquals(
				ContinuousMountingCalibrator.State.CAPTURING,
				cal.state,
				"Quiet standing at $hz Hz with 0.033 deg/tick jitter must lock into CAPTURING",
			)
			assertTrue(
				lockTimeAfterSettling in 1.0..1.35,
				"Expected $hz Hz quiet standing lock in 1.0..1.35 s after settling (not 6.0 s!), got $lockTimeAfterSettling s",
			)
			cal.cancel()
		}

		// (b) Active turning, active squatting, and slow vertical crouch creep MUST NOT falsely lock;
		//     once the user returns upright and stands still at 162 Hz with 0.04 deg/tick raw jitter,
		//     the fast windowed stand lock triggers in ~1.0-1.35 s (matching 051732 behavior without Downloads dependency).
		val calMotion = ContinuousMountingCalibrator()
		calMotion.start(0L)
		val dt162 = 1.0 / 162.0
		var simT = 0.0
		val qBuf = FloatArray(36)

		fun feedMotionStep(imuPitchDeg: Double, imuYawDeg: Double, hmdY: Double, hmdYawDeg: Double, stepIdx: Int) {
			val sgn = if ((stepIdx and 1) == 0) 1.0 else -1.0
			for (k in 0 until 9) {
				val jDeg = 0.019 * sgn * (if (k % 2 == 0) 1.0 else -1.0) // 0.038 deg/tick = 6.16 deg/s at 162 Hz
				val q = EulerAngles(
					EulerOrder.YZX,
					Math.toRadians(imuPitchDeg + jDeg).toFloat(),
					Math.toRadians(imuYawDeg).toFloat(),
					Math.toRadians(jDeg * 0.5).toFloat(),
				).toQuaternion().unit()
				qBuf[k * 4 + 0] = q.x
				qBuf[k * 4 + 1] = q.y
				qBuf[k * 4 + 2] = q.z
				qBuf[k * 4 + 3] = q.w
			}
			val qh = EulerAngles(EulerOrder.YZX, 0f, Math.toRadians(hmdYawDeg).toFloat(), 0f).toQuaternion().unit()
			calMotion.ingestDirectSample(
				simT,
				511,
				qBuf,
				aZero,
				floatArrayOf(0f, hmdY.toFloat(), 0f),
				floatArrayOf(qh.x, qh.y, qh.z, qh.w),
			)
			simT += dt162
		}

		// 1.0 s settling
		for (i in 0 until 165) {
			feedMotionStep(0.0, 0.0, 1.60, 0.0, i)
		}
		assertEquals(ContinuousMountingCalibrator.State.STANDING, calMotion.state)

		// 1.5 s turning at 14 deg/s (> 5 deg/s over 0.20 s) -> must stay STANDING
		for (i in 0 until (1.5 * 162).toInt()) {
			val tLocal = i * dt162
			feedMotionStep(0.0, 14.0 * tLocal, 1.60, 14.0 * tLocal, i)
		}
		assertEquals(ContinuousMountingCalibrator.State.STANDING, calMotion.state, "Active 14 deg/s turning must not lock")

		// 1.5 s active squatting (hmdY 1.60 -> 1.15 -> 1.60 m, torso/legs pitching 35 deg) -> must stay STANDING
		for (i in 0 until (1.5 * 162).toInt()) {
			val phase = i / (1.5 * 162)
			val s = sin(PI * phase)
			feedMotionStep(35.0 * s, 21.0, 1.60 - 0.45 * s, 21.0, i)
		}
		assertEquals(ContinuousMountingCalibrator.State.STANDING, calMotion.state, "Active squatting must not lock")

		// 1.2 s slow vertical crouch creep (0.16 m/s HMD descent with flat orientation) -> HMD vertical check blocks lock
		for (i in 0 until (1.2 * 162).toInt()) {
			val tLocal = i * dt162
			feedMotionStep(0.0, 21.0, 1.60 - 0.16 * tLocal, 21.0, i)
		}
		assertEquals(ContinuousMountingCalibrator.State.STANDING, calMotion.state, "Slow vertical crouch descent must not lock")

		// Return upright (hmdY = 1.60 m) and stand quietly at 162 Hz with 6.16 deg/s raw 6 ms jitter -> fast-locks (< 6.0 s total!)
		val tQuietStart = simT
		var quietLockDelay = Double.NaN
		for (i in 0 until (1.6 * 162).toInt()) {
			feedMotionStep(0.0, 21.0, 1.60, 21.0, i)
			if (quietLockDelay.isNaN() && calMotion.state == ContinuousMountingCalibrator.State.CAPTURING) {
				quietLockDelay = simT - tQuietStart
				break
			}
		}
		assertEquals(ContinuousMountingCalibrator.State.CAPTURING, calMotion.state, "Post-motion upright stand must fast-lock cleanly")
		assertTrue(
			quietLockDelay in 1.0..1.35,
			"Expected post-motion 162 Hz quiet stand fast-lock in 1.0..1.35 s, got $quietLockDelay s",
		)
		calMotion.cancel()
	}

	@Test
	fun testSyntheticSideGlancesAtStandLockSquatAndStopAchieveUnder2DegErrorAndStraightHeading() {
		// Arbitrary strap mounting offsets + arbitrary per-IMU sensor world drift, body physically facing room 0 deg (-Z)
		val truePhiDeg = doubleArrayOf(35.0, -70.0, 125.0, -45.0, 95.0, -140.0, 55.0, 110.0, -115.0)
		val driftDeg = doubleArrayOf(-25.0, 60.0, -110.0, 40.0, -85.0, 130.0, -45.0, 75.0, -30.0)
		val rmTrue = Array(9) { k -> rotYMat(-truePhiDeg[k] * DEG_TO_RAD) }
		val driftMat = Array(9) { k -> rotYMat(driftDeg[k] * DEG_TO_RAD) }
		val rmTrueT = Array(9) { k -> transpose3(rmTrue[k]) }
		val standRaw = Array(9) { k -> mul3(driftMat[k], rmTrueT[k]) }
		val dt = 1.0 / 162.0

		fun rotXMat(rad: Double): DoubleArray {
			val c = cos(rad)
			val s = sin(rad)
			return doubleArrayOf(
				1.0, 0.0, 0.0,
				0.0, c, -s,
				0.0, s, c,
			)
		}

		fun feedPhase(
			skel: HumanSkeleton,
			head: Tracker,
			imus: Array<Tracker>,
			cal: ContinuousMountingCalibrator,
			tStart: Double,
			dur: Double,
			fn: (tLocal: Double) -> Triple<Double, Double, Pair<Double, Double>>, // hmdYawDeg, hmdY, (torsoPitchDeg, thighPitchDeg)
		): Double {
			var t = tStart
			val nSteps = (dur / dt).toInt()
			for (i in 0 until nSteps) {
				val (hyDeg, hyM, pitches) = fn(i * dt)
				val (tpDeg, thDeg) = pitches
				head.position = Vector3(0f, hyM.toFloat(), 0f)
				val qH = EulerAngles(EulerOrder.YZX, 0f, (hyDeg * DEG_TO_RAD).toFloat(), 0f).toQuaternion().unit()
				head.setRotation(qH)
				for (k in 0 until 9) {
					val segPitchRad = when {
						k in 0..2 -> (-tpDeg * DEG_TO_RAD)
						k == 3 || k == 4 -> (thDeg * DEG_TO_RAD)
						k == 5 || k == 6 -> (-0.5 * thDeg * DEG_TO_RAD)
						else -> (-0.7 * tpDeg * DEG_TO_RAD)
					}
					// Physical sensor rotation: R_raw = Ry(drift_k) * Rx(segPitch_k) * Rm_true^T
					val rRaw = mul3(driftMat[k], mul3(rotXMat(segPitchRad), rmTrueT[k]))
					imus[k].setRotation(ContinuousMountingCalibrator.mat3ToQuat(rRaw))
					imus[k].setAcceleration(Vector3.NULL)
				}
				cal.tickFromSkeleton(skel, (t * 1e9).toLong())
				t += dt
			}
			return t
		}

		// Case (a): Cold un-reset skeleton; +45 deg glance during settling, steady 0 deg standLock, -35 deg glance during squat, -42 deg glance at Stop
		val (skelCold, pairCold) = makeNineImuSkeleton()
		val (headCold, imusCold) = pairCold
		val calCold = ContinuousMountingCalibrator()
		calCold.start(0L)
		var tc = 0.0
		tc = feedPhase(skelCold, headCold, imusCold, calCold, tc, 1.0) { _ -> Triple(+45.0, 1.65, 0.0 to 0.0) }
		tc = feedPhase(skelCold, headCold, imusCold, calCold, tc, 2.5) { _ -> Triple(0.0, 1.65, 0.0 to 0.0) }
		assertEquals(ContinuousMountingCalibrator.State.CAPTURING, calCold.state)
		tc = feedPhase(skelCold, headCold, imusCold, calCold, tc, 4.0) { tl ->
			val s = sin(PI * (tl / 4.0))
			val yawGlance = -35.0 + 15.0 * sin(2.0 * PI * (tl / 4.0)) // strong side glance during squat
			Triple(yawGlance, 1.65 - 0.55 * s, (45.0 * s) to (60.0 * s))
		}
		feedPhase(skelCold, headCold, imusCold, calCold, tc, 1.0) { _ -> Triple(-42.0, 1.65, 0.0 to 0.0) }
		val outCold = calCold.stopAndApply(skelCold)
		assertTrue(outCold.valid)
		assertEquals(9, outCold.result.appliedCount)
		val coldMountErrs = evalYawErrDeg(outCold.phiRad, outCold.qRawStand, rmTrue)
		val coldMaxMountErr = coldMountErrs.maxOf { abs(it) }
		assertTrue(coldMaxMountErr < 2.0, "Cold side-glance max mount error must be < 2 deg, got $coldMaxMountErr (${coldMountErrs.toList()})")
		for (k in 0 until 9) {
			imusCold[k].setRotation(ContinuousMountingCalibrator.mat3ToQuat(standRaw[k]))
			val yPredDeg = ContinuousMountingCalibrator.hmdYawRad(imusCold[k].getRotation()) * RAD_TO_DEG
			assertTrue(abs(yPredDeg) < 2.0, "Cold body yaw[$k] must stay dead-straight (< 2 deg), got $yPredDeg deg")
		}

		// Case (b): Pre-calibrated skeleton with +25 deg drifted TapDetection yaw; StandLock 0 deg, +35 deg glance during squat, -42 deg at Stop
		val (skelCal, pairCal) = makeNineImuSkeleton()
		val (headCal, imusCal) = pairCal
		headCal.position = Vector3(0f, 1.65f, 0f)
		headCal.setRotation(EulerAngles(EulerOrder.YZX, 0f, (25.0 * DEG_TO_RAD).toFloat(), 0f).toQuaternion().unit())
		for (k in 0 until 9) imusCal[k].setRotation(ContinuousMountingCalibrator.mat3ToQuat(standRaw[k]))
		skelCal.resetTrackersFull("junit_drifted_25")

		val calWarm = ContinuousMountingCalibrator()
		calWarm.start(0L)
		var tw = 0.0
		tw = feedPhase(skelCal, headCal, imusCal, calWarm, tw, 2.5) { _ -> Triple(0.0, 1.65, 0.0 to 0.0) }
		assertEquals(ContinuousMountingCalibrator.State.CAPTURING, calWarm.state)
		tw = feedPhase(skelCal, headCal, imusCal, calWarm, tw, 4.0) { tl ->
			val s = sin(PI * (tl / 4.0))
			Triple(+35.0, 1.65 - 0.55 * s, (45.0 * s) to (60.0 * s))
		}
		feedPhase(skelCal, headCal, imusCal, calWarm, tw, 1.0) { _ -> Triple(-42.0, 1.65, 0.0 to 0.0) }
		val outWarm = calWarm.stopAndApply(skelCal)
		assertTrue(outWarm.valid)
		assertEquals(9, outWarm.result.appliedCount)
		val warmMountErrs = evalYawErrDeg(outWarm.phiRad, outWarm.qRawStand, rmTrue)
		val warmMaxMountErr = warmMountErrs.maxOf { abs(it) }
		assertTrue(warmMaxMountErr < 2.0, "Drifted-remount side-glance max mount error must be < 2 deg, got $warmMaxMountErr (${warmMountErrs.toList()})")
		for (k in 0 until 9) {
			imusCal[k].setRotation(ContinuousMountingCalibrator.mat3ToQuat(standRaw[k]))
			val yPredDeg = ContinuousMountingCalibrator.hmdYawRad(imusCal[k].getRotation()) * RAD_TO_DEG
			assertTrue(abs(yPredDeg) < 1.5, "Auto-mount must clear +25 deg stale drift and NOT snap toward +35/-42 deg glances, got $yPredDeg deg")
		}

		// Case (c): Whole-body +-30 deg yaw turn between Squat #1 and Squat #2 (plus independent +-40 deg neck turns!)
		val (skelTurn, pairTurn) = makeNineImuSkeleton()
		val (headTurn, imusTurn) = pairTurn
		val calTurn = ContinuousMountingCalibrator()
		fun feedBodyTurnPhase(
			tStart: Double,
			dur: Double,
			fn: (tLocal: Double) -> Triple<Double, Double, Pair<Double, Pair<Double, Double>>>, // bodyYawDeg, headRelYawDeg, (hmdY, (tpDeg, thDeg))
		): Double {
			var t = tStart
			val nSteps = (dur / dt).toInt()
			for (i in 0 until nSteps) {
				val (byDeg, hRelDeg, geom) = fn(i * dt)
				val (hyM, pitches) = geom
				val (tpDeg, thDeg) = pitches
				headTurn.position = Vector3(0f, hyM.toFloat(), 0f)
				val hyDeg = byDeg + hRelDeg
				headTurn.setRotation(EulerAngles(EulerOrder.YZX, 0f, (hyDeg * DEG_TO_RAD).toFloat(), 0f).toQuaternion().unit())
				val bodyRot = rotYMat(byDeg * DEG_TO_RAD)
				for (k in 0 until 9) {
					val segPitchRad = when {
						k in 0..2 -> (-tpDeg * DEG_TO_RAD)
						k == 3 || k == 4 -> (thDeg * DEG_TO_RAD)
						k == 5 || k == 6 -> (-0.5 * thDeg * DEG_TO_RAD)
						else -> (-0.7 * tpDeg * DEG_TO_RAD)
					}
					// R_raw = Ry(drift_k) * Ry(bodyYaw) * Rx(segPitch_k) * Rm_true^T
					val rRaw = mul3(driftMat[k], mul3(bodyRot, mul3(rotXMat(segPitchRad), rmTrueT[k])))
					imusTurn[k].setRotation(ContinuousMountingCalibrator.mat3ToQuat(rRaw))
					imusTurn[k].setAcceleration(Vector3.NULL)
				}
				calTurn.tickFromSkeleton(skelTurn, (t * 1e9).toLong())
				t += dt
			}
			return t
		}

		calTurn.start(0L)
		var tt = 0.0
		// StandLock with +35 deg head glance
		tt = feedBodyTurnPhase(tt, 2.5) { _ -> Triple(0.0, +35.0, 1.65 to (0.0 to 0.0)) }
		assertEquals(ContinuousMountingCalibrator.State.CAPTURING, calTurn.state)
		// Squat #1 at bodyYaw = 0 deg with -40 deg head glance
		tt = feedBodyTurnPhase(tt, 3.0) { tl ->
			val s = sin(PI * (tl / 3.0))
			Triple(0.0, -40.0, (1.65 - 0.55 * s) to ((45.0 * s) to (60.0 * s)))
		}
		// Upright body turn from 0 deg to +30 deg, then Squat #2 at bodyYaw = +30 deg with -35 deg head glance
		tt = feedBodyTurnPhase(tt, 2.0) { tl ->
			val u = (tl / 2.0).coerceIn(0.0, 1.0)
			Triple(30.0 * u, +25.0, 1.65 to (0.0 to 0.0))
		}
		tt = feedBodyTurnPhase(tt, 3.0) { tl ->
			val s = sin(PI * (tl / 3.0))
			Triple(30.0, -35.0, (1.65 - 0.55 * s) to ((45.0 * s) to (60.0 * s)))
		}
		// Upright body turn from +30 deg to -30 deg, then Squat #3 at bodyYaw = -30 deg, then look -45 deg for Stop
		tt = feedBodyTurnPhase(tt, 2.5) { tl ->
			val u = (tl / 2.5).coerceIn(0.0, 1.0)
			Triple(30.0 - 60.0 * u, 0.0, 1.65 to (0.0 to 0.0))
		}
		tt = feedBodyTurnPhase(tt, 3.0) { tl ->
			val s = sin(PI * (tl / 3.0))
			Triple(-30.0, +40.0, (1.65 - 0.55 * s) to ((45.0 * s) to (60.0 * s)))
		}
		feedBodyTurnPhase(tt, 1.0) { _ -> Triple(-30.0, -45.0, 1.65 to (0.0 to 0.0)) }
		val outTurn = calTurn.stopAndApply(skelTurn)
		assertTrue(outTurn.valid)
		assertEquals(9, outTurn.result.appliedCount)
		val turnMaxErr = evalYawErrDeg(outTurn.phiRad, outTurn.qRawStand, rmTrue).maxOf { abs(it) }
		assertTrue(turnMaxErr < 2.0, "Whole-body +-30 deg turn + +-40 deg neck turns must keep mount error < 2 deg, got $turnMaxErr")
	}

	@Test
	fun testReal120851Rc1EliminatesSidewaysMountSkewAndPostStopJump() {
		org.junit.jupiter.api.Assumptions.assumeTrue(REAL_SLIMEBIN_120851.exists(), "Local recording not present: ${REAL_SLIMEBIN_120851.path}")
		val sess = loadSlimebinFullRateSlice(REAL_SLIMEBIN_120851, 24.0, 56.0, stride = 1)
		val (skel, pair) = makeNineImuSkeleton()
		val (head, imus) = pair

		// Seed torso trackers with exact pre-rc1 calibrated heading from 120851 (chest facing mirror ~-102.2 deg at t=26.5)
		val initIdx = sess.t.indices.first { sess.t[it] >= 26.5 }
		val chQAdjInit = Quaternion(
			sess.qAdj[initIdx][2 * 4 + 3],
			sess.qAdj[initIdx][2 * 4 + 0],
			sess.qAdj[initIdx][2 * 4 + 1],
			sess.qAdj[initIdx][2 * 4 + 2],
		).unit()
		val torsoYawPreRc1 = ContinuousMountingCalibrator.hmdYawRad(chQAdjInit).toFloat()
		head.position = Vector3(sess.hmdPos[initIdx][0], sess.hmdPos[initIdx][1], sess.hmdPos[initIdx][2])
		head.setRotation(EulerAngles(EulerOrder.YZX, 0f, torsoYawPreRc1, 0f).toQuaternion().unit())
		for (k in 0 until 9) {
			val qo = k * 4
			imus[k].setRotation(Quaternion(sess.qRaw[initIdx][qo + 3], sess.qRaw[initIdx][qo], sess.qRaw[initIdx][qo + 1], sess.qRaw[initIdx][qo + 2]).unit())
		}
		skel.resetTrackersFull("pre_rc1")

		val cal = ContinuousMountingCalibrator()
		val tStartIdx = sess.t.indices.first { sess.t[it] >= 24.5 }
		val tStopIdx = sess.t.indices.last { sess.t[it] <= 48.90 }
		cal.start((sess.t[tStartIdx] * 1e9).toLong())

		for (i in tStartIdx..tStopIdx) {
			head.position = Vector3(sess.hmdPos[i][0], sess.hmdPos[i][1], sess.hmdPos[i][2])
			head.setRotation(Quaternion(sess.hmdRot[i][3], sess.hmdRot[i][0], sess.hmdRot[i][1], sess.hmdRot[i][2]).unit())
			for (k in 0 until 9) {
				val qo = k * 4
				val ao = k * 3
				imus[k].setRotation(Quaternion(sess.qRaw[i][qo + 3], sess.qRaw[i][qo], sess.qRaw[i][qo + 1], sess.qRaw[i][qo + 2]).unit())
				imus[k].setAcceleration(Vector3(sess.aRaw[i][ao], sess.aRaw[i][ao + 1], sess.aRaw[i][ao + 2]))
			}
			cal.tickFromSkeleton(skel, (sess.t[i] * 1e9).toLong())
		}

		// Record chest yaw immediately before Stop so we verify ZERO +42 deg / -11 deg Stop snap
		val chYawBeforeStop = ContinuousMountingCalibrator.hmdYawRad(imus[2].getRotation()) * RAD_TO_DEG
		val out = cal.stopAndApply(skel)
		assertTrue(out.valid)
		assertEquals(9, out.result.appliedCount, "All 9 trackers must lock cleanly on 120851 rc=1")
		val chYawAtStop = ContinuousMountingCalibrator.hmdYawRad(imus[2].getRotation()) * RAD_TO_DEG
		val stopJumpDeg = abs(ContinuousMountingCalibrator.wrapDeg(chYawAtStop - chYawBeforeStop))
		val distFromStopGlanceDeg = abs(ContinuousMountingCalibrator.wrapDeg(chYawAtStop - (-147.0)))
		assertTrue(distFromStopGlanceDeg > 35.0, "stopAndApply must not snap toward -147 deg Stop glance (chAtStop=$chYawAtStop deg)")
		assertTrue(stopJumpDeg < 5.0, "stopAndApply should stay aligned near forward without +42/-11 deg snap (jump=$stopJumpDeg deg)")
		// Without dhy smearing, CHEST/WAIST/HIP planarity jumps from ~16-20 to > 50!
		assertTrue(out.planarity[0] > 40.0, "HIP planarity should be > 40 without head-turn dhy skew, got ${out.planarity[0]}")
		assertTrue(out.planarity[1] > 45.0, "WAIST planarity should be > 45 without head-turn dhy skew, got ${out.planarity[1]}")
		assertTrue(out.planarity[2] > 45.0, "CHEST planarity should be > 45 without head-turn dhy skew, got ${out.planarity[2]}")

		// Evaluate immediately at post-Stop forward look (t = 55.3 s where head looks forward ~-100.7 deg)
		val postIdx = sess.t.indices.first { sess.t[it] >= 55.3 }
		for (k in 0 until 9) {
			val qo = k * 4
			imus[k].setRotation(Quaternion(sess.qRaw[postIdx][qo + 3], sess.qRaw[postIdx][qo], sess.qRaw[postIdx][qo + 1], sess.qRaw[postIdx][qo + 2]).unit())
		}
		val hYawPostDeg = ContinuousMountingCalibrator.hmdYawRad(
			Quaternion(sess.hmdRot[postIdx][3], sess.hmdRot[postIdx][0], sess.hmdRot[postIdx][1], sess.hmdRot[postIdx][2]).unit(),
		) *
			RAD_TO_DEG
		val chYawPostDeg = ContinuousMountingCalibrator.hmdYawRad(imus[2].getRotation()) * RAD_TO_DEG
		val hpYawPostDeg = ContinuousMountingCalibrator.hmdYawRad(imus[0].getRotation()) * RAD_TO_DEG
		val chOff = ContinuousMountingCalibrator.wrapDeg(chYawPostDeg - hYawPostDeg)
		val hpOff = ContinuousMountingCalibrator.wrapDeg(hpYawPostDeg - hYawPostDeg)
		println("[120851 rc=1 Fixed] yawStand=${"%.2f".format(out.hmdYawStandRad * RAD_TO_DEG)} deg, planarity[0..2]=${"%.1f".format(out.planarity[0])}/${"%.1f".format(out.planarity[1])}/${"%.1f".format(out.planarity[2])}, stopJump=${"%.2f".format(stopJumpDeg)} deg, chOff=${"%.2f".format(chOff)} deg, hpOff=${"%.2f".format(hpOff)} deg")
		assertTrue(abs(chOff) < 2.0, "CHEST must face forward after Stop (< 2.0 deg), got $chOff deg")
		assertTrue(abs(hpOff) < 3.5, "HIP must stay near forward after Stop (< 3.5 deg), got $hpOff deg")
		assertTrue(abs(ContinuousMountingCalibrator.wrapDeg(hpOff - chOff)) < 3.0, "HIP and CHEST headings must align closely (< 3 deg), got diff=${ContinuousMountingCalibrator.wrapDeg(hpOff - chOff)} deg")
	}

	@Test
	fun testHmdOutageAndGuardStabilizingGateMountingTick(@TempDir tmpDir: Path) {
		val (skel, pair) = makeNineImuSkeleton()
		val (head, imus) = pair
		val mgr = IkHeadingManager(skel, configPath = tmpDir.resolve("ik_mnt_gate.yml"), startBackgroundWorker = false)
		try {
			head.position = Vector3(0f, 1.65f, 0f)
			head.setRotation(Quaternion.IDENTITY)
			mgr.handleMountingAction("start")
			var nowNs = 1_000_000_000L
			// Advance 2.5 s while HMD is DISCONNECTED -> must never advance STANDING or lock stand
			head.status = TrackerStatus.DISCONNECTED
			for (step in 0 until 125) {
				nowNs += 20_000_000L
				for (t in imus) t.setRotation(Quaternion.IDENTITY)
				mgr.preUpdatePose(nowNs)
			}
			assertFalse(mgr.mounting.snapshot().standLocked, "HMD disconnect must never allow standLock at dummy identity pose")
			assertEquals(0, mgr.mounting.bufferedFrameCount, "HMD disconnect must not buffer fake stand frames")

			// Restore HMD briefly with large teleport -> HmdRecenterGuard isStabilizing gates mounting tick
			head.status = TrackerStatus.OK
			head.position = Vector3(2.0f, 1.65f, 0f)
			mgr.preUpdatePose(nowNs + 20_000_000L)
			assertEquals(0, mgr.mounting.bufferedFrameCount, "isStabilizing must gate mounting frame ingestion")
		} finally {
			mgr.mounting.cancel()
			mgr.shutdown()
		}
	}

	private fun makeNineImuWithHandsSkeleton(
		includeWaist: Boolean = true,
		includeArms: Boolean = true,
	): Pair<HumanSkeleton, Pair<Tracker, Pair<Array<Tracker?>, Pair<Tracker, Tracker>>>> {
		val head = Tracker(
			device = null, id = 0, name = "HEAD",
			trackerPosition = TrackerPosition.HEAD,
			hasPosition = true, hasRotation = true, isHmd = true,
			allowReset = false, allowMounting = false, trackRotDirection = false,
		).apply { status = TrackerStatus.OK }

		val lHand = Tracker(
			device = null, id = 10, name = "L_HAND",
			trackerPosition = TrackerPosition.LEFT_HAND,
			hasPosition = true, hasRotation = true,
			allowReset = false, allowMounting = false, trackRotDirection = false,
		).apply { status = TrackerStatus.OK }

		val rHand = Tracker(
			device = null, id = 11, name = "R_HAND",
			trackerPosition = TrackerPosition.RIGHT_HAND,
			hasPosition = true, hasRotation = true,
			allowReset = false, allowMounting = false, trackRotDirection = false,
		).apply { status = TrackerStatus.OK }

		val positions = arrayOf(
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
		val imus = Array<Tracker?>(9) { k ->
			if (!includeWaist && k == 1) return@Array null
			if (!includeArms && (k == 7 || k == 8)) return@Array null
			Tracker(
				device = null, id = k + 1, name = positions[k].name,
				trackerPosition = positions[k],
				hasRotation = true, hasAcceleration = true,
				allowReset = true, allowMounting = true, trackRotDirection = false,
			).apply {
				status = TrackerStatus.OK
				setRotation(Quaternion.IDENTITY)
			}
		}
		val all = ArrayList<Tracker>(12)
		all.add(head)
		all.add(lHand)
		all.add(rHand)
		for (t in imus) if (t != null) all.add(t)
		val hpm = HumanPoseManager(all, NIKKI_OFFSETS)
		val skel = HumanSkeleton(hpm, all)
		skel.highRateRecorder.fallbackTrackersOverride = all
		return skel to (head to (imus to (lHand to rHand)))
	}

	private fun rotXMat(rad: Double): DoubleArray {
		val c = cos(rad)
		val s = sin(rad)
		return doubleArrayOf(
			1.0, 0.0, 0.0,
			0.0, c, -s,
			0.0, s, c,
		)
	}

	private fun rotZMat(rad: Double): DoubleArray {
		val c = cos(rad)
		val s = sin(rad)
		return doubleArrayOf(
			c, -s, 0.0,
			s, c, 0.0,
			0.0, 0.0, 1.0,
		)
	}

	private fun mul3Vec(m: DoubleArray, x: Double, y: Double, z: Double): DoubleArray = doubleArrayOf(
		m[0] * x + m[1] * y + m[2] * z,
		m[3] * x + m[4] * y + m[5] * z,
		m[6] * x + m[7] * y + m[8] * z,
	)

	@Test
	fun testBentElbowHandXyzFallbackControllerAndOpticalHtWithCorruptRotAndTeleports() {
		val truePhiDeg = doubleArrayOf(20.0, -35.0, 50.0, -25.0, 45.0, -60.0, 30.0, 42.0, -55.0)
		val driftDeg = doubleArrayOf(-20.0, 35.0, -50.0, 25.0, -45.0, 60.0, -30.0, -42.0, 55.0)
		val rmTrue = Array(9) { k -> rotYMat(-truePhiDeg[k] * DEG_TO_RAD) }
		val rmTrueT = Array(9) { k -> transpose3(rmTrue[k]) }
		val driftMat = Array(9) { k -> rotYMat(driftDeg[k] * DEG_TO_RAD) }
		val dt = 0.02

		val headShift = NIKKI_OFFSETS[SkeletonConfigOffsets.HEAD]!!.toDouble()
		val neckLen = NIKKI_OFFSETS[SkeletonConfigOffsets.NECK]!!.toDouble()
		val shWidth = NIKKI_OFFSETS[SkeletonConfigOffsets.SHOULDERS_WIDTH]!!.toDouble()
		val shDist = 0.08
		val lUa = NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_ARM]!!.toDouble()
		val lLa = NIKKI_OFFSETS[SkeletonConfigOffsets.LOWER_ARM]!!.toDouble()

		for (isController in booleanArrayOf(true, false)) {
			val dHand = if (isController) lLa + 0.11 else lLa
			val (skel, bundle) = makeNineImuWithHandsSkeleton()
			val (head, rest) = bundle
			val (imus, hands) = rest
			val (lHand, rHand) = hands
			val cal = ContinuousMountingCalibrator()
			var t = 0.0
			cal.start(0L)

			fun stepPose(
				tpDeg: Double,
				thDeg: Double,
				lUaPitchDeg: Double,
				lUaRollDeg: Double,
				lUaYawDeg: Double,
				lFlexDeg: Double,
				rUaPitchDeg: Double,
				rUaRollDeg: Double,
				rUaYawDeg: Double,
				rFlexDeg: Double,
				stepIdx: Int,
			) {
				val hp = doubleArrayOf(0.0, 1.60 - 0.30 * sin(thDeg * DEG_TO_RAD).coerceAtLeast(0.0), 0.0)
				head.position = Vector3(hp[0].toFloat(), hp[1].toFloat(), hp[2].toFloat())
				head.setRotation(Quaternion.IDENTITY)
				val pNk = doubleArrayOf(hp[0], hp[1] - neckLen, hp[2] + headShift)

				val rChSeg = rotXMat(-tpDeg * DEG_TO_RAD)
				val rUaL = mul3(rotYMat(lUaYawDeg * DEG_TO_RAD), mul3(rotXMat(lUaPitchDeg * DEG_TO_RAD), rotZMat(lUaRollDeg * DEG_TO_RAD)))
				val rUaR = mul3(rotYMat(rUaYawDeg * DEG_TO_RAD), mul3(rotXMat(rUaPitchDeg * DEG_TO_RAD), rotZMat(rUaRollDeg * DEG_TO_RAD)))
				val rLaL = mul3(rUaL, rotXMat(lFlexDeg * DEG_TO_RAD))
				val rLaR = mul3(rUaR, rotXMat(rFlexDeg * DEG_TO_RAD))

				val pShLOff = mul3Vec(rChSeg, -0.5 * shWidth, -shDist, 0.0)
				val pShROff = mul3Vec(rChSeg, +0.5 * shWidth, -shDist, 0.0)
				val elVecL = mul3Vec(rUaL, 0.0, -lUa, 0.0)
				val elVecR = mul3Vec(rUaR, 0.0, -lUa, 0.0)
				val faVecL = mul3Vec(rLaL, 0.0, -dHand, 0.0)
				val faVecR = mul3Vec(rLaR, 0.0, -dHand, 0.0)

				var lhx = pNk[0] + pShLOff[0] + elVecL[0] + faVecL[0]
				var lhy = pNk[1] + pShLOff[1] + elVecL[1] + faVecL[1]
				var lhz = pNk[2] + pShLOff[2] + elVecL[2] + faVecL[2]
				var rhx = pNk[0] + pShROff[0] + elVecR[0] + faVecR[0]
				var rhy = pNk[1] + pShROff[1] + elVecR[1] + faVecR[1]
				var rhz = pNk[2] + pShROff[2] + elVecR[2] + faVecR[2]

				// Inject > 5 cm optical teleports every 10th sample during motion
				if (stepIdx >= 150 && stepIdx % 10 == 3) {
					lhx += 0.25
					lhy += 0.18
					rhx -= 0.22
					rhz += 0.30
				}
				lHand.position = Vector3(lhx.toFloat(), lhy.toFloat(), lhz.toFloat())
				rHand.position = Vector3(rhx.toFloat(), rhy.toFloat(), rhz.toFloat())
				// Corrupt handRot wildly to verify XYZ-only ignores handRot
				val qCorruptL = EulerAngles(EulerOrder.YZX, (3.7 * t).toFloat(), (-5.1 * t).toFloat(), (2.9 * t).toFloat()).toQuaternion().unit()
				val qCorruptR = EulerAngles(EulerOrder.YZX, (-4.3 * t).toFloat(), (6.2 * t).toFloat(), (-3.1 * t).toFloat()).toQuaternion().unit()
				lHand.setRotation(qCorruptL)
				rHand.setRotation(qCorruptR)

				for (k in 0 until 9) {
					val rSeg = when {
						k in 0..2 -> rChSeg
						k == 3 || k == 4 -> rotXMat(thDeg * DEG_TO_RAD)
						k == 5 || k == 6 -> rotXMat(-0.5 * thDeg * DEG_TO_RAD)
						k == 7 -> rUaL
						else -> rUaR
					}
					val rRaw = mul3(driftMat[k], mul3(rSeg, rmTrueT[k]))
					imus[k]!!.setRotation(ContinuousMountingCalibrator.mat3ToQuat(rRaw))
					imus[k]!!.setAcceleration(Vector3.NULL)
				}
				cal.tickFromSkeleton(skel, (t * 1e9).toLong())
				t += dt
			}

			var sIdx = 0
			// 1. Settling + standing (2.5 s)
			for (i in 0 until 125) {
				stepPose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, sIdx++)
			}
			assertEquals(ContinuousMountingCalibrator.State.CAPTURING, cal.state)

			// 2. Squat (3.0 s) with arms completely STILL so TiltSVD leaves arms unconfident
			for (i in 0 until 150) {
				val s = sin(PI * i / 150.0)
				stepPose(38.0 * s, 55.0 * s, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, sIdx++)
			}

			// 3. Multi-axis bent-elbow curls/swings (5.0 s): isotropic 3D motion -> TiltSVD planarity < 3.5 -> p_hand XYZ fallback triggers!
			for (i in 0 until 250) {
				val u = i / 250.0
				val ph1 = 2.0 * PI * 2.0 * u
				val ph2 = 2.0 * PI * 3.0 * u
				val lPitch = 28.0 * sin(ph1)
				val lRoll = -26.0 * (1.0 - cos(ph2)) * 0.5 - 12.0
				val lYaw = 20.0 * cos(ph1)
				val lFlex = 95.0 + 20.0 * sin(ph2)
				val rPitch = 28.0 * cos(ph1)
				val rRoll = +26.0 * (1.0 - cos(ph2)) * 0.5 + 12.0
				val rYaw = -20.0 * sin(ph1)
				val rFlex = 95.0 + 20.0 * cos(ph2)
				stepPose(0.0, 0.0, lPitch, lRoll, lYaw, lFlex, rPitch, rRoll, rYaw, rFlex, sIdx++)
			}

			val outcome = cal.stopAndApply(skel)
			assertTrue(outcome.valid)
			assertEquals(0, cal.bufferedFrameCount)
			assertTrue(outcome.confident[7], "L_UA must recover via bent-elbow p_hand fallback (controller=$isController)")
			assertTrue(outcome.confident[8], "R_UA must recover via bent-elbow p_hand fallback (controller=$isController)")
			val errs = evalYawErrDeg(outcome.phiRad, outcome.qRawStand, rmTrue)
			val lErr = abs(errs[7])
			val rErr = abs(errs[8])
			println("[BentElbowHandFallback controller=$isController] L_UA err=${"%.2f".format(lErr)} deg, R_UA err=${"%.2f".format(rErr)} deg, peakTilt=${outcome.peakTiltDeg[7]}/${outcome.peakTiltDeg[8]}, plan=${outcome.planarity[7]}/${outcome.planarity[8]}")
			assertTrue(lErr < 3.5, "L_UA mounting error must be < 3.5 deg (controller=$isController), got $lErr deg")
			assertTrue(rErr < 3.5, "R_UA mounting error must be < 3.5 deg (controller=$isController), got $rErr deg")
		}
	}

	@Test
	fun testCollinearAndStraightArmCurlsBelow60DegStrictlyRejected() {
		val truePhiDeg = doubleArrayOf(15.0, -20.0, 30.0, -30.0, 40.0, -50.0, 25.0, 48.0, -52.0)
		val driftDeg = DoubleArray(9) { -truePhiDeg[it] }
		val rmTrue = Array(9) { k -> rotYMat(-truePhiDeg[k] * DEG_TO_RAD) }
		val rmTrueT = Array(9) { k -> transpose3(rmTrue[k]) }
		val driftMat = Array(9) { k -> rotYMat(driftDeg[k] * DEG_TO_RAD) }
		val dt = 0.02

		val headShift = NIKKI_OFFSETS[SkeletonConfigOffsets.HEAD]!!.toDouble()
		val neckLen = NIKKI_OFFSETS[SkeletonConfigOffsets.NECK]!!.toDouble()
		val shWidth = NIKKI_OFFSETS[SkeletonConfigOffsets.SHOULDERS_WIDTH]!!.toDouble()
		val shDist = 0.08
		val lUa = NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_ARM]!!.toDouble()
		val lLa = NIKKI_OFFSETS[SkeletonConfigOffsets.LOWER_ARM]!!.toDouble()

		val (skel, bundle) = makeNineImuWithHandsSkeleton()
		val (head, rest) = bundle
		val (imus, hands) = rest
		val (lHand, rHand) = hands
		val cal = ContinuousMountingCalibrator()
		var t = 0.0
		cal.start(0L)

		fun feedFrame(tpDeg: Double, thDeg: Double, uaTiltDeg: Double, flexDeg: Double) {
			val hp = doubleArrayOf(0.0, 1.60 - 0.30 * sin(thDeg * DEG_TO_RAD).coerceAtLeast(0.0), 0.0)
			head.position = Vector3(hp[0].toFloat(), hp[1].toFloat(), hp[2].toFloat())
			head.setRotation(Quaternion.IDENTITY)
			val pNk = doubleArrayOf(hp[0], hp[1] - neckLen, hp[2] + headShift)

			val rChSeg = rotXMat(-tpDeg * DEG_TO_RAD)
			val rUa = rotXMat(uaTiltDeg * DEG_TO_RAD)
			val rLa = mul3(rUa, rotXMat(flexDeg * DEG_TO_RAD))

			val pShLOff = mul3Vec(rChSeg, -0.5 * shWidth, -shDist, 0.0)
			val pShROff = mul3Vec(rChSeg, +0.5 * shWidth, -shDist, 0.0)
			val elVec = mul3Vec(rUa, 0.0, -lUa, 0.0)
			val faVec = mul3Vec(rLa, 0.0, -lLa, 0.0)

			lHand.position = Vector3(
				(pNk[0] + pShLOff[0] + elVec[0] + faVec[0]).toFloat(),
				(pNk[1] + pShLOff[1] + elVec[1] + faVec[1]).toFloat(),
				(pNk[2] + pShLOff[2] + elVec[2] + faVec[2]).toFloat(),
			)
			rHand.position = Vector3(
				(pNk[0] + pShROff[0] + elVec[0] + faVec[0]).toFloat(),
				(pNk[1] + pShROff[1] + elVec[1] + faVec[1]).toFloat(),
				(pNk[2] + pShROff[2] + elVec[2] + faVec[2]).toFloat(),
			)
			for (k in 0 until 9) {
				val rSeg = when {
					k in 0..2 -> rChSeg
					k == 3 || k == 4 -> rotXMat(thDeg * DEG_TO_RAD)
					k == 5 || k == 6 -> rotXMat(-0.5 * thDeg * DEG_TO_RAD)
					else -> rUa
				}
				val rRaw = mul3(driftMat[k], mul3(rSeg, rmTrueT[k]))
				imus[k]!!.setRotation(ContinuousMountingCalibrator.mat3ToQuat(rRaw))
				imus[k]!!.setAcceleration(Vector3.NULL)
			}
			cal.tickFromSkeleton(skel, (t * 1e9).toLong())
			t += dt
		}

		// Stand + Squat (arms completely straight down)
		for (i in 0 until 125) feedFrame(0.0, 0.0, 0.0, 0.0)
		assertEquals(ContinuousMountingCalibrator.State.CAPTURING, cal.state)
		for (i in 0 until 150) {
			val s = sin(PI * i / 150.0)
			feedFrame(38.0 * s, 55.0 * s, 0.0, 0.0)
		}
		// Shallow < 60 deg curls (flex 0..52 deg, upper arm near vertical <= 8 deg) -> MUST strictly reject!
		for (i in 0 until 200) {
			val s = abs(sin(2.0 * PI * i / 100.0))
			feedFrame(0.0, 0.0, 8.0 * s, 52.0 * s)
		}

		val out = cal.stopAndApply(skel)
		assertTrue(out.valid, "Torso and legs should still solve")
		assertFalse(out.confident[7], "< 60 deg collinear/straight-arm curl MUST be rejected for L_UA")
		assertFalse(out.confident[8], "< 60 deg collinear/straight-arm curl MUST be rejected for R_UA")
		assertEquals(7, out.result.appliedCount)
	}

	@Test
	fun testCleanTiltSvdSkiSweepsNeverDegradedByHandFallback() {
		// 1. Synthetic clean forward TiltSVD ski sweep with offset/perturbed hand positions -> ZERO change vs no-hand solve!
		val truePhiDeg = doubleArrayOf(25.0, -40.0, 65.0, -35.0, 50.0, -70.0, 35.0, 40.0, -45.0)
		val driftDeg = DoubleArray(9) { -truePhiDeg[it] }
		val rmTrue = Array(9) { k -> rotYMat(-truePhiDeg[k] * DEG_TO_RAD) }
		val rmTrueT = Array(9) { k -> transpose3(rmTrue[k]) }
		val driftMat = Array(9) { k -> rotYMat(driftDeg[k] * DEG_TO_RAD) }
		val dt = 0.02

		fun runSynthSki(withHands: Boolean): ContinuousMountingCalibrator.SolveOutcome {
			val (skel, bundle) = makeNineImuWithHandsSkeleton()
			val (head, rest) = bundle
			val (imus, hands) = rest
			val (lHand, rHand) = hands
			if (!withHands) {
				lHand.status = TrackerStatus.DISCONNECTED
				rHand.status = TrackerStatus.DISCONNECTED
			}
			val cal = ContinuousMountingCalibrator()
			cal.start(0L)
			var t = 0.0
			for (i in 0 until 275) {
				val s = if (i < 125) 0.0 else sin(PI * (i - 125) / 150.0)
				val tp = 38.0 * s
				val th = 55.0 * s
				val armP = 48.0 * s
				head.position = Vector3(0f, (1.60 - 0.30 * s).toFloat(), 0f)
				head.setRotation(Quaternion.IDENTITY)
				if (withHands) {
					// Deliberately supply awkward laterally biased bent-hand positions; TiltSVD preservation MUST ignore them!
					lHand.position = Vector3(-0.35f, (1.20 - 0.15 * s).toFloat(), (-0.45 * s).toFloat())
					rHand.position = Vector3(+0.35f, (1.20 - 0.15 * s).toFloat(), (-0.45 * s).toFloat())
				}
				for (k in 0 until 9) {
					val rSeg = when {
						k in 0..2 -> rotXMat(-tp * DEG_TO_RAD)
						k == 3 || k == 4 -> rotXMat(th * DEG_TO_RAD)
						k == 5 || k == 6 -> rotXMat(-0.5 * th * DEG_TO_RAD)
						else -> rotXMat(armP * DEG_TO_RAD)
					}
					val rRaw = mul3(driftMat[k], mul3(rSeg, rmTrueT[k]))
					imus[k]!!.setRotation(ContinuousMountingCalibrator.mat3ToQuat(rRaw))
					imus[k]!!.setAcceleration(Vector3.NULL)
				}
				cal.tickFromSkeleton(skel, (t * 1e9).toLong())
				t += dt
			}
			return cal.stopAndSolve()
		}

		val outNoHands = runSynthSki(withHands = false)
		val outWithHands = runSynthSki(withHands = true)
		assertTrue(outNoHands.confident[7] && outNoHands.confident[8])
		assertTrue(outWithHands.confident[7] && outWithHands.confident[8])
		assertEquals(outNoHands.phiRad[7], outWithHands.phiRad[7], 1e-6, "Clean TiltSVD L_UA must NEVER be altered by p_hand")
		assertEquals(outNoHands.phiRad[8], outWithHands.phiRad[8], 1e-6, "Clean TiltSVD R_UA must NEVER be altered by p_hand")

		// 2. Real 105837 & 095834 ski-sweep captures WITH real controller hand XYZ wired from slimebin -> identical All-9 MAE & arms!
		val specs = listOf(
			Triple(REAL_SLIMEBIN_105837, Triple(138.13, 143.12, 3), 137.4..145.6),
			Triple(REAL_SLIMEBIN_095834, Triple(115.33, 119.80, 7), 114.6..121.4),
		)
		for ((file, meta, range) in specs) {
			org.junit.jupiter.api.Assumptions.assumeTrue(file.exists(), "Local recording not present: ${file.path}")
			val (_, tMnt, rcPost) = meta
			val sess = loadSlimebin50Hz(file)
			val rmGt = extractGroundTruthRMount(sess, tMnt, rcPost)

			val bytes = file.readBytes()
			val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
			val recBytes = 776
			val nTotal = (bytes.size - 32) / recBytes
			val t0Ns = bb.getLong(32)
			val tStartSec = range.start - 1.05

			fun runReal(withHands: Boolean): ContinuousMountingCalibrator.SolveOutcome {
				val (skel, bundle) = makeNineImuWithHandsSkeleton()
				val (head, rest) = bundle
				val (imus, hands) = rest
				val (lHand, rHand) = hands
				if (!withHands) {
					lHand.status = TrackerStatus.DISCONNECTED
					rHand.status = TrackerStatus.DISCONNECTED
				}
				val cal = ContinuousMountingCalibrator()
				cal.start((tStartSec * 1e9).toLong())
				var lastKeep = -1e9
				for (f in 0 until nTotal) {
					val base = 32 + f * recBytes
					val ts = (bb.getLong(base) - t0Ns) * 1e-9
					if (ts < tStartSec || ts > range.endInclusive) continue
					if (ts < lastKeep) continue
					lastKeep = ts + 0.0195
					val flags = bb.getInt(base + 16)
					head.position = Vector3(bb.getFloat(base + 24), bb.getFloat(base + 28), bb.getFloat(base + 32))
					head.setRotation(Quaternion(bb.getFloat(base + 48), bb.getFloat(base + 36), bb.getFloat(base + 40), bb.getFloat(base + 44)).unit())
					if (withHands) {
						val lOk = (flags and (1 shl 13)) != 0
						val rOk = (flags and (1 shl 14)) != 0
						lHand.status = if (lOk) TrackerStatus.OK else TrackerStatus.DISCONNECTED
						rHand.status = if (rOk) TrackerStatus.OK else TrackerStatus.DISCONNECTED
						lHand.position = Vector3(bb.getFloat(base + 56), bb.getFloat(base + 60), bb.getFloat(base + 64))
						rHand.position = Vector3(bb.getFloat(base + 88), bb.getFloat(base + 92), bb.getFloat(base + 96))
					}
					for (k in 0 until 9) {
						val o = base + 120 + k * 48
						val qRawK = Quaternion(bb.getFloat(o + 12), bb.getFloat(o + 0), bb.getFloat(o + 4), bb.getFloat(o + 8)).unit()
						imus[k]!!.setRotation(qRawK)
						val aWorld = Vector3(bb.getFloat(o + 32), bb.getFloat(o + 36), bb.getFloat(o + 40))
						imus[k]!!.setAcceleration(qRawK.inv().sandwich(aWorld))
					}
					cal.tickFromSkeleton(skel, (ts * 1e9).toLong())
				}
				return cal.stopAndApply(skel)
			}

			val noH = runReal(false)
			val withH = runReal(true)
			assertEquals(9, withH.result.appliedCount)
			assertEquals(noH.phiRad[7], withH.phiRad[7], 1e-6, "${file.name} L_UA degraded by hand fallback")
			assertEquals(noH.phiRad[8], withH.phiRad[8], 1e-6, "${file.name} R_UA degraded by hand fallback")
			val all9Mae = evalYawErrDeg(withH.phiRad, withH.qRawStand, rmGt).map { abs(it) }.average()
			assertTrue(all9Mae < 1.5, "${file.name} All-9 MAE with hands must stay < 1.5 deg, got $all9Mae")
		}
	}

	@Test
	fun testSolvedStrapWarmStartLoadsAndProducesImmediateAllGreenAfterReset() {
		org.junit.jupiter.api.Assumptions.assumeTrue(REAL_SLIMEBIN_105837.exists(), "Local recording not present: ${REAL_SLIMEBIN_105837.path}")
		// Capture 105837 squat [137.4..145.6] + real walk [222.5..255.0] with true world accelerations
		val fullAll = loadSlimebinFullRateSlice(REAL_SLIMEBIN_105837, 136.0, 260.0, stride = 1)
		val standIdx = fullAll.t.indices.filter { fullAll.t[it] in 137.4..138.8 }
		val squatIdx = fullAll.t.indices.filter { fullAll.t[it] in 139.0..145.6 }
		val walkIdx = fullAll.t.indices.filter { fullAll.t[it] in 222.5..255.0 }

		for (is7Tracker6Edge in booleanArrayOf(false, true)) {
			val includeArms = !is7Tracker6Edge
			val expectedEdges = if (is7Tracker6Edge) 6 else 8
			val (skel, bundle) = makeNineImuWithHandsSkeleton(includeWaist = true, includeArms = includeArms)
			val (head, rest) = bundle
			val (imus, hands) = rest
			hands.first.status = TrackerStatus.DISCONNECTED
			hands.second.status = TrackerStatus.DISCONNECTED

			val strap = OnlineTrackerPositionEstimator().apply {
				setNominalPriorsFromSkeleton(skel)
				setActiveTopology(waist = true, leftArm = includeArms, rightArm = includeArms)
			}
			val cal = ContinuousMountingCalibrator()
			var tNs = 1_000_000_000L
			val stepNs = 6_172_840L // ~162 Hz
			cal.start(tNs)

			fun feedRawIdx(idx: Int) {
				head.position = Vector3(fullAll.hmdPos[idx][0], fullAll.hmdPos[idx][1], fullAll.hmdPos[idx][2])
				head.setRotation(Quaternion(fullAll.hmdRot[idx][3], fullAll.hmdRot[idx][0], fullAll.hmdRot[idx][1], fullAll.hmdRot[idx][2]).unit())
				head.dataTick()
				for (k in 0 until 9) {
					val tr = imus[k] ?: continue
					val qo = k * 4
					val ao = k * 3
					val qRawK = Quaternion(fullAll.qRaw[idx][qo + 3], fullAll.qRaw[idx][qo], fullAll.qRaw[idx][qo + 1], fullAll.qRaw[idx][qo + 2]).unit()
					tr.setRotation(qRawK)
					val aWorld = Vector3(fullAll.aRaw[idx][ao], fullAll.aRaw[idx][ao + 1], fullAll.aRaw[idx][ao + 2])
					tr.setAcceleration(qRawK.inv().sandwich(aWorld))
					tr.dataTick()
				}
				cal.tickFromSkeleton(skel, tNs)
				tNs += stepNs
			}

			// 1. Settling + standing
			var kPad = 0
			while (cal.state != ContinuousMountingCalibrator.State.CAPTURING && kPad < 600) {
				val idx = if (kPad < standIdx.size) standIdx[kPad] else standIdx.last()
				feedRawIdx(idx)
				kPad++
			}
			assertEquals(ContinuousMountingCalibrator.State.CAPTURING, cal.state)
			// 2. Squat + walk
			for (idx in squatIdx) feedRawIdx(idx)
			for (idx in walkIdx) feedRawIdx(idx)

			val outcome = cal.stopAndApply(skel, strap)
			assertTrue(outcome.valid)
			val ws = outcome.solvedStrapWarmStart
			assertNotNull(ws, "solvedStrapWarmStart must be exported when capture has real motion")
			assertEquals(expectedEdges, ws!!.size, "Expected $expectedEdges active edges in solvedStrapWarmStart")

			// Calling onMountingOrFullReset() must immediately mark all active edges GREEN (8/8 or 6/6)
			strap.onMountingOrFullReset(skel)
			assertEquals(expectedEdges, strap.nGreenEdges(), "Expected immediate $expectedEdges/$expectedEdges GREEN after onMountingOrFullReset()")
			assertTrue(strap.isAllGreen())

			// Also verify post-mounting walk frames verify cleanly without dropping GREEN
			for (idx in walkIdx.take(1500)) {
				head.position = Vector3(fullAll.hmdPos[idx][0], fullAll.hmdPos[idx][1], fullAll.hmdPos[idx][2])
				head.setRotation(Quaternion(fullAll.hmdRot[idx][3], fullAll.hmdRot[idx][0], fullAll.hmdRot[idx][1], fullAll.hmdRot[idx][2]).unit())
				head.dataTick()
				for (k in 0 until 9) {
					val tr = imus[k] ?: continue
					val qo = k * 4
					val ao = k * 3
					val qRawK = Quaternion(fullAll.qRaw[idx][qo + 3], fullAll.qRaw[idx][qo], fullAll.qRaw[idx][qo + 1], fullAll.qRaw[idx][qo + 2]).unit()
					tr.setRotation(qRawK)
					val aWorld = Vector3(fullAll.aRaw[idx][ao], fullAll.aRaw[idx][ao + 1], fullAll.aRaw[idx][ao + 2])
					tr.setAcceleration(qRawK.inv().sandwich(aWorld))
					tr.dataTick()
				}
				strap.updateFromSkeleton(skel, tNs)
				tNs += stepNs
			}
			assertEquals(expectedEdges, strap.nGreenEdges(), "Post-mounting verification must keep all $expectedEdges/$expectedEdges GREEN")
		}
	}

	@Test
	fun testRegression1_HmdGlanceBetweenStandLockAndSkiPoseAndReal020547() {
		// Part A: Synthetic 020547-style capture: body facing +25 deg; +18 deg sideways HMD glance DURING Ski Pose
		// (plus slight -8 deg glance during StandLock when a longer upright stand at +25 deg exists)
		val truePhiDeg = doubleArrayOf(35.0, -70.0, 125.0, -45.0, 95.0, -140.0, 55.0, 110.0, -115.0)
		val driftDeg = doubleArrayOf(-25.0, 60.0, -110.0, 40.0, -85.0, 130.0, -45.0, 75.0, -30.0)
		val rmTrue = Array(9) { k -> rotYMat(-truePhiDeg[k] * DEG_TO_RAD) }
		val rmTrueT = Array(9) { k -> transpose3(rmTrue[k]) }
		val driftMat = Array(9) { k -> rotYMat(driftDeg[k] * DEG_TO_RAD) }
		val bodyYawDeg = 25.0
		val bodyRot = rotYMat(bodyYawDeg * DEG_TO_RAD)
		val dt = 1.0 / 162.0

		fun rotX(rad: Double): DoubleArray {
			val c = cos(rad)
			val s = sin(rad)
			return doubleArrayOf(1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c)
		}

		val (skel, pair) = makeNineImuSkeleton()
		val (head, imus) = pair
		val cal = ContinuousMountingCalibrator()
		cal.start(0L)
		var t = 0.0
		fun feed(dur: Double, hyFn: (Double) -> Triple<Double, Double, Double>, poseFn: (Double) -> Pair<Double, Double>) {
			val nSteps = (dur / dt).toInt()
			for (i in 0 until nSteps) {
				val tl = i * dt
				val (hyDeg, pitchDeg, rollDeg) = hyFn(tl)
				val (tpDeg, thDeg) = poseFn(tl)
				val hyM = 1.65 - 0.50 * sin((thDeg * DEG_TO_RAD).coerceAtLeast(0.0))
				head.position = Vector3(0f, hyM.toFloat(), 0f)
				head.setRotation(
					EulerAngles(
						EulerOrder.YZX,
						(pitchDeg * DEG_TO_RAD).toFloat(),
						(hyDeg * DEG_TO_RAD).toFloat(),
						(rollDeg * DEG_TO_RAD).toFloat(),
					).toQuaternion().unit(),
				)
				for (k in 0 until 9) {
					val segP = when {
						k in 0..2 -> (-tpDeg * DEG_TO_RAD)
						k == 3 || k == 4 -> (thDeg * DEG_TO_RAD)
						k == 5 || k == 6 -> (-0.5 * thDeg * DEG_TO_RAD)
						else -> (-0.7 * tpDeg * DEG_TO_RAD)
					}
					val rRaw = mul3(driftMat[k], mul3(bodyRot, mul3(rotX(segP), rmTrueT[k])))
					imus[k].setRotation(ContinuousMountingCalibrator.mat3ToQuat(rRaw))
					imus[k].setAcceleration(Vector3.NULL)
				}
				cal.tickFromSkeleton(skel, (t * 1e9).toLong())
				t += dt
			}
		}

		// 1. Brief -8 deg glance at StandLock (0..2.2 s), then steady +25 deg upright pre-squat (2.2..4.5 s)
		feed(2.2, { _ -> Triple(bodyYawDeg - 8.0, 0.0, 0.0) }, { _ -> 0.0 to 0.0 })
		assertEquals(ContinuousMountingCalibrator.State.CAPTURING, cal.state)
		feed(2.3, { _ -> Triple(bodyYawDeg, 0.0, 0.0) }, { _ -> 0.0 to 0.0 })
		// 2. Ski Pose squat with +18 deg sideways glance + 25 deg pitch + 15 deg roll
		feed(4.0, { tl ->
			val s = sin(PI * tl / 4.0)
			Triple(bodyYawDeg + 18.0 * s, -25.0 * s, 15.0 * s)
		}, { tl ->
			val s = sin(PI * tl / 4.0)
			(45.0 * s) to (60.0 * s)
		})
		// 3. Steady post-squat upright +25 deg (3.5 s) then Stop look
		feed(3.5, { _ -> Triple(bodyYawDeg, 0.0, 0.0) }, { _ -> 0.0 to 0.0 })
		feed(1.5, { _ -> Triple(bodyYawDeg - 30.0, 0.0, 0.0) }, { _ -> 0.0 to 0.0 })

		val out = cal.stopAndApply(skel)
		assertTrue(out.valid)
		assertEquals(9, out.result.appliedCount)
		val mntErr = evalYawErrDeg(out.phiRad, out.qRawStand, rmTrue).maxOf { abs(it) }
		assertTrue(mntErr < 2.0, "Mount error must stay < 2 deg despite StandLock/Squat glances, got $mntErr")
		for (k in 0 until 9) {
			val rStandRaw = mul3(driftMat[k], mul3(bodyRot, rmTrueT[k]))
			imus[k].setRotation(ContinuousMountingCalibrator.mat3ToQuat(rStandRaw))
			val yawDeg = ContinuousMountingCalibrator.hmdYawRad(imus[k].getRotation()) * RAD_TO_DEG
			val errDeg = abs(ContinuousMountingCalibrator.wrapDeg(yawDeg - bodyYawDeg))
			assertTrue(errDeg < 2.0, "Tracker[$k] post-apply forward heading must stay < 2.0 deg from +25 deg, got $errDeg deg")
		}

		// Part B: Real 020547 capture (0..67.75 s) evaluated during straight upright/walk window (36..48 s)
		if (REAL_SLIMEBIN_020547.exists()) {
			val sl = loadSlimebinFullRateSlice(REAL_SLIMEBIN_020547, 0.0, 68.0, stride = 1)
			val stopIdx = sl.t.indices.last { sl.t[it] <= 67.75 }
			val (s02, p02) = makeNineImuSkeleton()
			val (h02, i02) = p02
			val cal02 = ContinuousMountingCalibrator()
			cal02.start((sl.t[0] * 1e9).toLong())
			for (i in 0..stopIdx) {
				h02.position = Vector3(sl.hmdPos[i][0], sl.hmdPos[i][1], sl.hmdPos[i][2])
				h02.setRotation(Quaternion(sl.hmdRot[i][3], sl.hmdRot[i][0], sl.hmdRot[i][1], sl.hmdRot[i][2]).unit())
				for (k in 0 until 9) {
					val qo = k * 4
					val ao = k * 3
					i02[k].setRotation(Quaternion(sl.qRaw[i][qo + 3], sl.qRaw[i][qo], sl.qRaw[i][qo + 1], sl.qRaw[i][qo + 2]).unit())
					i02[k].setAcceleration(Vector3(sl.aRaw[i][ao], sl.aRaw[i][ao + 1], sl.aRaw[i][ao + 2]))
				}
				cal02.tickFromSkeleton(s02, (sl.t[i] * 1e9).toLong())
			}
			val out02 = cal02.stopAndApply(s02)
			assertTrue(out02.valid)
			assertEquals(9, out02.result.appliedCount)
			val evalIdx = sl.t.indices.filter { sl.t[it] in 36.0..48.0 }
			val sinT = DoubleArray(3)
			val cosT = DoubleArray(3)
			for (idx in evalIdx) {
				val hy = ContinuousMountingCalibrator.hmdYawRad(
					Quaternion(sl.hmdRot[idx][3], sl.hmdRot[idx][0], sl.hmdRot[idx][1], sl.hmdRot[idx][2]).unit(),
				)
				for (k in 0..2) {
					val qo = k * 4
					i02[k].setRotation(Quaternion(sl.qRaw[idx][qo + 3], sl.qRaw[idx][qo], sl.qRaw[idx][qo + 1], sl.qRaw[idx][qo + 2]).unit())
					val tkYaw = ContinuousMountingCalibrator.hmdYawRad(i02[k].getRotation())
					val d = ContinuousMountingCalibrator.wrapRad(tkYaw - hy)
					sinT[k] += sin(d)
					cosT[k] += cos(d)
				}
			}
			val torsoErrs = DoubleArray(3) { k -> atan2(sinT[k], cosT[k]) * RAD_TO_DEG }
			println("[Regression1 Real 020547] worldYawStand=${"%.2f".format(out02.hmdYawStandRad * RAD_TO_DEG)} deg, torsoOff(36..48)=[${torsoErrs.joinToString("/") { "%.2f".format(it) }}] deg")
			for (k in 0..2) {
				assertTrue(abs(torsoErrs[k]) < 2.0, "Real 020547 torso[$k] must stay < 2.0 deg (was -11.05 deg), got ${torsoErrs[k]} deg")
			}
		}
	}

	@Test
	fun testRegression2_SecondAutoMountClearsStalePreMountTapDetectionDrift() {
		val truePhiDeg = doubleArrayOf(22.0, -58.0, 118.0, -37.0, 84.0, -128.0, 49.0, 96.0, -104.0)
		val driftDeg = doubleArrayOf(-15.0, 42.0, -90.0, 33.0, -68.0, 110.0, -52.0, 61.0, -29.0)
		val rmTrue = Array(9) { k -> rotYMat(-truePhiDeg[k] * DEG_TO_RAD) }
		val rmTrueT = Array(9) { k -> transpose3(rmTrue[k]) }
		val driftMat = Array(9) { k -> rotYMat(driftDeg[k] * DEG_TO_RAD) }
		val standRaw = Array(9) { k -> mul3(driftMat[k], rmTrueT[k]) }
		val dt = 1.0 / 162.0

		fun rotX(rad: Double): DoubleArray {
			val c = cos(rad)
			val s = sin(rad)
			return doubleArrayOf(1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c)
		}

		val (skel, pair) = makeNineImuSkeleton()
		val (head, imus) = pair

		// Simulate pre-existing calibrated skeleton that subsequently accumulated +20 deg drifted TapDetection yaw reset!
		head.position = Vector3(0f, 1.65f, 0f)
		head.setRotation(EulerAngles(EulerOrder.YZX, 0f, (20.0 * DEG_TO_RAD).toFloat(), 0f).toQuaternion().unit())
		for (k in 0 until 9) {
			imus[k].setRotation(ContinuousMountingCalibrator.mat3ToQuat(standRaw[k]))
		}
		skel.resetTrackersFull("drifted_tap_detection")
		for (k in 0..2) {
			assertTrue(imus[k].resetsHandler.hasResetApplied && !imus[k].needReset)
			val preYaw = ContinuousMountingCalibrator.hmdYawRad(imus[k].getRotation()) * RAD_TO_DEG
			assertTrue(abs(preYaw - 20.0) < 0.5, "Precondition: drifted TapDetection yaw must be +20 deg, got $preYaw")
		}

		// Run second Auto-Mount facing 0 deg upright
		val cal = ContinuousMountingCalibrator()
		cal.start(0L)
		var t = 0.0
		fun feedPose(dur: Double, phaseFn: (Double) -> Double) {
			val nSteps = (dur / dt).toInt()
			for (i in 0 until nSteps) {
				val s = phaseFn(i * dt / dur)
				val tp = 44.0 * s
				val th = 58.0 * s
				head.position = Vector3(0f, (1.65 - 0.50 * s).toFloat(), 0f)
				head.setRotation(Quaternion.IDENTITY)
				for (k in 0 until 9) {
					val segP = when {
						k in 0..2 -> (-tp * DEG_TO_RAD)
						k == 3 || k == 4 -> (th * DEG_TO_RAD)
						k == 5 || k == 6 -> (-0.5 * th * DEG_TO_RAD)
						else -> (-0.7 * tp * DEG_TO_RAD)
					}
					val rRaw = mul3(driftMat[k], mul3(rotX(segP), rmTrueT[k]))
					imus[k].setRotation(ContinuousMountingCalibrator.mat3ToQuat(rRaw))
					imus[k].setAcceleration(Vector3.NULL)
				}
				cal.tickFromSkeleton(skel, (t * 1e9).toLong())
				t += dt
			}
		}
		feedPose(2.5) { 0.0 }
		assertEquals(ContinuousMountingCalibrator.State.CAPTURING, cal.state)
		feedPose(4.0) { u -> sin(PI * u) }
		feedPose(2.5) { 0.0 }

		val out = cal.stopAndApply(skel)
		assertTrue(out.valid)
		assertEquals(9, out.result.appliedCount)
		for (k in 0 until 9) {
			imus[k].setRotation(ContinuousMountingCalibrator.mat3ToQuat(standRaw[k]))
			val postYawDeg = ContinuousMountingCalibrator.hmdYawRad(imus[k].getRotation()) * RAD_TO_DEG
			assertTrue(abs(postYawDeg) < 2.0, "Second Auto-Mount MUST clear +20 deg stale drift on tracker[$k], got $postYawDeg deg")
		}
	}

	@Test
	fun testRegression3_RealAndSynthetic120851MirrorGlanceImmunityUnder1Point5Deg() {
		// Part A: Synthetic +-45 deg mirror/monitor head turns during squat bend + -45 deg Stop glance on cold skeleton facing -99 deg
		val truePhiDeg = doubleArrayOf(10.0, 95.0, 97.0, -35.0, 42.0, -70.0, 58.0, 105.0, -110.0)
		val driftDeg = doubleArrayOf(-20.0, 40.0, -55.0, 25.0, -60.0, 80.0, -35.0, 50.0, -45.0)
		val rmTrue = Array(9) { k -> rotYMat(-truePhiDeg[k] * DEG_TO_RAD) }
		val rmTrueT = Array(9) { k -> transpose3(rmTrue[k]) }
		val driftMat = Array(9) { k -> rotYMat(driftDeg[k] * DEG_TO_RAD) }
		val bodyYawDeg = -99.0
		val bodyRot = rotYMat(bodyYawDeg * DEG_TO_RAD)
		val dt = 1.0 / 162.0

		fun rotX(rad: Double): DoubleArray {
			val c = cos(rad)
			val s = sin(rad)
			return doubleArrayOf(1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c)
		}

		val (skelS, pairS) = makeNineImuSkeleton()
		val (headS, imusS) = pairS
		val calS = ContinuousMountingCalibrator()
		calS.start(0L)
		var ts = 0.0
		fun feedMirror(dur: Double, headYawFn: (Double) -> Triple<Double, Double, Double>, bendFn: (Double) -> Double) {
			val nSteps = (dur / dt).toInt()
			for (i in 0 until nSteps) {
				val u = i * dt / dur
				val (hyDeg, pDeg, rDeg) = headYawFn(u)
				val s = bendFn(u)
				headS.position = Vector3(0f, (1.65 - 0.50 * s).toFloat(), 0f)
				headS.setRotation(
					EulerAngles(
						EulerOrder.YZX,
						(pDeg * DEG_TO_RAD).toFloat(),
						(hyDeg * DEG_TO_RAD).toFloat(),
						(rDeg * DEG_TO_RAD).toFloat(),
					).toQuaternion().unit(),
				)
				for (k in 0 until 9) {
					val segP = when {
						k in 0..2 -> (-44.0 * s * DEG_TO_RAD)
						k == 3 || k == 4 -> (58.0 * s * DEG_TO_RAD)
						k == 5 || k == 6 -> (-29.0 * s * DEG_TO_RAD)
						else -> (-31.0 * s * DEG_TO_RAD)
					}
					val rRaw = mul3(driftMat[k], mul3(bodyRot, mul3(rotX(segP), rmTrueT[k])))
					imusS[k].setRotation(ContinuousMountingCalibrator.mat3ToQuat(rRaw))
					imusS[k].setAcceleration(Vector3.NULL)
				}
				calS.tickFromSkeleton(skelS, (ts * 1e9).toLong())
				ts += dt
			}
		}
		feedMirror(2.5, { _ -> Triple(bodyYawDeg, 0.0, 0.0) }, { 0.0 })
		assertEquals(ContinuousMountingCalibrator.State.CAPTURING, calS.state)
		feedMirror(4.5, { u ->
			val s = sin(PI * u)
			Triple(bodyYawDeg + 45.0 * sin(2.0 * PI * u), -28.0 * s, 18.0 * s)
		}, { u -> sin(PI * u) })
		feedMirror(3.5, { _ -> Triple(bodyYawDeg, 0.0, 0.0) }, { 0.0 })
		feedMirror(1.5, { _ -> Triple(bodyYawDeg - 45.0, 0.0, 0.0) }, { 0.0 })

		val outS = calS.stopAndApply(skelS)
		assertTrue(outS.valid)
		assertEquals(9, outS.result.appliedCount)
		for (k in 0 until 9) {
			val rStandRaw = mul3(driftMat[k], mul3(bodyRot, rmTrueT[k]))
			imusS[k].setRotation(ContinuousMountingCalibrator.mat3ToQuat(rStandRaw))
			val yawDeg = ContinuousMountingCalibrator.hmdYawRad(imusS[k].getRotation()) * RAD_TO_DEG
			val errDeg = abs(ContinuousMountingCalibrator.wrapDeg(yawDeg - bodyYawDeg))
			assertTrue(errDeg < 1.5, "+-45 deg mirror/Stop glance tracker[$k] error must be < 1.5 deg, got $errDeg deg")
		}

		// Part B: Real 120851 cold skeleton (zero pre_rc1 seeding!) -> CHEST at t=55.3 s < 1.5 deg!
		org.junit.jupiter.api.Assumptions.assumeTrue(REAL_SLIMEBIN_120851.exists(), "Local recording not present: ${REAL_SLIMEBIN_120851.path}")
		val sess = loadSlimebinFullRateSlice(REAL_SLIMEBIN_120851, 24.0, 56.0, stride = 1)
		val (skel12, pair12) = makeNineImuSkeleton()
		val (head12, imus12) = pair12
		val cal12 = ContinuousMountingCalibrator()
		val tStartIdx = sess.t.indices.first { sess.t[it] >= 24.5 }
		val tStopIdx = sess.t.indices.last { sess.t[it] <= 48.90 }
		cal12.start((sess.t[tStartIdx] * 1e9).toLong())
		for (i in tStartIdx..tStopIdx) {
			head12.position = Vector3(sess.hmdPos[i][0], sess.hmdPos[i][1], sess.hmdPos[i][2])
			head12.setRotation(Quaternion(sess.hmdRot[i][3], sess.hmdRot[i][0], sess.hmdRot[i][1], sess.hmdRot[i][2]).unit())
			for (k in 0 until 9) {
				val qo = k * 4
				val ao = k * 3
				imus12[k].setRotation(Quaternion(sess.qRaw[i][qo + 3], sess.qRaw[i][qo], sess.qRaw[i][qo + 1], sess.qRaw[i][qo + 2]).unit())
				imus12[k].setAcceleration(Vector3(sess.aRaw[i][ao], sess.aRaw[i][ao + 1], sess.aRaw[i][ao + 2]))
			}
			cal12.tickFromSkeleton(skel12, (sess.t[i] * 1e9).toLong())
		}
		val out12 = cal12.stopAndApply(skel12)
		assertTrue(out12.valid)
		assertEquals(9, out12.result.appliedCount)
		val postIdx = sess.t.indices.first { sess.t[it] >= 55.3 }
		for (k in 0 until 9) {
			val qo = k * 4
			imus12[k].setRotation(Quaternion(sess.qRaw[postIdx][qo + 3], sess.qRaw[postIdx][qo], sess.qRaw[postIdx][qo + 1], sess.qRaw[postIdx][qo + 2]).unit())
		}
		val hy55 = ContinuousMountingCalibrator.hmdYawRad(
			Quaternion(sess.hmdRot[postIdx][3], sess.hmdRot[postIdx][0], sess.hmdRot[postIdx][1], sess.hmdRot[postIdx][2]).unit(),
		) *
			RAD_TO_DEG
		val chOff55 = ContinuousMountingCalibrator.wrapDeg(
			ContinuousMountingCalibrator.hmdYawRad(imus12[2].getRotation()) * RAD_TO_DEG - hy55,
		)
		println("[Regression3 Cold 120851] worldYawStand=${"%.2f".format(out12.hmdYawStandRad * RAD_TO_DEG)} deg, chOff@55.3=${"%.2f".format(chOff55)} deg")
		assertTrue(abs(chOff55) < 1.5, "Cold 120851 CHEST forward error at t=55.3 must be < 1.5 deg, got $chOff55 deg")
	}

	@Test
	fun testRegression4_PostSquatStraighterStandPreservesTorsoYawAndNoPitchRollYawLeak() {
		// 1. Verify hmdYawRad has zero pitch*roll yaw coupling under standard YXZ head rotation (yaw=0, pitch=45, roll=30)
		val qPitchRoll = EulerAngles(
			EulerOrder.YXZ,
			(45.0 * DEG_TO_RAD).toFloat(),
			0f,
			(30.0 * DEG_TO_RAD).toFloat(),
		).toQuaternion().unit()
		val legacy2AtanYawDeg = abs(ContinuousMountingCalibrator.wrapDeg(2.0 * atan2(qPitchRoll.y.toDouble(), qPitchRoll.w.toDouble()) * RAD_TO_DEG))
		assertTrue(legacy2AtanYawDeg > 10.0, "Baseline check: naive 2*atan2 leaks >10 deg under YXZ pitch=45, roll=30")
		val leakedYawDeg = abs(ContinuousMountingCalibrator.hmdYawRad(qPitchRoll) * RAD_TO_DEG)
		assertTrue(leakedYawDeg < 0.05, "hmdYawRad must have zero pitch*roll yaw leak, got $leakedYawDeg deg")

		// 2. Construct capture where StandLock torso has 3.0 deg forward lean, pre-squat turns body +25 deg,
		//    squat runs at +25 deg, and post-squat stands dead straight at 0.0 deg lean (< 3.0 deg!).
		//    Old global bestStandTorsoTilt jumped standRefIdx to post-squat 0.0 deg and skipped torsoYawRad during squat!
		val truePhiDeg = doubleArrayOf(30.0, -65.0, 115.0, -40.0, 88.0, -135.0, 50.0, 102.0, -108.0)
		val driftDeg = doubleArrayOf(-20.0, 50.0, -95.0, 35.0, -75.0, 120.0, -40.0, 65.0, -25.0)
		val rmTrue = Array(9) { k -> rotYMat(-truePhiDeg[k] * DEG_TO_RAD) }
		val rmTrueT = Array(9) { k -> transpose3(rmTrue[k]) }
		val driftMat = Array(9) { k -> rotYMat(driftDeg[k] * DEG_TO_RAD) }
		val dt = 1.0 / 162.0

		fun rotX(rad: Double): DoubleArray {
			val c = cos(rad)
			val s = sin(rad)
			return doubleArrayOf(1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c)
		}

		val (skel, pair) = makeNineImuSkeleton()
		val (head, imus) = pair
		val cal = ContinuousMountingCalibrator()
		cal.start(0L)
		var t = 0.0
		fun feedTurn(dur: Double, stateFn: (Double) -> Pair<Double, Pair<Double, Double>>) {
			val nSteps = (dur / dt).toInt()
			for (i in 0 until nSteps) {
				val (byDeg, poses) = stateFn(i * dt / dur)
				val (tpDeg, thDeg) = poses
				head.position = Vector3(0f, (1.65 - 0.50 * sin((thDeg * DEG_TO_RAD).coerceAtLeast(0.0))).toFloat(), 0f)
				head.setRotation(EulerAngles(EulerOrder.YZX, 0f, (byDeg * DEG_TO_RAD).toFloat(), 0f).toQuaternion().unit())
				val bodyRot = rotYMat(byDeg * DEG_TO_RAD)
				for (k in 0 until 9) {
					val segP = when {
						k in 0..2 -> (-tpDeg * DEG_TO_RAD)
						k == 3 || k == 4 -> (thDeg * DEG_TO_RAD)
						k == 5 || k == 6 -> (-0.5 * thDeg * DEG_TO_RAD)
						else -> (-0.7 * tpDeg * DEG_TO_RAD)
					}
					val rRaw = mul3(driftMat[k], mul3(bodyRot, mul3(rotX(segP), rmTrueT[k])))
					imus[k].setRotation(ContinuousMountingCalibrator.mat3ToQuat(rRaw))
					imus[k].setAcceleration(Vector3.NULL)
				}
				cal.tickFromSkeleton(skel, (t * 1e9).toLong())
				t += dt
			}
		}

		// Phase 1: StandLock at 0 deg with 3.0 deg forward torso lean
		feedTurn(2.5) { _ -> 0.0 to (3.0 to 0.0) }
		assertEquals(ContinuousMountingCalibrator.State.CAPTURING, cal.state)
		// Phase 2: Turn upright to +25 deg (3.0 deg lean) and hold briefly so preBendLag settles
		feedTurn(1.5) { u -> (25.0 * u) to (3.0 to 0.0) }
		feedTurn(1.0) { _ -> 25.0 to (3.0 to 0.0) }
		// Phase 3: Squat at +25 deg
		feedTurn(3.5) { u ->
			val s = sin(PI * u)
			25.0 to ((3.0 + 42.0 * s) to (58.0 * s))
		}
		// Phase 4: Post-squat stand dead straight at 0.0 deg lean (< 3.0 deg StandLock lean!) at +25 deg
		feedTurn(3.0) { _ -> 25.0 to (0.0 to 0.0) }

		val out = cal.stopAndApply(skel)
		assertTrue(out.valid)
		assertEquals(9, out.result.appliedCount)
		val maxMountErr = evalYawErrDeg(out.phiRad, out.qRawStand, rmTrue).maxOf { abs(it) }
		assertTrue(maxMountErr < 2.0, "Post-squat straighter frame must NOT skip torsoYaw during +25 deg squat, got maxMountErr=$maxMountErr deg")

		val bodyRot25 = rotYMat(25.0 * DEG_TO_RAD)
		for (k in 0 until 9) {
			val rRaw25 = mul3(driftMat[k], mul3(bodyRot25, rmTrueT[k]))
			imus[k].setRotation(ContinuousMountingCalibrator.mat3ToQuat(rRaw25))
			val yawDeg = ContinuousMountingCalibrator.hmdYawRad(imus[k].getRotation()) * RAD_TO_DEG
			val errDeg = abs(ContinuousMountingCalibrator.wrapDeg(yawDeg - 25.0))
			assertTrue(errDeg < 2.0, "Tracker[$k] at +25 deg post-squat stand must align within < 2.0 deg, got $errDeg deg")
		}
	}
}

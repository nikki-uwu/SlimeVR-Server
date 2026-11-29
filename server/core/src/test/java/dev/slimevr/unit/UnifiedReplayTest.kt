package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.AnalyticalSmoothSpine
import dev.slimevr.tracking.processor.ik.AutoHeadingRecovery
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.PhysicsProportionsCalibrator
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin

class UnifiedReplayTest {

	@Test
	fun testProportionsDetectorDistinguishesRawScaledAndCalibrated() {
		// 1. Raw default SlimeVR offsets
		val rawMap = SkeletonConfigOffsets.values.associateWith { it.defaultValue.toDouble() }
		val detRaw = PhysicsProportionsCalibrator.detectStatusFromMap(rawMap)
		assertEquals(PhysicsProportionsCalibrator.ProportionsStatus.RAW_DEFAULT, detRaw.status)

		// 2. Uniform Drillis-Contini height-scaled defaults (e.g. 1.63m user)
		val scale = 1.63 / PhysicsProportionsCalibrator.DEFAULT_HEIGHT_M
		val scaledMap = HashMap<SkeletonConfigOffsets, Double>()
		for (k in SkeletonConfigOffsets.values) {
			scaledMap[k] = when (k) {
				SkeletonConfigOffsets.HEAD,
				SkeletonConfigOffsets.HIPS_WIDTH,
				SkeletonConfigOffsets.SHOULDERS_WIDTH,
				SkeletonConfigOffsets.SHOULDERS_DISTANCE,
				-> k.defaultValue.toDouble()

				else -> k.defaultValue.toDouble() * scale
			}
		}
		val detScaled = PhysicsProportionsCalibrator.detectStatusFromMap(scaledMap)
		assertEquals(PhysicsProportionsCalibrator.ProportionsStatus.HEIGHT_SCALED_ONLY, detScaled.status)

		// 3. Nikki's real calibrated vrconfig.yml proportions
		val nikkiMap = mapOf(
			SkeletonConfigOffsets.HEAD to 0.14266,
			SkeletonConfigOffsets.NECK to 0.07949,
			SkeletonConfigOffsets.UPPER_CHEST to 0.19991,
			SkeletonConfigOffsets.CHEST to 0.19991,
			SkeletonConfigOffsets.WAIST to 0.18464,
			SkeletonConfigOffsets.HIP to 0.041122817,
			SkeletonConfigOffsets.UPPER_LEG to 0.41781,
			SkeletonConfigOffsets.LOWER_LEG to 0.50828,
			SkeletonConfigOffsets.UPPER_ARM to 0.31701,
			SkeletonConfigOffsets.LOWER_ARM to 0.29422,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.26,
			SkeletonConfigOffsets.SHOULDERS_WIDTH to 0.35,
			SkeletonConfigOffsets.SHOULDERS_DISTANCE to 0.1041,
		)
		val detCal = PhysicsProportionsCalibrator.detectStatusFromMap(nikkiMap)
		assertEquals(PhysicsProportionsCalibrator.ProportionsStatus.CALIBRATED, detCal.status)
		assertTrue(detCal.maxDiffScaledCm > 3.0)
	}

	@Test
	fun testEndToEndUnifiedReplayOnReal105837Session() {
		val slimebin = OnlineTrackerPositionEstimatorTest.REAL_SLIMEBIN_105837
		org.junit.jupiter.api.Assumptions.assumeTrue(slimebin.exists(), "Local recording not present: ${slimebin.path}")

		val offsets = mapOf(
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

		fun makeT(id: Int, pos: TrackerPosition, hasPos: Boolean = false): Tracker = Tracker(
			device = null,
			id = id,
			name = pos.name,
			trackerPosition = pos,
			hasPosition = hasPos,
			hasRotation = true,
			hasAcceleration = !hasPos,
			isHmd = pos == TrackerPosition.HEAD,
			allowReset = false,
			allowMounting = false,
		).apply {
			status = TrackerStatus.OK
			setRotation(Quaternion.IDENTITY)
		}

		val tHead = makeT(0, TrackerPosition.HEAD, true)
		val tLHand = makeT(10, TrackerPosition.LEFT_HAND, true)
		val tRHand = makeT(11, TrackerPosition.RIGHT_HAND, true)
		val tImus = arrayOf(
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

		val allTrackers = listOf(tHead, tLHand, tRHand) + tImus.toList()
		val hpm = HumanPoseManager(allTrackers, offsets)
		val skel = HumanSkeleton(hpm, allTrackers)
		val strap = OnlineTrackerPositionEstimator()
		strap.setNominalPriorsFromSkeleton(skel)
		val ah = AutoHeadingRecovery(strap)
		val pip = AnalyticalSmoothSpine(skel, autoHeadingProvider = { ah })
		val propCal = PhysicsProportionsCalibrator()
		propCal.startCapture()

		val bones = arrayOf(
			skel.headBone, skel.neckBone, skel.upperChestBone, skel.chestBone,
			skel.waistBone, skel.hipBone, skel.leftUpperLegBone, skel.rightUpperLegBone,
			skel.leftLowerLegBone, skel.rightLowerLegBone,
		)
		val expectedLens = FloatArray(bones.size) { bones[it].length }

		val bytes = slimebin.readBytes()
		val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
		val recBytes = 776
		val nTotal = (bytes.size - 32) / recBytes

		// Subsample 161.6 Hz -> ~50 Hz (stride = 3) for fast full-session replay (~25,000 frames)
		val stride = 3
		val indices = ArrayList<Int>()
		for (f in 0 until nTotal step stride) {
			val base = 32 + f * recBytes
			if (bb.getInt(base + 20) >= 2) indices.add(f)
		}
		val n = indices.size
		val tArr = DoubleArray(n)
		val rcArr = IntArray(n)
		val rRawAll = Array(n) { DoubleArray(81) }
		val rAdjAll = Array(n) { DoubleArray(81) }
		val aRawAll = Array(n) { DoubleArray(27) }

		for (k in 0 until n) {
			val base = 32 + indices[k] * recBytes
			tArr[k] = bb.getLong(base) * 1e-9
			rcArr[k] = bb.getInt(base + 20)
			for (j in 0 until 9) {
				val o = base + 120 + j * 48
				val qr = Quaternion(bb.getFloat(o + 12), bb.getFloat(o + 0), bb.getFloat(o + 4), bb.getFloat(o + 8))
				val qa = Quaternion(bb.getFloat(o + 28), bb.getFloat(o + 16), bb.getFloat(o + 20), bb.getFloat(o + 24))
				IkMath.quatToMat3(qr, rRawAll[k], j * 9)
				IkMath.quatToMat3(qa, rAdjAll[k], j * 9)
				aRawAll[k][j * 3 + 0] = bb.getFloat(o + 32).toDouble()
				aRawAll[k][j * 3 + 1] = bb.getFloat(o + 36).toDouble()
				aRawAll[k][j * 3 + 2] = bb.getFloat(o + 40).toDouble()
			}
		}

		// Exact per-rc world accel alignment matching TrackerResetsHandler.getWorldHeadingFix()
		val aWorldAll = Array(n) { DoubleArray(27) }
		for (segRc in rcArr.distinct()) {
			val ix = rcArr.indices.filter { rcArr[it] == segRc }
			if (ix.size < 10) continue
			for (j in 0 until 9) {
				var cNum = 0.0
				var sNum = 0.0
				for (m in 1 until ix.size) {
					val rr0 = rRawAll[ix[m - 1]]
					val rr1 = rRawAll[ix[m]]
					val ra0 = rAdjAll[ix[m - 1]]
					val ra1 = rAdjAll[ix[m]]
					val o = j * 9
					val wrx = 0.5 * ((rr1[o + 6] * rr0[o + 3] + rr1[o + 7] * rr0[o + 4] + rr1[o + 8] * rr0[o + 5]) - (rr1[o + 3] * rr0[o + 6] + rr1[o + 4] * rr0[o + 7] + rr1[o + 5] * rr0[o + 8]))
					val wrz = 0.5 * ((rr1[o + 3] * rr0[o + 0] + rr1[o + 4] * rr0[o + 1] + rr1[o + 5] * rr0[o + 2]) - (rr1[o + 0] * rr0[o + 3] + rr1[o + 1] * rr0[o + 4] + rr1[o + 2] * rr0[o + 5]))
					val wax = 0.5 * ((ra1[o + 6] * ra0[o + 3] + ra1[o + 7] * ra0[o + 4] + ra1[o + 8] * ra0[o + 5]) - (ra1[o + 3] * ra0[o + 6] + ra1[o + 4] * ra0[o + 7] + ra1[o + 5] * ra0[o + 8]))
					val waz = 0.5 * ((ra1[o + 3] * ra0[o + 0] + ra1[o + 4] * ra0[o + 1] + ra1[o + 5] * ra0[o + 2]) - (ra1[o + 0] * ra0[o + 3] + ra1[o + 1] * ra0[o + 4] + ra1[o + 2] * ra0[o + 5]))
					cNum += wrx * wax + wrz * waz
					sNum += wrz * wax - wrx * waz
				}
				val psi = atan2(sNum, cNum)
				val cp = cos(psi)
				val sp = sin(psi)
				for (idx in ix) {
					val ax = aRawAll[idx][j * 3 + 0]
					val ay = aRawAll[idx][j * 3 + 1]
					val az = aRawAll[idx][j * 3 + 2]
					aWorldAll[idx][j * 3 + 0] = cp * ax + sp * az
					aWorldAll[idx][j * 3 + 1] = ay
					aWorldAll[idx][j * 3 + 2] = -sp * ax + cp * az
				}
			}
		}

		var maxBoneErrMm = 0.0
		var maxHeadingAbsDeg = 0.0
		var ahCycles = 0
		val qImuArr = Array(9) { Quaternion.IDENTITY }
		val phArr = DoubleArray(3)
		val propQRaw36 = FloatArray(36)
		val propARaw27 = FloatArray(27)
		var last5T = tArr[0]
		var last25T = tArr[0]
		var lastAhT = tArr[0]

		for (k in 1 until n) {
			val base = 32 + indices[k] * recBytes
			val dt = tArr[k] - tArr[k - 1]
			if (rcArr[k] != rcArr[k - 1]) {
				strap.onYawReset()
				ah.onUserReset()
				pip.reset()
			}
			val ph = Vector3(bb.getFloat(base + 24), bb.getFloat(base + 28), bb.getFloat(base + 32))
			val qh = Quaternion(bb.getFloat(base + 48), bb.getFloat(base + 36), bb.getFloat(base + 40), bb.getFloat(base + 44)).unit()
			val plh = Vector3(bb.getFloat(base + 56), bb.getFloat(base + 60), bb.getFloat(base + 64))
			val qlh = Quaternion(bb.getFloat(base + 80), bb.getFloat(base + 68), bb.getFloat(base + 72), bb.getFloat(base + 76)).unit()
			val prh = Vector3(bb.getFloat(base + 88), bb.getFloat(base + 92), bb.getFloat(base + 96))
			val qrh = Quaternion(bb.getFloat(base + 112), bb.getFloat(base + 100), bb.getFloat(base + 104), bb.getFloat(base + 108)).unit()

			tHead.position = ph
			tHead.setRotation(qh)
			tLHand.position = plh
			tLHand.setRotation(qlh)
			tRHand.position = prh
			tRHand.setRotation(qrh)
			for (j in 0 until 9) {
				val o = base + 120 + j * 48
				val qa = Quaternion(bb.getFloat(o + 28), bb.getFloat(o + 16), bb.getFloat(o + 20), bb.getFloat(o + 24)).unit()
				qImuArr[j] = qa
				tImus[j].setRotation(qa)
				tImus[j].setAcceleration(
					Vector3(
						aWorldAll[k][j * 3 + 0].toFloat(),
						aWorldAll[k][j * 3 + 1].toFloat(),
						aWorldAll[k][j * 3 + 2].toFloat(),
					),
				)
			}
			phArr[0] = ph.x.toDouble()
			phArr[1] = ph.y.toDouble()
			phArr[2] = ph.z.toDouble()

			// 1. Track 1 SVF4 + OnlineTrackerPositionEstimator
			strap.stepDirect(dt, aWorldAll[k], rAdjAll[k], phArr)

			// 2. Track 2b AutoHeading ingestion + periodic inference (every 30s to keep test fast!)
			val push5 = (tArr[k] - last5T) >= 0.195
			if (push5) last5T = tArr[k]
			val push25 = (tArr[k] - last25T) >= 0.039
			if (push25) {
				last25T = tArr[k]
				if (k < 4500) {
					for (j in 0 until 9) {
						val o = base + 120 + j * 48
						propQRaw36[j * 4 + 0] = bb.getFloat(o + 0)
						propQRaw36[j * 4 + 1] = bb.getFloat(o + 4)
						propQRaw36[j * 4 + 2] = bb.getFloat(o + 8)
						propQRaw36[j * 4 + 3] = bb.getFloat(o + 12)
						propARaw27[j * 3 + 0] = bb.getFloat(o + 32)
						propARaw27[j * 3 + 1] = bb.getFloat(o + 36)
						propARaw27[j * 3 + 2] = bb.getFloat(o + 40)
					}
					propCal.addDirectSampleV2(tArr[k] - tArr[0], 0x1FF, phArr[0], phArr[1], phArr[2], qh, propQRaw36, propARaw27)
				}
			}
			ah.ingestDirect5HzAnd25Hz(qImuArr, ph, qh, plh, qlh, prh, qrh, push5, push25, dt)
			if ((tArr[k] - lastAhT) >= 30.0) {
				lastAhT = tArr[k]
				val ahSnap = ah.runInferenceCycleOnce()
				ahCycles++
				for (v in ahSnap.appliedYawDeg) {
					assertTrue(v.isFinite(), "NaN in appliedYawDeg!")
					maxHeadingAbsDeg = max(maxHeadingAbsDeg, abs(v))
				}
			}

			// 3. Skeleton pose + downstream AutoHeading + Track 3 RigidPIP v3 (50 Hz)
			skel.updateBones()
			ah.applyDownstreamToSkeleton(skel)
			skel.updateBones()
			pip.update((tArr[k] * 1e9).toLong())

			// Check 0.000 mm bone stretch & finite positions every 5th frame
			if (k % 5 == 0) {
				for (b in bones.indices) {
					val tail = bones[b].getTailPosition()
					val head = bones[b].getPosition()
					assertTrue(tail.x.isFinite() && tail.y.isFinite() && tail.z.isFinite(), "NaN bone position!")
					val errMm = abs((tail - head).len() - expectedLens[b]).toDouble() * 1000.0
					maxBoneErrMm = max(maxBoneErrMm, errMm)
				}
			}
		}

		val strapSnap = strap.solveAndCheckGreen(tArr[n - 1] - tArr[0])
		val propRes = propCal.stopAndSolve(hpm, 0.0)

		println(
			"[UnifiedReplayTest] 105837 E2E PASSED ($n frames): " +
				"maxBoneErr=${"%.6f".format(maxBoneErrMm)} mm, strapGreen=${strapSnap.nGreen}/8, " +
				"ahCycles=$ahCycles, maxAppliedYaw=${"%.2f".format(maxHeadingAbsDeg)} deg, " +
				"propOk=${propRes.ok} (slide ${"%.2f".format(propRes.footSlideOldCm)} -> ${"%.2f".format(propRes.footSlideNewCm)} cm)",
		)

		assertTrue(maxBoneErrMm < 0.001, "Bone length invariance violated: $maxBoneErrMm mm")
		assertEquals(8, strapSnap.nGreen, "Expected all 8/8 edges GREEN in unified replay")
		assertTrue(ahCycles >= 5, "Expected >= 5 AutoHeading cycles")
		assertTrue(maxHeadingAbsDeg < 25.0, "Heading correction exploded: $maxHeadingAbsDeg deg")
		assertTrue(propRes.ok, "Proportions solver failed: ${propRes.message}")
	}
}

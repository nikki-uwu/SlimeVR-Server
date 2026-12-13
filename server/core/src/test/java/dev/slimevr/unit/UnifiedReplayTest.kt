package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.AnalyticalSmoothSpine
import dev.slimevr.tracking.processor.ik.FrontEndSignalBus
import dev.slimevr.tracking.processor.ik.HeadingActuator
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.PhysicsProportionsCalibrator
import dev.slimevr.tracking.processor.ik.PostureAndStandingState
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.io.File
import kotlin.math.abs
import kotlin.math.max

class UnifiedReplayTest {

	@Test
	fun testProportionsDetectorDistinguishesRawScaledAndCalibrated() {
		// 1. Raw default SlimeVR offsets
		val rawMap = SkeletonConfigOffsets.values.associateWith { it.defaultValue.toDouble() }
		val detRaw = PhysicsProportionsCalibrator.classify(dev.slimevr.tracking.processor.ik.boneOffsets.map { rawMap[it] ?: it.defaultValue.toDouble() }.toDoubleArray())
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
		val detScaled = PhysicsProportionsCalibrator.classify(dev.slimevr.tracking.processor.ik.boneOffsets.map { scaledMap[it] ?: it.defaultValue.toDouble() }.toDoubleArray())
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
		val detCal = PhysicsProportionsCalibrator.classify(dev.slimevr.tracking.processor.ik.boneOffsets.map { nikkiMap[it] ?: it.defaultValue.toDouble() }.toDoubleArray())
		assertEquals(PhysicsProportionsCalibrator.ProportionsStatus.CALIBRATED, detCal.status)
		assertTrue(detCal.maxDiffScaledCm > 3.0)
	}

	@Test
	fun testEndToEndUnifiedReplayOnReal105837Session() {
		val slimebin = File(
			"E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate\\rec_2026-11-23_105837.slimebin",
		)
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
		val bus = FrontEndSignalBus()
		val posture = PostureAndStandingState()
		strap.setNominalPriorsFromSkeleton(skel)
		val ah = HeadingActuator(strap)
		ah.setEnabledState(true)
		val pip = AnalyticalSmoothSpine(skel, autoHeadingProvider = { ah })
		val propCal = PhysicsProportionsCalibrator()
		propCal.startCapture()

		val bones = arrayOf(
			skel.headBone, skel.neckBone, skel.upperChestBone, skel.chestBone,
			skel.waistBone, skel.hipBone, skel.leftUpperLegBone, skel.rightUpperLegBone,
			skel.leftLowerLegBone, skel.rightLowerLegBone,
		)
		val expectedLens = FloatArray(bones.size) { bones[it].length }

		val slFull = SlimebinTestCache.loadSlice(slimebin, 0.0, Double.POSITIVE_INFINITY, stride = 3)
		val postIdx = slFull.t.indices.filter { slFull.rc[it] >= 2 }
		val n = postIdx.size

		var maxBoneErrMm = 0.0
		var maxHeadingAbsDeg = 0.0
		var ahCycles = 0
		val qImuArr = Array(9) { Quaternion.IDENTITY }
		val phArr = DoubleArray(3)
		val t0 = slFull.t[postIdx[0]]
		var last5T = t0
		var last25T = t0
		var lastAhT = t0

		try {
			for (k in 1 until n) {
				val idx = postIdx[k]
				val prevIdx = postIdx[k - 1]
				val dt = slFull.t[idx] - slFull.t[prevIdx]
				if (slFull.rc[idx] != slFull.rc[prevIdx]) {
					bus.resetContinuity()
					strap.onYawReset()
					ah.onYawReset()
					pip.reset()
				}
				val ph = slFull.pHmd[idx]
				val qh = slFull.qHmd[idx]
				val plh = slFull.pLHand[idx]
				val qlh = slFull.qLHand[idx]
				val prh = slFull.pRHand[idx]
				val qrh = slFull.qRHand[idx]

				tHead.position = ph
				tHead.setRotation(qh)
				tLHand.position = plh
				tLHand.setRotation(qlh)
				tRHand.position = prh
				tRHand.setRotation(qrh)
				val qaFlat = slFull.qAdjFlat[idx]
				val aW = slFull.aWorldAll[idx]
				for (j in 0 until 9) {
					val o = j * 4
					val qa = Quaternion(qaFlat[o + 3], qaFlat[o + 0], qaFlat[o + 1], qaFlat[o + 2]).unit()
					qImuArr[j] = qa
					tImus[j].setRotation(qa)
					tImus[j].setAcceleration(
						Vector3(
							aW[j * 3 + 0].toFloat(),
							aW[j * 3 + 1].toFloat(),
							aW[j * 3 + 2].toFloat(),
						),
					)
				}
				phArr[0] = ph.x.toDouble()
				phArr[1] = ph.y.toDouble()
				phArr[2] = ph.z.toDouble()

				// 1. Track 1 SVF4 + OnlineTrackerPositionEstimator
				val lastTickField = Tracker::class.java.getDeclaredField("lastDataTickNs").apply { isAccessible = true }
				val tCur = slFull.t[idx]
				val nowNs = (tCur * 1e9).toLong()
				tHead.dataTick()
				lastTickField.setLong(tHead, nowNs)
				for (j in 0 until 9) {
					tImus[j].dataTick()
					lastTickField.setLong(tImus[j], nowNs)
				}
				bus.stepDirect(dt, aW, slFull.rAdjAll[idx], phArr, doubleArrayOf(qh.x.toDouble(), qh.y.toDouble(), qh.z.toDouble(), qh.w.toDouble()))
				posture.stepFromRAdjAndBus(
					dtS = dt,
					phX = phArr[0],
					phY = phArr[1],
					phZ = phArr[2],
					hasQHmd = true,
					qhX = qh.x.toDouble(),
					qhY = qh.y.toDouble(),
					qhZ = qh.z.toDouble(),
					qhW = qh.w.toDouble(),
					hmdAgeOk = true,
					rAdj81 = slFull.rAdjAll[idx],
					hasWaist = true,
					sharedBus = bus,
				)
				strap.stepFromBus(bus, posture, dt, enforceLiveGuard = false)

				// 2. Track 2b HeadingActuator ingestion + periodic fast observer cycle (every 30s to keep test fast!)
				val push25 = (tCur - last25T) >= 0.039
				if (push25) {
					last25T = tCur
					if (k < 4500) {
						propCal.addDirectSampleV2(tCur - t0, 0x1FF, phArr[0], phArr[1], phArr[2], qh, slFull.qRawFlat[idx], slFull.aRawFlat[idx])
					}
				}
				ah.ingestPreHeadingFromSkeleton(skel, nowNs, bus, posture)
				ah.stepHeading(null, tCur, dt)
				if ((tCur - lastAhT) >= 30.0) {
					lastAhT = tCur
					ah.runFastObserverCycleOnce(true)
					val ahSnap = ah.refreshSnapshot()
					ahCycles++
					for (v in ahSnap.appliedYawDeg) {
						assertTrue(v.isFinite(), "NaN in appliedYawDeg!")
						maxHeadingAbsDeg = max(maxHeadingAbsDeg, abs(v))
					}
				}

				// 3. Skeleton pose + downstream HeadingActuator + Track 3 RigidPIP v3 (50 Hz)
				skel.updateBones()
				ah.applyDownstream(skel, null)
				skel.updateBones()
				pip.update(nowNs)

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

			val strapSnap = strap.solveAndCheckGreen(slFull.t[postIdx[n - 1]] - t0)
			val propRes = propCal.stopAndSolve(hpm, 0.0)

			println(
				"[UnifiedReplayTest] 105837 E2E PASSED ($n frames): " +
					"maxBoneErr=${"%.6f".format(maxBoneErrMm)} mm, strapGreen=${strapSnap.nGreen}/8, " +
					"ahCycles=$ahCycles, maxAppliedYaw=${"%.2f".format(maxHeadingAbsDeg)} deg, " +
					"propOk=${propRes.ok} (slide ${"%.2f".format(propRes.footSlideOldCm)} -> ${"%.2f".format(propRes.footSlideNewCm)} cm)",
			)

			assertTrue(maxBoneErrMm < 0.001, "Bone length invariance violated: $maxBoneErrMm mm")
			assertTrue(
				strapSnap.allGreen && strap.isTorsoLegAllGreen() && strapSnap.nGreen >= 6,
				"Expected all solved torso+leg edges GREEN in unified replay (got ${strapSnap.nGreen})",
			)
			assertTrue(ahCycles >= 5, "Expected >= 5 AutoHeading cycles")
			assertTrue(maxHeadingAbsDeg < 25.0, "Heading correction exploded: $maxHeadingAbsDeg deg")
			assertTrue(propRes.ok, "Proportions solver failed: ${propRes.message}")
		} finally {
			ah.shutdown()
			skel.ikHeadingManager.shutdown()
		}
	}
}

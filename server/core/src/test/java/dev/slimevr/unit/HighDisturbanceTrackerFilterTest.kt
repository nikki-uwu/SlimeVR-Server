package dev.slimevr.unit

import dev.slimevr.tracking.processor.Bone
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.config.SkeletonConfigToggles
import dev.slimevr.tracking.processor.ik.HighDisturbanceTrackerFilter
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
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
import java.nio.file.Path
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

class HighDisturbanceTrackerFilterTest {

	companion object {
		private const val RAD_TO_DEG = 180.0 / PI

		private val FILE_231106 = File(
			"E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate\\rec_2026-11-26_231106.slimebin",
		)
		private val FILE_025130 = File(
			"E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate\\rec_2026-11-25_025130.slimebin",
		)
		private val FILE_031027 = File(
			"E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate\\rec_2026-11-25_031027.slimebin",
		)
		private val FILE_105837 = File(
			"E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate\\rec_2026-11-23_105837.slimebin",
		)

		private val NIKKI_PROPORTIONS_12 = doubleArrayOf(
			0.14266, // headShift
			0.07949, // neckLen
			0.19991, // ucLen
			0.19991, // chLen
			0.18464, // waLen
			0.041122817, // hiLen
			0.26, // hipsWidth
			0.35, // shWidth
			0.10, // shDist
			0.41781, // ulLen
			0.50828, // llLen
			0.31701, // uaLen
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
			SkeletonConfigOffsets.SHOULDERS_DISTANCE to 0.10f,
		)

		private fun trainStrapOnSlice(file: File, t0: Double, t1: Double, stride: Int = 2): OnlineTrackerPositionEstimator {
			val cal = Session10HardeningTest.loadSlimebinSlice(file, t0, t1, stride = stride)
			val strap = OnlineTrackerPositionEstimator()
			strap.setHeadNeckOffsets(NIKKI_PROPORTIONS_12[0], NIKKI_PROPORTIONS_12[1])
			strap.setNominalPriors(
				upperChestLen = NIKKI_PROPORTIONS_12[2],
				chestLen = NIKKI_PROPORTIONS_12[3],
				waistLen = NIKKI_PROPORTIONS_12[4],
				hipLen = NIKKI_PROPORTIONS_12[5],
				upperLegLen = NIKKI_PROPORTIONS_12[9],
				lowerLegLen = NIKKI_PROPORTIONS_12[10],
				upperArmLen = NIKKI_PROPORTIONS_12[11],
				hipsWidth = NIKKI_PROPORTIONS_12[6],
				shouldersWidth = NIKKI_PROPORTIONS_12[7],
			)
			val phD = DoubleArray(3)
			for (k in cal.t.indices) {
				val dt = if (k == 0) 0.012 else (cal.t[k] - cal.t[k - 1]).coerceIn(0.002, 0.10)
				phD[0] = cal.pHmd[k].x.toDouble()
				phD[1] = cal.pHmd[k].y.toDouble()
				phD[2] = cal.pHmd[k].z.toDouble()
				strap.stepDirect(dt, cal.aWorldAll[k], cal.rAdjAll[k], phD)
			}
			strap.solveAndCheckGreen()
			strap.onYawReset()
			return strap
		}

		private fun flatToQuatArray(flat36: FloatArray): Array<Quaternion> = Array(9) { j ->
			val o = j * 4
			Quaternion(flat36[o + 3], flat36[o + 0], flat36[o + 1], flat36[o + 2]).unit()
		}

		private fun quatGeodesicDeg(a: Quaternion, b: Quaternion): Double {
			val dot = abs(
				a.w.toDouble() *
					b.w +
					a.x.toDouble() *
					b.x +
					a.y.toDouble() *
					b.y +
					a.z.toDouble() *
					b.z,
			).coerceIn(0.0, 1.0)
			return 2.0 * acos(dot) * RAD_TO_DEG
		}

		private fun percentile(vals: List<Double>, pct: Double): Double {
			if (vals.isEmpty()) return 0.0
			val sorted = vals.sorted()
			val pos = (pct / 100.0) * (sorted.size - 1)
			val lo = pos.toInt().coerceIn(0, sorted.size - 1)
			val hi = (lo + 1).coerceIn(0, sorted.size - 1)
			val frac = pos - lo
			return sorted[lo] * (1.0 - frac) + sorted[hi] * frac
		}

		private fun makeTracker(
			id: Int,
			pos: TrackerPosition,
			hasPos: Boolean = false,
			isHmd: Boolean = false,
		): Tracker = Tracker(
			device = null,
			id = id,
			name = "pg-${pos.name}",
			trackerPosition = pos,
			hasPosition = hasPos,
			hasRotation = true,
			hasAcceleration = !hasPos && !isHmd,
			isHmd = isHmd,
			allowReset = false,
			allowMounting = false,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			if (hasPos) position = Vector3(0f, 1.60f, 0f)
			setRotation(Quaternion.IDENTITY)
		}

		private fun setQuietStandingPose(
			tHead: Tracker,
			tImus: Array<Tracker>,
			chestPitchRad: Float = 0f,
			lThighPitchRad: Float = 0f,
		) {
			tHead.position = Vector3(0f, 1.60f, 0f)
			tHead.setRotation(Quaternion.IDENTITY)
			val qZero = Quaternion.IDENTITY
			for (j in tImus.indices) {
				val q = when (j) {
					2 -> if (chestPitchRad != 0f) Quaternion.fromRotationVector(Vector3(chestPitchRad, 0f, 0.25f * chestPitchRad)) else qZero
					3 -> if (lThighPitchRad != 0f) Quaternion.fromRotationVector(Vector3(lThighPitchRad, 0f, 0f)) else qZero
					else -> qZero
				}
				tImus[j].setRotation(q.unit())
				tImus[j].setAcceleration(Vector3.NULL)
			}
		}

		private fun maxSkeletonBoneStretchMm(skel: HumanSkeleton, includeArms: Boolean): Double {
			val bones = ArrayList<Bone>(14)
			bones.add(skel.headBone)
			bones.add(skel.neckBone)
			bones.add(skel.upperChestBone)
			bones.add(skel.chestBone)
			bones.add(skel.waistBone)
			bones.add(skel.hipBone)
			bones.add(skel.leftUpperLegBone)
			bones.add(skel.rightUpperLegBone)
			bones.add(skel.leftLowerLegBone)
			bones.add(skel.rightLowerLegBone)
			if (includeArms) {
				bones.add(skel.leftUpperArmBone)
				bones.add(skel.rightUpperArmBone)
			}
			var maxErrMm = 0.0
			for (b in bones) {
				val h = b.getPosition()
				val t = b.getTailPosition()
				assertTrue(h.x.isFinite() && h.y.isFinite() && h.z.isFinite(), "Non-finite bone head on ${b.boneType}")
				assertTrue(t.x.isFinite() && t.y.isFinite() && t.z.isFinite(), "Non-finite bone tail on ${b.boneType}")
				val errMm = abs((t - h).len() - b.length).toDouble() * 1000.0
				maxErrMm = max(maxErrMm, errMm)
			}
			return maxErrMm
		}
	}

	@Test
	fun test231106ChestPushAndClean3Parity() {
		assumeTrue(FILE_231106.exists(), "Local recording missing: ${FILE_231106.path}")
		// rc == 3 continuously from 205.50 s onwards (valid native mounting + tap reset)
		val slPush = Session10HardeningTest.loadSlimebinSlice(FILE_231106, 210.0, 440.0, stride = 1)
		val slClean3 = Session10HardeningTest.loadSlimebinSlice(FILE_231106, 610.0, 661.0, stride = 1)

		val strap = OnlineTrackerPositionEstimator()
		val guard = HighDisturbanceTrackerFilter()
		val freshAll = BooleanArray(9) { true }
		val wBuf = DoubleArray(9)
		val phArr = DoubleArray(3)

		// Establish calm upright neutral chest-vs-waist relative orientation at Clean2 standing [420..438 s]
		val relChSamples = ArrayList<Quaternion>()
		for (k in slPush.t.indices) {
			if (slPush.t[k] in 420.0..438.0) {
				val qArr = flatToQuatArray(slPush.qAdjFlat[k])
				relChSamples.add((qArr[1].inv() * qArr[2]).unit())
			}
		}
		assertTrue(relChSamples.size >= 100)
		val qRelBase = relChSamples[relChSamples.size / 2]

		val rawBurst1 = ArrayList<Double>()
		val estBurst1 = ArrayList<Double>()
		val rawBurst2 = ArrayList<Double>()
		val estBurst2 = ArrayList<Double>()
		var minWPush = 1.0
		var tailMinW = 1.0

		for (k in slPush.t.indices) {
			val dt = if (k == 0) 0.006 else (slPush.t[k] - slPush.t[k - 1]).coerceIn(1e-4, 0.05)
			val qArr = flatToQuatArray(slPush.qAdjFlat[k])
			phArr[0] = slPush.pHmd[k].x.toDouble()
			phArr[1] = slPush.pHmd[k].y.toDouble()
			phArr[2] = slPush.pHmd[k].z.toDouble()
			strap.stepDirect(dt, slPush.aWorldAll[k], slPush.rAdjAll[k], phArr)
			guard.stepDirect(
				dtS = dt,
				pHmd = slPush.pHmd[k],
				qHmd = slPush.qHmd[k],
				qImu9 = qArr,
				aWorld9x3 = slPush.aWorldAll[k],
				fresh9 = freshAll,
				hmdFresh = true,
				hasSeparateWaistFlag = true,
				hasLeftArmFlag = true,
				hasRightArmFlag = true,
				trackerPositionEstimator = strap,
				proportions12 = NIKKI_PROPORTIONS_12,
			)
			guard.copyWeights(wBuf)
			val ts = slPush.t[k]
			val qWaEst = guard.getEffectiveSlotQuat(1)
			val qChEst = guard.getEffectiveSlotQuat(2)
			val dRaw = quatGeodesicDeg((qArr[1].inv() * qArr[2]).unit(), qRelBase)
			val dEst = quatGeodesicDeg((qWaEst.inv() * qChEst).unit(), qRelBase)

			if (ts in 374.0..382.0) {
				rawBurst1.add(dRaw)
				estBurst1.add(dEst)
				minWPush = minOf(minWPush, wBuf[2])
			} else if (ts in 386.0..399.0) {
				rawBurst2.add(dRaw)
				estBurst2.add(dEst)
				minWPush = minOf(minWPush, wBuf[2])
			} else if (ts in 402.0..415.0) {
				tailMinW = minOf(tailMinW, wBuf[2])
			}
		}

		val rawB1P95 = percentile(rawBurst1, 95.0)
		val estB1P95 = percentile(estBurst1, 95.0)
		val rawB2P95 = percentile(rawBurst2, 95.0)
		val estB2P95 = percentile(estBurst2, 95.0)
		val cutB1Pct = 100.0 * (rawB1P95 - estB1P95) / rawB1P95
		val cutB2Pct = 100.0 * (rawB2P95 - estB2P95) / rawB2P95

		// Clean3 [620..660 s] on same session must have 0% false triggers
		guard.reset()
		var clean3Trig = 0
		var clean3Total = 0
		var clean3MaxDelta = 0.0
		var clean3MinW = 1.0
		for (k in slClean3.t.indices) {
			val dt = if (k == 0) 0.006 else (slClean3.t[k] - slClean3.t[k - 1]).coerceIn(1e-4, 0.05)
			val qArr = flatToQuatArray(slClean3.qAdjFlat[k])
			phArr[0] = slClean3.pHmd[k].x.toDouble()
			phArr[1] = slClean3.pHmd[k].y.toDouble()
			phArr[2] = slClean3.pHmd[k].z.toDouble()
			strap.stepDirect(dt, slClean3.aWorldAll[k], slClean3.rAdjAll[k], phArr)
			guard.stepDirect(
				dtS = dt,
				pHmd = slClean3.pHmd[k],
				qHmd = slClean3.qHmd[k],
				qImu9 = qArr,
				aWorld9x3 = slClean3.aWorldAll[k],
				trackerPositionEstimator = strap,
				proportions12 = NIKKI_PROPORTIONS_12,
			)
			guard.copyWeights(wBuf)
			if (slClean3.t[k] >= 620.0) {
				clean3Total++
				for (n in 0 until 9) {
					clean3MinW = minOf(clean3MinW, wBuf[n])
					if (wBuf[n] < 0.85) clean3Trig++
					clean3MaxDelta = max(clean3MaxDelta, quatGeodesicDeg(guard.getEffectiveSlotQuat(n), qArr[n]))
				}
			}
		}

		println(
			"[HighDisturbanceTrackerFilterTest] 231106: " +
				"Burst1 CH vs WA p95=${"%.1f".format(rawB1P95)}->${"%.1f".format(estB1P95)} deg (${"%.1f".format(cutB1Pct)}% cut), " +
				"Burst2 p95=${"%.1f".format(rawB2P95)}->${"%.1f".format(estB2P95)} deg (${"%.1f".format(cutB2Pct)}% cut), " +
				"minW=${"%.3f".format(minWPush)}, tailMinW=${"%.3f".format(tailMinW)}, " +
				"Clean3 trig=$clean3Trig/$clean3Total (minW=${"%.3f".format(clean3MinW)}, maxDelta=${"%.3f".format(clean3MaxDelta)} deg)",
		)

		assertTrue(rawB1P95 > 18.0 && cutB1Pct >= 50.0 && estB1P95 <= 12.0, "Burst1 parity failed: $rawB1P95 -> $estB1P95 deg ($cutB1Pct%)")
		assertTrue(rawB2P95 > 25.0 && cutB2Pct >= 60.0 && estB2P95 <= 12.0, "Burst2 parity failed: $rawB2P95 -> $estB2P95 deg ($cutB2Pct%)")
		assertTrue(minWPush < 0.05, "Expected strong chest damping minW < 0.05, got $minWPush")
		assertTrue(tailMinW >= 0.85, "Expected clean chest push release >= 0.85 by 402 s, got $tailMinW")
		assertEquals(0, clean3Trig, "Clean3_BendsSkiWalk must have 0 false triggers, got $clean3Trig")
		assertTrue(clean3MaxDelta < 0.1, "Clean3 max delta should stay near 0 deg, got $clean3MaxDelta deg")
	}

	@Test
	fun test025130ChestPokeAndLthWiggleParity() {
		assumeTrue(FILE_025130.exists(), "Local recording missing: ${FILE_025130.path}")
		// rc == 2 continuously from 277.392 s through 773.5 s
		val sl = Session10HardeningTest.loadSlimebinSlice(FILE_025130, 285.0, 560.0, stride = 1)
		val strap = trainStrapOnSlice(FILE_025130, 5.0, 248.0)
		val guard = HighDisturbanceTrackerFilter()
		val wBuf = DoubleArray(9)
		val phArr = DoubleArray(3)

		val relLthBaseSamples = ArrayList<Quaternion>()
		val relChBaseSamples = ArrayList<Quaternion>()
		for (k in sl.t.indices) {
			val qArr = flatToQuatArray(sl.qAdjFlat[k])
			if (sl.t[k] in 391.0..392.5) {
				relLthBaseSamples.add((qArr[0].inv() * qArr[3]).unit())
			} else if (sl.t[k] in 525.0..529.0) {
				relChBaseSamples.add((qArr[1].inv() * qArr[2]).unit())
			}
		}
		val qLthRelBase = relLthBaseSamples[relLthBaseSamples.size / 2]
		val qChRelBase = relChBaseSamples[relChBaseSamples.size / 2]

		val rawLth = ArrayList<Double>()
		val estLth = ArrayList<Double>()
		val rawCh = ArrayList<Double>()
		val estCh = ArrayList<Double>()
		var minWLth = 1.0
		var minWCh = 1.0

		for (k in sl.t.indices) {
			val dt = if (k == 0) 0.006 else (sl.t[k] - sl.t[k - 1]).coerceIn(1e-4, 0.05)
			val qArr = flatToQuatArray(sl.qAdjFlat[k])
			phArr[0] = sl.pHmd[k].x.toDouble()
			phArr[1] = sl.pHmd[k].y.toDouble()
			phArr[2] = sl.pHmd[k].z.toDouble()
			strap.stepDirect(dt, sl.aWorldAll[k], sl.rAdjAll[k], phArr)
			guard.stepDirect(
				dtS = dt,
				pHmd = sl.pHmd[k],
				qHmd = sl.qHmd[k],
				qImu9 = qArr,
				aWorld9x3 = sl.aWorldAll[k],
				trackerPositionEstimator = strap,
				proportions12 = NIKKI_PROPORTIONS_12,
			)
			guard.copyWeights(wBuf)
			val ts = sl.t[k]
			if (ts in 393.5..403.0) {
				val dRaw = quatGeodesicDeg((qArr[0].inv() * qArr[3]).unit(), qLthRelBase)
				val dEst = quatGeodesicDeg((guard.getEffectiveSlotQuat(0).inv() * guard.getEffectiveSlotQuat(3)).unit(), qLthRelBase)
				rawLth.add(dRaw)
				estLth.add(dEst)
				minWLth = minOf(minWLth, wBuf[3])
			} else if (ts in 530.0..555.0) {
				val dRaw = quatGeodesicDeg((qArr[1].inv() * qArr[2]).unit(), qChRelBase)
				val dEst = quatGeodesicDeg((guard.getEffectiveSlotQuat(1).inv() * guard.getEffectiveSlotQuat(2)).unit(), qChRelBase)
				rawCh.add(dRaw)
				estCh.add(dEst)
				minWCh = minOf(minWCh, wBuf[2])
			}
		}

		val rawLthP95 = percentile(rawLth, 95.0)
		val estLthP95 = percentile(estLth, 95.0)
		val rawChP95 = percentile(rawCh, 95.0)
		val estChP95 = percentile(estCh, 95.0)

		println(
			"[HighDisturbanceTrackerFilterTest] 025130: " +
				"L_TH wiggle p95=${"%.1f".format(rawLthP95)}->${"%.1f".format(estLthP95)} deg (minW=${"%.3f".format(minWLth)}), " +
				"CHEST poke1 p95=${"%.1f".format(rawChP95)}->${"%.1f".format(estChP95)} deg (minW=${"%.3f".format(minWCh)})",
		)

		assertTrue(rawLthP95 > 30.0 && estLthP95 < rawLthP95 - 10.0 && estLthP95 <= 35.0, "025130 L_TH wiggle parity failed: $rawLthP95 -> $estLthP95")
		assertTrue(minWLth < 0.05, "Expected L_TH minW < 0.05, got $minWLth")
		assertTrue(rawChP95 > 30.0 && estChP95 <= 22.0, "025130 CHEST poke1 parity failed: $rawChP95 -> $estChP95")
		assertTrue(minWCh < 0.05, "Expected CHEST minW < 0.05, got $minWCh")
	}

	@Test
	fun test031027DriftedSitFalseTriggerImmunity() {
		assumeTrue(FILE_031027.exists(), "Local recording missing: ${FILE_031027.path}")
		// Train OnlineTrackerPositionEstimator with live upright+HMD guard (stepDirectGuarded) matching live VR session ingestion
		val strap = OnlineTrackerPositionEstimator()
		strap.setHeadNeckOffsets(NIKKI_PROPORTIONS_12[0], NIKKI_PROPORTIONS_12[1])
		strap.setNominalPriors(
			upperChestLen = NIKKI_PROPORTIONS_12[2],
			chestLen = NIKKI_PROPORTIONS_12[3],
			waistLen = NIKKI_PROPORTIONS_12[4],
			hipLen = NIKKI_PROPORTIONS_12[5],
			upperLegLen = NIKKI_PROPORTIONS_12[9],
			lowerLegLen = NIKKI_PROPORTIONS_12[10],
			upperArmLen = NIKKI_PROPORTIONS_12[11],
			hipsWidth = NIKKI_PROPORTIONS_12[6],
			shouldersWidth = NIKKI_PROPORTIONS_12[7],
		)
		val slCal = Session10HardeningTest.loadSlimebinSlice(FILE_031027, 20.0, 2955.0, stride = 4)
		val phCal = DoubleArray(3)
		for (k in slCal.t.indices) {
			val dt = if (k == 0) 0.024 else (slCal.t[k] - slCal.t[k - 1]).coerceIn(0.002, 0.10)
			phCal[0] = slCal.pHmd[k].x.toDouble()
			phCal[1] = slCal.pHmd[k].y.toDouble()
			phCal[2] = slCal.pHmd[k].z.toDouble()
			strap.stepDirectGuarded(dt, slCal.aWorldAll[k], slCal.rAdjAll[k], phCal, slCal.qHmd[k])
		}
		strap.solveAndCheckGreen()
		strap.onYawReset()

		val sl = Session10HardeningTest.loadSlimebinSlice(FILE_031027, 815.0, 900.0, stride = 1)
		val guard = HighDisturbanceTrackerFilter()
		val wBuf = DoubleArray(9)
		val dBuf = DoubleArray(9)
		val aBuf = DoubleArray(9)
		val cBuf = DoubleArray(9)
		val zBuf = DoubleArray(9)
		val mBuf = DoubleArray(4)
		var sitOnsetTriggers = 0
		var sitOnsetSamples = 0
		var sitMinW = 1.0
		var sitMaxDelta = 0.0
		var maxD = 0.0
		var maxA = 0.0
		var maxC = 0.0
		var maxZ = 0.0
		var worstT = -1.0
		var worstK = -1

		for (k in sl.t.indices) {
			val dt = if (k == 0) 0.006 else (sl.t[k] - sl.t[k - 1]).coerceIn(1e-4, 0.05)
			val qArr = flatToQuatArray(sl.qAdjFlat[k])
			guard.stepDirect(
				dtS = dt,
				pHmd = sl.pHmd[k],
				qHmd = sl.qHmd[k],
				qImu9 = qArr,
				aWorld9x3 = sl.aWorldAll[k],
				trackerPositionEstimator = strap,
				proportions12 = NIKKI_PROPORTIONS_12,
			)
			guard.copyWeights(wBuf)
			guard.copyDNodes(dBuf)
			guard.copyRAccs(aBuf)
			guard.copyDiagDebugForTest(cBuf, zBuf, mBuf)
			if (sl.t[k] in 876.0..895.0) {
				sitOnsetSamples++
				for (n in 0 until 9) {
					maxD = max(maxD, dBuf[n])
					maxA = max(maxA, aBuf[n])
					maxC = max(maxC, cBuf[n])
					maxZ = max(maxZ, zBuf[n])
					if (wBuf[n] < sitMinW) {
						sitMinW = wBuf[n]
						worstT = sl.t[k]
						worstK = n
					}
					if (wBuf[n] < 0.85) sitOnsetTriggers++
					sitMaxDelta = max(sitMaxDelta, quatGeodesicDeg(guard.getEffectiveSlotQuat(n), qArr[n]))
				}
			}
		}

		println(
			"[HighDisturbanceTrackerFilterTest] 031027 SitOnset2 [876..895 s]: " +
				"samples=$sitOnsetSamples, trig(<0.85)=$sitOnsetTriggers, minW=${"%.3f".format(sitMinW)} (at t=${"%.2f".format(worstT)} node=$worstK), " +
				"maxD=${"%.3f".format(maxD)} maxA=${"%.3f".format(maxA)} maxCone=${"%.2f".format(maxC)} maxZsp=${"%.2f".format(maxZ)} maxDelta=${"%.2f".format(sitMaxDelta)} deg",
		)
		assertTrue(sitOnsetSamples >= 1000)
		assertEquals(0, sitOnsetTriggers, "031027 drifted SitOnset2 must trigger 0 false interventions (got $sitOnsetTriggers, minW=$sitMinW)")
		assertTrue(sitMinW >= 0.85, "Expected 031027 SitOnset2 minW >= 0.85, got $sitMinW")
	}

	@Test
	fun test105837CleanWalkParity() {
		assumeTrue(FILE_105837.exists(), "Local recording missing: ${FILE_105837.path}")
		// Pre-train OnlineTrackerPositionEstimator on Walk1 [15..115 s] matching live VR & corpus calibration, then run [145..266 s]
		val strap = trainStrapOnSlice(FILE_105837, 15.0, 115.0)
		val sl = Session10HardeningTest.loadSlimebinSlice(FILE_105837, 145.0, 266.0, stride = 1)
		val guard = HighDisturbanceTrackerFilter()
		val wBuf = DoubleArray(9)
		val phArr = DoubleArray(3)
		val deltas = ArrayList<Double>(sl.t.size * 9)
		var triggers = 0
		var totalNodeFrames = 0
		val dBuf = DoubleArray(9)
		val aBuf = DoubleArray(9)
		val cBuf = DoubleArray(9)
		val zBuf = DoubleArray(9)
		val mBuf = DoubleArray(4)
		var maxD = 0.0
		var maxA = 0.0
		var maxC = 0.0
		var maxZ = 0.0
		var worstW = 1.0
		var worstT = -1.0
		var worstK = -1

		for (k in sl.t.indices) {
			val dt = if (k == 0) 0.006 else (sl.t[k] - sl.t[k - 1]).coerceIn(1e-4, 0.05)
			val qArr = flatToQuatArray(sl.qAdjFlat[k])
			phArr[0] = sl.pHmd[k].x.toDouble()
			phArr[1] = sl.pHmd[k].y.toDouble()
			phArr[2] = sl.pHmd[k].z.toDouble()
			strap.stepDirect(dt, sl.aWorldAll[k], sl.rAdjAll[k], phArr)
			guard.stepDirect(
				dtS = dt,
				pHmd = sl.pHmd[k],
				qHmd = sl.qHmd[k],
				qImu9 = qArr,
				aWorld9x3 = sl.aWorldAll[k],
				trackerPositionEstimator = strap,
				proportions12 = NIKKI_PROPORTIONS_12,
			)
			guard.copyWeights(wBuf)
			guard.copyDNodes(dBuf)
			guard.copyRAccs(aBuf)
			guard.copyDiagDebugForTest(cBuf, zBuf, mBuf)
			if (sl.t[k] >= 152.0) {
				for (n in 0 until 9) {
					totalNodeFrames++
					maxD = max(maxD, dBuf[n])
					maxA = max(maxA, aBuf[n])
					maxC = max(maxC, cBuf[n])
					maxZ = max(maxZ, zBuf[n])
					if (wBuf[n] < worstW) {
						worstW = wBuf[n]
						worstT = sl.t[k]
						worstK = n
					}
					if (wBuf[n] < 0.85) triggers++
					val d = quatGeodesicDeg(guard.getEffectiveSlotQuat(n), qArr[n])
					assertTrue(d.isFinite())
					deltas.add(d)
				}
			}
		}

		val trigPct = 100.0 * triggers / max(totalNodeFrames, 1)
		val p95Deg = percentile(deltas, 95.0)
		println(
			"[HighDisturbanceTrackerFilterTest] 105837 Clean Walk [152..266 s]: " +
				"trig=$triggers/$totalNodeFrames (${"%.3f".format(trigPct)}%), p95Delta=${"%.4f".format(p95Deg)} deg, " +
				"minW=${"%.3f".format(worstW)} (t=${"%.2f".format(worstT)} k=$worstK), maxD=${"%.3f".format(maxD)} maxA=${"%.3f".format(maxA)} maxC=${"%.2f".format(maxC)} maxZsp=${"%.2f".format(maxZ)}",
		)
		assertTrue(trigPct < 1.0, "Clean walk trigger rate must be < 1.0%, got $trigPct%")
		assertTrue(p95Deg < 0.5, "Clean walk p95 angular delta must be < 0.5 deg, got $p95Deg deg")
	}

	@Test
	fun testZeroDagSelfFeedbackInvarianceAll9Nodes() {
		val dt = 0.005
		val nSteps = 1200 // 6.0 s @ 200 Hz
		val nPerNode = 3
		val qPert = Quaternion.fromRotationVector(Vector3(Math.toRadians(65.0).toFloat(), 0.2f, -0.15f)).unit()

		fun buildInput(step: Int, corruptNode: Int): Triple<Vector3, Array<Quaternion>, DoubleArray> {
			val t = step * dt
			val ph = Vector3(0.05f * sin(2.5 * t).toFloat(), (1.60 + 0.02 * cos(5.0 * t)).toFloat(), (0.20 * t).toFloat())
			val qArr = Array(9) { k ->
				val base = Quaternion.fromRotationVector(
					Vector3(
						(0.18 * sin(2.5 * t + k * 0.2)).toFloat(),
						(0.08 * cos(1.7 * t)).toFloat(),
						(0.06 * sin(3.1 * t)).toFloat(),
					),
				).unit()
				if (k == corruptNode && step in 800..1199) (base * qPert).unit() else base
			}
			val a = DoubleArray(27)
			for (k in 0 until 9) {
				a[k * 3 + 0] = -0.3 * sin(2.5 * t)
				a[k * 3 + 1] = -0.5 * cos(5.0 * t)
				a[k * 3 + 2] = 0.0
			}
			return Triple(ph, qArr, a)
		}

		// Clean baseline trajectory
		val cleanGuard = HighDisturbanceTrackerFilter()
		val cleanVA = Array(nSteps) { DoubleArray(27) }
		for (s in 0 until nSteps) {
			val (ph, qArr, a) = buildInput(s, -1)
			cleanGuard.stepDirect(dt, ph, Quaternion.IDENTITY, qArr, a, proportions12 = NIKKI_PROPORTIONS_12)
			cleanGuard.copyVAnchorForTest(cleanVA[s])
		}

		// Perturb each node 0..8 by +65 deg independently -> vAnchor[node] MUST match clean to < 1e-12 m/s!
		val pertVA = DoubleArray(27)
		var maxSelfDiffGlobal = 0.0
		for (node in 0 until 9) {
			val g = HighDisturbanceTrackerFilter()
			var maxNodeDiff = 0.0
			for (s in 0 until nSteps) {
				val (ph, qArr, a) = buildInput(s, node)
				g.stepDirect(dt, ph, Quaternion.IDENTITY, qArr, a, proportions12 = NIKKI_PROPORTIONS_12)
				if (s >= 800) {
					g.copyVAnchorForTest(pertVA)
					val o = node * 3
					val dx = pertVA[o] - cleanVA[s][o]
					val dy = pertVA[o + 1] - cleanVA[s][o + 1]
					val dz = pertVA[o + 2] - cleanVA[s][o + 2]
					maxNodeDiff = max(maxNodeDiff, sqrt(dx * dx + dy * dy + dz * dz))
				}
			}
			maxSelfDiffGlobal = max(maxSelfDiffGlobal, maxNodeDiff)
			assertTrue(maxNodeDiff < 1e-12, "DAG self-feedback leak on node $node: $maxNodeDiff m/s (must be 0.000000)")
		}
		println("[HighDisturbanceTrackerFilterTest] Zero DAG self-feedback verified across all 9/9 nodes: maxDiff=$maxSelfDiffGlobal m/s")
	}

	@Test
	fun testMotionlessSquishHoldAndSmoothAutoRelease() {
		val dt = 0.005
		val wBuf = DoubleArray(9)
		val axZ = Vector3(0f, 0f, 1f)
		val axLth = Vector3(1f, 0.3f, 0.2f).unit()
		val axHp = Vector3(0f, 0.2f, 1f).unit()

		for ((targetNode, axisVec) in listOf(2 to axZ, 3 to axLth, 0 to axHp)) { // CHEST, L_THIGH, HIP
			val g = HighDisturbanceTrackerFilter()
			var minHoldW = 1.0
			val holdDeltas = ArrayList<Double>()
			var releaseW = 0.0

			for (s in 0 until 2200) { // 11.0 s @ 200 Hz
				val t = s * dt
				// Realistic C^2 smooth-step 0.15 s squish onset ramp at t=3.0s, static 5.0s hold at +55 deg, 0.15s release at t=8.0s
				val ramp: Double
				val dramp: Double
				val d2ramp: Double
				if (t in 3.0..3.15) {
					val u = (t - 3.0) / 0.15
					val s1 = sin(PI * u)
					val c1 = cos(PI * u)
					ramp = 0.5 * (1.0 - c1)
					dramp = (0.5 * PI / 0.15) * s1
					d2ramp = (0.5 * PI * PI / (0.15 * 0.15)) * c1
				} else if (t > 3.15 && t < 7.85) {
					ramp = 1.0
					dramp = 0.0
					d2ramp = 0.0
				} else if (t in 7.85..8.0) {
					val u = (t - 7.85) / 0.15
					val s1 = sin(PI * u)
					val c1 = cos(PI * u)
					ramp = 0.5 * (1.0 + c1)
					dramp = -(0.5 * PI / 0.15) * s1
					d2ramp = -(0.5 * PI * PI / (0.15 * 0.15)) * c1
				} else {
					ramp = 0.0
					dramp = 0.0
					d2ramp = 0.0
				}
				val qSquish = Quaternion.fromRotationVector(axisVec * Math.toRadians(55.0 * ramp).toFloat()).unit()
				val qIn = Array(9) { k -> if (k == targetNode) qSquish else Quaternion.IDENTITY }
				val aIn = DoubleArray(27)
				// Realistic rigid-body lever-arm tangential + centripetal poke accel (r = -10 cm front offset) + onset push
				val rWorld = qSquish.sandwich(Vector3(0f, 0f, -0.10f))
				val axW = qSquish.sandwich(axisVec)
				val angRad = Math.toRadians(55.0)
				val alphaW = axW * (angRad * d2ramp).toFloat()
				val omegaW = axW * (angRad * dramp).toFloat()
				val aPoke = alphaW.cross(rWorld) + omegaW.cross(omegaW.cross(rWorld))
				val push = 3.5 * exp(-0.5 * ((t - 3.08) / 0.06) * ((t - 3.08) / 0.06))
				val rel = 3.5 * exp(-0.5 * ((t - 7.92) / 0.06) * ((t - 7.92) / 0.06))
				aIn[targetNode * 3 + 0] = aPoke.x.toDouble()
				aIn[targetNode * 3 + 1] = aPoke.y.toDouble()
				aIn[targetNode * 3 + 2] = aPoke.z.toDouble() + push - rel
				g.stepDirect(dt, Vector3(0f, 1.60f, 0f), Quaternion.IDENTITY, qIn, aIn, proportions12 = NIKKI_PROPORTIONS_12)
				g.copyWeights(wBuf)
				if (t in 3.2..7.8) {
					minHoldW = minOf(minHoldW, wBuf[targetNode])
					holdDeltas.add(quatGeodesicDeg(g.getEffectiveSlotQuat(targetNode), Quaternion.IDENTITY))
				} else if (s == 2199) {
					releaseW = wBuf[targetNode]
				}
			}
			val holdMed = percentile(holdDeltas, 50.0)
			println(
				"[HighDisturbanceTrackerFilterTest] Motionless +55 deg squish node=$targetNode: " +
					"minHoldW=${"%.3f".format(minHoldW)}, holdMedErr=${"%.2f".format(holdMed)} deg, releaseW(t=+3s)=${"%.3f".format(releaseW)}",
			)
			assertTrue(minHoldW < 0.10, "Node $targetNode should damp strongly on +55 deg squish (got minW=$minHoldW)")
			assertTrue(holdMed <= 15.0, "Node $targetNode hold median residual must stay <= 15 deg (got $holdMed deg)")
			assertTrue(releaseW >= 0.90, "Node $targetNode must auto-release cleanly to >= 0.90 (got $releaseW)")
		}
	}

	@Test
	fun test6T7T9TTopologiesControllerArmsBoneStretchAndHardLaw4(@TempDir tmpDir: Path) {
		val dtNs = 5_000_000L

		fun runTopologyTest(name: String, includeWaist: Boolean, includeUpperArms: Boolean, includeControllers: Boolean) {
			val tHead = makeTracker(0, TrackerPosition.HEAD, hasPos = true, isHmd = true)
			val tHip = makeTracker(1, TrackerPosition.HIP)
			val tWaist = if (includeWaist) makeTracker(2, TrackerPosition.WAIST) else null
			val tChest = makeTracker(3, TrackerPosition.CHEST)
			val tLTh = makeTracker(4, TrackerPosition.LEFT_UPPER_LEG)
			val tRTh = makeTracker(5, TrackerPosition.RIGHT_UPPER_LEG)
			val tLSh = makeTracker(6, TrackerPosition.LEFT_LOWER_LEG)
			val tRSh = makeTracker(7, TrackerPosition.RIGHT_LOWER_LEG)
			val tLUa = if (includeUpperArms) makeTracker(8, TrackerPosition.LEFT_UPPER_ARM) else null
			val tRUa = if (includeUpperArms) makeTracker(9, TrackerPosition.RIGHT_UPPER_ARM) else null
			val tLHand = if (includeControllers) makeTracker(10, TrackerPosition.LEFT_HAND, hasPos = true) else null
			val tRHand = if (includeControllers) makeTracker(11, TrackerPosition.RIGHT_HAND, hasPos = true) else null

			val tList = listOfNotNull(tHead, tHip, tWaist, tChest, tLTh, tRTh, tLSh, tRSh, tLUa, tRUa, tLHand, tRHand)
			val hpm = HumanPoseManager(tList, NIKKI_OFFSETS)
			hpm.setToggle(SkeletonConfigToggles.EXTENDED_SPINE_MODEL, true)
			hpm.setToggle(SkeletonConfigToggles.EXTENDED_KNEE_MODEL, true)
			val skel = HumanSkeleton(hpm, tList)
			// Build dedicated IkHeadingManager pointing at temp YAML
			val mgr = skel.ikHeadingManager
			mgr.updateConfigPatch(autoHeadingEnabled = false, rigidSpineIkEnabled = true, poseDisagreementGuardEnabled = true)

			val tImuSlots = listOfNotNull(tHip, tWaist, tChest, tLTh, tRTh, tLSh, tRSh, tLUa, tRUa)
			var nowNs = 10_000_000_000L
			var maxErrMm = 0.0

			// Phase 1: 400 clean ticks (2.0 s)
			for (s in 0 until 400) {
				nowNs += dtNs
				tHead.position = Vector3(0f, 1.60f, 0f)
				tHead.setRotation(Quaternion.IDENTITY)
				for (t in tImuSlots) {
					t.setRotation(Quaternion.IDENTITY)
					t.setAcceleration(Vector3.NULL)
				}
				tLHand?.apply {
					position = Vector3(-0.25f, 1.25f, -0.25f)
					setRotation(Quaternion.IDENTITY)
				}
				tRHand?.apply {
					position = Vector3(0.25f, 1.25f, -0.25f)
					setRotation(Quaternion.IDENTITY)
				}
				skel.updatePose(nowNs)
				maxErrMm = max(maxErrMm, maxSkeletonBoneStretchMm(skel, includeUpperArms))
			}

			// Phase 2: Sudden +55 deg CHEST + L_TH poke (+ LUA poke under controller mode)
			val qPoke55 = Quaternion.fromRotationVector(Vector3(Math.toRadians(55.0).toFloat(), 0.2f, 0f)).unit()
			for (s in 0 until 80) {
				nowNs += dtNs
				tChest.setRotation(qPoke55)
				tLTh.setRotation(qPoke55)
				tLUa?.setRotation(qPoke55)
				skel.updatePose(nowNs)
				maxErrMm = max(maxErrMm, maxSkeletonBoneStretchMm(skel, includeUpperArms))
			}

			val wChest = mgr.highDisturbanceFilter.getSlotWeight(2)
			val wLth = mgr.highDisturbanceFilter.getSlotWeight(3)
			val chestBoneActual = (skel.chestBone.getGlobalRotation() * skel.chestBone.rotationOffset.inv()).unit()
			val chestBoneErrFromCleanDeg = quatGeodesicDeg(chestBoneActual, Quaternion.IDENTITY)
			val kneeActual = (skel.leftKneeTrackerBone.getGlobalRotation() * skel.leftKneeTrackerBone.rotationOffset.inv()).unit()
			val kneeDeltaVsRawDeg = quatGeodesicDeg(kneeActual, qPoke55)

			// Hard Law #4 check: raw trackers never mutated by HighDisturbanceTrackerFilter
			assertTrue(quatGeodesicDeg(tChest.getRotation(), qPoke55) < 1e-4, "$name Hard Law #4 violated on raw chest tracker")
			assertTrue(quatGeodesicDeg(tLTh.getRotation(), qPoke55) < 1e-4, "$name Hard Law #4 violated on raw thigh tracker")
			assertTrue(maxErrMm < 0.001, "$name Hard Law #1 bone stretch violation: $maxErrMm mm")
			assertTrue(wChest < 0.15, "$name CHEST must damp under +55 deg poke, got w=$wChest")
			assertTrue(wLth < 0.15, "$name L_TH must damp under +55 deg poke, got w=$wLth")
			assertTrue(chestBoneErrFromCleanDeg < 20.0, "$name chestBone must stay close to clean upright (< 20 deg, got $chestBoneErrFromCleanDeg)")
			assertTrue(kneeDeltaVsRawDeg > 15.0, "$name extended leftKneeTrackerBone must reflect damped thigh, not raw poke (diff=$kneeDeltaVsRawDeg deg)")
			if (includeControllers) {
				assertEquals(1.0, mgr.highDisturbanceFilter.getSlotWeight(7), 1e-6, "Controller-tracked L_UA must remain untouched by HighDisturbanceTrackerFilter")
				assertEquals(1.0, mgr.highDisturbanceFilter.getSlotWeight(8), 1e-6, "Controller-tracked R_UA must remain untouched by HighDisturbanceTrackerFilter")
			}
			println(
				"[HighDisturbanceTrackerFilterTest] Topology $name: maxBoneErr=${"%.6f".format(maxErrMm)} mm, " +
					"wCH=${"%.3f".format(wChest)}, wLTH=${"%.3f".format(wLth)}, chestBoneErr=${"%.2f".format(chestBoneErrFromCleanDeg)} deg, kneeDiffVsRaw=${"%.2f".format(kneeDeltaVsRawDeg)} deg",
			)
		}

		runTopologyTest("6T", includeWaist = false, includeUpperArms = false, includeControllers = false)
		runTopologyTest("7T", includeWaist = true, includeUpperArms = false, includeControllers = false)
		runTopologyTest("9T", includeWaist = true, includeUpperArms = true, includeControllers = false)
		runTopologyTest("9T_Controllers", includeWaist = true, includeUpperArms = true, includeControllers = true)
	}

	@Test
	fun testPauseTrackingZeroDriftAndResetCleanliness() {
		val tHead = makeTracker(0, TrackerPosition.HEAD, hasPos = true, isHmd = true)
		val tImus = arrayOf(
			makeTracker(1, TrackerPosition.HIP),
			makeTracker(2, TrackerPosition.WAIST),
			makeTracker(3, TrackerPosition.CHEST),
			makeTracker(4, TrackerPosition.LEFT_UPPER_LEG),
			makeTracker(5, TrackerPosition.RIGHT_UPPER_LEG),
			makeTracker(6, TrackerPosition.LEFT_LOWER_LEG),
			makeTracker(7, TrackerPosition.RIGHT_LOWER_LEG),
		)
		val tList = listOf(tHead) + tImus.toList()
		val hpm = HumanPoseManager(tList, NIKKI_OFFSETS)
		val skel = HumanSkeleton(hpm, tList)
		val mgr = skel.ikHeadingManager
		var nowNs = 20_000_000_000L

		repeat(200) {
			nowNs += 5_000_000L
			setQuietStandingPose(tHead, tImus)
			skel.updatePose(nowNs)
		}
		val qChestFrozen = skel.chestBone.getGlobalRotation()
		val qThighFrozen = skel.leftUpperLegBone.getGlobalRotation()

		// Pause tracking while smashing IMUs by +65 deg for 100 ticks -> < 1e-4 deg drift on body bones!
		skel.setPauseTracking(true, "junit")
		val qSmash = Math.toRadians(65.0).toFloat()
		repeat(100) {
			nowNs += 5_000_000L
			setQuietStandingPose(tHead, tImus, chestPitchRad = qSmash, lThighPitchRad = qSmash)
			skel.updatePose(nowNs)
			assertEquals(0, mgr.highDisturbanceFilter.latestDampedCount)
			assertFalse(mgr.highDisturbanceFilter.isActive)
			val dCh = quatGeodesicDeg(skel.chestBone.getGlobalRotation(), qChestFrozen)
			val dTh = quatGeodesicDeg(skel.leftUpperLegBone.getGlobalRotation(), qThighFrozen)
			assertTrue(dCh < 1e-4 && dTh < 1e-4, "Paused body bones moved: chest=$dCh deg, thigh=$dTh deg")
		}

		// Restore clean pose and unpause -> HighDisturbanceTrackerFilter resets cleanly with zero stuck hold
		setQuietStandingPose(tHead, tImus)
		skel.setPauseTracking(false, "junit")
		repeat(10) {
			nowNs += 5_000_000L
			setQuietStandingPose(tHead, tImus)
			skel.updatePose(nowNs)
		}
		assertEquals(1.0, mgr.highDisturbanceFilter.latestMinW, 1e-6)
		assertEquals(0, mgr.highDisturbanceFilter.latestDampedCount)

		// Verify disabled mode short-circuit leaves pose untouched even under +65 deg
		mgr.updateConfigPatch(poseDisagreementGuardEnabled = false)
		nowNs += 5_000_000L
		setQuietStandingPose(tHead, tImus, chestPitchRad = qSmash)
		skel.updatePose(nowNs)
		assertFalse(mgr.highDisturbanceFilter.enabled)
		assertFalse(mgr.highDisturbanceFilter.isActive)
		assertEquals(0, mgr.highDisturbanceFilter.latestDampedCount)
		mgr.shutdown()
	}
}

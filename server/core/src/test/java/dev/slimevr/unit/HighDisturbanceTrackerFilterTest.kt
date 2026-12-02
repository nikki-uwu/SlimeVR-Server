package dev.slimevr.unit

import dev.slimevr.config.FiltersConfig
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
import java.io.BufferedReader
import java.io.File
import java.io.InputStreamReader
import java.util.zip.GZIPInputStream
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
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
		private val FILE_065729 = File(
			"E:\\Development\\SlimeVR\\Inverse Kinematic Heading Recovery\\sessions_highrate\\rec_2026-11-27_065729.slimebin",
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

		private fun trainStrapOnSlice(
			file: File,
			t0: Double,
			t1: Double,
			stride: Int = 2,
		): OnlineTrackerPositionEstimator {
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

		private class FreshAgeSlice(
			val fresh: Array<BooleanArray>,
			val ageMs: Array<DoubleArray>,
			val hmdFresh: BooleanArray,
		)

		private fun extractFreshAndAge(sl: SlimebinTestCache.SlimebinSlice): FreshAgeSlice {
			val n = sl.t.size
			val fresh = Array(n) { k ->
				val flags = sl.flags[k]
				BooleanArray(9) { j -> (flags and (1 shl (15 + j))) != 0 }
			}
			val ageMs = Array(n) { k ->
				val src = sl.ageMsFlat[k]
				val fr = fresh[k]
				DoubleArray(9) { j ->
					if (fr[j]) {
						val age = src[j].toDouble()
						if (age >= 0.0) age else 0.0
					} else {
						1e9
					}
				}
			}
			val hmdFresh = BooleanArray(n) { k ->
				val hmdConn = (sl.flags[k] and (1 shl 12)) != 0
				val hAge = sl.hmdAgeMs[k].toDouble()
				hmdConn && hAge >= -0.5 && hAge <= 50.0
			}
			return FreshAgeSlice(fresh = fresh, ageMs = ageMs, hmdFresh = hmdFresh)
		}

		private fun flatToQuatArray(flat36: FloatArray): Array<Quaternion> = Array(9) { j ->
			val o = j * 4
			Quaternion(flat36[o + 3], flat36[o + 0], flat36[o + 1], flat36[o + 2]).unit()
		}

		private fun quatGeodesicDeg(a: Quaternion, b: Quaternion): Double {
			val na = sqrt(a.w.toDouble() * a.w + a.x.toDouble() * a.x + a.y.toDouble() * a.y + a.z.toDouble() * a.z)
			val nb = sqrt(b.w.toDouble() * b.w + b.x.toDouble() * b.x + b.y.toDouble() * b.y + b.z.toDouble() * b.z)
			val ia = if (na > 1e-12) 1.0 / na else 1.0
			val ib = if (nb > 1e-12) 1.0 / nb else 1.0
			val aw = a.w.toDouble() * ia
			val ax = a.x.toDouble() * ia
			val ay = a.y.toDouble() * ia
			val az = a.z.toDouble() * ia
			val bw = b.w.toDouble() * ib
			val bx = b.x.toDouble() * ib
			val by = b.y.toDouble() * ib
			val bz = b.z.toDouble() * ib
			val dot = abs(aw * bw + ax * bx + ay * by + az * bz).coerceIn(0.0, 1.0)
			val ex = aw * bx - ax * bw - ay * bz + az * by
			val ey = aw * by + ax * bz - ay * bw - az * bx
			val ez = aw * bz - ax * by + ay * bx - az * bw
			val sinHalf = sqrt(ex * ex + ey * ey + ez * ez)
			return 2.0 * atan2(sinHalf, dot) * RAD_TO_DEG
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
			trackRotDirection: Boolean = false,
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
			trackRotDirection = trackRotDirection,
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
					2 -> if (chestPitchRad != 0f) {
						Quaternion.fromRotationVector(Vector3(chestPitchRad, 0f, 0.25f * chestPitchRad))
					} else {
						qZero
					}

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
	fun testK9FinalPythonReferenceParity() {
		val stream = javaClass.getResourceAsStream("/k9_final_parity_fixture.tsv.gz")
		assertTrue(stream != null, "Missing /k9_final_parity_fixture.tsv.gz")

		val filter = HighDisturbanceTrackerFilter()
		val wBuf = DoubleArray(9)
		val freshAll = BooleanArray(9) { true }
		val aWorld = DoubleArray(27)
		val ageMs = DoubleArray(9)
		val qImu9 = Array(9) { Quaternion.IDENTITY }

		var prevT = 0.0
		var nFrames = 0
		var maxAngleErrDeg = 0.0
		var maxWeightErr = 0.0
		var minKotlinW = 1.0
		var dampedNodeFrames = 0

		BufferedReader(InputStreamReader(GZIPInputStream(stream!!), Charsets.US_ASCII)).use { br ->
			val header = br.readLine()
			assertTrue(header != null && header.startsWith("t_s\t"))
			var line = br.readLine()
			while (line != null) {
				if (line.isBlank()) {
					line = br.readLine()
					continue
				}
				val cols = line.split('\t')
				val tS = cols[0].toDouble()
				val rc = cols[1].toInt()
				val pHmd = Vector3(cols[2].toFloat(), cols[3].toFloat(), cols[4].toFloat())
				val qHmd = Quaternion(cols[8].toFloat(), cols[5].toFloat(), cols[6].toFloat(), cols[7].toFloat()).unit()

				var col = 9
				for (k in 0 until 9) {
					val qx = cols[col++].toFloat()
					val qy = cols[col++].toFloat()
					val qz = cols[col++].toFloat()
					val qw = cols[col++].toFloat()
					qImu9[k] = Quaternion(qw, qx, qy, qz).unit()
				}
				for (k in 0 until 27) {
					aWorld[k] = cols[col++].toDouble()
				}
				for (k in 0 until 9) {
					ageMs[k] = cols[col++].toDouble()
				}
				val refQ = Array(9) {
					val qx = cols[col++].toFloat()
					val qy = cols[col++].toFloat()
					val qz = cols[col++].toFloat()
					val qw = cols[col++].toFloat()
					Quaternion(qw, qx, qy, qz).unit()
				}
				val refW = DoubleArray(9) { cols[col++].toDouble() }

				val dtS = if (nFrames == 0) 0.0 else tS - prevT
				prevT = tS

				filter.stepDirect(
					dtS = dtS,
					pHmd = pHmd,
					qHmd = qHmd,
					qImu9 = qImu9,
					aWorld9x3 = aWorld,
					fresh9 = freshAll,
					hmdFresh = true,
					hasSeparateWaistFlag = true,
					hasLeftArmFlag = true,
					hasRightArmFlag = true,
					trackerPositionEstimator = null,
					proportions12 = NIKKI_PROPORTIONS_12,
					ageMs9 = ageMs,
					resetCounter = rc,
				)
				filter.copyWeights(wBuf)

				for (k in 0 until 9) {
					val errDeg = quatGeodesicDeg(filter.getEffectiveSlotQuat(k), refQ[k])
					maxAngleErrDeg = max(maxAngleErrDeg, errDeg)
					maxWeightErr = max(maxWeightErr, abs(wBuf[k] - refW[k]))
					minKotlinW = minOf(minKotlinW, wBuf[k])
					if (wBuf[k] < 0.99) dampedNodeFrames++
				}
				nFrames++
				line = br.readLine()
			}
		}

		println(
			"[HighDisturbanceTrackerFilterTest] Python K9_Final V2 parity ($nFrames frames): " +
				"maxAngleDiff=${"%.5f".format(maxAngleErrDeg)} deg, maxWeightDiff=${"%.5f".format(maxWeightErr)}, " +
				"minW=${"%.4f".format(minKotlinW)}, dampedNodeFrames=$dampedNodeFrames",
		)
		assertEquals(1100, nFrames)
		assertTrue(maxAngleErrDeg <= 0.1, "Kotlin vs Python K9_Final V2 parity exceeded 0.1 deg: $maxAngleErrDeg deg")
		assertTrue(maxWeightErr <= 0.01, "Kotlin vs Python weight parity exceeded 0.01: $maxWeightErr")
		assertTrue(minKotlinW < 0.05 && dampedNodeFrames > 100)
	}

	@Test
	fun test231106ChestPushAndClean3Parity() {
		assumeTrue(FILE_231106.exists(), "Local recording missing: ${FILE_231106.path}")
		val slPush = SlimebinTestCache.loadSlice(FILE_231106, 210.0, 440.0, stride = 1)
		val faPush = extractFreshAndAge(slPush)
		val slClean3 = SlimebinTestCache.loadSlice(FILE_231106, 610.0, 661.0, stride = 1)
		val faClean3 = extractFreshAndAge(slClean3)

		val strap = OnlineTrackerPositionEstimator()
		val guard = HighDisturbanceTrackerFilter()
		val wBuf = DoubleArray(9)
		val phArr = DoubleArray(3)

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
		var maxStepB1Deg = 0.0
		var prevChEst: Quaternion? = null

		for (k in slPush.t.indices) {
			val dt = if (k == 0) 0.0 else (slPush.t[k] - slPush.t[k - 1]).coerceIn(1e-4, 0.05)
			val qArr = flatToQuatArray(slPush.qAdjFlat[k])
			phArr[0] = slPush.pHmd[k].x.toDouble()
			phArr[1] = slPush.pHmd[k].y.toDouble()
			phArr[2] = slPush.pHmd[k].z.toDouble()
			strap.stepDirect(if (k == 0) 0.006 else dt, slPush.aWorldAll[k], slPush.rAdjAll[k], phArr)
			guard.stepDirect(
				dtS = dt,
				pHmd = slPush.pHmd[k],
				qHmd = slPush.qHmd[k],
				qImu9 = qArr,
				aWorld9x3 = slPush.aWorldAll[k],
				fresh9 = faPush.fresh[k],
				hmdFresh = faPush.hmdFresh[k],
				hasSeparateWaistFlag = true,
				hasLeftArmFlag = true,
				hasRightArmFlag = true,
				trackerPositionEstimator = strap,
				proportions12 = NIKKI_PROPORTIONS_12,
				ageMs9 = faPush.ageMs[k],
				resetCounter = slPush.rc[k],
			)
			guard.copyWeights(wBuf)
			val ts = slPush.t[k]
			val qWaEst = guard.getEffectiveSlotQuat(1)
			val qChEst = guard.getEffectiveSlotQuat(2)
			val dRaw = quatGeodesicDeg((qArr[1].inv() * qArr[2]).unit(), qRelBase)
			val dEst = quatGeodesicDeg((qWaEst.inv() * qChEst).unit(), qRelBase)

			if (ts in 374.5..382.5) {
				rawBurst1.add(dRaw)
				estBurst1.add(dEst)
				minWPush = minOf(minWPush, wBuf[2])
				val prevCh = prevChEst
				if (prevCh != null) {
					maxStepB1Deg = max(maxStepB1Deg, quatGeodesicDeg(qChEst, prevCh))
				}
			} else if (ts in 386.0..399.0) {
				rawBurst2.add(dRaw)
				estBurst2.add(dEst)
				minWPush = minOf(minWPush, wBuf[2])
			} else if (ts in 402.0..415.0) {
				tailMinW = minOf(tailMinW, wBuf[2])
			}
			prevChEst = qChEst
		}

		val rawB1P95 = percentile(rawBurst1, 95.0)
		val estB1P95 = percentile(estBurst1, 95.0)
		val rawB2P95 = percentile(rawBurst2, 95.0)
		val estB2P95 = percentile(estBurst2, 95.0)
		val cutB1Pct = 100.0 * (rawB1P95 - estB1P95) / rawB1P95
		val cutB2Pct = 100.0 * (rawB2P95 - estB2P95) / rawB2P95

		// Clean3 [620..660 s] on same session must have 0% false triggers and 0.000 deg excursion
		guard.reset()
		var clean3Trig = 0
		var clean3Total = 0
		var clean3MaxDelta = 0.0
		var clean3MinW = 1.0
		for (k in slClean3.t.indices) {
			val dt = if (k == 0) 0.0 else (slClean3.t[k] - slClean3.t[k - 1]).coerceIn(1e-4, 0.05)
			val qArr = flatToQuatArray(slClean3.qAdjFlat[k])
			phArr[0] = slClean3.pHmd[k].x.toDouble()
			phArr[1] = slClean3.pHmd[k].y.toDouble()
			phArr[2] = slClean3.pHmd[k].z.toDouble()
			strap.stepDirect(if (k == 0) 0.006 else dt, slClean3.aWorldAll[k], slClean3.rAdjAll[k], phArr)
			guard.stepDirect(
				dtS = dt,
				pHmd = slClean3.pHmd[k],
				qHmd = slClean3.qHmd[k],
				qImu9 = qArr,
				aWorld9x3 = slClean3.aWorldAll[k],
				fresh9 = faClean3.fresh[k],
				hmdFresh = faClean3.hmdFresh[k],
				trackerPositionEstimator = strap,
				proportions12 = NIKKI_PROPORTIONS_12,
				ageMs9 = faClean3.ageMs[k],
				resetCounter = slClean3.rc[k],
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
				"Burst1 CH vs WA p95=${"%.1f".format(rawB1P95)}->${"%.1f".format(estB1P95)} deg (${"%.1f".format(cutB1Pct)}% cut, maxStep=${"%.2f".format(maxStepB1Deg)} deg/f), " +
				"Burst2 p95=${"%.1f".format(rawB2P95)}->${"%.1f".format(estB2P95)} deg (${"%.1f".format(cutB2Pct)}% cut), " +
				"minW=${"%.3f".format(minWPush)}, tailMinW=${"%.3f".format(tailMinW)}, " +
				"Clean3 trig=$clean3Trig/$clean3Total (minW=${"%.3f".format(clean3MinW)}, maxDelta=${"%.4f".format(clean3MaxDelta)} deg)",
		)

		assertTrue(rawB1P95 > 18.0 && cutB1Pct >= 50.0 && estB1P95 <= 12.0, "Burst1 failed: $rawB1P95 -> $estB1P95 deg ($cutB1Pct%)")
		assertTrue(maxStepB1Deg <= 2.5, "Burst1 step must stay smooth <= 2.5 deg/f, got $maxStepB1Deg deg/f")
		assertTrue(rawB2P95 > 25.0 && cutB2Pct >= 50.0 && estB2P95 <= 15.0, "Burst2 failed: $rawB2P95 -> $estB2P95 deg ($cutB2Pct%)")
		assertTrue(minWPush < 0.05, "Expected strong chest damping minW < 0.05, got $minWPush")
		assertTrue(tailMinW >= 0.85, "Expected clean chest push release >= 0.85 by 402 s, got $tailMinW")
		assertEquals(0, clean3Trig, "Clean3_BendsSkiWalk must have 0 false triggers, got $clean3Trig")
		assertTrue(clean3MaxDelta < 0.05, "Clean3 max delta must stay near 0 deg, got $clean3MaxDelta deg")
	}

	@Test
	fun test065729LyingProppedAndTapDetectionZeroLock() {
		assumeTrue(FILE_065729.exists(), "Local recording missing: ${FILE_065729.path}")
		// Train strap on upright walking span [620..900 s] in rc=0
		val strap = trainStrapOnSlice(FILE_065729, 620.0, 900.0, stride = 2)
		// Replay full lying/propped/TapDetection range [1170..2210 s] covering P3..P9 + rc=0->1->2
		val sl = SlimebinTestCache.loadSlice(FILE_065729, 1170.0, 2210.0, stride = 1)
		val fa = extractFreshAndAge(sl)

		val guard = HighDisturbanceTrackerFilter()
		val wBuf = DoubleArray(9)
		var lockedS = 0.0
		var maxExcursionDeg = 0.0
		var maxPreResetCollapseDeg = 0.0
		var minW = 1.0

		for (k in sl.t.indices) {
			val rawDt = if (k == 0) 0.0 else (sl.t[k] - sl.t[k - 1])
			val dt = if (k == 0) 0.0 else rawDt.coerceIn(1e-4, 0.25)
			val qArr = flatToQuatArray(sl.qAdjFlat[k])
			guard.stepDirect(
				dtS = dt,
				pHmd = sl.pHmd[k],
				qHmd = sl.qHmd[k],
				qImu9 = qArr,
				aWorld9x3 = sl.aWorldAll[k],
				fresh9 = fa.fresh[k],
				hmdFresh = fa.hmdFresh[k],
				trackerPositionEstimator = strap,
				proportions12 = NIKKI_PROPORTIONS_12,
				ageMs9 = fa.ageMs[k],
				resetCounter = sl.rc[k],
			)
			guard.copyWeights(wBuf)
			val ts = sl.t[k]
			val inPin = (ts in 1180.0..1246.0) || (ts in 1664.0..2083.5) || (ts in 2165.5..2207.5)
			if (inPin) {
				var frameDist = false
				for (n in 0 until 9) {
					minW = minOf(minW, wBuf[n])
					val d = quatGeodesicDeg(guard.getEffectiveSlotQuat(n), qArr[n])
					maxExcursionDeg = max(maxExcursionDeg, d)
					if (ts in 2075.0..2084.0) {
						maxPreResetCollapseDeg = max(maxPreResetCollapseDeg, d)
					}
					if (wBuf[n] < 0.85 || d > 1.5) frameDist = true
				}
				if (frameDist && k > 0) lockedS += rawDt.coerceIn(0.0, 0.10)
			}
		}

		println(
			"[HighDisturbanceTrackerFilterTest] 065729 P3..P9 lying/propped/TapDetection: " +
				"lockedS=${"%.3f".format(lockedS)} s, maxExc=${"%.3f".format(maxExcursionDeg)} deg, " +
				"preResetCollapseMax=${"%.3f".format(maxPreResetCollapseDeg)} deg, minW=${"%.3f".format(minW)}",
		)
		assertTrue(lockedS < 0.05, "065729 lying/propped/TapDetection must have 0.00 s false locks, got $lockedS s")
		assertTrue(maxExcursionDeg < 1.5, "065729 max excursion must stay < 1.5 deg (no 41 deg collapse!), got $maxExcursionDeg deg")
	}

	@Test
	fun test025130ChestPokeAndLthWiggleParity() {
		assumeTrue(FILE_025130.exists(), "Local recording missing: ${FILE_025130.path}")
		val sl = SlimebinTestCache.loadSlice(FILE_025130, 285.0, 560.0, stride = 1)
		val fa = extractFreshAndAge(sl)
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
			val dt = if (k == 0) 0.0 else (sl.t[k] - sl.t[k - 1]).coerceIn(1e-4, 0.05)
			val qArr = flatToQuatArray(sl.qAdjFlat[k])
			phArr[0] = sl.pHmd[k].x.toDouble()
			phArr[1] = sl.pHmd[k].y.toDouble()
			phArr[2] = sl.pHmd[k].z.toDouble()
			strap.stepDirect(if (k == 0) 0.006 else dt, sl.aWorldAll[k], sl.rAdjAll[k], phArr)
			guard.stepDirect(
				dtS = dt,
				pHmd = sl.pHmd[k],
				qHmd = sl.qHmd[k],
				qImu9 = qArr,
				aWorld9x3 = sl.aWorldAll[k],
				fresh9 = fa.fresh[k],
				hmdFresh = fa.hmdFresh[k],
				trackerPositionEstimator = strap,
				proportions12 = NIKKI_PROPORTIONS_12,
				ageMs9 = fa.ageMs[k],
				resetCounter = sl.rc[k],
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

		assertTrue(rawLthP95 > 30.0 && estLthP95 < rawLthP95 - 10.0 && estLthP95 <= 35.0, "025130 L_TH wiggle failed: $rawLthP95 -> $estLthP95")
		assertTrue(minWLth < 0.05, "Expected L_TH minW < 0.05, got $minWLth")
		assertTrue(rawChP95 > 30.0 && estChP95 < rawChP95 - 10.0 && estChP95 <= 28.0, "025130 CHEST poke1 failed: $rawChP95 -> $estChP95")
		assertTrue(minWCh < 0.05, "Expected CHEST minW < 0.05, got $minWCh")
	}

	@Test
	fun test031027DriftedSitFalseTriggerImmunity() {
		assumeTrue(FILE_031027.exists(), "Local recording missing: ${FILE_031027.path}")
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

		val sl = SlimebinTestCache.loadSlice(FILE_031027, 815.0, 900.0, stride = 1)
		val fa = extractFreshAndAge(sl)
		val guard = HighDisturbanceTrackerFilter()
		val wBuf = DoubleArray(9)
		val dBuf = DoubleArray(9)
		val aBuf = DoubleArray(9)
		var sitOnsetTriggers = 0
		var sitOnsetSamples = 0
		var sitMinW = 1.0
		var sitMaxDelta = 0.0
		var maxD = 0.0
		var maxA = 0.0

		for (k in sl.t.indices) {
			val dt = if (k == 0) 0.0 else (sl.t[k] - sl.t[k - 1]).coerceIn(1e-4, 0.05)
			val qArr = flatToQuatArray(sl.qAdjFlat[k])
			guard.stepDirect(
				dtS = dt,
				pHmd = sl.pHmd[k],
				qHmd = sl.qHmd[k],
				qImu9 = qArr,
				aWorld9x3 = sl.aWorldAll[k],
				fresh9 = fa.fresh[k],
				hmdFresh = fa.hmdFresh[k],
				trackerPositionEstimator = strap,
				proportions12 = NIKKI_PROPORTIONS_12,
				ageMs9 = fa.ageMs[k],
				resetCounter = sl.rc[k],
			)
			guard.copyWeights(wBuf)
			guard.copyDNodes(dBuf)
			guard.copyRAccs(aBuf)
			if (sl.t[k] in 876.0..895.0) {
				sitOnsetSamples++
				for (n in 0 until 9) {
					maxD = max(maxD, dBuf[n])
					maxA = max(maxA, aBuf[n])
					sitMinW = minOf(sitMinW, wBuf[n])
					if (wBuf[n] < 0.85) sitOnsetTriggers++
					sitMaxDelta = max(sitMaxDelta, quatGeodesicDeg(guard.getEffectiveSlotQuat(n), qArr[n]))
				}
			}
		}

		println(
			"[HighDisturbanceTrackerFilterTest] 031027 SitOnset2 [876..895 s]: " +
				"samples=$sitOnsetSamples, trig(<0.85)=$sitOnsetTriggers, minW=${"%.3f".format(sitMinW)}, " +
				"maxD=${"%.3f".format(maxD)} maxA=${"%.3f".format(maxA)} maxDelta=${"%.3f".format(sitMaxDelta)} deg",
		)
		assertTrue(sitOnsetSamples >= 1000)
		assertEquals(0, sitOnsetTriggers, "031027 drifted SitOnset2 must trigger 0 false interventions (got $sitOnsetTriggers)")
		assertTrue(sitMinW >= 0.99, "Expected 031027 SitOnset2 minW >= 0.99, got $sitMinW")
		assertTrue(sitMaxDelta < 0.05, "Expected 031027 SitOnset2 maxDelta < 0.05 deg, got $sitMaxDelta")
	}

	@Test
	fun test105837CleanWalkZeroLagPassThrough() {
		assumeTrue(FILE_105837.exists(), "Local recording missing: ${FILE_105837.path}")
		val strap = trainStrapOnSlice(FILE_105837, 15.0, 115.0)
		val sl = SlimebinTestCache.loadSlice(FILE_105837, 145.0, 266.0, stride = 1)
		val fa = extractFreshAndAge(sl)
		val guard = HighDisturbanceTrackerFilter()
		val wBuf = DoubleArray(9)
		val phArr = DoubleArray(3)
		var triggers = 0
		var totalNodeFrames = 0
		var maxDeltaDeg = 0.0
		var minW = 1.0

		for (k in sl.t.indices) {
			val dt = if (k == 0) 0.0 else (sl.t[k] - sl.t[k - 1]).coerceIn(1e-4, 0.05)
			val qArr = flatToQuatArray(sl.qAdjFlat[k])
			phArr[0] = sl.pHmd[k].x.toDouble()
			phArr[1] = sl.pHmd[k].y.toDouble()
			phArr[2] = sl.pHmd[k].z.toDouble()
			strap.stepDirect(if (k == 0) 0.006 else dt, sl.aWorldAll[k], sl.rAdjAll[k], phArr)
			guard.stepDirect(
				dtS = dt,
				pHmd = sl.pHmd[k],
				qHmd = sl.qHmd[k],
				qImu9 = qArr,
				aWorld9x3 = sl.aWorldAll[k],
				fresh9 = fa.fresh[k],
				hmdFresh = fa.hmdFresh[k],
				trackerPositionEstimator = strap,
				proportions12 = NIKKI_PROPORTIONS_12,
				ageMs9 = fa.ageMs[k],
				resetCounter = sl.rc[k],
			)
			guard.copyWeights(wBuf)
			if (sl.t[k] >= 152.0) {
				for (n in 0 until 9) {
					totalNodeFrames++
					minW = minOf(minW, wBuf[n])
					if (wBuf[n] < 0.85) triggers++
					val d = quatGeodesicDeg(guard.getEffectiveSlotQuat(n), qArr[n])
					assertTrue(d.isFinite())
					maxDeltaDeg = max(maxDeltaDeg, d)
				}
			}
		}

		println(
			"[HighDisturbanceTrackerFilterTest] 105837 Clean Walk [152..266 s]: " +
				"trig=$triggers/$totalNodeFrames, maxDelta=${"%.5f".format(maxDeltaDeg)} deg, minW=${"%.3f".format(minW)}",
		)
		assertEquals(0, triggers, "Clean walk trigger count must be 0, got $triggers")
		assertTrue(maxDeltaDeg < 0.01, "Clean walk exact bypass delta must be < 0.01 deg, got $maxDeltaDeg deg")
	}

	@Test
	fun testMidSprintStartAndResetCounterBumpless() {
		// Cold start directly in the middle of fast sinusoidal sprinting (~450 deg/s thigh/shin swing)
		// followed by a mid-stride discrete +35 deg yaw reset via onYawOrRecenterReset().
		val dt = 0.006
		val nSteps = 400 // 2.4 s
		val guard = HighDisturbanceTrackerFilter()
		val wBuf = DoubleArray(9)
		var maxColdStartErrDeg = 0.0
		var maxPostResetErrDeg = 0.0
		val qYawJump = Quaternion.fromRotationVector(Vector3(0f, Math.toRadians(35.0).toFloat(), 0f)).unit()

		val freq = 2.0 * PI * 1.8 // fast 1.8 Hz stride (~650 deg/s peak)
		val ampTh = 0.90
		val ampSh = 1.15
		val ul = NIKKI_PROPORTIONS_12[9]
		val lCh = NIKKI_PROPORTIONS_12[2] + NIKKI_PROPORTIONS_12[3]
		val lWa = NIKKI_PROPORTIONS_12[4]
		val lHi = NIKKI_PROPORTIONS_12[5]
		val wh = 0.5 * NIKKI_PROPORTIONS_12[6]
		val ll = NIKKI_PROPORTIONS_12[10]

		fun evalCoherentKinematics(t: Double, applyYawJump: Boolean): Triple<Vector3, Array<Quaternion>, DoubleArray> {
			// Rigid-body consistent world accelerations at IMU centers via central difference of exact FK
			fun evalPosAt(tau: Double): Pair<Array<Quaternion>, DoubleArray> {
				val thL = ampTh * sin(freq * tau)
				val thR = -ampTh * sin(freq * tau)
				val shL = ampSh * sin(freq * tau - 0.6)
				val shR = -ampSh * sin(freq * tau - 0.6)
				val trunkSway = 0.12 * sin(freq * tau)
				val qRoot = if (applyYawJump) qYawJump else Quaternion.IDENTITY

				val qArr = Array(9) { k ->
					val qLoc = when (k) {
						0, 1, 2 -> Quaternion.fromRotationVector(Vector3(trunkSway.toFloat(), 0f, 0f))
						3 -> Quaternion.fromRotationVector(Vector3(thL.toFloat(), 0f, 0f))
						4 -> Quaternion.fromRotationVector(Vector3(thR.toFloat(), 0f, 0f))
						5 -> Quaternion.fromRotationVector(Vector3(shL.toFloat(), 0f, 0f))
						6 -> Quaternion.fromRotationVector(Vector3(shR.toFloat(), 0f, 0f))
						else -> Quaternion.fromRotationVector(Vector3(trunkSway.toFloat(), 0f, 0f))
					}
					(qRoot * qLoc).unit()
				}
				// Compute exact IMU centers from fixed C7 origin
				val c7 = Vector3(0f, 1.45f + (0.04 * cos(2.0 * freq * tau)).toFloat(), 0f)
				val rCh = qArr[2]
				val t12 = c7 + rCh.sandwich(Vector3(0f, -lCh.toFloat(), 0f))
				val l5 = t12 + qArr[1].sandwich(Vector3(0f, -lWa.toFloat(), 0f))
				val hpT = l5 + qArr[0].sandwich(Vector3(0f, -lHi.toFloat(), 0f))
				val lHip = hpT + qArr[0].sandwich(Vector3(-wh.toFloat(), 0f, 0f))
				val rHip = hpT + qArr[0].sandwich(Vector3(wh.toFloat(), 0f, 0f))
				val lK = lHip + qArr[3].sandwich(Vector3(0f, -ul.toFloat(), 0f))
				val rK = rHip + qArr[4].sandwich(Vector3(0f, -ul.toFloat(), 0f))

				val pImu = DoubleArray(27)
				fun setCenter(slot: Int, pos: Vector3) {
					pImu[slot * 3 + 0] = pos.x.toDouble()
					pImu[slot * 3 + 1] = pos.y.toDouble()
					pImu[slot * 3 + 2] = pos.z.toDouble()
				}
				setCenter(0, hpT + qArr[0].sandwich(Vector3(0f, (0.5 * lHi).toFloat(), 0f)))
				setCenter(1, l5 + qArr[1].sandwich(Vector3(0f, (0.5 * lWa).toFloat(), 0f)))
				setCenter(2, t12 + rCh.sandwich(Vector3(0f, (0.5 * lCh).toFloat(), 0f)))
				setCenter(3, lHip + qArr[3].sandwich(Vector3(0f, (-0.5 * ul).toFloat(), 0f)))
				setCenter(4, rHip + qArr[4].sandwich(Vector3(0f, (-0.5 * ul).toFloat(), 0f)))
				setCenter(5, lK + qArr[5].sandwich(Vector3(0f, (-0.5 * ll).toFloat(), 0f)))
				setCenter(6, rK + qArr[6].sandwich(Vector3(0f, (-0.5 * ll).toFloat(), 0f)))
				setCenter(7, c7 + rCh.sandwich(Vector3((-0.5 * NIKKI_PROPORTIONS_12[7]).toFloat(), (-0.25 * lCh).toFloat(), 0f)) + qArr[7].sandwich(Vector3(0f, (-0.5 * NIKKI_PROPORTIONS_12[11]).toFloat(), 0f)))
				setCenter(8, c7 + rCh.sandwich(Vector3((0.5 * NIKKI_PROPORTIONS_12[7]).toFloat(), (-0.25 * lCh).toFloat(), 0f)) + qArr[8].sandwich(Vector3(0f, (-0.5 * NIKKI_PROPORTIONS_12[11]).toFloat(), 0f)))
				return Pair(qArr, pImu)
			}

			val eps = 0.001
			val (qNow, pNow) = evalPosAt(t)
			val (_, pM) = evalPosAt(t - eps)
			val (_, pP) = evalPosAt(t + eps)
			val a = DoubleArray(27)
			for (j in 0 until 27) {
				a[j] = (pP[j] - 2.0 * pNow[j] + pM[j]) / (eps * eps)
			}
			val c7 = Vector3(0f, 1.45f + (0.04 * cos(2.0 * freq * t)).toFloat(), 0f)
			val qh = if (applyYawJump) qYawJump else Quaternion.IDENTITY
			val pHmd = c7 + qh.sandwich(Vector3(0f, NIKKI_PROPORTIONS_12[1].toFloat(), -NIKKI_PROPORTIONS_12[0].toFloat()))
			return Triple(pHmd, qNow, a)
		}

		for (s in 0 until nSteps) {
			val t = 0.14 + s * dt // cold start right at peak angular velocity
			val postReset = s >= 200
			if (s == 200) {
				guard.onYawOrRecenterReset()
			}
			val (ph, qArr, a) = evalCoherentKinematics(t, postReset)
			val qh = if (postReset) qYawJump else Quaternion.IDENTITY
			guard.stepDirect(
				dtS = if (s == 0) 0.0 else dt,
				pHmd = ph,
				qHmd = qh,
				qImu9 = qArr,
				aWorld9x3 = a,
				proportions12 = NIKKI_PROPORTIONS_12,
			)
			guard.copyWeights(wBuf)
			for (n in 0 until 9) {
				val err = quatGeodesicDeg(guard.getEffectiveSlotQuat(n), qArr[n])
				if (s < 200) {
					maxColdStartErrDeg = max(maxColdStartErrDeg, err)
				} else {
					maxPostResetErrDeg = max(maxPostResetErrDeg, err)
				}
			}
		}

		println(
			"[HighDisturbanceTrackerFilterTest] Mid-sprint cold-start & reset: " +
				"maxColdErr=${"%.4f".format(maxColdStartErrDeg)} deg, maxPostResetErr=${"%.4f".format(maxPostResetErrDeg)} deg",
		)
		assertTrue(maxColdStartErrDeg <= 0.1, "Cold-start mid-sprint spike detected: $maxColdStartErrDeg deg")
		assertTrue(maxPostResetErrDeg <= 0.1, "Post-reset mid-sprint spike detected: $maxPostResetErrDeg deg")
	}

	@Test
	fun test6TParityAndStalePacketImmunity() {
		// 1. 6T (!hasSeparateWaist): clean pass-through + CHEST poke rejection + 0.30 virtual waist
		val dt = 0.005
		val g6 = HighDisturbanceTrackerFilter()
		val wBuf = DoubleArray(9)
		val qPoke = Quaternion.fromRotationVector(Vector3(Math.toRadians(45.0).toFloat(), 0.2f, 0f)).unit()
		var clean6MaxErr = 0.0
		var minChW = 1.0
		var maxChDampedDeg = 0.0

		for (s in 0 until 600) {
			val qIn = Array(9) { k ->
				if (s in 300..360 && k == 2) qPoke else Quaternion.IDENTITY
			}
			val aIn = DoubleArray(27)
			if (s in 298..304) {
				aIn[2 * 3 + 2] = 6.0
			}
			g6.stepDirect(
				dtS = if (s == 0) 0.0 else dt,
				pHmd = Vector3(0f, 1.60f, 0f),
				qHmd = Quaternion.IDENTITY,
				qImu9 = qIn,
				aWorld9x3 = aIn,
				hasSeparateWaistFlag = false,
				hasLeftArmFlag = false,
				hasRightArmFlag = false,
				proportions12 = NIKKI_PROPORTIONS_12,
			)
			g6.copyWeights(wBuf)
			if (s in 50..290) {
				for (n in intArrayOf(0, 1, 2, 3, 4, 5, 6)) {
					clean6MaxErr = max(clean6MaxErr, quatGeodesicDeg(g6.getEffectiveSlotQuat(n), Quaternion.IDENTITY))
				}
			} else if (s in 305..355) {
				minChW = minOf(minChW, wBuf[2])
				maxChDampedDeg = max(maxChDampedDeg, quatGeodesicDeg(g6.getEffectiveSlotQuat(2), Quaternion.IDENTITY))
			}
		}
		assertTrue(clean6MaxErr < 0.01, "6T clean pass-through violated: $clean6MaxErr deg")
		assertTrue(minChW < 0.10, "6T CHEST poke failed to damp: minW=$minChW")
		assertTrue(maxChDampedDeg < 20.0, "6T CHEST excursion too large under +45 deg poke: $maxChDampedDeg deg")

		// 2. Stale packet immunity: 35 ms stale age (> 20 ms) + bogus burst mutes node for 65 ms (s=160..180)
		val gStale = HighDisturbanceTrackerFilter()
		val ageBuf = DoubleArray(9) { 4.0 }
		var maxStaleMuteExcursion = 0.0
		var maxPostMuteExcursion = 0.0
		for (s in 0 until 260) {
			val qIn = Array(9) { Quaternion.IDENTITY }
			val aIn = DoubleArray(27)
			ageBuf.fill(4.0)
			if (s in 160..168) {
				// Stale Wi-Fi burst with corrupted accel & orientation
				ageBuf[2] = 35.0
				qIn[2] = Quaternion.fromRotationVector(Vector3(0.4f, 0f, 0f)).unit()
				aIn[2 * 3 + 2] = 12.0
			}
			gStale.stepDirect(
				dtS = if (s == 0) 0.0 else dt,
				pHmd = Vector3(0f, 1.60f, 0f),
				qHmd = Quaternion.IDENTITY,
				qImu9 = qIn,
				aWorld9x3 = aIn,
				proportions12 = NIKKI_PROPORTIONS_12,
				ageMs9 = ageBuf,
			)
			if (s in 160..180) {
				assertFalse(gStale.isSlotDamped(2), "Stale/65 ms mute window must keep node undamped at step $s")
				assertEquals(1.0, gStale.getSlotWeight(2), 1e-6)
				maxStaleMuteExcursion = max(maxStaleMuteExcursion, quatGeodesicDeg(gStale.getEffectiveSlotQuat(2), qIn[2]))
			} else if (s in 181..190) {
				maxPostMuteExcursion = max(maxPostMuteExcursion, quatGeodesicDeg(gStale.getEffectiveSlotQuat(2), qIn[2]))
			}
		}
		assertTrue(maxStaleMuteExcursion < 0.01, "65 ms post-stale mute failed to ignore stale packet: $maxStaleMuteExcursion deg")
		assertTrue(maxPostMuteExcursion < 0.10, "Post-mute residual excursion exceeded 0.10 deg: $maxPostMuteExcursion deg")
	}

	@Test
	fun testZeroUpstreamMutationAndStrictCausality() {
		val dt = 0.005
		val nSteps = 900
		val qPert = Quaternion.fromRotationVector(Vector3(Math.toRadians(65.0).toFloat(), 0.2f, -0.15f)).unit()

		fun buildInput(step: Int, injectFutureFrom: Int): Triple<Vector3, Array<Quaternion>, DoubleArray> {
			val t = step * dt
			val ph = Vector3(0.04f * sin(2.5 * t).toFloat(), (1.60 + 0.02 * cos(5.0 * t)).toFloat(), (0.18 * t).toFloat())
			val qArr = Array(9) { k ->
				val base = Quaternion.fromRotationVector(
					Vector3(
						(0.16 * sin(2.5 * t + k * 0.2)).toFloat(),
						(0.08 * cos(1.7 * t)).toFloat(),
						(0.05 * sin(3.1 * t)).toFloat(),
					),
				).unit()
				if (step >= injectFutureFrom && k in 1..3) (base * qPert).unit() else base
			}
			val a = DoubleArray(27)
			for (k in 0 until 9) {
				a[k * 3 + 0] = -0.25 * sin(2.5 * t)
				a[k * 3 + 1] = -0.45 * cos(5.0 * t)
				a[k * 3 + 2] = if (step >= injectFutureFrom && k in 1..3) 8.0 else 0.0
			}
			return Triple(ph, qArr, a)
		}

		val cleanGuard = HighDisturbanceTrackerFilter()
		val cleanQ = Array(nSteps) { Array(9) { Quaternion.IDENTITY } }
		for (s in 0 until nSteps) {
			val (ph, qArr, a) = buildInput(s, nSteps + 1)
			cleanGuard.stepDirect(if (s == 0) 0.0 else dt, ph, Quaternion.IDENTITY, qArr, a, proportions12 = NIKKI_PROPORTIONS_12)
			for (k in 0 until 9) cleanQ[s][k] = cleanGuard.getEffectiveSlotQuat(k)
		}

		val futGuard = HighDisturbanceTrackerFilter()
		var maxCausalLeakDeg = 0.0
		for (s in 0 until nSteps) {
			val (ph, qArr, a) = buildInput(s, 600)
			futGuard.stepDirect(if (s == 0) 0.0 else dt, ph, Quaternion.IDENTITY, qArr, a, proportions12 = NIKKI_PROPORTIONS_12)
			if (s < 600) {
				for (k in 0 until 9) {
					maxCausalLeakDeg = max(maxCausalLeakDeg, quatGeodesicDeg(futGuard.getEffectiveSlotQuat(k), cleanQ[s][k]))
				}
			}
		}
		assertTrue(maxCausalLeakDeg < 1e-6, "Strict 0 ms causality violated: $maxCausalLeakDeg deg")
	}

	@Test
	fun testMotionlessSquishHoldAndSmoothAutoRelease() {
		val dt = 0.005
		val wBuf = DoubleArray(9)
		val axZ = Vector3(0f, 0f, 1f)
		val axLth = Vector3(1f, 0.3f, 0.2f).unit()
		val axHp = Vector3(0f, 0.2f, 1f).unit()

		for ((targetNode, axisVec) in listOf(2 to axZ, 3 to axLth, 0 to axHp)) {
			val g = HighDisturbanceTrackerFilter()
			var minHoldW = 1.0
			val earlyHoldDeltas = ArrayList<Double>()
			var releaseMaxStepDeg = 0.0
			var releaseW = 0.0
			var prevEst = Quaternion.IDENTITY

			for (s in 0 until 2400) { // 12.0 s @ 200 Hz
				val t = s * dt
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
				g.stepDirect(if (s == 0) 0.0 else dt, Vector3(0f, 1.60f, 0f), Quaternion.IDENTITY, qIn, aIn, proportions12 = NIKKI_PROPORTIONS_12)
				g.copyWeights(wBuf)
				val curEst = g.getEffectiveSlotQuat(targetNode)
				if (t in 3.15..4.25) {
					minHoldW = minOf(minHoldW, wBuf[targetNode])
					earlyHoldDeltas.add(quatGeodesicDeg(curEst, Quaternion.IDENTITY))
				} else if (t in 7.80..9.20) {
					releaseMaxStepDeg = max(releaseMaxStepDeg, quatGeodesicDeg(curEst, prevEst))
				} else if (s == 2399) {
					releaseW = wBuf[targetNode]
				}
				prevEst = curEst
			}
			val hold1sMed = percentile(earlyHoldDeltas, 50.0)
			println(
				"[HighDisturbanceTrackerFilterTest] Motionless +55 deg squish node=$targetNode: " +
					"minHoldW=${"%.3f".format(minHoldW)}, hold1sMed=${"%.2f".format(hold1sMed)} deg, " +
					"relStepMax=${"%.2f".format(releaseMaxStepDeg)} deg/f, releaseW=${"%.3f".format(releaseW)}",
			)
			assertTrue(minHoldW < 0.05, "Node $targetNode should damp strongly on +55 deg squish (got minW=$minHoldW)")
			val maxHoldMed = if (targetNode < 3) 10.0 else 17.5
			assertTrue(hold1sMed <= maxHoldMed, "Node $targetNode 1s hold median residual must stay <= $maxHoldMed deg (got $hold1sMed deg)")
			assertTrue(releaseMaxStepDeg <= 2.5, "Node $targetNode release step must stay smooth <= 2.5 deg/f (got $releaseMaxStepDeg)")
			assertTrue(releaseW >= 0.90, "Node $targetNode must auto-release cleanly to >= 0.90 (got $releaseW)")
		}
	}

	@Test
	fun test6T7T9TTopologiesControllerArmsBoneStretchAndHardLaw4() {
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
				assertEquals(1.0, mgr.highDisturbanceFilter.getSlotWeight(7), 1e-6, "Controller-tracked L_UA must remain untouched")
				assertEquals(1.0, mgr.highDisturbanceFilter.getSlotWeight(8), 1e-6, "Controller-tracked R_UA must remain untouched")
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
		assertFalse(mgr.highDisturbanceFilter.enabled, "K9 filter must default OFF on fresh IkHeadingConfig")
		mgr.updateConfigPatch(poseDisagreementGuardEnabled = true)
		assertTrue(mgr.highDisturbanceFilter.enabled)
		var nowNs = 20_000_000_000L

		repeat(200) {
			nowNs += 5_000_000L
			setQuietStandingPose(tHead, tImus)
			skel.updatePose(nowNs)
		}
		val qChestFrozen = skel.chestBone.getGlobalRotation()
		val qThighFrozen = skel.leftUpperLegBone.getGlobalRotation()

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

		setQuietStandingPose(tHead, tImus)
		skel.setPauseTracking(false, "junit")
		repeat(10) {
			nowNs += 5_000_000L
			setQuietStandingPose(tHead, tImus)
			skel.updatePose(nowNs)
		}
		assertEquals(1.0, mgr.highDisturbanceFilter.latestMinW, 1e-6)
		assertEquals(0, mgr.highDisturbanceFilter.latestDampedCount)

		mgr.updateConfigPatch(poseDisagreementGuardEnabled = false)
		nowNs += 5_000_000L
		setQuietStandingPose(tHead, tImus, chestPitchRad = qSmash)
		skel.updatePose(nowNs)
		assertFalse(mgr.highDisturbanceFilter.enabled)
		assertFalse(mgr.highDisturbanceFilter.isActive)
		assertEquals(0, mgr.highDisturbanceFilter.latestDampedCount)
		mgr.shutdown()
	}

	@Test
	fun testNegativeHemisphereAlignmentDirectDisplayOffsetAnd6TNoWaistFlip() {
		// Negative quaternion sheet facing ~180 deg in room (qy < -0.99, matching real BNO085 sheet)
		val qNegBase = Quaternion(-0.06f, -0.02f, -0.997f, -0.04f).unit()
		assertTrue(qNegBase.y < -0.99f, "Expected negative qy sheet")
		val qNegHip = Quaternion(-0.04f, -0.01f, -0.998f, 0.05f).unit()
		assertTrue(qNegBase.dot(qNegHip) > 0.99f, "Clean chest & hip start on same negative sheet")

		// 1. Direct K9 path (!slotHasDisplayOffset): verify dot(qEst, qMeas) >= 0 during damping and yaw reset
		run {
			val dt = 0.005
			val g = HighDisturbanceTrackerFilter()
			val qPoke = (Quaternion.fromRotationVector(Vector3(Math.toRadians(45.0).toFloat(), 0.2f, 0f)).unit() * qNegBase).unit()
			val qPokeAligned = if (qPoke.dot(qNegBase) < 0f) -qPoke else qPoke
			val qOut4 = FloatArray(4)
			var sawDamped = false
			var sawPostResetDamped = false

			for (s in 0 until 450) {
				val qIn = Array(9) { k ->
					when {
						s in 300..360 && k == 2 -> qPokeAligned
						k == 0 -> qNegHip
						else -> qNegBase
					}
				}
				val aIn = DoubleArray(27)
				if (s in 298..306) {
					aIn[2 * 3 + 2] = 7.0
				}
				g.stepDirect(
					dtS = if (s == 0) 0.0 else dt,
					pHmd = Vector3(0f, 1.60f, 0f),
					qHmd = qNegBase,
					qImu9 = qIn,
					aWorld9x3 = aIn,
					hasSeparateWaistFlag = false,
					hasLeftArmFlag = false,
					hasRightArmFlag = false,
					proportions12 = NIKKI_PROPORTIONS_12,
					resetCounter = if (s >= 330) 1 else 0,
				)
				if (s in 300..360 && g.isSlotDamped(2)) {
					sawDamped = true
					if (s >= 330) sawPostResetDamped = true
					val qEff = g.getEffectiveSlotQuat(2)
					assertTrue(
						qEff.dot(qIn[2]) >= 0f,
						"Step $s: qEst must stay hemisphere-aligned with qMeas (dot=${qEff.dot(qIn[2])})",
					)
					g.copyEffectiveSlotQuatWxyz(2, qOut4)
					val dotPrim = qOut4[0] * qIn[2].w + qOut4[1] * qIn[2].x + qOut4[2] * qIn[2].y + qOut4[3] * qIn[2].z
					assertTrue(dotPrim >= 0f, "Step $s: copyEffectiveSlotQuatWxyz dot=$dotPrim < 0")
				}
			}
			assertTrue(sawDamped, "Expected CHEST damping on negative-sheet poke")
			assertTrue(sawPostResetDamped, "Expected CHEST damping across reset-counter transition")
		}

		// 2. Full 6T HumanSkeleton (both smoothing=false and smoothing=true / slotHasDisplayOffset=true)
		for (enableSmoothing in listOf(false, true)) {
			val tHead = makeTracker(0, TrackerPosition.HEAD, hasPos = true, isHmd = true)
			val tHip = makeTracker(1, TrackerPosition.HIP, trackRotDirection = enableSmoothing)
			val tChest = makeTracker(3, TrackerPosition.CHEST, trackRotDirection = enableSmoothing)
			val tLTh = makeTracker(4, TrackerPosition.LEFT_UPPER_LEG, trackRotDirection = enableSmoothing)
			val tRTh = makeTracker(5, TrackerPosition.RIGHT_UPPER_LEG, trackRotDirection = enableSmoothing)
			val tLSh = makeTracker(6, TrackerPosition.LEFT_LOWER_LEG, trackRotDirection = enableSmoothing)
			val tRSh = makeTracker(7, TrackerPosition.RIGHT_LOWER_LEG, trackRotDirection = enableSmoothing)
			val tImus = listOf(tHip, tChest, tLTh, tRTh, tLSh, tRSh)
			val tList = listOf(tHead) + tImus

			if (enableSmoothing) {
				val fCfg = FiltersConfig().apply {
					type = "smoothing"
					amount = 0.2f
				}
				for (t in tImus) {
					t.filteringHandler.readFilteringConfig(fCfg, if (t === tHip) qNegHip else qNegBase)
				}
			}

			val hpm = HumanPoseManager(tList, NIKKI_OFFSETS)
			hpm.setToggle(SkeletonConfigToggles.EXTENDED_SPINE_MODEL, true)
			hpm.setToggle(SkeletonConfigToggles.EXTENDED_KNEE_MODEL, true)
			val skel = hpm.skeleton
			assertTrue(skel.waistBone.length > 0.15f, "Expected real waist bone length from offsets")
			val mgr = skel.ikHeadingManager
			mgr.updateConfigPatch(autoHeadingEnabled = false, rigidSpineIkEnabled = false, poseDisagreementGuardEnabled = true)

			var nowNs = 40_000_000_000L
			val dtNs = 5_000_000L
			val qPoke = (Quaternion.fromRotationVector(Vector3(Math.toRadians(35.0).toFloat(), 0.15f, -0.1f)).unit() * qNegBase).unit()
			val qPokeAligned = if (qPoke.dot(qNegBase) < 0f) -qPoke else qPoke
			var sawDamped = false
			var minWaistUpY = 1.0f
			val qOut4 = FloatArray(4)

			try {
				for (s in 0 until 480) {
					nowNs += dtNs
					tHead.position = Vector3(0f, 1.60f, 0f)
					tHead.setRotation(qNegBase)
					for (t in tImus) {
						val qTarget = when {
							s in 400..460 && t === tChest -> qPokeAligned
							t === tHip -> qNegHip
							else -> qNegBase
						}
						t.setRotation(qTarget)
						t.setAcceleration(if (s in 398..406 && t === tChest) Vector3(0f, 0f, 7f) else Vector3.NULL)
						if (enableSmoothing) {
							t.filteringHandler.dataTick(qTarget)
							t.filteringHandler.update()
						}
					}
					skel.updatePose(nowNs)
					if (s in 400..460) {
						val df = mgr.highDisturbanceFilter
						if (df.isSlotDamped(2)) {
							sawDamped = true
							val qDisp = tChest.getRotation()
							val qEff = df.getEffectiveSlotQuat(2)
							assertTrue(
								qEff.dot(qDisp) >= 0f,
								"smoothing=$enableSmoothing step=$s: qEff hemisphere flipped vs qDisplay (dot=${qEff.dot(qDisp)})",
							)
							df.copyEffectiveSlotQuatWxyz(2, qOut4)
							val dotP = qOut4[0] * qDisp.w + qOut4[1] * qDisp.x + qOut4[2] * qDisp.y + qOut4[3] * qDisp.z
							assertTrue(
								dotP >= 0f,
								"smoothing=$enableSmoothing step=$s: primitive qEff hemisphere flipped vs qDisplay (dot=$dotP)",
							)
							val waistWorld = (skel.waistBone.getGlobalRotation() * skel.waistBone.rotationOffset.inv()).unit()
							val waistUpY = waistWorld.sandwich(Vector3(0f, 1f, 0f)).y
							minWaistUpY = minOf(minWaistUpY, waistUpY)
							assertTrue(
								waistUpY > 0.85f,
								"smoothing=$enableSmoothing step=$s: WAIST flipped! upY=$waistUpY",
							)
							assertTrue(
								skel.waistBone.getTailPosition().y < skel.chestBone.getTailPosition().y,
								"smoothing=$enableSmoothing step=$s: WAIST tail rose above CHEST tail",
							)
							assertTrue(
								maxSkeletonBoneStretchMm(skel, false) < 0.001,
								"smoothing=$enableSmoothing step=$s: bone stretch violation",
							)
						}
					}
				}
				assertTrue(sawDamped, "smoothing=$enableSmoothing: expected CHEST damping")
				assertTrue(minWaistUpY > 0.85f, "smoothing=$enableSmoothing: minWaistUpY=$minWaistUpY")
			} finally {
				mgr.shutdown()
			}
		}
	}
}

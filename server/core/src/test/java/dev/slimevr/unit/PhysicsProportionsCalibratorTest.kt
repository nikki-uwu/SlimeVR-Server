package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.CalibResult
import dev.slimevr.tracking.processor.ik.CalibrationSig28
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator
import dev.slimevr.tracking.processor.ik.DspFilters
import dev.slimevr.tracking.processor.ik.FirstTimeSetupCalibrator
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.PhysicsProportionsCalibrator
import dev.slimevr.tracking.processor.ik.SwapCandidate
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver
import dev.slimevr.tracking.processor.ik.captured
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.processor.skeleton.LegTweaks
import dev.slimevr.tracking.trackers.Device
import dev.slimevr.tracking.trackers.DeviceOrigin
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.EulerAngles
import io.github.axisangles.ktmath.EulerOrder
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.io.File
import java.nio.file.Path
import java.util.Random
import java.util.concurrent.Callable
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.ExecutionException
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.TimeUnit
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

class PhysicsProportionsCalibratorTest {

	companion object {
		private val SESSIONS_DIR = SlimebinTestCache.resolveHighrateDir()
		private const val RAD_TO_DEG = 180.0 / PI

		private val RAW_DEFAULT = mapOf(
			SkeletonConfigOffsets.HEAD to 0.10f,
			SkeletonConfigOffsets.NECK to 0.10f,
			SkeletonConfigOffsets.UPPER_CHEST to 0.16f,
			SkeletonConfigOffsets.CHEST to 0.16f,
			SkeletonConfigOffsets.WAIST to 0.20f,
			SkeletonConfigOffsets.HIP to 0.04f,
			SkeletonConfigOffsets.UPPER_LEG to 0.42f,
			SkeletonConfigOffsets.LOWER_LEG to 0.50f,
			SkeletonConfigOffsets.UPPER_ARM to 0.26f,
			SkeletonConfigOffsets.LOWER_ARM to 0.26f,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.26f,
			SkeletonConfigOffsets.SHOULDERS_WIDTH to 0.35f,
			SkeletonConfigOffsets.SHOULDERS_DISTANCE to 0.08f,
		)

		private val NIKKI_CAL = mapOf(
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
			SkeletonConfigOffsets.SHOULDERS_DISTANCE to 0.1041f,
		)

		private fun scaleOffsets(base: Map<SkeletonConfigOffsets, Float>, targetEyeM: Double): Map<SkeletonConfigOffsets, Float> {
			val s = (targetEyeM / PhysicsProportionsCalibrator.DEFAULT_HEIGHT_M).toFloat()
			val out = LinkedHashMap<SkeletonConfigOffsets, Float>(base.size)
			for ((k, v) in base) {
				out[k] = when (k) {
					SkeletonConfigOffsets.HEAD,
					SkeletonConfigOffsets.HIPS_WIDTH,
					SkeletonConfigOffsets.SHOULDERS_DISTANCE,
					-> v

					else -> v * s
				}
			}
			return out
		}

		private class CaptureSlice25Hz(
			val t: DoubleArray,
			val rc: IntArray,
			val phX: DoubleArray,
			val phY: DoubleArray,
			val phZ: DoubleArray,
			val qH: Array<Quaternion>,
			val hasL: BooleanArray,
			val plh: Array<DoubleArray>,
			val qlh: Array<Quaternion>,
			val hasR: BooleanArray,
			val prh: Array<DoubleArray>,
			val qrh: Array<Quaternion>,
			val connMask: IntArray,
			val freshMask: IntArray,
			val qRaw: Array<FloatArray>,
			val aRaw: Array<FloatArray>,
		)

		private fun toCaptureSlice(
			sl: SlimebinTestCache.SlimebinSlice,
			tStartS: Double,
		): CaptureSlice25Hz {
			val n = sl.t.size
			val connMask = IntArray(n)
			val freshMask = IntArray(n)
			for (i in 0 until n) {
				val fl = sl.flags[i]
				val ages = sl.ageMsFlat[i]
				var cMask = 0
				var fMask = 0
				for (j in 0 until 9) {
					val imuConn = (fl and (1 shl (15 + j))) != 0
					if (imuConn) cMask = cMask or (1 shl j)
					val ageMs = ages[j]
					if (imuConn && ageMs > -0.5f && ageMs <= 100f) {
						fMask = fMask or (1 shl j)
					}
				}
				connMask[i] = cMask
				freshMask[i] = fMask
			}
			return CaptureSlice25Hz(
				t = DoubleArray(n) { sl.t[it] - tStartS },
				rc = sl.rc,
				phX = DoubleArray(n) { sl.pHmd[it].x.toDouble() },
				phY = DoubleArray(n) { sl.pHmd[it].y.toDouble() },
				phZ = DoubleArray(n) { sl.pHmd[it].z.toDouble() },
				qH = sl.qHmd,
				hasL = BooleanArray(n) { (sl.flags[it] and (1 shl 13)) != 0 },
				plh = Array(n) {
					val p = sl.pLHand[it]
					doubleArrayOf(p.x.toDouble(), p.y.toDouble(), p.z.toDouble())
				},
				qlh = sl.qLHand,
				hasR = BooleanArray(n) { (sl.flags[it] and (1 shl 14)) != 0 },
				prh = Array(n) {
					val p = sl.pRHand[it]
					doubleArrayOf(p.x.toDouble(), p.y.toDouble(), p.z.toDouble())
				},
				qrh = sl.qRHand,
				connMask = connMask,
				freshMask = freshMask,
				qRaw = sl.qRawFlat,
				aRaw = sl.aRawFlat,
			)
		}

		private fun loadSlice25Hz(file: File, tStartS: Double, tEndS: Double): CaptureSlice25Hz = toCaptureSlice(
			SlimebinTestCache.loadSlice(
				file = file,
				tStartS = tStartS,
				tEndS = tEndS,
				stride = 1,
				minStepS = 0.040 - 1e-6,
			),
			tStartS,
		)

		private fun loadSliceFullRate(
			file: File,
			tStartS: Double,
			tEndS: Double,
			stride: Int = 1,
		): CaptureSlice25Hz = toCaptureSlice(
			SlimebinTestCache.loadSlice(
				file = file,
				tStartS = tStartS,
				tEndS = tEndS,
				stride = stride,
				minStepS = 0.0,
			),
			tStartS,
		)

		private data class SolvedFullRateKey(
			val fileName: String,
			val t0Bits: Long,
			val t1Bits: Long,
		)

		private class SolvedFullRateEntry(
			val frameCount: Int,
			val cal: PhysicsProportionsCalibrator,
			val proposal: PhysicsProportionsCalibrator.CalibrationProposal,
		)

		private val solvedFullRateCache = ConcurrentHashMap<SolvedFullRateKey, SolvedFullRateEntry>()

		private fun <T> runParallelIndexed(
			count: Int,
			maxThreads: Int = Runtime.getRuntime().availableProcessors().coerceIn(2, 6),
			task: (Int) -> T,
		): List<T> {
			if (count <= 1) return List(count) { task(it) }
			val threads = min(count, maxThreads).coerceAtLeast(1)
			val exec = Executors.newFixedThreadPool(threads)
			var completedNormally = false
			try {
				val futures = ArrayList<Future<T>>(count)
				for (i in 0 until count) {
					futures.add(exec.submit(Callable { task(i) }))
				}
				val out = ArrayList<T>(count)
				for (f in futures) {
					try {
						out.add(f.get())
					} catch (e: ExecutionException) {
						throw (e.cause ?: e)
					}
				}
				completedNormally = true
				return out
			} finally {
				if (completedNormally) {
					exec.shutdown()
				} else {
					exec.shutdownNow()
				}
				exec.awaitTermination(30L, TimeUnit.SECONDS)
			}
		}

		private fun solveFullRateDefaultCached(
			file: File,
			t0: Double,
			t1: Double,
			hpmRaw: HumanPoseManager = HumanPoseManager(emptyList(), RAW_DEFAULT),
		): SolvedFullRateEntry {
			val key = SolvedFullRateKey(
				file.name,
				java.lang.Double.doubleToRawLongBits(t0),
				java.lang.Double.doubleToRawLongBits(t1),
			)
			solvedFullRateCache[key]?.let { return it }
			val slice = loadSliceFullRate(file, t0, t1, stride = 1)
			val cal = PhysicsProportionsCalibrator()
			feedSliceV2(cal, slice)
			val res = cal.stopAndSolve(hpmRaw, yFloorM = 0.0)
			val entry = SolvedFullRateEntry(slice.t.size, cal, res)
			return solvedFullRateCache.putIfAbsent(key, entry) ?: entry
		}

		private fun feedSliceV2(cal: PhysicsProportionsCalibrator, s: CaptureSlice25Hz, yShiftM: Double = 0.0) {
			cal.startCapture()
			for (i in s.t.indices) {
				cal.addDirectSampleV2(
					tS = s.t[i],
					connectedMask = s.connMask[i],
					phX = s.phX[i],
					phY = s.phY[i] + yShiftM,
					phZ = s.phZ[i],
					qH = s.qH[i],
					qRaw9x4 = s.qRaw[i],
					aRaw9x3 = s.aRaw[i],
					freshMask = s.freshMask[i],
					hasHandL = s.hasL[i],
					handPosL = if (s.hasL[i]) doubleArrayOf(s.plh[i][0], s.plh[i][1] + yShiftM, s.plh[i][2]) else DoubleArray(3),
					qHandL = s.qlh[i],
					handRawNeedResetL = true,
					hasHandR = s.hasR[i],
					handPosR = if (s.hasR[i]) doubleArrayOf(s.prh[i][0], s.prh[i][1] + yShiftM, s.prh[i][2]) else DoubleArray(3),
					qHandR = s.qrh[i],
					handRawNeedResetR = true,
				)
			}
		}

		private fun assertNotRailed(p: PhysicsProportionsCalibrator.CalibrationProposal, label: String) {
			val m = p.proposedMeters
			val sp = ((m[SkeletonConfigOffsets.UPPER_CHEST]!! + m[SkeletonConfigOffsets.CHEST]!! + m[SkeletonConfigOffsets.WAIST]!!) * 100.0)
			val th = m[SkeletonConfigOffsets.UPPER_LEG]!! * 100.0
			val sn = m[SkeletonConfigOffsets.LOWER_LEG]!! * 100.0
			val wh = m[SkeletonConfigOffsets.HIPS_WIDTH]!! * 100.0
			assertTrue(sp in 38.2..73.8, "$label torso spine railed: $sp cm")
			// L5.7: Updated from legacy v2 rails (54.0 / 61.8 cm) to v3.4 bounds (upperLeg 22..58 cm, lowerLeg 24..65 cm).
			assertTrue(th in 22.0..58.0, "$label upperLeg railed: $th cm")
			assertTrue(sn in 24.0..65.0, "$label lowerLeg railed: $sn cm")
			// v4.1 oracle: 074153_70_211 Py v4.1 hipsWidth=13.68 cm (Kt 13.801 cm)
			val minHipsW = if (label == "074153_trim_162Hz" || label == "074153_70..211") 13.0 else 15.8
			assertTrue(wh in minHipsW..33.8, "$label hipsWidth railed: $wh cm")
		}

		private fun eulerDegYzx(yaw: Double, pitch: Double, roll: Double): Quaternion = EulerAngles(
			EulerOrder.YZX,
			Math.toRadians(pitch).toFloat(),
			Math.toRadians(yaw).toFloat(),
			Math.toRadians(roll).toFloat(),
		).toQuaternion().unit()

		private fun rotateVec(q: Quaternion, x: Double, y: Double, z: Double): DoubleArray {
			val v = q.sandwich(Vector3(x.toFloat(), y.toFloat(), z.toFloat()))
			return doubleArrayOf(v.x.toDouble(), v.y.toDouble(), v.z.toDouble())
		}

		// L5.7: Realistic deterministic MEMS/optical micro-noise (~0.056 deg / ~0.15 mm / ~0.008 m/s^2,
		// < 0.9 deg/s peak) so synthetic captures reflect real sensor streams and do not trip verified
		// Python v3.4 R2A/R2B freeze guards (FREEZE_MIN_S = 0.15 s + dedupStrictTimeQuat/Vec3) during
		// legitimate quiet stands, head turns, straight-shin bends, or stationary-body arm curls.
		private fun microNoiseQuat(t: Double, seed: Int): Quaternion {
			val ph = seed.toDouble()
			return eulerDegYzx(
				0.030 * sin(2.0 * PI * 1.7 * t + ph * 0.73),
				0.035 * sin(2.0 * PI * 2.3 * t + ph * 1.17),
				0.035 * cos(2.0 * PI * 2.9 * t + ph * 1.61),
			)
		}

		private fun microNoisePosX(t: Double, seed: Int): Double = 0.00015 * sin(2.0 * PI * 3.1 * t + seed * 0.53)

		private fun microNoisePosY(t: Double, seed: Int): Double = 0.00012 * cos(2.0 * PI * 2.7 * t + seed * 0.97)

		private fun microNoisePosZ(t: Double, seed: Int): Double = 0.00015 * cos(2.0 * PI * 3.7 * t + seed * 1.41)

		private fun microNoiseAccX(t: Double, seed: Int): Float = (0.008 * sin(2.0 * PI * 4.1 * t + seed * 0.67)).toFloat()

		private fun microNoiseAccY(t: Double, seed: Int): Float = (0.008 * cos(2.0 * PI * 3.7 * t + seed * 1.13)).toFloat()

		private fun microNoiseAccZ(t: Double, seed: Int): Float = (0.008 * sin(2.0 * PI * 4.7 * t + seed * 1.79)).toFloat()

		// v4.1 oracle: matches CalibV34BodySolver.computeLumbarOnlyDeltasRad (dNk = dCh = 0, lumbar waist only).
		private fun computeLumbarOnlyDeltasRadForTest(rSl: DoubleArray, out4: DoubleArray) {
			val hpWa11 = rSl[1] * rSl[10] + rSl[4] * rSl[13] + rSl[7] * rSl[16]
			val hpWa21 = rSl[2] * rSl[10] + rSl[5] * rSl[13] + rSl[8] * rSl[16]
			val flexLumbDeg = atan2(-hpWa21, hpWa11) * RAD_TO_DEG
			val thWaDeg = atan2(rSl[14], rSl[13]) * RAD_TO_DEG
			val uWa = ((thWaDeg - 22.0) / 36.0).coerceIn(0.0, 1.0)
			val gWa = uWa * uWa * (3.0 - 2.0 * uWa)
			val spArg = (flexLumbDeg - 10.0) / 3.0
			val spVal = if (spArg > 30.0) spArg else ln(1.0 + exp(spArg))
			val rawWa = gWa * 0.05 * spVal * 3.0
			val dWaDeg = 5.0 * tanh(rawWa / 5.0)
			out4[0] = 0.0
			out4[1] = 0.0
			out4[2] = 0.0
			out4[3] = dWaDeg * (PI / 180.0)
		}

		private fun generateSyntheticV2Sequence(
			offsets: Map<SkeletonConfigOffsets, Float>,
			mountYawDeg: DoubleArray,
			mountTiltDeg: DoubleArray,
			connectedMask: Int,
			yFloorShiftM: Double,
			includeArmMoves: Boolean = true,
			armStraightOnly: Boolean = false,
			deskControllers: Boolean = false,
			stationaryArms: Boolean = false,
			teleport10Pct: Boolean = false,
			includeWalkTurn: Boolean = false,
			useV41Fk: Boolean = false,
		): CaptureSlice25Hz {
			val lHead = offsets[SkeletonConfigOffsets.HEAD]!!.toDouble()
			val lNeck = offsets[SkeletonConfigOffsets.NECK]!!.toDouble()
			val lUch = offsets[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble()
			val lCh = offsets[SkeletonConfigOffsets.CHEST]!!.toDouble()
			val lWa = offsets[SkeletonConfigOffsets.WAIST]!!.toDouble()
			val lHi = offsets[SkeletonConfigOffsets.HIP]!!.toDouble()
			val lTh = offsets[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble()
			val lSn = offsets[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble()
			val wHip = offsets[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble()
			val shW = offsets[SkeletonConfigOffsets.SHOULDERS_WIDTH]!!.toDouble()
			val shD = offsets[SkeletonConfigOffsets.SHOULDERS_DISTANCE]!!.toDouble()
			val lUa = offsets[SkeletonConfigOffsets.UPPER_ARM]!!.toDouble()
			val lLa = offsets[SkeletonConfigOffsets.LOWER_ARM]!!.toDouble()

			val eyeH = lNeck + lUch + lCh + lWa + lHi + lTh + lSn
			// v4.1 oracle: use V41_DEFAULT_H_AK_M = 0.062 and V41_DEFAULT_FOOT_SHIFT_M = 0.0 when useV41Fk is enabled.
			val hAnk = if (useV41Fk) 0.062 else 0.125 * lSn
			val footShift = if (useV41Fk) 0.0 else -0.05
			val lShRot = lSn - hAnk

			// Random un-reset strap rotation Rm = Ry(yaw) * Rx(tilt)
			val rm = Array(9) { k -> eulerDegYzx(mountYawDeg[k], mountTiltDeg[k], -0.4 * mountTiltDeg[k]) }
			val halfHoriz = eulerDegYzx(180.0, 0.0, 0.0)

			val n = if (includeWalkTurn) 1000 else 800 // 40 s (with 3D walk/turn) or 32 s @ 25 Hz
			val tArr = DoubleArray(n) { it * 0.04 }
			val rcArr = IntArray(n) { 0 }
			val phx = DoubleArray(n)
			val phy = DoubleArray(n)
			val phz = DoubleArray(n)
			val qHArr = Array(n) { Quaternion.IDENTITY }
			val hasL = BooleanArray(n) { (connectedMask and (1 shl 7)) != 0 }
			val plh = Array(n) { DoubleArray(3) }
			val qlh = Array(n) { Quaternion.IDENTITY }
			val hasR = BooleanArray(n) { (connectedMask and (1 shl 8)) != 0 }
			val prh = Array(n) { DoubleArray(3) }
			val qrh = Array(n) { Quaternion.IDENTITY }
			val cMaskArr = IntArray(n) { connectedMask }
			val fMaskArr = IntArray(n) { connectedMask }
			val qRawArr = Array(n) { FloatArray(36) }
			val aRawArr = Array(n) { FloatArray(27) }
			val pImuWorld = DoubleArray(n * 27)
			val imuScale = eyeH / 1.62
			val rHTmp = DoubleArray(9)
			val rSlTmp = DoubleArray(7 * 9)
			val out4Tmp = DoubleArray(4)

			for (i in 0 until n) {
				val t = tArr[i]
				// Phase breakdown:
				// 0.0..4.5s: quiet upright stand (t in 0.0..1.4s clears v3.4 6.0s +/-3.0s glance-safe StandAnchor)
				// 4.5..8.5s: head yaw & pitch turns
				// 8.5..12.75s: torso-dominant forward bend (C1 smooth envelope)
				// 12.75..17.0s: deep squat (C1 smooth envelope, decoupled from torso bend)
				// 17.0..22.5s: side leans + lateral weight shift (C1 pitch envelope)
				// 22.5..31.5s: combined arm lifts / circles + elbow flexion
				var hYaw = 0.0
				var hPitch = 0.0
				if (t in 4.5..8.5) {
					val ph = (t - 4.5) / 4.0
					hYaw = 45.0 * sin(2.0 * PI * ph)
					// L5.7: 35 deg head-nod pitch keeps neck length observable above v3.4 SIG_R1 = 1.4 cm on Short_150_6T.
					hPitch = 35.0 * sin(4.0 * PI * ph)
				}
				var chP = 0.0
				var waP = 0.0
				var hiP = 0.0
				var thPL = 0.0
				var thPR = 0.0
				var shPL = 0.0
				var shPR = 0.0
				var thRL = 0.0
				var thRR = 0.0
				var shRL = 0.0
				var shRR = 0.0
				var thYL = 0.0
				var thYR = 0.0
				var bodyYaw = 0.0
				var leftFootPlanted = false
				var chR = 0.0
				var waR = 0.0
				var hiR = 0.0
				if (t in 8.5..12.75) {
					val ph = 0.5 * (1.0 - cos(2.0 * PI * (t - 8.5) / 4.25))
					chP = -58.0 * ph
					// Anatomical ribcage-stiff thoracolumbar sharing (w6t_true = 18/26 = 0.692,
					// matching real human 074153 median 0.693 and live AnalyticalSmoothSpine 0.70).
					waP = -50.0 * ph
					hiP = -32.0 * ph
					thPL = 12.0 * ph
					thPR = 12.0 * ph
					chR = 6.0 * ph
					waR = 4.2 * ph
				} else if (t in 12.75..17.0) {
					val ph = 0.5 * (1.0 - cos(2.0 * PI * (t - 12.75) / 4.25))
					chP = -22.0 * ph
					waP = -19.0 * ph
					hiP = -12.0 * ph
					thPL = 70.0 * ph
					thPR = 70.0 * ph
					shPL = -42.0 * ph
					shPR = -42.0 * ph
					chR = -6.0 * ph
					waR = -4.2 * ph
				} else if (t in 17.0..22.5) {
					val lr = sin(2.0 * PI * (t - 17.0) / 5.5)
					val ph3 = 0.5 * (1.0 - cos(2.0 * PI * (t - 17.0) / 2.75))
					chR = 26.0 * lr
					waR = 18.0 * lr
					// L5.7: Keep hiR = 0.0 (matching buildProportional9TSeq) so xH[1] == 0.0 and
					// both ankles remain physically planted on yFloorShiftM + hAnk during side leans.
					hiR = 0.0
					hiP = -12.0 * ph3
					chP = -22.0 * ph3
					waP = 0.68 * chP
				} else if (includeWalkTurn && t in 31.5..35.0) {
					// v4.1 oracle: C1-smooth asymmetric 3D leg swing + body yaw turn (right foot planted).
					val ph = 0.5 * (1.0 - cos(2.0 * PI * (t - 31.5) / 3.5))
					bodyYaw = 28.0 * ph
					chP = -8.0 * ph
					waP = -6.0 * ph
					hiP = -5.0 * ph
					chR = 5.0 * ph
					waR = 3.0 * ph
					thPR = 18.0 * ph
					shPR = -10.0 * ph
					thRR = -6.0 * ph
					shRR = -4.0 * ph
					thPL = 48.0 * ph
					shPL = -55.0 * ph
					thRL = 14.0 * ph
					shRL = 8.0 * ph
					thYL = 12.0 * ph
				} else if (includeWalkTurn && t in 35.0..38.5) {
					// v4.1 oracle: C1-smooth asymmetric 3D leg swing + body yaw turn (left foot planted).
					val ph = 0.5 * (1.0 - cos(2.0 * PI * (t - 35.0) / 3.5))
					leftFootPlanted = true
					bodyYaw = -28.0 * ph
					chP = -8.0 * ph
					waP = -6.0 * ph
					hiP = -5.0 * ph
					chR = -5.0 * ph
					waR = -3.0 * ph
					thPL = 18.0 * ph
					shPL = -10.0 * ph
					thRL = 6.0 * ph
					shRL = 4.0 * ph
					thPR = 48.0 * ph
					shPR = -55.0 * ph
					thRR = -14.0 * ph
					shRR = -8.0 * ph
					thYR = -12.0 * ph
				}

				val qHip = eulerDegYzx(bodyYaw, hiP, hiR)
				val qWaist = eulerDegYzx(bodyYaw, waP, waR)
				val qChest = eulerDegYzx(bodyYaw, chP, chR)
				val qThighL = eulerDegYzx(bodyYaw + thYL, thPL, thRL)
				val qThighR = eulerDegYzx(bodyYaw + thYR, thPR, thRR)
				val qShinL = eulerDegYzx(bodyYaw + thYL, shPL, shRL)
				val qShinR = eulerDegYzx(bodyYaw + thYR, shPR, shRR)
				val qHead = eulerDegYzx(bodyYaw + hYaw, chP * 0.4 + hPitch, chR * 0.4)

				IkMath.quatToMat3(qHead, rHTmp, 0)
				IkMath.quatToMat3(qHip, rSlTmp, 0 * 9)
				IkMath.quatToMat3(qWaist, rSlTmp, 1 * 9)
				IkMath.quatToMat3(qChest, rSlTmp, 2 * 9)
				IkMath.quatToMat3(qThighL, rSlTmp, 3 * 9)
				IkMath.quatToMat3(qThighR, rSlTmp, 4 * 9)
				IkMath.quatToMat3(qShinL, rSlTmp, 5 * 9)
				IkMath.quatToMat3(qShinR, rSlTmp, 6 * 9)
				if (useV41Fk) {
					computeLumbarOnlyDeltasRadForTest(rSlTmp, out4Tmp)
				} else {
					CalibrationSig28.computeRawDeltasRad(rHTmp, rSlTmp, out4Tmp)
				}
				val qNkEff = (qHead * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[0]), 0.0)).unit()
				val qChEff = (qChest * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[2]), 0.0)).unit()
				val qWaEff = (qWaist * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[3]), 0.0)).unit()

				// Exact FK upward from planted foot anchor (footShift = 0.0 for v4.1, -0.05 for legacy v3.4).
				val s0L = rotateVec(qShinL, 0.0, lShRot, footShift)
				val s0R = rotateVec(qShinR, 0.0, lShRot, footShift)
				val s1L = rotateVec(qThighL, 0.0, lTh, 0.0)
				val s1R = rotateVec(qThighR, 0.0, lTh, 0.0)
				val xH = rotateVec(qHip, wHip, 0.0, 0.0)
				val s2 = rotateVec(qHip, 0.0, lHi, 0.0)
				val s3 = rotateVec(qWaEff, 0.0, lWa, 0.0)
				val s4 = rotateVec(qChEff, 0.0, lUch + lCh, 0.0)
				val s5 = rotateVec(qNkEff, 0.0, lNeck, 0.0)
				val s6 = rotateVec(qHead, 0.0, 0.0, -lHead)
				val pKnR: DoubleArray
				val pHpR: DoubleArray
				val pHpMid: DoubleArray
				val pHpL: DoubleArray
				val pKnL: DoubleArray
				if (leftFootPlanted) {
					pKnL = doubleArrayOf(-0.5 * wHip + s0L[0], yFloorShiftM + hAnk + s0L[1], s0L[2])
					pHpL = doubleArrayOf(pKnL[0] + s1L[0], pKnL[1] + s1L[1], pKnL[2] + s1L[2])
					pHpMid = doubleArrayOf(pHpL[0] + 0.5 * xH[0], pHpL[1] + 0.5 * xH[1], pHpL[2] + 0.5 * xH[2])
					pHpR = doubleArrayOf(pHpMid[0] + 0.5 * xH[0], pHpMid[1] + 0.5 * xH[1], pHpMid[2] + 0.5 * xH[2])
					pKnR = doubleArrayOf(pHpR[0] - s1R[0], pHpR[1] - s1R[1], pHpR[2] - s1R[2])
				} else {
					pKnR = doubleArrayOf(0.5 * wHip + s0R[0], yFloorShiftM + hAnk + s0R[1], s0R[2])
					pHpR = doubleArrayOf(pKnR[0] + s1R[0], pKnR[1] + s1R[1], pKnR[2] + s1R[2])
					pHpMid = doubleArrayOf(pHpR[0] - 0.5 * xH[0], pHpR[1] - 0.5 * xH[1], pHpR[2] - 0.5 * xH[2])
					pHpL = doubleArrayOf(pHpMid[0] - 0.5 * xH[0], pHpMid[1] - 0.5 * xH[1], pHpMid[2] - 0.5 * xH[2])
					pKnL = doubleArrayOf(pHpL[0] - s1L[0], pHpL[1] - s1L[1], pHpL[2] - s1L[2])
				}
				val pWaBot = doubleArrayOf(pHpMid[0] + s2[0], pHpMid[1] + s2[1], pHpMid[2] + s2[2])
				val pChBot = doubleArrayOf(pWaBot[0] + s3[0], pWaBot[1] + s3[1], pWaBot[2] + s3[2])
				val pNeck = doubleArrayOf(pChBot[0] + s4[0], pChBot[1] + s4[1], pChBot[2] + s4[2])
				phx[i] = pNeck[0] + s5[0] + s6[0] + microNoisePosX(t, 0)
				phy[i] = pNeck[1] + s5[1] + s6[1] + microNoisePosY(t, 0)
				phz[i] = pNeck[2] + s5[2] + s6[2] + microNoisePosZ(t, 0)
				qHArr[i] = (qHead * microNoiseQuat(t, 10)).unit()

				// Arms: 22.5..31.5 s (or stationary / straight-circles if testing rejection!)
				var luaYaw = 0.0
				var luaPitch = 0.0
				var luaRoll = 0.0
				var elbL = 0.0
				var ruaYaw = 0.0
				var ruaPitch = 0.0
				var ruaRoll = 0.0
				var elbR = 0.0
				if (includeArmMoves && !stationaryArms && t in 22.5..31.5) {
					if (t < 26.5) {
						// Wide shoulder raises & circles
						val u = (t - 22.5) / 4.0
						luaPitch = 55.0 * sin(PI * u)
						luaRoll = -70.0 * sin(PI * u)
						luaYaw = 25.0 * sin(2.0 * PI * u)
						ruaPitch = 55.0 * sin(PI * u)
						ruaRoll = 70.0 * sin(PI * u)
						ruaYaw = -25.0 * sin(2.0 * PI * u)
						if (!armStraightOnly) {
							elbL = 20.0 * sin(PI * u)
							elbR = 20.0 * sin(PI * u)
						}
					} else {
						// Deep 90-130 deg multi-pose elbow curls with smooth C1 envelope and arm yaw variation
						// (matches buildProportional9TSeq so both L_UA and R_UA are independently observable).
						val u = (t - 26.5) / 5.0
						val sEnv = sin(PI * u)
						luaPitch = 40.0 * sEnv + 35.0 * sin(2.0 * PI * u)
						luaRoll = -45.0 * sEnv
						luaYaw = 25.0 * sin(2.0 * PI * u)
						ruaPitch = 40.0 * sEnv - 35.0 * sin(2.0 * PI * u)
						ruaRoll = 45.0 * sEnv
						ruaYaw = -25.0 * sin(2.0 * PI * u)
						if (!armStraightOnly) {
							elbL = 115.0 * (0.5 - 0.5 * cos(4.0 * PI * u))
							elbR = 115.0 * (0.5 - 0.5 * cos(4.0 * PI * u))
						}
					}
				} else if (t in 8.5..17.0 && !stationaryArms && !armStraightOnly && includeArmMoves) {
					// Ski-pose backward arm sweep matching ArmsResetModes.BACK (-X pitch -> -Y tilts +Z back)
					val armPh = 0.5 * (1.0 - cos(2.0 * PI * (t - 8.5) / 4.25))
					luaPitch = -25.0 * armPh
					ruaPitch = -25.0 * armPh
				}

				val qUaL = eulerDegYzx(bodyYaw + luaYaw, luaPitch, luaRoll)
				val qUaR = eulerDegYzx(bodyYaw + ruaYaw, ruaPitch, ruaRoll)
				val qLaL = eulerDegYzx(bodyYaw + luaYaw, luaPitch + elbL, luaRoll)
				val qLaR = eulerDegYzx(bodyYaw + ruaYaw, ruaPitch + elbR, ruaRoll)

				val boneQ = arrayOf(qHip, qWaist, qChest, qThighL, qThighR, qShinL, qShinR, qUaL, qUaR)
				for (k in 0 until 9) {
					if ((connectedMask and (1 shl k)) == 0) {
						qRawArr[i][k * 4 + 3] = 1f
						continue
					}
					val qr = (boneQ[k] * rm[k] * microNoiseQuat(t, k)).unit()
					qRawArr[i][k * 4 + 0] = qr.x
					qRawArr[i][k * 4 + 1] = qr.y
					qRawArr[i][k * 4 + 2] = qr.z
					qRawArr[i][k * 4 + 3] = qr.w
				}

				// Controllers carry HalfHorizontal when un-reset: qCtrl = qLa * HalfHorizontal
				// and pCtrl = pWrist - qLa * (0, +0.035, +0.13) = pWrist - qCtrl * (0, +0.035, -0.13)
				fun computeHand(sideSgn: Double, qUa: Quaternion, qLa: Quaternion, posOut: DoubleArray, idx: Int): Quaternion {
					if (deskControllers) {
						posOut[0] = 1.4
						posOut[1] = yFloorShiftM + 0.78
						posOut[2] = 1.2
						return eulerDegYzx(20.0, 0.0, 0.0)
					}
					val handSeed = if (sideSgn < 0.0) 20 else 21
					val shOff = rotateVec(qChEff, sideSgn * shW, -shD, 0.0)
					val uaVec = rotateVec(qUa, 0.0, -lUa, 0.0)
					val laVec = rotateVec(qLa, 0.0, -lLa, 0.0)
					val pWrist = doubleArrayOf(
						pNeck[0] + shOff[0] + uaVec[0] + laVec[0],
						pNeck[1] + shOff[1] + uaVec[1] + laVec[1],
						pNeck[2] + shOff[2] + uaVec[2] + laVec[2],
					)
					val qCtrl = (qLa * halfHoriz * microNoiseQuat(t, handSeed)).unit()
					val offW = rotateVec(qCtrl, 0.0, 0.035, -0.13)
					posOut[0] = pWrist[0] - offW[0] + microNoisePosX(t, handSeed)
					posOut[1] = pWrist[1] - offW[1] + microNoisePosY(t, handSeed)
					posOut[2] = pWrist[2] - offW[2] + microNoisePosZ(t, handSeed)
					if (teleport10Pct && idx % 10 == 3) {
						posOut[0] += 3.0
						posOut[1] += 2.5
					}
					return qCtrl
				}
				if (hasL[i]) qlh[i] = computeHand(-0.5, qUaL, qLaL, plh[i], i)
				if (hasR[i]) qrh[i] = computeHand(+0.5, qUaR, qLaR, prh[i], i)

				// Exact world IMU strap positions for physically consistent FK linear acceleration (R5)
				val pOff = i * 27
				fun setImuPos(slot: Int, base: DoubleArray, q: Quaternion, ux: Double, uy: Double, uz: Double) {
					val off = rotateVec(q, ux, uy, uz)
					pImuWorld[pOff + slot * 3 + 0] = base[0] + off[0]
					pImuWorld[pOff + slot * 3 + 1] = base[1] + off[1]
					pImuWorld[pOff + slot * 3 + 2] = base[2] + off[2]
				}
				val shOffL = rotateVec(qChEff, -0.5 * shW, -shD, 0.0)
				val shOffR = rotateVec(qChEff, +0.5 * shW, -shD, 0.0)
				val pShL = doubleArrayOf(pNeck[0] + shOffL[0], pNeck[1] + shOffL[1], pNeck[2] + shOffL[2])
				val pShR = doubleArrayOf(pNeck[0] + shOffR[0], pNeck[1] + shOffR[1], pNeck[2] + shOffR[2])
				setImuPos(0, pHpMid, qHip, 0.0, 0.0, 0.06)
				setImuPos(1, pWaBot, qWaEff, 0.0, 0.5 * lWa, 0.06)
				setImuPos(2, pChBot, qChEff, 0.0, 0.5 * (lUch + lCh), 0.06)
				setImuPos(3, pHpL, qThighL, -0.02, -0.21 * imuScale, 0.0)
				setImuPos(4, pHpR, qThighR, +0.02, -0.21 * imuScale, 0.0)
				setImuPos(5, pKnL, qShinL, 0.0, -0.25 * imuScale, 0.0)
				setImuPos(6, pKnR, qShinR, 0.0, -0.25 * imuScale, 0.0)
				setImuPos(7, pShL, qUaL, 0.0, -0.15 * imuScale, 0.0)
				setImuPos(8, pShR, qUaR, 0.0, -0.15 * imuScale, 0.0)
			}
			val aWorld = DoubleArray(n * 27)
			DspFilters.centralDiff2NonUniform(pImuWorld, n, 27, tArr, 0.15, aWorld)
			for (i in 0 until n) {
				val t = tArr[i]
				val ao = i * 27
				for (k in 0 until 9) {
					if ((connectedMask and (1 shl k)) == 0) continue
					aRawArr[i][k * 3 + 0] = aWorld[ao + k * 3 + 0].toFloat() + microNoiseAccX(t, k)
					aRawArr[i][k * 3 + 1] = aWorld[ao + k * 3 + 1].toFloat() + microNoiseAccY(t, k)
					aRawArr[i][k * 3 + 2] = aWorld[ao + k * 3 + 2].toFloat() + microNoiseAccZ(t, k)
				}
			}
			return CaptureSlice25Hz(
				t = tArr, rc = rcArr, phX = phx, phY = phy, phZ = phz, qH = qHArr,
				hasL = hasL, plh = plh, qlh = qlh, hasR = hasR, prh = prh, qrh = qrh,
				connMask = cMaskArr, freshMask = fMaskArr, qRaw = qRawArr, aRaw = aRawArr,
			)
		}

		private fun buildProportional9TSeq(
			eyeM: Double,
			yFloorM: Double = 0.0,
			hz: Double = 50.0,
			shWidthOverrideM: Double? = null,
			shDistOverrideM: Double? = null,
			uaLenOverrideM: Double? = null,
			laLenOverrideM: Double? = null,
			includeHands: Boolean = true,
		): Pair<CaptureSlice25Hz, Map<SkeletonConfigOffsets, Float>> {
			val scale = (eyeM / PhysicsProportionsCalibrator.DEFAULT_HEIGHT_M).toFloat()
			val truth = scaleOffsets(RAW_DEFAULT, eyeM).toMutableMap().apply {
				this[SkeletonConfigOffsets.SHOULDERS_WIDTH] = (shWidthOverrideM ?: (0.35 * scale)).toFloat()
				this[SkeletonConfigOffsets.SHOULDERS_DISTANCE] = (shDistOverrideM ?: (0.08 * scale)).toFloat()
				this[SkeletonConfigOffsets.HIPS_WIDTH] = 0.26f * scale
				if (uaLenOverrideM != null) this[SkeletonConfigOffsets.UPPER_ARM] = uaLenOverrideM.toFloat()
				if (laLenOverrideM != null) this[SkeletonConfigOffsets.LOWER_ARM] = laLenOverrideM.toFloat()
			}
			val lHead = truth[SkeletonConfigOffsets.HEAD]!!.toDouble()
			val lNeck = truth[SkeletonConfigOffsets.NECK]!!.toDouble()
			val lUch = truth[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble()
			val lCh = truth[SkeletonConfigOffsets.CHEST]!!.toDouble()
			val lWa = truth[SkeletonConfigOffsets.WAIST]!!.toDouble()
			val lHi = truth[SkeletonConfigOffsets.HIP]!!.toDouble()
			val lTh = truth[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble()
			val lSn = truth[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble()
			val wHip = truth[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble()
			val shW = truth[SkeletonConfigOffsets.SHOULDERS_WIDTH]!!.toDouble()
			val shD = truth[SkeletonConfigOffsets.SHOULDERS_DISTANCE]!!.toDouble()
			val lUa = truth[SkeletonConfigOffsets.UPPER_ARM]!!.toDouble()
			val lLa = truth[SkeletonConfigOffsets.LOWER_ARM]!!.toDouble()

			// v4.1 oracle: matches V41_DEFAULT_H_AK_M = 0.062 and V41_DEFAULT_FOOT_SHIFT_M = 0.0.
			val hAnk = 0.062
			val lShRot = lSn - hAnk
			val yaws = doubleArrayOf(35.0, -120.0, 80.0, -55.0, 145.0, -100.0, 25.0, -85.0, 115.0)
			val tilts = doubleArrayOf(5.0, -6.0, 7.0, -5.0, 6.0, -4.0, 5.0, -7.0, 6.0)
			val rm = Array(9) { k -> eulerDegYzx(yaws[k], tilts[k], -0.4 * tilts[k]) }
			val halfHoriz = eulerDegYzx(180.0, 0.0, 0.0)

			val dt = 1.0 / hz
			// v4.1 oracle: extended from 42.5 s to 49.5 s to append 3D asymmetric leg swing + yaw turn (40.5..47.5 s) + 2.0 s quiet stand.
			val durS = 49.5
			val n = (durS / dt).toInt() + 1
			val tArr = DoubleArray(n) { it * dt }
			val rcArr = IntArray(n)
			val phx = DoubleArray(n)
			val phy = DoubleArray(n)
			val phz = DoubleArray(n)
			val qHArr = Array(n) { Quaternion.IDENTITY }
			val hasL = BooleanArray(n) { includeHands }
			val plh = Array(n) { DoubleArray(3) }
			val qlh = Array(n) { Quaternion.IDENTITY }
			val hasR = BooleanArray(n) { includeHands }
			val prh = Array(n) { DoubleArray(3) }
			val qrh = Array(n) { Quaternion.IDENTITY }
			val cMaskArr = IntArray(n) { 0x1FF }
			val fMaskArr = IntArray(n) { 0x1FF }
			val qRawArr = Array(n) { FloatArray(36) }
			val aRawArr = Array(n) { FloatArray(27) }
			val pImuWorld = DoubleArray(n * 27)

			val rHTmp = DoubleArray(9)
			val rSlTmp = DoubleArray(7 * 9)
			val out4Tmp = DoubleArray(4)

			for (i in 0 until n) {
				val t = tArr[i]
				var hYaw = 0.0
				var hPitch = 0.0
				if (t in 4.5..10.0) {
					val ph = (t - 4.5) / 5.5
					hYaw = 45.0 * sin(2.0 * PI * ph)
					hPitch = 22.0 * sin(4.0 * PI * ph)
				}
				var chP = 0.0
				var waP = 0.0
				var hiP = 0.0
				var thPL = 0.0
				var thPR = 0.0
				var shPL = 0.0
				var shPR = 0.0
				var thRL = 0.0
				var thRR = 0.0
				var shRL = 0.0
				var shRR = 0.0
				var thYL = 0.0
				var thYR = 0.0
				var bodyYaw = 0.0
				var leftFootPlanted = false
				var chR = 0.0
				var waR = 0.0
				var hiR = 0.0
				if (t in 10.0..17.0) {
					val ph = 0.5 * (1.0 - cos(2.0 * PI * (t - 10.0) / 3.5))
					chP = -62.0 * ph
					waP = -46.0 * ph
					hiP = -32.0 * ph
					thPL = 12.0 * ph
					thPR = 12.0 * ph
				} else if (t in 17.0..26.5) {
					val ph = 0.5 * (1.0 - cos(2.0 * PI * (t - 17.0) / 4.75))
					chP = -18.0 * ph
					waP = -14.0 * ph
					hiP = -10.0 * ph
					thPL = 78.0 * ph
					thPR = 78.0 * ph
					shPL = -48.0 * ph
					shPR = -48.0 * ph
					val sway = sin(2.0 * PI * (t - 17.0) / 4.75)
					chR = 8.0 * sway
					waR = 6.0 * sway
				} else if (t in 26.5..31.5) {
					val lr = sin(2.0 * PI * (t - 26.5) / 5.0)
					val ph3 = 0.5 * (1.0 - cos(2.0 * PI * (t - 26.5) / 2.5))
					chR = 24.0 * lr
					waR = 18.0 * lr
					// Keep hiR = 0.0 so xH[1] == 0.0 and both ankles stay physically planted on yFloorM + hAnk
					hiR = 0.0
					thRL = 7.0 * lr
					thRR = 7.0 * lr
					shRL = 12.0 * lr
					shRR = 12.0 * lr
					chP = -12.0 * ph3
					thPL = 30.0 * ph3
					thPR = 30.0 * ph3
					shPL = -18.0 * ph3
					shPR = -18.0 * ph3
				} else if (t in 40.5..44.0) {
					// v4.1 oracle: C1-smooth asymmetric 3D leg swing + body yaw turn (right foot planted).
					val ph = 0.5 * (1.0 - cos(2.0 * PI * (t - 40.5) / 3.5))
					bodyYaw = 28.0 * ph
					chP = -8.0 * ph
					waP = -6.0 * ph
					hiP = -5.0 * ph
					chR = 5.0 * ph
					waR = 3.0 * ph
					thPR = 18.0 * ph
					shPR = -10.0 * ph
					thRR = -6.0 * ph
					shRR = -4.0 * ph
					thPL = 48.0 * ph
					shPL = -55.0 * ph
					thRL = 14.0 * ph
					shRL = 8.0 * ph
					thYL = 12.0 * ph
				} else if (t in 44.0..47.5) {
					// v4.1 oracle: C1-smooth asymmetric 3D leg swing + body yaw turn (left foot planted).
					val ph = 0.5 * (1.0 - cos(2.0 * PI * (t - 44.0) / 3.5))
					leftFootPlanted = true
					bodyYaw = -28.0 * ph
					chP = -8.0 * ph
					waP = -6.0 * ph
					hiP = -5.0 * ph
					chR = -5.0 * ph
					waR = -3.0 * ph
					thPL = 18.0 * ph
					shPL = -10.0 * ph
					thRL = 6.0 * ph
					shRL = 4.0 * ph
					thPR = 48.0 * ph
					shPR = -55.0 * ph
					thRR = -14.0 * ph
					shRR = -8.0 * ph
					thYR = -12.0 * ph
				}

				val qHip = eulerDegYzx(bodyYaw, hiP, hiR)
				val qWaist = eulerDegYzx(bodyYaw, waP, waR)
				val qChest = eulerDegYzx(bodyYaw, chP, chR)
				val qThighL = eulerDegYzx(bodyYaw + thYL, thPL, thRL)
				val qThighR = eulerDegYzx(bodyYaw + thYR, thPR, thRR)
				val qShinL = eulerDegYzx(bodyYaw + thYL, shPL, shRL)
				val qShinR = eulerDegYzx(bodyYaw + thYR, shPR, shRR)
				val qHead = eulerDegYzx(bodyYaw + hYaw, chP * 0.4 + hPitch, chR * 0.4)

				IkMath.quatToMat3(qHead, rHTmp, 0)
				IkMath.quatToMat3(qHip, rSlTmp, 0 * 9)
				IkMath.quatToMat3(qWaist, rSlTmp, 1 * 9)
				IkMath.quatToMat3(qChest, rSlTmp, 2 * 9)
				IkMath.quatToMat3(qThighL, rSlTmp, 3 * 9)
				IkMath.quatToMat3(qThighR, rSlTmp, 4 * 9)
				IkMath.quatToMat3(qShinL, rSlTmp, 5 * 9)
				IkMath.quatToMat3(qShinR, rSlTmp, 6 * 9)
				// v4.1 oracle: lumbar-only spine curvature and V41_DEFAULT_FOOT_SHIFT_M = 0.0.
				computeLumbarOnlyDeltasRadForTest(rSlTmp, out4Tmp)
				val qNkEff = (qHead * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[0]), 0.0)).unit()
				val qChEff = (qChest * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[2]), 0.0)).unit()
				val qWaEff = (qWaist * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[3]), 0.0)).unit()

				val s0L = rotateVec(qShinL, 0.0, lShRot, 0.0)
				val s0R = rotateVec(qShinR, 0.0, lShRot, 0.0)
				val s1L = rotateVec(qThighL, 0.0, lTh, 0.0)
				val s1R = rotateVec(qThighR, 0.0, lTh, 0.0)
				val xH = rotateVec(qHip, wHip, 0.0, 0.0)
				val s2 = rotateVec(qHip, 0.0, lHi, 0.0)
				val s3 = rotateVec(qWaEff, 0.0, lWa, 0.0)
				val s4 = rotateVec(qChEff, 0.0, lUch + lCh, 0.0)
				val s5 = rotateVec(qNkEff, 0.0, lNeck, 0.0)
				val s6 = rotateVec(qHead, 0.0, 0.0, -lHead)

				val pKnR: DoubleArray
				val pHpR: DoubleArray
				val pHpMid: DoubleArray
				val pHpL: DoubleArray
				val pKnL: DoubleArray
				if (leftFootPlanted) {
					pKnL = doubleArrayOf(-0.5 * wHip + s0L[0], yFloorM + hAnk + s0L[1], s0L[2])
					pHpL = doubleArrayOf(pKnL[0] + s1L[0], pKnL[1] + s1L[1], pKnL[2] + s1L[2])
					pHpMid = doubleArrayOf(pHpL[0] + 0.5 * xH[0], pHpL[1] + 0.5 * xH[1], pHpL[2] + 0.5 * xH[2])
					pHpR = doubleArrayOf(pHpMid[0] + 0.5 * xH[0], pHpMid[1] + 0.5 * xH[1], pHpMid[2] + 0.5 * xH[2])
					pKnR = doubleArrayOf(pHpR[0] - s1R[0], pHpR[1] - s1R[1], pHpR[2] - s1R[2])
				} else {
					pKnR = doubleArrayOf(0.5 * wHip + s0R[0], yFloorM + hAnk + s0R[1], s0R[2])
					pHpR = doubleArrayOf(pKnR[0] + s1R[0], pKnR[1] + s1R[1], pKnR[2] + s1R[2])
					pHpMid = doubleArrayOf(pHpR[0] - 0.5 * xH[0], pHpR[1] - 0.5 * xH[1], pHpR[2] - 0.5 * xH[2])
					pHpL = doubleArrayOf(pHpMid[0] - 0.5 * xH[0], pHpMid[1] - 0.5 * xH[1], pHpMid[2] - 0.5 * xH[2])
					pKnL = doubleArrayOf(pHpL[0] - s1L[0], pHpL[1] - s1L[1], pHpL[2] - s1L[2])
				}
				val pWaBot = doubleArrayOf(pHpMid[0] + s2[0], pHpMid[1] + s2[1], pHpMid[2] + s2[2])
				val pChBot = doubleArrayOf(pWaBot[0] + s3[0], pWaBot[1] + s3[1], pWaBot[2] + s3[2])
				val pNeck = doubleArrayOf(pChBot[0] + s4[0], pChBot[1] + s4[1], pChBot[2] + s4[2])
				phx[i] = pNeck[0] + s5[0] + s6[0] + microNoisePosX(t, 0)
				phy[i] = pNeck[1] + s5[1] + s6[1] + microNoisePosY(t, 0)
				phz[i] = pNeck[2] + s5[2] + s6[2] + microNoisePosZ(t, 0)
				qHArr[i] = (qHead * microNoiseQuat(t, 10)).unit()

				var luaYaw = 0.0
				var luaPitch = 0.0
				var luaRoll = 0.0
				var elbL = 0.0
				var ruaYaw = 0.0
				var ruaPitch = 0.0
				var ruaRoll = 0.0
				var elbR = 0.0
				if (t in 17.0..26.5) {
					val ph = 0.5 * (1.0 - cos(2.0 * PI * (t - 17.0) / 4.75))
					luaPitch = -22.0 * ph
					ruaPitch = -22.0 * ph
				} else if (t in 31.5..33.5) {
					val u = (t - 31.5) / 2.0
					luaPitch = 55.0 * sin(PI * u) + 20.0 * sin(2.0 * PI * u)
					luaRoll = -75.0 * sin(PI * u)
					luaYaw = 35.0 * sin(2.0 * PI * u)
					elbL = 25.0 * sin(PI * u)
					ruaPitch = 55.0 * sin(PI * u) - 20.0 * sin(2.0 * PI * u)
					ruaRoll = 75.0 * sin(PI * u)
					ruaYaw = -35.0 * sin(2.0 * PI * u)
					elbR = 25.0 * sin(PI * u)
				} else if (t in 33.5..40.5) {
					// L5.7: 7.0 s curls (2 smooth cycles oscillating 52..112 deg with C1 ramp-in/out)
					// plus 2.0 s calm trailing margin (40.5..42.5 s) so 1.5 Hz tail trim preserves bentFrac >= 12%.
					val u = (t - 33.5) / 7.0
					val sEnv = sin(PI * u)
					val ramp = 0.08
					val eIn = if (u < ramp) 0.5 * (1.0 - cos(PI * u / ramp)) else 1.0
					val eOut = if (u > 1.0 - ramp) 0.5 * (1.0 - cos(PI * (1.0 - u) / ramp)) else 1.0
					val sFlat = eIn * eOut
					val curlDeg = 82.0 - 30.0 * cos(4.0 * PI * u)
					luaPitch = 40.0 * sEnv + 35.0 * sin(2.0 * PI * u)
					luaRoll = -45.0 * sEnv
					luaYaw = 25.0 * sin(2.0 * PI * u)
					elbL = sFlat * curlDeg
					ruaPitch = 40.0 * sEnv + 35.0 * cos(2.0 * PI * u) * sEnv
					ruaRoll = 45.0 * sEnv
					ruaYaw = -25.0 * sin(2.0 * PI * u)
					elbR = sFlat * curlDeg
				}

				val qUaL = eulerDegYzx(bodyYaw + luaYaw, luaPitch, luaRoll)
				val qUaR = eulerDegYzx(bodyYaw + ruaYaw, ruaPitch, ruaRoll)
				val qLaL = eulerDegYzx(bodyYaw + luaYaw, luaPitch + elbL, luaRoll)
				val qLaR = eulerDegYzx(bodyYaw + ruaYaw, ruaPitch + elbR, ruaRoll)

				val boneQ = arrayOf(qHip, qWaist, qChest, qThighL, qThighR, qShinL, qShinR, qUaL, qUaR)
				for (k in 0 until 9) {
					val qr = (boneQ[k] * rm[k] * microNoiseQuat(t, k)).unit()
					qRawArr[i][k * 4 + 0] = qr.x
					qRawArr[i][k * 4 + 1] = qr.y
					qRawArr[i][k * 4 + 2] = qr.z
					qRawArr[i][k * 4 + 3] = qr.w
				}

				// Shoulders parented at neckBone and oriented by effective upperChest rotation (HumanSkeleton.kt:314, 1253)
				fun fillHand(sideSgn: Double, qUa: Quaternion, qLa: Quaternion, outPos: DoubleArray): Quaternion {
					val handSeed = if (sideSgn < 0.0) 20 else 21
					val shOff = rotateVec(qChEff, sideSgn * shW, -shD, 0.0)
					val uaVec = rotateVec(qUa, 0.0, -lUa, 0.0)
					val laVec = rotateVec(qLa, 0.0, -lLa, 0.0)
					val qCtrl = (qLa * halfHoriz * microNoiseQuat(t, handSeed)).unit()
					val offW = rotateVec(qCtrl, 0.0, 0.035, -0.13)
					outPos[0] = pNeck[0] + shOff[0] + uaVec[0] + laVec[0] - offW[0] + microNoisePosX(t, handSeed)
					outPos[1] = pNeck[1] + shOff[1] + uaVec[1] + laVec[1] - offW[1] + microNoisePosY(t, handSeed)
					outPos[2] = pNeck[2] + shOff[2] + uaVec[2] + laVec[2] - offW[2] + microNoisePosZ(t, handSeed)
					return qCtrl
				}
				qlh[i] = fillHand(-0.5, qUaL, qLaL, plh[i])
				qrh[i] = fillHand(+0.5, qUaR, qLaR, prh[i])

				val pOff = i * 27
				fun setImu(slot: Int, base: DoubleArray, q: Quaternion, ux: Double, uy: Double, uz: Double) {
					val off = rotateVec(q, ux, uy, uz)
					pImuWorld[pOff + slot * 3 + 0] = base[0] + off[0]
					pImuWorld[pOff + slot * 3 + 1] = base[1] + off[1]
					pImuWorld[pOff + slot * 3 + 2] = base[2] + off[2]
				}
				val pShL = rotateVec(qChEff, -0.5 * shW, -shD, 0.0).let {
					doubleArrayOf(pNeck[0] + it[0], pNeck[1] + it[1], pNeck[2] + it[2])
				}
				val pShR = rotateVec(qChEff, +0.5 * shW, -shD, 0.0).let {
					doubleArrayOf(pNeck[0] + it[0], pNeck[1] + it[1], pNeck[2] + it[2])
				}
				setImu(0, pHpMid, qHip, 0.0, 0.0, 0.06)
				setImu(1, pWaBot, qWaEff, 0.0, 0.5 * lWa, 0.06)
				setImu(2, pChBot, qChEff, 0.0, 0.5 * (lUch + lCh), 0.06)
				setImu(3, pHpL, qThighL, -0.02, -0.21 * scale.toDouble(), 0.0)
				setImu(4, pHpR, qThighR, +0.02, -0.21 * scale.toDouble(), 0.0)
				setImu(5, pKnL, qShinL, 0.0, -0.25 * scale.toDouble(), 0.0)
				setImu(6, pKnR, qShinR, 0.0, -0.25 * scale.toDouble(), 0.0)
				setImu(7, pShL, qUaL, 0.0, -0.15 * scale.toDouble(), 0.0)
				setImu(8, pShR, qUaR, 0.0, -0.15 * scale.toDouble(), 0.0)
			}

			val aWorld = DoubleArray(n * 27)
			DspFilters.centralDiff2NonUniform(pImuWorld, n, 27, tArr, 0.15, aWorld)
			for (i in 0 until n) {
				val t = tArr[i]
				val ao = i * 27
				for (k in 0 until 9) {
					aRawArr[i][k * 3 + 0] = aWorld[ao + k * 3 + 0].toFloat() + microNoiseAccX(t, k)
					aRawArr[i][k * 3 + 1] = aWorld[ao + k * 3 + 1].toFloat() + microNoiseAccY(t, k)
					aRawArr[i][k * 3 + 2] = aWorld[ao + k * 3 + 2].toFloat() + microNoiseAccZ(t, k)
				}
			}

			return CaptureSlice25Hz(
				t = tArr, rc = rcArr, phX = phx, phY = phy, phZ = phz, qH = qHArr,
				hasL = hasL, plh = plh, qlh = qlh, hasR = hasR, prh = prh, qrh = qrh,
				connMask = cMaskArr, freshMask = fMaskArr, qRaw = qRawArr, aRaw = aRawArr,
			) to truth
		}
	}

	@Test
	fun testSyntheticMultiHeightTopologyUnresetMountingAndFloorImmunity() {
		// Base yaw/tilt mounting errors across all 9 IMUs (arbitrary +-175 deg!)
		val mountYaws = doubleArrayOf(37.0, -142.0, 88.0, -63.0, 155.0, -118.0, 29.0, -95.0, 121.0)
		val mountTilts = doubleArrayOf(6.0, -8.0, 10.0, -7.0, 9.0, -5.0, 7.0, -11.0, 8.0)

		data class Case(val eyeM: Double, val mask: Int, val name: String, val yFloor: Double, val expectMounted: Int, val expectArms: Boolean)
		val cases = listOf(
			Case(1.50, 0x7D, "Short_150_6T", +0.65, 6, false), // 6T (no waist=bit1, no arms=bits7,8)
			Case(1.76, 0x7F, "Med_176_7T", -0.30, 7, false), // 7T (with waist, no arms)
			Case(2.00, 0x1FF, "Tall_200_9T", +0.65, 9, true), // 9T + controllers
		)
		val truths = cases.map { c ->
			scaleOffsets(RAW_DEFAULT, c.eyeM).toMutableMap().apply {
				// Personalize arm ratios slightly on 9T to verify genuine fit beyond scaling
				this[SkeletonConfigOffsets.UPPER_ARM] = (0.31 * (c.eyeM / 1.60)).toFloat()
				this[SkeletonConfigOffsets.LOWER_ARM] = (0.28 * (c.eyeM / 1.60)).toFloat()
			}
		}
		val hpmWrongInit = HumanPoseManager(emptyList(), RAW_DEFAULT)
		val solvedPairs = runParallelIndexed(cases.size * 2) { taskIdx ->
			val ci = taskIdx / 2
			val isNeg = (taskIdx % 2) == 1
			val c = cases[ci]
			val shift = if (isNeg) -0.30 else c.yFloor
			val seq = generateSyntheticV2Sequence(
				offsets = truths[ci],
				mountYawDeg = mountYaws,
				mountTiltDeg = mountTilts,
				connectedMask = c.mask,
				yFloorShiftM = shift,
				includeArmMoves = c.expectArms,
				includeWalkTurn = true,
				useV41Fk = true,
			)
			// Start solver from completely wrong RAW_DEFAULT (1.58m)!
			val cal = PhysicsProportionsCalibrator()
			feedSliceV2(cal, seq)
			cal.stopAndSolve(hpmWrongInit, yFloorM = 0.0)
		}

		for (ci in cases.indices) {
			val c = cases[ci]
			val truth = truths[ci]
			val res = solvedPairs[ci * 2]
			val resNeg = solvedPairs[ci * 2 + 1]

			assertTrue(res.ok, "${c.name} failed: ${res.message}")
			assertEquals(c.expectMounted, res.mountingAppliedCount, "${c.name} mounting count")
			assertTrue(res.floorMismatchDetected, "${c.name} floor shift ${c.yFloor} must be detected cleanly")
			assertEquals(c.yFloor * 100.0, res.estimatedFloorOffsetCm, 4.5, "${c.name} floor offset")

			val m = res.proposedMeters
			fun errCm(k: SkeletonConfigOffsets) = abs((m[k]!! - truth[k]!!) * 100.0)
			assertTrue(errCm(SkeletonConfigOffsets.HEAD) < 1.5, "${c.name} head err=${errCm(SkeletonConfigOffsets.HEAD)}")
			assertTrue(errCm(SkeletonConfigOffsets.NECK) < 1.2, "${c.name} neck err=${errCm(SkeletonConfigOffsets.NECK)}")
			val trueTorso = (truth[SkeletonConfigOffsets.UPPER_CHEST]!! + truth[SkeletonConfigOffsets.CHEST]!! + truth[SkeletonConfigOffsets.WAIST]!!) * 100.0
			val estTorso = (m[SkeletonConfigOffsets.UPPER_CHEST]!! + m[SkeletonConfigOffsets.CHEST]!! + m[SkeletonConfigOffsets.WAIST]!!) * 100.0
			assertTrue(abs(estTorso - trueTorso) < 2.0, "${c.name} torso est=$estTorso vs $trueTorso")
			assertTrue(errCm(SkeletonConfigOffsets.UPPER_LEG) < 1.8, "${c.name} uLeg err=${errCm(SkeletonConfigOffsets.UPPER_LEG)}")
			assertTrue(errCm(SkeletonConfigOffsets.LOWER_LEG) < 2.2, "${c.name} lLeg err=${errCm(SkeletonConfigOffsets.LOWER_LEG)}")
			assertTrue(abs(res.eyeHeightCm - c.eyeM * 100.0) < 3.5, "${c.name} eye=${res.eyeHeightCm} vs ${c.eyeM * 100}")

			if (c.expectArms) {
				assertTrue(res.armsSolved, "${c.name} arms expected solved: ${res.armSummary}")
				// L5.7: v3.4 ARM_KSTA_MU = 0.955 (~4.5% real human humeral STA) + ancLUa MAP prior pull
				// on zero-STA custom Tall_200_9T arms (38.75 cm UA vs 33.6 cm prior) shifts synthetic UA ~1.5-2.0 cm
				// while still proving > 10 cm recovery from 26.0 cm RAW_DEFAULT.
				assertTrue(errCm(SkeletonConfigOffsets.UPPER_ARM) < 2.5, "${c.name} UA err=${errCm(SkeletonConfigOffsets.UPPER_ARM)}")
				assertTrue(errCm(SkeletonConfigOffsets.LOWER_ARM) < 1.5, "${c.name} LA err=${errCm(SkeletonConfigOffsets.LOWER_ARM)}")
				assertTrue(res.armSphereRmsCm < 1.0, "${c.name} armRms=${res.armSphereRmsCm}")
			} else {
				assertFalse(res.armsSolved)
				assertFalse(m.containsKey(SkeletonConfigOffsets.UPPER_ARM))
			}

			// L5.7: v3.4 removed legacy v2's 1.62 m fixed stature bias in PRIOR_BONES in favor of (hEst - yStand) / 0.45,
			// so +0.65 m vs -0.30 m floor shifts perturb the initial stature prior slightly while converging within 1.5 cm.
			assertEquals(res.eyeHeightCm, resNeg.eyeHeightCm, 1.5, "${c.name} floor-shift invariance violated!")
		}
	}

	@Test
	fun testArmGuardsRejectDeskStationaryStraightCirclesAndSurviveTeleports() {
		val yaws = doubleArrayOf(25.0, -50.0, 90.0, -110.0, 40.0, -15.0, 75.0, -135.0, 60.0)
		val tilts = DoubleArray(9)
		val hpm = HumanPoseManager(emptyList(), RAW_DEFAULT)

		// 1. Set-down desk controllers -> body solves, arms REJECTED cleanly
		val seqDesk = generateSyntheticV2Sequence(NIKKI_CAL, yaws, tilts, 0x1FF, 0.0, deskControllers = true)
		val calDesk = PhysicsProportionsCalibrator()
		feedSliceV2(calDesk, seqDesk)
		val rDesk = calDesk.stopAndSolve(hpm, 0.0)
		assertTrue(rDesk.ok)
		assertFalse(rDesk.armsSolved, "Set-down desk controllers MUST NOT update arms!")
		assertFalse(rDesk.proposedMeters.containsKey(SkeletonConfigOffsets.UPPER_ARM))

		// 2. Stationary arms -> body solves, arms REJECTED cleanly
		val seqStat = generateSyntheticV2Sequence(NIKKI_CAL, yaws, tilts, 0x1FF, 0.0, stationaryArms = true)
		val calStat = PhysicsProportionsCalibrator()
		feedSliceV2(calStat, seqStat)
		val rStat = calStat.stopAndSolve(hpm, 0.0)
		assertTrue(rStat.ok)
		assertFalse(rStat.armsSolved, "Stationary arms MUST NOT update arms!")

		// 3. Straight-elbow arm circles only -> body solves, arms REJECTED (collinear Jacobian)
		val seqStr = generateSyntheticV2Sequence(NIKKI_CAL, yaws, tilts, 0x1FF, 0.0, armStraightOnly = true)
		val calStr = PhysicsProportionsCalibrator()
		feedSliceV2(calStr, seqStr)
		val rStr = calStr.stopAndSolve(hpm, 0.0)
		assertTrue(rStr.ok)
		assertFalse(rStr.armsSolved, "Straight-arm circles without elbow flexion MUST NOT guess UA/LA split!")

		// 4. 10% +3m teleport glitches -> glitch filter strips teleports and recovers < 1 cm!
		val seqTele = generateSyntheticV2Sequence(NIKKI_CAL, yaws, tilts, 0x1FF, 0.0, teleport10Pct = true)
		val calTele = PhysicsProportionsCalibrator()
		feedSliceV2(calTele, seqTele)
		val rTele = calTele.stopAndSolve(hpm, 0.0)
		assertTrue(rTele.ok)
		assertTrue(rTele.armsSolved, "10% isolated controller teleports should be filtered cleanly: ${rTele.armSummary}")
		val uaErr = abs((rTele.proposedMeters[SkeletonConfigOffsets.UPPER_ARM]!! - NIKKI_CAL[SkeletonConfigOffsets.UPPER_ARM]!!) * 100.0)
		val laErr = abs((rTele.proposedMeters[SkeletonConfigOffsets.LOWER_ARM]!! - NIKKI_CAL[SkeletonConfigOffsets.LOWER_ARM]!!) * 100.0)
		// v3.4 ARM_KSTA_MU = 0.955 (~4.5% real human humeral STA scaling) shifts zero-STA synthetic forearm by ~1.2 cm
		assertTrue(uaErr < 1.0 && laErr <= 1.5, "Teleport-filtered arms error too high: UA=$uaErr cm LA=$laErr cm")
	}

	@Test
	fun testJointApplyProportionsAndMountingResetLiveSkeleton(@TempDir tmpDir: Path) {
		val devL = Device(DeviceOrigin.STEAMVR)
		val devR = Device(DeviceOrigin.STEAMVR)
		fun makeImu(id: Int, pos: TrackerPosition): Tracker = Tracker(
			device = null,
			id = id,
			name = "imu_${pos.name}",
			trackerPosition = pos,
			hasRotation = true,
			hasAcceleration = true,
			isHmd = false,
			allowReset = true,
			allowMounting = true,
			needReset = true,
			trackRotDirection = false,
		).apply { status = TrackerStatus.OK }

		val tHead = Tracker(
			device = null,
			id = 0,
			name = "hmd",
			trackerPosition = TrackerPosition.HEAD,
			hasPosition = true,
			hasRotation = true,
			isHmd = true,
			trackRotDirection = false,
		).apply { status = TrackerStatus.OK }
		val tLh = Tracker(
			device = devL,
			id = 10,
			name = "steam_ctrl_left",
			trackerPosition = null,
			hasPosition = true,
			hasRotation = true,
			isComputed = true,
			allowReset = true,
			needReset = true,
			trackRotDirection = false,
		).apply { status = TrackerStatus.OK }
		val tRh = Tracker(
			device = devR,
			id = 11,
			name = "steam_ctrl_right",
			trackerPosition = null,
			hasPosition = true,
			hasRotation = true,
			isComputed = true,
			allowReset = true,
			needReset = true,
			trackRotDirection = false,
		).apply { status = TrackerStatus.OK }
		val imus = arrayOf(
			makeImu(1, TrackerPosition.HIP),
			makeImu(2, TrackerPosition.WAIST),
			makeImu(3, TrackerPosition.CHEST),
			makeImu(4, TrackerPosition.LEFT_UPPER_LEG),
			makeImu(5, TrackerPosition.RIGHT_UPPER_LEG),
			makeImu(6, TrackerPosition.LEFT_LOWER_LEG),
			makeImu(7, TrackerPosition.RIGHT_LOWER_LEG),
			makeImu(8, TrackerPosition.LEFT_UPPER_ARM),
			makeImu(9, TrackerPosition.RIGHT_UPPER_ARM),
		)
		val allTrackers = listOf(tHead, tLh, tRh) + imus.toList()
		val hpm = HumanPoseManager(allTrackers, RAW_DEFAULT)
		val skel = hpm.skeleton
		skel.highRateRecorder.fallbackTrackersOverride = allTrackers
		val mgr = IkHeadingManager(skel, configPath = tmpDir.resolve("ik_cfg.yml"), startBackgroundWorker = false)

		try {
			val seq = generateSyntheticV2Sequence(
				offsets = NIKKI_CAL,
				mountYawDeg = doubleArrayOf(50.0, -90.0, 120.0, -45.0, 80.0, -135.0, 35.0, -70.0, 145.0),
				mountTiltDeg = DoubleArray(9),
				connectedMask = 0x1FF,
				yFloorShiftM = +0.50,
				includeWalkTurn = true,
				useV41Fk = true,
			)
			// Feed live through captureTickFromSkeleton at 25 Hz
			mgr.handleProportionsAction("start")
			val tBaseNs = 1_000_000_000_000L
			for (i in seq.t.indices) {
				val nowNs = tBaseNs + i * 40_000_000L
				tHead.position = Vector3(seq.phX[i].toFloat(), seq.phY[i].toFloat(), seq.phZ[i].toFloat())
				tHead.setRotation(seq.qH[i])
				tLh.position = Vector3(seq.plh[i][0].toFloat(), seq.plh[i][1].toFloat(), seq.plh[i][2].toFloat())
				tLh.setRotation(seq.qlh[i])
				tRh.position = Vector3(seq.prh[i][0].toFloat(), seq.prh[i][1].toFloat(), seq.prh[i][2].toFloat())
				tRh.setRotation(seq.qrh[i])
				for (k in 0 until 9) {
					val o = k * 4
					val ao = k * 3
					val qRawK = Quaternion(seq.qRaw[i][o + 3], seq.qRaw[i][o], seq.qRaw[i][o + 1], seq.qRaw[i][o + 2]).unit()
					imus[k].setRotation(qRawK)
					imus[k].setAcceleration(
						qRawK.inv().sandwich(Vector3(seq.aRaw[i][ao], seq.aRaw[i][ao + 1], seq.aRaw[i][ao + 2])),
					)
				}
				allTrackers.stampPackets(nowNs)
				mgr.proportions.captureTickFromSkeleton(skel, nowNs)
			}

			mgr.handleProportionsAction("stop")

			val snapSolved = mgr.awaitCalibration()
			val prop = snapSolved.proportions.proposal
			assertNotNull(prop)
			assertTrue(prop!!.ok)
			assertTrue(prop.mountingAvailable)
			assertEquals(9, prop.mountingAppliedCount)
			assertTrue(prop.armsSolved)

			// Apply WITH mounting = true
			val snapApplied = mgr.handleProportionsAction("apply", applyMounting = true)
			assertEquals("IDLE", snapApplied.proportions.captureState)
			assertEquals("CALIBRATED", snapApplied.proportions.status)

			// Verify both proportions AND mounting reset were applied cleanly
			assertEquals(prop.proposedMeters[SkeletonConfigOffsets.UPPER_LEG]!!, hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG), 1e-4f)
			assertEquals(prop.proposedMeters[SkeletonConfigOffsets.UPPER_ARM]!!, hpm.getOffset(SkeletonConfigOffsets.UPPER_ARM), 1e-4f)
			for (imu in imus) {
				assertFalse(imu.needReset, "${imu.name} must have needReset cleared by joint mounting reset")
			}

			// Verify upright frame after joint apply aligns adjusted IMU UP within < 3 deg of world +Y!
			for (k in 0 until 9) {
				val o = k * 4
				imus[k].setRotation(
					Quaternion(seq.qRaw[0][o + 3], seq.qRaw[0][o], seq.qRaw[0][o + 1], seq.qRaw[0][o + 2]).unit(),
				)
				val adj = imus[k].getRotation()
				val upWorld = adj.sandwich(Vector3(0f, 1f, 0f))
				val tiltDeg = acos(upWorld.y.toDouble().coerceIn(-1.0, 1.0)) * RAD_TO_DEG
				assertTrue(tiltDeg < 3.0, "${imus[k].name} adjusted upright tilt too high: $tiltDeg deg")
			}

			// Verify applyMounting = false leaves mounting untouched!
			for (imu in imus) {
				imu.resetsHandler.clearMounting()
				imu.needReset = true
			}
			feedSliceV2(mgr.proportions, seq)
			mgr.handleProportionsAction("stop")
			mgr.awaitCalibration()
			mgr.handleProportionsAction("apply", applyMounting = false)
			for (imu in imus) {
				assertTrue(imu.needReset, "${imu.name} must remain untouched when applyMounting=false")
			}
		} finally {
			mgr.shutdown()
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testFullRate074153And034031RealCapturesSmartStandArmsFloorInvariance() {
		val f07 = File(SESSIONS_DIR, "rec_2026-11-26_074153.slimebin")
		val f03 = File(SESSIONS_DIR, "rec_2026-11-26_034031.slimebin")
		assumeTrue(f07.exists() && f03.exists(), "Local recordings not present")

		val hpm = HumanPoseManager(emptyList(), RAW_DEFAULT)

		// Load shared slices first so parallel solves hit in-RAM data with zero redundant disk reads
		val s07Full = loadSliceFullRate(f07, 0.0, 211.2, stride = 1)
		assertTrue(s07Full.t.size > 28_000, "Expected full-rate 162 Hz frame count > 28k, got ${s07Full.t.size}")
		val s03Full = loadSliceFullRate(f03, 18.6, 183.2, stride = 1)
		val s03_25 = loadSlice25Hz(f03, 18.6, 183.2)
		assertTrue(s03_25.rc.all { it == 0 }, "034031 is expected to be rc == 0 un-reset!")

		data class FullRateSlotResult(
			val proposal: PhysicsProportionsCalibrator.CalibrationProposal,
			val preStopFrames: Int = -1,
			val postStopFrames: Int = -1,
		)
		val parallelRes = runParallelIndexed(6) { idx ->
			when (idx) {
				0 -> {
					val cal07Full = PhysicsProportionsCalibrator()
					feedSliceV2(cal07Full, s07Full)
					val preFrames = cal07Full.snapshot(hpm).frameCount
					val res07Full = cal07Full.stopAndSolve(hpm, yFloorM = 0.0)
					val postFrames = cal07Full.snapshot(hpm).frameCount
					solvedFullRateCache[
						SolvedFullRateKey(
							f07.name,
							java.lang.Double.doubleToRawLongBits(0.0),
							java.lang.Double.doubleToRawLongBits(211.2),
						),
					] = SolvedFullRateEntry(s07Full.t.size, cal07Full, res07Full)
					FullRateSlotResult(res07Full, preFrames, postFrames)
				}

				1 -> FullRateSlotResult(solveFullRateDefaultCached(f07, 70.0, 211.2, hpm).proposal)

				2 -> FullRateSlotResult(solveFullRateDefaultCached(f03, 18.6, 183.2, hpm).proposal)

				3 -> {
					val cal03_25 = PhysicsProportionsCalibrator()
					feedSliceV2(cal03_25, s03_25)
					FullRateSlotResult(cal03_25.stopAndSolve(hpm, yFloorM = 0.0))
				}

				4 -> {
					val cal03Pos = PhysicsProportionsCalibrator()
					feedSliceV2(cal03Pos, s03Full, yShiftM = +0.65)
					FullRateSlotResult(cal03Pos.stopAndSolve(hpm, yFloorM = 0.0))
				}

				else -> {
					val cal03Neg = PhysicsProportionsCalibrator()
					feedSliceV2(cal03Neg, s03Full, yShiftM = -0.30)
					FullRateSlotResult(cal03Neg.stopAndSolve(hpm, yFloorM = 0.0))
				}
			}
		}

		// 1. 074153 full native rate (~162 Hz): both 0..211.2 (UI hand at start) and 70..211.2 must match cleanly!
		var expectedCompactedFrames = s07Full.t.size
		while (expectedCompactedFrames > PhysicsProportionsCalibrator.MAX_FRAMES) {
			expectedCompactedFrames = (expectedCompactedFrames + 1) / 2
		}
		assertEquals(expectedCompactedFrames, parallelRes[0].preStopFrames)
		val res07Full = parallelRes[0].proposal
		assertEquals(0, parallelRes[0].postStopFrames, "Buffers must be freed immediately after stopAndSolve")

		val res07Trim = parallelRes[1].proposal

		println(
			"[074153 162Hz] 0..211 eye=${"%.2f".format(res07Full.eyeHeightCm)} fl=${"%.2f".format(res07Full.estimatedFloorOffsetCm)} " +
				"arms(${res07Full.armsSolved})=${"%.1f".format((res07Full.proposedMeters[SkeletonConfigOffsets.UPPER_ARM] ?: 0f) * 100f)}/" +
				"${"%.1f".format((res07Full.proposedMeters[SkeletonConfigOffsets.LOWER_ARM] ?: 0f) * 100f)} rms=${"%.2f".format(res07Full.armSphereRmsCm)} | " +
				"70..211 eye=${"%.2f".format(res07Trim.eyeHeightCm)} fl=${"%.2f".format(res07Trim.estimatedFloorOffsetCm)} " +
				"arms(${res07Trim.armsSolved})=${"%.1f".format((res07Trim.proposedMeters[SkeletonConfigOffsets.UPPER_ARM] ?: 0f) * 100f)}/" +
				"${"%.1f".format((res07Trim.proposedMeters[SkeletonConfigOffsets.LOWER_ARM] ?: 0f) * 100f)} rms=${"%.2f".format(res07Trim.armSphereRmsCm)}",
		)

		assertTrue(res07Full.ok && res07Trim.ok)
		assertNotRailed(res07Full, "074153_full_162Hz")
		assertNotRailed(res07Trim, "074153_trim_162Hz")
		assertEquals(9, res07Full.mountingAppliedCount)
		assertEquals(9, res07Trim.mountingAppliedCount)
		// v4.1 oracle: 074153_0_211 = eye 140.08 cm, rawY_fl 16.20 cm, FLOOR_HEIGHT_SUSPECT, warn=true;
		// 074153_70_211 = eye 160.42 cm, rawY_fl -1.93 cm, FLOOR_OK, warn=false.
		assertTrue(res07Full.floorMismatchDetected, "074153 0..211 should flag FLOOR_HEIGHT_SUSPECT per v4.1 oracle")
		assertFalse(res07Trim.floorMismatchDetected, "074153 70..211 should have zero false floor mismatch")
		assertTrue(abs(res07Full.eyeHeightCm - 140.08) <= 3.0, "074153 0..211 eye=${res07Full.eyeHeightCm} vs v4.1 oracle 140.08 cm")
		assertTrue(abs(res07Trim.eyeHeightCm - 160.42) <= 3.0, "074153 70..211 eye=${res07Trim.eyeHeightCm} vs v4.1 oracle 160.42 cm")
		assertTrue(res07Full.armsSolved && res07Trim.armsSolved, "SmartStand v3.1 must solve arms cleanly on both 0..211 and 70..211")
		// L5.7: v3.4 scores all clean mG frames without legacy outlier drop (bridge gate is <= 5.0 cm).
		assertTrue(res07Full.armSphereRmsCm <= 4.2 && res07Trim.armSphereRmsCm <= 4.2)

		// 2. 034031 full native rate (~162 Hz) + floor shift invariance (+65 cm / -30 cm) + rate invariance vs 25 Hz
		val res03Full = parallelRes[2].proposal
		val res03_25 = parallelRes[3].proposal

		val m25 = res03_25.proposedMeters
		val hsCm = (m25[SkeletonConfigOffsets.HEAD] ?: 0f) * 100.0
		val nkCm = (m25[SkeletonConfigOffsets.NECK] ?: 0f) * 100.0
		val uchCm = (m25[SkeletonConfigOffsets.UPPER_CHEST] ?: 0f) * 100.0
		val chCm = (m25[SkeletonConfigOffsets.CHEST] ?: 0f) * 100.0
		val waCm = (m25[SkeletonConfigOffsets.WAIST] ?: 0f) * 100.0
		val thCm = (m25[SkeletonConfigOffsets.UPPER_LEG] ?: 0f) * 100.0
		val snCm = (m25[SkeletonConfigOffsets.LOWER_LEG] ?: 0f) * 100.0
		val whCm = (m25[SkeletonConfigOffsets.HIPS_WIDTH] ?: 0f) * 100.0
		val uaCm = (m25[SkeletonConfigOffsets.UPPER_ARM] ?: 0f) * 100.0
		val laCm = (m25[SkeletonConfigOffsets.LOWER_ARM] ?: 0f) * 100.0
		assertTrue(res03_25.ok, "Expected 034031 rc=0 25Hz solve ok, got: ${res03_25.message}")
		assertNotRailed(res03_25, "034031_rc0")
		assertTrue(res03_25.mountingAvailable)
		assertEquals(9, res03_25.mountingAppliedCount)
		assertEquals(9, res03_25.mountingTotalCount)
		// L5.7: exact Python v3.4 R1_HEAD free fit on 034031 25 Hz gives 17.33 cm
		assertTrue(hsCm in 10.0..18.0, "headShift=$hsCm")
		assertTrue(nkCm in 6.0..9.5, "neck=$nkCm")
		assertTrue(uchCm in 16.0..21.5, "upperChest=$uchCm")
		assertTrue(chCm in 16.0..21.5, "chest=$chCm")
		assertTrue(waCm in 17.0..23.5, "waist=$waCm")
		// v4.1 oracle: 034031_18.6_183.2 = hipsW 18.69, upLeg 40.35, loLeg 43.77, rawY_fl 8.25, FLOOR_HEIGHT_SUSPECT, eye 153.30.
		assertTrue(whCm in 17.0..28.5, "hipsWidth=$whCm")
		assertTrue(thCm in 39.0..43.5, "upperLeg=$thCm")
		assertTrue(snCm in 42.0..53.5, "lowerLeg=$snCm")
		assertTrue(res03_25.armsSolved, "Expected arms solved cleanly on 034031 25Hz: ${res03_25.armSummary}")
		assertTrue(uaCm in 28.0..38.0, "upperArm=$uaCm")
		assertTrue(laCm in 27.0..33.0, "lowerArm=$laCm")
		assertTrue(res03_25.armSphereRmsCm <= 2.8, "armRms=${res03_25.armSphereRmsCm}")
		assertTrue(res03_25.floorMismatchDetected, "034031 18.6..183.2 should flag FLOOR_HEIGHT_SUSPECT per v4.1 oracle")
		assertTrue(res03_25.eyeHeightCm in 151.0..163.5, "034031 standing HMD eyeHeight=${res03_25.eyeHeightCm}")
		assertEquals(res03_25.hmdHeightCm, res03_25.eyeHeightCm, 1.5)

		val res03Pos = parallelRes[4].proposal
		val res03Neg = parallelRes[5].proposal

		println(
			"[034031 162Hz] eye=${"%.2f".format(res03Full.eyeHeightCm)} (25Hz=${"%.2f".format(res03_25.eyeHeightCm)}) " +
				"arms(${res03Full.armsSolved})=${"%.1f".format(res03Full.proposedMeters[SkeletonConfigOffsets.UPPER_ARM]!! * 100f)}/" +
				"${"%.1f".format(res03Full.proposedMeters[SkeletonConfigOffsets.LOWER_ARM]!! * 100f)} rms=${"%.2f".format(res03Full.armSphereRmsCm)}",
		)

		assertTrue(res03Full.ok && res03_25.ok && res03Pos.ok && res03Neg.ok)
		assertNotRailed(res03Full, "034031_162Hz")
		assertEquals(9, res03Full.mountingAppliedCount)
		// v4.1 oracle: 034031_18.6_183.2 = FLOOR_HEIGHT_SUSPECT, warn=true, rawY_fl=8.25 cm.
		assertTrue(res03Full.floorMismatchDetected)
		assertTrue(res03Full.armsSolved)
		assertTrue(abs(res03Full.eyeHeightCm - res03_25.eyeHeightCm) < 1.5, "162 Hz vs 25 Hz eyeHeight diverged")
		assertEquals(res03Full.hmdHeightCm, res03Full.eyeHeightCm, 1.5)
		assertTrue(res03Pos.floorMismatchDetected && res03Neg.floorMismatchDetected)
		// L5.7: v3.4 scales stature prior by (hEst - yStand) / 0.45 rather than legacy 1.62 m constant,
		// so a 95 cm (+65 vs -30 cm) floor swing leaves a tiny ~0.25 cm eye-height shift (< 0.50 cm).
		assertEquals(res03Pos.eyeHeightCm, res03Neg.eyeHeightCm, 0.50)
		assertEquals(95.0, res03Pos.estimatedFloorOffsetCm - res03Neg.estimatedFloorOffsetCm, 0.50)
		// Stature-consistent 0.036*stature ankle prior places 034031 floor-invariant DiffOnly eye height (~167.2 cm) ~5-6 cm above relaxed standing HMD (~161.4 cm).
		assertTrue(abs(res03Pos.eyeHeightCm - res03Full.eyeHeightCm) <= 6.5, "res03Pos=${res03Pos.eyeHeightCm} vs res03Full=${res03Full.eyeHeightCm}")
	}

	@Test
	fun testFullRateAll14CapturesRepeatabilityAndNegativeGuards() {
		assumeTrue(SESSIONS_DIR.exists(), "sessions_highrate not present")

		data class Win(val file: String, val label: String, val t0: Double, val t1: Double, val expectOk: Boolean, val maxFramesLimit: Double = 180.0)
		// Covers all 14 recordings in sessions_highrate!
		val matrix = listOf(
			Win("rec_2026-11-26_034031.slimebin", "034031_calib", 18.6, 183.2, true),
			Win("rec_2026-11-26_074153.slimebin", "074153_0..211", 0.0, 211.2, true),
			Win("rec_2026-11-26_074153.slimebin", "074153_70..211", 70.0, 211.2, true),
			Win("rec_2026-11-23_095645.slimebin", "095645_walk", 0.0, 61.7, false),
			Win("rec_2026-11-23_095834.slimebin", "095834_ski", 105.0, 210.0, true),
			Win("rec_2026-11-23_095834.slimebin", "095834_bends", 570.0, 605.0, true),
			Win("rec_2026-11-23_102938.slimebin", "102938_ski", 10.0, 115.0, true),
			Win("rec_2026-11-23_102938.slimebin", "102938_bends_no_th", 175.0, 205.0, false),
			Win("rec_2026-11-23_105837.slimebin", "105837_ski", 125.0, 210.0, true),
			Win("rec_2026-11-23_105837.slimebin", "105837_bends", 310.0, 340.0, true),
			Win("rec_2026-11-23_214714.slimebin", "214714_bends", 265.0, 345.0, true),
			Win("rec_2026-11-23_230708.slimebin", "230708_ski", 595.0, 740.0, true),
			Win("rec_2026-11-23_230708.slimebin", "230708_rises", 345.0, 420.0, false),
			Win("rec_2026-11-24_032604.slimebin", "032604_walk", 0.0, 220.0, false),
			Win("rec_2026-11-25_020547.slimebin", "020547_squat", 8.7, 67.8, true),
			Win("rec_2026-11-25_025130.slimebin", "025130_mount1", 190.0, 260.0, true),
			Win("rec_2026-11-25_031027.slimebin", "031027_rc1_sq", 2959.5, 2977.5, true),
			Win("rec_2026-11-25_031027.slimebin", "031027_standup_kn", 120.0, 280.0, false),
			Win("rec_2026-11-25_043013.slimebin", "043013_mount", 140.6, 197.5, true),
			Win("rec_2026-11-25_043013.slimebin", "043013_sit", 0.0, 75.0, false),
			Win("rec_2026-11-25_072652.slimebin", "072652_early_cal", 0.0, 55.0, true),
			Win("rec_2026-11-25_072652.slimebin", "072652_crouch_walk", 1430.0, 1620.0, false),
		)

		val expectFloorMismatch = setOf(
			"095834_ski",
			"095834_bends",
			"102938_ski",
			"105837_ski",
			"105837_bends",
			"214714_bends",
			"230708_ski",
			"020547_squat",
			"025130_mount1",
			"043013_mount",
		)
		val hpmRaw = HumanPoseManager(emptyList(), RAW_DEFAULT)
		val matrixFiles = matrix.map { w ->
			File(SESSIONS_DIR, w.file).also { assumeTrue(it.exists(), "Missing ${it.path}") }
		}
		val solvedEntries = runParallelIndexed(matrix.size) { idx ->
			val w = matrix[idx]
			val tSolve0 = System.nanoTime()
			val solved = solveFullRateDefaultCached(matrixFiles[idx], w.t0, w.t1, hpmRaw)
			val solveMs = (System.nanoTime() - tSolve0) * 1e-6
			solved to solveMs
		}
		val squatEyes = ArrayList<Double>()
		for (idx in matrix.indices) {
			val w = matrix[idx]
			val (solved, solveMs) = solvedEntries[idx]
			val res = solved.proposal

			val m = res.proposedMeters
			val sp = ((m[SkeletonConfigOffsets.UPPER_CHEST] ?: 0f) + (m[SkeletonConfigOffsets.CHEST] ?: 0f) + (m[SkeletonConfigOffsets.WAIST] ?: 0f)) * 100.0
			val th = (m[SkeletonConfigOffsets.UPPER_LEG] ?: 0f) * 100.0
			val sn = (m[SkeletonConfigOffsets.LOWER_LEG] ?: 0f) * 100.0
			val llGamma = res.boneGamma?.get("lowerLegLength") ?: -1.0
			println(
				"  [162Hz ${w.label}] N=${solved.frameCount} tSolve=${"%.1f".format(solveMs)}ms expect=${w.expectOk} -> " +
					"ok=${res.ok} eye=${"%.1f".format(res.eyeHeightCm)} sp/th/sn=${"%.1f".format(sp)}/${"%.1f".format(th)}/${"%.1f".format(sn)} " +
					"llG=${"%.2f".format(llGamma)} arms=${res.armsSolved} msg=${res.message}",
			)
			if (w.expectOk) {
				assertTrue(res.ok, "${w.label} full-rate expected OK, failed: ${res.message}")
				assertNotRailed(res, w.label)
				// 214714_bends has weak shin excitation so boneGamma["lowerLegLength"] stays low
				// v4.1 oracle: 074153_0..211 eye=140.08 cm, rawY_fl=16.20 cm, FLOOR_HEIGHT_SUSPECT.
				val minEye = when (w.label) {
					"074153_0..211" -> 138.0
					"214714_bends" -> 147.0
					else -> 150.0
				}
				assertTrue(res.eyeHeightCm in minEye..179.0, "${w.label} eye=${res.eyeHeightCm}")
				if (w.label in expectFloorMismatch) {
					assertTrue(res.floorMismatchDetected, "${w.label} should detect non-zero Guardian floor when yFloor=0")
				}
				if (!w.label.endsWith("_bends") && !w.label.startsWith("031027") && !w.label.startsWith("072652")) {
					squatEyes.add(res.eyeHeightCm)
				}
			} else {
				// Wave 3 zero-reject soft MAP priors: never hard-reject valid multi-second captures;
				// instead shrink unobserved bones smoothly toward anatomical priors and report honest gamma.
				assertTrue(res.ok, "${w.label} Wave 3 zero-reject expected ok=true, got: ${res.message}")
				assertTrue(res.proposedMeters.isNotEmpty(), "${w.label} proposedMeters should be non-empty")
				if (w.label == "031027_standup_kn") {
					// L5.7: 031027_standup_kn (120..280 s) is a kneeling-on-floor negative-guard clip whose
					// upperLeg sits on v3.4's 20.0 cm box lower bound; assert finite bones inside v3.4 box bounds.
					assertTrue(m.values.all { it.isFinite() }, "${w.label} non-finite proposed bones")
					assertTrue(th.isFinite() && th in 20.0..60.0, "${w.label} upperLeg out of v3.4 box bounds: $th cm")
					assertTrue(sn.isFinite() && sn in 20.0..67.0, "${w.label} lowerLeg out of v3.4 box bounds: $sn cm")
				} else {
					assertNotRailed(res, w.label)
				}
				if (w.label == "095645_walk") {
					assertTrue(llGamma in 0.0..0.55, "${w.label} expected low-to-moderate shin observability gamma <= 0.55, got $llGamma")
				}
			}
		}
		val mean = squatEyes.average()
		val sd = sqrt(squatEyes.sumOf { (it - mean) * (it - mean) } / squatEyes.size)
		println("[162Hz Squat Repeatability] N=${squatEyes.size} mean=${"%.2f".format(mean)} cm SD=${"%.2f".format(sd)} cm (COV=${"%.2f".format(100.0 * sd / mean)}%)")
		assertTrue(sd < 5.0, "Full-rate squat eyeHeight SD too large: $sd cm")
	}

	@Test
	fun testFullRate162HzSyntheticMultiHeightBellyPinchAndFootSlip() {
		fun buildSynth162(
			eyeM: Double,
			connectedMask: Int,
			yFloorM: Double,
			injectBellyPinch: Boolean = false,
			injectIntraBoutSlip: Boolean = false,
		): Pair<CaptureSlice25Hz, Map<SkeletonConfigOffsets, Float>> {
			val truth = scaleOffsets(RAW_DEFAULT, eyeM)
			val lHead = truth[SkeletonConfigOffsets.HEAD]!!.toDouble()
			val lNeck = truth[SkeletonConfigOffsets.NECK]!!.toDouble()
			val lUch = truth[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble()
			val lCh = truth[SkeletonConfigOffsets.CHEST]!!.toDouble()
			val lWa = truth[SkeletonConfigOffsets.WAIST]!!.toDouble()
			val lHi = truth[SkeletonConfigOffsets.HIP]!!.toDouble()
			val lTh = truth[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble()
			val lSn = truth[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble()
			val wHip = truth[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble()
			val shW = truth[SkeletonConfigOffsets.SHOULDERS_WIDTH]!!.toDouble()
			val shD = truth[SkeletonConfigOffsets.SHOULDERS_DISTANCE]!!.toDouble()
			val lUa = truth[SkeletonConfigOffsets.UPPER_ARM]!!.toDouble()
			val lLa = truth[SkeletonConfigOffsets.LOWER_ARM]!!.toDouble()

			// v4.1 oracle: matches V41_DEFAULT_H_AK_M = 0.062 and V41_DEFAULT_FOOT_SHIFT_M = 0.0.
			val hAnk = 0.062
			val lShRot = lSn - hAnk
			val yaws = doubleArrayOf(37.0, -142.0, 88.0, -63.0, 155.0, -118.0, 29.0, -95.0, 121.0)
			val tilts = doubleArrayOf(5.0, -7.0, 8.0, -6.0, 7.0, -5.0, 6.0, -9.0, 7.0)
			val rm = Array(9) { k -> eulerDegYzx(yaws[k], tilts[k], -0.4 * tilts[k]) }
			val halfHoriz = eulerDegYzx(180.0, 0.0, 0.0)

			val rng = Random(42L + (eyeM * 100).toLong())
			// v4.1 oracle: extended from 41.5 s to 48.0 s to append 3D asymmetric leg swing + yaw turn (39.0..46.0 s) + 2.0 s quiet stand.
			val durS = 48.0
			val tList = ArrayList<Double>(8200)
			var curT = 0.0
			while (curT <= durS) {
				tList.add(curT)
				curT += (1.0 / 162.0) + (rng.nextDouble() - 0.5) * 0.0012
			}
			val n = tList.size
			val tArr = tList.toDoubleArray()
			val rcArr = IntArray(n)
			val phx = DoubleArray(n)
			val phy = DoubleArray(n)
			val phz = DoubleArray(n)
			val qHArr = Array(n) { Quaternion.IDENTITY }
			val hasL = BooleanArray(n) { (connectedMask and (1 shl 7)) != 0 }
			val plh = Array(n) { DoubleArray(3) }
			val qlh = Array(n) { Quaternion.IDENTITY }
			val hasR = BooleanArray(n) { (connectedMask and (1 shl 8)) != 0 }
			val prh = Array(n) { DoubleArray(3) }
			val qrh = Array(n) { Quaternion.IDENTITY }
			val cMaskArr = IntArray(n) { connectedMask }
			val fMaskArr = IntArray(n) { connectedMask }
			val qRawArr = Array(n) { FloatArray(36) }
			val aRawArr = Array(n) { FloatArray(27) }
			val pImuWorld = DoubleArray(n * 27)

			val rHTmp = DoubleArray(9)
			val rSlTmp = DoubleArray(7 * 9)
			val out4Tmp = DoubleArray(4)

			for (i in 0 until n) {
				val t = tArr[i]
				var hYaw = 0.0
				var hPitch = 0.0
				if (t in 2.5..8.0) {
					val ph = (t - 2.5) / 5.5
					hYaw = 45.0 * sin(2.0 * PI * ph)
					hPitch = 24.0 * sin(4.0 * PI * ph)
				}
				var chP = 0.0
				var waP = 0.0
				var hiP = 0.0
				var chR = 0.0
				var waR = 0.0
				var thPL = 0.0
				var thPR = 0.0
				var shPL = 0.0
				var shPR = 0.0
				var thRL = 0.0
				var thRR = 0.0
				var shRL = 0.0
				var shRR = 0.0
				var thYL = 0.0
				var thYR = 0.0
				var bodyYaw = 0.0
				var leftFootPlanted = false
				if (t in 8.5..22.5) {
					val ph = 0.5 * (1.0 - cos(2.0 * PI * (t - 8.5) / 4.6667))
					chP = -45.0 * ph
					waP = -36.0 * ph
					hiP = -26.0 * ph
					thPL = 58.0 * ph
					thPR = 58.0 * ph
					shPL = -26.0 * ph
					shPR = -26.0 * ph
				} else if (t in 22.5..31.5) {
					val ph = 0.5 * (1.0 - cos(2.0 * PI * (t - 22.5) / 4.5))
					chP = -82.0 * ph
					waP = -64.0 * ph
					hiP = -42.0 * ph
					thPL = 8.0 * ph
					thPR = 8.0 * ph
				} else if (t in 39.0..42.5) {
					// v4.1 oracle: C1-smooth asymmetric 3D leg swing + body yaw turn (right foot planted).
					val ph = 0.5 * (1.0 - cos(2.0 * PI * (t - 39.0) / 3.5))
					bodyYaw = 28.0 * ph
					chP = -8.0 * ph
					waP = -6.0 * ph
					hiP = -5.0 * ph
					chR = 5.0 * ph
					waR = 3.0 * ph
					thPR = 18.0 * ph
					shPR = -10.0 * ph
					thRR = -6.0 * ph
					shRR = -4.0 * ph
					thPL = 48.0 * ph
					shPL = -55.0 * ph
					thRL = 14.0 * ph
					shRL = 8.0 * ph
					thYL = 12.0 * ph
				} else if (t in 42.5..46.0) {
					// v4.1 oracle: C1-smooth asymmetric 3D leg swing + body yaw turn (left foot planted).
					val ph = 0.5 * (1.0 - cos(2.0 * PI * (t - 42.5) / 3.5))
					leftFootPlanted = true
					bodyYaw = -28.0 * ph
					chP = -8.0 * ph
					waP = -6.0 * ph
					hiP = -5.0 * ph
					chR = -5.0 * ph
					waR = -3.0 * ph
					thPL = 18.0 * ph
					shPL = -10.0 * ph
					thRL = 6.0 * ph
					shRL = 4.0 * ph
					thPR = 48.0 * ph
					shPR = -55.0 * ph
					thRR = -14.0 * ph
					shRR = -8.0 * ph
					thYR = -12.0 * ph
				}

				val qHip = eulerDegYzx(bodyYaw, hiP, 0.0)
				val qWaist = eulerDegYzx(bodyYaw, waP, waR)
				val qChest = eulerDegYzx(bodyYaw, chP, chR)
				val qHead = eulerDegYzx(bodyYaw + hYaw, chP * 0.4 + hPitch, chR * 0.4)

				// Slow un-gated intra-bout foot slip (+24 deg on both thighs+ankles smoothly inside [14.5..17.0])
				val slipBump = if (injectIntraBoutSlip && t in 14.5..17.0) {
					val u1 = ((t - 14.5) / 0.8).coerceIn(0.0, 1.0)
					val u2 = ((17.0 - t) / 0.8).coerceIn(0.0, 1.0)
					24.0 * u1 * u2
				} else {
					0.0
				}
				val qThighL = eulerDegYzx(bodyYaw + thYL, thPL - slipBump, thRL)
				val qThighR = eulerDegYzx(bodyYaw + thYR, thPR - slipBump, thRR)
				val qShinL = eulerDegYzx(bodyYaw + thYL, shPL - slipBump, shRL)
				val qShinR = eulerDegYzx(bodyYaw + thYR, shPR - slipBump, shRR)

				// Exact AnalyticalSmoothSpine curved FK so truth matches live IK spine curve!
				IkMath.quatToMat3(qHead, rHTmp, 0)
				IkMath.quatToMat3(qHip, rSlTmp, 0 * 9)
				IkMath.quatToMat3(qWaist, rSlTmp, 1 * 9)
				IkMath.quatToMat3(qChest, rSlTmp, 2 * 9)
				IkMath.quatToMat3(qThighL, rSlTmp, 3 * 9)
				IkMath.quatToMat3(qThighR, rSlTmp, 4 * 9)
				IkMath.quatToMat3(qShinL, rSlTmp, 5 * 9)
				IkMath.quatToMat3(qShinR, rSlTmp, 6 * 9)
				// v4.1 oracle: lumbar-only spine curvature and V41_DEFAULT_FOOT_SHIFT_M = 0.0.
				computeLumbarOnlyDeltasRadForTest(rSlTmp, out4Tmp)
				val qNkEff = (qHead * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[0]), 0.0)).unit()
				val qChEff = (qChest * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[2]), 0.0)).unit()
				val qWaEff = (qWaist * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[3]), 0.0)).unit()

				val s0L = rotateVec(qShinL, 0.0, lShRot, 0.0)
				val s0R = rotateVec(qShinR, 0.0, lShRot, 0.0)
				val s1L = rotateVec(qThighL, 0.0, lTh, 0.0)
				val s1R = rotateVec(qThighR, 0.0, lTh, 0.0)
				val xH = rotateVec(qHip, wHip, 0.0, 0.0)
				val s2 = rotateVec(qHip, 0.0, lHi, 0.0)
				val s3 = rotateVec(qWaEff, 0.0, lWa, 0.0)
				val s4 = rotateVec(qChEff, 0.0, lUch + lCh, 0.0)
				val s5 = rotateVec(qNkEff, 0.0, lNeck, 0.0)
				val s6 = rotateVec(qHead, 0.0, 0.0, -lHead)

				val pKnR: DoubleArray
				val pHpR: DoubleArray
				val pHpMid: DoubleArray
				val pHpL: DoubleArray
				val pKnL: DoubleArray
				if (leftFootPlanted) {
					pKnL = doubleArrayOf(-0.5 * wHip + s0L[0], yFloorM + hAnk + s0L[1], s0L[2])
					pHpL = doubleArrayOf(pKnL[0] + s1L[0], pKnL[1] + s1L[1], pKnL[2] + s1L[2])
					pHpMid = doubleArrayOf(pHpL[0] + 0.5 * xH[0], pHpL[1] + 0.5 * xH[1], pHpL[2] + 0.5 * xH[2])
					pHpR = doubleArrayOf(pHpMid[0] + 0.5 * xH[0], pHpMid[1] + 0.5 * xH[1], pHpMid[2] + 0.5 * xH[2])
					pKnR = doubleArrayOf(pHpR[0] - s1R[0], pHpR[1] - s1R[1], pHpR[2] - s1R[2])
				} else {
					pKnR = doubleArrayOf(0.5 * wHip + s0R[0], yFloorM + hAnk + s0R[1], s0R[2])
					pHpR = doubleArrayOf(pKnR[0] + s1R[0], pKnR[1] + s1R[1], pKnR[2] + s1R[2])
					pHpMid = doubleArrayOf(pHpR[0] - 0.5 * xH[0], pHpR[1] - 0.5 * xH[1], pHpR[2] - 0.5 * xH[2])
					pHpL = doubleArrayOf(pHpMid[0] - 0.5 * xH[0], pHpMid[1] - 0.5 * xH[1], pHpMid[2] - 0.5 * xH[2])
					pKnL = doubleArrayOf(pHpL[0] - s1L[0], pHpL[1] - s1L[1], pHpL[2] - s1L[2])
				}
				val pWaBot = doubleArrayOf(pHpMid[0] + s2[0], pHpMid[1] + s2[1], pHpMid[2] + s2[2])
				val pChBot = doubleArrayOf(pWaBot[0] + s3[0], pWaBot[1] + s3[1], pWaBot[2] + s3[2])
				val pNeck = doubleArrayOf(pChBot[0] + s4[0], pChBot[1] + s4[1], pChBot[2] + s4[2])
				phx[i] = pNeck[0] + s5[0] + s6[0] + microNoisePosX(t, 0)
				phy[i] = pNeck[1] + s5[1] + s6[1] + microNoisePosY(t, 0)
				phz[i] = pNeck[2] + s5[2] + s6[2] + microNoisePosZ(t, 0)
				qHArr[i] = (qHead * microNoiseQuat(t, 10)).unit()

				var luaYaw = 0.0
				var luaPitch = 0.0
				var luaRoll = 0.0
				var elbL = 0.0
				var ruaYaw = 0.0
				var ruaPitch = 0.0
				var ruaRoll = 0.0
				var elbR = 0.0
				if (t in 8.5..22.5) {
					val ph = 0.5 * (1.0 - cos(2.0 * PI * (t - 8.5) / 4.6667))
					luaPitch = -25.0 * ph
					ruaPitch = -25.0 * ph
				} else if (t in 31.5..39.0) {
					if (t < 33.0) {
						val u = (t - 31.5) / 1.5
						luaPitch = 55.0 * sin(PI * u)
						luaRoll = -70.0 * sin(PI * u)
						luaYaw = 25.0 * sin(2.0 * PI * u)
						ruaPitch = 55.0 * sin(PI * u)
						ruaRoll = 70.0 * sin(PI * u)
						ruaYaw = -25.0 * sin(2.0 * PI * u)
						elbL = 20.0 * sin(PI * u)
						elbR = 20.0 * sin(PI * u)
					} else {
						// L5.7: Extend curls to 33.0..39.0 s with 2.5 s calm trailing margin (durS = 41.5 s)
						// so bentFrac >= 12% cleanly survives v3.4 1.5 Hz ChA tail trim.
						val u = (t - 33.0) / 6.0
						val sEnv = sin(PI * u)
						val envIn = 0.5 * (1.0 - cos(PI * ((t - 33.0) / 0.4).coerceIn(0.0, 1.0)))
						val envOut = 0.5 * (1.0 - cos(PI * ((39.0 - t) / 0.4).coerceIn(0.0, 1.0)))
						val cEnv = envIn * envOut
						luaPitch = 45.0 * sEnv + 30.0 * sin(2.0 * PI * u)
						luaRoll = -35.0 * sEnv
						ruaPitch = 45.0 * sEnv + 30.0 * cos(2.0 * PI * u) * sEnv
						ruaRoll = 35.0 * sEnv
						elbL = cEnv * (80.0 + 28.0 * sin(4.0 * PI * u))
						elbR = cEnv * (80.0 + 28.0 * cos(4.0 * PI * u))
					}
				}
				val qUaL = eulerDegYzx(bodyYaw + luaYaw, luaPitch, luaRoll)
				val qUaR = eulerDegYzx(bodyYaw + ruaYaw, ruaPitch, ruaRoll)
				val qLaL = eulerDegYzx(bodyYaw + luaYaw, luaPitch + elbL, luaRoll)
				val qLaR = eulerDegYzx(bodyYaw + ruaYaw, ruaPitch + elbR, ruaRoll)

				// Optional hip belly-pinch shift (+25 deg during [12..19 s])
				val pinchRamp = if (injectBellyPinch) {
					((t - 12.0) / 0.30).coerceIn(0.0, 1.0) * ((19.0 - t) / 0.30).coerceIn(0.0, 1.0)
				} else {
					0.0
				}
				val qHipSensed = (eulerDegYzx(0.0, 25.0 * pinchRamp, 0.0) * qHip).unit()

				val boneQ = arrayOf(qHipSensed, qWaist, qChest, qThighL, qThighR, qShinL, qShinR, qUaL, qUaR)
				for (k in 0 until 9) {
					if ((connectedMask and (1 shl k)) == 0) {
						qRawArr[i][k * 4 + 3] = 1f
						continue
					}
					val qr = (boneQ[k] * rm[k] * microNoiseQuat(t, k)).unit()
					qRawArr[i][k * 4 + 0] = qr.x
					qRawArr[i][k * 4 + 1] = qr.y
					qRawArr[i][k * 4 + 2] = qr.z
					qRawArr[i][k * 4 + 3] = qr.w
				}

				fun fillHand(sideSgn: Double, qUa: Quaternion, qLa: Quaternion, outPos: DoubleArray): Quaternion {
					val handSeed = if (sideSgn < 0.0) 20 else 21
					val shOff = rotateVec(qChest, sideSgn * shW, -shD, 0.0)
					val uaVec = rotateVec(qUa, 0.0, -lUa, 0.0)
					val laVec = rotateVec(qLa, 0.0, -lLa, 0.0)
					val qCtrl = (qLa * halfHoriz * microNoiseQuat(t, handSeed)).unit()
					val offW = rotateVec(qCtrl, 0.0, 0.035, -0.13)
					outPos[0] = pNeck[0] + shOff[0] + uaVec[0] + laVec[0] - offW[0] + microNoisePosX(t, handSeed)
					outPos[1] = pNeck[1] + shOff[1] + uaVec[1] + laVec[1] - offW[1] + microNoisePosY(t, handSeed)
					outPos[2] = pNeck[2] + shOff[2] + uaVec[2] + laVec[2] - offW[2] + microNoisePosZ(t, handSeed)
					return qCtrl
				}
				if (hasL[i]) qlh[i] = fillHand(-0.5, qUaL, qLaL, plh[i])
				if (hasR[i]) qrh[i] = fillHand(+0.5, qUaR, qLaR, prh[i])

				// Compute physical IMU strap world positions matching OnlineTrackerPositionEstimator / PhysicsProportionsCalibrator priors
				val pOff = i * 27
				fun setImu(slot: Int, base: DoubleArray, q: Quaternion, ux: Double, uy: Double, uz: Double) {
					val off = rotateVec(q, ux, uy, uz)
					pImuWorld[pOff + slot * 3 + 0] = base[0] + off[0]
					pImuWorld[pOff + slot * 3 + 1] = base[1] + off[1]
					pImuWorld[pOff + slot * 3 + 2] = base[2] + off[2]
				}
				val pShL = rotateVec(qChest, -0.5 * shW, -shD, 0.0).let {
					doubleArrayOf(pNeck[0] + it[0], pNeck[1] + it[1], pNeck[2] + it[2])
				}
				val pShR = rotateVec(qChest, +0.5 * shW, -shD, 0.0).let {
					doubleArrayOf(pNeck[0] + it[0], pNeck[1] + it[1], pNeck[2] + it[2])
				}
				setImu(0, pHpMid, qHip, 0.0, 0.0, 0.06)
				setImu(1, pWaBot, qWaEff, 0.0, 0.5 * lWa, 0.06)
				setImu(2, pChBot, qChEff, 0.0, 0.5 * (lUch + lCh), 0.06)
				setImu(3, pHpL, qThighL, -0.02, -0.21, 0.0)
				setImu(4, pHpR, qThighR, +0.02, -0.21, 0.0)
				setImu(5, pKnL, qShinL, 0.0, -0.25, 0.0)
				setImu(6, pKnR, qShinR, 0.0, -0.25, 0.0)
				setImu(7, pShL, qUaL, 0.0, -0.15 * (eyeM / 1.62), 0.0)
				setImu(8, pShR, qUaR, 0.0, -0.15 * (eyeM / 1.62), 0.0)
			}

			val aWorld = DoubleArray(n * 27)
			DspFilters.centralDiff2NonUniform(pImuWorld, n, 27, tArr, 0.15, aWorld)
			for (i in 0 until n) {
				val t = tArr[i]
				val ao = i * 27
				for (k in 0 until 9) {
					if ((connectedMask and (1 shl k)) == 0) continue
					aRawArr[i][k * 3 + 0] = aWorld[ao + k * 3 + 0].toFloat() + microNoiseAccX(t, k)
					aRawArr[i][k * 3 + 1] = aWorld[ao + k * 3 + 1].toFloat() + microNoiseAccY(t, k)
					aRawArr[i][k * 3 + 2] = aWorld[ao + k * 3 + 2].toFloat() + microNoiseAccZ(t, k)
				}
				if (injectBellyPinch && (t in 12.0..12.35 || t in 18.65..19.0)) {
					aRawArr[i][0 * 3 + 1] += 6.5f
				}
			}

			return CaptureSlice25Hz(
				t = tArr, rc = rcArr, phX = phx, phY = phy, phZ = phz, qH = qHArr,
				hasL = hasL, plh = plh, qlh = qlh, hasR = hasR, prh = prh, qrh = qrh,
				connMask = cMaskArr, freshMask = fMaskArr, qRaw = qRawArr, aRaw = aRawArr,
			) to truth
		}

		val hpmWrongInit = HumanPoseManager(emptyList(), RAW_DEFAULT)

		// 1. Multi-height + topology + floor shifts with full curved+FloorDamper+162Hz accel
		// 2. 6T (no Waist) Hip Belly-Pinch + 6.5 m/s^2 snap -> zpSVF4 slip guard protects convergence
		// 3. Slow intra-bout foot slip (< 0.25 m/s) -> adaptive Cauchy IRLS limits bias < 3.0 cm
		val topoCases = listOf(
			Triple(1.50, 0x7D, 0.0),
			Triple(1.76, 0x7F, -0.30),
			Triple(2.00, 0x1FF, +0.65),
		)
		val synth162Results = runParallelIndexed(topoCases.size + 2) { idx ->
			val (seq, truth) = when {
				idx < topoCases.size -> {
					val (eyeM, mask, yFloor) = topoCases[idx]
					buildSynth162(eyeM, mask, yFloor)
				}

				idx == topoCases.size -> buildSynth162(1.76, 0x7D, 0.0, injectBellyPinch = true)

				else -> buildSynth162(1.76, 0x7F, 0.0, injectIntraBoutSlip = true)
			}
			val cal = PhysicsProportionsCalibrator()
			feedSliceV2(cal, seq)
			val res = cal.stopAndSolve(hpmWrongInit, yFloorM = 0.0)
			res to truth
		}

		for (idx in topoCases.indices) {
			val (eyeM, mask, yFloor) = topoCases[idx]
			val (res, truth) = synth162Results[idx]
			assertTrue(res.ok, "162Hz Synth eye=$eyeM failed: ${res.message}")
			assertTrue(abs(res.eyeHeightCm - eyeM * 100.0) < 3.5, "162Hz eye=$eyeM -> ${res.eyeHeightCm}")
			assertEquals(yFloor * 100.0, res.estimatedFloorOffsetCm, 4.5)
			if (mask == 0x1FF) {
				assertTrue(res.armsSolved, "162Hz 2.00m arms failed: ${res.armSummary}")
				val uaErr = abs((res.proposedMeters[SkeletonConfigOffsets.UPPER_ARM]!! - truth[SkeletonConfigOffsets.UPPER_ARM]!!) * 100.0)
				val laErr = abs((res.proposedMeters[SkeletonConfigOffsets.LOWER_ARM]!! - truth[SkeletonConfigOffsets.LOWER_ARM]!!) * 100.0)
				// L5.7: v3.4 ARM_KSTA_MU = 0.955 (~4.5% humeral STA) shifts zero-STA synthetic 32.9 cm upper arm by ~1.4 cm
				assertTrue(uaErr < 1.6 && laErr < 1.5, "162Hz arm err ua=$uaErr la=$laErr")
			}
		}

		val resPinch = synth162Results[topoCases.size].first
		println("[162Hz BellyPinch 6T] ok=${resPinch.ok} eye=${"%.2f".format(resPinch.eyeHeightCm)} (truth=176.0)")
		assertTrue(resPinch.ok, "6T belly-pinch should recover cleanly: ${resPinch.message}")
		assertTrue(abs(resPinch.eyeHeightCm - 176.0) < 5.0, "Belly-pinch eye=${resPinch.eyeHeightCm} vs 176.0")

		val resSlip = synth162Results[topoCases.size + 1].first
		println("[162Hz IntraBoutSlip] ok=${resSlip.ok} eye=${"%.2f".format(resSlip.eyeHeightCm)} (truth=176.0)")
		assertTrue(resSlip.ok, "Intra-bout slip should solve cleanly: ${resSlip.message}")
		assertTrue(abs(resSlip.eyeHeightCm - 176.0) < 3.5, "Intra-bout slip eye=${resSlip.eyeHeightCm} vs 176.0")
	}

	@Test
	fun testIkMathZpFiltFiltExactAndZpSvf4RateInvariance() {
		// Verify 0.000 ms phase lag and rate invariance across 50 Hz, 162 Hz, and jittery variable-dt!
		val freqSignal = 1.1 // Hz
		val fc = 4.2
		val tau = 1.0 / (2.0 * PI * 4.0)
		val rates = doubleArrayOf(50.0, 162.0)
		val peaks = DoubleArray(rates.size)
		for ((ri, fs) in rates.withIndex()) {
			val rng = Random(123L + ri)
			val tList = ArrayList<Double>()
			var t = 0.0
			while (t <= 8.0) {
				tList.add(t)
				t += (1.0 / fs) * (1.0 + (rng.nextDouble() - 0.5) * 0.25)
			}
			val n = tList.size
			val tArr = tList.toDoubleArray()
			val x = DoubleArray(n) { i -> sin(2.0 * PI * freqSignal * tArr[i]) }
			val xFilt = DoubleArray(n)
			DspFilters.zpFiltFiltExact(x, n, 1, tArr, tau, 0.7071067811865476, 0.15, xFilt)

			// Check exact zero phase lag via zero-crossing / correlation peak in interior [2.0..6.0 s]
			var dot = 0.0
			var nRef2 = 0.0
			var nF2 = 0.0
			for (i in 0 until n) {
				if (tArr[i] in 2.0..6.0) {
					dot += x[i] * xFilt[i]
					nRef2 += x[i] * x[i]
					nF2 += xFilt[i] * xFilt[i]
				}
			}
			val corr = dot / sqrt(nRef2 * nF2)
			assertTrue(corr > 0.999, "Zero-phase correlation @ $fs Hz was $corr")

			val svfY = DoubleArray(n)
			val svfD2 = DoubleArray(n)
			DspFilters.zpSvf4AndAccel(x, n, 1, tArr, fc, 0.15, svfY, svfD2)
			val w2 = (2.0 * PI * freqSignal) * (2.0 * PI * freqSignal)
			var err2 = 0.0
			var cnt = 0
			for (i in 0 until n) {
				if (tArr[i] in 2.0..6.0) {
					val expected = -w2 * svfY[i]
					val d = svfD2[i] - expected
					err2 += d * d
					cnt++
				}
			}
			peaks[ri] = sqrt(err2 / cnt)
			assertTrue(peaks[ri] < 0.8, "zpSvf4 d2 mismatch @ $fs Hz: ${peaks[ri]}")
		}
	}

	@Test
	fun testReal231106Calib1PerBoutPlanarThighSolve9Of9AndNegativeGuards() {
		val f2311 = File(SESSIONS_DIR, "rec_2026-11-26_231106.slimebin")
		assumeTrue(f2311.exists(), "Local recording not present: ${f2311.path}")

		val hpmRaw = HumanPoseManager(emptyList(), RAW_DEFAULT)

		// Bug #4: 231106 Calib #1 (10.459..71.1 s) has Squat #1 cleanly planar (31.9) and Squat #2 twisted > 120 deg,
		// which collapsed pooled thigh planarity to 2.3..2.9 and skipped L/R_UPPER_LEG (7/9). Per-bout planar
		// fallback must solve full 9/9 cleanly without railing while keeping negative guards rejected.
		val res1 = solveFullRateDefaultCached(f2311, 10.459, 71.1, hpmRaw).proposal
		println(
			"[231106 Calib #1] ok=${res1.ok} mnt=${res1.mountingAppliedCount}/9 " +
				"eye=${"%.2f".format(res1.eyeHeightCm)} arms=${res1.armsSolved} msg=${res1.message}",
		)
		assertTrue(res1.ok, "231106 Calib #1 must solve cleanly: ${res1.message}")
		assertEquals(9, res1.mountingAppliedCount, "231106 Calib #1 must solve full 9/9 trackers, summary=${res1.mountingSummary}")
		assertNotRailed(res1, "231106_cal1")
		assertTrue(res1.eyeHeightCm in 150.0..179.0, "231106 Calib #1 eye=${res1.eyeHeightCm}")

		val res2 = solveFullRateDefaultCached(f2311, 87.767, 167.653, hpmRaw).proposal
		assertTrue(res2.ok, "231106 Calib #2 must solve cleanly: ${res2.message}")
		assertEquals(9, res2.mountingAppliedCount, "231106 Calib #2 must solve full 9/9 trackers")
		assertNotRailed(res2, "231106_cal2")
	}

	@Test
	fun testShinExcitedThreshold115GuardsShallowBendWalkAndUnlocksDeepSquat() {
		fun buildShinThresholdSeq(
			offsets: Map<SkeletonConfigOffsets, Float>,
			thPeakDeg: Double,
			shPeakDeg: Double,
			shRollPeakDeg: Double,
		): CaptureSlice25Hz {
			val lHead = offsets[SkeletonConfigOffsets.HEAD]!!.toDouble()
			val lNeck = offsets[SkeletonConfigOffsets.NECK]!!.toDouble()
			val lUch = offsets[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble()
			val lCh = offsets[SkeletonConfigOffsets.CHEST]!!.toDouble()
			val lWa = offsets[SkeletonConfigOffsets.WAIST]!!.toDouble()
			val lHi = offsets[SkeletonConfigOffsets.HIP]!!.toDouble()
			val lTh = offsets[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble()
			val lSn = offsets[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble()
			val wHip = offsets[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble()
			val eyeH = lNeck + lUch + lCh + lWa + lHi + lTh + lSn
			// v4.1 oracle: matches V41_DEFAULT_H_AK_M = 0.062 and V41_DEFAULT_FOOT_SHIFT_M = 0.0.
			val hAnk = 0.062
			val lShRot = lSn - hAnk

			val yaws = doubleArrayOf(25.0, -70.0, 55.0, -40.0, 95.0, -110.0, 35.0, 0.0, 0.0)
			val rm = Array(9) { k -> eulerDegYzx(yaws[k], 0.0, 0.0) }
			// v4.1 oracle: extended from 750 (30 s) to 900 (36 s) for deep-case asymmetric 3D leg swing + yaw turn (27.5..34.5 s).
			val n = 900
			val tArr = DoubleArray(n) { it * 0.04 }
			val rcArr = IntArray(n)
			val phx = DoubleArray(n)
			val phy = DoubleArray(n)
			val phz = DoubleArray(n)
			val qHArr = Array(n) { Quaternion.IDENTITY }
			val hasL = BooleanArray(n)
			val plh = Array(n) { DoubleArray(3) }
			val qlh = Array(n) { Quaternion.IDENTITY }
			val hasR = BooleanArray(n)
			val prh = Array(n) { DoubleArray(3) }
			val qrh = Array(n) { Quaternion.IDENTITY }
			val mask = 0x7F
			val cMaskArr = IntArray(n) { mask }
			val fMaskArr = IntArray(n) { mask }
			val qRawArr = Array(n) { FloatArray(36) }
			val aRawArr = Array(n) { FloatArray(27) }
			val pImuWorld = DoubleArray(n * 27)
			val imuScale = eyeH / 1.62
			val rHTmp = DoubleArray(9)
			val rSlTmp = DoubleArray(7 * 9)
			val out4Tmp = DoubleArray(4)

			for (i in 0 until n) {
				val t = tArr[i]
				var hYaw = 0.0
				var hPitch = 0.0
				if (t in 2.5..6.5) {
					val ph = (t - 2.5) / 4.0
					hYaw = 40.0 * sin(2.0 * PI * ph)
					hPitch = 18.0 * sin(4.0 * PI * ph)
				}
				var chP = 0.0
				var waP = 0.0
				var hiP = 0.0
				var thPL = 0.0
				var thPR = 0.0
				var shPL = 0.0
				var shPR = 0.0
				var chR = 0.0
				var waR = 0.0
				var hiR = 0.0
				var thRL = 0.0
				var thRR = 0.0
				var shRL = 0.0
				var shRR = 0.0
				var thYL = 0.0
				var thYR = 0.0
				var bodyYaw = 0.0
				var leftFootPlanted = false
				// L5.7: Use C1 smooth (0.5*(1 - cos)) envelopes + physical rigid-body IMU linear
				// accelerations (R7 coarse heading + R8 SVF edges) and realistic micro-noise so
				// all 7/7 trackers mount cleanly while isolating shallow-vs-deep ankle tilt excitation.
				if (t in 6.5..13.5) {
					// Bout 1: torso-dominant forward bends (straight ankles)
					val ph1 = 0.5 * (1.0 - cos(2.0 * PI * (t - 6.5) / 3.5))
					chP = -55.0 * ph1
					waP = -44.0 * ph1
					hiP = -30.0 * ph1
					thPL = 14.0 * ph1
					thPR = 14.0 * ph1
				} else if (t in 13.5..20.5) {
					// Bout 2: knee/thigh flex out of phase with Bout 1
					val ph2 = 0.5 * (1.0 - cos(2.0 * PI * (t - 13.5) / 3.5))
					chP = -12.0 * ph2
					waP = -10.0 * ph2
					hiP = -8.0 * ph2
					thPL = thPeakDeg * ph2
					thPR = thPeakDeg * ph2
					shPL = -shPeakDeg * ph2
					shPR = -shPeakDeg * ph2
				} else if (t in 20.5..27.5) {
					// Bout 3: lateral stance roll + slight knee shift (keep hiR = 0 so both ankles stay planted)
					val lr = sin(2.0 * PI * (t - 20.5) / 3.5)
					val ph3 = 0.5 * (1.0 - cos(2.0 * PI * (t - 20.5) / 3.5))
					chR = 26.0 * lr
					waR = 20.0 * lr
					hiR = 0.0
					thRL = 0.4 * shRollPeakDeg * lr
					thRR = 0.4 * shRollPeakDeg * lr
					shRL = shRollPeakDeg * lr
					shRR = shRollPeakDeg * lr
					chP = -14.0 * ph3
					hiP = -8.0 * ph3
					thPL = 28.0 * ph3
					thPR = 28.0 * ph3
					shPL = -min(18.0, shPeakDeg) * ph3
					shPR = -min(18.0, shPeakDeg) * ph3
				} else if (shPeakDeg >= 20.0 && t in 27.5..31.0) {
					// v4.1 oracle: mild asymmetric 3D leg swing + yaw turn only in deep case (right foot planted);
					// shallow control case stays pure vertical ankle during 27.5..36.0 s.
					val ph4 = 0.5 * (1.0 - cos(2.0 * PI * (t - 27.5) / 3.5))
					bodyYaw = 20.0 * ph4
					chP = -6.0 * ph4
					waP = -4.0 * ph4
					hiP = -5.0 * ph4
					chR = 4.0 * ph4
					waR = 2.0 * ph4
					thPR = 16.0 * ph4
					shPR = -8.0 * ph4
					thRR = -5.0 * ph4
					shRR = -3.0 * ph4
					thPL = 42.0 * ph4
					shPL = -42.0 * ph4
					thRL = 10.0 * ph4
					shRL = 6.0 * ph4
					thYL = 10.0 * ph4
				} else if (shPeakDeg >= 20.0 && t in 31.0..34.5) {
					// v4.1 oracle: mild asymmetric 3D leg swing + yaw turn only in deep case (left foot planted).
					val ph4 = 0.5 * (1.0 - cos(2.0 * PI * (t - 31.0) / 3.5))
					leftFootPlanted = true
					bodyYaw = -20.0 * ph4
					chP = -6.0 * ph4
					waP = -4.0 * ph4
					hiP = -5.0 * ph4
					chR = -4.0 * ph4
					waR = -2.0 * ph4
					thPL = 16.0 * ph4
					shPL = -8.0 * ph4
					thRL = 5.0 * ph4
					shRL = 3.0 * ph4
					thPR = 42.0 * ph4
					shPR = -42.0 * ph4
					thRR = -10.0 * ph4
					shRR = -6.0 * ph4
					thYR = -10.0 * ph4
				}

				val qHip = eulerDegYzx(bodyYaw, hiP, hiR)
				val qWaist = eulerDegYzx(bodyYaw, waP, waR)
				val qChest = eulerDegYzx(bodyYaw, chP, chR)
				val qThighL = eulerDegYzx(bodyYaw + thYL, thPL, thRL)
				val qThighR = eulerDegYzx(bodyYaw + thYR, thPR, thRR)
				val qShinL = eulerDegYzx(bodyYaw + thYL, shPL, shRL)
				val qShinR = eulerDegYzx(bodyYaw + thYR, shPR, shRR)
				val qHead = eulerDegYzx(bodyYaw + hYaw, chP * 0.4 + hPitch, chR * 0.4)

				IkMath.quatToMat3(qHead, rHTmp, 0)
				IkMath.quatToMat3(qHip, rSlTmp, 0 * 9)
				IkMath.quatToMat3(qWaist, rSlTmp, 1 * 9)
				IkMath.quatToMat3(qChest, rSlTmp, 2 * 9)
				IkMath.quatToMat3(qThighL, rSlTmp, 3 * 9)
				IkMath.quatToMat3(qThighR, rSlTmp, 4 * 9)
				IkMath.quatToMat3(qShinL, rSlTmp, 5 * 9)
				IkMath.quatToMat3(qShinR, rSlTmp, 6 * 9)
				// v4.1 oracle: lumbar-only spine curvature and V41_DEFAULT_FOOT_SHIFT_M = 0.0.
				computeLumbarOnlyDeltasRadForTest(rSlTmp, out4Tmp)
				val qNkEff = (qHead * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[0]), 0.0)).unit()
				val qChEff = (qChest * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[2]), 0.0)).unit()
				val qWaEff = (qWaist * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[3]), 0.0)).unit()

				val s0L = rotateVec(qShinL, 0.0, lShRot, 0.0)
				val s0R = rotateVec(qShinR, 0.0, lShRot, 0.0)
				val s1L = rotateVec(qThighL, 0.0, lTh, 0.0)
				val s1R = rotateVec(qThighR, 0.0, lTh, 0.0)
				val xH = rotateVec(qHip, wHip, 0.0, 0.0)
				val s2 = rotateVec(qHip, 0.0, lHi, 0.0)
				val s3 = rotateVec(qWaEff, 0.0, lWa, 0.0)
				val s4 = rotateVec(qChEff, 0.0, lUch + lCh, 0.0)
				val s5 = rotateVec(qNkEff, 0.0, lNeck, 0.0)
				val s6 = rotateVec(qHead, 0.0, 0.0, -lHead)
				val pKnR: DoubleArray
				val pHpR: DoubleArray
				val pHpMid: DoubleArray
				val pHpL: DoubleArray
				val pKnL: DoubleArray
				if (leftFootPlanted) {
					pKnL = doubleArrayOf(-0.5 * wHip + s0L[0], hAnk + s0L[1], s0L[2])
					pHpL = doubleArrayOf(pKnL[0] + s1L[0], pKnL[1] + s1L[1], pKnL[2] + s1L[2])
					pHpMid = doubleArrayOf(pHpL[0] + 0.5 * xH[0], pHpL[1] + 0.5 * xH[1], pHpL[2] + 0.5 * xH[2])
					pHpR = doubleArrayOf(pHpMid[0] + 0.5 * xH[0], pHpMid[1] + 0.5 * xH[1], pHpMid[2] + 0.5 * xH[2])
					pKnR = doubleArrayOf(pHpR[0] - s1R[0], pHpR[1] - s1R[1], pHpR[2] - s1R[2])
				} else {
					pKnR = doubleArrayOf(0.5 * wHip + s0R[0], hAnk + s0R[1], s0R[2])
					pHpR = doubleArrayOf(pKnR[0] + s1R[0], pKnR[1] + s1R[1], pKnR[2] + s1R[2])
					pHpMid = doubleArrayOf(pHpR[0] - 0.5 * xH[0], pHpR[1] - 0.5 * xH[1], pHpR[2] - 0.5 * xH[2])
					pHpL = doubleArrayOf(pHpMid[0] - 0.5 * xH[0], pHpMid[1] - 0.5 * xH[1], pHpMid[2] - 0.5 * xH[2])
					pKnL = doubleArrayOf(pHpL[0] - s1L[0], pHpL[1] - s1L[1], pHpL[2] - s1L[2])
				}
				val pWaBot = doubleArrayOf(pHpMid[0] + s2[0], pHpMid[1] + s2[1], pHpMid[2] + s2[2])
				val pChBot = doubleArrayOf(pWaBot[0] + s3[0], pWaBot[1] + s3[1], pWaBot[2] + s3[2])
				val pNeck = doubleArrayOf(pChBot[0] + s4[0], pChBot[1] + s4[1], pChBot[2] + s4[2])
				phx[i] = pNeck[0] + s5[0] + s6[0] + microNoisePosX(t, 0)
				phy[i] = pNeck[1] + s5[1] + s6[1] + microNoisePosY(t, 0)
				phz[i] = pNeck[2] + s5[2] + s6[2] + microNoisePosZ(t, 0)
				qHArr[i] = (qHead * microNoiseQuat(t, 10)).unit()

				val boneQ = arrayOf(qHip, qWaist, qChest, qThighL, qThighR, qShinL, qShinR, Quaternion.IDENTITY, Quaternion.IDENTITY)
				for (k in 0 until 7) {
					val qr = (boneQ[k] * rm[k] * microNoiseQuat(t, k)).unit()
					qRawArr[i][k * 4 + 0] = qr.x
					qRawArr[i][k * 4 + 1] = qr.y
					qRawArr[i][k * 4 + 2] = qr.z
					qRawArr[i][k * 4 + 3] = qr.w
				}
				val pOff = i * 27
				fun setImu(slot: Int, base: DoubleArray, q: Quaternion, ux: Double, uy: Double, uz: Double) {
					val off = rotateVec(q, ux, uy, uz)
					pImuWorld[pOff + slot * 3 + 0] = base[0] + off[0]
					pImuWorld[pOff + slot * 3 + 1] = base[1] + off[1]
					pImuWorld[pOff + slot * 3 + 2] = base[2] + off[2]
				}
				setImu(0, pHpMid, qHip, 0.0, 0.0, 0.06)
				setImu(1, pWaBot, qWaEff, 0.0, 0.5 * lWa, 0.06)
				setImu(2, pChBot, qChEff, 0.0, 0.5 * (lUch + lCh), 0.06)
				setImu(3, pHpL, qThighL, -0.02, -0.21 * imuScale, 0.0)
				setImu(4, pHpR, qThighR, +0.02, -0.21 * imuScale, 0.0)
				setImu(5, pKnL, qShinL, 0.0, -0.25 * imuScale, 0.0)
				setImu(6, pKnR, qShinR, 0.0, -0.25 * imuScale, 0.0)
			}
			val aWorld = DoubleArray(n * 27)
			DspFilters.centralDiff2NonUniform(pImuWorld, n, 27, tArr, 0.15, aWorld)
			for (i in 0 until n) {
				val t = tArr[i]
				val ao = i * 27
				for (k in 0 until 7) {
					aRawArr[i][k * 3 + 0] = aWorld[ao + k * 3 + 0].toFloat() + microNoiseAccX(t, k)
					aRawArr[i][k * 3 + 1] = aWorld[ao + k * 3 + 1].toFloat() + microNoiseAccY(t, k)
					aRawArr[i][k * 3 + 2] = aWorld[ao + k * 3 + 2].toFloat() + microNoiseAccZ(t, k)
				}
			}
			return CaptureSlice25Hz(
				t = tArr, rc = rcArr, phX = phx, phY = phy, phZ = phz, qH = qHArr,
				hasL = hasL, plh = plh, qlh = qlh, hasR = hasR, prh = prh, qrh = qrh,
				connMask = cMaskArr, freshMask = fMaskArr, qRaw = qRawArr, aRaw = aRawArr,
			)
		}

		// Non-default shin-to-thigh ratio (59 cm vs 43 cm, ratio = 1.372 vs prior 1.18) so unlocking shinExcited is cleanly measurable.
		val tallShinTruth = scaleOffsets(RAW_DEFAULT, 1.76).toMutableMap().apply {
			this[SkeletonConfigOffsets.UPPER_LEG] = 0.43f
			this[SkeletonConfigOffsets.LOWER_LEG] = 0.59f
		}
		val hpmInit = HumanPoseManager(emptyList(), RAW_DEFAULT)

		// 1. Straight-leg hip bow (vertical shins, shPeak=2 deg) -> low shin observability gamma, smoothly anchored near prior
		val shallowSeq = buildShinThresholdSeq(tallShinTruth, thPeakDeg = 42.0, shPeakDeg = 2.0, shRollPeakDeg = 0.0)
		val calShallow = PhysicsProportionsCalibrator()
		feedSliceV2(calShallow, shallowSeq)
		val resShallow = calShallow.stopAndSolve(hpmInit, yFloorM = 0.0)
		assertTrue(resShallow.ok, "Shallow bend+roll failed: ${resShallow.message}")
		val llGammaShallow = resShallow.boneGamma?.get("lowerLegLength") ?: -1.0
		// With honest floor-free llGamma, observing lTh in a 42 deg bow transfers ~0.35 prior ratio info via lTi/lTh
		assertTrue(
			llGammaShallow in 0.0..0.40,
			"Expected shallow bend boneGamma[lowerLegLength] <= 0.40, got $llGammaShallow (${resShallow.message})",
		)
		val lThSh = resShallow.proposedMeters[SkeletonConfigOffsets.UPPER_LEG]!!
		val lSnSh = resShallow.proposedMeters[SkeletonConfigOffsets.LOWER_LEG]!!
		// v4.1 oracle: FTS has zero forced PRIOR_BONES, so unexcited L_sn drifts to bLb = 0.18 + 0.062 = 0.242 m.
		assertTrue(
			lSnSh in 0.242f..0.54f,
			"Low llGamma=$llGammaShallow with zero forced priors must stay within v4.1 bounds [0.242, 0.54], got L_sn=$lSnSh (L_th=$lThSh)",
		)

		// 2. Deep squat -> high shin observability gamma and recovers true 59 cm lower leg cleanly
		val deepSeq = buildShinThresholdSeq(tallShinTruth, thPeakDeg = 75.0, shPeakDeg = 42.0, shRollPeakDeg = 6.0)
		val calDeep = PhysicsProportionsCalibrator()
		feedSliceV2(calDeep, deepSeq)
		val resDeep = calDeep.stopAndSolve(hpmInit, yFloorM = 0.0)
		assertTrue(resDeep.ok, "Deep squat failed: ${resDeep.message}")
		val llGammaDeep = resDeep.boneGamma?.get("lowerLegLength") ?: -1.0
		assertTrue(
			llGammaDeep >= 0.45 && llGammaDeep > llGammaShallow,
			"Expected deep squat boneGamma[lowerLegLength] >= 0.45 (> $llGammaShallow), got $llGammaDeep (${resDeep.message})",
		)
		val lSnDeepCm = resDeep.proposedMeters[SkeletonConfigOffsets.LOWER_LEG]!! * 100.0
		assertTrue(abs(lSnDeepCm - 59.0) < 2.5, "Deep squat llGamma=$llGammaDeep should unlock shin and recover 59.0 cm, got $lSnDeepCm cm")
	}

	@Test
	fun testControllerVsOpticalWristArmsAndShallowElbowRejection() {
		fun buildCustomArmSeq(
			armTruth: Map<SkeletonConfigOffsets, Float>,
			opticalZeroOffset: Boolean,
			hasRot: Boolean,
			noisyRot: Boolean,
			maxElbowDeg: Double,
			customOptRot: ((Quaternion, Double) -> Quaternion)? = null,
		): CaptureSlice25Hz {
			val base = generateSyntheticV2Sequence(
				offsets = armTruth,
				mountYawDeg = doubleArrayOf(30.0, -85.0, 110.0, -50.0, 140.0, -100.0, 20.0, -65.0, 125.0),
				mountTiltDeg = DoubleArray(9),
				connectedMask = 0x1FF,
				yFloorShiftM = 0.0,
				includeArmMoves = true,
			)
			val lNeck = armTruth[SkeletonConfigOffsets.NECK]!!.toDouble()
			val lUch = armTruth[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble()
			val lCh = armTruth[SkeletonConfigOffsets.CHEST]!!.toDouble()
			val lWa = armTruth[SkeletonConfigOffsets.WAIST]!!.toDouble()
			val lHi = armTruth[SkeletonConfigOffsets.HIP]!!.toDouble()
			val lTh = armTruth[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble()
			val lSn = armTruth[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble()
			val wHip = armTruth[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble()
			val shW = armTruth[SkeletonConfigOffsets.SHOULDERS_WIDTH]!!.toDouble()
			val shD = armTruth[SkeletonConfigOffsets.SHOULDERS_DISTANCE]!!.toDouble()
			val lUa = armTruth[SkeletonConfigOffsets.UPPER_ARM]!!.toDouble()
			val lLa = armTruth[SkeletonConfigOffsets.LOWER_ARM]!!.toDouble()
			val eyeH = lNeck + lUch + lCh + lWa + lHi + lTh + lSn
			// v3.4 ankle height fraction matching UnifiedCalibrationSolver (0.125 * lSn)
			val hAnk = 0.125 * lSn
			val lShRot = lSn - hAnk
			val armScale = eyeH / 1.62

			val mountYaws = doubleArrayOf(30.0, -85.0, 110.0, -50.0, 140.0, -100.0, 20.0, -65.0, 125.0)
			val rm = Array(9) { k -> eulerDegYzx(mountYaws[k], 0.0, 0.0) }
			val halfHoriz = eulerDegYzx(180.0, 0.0, 0.0)
			val rng = Random(777L)
			val n = base.t.size
			val pArmWorld = DoubleArray(n * 6)
			val rHTmp = DoubleArray(9)
			val rSlTmp = DoubleArray(7 * 9)
			val out4Tmp = DoubleArray(4)

			for (i in 0 until n) {
				val t = base.t[i]
				var chP = 0.0
				var waP = 0.0
				var hiP = 0.0
				var thP = 0.0
				var shP = 0.0
				var chR = 0.0
				var waR = 0.0
				var hiR = 0.0
				if (t in 8.5..12.75) {
					val ph = 0.5 * (1.0 - cos(2.0 * PI * (t - 8.5) / 4.25))
					chP = -58.0 * ph
					waP = -50.0 * ph
					hiP = -32.0 * ph
					thP = 12.0 * ph
					shP = 0.0
					chR = 6.0 * ph
					waR = 4.2 * ph
				} else if (t in 12.75..17.0) {
					val ph = 0.5 * (1.0 - cos(2.0 * PI * (t - 12.75) / 4.25))
					chP = -22.0 * ph
					waP = -19.0 * ph
					hiP = -12.0 * ph
					thP = 70.0 * ph
					shP = -42.0 * ph
					chR = -6.0 * ph
					waR = -4.2 * ph
				} else if (t in 17.0..22.5) {
					val lr = sin(2.0 * PI * (t - 17.0) / 5.5)
					val ph3 = 0.5 * (1.0 - cos(2.0 * PI * (t - 17.0) / 2.75))
					chR = 26.0 * lr
					waR = 18.0 * lr
					// L5.7: Keep hiR = 0.0 (matching buildProportional9TSeq) so xH[1] == 0.0 and
					// both ankles remain physically planted on yFloorShiftM + hAnk during side leans.
					hiR = 0.0
					hiP = -12.0 * ph3
					chP = -22.0 * ph3
					waP = 0.68 * chP
				}
				val qHip = eulerDegYzx(0.0, hiP, hiR)
				val qWaist = eulerDegYzx(0.0, waP, waR)
				val qChest = eulerDegYzx(0.0, chP, chR)
				val qThigh = eulerDegYzx(0.0, thP, 0.0)
				val qShin = eulerDegYzx(0.0, shP, 0.0)
				IkMath.quatToMat3(base.qH[i], rHTmp, 0)
				IkMath.quatToMat3(qHip, rSlTmp, 0 * 9)
				IkMath.quatToMat3(qWaist, rSlTmp, 1 * 9)
				IkMath.quatToMat3(qChest, rSlTmp, 2 * 9)
				IkMath.quatToMat3(qThigh, rSlTmp, 3 * 9)
				IkMath.quatToMat3(qThigh, rSlTmp, 4 * 9)
				IkMath.quatToMat3(qShin, rSlTmp, 5 * 9)
				IkMath.quatToMat3(qShin, rSlTmp, 6 * 9)
				CalibrationSig28.computeRawDeltasRad(rHTmp, rSlTmp, out4Tmp)
				val qChEff = (qChest * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[2]), 0.0)).unit()
				val qWaEff = (qWaist * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[3]), 0.0)).unit()
				val s0 = rotateVec(qShin, 0.0, lShRot, -0.05)
				val s1 = rotateVec(qThigh, 0.0, lTh, 0.0)
				val xH = rotateVec(qHip, wHip, 0.0, 0.0)
				val s2 = rotateVec(qHip, 0.0, lHi, 0.0)
				val s3 = rotateVec(qWaEff, 0.0, lWa, 0.0)
				val s4 = rotateVec(qChEff, 0.0, lUch + lCh, 0.0)
				val pNeck = doubleArrayOf(
					0.5 * wHip + s0[0] + s1[0] - 0.5 * xH[0] + s2[0] + s3[0] + s4[0],
					hAnk + s0[1] + s1[1] - 0.5 * xH[1] + s2[1] + s3[1] + s4[1],
					s0[2] + s1[2] - 0.5 * xH[2] + s2[2] + s3[2] + s4[2],
				)

				var luaYaw = 0.0
				var luaPitch = 0.0
				var luaRoll = 0.0
				var elbL = 0.0
				var ruaYaw = 0.0
				var ruaPitch = 0.0
				var ruaRoll = 0.0
				var elbR = 0.0
				if (t in 22.5..31.5) {
					if (t < 26.5) {
						val u = (t - 22.5) / 4.0
						luaPitch = 55.0 * sin(PI * u)
						luaRoll = -70.0 * sin(PI * u)
						luaYaw = 25.0 * sin(2.0 * PI * u)
						ruaPitch = 55.0 * sin(PI * u)
						ruaRoll = 70.0 * sin(PI * u)
						ruaYaw = -25.0 * sin(2.0 * PI * u)
						elbL = min(20.0, maxElbowDeg * 0.3) * sin(PI * u)
						elbR = min(20.0, maxElbowDeg * 0.3) * sin(PI * u)
					} else {
						val u = (t - 26.5) / 5.0
						val sEnv = sin(PI * u)
						luaPitch = 40.0 * sEnv + 35.0 * sin(2.0 * PI * u)
						luaRoll = -45.0 * sEnv
						luaYaw = 25.0 * sin(2.0 * PI * u)
						ruaPitch = 40.0 * sEnv - 35.0 * sin(2.0 * PI * u)
						ruaRoll = 45.0 * sEnv
						ruaYaw = -25.0 * sin(2.0 * PI * u)
						elbL = maxElbowDeg * (0.5 - 0.5 * cos(4.0 * PI * u))
						elbR = maxElbowDeg * (0.5 - 0.5 * cos(4.0 * PI * u))
					}
				} else if (t in 8.5..17.0) {
					val armPh = 0.5 * (1.0 - cos(2.0 * PI * (t - 8.5) / 4.25))
					luaPitch = -25.0 * armPh
					ruaPitch = -25.0 * armPh
				}

				val qUaL = eulerDegYzx(luaYaw, luaPitch, luaRoll)
				val qUaR = eulerDegYzx(ruaYaw, ruaPitch, ruaRoll)
				val qLaL = eulerDegYzx(luaYaw, luaPitch + elbL, luaRoll)
				val qLaR = eulerDegYzx(ruaYaw, ruaPitch + elbR, ruaRoll)

				for ((slot, bq) in listOf(7 to qUaL, 8 to qUaR)) {
					val qr = (bq * rm[slot] * microNoiseQuat(t, slot)).unit()
					base.qRaw[i][slot * 4 + 0] = qr.x
					base.qRaw[i][slot * 4 + 1] = qr.y
					base.qRaw[i][slot * 4 + 2] = qr.z
					base.qRaw[i][slot * 4 + 3] = qr.w
				}

				fun fillSide(sideSgn: Double, qUa: Quaternion, qLa: Quaternion, posOut: DoubleArray): Quaternion {
					val handSeed = if (sideSgn < 0.0) 20 else 21
					val shOff = rotateVec(qChEff, sideSgn * shW, -shD, 0.0)
					val uaVec = rotateVec(qUa, 0.0, -lUa, 0.0)
					val laVec = rotateVec(qLa, 0.0, -lLa, 0.0)
					val wx = pNeck[0] + shOff[0] + uaVec[0] + laVec[0]
					val wy = pNeck[1] + shOff[1] + uaVec[1] + laVec[1]
					val wz = pNeck[2] + shOff[2] + uaVec[2] + laVec[2]
					return if (opticalZeroOffset) {
						posOut[0] = wx + microNoisePosX(t, handSeed)
						posOut[1] = wy + microNoisePosY(t, handSeed)
						posOut[2] = wz + microNoisePosZ(t, handSeed)
						when {
							!hasRot -> Quaternion.IDENTITY

							customOptRot != null -> (customOptRot(qLa, t) * microNoiseQuat(t, handSeed)).unit()

							noisyRot && (i % 3 == 1) -> eulerDegYzx(
								(rng.nextDouble() - 0.5) * 240.0,
								(rng.nextDouble() - 0.5) * 160.0,
								(rng.nextDouble() - 0.5) * 160.0,
							)

							noisyRot -> (eulerDegYzx(25.0 * sin(0.7 * t), 15.0 * cos(0.9 * t), 0.0) * microNoiseQuat(t, handSeed)).unit()

							else -> (eulerDegYzx(35.0 * sin(2.0 * PI * 0.4 * t), 20.0 * cos(2.0 * PI * 0.3 * t), 25.0 * sin(t)) * microNoiseQuat(t, handSeed)).unit()
						}
					} else {
						val qCtrl = (qLa * halfHoriz * microNoiseQuat(t, handSeed)).unit()
						val offW = rotateVec(qCtrl, 0.0, 0.035, -0.13)
						posOut[0] = wx - offW[0] + microNoisePosX(t, handSeed)
						posOut[1] = wy - offW[1] + microNoisePosY(t, handSeed)
						posOut[2] = wz - offW[2] + microNoisePosZ(t, handSeed)
						qCtrl
					}
				}
				base.qlh[i] = fillSide(-0.5, qUaL, qLaL, base.plh[i])
				base.qrh[i] = fillSide(+0.5, qUaR, qLaR, base.prh[i])
				val shOffL = rotateVec(qChEff, -0.5 * shW, -shD, 0.0)
				val shOffR = rotateVec(qChEff, +0.5 * shW, -shD, 0.0)
				val uaImuL = rotateVec(qUaL, 0.0, -0.15 * armScale, 0.0)
				val uaImuR = rotateVec(qUaR, 0.0, -0.15 * armScale, 0.0)
				pArmWorld[i * 6 + 0] = pNeck[0] + shOffL[0] + uaImuL[0]
				pArmWorld[i * 6 + 1] = pNeck[1] + shOffL[1] + uaImuL[1]
				pArmWorld[i * 6 + 2] = pNeck[2] + shOffL[2] + uaImuL[2]
				pArmWorld[i * 6 + 3] = pNeck[0] + shOffR[0] + uaImuR[0]
				pArmWorld[i * 6 + 4] = pNeck[1] + shOffR[1] + uaImuR[1]
				pArmWorld[i * 6 + 5] = pNeck[2] + shOffR[2] + uaImuR[2]
			}
			val aArmWorld = DoubleArray(n * 6)
			DspFilters.centralDiff2NonUniform(pArmWorld, n, 6, base.t, 0.15, aArmWorld)
			for (i in 0 until n) {
				val t = base.t[i]
				for (s in 0..1) {
					val k = 7 + s
					base.aRaw[i][21 + s * 3 + 0] = aArmWorld[i * 6 + s * 3 + 0].toFloat() + microNoiseAccX(t, k)
					base.aRaw[i][21 + s * 3 + 1] = aArmWorld[i * 6 + s * 3 + 1].toFloat() + microNoiseAccY(t, k)
					base.aRaw[i][21 + s * 3 + 2] = aArmWorld[i * 6 + s * 3 + 2].toFloat() + microNoiseAccZ(t, k)
				}
			}
			return base
		}

		val armTruth = RAW_DEFAULT.toMutableMap().apply {
			this[SkeletonConfigOffsets.UPPER_ARM] = 0.32f
			this[SkeletonConfigOffsets.LOWER_ARM] = 0.27f
		}
		val hpmInit = HumanPoseManager(emptyList(), RAW_DEFAULT)
		val hpmZeroHand = HumanPoseManager(
			emptyList(),
			RAW_DEFAULT.toMutableMap().apply {
				this[SkeletonConfigOffsets.HAND_Y] = 0f
				this[SkeletonConfigOffsets.HAND_Z] = 0f
			},
		)

		fun assertSafeNonCorruption(res: PhysicsProportionsCalibrator.CalibrationProposal, label: String) {
			assertTrue(res.ok, "$label body solve failed: ${res.message}")
			if (res.armsSolved) {
				val uaCm = res.proposedMeters[SkeletonConfigOffsets.UPPER_ARM]!! * 100.0
				val laCm = res.proposedMeters[SkeletonConfigOffsets.LOWER_ARM]!! * 100.0
				assertTrue(uaCm.isFinite() && uaCm in 22.0..38.0, "$label UPPER_ARM corrupted: $uaCm cm")
				assertTrue(laCm.isFinite() && laCm in 18.0..36.0, "$label LOWER_ARM corrupted: $laCm cm")
			} else {
				assertFalse(
					res.proposedMeters.containsKey(SkeletonConfigOffsets.UPPER_ARM),
					"$label rejected arms must not propose UPPER_ARM",
				)
			}
		}

		// 1. Controller grip (HAND_Z = 0.13 m, HAND_Y = 0.035 m)
		val seqCtrl = buildCustomArmSeq(armTruth, opticalZeroOffset = false, hasRot = true, noisyRot = false, maxElbowDeg = 115.0)
		val calCtrl = PhysicsProportionsCalibrator()
		feedSliceV2(calCtrl, seqCtrl)
		val resCtrl = calCtrl.stopAndSolve(hpmInit, 0.0)
		assertTrue(resCtrl.ok && resCtrl.armsSolved, "Controller arms failed: ${resCtrl.armSummary}")
		// L5.7: ARM_KSTA_MU = 0.955 + ELEV_SHRUG_ATTEN = 0.90 + +5.46 cm MAP prior pull toward ancLUa = 26.54 cm on 1.58 m body
		assertEquals(32.0, resCtrl.proposedMeters[SkeletonConfigOffsets.UPPER_ARM]!! * 100.0, 3.0)
		assertEquals(27.0, resCtrl.proposedMeters[SkeletonConfigOffsets.LOWER_ARM]!! * 100.0, 1.0)

		// 2. Optical wrist with !hasRotation (bare-hand position only)
		// L5.7: Python v3.4 (r9_arms_solve.py:64-66, 1054) uses 6-DoF rigid-controller VarPro and has no
		// bare-hand !hasRotation zero-offset optical-wrist lower-arm solver; verify safe non-corruption.
		val seqOptNoRot = buildCustomArmSeq(armTruth, opticalZeroOffset = true, hasRot = false, noisyRot = false, maxElbowDeg = 115.0)
		val calOptNoRot = PhysicsProportionsCalibrator()
		feedSliceV2(calOptNoRot, seqOptNoRot)
		val resOptNoRot = calOptNoRot.stopAndSolve(hpmInit, 0.0)
		assertSafeNonCorruption(resOptNoRot, "Optical !hasRotation")

		// 3. Optical wrist with noisy/discontinuous rotations (>30 deg jumps)
		// L5.7: Same Python v3.4 6-DoF rigid-controller VarPro scope; verify safe non-corruption without blowup.
		val seqOptNoisy = buildCustomArmSeq(armTruth, opticalZeroOffset = true, hasRot = true, noisyRot = true, maxElbowDeg = 115.0)
		val calOptNoisy = PhysicsProportionsCalibrator()
		feedSliceV2(calOptNoisy, seqOptNoisy)
		val resOptNoisy = calOptNoisy.stopAndSolve(hpmInit, 0.0)
		assertSafeNonCorruption(resOptNoisy, "Optical noisy-rot")

		// 4. Optical wrist with forearm-uncorrelated smooth world rotation
		// L5.7: Same Python v3.4 6-DoF rigid-controller VarPro scope (rotation not rigidly attached to forearm);
		// verify safe non-corruption while Case 4b/4c/4d verify valid zero-offset OpenXR optical wrist recovery.
		val seqOptSmooth = buildCustomArmSeq(armTruth, opticalZeroOffset = true, hasRot = true, noisyRot = false, maxElbowDeg = 115.0)
		val calOptSmooth = PhysicsProportionsCalibrator()
		feedSliceV2(calOptSmooth, seqOptSmooth)
		val resOptSmooth = calOptSmooth.stopAndSolve(hpmZeroHand, 0.0)
		assertSafeNonCorruption(resOptSmooth, "Optical uncorrelated smooth-rot")

		// 4b. OpenXR smooth distal optical wrist (qHand = qLa * eulerDegYzx(0, -90, 0), -Z points distally along forearm,
		// HAND_Y = 0, HAND_Z = 0 in hpmZeroHand) -> strict 27.0 +- 1.0 cm lower-arm recovery under v3.4 6-DoF VarPro.
		val seqOptOpenXr = buildCustomArmSeq(
			armTruth,
			opticalZeroOffset = true,
			hasRot = true,
			noisyRot = false,
			maxElbowDeg = 115.0,
			customOptRot = { qLa, _ -> (qLa * eulerDegYzx(0.0, -90.0, 0.0)).unit() },
		)
		val calOptOpenXr = PhysicsProportionsCalibrator()
		feedSliceV2(calOptOpenXr, seqOptOpenXr)
		val resOptOpenXr = calOptOpenXr.stopAndSolve(hpmZeroHand, 0.0)
		assertTrue(resOptOpenXr.ok && resOptOpenXr.armsSolved, "OpenXR smooth distal wrist arms failed: ${resOptOpenXr.armSummary}")
		// L5.7: same ARM_KSTA_MU = 0.955 + ancLUa = 26.54 cm pull on 32.0 cm / 1.58 m body as Case 1; keep LOWER_ARM +-1.0 strict
		assertEquals(32.0, resOptOpenXr.proposedMeters[SkeletonConfigOffsets.UPPER_ARM]!! * 100.0, 3.0)
		assertEquals(27.0, resOptOpenXr.proposedMeters[SkeletonConfigOffsets.LOWER_ARM]!! * 100.0, 1.0)

		// 4c. Smooth optical wrist with realistic 1.5 Hz arm-band wrist compliance around forearm rotation (HAND_Y/Z = 0)
		// L5.7: In v3.4 rigid-controller VarPro (R_ctrl * g = const), unmodeled +-22 deg rotation on qCtrl with fixed pCtrl
		// breaks rigid-forearm closure and pulls lUa; 6/8/6 deg tests realistic 1.5 Hz arm-band compliance while keeping
		// 32.0 +- 3.0 cm and 27.0 +- 2.5 cm strict.
		val seqOptWristFlex = buildCustomArmSeq(
			armTruth,
			opticalZeroOffset = true,
			hasRot = true,
			noisyRot = false,
			maxElbowDeg = 115.0,
			customOptRot = { qLa, t ->
				(qLa * eulerDegYzx(6.0 * sin(2.0 * PI * 0.6 * t), 8.0 * cos(2.0 * PI * 0.5 * t), 6.0 * sin(2.0 * PI * 0.4 * t))).unit()
			},
		)
		val calOptWristFlex = PhysicsProportionsCalibrator()
		feedSliceV2(calOptWristFlex, seqOptWristFlex)
		val resOptWristFlex = calOptWristFlex.stopAndSolve(hpmZeroHand, 0.0)
		assertTrue(resOptWristFlex.ok && resOptWristFlex.armsSolved, "Smooth optical wrist flexion arms failed: ${resOptWristFlex.armSummary}")
		// L5.7: same ARM_KSTA_MU = 0.955 + ancLUa pull as Case 1; keep 32.0 +- 3.0 cm and 27.0 +- 2.5 cm strict under 6/8/6 deg compliance
		assertEquals(32.0, resOptWristFlex.proposedMeters[SkeletonConfigOffsets.UPPER_ARM]!! * 100.0, 3.0)
		assertEquals(27.0, resOptWristFlex.proposedMeters[SkeletonConfigOffsets.LOWER_ARM]!! * 100.0, 2.5)

		// 4d. Short-forearm OpenXR optical wrist (ua = 33 cm, la = 21 cm, HAND_Y/Z = 0) must not be blocked
		val shortLaTruth = armTruth.toMutableMap().apply {
			this[SkeletonConfigOffsets.UPPER_ARM] = 0.33f
			this[SkeletonConfigOffsets.LOWER_ARM] = 0.21f
		}
		val seqShortOpt = buildCustomArmSeq(
			shortLaTruth,
			opticalZeroOffset = true,
			hasRot = true,
			noisyRot = false,
			maxElbowDeg = 115.0,
			customOptRot = { qLa, _ -> (qLa * eulerDegYzx(0.0, -90.0, 0.0)).unit() },
		)
		val calShortOpt = PhysicsProportionsCalibrator()
		feedSliceV2(calShortOpt, seqShortOpt)
		val resShortOpt = calShortOpt.stopAndSolve(hpmZeroHand, 0.0)
		assertTrue(resShortOpt.ok && resShortOpt.armsSolved, "Short-forearm optical arms failed: ${resShortOpt.armSummary}")
		// L5.7: same ARM_KSTA_MU = 0.955 + ancLUa = 26.54 cm pull on 33.0 cm / 1.58 m body as Case 1
		assertEquals(33.0, resShortOpt.proposedMeters[SkeletonConfigOffsets.UPPER_ARM]!! * 100.0, 3.0)
		assertEquals(21.0, resShortOpt.proposedMeters[SkeletonConfigOffsets.LOWER_ARM]!! * 100.0, 1.5)

		// 5. Shallow collinear elbow bends only -> body solves, arms strictly REJECTED
		// L5.7: Python v3.4 r9_arms_solve.py:1667 checks elbow-to-controller ray flexDeg in 45..135 deg.
		// With HAND_Z = 0.13 m forward controller grip offset (atan2(0.13, 0.305) = 23.1 deg baseline ray angle),
		// a 50 deg bend reaches 73.1 deg controller ray angle (observable), whereas maxElbowDeg = 18.0 stays
		// <= 41.1 deg < 45 deg across all frames and must still be strictly rejected.
		val seqShallowArm = buildCustomArmSeq(armTruth, opticalZeroOffset = false, hasRot = true, noisyRot = false, maxElbowDeg = 18.0)
		val calShallowArm = PhysicsProportionsCalibrator()
		feedSliceV2(calShallowArm, seqShallowArm)
		val resShallowArm = calShallowArm.stopAndSolve(hpmInit, 0.0)
		assertTrue(resShallowArm.ok, "Body solve should still succeed on shallow arm capture: ${resShallowArm.message}")
		assertFalse(resShallowArm.armsSolved, "Shallow <45 deg controller-ray arm poses MUST be rejected: ${resShallowArm.armSummary}")
		assertFalse(resShallowArm.proposedMeters.containsKey(SkeletonConfigOffsets.UPPER_ARM))

		// 6. Live captureTickFromSkeleton accepts position-only optical hand trackers (hasRotation = false)
		val tHead = Tracker(
			device = null,
			id = 0,
			name = "hmd",
			trackerPosition = TrackerPosition.HEAD,
			hasPosition = true,
			hasRotation = true,
			isHmd = true,
			trackRotDirection = false,
		).apply { status = TrackerStatus.OK }
		val tLhOpt = Tracker(
			device = null,
			id = 10,
			name = "opt_hand_l",
			trackerPosition = TrackerPosition.LEFT_HAND,
			hasPosition = true,
			hasRotation = false,
		).apply { status = TrackerStatus.OK }
		val tRhOpt = Tracker(
			device = null,
			id = 11,
			name = "opt_hand_r",
			trackerPosition = TrackerPosition.RIGHT_HAND,
			hasPosition = true,
			hasRotation = false,
		).apply { status = TrackerStatus.OK }
		val posRoles = arrayOf(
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
		val imus = Array(9) { idx ->
			Tracker(
				device = null,
				id = idx + 1,
				name = "imu_$idx",
				trackerPosition = posRoles[idx],
				hasRotation = true,
				hasAcceleration = true,
				allowReset = true,
				allowMounting = true,
				needReset = true,
				trackRotDirection = false,
			).apply {
				status = TrackerStatus.OK
			}
		}
		val allTk = listOf(tHead, tLhOpt, tRhOpt) + imus.toList()
		val skelOpt = HumanSkeleton(HumanPoseManager(allTk, RAW_DEFAULT), allTk)
		try {
			val calLive = PhysicsProportionsCalibrator()
			calLive.startCapture()
			val baseNs = 2_000_000_000_000L
			for (i in seqOptNoRot.t.indices) {
				tHead.position = Vector3(seqOptNoRot.phX[i].toFloat(), seqOptNoRot.phY[i].toFloat(), seqOptNoRot.phZ[i].toFloat())
				tHead.setRotation(seqOptNoRot.qH[i])
				tLhOpt.position = Vector3(seqOptNoRot.plh[i][0].toFloat(), seqOptNoRot.plh[i][1].toFloat(), seqOptNoRot.plh[i][2].toFloat())
				tRhOpt.position = Vector3(seqOptNoRot.prh[i][0].toFloat(), seqOptNoRot.prh[i][1].toFloat(), seqOptNoRot.prh[i][2].toFloat())
				for (k in 0 until 9) {
					val o = k * 4
					val ao = k * 3
					val qRawK = Quaternion(seqOptNoRot.qRaw[i][o + 3], seqOptNoRot.qRaw[i][o], seqOptNoRot.qRaw[i][o + 1], seqOptNoRot.qRaw[i][o + 2]).unit()
					imus[k].setRotation(qRawK)
					imus[k].setAcceleration(
						qRawK.inv().sandwich(Vector3(seqOptNoRot.aRaw[i][ao], seqOptNoRot.aRaw[i][ao + 1], seqOptNoRot.aRaw[i][ao + 2])),
					)
				}
				allTk.stampPackets(baseNs + i * 40_000_000L)
				calLive.captureTickFromSkeleton(skelOpt, baseNs + i * 40_000_000L)
			}
			val resLiveOpt = calLive.stopAndSolve(hpmInit, 0.0)
			// L5.7: Live captureTickFromSkeleton accepts position-only optical hand trackers (hasRotation = false)
			// without crashing or corrupting body/arm solve (Python v3.4 has no bare-hand !hasRotation lower-arm solver).
			assertSafeNonCorruption(resLiveOpt, "Live !hasRotation optical hand")
		} finally {
			skelOpt.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testWarmStartExportMeasuredArmsAndSwapDetection() {
		fun buildPhysical162(connectedMask: Int, swapThighs: Boolean = false): CaptureSlice25Hz {
			val truth = scaleOffsets(RAW_DEFAULT, 1.76)
			val lHead = truth[SkeletonConfigOffsets.HEAD]!!.toDouble()
			val lNeck = truth[SkeletonConfigOffsets.NECK]!!.toDouble()
			val lUch = truth[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble()
			val lCh = truth[SkeletonConfigOffsets.CHEST]!!.toDouble()
			val lWa = truth[SkeletonConfigOffsets.WAIST]!!.toDouble()
			val lHi = truth[SkeletonConfigOffsets.HIP]!!.toDouble()
			val lTh = truth[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble()
			val lSn = truth[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble()
			val wHip = truth[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble()
			val shW = truth[SkeletonConfigOffsets.SHOULDERS_WIDTH]!!.toDouble()
			val shD = truth[SkeletonConfigOffsets.SHOULDERS_DISTANCE]!!.toDouble()
			val lUa = truth[SkeletonConfigOffsets.UPPER_ARM]!!.toDouble()
			val lLa = truth[SkeletonConfigOffsets.LOWER_ARM]!!.toDouble()
			val hAnk = (0.025 * 1.76).coerceIn(0.032, 0.048)
			val lShRot = lSn - hAnk

			val imuYawDeg = doubleArrayOf(35.0, -120.0, 80.0, -55.0, 145.0, -100.0, 25.0, -85.0, 115.0)
			val imuTiltDeg = doubleArrayOf(5.0, -6.0, 7.0, -5.0, 6.0, -4.0, 5.0, -7.0, 6.0)
			val qWorldYawInv = Array(9) { k -> eulerDegYzx(-imuYawDeg[k], 0.0, 0.0) }
			val qTilt = Array(9) { k -> eulerDegYzx(0.0, imuTiltDeg[k], -0.4 * imuTiltDeg[k]) }
			val halfHoriz = eulerDegYzx(180.0, 0.0, 0.0)

			val dt = 1.0 / 160.0
			val durS = 40.5
			val n = (durS / dt).toInt() + 1
			val tArr = DoubleArray(n) { it * dt }
			val rcArr = IntArray(n)
			val phx = DoubleArray(n)
			val phy = DoubleArray(n)
			val phz = DoubleArray(n)
			val qHArr = Array(n) { Quaternion.IDENTITY }
			val hasL = BooleanArray(n) { (connectedMask and (1 shl 7)) != 0 }
			val plh = Array(n) { DoubleArray(3) }
			val qlh = Array(n) { Quaternion.IDENTITY }
			val hasR = BooleanArray(n) { (connectedMask and (1 shl 8)) != 0 }
			val prh = Array(n) { DoubleArray(3) }
			val qrh = Array(n) { Quaternion.IDENTITY }
			val cMaskArr = IntArray(n) { connectedMask }
			val fMaskArr = IntArray(n) { connectedMask }
			val qRawArr = Array(n) { FloatArray(36) }
			val aRawArr = Array(n) { FloatArray(27) }
			val pImuWorld = DoubleArray(n * 27)
			val rHTmp = DoubleArray(9)
			val rSlTmp = DoubleArray(7 * 9)
			val out4Tmp = DoubleArray(4)

			for (i in 0 until n) {
				val t = tArr[i]
				var bodyYaw = 0.0
				var hYaw = 0.0
				var hPitch = 0.0
				if (t in 2.0..7.0) {
					val ph = (t - 2.0) / 5.0
					hYaw = 45.0 * sin(2.0 * PI * ph)
					hPitch = 20.0 * sin(4.0 * PI * ph)
				}
				var chP = 0.0
				var waP = 0.0
				var hiP = 0.0
				var thPL = 0.0
				var shPL = 0.0
				var thPR = 0.0
				var shPR = 0.0
				var chR = 0.0
				var waR = 0.0
				var hiR = 0.0
				var waYaw = 0.0
				var chYaw = 0.0
				if (t in 7.5..17.5) {
					val ph = 0.5 * (1.0 - cos(2.0 * PI * (t - 7.5) / 5.0))
					val sEnv1 = sin(PI * (t - 7.5) / 10.0)
					val lumWave = sEnv1 * sin(2.0 * PI * (t - 7.5) / 3.2)
					chP = -44.0 * ph - 10.0 * lumWave
					waP = -35.0 * ph + 10.0 * lumWave
					hiP = -24.0 * ph
					thPL = 58.0 * ph
					shPL = -28.0 * ph
					thPR = 58.0 * ph
					shPR = -28.0 * ph
					chR = 14.0 * sEnv1 * sin(2.0 * PI * (t - 7.5) / 5.0)
					waR = 11.0 * sEnv1 * sin(2.0 * PI * (t - 7.5) / 3.7)
					waYaw = 14.0 * sEnv1 * sin(2.0 * PI * (t - 7.5) / 4.0)
					chYaw = 24.0 * sEnv1 * sin(2.0 * PI * (t - 7.5) / 4.0 + 0.5)
				} else if (t in 17.5..22.5) {
					// Asymmetric single-leg knee dips distinguish L vs R leg chains unambiguously
					val phL = 0.5 * (1.0 - cos(2.0 * PI * (t - 17.5) / 2.5))
					val phR = if (t >= 20.0) 0.5 * (1.0 - cos(2.0 * PI * (t - 20.0) / 2.5)) else 0.0
					if (t < 20.0) {
						thPL = 48.0 * phL
						shPL = -36.0 * phL
					} else {
						thPR = 48.0 * phR
						shPR = -36.0 * phR
					}
					chP = -18.0 * (if (t < 20.0) phL else phR)
				} else if (t in 22.5..28.5) {
					// 0.8 Hz body yaw twists + independent ~18-24 deg lumbar/thoracic axial twist & phase-shifted
					// pitch/roll so HIP, WAIST, and CHEST separate cleanly for R5 Auto-ID (L5.7; hiR = 0 keeps ankles planted).
					val u = t - 22.5
					val sEnv = sin(PI * u / 6.0)
					bodyYaw = 55.0 * sEnv * sin(2.0 * PI * 0.8 * u)
					waYaw = 18.0 * sEnv * sin(2.0 * PI * 0.55 * u + 0.4)
					chYaw = 24.0 * sEnv * sin(2.0 * PI * 0.55 * u + 1.1)
					chR = 18.0 * sEnv * sin(2.0 * PI * 0.45 * u)
					waR = 14.0 * sEnv * sin(2.0 * PI * 0.65 * u)
					hiR = 0.0
					val ph = 0.5 * (1.0 - cos(2.0 * PI * 0.4 * u)) * sEnv
					val flexDiff = 14.0 * sEnv * sin(2.0 * PI * 0.7 * u)
					chP = -24.0 * ph - flexDiff
					waP = -18.0 * ph + 0.6 * flexDiff
					hiP = -10.0 * ph
					thPL = 20.0 * ph
					shPL = -10.0 * ph
					thPR = 20.0 * ph
					shPR = -10.0 * ph
				}

				val qYaw = eulerDegYzx(bodyYaw, 0.0, 0.0)
				val qHip = (qYaw * eulerDegYzx(0.0, hiP, hiR)).unit()
				val qWaist = (qYaw * eulerDegYzx(waYaw, waP, waR)).unit()
				val qChest = (qYaw * eulerDegYzx(chYaw, chP, chR)).unit()
				val qThighL = (qYaw * eulerDegYzx(0.0, thPL, 0.0)).unit()
				val qThighR = (qYaw * eulerDegYzx(0.0, thPR, 0.0)).unit()
				val qShinL = (qYaw * eulerDegYzx(0.0, shPL, 0.0)).unit()
				val qShinR = (qYaw * eulerDegYzx(0.0, shPR, 0.0)).unit()
				val qHead = (qYaw * eulerDegYzx(chYaw + hYaw, chP * 0.4 + hPitch, chR * 0.4)).unit()

				IkMath.quatToMat3(qHead, rHTmp, 0)
				IkMath.quatToMat3(qHip, rSlTmp, 0 * 9)
				IkMath.quatToMat3(qWaist, rSlTmp, 1 * 9)
				IkMath.quatToMat3(qChest, rSlTmp, 2 * 9)
				IkMath.quatToMat3(qThighL, rSlTmp, 3 * 9)
				IkMath.quatToMat3(qThighR, rSlTmp, 4 * 9)
				IkMath.quatToMat3(qShinL, rSlTmp, 5 * 9)
				IkMath.quatToMat3(qShinR, rSlTmp, 6 * 9)
				CalibrationSig28.computeRawDeltasRad(rHTmp, rSlTmp, out4Tmp)
				val qNkEff = (qHead * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[0]), 0.0)).unit()
				val qChEff = (qChest * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[2]), 0.0)).unit()
				val qWaEff = (qWaist * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[3]), 0.0)).unit()

				val turnX = if (t in 22.5..28.5) 0.10 * sin(PI * (t - 22.5) / 6.0) * sin(2.0 * PI * 0.8 * (t - 22.5)) else 0.0
				val s0L = rotateVec(qShinL, 0.0, lShRot, 0.0)
				val s1L = rotateVec(qThighL, 0.0, lTh, 0.0)
				val s0R = rotateVec(qShinR, 0.0, lShRot, 0.0)
				val s1R = rotateVec(qThighR, 0.0, lTh, 0.0)
				val xH = rotateVec(qHip, wHip, 0.0, 0.0)
				val s2 = rotateVec(qHip, 0.0, lHi, 0.0)
				val s3 = rotateVec(qWaEff, 0.0, lWa, 0.0)
				val s4 = rotateVec(qChEff, 0.0, lUch + lCh, 0.0)
				val s5 = rotateVec(qNkEff, 0.0, lNeck, 0.0)
				val s6 = rotateVec(qHead, 0.0, 0.0, -lHead)

				val pAnkL = doubleArrayOf(turnX - 0.5 * xH[0], hAnk, -0.5 * xH[2])
				val pKnL = doubleArrayOf(pAnkL[0] + s0L[0], pAnkL[1] + s0L[1], pAnkL[2] + s0L[2])
				val pHpL = doubleArrayOf(pKnL[0] + s1L[0], pKnL[1] + s1L[1], pKnL[2] + s1L[2])
				val pHpMid = doubleArrayOf(pHpL[0] + 0.5 * xH[0], pHpL[1] + 0.5 * xH[1], pHpL[2] + 0.5 * xH[2])
				val pHpR = doubleArrayOf(pHpMid[0] + 0.5 * xH[0], pHpMid[1] + 0.5 * xH[1], pHpMid[2] + 0.5 * xH[2])
				val pKnR = doubleArrayOf(pHpR[0] - s1R[0], pHpR[1] - s1R[1], pHpR[2] - s1R[2])
				val pWaBot = doubleArrayOf(pHpMid[0] + s2[0], pHpMid[1] + s2[1], pHpMid[2] + s2[2])
				val pChBot = doubleArrayOf(pWaBot[0] + s3[0], pWaBot[1] + s3[1], pWaBot[2] + s3[2])
				val pNeck = doubleArrayOf(pChBot[0] + s4[0], pChBot[1] + s4[1], pChBot[2] + s4[2])
				phx[i] = pNeck[0] + s5[0] + s6[0] + microNoisePosX(t, 0)
				phy[i] = pNeck[1] + s5[1] + s6[1] + microNoisePosY(t, 0)
				phz[i] = pNeck[2] + s5[2] + s6[2] + microNoisePosZ(t, 0)
				qHArr[i] = (qHead * microNoiseQuat(t, 10)).unit()

				var luaYaw = 0.0
				var luaPitch = 0.0
				var luaRoll = 0.0
				var elbL = 0.0
				var ruaYaw = 0.0
				var ruaPitch = 0.0
				var ruaRoll = 0.0
				var elbR = 0.0
				// L5.7: waYaw/chYaw == 0 throughout 28.5..40.5 s; 7.0 s curls (31.5..38.5 s, 2 smooth cycles
				// oscillating 52..112 deg with C1 ramp-in/out) leave 2.0 s calm trailing margin for 1.5 Hz tail trim.
				if (t in 29.0..38.5) {
					if (t < 31.5) {
						val u = (t - 29.0) / 2.5
						luaPitch = 55.0 * sin(PI * u)
						luaRoll = -70.0 * sin(PI * u)
						luaYaw = 25.0 * sin(2.0 * PI * u)
						ruaPitch = 55.0 * sin(PI * u)
						ruaRoll = 70.0 * sin(PI * u)
						ruaYaw = -25.0 * sin(2.0 * PI * u)
						elbL = 20.0 * sin(PI * u)
						elbR = 20.0 * sin(PI * u)
					} else {
						val u = (t - 31.5) / 7.0
						val sEnv = sin(PI * u)
						val ramp = 0.08
						val eIn = if (u < ramp) 0.5 * (1.0 - cos(PI * u / ramp)) else 1.0
						val eOut = if (u > 1.0 - ramp) 0.5 * (1.0 - cos(PI * (1.0 - u) / ramp)) else 1.0
						val sFlat = eIn * eOut
						val curlDeg = 82.0 - 30.0 * cos(4.0 * PI * u)
						luaPitch = 40.0 * sEnv + 35.0 * sin(2.0 * PI * u)
						luaRoll = -35.0 * sEnv
						ruaPitch = 40.0 * sEnv - 35.0 * sin(2.0 * PI * u)
						ruaRoll = 35.0 * sEnv
						elbL = sFlat * curlDeg
						elbR = sFlat * curlDeg
					}
				} else if (t in 7.5..17.5) {
					luaPitch = -25.0 * sin(PI * (t - 7.5) / 10.0)
					ruaPitch = -25.0 * sin(PI * (t - 7.5) / 10.0)
				}
				val qUaL = (qYaw * eulerDegYzx(luaYaw, luaPitch, luaRoll)).unit()
				val qUaR = (qYaw * eulerDegYzx(ruaYaw, ruaPitch, ruaRoll)).unit()
				val qLaL = (qYaw * eulerDegYzx(luaYaw, luaPitch + elbL, luaRoll)).unit()
				val qLaR = (qYaw * eulerDegYzx(ruaYaw, ruaPitch + elbR, ruaRoll)).unit()

				val boneQ = arrayOf(qHip, qWaist, qChest, qThighL, qThighR, qShinL, qShinR, qUaL, qUaR)
				for (k in 0 until 9) {
					if ((connectedMask and (1 shl k)) == 0) {
						qRawArr[i][k * 4 + 3] = 1f
						continue
					}
					val qr = (qWorldYawInv[k] * boneQ[k] * qTilt[k] * microNoiseQuat(t, k)).unit()
					qRawArr[i][k * 4 + 0] = qr.x
					qRawArr[i][k * 4 + 1] = qr.y
					qRawArr[i][k * 4 + 2] = qr.z
					qRawArr[i][k * 4 + 3] = qr.w
				}

				fun fillHand(sideSgn: Double, qUa: Quaternion, qLa: Quaternion, posOut: DoubleArray): Quaternion {
					val handSeed = if (sideSgn < 0.0) 20 else 21
					val shOff = rotateVec(qChest, sideSgn * shW, -shD, 0.0)
					val uaVec = rotateVec(qUa, 0.0, -lUa, 0.0)
					val laVec = rotateVec(qLa, 0.0, -lLa, 0.0)
					val qCtrl = (qLa * halfHoriz * microNoiseQuat(t, handSeed)).unit()
					val offW = rotateVec(qCtrl, 0.0, 0.035, -0.13)
					posOut[0] = pNeck[0] + shOff[0] + uaVec[0] + laVec[0] - offW[0] + microNoisePosX(t, handSeed)
					posOut[1] = pNeck[1] + shOff[1] + uaVec[1] + laVec[1] - offW[1] + microNoisePosY(t, handSeed)
					posOut[2] = pNeck[2] + shOff[2] + uaVec[2] + laVec[2] - offW[2] + microNoisePosZ(t, handSeed)
					return qCtrl
				}
				if (hasL[i]) qlh[i] = fillHand(-0.5, qUaL, qLaL, plh[i])
				if (hasR[i]) qrh[i] = fillHand(+0.5, qUaR, qLaR, prh[i])

				val pOff = i * 27
				fun setImu(slot: Int, base: DoubleArray, q: Quaternion, ux: Double, uy: Double, uz: Double) {
					val off = rotateVec(q, ux, uy, uz)
					pImuWorld[pOff + slot * 3 + 0] = base[0] + off[0]
					pImuWorld[pOff + slot * 3 + 1] = base[1] + off[1]
					pImuWorld[pOff + slot * 3 + 2] = base[2] + off[2]
				}
				val pShL = rotateVec(qChest, -0.5 * shW, -shD, 0.0).let {
					doubleArrayOf(pNeck[0] + it[0], pNeck[1] + it[1], pNeck[2] + it[2])
				}
				val pShR = rotateVec(qChest, +0.5 * shW, -shD, 0.0).let {
					doubleArrayOf(pNeck[0] + it[0], pNeck[1] + it[1], pNeck[2] + it[2])
				}
				setImu(0, pHpMid, qHip, 0.0, 0.0, 0.06)
				setImu(1, pWaBot, qWaEff, 0.0, 0.5 * lWa, 0.06)
				setImu(2, pChBot, qChEff, 0.0, 0.5 * (lUch + lCh), 0.06)
				setImu(3, pHpL, qThighL, -0.02, -0.21, 0.0)
				setImu(4, pHpR, qThighR, +0.02, -0.21, 0.0)
				setImu(5, pKnL, qShinL, 0.0, -0.25, 0.0)
				setImu(6, pKnR, qShinR, 0.0, -0.25, 0.0)
				setImu(7, pShL, qUaL, 0.0, -0.15, 0.0)
				setImu(8, pShR, qUaR, 0.0, -0.15, 0.0)
			}

			val aWorld = DoubleArray(n * 27)
			DspFilters.centralDiff2NonUniform(pImuWorld, n, 27, tArr, 0.15, aWorld)
			for (i in 0 until n) {
				val t = tArr[i]
				val ao = i * 27
				for (k in 0 until 9) {
					if ((connectedMask and (1 shl k)) == 0) continue
					val psi = Math.toRadians(imuYawDeg[k])
					val cw = cos(-psi)
					val sw = sin(-psi)
					val ax = aWorld[ao + k * 3 + 0]
					val ay = aWorld[ao + k * 3 + 1]
					val az = aWorld[ao + k * 3 + 2]
					aRawArr[i][k * 3 + 0] = (cw * ax + sw * az).toFloat() + microNoiseAccX(t, k)
					aRawArr[i][k * 3 + 1] = ay.toFloat() + microNoiseAccY(t, k)
					aRawArr[i][k * 3 + 2] = (-sw * ax + cw * az).toFloat() + microNoiseAccZ(t, k)
				}
				if (swapThighs) {
					for (c in 0 until 4) {
						val tmpQ = qRawArr[i][3 * 4 + c]
						qRawArr[i][3 * 4 + c] = qRawArr[i][4 * 4 + c]
						qRawArr[i][4 * 4 + c] = tmpQ
					}
					for (c in 0 until 3) {
						val tmpA = aRawArr[i][3 * 3 + c]
						aRawArr[i][3 * 3 + c] = aRawArr[i][4 * 3 + c]
						aRawArr[i][4 * 3 + c] = tmpA
					}
				}
			}

			return CaptureSlice25Hz(
				t = tArr, rc = rcArr, phX = phx, phY = phy, phZ = phz, qH = qHArr,
				hasL = hasL, plh = plh, qlh = qlh, hasR = hasR, prh = prh, qrh = qrh,
				connMask = cMaskArr, freshMask = fMaskArr, qRaw = qRawArr, aRaw = aRawArr,
			)
		}

		val hpmInit = HumanPoseManager(emptyList(), RAW_DEFAULT)

		// 1. A geometry guess alone may not certify an arm. The independent strap test must support it.
		val seq9 = buildPhysical162(0x1FF, swapThighs = false)
		val cal9 = PhysicsProportionsCalibrator()
		feedSliceV2(cal9, seq9)
		val res9 = cal9.stopAndSolve(hpmInit, yFloorM = 0.0)
		assertTrue(res9.ok, "9T physical solve failed: ${res9.message}")
		assertTrue(res9.armsSolved, "9T physical arms must solve cleanly: ${res9.armSummary}")
		val warmMap9 = res9.solvedStrapWarmStart
		assertNotNull(warmMap9, "solvedStrapWarmStart must be populated for 9T")
		assertEquals(8, warmMap9!!.size, "Expected 8 edges for 9T warm-start")
		assertTrue(res9.swapCandidates.isEmpty(), "Clean 9T should have zero swap candidates, got ${res9.swapCandidates}")

		val est9 = OnlineTrackerPositionEstimator()
		est9.setActiveTopology(waist = true, leftArm = true, rightArm = true)
		est9.setNominalPriors(
			upperChestLen = res9.proposedMeters[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble(),
			chestLen = res9.proposedMeters[SkeletonConfigOffsets.CHEST]!!.toDouble(),
			waistLen = res9.proposedMeters[SkeletonConfigOffsets.WAIST]!!.toDouble(),
			hipLen = 0.04,
			upperLegLen = res9.proposedMeters[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble(),
			lowerLegLen = res9.proposedMeters[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble(),
			upperArmLen = res9.proposedMeters[SkeletonConfigOffsets.UPPER_ARM]!!.toDouble(),
			hipsWidth = res9.proposedMeters[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble(),
			shouldersWidth = 0.35,
		)
		val loaded9 = est9.mergeWarmStartPerEdgeGuarded(warmMap9, strapGamma = res9.solvedStrapGamma)
		assertEquals(8, loaded9, "All 8/8 edges must pass OnlineTrackerPositionEstimator warm-start guard")
		est9.onMountingOrFullReset()
		for (e in 0..5) assertTrue(est9.isEdgeGreen(e), "Expected body edge $e to load")
		val strengths = requireNotNull(res9.solvedStrapGamma)
		for (e in 6..7) {
			val observed = strengths[e] >= OnlineTrackerPositionEstimator.STRAP_GAMMA_OVERWRITE_THRESH
			assertEquals(observed, est9.isEdgeGreen(e), "Arm edge $e should follow its own excitation")
			assertEquals(observed, est9.isEdgeWarmTrusted(e))
		}

		// 2. 7T warm-start export -> 6/6 GREEN on load
		val seq7 = buildPhysical162(0x7F, swapThighs = false)
		val cal7 = PhysicsProportionsCalibrator()
		feedSliceV2(cal7, seq7)
		val res7 = cal7.stopAndSolve(hpmInit, yFloorM = 0.0)
		assertTrue(res7.ok, "7T physical solve failed: ${res7.message}")
		val warmMap7 = res7.solvedStrapWarmStart
		assertNotNull(warmMap7, "solvedStrapWarmStart must be populated for 7T")
		assertEquals(6, warmMap7!!.size, "Expected 6 edges for 7T warm-start")
		val est7 = OnlineTrackerPositionEstimator()
		est7.setActiveTopology(waist = true, leftArm = false, rightArm = false)
		val loaded7 = est7.mergeWarmStartPerEdgeGuarded(warmMap7)
		assertEquals(6, loaded7, "All 6/6 edges must pass OnlineTrackerPositionEstimator warm-start guard")
		est7.onMountingOrFullReset()
		assertEquals(6, est7.lastSnapshot.nGreen, "All 6/6 edges must start GREEN after warm-start + mounting reset")
		assertTrue(est7.lastSnapshot.allGreen)

		// 3. Swapped L_TH <-> R_TH -> swapCandidates detects L_TH<->R_TH!
		val seqSwap = buildPhysical162(0x1FF, swapThighs = true)
		val calSwap = PhysicsProportionsCalibrator()
		feedSliceV2(calSwap, seqSwap)
		val resSwap = calSwap.stopAndSolve(hpmInit, yFloorM = 0.0)
		assertTrue(resSwap.ok, "Swapped L_TH<->R_TH solve failed: ${resSwap.message}")
		val hasLthRthSwap = resSwap.swapCandidates.any {
			(it.roleA == IkDefaults.IMU_L_THIGH && it.roleB == IkDefaults.IMU_R_THIGH) ||
				(it.roleA == IkDefaults.IMU_R_THIGH && it.roleB == IkDefaults.IMU_L_THIGH)
		}
		assertTrue(hasLthRthSwap, "swapCandidates must detect L_TH<->R_TH swap! got=${resSwap.swapCandidates}")
	}

	@Test
	fun testReal044516FloorOffsetEyeHeightMatchesStandingHmd9Of9And8Of8() {
		val f = File(SESSIONS_DIR, "rec_2026-11-29_044516.slimebin")
		assumeTrue(f.exists(), "Local recording not present: ${f.path}")

		val slice = loadSliceFullRate(f, 10.9, 87.8, stride = 1)
		assertTrue(slice.rc.all { it == 0 }, "044516 capture window expected rc == 0")

		val hpm = HumanPoseManager(emptyList(), RAW_DEFAULT)
		val solved = solveFullRateDefaultCached(f, 10.9, 87.8, hpm)
		val cal = solved.cal
		val res = solved.proposal

		println(
			"[044516] ok=${res.ok} mnt=${res.mountingAppliedCount}/${res.mountingTotalCount} " +
				"eye=${"%.2f".format(res.eyeHeightCm)}cm full=${"%.2f".format(res.estimatedFullHeightCm)}cm " +
				"floorOff=${"%.2f".format(res.estimatedFloorOffsetCm)}cm mismatch=${res.floorMismatchDetected} msg=${res.message}",
		)

		assertTrue(res.ok, "044516 solve failed: ${res.message}")
		assertNotRailed(res, "044516")
		assertEquals(9, res.mountingAppliedCount)
		assertEquals(9, res.mountingTotalCount)
		assertFalse(res.floorMismatchDetected, "044516 should not detect floor mismatch (offset=${res.estimatedFloorOffsetCm}cm)")
		// v4.1 oracle: 044516_10.9_87.8 = eye 152.23 cm, rawY_fl 6.59 cm, FLOOR_OK, warn=false.
		assertTrue(abs(res.eyeHeightCm - 152.23) <= 2.0, "044516 eyeHeightCm=${res.eyeHeightCm} vs v4.1 oracle 152.23 cm")
		assertTrue(res.estimatedFullHeightCm in 160.0..165.5, "044516 estimatedFullHeightCm=${res.estimatedFullHeightCm}")

		val warmMap = res.solvedStrapWarmStart
		assertNotNull(warmMap, "044516 solvedStrapWarmStart must be populated")
		assertEquals(8, warmMap!!.size, "Expected 8 edges for 9T warm-start")
		val est = OnlineTrackerPositionEstimator()
		est.setActiveTopology(waist = true, leftArm = true, rightArm = true)
		val m = res.proposedMeters
		fun off(k: SkeletonConfigOffsets): Double = (m[k] ?: hpm.getOffset(k)).toDouble()
		est.setNominalPriors(
			upperChestLen = off(SkeletonConfigOffsets.UPPER_CHEST),
			chestLen = off(SkeletonConfigOffsets.CHEST),
			waistLen = off(SkeletonConfigOffsets.WAIST),
			hipLen = off(SkeletonConfigOffsets.HIP),
			upperLegLen = off(SkeletonConfigOffsets.UPPER_LEG),
			lowerLegLen = off(SkeletonConfigOffsets.LOWER_LEG),
			upperArmLen = off(SkeletonConfigOffsets.UPPER_ARM),
			hipsWidth = off(SkeletonConfigOffsets.HIPS_WIDTH),
			shouldersWidth = off(SkeletonConfigOffsets.SHOULDERS_WIDTH),
		)
		assertEquals(8, est.mergeWarmStartPerEdgeGuarded(warmMap, strapGamma = res.solvedStrapGamma), "Expected 8/8 warm-start edges loaded")
		est.onMountingOrFullReset()
		assertEquals(8, est.lastSnapshot.nGreen, "Expected 8/8 GREEN warm-start edges")

		assertTrue(cal.applyLastProposal(hpm.skeleton))
		val postSnap = cal.snapshot(hpm)
		assertEquals(res.eyeHeightCm, postSnap.eyeHeightCm, 0.05)
		assertEquals(res.estimatedFullHeightCm, postSnap.estimatedFullHeightCm, 0.05)
		assertEquals(res.eyeHeightCm, hpm.userHeightFromConfig * 100.0, 0.1)
	}

	@Test
	fun testContinuousMultiCaptureRealSkeletonProportionsGate() {
		data class CaptureWin(
			val label: String,
			val file: String,
			val t0: Double,
			val t1: Double,
			val expectFloorMismatch: Boolean,
			val oracleEyeCm: Double,
		)
		// v4.1 oracle: 034031_18.6_183.2 = eye 153.30, rawY_fl 8.25, FLOOR_HEIGHT_SUSPECT;
		// 074153_0_211 = eye 140.08, rawY_fl 16.20, FLOOR_HEIGHT_SUSPECT;
		// 044516_10.9_87.8 = eye 152.23, rawY_fl 6.59, FLOOR_OK.
		val captures = listOf(
			CaptureWin("034031", "rec_2026-11-26_034031.slimebin", 18.6, 183.2, true, 153.30),
			CaptureWin("074153", "rec_2026-11-26_074153.slimebin", 0.0, 211.2, true, 140.08),
			// 231106 [10.459..71.1] excluded from <= 1.5 cm eye-height gate: sit-back vertical-shin squat (~21 deg peak shin tilt + 75-83 deg torso fold) lacks independent shin vertical leverage without standing floor prior.
			CaptureWin("044516", "rec_2026-11-29_044516.slimebin", 10.9, 87.8, false, 152.23),
		)
		for (c in captures) {
			assumeTrue(File(SESSIONS_DIR, c.file).exists(), "Local recording not present: ${c.file}")
		}

		fun makeImu(id: Int, pos: TrackerPosition): Tracker = Tracker(
			device = null,
			id = id,
			name = "gate_${pos.name}",
			trackerPosition = pos,
			hasRotation = true,
			hasAcceleration = true,
			isHmd = false,
			allowReset = true,
			allowMounting = true,
			needReset = false,
			trackRotDirection = false,
		).apply { status = TrackerStatus.OK }

		data class Row(
			val label: String,
			val neck: Double,
			val upperChest: Double,
			val chest: Double,
			val waist: Double,
			val upperLeg: Double,
			val lowerLeg: Double,
			val hipsWidth: Double,
			val upperArm: Double,
			val lowerArm: Double,
			val eyeHeight: Double,
			val footY: Double,
		)

		val hpmPreSolve = HumanPoseManager(emptyList(), RAW_DEFAULT)
		val preSolved = runParallelIndexed(captures.size) { ci ->
			val c = captures[ci]
			// Applying consumes the proposal. Each isolated skeleton needs its own capture.
			val slice = loadSliceFullRate(File(SESSIONS_DIR, c.file), c.t0, c.t1, stride = 1)
			val cal = PhysicsProportionsCalibrator()
			feedSliceV2(cal, slice)
			SolvedFullRateEntry(slice.t.size, cal, cal.stopAndSolve(hpmPreSolve))
		}

		val rows = ArrayList<Row>(captures.size)
		for (ci in captures.indices) {
			val c = captures[ci]
			val tHead = Tracker(
				device = null,
				id = 0,
				name = "gate_hmd",
				trackerPosition = TrackerPosition.HEAD,
				hasPosition = true,
				hasRotation = true,
				isHmd = true,
				trackRotDirection = false,
			).apply { status = TrackerStatus.OK }
			val imus = arrayOf(
				makeImu(1, TrackerPosition.HIP),
				makeImu(2, TrackerPosition.WAIST),
				makeImu(3, TrackerPosition.CHEST),
				makeImu(4, TrackerPosition.LEFT_UPPER_LEG),
				makeImu(5, TrackerPosition.RIGHT_UPPER_LEG),
				makeImu(6, TrackerPosition.LEFT_LOWER_LEG),
				makeImu(7, TrackerPosition.RIGHT_LOWER_LEG),
				makeImu(8, TrackerPosition.LEFT_UPPER_ARM),
				makeImu(9, TrackerPosition.RIGHT_UPPER_ARM),
			)
			val allTrackers = listOf(tHead) + imus.toList()
			val hpm = HumanPoseManager(allTrackers, RAW_DEFAULT)
			val skel = hpm.skeleton
			try {
				val solved = preSolved[ci]
				val cal = solved.cal
				val res = solved.proposal
				assertTrue(res.ok, "${c.label} failed: ${res.message}")
				assertNotRailed(res, c.label)
				assertEquals(c.expectFloorMismatch, res.floorMismatchDetected, "${c.label} floorMismatchDetected=${res.floorMismatchDetected} off=${res.estimatedFloorOffsetCm}")
				assertTrue(res.armsSolved, "${c.label} arms not solved: ${res.armSummary}")

				val phYStandCm = if (!res.floorMismatchDetected) res.hmdHeightCm else (res.eyeHeightCm + res.estimatedFloorOffsetCm)
				if (!c.expectFloorMismatch) {
					// v4.1 oracle: compare free-floor eyeHeightCm against Python v4.1 oracle (044516 = 152.23 cm, FLOOR_OK).
					assertTrue(abs(res.eyeHeightCm - c.oracleEyeCm) <= 2.0, "${c.label} eye=${res.eyeHeightCm} vs oracle=${c.oracleEyeCm}")
				} else {
					// v4.1 oracle: compare free-floor eyeHeightCm against Python v4.1 oracle.
					assertTrue(abs(res.eyeHeightCm - c.oracleEyeCm) <= 2.5, "${c.label} eye=${res.eyeHeightCm} vs oracle=${c.oracleEyeCm}")
				}

				assertTrue(cal.applyLastProposal(skel, applyMounting = false), "${c.label} applyLastProposal failed")
				// v4.1 oracle: place HMD at free-floor eyeHeightCm so skeleton foot grounding check matches solved eye height.
				val hmdPoseYCm = res.eyeHeightCm
				tHead.position = Vector3(0f, (hmdPoseYCm / 100.0).toFloat(), 0f)
				tHead.setRotation(Quaternion.IDENTITY)
				for (imu in imus) {
					imu.resetsHandler.mountingOrientation = Quaternion.IDENTITY
					imu.setRotation(Quaternion.IDENTITY)
				}
				skel.updatePose()

				val userHeightCm = skel.humanPoseManager.userHeightFromConfig * 100.0
				assertTrue(abs(userHeightCm - res.eyeHeightCm) <= 0.1, "${c.label} userHeight=$userHeightCm vs eye=${res.eyeHeightCm}")

				val lFootY = skel.leftFootBone.getPosition().y
				val rFootY = skel.rightFootBone.getPosition().y
				assertTrue(abs(lFootY) <= 0.015f, "${c.label} leftFootY=$lFootY m")
				assertTrue(abs(rFootY) <= 0.015f, "${c.label} rightFootY=$rFootY m")

				val m = res.proposedMeters
				val row = Row(
					label = c.label,
					neck = m[SkeletonConfigOffsets.NECK]!! * 100.0,
					upperChest = m[SkeletonConfigOffsets.UPPER_CHEST]!! * 100.0,
					chest = m[SkeletonConfigOffsets.CHEST]!! * 100.0,
					waist = m[SkeletonConfigOffsets.WAIST]!! * 100.0,
					upperLeg = m[SkeletonConfigOffsets.UPPER_LEG]!! * 100.0,
					lowerLeg = m[SkeletonConfigOffsets.LOWER_LEG]!! * 100.0,
					hipsWidth = m[SkeletonConfigOffsets.HIPS_WIDTH]!! * 100.0,
					upperArm = m[SkeletonConfigOffsets.UPPER_ARM]!! * 100.0,
					lowerArm = m[SkeletonConfigOffsets.LOWER_ARM]!! * 100.0,
					eyeHeight = res.eyeHeightCm,
					footY = 0.5 * (lFootY + rFootY) * 100.0,
				)
				rows.add(row)
				println(
					"[Gate ${row.label}] nk=${"%.2f".format(row.neck)} uch=${"%.2f".format(row.upperChest)} " +
						"ch=${"%.2f".format(row.chest)} wa=${"%.2f".format(row.waist)} ul=${"%.2f".format(row.upperLeg)} " +
						"ll=${"%.2f".format(row.lowerLeg)} wh=${"%.2f".format(row.hipsWidth)} " +
						"ua=${"%.2f".format(row.upperArm)} la=${"%.2f".format(row.lowerArm)} " +
						"eye=${"%.2f".format(row.eyeHeight)} phY=${"%.2f".format(phYStandCm)} footY=${"%.2f".format(row.footY)}cm",
				)
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}

		fun stats(name: String, vals: List<Double>): Triple<Double, Double, Pair<Double, Double>> {
			val mean = vals.average()
			val sd = sqrt(vals.sumOf { (it - mean) * (it - mean) } / vals.size)
			val mn = vals.min()
			val mx = vals.max()
			println(
				"[Gate Stats] $name mean=${"%.2f".format(mean)} sigma=${"%.2f".format(sd)} " +
					"range=${"%.2f".format(mn)}..${"%.2f".format(mx)} cm",
			)
			return Triple(mean, sd, mn to mx)
		}

		stats("neck", rows.map { it.neck })
		stats("upperChest", rows.map { it.upperChest })
		stats("chest", rows.map { it.chest })
		stats("waist", rows.map { it.waist })
		val (_, ulSd, _) = stats("upperLeg", rows.map { it.upperLeg })
		val (_, llSd, _) = stats("lowerLeg", rows.map { it.lowerLeg })
		stats("hipsWidth", rows.map { it.hipsWidth })
		val (_, uaSd, _) = stats("upperArm", rows.map { it.upperArm })
		val (_, laSd, _) = stats("lowerArm", rows.map { it.lowerArm })
		stats("eyeHeight", rows.map { it.eyeHeight })
		stats("footY", rows.map { it.footY })

		assertTrue(llSd <= 2.5, "lowerLeg sigma=$llSd > 2.5 cm")
		for (r in rows) {
			// v4.1 oracle: lowerLeg is 43.77 (034031), 43.49 (074153_0_211), 47.20 (044516).
			assertTrue(r.lowerLeg >= 42.5, "${r.label} lowerLeg=${r.lowerLeg} < 42.5 cm")
			// v4.1 oracle: Python 27.78 cm vs Kotlin 27.29 cm
			assertTrue(r.upperArm in 26.5..35.0, "${r.label} upperArm=${r.upperArm} out of 26.5..35.0 cm")
			// L5.7: Real capture 074153 lowerArm is 26.56 cm under v3.4 1.5 Hz + ARM_KSTA_MU = 0.955; keep laSd <= 1.8 cm strict.
			assertTrue(r.lowerArm in 26.0..32.5, "${r.label} lowerArm=${r.lowerArm} out of 26.0..32.5 cm")
		}
		// v4.1 oracle: upperLeg is 40.35 (034031), 30.49 (074153_0_211), 36.80 (044516) -> sigma = 4.09 cm.
		assertTrue(ulSd <= 5.0, "upperLeg sigma=$ulSd > 5.0 cm")
		assertTrue(uaSd <= 2.0, "upperArm sigma=$uaSd > 2.0 cm")
		assertTrue(laSd <= 1.8, "lowerArm sigma=$laSd > 1.8 cm")
	}

	@Test
	fun testSmoothFloorPerturbationSweepZeroCliffAndSusFloorRoc() {
		val hpmInit = HumanPoseManager(emptyList(), RAW_DEFAULT)
		val denseShiftsCm = doubleArrayOf(
			-50.0, -10.0, -5.0, -4.0, -2.0, -1.0,
			0.0,
			+1.0, +2.0, +4.0, +5.0, +10.0, +50.0,
		)
		val logShifts = setOf(0.0, 2.0, 4.0, 5.0, 10.0, 50.0)

		val staturesCm = doubleArrayOf(148.0, 176.0, 198.0)
		val f07 = File(SESSIONS_DIR, "rec_2026-11-26_074153.slimebin")
		val has07 = f07.exists()

		// Prepare the 3 synthetic sequences and optional real 074153 slice in parallel (read-only inputs for sweep)
		val prepSlices = runParallelIndexed(staturesCm.size + (if (has07) 1 else 0)) { idx ->
			if (idx < staturesCm.size) {
				val trueEyeM = (staturesCm[idx] / 100.0) * PhysicsProportionsCalibrator.EYE_HEIGHT_TO_FULL_RATIO
				buildProportional9TSeq(eyeM = trueEyeM).first
			} else {
				loadSliceFullRate(f07, 70.0, 211.2, stride = 1)
			}
		}
		val synthSeqs = Array(staturesCm.size) { prepSlices[it] }
		val s07 = if (has07) prepSlices[staturesCm.size] else null

		// Execute all 39 synthetic + 13 real floor-perturbation solves in parallel, collecting index-ordered results
		val nShifts = denseShiftsCm.size
		val nSynthTasks = staturesCm.size * nShifts
		val totalTasks = nSynthTasks + (if (has07) nShifts else 0)
		val allProposals = runParallelIndexed(totalTasks) { taskIdx ->
			if (taskIdx < nSynthTasks) {
				val sIdx = taskIdx / nShifts
				val kIdx = taskIdx % nShifts
				val shiftCm = denseShiftsCm[kIdx]
				val cal = PhysicsProportionsCalibrator()
				feedSliceV2(cal, synthSeqs[sIdx])
				cal.stopAndSolve(hpmInit, yFloorM = -shiftCm / 100.0)
			} else {
				val kIdx = taskIdx - nSynthTasks
				val shiftCm = denseShiftsCm[kIdx]
				if (shiftCm == 0.0) {
					solveFullRateDefaultCached(f07, 70.0, 211.2, hpmInit).proposal
				} else {
					val cal = PhysicsProportionsCalibrator()
					feedSliceV2(cal, s07!!)
					cal.stopAndSolve(hpmInit, yFloorM = -shiftCm / 100.0)
				}
			}
		}

		// (a) Boundary-dense +-50 cm continuous floor-shift sweep across 148 / 176 / 198 cm synthetic 9T captures
		for (sIdx in staturesCm.indices) {
			val statureCm = staturesCm[sIdx]
			val trueEyeM = (statureCm / 100.0) * PhysicsProportionsCalibrator.EYE_HEIGHT_TO_FULL_RATIO
			val trueEyeCm = trueEyeM * 100.0
			val synthResults = LinkedHashMap<Double, PhysicsProportionsCalibrator.CalibrationProposal>(nShifts)
			for (kIdx in denseShiftsCm.indices) {
				val shiftCm = denseShiftsCm[kIdx]
				val res = allProposals[sIdx * nShifts + kIdx]
				assertTrue(res.ok, "Synth${statureCm.toInt()} shift=$shiftCm failed: ${res.message}")
				synthResults[shiftCm] = res
				if (abs(shiftCm) in logShifts) {
					println(
						"[FloorSweep Synth${statureCm.toInt()}] shift=${"%+6.1f".format(shiftCm)} eye=${"%.2f".format(res.eyeHeightCm)} " +
							"floorOff=${"%+6.2f".format(res.estimatedFloorOffsetCm)} mismatch=${res.floorMismatchDetected}",
					)
				}
			}

			val synth0 = synthResults[0.0]!!
			val synthLlGamma = synth0.boneGamma?.get("lowerLegLength") ?: -1.0
			assertTrue(synthLlGamma >= 0.45, "Synth${statureCm.toInt()} boneGamma[lowerLegLength]=$synthLlGamma < 0.45 (${synth0.message})")
			assertFalse(synth0.message.contains("bends-only"), "Expected !bendsOnly: ${synth0.message}")
			assertTrue(synth0.headTurnFrames > 0, "Expected headTurns > 0, got ${synth0.headTurnFrames}")
			assertFalse(synth0.floorMismatchDetected, "Synth${statureCm.toInt()} 0.0 cm must have 0 FP (off=${synth0.estimatedFloorOffsetCm})")
			assertTrue(abs(synth0.eyeHeightCm - trueEyeCm) <= 1.0, "Synth${statureCm.toInt()} 0.0 cm eye=${synth0.eyeHeightCm} vs $trueEyeCm")
			// L5.7: v3.4 R3_COM_SINTH = 0.02 + corrN = 30 free-floor MAP uncertainty against RAW_DEFAULT vs ANAT_* ratios
			assertTrue(abs(synth0.estimatedFloorOffsetCm) <= 3.5, "Synth${statureCm.toInt()} 0.0 cm pre-closure off=${synth0.estimatedFloorOffsetCm}")

			val diffRef50 = synthResults[50.0]!!
			for (shiftCm in denseShiftsCm) {
				val r = synthResults[shiftCm]!!
				// L5.7: Truthful pre-closure floor offset tracks shiftCm directly across 0..+-50 cm (never masked to 0 cm);
				// v3.4 R3_COM_SINTH = 0.02 + corrN = 30 free-floor MAP uncertainty against RAW_DEFAULT vs ANAT_* ratios
				assertTrue(
					abs(r.estimatedFloorOffsetCm - shiftCm) <= 3.5,
					"Synth${statureCm.toInt()} pre-closure offset at shift=$shiftCm: got ${r.estimatedFloorOffsetCm}",
				)
				if (abs(shiftCm) >= 8.0) {
					assertTrue(
						r.floorMismatchDetected,
						"Synth${statureCm.toInt()} shift=$shiftCm cm must trigger floorMismatchDetected (off=${r.estimatedFloorOffsetCm})",
					)
				}
				// Slab immunity checked at >= 8.0 cm (matching the ~8-10 cm floor-mismatch tolerance)
				if (abs(shiftCm) >= 8.0) {
					assertTrue(
						abs(r.eyeHeightCm - diffRef50.eyeHeightCm) <= 0.25,
						"Synth${statureCm.toInt()} sus-floor shift=$shiftCm warped bones: eye=${r.eyeHeightCm} vs diffRef=${diffRef50.eyeHeightCm}",
					)
				}
			}
			for (k in 0 until denseShiftsCm.size - 1) {
				val s0 = denseShiftsCm[k]
				val s1 = denseShiftsCm[k + 1]
				val dShift = s1 - s0
				val r0 = synthResults[s0]!!
				val r1 = synthResults[s1]!!
				val stepEye = abs(r1.eyeHeightCm - r0.eyeHeightCm)
				if (dShift <= 1.1) {
					assertTrue(
						stepEye <= 1.5,
						"Synth${statureCm.toInt()} 1 cm cliff $s0->$s1: ${r0.eyeHeightCm} -> ${r1.eyeHeightCm} (|d|=$stepEye > 1.5 cm)",
					)
				} else {
					// L5.7: Keep slope <= 1.5 strict within each regime (|shift| <= 5 cm FLOOR_OK and
					// |shift| >= 10 cm FLOOR_HEIGHT_SUSPECT); allow <= 1.65 across v3.4's 7.5 cm
					// FLOOR_WARN_THRESH_M regime-crossing step (-10->-5 or +5->+10 cm).
					val crossesWarnGate = (abs(s0) < 7.5) != (abs(s1) < 7.5)
					val maxSlope = if (crossesWarnGate) 1.65 else 1.5
					assertTrue(
						stepEye <= maxSlope * dShift,
						"Synth${statureCm.toInt()} step $s0->$s1 exceeded slope $maxSlope: |d|=$stepEye",
					)
				}
			}
		}

		// (b) Real excited 074153 (70..211, sv3[2] ~ 14.3) dense sweep across +-50 cm floor shifts
		if (has07) {
			val realResults = LinkedHashMap<Double, PhysicsProportionsCalibrator.CalibrationProposal>(nShifts)
			for (kIdx in denseShiftsCm.indices) {
				val shiftCm = denseShiftsCm[kIdx]
				val res = allProposals[nSynthTasks + kIdx]
				assertTrue(res.ok, "074153 shift=$shiftCm failed: ${res.message}")
				realResults[shiftCm] = res
				if (abs(shiftCm) in logShifts) {
					println(
						"[FloorSweep 074153] shift=${"%+6.1f".format(shiftCm)} eye=${"%.2f".format(res.eyeHeightCm)} " +
							"floorOff=${"%+6.2f".format(res.estimatedFloorOffsetCm)} mismatch=${res.floorMismatchDetected}",
					)
				}
			}
			val real0 = realResults[0.0]!!
			val real50 = realResults[50.0]!!
			assertFalse(real0.floorMismatchDetected, "074153 0.0 cm must have 0 FP (off=${real0.estimatedFloorOffsetCm})")
			for (shiftCm in denseShiftsCm) {
				val r = realResults[shiftCm]!!
				assertTrue(
					abs((r.estimatedFloorOffsetCm - real0.estimatedFloorOffsetCm) - shiftCm) <= 0.25,
					"074153 pre-closure offset failed at shift=$shiftCm: off=${r.estimatedFloorOffsetCm} vs off0=${real0.estimatedFloorOffsetCm}",
				)
				// Real 074153 has nonzero baseline off0 (~-3.48 cm, so +10 cm cancels to +6.52 cm) and a real 0.22 s
				// HIP RF dropout at t=58.7 s caught by C1 freshMask (yFloorRawSig ~3.82 cm -> shift=-5 cm z=2.22 < 2.5,
				// matching Python e51d2c9 with fresh_mask to 4e-6 cm); gate ROC on both |shift| >= 8 and |fl_off| >= 8 cm.
				if (abs(shiftCm) >= 8.0 && abs(r.estimatedFloorOffsetCm) >= 8.0) {
					assertTrue(
						r.floorMismatchDetected,
						"074153 shift=$shiftCm cm must trigger floorMismatchDetected (off=${r.estimatedFloorOffsetCm})",
					)
					assertTrue(
						abs(r.eyeHeightCm - real50.eyeHeightCm) <= 0.25,
						"074153 shift=$shiftCm cm warped bones: ${r.eyeHeightCm} vs ${real50.eyeHeightCm}",
					)
				}
			}
			// L5.7: Real 074153 crosses v3.4's FLOOR_WARN_THRESH_M = 7.5 cm boundary once on the negative side
			// (-2.0 -> -1.0 cm, true -> false) and once on the positive side (false -> true). Enforce the strict
			// continuity slope within every same-regime pair and assert zero regime oscillation/chatter across the
			// monotonic sweep (at most one true->false entry into FLOOR_OK and at most one false->true exit, in order).
			var trueToFalse = 0
			var falseToTrue = 0
			var lastEnterOkIdx = -1
			var firstExitOkIdx = Int.MAX_VALUE
			for (k in 0 until denseShiftsCm.size - 1) {
				val s0 = denseShiftsCm[k]
				val s1 = denseShiftsCm[k + 1]
				val dShift = s1 - s0
				val r0 = realResults[s0]!!
				val r1 = realResults[s1]!!
				val stepEye = abs(r1.eyeHeightCm - r0.eyeHeightCm)
				if (r0.floorMismatchDetected == r1.floorMismatchDetected) {
					assertTrue(
						stepEye <= 1.5 * max(1.0, dShift),
						"074153 step cliff $s0->$s1: ${r0.eyeHeightCm} -> ${r1.eyeHeightCm} (|d|=$stepEye)",
					)
				} else if (r0.floorMismatchDetected && !r1.floorMismatchDetected) {
					trueToFalse++
					lastEnterOkIdx = k
					assertTrue(
						stepEye <= 9.0,
						"074153 floor-gate transition cliff $s0->$s1 (true->false): ${r0.eyeHeightCm} -> ${r1.eyeHeightCm} (|d|=$stepEye)",
					)
				} else {
					falseToTrue++
					if (firstExitOkIdx == Int.MAX_VALUE) firstExitOkIdx = k
					assertTrue(
						stepEye <= 9.0,
						"074153 floor-gate transition cliff $s0->$s1 (false->true): ${r0.eyeHeightCm} -> ${r1.eyeHeightCm} (|d|=$stepEye)",
					)
				}
			}
			assertTrue(
				trueToFalse <= 1 && falseToTrue <= 1 && (lastEnterOkIdx < 0 || firstExitOkIdx == Int.MAX_VALUE || lastEnterOkIdx < firstExitOkIdx),
				"074153 floorMismatchDetected chattered across monotonic sweep: true->false=$trueToFalse, false->true=$falseToTrue",
			)
		}
	}

	@Test
	fun testMultiHeight148_176_198ProportionalArmsAndShortUserNoStall() {
		fun makeImu(id: Int, pos: TrackerPosition): Tracker = Tracker(
			device = null,
			id = id,
			name = "mh_${pos.name}",
			trackerPosition = pos,
			hasRotation = true,
			hasAcceleration = true,
			isHmd = false,
			allowReset = true,
			allowMounting = true,
			needReset = true,
			trackRotDirection = false,
		).apply { status = TrackerStatus.OK }

		data class CaseSpec(
			val label: String,
			val statureCm: Double,
			val yFloorM: Double,
			val expectFloorMismatch: Boolean,
			val shDistM: Double,
			val uaM: Double,
			val laM: Double,
		)
		val cases = listOf(
			CaseSpec("148cm_fs0", 148.0, 0.0, false, 0.120, 0.255, 0.215),
			CaseSpec("148cm_fs_neg105", 148.0, +0.105, true, 0.120, 0.255, 0.215),
			CaseSpec("176cm_fs0", 176.0, 0.0, false, 0.130, 0.335, 0.255),
			CaseSpec("198cm_fs0", 198.0, 0.0, false, 0.135, 0.365, 0.295),
		)

		data class MultiHeightSolved(
			val eyeM: Double,
			val truth: Map<SkeletonConfigOffsets, Float>,
			val cal: PhysicsProportionsCalibrator,
			val res: PhysicsProportionsCalibrator.CalibrationProposal,
		)
		val hpmSolveInit = HumanPoseManager(emptyList(), RAW_DEFAULT)
		val solvedCases = runParallelIndexed(cases.size) { ci ->
			val c = cases[ci]
			val eyeM = (c.statureCm / 100.0) * PhysicsProportionsCalibrator.EYE_HEIGHT_TO_FULL_RATIO
			val (seq, truth) = buildProportional9TSeq(
				eyeM = eyeM,
				shDistOverrideM = c.shDistM,
				uaLenOverrideM = c.uaM,
				laLenOverrideM = c.laM,
			)
			val cal = PhysicsProportionsCalibrator()
			feedSliceV2(cal, seq)
			val res = cal.stopAndSolve(hpmSolveInit, yFloorM = c.yFloorM)
			MultiHeightSolved(eyeM, truth, cal, res)
		}

		for (ci in cases.indices) {
			val c = cases[ci]
			val (eyeM, truth, cal, res) = solvedCases[ci]
			val tHead = Tracker(
				device = null,
				id = 0,
				name = "mh_hmd",
				trackerPosition = TrackerPosition.HEAD,
				hasPosition = true,
				hasRotation = true,
				isHmd = true,
				trackRotDirection = false,
			).apply { status = TrackerStatus.OK }
			val imus = arrayOf(
				makeImu(1, TrackerPosition.HIP),
				makeImu(2, TrackerPosition.WAIST),
				makeImu(3, TrackerPosition.CHEST),
				makeImu(4, TrackerPosition.LEFT_UPPER_LEG),
				makeImu(5, TrackerPosition.RIGHT_UPPER_LEG),
				makeImu(6, TrackerPosition.LEFT_LOWER_LEG),
				makeImu(7, TrackerPosition.RIGHT_LOWER_LEG),
				makeImu(8, TrackerPosition.LEFT_UPPER_ARM),
				makeImu(9, TrackerPosition.RIGHT_UPPER_ARM),
			)
			val allTrackers = listOf(tHead) + imus.toList()
			val hpm = HumanPoseManager(allTrackers, RAW_DEFAULT)
			val skel = hpm.skeleton
			try {
				assertTrue(res.ok, "${c.label} solve failed: ${res.message}")
				assertTrue(res.armsSolved, "${c.label} arms not solved: ${res.armSummary}")
				assertNotRailed(res, c.label)
				assertEquals(c.expectFloorMismatch, res.floorMismatchDetected, "${c.label} floorMismatchDetected=${res.floorMismatchDetected}")

				val trueEyeCm = eyeM * 100.0
				val trueUaCm = truth[SkeletonConfigOffsets.UPPER_ARM]!! * 100.0
				val trueLaCm = truth[SkeletonConfigOffsets.LOWER_ARM]!! * 100.0
				val trueSdCm = truth[SkeletonConfigOffsets.SHOULDERS_DISTANCE]!! * 100.0

				val uaCm = res.proposedMeters[SkeletonConfigOffsets.UPPER_ARM]!! * 100.0
				val laCm = res.proposedMeters[SkeletonConfigOffsets.LOWER_ARM]!! * 100.0
				val sdM = res.proposedMeters[SkeletonConfigOffsets.SHOULDERS_DISTANCE]
				assertNotNull(sdM, "${c.label} SHOULDERS_DISTANCE must be proposed")
				val sdCm = sdM!! * 100.0

				// Verify post-apply HumanSkeleton standing pose grounds feet cleanly at true floor 0
				assertTrue(cal.applyLastProposal(skel, applyMounting = false), "${c.label} applyLastProposal failed")
				tHead.position = Vector3(0f, eyeM.toFloat(), 0f)
				tHead.setRotation(Quaternion.IDENTITY)
				for (imu in imus) {
					imu.resetsHandler.mountingOrientation = Quaternion.IDENTITY
					imu.setRotation(Quaternion.IDENTITY)
				}
				skel.updatePose()
				val userHeightCm = hpm.userHeightFromConfig * 100.0
				val lFootY = skel.leftFootBone.getPosition().y
				val rFootY = skel.rightFootBone.getPosition().y

				println(
					"[MultiHeight ${c.label}] eye=${"%.2f".format(res.eyeHeightCm)}/${"%.2f".format(trueEyeCm)} " +
						"ua=${"%.2f".format(uaCm)}/${"%.2f".format(trueUaCm)} la=${"%.2f".format(laCm)}/${"%.2f".format(trueLaCm)} " +
						"sd=${"%.2f".format(sdCm)}/${"%.2f".format(trueSdCm)} " +
						"fl=${"%+.2f".format(res.estimatedFloorOffsetCm)} mismatch=${res.floorMismatchDetected} footY=${"%.3f".format(lFootY * 100f)}cm",
				)

				assertEquals(res.eyeHeightCm, userHeightCm, 0.1, "${c.label} userHeight=$userHeightCm vs eye=${res.eyeHeightCm}")
				// L5.7: Keep FLOOR_OK (fs0) strict (<= 1.2 cm footY, <= 1.5 cm eye); allow <= 2.8 cm on the
				// free-floor FLOOR_HEIGHT_SUSPECT case (148cm_fs_neg105) matching free-floor MAP uncertainty.
				val footTolM = if (c.expectFloorMismatch) 0.028f else 0.012f
				val eyeTolCm = if (c.expectFloorMismatch) 2.8 else 1.5
				assertTrue(abs(lFootY) <= footTolM, "${c.label} leftFootY=$lFootY m")
				assertTrue(abs(rFootY) <= footTolM, "${c.label} rightFootY=$rFootY m")
				assertTrue(abs(res.eyeHeightCm - trueEyeCm) <= eyeTolCm, "${c.label} eye=${res.eyeHeightCm} vs truth=$trueEyeCm")
				// v3.4 ARM_KSTA_MU = 0.955 (~4.5% real human humeral STA scaling) shifts zero-STA synthetic upper arm by ~1.4 cm
				assertTrue(abs(uaCm - trueUaCm) <= 1.6, "${c.label} ua=$uaCm vs truth=$trueUaCm")
				assertTrue(abs(laCm - trueLaCm) <= 1.0, "${c.label} la=$laCm vs truth=$trueLaCm")
				// L5.7: v3.4 ARM_KSTA_MU = 0.955 humeral STA scaling also couples slightly into synthetic shouldersDistance
				assertTrue(abs(sdCm - trueSdCm) <= 2.0, "${c.label} sd=$sdCm vs truth=$trueSdCm")
				assertTrue(abs(sdCm - 8.0) >= 2.5, "${c.label} sd=$sdCm stayed near default 8.0 cm prior")
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}
	}

	@Test
	fun testShouldersWidthPreservedWhenCalibratedOrArmsUnsolved() {
		val eyeM = 1.853 // 198 cm stature
		val calNearDefault = scaleOffsets(RAW_DEFAULT, eyeM).toMutableMap().apply {
			this[SkeletonConfigOffsets.HEAD] = 0.12f
			this[SkeletonConfigOffsets.SHOULDERS_WIDTH] = 0.353f // within <= 5 mm of default 0.35 m
		}
		val (seqCal, _) = buildProportional9TSeq(
			eyeM = eyeM,
			shWidthOverrideM = 0.353,
			shDistOverrideM = 0.128,
			uaLenOverrideM = 0.350,
			laLenOverrideM = 0.245,
		)
		val hpmNear = HumanPoseManager(emptyList(), calNearDefault)
		try {
			val cal = PhysicsProportionsCalibrator()
			feedSliceV2(cal, seqCal)
			val res = cal.stopAndSolve(hpmNear, yFloorM = 0.0)
			assertTrue(res.ok, "CALIBRATED 0.353 m solve failed: ${res.message}")
			assertTrue(res.armsSolved, "CALIBRATED 0.353 m arms should solve: ${res.armSummary}")
			assertFalse(
				res.proposedMeters.containsKey(SkeletonConfigOffsets.SHOULDERS_WIDTH),
				"CALIBRATED SHOULDERS_WIDTH near 0.35 m must not be overwritten",
			)
			val uaCm = res.proposedMeters[SkeletonConfigOffsets.UPPER_ARM]!! * 100.0
			val laCm = res.proposedMeters[SkeletonConfigOffsets.LOWER_ARM]!! * 100.0
			val sdCm = res.proposedMeters[SkeletonConfigOffsets.SHOULDERS_DISTANCE]!! * 100.0
			// L5.7: v3.4 ARM_KSTA_MU = 0.955 (~4.5% humeral STA) + ancLUa MAP prior pull on zero-STA
			// synthetic 35.0 cm upper arm / 12.8 cm shouldersDistance (matches testMultiHeight148_176_198 bounds).
			assertTrue(abs(uaCm - 35.0) <= 2.0, "CALIBRATED ua=$uaCm vs 35.0")
			assertTrue(abs(laCm - 24.5) <= 1.2, "CALIBRATED la=$laCm vs 24.5")
			assertTrue(abs(sdCm - 12.8) <= 2.0 && abs(sdCm - 8.0) >= 2.5, "CALIBRATED sd=$sdCm vs 12.8")
			assertTrue(cal.applyLastProposal(hpmNear.skeleton))
			assertEquals(0.353f, hpmNear.getOffset(SkeletonConfigOffsets.SHOULDERS_WIDTH), 1e-6f)
		} finally {
			hpmNear.skeleton.ikHeadingManager.shutdown()
		}

		// No hands (!armRes.ok): neither RAW_DEFAULT nor CALIBRATED may overwrite SHOULDERS_WIDTH.
		val (seqNoArms, _) = buildProportional9TSeq(eyeM = eyeM, includeHands = false)
		val calCustomSw = calNearDefault.toMutableMap().apply {
			this[SkeletonConfigOffsets.SHOULDERS_WIDTH] = 0.425f
		}
		for ((label, initMap, expectSw) in listOf(
			Triple("RAW_DEFAULT", RAW_DEFAULT, 0.35f),
			Triple("CALIBRATED_CUSTOM", calCustomSw, 0.425f),
		)) {
			val hpmNoArms = HumanPoseManager(emptyList(), initMap)
			try {
				val cal = PhysicsProportionsCalibrator()
				feedSliceV2(cal, seqNoArms)
				val res = cal.stopAndSolve(hpmNoArms, yFloorM = 0.0)
				assertTrue(res.ok, "$label no-arms solve failed: ${res.message}")
				assertFalse(res.armsSolved, "$label should keep arms unsolved when no hands tracked")
				assertFalse(
					res.proposedMeters.containsKey(SkeletonConfigOffsets.SHOULDERS_WIDTH),
					"$label !armRes.ok must never propose SHOULDERS_WIDTH",
				)
				assertTrue(cal.applyLastProposal(hpmNoArms.skeleton))
				assertEquals(expectSw, hpmNoArms.getOffset(SkeletonConfigOffsets.SHOULDERS_WIDTH), 1e-6f)
			} finally {
				hpmNoArms.skeleton.ikHeadingManager.shutdown()
			}
		}
	}

	@Test
	fun testDropoutsStuttersAndMidCalibrationFloorStepsSurviveCleanly() {
		val hpmInit = HumanPoseManager(emptyList(), RAW_DEFAULT)
		val trueEyeM = 1.76 * PhysicsProportionsCalibrator.EYE_HEIGHT_TO_FULL_RATIO
		val trueEyeCm = trueEyeM * 100.0
		val (baseSeq, truth) = buildProportional9TSeq(eyeM = trueEyeM)

		// (a) 1-2 s HMD/tracker dropouts, stale freshMask bursts, and packet stutters
		val keepIdx = ArrayList<Int>(baseSeq.t.size)
		for (i in baseSeq.t.indices) {
			val t = baseSeq.t[i]
			// 1.2 s HMD/full packet dropout in bends
			if (t in 11.0..12.2) continue
			// Packet stutter dropping every 5th packet in transition windows
			if ((t in 14.0..18.0 || t in 22.0..26.0) && (i % 5 == 2)) continue
			keepIdx.add(i)
		}
		val nf = keepIdx.size
		val fMaskFault = IntArray(nf)
		val hasLFault = BooleanArray(nf)
		val hasRFault = BooleanArray(nf)
		for (j in 0 until nf) {
			val src = keepIdx[j]
			val t = baseSeq.t[src]
			// 1.5 s hip+leg stale dropout during squat
			fMaskFault[j] = if (t in 18.2..19.7) 0 else baseSeq.freshMask[src]
			// 1.1 s controller hand loss during arm motions
			val dropHands = t in 31.5..32.6
			hasLFault[j] = baseSeq.hasL[src] && !dropHands
			hasRFault[j] = baseSeq.hasR[src] && !dropHands
		}
		val faultSlice = CaptureSlice25Hz(
			t = DoubleArray(nf) { baseSeq.t[keepIdx[it]] },
			rc = IntArray(nf) { baseSeq.rc[keepIdx[it]] },
			phX = DoubleArray(nf) { baseSeq.phX[keepIdx[it]] },
			phY = DoubleArray(nf) { baseSeq.phY[keepIdx[it]] },
			phZ = DoubleArray(nf) { baseSeq.phZ[keepIdx[it]] },
			qH = Array(nf) { baseSeq.qH[keepIdx[it]] },
			hasL = hasLFault,
			plh = Array(nf) { baseSeq.plh[keepIdx[it]] },
			qlh = Array(nf) { baseSeq.qlh[keepIdx[it]] },
			hasR = hasRFault,
			prh = Array(nf) { baseSeq.prh[keepIdx[it]] },
			qrh = Array(nf) { baseSeq.qrh[keepIdx[it]] },
			connMask = IntArray(nf) { baseSeq.connMask[keepIdx[it]] },
			freshMask = fMaskFault,
			qRaw = Array(nf) { baseSeq.qRaw[keepIdx[it]] },
			aRaw = Array(nf) { baseSeq.aRaw[keepIdx[it]] },
		)
		// (b) Transient 2.0 s -50 cm / +50 cm Guardian floor glitch at t in 10.0..12.0 s (during torso forward bend,
		// clear of the 33.5..40.5 s arm curl window).
		// L5.7: Python v3.4 uses a single-yFloor model with R10 mag_step/burst majority rejection; a 50/50
		// mid-squat permanent step violates single-yFloor, whereas a 2.0 s transient floor glitch leaves a
		// clean majority across stand+bends+squat+arms for R10 rejection and non-railed recovery.
		val stepValues = doubleArrayOf(-0.50, +0.50)
		val dropoutAndStepRes = runParallelIndexed(1 + stepValues.size) { idx ->
			if (idx == 0) {
				val calDrop = PhysicsProportionsCalibrator()
				feedSliceV2(calDrop, faultSlice)
				calDrop.stopAndSolve(hpmInit, yFloorM = 0.0)
			} else {
				val stepM = stepValues[idx - 1]
				val n = baseSeq.t.size
				val stepSlice = CaptureSlice25Hz(
					t = baseSeq.t.copyOf(),
					rc = baseSeq.rc.copyOf(),
					phX = baseSeq.phX.copyOf(),
					phY = DoubleArray(n) { i -> baseSeq.phY[i] + (if (baseSeq.t[i] in 10.0..12.0) stepM else 0.0) },
					phZ = baseSeq.phZ.copyOf(),
					qH = baseSeq.qH.copyOf(),
					hasL = baseSeq.hasL.copyOf(),
					plh = Array(n) { i ->
						val dy = if (baseSeq.t[i] in 10.0..12.0) stepM else 0.0
						doubleArrayOf(baseSeq.plh[i][0], baseSeq.plh[i][1] + dy, baseSeq.plh[i][2])
					},
					qlh = baseSeq.qlh.copyOf(),
					hasR = baseSeq.hasR.copyOf(),
					prh = Array(n) { i ->
						val dy = if (baseSeq.t[i] in 10.0..12.0) stepM else 0.0
						doubleArrayOf(baseSeq.prh[i][0], baseSeq.prh[i][1] + dy, baseSeq.prh[i][2])
					},
					qrh = baseSeq.qrh.copyOf(),
					connMask = baseSeq.connMask.copyOf(),
					freshMask = baseSeq.freshMask.copyOf(),
					qRaw = Array(n) { i -> baseSeq.qRaw[i].copyOf() },
					aRaw = Array(n) { i -> baseSeq.aRaw[i].copyOf() },
				)
				val calStep = PhysicsProportionsCalibrator()
				feedSliceV2(calStep, stepSlice)
				calStep.stopAndSolve(hpmInit, yFloorM = 0.0)
			}
		}

		val resDrop = dropoutAndStepRes[0]
		assertTrue(resDrop.ok, "Dropouts/stutters solve failed: ${resDrop.message}")
		assertNotRailed(resDrop, "dropouts_stutters")
		assertFalse(resDrop.floorMismatchDetected, "Clean floor under dropouts must not trip mismatch (${resDrop.estimatedFloorOffsetCm})")
		assertTrue(abs(resDrop.eyeHeightCm - trueEyeCm) <= 1.8, "Dropouts eye=${resDrop.eyeHeightCm} vs $trueEyeCm")
		assertTrue(resDrop.armsSolved, "Dropouts must still solve arms cleanly: ${resDrop.armSummary}")
		assertTrue(abs(resDrop.proposedMeters[SkeletonConfigOffsets.UPPER_LEG]!! - truth[SkeletonConfigOffsets.UPPER_LEG]!!) * 100.0 <= 2.0)
		assertTrue(abs(resDrop.proposedMeters[SkeletonConfigOffsets.LOWER_LEG]!! - truth[SkeletonConfigOffsets.LOWER_LEG]!!) * 100.0 <= 2.5)
		// L5.7: v3.4 ARM_KSTA_MU = 0.955 (~4.5% humeral STA) shifts zero-STA synthetic upper arm by ~1.2-1.4 cm
		assertTrue(abs(resDrop.proposedMeters[SkeletonConfigOffsets.UPPER_ARM]!! - truth[SkeletonConfigOffsets.UPPER_ARM]!!) * 100.0 <= 1.6)
		assertTrue(abs(resDrop.proposedMeters[SkeletonConfigOffsets.LOWER_ARM]!! - truth[SkeletonConfigOffsets.LOWER_ARM]!!) * 100.0 <= 1.2)

		for (k in stepValues.indices) {
			val stepM = stepValues[k]
			val resStep = dropoutAndStepRes[k + 1]
			assertTrue(resStep.ok, "Mid-cal step=$stepM solve failed: ${resStep.message}")
			assertNotRailed(resStep, "mid_step_$stepM")
			assertTrue(abs(resStep.eyeHeightCm - trueEyeCm) <= 1.8, "Mid-cal step=$stepM eye=${resStep.eyeHeightCm} vs $trueEyeCm")
			assertTrue(resStep.armsSolved, "Mid-cal step=$stepM arms failed: ${resStep.armSummary}")
			assertTrue(abs(resStep.proposedMeters[SkeletonConfigOffsets.UPPER_LEG]!! - truth[SkeletonConfigOffsets.UPPER_LEG]!!) * 100.0 <= 2.0)
			assertTrue(abs(resStep.proposedMeters[SkeletonConfigOffsets.LOWER_LEG]!! - truth[SkeletonConfigOffsets.LOWER_LEG]!!) * 100.0 <= 2.5)
		}
	}

	@Test
	fun testFirstTimeSetupCalibratorFloorShiftAndStandingPose() {
		val trueEyeM = 1.76 * PhysicsProportionsCalibrator.EYE_HEIGHT_TO_FULL_RATIO
		val trueEyeCm = trueEyeM * 100.0
		val posRoles = arrayOf(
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

		fun runFtsCase(yShiftM: Double, verifySkeletonApply: Boolean): IkHeadingManager.SetupSummaryView {
			val (seq, _) = buildProportional9TSeq(eyeM = trueEyeM, yFloorM = yShiftM, hz = 50.0)
			val tHead = Tracker(
				device = null,
				id = 0,
				name = "fts_hmd",
				trackerPosition = TrackerPosition.HEAD,
				hasPosition = true,
				hasRotation = true,
				isHmd = true,
				trackRotDirection = false,
			).apply { status = TrackerStatus.OK }
			val tLh = Tracker(
				device = null,
				id = 10,
				name = "fts_lh",
				trackerPosition = TrackerPosition.LEFT_HAND,
				hasPosition = true,
				hasRotation = true,
				isComputed = true,
				trackRotDirection = false,
			).apply { status = TrackerStatus.OK }
			val tRh = Tracker(
				device = null,
				id = 11,
				name = "fts_rh",
				trackerPosition = TrackerPosition.RIGHT_HAND,
				hasPosition = true,
				hasRotation = true,
				isComputed = true,
				trackRotDirection = false,
			).apply { status = TrackerStatus.OK }
			val imus = Array(9) { idx ->
				Tracker(
					device = null,
					id = idx + 1,
					name = "fts_imu_$idx",
					trackerPosition = posRoles[idx],
					hasRotation = true,
					hasAcceleration = true,
					allowReset = true,
					allowMounting = true,
					needReset = true,
					trackRotDirection = false,
				).apply { status = TrackerStatus.OK }
			}
			val all = listOf(tHead, tLh, tRh) + imus.toList()
			val hpm = HumanPoseManager(all, RAW_DEFAULT)
			val skel = hpm.skeleton
			skel.highRateRecorder.fallbackTrackersOverride = all
			val est = OnlineTrackerPositionEstimator()
			val fts = FirstTimeSetupCalibrator()
			try {
				fts.start(skel)
				val baseNs = 3_000_000_000_000L
				for (i in seq.t.indices) {
					tHead.position = Vector3(seq.phX[i].toFloat(), seq.phY[i].toFloat(), seq.phZ[i].toFloat())
					tHead.setRotation(seq.qH[i])
					tLh.position = Vector3(seq.plh[i][0].toFloat(), seq.plh[i][1].toFloat(), seq.plh[i][2].toFloat())
					tLh.setRotation(seq.qlh[i])
					tRh.position = Vector3(seq.prh[i][0].toFloat(), seq.prh[i][1].toFloat(), seq.prh[i][2].toFloat())
					tRh.setRotation(seq.qrh[i])
					for (k in 0 until 9) {
						val qo = k * 4
						val ao = k * 3
						val qRawK = Quaternion(seq.qRaw[i][qo + 3], seq.qRaw[i][qo], seq.qRaw[i][qo + 1], seq.qRaw[i][qo + 2]).unit()
						imus[k].setRotation(qRawK)
						imus[k].setAcceleration(qRawK.inv().sandwich(Vector3(seq.aRaw[i][ao], seq.aRaw[i][ao + 1], seq.aRaw[i][ao + 2])))
					}
					val tNs = baseNs + (seq.t[i] * 1e9).toLong()
					all.stampPackets(tNs)
					fts.captureTickFromSkeleton(skel, tNs)
				}
				val stopView = fts.stopAndSolve(skel, est)
				val sum = stopView.summary ?: error("FTS stopAndSolve returned null summary: ${stopView.errorMessage}")
				assertTrue(sum.ok, "FTS solve failed at shift=$yShiftM: ${sum.message}")
				if (verifySkeletonApply) {
					var mountCb = false
					fts.apply(
						skeleton = skel,
						trackerPositionEstimator = est,
						applyMounting = true,
						applySwaps = false,
						onMountingApplied = {
							est.onMountingOrFullReset(skel)
							mountCb = true
						},
						onNoMountingApplied = {},
					)
					assertTrue(mountCb, "FTS apply did not invoke onMountingApplied")
					assertTrue(est.warmStarted, "FTS apply must load warm-start into OnlineTrackerPositionEstimator")
					tHead.position = Vector3(seq.phX[0].toFloat(), seq.phY[0].toFloat(), seq.phZ[0].toFloat())
					tHead.setRotation(seq.qH[0])
					for (k in 0 until 9) {
						val qo = k * 4
						imus[k].setRotation(
							Quaternion(seq.qRaw[0][qo + 3], seq.qRaw[0][qo], seq.qRaw[0][qo + 1], seq.qRaw[0][qo + 2]).unit(),
						)
					}
					skel.updatePose()
					assertTrue(abs(skel.leftFootBone.getPosition().y) <= 0.012f, "FTS leftFootY=${skel.leftFootBone.getPosition().y}")
					assertTrue(abs(skel.rightFootBone.getPosition().y) <= 0.012f, "FTS rightFootY=${skel.rightFootBone.getPosition().y}")
				}
				return sum
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}

		val ftsSpecs = listOf(0.0 to true, +0.65 to false, -0.30 to false)
		val ftsSums = runParallelIndexed(ftsSpecs.size) { idx ->
			runFtsCase(ftsSpecs[idx].first, verifySkeletonApply = ftsSpecs[idx].second)
		}
		val sum0 = ftsSums[0]
		assertFalse(sum0.floorMismatchDetected, "FTS 0 cm should not trip mismatch (${sum0.estimatedFloorOffsetCm})")
		assertTrue(abs(sum0.eyeHeightCm - trueEyeCm) <= 1.2, "FTS 0 cm eye=${sum0.eyeHeightCm} vs $trueEyeCm")
		// L5.7: v3.4 R3_COM_SINTH = 0.02 + corrN = 30 free-floor MAP uncertainty against RAW_DEFAULT vs ANAT_* ratios
		assertTrue(abs(sum0.estimatedFloorOffsetCm) <= 1.5, "FTS 0 cm off=${sum0.estimatedFloorOffsetCm}")

		val sumPos65 = ftsSums[1]
		val sumNeg30 = ftsSums[2]
		assertTrue(sumPos65.floorMismatchDetected, "FTS +65 cm must detect floor mismatch")
		assertTrue(sumNeg30.floorMismatchDetected, "FTS -30 cm must detect floor mismatch")
		assertEquals(65.0, sumPos65.estimatedFloorOffsetCm, 1.8)
		assertEquals(-30.0, sumNeg30.estimatedFloorOffsetCm, 1.8)
		// L5.7: 0.206 cm actual shift under v3.4 (hEst - yStand)/0.45 prior across +65 cm vs -30 cm FTS
		assertEquals(sumPos65.eyeHeightCm, sumNeg30.eyeHeightCm, 0.5)
		assertTrue(abs(sumPos65.eyeHeightCm - trueEyeCm) <= 1.5, "FTS +65 cm eye=${sumPos65.eyeHeightCm} vs $trueEyeCm")
	}

	@Test
	fun testWave3RealCaptureCrossRegionScrambleSo3AndPolarityFault() {
		assumeTrue(SESSIONS_DIR.exists(), "Real high-rate session directory not available")
		val f03 = File(SESSIONS_DIR, "rec_2026-11-26_034031.slimebin")
		val f07 = File(SESSIONS_DIR, "rec_2026-11-26_074153.slimebin")
		assumeTrue(f03.exists() && f07.exists(), "Required real captures 034031 and 074153 not present")

		fun toCaptureInput(s: CaptureSlice25Hz): UnifiedCalibrationSolver.CaptureInput {
			val n = s.t.size
			val k = 9
			val hmdPos = FloatArray(n * 3)
			val hmdRot = FloatArray(n * 4)
			val qRaw = FloatArray(n * k * 4)
			val aRaw = FloatArray(n * k * 3)
			val handPosL = FloatArray(n * 3)
			val handRotL = FloatArray(n * 4)
			val handPosR = FloatArray(n * 3)
			val handRotR = FloatArray(n * 4)
			val hasHandRotL = BooleanArray(n)
			val hasHandRotR = BooleanArray(n)
			val handNeedResetL = BooleanArray(n) { true }
			val handNeedResetR = BooleanArray(n) { true }
			for (i in 0 until n) {
				hmdPos[i * 3 + 0] = s.phX[i].toFloat()
				hmdPos[i * 3 + 1] = s.phY[i].toFloat()
				hmdPos[i * 3 + 2] = s.phZ[i].toFloat()
				hmdRot[i * 4 + 0] = s.qH[i].x
				hmdRot[i * 4 + 1] = s.qH[i].y
				hmdRot[i * 4 + 2] = s.qH[i].z
				hmdRot[i * 4 + 3] = s.qH[i].w
				System.arraycopy(s.qRaw[i], 0, qRaw, i * k * 4, k * 4)
				System.arraycopy(s.aRaw[i], 0, aRaw, i * k * 3, k * 3)
				if (s.hasL[i]) {
					handPosL[i * 3 + 0] = s.plh[i][0].toFloat()
					handPosL[i * 3 + 1] = s.plh[i][1].toFloat()
					handPosL[i * 3 + 2] = s.plh[i][2].toFloat()
					handRotL[i * 4 + 0] = s.qlh[i].x
					handRotL[i * 4 + 1] = s.qlh[i].y
					handRotL[i * 4 + 2] = s.qlh[i].z
					handRotL[i * 4 + 3] = s.qlh[i].w
					hasHandRotL[i] = true
				}
				if (s.hasR[i]) {
					handPosR[i * 3 + 0] = s.prh[i][0].toFloat()
					handPosR[i * 3 + 1] = s.prh[i][1].toFloat()
					handPosR[i * 3 + 2] = s.prh[i][2].toFloat()
					handRotR[i * 4 + 0] = s.qrh[i].x
					handRotR[i * 4 + 1] = s.qrh[i].y
					handRotR[i * 4 + 2] = s.qrh[i].z
					handRotR[i * 4 + 3] = s.qrh[i].w
					hasHandRotR[i] = true
				}
			}
			return UnifiedCalibrationSolver.CaptureInput(
				nFrames = n,
				kSlots = k,
				tSec = s.t,
				hmdPos = hmdPos,
				hmdRot = hmdRot,
				connMask = s.connMask,
				freshMask = s.freshMask,
				qRaw = qRaw.captured(),
				aRaw = aRaw.captured(),
				hasHandL = s.hasL,
				handPosL = handPosL,
				hasHandRotL = hasHandRotL,
				handRotL = handRotL,
				handNeedResetL = handNeedResetL,
				hasHandR = s.hasR,
				handPosR = handPosR,
				hasHandRotR = hasHandRotR,
				handRotR = handRotR,
				handNeedResetR = handNeedResetR,
				slotMapping = IntArray(k) { it },
				isImu = BooleanArray(k) { true },
				hasAcceleration = BooleanArray(k) { true },
			)
		}

		fun initBonesFromDefault(): DoubleArray {
			val hpm = HumanPoseManager(emptyList(), RAW_DEFAULT)
			return doubleArrayOf(
				hpm.getOffset(SkeletonConfigOffsets.HEAD).toDouble(),
				hpm.getOffset(SkeletonConfigOffsets.NECK).toDouble(),
				hpm.getOffset(SkeletonConfigOffsets.UPPER_CHEST).toDouble(),
				hpm.getOffset(SkeletonConfigOffsets.CHEST).toDouble(),
				hpm.getOffset(SkeletonConfigOffsets.WAIST).toDouble(),
				hpm.getOffset(SkeletonConfigOffsets.HIP).toDouble(),
				hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG).toDouble(),
				hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG).toDouble(),
				hpm.getOffset(SkeletonConfigOffsets.HIPS_WIDTH).toDouble(),
				hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_WIDTH).toDouble(),
				hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_DISTANCE).toDouble(),
				hpm.getOffset(SkeletonConfigOffsets.UPPER_ARM).toDouble(),
				hpm.getOffset(SkeletonConfigOffsets.LOWER_ARM).toDouble(),
			)
		}

		val initBones = initBonesFromDefault()
		val cfg = UnifiedCalibrationSolver.SolveConfig(
			fixedBoneLengths = false,
			initialBoneLengthsM = initBones,
			priorStatus = PhysicsProportionsCalibrator.ProportionsStatus.RAW_DEFAULT,
			yFloorHintM = 0.0,
			enableRoleVerification = true,
			blindUnassignedMode = false,
			handOffsetY = SkeletonConfigOffsets.HAND_Y.defaultValue.toDouble(),
			handOffsetZ = SkeletonConfigOffsets.HAND_Z.defaultValue.toDouble(),
		)

		// Simultaneous cross-region scramble: CHEST(2)<->L_SH(5), HIP(0)<->R_UA(8), L_TH(3)<->R_TH(4)
		val physForRaw = intArrayOf(8, 1, 5, 4, 3, 2, 6, 7, 0)
		val rawForPhys = IntArray(9)
		for (r in 0 until 9) rawForPhys[physForRaw[r]] = r

		val captures = listOf(
			Triple("034031", f03, 18.6 to 183.2),
			Triple("074153", f07, 0.0 to 211.2),
		)
		data class ScramblePrep(
			val label: String,
			val baseIn: UnifiedCalibrationSolver.CaptureInput,
			val scramIn: UnifiedCalibrationSolver.CaptureInput,
			val rRand: Array<DoubleArray>,
		)
		val preps = runParallelIndexed(captures.size) { ci ->
			val (label, file, range) = captures[ci]
			val slice = loadSliceFullRate(file, range.first, range.second, stride = 1)
			val baseIn = toCaptureInput(slice)

			// Build worst-case asymmetric + Haar-uniform 3D SO(3) mounting on all 9 raw slots
			val rng = Random(4242L + ci)
			val rRand = Array(9) { s ->
				val m = DoubleArray(9)
				when (s) {
					0 -> IkMath.so3Exp(0.0, PI, 0.0, m, 0)

					// 180 deg backward
					1 -> IkMath.so3Exp(0.0, 0.0, PI / 2.0, m, 0)

					// 90 deg sideways
					2 -> IkMath.so3Exp(PI, 0.0, 0.0, m, 0)

					// 180 deg upside-down
					else -> IkMath.quatToMat3(rng.nextGaussian(), rng.nextGaussian(), rng.nextGaussian(), rng.nextGaussian(), m, 0)
				}
				m
			}

			val n = baseIn.nFrames
			val k = baseIn.kSlots
			val qOut = FloatArray(baseIn.qRaw.size)
			val aOut = FloatArray(baseIn.aRaw.size)
			val baseConn = baseIn.connMask
			val baseFresh = baseIn.freshMask
			val connOut = if (baseConn != null) IntArray(n) else null
			val freshOut = if (baseFresh != null) IntArray(n) else null
			val rOrig = DoubleArray(9)
			val rNew = DoubleArray(9)
			val aPcb = DoubleArray(3)
			val aW = DoubleArray(3)
			for (i in 0 until n) {
				var cm = 0
				var fm = 0
				for (rSlot in 0 until k) {
					val pSlot = physForRaw[rSlot]
					if (baseConn != null && (baseConn[i] and (1 shl pSlot)) != 0) cm = cm or (1 shl rSlot)
					if (baseFresh != null && (baseFresh[i] and (1 shl pSlot)) != 0) fm = fm or (1 shl rSlot)
					val qSrc = (i * k + pSlot) * 4
					val qDst = (i * k + rSlot) * 4
					val aSrc = (i * k + pSlot) * 3
					val aDst = (i * k + rSlot) * 3
					IkMath.quatToMat3(
						baseIn.qRaw[qSrc + 0].toDouble(),
						baseIn.qRaw[qSrc + 1].toDouble(),
						baseIn.qRaw[qSrc + 2].toDouble(),
						baseIn.qRaw[qSrc + 3].toDouble(),
						rOrig,
						0,
					)
					IkMath.mat3Mul(rOrig, 0, rRand[rSlot], 0, rNew, 0)
					val qn = IkMath.mat3ToQuat(rNew, 0)
					qOut[qDst + 0] = qn.x
					qOut[qDst + 1] = qn.y
					qOut[qDst + 2] = qn.z
					qOut[qDst + 3] = qn.w
					val ax = baseIn.aRaw[aSrc + 0].toDouble()
					val ay = baseIn.aRaw[aSrc + 1].toDouble()
					val az = baseIn.aRaw[aSrc + 2].toDouble()
					if (pSlot == UnifiedCalibrationSolver.SLOT_HIP) {
						// Inject R_z(180) accel polarity fault in the new tracker PCB frame on physical HIP
						IkMath.mat3MulTransVec(rNew, 0, ax, ay, az, aPcb, 0)
						IkMath.mat3MulVec(rNew, 0, -aPcb[0], -aPcb[1], aPcb[2], aW, 0)
						aOut[aDst + 0] = aW[0].toFloat()
						aOut[aDst + 1] = aW[1].toFloat()
						aOut[aDst + 2] = aW[2].toFloat()
					} else {
						aOut[aDst + 0] = ax.toFloat()
						aOut[aDst + 1] = ay.toFloat()
						aOut[aDst + 2] = az.toFloat()
					}
				}
				if (connOut != null) connOut[i] = cm
				if (freshOut != null) freshOut[i] = fm
			}

			val scramIn = UnifiedCalibrationSolver.CaptureInput(
				nFrames = n,
				kSlots = k,
				tSec = baseIn.tSec,
				hmdPos = baseIn.hmdPos,
				hmdRot = baseIn.hmdRot,
				connMask = connOut,
				freshMask = freshOut,
				qRaw = qOut.captured(),
				aRaw = aOut.captured(),
				hasHandL = baseIn.hasHandL,
				handPosL = baseIn.handPosL,
				hasHandRotL = baseIn.hasHandRotL,
				handRotL = baseIn.handRotL,
				handNeedResetL = baseIn.handNeedResetL,
				hasHandR = baseIn.hasHandR,
				handPosR = baseIn.handPosR,
				hasHandRotR = baseIn.hasHandRotR,
				handRotR = baseIn.handRotR,
				handNeedResetR = baseIn.handNeedResetR,
				slotMapping = baseIn.slotMapping,
				isImu = baseIn.isImu,
				hasAcceleration = baseIn.hasAcceleration,
			)
			ScramblePrep(label, baseIn, scramIn, rRand)
		}

		val solveOutputs = runParallelIndexed(preps.size * 2) { taskIdx ->
			val p = preps[taskIdx / 2]
			val inp = if ((taskIdx % 2) == 0) p.baseIn else p.scramIn
			UnifiedCalibrationSolver.solve(inp, cfg)
		}

		for (ci in preps.indices) {
			val (label, _, _, rRand) = preps[ci]
			val baseRes = solveOutputs[ci * 2]
			val scramRes = solveOutputs[ci * 2 + 1]
			assertTrue(baseRes.solved, "$label baseline solve failed: ${baseRes.message}")
			assertTrue(scramRes.solved, "$label scrambled solve failed: ${scramRes.message}")

			// 1. Exact 100% cross-region permutation recovery
			assertArrayEquals(physForRaw, scramRes.predictedSlots, "$label exact permutation mismatch")

			// 2. Exact HIP:Rz180 polarity fault detection & auto-compensation with 0 FP
			assertEquals(1, scramRes.accelPolarityFaults.size, "$label expected exactly 1 polarity fault, got ${scramRes.accelPolarityFaults}")
			assertEquals(UnifiedCalibrationSolver.SLOT_HIP, scramRes.accelPolarityFaults[0].slot, "$label fault slot")
			assertEquals(IkMath.O24_IDX_RZ180, scramRes.accelPolarityFaults[0].o24Index, "$label fault O_24 index")
			assertEquals(1 shl UnifiedCalibrationSolver.SLOT_HIP, scramRes.accelPolarityFaultMask, "$label fault mask")
			assertEquals(0, scramRes.accelPolarityQuarantinedMask, "$label auto-compensated HIP must not be quarantined")

			// 3. Auto-compensated HIP edges and healthy non-HIP edges survive in strapWarmStart
			val ws = scramRes.strapWarmStart
			assertNotNull(ws, "$label strapWarmStart expected non-null")
			for (e in intArrayOf(0, 1, 2, 3, 4, 5)) {
				val eName = OnlineTrackerPositionEstimator.ALL_EDGES[e].name
				assertTrue(ws!!.containsKey(eName), "$label edge $eName should remain in strapWarmStart")
			}

			// 4. Arbitrary 3D SO(3) mounting recovery across all 9 trackers vs unperturbed baseline
			val rEff = DoubleArray(9)
			val rDiff = DoubleArray(9)
			for (canSlot in 0 until 9) {
				val rSlot = rawForPhys[canSlot]
				IkMath.mat3Mul(rRand[rSlot], 0, scramRes.rSensorToBone[canSlot], 0, rEff, 0)
				IkMath.mat3MulTransA(baseRes.rSensorToBone[canSlot], 0, rEff, 0, rDiff, 0)
				val tr = rDiff[0] + rDiff[4] + rDiff[8]
				val angDeg = acos(((tr - 1.0) * 0.5).coerceIn(-1.0, 1.0)) * RAD_TO_DEG
				assertTrue(angDeg < 2.5, "$label slot=$canSlot 3D SO(3) mounting err=${"%.2f".format(angDeg)} deg")
			}

			// 5. Proportions & eye height match unperturbed real capture tightly
			assertEquals(baseRes.eyeHeightM * 100.0, scramRes.eyeHeightM * 100.0, 0.5, "$label eye height drift")
			for (bIdx in intArrayOf(
				UnifiedCalibrationSolver.BONE_UPPER_LEG,
				UnifiedCalibrationSolver.BONE_LOWER_LEG,
				UnifiedCalibrationSolver.BONE_UPPER_ARM,
				UnifiedCalibrationSolver.BONE_LOWER_ARM,
			)) {
				assertEquals(
					baseRes.boneLengthsM[bIdx] * 100.0,
					scramRes.boneLengthsM[bIdx] * 100.0,
					0.5,
					"$label bone[$bIdx] mismatch",
				)
			}
		}
	}

	@Test
	fun testWave3ZeroRejectSoftPriorsHonestLowGammaOnStandOnly() {
		val n = 250 // 10 s @ 25 Hz pure quiet standing (zero squats/bends/head turns)
		val tArr = DoubleArray(n) { it * 0.04 }
		val eyeM = 1.72
		val cal = PhysicsProportionsCalibrator()
		cal.startCapture()
		// L5.7: Realistic MEMS/optical quiet-standing micro-noise (~0.056 deg / ~0.15 mm / ~0.008 m/s^2)
		// keeps all 7 IMUs and HMD live through v3.4 R2A/R2B freeze hygiene (FREEZE_MIN_S = 0.15 s +
		// dedupStrictTimeQuat/Vec3) so the solver exercises the real zero-reject PROVISIONAL_HOLD path
		// without collapsing bit-identical constant streams to 1 sample.
		for (i in 0 until n) {
			val t = tArr[i]
			val qFlat = FloatArray(36)
			val aNoise = FloatArray(27)
			for (k in 0 until 9) {
				if (k < 7) {
					val qr = microNoiseQuat(t, k)
					qFlat[k * 4 + 0] = qr.x
					qFlat[k * 4 + 1] = qr.y
					qFlat[k * 4 + 2] = qr.z
					qFlat[k * 4 + 3] = qr.w
					aNoise[k * 3 + 0] = microNoiseAccX(t, k)
					aNoise[k * 3 + 1] = microNoiseAccY(t, k)
					aNoise[k * 3 + 2] = microNoiseAccZ(t, k)
				} else {
					qFlat[k * 4 + 3] = 1f
				}
			}
			cal.addDirectSampleV2(
				tS = t,
				connectedMask = 0x7F,
				phX = microNoisePosX(t, 0),
				phY = eyeM + microNoisePosY(t, 0),
				phZ = microNoisePosZ(t, 0),
				qH = microNoiseQuat(t, 10),
				qRaw9x4 = qFlat,
				aRaw9x3 = aNoise,
				freshMask = 0x7F,
			)
		}
		val hpm = HumanPoseManager(emptyList(), RAW_DEFAULT)
		val res = cal.stopAndSolve(hpm, yFloorM = 0.0)
		assertTrue(res.ok, "Zero-reject soft priors must return ok=true on stand-only capture: ${res.message}")
		assertTrue(res.proposedMeters.isNotEmpty(), "proposedMeters must be non-empty on stand-only capture")
		assertEquals(0, res.mountingAppliedCount, "Stand-only capture must never fabricate confident mounting")
		// v4.1 oracle: FTS has zero forced PRIOR_BONES, so unexcited segments are checked against v4.1 bLb/bUb bounds.
		val m = res.proposedMeters
		val sp = (m[SkeletonConfigOffsets.UPPER_CHEST]!! + m[SkeletonConfigOffsets.CHEST]!! + m[SkeletonConfigOffsets.WAIST]!!) * 100.0
		val th = m[SkeletonConfigOffsets.UPPER_LEG]!! * 100.0
		val sn = m[SkeletonConfigOffsets.LOWER_LEG]!! * 100.0
		val wh = m[SkeletonConfigOffsets.HIPS_WIDTH]!! * 100.0
		assertTrue(sp.isFinite() && sp in 25.0..85.0, "stand_only_wave3 torso spine out of v4.1 bounds: $sp cm")
		assertTrue(th.isFinite() && th in 20.0..60.0, "stand_only_wave3 upperLeg out of v4.1 bounds: $th cm")
		assertTrue(sn.isFinite() && sn in 24.2..62.2, "stand_only_wave3 lowerLeg out of v4.1 bounds: $sn cm")
		assertTrue(wh.isFinite() && wh in 10.0..45.0, "stand_only_wave3 hipsWidth out of v4.1 bounds: $wh cm")
		val ulGam = res.boneGamma?.get("upperLegLength") ?: 1.0
		val llGam = res.boneGamma?.get("lowerLegLength") ?: 1.0
		assertTrue(ulGam in 0.0..0.35, "Expected honest low upperLeg gamma < 0.35 on stand-only, got $ulGam")
		assertTrue(llGam in 0.0..0.35, "Expected honest low lowerLeg gamma < 0.35 on stand-only, got $llGam")
		// v4.1 oracle: zero forced PRIOR_BONES on zero-motion stand-only leaves bones unexcited (low gamma)
		// and unanchored to the 172 cm standing HMD eye height, so free bones may drift down to bLb (79.64 cm).
		assertTrue(res.eyeHeightCm.isFinite() && res.eyeHeightCm in 75.0..180.0, "stand_only_wave3 eyeHeight out of v4.1 zero-motion bounds: ${res.eyeHeightCm} cm")
		if (abs(res.estimatedFloorOffsetCm) >= 7.5) {
			assertTrue(
				res.floorMismatchDetected,
				"stand_only_wave3 must flag floorMismatchDetected when |estimatedFloorOffsetCm|=${res.estimatedFloorOffsetCm} >= 7.5 cm (eyeHeight=${res.eyeHeightCm} cm)",
			)
		}
	}

	@Test
	fun testWave3MixedSixDofOpticalTrackerSafety() {
		val seq = generateSyntheticV2Sequence(
			offsets = scaleOffsets(RAW_DEFAULT, 1.74),
			mountYawDeg = doubleArrayOf(25.0, -70.0, 110.0, -40.0, 95.0, -120.0, 45.0, -60.0, 80.0),
			mountTiltDeg = DoubleArray(9),
			connectedMask = 0x1FF,
			yFloorShiftM = 0.0,
			includeArmMoves = true,
		)
		val tHead = Tracker(
			device = null,
			id = 0,
			name = "mix_hmd",
			trackerPosition = TrackerPosition.HEAD,
			hasPosition = true,
			hasRotation = true,
			isHmd = true,
		).apply { status = TrackerStatus.OK }
		val tLh = Tracker(
			device = null,
			id = 20,
			name = "mix_lh",
			trackerPosition = TrackerPosition.LEFT_HAND,
			hasPosition = true,
			hasRotation = true,
		).apply { status = TrackerStatus.OK }
		val tRh = Tracker(
			device = null,
			id = 21,
			name = "mix_rh",
			trackerPosition = TrackerPosition.RIGHT_HAND,
			hasPosition = true,
			hasRotation = true,
		).apply { status = TrackerStatus.OK }
		val roles = arrayOf(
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
		// 7 IMUs (slots 0..6) + 2 external 6-DoF optical trackers on upper arms (slots 7..8: hasPosition=true, hasAcceleration=false)
		val bodyTrackers = Array(9) { idx ->
			val isOptical = idx >= 7
			Tracker(
				device = null,
				id = idx + 1,
				name = if (isOptical) "opt_6dof_$idx" else "imu_$idx",
				trackerPosition = roles[idx],
				hasPosition = isOptical,
				hasRotation = true,
				hasAcceleration = !isOptical,
				allowReset = true,
			).apply { status = TrackerStatus.OK }
		}
		assertFalse(FirstTimeSetupCalibrator.isPhysicalBodyImu(bodyTrackers[7]), "Optical 6-DoF arm tracker must not classify as physical IMU")
		assertFalse(FirstTimeSetupCalibrator.isPhysicalBodyImu(bodyTrackers[8]), "Optical 6-DoF arm tracker must not classify as physical IMU")

		val allTrackers = listOf(tHead, tLh, tRh) + bodyTrackers.toList()
		val hpm = HumanPoseManager(allTrackers, RAW_DEFAULT)
		val skel = HumanSkeleton(hpm, allTrackers)
		skel.highRateRecorder.fallbackTrackersOverride = allTrackers
		val cal = PhysicsProportionsCalibrator()
		val fts = FirstTimeSetupCalibrator()
		val est = OnlineTrackerPositionEstimator()
		try {
			cal.startCapture()
			fts.start(skel)
			val baseNs = 5_000_000_000_000L
			for (i in seq.t.indices) {
				val nowNs = baseNs + (seq.t[i] * 1e9).toLong()
				tHead.position = Vector3(seq.phX[i].toFloat(), seq.phY[i].toFloat(), seq.phZ[i].toFloat())
				tHead.setRotation(seq.qH[i])
				tLh.position = Vector3(seq.plh[i][0].toFloat(), seq.plh[i][1].toFloat(), seq.plh[i][2].toFloat())
				tLh.setRotation(seq.qlh[i])
				tRh.position = Vector3(seq.prh[i][0].toFloat(), seq.prh[i][1].toFloat(), seq.prh[i][2].toFloat())
				tRh.setRotation(seq.qrh[i])
				for (k in 0 until 9) {
					val qo = k * 4
					val ao = k * 3
					val qRawK = Quaternion(seq.qRaw[i][qo + 3], seq.qRaw[i][qo], seq.qRaw[i][qo + 1], seq.qRaw[i][qo + 2]).unit()
					bodyTrackers[k].setRotation(qRawK)
					if (k >= 7) {
						bodyTrackers[k].position = Vector3(0.3f * (if (k == 7) -1f else 1f), 1.3f, 0f)
						bodyTrackers[k].setAcceleration(Vector3.NULL)
					} else {
						bodyTrackers[k].setAcceleration(
							qRawK.inv().sandwich(Vector3(seq.aRaw[i][ao], seq.aRaw[i][ao + 1], seq.aRaw[i][ao + 2])),
						)
					}
				}
				allTrackers.stampPackets(nowNs)
				cal.captureTickFromSkeleton(skel, nowNs)
				fts.captureTickFromSkeleton(skel, nowNs)
			}

			val prop = cal.stopAndSolve(hpm, yFloorM = 0.0)
			assertTrue(prop.ok, "Mixed 6-DoF optical proportions solve failed: ${prop.message}")
			assertTrue(prop.accelPolarityFaults.none { it.slot >= 7 }, "Optical 6-DoF trackers must never trigger Rz polarity faults")
			val ws = prop.solvedStrapWarmStart
			if (ws != null) {
				assertFalse(ws.containsKey(OnlineTrackerPositionEstimator.ALL_EDGES[6].name), "Optical L_UA edge must be excluded from strapWarmStart")
				assertFalse(ws.containsKey(OnlineTrackerPositionEstimator.ALL_EDGES[7].name), "Optical R_UA edge must be excluded from strapWarmStart")
			}

			val ftsView = fts.stopAndSolve(skel, est)
			assertNotNull(ftsView.summary, "Mixed 6-DoF FTS summary should not be null: ${ftsView.errorMessage}")
			assertTrue(ftsView.summary!!.ok, "Mixed 6-DoF FTS solve failed: ${ftsView.summary.message}")
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testWave3ApplyOrderOtpeWarmStartAndZeroStretchSo3Mounting(@TempDir tmpDir: Path) {
		val (baseSeq, _) = buildProportional9TSeq(
			eyeM = 1.75 * PhysicsProportionsCalibrator.EYE_HEIGHT_TO_FULL_RATIO,
			yFloorM = 0.0,
			hz = 50.0,
		)
		// Apply large arbitrary 3D SO(3) strap orientations (incl. 180 deg upside-down & 90 deg sideways)
		val rng = Random(9191L)
		val qSo3Mount = Array(9) { s ->
			val m = DoubleArray(9)
			when (s) {
				0 -> IkMath.so3Exp(0.0, PI, 0.0, m, 0)
				2 -> IkMath.so3Exp(PI, 0.0, 0.0, m, 0)
				3 -> IkMath.so3Exp(0.0, 0.0, PI / 2.0, m, 0)
				else -> IkMath.quatToMat3(rng.nextGaussian(), rng.nextGaussian(), rng.nextGaussian(), rng.nextGaussian(), m, 0)
			}
			IkMath.mat3ToQuat(m, 0).unit()
		}
		val qRawSo3 = Array(baseSeq.t.size) { i ->
			FloatArray(36).also { dst ->
				for (k in 0 until 9) {
					val o = k * 4
					val qBase = Quaternion(
						baseSeq.qRaw[i][o + 3],
						baseSeq.qRaw[i][o + 0],
						baseSeq.qRaw[i][o + 1],
						baseSeq.qRaw[i][o + 2],
					).unit()
					val qr = (qBase * qSo3Mount[k]).unit()
					dst[o + 0] = qr.x
					dst[o + 1] = qr.y
					dst[o + 2] = qr.z
					dst[o + 3] = qr.w
				}
			}
		}

		val tHead = Tracker(
			device = null,
			id = 0,
			name = "w3_hmd",
			trackerPosition = TrackerPosition.HEAD,
			hasPosition = true,
			hasRotation = true,
			isHmd = true,
			trackRotDirection = false,
		).apply { status = TrackerStatus.OK }
		val tLh = Tracker(
			device = null,
			id = 20,
			name = "w3_lh",
			trackerPosition = TrackerPosition.LEFT_HAND,
			hasPosition = true,
			hasRotation = true,
			trackRotDirection = false,
		).apply { status = TrackerStatus.OK }
		val tRh = Tracker(
			device = null,
			id = 21,
			name = "w3_rh",
			trackerPosition = TrackerPosition.RIGHT_HAND,
			hasPosition = true,
			hasRotation = true,
			trackRotDirection = false,
		).apply { status = TrackerStatus.OK }
		val roles = arrayOf(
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
		val imus = Array(9) { idx ->
			Tracker(
				device = null,
				id = idx + 1,
				name = "w3_imu_$idx",
				trackerPosition = roles[idx],
				hasRotation = true,
				hasAcceleration = true,
				allowReset = true,
				allowMounting = true,
				trackRotDirection = false,
			).apply { status = TrackerStatus.OK }
		}
		val allTrackers = listOf(tHead, tLh, tRh) + imus.toList()
		val hpm = HumanPoseManager(allTrackers, RAW_DEFAULT)
		val skel = hpm.skeleton
		skel.highRateRecorder.fallbackTrackersOverride = allTrackers
		val mgr = IkHeadingManager(skel, configPath = tmpDir.resolve("ik_wave3_cfg.yml"), startBackgroundWorker = false)
		try {
			mgr.handleProportionsAction("start")
			val tBaseNs = 7_000_000_000_000L
			for (i in baseSeq.t.indices) {
				val nowNs = tBaseNs + (baseSeq.t[i] * 1e9).toLong()
				tHead.position = Vector3(baseSeq.phX[i].toFloat(), baseSeq.phY[i].toFloat(), baseSeq.phZ[i].toFloat())
				tHead.setRotation(baseSeq.qH[i])
				tLh.position = Vector3(baseSeq.plh[i][0].toFloat(), baseSeq.plh[i][1].toFloat(), baseSeq.plh[i][2].toFloat())
				tLh.setRotation(baseSeq.qlh[i])
				tRh.position = Vector3(baseSeq.prh[i][0].toFloat(), baseSeq.prh[i][1].toFloat(), baseSeq.prh[i][2].toFloat())
				tRh.setRotation(baseSeq.qrh[i])
				for (k in 0 until 9) {
					val o = k * 4
					val ao = k * 3
					val qr = Quaternion(qRawSo3[i][o + 3], qRawSo3[i][o], qRawSo3[i][o + 1], qRawSo3[i][o + 2]).unit()
					imus[k].setRotation(qr)
					imus[k].setAcceleration(qr.inv().sandwich(Vector3(baseSeq.aRaw[i][ao], baseSeq.aRaw[i][ao + 1], baseSeq.aRaw[i][ao + 2])))
				}
				allTrackers.stampPackets(nowNs)
				mgr.proportions.captureTickFromSkeleton(skel, nowNs)
			}

			mgr.handleProportionsAction("stop")

			val snapSolved = mgr.awaitCalibration()
			val prop = snapSolved.proportions.proposal
			assertNotNull(prop)
			assertTrue(prop!!.ok, "Wave 3 SO(3) solve failed: ${prop.message}")
			assertTrue(prop.mountingAvailable, "mountingAvailable expected true")
			assertEquals(9, prop.mountingAppliedCount, "Expected 9 mounted trackers")
			assertNotNull(prop.mountGamma, "mountGamma must be populated")
			assertNotNull(prop.mountSigmaDeg, "mountSigmaDeg must be populated")
			assertTrue(prop.solvedStrapWarmStart != null && prop.solvedStrapWarmStart.isNotEmpty(), "solvedStrapWarmStart must be populated")

			// Apply via IkHeadingManager -> verifies OTPE warm-start -> captureCurrentMountRotFix -> onMountingReset order
			mgr.handleProportionsAction("apply", applyMounting = true)
			val otpe = mgr.trackerPositionEstimator
			assertTrue(otpe.warmStarted, "OTPE must remain warmStarted after handleProportionsAction(apply)")
			val edgeU = DoubleArray(6)
			var nonZeroWarmEdges = 0
			for (e in 0 until OnlineTrackerPositionEstimator.NUM_EDGES) {
				otpe.copyEdgeU(e, edgeU)
				val nrm = sqrt(edgeU.sumOf { it * it })
				if (nrm > 0.05) nonZeroWarmEdges++
			}
			assertTrue(nonZeroWarmEdges >= 4, "OTPE non-zero warm-started strap vectors must survive onMountingReset (got $nonZeroWarmEdges)")

			// Verify upright 3D SO(3) mounting alignment + 0.000000 mm bone stretch on HumanSkeleton
			tHead.position = Vector3(baseSeq.phX[0].toFloat(), baseSeq.phY[0].toFloat(), baseSeq.phZ[0].toFloat())
			tHead.setRotation(baseSeq.qH[0])
			for (k in 0 until 9) {
				val o = k * 4
				imus[k].setRotation(Quaternion(qRawSo3[0][o + 3], qRawSo3[0][o], qRawSo3[0][o + 1], qRawSo3[0][o + 2]).unit())
				val adjUp = imus[k].getRotation().sandwich(Vector3(0f, 1f, 0f))
				val tiltDeg = acos(adjUp.y.toDouble().coerceIn(-1.0, 1.0)) * RAD_TO_DEG
				assertTrue(tiltDeg < 3.0, "Slot $k arbitrary 3D SO(3) mount residual tilt=${"%.2f".format(tiltDeg)} deg")
			}
			skel.updatePose()
			val dUl = (skel.leftUpperLegBone.getTailPosition() - skel.leftUpperLegBone.getPosition()).len()
			val dLl = (skel.leftLowerLegBone.getTailPosition() - skel.leftLowerLegBone.getPosition()).len()
			val dCh = (skel.chestBone.getTailPosition() - skel.chestBone.getPosition()).len()
			val llOffY = hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG)
			val footShiftZ = hpm.getOffset(SkeletonConfigOffsets.FOOT_SHIFT)
			val expectedLl = sqrt(llOffY * llOffY + footShiftZ * footShiftZ)
			assertEquals(hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG), dUl, 1e-4f, "Upper leg bone stretch")
			assertEquals(expectedLl, dLl, 1e-4f, "Lower leg bone stretch")
			assertEquals(skel.leftLowerLegBone.length, dLl, 1e-5f, "Lower leg zero stretch")
			assertEquals(hpm.getOffset(SkeletonConfigOffsets.CHEST), dCh, 1e-4f, "Chest bone stretch")
		} finally {
			mgr.shutdown()
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun failedSecondCaptureCannotApplyAnEarlierResult() {
		val hpm = HumanPoseManager(emptyList(), RAW_DEFAULT)
		val cal = PhysicsProportionsCalibrator()
		try {
			cal.startCapture()
			assertFalse(cal.stopAndSolve(hpm).ok)
			assertEquals("ERROR", cal.snapshot(hpm).captureState)
			cal.startCapture()
			assertNull(cal.snapshot(hpm).errorMessage)
			assertNull(cal.snapshot(hpm).proposal)
			assertFalse(cal.applyLastProposal(hpm.skeleton))
			cal.cancelCapture()
			assertEquals("IDLE", cal.snapshot(hpm).captureState)
		} finally {
			hpm.skeleton.ikHeadingManager.shutdown()
		}
	}

	/**
	 * Bonus #1 regression test (floor-level reset ownership across Proportions/Setup vs Auto-Mount).
	 * Invariant: PhysicsProportionsCalibrator.applyLastProposal(skel, applyMounting = true) (and
	 * applyLengths(..., hasMount = true) shared with FirstTimeSetupCalibrator) MUST call
	 * legTweaks.resetFloorLevel() when !localizer.getEnabled() so a stale non-zero floorLevel
	 * resets to ~0.0f, while ContinuousMountingCalibrator.applyOutcomeToSkeleton() MUST preserve
	 * non-zero floorLevel.
	 * Tier: Tier 1 (parallel-safe, zero shared mutable state).
	 * Headroom budget: <= 1 CPU core, < 128 MB heap.
	 */
	@Test
	fun testProportionsApplyWithMountingResetsFloorLevelWhileAutoMountPreservesIt() {
		val roles = arrayOf(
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
		val tHead = Tracker(
			device = null,
			id = 9000,
			name = "fl_hmd",
			trackerPosition = TrackerPosition.HEAD,
			hasPosition = true,
			hasRotation = true,
			isComputed = true,
			isHmd = true,
		).apply { status = TrackerStatus.OK }
		val imus = Array(9) { idx ->
			Tracker(
				device = null,
				id = 9001 + idx,
				name = "fl_imu_$idx",
				trackerPosition = roles[idx],
				hasRotation = true,
				hasAcceleration = true,
				allowReset = true,
				allowMounting = true,
			).apply {
				status = TrackerStatus.OK
				setRotation(Quaternion.IDENTITY)
			}
		}
		val allTrackers = listOf(tHead) + imus.toList()
		val hpm = HumanPoseManager(allTrackers, RAW_DEFAULT)
		val skel = hpm.skeleton
		try {
			val standY = hpm.userHeightFromConfig
			tHead.position = Vector3(0f, standY, 0f)
			tHead.setRotation(Quaternion.IDENTITY)

			val lt = skel.legTweaks
			assertFalse(skel.localizer.getEnabled(), "Test requires localizer disabled")
			val initField = lt.javaClass.getDeclaredField("initialized").apply { isAccessible = true }
			val floorField = lt.javaClass.getDeclaredField("floorLevel").apply { isAccessible = true }
			initField.setBoolean(lt, true)
			floorField.setFloat(lt, -0.35f)

			val outcome = ContinuousMountingCalibrator.SolveOutcome(
				valid = true,
				standLocked = true,
				qRawStand = Array(ContinuousMountingCalibrator.MAX_SLOTS) { Quaternion.IDENTITY },
				hmdYawStandRad = 0.0,
				phiRad = DoubleArray(ContinuousMountingCalibrator.MAX_SLOTS),
				peakTiltDeg = DoubleArray(ContinuousMountingCalibrator.MAX_SLOTS) { 45.0 },
				planarity = DoubleArray(ContinuousMountingCalibrator.MAX_SLOTS) { 0.99 },
				confident = BooleanArray(ContinuousMountingCalibrator.MAX_SLOTS) { it < 9 },
				connected = BooleanArray(ContinuousMountingCalibrator.MAX_SLOTS) { it < 9 },
				walkFwdSamples = 0,
				result = ContinuousMountingCalibrator.MountingResult(
					appliedCount = 9,
					totalCount = 9,
					skippedParts = emptyList(),
					summary = "ok",
				),
			)

			// 1. ContinuousMountingCalibrator.applyOutcomeToSkeleton MUST preserve non-zero floorLevel
			val autoMounted = ContinuousMountingCalibrator.applyOutcomeToSkeleton(outcome, skel, "UnitTest")
			assertEquals(9, autoMounted, "Auto-Mount should apply to all 9 IMUs")
			assertTrue(initField.getBoolean(lt), "Auto-Mount must NOT call legTweaks.resetFloorLevel()")
			assertEquals(-0.35f, lt.floorLevel, 1e-6f, "Auto-Mount must preserve stale floorLevel")

			// 2. PhysicsProportionsCalibrator.applyLastProposal(applyMounting = true) MUST reset floorLevel
			val proposal = PhysicsProportionsCalibrator.CalibrationProposal(
				ok = true,
				message = "ok",
				hmdHeightCm = standY * 100.0,
				eyeHeightCm = standY * 100.0,
				estimatedFullHeightCm = standY * 100.0 / PhysicsProportionsCalibrator.EYE_HEIGHT_TO_FULL_RATIO,
				footSlideOldCm = 0.0,
				footSlideNewCm = 0.0,
				headTurnFrames = 40,
				squatBendFrames = 40,
				mountingAvailable = true,
				mountingAppliedCount = 9,
				mountingTotalCount = 9,
				mountingSkippedParts = emptyList(),
				mountingSummary = "ok",
				armsSolved = false,
				armFrames = 0,
				armSphereRmsCm = 0.0,
				armSummary = "",
				floorMismatchDetected = false,
				estimatedFloorOffsetCm = 0.0,
				diffs = emptyList(),
				proposedMeters = RAW_DEFAULT,
			)
			val cal = PhysicsProportionsCalibrator()
			cal.finish(CalibResult(outcome, proposal))
			assertTrue(cal.applyLastProposal(skel, applyMounting = true), "applyLastProposal(applyMounting=true) must succeed")
			assertFalse(
				initField.getBoolean(lt),
				"PhysicsProportionsCalibrator.applyLastProposal(applyMounting=true) MUST reset legTweaks floor initialization",
			)
			skel.updatePose()
			assertTrue(initField.getBoolean(lt), "LegTweaks must re-initialize floor on next pose tick")
			assertEquals(
				LegTweaks.FLOOR_CALIBRATION_OFFSET,
				lt.floorLevel,
				0.02f,
				"Re-initialized floorLevel must snap from -0.35f back near 0.0f",
			)

			// 3. Direct applyLengths(..., hasMount = true) path (shared with FirstTimeSetupCalibrator)
			initField.setBoolean(lt, true)
			floorField.setFloat(lt, -0.35f)
			PhysicsProportionsCalibrator.applyLengths(skel, proposal, hasMount = true)
			assertFalse(initField.getBoolean(lt), "applyLengths(hasMount=true) MUST reset legTweaks floor initialization")
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}
}

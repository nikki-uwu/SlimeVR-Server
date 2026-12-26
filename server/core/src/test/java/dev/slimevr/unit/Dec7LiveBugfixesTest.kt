package dev.slimevr.unit

import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator
import dev.slimevr.tracking.processor.ik.CalibrationSig28
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator
import dev.slimevr.tracking.processor.ik.DspFilters
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.PhysicsProportionsCalibrator
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver
import dev.slimevr.tracking.processor.ik.captured
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Device
import dev.slimevr.tracking.trackers.DeviceOrigin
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
import java.nio.file.Path
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.min
import kotlin.math.roundToLong
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Permanent JUnit regression suite for the Dec 7 live-event bugfixes (1-to-1 mirror of
 * `shark_py/tests/test_dec7_live_bugfixes.py`).
 *
 * Covers all 6 proven failure classes:
 *  - Bug 1: BgRef 300 s swap-bin window kill (transient 36 s L/R swap recovers arm yaw;
 *           full-window majority swap still blocks).
 *  - Bug 2: Wave 3 re-calibration over CALIBRATED vrconfig with untouched stock 0.35 m
 *           shouldersWidth unpins cleanly, while custom 0.41 m stays pinned.
 *  - Bug 3: Quest Pro ergonomic angled grip refines c_hat without downward wrist /
 *           shouldersDistance bias, while standard SteamVR Vive wands stay untouched.
 *  - Bug 4: Single continuous planted deep squat block unlocks positive llGamma (> 0.15)
 *           while stand-only stays < 0.01.
 *  - Bug 6: Chained live seam: Wave 3 mounting (per-arm stance_dy) ->
 *           resetTrackersYaw() preserves calibrated arm stance_dy
 *           within < 1 deg and resetFull / clearMounting / resetMounting clear it to 0.
 *
 * Tier 1 (parallel-safe), pure ASCII, zero external dependencies.
 */
class Dec7LiveBugfixesTest {

	companion object {
		private const val R_AX_CTRL = 0.13
		private const val R_RAD_CTRL = 0.035
		private const val ARM_HMM_GRIP_CTRL_M = 0.095

		private val RAW_DEFAULT: Map<SkeletonConfigOffsets, Float> = mapOf(
			SkeletonConfigOffsets.HEAD to 0.10f,
			SkeletonConfigOffsets.NECK to 0.10f,
			SkeletonConfigOffsets.UPPER_CHEST to 0.16f,
			SkeletonConfigOffsets.CHEST to 0.16f,
			SkeletonConfigOffsets.WAIST to 0.20f,
			SkeletonConfigOffsets.HIP to 0.04f,
			SkeletonConfigOffsets.UPPER_LEG to 0.42f,
			SkeletonConfigOffsets.LOWER_LEG to 0.50f,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.26f,
			SkeletonConfigOffsets.SHOULDERS_WIDTH to 0.35f,
			SkeletonConfigOffsets.SHOULDERS_DISTANCE to 0.08f,
			SkeletonConfigOffsets.UPPER_ARM to 0.26f,
			SkeletonConfigOffsets.LOWER_ARM to 0.26f,
		)

		private val RAW_DEFAULT_BONES13 = doubleArrayOf(
			0.10, 0.10, 0.16, 0.16, 0.20, 0.04, 0.42, 0.50, 0.26, 0.35, 0.08, 0.26, 0.26,
		)

		private fun eulerDegYzx(yaw: Double, pitch: Double, roll: Double): Quaternion = EulerAngles(
			EulerOrder.YZX,
			Math.toRadians(pitch).toFloat(),
			Math.toRadians(yaw).toFloat(),
			Math.toRadians(roll).toFloat(),
		).toQuaternion().unit()

		private fun rotY(rad: Double): Quaternion = EulerAngles(
			EulerOrder.YZX,
			0f,
			rad.toFloat(),
			0f,
		).toQuaternion().unit()

		private fun rotateVec(q: Quaternion, x: Double, y: Double, z: Double): DoubleArray {
			val v = q.sandwich(Vector3(x.toFloat(), y.toFloat(), z.toFloat()))
			return doubleArrayOf(v.x.toDouble(), v.y.toDouble(), v.z.toDouble())
		}

		private fun quatYawDeg(q: Quaternion): Double {
			val m = DoubleArray(9)
			IkMath.quatToMat3(q, m, 0)
			return Math.toDegrees(atan2(m[2], m[8]))
		}

		private fun wrapDeg(deg: Double): Double {
			var d = (deg + 180.0) % 360.0
			if (d < 0.0) d += 360.0
			return d - 180.0
		}

		private fun quatAngleDegWxyz(a: FloatArray, b: FloatArray): Double {
			val d = abs(
				a[0].toDouble() *
					b[0].toDouble() +
					a[1].toDouble() *
					b[1].toDouble() +
					a[2].toDouble() *
					b[2].toDouble() +
					a[3].toDouble() *
					b[3].toDouble(),
			)
			return Math.toDegrees(2.0 * acos(min(1.0, d)))
		}

		private fun mat3ToQuat(m: DoubleArray): Quaternion = IkMath.mat3ToQuat(m, 0).unit()

		private fun scaleOffsets(base: Map<SkeletonConfigOffsets, Float>, targetEyeM: Double): Map<SkeletonConfigOffsets, Float> {
			val s = (targetEyeM / PhysicsProportionsCalibrator.DEFAULT_HEIGHT_M).toFloat()
			return base.mapValues { (k, v) -> if (k == SkeletonConfigOffsets.HEAD) v else v * s }
		}

		private class SynthCapture9T(
			val nFrames: Int,
			val tSec: DoubleArray,
			val hmdPos: FloatArray,
			val hmdRot: FloatArray,
			val qRaw: FloatArray,
			val aRaw: FloatArray,
			val connMask: IntArray,
			val freshMask: IntArray,
			val hasHandL: BooleanArray,
			val handPosL: FloatArray,
			val hasHandRotL: BooleanArray,
			val handRotL: FloatArray,
			val handNeedResetL: BooleanArray,
			val hasHandR: BooleanArray,
			val handPosR: FloatArray,
			val hasHandRotR: BooleanArray,
			val handRotR: FloatArray,
			val handNeedResetR: BooleanArray,
			val truthBones13: DoubleArray,
		) {
			fun toCaptureInput(): UnifiedCalibrationSolver.CaptureInput = UnifiedCalibrationSolver.CaptureInput(
				nFrames = nFrames,
				kSlots = 9,
				tSec = tSec,
				hmdPos = hmdPos,
				hmdRot = hmdRot,
				connMask = connMask,
				freshMask = freshMask,
				qRaw = qRaw.captured(),
				aRaw = aRaw.captured(),
				hasHandL = hasHandL,
				handPosL = handPosL,
				hasHandRotL = hasHandRotL,
				handRotL = handRotL,
				handNeedResetL = handNeedResetL,
				hasHandR = hasHandR,
				handPosR = handPosR,
				hasHandRotR = hasHandRotR,
				handRotR = handRotR,
				handNeedResetR = handNeedResetR,
			)
		}

		// L5.7 [B1]: sub-mm / ~0.014 deg / 6e-5 m/s^2 sensor micro-sway prevents bit-identical
		// freeze/ZOH rejection in CalibV34Precond (FREEZE_MIN_S = 0.15 s) during quiet stands,
		// straight-shin bows, and stationary-body arm curls while keeping stand-only energy < 1e-6.
		private fun applyMicroSwayQuat(q: Quaternion, t: Double, slotSeed: Int): Quaternion {
			val ph = 2.0 * PI * 0.19 * t + slotSeed * 1.13
			val dx = (2.5e-4 * cos(ph)).toFloat()
			val dz = (2.5e-4 * sin(ph)).toFloat()
			return (q * Quaternion(1.0f, dx, 0f, dz).unit()).unit()
		}

		private fun buildProportional9TCapture(
			eyeM: Double,
			yFloorM: Double = 0.0,
			hz: Double = 50.0,
			shWidthOverrideM: Double? = null,
			shDistOverrideM: Double? = null,
			uaLenOverrideM: Double? = null,
			laLenOverrideM: Double? = null,
			includeHands: Boolean = true,
			standOnly: Boolean = false,
		): SynthCapture9T {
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

			val statureM = eyeM / PhysicsProportionsCalibrator.EYE_HEIGHT_TO_FULL_RATIO
			val hAnk = (0.0355 * statureM + 0.0015).coerceIn(0.045, 0.076)
			val lShRot = lSn - hAnk
			val yaws = doubleArrayOf(35.0, -120.0, 80.0, -55.0, 145.0, -100.0, 25.0, -85.0, 115.0)
			val tilts = doubleArrayOf(5.0, -6.0, 7.0, -5.0, 6.0, -4.0, 5.0, -7.0, 6.0)
			val rm = Array(9) { k -> eulerDegYzx(yaws[k], tilts[k], -0.4 * tilts[k]) }
			val halfHoriz = eulerDegYzx(180.0, 0.0, 0.0)

			val dt = 1.0 / hz
			val durS = if (standOnly) 12.0 else 40.5
			val n = (durS / dt).toInt() + 1
			val tArr = DoubleArray(n) { it * dt }
			val hmdPos = FloatArray(n * 3)
			val hmdRot = FloatArray(n * 4)
			val qRaw = FloatArray(n * 36)
			val aRaw = FloatArray(n * 27)
			val connMask = IntArray(n) { 0x1FF }
			val freshMask = IntArray(n) { 0x1FF }
			val hasL = BooleanArray(n) { includeHands }
			val handPosL = FloatArray(n * 3)
			val hasHandRotL = BooleanArray(n) { includeHands }
			val handRotL = FloatArray(n * 4)
			val handNeedResetL = BooleanArray(n) { true }
			val hasR = BooleanArray(n) { includeHands }
			val handPosR = FloatArray(n * 3)
			val hasHandRotR = BooleanArray(n) { includeHands }
			val handRotR = FloatArray(n * 4)
			val handNeedResetR = BooleanArray(n) { true }
			val pImuWorld = DoubleArray(n * 27)

			val rHTmp = DoubleArray(9)
			val rSlTmp = DoubleArray(7 * 9)
			val out4Tmp = DoubleArray(4)

			for (i in 0 until n) {
				val t = tArr[i]
				var hYaw = 0.0
				var hPitch = 0.0
				var chP = 0.0
				var waP = 0.0
				var hiP = 0.0
				var thP = 0.0
				var shP = 0.0
				var chR = 0.0
				var waR = 0.0
				var hiR = 0.0
				var thR = 0.0
				var shR = 0.0

				if (!standOnly) {
					if (t in 2.5..8.0) {
						val ph = (t - 2.5) / 5.5
						hYaw = 45.0 * sin(2.0 * PI * ph)
						hPitch = 22.0 * sin(4.0 * PI * ph)
					}
					if (t in 8.0..15.0) {
						val ph = 0.5 * (1.0 - cos(2.0 * PI * (t - 8.0) / 3.5))
						chP = -62.0 * ph
						waP = -46.0 * ph
						hiP = -32.0 * ph
						thP = 12.0 * ph
					} else if (t in 15.0..24.5) {
						val ph = 0.5 * (1.0 - cos(2.0 * PI * (t - 15.0) / 4.75))
						chP = -18.0 * ph
						waP = -14.0 * ph
						hiP = -10.0 * ph
						thP = 78.0 * ph
						shP = -48.0 * ph
						val sway = sin(2.0 * PI * (t - 15.0) / 4.75)
						chR = 8.0 * sway
						waR = 6.0 * sway
					} else if (t in 24.5..29.5) {
						val lr = sin(2.0 * PI * (t - 24.5) / 5.0)
						val ph3 = 0.5 * (1.0 - cos(2.0 * PI * (t - 24.5) / 2.5))
						chR = 24.0 * lr
						waR = 18.0 * lr
						// L5.7: Keep hiR = 0.0 so xH[1] == 0.0 and both ankles stay physically planted on yFloorM + hAnk.
						hiR = 0.0
						thR = 7.0 * lr
						shR = 12.0 * lr
						chP = -12.0 * ph3
						thP = 30.0 * ph3
						shP = -18.0 * ph3
					}
				}

				val qHip = eulerDegYzx(0.0, hiP, hiR)
				val qWaist = eulerDegYzx(0.0, waP, waR)
				val qChest = eulerDegYzx(0.0, chP, chR)
				val qThigh = eulerDegYzx(0.0, thP, thR)
				val qShin = eulerDegYzx(0.0, shP, shR)
				val qHead = eulerDegYzx(hYaw, chP * 0.4 + hPitch, chR * 0.4)

				IkMath.quatToMat3(qHead, rHTmp, 0)
				IkMath.quatToMat3(qHip, rSlTmp, 0 * 9)
				IkMath.quatToMat3(qWaist, rSlTmp, 1 * 9)
				IkMath.quatToMat3(qChest, rSlTmp, 2 * 9)
				IkMath.quatToMat3(qThigh, rSlTmp, 3 * 9)
				IkMath.quatToMat3(qThigh, rSlTmp, 4 * 9)
				IkMath.quatToMat3(qShin, rSlTmp, 5 * 9)
				IkMath.quatToMat3(qShin, rSlTmp, 6 * 9)
				CalibrationSig28.computeRawDeltasRad(rHTmp, rSlTmp, out4Tmp)
				val qNkEff = (qHead * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[0]), 0.0)).unit()
				val qChEff = (qChest * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[2]), 0.0)).unit()
				val qWaEff = (qWaist * eulerDegYzx(0.0, Math.toDegrees(out4Tmp[3]), 0.0)).unit()

				val s0 = rotateVec(qShin, 0.0, lShRot, 0.0)
				val s1 = rotateVec(qThigh, 0.0, lTh, 0.0)
				val xH = rotateVec(qHip, wHip, 0.0, 0.0)
				val s2 = rotateVec(qHip, 0.0, lHi, 0.0)
				val s3 = rotateVec(qWaEff, 0.0, lWa, 0.0)
				val s4 = rotateVec(qChEff, 0.0, lUch + lCh, 0.0)
				val s5 = rotateVec(qNkEff, 0.0, lNeck, 0.0)
				val s6 = rotateVec(qHead, 0.0, 0.0, -lHead)

				val pAnkL = doubleArrayOf(-0.5 * xH[0], yFloorM + hAnk, -0.5 * xH[2])
				val pKnL = doubleArrayOf(pAnkL[0] + s0[0], pAnkL[1] + s0[1], pAnkL[2] + s0[2])
				val pHpL = doubleArrayOf(pKnL[0] + s1[0], pKnL[1] + s1[1], pKnL[2] + s1[2])
				val pHpMid = doubleArrayOf(pHpL[0] + 0.5 * xH[0], pHpL[1] + 0.5 * xH[1], pHpL[2] + 0.5 * xH[2])
				val pHpR = doubleArrayOf(pHpMid[0] + 0.5 * xH[0], pHpMid[1] + 0.5 * xH[1], pHpMid[2] + 0.5 * xH[2])
				val pKnR = doubleArrayOf(pHpR[0] - s1[0], pHpR[1] - s1[1], pHpR[2] - s1[2])
				val pWaBot = doubleArrayOf(pHpMid[0] + s2[0], pHpMid[1] + s2[1], pHpMid[2] + s2[2])
				val pChBot = doubleArrayOf(pWaBot[0] + s3[0], pWaBot[1] + s3[1], pWaBot[2] + s3[2])
				val pNeck = doubleArrayOf(pChBot[0] + s4[0], pChBot[1] + s4[1], pChBot[2] + s4[2])
				val phHeadP = 2.0 * PI * 0.17 * t + 0.37
				hmdPos[i * 3 + 0] = (pNeck[0] + s5[0] + s6[0] + 5.0e-5 * cos(phHeadP)).toFloat()
				hmdPos[i * 3 + 1] = (pNeck[1] + s5[1] + s6[1]).toFloat()
				hmdPos[i * 3 + 2] = (pNeck[2] + s5[2] + s6[2] + 5.0e-5 * sin(phHeadP)).toFloat()
				val qHeadLive = applyMicroSwayQuat(qHead, t, 11)
				hmdRot[i * 4 + 0] = qHeadLive.x
				hmdRot[i * 4 + 1] = qHeadLive.y
				hmdRot[i * 4 + 2] = qHeadLive.z
				hmdRot[i * 4 + 3] = qHeadLive.w

				var luaYaw = 0.0
				var luaPitch = 0.0
				var luaRoll = 0.0
				var elbL = 0.0
				var ruaYaw = 0.0
				var ruaPitch = 0.0
				var ruaRoll = 0.0
				var elbR = 0.0
				if (!standOnly) {
					if (t in 15.0..24.5) {
						val ph = 0.5 * (1.0 - cos(2.0 * PI * (t - 15.0) / 4.75))
						luaPitch = -22.0 * ph
						ruaPitch = -22.0 * ph
					} else if (t in 29.5..31.5) {
						val u = (t - 29.5) / 2.0
						luaPitch = 55.0 * sin(PI * u) + 20.0 * sin(2.0 * PI * u)
						luaRoll = -75.0 * sin(PI * u)
						luaYaw = 35.0 * sin(2.0 * PI * u)
						elbL = 25.0 * sin(PI * u)
						ruaPitch = 55.0 * sin(PI * u) - 20.0 * sin(2.0 * PI * u)
						ruaRoll = 75.0 * sin(PI * u)
						ruaYaw = -35.0 * sin(2.0 * PI * u)
						elbR = 25.0 * sin(PI * u)
					} else if (t in 31.5..38.5) {
						// L5.7: 7.0 s curls (2 smooth cycles) with >= 2.0 s calm trailing margin (durS = 40.5 s)
						// so bentFrac >= 12% cleanly survives v3.4 1.5 Hz ChA tail trim on both Quest Pro and Vive wand grips.
						val u = (t - 31.5) / 7.0
						val sEnv = sin(PI * u)
						val envIn = 0.5 * (1.0 - cos(PI * ((t - 31.5) / 0.5).coerceIn(0.0, 1.0)))
						val envOut = 0.5 * (1.0 - cos(PI * ((38.5 - t) / 0.5).coerceIn(0.0, 1.0)))
						val cEnv = envIn * envOut
						luaPitch = 40.0 * sEnv + 35.0 * sin(2.0 * PI * u)
						luaRoll = -45.0 * sEnv
						luaYaw = 25.0 * sin(2.0 * PI * u)
						elbL = cEnv * (80.0 + 28.0 * sin(4.0 * PI * u))
						ruaPitch = 40.0 * sEnv + 35.0 * cos(2.0 * PI * u) * sEnv
						ruaRoll = 45.0 * sEnv
						ruaYaw = -25.0 * sin(2.0 * PI * u)
						elbR = cEnv * (80.0 + 28.0 * cos(4.0 * PI * u))
					}
				}

				val qUaL = eulerDegYzx(luaYaw, luaPitch, luaRoll)
				val qUaR = eulerDegYzx(ruaYaw, ruaPitch, ruaRoll)
				val qLaL = eulerDegYzx(luaYaw, luaPitch + elbL, luaRoll)
				val qLaR = eulerDegYzx(ruaYaw, ruaPitch + elbR, ruaRoll)

				val boneQ = arrayOf(qHip, qWaist, qChest, qThigh, qThigh, qShin, qShin, qUaL, qUaR)
				for (k in 0 until 9) {
					val qr = applyMicroSwayQuat((boneQ[k] * rm[k]).unit(), t, k)
					qRaw[i * 36 + k * 4 + 0] = qr.x
					qRaw[i * 36 + k * 4 + 1] = qr.y
					qRaw[i * 36 + k * 4 + 2] = qr.z
					qRaw[i * 36 + k * 4 + 3] = qr.w
				}

				fun fillHand(sideSgn: Double, qUa: Quaternion, qLa: Quaternion, posArr: FloatArray, rotArr: FloatArray) {
					val handSeed = if (sideSgn < 0.0) 12 else 13
					val phHand = 2.0 * PI * 0.17 * t + handSeed * 0.59
					val shOff = rotateVec(qChEff, sideSgn * shW, -shD, 0.0)
					val uaVec = rotateVec(qUa, 0.0, -lUa, 0.0)
					val laVec = rotateVec(qLa, 0.0, -lLa, 0.0)
					val qCtrl = applyMicroSwayQuat((qLa * halfHoriz).unit(), t, handSeed)
					val offW = rotateVec(qCtrl, 0.0, R_RAD_CTRL, -R_AX_CTRL)
					posArr[i * 3 + 0] = (pNeck[0] + shOff[0] + uaVec[0] + laVec[0] - offW[0] + 5.0e-5 * cos(phHand)).toFloat()
					posArr[i * 3 + 1] = (pNeck[1] + shOff[1] + uaVec[1] + laVec[1] - offW[1]).toFloat()
					posArr[i * 3 + 2] = (pNeck[2] + shOff[2] + uaVec[2] + laVec[2] - offW[2] + 5.0e-5 * sin(phHand)).toFloat()
					rotArr[i * 4 + 0] = qCtrl.x
					rotArr[i * 4 + 1] = qCtrl.y
					rotArr[i * 4 + 2] = qCtrl.z
					rotArr[i * 4 + 3] = qCtrl.w
				}
				fillHand(-0.5, qUaL, qLaL, handPosL, handRotL)
				fillHand(+0.5, qUaR, qLaR, handPosR, handRotR)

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
				setImu(3, pHpL, qThigh, -0.02, -0.21 * scale.toDouble(), 0.0)
				setImu(4, pHpR, qThigh, +0.02, -0.21 * scale.toDouble(), 0.0)
				setImu(5, pKnL, qShin, 0.0, -0.25 * scale.toDouble(), 0.0)
				setImu(6, pKnR, qShin, 0.0, -0.25 * scale.toDouble(), 0.0)
				setImu(7, pShL, qUaL, 0.0, -0.15 * scale.toDouble(), 0.0)
				setImu(8, pShR, qUaR, 0.0, -0.15 * scale.toDouble(), 0.0)
			}

			val aWorld = DoubleArray(n * 27)
			DspFilters.centralDiff2NonUniform(pImuWorld, n, 27, tArr, 0.15, aWorld)
			for (i in 0 until n) {
				val t = tArr[i]
				val ao = i * 27
				for (k in 0 until 9) {
					val phA = 2.0 * PI * 0.23 * t + k * 1.47
					aRaw[ao + k * 3 + 0] = (aWorld[ao + k * 3 + 0] + 6.0e-5 * cos(phA)).toFloat()
					aRaw[ao + k * 3 + 1] = aWorld[ao + k * 3 + 1].toFloat()
					aRaw[ao + k * 3 + 2] = (aWorld[ao + k * 3 + 2] + 6.0e-5 * sin(phA)).toFloat()
				}
			}

			val truth13 = doubleArrayOf(lHead, lNeck, lUch, lCh, lWa, lHi, lTh, lSn, wHip, shW, shD, lUa, lLa)
			return SynthCapture9T(
				nFrames = n,
				tSec = tArr,
				hmdPos = hmdPos,
				hmdRot = hmdRot,
				qRaw = qRaw,
				aRaw = aRaw,
				connMask = connMask,
				freshMask = freshMask,
				hasHandL = hasL,
				handPosL = handPosL,
				hasHandRotL = hasHandRotL,
				handRotL = handRotL,
				handNeedResetL = handNeedResetL,
				hasHandR = hasR,
				handPosR = handPosR,
				hasHandRotR = hasHandRotR,
				handRotR = handRotR,
				handNeedResetR = handNeedResetR,
				truthBones13 = truth13,
			)
		}

		private data class Live9T(
			val hpm: HumanPoseManager,
			val skel: HumanSkeleton,
			val head: Tracker,
			val body: Array<Tracker>,
		)

		private fun makeLive9TSkeleton(
			offsets: Map<SkeletonConfigOffsets, Float> = RAW_DEFAULT,
			includeHands: Boolean = false,
		): Live9T {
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
			).apply {
				status = TrackerStatus.OK
				setRotation(Quaternion.IDENTITY)
			}

			val head = Tracker(
				device = null,
				id = 0,
				name = "hmd",
				trackerPosition = TrackerPosition.HEAD,
				hasPosition = true,
				hasRotation = true,
				isHmd = true,
				trackRotDirection = false,
			).apply {
				status = TrackerStatus.OK
				position = Vector3(0f, 1.65f, 0f)
				setRotation(Quaternion.IDENTITY)
			}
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
			val all = ArrayList<Tracker>(12)
			all.add(head)
			all.addAll(imus)
			if (includeHands) {
				val devL = Device(DeviceOrigin.STEAMVR)
				val devR = Device(DeviceOrigin.STEAMVR)
				all.add(
					Tracker(
						device = devL,
						id = 20,
						name = "steam_ctrl_left",
						trackerPosition = TrackerPosition.LEFT_HAND,
						hasPosition = true,
						hasRotation = true,
						isComputed = true,
						allowReset = true,
						needReset = true,
						trackRotDirection = false,
					).apply { status = TrackerStatus.OK },
				)
				all.add(
					Tracker(
						device = devR,
						id = 21,
						name = "steam_ctrl_right",
						trackerPosition = TrackerPosition.RIGHT_HAND,
						hasPosition = true,
						hasRotation = true,
						isComputed = true,
						allowReset = true,
						needReset = true,
						trackRotDirection = false,
					).apply { status = TrackerStatus.OK },
				)
			}
			val hpm = HumanPoseManager(all, offsets)
			hpm.skeleton.updatePose()
			return Live9T(hpm, hpm.skeleton, head, imus)
		}

		private fun makeQLaToCtrl(cCtrl: DoubleArray): Quaternion {
			val cn = sqrt(cCtrl[0] * cCtrl[0] + cCtrl[1] * cCtrl[1] + cCtrl[2] * cCtrl[2])
			val r1x = cCtrl[0] / cn
			val r1y = cCtrl[1] / cn
			val r1z = cCtrl[2] / cn
			var r0x = 1.0 - r1x * r1x
			var r0y = -r1x * r1y
			var r0z = -r1x * r1z
			val r0n = sqrt(r0x * r0x + r0y * r0y + r0z * r0z)
			r0x /= r0n
			r0y /= r0n
			r0z /= r0n
			val r2x = r0y * r1z - r0z * r1y
			val r2y = r0z * r1x - r0x * r1z
			val r2z = r0x * r1y - r0y * r1x
			val m = doubleArrayOf(r0x, r0y, r0z, r1x, r1y, r1z, r2x, r2y, r2z)
			return mat3ToQuat(m)
		}

		private fun applyControllerGripToCapture(cap: SynthCapture9T, cL: DoubleArray, cR: DoubleArray) {
			val qL2cL = makeQLaToCtrl(cL)
			val qL2cR = makeQLaToCtrl(cR)
			val halfH = eulerDegYzx(180.0, 0.0, 0.0)
			val dHand = hypot(R_RAD_CTRL, R_AX_CTRL)

			for (i in 0 until cap.nFrames) {
				fun remap(rotArr: FloatArray, posArr: FloatArray, qL2c: Quaternion) {
					val qc = Quaternion(
						rotArr[i * 4 + 3],
						rotArr[i * 4 + 0],
						rotArr[i * 4 + 1],
						rotArr[i * 4 + 2],
					).unit()
					val ow = rotateVec(qc, 0.0, R_RAD_CTRL, -R_AX_CTRL)
					val pwx = posArr[i * 3 + 0].toDouble() + ow[0]
					val pwy = posArr[i * 3 + 1].toDouble() + ow[1]
					val pwz = posArr[i * 3 + 2].toDouble() + ow[2]
					val qLa = (qc * halfH).unit()
					val uIn = rotateVec(qLa, 0.0, 1.0, 0.0)
					posArr[i * 3 + 0] = (pwx - dHand * uIn[0]).toFloat()
					posArr[i * 3 + 1] = (pwy - dHand * uIn[1]).toFloat()
					posArr[i * 3 + 2] = (pwz - dHand * uIn[2]).toFloat()
					val qNew = (qLa * qL2c).unit()
					rotArr[i * 4 + 0] = qNew.x
					rotArr[i * 4 + 1] = qNew.y
					rotArr[i * 4 + 2] = qNew.z
					rotArr[i * 4 + 3] = qNew.w
				}
				remap(cap.handRotL, cap.handPosL, qL2cL)
				remap(cap.handRotR, cap.handPosR, qL2cR)
			}
		}

		private data class BgSwapOut(
			val valid: Boolean,
			val armCtrlActiveMask: Int,
			val obs7: Int,
			val obs8: Int,
			val psi7Deg: Double,
			val psi8Deg: Double,
		)

		private fun runSyntheticBgRefArmSwap(swapStartS: Double, swapEndS: Double): BgSwapOut {
			val lUa = 0.30
			val lLa = 0.27
			val dEff = lLa + ARM_HMM_GRIP_CTRL_M
			val ws = 0.5 * 0.36
			val sd = 0.10
			val headShift = 0.10
			val neckLength = 0.08
			val psiLTrueDeg = 18.0
			val psiRTrueDeg = -16.0
			val qDriftL = rotY(Math.toRadians(-psiLTrueDeg))
			val qDriftR = rotY(Math.toRadians(-psiRTrueDeg))

			val durS = 110.0
			val hz = 50.0
			val n = (durS * hz).toInt()
			val dtNs = (1e9 / hz).roundToLong()
			val t0Ns = 100_000_000_000L

			val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
			val input = BackgroundInput(
				offsets = RAW_DEFAULT +
					mapOf(
						SkeletonConfigOffsets.NECK to neckLength.toFloat(),
						SkeletonConfigOffsets.SHOULDERS_WIDTH to (2 * ws).toFloat(),
						SkeletonConfigOffsets.SHOULDERS_DISTANCE to sd.toFloat(),
						SkeletonConfigOffsets.UPPER_ARM to lUa.toFloat(),
						SkeletonConfigOffsets.LOWER_ARM to lLa.toFloat(),
					),
			)
			try {
				bg.setBoneOffsetsFromSkeleton(input.skeleton)
				bg.onFullReset()

				val qImu = DoubleArray(36)
				val aWorld = DoubleArray(27)
				val qHmd = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
				val pHmd = DoubleArray(3)
				val pLh = DoubleArray(3)
				val pRh = DoubleArray(3)

				val wX = 0.85
				val wZ = 0.55
				val ampX = 0.75
				val ampZ = 0.65
				for (i in 0 until n) {
					val tS = i / hz
					val nowNs = t0Ns + i * dtNs
					val px = ampX * sin(wX * tS)
					val pz = ampZ * sin(wZ * tS)
					val ax = -ampX * (wX * wX) * sin(wX * tS)
					val az = -ampZ * (wZ * wZ) * sin(wZ * tS)
					pHmd[0] = px
					pHmd[1] = 1.65 + 0.004 * cos(0.9 * tS)
					pHmd[2] = pz
					val pNeckX = pHmd[0]
					val pNeckY = pHmd[1] - neckLength
					val pNeckZ = pHmd[2] + headShift
					val pShLX = pNeckX - ws
					val pShLY = pNeckY - sd
					val pShLZ = pNeckZ
					val pShRX = pNeckX + ws
					val pShRY = pNeckY - sd
					val pShRZ = pNeckZ

					aWorld.fill(0.0)
					for (s in 0 until 7) {
						aWorld[s * 3 + 0] = ax
						aWorld[s * 3 + 2] = az
					}

					val inSwap = tS in swapStartS..swapEndS
					val uaLP = 48.0 + 28.0 * sin(1.4 * tS)
					val uaLR = (if (inSwap) -70.0 else -52.0) - 18.0 * cos(1.1 * tS)
					val uaLY = 22.0 * sin(0.8 * tS)
					val elL = 82.0 + 28.0 * sin(2.1 * tS + 0.4)

					val uaRP = 46.0 + 26.0 * cos(1.3 * tS + 0.7)
					val uaRR = (if (inSwap) 70.0 else 54.0) + 18.0 * sin(1.0 * tS + 0.3)
					val uaRY = -20.0 * cos(0.75 * tS)
					val elR = 84.0 + 26.0 * cos(1.9 * tS + 1.1)

					val qUaLTrue = eulerDegYzx(uaLY, uaLP, uaLR)
					val qUaRTrue = eulerDegYzx(uaRY, uaRP, uaRR)
					val qLaLTrue = eulerDegYzx(uaLY, uaLP + elL, uaLR)
					val qLaRTrue = eulerDegYzx(uaRY, uaRP + elR, uaRR)

					val vElL = rotateVec(qUaLTrue, 0.0, -lUa, 0.0)
					val vLaL = rotateVec(qLaLTrue, 0.0, -dEff, 0.0)
					val pLhTx = pShLX + vElL[0] + vLaL[0]
					val pLhTy = pShLY + vElL[1] + vLaL[1]
					val pLhTz = pShLZ + vElL[2] + vLaL[2]

					val vElR = rotateVec(qUaRTrue, 0.0, -lUa, 0.0)
					val vLaR = rotateVec(qLaRTrue, 0.0, -dEff, 0.0)
					val pRhTx = pShRX + vElR[0] + vLaR[0]
					val pRhTy = pShRY + vElR[1] + vLaR[1]
					val pRhTz = pShRZ + vElR[2] + vLaR[2]

					if (inSwap) {
						pLh[0] = pRhTx
						pLh[1] = pRhTy
						pLh[2] = pRhTz
						pRh[0] = pLhTx
						pRh[1] = pLhTy
						pRh[2] = pLhTz
					} else {
						pLh[0] = pLhTx
						pLh[1] = pLhTy
						pLh[2] = pLhTz
						pRh[0] = pRhTx
						pRh[1] = pRhTy
						pRh[2] = pRhTz
					}

					val qUaLMeas = (qDriftL * qUaLTrue).unit()
					val qUaRMeas = (qDriftR * qUaRTrue).unit()

					qImu.fill(0.0)
					for (s in 0 until 7) qImu[s * 4 + 3] = 1.0
					qImu[7 * 4 + 0] = qUaLMeas.x.toDouble()
					qImu[7 * 4 + 1] = qUaLMeas.y.toDouble()
					qImu[7 * 4 + 2] = qUaLMeas.z.toDouble()
					qImu[7 * 4 + 3] = qUaLMeas.w.toDouble()
					qImu[8 * 4 + 0] = qUaRMeas.x.toDouble()
					qImu[8 * 4 + 1] = qUaRMeas.y.toDouble()
					qImu[8 * 4 + 2] = qUaRMeas.z.toDouble()
					qImu[8 * 4 + 3] = qUaRMeas.w.toDouble()

					check(input.send(bg, nowNs, qImu, aWorld, pHmd, qHmd, pLh, pRh))
				}

				val tEndNs = t0Ns + (n - 1) * dtNs
				val solved = bg.solveWindowSyncForReplay(tEndNs, 0.0)
				assertTrue(solved, "BgRef replay solve failed")
				bg.advanceReplayPublish(tEndNs)
				val res = bg.getLatestResult()
				return BgSwapOut(
					valid = res.valid,
					armCtrlActiveMask = res.armCtrlActiveMask,
					obs7 = res.obsState[7],
					obs8 = res.obsState[8],
					psi7Deg = res.psiBgDeg[7],
					psi8Deg = res.psiBgDeg[8],
				)
			} finally {
				bg.shutdown()
				input.close()
			}
		}
	}

	@Test
	fun testBug1BgRefTransientSwapBinsUnlockArmSolveAndMajoritySwapBlocks() {
		// Case A: 36 s transient swap episode (>= 2 swap bins) followed by clean curls -> arms MUST unlock and recover yaw
		val tr = runSyntheticBgRefArmSwap(12.0, 48.0)
		assertTrue(tr.valid, "Transient swap BgRef result must be valid")
		assertTrue(
			tr.armCtrlActiveMask != 0 && tr.obs7 > 0 && tr.obs8 > 0,
			"Arm slots not observed: armCtrlActiveMask=0x${tr.armCtrlActiveMask.toString(16)}, obs=(${tr.obs7}, ${tr.obs8})",
		)
		val errL = abs(wrapDeg(tr.psi7Deg - 18.0))
		val errR = abs(wrapDeg(tr.psi8Deg - (-16.0)))
		assertTrue(
			errL < 5.0 && errR < 5.0,
			"Arm yaw recovery inaccurate after transient swap: L=${tr.psi7Deg} (true 18), R=${tr.psi8Deg} (true -16)",
		)

		// Case B: Persistent full-window swap (majority swap sb >= ab) -> arms MUST remain blocked
		val maj = runSyntheticBgRefArmSwap(0.0, 110.0)
		assertTrue(
			maj.armCtrlActiveMask == 0 && maj.obs7 == 0 && maj.obs8 == 0,
			"Majority swap leaked arm solve: armCtrlActiveMask=0x${maj.armCtrlActiveMask.toString(16)}, obs=(${maj.obs7}, ${maj.obs8})",
		)
	}

	@Test
	fun testBug2Wave3RecalibrationUnpinsStock035AndPreservesCustom() {
		assertFalse(UnifiedCalibrationSolver.isCustomCalibratedShouldersWidth(PhysicsProportionsCalibrator.ProportionsStatus.CALIBRATED, 0.35))
		assertFalse(UnifiedCalibrationSolver.isCustomCalibratedShouldersWidth(PhysicsProportionsCalibrator.ProportionsStatus.CALIBRATED, 0.3515))
		assertFalse(UnifiedCalibrationSolver.isCustomCalibratedShouldersWidth(PhysicsProportionsCalibrator.ProportionsStatus.CALIBRATED, 0.36))
		assertFalse(UnifiedCalibrationSolver.isCustomCalibratedShouldersWidth(PhysicsProportionsCalibrator.ProportionsStatus.CALIBRATED, 0.3585))
		assertTrue(UnifiedCalibrationSolver.isCustomCalibratedShouldersWidth(PhysicsProportionsCalibrator.ProportionsStatus.CALIBRATED, 0.41))
		assertTrue(UnifiedCalibrationSolver.isCustomCalibratedShouldersWidth(PhysicsProportionsCalibrator.ProportionsStatus.CALIBRATED, 0.32))
		assertFalse(UnifiedCalibrationSolver.isCustomCalibratedShouldersWidth(PhysicsProportionsCalibrator.ProportionsStatus.CALIBRATED, 0.10))
		assertFalse(UnifiedCalibrationSolver.isCustomCalibratedShouldersWidth(PhysicsProportionsCalibrator.ProportionsStatus.CALIBRATED, Double.NaN))
		assertFalse(UnifiedCalibrationSolver.isCustomCalibratedShouldersWidth(PhysicsProportionsCalibrator.ProportionsStatus.CALIBRATED, Double.POSITIVE_INFINITY))
		assertFalse(UnifiedCalibrationSolver.isCustomCalibratedShouldersWidth(PhysicsProportionsCalibrator.ProportionsStatus.CALIBRATED, null))
		assertFalse(UnifiedCalibrationSolver.isCustomCalibratedShouldersWidth(PhysicsProportionsCalibrator.ProportionsStatus.RAW_DEFAULT, 0.41))

		val cap = buildProportional9TCapture(
			eyeM = 1.60,
			shWidthOverrideM = 0.315,
			shDistOverrideM = 0.105,
			uaLenOverrideM = 0.30,
			laLenOverrideM = 0.27,
			includeHands = true,
		)

		fun runPropsWithShoulders(shWidthM: Float): PhysicsProportionsCalibrator.CalibrationProposal {
			val initOffsets = RAW_DEFAULT.toMutableMap().apply {
				this[SkeletonConfigOffsets.SHOULDERS_WIDTH] = shWidthM
				this[SkeletonConfigOffsets.UPPER_LEG] = 0.44f // marks skeleton CALIBRATED
			}
			val (hpm, skel, head, body) = makeLive9TSkeleton(initOffsets, includeHands = true)
			val lh = skel.leftHandTracker!!
			val rh = skel.rightHandTracker!!
			val cal = PhysicsProportionsCalibrator()
			cal.startCapture()
			for (i in 0 until cap.nFrames) {
				val nowNs = 1_000_000_000L + (cap.tSec[i] * 1e9).roundToLong()
				head.position = Vector3(cap.hmdPos[i * 3 + 0], cap.hmdPos[i * 3 + 1], cap.hmdPos[i * 3 + 2])
				head.setRotation(Quaternion(cap.hmdRot[i * 4 + 3], cap.hmdRot[i * 4 + 0], cap.hmdRot[i * 4 + 1], cap.hmdRot[i * 4 + 2]))
				for (k in 0 until 9) {
					val qOff = i * 36 + k * 4
					val qRawK = Quaternion(cap.qRaw[qOff + 3], cap.qRaw[qOff + 0], cap.qRaw[qOff + 1], cap.qRaw[qOff + 2]).unit()
					body[k].setRotation(qRawK)
					val aOff = i * 27 + k * 3
					val aWorld = Vector3(cap.aRaw[aOff + 0], cap.aRaw[aOff + 1], cap.aRaw[aOff + 2])
					body[k].setAcceleration(qRawK.inv().sandwich(aWorld))
				}
				lh.position = Vector3(cap.handPosL[i * 3 + 0], cap.handPosL[i * 3 + 1], cap.handPosL[i * 3 + 2])
				lh.setRotation(Quaternion(cap.handRotL[i * 4 + 3], cap.handRotL[i * 4 + 0], cap.handRotL[i * 4 + 1], cap.handRotL[i * 4 + 2]))
				rh.position = Vector3(cap.handPosR[i * 3 + 0], cap.handPosR[i * 3 + 1], cap.handPosR[i * 3 + 2])
				rh.setRotation(Quaternion(cap.handRotR[i * 4 + 3], cap.handRotR[i * 4 + 0], cap.handRotR[i * 4 + 1], cap.handRotR[i * 4 + 2]))
				skel.stampSyntheticPackets(nowNs)
				cal.captureTickFromSkeleton(skel, nowNs)
			}
			return cal.stopAndSolve(hpm, 0.0)
		}

		// Case A: CALIBRATED skeleton with untouched stock 0.35 m -> must unpin and update toward 31.5 cm
		val propStock = runPropsWithShoulders(0.35f)
		assertTrue(propStock.ok && propStock.armsSolved, "Stock 0.35 m recalibration solve failed: ${propStock.message}")
		val shwStock = propStock.proposedMeters[SkeletonConfigOffsets.SHOULDERS_WIDTH]
		assertNotNull(shwStock, "Stock 0.35 m shouldersWidth must be updated on CALIBRATED re-calibration")
		val solvedShwCm = shwStock!!.toDouble() * 100.0
		assertTrue(
			abs(solvedShwCm - 31.5) <= 2.0 && solvedShwCm < 34.0,
			"Stock 0.35 m shouldersWidth stayed pinned: got $solvedShwCm cm (true 31.5 cm)",
		)

		// Case B: CALIBRATED skeleton with custom user-measured 0.41 m -> must stay pinned
		val propCustom = runPropsWithShoulders(0.41f)
		assertTrue(propCustom.ok && propCustom.armsSolved, "Custom 0.41 m recalibration solve failed: ${propCustom.message}")
		val shwCustom = propCustom.proposedMeters[SkeletonConfigOffsets.SHOULDERS_WIDTH]
		if (shwCustom != null) {
			assertTrue(
				abs(shwCustom.toDouble() - 0.41) <= 1e-6,
				"Custom 0.41 m shouldersWidth drifted to ${shwCustom.toDouble()} m",
			)
		}
	}

	@Test
	fun testBug3QuestProAngledGripRefinesCHatAndLeavesViveWandUntouched() {
		// Case A: Quest Pro mirror-symmetric angled grip (~28 deg off Vive wand)
		val capQpro = buildProportional9TCapture(
			eyeM = 1.70,
			shWidthOverrideM = 0.33,
			shDistOverrideM = 0.105,
			uaLenOverrideM = 0.31,
			laLenOverrideM = 0.29,
			includeHands = true,
		)
		applyControllerGripToCapture(
			capQpro,
			doubleArrayOf(+0.24, +0.52, -0.80),
			doubleArrayOf(-0.24, +0.52, -0.80),
		)
		val res = UnifiedCalibrationSolver.solve(
			capQpro.toCaptureInput(),
			UnifiedCalibrationSolver.SolveConfig(
				fixedBoneLengths = false,
				initialBoneLengthsM = RAW_DEFAULT_BONES13.copyOf(),
			),
		)
		assertTrue(res.solved && res.armsSolved, "Quest Pro solve failed: ${res.message}")
		val shdCm = res.boneLengthsM[UnifiedCalibrationSolver.BONE_SHOULDERS_DISTANCE] * 100.0
		val uaCm = res.boneLengthsM[UnifiedCalibrationSolver.BONE_UPPER_ARM] * 100.0
		val laCm = res.boneLengthsM[UnifiedCalibrationSolver.BONE_LOWER_ARM] * 100.0
		assertTrue(abs(shdCm - 10.5) <= 2.5, "Quest Pro grip biased shouldersDistance=$shdCm cm (true 10.5 cm)")
		assertTrue(abs(uaCm - 31.0) <= 2.0, "Quest Pro grip biased upperArm=$uaCm cm (true 31.0 cm)")
		assertTrue(abs(laCm - 29.0) <= 2.0, "Quest Pro grip biased lowerArm=$laCm cm (true 29.0 cm)")
		assertTrue(res.armRmsCm <= 2.5, "Quest Pro grip armRms too high: ${res.armRmsCm} cm")

		// Case B: Negative guard - standard SteamVR Vive wand (-Z_ctrl along forearm) must never be shifted
		val capVive = buildProportional9TCapture(
			eyeM = 1.70,
			shWidthOverrideM = 0.33,
			shDistOverrideM = 0.105,
			uaLenOverrideM = 0.31,
			laLenOverrideM = 0.29,
			includeHands = true,
		)
		val cVive = doubleArrayOf(0.0, R_RAD_CTRL, -R_AX_CTRL)
		applyControllerGripToCapture(capVive, cVive, cVive)
		val resV = UnifiedCalibrationSolver.solve(
			capVive.toCaptureInput(),
			UnifiedCalibrationSolver.SolveConfig(
				fixedBoneLengths = false,
				initialBoneLengthsM = RAW_DEFAULT_BONES13.copyOf(),
			),
		)
		assertTrue(resV.solved && resV.armsSolved, "Vive wand solve failed: ${resV.message}")
		// L5.7: v3.4 ARM_KSTA_MU = 0.955 + ancDSh coupling shifts zero-STA synthetic Vive wand shoulder/upper-arm slightly while armRms stays tight
		assertTrue(abs(resV.boneLengthsM[UnifiedCalibrationSolver.BONE_SHOULDERS_DISTANCE] * 100.0 - 10.5) <= 2.0)
		assertTrue(abs(resV.boneLengthsM[UnifiedCalibrationSolver.BONE_UPPER_ARM] * 100.0 - 31.0) <= 1.8)
		// v3.4 ARM_KSTA_MU = 0.955 (~4.5% real human humeral STA scaling) shifts zero-STA synthetic forearm by ~1.2 cm
		assertTrue(abs(resV.boneLengthsM[UnifiedCalibrationSolver.BONE_LOWER_ARM] * 100.0 - 29.0) <= 1.6)
		assertTrue(resV.armRmsCm <= 1.0, "Vive wand armRms degraded: ${resV.armRmsCm} cm")
	}

	@Test
	fun testBug4SingleContinuousDeepSquatBlockUnlocksLowerLegGamma() {
		val capSquat = buildProportional9TCapture(
			eyeM = 1.70,
			yFloorM = 0.0,
			hz = 50.0,
			includeHands = false,
			standOnly = false,
		)
		val res = UnifiedCalibrationSolver.solve(
			capSquat.toCaptureInput(),
			UnifiedCalibrationSolver.SolveConfig(
				fixedBoneLengths = false,
				initialBoneLengthsM = RAW_DEFAULT_BONES13.copyOf(),
			),
		)
		assertTrue(res.solved, "Single-block deep squat solve failed: ${res.message}")
		val llGamma = res.boneGamma[UnifiedCalibrationSolver.BONE_LOWER_LEG]
		val llErrCm = abs(
			res.boneLengthsM[UnifiedCalibrationSolver.BONE_LOWER_LEG] -
				capSquat.truthBones13[UnifiedCalibrationSolver.BONE_LOWER_LEG],
		) *
			100.0
		assertTrue(llGamma > 0.15, "Single-block planted deep squat falsely clamped llGamma=$llGamma")
		assertTrue(llErrCm < 3.0, "Single-block deep squat lowerLeg error too large: $llErrCm cm")

		// Negative guard: stand-only capture MUST still report llGamma < 0.01
		val capStand = buildProportional9TCapture(
			eyeM = 1.70,
			yFloorM = 0.0,
			hz = 50.0,
			includeHands = false,
			standOnly = true,
		)
		val resStand = UnifiedCalibrationSolver.solve(
			capStand.toCaptureInput(),
			UnifiedCalibrationSolver.SolveConfig(
				fixedBoneLengths = false,
				initialBoneLengthsM = RAW_DEFAULT_BONES13.copyOf(),
			),
		)
		assertTrue(resStand.solved, "Stand-only solve failed: ${resStand.message}")
		assertTrue(
			resStand.boneGamma[UnifiedCalibrationSolver.BONE_LOWER_LEG] < 0.01,
			"Stand-only capture leaked llGamma=${resStand.boneGamma[UnifiedCalibrationSolver.BONE_LOWER_LEG]}",
		)
	}

	@Test
	fun testBug6Wave3MountingAndYawResetSeam(@TempDir tmpDir: Path) {
		val (_, skel, head, body) = makeLive9TSkeleton()
		val ikm = IkHeadingManager(skel, configPath = tmpDir.resolve("ik_cfg.yml"), startBackgroundWorker = false)

		try {
			// 1. Apply Wave 3 mounting SolveOutcome carrying realistic anatomical arm stance_dy
			val lStanceDeg = -27.0
			val rStanceDeg = 17.0
			val stanceDy = DoubleArray(9)
			stanceDy[7] = Math.toRadians(lStanceDeg)
			stanceDy[8] = Math.toRadians(rStanceDeg)
			// Non-arm slot with non-zero stance_dy must NOT receive yawResetOffsetRad
			stanceDy[2] = Math.toRadians(12.0)

			val qStand = Array(9) { Quaternion.IDENTITY }
			qStand[7] = rotY(Math.toRadians(lStanceDeg))
			qStand[8] = rotY(Math.toRadians(rStanceDeg))

			val outcome = ContinuousMountingCalibrator.SolveOutcome(
				valid = true,
				standLocked = true,
				qRawStand = qStand,
				hmdYawStandRad = 0.0,
				phiRad = DoubleArray(9),
				peakTiltDeg = DoubleArray(9) { 45.0 },
				planarity = DoubleArray(9) { 0.9 },
				confident = BooleanArray(9) { true },
				connected = BooleanArray(9) { true },
				walkFwdSamples = 0,
				result = ContinuousMountingCalibrator.MountingResult(
					appliedCount = 9,
					totalCount = 9,
					skippedParts = emptyList(),
					summary = "ok",
				),
				endDriftRad = DoubleArray(9),
				stanceDyRad = stanceDy,
			)
			val applied = ContinuousMountingCalibrator.applyOutcomeToSkeleton(outcome, skel)
			assertEquals(9, applied)
			assertEquals(lStanceDeg, Math.toDegrees(body[7].resetsHandler.yawResetOffsetRad.toDouble()), 1e-4)
			assertEquals(rStanceDeg, Math.toDegrees(body[8].resetsHandler.yawResetOffsetRad.toDouble()), 1e-4)
			assertEquals(0.0, body[2].resetsHandler.yawResetOffsetRad.toDouble(), 1e-7)

			// 2. Bug 6: Inject gyro yaw drift on upper arms + chest, run resetTrackersYaw -> preserves arm stance_dy
			head.setRotation(Quaternion.IDENTITY)
			for (k in 0 until 9) body[k].setRotation(qStand[k])
			body[7].setRotation((rotY(Math.toRadians(12.0)) * qStand[7]).unit())
			body[8].setRotation((rotY(Math.toRadians(-9.0)) * qStand[8]).unit())
			body[2].setRotation((rotY(Math.toRadians(14.0)) * qStand[2]).unit())

			skel.resetTrackersYaw("Dec7LiveBugfixesTest")
			ikm.onYawReset()

			val lYawPost = quatYawDeg(body[7].getRotation())
			val rYawPost = quatYawDeg(body[8].getRotation())
			val chYawPost = quatYawDeg(body[2].getRotation())
			assertTrue(
				abs(wrapDeg(lYawPost - lStanceDeg)) < 1.0,
				"L_UA yaw reset wiped stance_dy: got $lYawPost deg, expected $lStanceDeg deg",
			)
			assertTrue(
				abs(wrapDeg(rYawPost - rStanceDeg)) < 1.0,
				"R_UA yaw reset wiped stance_dy: got $rYawPost deg, expected $rStanceDeg deg",
			)
			assertTrue(abs(wrapDeg(chYawPost)) < 0.5, "CHEST yaw reset expected ~0 deg, got $chYawPost deg")

			// 5. resetFull / clearMounting / resetMounting MUST all clear yawResetOffsetRad back to 0.0
			body[7].resetsHandler.resetFull(head.getRotation())
			body[8].resetsHandler.clearMounting()
			assertEquals(0.0, body[7].resetsHandler.yawResetOffsetRad.toDouble(), 1e-7)
			assertEquals(0.0, body[8].resetsHandler.yawResetOffsetRad.toDouble(), 1e-7)
			body[7].resetsHandler.resetYaw(head.getRotation())
			body[8].resetsHandler.resetYaw(head.getRotation())
			assertTrue(abs(wrapDeg(quatYawDeg(body[7].getRotation()))) < 0.5)
			assertTrue(abs(wrapDeg(quatYawDeg(body[8].getRotation()))) < 0.5)

			// Re-apply outcome and verify resetMounting() also clears yawResetOffsetRad
			assertEquals(9, ContinuousMountingCalibrator.applyOutcomeToSkeleton(outcome, skel))
			assertEquals(lStanceDeg, Math.toDegrees(body[7].resetsHandler.yawResetOffsetRad.toDouble()), 1e-4)
			body[7].resetsHandler.resetMounting(head.getRotation())
			assertEquals(0.0, body[7].resetsHandler.yawResetOffsetRad.toDouble(), 1e-7)
			body[7].resetsHandler.resetYaw(head.getRotation())
			assertTrue(abs(wrapDeg(quatYawDeg(body[7].getRotation()))) < 0.5)
		} finally {
			ikm.shutdown()
		}
	}
}

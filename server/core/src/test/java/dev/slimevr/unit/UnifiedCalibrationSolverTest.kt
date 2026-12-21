package dev.slimevr.unit

import dev.slimevr.config.ArmsResetModes
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.PhysicsProportionsCalibrator
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.BONE_CHEST
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.BONE_HEAD
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.BONE_HIP
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.BONE_HIPS_WIDTH
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.BONE_LOWER_ARM
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.BONE_LOWER_LEG
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.BONE_NECK
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.BONE_SHOULDERS_DISTANCE
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.BONE_SHOULDERS_WIDTH
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.BONE_UPPER_ARM
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.BONE_UPPER_CHEST
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.BONE_UPPER_LEG
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.BONE_WAIST
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.CaptureInput
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.MAX_BODY_SLOTS
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.NUM_BONES
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_CHEST
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_HIP
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_L_FOOT
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_L_SH
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_L_TH
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_L_UA
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_R_FOOT
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_R_SH
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_R_TH
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_R_UA
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_WAIST
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SolveConfig
import dev.slimevr.tracking.processor.ik.buildChainCoresets
import dev.slimevr.tracking.processor.ik.buildMapSolveContext
import dev.slimevr.tracking.processor.ik.captured
import dev.slimevr.tracking.processor.ik.computeLaplacePrecision
import dev.slimevr.tracking.processor.ik.evalPriorResiduals
import dev.slimevr.tracking.processor.ik.globalS1AzimuthInit
import dev.slimevr.tracking.processor.ik.makeMapX0
import dev.slimevr.tracking.processor.ik.prepCtrlPos
import dev.slimevr.tracking.processor.ik.preprocessCapture
import dev.slimevr.tracking.processor.ik.queryLaplaceObs
import dev.slimevr.tracking.processor.ik.sanitizeInternalBonesToBounds
import dev.slimevr.tracking.processor.ik.selectStandAnchor
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.EulerAngles
import io.github.axisangles.ktmath.EulerOrder
import io.github.axisangles.ktmath.Quaternion
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.util.Random
import java.util.concurrent.Callable
import java.util.concurrent.ExecutionException
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Comprehensive unit test suite for [IkMath] Lie-group additions and [UnifiedCalibrationSolver]
 * (Stages 0..4: Rz sparse peeling, centered Bayes-factor role verification, pose-space FPS,
 * Tridiagonal VarPro, Lie-group MAP LM, Huber-White sandwich Laplace, mixed 6-DoF optical gates,
 * Fixed-Bone Auto-Mount invariance, 6T/8T/9T/0-ctrl topologies, and 300 s streaming memory).
 */
class UnifiedCalibrationSolverTest {

	companion object {
		private const val DEG_TO_RAD = PI / 180.0
		private const val RAD_TO_DEG = 180.0 / PI

		private val TRUE_BONES_SUBJECT0 = doubleArrayOf(
			0.115, // HEAD
			0.088, // NECK
			0.180, // UPPER_CHEST
			0.180, // CHEST
			0.220, // WAIST
			0.042, // HIP
			0.415, // UPPER_LEG
			0.485, // LOWER_LEG (tibia ~0.424 + ankle ~0.061)
			0.265, // HIPS_WIDTH
			0.365, // SHOULDERS_WIDTH
			0.092, // SHOULDERS_DISTANCE
			0.310, // UPPER_ARM
			0.285, // LOWER_ARM
		)

		private val DEFAULT_INIT_BONES = doubleArrayOf(
			0.100, 0.080, 0.160, 0.160, 0.200, 0.040, 0.420, 0.500, 0.260, 0.350, 0.080, 0.280, 0.260,
		)

		private fun randomHaarMat3(rng: Random): DoubleArray {
			val qx = rng.nextGaussian()
			val qy = rng.nextGaussian()
			val qz = rng.nextGaussian()
			val qw = rng.nextGaussian()
			val out = DoubleArray(9)
			IkMath.quatToMat3(qx, qy, qz, qw, out, 0)
			return out
		}

		private fun rotX(rad: Double): DoubleArray {
			val out = DoubleArray(9)
			IkMath.so3Exp(rad, 0.0, 0.0, out, 0)
			return out
		}

		private fun rotY(rad: Double): DoubleArray {
			val out = DoubleArray(9)
			IkMath.rotYMat3(rad, out, 0)
			return out
		}

		private fun rotZ(rad: Double): DoubleArray {
			val out = DoubleArray(9)
			IkMath.so3Exp(0.0, 0.0, rad, out, 0)
			return out
		}

		private fun mat3AngDeg(a: DoubleArray, b: DoubleArray): Double {
			var tr = 0.0
			for (i in 0 until 9) tr += a[i] * b[i]
			val c = ((tr - 1.0) * 0.5).coerceIn(-1.0, 1.0)
			return acos(c) * RAD_TO_DEG
		}

		private fun mat3MaxAbsDiff(a: DoubleArray, b: DoubleArray): Double {
			var m = 0.0
			for (i in 0 until 9) m = max(m, abs(a[i] - b[i]))
			return m
		}

		private fun smoothWindow(t: Double, t0: Double, t1: Double, ramp: Double = 0.6): Double {
			if (t <= t0 || t >= t1) return 0.0
			val u0 = ((t - t0) / ramp).coerceIn(0.0, 1.0)
			val u1 = ((t1 - t) / ramp).coerceIn(0.0, 1.0)
			val s0 = u0 * u0 * (3.0 - 2.0 * u0)
			val s1 = u1 * u1 * (3.0 - 2.0 * u1)
			return s0 * s1
		}
	}

	private class SyntheticCapture(
		val input: CaptureInput,
		val trueBones: DoubleArray,
		val trueYFloor: Double,
		val trueRSensorToBone: Array<DoubleArray>,
		val truePhiWorld: DoubleArray,
		val trueEndDrift: DoubleArray,
	)

	/**
	 * Physically consistent rigid-body synthetic capture generator with exact FK closure and
	 * exact 2nd-derivative tracker accelerations (matching `a_p + K_p u_p == a_c + K_c u_c`).
	 */
	private fun generateSyntheticCapture(
		seed: Long = 12345L,
		durSec: Double = 36.0,
		fsHz: Double = 80.0,
		bones: DoubleArray = TRUE_BONES_SUBJECT0,
		yFloorM: Double = 0.0,
		activeSlots: IntArray = intArrayOf(0, 1, 2, 3, 4, 5, 6, 7, 8),
		includeControllers: Boolean = true,
		mountMode: String = "haar", // "identity", "haar", "worstcase"
		yawDriftDeg: Double = 0.0,
		polarityInject: Map<Int, Int> = emptyMap(), // slot -> O24 index
		roleSwaps: List<Pair<Int, Int>> = emptyList(),
		opticalSlots: Set<Int> = emptySet(),
		standOnly: Boolean = false,
		psiBody0Rad: Double = 0.35,
	): SyntheticCapture {
		val rng = Random(seed)
		val n = max(40, (durSec * fsHz).toInt())
		val dt = 1.0 / fsHz
		val tSec = DoubleArray(n) { it * dt }
		val activeSet = activeSlots.toSet()

		val lHead = bones[BONE_HEAD]
		val lNeck = bones[BONE_NECK]
		val lChTot = bones[BONE_UPPER_CHEST] + bones[BONE_CHEST]
		val lWa = bones[BONE_WAIST]
		val lHip = bones[BONE_HIP]
		val wHip = bones[BONE_HIPS_WIDTH]
		val lTh = bones[BONE_UPPER_LEG]
		val lLleg = bones[BONE_LOWER_LEG]
		val hAnk = 0.125 * lLleg
		val lTi = lLleg - hAnk
		val wSh = bones[BONE_SHOULDERS_WIDTH]
		val dSh = bones[BONE_SHOULDERS_DISTANCE]
		val lUa = bones[BONE_UPPER_ARM]
		val lLa = bones[BONE_LOWER_ARM]
		val dEff = sqrt((lLa + 0.13) * (lLa + 0.13) + 0.035 * 0.035)

		// Ground-truth mounting SO(3) & raw-world yaw gauge per slot
		val rSbTrue = Array(MAX_BODY_SLOTS) {
			DoubleArray(9).also { m ->
				m[0] = 1.0
				m[4] = 1.0
				m[8] = 1.0
			}
		}
		val phiWorldTrue = DoubleArray(MAX_BODY_SLOTS)
		val endDriftTrue = DoubleArray(MAX_BODY_SLOTS)
		for (k in activeSlots) {
			rSbTrue[k] = when (mountMode) {
				"identity" -> DoubleArray(9).also { m ->
					m[0] = 1.0
					m[4] = 1.0
					m[8] = 1.0
				}

				"worstcase" -> when (k) {
					SLOT_HIP -> rotY(PI)

					// 180 deg front->back
					SLOT_WAIST -> rotZ(0.5 * PI)

					// 90 deg sideways
					SLOT_L_TH, SLOT_R_TH -> rotX(PI)

					// upside-down thighs
					SLOT_L_SH -> rotY(-0.5 * PI)

					// inner-ankle shin
					SLOT_R_SH -> rotY(+0.5 * PI)

					// inner-ankle shin
					else -> randomHaarMat3(rng)
				}

				else -> randomHaarMat3(rng)
			}
			phiWorldTrue[k] = (rng.nextDouble() * 2.0 - 1.0) * PI
			if (k !in opticalSlots && abs(yawDriftDeg) > 1e-9) {
				val sgn = if (k % 2 == 0) 1.0 else -1.0
				endDriftTrue[k] = sgn * yawDriftDeg * DEG_TO_RAD
			}
		}

		// Realistic 3D sensor attachment positions relative to each segment's proximal/distal origin
		val strapRel = arrayOf(
			doubleArrayOf(0.00, 0.02, -0.09), // HIP (rel to p_hip)
			doubleArrayOf(0.00, 0.10, -0.09), // WAIST (rel to p_wa_bot)
			doubleArrayOf(0.00, 0.18, -0.11), // CHEST (rel to p_ch_bot)
			doubleArrayOf(-0.05, -0.20, -0.06), // L_TH (rel to p_hs_L)
			doubleArrayOf(+0.05, -0.20, -0.06), // R_TH (rel to p_hs_R)
			doubleArrayOf(-0.04, -0.21, -0.05), // L_SH (rel to p_kn_L)
			doubleArrayOf(+0.04, -0.21, -0.05), // R_SH (rel to p_kn_R)
			doubleArrayOf(-0.04, -0.15, 0.02), // L_UA (rel to p_sh_L)
			doubleArrayOf(+0.04, -0.15, 0.02), // R_UA (rel to p_sh_R)
			doubleArrayOf(0.00, -0.02, -0.08), // L_FOOT (rel to p_ank_L)
			doubleArrayOf(0.00, -0.02, -0.08), // R_FOOT (rel to p_ank_R)
		)

		val hmdPos = FloatArray(n * 3)
		val hmdRot = FloatArray(n * 4)
		val rWAll = Array(MAX_BODY_SLOTS) { DoubleArray(n * 9) }
		val pTrkAll = Array(MAX_BODY_SLOTS) { DoubleArray(n * 3) }
		val hasHandL = if (includeControllers) BooleanArray(n) { true } else null
		val hasHandR = if (includeControllers) BooleanArray(n) { true } else null
		val handPosL = if (includeControllers) FloatArray(n * 3) else null
		val handPosR = if (includeControllers) FloatArray(n * 3) else null

		val ryBody = DoubleArray(9)
		val mLoc = DoubleArray(9)
		val rW = Array(MAX_BODY_SLOTS) { DoubleArray(9) }
		val rHmd = DoubleArray(9)
		val v3 = DoubleArray(3)
		val mTmp = DoubleArray(9)

		val ankLBaseX = -0.5 * wHip * cos(psiBody0Rad)
		val ankLBaseZ = +0.5 * wHip * sin(psiBody0Rad)
		val ankYBase = yFloorM + hAnk

		for (i in 0 until n) {
			val t = tSec[i]
			val sHead = if (standOnly) 0.0 else smoothWindow(t, 3.0, 9.0, 0.7)
			val sSquat = if (standOnly) 0.0 else smoothWindow(t, 9.5, 21.0, 0.8)
			val sArm = if (standOnly) 0.0 else smoothWindow(t, 21.5, 30.0, 0.8)
			val sWalk = if (standOnly) 0.0 else smoothWindow(t, 30.5, durSec - 1.5, 0.7)

			// Smooth body yaw during walking phase
			val bodyYaw = psiBody0Rad + sWalk * 0.55 * sin(0.7 * (t - 30.5))
			IkMath.rotYMat3(bodyYaw, ryBody, 0)

			// Realistic multi-depth squats + forward bows (both feet cleanly planted on y_floor)
			val sqWave = sSquat * 0.5 * (1.0 - cos(2.0 * PI * (t - 9.5) / 3.4))
			val bowWave = sSquat * 0.5 * (1.0 - cos(2.0 * PI * (t - 11.2) / 4.3))
			val sideWave = sSquat * sin(2.0 * PI * (t - 9.5) / 5.7)
			val walkPhase = 2.0 * PI * 1.15 * (t - 30.5)

			// Thigh / shin / foot pitches in body frame (deep knee squats up to ~85 deg + torso bows)
			val shPitchL = 0.56 * sqWave + sWalk * 0.35 * sin(walkPhase)
			val shPitchR = 0.56 * sqWave - sWalk * 0.35 * sin(walkPhase)
			val thPitchL = -1.05 * sqWave + sWalk * (-0.30 * sin(walkPhase) - 0.18 * (1.0 - cos(walkPhase)))
			val thPitchR = -1.05 * sqWave + sWalk * (0.30 * sin(walkPhase) - 0.18 * (1.0 + cos(walkPhase)))
			val hipPitch = 0.38 * sqWave + 0.52 * bowWave + sWalk * 0.08 * sin(2.0 * walkPhase)
			val waPitch = 0.48 * sqWave + 0.72 * bowWave + sWalk * 0.06 * sin(2.0 * walkPhase)
			val chPitch = 0.55 * sqWave + 0.85 * bowWave + sWalk * 0.05 * sin(2.0 * walkPhase)
			// Keep pelvis horizontal roll = 0 during planted squats so BOTH ankles stay strictly on y_floor
			val chRoll = sWalk * 0.06 * cos(walkPhase)
			val upperRoll = 0.14 * sideWave
			val hipYaw = sWalk * 0.25 * sin(walkPhase)

			// Build world bone rotations R_W[k] = Ry(bodyYaw) * R_local(k)
			fun setBoneRot(slot: Int, rx: Double, ry: Double, rz: Double) {
				IkMath.so3Exp(rx, ry, rz, mLoc, 0)
				IkMath.mat3Mul(ryBody, 0, mLoc, 0, rW[slot], 0)
				System.arraycopy(rW[slot], 0, rWAll[slot], i * 9, 9)
			}

			setBoneRot(SLOT_HIP, hipPitch, hipYaw, 0.5 * chRoll)
			setBoneRot(SLOT_WAIST, waPitch, 0.5 * hipYaw, 0.75 * chRoll + 0.6 * upperRoll)
			setBoneRot(SLOT_CHEST, chPitch, 0.0, chRoll + upperRoll)
			setBoneRot(SLOT_L_TH, thPitchL, 0.0, 0.0)
			setBoneRot(SLOT_R_TH, thPitchR, 0.0, 0.0)
			setBoneRot(SLOT_L_SH, shPitchL, 0.0, 0.0)
			setBoneRot(SLOT_R_SH, shPitchR, 0.0, 0.0)
			// Feet stay flat during planted squats (zero pitch), pitch gently during walking heel-off/toe-off
			setBoneRot(SLOT_L_FOOT, sWalk * 0.30 * sin(walkPhase - 0.5), 0.0, 0.0)
			setBoneRot(SLOT_R_FOOT, -sWalk * 0.30 * sin(walkPhase - 0.5), 0.0, 0.0)

			// Head orientation: yaw + pitch + roll during calm head-turn phase
			val headYaw = sHead * 0.75 * sin(2.0 * PI * (t - 3.0) / 3.0)
			val headPitch = sHead * 0.45 * sin(2.0 * PI * (t - 3.0) / 2.1) + 0.3 * chPitch
			val headRoll = sHead * 0.25 * sin(2.0 * PI * (t - 3.0) / 2.7)
			IkMath.so3Exp(headPitch, headYaw, headRoll, mLoc, 0)
			IkMath.mat3Mul(ryBody, 0, mLoc, 0, rHmd, 0)
			val qH = IkMath.mat3ToQuat(rHmd, 0)
			hmdRot[i * 4 + 0] = qH.x
			hmdRot[i * 4 + 1] = qH.y
			hmdRot[i * 4 + 2] = qH.z
			hmdRot[i * 4 + 3] = qH.w

			// Upper arm poses (T-pose raise + bent-elbow curls with distinct L/R frequencies)
			val uaAbdL = sArm * (1.25 * (0.5 - 0.5 * cos(2.0 * PI * (t - 21.5) / 4.2))) + sWalk * 0.15 * sin(walkPhase)
			val uaAbdR = sArm * (1.20 * (0.5 - 0.5 * cos(2.0 * PI * (t - 22.3) / 3.5))) - sWalk * 0.15 * sin(walkPhase)
			val uaFlxL = sArm * 0.55 * sin(2.0 * PI * (t - 21.5) / 2.9) + sWalk * 0.30 * sin(walkPhase)
			val uaFlxR = sArm * 0.55 * sin(2.0 * PI * (t - 21.5) / 2.3) - sWalk * 0.30 * sin(walkPhase)
			setBoneRot(SLOT_L_UA, uaFlxL, 0.0, -uaAbdL)
			setBoneRot(SLOT_R_UA, uaFlxR, 0.0, +uaAbdR)

			// Anchor planted left ankle on floor (plus smooth walk translation during sWalk)
			val walkTx = sWalk * 0.45 * sin(0.65 * (t - 30.5))
			val walkTz = sWalk * (-0.55 * (1.0 - cos(0.65 * (t - 30.5))))
			val walkLiftL = sWalk * 0.05 * max(0.0, sin(walkPhase))
			val ankLx = ankLBaseX + walkTx
			val ankLy = ankYBase + walkLiftL
			val ankLz = ankLBaseZ + walkTz

			// Bottom-up FK from L_ANK -> L_KN -> L_HS -> HIP -> WA -> CH -> NECK -> HMD
			val knLx = ankLx + lTi * rW[SLOT_L_SH][1]
			val knLy = ankLy + lTi * rW[SLOT_L_SH][4]
			val knLz = ankLz + lTi * rW[SLOT_L_SH][7]
			val hsLx = knLx + lTh * rW[SLOT_L_TH][1]
			val hsLy = knLy + lTh * rW[SLOT_L_TH][4]
			val hsLz = knLz + lTh * rW[SLOT_L_TH][7]
			val hipX = hsLx + 0.5 * wHip * rW[SLOT_HIP][0]
			val hipY = hsLy + 0.5 * wHip * rW[SLOT_HIP][3]
			val hipZ = hsLz + 0.5 * wHip * rW[SLOT_HIP][6]

			val hsRx = hipX + 0.5 * wHip * rW[SLOT_HIP][0]
			val hsRy = hipY + 0.5 * wHip * rW[SLOT_HIP][3]
			val hsRz = hipZ + 0.5 * wHip * rW[SLOT_HIP][6]
			val knRx = hsRx - lTh * rW[SLOT_R_TH][1]
			val knRy = hsRy - lTh * rW[SLOT_R_TH][4]
			val knRz = hsRz - lTh * rW[SLOT_R_TH][7]
			val ankRx = knRx - lTi * rW[SLOT_R_SH][1]
			val ankRy = knRy - lTi * rW[SLOT_R_SH][4]
			val ankRz = knRz - lTi * rW[SLOT_R_SH][7]

			val waBotX = hipX + lHip * rW[SLOT_HIP][1]
			val waBotY = hipY + lHip * rW[SLOT_HIP][4]
			val waBotZ = hipZ + lHip * rW[SLOT_HIP][7]
			val chBotX = waBotX + lWa * rW[SLOT_WAIST][1]
			val chBotY = waBotY + lWa * rW[SLOT_WAIST][4]
			val chBotZ = waBotZ + lWa * rW[SLOT_WAIST][7]
			val neckX = chBotX + lChTot * rW[SLOT_CHEST][1]
			val neckY = chBotY + lChTot * rW[SLOT_CHEST][4]
			val neckZ = chBotZ + lChTot * rW[SLOT_CHEST][7]

			IkMath.mat3MulVec(rHmd, 0, 0.0, -lNeck, lHead, v3, 0)
			hmdPos[i * 3 + 0] = (neckX - v3[0]).toFloat()
			hmdPos[i * 3 + 1] = (neckY - v3[1]).toFloat()
			hmdPos[i * 3 + 2] = (neckZ - v3[2]).toFloat()

			// Shoulders, elbows, and bent-elbow controller hands
			val shLx = neckX - 0.5 * wSh * rW[SLOT_CHEST][0] - dSh * rW[SLOT_CHEST][1]
			val shLy = neckY - 0.5 * wSh * rW[SLOT_CHEST][3] - dSh * rW[SLOT_CHEST][4]
			val shLz = neckZ - 0.5 * wSh * rW[SLOT_CHEST][6] - dSh * rW[SLOT_CHEST][7]
			val shRx = neckX + 0.5 * wSh * rW[SLOT_CHEST][0] - dSh * rW[SLOT_CHEST][1]
			val shRy = neckY + 0.5 * wSh * rW[SLOT_CHEST][3] - dSh * rW[SLOT_CHEST][4]
			val shRz = neckZ + 0.5 * wSh * rW[SLOT_CHEST][6] - dSh * rW[SLOT_CHEST][7]
			val elLx = shLx - lUa * rW[SLOT_L_UA][1]
			val elLy = shLy - lUa * rW[SLOT_L_UA][4]
			val elLz = shLz - lUa * rW[SLOT_L_UA][7]
			val elRx = shRx - lUa * rW[SLOT_R_UA][1]
			val elRy = shRy - lUa * rW[SLOT_R_UA][4]
			val elRz = shRz - lUa * rW[SLOT_R_UA][7]

			if (includeControllers) {
				val elBendL = 0.25 + sArm * (1.65 * (0.5 - 0.5 * cos(2.0 * PI * (t - 21.5) / 2.2))) + sWalk * 0.45
				val elBendR = 0.25 + sArm * (1.65 * (0.5 - 0.5 * cos(2.0 * PI * (t - 22.1) / 1.85))) + sWalk * 0.45
				IkMath.mat3MulVec(rW[SLOT_L_UA], 0, 0.0, -dEff * cos(elBendL), -dEff * sin(elBendL), v3, 0)
				handPosL!![i * 3 + 0] = (elLx + v3[0]).toFloat()
				handPosL[i * 3 + 1] = (elLy + v3[1]).toFloat()
				handPosL[i * 3 + 2] = (elLz + v3[2]).toFloat()
				IkMath.mat3MulVec(rW[SLOT_R_UA], 0, 0.0, -dEff * cos(elBendR), -dEff * sin(elBendR), v3, 0)
				handPosR!![i * 3 + 0] = (elRx + v3[0]).toFloat()
				handPosR[i * 3 + 1] = (elRy + v3[1]).toFloat()
				handPosR[i * 3 + 2] = (elRz + v3[2]).toFloat()
			}

			// Compute exact 3D tracker world positions p_trk(t) for rigid-body acceleration
			fun writeTrkPos(slot: Int, ax: Double, ay: Double, az: Double) {
				val sr = strapRel[slot]
				IkMath.mat3MulVec(rW[slot], 0, sr[0], sr[1], sr[2], v3, 0)
				pTrkAll[slot][i * 3 + 0] = ax + v3[0]
				pTrkAll[slot][i * 3 + 1] = ay + v3[1]
				pTrkAll[slot][i * 3 + 2] = az + v3[2]
			}
			writeTrkPos(SLOT_HIP, hipX, hipY, hipZ)
			writeTrkPos(SLOT_WAIST, waBotX, waBotY, waBotZ)
			writeTrkPos(SLOT_CHEST, chBotX, chBotY, chBotZ)
			writeTrkPos(SLOT_L_TH, hsLx, hsLy, hsLz)
			writeTrkPos(SLOT_R_TH, hsRx, hsRy, hsRz)
			writeTrkPos(SLOT_L_SH, knLx, knLy, knLz)
			writeTrkPos(SLOT_R_SH, knRx, knRy, knRz)
			writeTrkPos(SLOT_L_UA, shLx, shLy, shLz)
			writeTrkPos(SLOT_R_UA, shRx, shRy, shRz)
			writeTrkPos(SLOT_L_FOOT, ankLx, ankLy, ankLz)
			writeTrkPos(SLOT_R_FOOT, ankRx, ankRy, ankRz)
		}

		// Pack raw streams with arbitrary SO(3) mountings, world yaw, drift, polarity faults, and optical gates
		val kSlots = MAX_BODY_SLOTS
		val qRaw = FloatArray(n * kSlots * 4)
		val aRaw = FloatArray(n * kSlots * 3)
		val connMask = IntArray(n)
		val isImu = BooleanArray(kSlots) { it !in opticalSlots }
		val hasAccel = BooleanArray(kSlots) { it !in opticalSlots }

		var maskAll = 0
		for (k in activeSlots) maskAll = maskAll or (1 shl k)
		connMask.fill(maskAll)

		val aWorld = DoubleArray(n * 3)
		val rRawMat = DoubleArray(9)
		val ryGauge = DoubleArray(9)
		val aPcb = DoubleArray(3)
		val aPcbBug = DoubleArray(3)
		val invDt2 = 1.0 / (dt * dt)

		for (k in activeSlots) {
			val pk = pTrkAll[k]
			// Exact central 2nd difference for world linear acceleration
			for (i in 1 until n - 1) {
				for (c in 0 until 3) {
					aWorld[i * 3 + c] = (pk[(i + 1) * 3 + c] - 2.0 * pk[i * 3 + c] + pk[(i - 1) * 3 + c]) * invDt2
				}
			}
			System.arraycopy(aWorld, 3, aWorld, 0, 3)
			System.arraycopy(aWorld, (n - 2) * 3, aWorld, (n - 1) * 3, 3)

			val o24Bug = polarityInject[k] ?: IkMath.O24_IDX_IDENTITY
			val optical = k in opticalSlots
			val rSb = rSbTrue[k]

			for (i in 0 until n) {
				val frac = i.toDouble() / max(1, n - 1).toDouble()
				// R_raw(t) = Ry(-phiWorldTrue + endDriftTrue * frac) * R_W(t) * R_sb^T
				val gaugeYaw = -phiWorldTrue[k] + endDriftTrue[k] * frac
				IkMath.rotYMat3(gaugeYaw, ryGauge, 0)
				IkMath.mat3Mul(ryGauge, 0, rWAll[k], i * 9, mTmp, 0)
				IkMath.mat3MulTransB(mTmp, 0, rSb, 0, rRawMat, 0)
				val qR = IkMath.mat3ToQuat(rRawMat, 0)
				val qOff = (i * kSlots + k) * 4
				qRaw[qOff + 0] = qR.x
				qRaw[qOff + 1] = qR.y
				qRaw[qOff + 2] = qR.z
				qRaw[qOff + 3] = qR.w

				val aOff = (i * kSlots + k) * 3
				if (optical) {
					aRaw[aOff + 0] = 0f
					aRaw[aOff + 1] = 0f
					aRaw[aOff + 2] = 0f
				} else {
					IkMath.mat3MulVec(ryGauge, 0, aWorld[i * 3], aWorld[i * 3 + 1], aWorld[i * 3 + 2], v3, 0)
					if (o24Bug != IkMath.O24_IDX_IDENTITY) {
						IkMath.mat3MulTransVec(rRawMat, 0, v3[0], v3[1], v3[2], aPcb, 0)
						IkMath.mat3MulVec(IkMath.OCTAHEDRAL_O24_MATS, o24Bug * 9, aPcb[0], aPcb[1], aPcb[2], aPcbBug, 0)
						IkMath.mat3MulVec(rRawMat, 0, aPcbBug[0], aPcbBug[1], aPcbBug[2], v3, 0)
					}
					aRaw[aOff + 0] = v3[0].toFloat()
					aRaw[aOff + 1] = v3[1].toFloat()
					aRaw[aOff + 2] = v3[2].toFloat()
				}
			}
		}

		// Apply requested role swaps to raw streams
		for ((a, b) in roleSwaps) {
			for (i in 0 until n) {
				val qaOff = (i * kSlots + a) * 4
				val qbOff = (i * kSlots + b) * 4
				for (c in 0 until 4) {
					val tmp = qRaw[qaOff + c]
					qRaw[qaOff + c] = qRaw[qbOff + c]
					qRaw[qbOff + c] = tmp
				}
				val aaOff = (i * kSlots + a) * 3
				val abOff = (i * kSlots + b) * 3
				for (c in 0 until 3) {
					val tmp = aRaw[aaOff + c]
					aRaw[aaOff + c] = aRaw[abOff + c]
					aRaw[abOff + c] = tmp
				}
			}
			val tmpImu = isImu[a]
			isImu[a] = isImu[b]
			isImu[b] = tmpImu
			val tmpAcc = hasAccel[a]
			hasAccel[a] = hasAccel[b]
			hasAccel[b] = tmpAcc
		}

		val input = CaptureInput(
			nFrames = n,
			kSlots = kSlots,
			tSec = tSec,
			hmdPos = hmdPos,
			hmdRot = hmdRot,
			connMask = connMask,
			freshMask = connMask,
			qRaw = qRaw.captured(),
			aRaw = aRaw.captured(),
			hasHandL = hasHandL,
			handPosL = handPosL,
			hasHandR = hasHandR,
			handPosR = handPosR,
			isImu = isImu,
			hasAcceleration = hasAccel,
		)
		return SyntheticCapture(input, bones, yFloorM, rSbTrue, phiWorldTrue, endDriftTrue)
	}

	// -----------------------------------------------------------------------
	// Test 1: Exact SO(3) Algebraic Collapse (< 1e-12) + IkMath Primitives
	// -----------------------------------------------------------------------

	@Test
	fun testExactSo3AlgebraicCollapseAndIkMathPrimitives() {
		// 1. Verify O_24 group invariants: 24 distinct proper rotations with det = +1 and M^T M = I
		assertEquals("I", IkMath.OCTAHEDRAL_O24_LABELS[IkMath.O24_IDX_IDENTITY])
		assertEquals("Rx180", IkMath.OCTAHEDRAL_O24_LABELS[IkMath.O24_IDX_RX180])
		assertEquals("Ry180", IkMath.OCTAHEDRAL_O24_LABELS[IkMath.O24_IDX_RY180])
		assertEquals("Rz180", IkMath.OCTAHEDRAL_O24_LABELS[IkMath.O24_IDX_RZ180])
		val seenKeys = HashSet<String>()
		val prod = DoubleArray(9)
		for (o in 0 until IkMath.O24_COUNT) {
			val off = o * 9
			IkMath.mat3MulTransA(IkMath.OCTAHEDRAL_O24_MATS, off, IkMath.OCTAHEDRAL_O24_MATS, off, prod, 0)
			assertEquals(0.0, mat3MaxAbsDiff(prod, doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)), 1e-14)
			val m = IkMath.OCTAHEDRAL_O24_MATS
			val det = m[off + 0] *
				(m[off + 4] * m[off + 8] - m[off + 5] * m[off + 7]) -
				m[off + 1] *
				(m[off + 3] * m[off + 8] - m[off + 5] * m[off + 6]) +
				m[off + 2] *
				(m[off + 3] * m[off + 7] - m[off + 4] * m[off + 6])
			assertEquals(1.0, det, 1e-14)
			seenKeys.add((0 until 9).joinToString(",") { m[off + it].toInt().toString() })
		}
		assertEquals(24, seenKeys.size)

		// 2. Verify so3Exp / so3Log roundtrip across small, general, and near-pi angles
		val rng = Random(2026L)
		val rRec = DoubleArray(9)
		val logV = DoubleArray(3)
		for (trial in 0 until 50) {
			val rTrue = when (trial) {
				0 -> rotX(1e-7)
				1 -> rotY(PI - 1e-5)
				2 -> rotX(PI)
				3 -> rotZ(PI)
				else -> randomHaarMat3(rng)
			}
			IkMath.so3Log(rTrue, 0, logV, 0)
			IkMath.so3Exp(logV[0], logV[1], logV[2], rRec, 0)
			assertTrue(mat3MaxAbsDiff(rTrue, rRec) < 1e-12, "so3Log/Exp trial $trial err=${mat3MaxAbsDiff(rTrue, rRec)}")
		}

		// 3. Verify strictSpd Cholesky rejects indefinite matrix while default mode stays backward-compatible
		val indef = doubleArrayOf(1.0, 2.0, 2.0, 1.0)
		val rhs2 = doubleArrayOf(1.0, 1.0)
		val xOut2 = DoubleArray(2)
		val lOut2 = DoubleArray(4)
		assertFalse(IkMath.solveSpdCholeskyInPlace(2, indef, rhs2, xOut2, lOut2, regEps = 1e-12, strictSpd = true))
		assertTrue(IkMath.solveSpdCholeskyInPlace(2, indef, rhs2, xOut2, lOut2, regEps = 1e-12, strictSpd = false))

		// 4. Verify exact < 1e-12 FP64 algebraic collapse across 100 Haar SO(3) + slouch + stance yaw + drift!
		val rSb = DoubleArray(9)
		val rStandEff = DoubleArray(9)
		val ryPhi = DoubleArray(9)
		val rRawT = DoubleArray(9)
		val rTilde = DoubleArray(9)
		val ryMount = DoubleArray(9)
		val dRst = DoubleArray(9)
		val rTarget = DoubleArray(9)
		val rBridge = DoubleArray(9)
		val tmp1 = DoubleArray(9)
		val tmp2 = DoubleArray(9)
		var maxErrFp64 = 0.0
		for (trial in 0 until 100) {
			val rRaw0 = randomHaarMat3(rng)
			val rRawMotion = randomHaarMat3(rng)
			val psi0 = (rng.nextDouble() * 2.0 - 1.0) * PI
			val phiWorld = (rng.nextDouble() * 2.0 - 1.0) * PI
			val stanceDy = (rng.nextDouble() * 2.0 - 1.0) * 0.6
			val slouchDx = (rng.nextDouble() * 2.0 - 1.0) * 0.25
			val slouchDz = (rng.nextDouble() * 2.0 - 1.0) * 0.25
			val endDrift = (rng.nextDouble() * 2.0 - 1.0) * 0.5

			val alphaEff = UnifiedCalibrationSolver.computeStandCanonicalMount(
				rRaw0 = rRaw0,
				psiBody0 = psi0,
				phiWorld = phiWorld,
				stanceDy = stanceDy,
				slouchDx = slouchDx,
				slouchDz = slouchDz,
				outRSensorToBone9 = rSb,
				outRRawStandEff9 = rStandEff,
			)
			val mountPhiRad = -alphaEff
			val hmdYawStandEff = psi0 - endDrift

			// Ground-truth Unified SysID trajectory:
			// R_target = Ry(phiWorld - endDrift) * R_raw(t) * R_raw0^T * Ry(psi0 + stanceDy - phiWorld) * exp([dx, 0, dz])
			IkMath.mat3Mul(rRawMotion, 0, rRaw0, 0, rRawT, 0)
			IkMath.mat3MulTransB(rRawT, 0, rRaw0, 0, rTilde, 0)
			IkMath.rotYMat3(phiWorld - endDrift, ryPhi, 0)
			IkMath.rotYMat3(psi0 + stanceDy - phiWorld, ryMount, 0)
			IkMath.so3Exp(slouchDx, 0.0, slouchDz, dRst, 0)
			IkMath.mat3Mul(ryPhi, 0, rTilde, 0, tmp1, 0)
			IkMath.mat3Mul(tmp1, 0, ryMount, 0, tmp2, 0)
			IkMath.mat3Mul(tmp2, 0, dRst, 0, rTarget, 0)

			// Bridge formula executed by TrackerResetsHandler.applyContinuousMountingFromStand:
			// R_bridge = Ry(hmdYawStandEff + mountPhiRad) * R_raw(t) * R_standEff^T * Ry(-mountPhiRad)
			IkMath.rotYMat3(hmdYawStandEff + mountPhiRad, tmp1, 0)
			IkMath.mat3Mul(tmp1, 0, rRawT, 0, tmp2, 0)
			IkMath.mat3MulTransB(tmp2, 0, rStandEff, 0, tmp1, 0)
			IkMath.rotYMat3(-mountPhiRad, ryMount, 0)
			IkMath.mat3Mul(tmp1, 0, ryMount, 0, rBridge, 0)

			maxErrFp64 = max(maxErrFp64, mat3MaxAbsDiff(rTarget, rBridge))

			// Also verify direct live TrackerResetsHandler.applyContinuousMountingFromStand (FP32) on first 10 trials!
			if (trial < 10) {
				val trk = Tracker(
					device = null,
					id = 100 + trial,
					name = "TestTrk$trial",
					trackerPosition = TrackerPosition.LEFT_UPPER_LEG,
					hasRotation = true,
					allowReset = true,
					allowMounting = true,
					usesTimeout = false,
				).apply {
					status = TrackerStatus.OK
				}
				// Arbitrary non-identity static mounting preset
				trk.resetsHandler.mountingOrientation = EulerAngles(EulerOrder.YZX, 0.3f, 1.7f, -0.5f).toQuaternion()
				trk.resetsHandler.applyContinuousMountingFromStand(
					qRawStand = IkMath.mat3ToQuat(rStandEff, 0),
					hmdYawStandRad = hmdYawStandEff.toFloat(),
					mountPhiRad = mountPhiRad.toFloat(),
				)
				val qRawT = IkMath.mat3ToQuat(rRawT, 0)
				val qAdj = trk.resetsHandler.getReferenceAdjustedDriftRotationFrom(qRawT)
				val rAdj = DoubleArray(9)
				IkMath.quatToMat3(qAdj, rAdj, 0)
				val angErr = mat3AngDeg(rTarget, rAdj)
				assertTrue(angErr < 0.01, "TrackerResetsHandler FP32 bridge err=$angErr deg on trial $trial")
			}
		}
		assertTrue(maxErrFp64 < 1e-12, "Algebraic SO(3) collapse maxErrFp64=$maxErrFp64")
	}

	// -----------------------------------------------------------------------
	// Test 2: Full Synthetic Recovery (Bones + Haar/Worst SO(3) + Floor + uHat + Drift)
	// -----------------------------------------------------------------------

	private fun <T> runParallelIndexed(count: Int, task: (Int) -> T): List<T> {
		val poolSize = min(count, Runtime.getRuntime().availableProcessors().coerceIn(2, 4))
		val exec = Executors.newFixedThreadPool(poolSize)
		var completedNormally = false
		try {
			val futures = (0 until count).map { idx ->
				exec.submit(Callable { task(idx) })
			}
			val results = ArrayList<T>(count)
			for (fut in futures) {
				try {
					results.add(fut.get())
				} catch (e: ExecutionException) {
					throw (e.cause ?: e)
				}
			}
			completedNormally = true
			return results
		} finally {
			if (completedNormally) {
				exec.shutdown()
			} else {
				exec.shutdownNow()
			}
			exec.awaitTermination(30L, TimeUnit.SECONDS)
		}
	}

	@Test
	fun testFullSyntheticRecoveryAcrossSo3FloorOffsetsAndDrift() {
		// Execute all 4 independent synthetic solves (2A Haar+drift + 2B three worst-case floor offsets)
		// in parallel on a bounded pool and collect deterministically by index before asserting.
		val floorOffsets = doubleArrayOf(-0.15, +0.15, +0.60)
		val outcomes = runParallelIndexed(1 + floorOffsets.size) { idx ->
			val syn = if (idx == 0) {
				// 2A: Haar SO(3) + 20 deg yaw drift + y_floor = 0 cm
				generateSyntheticCapture(
					seed = 101L,
					yFloorM = 0.0,
					mountMode = "haar",
					yawDriftDeg = 20.0,
				)
			} else {
				// 2B: Worst-case SO(3) (upside-down thighs, sideways waist, 180-deg hip, inner-ankle shins)
				// across y_floor = -15, +15, +60 cm
				generateSyntheticCapture(
					seed = 202L,
					yFloorM = floorOffsets[idx - 1],
					mountMode = "worstcase",
					yawDriftDeg = 0.0,
				)
			}
			val res = UnifiedCalibrationSolver.solve(
				syn.input,
				SolveConfig(fixedBoneLengths = false, initialBoneLengthsM = DEFAULT_INIT_BONES),
			)
			syn to res
		}

		// 2A: Haar SO(3) + 20 deg yaw drift + y_floor = 0 cm
		val (synHaar, resHaar) = outcomes[0]
		assertTrue(resHaar.solved, resHaar.message)
		val trueEye = TRUE_BONES_SUBJECT0[BONE_NECK] +
			TRUE_BONES_SUBJECT0[BONE_UPPER_CHEST] +
			TRUE_BONES_SUBJECT0[BONE_CHEST] +
			TRUE_BONES_SUBJECT0[BONE_WAIST] +
			TRUE_BONES_SUBJECT0[BONE_HIP] +
			TRUE_BONES_SUBJECT0[BONE_UPPER_LEG] +
			TRUE_BONES_SUBJECT0[BONE_LOWER_LEG]
		assertEquals(trueEye, resHaar.eyeHeightM, 0.025, "Haar eyeHeight mismatch")
		assertEquals(0.0, resHaar.yFloorM, 0.025, "Haar yFloor mismatch")
		assertEquals(TRUE_BONES_SUBJECT0[BONE_HEAD], resHaar.boneLengthsM[BONE_HEAD], 0.020)
		assertEquals(TRUE_BONES_SUBJECT0[BONE_UPPER_LEG], resHaar.boneLengthsM[BONE_UPPER_LEG], 0.025)
		assertEquals(TRUE_BONES_SUBJECT0[BONE_LOWER_LEG], resHaar.boneLengthsM[BONE_LOWER_LEG], 0.030)
		assertEquals(TRUE_BONES_SUBJECT0[BONE_UPPER_ARM], resHaar.boneLengthsM[BONE_UPPER_ARM], 0.030)
		assertEquals(TRUE_BONES_SUBJECT0[BONE_LOWER_ARM], resHaar.boneLengthsM[BONE_LOWER_ARM], 0.030)
		assertTrue(resHaar.armsSolved)
		assertNotNull(resHaar.strapWarmStart)
		assertTrue(resHaar.strapWarmStart!!.size >= 6)
		// Verify arbitrary SO(3) mounting accuracy across torso & legs under severe 20 deg/36s drift:
		// median across torso+legs < 2.0 deg (matching Blueprint m3D), observable-yaw slots < 6.0 deg
		val haarErrs = intArrayOf(SLOT_HIP, SLOT_WAIST, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH)
			.map { k -> k to mat3AngDeg(synHaar.trueRSensorToBone[k], resHaar.rSensorToBone[k]) }
		val medHaarErr = haarErrs.map { it.second }.sorted()[haarErrs.size / 2]
		assertTrue(medHaarErr < 2.0, "Haar+drift median SO(3) mount err=$medHaarErr deg")
		for ((k, errDeg) in haarErrs) {
			if (k != SLOT_WAIST) {
				assertTrue(errDeg < 6.0, "Haar+drift slot $k mount err=$errDeg deg")
			}
		}
		assertEquals(0, resHaar.accelPolarityQuarantinedMask)
		assertTrue(resHaar.swapCandidates.isEmpty())

		// 2B: Worst-case SO(3) across y_floor = -15, +15, +60 cm (asserted in deterministic index order)
		for (fIdx in floorOffsets.indices) {
			val flM = floorOffsets[fIdx]
			val (synFl, resFl) = outcomes[1 + fIdx]
			assertTrue(resFl.solved)
			assertEquals(flM, resFl.yFloorM, 0.030, "yFloor=${flM}m recovered=${resFl.yFloorM}m")
			assertEquals(trueEye, resFl.eyeHeightM, 0.030, "eyeHeight at yFloor=${flM}m")
			assertTrue(resFl.floorMismatchDetected, "Expected floorMismatchDetected at yFloor=${flM}m")
			for (k in intArrayOf(SLOT_HIP, SLOT_WAIST, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH)) {
				val errDeg = mat3AngDeg(synFl.trueRSensorToBone[k], resFl.rSensorToBone[k])
				assertTrue(errDeg < 4.0, "Worst-case SO(3) slot $k at fl=$flM err=$errDeg deg")
			}
		}
	}

	// -----------------------------------------------------------------------
	// Test 3: Stage 0 O_24 Sparse Peeling (HIP & L_TH Rz180 caught, 0 WAIST FP!)
	// -----------------------------------------------------------------------

	@Test
	fun testStage0O24SparsePeelingNoNeighborContagion() {
		// 3A: Inject Rz(180) onto HIP hub (must catch HIP, 0 FP on WAIST or any other slot)
		val synHipBug = generateSyntheticCapture(
			seed = 301L,
			mountMode = "haar",
			polarityInject = mapOf(SLOT_HIP to IkMath.O24_IDX_RZ180),
		)
		val resHipBug = UnifiedCalibrationSolver.solve(
			synHipBug.input,
			SolveConfig(fixedBoneLengths = false, initialBoneLengthsM = DEFAULT_INIT_BONES),
		)
		assertTrue(resHipBug.solved)
		assertEquals(IkMath.O24_IDX_RZ180, resHipBug.accelPolarityO24Idx[SLOT_HIP], "HIP Rz180 must be detected")
		assertEquals(IkMath.O24_IDX_IDENTITY, resHipBug.accelPolarityO24Idx[SLOT_WAIST], "Zero WAIST contagion FP")
		assertEquals(1 shl SLOT_HIP, resHipBug.accelPolarityFaultMask, "Only HIP bit set in fault mask")
		assertEquals(0, resHipBug.accelPolarityQuarantinedMask, "Auto-compensated HIP must NOT be quarantined")
		assertEquals(1, resHipBug.accelPolarityFaults.size)
		assertEquals("Rz180", resHipBug.accelPolarityFaults[0].label)
		// Auto-compensated HIP edges remain valid in strapWarmStart once polarity is compensated
		val ws = resHipBug.strapWarmStart
		assertNotNull(ws, "Auto-compensated HIP must keep warm-start straps")
		assertTrue(ws!!.containsKey("HIP->L_TH") || ws.containsKey("HIP->WAIST"))

		// 3A-q: Quarantine mode must set accelPolarityQuarantinedMask and omit HIP edges from warm-start
		val resHipQuar = UnifiedCalibrationSolver.solve(
			synHipBug.input,
			SolveConfig(
				fixedBoneLengths = false,
				initialBoneLengthsM = DEFAULT_INIT_BONES,
				polarityMode = "quarantine",
				enableRoleVerification = false,
			),
		)
		assertTrue(resHipQuar.solved)
		assertEquals(1 shl SLOT_HIP, resHipQuar.accelPolarityQuarantinedMask, "Quarantine mode must set HIP bit")
		val wsQ = resHipQuar.strapWarmStart
		if (wsQ != null) {
			assertFalse(wsQ.containsKey("HIP->WAIST"))
			assertFalse(wsQ.containsKey("HIP->L_TH"))
			assertFalse(wsQ.containsKey("HIP->R_TH"))
		}

		// 3B: Inject Rz(180) onto BOTH HIP and L_TH simultaneously -> peeling catches both with 0 WAIST FP!
		val synDual = generateSyntheticCapture(
			seed = 302L,
			mountMode = "haar",
			polarityInject = mapOf(
				SLOT_HIP to IkMath.O24_IDX_RZ180,
				SLOT_L_TH to IkMath.O24_IDX_RZ180,
			),
		)
		val resDual = UnifiedCalibrationSolver.solve(
			synDual.input,
			SolveConfig(fixedBoneLengths = false, initialBoneLengthsM = DEFAULT_INIT_BONES),
		)
		assertEquals(IkMath.O24_IDX_RZ180, resDual.accelPolarityO24Idx[SLOT_HIP])
		assertEquals(IkMath.O24_IDX_RZ180, resDual.accelPolarityO24Idx[SLOT_L_TH])
		assertEquals(IkMath.O24_IDX_IDENTITY, resDual.accelPolarityO24Idx[SLOT_WAIST], "Zero WAIST FP on dual peel")
		assertEquals((1 shl SLOT_HIP) or (1 shl SLOT_L_TH), resDual.accelPolarityFaultMask)
		assertEquals(0, resDual.accelPolarityQuarantinedMask)
	}

	// -----------------------------------------------------------------------
	// Test 4: Stage 1 Role Swap Recovery (L<->R, HIP<->WAIST, L_UA<->R_UA + Static 0 FP)
	// -----------------------------------------------------------------------

	@Test
	fun testStage1RoleSwapRecoveryAndStaticZeroFp() {
		// 4A: HIP <-> WAIST + L_UA <-> R_UA simultaneous swaps under Haar SO(3)
		val synSwapped = generateSyntheticCapture(
			seed = 401L,
			mountMode = "haar",
			roleSwaps = listOf(SLOT_HIP to SLOT_WAIST, SLOT_L_UA to SLOT_R_UA),
		)
		val resSwapped = UnifiedCalibrationSolver.solve(
			synSwapped.input,
			SolveConfig(fixedBoneLengths = false, initialBoneLengthsM = DEFAULT_INIT_BONES),
		)
		assertTrue(resSwapped.solved)
		assertEquals(SLOT_WAIST, resSwapped.predictedSlots[SLOT_HIP], "Raw HIP stream belongs to WAIST")
		assertEquals(SLOT_HIP, resSwapped.predictedSlots[SLOT_WAIST], "Raw WAIST stream belongs to HIP")
		assertEquals(SLOT_R_UA, resSwapped.predictedSlots[SLOT_L_UA], "Raw L_UA stream belongs to R_UA")
		assertEquals(SLOT_L_UA, resSwapped.predictedSlots[SLOT_R_UA], "Raw R_UA stream belongs to L_UA")
		assertTrue(resSwapped.swapCandidates.isNotEmpty())

		// 4B: L_TH <-> R_TH leg swap (single-leg cross swap)
		val synLegSwap = generateSyntheticCapture(
			seed = 402L,
			mountMode = "haar",
			roleSwaps = listOf(SLOT_L_TH to SLOT_R_TH),
		)
		val resLegSwap = UnifiedCalibrationSolver.solve(
			synLegSwap.input,
			SolveConfig(fixedBoneLengths = false, initialBoneLengthsM = DEFAULT_INIT_BONES),
		)
		assertEquals(SLOT_R_TH, resLegSwap.predictedSlots[SLOT_L_TH])
		assertEquals(SLOT_L_TH, resLegSwap.predictedSlots[SLOT_R_TH])

		// 4C: Static stand-only capture MUST have 0 role swap FP!
		val synStatic = generateSyntheticCapture(
			seed = 403L,
			durSec = 10.0,
			mountMode = "haar",
			standOnly = true,
		)
		val resStatic = UnifiedCalibrationSolver.solve(
			synStatic.input,
			SolveConfig(fixedBoneLengths = false, initialBoneLengthsM = DEFAULT_INIT_BONES),
		)
		assertTrue(resStatic.solved)
		assertTrue(resStatic.swapCandidates.isEmpty(), "Static stand-only must have 0 swap FP, got ${resStatic.swapCandidates}")
		for (k in 0 until 9) {
			assertEquals(k, resStatic.predictedSlots[k])
		}
	}

	// -----------------------------------------------------------------------
	// Test 5: Zero-Reject Soft Priors (Stand-Only Capture)
	// -----------------------------------------------------------------------

	@Test
	fun testZeroRejectSoftPriorsOnStandOnlyCapture() {
		val synStand = generateSyntheticCapture(
			seed = 501L,
			durSec = 10.0,
			mountMode = "haar",
			standOnly = true,
			includeControllers = false,
		)
		val res = UnifiedCalibrationSolver.solve(
			synStand.input,
			SolveConfig(fixedBoneLengths = false, initialBoneLengthsM = DEFAULT_INIT_BONES),
		)
		assertTrue(res.solved, "Zero-reject MAP must succeed on stand-only capture")
		for (j in 0 until NUM_BONES) {
			assertTrue(res.boneLengthsM[j].isFinite() && res.boneLengthsM[j] > 0.0, "Bone $j finite positive")
			assertTrue(res.boneSigmaM[j].isFinite() && res.boneSigmaM[j] > 0.0, "Bone $j sigma finite positive")
			assertTrue(res.boneGamma[j] in 0.0..1.0, "Bone $j gamma in [0, 1]")
		}
		assertTrue(res.eyeHeightM.isFinite() && abs(res.eyeHeightM - res.hmdStandYM) < 0.08)
		// Unexcited leg & arm proportion gammas must honestly reflect low information
		assertTrue(res.boneGamma[BONE_UPPER_LEG] < 0.35, "Stand-only upperLeg gamma=${res.boneGamma[BONE_UPPER_LEG]}")
		assertTrue(res.boneGamma[BONE_UPPER_ARM] < 0.20, "Stand-only upperArm gamma=${res.boneGamma[BONE_UPPER_ARM]}")
		assertFalse(res.armsSolved)
	}

	// -----------------------------------------------------------------------
	// Test 6: Mixed 6-DoF Optical Tracker Gate (isImu = false, accel = 0)
	// -----------------------------------------------------------------------

	@Test
	fun testMixedSixDofOpticalTrackerSafety() {
		// HIP and L_SH are external 6-DoF Vive/Tundra trackers (isImu=false, accel=(0,0,0), zero drift),
		// while remaining 7 slots are IMUs with 15 deg yaw drift and Haar SO(3) mounts!
		val opticalSet = setOf(SLOT_HIP, SLOT_L_SH)
		val synMixed = generateSyntheticCapture(
			seed = 601L,
			mountMode = "haar",
			yawDriftDeg = 15.0,
			opticalSlots = opticalSet,
		)
		val res = UnifiedCalibrationSolver.solve(
			synMixed.input,
			SolveConfig(fixedBoneLengths = false, initialBoneLengthsM = DEFAULT_INIT_BONES),
		)
		assertTrue(res.solved)
		// Optical trackers MUST NEVER be quarantined or drift-fitted!
		for (optSlot in opticalSet) {
			assertEquals(IkMath.O24_IDX_IDENTITY, res.accelPolarityO24Idx[optSlot], "Optical slot $optSlot false polarity")
			assertEquals(0, res.accelPolarityQuarantinedMask and (1 shl optSlot), "Optical slot $optSlot quarantined")
			assertEquals(0.0, res.endDriftRad[optSlot], 1e-12, "Optical slot $optSlot must have exact 0.0 drift")
			val errDeg = mat3AngDeg(synMixed.trueRSensorToBone[optSlot], res.rSensorToBone[optSlot])
			assertTrue(errDeg < 5.0, "Optical slot $optSlot SO(3) mount err=$errDeg deg")
		}
		assertTrue(res.swapCandidates.isEmpty(), "Mixed optical capture must not produce false accel swaps")
		assertEquals(0.0, res.yFloorM, 0.030)
		for (j in 0 until NUM_BONES) assertTrue(res.boneLengthsM[j].isFinite())
	}

	// -----------------------------------------------------------------------
	// Test 7: Fixed-Bone Auto-Mount Mode (Exact 0.000000 cm Bone Invariance)
	// -----------------------------------------------------------------------

	@Test
	fun testFixedBoneAutoMountExactInvarianceAndSo3Recovery() {
		val syn = generateSyntheticCapture(
			seed = 701L,
			yFloorM = 0.60,
			mountMode = "worstcase",
			yawDriftDeg = 0.0,
		)
		val res = UnifiedCalibrationSolver.solve(
			syn.input,
			SolveConfig(
				fixedBoneLengths = true,
				initialBoneLengthsM = TRUE_BONES_SUBJECT0.copyOf(),
			),
		)
		assertTrue(res.solved)
		assertEquals("fixed_bones_automount", res.floorBranch)
		// Exact bit-identical 0.000000 cm bone invariance!
		for (j in 0 until NUM_BONES) {
			assertEquals(0.0, abs(res.boneLengthsM[j] - TRUE_BONES_SUBJECT0[j]), 0.0, "Bone $j drifted in fixed mode")
		}
		// Sub-degree arbitrary SO(3) mounting recovery + accurate +60 cm floor recovery
		assertEquals(0.60, res.yFloorM, 0.015, "Fixed-bone +60 cm floor error")
		for (k in intArrayOf(SLOT_HIP, SLOT_WAIST, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH)) {
			val errDeg = mat3AngDeg(syn.trueRSensorToBone[k], res.rSensorToBone[k])
			assertTrue(errDeg < 1.5, "Fixed-bone worst-case SO(3) slot $k err=$errDeg deg")
		}
	}

	// -----------------------------------------------------------------------
	// Test 8: Topologies (0-Controller, 6T with w_6t, and 8T = 6T + 2 Feet)
	// -----------------------------------------------------------------------

	@Test
	fun testZeroControllerSixTAndEightTWithFeetTopologies() {
		// 8A: 0-controller 9T
		val syn0Ctrl = generateSyntheticCapture(
			seed = 801L,
			mountMode = "haar",
			includeControllers = false,
		)
		val res0Ctrl = UnifiedCalibrationSolver.solve(
			syn0Ctrl.input,
			SolveConfig(fixedBoneLengths = false, initialBoneLengthsM = DEFAULT_INIT_BONES),
		)
		assertTrue(res0Ctrl.solved)
		assertFalse(res0Ctrl.armsSolved)
		assertEquals(0, res0Ctrl.armFrames)
		assertEquals(0.0, res0Ctrl.yFloorM, 0.030)

		// 8B: 6T (HIP, CHEST, L_TH, R_TH, L_SH, R_SH; no WAIST, no arms)
		val slots6T = intArrayOf(SLOT_HIP, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH)
		val syn6T = generateSyntheticCapture(
			seed = 802L,
			activeSlots = slots6T,
			includeControllers = false,
			mountMode = "haar",
			yFloorM = 0.15,
		)
		val res6T = UnifiedCalibrationSolver.solve(
			syn6T.input,
			SolveConfig(fixedBoneLengths = false, initialBoneLengthsM = DEFAULT_INIT_BONES),
		)
		assertTrue(res6T.solved)
		assertTrue(res6T.w6t in 0.40..0.92, "6T w_6t out of bounds: ${res6T.w6t}")
		assertEquals(0.15, res6T.yFloorM, 0.035, "6T +15 cm floor mismatch")
		assertFalse(res6T.connected[SLOT_WAIST])
		for (k in slots6T) {
			assertTrue(res6T.connected[k])
			val errDeg = mat3AngDeg(syn6T.trueRSensorToBone[k], res6T.rSensorToBone[k])
			assertTrue(errDeg < 5.0, "6T slot $k mount err=$errDeg deg")
		}

		// 8C: 8T (6T + LEFT_FOOT + RIGHT_FOOT)
		val slots8T = intArrayOf(SLOT_HIP, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH, SLOT_L_FOOT, SLOT_R_FOOT)
		val syn8T = generateSyntheticCapture(
			seed = 803L,
			activeSlots = slots8T,
			includeControllers = false,
			mountMode = "haar",
		)
		val res8T = UnifiedCalibrationSolver.solve(
			syn8T.input,
			SolveConfig(fixedBoneLengths = false, initialBoneLengthsM = DEFAULT_INIT_BONES),
		)
		assertTrue(res8T.solved)
		assertTrue(res8T.connected[SLOT_L_FOOT])
		assertTrue(res8T.connected[SLOT_R_FOOT])
		for (k in slots8T) {
			val errDeg = mat3AngDeg(syn8T.trueRSensorToBone[k], res8T.rSensorToBone[k])
			assertTrue(errDeg < 6.0, "8T slot $k mount err=$errDeg deg")
		}
	}

	// -----------------------------------------------------------------------
	// Test 9: 300 s (60,000-Frame @ 200 Hz) Streaming Heap & Wall-Time Check
	// -----------------------------------------------------------------------

	@Test
	fun testFiveMinute60kFrameStreamingBoundedHeap() {
		// Build a 300 s (60,000-frame @ 200 Hz) 9T capture without duplicating multi-tracker FP64 buffers
		val n = 60_000
		val kSlots = 9
		val dt = 0.005 // 200 Hz
		val tSec = DoubleArray(n) { it * dt }
		val hmdPos = FloatArray(n * 3)
		val hmdRot = FloatArray(n * 4)
		val connMask = IntArray(n) { 0x1FF }
		val qRaw = FloatArray(n * kSlots * 4)
		val aRaw = FloatArray(n * kSlots * 3)
		val hasHandL = BooleanArray(n) { true }
		val hasHandR = BooleanArray(n) { true }
		val handPosL = FloatArray(n * 3)
		val handPosR = FloatArray(n * 3)

		// Lightweight periodic standing + kinematically consistent squat waves over 300 s
		for (i in 0 until n) {
			val t = tSec[i]
			val sq = 0.5 * (1.0 - cos(2.0 * PI * t / 15.0)) * if ((t % 30.0) < 15.0) 1.0 else 0.0
			val pitchThD = -0.55 * sq
			val pitchShD = 0.35 * sq
			val drop = 0.42 * (1.0 - cos(pitchThD)) + 0.42 * (1.0 - cos(pitchShD))
			val dz = 0.42 * sin(pitchThD) + 0.42 * sin(pitchShD)
			hmdPos[i * 3 + 0] = (0.04 * sin(0.2 * t)).toFloat()
			hmdPos[i * 3 + 1] = (1.60 - drop).toFloat()
			hmdPos[i * 3 + 2] = dz.toFloat()
			hmdRot[i * 4 + 3] = 1.0f

			handPosL[i * 3 + 0] = -0.35f
			handPosL[i * 3 + 1] = (1.15 - drop).toFloat()
			handPosL[i * 3 + 2] = (-0.25 + dz).toFloat()
			handPosR[i * 3 + 0] = 0.35f
			handPosR[i * 3 + 1] = (1.15 - drop).toFloat()
			handPosR[i * 3 + 2] = (-0.25 + dz).toFloat()

			val pitchTh = pitchThD.toFloat()
			val pitchSh = pitchShD.toFloat()
			val sTh = sin(0.5 * pitchTh.toDouble()).toFloat()
			val cTh = cos(0.5 * pitchTh.toDouble()).toFloat()
			val sSh = sin(0.5 * pitchSh.toDouble()).toFloat()
			val cSh = cos(0.5 * pitchSh.toDouble()).toFloat()
			for (k in 0 until kSlots) {
				val qo = (i * kSlots + k) * 4
				when (k) {
					SLOT_L_TH, SLOT_R_TH -> {
						qRaw[qo + 0] = sTh
						qRaw[qo + 3] = cTh
					}

					SLOT_L_SH, SLOT_R_SH -> {
						qRaw[qo + 0] = sSh
						qRaw[qo + 3] = cSh
					}

					else -> {
						qRaw[qo + 3] = 1.0f
					}
				}
			}
		}

		val input = CaptureInput(
			nFrames = n,
			kSlots = kSlots,
			tSec = tSec,
			hmdPos = hmdPos,
			hmdRot = hmdRot,
			connMask = connMask,
			freshMask = connMask,
			qRaw = qRaw.captured(),
			aRaw = aRaw.captured(),
			hasHandL = hasHandL,
			handPosL = handPosL,
			hasHandR = hasHandR,
			handPosR = handPosR,
		)

		val rt = Runtime.getRuntime()
		System.gc()
		Thread.sleep(30)
		val beforeBytes = rt.totalMemory() - rt.freeMemory()

		val t0Ns = System.nanoTime()
		val res = UnifiedCalibrationSolver.solve(
			input,
			SolveConfig(fixedBoneLengths = false, initialBoneLengthsM = DEFAULT_INIT_BONES),
		)
		val elapsedMs = (System.nanoTime() - t0Ns) / 1_000_000.0

		System.gc()
		Thread.sleep(30)
		val afterBytes = rt.totalMemory() - rt.freeMemory()
		val retainedMb = (afterBytes - beforeBytes).toDouble() / (1024.0 * 1024.0)

		assertTrue(res.solved, "300 s solve failed: ${res.message}")
		assertTrue(res.eyeHeightM.isFinite() && res.eyeHeightM in 1.25..2.05)
		assertTrue(retainedMb < 6.0, "300 s retained heap delta too large: $retainedMb MB")
		assertTrue(elapsedMs < 15_000.0, "300 s solve exceeded 15 s HTTP timeout: $elapsedMs ms")
	}

	// -----------------------------------------------------------------------
	// Test 10: Card-6 Physics Closure Defaults & Residual Kernels
	// -----------------------------------------------------------------------

	@Test
	fun testCard6DefaultsAndResidualKernels() {
		// Small-|z| Gaussian slope r'(0) = 1 and sign symmetry
		assertEquals(1e-7, UnifiedCalibrationSolver.pseudoHuberResidual(1e-7, 1.0), 1e-15)
		assertEquals(-1e-7, UnifiedCalibrationSolver.pseudoHuberResidual(-1e-7, 1.0), 1e-15)
		assertEquals(1e-7, UnifiedCalibrationSolver.studentT1Residual(1e-7, 1.0), 1e-15)
		assertEquals(-1e-7, UnifiedCalibrationSolver.studentT1Residual(-1e-7, 1.0), 1e-15)

		// Large-|z| exact analytical formulas
		val z = 5.0
		val d = 1.5
		val expectedPh = d * sqrt(2.0 * (sqrt(1.0 + (z / d) * (z / d)) - 1.0))
		val expectedT1 = sqrt(ln(1.0 + z * z))
		assertEquals(expectedPh, UnifiedCalibrationSolver.pseudoHuberResidual(z, d), 1e-12)
		assertEquals(-expectedPh, UnifiedCalibrationSolver.pseudoHuberResidual(-z, d), 1e-12)
		assertEquals(expectedT1, UnifiedCalibrationSolver.studentT1Residual(z, 1.0), 1e-12)
		assertEquals(-expectedT1, UnifiedCalibrationSolver.studentT1Residual(-z, 1.0), 1e-12)

		// Drift with the physical arm and body losses solves cleanly
		val syn = generateSyntheticCapture(
			seed = 1001L,
			durSec = 24.0,
			fsHz = 50.0,
			mountMode = "haar",
			yawDriftDeg = 12.0,
		)
		val resPh = UnifiedCalibrationSolver.solve(
			syn.input,
			SolveConfig(
				fixedBoneLengths = false,
				initialBoneLengthsM = DEFAULT_INIT_BONES,
			),
		)
		assertTrue(resPh.solved, "Pseudo-Huber Card-6 solve failed: ${resPh.message}")
		assertEquals(0.0, resPh.yFloorM, 0.030)
	}

	// -----------------------------------------------------------------------
	// Test 11: PR Fix #1 (prepCtrlPos edge yStepCorr + short hp guard)
	// -----------------------------------------------------------------------

	@Test
	fun testPrFix1PrepCtrlPosEdgeYStepCorrAndShortHp() {
		val nU = 30
		val trim = 4
		val nTrim = nU - 2 * trim
		val tRaw = DoubleArray(nU) { it * 0.01 }
		val tU = tRaw.copyOf()
		val nearIdx = IntArray(nU) { it }
		val gapOk = BooleanArray(nU) { true }
		// Large +2.0 m vertical Guardian step offset: without subtracting yStepCorr from hmdPosRaw,
		// edge frames (u < trim, u >= trim + nTrim) compute reach = |1.0 - 3.6| = 2.6 > 1.55 (invalid).
		val yStepCorr = DoubleArray(nU) { 2.0 }
		val hh = BooleanArray(nU) { true }
		val hp = FloatArray(nU * 3)
		val hmdPosRaw = FloatArray(nU * 3)
		for (i in 0 until nU) {
			hp[i * 3 + 0] = (0.25 + 0.002 * i).toFloat()
			hp[i * 3 + 1] = 3.0f // cy = 3.0 - 2.0 = 1.0
			hp[i * 3 + 2] = -0.20f
			hmdPosRaw[i * 3 + 1] = 3.6f // corrected hy = 3.6 - 2.0 = 1.6 -> vertical diff = 0.6 m
		}
		val hmdPosTrim = FloatArray(nTrim * 3)
		for (i in 0 until nTrim) hmdPosTrim[i * 3 + 1] = 1.6f

		val work3A = DoubleArray(nU * 3)
		val validU = BooleanArray(nU)
		val filtValidU = BooleanArray(nU)
		val coresetValidU = BooleanArray(nU)

		val okEdge = UnifiedCalibrationSolver.prepCtrlPos(
			tRaw = tRaw,
			tU = tU,
			nearIdx = nearIdx,
			gapOk = gapOk,
			yStepCorr = yStepCorr,
			hh = hh,
			hp = hp,
			hmdPosRaw = hmdPosRaw,
			hmdPosTrim = hmdPosTrim,
			trim = trim,
			nTrim = nTrim,
			fsWork = 100.0,
			work3A = work3A,
			validU = validU,
			filtValidU = filtValidU,
			coresetValidU = coresetValidU,
		)
		assertTrue(okEdge)
		for (u in 0 until trim) {
			assertTrue(validU[u], "Leading edge frame $u must remain valid with yStepCorr applied")
		}
		for (u in (trim + nTrim) until nU) {
			assertTrue(validU[u], "Trailing edge frame $u must remain valid with yStepCorr applied")
		}

		// Case B: hp shorter than hh / nearIdx with dtRaw < 0.015 (exercises ri * 3 + 2 < hp.size guard)
		val nShort = 10
		val hpShort = hp.copyOf(nShort * 3)
		val work3A2 = DoubleArray(nU * 3)
		val validU2 = BooleanArray(nU)
		val filtValidU2 = BooleanArray(nU)
		val coresetValidU2 = BooleanArray(nU)

		val okShort = UnifiedCalibrationSolver.prepCtrlPos(
			tRaw = tRaw,
			tU = tU,
			nearIdx = nearIdx,
			gapOk = gapOk,
			yStepCorr = yStepCorr,
			hh = hh,
			hp = hpShort,
			hmdPosRaw = hmdPosRaw,
			hmdPosTrim = hmdPosTrim,
			trim = trim,
			nTrim = nTrim,
			fsWork = 100.0,
			work3A = work3A2,
			validU = validU2,
			filtValidU = filtValidU2,
			coresetValidU = coresetValidU2,
		)
		assertTrue(okShort)
		for (u in 0 until nShort) assertTrue(validU2[u], "Frame $u within hpShort must be valid")
		for (u in nShort until nU) assertFalse(validU2[u], "Frame $u beyond hpShort must be invalid")
	}

	// -----------------------------------------------------------------------
	// Test 12: PR Fix #2 (selectStandAnchor pitch-gimbal guard)
	// -----------------------------------------------------------------------

	@Test
	fun testPrFix2SelectStandAnchorPitchGimbalGuard() {
		fun makeProc(rHmd3x3: DoubleArray): UnifiedCalibrationSolver.PreprocessedStream {
			val n = 25
			val qHmdOne = IkMath.mat3ToQuat(rHmd3x3, 0)
			val hmdQuat = FloatArray(n * 4)
			val hmdPos = FloatArray(n * 3)
			val qId = FloatArray(n * 4)
			for (i in 0 until n) {
				hmdQuat[i * 4 + 0] = qHmdOne.x
				hmdQuat[i * 4 + 1] = qHmdOne.y
				hmdQuat[i * 4 + 2] = qHmdOne.z
				hmdQuat[i * 4 + 3] = qHmdOne.w
				hmdPos[i * 3 + 1] = 1.65f
				qId[i * 4 + 3] = 1.0f
			}
			val z3 = FloatArray(n * 3)
			val qFilt = arrayOfNulls<FloatArray>(MAX_BODY_SLOTS)
			val aFilt = arrayOfNulls<FloatArray>(MAX_BODY_SLOTS)
			val wFilt = arrayOfNulls<FloatArray>(MAX_BODY_SLOTS)
			val alphaFilt = arrayOfNulls<FloatArray>(MAX_BODY_SLOTS)
			val imuOk = arrayOfNulls<BooleanArray>(MAX_BODY_SLOTS)
			qFilt[SLOT_HIP] = qId
			aFilt[SLOT_HIP] = z3.copyOf()
			wFilt[SLOT_HIP] = z3.copyOf()
			alphaFilt[SLOT_HIP] = z3.copyOf()
			imuOk[SLOT_HIP] = BooleanArray(n) { true }
			return UnifiedCalibrationSolver.PreprocessedStream(
				fs = 50.0,
				dt = 0.02,
				n = n,
				tSec = DoubleArray(n) { it * 0.02 },
				activeSlots = intArrayOf(SLOT_HIP),
				rawIdxForSlot = IntArray(MAX_BODY_SLOTS) { if (it == SLOT_HIP) 0 else -1 },
				slotIsImu = BooleanArray(MAX_BODY_SLOTS) { true },
				slotHasAccel = BooleanArray(MAX_BODY_SLOTS) { false },
				hmdPos = hmdPos,
				hmdVel = z3.copyOf(),
				hmdAcc = z3.copyOf(),
				hmdQuat = hmdQuat,
				hmdW = z3.copyOf(),
				hmdAlpha = z3.copyOf(),
				hmdOk = BooleanArray(n) { true },
				ctrlPos = arrayOfNulls(2),
				ctrlAcc = arrayOfNulls(2),
				ctrlValid = Array(2) { BooleanArray(n) },
				hasHandRotInput = false,
				ctrlRot = arrayOfNulls(2),
				ctrlNeedReset = arrayOfNulls(2),
				ctrlRotUsable = BooleanArray(2),
				qFilt = qFilt,
				aFilt = aFilt,
				wFilt = wFilt,
				alphaFilt = alphaFilt,
				imuOk = imuOk,
				accelOk = arrayOfNulls(MAX_BODY_SLOTS),
				armsResetModes = Array(MAX_BODY_SLOTS) { ArmsResetModes.BACK },
				spliceBreakTimes = DoubleArray(0),
			)
		}

		val cases = arrayOf(
			1.15 to (0.5 * PI),
			-0.85 to (-0.5 * PI),
			0.65 to 0.0,
		)
		val rMat = DoubleArray(9)
		for ((psiTrue, pitchRad) in cases) {
			val ry = rotY(psiTrue)
			val rx = rotX(pitchRad)
			IkMath.mat3Mul(ry, 0, rx, 0, rMat, 0)
			if (abs(pitchRad) > 1.0) {
				assertTrue(hypot(-rMat[2], -rMat[8]) < 0.25, "Expected pitch-gimbal fallback regime")
			}
			val anchor = UnifiedCalibrationSolver.selectStandAnchor(makeProc(rMat), standAnchor = null)
			val err = abs(IkMath.wrapRad(anchor.psiHmd0 - psiTrue))
			assertTrue(err < 1e-5, "psiTrue=$psiTrue pitch=$pitchRad got=${anchor.psiHmd0} err=$err")
		}
	}

	// -----------------------------------------------------------------------
	// Test 13: PR Fix #3 (NaN/Inf bone sanitization in slimevrBonesToInternal & makeMapX0)
	// -----------------------------------------------------------------------

	@Test
	fun testPrFix3NonFiniteBoneSanitizationInMakeMapX0() {
		// 1. slimevrBonesToInternal replaces non-finite entries with nominal defaults
		val defaultBones13 = doubleArrayOf(
			0.100, 0.085, 0.180, 0.180, 0.215, 0.040, 0.410, 0.495, 0.260, 0.360, 0.090, 0.310, 0.290,
		)
		val badBones = defaultBones13.copyOf()
		badBones[BONE_HEAD] = Double.NaN
		badBones[BONE_UPPER_CHEST] = Double.POSITIVE_INFINITY
		badBones[BONE_UPPER_LEG] = Double.NEGATIVE_INFINITY
		badBones[BONE_SHOULDERS_WIDTH] = Double.NaN
		val internalBad = UnifiedCalibrationSolver.slimevrBonesToInternal(badBones)
		val internalRef = UnifiedCalibrationSolver.slimevrBonesToInternal(defaultBones13)
		assertEquals(NUM_BONES, internalBad.size)
		for (j in 0 until NUM_BONES) {
			assertTrue(internalBad[j].isFinite(), "Internal bone $j must be finite")
			assertEquals(internalRef[j], internalBad[j], 0.0, "Internal bone $j must match default")
		}

		// 2. Direct makeMapX0 bone-bound sanitization with NaN/Inf in fixedBonesRef
		val lb = doubleArrayOf(0.02, 0.03, 0.25, -0.10, 0.015, 0.18, 0.20, 0.20, 0.025, 0.22, 0.02, 0.15, 0.14)
		val ub = doubleArrayOf(0.25, 0.16, 0.85, 0.10, 0.080, 0.34, 0.60, 0.58, 0.100, 0.55, 0.18, 0.46, 0.44)
		val bfBad = doubleArrayOf(
			Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, 0.0, 0.04,
			Double.NaN, 0.4, 0.4, 0.05, Double.POSITIVE_INFINITY, 0.08, 0.3, Double.NaN,
		)
		val x0Out = DoubleArray(NUM_BONES)
		UnifiedCalibrationSolver.sanitizeInternalBonesToBounds(bfBad, lb, ub, x0Out)
		for (j in 0 until NUM_BONES) {
			assertTrue(x0Out[j].isFinite(), "Sanitized x0[$j] must be finite")
			assertTrue(x0Out[j] in lb[j]..ub[j], "Sanitized x0[$j]=${x0Out[j]} out of [${lb[j]}, ${ub[j]}]")
		}

		// 3. End-to-end solve with NaN/Inf initialBoneLengthsM across RAW_DEFAULT and CALIBRATED fixed-bone modes
		val syn = generateSyntheticCapture(
			seed = 1301L,
			durSec = 20.0,
			fsHz = 50.0,
			mountMode = "haar",
		)
		val resRaw = UnifiedCalibrationSolver.solve(
			syn.input,
			SolveConfig(
				fixedBoneLengths = false,
				initialBoneLengthsM = badBones.copyOf(),
				priorStatus = PhysicsProportionsCalibrator.ProportionsStatus.RAW_DEFAULT,
			),
		)
		assertTrue(resRaw.solved, "RAW_DEFAULT solve with badBones failed: ${resRaw.message}")
		for (j in 0 until NUM_BONES) {
			assertTrue(resRaw.boneLengthsM[j].isFinite(), "Solved bone $j must be finite")
		}
		assertTrue(resRaw.yFloorM.isFinite())

		val resCalFixed = UnifiedCalibrationSolver.solve(
			syn.input,
			SolveConfig(
				fixedBoneLengths = true,
				initialBoneLengthsM = badBones.copyOf(),
				priorStatus = PhysicsProportionsCalibrator.ProportionsStatus.CALIBRATED,
			),
		)
		assertTrue(resCalFixed.solved, "CALIBRATED fixed-bone solve with badBones failed: ${resCalFixed.message}")
		assertTrue(resCalFixed.yFloorM.isFinite())

		// 4. Arm wrist-target resolver + fallback path with NaN/Inf across arm/head/neck/shoulder bones
		val badArmBones = badBones.copyOf()
		badArmBones[BONE_NECK] = Double.NEGATIVE_INFINITY
		badArmBones[BONE_SHOULDERS_DISTANCE] = Double.NaN
		badArmBones[BONE_UPPER_ARM] = Double.NaN
		badArmBones[BONE_LOWER_ARM] = Double.POSITIVE_INFINITY
		val resArmBad = UnifiedCalibrationSolver.solve(
			syn.input,
			SolveConfig(
				fixedBoneLengths = false,
				initialBoneLengthsM = badArmBones,
				handOffsetY = 0.035,
				handOffsetZ = 0.130,
				priorStatus = PhysicsProportionsCalibrator.ProportionsStatus.RAW_DEFAULT,
			),
		)
		assertTrue(resArmBad.solved, "Arm-controller solve with NaN/Inf arm bones failed: ${resArmBad.message}")
		assertTrue(resArmBad.armRmsCm.isFinite(), "armRmsCm must be finite")
		for (j in 0 until NUM_BONES) {
			assertTrue(resArmBad.boneLengthsM[j].isFinite(), "Arm-bad solved bone $j must be finite")
		}
		for (k in 0 until MAX_BODY_SLOTS) {
			assertTrue(resArmBad.phiWorldRad[k].isFinite(), "phiWorldRad[$k] must be finite")
			assertTrue(resArmBad.stanceDyRad[k].isFinite(), "stanceDyRad[$k] must be finite")
		}

		// 5. Fallback path (too-short capture) must sanitize NaN/Inf initialBoneLengthsM (zero NaN outputs)
		val shortInput = CaptureInput(
			nFrames = 2,
			kSlots = MAX_BODY_SLOTS,
			tSec = doubleArrayOf(0.0, 0.02),
			hmdPos = FloatArray(6),
			hmdRot = FloatArray(8) { if (it % 4 == 3) 1f else 0f },
			connMask = IntArray(2),
			freshMask = IntArray(2),
			qRaw = FloatArray(2 * MAX_BODY_SLOTS * 4).captured(),
			aRaw = FloatArray(2 * MAX_BODY_SLOTS * 3).captured(),
			hasHandL = null,
			handPosL = null,
			hasHandR = null,
			handPosR = null,
			isImu = BooleanArray(MAX_BODY_SLOTS) { true },
			hasAcceleration = BooleanArray(MAX_BODY_SLOTS) { true },
		)
		val resFallback = UnifiedCalibrationSolver.solve(
			shortInput,
			SolveConfig(fixedBoneLengths = false, initialBoneLengthsM = badArmBones),
		)
		assertFalse(resFallback.solved, "Too-short capture must return fallback result")
		for (j in 0 until NUM_BONES) {
			assertTrue(resFallback.boneLengthsM[j].isFinite(), "Fallback bone $j must be finite")
		}
		assertTrue(resFallback.eyeHeightM.isFinite(), "Fallback eyeHeightM must be finite")
		assertTrue(resFallback.estimatedFullHeightM.isFinite(), "Fallback estimatedFullHeightM must be finite")
	}

	// -----------------------------------------------------------------------
	// Test 14: Track 2 Full Setup fixed-bone mounting coherence polish & SO(2) parity
	// Invariant: FirstTimeSetup/PhysicsProportions (fixedBoneLengths == false) applies
	// torsoDyCohPairs + legBilateralDyCohPairs strictly in a post-proportions fixed-bone polish,
	// achieving ContinuousMounting hip-vs-leg parity & tightened torso mountSigma while
	// preserving bilateral toe-out symmetry, SO(2) world-yaw equivariance (< 0.05 deg), and finite proportions.
	// Tier 1 (parallel-safe, zero shared state; <= 1 core, < 128 MB RAM).
	// -----------------------------------------------------------------------

	@Test
	fun testFullSetupFixedBoneMountCoherenceParityAndSo2Equivariance() {
		val syn = generateSyntheticCapture(
			seed = 1401L,
			durSec = 36.0,
			fsHz = 50.0,
			mountMode = "haar",
		)
		val defaultBones13 = doubleArrayOf(
			0.100, 0.085, 0.180, 0.180, 0.215, 0.040, 0.410, 0.495, 0.260, 0.360, 0.090, 0.310, 0.290,
		)
		val resSetup = UnifiedCalibrationSolver.solve(
			syn.input,
			SolveConfig(fixedBoneLengths = false, initialBoneLengthsM = defaultBones13.copyOf()),
		)
		assertTrue(resSetup.solved, "Full setup solve failed: ${resSetup.message}")
		for (j in 0 until NUM_BONES) {
			assertTrue(resSetup.boneLengthsM[j].isFinite(), "Bone $j must be finite")
		}
		assertTrue(resSetup.eyeHeightM.isFinite(), "eyeHeightM must be finite")
		assertTrue(resSetup.rawFloorOffsetM.isFinite(), "rawFloorOffsetM must be finite")
		for (k in intArrayOf(SLOT_HIP, SLOT_WAIST, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH)) {
			assertTrue(resSetup.mountConfident[k], "Slot $k must be mountConfident")
			assertTrue(resSetup.mountSigmaDeg[k].isFinite() && resSetup.mountSigmaDeg[k] < 12.0, "Slot $k mountSigmaDeg=${resSetup.mountSigmaDeg[k]} expected < 12 deg")
		}
		val legAvgDyDeg = 0.25 *
			(
				resSetup.stanceDyRad[SLOT_L_TH] +
					resSetup.stanceDyRad[SLOT_R_TH] +
					resSetup.stanceDyRad[SLOT_L_SH] +
					resSetup.stanceDyRad[SLOT_R_SH]
				) *
			IkDefaults.RAD_TO_DEG
		val hipLegSplitDeg = abs(IkMath.wrapDeg(resSetup.stanceDyRad[SLOT_HIP] * IkDefaults.RAD_TO_DEG - legAvgDyDeg))
		assertTrue(hipLegSplitDeg < 3.0, "HIP-vs-legs stanceDy split=$hipLegSplitDeg deg expected < 3.0 deg")
		val chHpSplitDeg = abs(IkMath.wrapDeg((resSetup.stanceDyRad[SLOT_CHEST] - resSetup.stanceDyRad[SLOT_HIP]) * IkDefaults.RAD_TO_DEG))
		assertTrue(chHpSplitDeg < 3.0, "CHEST-vs-HIP stanceDy split=$chHpSplitDeg deg expected < 3.0 deg")

		// Verify orthogonal bilateral common-mode coherence directly via buildMapSolveContext + evalPriorResiduals:
		// exact symmetric duck-footed toe-out (dy_L = +12 deg, dy_R = -12 deg, dy_HIP = 0) yields 0.0 bilateral
		// coherence residual, whereas a +6 deg common-mode leg twist yields non-zero residual; and
		// computeLaplacePrecision with factorEyeCond=false never marks unfactored arm priors valid (okLPriorAA=false),
		// while factorEyeCond=true (used by polishMountingWithDyCoherence) factors both body and arm priors cleanly
		// for buildStrapWarmStart's mSvf == 0 fallback path.
		val prep = UnifiedCalibrationSolver.preprocessCapture(syn.input)!!
		val stand = UnifiedCalibrationSolver.selectStandAnchor(prep, null)
		val coresets = UnifiedCalibrationSolver.buildChainCoresets(prep, stand)
		val cfgSetup = SolveConfig(fixedBoneLengths = false, initialBoneLengthsM = defaultBones13.copyOf())
		val s1 = UnifiedCalibrationSolver.globalS1AzimuthInit(prep, stand, coresets, BooleanArray(MAX_BODY_SLOTS), cfgSetup)
		val ctxSetup = UnifiedCalibrationSolver.buildMapSolveContext(
			activeSlots = prep.activeSlots.copyOf(),
			slotIsImu = prep.slotIsImu.copyOf(),
			slotHasAccel = prep.slotHasAccel.copyOf(),
			quarantined = BooleanArray(MAX_BODY_SLOTS),
			quarantinedMask = 0,
			durSec = max(prep.tSec[prep.n - 1] - prep.tSec[0], prep.dt),
			tStartSec = prep.tSec[0],
			tEndSec = prep.tSec[prep.n - 1],
			spliceBreakTimes = prep.spliceBreakTimes.copyOf(),
			stand = stand,
			coresets = coresets,
			s1Init = s1,
			config = cfgSetup,
		)
		prep.release()
		val lay = ctxSetup.layout
		ctxSetup.enableDyCoherence = true
		val xZero = UnifiedCalibrationSolver.makeMapX0(ctxSetup, ctxSetup.yRefKin)
		for (i in 0 until ctxSetup.k) xZero[lay.dyStart + i] = 0.0
		val rBase = DoubleArray(ctxSetup.nTot)
		val rSym = DoubleArray(ctxSetup.nTot)
		val rCommon = DoubleArray(ctxSetup.nTot)
		val toeRad = 12.0 * IkDefaults.DEG_TO_RAD
		val xSym = xZero.copyOf()
		xSym[lay.dyStart + lay.slotPos[SLOT_L_TH]] = +toeRad
		xSym[lay.dyStart + lay.slotPos[SLOT_R_TH]] = -toeRad
		xSym[lay.dyStart + lay.slotPos[SLOT_L_SH]] = +toeRad
		xSym[lay.dyStart + lay.slotPos[SLOT_R_SH]] = -toeRad
		val xCommon = xZero.copyOf()
		val cmRad = 6.0 * IkDefaults.DEG_TO_RAD
		xCommon[lay.dyStart + lay.slotPos[SLOT_L_TH]] = cmRad
		xCommon[lay.dyStart + lay.slotPos[SLOT_R_TH]] = cmRad
		xCommon[lay.dyStart + lay.slotPos[SLOT_L_SH]] = cmRad
		xCommon[lay.dyStart + lay.slotPos[SLOT_R_SH]] = cmRad
		UnifiedCalibrationSolver.evalPriorResiduals(ctxSetup, xZero, refreshTorsoRwl = false, outRes = rBase)
		UnifiedCalibrationSolver.evalPriorResiduals(ctxSetup, xSym, refreshTorsoRwl = false, outRes = rSym)
		UnifiedCalibrationSolver.evalPriorResiduals(ctxSetup, xCommon, refreshTorsoRwl = false, outRes = rCommon)
		val nTorsoPrior = (ctxSetup.torsoCfg.nTorsoTwistPairs * ctxSetup.mL) +
			(if (ctxSetup.torsoCfg.hasChestSagRoll) ctxSetup.mL else 0) +
			(ctxSetup.torsoCfg.nSpineCoplSlots * (2 * ctxSetup.mL + 2))
		val nBilat = ctxSetup.slotTbl.legBilateralDyCohPairs.size
		assertEquals(2, nBilat, "Expected 2 bilateral leg pairs (TH, SH)")
		val bilatStart = ctxSetup.nTot - nTorsoPrior - nBilat
		for (j in 0 until nBilat) {
			assertEquals(0.0, rBase[bilatStart + j], 1e-12, "Zero dy must give 0 bilateral coherence")
			assertEquals(0.0, rSym[bilatStart + j], 1e-12, "Symmetric +/-12 deg toe-out must give 0 bilateral coherence")
			val expectedCm = cmRad * (sqrt(2.0) / 0.15)
			assertEquals(expectedCm, rCommon[bilatStart + j], 1e-9, "Common-mode +6 deg leg twist must match exact 0.15/sqrt(2) scale")
		}
		val wOnes = DoubleArray(ctxSetup.nData) { 1.0 }
		val lapNoCond = UnifiedCalibrationSolver.computeLaplacePrecision(ctxSetup, xZero, wOnes, factorEyeCond = false)
		assertFalse(lapNoCond.okLPriorBB, "factorEyeCond=false must keep okLPriorBB=false")
		assertFalse(lapNoCond.okLPriorAA, "factorEyeCond=false with pA>0 must keep okLPriorAA=false")
		val lapWithCond = UnifiedCalibrationSolver.computeLaplacePrecision(ctxSetup, xZero, wOnes, factorEyeCond = true)
		assertTrue(lapWithCond.okLPriorBB, "factorEyeCond=true must factor lPriorBB")
		assertTrue(lapWithCond.okLPriorAA, "factorEyeCond=true with pA>0 must factor lPriorAA")
		// Verify mSvf == 0 fallback path in buildStrapWarmStart produces finite non-degenerate strapGamma
		val qU = DoubleArray(ctxSetup.pDim)
		qU[lay.uEdgesStart] = 1.0
		val (sigU, gamU) = UnifiedCalibrationSolver.queryLaplaceObs(lapWithCond, true, qU, false, ctxSetup.zPost, ctxSetup.zPrior)
		assertTrue(sigU.isFinite() && sigU > 0.0, "Factored lapMount u_edge sigma must be finite > 0")
		assertTrue(gamU.isFinite() && gamU in 0.0..1.0, "Factored lapMount u_edge gamma must be finite in [0,1]")

		// Verify SO(2) left-yaw gauge equivariance through the post-proportions fixed-bone polish.
		val yawShift = 1.234
		val qShift = Quaternion.rotationAroundYAxis(yawShift.toFloat())
		val n = syn.input.nFrames
		val kSlots = syn.input.kSlots
		val hmdPosRot = FloatArray(n * 3)
		val hmdRotRot = FloatArray(n * 4)
		val qRawRot = FloatArray(n * kSlots * 4)
		val aRawRot = FloatArray(n * kSlots * 3)
		val cY = cos(yawShift)
		val sY = sin(yawShift)
		for (i in 0 until n) {
			val px = syn.input.hmdPos[i * 3 + 0].toDouble()
			val py = syn.input.hmdPos[i * 3 + 1].toDouble()
			val pz = syn.input.hmdPos[i * 3 + 2].toDouble()
			hmdPosRot[i * 3 + 0] = (cY * px + sY * pz).toFloat()
			hmdPosRot[i * 3 + 1] = py.toFloat()
			hmdPosRot[i * 3 + 2] = (-sY * px + cY * pz).toFloat()
			val qh = qShift *
				Quaternion(
					syn.input.hmdRot[i * 4 + 3],
					syn.input.hmdRot[i * 4 + 0],
					syn.input.hmdRot[i * 4 + 1],
					syn.input.hmdRot[i * 4 + 2],
				)
			hmdRotRot[i * 4 + 0] = qh.x
			hmdRotRot[i * 4 + 1] = qh.y
			hmdRotRot[i * 4 + 2] = qh.z
			hmdRotRot[i * 4 + 3] = qh.w
			for (k in 0 until kSlots) {
				val qo = (i * kSlots + k) * 4
				val qs = qShift *
					Quaternion(
						syn.input.qRaw[qo + 3],
						syn.input.qRaw[qo + 0],
						syn.input.qRaw[qo + 1],
						syn.input.qRaw[qo + 2],
					)
				qRawRot[qo + 0] = qs.x
				qRawRot[qo + 1] = qs.y
				qRawRot[qo + 2] = qs.z
				qRawRot[qo + 3] = qs.w
				val ao = (i * kSlots + k) * 3
				val ax = syn.input.aRaw[ao + 0].toDouble()
				val ay = syn.input.aRaw[ao + 1].toDouble()
				val az = syn.input.aRaw[ao + 2].toDouble()
				aRawRot[ao + 0] = (cY * ax + sY * az).toFloat()
				aRawRot[ao + 1] = ay.toFloat()
				aRawRot[ao + 2] = (-sY * ax + cY * az).toFloat()
			}
		}
		val rotInput = CaptureInput(
			nFrames = n,
			kSlots = kSlots,
			tSec = syn.input.tSec,
			hmdPos = hmdPosRot,
			hmdRot = hmdRotRot,
			connMask = syn.input.connMask,
			freshMask = syn.input.freshMask,
			qRaw = qRawRot.captured(),
			aRaw = aRawRot.captured(),
			hasHandL = null,
			handPosL = null,
			hasHandR = null,
			handPosR = null,
			isImu = syn.input.isImu,
			hasAcceleration = syn.input.hasAcceleration,
		)
		val resRot = UnifiedCalibrationSolver.solve(
			rotInput,
			SolveConfig(fixedBoneLengths = false, initialBoneLengthsM = defaultBones13.copyOf()),
		)
		assertTrue(resRot.solved, "Rotated setup solve failed: ${resRot.message}")
		for (k in intArrayOf(SLOT_HIP, SLOT_WAIST, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH)) {
			val dRsbDeg = mat3AngDeg(resRot.rSensorToBone[k], resSetup.rSensorToBone[k])
			val dDyDeg = abs(IkMath.wrapDeg((resRot.stanceDyRad[k] - resSetup.stanceDyRad[k]) * IkDefaults.RAD_TO_DEG))
			assertTrue(dRsbDeg < 0.05, "Slot $k SO(2) rSensorToBone drift=$dRsbDeg deg >= 0.05 deg")
			assertTrue(dDyDeg < 0.05, "Slot $k SO(2) stanceDy drift=$dDyDeg deg >= 0.05 deg")
		}
	}

	// -----------------------------------------------------------------------
	// Test 15: Track 2 selectStandAnchor active pure-yaw head-turn guard & SO(2) invariance
	// Invariant: Under !isLiveStandLock, C^1 bounded ||omega_hmd|| calmness prefers a calm
	// forward-gaze stand (5 deg head tilt, wHmd ~ 0) over a lower-tilt active pure-yaw head
	// turn (1 deg tilt, wBody = 0, vHmd = 0, wHmd = 1.5 rad/s), and is strictly SO(2) invariant.
	// Tier 1 (parallel-safe, zero shared state; <= 1 core, < 16 MB RAM).
	// -----------------------------------------------------------------------

	@Test
	fun testSelectStandAnchorPrefersCalmGazeOverActivePureYawHeadTurn() {
		fun buildStream(worldYawRad: Double): UnifiedCalibrationSolver.PreprocessedStream {
			val fs = 40.0
			val n = 240 // 6.0 s: [0..3 s) calm 5 deg tilt, [3..6 s) active pure-yaw head turn at 1 deg tilt
			val hmdPos = FloatArray(n * 3)
			val hmdQuat = FloatArray(n * 4)
			val hmdW = FloatArray(n * 3)
			val qId = FloatArray(n * 4)
			val rMat = DoubleArray(9)
			for (i in 0 until n) {
				hmdPos[i * 3 + 1] = 1.65f
				qId[i * 4 + 3] = 1.0f
				val isTurn = i >= 120
				val pitch = if (isTurn) 1.0 * IkDefaults.DEG_TO_RAD else 5.0 * IkDefaults.DEG_TO_RAD
				val yaw = worldYawRad + if (isTurn) 0.55 * sin(2.8 * ((i - 120) / fs)) else 0.0
				val wy = if (isTurn) 1.5 else 0.02
				IkMath.mat3Mul(rotY(yaw), 0, rotX(pitch), 0, rMat, 0)
				val qh = IkMath.mat3ToQuat(rMat, 0)
				hmdQuat[i * 4 + 0] = qh.x
				hmdQuat[i * 4 + 1] = qh.y
				hmdQuat[i * 4 + 2] = qh.z
				hmdQuat[i * 4 + 3] = qh.w
				hmdW[i * 3 + 1] = wy.toFloat()
			}
			val z3 = FloatArray(n * 3)
			val qFilt = arrayOfNulls<FloatArray>(MAX_BODY_SLOTS)
			val aFilt = arrayOfNulls<FloatArray>(MAX_BODY_SLOTS)
			val wFilt = arrayOfNulls<FloatArray>(MAX_BODY_SLOTS)
			val alphaFilt = arrayOfNulls<FloatArray>(MAX_BODY_SLOTS)
			val imuOk = arrayOfNulls<BooleanArray>(MAX_BODY_SLOTS)
			qFilt[SLOT_HIP] = qId
			aFilt[SLOT_HIP] = z3.copyOf()
			wFilt[SLOT_HIP] = z3.copyOf()
			alphaFilt[SLOT_HIP] = z3.copyOf()
			imuOk[SLOT_HIP] = BooleanArray(n) { true }
			return UnifiedCalibrationSolver.PreprocessedStream(
				fs = fs,
				dt = 1.0 / fs,
				n = n,
				tSec = DoubleArray(n) { it / fs },
				activeSlots = intArrayOf(SLOT_HIP),
				rawIdxForSlot = IntArray(MAX_BODY_SLOTS) { if (it == SLOT_HIP) 0 else -1 },
				slotIsImu = BooleanArray(MAX_BODY_SLOTS) { true },
				slotHasAccel = BooleanArray(MAX_BODY_SLOTS) { false },
				hmdPos = hmdPos,
				hmdVel = z3.copyOf(),
				hmdAcc = z3.copyOf(),
				hmdQuat = hmdQuat,
				hmdW = hmdW,
				hmdAlpha = z3.copyOf(),
				hmdOk = BooleanArray(n) { true },
				ctrlPos = arrayOfNulls(2),
				ctrlAcc = arrayOfNulls(2),
				ctrlValid = Array(2) { BooleanArray(n) },
				hasHandRotInput = false,
				ctrlRot = arrayOfNulls(2),
				ctrlNeedReset = arrayOfNulls(2),
				ctrlRotUsable = BooleanArray(2),
				qFilt = qFilt,
				aFilt = aFilt,
				wFilt = wFilt,
				alphaFilt = alphaFilt,
				imuOk = imuOk,
				accelOk = arrayOfNulls(MAX_BODY_SLOTS),
				armsResetModes = Array(MAX_BODY_SLOTS) { ArmsResetModes.BACK },
				spliceBreakTimes = DoubleArray(0),
			)
		}

		val a0 = UnifiedCalibrationSolver.selectStandAnchor(buildStream(0.0), standAnchor = null)
		assertTrue(a0.i0 in 0 until 120, "Expected calm forward-gaze stand anchor in [0..119], got i0=${a0.i0}")

		val yawShift = -1.45
		val aRot = UnifiedCalibrationSolver.selectStandAnchor(buildStream(yawShift), standAnchor = null)
		assertEquals(a0.i0, aRot.i0, "selectStandAnchor i0 must be strictly SO(2) world-yaw invariant")
		val errPsi = abs(IkMath.wrapRad((aRot.psiHmd0 - a0.psiHmd0) - yawShift))
		assertTrue(errPsi < 1e-5, "selectStandAnchor psiHmd0 SO(2) equivariance error=$errPsi rad")

		// NaN hmdW safety: non-finite angular velocity must degrade cleanly to 0.0 without NaN poisoning.
		val sNan = buildStream(0.0)
		sNan.hmdW[15 * 3 + 0] = Float.NaN
		sNan.hmdW[15 * 3 + 1] = Float.POSITIVE_INFINITY
		val aNan = UnifiedCalibrationSolver.selectStandAnchor(sNan, standAnchor = null)
		assertTrue(aNan.i0 in 0 until 120, "NaN hmdW must not poison anchor selection, got i0=${aNan.i0}")
		assertTrue(aNan.psiHmd0.isFinite(), "psiHmd0 must remain finite under NaN hmdW")

		// isLiveStandLock isolation: when StandAnchorInput(hasExplicitStandWindow = false) is supplied,
		// the !isLiveStandLock hmdW term is bypassed so the lower-tilt segment [120..239] still wins.
		val liveLock = UnifiedCalibrationSolver.StandAnchorInput(
			hasExplicitStandWindow = false,
			qRawStand = Array(MAX_BODY_SLOTS) { Quaternion.IDENTITY },
			hmdYawStandRad = 0.0,
			yStandM = 1.65,
		)
		val aLive = UnifiedCalibrationSolver.selectStandAnchor(buildStream(0.0), standAnchor = liveLock)
		assertTrue(aLive.i0 in 120 until 240, "isLiveStandLock must bypass !isLiveStandLock hmdW term, got i0=${aLive.i0}")
	}
}

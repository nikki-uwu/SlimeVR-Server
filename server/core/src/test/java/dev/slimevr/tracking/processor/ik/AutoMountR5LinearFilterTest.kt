package dev.slimevr.tracking.processor.ik

import dev.slimevr.unit.SlimebinTestCache
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertSame
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import java.io.File
import java.util.Locale
import java.util.Random
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Permanent Tier 1 regression suite for the Auto-Mount `R5` two-band exact linear filter architecture:
 * - Band 1 (mounting azimuth `phi` in Stage 1/2/3 MAP): matched linear `zpSVF4` (`fc = 3.5 Hz`,
 *   original `sigma_R5 = 0.70 m/s^2`, original `PR_SPINE_COPL = 0.065 rad`) crushing `3.5..6.0 Hz`
 *   non-rigid thigh soft-tissue bounce.
 * - Band 2 (post-convergence strap lever arms `u`, `strapGamma`, and Rao-score verification):
 *   matched linear `2x zpButter2` (`fc = 4.2 Hz`, 8th-order zero-phase) preserving `2..3 Hz` rigid-limb lever-arm SNR while suppressing `6..20 Hz` ZOH/wobble derivative EIV noise.
 *
 * Exact invariants verified:
 * 1. Synthetic linear-operator invariance & 6 Hz thigh-wobble immunity (unconditional in CI):
 *    Applying identical `L = zpSVF4(3.5 Hz)` to `a_raw` and `R_raw * R_raw0^T` preserves
 *    `aSvf + ktSvf * u` joint-acceleration closure under strong 6 Hz soft-tissue thigh/hip wobble
 *    and solves `L_TH`/`R_TH`/`L_SH`/`R_SH` with `< 1.5 deg` bilateral split and `< 1.5 deg` MAE.
 * 2. Linear-operator commutation, G1GC `< 512 KiB` ceiling, `PreprocessedStream.release()` cleanup,
 *    and zero raw 40 Hz buffer allocation on the `LiveSwapMonitor` (`workspace != null`) path
 *    (unconditional in CI).
 * 3. Real paired-capture regression on `rec_2026-12-14_040823.slimebin` (`0..78 s` walking slice)
 *    and `autocalib_mounting_2026-12-14_040657.slimebin` (full Auto-Mount) when `sessions_highrate/`
 *    is present locally (skipped cleanly via `Assumptions.assumeTrue` on CI).
 * 4. Stage 0B `O_24` (`applyO24ToSlotStreamInPlace`) and role-swap (`applyRolePermutationInPlace`)
 *    sibling parity on the raw 40 Hz pre-Butterworth buffers (`qRawU`, `aRawU`, `qFiltOk`, `aFiltOk`)
 *    (unconditional in CI).
 *
 * Execution Tier: Tier 1 parallel-safe (zero shared mutable state across test methods; zero wall-clock
 * timing assertions).
 * Hardware Headroom Budget: single-threaded per test method (`<= 1` CPU thread, `< 64 MiB` transient
 * heap, safe under parallel Gradle forks leaving `>= 1` physical core and `>= 8 GB` RAM free).
 */
class AutoMountR5LinearFilterTest {

	companion object {
		private const val RAD_TO_DEG = 180.0 / PI
		private const val G1_HUMONGOUS_LIMIT_BYTES = 512 * 1024
		private const val MAX_300S_40HZ_N = 12_041

		private val SYNTH_TRUE_BONES_13 = doubleArrayOf(
			0.115, 0.088, 0.180, 0.180, 0.220, 0.042,
			0.415, 0.485, 0.265, 0.365, 0.092, 0.310, 0.285,
		)

		private val NIKKI_BONES_13 = doubleArrayOf(
			0.14266, 0.07949, 0.19991, 0.19991, 0.18464, 0.041122817,
			0.41781, 0.50828, 0.260, 0.350, 0.1041, 0.31701, 0.29422,
		)

		private val STRAP_REL_9 = arrayOf(
			doubleArrayOf(0.00, 0.02, -0.09), // HIP
			doubleArrayOf(0.00, 0.10, -0.09), // WAIST
			doubleArrayOf(0.00, 0.18, -0.10), // CHEST
			doubleArrayOf(-0.06, -0.20, -0.07), // L_TH
			doubleArrayOf(+0.06, -0.20, -0.07), // R_TH
			doubleArrayOf(-0.04, -0.21, -0.05), // L_SH
			doubleArrayOf(+0.04, -0.21, -0.05), // R_SH
			doubleArrayOf(-0.04, -0.14, +0.02), // L_UA
			doubleArrayOf(+0.04, -0.14, +0.02), // R_UA
		)

		private fun smoothWindow(t: Double, t0: Double, t1: Double, ramp: Double = 0.5): Double {
			if (t <= t0 || t >= t1) return 0.0
			val u0 = ((t - t0) / ramp).coerceIn(0.0, 1.0)
			val u1 = ((t1 - t) / ramp).coerceIn(0.0, 1.0)
			return (u0 * u0 * (3.0 - 2.0 * u0)) * (u1 * u1 * (3.0 - 2.0 * u1))
		}

		private fun wrapDeg(deg: Double): Double {
			var d = (deg + 180.0) % 360.0
			if (d < 0.0) d += 360.0
			return d - 180.0
		}

		private fun randomHaarMat3(rng: Random): DoubleArray {
			val x = rng.nextGaussian()
			val y = rng.nextGaussian()
			val z = rng.nextGaussian()
			val w = rng.nextGaussian()
			val inv = 1.0 / sqrt(x * x + y * y + z * z + w * w + 1e-30)
			val out = DoubleArray(9)
			IkMath.quatToMat3(x * inv, y * inv, z * inv, w * inv, out, 0)
			return out
		}

		private fun locateSessionsDir(): File? {
			System.getProperty("shark.sessionsDir")?.trim()?.takeIf { it.isNotEmpty() }?.let { raw ->
				val d = File(raw)
				if (d.isDirectory && hasPairedCaptures(d)) return d
			}
			val candidates = ArrayList<File>()
			var cur: File? = File(System.getProperty("user.dir") ?: ".").absoluteFile
			for (depth in 0 until 8) {
				if (cur == null) break
				candidates.add(File(cur, "sessions_highrate"))
				candidates.add(File(cur, "Inverse Kinematic Heading Recovery/sessions_highrate"))
				cur = cur.parentFile
			}
			candidates.add(File("E:/Development/SlimeVR/Inverse Kinematic Heading Recovery/sessions_highrate"))
			candidates.add(File("/home/nikki/Inverse Kinematic Heading Recovery/sessions_highrate"))
			return candidates.firstOrNull { it.isDirectory && hasPairedCaptures(it) }
		}

		private fun hasPairedCaptures(dir: File): Boolean = File(dir, "rec_2026-12-14_040823.slimebin").isFile &&
			File(dir, "autocalib_mounting_2026-12-14_040657.slimebin").isFile

		private fun loadSlimebinCaptureInput(file: File, tStartS: Double, tEndS: Double): Pair<UnifiedCalibrationSolver.CaptureInput, Double> {
			val sl = SlimebinTestCache.loadSlice(
				file = file,
				tStartS = tStartS,
				tEndS = tEndS,
				stride = 1,
				minStepS = 0.0,
			)
			val n = sl.t.size
			val t0 = if (n > 0) sl.t[0] else 0.0
			val tSec = DoubleArray(n) { sl.t[it] - t0 }
			val hmdPos = FloatArray(n * 3)
			val hmdRot = FloatArray(n * 4)
			val connMask = IntArray(n)
			val freshMask = IntArray(n)
			val qRaw = FloatArray(n * 9 * 4)
			val aRaw = FloatArray(n * 9 * 3)
			val hasHandL = BooleanArray(n)
			val handPosL = FloatArray(n * 3)
			val hasHandRotL = BooleanArray(n)
			val handRotL = FloatArray(n * 4)
			val handNeedResetL = BooleanArray(n) { true }
			val hasHandR = BooleanArray(n)
			val handPosR = FloatArray(n * 3)
			val hasHandRotR = BooleanArray(n)
			val handRotR = FloatArray(n * 4)
			val handNeedResetR = BooleanArray(n) { true }

			for (i in 0 until n) {
				val hp = sl.pHmd[i]
				val hq = sl.qHmd[i]
				hmdPos[i * 3 + 0] = hp.x
				hmdPos[i * 3 + 1] = hp.y
				hmdPos[i * 3 + 2] = hp.z
				hmdRot[i * 4 + 0] = hq.x
				hmdRot[i * 4 + 1] = hq.y
				hmdRot[i * 4 + 2] = hq.z
				hmdRot[i * 4 + 3] = hq.w

				val fl = sl.flags[i]
				val hl = (fl and (1 shl 13)) != 0
				val hr = (fl and (1 shl 14)) != 0
				hasHandL[i] = hl
				hasHandR[i] = hr
				hasHandRotL[i] = hl
				hasHandRotR[i] = hr
				if (hl) {
					val pl = sl.pLHand[i]
					val ql = sl.qLHand[i]
					handPosL[i * 3 + 0] = pl.x
					handPosL[i * 3 + 1] = pl.y
					handPosL[i * 3 + 2] = pl.z
					handRotL[i * 4 + 0] = ql.x
					handRotL[i * 4 + 1] = ql.y
					handRotL[i * 4 + 2] = ql.z
					handRotL[i * 4 + 3] = ql.w
				}
				if (hr) {
					val pr = sl.pRHand[i]
					val qr = sl.qRHand[i]
					handPosR[i * 3 + 0] = pr.x
					handPosR[i * 3 + 1] = pr.y
					handPosR[i * 3 + 2] = pr.z
					handRotR[i * 4 + 0] = qr.x
					handRotR[i * 4 + 1] = qr.y
					handRotR[i * 4 + 2] = qr.z
					handRotR[i * 4 + 3] = qr.w
				}

				val ages = sl.ageMsFlat[i]
				var cm = 0
				var fm = 0
				for (s in 0 until 9) {
					val c = (fl and (1 shl (15 + s))) != 0
					if (c) cm = cm or (1 shl s)
					val age = ages[s]
					if (c && age > -0.5f && age <= 100f) fm = fm or (1 shl s)
				}
				connMask[i] = cm
				freshMask[i] = fm
				System.arraycopy(sl.qRawFlat[i], 0, qRaw, i * 36, 36)
				System.arraycopy(sl.aRawFlat[i], 0, aRaw, i * 27, 27)
			}

			val dur = if (n > 1) tSec[n - 1] - tSec[0] else 0.0
			val input = UnifiedCalibrationSolver.CaptureInput(
				nFrames = n,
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
			return input to dur
		}

		private class SyntheticWalkResult(
			val input: UnifiedCalibrationSolver.CaptureInput,
			val psiBody0Rad: Double,
			val phiWorldTrue: DoubleArray,
			val rSbTrue: Array<DoubleArray>,
			val strapRel: Array<DoubleArray>,
			val rBoneStandTrue: Array<DoubleArray>,
			val originPosAll: Array<DoubleArray>,
			val rawWobbleRmsMps2: Double,
		)

		/**
		 * Generates an articulated 9-tracker walking + gentle bend synthetic capture with zero
		 * ground-truth mounting twist and coupled 6 Hz bilateral thigh/hip soft-tissue wobble
		 * (`R_wobble` + `p_trk = p_joint + R_wobble * u`).
		 */
		private fun generateSyntheticWalkingWith6HzWobble(
			seed: Long = 20261214L,
			durSec: Double = 28.0,
			fsHz: Double = 100.0,
			wobbleAmpRad: Double = 0.08, // ~4.6 deg peak 6 Hz soft-tissue thigh wobble (~16 m/s^2)
		): SyntheticWalkResult {
			val rng = Random(seed)
			val n = (durSec * fsHz).toInt()
			val dt = 1.0 / fsHz
			val tSec = DoubleArray(n) { it * dt }
			val bones = SYNTH_TRUE_BONES_13

			val lHead = bones[UnifiedCalibrationSolver.BONE_HEAD]
			val lNeck = bones[UnifiedCalibrationSolver.BONE_NECK]
			val lChTot = bones[UnifiedCalibrationSolver.BONE_UPPER_CHEST] + bones[UnifiedCalibrationSolver.BONE_CHEST]
			val lWa = bones[UnifiedCalibrationSolver.BONE_WAIST]
			val lHip = bones[UnifiedCalibrationSolver.BONE_HIP]
			val wHip = bones[UnifiedCalibrationSolver.BONE_HIPS_WIDTH]
			val lTh = bones[UnifiedCalibrationSolver.BONE_UPPER_LEG]
			val lLleg = bones[UnifiedCalibrationSolver.BONE_LOWER_LEG]
			val hAnk = 0.125 * lLleg
			val lTi = lLleg - hAnk
			val wSh = bones[UnifiedCalibrationSolver.BONE_SHOULDERS_WIDTH]
			val dSh = bones[UnifiedCalibrationSolver.BONE_SHOULDERS_DISTANCE]
			val lUa = bones[UnifiedCalibrationSolver.BONE_UPPER_ARM]
			val lLa = bones[UnifiedCalibrationSolver.BONE_LOWER_ARM]

			val rSbTrue = Array(9) { randomHaarMat3(rng) }
			val phiWorldTrue = DoubleArray(9) { (rng.nextDouble() * 2.0 - 1.0) * PI }
			val psiBody0Rad = 0.25

			val hmdPos = FloatArray(n * 3)
			val hmdRot = FloatArray(n * 4)
			val hasHandL = BooleanArray(n) { true }
			val handPosL = FloatArray(n * 3)
			val hasHandRotL = BooleanArray(n) { true }
			val handRotL = FloatArray(n * 4)
			val handNeedResetL = BooleanArray(n) { true }
			val hasHandR = BooleanArray(n) { true }
			val handPosR = FloatArray(n * 3)
			val hasHandRotR = BooleanArray(n) { true }
			val handRotR = FloatArray(n * 4)
			val handNeedResetR = BooleanArray(n) { true }

			val rWAll = Array(9) { DoubleArray(n * 9) }
			val rWobbleAll = Array(9) { DoubleArray(n * 9) }
			val originPosAll = Array(9) { DoubleArray(n * 3) }
			val pTrkRigidAll = Array(9) { DoubleArray(n * 3) }
			val pTrkWobbleAll = Array(9) { DoubleArray(n * 3) }

			val ryBody = DoubleArray(9)
			val mLoc = DoubleArray(9)
			val mWob = DoubleArray(9)
			val rW = Array(9) { DoubleArray(9) }
			val rWob = Array(9) { DoubleArray(9) }
			val rHmd = DoubleArray(9)
			val rFa = DoubleArray(9)
			val v3 = DoubleArray(3)
			val rBoneStandTrue = Array(9) { DoubleArray(9) }

			val ankLBaseX = -0.5 * wHip * cos(psiBody0Rad)
			val ankLBaseZ = +0.5 * wHip * sin(psiBody0Rad)

			for (i in 0 until n) {
				val t = tSec[i]
				val sHead = smoothWindow(t, 2.8, 5.2, 0.4)
				val sWalk = smoothWindow(t, 5.4, durSec - 2.6, 0.6)

				val bodyYaw = psiBody0Rad + sWalk * 0.70 * sin(0.55 * (t - 5.4))
				IkMath.rotYMat3(bodyYaw, ryBody, 0)

				val walkPhase = 2.0 * PI * 1.45 * (t - 5.4)
				val shPitchL = sWalk * 0.48 * sin(walkPhase)
				val shPitchR = sWalk * (-0.48 * sin(walkPhase))
				val thPitchL = sWalk * (-0.42 * sin(walkPhase) - 0.16 * (1.0 - cos(walkPhase)))
				val thPitchR = sWalk * (0.42 * sin(walkPhase) - 0.16 * (1.0 + cos(walkPhase)))
				val hipPitch = sWalk * 0.12 * sin(2.0 * walkPhase)
				val waPitch = sWalk * 0.09 * sin(2.0 * walkPhase)
				val chPitch = sWalk * 0.07 * sin(2.0 * walkPhase)
				val chRoll = sWalk * 0.10 * cos(walkPhase)
				val hipYaw = sWalk * 0.24 * sin(walkPhase)

				fun setBoneRot(slot: Int, rx: Double, ry: Double, rz: Double, wobRx: Double = 0.0, wobRy: Double = 0.0, wobRz: Double = 0.0) {
					IkMath.so3Exp(rx, ry, rz, mLoc, 0)
					IkMath.mat3Mul(ryBody, 0, mLoc, 0, rW[slot], 0)
					System.arraycopy(rW[slot], 0, rWAll[slot], i * 9, 9)
					if (wobRx != 0.0 || wobRy != 0.0 || wobRz != 0.0) {
						IkMath.so3Exp(wobRx, wobRy, wobRz, mWob, 0)
						IkMath.mat3Mul(rW[slot], 0, mWob, 0, rWob[slot], 0)
					} else {
						System.arraycopy(rW[slot], 0, rWob[slot], 0, 9)
					}
					System.arraycopy(rWob[slot], 0, rWobbleAll[slot], i * 9, 9)
				}

				// Bilateral 6.0 Hz gait-modulated soft-tissue wobble on L_TH / R_TH and HIP
				val envL = sWalk * (0.55 + 0.45 * sin(walkPhase))
				val envR = sWalk * (0.55 - 0.45 * sin(walkPhase))
				val w6a = sin(2.0 * PI * 6.0 * t)
				val w6b = cos(2.0 * PI * 6.0 * t + 0.4)
				val hipWob = sWalk * 0.25 * wobbleAmpRad

				setBoneRot(0, hipPitch, hipYaw, 0.5 * chRoll, hipWob * w6a, 0.5 * hipWob * w6b, hipWob * w6b)
				setBoneRot(1, waPitch, 0.5 * hipYaw, 0.75 * chRoll)
				setBoneRot(2, chPitch, 0.0, chRoll)
				setBoneRot(
					3,
					thPitchL,
					0.0,
					0.0,
					envL * wobbleAmpRad * w6a,
					+envL * wobbleAmpRad * w6b,
					-envL * 0.8 * wobbleAmpRad * w6a,
				)
				setBoneRot(
					4,
					thPitchR,
					0.0,
					0.0,
					envR * wobbleAmpRad * w6a,
					-envR * wobbleAmpRad * w6b,
					+envR * 0.8 * wobbleAmpRad * w6a,
				)
				setBoneRot(5, shPitchL, 0.0, 0.0)
				setBoneRot(6, shPitchR, 0.0, 0.0)

				val uaFlxL = sWalk * (0.50 * sin(walkPhase + 0.3) + 0.30 * sin(0.6 * (t - 5.4)))
				val uaFlxR = sWalk * (-0.50 * sin(walkPhase + 0.3) + 0.30 * cos(0.6 * (t - 5.4)))
				val uaAbdL = sWalk * (0.35 + 0.25 * cos(0.85 * walkPhase))
				val uaAbdR = sWalk * (0.35 + 0.25 * sin(0.85 * walkPhase))
				val uaYawL = sWalk * 0.30 * sin(0.7 * (t - 5.4))
				val uaYawR = sWalk * (-0.30 * cos(0.7 * (t - 5.4)))
				setBoneRot(7, uaFlxL, uaYawL, -uaAbdL)
				setBoneRot(8, uaFlxR, uaYawR, +uaAbdR)

				if (i == 0) {
					for (s in 0 until 9) System.arraycopy(rW[s], 0, rBoneStandTrue[s], 0, 9)
				}

				val headYaw = sHead * 0.65 * sin(2.0 * PI * (t - 2.8) / 2.2)
				val headPitch = sHead * 0.35 * sin(2.0 * PI * (t - 2.8) / 1.7) + 0.25 * chPitch
				val headRoll = sHead * 0.18 * sin(2.0 * PI * (t - 2.8) / 2.0)
				IkMath.so3Exp(headPitch, headYaw, headRoll, mLoc, 0)
				IkMath.mat3Mul(ryBody, 0, mLoc, 0, rHmd, 0)
				val qH = IkMath.mat3ToQuat(rHmd, 0)
				hmdRot[i * 4 + 0] = qH.x
				hmdRot[i * 4 + 1] = qH.y
				hmdRot[i * 4 + 2] = qH.z
				hmdRot[i * 4 + 3] = qH.w

				val walkTx = sWalk * 0.65 * sin(1.35 * (t - 5.4))
				val walkTz = sWalk * (-0.65 * (1.0 - cos(1.05 * (t - 5.4))))
				val walkLiftL = sWalk * 0.05 * max(0.0, sin(walkPhase))
				val ankLx = ankLBaseX + walkTx
				val ankLy = hAnk + walkLiftL
				val ankLz = ankLBaseZ + walkTz

				val knLx = ankLx + lTi * rW[5][1]
				val knLy = ankLy + lTi * rW[5][4]
				val knLz = ankLz + lTi * rW[5][7]
				val hsLx = knLx + lTh * rW[3][1]
				val hsLy = knLy + lTh * rW[3][4]
				val hsLz = knLz + lTh * rW[3][7]
				val hipX = hsLx + 0.5 * wHip * rW[0][0]
				val hipY = hsLy + 0.5 * wHip * rW[0][3]
				val hipZ = hsLz + 0.5 * wHip * rW[0][6]

				val hsRx = hipX + 0.5 * wHip * rW[0][0]
				val hsRy = hipY + 0.5 * wHip * rW[0][3]
				val hsRz = hipZ + 0.5 * wHip * rW[0][6]
				val knRx = hsRx - lTh * rW[4][1]
				val knRy = hsRy - lTh * rW[4][4]
				val knRz = hsRz - lTh * rW[4][7]

				val waX = hipX + lHip * rW[0][1]
				val waY = hipY + lHip * rW[0][4]
				val waZ = hipZ + lHip * rW[0][7]
				val chX = waX + lWa * rW[1][1]
				val chY = waY + lWa * rW[1][4]
				val chZ = waZ + lWa * rW[1][7]
				val c7X = chX + lChTot * rW[2][1]
				val c7Y = chY + lChTot * rW[2][4]
				val c7Z = chZ + lChTot * rW[2][7]

				val headX = c7X + lNeck * rHmd[1] - lHead * rHmd[2]
				val headY = c7Y + lNeck * rHmd[4] - lHead * rHmd[5]
				val headZ = c7Z + lNeck * rHmd[7] - lHead * rHmd[8]
				hmdPos[i * 3 + 0] = headX.toFloat()
				hmdPos[i * 3 + 1] = headY.toFloat()
				hmdPos[i * 3 + 2] = headZ.toFloat()

				val shLx = c7X - 0.5 * wSh * rW[2][0] - dSh * rW[2][1]
				val shLy = c7Y - 0.5 * wSh * rW[2][3] - dSh * rW[2][4]
				val shLz = c7Z - 0.5 * wSh * rW[2][6] - dSh * rW[2][7]
				val shRx = c7X + 0.5 * wSh * rW[2][0] - dSh * rW[2][1]
				val shRy = c7Y + 0.5 * wSh * rW[2][3] - dSh * rW[2][4]
				val shRz = c7Z + 0.5 * wSh * rW[2][6] - dSh * rW[2][7]

				val elLx = shLx - lUa * rW[7][1]
				val elLy = shLy - lUa * rW[7][4]
				val elLz = shLz - lUa * rW[7][7]
				val elRx = shRx - lUa * rW[8][1]
				val elRy = shRy - lUa * rW[8][4]
				val elRz = shRz - lUa * rW[8][7]

				val elbowBendL = 1.65 + 0.25 * sin(1.1 * t)
				val elbowBendR = 1.65 + 0.25 * cos(1.1 * t)
				IkMath.so3Exp(elbowBendL, 0.0, 0.0, mLoc, 0)
				IkMath.mat3Mul(rW[7], 0, mLoc, 0, rFa, 0)
				handPosL[i * 3 + 0] = (elLx - lLa * rFa[1]).toFloat()
				handPosL[i * 3 + 1] = (elLy - lLa * rFa[4]).toFloat()
				handPosL[i * 3 + 2] = (elLz - lLa * rFa[7]).toFloat()
				val qHl = IkMath.mat3ToQuat(rFa, 0)
				handRotL[i * 4 + 0] = qHl.x
				handRotL[i * 4 + 1] = qHl.y
				handRotL[i * 4 + 2] = qHl.z
				handRotL[i * 4 + 3] = qHl.w

				IkMath.so3Exp(elbowBendR, 0.0, 0.0, mLoc, 0)
				IkMath.mat3Mul(rW[8], 0, mLoc, 0, rFa, 0)
				handPosR[i * 3 + 0] = (elRx - lLa * rFa[1]).toFloat()
				handPosR[i * 3 + 1] = (elRy - lLa * rFa[4]).toFloat()
				handPosR[i * 3 + 2] = (elRz - lLa * rFa[7]).toFloat()
				val qHr = IkMath.mat3ToQuat(rFa, 0)
				handRotR[i * 4 + 0] = qHr.x
				handRotR[i * 4 + 1] = qHr.y
				handRotR[i * 4 + 2] = qHr.z
				handRotR[i * 4 + 3] = qHr.w

				val origins = arrayOf(
					doubleArrayOf(hipX, hipY, hipZ),
					doubleArrayOf(waX, waY, waZ),
					doubleArrayOf(chX, chY, chZ),
					doubleArrayOf(hsLx, hsLy, hsLz),
					doubleArrayOf(hsRx, hsRy, hsRz),
					doubleArrayOf(knLx, knLy, knLz),
					doubleArrayOf(knRx, knRy, knRz),
					doubleArrayOf(shLx, shLy, shLz),
					doubleArrayOf(shRx, shRy, shRz),
				)
				for (s in 0 until 9) {
					val o = origins[s]
					originPosAll[s][i * 3 + 0] = o[0]
					originPosAll[s][i * 3 + 1] = o[1]
					originPosAll[s][i * 3 + 2] = o[2]
					val sr = STRAP_REL_9[s]
					IkMath.mat3MulVec(rW[s], 0, sr[0], sr[1], sr[2], v3, 0)
					pTrkRigidAll[s][i * 3 + 0] = o[0] + v3[0]
					pTrkRigidAll[s][i * 3 + 1] = o[1] + v3[1]
					pTrkRigidAll[s][i * 3 + 2] = o[2] + v3[2]

					IkMath.mat3MulVec(rWob[s], 0, sr[0], sr[1], sr[2], v3, 0)
					pTrkWobbleAll[s][i * 3 + 0] = o[0] + v3[0]
					pTrkWobbleAll[s][i * 3 + 1] = o[1] + v3[1]
					pTrkWobbleAll[s][i * 3 + 2] = o[2] + v3[2]
				}
			}

			val qRaw = FloatArray(n * 9 * 4)
			val aRaw = FloatArray(n * 9 * 3)
			val invDt2 = 1.0 / (dt * dt)
			val ryNegPhi = DoubleArray(9)
			val mTmp = DoubleArray(9)
			val rRawK = DoubleArray(9)
			var wobSqSum = 0.0
			var wobCount = 0

			for (s in 0 until 9) {
				IkMath.rotYMat3(-phiWorldTrue[s], ryNegPhi, 0)
				val pArr = pTrkWobbleAll[s]
				val pRig = pTrkRigidAll[s]
				val rArr = rWobbleAll[s]
				for (i in 0 until n) {
					val im = max(0, i - 1)
					val ip = min(n - 1, i + 1)
					val axW = if (i in 1 until n - 1) (pArr[ip * 3 + 0] - 2.0 * pArr[i * 3 + 0] + pArr[im * 3 + 0]) * invDt2 else 0.0
					val ayW = if (i in 1 until n - 1) (pArr[ip * 3 + 1] - 2.0 * pArr[i * 3 + 1] + pArr[im * 3 + 1]) * invDt2 else 0.0
					val azW = if (i in 1 until n - 1) (pArr[ip * 3 + 2] - 2.0 * pArr[i * 3 + 2] + pArr[im * 3 + 2]) * invDt2 else 0.0
					if ((s == 3 || s == 4) && i in (n / 4) until (3 * n / 4)) {
						val rxW = (pRig[ip * 3 + 0] - 2.0 * pRig[i * 3 + 0] + pRig[im * 3 + 0]) * invDt2
						val ryW = (pRig[ip * 3 + 1] - 2.0 * pRig[i * 3 + 1] + pRig[im * 3 + 1]) * invDt2
						val rzW = (pRig[ip * 3 + 2] - 2.0 * pRig[i * 3 + 2] + pRig[im * 3 + 2]) * invDt2
						val dx = axW - rxW
						val dy = ayW - ryW
						val dz = azW - rzW
						wobSqSum += dx * dx + dy * dy + dz * dz
						wobCount++
					}

					IkMath.mat3Mul(ryNegPhi, 0, rArr, i * 9, mTmp, 0)
					IkMath.mat3MulTransB(mTmp, 0, rSbTrue[s], 0, rRawK, 0)
					val qk = IkMath.mat3ToQuat(rRawK, 0)
					val qOff = (i * 9 + s) * 4
					qRaw[qOff + 0] = qk.x
					qRaw[qOff + 1] = qk.y
					qRaw[qOff + 2] = qk.z
					qRaw[qOff + 3] = qk.w

					IkMath.mat3MulVec(ryNegPhi, 0, axW, ayW, azW, v3, 0)
					val aOff = (i * 9 + s) * 3
					aRaw[aOff + 0] = v3[0].toFloat()
					aRaw[aOff + 1] = v3[1].toFloat()
					aRaw[aOff + 2] = v3[2].toFloat()
				}
			}

			val all9Mask = 0x1FF
			val input = UnifiedCalibrationSolver.CaptureInput(
				nFrames = n,
				kSlots = 9,
				tSec = tSec,
				hmdPos = hmdPos,
				hmdRot = hmdRot,
				connMask = IntArray(n) { all9Mask },
				freshMask = IntArray(n) { all9Mask },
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
			val wobbleRms = sqrt(wobSqSum / max(1, wobCount))
			return SyntheticWalkResult(input, psiBody0Rad, phiWorldTrue, rSbTrue, STRAP_REL_9, rBoneStandTrue, originPosAll, wobbleRms)
		}
	}

	/**
	 * Test 1 (CI-unconditional): Synthetic walking + 6 Hz soft-tissue thigh/hip wobble verifies
	 * exact `aSvf + ktSvf * u` linear invariance across knee/hip edges and zero bilateral leg split
	 * (`< 1.5 deg`) and `< 1.5 deg` leg MAE in full `UnifiedCalibrationSolver.solve`.
	 */
	@Test
	fun test1_SyntheticWalkingWith6HzThighWobbleLinearInvarianceAndZeroSplit() {
		// 1A. Exact 40 Hz grid drives CalibPreprocess + CalibCoresets directly (zero resampling
		// discretization skew) to verify `aSvf + ktSvf * u == L[a_joint]` linear invariance under
		// strong 6 Hz soft-tissue wobble.
		val synth40 = generateSyntheticWalkingWith6HzWobble(seed = 20261214L, durSec = 28.0, fsHz = 40.0, wobbleAmpRad = 0.08)
		assertTrue(
			synth40.rawWobbleRmsMps2 > 2.0,
			"Expected strong 6 Hz thigh wobble (> 2.0 m/s^2 RMS), got ${synth40.rawWobbleRmsMps2}",
		)
		val proc = UnifiedCalibrationSolver.preprocessCapture(synth40.input, workspace = null)
		assertNotNull(proc, "preprocessCapture returned null on synthetic walking")
		proc!!
		try {
			val stand = UnifiedCalibrationSolver.selectStandAnchor(proc)
			val coresets = UnifiedCalibrationSolver.buildChainCoresets(proc, stand)
			assertTrue(coresets.mSvf >= 40, "Expected >= 40 SVF coreset frames, got ${coresets.mSvf}")

			// Verify exact linear-operator invariance `R_y(phi_s) * (aSvf[s] + ktSvf[s] * u_origin[s]) == L[a_origin[s]]`
			// on all three 6 Hz wobbling trackers (HIP, L_TH, R_TH).
			val ryPos = DoubleArray(9)
			val uStand = DoubleArray(3)
			val tmp = DoubleArray(3)
			val jointPred = DoubleArray(3)
			val zpCheck = ZpFilterScratch(proc.n)
			val origPos40 = DoubleArray(proc.n * 3)
			val origAccSvf = DoubleArray(proc.n * 3)
			val chunkIn = DoubleArray(proc.n * 3)
			val chunkD2 = DoubleArray(proc.n * 3)
			val chunkT = DoubleArray(proc.n)
			val allOk = BooleanArray(proc.n) { true }
			val rawT = synth40.input.tSec
			val rawN = synth40.input.nFrames
			val t0Trim = proc.tSec[0]
			val tOff = rawT[0] + ((rawN - proc.n) / 2) * proc.dt

			for (slot in intArrayOf(UnifiedCalibrationSolver.SLOT_HIP, UnifiedCalibrationSolver.SLOT_L_TH, UnifiedCalibrationSolver.SLOT_R_TH)) {
				val aS = coresets.aSvf[slot]!!
				val ktS = coresets.ktSvf[slot]!!
				val oPos = synth40.originPosAll[slot]
				for (i in 0 until proc.n) {
					val ti = proc.tSec[i] + tOff - t0Trim
					val fi = (ti / (rawT[1] - rawT[0])).coerceIn(0.0, (rawN - 1).toDouble())
					val i0 = min(rawN - 2, fi.toInt())
					val al = fi - i0
					for (c in 0 until 3) {
						origPos40[i * 3 + c] = oPos[i0 * 3 + c] * (1.0 - al) + oPos[(i0 + 1) * 3 + c] * al
					}
				}
				UnifiedCalibrationSolver.zeroPhaseSvf4Chunks3(
					origPos40,
					proc.n,
					proc.tSec,
					allOk,
					UnifiedCalibrationSolver.DEFAULT_R5_SVF_FC_HZ,
					zpCheck,
					null,
					origAccSvf,
					chunkIn,
					null,
					chunkD2,
					chunkT,
					null,
				)

				// Exact lever arm in stand.rRaw0[slot]'s frame:
				// R_raw(t) * stand.rRaw0^T * uSlot == R_y(-phi) * R_wob(t) * (-strapRel)
				// <=> uSlot = stand.rRaw0[slot] * rSbTrue[slot] * (-strapRel[slot])
				val uSlot = DoubleArray(3)
				IkMath.mat3MulVec(
					synth40.rSbTrue[slot],
					0,
					-synth40.strapRel[slot][0],
					-synth40.strapRel[slot][1],
					-synth40.strapRel[slot][2],
					tmp,
					0,
				)
				IkMath.mat3MulVec(stand.rRaw0[slot], 0, tmp[0], tmp[1], tmp[2], uSlot, 0)
				IkMath.rotYMat3(synth40.phiWorldTrue[slot], ryPos, 0)

				var sq = 0.0
				var cnt = 0
				for (m in 0 until coresets.mSvf) {
					val f = ((coresets.svfT[m] - proc.tSec[0]) / proc.dt + 0.5).toInt()
					if (f < 80 || f >= proc.n - 80) continue
					if (!coresets.observed(m, UnifiedCalibrationSolver.SLOT_HIP, slot) && slot != UnifiedCalibrationSolver.SLOT_HIP) continue
					val ao = m * 3
					val ko = m * 9
					IkMath.mat3MulVec(ktS, ko, uSlot[0], uSlot[1], uSlot[2], uStand, 0)
					IkMath.mat3MulVec(ryPos, 0, aS[ao] + uStand[0], aS[ao + 1] + uStand[1], aS[ao + 2] + uStand[2], jointPred, 0)
					val dx = jointPred[0] - origAccSvf[f * 3 + 0]
					val dy = jointPred[1] - origAccSvf[f * 3 + 1]
					val dz = jointPred[2] - origAccSvf[f * 3 + 2]
					sq += dx * dx + dy * dy + dz * dz
					cnt++
				}
				assertTrue(cnt >= 20, "Expected >= 20 interior SVF coreset frames on slot $slot, got $cnt")
				val rms = sqrt(sq / cnt)
				assertTrue(
					rms < 0.30 && rms < 0.03 * synth40.rawWobbleRmsMps2,
					String.format(
						Locale.US,
						"Linear SVF4 invariance violated on wobbling slot %d: rms=%.4f m/s^2 >= 0.30 (raw 6 Hz wobble=%.2f m/s^2)",
						slot,
						rms,
						synth40.rawWobbleRmsMps2,
					),
				)
			}
		} finally {
			proc.release()
		}

		// 1B. Full UnifiedCalibrationSolver.solve (Auto-Mount mode) at realistic 100 Hz input rate
		// with strong 6 Hz soft-tissue thigh/hip wobble.
		val synth = generateSyntheticWalkingWith6HzWobble(seed = 20261214L, durSec = 28.0, fsHz = 100.0, wobbleAmpRad = 0.08)
		val res = UnifiedCalibrationSolver.solve(
			input = synth.input,
			config = UnifiedCalibrationSolver.SolveConfig(
				fixedBoneLengths = true,
				initialBoneLengthsM = SYNTH_TRUE_BONES_13,
				enableRoleVerification = false,
			),
		)
		assertTrue(res.solved, "Auto-Mount solve failed on synthetic walking + 6 Hz wobble: ${res.message}")

		// Extract solved mounting yaw error on L_TH(3), R_TH(4), L_SH(5), R_SH(6)
		// At StandLock i0, R_solved(i0) = R_y(psiBody0 + stanceDy[k]) * exp(slouchXZ[k]),
		// while ground truth has stanceDy == 0 for every bone.
		val errLTh = wrapDeg(res.stanceDyRad[UnifiedCalibrationSolver.SLOT_L_TH] * RAD_TO_DEG)
		val errRTh = wrapDeg(res.stanceDyRad[UnifiedCalibrationSolver.SLOT_R_TH] * RAD_TO_DEG)
		val errLSh = wrapDeg(res.stanceDyRad[UnifiedCalibrationSolver.SLOT_L_SH] * RAD_TO_DEG)
		val errRSh = wrapDeg(res.stanceDyRad[UnifiedCalibrationSolver.SLOT_R_SH] * RAD_TO_DEG)
		val thSplit = abs(wrapDeg(errLTh - errRTh))
		val shSplit = abs(wrapDeg(errLSh - errRSh))
		val legMae = (abs(errLTh) + abs(errRTh) + abs(errLSh) + abs(errRSh)) * 0.25

		assertTrue(
			thSplit < 1.5,
			String.format(Locale.US, "Thigh bilateral split %.3f deg >= 1.5 deg (L_TH=%.3f, R_TH=%.3f)", thSplit, errLTh, errRTh),
		)
		assertTrue(
			shSplit < 1.5,
			String.format(Locale.US, "Shin bilateral split %.3f deg >= 1.5 deg (L_SH=%.3f, R_SH=%.3f)", shSplit, errLSh, errRSh),
		)
		assertTrue(
			legMae < 1.5,
			String.format(Locale.US, "Leg MAE %.3f deg >= 1.5 deg (L_TH=%.3f, R_TH=%.3f, L_SH=%.3f, R_SH=%.3f)", legMae, errLTh, errRTh, errLSh, errRSh),
		)
	}

	/**
	 * Test 2 (CI-unconditional): Verifies exact `zeroPhaseSvf4Chunks3` linear-operator commutation
	 * `L[a + d2(R) * u] == L[a] + d2(L[R]) * u`, 6 Hz wobble attenuation, G1GC `< 512 KiB` array
	 * budget at 300 s / 40 Hz, `PreprocessedStream.release()` cleanup, and ZERO raw 40 Hz buffer
	 * allocation when `workspace != null` (`LiveSwapMonitor` path).
	 */
	@Test
	fun test2_ZeroPhaseSvf4CommutationG1GcBudgetReleaseAndWorkspaceZeroRaw() {
		// 2A. Exact linear-operator commutation L[a + d2(R)*u] == L[a] + d2(L[R])*u across 2 chunks
		val fs = 40.0
		val dt = 1.0 / fs
		val n = 1200 // 30 s @ 40 Hz
		val t = DoubleArray(n) { it * dt }
		val valid = BooleanArray(n) { it !in 540..560 } // interior 0.5 s gap testing multi-chunk isolation
		val fcHz = UnifiedCalibrationSolver.DEFAULT_R5_SVF_FC_HZ
		val u = doubleArrayOf(0.06, -0.18, -0.07)

		val aJoint = DoubleArray(n * 3)
		val rRows = Array(3) { DoubleArray(n * 3) }
		val d2RRows = Array(3) { DoubleArray(n * 3) }
		val rMat = DoubleArray(9)
		val wobbleOnly = DoubleArray(n * 3)
		for (i in 0 until n) {
			val ti = t[i]
			aJoint[i * 3 + 0] = 1.4 * sin(2.0 * PI * 1.1 * ti) + 0.5 * cos(2.0 * PI * 2.1 * ti)
			aJoint[i * 3 + 1] = 0.8 * cos(2.0 * PI * 1.3 * ti)
			aJoint[i * 3 + 2] = -1.2 * sin(2.0 * PI * 0.9 * ti + 0.3)

			val rx = 0.45 * sin(2.0 * PI * 1.2 * ti) + 0.14 * sin(2.0 * PI * 6.0 * ti)
			val ry = 0.30 * cos(2.0 * PI * 0.8 * ti) + 0.11 * cos(2.0 * PI * 6.0 * ti + 0.5)
			val rz = 0.25 * sin(2.0 * PI * 1.5 * ti + 0.7) + 0.09 * sin(2.0 * PI * 6.0 * ti + 1.1)
			IkMath.so3Exp(rx, ry, rz, rMat, 0)
			for (row in 0 until 3) {
				val ro = row * 3
				val io = i * 3
				rRows[row][io + 0] = rMat[ro + 0]
				rRows[row][io + 1] = rMat[ro + 1]
				rRows[row][io + 2] = rMat[ro + 2]
			}
			wobbleOnly[i * 3 + 0] = sin(2.0 * PI * 6.0 * ti)
			wobbleOnly[i * 3 + 1] = cos(2.0 * PI * 6.0 * ti)
			wobbleOnly[i * 3 + 2] = sin(2.0 * PI * 6.0 * ti + 0.8)
		}

		// Compute discrete d2(R) per valid chunk using the exact same centralDiff2NonUniform operator
		val tmpIn = DoubleArray(n * 3)
		val tmpD2 = DoubleArray(n * 3)
		val tmpT = DoubleArray(n)
		for (row in 0 until 3) {
			var i = 0
			while (i < n) {
				if (!valid[i]) {
					i++
					continue
				}
				var j = i
				while (j < n && valid[j]) j++
				val len = j - i
				System.arraycopy(t, i, tmpT, 0, len)
				System.arraycopy(rRows[row], i * 3, tmpIn, 0, len * 3)
				DspFilters.centralDiff2NonUniform(tmpIn, len, 3, tmpT, UnifiedCalibrationSolver.GAP_RESET_S, tmpD2)
				System.arraycopy(tmpD2, 0, d2RRows[row], i * 3, len * 3)
				i = j
			}
		}

		val aTotal = DoubleArray(n * 3)
		for (i in 0 until n) {
			val io = i * 3
			for (row in 0 until 3) {
				val d2u = d2RRows[row][io + 0] * u[0] + d2RRows[row][io + 1] * u[1] + d2RRows[row][io + 2] * u[2]
				aTotal[io + row] = aJoint[io + row] + d2u
			}
		}

		val zp = ZpFilterScratch(n)
		val chunkIn = DoubleArray(n * 3)
		val chunkOut = DoubleArray(n * 3)
		val chunkD2 = DoubleArray(n * 3)
		val chunkT = DoubleArray(n)

		val lhs = DoubleArray(n * 3)
		UnifiedCalibrationSolver.zeroPhaseSvf4Chunks3(aTotal, n, t, valid, fcHz, zp, lhs, null, chunkIn, chunkOut, null, chunkT, null)

		val aJointFilt = DoubleArray(n * 3)
		UnifiedCalibrationSolver.zeroPhaseSvf4Chunks3(aJoint, n, t, valid, fcHz, zp, aJointFilt, null, chunkIn, chunkOut, null, chunkT, null)

		val rhs = aJointFilt.copyOf()
		val d2FiltRow = DoubleArray(n * 3)
		for (row in 0 until 3) {
			UnifiedCalibrationSolver.zeroPhaseSvf4Chunks3(rRows[row], n, t, valid, fcHz, zp, null, d2FiltRow, chunkIn, null, chunkD2, chunkT, null)
			for (i in 0 until n) {
				val io = i * 3
				rhs[io + row] += d2FiltRow[io + 0] * u[0] + d2FiltRow[io + 1] * u[1] + d2FiltRow[io + 2] * u[2]
			}
		}

		// Verify strict commutation in chunk interiors (2.5 s margin from chunk edges)
		var maxErr = 0.0
		var checked = 0
		for (i in 0 until n) {
			val inChunk1 = i in 100..439
			val inChunk2 = i in 661..(n - 101)
			if (!inChunk1 && !inChunk2) continue
			for (c in 0 until 3) {
				maxErr = max(maxErr, abs(lhs[i * 3 + c] - rhs[i * 3 + c]))
			}
			checked++
		}
		assertTrue(checked >= 600, "Expected >= 600 interior samples checked, got $checked")
		assertTrue(
			maxErr < 1e-6,
			String.format(Locale.US, "Linear-operator commutation L[a+d2(R)*u] vs L[a]+d2(L[R])*u failed: maxErr=%.3e", maxErr),
		)

		// Verify 6 Hz soft-tissue wobble attenuation at fc = 3.5 Hz (theoretical ~0.102x / -19.8 dB)
		val wobbleFilt = DoubleArray(n * 3)
		UnifiedCalibrationSolver.zeroPhaseSvf4Chunks3(wobbleOnly, n, t, valid, fcHz, zp, wobbleFilt, null, chunkIn, chunkOut, null, chunkT, null)
		var rawSq = 0.0
		var filtSq = 0.0
		for (i in 100..439) {
			for (c in 0 until 3) {
				val rw = wobbleOnly[i * 3 + c]
				val fw = wobbleFilt[i * 3 + c]
				rawSq += rw * rw
				filtSq += fw * fw
			}
		}
		val attenRatio = sqrt(filtSq / rawSq)
		assertTrue(
			attenRatio < 0.14,
			String.format(Locale.US, "Expected 6 Hz wobble attenuation < 0.14x at fc=%.1f Hz, got %.4f", fcHz, attenRatio),
		)

		// 2A-Band2. Verify Band-2 linear 2x zpButter2 (4.2 Hz) commutation, 2.5 Hz lever-arm SNR, and 6/10 Hz EIV rejection
		val fcStrap = UnifiedCalibrationSolver.DEFAULT_STRAP_BUTTER2_FC_HZ
		val strapPasses = UnifiedCalibrationSolver.DEFAULT_STRAP_BUTTER2_PASSES
		val lhsB2 = DoubleArray(n * 3)
		val aFiltB2 = DoubleArray(n * 3)
		val kColB2 = DoubleArray(n * 3)
		val rhsB2 = DoubleArray(n * 3)
		UnifiedCalibrationSolver.zeroPhaseButter2Chunks3(aTotal, n, t, valid, fcStrap, zp, lhsB2, null, chunkIn, chunkOut, null, chunkT, null, passes = strapPasses)
		UnifiedCalibrationSolver.zeroPhaseButter2Chunks3(aJoint, n, t, valid, fcStrap, zp, aFiltB2, null, chunkIn, chunkOut, null, chunkT, null, passes = strapPasses)
		System.arraycopy(aFiltB2, 0, rhsB2, 0, n * 3)
		for (row in 0 until 3) {
			UnifiedCalibrationSolver.zeroPhaseButter2Chunks3(rRows[row], n, t, valid, fcStrap, zp, null, kColB2, chunkIn, chunkOut, chunkD2, chunkT, null, passes = strapPasses)
			for (i in 0 until n) {
				val io = i * 3
				rhsB2[io + row] += kColB2[io + 0] * u[0] + kColB2[io + 1] * u[1] + kColB2[io + 2] * u[2]
			}
		}
		var maxErrB2 = 0.0
		for (i in 0 until n) {
			val inChunk1 = i in 100..439
			val inChunk2 = i in 661..(n - 101)
			if (!inChunk1 && !inChunk2) continue
			for (c in 0 until 3) maxErrB2 = max(maxErrB2, abs(lhsB2[i * 3 + c] - rhsB2[i * 3 + c]))
		}
		assertTrue(
			maxErrB2 < 1e-6,
			String.format(Locale.US, "Band-2 2x zpButter2 linear commutation failed: maxErr=%.3e", maxErrB2),
		)
		val tone25 = DoubleArray(n * 3) { idx -> sin(2.0 * PI * 2.5 * t[idx / 3]) }
		val tone25B2 = DoubleArray(n * 3)
		val tone25B1 = DoubleArray(n * 3)
		UnifiedCalibrationSolver.zeroPhaseButter2Chunks3(tone25, n, t, valid, fcStrap, zp, tone25B2, null, chunkIn, chunkOut, null, chunkT, null, passes = strapPasses)
		UnifiedCalibrationSolver.zeroPhaseSvf4Chunks3(tone25, n, t, valid, fcHz, zp, tone25B1, null, chunkIn, chunkOut, null, chunkT, null)
		var sqRaw25 = 0.0
		var sqB225 = 0.0
		var sqB125 = 0.0
		for (i in 100..439) {
			val v = tone25[i * 3]
			val v2 = tone25B2[i * 3]
			val v1 = tone25B1[i * 3]
			sqRaw25 += v * v
			sqB225 += v2 * v2
			sqB125 += v1 * v1
		}
		val gainB2 = sqrt(sqB225 / sqRaw25)
		val gainB1 = sqrt(sqB125 / sqRaw25)
		assertTrue(
			gainB2 > 0.68 && gainB2 > 3.5 * gainB1,
			String.format(Locale.US, "Expected Band-2 2.5 Hz gain > 0.68 and > 3.5x Band-1, got B2=%.3f vs B1=%.3f", gainB2, gainB1),
		)
		// Verify 8th-order 2x zpButter2 strongly suppresses 6 Hz soft-tissue wobble and 10 Hz d2/dt2 EIV noise
		val tone6 = DoubleArray(n * 3) { idx -> sin(2.0 * PI * 6.0 * t[idx / 3]) }
		val tone6B2 = DoubleArray(n * 3)
		UnifiedCalibrationSolver.zeroPhaseButter2Chunks3(tone6, n, t, valid, fcStrap, zp, tone6B2, null, chunkIn, chunkOut, null, chunkT, null, passes = strapPasses)
		var sqWob6 = 0.0
		var sqB26 = 0.0
		for (i in 100..439) {
			val vw = tone6[i * 3]
			val vf = tone6B2[i * 3]
			sqWob6 += vw * vw
			sqB26 += vf * vf
		}
		val gain6B2 = sqrt(sqB26 / sqWob6)
		assertTrue(
			gain6B2 < 0.05,
			String.format(Locale.US, "Expected Band-2 2x zpButter2 6 Hz gain < 0.05 (prevents wobble EIV), got %.4f", gain6B2),
		)
		val tone10 = DoubleArray(n * 3) { idx -> sin(2.0 * PI * 10.0 * t[idx / 3]) }
		val tone10D2B2 = DoubleArray(n * 3)
		UnifiedCalibrationSolver.zeroPhaseButter2Chunks3(tone10, n, t, valid, fcStrap, zp, null, tone10D2B2, chunkIn, chunkOut, chunkD2, chunkT, null, passes = strapPasses)
		var sq10 = 0.0
		var sq10D2 = 0.0
		for (i in 100..439) {
			val v10 = tone10[i * 3]
			val vd = tone10D2B2[i * 3]
			sq10 += v10 * v10
			sq10D2 += vd * vd
		}
		val d2Gain10 = sqrt(sq10D2 / sq10)
		assertTrue(
			d2Gain10 < 5.0,
			String.format(Locale.US, "Expected Band-2 2x zpButter2 10 Hz d2/dt2 gain < 5.0 s^-2 (1x was ~119 s^-2), got %.2f", d2Gain10),
		)

		// 2B. Verify worst-case 300 s @ 40 Hz (n = 12,041) arrays stay strictly < 512 KiB (G1GC humongous cliff)
		val maxRawFloat4Bytes = MAX_300S_40HZ_N * 4 * 4 // hmdQuatRaw / qRawU
		val maxRawFloat3Bytes = MAX_300S_40HZ_N * 3 * 4 // hmdPosRaw / aRawU
		val maxSvfDouble3Bytes = MAX_300S_40HZ_N * 3 * 8 // buf3 / out3 / d2Buf / chunkIn / chunkOut / chunkD2
		val zp300 = ZpFilterScratch(MAX_300S_40HZ_N)
		zp300.ensureSlice(MAX_300S_40HZ_N, 3, needD2 = true)
		val maxZpBytes = maxOf(
			zp300.inSlice.size * 8,
			zp300.pass1Slice.size * 8,
			zp300.filtSlice.size * 8,
			zp300.d2Slice.size * 8,
		)
		assertTrue(maxRawFloat4Bytes < G1_HUMONGOUS_LIMIT_BYTES, "FloatArray(n*4) = $maxRawFloat4Bytes >= 512 KiB")
		assertTrue(maxRawFloat3Bytes < G1_HUMONGOUS_LIMIT_BYTES, "FloatArray(n*3) = $maxRawFloat3Bytes >= 512 KiB")
		assertTrue(maxSvfDouble3Bytes < G1_HUMONGOUS_LIMIT_BYTES, "DoubleArray(n*3) = $maxSvfDouble3Bytes >= 512 KiB")
		assertTrue(maxZpBytes < G1_HUMONGOUS_LIMIT_BYTES, "ZpFilterScratch(n, d=3) array = $maxZpBytes >= 512 KiB")

		// 2C. Verify PreprocessedStream.release() clears ALL raw 40 Hz buffers
		val synth = generateSyntheticWalkingWith6HzWobble(seed = 20261215L, durSec = 10.0, fsHz = 50.0, wobbleAmpRad = 0.04)
		val proc = UnifiedCalibrationSolver.preprocessCapture(synth.input, workspace = null)
		assertNotNull(proc, "preprocessCapture(workspace=null) returned null")
		proc!!
		assertNotNull(proc.hmdPosRaw, "Expected hmdPosRaw allocated when workspace == null")
		assertNotNull(proc.hmdQuatRaw, "Expected hmdQuatRaw allocated when workspace == null")
		assertNotNull(proc.hmdFiltOk, "Expected hmdFiltOk allocated when workspace == null")
		for (k in proc.activeSlots) {
			assertNotNull(proc.qRawU[k], "Expected qRawU[$k] allocated when workspace == null")
			assertNotNull(proc.aRawU[k], "Expected aRawU[$k] allocated when workspace == null")
			assertNotNull(proc.qFiltOk[k], "Expected qFiltOk[$k] allocated when workspace == null")
			assertNotNull(proc.aFiltOk[k], "Expected aFiltOk[$k] allocated when workspace == null")
		}
		proc.release()
		assertNull(proc.hmdPosRaw, "release() must clear hmdPosRaw")
		assertNull(proc.hmdQuatRaw, "release() must clear hmdQuatRaw")
		assertNull(proc.hmdFiltOk, "release() must clear hmdFiltOk")
		for (k in 0 until UnifiedCalibrationSolver.MAX_BODY_SLOTS) {
			assertNull(proc.qRawU[k], "release() must clear qRawU[$k]")
			assertNull(proc.aRawU[k], "release() must clear aRawU[$k]")
			assertNull(proc.qFiltOk[k], "release() must clear qFiltOk[$k]")
			assertNull(proc.aFiltOk[k], "release() must clear aFiltOk[$k]")
		}

		// 2D. Verify LiveSwapMonitor path (workspace != null) allocates ZERO raw 40 Hz buffers
		val ws = IdentificationScratch(limit = 1000)
		val procWs = UnifiedCalibrationSolver.preprocessCapture(synth.input, workspace = ws, bridgeFlickerRuns = false)
		assertNotNull(procWs, "preprocessCapture(workspace!=null) returned null")
		procWs!!
		assertNull(procWs.hmdPosRaw, "LiveSwapMonitor path (workspace != null) must NOT allocate hmdPosRaw")
		assertNull(procWs.hmdQuatRaw, "LiveSwapMonitor path (workspace != null) must NOT allocate hmdQuatRaw")
		assertNull(procWs.hmdFiltOk, "LiveSwapMonitor path (workspace != null) must NOT allocate hmdFiltOk")
		for (k in 0 until UnifiedCalibrationSolver.MAX_BODY_SLOTS) {
			assertNull(procWs.qRawU[k], "LiveSwapMonitor path must NOT allocate qRawU[$k]")
			assertNull(procWs.aRawU[k], "LiveSwapMonitor path must NOT allocate aRawU[$k]")
			assertNull(procWs.qFiltOk[k], "LiveSwapMonitor path must NOT allocate qFiltOk[$k]")
			assertNull(procWs.aFiltOk[k], "LiveSwapMonitor path must NOT allocate aFiltOk[$k]")
		}
	}

	/**
	 * Test 3 (Local real-capture regression; skipped cleanly via `Assumptions.assumeTrue` on CI):
	 * Verifies `rec_2026-12-14_040823.slimebin` (`0..78 s` walking slice) eliminates the `+14.1 deg`
	 * fake outward thigh split (`|L_TH - R_TH| < 5.5 deg`, `|L_SH - R_SH| < 7.0 deg`), and
	 * `autocalib_mounting_2026-12-14_040657.slimebin` (full Auto-Mount) keeps `|L_SH - R_SH| < 6.8 deg`,
	 * `armsSolved == true`, and `valid == true`.
	 */
	@Test
	fun test3_RealPairedCaptureRegression_040823WalkAnd040657Full() {
		val sessionsDir = locateSessionsDir()
		assumeTrue(
			sessionsDir != null,
			"Skipping local paired-capture regression (sessions_highrate/ with 040823 & 040657 not found)",
		)
		val dir = sessionsDir!!

		// 3A. 040823 walking slice (0..78 s)
		val (walkInput, walkDur) = loadSlimebinCaptureInput(
			File(dir, "rec_2026-12-14_040823.slimebin"),
			tStartS = 0.0,
			tEndS = 78.0,
		)
		val walkSolved = UnifiedCalibrationSolver.solveWithStrapFitAndSpliceFlag(
			input = walkInput,
			config = UnifiedCalibrationSolver.SolveConfig(
				fixedBoneLengths = true,
				initialBoneLengthsM = NIKKI_BONES_13,
			),
		)
		val walkRes = walkSolved.result
		assertTrue(walkRes.solved, "040823 walk slice solve failed: ${walkRes.message}")
		val walkMount = ContinuousMountingCalibrator.outcome(
			walkRes,
			BooleanArray(UnifiedCalibrationSolver.MAX_BODY_SLOTS) { it < 9 },
			walkDur,
			walkSolved.hasSpliceBreaks,
			walkSolved.fitReport,
			null,
		)
		assertTrue(walkMount.valid, "040823 walk Auto-Mount outcome invalid: ${walkMount.result}")

		val walkThSplitDeg = abs(
			wrapDeg(
				(walkRes.stanceDyRad[UnifiedCalibrationSolver.SLOT_L_TH] - walkRes.stanceDyRad[UnifiedCalibrationSolver.SLOT_R_TH]) * RAD_TO_DEG,
			),
		)
		val walkShSplitDeg = abs(
			wrapDeg(
				(walkRes.stanceDyRad[UnifiedCalibrationSolver.SLOT_L_SH] - walkRes.stanceDyRad[UnifiedCalibrationSolver.SLOT_R_SH]) * RAD_TO_DEG,
			),
		)
		assertTrue(
			walkThSplitDeg < 5.5,
			String.format(Locale.US, "040823 walk |L_TH - R_TH| = %.2f deg >= 5.5 deg", walkThSplitDeg),
		)
		assertTrue(
			walkShSplitDeg < 7.0,
			String.format(Locale.US, "040823 walk |L_SH - R_SH| = %.2f deg >= 7.0 deg", walkShSplitDeg),
		)

		// 3B. 040657 full Auto-Mount capture (nikki has ~1.5..1.8 deg natural standing toe-out,
		// so raw StandLock |L_SH - R_SH| sits at ~6.2 deg vs ~9.7 deg baseline and ~4.7 deg vs ref_v4_3).
		val (fullInput, fullDur) = loadSlimebinCaptureInput(
			File(dir, "autocalib_mounting_2026-12-14_040657.slimebin"),
			tStartS = 0.0,
			tEndS = Double.POSITIVE_INFINITY,
		)
		val fullSolved = UnifiedCalibrationSolver.solveWithStrapFitAndSpliceFlag(
			input = fullInput,
			config = UnifiedCalibrationSolver.SolveConfig(
				fixedBoneLengths = true,
				initialBoneLengthsM = NIKKI_BONES_13,
			),
		)
		val fullRes = fullSolved.result
		assertTrue(fullRes.solved, "040657 full Auto-Mount solve failed: ${fullRes.message}")
		val fullMount = ContinuousMountingCalibrator.outcome(
			fullRes,
			BooleanArray(UnifiedCalibrationSolver.MAX_BODY_SLOTS) { it < 9 },
			fullDur,
			fullSolved.hasSpliceBreaks,
			fullSolved.fitReport,
			null,
		)
		assertTrue(fullMount.valid, "040657 full Auto-Mount outcome invalid: ${fullMount.result}")
		assertTrue(fullRes.armsSolved && fullMount.armsSolved, "040657 full Auto-Mount must keep armsSolved == true")

		val fullThSplitDeg = abs(
			wrapDeg(
				(fullRes.stanceDyRad[UnifiedCalibrationSolver.SLOT_L_TH] - fullRes.stanceDyRad[UnifiedCalibrationSolver.SLOT_R_TH]) * RAD_TO_DEG,
			),
		)
		val fullShSplitDeg = abs(
			wrapDeg(
				(fullRes.stanceDyRad[UnifiedCalibrationSolver.SLOT_L_SH] - fullRes.stanceDyRad[UnifiedCalibrationSolver.SLOT_R_SH]) * RAD_TO_DEG,
			),
		)
		println(
			String.format(
				Locale.US,
				"[AutoMountR5LinearFilterTest] 040823_WALK: |L-R TH|=%.2f deg, |L-R SH|=%.2f deg | 040657_FULL: |L-R TH|=%.2f deg, |L-R SH|=%.2f deg, armsSolved=%s",
				walkThSplitDeg,
				walkShSplitDeg,
				fullThSplitDeg,
				fullShSplitDeg,
				fullRes.armsSolved && fullMount.armsSolved,
			),
		)
		assertTrue(
			fullShSplitDeg < 6.8,
			String.format(Locale.US, "040657 full |L_SH - R_SH| = %.2f deg >= 6.8 deg", fullShSplitDeg),
		)
		// Verify Band-2 linear zpButter2 (4.2 Hz) preserves high strap observability on active leg edges
		for (eIdx in intArrayOf(2, 3, 4, 5)) {
			assertTrue(
				walkRes.strapGamma[eIdx] >= 0.65,
				String.format(Locale.US, "040823 walk Band-2 strapGamma[%d] = %.3f < 0.65", eIdx, walkRes.strapGamma[eIdx]),
			)
		}
	}

	/**
	 * Test 4 (CI-unconditional): Stage 0B `O_24` (`applyO24ToSlotStreamInPlace`) and role-swap
	 * (`applyRolePermutationInPlace`) sibling parity on raw 40 Hz pre-Butterworth buffers.
	 */
	@Test
	fun test4_Stage0BO24AndRoleSwapSiblingParityOnRaw40HzBuffers() {
		val synth = generateSyntheticWalkingWith6HzWobble(seed = 20261216L, durSec = 10.0, fsHz = 50.0, wobbleAmpRad = 0.05)
		val proc = UnifiedCalibrationSolver.preprocessCapture(synth.input, workspace = null)
		assertNotNull(proc, "preprocessCapture returned null")
		proc!!
		try {
			val k = UnifiedCalibrationSolver.SLOT_HIP
			val aRawBefore = proc.aRawU[k]!!.copyOf()
			val aFiltBefore = proc.aFilt[k]!!.copyOf()
			val qRaw = proc.qRawU[k]!!
			val qFilt = proc.qFilt[k]!!
			val aRawOk = proc.aFiltOk[k]!!
			val aFiltOk = proc.accelOk[k]!!

			// Force an invalid sample to verify invalid samples are left untouched
			val sentinelIdx = min(10, proc.n - 1)
			aRawOk[sentinelIdx] = false
			aFiltOk[sentinelIdx] = false
			val sentinelRaw0 = aRawBefore[sentinelIdx * 3 + 0]
			val sentinelRaw1 = aRawBefore[sentinelIdx * 3 + 1]
			val sentinelRaw2 = aRawBefore[sentinelIdx * 3 + 2]

			val v3 = DoubleArray(3)
			val mp3 = DoubleArray(3)
			val rw3 = DoubleArray(3)
			val rTmp = DoubleArray(9)

			// 4A. Apply Rz180 (self-inverse) and a non-trivial 3D O_24 op (op = 7) and verify exact formula
			val testOps = intArrayOf(IkMath.O24_IDX_RZ180, 7)
			for (op in testOps) {
				val curRawBefore = proc.aRawU[k]!!.copyOf()
				val curFiltBefore = proc.aFilt[k]!!.copyOf()
				UnifiedCalibrationSolver.applyO24ToSlotStreamInPlace(
					proc = proc,
					k = k,
					o24Op = op,
					aSelK = null,
					aPcbSelK = null,
					rSelK = null,
					sel = null,
					m = 0,
					v3 = v3,
					mp3 = mp3,
					rw3 = rw3,
				)
				val oOff = op * 9
				val aRawAfter = proc.aRawU[k]!!
				val aFiltAfter = proc.aFilt[k]!!

				assertEquals(sentinelRaw0, aRawAfter[sentinelIdx * 3 + 0], 0.0f, "Invalid aRawU sample modified (x)")
				assertEquals(sentinelRaw1, aRawAfter[sentinelIdx * 3 + 1], 0.0f, "Invalid aRawU sample modified (y)")
				assertEquals(sentinelRaw2, aRawAfter[sentinelIdx * 3 + 2], 0.0f, "Invalid aRawU sample modified (z)")

				var maxRawErr = 0.0
				var maxFiltErr = 0.0
				var validCount = 0
				val nRef = proc.n
				val refFiltIn = DoubleArray(nRef * 3) { aRawAfter[it].toDouble() }
				val refFiltOut = DoubleArray(nRef * 3)
				UnifiedCalibrationSolver.zeroPhaseButter2Chunks3(
					x = refFiltIn,
					n = nRef,
					t = proc.tSec,
					valid = aRawOk,
					fcHz = UnifiedCalibrationSolver.FC_WORK_HZ,
					scratch = ZpFilterScratch(nRef),
					outFilt = refFiltOut,
					outD2 = null,
					chunkIn = DoubleArray(nRef * 3),
					chunkOut = DoubleArray(nRef * 3),
					chunkD2 = null,
					chunkT = DoubleArray(nRef),
					pacer = null,
				)
				val edgePad = min(16, nRef / 10)
				for (i in 0 until nRef) {
					val aOff = i * 3
					if (aRawOk[i]) {
						IkMath.quatToMat3F(qRaw, i * 4, rTmp, 0)
						IkMath.mat3MulTransVec(rTmp, 0, curRawBefore[aOff].toDouble(), curRawBefore[aOff + 1].toDouble(), curRawBefore[aOff + 2].toDouble(), v3, 0)
						IkMath.mat3MulVec(IkMath.OCTAHEDRAL_O24_MATS, oOff, v3[0], v3[1], v3[2], mp3, 0)
						IkMath.mat3MulVec(rTmp, 0, mp3[0], mp3[1], mp3[2], rw3, 0)
						for (c in 0 until 3) {
							maxRawErr = max(maxRawErr, abs(aRawAfter[aOff + c].toDouble() - rw3[c]))
						}
						validCount++
					}
					if (aFiltOk[i]) {
						if (i in edgePad until (nRef - edgePad)) {
							for (c in 0 until 3) {
								maxFiltErr = max(maxFiltErr, abs(aFiltAfter[aOff + c].toDouble() - refFiltOut[aOff + c]))
							}
						} else {
							IkMath.quatToMat3F(qFilt, i * 4, rTmp, 0)
							IkMath.mat3MulTransVec(rTmp, 0, curFiltBefore[aOff].toDouble(), curFiltBefore[aOff + 1].toDouble(), curFiltBefore[aOff + 2].toDouble(), v3, 0)
							IkMath.mat3MulVec(IkMath.OCTAHEDRAL_O24_MATS, oOff, v3[0], v3[1], v3[2], mp3, 0)
							IkMath.mat3MulVec(rTmp, 0, mp3[0], mp3[1], mp3[2], rw3, 0)
							for (c in 0 until 3) {
								maxFiltErr = max(maxFiltErr, abs(aFiltAfter[aOff + c].toDouble() - rw3[c]))
							}
						}
					}
				}
				assertTrue(validCount >= 100, "Expected >= 100 valid raw samples, got $validCount")
				assertTrue(maxRawErr < 1e-4, "applyO24ToSlotStreamInPlace aRawU mismatch for op=$op: $maxRawErr")
				assertTrue(maxFiltErr < 1e-4, "applyO24ToSlotStreamInPlace re-filtered aFilt mismatch for op=$op: $maxFiltErr")

				// Find exact group inverse opInv in O_24 and verify round-trip back to original
				val invOp = (0 until IkMath.O24_COUNT).first { cand ->
					var tr = 0.0
					for (r in 0 until 3) {
						for (c in 0 until 3) {
							// M_cand * M_op == I <=> M_cand == M_op^T
							tr += IkMath.OCTAHEDRAL_O24_MATS[cand * 9 + r * 3 + c] * IkMath.OCTAHEDRAL_O24_MATS[oOff + c * 3 + r]
						}
					}
					abs(tr - 3.0) < 1e-9
				}
				UnifiedCalibrationSolver.applyO24ToSlotStreamInPlace(
					proc = proc,
					k = k,
					o24Op = invOp,
					aSelK = null,
					aPcbSelK = null,
					rSelK = null,
					sel = null,
					m = 0,
					v3 = v3,
					mp3 = mp3,
					rw3 = rw3,
				)
				val rtFiltIn = DoubleArray(nRef * 3) { curRawBefore[it].toDouble() }
				val rtFiltOut = DoubleArray(nRef * 3)
				UnifiedCalibrationSolver.zeroPhaseButter2Chunks3(
					x = rtFiltIn,
					n = nRef,
					t = proc.tSec,
					valid = aRawOk,
					fcHz = UnifiedCalibrationSolver.FC_WORK_HZ,
					scratch = ZpFilterScratch(nRef),
					outFilt = rtFiltOut,
					outD2 = null,
					chunkIn = DoubleArray(nRef * 3),
					chunkOut = DoubleArray(nRef * 3),
					chunkD2 = null,
					chunkT = DoubleArray(nRef),
					pacer = null,
				)
				for (i in 0 until nRef) {
					val aOff = i * 3
					if (aRawOk[i]) {
						for (c in 0 until 3) {
							assertEquals(curRawBefore[aOff + c], proc.aRawU[k]!![aOff + c], 2e-4f, "O_24 round-trip aRawU drift")
						}
					}
					if (aFiltOk[i]) {
						val expectedFilt = if (i in edgePad until (nRef - edgePad)) rtFiltOut else null
						for (c in 0 until 3) {
							val expVal = expectedFilt?.get(aOff + c)?.toFloat() ?: curFiltBefore[aOff + c]
							assertEquals(expVal, proc.aFilt[k]!![aOff + c], 2e-4f, "O_24 round-trip aFilt drift")
						}
					}
				}
			}

			// 4B. Role-swap permutation parity on qRawU, aRawU, qFiltOk, aFiltOk vs qFilt, aFilt, imuOk, accelOk
			val stand = UnifiedCalibrationSolver.selectStandAnchor(proc)
			val pol = PolarityReport(
				o24Idx = IntArray(UnifiedCalibrationSolver.MAX_BODY_SLOTS),
				faults = emptyList(),
				quarantinedForSolver = BooleanArray(UnifiedCalibrationSolver.MAX_BODY_SLOTS),
			)
			val origQFilt = proc.qFilt.copyOf()
			val origAFilt = proc.aFilt.copyOf()
			val origQRawU = proc.qRawU.copyOf()
			val origARawU = proc.aRawU.copyOf()
			val origQFiltOk = proc.qFiltOk.copyOf()
			val origAFiltOk = proc.aFiltOk.copyOf()
			val origImuOk = proc.imuOk.copyOf()
			val origAccelOk = proc.accelOk.copyOf()

			// Non-trivial permutation: 3-cycle (HIP -> WAIST -> CHEST -> HIP), L_TH <-> R_TH, L_SH <-> R_SH
			val perm = IntArray(UnifiedCalibrationSolver.MAX_BODY_SLOTS) { it }
			perm[UnifiedCalibrationSolver.SLOT_HIP] = UnifiedCalibrationSolver.SLOT_WAIST
			perm[UnifiedCalibrationSolver.SLOT_WAIST] = UnifiedCalibrationSolver.SLOT_CHEST
			perm[UnifiedCalibrationSolver.SLOT_CHEST] = UnifiedCalibrationSolver.SLOT_HIP
			perm[UnifiedCalibrationSolver.SLOT_L_TH] = UnifiedCalibrationSolver.SLOT_R_TH
			perm[UnifiedCalibrationSolver.SLOT_R_TH] = UnifiedCalibrationSolver.SLOT_L_TH
			perm[UnifiedCalibrationSolver.SLOT_L_SH] = UnifiedCalibrationSolver.SLOT_R_SH
			perm[UnifiedCalibrationSolver.SLOT_R_SH] = UnifiedCalibrationSolver.SLOT_L_SH

			UnifiedCalibrationSolver.applyRolePermutationInPlace(proc, stand, pol, perm)

			for (c in proc.activeSlots) {
				val r = perm[c]
				assertSame(origQFilt[r], proc.qFilt[c], "qFilt[$c] not permuted from $r")
				assertSame(origAFilt[r], proc.aFilt[c], "aFilt[$c] not permuted from $r")
				assertSame(origQRawU[r], proc.qRawU[c], "qRawU[$c] not permuted from $r")
				assertSame(origARawU[r], proc.aRawU[c], "aRawU[$c] not permuted from $r")
				assertSame(origQFiltOk[r], proc.qFiltOk[c], "qFiltOk[$c] not permuted from $r")
				assertSame(origAFiltOk[r], proc.aFiltOk[c], "aFiltOk[$c] not permuted from $r")
				assertSame(origImuOk[r], proc.imuOk[c], "imuOk[$c] not permuted from $r")
				assertSame(origAccelOk[r], proc.accelOk[c], "accelOk[$c] not permuted from $r")
			}
		} finally {
			proc.release()
		}
	}
}

package dev.slimevr.unit

import com.sun.management.ThreadMXBean
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.AutoHeadingRecovery
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator
import dev.slimevr.tracking.processor.ik.CooperativePacer
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.IkHeadingConfig
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineMountingEstimator
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.detectSlipsAndBumpsAndInflateQ
import dev.slimevr.tracking.processor.ik.marginalRelVar9x9
import dev.slimevr.tracking.processor.ik.marginalVar9x9
import dev.slimevr.tracking.processor.ik.runFbPassesSingleSeg
import dev.slimevr.tracking.processor.ik.slipRefNode
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import java.lang.management.ManagementFactory
import java.nio.file.Files
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Comprehensive unit & Python-parity test suite for [BackgroundReferenceEstimator]
 * covering:
 *  1. 50 Hz / 12 Hz 2nd-order Butterworth AA LPF parity & stopband attenuation vs Python
 *  2. Streaming 4.2 Hz `zpSVF4` + non-uniform `d2` parity vs Python (0.000 ms lag & gap reset)
 *  3. All 4 zero-double-counting warm-start priors (yaw, exiting-only strap G, Fisher mount, cal_edge_yaw)
 *  4. Reference v3 Fix A (unified yaw-reset gauge, wide priors, slip break) & Fix B (VR controller arm closure + guards)
 *  5. Atomic reset epoch abort & SPSC overwrite protection
 *  6. ThreadMXBean 0 B/tick & < 5 us/tick pose ingest + 0 B/slice background solve
 *  7. Strict HOLD-gated live fusion (`0.000000 deg` bleed across all 7 HOLD states) + strap/mount epoch guards
 *  8. `-Xmx128M` memory footprint (`<= 6.50 MiB`, lazy alloc, full release)
 *  9. Flat-load 15,000-frame paced micro-slicing (`maxSlice < 1.0 ms`, zero catch-up, bit-exact parity)
 * 10. Deterministic replay strict causality & zero future peeking
 */
class BackgroundReferenceEstimatorTest {

	companion object {
		private const val DEG = PI / 180.0
		private const val RAD = 180.0 / PI

		// Embedded Python golden vector from fixed_lag_core.py / forensic_reconstruct._damp2_exact_forward
		// Signal: 200 Hz (dt=0.005 s, +0.25 s gap at idx=200), x = 1.2 + 2*sin(2*pi*1.5*t + 0.3) + 1.5*sin(2*pi*35*t + 0.7)
		private val AA_GOLDEN_IDX = intArrayOf(
			0, 1, 4, 8, 20, 40, 80, 120, 196, 199, 200, 201, 204, 220, 280, 360, 396,
		)
		private val AA_GOLDEN_Y = doubleArrayOf(
			2.7573669442,
			2.7746722612,
			2.5499720298,
			2.2793763737,
			3.0791305230,
			2.8796590884,
			-0.2954383018,
			0.0991749319,
			1.3251892820,
			1.0347350856,
			-0.8803844163,
			-0.8338042078,
			0.0688721937,
			1.7008079182,
			1.3197481559,
			2.3683096339,
			2.5629303142,
		)

		// Embedded Python golden vector from forensic_reconstruct.zp_svf4(fc=4.2 Hz) & central_d2_nonuniform
		// Variable dt = 0.02 + 0.002*sin(0.3*k) with 0.25 s gap at k=130 (> 0.15 s gapResetS)
		private val ZPSVF4_GOLDEN_IDX = intArrayOf(
			0, 1, 5, 25, 64, 128, 129, 130, 131, 135, 180, 220, 258, 259,
		)
		private val ZPSVF4_GOLDEN_Y = doubleArrayOf(
			1.9240614700,
			1.9795221337,
			2.0661433266,
			0.0913777722,
			1.4030150472,
			-0.2267464201,
			-0.1733691986,
			1.7788674819,
			1.9532169557,
			2.2842096137,
			2.2189318953,
			2.0225323870,
			1.0671330455,
			1.4059668122,
		)
		private val ZPSVF4_GOLDEN_D2 = doubleArrayOf(
			-20.5586915614,
			-20.5586915614,
			-43.3141065126,
			0.3976900176,
			-81.5488635239,
			-14.2909694953,
			-14.2909694953,
			-47.6143313395,
			-47.6143313395,
			-127.0218882304,
			-101.8219318512,
			-107.3537093268,
			-10.4140148251,
			-10.4140148251,
		)

		// True synthetic bone/strap lever arms (m) matching anatomical directions:
		// E0(0,1), E1(1,2), E2(0,3), E3(0,4), E4(3,5), E5(4,6), E6(2,7), E7(2,8), E8(0,2)
		private val TRUE_U = arrayOf(
			doubleArrayOf(0.015, 0.025, 0.020, -0.010, -0.095, 0.018), // E0 HIP->WAIST
			doubleArrayOf(-0.010, 0.095, 0.018, 0.012, -0.195, -0.025), // E1 WAIST->CHEST
			doubleArrayOf(-0.125, -0.020, 0.015, 0.018, 0.210, -0.022), // E2 HIP->L_TH
			doubleArrayOf(0.125, -0.020, 0.015, -0.018, 0.210, -0.022), // E3 HIP->R_TH
			doubleArrayOf(0.018, -0.210, -0.022, -0.012, 0.255, 0.016), // E4 L_TH->L_SH
			doubleArrayOf(-0.018, -0.210, -0.022, 0.012, 0.255, 0.016), // E5 R_TH->R_SH
			doubleArrayOf(-0.175, 0.105, -0.015, 0.010, 0.160, 0.020), // E6 CH->L_UA
			doubleArrayOf(0.175, 0.105, -0.015, -0.010, 0.160, 0.020), // E7 CH->R_UA
			doubleArrayOf(0.015, 0.115, 0.020, 0.012, -0.290, -0.025), // E8 HIP->CHEST
		)
		private val TRUE_U_CH_HMD = doubleArrayOf(0.008, 0.295, -0.012)
	}

	/**
	 * Exact analytical 9-IMU + HMD + VR controller rigid-body kinematics generator.
	 * Guarantees exact shared joint-center acceleration identity `a_p + K_p u_p == a_c + K_c u_c`
	 * with configurable per-tracker yaw drift `psiDriftDeg[9]` and mounting error `mountDeg[7]`.
	 */
	private class SyntheticRig {
		val qImu = DoubleArray(36)
		val aWorld = DoubleArray(27)
		val pHmd = DoubleArray(3)
		val qHmd = DoubleArray(4)
		val pLeftHand = DoubleArray(3)
		val pRightHand = DoubleArray(3)
		val psiDriftDeg = DoubleArray(9)
		val mountDeg = DoubleArray(7)

		var standHeightM: Double = 1.62
		var headShiftM: Double = BackgroundReferenceEstimator.DEFAULT_HEAD_SHIFT
		var neckLengthM: Double = BackgroundReferenceEstimator.DEFAULT_NECK_LENGTH
		var shouldersWidthM: Double = 0.35
		var shouldersDistM: Double = 0.08
		var upperArmLenM: Double = 0.26
		var lowerArmLenM: Double = 0.25
		var rigidWaist6T: Boolean = false

		private val rTmp = DoubleArray(9)
		private val rM1 = DoubleArray(9)
		private val rP1 = DoubleArray(9)
		private val rM2 = DoubleArray(9)
		private val rP2 = DoubleArray(9)
		private val kMat = DoubleArray(9)
		private val pJoint = Array(9) { DoubleArray(3) }
		private val aJoint = Array(9) { DoubleArray(3) }
		private val rTrue = Array(9) { DoubleArray(9) }
		private val kTrue = Array(9) { DoubleArray(9) }

		private fun eulerYxzToMat3(yaw: Double, pitch: Double, roll: Double, out: DoubleArray) {
			val cy = cos(yaw)
			val sy = sin(yaw)
			val cx = cos(pitch)
			val sx = sin(pitch)
			val cz = cos(roll)
			val sz = sin(roll)
			// R = R_y(yaw) * R_x(pitch) * R_z(roll)
			out[0] = cy * cz + sy * sx * sz
			out[1] = -cy * sz + sy * sx * cz
			out[2] = sy * cx
			out[3] = cx * sz
			out[4] = cx * cz
			out[5] = -sx
			out[6] = -sy * cz + cy * sx * sz
			out[7] = sy * sz + cy * sx * cz
			out[8] = cy * cx
		}

		private fun mat3ToQuatXyzw(r: DoubleArray, dst: DoubleArray, off: Int) {
			val tr = r[0] + r[4] + r[8]
			val qw: Double
			val qx: Double
			val qy: Double
			val qz: Double
			if (tr > 0.0) {
				val s = sqrt(tr + 1.0) * 2.0
				qw = 0.25 * s
				qx = (r[7] - r[5]) / s
				qy = (r[2] - r[6]) / s
				qz = (r[3] - r[1]) / s
			} else if (r[0] > r[4] && r[0] > r[8]) {
				val s = sqrt(1.0 + r[0] - r[4] - r[8]) * 2.0
				qw = (r[7] - r[5]) / s
				qx = 0.25 * s
				qy = (r[1] + r[3]) / s
				qz = (r[2] + r[6]) / s
			} else if (r[4] > r[8]) {
				val s = sqrt(1.0 + r[4] - r[0] - r[8]) * 2.0
				qw = (r[2] - r[6]) / s
				qx = (r[1] + r[3]) / s
				qy = 0.25 * s
				qz = (r[5] + r[7]) / s
			} else {
				val s = sqrt(1.0 + r[8] - r[0] - r[4]) * 2.0
				qw = (r[3] - r[1]) / s
				qx = (r[2] + r[6]) / s
				qy = (r[5] + r[7]) / s
				qz = 0.25 * s
			}
			val inv = 1.0 / sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
			dst[off + 0] = qx * inv
			dst[off + 1] = qy * inv
			dst[off + 2] = qz * inv
			dst[off + 3] = qw * inv
		}

		private fun bodyAngles(k: Int, t: Double, mode: Int, out3: DoubleArray) {
			val kk = if (rigidWaist6T && k == 1) 0 else k
			when (mode) {
				// Mode 0: Rich 3D active upright walking/swaying motion exciting all 9 edges & 6-DOF strap axes
				0 -> {
					val baseYaw = 0.35 * sin(2.0 * PI * 0.22 * t) + 0.18 * cos(2.0 * PI * 0.37 * t)
					val w1 = 2.0 * PI * (0.95 + 0.08 * kk)
					val w2 = 2.0 * PI * (1.45 + 0.07 * kk)
					val yaw = baseYaw + 0.22 * sin(w1 * t + 0.4 * kk) + 0.14 * cos(w2 * t - 0.3 * kk)
					val pitchAmp = if (kk in 3..6) 0.32 else 0.18
					val rollAmp = if (kk in 3..6) 0.24 else 0.16
					val pitch = pitchAmp * sin(w1 * t + 0.7 * kk) + 0.11 * cos(w2 * t + 0.2 * kk)
					val roll = rollAmp * cos(w1 * t - 0.5 * kk) + 0.10 * sin(w2 * t + 0.9 * kk)
					out3[0] = yaw
					out3[1] = pitch
					out3[2] = roll
				}

				// Mode 1: Pure quiet standing (zero excitation)
				1 -> {
					out3[0] = 0.0
					out3[1] = 0.0
					out3[2] = 0.0
				}

				// Mode 2: Repeated sagittal full-torso forward bows for Cue A mounting (45 deg bends, upright shins)
				2 -> {
					val cyc = 0.5 * (1.0 - cos(2.0 * PI * 0.25 * t))
					val bend = 0.72 * cyc // ~41 deg sagittal bend forward (negative X pitch -> forward -Z tilt)
					val w1 = 2.0 * PI * (1.1 + 0.06 * k)
					val dyn = 0.12 * sin(w1 * t + 0.5 * k)
					out3[0] = 0.05 * sin(2.0 * PI * 0.15 * t)
					out3[1] = when (k) {
						0, 1, 2 -> -bend + 0.04 * dyn
						else -> 0.06 * dyn
					}
					out3[2] = 0.05 * cos(w1 * t + 0.3 * k)
				}

				// Mode 3: Pure knee-flexion squats in place (zero forward walking; tests NO Biomech #1 knee-hinge!)
				3 -> {
					val cyc = 0.5 * (1.0 - cos(2.0 * PI * 0.45 * t))
					out3[0] = 0.0
					out3[1] = when (k) {
						3, 4 -> -0.65 * cyc

						// thigh pitches ~37 deg
						5, 6 -> 0.45 * cyc

						// shin pitches ~26 deg (40-60 deg knee flexion!)
						else -> -0.08 * cyc
					}
					out3[2] = 0.0
				}

				// Mode 4: Reclined/lying posture (chY < 0.25, low HMD Y)
				else -> {
					out3[0] = 0.0
					out3[1] = -1.35 // ~77 deg reclined -> upY = cos(1.35) = 0.22
					out3[2] = 0.0
				}
			}
		}

		private fun rootPos(t: Double, mode: Int, out3: DoubleArray) {
			when (mode) {
				0 -> {
					// Rich 3D horizontal + gentle vertical walking translation (ac_rms ~ 1.1 m/s^2 in [0.16, 2.40], ay <= 2*axz)
					val wx = 2.0 * PI * 0.65
					val wz = 2.0 * PI * 0.85
					val wy = 2.0 * PI * 1.15
					out3[0] = 0.055 * sin(wx * t) + 0.018 * cos(2.0 * PI * 1.35 * t + 0.4)
					out3[1] = 0.95 + 0.012 * sin(wy * t)
					out3[2] = 0.045 * cos(wz * t + 0.2) + 0.015 * sin(2.0 * PI * 1.55 * t - 0.5)
				}

				1 -> {
					out3[0] = 0.0
					out3[1] = 0.95
					out3[2] = 0.0
				}

				2 -> {
					val cyc = 0.5 * (1.0 - cos(2.0 * PI * 0.25 * t))
					out3[0] = 0.10 * sin(2.0 * PI * 0.8 * t)
					out3[1] = 0.95 - 0.16 * cyc
					out3[2] = 0.10 * cos(2.0 * PI * 0.95 * t)
				}

				3 -> {
					val cyc = 0.5 * (1.0 - cos(2.0 * PI * 0.45 * t))
					out3[0] = 0.0
					out3[1] = 0.95 - 0.28 * cyc
					out3[2] = 0.0
				}

				else -> {
					out3[0] = 0.0
					out3[1] = 0.30
					out3[2] = 0.0
				}
			}
		}

		private fun evalBodyR(k: Int, t: Double, mode: Int, out9: DoubleArray) {
			val ang = DoubleArray(3)
			bodyAngles(k, t, mode, ang)
			eulerYxzToMat3(ang[0], ang[1], ang[2], out9)
		}

		private fun evalBodyRAndK(k: Int, t: Double, mode: Int, outR: DoubleArray, outK: DoubleArray) {
			val h = 1e-3
			evalBodyR(k, t, mode, outR)
			evalBodyR(k, t - h, mode, rM1)
			evalBodyR(k, t + h, mode, rP1)
			evalBodyR(k, t - 2.0 * h, mode, rM2)
			evalBodyR(k, t + 2.0 * h, mode, rP2)
			val inv12h2 = 1.0 / (12.0 * h * h)
			for (i in 0 until 9) {
				outK[i] = (-rP2[i] + 16.0 * rP1[i] - 30.0 * outR[i] + 16.0 * rM1[i] - rM2[i]) * inv12h2
			}
		}

		private fun evalRootPosAndAcc(t: Double, mode: Int, outP: DoubleArray, outA: DoubleArray) {
			val h = 1e-3
			val pm1 = DoubleArray(3)
			val pp1 = DoubleArray(3)
			val pm2 = DoubleArray(3)
			val pp2 = DoubleArray(3)
			rootPos(t, mode, outP)
			rootPos(t - h, mode, pm1)
			rootPos(t + h, mode, pp1)
			rootPos(t - 2.0 * h, mode, pm2)
			rootPos(t + 2.0 * h, mode, pp2)
			val inv12h2 = 1.0 / (12.0 * h * h)
			for (i in 0 until 3) {
				outA[i] = (-pp2[i] + 16.0 * pp1[i] - 30.0 * outP[i] + 16.0 * pm1[i] - pm2[i]) * inv12h2
			}
		}

		private fun mulMat3Vec3(m: DoubleArray, v: DoubleArray, vOff: Int, out: DoubleArray) {
			val x = v[vOff]
			val y = v[vOff + 1]
			val z = v[vOff + 2]
			out[0] = m[0] * x + m[1] * y + m[2] * z
			out[1] = m[3] * x + m[4] * y + m[5] * z
			out[2] = m[6] * x + m[7] * y + m[8] * z
		}

		/**
		 * Computes exact rigid-body frame at `t`:
		 * - `armMode`: 0=none, 1=good bent-elbow controller sweeps, 2=desk/stomach rest, 3=straight-arm collinear, 4=flying teleport
		 */
		fun sample(t: Double, mode: Int = 0, armMode: Int = 0) {
			for (k in 0 until 9) {
				evalBodyRAndK(k, t, mode, rTrue[k], kTrue[k])
			}
			// Build consistent tree kinematics rooted at HIP (0):
			// Every tracker k satisfies: a_p + K_p u_p == a_c + K_c u_c == a_joint(e)
			val pHip = DoubleArray(3)
			val aHip = DoubleArray(3)
			evalRootPosAndAcc(t, mode, pHip, aHip)

			val pTrk = Array(9) { DoubleArray(3) }
			val aTrk = Array(9) { DoubleArray(3) }
			System.arraycopy(pHip, 0, pTrk[0], 0, 3)
			System.arraycopy(aHip, 0, aTrk[0], 0, 3)

			val parentOrder = intArrayOf(0, 1, 0, 0, 3, 4, 2, 2)
			val childOrder = intArrayOf(1, 2, 3, 4, 5, 6, 7, 8)
			val edgeOrder = intArrayOf(0, 1, 2, 3, 4, 5, 6, 7)
			val tmp1 = DoubleArray(3)
			val tmp2 = DoubleArray(3)
			for (idx in edgeOrder.indices) {
				val e = edgeOrder[idx]
				val p = parentOrder[idx]
				val c = childOrder[idx]
				val u = TRUE_U[e]
				// Joint world pos = pTrk[p] + R_p u_p; pTrk[c] = pJoint - R_c u_c
				mulMat3Vec3(rTrue[p], u, 0, tmp1)
				mulMat3Vec3(rTrue[c], u, 3, tmp2)
				for (j in 0 until 3) {
					pJoint[e][j] = pTrk[p][j] + tmp1[j]
					pTrk[c][j] = pJoint[e][j] - tmp2[j]
				}
				// Joint world accel = aTrk[p] + K_p u_p; aTrk[c] = aJoint - K_c u_c
				mulMat3Vec3(kTrue[p], u, 0, tmp1)
				mulMat3Vec3(kTrue[c], u, 3, tmp2)
				for (j in 0 until 3) {
					aJoint[e][j] = aTrk[p][j] + tmp1[j]
					aTrk[c][j] = aJoint[e][j] - tmp2[j]
				}
			}

			// HMD neck pivot p_nk = pTrk[2] + R_ch * TRUE_U_CH_HMD (exact accel match a_nk == a_ch + K_ch u_ch!)
			mulMat3Vec3(rTrue[2], TRUE_U_CH_HMD, 0, tmp1)
			val pNk = DoubleArray(3)
			for (j in 0 until 3) pNk[j] = pTrk[2][j] + tmp1[j]
			if (mode == 4) pNk[1] = 0.40

			// HMD orientation (gently follows torso yaw, slow head turn << 180 deg/s)
			val hmdYaw = if (mode == 0) 0.35 * sin(2.0 * PI * 0.22 * t) else 0.0
			val rHmd = DoubleArray(9)
			eulerYxzToMat3(hmdYaw, 0.0, 0.0, rHmd)
			mat3ToQuatXyzw(rHmd, qHmd, 0)
			// p_nk = p_hmd + headShift * R_hmd[:,2] - neckLength * R_hmd[:,1]
			for (r in 0 until 3) {
				pHmd[r] = pNk[r] - headShiftM * rHmd[r * 3 + 2] + neckLengthM * rHmd[r * 3 + 1]
			}
			// Shift vertical reference to standHeightM when standing
			val yShift = if (mode == 4) 0.0 else (standHeightM - 1.54)
			pHmd[1] += yShift

			// Override upper-arm orientations when testing Fix B VR controller closure
			if (armMode > 0) {
				for (armIdx in 0 until 2) {
					val slot = 7 + armIdx
					val sgn = if (armIdx == 0) -1.0 else 1.0
					val w1 = 2.0 * PI * (0.45 + 0.07 * armIdx)
					val w2 = 2.0 * PI * (0.71 + 0.05 * armIdx)
					val uaPitch: Double
					val uaRoll: Double
					val uaYaw: Double
					if (armMode == 2) {
						// Desk / stomach-rest: tiny micro-jitter (< 0.01 m hand std)
						uaYaw = 0.02 * sin(w1 * t)
						uaPitch = -0.35 + 0.01 * sin(w2 * t)
						uaRoll = sgn * 0.15
					} else if (armMode == 3) {
						// Straight-down gravity-collinear hanging arm (tilt ~ 4 deg, collinear with +Y yaw axis)
						uaYaw = 0.40 * sin(w1 * t + 0.5 * armIdx)
						uaPitch = -0.05 * sin(w2 * t)
						uaRoll = sgn * 0.05 * cos(w1 * t)
					} else {
						// Large 3D arm tilt (35..70 deg) sweeping across medial/lateral elevation
						uaYaw = 0.40 * sin(w1 * t + 0.5 * armIdx)
						uaPitch = -0.65 - 0.55 * sin(w2 * t)
						uaRoll = sgn * (0.35 + 0.50 * cos(w1 * t))
					}
					eulerYxzToMat3(uaYaw, uaPitch, uaRoll, rTrue[slot])

					// Shoulder p_sh = p_nk_shifted + R_ch * [sgn*0.5*sw, -sd, 0]
					val pSh = DoubleArray(3)
					val shLoc = doubleArrayOf(sgn * 0.5 * shouldersWidthM, -shouldersDistM, 0.0)
					mulMat3Vec3(rTrue[2], shLoc, 0, tmp1)
					pSh[0] = pNk[0] + tmp1[0]
					pSh[1] = pNk[1] + yShift + tmp1[1]
					pSh[2] = pNk[2] + tmp1[2]
					// Elbow p_el = p_sh + R_ua * [0, -l_ua, 0]
					val pEl = doubleArrayOf(
						pSh[0] - rTrue[slot][1] * upperArmLenM,
						pSh[1] - rTrue[slot][4] * upperArmLenM,
						pSh[2] - rTrue[slot][7] * upperArmLenM,
					)
					val dCtrl = lowerArmLenM + 0.11
					val dst = if (armIdx == 0) pLeftHand else pRightHand
					when (armMode) {
						1 -> {
							// Bent elbow (~70..115 deg flexion + medial-to-lateral azimuth sweeps -> breaks (d_eff, psi) ridge)
							val faLoc = doubleArrayOf(
								sgn * 0.65 * sin(0.55 * w2 * t),
								0.35 * cos(0.70 * w1 * t),
								-0.75,
							)
							val fn = sqrt(faLoc[0] * faLoc[0] + faLoc[1] * faLoc[1] + faLoc[2] * faLoc[2])
							faLoc[0] /= fn
							faLoc[1] /= fn
							faLoc[2] /= fn
							mulMat3Vec3(rTrue[slot], faLoc, 0, tmp2)
							dst[0] = pEl[0] + dCtrl * tmp2[0]
							dst[1] = pEl[1] + dCtrl * tmp2[1]
							dst[2] = pEl[2] + dCtrl * tmp2[2]
						}

						2 -> {
							// Desk/stomach rest: hand almost stationary in world space
							dst[0] = pSh[0] + sgn * 0.05 + 0.004 * sin(w1 * t)
							dst[1] = pSh[1] - 0.30 + 0.003 * cos(w2 * t)
							dst[2] = pSh[2] - 0.28 + 0.004 * sin(w2 * t)
						}

						3 -> {
							// Straight-down collinear: forearm collinear with vertical hanging upper arm -> zero yaw contrast
							dst[0] = pEl[0] - rTrue[slot][1] * dCtrl
							dst[1] = pEl[1] - rTrue[slot][4] * dCtrl
							dst[2] = pEl[2] - rTrue[slot][7] * dCtrl
						}

						5 -> {
							// Zero-contrast collinear along vertical shoulder axis (tilt >= 35 deg, high hand motion vertically under shoulder -> c_ext < 0.025 m)
							dst[0] = pSh[0] + 0.002 * sin(w1 * t)
							dst[1] = pSh[1] - 0.22 + 0.18 * sin(w2 * t)
							dst[2] = pSh[2] + 0.002 * cos(w1 * t)
						}

						else -> {
							// Flying teleported controller > 3 m away from neck
							dst[0] = pNk[0] + 3.2
							dst[1] = pNk[1] + yShift + 1.5
							dst[2] = pNk[2] - 2.8
						}
					}
				}
			}

			// Apply measured yaw drift R_y(-psi) on left and mounting offset R_y(+m) on right:
			// R_adj = R_y(-psi) * R_true * R_y(+m), a_w = R_y(-psi) * a_true
			for (k in 0 until 9) {
				val psi = psiDriftDeg[k] * DEG
				val cp = cos(-psi)
				val sp = sin(-psi)
				val mRad = if (k < 7) mountDeg[k] * DEG else 0.0
				val cm = cos(mRad)
				val sm = sin(mRad)
				val rt = rTrue[k]
				// First T = R_y(-psi) * R_true
				for (col in 0 until 3) {
					val r0 = rt[col]
					val r1 = rt[3 + col]
					val r2 = rt[6 + col]
					rTmp[col] = cp * r0 + sp * r2
					rTmp[3 + col] = r1
					rTmp[6 + col] = -sp * r0 + cp * r2
				}
				// Then R_adj = T * R_y(+m)
				for (row in 0 until 3) {
					val t0 = rTmp[row * 3 + 0]
					val t1 = rTmp[row * 3 + 1]
					val t2 = rTmp[row * 3 + 2]
					kMat[row * 3 + 0] = t0 * cm - t2 * sm
					kMat[row * 3 + 1] = t1
					kMat[row * 3 + 2] = t0 * sm + t2 * cm
				}
				mat3ToQuatXyzw(kMat, qImu, k * 4)
				val ax = aTrk[k][0]
				val ay = aTrk[k][1]
				val az = aTrk[k][2]
				aWorld[k * 3 + 0] = cp * ax + sp * az
				aWorld[k * 3 + 1] = ay
				aWorld[k * 3 + 2] = -sp * ax + cp * az
			}
		}
	}

	private fun feedSyntheticDuration(
		est: BackgroundReferenceEstimator,
		rig: SyntheticRig,
		tStartS: Double,
		durationS: Double,
		dtS: Double = 0.02,
		mode: Int = 0,
		armMode: Int = 0,
		baseNs: Long = 1_000_000_000L,
		lHandOk: Boolean = (armMode > 0),
		rHandOk: Boolean = (armMode > 0),
		mode6T: Boolean = false,
		hasLeftArm: Boolean = true,
		hasRightArm: Boolean = true,
	): Long {
		val steps = (durationS / dtS).toInt()
		var lastNs = baseNs
		for (i in 0 until steps) {
			val t = tStartS + i * dtS
			val nowNs = baseNs + (t * 1e9).toLong()
			rig.sample(t, mode = mode, armMode = armMode)
			est.ingestDirect(
				nowNs = nowNs,
				qImuXyzw9x4 = rig.qImu,
				aWorld9x3 = rig.aWorld,
				pHmd3 = rig.pHmd,
				qHmdXyzw4 = rig.qHmd,
				pLeftHand3 = if (lHandOk) rig.pLeftHand else null,
				lHandOk = lHandOk,
				pRightHand3 = if (rHandOk) rig.pRightHand else null,
				rHandOk = rHandOk,
				mode6T = mode6T,
				hasLeftArm = hasLeftArm,
				hasRightArm = hasRightArm,
			)
			lastNs = nowNs
		}
		return lastNs
	}

	// =========================================================================
	// 1. 50 Hz / 12 Hz 2nd-order Butterworth AA LPF parity & attenuation vs Python
	// =========================================================================

	@Test
	fun testButterworth12HzAaLpfPythonParityAndStopbandAttenuation() {
		val est = BackgroundReferenceEstimator(startBackgroundWorker = false)
		val qId = DoubleArray(36)
		for (k in 0 until 9) qId[k * 4 + 3] = 1.0
		val acc = DoubleArray(27)
		val pHmd = doubleArrayOf(0.0, 1.60, 0.0)
		val qHmd = doubleArrayOf(0.0, 0.0, 0.0, 1.0)

		// Exact 200 Hz multi-tone + 0.25 s gap vector matching Python fixed_lag_core.py
		val n = 400
		val tArr = DoubleArray(n) { i -> i * 0.005 + if (i >= 200) 0.25 else 0.0 }
		val yKt = DoubleArray(n)
		val baseNs = 10_000_000_000L
		for (i in 0 until n) {
			val t = tArr[i]
			val x = 1.2 + 2.0 * sin(2.0 * PI * 1.5 * t + 0.3) + 1.5 * sin(2.0 * PI * 35.0 * t + 0.7)
			acc[0] = x
			est.ingestDirect(
				nowNs = baseNs + (t * 1e9).toLong(),
				qImuXyzw9x4 = qId,
				aWorld9x3 = acc,
				pHmd3 = pHmd,
				qHmdXyzw4 = qHmd,
			)
			yKt[i] = est.readAaYForTest(0)
		}

		var maxAaErr = 0.0
		for (gi in AA_GOLDEN_IDX.indices) {
			val idx = AA_GOLDEN_IDX[gi]
			val err = abs(yKt[idx] - AA_GOLDEN_Y[gi])
			if (err > maxAaErr) maxAaErr = err
			assertEquals(
				AA_GOLDEN_Y[gi],
				yKt[idx],
				1e-6,
				"12 Hz Butterworth AA LPF parity mismatch at idx=$idx: kt=${yKt[idx]} py=${AA_GOLDEN_Y[gi]}",
			)
		}
		// Verify exact gap reset at idx=200 (0.25 s > 0.15 s snaps y[200] == x[200])
		val x200 = 1.2 + 2.0 * sin(2.0 * PI * 1.5 * tArr[200] + 0.3) + 1.5 * sin(2.0 * PI * 35.0 * tArr[200] + 0.7)
		assertEquals(x200, yKt[200], 1e-9, "AA LPF must snap on dt > 0.15 s gap")

		// Verify 50 Hz decimated ring values match AA LPF output (Float32 precision)
		val pushed = est.getRingWriteCommitSeqForTest()
		assertTrue(pushed in 95L..110L, "Expected ~100 decimated 50 Hz pushes for 2.0 s @ 200 Hz, got $pushed")
		val ringAcc = DoubleArray(3)
		assertTrue(est.readRingAccForTest(0L, 0, ringAcc))
		assertEquals(AA_GOLDEN_Y[0], ringAcc[0], 1e-5)

		// Verify passband (1.5 Hz) vs stopband (35 Hz) frequency attenuation
		val estAtt = BackgroundReferenceEstimator(startBackgroundWorker = false)
		var peakPass = 0.0
		var peakStop = 0.0
		for (i in 0 until 2000) {
			val t = i * 0.005
			acc[0] = sin(2.0 * PI * 1.5 * t)
			acc[1] = sin(2.0 * PI * 35.0 * t)
			estAtt.ingestDirect(baseNs + (t * 1e9).toLong(), qId, acc, pHmd, qHmd)
			if (i >= 400) {
				peakPass = max(peakPass, abs(estAtt.readAaYForTest(0)))
				peakStop = max(peakStop, abs(estAtt.readAaYForTest(1)))
			}
		}
		val ratioDb = 20.0 * kotlin.math.log10(peakStop / peakPass)
		println(
			"[BackgroundReferenceEstimatorTest] 12Hz AA LPF parity: maxErr=%.3e, pass1.5Hz=%.5f, stop35Hz=%.5f (%.2f dB)"
				.format(maxAaErr, peakPass, peakStop, ratioDb),
		)
		assertTrue(peakPass > 0.99, "Expected 1.5 Hz passband gain > 0.99, got $peakPass")
		assertTrue(peakStop < 0.11, "Expected 35 Hz stopband gain < 0.11, got $peakStop")
		assertTrue(ratioDb < -19.5, "Expected <= -19.5 dB attenuation at 35 Hz, got $ratioDb dB")
		est.releaseBuffers()
		estAtt.releaseBuffers()
	}

	// =========================================================================
	// 2. Streaming zpSVF4 (4.2 Hz) + centralD2 parity vs Python & 0.000 ms lag
	// =========================================================================

	@Test
	fun testStreamingZpSvf4AndD2PythonParityZeroPhaseLagAndGapReset() {
		val est = BackgroundReferenceEstimator(startBackgroundWorker = false)
		val n50 = 260
		val t50 = DoubleArray(n50)
		for (k in 1 until n50) {
			val dtk = if (k == 130) 0.25 else (0.02 + 0.002 * sin(0.3 * k))
			t50[k] = t50[k - 1] + dtk
		}
		val x50 = DoubleArray(n50) { k ->
			val t = t50[k]
			0.7 +
				1.8 *
				sin(2.0 * PI * 1.1 * t + 0.25) +
				0.9 *
				cos(2.0 * PI * 2.4 * t - 0.4) +
				0.6 *
				sin(2.0 * PI * 9.5 * t)
		}
		val outY = DoubleArray(n50)
		val outD2 = DoubleArray(n50)
		assertTrue(est.runZpSvf4AndD2ForTest(t50, x50, fcHz = 4.2, gapResetS = 0.15, outY = outY, outD2 = outD2))

		var maxYErr = 0.0
		var maxD2Err = 0.0
		for (gi in ZPSVF4_GOLDEN_IDX.indices) {
			val idx = ZPSVF4_GOLDEN_IDX[gi]
			val ey = abs(outY[idx] - ZPSVF4_GOLDEN_Y[gi])
			val ed = abs(outD2[idx] - ZPSVF4_GOLDEN_D2[gi])
			if (ey > maxYErr) maxYErr = ey
			if (ed > maxD2Err) maxD2Err = ed
			assertEquals(
				ZPSVF4_GOLDEN_Y[gi],
				outY[idx],
				1e-7,
				"zpSVF4 y mismatch at idx=$idx: kt=${outY[idx]} py=${ZPSVF4_GOLDEN_Y[gi]}",
			)
			assertEquals(
				ZPSVF4_GOLDEN_D2[gi],
				outD2[idx],
				1e-5,
				"centralD2 mismatch at idx=$idx: kt=${outD2[idx]} py=${ZPSVF4_GOLDEN_D2[gi]}",
			)
		}

		// Verify strictly 0.000 ms phase lag on pure 1.5 Hz sine at 50 Hz
		val nPh = 500
		val tPh = DoubleArray(nPh) { it * 0.02 }
		val sPh = DoubleArray(nPh) { sin(2.0 * PI * 1.5 * tPh[it]) }
		val yPh = DoubleArray(nPh)
		val d2Ph = DoubleArray(nPh)
		assertTrue(est.runZpSvf4AndD2ForTest(tPh, sPh, fcHz = 4.2, gapResetS = 0.15, outY = yPh, outD2 = d2Ph))
		var cIn = 0.0
		var cQd = 0.0
		for (i in 100 until 400) {
			cIn += yPh[i] * sin(2.0 * PI * 1.5 * tPh[i])
			cQd += yPh[i] * cos(2.0 * PI * 1.5 * tPh[i])
		}
		val phaseRad = kotlin.math.atan2(cQd, cIn)
		val lagMs = phaseRad / (2.0 * PI * 1.5) * 1000.0
		println(
			"[BackgroundReferenceEstimatorTest] zpSVF4 parity: maxYErr=%.3e, maxD2Err=%.3e, lag=%.6f ms"
				.format(maxYErr, maxD2Err, lagMs),
		)
		assertTrue(abs(lagMs) < 0.001, "Expected 0.000 ms zpSVF4 phase lag, got $lagMs ms")
		est.releaseBuffers()
	}

	// =========================================================================
	// 3. ALL 4 zero-double-counting warm-start priors
	// =========================================================================

	@Test
	fun testWarmStartPriorsYawAndExitingOnlyStrapGramNoDoubleCounting() {
		val est = BackgroundReferenceEstimator(startBackgroundWorker = false)
		est.runMountingPass = false
		est.runArmFixB = false
		est.warmStartEnabled = true

		val rig = SyntheticRig()
		// Inject consistent +18 deg yaw drift on torso/legs across a 330 s session
		for (k in 0 until 7) rig.psiDriftDeg[k] = 18.0
		rig.psiDriftDeg[7] = 18.0
		rig.psiDriftDeg[8] = 18.0

		// Window 1: [0..300 s] (15,000 frames @ 50 Hz)
		feedSyntheticDuration(est, rig, tStartS = 0.0, durationS = 300.0, dtS = 0.02, mode = 0)
		assertTrue(est.solveOnceForTest(paced = false), "Window 1 (0..300 s) solve must succeed")

		val res1 = BackgroundReferenceEstimator.BackgroundReferenceResult().apply { copyFrom(est.getLatestResult()) }
		assertTrue(res1.valid)
		assertTrue(abs(res1.psiBgDeg[2] - 18.0) < 2.0, "Window 1 CHEST heading should recover ~+18 deg, got ${res1.psiBgDeg[2]}")
		assertTrue(abs(res1.psiBgDeg[0] - 18.0) < 2.0, "Window 1 HIP heading should recover ~+18 deg, got ${res1.psiBgDeg[0]}")
		assertTrue(res1.sigmaBgDeg[2] in 0.1..6.0, "Window 1 CHEST sigmaBgDeg must be sharp smoothed deg, got ${res1.sigmaBgDeg[2]}")

		// (1) Verify exiting-window yaw prior (mu_f2 / L_f2) is populated and forward-only
		val muPrior = DoubleArray(9)
		val lPrior = DoubleArray(81)
		assertTrue(est.copyYawPriorForTest(muPrior, lPrior), "Exiting-window yaw prior must be populated after 300 s window")
		assertTrue(abs(muPrior[2] * RAD - 18.0) < 3.0, "Yaw prior CHEST mu_f2 should track +18 deg, got ${muPrior[2] * RAD}")
		var trPriorL = 0.0
		var trLs1 = 0.0
		for (k in 0 until 7) {
			trPriorL += lPrior[k * 9 + k]
			trLs1 += res1.lsPub9x9[k * 9 + k]
		}
		assertTrue(trPriorL > 50.0, "Forward-only exiting yaw prior precision trace must be > 50, got $trPriorL")
		assertTrue(trLs1 > 50.0, "Published smoothed Ls precision trace must be > 50, got $trLs1")

		// (2) Verify exiting-only strap normal matrix G_prior captures ONLY [0..15 s) (~5% of 300 s Gram, NEVER 100%!)
		val gPrior1 = DoubleArray(36)
		val rhsPrior1 = DoubleArray(6)
		assertTrue(est.copyStrapPriorForTest(2, gPrior1, rhsPrior1), "Exiting strap G_prior must be populated after 300 s window")
		var trWin1 = 0.0
		var trExit1 = 0.0
		for (d in 0 until 6) {
			trWin1 += res1.gBg[2][d * 6 + d]
			trExit1 += gPrior1[d * 6 + d]
		}
		val exitRatio = trExit1 / max(1e-9, trWin1)
		assertTrue(
			exitRatio in 0.03..0.08,
			"Exiting strap G_prior must be ~5% (15/300 s) of Window 1 Gram, got ratio=${"%.4f".format(exitRatio)}",
		)

		// Slide 15 s (STRIDE_S) forward -> Window 2: [15..315 s] (285 s overlap with Window 1!)
		feedSyntheticDuration(est, rig, tStartS = 300.0, durationS = BackgroundReferenceEstimator.STRIDE_S, dtS = 0.02, mode = 0)
		assertTrue(est.solveOnceForTest(paced = false), "Window 2 (15..315 s) solve must succeed")
		val res2 = BackgroundReferenceEstimator.BackgroundReferenceResult().apply { copyFrom(est.getLatestResult()) }
		assertTrue(res2.valid)
		assertTrue(abs(res2.psiBgDeg[2] - 18.0) < 2.0, "Window 2 CHEST heading must stay near +18 deg, got ${res2.psiBgDeg[2]}")

		// Explicit zero-double-counting proof:
		// Total Gram after Window 2 must equal ~1.05x (315/300 s) of Window 1 (NEVER ~1.95x from double-counting 285 s overlap!)
		var trWin2 = 0.0
		for (d in 0 until 6) trWin2 += res2.gBg[2][d * 6 + d]
		val growthRatio = trWin2 / max(1e-9, trWin1)
		println(
			"[BackgroundReferenceEstimatorTest] Warm-start zero-double-counting: exitRatio=%.4f, trWin2/trWin1=%.4f (expected ~1.05, double-count would be ~1.95)"
				.format(exitRatio, growthRatio),
		)
		assertTrue(
			growthRatio in 1.02..1.10,
			"Strap Gram across 15 s stride must grow by ~1.05x (zero overlap double-counting), got $growthRatio",
		)
		assertTrue(res2.minEigBg[2] >= BackgroundReferenceEstimator.GREEN_MIN_EIG_BG, "Expected GREEN minEig on E2, got ${res2.minEigBg[2]}")
		est.releaseBuffers()
	}

	@Test
	fun testWarmStartMountingFisherPriorCleanZeroFalsePullAndNoBiomech1KneeHinge() {
		// (a) Clean stationary + clean 0-mount active motion -> strictly 0.000 deg false mounting pulls
		val estClean = BackgroundReferenceEstimator(startBackgroundWorker = false)
		estClean.runMountingPass = true
		estClean.runArmFixB = false
		val rigClean = SyntheticRig()
		feedSyntheticDuration(estClean, rigClean, tStartS = 0.0, durationS = 40.0, dtS = 0.02, mode = 1)
		// Stationary has zero excitation (idle skip or zero mount cues)
		estClean.solveOnceForTest(paced = false)
		val resStat = estClean.getLatestResult()
		for (k in 0 until 7) {
			assertEquals(0.0, resStat.mountFisher[k], 1e-9, "Stationary data must have 0 mountFisher on slot $k")
			assertEquals(0.0, resStat.mBgDeg[k], 1e-9, "Stationary data must have 0.000 deg false mount pull on slot $k")
		}
		estClean.releaseBuffers()

		// (b) Pure in-place knee-flexion squats (40..60 deg knee flexion, zero forward walk Cue B) with +18 deg leg mount offset:
		// Verifies NO Biomech #1 knee-hinge mounting is active (must stay 0.000 deg / 0 Fisher on legs 3..6!)
		val estNoKneeHinge = BackgroundReferenceEstimator(startBackgroundWorker = false)
		estNoKneeHinge.runMountingPass = true
		estNoKneeHinge.runArmFixB = false
		val rigSquat = SyntheticRig()
		rigSquat.mountDeg[3] = 18.0
		rigSquat.mountDeg[4] = -18.0
		rigSquat.mountDeg[5] = 18.0
		rigSquat.mountDeg[6] = -18.0
		feedSyntheticDuration(estNoKneeHinge, rigSquat, tStartS = 0.0, durationS = 35.0, dtS = 0.02, mode = 3)
		estNoKneeHinge.solveOnceForTest(paced = false)
		val resSquat = estNoKneeHinge.getLatestResult()
		for (k in 3..6) {
			assertEquals(0.0, resSquat.mountFisher[k], 1e-9, "NO Biomech #1 knee-hinge allowed on slot $k during pure squats")
			assertEquals(0.0, resSquat.mBgDeg[k], 1e-9, "NO Biomech #1 leg mount pull allowed on slot $k during pure squats")
		}
		estNoKneeHinge.releaseBuffers()

		// (c) Cue A full-torso sagittal bends with +14 deg CHEST mounting offset across 300 s + 30 s stride:
		// Verifies circular Fisher mounting prior carries strictly exiting slice without double-counting and clears on mount reset!
		val estMount = BackgroundReferenceEstimator(startBackgroundWorker = false)
		estMount.runMountingPass = true
		estMount.runArmFixB = false
		estMount.warmStartEnabled = true
		val rigBow = SyntheticRig()
		rigBow.mountDeg[0] = 12.0
		rigBow.mountDeg[1] = 12.0
		rigBow.mountDeg[2] = 14.0
		feedSyntheticDuration(estMount, rigBow, tStartS = 0.0, durationS = 300.0, dtS = 0.02, mode = 2)
		assertTrue(estMount.solveOnceForTest(paced = false), "Cue A Window 1 solve must succeed")
		val resM1 = BackgroundReferenceEstimator.BackgroundReferenceResult().apply { copyFrom(estMount.getLatestResult()) }
		val fWin1 = resM1.mountFisher[2]
		assertTrue(fWin1 > 100.0, "Expected positive Cue A CHEST mountFisher in Window 1, got $fWin1")
		assertTrue(
			abs(resM1.mBgDeg[2] - 14.0) < 3.0,
			"Expected Cue A CHEST mounting ~+14 deg, got ${resM1.mBgDeg[2]}",
		)

		val prC = DoubleArray(7)
		val prS = DoubleArray(7)
		val prF = DoubleArray(7)
		estMount.copyMountPriorForTest(prC, prS, prF)
		val exitFRatio = prF[2] / fWin1
		assertTrue(
			exitFRatio in 0.02..0.09,
			"Exiting Fisher mount prior must hold strictly exiting slice (~5%, 15/300 s), got ratio=$exitFRatio",
		)

		// Slide 15 s (STRIDE_S) -> Window 2 carries Fisher prior cleanly without double-counting
		feedSyntheticDuration(estMount, rigBow, tStartS = 300.0, durationS = BackgroundReferenceEstimator.STRIDE_S, dtS = 0.02, mode = 2)
		assertTrue(estMount.solveOnceForTest(paced = false), "Cue A Window 2 solve must succeed")
		val resM2 = estMount.getLatestResult()
		val fGrowth = resM2.mountFisher[2] / fWin1
		assertTrue(
			fGrowth in 1.015..1.12,
			"Fisher mounting info across 15 s stride must grow ~1.05x (zero double-counting), got $fGrowth",
		)
		assertTrue(abs(resM2.mBgDeg[2] - 14.0) < 3.0)

		// Mounting reset MUST clear Fisher prior to 0.0
		estMount.onMountingReset()
		estMount.copyMountPriorForTest(prC, prS, prF)
		for (k in 0 until 7) assertEquals(0.0, prF[k], 1e-12, "onMountingReset must clear mountPriorF[$k]")
		estMount.releaseBuffers()
	}

	@Test
	fun testWarmStartCalEdgeYawPriorPersistsAcrossSlidingWindowAndClearsOnFullReset() {
		val est = BackgroundReferenceEstimator(startBackgroundWorker = false)
		est.runMountingPass = false
		est.runArmFixB = false
		est.warmStartEnabled = true
		est.useCalDebias = true

		val rig = SyntheticRig()
		// Start with clean reset (rc = 1) and known +9 deg relative edge yaw offset on WAIST(1) & L_TH(3)
		feedSyntheticDuration(est, rig, tStartS = 0.0, durationS = 2.0, dtS = 0.02, mode = 0)
		est.onFullReset()
		rig.psiDriftDeg[1] = 9.0
		rig.psiDriftDeg[3] = -11.0

		// Window 1 covers [2..302 s] starting at rc=1 reset anchor (first 60 s has +9 / -11 deg edge yaw)
		feedSyntheticDuration(est, rig, tStartS = 2.0, durationS = 300.0, dtS = 0.02, mode = 0)
		assertTrue(est.solveOnceForTest(paced = false), "cal_edge_yaw Window 1 must succeed")
		val calYaw1 = DoubleArray(9)
		val calLocked1 = BooleanArray(9)
		val rcPrior1 = est.copyCalEdgePriorForTest(calYaw1, calLocked1)
		assertEquals(1, rcPrior1, "cal_edge_yaw warm-start prior must lock for rc=1")
		assertTrue(calLocked1[0], "E0 (HIP->WAIST) cal_edge_yaw must lock")
		assertTrue(calLocked1[2], "E2 (HIP->L_TH) cal_edge_yaw must lock")
		assertTrue(abs(calYaw1[0] * RAD - 9.0) < 2.0, "E0 cal_edge_yaw expected ~+9 deg, got ${calYaw1[0] * RAD}")
		assertTrue(abs(calYaw1[2] * RAD - (-11.0)) < 2.0, "E2 cal_edge_yaw expected ~-11 deg, got ${calYaw1[2] * RAD}")

		// Slide 30 s past reset anchor (so isResetAnchor == false for rc=1) while drift grows to +26 / -28 deg:
		// Warm-start prior MUST preserve Window 1's cal_edge_yaw untouched (never re-bias on mid-session drift!)
		rig.psiDriftDeg[1] = 26.0
		rig.psiDriftDeg[3] = -28.0
		feedSyntheticDuration(est, rig, tStartS = 302.0, durationS = 30.0, dtS = 0.02, mode = 0)
		assertTrue(est.solveOnceForTest(paced = false), "cal_edge_yaw Window 2 must succeed")
		val calYaw2 = DoubleArray(9)
		val calLocked2 = BooleanArray(9)
		val rcPrior2 = est.copyCalEdgePriorForTest(calYaw2, calLocked2)
		assertEquals(1, rcPrior2)
		assertEquals(calYaw1[0], calYaw2[0], 1e-12, "cal_edge_yaw warm-start prior must not drift on Window 2")
		assertEquals(calYaw1[2], calYaw2[2], 1e-12, "cal_edge_yaw warm-start prior must not drift on Window 2")

		// Full reset clears cal_edge_yaw prior cleanly
		est.onFullReset()
		val rcAfter = est.copyCalEdgePriorForTest(calYaw2, calLocked2)
		assertEquals(-1, rcAfter, "onFullReset must clear calPriorRc")
		assertFalse(calLocked2[0])
		est.releaseBuffers()
	}

	// =========================================================================
	// 4. Reference v3 Fix A (unified yaw-reset gauge) & Fix B (VR controller arm closure)
	// =========================================================================

	@Test
	fun testRefV3FixAUnifiedYawResetGaugePreservesStrapsAndBreaksOnSlip() {
		// (a) Clean pure yaw reset: +22 deg drift in rc=0 -> yaw reset applies Delta_hw = -18 deg -> true post-reset drift = +4 deg
		val est = BackgroundReferenceEstimator(startBackgroundWorker = false)
		est.runMountingPass = false
		est.runArmFixB = false
		assertTrue(est.useCalDebias, "Round-3 live default must have useCalDebias = true")
		est.useCalDebias = false

		val rig = SyntheticRig()
		for (k in 0 until 7) rig.psiDriftDeg[k] = 22.0
		feedSyntheticDuration(est, rig, tStartS = 0.0, durationS = 45.0, dtS = 0.02, mode = 0)
		val epochBeforeYaw = est.getCurrentMountEpoch()

		// Pure yaw reset shifts hardware heading by +18 deg (R_adj_post = R_y(+18) * R_adj_pre -> residual drift 22 - 18 = +4 deg!)
		est.onYawReset()
		assertEquals(epochBeforeYaw, est.getCurrentMountEpoch(), "Pure yaw reset must preserve mountEpoch & straps")
		for (k in 0 until 7) rig.psiDriftDeg[k] = 4.0
		feedSyntheticDuration(est, rig, tStartS = 45.0, durationS = 45.0, dtS = 0.02, mode = 0)

		assertTrue(est.solveOnceForTest(paced = false), "Fix A pure-yaw chain solve must succeed")
		val diag = est.getLastDiagSummary()
		assertEquals(2, diag.segmentsSolved, "Expected 2 contiguous rc segments in Fix A chain")
		assertTrue(diag.yawChainsSmoothed >= 1, "Expected Fix A pure-yaw chain smoother to execute")
		val res = est.getLatestResult()
		assertEquals(1, res.rc)
		assertEquals(epochBeforeYaw, res.mountEpoch)
		assertTrue(
			abs(res.psiBgDeg[2] - 4.0) < 2.0,
			"Fix A unified gauge should track +4.0 deg post-reset CHEST drift without pull-to-zero ramp, got ${res.psiBgDeg[2]}",
		)
		assertTrue(
			abs(res.psiBgDeg[0] - 4.0) < 2.0,
			"Fix A unified gauge should track +4.0 deg post-reset HIP drift, got ${res.psiBgDeg[0]}",
		)
		assertTrue(res.minEigBg[2] >= BackgroundReferenceEstimator.GREEN_MIN_EIG_BG, "Straps must stay GREEN across pure yaw reset")

		// Full/mounting reset MUST bump mountEpoch and split yaw chain
		est.onMountingReset()
		assertEquals(epochBeforeYaw + 1, est.getCurrentMountEpoch(), "Mounting reset must increment mountEpoch")
		est.releaseBuffers()

		// (b) Physical strap slip (+32 deg on L_SH slot 5) right at a pure yaw reset:
		// Fix A Bayesian mixture must break continuity cleanly instead of smearing L_SH!
		val estSlip = BackgroundReferenceEstimator(startBackgroundWorker = false)
		estSlip.runMountingPass = false
		estSlip.runArmFixB = false
		estSlip.useCalDebias = false
		val rigSlip = SyntheticRig()
		for (k in 0 until 7) rigSlip.psiDriftDeg[k] = 5.0
		feedSyntheticDuration(estSlip, rigSlip, tStartS = 0.0, durationS = 40.0, dtS = 0.02, mode = 0)
		estSlip.onYawReset()
		// Hardware reset zeroes all except physical strap slip leaves L_SH at +32 deg true offset
		for (k in 0 until 7) rigSlip.psiDriftDeg[k] = 0.0
		rigSlip.psiDriftDeg[5] = 32.0
		feedSyntheticDuration(estSlip, rigSlip, tStartS = 40.0, durationS = 45.0, dtS = 0.02, mode = 0)

		assertTrue(estSlip.solveOnceForTest(paced = false), "Fix A slip-break solve must succeed")
		val resSlip = estSlip.getLatestResult()
		assertTrue(
			abs(resSlip.psiBgDeg[5] - 32.0) < 3.5,
			"Fix A Bayesian slip-break must track post-slip L_SH ~+32 deg (not smeared to 0), got ${resSlip.psiBgDeg[5]}",
		)
		assertTrue(
			abs(resSlip.psiBgDeg[2]) < 2.5,
			"Clean CHEST must remain near 0 deg despite L_SH slip, got ${resSlip.psiBgDeg[2]}",
		)
		estSlip.releaseBuffers()
	}

	@Test
	fun testRefV3FixBArmControllerClosureOnRc0AndNegativeGuards() {
		// (a) Positive rc=0 bent-elbow VR controller arm closure: L_UA=+28 deg, R_UA=-24 deg
		val est = BackgroundReferenceEstimator(startBackgroundWorker = false)
		est.runMountingPass = false
		est.runArmFixB = true
		val rig = SyntheticRig()
		rig.psiDriftDeg[7] = 28.0
		rig.psiDriftDeg[8] = -24.0
		// 65 s (~9 independent 8 s bins at ref_v3_1 tau_corr=8 s, sigma_geom=0.04 m) meets strict G8 sig_loc <= 10 deg on cold rc=0
		feedSyntheticDuration(est, rig, tStartS = 0.0, durationS = 65.0, dtS = 0.02, mode = 0, armMode = 1)
		assertTrue(est.solveOnceForTest(paced = false), "Fix B positive rc=0 solve must succeed")
		val res = est.getLatestResult()
		val diag = est.getLastDiagSummary()
		println(
			"[BackgroundReferenceEstimatorTest] Fix B rc=0 arm closure: mask=${diag.armFixBActiveMask}, " +
				"L_UA=%.2f deg (true 28), R_UA=%.2f deg (true -24), obs=[%d,%d]"
					.format(res.psiBgDeg[7], res.psiBgDeg[8], res.obsState[7], res.obsState[8]),
		)
		assertEquals(3, diag.armFixBActiveMask, "Both L_UA and R_UA Fix B arm closure must activate on rc=0")
		assertTrue(abs(res.psiBgDeg[7] - 28.0) < 2.5, "Fix B L_UA expected ~+28 deg, got ${res.psiBgDeg[7]}")
		assertTrue(abs(res.psiBgDeg[8] - (-24.0)) < 2.5, "Fix B R_UA expected ~-24 deg, got ${res.psiBgDeg[8]}")
		assertTrue(res.obsState[7] > 0 && res.obsState[8] > 0, "Fix B arms must be marked observable")
		// Arm Fix B precision block must stay strictly diagonal (zero cross-coupling into torso!)
		for (j in 0 until 7) {
			assertEquals(0.0, res.lsPub9x9[7 * 9 + j], 1e-12, "Fix B L_UA must have zero off-diagonal coupling to slot $j")
			assertEquals(0.0, res.lsPub9x9[8 * 9 + j], 1e-12, "Fix B R_UA must have zero off-diagonal coupling to slot $j")
		}
		est.releaseBuffers()

		// (b) Negative Guard 1: Desk / stomach-rest (stationary hand, hp_std < 0.04 m)
		// (c) Negative Guard 2: Straight-down gravity-collinear arm (tilt < 14 deg & zero contrast)
		// (d) Negative Guard 3: High-tilt vertical-shoulder-axis collinearity (passes tilt & std, rejected by c_ext < 0.025 m!)
		// (e) Negative Guard 4: Flying / teleported controller (> maxNeckReach)
		val guardNames = arrayOf(
			"desk/stomach-rest",
			"straight-down collinear",
			"zero-contrast collinear",
			"flying-controller teleport",
		)
		val guardModes = intArrayOf(2, 3, 5, 4)
		for (gi in guardModes.indices) {
			val estGuard = BackgroundReferenceEstimator(startBackgroundWorker = false)
			estGuard.runMountingPass = false
			estGuard.runArmFixB = true
			val rigGuard = SyntheticRig()
			rigGuard.psiDriftDeg[7] = 35.0
			rigGuard.psiDriftDeg[8] = -35.0
			feedSyntheticDuration(
				estGuard,
				rigGuard,
				tStartS = 0.0,
				durationS = 30.0,
				dtS = 0.02,
				mode = 0,
				armMode = guardModes[gi],
			)
			assertTrue(estGuard.solveOnceForTest(paced = false), "Guard '${guardNames[gi]}' solve must finish cleanly")
			val gDiag = estGuard.getLastDiagSummary()
			val gRes = estGuard.getLatestResult()
			assertEquals(0, gDiag.armFixBActiveMask, "Fix B must REJECT ${guardNames[gi]} (mask=${gDiag.armFixBActiveMask})")
			assertEquals(0, gRes.obsState[7], "Fix B L_UA must stay UNOBSERVABLE under ${guardNames[gi]}")
			assertEquals(0, gRes.obsState[8], "Fix B R_UA must stay UNOBSERVABLE under ${guardNames[gi]}")
			estGuard.releaseBuffers()
		}
	}

	// =========================================================================
	// 5. Atomic reset epoch abort & SPSC overwrite protection
	// =========================================================================

	@Test
	fun testAtomicResetEpochAbortMidSolveAndSpscOverwriteGuard() {
		val resetActions: List<Pair<String, (BackgroundReferenceEstimator) -> Unit>> = listOf(
			"yawReset" to { it.onYawReset() },
			"mountingReset" to { it.onMountingReset() },
			"fullReset" to { it.onFullReset() },
		)
		for ((name, resetFn) in resetActions) {
			val est = BackgroundReferenceEstimator(
				startBackgroundWorker = false,
				pacerBudgetNs = 50_000L,
				pacerParkNs = 2_000_000L,
				pacerCheckStride = 16,
			)
			est.runMountingPass = false
			est.runArmFixB = false
			val rig = SyntheticRig()
			feedSyntheticDuration(est, rig, tStartS = 0.0, durationS = 90.0, dtS = 0.02, mode = 0)

			val started = CountDownLatch(1)
			val solveReturned = AtomicBoolean(true)
			val worker = Thread(
				{
					started.countDown()
					solveReturned.set(est.solveOnceForTest(paced = true))
				},
				"BgRef-EpochAbort-$name",
			).apply { isDaemon = true }
			worker.start()
			assertTrue(started.await(2, TimeUnit.SECONDS))
			// Let the first slice enter and then mutate epoch mid-solve
			Thread.sleep(3L)
			resetFn(est)
			worker.join(5_000L)
			assertFalse(worker.isAlive, "Worker did not abort promptly on $name")
			assertFalse(solveReturned.get(), "Mid-solve $name must abort solveOnceForTest")
			assertFalse(est.getLatestResult().valid, "Stale epoch result must NEVER be published after $name")
			assertTrue(est.getLastDiagSummary().abortedByEpoch, "DiagSummary must record abortedByEpoch on $name")
			est.releaseBuffers()
		}

		// SPSC overwrite guard: producer laps RING_CAP - GUARD_SLOTS -> immediate clean abort
		val estOv = BackgroundReferenceEstimator(startBackgroundWorker = false)
		val rigOv = SyntheticRig()
		feedSyntheticDuration(estOv, rigOv, tStartS = 0.0, durationS = 20.0, dtS = 0.02, mode = 0)
		// Force writeStartSeq far ahead of validFloorSeq (>= RING_CAP - GUARD_SLOTS) while keeping writeCommitSeq at 1000
		estOv.forceRingSeqForTest(
			writeStart = BackgroundReferenceEstimator.RING_CAP.toLong(),
			writeCommit = 1_000L,
			validFloor = 0L,
		)
		assertFalse(estOv.solveOnceForTest(paced = false), "SPSC overwrite must abort solve cleanly")
		assertTrue(estOv.getLastDiagSummary().abortedByOverwrite, "DiagSummary must flag abortedByOverwrite")
		assertFalse(estOv.getLatestResult().valid, "Overwritten ring must never publish")
		estOv.releaseBuffers()
	}

	// =========================================================================
	// 6. Zero-alloc & speed (ThreadMXBean: 0 B/tick & < 5 us/tick ingest, 0 B/slice solve)
	// =========================================================================

	@Test
	fun testZeroAllocAndSpeedPoseIngestAndBackgroundSolve() {
		val tmx = ManagementFactory.getThreadMXBean() as? ThreadMXBean
		assumeTrue(tmx != null && tmx.isThreadAllocatedMemorySupported, "ThreadMXBean allocation tracking unsupported")
		if (!tmx!!.isThreadAllocatedMemoryEnabled) {
			tmx.isThreadAllocatedMemoryEnabled = true
		}

		// --- Part A: Pose-thread ingestDirect (0 B/tick & < 5.0 us/tick steady at 200 Hz) ---
		val estIng = BackgroundReferenceEstimator(startBackgroundWorker = false)
		val qImu = DoubleArray(36)
		for (k in 0 until 9) qImu[k * 4 + 3] = 1.0
		val aWorld = DoubleArray(27)
		val pHmd = doubleArrayOf(0.0, 1.60, 0.0)
		val qHmd = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
		val pLh = doubleArrayOf(-0.30, 1.10, -0.25)
		val pRh = doubleArrayOf(0.30, 1.10, -0.25)

		var tNs = 10_000_000_000L
		// Warm up JIT & lazily allocate arena once
		for (i in 0 until 4_000) {
			val t = i * 0.005
			aWorld[0] = 0.8 * sin(6.0 * t)
			aWorld[2] = 0.6 * cos(5.0 * t)
			pHmd[0] = 0.1 * sin(2.0 * t)
			estIng.ingestDirect(tNs, qImu, aWorld, pHmd, qHmd, pLeftHand3 = pLh, lHandOk = true, pRightHand3 = pRh, rHandOk = true)
			tNs += 5_000_000L
		}

		val tid = Thread.currentThread().id
		val b0 = tmx.getThreadAllocatedBytes(tid)
		val b1 = tmx.getThreadAllocatedBytes(tid)
		val baseDelta = b1 - b0

		val nMeasure = 5_000
		val allocBefore = tmx.getThreadAllocatedBytes(tid)
		val wall0 = System.nanoTime()
		for (i in 0 until nMeasure) {
			val t = i * 0.005
			aWorld[0] = 0.8 * sin(6.0 * t)
			aWorld[2] = 0.6 * cos(5.0 * t)
			pHmd[0] = 0.1 * sin(2.0 * t)
			estIng.ingestDirect(tNs, qImu, aWorld, pHmd, qHmd, pLeftHand3 = pLh, lHandOk = true, pRightHand3 = pRh, rHandOk = true)
			tNs += 5_000_000L
		}
		val wallNs = System.nanoTime() - wall0
		val allocAfter = tmx.getThreadAllocatedBytes(tid)
		val ingestNetBytes = (allocAfter - allocBefore) - baseDelta
		val ingestUsPerTick = (wallNs * 1e-3) / nMeasure
		estIng.releaseBuffers()

		// --- Part B: Background paced solveOnceForTest (strictly 0 B/slice steady-state!) ---
		val estBg = BackgroundReferenceEstimator(
			startBackgroundWorker = false,
			pacerBudgetNs = 200_000L,
			pacerParkNs = 1_000L,
			pacerCheckStride = 64,
		)
		estBg.runMountingPass = true
		estBg.runArmFixB = true
		val rig = SyntheticRig()
		rig.psiDriftDeg[2] = 10.0
		rig.psiDriftDeg[7] = 15.0
		rig.mountDeg[2] = 10.0
		feedSyntheticDuration(estBg, rig, tStartS = 0.0, durationS = 30.0, dtS = 0.02, mode = 0, armMode = 1)
		// Warm up JIT across all background stages (zpSVF4, strap, Jacobi, FG, FB, Fix B, Mounting, publish)
		repeat(3) {
			assertTrue(estBg.solveOnceForTest(paced = true))
		}

		val bgBefore = tmx.getThreadAllocatedBytes(tid)
		assertTrue(estBg.solveOnceForTest(paced = true))
		val bgAfter = tmx.getThreadAllocatedBytes(tid)
		val bgNetBytes = (bgAfter - bgBefore) - baseDelta
		val bgSlices = estBg.getPacer().slices
		estBg.releaseBuffers()

		println(
			(
				"[BackgroundReferenceEstimatorTest] Zero-alloc & speed: " +
					"ingest=%.3f us/tick (%d B across %d ticks), bgSolve=%d B across %d slices"
				).format(ingestUsPerTick, ingestNetBytes, nMeasure, bgNetBytes, bgSlices),
		)
		assertEquals(0L, ingestNetBytes, "Pose-thread ingestDirect must allocate strictly 0 B/tick, got $ingestNetBytes B")
		assertTrue(ingestUsPerTick < 5.0, "Pose-thread ingestDirect must run < 5.0 us/tick, got $ingestUsPerTick us/tick")
		assertTrue(bgSlices >= 2L, "Expected multi-slice paced solve during 0-alloc check, got $bgSlices slices")
		assertEquals(0L, bgNetBytes, "Background solve must allocate strictly 0 B/slice, got $bgNetBytes B")
	}

	// =========================================================================
	// 7. Strict HOLD-gated live fusion, 0.000000 deg bleed & strap/mount guards
	// =========================================================================

	@Test
	fun testStrictHoldGatedLiveFusionZeroBleedAndStrapMountGuards() {
		val strap = OnlineTrackerPositionEstimator()
		val ah = AutoHeadingRecovery(strap)
		ah.setEnabledState(true)
		assertTrue(ah.isApplyingLive(), "AutoHeadingRecovery must be operational with bundled weights")

		val mount = OnlineMountingEstimator()
		mount.enabled = true

		// Build a valid BackgroundReferenceResult with +15 deg CHEST/HIP heading, GREEN E2 strap, +10 deg CHEST mount
		val bgRes = BackgroundReferenceEstimator.BackgroundReferenceResult()
		bgRes.valid = true
		bgRes.solveSeq = 1L
		bgRes.rc = ah.currentRc
		bgRes.mountEpoch = strap.currentMountEpoch
		bgRes.tPubSec = 85.0
		bgRes.tSolveSec = 100.0
		bgRes.hasLeftArm = true
		bgRes.hasRightArm = true
		for (k in 0 until 9) {
			bgRes.psiBgDeg[k] = 15.0
			bgRes.sigmaBgDeg[k] = 3.0
			bgRes.obsState[k] = BackgroundReferenceEstimator.OBS_OBSERVED
			bgRes.lsPub9x9[k * 9 + k] = 400.0
		}
		// Validated GREEN torso E0 & leg E2 strap lever arm + Gram (minEig = 50 >= 40, slipClean = true)
		bgRes.minEigBg[0] = 25.0
		bgRes.slipCleanBg[0] = true
		val trueU2 = doubleArrayOf(-0.11, -0.015, 0.025, 0.022, 0.215, -0.018)
		System.arraycopy(trueU2, 0, bgRes.uBg[2], 0, 6)
		for (d in 0 until 6) {
			bgRes.gBg[0][d * 6 + d] = 25.0
			bgRes.gBg[2][d * 6 + d] = 50.0
		}
		bgRes.minEigBg[2] = 50.0
		bgRes.slipCleanBg[2] = true
		// Unvalidated E3 (minEig = 8 < 40) and slipped E4 (slipClean = false)
		for (d in 0 until 6) {
			bgRes.gBg[3][d * 6 + d] = 8.0
			bgRes.gBg[4][d * 6 + d] = 80.0
		}
		bgRes.uBg[3][4] = 0.32
		bgRes.minEigBg[3] = 8.0
		bgRes.slipCleanBg[3] = true
		bgRes.uBg[4][4] = 0.35
		bgRes.minEigBg[4] = 80.0
		bgRes.slipCleanBg[4] = false
		// Mount: CHEST(2) positive Fisher, HIP(0) zero Fisher
		bgRes.mBgDeg[2] = 10.0
		bgRes.mountFisher[2] = 6000.0
		bgRes.mBgDeg[0] = 12.0
		bgRes.mountFisher[0] = 0.0

		// (a) Active upright svfBandOk=true motion: fuses smoothly with C^1 slew in [0.50, 1.75] deg/s & no double-counting
		val sni = DoubleArray(9) { 100.0 }
		ah.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = sni, uprightFrac = 1.0, seated = false)
		val dtS = 0.02
		var prevChest = 0.0
		var maxStepDegPerS = 0.0
		for (step in 0 until 800) {
			val ok = ah.stepBackgroundHeadingFusion(bgRes, nowSec = 100.0 + step * dtS, dtS = dtS)
			assertTrue(ok, "Active upright svfBandOk=true fusion must step")
			val cur = ah.getAppliedYawDeg(2)
			val rate = abs(cur - prevChest) / dtS
			if (rate > maxStepDegPerS) maxStepDegPerS = rate
			prevChest = cur
		}
		val fusedAfter16s = ah.getAppliedYawDeg(2)
		assertTrue(maxStepDegPerS in 0.50..1.751, "Background heading C^1 slew must stay in [0.50, 1.75] deg/s, got $maxStepDegPerS deg/s")
		assertTrue(fusedAfter16s in 5.0..15.0, "Expected precision-weighted CHEST pull in [5..15.0] deg, got $fusedAfter16s")
		// Repeated publication of the same bgRes must converge asymptotically without double-counting overshoot
		val fusedBeforeRepeat = fusedAfter16s
		for (step in 800 until 1050) {
			ah.stepBackgroundHeadingFusion(bgRes, nowSec = 100.0 + step * dtS, dtS = dtS)
		}
		val fusedAfterRepeat = ah.getAppliedYawDeg(2)
		assertTrue(fusedAfterRepeat <= 15.0, "Repeated bgRes must never double-count above psiBg=15 deg, got $fusedAfterRepeat")
		assertTrue(fusedAfterRepeat >= fusedBeforeRepeat - 1.5, "Stable fused yaw must remain monotonic/bounded")

		// (b) Strict 0.000000 deg bleed across ALL 7 HOLD states (starting from non-zero bgDeltaDeg!)
		val holdSnapshot = ah.getAppliedYawDegCopy()
		assertTrue(abs(holdSnapshot[2]) > 4.0, "Precondition: non-zero bgDeltaDeg before HOLD tests")
		val bgPullOther = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			copyFrom(bgRes)
			solveSeq = 2L
			for (k in 0 until 9) psiBgDeg[k] = -40.0 // strong opposite pull to prove 0.000000 deg bleed!
		}
		val holdScenarios: List<Pair<String, () -> Unit>> = listOf(
			"sitting" to {
				ah.setPausedForTrackingState(false)
				ah.onHmdStabilizing(false)
				ah.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = sni, uprightFrac = 1.0, seated = true)
			},
			"lying" to {
				ah.setPausedForTrackingState(false)
				ah.onHmdStabilizing(false)
				ah.setCouplingForBgTest(svfBandOk = true, pausedPosture = true, svfNodeInfo9 = sni, uprightFrac = 0.0, seated = false)
			},
			"quietStanding" to {
				ah.setPausedForTrackingState(false)
				ah.onHmdStabilizing(false)
				ah.setCouplingForBgTest(svfBandOk = false, pausedPosture = false, svfNodeInfo9 = sni, uprightFrac = 1.0, seated = false)
			},
			"PAUSED_POSTURE" to {
				ah.setPausedForTrackingState(false)
				ah.onHmdStabilizing(false)
				ah.setCouplingForBgTest(svfBandOk = true, pausedPosture = true, svfNodeInfo9 = sni, uprightFrac = 0.2, seated = false)
			},
			"pauseTracking" to {
				ah.onHmdStabilizing(false)
				ah.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = sni, uprightFrac = 1.0, seated = false)
				ah.setPausedForTrackingState(true)
			},
			"hmdStabilizing" to {
				ah.setPausedForTrackingState(false)
				ah.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = sni, uprightFrac = 1.0, seated = false)
				ah.onHmdStabilizing(true)
			},
			"hmdOffHead" to {
				ah.setPausedForTrackingState(false)
				ah.onHmdStabilizing(false)
				ah.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = sni, uprightFrac = 1.0, seated = false, hmdOffHead = true)
			},
		)
		var maxBleedAll = 0.0
		for ((label, setup) in holdScenarios) {
			setup()
			for (step in 0 until 200) {
				assertFalse(
					ah.stepBackgroundHeadingFusion(bgPullOther, nowSec = 120.0 + step * dtS, dtS = dtS),
					"HOLD state '$label' must reject background heading update",
				)
			}
			val after = ah.getAppliedYawDegCopy()
			for (k in 0 until 9) {
				val bleed = abs(after[k] - holdSnapshot[k])
				if (bleed > maxBleedAll) maxBleedAll = bleed
				assertEquals(
					holdSnapshot[k],
					after[k],
					0.0,
					"HOLD state '$label' slot $k bled by $bleed deg (must be strictly 0.000000 deg)",
				)
			}
		}
		ah.setPausedForTrackingState(false)
		ah.onHmdStabilizing(false)

		// Yaw reset immediately zeroes bgDeltaDeg and rejects stale rc
		ah.onYawReset()
		val afterReset = ah.getBgDeltaDegCopyForTest()
		for (k in 0 until 9) assertEquals(0.0, afterReset[k], 0.0, "onYawReset must zero bgDeltaDeg[$k]")
		ah.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = sni, uprightFrac = 1.0, seated = false)
		assertFalse(ah.stepBackgroundHeadingFusion(bgRes, nowSec = 130.0, dtS = dtS), "Stale rc bgRes must be rejected after yaw reset")

		// (c) Strap fusion guards: GREEN E2 fuses cleanly; unvalidated E3, slipped E4, and stale mountEpoch are rejected
		val u2Before = DoubleArray(6)
		val u3Before = DoubleArray(6)
		val u4Before = DoubleArray(6)
		strap.copyEdgeUForHeading(2, u2Before)
		strap.copyEdgeUForHeading(3, u3Before)
		strap.copyEdgeUForHeading(4, u4Before)

		assertTrue(strap.applyBackgroundStrapEstimate(bgRes), "Validated GREEN E2 must fuse into OnlineTrackerPositionEstimator")
		val u2After = DoubleArray(6)
		val u3After = DoubleArray(6)
		val u4After = DoubleArray(6)
		strap.copyEdgeUForHeading(2, u2After)
		strap.copyEdgeUForHeading(3, u3After)
		strap.copyEdgeUForHeading(4, u4After)
		val expectedU2z = (20.0 * u2Before[2] + 50.0 * trueU2[2]) / (20.0 + 50.0 + 1e-4)
		assertTrue(
			abs(u2After[2] - expectedU2z) < 1e-3,
			"Validated GREEN E2 u_p.z must blend cleanly with wOnline=20.0 cold stability floor (expected=$expectedU2z, got=${u2After[2]})",
		)
		for (i in 0 until 6) {
			assertEquals(u3Before[i], u3After[i], 1e-12, "Unvalidated E3 (minEig < 12) must be rejected")
			assertEquals(u4Before[i], u4After[i], 1e-12, "Slipped E4 (slipClean = false) must be rejected")
		}
		// Stale mountEpoch after mounting reset must be rejected
		strap.onMountingOrFullReset()
		val staleStrapRes = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			copyFrom(bgRes)
			solveSeq = 99L
			// stale mountEpoch = 0 != strap.currentMountEpoch (1)
		}
		assertFalse(strap.applyBackgroundStrapEstimate(staleStrapRes), "Stale mountEpoch strap update must be rejected")

		// (d) Mounting fusion guards: default bgMountFusionEnabled == false -> 0.000 deg pull;
		// opt-in true -> 0 Fisher -> 0.000000 deg pull, positive Fisher -> <= 1.0 deg/s slew, stale mountEpoch rejected
		assertFalse(mount.bgMountFusionEnabled, "bgMountFusionEnabled must default to false for live safety")
		assertFalse(mount.applyBackgroundMountEstimate(bgRes, dtS), "Default bgMountFusionEnabled=false must reject mount fusion")
		val mBefore = FloatArray(7)
		val mAfter = FloatArray(7)
		mount.copyOffsetsDeg(mBefore)
		assertEquals(0.0f, mBefore[2], 0.0f, "Default bgMountFusionEnabled=false must produce 0.000 deg pull")
		mount.bgMountFusionEnabled = true
		var maxMountStepDegS = 0.0
		var prevM2 = mBefore[2].toDouble()
		for (step in 0 until 100) {
			assertTrue(mount.applyBackgroundMountEstimate(bgRes, dtS))
			mount.copyOffsetsDeg(mAfter)
			val rate = abs(mAfter[2] - prevM2) / dtS
			if (rate > maxMountStepDegS) maxMountStepDegS = rate
			prevM2 = mAfter[2].toDouble()
		}
		assertEquals(0.0f, mAfter[0], 0.0f, "Zero mountFisher slot 0 must have strictly 0.000000 deg pull")
		assertTrue(mAfter[2] in 1.5f..2.1f, "Expected ~2.0 deg CHEST mount after 2 s at 1 deg/s slew, got ${mAfter[2]}")
		assertTrue(maxMountStepDegS <= 1.01, "Mount slew must stay <= 1.0 deg/s, got $maxMountStepDegS deg/s")
		mount.reset()
		assertFalse(mount.applyBackgroundMountEstimate(bgRes, dtS), "Stale mountEpoch mount update must be rejected")

		println(
			(
				"[BackgroundReferenceEstimatorTest] HOLD fusion & guards: maxBleed=%.6f deg (7 states), " +
					"maxHeadingSlew=%.3f deg/s, maxMountSlew=%.3f deg/s"
				).format(maxBleedAll, maxStepDegPerS, maxMountStepDegS),
		)
	}

	// =========================================================================
	// 8. -Xmx128M memory footprint (<= 6.50 MiB, lazy 0 B -> active -> 0 B release)
	// =========================================================================

	@Test
	fun testMemoryFootprintUnder650MiBLazyAllocAndFullRelease() {
		val est = BackgroundReferenceEstimator(startBackgroundWorker = false)
		assertFalse(est.isBuffersAllocated(), "Arena must be lazily unallocated before first active ingest")
		assertEquals(0L, est.allocatedArenaBytes(), "allocatedArenaBytes() must be 0 B before active ingest")

		val qId = DoubleArray(36)
		for (k in 0 until 9) qId[k * 4 + 3] = 1.0
		val acc = DoubleArray(27)
		val pHmd = doubleArrayOf(0.0, 1.60, 0.0)
		val qHmd = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
		assertTrue(est.ingestDirect(1_000_000_000L, qId, acc, pHmd, qHmd))

		assertTrue(est.isBuffersAllocated(), "Arena must be allocated after first active ingest")
		val arenaBytes = est.allocatedArenaBytes()
		val totalBytes = est.totalAllocatedBytes()
		val totalMiB = totalBytes / (1024.0 * 1024.0)
		println(
			"[BackgroundReferenceEstimatorTest] Memory footprint: arena=%d B, total=%d B (%.4f MiB <= 6.50 MiB)"
				.format(arenaBytes, totalBytes, totalMiB),
		)
		assertTrue(arenaBytes > 6_000_000L, "Expected active arena > 6.0 MB, got $arenaBytes B")
		assertTrue(
			totalBytes <= BackgroundReferenceEstimator.MAX_ARENA_BYTES,
			"totalAllocatedBytes()=$totalBytes B exceeds 6.50 MiB ceiling (${BackgroundReferenceEstimator.MAX_ARENA_BYTES} B)",
		)

		est.releaseBuffers()
		assertFalse(est.isBuffersAllocated())
		assertEquals(0L, est.allocatedArenaBytes(), "releaseBuffers() must reclaim 100% of arena")

		// Re-allocate then disable -> must release back to 0 B
		assertTrue(est.ingestDirect(2_000_000_000L, qId, acc, pHmd, qHmd))
		assertTrue(est.isBuffersAllocated())
		est.setEnabledState(false)
		assertFalse(est.isBuffersAllocated())
		assertEquals(0L, est.allocatedArenaBytes(), "setEnabledState(false) must release arena to 0 B")

		// Re-enable, allocate, then shutdown -> must release back to 0 B
		est.setEnabledState(true)
		assertTrue(est.ingestDirect(3_000_000_000L, qId, acc, pHmd, qHmd))
		assertTrue(est.isBuffersAllocated())
		est.shutdown()
		assertFalse(est.isBuffersAllocated())
		assertEquals(0L, est.allocatedArenaBytes(), "shutdown() must release arena to 0 B")
	}

	// =========================================================================
	// 9. Flat-load micro-slicing on full 15,000-frame (5-min @ 50 Hz) window
	// =========================================================================

	@Test
	fun testFull15kFramePacedFlatLoadMaxSliceUnder1msAndBitExactParity() {
		// Warm up JIT once on a short paced solve so real-clock maxSlice reflects steady HotSpot C2 execution
		val estWarm = BackgroundReferenceEstimator(
			startBackgroundWorker = false,
			pacerBudgetNs = CooperativePacer.DEFAULT_BUDGET_NS,
			pacerParkNs = 500_000L,
			pacerCheckStride = CooperativePacer.DEFAULT_CHECK_STRIDE,
		)
		estWarm.runMountingPass = true
		estWarm.runArmFixB = false
		val rigWarm = SyntheticRig()
		feedSyntheticDuration(estWarm, rigWarm, tStartS = 0.0, durationS = 40.0, dtS = 0.02, mode = 0)
		assertTrue(estWarm.solveOnceForTest(paced = true))
		estWarm.releaseBuffers()

		// Build full 15,000-frame (300 s @ 50 Hz) identical inputs for unpaced vs paced estimators
		val estUnpaced = BackgroundReferenceEstimator(startBackgroundWorker = false)
		val estPaced = BackgroundReferenceEstimator(
			startBackgroundWorker = false,
			pacerBudgetNs = CooperativePacer.DEFAULT_BUDGET_NS, // exact 0.35 ms budget!
			pacerParkNs = 1_000_000L, // 1 ms real LockSupport.parkNanos to keep JUnit fast while testing real slices
			pacerCheckStride = CooperativePacer.DEFAULT_CHECK_STRIDE,
		)
		estUnpaced.runMountingPass = true
		estPaced.runMountingPass = true
		estUnpaced.runArmFixB = false
		estPaced.runArmFixB = false

		val rig = SyntheticRig()
		for (k in 0 until 7) rig.psiDriftDeg[k] = -14.0
		val baseNs = 5_000_000_000L
		for (i in 0 until BackgroundReferenceEstimator.MAX_WIN) {
			val t = i * 0.02
			val nowNs = baseNs + (t * 1e9).toLong()
			rig.sample(t, mode = 0, armMode = 0)
			estUnpaced.ingestDirect(nowNs, rig.qImu, rig.aWorld, rig.pHmd, rig.qHmd)
			estPaced.ingestDirect(nowNs, rig.qImu, rig.aWorld, rig.pHmd, rig.qHmd)
		}
		assertEquals(BackgroundReferenceEstimator.MAX_WIN.toLong(), estPaced.getRingWriteCommitSeqForTest())

		assertTrue(estUnpaced.solveOnceForTest(paced = false), "Unpaced 15k-frame solve must succeed")
		assertTrue(estPaced.solveOnceForTest(paced = true), "Paced 15k-frame solve must succeed")

		val rUn = estUnpaced.getLatestResult()
		val rPa = estPaced.getLatestResult()
		val pacer = estPaced.getPacer()
		val maxSliceMs = pacer.maxSliceNs * 1e-6
		val workMs = pacer.totalWorkNs * 1e-6
		println(
			(
				"[BackgroundReferenceEstimatorTest] 15k-frame paced flat-load: " +
					"slices=${pacer.slices}, yields=${pacer.yieldCount}, work=%.2f ms, maxSlice=%.3f ms, duty=%.2f%%"
				).format(workMs, maxSliceMs, pacer.dutyCycle() * 100.0),
		)

		assertTrue(pacer.slices >= 5L, "Expected multi-slice cooperative execution on 15k frames, got ${pacer.slices}")
		assertEquals(pacer.yieldCount + 1L, pacer.slices)
		assertTrue(maxSliceMs < 1.0, "Flat-load 15k-frame maxSlice must stay < 1.0 ms, got $maxSliceMs ms")

		// Bit-exact IEEE-754 parity between unpaced and paced results
		for (k in 0 until 9) {
			assertEquals(
				java.lang.Double.doubleToRawLongBits(rUn.psiBgDeg[k]),
				java.lang.Double.doubleToRawLongBits(rPa.psiBgDeg[k]),
				"psiBgDeg[$k] bit mismatch between unpaced and paced 15k solve",
			)
			assertEquals(
				java.lang.Double.doubleToRawLongBits(rUn.sigmaBgDeg[k]),
				java.lang.Double.doubleToRawLongBits(rPa.sigmaBgDeg[k]),
				"sigmaBgDeg[$k] bit mismatch between unpaced and paced 15k solve",
			)
			assertEquals(rUn.obsState[k], rPa.obsState[k])
		}
		for (i in 0 until 81) {
			assertEquals(
				java.lang.Double.doubleToRawLongBits(rUn.lsPub9x9[i]),
				java.lang.Double.doubleToRawLongBits(rPa.lsPub9x9[i]),
				"lsPub9x9[$i] bit mismatch",
			)
		}
		for (e in 0 until 9) {
			for (i in 0 until 6) {
				assertEquals(
					java.lang.Double.doubleToRawLongBits(rUn.uBg[e][i]),
					java.lang.Double.doubleToRawLongBits(rPa.uBg[e][i]),
					"uBg[$e][$i] bit mismatch",
				)
			}
			assertEquals(
				java.lang.Double.doubleToRawLongBits(rUn.minEigBg[e]),
				java.lang.Double.doubleToRawLongBits(rPa.minEigBg[e]),
			)
		}
		for (k in 0 until 7) {
			assertEquals(
				java.lang.Double.doubleToRawLongBits(rUn.mBgDeg[k]),
				java.lang.Double.doubleToRawLongBits(rPa.mBgDeg[k]),
			)
			assertEquals(
				java.lang.Double.doubleToRawLongBits(rUn.mountFisher[k]),
				java.lang.Double.doubleToRawLongBits(rPa.mountFisher[k]),
			)
		}
		estUnpaced.releaseBuffers()
		estPaced.releaseBuffers()
	}

	// =========================================================================
	// 10. Deterministic replay strict causality & zero future peeking
	// =========================================================================

	@Test
	fun testDeterministicReplayStrictCausalityAndZeroFuturePeeking() {
		val estA = BackgroundReferenceEstimator(startBackgroundWorker = false)
		val estB = BackgroundReferenceEstimator(startBackgroundWorker = false)
		estA.runMountingPass = false
		estB.runMountingPass = false
		estA.runArmFixB = false
		estB.runArmFixB = false

		val rigA = SyntheticRig()
		val rigB = SyntheticRig()
		for (k in 0 until 7) {
			rigA.psiDriftDeg[k] = 12.0
			rigB.psiDriftDeg[k] = 12.0
		}
		val baseNs = 2_000_000_000L
		val t40Ns = feedSyntheticDuration(estA, rigA, tStartS = 0.0, durationS = 40.0, dtS = 0.02, mode = 0, baseNs = baseNs)
		feedSyntheticDuration(estB, rigB, tStartS = 0.0, durationS = 40.0, dtS = 0.02, mode = 0, baseNs = baseNs)

		// Schedule causal solve at t = 40.0 s with solveLatencyS = 0.50 s
		assertTrue(estA.solveWindowSyncForReplay(t40Ns, publishDelayS = 0.50))
		assertTrue(estB.solveWindowSyncForReplay(t40Ns, publishDelayS = 0.50))

		// Strictly NEVER publishes before simTimeS + solveLatencyS
		assertFalse(estA.advanceReplayPublish(t40Ns + 100_000_000L), "Must not publish at t + 0.10 s")
		assertFalse(estA.advanceReplayPublish(t40Ns + 499_999_999L), "Must not publish 1 ns before publishAtNs")
		assertFalse(estA.getLatestResult().valid, "Result must stay invalid before publishAtNs")

		// Corrupt future frames [40.02..40.48 s] on Estimator B ONLY (wild +95 deg jump) while A stays clean
		for (k in 0 until 7) rigB.psiDriftDeg[k] = 95.0
		feedSyntheticDuration(estA, rigA, tStartS = 40.02, durationS = 0.46, dtS = 0.02, mode = 0, baseNs = baseNs)
		feedSyntheticDuration(estB, rigB, tStartS = 40.02, durationS = 0.46, dtS = 0.02, mode = 0, baseNs = baseNs)

		// At t >= simTimeS + solveLatencyS, BOTH publish cleanly with bit-exact identical results (zero future peeking!)
		val tPubNs = t40Ns + 500_000_000L
		assertTrue(estA.advanceReplayPublish(tPubNs), "Estimator A must publish at t + 0.50 s")
		assertTrue(estB.advanceReplayPublish(tPubNs), "Estimator B must publish at t + 0.50 s")
		assertFalse(estA.advanceReplayPublish(tPubNs + 20_000_000L), "Already-published replay result must not republish")

		val rA = estA.getLatestResult()
		val rB = estB.getLatestResult()
		assertTrue(rA.valid && rB.valid)
		for (k in 0 until 9) {
			assertEquals(
				java.lang.Double.doubleToRawLongBits(rA.psiBgDeg[k]),
				java.lang.Double.doubleToRawLongBits(rB.psiBgDeg[k]),
				"Future frame corruption leaked into causal replay slot $k",
			)
		}
		for (i in 0 until 81) {
			assertEquals(
				java.lang.Double.doubleToRawLongBits(rA.lsPub9x9[i]),
				java.lang.Double.doubleToRawLongBits(rB.lsPub9x9[i]),
			)
		}

		// Reset occurring during solve latency window MUST cancel stale pending publication
		val t41Ns = t40Ns + 1_000_000_000L
		assertTrue(estA.solveWindowSyncForReplay(t41Ns, publishDelayS = 0.50))
		estA.onYawReset()
		assertFalse(
			estA.advanceReplayPublish(t41Ns + 600_000_000L),
			"Yaw reset before publishAtNs must cancel stale pre-reset replay publication",
		)
		assertFalse(estA.getLatestResult().valid, "Live result must stay invalid after reset cancels pending publish")
		assertNotEquals(rA.rc, estA.getCurrentRc())

		estA.releaseBuffers()
		estB.releaseBuffers()
	}

	// =========================================================================
	// 11. Regression guards for all 5 surgical fix root causes
	// =========================================================================

	@Test
	fun testPostFixRegressionGuardsAllFiveRootCauses() {
		// (a) 162 Hz (40.5 Hz decimated) 360 s stream keeps window <= 300 s with zero overlap double-counting
		val est162 = BackgroundReferenceEstimator(startBackgroundWorker = false)
		est162.runMountingPass = false
		est162.runArmFixB = false
		val rig162 = SyntheticRig()
		val dt162 = 1.0 / 162.0
		val baseNs = 1_000_000_000L
		feedSyntheticDuration(est162, rig162, tStartS = 0.0, durationS = 300.0, dtS = dt162, mode = 0, baseNs = baseNs)
		assertTrue(est162.solveOnceForTest(paced = false), "162 Hz solve at 300 s must succeed")
		val eig300 = est162.getLatestResult().minEigBg[2]
		assertTrue(eig300 > 100.0, "Expected strong E2 eig at 300 s, got $eig300")

		feedSyntheticDuration(est162, rig162, tStartS = 300.0, durationS = BackgroundReferenceEstimator.STRIDE_S, dtS = dt162, mode = 0, baseNs = baseNs)
		assertTrue(est162.solveOnceForTest(paced = false), "162 Hz solve at 315 s must succeed")
		val eig315 = est162.getLatestResult().minEigBg[2]
		val exit315 = est162.getLastDiagSummary().exitingStrapFrames

		feedSyntheticDuration(est162, rig162, tStartS = 315.0, durationS = BackgroundReferenceEstimator.STRIDE_S, dtS = dt162, mode = 0, baseNs = baseNs)
		assertTrue(est162.solveOnceForTest(paced = false), "162 Hz solve at 330 s must succeed")
		val eig330 = est162.getLatestResult().minEigBg[2]
		val ratio315 = eig315 / eig300
		val ratio330 = eig330 / eig315
		assertTrue(
			ratio315 in 1.015..1.12 && ratio330 in 1.015..1.12,
			"Expected ~5% per-15s Gram growth (zero overlap overcount), got ratio315=$ratio315, ratio330=$ratio330",
		)
		// 15 s @ 40.5 Hz, stride 2, x 9 edges ~= 2734 edge-frames (old 100.5 s overcount would be ~18,300)
		assertTrue(
			exit315 in 2000..3600,
			"Expected ~15 s (~2734 edge-frames @ 40.5 Hz stride 2 x 9 edges) exiting slice at 315 s, got $exit315",
		)
		est162.releaseBuffers()

		// (b) Bed-lying window after standing preserves causalStandHmdY and marks 0 lying slots observable
		val estLie = BackgroundReferenceEstimator(startBackgroundWorker = false)
		estLie.runMountingPass = false
		estLie.runArmFixB = false
		val rigLie = SyntheticRig()
		feedSyntheticDuration(estLie, rigLie, tStartS = 0.0, durationS = 30.0, dtS = 0.02, mode = 0, baseNs = baseNs)
		assertTrue(estLie.solveOnceForTest(paced = false), "Initial upright solve must succeed")
		val standAfterUp = estLie.getCausalStandHmdYForTest()
		assertTrue(standAfterUp > 1.35, "Expected standing HMD Y > 1.35 m, got $standAfterUp")

		// Feed 320 s of pure reclined/lying posture so the entire 300 s window has nUpLeg == 0
		feedSyntheticDuration(estLie, rigLie, tStartS = 30.0, durationS = 320.0, dtS = 0.02, mode = 4, baseNs = baseNs)
		estLie.solveOnceForTest(paced = false)
		val standAfterLie = estLie.getCausalStandHmdYForTest()
		assertEquals(standAfterUp, standAfterLie, 1e-6, "Lying frames must not drag causalStandHmdY downward")
		val lieDiag = estLie.getLastDiagSummary()
		assertEquals(0, lieDiag.segmentsSolved, "Pure lying window must idle-skip with 0 active upright segments")
		estLie.releaseBuffers()

		// (c) AutoHeadingRecovery sidewaysGaze HOLD (0.000000 deg bleed) + combinedTargetYawDeg tracks online + bgDelta
		val strap = OnlineTrackerPositionEstimator()
		val ah = AutoHeadingRecovery(strap)
		ah.setEnabledState(true)
		ah.setAppliedYawDegForTest(DoubleArray(9) { 4.0 })
		ah.setTargetSafeDegForTest(DoubleArray(9) { 5.0 })
		val sni = DoubleArray(9) { 500.0 }
		val bgHeadingRes = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			valid = true
			solveSeq = 1L
			rc = ah.currentRc
			mountEpoch = strap.currentMountEpoch
			tPubSec = 8.0
			tSolveSec = 10.0
			hasLeftArm = true
			hasRightArm = true
			for (k in 0 until 9) {
				psiBgDeg[k] = 16.0
				sigmaBgDeg[k] = 3.0
				obsState[k] = BackgroundReferenceEstimator.OBS_OBSERVED
				lsPub9x9[k * 9 + k] = 400.0
			}
		}
		val dtS = 0.02
		ah.setCouplingForBgTest(
			svfBandOk = true,
			pausedPosture = false,
			svfNodeInfo9 = sni,
			uprightFrac = 1.0,
			seated = false,
			sidewaysGaze = true,
		)
		val beforeGaze = ah.getAppliedYawDegCopy()
		for (step in 0 until 150) {
			assertFalse(
				ah.stepBackgroundHeadingFusion(bgHeadingRes, nowSec = 10.0 + step * dtS, dtS = dtS),
				"sidewaysGaze HOLD must reject background heading update",
			)
		}
		val afterGaze = ah.getAppliedYawDegCopy()
		for (k in 0 until 9) {
			assertEquals(beforeGaze[k], afterGaze[k], 0.0, "sidewaysGaze slot $k must have 0.000000 deg bleed")
		}

		// Clear sidewaysGaze -> fusion engages and combinedTargetYawDeg reflects onlineApplied + bgDeltaTarget
		ah.setCouplingForBgTest(
			svfBandOk = true,
			pausedPosture = false,
			svfNodeInfo9 = sni,
			uprightFrac = 1.0,
			seated = false,
			sidewaysGaze = false,
		)
		for (step in 0 until 300) {
			assertTrue(ah.stepBackgroundHeadingFusion(bgHeadingRes, nowSec = 20.0 + step * dtS, dtS = dtS))
		}
		val combTgt = ah.getCombinedTargetYawDegCopy()
		val snapTgt = ah.refreshSnapshot().targetSafeDeg
		val bgDeltaNow = ah.getBgDeltaDegCopyForTest()
		for (k in 0 until 7) {
			assertTrue(bgDeltaNow[k] > 2.0, "Expected positive bgDeltaDeg[$k] after active fusion, got ${bgDeltaNow[k]}")
			assertTrue(combTgt[k] > 10.0, "combinedTargetYawDeg[$k] must include bg target (got ${combTgt[k]})")
			assertEquals(combTgt[k], snapTgt[k], 1e-6, "HeadingSnapshot.targetSafeDeg[$k] must match combined target")
		}

		// (d) OnlineTrackerPositionEstimator onMountingOrFullReset never bakes bgLastMinEig into edgeOnlineMinEig
		//     and warm-trusted straps resist z=0 shrinkage when unbiased (gBg, rhsBg) are supplied
		val warmMap = LinkedHashMap<String, DoubleArray>()
		val uWarmE2 = doubleArrayOf(-0.11, -0.02, 0.080, 0.015, 0.20, -0.065)
		warmMap["HIP->L_TH"] = uWarmE2
		assertEquals(1, strap.loadWarmStartDoubleArrays(warmMap))
		assertTrue(strap.isEdgeWarmTrusted(2))

		val bgStrapRes = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			valid = true
			solveSeq = 1L
			rc = 0
			mountEpoch = strap.currentMountEpoch
			val diagW = doubleArrayOf(180.0, 180.0, 16.0, 180.0, 180.0, 16.0)
			for (i in 0 until 6) {
				gBg[2][i * 6 + i] = diagW[i]
				rhsBg[2][i] = diagW[i] * uWarmE2[i]
				// Simulate shrinkage-biased uBg (z dragged toward 0 by lambda=20)
				uBg[2][i] = (diagW[i] * uWarmE2[i]) / (diagW[i] + 20.0)
			}
			hasRhsBg[2] = true
			minEigBg[2] = 200.0
			slipCleanBg[2] = true
		}
		assertTrue(strap.applyBackgroundStrapEstimate(bgStrapRes))
		val uAfterFuse = DoubleArray(6)
		strap.copyEdgeUForHeading(2, uAfterFuse)
		assertEquals(
			uWarmE2[2],
			uAfterFuse[2],
			2e-3,
			"Unbiased (gBg, rhsBg) fusion must preserve warm-trusted z=${uWarmE2[2]} without z=0 shrinkage",
		)
		assertEquals(
			uWarmE2[5],
			uAfterFuse[5],
			2e-3,
			"Unbiased (gBg, rhsBg) fusion must preserve warm-trusted child z=${uWarmE2[5]} without z=0 shrinkage",
		)
		// Mounting reset must NOT bake bgLastMinEig (200) into edgeOnlineMinEig
		strap.onMountingOrFullReset()
		val onlineEigAfterReset = strap.getEdgeOnlineMinEigForTest(2)
		assertTrue(
			onlineEigAfterReset <= 45.0,
			"onMountingOrFullReset must never bake bgLastMinEig=200 into edgeOnlineMinEig (got $onlineEigAfterReset)",
		)

		// (e) OnlineMountingEstimator: default bgMountFusionEnabled=false blocks pulls; opt-in true preserves gateOnActiveMotion HOLD
		val mount = OnlineMountingEstimator()
		val bgMountRes = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			valid = true
			solveSeq = 1L
			rc = 0
			mountEpoch = mount.currentMountEpoch
			mBgDeg[2] = 10.0
			mountFisher[2] = 20_000.0
		}
		val act2 = BooleanArray(7) { it == 2 }
		assertFalse(mount.bgMountFusionEnabled)
		mount.setBgActiveGateForTest(act2, pausedPosture = false, lyingProb = 0.0)
		assertFalse(mount.applyBackgroundMountEstimate(bgMountRes, dtS, gateOnActiveMotion = true))
		mount.bgMountFusionEnabled = true
		mount.setBgActiveGateForTest(BooleanArray(7), pausedPosture = false, lyingProb = 0.0)
		// Inactive by default -> gateOnActiveMotion=true must reject with 0.000 deg pull
		for (step in 0 until 50) {
			assertFalse(mount.applyBackgroundMountEstimate(bgMountRes, dtS, gateOnActiveMotion = true))
		}
		val mOut = FloatArray(7)
		mount.copyOffsetsDeg(mOut)
		assertEquals(0.0f, mOut[2], 0.0f, "Unobservable slot must HOLD at 0.000 deg when gateOnActiveMotion=true")

		// Enable active motion on slot 2 -> slews smoothly toward target
		mount.setBgActiveGateForTest(act2, pausedPosture = false, lyingProb = 0.0)
		for (step in 0 until 100) {
			assertTrue(mount.applyBackgroundMountEstimate(bgMountRes, dtS, gateOnActiveMotion = true))
		}
		mount.copyOffsetsDeg(mOut)
		val appliedM2 = mOut[2]
		assertTrue(appliedM2 in 1.5f..2.1f, "Expected ~2.0 deg active slew on slot 2, got $appliedM2")

		// Subsequent window with fBg == 0 must HOLD appliedM2 (zero unwind ping-pong!)
		val bgMountZero = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			valid = true
			solveSeq = 2L
			rc = 0
			mountEpoch = mount.currentMountEpoch
			mBgDeg[2] = 0.0
			mountFisher[2] = 0.0
		}
		for (step in 0 until 100) {
			mount.applyBackgroundMountEstimate(bgMountZero, dtS, gateOnActiveMotion = true)
			mount.applyBackgroundMountEstimate(bgMountZero, dtS, gateOnActiveMotion = false)
		}
		mount.copyOffsetsDeg(mOut)
		assertEquals(appliedM2, mOut[2], 0.0f, "fBg == 0 must HOLD previously applied bg mount (0.000 deg unwind)")

		// Posture HOLD (pausedPosture or lyingProb >= 0.15) must reject even if slot flag was true
		val bgMountPull = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			valid = true
			solveSeq = 3L
			rc = 0
			mountEpoch = mount.currentMountEpoch
			mBgDeg[2] = -15.0
			mountFisher[2] = 20_000.0
		}
		mount.setBgActiveGateForTest(act2, pausedPosture = true, lyingProb = 0.0)
		assertFalse(mount.applyBackgroundMountEstimate(bgMountPull, dtS, gateOnActiveMotion = true))
		mount.setBgActiveGateForTest(act2, pausedPosture = false, lyingProb = 0.5)
		assertFalse(mount.applyBackgroundMountEstimate(bgMountPull, dtS, gateOnActiveMotion = true))
		mount.copyOffsetsDeg(mOut)
		assertEquals(appliedM2, mOut[2], 0.0f, "Posture/lying HOLD must produce 0.000 deg mount pull")

		println(
			(
				"[BackgroundReferenceEstimatorTest] Post-fix regression guards PASS: " +
					"ratio315=%.3f, ratio330=%.3f, exit315=%d, standY=%.2f->%.2f, " +
					"onlineEigReset=%.1f, mountHold=%.2f deg"
				).format(ratio315, ratio330, exit315, standAfterUp, standAfterLie, onlineEigAfterReset, appliedM2),
		)
	}

	@Test
	fun testRound1RegressionGuardsBugs1To4() {
		val dtS = 0.02
		val sni = DoubleArray(9) { 500.0 }

		// Bug 2 + Bug 1B: instantaneous liveSidewaysGazeActive gates bg fusion (0.000000 deg bleed even when
		// 25 s coup.sidewaysGaze is false), and sticky 25 s coup.sidewaysGaze does NOT freeze straight-ahead recovery
		val strap = OnlineTrackerPositionEstimator()
		val ah = AutoHeadingRecovery(strap)
		ah.setEnabledState(true)
		ah.setAppliedYawDegForTest(DoubleArray(9) { 3.0 })
		val bgRes = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			valid = true
			solveSeq = 1L
			rc = ah.currentRc
			mountEpoch = strap.currentMountEpoch
			tPubSec = 8.0
			tSolveSec = 10.0
			hasLeftArm = true
			hasRightArm = true
			for (k in 0 until 9) {
				psiBgDeg[k] = 15.0
				sigmaBgDeg[k] = 2.5
				obsState[k] = BackgroundReferenceEstimator.OBS_OBSERVED
				lsPub9x9[k * 9 + k] = 400.0
			}
			// Bug 1A setup: converged torso E0 (25.0 >= 12.0) and legs E2/E3 (60.0 >= 12.0), unconverged post-mount E5 (8.6 < 12.0)
			minEigBg[0] = 25.0
			minEigBg[2] = 60.0
			minEigBg[3] = 60.0
			minEigBg[5] = 8.6
			psiBgDeg[6] = -8.11
			obsState[6] = BackgroundReferenceEstimator.OBS_BRIDGED
		}
		ah.setCouplingForBgTest(
			svfBandOk = true,
			pausedPosture = false,
			svfNodeInfo9 = sni,
			uprightFrac = 1.0,
			seated = false,
			sidewaysGaze = false,
			liveSidewaysGaze = true,
		)
		val beforeLiveGaze = ah.getAppliedYawDegCopy()
		for (step in 0 until 100) {
			assertFalse(
				ah.stepBackgroundHeadingFusion(bgRes, nowSec = 10.0 + step * dtS, dtS = dtS),
				"Instantaneous liveSidewaysGazeActive must HOLD bg fusion even when coup.sidewaysGaze=false",
			)
		}
		val afterLiveGaze = ah.getAppliedYawDegCopy()
		for (k in 0 until 9) {
			assertEquals(beforeLiveGaze[k], afterLiveGaze[k], 0.0, "liveSidewaysGaze slot $k must bleed 0.000000 deg")
		}

		// Sticky 25 s coup.sidewaysGaze=true while liveSidewaysGaze=false must allow immediate straight-ahead fusion;
		// simultaneously verify Bug 1A blocks unconverged E5 (minEigBg=8.6 < 40.0) on R_SH(6) while anchoring L_TH(3).
		ah.setCouplingForBgTest(
			svfBandOk = true,
			pausedPosture = false,
			svfNodeInfo9 = sni,
			uprightFrac = 1.0,
			seated = false,
			sidewaysGaze = true,
			liveSidewaysGaze = false,
		)
		for (step in 0 until 300) {
			assertTrue(ah.stepBackgroundHeadingFusion(bgRes, nowSec = 12.0 + step * dtS, dtS = dtS))
		}
		val bgDeltaAfter1A = ah.getBgDeltaDegCopyForTest()
		assertTrue(bgDeltaAfter1A[3] > 2.0, "Converged E2 L_TH(3) must fuse when liveSidewaysGaze=false, got ${bgDeltaAfter1A[3]}")
		assertEquals(0.0, bgDeltaAfter1A[6], 0.0, "Unconverged E5 (minEig=8.6 < 40.0) must NOT anchor R_SH(6) transient")

		// Once E5 converges (minEig=116.3, psi6=-1.28), R_SH(6) anchors cleanly toward -1.28 deg
		bgRes.solveSeq = 2L
		bgRes.minEigBg[5] = 116.3
		bgRes.psiBgDeg[6] = -1.28
		bgRes.obsState[6] = BackgroundReferenceEstimator.OBS_OBSERVED
		for (step in 0 until 300) {
			assertTrue(ah.stepBackgroundHeadingFusion(bgRes, nowSec = 18.0 + step * dtS, dtS = dtS))
		}
		val bgDeltaConverged = ah.getBgDeltaDegCopyForTest()
		assertTrue(bgDeltaConverged[6] < -1.0, "Converged E5 R_SH(6) must fuse toward psi6=-1.28, got ${bgDeltaConverged[6]}")

		// Bug 3A + 3B: cold leg edge (minEigBg=16.6 < 40.0) must NOT fuse; cold torso edges (minEigBg=24.0 >= 16.0)
		// fuse cleanly (E0 blends with anatomical cold-prior floor wOnline=15.0; E1 fuses with wOnline=0.0)
		val coldStrap = OnlineTrackerPositionEstimator()
		val uLegBefore = DoubleArray(6)
		val uE0Before = DoubleArray(6)
		coldStrap.copyEdgeUForHeading(2, uLegBefore)
		coldStrap.copyEdgeUForHeading(0, uE0Before)
		val uTorsoTarget = doubleArrayOf(0.012, 0.028, -0.041, -0.008, -0.092, 0.019)
		val uE1Target = doubleArrayOf(0.005, 0.085, -0.048, -0.004, -0.185, 0.105)
		val bgStrapCold = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			valid = true
			solveSeq = 1L
			rc = 0
			mountEpoch = coldStrap.currentMountEpoch
			// E2 cold leg with minEig = 16.6 (< 40.0 SIGMA_MIN_THRESH) -> must be rejected
			for (i in 0 until 6) {
				gBg[2][i * 6 + i] = 16.6
				uBg[2][i] = uLegBefore[i] + 0.05
			}
			minEigBg[2] = 16.6
			slipCleanBg[2] = true
			// E0 cold torso with minEig = 24.0 (>= 16.0) -> precision-weighted with E0 cold-prior floor wOnline=15.0
			// E1 cold torso with minEig = 24.0 (>= 16.0) -> exact exp3 weight wOnline=0.0
			for (i in 0 until 6) {
				gBg[0][i * 6 + i] = 24.0
				uBg[0][i] = uTorsoTarget[i]
				rhsBg[0][i] = 24.0 * (uTorsoTarget[i] + 0.08) // unused on cold edges
				gBg[1][i * 6 + i] = 24.0
				uBg[1][i] = uE1Target[i]
				rhsBg[1][i] = 24.0 * (uE1Target[i] + 0.08)
			}
			hasRhsBg[0] = true
			minEigBg[0] = 24.0
			slipCleanBg[0] = true
			hasRhsBg[1] = true
			minEigBg[1] = 24.0
			slipCleanBg[1] = true
		}
		assertTrue(coldStrap.applyBackgroundStrapEstimate(bgStrapCold), "Cold torso E0/E1 (minEig=24 >= 16) must fuse")
		val uLegAfter = DoubleArray(6)
		val uTorsoAfter = DoubleArray(6)
		val uE1After = DoubleArray(6)
		coldStrap.copyEdgeUForHeading(2, uLegAfter)
		coldStrap.copyEdgeUForHeading(0, uTorsoAfter)
		coldStrap.copyEdgeUForHeading(1, uE1After)
		for (i in 0 until 6) {
			assertEquals(uLegBefore[i], uLegAfter[i], 1e-12, "Cold leg E2 (minEig=16.6 < 40.0) must NOT fuse prematurely")
			val expE0 = (15.0 * uE0Before[i] + 24.0 * uTorsoTarget[i]) / (15.0 + 24.0 + 1e-4)
			assertEquals(
				expE0,
				uTorsoAfter[i],
				2e-3,
				"Cold torso E0 must blend with anatomical cold-prior floor wOnline=15.0 (exp=$expE0, got=${uTorsoAfter[i]})",
			)
			assertEquals(
				uE1Target[i],
				uE1After[i],
				2e-3,
				"Cold torso E1 must track uBg[$i]=${uE1Target[i]} with exp3 weight, got ${uE1After[i]}",
			)
		}

		// Bug 4A: brief <0.4 s torso tilt inside 30 s upright standing must emit mountFisher == 0.0 (center-tick gated)
		val estMount = BackgroundReferenceEstimator(startBackgroundWorker = false)
		estMount.runMountingPass = true
		estMount.runArmFixB = false
		val qImu = DoubleArray(9 * 4)
		val aWorld = DoubleArray(9 * 3)
		val pHmd = DoubleArray(3)
		val qHmd = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
		val baseNs = 2_000_000_000L
		for (f in 0 until 1500) {
			val t = f * dtS
			val inBriefTilt = t in 15.0..15.30
			val tiltRad = if (inBriefTilt) 35.0 * DEG else 0.0
			val sx = sin(0.5 * tiltRad)
			val cx = cos(0.5 * tiltRad)
			pHmd[0] = 0.0
			pHmd[1] = if (inBriefTilt) 1.25 else 1.65
			pHmd[2] = 0.0
			for (k in 0 until 9) {
				if (k <= 2 && inBriefTilt) {
					qImu[k * 4 + 0] = -sx
					qImu[k * 4 + 1] = 0.0
					qImu[k * 4 + 2] = 0.0
					qImu[k * 4 + 3] = cx
				} else {
					qImu[k * 4 + 0] = 0.0
					qImu[k * 4 + 1] = 0.0
					qImu[k * 4 + 2] = 0.0
					qImu[k * 4 + 3] = 1.0
				}
			}
			estMount.ingestDirect(baseNs + (t * 1e9).toLong(), qImu, aWorld, pHmd, qHmd)
		}
		estMount.solveOnceForTest(paced = false)
		val mRes = estMount.getLatestResult()
		for (k in 0 until 7) {
			assertEquals(0.0, mRes.mountFisher[k], 0.0, "Brief 0.30 s tilt must emit 0.0 mountFisher on slot $k")
			assertEquals(0.0, mRes.mBgDeg[k], 0.0, "Brief 0.30 s tilt must emit 0.000 deg mBgDeg on slot $k")
		}
		estMount.releaseBuffers()
	}

	// =========================================================================
	// 12. Round 2 Surgical Regression Guards (Clusters 1-5)
	// =========================================================================

	@Test
	fun testRound2RegressionGuardsClusters1To5() {
		val dtS = 0.02
		val sni = DoubleArray(9) { 500.0 }
		val qId = Array(9) { Quaternion.IDENTITY }
		val pStand = Vector3(0f, 1.60f, 0f)
		val pLow = Vector3(0f, 1.05f, 0f)
		val qHmdZero = Quaternion.IDENTITY

		fun yawQuat(deg: Double): Quaternion {
			val half = 0.5 * deg * DEG
			return Quaternion(cos(half).toFloat(), 0f, sin(half).toFloat(), 0f)
		}

		fun pitchQuat(deg: Double): Quaternion {
			val half = 0.5 * deg * DEG
			return Quaternion(cos(half).toFloat(), sin(half).toFloat(), 0f, 0f)
		}

		// --- Cluster 1A: Frame-0 instantaneous posture HOLD (before ring25 trips!) ---
		val strap1 = OnlineTrackerPositionEstimator()
		val ah1 = AutoHeadingRecovery(strap1)
		ah1.setEnabledState(true)
		ah1.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = sni, uprightFrac = 1.0, seated = false)
		val bg1 = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			valid = true
			solveSeq = 1L
			rc = ah1.currentRc
			mountEpoch = strap1.currentMountEpoch
			tPubSec = 8.0
			tSolveSec = 10.0
			hasLeftArm = true
			hasRightArm = true
			for (k in 0 until 9) {
				psiBgDeg[k] = 15.0
				sigmaBgDeg[k] = 2.0
				obsState[k] = BackgroundReferenceEstimator.OBS_OBSERVED
				lsPub9x9[k * 9 + k] = 400.0
			}
		}
		// Feed ONE non-upright pose (rChY ~ cos(66 deg) = 0.40 < 0.78) while ring25/pausedPosture are still FALSE
		val qTilted = Array(9) { k -> if (k == IkDefaults.IMU_CHEST) pitchQuat(66.5) else Quaternion.IDENTITY }
		ah1.ingestDirect5HzAnd25Hz(
			qImu9 = qTilted,
			pHmd = pStand,
			qHmd = qHmdZero,
			pLHand = pStand,
			qLHand = Quaternion.IDENTITY,
			pRHand = pStand,
			qRHand = Quaternion.IDENTITY,
			push5Hz = false,
			push25Hz = false,
			dtS = dtS,
		)
		for (step in 0 until 75) {
			assertFalse(
				ah1.stepBackgroundHeadingFusion(bg1, nowSec = 10.0 + step * dtS, dtS = dtS),
				"Frame-0 tilted chest must HOLD bg fusion immediately before ring25 trips",
			)
		}
		val bgAfterTilt = ah1.getBgDeltaDegCopyForTest()
		for (k in 0 until 9) assertEquals(0.0, bgAfterTilt[k], 0.0, "Cluster 1A tilt slot $k must stay 0.000000 deg")

		// Also verify low HMD Y (1.05 m vs established yStand = 1.60 m) holds on frame 0
		val strap1Low = OnlineTrackerPositionEstimator()
		val ah1Low = AutoHeadingRecovery(strap1Low)
		ah1Low.setEnabledState(true)
		ah1Low.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = sni, uprightFrac = 1.0, seated = false)
		val bg1Low = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			copyFrom(bg1)
			rc = ah1Low.currentRc
			mountEpoch = strap1Low.currentMountEpoch
		}
		// Establish standing yStandM = 1.60 m on upright frames first, then drop HMD to 1.05 m
		for (k in 0 until 5) {
			ah1Low.ingestDirect5HzAnd25Hz(qId, pStand, qHmdZero, pStand, Quaternion.IDENTITY, pStand, Quaternion.IDENTITY, false, false, dtS)
		}
		ah1Low.ingestDirect5HzAnd25Hz(
			qImu9 = qId,
			pHmd = pLow,
			qHmd = qHmdZero,
			pLHand = pLow,
			qLHand = Quaternion.IDENTITY,
			pRHand = pLow,
			qRHand = Quaternion.IDENTITY,
			push5Hz = false,
			push25Hz = false,
			dtS = dtS,
		)
		for (step in 0 until 75) {
			assertFalse(
				ah1Low.stepBackgroundHeadingFusion(bg1Low, nowSec = 12.0 + step * dtS, dtS = dtS),
				"Frame-0 low HMD Y must HOLD bg fusion immediately",
			)
		}
		val bgAfterLow = ah1Low.getBgDeltaDegCopyForTest()
		for (k in 0 until 9) assertEquals(0.0, bgAfterLow[k], 0.0, "Cluster 1A low-HMD slot $k must stay 0.000000 deg")

		// --- Cluster 1B: 18 deg gaze threshold + 0.40 s hold-off + 0.5 deg/s net combined slew cap ---
		val strap1b = OnlineTrackerPositionEstimator()
		val ah1b = AutoHeadingRecovery(strap1b)
		ah1b.setEnabledState(true)
		ah1b.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = sni, uprightFrac = 1.0, seated = false)
		val bg1b = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			copyFrom(bg1)
			rc = ah1b.currentRc
			mountEpoch = strap1b.currentMountEpoch
			for (k in 0 until 9) psiBgDeg[k] = 10.0
		}
		// 20.0 deg true sideways gaze relative to bg-corrected chest (chRaw=0 + psiCh=+10 -> hmd=30 gives 20.0 deg > 18.0 deg) -> 0.000000 deg bg move
		val qHmdGaze20 = yawQuat(30.0)
		ah1b.ingestDirect5HzAnd25Hz(qId, pStand, qHmdGaze20, pStand, Quaternion.IDENTITY, pStand, Quaternion.IDENTITY, false, false, dtS)
		assertFalse(ah1b.stepBackgroundHeadingFusion(bg1b, nowSec = 10.0, dtS = dtS), "20 deg gaze must HOLD bg fusion")
		assertEquals(0.0, ah1b.getBgDeltaDegCopyForTest()[2], 0.0)
		// Drop gaze to 0.0 deg and step 0.20 s (< 0.40 s hold-off) -> MUST still HOLD at 0.000000 deg
		for (step in 0 until 10) {
			ah1b.ingestDirect5HzAnd25Hz(qId, pStand, qHmdZero, pStand, Quaternion.IDENTITY, pStand, Quaternion.IDENTITY, false, false, dtS)
			assertFalse(
				ah1b.stepBackgroundHeadingFusion(bg1b, nowSec = 10.02 + step * dtS, dtS = dtS),
				"Gaze hold-off must still block at t=${(step + 1) * dtS} s (< 0.40 s)",
			)
		}
		assertEquals(0.0, ah1b.getBgDeltaDegCopyForTest()[2], 0.0, "Hold-off window must have 0.000000 deg bg move")
		// Step past 0.40 s hold-off -> resumes cleanly!
		var resumed = false
		for (step in 0 until 25) {
			ah1b.ingestDirect5HzAnd25Hz(qId, pStand, qHmdZero, pStand, Quaternion.IDENTITY, pStand, Quaternion.IDENTITY, false, false, dtS)
			if (ah1b.stepBackgroundHeadingFusion(bg1b, nowSec = 10.22 + step * dtS, dtS = dtS)) {
				resumed = true
			}
		}
		assertTrue(resumed, "Fusion must resume cleanly after 0.40 s gaze hold-off expires")
		assertTrue(ah1b.getBgDeltaDegCopyForTest()[2] > 0.05, "CHEST bgDeltaDeg must advance after hold-off")

		// Combined net slew cap: onlineStep = +0.5 deg/s AND bgTarget = +10.0 deg simultaneously -> net <= 1.7501 deg/s (low-conf <= 0.5001 deg/s)
		val strapCap = OnlineTrackerPositionEstimator()
		val ahCap = AutoHeadingRecovery(strapCap)
		ahCap.setEnabledState(true)
		ahCap.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = sni, uprightFrac = 1.0, seated = false)
		ahCap.setTargetSafeDegForTest(DoubleArray(9) { 20.0 })
		val bgCap = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			copyFrom(bg1b)
			rc = ahCap.currentRc
			mountEpoch = strapCap.currentMountEpoch
		}
		var maxNetRateDegS = 0.0
		var prevApp2 = ahCap.getAppliedYawDeg(2)
		for (step in 0 until 50) {
			ahCap.stepMheDtForTest(dtS)
			assertTrue(ahCap.stepBackgroundHeadingFusion(bgCap, nowSec = 10.0 + step * dtS, dtS = dtS))
			val curApp2 = ahCap.getAppliedYawDeg(2)
			val rate = abs(curApp2 - prevApp2) / dtS
			if (rate > maxNetRateDegS) maxNetRateDegS = rate
			prevApp2 = curApp2
		}
		assertTrue(
			maxNetRateDegS <= 1.7501,
			"Combined online + bg net C^1 slew must NEVER exceed 1.75 deg/s ceiling (no online+bg stacking), got $maxNetRateDegS deg/s",
		)
		// Low-confidence BgRef (sigma >= 5.0 deg -> conf_k == 0.0): combined online + bg net slew stays <= 0.5001 deg/s
		val strapCapLo = OnlineTrackerPositionEstimator()
		val ahCapLo = AutoHeadingRecovery(strapCapLo)
		ahCapLo.setEnabledState(true)
		ahCapLo.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = sni, uprightFrac = 1.0, seated = false)
		ahCapLo.setTargetSafeDegForTest(DoubleArray(9) { 20.0 })
		val bgCapLo = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			copyFrom(bg1b)
			rc = ahCapLo.currentRc
			mountEpoch = strapCapLo.currentMountEpoch
			for (k in 0 until 9) sigmaBgDeg[k] = 6.0
		}
		var maxNetRateLoDegS = 0.0
		var prevAppLo2 = ahCapLo.getAppliedYawDeg(2)
		for (step in 0 until 50) {
			ahCapLo.stepMheDtForTest(dtS)
			assertTrue(ahCapLo.stepBackgroundHeadingFusion(bgCapLo, nowSec = 10.0 + step * dtS, dtS = dtS))
			val curApp2 = ahCapLo.getAppliedYawDeg(2)
			val rate = abs(curApp2 - prevAppLo2) / dtS
			if (rate > maxNetRateLoDegS) maxNetRateLoDegS = rate
			prevAppLo2 = curApp2
		}
		assertTrue(
			maxNetRateLoDegS <= 0.5001,
			"Combined online + low-conf bg net slew must stay <= 0.50 deg/s, got $maxNetRateLoDegS deg/s",
		)

		// --- Cluster 2: Default live bgMountFusionEnabled == false (0.000 deg pull), opt-in true works ---
		val mount2 = OnlineMountingEstimator()
		assertFalse(mount2.bgMountFusionEnabled, "OnlineMountingEstimator.bgMountFusionEnabled must default to false")
		val bgMountStrong = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			valid = true
			solveSeq = 1L
			rc = 0
			mountEpoch = mount2.currentMountEpoch
			for (k in 0 until 7) {
				mBgDeg[k] = 12.0
				mountFisher[k] = 50_000.0
			}
		}
		mount2.setBgActiveGateForTest(BooleanArray(7) { true }, pausedPosture = false, lyingProb = 0.0)
		assertFalse(mount2.applyBackgroundMountEstimate(bgMountStrong, 1.0, true))
		val mDef = FloatArray(7)
		mount2.copyOffsetsDeg(mDef)
		for (k in 0 until 7) assertEquals(0.0f, mDef[k], 0.0f, "Default bgMountFusionEnabled=false must leave mHat[$k] == 0.0")
		mount2.bgMountFusionEnabled = true
		assertTrue(mount2.applyBackgroundMountEstimate(bgMountStrong, 0.20, true))
		mount2.copyOffsetsDeg(mDef)
		assertTrue(mDef[2] > 0.10f, "Opt-in bgMountFusionEnabled=true must fuse cleanly, got ${mDef[2]}")

		// --- Cluster 3: Anatomical uNom + arm E6/E7 excluded + torso minEig >= 16.0 ---
		val bgEstNom = BackgroundReferenceEstimator(startBackgroundWorker = false)
		bgEstNom.setBoneOffsets(
			upperChestLen = 0.16,
			chestLen = 0.16,
			waistLen = 0.20,
			hipLen = 0.04,
			upperLegLen = 0.42,
			lowerLegLen = 0.50,
			upperArmLen = 0.26,
			hipsWidth = 0.26,
			shouldersWidth = 0.35,
		)
		val anatPriors = OnlineTrackerPositionEstimator.buildAnatColdPriors()
		val uNomEdge = DoubleArray(6)
		for (e in 0 until IkDefaults.TOTAL_EDGE_SLOTS) {
			bgEstNom.copyUNomForTest(e, uNomEdge)
			for (d in 0 until 6) {
				assertEquals(
					anatPriors[e][d],
					uNomEdge[d],
					1e-9,
					"BackgroundReferenceEstimator uNom[$e][$d] must match OnlineTrackerPositionEstimator.buildAnatColdPriors",
				)
			}
		}
		bgEstNom.copyUNomForTest(0, uNomEdge)
		assertEquals(-0.062, uNomEdge[4], 1e-9, "uNom[0] u_c.y must be -0.062")
		bgEstNom.copyUNomForTest(6, uNomEdge)
		assertEquals(0.130, uNomEdge[2], 1e-9, "uNom[6] u_p.z must be +0.130")

		val strap3 = OnlineTrackerPositionEstimator()
		val uArm6Before = DoubleArray(6)
		val uArm7Before = DoubleArray(6)
		val uE0Before3 = DoubleArray(6)
		strap3.copyEdgeUForHeading(6, uArm6Before)
		strap3.copyEdgeUForHeading(7, uArm7Before)
		strap3.copyEdgeUForHeading(0, uE0Before3)
		val bgRes3 = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			valid = true
			solveSeq = 1L
			rc = 0
			mountEpoch = strap3.currentMountEpoch
			for (e in intArrayOf(6, 7)) {
				for (d in 0 until 6) {
					gBg[e][d * 6 + d] = 200.0
					uBg[e][d] = 0.18
				}
				minEigBg[e] = 200.0
				slipCleanBg[e] = true
			}
			// E0 at minEig=14.0 (< 16.0) -> must be rejected
			for (d in 0 until 6) {
				gBg[0][d * 6 + d] = 14.0
				uBg[0][d] = uE0Before3[d] + 0.04
			}
			minEigBg[0] = 14.0
			slipCleanBg[0] = true
		}
		assertFalse(strap3.applyBackgroundStrapEstimate(bgRes3), "Arm E6/E7 (eig=200) and E0 (eig=14 < 16) must NOT update")
		val uArm6After = DoubleArray(6)
		val uArm7After = DoubleArray(6)
		val uE0After14 = DoubleArray(6)
		strap3.copyEdgeUForHeading(6, uArm6After)
		strap3.copyEdgeUForHeading(7, uArm7After)
		strap3.copyEdgeUForHeading(0, uE0After14)
		for (d in 0 until 6) {
			assertEquals(
				java.lang.Double.doubleToRawLongBits(uArm6Before[d]),
				java.lang.Double.doubleToRawLongBits(uArm6After[d]),
				"Arm E6 uHat/uHeadingArmHat must stay bit-exact unchanged",
			)
			assertEquals(
				java.lang.Double.doubleToRawLongBits(uArm7Before[d]),
				java.lang.Double.doubleToRawLongBits(uArm7After[d]),
				"Arm E7 uHat/uHeadingArmHat must stay bit-exact unchanged",
			)
			assertEquals(uE0Before3[d], uE0After14[d], 1e-12, "E0 at minEig=14.0 (< 16.0) must be rejected")
		}
		// Now bump E0 to minEig=25.0 (>= 16.0) -> E0 accepts cleanly while E6/E7 stay bit-exact
		bgRes3.solveSeq = 2L
		for (d in 0 until 6) bgRes3.gBg[0][d * 6 + d] = 25.0
		bgRes3.minEigBg[0] = 25.0
		assertTrue(strap3.applyBackgroundStrapEstimate(bgRes3), "E0 at minEig=25.0 (>= 16.0) must fuse")
		val uE0After25 = DoubleArray(6)
		strap3.copyEdgeUForHeading(0, uE0After25)
		strap3.copyEdgeUForHeading(6, uArm6After)
		assertTrue(abs(uE0After25[4] - uE0Before3[4]) > 0.005, "E0 at minEig=25.0 must fuse toward uBg")
		for (d in 0 until 6) {
			assertEquals(
				java.lang.Double.doubleToRawLongBits(uArm6Before[d]),
				java.lang.Double.doubleToRawLongBits(uArm6After[d]),
				"Arm E6 must remain bit-exact unchanged even when E0 updates",
			)
		}

		// --- Cluster 4A: Core 0..6 only + smooth [3.0, 12.0] torso/leg strap-confidence ramp + parent-child leg sync ---
		val strap4 = OnlineTrackerPositionEstimator()
		val ah4 = AutoHeadingRecovery(strap4)
		ah4.setEnabledState(true)
		ah4.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = sni, uprightFrac = 1.0, seated = false)
		val bg4 = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			valid = true
			solveSeq = 1L
			rc = ah4.currentRc
			mountEpoch = strap4.currentMountEpoch
			tPubSec = 8.0
			tSolveSec = 10.0
			hasLeftArm = true
			hasRightArm = true
			// E2=2.5 (<= BG_STRAP_ME_LO=3.0) blocks BOTH L_TH(3) and child L_SH(5) even though E4=50.0 >= 12.0!
			val eigs = doubleArrayOf(25.0, 25.0, 2.5, 20.0, 50.0, 20.0, 100.0, 100.0, 25.0)
			for (e in 0 until 9) minEigBg[e] = eigs[e]
			for (k in 0 until 9) {
				psiBgDeg[k] = 10.0
				sigmaBgDeg[k] = 2.5
				obsState[k] = BackgroundReferenceEstimator.OBS_OBSERVED
				lsPub9x9[k * 9 + k] = 400.0
			}
		}
		for (step in 0 until 150) {
			assertTrue(ah4.stepBackgroundHeadingFusion(bg4, nowSec = 10.0 + step * dtS, dtS = dtS))
		}
		val d4 = ah4.getBgDeltaDegCopyForTest()
		assertEquals(0.0, d4[IkDefaults.IMU_L_UA], 0.0, "Cluster 4A: L_UA(7) must remain 0.000000 deg")
		assertEquals(0.0, d4[IkDefaults.IMU_R_UA], 0.0, "Cluster 4A: R_UA(8) must remain 0.000000 deg")
		assertEquals(0.0, d4[IkDefaults.IMU_L_THIGH], 0.0, "Cluster 4A: L_TH(3) eig=2.5 <= BG_STRAP_ME_LO(3.0) must remain 0.000000 deg")
		assertEquals(0.0, d4[IkDefaults.IMU_L_SHIN], 0.0, "Cluster 4A: L_SH(5) with parent E2=2.5 <= 3.0 must remain 0.000000 deg")
		assertTrue(d4[IkDefaults.IMU_HIP] > 0.5 && d4[IkDefaults.IMU_WAIST] > 0.5 && d4[IkDefaults.IMU_CHEST] > 0.5)
		assertTrue(d4[IkDefaults.IMU_R_THIGH] > 0.5 && d4[IkDefaults.IMU_R_SHIN] > 0.5, "Matched torso/leg 12.0 gate must unlock R_TH/R_SH at eig=20")

		// Mid-ramp check: E2=8.0 in (3.0, 12.0) smoothly ramps L_TH(3) and parent-coupled L_SH(5) strictly between 0 and full eig>=12
		val strap4Mid = OnlineTrackerPositionEstimator()
		val ah4Mid = AutoHeadingRecovery(strap4Mid)
		try {
			ah4Mid.setEnabledState(true)
			ah4Mid.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = sni, uprightFrac = 1.0, seated = false)
			val bg4Mid = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
				copyFrom(bg4)
				rc = ah4Mid.currentRc
				mountEpoch = strap4Mid.currentMountEpoch
				minEigBg[2] = 8.0
			}
			for (step in 0 until 150) {
				assertTrue(ah4Mid.stepBackgroundHeadingFusion(bg4Mid, nowSec = 10.0 + step * dtS, dtS = dtS))
			}
			val d4Mid = ah4Mid.getBgDeltaDegCopyForTest()
			val t4Mid = ah4Mid.getBgDeltaTargetDegCopyForTest()
			assertTrue(
				d4Mid[IkDefaults.IMU_L_THIGH] > 0.1 && t4Mid[IkDefaults.IMU_L_THIGH] < t4Mid[IkDefaults.IMU_R_THIGH],
				"Cluster 4A: L_TH(3) at eig=8.0 must smoothly ramp between 0 and full eig>=12 (d=${d4Mid[IkDefaults.IMU_L_THIGH]}, tgt=${t4Mid[IkDefaults.IMU_L_THIGH]} vs ${t4Mid[IkDefaults.IMU_R_THIGH]})",
			)
			assertTrue(
				d4Mid[IkDefaults.IMU_L_SHIN] > 0.1 && t4Mid[IkDefaults.IMU_L_SHIN] < t4Mid[IkDefaults.IMU_R_SHIN],
				"Cluster 4A: L_SH(5) with parent E2=8.0 (min(E2,E4)=8.0) must smoothly ramp between 0 and full eig>=12 (d=${d4Mid[IkDefaults.IMU_L_SHIN]}, tgt=${t4Mid[IkDefaults.IMU_L_SHIN]} vs ${t4Mid[IkDefaults.IMU_R_SHIN]})",
			)
		} finally {
			ah4Mid.stopWorker()
		}

		// 095645-style zero-excitation straps [1, 1, ..., 1] -> CHEST(2) stays 0.000000 deg
		val strapZeroEx = OnlineTrackerPositionEstimator()
		val ahZeroEx = AutoHeadingRecovery(strapZeroEx)
		ahZeroEx.setEnabledState(true)
		ahZeroEx.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = sni, uprightFrac = 1.0, seated = false)
		val bgZeroEx = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			copyFrom(bg4)
			rc = ahZeroEx.currentRc
			mountEpoch = strapZeroEx.currentMountEpoch
			for (e in 0 until 9) minEigBg[e] = 1.0
		}
		for (step in 0 until 50) {
			assertFalse(ahZeroEx.stepBackgroundHeadingFusion(bgZeroEx, nowSec = 10.0 + step * dtS, dtS = dtS))
		}
		assertEquals(0.0, ahZeroEx.getBgDeltaDegCopyForTest()[IkDefaults.IMU_CHEST], 0.0, "Zero-excitation CHEST must stay 0.000000 deg")

		// --- Cluster 5: Combined target formula (no double-count / stale HOLD) + anti-zero-bleed guard ---
		val strap5 = OnlineTrackerPositionEstimator()
		val ah5 = AutoHeadingRecovery(strap5)
		ah5.setEnabledState(true)
		ah5.setAppliedYawDegForTest(DoubleArray(9) { -3.0 })
		ah5.setTargetSafeDegForTest(DoubleArray(9) { -3.0 })
		ah5.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = DoubleArray(9) { 50.0 }, uprightFrac = 1.0, seated = false)
		// Case 5A: bridged obsState=1 commanding ~0.01 deg while |applied| = 3.0 > 1.5 -> MUST HOLD at -3.0!
		val bg5Bridged = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			valid = true
			solveSeq = 1L
			rc = ah5.currentRc
			mountEpoch = strap5.currentMountEpoch
			tPubSec = 10.0
			tSolveSec = 10.0
			for (k in 0 until 7) {
				psiBgDeg[k] = 0.01
				sigmaBgDeg[k] = 6.0
				obsState[k] = BackgroundReferenceEstimator.OBS_BRIDGED
				lsPub9x9[k * 9 + k] = 5000.0
			}
		}
		assertTrue(ah5.stepBackgroundHeadingFusion(bg5Bridged, nowSec = 10.0, dtS = dtS))
		val tgt5A = ah5.getCombinedTargetYawDegCopy()[IkDefaults.IMU_CHEST]
		assertEquals(-3.0, tgt5A, 1e-6, "Cluster 5A: bridged obsState=1 must HOLD near -3.0 (never bleed < 0.05), got $tgt5A")

		// Case 5B: high-conf obsState=2, sigma=2.0 unwinding from -3.0 -> |target| >= 0.149 while |applied| > 1.5,
		// then finishes cleanly to ~0.01 once |applied| <= 1.5
		val bg5Obs = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			copyFrom(bg5Bridged)
			solveSeq = 2L
			for (k in 0 until 7) {
				obsState[k] = BackgroundReferenceEstimator.OBS_OBSERVED
				sigmaBgDeg[k] = 2.0
			}
		}
		var sawClampedWhileHigh = false
		for (step in 0 until 400) {
			assertTrue(ah5.stepBackgroundHeadingFusion(bg5Obs, nowSec = 10.0 + step * dtS, dtS = dtS))
			val appNow = ah5.getAppliedYawDeg(IkDefaults.IMU_CHEST)
			val tgtNow = ah5.getCombinedTargetYawDegCopy()[IkDefaults.IMU_CHEST]
			if (abs(appNow) > 1.55) {
				assertTrue(
					abs(tgtNow) >= 0.149,
					"Cluster 5B: while |app|=$appNow > 1.5, |tgt|=$tgtNow must stay >= 0.149",
				)
				sawClampedWhileHigh = true
			}
		}
		assertTrue(sawClampedWhileHigh, "Expected to observe clamped target while |applied| > 1.5")
		val finalApp5B = ah5.getAppliedYawDeg(IkDefaults.IMU_CHEST)
		val finalTgt5B = ah5.getCombinedTargetYawDegCopy()[IkDefaults.IMU_CHEST]
		assertTrue(abs(finalApp5B) < 0.25, "Cluster 5B: high-conf unwind must finish cleanly near 0, got app=$finalApp5B")
		assertTrue(abs(finalTgt5B - 0.01) < 0.10, "Cluster 5B: final target must finish cleanly near +0.01, got $finalTgt5B")

		// Case 5C: entering HOLD while bgDeltaTarget was +5.0 and bgDelta was ~+1.0 -> combined target reflects held tgtOn + bgDelta, never stale +5.0
		val strap5c = OnlineTrackerPositionEstimator()
		val ah5c = AutoHeadingRecovery(strap5c)
		ah5c.setEnabledState(true)
		ah5c.setAppliedYawDegForTest(DoubleArray(9) { 0.0 })
		ah5c.setTargetSafeDegForTest(DoubleArray(9) { 2.0 })
		ah5c.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = DoubleArray(9) { 0.0 }, uprightFrac = 1.0, seated = false)
		val bg5c = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			valid = true
			solveSeq = 1L
			rc = ah5c.currentRc
			mountEpoch = strap5c.currentMountEpoch
			tPubSec = 10.0
			tSolveSec = 10.0
			for (k in 0 until 7) {
				psiBgDeg[k] = 5.0
				sigmaBgDeg[k] = 2.0
				obsState[k] = BackgroundReferenceEstimator.OBS_OBSERVED
				lsPub9x9[k * 9 + k] = 5000.0
			}
		}
		// Step 2.0 s -> bgDelta reaches ~+1.0 deg while bgDeltaTarget is ~+5.0 deg
		for (step in 0 until 100) {
			assertTrue(ah5c.stepBackgroundHeadingFusion(bg5c, nowSec = 10.0 + step * dtS, dtS = dtS))
		}
		val bgHeld = ah5c.getBgDeltaDegCopyForTest()[IkDefaults.IMU_CHEST]
		assertTrue(bgHeld in 0.8..1.1, "Expected bgDelta ~+1.0 deg after 2.0 s, got $bgHeld")
		val activeCombTgt = ah5c.getCombinedTargetYawDegCopy()[IkDefaults.IMU_CHEST]
		// Active target uses onlineApplied (0.0) + bgDeltaTarget (~5.0), NOT double-counted targetSafe (2.0) + 5.0 = 7.0!
		assertTrue(activeCombTgt in 4.5..5.2, "Active combined target must NOT double-count online targetSafe, got $activeCombTgt")
		// Now enter HOLD -> same-sign conservation handoff avoids double-counting tgtOn (+2.0) + bgHeld (~+1.0) = +3.0:
		// combined target is +2.0 (NEVER stale 7.0 or 5.0 or double-counted 3.0), while opposite-sign tgtOn (-2.0) keeps -2.0 + bgHeld!
		ah5c.setCouplingForBgTest(svfBandOk = true, pausedPosture = true, svfNodeInfo9 = DoubleArray(9) { 0.0 }, uprightFrac = 0.0, seated = false)
		assertFalse(ah5c.stepBackgroundHeadingFusion(bg5c, nowSec = 12.0, dtS = dtS))
		val holdCombTgt = ah5c.getCombinedTargetYawDegCopy()[IkDefaults.IMU_CHEST]
		assertEquals(2.0, holdCombTgt, 1e-6, "HOLD combined target must hand off same-sign bgDelta without double-counting, got $holdCombTgt")
		ah5c.setTargetSafeDegForTest(DoubleArray(9) { -2.0 })
		val holdCombOpp = ah5c.getCombinedTargetYawDegCopy()[IkDefaults.IMU_CHEST]
		assertEquals(-2.0 + bgHeld, holdCombOpp, 1e-6, "HOLD opposite-sign combined target must equal tgtOn + held bgDelta, got $holdCombOpp")
	}

	@Test
	fun testRound3WiringFixes1To4() {
		val dtS = 0.02
		val sni = DoubleArray(9) { 500.0 }

		// --- Fix #1: OnlineMountingEstimator Cue C reads pre-bg onlineAppliedYawDeg (decoupled from bgDeltaDeg) ---
		val strap1 = OnlineTrackerPositionEstimator()
		val ah1 = AutoHeadingRecovery(strap1)
		ah1.setEnabledState(true)
		ah1.setAppliedYawDegForTest(DoubleArray(9) { 0.0 })
		ah1.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = sni, uprightFrac = 1.0, seated = false)
		val bg1 = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			valid = true
			solveSeq = 1L
			rc = ah1.currentRc
			mountEpoch = strap1.currentMountEpoch
			tPubSec = 8.0
			tSolveSec = 10.0
			hasLeftArm = true
			hasRightArm = true
			for (e in 0 until 9) minEigBg[e] = 50.0
			for (k in 0 until 7) {
				psiBgDeg[k] = 14.0
				sigmaBgDeg[k] = 2.0
				obsState[k] = BackgroundReferenceEstimator.OBS_OBSERVED
				lsPub9x9[k * 9 + k] = 400.0
			}
		}
		// Slew bgDeltaDeg to ~+10 deg while pure onlineAppliedYawDeg stays strictly 0.0
		for (step in 0 until 1200) {
			assertTrue(ah1.stepBackgroundHeadingFusion(bg1, nowSec = 10.0 + step * dtS, dtS = dtS))
		}
		assertTrue(
			ah1.getAppliedYawDeg(IkDefaults.IMU_CHEST) > 8.0,
			"Precondition: combined CHEST appliedYawDeg must include bgDelta (> 8 deg), got ${ah1.getAppliedYawDeg(IkDefaults.IMU_CHEST)}",
		)
		for (k in 0 until 7) {
			assertEquals(
				0.0,
				ah1.getOnlineAppliedYawDeg(k),
				0.0,
				"Fix #1: getOnlineAppliedYawDeg($k) must exclude bgDeltaDeg",
			)
		}
		// Walk straight ahead with zero real mounting error while bgDeltaDeg is ~+10 deg:
		// OnlineMountingEstimator Cue C MUST stay at 0.000 deg (zero closed-loop pull from bgDeltaDeg!)
		val mount1 = OnlineMountingEstimator()
		mount1.enabled = true
		val hmdPos = FloatArray(3)
		val hmdRot = floatArrayOf(0f, 0f, 0f, 1f) // xyzw identity
		val bodyRots = FloatArray(9 * 4)
		for (k in 0 until 9) bodyRots[k * 4 + 3] = 1f
		val bodyAccs = FloatArray(9 * 3)
		val bodyAges = FloatArray(9)
		val bodyValid = BooleanArray(9) { true }
		for (step in 0 until 600) {
			val t = step * dtS
			hmdPos[0] = 0f
			hmdPos[1] = 1.65f
			hmdPos[2] = (-0.85 * t).toFloat() // straight forward walking at 0.85 m/s along -Z
			mount1.ingestPreHeadingCoupled(
				nowSec = t,
				hmdPos = hmdPos,
				hmdRot = hmdRot,
				hmdValid = true,
				bodyRots9 = bodyRots,
				bodyAccs9 = bodyAccs,
				bodyAgesMs9 = bodyAges,
				bodyValid9 = bodyValid,
				is6T = false,
				autoHeading = ah1,
				disturbanceFilter = null,
				trackerPositionEstimator = strap1,
			)
		}
		val mountOut = FloatArray(7)
		mount1.copyOffsetsDeg(mountOut)
		for (k in 0 until 3) {
			assertEquals(
				0.0f,
				mountOut[k],
				1e-4f,
				"Fix #1: OnlineMountingEstimator torso slot $k must stay 0.000 deg despite large bgDeltaDeg, got ${mountOut[k]}",
			)
		}

		// --- Fix #2: Smooth [3.0, 12.0] torso/leg heading ramp + parent-child sync + conservative leg-strap bgScale ---
		val strap2 = OnlineTrackerPositionEstimator()
		val ah2 = AutoHeadingRecovery(strap2)
		ah2.setEnabledState(true)
		ah2.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = sni, uprightFrac = 1.0, seated = false)
		val bg2 = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			valid = true
			solveSeq = 1L
			rc = ah2.currentRc
			mountEpoch = strap2.currentMountEpoch
			tPubSec = 8.0
			tSolveSec = 10.0
			hasLeftArm = true
			hasRightArm = true
			// E0=18, E2=18, E4=18 (all >= 12 -> HIP/WAIST/CHEST/L_TH/L_SH unlock together!),
			// E3=18 (>= 12 -> R_TH unlocks), E5=3.0 (<= BG_STRAP_ME_LO=3.0 -> R_SH stays strictly blocked)
			val eigs = doubleArrayOf(18.0, 18.0, 18.0, 18.0, 18.0, AutoHeadingRecovery.BG_STRAP_ME_LO, 100.0, 100.0, 18.0)
			for (e in 0 until 9) minEigBg[e] = eigs[e]
			for (k in 0 until 7) {
				psiBgDeg[k] = 12.0
				sigmaBgDeg[k] = 2.0
				obsState[k] = BackgroundReferenceEstimator.OBS_OBSERVED
				lsPub9x9[k * 9 + k] = 400.0
			}
		}
		for (step in 0 until 150) {
			assertTrue(ah2.stepBackgroundHeadingFusion(bg2, nowSec = 10.0 + step * dtS, dtS = dtS))
		}
		val d2 = ah2.getBgDeltaDegCopyForTest()
		for (slot in intArrayOf(IkDefaults.IMU_HIP, IkDefaults.IMU_WAIST, IkDefaults.IMU_CHEST, IkDefaults.IMU_L_THIGH, IkDefaults.IMU_L_SHIN, IkDefaults.IMU_R_THIGH)) {
			assertTrue(d2[slot] > 0.5, "Fix #2: slot $slot must unlock synchronously at eig=18 >= 12, got ${d2[slot]}")
		}
		assertEquals(0.0, d2[IkDefaults.IMU_R_SHIN], 0.0, "Fix #2: R_SH with E5=3.0 <= BG_STRAP_ME_LO(3.0) must stay 0.000000 deg")

		// Mid-ramp check: E5=9.0 in (3.0, 12.0) smoothly ramps R_SH(6) strictly between 0 and full eig=18.0 (L_SH)
		val strap2Mid = OnlineTrackerPositionEstimator()
		val ah2Mid = AutoHeadingRecovery(strap2Mid)
		try {
			ah2Mid.setEnabledState(true)
			ah2Mid.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = sni, uprightFrac = 1.0, seated = false)
			val bg2Mid = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
				copyFrom(bg2)
				rc = ah2Mid.currentRc
				mountEpoch = strap2Mid.currentMountEpoch
				minEigBg[5] = 9.0
			}
			for (step in 0 until 150) {
				assertTrue(ah2Mid.stepBackgroundHeadingFusion(bg2Mid, nowSec = 10.0 + step * dtS, dtS = dtS))
			}
			val d2Mid = ah2Mid.getBgDeltaDegCopyForTest()
			val t2Mid = ah2Mid.getBgDeltaTargetDegCopyForTest()
			assertTrue(
				d2Mid[IkDefaults.IMU_R_SHIN] > 0.1 && t2Mid[IkDefaults.IMU_R_SHIN] < t2Mid[IkDefaults.IMU_L_SHIN],
				"Fix #2: R_SH with E5=9.0 must smoothly ramp between 0 and full eig>=12 (d=${d2Mid[IkDefaults.IMU_R_SHIN]}, tgt=${t2Mid[IkDefaults.IMU_R_SHIN]} vs ${t2Mid[IkDefaults.IMU_L_SHIN]})",
			)
		} finally {
			ah2Mid.stopWorker()
		}

		// Conservative leg-strap bgScale tempering: drive online strap2 E2 past GREEN (eigLv >= 40),
		// then feed high-count bg Gram (minEigBg=400 >> eigLv) shifted by +4 cm -> bgScale must cap pull <= 50%!
		val rig2 = SyntheticRig()
		val rAdj81 = DoubleArray(9 * 9)
		for (step in 0 until 1250) {
			val t = step * dtS
			rig2.sample(t, mode = 0, armMode = 0)
			for (k in 0 until 9) {
				val qOff = k * 4
				val qx = rig2.qImu[qOff + 0]
				val qy = rig2.qImu[qOff + 1]
				val qz = rig2.qImu[qOff + 2]
				val qw = rig2.qImu[qOff + 3]
				val mOff = k * 9
				rAdj81[mOff + 0] = 1.0 - 2.0 * (qy * qy + qz * qz)
				rAdj81[mOff + 1] = 2.0 * (qx * qy - qz * qw)
				rAdj81[mOff + 2] = 2.0 * (qx * qz + qy * qw)
				rAdj81[mOff + 3] = 2.0 * (qx * qy + qz * qw)
				rAdj81[mOff + 4] = 1.0 - 2.0 * (qx * qx + qz * qz)
				rAdj81[mOff + 5] = 2.0 * (qy * qz - qx * qw)
				rAdj81[mOff + 6] = 2.0 * (qx * qz - qy * qw)
				rAdj81[mOff + 7] = 2.0 * (qy * qz + qx * qw)
				rAdj81[mOff + 8] = 1.0 - 2.0 * (qx * qx + qy * qy)
			}
			strap2.stepDirect(dt = dtS, aWorld9x3 = rig2.aWorld, rAdj9x9 = rAdj81, pHmd3 = rig2.pHmd)
		}
		val eigOnlineE2 = strap2.getEdgeOnlineMinEigForTest(2)
		assertTrue(
			eigOnlineE2 >= OnlineTrackerPositionEstimator.SIGMA_MIN_THRESH,
			"Precondition: online leg edge E2 must reach GREEN (>= 40.0), got $eigOnlineE2",
		)
		val u2On = DoubleArray(6)
		strap2.copyEdgeUForHeading(2, u2On)
		val bgStrapHeavy = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			valid = true
			solveSeq = 10L
			rc = 0
			mountEpoch = strap2.currentMountEpoch
			val heavyEig = eigOnlineE2 * 8.0
			minEigBg[2] = heavyEig
			slipCleanBg[2] = true
			for (d in 0 until 6) {
				gBg[2][d * 6 + d] = heavyEig
				uBg[2][d] = u2On[d]
			}
			uBg[2][4] = u2On[4] + 0.04 // +4 cm axial perturbation with 8x online Gram weight
		}
		assertTrue(strap2.applyBackgroundStrapEstimate(bgStrapHeavy), "Tempered GREEN leg E2 must still fuse")
		val u2Fused = DoubleArray(6)
		strap2.copyEdgeUForHeading(2, u2Fused)
		val pullFrac = abs(u2Fused[4] - u2On[4]) / 0.04
		assertTrue(
			pullFrac in 0.28..0.36,
			"Fix #2: anisotropic maxDiag bgScale must cap heavy bg leg Gram to <= 33% blend with GREEN online E2, got pullFrac=$pullFrac",
		)

		// --- Fix #3: Default useCalDebias=true debiases post-reset static twist while preserving un-reset START rc=0 ---
		val est3 = BackgroundReferenceEstimator(startBackgroundWorker = false)
		est3.runMountingPass = false
		est3.runArmFixB = false
		assertTrue(est3.useCalDebias, "Fix #3: useCalDebias must default to true")
		val rig3 = SyntheticRig()
		// (3a) Un-reset START (rc=0) with pre-existing +18 deg drift on L_TH(3): must NOT be debiased away!
		rig3.psiDriftDeg[IkDefaults.IMU_L_THIGH] = 18.0
		feedSyntheticDuration(est3, rig3, tStartS = 0.0, durationS = 45.0, dtS = dtS, mode = 0)
		assertTrue(est3.solveOnceForTest(paced = false), "Fix #3a START rc=0 solve must succeed")
		val res3a = est3.getLatestResult()
		assertTrue(
			abs(res3a.psiBgDeg[IkDefaults.IMU_L_THIGH] - 18.0) < 3.0,
			"Fix #3a: un-reset START rc=0 L_TH pre-existing +18 deg drift must be preserved, got ${res3a.psiBgDeg[IkDefaults.IMU_L_THIGH]}",
		)
		// (3b) Yaw reset (rc=1, reset-anchored) with +16 deg constant static post-reset twist on L_TH(3):
		// cal_debias MUST lock and absorb the static twist so post-reset psiBgDeg[3] stays near 0 deg!
		est3.onYawReset()
		rig3.psiDriftDeg[IkDefaults.IMU_L_THIGH] = 16.0
		feedSyntheticDuration(est3, rig3, tStartS = 45.0, durationS = 50.0, dtS = dtS, mode = 0)
		assertTrue(est3.solveOnceForTest(paced = false), "Fix #3b post-yaw-reset solve must succeed")
		val res3b = est3.getLatestResult()
		assertTrue(
			abs(res3b.psiBgDeg[IkDefaults.IMU_L_THIGH]) < 2.5,
			"Fix #3b: post-reset stance gauge cal_debias must absorb +16 deg static twist near 0 deg, got ${res3b.psiBgDeg[IkDefaults.IMU_L_THIGH]}",
		)
		est3.releaseBuffers()

		// (3c) Un-locked post-reset segment (quiet standing -> calEdgeLocked == false) emits zero edge pull
		val est3Quiet = BackgroundReferenceEstimator(startBackgroundWorker = false)
		est3Quiet.runMountingPass = false
		est3Quiet.runArmFixB = false
		val rig3Quiet = SyntheticRig()
		feedSyntheticDuration(est3Quiet, rig3Quiet, tStartS = 0.0, durationS = 2.0, dtS = dtS, mode = 0)
		est3Quiet.onYawReset()
		rig3Quiet.psiDriftDeg[IkDefaults.IMU_L_THIGH] = 16.0
		feedSyntheticDuration(est3Quiet, rig3Quiet, tStartS = 2.0, durationS = 18.0, dtS = dtS, mode = 1) // quiet standing
		est3Quiet.solveOnceForTest(paced = false)
		val calYawQ = DoubleArray(9)
		val calLockedQ = BooleanArray(9)
		est3Quiet.copyCalEdgePriorForTest(calYawQ, calLockedQ)
		assertFalse(calLockedQ[2], "Fix #3c: quiet post-reset E2 must stay calEdgeLocked=false")
		assertTrue(
			abs(est3Quiet.getLatestResult().psiBgDeg[IkDefaults.IMU_L_THIGH]) < 1.0,
			"Fix #3c: unlocked post-reset E2 must not leak un-debiased +16 deg static mount, got ${est3Quiet.getLatestResult().psiBgDeg[IkDefaults.IMU_L_THIGH]}",
		)
		est3Quiet.releaseBuffers()

		// --- Fix #4: Retired POST_SIT_BURST bg-skip -> C^1 combined net slew cap + computeCombinedTargetLocked anti-zero-bleed + pre-bg gaze ---
		val strap4 = OnlineTrackerPositionEstimator()
		val ah4 = AutoHeadingRecovery(strap4)
		ah4.setEnabledState(true)
		ah4.setAppliedYawDegForTest(DoubleArray(9) { 0.0 })
		ah4.setTargetSafeDegForTest(DoubleArray(9) { 20.0 })
		ah4.setPostSitBurstForTest(BooleanArray(9) { true })
		ah4.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = sni, uprightFrac = 1.0, seated = false)
		val bg4 = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			valid = true
			solveSeq = 1L
			rc = ah4.currentRc
			mountEpoch = strap4.currentMountEpoch
			tPubSec = 8.0
			tSolveSec = 10.0
			for (e in 0 until 9) minEigBg[e] = 50.0
			for (k in 0 until 7) {
				psiBgDeg[k] = 15.0
				sigmaBgDeg[k] = 2.0
				obsState[k] = BackgroundReferenceEstimator.OBS_OBSERVED
				lsPub9x9[k * 9 + k] = 400.0
			}
		}
		var maxCombRate4 = 0.0
		var prevApp4 = ah4.getAppliedYawDegCopy()
		for (step in 0 until 50) {
			ah4.stepMheDtForTest(dtS)
			assertTrue(ah4.stepBackgroundHeadingFusion(bg4, nowSec = 10.0 + step * dtS, dtS = dtS))
			val curApp4 = ah4.getAppliedYawDegCopy()
			for (k in 0 until 7) {
				val r = abs(curApp4[k] - prevApp4[k]) / dtS
				if (r > maxCombRate4) maxCombRate4 = r
			}
			prevApp4 = curApp4
		}
		assertTrue(
			maxCombRate4 <= 1.7501,
			"Fix #4a: combined online + bg net slew under C^1 slew must stay <= 1.75 deg/s (zero stacking), got $maxCombRate4 deg/s",
		)
		val bgDuringBurst = ah4.getBgDeltaDegCopyForTest()
		for (k in 0 until 7) {
			assertTrue(
				bgDuringBurst[k].isFinite() && bgDuringBurst[k] in 0.0..1.76,
				"Fix #4a: C^1 bgDeltaDeg[$k] must remain bounded within net slew budget over 1.0 s, got ${bgDuringBurst[k]}",
			)
		}

		// Fix #4b: computeCombinedTargetLocked blocks opposite-sign tgtOn + bg zero-bleed cancellation when |curApp| > 1.5
		val strap4b = OnlineTrackerPositionEstimator()
		val ah4b = AutoHeadingRecovery(strap4b)
		ah4b.setEnabledState(true)
		ah4b.setAppliedYawDegForTest(DoubleArray(9) { 2.0 })
		ah4b.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = DoubleArray(9) { 0.0 }, uprightFrac = 1.0, seated = false)
		val bg4b = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			valid = true
			solveSeq = 1L
			rc = ah4b.currentRc
			mountEpoch = strap4b.currentMountEpoch
			tPubSec = 10.0
			tSolveSec = 10.0
			for (e in 0 until 9) minEigBg[e] = 50.0
			for (k in 0 until 7) {
				psiBgDeg[k] = 4.0
				sigmaBgDeg[k] = 2.0
				obsState[k] = BackgroundReferenceEstimator.OBS_OBSERVED
				lsPub9x9[k * 9 + k] = 5000.0
			}
		}
		// Slew bgDeltaDeg to ~+1.0 deg so curApp = +2.0 + (+1.0) = +3.0 deg > 1.5
		for (step in 0 until 100) {
			assertTrue(ah4b.stepBackgroundHeadingFusion(bg4b, nowSec = 10.0 + step * dtS, dtS = dtS))
		}
		val bgPos = ah4b.getBgDeltaDegCopyForTest()[IkDefaults.IMU_CHEST]
		assertTrue(bgPos in 0.7..1.2, "Precondition: expected bgDelta ~+1.0 deg, got $bgPos")
		// Enter HOLD and set online targetSafeDeg = -bgPos (opposite-sign deltaOn ~ -3.0 vs bgPos ~ +1.0)
		// so raw tgtOn + bgDelta cancels to 0.000 deg -> anti-zero-bleed guard must clamp to +0.15 deg!
		ah4b.setCouplingForBgTest(svfBandOk = true, pausedPosture = true, svfNodeInfo9 = DoubleArray(9) { 0.0 }, uprightFrac = 0.0, seated = false)
		assertFalse(ah4b.stepBackgroundHeadingFusion(bg4b, nowSec = 12.0, dtS = dtS))
		ah4b.setTargetSafeDegForTest(DoubleArray(9) { -bgPos })
		val combCancelled = ah4b.getCombinedTargetYawDegCopy()[IkDefaults.IMU_CHEST]
		assertEquals(
			0.15,
			combCancelled,
			1e-6,
			"Fix #4b: opposite-sign tgtOn + bg cancellation while |curApp| > 1.5 must clamp to +0.15 deg (no zero-bleed), got $combCancelled",
		)
		// With bg cleared (bgDelta == 0 && !bgFusionActive), tgtOn = 0.0 must pass through bit-exact untouched!
		ah4b.clearBackgroundDelta()
		ah4b.setTargetSafeDegForTest(DoubleArray(9) { 0.0 })
		assertEquals(
			0.0,
			ah4b.getCombinedTargetYawDegCopy()[IkDefaults.IMU_CHEST],
			0.0,
			"Fix #4b: when bgDelta == 0 and inactive, combined target must pass through bit-exact 0.0",
		)

		// Fix #4c: Pre-bg onlineAppliedYawDeg[CHEST] is unaffected by +30 deg bgDeltaDeg in hasSidewaysGazeInWindow
		val qStraight = FloatArray(10 * IkDefaults.NUM_IMUS * 4) // 10 frames x 9 IMUs x xyzw = identity
		val vStraight = FloatArray(10 * 21) // 10 frames x 21 floats (HMD xyzw at +3..+6)
		for (f in 0 until 10) {
			for (j in 0 until IkDefaults.NUM_IMUS) qStraight[(f * IkDefaults.NUM_IMUS + j) * 4 + 3] = 1f
			vStraight[f * 21 + 6] = 1f // HMD qw = 1
		}
		// Pre-bg onlineAppliedYawDeg[CHEST] = 0.0 -> NOT sideways gaze (even if bgDeltaDeg[CHEST] were +30 deg!)
		assertFalse(
			ah1.hasSidewaysGazeInWindow(qStraight, vStraight, 10, ah1.getOnlineAppliedYawDeg(IkDefaults.IMU_CHEST)),
			"Fix #4c: pre-bg onlineAppliedYawDeg[CHEST]=0.0 must NOT trigger sideways gaze",
		)
		// Sanity: if post-bg +30 deg were mistakenly passed, hasSidewaysGazeInWindow WOULD falsely trip!
		assertTrue(
			ah1.hasSidewaysGazeInWindow(qStraight, vStraight, 10, 30.0),
			"Fix #4c sanity: +30 deg chest shift DOES trigger hasSidewaysGazeInWindow (proving why pre-bg is required)",
		)
	}

	@Test
	fun testRound3PolishFixesHandoffGazeSitAndAnisoLegScale() {
		val dtS = 0.02
		val sni = DoubleArray(9) { 500.0 }
		fun pitchQuat(deg: Double): Quaternion {
			val half = 0.5 * deg * PI / 180.0
			return Quaternion(cos(half).toFloat(), sin(half).toFloat(), 0f, 0f)
		}

		// --- Polish 2A: Same-sign onlineApplied <-> bgDelta conservation handoff (075537 gaze & 065729 burst) ---
		val strapA = OnlineTrackerPositionEstimator()
		val ahA = AutoHeadingRecovery(strapA)
		ahA.setEnabledState(true)
		ahA.setAppliedYawDegForTest(DoubleArray(9) { 0.0 })
		ahA.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = DoubleArray(9) { 0.0 }, uprightFrac = 1.0, seated = false)
		val bgA = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			valid = true
			solveSeq = 1L
			rc = ahA.currentRc
			mountEpoch = strapA.currentMountEpoch
			tPubSec = 10.0
			tSolveSec = 10.0
			for (e in 0 until 9) minEigBg[e] = 50.0
			for (k in 0 until 7) {
				psiBgDeg[k] = -8.0
				sigmaBgDeg[k] = 2.0
				obsState[k] = BackgroundReferenceEstimator.OBS_OBSERVED
				lsPub9x9[k * 9 + k] = 5000.0
			}
		}
		// Slew bgDeltaDeg[R_SH] to ~ -6.0 deg while onlineAppliedYawDeg stays 0.0
		var stepCountA = 0
		for (step in 0 until 600) {
			assertTrue(ahA.stepBackgroundHeadingFusion(bgA, nowSec = 10.0 + step * dtS, dtS = dtS))
			stepCountA = step + 1
			if (ahA.getBgDeltaDegCopyForTest()[IkDefaults.IMU_R_SHIN] <= -6.0) break
		}
		val bgBeforeGaze = ahA.getBgDeltaDegCopyForTest()[IkDefaults.IMU_R_SHIN]
		assertTrue(bgBeforeGaze in -6.5..-5.5, "Precondition: expected bgDelta ~-6.0 deg, got $bgBeforeGaze")
		// Enter sideways gaze -> bgFusion pauses while online target wakes up at -6.5 deg (075537 R_SH scenario)
		ahA.setCouplingForBgTest(
			svfBandOk = true,
			pausedPosture = false,
			svfNodeInfo9 = DoubleArray(9) { 0.0 },
			uprightFrac = 1.0,
			seated = false,
			liveSidewaysGaze = true,
		)
		assertFalse(ahA.stepBackgroundHeadingFusion(bgA, nowSec = 10.0 + stepCountA * dtS, dtS = dtS))
		ahA.setTargetSafeDegForTest(DoubleArray(9) { -6.5 })
		val combGaze = ahA.getCombinedTargetYawDegCopy()[IkDefaults.IMU_R_SHIN]
		assertEquals(
			-6.5,
			combGaze,
			1e-6,
			"Polish 2A: combined target during gaze must be -6.5 (zero double-counting of tgtOn + bgDelta), got $combGaze",
		)
		// Step online MHE for 8.0 s (~4.0 deg catch-up, strictly inside |bgBeforeGaze|):
		// onlineApplied moves 0 -> ~-4.0, bgDelta hands off identically so appliedYawDeg stays CONSTANT at bgBeforeGaze!
		val appBeforeGaze = ahA.getAppliedYawDeg(IkDefaults.IMU_R_SHIN)
		for (step in 0 until 400) {
			ahA.stepMheDtForTest(dtS)
		}
		val appAfterCatchup = ahA.getAppliedYawDeg(IkDefaults.IMU_R_SHIN)
		val onAfterCatchup = ahA.getOnlineAppliedYawDeg(IkDefaults.IMU_R_SHIN)
		val bgAfterCatchup = ahA.getBgDeltaDegCopyForTest()[IkDefaults.IMU_R_SHIN]
		assertTrue(onAfterCatchup < -3.5, "onlineApplied must still catch up independently, got $onAfterCatchup")
		assertEquals(
			appBeforeGaze,
			appAfterCatchup,
			1e-6,
			"Polish 2A: appliedYawDeg must remain conserved (0.000 deg false pull) during same-sign handoff, before=$appBeforeGaze after=$appAfterCatchup",
		)
		assertEquals(
			bgBeforeGaze - onAfterCatchup,
			bgAfterCatchup,
			1e-6,
			"Polish 2A: bgDeltaDeg must shrink monotonically by exact online catch-up",
		)
		// Also verify smaller same-sign target (tgtOn = -4.5 while on = ~-4.0 and bg = ~-2.0) holds combined target at bgBeforeGaze!
		ahA.setTargetSafeDegForTest(DoubleArray(9) { -4.5 })
		assertEquals(
			appBeforeGaze,
			ahA.getCombinedTargetYawDegCopy()[IkDefaults.IMU_R_SHIN],
			1e-6,
			"Polish 2A: smaller same-sign tgtOn must preserve existing bgBeforeGaze without overshoot",
		)
		// Verify active bgFusion reports precision-weighted BgRef target without online+bg double-counting even when postSitBurst is set
		ahA.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = DoubleArray(9) { 0.0 }, uprightFrac = 1.0, seated = false, liveSidewaysGaze = false)
		assertTrue(ahA.stepBackgroundHeadingFusion(bgA, nowSec = 30.0, dtS = dtS))
		ahA.setPostSitBurstForTest(BooleanArray(9) { true })
		ahA.setTargetSafeDegForTest(DoubleArray(9) { -5.0 })
		val combActiveBg = ahA.getCombinedTargetYawDegCopy()[IkDefaults.IMU_R_SHIN]
		assertTrue(
			combActiveBg in -8.05..-7.0,
			"Polish 2A: active bgFusion must report precision-weighted BgRef target (~-8.0 deg, no double-counting), got $combActiveBg",
		)
		// Verify bgDelta == 0 path stays exact (bit-exact online MHE slew)
		val strapZero = OnlineTrackerPositionEstimator()
		val ahZero = AutoHeadingRecovery(strapZero)
		ahZero.setEnabledState(true)
		ahZero.setAppliedYawDegForTest(DoubleArray(9) { 0.0 })
		ahZero.setTargetSafeDegForTest(DoubleArray(9) { 10.0 })
		ahZero.stepMheDtForTest(0.10)
		assertEquals(0.05, ahZero.getAppliedYawDeg(IkDefaults.IMU_CHEST), 1e-9, "bgDelta==0 must slew at exact 0.5 deg/s")
		assertEquals(0.05, ahZero.getOnlineAppliedYawDeg(IkDefaults.IMU_CHEST), 1e-9)

		// --- Polish 2B: POST_SIT_BURST (1.5 deg/s) gated off during liveSidewaysGazeActive (230708) ---
		val strapB = OnlineTrackerPositionEstimator()
		val ahB = AutoHeadingRecovery(strapB)
		ahB.setEnabledState(true)
		ahB.setAppliedYawDegForTest(DoubleArray(9) { 0.0 })
		ahB.setTargetSafeDegForTest(DoubleArray(9) { 20.0 })
		ahB.setPostSitBurstForTest(BooleanArray(9) { true })
		ahB.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = sni, uprightFrac = 1.0, seated = false, liveSidewaysGaze = true)
		ahB.stepMheDtForTest(0.10)
		val stepDuringGaze = ahB.getAppliedYawDeg(IkDefaults.IMU_L_THIGH)
		assertEquals(
			AutoHeadingRecovery.MAX_SLEW_DEG_PER_S * 0.10,
			stepDuringGaze,
			1e-6,
			"Polish 2B: POST_SIT_BURST must drop to 0.5 deg/s during sideways gaze, got ${stepDuringGaze / 0.10} deg/s",
		)
		ahB.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = sni, uprightFrac = 1.0, seated = false, liveSidewaysGaze = false)
		val beforeResume = ahB.getAppliedYawDeg(IkDefaults.IMU_L_THIGH)
		ahB.stepMheDtForTest(0.10)
		val stepAfterGaze = ahB.getAppliedYawDeg(IkDefaults.IMU_L_THIGH) - beforeResume
		assertEquals(
			AutoHeadingRecovery.POST_SIT_BURST_SLEW_DEG_PER_S * 0.10,
			stepAfterGaze,
			1e-6,
			"Polish 2B: POST_SIT_BURST must resume 1.5 deg/s once sideways gaze clears, got ${stepAfterGaze / 0.10} deg/s",
		)

		// --- Polish 2C: bodyNonUprightAccumS >= 0.15 freezes stepMheDt immediately on sit-down onset (072652) ---
		val strapC = OnlineTrackerPositionEstimator()
		val ahC = AutoHeadingRecovery(strapC)
		ahC.setEnabledState(true)
		ahC.setAppliedYawDegForTest(DoubleArray(9) { -18.0 })
		ahC.setTargetSafeDegForTest(DoubleArray(9) { 0.0 })
		ahC.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = sni, uprightFrac = 1.0, seated = false)
		val qUpright = Array(9) { Quaternion.IDENTITY }
		val qSeated = Array(9) { k ->
			if (k == IkDefaults.IMU_L_THIGH || k == IkDefaults.IMU_R_THIGH) pitchQuat(80.0) else Quaternion.IDENTITY
		}
		val pStand = Vector3(0f, 1.60f, 0f)
		// Feed 8 ticks (0.16 s >= 0.15 s) of seated thigh tilt -> bodyNonUprightAccumS crosses 0.15 s
		for (step in 0 until 8) {
			ahC.ingestDirect5HzAnd25Hz(qSeated, pStand, Quaternion.IDENTITY, pStand, Quaternion.IDENTITY, pStand, Quaternion.IDENTITY, false, false, dtS)
		}
		val yawAfterFreeze = ahC.getAppliedYawDeg(IkDefaults.IMU_R_THIGH)
		// Next 40 ticks (0.80 s) still sitting before ring25 PAUSED_POSTURE -> MUST remain 0.000000 deg frozen!
		for (step in 0 until 40) {
			ahC.ingestDirect5HzAnd25Hz(qSeated, pStand, Quaternion.IDENTITY, pStand, Quaternion.IDENTITY, pStand, Quaternion.IDENTITY, false, false, dtS)
		}
		val yawStillSeated = ahC.getAppliedYawDeg(IkDefaults.IMU_R_THIGH)
		assertEquals(
			yawAfterFreeze,
			yawStillSeated,
			0.0,
			"Polish 2C: stepMheDt must stay 0.000000 deg frozen once bodyNonUprightAccumS >= 0.15 s",
		)
		// Stand back up -> bodyNonUprightAccumS resets to 0.0 immediately and slew resumes on first upright tick!
		ahC.ingestDirect5HzAnd25Hz(qUpright, pStand, Quaternion.IDENTITY, pStand, Quaternion.IDENTITY, pStand, Quaternion.IDENTITY, false, false, dtS)
		val yawResumed = ahC.getAppliedYawDeg(IkDefaults.IMU_R_THIGH)
		assertTrue(
			abs(yawResumed - yawStillSeated) > 0.005,
			"Polish 2C: standing upright must immediately resume MHE slew, delta=${yawResumed - yawStillSeated}",
		)

		// --- Polish #3: Anisotropic maxDiag cap on already-GREEN leg edges vs full bgScale=1.0 on cold leg edges ---
		val strapAniso = OnlineTrackerPositionEstimator()
		val rigAniso = SyntheticRig()
		val rAdj81 = DoubleArray(9 * 9)
		for (step in 0 until 1250) {
			val t = step * dtS
			rigAniso.sample(t, mode = 0, armMode = 0)
			for (k in 0 until 9) {
				val qOff = k * 4
				val qx = rigAniso.qImu[qOff + 0]
				val qy = rigAniso.qImu[qOff + 1]
				val qz = rigAniso.qImu[qOff + 2]
				val qw = rigAniso.qImu[qOff + 3]
				val mOff = k * 9
				rAdj81[mOff + 0] = 1.0 - 2.0 * (qy * qy + qz * qz)
				rAdj81[mOff + 1] = 2.0 * (qx * qy - qz * qw)
				rAdj81[mOff + 2] = 2.0 * (qx * qz + qy * qw)
				rAdj81[mOff + 3] = 2.0 * (qx * qy + qz * qw)
				rAdj81[mOff + 4] = 1.0 - 2.0 * (qx * qx + qz * qz)
				rAdj81[mOff + 5] = 2.0 * (qy * qz - qx * qw)
				rAdj81[mOff + 6] = 2.0 * (qx * qz - qy * qw)
				rAdj81[mOff + 7] = 2.0 * (qy * qz + qx * qw)
				rAdj81[mOff + 8] = 1.0 - 2.0 * (qx * qx + qy * qy)
			}
			strapAniso.stepDirect(dt = dtS, aWorld9x3 = rigAniso.aWorld, rAdj9x9 = rAdj81, pHmd3 = rigAniso.pHmd)
		}
		val eigOnE2 = strapAniso.getEdgeOnlineMinEigForTest(2)
		assertTrue(eigOnE2 >= OnlineTrackerPositionEstimator.SIGMA_MIN_THRESH, "Precondition: E2 must be GREEN (>= 40), got $eigOnE2")
		val uOnE2 = DoubleArray(6)
		strapAniso.copyEdgeUForHeading(2, uOnE2)
		val bgAniso = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			valid = true
			solveSeq = 1L
			rc = 0
			mountEpoch = strapAniso.currentMountEpoch
			val weakEig = eigOnE2 * 1.2
			val stiffAxialY = weakEig * 20.0 // realistic 20x axial-Y Gram anisotropy
			minEigBg[2] = weakEig
			slipCleanBg[2] = true
			for (d in 0 until 6) {
				gBg[2][d * 6 + d] = if (d == 1 || d == 4) stiffAxialY else weakEig
				uBg[2][d] = uOnE2[d]
			}
			uBg[2][4] = uOnE2[4] + 0.04 // +4 cm axial Y shift
		}
		assertTrue(strapAniso.applyBackgroundStrapEstimate(bgAniso), "Anisotropic GREEN leg E2 must fuse cleanly")
		val uFusedE2 = DoubleArray(6)
		strapAniso.copyEdgeUForHeading(2, uFusedE2)
		val anisoPullFrac = abs(uFusedE2[4] - uOnE2[4]) / 0.04
		assertTrue(
			anisoPullFrac <= 0.34,
			"Polish #3: 20x anisotropic axial-Y gBg on GREEN leg E2 must be capped <= 33.3% (not ~95%), got pullFrac=$anisoPullFrac",
		)
		// Cold leg edge (eigLv = 0 < 40) keeps full bgScale = 1.0 so cold convergence stays fast!
		val strapCold = OnlineTrackerPositionEstimator()
		val uColdBefore = DoubleArray(6)
		strapCold.copyEdgeUForHeading(2, uColdBefore)
		val bgCold = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			valid = true
			solveSeq = 1L
			rc = 0
			mountEpoch = strapCold.currentMountEpoch
			minEigBg[2] = 40.0
			slipCleanBg[2] = true
			for (d in 0 until 6) {
				gBg[2][d * 6 + d] = if (d == 1 || d == 4) 800.0 else 40.0
				uBg[2][d] = uColdBefore[d]
			}
			uBg[2][4] = uColdBefore[4] + 0.04
		}
		assertTrue(strapCold.applyBackgroundStrapEstimate(bgCold), "Cold leg E2 must fuse with full bgScale=1.0")
		val uColdAfter = DoubleArray(6)
		strapCold.copyEdgeUForHeading(2, uColdAfter)
		val coldPullFrac = abs(uColdAfter[4] - uColdBefore[4]) / 0.04
		assertTrue(
			coldPullFrac > 0.90,
			"Polish #3: cold leg E2 (eigLv < 40) must retain full bgScale=1.0 fast convergence (> 90%), got pullFrac=$coldPullFrac",
		)
	}

	// =========================================================================
	// 12. PR-1..5 Blocking Review Fix Regression Tests
	// =========================================================================

	private fun makeTestSkeletonForBg(positions: List<TrackerPosition>): Pair<HumanSkeleton, Map<TrackerPosition, Tracker>> {
		val offsets = mapOf(
			SkeletonConfigOffsets.HEAD to 0.10f,
			SkeletonConfigOffsets.NECK to 0.10f,
			SkeletonConfigOffsets.UPPER_CHEST to 0.16f,
			SkeletonConfigOffsets.CHEST to 0.16f,
			SkeletonConfigOffsets.WAIST to 0.14f,
			SkeletonConfigOffsets.HIP to 0.04f,
			SkeletonConfigOffsets.UPPER_LEG to 0.42f,
			SkeletonConfigOffsets.LOWER_LEG to 0.46f,
			SkeletonConfigOffsets.UPPER_ARM to 0.26f,
			SkeletonConfigOffsets.LOWER_ARM to 0.25f,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.26f,
			SkeletonConfigOffsets.SHOULDERS_WIDTH to 0.35f,
		)
		val map = LinkedHashMap<TrackerPosition, Tracker>()
		val list = ArrayList<Tracker>(positions.size)
		positions.forEachIndexed { idx, pos ->
			val isHmd = (pos == TrackerPosition.HEAD)
			val t = Tracker(
				device = null,
				id = idx,
				name = "bg_$pos",
				displayName = "Bg $pos",
				trackerPosition = pos,
				hasPosition = isHmd,
				hasRotation = true,
				hasAcceleration = !isHmd,
				isHmd = isHmd,
				isComputed = false,
				allowReset = false,
				allowMounting = false,
				trackRotDirection = false,
			).apply {
				status = TrackerStatus.OK
				setRotation(Quaternion.IDENTITY)
				if (isHmd) position = Vector3(0f, 1.62f, 0f)
			}
			map[pos] = t
			list.add(t)
		}
		val hpm = HumanPoseManager(list, offsets)
		return hpm.skeleton to map
	}

	private fun readPrivateField(target: Any, name: String): Any? {
		val f = target.javaClass.getDeclaredField(name)
		f.isAccessible = true
		return f.get(target)
	}

	@Test
	fun testPr1ConcurrentResetDisablePreventsStalePriorCommitAndReplayCorruption() {
		// (a) Concurrent onFullReset() right before atomic prior commit must abort commit & leave zero stale priors
		run {
			val est = BackgroundReferenceEstimator(startBackgroundWorker = false)
			est.runMountingPass = true
			est.runArmFixB = false
			est.warmStartEnabled = true
			est.useCalDebias = true
			val rig = SyntheticRig()
			rig.psiDriftDeg[1] = 11.0
			rig.psiDriftDeg[3] = -9.0
			rig.mountDeg[0] = 6.0
			rig.mountDeg[2] = -7.0
			feedSyntheticDuration(est, rig, tStartS = 0.0, durationS = 2.0, dtS = 0.02, mode = 0)
			est.onFullReset()
			feedSyntheticDuration(est, rig, tStartS = 2.0, durationS = 305.0, dtS = 0.02, mode = 0)

			est.onBeforePriorCommitForTest = { est.onFullReset() }
			assertFalse(est.solveOnceForTest(paced = false), "PR-1a: onFullReset before commit must abort solve")
			est.onBeforePriorCommitForTest = null

			assertFalse(est.getLatestResult().valid, "PR-1a: stale result must not publish after onFullReset")
			assertTrue(est.getLastDiagSummary().abortedByEpoch, "PR-1a: DiagSummary must flag abortedByEpoch")
			val mu9 = DoubleArray(9)
			val l81 = DoubleArray(81)
			val g36 = DoubleArray(36)
			val rhs6 = DoubleArray(6)
			val c7 = DoubleArray(7)
			val s7 = DoubleArray(7)
			val f7 = DoubleArray(7)
			val calYaw = DoubleArray(9)
			val calLock = BooleanArray(9)
			assertFalse(est.copyYawPriorForTest(mu9, l81), "PR-1a: stale yawPrior must NOT leak after onFullReset")
			assertFalse(est.copyStrapPriorForTest(2, g36, rhs6), "PR-1a: stale strapPrior must NOT leak after onFullReset")
			est.copyMountPriorForTest(c7, s7, f7)
			for (k in 0 until 7) assertEquals(0.0, f7[k], 1e-12, "PR-1a: stale mountPriorF[$k] must stay 0.0")
			assertEquals(-1, est.copyCalEdgePriorForTest(calYaw, calLock), "PR-1a: stale calPriorRc must stay -1")
			assertTrue(est.getLastExitedTSecForTest() < -1e8, "PR-1a: stale lastExitedTSec must stay reset")
			est.releaseBuffers()
		}

		// (b) Concurrent onMountingReset() right before commit during replay solve must NOT corrupt pendingReplayResult
		run {
			val est = BackgroundReferenceEstimator(startBackgroundWorker = false)
			est.runMountingPass = true
			est.runArmFixB = false
			est.warmStartEnabled = true
			est.useCalDebias = true
			val rig = SyntheticRig()
			rig.psiDriftDeg[2] = 10.0
			rig.mountDeg[0] = 8.0
			feedSyntheticDuration(est, rig, tStartS = 0.0, durationS = 2.0, dtS = 0.02, mode = 0)
			est.onFullReset()
			val lastNs = feedSyntheticDuration(est, rig, tStartS = 2.0, durationS = 305.0, dtS = 0.02, mode = 2)

			est.onBeforePriorCommitForTest = { est.onMountingReset() }
			assertFalse(
				est.solveWindowSyncForReplay(lastNs, publishDelayS = 2.0),
				"PR-1b: onMountingReset before commit must abort solveWindowSyncForReplay",
			)
			est.onBeforePriorCommitForTest = null

			assertFalse(
				est.advanceReplayPublish(lastNs + 5_000_000_000L),
				"PR-1b: aborted replay solve must NOT leave a publishable pendingReplayResult",
			)
			assertFalse(est.getLatestResult().valid, "PR-1b: liveResult must remain invalid after aborted replay solve")
			assertFalse(est.copyYawPriorForTest(DoubleArray(9), DoubleArray(81)), "PR-1b: yawPrior must remain cleared")
			assertFalse(est.copyStrapPriorForTest(2, DoubleArray(36), DoubleArray(6)), "PR-1b: strapPrior must remain cleared")
			val f7 = DoubleArray(7)
			est.copyMountPriorForTest(DoubleArray(7), DoubleArray(7), f7)
			for (k in 0 until 7) assertEquals(0.0, f7[k], 1e-12, "PR-1b: mountPriorF[$k] must remain 0.0")
			assertEquals(-1, est.copyCalEdgePriorForTest(DoubleArray(9), BooleanArray(9)), "PR-1b: calPrior must remain cleared")
			est.releaseBuffers()
		}

		// (c) Concurrent setEnabledState(false) + releaseBuffers() right before commit must abort cleanly with 0 B arena
		run {
			val est = BackgroundReferenceEstimator(startBackgroundWorker = false)
			est.runMountingPass = false
			est.runArmFixB = false
			est.warmStartEnabled = true
			est.useCalDebias = true
			val rig = SyntheticRig()
			rig.psiDriftDeg[1] = 12.0
			feedSyntheticDuration(est, rig, tStartS = 0.0, durationS = 2.0, dtS = 0.02, mode = 0)
			est.onFullReset()
			val lastNs = feedSyntheticDuration(est, rig, tStartS = 2.0, durationS = 305.0, dtS = 0.02, mode = 0)

			est.onBeforePriorCommitForTest = {
				est.setEnabledState(false)
				est.releaseBuffers()
			}
			assertFalse(est.solveOnceForTest(paced = false), "PR-1c: disable+releaseBuffers before commit must abort cleanly")
			est.onBeforePriorCommitForTest = null

			assertFalse(est.isBuffersAllocated(), "PR-1c: arena must remain released")
			assertEquals(0L, est.allocatedArenaBytes(), "PR-1c: allocatedArenaBytes must stay 0 B")
			assertFalse(est.getLatestResult().valid, "PR-1c: disabled estimator must not publish")
			assertFalse(est.copyYawPriorForTest(DoubleArray(9), DoubleArray(81)), "PR-1c: yawPrior must remain cleared")
			assertFalse(est.copyStrapPriorForTest(2, DoubleArray(36), DoubleArray(6)), "PR-1c: strapPrior must remain cleared")
			assertEquals(-1, est.copyCalEdgePriorForTest(DoubleArray(9), BooleanArray(9)), "PR-1c: calPrior must remain cleared")

			// Repeat on solveWindowSyncForReplay to confirm zero pendingReplayResult race with releaseBuffers()
			est.setEnabledState(true)
			val lastNs2 = feedSyntheticDuration(est, rig, tStartS = 0.0, durationS = 40.0, dtS = 0.02, mode = 0, baseNs = lastNs + 1_000_000_000L)
			est.onBeforePriorCommitForTest = { est.releaseBuffers() }
			assertFalse(
				est.solveWindowSyncForReplay(lastNs2, publishDelayS = 1.0),
				"PR-1c: releaseBuffers before commit must abort solveWindowSyncForReplay without corrupting pendingReplayResult",
			)
			est.onBeforePriorCommitForTest = null
			assertEquals(0L, est.allocatedArenaBytes(), "PR-1c: arena must remain 0 B after replay abort")
			assertFalse(est.advanceReplayPublish(lastNs2 + 5_000_000_000L), "PR-1c: pendingReplayResult must remain invalid")
			assertFalse(est.getLatestResult().valid)
		}

		// (d) Brief multi-threaded background worker stress test across interleaved resets and disables
		run {
			val est = BackgroundReferenceEstimator(
				startBackgroundWorker = true,
				pacerBudgetNs = 100_000L,
				pacerParkNs = 1_000_000L,
				pacerCheckStride = 32,
			)
			est.runMountingPass = false
			est.runArmFixB = false
			val workerError = AtomicReference<Throwable?>(null)
			try {
				est.startWorker()
				val rig = SyntheticRig()
				var tBaseNs = 10_000_000_000L
				for (cycle in 0 until 12) {
					if (!est.enabled) est.setEnabledState(true)
					tBaseNs = feedSyntheticDuration(est, rig, tStartS = 0.0, durationS = 15.0, dtS = 0.02, mode = 0, baseNs = tBaseNs) + 20_000_000L
					Thread.sleep(5L)
					when (cycle % 4) {
						0 -> est.onYawReset()

						1 -> est.onMountingReset()

						2 -> est.onFullReset()

						3 -> {
							est.setEnabledState(false)
							Thread.sleep(3L)
							est.setEnabledState(true)
						}
					}
				}
				est.onFullReset()
				Thread.sleep(30L)
				assertFalse(est.getLatestResult().valid, "PR-1d: final onFullReset must leave no stale published result")
				assertTrue(workerError.get() == null, "PR-1d: unexpected exception: ${workerError.get()}")
			} finally {
				est.shutdown()
			}
			assertEquals(0L, est.allocatedArenaBytes(), "PR-1d: shutdown must release arena to 0 B")
			assertFalse(est.getSnapshot().running, "PR-1d: background worker thread must stop on shutdown")
		}
	}

	@Test
	fun testPr2DisablingBgRefClearsOnlineTrackerPositionEstimatorBackgroundState() {
		val dtS = 0.02
		val rig = SyntheticRig()
		val rAdj81 = DoubleArray(9 * 9)
		fun fillRAdjFromRig(t: Double) {
			rig.sample(t, mode = 0, armMode = 0)
			for (k in 0 until 9) {
				val qOff = k * 4
				val qx = rig.qImu[qOff + 0]
				val qy = rig.qImu[qOff + 1]
				val qz = rig.qImu[qOff + 2]
				val qw = rig.qImu[qOff + 3]
				val mOff = k * 9
				rAdj81[mOff + 0] = 1.0 - 2.0 * (qy * qy + qz * qz)
				rAdj81[mOff + 1] = 2.0 * (qx * qy - qz * qw)
				rAdj81[mOff + 2] = 2.0 * (qx * qz + qy * qw)
				rAdj81[mOff + 3] = 2.0 * (qx * qy + qz * qw)
				rAdj81[mOff + 4] = 1.0 - 2.0 * (qx * qx + qz * qz)
				rAdj81[mOff + 5] = 2.0 * (qy * qz - qx * qw)
				rAdj81[mOff + 6] = 2.0 * (qx * qz - qy * qw)
				rAdj81[mOff + 7] = 2.0 * (qy * qz + qx * qw)
				rAdj81[mOff + 8] = 1.0 - 2.0 * (qx * qx + qy * qy)
			}
		}

		// (a) Direct OnlineTrackerPositionEstimator.clearBackgroundState() verification
		val strap = OnlineTrackerPositionEstimator()
		for (step in 0 until 600) {
			fillRAdjFromRig(step * dtS)
			strap.stepDirect(dt = dtS, aWorld9x3 = rig.aWorld, rAdj9x9 = rAdj81, pHmd3 = rig.pHmd)
		}
		val uOnBefore = DoubleArray(6)
		strap.copyEdgeUForHeading(2, uOnBefore)
		val eigOnBefore = strap.getEdgeOnlineMinEigForTest(2)
		assertTrue(eigOnBefore > 1.0, "PR-2 precondition: online E2 must have positive excitation, got $eigOnBefore")

		val bgRes = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			valid = true
			solveSeq = 7L
			rc = 0
			mountEpoch = strap.currentMountEpoch
			minEigBg[2] = 80.0
			slipCleanBg[2] = true
			for (d in 0 until 6) {
				gBg[2][d * 6 + d] = 80.0
				uBg[2][d] = uOnBefore[d]
			}
			uBg[2][4] = uOnBefore[4] + 0.04
		}
		assertTrue(strap.applyBackgroundStrapEstimate(bgRes), "PR-2 precondition: applyBackgroundStrapEstimate must succeed")
		assertEquals(true, readPrivateField(strap, "bgHasCachedRes"), "PR-2 precondition: bgHasCachedRes must be true")
		assertFalse(strap.applyBackgroundStrapEstimate(bgRes), "PR-2 precondition: duplicate solveSeq must be ignored")

		val uFused = DoubleArray(6)
		strap.copyEdgeUForHeading(2, uFused)
		val snapFused = strap.lastSnapshot
		val eigFused = snapFused.edges.first { it.name == "HIP->L_TH" }.minEig
		assertTrue(abs(uFused[4] - uOnBefore[4]) > 0.005, "PR-2 precondition: bg fusion must shift uHat, delta=${uFused[4] - uOnBefore[4]}")
		assertTrue(eigFused > eigOnBefore + 5.0, "PR-2 precondition: bg fusion must raise edgeMinEig ($eigFused vs $eigOnBefore)")

		// Clear background state -> all cached bg flags reset, uHat & edgeMinEig revert cleanly to causal online estimate
		strap.clearBackgroundState()
		assertEquals(false, readPrivateField(strap, "bgHasCachedRes"), "PR-2: bgHasCachedRes must reset to false")
		assertEquals(-1L, readPrivateField(strap, "lastAppliedBgSeq"), "PR-2: lastAppliedBgSeq must reset to -1L")
		assertEquals(-1, readPrivateField(strap, "bgCachedMountEpoch"), "PR-2: bgCachedMountEpoch must reset to -1")
		val slipArr = readPrivateField(strap, "bgLastSlipClean") as BooleanArray
		val rhsArr = readPrivateField(strap, "bgLastHasRhs") as BooleanArray
		val prevArr = readPrivateField(strap, "bgHasPrevU") as BooleanArray
		val eigArr = readPrivateField(strap, "bgLastMinEig") as DoubleArray
		for (e in 0 until IkDefaults.TOTAL_EDGE_SLOTS) {
			assertFalse(slipArr[e], "PR-2: bgLastSlipClean[$e] must be false")
			assertFalse(rhsArr[e], "PR-2: bgLastHasRhs[$e] must be false")
			assertFalse(prevArr[e], "PR-2: bgHasPrevU[$e] must be false")
			assertEquals(0.0, eigArr[e], 1e-12, "PR-2: bgLastMinEig[$e] must be 0.0")
		}

		val uAfterClear = DoubleArray(6)
		val uRawAfterClear = DoubleArray(6)
		strap.copyEdgeUForHeading(2, uAfterClear)
		strap.copyEdgeU(2, uRawAfterClear)
		val snapEdges = Array(IkDefaults.TOTAL_EDGE_SLOTS) { DoubleArray(6) }
		strap.copyHeadingSnapshot(snapEdges, DoubleArray(3))
		for (d in 0 until 6) {
			assertEquals(uOnBefore[d], uAfterClear[d], 1e-12, "PR-2: uHat[$d] must revert exactly to causal online estimate")
			assertEquals(uOnBefore[d], uRawAfterClear[d], 1e-12, "PR-2: copyEdgeU[$d] must revert exactly to causal online estimate")
			assertEquals(uOnBefore[d], snapEdges[2][d], 1e-12, "PR-2: heading snapshot[$d] must revert to causal online estimate")
		}
		val eigAfterClear = strap.lastSnapshot.edges.first { it.name == "HIP->L_TH" }.minEig
		assertEquals(eigOnBefore, eigAfterClear, 1e-12, "PR-2: snapshot minEig must revert to online edgeOnlineMinEig")

		// Stepping another tick must NOT re-apply cleared bg cache; re-applying solveSeq=7L must succeed again
		fillRAdjFromRig(600 * dtS)
		strap.stepDirect(dt = dtS, aWorld9x3 = rig.aWorld, rAdj9x9 = rAdj81, pHmd3 = rig.pHmd)
		val uAfterOneTick = DoubleArray(6)
		strap.copyEdgeUForHeading(2, uAfterOneTick)
		assertTrue(
			abs(uAfterOneTick[4] - uOnBefore[4]) < 0.003,
			"PR-2: subsequent tick must stay on causal online estimate (no zombie bg re-fusion), delta=${uAfterOneTick[4] - uOnBefore[4]}",
		)
		assertTrue(strap.applyBackgroundStrapEstimate(bgRes), "PR-2: reset lastAppliedBgSeq must allow same solveSeq to re-apply")

		// (b) End-to-end IkHeadingManager.applyConfigToModules(backgroundReferenceEstimatorEnabled = false)
		val full9 = listOf(
			TrackerPosition.HEAD,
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
		val (skel, _) = makeTestSkeletonForBg(full9)
		val tmpDir = Files.createTempDirectory("bgref_pr2_")
		val cfgPath = tmpDir.resolve("ik_heading_config.yml")
		val mgr = IkHeadingManager(skel, configPath = cfgPath, startBackgroundWorker = false)
		try {
			val cfgOn = IkHeadingConfig().apply {
				autoHeadingEnabled = true
				strapAdaptationEnabled = true
				backgroundReferenceEstimatorEnabled = true
			}
			mgr.applyConfigToModules(cfgOn)
			assertTrue(mgr.backgroundReferenceEstimator.enabled, "PR-2b precondition: BgRef must be enabled")

			for (step in 0 until 600) {
				fillRAdjFromRig(step * dtS)
				mgr.trackerPositionEstimator.stepDirect(dt = dtS, aWorld9x3 = rig.aWorld, rAdj9x9 = rAdj81, pHmd3 = rig.pHmd)
			}
			val uMgrOn = DoubleArray(6)
			mgr.trackerPositionEstimator.copyEdgeUForHeading(2, uMgrOn)
			val eigMgrOn = mgr.trackerPositionEstimator.getEdgeOnlineMinEigForTest(2)
			val bgMgr = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
				valid = true
				solveSeq = 11L
				rc = 0
				mountEpoch = mgr.trackerPositionEstimator.currentMountEpoch
				minEigBg[2] = 90.0
				slipCleanBg[2] = true
				for (d in 0 until 6) {
					gBg[2][d * 6 + d] = 90.0
					uBg[2][d] = uMgrOn[d]
				}
				uBg[2][4] = uMgrOn[4] + 0.04
			}
			assertTrue(mgr.trackerPositionEstimator.applyBackgroundStrapEstimate(bgMgr))
			assertEquals(true, readPrivateField(mgr.trackerPositionEstimator, "bgHasCachedRes"))

			val cfgOff = IkHeadingConfig().apply {
				autoHeadingEnabled = true
				strapAdaptationEnabled = true
				backgroundReferenceEstimatorEnabled = false
			}
			mgr.applyConfigToModules(cfgOff)

			assertFalse(mgr.backgroundReferenceEstimator.enabled, "PR-2b: BgRef must disable")
			assertEquals(0L, mgr.backgroundReferenceEstimator.allocatedArenaBytes(), "PR-2b: BgRef arena must release to 0 B")
			assertEquals(false, readPrivateField(mgr.trackerPositionEstimator, "bgHasCachedRes"), "PR-2b: disabling BgRef must clear trackerPositionEstimator.bgHasCachedRes")
			assertEquals(-1L, readPrivateField(mgr.trackerPositionEstimator, "lastAppliedBgSeq"), "PR-2b: disabling BgRef must reset lastAppliedBgSeq")
			val uMgrAfter = DoubleArray(6)
			mgr.trackerPositionEstimator.copyEdgeUForHeading(2, uMgrAfter)
			for (d in 0 until 6) {
				assertEquals(uMgrOn[d], uMgrAfter[d], 1e-12, "PR-2b: uHat[$d] must revert to causal online estimate when BgRef disables")
			}
			val eigMgrAfter = mgr.trackerPositionEstimator.lastSnapshot.edges.first { it.name == "HIP->L_TH" }.minEig
			assertEquals(eigMgrOn, eigMgrAfter, 1e-12, "PR-2b: minEig must revert to causal online minEig when BgRef disables")
		} finally {
			mgr.shutdown()
			Files.deleteIfExists(cfgPath)
			Files.deleteIfExists(tmpDir)
		}
	}

	@Test
	fun testPr3PartialTopologiesUnder6TZeroAlloc6TSolvesE8And7TSkipsArms() {
		// (a) < 6T (5T missing RIGHT_LOWER_LEG): 0 B lazy allocation & StayAligned fallback
		run {
			val fiveT = listOf(
				TrackerPosition.HEAD,
				TrackerPosition.HIP,
				TrackerPosition.CHEST,
				TrackerPosition.LEFT_UPPER_LEG,
				TrackerPosition.RIGHT_UPPER_LEG,
				TrackerPosition.LEFT_LOWER_LEG,
			)
			val (skel5, _) = makeTestSkeletonForBg(fiveT)
			val est5 = BackgroundReferenceEstimator(startBackgroundWorker = false)
			var tNs = 1_000_000_000L
			for (i in 0 until 100) {
				assertFalse(est5.ingestFromSkeleton(skel5, nowNs = tNs), "PR-3a: < 6T ingestFromSkeleton must return false")
				tNs += 20_000_000L
			}
			assertFalse(est5.isBuffersAllocated(), "PR-3a: < 6T must keep arena lazily unallocated")
			assertEquals(0L, est5.allocatedArenaBytes(), "PR-3a: < 6T must keep 0 B arena allocation")
			assertEquals(0, est5.getSnapshot().ringFrames, "PR-3a: < 6T must ingest 0 ring frames")
			assertFalse(est5.solveOnceForTest(paced = false), "PR-3a: < 6T must not solve")

			val tmpDir = Files.createTempDirectory("bgref_pr3_5t_")
			val cfgPath = tmpDir.resolve("ik_heading_config.yml")
			val mgr5 = IkHeadingManager(skel5, configPath = cfgPath, startBackgroundWorker = false)
			try {
				assertFalse(mgr5.shouldPauseStockStayAligned(), "PR-3a: < 6T must keep stock StayAligned fallback active")
			} finally {
				mgr5.shutdown()
				Files.deleteIfExists(cfgPath)
				Files.deleteIfExists(tmpDir)
			}
		}

		// (b) 6T (mode6T = true, no WAIST, no L_UA/R_UA): solves E8 while skipping mirrored E0/E1/E6/E7
		run {
			val est6 = BackgroundReferenceEstimator(startBackgroundWorker = false)
			est6.runMountingPass = true
			est6.runArmFixB = true
			est6.warmStartEnabled = true
			est6.useCalDebias = true
			val rig6 = SyntheticRig()
			rig6.rigidWaist6T = true
			// Active slots: HIP(0), CHEST(2), L_TH(3), R_TH(4), L_SH(5), R_SH(6); bogus values on inactive 1,7,8
			rig6.psiDriftDeg[0] = 10.0
			rig6.psiDriftDeg[1] = 85.0
			rig6.psiDriftDeg[2] = 10.0
			rig6.psiDriftDeg[3] = 10.0
			rig6.psiDriftDeg[4] = 10.0
			rig6.psiDriftDeg[5] = 10.0
			rig6.psiDriftDeg[6] = 10.0
			rig6.psiDriftDeg[7] = 55.0
			rig6.psiDriftDeg[8] = -55.0
			feedSyntheticDuration(
				est6,
				rig6,
				tStartS = 0.0,
				durationS = 2.0,
				dtS = 0.02,
				mode = 0,
				armMode = 1,
				mode6T = true,
				hasLeftArm = false,
				hasRightArm = false,
			)
			est6.onFullReset()
			feedSyntheticDuration(
				est6,
				rig6,
				tStartS = 2.0,
				durationS = 45.0,
				dtS = 0.02,
				mode = 0,
				armMode = 1,
				mode6T = true,
				hasLeftArm = false,
				hasRightArm = false,
			)

			assertTrue(est6.solveOnceForTest(paced = false), "PR-3b: 6T solve must succeed")
			val res6 = est6.getLatestResult()
			val snap6 = est6.getSnapshot()
			val diag6 = est6.getLastDiagSummary()
			assertTrue(res6.topologyMode6T, "PR-3b: result must record topologyMode6T=true")
			assertFalse(res6.hasLeftArm, "PR-3b: 6T hasLeftArm must be false")
			assertFalse(res6.hasRightArm, "PR-3b: 6T hasRightArm must be false")
			assertEquals(0, diag6.armFixBActiveMask, "PR-3b: 6T must skip Fix B arm closure even with active controllers")
			assertTrue(snap6.obsSlots in 1..6, "PR-3b: 6T obsSlots must be in 1..6, got ${snap6.obsSlots}")
			assertTrue(snap6.greenStrapEdges <= 5, "PR-3b: 6T greenStrapEdges must be <= 5 (E2..E5, E8), got ${snap6.greenStrapEdges}")
			assertTrue(snap6.mountObservedSlots <= 6, "PR-3b: 6T mountObservedSlots must be <= 6, got ${snap6.mountObservedSlots}")

			// E8 (HIP->CHEST) and leg edges E2..E5 must solve cleanly
			assertTrue(
				res6.minEigBg[IkDefaults.EDGE_HIP_CHEST_DIRECT] >= BackgroundReferenceEstimator.GREEN_MIN_EIG_BG,
				"PR-3b: 6T must solve E8 (HIP->CHEST), got minEig=${res6.minEigBg[IkDefaults.EDGE_HIP_CHEST_DIRECT]}",
			)
			assertTrue(res6.slipCleanBg[IkDefaults.EDGE_HIP_CHEST_DIRECT], "PR-3b: 6T E8 must be slipClean")
			for (e in 2..5) {
				assertTrue(res6.minEigBg[e] >= BackgroundReferenceEstimator.GREEN_MIN_EIG_BG, "PR-3b: 6T leg E$e must solve")
			}

			// Mirrored inactive edges E0, E1, E6, E7 must be strictly zeroed
			for (e in intArrayOf(0, 1, 6, 7)) {
				assertEquals(0.0, res6.minEigBg[e], 1e-12, "PR-3b: 6T skipped E$e minEigBg must be 0.0")
				assertFalse(res6.hasRhsBg[e], "PR-3b: 6T skipped E$e hasRhsBg must be false")
				assertFalse(res6.slipCleanBg[e], "PR-3b: 6T skipped E$e slipCleanBg must be false")
				for (i in 0 until 36) assertEquals(0.0, res6.gBg[e][i], 1e-12, "PR-3b: 6T skipped E$e gBg[$i] must be 0.0")
				for (i in 0 until 6) assertEquals(0.0, res6.rhsBg[e][i], 1e-12, "PR-3b: 6T skipped E$e rhsBg[$i] must be 0.0")
			}

			// Inactive slots 1 (WAIST), 7 (L_UA), 8 (R_UA) must be UNOBSERVABLE with zero lsPub9x9 rows/cols
			for (k in intArrayOf(1, 7, 8)) {
				assertEquals(BackgroundReferenceEstimator.OBS_UNOBSERVABLE, res6.obsState[k], "PR-3b: 6T slot $k must be OBS_UNOBSERVABLE")
				assertEquals(0.0, res6.psiBgDeg[k], 1e-12, "PR-3b: 6T inactive slot $k psiBgDeg must be 0.0")
				assertEquals(90.0, res6.sigmaBgDeg[k], 1e-12, "PR-3b: 6T inactive slot $k sigmaBgDeg must be 90.0")
				for (j in 0 until 9) {
					assertEquals(0.0, res6.lsPub9x9[k * 9 + j], 1e-12, "PR-3b: 6T lsPub9x9[$k,$j] must be 0.0")
					assertEquals(0.0, res6.lsPub9x9[j * 9 + k], 1e-12, "PR-3b: 6T lsPub9x9[$j,$k] must be 0.0")
				}
			}
			assertEquals(0.0, res6.mountFisher[1], 1e-12, "PR-3b: 6T WAIST mountFisher[1] must be 0.0")
			assertEquals(0.0, res6.mBgDeg[1], 1e-12, "PR-3b: 6T WAIST mBgDeg[1] must be 0.0")

			// calEdgePrior must NOT lock skipped mirrored E0/E1/E6/E7 (calArmL/R == false)
			val calYaw6 = DoubleArray(9)
			val calLock6 = BooleanArray(9)
			est6.copyCalEdgePriorForRcForTest(1, calYaw6, calLock6)
			for (e in intArrayOf(0, 1, 6, 7)) {
				assertFalse(calLock6[e], "PR-3b: 6T calPrior must NOT lock skipped edge E$e")
			}
			// Active torso HIP(0) & CHEST(2) solve accurately via E8
			assertTrue(abs(res6.psiBgDeg[0] - 10.0) < 3.0, "PR-3b: 6T HIP expected ~+10 deg via E8, got ${res6.psiBgDeg[0]}")
			assertTrue(abs(res6.psiBgDeg[2] - 10.0) < 3.0, "PR-3b: 6T CHEST expected ~+10 deg via E8, got ${res6.psiBgDeg[2]}")
			est6.releaseBuffers()
		}

		// (c) 7T (mode6T = false, WAIST present, no L_UA/R_UA): skips E6/E7 with obsSlots <= 7 and calArmL/R == false
		run {
			val est7 = BackgroundReferenceEstimator(startBackgroundWorker = false)
			est7.runMountingPass = false
			est7.runArmFixB = true
			est7.warmStartEnabled = true
			est7.useCalDebias = true
			val rig7 = SyntheticRig()
			for (k in 0 until 7) rig7.psiDriftDeg[k] = -8.0
			rig7.psiDriftDeg[7] = 60.0
			rig7.psiDriftDeg[8] = -60.0
			feedSyntheticDuration(
				est7,
				rig7,
				tStartS = 0.0,
				durationS = 2.0,
				dtS = 0.02,
				mode = 0,
				armMode = 1,
				mode6T = false,
				hasLeftArm = false,
				hasRightArm = false,
			)
			est7.onFullReset()
			feedSyntheticDuration(
				est7,
				rig7,
				tStartS = 2.0,
				durationS = 45.0,
				dtS = 0.02,
				mode = 0,
				armMode = 1,
				mode6T = false,
				hasLeftArm = false,
				hasRightArm = false,
			)

			assertTrue(est7.solveOnceForTest(paced = false), "PR-3c: 7T solve must succeed")
			val res7 = est7.getLatestResult()
			val snap7 = est7.getSnapshot()
			val diag7 = est7.getLastDiagSummary()
			assertFalse(res7.topologyMode6T, "PR-3c: 7T topologyMode6T must be false")
			assertFalse(res7.hasLeftArm, "PR-3c: 7T hasLeftArm must be false")
			assertFalse(res7.hasRightArm, "PR-3c: 7T hasRightArm must be false")
			assertEquals(0, diag7.armFixBActiveMask, "PR-3c: 7T must skip Fix B arm closure")
			assertTrue(snap7.obsSlots in 1..7, "PR-3c: 7T obsSlots must be <= 7, got ${snap7.obsSlots}")
			assertTrue(res7.obsState[1] > BackgroundReferenceEstimator.OBS_UNOBSERVABLE, "PR-3c: 7T WAIST slot 1 must be observable")
			assertTrue(res7.minEigBg[0] >= BackgroundReferenceEstimator.GREEN_MIN_EIG_BG, "PR-3c: 7T E0 must solve")
			assertTrue(res7.minEigBg[1] >= BackgroundReferenceEstimator.GREEN_MIN_EIG_BG, "PR-3c: 7T E1 must solve")
			assertTrue(res7.minEigBg[8] >= BackgroundReferenceEstimator.GREEN_MIN_EIG_BG, "PR-3c: 7T E8 must solve")

			// Mirrored arm edges E6, E7 must be strictly zeroed
			for (e in intArrayOf(6, 7)) {
				assertEquals(0.0, res7.minEigBg[e], 1e-12, "PR-3c: 7T skipped E$e minEigBg must be 0.0")
				assertFalse(res7.hasRhsBg[e], "PR-3c: 7T skipped E$e hasRhsBg must be false")
				assertFalse(res7.slipCleanBg[e], "PR-3c: 7T skipped E$e slipCleanBg must be false")
				for (i in 0 until 36) assertEquals(0.0, res7.gBg[e][i], 1e-12, "PR-3c: 7T skipped E$e gBg[$i] must be 0.0")
				for (i in 0 until 6) assertEquals(0.0, res7.rhsBg[e][i], 1e-12, "PR-3c: 7T skipped E$e rhsBg[$i] must be 0.0")
			}

			// Inactive arm slots 7, 8 must be UNOBSERVABLE with zero lsPub9x9 rows/cols
			for (k in intArrayOf(7, 8)) {
				assertEquals(BackgroundReferenceEstimator.OBS_UNOBSERVABLE, res7.obsState[k], "PR-3c: 7T slot $k must be OBS_UNOBSERVABLE")
				assertEquals(0.0, res7.psiBgDeg[k], 1e-12, "PR-3c: 7T inactive slot $k psiBgDeg must be 0.0")
				assertEquals(90.0, res7.sigmaBgDeg[k], 1e-12, "PR-3c: 7T inactive slot $k sigmaBgDeg must be 90.0")
				for (j in 0 until 9) {
					assertEquals(0.0, res7.lsPub9x9[k * 9 + j], 1e-12, "PR-3c: 7T lsPub9x9[$k,$j] must be 0.0")
					assertEquals(0.0, res7.lsPub9x9[j * 9 + k], 1e-12, "PR-3c: 7T lsPub9x9[$j,$k] must be 0.0")
				}
			}

			// calArmL / calArmR must remain false (calEdgeLocked[6/7] == false)
			val calYaw7 = DoubleArray(9)
			val calLock7 = BooleanArray(9)
			est7.copyCalEdgePriorForRcForTest(1, calYaw7, calLock7)
			assertFalse(calLock7[6], "PR-3c: 7T calArmL (E6) must remain unlocked/false")
			assertFalse(calLock7[7], "PR-3c: 7T calArmR (E7) must remain unlocked/false")
			est7.releaseBuffers()
		}
	}

	@Test
	fun testPr4ChestDriftStraightGazeKeepsBgRefActiveWhileRealSidewaysGazeHolds() {
		fun yawQuat(deg: Double): Quaternion {
			val half = 0.5 * deg * PI / 180.0
			return Quaternion(cos(half).toFloat(), 0f, sin(half).toFloat(), 0f)
		}

		val dtS = 0.02
		val strap = OnlineTrackerPositionEstimator()
		val ah = AutoHeadingRecovery(strap)
		ah.setEnabledState(true)
		ah.setAppliedYawDegForTest(DoubleArray(9) { 0.0 })
		ah.setTargetSafeDegForTest(DoubleArray(9) { 0.0 })
		ah.setCouplingForBgTest(
			svfBandOk = true,
			pausedPosture = false,
			svfNodeInfo9 = DoubleArray(9) { 0.0 },
			uprightFrac = 1.0,
			seated = false,
			liveSidewaysGaze = false,
		)

		val pStand = Vector3(0f, 1.60f, 0f)
		// Chest IMU has drifted -25 deg (chRaw = -25 deg) while user looks straight ahead (hmd = 0 deg)
		// Online heading is still at 0 deg -> |hmd - (chRaw + onChest)| = 25 deg > 18 deg (trips liveSidewaysGazeActive)
		// BgRef solved psiCh = +25 deg -> |hmd - (chRaw + psiCh)| = 0 deg <= 18 deg (straight-ahead gaze!)
		val qDriftedChest = Array(9) { k ->
			if (k == IkDefaults.IMU_CHEST) yawQuat(-25.0) else Quaternion.IDENTITY
		}
		val bgRes = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			valid = true
			solveSeq = 1L
			rc = ah.currentRc
			mountEpoch = strap.currentMountEpoch
			tPubSec = 10.0
			tSolveSec = 10.0
			for (e in 0 until 9) minEigBg[e] = 50.0
			for (k in 0 until 7) {
				psiBgDeg[k] = if (k == IkDefaults.IMU_CHEST) 25.0 else 0.0
				sigmaBgDeg[k] = 2.0
				obsState[k] = BackgroundReferenceEstimator.OBS_OBSERVED
				lsPub9x9[k * 9 + k] = 5000.0
			}
		}

		// (a) > 18 deg chest drift with straight gaze MUST keep BgRef active instead of self-disabling
		var tNow = 10.0
		for (step in 0 until 100) {
			ah.ingestDirect5HzAnd25Hz(
				qImu9 = qDriftedChest,
				pHmd = pStand,
				qHmd = yawQuat(0.0),
				pLHand = pStand,
				qLHand = Quaternion.IDENTITY,
				pRHand = pStand,
				qRHand = Quaternion.IDENTITY,
				push5Hz = false,
				push25Hz = false,
				dtS = dtS,
			)
			assertTrue(
				ah.stepBackgroundHeadingFusion(bgRes, nowSec = tNow, dtS = dtS),
				"PR-4a: >18 deg chest drift with straight-ahead gaze must keep BgRef active (step=$step)",
			)
			tNow += dtS
		}
		assertEquals(true, readPrivateField(ah, "liveSidewaysGazeActive"), "PR-4a sanity: raw liveSidewaysGazeActive must be true from unfixed +25 deg drift")
		assertEquals(false, readPrivateField(ah, "bgSidewaysGazeActive"), "PR-4a: bgSidewaysGazeActive must remain false when |hmd - (chRaw + psiCh)| <= 18 deg")
		val bgAfterStraight = ah.getBgDeltaDegCopyForTest()[IkDefaults.IMU_CHEST]
		assertTrue(
			bgAfterStraight > 0.80,
			"PR-4a: BgRef must actively slew toward +25 deg during straight gaze, got bgDelta[CHEST]=$bgAfterStraight",
		)

		// (b) Genuine sideways gaze (hmd = +30 deg, chRaw + psiCh = 0 deg -> 30 deg > 18 deg) MUST pause/hold with 0.40 s debounce
		ah.ingestDirect5HzAnd25Hz(
			qImu9 = qDriftedChest,
			pHmd = pStand,
			qHmd = yawQuat(30.0),
			pLHand = pStand,
			qLHand = Quaternion.IDENTITY,
			pRHand = pStand,
			qRHand = Quaternion.IDENTITY,
			push5Hz = false,
			push25Hz = false,
			dtS = dtS,
		)
		assertFalse(
			ah.stepBackgroundHeadingFusion(bgRes, nowSec = tNow, dtS = dtS),
			"PR-4b: genuine 30 deg sideways gaze must immediately pause/hold BgRef",
		)
		tNow += dtS
		assertEquals(true, readPrivateField(ah, "bgSidewaysGazeActive"), "PR-4b: bgSidewaysGazeActive must latch true on sideways gaze")
		assertEquals(
			bgAfterStraight,
			ah.getBgDeltaDegCopyForTest()[IkDefaults.IMU_CHEST],
			0.0,
			"PR-4b: bgDeltaDeg must hold with 0.000000 deg change on sideways gaze",
		)

		// Return HMD straight ahead (0 deg): 0.40 s debounce (19 ticks = 0.38 s) stays held, tick 20 (0.40 s) resumes cleanly
		for (step in 0 until 19) {
			ah.ingestDirect5HzAnd25Hz(
				qImu9 = qDriftedChest,
				pHmd = pStand,
				qHmd = yawQuat(0.0),
				pLHand = pStand,
				qLHand = Quaternion.IDENTITY,
				pRHand = pStand,
				qRHand = Quaternion.IDENTITY,
				push5Hz = false,
				push25Hz = false,
				dtS = dtS,
			)
			assertFalse(
				ah.stepBackgroundHeadingFusion(bgRes, nowSec = tNow, dtS = dtS),
				"PR-4b: 0.40 s gaze debounce must stay held during step=$step (${(step + 1) * dtS} s)",
			)
			assertEquals(
				bgAfterStraight,
				ah.getBgDeltaDegCopyForTest()[IkDefaults.IMU_CHEST],
				0.0,
				"PR-4b: 0.000000 deg bleed during 0.40 s debounce hold",
			)
			tNow += dtS
		}
		ah.ingestDirect5HzAnd25Hz(
			qImu9 = qDriftedChest,
			pHmd = pStand,
			qHmd = yawQuat(0.0),
			pLHand = pStand,
			qLHand = Quaternion.IDENTITY,
			pRHand = pStand,
			qRHand = Quaternion.IDENTITY,
			push5Hz = false,
			push25Hz = false,
			dtS = dtS,
		)
		assertTrue(
			ah.stepBackgroundHeadingFusion(bgRes, nowSec = tNow, dtS = dtS),
			"PR-4b: BgRef must resume cleanly once 0.40 s gaze debounce expires",
		)
		val bgAfterResume = ah.getBgDeltaDegCopyForTest()[IkDefaults.IMU_CHEST]
		assertTrue(bgAfterResume > bgAfterStraight, "PR-4b: bgDelta must resume positive slew after debounce")
		tNow += dtS

		// (c) When bgRes chest yaw is unobservable, BgRef gaze gate must fall back to liveSidewaysGazeActive
		bgRes.obsState[IkDefaults.IMU_CHEST] = BackgroundReferenceEstimator.OBS_UNOBSERVABLE
		ah.ingestDirect5HzAnd25Hz(
			qImu9 = qDriftedChest,
			pHmd = pStand,
			qHmd = yawQuat(0.0),
			pLHand = pStand,
			qLHand = Quaternion.IDENTITY,
			pRHand = pStand,
			qRHand = Quaternion.IDENTITY,
			push5Hz = false,
			push25Hz = false,
			dtS = dtS,
		)
		assertFalse(
			ah.stepBackgroundHeadingFusion(bgRes, nowSec = tNow, dtS = dtS),
			"PR-4c: unobservable bgRes chest yaw must fall back to liveSidewaysGazeActive and hold",
		)
		assertEquals(
			bgAfterResume,
			ah.getBgDeltaDegCopyForTest()[IkDefaults.IMU_CHEST],
			0.0,
			"PR-4c: unobservable fallback hold must produce 0.000000 deg change",
		)
	}

	@Test
	fun testPr5MultiResetCalPriorHistoryTablePreservesRcKWhenRcKPlus1Enters() {
		val est = BackgroundReferenceEstimator(startBackgroundWorker = false)
		est.runMountingPass = false
		est.runArmFixB = false
		est.warmStartEnabled = true
		est.useCalDebias = true

		val rig = SyntheticRig()
		// Initial segment rc=0, then cold reset -> rc=1 with distinctive edge yaw offsets (+10 deg WAIST, -12 deg L_TH)
		feedSyntheticDuration(est, rig, tStartS = 0.0, durationS = 2.0, dtS = 0.02, mode = 0)
		est.onFullReset()
		rig.psiDriftDeg[1] = 10.0
		rig.psiDriftDeg[3] = -12.0
		feedSyntheticDuration(est, rig, tStartS = 2.0, durationS = 120.0, dtS = 0.02, mode = 0)

		assertTrue(est.solveOnceForTest(paced = false), "PR-5: Window 1 (rc=1) solve must succeed")
		val rc1Yaw = DoubleArray(9)
		val rc1Lock = BooleanArray(9)
		assertTrue(est.copyCalEdgePriorForRcForTest(1, rc1Yaw, rc1Lock), "PR-5: rc=1 cal_debias must be recorded in history table")
		assertTrue(rc1Lock[0] && rc1Lock[2], "PR-5: rc=1 E0 & E2 must lock")
		assertTrue(abs(rc1Yaw[0] * RAD - 10.0) < 2.5, "PR-5: rc=1 E0 expected ~+10 deg, got ${rc1Yaw[0] * RAD}")
		assertTrue(abs(rc1Yaw[2] * RAD - (-12.0)) < 2.5, "PR-5: rc=1 E2 expected ~-12 deg, got ${rc1Yaw[2] * RAD}")

		// Yaw reset -> rc=2 enters the SAME 300 s window with DIFFERENT offsets (-8 deg WAIST, +14 deg L_TH)
		est.onYawReset()
		rig.psiDriftDeg[1] = -8.0
		rig.psiDriftDeg[3] = 14.0
		feedSyntheticDuration(est, rig, tStartS = 122.0, durationS = 120.0, dtS = 0.02, mode = 0)

		assertTrue(est.solveOnceForTest(paced = false), "PR-5: Window 2 (rc=1 + rc=2) solve must succeed")
		val rc1YawAfter = DoubleArray(9)
		val rc1LockAfter = BooleanArray(9)
		val rc2Yaw = DoubleArray(9)
		val rc2Lock = BooleanArray(9)
		assertTrue(est.copyCalEdgePriorForRcForTest(1, rc1YawAfter, rc1LockAfter), "PR-5: rc=1 must survive when rc=2 enters window")
		assertTrue(est.copyCalEdgePriorForRcForTest(2, rc2Yaw, rc2Lock), "PR-5: rc=2 must also be stored in 8-slot history table")
		assertTrue(
			abs(rc1YawAfter[0] - rc1Yaw[0]) < 0.02,
			"PR-5: rc=1 E0 cal_debias must stay ~+10 deg (NOT overwritten by rc=2), before=${rc1Yaw[0] * RAD} after=${rc1YawAfter[0] * RAD}",
		)
		assertTrue(
			abs(rc1YawAfter[2] - rc1Yaw[2]) < 0.02,
			"PR-5: rc=1 E2 cal_debias must stay ~-12 deg (NOT overwritten by rc=2), before=${rc1Yaw[2] * RAD} after=${rc1YawAfter[2] * RAD}",
		)
		assertTrue(rc2Lock[0] && rc2Lock[2], "PR-5: rc=2 E0 & E2 must lock")
		assertTrue(abs(rc2Yaw[0] * RAD - (-8.0)) < 2.5, "PR-5: rc=2 E0 expected ~-8 deg, got ${rc2Yaw[0] * RAD}")
		assertTrue(abs(rc2Yaw[2] * RAD - 14.0) < 2.5, "PR-5: rc=2 E2 expected ~+14 deg, got ${rc2Yaw[2] * RAD}")
		assertEquals(2, est.copyCalEdgePriorForTest(DoubleArray(9), BooleanArray(9)), "PR-5: backward-compatible getter must report latest rc=2")

		// Slide 80 s forward so rc=1's anchor (t=2 s) exits the 300 s window while rc=1 tail [22..122 s] & rc=2 [122..322 s]
		// coexist under mutated late drift (+28 / -28 deg): rc=1 restores bit-exact from table and rc=2 stays unpolluted!
		rig.psiDriftDeg[1] = 28.0
		rig.psiDriftDeg[3] = -28.0
		feedSyntheticDuration(est, rig, tStartS = 242.0, durationS = 80.0, dtS = 0.02, mode = 0)
		assertTrue(est.solveOnceForTest(paced = false), "PR-5: Window 3 (rc=1 non-anchor tail + rc=2) solve must succeed")

		val rc1YawSlide = DoubleArray(9)
		val rc1LockSlide = BooleanArray(9)
		val rc2YawSlide = DoubleArray(9)
		val rc2LockSlide = BooleanArray(9)
		assertTrue(est.copyCalEdgePriorForRcForTest(1, rc1YawSlide, rc1LockSlide), "PR-5: rc=1 must persist after its anchor slides out")
		assertTrue(est.copyCalEdgePriorForRcForTest(2, rc2YawSlide, rc2LockSlide), "PR-5: rc=2 must persist on subsequent windows")
		assertEquals(rc1YawAfter[0], rc1YawSlide[0], 1e-12, "PR-5: rc=1 E0 must restore bit-exact from table once anchor exits")
		assertEquals(rc1YawAfter[2], rc1YawSlide[2], 1e-12, "PR-5: rc=1 E2 must restore bit-exact from table once anchor exits")
		assertTrue(
			abs(rc2YawSlide[0] * RAD - (-8.0)) < 2.5,
			"PR-5: rc=2 E0 must stay ~-8 deg (not re-biased on late +28 deg drift), got ${rc2YawSlide[0] * RAD}",
		)
		assertTrue(
			abs(rc2YawSlide[2] * RAD - 14.0) < 2.5,
			"PR-5: rc=2 E2 must stay ~+14 deg (not re-biased on late -28 deg drift), got ${rc2YawSlide[2] * RAD}",
		)

		// Cold reset must clear ALL slots cleanly
		est.onFullReset()
		assertFalse(est.copyCalEdgePriorForRcForTest(1, rc1YawSlide, rc1LockSlide), "PR-5: cold onFullReset must clear rc=1")
		assertFalse(est.copyCalEdgePriorForRcForTest(2, rc2YawSlide, rc2LockSlide), "PR-5: cold onFullReset must clear rc=2")
		assertEquals(-1, est.copyCalEdgePriorForTest(rc1YawSlide, rc1LockSlide), "PR-5: cold onFullReset must reset last slot to -1")
		est.releaseBuffers()
	}

	@Test
	fun testB1PrecomputedZpSvf4AndStreamTrackerToCacheExactParityWithGaps() {
		val est = BackgroundReferenceEstimator(startBackgroundWorker = false)
		try {
			// Build a 50 Hz signal with two real gap discontinuities (> 0.15 s), a short m=5 island (< 8),
			// and non-uniform jitter so both contiguous precomputed and multi-gap sub-segment paths are verified.
			val n = 601
			val tSec = DoubleArray(n)
			var t = 10.0
			for (i in 0 until n) {
				tSec[i] = t
				val step = when (i) {
					200 -> 0.40

					// gap #1
					205 -> 0.35

					// gap #2 creating a 5-sample island [201..205] (< 8 samples, >= 3 samples)
					else -> 0.02 + 0.002 * sin(i * 0.13)
				}
				t += step
			}
			val x = DoubleArray(n) { i ->
				val ti = tSec[i] - tSec[0]
				1.3 * sin(2.0 * PI * 0.7 * ti) + 0.45 * cos(2.0 * PI * 2.1 * ti + 0.3) + 0.15 * sin(2.0 * PI * 6.5 * ti)
			}

			// 1. Direct double-precision zpSVF4 + d2 parity against IkMath.zpSvf4AndAccel (both contiguous and gapped)
			val tContig = DoubleArray(300) { i -> 10.0 + i * 0.02 + 0.001 * sin(i * 0.21) }
			val xContig = DoubleArray(300) { i -> x[i] }
			val yContig = DoubleArray(300)
			val d2Contig = DoubleArray(300)
			assertTrue(est.runZpSvf4AndD2ForTest(tContig, xContig, BackgroundReferenceEstimator.SVF4_FC_HZ, BackgroundReferenceEstimator.GAP_RESET_S, yContig, d2Contig))
			val refContigY = DoubleArray(300)
			val refContigD2 = DoubleArray(300)
			IkMath.zpSvf4AndAccel(xContig, 300, 1, tContig, BackgroundReferenceEstimator.SVF4_FC_HZ, BackgroundReferenceEstimator.GAP_RESET_S, refContigY, refContigD2)
			var maxContigY = 0.0
			var maxContigD2 = 0.0
			for (i in 0 until 300) {
				maxContigY = max(maxContigY, abs(yContig[i] - refContigY[i]))
				maxContigD2 = max(maxContigD2, abs(d2Contig[i] - refContigD2[i]))
			}
			assertTrue(maxContigY < 1e-12, "B1 contiguous zpSVF4 parity must be < 1e-12, got $maxContigY")
			assertTrue(maxContigD2 < 1e-10, "B1 contiguous zpSVF4 d2 parity must be < 1e-10, got $maxContigD2")

			// Helper matching BackgroundReferenceEstimator's per-gap-subsegment reflection-padded zpSVF4
			// (mirrors forensic_reconstruct.py: split at dt > GAP_RESET_S, pad & filter each m >= 8
			// sub-segment independently, leave m < 8 islands unfiltered, then non-uniform central d2).
			fun refSubsegZpSvf4AndD2(
				tAll: DoubleArray,
				xAll: DoubleArray,
				d: Int,
				outY: DoubleArray,
				outD2: DoubleArray,
			) {
				val nAll = tAll.size
				var s = 0
				while (s < nAll) {
					var e = s + 1
					while (e < nAll) {
						val dt = tAll[e] - tAll[e - 1]
						if (dt <= 0.0 || dt > BackgroundReferenceEstimator.GAP_RESET_S) break
						e++
					}
					val m = e - s
					val tSub = DoubleArray(m) { k -> tAll[s + k] }
					val xSub = DoubleArray(m * d) { k -> xAll[s * d + k] }
					val ySub = DoubleArray(m * d)
					val d2Sub = DoubleArray(m * d)
					if (m >= 8) {
						IkMath.zpSvf4AndAccel(
							xSub,
							m,
							d,
							tSub,
							BackgroundReferenceEstimator.SVF4_FC_HZ,
							BackgroundReferenceEstimator.GAP_RESET_S,
							ySub,
							d2Sub,
						)
					} else {
						System.arraycopy(xSub, 0, ySub, 0, m * d)
						IkMath.centralDiff2NonUniform(ySub, m, d, tSub, BackgroundReferenceEstimator.GAP_RESET_S, d2Sub)
					}
					System.arraycopy(ySub, 0, outY, s * d, m * d)
					System.arraycopy(d2Sub, 0, outD2, s * d, m * d)
					s = e
				}
			}

			val yGap = DoubleArray(n)
			val d2Gap = DoubleArray(n)
			assertTrue(est.runZpSvf4AndD2ForTest(tSec, x, BackgroundReferenceEstimator.SVF4_FC_HZ, BackgroundReferenceEstimator.GAP_RESET_S, yGap, d2Gap))
			val refGapY = DoubleArray(n)
			val refGapD2 = DoubleArray(n)
			refSubsegZpSvf4AndD2(tSec, x, 1, refGapY, refGapD2)
			var maxGapY = 0.0
			var maxGapD2 = 0.0
			for (i in 0 until n) {
				maxGapY = max(maxGapY, abs(yGap[i] - refGapY[i]))
				maxGapD2 = max(maxGapD2, abs(d2Gap[i] - refGapD2[i]))
			}
			assertTrue(maxGapY < 1e-12, "B1 multi-gap zpSVF4 parity must be < 1e-12, got $maxGapY")
			assertTrue(maxGapD2 < 1e-10, "B1 multi-gap zpSVF4 d2 parity must be < 1e-10, got $maxGapD2")

			// 2. streamTrackerToCache 12-channel parity (3 accel + 9 rot mat elems, inline 2:1 d2) across gaps
			val accFlat = FloatArray(n * 3)
			val q3Flat = FloatArray(n * 3)
			val accRefIn = DoubleArray(n * 3)
			val rotRefIn = DoubleArray(n * 9)
			val m9 = DoubleArray(9)
			for (i in 0 until n) {
				val ti = tSec[i] - tSec[0]
				val ax = (0.8 * sin(1.7 * ti) + 0.3 * cos(3.9 * ti)).toFloat()
				val ay = (0.4 * cos(1.1 * ti)).toFloat()
				val az = (-0.6 * sin(2.3 * ti + 0.5)).toFloat()
				accFlat[i * 3 + 0] = ax
				accFlat[i * 3 + 1] = ay
				accFlat[i * 3 + 2] = az
				accRefIn[i * 3 + 0] = ax.toDouble()
				accRefIn[i * 3 + 1] = ay.toDouble()
				accRefIn[i * 3 + 2] = az.toDouble()

				val yaw = 0.9 * sin(0.8 * ti)
				val pitch = 0.35 * cos(1.3 * ti)
				val roll = 0.25 * sin(1.9 * ti + 0.4)
				val qY = Quaternion(cos(0.5 * yaw).toFloat(), 0f, sin(0.5 * yaw).toFloat(), 0f)
				val qX = Quaternion(cos(0.5 * pitch).toFloat(), sin(0.5 * pitch).toFloat(), 0f, 0f)
				val qZ = Quaternion(cos(0.5 * roll).toFloat(), 0f, 0f, sin(0.5 * roll).toFloat())
				val q = (qY * qX * qZ).unit()
				val sgn = if (q.w < 0f) -1f else 1f
				val qx = q.x * sgn
				val qy = q.y * sgn
				val qz = q.z * sgn
				q3Flat[i * 3 + 0] = qx
				q3Flat[i * 3 + 1] = qy
				q3Flat[i * 3 + 2] = qz
				val qw = sqrt(max(0.0, 1.0 - qx.toDouble() * qx - qy.toDouble() * qy - qz.toDouble() * qz))
				IkMath.quatToMat3(qx.toDouble(), qy.toDouble(), qz.toDouble(), qw, m9, 0)
				for (e in 0 until 9) rotRefIn[i * 9 + e] = m9[e]
			}
			val nCache = (n + 1) ushr 1
			val outCache = FloatArray(nCache * 12)
			assertEquals(nCache, est.runStreamTrackerToCacheForTest(tSec, accFlat, q3Flat, slot = 2, outCache12 = outCache))
			val refAccY = DoubleArray(n * 3)
			val refAccD2 = DoubleArray(n * 3)
			val refRotY = DoubleArray(n * 9)
			val refRotD2 = DoubleArray(n * 9)
			refSubsegZpSvf4AndD2(tSec, accRefIn, 3, refAccY, refAccD2)
			refSubsegZpSvf4AndD2(tSec, rotRefIn, 9, refRotY, refRotD2)
			var maxAccDiff = 0.0
			var maxKfDiff = 0.0
			for (j in 0 until nCache) {
				val i50 = j shl 1
				for (c in 0 until 3) {
					maxAccDiff = max(maxAccDiff, abs(outCache[j * 12 + c].toDouble() - refAccY[i50 * 3 + c]))
				}
				for (e in 0 until 9) {
					maxKfDiff = max(maxKfDiff, abs(outCache[j * 12 + 3 + e].toDouble() - refRotD2[i50 * 9 + e]))
				}
			}
			assertTrue(maxAccDiff < 2e-6, "B1 streamTrackerToCache accel parity must be < 2e-6 (float32), got $maxAccDiff")
			assertTrue(maxKfDiff < 5e-4, "B1 streamTrackerToCache k_f d2 parity must be < 5e-4 (float32), got $maxKfDiff")
			assertTrue(
				est.allocatedArenaBytes() <= BackgroundReferenceEstimator.MAX_ARENA_BYTES,
				"B1 must keep Arena <= 6.50 MiB, got ${est.allocatedArenaBytes()}",
			)
		} finally {
			est.releaseBuffers()
		}
	}

	@Test
	fun testPerArmControllerBgFusionHandoffHoldAndSuppression() {
		val strap = OnlineTrackerPositionEstimator()
		val ah = AutoHeadingRecovery(strap)
		ah.setEnabledState(true)
		ah.setActiveTopologyForTest(waist = true, leftArm = true, rightArm = true)

		// Seed initial online applied yaw (like Equalize W2: L_UA = -20.0 deg, R_UA = +10.0 deg, CHEST = +5.0 deg)
		val seedYaw = DoubleArray(9)
		seedYaw[IkDefaults.IMU_CHEST] = 5.0
		seedYaw[IkDefaults.IMU_L_UA] = -20.0
		seedYaw[IkDefaults.IMU_R_UA] = 10.0
		ah.setAppliedYawDegForTest(seedYaw)
		ah.setTargetSafeDegForTest(DoubleArray(9) { 0.0 })

		val bgRes = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			valid = true
			solveSeq = 1L
			rc = ah.currentRc
			mountEpoch = strap.currentMountEpoch
			tPubSec = 100.0
			tSolveSec = 105.0
			hasLeftArm = true
			hasRightArm = true
			for (k in 0 until 7) {
				psiBgDeg[k] = 25.0
				sigmaBgDeg[k] = 2.0
				obsState[k] = BackgroundReferenceEstimator.OBS_OBSERVED
				lsPub9x9[k * 9 + k] = 4000.0
			}
			// Only L_UA (bit 0) is controller-active; R_UA stays unanchored pure-IMU; minEigBg[6,7] = 0.0!
			armCtrlActiveMask = 1
			psiBgDeg[IkDefaults.IMU_L_UA] = -22.0
			sigmaBgDeg[IkDefaults.IMU_L_UA] = 4.5
			obsState[IkDefaults.IMU_L_UA] = BackgroundReferenceEstimator.OBS_OBSERVED
			lsPub9x9[IkDefaults.IMU_L_UA * 9 + IkDefaults.IMU_L_UA] = 160.0
			psiBgDeg[IkDefaults.IMU_R_UA] = 30.0
			sigmaBgDeg[IkDefaults.IMU_R_UA] = 90.0
			obsState[IkDefaults.IMU_R_UA] = BackgroundReferenceEstimator.OBS_UNOBSERVABLE
			for (e in 0 until 6) minEigBg[e] = 50.0
			minEigBg[6] = 0.0
			minEigBg[7] = 0.0
			minEigBg[8] = 50.0
		}

		// 1. Standing (svfBandOk=false, like 023041 Equalize W2) + high svfNodeInfo[7]=500:
		//    - L_UA anchors with bumpless conservation handoff (0.000 deg pose step)
		//    - Body slots 0..6 stay strictly 0.000000 deg HOLD
		//    - R_UA stays unanchored & untouched
		val sni = DoubleArray(9) { 500.0 }
		ah.setCouplingForBgTest(svfBandOk = false, pausedPosture = false, svfNodeInfo9 = sni, uprightFrac = 1.0, seated = false)
		val dtS = 0.02
		val beforeL = ah.getAppliedYawDeg(IkDefaults.IMU_L_UA)
		assertTrue(ah.stepBackgroundHeadingFusion(bgRes, nowSec = 100.0, dtS = dtS), "L_UA controller fusion must step while standing (svfBandOk=false)")
		val afterFirstTickL = ah.getAppliedYawDeg(IkDefaults.IMU_L_UA)
		assertTrue(abs(afterFirstTickL - beforeL) <= 0.02, "Bumpless conservation handoff must have zero pose jump, got $beforeL -> $afterFirstTickL")
		assertEquals(0.0, ah.getOnlineAppliedYawDegCopyForTest()[IkDefaults.IMU_L_UA], 1e-12, "Conservation handoff must zero onlineAppliedYawDeg[L_UA]")
		assertTrue(ah.isArmCtrlAnchoredForTest(0), "L_UA must be marked armCtrlAnchored")
		assertFalse(ah.isArmCtrlAnchoredForTest(1), "R_UA must remain unanchored (independent)")
		assertEquals(5.0, ah.getAppliedYawDeg(IkDefaults.IMU_CHEST), 0.0, "Standing holdGate must hold CHEST at 0.000000 deg bleed")
		assertEquals(10.0, ah.getAppliedYawDeg(IkDefaults.IMU_R_UA), 0.0, "Unanchored R_UA must stay untouched by L_UA controller fusion")

		// 2. Upright standing (svfBandOk=false) + sideways gaze (bgSidewaysGazeActive=true):
		//    L_UA converges cleanly to 100% of -22.0 deg (bgLiveDiag[7]=0 -> zero 20-25% shrink!), while CHEST holds!
		ah.setCouplingForBgTest(
			svfBandOk = false,
			pausedPosture = false,
			svfNodeInfo9 = sni,
			uprightFrac = 1.0,
			seated = false,
			sidewaysGaze = true,
			liveSidewaysGaze = true,
		)
		for (step in 1 until 600) {
			assertTrue(ah.stepBackgroundHeadingFusion(bgRes, nowSec = 100.0 + step * dtS, dtS = dtS))
		}
		assertEquals(-22.0, ah.getAppliedYawDeg(IkDefaults.IMU_L_UA), 0.15, "bgLiveDiag[7]=0 must converge to full psiBgDeg=-22.0 deg during sideways gaze")
		assertEquals(5.0, ah.getAppliedYawDeg(IkDefaults.IMU_CHEST), 0.0, "Sideways gaze holdGate must keep CHEST at 0.000000 deg bleed")

		// 2b. KPI-7 non_upright_hold posture gate: seated (wasInSeatedMode=true) AND kneeling/lying (pausedPosture=true / !liveUprightNow)
		//     must HOLD bgDeltaDeg[7..8] at exact 0.000000 deg bleed while preserving armCtrlAnchored!
		val bgShiftNonUp = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			copyFrom(bgRes)
			solveSeq = 10L
			psiBgDeg[IkDefaults.IMU_L_UA] = -40.0
		}
		val lBeforeSeated = ah.getAppliedYawDeg(IkDefaults.IMU_L_UA)
		val bgBeforeSeated = ah.getBgDeltaDegCopyForTest()[IkDefaults.IMU_L_UA]
		ah.setCouplingForBgTest(svfBandOk = false, pausedPosture = false, svfNodeInfo9 = sni, uprightFrac = 1.0, seated = true)
		for (step in 0 until 150) {
			assertFalse(
				ah.stepBackgroundHeadingFusion(bgShiftNonUp, nowSec = 112.0 + step * dtS, dtS = dtS),
				"Seated mode must HOLD controller arm bg fusion (KPI-7 non_upright_hold)",
			)
		}
		assertEquals(bgBeforeSeated, ah.getBgDeltaDegCopyForTest()[IkDefaults.IMU_L_UA], 0.0, "Seated mode must have 0.000000 deg bgDelta bleed on L_UA")
		assertEquals(lBeforeSeated, ah.getAppliedYawDeg(IkDefaults.IMU_L_UA), 0.0, "Seated mode must hold applied L_UA at 0.000000 deg bleed")
		assertTrue(ah.isArmCtrlAnchoredForTest(0), "Seated posture HOLD must preserve armCtrlAnchored[0]")

		ah.setCouplingForBgTest(svfBandOk = false, pausedPosture = true, svfNodeInfo9 = sni, uprightFrac = 0.0, seated = false)
		for (step in 0 until 150) {
			assertFalse(
				ah.stepBackgroundHeadingFusion(bgShiftNonUp, nowSec = 115.0 + step * dtS, dtS = dtS),
				"Non-upright posture (!liveUprightNow / pausedPosture) must HOLD controller arm bg fusion",
			)
		}
		assertEquals(bgBeforeSeated, ah.getBgDeltaDegCopyForTest()[IkDefaults.IMU_L_UA], 0.0, "Non-upright posture must have 0.000000 deg bgDelta bleed on L_UA")
		assertTrue(ah.isArmCtrlAnchoredForTest(0), "Non-upright posture HOLD must preserve armCtrlAnchored[0]")

		// 3. Walking (svfBandOk=true): online MHE target=0.0 must be SUPPRESSED on anchored L_UA, while unanchored R_UA still responds!
		ah.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = sni, uprightFrac = 1.0, seated = false)
		val lBeforeWalk = ah.getAppliedYawDeg(IkDefaults.IMU_L_UA)
		val rBeforeWalk = ah.getAppliedYawDeg(IkDefaults.IMU_R_UA)
		for (step in 0 until 200) {
			ah.stepMheDtForTest(dtS)
			assertTrue(ah.stepBackgroundHeadingFusion(bgRes, nowSec = 118.0 + step * dtS, dtS = dtS))
		}
		assertEquals(0.0, ah.getOnlineAppliedYawDegCopyForTest()[IkDefaults.IMU_L_UA], 1e-12, "Anchored L_UA must suppress online MHE fight")
		assertEquals(-22.0, ah.getAppliedYawDeg(IkDefaults.IMU_L_UA), 0.10, "Anchored L_UA must hold -22.0 deg during walking with sni=500")
		assertTrue(ah.getAppliedYawDeg(IkDefaults.IMU_R_UA) < rBeforeWalk - 1.0, "Unanchored R_UA must continue pure-IMU MHE toward 0.0 deg")
		assertTrue(abs(lBeforeWalk - ah.getAppliedYawDeg(IkDefaults.IMU_L_UA)) < 0.25)

		// 4. Temporary controller drop (armCtrlActiveMask 1 -> 0):
		//    (a) While CHEST remains credible (!chestLost), Subsystem 1 continuous persistence coasts toward the
		//        established -22.0 deg target and ignores dropped bgDrop.psi=+40.0 and online target=+35.0 (0 bleed).
		//    (b) Once CHEST loses credibility (sigmaBgDeg[CHEST] > 15.0 -> chestLost), persistence clears and L_UA holds at exact 0.000000 deg bleed!
		val bgDrop = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			copyFrom(bgRes)
			solveSeq = 2L
			armCtrlActiveMask = 0
			psiBgDeg[IkDefaults.IMU_L_UA] = 40.0
			lsPub9x9[IkDefaults.IMU_L_UA * 9 + IkDefaults.IMU_L_UA] = 0.0
			obsState[IkDefaults.IMU_L_UA] = BackgroundReferenceEstimator.OBS_UNOBSERVABLE
		}
		val lHeld = ah.getAppliedYawDeg(IkDefaults.IMU_L_UA)
		ah.setTargetSafeDegForTest(DoubleArray(9) { 35.0 })
		for (step in 0 until 200) {
			ah.stepMheDtForTest(dtS)
			ah.stepBackgroundHeadingFusion(bgDrop, nowSec = 122.0 + step * dtS, dtS = dtS)
		}
		val lAfterPersist = ah.getAppliedYawDeg(IkDefaults.IMU_L_UA)
		assertTrue(
			lAfterPersist in -22.05..lHeld,
			"Dropped controller with credible CHEST must persist toward -22.0 deg with zero bleed toward +40/+35/0, before=$lHeld after=$lAfterPersist",
		)
		val bgChestLost = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			copyFrom(bgDrop)
			solveSeq = 3L
			sigmaBgDeg[IkDefaults.IMU_CHEST] = 20.0
		}
		for (step in 0 until 100) {
			ah.stepMheDtForTest(dtS)
			ah.stepBackgroundHeadingFusion(bgChestLost, nowSec = 126.0 + step * dtS, dtS = dtS)
		}
		assertEquals(lAfterPersist, ah.getAppliedYawDeg(IkDefaults.IMU_L_UA), 0.0, "Dropped controller after CHEST loss must HOLD at exact 0.000000 deg bleed")

		// 5. onYawReset() clears armCtrlAnchored and rejects stale rc
		ah.onYawReset()
		assertFalse(ah.isArmCtrlAnchoredForTest(0), "onYawReset must clear armCtrlAnchored[0]")
		assertFalse(ah.stepBackgroundHeadingFusion(bgRes, nowSec = 126.0, dtS = dtS), "Stale rc must be rejected after onYawReset")
	}

	/**
	 * Tier 1 (parallel-safe, < 1 s): Verifies live BackgroundRef-Worker throttled free-run cadence:
	 * - `STRIDE_S == 15.0 s` floor (no solve before 15.0 s elapsed since anchor / previous solve start),
	 * - Under CPU lag (a paced solve lasting 22.0 s > 15.0 s), the next solve starts immediately upon
	 *   completion anchored to the actual start timestamp (ZERO catch-up burst),
	 * - After the lagged solve finishes, a full 15.0 s floor is enforced before the subsequent solve.
	 */
	@Test
	fun testLiveWorkerThrottledFreeRunFloorAndZeroCatchUp() {
		assertEquals(15.0, BackgroundReferenceEstimator.STRIDE_S, 1e-12, "Default minStrideS floor must be 15.0 s")
		val est = BackgroundReferenceEstimator(
			startBackgroundWorker = true,
			pacerBudgetNs = 2_000_000L,
			pacerParkNs = 500_000L,
			pacerCheckStride = 64,
		)
		est.runMountingPass = false
		est.runArmFixB = false
		val rig = SyntheticRig()
		val baseNs = 10_000_000_000L
		val dtS = 0.02

		fun waitForSolves(target: Long, timeoutMs: Long = 3000L): Boolean {
			val deadline = System.nanoTime() + timeoutMs * 1_000_000L
			while (System.nanoTime() < deadline) {
				if (est.getSnapshot().solvesCompleted >= target) return true
				Thread.sleep(5L)
			}
			return est.getSnapshot().solvesCompleted >= target
		}

		try {
			est.startWorker()
			// 1. Feed 10.0 s (< 15.0 s floor): worker must stay idle (0 solves).
			var tCurS = 0.0
			feedSyntheticDuration(est, rig, tStartS = tCurS, durationS = 10.0, dtS = dtS, mode = 0, baseNs = baseNs)
			tCurS += 10.0
			Thread.sleep(60L)
			assertEquals(0L, est.getSnapshot().solvesCompleted, "No solve may launch before minStrideS = 15.0 s floor")

			// 2. Advance past 15.0 s (to 15.5 s): Solve #1 must launch and complete.
			feedSyntheticDuration(est, rig, tStartS = tCurS, durationS = 5.5, dtS = dtS, mode = 0, baseNs = baseNs)
			tCurS += 5.5
			assertTrue(waitForSolves(1L), "Solve #1 must complete once elapsed >= 15.0 s")
			val solve1StartNs = est.getLastSolveStartNsForTest()
			assertTrue(solve1StartNs >= baseNs + 15_000_000_000L, "Solve #1 start must be >= base + 15.0 s")

			// 3. Pause Solve #2 mid-flight via onBeforePriorCommitForTest while pose thread advances 22.0 s (CPU lag).
			val solve2Entered = CountDownLatch(1)
			val solve2Release = CountDownLatch(1)
			est.onBeforePriorCommitForTest = {
				est.onBeforePriorCommitForTest = null
				solve2Entered.countDown()
				solve2Release.await(5L, TimeUnit.SECONDS)
			}
			// Advance 15.5 s to t = 31.0 s -> triggers Solve #2.
			feedSyntheticDuration(est, rig, tStartS = tCurS, durationS = 15.5, dtS = dtS, mode = 0, baseNs = baseNs)
			tCurS += 15.5
			assertTrue(solve2Entered.await(3L, TimeUnit.SECONDS), "Solve #2 must launch once elapsed >= 15.0 s")
			val solve2StartNs = est.getLastSolveStartNsForTest()
			assertTrue(
				solve2StartNs - solve1StartNs >= 15_000_000_000L,
				"Solve #2 start must respect 15.0 s floor after Solve #1",
			)

			// Simulate 22.0 s of CPU lag while Solve #2 is in flight (t: 31.0 -> 53.0 s).
			val lastLagNs = feedSyntheticDuration(
				est,
				rig,
				tStartS = tCurS,
				durationS = 22.0,
				dtS = dtS,
				mode = 0,
				baseNs = baseNs,
			)
			tCurS += 22.0
			solve2Release.countDown()

			// Solve #2 finishes with elapsed = 22.0 s >= 15.0 s -> Solve #3 must launch immediately!
			assertTrue(waitForSolves(3L), "Solve #3 must launch immediately after 22 s CPU-lagged Solve #2")
			val solve3StartNs = est.getLastSolveStartNsForTest()
			assertEquals(
				lastLagNs,
				solve3StartNs,
				"Solve #3 must anchor to actual post-lag timestamp (zero catch-up)",
			)

			// 4. Advance only 10.0 s after Solve #3 (t: 53.0 -> 63.0 s): ZERO catch-up burst allowed!
			feedSyntheticDuration(est, rig, tStartS = tCurS, durationS = 10.0, dtS = dtS, mode = 0, baseNs = baseNs)
			tCurS += 10.0
			Thread.sleep(80L)
			assertEquals(
				3L,
				est.getSnapshot().solvesCompleted,
				"Zero catch-up: Solve #4 must NOT fire before full 15.0 s after Solve #3 start",
			)

			// 5. Advance another 6.0 s (total 16.0 s >= 15.0 s since Solve #3 start): Solve #4 fires.
			feedSyntheticDuration(est, rig, tStartS = tCurS, durationS = 6.0, dtS = dtS, mode = 0, baseNs = baseNs)
			assertTrue(waitForSolves(4L), "Solve #4 must launch once full 15.0 s elapses after Solve #3")
			val solve4StartNs = est.getLastSolveStartNsForTest()
			assertTrue(
				solve4StartNs - solve3StartNs >= 15_000_000_000L,
				"Solve #4 must honor >= 15.0 s floor from Solve #3 start",
			)
		} finally {
			est.onBeforePriorCommitForTest = null
			est.shutdown()
		}
	}

	/**
	 * Tier 1 (parallel-safe, < 2 s): Verifies variable CPU-lag cadence invariance (`15 / 16 / 40 s` gaps):
	 * - `lastExitedTSec` advances monotonically with `t_next(k) <= t_w0(k+1)` (zero double-counting),
	 * - `causalStandHmdY` uses true `dt`-invariant `exp(-dt / STAND_Y_TAU_S)` EMA across variable gaps,
	 * - Zero NaNs/Infs in all published arrays and accurate upright heading agreement vs fixed 15 s cadence.
	 */
	@Test
	fun testVariableCpuLagCadenceInvarianceZeroDoubleCountingAndZeroNans() {
		val dtS = 0.02
		val totalDurS = 380.0
		val baseNs = 50_000_000_000L
		val lagScheduleS = doubleArrayOf(15.0, 16.0, 40.0, 15.0, 22.0, 15.0, 40.0, 16.0)

		fun runSchedule(fixedStride: Boolean): Pair<BackgroundReferenceEstimator, BackgroundReferenceEstimator.BackgroundReferenceResult> {
			val est = BackgroundReferenceEstimator(startBackgroundWorker = false)
			est.runMountingPass = true
			est.runArmFixB = true
			est.runArmCh2 = true
			val rig = SyntheticRig()
			rig.psiDriftDeg[IkDefaults.IMU_HIP] = 12.0
			rig.psiDriftDeg[IkDefaults.IMU_CHEST] = -10.0
			rig.psiDriftDeg[IkDefaults.IMU_L_THIGH] = 8.0
			rig.psiDriftDeg[IkDefaults.IMU_R_THIGH] = -9.0
			rig.psiDriftDeg[IkDefaults.IMU_L_UA] = 15.0
			rig.psiDriftDeg[IkDefaults.IMU_R_UA] = -14.0
			val allFresh = BooleanArray(9) { true }

			var tCurS = 0.0
			var schedIdx = 0
			var nextSolveS = BackgroundReferenceEstimator.STRIDE_S
			var prevExitedT = -1e9
			val totalSteps = (totalDurS / dtS).toInt()
			for (step in 0 until totalSteps) {
				tCurS = step * dtS
				val nowNs = baseNs + (tCurS * 1e9).toLong()
				rig.sample(tCurS, mode = 0, armMode = 1)
				// Small standing height shift after t = 180 s to exercise dt-invariant causalStandHmdY EMA
				if (tCurS >= 180.0) {
					rig.pHmd[1] += 0.06
				}
				est.ingestDirect(
					nowNs = nowNs,
					qImuXyzw9x4 = rig.qImu,
					aWorld9x3 = rig.aWorld,
					pHmd3 = rig.pHmd,
					qHmdXyzw4 = rig.qHmd,
					fresh9 = allFresh,
					natOk = true,
					pLeftHand3 = rig.pLeftHand,
					lHandOk = true,
					pRightHand3 = rig.pRightHand,
					rHandOk = true,
					mode6T = false,
					hasLeftArm = true,
					hasRightArm = true,
					pauseFlag = false,
				)
				if (tCurS >= nextSolveS) {
					val tWinStartCur = max(0.0, tCurS - BackgroundReferenceEstimator.WINDOW_S)
					if (prevExitedT > -1e8) {
						assertTrue(
							prevExitedT <= tWinStartCur + 0.05,
							"Zero double-counting: prev lastExitedTSec=$prevExitedT must be <= next window start $tWinStartCur",
						)
					}
					assertTrue(est.solveWindowSyncForReplay(nowNs, publishDelayS = 0.0), "Solve at t=$tCurS must succeed")
					est.advanceReplayPublish(nowNs)
					val exitedAfter = est.getLastExitedTSecForTest()
					assertTrue(exitedAfter >= prevExitedT - 1e-9, "lastExitedTSec must be monotonic")
					prevExitedT = exitedAfter
					val gap = if (fixedStride) {
						BackgroundReferenceEstimator.STRIDE_S
					} else {
						lagScheduleS[schedIdx++ % lagScheduleS.size]
					}
					nextSolveS = tCurS + gap
				}
			}
			// Final solve at exact same end timestamp t = totalDurS for apples-to-apples comparison
			val endNs = baseNs + (totalDurS * 1e9).toLong()
			assertTrue(est.solveWindowSyncForReplay(endNs, publishDelayS = 0.0))
			est.advanceReplayPublish(endNs)
			val res = BackgroundReferenceEstimator.BackgroundReferenceResult()
			res.copyFrom(est.getLatestResult())
			return est to res
		}

		val (estFixed, resFixed) = runSchedule(fixedStride = true)
		val (estVar, resVar) = runSchedule(fixedStride = false)

		assertTrue(resFixed.valid && resVar.valid, "Both fixed 15 s and variable 15/16/40 s schedules must publish valid results")
		assertTrue(
			estFixed.totalAllocatedBytes() <= BackgroundReferenceEstimator.MAX_ARENA_BYTES,
			"Arena + publish bytes must stay <= 6.50 MiB, got ${estFixed.totalAllocatedBytes()}",
		)

		// Zero NaNs / Infs across all published arrays
		for (k in 0 until IkDefaults.NUM_IMUS) {
			assertTrue(resVar.psiBgDeg[k].isFinite(), "psiBgDeg[$k] must be finite")
			assertTrue(resVar.sigmaBgDeg[k].isFinite(), "sigmaBgDeg[$k] must be finite")
		}
		for (k in 0 until BackgroundReferenceEstimator.MOUNT_SLOTS) {
			assertTrue(resVar.mBgDeg[k].isFinite(), "mBgDeg[$k] must be finite")
			assertTrue(resVar.mountFisher[k].isFinite(), "mountFisher[$k] must be finite")
		}
		for (v in resVar.lsPub9x9) assertTrue(v.isFinite(), "lsPub9x9 must be finite")
		for (edgeU in resVar.uBg) {
			for (v in edgeU) assertTrue(v.isFinite(), "uBg must be finite")
		}
		for (v in resVar.uWinBg) assertTrue(v.isFinite(), "uWinBg must be finite")
		for (v in resVar.armCtrlDeffM) assertTrue(v.isFinite(), "armCtrlDeffM must be finite")
		for (v in resVar.armCtrlSigmaDeg) assertTrue(v.isFinite(), "armCtrlSigmaDeg must be finite")

		// dt-invariant causalStandHmdY EMA must agree closely between fixed 15 s and variable 15/16/40 s lag
		val standDiffM = abs(estFixed.getCausalStandHmdYForTest() - estVar.getCausalStandHmdYForTest())
		assertTrue(
			standDiffM < 0.015,
			"dt-invariant causalStandHmdY EMA must agree across 15 s vs 15/16/40 s schedules, diff=$standDiffM m",
		)

		// Heading agreement across all 7 body/leg slots under variable CPU lag
		for (k in 0 until 7) {
			val diffDeg = abs(IkMath.wrapDeg(resFixed.psiBgDeg[k] - resVar.psiBgDeg[k]))
			assertTrue(
				diffDeg < 1.5,
				"Slot $k heading must stay invariant across 15 s vs 15/16/40 s CPU lag, diff=$diffDeg deg",
			)
		}

		// Fix B (armMode = 1) cadence invariance: armCtrlDeffM, arm heading, and ch2M EMA under 15 s vs 15/16/40 s lag
		assertEquals(3, resFixed.armCtrlActiveMask, "Fixed 15 s schedule must activate both arms under armMode=1")
		assertEquals(3, resVar.armCtrlActiveMask, "Variable 15/16/40 s schedule must activate both arms under armMode=1")
		val ch2RadF = DoubleArray(2)
		val ch2ValF = DoubleArray(2)
		val ch2NF = DoubleArray(2)
		val ch2TF = DoubleArray(2)
		val ch2RadV = DoubleArray(2)
		val ch2ValV = DoubleArray(2)
		val ch2NV = DoubleArray(2)
		val ch2TV = DoubleArray(2)
		assertTrue(estFixed.copyArmCh2MForTest(ch2RadF, ch2ValF, ch2NF, ch2TF))
		assertTrue(estVar.copyArmCh2MForTest(ch2RadV, ch2ValV, ch2NV, ch2TV))
		for (side in 0 until 2) {
			val armSlot = 7 + side
			val dEffDiff = abs(resFixed.armCtrlDeffM[side] - resVar.armCtrlDeffM[side])
			assertTrue(
				dEffDiff < 0.03f,
				"Side $side armCtrlDeffM must stay invariant across 15 s vs 15/16/40 s lag, fixed=${resFixed.armCtrlDeffM[side]} var=${resVar.armCtrlDeffM[side]}",
			)
			val armYawDiff = abs(IkMath.wrapDeg(resFixed.psiBgDeg[armSlot] - resVar.psiBgDeg[armSlot]))
			assertTrue(
				armYawDiff < 2.5,
				"Side $side arm yaw must stay invariant across 15 s vs 15/16/40 s lag, diff=$armYawDiff deg",
			)
			assertTrue(ch2RadF[side].isFinite() && ch2RadV[side].isFinite(), "Side $side ch2M must be finite")
			if (ch2ValF[side] > 0.5 && ch2ValV[side] > 0.5) {
				assertTrue(ch2TF[side] > 0.0 && ch2TV[side] > 0.0, "Side $side ch2M timestamp must be recorded")
				val ch2DiffDeg = abs(IkMath.wrapRad(ch2RadF[side] - ch2RadV[side])) * RAD
				assertTrue(
					ch2DiffDeg < 3.0,
					"Side $side ch2M EMA must stay invariant across 15 s vs 15/16/40 s lag, diff=$ch2DiffDeg deg",
				)
			}
		}

		// Sanitize NaN / sub-1.0 s solveStrideS cleanly (falls back to STRIDE_S / 1.0 s)
		estVar.solveStrideS = Double.NaN
		val nanNs = baseNs + ((totalDurS + 1.0) * 1e9).toLong()
		assertTrue(estVar.solveWindowSyncForReplay(nanNs, publishDelayS = 0.0), "NaN solveStrideS must sanitize cleanly")
		assertTrue(estVar.getLastExitedTSecForTest().isFinite(), "lastExitedTSec must stay finite under NaN solveStrideS")
	}

	/**
	 * Fix #3 Relative-to-Parent `z_fb` Slip Check: exact relative variance identity.
	 * Invariant: `marginalRelVar9x9` matches `(e_k - e_p)^T (sym(L) + 1e-4 I)^-1 (e_k - e_p)` to `< 1e-6`
	 * across both 9T and 6T, and stays tight under weak room-anchor precision.
	 * Tier 1 (pure logic, parallel-safe, zero shared state; 1 core, < 16 MB RAM).
	 */
	@Test
	fun testRelativeVarianceIdentityAndWeakAnchorInvariance() {
		val est = BackgroundReferenceEstimator(startBackgroundWorker = false)
		val workA = DoubleArray(81)
		val workL = DoubleArray(81)
		val workInv = DoubleArray(81)
		val scratch9 = DoubleArray(9)
		val outRel = DoubleArray(9)
		val outAbs = DoubleArray(9)

		// Deterministic pseudo-random dense SPD matrix with mild asymmetry
		val rng = java.util.Random(20261208L)
		val r = DoubleArray(81) { rng.nextGaussian() }
		val lDense = DoubleArray(81)
		for (i in 0 until 9) {
			for (j in 0 until 9) {
				var s = if (i == j) 2.5 else 0.0
				for (k in 0 until 9) s += r[k * 9 + i] * r[k * 9 + j]
				lDense[i * 9 + j] = s + 1e-6 * (rng.nextGaussian() - 0.5)
			}
		}

		fun exactRelVarRef(lArr: DoubleArray, k: Int, p: Int): Double {
			val aSym = DoubleArray(81)
			for (i in 0 until 9) {
				for (j in 0 until 9) {
					aSym[i * 9 + j] = 0.5 * (lArr[i * 9 + j] + lArr[j * 9 + i])
				}
				aSym[i * 9 + i] += 1e-4
			}
			val rhs = DoubleArray(9)
			rhs[k] = 1.0
			rhs[p] = -1.0
			val sol = DoubleArray(9)
			val chol = DoubleArray(81)
			assertTrue(IkMath.solveSpdCholeskyInPlace(9, aSym, rhs, sol, chol))
			return sol[k] - sol[p]
		}

		for (mode6T in booleanArrayOf(false, true)) {
			est.marginalRelVar9x9(lDense, 0, mode6T, outRel, workA, workL, workInv, scratch9)
			for (k in 0 until 9) {
				val p = slipRefNode(k, mode6T)
				val ref = exactRelVarRef(lDense, k, p)
				assertTrue(abs(outRel[k] - ref) < 1e-6, "mode6T=$mode6T k=$k got=${outRel[k]} ref=$ref")
				assertTrue(outRel[k] >= 0.0, "relative variance must be non-negative")
			}

			// Weak room anchor on CHEST(2) + strong internal edges
			val lChain = DoubleArray(81)
			lChain[2 * 9 + 2] += 1.0
			val activeEdges = if (mode6T) intArrayOf(2, 3, 4, 5, 8) else intArrayOf(0, 1, 2, 3, 4, 5, 6, 7, 8)
			for (e in activeEdges) {
				val u = BackgroundReferenceEstimator.EDGE_PARENT[e]
				val v = BackgroundReferenceEstimator.EDGE_CHILD[e]
				lChain[u * 9 + u] += 200.0
				lChain[v * 9 + v] += 200.0
				lChain[u * 9 + v] -= 200.0
				lChain[v * 9 + u] -= 200.0
			}
			est.marginalRelVar9x9(lChain, 0, mode6T, outRel, workA, workL, workInv, scratch9)
			est.marginalVar9x9(lChain, 0, outAbs, workA, workL, scratch9)
			val activeSlots = if (mode6T) intArrayOf(0, 2, 3, 4, 5, 6) else intArrayOf(0, 1, 2, 3, 4, 5, 6, 7, 8)
			for (k in activeSlots) {
				val p = slipRefNode(k, mode6T)
				val ref = exactRelVarRef(lChain, k, p)
				assertTrue(abs(outRel[k] - ref) < 1e-6, "chain mode6T=$mode6T k=$k got=${outRel[k]} ref=$ref")
				assertTrue(outAbs[k] > 0.5, "expected large absolute var under weak anchor, got ${outAbs[k]}")
				assertTrue(outRel[k] < 0.02, "expected tight relative var, got ${outRel[k]}")
			}
		}
	}

	/**
	 * Fix #3 Relative-to-Parent `z_fb` Slip Check: common-mode swing immunity & strict single-tracker attribution.
	 * Invariant:
	 *  - Common-mode `-12 deg` HMD->CHEST swing applied rigidly across all body trackers yields `slipCount == 0`
	 *    in both 6T and 9T (smoother grid + end-to-end synthetic rig).
	 *  - Single-tracker `+18 deg` slip on CHEST(2), HIP(0), R_TH(4), L_SH(5) (both with `0 deg` and `-12 deg`
	 *    common-mode swing) sets `segSlipFound[k] == true` strictly on the slipped tracker (`0` collateral triggers).
	 *  - Wrap-around (`+/-180 deg`) attribution and `step_persist_rel` transient veto match Python 1-to-1.
	 * Tier 1 (pure logic, parallel-safe, zero shared state; <= 6 worker threads, < 64 MB RAM).
	 */
	@Test
	fun testRelativeSlipCheckCommonModeImmunityAndStrictSingleTrackerBlame() {
		fun runSmootherGridCase(
			mode6T: Boolean,
			commonDeg: Double,
			slipSlot: Int = -1,
			slipDeg: Double = 0.0,
			transientRevertKnots: Int = 0,
			baseDeg: Double = 0.0,
		): Pair<Int, BooleanArray> {
			val est = BackgroundReferenceEstimator(startBackgroundWorker = false)
			val a = est.prepareArenaForTest(useAppliedArmState = false)
			val mLen = 120
			val stepKnot = 60
			a.segValid[0] = true
			a.segGridOff[0] = 0
			a.segGridLen[0] = mLen
			a.segTSess0[0] = 0.0
			a.segRc[0] = 0
			a.segRstType[0] = BackgroundReferenceEstimator.ResetType.START.code
			a.segAtRcStart[0] = false
			a.segSlipFound.fill(false)

			val activeSlots = if (mode6T) intArrayOf(0, 2, 3, 4, 5, 6) else intArrayOf(0, 1, 2, 3, 4, 5, 6, 7, 8)
			val activeEdges = if (mode6T) intArrayOf(2, 3, 4, 5, 8) else intArrayOf(0, 1, 2, 3, 4, 5, 6, 7, 8)
			val qStep = BackgroundReferenceEstimator.Q_ACT_VAR * BackgroundReferenceEstimator.GRID_STEP_S

			for (lm in 0 until mLen) {
				a.gridTG[lm] = (0.5 + lm) * BackgroundReferenceEstimator.GRID_STEP_S
				val wo = lm * BackgroundReferenceEstimator.GRID_LOCW_STRIDE
				for (i in 0 until BackgroundReferenceEstimator.GRID_LOCW_STRIDE) a.gridLocW[wo + i] = 0.0
				a.gridLocW[wo] = 120.0
				for (e in activeEdges) a.gridLocW[wo + 1 + e] = 180.0
				val bo = lm * BackgroundReferenceEstimator.GRID_BYTE_STRIDE
				for (i in 0 until BackgroundReferenceEstimator.GRID_BYTE_STRIDE) a.gridByte[bo + i] = 0
				a.gridByte[bo + BackgroundReferenceEstimator.GB_WIN_ACT] = 1
				for (k in activeSlots) a.gridByte[bo + BackgroundReferenceEstimator.GB_OBSLOC + k] = 1
				val vo = lm * BackgroundReferenceEstimator.GRID_VEC64_STRIDE
				val inStep = lm >= stepKnot && (transientRevertKnots <= 0 || lm < stepKnot + transientRevertKnots)
				for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
					a.gridVec64[vo + BackgroundReferenceEstimator.GV_QDIAG + k] = qStep
					var deg = baseDeg
					if (inStep) {
						deg += commonDeg
						if (k == slipSlot) deg += slipDeg
					}
					a.gridVec64[vo + BackgroundReferenceEstimator.GV_THLOC + k] = IkMath.wrapRad(deg * DEG)
				}
			}

			est.runFbPassesSingleSeg(
				a,
				segIdx = 0,
				isResetAnchor = false,
				useYawPrior = false,
				saveDiag = true,
				captureExitPrior = false,
				tNextStartSess = 1e9,
				mode6T = mode6T,
			)
			val packed = est.detectSlipsAndBumpsAndInflateQ(
				a,
				mOff = 0,
				mLen = mLen,
				calArmL = !mode6T,
				calArmR = !mode6T,
				mode6T = mode6T,
			)
			return (packed ushr 16) to a.segSlipFound.copyOf()
		}

		// 1. Common-mode -12 deg swing -> 0 slips in both 9T and 6T
		for (mode6T in booleanArrayOf(false, true)) {
			val (nSlips, slipMask) = runSmootherGridCase(mode6T = mode6T, commonDeg = -12.0)
			assertEquals(0, nSlips, "mode6T=$mode6T: rigid -12 deg common-mode swing must produce 0 slips")
			for (k in 0 until 9) assertFalse(slipMask[k], "mode6T=$mode6T: slot $k must not be flagged as slipped")
		}

		// 2. Single-tracker +18 deg slip on CHEST(2), HIP(0), R_TH(4), L_SH(5) with 0 deg and -12 deg common-mode
		val slipSlots = intArrayOf(2, 0, 4, 5)
		val commonLevels = doubleArrayOf(0.0, -12.0)
		for (mode6T in booleanArrayOf(false, true)) {
			for (commonDeg in commonLevels) {
				for (slipSlot in slipSlots) {
					val (nSlips, slipMask) = runSmootherGridCase(
						mode6T = mode6T,
						commonDeg = commonDeg,
						slipSlot = slipSlot,
						slipDeg = 18.0,
					)
					assertTrue(nSlips >= 1, "mode6T=$mode6T common=$commonDeg slot=$slipSlot: expected slip detection")
					for (k in 0 until 9) {
						assertEquals(
							k == slipSlot,
							slipMask[k],
							"mode6T=$mode6T common=$commonDeg slot=$slipSlot: collateral mismatch at k=$k",
						)
					}
				}
			}
		}

		// 3. Wrap-around (+/-180 deg) attribution and step_persist_rel transient veto
		val (nSlipsWrap, slipWrap) = runSmootherGridCase(
			mode6T = false,
			commonDeg = 0.0,
			slipSlot = 4,
			slipDeg = 18.0,
			baseDeg = 172.0,
		)
		assertTrue(nSlipsWrap >= 1, "wrap-around +18 deg slip on R_TH must be detected")
		for (k in 0 until 9) assertEquals(k == 4, slipWrap[k], "wrap-around mismatch at k=$k")

		val (nSlipsTrans, slipTrans) = runSmootherGridCase(
			mode6T = false,
			commonDeg = 0.0,
			slipSlot = 4,
			slipDeg = 18.0,
			transientRevertKnots = 4,
		)
		assertEquals(0, nSlipsTrans, "transient 2 s spike must be vetoed by step_persist_rel")
		for (k in 0 until 9) assertFalse(slipTrans[k], "transient spike must not set segSlipFound[$k]")

		// 4. End-to-end SyntheticRig full-pipeline check (parallelized deterministically by index):
		//    common-mode -12 deg swing in 9T & 6T produces slipCount == 0
		data class RigSpec(val mode6T: Boolean, val commonDeg: Double)
		val rigSpecs = listOf(RigSpec(false, -12.0), RigSpec(true, -12.0))
		val nWorkers = kotlin.math.min(rigSpecs.size, kotlin.math.max(1, Runtime.getRuntime().availableProcessors() - 2))
		val pool = java.util.concurrent.Executors.newFixedThreadPool(nWorkers)
		try {
			val futures = rigSpecs.map { spec ->
				pool.submit<Int> {
					val est = BackgroundReferenceEstimator(startBackgroundWorker = false)
					est.runMountingPass = false
					est.runArmFixB = false
					est.warmStartEnabled = false
					est.useCalDebias = false
					val rig = SyntheticRig()
					rig.rigidWaist6T = spec.mode6T
					val baseNs = 1_000_000_000L
					feedSyntheticDuration(
						est, rig, tStartS = 0.0, durationS = 30.0, dtS = 0.02, mode = 0,
						baseNs = baseNs, mode6T = spec.mode6T, hasLeftArm = !spec.mode6T, hasRightArm = !spec.mode6T,
					)
					for (k in 0 until 9) rig.psiDriftDeg[k] = spec.commonDeg
					val endNs = feedSyntheticDuration(
						est, rig, tStartS = 30.0, durationS = 30.0, dtS = 0.02, mode = 0,
						baseNs = baseNs, mode6T = spec.mode6T, hasLeftArm = !spec.mode6T, hasRightArm = !spec.mode6T,
					)
					assertTrue(est.solveWindowSyncForReplay(endNs, publishDelayS = 0.0), "mode6T=${spec.mode6T} solve must succeed")
					est.getLastDiagSummary().slipCount
				}
			}
			for (i in rigSpecs.indices) {
				val slipCount = futures[i].get()
				assertEquals(
					0,
					slipCount,
					"End-to-end SyntheticRig mode6T=${rigSpecs[i].mode6T} common-mode -12 deg swing must produce slipCount == 0",
				)
			}
		} finally {
			pool.shutdownNow()
		}
	}
}

package dev.slimevr.unit

import dev.slimevr.tracking.processor.Bone
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigToggles
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator
import dev.slimevr.tracking.processor.ik.BgSamples
import dev.slimevr.tracking.processor.ik.FROZEN
import dev.slimevr.tracking.processor.ik.HeadingActuator
import dev.slimevr.tracking.processor.ik.HeadingActuatorTest.ActuatorRig
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.IkHeadingConfig
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.PostureAndStandingState
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.EulerAngles
import io.github.axisangles.ktmath.EulerOrder
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.AfterEach
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Comprehensive live per-arm VR controller tracking test suite covering:
 *  - 0/1/2 upper-arm trackers x 0/1/2 VR controllers topology matrix (6T/7T/8T/9T)
 *  - Mid-window arm tracker hot-plug (0 -> 1) mirrored-CHEST isolation
 *  - Optional-arm RF dropout & needReset isolation on OnlineTrackerPositionEstimator & BgRef
 *  - Controller-mode downstream arm bone ownership in HumanSkeleton (0 mm stretch, 0 compounding)
 *  - Full 8-layer controller guard verification (G1, G2, G4, G5, G6, G7, G8)
 */
class LivePerArmControllerTrackingTest {

	companion object {
		private const val DEG = PI / 180.0

		// Arm motion modes for PerArmSyntheticRig (independently configurable per arm)
		private const val ARM_NONE = 0
		private const val ARM_ACTIVE = 1
		private const val ARM_DESK_REST = 2
		private const val ARM_STOMACH_REST = 3
		private const val ARM_SUBMM_LOCK = 4
		private const val ARM_QUEST_DRIFT = 5
		private const val ARM_BIMODAL_MIRROR = 6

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

		private fun yawQ(deg: Double): Quaternion {
			val h = 0.5 * deg * DEG
			return Quaternion(cos(h).toFloat(), 0f, sin(h).toFloat(), 0f).unit()
		}

		private fun eulerDeg(pitchDeg: Double, yawDeg: Double, rollDeg: Double): Quaternion = EulerAngles(
			EulerOrder.YZX,
			(pitchDeg * DEG).toFloat(),
			(yawDeg * DEG).toFloat(),
			(rollDeg * DEG).toFloat(),
		).toQuaternion().unit()

		private val lastDataTickNsField = Tracker::class.java.getDeclaredField("lastDataTickNs").apply {
			isAccessible = true
		}

		private fun setLastDataTickNs(tr: Tracker, ns: Long) {
			lastDataTickNsField.setLong(tr, ns)
		}

		private fun makeTracker(
			id: Int,
			pos: TrackerPosition,
			isHmd: Boolean = false,
			hasPos: Boolean = isHmd,
			allowReset: Boolean = false,
		): Tracker = Tracker(
			device = null,
			id = id,
			name = "arm_test_$pos",
			displayName = "ArmTest $pos",
			trackerPosition = pos,
			hasPosition = hasPos,
			hasRotation = true,
			hasAcceleration = !isHmd && !hasPos,
			isComputed = isHmd || hasPos,
			allowReset = allowReset,
			allowMounting = false,
			allowVelocity = isHmd,
			isHmd = isHmd,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			needReset = false
			setRotation(Quaternion.IDENTITY)
			if (isHmd) {
				position = Vector3(0f, 1.62f, 0f)
			} else if (hasPos) {
				position = Vector3(if (pos == TrackerPosition.LEFT_HAND) -0.32f else 0.32f, 1.15f, -0.25f)
			}
		}

		private fun maxBoneStretchMm(skel: HumanSkeleton): Double {
			val bones = arrayOf(
				skel.headBone,
				skel.neckBone,
				skel.upperChestBone,
				skel.chestBone,
				skel.waistBone,
				skel.hipBone,
				skel.leftUpperShoulderBone,
				skel.rightUpperShoulderBone,
				skel.leftShoulderBone,
				skel.rightShoulderBone,
				skel.leftUpperArmBone,
				skel.rightUpperArmBone,
				skel.leftElbowTrackerBone,
				skel.rightElbowTrackerBone,
				skel.leftLowerArmBone,
				skel.rightLowerArmBone,
				skel.leftHandBone,
				skel.rightHandBone,
				skel.leftUpperLegBone,
				skel.rightUpperLegBone,
				skel.leftLowerLegBone,
				skel.rightLowerLegBone,
				skel.leftFootBone,
				skel.rightFootBone,
			)
			var mx = 0.0
			for (b in bones) {
				val h = b.getPosition()
				val t = b.getTailPosition()
				assertTrue(h.x.isFinite() && h.y.isFinite() && h.z.isFinite(), "Non-finite head on ${b.boneType}")
				assertTrue(t.x.isFinite() && t.y.isFinite() && t.z.isFinite(), "Non-finite tail on ${b.boneType}")
				mx = max(mx, abs((t - h).len() - b.length).toDouble() * 1000.0)
			}
			return mx
		}

		private fun assertQuatNear(actual: Quaternion, expected: Quaternion, tolDeg: Double, label: String) {
			val errDeg = IkMath.quatAngleDeg(actual, expected)
			assertTrue(errDeg < tolDeg, "$label exceeded $tolDeg deg: got $errDeg deg")
		}
	}

	/**
	 * Flexible rigid-body 9-IMU + HMD + independent per-arm VR controller kinematics generator.
	 * Supports per-arm modes (active, desk-rest, stomach-rest, sub-mm lock, Quest Pro smooth drift,
	 * exact bimodal mirror-root), per-arm `d_eff`, and walking root excursion.
	 */
	internal class PerArmSyntheticRig {
		val qImu = DoubleArray(36)
		val aWorld = DoubleArray(27)
		val pHmd = DoubleArray(3)
		val qHmd = DoubleArray(4)
		val pLeftHand = DoubleArray(3)
		val pRightHand = DoubleArray(3)
		val psiDriftDeg = DoubleArray(9)

		var standHeightM: Double = 1.62
		var headShiftM: Double = 0.08
		var neckLengthM: Double = 0.145
		var shouldersWidthM: Double = 0.35
		var shouldersDistM: Double = 0.08
		var upperArmLenM: Double = 0.26
		var lowerArmLenM: Double = 0.25
		var rigidWaist6T: Boolean = false
		var bodyWalkAmpM: Double = 0.055
		var staticTorso: Boolean = false
		val armDeffM = doubleArrayOf(0.36, 0.36)

		private val rTmp = DoubleArray(9)
		private val rM1 = DoubleArray(9)
		private val rP1 = DoubleArray(9)
		private val rM2 = DoubleArray(9)
		private val rP2 = DoubleArray(9)
		private val kMat = DoubleArray(9)
		private val rTrue = Array(9) { DoubleArray(9) }
		private val kTrue = Array(9) { DoubleArray(9) }

		private fun eulerYxzToMat3(yaw: Double, pitch: Double, roll: Double, out: DoubleArray) {
			val cy = cos(yaw)
			val sy = sin(yaw)
			val cx = cos(pitch)
			val sx = sin(pitch)
			val cz = cos(roll)
			val sz = sin(roll)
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

		private fun mat3ToQuatXyzw(r: DoubleArray, dst: DoubleArray, off: Int) = IkMath.mat3ToQuatInto(r, 0, dst, off)
		private fun bodyAngles(k: Int, t: Double, out3: DoubleArray) {
			if (staticTorso) {
				out3[0] = 0.0
				out3[1] = 0.0
				out3[2] = 0.0
				return
			}
			val kk = if (rigidWaist6T && k == 1) 0 else k
			val baseYaw = 0.35 * sin(2.0 * PI * 0.22 * t) + 0.18 * cos(2.0 * PI * 0.37 * t)
			val w1 = 2.0 * PI * (0.95 + 0.08 * kk)
			val w2 = 2.0 * PI * (1.45 + 0.07 * kk)
			val yaw = baseYaw + 0.22 * sin(w1 * t + 0.4 * kk) + 0.14 * cos(w2 * t - 0.3 * kk)
			val pitchAmp = if (kk in 3..6) 0.32 else 0.18
			val rollAmp = if (kk in 3..6) 0.24 else 0.16
			out3[0] = yaw
			out3[1] = pitchAmp * sin(w1 * t + 0.7 * kk) + 0.11 * cos(w2 * t + 0.2 * kk)
			out3[2] = rollAmp * cos(w1 * t - 0.5 * kk) + 0.10 * sin(w2 * t + 0.9 * kk)
		}

		private fun rootPos(t: Double, out3: DoubleArray) {
			if (staticTorso) {
				out3[0] = 0.0
				out3[1] = 0.95
				out3[2] = 0.0
				return
			}
			val wx = 2.0 * PI * 0.65
			val wz = 2.0 * PI * 0.85
			val wy = 2.0 * PI * 1.15
			val scale = bodyWalkAmpM / 0.055
			out3[0] = bodyWalkAmpM * sin(wx * t) + 0.018 * scale * cos(2.0 * PI * 1.35 * t + 0.4)
			out3[1] = 0.95 + 0.012 * sin(wy * t)
			out3[2] = 0.045 * scale * cos(wz * t + 0.2) + 0.015 * scale * sin(2.0 * PI * 1.55 * t - 0.5)
		}

		private fun evalBodyR(k: Int, t: Double, out9: DoubleArray) {
			val ang = DoubleArray(3)
			bodyAngles(k, t, ang)
			eulerYxzToMat3(ang[0], ang[1], ang[2], out9)
		}

		private fun evalBodyRAndK(k: Int, t: Double, outR: DoubleArray, outK: DoubleArray) {
			val h = 1e-3
			evalBodyR(k, t, outR)
			evalBodyR(k, t - h, rM1)
			evalBodyR(k, t + h, rP1)
			evalBodyR(k, t - 2.0 * h, rM2)
			evalBodyR(k, t + 2.0 * h, rP2)
			val inv12h2 = 1.0 / (12.0 * h * h)
			for (i in 0 until 9) {
				outK[i] = (-rP2[i] + 16.0 * rP1[i] - 30.0 * outR[i] + 16.0 * rM1[i] - rM2[i]) * inv12h2
			}
		}

		private fun evalRootPosAndAcc(t: Double, outP: DoubleArray, outA: DoubleArray) {
			val h = 1e-3
			val pm1 = DoubleArray(3)
			val pp1 = DoubleArray(3)
			val pm2 = DoubleArray(3)
			val pp2 = DoubleArray(3)
			rootPos(t, outP)
			rootPos(t - h, pm1)
			rootPos(t + h, pp1)
			rootPos(t - 2.0 * h, pm2)
			rootPos(t + 2.0 * h, pp2)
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

		fun sample(t: Double, leftArmMode: Int = ARM_NONE, rightArmMode: Int = ARM_NONE) {
			for (k in 0 until 9) {
				evalBodyRAndK(k, t, rTrue[k], kTrue[k])
			}
			val pHip = DoubleArray(3)
			val aHip = DoubleArray(3)
			evalRootPosAndAcc(t, pHip, aHip)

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
				mulMat3Vec3(rTrue[p], u, 0, tmp1)
				mulMat3Vec3(rTrue[c], u, 3, tmp2)
				for (j in 0 until 3) {
					pTrk[c][j] = pTrk[p][j] + tmp1[j] - tmp2[j]
				}
				mulMat3Vec3(kTrue[p], u, 0, tmp1)
				mulMat3Vec3(kTrue[c], u, 3, tmp2)
				for (j in 0 until 3) {
					aTrk[c][j] = aTrk[p][j] + tmp1[j] - tmp2[j]
				}
			}

			mulMat3Vec3(rTrue[2], TRUE_U_CH_HMD, 0, tmp1)
			val pNk = DoubleArray(3)
			for (j in 0 until 3) pNk[j] = pTrk[2][j] + tmp1[j]

			val hmdYaw = if (staticTorso) 0.0 else 0.35 * sin(2.0 * PI * 0.22 * t)
			val rHmd = DoubleArray(9)
			eulerYxzToMat3(hmdYaw, 0.0, 0.0, rHmd)
			mat3ToQuatXyzw(rHmd, qHmd, 0)
			val yShift = standHeightM - 1.54
			for (r in 0 until 3) {
				pHmd[r] = pNk[r] - headShiftM * rHmd[r * 3 + 2] + neckLengthM * rHmd[r * 3 + 1]
			}
			pHmd[1] += yShift
			if (staticTorso) {
				// Tiny 2 mm HMD breathing micro-sway so causal HMD-freeze detector stays live while CHEST & UA stay static
				pHmd[0] += 0.002 * sin(2.0 * PI * 0.31 * t)
				pHmd[2] += 0.002 * cos(2.0 * PI * 0.27 * t)
			}

			val armModes = intArrayOf(leftArmMode, rightArmMode)
			for (armIdx in 0 until 2) {
				val am = armModes[armIdx]
				if (am == ARM_NONE) continue
				val slot = 7 + armIdx
				val sgn = if (armIdx == 0) -1.0 else 1.0
				val w1 = 2.0 * PI * (0.45 + 0.07 * armIdx)
				val w2 = 2.0 * PI * (0.71 + 0.05 * armIdx)
				val pSh = DoubleArray(3)
				val shLoc = doubleArrayOf(sgn * 0.5 * shouldersWidthM, -shouldersDistM, 0.0)
				mulMat3Vec3(rTrue[2], shLoc, 0, tmp1)
				pSh[0] = pNk[0] + tmp1[0]
				pSh[1] = pNk[1] + yShift + tmp1[1]
				pSh[2] = pNk[2] + tmp1[2]

				val dCtrl = armDeffM[armIdx]
				val dst = if (armIdx == 0) pLeftHand else pRightHand

				when (am) {
					ARM_ACTIVE -> {
						val uaYaw = 0.40 * sin(w1 * t + 0.5 * armIdx)
						val uaPitch = -0.65 - 0.55 * sin(w2 * t)
						val uaRoll = sgn * (0.35 + 0.50 * cos(w1 * t))
						eulerYxzToMat3(uaYaw, uaPitch, uaRoll, rTrue[slot])
						val pElX = pSh[0] - rTrue[slot][1] * upperArmLenM
						val pElY = pSh[1] - rTrue[slot][4] * upperArmLenM
						val pElZ = pSh[2] - rTrue[slot][7] * upperArmLenM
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
						dst[0] = pElX + dCtrl * tmp2[0]
						dst[1] = pElY + dCtrl * tmp2[1]
						dst[2] = pElZ + dCtrl * tmp2[2]
					}

					ARM_DESK_REST -> {
						// Truly stationary in world coordinates (hpStd < 0.005 m)
						eulerYxzToMat3(0.15 * sin(w1 * t), -0.55, sgn * 0.25, rTrue[slot])
						dst[0] = sgn * 0.22 + 0.003 * sin(w1 * t)
						dst[1] = 1.05 + 0.002 * cos(w2 * t)
						dst[2] = -0.28 + 0.003 * sin(w2 * t)
					}

					ARM_STOMACH_REST -> {
						// Attached to chest/neck while user walks widely -> hpStd >= 0.12 m, relStd < 0.006 m
						eulerYxzToMat3(0.15 * sin(w1 * t), -0.50, sgn * 0.20, rTrue[slot])
						dst[0] = pNk[0] + sgn * 0.12 + 0.003 * sin(w1 * t)
						dst[1] = pNk[1] + yShift - 0.35 + 0.002 * cos(w2 * t)
						dst[2] = pNk[2] - 0.22 + 0.003 * sin(w2 * t)
					}

					ARM_SUBMM_LOCK -> {
						// In every 8 s bin: 4.5 s active sweep (so std >= 0.08 m) + 3.5 s sub-mm lock (0.4 mm spread)
						// while UA rotates > 25 deg and HMD translates -> bypasses G1 & std gate, caught by G4 sub-mm lock
						val phase = t % 8.0
						val uaYaw = 0.55 * sin(w1 * t)
						val uaPitch = -0.75 - 0.40 * sin(w2 * t)
						val uaRoll = sgn * (0.35 + 0.35 * cos(w1 * t))
						eulerYxzToMat3(uaYaw, uaPitch, uaRoll, rTrue[slot])
						if (phase < 4.5) {
							val pElX = pSh[0] - rTrue[slot][1] * upperArmLenM
							val pElY = pSh[1] - rTrue[slot][4] * upperArmLenM
							val pElZ = pSh[2] - rTrue[slot][7] * upperArmLenM
							val faLoc = doubleArrayOf(sgn * 0.55 * sin(0.6 * w2 * t), 0.30 * cos(0.7 * w1 * t), -0.78)
							val fn = sqrt(faLoc[0] * faLoc[0] + faLoc[1] * faLoc[1] + faLoc[2] * faLoc[2])
							mulMat3Vec3(rTrue[slot], doubleArrayOf(faLoc[0] / fn, faLoc[1] / fn, faLoc[2] / fn), 0, tmp2)
							dst[0] = pElX + dCtrl * tmp2[0]
							dst[1] = pElY + dCtrl * tmp2[1]
							dst[2] = pElZ + dCtrl * tmp2[2]
						} else {
							// 0.4 mm total spread (non-zero delta per frame > 1e-6 so G1 does not fire)
							val micro = 0.0002 * sin(2.0 * PI * 3.7 * t)
							dst[0] = sgn * 0.25 + micro
							dst[1] = 1.12 + 0.00018 * cos(2.0 * PI * 4.3 * t)
							dst[2] = -0.26 - micro
						}
					}

					ARM_QUEST_DRIFT -> {
						// Static UA (tilted 50 deg) & static CHEST while controller smoothly translates >= 0.14 m / 2 s
						eulerYxzToMat3(0.0, -0.88, sgn * 0.25, rTrue[slot])
						val drift = 0.095 * sin(2.0 * PI * 0.22 * t)
						dst[0] = pSh[0] + sgn * 0.10 + drift
						dst[1] = pSh[1] - 0.18 + 0.055 * cos(2.0 * PI * 0.22 * t)
						dst[2] = pSh[2] - 0.28 + 0.060 * sin(2.0 * PI * 0.19 * t)
					}

					ARM_BIMODAL_MIRROR -> {
						// Exact symmetric mirror-root geometry:
						// u_true_xz and h_xz maintain constant relative azimuth beta = +50 deg while rotating together
						// by common yaw gamma(t) and oscillating elevation, giving TWO identical likelihood peaks at
						// psi_true (+50 deg) and psi_true - 2*beta (-50 deg) (100 deg apart, symmetric around 0 deg).
						val gamma = 0.45 * sin(2.0 * PI * 0.23 * t)
						val beta = 50.0 * DEG
						val thetaTilt = 52.0 * DEG + 10.0 * DEG * sin(2.0 * PI * 0.37 * t)
						// u_arm = -col1 = [sin(theta)*sin(phi_u), -cos(theta), sin(theta)*cos(phi_u)]
						val phiU = gamma + beta
						// Construct R_true[slot] whose col1 is [-sin(theta)*sin(phiU), cos(theta), -sin(theta)*cos(phiU)]
						eulerYxzToMat3(phiU, -thetaTilt, 0.0, rTrue[slot])
						val uay = -rTrue[slot][4]
						val uHoriz = upperArmLenM * sin(thetaTilt)
						val uY = upperArmLenM * uay
						val hY = uY + 0.14 + 0.06 * cos(2.0 * PI * 0.41 * t)
						val dy = hY - uY
						// Solve rH^2 - 2*rH*uHoriz*cos(beta) + uHoriz^2 + dy^2 = dCtrl^2 for positive rH
						val bCoef = uHoriz * cos(beta)
						val cCoef = uHoriz * uHoriz + dy * dy - dCtrl * dCtrl
						val disc = max(1e-6, bCoef * bCoef - cCoef)
						val rH = bCoef + sqrt(disc)
						dst[0] = pSh[0] + rH * sin(gamma)
						dst[1] = pSh[1] + hY
						dst[2] = pSh[2] + rH * cos(gamma)
					}
				}
			}

			// Apply measured yaw drift R_y(-psi) on left
			for (k in 0 until 9) {
				val psi = psiDriftDeg[k] * DEG
				val cp = cos(-psi)
				val sp = sin(-psi)
				val rt = rTrue[k]
				for (col in 0 until 3) {
					val r0 = rt[col]
					val r1 = rt[3 + col]
					val r2 = rt[6 + col]
					rTmp[col] = cp * r0 + sp * r2
					rTmp[3 + col] = r1
					rTmp[6 + col] = -sp * r0 + cp * r2
				}
				System.arraycopy(rTmp, 0, kMat, 0, 9)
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

	private val inputs = mutableMapOf<BackgroundReferenceEstimator, BackgroundInput>()

	@AfterEach
	fun closeInputs() {
		for ((bg, input) in inputs) {
			bg.shutdown()
			input.close()
		}
	}

	private fun feedRig(
		est: BackgroundReferenceEstimator,
		rig: PerArmSyntheticRig,
		tStartS: Double,
		durationS: Double,
		dtS: Double = 0.02,
		baseNs: Long = 1_000_000_000L,
		leftArmMode: Int = ARM_NONE,
		rightArmMode: Int = ARM_NONE,
		lHandOk: Boolean = (leftArmMode != ARM_NONE),
		rHandOk: Boolean = (rightArmMode != ARM_NONE),
		mode6T: Boolean = false,
		hasLeftArm: Boolean = true,
		hasRightArm: Boolean = true,
		swapHands: Boolean = false,
		perStepOverride: ((stepIdx: Int, t: Double, pL: DoubleArray, pR: DoubleArray) -> Pair<Boolean, Boolean>)? = null,
	): Long {
		val steps = (durationS / dtS).toInt()
		var lastNs = baseNs
		val pLUse = DoubleArray(3)
		val pRUse = DoubleArray(3)
		val source = inputs.getOrPut(est) { BackgroundInput(waist = !mode6T) }
		val available = BooleanArray(9) {
			when (it) {
				7 -> hasLeftArm
				8 -> hasRightArm
				else -> true
			}
		}
		for (i in 0 until steps) {
			val t = tStartS + i * dtS
			val nowNs = baseNs + kotlin.math.round(t * 1e9).toLong()
			rig.sample(t, leftArmMode = leftArmMode, rightArmMode = rightArmMode)
			if (swapHands) {
				System.arraycopy(rig.pRightHand, 0, pLUse, 0, 3)
				System.arraycopy(rig.pLeftHand, 0, pRUse, 0, 3)
			} else {
				System.arraycopy(rig.pLeftHand, 0, pLUse, 0, 3)
				System.arraycopy(rig.pRightHand, 0, pRUse, 0, 3)
			}
			var lOk = lHandOk
			var rOk = rHandOk
			if (perStepOverride != null) {
				val ov = perStepOverride(i, t, pLUse, pRUse)
				lOk = ov.first
				rOk = ov.second
			}
			check(source.send(est, nowNs, rig.qImu, rig.aWorld, rig.pHmd, rig.qHmd, if (lOk) pLUse else null, if (rOk) pRUse else null, available))
			lastNs = nowNs
		}
		return lastNs
	}

	// Deliver a dated result alongside actual fresh upper-arm and head poses.
	// Keep the sensor cadence at 50 Hz even for long actuator intervals.
	private fun ActuatorRig.advance(result: BackgroundReferenceEstimator.BackgroundReferenceResult, nowSec: Double, dtS: Double): Boolean {
		publication = result
		sessionStartS = nowSec - (timeNs - 1_000_000_000L) * 1e-9
		stepTicks(kotlin.math.round(dtS / 0.02).toInt(), dtS = 0.02)
		return lastUsed
	}

	// A solved history can arrive after the wearer has stopped. Check
	// exact quiet HOLD, then supply live motion for the convergence test.
	private fun ActuatorRig.followArmResult(result: BackgroundReferenceEstimator.BackgroundReferenceResult, start: Double, steps: Int) {
		val previous = DoubleArray(9)
		actuator.getAppliedYawDegCopy(previous)
		var moved = 0
		for (s in 0 until steps) {
			if (s == 1) ampScale = 0.08
			advance(result, start + s * 0.10, 0.10)
			for (side in 0..1) {
				val k = 7 + side
				val bit = 1 shl side
				val current = actuator.getAppliedYawDeg(k)
				if (s == 0 || result.armCtrlActiveMask and bit == 0) {
					assertEquals(previous[k], current)
				} else {
					val distance = abs(IkMath.wrapDeg(result.psiBgDeg[k] - previous[k]))
					val remaining = abs(IkMath.wrapDeg(result.psiBgDeg[k] - current))
					assertTrue(remaining <= distance + 1e-10)
					assertTrue(abs(IkMath.wrapDeg(current - previous[k])) <= 0.35 + 1e-10)
					if (remaining < distance) moved = moved or bit
				}
				previous[k] = current
			}
		}
		assertEquals(result.armCtrlActiveMask, moved)
	}

	private fun newBgEst() = BackgroundReferenceEstimator(startBackgroundWorker = false)

	private fun solve(est: BackgroundReferenceEstimator) = est.solveWindowSyncForReplay(inputs.getValue(est).now, 0.0)

	// =========================================================================
	// 1. Matrix: 0 arm trackers (7T & 6T) + 0 or 2 controllers
	// =========================================================================

	@Test
	fun testZeroArmTrackers6TAnd7TWithZeroOrTwoControllers() {
		for (is6T in booleanArrayOf(false, true)) {
			val tag = if (is6T) "6T" else "7T"
			val est0 = newBgEst()
			val est2 = newBgEst()
			try {
				val rig = PerArmSyntheticRig().apply {
					rigidWaist6T = is6T
					psiDriftDeg[0] = 6.0
					psiDriftDeg[1] = if (is6T) 6.0 else -11.0
					psiDriftDeg[2] = 18.0
					psiDriftDeg[3] = -14.0
					psiDriftDeg[4] = 9.0
					psiDriftDeg[5] = -8.0
					psiDriftDeg[6] = 12.0
				}
				feedRig(
					est0, rig, tStartS = 0.0, durationS = 48.0,
					leftArmMode = ARM_NONE, rightArmMode = ARM_NONE,
					lHandOk = false, rHandOk = false,
					mode6T = is6T, hasLeftArm = false, hasRightArm = false,
				)
				feedRig(
					est2, rig, tStartS = 0.0, durationS = 48.0,
					leftArmMode = ARM_ACTIVE, rightArmMode = ARM_ACTIVE,
					lHandOk = true, rHandOk = true,
					mode6T = is6T, hasLeftArm = false, hasRightArm = false,
				)
				assertTrue(solve(est0), "$tag + 0 ctrl solve must succeed")
				assertTrue(solve(est2), "$tag + 2 ctrl solve must succeed")

				val r0 = est0.getLatestResult()
				val r2 = est2.getLatestResult()
				assertEquals(0, r0.armCtrlActiveMask, "$tag + 0 ctrl must have armCtrlActiveMask == 0")
				assertEquals(0, r2.armCtrlActiveMask, "$tag + 2 ctrl must have armCtrlActiveMask == 0")
				for (slot in intArrayOf(7, 8)) {
					assertEquals(BackgroundReferenceEstimator.OBS_UNOBSERVABLE, r2.obsState[slot], "$tag slot $slot must stay UNOBSERVABLE")
					assertEquals(0.0, r2.psiBgDeg[slot], 1e-12, "$tag slot $slot psiBgDeg must be 0.0")
					assertEquals(90.0, r2.sigmaBgDeg[slot], 1e-12, "$tag slot $slot sigmaBgDeg must be 90.0")
				}
				for (k in 0 until 7) {
					if (is6T && k == 1) continue
					val err2 = abs(IkMath.wrapDeg(r2.psiBgDeg[k] - rig.psiDriftDeg[k]))
					assertTrue(err2 < 2.5, "$tag + 2 ctrl slot $k yaw error too large: $err2 deg")
					val diff = abs(IkMath.wrapDeg(r2.psiBgDeg[k] - r0.psiBgDeg[k]))
					assertTrue(diff < 1e-6, "$tag torso/leg slot $k affected by controllers: diff=$diff deg")
				}
			} finally {
				est0.releaseBuffers()
				est2.releaseBuffers()
			}
		}
	}

	// =========================================================================
	// 2. Matrix: 1 arm tracker (8T L-only and R-only) + 1 matching controller
	// =========================================================================

	@Test
	fun testOneArmTracker8TLeftOnlyAndRightOnlyWithMatchingController() {
		// Case A: 8T L-only + L controller
		val estL = newBgEst()
		try {
			val rig = PerArmSyntheticRig().apply {
				psiDriftDeg[2] = 10.0
				psiDriftDeg[7] = -24.0
				psiDriftDeg[8] = 33.0
			}
			feedRig(
				estL, rig, tStartS = 0.0, durationS = 56.0,
				leftArmMode = ARM_ACTIVE, rightArmMode = ARM_NONE,
				lHandOk = true, rHandOk = false,
				hasLeftArm = true, hasRightArm = false,
			)
			assertTrue(solve(estL), "8T L-only solve must succeed")
			val res = estL.getLatestResult()
			assertEquals(1, res.armCtrlActiveMask, "8T L-only must activate ONLY bit 0")
			assertTrue(abs(IkMath.wrapDeg(res.psiBgDeg[7] - (-24.0))) < 3.0, "8T L_UA error: got ${res.psiBgDeg[7]} deg")
			assertEquals(BackgroundReferenceEstimator.OBS_OBSERVED, res.obsState[7])
			assertTrue(abs(res.armCtrlDeffM[0] - 0.36f) < 0.025f, "8T L_UA d_eff expected ~0.36 m, got ${res.armCtrlDeffM[0]}")
			assertEquals(BackgroundReferenceEstimator.OBS_UNOBSERVABLE, res.obsState[8])
			assertEquals(0.0, res.psiBgDeg[8], 1e-12)
			assertEquals(90.0, res.sigmaBgDeg[8], 1e-12)
			assertEquals(0f, res.armCtrlDeffM[1], 0f)

			val drive = ActuatorRig(hasLeft = true, hasRight = false)
			drive.seedConvergedStraps()
			drive.ampScale = 0.0
			drive.stepTicks(2)
			val strap = drive.otpe
			val ah = drive.actuator
			ah.seedRefEqualizeState(DoubleArray(9), isUprightStart = true)
			res.rc = ah.currentRc
			res.mountEpoch = strap.currentMountEpoch
			drive.followArmResult(res, res.tSolveSec, 600)
			assertEquals(res.psiBgDeg[7], ah.getAppliedYawDeg(7), 0.20, "8T L_UA must converge to solved BgRef yaw")
			assertEquals(0.0, ah.getAppliedYawDeg(8), 0.0, "8T absent R_UA must remain 0.0 deg")
		} finally {
			estL.releaseBuffers()
		}

		// Case B: 8T R-only + R controller
		val estR = newBgEst()
		try {
			val rig = PerArmSyntheticRig().apply {
				psiDriftDeg[2] = -8.0
				psiDriftDeg[7] = -31.0
				psiDriftDeg[8] = 28.0
			}
			feedRig(
				estR, rig, tStartS = 0.0, durationS = 56.0,
				leftArmMode = ARM_NONE, rightArmMode = ARM_ACTIVE,
				lHandOk = false, rHandOk = true,
				hasLeftArm = false, hasRightArm = true,
			)
			assertTrue(solve(estR), "8T R-only solve must succeed")
			val res = estR.getLatestResult()
			assertEquals(2, res.armCtrlActiveMask, "8T R-only must activate ONLY bit 1")
			assertTrue(abs(IkMath.wrapDeg(res.psiBgDeg[8] - 28.0)) < 3.0, "8T R_UA error: got ${res.psiBgDeg[8]} deg")
			assertEquals(BackgroundReferenceEstimator.OBS_OBSERVED, res.obsState[8])
			assertTrue(abs(res.armCtrlDeffM[1] - 0.36f) < 0.025f, "8T R_UA d_eff expected ~0.36 m, got ${res.armCtrlDeffM[1]}")
			assertEquals(BackgroundReferenceEstimator.OBS_UNOBSERVABLE, res.obsState[7])
			assertEquals(0.0, res.psiBgDeg[7], 1e-12)
			assertEquals(90.0, res.sigmaBgDeg[7], 1e-12)
			assertEquals(0f, res.armCtrlDeffM[0], 0f)

			val drive = ActuatorRig(hasLeft = false, hasRight = true)
			drive.seedConvergedStraps()
			drive.ampScale = 0.0
			drive.stepTicks(2)
			val strap = drive.otpe
			val ah = drive.actuator
			ah.seedRefEqualizeState(DoubleArray(9), isUprightStart = true)
			res.rc = ah.currentRc
			res.mountEpoch = strap.currentMountEpoch
			drive.followArmResult(res, res.tSolveSec, 700)
			assertEquals(res.psiBgDeg[8], ah.getAppliedYawDeg(8), 0.20, "8T R_UA must converge to solved BgRef yaw")
			assertEquals(0.0, ah.getAppliedYawDeg(7), 0.0, "8T absent L_UA must remain 0.0 deg")
		} finally {
			estR.releaseBuffers()
		}
	}

	// =========================================================================
	// 3. Matrix: 2 arm trackers (9T) + 1 controller (L-only & R-only) + pure-IMU fallback
	// =========================================================================

	@Test
	fun testTwoArmTrackers9TWithOneControllerLeftOrRightAndPureImuFallback() {
		for (ctrlSide in intArrayOf(0, 1)) {
			val est = newBgEst()
			try {
				val rig = PerArmSyntheticRig().apply {
					psiDriftDeg[2] = 6.0
					psiDriftDeg[7] = -22.0
					psiDriftDeg[8] = 25.0
				}
				feedRig(
					est, rig, tStartS = 0.0, durationS = 56.0,
					leftArmMode = if (ctrlSide == 0) ARM_ACTIVE else ARM_NONE,
					rightArmMode = if (ctrlSide == 1) ARM_ACTIVE else ARM_NONE,
					lHandOk = (ctrlSide == 0),
					rHandOk = (ctrlSide == 1),
					hasLeftArm = true,
					hasRightArm = true,
				)
				assertTrue(solve(est), "9T + 1 ctrl (side=$ctrlSide) solve must succeed")
				val res = est.getLatestResult()
				val expMask = 1 shl ctrlSide
				assertEquals(expMask, res.armCtrlActiveMask, "9T + 1 ctrl must activate ONLY bit $ctrlSide")
				val activeSlot = 7 + ctrlSide
				val passiveSide = 1 - ctrlSide
				val passiveSlot = 7 + passiveSide
				assertTrue(
					abs(IkMath.wrapDeg(res.psiBgDeg[activeSlot] - rig.psiDriftDeg[activeSlot])) < 3.0,
					"Active arm slot $activeSlot yaw error: got ${res.psiBgDeg[activeSlot]}, expected ${rig.psiDriftDeg[activeSlot]}",
				)

				// Verify controllerless arm stays unanchored in HeadingActuator and pure-IMU path does NOT
				// suffer armWalkReleaseZero erase during walking when oriYawDeg is near 0!
				val drive = ActuatorRig(hasLeft = true, hasRight = true)
				drive.seedConvergedStraps()
				drive.ampScale = 0.0
				drive.stepTicks(2)
				val strap = drive.otpe
				val ah = drive.actuator
				val seed = DoubleArray(9)
				seed[passiveSlot] = 16.0
				ah.seedRefEqualizeState(seed, isUprightStart = true)
				res.rc = ah.currentRc
				res.mountEpoch = strap.currentMountEpoch
				drive.followArmResult(res, res.tSolveSec, 700)
				assertEquals(res.psiBgDeg[activeSlot], ah.getAppliedYawDeg(activeSlot), 0.20)
				// Controllerless arm keeps its seed throughout motion.
				assertEquals(16.0, ah.getAppliedYawDeg(passiveSlot), 1e-6, "Controllerless arm must HOLD seeded yaw with 0.000 deg bleed (Exp-1)")
			} finally {
				est.releaseBuffers()
			}
		}
	}

	// =========================================================================
	// 4. Matrix: 2 arm trackers + 2 controllers (1 active, 1 desk-rested)
	// =========================================================================

	@Test
	fun testTwoArmTrackersTwoControllersOneActiveOneDeskRested() {
		val est = newBgEst()
		try {
			val rig = PerArmSyntheticRig().apply {
				psiDriftDeg[2] = 5.0
				psiDriftDeg[7] = -26.0
				psiDriftDeg[8] = 30.0
			}
			feedRig(
				est, rig, tStartS = 0.0, durationS = 56.0,
				leftArmMode = ARM_ACTIVE, rightArmMode = ARM_DESK_REST,
				lHandOk = true, rHandOk = true,
				hasLeftArm = true, hasRightArm = true,
			)
			assertTrue(solve(est), "9T + 1 active / 1 desk-rested solve must succeed")
			val res = est.getLatestResult()
			assertEquals(1, res.armCtrlActiveMask, "Only active L_UA (bit 0) may activate; desk-rested R_UA bit 1 must be 0")
			assertTrue(abs(IkMath.wrapDeg(res.psiBgDeg[7] - (-26.0))) < 3.0, "Active L_UA error: got ${res.psiBgDeg[7]} deg")
			assertEquals(0f, res.armCtrlDeffM[1], 0f, "Desk-rested R_UA must not publish d_eff")

			val drive = ActuatorRig(hasLeft = true, hasRight = true)
			drive.seedConvergedStraps()
			drive.ampScale = 0.0
			drive.stepTicks(2)
			val strap = drive.otpe
			val ah = drive.actuator
			ah.seedRefEqualizeState(DoubleArray(9) { if (it == 8) 12.0 else 0.0 }, isUprightStart = true)
			res.rc = ah.currentRc
			res.mountEpoch = strap.currentMountEpoch
			drive.followArmResult(res, res.tSolveSec, 700)
			assertEquals(res.psiBgDeg[7], ah.getAppliedYawDeg(7), 0.20, "Active L_UA must converge cleanly")
			assertEquals(12.0, ah.getAppliedYawDeg(8), 0.0, "Desk-rested R_UA must HOLD with 0.000000 deg false pull")
		} finally {
			est.releaseBuffers()
		}
	}

	// =========================================================================
	// 5. Mid-window arm tracker hot-plug (0 -> 1)
	// =========================================================================

	@Test
	fun testMidWindowArmTrackerHotPlugZeroToOne() {
		// Part A: L_UA absent for first 24 s (mirrored CHEST = -35 deg!), hot-plugged at t=24 s with true drift +24 deg for 56 s
		val est = newBgEst()
		try {
			val rig = PerArmSyntheticRig().apply {
				psiDriftDeg[2] = -35.0
				psiDriftDeg[7] = 24.0
				psiDriftDeg[8] = -15.0
			}
			feedRig(
				est, rig, tStartS = 0.0, durationS = 24.0,
				leftArmMode = ARM_ACTIVE, rightArmMode = ARM_ACTIVE,
				lHandOk = true, rHandOk = true,
				hasLeftArm = false, hasRightArm = true,
			)
			feedRig(
				est, rig, tStartS = 24.0, durationS = 56.0,
				leftArmMode = ARM_ACTIVE, rightArmMode = ARM_ACTIVE,
				lHandOk = true, rHandOk = true,
				hasLeftArm = true, hasRightArm = true,
			)
			assertTrue(solve(est), "Mid-window hot-plug solve must succeed")
			val res = est.getLatestResult()
			assertTrue(res.hasLeftArm, "hasLeftArm must be true after hot-plug")
			assertEquals(3, res.armCtrlActiveMask, "Both hot-plugged L_UA and R_UA must activate")
			assertTrue(
				abs(IkMath.wrapDeg(res.psiBgDeg[7] - 24.0)) < 3.5,
				"Hot-plugged L_UA must converge to +24 deg without -35 deg mirrored-CHEST corruption, got ${res.psiBgDeg[7]} deg",
			)
			assertTrue(
				abs(IkMath.wrapDeg(res.psiBgDeg[8] - (-15.0))) < 3.5,
				"Uninterrupted R_UA must stay near -15 deg, got ${res.psiBgDeg[8]} deg",
			)
		} finally {
			est.releaseBuffers()
		}

		// Part B: Hot-plug with only 4 s of valid L_UA after 48 s of mirrored CHEST -> must stay inactive (not polluted!)
		val estShort = newBgEst()
		try {
			val rig = PerArmSyntheticRig().apply {
				psiDriftDeg[2] = -35.0
				psiDriftDeg[7] = 24.0
			}
			feedRig(
				estShort, rig, tStartS = 0.0, durationS = 48.0,
				leftArmMode = ARM_ACTIVE, rightArmMode = ARM_NONE,
				lHandOk = true, rHandOk = false,
				hasLeftArm = false, hasRightArm = false,
			)
			feedRig(
				estShort, rig, tStartS = 48.0, durationS = 4.0,
				leftArmMode = ARM_ACTIVE, rightArmMode = ARM_NONE,
				lHandOk = true, rHandOk = false,
				hasLeftArm = true, hasRightArm = false,
			)
			assertTrue(solve(estShort), "Short post-hot-plug solve must succeed")
			val resShort = estShort.getLatestResult()
			assertEquals(0, resShort.armCtrlActiveMask and 1, "Short 4 s post-hot-plug span must NOT anchor from earlier mirrored CHEST frames")
		} finally {
			estShort.releaseBuffers()
		}
	}

	// =========================================================================
	// 6. Optional-arm RF dropout & needReset isolation
	// =========================================================================

	@Test
	fun testOptionalArmRfDropoutAndNeedResetIsolation() {
		val positions = listOf(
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
		val map = LinkedHashMap<TrackerPosition, Tracker>()
		val list = ArrayList<Tracker>(positions.size)
		positions.forEachIndexed { idx, p ->
			val isHmd = (p == TrackerPosition.HEAD)
			val t = makeTracker(idx + 1, p, isHmd = isHmd, hasPos = isHmd, allowReset = false)
			map[p] = t
			list.add(t)
		}
		val hpm = HumanPoseManager(list)
		val skel = HumanSkeleton(hpm, list)
		val strap = OnlineTrackerPositionEstimator()
		val bus = skel.ikHeadingManager.frontEndBus
		val posture = PostureAndStandingState()
		val bg = newBgEst()
		try {
			strap.onMountingOrFullReset()
			val rig = PerArmSyntheticRig()
			val imuOrder = arrayOf(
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
			val head = map[TrackerPosition.HEAD]!!
			val lUa = map[TrackerPosition.LEFT_UPPER_ARM]!!
			val rUa = map[TrackerPosition.RIGHT_UPPER_ARM]!!

			fun pushAll(nowNs: Long, t: Double, updateLeftArm: Boolean, freezeRightArmMotion: Boolean = false) {
				rig.sample(t, leftArmMode = ARM_NONE, rightArmMode = ARM_NONE)
				head.position = Vector3(rig.pHmd[0].toFloat(), rig.pHmd[1].toFloat(), rig.pHmd[2].toFloat())
				head.setRotation(Quaternion(rig.qHmd[3].toFloat(), rig.qHmd[0].toFloat(), rig.qHmd[1].toFloat(), rig.qHmd[2].toFloat()))
				setLastDataTickNs(head, nowNs)
				for (k in 0 until 9) {
					if (k == 7 && !updateLeftArm) continue
					val tr = map[imuOrder[k]]!!
					if (k == 8 && freezeRightArmMotion) {
						tr.setRotation(Quaternion.IDENTITY)
						tr.setAcceleration(Vector3.NULL)
					} else {
						val qOff = k * 4
						val aOff = k * 3
						tr.setRotation(
							Quaternion(
								rig.qImu[qOff + 3].toFloat(),
								rig.qImu[qOff + 0].toFloat(),
								rig.qImu[qOff + 1].toFloat(),
								rig.qImu[qOff + 2].toFloat(),
							),
						)
						tr.setAcceleration(
							Vector3(
								rig.aWorld[aOff + 0].toFloat(),
								rig.aWorld[aOff + 1].toFloat(),
								rig.aWorld[aOff + 2].toFloat(),
							),
						)
					}
					setLastDataTickNs(tr, nowNs)
				}
			}

			// Warm up 18 s @ 100 Hz with R_UA still resting so torso/leg edges (0..5, 8) converge GREEN.
			// In Brick 4, arm edges E6/E7 use static priors (isEdgeSolved(6/7) == false), while bus.slotUsable[8]
			// tracks live R_UA signal availability independently of L_UA faults.
			var nowNs = 10_000_000_000L
			val dtS = 0.01
			for (i in 0 until 1800) {
				pushAll(nowNs, i * dtS, updateLeftArm = true, freezeRightArmMotion = true)
				bus.updateFromSkeleton(skel, nowNs)
				posture.updateFromSkeleton(skel, nowNs, bus)
				strap.updateFromSkeleton(skel, nowNs, bus, posture)
				nowNs += 10_000_000L
			}
			assertTrue((bus.svfUsableSlotMask and 0x7F) != 0, "SVF4 must be valid after warmup")
			assertTrue(
				strap.isTorsoLegAllGreen(),
				"Torso & leg edges (0..5, 8) must be GREEN (eigs=${(0..8).map { "%.1f".format(strap.getEdgeOnlineMinEig(it)) }})",
			)
			assertFalse(strap.isEdgeSolved(7), "Brick 4 E7 arm edge uses static prior (not online accel-solved)")
			assertEquals(0.0, strap.getEdgeOnlineMinEig(7), 0.0, "Brick 4 E7 arm edge online minEig stays 0.0")

			// Subcase A: L_UA RF dropout (stale lastDataTickNs > MAX_AGE_MS for 2.5 s) while R_UA actively moves
			var rUaActiveKMax = 0.0
			for (i in 1800 until 2050) {
				pushAll(nowNs, i * dtS, updateLeftArm = false, freezeRightArmMotion = false)
				bus.updateFromSkeleton(skel, nowNs)
				posture.updateFromSkeleton(skel, nowNs, bus)
				assertTrue(strap.updateFromSkeleton(skel, nowNs, bus, posture), "L_UA RF dropout must NOT stall OnlineTrackerPositionEstimator")
				assertTrue((bus.svfUsableSlotMask and 0x7F) != 0, "L_UA RF dropout must NOT reset global torso/leg SVF4")
				assertTrue(strap.isTorsoLegAllGreen(), "isTorsoLegAllGreen() must remain true during L_UA RF dropout")
				assertTrue(bus.slotUsable[8], "Healthy R_UA bus slot 8 must remain usable during L_UA RF dropout")
				var kSq = 0.0
				for (c in 0 until 9) {
					val v = bus.kF[8 * 9 + c]
					kSq += v * v
				}
				rUaActiveKMax = max(rUaActiveKMax, sqrt(kSq))
				nowNs += 10_000_000L
			}
			assertFalse(bus.slotUsable[7], "Stale L_UA bus slot 7 must be isolated after RF dropout")
			assertTrue(rUaActiveKMax > 1.0, "Healthy R_UA bus slot 8 must keep streaming filtered kinematics during L_UA dropout: kMax=$rUaActiveKMax")

			// Subcase B: L_UA needReset = true (unreset optional arm) -> torso/legs & R_UA stay uninterrupted
			lUa.needReset = true
			var rUaActiveKMaxB = 0.0
			for (i in 2050 until 2300) {
				pushAll(nowNs, i * dtS, updateLeftArm = true, freezeRightArmMotion = false)
				bus.updateFromSkeleton(skel, nowNs)
				posture.updateFromSkeleton(skel, nowNs, bus)
				assertTrue(strap.updateFromSkeleton(skel, nowNs, bus, posture), "L_UA needReset=true must NOT stall OnlineTrackerPositionEstimator")
				assertTrue(strap.hasLeftArm && bus.sensor(7) === lUa, "Unreset tracker retains assignment")
				assertEquals(0, bus.orientationFreshMask and (1 shl 7))
				assertFalse(bus.slotUsable[7], "An unreset arm supplies no acceleration evidence")
				assertTrue(strap.hasRightArm, "Healthy R_UA must keep hasRightArm=true")
				assertTrue(strap.isTorsoLegAllGreen(), "isTorsoLegAllGreen() must remain true when L_UA needReset=true")
				assertTrue(bus.slotUsable[8], "Healthy R_UA bus slot 8 must remain usable when L_UA needReset=true")
				assertTrue(bg.ingestFromSkeleton(skel, nowNs, true, false), "BgRef must still ingest torso/legs & R_UA when L_UA needReset=true")
				var kSq = 0.0
				for (c in 0 until 9) {
					val v = bus.kF[8 * 9 + c]
					kSq += v * v
				}
				rUaActiveKMaxB = max(rUaActiveKMaxB, sqrt(kSq))
				nowNs += 10_000_000L
			}
			assertTrue(rUaActiveKMaxB > 1.0, "Healthy R_UA bus slot 8 must keep streaming filtered kinematics when L_UA needReset=true: kMax=$rUaActiveKMaxB")
			assertTrue(rUa.status.sendData)
		} finally {
			bg.releaseBuffers()
			skel.ikHeadingManager.shutdown()
		}
	}

	// =========================================================================

	@Test
	fun testControllerModeDownstreamArmBoneOwnershipZeroStretchZeroCompounding() {
		fun buildRig(positions: List<TrackerPosition>): Triple<HumanSkeleton, Map<TrackerPosition, Tracker>, HeadingActuator> {
			val map = LinkedHashMap<TrackerPosition, Tracker>()
			val list = ArrayList<Tracker>(positions.size)
			positions.forEachIndexed { idx, p ->
				val isHmd = (p == TrackerPosition.HEAD)
				val isHand = (p == TrackerPosition.LEFT_HAND || p == TrackerPosition.RIGHT_HAND)
				val tr = makeTracker(idx + 1, p, isHmd = isHmd, hasPos = isHmd || isHand)
				map[p] = tr
				list.add(tr)
			}
			val hpm = HumanPoseManager(list)
			val skel = hpm.skeleton
			skel.legTweaks.enabled = false
			skel.analyticalSpine.enabled = false
			skel.updateToggleState(SkeletonConfigToggles.ENFORCE_CONSTRAINTS, false)
			skel.updateToggleState(SkeletonConfigToggles.FORCE_ARMS_FROM_HMD, false)
			return Triple(skel, map, skel.ikHeadingManager.autoHeading)
		}

		val pos9Ctrl = listOf(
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
			TrackerPosition.LEFT_HAND,
			TrackerPosition.RIGHT_HAND,
		)
		val (skelAh, mapAh, ah) = buildRig(pos9Ctrl)
		val (skelRef, mapRef, _) = buildRig(pos9Ctrl)
		try {
			assertTrue(skelAh.isTrackingLeftArmFromController, "L arm must be in controller mode")
			assertTrue(skelAh.isTrackingRightArmFromController, "R arm must be in controller mode")

			val baseRots = mapOf(
				TrackerPosition.HEAD to eulerDeg(-3.0, 5.0, 1.0),
				TrackerPosition.HIP to eulerDeg(-6.0, 4.0, 2.0),
				TrackerPosition.WAIST to eulerDeg(-8.0, 6.0, 1.0),
				TrackerPosition.CHEST to eulerDeg(-10.0, 8.0, 3.0),
				TrackerPosition.LEFT_UPPER_LEG to eulerDeg(-12.0, 5.0, 2.0),
				TrackerPosition.RIGHT_UPPER_LEG to eulerDeg(-10.0, 7.0, -2.0),
				TrackerPosition.LEFT_LOWER_LEG to eulerDeg(8.0, 4.0, 1.0),
				TrackerPosition.RIGHT_LOWER_LEG to eulerDeg(9.0, 6.0, -1.0),
				TrackerPosition.LEFT_UPPER_ARM to eulerDeg(-25.0, 12.0, 15.0),
				TrackerPosition.RIGHT_UPPER_ARM to eulerDeg(-22.0, -14.0, -12.0),
				TrackerPosition.LEFT_HAND to eulerDeg(-10.0, 30.0, 8.0),
				TrackerPosition.RIGHT_HAND to eulerDeg(-12.0, -28.0, -9.0),
			)
			val yawL = 18.0
			val yawR = -23.0
			for ((p, q) in baseRots) {
				mapAh[p]!!.setRotation(q)
				val dYaw = when (p) {
					TrackerPosition.LEFT_UPPER_ARM -> yawL
					TrackerPosition.RIGHT_UPPER_ARM -> yawR
					else -> 0.0
				}
				mapRef[p]!!.setRotation(if (dYaw == 0.0) q else (yawQ(dYaw) * q).unit())
			}

			skelAh.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(autoHeadingEnabled = true, rigidSpineIkEnabled = false),
			)
			ah.seedRefEqualizeState(doubleArrayOf(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, yawL, yawR), isUprightStart = true)

			skelRef.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(autoHeadingEnabled = false, rigidSpineIkEnabled = false),
			)
			skelRef.updatePose()

			// Capture initial upperArmBone rotations (must NEVER compound across 20 consecutive updatePose ticks!)
			skelAh.updatePose()
			val lUaTick1 = skelAh.leftUpperArmBone.getLocalRotation()
			val rUaTick1 = skelAh.rightUpperArmBone.getLocalRotation()
			for (tick in 1 until 20) {
				skelAh.updatePose()
				assertQuatNear(skelAh.leftUpperArmBone.getLocalRotation(), lUaTick1, 1e-4, "L_UPPER_ARM compounding tick=$tick")
				assertQuatNear(skelAh.rightUpperArmBone.getLocalRotation(), rUaTick1, 1e-4, "R_UPPER_ARM compounding tick=$tick")
			}

			// Verify pure SO(3) ownership: elbowTrackerBone & lowerArmBone match ground-truth pre-rotated rig,
			// handBone & handTrackerBone stay controller-owned, upperArmBone untouched, 0.000000 mm stretch!
			assertQuatNear(skelAh.leftElbowTrackerBone.getLocalRotation(), skelRef.leftElbowTrackerBone.getLocalRotation(), 0.01, "Ctrl L_ELBOW_TRACKER")
			assertQuatNear(skelAh.leftLowerArmBone.getLocalRotation(), skelRef.leftLowerArmBone.getLocalRotation(), 0.01, "Ctrl L_LOWER_ARM (no forearm trk)")
			assertQuatNear(skelAh.rightElbowTrackerBone.getLocalRotation(), skelRef.rightElbowTrackerBone.getLocalRotation(), 0.01, "Ctrl R_ELBOW_TRACKER")
			assertQuatNear(skelAh.rightLowerArmBone.getLocalRotation(), skelRef.rightLowerArmBone.getLocalRotation(), 0.01, "Ctrl R_LOWER_ARM (no forearm trk)")
			assertQuatNear(skelAh.leftHandBone.getLocalRotation(), skelRef.leftHandBone.getLocalRotation(), 0.01, "Ctrl L_HAND unchanged")
			assertQuatNear(skelAh.rightHandBone.getLocalRotation(), skelRef.rightHandBone.getLocalRotation(), 0.01, "Ctrl R_HAND unchanged")
			assertQuatNear(skelAh.leftUpperArmBone.getLocalRotation(), skelRef.leftUpperArmBone.getLocalRotation(), 0.01, "Ctrl L_UPPER_ARM untouched")
			assertQuatNear(skelAh.rightUpperArmBone.getLocalRotation(), skelRef.rightUpperArmBone.getLocalRotation(), 0.01, "Ctrl R_UPPER_ARM untouched")
			assertTrue(maxBoneStretchMm(skelAh) < 2e-4, "Bone stretch violation: ${maxBoneStretchMm(skelAh)} mm")
		} finally {
			skelAh.ikHeadingManager.shutdown()
			skelRef.ikHeadingManager.shutdown()
		}

		// Subcase B: With dedicated LEFT_LOWER_ARM tracker in controller mode -> ONLY leftElbowTrackerBone rotates by slot 7
		val posWithLower = pos9Ctrl + TrackerPosition.LEFT_LOWER_ARM
		val (skelLow, mapLow, ahLow) = buildRig(posWithLower)
		val (skelLowRef, mapLowRef, _) = buildRig(posWithLower)
		try {
			val qLua = eulerDeg(-20.0, 10.0, 12.0)
			val qLla = eulerDeg(-15.0, -25.0, 5.0)
			mapLow[TrackerPosition.LEFT_UPPER_ARM]!!.setRotation(qLua)
			mapLow[TrackerPosition.LEFT_LOWER_ARM]!!.setRotation(qLla)
			mapLowRef[TrackerPosition.LEFT_UPPER_ARM]!!.setRotation((yawQ(20.0) * qLua).unit())
			mapLowRef[TrackerPosition.LEFT_LOWER_ARM]!!.setRotation(qLla) // NOT rotated by slot 7!

			skelLow.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(autoHeadingEnabled = true, rigidSpineIkEnabled = false),
			)
			ahLow.seedRefEqualizeState(doubleArrayOf(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 20.0, 0.0), isUprightStart = true)
			skelLowRef.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(autoHeadingEnabled = false, rigidSpineIkEnabled = false),
			)
			repeat(10) { skelLow.updatePose() }
			skelLowRef.updatePose()

			assertQuatNear(skelLow.leftElbowTrackerBone.getLocalRotation(), skelLowRef.leftElbowTrackerBone.getLocalRotation(), 0.01, "Ctrl+LA L_ELBOW_TRACKER")
			assertQuatNear(skelLow.leftLowerArmBone.getLocalRotation(), skelLowRef.leftLowerArmBone.getLocalRotation(), 0.01, "Ctrl+LA L_LOWER_ARM stays forearm-owned")
			assertTrue(maxBoneStretchMm(skelLow) < 2e-4, "Ctrl+LA bone stretch violation")
		} finally {
			skelLow.ikHeadingManager.shutdown()
			skelLowRef.ikHeadingManager.shutdown()
		}
	}

	// =========================================================================
	// 9. Guard G1: 004611-style bit-identical freeze (>= 0.5 s static, >= 0.2 s moving)
	// =========================================================================

	@Test
	fun testGuardG1BitIdenticalOpticalFreezeStaticAndMoving() {
		for (moving in listOf(false, true)) {
			BackgroundInput().use { source ->
				val samples = BgSamples()
				val manager = source.skeleton.ikHeadingManager
				val threshold = if (moving) 10 else 25
				val q = DoubleArray(36) { if (it % 4 == 3) 1.0 else 0.0 }
				val p = doubleArrayOf(0.0, 1.62, 0.0)
				val left = doubleArrayOf(-0.28, 1.15, -0.24)
				val right = doubleArrayOf(0.28, 1.15, -0.24)
				for (i in 0..threshold + 5) {
					val ns = 5_000_000_000L + i * 20_000_000L
					val t = i * 0.02
					val r = if (moving) eulerDeg(-20.0, i * 0.9, 10.0) else Quaternion.IDENTITY
					q[28] = r.x.toDouble()
					q[29] = r.y.toDouble()
					q[30] = r.z.toDouble()
					q[31] = r.w.toDouble()
					right[0] += 0.005
					if (i > threshold + 2) left[0] += 0.005
					source.send(manager.backgroundReferenceEstimator, ns, q, DoubleArray(27), p, q, left, right)
					for (hand in source.hands) setLastDataTickNs(hand, ns - 3_000_000L)
					samples.ingest(source.skeleton, source.bus, ns, t, manager.onlineMounting)
					val flags = samples.flags[i]
					if (i < threshold || i > threshold + 2) assertEquals(0, flags and FROZEN)
					// The first representable timestamp after the specified interval.
					if (i in threshold + 1..threshold + 2) assertTrue(flags and FROZEN != 0)
					assertEquals(0, flags and (FROZEN shl 1))
				}
			}
		}

		// Part B: Full 56 s window where L_HAND freezes bit-identical while R_HAND stays active -> L_UA rejected, R_UA converges
		val estFull = newBgEst()
		try {
			val rig = PerArmSyntheticRig().apply {
				psiDriftDeg[2] = 4.0
				psiDriftDeg[7] = -28.0
				psiDriftDeg[8] = 22.0
			}
			val frozenL = doubleArrayOf(-0.30, 1.14, -0.26)
			feedRig(
				estFull, rig, tStartS = 0.0, durationS = 56.0,
				leftArmMode = ARM_ACTIVE, rightArmMode = ARM_ACTIVE,
				lHandOk = true, rHandOk = true,
				perStepOverride = { _, _, pL, _ ->
					pL[0] = frozenL[0]
					pL[1] = frozenL[1]
					pL[2] = frozenL[2]
					true to true
				},
			)
			assertTrue(solve(estFull), "G1 full window solve must succeed")
			val res = estFull.getLatestResult()
			assertEquals(2, res.armCtrlActiveMask, "Frozen L_HAND must leave bit 0 == 0 while healthy R_HAND activates bit 1")
			assertTrue(abs(IkMath.wrapDeg(res.psiBgDeg[8] - 22.0)) < 3.0, "Healthy R_UA must converge to +22 deg, got ${res.psiBgDeg[8]}")
			assertEquals(BackgroundReferenceEstimator.OBS_UNOBSERVABLE, res.obsState[7])

			val drive = ActuatorRig(hasLeft = true, hasRight = true)
			drive.seedConvergedStraps()
			drive.ampScale = 0.0
			drive.stepTicks(2)
			val strap = drive.otpe
			val ah = drive.actuator
			ah.seedRefEqualizeState(DoubleArray(9) { if (it == 7) 14.0 else 0.0 }, isUprightStart = true)
			drive.ampScale = 0.08
			res.rc = ah.currentRc
			res.mountEpoch = strap.currentMountEpoch
			for (s in 0 until 200) drive.advance(res, nowSec = res.tSolveSec + s * 0.02, dtS = 0.02)
			assertEquals(14.0, ah.getAppliedYawDeg(7), 0.0, "Frozen L_HAND must produce 0.000000 deg pull on L_UA")
		} finally {
			estFull.releaseBuffers()
		}
	}

	// =========================================================================
	// 10. Guard G2: Teleport / snap-back despike + (0,0,0) drop + sub-segment ZP
	// =========================================================================

	@Test
	fun testGuardG2TeleportSnapBackDespikeAndZeroDropNoRinging() {
		val estClean = newBgEst()
		val estSpiked = newBgEst()
		try {
			val rig = PerArmSyntheticRig().apply {
				psiDriftDeg[2] = 6.0
				psiDriftDeg[7] = -20.0
				psiDriftDeg[8] = 24.0
			}
			feedRig(
				estClean, rig, tStartS = 0.0, durationS = 56.0,
				leftArmMode = ARM_ACTIVE, rightArmMode = ARM_NONE,
				lHandOk = true, rHandOk = false,
				hasLeftArm = true, hasRightArm = false,
			)
			assertTrue(solve(estClean), "G2 clean baseline must succeed")
			val cleanRes = estClean.getLatestResult()
			val cleanPsiL = cleanRes.psiBgDeg[7]

			// On estSpiked:
			// - L_HAND gets isolated 1.0 m snap-back spikes at t=12s, 28s, 44s AND a 1.0 s (0,0,0) drop at t=20..21s
			// - R_HAND gets repeated 1.0 m snap-back teleports every 0.60 s throughout -> entire jump window rejected!
			feedRig(
				estSpiked,
				rig,
				tStartS = 0.0,
				durationS = 56.0,
				leftArmMode = ARM_ACTIVE,
				rightArmMode = ARM_ACTIVE,
				perStepOverride = { idx, t, pL, pR ->
					val spikeL = (idx in 600..602) || (idx in 1400..1402) || (idx in 2200..2202)
					val zeroDropL = (t >= 20.0 && t < 21.0)
					if (spikeL) {
						pL[0] += 1.0
						pL[2] -= 1.0
					} else if (zeroDropL) {
						pL[0] = 0.0
						pL[1] = 0.0
						pL[2] = 0.0
					}
					if ((idx % 30) == 15) {
						pR[0] += 1.0
						pR[1] += 0.6
					}
					true to true
				},
			)
			assertTrue(solve(estSpiked), "G2 spiked solve must succeed")
			val spikedRes = estSpiked.getLatestResult()

			// L_HAND isolated spikes + zero-drop must NOT ring into valid neighbors and must preserve accurate yaw
			assertEquals(1, spikedRes.armCtrlActiveMask, "L_UA must survive isolated despiked jumps while teleporting R_UA bit 1 must be 0")
			assertTrue(
				abs(IkMath.wrapDeg(spikedRes.psiBgDeg[7] - (-20.0))) < 3.0,
				"G2 despiked L_UA must converge near -20 deg, got ${spikedRes.psiBgDeg[7]} deg",
			)
			assertTrue(
				abs(IkMath.wrapDeg(spikedRes.psiBgDeg[7] - cleanPsiL)) < 1.5,
				"G2 despiked L_UA must match clean baseline ($cleanPsiL deg) without ZP ringing, got ${spikedRes.psiBgDeg[7]} deg",
			)

			// Teleport-flooded R_UA must be completely rejected
			assertEquals(BackgroundReferenceEstimator.OBS_UNOBSERVABLE, spikedRes.obsState[8])
			assertEquals(0f, spikedRes.armCtrlDeffM[1], 0f)
		} finally {
			estClean.releaseBuffers()
			estSpiked.releaseBuffers()
		}
	}

	// =========================================================================
	// 11. Guard G4: Desk-rest, stomach-rest while walking, and 0.4 mm sub-mm lock
	// =========================================================================

	@Test
	fun testGuardG4DeskRestStomachRestAndSubMmLock() {
		// Subcase A: Desk-rest (hpStd < 0.04)
		val estDesk = newBgEst()
		try {
			val rig = PerArmSyntheticRig().apply { psiDriftDeg[7] = -25.0 }
			feedRig(estDesk, rig, 0.0, 48.0, leftArmMode = ARM_DESK_REST, rightArmMode = ARM_NONE, lHandOk = true, rHandOk = false)
			assertTrue(solve(estDesk))
			assertEquals(0, estDesk.getLatestResult().armCtrlActiveMask and 1, "G4 desk-rest (hpStd < 0.04) must reject L_UA")
		} finally {
			estDesk.releaseBuffers()
		}

		// Subcase B: Stomach-rest while walking widely (hpStd >= 0.15 m, relStd < 0.01 m)
		val estStomach = newBgEst()
		try {
			val rig = PerArmSyntheticRig().apply {
				bodyWalkAmpM = 0.25 // Large horizontal room walk -> world hpStd >> 0.04 m!
				psiDriftDeg[7] = 27.0
			}
			feedRig(estStomach, rig, 0.0, 48.0, leftArmMode = ARM_STOMACH_REST, rightArmMode = ARM_NONE, lHandOk = true, rHandOk = false)
			assertTrue(solve(estStomach))
			assertEquals(0, estStomach.getLatestResult().armCtrlActiveMask and 1, "G4 stomach-rest (relStd < 0.04 while walking) must reject L_UA")
		} finally {
			estStomach.releaseBuffers()
		}

		// Subcase C: 0.4 mm sub-mm lock over >= 1.5 s inside active bins while arm/HMD moves
		val estSubMm = newBgEst()
		try {
			val rig = PerArmSyntheticRig().apply {
				psiDriftDeg[7] = -22.0
				psiDriftDeg[8] = 19.0
			}
			feedRig(estSubMm, rig, 0.0, 56.0, leftArmMode = ARM_SUBMM_LOCK, rightArmMode = ARM_ACTIVE, lHandOk = true, rHandOk = true)
			assertTrue(solve(estSubMm))
			val res = estSubMm.getLatestResult()
			assertEquals(2, res.armCtrlActiveMask, "G4 0.4 mm sub-mm lock must reject L_UA (bit 0 == 0) while active R_UA (bit 1) passes")

			val drive = ActuatorRig(hasLeft = true, hasRight = true)
			drive.seedConvergedStraps()
			drive.ampScale = 0.0
			drive.stepTicks(2)
			val strap = drive.otpe
			val ah = drive.actuator
			ah.seedRefEqualizeState(DoubleArray(9) { if (it == 7) -9.5 else 0.0 }, isUprightStart = true)
			drive.ampScale = 0.08
			res.rc = ah.currentRc
			res.mountEpoch = strap.currentMountEpoch
			for (s in 0 until 200) drive.advance(res, nowSec = res.tSolveSec + s * 0.02, dtS = 0.02)
			assertEquals(-9.5, ah.getAppliedYawDeg(7), 0.0, "G4 sub-mm locked L_UA must have 0.000000 deg pull")
		} finally {
			estSubMm.releaseBuffers()
		}
	}

	// =========================================================================
	// 12. Guard G5: Quest Pro smooth drift-away while UA & CHEST IMUs motionless
	// =========================================================================

	@Test
	fun testGuardG5QuestProSmoothDriftAway() {
		val est = newBgEst()
		try {
			val rig = PerArmSyntheticRig().apply {
				staticTorso = true // CHEST & body IMUs completely motionless
				psiDriftDeg[7] = -25.0
			}
			feedRig(
				est, rig, tStartS = 0.0, durationS = 48.0,
				leftArmMode = ARM_QUEST_DRIFT, rightArmMode = ARM_NONE,
				lHandOk = true, rHandOk = false,
				hasLeftArm = true, hasRightArm = false,
			)
			assertTrue(solve(est), "G5 Quest Pro drift solve must execute cleanly")
			val res = est.getLatestResult()
			assertEquals(0, res.armCtrlActiveMask and 1, "G5 Quest Pro smooth controller drift with static UA/CHEST must be rejected")
			assertEquals(BackgroundReferenceEstimator.OBS_UNOBSERVABLE, res.obsState[7])
		} finally {
			est.releaseBuffers()
		}
	}

	// =========================================================================
	// 13. Guard G6: 103616-style > 5 cm optical <-> controller d_eff mode switch
	// =========================================================================

	@Test
	fun testGuardG6DeffOpticalControllerModeSwitch() {
		val est = newBgEst()
		try {
			val rig = PerArmSyntheticRig().apply {
				psiDriftDeg[2] = 6.0
				psiDriftDeg[7] = -22.0
				armDeffM[0] = 0.36 // Controller grip: L_la(0.25) + 0.11 = 0.36 m
			}
			// First 40 s (5 bins): controller grip d_eff = 0.36 m
			feedRig(
				est, rig, tStartS = 0.0, durationS = 40.0,
				leftArmMode = ARM_ACTIVE, rightArmMode = ARM_NONE,
				lHandOk = true, rHandOk = false,
				hasLeftArm = true, hasRightArm = false,
			)
			// Mid-window switch (-0.09 m -> optical hand tracking d_eff = 0.27 m) across 32 s (4 bins >= 2 bins / 16 s)
			rig.armDeffM[0] = 0.27
			feedRig(
				est, rig, tStartS = 40.0, durationS = 32.0,
				leftArmMode = ARM_ACTIVE, rightArmMode = ARM_NONE,
				lHandOk = true, rHandOk = false,
				hasLeftArm = true, hasRightArm = false,
			)
			assertTrue(solve(est), "G6 mode-switch solve must succeed")
			val res = est.getLatestResult()
			assertEquals(
				1,
				res.armCtrlActiveMask,
				"G6 post-switch L_UA must stay active (deff=${res.armCtrlDeffM[0]}, psi=${res.psiBgDeg[7]}, sig=${res.armCtrlSigmaDeg[0]})",
			)
			assertTrue(
				abs(res.armCtrlDeffM[0] - 0.27f) < 0.025f,
				"G6 must re-solve post-switch d_eff to ~0.27 m (not stuck at 0.36 m), got ${res.armCtrlDeffM[0]} m",
			)
			assertTrue(
				abs(IkMath.wrapDeg(res.psiBgDeg[7] - (-22.0))) < 3.5,
				"G6 mode switch must NOT pull arm yaw off -22.0 deg truth, got ${res.psiBgDeg[7]} deg",
			)
		} finally {
			est.releaseBuffers()
		}

		// Subcase B (Fix 1 regression): a clean fit (|medSignedRes| <= 0.04, medAbsRes <= 0.055) with
		// realistic 1.5 cm grip jitter must NEVER trigger a false G6 d_eff crash or runaway > L_la + 0.145!
		val estClean = newBgEst()
		try {
			val rigClean = PerArmSyntheticRig().apply {
				psiDriftDeg[2] = 6.0
				psiDriftDeg[8] = -18.0
				armDeffM[1] = 0.36
			}
			feedRig(
				estClean,
				rigClean,
				tStartS = 0.0,
				durationS = 72.0,
				leftArmMode = ARM_NONE,
				rightArmMode = ARM_ACTIVE,
				lHandOk = false,
				rHandOk = true,
				hasLeftArm = false,
				hasRightArm = true,
				perStepOverride = { _, t, _, pR ->
					// 1.8 cm gentle forearm/grip perturbation (well inside clean fit |medSignedRes| <= 0.04)
					pR[0] += 0.015 * sin(2.0 * PI * 0.13 * t)
					pR[2] += 0.012 * cos(2.0 * PI * 0.17 * t)
					false to true
				},
			)
			assertTrue(solve(estClean), "G6 clean-fit regression solve must succeed")
			val resClean = estClean.getLatestResult()
			assertEquals(2, resClean.armCtrlActiveMask, "Clean-fit R_UA must stay active without false G6 crash")
			val maxAllowedDeff = (rigClean.lowerArmLenM + 0.145 + 0.002).toFloat()
			assertTrue(
				resClean.armCtrlDeffM[1] in 0.32f..maxAllowedDeff,
				"Clean-fit d_eff must stay near 0.36 m and <= L_la+0.145 ($maxAllowedDeff m), got ${resClean.armCtrlDeffM[1]} m",
			)
			assertTrue(
				abs(IkMath.wrapDeg(resClean.psiBgDeg[8] - (-18.0))) < 3.5,
				"Clean-fit R_UA yaw must stay near -18.0 deg without false G6 crash, got ${resClean.psiBgDeg[8]} deg",
			)
		} finally {
			estClean.releaseBuffers()
		}
	}

	// =========================================================================
	// 14. Guard G7: Swapped L/R controllers
	// =========================================================================

	@Test
	fun testGuardG7SwappedLeftRightControllers() {
		val est = newBgEst()
		try {
			val rig = PerArmSyntheticRig().apply {
				psiDriftDeg[2] = 5.0
				psiDriftDeg[7] = -20.0
				psiDriftDeg[8] = 25.0
			}
			feedRig(
				est, rig, tStartS = 0.0, durationS = 56.0,
				leftArmMode = ARM_ACTIVE, rightArmMode = ARM_ACTIVE,
				lHandOk = true, rHandOk = true,
				hasLeftArm = true, hasRightArm = true,
				swapHands = true,
			)
			assertTrue(solve(est), "G7 swapped controllers solve must complete")
			val res = est.getLatestResult()
			assertEquals(0, res.armCtrlActiveMask, "G7 swapped L/R controllers MUST suppress controller fusion on BOTH arms")
			assertEquals(BackgroundReferenceEstimator.OBS_UNOBSERVABLE, res.obsState[7])
			assertEquals(BackgroundReferenceEstimator.OBS_UNOBSERVABLE, res.obsState[8])
		} finally {
			est.releaseBuffers()
		}
	}

	// =========================================================================
	// 15. Guard G8: Bimodal mirror-root HOLD
	// =========================================================================

	@Test
	fun testGuardG8BimodalMirrorRootHold() {
		val est = newBgEst()
		try {
			val rig = PerArmSyntheticRig().apply {
				psiDriftDeg[2] = 0.0
				// Two exact symmetric mirror roots at +50 deg and -50 deg (100 deg > 45 deg apart, symmetric around 0 deg!)
				psiDriftDeg[7] = 50.0
			}
			feedRig(
				est, rig, tStartS = 0.0, durationS = 56.0,
				leftArmMode = ARM_BIMODAL_MIRROR, rightArmMode = ARM_NONE,
				lHandOk = true, rHandOk = false,
				hasLeftArm = true, hasRightArm = false,
			)
			assertTrue(solve(est), "G8 bimodal solve must complete")
			val res = est.getLatestResult()
			assertTrue(res.obsState[2] != 0, "A missing torso anchor would make the mirror control vacuous")
			assertEquals(0.0, res.armDiagPrec[0])
			assertEquals(0, res.armCtrlActiveMask and 1, "G8 bimodal posterior MUST keep armCtrlActiveMask bit 0 == 0 (HOLD)")
			assertEquals(BackgroundReferenceEstimator.OBS_UNOBSERVABLE, res.obsState[7])

			val drive = ActuatorRig(hasLeft = true, hasRight = true)
			drive.seedConvergedStraps()
			drive.ampScale = 0.0
			drive.stepTicks(2)
			val strap = drive.otpe
			val ah = drive.actuator
			ah.seedRefEqualizeState(DoubleArray(9) { if (it == 7) -13.5 else 0.0 }, isUprightStart = true)
			drive.ampScale = 0.08
			res.rc = ah.currentRc
			res.mountEpoch = strap.currentMountEpoch
			for (s in 0 until 200) drive.advance(res, nowSec = res.tSolveSec + s * 0.02, dtS = 0.02)
			assertEquals(-13.5, ah.getAppliedYawDeg(7), 0.0, "G8 bimodal HOLD must have 0.000000 deg bleed")
		} finally {
			est.releaseBuffers()
		}
	}
	// =========================================================================
	// 18. Regression (074153): Unobserved or diverged CHEST suppresses arm fusion
	// =========================================================================

	@Test
	fun testUnobservedOrDivergedChestSuppressesControllerArmFusion() {
		// (a) BgRef suppresses armCtrlActiveMask, clears arm slots 7..8, and does not commit biased arm priors
		//     when CHEST (slot 2) is OBS_UNOBSERVABLE.
		val est = newBgEst()
		try {
			val rig = PerArmSyntheticRig().apply {
				staticTorso = true // CHEST & body IMUs stay motionless -> obsState[IMU_CHEST] == OBS_UNOBSERVABLE
				psiDriftDeg[2] = 101.48
				psiDriftDeg[7] = -24.0
				psiDriftDeg[8] = 30.46
			}
			feedRig(
				est,
				rig,
				tStartS = 0.0,
				durationS = 56.0,
				leftArmMode = ARM_ACTIVE,
				rightArmMode = ARM_ACTIVE,
				lHandOk = true,
				rHandOk = true,
				hasLeftArm = true,
				hasRightArm = true,
			)
			assertTrue(solve(est), "Static-torso BgRef solve must succeed")
			val res = est.getLatestResult()
			assertEquals(
				BackgroundReferenceEstimator.OBS_UNOBSERVABLE,
				res.obsState[IkDefaults.IMU_CHEST],
				"Static torso must keep CHEST OBS_UNOBSERVABLE",
			)
			assertEquals(0, res.armCtrlActiveMask, "Unobserved CHEST must force armCtrlActiveMask == 0")
			for (slot in intArrayOf(IkDefaults.IMU_L_UA, IkDefaults.IMU_R_UA)) {
				assertEquals(BackgroundReferenceEstimator.OBS_UNOBSERVABLE, res.obsState[slot], "Slot $slot must stay OBS_UNOBSERVABLE")
				assertEquals(90.0, res.sigmaBgDeg[slot], 1e-12, "Slot $slot sigmaBgDeg must be 90.0")
				assertEquals(0.0, res.armDiagPrec[slot - 7])
				assertFalse(res.armEvidenceSec[slot - 7].isFinite())
			}
		} finally {
			est.releaseBuffers()
		}

		// (b) HeadingActuator.stepHeading defense-in-depth:
		//     holds 0.000000 deg when CHEST is OBS_UNOBSERVABLE, sigmaBgDeg[CHEST] > 15 deg,
		//     or psiBgDeg[CHEST] diverges +101.48 deg from appliedYawDeg[CHEST].
		val drive = ActuatorRig(hasLeft = true, hasRight = true)
		drive.seedConvergedStraps()
		drive.ampScale = 0.0
		drive.stepTicks(2)
		val strap = drive.otpe
		val ah = drive.actuator
		val seedYaw = DoubleArray(9)
		seedYaw[IkDefaults.IMU_CHEST] = 0.0
		seedYaw[IkDefaults.IMU_L_UA] = -8.0
		seedYaw[IkDefaults.IMU_R_UA] = 12.0
		ah.seedRefEqualizeState(seedYaw, isUprightStart = true)

		fun makeArmBgRes(seq: Long, chObs: Int, chPsi: Double, chSig: Double): BackgroundReferenceEstimator.BackgroundReferenceResult = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			valid = true
			solveSeq = seq
			rc = ah.currentRc
			mountEpoch = strap.currentMountEpoch
			tPubSec = 210.51
			tSolveSec = 210.51
			windowEndTSec = tSolveSec
			hasLeftArm = true
			hasRightArm = true
			obsState[IkDefaults.IMU_CHEST] = chObs
			psiBgDeg[IkDefaults.IMU_CHEST] = chPsi
			sigmaBgDeg[IkDefaults.IMU_CHEST] = chSig
			armCtrlActiveMask = 3
			obsState[IkDefaults.IMU_L_UA] = BackgroundReferenceEstimator.OBS_OBSERVED
			psiBgDeg[IkDefaults.IMU_L_UA] = -30.0
			sigmaBgDeg[IkDefaults.IMU_L_UA] = 4.0
			armEvidenceSec.fill(tPubSec)
			armDiagPrec.fill(160.0)
			armCtrlSigmaDeg.fill(4f)
			obsState[IkDefaults.IMU_R_UA] = BackgroundReferenceEstimator.OBS_OBSERVED
			psiBgDeg[IkDefaults.IMU_R_UA] = 30.46
			sigmaBgDeg[IkDefaults.IMU_R_UA] = 4.0
		}

		// Case b1: OBS_UNOBSERVABLE chest -> exact 0.000000 deg bleed
		// Supply motion so a quiet veto cannot hide a missing chest check.
		drive.ampScale = 0.08
		val bgUnobs = makeArmBgRes(seq = 1L, chObs = BackgroundReferenceEstimator.OBS_UNOBSERVABLE, chPsi = 0.0, chSig = 2.0)
		for (s in 0 until 200) {
			assertFalse(
				drive.advance(bgUnobs, nowSec = 210.51 + s * 0.02, dtS = 0.02),
				"OBS_UNOBSERVABLE CHEST must suppress controller arm fusion",
			)
		}
		assertEquals(-8.0, ah.getAppliedYawDeg(IkDefaults.IMU_L_UA), 0.0, "OBS_UNOBSERVABLE CHEST must hold L_UA at 0.000000 deg bleed")
		assertEquals(12.0, ah.getAppliedYawDeg(IkDefaults.IMU_R_UA), 0.0, "OBS_UNOBSERVABLE CHEST must hold R_UA at 0.000000 deg bleed")

		// Case b2: Diverged psiBgDeg[CHEST] = +101.48 deg vs appliedYawDeg[CHEST] = 0.0 deg -> exact 0.000000 deg bleed
		val bgDiverged = makeArmBgRes(seq = 2L, chObs = BackgroundReferenceEstimator.OBS_OBSERVED, chPsi = 101.48, chSig = 2.0)
		for (s in 0 until 200) {
			assertFalse(
				drive.advance(bgDiverged, nowSec = 215.0 + s * 0.02, dtS = 0.02),
				"Diverged CHEST (+101.48 deg) must suppress controller arm fusion",
			)
		}
		assertEquals(-8.0, ah.getAppliedYawDeg(IkDefaults.IMU_L_UA), 0.0, "Diverged CHEST must hold L_UA at 0.000000 deg bleed")
		assertEquals(12.0, ah.getAppliedYawDeg(IkDefaults.IMU_R_UA), 0.0, "Diverged CHEST must hold R_UA at 0.000000 deg bleed")

		// Case b3: High-uncertainty CHEST (sigmaBgDeg = 20.0 > 15.0 deg) -> exact 0.000000 deg bleed
		val bgHighSig = makeArmBgRes(seq = 3L, chObs = BackgroundReferenceEstimator.OBS_OBSERVED, chPsi = 2.0, chSig = 20.0)
		for (s in 0 until 200) {
			// Leave three seconds to drain both motion windows before b4.
			if (s == 50) drive.ampScale = 0.0
			assertFalse(
				drive.advance(bgHighSig, nowSec = 220.0 + s * 0.02, dtS = 0.02),
				"Uncertain CHEST (sigma > 15 deg) must suppress controller arm fusion",
			)
		}
		assertEquals(-8.0, ah.getAppliedYawDeg(IkDefaults.IMU_L_UA), 0.0, "Uncertain CHEST must hold L_UA at 0.000000 deg bleed")
		assertEquals(12.0, ah.getAppliedYawDeg(IkDefaults.IMU_R_UA), 0.0, "Uncertain CHEST must hold R_UA at 0.000000 deg bleed")

		// Case b4: Positive control - credible & consistent CHEST allows clean convergence
		val bgCredible = makeArmBgRes(seq = 4L, chObs = BackgroundReferenceEstimator.OBS_OBSERVED, chPsi = 5.0, chSig = 2.0)
		drive.followArmResult(bgCredible, 225.0, 600)
		assertEquals(-30.0, ah.getAppliedYawDeg(IkDefaults.IMU_L_UA), 0.20, "Credible CHEST must converge L_UA to -30.0 deg")
		assertEquals(30.46, ah.getAppliedYawDeg(IkDefaults.IMU_R_UA), 0.20, "Credible CHEST must converge R_UA to +30.46 deg")
	}
}

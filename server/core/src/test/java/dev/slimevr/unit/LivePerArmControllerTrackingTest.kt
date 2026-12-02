package dev.slimevr.unit

import com.sun.management.ThreadMXBean
import dev.slimevr.tracking.processor.Bone
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigToggles
import dev.slimevr.tracking.processor.ik.AutoHeadingOriKotlinNet
import dev.slimevr.tracking.processor.ik.AutoHeadingRecovery
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator
import dev.slimevr.tracking.processor.ik.CooperativePacer
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.IkHeadingConfig
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.EulerAngles
import io.github.axisangles.ktmath.EulerOrder
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import java.lang.management.ManagementFactory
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
 *  - TinyOri single-hand NaN sanitization isolation
 *  - Controller-mode downstream arm bone ownership in HumanSkeleton (0 mm stretch, 0 compounding)
 *  - Full 8-layer controller guard verification (G1, G2, G4, G5, G6, G7, G8)
 *  - Bumpless handoff, bgLiveDiag[7..8] = 0 zero-shrink, 0.000000 deg bleed, pure-IMU fallback
 *  - Arena <= 6.50 MiB, 0 B/slice ThreadMXBean steady-state allocation, <= 0.50 ms slice cap
 */
class LivePerArmControllerTrackingTest {

	companion object {
		private const val DEG = PI / 180.0
		private const val RFLAG_LHAND_OK = 1 shl 10
		private const val RFLAG_RHAND_OK = 1 shl 11
		private const val RFLAG_LHAND_FROZEN = 1 shl 18
		private const val RFLAG_RHAND_FROZEN = 1 shl 19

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

		private fun readRingFlags(est: BackgroundReferenceEstimator, seq: Long): Int {
			val arenaFld = BackgroundReferenceEstimator::class.java.getDeclaredField("arena")
			arenaFld.isAccessible = true
			val arena = arenaFld.get(est) ?: error("BgRef arena is null")
			val flagsFld = arena.javaClass.getDeclaredField("ringFlags")
			flagsFld.isAccessible = true
			val flags = flagsFld.get(arena) as IntArray
			return flags[(seq and (BackgroundReferenceEstimator.RING_CAP - 1).toLong()).toInt()]
		}

		private fun readBgLiveDiag(ah: AutoHeadingRecovery): DoubleArray {
			val fld = AutoHeadingRecovery::class.java.getDeclaredField("bgLiveDiag")
			fld.isAccessible = true
			return (fld.get(ah) as DoubleArray).copyOf()
		}

		private fun readArmFilteredHandPos(est: BackgroundReferenceEstimator): FloatArray {
			val arenaFld = BackgroundReferenceEstimator::class.java.getDeclaredField("arena")
			arenaFld.isAccessible = true
			val arena = arenaFld.get(est) ?: error("BgRef arena is null")
			val bufFld = arena.javaClass.getDeclaredField("trkBufB")
			bufFld.isAccessible = true
			return bufFld.get(arena) as FloatArray
		}

		private fun readArmBinWeffCount(est: BackgroundReferenceEstimator, maxBins: Int): Int {
			val arenaFld = BackgroundReferenceEstimator::class.java.getDeclaredField("arena")
			arenaFld.isAccessible = true
			val arena = arenaFld.get(est) ?: error("BgRef arena is null")
			val obsFld = arena.javaClass.getDeclaredField("gridObs")
			obsFld.isAccessible = true
			val obs = obsFld.get(arena) as DoubleArray
			// HMM_BIN_META_OFF = 24000, HMM_BIN_META_STRIDE = 12, BM_WEFF = 2
			val metaOffFld = BackgroundReferenceEstimator::class.java.getDeclaredField("HMM_BIN_META_OFF")
			metaOffFld.isAccessible = true
			val metaStrideFld = BackgroundReferenceEstimator::class.java.getDeclaredField("HMM_BIN_META_STRIDE")
			metaStrideFld.isAccessible = true
			val weffFld = BackgroundReferenceEstimator::class.java.getDeclaredField("BM_WEFF")
			weffFld.isAccessible = true
			val metaOff = metaOffFld.getInt(null)
			val metaStride = metaStrideFld.getInt(null)
			val bmWeff = weffFld.getInt(null)
			var active = 0
			for (m in 0 until maxBins) {
				if (obs[metaOff + m * metaStride + bmWeff] > 0.0) active++
			}
			return active
		}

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
	private class PerArmSyntheticRig {
		val qImu = DoubleArray(36)
		val aWorld = DoubleArray(27)
		val pHmd = DoubleArray(3)
		val qHmd = DoubleArray(4)
		val pLeftHand = DoubleArray(3)
		val pRightHand = DoubleArray(3)
		val psiDriftDeg = DoubleArray(9)

		var standHeightM: Double = 1.62
		var headShiftM: Double = BackgroundReferenceEstimator.DEFAULT_HEAD_SHIFT
		var neckLengthM: Double = BackgroundReferenceEstimator.DEFAULT_NECK_LENGTH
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
						// Using R_y(phiU) * R_x(-thetaTilt): col1 = [sin(phiU)*sin(theta), cos(theta), cos(phiU)*sin(theta)]
						// Wait: R_x(pitch) col1 = [0, cos(pitch), sin(pitch)]? Let's use eulerYxzToMat3(yaw, pitch, 0):
						// out[1] = sy*sx, out[4] = cx, out[7] = cy*sx -> -col1 = [-sy*sx, -cx, -cy*sx].
						// With pitch = -thetaTilt (sx = -sin(thetaTilt)): -col1 = [sin(phiU)*sin(theta), -cos(theta), cos(phiU)*sin(theta)]!
						eulerYxzToMat3(phiU, -thetaTilt, 0.0, rTrue[slot])
						val uax = -rTrue[slot][1]
						val uay = -rTrue[slot][4]
						val uaz = -rTrue[slot][7]
						val pElX = pSh[0] + upperArmLenM * uax
						val pElY = pSh[1] + upperArmLenM * uay
						val pElZ = pSh[2] + upperArmLenM * uaz
						// Place hand at azimuth phiH = gamma (constant offset -beta from phiU) at exact distance dCtrl from elbow!
						// Choose h = [rH * sin(gamma), hY, rH * cos(gamma)] such that |h - lUa * u_arm| == dCtrl exactly!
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
		for (i in 0 until steps) {
			val t = tStartS + i * dtS
			val nowNs = baseNs + (t * 1e9).toLong()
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
			est.ingestDirect(
				nowNs = nowNs,
				qImuXyzw9x4 = rig.qImu,
				aWorld9x3 = rig.aWorld,
				pHmd3 = rig.pHmd,
				qHmdXyzw4 = rig.qHmd,
				pLeftHand3 = if (lOk) pLUse else null,
				lHandOk = lOk,
				pRightHand3 = if (rOk) pRUse else null,
				rHandOk = rOk,
				mode6T = mode6T,
				hasLeftArm = hasLeftArm,
				hasRightArm = hasRightArm,
			)
			lastNs = nowNs
		}
		return lastNs
	}

	private fun newBgEst(runMounting: Boolean = false): BackgroundReferenceEstimator {
		val est = BackgroundReferenceEstimator(startBackgroundWorker = false)
		est.runMountingPass = runMounting
		est.runArmFixB = true
		est.warmStartEnabled = true
		est.useCalDebias = false
		return est
	}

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
				assertTrue(est0.solveOnceForTest(paced = false), "$tag + 0 ctrl solve must succeed")
				assertTrue(est2.solveOnceForTest(paced = false), "$tag + 2 ctrl solve must succeed")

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
			assertTrue(estL.solveOnceForTest(paced = false), "8T L-only solve must succeed")
			val res = estL.getLatestResult()
			assertEquals(1, res.armCtrlActiveMask, "8T L-only must activate ONLY bit 0")
			assertTrue(abs(IkMath.wrapDeg(res.psiBgDeg[7] - (-24.0))) < 3.0, "8T L_UA error: got ${res.psiBgDeg[7]} deg")
			assertEquals(BackgroundReferenceEstimator.OBS_OBSERVED, res.obsState[7])
			assertTrue(abs(res.armCtrlDeffM[0] - 0.36f) < 0.025f, "8T L_UA d_eff expected ~0.36 m, got ${res.armCtrlDeffM[0]}")
			assertEquals(BackgroundReferenceEstimator.OBS_UNOBSERVABLE, res.obsState[8])
			assertEquals(0.0, res.psiBgDeg[8], 1e-12)
			assertEquals(90.0, res.sigmaBgDeg[8], 1e-12)
			assertEquals(0f, res.armCtrlDeffM[1], 0f)

			val strap = OnlineTrackerPositionEstimator()
			val ah = AutoHeadingRecovery(strap)
			ah.setEnabledState(true)
			ah.setActiveTopologyForTest(waist = true, leftArm = true, rightArm = false)
			ah.setCouplingForBgTest(svfBandOk = false, pausedPosture = false, svfNodeInfo9 = DoubleArray(9) { 500.0 }, uprightFrac = 1.0, seated = false)
			res.rc = ah.currentRc
			res.mountEpoch = strap.currentMountEpoch
			for (s in 0 until 600) {
				assertTrue(ah.stepBackgroundHeadingFusion(res, nowSec = res.tPubSec + s * 0.10, dtS = 0.10))
			}
			assertTrue(ah.isArmCtrlAnchoredForTest(0), "8T L_UA must anchor")
			assertFalse(ah.isArmCtrlAnchoredForTest(1), "8T absent R_UA must stay unanchored")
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
			assertTrue(estR.solveOnceForTest(paced = false), "8T R-only solve must succeed")
			val res = estR.getLatestResult()
			assertEquals(2, res.armCtrlActiveMask, "8T R-only must activate ONLY bit 1")
			assertTrue(abs(IkMath.wrapDeg(res.psiBgDeg[8] - 28.0)) < 3.0, "8T R_UA error: got ${res.psiBgDeg[8]} deg")
			assertEquals(BackgroundReferenceEstimator.OBS_OBSERVED, res.obsState[8])
			assertTrue(abs(res.armCtrlDeffM[1] - 0.36f) < 0.025f, "8T R_UA d_eff expected ~0.36 m, got ${res.armCtrlDeffM[1]}")
			assertEquals(BackgroundReferenceEstimator.OBS_UNOBSERVABLE, res.obsState[7])
			assertEquals(0.0, res.psiBgDeg[7], 1e-12)
			assertEquals(90.0, res.sigmaBgDeg[7], 1e-12)
			assertEquals(0f, res.armCtrlDeffM[0], 0f)

			val strap = OnlineTrackerPositionEstimator()
			val ah = AutoHeadingRecovery(strap)
			ah.setEnabledState(true)
			ah.setActiveTopologyForTest(waist = true, leftArm = false, rightArm = true)
			ah.setCouplingForBgTest(svfBandOk = false, pausedPosture = false, svfNodeInfo9 = DoubleArray(9) { 500.0 }, uprightFrac = 1.0, seated = false)
			res.rc = ah.currentRc
			res.mountEpoch = strap.currentMountEpoch
			for (s in 0 until 700) {
				assertTrue(ah.stepBackgroundHeadingFusion(res, nowSec = res.tPubSec + s * 0.10, dtS = 0.10))
			}
			assertFalse(ah.isArmCtrlAnchoredForTest(0), "8T absent L_UA must stay unanchored")
			assertTrue(ah.isArmCtrlAnchoredForTest(1), "8T R_UA must anchor")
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
				assertTrue(est.solveOnceForTest(paced = false), "9T + 1 ctrl (side=$ctrlSide) solve must succeed")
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

				// Verify controllerless arm stays unanchored in AutoHeadingRecovery and pure-IMU path does NOT
				// suffer armWalkReleaseZero erase during walking when oriYawDeg is near 0!
				val strap = OnlineTrackerPositionEstimator()
				val ah = AutoHeadingRecovery(strap)
				ah.setEnabledState(true)
				ah.setActiveTopologyForTest(waist = true, leftArm = true, rightArm = true)
				val seed = DoubleArray(9)
				seed[passiveSlot] = 16.0
				ah.setAppliedYawDegForTest(seed)
				ah.setTargetSafeDegForTest(DoubleArray(9) { if (it == passiveSlot) 18.0 else 0.0 })
				ah.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = DoubleArray(9) { 500.0 }, uprightFrac = 1.0, seated = false)
				res.rc = ah.currentRc
				res.mountEpoch = strap.currentMountEpoch
				for (s in 0 until 700) {
					ah.stepMheDtForTest(0.10)
					ah.stepBackgroundHeadingFusion(res, nowSec = res.tPubSec + s * 0.10, dtS = 0.10)
				}
				assertTrue(ah.isArmCtrlAnchoredForTest(ctrlSide), "Controller-bearing arm $ctrlSide must anchor")
				assertFalse(ah.isArmCtrlAnchoredForTest(passiveSide), "Controllerless arm $passiveSide must stay unanchored")
				assertEquals(res.psiBgDeg[activeSlot], ah.getAppliedYawDeg(activeSlot), 0.20)
				// Controllerless arm responds to pure-IMU MHE target +18 deg (not frozen and not erased)
				assertTrue(ah.getAppliedYawDeg(passiveSlot) > 16.5, "Controllerless arm must track pure-IMU MHE toward +18 deg, got ${ah.getAppliedYawDeg(passiveSlot)}")

				// Explicitly verify fuseSvf4AndTinyOri does NOT trigger old armWalkReleaseZero erase on controllerless arm
				val svfWalk = AutoHeadingRecovery.Svf4HeadingResult(
					corObsDeg = DoubleArray(9) { if (it == passiveSlot) 16.0 else 0.0 },
					maskObs = BooleanArray(9) { it < 7 },
					nodeInfo = DoubleArray(9) { if (it < 7) 600.0 else 40.0 },
					chInfo = 600.0,
					uprightFrac = 0.98,
					meanEdgeR = 0.94,
					tstAcRms = 0.65,
				)
				val oriZeroArm = AutoHeadingOriKotlinNet.InferenceResult(
					corObsDeg = DoubleArray(9) { 0.0 },
					corZfirmDeg = DoubleArray(9) { 0.0 },
					maskZfirm = BooleanArray(9) { false },
					relSigDeg = DoubleArray(8) { 10.0 },
					roomSigDeg = 10.0,
				)
				val fused = AutoHeadingRecovery.fuseSvf4AndTinyOri(
					svf = svfWalk,
					ori = oriZeroArm,
					upFrac = 0.98,
					calAcRms = 0.65,
					tstAcRms = 0.65,
					appliedYawDeg = DoubleArray(9) { if (it == passiveSlot) 16.0 else 0.0 },
				)
				assertEquals(
					16.0,
					fused.fusSafeDeg[passiveSlot],
					1e-9,
					"Pure-IMU arm slot $passiveSlot must HOLD +16.0 deg during walking without armWalkReleaseZero erase",
				)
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
			assertTrue(est.solveOnceForTest(paced = false), "9T + 1 active / 1 desk-rested solve must succeed")
			val res = est.getLatestResult()
			assertEquals(1, res.armCtrlActiveMask, "Only active L_UA (bit 0) may activate; desk-rested R_UA bit 1 must be 0")
			assertTrue(abs(IkMath.wrapDeg(res.psiBgDeg[7] - (-26.0))) < 3.0, "Active L_UA error: got ${res.psiBgDeg[7]} deg")
			assertEquals(0f, res.armCtrlDeffM[1], 0f, "Desk-rested R_UA must not publish d_eff")

			val strap = OnlineTrackerPositionEstimator()
			val ah = AutoHeadingRecovery(strap)
			ah.setEnabledState(true)
			ah.setActiveTopologyForTest(waist = true, leftArm = true, rightArm = true)
			ah.setAppliedYawDegForTest(DoubleArray(9) { if (it == 8) 12.0 else 0.0 })
			ah.setCouplingForBgTest(svfBandOk = false, pausedPosture = false, svfNodeInfo9 = DoubleArray(9) { 500.0 }, uprightFrac = 1.0, seated = false)
			res.rc = ah.currentRc
			res.mountEpoch = strap.currentMountEpoch
			for (s in 0 until 700) {
				assertTrue(ah.stepBackgroundHeadingFusion(res, nowSec = res.tPubSec + s * 0.10, dtS = 0.10))
			}
			assertTrue(ah.isArmCtrlAnchoredForTest(0))
			assertFalse(ah.isArmCtrlAnchoredForTest(1))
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
			assertTrue(est.solveOnceForTest(paced = false), "Mid-window hot-plug solve must succeed")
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
			assertTrue(estShort.solveOnceForTest(paced = false), "Short post-hot-plug solve must succeed")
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

			// Warm up 18 s @ 100 Hz with R_UA still resting so torso/leg edges (0..5, 8) converge GREEN
			// while R_UA edge 7 stays unlocked & ready to prove live uninterrupted accumulation during L_UA faults!
			var nowNs = 10_000_000_000L
			val dtS = 0.01
			for (i in 0 until 1800) {
				pushAll(nowNs, i * dtS, updateLeftArm = true, freezeRightArmMotion = true)
				strap.updateFromSkeleton(skel, nowNs)
				nowNs += 10_000_000L
			}
			assertTrue(strap.svfValid, "SVF4 must be valid after warmup")
			assertTrue(
				strap.isTorsoLegAllGreen(),
				"Torso & leg edges (0..5, 8) must be GREEN (eigs=${(0..8).map { "%.1f".format(strap.getEdgeOnlineMinEigForTest(it)) }})",
			)
			val rUaEigBefore = strap.getEdgeOnlineMinEigForTest(7)

			// Subcase A: L_UA RF dropout (stale lastDataTickNs > MAX_AGE_MS for 2.5 s) while R_UA actively moves
			for (i in 1800 until 2050) {
				pushAll(nowNs, i * dtS, updateLeftArm = false, freezeRightArmMotion = false)
				assertTrue(strap.updateFromSkeleton(skel, nowNs), "L_UA RF dropout must NOT stall OnlineTrackerPositionEstimator")
				assertTrue(strap.svfValid, "L_UA RF dropout must NOT reset global torso/leg SVF4")
				assertTrue(strap.isTorsoLegAllGreen(), "isTorsoLegAllGreen() must remain true during L_UA RF dropout")
				nowNs += 10_000_000L
			}
			val rUaEigAfterDropout = strap.getEdgeOnlineMinEigForTest(7)
			assertTrue(
				rUaEigAfterDropout > rUaEigBefore + 5.0,
				"R_UA edge 7 must continue accumulating during L_UA dropout: before=$rUaEigBefore after=$rUaEigAfterDropout",
			)

			// Subcase B: L_UA needReset = true (unreset optional arm) -> torso/legs & R_UA stay uninterrupted
			lUa.needReset = true
			val rUaEigBeforeNeedReset = strap.getEdgeOnlineMinEigForTest(7)
			for (i in 2050 until 2300) {
				pushAll(nowNs, i * dtS, updateLeftArm = true, freezeRightArmMotion = false)
				assertTrue(strap.updateFromSkeleton(skel, nowNs), "L_UA needReset=true must NOT stall OnlineTrackerPositionEstimator")
				assertFalse(strap.hasLeftArm, "Unreset L_UA must isolate hasLeftArm=false")
				assertTrue(strap.hasRightArm, "Healthy R_UA must keep hasRightArm=true")
				assertTrue(strap.isTorsoLegAllGreen(), "isTorsoLegAllGreen() must remain true when L_UA needReset=true")
				assertTrue(bg.ingestFromSkeleton(skel, nowNs), "BgRef must still ingest torso/legs & R_UA when L_UA needReset=true")
				nowNs += 10_000_000L
			}
			val rUaEigAfterNeedReset = strap.getEdgeOnlineMinEigForTest(7)
			assertTrue(
				rUaEigAfterNeedReset > rUaEigBeforeNeedReset + 5.0,
				"R_UA edge 7 must continue accumulating when L_UA needReset=true: before=$rUaEigBeforeNeedReset after=$rUaEigAfterNeedReset",
			)
			assertTrue(rUa.status.sendData)
		} finally {
			bg.releaseBuffers()
			skel.ikHeadingManager.shutdown()
		}
	}

	// =========================================================================
	// 7. TinyOri single-hand NaN isolation
	// =========================================================================

	@Test
	fun testTinyOriSingleHandNanIsolation() {
		val fx = AutoHeadingRecoveryTest.cachedFixture
		val qRows = fx.qRows
		val vRows = fx.vRows
		val tLen = qRows.size
		assertTrue(tLen >= 100, "Fixture must have >= 100 5 Hz frames")

		// Build two AutoHeadingRecovery instances fed identical CMU 5 Hz frames,
		// except the second injects NaN on L_HAND position & quaternion on every tick!
		val ahClean = AutoHeadingRecovery(OnlineTrackerPositionEstimator())
		val ahNan = AutoHeadingRecovery(OnlineTrackerPositionEstimator())
		ahClean.setEnabledState(true)
		ahNan.setEnabledState(true)

		val nanVec = Vector3(Float.NaN, Float.NaN, Float.NaN)
		val nanQuat = Quaternion(Float.NaN, Float.NaN, Float.NaN, Float.NaN)

		for (i in 0 until tLen) {
			val qr = qRows[i]
			val vr = vRows[i]
			val qImu = Array(9) { k -> Quaternion(qr[k * 4 + 3], qr[k * 4 + 0], qr[k * 4 + 1], qr[k * 4 + 2]) }
			val pH = Vector3(vr[0], vr[1], vr[2])
			val qH = Quaternion(vr[6], vr[3], vr[4], vr[5])
			val pL = Vector3(vr[7], vr[8], vr[9])
			val qL = Quaternion(vr[13], vr[10], vr[11], vr[12])
			val pR = Vector3(vr[14], vr[15], vr[16])
			val qR = Quaternion(vr[20], vr[17], vr[18], vr[19])

			ahClean.ingestDirect5HzAnd25Hz(
				qImu9 = qImu, pHmd = pH, qHmd = qH, pLHand = pL, qLHand = qL, pRHand = pR, qRHand = qR,
				push5Hz = true, push25Hz = false, dtS = 0.2,
			)
			ahNan.ingestDirect5HzAnd25Hz(
				qImu9 = qImu, pHmd = pH, qHmd = qH, pLHand = nanVec, qLHand = nanQuat, pRHand = pR, qRHand = qR,
				push5Hz = true, push25Hz = false, dtS = 0.2,
			)
		}

		assertEquals(tLen, ahNan.getRing5CountForTest(), "All 5 Hz frames must be accepted despite L_HAND NaN")

		// Extract ringQ5 and ringV5 from ahNan and run AutoHeadingOriKotlinNet.infer directly
		val ringQFld = AutoHeadingRecovery::class.java.getDeclaredField("ringQ5").apply { isAccessible = true }
		val ringVFld = AutoHeadingRecovery::class.java.getDeclaredField("ringV5").apply { isAccessible = true }
		val qBufNan = (ringQFld.get(ahNan) as FloatArray).copyOf(tLen * 36)
		val vBufNan = (ringVFld.get(ahNan) as FloatArray).copyOf(tLen * 21)
		for (v in vBufNan) assertTrue(v.isFinite(), "Sanitized ringV5 must contain zero NaNs")

		val resNan = AutoHeadingRecoveryTest.cachedOriNet.infer(qBufNan, vBufNan, tLen, maskHmd = false)
		var maxAbsObs = 0.0
		var nonZeroCount = 0
		for (k in 0 until 9) {
			assertTrue(resNan.corObsDeg[k].isFinite(), "corObsDeg[$k] must be finite")
			assertTrue(resNan.corZfirmDeg[k].isFinite(), "corZfirmDeg[$k] must be finite")
			val a = abs(resNan.corObsDeg[k])
			if (a > maxAbsObs) maxAbsObs = a
			if (a > 0.05) nonZeroCount++
		}
		assertTrue(nonZeroCount >= 7, "L_HAND NaN must NOT cause TinyOri to zero all 9 slots (nonZero=$nonZeroCount)")
		assertTrue(maxAbsObs > 1.0, "Expected non-trivial TinyOri output with L_HAND sanitized, got maxAbs=$maxAbsObs deg")
		assertTrue(resNan.roomSigDeg < 90.0, "Sanitized TinyOri roomSigDeg must stay informative (< 90 deg), got ${resNan.roomSigDeg}")

		// Also verify updateFromSkeleton sanitizes NaN L_HAND tracker pose without rejecting the 5 Hz push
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
			TrackerPosition.LEFT_HAND,
			TrackerPosition.RIGHT_HAND,
		)
		val tMap = LinkedHashMap<TrackerPosition, Tracker>()
		val tList = ArrayList<Tracker>()
		positions.forEachIndexed { idx, p ->
			val isHmd = (p == TrackerPosition.HEAD)
			val isHand = (p == TrackerPosition.LEFT_HAND || p == TrackerPosition.RIGHT_HAND)
			val tr = makeTracker(idx + 1, p, isHmd = isHmd, hasPos = isHmd || isHand)
			tMap[p] = tr
			tList.add(tr)
		}
		val hpm = HumanPoseManager(tList)
		val skel = HumanSkeleton(hpm, tList)
		try {
			skel.ikHeadingManager.trackerPositionEstimator.onMountingOrFullReset()
			val ahSkel = skel.ikHeadingManager.autoHeading
			ahSkel.setEnabledState(true)
			val nowNs = 20_000_000_000L
			for (tr in tList) setLastDataTickNs(tr, nowNs)
			tMap[TrackerPosition.LEFT_HAND]!!.position = nanVec
			tMap[TrackerPosition.LEFT_HAND]!!.setRotation(nanQuat)
			ahSkel.ingestPreHeadingFromSkeleton(skel, nowNs)
			assertEquals(1, ahSkel.getRing5CountForTest(), "ingestPreHeadingFromSkeleton must sanitize L_HAND NaN and push 5 Hz frame")
			val vSkel = ringVFld.get(ahSkel) as FloatArray
			for (j in 0 until 21) assertTrue(vSkel[j].isFinite(), "updateFromSkeleton ringV5[$j] must be finite")
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}

	// =========================================================================
	// 8. Controller-mode downstream arm bone ownership (HumanSkeleton)
	// =========================================================================

	@Test
	fun testControllerModeDownstreamArmBoneOwnershipZeroStretchZeroCompounding() {
		fun buildRig(positions: List<TrackerPosition>): Triple<HumanSkeleton, Map<TrackerPosition, Tracker>, AutoHeadingRecovery> {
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
				IkHeadingConfig(autoHeadingEnabled = true, rigidSpineIkEnabled = false, poseDisagreementGuardEnabled = false),
			)
			ah.setAppliedYawDegForTest(doubleArrayOf(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, yawL, yawR))

			skelRef.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(autoHeadingEnabled = false, rigidSpineIkEnabled = false, poseDisagreementGuardEnabled = false),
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
				IkHeadingConfig(autoHeadingEnabled = true, rigidSpineIkEnabled = false, poseDisagreementGuardEnabled = false),
			)
			ahLow.setAppliedYawDegForTest(doubleArrayOf(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 20.0, 0.0))
			skelLowRef.ikHeadingManager.applyConfigToModules(
				IkHeadingConfig(autoHeadingEnabled = false, rigidSpineIkEnabled = false, poseDisagreementGuardEnabled = false),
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
		// Part A: Direct static (>= 0.50 s = 25 ticks) vs moving (>= 0.20 s = 10 ticks) threshold check via updateFromSkeleton
		// with ageMs == 3 ms <= 7 ms & status == OK!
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
			TrackerPosition.LEFT_HAND,
			TrackerPosition.RIGHT_HAND,
		)
		val map = LinkedHashMap<TrackerPosition, Tracker>()
		val list = ArrayList<Tracker>()
		positions.forEachIndexed { idx, p ->
			val isHmd = (p == TrackerPosition.HEAD)
			val isHand = (p == TrackerPosition.LEFT_HAND || p == TrackerPosition.RIGHT_HAND)
			val tr = makeTracker(idx + 1, p, isHmd = isHmd, hasPos = isHmd || isHand)
			map[p] = tr
			list.add(tr)
		}
		val hpm = HumanPoseManager(list)
		val skel = HumanSkeleton(hpm, list)
		val estStatic = newBgEst()
		val estMoving = newBgEst()
		try {
			val lHand = map[TrackerPosition.LEFT_HAND]!!
			val rHand = map[TrackerPosition.RIGHT_HAND]!!
			val lUa = map[TrackerPosition.LEFT_UPPER_ARM]!!
			val head = map[TrackerPosition.HEAD]!!

			// Static: UA & HMD stationary, L_HAND repeats bit-identical with ageMs = 3 ms (<= 7 ms)
			var nowNs = 5_000_000_000L
			val frozenPos = Vector3(-0.28f, 1.15f, -0.24f)
			lHand.position = frozenPos
			for (i in 0 until 30) {
				for (tr in list) setLastDataTickNs(tr, nowNs - 3_000_000L) // 3 ms <= 7 ms, connected = OK
				rHand.position = Vector3(0.28f + 0.005f * i, 1.15f, -0.24f)
				estStatic.ingestFromSkeleton(skel, nowNs)
				val seq = estStatic.getRingWriteCommitSeqForTest() - 1L
				val fl = readRingFlags(estStatic, seq)
				if (i < 25) {
					assertEquals(0, fl and RFLAG_LHAND_FROZEN, "Static G1 must NOT trip before 25 ticks (i=$i)")
				} else {
					assertTrue((fl and RFLAG_LHAND_FROZEN) != 0, "Static G1 MUST set RFLAG_LHAND_FROZEN at i=$i (>= 0.50 s)")
					assertEquals(0, fl and RFLAG_LHAND_OK, "Static G1 MUST clear RFLAG_LHAND_OK when frozen")
				}
				assertEquals(0, fl and RFLAG_RHAND_FROZEN, "Moving R_HAND must never trip frozen flag")
				nowNs += 20_000_000L
			}

			// Moving: L_UA rotates briskly (45 deg/s > 10 deg/s), L_HAND repeats bit-identical with ageMs = 3 ms
			nowNs = 5_000_000_000L
			for (i in 0 until 15) {
				for (tr in list) setLastDataTickNs(tr, nowNs - 3_000_000L)
				head.position = Vector3(0f, 1.62f, 0f)
				lUa.setRotation(eulerDeg(-20.0, i * 0.9, 10.0)) // 45 deg/s @ 50 Hz
				lHand.position = frozenPos
				rHand.position = Vector3(0.28f + 0.005f * i, 1.15f, -0.24f)
				estMoving.ingestFromSkeleton(skel, nowNs)
				val seq = estMoving.getRingWriteCommitSeqForTest() - 1L
				val fl = readRingFlags(estMoving, seq)
				if (i < 10) {
					assertEquals(0, fl and RFLAG_LHAND_FROZEN, "Moving G1 must NOT trip before 10 ticks (i=$i)")
				} else {
					assertTrue((fl and RFLAG_LHAND_FROZEN) != 0, "Moving G1 MUST set RFLAG_LHAND_FROZEN at i=$i (>= 0.20 s)")
					assertEquals(0, fl and RFLAG_LHAND_OK, "Moving G1 MUST clear RFLAG_LHAND_OK when frozen")
				}
				nowNs += 20_000_000L
			}
		} finally {
			estStatic.releaseBuffers()
			estMoving.releaseBuffers()
			skel.ikHeadingManager.shutdown()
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
			assertTrue(estFull.solveOnceForTest(paced = false), "G1 full window solve must succeed")
			val res = estFull.getLatestResult()
			assertEquals(2, res.armCtrlActiveMask, "Frozen L_HAND must leave bit 0 == 0 while healthy R_HAND activates bit 1")
			assertTrue(abs(IkMath.wrapDeg(res.psiBgDeg[8] - 22.0)) < 3.0, "Healthy R_UA must converge to +22 deg, got ${res.psiBgDeg[8]}")
			assertEquals(BackgroundReferenceEstimator.OBS_UNOBSERVABLE, res.obsState[7])

			val strap = OnlineTrackerPositionEstimator()
			val ah = AutoHeadingRecovery(strap)
			ah.setEnabledState(true)
			ah.setAppliedYawDegForTest(DoubleArray(9) { if (it == 7) 14.0 else 0.0 })
			ah.setCouplingForBgTest(svfBandOk = false, pausedPosture = false, svfNodeInfo9 = DoubleArray(9) { 500.0 }, uprightFrac = 1.0, seated = false)
			res.rc = ah.currentRc
			res.mountEpoch = strap.currentMountEpoch
			for (s in 0 until 200) ah.stepBackgroundHeadingFusion(res, nowSec = res.tPubSec + s * 0.02, dtS = 0.02)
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
			assertTrue(estClean.solveOnceForTest(paced = false), "G2 clean baseline must succeed")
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
			assertTrue(estSpiked.solveOnceForTest(paced = false), "G2 spiked solve must succeed")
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

			// Verify zero ZP filter ringing into valid neighbors right outside the +-18-frame pad (e.g. t=12.6 s -> j=315)
			// Compare filtered p_hand in trkBufB[ARM_PHF_OFF..] at clean neighbor j=320 (t=12.8 s, 0.8 s after 1.0 m spike)
			val phfClean = readArmFilteredHandPos(estClean)
			val phfSpiked = readArmFilteredHandPos(estSpiked)
			// Note: ARM_PHF_OFF = 45000 (right after CHEST col0 & col1); verify on L_UA if R_UA skipped!
			// Because R_UA had 0 clean sub-segments after Pass D (lines 4673-4676), trkBufB[45000..] still holds L_UA!
			val armPhfOff = 45000
			var maxNeighborRingM = 0.0
			for (j in intArrayOf(270, 330, 470, 560, 670, 730)) {
				val dx = phfSpiked[armPhfOff + j * 3 + 0] - phfClean[armPhfOff + j * 3 + 0]
				val dy = phfSpiked[armPhfOff + j * 3 + 1] - phfClean[armPhfOff + j * 3 + 1]
				val dz = phfSpiked[armPhfOff + j * 3 + 2] - phfClean[armPhfOff + j * 3 + 2]
				val d = sqrt((dx * dx + dy * dy + dz * dz).toDouble())
				if (d > maxNeighborRingM) maxNeighborRingM = d
			}
			assertTrue(
				maxNeighborRingM < 0.015,
				"G2 sub-segment ZP filter must have zero ringing (< 15 mm) into valid neighbors, got ${maxNeighborRingM * 1000.0} mm",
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
			assertTrue(estDesk.solveOnceForTest(paced = false))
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
			assertTrue(estStomach.solveOnceForTest(paced = false))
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
			assertTrue(estSubMm.solveOnceForTest(paced = false))
			val res = estSubMm.getLatestResult()
			assertEquals(2, res.armCtrlActiveMask, "G4 0.4 mm sub-mm lock must reject L_UA (bit 0 == 0) while active R_UA (bit 1) passes")

			val strap = OnlineTrackerPositionEstimator()
			val ah = AutoHeadingRecovery(strap)
			ah.setEnabledState(true)
			ah.setAppliedYawDegForTest(DoubleArray(9) { if (it == 7) -9.5 else 0.0 })
			ah.setCouplingForBgTest(svfBandOk = false, pausedPosture = false, svfNodeInfo9 = DoubleArray(9) { 500.0 }, uprightFrac = 1.0, seated = false)
			res.rc = ah.currentRc
			res.mountEpoch = strap.currentMountEpoch
			for (s in 0 until 200) ah.stepBackgroundHeadingFusion(res, nowSec = res.tPubSec + s * 0.02, dtS = 0.02)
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
			assertTrue(est.solveOnceForTest(paced = false), "G5 Quest Pro drift solve must execute cleanly")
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
			assertTrue(est.solveOnceForTest(paced = false), "G6 mode-switch solve must succeed")
			val res = est.getLatestResult()
			assertEquals(
				1,
				res.armCtrlActiveMask,
				"G6 post-switch L_UA must stay active (deff=${res.armCtrlDeffM[0]}, psi=${res.psiBgDeg[7]}, sig=${res.armCtrlSigmaDeg[0]}, activeBins=${readArmBinWeffCount(est, 12)})",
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
			assertTrue(estClean.solveOnceForTest(paced = false), "G6 clean-fit regression solve must succeed")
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
			assertTrue(est.solveOnceForTest(paced = false), "G7 swapped controllers solve must complete")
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
			assertTrue(est.solveOnceForTest(paced = false), "G8 bimodal solve must complete")
			val res = est.getLatestResult()
			// Confirm G1..G7 actually PASSED (active likelihood bins >= 2) and specifically G8 suppressed publication!
			val activeLikelihoodBins = readArmBinWeffCount(est, 10)
			assertTrue(
				activeLikelihoodBins >= 2,
				"G8 test sanity: expected >= 2 bins passing G1..G7 so G8 itself triggers HOLD, got $activeLikelihoodBins",
			)
			assertEquals(0, res.armCtrlActiveMask and 1, "G8 bimodal posterior MUST keep armCtrlActiveMask bit 0 == 0 (HOLD)")
			assertEquals(BackgroundReferenceEstimator.OBS_UNOBSERVABLE, res.obsState[7])

			val strap = OnlineTrackerPositionEstimator()
			val ah = AutoHeadingRecovery(strap)
			ah.setEnabledState(true)
			ah.setAppliedYawDegForTest(DoubleArray(9) { if (it == 7) -13.5 else 0.0 })
			ah.setCouplingForBgTest(svfBandOk = false, pausedPosture = false, svfNodeInfo9 = DoubleArray(9) { 500.0 }, uprightFrac = 1.0, seated = false)
			res.rc = ah.currentRc
			res.mountEpoch = strap.currentMountEpoch
			for (s in 0 until 200) ah.stepBackgroundHeadingFusion(res, nowSec = res.tPubSec + s * 0.02, dtS = 0.02)
			assertEquals(-13.5, ah.getAppliedYawDeg(7), 0.0, "G8 bimodal HOLD must have 0.000000 deg bleed")
		} finally {
			est.releaseBuffers()
		}
	}

	// =========================================================================
	// 16. Fusion, handoff, bgLiveDiag[7..8] = 0, zero bleed, pure-IMU fallback
	// =========================================================================

	@Test
	fun testFusionHandoffZeroShrinkZeroBleedAndPureImuFallback() {
		val est = newBgEst()
		try {
			val rig = PerArmSyntheticRig().apply {
				psiDriftDeg[2] = 6.0
				psiDriftDeg[7] = -21.0
				psiDriftDeg[8] = 17.0
			}
			feedRig(
				est,
				rig,
				tStartS = 0.0,
				durationS = 56.0,
				leftArmMode = ARM_ACTIVE,
				rightArmMode = ARM_ACTIVE,
			)
			assertTrue(est.solveOnceForTest(paced = false))
			val res = est.getLatestResult()
			assertEquals(3, res.armCtrlActiveMask, "Both arms must activate from real BgRef solve")
			assertTrue(abs(IkMath.wrapDeg(res.psiBgDeg[7] - (-21.0))) < 3.0)
			assertTrue(abs(IkMath.wrapDeg(res.psiBgDeg[8] - 17.0)) < 3.0)

			val strap = OnlineTrackerPositionEstimator()
			val ah = AutoHeadingRecovery(strap)
			ah.setEnabledState(true)
			ah.setActiveTopologyForTest(waist = true, leftArm = true, rightArm = true)
			ah.setAppliedYawDegForTest(
				DoubleArray(9) {
					if (it == 7) {
						-15.0
					} else if (it == 8) {
						9.0
					} else {
						0.0
					}
				},
			)
			ah.setTargetSafeDegForTest(DoubleArray(9) { 0.0 })
			// Walking svfNodeInfo = 500.0 on all slots!
			ah.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = DoubleArray(9) { 500.0 }, uprightFrac = 1.0, seated = false)
			res.rc = ah.currentRc
			res.mountEpoch = strap.currentMountEpoch

			// 1. Bumpless conservation handoff (onlineApplied -> bgDelta, 0.000 deg pose step)
			val beforeL = ah.getAppliedYawDeg(7)
			val beforeR = ah.getAppliedYawDeg(8)
			assertTrue(ah.stepBackgroundHeadingFusion(res, nowSec = res.tPubSec, dtS = 0.02))
			assertTrue(abs(ah.getAppliedYawDeg(7) - beforeL) <= 0.02, "L_UA handoff pose jump too large: $beforeL -> ${ah.getAppliedYawDeg(7)}")
			assertTrue(abs(ah.getAppliedYawDeg(8) - beforeR) <= 0.02, "R_UA handoff pose jump too large: $beforeR -> ${ah.getAppliedYawDeg(8)}")
			val onAfter = ah.getOnlineAppliedYawDegCopyForTest()
			assertEquals(0.0, onAfter[7], 1e-12, "Conservation handoff must zero onlineApplied[7]")
			assertEquals(0.0, onAfter[8], 1e-12, "Conservation handoff must zero onlineApplied[8]")

			// 2. bgLiveDiag[7,8] == 0.0 -> zero walking shrink under svfNodeInfo = 500
			val liveDiag = readBgLiveDiag(ah)
			assertEquals(0.0, liveDiag[7], 0.0, "bgLiveDiag[7] MUST be exact 0.0 on controller-anchored L_UA")
			assertEquals(0.0, liveDiag[8], 0.0, "bgLiveDiag[8] MUST be exact 0.0 on controller-anchored R_UA")

			for (s in 1 until 300) {
				ah.stepMheDtForTest(0.10)
				assertTrue(ah.stepBackgroundHeadingFusion(res, nowSec = res.tPubSec + s * 0.10, dtS = 0.10))
			}
			assertEquals(res.psiBgDeg[7], ah.getAppliedYawDeg(7), 0.15, "L_UA must converge to 100% of psiBgDeg with zero walking shrink")
			assertEquals(res.psiBgDeg[8], ah.getAppliedYawDeg(8), 0.15, "R_UA must converge to 100% of psiBgDeg with zero walking shrink")

			// 2b. Upright standing (svfBandOk=false) + sideways gaze (bgSidewaysGazeActive=true): arms fuse cleanly!
			val bgShiftGaze = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
				copyFrom(res)
				solveSeq = res.solveSeq + 10L
				psiBgDeg[7] = -26.0
				psiBgDeg[8] = 22.0
			}
			ah.setCouplingForBgTest(
				svfBandOk = false,
				pausedPosture = false,
				svfNodeInfo9 = DoubleArray(9) { 500.0 },
				uprightFrac = 1.0,
				seated = false,
				sidewaysGaze = true,
				liveSidewaysGaze = true,
			)
			val chBeforeGaze = ah.getAppliedYawDeg(IkDefaults.IMU_CHEST)
			for (s in 0 until 200) {
				assertTrue(ah.stepBackgroundHeadingFusion(bgShiftGaze, nowSec = res.tPubSec + 30.0 + s * 0.10, dtS = 0.10))
			}
			assertEquals(chBeforeGaze, ah.getAppliedYawDeg(IkDefaults.IMU_CHEST), 0.0, "Sideways gaze must HOLD CHEST at 0.000000 deg")
			assertEquals(-26.0, ah.getAppliedYawDeg(7), 0.20, "Upright sideways gaze must still fuse L_UA controller arm")
			assertEquals(22.0, ah.getAppliedYawDeg(8), 0.20, "Upright sideways gaze must still fuse R_UA controller arm")

			// 2c. Non-upright posture HOLD (seated=true and pausedPosture=true / !liveUprightNow): 0.000000 deg bleed & armCtrlAnchored preserved
			val bgShiftNonUp = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
				copyFrom(res)
				solveSeq = res.solveSeq + 11L
				psiBgDeg[7] = -40.0
				psiBgDeg[8] = 40.0
			}
			val bgBeforeNonUp = ah.getBgDeltaDegCopyForTest()
			ah.setCouplingForBgTest(svfBandOk = false, pausedPosture = false, svfNodeInfo9 = DoubleArray(9) { 500.0 }, uprightFrac = 1.0, seated = true)
			for (s in 0 until 100) {
				assertFalse(ah.stepBackgroundHeadingFusion(bgShiftNonUp, nowSec = res.tPubSec + 50.0 + s * 0.02, dtS = 0.02))
			}
			assertEquals(bgBeforeNonUp[7], ah.getBgDeltaDegCopyForTest()[7], 0.0, "Seated must HOLD bgDeltaDeg[7] with 0.000000 deg bleed")
			assertEquals(bgBeforeNonUp[8], ah.getBgDeltaDegCopyForTest()[8], 0.0, "Seated must HOLD bgDeltaDeg[8] with 0.000000 deg bleed")
			assertTrue(ah.isArmCtrlAnchoredForTest(0) && ah.isArmCtrlAnchoredForTest(1), "Seated HOLD must preserve armCtrlAnchored")

			ah.setCouplingForBgTest(svfBandOk = false, pausedPosture = true, svfNodeInfo9 = DoubleArray(9) { 500.0 }, uprightFrac = 0.0, seated = false)
			for (s in 0 until 100) {
				assertFalse(ah.stepBackgroundHeadingFusion(bgShiftNonUp, nowSec = res.tPubSec + 52.0 + s * 0.02, dtS = 0.02))
			}
			assertEquals(bgBeforeNonUp[7], ah.getBgDeltaDegCopyForTest()[7], 0.0, "Non-upright must HOLD bgDeltaDeg[7] with 0.000000 deg bleed")
			assertEquals(bgBeforeNonUp[8], ah.getBgDeltaDegCopyForTest()[8], 0.0, "Non-upright must HOLD bgDeltaDeg[8] with 0.000000 deg bleed")
			assertTrue(ah.isArmCtrlAnchoredForTest(0) && ah.isArmCtrlAnchoredForTest(1), "Non-upright HOLD must preserve armCtrlAnchored")

			// Restore upright standing for drop-HOLD subcheck
			ah.setCouplingForBgTest(svfBandOk = true, pausedPosture = false, svfNodeInfo9 = DoubleArray(9) { 500.0 }, uprightFrac = 1.0, seated = false)

			// 3. 0.000000 deg bleed on HOLD / drop / freeze / bimodality
			val heldL = ah.getAppliedYawDeg(7)
			val heldR = ah.getAppliedYawDeg(8)
			val bgDrop = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
				copyFrom(res)
				solveSeq = res.solveSeq + 12L
				armCtrlActiveMask = 0
				psiBgDeg[7] = 45.0
				psiBgDeg[8] = -45.0
				obsState[7] = BackgroundReferenceEstimator.OBS_UNOBSERVABLE
				obsState[8] = BackgroundReferenceEstimator.OBS_UNOBSERVABLE
				lsPub9x9[7 * 9 + 7] = 0.0
				lsPub9x9[8 * 9 + 8] = 0.0
			}
			ah.setTargetSafeDegForTest(DoubleArray(9) { 30.0 })
			for (s in 0 until 200) {
				ah.stepMheDtForTest(0.02)
				ah.stepBackgroundHeadingFusion(bgDrop, nowSec = res.tPubSec + 55.0 + s * 0.02, dtS = 0.02)
			}
			assertEquals(heldL, ah.getAppliedYawDeg(7), 0.0, "L_UA drop HOLD must have 0.000000 deg bleed")
			assertEquals(heldR, ah.getAppliedYawDeg(8), 0.0, "R_UA drop HOLD must have 0.000000 deg bleed")

			// 4. Pure-IMU fallback when controllers absent from start (after yaw reset)
			ah.onYawReset()
			assertFalse(ah.isArmCtrlAnchoredForTest(0))
			assertFalse(ah.isArmCtrlAnchoredForTest(1))
			ah.setAppliedYawDegForTest(DoubleArray(9) { if (it >= 7) 10.0 else 0.0 })
			ah.setTargetSafeDegForTest(DoubleArray(9) { if (it >= 7) 14.0 else 0.0 })
			for (s in 0 until 200) ah.stepMheDtForTest(0.02)
			assertTrue(ah.getAppliedYawDeg(7) > 11.0, "Pure-IMU MHE fallback must slew L_UA toward target +14 deg")
			assertTrue(ah.getAppliedYawDeg(8) > 11.0, "Pure-IMU MHE fallback must slew R_UA toward target +14 deg")
		} finally {
			est.releaseBuffers()
		}
	}

	// =========================================================================
	// 17. Arena <= 6.50 MiB, 0 B/slice ThreadMXBean, and <= 0.50 ms slice cap
	// =========================================================================

	@Test
	fun testArenaBudgetZeroAllocPerSliceAndMaxSliceCap() {
		val tmx = ManagementFactory.getThreadMXBean() as? ThreadMXBean
		assumeTrue(tmx != null && tmx.isThreadAllocatedMemorySupported, "ThreadMXBean allocation tracking unsupported")
		if (!tmx!!.isThreadAllocatedMemoryEnabled) {
			tmx.isThreadAllocatedMemoryEnabled = true
		}

		val est = BackgroundReferenceEstimator(
			startBackgroundWorker = false,
			pacerBudgetNs = CooperativePacer.DEFAULT_BUDGET_NS, // 0.35 ms budget
			pacerParkNs = 1_000L, // fast cooperative park matching BackgroundReferenceEstimatorTest
			pacerCheckStride = CooperativePacer.DEFAULT_CHECK_STRIDE,
		)
		try {
			est.runMountingPass = true
			est.runArmFixB = true
			est.warmStartEnabled = true
			val rig = PerArmSyntheticRig().apply {
				psiDriftDeg[2] = 10.0
				psiDriftDeg[7] = -22.0
				psiDriftDeg[8] = 24.0
			}
			feedRig(
				est,
				rig,
				tStartS = 0.0,
				durationS = 64.0,
				leftArmMode = ARM_ACTIVE,
				rightArmMode = ARM_ACTIVE,
			)

			// 1. Arena hard cap <= 6,815,744 B (6.50 MiB)
			val arenaBytes = est.allocatedArenaBytes()
			assertTrue(arenaBytes > 0L, "Arena must be allocated after ingest")
			assertTrue(
				arenaBytes <= BackgroundReferenceEstimator.MAX_ARENA_BYTES,
				"Arena exceeded 6.50 MiB ceiling: $arenaBytes B > ${BackgroundReferenceEstimator.MAX_ARENA_BYTES} B",
			)

			// 2. Warm up JIT across all solver stages (including full 2-arm G1..G8 circular HMM + mounting)
			repeat(3) {
				assertTrue(est.solveOnceForTest(paced = false))
			}
			assertTrue(est.solveOnceForTest(paced = true))

			// 3. Steady-state 0 B/slice allocation check via ThreadMXBean
			val tid = Thread.currentThread().id
			val b0 = tmx.getThreadAllocatedBytes(tid)
			val b1 = tmx.getThreadAllocatedBytes(tid)
			val baseDelta = b1 - b0

			val allocBefore = tmx.getThreadAllocatedBytes(tid)
			assertTrue(est.solveOnceForTest(paced = true))
			val allocAfter = tmx.getThreadAllocatedBytes(tid)
			val netBytes = (allocAfter - allocBefore) - baseDelta
			val res = est.getLatestResult()
			assertEquals(3, res.armCtrlActiveMask, "Both arms must stay active in paced solve")

			// 4. Measure warmed maxSliceMs across 3 paced solves (resilient to single Windows OS preemption tick)
			val maxSlicesMs = DoubleArray(3)
			var slicesCount = 0L
			for (run in 0 until 3) {
				assertTrue(est.solveOnceForTest(paced = true))
				val pacer = est.getPacer()
				maxSlicesMs[run] = pacer.maxSliceNs * 1e-6
				slicesCount = pacer.slices
			}
			maxSlicesMs.sort()
			val medMaxSliceMs = maxSlicesMs[1]

			assertEquals(0L, netBytes, "Steady-state paced solve must allocate strictly 0 B/slice, got $netBytes B")
			assertTrue(slicesCount >= 5L, "Expected multi-slice cooperative execution, got $slicesCount slices")
			assertTrue(
				medMaxSliceMs <= 0.50,
				"Warmed median maxSlice exceeded 0.50 ms cap: best=%.3f ms, med=%.3f ms, worst=%.3f ms".format(
					maxSlicesMs[0],
					maxSlicesMs[1],
					maxSlicesMs[2],
				),
			)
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
			assertTrue(est.solveOnceForTest(paced = false), "Static-torso BgRef solve must succeed")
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
				for (j in 0 until 9) {
					assertEquals(0.0, res.lsPub9x9[slot * 9 + j], 0.0, "lsPub9x9[$slot,$j] must be 0.0")
					assertEquals(0.0, res.lsPub9x9[j * 9 + slot], 0.0, "lsPub9x9[$j,$slot] must be 0.0")
				}
			}
			// Verify no biased arm priors or d_eff were committed into persistent arena state
			val arenaFld = BackgroundReferenceEstimator::class.java.getDeclaredField("arena").apply { isAccessible = true }
			val arena = arenaFld.get(est) ?: error("BgRef arena is null")
			val armPriorValidFld = arena.javaClass.getDeclaredField("armPriorValid").apply { isAccessible = true }
			val armDeffPrevFld = arena.javaClass.getDeclaredField("armDeffPrev").apply { isAccessible = true }
			val armPriorValid = armPriorValidFld.get(arena) as BooleanArray
			val armDeffPrev = armDeffPrevFld.get(arena) as DoubleArray
			for (side in 0 until 2) {
				assertFalse(armPriorValid[side], "Unobserved CHEST must not commit armPriorValid[$side]")
				assertEquals(0.0, armDeffPrev[side], 0.0, "Unobserved CHEST must not commit armDeffPrev[$side]")
			}
		} finally {
			est.releaseBuffers()
		}

		// (b) AutoHeadingRecovery.stepBackgroundHeadingFusion defense-in-depth:
		//     holds 0.000000 deg when CHEST is OBS_UNOBSERVABLE, sigmaBgDeg[CHEST] > 15 deg,
		//     or psiBgDeg[CHEST] diverges +101.48 deg from appliedYawDeg[CHEST].
		val strap = OnlineTrackerPositionEstimator()
		val ah = AutoHeadingRecovery(strap)
		ah.setEnabledState(true)
		ah.setActiveTopologyForTest(waist = true, leftArm = true, rightArm = true)
		val seedYaw = DoubleArray(9)
		seedYaw[IkDefaults.IMU_CHEST] = 0.0
		seedYaw[IkDefaults.IMU_L_UA] = -8.0
		seedYaw[IkDefaults.IMU_R_UA] = 12.0
		ah.setAppliedYawDegForTest(seedYaw)
		ah.setCouplingForBgTest(
			svfBandOk = false,
			pausedPosture = false,
			svfNodeInfo9 = DoubleArray(9) { 500.0 },
			uprightFrac = 1.0,
			seated = false,
		)

		fun makeArmBgRes(seq: Long, chObs: Int, chPsi: Double, chSig: Double): BackgroundReferenceEstimator.BackgroundReferenceResult = BackgroundReferenceEstimator.BackgroundReferenceResult().apply {
			valid = true
			solveSeq = seq
			rc = ah.currentRc
			mountEpoch = strap.currentMountEpoch
			tPubSec = 210.51
			tSolveSec = 215.51
			hasLeftArm = true
			hasRightArm = true
			obsState[IkDefaults.IMU_CHEST] = chObs
			psiBgDeg[IkDefaults.IMU_CHEST] = chPsi
			sigmaBgDeg[IkDefaults.IMU_CHEST] = chSig
			armCtrlActiveMask = 3
			obsState[IkDefaults.IMU_L_UA] = BackgroundReferenceEstimator.OBS_OBSERVED
			psiBgDeg[IkDefaults.IMU_L_UA] = -30.0
			sigmaBgDeg[IkDefaults.IMU_L_UA] = 4.0
			lsPub9x9[IkDefaults.IMU_L_UA * 9 + IkDefaults.IMU_L_UA] = 160.0
			obsState[IkDefaults.IMU_R_UA] = BackgroundReferenceEstimator.OBS_OBSERVED
			psiBgDeg[IkDefaults.IMU_R_UA] = 30.46
			sigmaBgDeg[IkDefaults.IMU_R_UA] = 4.0
			lsPub9x9[IkDefaults.IMU_R_UA * 9 + IkDefaults.IMU_R_UA] = 160.0
		}

		// Case b1: OBS_UNOBSERVABLE chest -> exact 0.000000 deg bleed
		val bgUnobs = makeArmBgRes(seq = 1L, chObs = BackgroundReferenceEstimator.OBS_UNOBSERVABLE, chPsi = 0.0, chSig = 2.0)
		for (s in 0 until 200) {
			assertFalse(
				ah.stepBackgroundHeadingFusion(bgUnobs, nowSec = 210.51 + s * 0.02, dtS = 0.02),
				"OBS_UNOBSERVABLE CHEST must suppress controller arm fusion",
			)
		}
		assertEquals(-8.0, ah.getAppliedYawDeg(IkDefaults.IMU_L_UA), 0.0, "OBS_UNOBSERVABLE CHEST must hold L_UA at 0.000000 deg bleed")
		assertEquals(12.0, ah.getAppliedYawDeg(IkDefaults.IMU_R_UA), 0.0, "OBS_UNOBSERVABLE CHEST must hold R_UA at 0.000000 deg bleed")
		assertFalse(ah.isArmCtrlAnchoredForTest(0))
		assertFalse(ah.isArmCtrlAnchoredForTest(1))

		// Case b2: Diverged psiBgDeg[CHEST] = +101.48 deg vs appliedYawDeg[CHEST] = 0.0 deg -> exact 0.000000 deg bleed
		val bgDiverged = makeArmBgRes(seq = 2L, chObs = BackgroundReferenceEstimator.OBS_OBSERVED, chPsi = 101.48, chSig = 2.0)
		for (s in 0 until 200) {
			assertFalse(
				ah.stepBackgroundHeadingFusion(bgDiverged, nowSec = 215.0 + s * 0.02, dtS = 0.02),
				"Diverged CHEST (+101.48 deg) must suppress controller arm fusion",
			)
		}
		assertEquals(-8.0, ah.getAppliedYawDeg(IkDefaults.IMU_L_UA), 0.0, "Diverged CHEST must hold L_UA at 0.000000 deg bleed")
		assertEquals(12.0, ah.getAppliedYawDeg(IkDefaults.IMU_R_UA), 0.0, "Diverged CHEST must hold R_UA at 0.000000 deg bleed")
		assertFalse(ah.isArmCtrlAnchoredForTest(0))
		assertFalse(ah.isArmCtrlAnchoredForTest(1))

		// Case b3: High-uncertainty CHEST (sigmaBgDeg = 20.0 > 15.0 deg) -> exact 0.000000 deg bleed
		val bgHighSig = makeArmBgRes(seq = 3L, chObs = BackgroundReferenceEstimator.OBS_OBSERVED, chPsi = 2.0, chSig = 20.0)
		for (s in 0 until 200) {
			assertFalse(
				ah.stepBackgroundHeadingFusion(bgHighSig, nowSec = 220.0 + s * 0.02, dtS = 0.02),
				"Uncertain CHEST (sigma > 15 deg) must suppress controller arm fusion",
			)
		}
		assertEquals(-8.0, ah.getAppliedYawDeg(IkDefaults.IMU_L_UA), 0.0, "Uncertain CHEST must hold L_UA at 0.000000 deg bleed")
		assertEquals(12.0, ah.getAppliedYawDeg(IkDefaults.IMU_R_UA), 0.0, "Uncertain CHEST must hold R_UA at 0.000000 deg bleed")

		// Case b4: Positive control - credible & consistent CHEST allows clean convergence
		val bgCredible = makeArmBgRes(seq = 4L, chObs = BackgroundReferenceEstimator.OBS_OBSERVED, chPsi = 5.0, chSig = 2.0)
		for (s in 0 until 600) {
			assertTrue(
				ah.stepBackgroundHeadingFusion(bgCredible, nowSec = 225.0 + s * 0.10, dtS = 0.10),
				"Credible & consistent CHEST must allow controller arm fusion",
			)
		}
		assertTrue(ah.isArmCtrlAnchoredForTest(0))
		assertTrue(ah.isArmCtrlAnchoredForTest(1))
		assertEquals(-30.0, ah.getAppliedYawDeg(IkDefaults.IMU_L_UA), 0.20, "Credible CHEST must converge L_UA to -30.0 deg")
		assertEquals(30.46, ah.getAppliedYawDeg(IkDefaults.IMU_R_UA), 0.20, "Credible CHEST must converge R_UA to +30.46 deg")
	}
}

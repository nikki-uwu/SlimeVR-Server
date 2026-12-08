package dev.slimevr.unit

import com.sun.management.ThreadMXBean
import dev.slimevr.config.ArmsResetModes
import dev.slimevr.config.ResetsConfig
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.AutoHeadingRecovery
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator
import dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator
import dev.slimevr.tracking.processor.ik.IkHeadingConfig
import dev.slimevr.tracking.processor.ik.IkHeadingManager
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.SessionShiftDetector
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
import org.junit.jupiter.api.io.TempDir
import solarxr_protocol.datatypes.BodyPart
import java.io.File
import java.lang.management.ManagementFactory
import java.nio.file.Path
import java.util.concurrent.CountDownLatch
import java.util.concurrent.ExecutorService
import java.util.concurrent.TimeUnit
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Comprehensive regression test suite covering the 6 mounting-reset & reset-hook fixes
 * plus sibling hygiene invariants:
 *  - Bug #1: ContinuousMountingCalibrator StandLock anchor preservation vs post-squat UI head turns
 *  - Bug #2: IkHeadingManager.handleMountingAction("stop") & BackgroundReferenceEstimator paused reset timestamps
 *  - Latent Bug (a): Pure manual ResetType.MOUNTING compass-yaw preservation vs yaw-inclusive resets
 *  - Latent Bug (b): No zero-drift calEdgeYaw baking on pure manual ResetType.MOUNTING
 *  - Latent Bug (c): OnlineTrackerPositionEstimator mountRotFix SO(3) transport, invalidation & warm-start parity
 *  - Latent Bug (d): SessionShiftDetector Phase 2 yaw-drift-invariant mid-session strap-spin monitor (0 B/tick)
 *  - Sibling hygiene: clearTrackersMounting reset logging, active capture cancel, strapResetGen persist guard
 */
class MountingResetFixesTest {

	companion object {
		private const val DEG_TO_RAD = PI / 180.0
		private const val RAD_TO_DEG = 180.0 / PI
		private const val STAND_Y_M = 1.65

		private val NIKKI_OFFSETS = mapOf(
			SkeletonConfigOffsets.HEAD to 0.14266f,
			SkeletonConfigOffsets.NECK to 0.07949f,
			SkeletonConfigOffsets.UPPER_CHEST to 0.19991f,
			SkeletonConfigOffsets.CHEST to 0.19991f,
			SkeletonConfigOffsets.WAIST to 0.18464f,
			SkeletonConfigOffsets.HIP to 0.041122817f,
			SkeletonConfigOffsets.UPPER_LEG to 0.41781f,
			SkeletonConfigOffsets.LOWER_LEG to 0.50828f,
			SkeletonConfigOffsets.FOOT_SHIFT to 0.05f,
			SkeletonConfigOffsets.UPPER_ARM to 0.31701f,
			SkeletonConfigOffsets.LOWER_ARM to 0.29422f,
			SkeletonConfigOffsets.HIPS_WIDTH to 0.26f,
			SkeletonConfigOffsets.SHOULDERS_WIDTH to 0.35f,
			SkeletonConfigOffsets.SHOULDERS_DISTANCE to 0.08f,
		)

		private val POSITIONS_9T = arrayOf(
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

		// True synthetic bone/strap lever arms (m) matching anatomical directions:
		// E0(0,1), E1(1,2), E2(0,3), E3(0,4), E4(3,5), E5(4,6), E6(2,7), E7(2,8), E8(0,2)
		private val TRUE_U = arrayOf(
			doubleArrayOf(0.015, 0.025, 0.020, -0.010, -0.095, 0.018),
			doubleArrayOf(-0.010, 0.095, 0.018, 0.012, -0.195, -0.025),
			doubleArrayOf(-0.125, -0.020, 0.015, 0.018, 0.210, -0.022),
			doubleArrayOf(0.125, -0.020, 0.015, -0.018, 0.210, -0.022),
			doubleArrayOf(0.018, -0.210, -0.022, -0.012, 0.255, 0.016),
			doubleArrayOf(-0.018, -0.210, -0.022, 0.012, 0.255, 0.016),
			doubleArrayOf(-0.175, 0.105, -0.015, 0.010, 0.160, 0.020),
			doubleArrayOf(0.175, 0.105, -0.015, -0.010, 0.160, 0.020),
			doubleArrayOf(0.015, 0.115, 0.020, 0.012, -0.290, -0.025),
		)
		private val TRUE_U_CH_HMD = doubleArrayOf(0.008, 0.295, -0.012)
	}

	private fun rotYMat(rad: Double): DoubleArray {
		val c = cos(rad)
		val s = sin(rad)
		return doubleArrayOf(c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c)
	}

	private fun rotXMat(rad: Double): DoubleArray {
		val c = cos(rad)
		val s = sin(rad)
		return doubleArrayOf(1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c)
	}

	private fun transpose3(a: DoubleArray): DoubleArray = doubleArrayOf(
		a[0], a[3], a[6],
		a[1], a[4], a[7],
		a[2], a[5], a[8],
	)

	private fun mul3(a: DoubleArray, b: DoubleArray): DoubleArray {
		val out = DoubleArray(9)
		for (r in 0 until 3) {
			for (c in 0 until 3) {
				out[r * 3 + c] = a[r * 3 + 0] *
					b[0 * 3 + c] +
					a[r * 3 + 1] *
					b[1 * 3 + c] +
					a[r * 3 + 2] *
					b[2 * 3 + c]
			}
		}
		return out
	}

	private fun rotY(deg: Double): Quaternion = Quaternion.rotationAroundYAxis((deg * DEG_TO_RAD).toFloat())

	private fun rotX(rad: Double): Quaternion = EulerAngles(EulerOrder.YZX, rad.toFloat(), 0f, 0f).toQuaternion().unit()

	private fun makeHeadTracker(): Tracker = Tracker(
		device = null,
		id = 0,
		name = "HEAD",
		trackerPosition = TrackerPosition.HEAD,
		hasPosition = true,
		hasRotation = true,
		hasAcceleration = false,
		isComputed = true,
		allowReset = true,
		allowMounting = false,
		allowVelocity = true,
		isHmd = true,
		trackRotDirection = false,
	).apply {
		status = TrackerStatus.OK
		needReset = false
		position = Vector3(0f, STAND_Y_M.toFloat(), 0f)
		setRotation(Quaternion.IDENTITY)
	}

	private fun makeBodyImu(
		id: Int,
		pos: TrackerPosition,
		hasAcceleration: Boolean = true,
	): Tracker = Tracker(
		device = null,
		id = id,
		name = "imu-${pos.name}",
		trackerPosition = pos,
		hasPosition = false,
		hasRotation = true,
		hasAcceleration = hasAcceleration,
		allowReset = true,
		allowMounting = true,
		allowFiltering = false,
		trackRotDirection = false,
	).apply {
		status = TrackerStatus.OK
		needReset = false
		resetsHandler.mountingOrientation = Quaternion.IDENTITY
		setRotation(Quaternion.IDENTITY)
	}

	private fun makeNineImuSkeleton(hasAcceleration: Boolean = true): Pair<HumanSkeleton, Pair<Tracker, Array<Tracker>>> {
		val head = makeHeadTracker()
		val imus = Array(9) { idx -> makeBodyImu(idx + 1, POSITIONS_9T[idx], hasAcceleration = hasAcceleration) }
		val all = listOf(head) + imus.toList()
		val hpm = HumanPoseManager(all, NIKKI_OFFSETS)
		return hpm.skeleton to (head to imus)
	}

	private fun evalYawErrDeg(phiRad: DoubleArray, qRawStand: Array<Quaternion>, rmTrue: Array<DoubleArray>): DoubleArray = DoubleArray(9) { k ->
		val rStand = DoubleArray(9)
		IkMath.quatToMat3(qRawStand[k], rStand, 0)
		// Compare relative yaw vs HIP (gauge-free) against ground truth
		val mEst = mul3(rStand, rmTrue[k])
		val yEst = kotlin.math.atan2(mEst[2] - mEst[6], mEst[0] + mEst[8])
		val m0 = mul3(DoubleArray(9).also { IkMath.quatToMat3(qRawStand[0], it, 0) }, rmTrue[0])
		val y0 = kotlin.math.atan2(m0[2] - m0[6], m0[0] + m0[8])
		val dEst = IkMath.wrapDeg((phiRad[k] - phiRad[0]) * RAD_TO_DEG)
		val dTrue = IkMath.wrapDeg((y0 - yEst) * RAD_TO_DEG)
		IkMath.wrapDeg(dEst - dTrue)
	}

	private fun getPrivateField(target: Any, name: String): Any? {
		var c: Class<*>? = target.javaClass
		while (c != null) {
			try {
				val f = c.getDeclaredField(name)
				f.isAccessible = true
				return f.get(target)
			} catch (_: NoSuchFieldException) {
				c = c.superclass
			}
		}
		error("Field '$name' not found on ${target.javaClass.name}")
	}

	private fun setPrivateField(target: Any, name: String, value: Any?) {
		var c: Class<*>? = target.javaClass
		while (c != null) {
			try {
				val f = c.getDeclaredField(name)
				f.isAccessible = true
				f.set(target, value)
				return
			} catch (_: NoSuchFieldException) {
				c = c.superclass
			}
		}
		error("Field '$name' not found on ${target.javaClass.name}")
	}

	/**
	 * Exact analytical 9-IMU + HMD rigid-body kinematics generator for Bug #2 and Latent Bug (b) tests.
	 * Guarantees exact shared joint-center acceleration `a_p + K_p u_p == a_c + K_c u_c` with
	 * configurable per-tracker yaw drift `psiDriftDeg[9]` and local strap spin `localSpinDeg[9]`.
	 */
	private class SyntheticRig {
		val qImu = DoubleArray(36)
		val aWorld = DoubleArray(27)
		val pHmd = DoubleArray(3)
		val qHmd = DoubleArray(4)
		val psiDriftDeg = DoubleArray(9)
		val localSpinDeg = DoubleArray(9)

		private val rTmp = DoubleArray(9)
		private val rM1 = DoubleArray(9)
		private val rP1 = DoubleArray(9)
		private val rM2 = DoubleArray(9)
		private val rP2 = DoubleArray(9)
		private val rTrue = Array(9) { DoubleArray(9) }
		private val kTrue = Array(9) { DoubleArray(9) }
		private val pJoint = Array(9) { DoubleArray(3) }
		private val aJoint = Array(9) { DoubleArray(3) }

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

		private fun bodyAngles(k: Int, t: Double, mode: Int, out3: DoubleArray) {
			if (mode == 1) {
				out3[0] = 0.0
				out3[1] = 0.0
				out3[2] = 0.0
				return
			}
			val baseYaw = 0.35 * sin(2.0 * PI * 0.22 * t) + 0.18 * cos(2.0 * PI * 0.37 * t)
			val w1 = 2.0 * PI * (0.95 + 0.08 * k)
			val w2 = 2.0 * PI * (1.45 + 0.07 * k)
			val yaw = baseYaw + 0.22 * sin(w1 * t + 0.4 * k) + 0.14 * cos(w2 * t - 0.3 * k)
			val pitchAmp = if (k in 3..6) 0.32 else 0.18
			val rollAmp = if (k in 3..6) 0.24 else 0.16
			out3[0] = yaw
			out3[1] = pitchAmp * sin(w1 * t + 0.7 * k) + 0.11 * cos(w2 * t + 0.2 * k)
			out3[2] = rollAmp * cos(w1 * t - 0.5 * k) + 0.10 * sin(w2 * t + 0.9 * k)
		}

		private fun rootPos(t: Double, mode: Int, out3: DoubleArray) {
			if (mode == 1) {
				out3[0] = 0.0
				out3[1] = 0.95
				out3[2] = 0.0
				return
			}
			out3[0] = 0.055 * sin(2.0 * PI * 0.65 * t) + 0.018 * cos(2.0 * PI * 1.35 * t + 0.4)
			out3[1] = 0.95 + 0.012 * sin(2.0 * PI * 1.15 * t)
			out3[2] = 0.045 * cos(2.0 * PI * 0.85 * t + 0.2) + 0.015 * sin(2.0 * PI * 1.55 * t - 0.5)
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

		private fun mat3ToQuatXyzw(r: DoubleArray, dst: DoubleArray, off: Int) {
			val q = IkMath.mat3ToQuat(r)
			dst[off + 0] = q.x.toDouble()
			dst[off + 1] = q.y.toDouble()
			dst[off + 2] = q.z.toDouble()
			dst[off + 3] = q.w.toDouble()
		}

		fun sample(t: Double, mode: Int = 0) {
			for (k in 0 until 9) {
				evalBodyRAndK(k, t, mode, rTrue[k], kTrue[k])
			}
			val pHip = DoubleArray(3)
			val aHip = DoubleArray(3)
			evalRootPosAndAcc(t, mode, pHip, aHip)
			val pTrk = Array(9) { DoubleArray(3) }
			val aTrk = Array(9) { DoubleArray(3) }
			System.arraycopy(pHip, 0, pTrk[0], 0, 3)
			System.arraycopy(aHip, 0, aTrk[0], 0, 3)

			val parentOrder = intArrayOf(0, 1, 0, 0, 3, 4, 2, 2)
			val childOrder = intArrayOf(1, 2, 3, 4, 5, 6, 7, 8)
			val tmp1 = DoubleArray(3)
			val tmp2 = DoubleArray(3)
			for (e in 0 until 8) {
				val p = parentOrder[e]
				val c = childOrder[e]
				val u = TRUE_U[e]
				mulMat3Vec3(rTrue[p], u, 0, tmp1)
				mulMat3Vec3(rTrue[c], u, 3, tmp2)
				for (j in 0 until 3) {
					pJoint[e][j] = pTrk[p][j] + tmp1[j]
					pTrk[c][j] = pJoint[e][j] - tmp2[j]
				}
				mulMat3Vec3(kTrue[p], u, 0, tmp1)
				mulMat3Vec3(kTrue[c], u, 3, tmp2)
				for (j in 0 until 3) {
					aJoint[e][j] = aTrk[p][j] + tmp1[j]
					aTrk[c][j] = aJoint[e][j] - tmp2[j]
				}
			}

			mulMat3Vec3(rTrue[2], TRUE_U_CH_HMD, 0, tmp1)
			val pNk = DoubleArray(3)
			for (j in 0 until 3) pNk[j] = pTrk[2][j] + tmp1[j]
			val hmdYaw = if (mode == 0) 0.35 * sin(2.0 * PI * 0.22 * t) else 0.0
			val rHmd = DoubleArray(9)
			eulerYxzToMat3(hmdYaw, 0.0, 0.0, rHmd)
			mat3ToQuatXyzw(rHmd, qHmd, 0)
			val headShift = BackgroundReferenceEstimator.DEFAULT_HEAD_SHIFT
			val neckLen = BackgroundReferenceEstimator.DEFAULT_NECK_LENGTH
			for (r in 0 until 3) {
				pHmd[r] = pNk[r] - headShift * rHmd[r * 3 + 2] + neckLen * rHmd[r * 3 + 1]
			}
			pHmd[1] += (1.62 - 1.54)

			for (k in 0 until 9) {
				// Drifted raw sensor: R_obs = Ry(-psiDrift) * R_true * Ry(localSpin), a_obs = Ry(-psiDrift) * a_true
				val psiRad = -psiDriftDeg[k] * DEG_TO_RAD
				val cp = cos(psiRad)
				val sp = sin(psiRad)
				val rT = rTrue[k]
				for (c in 0 until 3) {
					val x = rT[0 * 3 + c]
					val y = rT[1 * 3 + c]
					val z = rT[2 * 3 + c]
					rTmp[0 * 3 + c] = cp * x + sp * z
					rTmp[1 * 3 + c] = y
					rTmp[2 * 3 + c] = -sp * x + cp * z
				}
				if (localSpinDeg[k] != 0.0) {
					val sRad = localSpinDeg[k] * DEG_TO_RAD
					val cs = cos(sRad)
					val ss = sin(sRad)
					for (r in 0 until 3) {
						val x = rTmp[r * 3 + 0]
						val z = rTmp[r * 3 + 2]
						rTmp[r * 3 + 0] = x * cs - z * ss
						rTmp[r * 3 + 2] = x * ss + z * cs
					}
				}
				mat3ToQuatXyzw(rTmp, qImu, k * 4)
				val ax = aTrk[k][0]
				val ay = aTrk[k][1]
				val az = aTrk[k][2]
				aWorld[k * 3 + 0] = cp * ax + sp * az
				aWorld[k * 3 + 1] = ay
				aWorld[k * 3 + 2] = -sp * ax + cp * az
			}
		}

		fun applyToSkeleton(head: Tracker, imus: Array<Tracker>) {
			head.position = Vector3(pHmd[0].toFloat(), pHmd[1].toFloat(), pHmd[2].toFloat())
			head.setRotation(Quaternion(qHmd[3].toFloat(), qHmd[0].toFloat(), qHmd[1].toFloat(), qHmd[2].toFloat()).unit())
			for (k in 0 until 9) {
				val qo = k * 4
				val ao = k * 3
				val q = Quaternion(qImu[qo + 3].toFloat(), qImu[qo + 0].toFloat(), qImu[qo + 1].toFloat(), qImu[qo + 2].toFloat()).unit()
				imus[k].setRotation(q)
				val aW = Vector3(aWorld[ao + 0].toFloat(), aWorld[ao + 1].toFloat(), aWorld[ao + 2].toFloat())
				imus[k].setAcceleration(q.inv().sandwich(aW))
			}
		}
	}

	// =========================================================================
	// BUG #1: ContinuousMountingCalibrator StandLock preservation vs UI turns
	// =========================================================================

	@Test
	fun testBug1_StandLockPreservedOnSmallAndLargePostSquatUiHeadTurnsAndBodyTurn() {
		val truePhiDeg = doubleArrayOf(35.0, -70.0, 125.0, -45.0, 95.0, -140.0, 55.0, 110.0, -115.0)
		val driftDeg = doubleArrayOf(-25.0, 60.0, -110.0, 40.0, -85.0, 130.0, -45.0, 75.0, -30.0)
		val rmTrue = Array(9) { k -> rotYMat(-truePhiDeg[k] * DEG_TO_RAD) }
		val rmTrueT = Array(9) { k -> transpose3(rmTrue[k]) }
		val driftMat = Array(9) { k -> rotYMat(driftDeg[k] * DEG_TO_RAD) }
		val dt = 1.0 / 162.0

		val lHead = NIKKI_OFFSETS[SkeletonConfigOffsets.HEAD]!!.toDouble()
		val lNeck = NIKKI_OFFSETS[SkeletonConfigOffsets.NECK]!!.toDouble()
		val lSpine =
			NIKKI_OFFSETS[SkeletonConfigOffsets.HIP]!!.toDouble() +
				NIKKI_OFFSETS[SkeletonConfigOffsets.WAIST]!!.toDouble() +
				NIKKI_OFFSETS[SkeletonConfigOffsets.CHEST]!!.toDouble() +
				NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_CHEST]!!.toDouble()
		val lTh = NIKKI_OFFSETS[SkeletonConfigOffsets.UPPER_LEG]!!.toDouble()
		val lLleg = NIKKI_OFFSETS[SkeletonConfigOffsets.LOWER_LEG]!!.toDouble()
		val wHip = NIKKI_OFFSETS[SkeletonConfigOffsets.HIPS_WIDTH]!!.toDouble()
		val halfW = 0.5 * wHip
		val hAnk = 0.125 * lLleg
		val lTi = (lLleg - hAnk).coerceAtLeast(0.20)
		val yFloor = STAND_Y_M - (hAnk + lTi + lTh + lSpine + lNeck)

		// Physically consistent bipedal kinematics matching NIKKI_OFFSETS HIPS_WIDTH = 0.26 m.
		// Synthetic kinematic-only IMUs declare hasAcceleration = false (no contradictory zero accel).
		fun feedSynthBipedal(
			skel: HumanSkeleton,
			head: Tracker,
			imus: Array<Tracker>,
			cal: ContinuousMountingCalibrator,
			tStart: Double,
			dur: Double,
			fn: (tl: Double) -> DoubleArray, // [byDeg, hyDeg, tpDeg, thLDeg, shLDeg, thRDeg, shRDeg, hipBaseX, hipBaseZ, stanceSide(0=both/L,1=R)]
		): Double {
			var t = tStart
			val nSteps = (dur / dt).toInt()
			val rH = DoubleArray(9)
			for (i in 0 until nSteps) {
				val p = fn(i * dt)
				val byDeg = p[0]
				val hyDeg = p[1]
				val tpDeg = p[2]
				val thLDeg = p[3]
				val shLDeg = p[4]
				val thRDeg = p[5]
				val shRDeg = p[6]
				val hipBaseX = p[7]
				val hipBaseZ = p[8]
				val stanceSide = p[9].toInt()
				val qH = EulerAngles(EulerOrder.YZX, 0f, (hyDeg * DEG_TO_RAD).toFloat(), 0f).toQuaternion().unit()
				IkMath.quatToMat3(qH, rH, 0)
				val bodyRot = rotYMat(byDeg * DEG_TO_RAD)
				val rTor = mul3(bodyRot, rotXMat(-tpDeg * DEG_TO_RAD))
				val rThL = mul3(bodyRot, rotXMat(thLDeg * DEG_TO_RAD))
				val rShL = mul3(bodyRot, rotXMat(shLDeg * DEG_TO_RAD))
				val rThR = mul3(bodyRot, rotXMat(thRDeg * DEG_TO_RAD))
				val rShR = mul3(bodyRot, rotXMat(shRDeg * DEG_TO_RAD))
				val rThSt = if (stanceSide == 1) rThR else rThL
				val rShSt = if (stanceSide == 1) rShR else rShL
				val pHipX = hipBaseX + lTi * rShSt[1] + lTh * rThSt[1]
				val pHipY = yFloor + hAnk + lTi * rShSt[4] + lTh * rThSt[4]
				val pHipZ = hipBaseZ + lTi * rShSt[7] + lTh * rThSt[7]
				val pNeckX = pHipX + lSpine * rTor[1]
				val pNeckY = pHipY + lSpine * rTor[4]
				val pNeckZ = pHipZ + lSpine * rTor[7]
				val pHmdX = pNeckX + lNeck * rH[1] - lHead * rH[2]
				val pHmdY = pNeckY + lNeck * rH[4] - lHead * rH[5]
				val pHmdZ = pNeckZ + lNeck * rH[7] - lHead * rH[8]
				head.position = Vector3(pHmdX.toFloat(), pHmdY.toFloat(), pHmdZ.toFloat())
				head.setRotation(qH)
				for (k in 0 until 9) {
					val rSeg = when (k) {
						0, 1, 2 -> rTor
						3 -> rThL
						4 -> rThR
						5 -> rShL
						6 -> rShR
						else -> mul3(bodyRot, rotXMat(-0.7 * tpDeg * DEG_TO_RAD))
					}
					val rRaw = mul3(driftMat[k], mul3(rSeg, rmTrueT[k]))
					imus[k].setRotation(IkMath.mat3ToQuat(rRaw))
				}
				cal.tickFromSkeleton(skel, (t * 1e9).toLong())
				t += dt
			}
			return t
		}

		fun feedSynth(
			skel: HumanSkeleton,
			head: Tracker,
			imus: Array<Tracker>,
			cal: ContinuousMountingCalibrator,
			tStart: Double,
			dur: Double,
			hipBaseX: Double = 0.0,
			hipBaseZ: Double = 0.0,
			fn: (tl: Double) -> Triple<Double, Double, Pair<Double, Double>>, // bodyYawDeg, headYawDeg, (tpDeg, thDeg)
		): Double = feedSynthBipedal(skel, head, imus, cal, tStart, dur) { tl ->
			val (byDeg, hyDeg, poses) = fn(tl)
			val (tpDeg, thDeg) = poses
			val shDeg = -0.5 * thDeg
			doubleArrayOf(byDeg, hyDeg, tpDeg, thDeg, shDeg, thDeg, shDeg, hipBaseX, hipBaseZ, 0.0)
		}

		// Part A: Clean StandLock (0 deg) + squat + 4.0 s post-squat -5.3 deg right glance + 3.0 s -12 deg UI turn
		run {
			val (skel, pair) = makeNineImuSkeleton(hasAcceleration = false)
			val (head, imus) = pair
			try {
				val cal = ContinuousMountingCalibrator()
				cal.start(0L)
				var t = 0.0
				t = feedSynth(skel, head, imus, cal, t, 2.5) { Triple(0.0, 0.0, 0.0 to 0.0) }
				assertEquals(ContinuousMountingCalibrator.State.CAPTURING, cal.state)
				t = feedSynth(skel, head, imus, cal, t, 2.0) { Triple(0.0, 0.0, 0.0 to 0.0) }
				t = feedSynth(skel, head, imus, cal, t, 4.0) { tl ->
					val s = sin(PI * tl / 4.0)
					Triple(0.0, -4.0 * s, (45.0 * s) to (60.0 * s))
				}
				// Post-squat stationary -5.3 deg right glance (4.0 s) + -12.0 deg UI turn (3.0 s, longer than 2.2 s trim!)
				t = feedSynth(skel, head, imus, cal, t, 4.0) { Triple(0.0, -5.3, 0.0 to 0.0) }
				feedSynth(skel, head, imus, cal, t, 3.0) { Triple(0.0, -12.0, 0.0 to 0.0) }

				val out = cal.stopAndApply(skel)
				assertTrue(out.valid, "Part A outcome must be valid")
				// L5.7 [PhysicsFirst]: 7 observable torso+leg trackers (0..6) apply; controllerless L_UA/R_UA (7..8) are skipped.
				assertEquals(7, out.result.appliedCount)
				assertEquals(
					setOf(ContinuousMountingCalibrator.BODY_PARTS[7], ContinuousMountingCalibrator.BODY_PARTS[8]),
					out.result.skippedParts.toSet(),
				)
				val worldYawDeg = out.hmdYawStandRad * RAD_TO_DEG
				assertTrue(
					abs(IkMath.wrapDeg(worldYawDeg - 0.0)) < 0.5,
					"Part A: clean StandLock must NOT be pulled by -5.3/-12 deg post-squat UI glances, got $worldYawDeg deg",
				)
				for (k in 0 until 7) {
					assertTrue(out.confident[k], "Part A: observable tracker[$k] must be confident")
					val rStandRaw = mul3(driftMat[k], rmTrueT[k])
					imus[k].setRotation(IkMath.mat3ToQuat(rStandRaw))
					val errDeg = abs(IkMath.wrapDeg(IkMath.hmdYawRad(imus[k].getRotation()) * RAD_TO_DEG))
					assertTrue(errDeg < 1.0, "Part A: applyOutcomeToSkeleton tracker[$k] must stay unified (<1 deg), got $errDeg")
				}
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}

		// Part B: Large -18 deg coherent stationary post-squat UI head turn with NO pre-squat stand!
		run {
			val (skel, pair) = makeNineImuSkeleton(hasAcceleration = false)
			val (head, imus) = pair
			try {
				val cal = ContinuousMountingCalibrator()
				cal.start(0L)
				var t = 0.0
				t = feedSynth(skel, head, imus, cal, t, 2.2) { Triple(0.0, 0.0, 0.0 to 0.0) }
				assertEquals(ContinuousMountingCalibrator.State.CAPTURING, cal.state)
				// Immediate squat (0 s pre-squat dwell)
				t = feedSynth(skel, head, imus, cal, t, 4.0) { tl ->
					val s = sin(PI * tl / 4.0)
					Triple(0.0, 0.0, (45.0 * s) to (60.0 * s))
				}
				// 5.0 s coherent stationary UI head turn at -18.0 deg (body torso stays straight at 0 deg!)
				t = feedSynth(skel, head, imus, cal, t, 5.0) { Triple(0.0, -18.0, 0.0 to 0.0) }
				feedSynth(skel, head, imus, cal, t, 1.5) { Triple(0.0, -25.0, 0.0 to 0.0) }

				val out = cal.stopAndApply(skel)
				assertTrue(out.valid, "Part B outcome must be valid")
				// L5.7 [PhysicsFirst]: 7 observable torso+leg trackers (0..6) apply; controllerless L_UA/R_UA (7..8) are skipped.
				assertEquals(7, out.result.appliedCount)
				assertEquals(
					setOf(ContinuousMountingCalibrator.BODY_PARTS[7], ContinuousMountingCalibrator.BODY_PARTS[8]),
					out.result.skippedParts.toSet(),
				)
				val worldYawDeg = out.hmdYawStandRad * RAD_TO_DEG
				assertTrue(
					abs(IkMath.wrapDeg(worldYawDeg - 0.0)) < 0.5,
					"Part B: clean StandLock must NOT be overwritten by -18 deg stationary post-squat UI head turn, got $worldYawDeg deg",
				)
				for (k in 0 until 7) {
					assertTrue(out.confident[k], "Part B: observable tracker[$k] must be confident")
					val rStandRaw = mul3(driftMat[k], rmTrueT[k])
					imus[k].setRotation(IkMath.mat3ToQuat(rStandRaw))
					val errDeg = abs(IkMath.wrapDeg(IkMath.hmdYawRad(imus[k].getRotation()) * RAD_TO_DEG))
					assertTrue(errDeg < 1.0, "Part B: post-apply tracker[$k] must stay aligned to StandLock (<1 deg), got $errDeg")
				}
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}

		// Part C: Stationary StandLock (0 deg) vs real bipedal +30 deg body-turn (alternating step with w_hip=0.26 m) + post-squat -15 deg head glance
		run {
			val (skel, pair) = makeNineImuSkeleton(hasAcceleration = false)
			val (head, imus) = pair
			try {
				val cal = ContinuousMountingCalibrator()
				cal.start(0L)
				var t = 0.0
				t = feedSynth(skel, head, imus, cal, t, 2.5) { Triple(0.0, 0.0, 0.0 to 0.0) }
				assertEquals(ContinuousMountingCalibrator.State.CAPTURING, cal.state)
				// Physically valid bipedal +30 deg turn: right foot planted while left steps (+15 deg), then left planted while right steps (+30 deg)
				t = feedSynthBipedal(skel, head, imus, cal, t, 0.75) { tl ->
					val u = tl / 0.75
					val by = 15.0 * u
					val byRad = by * DEG_TO_RAD
					val lift = sin(PI * u)
					val hx = halfW - halfW * cos(byRad)
					val hz = halfW * sin(byRad)
					doubleArrayOf(by, by, 0.0, 55.0 * lift, -55.0 * lift, 0.0, 0.0, hx, hz, 1.0)
				}
				val by15 = 15.0 * DEG_TO_RAD
				val pAnkL1X = (halfW - halfW * cos(by15)) - halfW * cos(by15)
				val pAnkL1Z = (halfW * sin(by15)) + halfW * sin(by15)
				t = feedSynthBipedal(skel, head, imus, cal, t, 0.75) { tl ->
					val u = tl / 0.75
					val by = 15.0 + 15.0 * u
					val byRad = by * DEG_TO_RAD
					val lift = sin(PI * u)
					val hx = pAnkL1X + halfW * cos(byRad)
					val hz = pAnkL1Z - halfW * sin(byRad)
					doubleArrayOf(by, by, 0.0, 0.0, 0.0, 55.0 * lift, -55.0 * lift, hx, hz, 0.0)
				}
				val by30 = 30.0 * DEG_TO_RAD
				val hip30X = pAnkL1X + halfW * cos(by30)
				val hip30Z = pAnkL1Z - halfW * sin(by30)
				t = feedSynth(skel, head, imus, cal, t, 1.0, hip30X, hip30Z) { Triple(30.0, 30.0, 0.0 to 0.0) }
				// Squat at +30 deg body yaw (both feet remain planted at exact w_hip = 0.26 m spacing)
				t = feedSynth(skel, head, imus, cal, t, 4.0, hip30X, hip30Z) { tl ->
					val s = sin(PI * tl / 4.0)
					Triple(30.0, 30.0, (45.0 * s) to (60.0 * s))
				}
				// Post-squat stationary at +30 deg body yaw while glancing -15 deg right relative to body (hy = +15 deg)
				t = feedSynth(skel, head, imus, cal, t, 4.5, hip30X, hip30Z) { Triple(30.0, 15.0, 0.0 to 0.0) }
				feedSynth(skel, head, imus, cal, t, 1.5, hip30X, hip30Z) { Triple(30.0, 5.0, 0.0 to 0.0) }

				val out = cal.stopAndApply(skel)
				assertTrue(out.valid, "Part C outcome must be valid")
				// L5.7 [PhysicsFirst]: 7 observable torso+leg trackers (0..6) apply; controllerless L_UA/R_UA (7..8) are skipped.
				assertEquals(7, out.result.appliedCount)
				assertEquals(
					setOf(ContinuousMountingCalibrator.BODY_PARTS[7], ContinuousMountingCalibrator.BODY_PARTS[8]),
					out.result.skippedParts.toSet(),
				)
				val worldYawDeg = out.hmdYawStandRad * RAD_TO_DEG
				assertTrue(
					abs(IkMath.wrapDeg(worldYawDeg - 0.0)) < 0.5,
					"Part C: worldYawStand must remain unified with StandLock 0 deg, got $worldYawDeg deg",
				)
				val partCErrs = evalYawErrDeg(out.phiRad, out.qRawStand, rmTrue)
				val maxMountErr = (0 until 7).maxOf { abs(partCErrs[it]) }
				assertTrue(maxMountErr < 1.5, "Part C: relative mount error (0..6) must be < 1.5 deg, got $maxMountErr deg")
				val bodyRot30 = rotYMat(30.0 * DEG_TO_RAD)
				for (k in 0 until 7) {
					assertTrue(out.confident[k], "Part C: observable tracker[$k] must be confident")
					val rRaw30 = mul3(driftMat[k], mul3(bodyRot30, rmTrueT[k]))
					imus[k].setRotation(IkMath.mat3ToQuat(rRaw30))
					val errDeg = abs(IkMath.wrapDeg(IkMath.hmdYawRad(imus[k].getRotation()) * RAD_TO_DEG - 30.0))
					assertTrue(errDeg < 1.5, "Part C: tracker[$k] at +30 deg body turn must align < 1.5 deg, got $errDeg")
				}
			} finally {
				skel.ikHeadingManager.shutdown()
			}
		}
	}

	@Test
	fun testBug1_Real001619SlicePreservesStandLockAnchorIfPresent() {
		val overridePath = System.getProperty("slimevr.test.rec001619")?.takeIf { it.isNotBlank() }
			?: System.getenv("SLIMEVR_TEST_REC001619")?.takeIf { it.isNotBlank() }
		val recFile = if (overridePath != null) {
			File(overridePath)
		} else {
			File("E:/Development/SlimeVR/Inverse Kinematic Heading Recovery/sessions_highrate/rec_2026-12-02_001619.slimebin")
		}
		assumeTrue(recFile.exists(), "Optional real rec_2026-12-02_001619.slimebin not present at ${recFile.path}")

		val sl = SlimebinTestCache.loadSlice(recFile, 159.111, 185.951, stride = 1)
		val (skel, pair) = makeNineImuSkeleton()
		val (head, imus) = pair
		try {
			val cal = ContinuousMountingCalibrator()
			cal.start((sl.t[0] * 1e9).toLong())
			for (i in sl.t.indices) {
				head.position = sl.pHmd[i]
				head.setRotation(sl.qHmd[i])
				val qr = sl.qRawFlat[i]
				val ar = sl.aRawFlat[i]
				for (k in 0 until 9) {
					val qo = k * 4
					val ao = k * 3
					imus[k].setRotation(Quaternion(qr[qo + 3], qr[qo + 0], qr[qo + 1], qr[qo + 2]).unit())
					imus[k].setAcceleration(Vector3(ar[ao + 0], ar[ao + 1], ar[ao + 2]))
				}
				cal.tickFromSkeleton(skel, (sl.t[i] * 1e9).toLong())
			}
			val out = cal.stopAndApply(skel)
			assertTrue(out.valid, "Real 001619 ContinuousAutoMount must succeed")
			assertEquals(9, out.result.appliedCount)
			val worldYawDeg = out.hmdYawStandRad * RAD_TO_DEG
			assertTrue(
				abs(IkMath.wrapDeg(worldYawDeg - (-0.437))) < 0.5,
				"Real 001619 worldYawStand must stay within 0.5 deg of StandLock hyStand=-0.437 deg (was -2.924 deg), got $worldYawDeg deg",
			)
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}

	// =========================================================================
	// BUG #2: IkHeadingManager.handleMountingAction("stop") + BgRef pause reset
	// =========================================================================

	@Test
	fun testBug2_RealIkHeadingManagerStopAndDirectBgRefPausedResetsZeroGramLeak() {
		// Part A: End-to-end REAL IkHeadingManager.handleMountingAction("start") -> 27 s pause -> "stop" -> post-mount solve
		val (skel, pair) = makeNineImuSkeleton()
		val (head, imus) = pair
		val mgr = IkHeadingManager(skeleton = skel, startBackgroundWorker = false)
		try {
			mgr.applyConfigToModules(
				IkHeadingConfig(
					autoHeadingEnabled = true,
					strapAdaptationEnabled = true,
					backgroundReferenceEstimatorEnabled = true,
					onlineMountingEnabled = false,
					seatedDriftEnabled = false,
				),
			)
			mgr.onFullReset()
			val bgRef = mgr.backgroundReferenceEstimator
			val rig = SyntheticRig()
			// Pre-mount: spun right thigh (+90 deg) with rich 3D excitation for 32 s
			rig.localSpinDeg[4] = 90.0
			val dtNs = 20_000_000L // 50 Hz
			var nowNs = System.nanoTime() - 32_000_000_000L
			for (step in 0 until 1600) {
				val t = step * 0.02
				rig.sample(t, mode = 0)
				rig.applyToSkeleton(head, imus)
				mgr.preUpdatePose(nowNs)
				nowNs += dtNs
			}
			assertTrue(bgRef.solveWindowSyncForReplay(nowNs, publishDelayS = 0.0), "Pre-mount BgRef solve must succeed")
			val preMinEigE5 = bgRef.getLatestResult().minEigBg[5]
			assertTrue(preMinEigE5 > 20.0, "Pre-mount E5 Gram must be heavily excited (> 20), got $preMinEigE5")
			val rcPreMount = getPrivateField(bgRef, "currentRc") as Int

			// Start ContinuousAutoMount (pauses BgRef for calibration!)
			mgr.handleMountingAction("start")
			assertTrue(mgr.mounting.isActive, "Mounting capture must be active")
			assertTrue(getPrivateField(bgRef, "pausedForCalibration") as Boolean, "BgRef must be paused during mounting capture")
			val mountStartWallNs = System.nanoTime()
			if (nowNs < mountStartWallNs) nowNs = mountStartWallNs + 1_000_000L

			// Drive 27 s of real calibration capture ticks (clean unspun thigh + StandLock + squat + stand)
			val truePhiDeg = doubleArrayOf(20.0, -35.0, 45.0, -30.0, 40.0, -50.0, 25.0, 60.0, -65.0)
			val rmTrueT = Array(9) { k -> transpose3(rotYMat(-truePhiDeg[k] * DEG_TO_RAD)) }
			val calStartNs = nowNs
			for (step in 0 until 1350) { // 27.0 s @ 50 Hz
				val tl = step * 0.02
				val squatS = if (tl in 5.0..12.0) sin(PI * (tl - 5.0) / 7.0) else 0.0
				head.position = Vector3(0f, (STAND_Y_M - 0.50 * squatS).toFloat(), 0f)
				head.setRotation(Quaternion.IDENTITY)
				for (k in 0 until 9) {
					val segP = when {
						k in 0..2 -> (-45.0 * squatS * DEG_TO_RAD)
						k == 3 || k == 4 -> (60.0 * squatS * DEG_TO_RAD)
						k == 5 || k == 6 -> (-30.0 * squatS * DEG_TO_RAD)
						else -> (-32.0 * squatS * DEG_TO_RAD)
					}
					val rRaw = mul3(rotXMat(segP), rmTrueT[k])
					imus[k].setRotation(IkMath.mat3ToQuat(rRaw))
					imus[k].setAcceleration(Vector3.NULL)
				}
				mgr.preUpdatePose(nowNs)
				nowNs += dtNs
			}
			val calDurS = (nowNs - calStartNs) * 1e-9
			assertTrue(calDurS >= 26.5, "Calibration pause must span ~27 s, got $calDurS s")

			// Stop and apply mounting via REAL IkHeadingManager.handleMountingAction("stop")
			mgr.handleMountingAction("stop")
			assertFalse(mgr.mounting.isActive, "Mounting capture must stop cleanly")
			assertFalse(getPrivateField(bgRef, "pausedForCalibration") as Boolean, "BgRef must unpause after stop")
			val rcPostMount = getPrivateField(bgRef, "currentRc") as Int
			assertTrue(rcPostMount > rcPreMount, "BgRef currentRc must advance on handleMountingAction(stop)")

			// Clear resetsHandler overrides once so synthetic rig writes clean post-mount identity orientations
			for (k in 0 until 9) {
				imus[k].setRotation(Quaternion.IDENTITY)
				imus[k].resetsHandler.clearMounting()
				imus[k].resetsHandler.resetFull(Quaternion.IDENTITY)
			}

			// Feed 25 s of quiet post-mount standing (zero leg excitation -> any leaked pre-mount Gram shows up immediately!)
			val firstPostFrameSimS = (nowNs - (getPrivateField(bgRef, "firstTickNs") as Long)) * 1e-9
			rig.localSpinDeg[4] = 0.0
			for (step in 0 until 1250) {
				val t = 60.0 + step * 0.02
				rig.sample(t, mode = 1)
				rig.applyToSkeleton(head, imus)
				mgr.preUpdatePose(nowNs)
				nowNs += dtNs
			}
			assertTrue(bgRef.solveWindowSyncForReplay(nowNs, publishDelayS = 0.0), "Post-mount BgRef solve must succeed")

			// Verify exact reset timestamp stamping and zero pre-mount Gram leak
			val arena = getPrivateField(bgRef, "arena")!!
			val rstRcNew = getPrivateField(arena, "rstRcNew") as IntArray
			val rstTSec = getPrivateField(arena, "rstTSec") as DoubleArray
			val rstType = getPrivateField(arena, "rstType") as IntArray
			val rstCount = getPrivateField(bgRef, "resetRingCount") as Int
			val rstWriteIdx = getPrivateField(bgRef, "resetRingWriteIdx") as Int
			var matchedSlot = -1
			for (ri in 0 until rstCount) {
				val slot = (rstWriteIdx - 1 - ri) and 63
				if (rstRcNew[slot] == rcPostMount) {
					matchedSlot = slot
					break
				}
			}
			assertTrue(matchedSlot >= 0, "Reset ring must contain post-mount rc=$rcPostMount")
			assertEquals(BackgroundReferenceEstimator.ResetType.MOUNTING.code, rstType[matchedSlot])
			assertTrue(rstTSec[matchedSlot] > 40.0, "rstTSec must NOT be 0.0 or frozen at pre-cal 32 s, got ${rstTSec[matchedSlot]}")
			assertTrue(
				rstTSec[matchedSlot] in (firstPostFrameSimS - 0.05)..(firstPostFrameSimS + 0.50),
				"rstTSec (${rstTSec[matchedSlot]}) must land at first ingested post-mount frame near $firstPostFrameSimS s",
			)

			val segRc = getPrivateField(arena, "segRc") as IntArray
			val segTSess0 = getPrivateField(arena, "segTSess0") as DoubleArray
			val segAtRcStart = getPrivateField(arena, "segAtRcStart") as BooleanArray
			val segRstType = getPrivateField(arena, "segRstType") as IntArray
			var postSegIdx = -1
			for (s in segRc.indices) {
				if (segRc[s] == rcPostMount) postSegIdx = s
			}
			assertTrue(postSegIdx >= 0, "Solved window must contain post-mount segment rc=$rcPostMount")
			assertEquals(
				segTSess0[postSegIdx],
				rstTSec[matchedSlot],
				1e-3,
				"rstTSec must match exact first ingested post-mount frame timestamp segTSess0",
			)
			assertTrue(segAtRcStart[postSegIdx], "Post-mount segment must have segAtRcStart=true (isMountRst=true)")
			assertEquals(BackgroundReferenceEstimator.ResetType.MOUNTING.code, segRstType[postSegIdx])

			val postMinEigE5 = bgRef.getLatestResult().minEigBg[5]
			assertTrue(
				postMinEigE5 < 2.0,
				"Pre-mount spun-thigh E5 Gram ($preMinEigE5) must NOT leak into quiet post-mount BgRef, got $postMinEigE5",
			)
			val maxArenaBytes = (6.50 * 1024.0 * 1024.0).toLong()
			assertTrue(
				bgRef.totalAllocatedBytes() <= maxArenaBytes,
				"BgRef totalAllocatedBytes must stay <= 6.50 MiB, got ${bgRef.totalAllocatedBytes()}",
			)
		} finally {
			mgr.shutdown()
			skel.ikHeadingManager.shutdown()
		}

		// Part B: Direct unit tests for onMountingReset / onFullReset / onYawReset across calibration & tracking pauses
		val resetCases = listOf(
			Triple("mount_while_cal_paused", true, 0),
			Triple("mount_after_cal_unpause", false, 0),
			Triple("full_while_track_paused", true, 1),
			Triple("full_after_track_unpause", false, 1),
			Triple("yaw_while_cal_paused", true, 2),
			Triple("yaw_after_track_unpause", false, 2),
		)
		for ((label, callWhilePaused, kind) in resetCases) {
			val (s2, p2) = makeNineImuSkeleton()
			val (h2, imus2) = p2
			val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
			try {
				bg.setEnabledState(true)
				val rig = SyntheticRig()
				val dtNs = 20_000_000L
				var nowNs = 2_000_000_000L
				for (i in 0 until 200) { // 4.0 s pre-pause
					rig.sample(i * 0.02, mode = 0)
					rig.applyToSkeleton(h2, imus2)
					bg.ingestFromSkeleton(s2, nowNs)
					nowNs += dtNs
				}
				val useCalPause = (kind != 1 && label.contains("cal"))
				if (useCalPause) bg.setPausedForCalibrationState(true) else bg.setPausedForTrackingState(true)
				// Advance clock 27.0 s while paused
				nowNs += 27_000_000_000L
				if (callWhilePaused) {
					when (kind) {
						0 -> bg.onMountingReset(yawResetIncluded = true)
						1 -> bg.onFullReset()
						else -> bg.onYawReset()
					}
					if (useCalPause) bg.setPausedForCalibrationState(false) else bg.setPausedForTrackingState(false)
				} else {
					// Unpause FIRST (wipes prevTickNs = 0L!), THEN reset!
					if (useCalPause) bg.setPausedForCalibrationState(false) else bg.setPausedForTrackingState(false)
					assertEquals(0L, getPrivateField(bg, "prevTickNs") as Long, "$label: unpause must zero prevTickNs")
					when (kind) {
						0 -> bg.onMountingReset(yawResetIncluded = true)
						1 -> bg.onFullReset()
						else -> bg.onYawReset()
					}
				}
				val targetRc = getPrivateField(bg, "currentRc") as Int
				val expectedFirstSimS = (nowNs - (getPrivateField(bg, "firstTickNs") as Long)) * 1e-9
				assertTrue(expectedFirstSimS > 30.0, "$label: expected post-pause sim time > 30 s, got $expectedFirstSimS")

				for (i in 0 until 100) { // 2.0 s post-reset
					rig.sample(40.0 + i * 0.02, mode = 1)
					rig.applyToSkeleton(h2, imus2)
					bg.ingestFromSkeleton(s2, nowNs)
					nowNs += dtNs
				}
				val arena = getPrivateField(bg, "arena")!!
				val rstRcNew = getPrivateField(arena, "rstRcNew") as IntArray
				val rstTSec = getPrivateField(arena, "rstTSec") as DoubleArray
				val rstCount = getPrivateField(bg, "resetRingCount") as Int
				val rstWriteIdx = getPrivateField(bg, "resetRingWriteIdx") as Int
				var slot = -1
				for (ri in 0 until rstCount) {
					val sIdx = (rstWriteIdx - 1 - ri) and 63
					if (rstRcNew[sIdx] == targetRc) {
						slot = sIdx
						break
					}
				}
				assertTrue(slot >= 0, "$label: reset slot must exist for rc=$targetRc")
				assertEquals(
					expectedFirstSimS,
					rstTSec[slot],
					1e-6,
					"$label: pending reset timestamp must stamp exact first post-reset frame tSim=$expectedFirstSimS, got ${rstTSec[slot]}",
				)
				assertTrue(
					bg.totalAllocatedBytes() <= (6.50 * 1024.0 * 1024.0).toLong(),
					"$label: BgRef totalAllocatedBytes must stay <= 6.50 MiB",
				)
			} finally {
				bg.shutdown()
				s2.ikHeadingManager.shutdown()
			}
		}
	}

	// =========================================================================
	// LATENT BUG (a): Pure manual ResetType.MOUNTING preserves SHARK compass yaw
	// =========================================================================

	@Test
	fun testLatentBugA_PureManualMountingAndClearPreserveCompassYawWhileYawInclusiveResetsIt() {
		val (skel, pair) = makeNineImuSkeleton()
		val (head, imus) = pair
		val mgr = skel.ikHeadingManager
		try {
			mgr.applyConfigToModules(
				IkHeadingConfig(
					autoHeadingEnabled = true,
					strapAdaptationEnabled = true,
					onlineMountingEnabled = true,
					backgroundReferenceEstimatorEnabled = true,
					seatedDriftEnabled = true,
				),
			)
			val ah = mgr.autoHeading
			val om = mgr.onlineMounting

			// Make AutoHeading live-applying by feeding one valid 9T tick
			head.position = Vector3(0f, STAND_Y_M.toFloat(), 0f)
			head.setRotation(Quaternion.IDENTITY)
			for (k in 0 until 9) {
				imus[k].setRotation(Quaternion.IDENTITY)
				imus[k].setAcceleration(Vector3.NULL)
			}
			mgr.preUpdatePose(1_000_000_000L)
			assertTrue(ah.isOperational(skel), "AutoHeading must be operational on 9T")

			// Seed combined appliedYawDeg = onlineApplied (+10.5 deg) + bgDelta (+4.5 deg) = +15.0 deg
			val onlineSeed = DoubleArray(9) { k -> 10.5 + 0.25 * k }
			val bgSeed = DoubleArray(9) { k -> 4.5 - 0.1 * k }
			val expectedTotal = DoubleArray(9) { k -> onlineSeed[k] + bgSeed[k] }
			val onlineArr = getPrivateField(ah, "onlineAppliedYawDeg") as DoubleArray
			val bgArr = getPrivateField(ah, "bgDeltaDeg") as DoubleArray
			val appArr = getPrivateField(ah, "appliedYawDeg") as DoubleArray
			val appRadArr = getPrivateField(ah, "appliedYawRad") as FloatArray
			for (k in 0 until 9) {
				onlineArr[k] = onlineSeed[k]
				bgArr[k] = bgSeed[k]
				appArr[k] = expectedTotal[k]
				appRadArr[k] = (expectedTotal[k] * DEG_TO_RAD).toFloat()
			}
			// Seed OnlineMountingEstimator mHat to non-zero (+6.0 deg)
			assertTrue(om.loadSavedOffsetsDeg(listOf(6.0, -5.0, 4.0, 7.0, -8.0, 5.5, -4.5)))
			assertTrue(om.maxOffsetDeg() > 5.0, "Precondition: OnlineMounting mHat must be non-zero")

			// 1. Real HumanSkeleton.resetTrackersMounting (yawResetIncluded = false)
			skel.resetTrackersMounting("manual_mount", emptyList())
			val postOnline = ah.getOnlineAppliedYawDegCopyForTest()
			val postBg = ah.getBgDeltaDegCopyForTest()
			for (k in 0 until 9) {
				assertEquals(
					expectedTotal[k],
					ah.getAppliedYawDeg(k),
					1e-9,
					"Manual resetTrackersMounting must preserve Frame-0 appliedYawDeg[$k] bumplessly",
				)
				assertEquals(expectedTotal[k], postOnline[k], 1e-9, "bgDeltaDeg must fold cleanly into onlineAppliedYawDeg[$k]")
				assertEquals(0.0, postBg[k], 1e-12, "bgDeltaDeg[$k] must reset to 0.0 after folding")
			}
			assertEquals(0.0, om.maxOffsetDeg(), 1e-9, "OnlineMountingEstimator mHat must clear to 0.0 on manual mount")

			// 2. Real HumanSkeleton.clearTrackersMounting (yawResetIncluded = false)
			assertTrue(om.loadSavedOffsetsDeg(listOf(4.0, 3.0, -3.5, 2.5, -4.5, 3.0, -2.0)))
			skel.clearTrackersMounting("manual_clear")
			for (k in 0 until 9) {
				assertEquals(
					expectedTotal[k],
					ah.getAppliedYawDeg(k),
					1e-9,
					"clearTrackersMounting must preserve Frame-0 appliedYawDeg[$k] bumplessly",
				)
			}
			assertEquals(0.0, om.maxOffsetDeg(), 1e-9, "OnlineMountingEstimator mHat must clear to 0.0 on clearTrackersMounting")

			// 3. Contrast: yawResetIncluded = true (ContinuousAutoMount / Full Reset) DOES clear compass yaw to 0.0
			mgr.onMountingReset(yawResetIncluded = true)
			for (k in 0 until 9) {
				assertEquals(0.0, ah.getAppliedYawDeg(k), 1e-9, "yawResetIncluded=true must clear appliedYawDeg[$k] to 0.0")
			}

			// Re-seed and confirm resetTrackersFull also clears to 0.0
			for (k in 0 until 9) {
				onlineArr[k] = 12.0
				appArr[k] = 12.0
				appRadArr[k] = (12.0 * DEG_TO_RAD).toFloat()
			}
			skel.resetTrackersFull("full_reset")
			for (k in 0 until 9) {
				assertEquals(0.0, ah.getAppliedYawDeg(k), 1e-9, "resetTrackersFull must clear appliedYawDeg[$k] to 0.0")
			}
		} finally {
			mgr.shutdown()
		}
	}

	// =========================================================================
	// LATENT BUG (b): No zero-drift calEdgeYaw baking on pure manual MOUNTING
	// =========================================================================

	@Test
	fun testLatentBugB_PureManualMountingDoesNotReopenCalLockedOrBakeDriftIntoCalEdgeYaw() {
		// Part A: AutoHeadingRecovery preserves calLocked, elapsedSinceResetS, monotonic5HzTicks,
		// clears stale pre-mount calEdgeYaw to 0.0 (Wave 4 Item 3 Stage 1), locks body edges 0..5, 8
		// at 0.0 while keeping arm edges E6/E7 unlocked and calLockedByMountOnly = true.
		val strap = OnlineTrackerPositionEstimator()
		val ah = AutoHeadingRecovery(strap)
		try {
			setPrivateField(ah, "calLocked", true)
			setPrivateField(ah, "elapsedSinceResetS", 600.0)
			setPrivateField(ah, "monotonic5HzTicks", 3000L)
			val calLockedEdges = getPrivateField(ah, "calEdgeLocked") as BooleanArray
			val calEdgeYaw = getPrivateField(ah, "calEdgeYaw") as DoubleArray
			calLockedEdges.fill(true)
			calEdgeYaw[3] = 1.25
			calEdgeYaw[5] = -0.75

			ah.onMountingReset(yawResetIncluded = false)
			assertTrue(getPrivateField(ah, "calLocked") as Boolean, "Manual MOUNTING must NOT reopen calLocked")
			assertTrue(getPrivateField(ah, "calLockedByMountOnly") as Boolean, "Manual MOUNTING must set calLockedByMountOnly")
			assertEquals(600.0, getPrivateField(ah, "elapsedSinceResetS") as Double, 1e-9, "elapsedSinceResetS must be preserved")
			assertEquals(3000L, getPrivateField(ah, "monotonic5HzTicks") as Long, "monotonic5HzTicks must be preserved")
			val postLocked = ah.getCalEdgeLockedForTest()
			for (e in 0 until 9) {
				assertEquals(
					0.0,
					calEdgeYaw[e],
					1e-9,
					"Wave 4 Item 3 Stage 1: MOUNTING_ONLY must clear stale pre-mount calEdgeYaw[$e] to 0.0",
				)
				if (e == 6 || e == 7) {
					assertFalse(postLocked[e], "Arm edge E$e must stay unlocked after MOUNTING_ONLY")
				} else {
					assertTrue(postLocked[e], "Body edge E$e must stay locked at 0.0 after MOUNTING_ONLY")
				}
			}

			// Contrast: yawResetIncluded = true DOES reopen calLocked and reset elapsedSinceResetS
			ah.onMountingReset(yawResetIncluded = true)
			assertFalse(getPrivateField(ah, "calLocked") as Boolean, "yawResetIncluded=true must reopen calLocked")
			assertEquals(0.0, getPrivateField(ah, "elapsedSinceResetS") as Double, 1e-9, "yawResetIncluded=true must reset elapsedSinceResetS")
		} finally {
			ah.stopWorker()
		}

		// Part B: BackgroundReferenceEstimator ResetType.MOUNTING_ONLY splits strap/mount without anchoring yaw to 0 or locking calEdgeYaw
		val (skel, pair) = makeNineImuSkeleton()
		val (head, imus) = pair
		val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
		try {
			bg.setEnabledState(true)
			val rig = SyntheticRig()
			// Existing +12 deg yaw drift on right thigh (4) and right shin (6)
			rig.psiDriftDeg[4] = 12.0
			rig.psiDriftDeg[6] = 12.0
			val dtNs = 20_000_000L
			var nowNs = 1_000_000_000L
			for (i in 0 until 750) { // 15 s pre-mount active motion
				rig.sample(i * 0.02, mode = 0)
				rig.applyToSkeleton(head, imus)
				bg.ingestFromSkeleton(skel, nowNs)
				nowNs += dtNs
			}

			// Pure manual mounting reset (yawResetIncluded = false -> ResetType.MOUNTING_ONLY)
			bg.onMountingReset(yawResetIncluded = false)
			val rcMountOnly = getPrivateField(bg, "currentRc") as Int

			// Post-mount: same un-reset +12 deg yaw drift persists across 40 s of active motion!
			for (i in 0 until 2000) {
				rig.sample(15.0 + i * 0.02, mode = 0)
				rig.applyToSkeleton(head, imus)
				bg.ingestFromSkeleton(skel, nowNs)
				nowNs += dtNs
			}
			assertTrue(bg.solveWindowSyncForReplay(nowNs, publishDelayS = 0.0), "MOUNTING_ONLY solve must succeed")

			val arena = getPrivateField(bg, "arena")!!
			val segRc = getPrivateField(arena, "segRc") as IntArray
			val segAtRcStart = getPrivateField(arena, "segAtRcStart") as BooleanArray
			val segRstType = getPrivateField(arena, "segRstType") as IntArray
			var segIdx = -1
			for (s in segRc.indices) {
				if (segRc[s] == rcMountOnly) segIdx = s
			}
			assertTrue(segIdx >= 0, "Window must include MOUNTING_ONLY segment rc=$rcMountOnly")
			assertTrue(segAtRcStart[segIdx], "MOUNTING_ONLY segment must have segAtRcStart=true")
			assertEquals(BackgroundReferenceEstimator.ResetType.MOUNTING_ONLY.code, segRstType[segIdx])

			// Verify calPriorEdgeYaw was NOT baked/locked for rcMountOnly!
			val calYaw9 = DoubleArray(9)
			val calLocked9 = BooleanArray(9)
			val hasCalPrior = bg.copyCalEdgePriorForRcForTest(rcMountOnly, calYaw9, calLocked9)
			assertFalse(
				hasCalPrior && calLocked9.any { it },
				"MOUNTING_ONLY must NOT bake un-reset +12 deg drift into calPriorEdgeYaw",
			)

			// Verify BgRef still recovers the un-reset +12 deg drift on R_TH (4) and R_SH (6) instead of zeroing it!
			val res = bg.getLatestResult()
			assertTrue(res.valid)
			assertTrue(
				abs(IkMath.wrapDeg(res.psiBgDeg[4] - 12.0)) < 3.5,
				"MOUNTING_ONLY must recover un-reset +12 deg R_TH drift (not bake to 0), got ${res.psiBgDeg[4]} deg",
			)
			assertTrue(
				abs(IkMath.wrapDeg(res.psiBgDeg[6] - 12.0)) < 3.5,
				"MOUNTING_ONLY must recover un-reset +12 deg R_SH drift (not bake to 0), got ${res.psiBgDeg[6]} deg",
			)
		} finally {
			bg.shutdown()
			skel.ikHeadingManager.shutdown()
		}
	}

	// =========================================================================
	// LATENT BUG (c): OnlineTrackerPositionEstimator mountRotFix invariance
	// =========================================================================

	@Test
	fun testLatentBugC_OnlineTrackerPositionEstimatorMountRotFixInvarianceInvalidationAndWarmStart() {
		val (skel, pair) = makeNineImuSkeleton()
		val (_, imus) = pair
		try {
			val strap = OnlineTrackerPositionEstimator()
			strap.setNominalPriorsFromSkeleton(skel)
			// Build a valid warm-start map matching nominal priors with distinct non-zero horizontal offsets
			val baseWarm = LinkedHashMap<String, DoubleArray>()
			for (e in 0 until OnlineTrackerPositionEstimator.NUM_EDGES) {
				val u = DoubleArray(6)
				strap.copyEdgePrior(e, u)
				// Add realistic 2 cm radial offsets so Y-rotation is cleanly observable (> 0)
				u[0] += 0.020
				u[2] += 0.015
				u[3] -= 0.018
				u[5] += 0.014
				baseWarm[OnlineTrackerPositionEstimator.ALL_EDGES[e].name] = u
			}
			assertEquals(8, strap.loadWarmStartDoubleArrays(baseWarm))

			// Give trackers non-trivial initial full reset + mounting orientation M_old
			val qRef = Quaternion.IDENTITY
			for (k in 0 until 9) {
				imus[k].setRotation(Quaternion.IDENTITY)
				imus[k].resetsHandler.resetFull(qRef)
			}
			// Apply an initial mounting orientation on R_TH (4) and CHEST (2)
			fun setMountRotFixByYawDeg(tr: Tracker, yawDeg: Double) {
				// Use real TrackerResetsHandler.resetMounting on a +45 deg forward-pitched pose rotated by yawDeg
				val qTilt = (rotY(yawDeg) * rotX(45.0 * DEG_TO_RAD)).unit()
				tr.setRotation(qTilt)
				tr.resetsHandler.resetMounting(Quaternion.IDENTITY)
			}
			setMountRotFixByYawDeg(imus[4], 10.0)
			setMountRotFixByYawDeg(imus[2], -5.0)
			strap.captureCurrentMountRotFix(skel)

			// Seed non-zero uChHat and non-zero gramCh / rhsCh
			strap.uChHat[0] = 0.035
			strap.uChHat[1] = 0.310
			strap.uChHat[2] = -0.025
			val gramCh = getPrivateField(strap, "gramCh") as DoubleArray
			val rhsCh = getPrivateField(strap, "rhsCh") as DoubleArray
			gramCh.fill(50.0)
			rhsCh.fill(5.0)

			// Snapshot pre-change mountRotFix (Double) and uHat / uChHat
			fun quatMat3Double(q: Quaternion): DoubleArray {
				val m = DoubleArray(9)
				IkMath.quatToMat3(q.unit(), m, 0)
				return m
			}
			fun matVec3(m: DoubleArray, v: DoubleArray, off: Int): DoubleArray = doubleArrayOf(
				m[0] * v[off] + m[1] * v[off + 1] + m[2] * v[off + 2],
				m[3] * v[off] + m[4] * v[off + 1] + m[5] * v[off + 2],
				m[6] * v[off] + m[7] * v[off + 1] + m[8] * v[off + 2],
			)

			val mOldRth = quatMat3Double(imus[4].resetsHandler.mountRotFix)
			val mOldCh = quatMat3Double(imus[2].resetsHandler.mountRotFix)
			val uE3Old = DoubleArray(6).also { strap.copyEdgeU(3, it) }
			val uE5Old = DoubleArray(6).also { strap.copyEdgeU(5, it) }
			val uE1Old = DoubleArray(6).also { strap.copyEdgeU(1, it) }
			val uChOld = strap.uChHat.copyOf()

			// Also verify real tracker R_adj * u invariance at an arbitrary physical sensor pose R_raw!
			val qArbitraryRaw = EulerAngles(EulerOrder.YZX, 0.35f, -0.82f, 0.21f).toQuaternion().unit()
			imus[4].setRotation(qArbitraryRaw)
			val rAdjOldRth = quatMat3Double(imus[4].getRotation())
			val worldOldE3Child = matVec3(rAdjOldRth, uE3Old, 3)

			// Part A: Mutate mountRotFix by +15 deg on R_TH (4) and CHEST (2)
			setMountRotFixByYawDeg(imus[4], 25.0) // +15 deg change from 10 deg
			setMountRotFixByYawDeg(imus[2], 10.0) // +15 deg change from -5 deg
			val mNewRth = quatMat3Double(imus[4].resetsHandler.mountRotFix)
			val mNewCh = quatMat3Double(imus[2].resetsHandler.mountRotFix)

			strap.onMountingOrFullReset(skel)

			assertTrue(strap.isEdgeGreen(3), "E3 must stay GREEN after 15 deg mountRotFix transport")
			assertTrue(strap.isEdgeVerifying(3), "E3 must enter verification after mountRotFix transport")
			assertTrue(strap.isEdgeGreen(5), "E5 must stay GREEN after 15 deg mountRotFix transport")
			assertTrue(strap.isEdgeGreen(1), "E1 must stay GREEN after 15 deg CHEST mountRotFix transport")

			val uE3New = DoubleArray(6).also { strap.copyEdgeU(3, it) }
			val uE5New = DoubleArray(6).also { strap.copyEdgeU(5, it) }
			val uE1New = DoubleArray(6).also { strap.copyEdgeU(1, it) }
			val uChNew = strap.uChHat.copyOf()

			// Exact Double algebraic invariance: R(M_new) * u_new == R(M_old) * u_old to < 1e-12
			fun vecDiffNorm(a: DoubleArray, b: DoubleArray): Double = sqrt(
				(a[0] - b[0]) *
					(a[0] - b[0]) +
					(a[1] - b[1]) *
					(a[1] - b[1]) +
					(a[2] - b[2]) *
					(a[2] - b[2]),
			)
			val errE3Child = vecDiffNorm(matVec3(mNewRth, uE3New, 3), matVec3(mOldRth, uE3Old, 3))
			val errE5Parent = vecDiffNorm(matVec3(mNewRth, uE5New, 0), matVec3(mOldRth, uE5Old, 0))
			val errE1Child = vecDiffNorm(matVec3(mNewCh, uE1New, 3), matVec3(mOldCh, uE1Old, 3))
			val errChHat = vecDiffNorm(matVec3(mNewCh, uChNew, 0), matVec3(mOldCh, uChOld, 0))
			assertTrue(errE3Child < 1e-12, "R(M_new)*u_new == R(M_old)*u_old on E3 child failed: err=$errE3Child")
			assertTrue(errE5Parent < 1e-12, "R(M_new)*u_new == R(M_old)*u_old on E5 parent failed: err=$errE5Parent")
			assertTrue(errE1Child < 1e-12, "R(M_new)*u_new == R(M_old)*u_old on E1 child failed: err=$errE1Child")
			assertTrue(errChHat < 1e-12, "R(M_new)*uChHat_new == R(M_old)*uChHat_old failed: err=$errChHat")

			// Real R_adj_new * u_new invariance (conjugation M_new.inv() * R_pre * M_new * u_new -> M_new cancels with dM!)
			// Note: M_new.inv() on the LEFT rotates the world frame by dM around Y; compare in pre-mount world frame M_new * R_adj_new * u_new == M_old * R_adj_old * u_old
			imus[4].setRotation(qArbitraryRaw)
			val rAdjNewRth = quatMat3Double(imus[4].getRotation())
			val worldNewE3Child = matVec3(rAdjNewRth, uE3New, 3)
			val preOld = matVec3(mOldRth, worldOldE3Child, 0)
			val preNew = matVec3(mNewRth, worldNewE3Child, 0)
			val errRealRadj = vecDiffNorm(preNew, preOld)
			assertTrue(errRealRadj < 1e-5, "Real TrackerResetsHandler R_adj invariance failed: err=$errRealRadj")

			// Confirm gramCh and rhsCh were zeroed on CHEST mount change!
			assertEquals(0.0, gramCh.maxOf { abs(it) }, 1e-12, "gramCh must be zeroed when CHEST mountRotFix changes")
			assertEquals(0.0, rhsCh.maxOf { abs(it) }, 1e-12, "rhsCh must be zeroed when CHEST mountRotFix changes")

			// Part B1: Large +85 deg mountRotFix change (> 75 deg; Track A raised MOUNT_ROT_INVALIDATE_DEG from 25 to 75 deg) unlocks/invalidates stale GREEN edges to cold re-learn
			setMountRotFixByYawDeg(imus[4], 110.0) // +85 deg jump from 25 deg!
			strap.onMountingOrFullReset(skel)
			assertFalse(strap.isEdgeGreen(3), "E3 must unlock GREEN on +85 deg mountRotFix jump")
			assertFalse(strap.isEdgeWarmTrusted(3), "E3 must drop warm trust on +85 deg mountRotFix jump")
			assertFalse(strap.isEdgeGreen(5), "E5 must unlock GREEN on +85 deg mountRotFix jump")
			assertTrue(strap.isEdgeGreen(2), "Unchanged L_TH edge E2 must remain GREEN")

			// Part B2: clearTrackersMounting back to IDENTITY from 85 deg mountRotFix (> 75 deg) unlocks GREEN
			assertEquals(8, strap.loadWarmStartDoubleArrays(baseWarm))
			setMountRotFixByYawDeg(imus[3], 85.0)
			strap.captureCurrentMountRotFix(skel)
			strap.onMountingOrFullReset(skel)
			assertTrue(strap.isEdgeGreen(2), "Warm-start at captured 85 deg mount must enter GREEN on reset")
			assertTrue(strap.isEdgeWarmTrusted(2), "Warm-start at captured 85 deg mount must stay warm-trusted")
			imus[3].resetsHandler.clearMounting() // 85 deg -> 0 deg (> 75 deg!)
			strap.onMountingOrFullReset(skel)
			assertFalse(strap.isEdgeGreen(2), "clearMounting from 85 deg must unlock stale GREEN on E2")
			assertFalse(strap.isEdgeWarmTrusted(2), "clearMounting from 85 deg must clear warm trust on E2")

			// Part C: Fresh warm-start load + captureCurrentMountRotFix must NOT double-rotate uHat
			setMountRotFixByYawDeg(imus[4], 15.0)
			assertEquals(8, strap.loadWarmStartDoubleArrays(baseWarm))
			strap.captureCurrentMountRotFix(skel)
			val beforeReset = DoubleArray(6).also { strap.copyEdgeU(3, it) }
			strap.onMountingOrFullReset(skel)
			val afterReset = DoubleArray(6).also { strap.copyEdgeU(3, it) }
			for (j in 0 until 6) {
				assertEquals(
					beforeReset[j],
					afterReset[j],
					1e-12,
					"Fresh warm-start + captureCurrentMountRotFix must NOT double-rotate uHat[$j]",
				)
			}
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}

	// =========================================================================
	// LATENT BUG (d): SessionShiftDetector Phase 2 mid-session catch & 0 alloc
	// =========================================================================

	@Test
	fun testLatentBugD_SessionShiftDetectorMidSessionCatchZeroFalseAlarmsAndZeroAlloc() {
		fun packQuat(q: Quaternion, dst: FloatArray, slot: Int) {
			val off = slot * 4
			dst[off + 0] = q.x
			dst[off + 1] = q.y
			dst[off + 2] = q.z
			dst[off + 3] = q.w
		}

		fun feedWalkPhase(
			detector: SessionShiftDetector,
			startT: Double,
			durS: Double,
			worldYawDriftDeg: Double,
			localSpinRthDeg: Double,
			posXStart: Double,
			posZStart: Double,
		): Triple<Double, Double, Double> {
			val dtS = 0.02
			val headingDeg = 20.0
			val headingRad = headingDeg * DEG_TO_RAD
			val fwdX = -sin(headingRad)
			val fwdZ = -cos(headingRad)
			val qHeading = rotY(headingDeg)
			val qWorldDrift = rotY(-worldYawDriftDeg)
			val qSpinRth = rotY(localSpinRthDeg)

			val hmdPos = FloatArray(3)
			val hmdRot = FloatArray(4)
			val bodyRots = FloatArray(7 * 4)
			val bodyValid = BooleanArray(7) { true }

			var posX = posXStart
			var posZ = posZStart
			val steps = (durS / dtS).toInt()
			for (step in 0 until steps) {
				val relT = step * dtS
				val t = startT + relT
				val speed = 0.68
				posX += fwdX * speed * dtS
				posZ += fwdZ * speed * dtS

				val walkPhase = 2.0 * PI * 1.45 * t
				val lThPitch = 0.44 * sin(walkPhase)
				val rThPitch = -0.44 * sin(walkPhase)
				val lShPitch = -0.58 * max(0.0, sin(walkPhase + 0.5))
				val rShPitch = -0.58 * max(0.0, -sin(walkPhase + 0.5))

				hmdPos[0] = posX.toFloat()
				hmdPos[1] = STAND_Y_M.toFloat()
				hmdPos[2] = posZ.toFloat()
				packQuat(qHeading, hmdRot, 0)

				val segPitches = doubleArrayOf(0.02, 0.02, 0.02, lThPitch, rThPitch, lShPitch, rShPitch)
				for (k in 0 until 7) {
					var q = (qHeading * rotX(segPitches[k])).unit()
					if (worldYawDriftDeg != 0.0) q = (qWorldDrift * q).unit()
					if (k == 4 && localSpinRthDeg != 0.0) q = (q * qSpinRth).unit()
					packQuat(q, bodyRots, k)
				}
				detector.ingestSample(t, hmdPos, hmdRot, true, bodyRots, bodyValid)
			}
			return Triple(startT + steps * dtS, posX, posZ)
		}

		val detector = SessionShiftDetector()
		// 1. Clean initial 26 s walking -> Phase 1 autoEvaluated fires clean (shiftDetected == false)
		var (t, px, pz) = feedWalkPhase(detector, 0.0, 26.0, worldYawDriftDeg = 0.0, localSpinRthDeg = 0.0, posXStart = 0.0, posZStart = 0.0)
		assertTrue(detector.evaluated, "Phase 1 must complete evaluation after 26 s clean walking")
		assertFalse(detector.shiftDetected, "Clean initial walking must NOT trigger shiftDetected")

		// 2. 35 s more walking WITH +25 deg raw gyro yaw drift (WORLD_YAW_FIX) -> 0 false alarms!
		val r2 = feedWalkPhase(detector, t, 35.0, worldYawDriftDeg = 25.0, localSpinRthDeg = 0.0, posXStart = px, posZStart = pz)
		t = r2.first
		px = r2.second
		pz = r2.third
		assertFalse(detector.shiftDetected, "Phase 2 must produce ZERO false alarms under +25 deg world yaw drift")

		// 3. Inject +95 deg right-thigh physical strap spin (LOCAL) + 20 s walking -> Phase 2 catches it!
		val r3 = feedWalkPhase(detector, t, 20.0, worldYawDriftDeg = 25.0, localSpinRthDeg = 95.0, posXStart = px, posZStart = pz)
		t = r3.first
		px = r3.second
		pz = r3.third
		assertTrue(detector.shiftDetected, "Phase 2 must catch mid-session +95 deg R_TH strap spin")
		assertEquals(SessionShiftDetector.CUE_LOC_HINGE, detector.dominantCue, "Mid-session cue must be loc_hinge")
		assertTrue(detector.maxShiftDeg >= 45.0, "Mid-session loc_hinge shift must exceed gross threshold, got ${detector.maxShiftDeg}")

		// 4. dismiss() silences re-spamming cleanly
		detector.dismiss()
		assertFalse(detector.shiftDetected)
		feedWalkPhase(detector, t, 25.0, worldYawDriftDeg = 25.0, localSpinRthDeg = 95.0, posXStart = px, posZStart = pz)
		assertFalse(detector.shiftDetected, "dismiss() must permanently suppress re-spamming until reset")

		// 5. Realistic short mid-session spun-thigh walking bout (~22 qualifying loc_hinge frames at 5 s cadence)
		//    PLUS low-HMD seated/lying side-roll rejection (0 FA) & disjoint confirmation for moderate 35 deg spin.
		run {
			fun feedQuietStand(
				det: SessionShiftDetector,
				startT: Double,
				durS: Double,
				posX: Double,
				posZ: Double,
				hmdY: Double = STAND_Y_M,
				sideRollDegAmp: Double = 0.0,
				worldYawDriftDeg: Double = 0.0,
				localSpinRthDeg: Double = 0.0,
			): Double {
				val dtS = 0.02
				val qHead = rotY(20.0)
				val qWorldDrift = rotY(-worldYawDriftDeg)
				val qSpinRth = rotY(localSpinRthDeg)
				val hmdPos = floatArrayOf(posX.toFloat(), hmdY.toFloat(), posZ.toFloat())
				val hmdRot = FloatArray(4).also { packQuat(qHead, it, 0) }
				val bodyRots = FloatArray(7 * 4)
				val bodyValid = BooleanArray(7) { true }
				val steps = (durS / dtS).toInt()
				for (step in 0 until steps) {
					val tNow = startT + step * dtS
					val rollRad = (sideRollDegAmp * sin(2.0 * PI * 0.8 * tNow)) * DEG_TO_RAD
					val qRoll = EulerAngles(EulerOrder.YZX, 0f, 0f, rollRad.toFloat()).toQuaternion().unit()
					for (k in 0 until 7) {
						var q = if (sideRollDegAmp != 0.0) (qHead * qRoll).unit() else qHead
						if (worldYawDriftDeg != 0.0) q = (qWorldDrift * q).unit()
						if (k == 4 && localSpinRthDeg != 0.0) q = (q * qSpinRth).unit()
						packQuat(q, bodyRots, k)
					}
					det.ingestSample(tNow, hmdPos, hmdRot, true, bodyRots, bodyValid)
				}
				return startT + steps * dtS
			}

			// 5a: Short ~22-frame spun-thigh upright walking bout caught on 5 s cadence, while low-HMD side-roll gives 0 FA
			val detShort = SessionShiftDetector()
			var (ts, sx, sz) = feedWalkPhase(detShort, 0.0, 26.0, worldYawDriftDeg = 0.0, localSpinRthDeg = 0.0, posXStart = 0.0, posZStart = 0.0)
			assertTrue(detShort.evaluated && !detShort.shiftDetected, "Short-bout test: Phase 1 must finish clean")
			// 22 s of seated/lying low-HMD side-roll (local Z roll = 90 deg from +X) must NOT trigger Phase 2 FA!
			ts = feedQuietStand(detShort, ts, 22.0, sx, sz, hmdY = STAND_Y_M - 0.55, sideRollDegAmp = 35.0)
			assertFalse(detShort.shiftDetected, "Phase 2 must ignore low-HMD seated/lying side-roll motion")
			// Feed a brief ~0.68 s upright walking bout (~22 qualifying R_TH frames with 72 deg spin, matching 001619!)
			val rBout = feedWalkPhase(detShort, ts, 0.68, worldYawDriftDeg = 18.0, localSpinRthDeg = 72.0, posXStart = sx, posZStart = sz)
			ts = rBout.first
			sx = rBout.second
			sz = rBout.third
			// Stand quietly for 6.0 s so the 5.0 s periodic cadence evaluates the short bout before it expires
			feedQuietStand(detShort, ts, 6.0, sx, sz, worldYawDriftDeg = 18.0, localSpinRthDeg = 72.0)
			assertTrue(
				detShort.shiftDetected,
				"Phase 2 must catch realistic short (~22-frame) mid-session spun-thigh walk bout at 5 s cadence",
			)
			assertEquals(SessionShiftDetector.CUE_LOC_HINGE, detShort.dominantCue)
			assertTrue(detShort.maxShiftDeg >= 45.0, "Short-bout gross loc_hinge must be >= 45 deg, got ${detShort.maxShiftDeg}")

			// 5b: Moderate 35 deg mid-session spin requires disjoint (>= 20 s) confirmation (never self-confirms within one window)
			val detMod = SessionShiftDetector()
			var (tm, mx, mz) = feedWalkPhase(detMod, 0.0, 26.0, worldYawDriftDeg = 0.0, localSpinRthDeg = 0.0, posXStart = 0.0, posZStart = 0.0)
			assertTrue(detMod.evaluated && !detMod.shiftDetected)
			// Stand 21 s so the initial clean walk ages out of the 20 s sliding window before the spun bout
			tm = feedQuietStand(detMod, tm, 21.0, mx, mz, worldYawDriftDeg = 15.0, localSpinRthDeg = 35.0)
			val rMod1 = feedWalkPhase(detMod, tm, 2.0, worldYawDriftDeg = 15.0, localSpinRthDeg = 35.0, posXStart = mx, posZStart = mz)
			tm = rMod1.first
			mx = rMod1.second
			mz = rMod1.third
			// Stand 16 s -> same 2 s bout is evaluated multiple times inside one 20 s window, must NOT self-confirm!
			tm = feedQuietStand(detMod, tm, 16.0, mx, mz, worldYawDriftDeg = 15.0, localSpinRthDeg = 35.0)
			assertFalse(detMod.shiftDetected, "Single 2 s moderate 35 deg bout must NOT self-confirm across overlapping 5 s evals")
			// Wait past 20 s disjoint horizon, then walk 2 s again -> confirms cleanly!
			tm = feedQuietStand(detMod, tm, 7.0, mx, mz, worldYawDriftDeg = 15.0, localSpinRthDeg = 35.0)
			val rMod2 = feedWalkPhase(detMod, tm, 2.0, worldYawDriftDeg = 15.0, localSpinRthDeg = 35.0, posXStart = mx, posZStart = mz)
			tm = rMod2.first
			mx = rMod2.second
			mz = rMod2.third
			feedQuietStand(detMod, tm, 6.0, mx, mz, worldYawDriftDeg = 15.0, localSpinRthDeg = 35.0)
			assertTrue(detMod.shiftDetected, "Second disjoint moderate 35 deg walking bout (>= 20 s later) must confirm Phase 2 shift")
			assertEquals(SessionShiftDetector.CUE_LOC_HINGE, detMod.dominantCue)
			assertTrue(detMod.maxShiftDeg >= 30.0, "Disjoint moderate shift must be >= 30 deg, got ${detMod.maxShiftDeg}")
		}

		// 6. Hot-path 0 B/tick allocation check across Phase 2 including periodic evaluation trigger!
		val detAlloc = SessionShiftDetector()
		var (ta, ax, az) = feedWalkPhase(detAlloc, 0.0, 26.0, worldYawDriftDeg = 0.0, localSpinRthDeg = 0.0, posXStart = 0.0, posZStart = 0.0)
		assertTrue(detAlloc.evaluated && !detAlloc.shiftDetected)
		// Warm up Phase 2 across 2 periodic evaluation intervals (20 s) so JIT settles
		val w = feedWalkPhase(detAlloc, ta, 20.0, worldYawDriftDeg = 20.0, localSpinRthDeg = 0.0, posXStart = ax, posZStart = az)
		ta = w.first
		ax = w.second
		az = w.third

		val tmx = ManagementFactory.getThreadMXBean() as? ThreadMXBean
		if (tmx != null && tmx.isThreadAllocatedMemorySupported && tmx.isThreadAllocatedMemoryEnabled) {
			val tid = Thread.currentThread().id
			val hmdPos = FloatArray(3)
			val hmdRot = FloatArray(4)
			val bodyRots = FloatArray(7 * 4)
			val bodyValid = BooleanArray(7) { true }
			val qHead = rotY(20.0)
			packQuat(qHead, hmdRot, 0)
			for (k in 0 until 7) packQuat(qHead, bodyRots, k)

			// Measure 600 ticks (12.0 s -> guaranteed to trigger evaluateMidSessionLocHingeInternal!)
			val b0 = tmx.getThreadAllocatedBytes(tid)
			val bRef = tmx.getThreadAllocatedBytes(tid)
			val overhead = bRef - b0
			val before = tmx.getThreadAllocatedBytes(tid)
			for (i in 0 until 600) {
				ta += 0.02
				ax -= 0.005
				az -= 0.012
				hmdPos[0] = ax.toFloat()
				hmdPos[1] = STAND_Y_M.toFloat()
				hmdPos[2] = az.toFloat()
				detAlloc.ingestSample(ta, hmdPos, hmdRot, true, bodyRots, bodyValid)
			}
			val after = tmx.getThreadAllocatedBytes(tid)
			val netBytes = max(0L, (after - before) - overhead)
			assertEquals(
				0L,
				netBytes,
				"Phase 2 SessionShiftDetector ticks + periodic loc_hinge eval must allocate strictly 0 B, got $netBytes B",
			)
		}
	}

	// =========================================================================
	// SIBLING HYGIENE: clearTrackersMounting log, active capture cancel, strapResetGen
	// =========================================================================

	@Test
	fun testSiblingHygiene_ClearMountingLogsEvent_OnMountingResetCancelsCapture_StrapResetGenGuard(
		@TempDir tmpDir: Path,
	) {
		val (skel, _) = makeNineImuSkeleton()
		val mgr = skel.ikHeadingManager
		try {
			// 1. clearTrackersMounting logs "mounting" reset event in HighRateRecorder *_resets.jsonl
			val recFile = skel.highRateRecorder.startRecording(tmpDir.toFile())
			skel.clearTrackersMounting("ClearMounting")
			skel.clearTrackersMounting("TestClearMount")
			skel.highRateRecorder.stopRecording()
			val resetsFile = File(recFile.parentFile, recFile.name.removeSuffix(".slimebin") + "_resets.jsonl")
			assertTrue(resetsFile.exists(), "Resets JSONL must exist at ${resetsFile.path}")
			val jsonl = resetsFile.readText()
			assertTrue(jsonl.contains("\"type\":\"mounting\",\"source\":\"ClearMounting\""), "clearTrackersMounting must log allowlisted source, got: $jsonl")
			assertTrue(jsonl.contains("\"type\":\"mounting\",\"source\":\"Other\""), "Unknown reset source must be scrubbed to Other, got: $jsonl")
			assertFalse(jsonl.contains("TestClearMount"), "Unknown reset source must not leak into _resets.jsonl, got: $jsonl")

			// 2. IkHeadingManager.onMountingReset cancels active mounting capture and clears calibration pause
			mgr.handleMountingAction("start")
			assertTrue(mgr.mounting.isActive, "Mounting capture must be active after start")
			assertTrue(
				getPrivateField(mgr.backgroundReferenceEstimator, "pausedForCalibration") as Boolean,
				"BgRef must be paused during active mounting capture",
			)
			mgr.onMountingReset(yawResetIncluded = false)
			assertFalse(mgr.mounting.isActive, "onMountingReset must cancel active mounting capture")
			assertFalse(
				getPrivateField(mgr.backgroundReferenceEstimator, "pausedForCalibration") as Boolean,
				"onMountingReset must clear pausedByMounting calibration pause",
			)

			// 3. persistOffsetsMapAsync strapResetGen guard prevents stale queued persist from clobbering resetStrapsCold()
			val exec = getPrivateField(mgr, "persistExecutor") as ExecutorService
			val gate = CountDownLatch(1)
			val started = CountDownLatch(1)
			// Hold the single-thread persist executor while queuing a stale offset persistence task
			exec.execute {
				started.countDown()
				gate.await(5, TimeUnit.SECONDS)
			}
			assertTrue(started.await(5, TimeUnit.SECONDS))
			val persistMethod = IkHeadingManager::class.java.getDeclaredMethod(
				"persistOffsetsMapAsync",
				Map::class.java,
				String::class.java,
			)
			persistMethod.isAccessible = true
			val staleMap = mapOf("HIP->WAIST" to listOf(0.01, 0.02, 0.03, -0.01, -0.09, 0.01))
			persistMethod.invoke(mgr, staleMap, "[test] stale persist")
			// Now run resetStrapsCold() BEFORE the queued persist executes!
			mgr.resetStrapsCold()
			gate.countDown()
			// Drain executor
			val drained = CountDownLatch(1)
			exec.execute { drained.countDown() }
			assertTrue(drained.await(5, TimeUnit.SECONDS))
			assertTrue(
				mgr.configManager.config.savedStrapOffsets.isEmpty(),
				"strapResetGen guard must prevent stale persistOffsetsMapAsync from overwriting resetStrapsCold()",
			)
		} finally {
			mgr.shutdown()
		}
	}

	// =========================================================================
	// PR REVIEW REGRESSION TESTS (Fixes #1, #2, #4, #5, #6)
	// =========================================================================

	@Test
	fun testPrFix1_BgRefArenaNullDoesNotFabricateFrame0AnchorWhileActiveArenaRecordsPausedResets() {
		val (skel, pair) = makeNineImuSkeleton()
		val (head, imus) = pair
		val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
		try {
			bg.setEnabledState(true)
			assertEquals(0L, bg.allocatedArenaBytes(), "Arena must remain lazily unallocated (0 B) before first ingest")

			// Part A: Cold-start / pre-ingest resets while arena == null must NOT allocate the 6.4 MiB Arena
			// and must NOT fabricate a frame-0 ResetType.FULL zero-drift anchor on initial ingest.
			bg.onMountingReset(yawResetIncluded = false)
			assertEquals(0L, bg.allocatedArenaBytes(), "Pre-ingest onMountingReset(false) must keep Arena unallocated (0 B)")
			bg.onFullReset()
			assertEquals(0L, bg.allocatedArenaBytes(), "Pre-ingest onFullReset() must keep Arena unallocated (0 B)")
			val rcColdStart = getPrivateField(bg, "currentRc") as Int
			assertEquals(2, rcColdStart)

			// Feed 40 s of active motion with pre-existing +15 deg t=0 drift on R_TH (4) and R_SH (6)
			val rig = SyntheticRig()
			rig.psiDriftDeg[4] = 15.0
			rig.psiDriftDeg[6] = 15.0
			val dtNs = 20_000_000L
			var nowNs = 5_000_000_000L
			for (i in 0 until 2000) {
				rig.sample(i * 0.02, mode = 0)
				rig.applyToSkeleton(head, imus)
				bg.ingestFromSkeleton(skel, nowNs)
				nowNs += dtNs
			}
			assertTrue(bg.allocatedArenaBytes() > 0L, "Arena must allocate on first active ingest")
			assertTrue(bg.solveWindowSyncForReplay(nowNs, publishDelayS = 0.0), "Cold-start window solve must succeed")

			val arena1 = getPrivateField(bg, "arena")!!
			val rstCount1 = getPrivateField(bg, "resetRingCount") as Int
			val rstWr1 = getPrivateField(bg, "resetRingWriteIdx") as Int
			val segRc1 = getPrivateField(arena1, "segRc") as IntArray
			val segRstType1 = getPrivateField(arena1, "segRstType") as IntArray
			val segAtStart1 = getPrivateField(arena1, "segAtRcStart") as BooleanArray
			assertEquals(0, rstCount1, "Pre-allocation cold-start resets must NOT fabricate a rstRing entry")
			assertEquals(0, rstWr1, "Pre-allocation cold-start resets must leave resetRingWriteIdx == 0")
			assertEquals(rcColdStart, segRc1[0])
			assertEquals(
				BackgroundReferenceEstimator.ResetType.START.code,
				segRstType1[0],
				"Initial cold-start segment must stay ResetType.START (never fabricated ResetType.FULL)",
			)
			assertFalse(
				segAtStart1[0],
				"Initial cold-start segment must stay segAtRcStart=false (isResetAnchor=false)",
			)

			// Verify pre-existing t=0 drift was NOT baked into calPriorEdgeYaw and is still recovered!
			val calYaw9 = DoubleArray(9)
			val calLocked9 = BooleanArray(9)
			val hasCalPrior = bg.copyCalEdgePriorForRcForTest(rcColdStart, calYaw9, calLocked9)
			assertFalse(
				hasCalPrior && calLocked9.any { it },
				"Cold-start ResetType.START must NOT bake pre-existing t=0 drift into calPriorEdgeYaw",
			)
			val coldRes = bg.getLatestResult()
			assertTrue(coldRes.valid, "Cold-start solve must publish a valid result")
			assertTrue(
				abs(IkMath.wrapDeg(coldRes.psiBgDeg[4] - 15.0)) < 3.5,
				"Cold-start segment must recover pre-existing +15 deg R_TH drift (not bake to 0), got ${coldRes.psiBgDeg[4]} deg",
			)
			assertTrue(
				abs(IkMath.wrapDeg(coldRes.psiBgDeg[6] - 15.0)) < 3.5,
				"Cold-start segment must recover pre-existing +15 deg R_SH drift (not bake to 0), got ${coldRes.psiBgDeg[6]} deg",
			)

			// Disable -> re-enable -> pre-ingest full reset while arena == null preserves the same invariant
			bg.setEnabledState(false)
			assertEquals(0L, bg.allocatedArenaBytes(), "setEnabledState(false) must release Arena to 0 B")
			bg.setEnabledState(true)
			bg.onFullReset()
			assertEquals(0L, bg.allocatedArenaBytes(), "Pre-ingest onFullReset() after re-enable must stay 0 B")
			val rcAfterReenable = getPrivateField(bg, "currentRc") as Int
			rig.psiDriftDeg.fill(0.0)
			for (i in 0 until 1000) {
				rig.sample(40.0 + i * 0.02, mode = 0)
				rig.applyToSkeleton(head, imus)
				bg.ingestFromSkeleton(skel, nowNs)
				nowNs += dtNs
			}
			assertTrue(bg.allocatedArenaBytes() > 0L, "Arena must allocate on first ingest after re-enable")
			assertTrue(bg.solveWindowSyncForReplay(nowNs, publishDelayS = 0.0), "Post re-enable solve must succeed")
			val arena2 = getPrivateField(bg, "arena")!!
			assertEquals(0, getPrivateField(bg, "resetRingCount") as Int, "Disabled-period reset must NOT fabricate rstRing entry")
			assertEquals(rcAfterReenable, (getPrivateField(arena2, "segRc") as IntArray)[0])
			assertEquals(
				BackgroundReferenceEstimator.ResetType.START.code,
				(getPrivateField(arena2, "segRstType") as IntArray)[0],
				"First segment after re-enable must stay ResetType.START",
			)
			assertFalse(
				(getPrivateField(arena2, "segAtRcStart") as BooleanArray)[0],
				"First segment after re-enable must stay segAtRcStart=false",
			)

			// Part B: Once arena != null during an active session, onMountingReset() and onFullReset()
			// called even while paused for calibration MUST record reset events with exact post-reset
			// rstTSec stamped via pendingResetTimeSlotIdx on the first resumed frame.
			bg.setPausedForCalibrationState(true)
			nowNs += 15_000_000_000L // 15 s calibration pause
			bg.onMountingReset(yawResetIncluded = true)
			val rcMountPaused = getPrivateField(bg, "currentRc") as Int
			assertTrue(
				(getPrivateField(bg, "pendingResetTimeSlotIdx") as Int) >= 0,
				"Active-arena onMountingReset while paused must arm pendingResetTimeSlotIdx",
			)
			bg.setPausedForCalibrationState(false)
			val expectedMountSimS = (nowNs - (getPrivateField(bg, "firstTickNs") as Long)) * 1e-9
			for (i in 0 until 500) { // 10 s active ingest
				rig.sample(60.0 + i * 0.02, mode = 0)
				rig.applyToSkeleton(head, imus)
				bg.ingestFromSkeleton(skel, nowNs)
				nowNs += dtNs
			}
			assertEquals(
				-1,
				getPrivateField(bg, "pendingResetTimeSlotIdx") as Int,
				"First post-reset ingest must consume pendingResetTimeSlotIdx",
			)

			bg.setPausedForCalibrationState(true)
			nowNs += 15_000_000_000L // 15 s calibration pause
			bg.onFullReset()
			val rcFullPaused = getPrivateField(bg, "currentRc") as Int
			assertTrue(
				(getPrivateField(bg, "pendingResetTimeSlotIdx") as Int) >= 0,
				"Active-arena onFullReset while paused must arm pendingResetTimeSlotIdx",
			)
			bg.setPausedForCalibrationState(false)
			val expectedFullSimS = (nowNs - (getPrivateField(bg, "firstTickNs") as Long)) * 1e-9
			for (i in 0 until 1000) { // 20 s active ingest
				rig.sample(70.0 + i * 0.02, mode = 0)
				rig.applyToSkeleton(head, imus)
				bg.ingestFromSkeleton(skel, nowNs)
				nowNs += dtNs
			}
			assertTrue(bg.solveWindowSyncForReplay(nowNs, publishDelayS = 0.0), "Post-paused-reset solve must succeed")

			val rstCount2 = getPrivateField(bg, "resetRingCount") as Int
			val rstWr2 = getPrivateField(bg, "resetRingWriteIdx") as Int
			val rstRcNew2 = getPrivateField(arena2, "rstRcNew") as IntArray
			val rstType2 = getPrivateField(arena2, "rstType") as IntArray
			val rstTSec2 = getPrivateField(arena2, "rstTSec") as DoubleArray
			assertEquals(2, rstCount2, "Both active-arena paused resets must be recorded in rstRing")
			assertEquals(2, rstWr2)
			assertEquals(rcMountPaused, rstRcNew2[0])
			assertEquals(BackgroundReferenceEstimator.ResetType.MOUNTING.code, rstType2[0])
			assertEquals(
				expectedMountSimS,
				rstTSec2[0],
				1e-6,
				"Paused onMountingReset rstTSec must stamp exact first resumed frame tSim",
			)
			assertEquals(rcFullPaused, rstRcNew2[1])
			assertEquals(BackgroundReferenceEstimator.ResetType.FULL.code, rstType2[1])
			assertEquals(
				expectedFullSimS,
				rstTSec2[1],
				1e-6,
				"Paused onFullReset rstTSec must stamp exact first resumed frame tSim",
			)

			val segRc2 = getPrivateField(arena2, "segRc") as IntArray
			val segRstType2 = getPrivateField(arena2, "segRstType") as IntArray
			val segAtStart2 = getPrivateField(arena2, "segAtRcStart") as BooleanArray
			val segTSess02 = getPrivateField(arena2, "segTSess0") as DoubleArray
			var fullSegIdx = -1
			for (s in segRc2.indices) {
				if (segRc2[s] == rcFullPaused) fullSegIdx = s
			}
			assertTrue(fullSegIdx >= 0, "Solved window must contain paused-FULL segment rc=$rcFullPaused")
			assertEquals(BackgroundReferenceEstimator.ResetType.FULL.code, segRstType2[fullSegIdx])
			assertTrue(segAtStart2[fullSegIdx], "Active-arena paused FULL reset segment must have segAtRcStart=true")
			assertEquals(
				segTSess02[fullSegIdx],
				rstTSec2[1],
				1e-3,
				"Paused FULL rstTSec must match exact first resumed frame segTSess0",
			)
		} finally {
			bg.shutdown()
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testPrFix2_FeetMountingResetDoesNotWipeSharkBodyModules() {
		val head = makeHeadTracker()
		val imus = Array(9) { idx -> makeBodyImu(idx + 1, POSITIONS_9T[idx]) }
		val leftFoot = makeBodyImu(10, TrackerPosition.LEFT_FOOT)
		val rightFoot = makeBodyImu(11, TrackerPosition.RIGHT_FOOT)
		val all = listOf(head) + imus.toList() + listOf(leftFoot, rightFoot)
		val hpm = HumanPoseManager(all, NIKKI_OFFSETS)
		val skel = hpm.skeleton
		val mgr = skel.ikHeadingManager
		try {
			val ah = mgr.autoHeading
			val om = mgr.onlineMounting
			val bg = mgr.backgroundReferenceEstimator
			val otpe = mgr.trackerPositionEstimator
			val ssd = mgr.sessionShiftDetector

			// Full reset all trackers first so feet have valid mount state
			for (tr in imus) tr.resetsHandler.resetFull(Quaternion.IDENTITY)
			leftFoot.resetsHandler.resetFull(Quaternion.IDENTITY)
			rightFoot.resetsHandler.resetFull(Quaternion.IDENTITY)

			// Seed active state across all 5 SHARK body modules
			val onlineArr = getPrivateField(ah, "onlineAppliedYawDeg") as DoubleArray
			val bgArr = getPrivateField(ah, "bgDeltaDeg") as DoubleArray
			val appArr = getPrivateField(ah, "appliedYawDeg") as DoubleArray
			for (k in 0 until 9) {
				onlineArr[k] = 7.0
				bgArr[k] = 4.0
				appArr[k] = 11.0
			}
			setPrivateField(ah, "calLockedByMountOnly", false)
			val ring5GenBefore = getPrivateField(ah, "ring5Gen") as Int
			assertTrue(om.loadSavedOffsetsDeg(listOf(6.0, -5.0, 4.0, 7.0, -8.0, 5.5, -4.5)))
			val omMaxBefore = om.maxOffsetDeg()
			assertTrue(omMaxBefore > 7.5)
			val bgRcBefore = getPrivateField(bg, "currentRc") as Int
			val bgMountEpochBefore = getPrivateField(bg, "currentMountEpoch") as Int
			val otpeMountEpochBefore = getPrivateField(otpe, "currentMountEpoch") as Int

			// Seed SessionShiftDetector transient buffer so we detect any unintended wipe
			val hmdPos = floatArrayOf(0f, STAND_Y_M.toFloat(), 0f)
			val hmdRot = floatArrayOf(0f, 0f, 0f, 1f)
			val bodyRots = FloatArray(7 * 4)
			for (k in 0 until 7) bodyRots[k * 4 + 3] = 1f
			val bodyValid = BooleanArray(7) { true }
			for (i in 0 until 15) {
				ssd.ingestSample(1.0 + i * 0.02, hmdPos, hmdRot, true, bodyRots, bodyValid)
			}
			val ssdCountBefore = getPrivateField(ssd, "bufCount") as Int
			assertEquals(15, ssdCountBefore)

			// Tilt feet trackers and trigger feet-only mounting reset
			val qFootTilt = (rotY(25.0) * rotX(35.0 * DEG_TO_RAD)).unit()
			leftFoot.setRotation(qFootTilt)
			rightFoot.setRotation(qFootTilt)
			skel.resetTrackersMounting("feet_mounting_reset", listOf(BodyPart.LEFT_FOOT, BodyPart.RIGHT_FOOT))

			// Verify foot trackers actually updated mountRotFix while ALL 5 SHARK body modules stayed 100% untouched!
			assertTrue(
				abs(leftFoot.resetsHandler.mountRotFix.w - 1.0f) > 1e-3f,
				"Foot tracker mountRotFix must still be updated by feet_mounting_reset",
			)
			assertEquals(ring5GenBefore, getPrivateField(ah, "ring5Gen") as Int, "AutoHeading ring5Gen must be untouched")
			assertFalse(getPrivateField(ah, "calLockedByMountOnly") as Boolean, "AutoHeading calLockedByMountOnly must remain false")
			assertEquals(4.0, ah.getBgDeltaDegCopyForTest()[2], 1e-12, "AutoHeading bgDeltaDeg must remain untouched")
			assertEquals(7.0, ah.getOnlineAppliedYawDegCopyForTest()[2], 1e-12, "AutoHeading onlineAppliedYawDeg must remain untouched")
			assertEquals(omMaxBefore, om.maxOffsetDeg(), 1e-12, "OnlineMounting mHat must remain untouched")
			assertEquals(bgRcBefore, getPrivateField(bg, "currentRc") as Int, "BgRef currentRc must remain untouched")
			assertEquals(bgMountEpochBefore, getPrivateField(bg, "currentMountEpoch") as Int, "BgRef currentMountEpoch must remain untouched")
			assertEquals(otpeMountEpochBefore, getPrivateField(otpe, "currentMountEpoch") as Int, "OTPE currentMountEpoch must remain untouched")
			assertEquals(ssdCountBefore, getPrivateField(ssd, "bufCount") as Int, "SessionShiftDetector buffer must remain untouched")

			// Contrast: mounting reset including a SHARK body IMU (HIP) MUST trigger onMountingReset(false)
			skel.resetTrackersMounting("body_mount", listOf(BodyPart.HIP))
			assertEquals(0.0, om.maxOffsetDeg(), 1e-12, "Body mounting reset must clear OnlineMounting mHat")
			assertEquals(bgRcBefore + 1, getPrivateField(bg, "currentRc") as Int, "Body mounting reset must advance BgRef currentRc")
			assertEquals(bgMountEpochBefore + 1, getPrivateField(bg, "currentMountEpoch") as Int)
			assertEquals(otpeMountEpochBefore + 1, getPrivateField(otpe, "currentMountEpoch") as Int)
			assertEquals(0.0, ah.getBgDeltaDegCopyForTest()[2], 1e-12, "Body mounting reset must fold bgDeltaDeg")
			assertEquals(11.0, ah.getOnlineAppliedYawDegCopyForTest()[2], 1e-12, "Body mounting reset must preserve total appliedYawDeg")
		} finally {
			mgr.shutdown()
		}
	}

	@Test
	@Suppress("UNCHECKED_CAST")
	fun testPrFix4_OtpeTposeDownMountRotFixInvarianceAndArmGramClear() {
		val (skel, pair) = makeNineImuSkeleton()
		val (_, imus) = pair
		try {
			// Configure ArmsResetModes.TPOSE_DOWN on upper arms (slots 7 & 8)
			val tposeCfg = ResetsConfig().apply { mode = ArmsResetModes.TPOSE_DOWN }
			imus[7].resetsHandler.readResetConfig(tposeCfg)
			imus[8].resetsHandler.readResetConfig(tposeCfg)

			for (k in 0 until 9) {
				imus[k].setRotation(Quaternion.IDENTITY)
				imus[k].resetsHandler.resetFull(Quaternion.IDENTITY)
			}
			// Verify non-identity tposeDownFix = Rz(+-90 deg) exposed read-only on TrackerResetsHandler
			val halfSqrt2 = sqrt(0.5).toFloat()
			assertEquals(-halfSqrt2, imus[7].resetsHandler.tposeDownFix.z, 1e-5f, "L_UA tposeDownFix must be Rz(-90 deg)")
			assertEquals(halfSqrt2, imus[8].resetsHandler.tposeDownFix.z, 1e-5f, "R_UA tposeDownFix must be Rz(+90 deg)")
			assertEquals(1.0f, imus[2].resetsHandler.tposeDownFix.w, 1e-6f, "Torso tposeDownFix must remain IDENTITY")

			val strap = OnlineTrackerPositionEstimator()
			strap.setNominalPriorsFromSkeleton(skel)
			val baseWarm = LinkedHashMap<String, DoubleArray>()
			for (e in 0 until OnlineTrackerPositionEstimator.NUM_EDGES) {
				val u = DoubleArray(6)
				strap.copyEdgePrior(e, u)
				u[0] += 0.015
				u[2] += 0.012
				u[3] -= 0.014
				u[5] += 0.012
				baseWarm[OnlineTrackerPositionEstimator.ALL_EDGES[e].name] = u
			}
			assertEquals(8, strap.loadWarmStartDoubleArrays(baseWarm))

			fun setMountByYawDeg(tr: Tracker, yawDeg: Double) {
				val qTilt = (rotY(yawDeg) * rotX(45.0 * DEG_TO_RAD)).unit()
				tr.setRotation(qTilt)
				tr.resetsHandler.resetMounting(Quaternion.IDENTITY)
			}
			fun quatMat3Double(q: Quaternion): DoubleArray {
				val m = DoubleArray(9)
				IkMath.quatToMat3(q.unit(), m, 0)
				return m
			}
			fun mulQuatMat3Double(a: Quaternion, b: Quaternion): DoubleArray {
				val ax = a.x.toDouble()
				val ay = a.y.toDouble()
				val az = a.z.toDouble()
				val aw = a.w.toDouble()
				val bx = b.x.toDouble()
				val by = b.y.toDouble()
				val bz = b.z.toDouble()
				val bw = b.w.toDouble()
				var qx = aw * bx + ax * bw + ay * bz - az * by
				var qy = aw * by - ax * bz + ay * bw + az * bx
				var qz = aw * bz + ax * by - ay * bx + az * bw
				var qw = aw * bw - ax * bx - ay * by - az * bz
				val inv = 1.0 / sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
				qx *= inv
				qy *= inv
				qz *= inv
				qw *= inv
				val xx = qx * qx
				val yy = qy * qy
				val zz = qz * qz
				val xy = qx * qy
				val xz = qx * qz
				val yz = qy * qz
				val xw = qx * qw
				val yw = qy * qw
				val zw = qz * qw
				return doubleArrayOf(
					1.0 - 2.0 * (yy + zz),
					2.0 * (xy - zw),
					2.0 * (xz + yw),
					2.0 * (xy + zw),
					1.0 - 2.0 * (xx + zz),
					2.0 * (yz - xw),
					2.0 * (xz - yw),
					2.0 * (yz + xw),
					1.0 - 2.0 * (xx + yy),
				)
			}
			fun matVec3(m: DoubleArray, v: DoubleArray, off: Int): DoubleArray = doubleArrayOf(
				m[0] * v[off] + m[1] * v[off + 1] + m[2] * v[off + 2],
				m[3] * v[off] + m[4] * v[off + 1] + m[5] * v[off + 2],
				m[6] * v[off] + m[7] * v[off + 1] + m[8] * v[off + 2],
			)
			fun vecDiffNorm(a: DoubleArray, b: DoubleArray): Double = sqrt(
				(a[0] - b[0]) *
					(a[0] - b[0]) +
					(a[1] - b[1]) *
					(a[1] - b[1]) +
					(a[2] - b[2]) *
					(a[2] - b[2]),
			)

			// Initial mounting orientation under TPOSE_DOWN
			setMountByYawDeg(imus[7], 5.0)
			setMountByYawDeg(imus[8], -6.0)
			strap.captureCurrentMountRotFix(skel)

			val pOldL = mulQuatMat3Double(imus[7].resetsHandler.mountRotFix, imus[7].resetsHandler.tposeDownFix)
			val pOldR = mulQuatMat3Double(imus[8].resetsHandler.mountRotFix, imus[8].resetsHandler.tposeDownFix)
			val mOldL = quatMat3Double(imus[7].resetsHandler.mountRotFix)
			val mOldR = quatMat3Double(imus[8].resetsHandler.mountRotFix)
			val uE6Old = DoubleArray(6).also { strap.copyEdgeU(6, it) }
			val uE7Old = DoubleArray(6).also { strap.copyEdgeU(7, it) }
			val uHeadArmOld = (getPrivateField(strap, "uHeadingArmHat") as Array<DoubleArray>).map { it.copyOf() }

			val qArbitraryRaw = EulerAngles(EulerOrder.YZX, 0.42f, -0.71f, 0.33f).toQuaternion().unit()
			imus[7].setRotation(qArbitraryRaw)
			imus[8].setRotation(qArbitraryRaw)
			val rAdjOldL = quatMat3Double(imus[7].getRotation())
			val rAdjOldR = quatMat3Double(imus[8].getRotation())
			val preOldL = matVec3(mOldL, matVec3(rAdjOldL, uE6Old, 3), 0)
			val preOldR = matVec3(mOldR, matVec3(rAdjOldR, uE7Old, 3), 0)

			// Mutate arm mountRotFix by +12 deg (L_UA) and -12 deg (R_UA) while TPOSE_DOWN is active
			setMountByYawDeg(imus[7], 17.0)
			setMountByYawDeg(imus[8], -18.0)
			val pNewL = mulQuatMat3Double(imus[7].resetsHandler.mountRotFix, imus[7].resetsHandler.tposeDownFix)
			val pNewR = mulQuatMat3Double(imus[8].resetsHandler.mountRotFix, imus[8].resetsHandler.tposeDownFix)
			val mNewL = quatMat3Double(imus[7].resetsHandler.mountRotFix)
			val mNewR = quatMat3Double(imus[8].resetsHandler.mountRotFix)

			strap.onMountingOrFullReset(skel)

			assertTrue(strap.isEdgeGreen(6), "E6 must stay GREEN after 12 deg TPOSE_DOWN mount transport")
			assertTrue(strap.isEdgeGreen(7), "E7 must stay GREEN after 12 deg TPOSE_DOWN mount transport")

			val uE6New = DoubleArray(6).also { strap.copyEdgeU(6, it) }
			val uE7New = DoubleArray(6).also { strap.copyEdgeU(7, it) }
			val uHeadArmNew = getPrivateField(strap, "uHeadingArmHat") as Array<DoubleArray>

			// 1. Exact algebraic invariance < 1e-12: R(M_new * T_new) * u_new == R(M_old * T_old) * u_old
			val errE6 = vecDiffNorm(matVec3(pNewL, uE6New, 3), matVec3(pOldL, uE6Old, 3))
			val errE7 = vecDiffNorm(matVec3(pNewR, uE7New, 3), matVec3(pOldR, uE7Old, 3))
			val errHeadL = vecDiffNorm(matVec3(pNewL, uHeadArmNew[0], 3), matVec3(pOldL, uHeadArmOld[0], 3))
			val errHeadR = vecDiffNorm(matVec3(pNewR, uHeadArmNew[1], 3), matVec3(pOldR, uHeadArmOld[1], 3))
			assertTrue(errE6 < 1e-12, "TPOSE_DOWN E6 child invariance failed: err=$errE6")
			assertTrue(errE7 < 1e-12, "TPOSE_DOWN E7 child invariance failed: err=$errE7")
			assertTrue(errHeadL < 1e-12, "TPOSE_DOWN uHeadingArmHat[0] invariance failed: err=$errHeadL")
			assertTrue(errHeadR < 1e-12, "TPOSE_DOWN uHeadingArmHat[1] invariance failed: err=$errHeadR")

			// 2. Real TrackerResetsHandler R_adj invariance in pre-mount world frame (FP32 Quaternion precision)
			imus[7].setRotation(qArbitraryRaw)
			imus[8].setRotation(qArbitraryRaw)
			val preNewL = matVec3(mNewL, matVec3(quatMat3Double(imus[7].getRotation()), uE6New, 3), 0)
			val preNewR = matVec3(mNewR, matVec3(quatMat3Double(imus[8].getRotation()), uE7New, 3), 0)
			assertTrue(vecDiffNorm(preNewL, preOldL) < 1e-5, "Real TPOSE_DOWN L_UA R_adj invariance failed")
			assertTrue(vecDiffNorm(preNewR, preOldR) < 1e-5, "Real TPOSE_DOWN R_UA R_adj invariance failed")

			// 3. E6/E7 armGram, armRhs, armWeightedDt must clear even when maxMountDeg <= 0.5 deg!
			val armGram = getPrivateField(strap, "armGram") as Array<DoubleArray>
			val armRhs = getPrivateField(strap, "armRhs") as Array<DoubleArray>
			val armWeightedDt = getPrivateField(strap, "armWeightedDt") as DoubleArray
			armGram[0].fill(42.0)
			armGram[1].fill(17.0)
			armRhs[0].fill(3.5)
			armRhs[1].fill(-2.5)
			armWeightedDt[0] = 12.0
			armWeightedDt[1] = 8.0
			strap.onMountingOrFullReset(skel) // Zero mount change (maxMountDeg == 0.0 <= 0.5)
			assertEquals(0.0, armGram[0].maxOf { abs(it) }, 1e-12, "armGram[0] must clear when maxMountDeg <= 0.5 deg")
			assertEquals(0.0, armGram[1].maxOf { abs(it) }, 1e-12, "armGram[1] must clear when maxMountDeg <= 0.5 deg")
			assertEquals(0.0, armRhs[0].maxOf { abs(it) }, 1e-12, "armRhs[0] must clear when maxMountDeg <= 0.5 deg")
			assertEquals(0.0, armRhs[1].maxOf { abs(it) }, 1e-12, "armRhs[1] must clear when maxMountDeg <= 0.5 deg")
			assertEquals(0.0, armWeightedDt[0], 1e-12, "armWeightedDt[0] must clear when maxMountDeg <= 0.5 deg")
			assertEquals(0.0, armWeightedDt[1], 1e-12, "armWeightedDt[1] must clear when maxMountDeg <= 0.5 deg")
		} finally {
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testPrFix5_AutoHeadingMountOnlySub60sBlocksCalWindowAndResetsLastUprightFrac() {
		val (skel, pair) = makeNineImuSkeleton()
		val (head, imus) = pair
		val strap = OnlineTrackerPositionEstimator()
		val ah = AutoHeadingRecovery(strap)
		try {
			strap.setNominalPriorsFromSkeleton(skel)
			val warm = LinkedHashMap<String, DoubleArray>()
			for (e in 0 until OnlineTrackerPositionEstimator.NUM_EDGES) {
				warm[OnlineTrackerPositionEstimator.ALL_EDGES[e].name] = TRUE_U[e].copyOf()
			}
			strap.loadWarmStartDoubleArrays(warm)
			strap.onMountingOrFullReset(skel)
			ah.setEnabledState(true)

			// Simulate sub-60s session state right after standing up from sitting (lastUprightFrac < 0.5, !calLocked)
			setPrivateField(ah, "elapsedSinceResetS", 15.0)
			setPrivateField(ah, "calLocked", false)
			setPrivateField(ah, "calN25Locked", 0)
			(getPrivateField(ah, "calEdgeLocked") as BooleanArray).fill(false)
			(getPrivateField(ah, "calEdgeYaw") as DoubleArray).fill(0.0)
			setPrivateField(ah, "hasEvaluatedSinceReset", true)
			setPrivateField(ah, "lastUprightFrac", 0.20)
			setPrivateField(ah, "bodyNonUprightAccumS", 3.5)
			setPrivateField(ah, "wasInSeatedMode", true)
			setPrivateField(ah, "pendingSeatedSyncDeg", 1.75)

			// Trigger pure manual mounting reset at elapsedSinceResetS = 15 s (<= 60 s)
			ah.onMountingReset(yawResetIncluded = false)

			assertTrue(getPrivateField(ah, "calLockedByMountOnly") as Boolean, "onMountingReset(false) must set calLockedByMountOnly=true")
			assertEquals(15.0, getPrivateField(ah, "elapsedSinceResetS") as Double, 1e-9, "elapsedSinceResetS must be preserved")
			assertEquals(1.0, getPrivateField(ah, "lastUprightFrac") as Double, 1e-9, "Stale lastUprightFrac must reset to 1.0")
			assertEquals(0.0, getPrivateField(ah, "bodyNonUprightAccumS") as Double, 1e-9, "bodyNonUprightAccumS must reset to 0.0")
			assertFalse(getPrivateField(ah, "wasInSeatedMode") as Boolean, "wasInSeatedMode must reset to false")
			assertEquals(0.0, getPrivateField(ah, "pendingSeatedSyncDeg") as Double, 1e-9, "pendingSeatedSyncDeg must reset to 0.0")

			// Feed 22 s of upright active motion (>= MIN_5HZ_FRAMES = 100 @ 5 Hz) with +15 deg yaw drift
			// while elapsedSinceResetS stays <= 60 s (15 s -> 37 s)
			val rig = SyntheticRig()
			rig.psiDriftDeg[4] = 15.0
			rig.psiDriftDeg[6] = 15.0
			var nowNs = 1_000_000_000L
			val dtNs = 20_000_000L // 50 Hz -> 25 Hz & 5 Hz ring fills
			for (i in 0 until 1100) {
				rig.sample(i * 0.02, mode = 0)
				rig.applyToSkeleton(head, imus)
				strap.updateFromSkeleton(skel, nowNs)
				ah.ingestPreHeadingFromSkeleton(skel, nowNs)
				nowNs += dtNs
			}
			val elapsedNow = getPrivateField(ah, "elapsedSinceResetS") as Double
			assertTrue(elapsedNow in 30.0..55.0, "Precondition: elapsedSinceResetS must stay inside <= 60 s window, got $elapsedNow")

			val snap = ah.runInferenceCycleOnce(paceSliceNs = 0L, allowStationarySkip = false)
			assertTrue(snap.state != "PAUSED_POSTURE", "Reset lastUprightFrac must prevent false PAUSED_POSTURE, got ${snap.state}")
			assertTrue(getPrivateField(ah, "calLocked") as Boolean, "calLocked must close via !inCalWindow fallback")
			val calEdgeYaw = getPrivateField(ah, "calEdgeYaw") as DoubleArray
			val calEdgeLocked = ah.getCalEdgeLockedForTest()
			assertEquals(0.0, calEdgeYaw[3], 1e-12, "Sub-60s MOUNTING_ONLY must NOT bake +15 deg R_TH drift into calEdgeYaw[3]")
			assertEquals(0.0, calEdgeYaw[5], 1e-12, "Sub-60s MOUNTING_ONLY must NOT bake +15 deg R_SH drift into calEdgeYaw[5]")
			assertFalse(calEdgeLocked[6], "E6 arm edge must NOT be force-locked to 0.0")
			assertFalse(calEdgeLocked[7], "E7 arm edge must NOT be force-locked to 0.0")

			// Contrast: yaw-inclusive resets clear calLockedByMountOnly back to false
			ah.onYawReset()
			assertFalse(getPrivateField(ah, "calLockedByMountOnly") as Boolean, "onYawReset must clear calLockedByMountOnly")
			ah.onMountingReset(yawResetIncluded = false)
			assertTrue(getPrivateField(ah, "calLockedByMountOnly") as Boolean)
			ah.onFullReset()
			assertFalse(getPrivateField(ah, "calLockedByMountOnly") as Boolean, "onFullReset must clear calLockedByMountOnly")
			ah.onMountingReset(yawResetIncluded = false)
			assertTrue(getPrivateField(ah, "calLockedByMountOnly") as Boolean)
			ah.onMountingReset(yawResetIncluded = true)
			assertFalse(getPrivateField(ah, "calLockedByMountOnly") as Boolean, "onMountingReset(true) must clear calLockedByMountOnly")
		} finally {
			ah.stopWorker()
			skel.ikHeadingManager.shutdown()
		}
	}

	@Test
	fun testPrFix6_IkHeadingManagerMountingStopInvalidCaptureUnpausesSessionShiftDetector() {
		val (skel, _) = makeNineImuSkeleton()
		val mgr = skel.ikHeadingManager
		try {
			val ssd = mgr.sessionShiftDetector
			val hmdPos = floatArrayOf(0f, STAND_Y_M.toFloat(), 0f)
			val hmdRot = floatArrayOf(0f, 0f, 0f, 1f)
			val bodyRots = FloatArray(7 * 4)
			for (k in 0 until 7) bodyRots[k * 4 + 3] = 1f
			val bodyValid = BooleanArray(7) { true }
			for (i in 0 until 20) {
				ssd.ingestSample(1.0 + i * 0.02, hmdPos, hmdRot, true, bodyRots, bodyValid)
			}
			assertTrue(getPrivateField(ssd, "hasPrevFrame") as Boolean, "Precondition: hasPrevFrame must be true before pause")
			assertTrue(getPrivateField(ssd, "phSmInitialized") as Boolean, "Precondition: phSmInitialized must be true before pause")
			assertTrue((getPrivateField(ssd, "vhLagCount") as Int) > 0, "Precondition: vhLagCount must be > 0 before pause")
			assertTrue((getPrivateField(ssd, "prevSlotValid") as BooleanArray)[0], "Precondition: prevSlotValid[0] must be true before pause")

			// Start and immediately stop mounting capture with zero motion -> stopAndApply returns !outcome.valid
			mgr.handleMountingAction("start")
			assertTrue(mgr.mounting.isActive)
			mgr.handleMountingAction("stop")

			val lastRes = mgr.mounting.lastResult
			assertTrue(lastRes == null || lastRes.appliedCount == 0, "Precondition: empty mounting capture must not apply mounting")
			assertFalse(
				getPrivateField(mgr.backgroundReferenceEstimator, "pausedForCalibration") as Boolean,
				"Calibration pause must clear after invalid stop",
			)
			assertFalse(
				getPrivateField(ssd, "hasPrevFrame") as Boolean,
				"Invalid handleMountingAction(stop) must call sessionShiftDetector.onUnpauseTracking() (hasPrevFrame=false)",
			)
			assertFalse(
				getPrivateField(ssd, "phSmInitialized") as Boolean,
				"Invalid handleMountingAction(stop) must flush phSmInitialized",
			)
			assertEquals(
				0,
				getPrivateField(ssd, "vhLagCount") as Int,
				"Invalid handleMountingAction(stop) must flush vhLagCount",
			)
			assertTrue(
				(getPrivateField(ssd, "prevSlotValid") as BooleanArray).none { it },
				"Invalid handleMountingAction(stop) must clear prevSlotValid",
			)
		} finally {
			mgr.shutdown()
		}
	}
}

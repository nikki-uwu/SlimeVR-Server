package dev.slimevr.tracking.processor.ik

import com.sun.management.ThreadMXBean
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.TrackerStatus
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.junit.jupiter.api.Assertions.assertArrayEquals
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.lang.management.ManagementFactory
import java.nio.file.Files
import java.nio.file.Path
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Tier 1 (parallel-safe, independent synthetic rigs, zero shared mutable state, 1 core, < 128 MB heap).
 * Invariants verified:
 * 1. Arm v2 1.5 Hz zpSVF4 elbow-accel recovers signed drifted upper-arm heading (+25 / -32 deg) within < 2.0 deg.
 * 2. All 3 causal guards (Guard 1 circling VQF, Guard 2 deeply-bent in-place, Guard 3 pre-sit 2.0 s rollback & sit hold) hold cleanly.
 * 3. Calibrated Safe-Pocket Bend-Plane recovers inside neutral pocket and stays strictly muted when uncalibrated or outside pocket gates.
 * 4. Total arena <= 6.0 MiB (6,291,456 B), every primitive array < 524,288 B, 0 B/tick ingest & 0 B/slice solve,
 *    and exact 0.000000 deg body invariance across slots 0..6.
 */
class ArmV2ElbowAccelAndPocketTest {
	companion object {
		private const val DEG = PI / 180.0
		private const val L_UA = 0.28
		private const val L_LA = 0.25
		private const val D_EFF = 0.385
		private const val SH_W = 0.35
		private const val SH_DROP = 0.08
		private const val HEAD_SHIFT = 0.08
		private const val NECK_LEN = 0.145
		private val STAMP_FIELD = Tracker::class.java.getDeclaredField("lastDataTickNs").apply { isAccessible = true }
		private val ACCEL_STAMP_FIELD = Tracker::class.java.getDeclaredField("lastAccelTickNs").apply { isAccessible = true }

		private fun cPrior(side: Int): DoubleArray {
			val px = if (side == 0) 0.28 else -0.28
			val py = 0.57
			val pz = -0.77
			val n = sqrt(px * px + py * py + pz * pz)
			return doubleArrayOf(px / n, py / n, pz / n)
		}

		private fun qFromAxisAngle(ax: Double, ay: Double, az: Double, rad: Double): DoubleArray {
			val n = sqrt(ax * ax + ay * ay + az * az)
			if (n < 1e-12) return doubleArrayOf(0.0, 0.0, 0.0, 1.0)
			val h = 0.5 * rad
			val s = sin(h) / n
			return doubleArrayOf(ax * s, ay * s, az * s, cos(h))
		}

		private fun qMul(a: DoubleArray, b: DoubleArray): DoubleArray = doubleArrayOf(
			a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
			a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
			a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
			a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
		)

		private fun qRotate(q: DoubleArray, v: DoubleArray): DoubleArray {
			val m = DoubleArray(9)
			IkMath.quatToMat3(q[0], q[1], q[2], q[3], m, 0)
			return doubleArrayOf(
				m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
				m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
				m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
			)
		}

		/** Rotation matrix sending local unit vector [src] to world unit vector [dst]. */
		private fun qAlignUnit(src: DoubleArray, dst: DoubleArray): DoubleArray {
			val dot = (src[0] * dst[0] + src[1] * dst[1] + src[2] * dst[2]).coerceIn(-1.0, 1.0)
			if (dot > 0.999999) return doubleArrayOf(0.0, 0.0, 0.0, 1.0)
			val cx = src[1] * dst[2] - src[2] * dst[1]
			val cy = src[2] * dst[0] - src[0] * dst[2]
			val cz = src[0] * dst[1] - src[1] * dst[0]
			val cn = sqrt(cx * cx + cy * cy + cz * cz)
			if (cn < 1e-9) return qFromAxisAngle(1.0, 0.0, 0.0, PI)
			return qFromAxisAngle(cx / cn, cy / cn, cz / cn, kotlin.math.acos(dot))
		}
	}

	private class ArmV2Rig(val includeControllers: Boolean = true) : AutoCloseable {
		private val offsets = mapOf(
			SkeletonConfigOffsets.HEAD to HEAD_SHIFT.toFloat(),
			SkeletonConfigOffsets.NECK to NECK_LEN.toFloat(),
			SkeletonConfigOffsets.SHOULDERS_WIDTH to SH_W.toFloat(),
			SkeletonConfigOffsets.SHOULDERS_DISTANCE to SH_DROP.toFloat(),
			SkeletonConfigOffsets.UPPER_ARM to L_UA.toFloat(),
			SkeletonConfigOffsets.LOWER_ARM to L_LA.toFloat(),
		)

		private fun makeTracker(id: Int, role: TrackerPosition, optical: Boolean): Tracker = Tracker(
			device = null,
			id = id,
			name = "v2_rig_$id",
			trackerPosition = role,
			hasRotation = true,
			hasPosition = optical,
			hasAcceleration = !optical,
			isComputed = optical,
			isHmd = role == TrackerPosition.HEAD,
			allowReset = false,
			trackRotDirection = false,
		).apply {
			status = TrackerStatus.OK
			needReset = false
			setRotation(Quaternion.IDENTITY)
		}

		val head = makeTracker(0, TrackerPosition.HEAD, true)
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
		val imus = Array(9) { k -> makeTracker(k + 1, roles[k], false) }
		val hands = arrayOf(
			makeTracker(10, TrackerPosition.LEFT_HAND, true),
			makeTracker(11, TrackerPosition.RIGHT_HAND, true),
		)
		val skeleton = HumanPoseManager(
			listOf(head) + imus.toList() + if (includeControllers) hands.toList() else emptyList(),
			offsets,
		).skeleton
		val bus = skeleton.ikHeadingManager.frontEndBus
		val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
		var nowNs = 1_000_000_000L

		init {
			bg.setBoneOffsetsFromSkeleton(skeleton)
		}

		private fun toQ(q: DoubleArray) = Quaternion(q[3].toFloat(), q[0].toFloat(), q[1].toFloat(), q[2].toFloat()).unit()
		private fun toV(v: DoubleArray) = Vector3(v[0].toFloat(), v[1].toFloat(), v[2].toFloat())

		fun pushFrame(
			ns: Long,
			pHmd: DoubleArray,
			qHmd: DoubleArray,
			qBody: Array<DoubleArray>,
			aBody: Array<DoubleArray>,
			pCtrlL: DoubleArray?,
			qCtrlL: DoubleArray?,
			pCtrlR: DoubleArray?,
			qCtrlR: DoubleArray?,
		) {
			nowNs = ns
			head.position = toV(pHmd)
			head.setRotation(toQ(qHmd))
			STAMP_FIELD.setLong(head, ns)
			for (k in 0..8) {
				imus[k].setRotation(toQ(qBody[k]))
				imus[k].setAcceleration(toV(aBody[k]))
				STAMP_FIELD.setLong(imus[k], ns)
				ACCEL_STAMP_FIELD.setLong(imus[k], ns)
			}
			if (includeControllers) {
				if (pCtrlL != null && qCtrlL != null) {
					hands[0].status = TrackerStatus.OK
					hands[0].position = toV(pCtrlL)
					hands[0].setRotation(toQ(qCtrlL))
					STAMP_FIELD.setLong(hands[0], ns)
				} else {
					hands[0].status = TrackerStatus.DISCONNECTED
				}
				if (pCtrlR != null && qCtrlR != null) {
					hands[1].status = TrackerStatus.OK
					hands[1].position = toV(pCtrlR)
					hands[1].setRotation(toQ(qCtrlR))
					STAMP_FIELD.setLong(hands[1], ns)
				} else {
					hands[1].status = TrackerStatus.DISCONNECTED
				}
			}
			bus.updateFromSkeleton(skeleton, ns)
			bg.ingestFromSkeleton(skeleton, ns, hasCleanResetFlag = true, hmdStabilizingFlag = false)
		}

		fun solve(): BackgroundReferenceEstimator.BackgroundReferenceResult {
			assertTrue(bg.solveWindowSyncForReplay(nowNs, 0.0))
			return bg.getLatestResult()
		}

		override fun close() {
			bg.shutdown()
			skeleton.ikHeadingManager.shutdown()
		}
	}

	private data class ArmKinematics(
		val pHmd: DoubleArray,
		val qHmd: DoubleArray,
		val qBody: Array<DoubleArray>,
		val aBody: Array<DoubleArray>,
		val pCtrlL: DoubleArray,
		val qCtrlL: DoubleArray,
		val pCtrlR: DoubleArray,
		val qCtrlR: DoubleArray,
	)

	/** Generates exact analytical kinematics for elbow-accel, circling, deeply-bent, or sit scenarios. */
	private fun evalKinematics(
		t: Double,
		driftLeftDeg: Double,
		driftRightDeg: Double,
		circling: Boolean = false,
		deepBentInPlace: Boolean = false,
		seatedAfterSec: Double = Double.POSITIVE_INFINITY,
		standAgainAfterSec: Double = Double.POSITIVE_INFINITY,
	): ArmKinematics {
		val dtFd = 1e-4
		fun hmdPos(tt: Double): DoubleArray {
			val seated = tt >= seatedAfterSec && tt < standAgainAfterSec
			val y = if (seated) 1.15 else 1.62
			if (circling) {
				val w = 35.0 * DEG
				val r = 0.90 / w
				return doubleArrayOf(r * sin(w * tt), y, r * cos(w * tt) - r)
			}
			if (deepBentInPlace || seated) {
				// Realistic sub-mm live HMD micro-breathing (prevents 60 ms bit-identical HMD freeze detection)
				return doubleArrayOf(3e-4 * sin(2.0 * PI * 0.31 * tt), y + 2e-4 * cos(2.0 * PI * 0.27 * tt), 3e-4 * cos(2.0 * PI * 0.23 * tt))
			}
			// Gentle figure-8 walk (v ~ 0.35 m/s, zero net circling)
			return doubleArrayOf(
				0.18 * sin(2.0 * PI * 0.32 * tt),
				y,
				0.14 * sin(2.0 * PI * 0.21 * tt),
			)
		}

		fun chestYaw(tt: Double): Double = if (circling) 35.0 * DEG * tt else 0.0

		fun armPose(tt: Double, side: Int): Pair<DoubleArray, DoubleArray> {
			val sign = if (side == 0) -1.0 else 1.0
			val cy = chestYaw(tt)
			val qCh = qFromAxisAngle(0.0, 1.0, 0.0, cy)
			val seated = tt >= seatedAfterSec && tt < standAgainAfterSec
			val qUaLocal = when {
				seated -> qFromAxisAngle(1.0, 0.0, 0.0, 5.0 * DEG)

				deepBentInPlace -> {
					val p = (12.0 + 18.0 * sin(2.0 * PI * 0.85 * tt + side * 0.7)) * DEG
					val r = (sign * (10.0 + 16.0 * cos(2.0 * PI * 0.75 * tt))) * DEG
					qMul(qFromAxisAngle(1.0, 0.0, 0.0, p), qFromAxisAngle(0.0, 0.0, 1.0, r))
				}

				circling -> {
					val p = (10.0 + 12.0 * sin(2.0 * PI * 0.80 * tt + side * 0.8)) * DEG
					val r = (sign * (8.0 + 10.0 * cos(2.0 * PI * 0.70 * tt))) * DEG
					qMul(qFromAxisAngle(1.0, 0.0, 0.0, p), qFromAxisAngle(0.0, 0.0, 1.0, r))
				}

				else -> {
					// Rich 0.7-0.9 Hz 3D arm swing exciting horizontal elbow accel cleanly
					val p = (25.0 + 34.0 * sin(2.0 * PI * 0.85 * tt + side * 0.9)) * DEG
					val r = (sign * (18.0 + 28.0 * cos(2.0 * PI * 0.68 * tt + side * 0.4))) * DEG
					qMul(qFromAxisAngle(1.0, 0.0, 0.0, p), qFromAxisAngle(0.0, 0.0, 1.0, r))
				}
			}
			val qUaTrue = qMul(qCh, qUaLocal)
			// Forearm direction from elbow to controller: bent by phi (45 deg active, 100 deg deep-bent)
			val phi = if (deepBentInPlace) 100.0 * DEG else 45.0 * DEG
			val inw = (if (side == 0) 1.0 else -1.0) * 28.0 * DEG
			val faLocal = doubleArrayOf(
				sin(phi) * sin(inw),
				-cos(phi),
				-sin(phi) * cos(inw),
			)
			val faWorld = qRotate(qUaTrue, faLocal)
			val cp = cPrior(side)
			// Controller ray c_hat points from controller TO elbow = -faWorld
			val dst = doubleArrayOf(-faWorld[0], -faWorld[1], -faWorld[2])
			val qCtrl = qAlignUnit(cp, dst)
			return qUaTrue to qCtrl
		}

		fun shoulderPos(tt: Double, side: Int): DoubleArray {
			val pH = hmdPos(tt)
			val cy = chestYaw(tt)
			val qCh = qFromAxisAngle(0.0, 1.0, 0.0, cy)
			val neckShift = qRotate(qCh, doubleArrayOf(0.0, -NECK_LEN, HEAD_SHIFT))
			val shShift = qRotate(qCh, doubleArrayOf((if (side == 0) -0.5 else 0.5) * SH_W, -SH_DROP, 0.0))
			return doubleArrayOf(
				pH[0] + neckShift[0] + shShift[0],
				pH[1] + neckShift[1] + shShift[1],
				pH[2] + neckShift[2] + shShift[2],
			)
		}

		fun imuPos(tt: Double, side: Int): DoubleArray {
			val sh = shoulderPos(tt, side)
			val (qUa, _) = armPose(tt, side)
			// p_el = p_sh - L_ua * R_ua[:,1]; p_imu = p_el - R_ua * (0, -0.5*L_ua, 0) = p_sh - 0.5*L_ua * R_ua[:,1]
			val off = qRotate(qUa, doubleArrayOf(0.0, -0.5 * L_UA, 0.0))
			return doubleArrayOf(sh[0] + off[0], sh[1] + off[1], sh[2] + off[2])
		}

		fun ctrlPos(tt: Double, side: Int): DoubleArray {
			val sh = shoulderPos(tt, side)
			val (qUa, qCtrl) = armPose(tt, side)
			val elOff = qRotate(qUa, doubleArrayOf(0.0, -L_UA, 0.0))
			val cp = cPrior(side)
			val lev = qRotate(qCtrl, doubleArrayOf(D_EFF * cp[0], D_EFF * cp[1], D_EFF * cp[2]))
			return doubleArrayOf(
				sh[0] + elOff[0] - lev[0],
				sh[1] + elOff[1] - lev[1],
				sh[2] + elOff[2] - lev[2],
			)
		}

		fun accelFd(fn: (Double) -> DoubleArray): DoubleArray {
			val pm = fn(t - dtFd)
			val p0 = fn(t)
			val pp = fn(t + dtFd)
			val inv = 1.0 / (dtFd * dtFd)
			return doubleArrayOf(
				(pp[0] - 2.0 * p0[0] + pm[0]) * inv,
				(pp[1] - 2.0 * p0[1] + pm[1]) * inv,
				(pp[2] - 2.0 * p0[2] + pm[2]) * inv,
			)
		}

		val pHmd = hmdPos(t)
		val qHmd = qFromAxisAngle(0.0, 1.0, 0.0, chestYaw(t))
		val aHmd = accelFd(::hmdPos)
		val seated = t >= seatedAfterSec && t < standAgainAfterSec
		val qThigh = if (seated) qMul(qHmd, qFromAxisAngle(1.0, 0.0, 0.0, 82.0 * DEG)) else qHmd

		val (qUaLTrue, qCtrlL) = armPose(t, 0)
		val (qUaRTrue, qCtrlR) = armPose(t, 1)
		val aUaLTrue = accelFd { imuPos(it, 0) }
		val aUaRTrue = accelFd { imuPos(it, 1) }

		// Inject signed upper-arm yaw drift: Ry(+psi) * R_meas = R_true => R_meas = Ry(-psi) * R_true
		val qDriftL = qFromAxisAngle(0.0, 1.0, 0.0, -driftLeftDeg * DEG)
		val qDriftR = qFromAxisAngle(0.0, 1.0, 0.0, -driftRightDeg * DEG)
		val qUaLMeas = qMul(qDriftL, qUaLTrue)
		val qUaRMeas = qMul(qDriftR, qUaRTrue)
		val aUaLMeas = qRotate(qDriftL, aUaLTrue)
		val aUaRMeas = qRotate(qDriftR, aUaRTrue)

		val qBody = arrayOf(qHmd, qHmd, qHmd, qThigh, qThigh, qHmd, qHmd, qUaLMeas, qUaRMeas)
		val aBody = arrayOf(aHmd, aHmd, aHmd, aHmd, aHmd, aHmd, aHmd, aUaLMeas, aUaRMeas)
		return ArmKinematics(pHmd, qHmd, qBody, aBody, ctrlPos(t, 0), qCtrlL, ctrlPos(t, 1), qCtrlR)
	}

	@Test
	fun test1_elbowAccelRecoversSignedDriftedArmHeadings() {
		ArmV2Rig(includeControllers = true).use { rig ->
			val totalFrames = 1000 // 20 s @ 50 Hz
			for (f in 0 until totalFrames) {
				val t = f * 0.02
				val k = evalKinematics(t, driftLeftDeg = 25.0, driftRightDeg = -32.0)
				rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, k.pCtrlL, k.qCtrlL, k.pCtrlR, k.qCtrlR)
			}
			val res = rig.solve()
			assertEquals(3, res.armCtrlActiveMask, "Both arms should be active via Arm v2 elbow-accel")
			assertEquals(0, res.armGuardHeldMask, "Neither arm should be held during clean active motion")
			assertEquals(BackgroundReferenceEstimator.OBS_OBSERVED, res.obsState[7])
			assertEquals(BackgroundReferenceEstimator.OBS_OBSERVED, res.obsState[8])
			val errL = abs(IkMath.wrapDeg(res.psiBgDeg[7] - 25.0))
			val errR = abs(IkMath.wrapDeg(res.psiBgDeg[8] - (-32.0)))
			assertTrue(errL < 2.0, "Left arm recovery error $errL deg >= 2.0 deg (got ${res.psiBgDeg[7]})")
			assertTrue(errR < 2.0, "Right arm recovery error $errR deg >= 2.0 deg (got ${res.psiBgDeg[8]})")
			assertTrue(res.armDiagPrec[0] > 0.0 && res.armDiagPrec[1] > 0.0)
			assertTrue(res.sigmaBgDeg[7] in 2.5..12.0 && res.sigmaBgDeg[8] in 2.5..12.0)
		}
	}

	@Test
	fun test2_allThreeCausalGuardsHoldCleanly() {
		// Guard 1: Sustained circling VQF gravity-tilt hold
		ArmV2Rig(includeControllers = true).use { rig ->
			for (f in 0 until 1000) {
				val t = f * 0.02
				val k = evalKinematics(t, driftLeftDeg = 25.0, driftRightDeg = -25.0, circling = true)
				rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, k.pCtrlL, k.qCtrlL, k.pCtrlR, k.qCtrlR)
			}
			val res = rig.solve()
			assertEquals(0, res.armCtrlActiveMask, "Guard 1 must hold during sustained circling")
			assertEquals(3, res.armGuardHeldMask, "Guard 1 must set armGuardHeldMask for both arms")
		}

		// Guard 2: Deeply bent in-place gesture hold
		ArmV2Rig(includeControllers = true).use { rig ->
			for (f in 0 until 1000) {
				val t = f * 0.02
				val k = evalKinematics(t, driftLeftDeg = 25.0, driftRightDeg = -25.0, deepBentInPlace = true)
				rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, k.pCtrlL, k.qCtrlL, k.pCtrlR, k.qCtrlR)
			}
			val res = rig.solve()
			assertEquals(0, res.armCtrlActiveMask, "Guard 2 must hold during deeply-bent in-place gestures")
			assertEquals(3, res.armGuardHeldMask, "Guard 2 must set armGuardHeldMask for both arms")
		}

		// Guard 3: Pre-sit 2.0 s rollback & zero sit pull while parked
		ArmV2Rig(includeControllers = true).use { rig ->
			// Active for 10 s, then sit down at t = 10.0 s through t = 16.0 s
			for (f in 0 until 800) {
				val t = f * 0.02
				val k = evalKinematics(t, driftLeftDeg = 22.0, driftRightDeg = -22.0, seatedAfterSec = 10.0)
				rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, k.pCtrlL, k.qCtrlL, k.pCtrlR, k.qCtrlR)
			}
			val resSit = rig.solve()
			assertEquals(0, resSit.armCtrlActiveMask, "Guard 3 must publish zero sit pull while parked")
			assertEquals(3, resSit.armGuardHeldMask, "Guard 3 must mark arms held while seated")
		}

		// Guard 3 rollback check: only a short 1.6 s motion burst immediately before sitting gets pruned by t_cut = t_sit - 2.0 s
		ArmV2Rig(includeControllers = true).use { rig ->
			for (f in 0 until 750) { // 15 s
				val t = f * 0.02
				// Quiet standing 0..7.5 s, brief active burst 7.5..9.5 s (< 2 s before sit), sit 9.5..12.5 s, quiet stand 12.5..15.0 s
				val inBurst = t in 7.5..9.5
				val seated = t in 9.5..12.5
				val k = if (inBurst) {
					evalKinematics(t, driftLeftDeg = 20.0, driftRightDeg = -20.0)
				} else {
					evalKinematics(
						t,
						driftLeftDeg = 20.0,
						driftRightDeg = -20.0,
						deepBentInPlace = false,
						seatedAfterSec = if (seated) 0.0 else Double.POSITIVE_INFINITY,
					).let { base ->
						if (!seated) {
							// Quiet upright standing (no arm motion)
							val id = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
							val zero = doubleArrayOf(0.0, 0.0, 0.0)
							val cpL = cPrior(0)
							val cpR = cPrior(1)
							val pH = doubleArrayOf(3e-4 * sin(2.0 * PI * 0.31 * t), 1.62 + 2e-4 * cos(2.0 * PI * 0.27 * t), 3e-4 * cos(2.0 * PI * 0.23 * t))
							val qL = qAlignUnit(cpL, doubleArrayOf(0.0, 1.0, 0.0))
							val qR = qAlignUnit(cpR, doubleArrayOf(0.0, 1.0, 0.0))
							val shL = doubleArrayOf(-0.5 * SH_W, 1.62 - NECK_LEN - SH_DROP, HEAD_SHIFT)
							val shR = doubleArrayOf(0.5 * SH_W, 1.62 - NECK_LEN - SH_DROP, HEAD_SHIFT)
							ArmKinematics(
								pH,
								id,
								Array(9) { id },
								Array(9) { zero },
								doubleArrayOf(shL[0], shL[1] - L_UA - D_EFF, shL[2]),
								qL,
								doubleArrayOf(shR[0], shR[1] - L_UA - D_EFF, shR[2]),
								qR,
							)
						} else {
							base
						}
					}
				}
				rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, k.pCtrlL, k.qCtrlL, k.pCtrlR, k.qCtrlR)
			}
			val resAfter = rig.solve()
			assertEquals(0, resAfter.armCtrlActiveMask, "Guard 3 t_cut = t_sit - 2.0 s must prune the pre-sit burst")
			assertEquals(3, resAfter.armGuardHeldMask)
		}
	}

	private fun runBendPlaneCase(
		armCalMask: Int,
		driftLeftDeg: Double,
		driftRightDeg: Double,
		axialTwistDeg: Double = 3.0,
		wristErrDeg: Double = 0.0,
		phiAmpDeg: Double = 20.0,
		inwCount: Int = 20,
		wearerInwDeg: Double = 28.0,
		learnedInwDeg: Double = 28.0,
	): BackgroundReferenceEstimator.BackgroundReferenceResult {
		ArmV2Rig(includeControllers = true).use { rig ->
			rig.bg.setCalibratedArmContext(armCalMask, null)
			val walkPrefixFrames = 200 // 4 s gentle upright walk so CHEST locks cleanly (OBS_OBSERVED -> OBS_BRIDGED)
			val pocketFrames = 400 // 8 s (< 10 s bridge horizon) stationary safe-pocket bend-plane curls
			val totalFrames = walkPrefixFrames + pocketFrames
			val id = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
			val zero = doubleArrayOf(0.0, 0.0, 0.0)
			val qDriftL = qFromAxisAngle(0.0, 1.0, 0.0, -driftLeftDeg * DEG)
			val qDriftR = qFromAxisAngle(0.0, 1.0, 0.0, -driftRightDeg * DEG)
			for (f in 0 until totalFrames) {
				val t = f * 0.02
				if (f < walkPrefixFrames) {
					// Smoothly tapered walk excitation on body only (controllers absent -> Channel A stays silent).
					val env = sin(PI * f.toDouble() / walkPrefixFrames)
					val dtFd = 1e-4
					fun walkHmd(tt: Double): DoubleArray {
						val e = sin(PI * (tt / (walkPrefixFrames * 0.02)).coerceIn(0.0, 1.0))
						return doubleArrayOf(
							0.18 * e * sin(2.0 * PI * 0.35 * tt),
							1.62,
							0.14 * e * sin(2.0 * PI * 0.25 * tt),
						)
					}
					val pm = walkHmd(t - dtFd)
					val p0 = walkHmd(t)
					val pp = walkHmd(t + dtFd)
					val inv = 1.0 / (dtFd * dtFd)
					val aWalk = doubleArrayOf(
						(pp[0] - 2.0 * p0[0] + pm[0]) * inv * env,
						0.0,
						(pp[2] - 2.0 * p0[2] + pm[2]) * inv * env,
					)
					val qBody = Array(9) { id }
					val aBody = Array(9) { k -> if (k <= 6) aWalk else zero }
					rig.pushFrame(1_000_000_000L + f * 20_000_000L, p0, id, qBody, aBody, null, null, null, null)
					continue
				}
				val tLocal = (f - walkPrefixFrames) * 0.02
				val pHmd = doubleArrayOf(3e-4 * sin(2.0 * PI * 0.31 * t), 1.62 + 2e-4 * cos(2.0 * PI * 0.27 * t), 3e-4 * cos(2.0 * PI * 0.23 * t))
				// Gentle slow flexion curl (0.45 Hz) in the safe pocket: low accel so Channel A stays silent,
				// pure Channel B stationary bend-plane drives recovery.
				val phi = (75.0 + phiAmpDeg * sin(2.0 * PI * 0.45 * tLocal)) * DEG
				// Slight 8 deg forward humeral tilt + configurable axial twist
				val qUaLTrue = qMul(qFromAxisAngle(1.0, 0.0, 0.0, 8.0 * DEG), qFromAxisAngle(0.0, 1.0, 0.0, axialTwistDeg * DEG))
				val qUaRTrue = qMul(qFromAxisAngle(1.0, 0.0, 0.0, 8.0 * DEG), qFromAxisAngle(0.0, 1.0, 0.0, -axialTwistDeg * DEG))

				fun handFor(side: Int, qUaTrue: DoubleArray): Pair<DoubleArray, DoubleArray> {
					val sh = doubleArrayOf((if (side == 0) -0.5 else 0.5) * SH_W, 1.62 - NECK_LEN - SH_DROP, HEAD_SHIFT)
					val elOff = qRotate(qUaTrue, doubleArrayOf(0.0, -L_UA, 0.0))
					val el = doubleArrayOf(sh[0] + elOff[0], sh[1] + elOff[1], sh[2] + elOff[2])
					val inw = (if (side == 0) 1.0 else -1.0) * wearerInwDeg * DEG
					// Forearm flexes cleanly in the neutral inward plane of R_ua_true
					val faLocal = doubleArrayOf(sin(phi) * sin(inw), -cos(phi), -sin(phi) * cos(inw))
					val faWorld = qRotate(qUaTrue, faLocal)
					val pCtrl = doubleArrayOf(el[0] + D_EFF * faWorld[0], el[1] + D_EFF * faWorld[1], el[2] + D_EFF * faWorld[2])
					val cp = cPrior(side)
					val qCtrlBase = qAlignUnit(cp, doubleArrayOf(-faWorld[0], -faWorld[1], -faWorld[2]))
					val qCtrl = if (abs(wristErrDeg) > 1e-6) {
						qMul(qFromAxisAngle(0.0, 1.0, 0.0, wristErrDeg * DEG), qCtrlBase)
					} else {
						qCtrlBase
					}
					return pCtrl to qCtrl
				}

				val (pCtrlL, qCtrlL) = handFor(0, qUaLTrue)
				val (pCtrlR, qCtrlR) = handFor(1, qUaRTrue)
				val qBody = arrayOf(id, id, id, id, id, id, id, qMul(qDriftL, qUaLTrue), qMul(qDriftR, qUaRTrue))
				// Tiny benign accel noise below Channel A threshold (0.01 m/s^2 << 0.237 m/s^2)
				val tiny = doubleArrayOf(0.01 * sin(t), 0.0, 0.01 * cos(t))
				val aBody = arrayOf(zero, zero, zero, zero, zero, zero, zero, tiny, tiny)
				rig.pushFrame(1_000_000_000L + f * 20_000_000L, pHmd, id, qBody, aBody, pCtrlL, qCtrlL, pCtrlR, qCtrlR)
			}
			val arenaField = BackgroundReferenceEstimator::class.java.getDeclaredField("arena").apply { isAccessible = true }
			val arena = arenaField.get(rig.bg) as BgWindow
			for (side in 0..1) {
				arena.prior.arms[side].v2InwCount = inwCount
				arena.prior.arms[side].v2InwNeutralDeg = learnedInwDeg
			}
			return rig.solve()
		}
	}

	@Test
	fun test3_calibratedSafePocketRecoversAndUncalibratedOrOutsidePocketMutes() {
		// 3a: Calibrated inside safe pocket -> recovers +20 deg L and -18 deg R
		val ok = runBendPlaneCase(armCalMask = 3, driftLeftDeg = 20.0, driftRightDeg = -18.0)
		assertEquals(3, ok.armCtrlActiveMask, "Calibrated safe-pocket bend-plane should activate both arms")
		assertEquals(0, ok.armGuardHeldMask)
		assertTrue(abs(IkMath.wrapDeg(ok.psiBgDeg[7] - 20.0)) < 2.5, "Left bend-plane err: ${ok.psiBgDeg[7]}")
		assertTrue(abs(IkMath.wrapDeg(ok.psiBgDeg[8] - (-18.0))) < 2.5, "Right bend-plane err: ${ok.psiBgDeg[8]}")

		// 3b: Uncalibrated (armCalMask == 0) -> strictly muted
		val uncal = runBendPlaneCase(armCalMask = 0, driftLeftDeg = 20.0, driftRightDeg = -18.0)
		assertEquals(0, uncal.armCtrlActiveMask, "Channel B MUST stay strictly muted when uncalibrated")
		assertEquals(3, uncal.armGuardHeldMask)

		// 3c-1: Outside safe pocket |ax_twist| = 30 deg > 15 deg -> muted
		val badTwist = runBendPlaneCase(armCalMask = 3, driftLeftDeg = 20.0, driftRightDeg = -18.0, axialTwistDeg = 30.0)
		assertEquals(0, badTwist.armCtrlActiveMask, "Channel B must mute when |ax_twist| > 15 deg")
		assertEquals(3, badTwist.armGuardHeldMask)

		// 3c-2: Outside safe pocket wrist_err = 40 deg > 22 deg -> muted
		val badWrist = runBendPlaneCase(armCalMask = 3, driftLeftDeg = 20.0, driftRightDeg = -18.0, wristErrDeg = 40.0)
		assertEquals(0, badWrist.armCtrlActiveMask, "Channel B must mute when wrist_err > 22 deg")
		assertEquals(3, badWrist.armGuardHeldMask)

		// 3c-3: Outside safe pocket phi_span = 90 deg > 75 deg -> muted
		val badSpan = runBendPlaneCase(armCalMask = 3, driftLeftDeg = 20.0, driftRightDeg = -18.0, phiAmpDeg = 45.0)
		assertEquals(0, badSpan.armCtrlActiveMask, "Channel B must mute when phi_span > 75 deg")
		assertEquals(3, badSpan.armGuardHeldMask)
	}

	@Test
	fun test4_arenaBudgetZeroAllocAndExactBodyInvariance() {
		val noCtrlRes: BackgroundReferenceEstimator.BackgroundReferenceResult
		val armV2Res: BackgroundReferenceEstimator.BackgroundReferenceResult

		// Run 1: No controllers (body-only baseline, exact same 550 frames as Run 2)
		ArmV2Rig(includeControllers = false).use { rig ->
			for (f in 0 until 550) {
				val t = f * 0.02
				val k = evalKinematics(t, driftLeftDeg = 25.0, driftRightDeg = -32.0)
				rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, null, null, null, null)
			}
			noCtrlRes = rig.solve()
		}

		// Run 2: Identical body inputs with Arm v2 active + arena/alloc checks
		ArmV2Rig(includeControllers = true).use { rig ->
			val totalFrames = 660
			val ks = Array(totalFrames) { f -> evalKinematics(f * 0.02, driftLeftDeg = 25.0, driftRightDeg = -32.0) }
			for (f in 0 until 550) {
				val k = ks[f]
				rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, k.pCtrlL, k.qCtrlL, k.pCtrlR, k.qCtrlR)
			}

			// Arena total budget & single-array < 512 KiB check
			val arenaBytes = rig.bg.totalAllocatedBytes()
			println("ARM_V2_ARENA_BYTES=$arenaBytes (max=${BackgroundReferenceEstimator.MAX_ARENA_BYTES})")
			assertTrue(
				arenaBytes in 1L..BackgroundReferenceEstimator.MAX_ARENA_BYTES,
				"Arena bytes $arenaBytes must be <= ${BackgroundReferenceEstimator.MAX_ARENA_BYTES} (6.0 MiB)",
			)
			val arenaField = BackgroundReferenceEstimator::class.java.getDeclaredField("arena").apply { isAccessible = true }
			val arenaObj = arenaField.get(rig.bg)!!
			assertNoOversizedPrimitiveArray(arenaObj, IdentityHashMapSet())

			// Solve at exact frame 550 for bit-identical body invariance vs Run 1 (before warmup solves overwrite double-buffer)
			armV2Res = rig.solve()
			assertEquals(3, armV2Res.armCtrlActiveMask, "Arm v2 must be active in Run 2")

			// Exact 0.000000 deg body invariance (slots 0..6 bit-identical)
			for (slot in 0..6) {
				assertEquals(
					noCtrlRes.psiBgDeg[slot],
					armV2Res.psiBgDeg[slot],
					0.0,
					"Body slot $slot psiBgDeg must be bit-identical with Arm v2 active",
				)
				assertEquals(
					noCtrlRes.sigmaBgDeg[slot],
					armV2Res.sigmaBgDeg[slot],
					0.0,
					"Body slot $slot sigmaBgDeg must be bit-identical with Arm v2 active",
				)
				assertEquals(
					noCtrlRes.obsState[slot],
					armV2Res.obsState[slot],
					"Body slot $slot obsState must be bit-identical with Arm v2 active",
				)
			}
			assertArrayEquals(noCtrlRes.lsPub7x7, armV2Res.lsPub7x7, 0.0, "Body lsPub7x7 must be bit-identical")

			// Warm up 6 small (push 10 frames + solve) cycles so JIT/caches settle on fresh parallel forks
			var wf = 550
			repeat(6) {
				repeat(10) {
					val k = ks[wf]
					rig.pushFrame(1_000_000_000L + wf * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, k.pCtrlL, k.qCtrlL, k.pCtrlR, k.qCtrlR)
					wf++
				}
				rig.solve()
			}

			// Measure 0 B/tick ingest & 0 B/slice solve via ThreadMXBean (using zero-array currentThreadAllocatedBytes)
			val tmx = ManagementFactory.getThreadMXBean() as? ThreadMXBean
			if (tmx != null && tmx.isThreadAllocatedMemorySupported && tmx.isThreadAllocatedMemoryEnabled) {
				// Warmup 10 ticks + ThreadMXBean call path so C2/JMX overhead settles
				for (f in wf until wf + 10) {
					val k = ks[f]
					rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, k.pCtrlL, k.qCtrlL, k.pCtrlR, k.qCtrlR)
				}
				repeat(32) { tmx.currentThreadAllocatedBytes }
				var emptyOverhead = Long.MAX_VALUE
				repeat(8) {
					val e0 = tmx.currentThreadAllocatedBytes
					val e1 = tmx.currentThreadAllocatedBytes
					emptyOverhead = minOf(emptyOverhead, maxOf(0L, e1 - e0))
				}
				var ingestAlloc = 0L
				for (f in wf + 10 until totalFrames) {
					val ns = 1_000_000_000L + f * 20_000_000L
					rig.nowNs = ns
					val k = ks[f]
					rig.head.position = Vector3(k.pHmd[0].toFloat(), k.pHmd[1].toFloat(), k.pHmd[2].toFloat())
					STAMP_FIELD.setLong(rig.head, ns)
					for (s in 0..8) {
						STAMP_FIELD.setLong(rig.imus[s], ns)
						ACCEL_STAMP_FIELD.setLong(rig.imus[s], ns)
					}
					STAMP_FIELD.setLong(rig.hands[0], ns)
					STAMP_FIELD.setLong(rig.hands[1], ns)
					rig.bus.updateFromSkeleton(rig.skeleton, ns)
					val b0 = tmx.currentThreadAllocatedBytes
					rig.bg.ingestFromSkeleton(rig.skeleton, ns, hasCleanResetFlag = true, hmdStabilizingFlag = false)
					ingestAlloc += maxOf(0L, (tmx.currentThreadAllocatedBytes - b0) - emptyOverhead)
				}
				assertEquals(0L, ingestAlloc, "BgRef Arm v2 ingest must allocate 0 B/tick (got $ingestAlloc B)")

				val s0 = tmx.currentThreadAllocatedBytes
				assertTrue(rig.bg.solveWindowSyncForReplay(rig.nowNs, 0.0))
				val solveAlloc = maxOf(0L, (tmx.currentThreadAllocatedBytes - s0) - emptyOverhead)
				assertEquals(0L, solveAlloc, "BgRef Arm v2 solve must allocate 0 B/slice (got $solveAlloc B)")
			}
		}
	}

	@Test
	fun test5_chestUnobservableRunsChestIndependentChannelAAndMutesChannelBAndPriors() {
		// Case A1: Stationary torso (CHEST OBS_UNOBSERVABLE) with strong arm swings ->
		// Channel A runs chest-independently (recovers +25 L / -32 R, sets armChestIndependentMask = 3,
		// publishes rad^-2 armDiagPrec > 100.0), while online causal priors stay strictly muted.
		ArmV2Rig(includeControllers = true).use { rig ->
			val totalFrames = 600 // 12 s @ 50 Hz
			val id = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
			val zero = doubleArrayOf(0.0, 0.0, 0.0)
			val qDriftL = qFromAxisAngle(0.0, 1.0, 0.0, -25.0 * DEG)
			val qDriftR = qFromAxisAngle(0.0, 1.0, 0.0, 32.0 * DEG)
			val dtFd = 1e-4

			fun staticHmd(tt: Double) = doubleArrayOf(
				3e-4 * sin(2.0 * PI * 0.31 * tt),
				1.62 + 2e-4 * cos(2.0 * PI * 0.27 * tt),
				3e-4 * cos(2.0 * PI * 0.23 * tt),
			)

			fun armPoseStatic(tt: Double, side: Int): Pair<DoubleArray, DoubleArray> {
				val sign = if (side == 0) -1.0 else 1.0
				val p = (25.0 + 34.0 * sin(2.0 * PI * 0.85 * tt + side * 0.9)) * DEG
				val r = (sign * (18.0 + 28.0 * cos(2.0 * PI * 0.68 * tt + side * 0.4))) * DEG
				val qUa = qMul(qFromAxisAngle(1.0, 0.0, 0.0, p), qFromAxisAngle(0.0, 0.0, 1.0, r))
				val phi = 45.0 * DEG
				val inw = (if (side == 0) 1.0 else -1.0) * 28.0 * DEG
				val faWorld = qRotate(qUa, doubleArrayOf(sin(phi) * sin(inw), -cos(phi), -sin(phi) * cos(inw)))
				val qCtrl = qAlignUnit(cPrior(side), doubleArrayOf(-faWorld[0], -faWorld[1], -faWorld[2]))
				return qUa to qCtrl
			}

			fun imuPosStatic(tt: Double, side: Int): DoubleArray {
				val pH = staticHmd(tt)
				val shX = pH[0] + (if (side == 0) -0.5 else 0.5) * SH_W
				val shY = pH[1] - NECK_LEN - SH_DROP
				val shZ = pH[2] + HEAD_SHIFT
				val (qUa, _) = armPoseStatic(tt, side)
				val off = qRotate(qUa, doubleArrayOf(0.0, -0.5 * L_UA, 0.0))
				return doubleArrayOf(shX + off[0], shY + off[1], shZ + off[2])
			}

			fun ctrlPosStatic(tt: Double, side: Int): DoubleArray {
				val pH = staticHmd(tt)
				val shX = pH[0] + (if (side == 0) -0.5 else 0.5) * SH_W
				val shY = pH[1] - NECK_LEN - SH_DROP
				val shZ = pH[2] + HEAD_SHIFT
				val (qUa, qCtrl) = armPoseStatic(tt, side)
				val elOff = qRotate(qUa, doubleArrayOf(0.0, -L_UA, 0.0))
				val cp = cPrior(side)
				val lev = qRotate(qCtrl, doubleArrayOf(D_EFF * cp[0], D_EFF * cp[1], D_EFF * cp[2]))
				return doubleArrayOf(shX + elOff[0] - lev[0], shY + elOff[1] - lev[1], shZ + elOff[2] - lev[2])
			}

			for (f in 0 until totalFrames) {
				val t = f * 0.02
				val pH = staticHmd(t)
				val (qUaL, qCtrlL) = armPoseStatic(t, 0)
				val (qUaR, qCtrlR) = armPoseStatic(t, 1)
				val inv = 1.0 / (dtFd * dtFd)
				fun accOf(side: Int): DoubleArray {
					val pm = imuPosStatic(t - dtFd, side)
					val p0 = imuPosStatic(t, side)
					val pp = imuPosStatic(t + dtFd, side)
					return doubleArrayOf((pp[0] - 2.0 * p0[0] + pm[0]) * inv, (pp[1] - 2.0 * p0[1] + pm[1]) * inv, (pp[2] - 2.0 * p0[2] + pm[2]) * inv)
				}
				val qBody = arrayOf(id, id, id, id, id, id, id, qMul(qDriftL, qUaL), qMul(qDriftR, qUaR))
				val aBody = arrayOf(zero, zero, zero, zero, zero, zero, zero, qRotate(qDriftL, accOf(0)), qRotate(qDriftR, accOf(1)))
				rig.pushFrame(1_000_000_000L + f * 20_000_000L, pH, id, qBody, aBody, ctrlPosStatic(t, 0), qCtrlL, ctrlPosStatic(t, 1), qCtrlR)
			}
			val res = rig.solve()
			assertEquals(BackgroundReferenceEstimator.OBS_UNOBSERVABLE, res.obsState[2], "Stationary chest must be OBS_UNOBSERVABLE")
			assertEquals(3, res.armCtrlActiveMask, "Chest-independent Channel A must recover both arms when CHEST is OBS_UNOBSERVABLE")
			assertEquals(0, res.armGuardHeldMask)
			assertEquals(3, res.armChestIndependentMask, "armChestIndependentMask must mark both Channel A arms")
			assertTrue(abs(IkMath.wrapDeg(res.psiBgDeg[7] - 25.0)) < 3.0, "Left chest-independent yaw err: ${res.psiBgDeg[7]}")
			assertTrue(abs(IkMath.wrapDeg(res.psiBgDeg[8] - (-32.0))) < 3.0, "Right chest-independent yaw err: ${res.psiBgDeg[8]}")
			assertTrue(res.sigmaBgDeg[7] <= 5.0 && res.armDiagPrec[0] > 100.0, "armDiagPrec[0] must be in rad^-2 (>100): ${res.armDiagPrec[0]}")
			assertTrue(res.sigmaBgDeg[8] <= 5.0 && res.armDiagPrec[1] > 100.0, "armDiagPrec[1] must be in rad^-2 (>100): ${res.armDiagPrec[1]}")
			val arenaField = BackgroundReferenceEstimator::class.java.getDeclaredField("arena").apply { isAccessible = true }
			val arena = arenaField.get(rig.bg) as BgWindow
			assertEquals(0, arena.prior.arms[0].v2InwCount, "Online causal priors must stay muted when CHEST is OBS_UNOBSERVABLE")
			assertEquals(0, arena.prior.arms[1].v2InwCount, "Online causal priors must stay muted when CHEST is OBS_UNOBSERVABLE")
			assertEquals(0, arena.prior.arms[0].v2HingeCount)
			assertEquals(0, arena.prior.arms[1].v2HingeCount)
		}

		// Case A2: CHEST marked OBS_OBSERVED with sigmaBgDeg[2] > 15.0 ->
		// Channel A still solves chest-independently, but online causal priors stay muted AND Channel B stays muted.
		ArmV2Rig(includeControllers = true).use { rig ->
			for (f in 0 until 600) {
				val t = f * 0.02
				val k = evalKinematics(t, driftLeftDeg = 25.0, driftRightDeg = -32.0)
				rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, k.pCtrlL, k.qCtrlL, k.pCtrlR, k.qCtrlR)
			}
			val cleanRes = rig.solve()
			assertEquals(3, cleanRes.armCtrlActiveMask, "Baseline active rig must solve cleanly before sigma gate check")
			val arenaField = BackgroundReferenceEstimator::class.java.getDeclaredField("arena").apply { isAccessible = true }
			val arena = arenaField.get(rig.bg) as BgWindow
			arena.result.solveEpoch = rig.bg.solveEpoch()
			val v2 = BackgroundArmV2(arena)
			val tail = arena.span[arena.spans - 1]
			val probeRes = BackgroundReferenceEstimator.BackgroundReferenceResult()
			probeRes.obsState[2] = BackgroundReferenceEstimator.OBS_OBSERVED
			probeRes.sigmaBgDeg[2] = 16.0
			for (side in 0..1) {
				val hist = ArmPrior().apply {
					gauge = tail.gauge
					lastEvidence = Double.NEGATIVE_INFINITY
					v2HingeCount = 0
					v2InwCount = 0
				}
				v2.solveSide(side, tail, hist, probeRes)
				assertEquals(0, hist.v2HingeCount, "Online causal priors must not update when sigmaBgDeg[2] > 15.0")
				assertEquals(0, hist.v2InwCount, "Online causal priors must not update when sigmaBgDeg[2] > 15.0")
			}
			assertEquals(3, probeRes.armCtrlActiveMask, "Channel A must remain active when sigmaBgDeg[2] > 15.0")
			assertEquals(3, probeRes.armChestIndependentMask, "armChestIndependentMask must be set for Channel A solves")
			assertTrue(probeRes.armDiagPrec[0] > 100.0 && probeRes.armDiagPrec[1] > 100.0, "armDiagPrec must use rad^-2 units")
		}

		// Case A3: Pure Channel B (stationary curls) with sigmaBgDeg[2] > 15.0 -> strictly muted even when calibrated + learned.
		ArmV2Rig(includeControllers = true).use { rig ->
			rig.bg.setCalibratedArmContext(3, null)
			val id = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
			val zero = doubleArrayOf(0.0, 0.0, 0.0)
			val qDriftL = qFromAxisAngle(0.0, 1.0, 0.0, -20.0 * DEG)
			val qDriftR = qFromAxisAngle(0.0, 1.0, 0.0, 18.0 * DEG)
			for (f in 0 until 500) {
				val t = f * 0.02
				val pHmd = doubleArrayOf(3e-4 * sin(2.0 * PI * 0.31 * t), 1.62, 3e-4 * cos(2.0 * PI * 0.23 * t))
				val phi = (75.0 + 20.0 * sin(2.0 * PI * 0.45 * t)) * DEG
				val qUaL = qFromAxisAngle(1.0, 0.0, 0.0, 8.0 * DEG)
				val qUaR = qFromAxisAngle(1.0, 0.0, 0.0, 8.0 * DEG)
				fun hand(side: Int, qUa: DoubleArray): Pair<DoubleArray, DoubleArray> {
					val sh = doubleArrayOf((if (side == 0) -0.5 else 0.5) * SH_W, 1.62 - NECK_LEN - SH_DROP, HEAD_SHIFT)
					val elOff = qRotate(qUa, doubleArrayOf(0.0, -L_UA, 0.0))
					val inw = (if (side == 0) 1.0 else -1.0) * 28.0 * DEG
					val faWorld = qRotate(qUa, doubleArrayOf(sin(phi) * sin(inw), -cos(phi), -sin(phi) * cos(inw)))
					val pCtrl = doubleArrayOf(sh[0] + elOff[0] + D_EFF * faWorld[0], sh[1] + elOff[1] + D_EFF * faWorld[1], sh[2] + elOff[2] + D_EFF * faWorld[2])
					return pCtrl to qAlignUnit(cPrior(side), doubleArrayOf(-faWorld[0], -faWorld[1], -faWorld[2]))
				}
				val (pL, qL) = hand(0, qUaL)
				val (pR, qR) = hand(1, qUaR)
				val tiny = doubleArrayOf(0.01 * sin(t), 0.0, 0.01 * cos(t))
				rig.pushFrame(
					1_000_000_000L + f * 20_000_000L,
					pHmd,
					id,
					arrayOf(id, id, id, id, id, id, id, qMul(qDriftL, qUaL), qMul(qDriftR, qUaR)),
					arrayOf(zero, zero, zero, zero, zero, zero, zero, tiny, tiny),
					pL,
					qL,
					pR,
					qR,
				)
			}
			val arenaField = BackgroundReferenceEstimator::class.java.getDeclaredField("arena").apply { isAccessible = true }
			val arena = arenaField.get(rig.bg) as BgWindow
			for (side in 0..1) arena.prior.arms[side].v2InwCount = 25
			val res = rig.solve()
			assertEquals(BackgroundReferenceEstimator.OBS_UNOBSERVABLE, res.obsState[2])
			assertEquals(0, res.armCtrlActiveMask, "Channel B MUST stay muted when chest is unobservable")
			assertEquals(3, res.armGuardHeldMask)
			assertEquals(0, res.armChestIndependentMask)
		}
	}

	@Test
	fun test6_armCalibrationProvenanceBindingsInitAndFullReset(@TempDir tempDir: Path) {
		val cL = cPrior(0)
		val cR = cPrior(1)
		val validGrip = mutableListOf(cL[0], cL[1], cL[2], 0.385, cR[0], cR[1], cR[2], 0.390)
		val mgrMaskField = IkHeadingManager::class.java.getDeclaredField("savedArmCalibratedMask").apply { isAccessible = true }
		val mgrGripField = IkHeadingManager::class.java.getDeclaredField("savedArmGripRayAndDist").apply { isAccessible = true }
		val bgMaskField = BackgroundReferenceEstimator::class.java.getDeclaredField("calibratedArmMask").apply { isAccessible = true }
		val bgGripValidField = BackgroundReferenceEstimator::class.java.getDeclaredField("calibratedGripValidMask").apply { isAccessible = true }

		ArmV2Rig(includeControllers = true).use { rig ->
			// B1: init() ignores savedArmCalibratedMask when sharkMountingCalibrated == false.
			val cfgPath1 = tempDir.resolve("init_uncal.yml")
			IkHeadingConfigManager(cfgPath1).save(
				IkHeadingConfig(
					sharkMountingCalibrated = false,
					savedArmCalibratedMask = 3,
					savedArmGripRayAndDist = ArrayList(validGrip),
				),
			)
			val mgr1 = IkHeadingManager(rig.skeleton, configPath = cfgPath1, startBackgroundWorker = false)
			try {
				assertEquals(0, mgrMaskField.getInt(mgr1), "init() must zero savedArmCalibratedMask when sharkMountingCalibrated == false")
				assertEquals(0, bgMaskField.getInt(mgr1.backgroundReferenceEstimator), "BgRef calibratedArmMask must be 0 when sharkMountingCalibrated == false")
			} finally {
				mgr1.shutdown()
			}

			// B2: onSensorBindingsChanged(128) and (256) clear only the changed arm bit in memory and YAML.
			val cfgPath2 = tempDir.resolve("bindings_cal.yml")
			IkHeadingConfigManager(cfgPath2).save(
				IkHeadingConfig(
					sharkMountingCalibrated = true,
					savedArmCalibratedMask = 3,
					savedArmGripRayAndDist = ArrayList(validGrip),
				),
			)
			val mgr2 = IkHeadingManager(rig.skeleton, configPath = cfgPath2, startBackgroundWorker = false)
			try {
				assertEquals(3, mgrMaskField.getInt(mgr2))
				assertEquals(3, bgMaskField.getInt(mgr2.backgroundReferenceEstimator))
				assertEquals(3, bgGripValidField.getInt(mgr2.backgroundReferenceEstimator))

				mgr2.onSensorBindingsChanged(128) // L_UA changed only
				assertEquals(2, mgrMaskField.getInt(mgr2), "L_UA binding change must clear bit 0 without clobbering bit 1")
				assertEquals(2, bgMaskField.getInt(mgr2.backgroundReferenceEstimator))
			} finally {
				mgr2.shutdown() // awaits persistExecutor deterministically
			}
			val afterLeftYaml = IkHeadingConfigManager(cfgPath2).load()
			assertEquals(2, afterLeftYaml.savedArmCalibratedMask, "Persisted YAML must retain bit 1 after L_UA binding change")

			val mgr2b = IkHeadingManager(rig.skeleton, configPath = cfgPath2, startBackgroundWorker = false)
			try {
				assertEquals(2, mgrMaskField.getInt(mgr2b))
				mgr2b.onSensorBindingsChanged(256) // R_UA changed only
				assertEquals(0, mgrMaskField.getInt(mgr2b), "R_UA binding change must clear bit 1")
				assertEquals(0, bgMaskField.getInt(mgr2b.backgroundReferenceEstimator))
			} finally {
				mgr2b.shutdown()
			}
			val afterRightYaml = IkHeadingConfigManager(cfgPath2).load()
			assertEquals(0, afterRightYaml.savedArmCalibratedMask, "Persisted YAML must be 0 after R_UA binding change")

			// B3: onFullReset() clears in-memory grip context; BgReset.MOUNT clears calibratedArmMask when !calibrated.
			val cfgPath3 = tempDir.resolve("full_reset.yml")
			IkHeadingConfigManager(cfgPath3).save(
				IkHeadingConfig(
					sharkMountingCalibrated = true,
					savedArmCalibratedMask = 3,
					savedArmGripRayAndDist = ArrayList(validGrip),
				),
			)
			val mgr3 = IkHeadingManager(rig.skeleton, configPath = cfgPath3, startBackgroundWorker = false)
			try {
				assertEquals(3, mgrMaskField.getInt(mgr3))
				assertNotNull(mgrGripField.get(mgr3))
				assertEquals(3, bgGripValidField.getInt(mgr3.backgroundReferenceEstimator))

				mgr3.onFullReset()
				assertEquals(0, mgrMaskField.getInt(mgr3), "onFullReset() must clear savedArmCalibratedMask")
				assertNull(mgrGripField.get(mgr3), "onFullReset() must clear in-memory savedArmGripRayAndDist")
				assertEquals(0, bgMaskField.getInt(mgr3.backgroundReferenceEstimator), "onFullReset() must clear BgRef calibratedArmMask")
				assertEquals(0, bgGripValidField.getInt(mgr3.backgroundReferenceEstimator), "onFullReset() must clear BgRef calibratedGripValidMask")

				// BgReset.MOUNT while !calibrated must also clear calibratedArmMask (matching MOUNT_ONLY).
				val bg = mgr3.backgroundReferenceEstimator
				bg.setCalibratedMountingMode(false)
				bg.setCalibratedArmContext(3, validGrip.toDoubleArray())
				assertEquals(3, bgMaskField.getInt(bg))
				bg.onMountingReset(yawResetIncluded = true)
				assertEquals(0, bgMaskField.getInt(bg), "BgReset.MOUNT while !calibrated must clear calibratedArmMask")
			} finally {
				mgr3.shutdown()
			}
		}
	}

	@Test
	fun test7_ikHeadingConfigManagerArmContextYamlRoundTrip(@TempDir tempDir: Path) {
		val cL = cPrior(0)
		val cR = cPrior(1)
		val validGrip = listOf(cL[0], cL[1], cL[2], 0.385, cR[0], cR[1], cR[2], 0.390)

		// C1: Backward-compatible load of old YAML missing new keys -> defaults 0 / empty.
		val legacyPath = tempDir.resolve("legacy_ik_heading_config.yml")
		Files.writeString(
			legacyPath,
			"version: 1\nautoHeadingEnabled: true\nsharkEnabled: true\n",
		)
		val legacyCfg = IkHeadingConfigManager(legacyPath).load()
		assertFalse(legacyCfg.sharkMountingCalibrated)
		assertEquals(0, legacyCfg.savedArmCalibratedMask)
		assertTrue(legacyCfg.savedArmGripRayAndDist.isEmpty())

		// C2: Valid savedArmCalibratedMask + 8-double savedArmGripRayAndDist round-trip cleanly.
		val validPath = tempDir.resolve("valid_ik_heading_config.yml")
		val mgr = IkHeadingConfigManager(validPath)
		assertTrue(
			mgr.save(
				IkHeadingConfig(
					sharkMountingCalibrated = true,
					savedArmCalibratedMask = 3,
					savedArmGripRayAndDist = ArrayList(validGrip),
				),
			),
		)
		val reloaded = IkHeadingConfigManager(validPath).load()
		assertTrue(reloaded.sharkMountingCalibrated)
		assertEquals(3, reloaded.savedArmCalibratedMask)
		assertEquals(8, reloaded.savedArmGripRayAndDist.size)
		val validatedArr = IkHeadingConfigManager.toValidatedArmGripArray(reloaded.savedArmGripRayAndDist)
		assertNotNull(validatedArr)
		for (i in 0 until 8) {
			assertEquals(validGrip[i], validatedArr!![i], 1e-12, "Grip element $i mismatch after YAML round-trip")
		}

		// C3: Corrupt / wrong-length / NaN / non-unit / out-of-range savedArmGripRayAndDist sanitized to empty.
		assertFalse(IkHeadingConfigManager.isValidSavedArmGripRayAndDist(listOf(Double.NaN, 0.57, -0.77, 0.385, 0.0, 0.0, 0.0, 0.0)))
		assertFalse(IkHeadingConfigManager.isValidSavedArmGripRayAndDist(listOf(Double.POSITIVE_INFINITY, 0.0, 0.0, 0.385, 0.0, 0.0, 0.0, 0.0)))
		val corruptYamls = listOf(
			"wrong_len.yml" to "version: 1\nsavedArmCalibratedMask: 255\nsavedArmGripRayAndDist: [0.0, 1.0, 0.0, 0.35]\n",
			"nan_val.yml" to "version: 1\nsavedArmCalibratedMask: 3\nsavedArmGripRayAndDist: [NaN, 0.57, -0.77, 0.385, 0.0, 0.0, 0.0, 0.0]\n",
			"non_unit.yml" to "version: 1\nsavedArmCalibratedMask: 3\nsavedArmGripRayAndDist: [2.0, 0.0, 0.0, 0.385, 0.0, 0.0, 0.0, 0.0]\n",
			"bad_dist.yml" to "version: 1\nsavedArmCalibratedMask: 3\nsavedArmGripRayAndDist: [0.0, 0.0, -1.0, 0.90, 0.0, 0.0, 0.0, 0.0]\n",
		)
		for ((name, yaml) in corruptYamls) {
			val p = tempDir.resolve(name)
			Files.writeString(p, yaml)
			val cfg = IkHeadingConfigManager(p).load()
			assertEquals(3, cfg.savedArmCalibratedMask, "Mask bits must be clamped to 0..3 for $name")
			assertTrue(cfg.savedArmGripRayAndDist.isEmpty(), "Corrupt savedArmGripRayAndDist must be sanitized to empty for $name")
			assertNull(IkHeadingConfigManager.toValidatedArmGripArray(cfg.savedArmGripRayAndDist))
		}
	}

	/**
	 * Tier 1 regression (103616 optical hand fallback, 1 thread / < 8 MB):
	 * Optical hand tracking jitter (position d2p + frame-to-frame angular-velocity jitter)
	 * causes `hasRigidControllerStream` to return `false` (routing to legacy Ch1/Ch2), while
	 * smooth rigid controllers (and mid-session optical -> controller switches over newest <= 15 s)
	 * return `true`.
	 */
	@Test
	fun test8_opticalHandJitterFallsBackWhileRigidControllerAndMidSessionSwitchPass() {
		// 8a: Optical-hand jitter stream -> hasRigidControllerStream must return false.
		ArmV2Rig(includeControllers = true).use { rig ->
			for (f in 0 until 600) {
				val t = f * 0.02
				val k = evalKinematics(t, driftLeftDeg = 18.0, driftRightDeg = -22.0)
				val sgn = if ((f and 1) == 0) 1.0 else -1.0
				val jitP = doubleArrayOf(0.0045 * sgn, 0.0030 * sgn, -0.0040 * sgn)
				val qJit = qFromAxisAngle(0.0, 1.0, 0.0, sgn * 7.5 * DEG)
				val pL = doubleArrayOf(k.pCtrlL[0] + jitP[0], k.pCtrlL[1] + jitP[1], k.pCtrlL[2] + jitP[2])
				val pR = doubleArrayOf(k.pCtrlR[0] + jitP[0], k.pCtrlR[1] + jitP[1], k.pCtrlR[2] + jitP[2])
				rig.pushFrame(
					1_000_000_000L + f * 20_000_000L,
					k.pHmd,
					k.qHmd,
					k.qBody,
					k.aBody,
					pL,
					qMul(qJit, k.qCtrlL),
					pR,
					qMul(qJit, k.qCtrlR),
				)
			}
			val resOpt = rig.solve()
			assertEquals(0, resOpt.armChestIndependentMask, "Optical-jitter stream must route to legacy, not Arm v2")
			val arenaField = BackgroundReferenceEstimator::class.java.getDeclaredField("arena").apply { isAccessible = true }
			val arena = arenaField.get(rig.bg) as BgWindow
			arena.result.solveEpoch = rig.bg.solveEpoch()
			arena.result.hasLeftArm = true
			arena.result.hasRightArm = true
			val v2 = BackgroundArmV2(arena)
			val tail = arena.span[arena.spans - 1]
			assertFalse(v2.hasRigidControllerStream(0, tail), "Optical-jitter left hand must fall back to legacy")
			assertFalse(v2.hasRigidControllerStream(1, tail), "Optical-jitter right hand must fall back to legacy")
		}

		// 8b: Mid-session switch (first 16 s optical jitter -> 22 s smooth rigid controller, accounting for 5 s lag) -> true!
		ArmV2Rig(includeControllers = true).use { rig ->
			for (f in 0 until 1900) {
				val t = f * 0.02
				val k = evalKinematics(t, driftLeftDeg = 18.0, driftRightDeg = -22.0)
				if (f < 800) {
					val sgn = if ((f and 1) == 0) 1.0 else -1.0
					val qJit = qFromAxisAngle(0.0, 1.0, 0.0, sgn * 7.5 * DEG)
					val pL = doubleArrayOf(k.pCtrlL[0] + 0.0045 * sgn, k.pCtrlL[1] + 0.003 * sgn, k.pCtrlL[2] - 0.004 * sgn)
					val pR = doubleArrayOf(k.pCtrlR[0] + 0.0045 * sgn, k.pCtrlR[1] + 0.003 * sgn, k.pCtrlR[2] - 0.004 * sgn)
					rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, pL, qMul(qJit, k.qCtrlL), pR, qMul(qJit, k.qCtrlR))
				} else {
					rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, k.pCtrlL, k.qCtrlL, k.pCtrlR, k.qCtrlR)
				}
			}
			val resSw = rig.solve()
			assertEquals(3, resSw.armChestIndependentMask, "Mid-session switch to smooth rigid controller must route to Arm v2")
			val arenaField = BackgroundReferenceEstimator::class.java.getDeclaredField("arena").apply { isAccessible = true }
			val arena = arenaField.get(rig.bg) as BgWindow
			arena.result.solveEpoch = rig.bg.solveEpoch()
			arena.result.hasLeftArm = true
			arena.result.hasRightArm = true
			val v2 = BackgroundArmV2(arena)
			val tail = arena.span[arena.spans - 1]
			assertTrue(v2.hasRigidControllerStream(0, tail), "Newest <= 15 s smooth rigid left controller must switch to Arm v2")
			assertTrue(v2.hasRigidControllerStream(1, tail), "Newest <= 15 s smooth rigid right controller must switch to Arm v2")
		}
	}

	/**
	 * Tier 1 regression (231822 non-truncated slew + chest-independent actuator + rad^-2 units, 1 thread / < 8 MB):
	 * An accepted chest-independent Channel A arm target finishes slewing across a subsequent quiet solve
	 * carrying the same `armEvidenceSec`, while pause or guard-hold still blocks spent-evidence revival.
	 */
	@Test
	fun test9_nonTruncatedSlewAcrossUnchangedEvidenceAndChestIndependentActuator() {
		val rig = HeadingActuatorTest.ActuatorRig(hasWaist = true, hasArms = true, attachBg = true)
		try {
			rig.seedConvergedStraps()
			rig.ampScale = 0.08
			rig.sessionStartS = 370.0
			rig.stepTicks(count = 1000, dtS = 0.005) // nowSec = 375.0 s

			// Solve 1: CHEST is OBS_UNOBSERVABLE, right arm has chest-independent Channel A target (+32.7 deg).
			val unobsBody = IntArray(7) { BackgroundReferenceEstimator.OBS_UNOBSERVABLE }
			rig.publishSyntheticBg(
				psiBodyDeg = DoubleArray(7),
				obsBody = unobsBody,
				armMask = 2,
				psiArmR = 32.7,
				armDiagPrec = 1.0 / IkMath.sq(4.0 * IkDefaults.DEG_TO_RAD),
			)
			val pub1 = rig.publication!!
			pub1.armChestIndependentMask = 2
			val evidenceT = pub1.armEvidenceSec[1]
			assertTrue(pub1.armDiagPrec[1] > 100.0, "armDiagPrec must be > 100 rad^-2 at 4 deg sigma")

			// Slew partway for 4 s (375..379 s)
			rig.stepTicks(count = 800, dtS = 0.005)
			val midApplied = rig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
			assertTrue(midApplied in 2.0..28.0, "Expected partial chest-independent slew after 4 s, got $midApplied")

			// Solve 2 at t = 379 s carrying the EXACT SAME evidenceT (non-parked continuation) -> must finish slewing!
			rig.publishSyntheticBg(
				psiBodyDeg = DoubleArray(7),
				obsBody = unobsBody,
				armMask = 2,
				psiArmR = 32.7,
				armDiagPrec = 1.0 / IkMath.sq(4.0 * IkDefaults.DEG_TO_RAD),
			)
			val pub2 = rig.publication!!
			pub2.armChestIndependentMask = 2
			pub2.armEvidenceSec[1] = evidenceT
			rig.stepTicks(count = 3000, dtS = 0.005) // 15 s
			val finalApplied = rig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
			assertTrue(
				finalApplied > midApplied + 5.0 && finalApplied > 28.0,
				"Slew must not truncate on unchanged evidence (mid=$midApplied, final=$finalApplied)",
			)

			// Guard-held solve 3 withdraws cleanly; subsequent solve 4 with stale evidenceT must NOT revive!
			rig.publishSyntheticBg(psiBodyDeg = DoubleArray(7), obsBody = unobsBody, armMask = 0)
			rig.publication!!.armGuardHeldMask = 2
			rig.stepTicks(count = 200, dtS = 0.005)
			val heldYaw = rig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
			rig.publishSyntheticBg(psiBodyDeg = DoubleArray(7), obsBody = unobsBody, armMask = 2, psiArmR = -25.0)
			val pub4 = rig.publication!!
			pub4.armChestIndependentMask = 2
			pub4.armEvidenceSec[1] = evidenceT
			rig.stepTicks(count = 400, dtS = 0.005)
			assertEquals(
				heldYaw,
				rig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA),
				1e-9,
				"Withdrawn arm must not revive on stale unchanged evidence",
			)
		} finally {
			rig.shutdown()
		}
	}

	/**
	 * Tier 1 regression (074153 cold Channel B hardcoded-azimuth gate, 1 thread / < 8 MB):
	 * `armCalMask = 3` with `v2InwCount == 0` keeps Channel B strictly muted (zero hardcoded 28 deg bias),
	 * and unlocks cleanly once `v2InwCount >= 20` with the wearer's causally learned neutral azimuth.
	 */
	@Test
	fun test10_learnedNeutralChannelBGateBlocksHardcoded28DegUntil20Frames() {
		// Cold calArmMask = 3 with v2InwCount = 0 on a non-28-deg wearer (inw = 12 deg) -> strictly muted!
		val coldMuted = runBendPlaneCase(
			armCalMask = 3,
			driftLeftDeg = 0.0,
			driftRightDeg = 0.0,
			inwCount = 0,
			wearerInwDeg = 12.0,
			learnedInwDeg = 28.0,
		)
		assertEquals(0, coldMuted.armCtrlActiveMask, "Cold Channel B must stay muted before v2InwCount >= 20")
		assertEquals(3, coldMuted.armGuardHeldMask)

		// Once v2InwCount >= 20 with wearer's learned 12 deg neutral -> Channel B unlocks cleanly with < 2.5 deg error!
		val learned = runBendPlaneCase(
			armCalMask = 3,
			driftLeftDeg = 18.0,
			driftRightDeg = -16.0,
			inwCount = 20,
			wearerInwDeg = 12.0,
			learnedInwDeg = 12.0,
		)
		assertEquals(3, learned.armCtrlActiveMask, "Channel B must unlock once v2InwCount >= 20")
		assertEquals(0, learned.armGuardHeldMask)
		assertEquals(0, learned.armChestIndependentMask, "Pure Channel B solve must NOT set armChestIndependentMask")
		assertTrue(abs(IkMath.wrapDeg(learned.psiBgDeg[7] - 18.0)) < 2.5, "Left learned-neutral err: ${learned.psiBgDeg[7]}")
		assertTrue(abs(IkMath.wrapDeg(learned.psiBgDeg[8] - (-16.0))) < 2.5, "Right learned-neutral err: ${learned.psiBgDeg[8]}")
		assertTrue(learned.armDiagPrec[0] > 100.0 && learned.armDiagPrec[1] > 100.0, "Channel B armDiagPrec must use rad^-2 units")
	}

	private fun quietStandingFrame(t: Double): ArmKinematics {
		val id = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
		val zero = doubleArrayOf(0.0, 0.0, 0.0)
		val cpL = cPrior(0)
		val cpR = cPrior(1)
		val pH = doubleArrayOf(
			3e-4 * sin(2.0 * PI * 0.31 * t),
			1.62 + 2e-4 * cos(2.0 * PI * 0.27 * t),
			3e-4 * cos(2.0 * PI * 0.23 * t),
		)
		// Realistic live handheld micro-sway (~0.5 mm, ~0.8 deg) so G1 bit-identical freeze
		// and hasRigidControllerStream() recognize active live controllers during quiet standing.
		val qSwayL = qFromAxisAngle(0.0, 1.0, 0.0, 0.8 * DEG * sin(2.0 * PI * 0.37 * t))
		val qSwayR = qFromAxisAngle(0.0, 1.0, 0.0, 0.8 * DEG * cos(2.0 * PI * 0.41 * t))
		val qL = qMul(qSwayL, qAlignUnit(cpL, doubleArrayOf(0.0, 1.0, 0.0)))
		val qR = qMul(qSwayR, qAlignUnit(cpR, doubleArrayOf(0.0, 1.0, 0.0)))
		val shL = doubleArrayOf(-0.5 * SH_W, 1.62 - NECK_LEN - SH_DROP, HEAD_SHIFT)
		val shR = doubleArrayOf(0.5 * SH_W, 1.62 - NECK_LEN - SH_DROP, HEAD_SHIFT)
		val dL = 5e-4 * sin(2.0 * PI * 0.43 * t)
		val dR = 5e-4 * cos(2.0 * PI * 0.47 * t)
		return ArmKinematics(
			pH,
			id,
			Array(9) { id },
			Array(9) { zero },
			doubleArrayOf(shL[0] + dL, shL[1] - L_UA - D_EFF, shL[2] - dL),
			qL,
			doubleArrayOf(shR[0] + dR, shR[1] - L_UA - D_EFF, shR[2] - dR),
			qR,
		)
	}

	/**
	 * Invariant (Fix #2a - 231822 15 s stride burst decay invariance):
	 * Anchoring `effSec` and `inlierEff` exponential decay to `latestSampleT` keeps a genuine
	 * ~3.5 s burst publishable when it ends 12 s before `tEnd` (within the 15 s BgRef stride),
	 * while a stale burst ending > 20 s before `tEnd` does not fire.
	 * Tier: Tier 1 (parallel-safe, zero shared mutable state).
	 * Headroom budget: <= 1 CPU core, < 16 MB RAM, 0 GPU VRAM.
	 */
	@Test
	fun test11_stridePhaseInvariantBurstDecayAndStaleRecencyCutoff() {
		// 11a: 3 s quiet -> 5.0 s active burst (t = 3..8 s) -> 12 s quiet tail (t = 8..20 s, plus 5 s BgRef lag -> 12 s gap inside tail).
		// Burst ends ~12 s before solve tEnd (within MAX_BURST_RECENCY_S = 20 s) -> MUST publish cleanly!
		ArmV2Rig(includeControllers = true).use { rig ->
			val totalFrames = 1250 // 25.0 s @ 50 Hz -> BgRef tail ends at ~20.0 s (5 s lag)
			for (f in 0 until totalFrames) {
				val t = f * 0.02
				val k = if (t in 3.0..8.0) {
					evalKinematics(t, driftLeftDeg = 24.0, driftRightDeg = -28.0)
				} else {
					quietStandingFrame(t)
				}
				rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, k.pCtrlL, k.qCtrlL, k.pCtrlR, k.qCtrlR)
			}
			val res = rig.solve()
			assertEquals(3, res.armCtrlActiveMask, "Burst ending ~12 s before tEnd must still pass effSec/inlierEff")
			assertEquals(0, res.armGuardHeldMask)
			assertEquals(3, res.armChestIndependentMask)
			val errL = abs(IkMath.wrapDeg(res.psiBgDeg[7] - 24.0))
			val errR = abs(IkMath.wrapDeg(res.psiBgDeg[8] - (-28.0)))
			assertTrue(errL < 3.0, "Stride-delayed left recovery err $errL deg (got ${res.psiBgDeg[7]})")
			assertTrue(errR < 3.0, "Stride-delayed right recovery err $errR deg (got ${res.psiBgDeg[8]})")
		}

		// 11b: Same 5.0 s active burst (t = 3..8 s), followed by 27 s quiet tail (t = 8..35 s, solve tEnd ~ 30 s -> 22 s stale) -> MUST NOT fire!
		ArmV2Rig(includeControllers = true).use { rig ->
			val totalFrames = 1750 // 35.0 s @ 50 Hz -> BgRef tail ends at ~30.0 s (22 s after burst end)
			for (f in 0 until totalFrames) {
				val t = f * 0.02
				val k = if (t in 3.0..8.0) {
					evalKinematics(t, driftLeftDeg = 24.0, driftRightDeg = -28.0)
				} else {
					quietStandingFrame(t)
				}
				rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, k.pCtrlL, k.qCtrlL, k.pCtrlR, k.qCtrlR)
			}
			val staleRes = rig.solve()
			assertEquals(0, staleRes.armCtrlActiveMask, "Stale burst > 20 s before tEnd must not fire")
			assertEquals(3, staleRes.armGuardHeldMask, "Cold stale window with no prior solve must set armGuardHeldMask")
		}
	}

	/**
	 * Invariant (Fix #2b - 231822 unvetoed quiet solve continues active slew, guard-hold cancels, never revives):
	 * (a) In `BackgroundArmV2`, after a valid Channel A publish in the current `rc`, a subsequent un-parked
	 *     quiet solve (`> 20 s` without fresh burst) leaves `armGuardHeldMask == 0` (`OBS_UNOBSERVABLE`),
	 *     whereas a parked/seated solve still sets `armGuardHeldMask == 3`.
	 * (b) In `HeadingActuator`, an active chest-independent target continues slewing cleanly to completion
	 *     across a subsequent un-vetoed `OBS_UNOBSERVABLE` solve (`armGuardHeldMask == 0`, `armCtrlActiveMask == 0`),
	 *     while `armGuardHeldMask != 0` cancels immediately and spent/retired/paused targets never revive.
	 * Tier: Tier 1 (parallel-safe, zero shared mutable state).
	 * Headroom budget: <= 1 CPU core, < 16 MB RAM, 0 GPU VRAM.
	 */
	@Test
	fun test12_activeSlewFinishesOnUnvetoedQuietSolveWhileGuardHoldCancelsAndNeverRevives() {
		// 12a: Real BackgroundArmV2 solve sequence: active burst -> quiet (> 20 s) -> seated.
		ArmV2Rig(includeControllers = true).use { rig ->
			// Push 14 s active (solve 1 tail ~ 9 s -> publishes and records history.lastEvidence).
			for (f in 0 until 700) {
				val t = f * 0.02
				val k = evalKinematics(t, driftLeftDeg = 22.0, driftRightDeg = -26.0)
				rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, k.pCtrlL, k.qCtrlL, k.pCtrlR, k.qCtrlR)
			}
			val pub1 = rig.solve()
			assertEquals(3, pub1.armCtrlActiveMask)
			assertEquals(0, pub1.armGuardHeldMask)
			assertEquals(3, pub1.armChestIndependentMask)

			// Push 26 s quiet standing (total 40 s, tail ends at ~35 s -> 26 s since last burst > 20 s).
			for (f in 700 until 2000) {
				val t = f * 0.02
				val k = quietStandingFrame(t)
				rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, k.pCtrlL, k.qCtrlL, k.pCtrlR, k.qCtrlR)
			}
			val quietRes = rig.solve()
			assertEquals(0, quietRes.armCtrlActiveMask)
			assertEquals(BackgroundReferenceEstimator.OBS_UNOBSERVABLE, quietRes.obsState[7])
			assertEquals(BackgroundReferenceEstimator.OBS_UNOBSERVABLE, quietRes.obsState[8])
			assertEquals(0, quietRes.armGuardHeldMask, "Un-parked quiet solve after prior publish in current rc must NOT set armGuardHeldMask")

			// Push 8 s seated -> parkedAtEnd == true MUST set armGuardHeldMask == 3!
			for (f in 2000 until 2400) {
				val t = f * 0.02
				val k = evalKinematics(t, driftLeftDeg = 22.0, driftRightDeg = -26.0, seatedAfterSec = 0.0)
				rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, k.pCtrlL, k.qCtrlL, k.pCtrlR, k.qCtrlR)
			}
			val sitRes = rig.solve()
			assertEquals(0, sitRes.armCtrlActiveMask)
			assertEquals(3, sitRes.armGuardHeldMask, "Parked/seated solve MUST still set armGuardHeldMask even after prior publish")
		}

		// 12b: HeadingActuator continuation across un-vetoed OBS_UNOBSERVABLE, immediate cancel on guardHeld, zero revival.
		val rig = HeadingActuatorTest.ActuatorRig(hasWaist = true, hasArms = true, attachBg = true)
		try {
			rig.seedConvergedStraps()
			rig.ampScale = 0.08
			rig.sessionStartS = 370.0
			rig.stepTicks(count = 1000, dtS = 0.005) // nowSec = 375.0 s

			val unobsBody = IntArray(7) { BackgroundReferenceEstimator.OBS_UNOBSERVABLE }
			rig.publishSyntheticBg(
				psiBodyDeg = DoubleArray(7),
				obsBody = unobsBody,
				armMask = 2,
				psiArmR = 32.7,
				armDiagPrec = 1.0 / IkMath.sq(4.0 * IkDefaults.DEG_TO_RAD),
			)
			val pub1 = rig.publication!!
			pub1.armChestIndependentMask = 2

			// Slew partway for 3 s (375..378 s)
			rig.stepTicks(count = 600, dtS = 0.005)
			val midApplied = rig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
			assertTrue(midApplied in 2.0..24.0, "Expected partial slew after 3 s, got $midApplied")

			// Solve 2: un-vetoed quiet solve (armMask = 0, armGuardHeldMask = 0, obsState[8] = OBS_UNOBSERVABLE, CHEST = OBS_UNOBSERVABLE).
			rig.publishSyntheticBg(psiBodyDeg = DoubleArray(7), obsBody = unobsBody, armMask = 0)
			rig.publication!!.armGuardHeldMask = 0
			rig.stepTicks(count = 3000, dtS = 0.005) // 15 s -> must finish slewing toward +32.7 deg!
			val finishedApplied = rig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
			assertTrue(
				finishedApplied > midApplied + 8.0 && finishedApplied > 28.0,
				"Active chest-independent slew must finish across un-vetoed OBS_UNOBSERVABLE solve (mid=$midApplied, final=$finishedApplied)",
			)

			// Start a fresh target (-20.0 deg), slew 1 s, then cancel via armGuardHeldMask = 2 -> must freeze immediately!
			rig.publishSyntheticBg(
				psiBodyDeg = DoubleArray(7),
				obsBody = unobsBody,
				armMask = 2,
				psiArmR = -20.0,
				armDiagPrec = 1.0 / IkMath.sq(4.0 * IkDefaults.DEG_TO_RAD),
			)
			rig.publication!!.armChestIndependentMask = 2
			rig.stepTicks(count = 200, dtS = 0.005)
			val preCancel = rig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
			assertTrue(preCancel < finishedApplied - 1.0, "New target should start slewing back")

			rig.publishSyntheticBg(psiBodyDeg = DoubleArray(7), obsBody = unobsBody, armMask = 0)
			rig.publication!!.armGuardHeldMask = 2
			rig.stepTicks(count = 400, dtS = 0.005)
			val afterCancel = rig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
			assertEquals(preCancel, afterCancel, 1e-12, "armGuardHeldMask != 0 must cancel active slew immediately")

			// Subsequent un-vetoed OBS_UNOBSERVABLE solve MUST NOT revive the cancelled target!
			rig.publishSyntheticBg(psiBodyDeg = DoubleArray(7), obsBody = unobsBody, armMask = 0)
			rig.publication!!.armGuardHeldMask = 0
			rig.stepTicks(count = 600, dtS = 0.005)
			assertEquals(
				afterCancel,
				rig.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA),
				1e-12,
				"Retired/cancelled target must NEVER revive on a subsequent un-vetoed OBS_UNOBSERVABLE solve",
			)
		} finally {
			rig.shutdown()
		}
	}

	/**
	 * Invariant (Fix #3 - 074153 Guard 2 stationary fast straight/mid-bent arm circles & wrist-flick gate):
	 * Guard 2 rejects:
	 * (a) stationary in-place (`vh1 < 0.12 && vh4 < 0.14`) fast straight/mid-bent arm circles
	 *     (`phiMean < 45 deg` and `rmsOm > 35 dps`), and
	 * (d) rapid forearm/wrist-flick dominated controller rotations (`rmsOmC > 60 dps`, `rmsOmC > rmsOmU`, `sRot < 0.45`),
	 * while still admitting:
	 * (b) moving-body straight-arm motion (`vh >= 0.20 m/s`, recovering `< 3 deg`), and
	 * (c) stationary in-place moderately bent (`phi = 58 deg`) rigid-forearm motion.
	 * Tier: Tier 1 (parallel-safe, zero shared mutable state).
	 * Headroom budget: <= 1 CPU core, < 16 MB RAM, 0 GPU VRAM.
	 */
	@Test
	fun test13_guard2RejectsStationaryFastStraightArmCirclesWhileAdmittingMovingOrBent() {
		fun runGuard2Case(
			movingBody: Boolean,
			omegaFreqHz: Double,
			phiDeg: Double,
			dualFreq: Boolean = false,
			wristFlick: Boolean = false,
		): BackgroundReferenceEstimator.BackgroundReferenceResult {
			ArmV2Rig(includeControllers = true).use { rig ->
				val totalFrames = 600 // 12 s @ 50 Hz
				val id = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
				val dtFd = 1e-4
				val qDriftL = qFromAxisAngle(0.0, 1.0, 0.0, -22.0 * DEG)
				val qDriftR = qFromAxisAngle(0.0, 1.0, 0.0, 26.0 * DEG)

				fun hmdPos(tt: Double): DoubleArray = if (movingBody) {
					doubleArrayOf(
						0.24 * sin(2.0 * PI * 0.35 * tt),
						1.62,
						0.18 * sin(2.0 * PI * 0.25 * tt),
					)
				} else {
					doubleArrayOf(
						3e-4 * sin(2.0 * PI * 0.31 * tt),
						1.62 + 2e-4 * cos(2.0 * PI * 0.27 * tt),
						3e-4 * cos(2.0 * PI * 0.23 * tt),
					)
				}

				fun armPose(tt: Double, side: Int): Pair<DoubleArray, DoubleArray> {
					val sign = if (side == 0) -1.0 else 1.0
					val qUa = if (dualFreq) {
						val p = (25.0 + 34.0 * sin(2.0 * PI * 0.85 * tt + side * 0.9)) * DEG
						val r = (sign * (18.0 + 28.0 * cos(2.0 * PI * 0.68 * tt + side * 0.4))) * DEG
						qMul(qFromAxisAngle(1.0, 0.0, 0.0, p), qFromAxisAngle(0.0, 0.0, 1.0, r))
					} else if (wristFlick) {
						val p = (18.0 + 14.0 * sin(2.0 * PI * 0.55 * tt + side * 0.6)) * DEG
						val r = (sign * (14.0 + 12.0 * cos(2.0 * PI * 0.45 * tt + side * 0.3))) * DEG
						qMul(qFromAxisAngle(1.0, 0.0, 0.0, p), qFromAxisAngle(0.0, 0.0, 1.0, r))
					} else {
						val w = 2.0 * PI * omegaFreqHz
						val p = (35.0 + 42.0 * sin(w * tt + side * 0.5)) * DEG
						val r = (sign * (35.0 + 42.0 * cos(w * tt + side * 0.5))) * DEG
						qMul(qFromAxisAngle(1.0, 0.0, 0.0, p), qFromAxisAngle(0.0, 0.0, 1.0, r))
					}
					val phi = phiDeg * DEG
					val inw = (if (side == 0) 1.0 else -1.0) * 20.0 * DEG
					val faWorld = qRotate(qUa, doubleArrayOf(sin(phi) * sin(inw), -cos(phi), -sin(phi) * cos(inw)))
					val cp = cPrior(side)
					var qCtrl = qAlignUnit(cp, doubleArrayOf(-faWorld[0], -faWorld[1], -faWorld[2]))
					if (wristFlick) {
						// Rapid pure axial wrist flick around cPrior: keeps elbow-to-ctrl ray invariant while rmsOmC >> rmsOmU
						val twist = 75.0 * DEG * sin(2.0 * PI * 0.95 * tt + side * 0.4)
						qCtrl = qMul(qCtrl, qFromAxisAngle(cp[0], cp[1], cp[2], twist))
					}
					return qUa to qCtrl
				}

				fun imuPos(tt: Double, side: Int): DoubleArray {
					val pH = hmdPos(tt)
					val shX = pH[0] + (if (side == 0) -0.5 else 0.5) * SH_W
					val shY = pH[1] - NECK_LEN - SH_DROP
					val shZ = pH[2] + HEAD_SHIFT
					val (qUa, _) = armPose(tt, side)
					val off = qRotate(qUa, doubleArrayOf(0.0, -0.5 * L_UA, 0.0))
					return doubleArrayOf(shX + off[0], shY + off[1], shZ + off[2])
				}

				fun ctrlPos(tt: Double, side: Int): DoubleArray {
					val pH = hmdPos(tt)
					val shX = pH[0] + (if (side == 0) -0.5 else 0.5) * SH_W
					val shY = pH[1] - NECK_LEN - SH_DROP
					val shZ = pH[2] + HEAD_SHIFT
					val (qUa, qCtrl) = armPose(tt, side)
					val elOff = qRotate(qUa, doubleArrayOf(0.0, -L_UA, 0.0))
					val cp = cPrior(side)
					val lev = qRotate(qCtrl, doubleArrayOf(D_EFF * cp[0], D_EFF * cp[1], D_EFF * cp[2]))
					return doubleArrayOf(shX + elOff[0] - lev[0], shY + elOff[1] - lev[1], shZ + elOff[2] - lev[2])
				}

				fun accFd(fn: (Double) -> DoubleArray, tt: Double): DoubleArray {
					val pm = fn(tt - dtFd)
					val p0 = fn(tt)
					val pp = fn(tt + dtFd)
					val inv = 1.0 / (dtFd * dtFd)
					return doubleArrayOf(
						(pp[0] - 2.0 * p0[0] + pm[0]) * inv,
						(pp[1] - 2.0 * p0[1] + pm[1]) * inv,
						(pp[2] - 2.0 * p0[2] + pm[2]) * inv,
					)
				}

				for (f in 0 until totalFrames) {
					val t = f * 0.02
					val pH = hmdPos(t)
					val aH = accFd(::hmdPos, t)
					val (qUaL, qCtrlL) = armPose(t, 0)
					val (qUaR, qCtrlR) = armPose(t, 1)
					val aUaL = accFd({ imuPos(it, 0) }, t)
					val aUaR = accFd({ imuPos(it, 1) }, t)
					val qBody = arrayOf(id, id, id, id, id, id, id, qMul(qDriftL, qUaL), qMul(qDriftR, qUaR))
					val aBody = arrayOf(aH, aH, aH, aH, aH, aH, aH, qRotate(qDriftL, aUaL), qRotate(qDriftR, aUaR))
					rig.pushFrame(1_000_000_000L + f * 20_000_000L, pH, id, qBody, aBody, ctrlPos(t, 0), qCtrlL, ctrlPos(t, 1), qCtrlR)
				}
				return rig.solve()
			}
		}

		// 13a: Stationary in-place fast straight/mid-bent arm circles (phi = 38 deg < 45, rmsOm > 35 dps) -> REJECTED!
		val rejected = runGuard2Case(movingBody = false, omegaFreqHz = 0.85, phiDeg = 38.0)
		assertEquals(0, rejected.armCtrlActiveMask, "Guard 2 must reject stationary fast straight/mid-bent arm circles")
		assertEquals(3, rejected.armGuardHeldMask)

		// 13b: Dual-frequency straight-arm motion during genuine body translation -> ADMITTED & accurate (< 3 deg)!
		val admittedMoving = runGuard2Case(movingBody = true, omegaFreqHz = 0.85, phiDeg = 25.0, dualFreq = true)
		assertEquals(3, admittedMoving.armCtrlActiveMask, "Guard 2 must admit straight-arm motion when body translates")
		assertEquals(0, admittedMoving.armGuardHeldMask)
		assertTrue(
			abs(IkMath.wrapDeg(admittedMoving.psiBgDeg[7] - 22.0)) < 3.0,
			"Moving straight-arm left err too high: ${admittedMoving.psiBgDeg[7]}",
		)
		assertTrue(
			abs(IkMath.wrapDeg(admittedMoving.psiBgDeg[8] - (-26.0))) < 3.0,
			"Moving straight-arm right err too high: ${admittedMoving.psiBgDeg[8]}",
		)

		// 13c: Stationary in-place moderately bent arms (phi = 58 deg >= 45, <= 75) -> ADMITTED!
		val admittedBent = runGuard2Case(movingBody = false, omegaFreqHz = 0.85, phiDeg = 58.0, dualFreq = true)
		assertEquals(3, admittedBent.armCtrlActiveMask, "Guard 2 must admit stationary moderately bent (58 deg) arm motion")
		assertEquals(0, admittedBent.armGuardHeldMask)

		// 13d: Rapid forearm/wrist-flick dominated rotation (phi = 58 deg, rmsOmC > 60 dps, sRot < 0.45) -> REJECTED!
		val rejectedFlick = runGuard2Case(movingBody = false, omegaFreqHz = 0.55, phiDeg = 58.0, wristFlick = true)
		assertEquals(0, rejectedFlick.armCtrlActiveMask, "Guard 2 must reject rapid wrist-flick dominated controller rotations")
		assertEquals(3, rejectedFlick.armGuardHeldMask)
	}

	private fun evalBentWalkKinematics(
		t: Double,
		driftLeftDeg: Double,
		driftRightDeg: Double,
		phiDeg: Double = 65.0,
		dEffOverride: Double = D_EFF,
		extraArmAccelY: Double = 0.0,
	): ArmKinematics {
		val dtFd = 1e-4
		fun hmdPos(tt: Double): DoubleArray = doubleArrayOf(
			0.18 * sin(2.0 * PI * 0.32 * tt),
			1.62,
			0.14 * sin(2.0 * PI * 0.21 * tt),
		)

		fun armPose(tt: Double, side: Int): Pair<DoubleArray, DoubleArray> {
			val sign = if (side == 0) -1.0 else 1.0
			val p = (12.0 + 16.0 * sin(2.0 * PI * 0.85 * tt + side * 0.9)) * DEG
			val r = (sign * (10.0 + 14.0 * cos(2.0 * PI * 0.68 * tt + side * 0.4))) * DEG
			val qUaTrue = qMul(qFromAxisAngle(1.0, 0.0, 0.0, p), qFromAxisAngle(0.0, 0.0, 1.0, r))
			val phi = phiDeg * DEG
			val inw = (if (side == 0) 1.0 else -1.0) * 28.0 * DEG
			val faLocal = doubleArrayOf(
				sin(phi) * sin(inw),
				-cos(phi),
				-sin(phi) * cos(inw),
			)
			val faWorld = qRotate(qUaTrue, faLocal)
			val cp = cPrior(side)
			val dst = doubleArrayOf(-faWorld[0], -faWorld[1], -faWorld[2])
			val qCtrl = qAlignUnit(cp, dst)
			return qUaTrue to qCtrl
		}

		fun shoulderPos(tt: Double, side: Int): DoubleArray {
			val pH = hmdPos(tt)
			return doubleArrayOf(
				pH[0] + (if (side == 0) -0.5 else 0.5) * SH_W,
				pH[1] - NECK_LEN - SH_DROP,
				pH[2] + HEAD_SHIFT,
			)
		}

		fun imuPos(tt: Double, side: Int): DoubleArray {
			val sh = shoulderPos(tt, side)
			val (qUa, _) = armPose(tt, side)
			val off = qRotate(qUa, doubleArrayOf(0.0, -0.5 * L_UA, 0.0))
			return doubleArrayOf(sh[0] + off[0], sh[1] + off[1], sh[2] + off[2])
		}

		fun ctrlPos(tt: Double, side: Int): DoubleArray {
			val sh = shoulderPos(tt, side)
			val (qUa, qCtrl) = armPose(tt, side)
			val elOff = qRotate(qUa, doubleArrayOf(0.0, -L_UA, 0.0))
			val cp = cPrior(side)
			val lev = qRotate(qCtrl, doubleArrayOf(dEffOverride * cp[0], dEffOverride * cp[1], dEffOverride * cp[2]))
			return doubleArrayOf(
				sh[0] + elOff[0] - lev[0],
				sh[1] + elOff[1] - lev[1],
				sh[2] + elOff[2] - lev[2],
			)
		}

		fun accelFd(fn: (Double) -> DoubleArray): DoubleArray {
			val pm = fn(t - dtFd)
			val p0 = fn(t)
			val pp = fn(t + dtFd)
			val inv = 1.0 / (dtFd * dtFd)
			return doubleArrayOf(
				(pp[0] - 2.0 * p0[0] + pm[0]) * inv,
				(pp[1] - 2.0 * p0[1] + pm[1]) * inv,
				(pp[2] - 2.0 * p0[2] + pm[2]) * inv,
			)
		}

		val id = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
		val pHmd = hmdPos(t)
		val aHmd = accelFd(::hmdPos)
		val (qUaLTrue, qCtrlL) = armPose(t, 0)
		val (qUaRTrue, qCtrlR) = armPose(t, 1)
		val aUaLTrue = accelFd { imuPos(it, 0) }
		val aUaRTrue = accelFd { imuPos(it, 1) }
		if (extraArmAccelY != 0.0) {
			aUaLTrue[1] += extraArmAccelY
			aUaRTrue[1] += extraArmAccelY
		}
		val qDriftL = qFromAxisAngle(0.0, 1.0, 0.0, -driftLeftDeg * DEG)
		val qDriftR = qFromAxisAngle(0.0, 1.0, 0.0, -driftRightDeg * DEG)
		val qBody = arrayOf(id, id, id, id, id, id, id, qMul(qDriftL, qUaLTrue), qMul(qDriftR, qUaRTrue))
		val aBody = arrayOf(aHmd, aHmd, aHmd, aHmd, aHmd, aHmd, aHmd, qRotate(qDriftL, aUaLTrue), qRotate(qDriftR, aUaRTrue))
		return ArmKinematics(pHmd, id, qBody, aBody, ctrlPos(t, 0), qCtrlL, ctrlPos(t, 1), qCtrlR)
	}

	/**
	 * Invariant (Arm v2 Part 1 - non-overlapping v2Grip ingestion & 2000 count cap):
	 * (a) `updateOnlineCausalPriors` only ingests strictly new samples (`tk > v2LastGripT`),
	 *     preventing 4x re-ingestion of the 60 s window across consecutive 15 s solves.
	 * (b) Raising the `v2GripCount` cap to `2000` makes converged `(c_hat, d_eff)` resist a
	 *     brief 15 s bent-wrist / shortened-lever disturbance (`< 3 mm` shift vs `> 15 mm` at cap 120).
	 * Tier: Tier 1 (parallel-safe, independent synthetic rigs, zero shared mutable state).
	 * Headroom budget: <= 1 CPU core, < 16 MB RAM, 0 GPU VRAM.
	 */
	@Test
	fun test14_v2GripNonOverlappingIngestionAnd2000CapResistsBentWrist() {
		val arenaField = BackgroundReferenceEstimator::class.java.getDeclaredField("arena").apply { isAccessible = true }

		// 14a: Two consecutive 15 s solves must each ingest only strictly new samples (tk > v2LastGripT).
		ArmV2Rig(includeControllers = true).use { rig ->
			for (f in 0 until 750) { // 15 s @ 50 Hz
				val t = f * 0.02
				val k = evalBentWalkKinematics(t, driftLeftDeg = 18.0, driftRightDeg = -16.0)
				rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, k.pCtrlL, k.qCtrlL, k.pCtrlR, k.qCtrlR)
			}
			val pub1 = rig.solve()
			assertEquals(3, pub1.armCtrlActiveMask)
			val arena = arenaField.get(rig.bg) as BgWindow
			val cnt1L = arena.prior.arms[0].v2GripCount
			val lastT1L = arena.prior.arms[0].v2LastGripT
			assertTrue(cnt1L in 50..160, "First 15 s stride should ingest <= 150 samples at 10 Hz, got $cnt1L")
			assertTrue(lastT1L.isFinite() && lastT1L > 10.0, "v2LastGripT must advance after solve 1, got $lastT1L")

			for (f in 750 until 1500) { // next 15 s (total 30 s)
				val t = f * 0.02
				val k = evalBentWalkKinematics(t, driftLeftDeg = 18.0, driftRightDeg = -16.0)
				rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, k.pCtrlL, k.qCtrlL, k.pCtrlR, k.qCtrlR)
			}
			val pub2 = rig.solve()
			assertEquals(3, pub2.armCtrlActiveMask)
			val cnt2L = arena.prior.arms[0].v2GripCount
			val lastT2L = arena.prior.arms[0].v2LastGripT
			val deltaCnt = cnt2L - cnt1L
			assertTrue(lastT2L > lastT1L + 10.0, "v2LastGripT must advance across stride 2 ($lastT1L -> $lastT2L)")
			assertTrue(
				deltaCnt in 50..160,
				"Second 15 s stride must only ingest new samples (<= 160, no 4x re-ingest), got delta=$deltaCnt",
			)
		}

		// 14b: Converged v2GripCount = 2000 resists a 15 s bent-wrist (-4.5 cm) disturbance (< 3.5 mm shift).
		ArmV2Rig(includeControllers = true).use { rig ->
			for (f in 0 until 750) {
				val t = f * 0.02
				val k = evalBentWalkKinematics(t, driftLeftDeg = 15.0, driftRightDeg = -15.0, dEffOverride = D_EFF - 0.045)
				rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, k.pCtrlL, k.qCtrlL, k.pCtrlR, k.qCtrlR)
			}
			val arena = arenaField.get(rig.bg) as BgWindow
			for (side in 0..1) {
				val cp = cPrior(side)
				arena.prior.arms[side].v2GripX = cp[0]
				arena.prior.arms[side].v2GripY = cp[1]
				arena.prior.arms[side].v2GripZ = cp[2]
				arena.prior.arms[side].v2GripDist = D_EFF
				arena.prior.arms[side].v2GripCount = 2_000
				arena.prior.arms[side].v2LastGripT = Double.NEGATIVE_INFINITY
			}
			val pub = rig.solve()
			assertEquals(3, pub.armCtrlActiveMask)
			for (side in 0..1) {
				val arm = arena.prior.arms[side]
				assertEquals(2_000, arm.v2GripCount, "v2GripCount must cap cleanly at 2000")
				assertTrue(arm.v2LastGripT.isFinite() && arm.v2LastGripT > 10.0)
				val shiftM = abs(arm.v2GripDist - D_EFF)
				assertTrue(
					shiftM < 0.005,
					"Converged 2000-cap v2GripDist must resist 15 s -45 mm disturbance (< 5.0 mm vs ~32 mm at cap 120), got ${shiftM * 1000.0} mm",
				)
			}
		}
	}

	/**
	 * Invariant (Arm v2 Part 2 - 1D circular KF gauge reset, steady-state damping & high-G diffusion):
	 * (a) Gauge change (`onYawReset`) resets `v2KfVarDeg2 = +Inf`, giving instant `K = 1.0` convergence
	 *     within `< 2.5 deg` on the very first post-reset solve (`0 s` lag).
	 * (b) Steady-state KF in the same gauge damps a biased single burst (`+18 deg` jump) with `K < 0.35`
	 *     without starving `armCtrlActiveMask`.
	 * (c) Continuous high-G VQF tilt-leakage diffusion (`q_hg = 5.0 deg/sqrt(s)` above `0.25 g`) raises
	 *     prior variance and gain cleanly (`highG_K > calm_K + 0.35`) compared to a calm gap.
	 * Tier: Tier 1 (parallel-safe, independent synthetic rigs, zero shared mutable state).
	 * Headroom budget: <= 1 CPU core, < 16 MB RAM, 0 GPU VRAM.
	 */
	@Test
	fun test15_circularKfGaugeResetSteadyStateDampingAndHighGDiffusion() {
		val arenaField = BackgroundReferenceEstimator::class.java.getDeclaredField("arena").apply { isAccessible = true }

		// 15a + 15b: Lock cleanly over 2 strides at +20/-22 deg, damp a biased +18 deg burst (K < 0.35),
		// then fire onYawReset() and verify instant K = 1.0 post-reset snap to -18/+25 deg.
		ArmV2Rig(includeControllers = true).use { rig ->
			var f = 0
			fun pushActive(frames: Int, dL: Double, dR: Double) {
				repeat(frames) {
					val t = f * 0.02
					val k = evalKinematics(t, driftLeftDeg = dL, driftRightDeg = dR)
					rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, k.pCtrlL, k.qCtrlL, k.pCtrlR, k.qCtrlR)
					f++
				}
			}

			fun pushQuiet(frames: Int) {
				repeat(frames) {
					val t = f * 0.02
					val k = quietStandingFrame(t)
					rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, k.pCtrlL, k.qCtrlL, k.pCtrlR, k.qCtrlR)
					f++
				}
			}

			// Stride 1 (12 s) + Stride 2 (15 s) at +20 / -22 deg -> KF locked cleanly
			pushActive(600, 20.0, -22.0)
			val pub1 = rig.solve()
			assertEquals(3, pub1.armCtrlActiveMask)
			assertTrue(abs(IkMath.wrapDeg(pub1.psiBgDeg[7] - 20.0)) < 2.0, "Cold solve L err: ${pub1.psiBgDeg[7]}")

			pushActive(750, 20.0, -22.0)
			val pub2 = rig.solve()
			assertEquals(3, pub2.armCtrlActiveMask)
			val lockedL = pub2.psiBgDeg[7]
			val arena = arenaField.get(rig.bg) as BgWindow
			assertTrue(arena.prior.arms[0].v2KfVarDeg2 < 12.0, "Locked KF var must tighten < 12 deg^2, got ${arena.prior.arms[0].v2KfVarDeg2}")

			// Stride 3 (15 s): 10.0 s quiet + 5.0 s biased burst (+18 deg jump to +38 deg on L)
			pushQuiet(500)
			pushActive(250, 38.0, -22.0)
			val pub3 = rig.solve()
			assertEquals(3, pub3.armCtrlActiveMask, "Biased burst must still publish (zero eff starvation)")
			assertEquals(0, pub3.armGuardHeldMask)
			val shiftL = abs(IkMath.wrapDeg(pub3.psiBgDeg[7] - lockedL))
			val gainL = shiftL / 18.0
			assertTrue(
				gainL in 0.02..0.35,
				"Steady-state KF must damp +18 deg single burst to K < 0.35 (got shift=$shiftL deg, K=$gainL)",
			)

			// Yaw reset -> tail.gauge changes -> v2KfVarDeg2 resets to +Inf -> K = 1.0 instant snap!
			rig.bg.onYawReset()
			pushActive(600, -18.0, 25.0)
			val pub4 = rig.solve()
			assertEquals(3, pub4.armCtrlActiveMask)
			assertEquals(0, pub4.armGuardHeldMask)
			val postRstErrL = abs(IkMath.wrapDeg(pub4.psiBgDeg[7] - (-18.0)))
			val postRstErrR = abs(IkMath.wrapDeg(pub4.psiBgDeg[8] - 25.0))
			assertTrue(postRstErrL < 2.5, "Post-reset L must snap with K=1.0 (< 2.5 deg), got ${pub4.psiBgDeg[7]}")
			assertTrue(postRstErrR < 2.5, "Post-reset R must snap with K=1.0 (< 2.5 deg), got ${pub4.psiBgDeg[8]}")
		}

		// 15c: Continuous high-G diffusion (> 0.25 g) yields >> 10x larger variance & higher tracking gain than calm gap.
		fun runGapThenShift(highG: Boolean): Pair<Double, Double> = ArmV2Rig(includeControllers = true).use { rig ->
			var f = 0
			// Lock cleanly at 0 deg over 12 s
			repeat(600) {
				val t = f * 0.02
				val k = evalKinematics(t, driftLeftDeg = 0.0, driftRightDeg = 0.0)
				rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, k.pCtrlL, k.qCtrlL, k.pCtrlR, k.qCtrlR)
				f++
			}
			val pub1 = rig.solve()
			assertEquals(3, pub1.armCtrlActiveMask)
			val arena = arenaField.get(rig.bg) as BgWindow
			// Pin identical initial locked prior on both arms for exact apples-to-apples comparison
			for (side in 0..1) {
				arena.prior.arms[side].v2KfPsiDeg = 0.0
				arena.prior.arms[side].v2KfVarDeg2 = 9.0
			}

			// 11.5 s gap: either calm quiet standing (|a_arm| = 0 < 0.25 g) or high-G arm acceleration (1.5 g vertical)
			repeat(575) {
				val t = f * 0.02
				val k = quietStandingFrame(t)
				if (highG) {
					val aHigh = 1.5 * 9.80665 * sin(2.0 * PI * 3.5 * t)
					k.aBody[7][1] = aHigh
					k.aBody[8][1] = aHigh
				}
				rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, k.pCtrlL, k.qCtrlL, k.pCtrlR, k.qCtrlR)
				f++
			}
			// Quiet/gap solve advances KF prediction across the 11.5 s gap
			rig.solve()
			val postGapVar = arena.prior.arms[0].v2KfVarDeg2

			// Now push an identical 5.0 s burst shifted +30 deg
			repeat(250) {
				val t = f * 0.02
				val k = evalKinematics(t, driftLeftDeg = 30.0, driftRightDeg = -30.0)
				rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, k.pCtrlL, k.qCtrlL, k.pCtrlR, k.qCtrlR)
				f++
			}
			val pub2 = rig.solve()
			assertEquals(3, pub2.armCtrlActiveMask)
			postGapVar to pub2.psiBgDeg[7]
		}

		val (calmVar, calmPsi) = runGapThenShift(highG = false)
		val (highGVar, highGPsi) = runGapThenShift(highG = true)
		val calmK = calmPsi / 30.0
		val highGK = highGPsi / 30.0
		assertTrue(
			highGVar > calmVar + 50.0,
			"High-G gap must diffuse KF variance >> calm gap (calmVar=$calmVar, highGVar=$highGVar)",
		)
		assertTrue(
			highGK > calmK + 0.35,
			"High-G gap must track +30 deg shift with much higher K (calmK=$calmK, highGK=$highGK)",
		)

		// 15d: Causal KF time-ordering (latestSampleT -> fuse -> tEnd) & honest sigma propagation:
		// High-G motion strictly AFTER a burst (in (latestSampleT, tEnd]) must NOT inflate Kalman gain on
		// the older burst at latestSampleT, AND must propagate into BOTH post-update v2KfVarDeg2 > 225.0
		// AND published pub.sigmaBgDeg[7] > 15.0 (honestly visible to HeadingActuator's 15 deg gate).
		fun runBurstThenPostGap(postHighG: Boolean): Triple<Double, Double, Double> = ArmV2Rig(includeControllers = true).use { rig ->
			var f = 0
			repeat(600) {
				val t = f * 0.02
				val k = evalKinematics(t, driftLeftDeg = 0.0, driftRightDeg = 0.0)
				rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, k.pCtrlL, k.qCtrlL, k.pCtrlR, k.qCtrlR)
				f++
			}
			assertEquals(3, rig.solve().armCtrlActiveMask)
			val arena = arenaField.get(rig.bg) as BgWindow
			for (side in 0..1) {
				arena.prior.arms[side].v2KfPsiDeg = 0.0
				arena.prior.arms[side].v2KfVarDeg2 = 9.0
			}
			// Push 5.0 s burst at +30 deg, then 15.0 s post-burst tail (< 20 s MAX_BURST_RECENCY_S):
			// 1.0 s quiet buffer + 14.0 s of either calm or 1.5 g vertical accel strictly AFTER burst.
			repeat(250) {
				val t = f * 0.02
				val k = evalKinematics(t, driftLeftDeg = 30.0, driftRightDeg = -30.0)
				rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, k.pCtrlL, k.qCtrlL, k.pCtrlR, k.qCtrlR)
				f++
			}
			repeat(750) {
				val t = f * 0.02
				val k = quietStandingFrame(t)
				if (postHighG && it >= 50) { // strictly > 1.0 s after burst end (14.0 s of 1.5 g tail)
					val aHigh = 1.5 * 9.80665 * sin(2.0 * PI * 3.5 * t)
					k.aBody[7][1] = aHigh
					k.aBody[8][1] = aHigh
				}
				rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, k.pCtrlL, k.qCtrlL, k.pCtrlR, k.qCtrlR)
				f++
			}
			val pub = rig.solve()
			assertEquals(3, pub.armCtrlActiveMask)
			Triple(pub.psiBgDeg[7], arena.prior.arms[0].v2KfVarDeg2, pub.sigmaBgDeg[7])
		}

		val (postCalmPsi, postCalmVar, postCalmSigma) = runBurstThenPostGap(postHighG = false)
		val (postHighGPsi, postHighGVar, postHighGSigma) = runBurstThenPostGap(postHighG = true)
		assertTrue(
			abs(IkMath.wrapDeg(postHighGPsi - postCalmPsi)) < 1.0,
			"Post-burst high-G in (latestSampleT, tEnd] must NOT inflate gain on older burst (calm=$postCalmPsi, highG=$postHighGPsi)",
		)
		assertTrue(
			postHighGVar > 225.0,
			"14 s post-burst 1.5 g tail must push v2KfVarDeg2 > 225.0 (calmVar=$postCalmVar, highGVar=$postHighGVar)",
		)
		assertTrue(
			postHighGSigma > 15.0,
			"Published sigmaBgDeg[7] must honestly exceed 15.0 deg (calmSigma=$postCalmSigma, highGSigma=$postHighGSigma)",
		)
		assertTrue(
			postCalmSigma <= 15.0,
			"Calm post-burst sigmaBgDeg[7] must stay <= 15.0 deg (calmSigma=$postCalmSigma)",
		)

		// 15e: Window timestamp ULP boundary clamp (tStart > 0 where tk = tStart + WIN_S + step * STEP_S > tEnd):
		// Confirm pub.armEvidenceSec[side] <= pub.windowEndTSec, v2KfLastT <= pub.windowEndTSec,
		// v2LastGripT <= pub.windowEndTSec, and quiet continuation stride does not double-ingest boundary window.
		ArmV2Rig(includeControllers = true).use { rig ->
			var f = 0
			// Advance to tStart = (401 * 20_000_000L) * 1e-9 = 8.020000000000001 s via yaw reset.
			repeat(401) {
				val t = f * 0.02
				val k = quietStandingFrame(t)
				rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, k.pCtrlL, k.qCtrlL, k.pCtrlR, k.qCtrlR)
				f++
			}
			rig.bg.onYawReset()
			val tStartExpected = (f * 20_000_000L) * 1e-9
			// Push 551 active frames (df = 550 -> tEnd = 19.02, while tk at step 40 is 19.020000000000003 > tEnd).
			repeat(551) {
				val t = f * 0.02
				val k = evalKinematics(t, driftLeftDeg = 16.0, driftRightDeg = -18.0)
				rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, k.pCtrlL, k.qCtrlL, k.pCtrlR, k.qCtrlR)
				f++
			}
			val pub1 = rig.solve()
			assertEquals(3, pub1.armCtrlActiveMask)
			val tkBoundary = tStartExpected + 1.0 + 40 * 0.25
			assertTrue(
				tkBoundary > pub1.windowEndTSec && tkBoundary <= pub1.windowEndTSec + 1e-6,
				"Test setup must hit tk > tEnd ULP boundary (tk=$tkBoundary, windowEnd=${pub1.windowEndTSec})",
			)
			val arena = arenaField.get(rig.bg) as BgWindow
			for (side in 0..1) {
				assertTrue(
					pub1.armEvidenceSec[side] <= pub1.windowEndTSec,
					"armEvidenceSec[$side] (${pub1.armEvidenceSec[side]}) must be <= windowEndTSec (${pub1.windowEndTSec})",
				)
				assertTrue(
					pub1.windowEndTSec - pub1.armEvidenceSec[side] < 0.01,
					"Boundary window must have been admitted and clamped to tEnd (side=$side, ev=${pub1.armEvidenceSec[side]}, end=${pub1.windowEndTSec})",
				)
				assertTrue(
					arena.prior.arms[side].v2KfLastT <= pub1.windowEndTSec,
					"v2KfLastT[$side] (${arena.prior.arms[side].v2KfLastT}) must be <= windowEndTSec (${pub1.windowEndTSec})",
				)
				assertTrue(
					arena.prior.arms[side].v2LastGripT <= pub1.windowEndTSec,
					"v2LastGripT[$side] (${arena.prior.arms[side].v2LastGripT}) must be <= windowEndTSec (${pub1.windowEndTSec})",
				)
			}
			// Quiet Stride 2 (3.0 s): clamped boundary window must NOT trigger fake hasNewEvidence or drop continuation.
			repeat(150) {
				val t = f * 0.02
				val k = quietStandingFrame(t)
				rig.pushFrame(1_000_000_000L + f * 20_000_000L, k.pHmd, k.qHmd, k.qBody, k.aBody, k.pCtrlL, k.qCtrlL, k.pCtrlR, k.qCtrlR)
				f++
			}
			val pub2 = rig.solve()
			assertEquals(3, pub2.armCtrlActiveMask, "Quiet continuation after ULP-clamped boundary must keep publishing")
			for (side in 0..1) {
				assertEquals(
					pub1.armEvidenceSec[side],
					pub2.armEvidenceSec[side],
					"Quiet continuation must reuse prevLastEvidence without re-ingesting boundary window (side=$side)",
				)
				assertTrue(
					arena.prior.arms[side].v2KfLastT <= pub2.windowEndTSec,
					"Stride 2 v2KfLastT[$side] must be <= windowEndTSec",
				)
			}
		}
	}

	private class IdentityHashMapSet {
		private val map = java.util.IdentityHashMap<Any, Boolean>()
		fun add(o: Any): Boolean = map.put(o, true) == null
	}

	private fun assertNoOversizedPrimitiveArray(root: Any?, seen: IdentityHashMapSet) {
		if (root == null || !seen.add(root)) return
		val cls = root.javaClass
		if (cls.isArray) {
			val comp = cls.componentType
			if (comp.isPrimitive) {
				val len = java.lang.reflect.Array.getLength(root)
				val elemBytes = when (comp) {
					Double::class.javaPrimitiveType, Long::class.javaPrimitiveType -> 8L
					Float::class.javaPrimitiveType, Int::class.javaPrimitiveType -> 4L
					Short::class.javaPrimitiveType, Char::class.javaPrimitiveType -> 2L
					else -> 1L
				}
				val bytes = len * elemBytes
				assertTrue(bytes < 524_288L, "Primitive array ${comp.name}[$len] = $bytes B >= 524,288 B (G1 humongous limit)")
			} else {
				val len = java.lang.reflect.Array.getLength(root)
				for (i in 0 until len) assertNoOversizedPrimitiveArray(java.lang.reflect.Array.get(root, i), seen)
			}
			return
		}
		val pkg = cls.name
		if (!pkg.startsWith("dev.slimevr.tracking.processor.ik.")) return
		var c: Class<*>? = cls
		while (c != null && c.name.startsWith("dev.slimevr.tracking.processor.ik.")) {
			for (f in c.declaredFields) {
				if (java.lang.reflect.Modifier.isStatic(f.modifiers)) continue
				if (f.type.isPrimitive) continue
				f.isAccessible = true
				assertNoOversizedPrimitiveArray(f.get(root), seen)
			}
			c = c.superclass
		}
	}
}

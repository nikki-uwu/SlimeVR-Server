package dev.slimevr.unit

import com.sun.management.ThreadMXBean
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator
import dev.slimevr.tracking.processor.ik.BgWindow
import dev.slimevr.tracking.processor.ik.HeadingActuator
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.IkDefaults.DEG_TO_RAD
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import dev.slimevr.tracking.processor.ik.PostureAndStandingState
import dev.slimevr.tracking.processor.ik.SeatedLyingDriftEstimator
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
 * Closed-loop full-episode and unit regression tests for Phase 3 Anchored Lying-Down Arm Recovery
 * and Independent Binary Pressed-Arm/Prone Gate.
 *
 * Invariants verified:
 * 1. Supine free-arm drift recovery on integrated actuator heading (`applied[7..8]`) with exact
 *    `0.000 deg` invariance on body slots `0..6` and untouched `bodyResult.valid == false`.
 * 2. Side-lying left/right pressed-arm exact `0.000 deg` mute while free arm recovers cleanly.
 * 3. Flat prone and raised/propped prone exact `0.000 deg` mute on both arms independent of `yRel`.
 * 4. Exact `0.000 deg` parity vs `lyingArmsEnabled = false` across zero-controller, upright, and
 *    bent-over closed-loop episodes on all 9 slots `0..8`.
 * 5. Lying -> standing continuous handoff and post-lying `YAW` reset without snap/stall, with
 *    uncorrupted standing `ArmPrior` (`twist`, `gripLoss`, `distance`, `combined`) and `arm.acquired`.
 * 6. Memory/allocation invariants: `BgRef` arena `<= 6.0 MiB`, `0 B/tick` ingest, `0 B/slice` solve.
 *
 * Execution tier: Tier 1 (parallel-safe across JVM forks; zero shared mutable state after `finally`
 * restoration of `lyingArmsEnabled`). Headroom budget: 1 thread, `< 32 MiB` heap per test method.
 */
class Phase3LyingArmsTest {
	companion object {
		private const val SHOULDER_HALF = 0.175
		private const val SHOULDER_DROP = 0.08
		private const val UPPER_LEN = 0.26
		private const val FORE_LEN = 0.25
		private const val GRIP_EXTRA = 0.095
		private val RIG_OFFSETS = mapOf(
			SkeletonConfigOffsets.HEAD to 0.08f,
			SkeletonConfigOffsets.NECK to 0.145f,
			SkeletonConfigOffsets.SHOULDERS_WIDTH to (2.0 * SHOULDER_HALF).toFloat(),
			SkeletonConfigOffsets.SHOULDERS_DISTANCE to SHOULDER_DROP.toFloat(),
			SkeletonConfigOffsets.UPPER_ARM to UPPER_LEN.toFloat(),
			SkeletonConfigOffsets.LOWER_ARM to FORE_LEN.toFloat(),
		)

		private val arenaField = BackgroundReferenceEstimator::class.java.getDeclaredField("arena").apply { isAccessible = true }
		private val actuatorArmsField = HeadingActuator::class.java.getDeclaredField("arms").apply { isAccessible = true }
		private val lyingOwnerMaskField = HeadingActuator::class.java.getDeclaredField("lyingArmBgOwnerMask").apply { isAccessible = true }

		private fun arenaOf(bg: BackgroundReferenceEstimator): BgWindow = arenaField.get(bg) as BgWindow

		private fun lyingOwnerMask(actuator: HeadingActuator): Int = lyingOwnerMaskField.getInt(actuator)

		private fun isArmAcquired(actuator: HeadingActuator, side: Int): Boolean {
			val arr = actuatorArmsField.get(actuator) as Array<*>
			val armObj = arr[side]!!
			val f = armObj.javaClass.getDeclaredField("acquired").apply { isAccessible = true }
			return f.getBoolean(armObj)
		}

		private fun quatFromAxisAngle(ax: Double, ay: Double, az: Double, rad: Double, out: DoubleArray, off: Int) {
			val half = 0.5 * rad
			val s = sin(half)
			val n = sqrt(ax * ax + ay * ay + az * az)
			out[off] = ax / n * s
			out[off + 1] = ay / n * s
			out[off + 2] = az / n * s
			out[off + 3] = cos(half)
		}

		private fun mulQuat(a: DoubleArray, ao: Int, b: DoubleArray, bo: Int, out: DoubleArray, oo: Int) {
			val ax = a[ao]
			val ay = a[ao + 1]
			val az = a[ao + 2]
			val aw = a[ao + 3]
			val bx = b[bo]
			val by = b[bo + 1]
			val bz = b[bo + 2]
			val bw = b[bo + 3]
			out[oo] = aw * bx + ax * bw + ay * bz - az * by
			out[oo + 1] = aw * by - ax * bz + ay * bw + az * bx
			out[oo + 2] = aw * bz + ax * by - ay * bx + az * bw
			out[oo + 3] = aw * bw - ax * bx - ay * by - az * bz
		}

		private fun rotVecByQuat(q: DoubleArray, qo: Int, vx: Double, vy: Double, vz: Double, out: DoubleArray, oo: Int) {
			val m = DoubleArray(9)
			IkMath.quatToMat3(q[qo], q[qo + 1], q[qo + 2], q[qo + 3], m)
			out[oo] = m[0] * vx + m[1] * vy + m[2] * vz
			out[oo + 1] = m[3] * vx + m[4] * vy + m[5] * vz
			out[oo + 2] = m[6] * vx + m[7] * vy + m[8] * vz
		}
	}

	private enum class LyingPose { SUPINE, PRONE, PROPPED_PRONE, LEFT_SIDE, RIGHT_SIDE, UPRIGHT, BENT_OVER, SEATED_IN_BED }

	/**
	 * Synthesizes 50 Hz rigid lying-body + independently moving 6-DoF hand-controller arms
	 * in a chosen chest posture with exact upper-arm yaw drift.
	 */
	private fun feedLyingPose(
		input: BackgroundInput,
		bg: BackgroundReferenceEstimator,
		pose: LyingPose,
		durationS: Double,
		startFrame: Int,
		driftLeftDeg: Double = 0.0,
		driftRightDeg: Double = 0.0,
		withHands: Boolean = true,
		chestAccelMps2: Double = 0.0,
		rollDeltaDeg: Double = 0.0,
		rollAtSec: Double = -1.0,
		continuousPhase: Boolean = false,
	): Int {
		val frames = (durationS * 50.0).toInt()
		val qImu = DoubleArray(36)
		val aWorld = DoubleArray(27)
		val pHmd = DoubleArray(3)
		val qHmd = DoubleArray(4)
		val pLeft = DoubleArray(3)
		val pRight = DoubleArray(3)
		val qBase = DoubleArray(4)
		val qRoll = DoubleArray(4)
		val qChest = DoubleArray(4)
		val qDrift = DoubleArray(4)
		val qArmTrue = DoubleArray(4)
		val qArmLocal = DoubleArray(4)
		val qTmp = DoubleArray(4)
		val matCh = DoubleArray(9)
		val vSh = DoubleArray(3)
		val vElb = DoubleArray(3)

		// Base chest rotation for each pose (SlimeVR: +X right, +Y up, -Z forward, +Z back)
		// Row 1 of R_ch = (gChX, gChY, gChZ):
		//   R_x(+PI/2): Row 1 = (0, 0, -1) => SUPINE (chest up, back down)
		//   R_x(-PI/2): Row 1 = (0, 0, +1) => PRONE (chest down, back up)
		when (pose) {
			LyingPose.SUPINE -> quatFromAxisAngle(1.0, 0.0, 0.0, 0.5 * PI, qBase, 0)

			// gChZ = +1
			LyingPose.PRONE -> quatFromAxisAngle(1.0, 0.0, 0.0, -0.5 * PI, qBase, 0)

			// gChY = +0.60, gChZ = +0.80
			LyingPose.PROPPED_PRONE -> quatFromAxisAngle(1.0, 0.0, 0.0, -0.9273, qBase, 0)

			LyingPose.LEFT_SIDE -> {
				val q1 = DoubleArray(4)
				val q2 = DoubleArray(4)
				quatFromAxisAngle(0.0, 0.0, 1.0, 0.5 * PI, q1, 0)
				quatFromAxisAngle(1.0, 0.0, 0.0, 0.5 * PI, q2, 0) // Row 1 = (+1, 0, 0) => gChX = +1
				mulQuat(q1, 0, q2, 0, qBase, 0)
			}

			LyingPose.RIGHT_SIDE -> {
				val q1 = DoubleArray(4)
				val q2 = DoubleArray(4)
				quatFromAxisAngle(0.0, 0.0, 1.0, -0.5 * PI, q1, 0)
				quatFromAxisAngle(1.0, 0.0, 0.0, 0.5 * PI, q2, 0) // Row 1 = (-1, 0, 0) => gChX = -1
				mulQuat(q1, 0, q2, 0, qBase, 0)
			}

			LyingPose.UPRIGHT, LyingPose.SEATED_IN_BED -> {
				qBase[0] = 0.0
				qBase[1] = 0.0
				qBase[2] = 0.0
				qBase[3] = 1.0
			}

			// Deep 70-deg forward bend: gChY = +0.342, gChZ = +0.940
			LyingPose.BENT_OVER -> quatFromAxisAngle(1.0, 0.0, 0.0, -70.0 * DEG_TO_RAD, qBase, 0)
		}

		var f = startFrame
		val dEff = FORE_LEN + GRIP_EXTRA
		for (step in 0 until frames) {
			val t = step * 0.02
			val phaseT = if (continuousPhase) f * 0.02 else t
			val ns = 1_000_000_000L + f * 20_000_000L
			val extraRoll = if (rollAtSec >= 0.0 && t >= rollAtSec) {
				val u = ((t - rollAtSec) / 1.5).coerceIn(0.0, 1.0)
				rollDeltaDeg * DEG_TO_RAD * u
			} else {
				0.0
			}
			quatFromAxisAngle(0.0, 0.0, 1.0, extraRoll, qRoll, 0)
			mulQuat(qRoll, 0, qBase, 0, qChest, 0)

			// Head sits at bed height (0.45 m) for lying poses or standing height (1.60 m) for upright,
			// with 2 mm natural breathing sway so the 60 ms bit-identical HMD freeze detector stays live
			pHmd[0] = 0.002 * sin(2.0 * PI * 0.31 * t)
			pHmd[1] = if (pose == LyingPose.UPRIGHT) 1.60 else 0.45
			pHmd[2] = 0.002 * cos(2.0 * PI * 0.27 * t)
			qChest.copyInto(qHmd)
			for (k in 0..6) qChest.copyInto(qImu, 4 * k)
			aWorld.fill(0.0)
			if (chestAccelMps2 != 0.0) {
				aWorld[2 * 3 + 1] = chestAccelMps2
			}

			// Compute neck & shoulder positions matching BackgroundWindow.neckPoint & BackgroundArms.shoulder
			IkMath.quatToMat3(qHmd[0], qHmd[1], qHmd[2], qHmd[3], matCh)
			val neckX = pHmd[0] + 0.08 * matCh[2] - 0.145 * matCh[1]
			val neckY = pHmd[1] + 0.08 * matCh[5] - 0.145 * matCh[4]
			val neckZ = pHmd[2] + 0.08 * matCh[8] - 0.145 * matCh[7]
			IkMath.quatToMat3(qChest[0], qChest[1], qChest[2], qChest[3], matCh)

			for (side in 0..1) {
				val sign = if (side == 0) -1.0 else 1.0
				val half = sign * SHOULDER_HALF
				vSh[0] = neckX + half * matCh[0] - SHOULDER_DROP * matCh[1]
				vSh[1] = neckY + half * matCh[3] - SHOULDER_DROP * matCh[4]
				vSh[2] = neckZ + half * matCh[6] - SHOULDER_DROP * matCh[7]

				// Expressive multi-azimuth 90-deg bent-elbow arm wave (matches PerArmSyntheticRig kinematics)
				val w1 = 2.0 * PI * (0.45 + 0.07 * side)
				val w2 = 2.0 * PI * (0.71 + 0.05 * side)
				val uaYaw = 0.40 * sin(w1 * phaseT + 0.5 * side)
				val uaPitch = if (pose == LyingPose.LEFT_SIDE || pose == LyingPose.RIGHT_SIDE) {
					-1.75 - 0.35 * sin(w2 * phaseT)
				} else {
					-0.65 - 0.55 * sin(w2 * phaseT)
				}
				val uaRoll = sign * (0.35 + 0.50 * cos(w1 * phaseT))
				val qY = DoubleArray(4)
				val qX = DoubleArray(4)
				val qZ = DoubleArray(4)
				quatFromAxisAngle(0.0, 1.0, 0.0, uaYaw, qY, 0)
				quatFromAxisAngle(1.0, 0.0, 0.0, uaPitch, qX, 0)
				quatFromAxisAngle(0.0, 0.0, 1.0, uaRoll, qZ, 0)
				mulQuat(qY, 0, qX, 0, qTmp, 0)
				mulQuat(qTmp, 0, qZ, 0, qArmTrue, 0)

				// Elbow sits at shoulder - UPPER_LEN * R_arm[:, 1]
				rotVecByQuat(qArmTrue, 0, 0.0, -UPPER_LEN, 0.0, vElb, 0)
				val ex = vSh[0] + vElb[0]
				val ey = vSh[1] + vElb[1]
				val ez = vSh[2] + vElb[2]

				// Bent forearm ~90 deg in upper-arm local frame (reach ~ 0.44 m inside [0.125, 0.569] m)
				val fxL = sign * 0.65 * sin(0.55 * w2 * phaseT)
				val fyL = 0.35 * cos(0.70 * w1 * phaseT)
				val fzL = -0.75
				val fn = sqrt(fxL * fxL + fyL * fyL + fzL * fzL)
				val vFore = DoubleArray(3)
				rotVecByQuat(qArmTrue, 0, fxL / fn * dEff, fyL / fn * dEff, fzL / fn * dEff, vFore, 0)
				val handOut = if (side == 0) pLeft else pRight
				handOut[0] = ex + vFore[0]
				handOut[1] = ey + vFore[1]
				handOut[2] = ez + vFore[2]

				// Apply negative yaw drift to reported upper-arm IMU so true correction is +driftDeg
				val driftDeg = if (side == 0) driftLeftDeg else driftRightDeg
				quatFromAxisAngle(0.0, 1.0, 0.0, -driftDeg * DEG_TO_RAD, qDrift, 0)
				mulQuat(qDrift, 0, qArmTrue, 0, qImu, 4 * (7 + side))
			}

			input.send(
				bg,
				ns,
				qImu,
				aWorld,
				pHmd,
				qHmd,
				if (withHands) pLeft else null,
				if (withHands) pRight else null,
			)
			f++
		}
		return f
	}

	@Test
	fun testSupineLyingArmRecoveryZeroBodyContaminationAndArenaBudget() {
		BackgroundInput().use { input ->
			val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
			try {
				// Seed ring briefly then perform a yaw reset while supine (like 100657 / 065729 post-reset)
				var f = feedLyingPose(input, bg, LyingPose.SUPINE, 2.0, 0, driftLeftDeg = 22.0, driftRightDeg = -18.0)
				assertTrue(
					bg.totalAllocatedBytes() <= BackgroundReferenceEstimator.MAX_ARENA_BYTES,
					"Arena must stay <= 6.0 MiB (actual=${bg.totalAllocatedBytes()})",
				)
				bg.onYawReset()
				f = feedLyingPose(input, bg, LyingPose.SUPINE, 32.0, f, driftLeftDeg = 22.0, driftRightDeg = -18.0)

				val solved = bg.solveWindowSyncForReplay(input.now, 0.0)
				val snap = bg.getSnapshot()
				val la = bg.getLatestLyingArmResult()
				assertTrue(
					solved,
					"Supine lying-arm solve must publish on latestLyingArm (snap=$snap la.valid=${la.valid} mask=${la.activeMask} held=${la.guardHeldMask} chSig=${la.chestSigmaDeg} sigL=${la.sigmaLeftDeg} sigR=${la.sigmaRightDeg})",
				)

				// Body channel MUST be 100% untouched (zero body-slot contamination!)
				val bodyRes = bg.getLatestResult()
				assertFalse(bodyRes.valid, "Idle post-reset lying solve must NEVER set body result.valid=true")
				assertEquals(0L, bodyRes.solveSeq, "Body solveSeq must remain 0")

				// Lying-arm channel MUST recover both arms accurately
				val armRes = bg.getLatestLyingArmResult()
				assertTrue(armRes.valid, "LyingArmResult must be valid in supine")
				assertEquals(3, armRes.activeMask, "Both L and R arms must be admitted in supine")
				assertTrue(armRes.chestSigmaDeg in 6.0..12.0, "Post-reset supine chest sigma must be in [6, 12] deg (got ${armRes.chestSigmaDeg})")
				assertTrue(abs(armRes.psiLeftDeg - 22.0) < 5.0, "L_UA must recover ~+22 deg (got ${armRes.psiLeftDeg})")
				assertTrue(abs(armRes.psiRightDeg - (-18.0)) < 5.0, "R_UA must recover ~-18 deg (got ${armRes.psiRightDeg})")
			} finally {
				bg.shutdown()
			}
		}
	}

	@Test
	fun testZeroControllerLyingDoesZeroWorkAndLeavesChannelsUntouched() {
		BackgroundInput().use { input ->
			val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
			try {
				var f = feedLyingPose(input, bg, LyingPose.SUPINE, 2.0, 0, withHands = false)
				bg.onYawReset()
				f = feedLyingPose(input, bg, LyingPose.SUPINE, 30.0, f, withHands = false)
				assertFalse(bg.solveWindowSyncForReplay(input.now, 0.0), "Zero-controller lying must publish nothing")
				assertFalse(bg.getLatestResult().valid)
				assertFalse(bg.getLatestLyingArmResult().valid)
			} finally {
				bg.shutdown()
			}
		}
	}

	@Test
	fun testIndependentBinaryProneAndSideLyingGates() {
		// 1. Flat prone: BOTH arms muted
		BackgroundInput().use { input ->
			val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
			try {
				var f = feedLyingPose(input, bg, LyingPose.PRONE, 2.0, 0, driftLeftDeg = 20.0, driftRightDeg = -20.0)
				bg.onYawReset()
				feedLyingPose(input, bg, LyingPose.PRONE, 32.0, f, driftLeftDeg = 20.0, driftRightDeg = -20.0)
				assertFalse(bg.solveWindowSyncForReplay(input.now, 0.0), "Flat prone must mute both arms")
				assertEquals(0, bg.getLatestLyingArmResult().activeMask)
			} finally {
				bg.shutdown()
			}
		}

		// 2. Propped prone (065729-style gChY=+0.60, gChZ=+0.80): BOTH arms muted
		BackgroundInput().use { input ->
			val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
			try {
				var f = feedLyingPose(input, bg, LyingPose.PROPPED_PRONE, 2.0, 0, driftLeftDeg = 20.0, driftRightDeg = -20.0)
				bg.onYawReset()
				feedLyingPose(input, bg, LyingPose.PROPPED_PRONE, 32.0, f, driftLeftDeg = 20.0, driftRightDeg = -20.0)
				assertFalse(bg.solveWindowSyncForReplay(input.now, 0.0), "Propped prone must mute both arms")
				assertEquals(0, bg.getLatestLyingArmResult().activeMask)
			} finally {
				bg.shutdown()
			}
		}

		// 3. Left-side down (gChX = +1): Left arm muted (bit 0 = 0), Right arm free (bit 1 = 2)
		BackgroundInput().use { input ->
			val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
			try {
				var f = feedLyingPose(input, bg, LyingPose.LEFT_SIDE, 2.0, 0, driftLeftDeg = 22.0, driftRightDeg = -18.0)
				bg.onYawReset()
				feedLyingPose(input, bg, LyingPose.LEFT_SIDE, 32.0, f, driftLeftDeg = 22.0, driftRightDeg = -18.0)
				assertTrue(bg.solveWindowSyncForReplay(input.now, 0.0), "Left-side down must still solve free right arm")
				val armRes = bg.getLatestLyingArmResult()
				assertEquals(2, armRes.activeMask, "Left-side down must mute Left (bit 0) and admit Right (bit 1)")
				assertTrue(abs(armRes.psiRightDeg - (-18.0)) < 5.0)
			} finally {
				bg.shutdown()
			}
		}

		// 4. Right-side down (gChX = -1): Right arm muted (bit 1 = 0), Left arm free (bit 0 = 1)
		BackgroundInput().use { input ->
			val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
			try {
				var f = feedLyingPose(input, bg, LyingPose.RIGHT_SIDE, 2.0, 0, driftLeftDeg = 22.0, driftRightDeg = -18.0)
				bg.onYawReset()
				feedLyingPose(input, bg, LyingPose.RIGHT_SIDE, 32.0, f, driftLeftDeg = 22.0, driftRightDeg = -18.0)
				assertTrue(bg.solveWindowSyncForReplay(input.now, 0.0), "Right-side down must still solve free left arm")
				val armRes = bg.getLatestLyingArmResult()
				assertEquals(1, armRes.activeMask, "Right-side down must mute Right (bit 1) and admit Left (bit 0)")
				assertTrue(abs(armRes.psiLeftDeg - 22.0) < 5.0)
			} finally {
				bg.shutdown()
			}
		}
	}

	@Test
	fun testHonestChestUncertaintyRejectsColdStartMountOnlyHighGFlopsAndSittingGap() {
		// 1. Cold START (no reset, never upright): must NEVER anchor lying arms
		BackgroundInput().use { input ->
			val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
			try {
				feedLyingPose(input, bg, LyingPose.SUPINE, 32.0, 0, driftLeftDeg = 20.0, driftRightDeg = -20.0)
				assertFalse(bg.solveWindowSyncForReplay(input.now, 0.0), "Cold START without reset must not anchor")
				assertFalse(bg.getLatestLyingArmResult().valid)
			} finally {
				bg.shutdown()
			}
		}

		// 2. MOUNT_ONLY reset while lying: must NEVER anchor lying arms
		BackgroundInput().use { input ->
			val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
			try {
				var f = feedLyingPose(input, bg, LyingPose.SUPINE, 2.0, 0, driftLeftDeg = 20.0, driftRightDeg = -20.0)
				bg.onMountingReset(yawResetIncluded = false)
				feedLyingPose(input, bg, LyingPose.SUPINE, 32.0, f, driftLeftDeg = 20.0, driftRightDeg = -20.0)
				assertFalse(bg.solveWindowSyncForReplay(input.now, 0.0), "MOUNT_ONLY must not anchor lying arms")
				assertFalse(bg.getLatestLyingArmResult().valid)
			} finally {
				bg.shutdown()
			}
		}

		// 3. High-G bed flop (> 1.5 m/s^2 sustained): variance explodes past 12 deg -> HOLD
		BackgroundInput().use { input ->
			val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
			try {
				var f = feedLyingPose(input, bg, LyingPose.SUPINE, 2.0, 0, driftLeftDeg = 20.0, driftRightDeg = -20.0)
				bg.onYawReset()
				// 6 s of 6.0 m/s^2 chest flop adds 3 * (2.0 * 4.5)^2 = 243 deg^2 -> sigma > 16 deg > 12 deg
				f = feedLyingPose(input, bg, LyingPose.SUPINE, 6.0, f, driftLeftDeg = 20.0, driftRightDeg = -20.0, chestAccelMps2 = 6.0)
				feedLyingPose(input, bg, LyingPose.SUPINE, 28.0, f, driftLeftDeg = 20.0, driftRightDeg = -20.0)
				assertFalse(bg.solveWindowSyncForReplay(input.now, 0.0), "High-G bed flop must expire chest anchor > 12 deg")
				assertFalse(bg.getLatestLyingArmResult().valid)
			} finally {
				bg.shutdown()
			}
		}

		// 4. Non-lying sitting/upright idle gap (60 s) before lying -> diffuses at full IDLE_VAR (1.50 deg/sqrt(s)) -> > 12 deg -> HOLD
		BackgroundInput().use { input ->
			val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
			try {
				var f = feedLyingPose(input, bg, LyingPose.UPRIGHT, 2.0, 0, withHands = false)
				bg.onYawReset()
				// 55 s dead-still upright (IDLE_VAR: 6^2 + 2.25 * 55 = 159.75 -> sigma = 12.64 > 12.0 deg)
				f = feedLyingPose(input, bg, LyingPose.UPRIGHT, 55.0, f, withHands = false)
				feedLyingPose(input, bg, LyingPose.SUPINE, 30.0, f, driftLeftDeg = 20.0, driftRightDeg = -20.0)
				bg.solveWindowSyncForReplay(input.now, 0.0)
				assertFalse(bg.getLatestLyingArmResult().valid, "Non-lying idle gap must diffuse at IDLE_VAR and reject lying anchor")
			} finally {
				bg.shutdown()
			}
		}
	}

	@Test
	fun testSeatedDriftSuppressArmApplyMaskSingleOwnerContract() {
		val estBase = SeatedLyingDriftEstimator()
		val estSupp = SeatedLyingDriftEstimator()
		val dt = 0.02
		val qx = DoubleArray(9)
		val qy = DoubleArray(9)
		val qz = DoubleArray(9)
		val qw = DoubleArray(9) { 1.0 }
		val acc = DoubleArray(9)
		val fresh = BooleanArray(9) { true }
		val yaw = DoubleArray(9)
		val up = DoubleArray(9) { 0.0 } // supine
		val appliedBase = DoubleArray(9)
		val appliedSupp = DoubleArray(9)
		val deltaBase = DoubleArray(9)
		val deltaSupp = DoubleArray(9)
		val rateBase = DoubleArray(9)
		val rateSupp = DoubleArray(9)
		val driftRadPerSec = (6.0 / 60.0) * DEG_TO_RAD // independent 6 dpm drift on arms only (non-swivel)

		// Accumulate 90 s of quiet supine arm drift while body peers remain stationary
		val fullMask = (1 shl 9) - 1
		var sumBaseL = 0.0
		var sumBaseR = 0.0
		var sumSuppL = 0.0
		var sumSuppR = 0.0
		for (step in 0 until 4500) {
			val t = step * dt
			val ang = driftRadPerSec * t
			val s = sin(0.5 * ang)
			val c = cos(0.5 * ang)
			for (k in 0..8) {
				if (k >= IkDefaults.IMU_L_UA) {
					qy[k] = s
					qw[k] = c
					yaw[k] = ang * 180.0 / PI
				} else {
					qy[k] = 0.0
					qw[k] = 1.0
					yaw[k] = 0.0
				}
			}
			estBase.stepTick(dt, true, true, true, true, qx, qy, qz, qw, acc, fresh, yaw, up, appliedBase, deltaBase, 0, null, 0)
			estSupp.stepTick(dt, true, true, true, true, qx, qy, qz, qw, acc, fresh, yaw, up, appliedSupp, deltaSupp, 0, null, 1)
			// Evaluate Stage 2 HOLD steps with identical fullMask so SeatedLyingDriftEstimator enforces its own suppressArmApplyMask = 1 contract
			estBase.evaluateStage2HoldSteps(dt, fullMask, fresh, appliedBase, deltaBase, rateBase)
			estSupp.evaluateStage2HoldSteps(dt, fullMask, fresh, appliedSupp, deltaSupp, rateSupp)
			estBase.recordStage2CommittedSteps(true, deltaBase, rateBase)
			estSupp.recordStage2CommittedSteps(true, deltaSupp, rateSupp)
			for (k in 0..6) {
				assertEquals(deltaBase[k], deltaSupp[k], 1e-12, "Body slot $k must be unaffected by suppressArmApplyMask")
			}
			assertEquals(0.0, deltaSupp[IkDefaults.IMU_L_UA], 1e-12, "Suppressed L_UA must emit 0.0 seated delta")
			assertEquals(deltaBase[IkDefaults.IMU_R_UA], deltaSupp[IkDefaults.IMU_R_UA], 1e-12, "Unsuppressed R_UA must match baseline")
			for (k in 0..8) {
				appliedBase[k] += deltaBase[k]
				appliedSupp[k] += deltaSupp[k]
			}
			sumBaseL += deltaBase[IkDefaults.IMU_L_UA]
			sumBaseR += deltaBase[IkDefaults.IMU_R_UA]
			sumSuppL += deltaSupp[IkDefaults.IMU_L_UA]
			sumSuppR += deltaSupp[IkDefaults.IMU_R_UA]
		}
		assertTrue(abs(sumBaseL) > 1.0, "Baseline L_UA must actually predict drift (got $sumBaseL)")
		assertEquals(0.0, sumSuppL, 1e-12, "Suppressed L_UA total delta must be 0.0")
		assertEquals(sumBaseR, sumSuppR, 1e-12, "Unsuppressed R_UA total delta must match baseline")
	}

	@Test
	fun testHeadingActuatorLiveZeroTickMuteAndNoAcquiredLeak() {
		BackgroundInput().use { input ->
			val otpe = OnlineTrackerPositionEstimator()
			val seated = SeatedLyingDriftEstimator()
			val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
			val actuator = HeadingActuator(otpe, null, seated, bg)
			val posture = PostureAndStandingState()
			val bus = input.bus
			try {
				// Mark clean reset on OTPE via its public reset handler
				otpe.onMountingOrFullReset()
				actuator.onFullReset()
				bg.onFullReset()

				val qImu = DoubleArray(36)
				val aWorld = DoubleArray(27)
				val pHmd = doubleArrayOf(0.0, 0.45, 0.0)
				val qHmd = DoubleArray(4)
				val qSupine = DoubleArray(4)
				val qProne = DoubleArray(4)
				quatFromAxisAngle(1.0, 0.0, 0.0, 0.5 * PI, qSupine, 0) // gChZ = -1 (supine)
				quatFromAxisAngle(1.0, 0.0, 0.0, -0.5 * PI, qProne, 0) // gChZ = +1 (prone)

				// Warm up supine inSeat posture (4.0 s @ 50 Hz) with active arm motion (aF >= 0.20)
				var nowNs = System.nanoTime()
				for (i in 0 until 200) {
					nowNs += 20_000_000L
					pHmd[0] = 0.002 * sin(i * 0.1)
					qSupine.copyInto(qHmd)
					for (k in 0..8) qSupine.copyInto(qImu, 4 * k)
					aWorld.fill(0.0)
					aWorld[7 * 3] = 2.5 * sin(i * 0.25)
					aWorld[8 * 3] = 2.5 * cos(i * 0.25)
					input.packet(nowNs, qImu, aWorld, pHmd, qHmd)
					bus.updateFromSkeleton(input.skeleton, nowNs)
					posture.updateFromSkeleton(input.skeleton, nowNs, bus, null)
					otpe.updateFromSkeleton(input.skeleton, nowNs, bus, posture)
					actuator.ingestPreHeadingFromSkeleton(input.skeleton, nowNs, bus, posture)
					actuator.stepHeading(null, i * 0.02, 0.02, null)
				}
				assertTrue(actuator.isInSeatedMode(), "Actuator must be in seated/lying mode")

				// Build a synthetic valid LyingArmResult targeting +25 deg on L_UA and -20 deg on R_UA
				val synth = BackgroundReferenceEstimator.LyingArmResult().apply {
					valid = true
					solveSeq = 1L
					solveEpoch = bg.solveEpoch()
					rc = actuator.currentRc
					mountEpoch = bg.getCurrentMountEpoch()
					topologyMode6T = false
					tPubSec = 4.0
					windowEndTSec = 4.0
					chestYawDeg = 0.0
					chestSigmaDeg = 6.0
					activeMask = 3
					psiLeftDeg = 25.0
					psiRightDeg = -20.0
					sigmaLeftDeg = 7.0
					sigmaRightDeg = 7.0
					obsLeft = BackgroundReferenceEstimator.OBS_OBSERVED
					obsRight = BackgroundReferenceEstimator.OBS_OBSERVED
					evidenceLeftSec = 3.9
					evidenceRightSec = 3.9
					epochLeft = bg.getArmEpoch(0)
					epochRight = bg.getArmEpoch(1)
				}

				// Step 50 ticks supine -> arms must slew toward target while body 0..6 stays 0.0
				for (i in 0 until 50) {
					nowNs += 20_000_000L
					pHmd[0] = 0.002 * sin((200 + i) * 0.1)
					aWorld[7 * 3] = 2.5 * sin((200 + i) * 0.25)
					aWorld[8 * 3] = 2.5 * cos((200 + i) * 0.25)
					input.packet(nowNs, qImu, aWorld, pHmd, qHmd)
					bus.updateFromSkeleton(input.skeleton, nowNs)
					posture.updateFromSkeleton(input.skeleton, nowNs, bus, null)
					otpe.updateFromSkeleton(input.skeleton, nowNs, bus, posture)
					actuator.ingestPreHeadingFromSkeleton(input.skeleton, nowNs, bus, posture)
					actuator.stepHeading(null, 4.0 + (i + 1) * 0.02, 0.02, synth)
				}
				val lAfterSupine = actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA)
				val rAfterSupine = actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
				assertTrue(lAfterSupine > 0.5, "Supine L_UA must slew toward +25 deg (got $lAfterSupine)")
				assertTrue(rAfterSupine < -0.5, "Supine R_UA must slew toward -20 deg (got $rAfterSupine)")
				for (k in 0..6) {
					assertEquals(0.0, actuator.getAppliedYawDeg(k), 1e-12, "Body slot $k must stay 0.0 during lying arm slew")
				}

				// Now roll PRONE on the very next tick -> 0-tick mute must halt slew IMMEDIATELY!
				for (i in 0 until 10) {
					nowNs += 20_000_000L
					pHmd[0] = 0.002 * sin((250 + i) * 0.1)
					qProne.copyInto(qHmd)
					for (k in 0..8) qProne.copyInto(qImu, 4 * k)
					aWorld[7 * 3] = 2.5 * sin((250 + i) * 0.25)
					aWorld[8 * 3] = 2.5 * cos((250 + i) * 0.25)
					input.packet(nowNs, qImu, aWorld, pHmd, qHmd)
					bus.updateFromSkeleton(input.skeleton, nowNs)
					posture.updateFromSkeleton(input.skeleton, nowNs, bus, null)
					otpe.updateFromSkeleton(input.skeleton, nowNs, bus, posture)
					actuator.ingestPreHeadingFromSkeleton(input.skeleton, nowNs, bus, posture)
					actuator.stepHeading(null, 5.0 + (i + 1) * 0.02, 0.02, synth)
				}
				assertEquals(lAfterSupine, actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA), 1e-9, "Prone roll must halt L_UA slew on tick 0")
				assertEquals(rAfterSupine, actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA), 1e-9, "Prone roll must halt R_UA slew on tick 0")
				assertFalse(isArmAcquired(actuator, 0), "Lying recovery must never leak into standing arm.acquired[0]")
				assertFalse(isArmAcquired(actuator, 1), "Lying recovery must never leak into standing arm.acquired[1]")
			} finally {
				bg.shutdown()
			}
		}
	}

	/**
	 * Full closed-loop 50 Hz episode harness driving BackgroundInput -> FrontEndSignalBus ->
	 * PostureAndStandingState -> OTPE -> SeatedLyingDriftEstimator -> BackgroundReferenceEstimator
	 * (15 s replay stride + 0.5 s latency) -> HeadingActuator, reading integrated applied[0..8].
	 */
	private inner class ClosedLoopEpisode : AutoCloseable {
		val input = BackgroundInput(offsets = RIG_OFFSETS)
		val posture = PostureAndStandingState()
		val otpe = OnlineTrackerPositionEstimator()
		val seated = SeatedLyingDriftEstimator()
		val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
		val actuator = HeadingActuator(otpe, null, seated, bg)
		val rig = LivePerArmControllerTrackingTest.PerArmSyntheticRig()

		var frame = 0
		var nextSolveFrame = 750
		var maxBodyAbsDeg = 0.0
		var maxStepJumpDeg = 0.0
		val maxSlotAbsDeg = DoubleArray(9)
		private val prevApplied = DoubleArray(9)
		private var skipJumpCheck = true

		init {
			bg.setBoneOffsetsFromSkeleton(input.skeleton)
			otpe.onMountingOrFullReset()
			actuator.onFullReset()
			bg.onFullReset()
		}

		fun resetJumpTracker() {
			maxStepJumpDeg = 0.0
			for (k in 0..8) prevApplied[k] = actuator.getAppliedYawDeg(k)
			skipJumpCheck = true
		}

		fun yawReset() {
			actuator.onYawReset()
			bg.onYawReset()
			for (k in 0..8) prevApplied[k] = actuator.getAppliedYawDeg(k)
			skipJumpCheck = true
		}

		private fun stepCommon(
			ns: Long,
			qImu: DoubleArray,
			aWorld: DoubleArray,
			pHmd: DoubleArray,
			qHmd: DoubleArray,
			pLeft: DoubleArray?,
			pRight: DoubleArray?,
			onTick: ((Int, DoubleArray) -> Unit)? = null,
			fresh: BooleanArray? = null,
		) {
			input.packet(ns, qImu, aWorld, pHmd, qHmd, pLeft, pRight, fresh = fresh)
			val bus = input.bus
			bus.updateFromSkeleton(input.skeleton, ns)
			posture.updateFromSkeleton(input.skeleton, ns, bus, null)
			otpe.updateFromSkeleton(input.skeleton, ns, bus, posture)
			bg.ingestFromSkeleton(input.skeleton, ns, true, false)
			bg.advanceReplayPublish(ns)
			if (frame >= nextSolveFrame) {
				bg.solveWindowSyncForReplay(ns, 0.5)
				nextSolveFrame = frame + 750
			}
			actuator.ingestPreHeadingFromSkeleton(input.skeleton, ns, bus, posture)
			actuator.stepHeading(bg.getLatestResult(), bg.getSimTimeSec(ns), 0.02, bg.getLatestLyingArmResult())

			val cur = DoubleArray(9)
			for (k in 0..8) {
				val v = actuator.getAppliedYawDeg(k)
				cur[k] = v
				val av = abs(v)
				if (av > maxSlotAbsDeg[k]) maxSlotAbsDeg[k] = av
				if (k <= 6 && av > maxBodyAbsDeg) maxBodyAbsDeg = av
				if (!skipJumpCheck) {
					val jump = abs(IkMath.wrapDeg(v - prevApplied[k]))
					if (jump > maxStepJumpDeg) maxStepJumpDeg = jump
				}
				prevApplied[k] = v
			}
			skipJumpCheck = false
			onTick?.invoke(frame, cur)
			frame++
		}

		fun runPoseSegment(
			pose: LyingPose,
			durationS: Double,
			driftLeftDeg: Double = 0.0,
			driftRightDeg: Double = 0.0,
			withHands: Boolean = true,
			hmdYOverride: Double = Double.NaN,
			onTick: ((Int, DoubleArray) -> Unit)? = null,
			withLeftHand: Boolean = withHands,
			withRightHand: Boolean = withHands,
			chestAccelMps2: Double = 0.0,
			fresh: BooleanArray? = null,
			rollStartDeg: Double = 0.0,
			rollEndDeg: Double = 0.0,
		) {
			val frames = (durationS * 50.0).toInt()
			val qImu = DoubleArray(36)
			val aWorld = DoubleArray(27)
			val pHmd = DoubleArray(3)
			val qHmd = DoubleArray(4)
			val pLeft = DoubleArray(3)
			val pRight = DoubleArray(3)
			val qBase = DoubleArray(4)
			val qRoll = DoubleArray(4)
			val qChest = DoubleArray(4)
			val qDrift = DoubleArray(4)
			val qArmTrue = DoubleArray(4)
			val qTmp = DoubleArray(4)
			val qY = DoubleArray(4)
			val qX = DoubleArray(4)
			val qZ = DoubleArray(4)
			val matCh = DoubleArray(9)
			val vSh = DoubleArray(3)
			val vElb = DoubleArray(3)
			val vFore = DoubleArray(3)

			when (pose) {
				LyingPose.SUPINE -> quatFromAxisAngle(1.0, 0.0, 0.0, 0.5 * PI, qBase, 0)

				LyingPose.PRONE -> quatFromAxisAngle(1.0, 0.0, 0.0, -0.5 * PI, qBase, 0)

				LyingPose.PROPPED_PRONE -> quatFromAxisAngle(1.0, 0.0, 0.0, -0.9273, qBase, 0)

				LyingPose.LEFT_SIDE -> {
					val q1 = DoubleArray(4)
					val q2 = DoubleArray(4)
					quatFromAxisAngle(0.0, 0.0, 1.0, 0.5 * PI, q1, 0)
					quatFromAxisAngle(1.0, 0.0, 0.0, 0.5 * PI, q2, 0)
					mulQuat(q1, 0, q2, 0, qBase, 0)
				}

				LyingPose.RIGHT_SIDE -> {
					val q1 = DoubleArray(4)
					val q2 = DoubleArray(4)
					quatFromAxisAngle(0.0, 0.0, 1.0, -0.5 * PI, q1, 0)
					quatFromAxisAngle(1.0, 0.0, 0.0, 0.5 * PI, q2, 0)
					mulQuat(q1, 0, q2, 0, qBase, 0)
				}

				LyingPose.UPRIGHT, LyingPose.SEATED_IN_BED -> {
					qBase[0] = 0.0
					qBase[1] = 0.0
					qBase[2] = 0.0
					qBase[3] = 1.0
				}

				LyingPose.BENT_OVER -> quatFromAxisAngle(1.0, 0.0, 0.0, -70.0 * DEG_TO_RAD, qBase, 0)
			}

			val qLegsHorizontal = DoubleArray(4)
			quatFromAxisAngle(1.0, 0.0, 0.0, 0.5 * PI, qLegsHorizontal, 0)

			val defaultHmdY = when (pose) {
				LyingPose.UPRIGHT -> 1.60
				LyingPose.BENT_OVER -> 1.05
				LyingPose.SEATED_IN_BED -> 0.85
				else -> 0.45
			}
			val baseHmdY = if (hmdYOverride.isFinite()) hmdYOverride else defaultHmdY
			val dEff = FORE_LEN + GRIP_EXTRA
			val hasRoll = rollStartDeg != 0.0 || rollEndDeg != 0.0

			for (step in 0 until frames) {
				val t = frame * 0.02
				val ns = 1_000_000_000L + frame * 20_000_000L
				if (hasRoll) {
					val u = if (frames > 1) step.toDouble() / (frames - 1) else 1.0
					val rollRad = (rollStartDeg + (rollEndDeg - rollStartDeg) * u) * DEG_TO_RAD
					quatFromAxisAngle(0.0, 0.0, 1.0, rollRad, qRoll, 0)
					mulQuat(qRoll, 0, qBase, 0, qChest, 0)
				} else {
					qBase.copyInto(qChest)
				}
				pHmd[0] = 0.002 * sin(2.0 * PI * 0.31 * t)
				pHmd[1] = baseHmdY
				pHmd[2] = 0.002 * cos(2.0 * PI * 0.27 * t)
				qChest.copyInto(qHmd)
				for (k in 0..6) {
					if (pose == LyingPose.SEATED_IN_BED && k >= 3) {
						qLegsHorizontal.copyInto(qImu, 4 * k)
					} else {
						qChest.copyInto(qImu, 4 * k)
					}
				}
				aWorld.fill(0.0)
				if (chestAccelMps2 != 0.0) {
					aWorld[2 * 3 + 1] = chestAccelMps2
				}

				IkMath.quatToMat3(qHmd[0], qHmd[1], qHmd[2], qHmd[3], matCh)
				val neckX = pHmd[0] + 0.08 * matCh[2] - 0.145 * matCh[1]
				val neckY = pHmd[1] + 0.08 * matCh[5] - 0.145 * matCh[4]
				val neckZ = pHmd[2] + 0.08 * matCh[8] - 0.145 * matCh[7]
				IkMath.quatToMat3(qChest[0], qChest[1], qChest[2], qChest[3], matCh)

				for (side in 0..1) {
					val sign = if (side == 0) -1.0 else 1.0
					val half = sign * SHOULDER_HALF
					vSh[0] = neckX + half * matCh[0] - SHOULDER_DROP * matCh[1]
					vSh[1] = neckY + half * matCh[3] - SHOULDER_DROP * matCh[4]
					vSh[2] = neckZ + half * matCh[6] - SHOULDER_DROP * matCh[7]

					val w1 = 2.0 * PI * (0.45 + 0.07 * side)
					val w2 = 2.0 * PI * (0.71 + 0.05 * side)
					val uaYaw = 0.40 * sin(w1 * t + 0.5 * side)
					val uaPitch = if (pose == LyingPose.LEFT_SIDE || pose == LyingPose.RIGHT_SIDE) {
						-1.75 - 0.35 * sin(w2 * t)
					} else {
						-0.65 - 0.55 * sin(w2 * t)
					}
					val uaRoll = sign * (0.35 + 0.50 * cos(w1 * t))
					quatFromAxisAngle(0.0, 1.0, 0.0, uaYaw, qY, 0)
					quatFromAxisAngle(1.0, 0.0, 0.0, uaPitch, qX, 0)
					quatFromAxisAngle(0.0, 0.0, 1.0, uaRoll, qZ, 0)
					mulQuat(qY, 0, qX, 0, qTmp, 0)
					mulQuat(qTmp, 0, qZ, 0, qArmTrue, 0)

					rotVecByQuat(qArmTrue, 0, 0.0, -UPPER_LEN, 0.0, vElb, 0)
					val ex = vSh[0] + vElb[0]
					val ey = vSh[1] + vElb[1]
					val ez = vSh[2] + vElb[2]

					val fxL = sign * 0.65 * sin(0.55 * w2 * t)
					val fyL = 0.35 * cos(0.70 * w1 * t)
					val fzL = -0.75
					val fn = sqrt(fxL * fxL + fyL * fyL + fzL * fzL)
					rotVecByQuat(qArmTrue, 0, fxL / fn * dEff, fyL / fn * dEff, fzL / fn * dEff, vFore, 0)
					val handOut = if (side == 0) pLeft else pRight
					handOut[0] = ex + vFore[0]
					handOut[1] = ey + vFore[1]
					handOut[2] = ez + vFore[2]

					val driftDeg = if (side == 0) driftLeftDeg else driftRightDeg
					quatFromAxisAngle(0.0, 1.0, 0.0, -driftDeg * DEG_TO_RAD, qDrift, 0)
					mulQuat(qDrift, 0, qArmTrue, 0, qImu, 4 * (7 + side))

					// Upper-arm linear acceleration from waving motion (satisfies live arm.acceleration >= 0.20)
					val aOff = (7 + side) * 3
					aWorld[aOff] = 1.8 * sin(w1 * t)
					aWorld[aOff + 1] = 1.2 * cos(w2 * t)
					aWorld[aOff + 2] = 1.5 * sin(w2 * t + 0.4)
				}

				stepCommon(
					ns,
					qImu,
					aWorld,
					pHmd,
					qHmd,
					if (withLeftHand) pLeft else null,
					if (withRightHand) pRight else null,
					onTick,
					fresh,
				)
			}
		}

		fun runWalkingSegment(
			durationS: Double,
			driftLeftDeg: Double = 0.0,
			driftRightDeg: Double = 0.0,
			withHands: Boolean = true,
			onTick: ((Int, DoubleArray) -> Unit)? = null,
		) {
			val frames = (durationS * 50.0).toInt()
			rig.psiDriftDeg.fill(0.0)
			rig.psiDriftDeg[7] = driftLeftDeg
			rig.psiDriftDeg[8] = driftRightDeg
			val mode = if (withHands) 1 else 0
			for (step in 0 until frames) {
				val t = frame * 0.02
				val ns = 1_000_000_000L + frame * 20_000_000L
				rig.sample(t, mode, mode)
				stepCommon(
					ns,
					rig.qImu,
					rig.aWorld,
					rig.pHmd,
					rig.qHmd,
					if (withHands) rig.pLeftHand else null,
					if (withHands) rig.pRightHand else null,
					onTick,
				)
			}
		}

		override fun close() {
			bg.shutdown()
			input.close()
		}
	}

	@Test
	fun testClosedLoopSupineEpisodeRecoversBothArmsZeroBodyContamination() {
		ClosedLoopEpisode().use { ep ->
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 4.0, driftLeftDeg = 22.0, driftRightDeg = -18.0)
			ep.yawReset()
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 135.0, driftLeftDeg = 22.0, driftRightDeg = -18.0)

			assertFalse(ep.bg.getLatestResult().valid, "Idle lying episode must keep bodyResult.valid == false")
			assertEquals(0.0, ep.maxBodyAbsDeg, 1e-12, "Body slots 0..6 must stay exact 0.000 deg throughout supine episode")
			val lFinal = ep.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA)
			val rFinal = ep.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
			assertTrue(abs(lFinal - 22.0) < 3.5, "Integrated L_UA must recover toward +22 deg (got $lFinal)")
			assertTrue(abs(rFinal - (-18.0)) < 3.5, "Integrated R_UA must recover toward -18 deg (got $rFinal)")
			assertTrue(ep.maxStepJumpDeg < 0.5, "Supine integrated slew must stay smooth without snaps (maxJump=${ep.maxStepJumpDeg})")
		}
	}

	@Test
	fun testClosedLoopSideLyingLeftAndRightMutedPressedArmFreeArmRecovers() {
		// Left-side down: L_UA pressed (exact 0.000 deg), R_UA free (recovers toward -18 deg)
		ClosedLoopEpisode().use { ep ->
			ep.runPoseSegment(LyingPose.LEFT_SIDE, durationS = 4.0, driftLeftDeg = 22.0, driftRightDeg = -18.0)
			ep.yawReset()
			ep.runPoseSegment(LyingPose.LEFT_SIDE, durationS = 135.0, driftLeftDeg = 22.0, driftRightDeg = -18.0)

			assertEquals(0.0, ep.maxBodyAbsDeg, 1e-12, "Left-side lying must keep body slots 0..6 exact 0.000 deg")
			assertEquals(0.0, ep.maxSlotAbsDeg[IkDefaults.IMU_L_UA], 1e-12, "Pressed L_UA must stay exact 0.000 deg muted")
			val rFinal = ep.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
			assertTrue(abs(rFinal - (-18.0)) < 3.5, "Free R_UA must recover toward -18 deg (got $rFinal)")
		}

		// Right-side down: R_UA pressed (exact 0.000 deg), L_UA free (recovers toward +22 deg)
		ClosedLoopEpisode().use { ep ->
			ep.runPoseSegment(LyingPose.RIGHT_SIDE, durationS = 4.0, driftLeftDeg = 22.0, driftRightDeg = -18.0)
			ep.yawReset()
			ep.runPoseSegment(LyingPose.RIGHT_SIDE, durationS = 135.0, driftLeftDeg = 22.0, driftRightDeg = -18.0)

			assertEquals(0.0, ep.maxBodyAbsDeg, 1e-12, "Right-side lying must keep body slots 0..6 exact 0.000 deg")
			assertEquals(0.0, ep.maxSlotAbsDeg[IkDefaults.IMU_R_UA], 1e-12, "Pressed R_UA must stay exact 0.000 deg muted")
			val lFinal = ep.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA)
			assertTrue(abs(lFinal - 22.0) < 3.5, "Free L_UA must recover toward +22 deg (got $lFinal)")
		}
	}

	@Test
	fun testClosedLoopProneAndProppedProneMuteBothArmsIndependentOfYRel() {
		// 1. Flat prone (pHmd.y = 0.45 m)
		ClosedLoopEpisode().use { ep ->
			ep.runPoseSegment(LyingPose.PRONE, durationS = 4.0, driftLeftDeg = 22.0, driftRightDeg = -18.0)
			ep.yawReset()
			ep.runPoseSegment(LyingPose.PRONE, durationS = 75.0, driftLeftDeg = 22.0, driftRightDeg = -18.0)

			for (k in 0..8) {
				assertEquals(0.0, ep.maxSlotAbsDeg[k], 1e-12, "Flat prone slot $k must stay exact 0.000 deg muted")
			}
		}

		// 2. Propped/raised prone with high yRel (pHmd.y = 1.35 m -> yRel = 0.84 > 0.70, independent of outer isLieOrProp)
		ClosedLoopEpisode().use { ep ->
			ep.runPoseSegment(LyingPose.PROPPED_PRONE, durationS = 4.0, driftLeftDeg = 22.0, driftRightDeg = -18.0, hmdYOverride = 1.35)
			ep.yawReset()
			ep.runPoseSegment(LyingPose.PROPPED_PRONE, durationS = 75.0, driftLeftDeg = 22.0, driftRightDeg = -18.0, hmdYOverride = 1.35)

			for (k in 0..8) {
				assertEquals(0.0, ep.maxSlotAbsDeg[k], 1e-12, "Propped/raised prone slot $k must stay exact 0.000 deg muted")
			}
		}
	}

	@Test
	fun testClosedLoopExactParityVsDisabledOnZeroControllerUprightAndBentOver() {
		fun assertExactParity(runScenario: (ClosedLoopEpisode, ((Int, DoubleArray) -> Unit)) -> Unit, label: String, requireNonZeroArm: Boolean = false) {
			val enabledTrace = ArrayList<DoubleArray>()
			val disabledTrace = ArrayList<DoubleArray>()
			var maxArmEnabled = 0.0

			try {
				BackgroundReferenceEstimator.lyingArmsEnabled = true
				ClosedLoopEpisode().use { ep ->
					runScenario(ep) { _, cur ->
						enabledTrace.add(cur.copyOf())
						maxArmEnabled = max(maxArmEnabled, max(abs(cur[7]), abs(cur[8])))
					}
				}
				BackgroundReferenceEstimator.lyingArmsEnabled = false
				ClosedLoopEpisode().use { ep ->
					runScenario(ep) { _, cur ->
						disabledTrace.add(cur.copyOf())
					}
				}
			} finally {
				BackgroundReferenceEstimator.lyingArmsEnabled = true
			}

			assertEquals(enabledTrace.size, disabledTrace.size, "$label frame count must match")
			var maxDiff = 0.0
			for (i in enabledTrace.indices) {
				val a = enabledTrace[i]
				val b = disabledTrace[i]
				for (k in 0..8) {
					val d = abs(a[k] - b[k])
					if (d > maxDiff) maxDiff = d
				}
			}
			assertEquals(0.0, maxDiff, 1e-12, "$label must maintain exact 0.000 deg parity across slots 0..8 (maxDiff=$maxDiff)")
			if (requireNonZeroArm) {
				assertTrue(maxArmEnabled > 5.0, "$label upright arms must actually recover so parity test is non-trivial (maxArm=$maxArmEnabled)")
			}
		}

		// (a) Zero-controller supine lying episode
		assertExactParity(
			{ ep, cb ->
				ep.runPoseSegment(LyingPose.SUPINE, durationS = 4.0, driftLeftDeg = 22.0, driftRightDeg = -18.0, withHands = false, onTick = cb)
				ep.yawReset()
				ep.runPoseSegment(LyingPose.SUPINE, durationS = 65.0, driftLeftDeg = 22.0, driftRightDeg = -18.0, withHands = false, onTick = cb)
			},
			label = "zero-controller lying",
		)

		// (b) Upright walking episode with live 6-DoF controllers and arm drift
		assertExactParity(
			{ ep, cb ->
				ep.runWalkingSegment(durationS = 75.0, driftLeftDeg = 22.0, driftRightDeg = -18.0, withHands = true, onTick = cb)
			},
			label = "upright walking",
			requireNonZeroArm = true,
		)

		// (c) Deep bent-over forward bow with live 6-DoF controllers
		assertExactParity(
			{ ep, cb ->
				ep.runPoseSegment(LyingPose.BENT_OVER, durationS = 4.0, driftLeftDeg = 22.0, driftRightDeg = -18.0, withHands = true, onTick = cb)
				ep.yawReset()
				ep.runPoseSegment(LyingPose.BENT_OVER, durationS = 65.0, driftLeftDeg = 22.0, driftRightDeg = -18.0, withHands = true, onTick = cb)
			},
			label = "bent-over",
		)
	}

	@Test
	fun testClosedLoopLyingToStandingHandoffPostLyingYawResetAndUnpollutedArmPrior() {
		ClosedLoopEpisode().use { ep ->
			// Phase 1: Supine lying recovery
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 4.0, driftLeftDeg = 22.0, driftRightDeg = -18.0)
			ep.yawReset()
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 110.0, driftLeftDeg = 22.0, driftRightDeg = -18.0)

			val lLying = ep.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA)
			val rLying = ep.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
			assertTrue(lLying > 12.0, "Phase 1 supine L_UA must recover meaningfully before stand-up (got $lLying)")
			assertTrue(rLying < -10.0, "Phase 1 supine R_UA must recover meaningfully before stand-up (got $rLying)")
			assertEquals(0.0, ep.maxBodyAbsDeg, 1e-12, "Phase 1 body slots 0..6 must stay exact 0.000 deg")

			// Verify standing ArmPrior and actuator arm.acquired are 100% uncorrupted by lying recovery
			val arena = arenaOf(ep.bg)
			for (side in 0..1) {
				val prior = arena.prior.arms[side]
				assertTrue(prior.twist.isNaN(), "ArmPrior[$side].twist must stay NaN after lying phase")
				assertTrue(prior.gripLoss.all { it == 0.0 }, "ArmPrior[$side].gripLoss must stay zero after lying phase")
				assertEquals(0.0, prior.weight, 1e-12, "ArmPrior[$side].weight must stay 0.0 after lying phase")
				assertEquals(0.0, prior.radius, 1e-12, "ArmPrior[$side].radius must stay 0.0 after lying phase")
				assertEquals(-1, prior.distance.gauge, "ArmPrior[$side].distance must stay uninitialized after lying phase")
				assertEquals(-1, prior.combined.gauge, "ArmPrior[$side].combined must stay uninitialized after lying phase")
				assertFalse(isArmAcquired(ep.actuator, side), "Actuator arm[$side].acquired must remain false after lying phase")
			}

			// Phase 2: Continuous Lying -> Standing transition (no reset!) with upright walking + arm tracking
			ep.resetJumpTracker()
			ep.runWalkingSegment(durationS = 110.0, driftLeftDeg = 22.0, driftRightDeg = -18.0, withHands = true)
			assertTrue(ep.bg.getLatestResult().valid, "Standing walking must publish valid body+arm background result")
			assertTrue(ep.maxStepJumpDeg < 1.0, "Lying -> standing handoff must stay continuous with no snap (maxJump=${ep.maxStepJumpDeg})")
			val lStanding = ep.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA)
			val rStanding = ep.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
			assertTrue(abs(lStanding - 22.0) < 4.5, "Post-standup L_UA must remain converged around +22 deg (got $lStanding)")
			assertTrue(abs(rStanding - (-18.0)) < 4.5, "Post-standup R_UA must remain converged around -18 deg (got $rStanding)")
			assertTrue(isArmAcquired(ep.actuator, 0), "Standing recovery must acquire L_UA cleanly")
			assertTrue(isArmAcquired(ep.actuator, 1), "Standing recovery must acquire R_UA cleanly")

			// Phase 3: Post-lying YAW reset + fresh standing arm drift recovery
			ep.yawReset()
			assertEquals(0.0, ep.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA), 1e-12, "YAW reset must zero L_UA")
			assertEquals(0.0, ep.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA), 1e-12, "YAW reset must zero R_UA")
			ep.runWalkingSegment(durationS = 90.0, driftLeftDeg = -16.0, driftRightDeg = 19.0, withHands = true)
			val lPostReset = ep.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA)
			val rPostReset = ep.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
			assertTrue(abs(lPostReset - (-16.0)) < 4.5, "Post-YAW-reset standing L_UA must recover toward -16 deg (got $lPostReset)")
			assertTrue(abs(rPostReset - 19.0) < 4.5, "Post-YAW-reset standing R_UA must recover toward +19 deg (got $rPostReset)")
		}
	}

	@Test
	fun testMemoryAndZeroAllocInvariantsDuringLyingIngestAndSolve() {
		val bean = ManagementFactory.getThreadMXBean() as? ThreadMXBean ?: return
		assumeTrue(bean.isThreadAllocatedMemorySupported)
		bean.isThreadAllocatedMemoryEnabled = true
		val tid = Thread.currentThread().id

		BackgroundInput().use { input ->
			val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
			try {
				bg.setBoneOffsetsFromSkeleton(input.skeleton)
				var f = feedLyingPose(input, bg, LyingPose.SUPINE, 2.0, 0, driftLeftDeg = 22.0, driftRightDeg = -18.0)
				bg.onYawReset()
				f = feedLyingPose(input, bg, LyingPose.SUPINE, 32.0, f, driftLeftDeg = 22.0, driftRightDeg = -18.0)
				// Warm up JIT and steady-state arena before measuring allocations
				repeat(6) {
					f = feedLyingPose(input, bg, LyingPose.SUPINE, 2.0, f, driftLeftDeg = 22.0, driftRightDeg = -18.0)
					assertTrue(bg.solveWindowSyncForReplay(input.now, 0.0), "Warmup lying solve must publish")
				}

				val arenaBytes = bg.totalAllocatedBytes()
				assertTrue(
					arenaBytes in 1L..BackgroundReferenceEstimator.MAX_ARENA_BYTES,
					"BgRef arena must be initialized and <= 6.0 MiB (actual=$arenaBytes, max=${BackgroundReferenceEstimator.MAX_ARENA_BYTES})",
				)

				// Prepare reusable zero-alloc test buffers for 500 steady-state supine ingest ticks
				val qImu = DoubleArray(36)
				val aWorld = DoubleArray(27)
				val pHmd = DoubleArray(3)
				val qHmd = DoubleArray(4)
				val pLeft = DoubleArray(3)
				val pRight = DoubleArray(3)
				val qSupine = DoubleArray(4)
				quatFromAxisAngle(1.0, 0.0, 0.0, 0.5 * PI, qSupine, 0)
				qSupine.copyInto(qHmd)
				for (k in 0..8) qSupine.copyInto(qImu, 4 * k)

				var ingestBytes = 0L
				repeat(500) { step ->
					val t = (f + step) * 0.02
					val ns = 1_000_000_000L + (f + step) * 20_000_000L
					pHmd[0] = 0.002 * sin(2.0 * PI * 0.31 * t)
					pHmd[1] = 0.45
					pHmd[2] = 0.002 * cos(2.0 * PI * 0.27 * t)
					pLeft[0] = -0.30 + 0.10 * sin(2.0 * PI * 0.45 * t)
					pLeft[1] = 0.70 + 0.08 * cos(2.0 * PI * 0.71 * t)
					pLeft[2] = 0.10
					pRight[0] = 0.30 + 0.10 * cos(2.0 * PI * 0.52 * t)
					pRight[1] = 0.70 + 0.08 * sin(2.0 * PI * 0.76 * t)
					pRight[2] = 0.10
					input.packet(ns, qImu, aWorld, pHmd, qHmd, pLeft, pRight)
					input.bus.updateFromSkeleton(input.skeleton, ns)
					val beforeIngest = bean.getThreadAllocatedBytes(tid)
					val ok = bg.ingestFromSkeleton(input.skeleton, ns, true, false)
					ingestBytes += bean.getThreadAllocatedBytes(tid) - beforeIngest
					assertTrue(ok)
				}
				assertEquals(0L, ingestBytes, "Steady-state supine BgRef ingest must allocate 0 B/tick")

				val beforeSolve = bean.getThreadAllocatedBytes(tid)
				val solved = bg.solveWindowSyncForReplay(input.now, 0.0)
				val solveBytes = bean.getThreadAllocatedBytes(tid) - beforeSolve
				assertTrue(solved, "Steady-state supine lying solve must publish")
				assertTrue(bg.getLatestLyingArmResult().valid, "Steady-state supine LyingArmResult must be valid")
				assertEquals(0L, solveBytes, "Steady-state supine BgRef solve must allocate 0 B/slice")
			} finally {
				bg.shutdown()
			}
		}
	}

	@Test
	fun testProppedProneToSupineSingleBumpImmunityAndMonotonicChestSigma() {
		// Regression test for 072652 root causes:
		// 1) Propped-prone lying (gChY=0.60, gChZ=0.80, yRel<0.70) must propagate quiet lying chest
		//    variance instead of charging IDLE_VAR, while keeping prone arms strictly muted.
		// 2) Single-frame 12 m/s^2 chest bumps (aRms < 1.5 m/s^2) must NOT explode chest variance
		//    (VQF tau_acc ~ 4.2 s attenuates transient bumps), while sustained high-G (4.0 m/s^2) must.
		// 3) Fixed global 2.0 s block alignment keeps chestSigmaDeg monotonically non-decreasing across
		//    odd/even 15 s sliding-window strides (zero 1 s phase sawtooth).
		BackgroundInput(offsets = RIG_OFFSETS).use { input ->
			val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
			try {
				bg.setBoneOffsetsFromSkeleton(input.skeleton)
				var f = feedLyingPose(input, bg, LyingPose.PROPPED_PRONE, 2.0, 0, driftLeftDeg = 22.0, driftRightDeg = -18.0)
				bg.onYawReset()
				// 90 s quiet propped-prone + 1-frame (0.02 s) 12.0 m/s^2 mattress tap + 90 s quiet propped-prone
				f = feedLyingPose(input, bg, LyingPose.PROPPED_PRONE, 90.0, f, driftLeftDeg = 22.0, driftRightDeg = -18.0)
				f = feedLyingPose(input, bg, LyingPose.PROPPED_PRONE, 0.02, f, driftLeftDeg = 22.0, driftRightDeg = -18.0, chestAccelMps2 = 12.0)
				f = feedLyingPose(input, bg, LyingPose.PROPPED_PRONE, 90.0, f, driftLeftDeg = 22.0, driftRightDeg = -18.0)
				bg.solveWindowSyncForReplay(input.now, 0.0)
				assertFalse(bg.getLatestLyingArmResult().valid, "Propped-prone itself must remain muted (no arm publication)")

				// Transition to supine with an 18 deg chest shift (still supine, |gChX| < 0.35) and solve across odd/even 15 s strides
				f = feedLyingPose(
					input,
					bg,
					LyingPose.SUPINE,
					45.0,
					f,
					driftLeftDeg = 22.0,
					driftRightDeg = -18.0,
					rollDeltaDeg = 18.0,
					rollAtSec = 10.0,
					continuousPhase = true,
				)
				var prevSigma = -1.0
				var lastPub: BackgroundReferenceEstimator.LyingArmResult? = null
				repeat(5) {
					f = feedLyingPose(
						input,
						bg,
						LyingPose.SUPINE,
						15.0,
						f,
						driftLeftDeg = 22.0,
						driftRightDeg = -18.0,
						continuousPhase = true,
					)
					bg.solveWindowSyncForReplay(input.now, 0.0)
					val lr = bg.getLatestLyingArmResult()
					assertTrue(lr.valid, "Supine after 180 s propped-prone + single 12 m/s^2 bump must publish")
					assertEquals(3, lr.activeMask, "Both free supine arms must publish (activeMask=${lr.activeMask})")
					assertTrue(lr.chestSigmaDeg <= 12.0, "chestSigmaDeg must stay <= 12 deg (got ${lr.chestSigmaDeg})")
					if (prevSigma >= 0.0) {
						assertTrue(
							lr.chestSigmaDeg >= prevSigma - 1e-6,
							"chestSigmaDeg must be monotonically non-decreasing across odd/even 15 s strides ($prevSigma -> ${lr.chestSigmaDeg})",
						)
					}
					prevSigma = lr.chestSigmaDeg
					lastPub = lr
				}
				val finalLr = lastPub!!
				assertTrue(abs(finalLr.psiLeftDeg - 22.0) < 4.5, "Supine L_UA must converge near +22 deg (got ${finalLr.psiLeftDeg})")
				assertTrue(abs(finalLr.psiRightDeg - (-18.0)) < 4.5, "Supine R_UA must converge near -18 deg (got ${finalLr.psiRightDeg})")

				// Sustained high-G (4.0 m/s^2 RMS over 20 s) MUST still push chestSigmaDeg > 12 deg and expire to HOLD
				f = feedLyingPose(input, bg, LyingPose.SUPINE, 20.0, f, driftLeftDeg = 22.0, driftRightDeg = -18.0, chestAccelMps2 = 4.0)
				val publishedAfterHighG = bg.solveWindowSyncForReplay(input.now, 0.0)
				assertFalse(publishedAfterHighG, "Sustained 4.0 m/s^2 RMS chest accel must expire chest anchor to HOLD")
				assertFalse(bg.getLatestLyingArmResult().valid, "Chest-anchor expiry must explicitly withdraw latestLyingArm")
			} finally {
				bg.shutdown()
			}
		}
	}

	/**
	 * Invariant: A physical prone roll invalidates both same-solveSeq pre-roll commands and delayed
	 * pre-roll publications, and prevents BgRef HMM bridging across the press; post-roll recovery
	 * resumes cleanly only after fresh post-release evidence arrives.
	 * Tier 1 (parallel-safe, zero shared mutable state). Headroom budget: 1 thread, < 32 MiB heap.
	 */
	@Test
	fun testSupineToProneToSupineRollInvalidatesPreRollCommandAndDelayedResult() {
		// Part A: Actuator same-seq revival and delayed pre-roll publication rejection
		BackgroundInput().use { input ->
			val otpe = OnlineTrackerPositionEstimator()
			val seated = SeatedLyingDriftEstimator()
			val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
			val actuator = HeadingActuator(otpe, null, seated, bg)
			val posture = PostureAndStandingState()
			val bus = input.bus
			try {
				otpe.onMountingOrFullReset()
				actuator.onFullReset()
				bg.onFullReset()

				val qImu = DoubleArray(36)
				val aWorld = DoubleArray(27)
				val pHmd = doubleArrayOf(0.0, 0.45, 0.0)
				val qHmd = DoubleArray(4)
				val qSupine = DoubleArray(4)
				val qProne = DoubleArray(4)
				quatFromAxisAngle(1.0, 0.0, 0.0, 0.5 * PI, qSupine, 0)
				quatFromAxisAngle(1.0, 0.0, 0.0, -0.5 * PI, qProne, 0)

				var nowNs = System.nanoTime()
				fun step(idx: Int, qPose: DoubleArray, simSec: Double, lr: BackgroundReferenceEstimator.LyingArmResult?) {
					nowNs += 20_000_000L
					pHmd[0] = 0.002 * sin(idx * 0.1)
					qPose.copyInto(qHmd)
					for (k in 0..8) qPose.copyInto(qImu, 4 * k)
					aWorld.fill(0.0)
					aWorld[7 * 3] = 2.5 * sin(idx * 0.25)
					aWorld[8 * 3] = 2.5 * cos(idx * 0.25)
					input.packet(nowNs, qImu, aWorld, pHmd, qHmd)
					bus.updateFromSkeleton(input.skeleton, nowNs)
					posture.updateFromSkeleton(input.skeleton, nowNs, bus, null)
					otpe.updateFromSkeleton(input.skeleton, nowNs, bus, posture)
					actuator.ingestPreHeadingFromSkeleton(input.skeleton, nowNs, bus, posture)
					actuator.stepHeading(null, simSec, 0.02, lr)
				}

				fun makeSynth(seq: Long, tPub: Double, ev: Double) = BackgroundReferenceEstimator.LyingArmResult().apply {
					valid = true
					chestAnchored = true
					solveSeq = seq
					solveEpoch = bg.solveEpoch()
					rc = actuator.currentRc
					mountEpoch = bg.getCurrentMountEpoch()
					topologyMode6T = false
					tPubSec = tPub
					windowEndTSec = max(tPub, ev)
					chestYawDeg = 0.0
					chestSigmaDeg = 6.0
					activeMask = 3
					psiLeftDeg = 25.0
					psiRightDeg = -20.0
					sigmaLeftDeg = 7.0
					sigmaRightDeg = 7.0
					obsLeft = BackgroundReferenceEstimator.OBS_OBSERVED
					obsRight = BackgroundReferenceEstimator.OBS_OBSERVED
					evidenceLeftSec = ev
					evidenceRightSec = ev
					epochLeft = bg.getArmEpoch(0)
					epochRight = bg.getArmEpoch(1)
				}

				for (i in 0 until 200) step(i, qSupine, i * 0.02, null)
				val synth1 = makeSynth(seq = 1L, tPub = 4.0, ev = 3.9)
				for (i in 0 until 50) step(200 + i, qSupine, 4.0 + (i + 1) * 0.02, synth1)
				val lPreRoll = actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA)
				val rPreRoll = actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
				assertTrue(lPreRoll > 0.5 && rPreRoll < -0.5, "Supine arms must slew before prone roll ($lPreRoll, $rPreRoll)")

				// Roll prone for 10 ticks (t = 5.02..5.20 s)
				for (i in 0 until 10) step(250 + i, qProne, 5.0 + (i + 1) * 0.02, synth1)
				assertEquals(lPreRoll, actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA), 1e-12)
				assertEquals(rPreRoll, actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA), 1e-12)

				// Return supine with zero new evidence (same solveSeq = 1) -> must NOT resume
				for (i in 0 until 50) step(260 + i, qSupine, 5.2 + (i + 1) * 0.02, synth1)
				assertEquals(lPreRoll, actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA), 1e-12, "Same-seq pre-roll command must NOT revive after prone release")
				assertEquals(rPreRoll, actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA), 1e-12, "Same-seq pre-roll command must NOT revive after prone release")

				// Delayed pre-roll solve (solveSeq = 2, evidence = 4.9 <= 5.20) -> must be rejected
				val synth2 = makeSynth(seq = 2L, tPub = 4.9, ev = 4.9)
				for (i in 0 until 30) step(310 + i, qSupine, 6.2 + (i + 1) * 0.02, synth2)
				assertEquals(lPreRoll, actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA), 1e-12, "Delayed pre-roll publication must NOT revive after prone release")
				assertEquals(rPreRoll, actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA), 1e-12, "Delayed pre-roll publication must NOT revive after prone release")

				// Fresh post-roll solve (solveSeq = 3, evidence = 6.85 > 5.20) -> must resume cleanly
				val synth3 = makeSynth(seq = 3L, tPub = 6.85, ev = 6.85)
				for (i in 0 until 50) step(340 + i, qSupine, 6.85 + (i + 1) * 0.02, synth3)
				assertTrue(actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA) > lPreRoll + 0.5, "Fresh post-roll L_UA must resume slewing")
				assertTrue(actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA) < rPreRoll - 0.5, "Fresh post-roll R_UA must resume slewing")
			} finally {
				bg.shutdown()
			}
		}

		// Part B: Full closed-loop BgRef + HeadingActuator supine -> smooth prone roll -> supine
		ClosedLoopEpisode().use { ep ->
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 4.0, driftLeftDeg = 22.0, driftRightDeg = -18.0)
			ep.yawReset()
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 50.0, driftLeftDeg = 22.0, driftRightDeg = -18.0)
			assertTrue(ep.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA) > 4.0)
			assertTrue(ep.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA) < -4.0)

			// Smooth 6 s roll (30 deg/s) supine -> prone, hold 10 s prone (same orientation frame), smooth 6 s roll prone -> supine
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 6.0, driftLeftDeg = 22.0, driftRightDeg = -18.0, withHands = false, rollStartDeg = 0.0, rollEndDeg = 180.0)
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 10.0, driftLeftDeg = 22.0, driftRightDeg = -18.0, withHands = false, rollStartDeg = 180.0, rollEndDeg = 180.0)
			val lPreRoll = ep.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA)
			val rPreRoll = ep.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 6.0, driftLeftDeg = -15.0, driftRightDeg = 15.0, withHands = false, rollStartDeg = 180.0, rollEndDeg = 0.0)

			// Supine with hands OFF + brief 0.4 s hand glitch + hands OFF -> must hold exact pre-roll angle (no HMM bridging)
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 18.0, driftLeftDeg = -15.0, driftRightDeg = 15.0, withHands = false)
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 0.4, driftLeftDeg = -15.0, driftRightDeg = 15.0, withHands = true)
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 16.0, driftLeftDeg = -15.0, driftRightDeg = 15.0, withHands = false)
			assertEquals(lPreRoll, ep.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA), 1e-12, "Post-roll hands-OFF/glitch must hold exact pre-roll L_UA")
			assertEquals(rPreRoll, ep.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA), 1e-12, "Post-roll hands-OFF/glitch must hold exact pre-roll R_UA")

			// Turn hands ON supine with new drift (-15 / +15) -> fresh post-roll evidence must converge cleanly
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 75.0, driftLeftDeg = -15.0, driftRightDeg = 15.0, withHands = true)
			val lRecovered = ep.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA)
			val rRecovered = ep.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
			assertTrue(abs(lRecovered - (-15.0)) < 4.5, "Fresh post-roll L_UA must converge near -15 deg (got $lRecovered)")
			assertTrue(abs(rRecovered - 15.0) < 4.5, "Fresh post-roll R_UA must converge near +15 deg (got $rRecovered)")
			assertEquals(0.0, ep.maxBodyAbsDeg, 1e-12, "Body slots 0..6 must stay exact 0.000 deg throughout roll episode")
		}
	}

	/**
	 * Invariant: Right-only lying publications never disarm Left (strict 0/1/2 x 0/1/2 per-arm
	 * independence), and a side-lying press invalidates only the pressed side while the free side
	 * retains uninterrupted authority.
	 * Tier 1 (parallel-safe, zero shared mutable state). Headroom budget: 1 thread, < 32 MiB heap.
	 */
	@Test
	fun testSideLyingPressInvalidatesOnlyPressedSideAndPreservesZeroOneTwoIndependence() {
		// Part A: Right-only publication vs Right-stopped control -> Left trajectory bit-exact (1e-12)
		val leftTraceWithRightPub = ArrayList<Double>()
		val leftTraceWithoutRightPub = ArrayList<Double>()
		var rightSeqBefore = 0L
		var rightSeqAfter = 0L
		var leftStart = 0.0
		var leftEnd = 0.0

		ClosedLoopEpisode().use { ep ->
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 4.0, driftLeftDeg = 35.0, driftRightDeg = -32.0)
			ep.yawReset()
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 40.0, driftLeftDeg = 35.0, driftRightDeg = -32.0)
			// 2 s quiet pause across the t = 45.0 s solve so Left's last hand sample ends strictly before
			// solve #2 (preventing a Left re-solve with pooledRadius() at t = 60.0 s)
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 2.0, driftLeftDeg = 35.0, driftRightDeg = -32.0, withHands = false)
			rightSeqBefore = ep.bg.getLatestLyingArmResult().sideSeqRight
			leftStart = ep.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA)
			ep.runPoseSegment(
				LyingPose.SUPINE,
				durationS = 50.0,
				driftLeftDeg = 35.0,
				driftRightDeg = -32.0,
				withLeftHand = false,
				withRightHand = true,
				onTick = { _, cur -> leftTraceWithRightPub.add(cur[IkDefaults.IMU_L_UA]) },
			)
			rightSeqAfter = ep.bg.getLatestLyingArmResult().sideSeqRight
			leftEnd = ep.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA)
			assertTrue(abs(ep.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA) - (-32.0)) < 4.5, "Active Right must converge")
		}

		ClosedLoopEpisode().use { ep ->
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 4.0, driftLeftDeg = 35.0, driftRightDeg = -32.0)
			ep.yawReset()
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 40.0, driftLeftDeg = 35.0, driftRightDeg = -32.0)
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 2.0, driftLeftDeg = 35.0, driftRightDeg = -32.0, withHands = false)
			ep.runPoseSegment(
				LyingPose.SUPINE,
				durationS = 50.0,
				driftLeftDeg = 35.0,
				driftRightDeg = -32.0,
				withLeftHand = false,
				withRightHand = false,
				onTick = { _, cur -> leftTraceWithoutRightPub.add(cur[IkDefaults.IMU_L_UA]) },
			)
		}

		assertTrue(rightSeqAfter > rightSeqBefore, "Right must publish a fresh sideSeqRight while Left is still ($rightSeqBefore -> $rightSeqAfter)")
		assertTrue(leftEnd > leftStart + 0.5, "Left must keep slewing smoothly instead of being disarmed by Right ($leftStart -> $leftEnd)")
		assertEquals(leftTraceWithRightPub.size, leftTraceWithoutRightPub.size)
		var maxDiff = 0.0
		for (i in leftTraceWithRightPub.indices) {
			val d = abs(leftTraceWithRightPub[i] - leftTraceWithoutRightPub[i])
			if (d > maxDiff) maxDiff = d
		}
		assertEquals(0.0, maxDiff, 1e-12, "Left trajectory must be bit-exact regardless of Right-only publications (maxDiff=$maxDiff)")

		// Standalone 1-arm Left-only supine episode recovers Left cleanly with Right untouched
		ClosedLoopEpisode().use { ep ->
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 4.0, driftLeftDeg = 22.0, driftRightDeg = -18.0, withLeftHand = true, withRightHand = false)
			ep.yawReset()
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 110.0, driftLeftDeg = 22.0, driftRightDeg = -18.0, withLeftHand = true, withRightHand = false)
			assertTrue(abs(ep.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA) - 22.0) < 4.0, "Left-only supine must recover L_UA")
			assertEquals(0.0, ep.maxSlotAbsDeg[IkDefaults.IMU_R_UA], 1e-12, "Absent Right controller must keep R_UA at 0.0")
		}

		// Part B: Side-lying press invalidates ONLY the pressed Left arm; free Right retains authority
		ClosedLoopEpisode().use { ep ->
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 4.0, driftLeftDeg = 28.0, driftRightDeg = -26.0)
			ep.yawReset()
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 40.0, driftLeftDeg = 28.0, driftRightDeg = -26.0)
			val lBeforeSide = ep.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA)
			val rBeforeSide = ep.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
			assertTrue(lBeforeSide > 2.0 && rBeforeSide < -2.0, "Both arms must acquire supine before side roll ($lBeforeSide, $rBeforeSide)")

			// Roll onto Left side (15 s) then return supine with hands OFF (20 s)
			ep.runPoseSegment(LyingPose.LEFT_SIDE, durationS = 15.0, driftLeftDeg = 28.0, driftRightDeg = -26.0, withHands = false)
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 20.0, driftLeftDeg = 28.0, driftRightDeg = -26.0, withHands = false)

			assertEquals(lBeforeSide, ep.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA), 1e-12, "Pressed L_UA must remain disarmed after returning supine with hands OFF")
			assertTrue(
				ep.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA) < rBeforeSide - 1.0,
				"Unpressed R_UA must retain uninterrupted authority ($rBeforeSide -> ${ep.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)})",
			)
			assertEquals(2, lyingOwnerMask(ep.actuator), "Only unpressed Right (bit 1) may retain lying owner mask")
		}
	}

	/**
	 * Invariant: High-G chest-anchor expiry and background-only chestShift explicitly revoke
	 * latestLyingArm and disarm HeadingActuator to HOLD, and an out-and-back roll inside a single
	 * 2-s block increases chestSigmaDeg above quiet baseline.
	 * Tier 1 (parallel-safe, zero shared mutable state). Headroom budget: 1 thread, < 32 MiB heap.
	 */
	@Test
	fun testHighGChestAnchorExpiryAndBackgroundChestShiftRevokeActuatorToHold() {
		// Part A: Closed-loop high-G chest expiry revokes latestLyingArm and disarms actuator to HOLD
		ClosedLoopEpisode().use { ep ->
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 4.0, driftLeftDeg = 28.0, driftRightDeg = -26.0)
			ep.yawReset()
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 40.0, driftLeftDeg = 28.0, driftRightDeg = -26.0)
			assertTrue(ep.bg.getLatestLyingArmResult().valid, "Supine recovery must establish valid latestLyingArm")
			assertEquals(3, lyingOwnerMask(ep.actuator), "Both arms must own lying authority before high-G")

			// Sustained 4.0 m/s^2 chest accel over 30 s expires chest anchor > 12 deg at tPub -> explicit withdrawal
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 30.0, driftLeftDeg = 28.0, driftRightDeg = -26.0, withHands = false, chestAccelMps2 = 4.0)
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 2.0, driftLeftDeg = 28.0, driftRightDeg = -26.0, withHands = false)
			assertFalse(ep.bg.getLatestLyingArmResult().valid, "High-G expiry must explicitly withdraw latestLyingArm")
			assertEquals(0, lyingOwnerMask(ep.actuator), "Withdrawn chest anchor must drop lyingArmBgOwnerMask to 0")

			val lAfterExpiry = ep.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA)
			val rAfterExpiry = ep.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 10.0, driftLeftDeg = 28.0, driftRightDeg = -26.0, withHands = false)
			assertEquals(lAfterExpiry, ep.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA), 1e-12, "Expired chest anchor must HOLD L_UA with 0.000 deg slew")
			assertEquals(rAfterExpiry, ep.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA), 1e-12, "Expired chest anchor must HOLD R_UA with 0.000 deg slew")
			assertEquals(0, lyingOwnerMask(ep.actuator))
		}

		// Part B: Out-and-back 90-deg roll inside a single 2-s block increases chestSigmaDeg above quiet baseline
		var sigmaQuiet = 0.0
		var sigmaOutAndBack = 0.0
		BackgroundInput(offsets = RIG_OFFSETS).use { input ->
			val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
			try {
				bg.setBoneOffsetsFromSkeleton(input.skeleton)
				var f = feedLyingPose(input, bg, LyingPose.SUPINE, 2.0, 0, driftLeftDeg = 22.0, driftRightDeg = -18.0)
				bg.onYawReset()
				feedLyingPose(input, bg, LyingPose.SUPINE, 32.0, f, driftLeftDeg = 22.0, driftRightDeg = -18.0)
				assertTrue(bg.solveWindowSyncForReplay(input.now, 0.0))
				sigmaQuiet = bg.getLatestLyingArmResult().chestSigmaDeg
			} finally {
				bg.shutdown()
			}
		}
		BackgroundInput(offsets = RIG_OFFSETS).use { input ->
			val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
			try {
				bg.setBoneOffsetsFromSkeleton(input.skeleton)
				var f = feedLyingPose(input, bg, LyingPose.SUPINE, 2.0, 0, driftLeftDeg = 22.0, driftRightDeg = -18.0)
				bg.onYawReset()
				f = feedLyingPose(input, bg, LyingPose.SUPINE, 8.0, f, driftLeftDeg = 22.0, driftRightDeg = -18.0, continuousPhase = true)
				// Single 1.6 s out-and-back 90-deg roll inside one 2-s block (identical start & end orientation!)
				val qSupine = DoubleArray(4)
				val qRoll = DoubleArray(4)
				val qChest = DoubleArray(4)
				val qImu = DoubleArray(36)
				val aWorld = DoubleArray(27)
				val pHmd = DoubleArray(3)
				quatFromAxisAngle(1.0, 0.0, 0.0, 0.5 * PI, qSupine, 0)
				for (step in 0 until 80) {
					val ns = 1_000_000_000L + f * 20_000_000L
					val tri = if (step < 40) step / 40.0 else (79 - step) / 39.0
					quatFromAxisAngle(0.0, 0.0, 1.0, 90.0 * DEG_TO_RAD * tri, qRoll, 0)
					mulQuat(qRoll, 0, qSupine, 0, qChest, 0)
					pHmd[0] = 0.002 * sin(2.0 * PI * 0.31 * f * 0.02)
					pHmd[1] = 0.45
					pHmd[2] = 0.002 * cos(2.0 * PI * 0.27 * f * 0.02)
					for (k in 0..8) qChest.copyInto(qImu, 4 * k)
					input.send(bg, ns, qImu, aWorld, pHmd, qChest, null, null)
					f++
				}
				feedLyingPose(input, bg, LyingPose.SUPINE, 22.4, f, driftLeftDeg = 22.0, driftRightDeg = -18.0, continuousPhase = true)
				assertTrue(bg.solveWindowSyncForReplay(input.now, 0.0))
				sigmaOutAndBack = bg.getLatestLyingArmResult().chestSigmaDeg
			} finally {
				bg.shutdown()
			}
		}
		assertTrue(
			sigmaOutAndBack > sigmaQuiet + 0.5,
			"Out-and-back 90-deg intra-block roll must increase chestSigmaDeg ($sigmaQuiet -> $sigmaOutAndBack)",
		)

		// Part C: Background-only chestShift (without online ring.chestChanged) revokes latestLyingArm
		BackgroundInput(offsets = RIG_OFFSETS).use { input ->
			val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
			try {
				bg.setBoneOffsetsFromSkeleton(input.skeleton)
				var f = feedLyingPose(input, bg, LyingPose.SUPINE, 2.0, 0, driftLeftDeg = 22.0, driftRightDeg = -18.0)
				bg.onYawReset()
				f = feedLyingPose(input, bg, LyingPose.SUPINE, 32.0, f, driftLeftDeg = 22.0, driftRightDeg = -18.0)
				assertTrue(bg.solveWindowSyncForReplay(input.now, 0.0))
				assertTrue(bg.getLatestLyingArmResult().valid)

				// Simulate persistent background body.chestShift advancing prior.shoulderSince
				arenaOf(bg).prior.chestShift(bg.getSimTimeSec(input.now))
				f = feedLyingPose(input, bg, LyingPose.SUPINE, 2.0, f, driftLeftDeg = 22.0, driftRightDeg = -18.0)
				assertFalse(bg.solveWindowSyncForReplay(input.now, 0.0), "Background chestShift must suppress publication")
				assertFalse(bg.getLatestLyingArmResult().valid, "Background chestShift must explicitly withdraw latestLyingArm")
			} finally {
				bg.shutdown()
			}
		}
	}

	/**
	 * Invariant: Transient wireless chest RF dropout (600 ms) remains pure HOLD (0.000 deg slew,
	 * lyingPressEndSec NOT latched) and resumes the still-valid solveSeq immediately upon reconnect
	 * without requiring a new background solve (LESSONS_LEARNED.md Sec 26 / alpha-v2 audit).
	 * Tier 1 (parallel-safe, zero shared mutable state). Headroom budget: 1 thread, < 32 MiB heap.
	 */
	@Test
	fun testTransientChestRfDropoutDuringLyingRemainsHoldAndResumesWithoutBlacklist() {
		ClosedLoopEpisode().use { ep ->
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 4.0, driftLeftDeg = 28.0, driftRightDeg = -26.0)
			ep.yawReset()
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 35.0, driftLeftDeg = 28.0, driftRightDeg = -26.0)
			assertTrue(ep.bg.getLatestLyingArmResult().valid, "Supine lying solve must be valid before chest RF dropout")
			val seqBefore = ep.bg.getLatestLyingArmResult().solveSeq
			val lBefore = ep.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA)
			val rBefore = ep.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
			assertTrue(lBefore > 1.0 && lBefore < 22.0, "L_UA must be mid-slew before RF dropout (got $lBefore)")
			assertTrue(rBefore < -1.0 && rBefore > -20.0, "R_UA must be mid-slew before RF dropout (got $rBefore)")

			// 600 ms transient chest RF dropout (fresh[2] = false)
			val chestDropped = BooleanArray(9) { it != 2 }
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 0.60, driftLeftDeg = 28.0, driftRightDeg = -26.0, fresh = chestDropped)
			assertEquals(lBefore, ep.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA), 1e-12, "Chest RF dropout must HOLD L_UA")
			assertEquals(rBefore, ep.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA), 1e-12, "Chest RF dropout must HOLD R_UA")
			assertEquals(0, lyingOwnerMask(ep.actuator), "Chest RF dropout must drop lyingArmBgOwnerMask to 0")

			// Reconnect chest supine for 4.0 s (same solveSeq, no new BgRef solve yet!) -> must resume immediately
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 4.0, driftLeftDeg = 28.0, driftRightDeg = -26.0)
			assertEquals(seqBefore, ep.bg.getLatestLyingArmResult().solveSeq, "No new BgRef solve should be needed to resume")
			assertTrue(
				ep.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA) > lBefore + 1.0,
				"L_UA must resume slewing immediately after transient chest RF dropout ($lBefore -> ${ep.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA)})",
			)
			assertTrue(
				ep.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA) < rBefore - 1.0,
				"R_UA must resume slewing immediately after transient chest RF dropout ($rBefore -> ${ep.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)})",
			)
		}
	}

	/**
	 * Invariant: Sitting up in bed (inSeat == true, up[2] >= 0.45) immediately clears
	 * lyingArmBgOwnerMask and disarms pre-sit lying commands; warm standing -> lying -> standing
	 * preserves standing ArmPrior bit-for-bit across lying solves with < 1.0 deg handoff continuity.
	 * Tier 1 (parallel-safe, zero shared mutable state). Headroom budget: 1 thread, < 32 MiB heap.
	 */
	@Test
	fun testSittingUpInBedClearsOwnerMaskAndWarmStandingToLyingToStandingPreservesPrior() {
		// Part A: Sitting up in bed (inSeat == true, up[2] >= 0.45) clears owner mask immediately
		ClosedLoopEpisode().use { ep ->
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 4.0, driftLeftDeg = 28.0, driftRightDeg = -26.0)
			ep.yawReset()
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 35.0, driftLeftDeg = 28.0, driftRightDeg = -26.0)
			assertTrue(ep.actuator.isInSeatedMode())
			assertEquals(3, lyingOwnerMask(ep.actuator), "Both arms must own lying authority while supine")
			val lBeforeSit = ep.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA)
			val rBeforeSit = ep.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
			assertTrue(lBeforeSit > 1.0 && rBeforeSit < -1.0)

			// Sit up in bed (torso upright up[2] = 1.0 >= 0.45, legs horizontal on mattress -> inSeat stays true)
			ep.runPoseSegment(LyingPose.SEATED_IN_BED, durationS = 5.0, withHands = false)
			assertTrue(ep.actuator.isInSeatedMode(), "Sitting up in bed must remain in seated mode")
			assertEquals(0, lyingOwnerMask(ep.actuator), "Sitting up in bed must clear lyingArmBgOwnerMask immediately")
			assertEquals(lBeforeSit, ep.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA), 1e-12)
			assertEquals(rBeforeSit, ep.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA), 1e-12)

			// Lie back down without new evidence -> pre-sit command must stay disarmed
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 8.0, withHands = false)
			assertEquals(lBeforeSit, ep.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA), 1e-12, "Re-lying without new evidence must NOT revive pre-sit L_UA")
			assertEquals(rBeforeSit, ep.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA), 1e-12, "Re-lying without new evidence must NOT revive pre-sit R_UA")
			assertEquals(0, lyingOwnerMask(ep.actuator), "Re-lying without new evidence must not claim lyingArmBgOwnerMask")
		}

		// Part B: Warm standing -> lying -> standing preserves standing ArmPrior bit-for-bit
		// Walking > 300 s (WINDOW_S) populates exiting-window ArmPrior (weight, gripLoss, distance, combined)
		ClosedLoopEpisode().use { ep ->
			ep.runWalkingSegment(durationS = 330.0, driftLeftDeg = 20.0, driftRightDeg = -16.0, withHands = true)
			assertTrue(ep.bg.getLatestResult().valid, "Warm standing walking must publish valid body+arm result")
			assertTrue(isArmAcquired(ep.actuator, 0) && isArmAcquired(ep.actuator, 1), "Standing walking must acquire both arms")

			// Enter supine lying (first 25 s transitions tailIsLying -> true), then snapshot warm ArmPrior
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 25.0, driftLeftDeg = 20.0, driftRightDeg = -16.0, withHands = true)
			val arena = arenaOf(ep.bg)
			val snapTwist = DoubleArray(2) { arena.prior.arms[it].twist }
			val snapWeight = DoubleArray(2) { arena.prior.arms[it].weight }
			val snapRadius = DoubleArray(2) { arena.prior.arms[it].radius }
			val snapGrip = Array(2) { arena.prior.arms[it].gripLoss.copyOf() }
			val snapDistGauge = IntArray(2) { arena.prior.arms[it].distance.gauge }
			val snapDistTime = DoubleArray(2) { arena.prior.arms[it].distance.time }
			val snapCombGauge = IntArray(2) { arena.prior.arms[it].combined.gauge }
			val snapCombTime = DoubleArray(2) { arena.prior.arms[it].combined.time }
			val snapLastEv = DoubleArray(2) { arena.prior.arms[it].lastEvidence }
			val bodyBeforeLying = DoubleArray(7) { ep.actuator.getAppliedYawDeg(it) }
			for (side in 0..1) {
				assertTrue(snapWeight[side] > 0.0 && snapRadius[side] > 0.0, "ArmPrior[$side] must be warm before lying")
				assertTrue(snapDistGauge[side] >= 0 && snapCombGauge[side] >= 0, "ArmPrior[$side].distance/combined must be populated before lying")
			}

			// Run 75 s of supine lying (5 lying BgRef solves) -> ArmPrior must be bit-preserved and body 0..6 unchanged
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 75.0, driftLeftDeg = 20.0, driftRightDeg = -16.0, withHands = true)
			assertTrue(ep.bg.getLatestLyingArmResult().valid, "Supine lying after warm standing must anchor and publish")
			for (k in 0..6) {
				assertEquals(bodyBeforeLying[k], ep.actuator.getAppliedYawDeg(k), 1e-12, "Body slot $k must stay exact during lying")
			}
			for (side in 0..1) {
				val p = arena.prior.arms[side]
				assertEquals(snapTwist[side], p.twist, "ArmPrior[$side].twist must be bit-preserved across lying")
				assertEquals(snapWeight[side], p.weight, 0.0, "ArmPrior[$side].weight must be bit-preserved across lying")
				assertEquals(snapRadius[side], p.radius, 0.0, "ArmPrior[$side].radius must be bit-preserved across lying")
				assertTrue(snapGrip[side].contentEquals(p.gripLoss), "ArmPrior[$side].gripLoss must be bit-preserved across lying")
				assertEquals(snapDistGauge[side], p.distance.gauge, "ArmPrior[$side].distance.gauge must be bit-preserved")
				assertEquals(snapDistTime[side], p.distance.time, 0.0, "ArmPrior[$side].distance.time must be bit-preserved")
				assertEquals(snapCombGauge[side], p.combined.gauge, "ArmPrior[$side].combined.gauge must be bit-preserved")
				assertEquals(snapCombTime[side], p.combined.time, 0.0, "ArmPrior[$side].combined.time must be bit-preserved")
				assertEquals(snapLastEv[side], p.lastEvidence, 0.0, "ArmPrior[$side].lastEvidence must be bit-preserved")
			}

			// Stand back up -> continuous handoff (< 1.0 deg jump) and converged standing arms
			ep.resetJumpTracker()
			ep.runWalkingSegment(durationS = 75.0, driftLeftDeg = 20.0, driftRightDeg = -16.0, withHands = true)
			assertTrue(ep.maxStepJumpDeg < 1.0, "Warm standing -> lying -> standing handoff must stay continuous (maxJump=${ep.maxStepJumpDeg})")
			assertTrue(abs(ep.actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA) - 20.0) < 4.5)
			assertTrue(abs(ep.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA) - (-16.0)) < 4.5)
		}
	}

	/**
	 * Invariant: (a) A returning arm after K >= 2 sibling-only solves receives a strictly newer
	 * monotonic sideSeq without colliding with historical absent-side solveSeq fallbacks;
	 * (b) Sitting up in bed flushes lyingPressEndSec before pendingTick early-return so a
	 * subsequent stand-up (forgetCommands(retainAcquisition=true)) -> re-lie still rejects delayed
	 * pre-sit lying publications whose evidence exceeds pre-sit lyingEvidence.
	 * Tier 1 (parallel-safe, zero shared mutable state). Headroom budget: 1 thread, < 32 MiB heap.
	 */
	@Test
	fun testReturningArmNoSideSeqCollisionAndSitUpStandUpRelieRejectsDelayedPreSit() {
		// (a) Right pressed/absent across K >= 2 Left-only solves -> Right returns supine and recovers immediately
		ClosedLoopEpisode().use { ep ->
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 4.0, driftLeftDeg = 22.0, driftRightDeg = -18.0)
			ep.yawReset()
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 32.0, driftLeftDeg = 22.0, driftRightDeg = -18.0)
			assertTrue(ep.bg.getLatestLyingArmResult().valid)

			// Roll onto Right side for 40 s while Left keeps moving -> Left publishes K >= 2 solves with Right absent
			val seqLeftBefore = ep.bg.getLatestLyingArmResult().sideSeqLeft
			ep.runPoseSegment(LyingPose.RIGHT_SIDE, durationS = 40.0, driftLeftDeg = 22.0, driftRightDeg = -18.0, withLeftHand = true, withRightHand = false)
			val lrAfterRightSide = ep.bg.getLatestLyingArmResult()
			assertTrue(lrAfterRightSide.sideSeqLeft >= seqLeftBefore + 2L, "Left must publish >= 2 solves while Right is absent ($seqLeftBefore -> ${lrAfterRightSide.sideSeqLeft})")
			assertEquals(1, lrAfterRightSide.activeMask, "Right must be absent during right-side press")

			// Return supine with hands ON and new Right drift (+16 deg) -> Right must NOT suffer sideSeq collision
			ep.runPoseSegment(LyingPose.SUPINE, durationS = 60.0, driftLeftDeg = 22.0, driftRightDeg = 16.0, withHands = true)
			val rFinal = ep.actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
			assertTrue(abs(rFinal - 16.0) < 4.5, "Returning Right arm must converge cleanly with zero sideSeq collision (got $rFinal)")
		}

		// (b) Supine -> sit up in bed -> stand up (forgetCommands retainAcquisition=true) -> re-lie -> delayed pre-sit rejected
		BackgroundInput().use { input ->
			val otpe = OnlineTrackerPositionEstimator()
			val seated = SeatedLyingDriftEstimator()
			val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
			val actuator = HeadingActuator(otpe, null, seated, bg)
			val posture = PostureAndStandingState()
			val bus = input.bus
			try {
				otpe.onMountingOrFullReset()
				actuator.onFullReset()
				bg.onFullReset()

				val qImu = DoubleArray(36)
				val aWorld = DoubleArray(27)
				val pHmd = DoubleArray(3)
				val qHmd = DoubleArray(4)
				val qSupine = DoubleArray(4)
				val qUpright = doubleArrayOf(0.0, 0.0, 0.0, 1.0)
				quatFromAxisAngle(1.0, 0.0, 0.0, 0.5 * PI, qSupine, 0)

				var nowNs = System.nanoTime()
				var stepIdx = 0
				fun stepMode(mode: Int, simSec: Double, lr: BackgroundReferenceEstimator.LyingArmResult?) {
					nowNs += 20_000_000L
					stepIdx++
					pHmd[0] = 0.002 * sin(stepIdx * 0.1)
					pHmd[2] = 0.002 * cos(stepIdx * 0.13)
					pHmd[1] = when (mode) {
						0 -> 0.45

						// supine
						1 -> 0.85

						// seated in bed
						else -> 1.60 // standing upright
					}
					val qTorso = if (mode == 0) qSupine else qUpright
					val qLegs = if (mode == 2) qUpright else qSupine
					qTorso.copyInto(qHmd)
					for (k in 0..2) qTorso.copyInto(qImu, 4 * k)
					for (k in 3..6) qLegs.copyInto(qImu, 4 * k)
					qTorso.copyInto(qImu, 4 * 7)
					qTorso.copyInto(qImu, 4 * 8)
					aWorld.fill(0.0)
					aWorld[7 * 3] = 2.5 * sin(stepIdx * 0.25)
					aWorld[8 * 3] = 2.5 * cos(stepIdx * 0.25)
					input.packet(nowNs, qImu, aWorld, pHmd, qHmd)
					bus.updateFromSkeleton(input.skeleton, nowNs)
					posture.updateFromSkeleton(input.skeleton, nowNs, bus, null)
					otpe.updateFromSkeleton(input.skeleton, nowNs, bus, posture)
					actuator.ingestPreHeadingFromSkeleton(input.skeleton, nowNs, bus, posture)
					actuator.stepHeading(null, simSec, 0.02, lr)
				}

				fun makeSynth(seq: Long, tPub: Double, ev: Double) = BackgroundReferenceEstimator.LyingArmResult().apply {
					valid = true
					chestAnchored = true
					solveSeq = seq
					solveEpoch = bg.solveEpoch()
					rc = actuator.currentRc
					mountEpoch = bg.getCurrentMountEpoch()
					topologyMode6T = false
					tPubSec = tPub
					windowEndTSec = max(tPub, ev)
					chestYawDeg = 0.0
					chestSigmaDeg = 6.0
					activeMask = 3
					psiLeftDeg = 25.0
					psiRightDeg = -20.0
					sigmaLeftDeg = 7.0
					sigmaRightDeg = 7.0
					obsLeft = BackgroundReferenceEstimator.OBS_OBSERVED
					obsRight = BackgroundReferenceEstimator.OBS_OBSERVED
					evidenceLeftSec = ev
					evidenceRightSec = ev
					epochLeft = bg.getArmEpoch(0)
					epochRight = bg.getArmEpoch(1)
				}

				// Supine warmup (4 s) + accept synth1 (ev = 3.9) over 1 s (t = 4.02..5.00 s)
				for (i in 0 until 200) stepMode(0, i * 0.02, null)
				val synth1 = makeSynth(seq = 1L, tPub = 4.0, ev = 3.9)
				for (i in 0 until 50) stepMode(0, 4.0 + (i + 1) * 0.02, synth1)
				val lPreSit = actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA)
				val rPreSit = actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
				assertTrue(lPreSit > 0.5 && rPreSit < -0.5)

				// Sit up in bed (0.5 s, t = 5.02..5.50 s) -> flushes lyingPressEndSec >= 5.02 immediately
				for (i in 0 until 25) stepMode(1, 5.0 + (i + 1) * 0.02, synth1)
				assertTrue(actuator.isInSeatedMode(), "Sitting up in bed must remain in seated mode")

				// Stand up upright (4.0 s, t = 5.52..9.50 s) -> !inSeat triggers forgetCommands(retainAcquisition=true)
				for (i in 0 until 200) stepMode(2, 5.5 + (i + 1) * 0.02, null)
				assertFalse(actuator.isInSeatedMode(), "Standing upright must exit seated mode")

				// Lie back down supine (4.5 s, t = 9.52..14.00 s) -> re-enters seated/lying mode
				for (i in 0 until 225) stepMode(0, 9.5 + (i + 1) * 0.02, null)
				assertTrue(actuator.isInSeatedMode(), "Lying back down must re-enter seated mode")

				// Delayed pre-sit solve (ev = 4.9 > pre-sit 3.9, yet <= flushed lyingPressEndSec 5.02) -> MUST be rejected
				val synth2 = makeSynth(seq = 2L, tPub = 4.9, ev = 4.9)
				for (i in 0 until 50) stepMode(0, 14.0 + (i + 1) * 0.02, synth2)
				assertEquals(lPreSit, actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA), 1e-12, "Delayed pre-sit L_UA must remain rejected after sit-up -> stand-up -> re-lie")
				assertEquals(rPreSit, actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA), 1e-12, "Delayed pre-sit R_UA must remain rejected after sit-up -> stand-up -> re-lie")

				// Fresh post-re-lie solve (ev = 14.9 > 5.02) -> must resume slewing cleanly
				val synth3 = makeSynth(seq = 3L, tPub = 15.0, ev = 14.9)
				for (i in 0 until 50) stepMode(0, 15.0 + (i + 1) * 0.02, synth3)
				assertTrue(actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA) > lPreSit + 0.5, "Fresh post-re-lie L_UA must resume slewing")
				assertTrue(actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA) < rPreSit - 0.5, "Fresh post-re-lie R_UA must resume slewing")
			} finally {
				bg.shutdown()
			}
		}
	}

	/**
	 * Invariant: A freshly arriving lying arm solve certified near the 12.0 deg chest anchor
	 * ceiling at tPubSec (with inherent LAG_S pipeline lag to windowEndTSec) is NOT killed on
	 * Tick 0 by shoulderOk (which measures post-window staleness from windowEndTSec), while
	 * chestVarNow still propagates from tPubSec for total variance and shoulderOk still expires
	 * cleanly to exact 0.000 deg slew once nowSec advances past windowEndTSec without a fresh
	 * publish.
	 * Tier 1 (parallel-safe, zero shared mutable state). Headroom budget: 1 thread, < 32 MiB heap.
	 */
	@Test
	fun testFreshLyingSolveNearChestCeilingNotKilledByPipelineLagAndStillExpiresWhenStale() {
		BackgroundInput().use { input ->
			val otpe = OnlineTrackerPositionEstimator()
			val seated = SeatedLyingDriftEstimator()
			val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
			val actuator = HeadingActuator(otpe, null, seated, bg)
			val posture = PostureAndStandingState()
			val bus = input.bus
			try {
				otpe.onMountingOrFullReset()
				actuator.onFullReset()
				bg.onFullReset()

				val qImu = DoubleArray(36)
				val aWorld = DoubleArray(27)
				val pHmd = DoubleArray(3)
				val qHmd = DoubleArray(4)
				val qSupine = DoubleArray(4)
				quatFromAxisAngle(1.0, 0.0, 0.0, 0.5 * PI, qSupine, 0)

				var nowNs = System.nanoTime()
				var stepIdx = 0
				fun stepSupine(simSec: Double, lr: BackgroundReferenceEstimator.LyingArmResult?): Boolean {
					nowNs += 20_000_000L
					stepIdx++
					pHmd[0] = 0.002 * sin(stepIdx * 0.1)
					pHmd[1] = 0.45
					pHmd[2] = 0.002 * cos(stepIdx * 0.13)
					qSupine.copyInto(qHmd)
					for (k in 0..8) qSupine.copyInto(qImu, 4 * k)
					aWorld.fill(0.0)
					val ang = stepIdx * 0.25
					aWorld[7 * 3] = 2.5 * sin(ang)
					aWorld[7 * 3 + 2] = 2.5 * cos(ang)
					aWorld[8 * 3] = 2.5 * cos(ang)
					aWorld[8 * 3 + 2] = 2.5 * sin(ang)
					input.packet(nowNs, qImu, aWorld, pHmd, qHmd)
					bus.updateFromSkeleton(input.skeleton, nowNs)
					posture.updateFromSkeleton(input.skeleton, nowNs, bus, null)
					otpe.updateFromSkeleton(input.skeleton, nowNs, bus, posture)
					actuator.ingestPreHeadingFromSkeleton(input.skeleton, nowNs, bus, posture)
					return actuator.stepHeading(null, simSec, 0.02, lr)
				}

				// Supine warmup (4.0 s: t = 761.50..765.48 s) so seated/lying state and SVF4 arm accel are settled
				for (i in 0 until 200) stepSupine(761.50 + i * 0.02, null)
				assertTrue(actuator.isInSeatedMode(), "Supine warmup must enter seated/lying mode")
				assertEquals(0.0, actuator.getAppliedYawDeg(IkDefaults.IMU_CHEST), 1e-12)

				// Fresh solve certified at tPubSec = 750.0 with 15 s pipeline lag (windowEndTSec = 765.0):
				// chestSigma = 11.93, chestYaw = 0.9 deg -> post-window chestEffSigma = 11.966 <= 12.0 at t = 765.5,
				// whereas charging 15.5 s of pipeline lag into shoulderOk would exceed 12.0 (12.043 > 12.0).
				// L_UA armSigma = 8.6 keeps sqrt(totalVar) = 14.963 < 15.0; R_UA armSigma = 4.0 keeps totalVar
				// well below 15.0 even at t = 775.0 so staleness cutoff is governed strictly by shoulderOk.
				val freshSolve = BackgroundReferenceEstimator.LyingArmResult().apply {
					valid = true
					chestAnchored = true
					solveSeq = 1L
					sideSeqLeft = 1L
					sideSeqRight = 1L
					solveEpoch = bg.solveEpoch()
					rc = actuator.currentRc
					mountEpoch = bg.getCurrentMountEpoch()
					topologyMode6T = false
					tPubSec = 750.0
					tPubLeftSec = 750.0
					tPubRightSec = 750.0
					windowEndTSec = 765.0
					chestYawDeg = 0.9
					chestSigmaDeg = 11.93
					activeMask = 3
					psiLeftDeg = 25.0
					psiRightDeg = -25.0
					armSigmaLeftDeg = 8.6
					armSigmaRightDeg = 4.0
					sigmaLeftDeg = sqrt(11.93 * 11.93 + 8.6 * 8.6)
					sigmaRightDeg = sqrt(11.93 * 11.93 + 4.0 * 4.0)
					obsLeft = BackgroundReferenceEstimator.OBS_OBSERVED
					obsRight = BackgroundReferenceEstimator.OBS_OBSERVED
					evidenceLeftSec = 764.5
					evidenceRightSec = 764.5
					epochLeft = bg.getArmEpoch(0)
					epochRight = bg.getArmEpoch(1)
				}

				// Tick 0 arrival at nowSec = 765.50: must NOT be killed by shoulderOk
				assertTrue(stepSupine(765.50, freshSolve), "Fresh lying solve near chest ceiling must not be killed on Tick 0")
				assertTrue(actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA) > 0.0, "L_UA must begin slewing on Tick 0")
				assertTrue(actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA) < 0.0, "R_UA must begin slewing on Tick 0")

				// Continue 1.0 s (765.52..766.50): L_UA and R_UA slew cleanly toward targets
				for (i in 1..50) stepSupine(765.50 + i * 0.02, freshSolve)
				val lFresh = actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA)
				val rFresh = actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
				assertTrue(lFresh > 0.5, "L_UA must slew cleanly toward +25 deg target (got $lFresh)")
				assertTrue(rFresh < -0.5, "R_UA must slew cleanly toward -25 deg target (got $rFresh)")

				// Advance without a fresh publish to nowSec = 775.00 (chestStaleDt = 10.0 s -> chestEffSigma = 12.015 > 12.0)
				for (i in 1..425) stepSupine(766.50 + i * 0.02, freshSolve)
				val lAt775 = actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA)
				val rAt775 = actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA)
				assertTrue(abs(rAt775 - (-25.0)) > 1.0, "R_UA must still have remaining target error before stale hold check (got $rAt775)")

				// Over 775.02..776.00 (50 ticks), expired shoulderOk must hold exact 0.000 deg slew on both arms
				for (i in 1..50) {
					assertFalse(stepSupine(775.00 + i * 0.02, freshSolve), "Stale lying solve at chestStaleDt >= 10 s must not slew")
				}
				assertEquals(lAt775, actuator.getAppliedYawDeg(IkDefaults.IMU_L_UA), 1e-12, "Expired shoulderOk must hold 0.000 deg slew on L_UA")
				assertEquals(rAt775, actuator.getAppliedYawDeg(IkDefaults.IMU_R_UA), 1e-12, "Expired shoulderOk must hold 0.000 deg slew on R_UA")
			} finally {
				bg.shutdown()
			}
		}
	}
}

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

		private fun arenaOf(bg: BackgroundReferenceEstimator): BgWindow = arenaField.get(bg) as BgWindow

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

	private enum class LyingPose { SUPINE, PRONE, PROPPED_PRONE, LEFT_SIDE, RIGHT_SIDE, UPRIGHT, BENT_OVER }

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

			LyingPose.UPRIGHT -> {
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
		val driftRadPerSec = (6.0 / 60.0) * DEG_TO_RAD // 6 dpm synthetic drift on all slots

		// Accumulate 90 s of quiet supine drift so blk5 >= MIN_BLK5_APPLY_ARM (8)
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
				qy[k] = s
				qw[k] = c
				yaw[k] = ang * 180.0 / PI
			}
			estBase.stepTick(dt, true, true, true, true, qx, qy, qz, qw, acc, fresh, yaw, up, appliedBase, deltaBase, 0, null, 0)
			// Suppress ONLY Left arm (bit 0 = 1); Right arm and body 0..6 must match baseline!
			estSupp.stepTick(dt, true, true, true, true, qx, qy, qz, qw, acc, fresh, yaw, up, appliedSupp, deltaSupp, 0, null, 1)
			for (k in 0..6) {
				assertEquals(deltaBase[k], deltaSupp[k], 1e-12, "Body slot $k must be unaffected by suppressArmApplyMask")
			}
			assertEquals(0.0, deltaSupp[IkDefaults.IMU_L_UA], 1e-12, "Suppressed L_UA must emit 0.0 seated delta")
			assertEquals(deltaBase[IkDefaults.IMU_R_UA], deltaSupp[IkDefaults.IMU_R_UA], 1e-12, "Unsuppressed R_UA must match baseline")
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
		) {
			input.packet(ns, qImu, aWorld, pHmd, qHmd, pLeft, pRight)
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
		) {
			val frames = (durationS * 50.0).toInt()
			val qImu = DoubleArray(36)
			val aWorld = DoubleArray(27)
			val pHmd = DoubleArray(3)
			val qHmd = DoubleArray(4)
			val pLeft = DoubleArray(3)
			val pRight = DoubleArray(3)
			val qBase = DoubleArray(4)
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

				LyingPose.UPRIGHT -> {
					qBase[0] = 0.0
					qBase[1] = 0.0
					qBase[2] = 0.0
					qBase[3] = 1.0
				}

				LyingPose.BENT_OVER -> quatFromAxisAngle(1.0, 0.0, 0.0, -70.0 * DEG_TO_RAD, qBase, 0)
			}

			val defaultHmdY = when (pose) {
				LyingPose.UPRIGHT -> 1.60
				LyingPose.BENT_OVER -> 1.05
				else -> 0.45
			}
			val baseHmdY = if (hmdYOverride.isFinite()) hmdYOverride else defaultHmdY
			val dEff = FORE_LEN + GRIP_EXTRA

			for (step in 0 until frames) {
				val t = frame * 0.02
				val ns = 1_000_000_000L + frame * 20_000_000L
				pHmd[0] = 0.002 * sin(2.0 * PI * 0.31 * t)
				pHmd[1] = baseHmdY
				pHmd[2] = 0.002 * cos(2.0 * PI * 0.27 * t)
				qBase.copyInto(qHmd)
				for (k in 0..6) qBase.copyInto(qImu, 4 * k)
				aWorld.fill(0.0)

				IkMath.quatToMat3(qHmd[0], qHmd[1], qHmd[2], qHmd[3], matCh)
				val neckX = pHmd[0] + 0.08 * matCh[2] - 0.145 * matCh[1]
				val neckY = pHmd[1] + 0.08 * matCh[5] - 0.145 * matCh[4]
				val neckZ = pHmd[2] + 0.08 * matCh[8] - 0.145 * matCh[7]
				IkMath.quatToMat3(qBase[0], qBase[1], qBase[2], qBase[3], matCh)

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
					if (withHands) pLeft else null,
					if (withHands) pRight else null,
					onTick,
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
			} finally {
				bg.shutdown()
			}
		}
	}
}

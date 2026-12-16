package dev.slimevr.tracking.processor.ik

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Tier-1 regression tests for `SeatedLyingDriftEstimator` + `Stage2QuietObserver` 4x4 quiet-observer
 * invariants: multi-hour wear stability, unobserved orthogonal axis protection, yaw-reset PSD
 * preservation and post-reset adaptation, slow +2.0 dpm & 3-axis 3D PCB tracking, and outlier /
 * compatibility-hook resilience.
 *
 * Tier: Tier 1 (pure data/logic, parallel-safe, zero shared mutable state).
 * Headroom budget: <= 1 core, < 128 MiB RAM.
 */
class SeatedLyingDriftBoundedSvfTest {

	private class TickBufs {
		val qx = DoubleArray(9)
		val qy = DoubleArray(9)
		val qz = DoubleArray(9)
		val qw = DoubleArray(9) { 1.0 }
		val acc = DoubleArray(9)
		val fr = BooleanArray(9) { true }
		val ay = DoubleArray(9)
		val au = DoubleArray(9) { 1.0 }
		val ca = DoubleArray(9)
		val da = DoubleArray(9)
		val delivered = DoubleArray(9)
		val rate = DoubleArray(9)
		val m = DoubleArray(9)
	}

	companion object {
		private const val DEG_TO_RAD = PI / 180.0
		private const val ALL_MASK = (1 shl 9) - 1

		private fun qmul(a: DoubleArray, b: DoubleArray): DoubleArray = doubleArrayOf(
			a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
			a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
			a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
			a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
		)

		private fun axisAngleQ(ax: Double, ay: Double, az: Double, angRad: Double): DoubleArray {
			val n = sqrt(ax * ax + ay * ay + az * az)
			if (n < 1e-12 || abs(angRad) < 1e-15) return doubleArrayOf(1.0, 0.0, 0.0, 0.0)
			val h = 0.5 * angRad
			val s = sin(h) / n
			return doubleArrayOf(cos(h), ax * s, ay * s, az * s)
		}

		private fun yawQ(deg: Double): DoubleArray = axisAngleQ(0.0, 1.0, 0.0, deg * DEG_TO_RAD)

		private fun eulerYzxQ(pitchDeg: Double, yawDeg: Double, rollDeg: Double): DoubleArray {
			val qy = axisAngleQ(0.0, 1.0, 0.0, yawDeg * DEG_TO_RAD)
			val qz = axisAngleQ(0.0, 0.0, 1.0, rollDeg * DEG_TO_RAD)
			val qx = axisAngleQ(1.0, 0.0, 0.0, pitchDeg * DEG_TO_RAD)
			return qmul(qmul(qy, qz), qx)
		}

		private fun fromToQ(ux: Double, uy: Double, uz: Double, vx: Double, vy: Double, vz: Double): DoubleArray {
			val nu = sqrt(ux * ux + uy * uy + uz * uz)
			val nv = sqrt(vx * vx + vy * vy + vz * vz)
			val ax = ux / nu
			val ay = uy / nu
			val az = uz / nu
			val bx = vx / nv
			val by = vy / nv
			val bz = vz / nv
			val d = (ax * bx + ay * by + az * bz).coerceIn(-1.0, 1.0)
			if (d > 1.0 - 1e-12) return doubleArrayOf(1.0, 0.0, 0.0, 0.0)
			if (d < -1.0 + 1e-12) {
				val ox = if (abs(ax) > 0.9) 0.0 else 1.0
				val oy = if (abs(ax) > 0.9) 1.0 else 0.0
				val oz = 0.0
				return axisAngleQ(ay * oz - az * oy, az * ox - ax * oz, ax * oy - ay * ox, PI)
			}
			return axisAngleQ(ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx, acos(d))
		}

		private fun setSlotQ(b: TickBufs, slot: Int, q: DoubleArray) {
			IkMath.quatToMat3(q[1], q[2], q[3], q[0], b.m, 0)
			b.qw[slot] = q[0]
			b.qx[slot] = q[1]
			b.qy[slot] = q[2]
			b.qz[slot] = q[3]
			b.au[slot] = b.m[4]
			b.ay[slot] = IkMath.verticalYawDegFromMat3(b.m, 0)
		}

		private fun setAllQ(b: TickBufs, q: DoubleArray) {
			for (k in 0 until 9) setSlotQ(b, k, q)
		}

		private fun stepAll(
			est: SeatedLyingDriftEstimator,
			dt: Double,
			seated: Boolean,
			b: TickBufs,
			inHold: Boolean = seated,
		) {
			est.stepTick(
				dtS = dt,
				seatedPosture = seated,
				hasWaist = true,
				hasLeftArm = true,
				hasRightArm = true,
				rawQx = b.qx,
				rawQy = b.qy,
				rawQz = b.qz,
				rawQw = b.qw,
				accNormMps2 = b.acc,
				freshMask = b.fr,
				adjYawDeg = b.ay,
				adjUpY = b.au,
				curAppliedYawDeg = b.ca,
				outDeltaAppliedDeg = b.da,
			)
			val mask = if (inHold) ALL_MASK else 0
			if (!inHold) b.delivered.fill(0.0)
			est.evaluateStage2HoldSteps(dt, mask, b.fr, b.delivered, b.da, b.rate)
			for (k in 0 until 9) {
				if (b.da[k] != 0.0) {
					b.ca[k] = IkMath.wrapDeg(b.ca[k] + b.da[k])
					b.delivered[k] += b.da[k]
				}
			}
			est.recordStage2CommittedSteps(true, b.da, b.rate)
		}
	}

	@Test
	fun test1_MultihourReversingSvfBoundsLeverageAndBPerp() {
		val est = SeatedLyingDriftEstimator(staggerBlocks = false)
		val b = TickBufs()
		val dt = 0.04
		val slot = 2
		val svfCor = DoubleArray(9)
		val svfMask = BooleanArray(9)
		svfMask[slot] = true
		val svfInfo = DoubleArray(9) { 400.0 }

		// 60 s quiet standing (12 upright blk5)
		b.acc.fill(0.05)
		setAllQ(b, doubleArrayOf(1.0, 0.0, 0.0, 0.0))
		val nStand = (60.0 / dt).toInt()
		for (i in 0 until nStand) {
			stepAll(est, dt, false, b, inHold = false)
		}

		// 110 min active wear with reversing wear drift (+2.9 -> -10.5 -> -5.4 deg) & mild posture tilt
		b.acc.fill(0.85)
		val nTot = (6600.0 / dt).toInt()
		for (i in 0 until nTot) {
			val frac = (i * dt) / 6600.0
			val yTrue = if (frac < 0.75) {
				2.9 + (-10.5 - 2.9) * (frac / 0.75)
			} else {
				-10.5 + (-5.4 - (-10.5)) * ((frac - 0.75) / 0.25)
			}
			setAllQ(b, eulerYzxQ(0.5 + 3.5 * frac, yTrue, 0.4 * sin(2.0 * PI * frac)))
			stepAll(est, dt, false, b, inHold = false)
			if ((i + 1) % 500 == 0) {
				svfCor[slot] = IkMath.wrapDeg(-yTrue)
				est.feedSvfAnchors(svfCor, svfMask, svfInfo, 400.0, 180.0, false, false, false)
			}
		}

		val bPre = est.getEstimatedBpcb(slot)
		val bPerp = hypot(bPre[0], bPre[2])
		assertTrue(bPerp < 1.0, "Hallucinated b_perp too large: $bPerp dpm")

		// Yaw reset + 18 min reclined sit at 0 real drift must hold cleanly
		est.onYawReset()
		b.delivered.fill(0.0)
		b.acc.fill(0.02)
		setAllQ(b, eulerYzxQ(-28.0, 0.0, 0.0))
		val nSit = (1080.0 / dt).toInt()
		for (i in 0 until nSit) {
			stepAll(est, dt, true, b, inHold = true)
		}
		val pull = abs(est.getTelemetry().appliedSeatedDeg[slot])
		assertTrue(pull < 0.25, "False reclined sit pull after 2-hr wear: $pull deg")
	}

	@Test
	fun test2_VarPostGuardsUnobservedOrthogonalAxisAfterBlk5() {
		val est = SeatedLyingDriftEstimator(staggerBlocks = false)
		val k = 2
		val dt = 0.04
		val b = TickBufs()
		// 10 full quiet blocks establish strong +4.5 dpm bias along Y only (peers stationary).
		setAllQ(b, doubleArrayOf(1.0, 0.0, 0.0, 0.0))
		for (i in 0..1250) {
			setSlotQ(b, k, yawQ(4.5 * i * dt / 60.0))
			stepAll(est, dt, true, b, inHold = true)
		}
		assertEquals(10L, est.getTelemetry().blk5AdmittedCount[k])
		assertTrue(est.getEstimatedBpcb(k)[1] > 3.5, "Expected learned +4.5 dpm bias along Y, got ${est.getEstimatedBpcb(k)[1]}")
		est.onYawReset()
		b.delivered.fill(0.0)

		// Rotate ONLY slot k 90 deg sideways onto the unobserved orthogonal Z axis with 0.0 dpm true drift.
		// Learned Y-axis bias MUST NOT leak any predicted rate or HOLD pull onto orthogonal Z.
		val sideways = fromToQ(0.0, 0.0, 1.0, 0.0, 1.0, 0.0)
		setAllQ(b, doubleArrayOf(1.0, 0.0, 0.0, 0.0))
		setSlotQ(b, k, sideways)
		for (i in 0..1250) {
			stepAll(est, dt, true, b, inHold = true)
			if (i == 0) {
				assertEquals(0.0, est.getTelemetry().estDriftDpm[k], 1e-9, "Unobserved orthogonal Z axis must predict 0.0 dpm rate immediately")
				assertEquals(0.0, est.getTelemetry().appliedSeatedDeg[k], 1e-12, "Unobserved orthogonal Z axis must emit 0.0 deg HOLD pull")
			}
		}
		val tel = est.getTelemetry()
		assertEquals(20L, tel.blk5AdmittedCount[k])
		assertEquals(0.0, tel.appliedSeatedDeg[k], 1e-6, "Unobserved orthogonal Z axis at 0 dpm must stay at 0.0 deg HOLD pull")
		assertTrue(abs(est.getEstimatedBpcb(k)[2]) < 0.25, "Orthogonal Z bias must stay near 0, got ${est.getEstimatedBpcb(k)[2]}")
		assertTrue(est.getEstimatedBpcb(k)[1] > 3.0, "Learned Y bias must remain preserved while sideways, got ${est.getEstimatedBpcb(k)[1]}")
	}

	@Test
	fun test3_YawResetCapsBloatedAObsAndPreservesNormalState() {
		val est = SeatedLyingDriftEstimator(staggerBlocks = false)
		val b = TickBufs()
		val dt = 0.04
		val k = 2
		var ang = 0.0
		setAllQ(b, doubleArrayOf(1.0, 0.0, 0.0, 0.0))
		val nLearn = (120.0 / dt).toInt()
		for (i in 0 until nLearn) {
			ang += (4.5 / 60.0) * dt
			setSlotQ(b, k, yawQ(ang))
			stepAll(est, dt, true, b, inHold = true)
		}
		val bpSmallPre = est.getEstimatedBpcb(k)
		assertTrue(bpSmallPre[1] > 3.5, "Expected learned +4.5 dpm bias before reset, got ${bpSmallPre[1]}")
		est.onYawReset()
		b.delivered.fill(0.0)
		val bpSmallPost = est.getEstimatedBpcb(k)
		for (c in 0 until 3) {
			assertTrue(
				abs(bpSmallPre[c] - bpSmallPost[c]) < 1e-9,
				"Normal onYawReset altered b_pcb[$c]: ${bpSmallPre[c]} -> ${bpSmallPost[c]}",
			)
		}

		// 15 min at +1.0 dpm on CHEST only, followed by onYawReset() -> preserves b_pcb with bounded PSD floor.
		est.onFullReset()
		b.delivered.fill(0.0)
		setAllQ(b, doubleArrayOf(1.0, 0.0, 0.0, 0.0))
		for (i in 0..22500) {
			setSlotQ(b, k, yawQ(i * dt / 60.0))
			stepAll(est, dt, true, b, inHold = true)
		}
		val bPre15m = est.getEstimatedBpcb(k)[1]
		assertTrue(bPre15m in 0.7..1.3, "Expected ~1.0 dpm after 15 min, got $bPre15m")
		est.onYawReset()
		b.delivered.fill(0.0)
		assertEquals(bPre15m, est.getEstimatedBpcb(k)[1], 1e-9)

		// Post-reset blk5 blocks along Y at +2.5 dpm: bounded 4x4 process noise + PSD reset floor allows clean adaptation > +1.5 dpm.
		val blk5Pre = est.getTelemetry().blk5AdmittedCount[k]
		b.acc.fill(0.02)
		ang = 0.0
		val nAdapt = (305.0 / dt).toInt()
		for (i in 0 until nAdapt) {
			ang += (2.5 / 60.0) * dt
			setSlotQ(b, k, yawQ(ang))
			stepAll(est, dt, true, b, inHold = true)
		}
		val blk5Added = est.getTelemetry().blk5AdmittedCount[k] - blk5Pre
		val bYPost = est.getEstimatedBpcb(k)[1]
		assertTrue(blk5Added >= 60L, "Expected >= 60 admitted post-reset blk5 blocks, got $blk5Added")
		assertTrue(bYPost > 1.5, "Post-reset b_pcb[1] failed to adapt above +1.5 dpm: $bYPost")
	}

	@Test
	fun test4_PreservesSlow2DpmDriftAnd3AxisTracking() {
		val est = SeatedLyingDriftEstimator(staggerBlocks = false)
		val b = TickBufs()
		val dt = 0.04
		val slot = 1
		var cum = 0.0

		// 100 s quiet standing (20 blk5) + 140 s walking + 133 s sit at genuine +2.0 dpm on WAIST only
		setAllQ(b, doubleArrayOf(1.0, 0.0, 0.0, 0.0))
		b.acc.fill(0.05)
		val nQuiet = (100.0 / dt).toInt()
		for (i in 0 until nQuiet) {
			cum += (2.0 / 60.0) * dt
			setSlotQ(b, slot, yawQ(cum))
			stepAll(est, dt, false, b, inHold = false)
		}
		b.acc.fill(0.80)
		val nWalk = (140.0 / dt).toInt()
		for (i in 0 until nWalk) {
			cum += (2.0 / 60.0) * dt
			setSlotQ(b, slot, yawQ(cum))
			stepAll(est, dt, false, b, inHold = false)
		}
		b.acc.fill(0.02)
		val a0 = est.getTelemetry().appliedSeatedDeg[slot]
		val c0 = cum
		val nSit = (133.0 / dt).toInt()
		for (i in 0 until nSit) {
			cum += (2.0 / 60.0) * dt
			setSlotQ(b, slot, yawQ(cum))
			stepAll(est, dt, true, b, inHold = true)
		}
		val dTrue = cum - c0
		val dApp = est.getTelemetry().appliedSeatedDeg[slot] - a0
		assertTrue(abs(dTrue + dApp) < 1.5, "Slow 2.0 dpm drift suppressed: true=$dTrue, app=$dApp")

		// Verify 3-axis learning across 3 orthogonal quiet postures on CHEST only (peers stationary) -> learnedAxisCount 1 -> 2 -> 3
		val est3 = SeatedLyingDriftEstimator(staggerBlocks = false)
		val b3 = TickBufs()
		val qM = eulerYzxQ(35.0, -50.0, 28.0)
		val poses = arrayOf(
			doubleArrayOf(1.0, 0.0, 0.0, 0.0),
			fromToQ(0.0, 0.0, 1.0, 0.0, 1.0, 0.0),
			fromToQ(1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
		)
		var cum3 = 0.0
		val mTmp = DoubleArray(9)
		val bTrue = doubleArrayOf(2.5, -3.0, 2.0)
		val nPose = (180.0 / dt).toInt()
		setAllQ(b3, doubleArrayOf(1.0, 0.0, 0.0, 0.0))
		b3.acc.fill(0.01)
		for (idxP in poses.indices) {
			val qp = poses[idxP]
			val qm = qmul(qp, qM)
			IkMath.quatToMat3(qm[1], qm[2], qm[3], qm[0], mTmp, 0)
			val gn = sqrt(mTmp[3] * mTmp[3] + mTmp[4] * mTmp[4] + mTmp[5] * mTmp[5])
			val gx = mTmp[3] / gn
			val gy = mTmp[4] / gn
			val gz = mTmp[5] / gn
			val rate = gx * bTrue[0] + gy * bTrue[1] + gz * bTrue[2]
			for (i in 0 until nPose) {
				cum3 += (rate / 60.0) * dt
				setSlotQ(b3, 2, qmul(qmul(yawQ(cum3), qp), qM))
				stepAll(est3, dt, true, b3, inHold = true)
			}
			assertEquals(idxP + 1, est3.getTelemetry().learnedAxisCount[2])
		}
		val bEst = est3.getEstimatedBpcb(2)
		for (c in 0..2) {
			assertTrue(abs(bEst[c] - bTrue[c]) < 0.75, "Axis $c error: true=${bTrue[c]}, est=${bEst[c]}")
		}
	}

	@Test
	fun test5_Rollover1TickSvfGlitchHuberWeighted() {
		// Verify legacy feedSvfAnchors compatibility hook is a safe finite no-op and single-block
		// 1-shot outlier yaw steps are Huber-bounded without NaN/Inf or runaway bias.
		val est = SeatedLyingDriftEstimator(staggerBlocks = false)
		val b = TickBufs()
		val dt = 0.04
		val slot = 2
		val svfCor = DoubleArray(9) { -170.0 }
		val svfMask = BooleanArray(9) { it == slot }
		val svfInfo = DoubleArray(9) { 400.0 }

		setAllQ(b, doubleArrayOf(1.0, 0.0, 0.0, 0.0))
		b.acc.fill(0.01)
		// Establish 60 s calm baseline (0.0 dpm)
		repeat(60 * 25 + 1) { stepAll(est, dt, true, b, inHold = true) }
		// Legacy SVF4 hook must stay a clean no-op (zero state corruption, svfAnchorCount == 0)
		est.feedSvfAnchors(svfCor, svfMask, svfInfo, 400.0, 180.0, false, false, false)
		assertEquals(0L, est.getTelemetry().svfAnchorCount[slot])

		// Inject a single isolated +14 dpm outlier block on CHEST, then return to 0.0 dpm for 60 s
		var yaw = 0.0
		for (i in 0 until 125) {
			yaw += (14.0 / 60.0) * dt
			setSlotQ(b, slot, yawQ(yaw))
			stepAll(est, dt, true, b, inHold = true)
		}
		val byImm = est.getEstimatedBpcb(slot)[1]
		assertTrue(byImm.isFinite() && abs(byImm) < 2.5, "Single-block outlier must stay Huber-bounded, got $byImm dpm")

		repeat(60 * 25) { stepAll(est, dt, true, b, inHold = true) }
		val byPost = est.getEstimatedBpcb(slot)[1]
		assertTrue(byPost.isFinite() && abs(byPost) < 0.5, "Post-outlier quiet recovery must return near 0, got $byPost dpm")
	}
}

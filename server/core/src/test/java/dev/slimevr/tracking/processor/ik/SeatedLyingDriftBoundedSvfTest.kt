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
 * Tier-1 regression tests for `SeatedLyingDriftEstimator` bounded SVF4 spans,
 * always-on posterior variance shrinkage, and yaw-reset `A_obs` trace capping
 * (1-to-1 Kotlin port of SHARK `072b293` / `test_seated_drift_bounded_svf.py`).
 *
 * Use real timed samples to exercise long wear, an unobserved rotation axis,
 * reset and adaptation, 3D bias learning, and a bad anchor at the span boundary.
 *
 * Tier: Tier 1 (pure data/logic, parallel-safe, zero shared mutable state).
 * Headroom budget: 1 core, < 0.5 GB RAM.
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
		val m = DoubleArray(9)
	}

	companion object {
		private const val DEG_TO_RAD = PI / 180.0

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

		private fun setAllQ(b: TickBufs, q: DoubleArray) {
			IkMath.quatToMat3(q[1], q[2], q[3], q[0], b.m, 0)
			val upY = b.m[4]
			val yawD = IkMath.verticalYawDegFromMat3(b.m, 0)
			b.qw.fill(q[0])
			b.qx.fill(q[1])
			b.qy.fill(q[2])
			b.qz.fill(q[3])
			b.au.fill(upY)
			b.ay.fill(yawD)
		}

		private fun stepAll(
			est: SeatedLyingDriftEstimator,
			dt: Double,
			seated: Boolean,
			b: TickBufs,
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

		// 60 s quiet standing (10 upright blk5)
		b.acc.fill(0.05)
		setAllQ(b, doubleArrayOf(1.0, 0.0, 0.0, 0.0))
		val nStand = (60.0 / dt).toInt()
		for (i in 0 until nStand) {
			stepAll(est, dt, false, b)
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
			stepAll(est, dt, false, b)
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
		b.acc.fill(0.02)
		setAllQ(b, eulerYzxQ(-28.0, 0.0, 0.0))
		val nSit = (1080.0 / dt).toInt()
		for (i in 0 until nSit) {
			stepAll(est, dt, true, b)
		}
		val pull = abs(est.getTelemetry().appliedSeatedDeg[slot])
		assertTrue(pull < 0.25, "False reclined sit pull after 2-hr wear: $pull deg")
	}

	@Test
	fun test2_VarPostGuardsUnobservedOrthogonalAxisAfterBlk5() {
		val est = SeatedLyingDriftEstimator(staggerBlocks = false)
		val k = 2
		val b = TickBufs()
		// 10 full quiet blocks establish precision along Y only.
		repeat(1251) { stepAll(est, 0.04, true, b) }
		assertEquals(10L, est.getTelemetry().blk5AdmittedCount[k])
		est.onYawReset()
		// One block at 4 dpm with Z vertical. Huber weight = (3.5 / 4) / 2.5^2 = 0.14.
		// Posterior mean 1.867 dpm is above the noise-only deadband 1.497,
		// but below the posterior deadband 2.191. The output must remain zero.
		val sideways = fromToQ(0.0, 0.0, 1.0, 0.0, 1.0, 0.0)
		for (i in 0..125) {
			setAllQ(b, qmul(yawQ(4.0 * i * 0.04 / 60.0), sideways))
			stepAll(est, 0.04, true, b)
		}
		assertEquals(11L, est.getTelemetry().blk5AdmittedCount[k])
		assertEquals(4.0 * 0.14 / 0.30, est.getEstimatedBpcb(k)[2], 1e-8)
		val estZ = est.getTelemetry().estDriftDpm[k]
		assertTrue(abs(estZ) < 1e-12, "Unobserved orthogonal b_z should be shrunk to 0, got $estZ dpm")
	}

	@Test
	fun test3_YawResetCapsBloatedAObsAndPreservesNormalState() {
		val est = SeatedLyingDriftEstimator(staggerBlocks = false)
		val b = TickBufs()
		val dt = 0.04
		var ang = 0.0
		val nLearn = (120.0 / dt).toInt()
		for (i in 0 until nLearn) {
			ang += (4.5 / 60.0) * dt
			setAllQ(b, yawQ(ang))
			stepAll(est, dt, true, b)
		}
		val bpSmallPre = est.getEstimatedBpcb(2)
		est.onYawReset()
		val bpSmallPost = est.getEstimatedBpcb(2)
		for (c in 0 until 3) {
			assertTrue(
				abs(bpSmallPre[c] - bpSmallPost[c]) < 1e-9,
				"Normal onYawReset altered b_pcb[$c]: ${bpSmallPre[c]} -> ${bpSmallPost[c]}",
			)
		}

		// 15 min at 1 dpm accumulates more than the maximum reset weight.
		val k = 2
		est.onFullReset()
		for (i in 0..22500) {
			setAllQ(b, yawQ(i * dt / 60.0))
			stepAll(est, dt, true, b)
		}
		val limit = SeatedLyingDriftEstimator.YAW_RESET_A_OBS_TRACE_CAP
		val cappedBias = limit / (limit + 0.16)
		assertTrue(est.getEstimatedBpcb(k)[1] > cappedBias)
		est.onYawReset()
		assertEquals(cappedBias, est.getEstimatedBpcb(k)[1], 1e-8)

		// Feed post-reset blk5 blocks along Y at +2.5 dpm: trace cap allows clean adaptation > +1.5 dpm
		val blk5Pre = est.getTelemetry().blk5AdmittedCount[k]
		b.acc.fill(0.02)
		ang = 0.0
		val nAdapt = (305.0 / dt).toInt()
		for (i in 0 until nAdapt) {
			ang += (2.5 / 60.0) * dt
			setAllQ(b, yawQ(ang))
			stepAll(est, dt, true, b)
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
		val svfCor = DoubleArray(9)
		val svfMask = BooleanArray(9)
		svfMask[slot] = true
		val svfInfo = DoubleArray(9) { 400.0 }
		var cum = 0.0

		// 100 s quiet standing (20 blk5) + 140 s walking SVF4 + 133 s sit at genuine +2.0 dpm
		b.acc.fill(0.05)
		val nQuiet = (100.0 / dt).toInt()
		for (i in 0 until nQuiet) {
			cum += (2.0 / 60.0) * dt
			setAllQ(b, yawQ(cum))
			stepAll(est, dt, false, b)
		}
		b.acc.fill(0.80)
		val nWalk = (140.0 / dt).toInt()
		for (i in 0 until nWalk) {
			cum += (2.0 / 60.0) * dt
			setAllQ(b, yawQ(cum))
			stepAll(est, dt, false, b)
			if ((i + 1) % 250 == 0) {
				svfCor[slot] = IkMath.wrapDeg(-cum)
				est.feedSvfAnchors(svfCor, svfMask, svfInfo, 400.0, 180.0, false, false, false)
			}
		}
		b.acc.fill(0.02)
		val a0 = est.getTelemetry().appliedSeatedDeg[slot]
		val c0 = cum
		val nSit = (133.0 / dt).toInt()
		for (i in 0 until nSit) {
			cum += (2.0 / 60.0) * dt
			setAllQ(b, yawQ(cum))
			stepAll(est, dt, true, b)
		}
		val dTrue = cum - c0
		val dApp = est.getTelemetry().appliedSeatedDeg[slot] - a0
		assertTrue(abs(dTrue + dApp) < 1.0, "Slow 2.0 dpm drift suppressed: true=$dTrue, app=$dApp")

		// Verify 3-axis learning (180 s SVF4 on g0 -> 1 axis; 180 s blk5 on g1 -> 2; 180 s blk5 on g2 -> 3)
		val est3 = SeatedLyingDriftEstimator(staggerBlocks = false)
		val b3 = TickBufs()
		val qM = eulerYzxQ(35.0, -50.0, 28.0)
		val poses = arrayOf(
			doubleArrayOf(1.0, 0.0, 0.0, 0.0),
			fromToQ(0.0, 0.0, 1.0, 0.0, 1.0, 0.0),
			fromToQ(1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
		)
		val svfMask2 = BooleanArray(9)
		svfMask2[2] = true
		var cum3 = 0.0
		val mTmp = DoubleArray(9)
		val bTrue = doubleArrayOf(2.5, -3.0, 2.0)
		val nPose = (180.0 / dt).toInt()
		for (idxP in poses.indices) {
			val qp = poses[idxP]
			val qm = qmul(qp, qM)
			IkMath.quatToMat3(qm[1], qm[2], qm[3], qm[0], mTmp, 0)
			val gn = sqrt(mTmp[3] * mTmp[3] + mTmp[4] * mTmp[4] + mTmp[5] * mTmp[5])
			val gx = mTmp[3] / gn
			val gy = mTmp[4] / gn
			val gz = mTmp[5] / gn
			val rate = gx * bTrue[0] + gy * bTrue[1] + gz * bTrue[2]
			b3.acc.fill(if (idxP == 0) 0.40 else 0.0)
			for (i in 0 until nPose) {
				cum3 += (rate / 60.0) * dt
				setAllQ(b3, qmul(qmul(yawQ(cum3), qp), qM))
				stepAll(est3, dt, idxP > 0, b3)
				if (idxP == 0 && (i + 1) % 125 == 0) {
					svfCor[2] = IkMath.wrapDeg(-cum3)
					est3.feedSvfAnchors(svfCor, svfMask2, svfInfo, 400.0, 180.0, false, false, false)
				}
			}
			assertEquals(idxP + 1, est3.getTelemetry().learnedAxisCount[2])
		}
	}

	@Test
	fun test5_Rollover1TickSvfGlitchHuberWeighted() {
		val est = SeatedLyingDriftEstimator(staggerBlocks = false)
		val b = TickBufs()
		b.acc.fill(0.85)
		setAllQ(b, doubleArrayOf(1.0, 0.0, 0.0, 0.0))
		val dt = 0.04
		val slot = 2
		val svfCor = DoubleArray(9)
		val svfMask = BooleanArray(9)
		svfMask[slot] = true
		val svfInfo = DoubleArray(9) { 400.0 }

		var glitched = false
		var spanMinutes = 0.0
		var byImm = 0.0
		var shrunkImm = 0.0
		val nTot = (720.0 / dt).toInt()
		for (i in 0 until nTot) {
			spanMinutes += dt / 60.0
			stepAll(est, dt, false, b)
			if ((i + 1) % 500 == 0) {
				val phiN = spanMinutes
				if (!glitched && phiN >= SeatedLyingDriftEstimator.PHI_SVF_SPAN_MAX_MIN) {
					svfCor[slot] = -170.0
					glitched = true
					est.feedSvfAnchors(svfCor, svfMask, svfInfo, 400.0, 180.0, false, false, false)
					val count = est.getTelemetry().svfAnchorCount[slot]
					assertEquals((i + 1L) / 500, count)
					// A second update at the same instant must be rejected even across rollover.
					est.feedSvfAnchors(svfCor, svfMask, svfInfo, 400.0, 180.0, false, false, false)
					assertEquals(count, est.getTelemetry().svfAnchorCount[slot])
					byImm = est.getEstimatedBpcb(slot)[1]
					shrunkImm = est.getTelemetry().estDriftDpm[slot]
				} else {
					svfCor[slot] = 0.0
					est.feedSvfAnchors(svfCor, svfMask, svfInfo, 400.0, 180.0, false, false, false)
				}
			}
		}

		val byPost = est.getEstimatedBpcb(slot)[1]
		val shrunkPost = est.getTelemetry().estDriftDpm[slot]
		assertTrue(glitched, "Rollover tick (phi_norm >= PHI_SVF_SPAN_MAX_MIN) was never reached")
		assertTrue(abs(byImm) < 0.05, "Immediate rollover glitch bias too large: $byImm dpm")
		assertEquals(0.0, shrunkImm, 0.0, "Immediate shrunk drift non-zero after rollover glitch: $shrunkImm")
		assertTrue(abs(byPost) < 0.05, "Post-rollover span glitch bias too large: $byPost dpm")
		assertEquals(0.0, shrunkPost, 0.0, "Post-rollover shrunk drift non-zero: $shrunkPost")
	}
}

package dev.slimevr.tracking.processor.ik

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.util.Random
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tan

/**
 * Tier-1 verification tests for Brick 3B (`SeatedLyingDriftEstimator` Loewner-dominant
 * `aInv3x3` forward-sub solver, `IkMath.quatDeltaOmegaDps`, and `DspFilters` Butterworth/FFT).
 *
 * Invariants tested:
 * 1. Check the three-axis posterior covariance against a full 5x5 inverse
 *    for both independent and correlated measurements.
 * 2. `IkMath.quatDeltaOmegaDps` matches matrix `log(R_cur * R_prev^T) / dt` to `< 1e-11`
 *    across random 3D rotations (including antipodal `-q` flips), FP32 1-ULP jitter,
 *    exact identity, and large steps `> 170 deg` without `pi`-singularity.
 * 3. `DspFilters.stepButter4TptVec3` matches reference 2-stage Cytomic TPT-SVF Butterworth
 *    to `< 1e-14`, preserves DC steady state, and flushes `< 1e-20` subnormals to `0.0`.
 * 4. `DspFilters.initRadix2FftTables` / `makeHannWindow` / `radix2FftInPlace` match direct
 *    DFT to `< 1e-11` and preserve exact Hann window symmetry.
 * 5. A two-boundary `(40, 50] ms` bracketed hitch advances the time-weighted hip and STFT
 *    25 Hz grids once per completed 40 ms bin (2 bins) while recording discrete `g_pcb`
 *    once at the final crossed boundary (`blkGCount` +1), preserving exact 125 hip bins
 *    at 5 s and 500 STFT samples + slow-turn veto at 20 s.
 * 6. A delayed tick (`dt > 40 ms`) where all previously active slots fail receipt gating and
 *    only a newly reconnected slot (`hasPrevBinQ = false`) is fresh restarts the staggered grid.
 *
 * Tier: Tier 1 (pure data/logic, parallel-safe, zero shared mutable state).
 * Headroom budget: <= 1 core, < 128 MB RAM.
 */
class Brick3SeatedDriftTest {

	companion object {
		private const val DEG_TO_RAD = PI / 180.0
		private const val RAD_TO_DEG = 180.0 / PI

		private fun qMul(a: DoubleArray, b: DoubleArray): DoubleArray = doubleArrayOf(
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

		/** Independent full `5x5` inverse via Cholesky (`L L^T = A`) for ground-truth comparison. */
		private fun invertSpd5x5(aFlat: DoubleArray): DoubleArray {
			val n = 5
			val l = DoubleArray(n * n)
			val x = DoubleArray(n)
			val rhs = DoubleArray(n)
			val inv = DoubleArray(n * n)
			assertTrue(IkMath.solveSpdCholeskyInPlace(n, aFlat, rhs, x, l, regEps = 1e-12))
			for (col in 0 until n) {
				rhs.fill(0.0)
				rhs[col] = 1.0
				assertTrue(IkMath.solveFromCholeskyInPlace(n, l, rhs, x))
				for (row in 0 until n) {
					inv[row * n + col] = x[row]
				}
			}
			return inv
		}

		/** Reference matrix SO(3) log map `log(R_cur * R_prev^T) / dt` in deg/s. */
		private fun refMat3So3LogDps(rCur: DoubleArray, rPrev: DoubleArray, dtS: Double, out3: DoubleArray) {
			val dR = DoubleArray(9)
			IkMath.mat3MulTransB(rCur, 0, rPrev, 0, dR, 0)
			val w0 = dR[7] - dR[5]
			val w1 = dR[2] - dR[6]
			val w2 = dR[3] - dR[1]
			val wn = sqrt(w0 * w0 + w1 * w1 + w2 * w2)
			val tr = dR[0] + dR[4] + dR[8]
			val theta = atan2(0.5 * wn, 0.5 * (tr - 1.0))
			val scale = (if (wn > 1e-6) theta / max(wn, 1e-12) else 0.5) * RAD_TO_DEG / max(dtS, 1e-4)
			out3[0] = w0 * scale
			out3[1] = w1 * scale
			out3[2] = w2 * scale
		}

		private fun quadForm3(m3: DoubleArray, gx: Double, gy: Double, gz: Double): Double {
			val r0 = m3[0] * gx + m3[1] * gy + m3[2] * gz
			val r1 = m3[3] * gx + m3[4] * gy + m3[5] * gz
			val r2 = m3[6] * gx + m3[7] * gy + m3[8] * gz
			return gx * r0 + gy * r1 + gz * r2
		}

		private fun assertAInv3x3MatchesFullAndDominatesVarNoise(
			a5: DoubleArray,
			aPrior5: DoubleArray,
			stageLabel: String,
		) {
			val l = DoubleArray(25)
			assertTrue(IkMath.solveSpdCholeskyInPlace(5, a5, DoubleArray(5), DoubleArray(5), l, regEps = 1e-12))
			val aInv3 = DoubleArray(9)
			IkMath.inverseLeading3FromCholesky(5, l, aInv3, DoubleArray(15))
			val aInv5 = invertSpd5x5(a5)

			// 1. Exact symmetry and element-wise parity with top-left 3x3 of full 5x5 A^-1
			for (r in 0 until 3) {
				for (c in 0 until 3) {
					assertEquals(
						aInv3[r * 3 + c],
						aInv3[c * 3 + r],
						0.0,
						"$stageLabel: aInv3x3 not bit-symmetric at ($r,$c)",
					)
					assertEquals(
						aInv5[r * 5 + c],
						aInv3[r * 3 + c],
						1e-13,
						"$stageLabel: aInv3x3($r,$c) mismatch vs full 5x5 A^-1",
					)
				}
			}

			// 2. Compute frequentist Cov_b_noise = (A^-1 A_obs A^-1)[0..2, 0..2]
			val aObs5 = DoubleArray(25) { i -> a5[i] - aPrior5[i] }
			val tmp = DoubleArray(15)
			for (r in 0 until 3) {
				for (c in 0 until 5) {
					var s = 0.0
					for (k in 0 until 5) s += aInv5[r * 5 + k] * aObs5[k * 5 + c]
					tmp[r * 5 + c] = s
				}
			}
			val covNoise3 = DoubleArray(9)
			for (r in 0 until 3) {
				for (c in 0 until 3) {
					var s = 0.0
					for (k in 0 until 5) s += tmp[r * 5 + k] * aInv5[k * 5 + c]
					covNoise3[r * 3 + c] = s
				}
			}

			// 3. Verify g^T aInv3x3 g == g^T (A^-1)_{0..2} g (< 1e-13) AND strictly > varNoise
			val dirs = arrayOf(
				doubleArrayOf(1.0, 0.0, 0.0),
				doubleArrayOf(0.0, 1.0, 0.0),
				doubleArrayOf(0.0, 0.0, 1.0),
				doubleArrayOf(1.0, 1.0, 0.0),
				doubleArrayOf(1.0, 0.0, -1.0),
				doubleArrayOf(0.0, 1.0, 1.0),
				doubleArrayOf(1.0, -2.0, 3.0),
				doubleArrayOf(-2.0, 1.0, -1.5),
			)
			for (d in dirs) {
				val invN = 1.0 / sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
				val gx = d[0] * invN
				val gy = d[1] * invN
				val gz = d[2] * invN
				val varPostFast = quadForm3(aInv3, gx, gy, gz)
				val varPostFull =
					gx *
						(aInv5[0] * gx + aInv5[1] * gy + aInv5[2] * gz) +
						gy *
						(aInv5[5] * gx + aInv5[6] * gy + aInv5[7] * gz) +
						gz *
						(aInv5[10] * gx + aInv5[11] * gy + aInv5[12] * gz)
				val varNoise = quadForm3(covNoise3, gx, gy, gz)
				assertEquals(
					varPostFull,
					varPostFast,
					1e-13,
					"$stageLabel: g^T aInv3x3 g diverged from full 5x5 A^-1",
				)
				assertTrue(
					varPostFast > varNoise,
					"$stageLabel: Loewner dominance violated: varPost=$varPostFast <= varNoise=$varNoise",
				)
			}
		}
	}

	@Test
	fun test1_BiasCovarianceMatchesFullInverseAndDominatesNoise() {
		val prior = DoubleArray(25)
		for (i in 0..2) prior[6 * i] = 0.16
		prior[18] = 1.0 / 36
		prior[24] = 1e-4
		val a = prior.copyOf()
		assertAInv3x3MatchesFullAndDominatesVarNoise(a, prior, "cold")
		val random = Random(20261210L)
		repeat(80) { step ->
			// A static bias observation uses gravity only. Motion also couples walking and intercept.
			val h = DoubleArray(5) { if (step < 20 && it >= 3) 0.0 else random.nextGaussian() }
			for (i in 0..4) for (j in 0..4) a[i * 5 + j] += h[i] * h[j]
			assertAInv3x3MatchesFullAndDominatesVarNoise(a, prior, "sample $step")
		}
	}

	@Test
	fun test2_QuatDeltaOmegaDpsMatchesMatrixLogAcrossRandomUlpAndLargeAngles() {
		val rng = Random(20261210L)
		val rPrev = DoubleArray(9)
		val rCur = DoubleArray(9)
		val omQuat = DoubleArray(3)
		val omMat = DoubleArray(3)

		// 2a. 200 random 3D rotations (including antipodal -q hemisphere flips & unnormalized inputs)
		for (trial in 0 until 200) {
			val qPrev = axisAngleQ(rng.nextGaussian(), rng.nextGaussian(), rng.nextGaussian(), rng.nextDouble() * PI)
			val angRad = 1e-4 + rng.nextDouble() * (165.0 * DEG_TO_RAD)
			val dq = axisAngleQ(rng.nextGaussian(), rng.nextGaussian(), rng.nextGaussian(), angRad)
			val qCur = qMul(dq, qPrev)
			val dtS = 0.005 + rng.nextDouble() * 0.20

			IkMath.quatToMat3(qPrev[1], qPrev[2], qPrev[3], qPrev[0], rPrev, 0)
			IkMath.quatToMat3(qCur[1], qCur[2], qCur[3], qCur[0], rCur, 0)
			refMat3So3LogDps(rCur, rPrev, dtS, omMat)

			val signFlip = if ((trial and 1) == 1) -1.0 else 1.0
			val scaleC = 0.5 + rng.nextDouble() * 2.0
			val scaleP = 0.5 + rng.nextDouble() * 2.0
			IkMath.quatDeltaOmegaDps(
				cw = signFlip * scaleC * qCur[0],
				cx = signFlip * scaleC * qCur[1],
				cy = signFlip * scaleC * qCur[2],
				cz = signFlip * scaleC * qCur[3],
				pw = scaleP * qPrev[0],
				px = scaleP * qPrev[1],
				py = scaleP * qPrev[2],
				pz = scaleP * qPrev[3],
				dtS = dtS,
				out3 = omQuat,
				outOff = 0,
			)
			for (c in 0 until 3) {
				assertEquals(
					omMat[c],
					omQuat[c],
					1e-11 * max(1.0, abs(omMat[c])),
					"Trial $trial axis $c mismatch: mat=${omMat[c]}, quat=${omQuat[c]}",
				)
			}
		}

		// 2b. Exact identity & FP32 1-ULP noise
		val qBase = axisAngleQ(0.3, -0.8, 0.5, 1.23)
		IkMath.quatDeltaOmegaDps(qBase[0], qBase[1], qBase[2], qBase[3], qBase[0], qBase[1], qBase[2], qBase[3], 0.04, omQuat)
		assertEquals(0.0, omQuat[0], 1e-12)
		assertEquals(0.0, omQuat[1], 1e-12)
		assertEquals(0.0, omQuat[2], 1e-12)

		val fw = Math.nextUp(qBase[0].toFloat()).toDouble()
		val fx = Math.nextDown(qBase[1].toFloat()).toDouble()
		val fy = Math.nextUp(qBase[2].toFloat()).toDouble()
		val fz = Math.nextDown(qBase[3].toFloat()).toDouble()
		IkMath.quatDeltaOmegaDps(fw, fx, fy, fz, qBase[0].toFloat().toDouble(), qBase[1].toFloat().toDouble(), qBase[2].toFloat().toDouble(), qBase[3].toFloat().toDouble(), 0.04, omQuat)
		val ulpMag = sqrt(omQuat[0] * omQuat[0] + omQuat[1] * omQuat[1] + omQuat[2] * omQuat[2])
		assertTrue(ulpMag < 1e-3, "1-ULP Float32 jitter spiked omega to $ulpMag deg/s")

		// 2c. Large angles > 170 deg (singularity-free near pi)
		val largeAnglesDeg = doubleArrayOf(171.0, 175.5, 178.5, 179.9)
		for (deg in largeAnglesDeg) {
			val ax = doubleArrayOf(0.4, -0.7, 0.5916079783099616)
			val axN = sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2])
			val ux = ax[0] / axN
			val uy = ax[1] / axN
			val uz = ax[2] / axN
			val dtS = 0.25
			val qPrev = axisAngleQ(-0.2, 0.9, -0.35, 0.91)
			val dq = axisAngleQ(ux, uy, uz, deg * DEG_TO_RAD)
			val qCur = qMul(dq, qPrev)
			IkMath.quatDeltaOmegaDps(qCur[0], qCur[1], qCur[2], qCur[3], qPrev[0], qPrev[1], qPrev[2], qPrev[3], dtS, omQuat)
			val expRate = deg / dtS
			assertEquals(ux * expRate, omQuat[0], 1e-11)
			assertEquals(uy * expRate, omQuat[1], 1e-11)
			assertEquals(uz * expRate, omQuat[2], 1e-11)
		}
	}

	@Test
	fun test3_Butter4TptVec3AndRadix2FftLayer1Parity() {
		// 3a. DspFilters.stepButter4TptVec3 parity vs reference 2-stage Cytomic TPT-SVF + DC steady state + FTZ
		val s1 = DoubleArray(6)
		val s2 = DoubleArray(6)
		val out = DoubleArray(3)
		val rS1 = DoubleArray(6)
		val rS2 = DoubleArray(6)
		val q1 = 0.541196100146197
		val q2 = 1.3065629648763766

		// DC steady-state preservation when s2 is initialized to constant input
		val dc = doubleArrayOf(1.25, -0.75, 2.5)
		for (st in 0..1) {
			for (c in 0..2) s2[st * 3 + c] = dc[c]
		}
		DspFilters.stepButter4TptVec3(dc[0], dc[1], dc[2], 0.02, 3.0, s1, s2, out)
		for (c in 0..2) assertEquals(dc[c], out[c], 1e-14)

		// Dynamic multi-dt waveform parity
		s1.fill(0.0)
		s2.fill(0.0)
		for (i in 0 until 200) {
			val dt = 0.015 + 0.01 * (i % 3)
			val x0 = sin(0.3 * i) + 0.4 * cos(1.7 * i)
			val x1 = -0.8 * cos(0.2 * i)
			val x2 = 0.5 * sin(0.9 * i) - 0.3
			DspFilters.stepButter4TptVec3(x0, x1, x2, dt, 4.2, s1, s2, out)

			val dtC = dt.coerceIn(1e-3, 0.05)
			val g = tan(PI * min(4.2, 0.4 / dtC) * dtC)
			val ref = doubleArrayOf(x0, x1, x2)
			for (st in 0..1) {
				val k = 1.0 / if (st == 0) q1 else q2
				val a1 = 1.0 / (1.0 + g * (g + k))
				val a2 = g * a1
				val a3 = g * a2
				val o = st * 3
				for (c in 0..2) {
					val v3 = ref[c] - rS2[o + c]
					val v1 = a1 * rS1[o + c] + a2 * v3
					val v2 = rS2[o + c] + a2 * rS1[o + c] + a3 * v3
					rS1[o + c] = DspFilters.flushDenormal(2.0 * v1 - rS1[o + c])
					rS2[o + c] = DspFilters.flushDenormal(2.0 * v2 - rS2[o + c])
					ref[c] = v2
				}
			}
			for (c in 0..2) assertEquals(ref[c], out[c], 1e-14)
		}

		// FTZ flush on tiny decaying states
		s1.fill(1e-25)
		s2.fill(-1e-25)
		DspFilters.stepButter4TptVec3(0.0, 0.0, 0.0, 0.02, 3.0, s1, s2, out)
		for (i in 0 until 6) {
			assertEquals(0.0, s1[i], 0.0)
			assertEquals(0.0, s2[i], 0.0)
		}

		// 3b. DspFilters.makeHannWindow + initRadix2FftTables + radix2FftInPlace
		val hann = DspFilters.makeHannWindow(128)
		assertEquals(0.0, hann[0], 1e-15)
		assertEquals(0.0, hann[127], 1e-15)
		for (i in 0 until 64) {
			assertEquals(hann[i], hann[127 - i], 1e-15)
		}

		val n = 128
		val re = DoubleArray(n) { i -> cos(2.0 * PI * 5.0 * i / n) + 0.4 * sin(2.0 * PI * 19.0 * i / n) }
		val im = DoubleArray(n) { i -> -0.7 * sin(2.0 * PI * 11.0 * i / n) }
		val reIn = re.copyOf()
		val imIn = im.copyOf()
		val cosT = DoubleArray(n ushr 1)
		val sinT = DoubleArray(n ushr 1)
		DspFilters.initRadix2FftTables(n, cosT, sinT)
		DspFilters.radix2FftInPlace(re, im, cosT, sinT)
		for (k in 0 until n) {
			var sRe = 0.0
			var sIm = 0.0
			for (m in 0 until n) {
				val ang = 2.0 * PI * k * m / n
				val c = cos(ang)
				val s = sin(ang)
				sRe += reIn[m] * c + imIn[m] * s
				sIm += imIn[m] * c - reIn[m] * s
			}
			assertEquals(sRe, re[k], 1e-11)
			assertEquals(sIm, im[k], 1e-11)
		}
	}

	/**
	 * Invariant: A single late packet `dt in (40, 50] ms` straddling two `40 ms` boundaries
	 * advances the time-weighted hip and STFT 25 Hz grids once per completed 40 ms bin
	 * while recording discrete `g_pcb` once at the final crossed boundary (`blkGCount` +1),
	 * preserving exact 5 s block admission and signed yaw-drift rate parity.
	 * Tier 1 (pure data/logic, parallel-safe, <= 1 core, < 128 MB RAM).
	 */
	@Test
	fun test4_TwoBoundaryHitchDoesNotDuplicateHipStftOrGpcbSamples() {
		fun newBufs(): Array<Any> {
			val rawQx = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
			val rawQy = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
			val rawQz = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
			val rawQw = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS) { 1.0 }
			val acc = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
			val fresh = BooleanArray(SeatedLyingDriftEstimator.NUM_IMUS) { true }
			val adjYaw = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
			val adjUpY = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS) { 1.0 }
			val curApplied = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
			val deltaApplied = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
			return arrayOf(rawQx, rawQy, rawQz, rawQw, acc, fresh, adjYaw, adjUpY, curApplied, deltaApplied)
		}

		fun runControl(): Double {
			val est = SeatedLyingDriftEstimator(staggerBlocks = false)
			val b = newBufs()
			val rawQx = b[0] as DoubleArray
			val rawQy = b[1] as DoubleArray
			val rawQz = b[2] as DoubleArray
			val rawQw = b[3] as DoubleArray
			val acc = b[4] as DoubleArray
			val fresh = b[5] as BooleanArray
			val adjYaw = b[6] as DoubleArray
			val adjUpY = b[7] as DoubleArray
			val curApplied = b[8] as DoubleArray
			val deltaApplied = b[9] as DoubleArray
			var time = 0.0
			fun sample(dt: Double) {
				time += dt
				val half = 3.0 * DEG_TO_RAD * time / 120.0
				rawQy[2] = sin(half)
				rawQw[2] = cos(half)
				est.stepTick(
					dt, false, true, true, true,
					rawQx, rawQy, rawQz, rawQw, acc, fresh, adjYaw, adjUpY, curApplied, deltaApplied,
				)
			}
			sample(0.005)
			repeat(124) { sample(0.04) }
			sample(0.039)
			repeat(7) { sample(0.006) }
			repeat(123) { sample(0.04) }
			sample(0.039)
			assertEquals(2L, est.latestTelemetry.blk5AdmittedCount[2])
			return est.getEstimatedBpcb(2)[1]
		}

		val est = SeatedLyingDriftEstimator(staggerBlocks = false)
		val b = newBufs()
		val rawQx = b[0] as DoubleArray
		val rawQy = b[1] as DoubleArray
		val rawQz = b[2] as DoubleArray
		val rawQw = b[3] as DoubleArray
		val acc = b[4] as DoubleArray
		val fresh = b[5] as BooleanArray
		val adjYaw = b[6] as DoubleArray
		val adjUpY = b[7] as DoubleArray
		val curApplied = b[8] as DoubleArray
		val deltaApplied = b[9] as DoubleArray
		var time = 0.0
		fun sample(dt: Double) {
			time += dt
			val half = 3.0 * DEG_TO_RAD * time / 120.0
			rawQy[2] = sin(half)
			rawQw[2] = cos(half)
			est.stepTick(
				dt, false, true, true, true,
				rawQx, rawQy, rawQz, rawQw, acc, fresh, adjYaw, adjUpY, curApplied, deltaApplied,
			)
		}

		// Case A: Two-boundary 42 ms hitch straddling the 5.00 s block boundary (0.039 + 0.042 = 0.081 s).
		sample(0.005)
		repeat(124) { sample(0.04) }
		sample(0.039)
		assertEquals(124, est.debugHip5sWriteIdx())
		assertEquals(124 % 25, est.debugHipWalkRingIdx())
		assertEquals(124, est.debugStftCount(2))
		assertEquals(124, est.debugBlkGCount(2))
		assertEquals(0L, est.latestTelemetry.blk5AdmittedCount[2])

		sample(0.042)
		assertEquals(1L, est.latestTelemetry.blk5AdmittedCount[2])
		assertEquals(1, est.debugHip5sWriteIdx(), "Hip 5 s ring must advance twice (124 -> 0 -> 1) across two completed 40 ms bins")
		assertEquals(1, est.debugHipWalkRingIdx(), "Hip walk ring must advance twice (24 -> 0 -> 1) across two completed 40 ms bins")
		assertEquals(126, est.debugStftCount(2), "STFT ring must advance twice (124 -> 125 -> 126) on the uniform 25 Hz grid")
		assertEquals(1, est.debugBlkGCount(2), "Discrete g_pcb must be recorded once at the final crossed boundary")
		assertEquals(1, est.debugBlkFreshCount(2))
		assertEquals(1, est.debugBlkSampleIdx(2))

		// Complete block 2 and verify exact rate parity vs regular non-hitch ticks.
		repeat(123) { sample(0.04) }
		sample(0.039)
		assertEquals(2L, est.latestTelemetry.blk5AdmittedCount[2])
		assertEquals(runControl(), est.getEstimatedBpcb(2)[1], 1e-9)

		// Case B: Mid-block two-boundary 42 ms hitch (0.039 + 0.042 = 0.081 s inside block 3).
		repeat(10) { sample(0.04) }
		sample(0.039)
		val hipIdxBefore = est.debugHip5sWriteIdx()
		val walkIdxBefore = est.debugHipWalkRingIdx()
		val stftBefore = est.debugStftCount(2)
		val gCountBefore = est.debugBlkGCount(2)
		val freshBefore = est.debugBlkFreshCount(2)

		sample(0.042)
		assertEquals((hipIdxBefore + 2) % SeatedLyingDriftEstimator.BLK_SAMPLES, est.debugHip5sWriteIdx())
		assertEquals((walkIdxBefore + 2) % 25, est.debugHipWalkRingIdx())
		assertEquals(stftBefore + 2, est.debugStftCount(2))
		assertEquals(gCountBefore + 1, est.debugBlkGCount(2))
		assertEquals(freshBefore + 2, est.debugBlkFreshCount(2))
	}

	/**
	 * Invariant: Mid-block two-boundary 42 ms hitches at t = 2.039 s and t = 17.039 s
	 * preserve exact 125 hip bins at 5.0 s (admitting block 1) and exact 500 STFT samples
	 * at 20.0 s (triggering the slow-turn veto on block 4 without dropping to 498/499).
	 * Tier 1 (pure data/logic, parallel-safe, <= 1 core, < 128 MB RAM).
	 */
	@Test
	fun testTwoBoundaryHitchPreservesExact125HipAt5sAnd500StftAt20s() {
		val est = SeatedLyingDriftEstimator(staggerBlocks = false)
		val rawQx = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
		val rawQy = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
		val rawQz = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
		val rawQw = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS) { 1.0 }
		val acc = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS) { 0.01 }
		val fresh = BooleanArray(SeatedLyingDriftEstimator.NUM_IMUS) { true }
		val adjYaw = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
		val adjUpY = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS) { 1.0 }
		val curApplied = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
		val deltaApplied = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)

		var yawDeg = 0.0
		fun sample(dt: Double, rateDpm: Double) {
			yawDeg += (rateDpm / 60.0) * dt
			val half = 0.5 * yawDeg * DEG_TO_RAD
			rawQy[2] = sin(half)
			rawQw[2] = cos(half)
			est.stepTick(
				dt, false, true, true, true,
				rawQx, rawQy, rawQz, rawQw, acc, fresh, adjYaw, adjUpY, curApplied, deltaApplied,
			)
		}

		// Seed at t = 0.000 s, then run 5.000 s with a two-boundary 42 ms hitch at t = 2.039 -> 2.081 s.
		sample(0.005, 0.0)
		repeat(50) { sample(0.04, 3.0) }
		sample(0.039, 3.0)
		sample(0.042, 3.0)
		assertEquals(52, est.debugHip5sWriteIdx(), "Hitch at t = 2.039 s must advance hip ring by 2 bins")
		assertEquals(52, est.debugStftCount(2), "Hitch at t = 2.039 s must advance STFT ring by 2 bins")
		assertEquals(51, est.debugBlkGCount(2), "Hitch at t = 2.039 s must record discrete g_pcb once")
		sample(0.039, 3.0)
		repeat(72) { sample(0.04, 3.0) }

		assertEquals(0, est.debugHip5sWriteIdx(), "Exact 125 hip bins at 5.0 s must wrap hip write index to 0")
		assertEquals(125, est.debugStftCount(2), "Exact 125 STFT samples at 5.0 s")
		assertEquals(1L, est.latestTelemetry.blk5AdmittedCount[2], "Block 1 must admit cleanly at 5.0 s with 125 hip bins")

		// Run 5.0 -> 10.0 s at 0.0 dpm, then 10.0 -> 20.0 s at +12.0 dpm slow turn with a second 42 ms hitch at t = 17.039 -> 17.081 s.
		repeat(125) { sample(0.04, 0.0) }
		repeat(125) { sample(0.04, 12.0) }
		val blkBefore20s = est.latestTelemetry.blk5AdmittedCount[2]
		val vetoBefore20s = est.latestTelemetry.stftVetoCount[2]
		repeat(50) { sample(0.04, 12.0) }
		sample(0.039, 12.0)
		sample(0.042, 12.0)
		assertEquals(427, est.debugStftCount(2), "Hitch at t = 17.039 s must advance STFT ring by 2 bins")
		sample(0.039, 12.0)
		repeat(72) { sample(0.04, 12.0) }

		assertEquals(500, est.debugStftCount(2), "Exact 500 STFT samples at 20.0 s despite two 42 ms hitches")
		assertEquals(0, est.debugHip5sWriteIdx(), "Exact 500 hip bins at 20.0 s must wrap hip write index to 0")
		assertEquals(vetoBefore20s + 1L, est.latestTelemetry.stftVetoCount[2], "Slow-turn STFT veto must fire at 20.0 s (500 samples)")
		assertEquals(blkBefore20s, est.latestTelemetry.blk5AdmittedCount[2], "Vetoed slow-turn block 4 must not admit")
	}

	/**
	 * Invariant: On a delayed tick (`dt > 40 ms`) where all previously active slots fail receipt
	 * checks and only a newly reconnected slot (`hasPrevBinQ = false`) is fresh, zero chips span
	 * the hitch (no slot has `intervalOmegaSupported`), so the staggered grid must restart at
	 * the next seed instead of advancing the old grid phase.
	 * Tier 1 (pure data/logic, parallel-safe, <= 1 core, < 128 MB RAM).
	 */
	@Test
	fun test5_DelayedTickWithOnlyNewlyReconnectedSlotRestartsGrid() {
		val est = SeatedLyingDriftEstimator(staggerBlocks = true)
		val rawQx = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
		val rawQy = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
		val rawQz = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
		val rawQw = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS) { 1.0 }
		val acc = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
		val fresh = BooleanArray(SeatedLyingDriftEstimator.NUM_IMUS) { it != IkDefaults.IMU_L_UA }
		val adjYaw = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
		val adjUpY = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS) { 1.0 }
		val curApplied = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)
		val deltaApplied = DoubleArray(SeatedLyingDriftEstimator.NUM_IMUS)

		fun tick(dt: Double) {
			est.stepTick(
				dt, false, true, true, true,
				rawQx, rawQy, rawQz, rawQw, acc, fresh, adjYaw, adjUpY, curApplied, deltaApplied,
			)
		}

		// Establish active staggered grid (slots 0..6, 8 fresh; slot 7 L_UA disconnected -> hasPrevBinQ[7] == false).
		tick(0.005)
		repeat(150) { tick(0.04) }
		assertEquals(1L, est.latestTelemetry.blk5AdmittedCount[0])
		assertTrue(est.debugGridPhase() > 0)

		// Delayed tick > 40 ms: all previously active slots drop out, while slot 7 reconnects for the first time.
		fresh.fill(false)
		fresh[IkDefaults.IMU_L_UA] = true
		tick(0.055)

		assertFalse(est.debugHasTimeOrigin(), "Zero spanning chips must reset time origin for a fresh seed")
		assertEquals(0, est.debugGridPhase(), "Zero spanning chips must reset staggered grid phase to 0")

		// Resume all slots on the next tick: must seed fresh (no premature admission on the old grid phase).
		fresh.fill(true)
		tick(0.005)
		repeat(124) { tick(0.04) }
		assertEquals(1L, est.latestTelemetry.blk5AdmittedCount[0])
		tick(0.04)
		assertEquals(2L, est.latestTelemetry.blk5AdmittedCount[0])
		repeat(96) { tick(0.04) }
		assertEquals(0L, est.latestTelemetry.blk5AdmittedCount[2])
		tick(0.04)
		assertEquals(1L, est.latestTelemetry.blk5AdmittedCount[2])
	}
}

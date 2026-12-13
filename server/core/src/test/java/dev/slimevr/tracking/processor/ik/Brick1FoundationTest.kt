package dev.slimevr.tracking.processor.ik

import com.sun.management.ThreadMXBean
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.lang.management.ManagementFactory
import kotlin.math.PI
import kotlin.math.exp
import kotlin.math.max

/**
 * Unit and zero-allocation tests for Brick 1 surviving Layer 0/1 primitives ([IkMath],
 * [DspFilters], [ZpFilterScratch]) and [YawGaugeLedger].
 *
 * Execution tier: Tier 1 (pure logic/math/allocation unit suite, parallel-safe, zero shared state).
 * Headroom budget: 1 thread, <= 16 MiB transient heap, < 2 s runtime.
 */
class Brick1FoundationTest {

	companion object {
		/**
		 * Verifies strict 0 B steady-state allocation across repeated post-warmup
		 * measurement windows.
		 *
		 * Calibrates empty-loop `tmx.currentThreadAllocatedBytes` overhead as the
		 * minimum across repeated empty windows (so a one-shot JIT burst during
		 * calibration can never inflate the baseline and mask a real leak), warms the
		 * exact measured body through a single call site so periodic paths reach
		 * Tier-4 C2 compilation, and requires [requiredConsecutiveZero] consecutive
		 * 0 B windows out of up to [maxMeasuredWindows]. Any genuine hot-path
		 * allocation fires on every window and still fails deterministically.
		 */
		internal inline fun assertZeroAllocSteadyState(
			label: String,
			warmupTicks: Int,
			windowTicks: Int,
			maxMeasuredWindows: Int = 6,
			requiredConsecutiveZero: Int = 2,
			step: () -> Unit,
		) {
			require(windowTicks > 0 && warmupTicks >= 0 && requiredConsecutiveZero > 0 && maxMeasuredWindows >= requiredConsecutiveZero)
			val tmx = ManagementFactory.getThreadMXBean() as? ThreadMXBean ?: return
			if (!tmx.isThreadAllocatedMemorySupported) return
			if (!tmx.isThreadAllocatedMemoryEnabled) tmx.isThreadAllocatedMemoryEnabled = true
			if (!tmx.isThreadAllocatedMemoryEnabled || tmx.currentThreadAllocatedBytes < 0L) return

			repeat(32) { tmx.currentThreadAllocatedBytes }
			var emptyOverhead = Long.MAX_VALUE
			var emptySink = 0L
			for (c in 0 until 8) {
				val e0 = tmx.currentThreadAllocatedBytes
				for (i in 0 until windowTicks) {
					emptySink += i
				}
				val e1 = tmx.currentThreadAllocatedBytes
				val delta = max(0L, e1 - e0)
				if (delta < emptyOverhead) emptyOverhead = delta
			}
			assertTrue(emptySink != Long.MIN_VALUE)

			val warmupWindows = if (warmupTicks == 0) 0 else (warmupTicks + windowTicks - 1) / windowTicks
			val totalWindows = warmupWindows + maxMeasuredWindows
			val measured = LongArray(maxMeasuredWindows)
			var measuredCount = 0
			var consecutiveZero = 0
			var minNetBytes = Long.MAX_VALUE
			for (w in 0 until totalWindows) {
				val b0 = tmx.currentThreadAllocatedBytes
				for (i in 0 until windowTicks) {
					step()
				}
				val rawBytes = tmx.currentThreadAllocatedBytes - b0
				val netBytes = max(0L, rawBytes - emptyOverhead)
				if (w >= warmupWindows) {
					measured[measuredCount++] = netBytes
					if (netBytes < minNetBytes) minNetBytes = netBytes
					if (netBytes == 0L) {
						consecutiveZero++
						if (consecutiveZero >= requiredConsecutiveZero) break
					} else {
						consecutiveZero = 0
					}
				}
			}
			assertTrue(minNetBytes == 0L && consecutiveZero >= requiredConsecutiveZero) {
				"$label must allocate 0 B/tick steady-state ($requiredConsecutiveZero consecutive 0 B windows out of $maxMeasuredWindows x $windowTicks ticks; min=$minNetBytes B, consecutiveZero=$consecutiveZero, emptyOverhead=$emptyOverhead B, windows=${measured.copyOf(measuredCount).contentToString()})"
			}
		}
	}

	@Test
	fun testDspFiltersLivePrimitives() {
		// 1. flushDenormal
		assertEquals(1e-20, DspFilters.FTZ_THRESH, 0.0)
		assertEquals(0.0, DspFilters.flushDenormal(0.0), 0.0)
		assertEquals(0.0, DspFilters.flushDenormal(9.9e-21), 0.0)
		assertEquals(0.0, DspFilters.flushDenormal(-9.9e-21), 0.0)
		assertEquals(1e-19, DspFilters.flushDenormal(1e-19), 0.0)
		assertEquals(-1e-19, DspFilters.flushDenormal(-1e-19), 0.0)

		// 2. stepSvf4ChannelRange (SoA trapezoidal-ZOH with 1e-20 FTZ)
		val dt = 0.005
		val wc = 2.0 * PI * 3.0
		val a = wc * dt
		val e = exp(-a)
		val xNow = doubleArrayOf(1.0, 0.0)
		val xPrev = doubleArrayOf(1.0, 0.0)
		val y1 = doubleArrayOf(0.0, 5e-21)
		val y2 = doubleArrayOf(0.0, 0.0)
		val y3 = doubleArrayOf(0.0, 0.0)
		val y4 = doubleArrayOf(0.0, 0.0)
		DspFilters.stepSvf4ChannelRange(xNow, xPrev, y1, y2, y3, y4, 0, 2, a, e)
		assertEquals(0.0, y1[1], 0.0)
		for (step in 0 until 600) {
			DspFilters.stepSvf4ChannelRange(xNow, xPrev, y1, y2, y3, y4, 0, 1, a, e)
		}
		assertEquals(1.0, y4[0], 1e-6)

		// 3. stepSvf4Hp1Range (SVF4 + leaky HP1 rejects DC to 0.0)
		val a2 = 0.5 * a * a
		val a3 = a2 * a / 3.0
		val eh = exp(-dt / 0.25)
		val oneMinusEh = 1.0 - eh
		val inArr = doubleArrayOf(0.0, 2.5)
		val pPrev = doubleArrayOf(2.5)
		val pY1 = doubleArrayOf(2.5)
		val pY2 = doubleArrayOf(2.5)
		val pY3 = doubleArrayOf(2.5)
		val pY4 = doubleArrayOf(2.5)
		val pHp = doubleArrayOf(0.0)
		val pBp = doubleArrayOf(0.0)
		for (step in 0 until 800) {
			DspFilters.stepSvf4Hp1Range(
				inArr, 1, pPrev, pY1, pY2, pY3, pY4, pHp, pBp,
				0, 1, a, e, a2, a3, eh, oneMinusEh,
			)
		}
		assertEquals(2.5, pY4[0], 1e-6)
		assertEquals(0.0, pBp[0], 1e-4)

		// 4. Zero-phase symmetry for zpFiltFiltExact & zpSvf4AndAccel
		val n = 201
		val t = DoubleArray(n) { i -> i * 0.01 }
		val symPulse = DoubleArray(n) { i ->
			val d = (i - 100) * 0.01
			exp(-d * d / 0.02)
		}
		val outZp = DoubleArray(n)
		val scratch = ZpFilterScratch(n)
		assertTrue(DspFilters.zpFiltFiltExact(symPulse, n, 1, t, 1.0 / (2.0 * PI * 4.0), out = outZp, scratch = scratch))
		for (k in 1..80) {
			assertEquals(outZp[100 - k], outZp[100 + k], 1e-10)
		}

		val filtSvf = DoubleArray(n)
		val d2Svf = DoubleArray(n)
		assertTrue(DspFilters.zpSvf4AndAccel(symPulse, n, 1, t, 4.2, 0.15, filtSvf, d2Svf, scratch))
		for (k in 1..70) {
			assertEquals(filtSvf[100 - k], filtSvf[100 + k], 1e-10)
			assertEquals(d2Svf[100 - k], d2Svf[100 + k], 1e-8)
		}
	}

	@Test
	fun testIkMathLiveSpdAndSo3Primitives() {
		// Cholesky SPD solve + inverse diagonal
		val n = 4
		val a = doubleArrayOf(
			6.0, 1.2, -0.5, 0.8,
			1.2, 5.5, 0.7, -0.4,
			-0.5, 0.7, 4.8, 0.9,
			0.8, -0.4, 0.9, 5.1,
		)
		val xTrue = doubleArrayOf(1.5, -2.0, 0.75, 0.25)
		val b = DoubleArray(n)
		for (r in 0 until n) {
			var s = 0.0
			for (c in 0 until n) s += a[r * n + c] * xTrue[c]
			b[r] = s
		}
		val xOut = DoubleArray(n)
		val l = DoubleArray(n * n)
		assertTrue(IkMath.solveSpdCholeskyInPlace(n, a, b, xOut, l, regEps = 1e-12, strictSpd = true))
		for (i in 0 until n) assertEquals(xTrue[i], xOut[i], 1e-11)

		val diagInv = DoubleArray(n)
		IkMath.invertSpdDiagFromCholesky(n, l, diagInv, DoubleArray(n))
		for (i in 0 until n) assertTrue(diagInv[i] > 0.0 && diagInv[i].isFinite())

		// projectToSo3 parity with projectToSo3InPlace & det == +1
		val noisy = doubleArrayOf(
			0.88, -0.46, 0.14,
			0.47, 0.89, -0.05,
			-0.11, 0.12, 0.99,
		)
		val rAlloc = IkMath.projectToSo3(noisy)
		val rInPlace = DoubleArray(9)
		assertTrue(IkMath.projectToSo3InPlace(noisy, 0, rInPlace, 0, DoubleArray(9), DoubleArray(9), DoubleArray(9), DoubleArray(3)))
		for (i in 0 until 9) assertEquals(rInPlace[i], rAlloc[i], 1e-14)
		val det = rAlloc[0] *
			(rAlloc[4] * rAlloc[8] - rAlloc[5] * rAlloc[7]) -
			rAlloc[1] *
			(rAlloc[3] * rAlloc[8] - rAlloc[5] * rAlloc[6]) +
			rAlloc[2] *
			(rAlloc[3] * rAlloc[7] - rAlloc[4] * rAlloc[6])
		assertEquals(1.0, det, 1e-12)
	}

	@Test
	fun testYawGaugeLedgerEventCConjugationZeroDoubleCountAndZeroAlloc() {
		val ledger = YawGaugeLedger()
		val mShin = -18.0 * IkDefaults.DEG_TO_RAD
		val mThigh = 12.5 * IkDefaults.DEG_TO_RAD
		ledger.setMHatRad(IkDefaults.IMU_R_SHIN, mShin)
		ledger.setMHatRad(IkDefaults.IMU_L_THIGH, mThigh)
		assertFalse(ledger.calibratedMode)
		assertFalse(ledger.hasNonZeroComp)

		ledger.onYawReset()
		assertTrue(ledger.hasNonZeroComp)
		assertEquals(mShin, ledger.getOmYawCompRad(IkDefaults.IMU_R_SHIN), 1e-12)
		assertEquals(mThigh, ledger.getOmYawCompRad(IkDefaults.IMU_L_THIGH), 1e-12)
		assertEquals(0.0, ledger.getOmYawCompRad(IkDefaults.IMU_L_UA), 1e-12)

		val effAtZero = ledger.effectiveAppliedYawRad(IkDefaults.IMU_R_SHIN, 0.0)
		assertEquals(0.0, IkMath.wrapRad(effAtZero - mShin), 1e-12)

		val rawDrift = 7.25 * IkDefaults.DEG_TO_RAD
		val psiEst = ledger.effectiveEstimatorYawRad(IkDefaults.IMU_R_SHIN, rawDrift)
		val applied = ledger.effectiveAppliedYawRad(IkDefaults.IMU_R_SHIN, psiEst)
		assertEquals(rawDrift, applied, 1e-12)

		ledger.setCalibratedMode(true)
		ledger.onYawReset()
		assertFalse(ledger.hasNonZeroComp)
		assertEquals(0.0, ledger.getOmYawCompRad(IkDefaults.IMU_R_SHIN), 1e-12)
		assertEquals(rawDrift, ledger.effectiveAppliedYawRad(IkDefaults.IMU_R_SHIN, rawDrift), 1e-12)
		assertEquals(rawDrift, ledger.effectiveEstimatorYawRad(IkDefaults.IMU_R_SHIN, rawDrift), 1e-12)

		ledger.onFullOrMountingReset(newCalibratedMode = false, clearMHat = true)
		assertEquals(0.0, ledger.getMHatRad(IkDefaults.IMU_R_SHIN), 1e-12)
		assertEquals(0.0, ledger.getOmYawCompRad(IkDefaults.IMU_R_SHIN), 1e-12)
		assertFalse(ledger.calibratedMode)

		ledger.setMHatRad(IkDefaults.IMU_R_SHIN, mShin)
		ledger.onYawReset()
		val outD9 = DoubleArray(YawGaugeLedger.SLOTS)
		var acc = 0.0
		assertZeroAllocSteadyState(
			label = "YawGaugeLedger reads (4 reads/tick)",
			warmupTicks = 10_000,
			windowTicks = 1_000,
		) {
			acc += ledger.effectiveAppliedYawRad(IkDefaults.IMU_R_SHIN, 0.1)
			acc += ledger.effectiveEstimatorYawRad(IkDefaults.IMU_R_SHIN, 0.2)
			acc += ledger.getMHatRad(IkDefaults.IMU_R_SHIN)
			ledger.copyOmYawCompRad(outD9)
		}
		assertTrue(acc.isFinite())
	}
}

package dev.slimevr.tracking.processor.ik

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin

/**
 * Exact 0-ULP IEEE-754 bit-for-bit parity and CPU benchmark suite for Track A3
 * (`SeatedLyingDriftEstimator.computeStftStatsLocked` early exit at `f >= max(STFT_DC_MAX_HZ, STFT_POST_MAX_HZ)`).
 *
 * Invariants verified:
 *  - Skipping unused tail spectral bins `k >= 25` (`f >= 0.30 Hz`) produces 0-ULP identical
 *    IEEE-754 raw bits (`Double.doubleToRawLongBits`) for `ratioDcPost`, `pDcAc`, `pPost`,
 *    `dcSigned`, and `halfDiffDpm` compared against the full `k = 1..1023` unpack loop across
 *    DC-only, `k = 1, 2` (< 0.03 Hz), `k = 3, 4` (gap), `k = 5..24` ([0.05, 0.30) Hz),
 *    `k = 25` (0.305 Hz), `3.0 Hz`, `8.0 Hz`, and multi-tone random mixtures at `n = 500, 1000, 1500`.
 *  - Prints warmed per-call CPU time (ns/call) of full unpack vs early-break unpack (informational,
 *    no flaky wall-clock assertion in Tier 1).
 *
 * Tier: Tier 1 data/logic (parallel-safe, zero shared mutable state).
 * Headroom budget: <= 1 CPU core, < 64 MB RAM, 0 GPU VRAM.
 */
class TrackA3StftBinParityTest {

	companion object {
		private const val NFFT = SeatedLyingDriftEstimator.STFT_NFFT
		private const val SAMPLE_HZ = SeatedLyingDriftEstimator.SAMPLE_HZ
		private const val DC_MAX_HZ = SeatedLyingDriftEstimator.STFT_DC_MAX_HZ
		private const val POST_MIN_HZ = SeatedLyingDriftEstimator.STFT_POST_MIN_HZ
		private const val POST_MAX_HZ = SeatedLyingDriftEstimator.STFT_POST_MAX_HZ
		private const val DF = SAMPLE_HZ / NFFT

		private val FIELD_P_DC_AC = SeatedLyingDriftEstimator::class.java.getDeclaredField("lastStftPDcAc").apply {
			isAccessible = true
		}
		private val FIELD_P_POST = SeatedLyingDriftEstimator::class.java.getDeclaredField("lastStftPPost").apply {
			isAccessible = true
		}
		private val FIELD_DC_SIGNED = SeatedLyingDriftEstimator::class.java.getDeclaredField("lastStftDcSigned").apply {
			isAccessible = true
		}
		private val FIELD_HALF_DIFF = SeatedLyingDriftEstimator::class.java.getDeclaredField("lastStftHalfDiffDpm").apply {
			isAccessible = true
		}

		private data class StftOut(
			val ratio: Double,
			val pDcAc: Double,
			val pPost: Double,
			val dcSigned: Double,
			val halfDiff: Double,
		)

		private fun referenceFullLoop(samples: DoubleArray, count: Int, earlyExit: Boolean = false): StftOut {
			val n = count.coerceAtMost(samples.size).coerceAtMost(SeatedLyingDriftEstimator.STFT_WIN_CAP)
			var sum = 0.0
			var half1Sum = 0.0
			var half2Sum = 0.0
			val halfIdx = n ushr 1
			for (i in 0 until n) {
				val v = samples[i]
				sum += v
				if (i < halfIdx) half1Sum += v else half2Sum += v
			}
			val dcSigned = sum / n
			val halfDiff = if (halfIdx > 0 && n > halfIdx) abs(half2Sum / (n - halfIdx) - half1Sum / halfIdx) else 0.0

			val win = DoubleArray(n)
			var wSq = 0.0
			val denom = (n - 1).toDouble()
			for (i in 0 until n) {
				val w = 0.5 * (1.0 - cos(2.0 * PI * i / denom))
				win[i] = w
				wSq += w * w
			}

			val re = DoubleArray(NFFT)
			val im = DoubleArray(NFFT)
			for (i in 0 until n) {
				val w = win[i]
				val s = samples[i]
				re[i] = s * w
				im[i] = (s - dcSigned) * w
			}
			val cosT = DoubleArray(NFFT ushr 1)
			val sinT = DoubleArray(NFFT ushr 1)
			DspFilters.initRadix2FftTables(NFFT, cosT, sinT)
			DspFilters.radix2FftInPlace(re, im, cosT, sinT)

			return unpackSpectrum(re, im, wSq, dcSigned, halfDiff, earlyExit)
		}

		private fun unpackSpectrum(
			fftRe: DoubleArray,
			fftIm: DoubleArray,
			wSq: Double,
			dcSigned: Double,
			halfDiff: Double,
			earlyExit: Boolean,
		): StftOut {
			val psdScale = 2.0 / (SAMPLE_HZ * max(wSq, 1e-12))
			val halfN = NFFT ushr 1
			var pDc = (0.5 * psdScale * fftRe[0] * fftRe[0]) * DF
			var pDcAc = 0.0
			var pPost = 0.0
			val maxFreqHz = max(DC_MAX_HZ, POST_MAX_HZ)
			for (k in 1 until halfN) {
				val f = k * DF
				if (earlyExit && f >= maxFreqHz) break
				val km = NFFT - k
				val reSum = fftRe[k] + fftRe[km]
				val reDiff = fftRe[km] - fftRe[k]
				val imSum = fftIm[k] + fftIm[km]
				val imDiff = fftIm[k] - fftIm[km]
				val uPow2 = 0.25 * (reSum * reSum + imDiff * imDiff)
				val vPow2 = 0.25 * (imSum * imSum + reDiff * reDiff)
				if (f < DC_MAX_HZ) {
					pDc += (psdScale * uPow2) * DF
					pDcAc += (psdScale * vPow2) * DF
				}
				if (f >= POST_MIN_HZ && f < POST_MAX_HZ) {
					pPost += (psdScale * vPow2) * DF
				}
			}
			val fNyq = halfN * DF
			if (fNyq < DC_MAX_HZ) pDc += (0.5 * psdScale * fftRe[halfN] * fftRe[halfN]) * DF
			if (fNyq >= POST_MIN_HZ && fNyq < POST_MAX_HZ) pPost += (psdScale * fftIm[halfN] * fftIm[halfN]) * DF
			return StftOut(pDc / (pPost + 1.0), pDcAc, pPost, dcSigned, halfDiff)
		}
	}

	@Test
	fun testA3_zeroUlpBitExactParityAcrossAllSpectralRegimes() {
		val est = SeatedLyingDriftEstimator()
		val nCap = SeatedLyingDriftEstimator.STFT_WIN_CAP
		val dt = SeatedLyingDriftEstimator.SAMPLE_DT_S

		val cases = LinkedHashMap<String, Pair<Int, DoubleArray>>()
		cases["dc_only_1500"] = nCap to DoubleArray(nCap) { 4.5 }
		cases["bin_k1_0p0122Hz"] = nCap to DoubleArray(nCap) { i -> 3.0 + 12.0 * sin(2.0 * PI * (1 * DF) * i * dt) }
		cases["bin_k2_0p0244Hz"] = nCap to DoubleArray(nCap) { i -> -2.5 + 9.0 * cos(2.0 * PI * (2 * DF) * i * dt) }
		cases["gap_k3_k4"] = nCap to DoubleArray(nCap) { i ->
			1.8 + 7.0 * sin(2.0 * PI * (3 * DF) * i * dt) + 6.5 * cos(2.0 * PI * (4 * DF) * i * dt)
		}
		cases["post_k5_to_k24"] = nCap to DoubleArray(nCap) { i ->
			val t = i * dt
			var v = 4.2
			for (k in 5..24) {
				v += (0.8 + 0.05 * k) * sin(2.0 * PI * (k * DF) * t + 0.37 * k)
			}
			v
		}
		cases["first_skipped_k25_0p305Hz"] = nCap to DoubleArray(nCap) { i ->
			val t = i * dt
			5.1 + 18.0 * sin(2.0 * PI * (25 * DF) * t + 0.4) + 6.0 * sin(2.0 * PI * 0.25 * t)
		}
		cases["high_freq_3Hz"] = nCap to DoubleArray(nCap) { i ->
			val t = i * dt
			3.7 + 22.0 * sin(2.0 * PI * 3.0 * t) + 10.0 * sin(2.0 * PI * 0.22 * t)
		}
		cases["high_freq_8Hz"] = nCap to DoubleArray(nCap) { i ->
			val t = i * dt
			-4.0 + 30.0 * cos(2.0 * PI * 8.0 * t) + 8.0 * sin(2.0 * PI * 0.18 * t)
		}

		// Multi-tone deterministic pseudo-random mixtures at n = 500, 1000, 1500
		var rng = 0x123456789ABCDEF0L
		fun nextSigned(): Double {
			rng = rng * 6364136223846793005L + 1442695040888963407L
			return ((rng ushr 11).toDouble() / (1L shl 53).toDouble()) * 2.0 - 1.0
		}
		for (n in intArrayOf(500, 1000, 1500)) {
			cases["random_mixture_n$n"] = n to DoubleArray(n) { i ->
				val t = i * dt
				3.2 +
					8.5 *
					sin(2.0 * PI * 0.019 * t) +
					14.0 *
					sin(2.0 * PI * 0.25 * t + 0.5) +
					9.0 *
					cos(2.0 * PI * 0.305 * t) +
					11.0 *
					sin(2.0 * PI * 3.1 * t) +
					15.0 *
					nextSigned()
			}
		}

		for ((name, pair) in cases) {
			val (n, arr) = pair
			val ref = referenceFullLoop(arr, n, earlyExit = false)
			val gotRatio = est.computeStftRatioDcPost(arr, n)
			val gotPDcAc = FIELD_P_DC_AC.getDouble(est)
			val gotPPost = FIELD_P_POST.getDouble(est)
			val gotDcSigned = FIELD_DC_SIGNED.getDouble(est)
			val gotHalfDiff = FIELD_HALF_DIFF.getDouble(est)

			assertEquals(
				java.lang.Double.doubleToRawLongBits(ref.ratio),
				java.lang.Double.doubleToRawLongBits(gotRatio),
				"0-ULP mismatch on ratioDcPost for $name (ref=${ref.ratio}, got=$gotRatio)",
			)
			assertEquals(
				java.lang.Double.doubleToRawLongBits(ref.pDcAc),
				java.lang.Double.doubleToRawLongBits(gotPDcAc),
				"0-ULP mismatch on pDcAc for $name",
			)
			assertEquals(
				java.lang.Double.doubleToRawLongBits(ref.pPost),
				java.lang.Double.doubleToRawLongBits(gotPPost),
				"0-ULP mismatch on pPost for $name",
			)
			assertEquals(
				java.lang.Double.doubleToRawLongBits(ref.dcSigned),
				java.lang.Double.doubleToRawLongBits(gotDcSigned),
				"0-ULP mismatch on dcSigned for $name",
			)
			assertEquals(
				java.lang.Double.doubleToRawLongBits(ref.halfDiff),
				java.lang.Double.doubleToRawLongBits(gotHalfDiff),
				"0-ULP mismatch on halfDiffDpm for $name",
			)
		}
	}

	@Test
	fun testA3_measureWarmedUnpackCpuDelta() {
		// Informational CPU measurement (no flaky timing assertion in Tier 1).
		val n = SeatedLyingDriftEstimator.STFT_WIN_CAP
		val dt = SeatedLyingDriftEstimator.SAMPLE_DT_S
		val samples = DoubleArray(n) { i ->
			val t = i * dt
			4.5 + 16.0 * sin(2.0 * PI * 0.25 * t) + 7.0 * cos(2.0 * PI * 3.0 * t)
		}

		// Prepare FFT output once to isolate unpack loop CPU, plus full end-to-end computeStftRatioDcPost.
		val win = DoubleArray(n) { i -> 0.5 * (1.0 - cos(2.0 * PI * i / (n - 1).toDouble())) }
		var wSq = 0.0
		for (w in win) wSq += w * w
		var sum = 0.0
		for (v in samples) sum += v
		val dcSigned = sum / n

		val re = DoubleArray(NFFT)
		val im = DoubleArray(NFFT)
		for (i in 0 until n) {
			re[i] = samples[i] * win[i]
			im[i] = (samples[i] - dcSigned) * win[i]
		}
		val cosT = DoubleArray(NFFT ushr 1)
		val sinT = DoubleArray(NFFT ushr 1)
		DspFilters.initRadix2FftTables(NFFT, cosT, sinT)
		DspFilters.radix2FftInPlace(re, im, cosT, sinT)

		val est = SeatedLyingDriftEstimator()
		var sink = 0.0
		// Warmup JIT
		for (i in 0 until 2000) {
			sink += unpackSpectrum(re, im, wSq, dcSigned, 0.0, earlyExit = false).ratio
			sink += unpackSpectrum(re, im, wSq, dcSigned, 0.0, earlyExit = true).ratio
			sink += est.computeStftRatioDcPost(samples, n)
		}

		val iters = 10_000
		val t0 = System.nanoTime()
		for (i in 0 until iters) {
			sink += unpackSpectrum(re, im, wSq, dcSigned, 0.0, earlyExit = false).ratio
		}
		val fullUnpackNs = (System.nanoTime() - t0).toDouble() / iters

		val t1 = System.nanoTime()
		for (i in 0 until iters) {
			sink += unpackSpectrum(re, im, wSq, dcSigned, 0.0, earlyExit = true).ratio
		}
		val earlyUnpackNs = (System.nanoTime() - t1).toDouble() / iters

		val fftIters = 2_000
		val t2 = System.nanoTime()
		for (i in 0 until fftIters) {
			sink += est.computeStftRatioDcPost(samples, n)
		}
		val fullStftCallNs = (System.nanoTime() - t2).toDouble() / fftIters

		assertTrue(sink.isFinite())
		val savedNs = fullUnpackNs - earlyUnpackNs
		val unpackSpeedup = if (earlyUnpackNs > 0.0) fullUnpackNs / earlyUnpackNs else 0.0
		println(
			String.format(
				java.util.Locale.ROOT,
				"TRACK_A3_CPU: unpack_full=%.1f ns/call | unpack_early=%.1f ns/call | saved=%.1f ns/call (%.2fx unpack) | full_stft_with_fft=%.1f ns/call",
				fullUnpackNs,
				earlyUnpackNs,
				savedNs,
				unpackSpeedup,
				fullStftCallNs,
			),
		)
	}
}

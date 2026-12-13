package dev.slimevr.tracking.processor.ik

import java.util.concurrent.atomic.AtomicLong
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tan

/** Reusable scratch buffers for zero-phase `Crit2` / `zpSVF4` filtering. */
internal class ZpFilterScratch(val minCap: Int = 0) {
	var dts = DoubleArray(0)
	var tExt = DoubleArray(0)
	var tExtRev = DoubleArray(0)
	var xExt = DoubleArray(0)
	var fwd = DoubleArray(0)
	var inSlice = DoubleArray(0)
	var pass1Slice = DoubleArray(0)
	var filtSlice = DoubleArray(0)
	var d2Slice = DoubleArray(0)
	var stateY = DoubleArray(3)
	var stateV = DoubleArray(3)

	fun ensureDts(n: Int): DoubleArray {
		val capDts = max(1, max(n, minCap) - 1)
		if (dts.size < capDts) dts = DoubleArray(capDts)
		return dts
	}

	fun ensureExt(n: Int, nExt: Int, sliceW: Int) {
		ensureDts(n)
		val capExt = if (minCap > 0) max(nExt, minCap + 128) else nExt
		if (tExt.size < capExt) tExt = DoubleArray(capExt)
		if (tExtRev.size < capExt) tExtRev = DoubleArray(capExt)
		val needExt = capExt * sliceW
		if (xExt.size < needExt) xExt = DoubleArray(needExt)
		if (fwd.size < needExt) fwd = DoubleArray(needExt)
		if (stateY.size < sliceW) stateY = DoubleArray(sliceW)
		if (stateV.size < sliceW) stateV = DoubleArray(sliceW)
	}

	fun ensureSlice(n: Int, sliceW: Int, needD2: Boolean) {
		val capN = max(n, minCap)
		val need = capN * sliceW
		if (inSlice.size < need) inSlice = DoubleArray(need)
		if (pass1Slice.size < need) pass1Slice = DoubleArray(need)
		if (filtSlice.size < need) filtSlice = DoubleArray(need)
		if (needD2 && d2Slice.size < need) d2Slice = DoubleArray(need)
	}
}

/**
 * Stateless, zero-allocation DSP kernels (`B2.2`: callers own all filter state arrays).
 */
object DspFilters {

	/** Move to the first deadline after this poll, preserving phase without catch-up work. */
	fun nextDeadlineNs(nowNs: Long, deadlineNs: Long, periodNs: Long): Long {
		if (deadlineNs == 0L || nowNs < deadlineNs) return nowNs + periodNs
		return nowNs + periodNs - (nowNs - deadlineNs) % periodNs
	}

	const val FTZ_THRESH = 1e-20
	const val ZETA_BUTTER2 = 0.7071067811865476
	private const val BUTTER4_Q1 = 0.541196100146197
	private const val BUTTER4_Q2 = 1.3065629648763766

	/** Flushes subnormal/near-zero values (`|v| < 1e-20`) to exact `0.0`. */
	@JvmStatic
	fun flushDenormal(v: Double): Double = if (abs(v) < FTZ_THRESH) 0.0 else v

	/**
	 * Advances a 3-channel 4th-order Butterworth low-pass filter using 2 cascaded Cytomic TPT-SVF
	 * biquads (`stage * 3 + ch` layout in [s1]/[s2], with `1e-20` FTZ).
	 */
	@JvmStatic
	fun stepButter4TptVec3(
		x0: Double,
		x1: Double,
		x2: Double,
		dt: Double,
		fc: Double,
		s1: DoubleArray,
		s2: DoubleArray,
		out3: DoubleArray,
	) {
		val dtC = dt.coerceIn(1e-3, 0.05)
		val w = PI * min(fc, 0.4 / dtC) * dtC
		val g = tan(w)
		var y0 = x0
		var y1 = x1
		var y2 = x2
		for (stage in 0..1) {
			val k = 1.0 / if (stage == 0) BUTTER4_Q1 else BUTTER4_Q2
			val a1 = 1.0 / (1.0 + g * (g + k))
			val a2 = g * a1
			val a3 = g * a2
			val o = stage * 3

			val v30 = y0 - s2[o + 0]
			val v10 = a1 * s1[o + 0] + a2 * v30
			val v20 = s2[o + 0] + a2 * s1[o + 0] + a3 * v30
			s1[o + 0] = flushDenormal(2.0 * v10 - s1[o + 0])
			s2[o + 0] = flushDenormal(2.0 * v20 - s2[o + 0])
			y0 = v20

			val v31 = y1 - s2[o + 1]
			val v11 = a1 * s1[o + 1] + a2 * v31
			val v21 = s2[o + 1] + a2 * s1[o + 1] + a3 * v31
			s1[o + 1] = flushDenormal(2.0 * v11 - s1[o + 1])
			s2[o + 1] = flushDenormal(2.0 * v21 - s2[o + 1])
			y1 = v21

			val v32 = y2 - s2[o + 2]
			val v12 = a1 * s1[o + 2] + a2 * v32
			val v22 = s2[o + 2] + a2 * s1[o + 2] + a3 * v32
			s1[o + 2] = flushDenormal(2.0 * v12 - s1[o + 2])
			s2[o + 2] = flushDenormal(2.0 * v22 - s2[o + 2])
			y2 = v22
		}
		out3[0] = y0
		out3[1] = y1
		out3[2] = y2
	}

	/**
	 * Precomputes radix-2 forward FFT twiddle tables (`cos(2*PI*k/n)`, `-sin(2*PI*k/n)`)
	 * for `k in 0 until n/2`.
	 */
	@JvmStatic
	fun initRadix2FftTables(n: Int, cosOut: DoubleArray, sinOut: DoubleArray) {
		if (n <= 1 || (n and (n - 1)) != 0) return
		val halfN = n ushr 1
		for (k in 0 until halfN) {
			val angle = 2.0 * PI * k / n
			cosOut[k] = cos(angle)
			sinOut[k] = -sin(angle)
		}
	}

	/** Allocates a symmetric Hann window of length [n]. */
	@JvmStatic
	fun makeHannWindow(n: Int): DoubleArray {
		if (n <= 0) return DoubleArray(0)
		if (n == 1) return doubleArrayOf(1.0)
		val denom = (n - 1).toDouble()
		return DoubleArray(n) { i -> 0.5 * (1.0 - cos(2.0 * PI * i / denom)) }
	}

	/**
	 * Zero-allocation iterative Cooley-Tukey radix-2 DIT FFT in-place (`n = re.size`).
	 * Expects twiddle tables initialized via [initRadix2FftTables].
	 */
	@JvmStatic
	fun radix2FftInPlace(
		re: DoubleArray,
		im: DoubleArray,
		cosT: DoubleArray,
		sinT: DoubleArray,
	) {
		val n = re.size
		if (n <= 1 || (n and (n - 1)) != 0 || im.size < n) return
		var j = 0
		for (i in 1 until n) {
			var bit = n ushr 1
			while ((j and bit) != 0) {
				j = j xor bit
				bit = bit ushr 1
			}
			j = j xor bit
			if (i < j) {
				val tmpRe = re[i]
				re[i] = re[j]
				re[j] = tmpRe
				val tmpIm = im[i]
				im[i] = im[j]
				im[j] = tmpIm
			}
		}
		var len = 2
		while (len <= n) {
			val halfLen = len ushr 1
			val tableStep = n / len
			var i = 0
			while (i < n) {
				var k = 0
				for (b in 0 until halfLen) {
					val wr = cosT[k]
					val wi = sinT[k]
					val idxEven = i + b
					val idxOdd = idxEven + halfLen
					val oRe = re[idxOdd]
					val oIm = im[idxOdd]
					val tRe = wr * oRe - wi * oIm
					val tIm = wr * oIm + wi * oRe
					val eRe = re[idxEven]
					val eIm = im[idxEven]
					re[idxEven] = eRe + tRe
					im[idxEven] = eIm + tIm
					re[idxOdd] = eRe - tRe
					im[idxOdd] = eIm - tIm
					k += tableStep
				}
				i += len
			}
			len = len shl 1
		}
	}

	/**
	 * SoA trapezoidal-ZOH 4-pole critically damped SVF4 step over `i in startCh until endCh`
	 * (`u = 0.5 * (xPrev[i] + xNow[i])`, `xPrev[i] = xNow[i]`, with `1e-20` FTZ).
	 */
	@JvmStatic
	@JvmOverloads
	fun stepSvf4ChannelRange(
		xNow: DoubleArray,
		xPrev: DoubleArray,
		y1: DoubleArray,
		y2: DoubleArray,
		y3: DoubleArray,
		y4: DoubleArray,
		startCh: Int,
		endCh: Int,
		a: Double,
		e: Double,
		a2: Double = 0.5 * a * a,
		a3: Double = a2 * a / 3.0,
		inputStart: Int = startCh,
	) {
		val shift = inputStart - startCh
		for (i in startCh until endCh) {
			val xn = xNow[i + shift]
			val u = 0.5 * (xPrev[i] + xn)
			xPrev[i] = xn
			val e1 = y1[i] - u
			val e2 = y2[i] - u
			val e3 = y3[i] - u
			val e4 = y4[i] - u
			y1[i] = flushDenormal(u + e * e1)
			y2[i] = flushDenormal(u + e * (e2 + a * e1))
			y3[i] = flushDenormal(u + e * (e3 + a * e2 + a2 * e1))
			y4[i] = flushDenormal(u + e * (e4 + a * e3 + a2 * e2 + a3 * e1))
		}
	}

	/**
	 * Advances `count` channels of trapezoidal-ZOH 4-pole SVF4 + 1-pole leaky HPF
	 * (`bpOut[idx] = y4 - hp1`, with `1e-20` FTZ) for `TrackerAccelPolarityMonitor`.
	 */
	@JvmStatic
	fun stepSvf4Hp1Range(
		xIn: DoubleArray,
		xInOff: Int,
		xPrev: DoubleArray,
		y1: DoubleArray,
		y2: DoubleArray,
		y3: DoubleArray,
		y4: DoubleArray,
		hp1: DoubleArray,
		bpOut: DoubleArray,
		dstBase: Int,
		count: Int,
		a: Double,
		e: Double,
		a2: Double,
		a3: Double,
		eh: Double,
		oneMinusEh: Double,
	) {
		stepSvf4ChannelRange(xIn, xPrev, y1, y2, y3, y4, dstBase, dstBase + count, a, e, a2, a3, xInOff)
		for (idx in dstBase until dstBase + count) {
			val ny4 = y4[idx]
			val hp = flushDenormal(eh * hp1[idx] + oneMinusEh * ny4)
			hp1[idx] = hp
			bpOut[idx] = ny4 - hp
		}
	}

	/**
	 * One in-place sweep over samples with a precomputed second-order transition per interval.
	 * Velocity is normalized by the decay rate. Critical damping uses multiplier 1,
	 * Butterworth uses 2. A checkpoint separates blocks of at most 256 transitions.
	 */
	internal inline fun sweepDamped(
		x: DoubleArray,
		c: DoubleArray,
		d: DoubleArray,
		from: Int,
		to: Int,
		multiplier: Double,
		checkpoint: () -> Unit,
	) {
		val step = if (from < to) 1 else -1
		var previous = x[from]
		var y = previous
		var v = 0.0
		var j = from
		while (j != to) {
			checkpoint()
			val stop = j + step * min(256, abs(to - j))
			while (j != stop) {
				val interval = if (step > 0) j else j - 1
				j += step
				val input = x[j]
				val mid = 0.5 * (previous + input)
				val error = y - mid
				val a = c[interval]
				val b = d[interval]
				y = mid + (a + b) * error + b * v
				v = (a - b) * v - multiplier * b * error
				x[j] = y
				previous = input
			}
		}
	}

	private fun damp2ExactForward(
		x: DoubleArray,
		n: Int,
		d: Int,
		t: DoubleArray,
		tauS: Double,
		zeta: Double,
		gapResetS: Double,
		out: DoubleArray,
		yBuf: DoubleArray?,
		vBuf: DoubleArray?,
		pacer: CooperativePacer?,
		paceEpoch: Long,
		paceEpochSource: AtomicLong?,
	) {
		if (n <= 0 || d <= 0) return
		System.arraycopy(x, 0, out, 0, d)
		if (tauS <= 1e-6 || n == 1) {
			if (x !== out) System.arraycopy(x, 0, out, 0, n * d)
			return
		}
		val wn = 1.0 / tauS
		val wn2 = wn * wn
		val sig = zeta * wn
		val underdamped = zeta < 0.999
		val wd = if (underdamped) wn * sqrt(max(1e-8, 1.0 - zeta * zeta)) else 0.0
		val y = if (yBuf != null && yBuf.size >= d) {
			System.arraycopy(x, 0, yBuf, 0, d)
			yBuf
		} else {
			DoubleArray(d) { c -> x[c] }
		}
		val v = if (vBuf != null && vBuf.size >= d) {
			vBuf.fill(0.0, 0, d)
			vBuf
		} else {
			DoubleArray(d)
		}

		for (k in 0 until n - 1) {
			if (pacer != null && (k and 15) == 0) {
				val abort = if (paceEpochSource != null) pacer.maybeYield(paceEpochSource) else pacer.maybeYield(paceEpoch)
				if (abort) return
			}
			val dt = t[k + 1] - t[k]
			val kOff = k * d
			val nOff = (k + 1) * d
			if (dt <= 0.0 || dt > gapResetS) {
				for (c in 0 until d) {
					val xn = x[nOff + c]
					y[c] = xn
					v[c] = 0.0
					out[nOff + c] = xn
				}
				continue
			}
			val dtC = dt.coerceIn(1e-6, gapResetS)
			val cEe: Double
			val cEv: Double
			val cVe: Double
			val cVv: Double
			if (underdamped) {
				val ex = exp(-sig * dtC)
				val cd = cos(wd * dtC)
				val sd = sin(wd * dtC)
				cEe = ex * (cd + (sig / wd) * sd)
				cEv = ex * (sd / wd)
				cVe = ex * ((-sig * sig / wd - wd) * sd)
				cVv = ex * (cd - (sig / wd) * sd)
			} else {
				val ex = exp(-wn * dtC)
				cEe = ex * (1.0 + wn * dtC)
				cEv = ex * dtC
				cVe = ex * (-wn2 * dtC)
				cVv = ex * (1.0 - wn * dtC)
			}
			for (c in 0 until d) {
				val uk = 0.5 * (x[kOff + c] + x[nOff + c])
				val e0 = y[c] - uk
				val yNew = uk + cEe * e0 + cEv * v[c]
				v[c] = cVe * e0 + cVv * v[c]
				y[c] = yNew
				out[nOff + c] = yNew
			}
		}
	}

	/** Zero-phase variable-dt forward-backward 2nd-order filter (`filtfilt`) with optional scratch and pacer. */
	internal fun zpFiltFiltExact(
		x: DoubleArray,
		n: Int,
		d: Int,
		t: DoubleArray,
		tauS: Double,
		zeta: Double = ZETA_BUTTER2,
		gapResetS: Double = 0.15,
		out: DoubleArray,
		scratch: ZpFilterScratch? = null,
		pacer: CooperativePacer? = null,
		paceEpoch: Long = 0L,
		paceEpochSource: AtomicLong? = null,
	): Boolean {
		if (n <= 0 || d <= 0) return true
		if (n < 4 || tauS <= 1e-6) {
			if (x !== out) System.arraycopy(x, 0, out, 0, n * d)
			return true
		}
		val dts = scratch?.ensureDts(n) ?: DoubleArray(n - 1)
		for (i in 0 until n - 1) {
			dts[i] = max(1e-4, t[i + 1] - t[i])
		}
		val dtMed = IkMath.medianInPlace(dts, n - 1)
		val pad = (3.0 * tauS / dtMed).roundToInt().coerceIn(1, n - 1)
		val nExt = n + 2 * pad
		val sliceW = if (d <= 3) d else 3
		val tExt: DoubleArray
		val tExtRev: DoubleArray
		val xExt: DoubleArray
		val fwd: DoubleArray
		val yBuf: DoubleArray?
		val vBuf: DoubleArray?
		if (scratch != null) {
			scratch.ensureExt(n, nExt, sliceW)
			tExt = scratch.tExt
			tExtRev = scratch.tExtRev
			xExt = scratch.xExt
			fwd = scratch.fwd
			yBuf = scratch.stateY
			vBuf = scratch.stateV
		} else {
			tExt = DoubleArray(nExt)
			tExtRev = DoubleArray(nExt)
			xExt = DoubleArray(nExt * sliceW)
			fwd = DoubleArray(nExt * sliceW)
			yBuf = null
			vBuf = null
		}
		val tFirst = t[0]
		for (i in 0 until pad) {
			tExt[i] = tFirst - (t[pad - i] - tFirst)
		}
		System.arraycopy(t, 0, tExt, pad, n)
		val tLast = t[n - 1]
		for (i in 0 until pad) {
			tExt[pad + n + i] = tLast + (tLast - t[n - 2 - i])
		}
		for (idx in 0 until nExt) {
			tExtRev[idx] = -tExt[nExt - 1 - idx]
		}

		var c0 = 0
		while (c0 < d) {
			val dc = min(sliceW, d - c0)
			for (i in 0 until pad) {
				val dstOff = i * dc
				val srcOff = (pad - i) * d + c0
				for (c in 0 until dc) {
					xExt[dstOff + c] = 2.0 * x[c0 + c] - x[srcOff + c]
				}
			}
			for (i in 0 until n) {
				val dstOff = (pad + i) * dc
				val srcOff = i * d + c0
				for (c in 0 until dc) {
					xExt[dstOff + c] = x[srcOff + c]
				}
			}
			val lastOff = (n - 1) * d + c0
			for (i in 0 until pad) {
				val dstOff = (pad + n + i) * dc
				val srcOff = (n - 2 - i) * d + c0
				for (c in 0 until dc) {
					xExt[dstOff + c] = 2.0 * x[lastOff + c] - x[srcOff + c]
				}
			}

			damp2ExactForward(xExt, nExt, dc, tExt, tauS, zeta, gapResetS, fwd, yBuf, vBuf, pacer, paceEpoch, paceEpochSource)
			if (pacer != null) {
				val abort = if (paceEpochSource != null) pacer.shouldAbort(paceEpochSource) else pacer.shouldAbort(paceEpoch)
				if (abort) return false
			}

			var lo = 0
			var hi = nExt - 1
			while (lo < hi) {
				val loOff = lo * dc
				val hiOff = hi * dc
				for (c in 0 until dc) {
					val tmp = fwd[loOff + c]
					fwd[loOff + c] = fwd[hiOff + c]
					fwd[hiOff + c] = tmp
				}
				lo++
				hi--
			}

			damp2ExactForward(fwd, nExt, dc, tExtRev, tauS, zeta, gapResetS, xExt, yBuf, vBuf, pacer, paceEpoch, paceEpochSource)
			if (pacer != null) {
				val abort = if (paceEpochSource != null) pacer.shouldAbort(paceEpochSource) else pacer.shouldAbort(paceEpoch)
				if (abort) return false
			}

			for (i in 0 until n) {
				val srcOff = (nExt - 1 - (pad + i)) * dc
				val dstOff = i * d + c0
				for (c in 0 until dc) {
					out[dstOff + c] = xExt[srcOff + c]
				}
			}
			c0 += dc
		}
		return true
	}

	/** Non-uniform centered 2nd derivative (`d2y/dt2`), outputting `0.0` at gaps. */
	@JvmStatic
	@JvmOverloads
	fun centralDiff2NonUniform(
		y: DoubleArray,
		n: Int,
		d: Int,
		t: DoubleArray,
		gapResetS: Double = 0.15,
		outD2: DoubleArray,
	) {
		if (n <= 0 || d <= 0) return
		if (n < 3) {
			outD2.fill(0.0, 0, n * d)
			return
		}
		for (i in 1 until n - 1) {
			val dt1 = t[i] - t[i - 1]
			val dt2 = t[i + 1] - t[i]
			val curOff = i * d
			if (dt1 <= 0.0 || dt1 > gapResetS || dt2 <= 0.0 || dt2 > gapResetS) {
				for (c in 0 until d) outD2[curOff + c] = 0.0
				continue
			}
			val h1 = max(dt1, 1e-4)
			val h2 = max(dt2, 1e-4)
			val invH1 = 1.0 / h1
			val invH2 = 1.0 / h2
			val invSum = 2.0 / (h1 + h2)
			val pOff = (i - 1) * d
			val nOff = (i + 1) * d
			for (c in 0 until d) {
				val y0 = y[curOff + c]
				outD2[curOff + c] = ((y[nOff + c] - y0) * invH2 - (y0 - y[pOff + c]) * invH1) * invSum
			}
		}
		val dtFirst = t[1] - t[0]
		if (dtFirst > 0.0 && dtFirst <= gapResetS) {
			System.arraycopy(outD2, d, outD2, 0, d)
		} else {
			outD2.fill(0.0, 0, d)
		}
		val dtLast = t[n - 1] - t[n - 2]
		val lastOff = (n - 1) * d
		if (dtLast > 0.0 && dtLast <= gapResetS) {
			System.arraycopy(outD2, (n - 2) * d, outD2, lastOff, d)
		} else {
			outD2.fill(0.0, lastOff, lastOff + d)
		}
	}

	/** Zero-phase 8th-order critically damped SVF (`zpSVF4`) + optional non-uniform 2nd derivative. */
	internal fun zpSvf4AndAccel(
		x: DoubleArray,
		n: Int,
		d: Int,
		t: DoubleArray,
		fcHz: Double = 4.2,
		gapResetS: Double = 0.15,
		outFilt: DoubleArray? = null,
		outD2: DoubleArray? = null,
		scratch: ZpFilterScratch? = null,
		pacer: CooperativePacer? = null,
		paceEpoch: Long = 0L,
		paceEpochSource: AtomicLong? = null,
	): Boolean {
		if (n <= 0 || d <= 0 || (outFilt == null && outD2 == null)) return true
		val tauS = 1.0 / (2.0 * PI * fcHz)
		if (d <= 3 && outFilt != null && outD2 != null && x !== outFilt && x !== outD2) {
			val pass1 = if (scratch != null) {
				scratch.ensureSlice(n, d, needD2 = false)
				scratch.pass1Slice
			} else {
				DoubleArray(n * d)
			}
			if (!zpFiltFiltExact(x, n, d, t, tauS, zeta = 1.0, gapResetS = gapResetS, out = pass1, scratch = scratch, pacer = pacer, paceEpoch = paceEpoch, paceEpochSource = paceEpochSource)) return false
			if (!zpFiltFiltExact(pass1, n, d, t, tauS, zeta = 1.0, gapResetS = gapResetS, out = outFilt, scratch = scratch, pacer = pacer, paceEpoch = paceEpoch, paceEpochSource = paceEpochSource)) return false
			centralDiff2NonUniform(outFilt, n, d, t, gapResetS = gapResetS, outD2 = outD2)
			return true
		}
		val sliceW = min(3, d)
		val inSlice: DoubleArray
		val pass1Slice: DoubleArray
		val filtSlice: DoubleArray
		val d2Slice: DoubleArray?
		if (scratch != null) {
			scratch.ensureSlice(n, sliceW, needD2 = outD2 != null)
			inSlice = scratch.inSlice
			pass1Slice = scratch.pass1Slice
			filtSlice = scratch.filtSlice
			d2Slice = if (outD2 != null) scratch.d2Slice else null
		} else {
			inSlice = DoubleArray(n * sliceW)
			pass1Slice = DoubleArray(n * sliceW)
			filtSlice = DoubleArray(n * sliceW)
			d2Slice = if (outD2 != null) DoubleArray(n * sliceW) else null
		}
		var c0 = 0
		while (c0 < d) {
			val dc = min(sliceW, d - c0)
			for (i in 0 until n) {
				val srcOff = i * d + c0
				val dstOff = i * dc
				for (c in 0 until dc) {
					inSlice[dstOff + c] = x[srcOff + c]
				}
			}
			if (!zpFiltFiltExact(inSlice, n, dc, t, tauS, zeta = 1.0, gapResetS = gapResetS, out = pass1Slice, scratch = scratch, pacer = pacer, paceEpoch = paceEpoch, paceEpochSource = paceEpochSource)) return false
			if (!zpFiltFiltExact(pass1Slice, n, dc, t, tauS, zeta = 1.0, gapResetS = gapResetS, out = filtSlice, scratch = scratch, pacer = pacer, paceEpoch = paceEpoch, paceEpochSource = paceEpochSource)) return false
			if (outFilt != null) {
				for (i in 0 until n) {
					val srcOff = i * dc
					val dstOff = i * d + c0
					for (c in 0 until dc) {
						outFilt[dstOff + c] = filtSlice[srcOff + c]
					}
				}
			}
			if (outD2 != null && d2Slice != null) {
				centralDiff2NonUniform(filtSlice, n, dc, t, gapResetS = gapResetS, outD2 = d2Slice)
				for (i in 0 until n) {
					val srcOff = i * dc
					val dstOff = i * d + c0
					for (c in 0 until dc) {
						outD2[dstOff + c] = d2Slice[srcOff + c]
					}
				}
			}
			c0 += dc
		}
		return true
	}
}

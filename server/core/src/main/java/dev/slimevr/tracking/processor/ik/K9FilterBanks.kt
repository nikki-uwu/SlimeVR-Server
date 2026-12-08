package dev.slimevr.tracking.processor.ik

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.expm1
import kotlin.math.max

/**
 * Zero-allocation causal filter and envelope banks used by [HighDisturbanceTrackerFilter] (`K9_Final`).
 * Extracted from `HighDisturbanceTrackerFilter.kt` for readability with zero runtime/ABI change.
 */
private const val K9_BANK_GAP_RESET_S = 0.15
private const val K9_DENORMAL_FLUSH_THRESH = 1e-20

private fun flushDenormal(v: Double): Double = if (abs(v) < K9_DENORMAL_FLUSH_THRESH) 0.0 else v

/** Zero-alloc variable-dt Crit2 filter bank with bumpless secant span-boot init. */
internal class K9Crit2Bank(
	private val nCh: Int,
	private val fcHz: Double,
	private val bootS: Double,
	private val zeroMode: Boolean,
) {
	private val wn = 2.0 * PI * fcHz
	private val wn2 = wn * wn
	private val lag = 2.0 / wn

	internal fun effectiveFcHz(dtEffS: Double): Double = if (dtEffS > 0.0 && fcHz * dtEffS > 0.22) max(4.0, 0.22 / dtEffS) else fcHz

	private val xPrev = DoubleArray(nCh)
	private val xB0 = DoubleArray(nCh)
	private val xMid = DoubleArray(nCh)
	val y = DoubleArray(nCh)
	val v = DoubleArray(nCh)
	val aOut = DoubleArray(nCh)

	private var tB0 = 0.0
	private var tMid = 0.0
	private var hasMid = false
	private var booting = true

	fun resetSpan(x: DoubleArray, xOff: Int, tS: Double) {
		System.arraycopy(x, xOff, xPrev, 0, nCh)
		System.arraycopy(x, xOff, xB0, 0, nCh)
		if (zeroMode) {
			y.fill(0.0)
		} else {
			System.arraycopy(x, xOff, y, 0, nCh)
		}
		v.fill(0.0)
		aOut.fill(0.0)
		tB0 = tS
		tMid = tS
		hasMid = false
		booting = true
	}

	fun step(x: DoubleArray, xOff: Int, tS: Double, dtS: Double, dtEffS: Double = 0.0) {
		val wnEff: Double
		val wn2Eff: Double
		val lagEff: Double
		if (dtEffS > 0.0 && fcHz * dtEffS > 0.22) {
			val fcEff = max(4.0, 0.22 / dtEffS)
			wnEff = 2.0 * PI * fcEff
			wn2Eff = wnEff * wnEff
			lagEff = 2.0 / wnEff
		} else {
			wnEff = wn
			wn2Eff = wn2
			lagEff = lag
		}

		val ds = tS - tB0
		if (booting) {
			if (!hasMid && ds >= 0.5 * bootS) {
				System.arraycopy(x, xOff, xMid, 0, nCh)
				tMid = tS
				hasMid = true
			}
			if (ds >= bootS && hasMid) {
				if (zeroMode) {
					y.fill(0.0)
					v.fill(0.0)
				} else {
					val dt1 = max(tMid - tB0, 1e-4)
					val dt2 = max(tS - tMid, 1e-4)
					val inv1 = 1.0 / dt1
					val inv2 = 1.0 / dt2
					val extScale = (0.5 * dt2) / max(0.5 * (dt1 + dt2), 1e-4)
					for (c in 0 until nCh) {
						val xc = x[xOff + c]
						val xm = xMid[c]
						val vm1 = (xm - xB0[c]) * inv1
						val vm2 = (xc - xm) * inv2
						val ve = vm2 + (vm2 - vm1) * extScale
						y[c] = xc - lagEff * ve
						v[c] = ve
					}
				}
				aOut.fill(0.0)
				booting = false
				System.arraycopy(x, xOff, xPrev, 0, nCh)
				return
			}
			if (zeroMode) {
				System.arraycopy(x, xOff, xPrev, 0, nCh)
				return
			}
		}

		val dtC = dtS.coerceIn(1e-6, K9_BANK_GAP_RESET_S)
		val wnDt = wnEff * dtC
		val ex = exp(-wnDt)
		val cEe = ex * (1.0 + wnDt)
		val cEv = ex * dtC
		val cVe = ex * (-wn2Eff * dtC)
		val cVv = ex * (1.0 - wnDt)

		for (c in 0 until nCh) {
			val xn = x[xOff + c]
			val u = 0.5 * (xPrev[c] + xn)
			xPrev[c] = xn
			val e = y[c] - u
			val vc = v[c]
			val yn = flushDenormal(u + cEe * e + cEv * vc)
			val vn = flushDenormal(cVe * e + cVv * vc)
			y[c] = yn
			v[c] = vn
			aOut[c] = flushDenormal(wn2Eff * (u - yn) - 2.0 * wnEff * vn)
		}
	}
}

/** Zero-alloc variable-dt 4th-order SVF bank with bumpless secant span-boot init. */
internal class K9Svf4Bank(
	private val nCh: Int,
	fcHz: Double,
	private val bootS: Double,
	private val zeroMode: Boolean,
) {
	private val wn = 2.0 * PI * fcHz
	private val wn2 = wn * wn
	private val lag1 = 2.0 / wn

	private val xPrev = DoubleArray(nCh)
	private val xB0 = DoubleArray(nCh)
	private val xMid = DoubleArray(nCh)
	private val y1 = DoubleArray(nCh)
	private val v1 = DoubleArray(nCh)
	val y2 = DoubleArray(nCh)
	val v2 = DoubleArray(nCh)
	val a2Out = DoubleArray(nCh)

	private var tB0 = 0.0
	private var tMid = 0.0
	private var hasMid = false
	private var booting = true

	fun resetSpan(x: DoubleArray, xOff: Int, tS: Double) {
		System.arraycopy(x, xOff, xPrev, 0, nCh)
		System.arraycopy(x, xOff, xB0, 0, nCh)
		if (zeroMode) {
			y1.fill(0.0)
			y2.fill(0.0)
		} else {
			System.arraycopy(x, xOff, y1, 0, nCh)
			System.arraycopy(x, xOff, y2, 0, nCh)
		}
		v1.fill(0.0)
		v2.fill(0.0)
		a2Out.fill(0.0)
		tB0 = tS
		tMid = tS
		hasMid = false
		booting = true
	}

	fun step(x: DoubleArray, xOff: Int, tS: Double, dtS: Double) {
		val ds = tS - tB0
		if (booting) {
			if (!hasMid && ds >= 0.5 * bootS) {
				System.arraycopy(x, xOff, xMid, 0, nCh)
				tMid = tS
				hasMid = true
			}
			if (ds >= bootS && hasMid) {
				if (zeroMode) {
					y1.fill(0.0)
					v1.fill(0.0)
					y2.fill(0.0)
					v2.fill(0.0)
				} else {
					val dt1 = max(tMid - tB0, 1e-4)
					val dt2 = max(tS - tMid, 1e-4)
					val inv1 = 1.0 / dt1
					val inv2 = 1.0 / dt2
					val extScale = (0.5 * dt2) / max(0.5 * (dt1 + dt2), 1e-4)
					for (c in 0 until nCh) {
						val xc = x[xOff + c]
						val xm = xMid[c]
						val vm1 = (xm - xB0[c]) * inv1
						val vm2 = (xc - xm) * inv2
						val ve = vm2 + (vm2 - vm1) * extScale
						y1[c] = xc - lag1 * ve
						v1[c] = ve
						y2[c] = xc - 2.0 * lag1 * ve
						v2[c] = ve
					}
				}
				a2Out.fill(0.0)
				booting = false
				System.arraycopy(x, xOff, xPrev, 0, nCh)
				return
			}
			if (zeroMode) {
				System.arraycopy(x, xOff, xPrev, 0, nCh)
				return
			}
		}

		val dtC = dtS.coerceIn(1e-6, K9_BANK_GAP_RESET_S)
		val wnDt = wn * dtC
		val ex = exp(-wnDt)
		val cEe = ex * (1.0 + wnDt)
		val cEv = ex * dtC
		val cVe = ex * (-wn2 * dtC)
		val cVv = ex * (1.0 - wnDt)

		for (c in 0 until nCh) {
			val xn = x[xOff + c]
			val u1 = 0.5 * (xPrev[c] + xn)
			xPrev[c] = xn

			val y1p = y1[c]
			val e1 = y1p - u1
			val v1c = v1[c]
			val y1n = flushDenormal(u1 + cEe * e1 + cEv * v1c)
			v1[c] = flushDenormal(cVe * e1 + cVv * v1c)
			y1[c] = y1n

			val u2 = 0.5 * (y1p + y1n)
			val e2 = y2[c] - u2
			val v2c = v2[c]
			val y2n = flushDenormal(u2 + cEe * e2 + cEv * v2c)
			val v2n = flushDenormal(cVe * e2 + cVv * v2c)
			y2[c] = y2n
			v2[c] = v2n
			a2Out[c] = flushDenormal(wn2 * (y1n - y2n) - 2.0 * wn * v2n)
		}
	}
}

/** Zero-alloc first-order causal LP1 tracking input directly during span boot. */
internal class K9Lp1Bank(
	private val nCh: Int,
	private val tauS: Double,
	private val bootS: Double,
) {
	private val xPrev = DoubleArray(nCh)
	val y = DoubleArray(nCh)
	private var tStart = 0.0

	fun resetSpan(x: DoubleArray, xOff: Int, tS: Double) {
		System.arraycopy(x, xOff, xPrev, 0, nCh)
		System.arraycopy(x, xOff, y, 0, nCh)
		tStart = tS
	}

	fun step(x: DoubleArray, xOff: Int, tS: Double, dtS: Double) {
		if ((tS - tStart) <= bootS) {
			System.arraycopy(x, xOff, y, 0, nCh)
			System.arraycopy(x, xOff, xPrev, 0, nCh)
			return
		}
		val dtC = dtS.coerceIn(1e-6, K9_BANK_GAP_RESET_S)
		val al = 1.0 - exp(-dtC / max(tauS, 1e-4))
		for (c in 0 until nCh) {
			val xn = x[xOff + c]
			val mid = 0.5 * (xPrev[c] + xn)
			xPrev[c] = xn
			y[c] = flushDenormal(y[c] + al * (mid - y[c]))
		}
	}
}

/** Zero-alloc causal leaky velocity integrator holding 0 during span boot. */
internal class K9LeakyIntBank(
	private val nCh: Int,
	private val tauS: Double,
	private val bootS: Double,
) {
	private val xPrev = DoubleArray(nCh)
	val y = DoubleArray(nCh)
	private var tStart = 0.0

	fun resetSpan(x: DoubleArray, xOff: Int, tS: Double) {
		System.arraycopy(x, xOff, xPrev, 0, nCh)
		y.fill(0.0)
		tStart = tS
	}

	fun step(x: DoubleArray, xOff: Int, tS: Double, dtS: Double) {
		if ((tS - tStart) <= bootS) {
			y.fill(0.0)
			System.arraycopy(x, xOff, xPrev, 0, nCh)
			return
		}
		val dtC = dtS.coerceIn(1e-6, K9_BANK_GAP_RESET_S)
		val dec = exp(-dtC / tauS)
		val gain = (-expm1(-dtC / tauS)) * tauS
		for (c in 0 until nCh) {
			val xn = x[xOff + c]
			val mid = 0.5 * (xPrev[c] + xn)
			xPrev[c] = xn
			y[c] = flushDenormal(dec * y[c] + gain * mid)
		}
	}
}

/** Zero-alloc causal sliding-window maximum deque bank with fixed circular rings. */
internal class K9SlidingMaxBank(
	private val nCh: Int,
	private val holdS: Double,
	private val cap: Int = 512,
) {
	private val mask = cap - 1
	private val ringT = DoubleArray(nCh * cap)
	private val ringV = DoubleArray(nCh * cap)
	private val head = IntArray(nCh)
	private val tail = IntArray(nCh)
	private val count = IntArray(nCh)
	val out = DoubleArray(nCh)

	fun clearAll() {
		head.fill(0)
		tail.fill(0)
		count.fill(0)
		out.fill(0.0)
	}

	fun push(ch: Int, tS: Double, v: Double): Double {
		val base = ch * cap
		var h = head[ch]
		var tl = tail[ch]
		var cnt = count[ch]

		while (cnt > 0) {
			val lastIdx = (tl - 1) and mask
			if (ringV[base + lastIdx] <= v) {
				tl = lastIdx
				cnt--
			} else {
				break
			}
		}
		if (cnt == cap) {
			h = (h + 1) and mask
			cnt--
		}
		ringT[base + tl] = tS
		ringV[base + tl] = v
		tl = (tl + 1) and mask
		cnt++

		val cut = tS - holdS
		while (cnt > 0 && ringT[base + h] < cut) {
			h = (h + 1) and mask
			cnt--
		}

		head[ch] = h
		tail[ch] = tl
		count[ch] = cnt
		val res = if (cnt > 0) ringV[base + h] else v
		out[ch] = res
		return res
	}
}

/** Zero-alloc causal exponential peak-hold envelope bank. */
internal class K9PeakHoldBank(
	private val nCh: Int,
	private val tauDecS: Double,
) {
	val cur = DoubleArray(nCh)

	fun resetTo(x: DoubleArray) {
		System.arraycopy(x, 0, cur, 0, nCh)
	}

	fun step(x: DoubleArray, dtS: Double) {
		if (dtS >= 0.14) {
			System.arraycopy(x, 0, cur, 0, nCh)
			return
		}
		val dtC = dtS.coerceIn(1e-4, 0.15)
		val dec = exp(-dtC / max(tauDecS, 1e-4))
		for (c in 0 until nCh) {
			cur[c] = flushDenormal(max(x[c], cur[c] * dec))
		}
	}
}

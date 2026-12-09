package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.Arena
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

// -------------------------------------------------------------------------
// Zero-Copy SPSC Reader, Paced ZP Filter, 25 Hz Cache, Jacobi & Strap Solver
// -------------------------------------------------------------------------

internal fun BackgroundReferenceEstimator.checkAbortActive(): Boolean = checkAbort(curSolvePaced, curSolveEpoch, curSolveStartSeq)

internal fun BackgroundReferenceEstimator.checkAbortActiveNow(): Boolean = checkAbortNow(curSolvePaced, curSolveEpoch, curSolveStartSeq)

internal fun BackgroundReferenceEstimator.isRingOverwritten(startSeq: Long): Boolean = (writeStartSeq.get() - startSeq) >= (BackgroundReferenceEstimator.RING_CAP - BackgroundReferenceEstimator.GUARD_SLOTS)

/**
 * Direct-clock abort and cooperative pacing check for strided tight loops (e.g. `(k and 63) == 0`).
 * Because tight loops already stride calls by 64 samples, calling `getPacer().maybeYieldNow(solveEpoch)`
 * avoids accidental `64 * 64 = 4,096`-sample double-striding (which otherwise overshoots the
 * `0.35 ms` slice budget by `0.11-0.19 ms`), while keeping volatile reads 64x lower than per-sample
 * checking and re-checking SPSC ring overwrite only if the thread actually parked.
 */
internal fun BackgroundReferenceEstimator.checkAbort(paced: Boolean, epoch: Long, startSeq: Long): Boolean {
	if (!paced) {
		return solveEpoch.get() != epoch ||
			Thread.currentThread().isInterrupted ||
			isRingOverwritten(startSeq)
	}
	if (isRingOverwritten(startSeq)) return true
	val yieldsBefore = getPacer().yieldCount
	if (getPacer().maybeYieldNow(solveEpoch)) return true
	return getPacer().yieldCount != yieldsBefore && isRingOverwritten(startSeq)
}

/**
 * Direct-clock abort and cooperative pacing check (`getPacer().maybeYieldNow`) for heavy outer-loop
 * iterations (9x9 Woodbury/Cholesky, arm sphere grid angles, mounting feature/window ticks) so
 * active compute slices stay tightly bounded near the 0.35 ms budget.
 */
internal fun BackgroundReferenceEstimator.checkAbortNow(paced: Boolean, epoch: Long, startSeq: Long): Boolean {
	if (!paced) {
		return solveEpoch.get() != epoch ||
			Thread.currentThread().isInterrupted ||
			isRingOverwritten(startSeq)
	}
	if (isRingOverwritten(startSeq)) return true
	val yieldsBefore = getPacer().yieldCount
	if (getPacer().maybeYieldNow(solveEpoch)) return true
	return getPacer().yieldCount != yieldsBefore && isRingOverwritten(startSeq)
}

internal fun BackgroundReferenceEstimator.ringIdx(seq: Long): Int = (seq and BackgroundReferenceEstimator.RING_MASK).toInt()

internal fun BackgroundReferenceEstimator.unpackQuat3ToMat3(q3: FloatArray, off: Int, out9: DoubleArray, dstOff: Int = 0) {
	val qx = q3[off].toDouble()
	val qy = q3[off + 1].toDouble()
	val qz = q3[off + 2].toDouble()
	val qw = sqrt(max(0.0, 1.0 - qx * qx - qy * qy - qz * qz))
	val xx = qx * qx
	val yy = qy * qy
	val zz = qz * qz
	val xy = qx * qy
	val xz = qx * qz
	val yz = qy * qz
	val xw = qx * qw
	val yw = qy * qw
	val zw = qz * qw
	out9[dstOff + 0] = 1.0 - 2.0 * (yy + zz)
	out9[dstOff + 1] = 2.0 * (xy - zw)
	out9[dstOff + 2] = 2.0 * (xz + yw)
	out9[dstOff + 3] = 2.0 * (xy + zw)
	out9[dstOff + 4] = 1.0 - 2.0 * (xx + zz)
	out9[dstOff + 5] = 2.0 * (yz - xw)
	out9[dstOff + 6] = 2.0 * (xz - yw)
	out9[dstOff + 7] = 2.0 * (yz + xw)
	out9[dstOff + 8] = 1.0 - 2.0 * (xx + yy)
}

internal fun BackgroundReferenceEstimator.unpackQuat3MatElem(q3: FloatArray, off: Int, elem: Int): Double {
	val qx = q3[off].toDouble()
	val qy = q3[off + 1].toDouble()
	val qz = q3[off + 2].toDouble()
	// Diagonal elements (0, 4, 8) do not depend on qw, avoiding sqrt on 1/3 of all channels.
	return when (elem) {
		0 -> 1.0 - 2.0 * (qy * qy + qz * qz)

		4 -> 1.0 - 2.0 * (qx * qx + qz * qz)

		1 -> {
			val qw = sqrt(max(0.0, 1.0 - qx * qx - qy * qy - qz * qz))
			2.0 * (qx * qy - qz * qw)
		}

		2 -> {
			val qw = sqrt(max(0.0, 1.0 - qx * qx - qy * qy - qz * qz))
			2.0 * (qx * qz + qy * qw)
		}

		3 -> {
			val qw = sqrt(max(0.0, 1.0 - qx * qx - qy * qy - qz * qz))
			2.0 * (qx * qy + qz * qw)
		}

		5 -> {
			val qw = sqrt(max(0.0, 1.0 - qx * qx - qy * qy - qz * qz))
			2.0 * (qy * qz - qx * qw)
		}

		6 -> {
			val qw = sqrt(max(0.0, 1.0 - qx * qx - qy * qy - qz * qz))
			2.0 * (qx * qz - qy * qw)
		}

		7 -> {
			val qw = sqrt(max(0.0, 1.0 - qx * qx - qy * qy - qz * qz))
			2.0 * (qy * qz + qx * qw)
		}

		else -> 1.0 - 2.0 * (qx * qx + qy * qy)
	}
}

internal fun BackgroundReferenceEstimator.unpackQuat3UpY(q3: FloatArray, off: Int): Double {
	val qx = q3[off].toDouble()
	val qz = q3[off + 2].toDouble()
	return 1.0 - 2.0 * (qx * qx + qz * qz)
}

internal fun BackgroundReferenceEstimator.quatAngleDegFromUnit3(q3: FloatArray, offA: Int, offB: Int): Double {
	val ax = q3[offA].toDouble()
	val ay = q3[offA + 1].toDouble()
	val az = q3[offA + 2].toDouble()
	val aw = sqrt(max(0.0, 1.0 - ax * ax - ay * ay - az * az))
	val bx = q3[offB].toDouble()
	val by = q3[offB + 1].toDouble()
	val bz = q3[offB + 2].toDouble()
	val bw = sqrt(max(0.0, 1.0 - bx * bx - by * by - bz * bz))
	val rw = abs(aw * bw + ax * bx + ay * by + az * bz)
	val rx = aw * bx - ax * bw - ay * bz + az * by
	val ry = aw * by + ax * bz - ay * bw - az * bx
	val rz = aw * bz - ax * by + ay * bx - az * bw
	return 2.0 * atan2(sqrt(rx * rx + ry * ry + rz * rz), rw) * BackgroundReferenceEstimator.RAD_TO_DEG
}

internal fun BackgroundReferenceEstimator.computeYawStepBetweenQuats(qPre: DoubleArray, preOff: Int, qPost: DoubleArray, postOff: Int): Double {
	val a = arena ?: return 0.0
	IkMath.quatToMat3(qPre[preOff], qPre[preOff + 1], qPre[preOff + 2], qPre[preOff + 3], a.vec9A, 0)
	IkMath.quatToMat3(qPost[postOff], qPost[postOff + 1], qPost[postOff + 2], qPost[postOff + 3], a.vec9B, 0)
	// dR = R_post @ R_pre^T
	for (r in 0 until 3) {
		for (c in 0 until 3) {
			var s = 0.0
			for (k in 0 until 3) s += a.vec9B[r * 3 + k] * a.vec9A[c * 3 + k]
			a.vec9C[r * 3 + c] = s
		}
	}
	return IkMath.verticalYawRadFromMat3(a.vec9C, 0)
}

/**
 * Zero-alloc 1-channel zero-phase continuous-time `filtfilt` operating in-place on `a.filtFwd[0..nSeg-1]`
 * using timestamps `ringTSec[startSeq + segOff .. + nSeg]`, reflection-padded per contiguous gap sub-segment.
 * Runs forward and backward passes directly in-place (zero array reversal) and writes the filtered
 * result back to `a.filtFwd[0..nSeg-1]`.
 */
internal fun BackgroundReferenceEstimator.zpFiltFilt1ChPaced(
	a: Arena,
	segSeq0: Long,
	nSeg: Int,
	dtMed: Double,
	tauS: Double,
	zeta: Double,
	gapResetS: Double,
	epoch: Long,
	paced: Boolean,
	startSeq: Long,
): Boolean {
	if (nSeg < 4 || tauS <= 1e-6) return true
	val t0Abs = a.ringTSec[ringIdx(segSeq0)]
	var subStart = 0
	while (subStart < nSeg) {
		if (checkAbort(paced, epoch, startSeq)) return false
		var subEnd = subStart + 1
		var prevT = a.ringTSec[ringIdx(segSeq0 + subStart)] - t0Abs
		while (subEnd < nSeg) {
			if ((subEnd and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
			val curT = a.ringTSec[ringIdx(segSeq0 + subEnd)] - t0Abs
			val dt = curT - prevT
			if (dt <= 0.0 || dt > gapResetS) break
			prevT = curT
			subEnd++
		}
		val m = subEnd - subStart
		if (m >= 8) {
			val pad = (3.0 * tauS / max(dtMed, 1e-4)).roundToInt().coerceIn(4, min(BackgroundReferenceEstimator.MAX_PAD, m - 1))
			val nExt = m + 2 * pad
			val tFirst = a.ringTSec[ringIdx(segSeq0 + subStart)] - t0Abs
			val xFirst = a.filtFwd[subStart]
			for (i in 0 until pad) {
				val j = subStart + pad - i
				val tj = a.ringTSec[ringIdx(segSeq0 + j)] - t0Abs
				a.filtTExt[i] = tFirst - (tj - tFirst)
				a.filtXExt[i] = 2.0 * xFirst - a.filtFwd[j]
			}
			for (i in 0 until m) {
				if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				a.filtTExt[pad + i] = a.ringTSec[ringIdx(segSeq0 + subStart + i)] - t0Abs
				a.filtXExt[pad + i] = a.filtFwd[subStart + i]
			}
			val tLast = a.ringTSec[ringIdx(segSeq0 + subEnd - 1)] - t0Abs
			val xLast = a.filtFwd[subEnd - 1]
			for (i in 0 until pad) {
				val j = subEnd - 2 - i
				val tj = a.ringTSec[ringIdx(segSeq0 + j)] - t0Abs
				a.filtTExt[pad + m + i] = tLast + (tLast - tj)
				a.filtXExt[pad + m + i] = 2.0 * xLast - a.filtFwd[j]
			}
			if (!damp2ExactForwardInPlace1ChPaced(a.filtXExt, a.filtTExt, nExt, tauS, zeta, gapResetS, epoch, paced, startSeq)) {
				return false
			}
			if (!damp2ExactBackwardInPlace1ChPaced(a.filtXExt, a.filtTExt, nExt, tauS, zeta, gapResetS, epoch, paced, startSeq)) {
				return false
			}
			for (i in 0 until m) {
				if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				a.filtFwd[subStart + i] = a.filtXExt[pad + i]
			}
		}
		subStart = subEnd
	}
	return true
}

/**
 * Zero-alloc masked 1-channel zero-phase `filtfilt` operating strictly per clean contiguous
 * sub-segment (`maskBuf[maskOff + i] != 0`, `len >= minSubLen`, `dt <= gapResetS`).
 * Never filters across invalid `(0, 0, 0)` sentinels, freezes, or teleport jumps.
 */
internal fun BackgroundReferenceEstimator.zpFiltFiltMasked1ChPaced(
	a: Arena,
	segSeq0: Long,
	nSeg: Int,
	maskBuf: ShortArray,
	maskOff: Int,
	minSubLen: Int,
	dtMed: Double,
	tauS: Double,
	zeta: Double,
	gapResetS: Double,
	epoch: Long,
	paced: Boolean,
	startSeq: Long,
): Boolean {
	if (nSeg < minSubLen || tauS <= 1e-6) return true
	val t0Abs = a.ringTSec[ringIdx(segSeq0)]
	var subStart = 0
	while (subStart < nSeg) {
		if (checkAbort(paced, epoch, startSeq)) return false
		while (subStart < nSeg && maskBuf[maskOff + subStart].toInt() == 0) {
			if ((subStart and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
			subStart++
		}
		if (subStart >= nSeg) break
		var subEnd = subStart + 1
		var prevT = a.ringTSec[ringIdx(segSeq0 + subStart)] - t0Abs
		while (subEnd < nSeg && maskBuf[maskOff + subEnd].toInt() != 0) {
			if ((subEnd and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
			val curT = a.ringTSec[ringIdx(segSeq0 + subEnd)] - t0Abs
			val dt = curT - prevT
			if (dt <= 0.0 || dt > gapResetS) break
			prevT = curT
			subEnd++
		}
		val m = subEnd - subStart
		if (m >= minSubLen) {
			val pad = (3.0 * tauS / max(dtMed, 1e-4)).roundToInt().coerceIn(4, min(BackgroundReferenceEstimator.MAX_PAD, m - 1))
			val nExt = m + 2 * pad
			val tFirst = a.ringTSec[ringIdx(segSeq0 + subStart)] - t0Abs
			val xFirst = a.filtFwd[subStart]
			for (i in 0 until pad) {
				val j = subStart + pad - i
				val tj = a.ringTSec[ringIdx(segSeq0 + j)] - t0Abs
				a.filtTExt[i] = tFirst - (tj - tFirst)
				a.filtXExt[i] = 2.0 * xFirst - a.filtFwd[j]
			}
			for (i in 0 until m) {
				if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				a.filtTExt[pad + i] = a.ringTSec[ringIdx(segSeq0 + subStart + i)] - t0Abs
				a.filtXExt[pad + i] = a.filtFwd[subStart + i]
			}
			val tLast = a.ringTSec[ringIdx(segSeq0 + subEnd - 1)] - t0Abs
			val xLast = a.filtFwd[subEnd - 1]
			for (i in 0 until pad) {
				val j = subEnd - 2 - i
				val tj = a.ringTSec[ringIdx(segSeq0 + j)] - t0Abs
				a.filtTExt[pad + m + i] = tLast + (tLast - tj)
				a.filtXExt[pad + m + i] = 2.0 * xLast - a.filtFwd[j]
			}
			if (!damp2ExactForwardInPlace1ChPaced(a.filtXExt, a.filtTExt, nExt, tauS, zeta, gapResetS, epoch, paced, startSeq)) {
				return false
			}
			if (!damp2ExactBackwardInPlace1ChPaced(a.filtXExt, a.filtTExt, nExt, tauS, zeta, gapResetS, epoch, paced, startSeq)) {
				return false
			}
			for (i in 0 until m) {
				if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				a.filtFwd[subStart + i] = a.filtXExt[pad + i]
			}
		}
		subStart = subEnd
	}
	return true
}

/** In-place exact continuous-time ZOH forward pass (`x` overwritten cleanly with `y`). */
internal fun BackgroundReferenceEstimator.damp2ExactForwardInPlace1ChPaced(
	x: DoubleArray,
	t: DoubleArray,
	nExt: Int,
	tauS: Double,
	zeta: Double,
	gapResetS: Double,
	epoch: Long,
	paced: Boolean,
	startSeq: Long,
): Boolean {
	if (nExt <= 1 || tauS <= 1e-6) return true
	val wn = 1.0 / tauS
	val wn2 = wn * wn
	val sig = zeta * wn
	val underdamped = zeta < 0.999
	val wd = if (underdamped) wn * sqrt(max(1e-8, 1.0 - zeta * zeta)) else 0.0
	val invWd = if (underdamped) 1.0 / wd else 0.0
	val sigOverWd = if (underdamped) sig * invWd else 0.0
	val negWn2OverWd = if (underdamped) (-sig * sig * invWd - wd) else 0.0
	var y = x[0]
	var v = 0.0
	var prevRaw = x[0]
	for (k in 0 until nExt - 1) {
		if ((k and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
		val dt = t[k + 1] - t[k]
		val curRaw = x[k + 1]
		if (dt <= 0.0 || dt > gapResetS) {
			y = curRaw
			v = 0.0
			x[k + 1] = curRaw
			prevRaw = curRaw
			continue
		}
		val dtC = dt.coerceIn(1e-6, gapResetS)
		val uk = 0.5 * (prevRaw + curRaw)
		val e0 = y - uk
		val cEe: Double
		val cEv: Double
		val cVe: Double
		val cVv: Double
		if (underdamped) {
			val ex = exp(-sig * dtC)
			val cd = cos(wd * dtC)
			val sd = sin(wd * dtC)
			cEe = ex * (cd + sigOverWd * sd)
			cEv = ex * (sd * invWd)
			cVe = ex * (negWn2OverWd * sd)
			cVv = ex * (cd - sigOverWd * sd)
		} else {
			val ex = exp(-wn * dtC)
			cEe = ex * (1.0 + wn * dtC)
			cEv = ex * dtC
			cVe = ex * (-wn2 * dtC)
			cVv = ex * (1.0 - wn * dtC)
		}
		y = uk + cEe * e0 + cEv * v
		v = cVe * e0 + cVv * v
		x[k + 1] = y
		prevRaw = curRaw
	}
	return true
}

/**
 * In-place exact continuous-time ZOH backward pass (`k = nExt-2 downTo 0`), avoiding array
 * reversal. Mathematically bit-identical to reversing `(x, -t)` and running forward because
 * `(-t[k]) - (-t[k + 1]) == t[k + 1] - t[k]`.
 */
internal fun BackgroundReferenceEstimator.damp2ExactBackwardInPlace1ChPaced(
	x: DoubleArray,
	t: DoubleArray,
	nExt: Int,
	tauS: Double,
	zeta: Double,
	gapResetS: Double,
	epoch: Long,
	paced: Boolean,
	startSeq: Long,
): Boolean {
	if (nExt <= 1 || tauS <= 1e-6) return true
	val wn = 1.0 / tauS
	val wn2 = wn * wn
	val sig = zeta * wn
	val underdamped = zeta < 0.999
	val wd = if (underdamped) wn * sqrt(max(1e-8, 1.0 - zeta * zeta)) else 0.0
	val invWd = if (underdamped) 1.0 / wd else 0.0
	val sigOverWd = if (underdamped) sig * invWd else 0.0
	val negWn2OverWd = if (underdamped) (-sig * sig * invWd - wd) else 0.0
	var y = x[nExt - 1]
	var v = 0.0
	var prevRaw = y
	for (k in (nExt - 2) downTo 0) {
		if ((k and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
		val dt = t[k + 1] - t[k]
		val curRaw = x[k]
		if (dt <= 0.0 || dt > gapResetS) {
			y = curRaw
			v = 0.0
			x[k] = curRaw
			prevRaw = curRaw
			continue
		}
		val dtC = dt.coerceIn(1e-6, gapResetS)
		val uk = 0.5 * (prevRaw + curRaw)
		val e0 = y - uk
		val cEe: Double
		val cEv: Double
		val cVe: Double
		val cVv: Double
		if (underdamped) {
			val ex = exp(-sig * dtC)
			val cd = cos(wd * dtC)
			val sd = sin(wd * dtC)
			cEe = ex * (cd + sigOverWd * sd)
			cEv = ex * (sd * invWd)
			cVe = ex * (negWn2OverWd * sd)
			cVv = ex * (cd - sigOverWd * sd)
		} else {
			val ex = exp(-wn * dtC)
			cEe = ex * (1.0 + wn * dtC)
			cEv = ex * dtC
			cVe = ex * (-wn2 * dtC)
			cVv = ex * (1.0 - wn * dtC)
		}
		y = uk + cEe * e0 + cEv * v
		v = cVe * e0 + cVv * v
		x[k] = y
		prevRaw = curRaw
	}
	return true
}

/**
 * Precomputes reflection-padded step durations `dtC[0..nExt-2]` into `a.filtTExt` (with `-1.0`
 * marking any gap reset) and critically-damped decay factors `exp(-wn * dtC)` into `a.filtFwd`
 * ONCE for contiguous sub-segment `[subStart..subStart+m)`. Reused across all 4 sweeps of
 * `zpSVF4` and across all channels sharing this sub-segment (`0 B` added to `Arena`).
 */
internal fun BackgroundReferenceEstimator.precomputeCrit2SubsegDtAndExp(
	a: Arena,
	segSeq0: Long,
	subStart: Int,
	m: Int,
	pad: Int,
	t0Abs: Double,
	wn: Double,
	gapResetS: Double,
	epoch: Long,
	paced: Boolean,
	startSeq: Long,
): Boolean {
	val subEnd = subStart + m
	val nExt = m + (pad shl 1)
	val tFirst = a.ringTSec[ringIdx(segSeq0 + subStart)] - t0Abs
	for (i in 0 until pad) {
		val j = subStart + pad - i
		val tj = a.ringTSec[ringIdx(segSeq0 + j)] - t0Abs
		a.filtTExt[i] = tFirst - (tj - tFirst)
	}
	for (i in 0 until m) {
		if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
		a.filtTExt[pad + i] = a.ringTSec[ringIdx(segSeq0 + subStart + i)] - t0Abs
	}
	val tLast = a.ringTSec[ringIdx(segSeq0 + subEnd - 1)] - t0Abs
	for (i in 0 until pad) {
		val j = subEnd - 2 - i
		val tj = a.ringTSec[ringIdx(segSeq0 + j)] - t0Abs
		a.filtTExt[pad + m + i] = tLast + (tLast - tj)
	}
	// Convert extended timestamps in-place to step durations dtC[k] (in a.filtTExt) and
	// exp(-wn * dtC[k]) (in a.filtFwd); reading [k + 1] before writing [k] is strictly safe.
	val dtArr = a.filtTExt
	val exArr = a.filtFwd
	for (k in 0 until nExt - 1) {
		if ((k and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
		val dt = dtArr[k + 1] - dtArr[k]
		if (dt <= 0.0 || dt > gapResetS) {
			dtArr[k] = -1.0
			exArr[k] = 0.0
		} else {
			val dtC = dt.coerceIn(1e-6, gapResetS)
			dtArr[k] = dtC
			exArr[k] = exp(-wn * dtC)
		}
	}
	return true
}

/** Fills odd-reflection left `[0..pad-1]` and right `[pad+m..pad+m+pad-1]` pads around `x[pad..pad+m-1]`. */
internal fun BackgroundReferenceEstimator.reflectionPadXInPlace(x: DoubleArray, pad: Int, m: Int) {
	val xFirst = x[pad]
	val twoPad = pad shl 1
	for (i in 0 until pad) {
		x[i] = 2.0 * xFirst - x[twoPad - i]
	}
	val rBase = pad + m
	val xLast = x[rBase - 1]
	for (i in 0 until pad) {
		x[rBase + i] = 2.0 * xLast - x[rBase - 2 - i]
	}
}

/**
 * Runs one zero-phase critically-damped (`zeta = 1.0`) forward + backward pass in-place on
 * `x[0..nExt-1]` using precomputed `dtArr[k]` (`a.filtTExt`) and `exArr[k]` (`a.filtFwd`).
 */
internal fun BackgroundReferenceEstimator.crit2PrecomputedFwdBwdInPlace(
	x: DoubleArray,
	dtArr: DoubleArray,
	exArr: DoubleArray,
	nExt: Int,
	wn: Double,
	wn2: Double,
	epoch: Long,
	paced: Boolean,
	startSeq: Long,
): Boolean {
	if (nExt <= 1) return true
	var y = x[0]
	var v = 0.0
	var prevRaw = y
	for (k in 0 until nExt - 1) {
		if ((k and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
		val curRaw = x[k + 1]
		val dtC = dtArr[k]
		if (dtC <= 0.0) {
			y = curRaw
			v = 0.0
			x[k + 1] = curRaw
			prevRaw = curRaw
			continue
		}
		val uk = 0.5 * (prevRaw + curRaw)
		val e0 = y - uk
		val ex = exArr[k]
		val wnDt = wn * dtC
		val cEe = ex * (1.0 + wnDt)
		val cEv = ex * dtC
		val cVe = ex * (-wn2 * dtC)
		val cVv = ex * (1.0 - wnDt)
		y = uk + cEe * e0 + cEv * v
		v = cVe * e0 + cVv * v
		x[k + 1] = y
		prevRaw = curRaw
	}
	y = x[nExt - 1]
	v = 0.0
	prevRaw = y
	for (k in (nExt - 2) downTo 0) {
		if ((k and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
		val curRaw = x[k]
		val dtC = dtArr[k]
		if (dtC <= 0.0) {
			y = curRaw
			v = 0.0
			x[k] = curRaw
			prevRaw = curRaw
			continue
		}
		val uk = 0.5 * (prevRaw + curRaw)
		val e0 = y - uk
		val ex = exArr[k]
		val wnDt = wn * dtC
		val cEe = ex * (1.0 + wnDt)
		val cEv = ex * dtC
		val cVe = ex * (-wn2 * dtC)
		val cVv = ex * (1.0 - wnDt)
		y = uk + cEe * e0 + cEv * v
		v = cVe * e0 + cVv * v
		x[k] = y
		prevRaw = curRaw
	}
	return true
}

/** Executes both zero-phase `Crit2` stages (`zpSVF4`) on `a.filtXExt[pad..pad+m-1]` using precomputed `(dtC, ex)`. */
internal fun BackgroundReferenceEstimator.runPrecomputedZpSvf4Subseg(
	a: Arena,
	pad: Int,
	m: Int,
	wn: Double,
	wn2: Double,
	epoch: Long,
	paced: Boolean,
	startSeq: Long,
): Boolean {
	val nExt = m + (pad shl 1)
	reflectionPadXInPlace(a.filtXExt, pad, m)
	if (!crit2PrecomputedFwdBwdInPlace(a.filtXExt, a.filtTExt, a.filtFwd, nExt, wn, wn2, epoch, paced, startSeq)) {
		return false
	}
	reflectionPadXInPlace(a.filtXExt, pad, m)
	return crit2PrecomputedFwdBwdInPlace(a.filtXExt, a.filtTExt, a.filtFwd, nExt, wn, wn2, epoch, paced, startSeq)
}

/**
 * Emits 2:1 decimated non-uniform central 2nd derivative (`d2`) for even 50 Hz indices inside
 * contiguous sub-segment `[subStart..subStart+m)` from filtered values in `a.filtXExt[pad..pad+m-1]`
 * directly into `dstBuf[(i / 2) * dstStride + dstChanOff]`, matching `centralD2NonUniform1Ch`
 * endpoint replication (`d2[st] = d2[st + 1]`, `d2[en - 1] = d2[en - 2]`).
 */
internal fun BackgroundReferenceEstimator.emitSubsegD2Decimated2(
	a: Arena,
	segSeq0: Long,
	subStart: Int,
	m: Int,
	pad: Int,
	usePrecomputedDt: Boolean,
	dstBuf: FloatArray,
	dstStride: Int,
	dstChanOff: Int,
	epoch: Long,
	paced: Boolean,
	startSeq: Long,
): Boolean {
	val subEnd = subStart + m
	val firstEven = (subStart + 1) and 1.inv()
	if (m < 3) {
		var i = firstEven
		while (i < subEnd) {
			dstBuf[(i ushr 1) * dstStride + dstChanOff] = 0f
			i += 2
		}
		return true
	}
	val x = a.filtXExt
	val dtArr = a.filtTExt
	var i = firstEven
	while (i < subEnd) {
		if ((i and 127) == 0 && checkAbort(paced, epoch, startSeq)) return false
		val ic = when (i) {
			subStart -> subStart + 1
			subEnd - 1 -> subEnd - 2
			else -> i
		}
		val loc = pad + (ic - subStart)
		val h1: Double
		val h2: Double
		if (usePrecomputedDt) {
			h1 = max(1e-4, dtArr[loc - 1])
			h2 = max(1e-4, dtArr[loc])
		} else {
			val tCur = a.ringTSec[ringIdx(segSeq0 + ic)]
			h1 = max(1e-4, tCur - a.ringTSec[ringIdx(segSeq0 + ic - 1)])
			h2 = max(1e-4, a.ringTSec[ringIdx(segSeq0 + ic + 1)] - tCur)
		}
		val y0 = x[loc]
		val d2 = 2.0 * ((x[loc + 1] - y0) / h2 - (y0 - x[loc - 1]) / h1) / (h1 + h2)
		dstBuf[(i ushr 1) * dstStride + dstChanOff] = d2.toFloat()
		i += 2
	}
	return true
}

/** Two zero-phase `Crit2` passes (`zpSVF4`, `fc = 4.2 Hz` default) in-place on `a.filtFwd[0..nSeg-1]`. */
internal fun BackgroundReferenceEstimator.zpSvf41ChPaced(
	a: Arena,
	segSeq0: Long,
	nSeg: Int,
	dtMed: Double,
	fcHz: Double,
	gapResetS: Double,
	epoch: Long,
	paced: Boolean,
	startSeq: Long,
): Boolean {
	val tau = 1.0 / (2.0 * PI * fcHz)
	if (nSeg < 4 || tau <= 1e-6) return true
	// Fast path for contiguous segments without gaps (99.9% of windows): copy input to filtXExt,
	// precompute (dtC, exp) once across all 4 sweeps in filtTExt/filtFwd, then copy result back.
	if (nSeg >= 8) {
		val t0Abs = a.ringTSec[ringIdx(segSeq0)]
		var prevT = 0.0
		var hasGap = false
		for (i in 1 until nSeg) {
			if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
			val curT = a.ringTSec[ringIdx(segSeq0 + i)] - t0Abs
			val dt = curT - prevT
			if (dt <= 0.0 || dt > gapResetS) {
				hasGap = true
				break
			}
			prevT = curT
		}
		if (!hasGap) {
			val pad = (3.0 * tau / max(dtMed, 1e-4)).roundToInt().coerceIn(4, min(BackgroundReferenceEstimator.MAX_PAD, nSeg - 1))
			val wn = 1.0 / tau
			val wn2 = wn * wn
			System.arraycopy(a.filtFwd, 0, a.filtXExt, pad, nSeg)
			if (!precomputeCrit2SubsegDtAndExp(a, segSeq0, 0, nSeg, pad, t0Abs, wn, gapResetS, epoch, paced, startSeq)) {
				return false
			}
			if (!runPrecomputedZpSvf4Subseg(a, pad, nSeg, wn, wn2, epoch, paced, startSeq)) {
				return false
			}
			System.arraycopy(a.filtXExt, pad, a.filtFwd, 0, nSeg)
			return true
		}
	}
	if (!zpFiltFilt1ChPaced(a, segSeq0, nSeg, dtMed, tau, 1.0, gapResetS, epoch, paced, startSeq)) return false
	return zpFiltFilt1ChPaced(a, segSeq0, nSeg, dtMed, tau, 1.0, gapResetS, epoch, paced, startSeq)
}

/**
 * Non-uniform 1st derivative of `a.filtFwd[0..nSeg-1]` written into `a.filtXExt[0..nSeg-1]`,
 * respecting `gapResetS = 0.15 s` (exact 1-to-1 with Python `_central_d1_1ch`).
 */
internal fun BackgroundReferenceEstimator.centralD1NonUniform1Ch(a: Arena, segSeq0: Long, nSeg: Int, gapResetS: Double) {
	if (nSeg < 2) {
		a.filtXExt.fill(0.0, 0, nSeg)
		return
	}
	var st = 0
	while (st < nSeg) {
		var en = st + 1
		var prevT = a.ringTSec[ringIdx(segSeq0 + st)]
		while (en < nSeg) {
			if (curSolvePaced && (en and 63) == 0 && checkAbortActive()) return
			val curT = a.ringTSec[ringIdx(segSeq0 + en)]
			val dt = curT - prevT
			if (dt <= 0.0 || dt > gapResetS) break
			prevT = curT
			en++
		}
		val m = en - st
		if (m < 2) {
			a.filtXExt.fill(0.0, st, en)
		} else if (m == 2) {
			val dt = max(1e-4, a.ringTSec[ringIdx(segSeq0 + st + 1)] - a.ringTSec[ringIdx(segSeq0 + st)])
			val v = (a.filtFwd[st + 1] - a.filtFwd[st]) / dt
			a.filtXExt[st] = v
			a.filtXExt[st + 1] = v
		} else {
			for (k in (st + 1) until (en - 1)) {
				if (curSolvePaced && (k and 63) == 0 && checkAbortActive()) return
				val h = max(1e-4, a.ringTSec[ringIdx(segSeq0 + k + 1)] - a.ringTSec[ringIdx(segSeq0 + k - 1)])
				a.filtXExt[k] = (a.filtFwd[k + 1] - a.filtFwd[k - 1]) / h
			}
			val dt0 = max(1e-4, a.ringTSec[ringIdx(segSeq0 + st + 1)] - a.ringTSec[ringIdx(segSeq0 + st)])
			a.filtXExt[st] = (a.filtFwd[st + 1] - a.filtFwd[st]) / dt0
			val dt1 = max(1e-4, a.ringTSec[ringIdx(segSeq0 + en - 1)] - a.ringTSec[ringIdx(segSeq0 + en - 2)])
			a.filtXExt[en - 1] = (a.filtFwd[en - 1] - a.filtFwd[en - 2]) / dt1
		}
		st = en
	}
}

/**
 * Non-uniform 3-point central 2nd derivative of `a.filtFwd[0..nSeg-1]` written into `a.filtXExt[0..nSeg-1]`,
 * respecting `gapResetS = 0.15 s` with endpoint replication matching `forensic_reconstruct.py`.
 */
internal fun BackgroundReferenceEstimator.centralD2NonUniform1Ch(a: Arena, segSeq0: Long, nSeg: Int, gapResetS: Double) {
	if (nSeg < 3) {
		a.filtXExt.fill(0.0, 0, nSeg)
		return
	}
	var st = 0
	while (st < nSeg) {
		var en = st + 1
		var prevT = a.ringTSec[ringIdx(segSeq0 + st)]
		while (en < nSeg) {
			if (curSolvePaced && (en and 63) == 0 && checkAbortActive()) return
			val curT = a.ringTSec[ringIdx(segSeq0 + en)]
			val dt = curT - prevT
			if (dt <= 0.0 || dt > gapResetS) break
			prevT = curT
			en++
		}
		val m = en - st
		if (m < 3) {
			a.filtXExt.fill(0.0, st, en)
		} else {
			for (i in (st + 1) until (en - 1)) {
				if (curSolvePaced && (i and 63) == 0 && checkAbortActive()) return
				val tCur = a.ringTSec[ringIdx(segSeq0 + i)]
				val h1 = max(1e-4, tCur - a.ringTSec[ringIdx(segSeq0 + i - 1)])
				val h2 = max(1e-4, a.ringTSec[ringIdx(segSeq0 + i + 1)] - tCur)
				val y0 = a.filtFwd[i]
				a.filtXExt[i] = 2.0 * ((a.filtFwd[i + 1] - y0) / h2 - (y0 - a.filtFwd[i - 1]) / h1) / (h1 + h2)
			}
			a.filtXExt[st] = a.filtXExt[st + 1]
			a.filtXExt[en - 1] = a.filtXExt[en - 2]
		}
		st = en
	}
}

/**
 * Streams one tracker (`slot in 0..8`) from the 50 Hz SPSC ring through 4.2 Hz `zpSVF4` + `d2`,
 * downsampling 2:1 into 25 Hz cache `dstBuf` (`12 floats/sample`: `a_f[3] + k_f[9]`).
 * Loops by contiguous gap sub-segment first so `(dtC, exp(-wn * dtC))` is precomputed ONCE
 * across all 12 channels (48x fewer `exp()` calls, zero array reversals, `0 B` Arena growth).
 */
internal fun BackgroundReferenceEstimator.streamTrackerToCache(
	a: Arena,
	segSeq0: Long,
	nSeg: Int,
	dtMed: Double,
	slot: Int,
	dstBuf: FloatArray,
	epoch: Long,
	paced: Boolean,
	startSeq: Long,
): Boolean {
	if (nSeg <= 0) return true
	val tau = 1.0 / (2.0 * PI * BackgroundReferenceEstimator.SVF4_FC_HZ)
	val wn = 1.0 / tau
	val wn2 = wn * wn
	val t0Abs = a.ringTSec[ringIdx(segSeq0)]
	val accSlotOff = slot * 3
	val qSlotOff = slot * 3

	var subStart = 0
	while (subStart < nSeg) {
		if (checkAbort(paced, epoch, startSeq)) return false
		var subEnd = subStart + 1
		var prevT = a.ringTSec[ringIdx(segSeq0 + subStart)] - t0Abs
		while (subEnd < nSeg) {
			if ((subEnd and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
			val curT = a.ringTSec[ringIdx(segSeq0 + subEnd)] - t0Abs
			val dt = curT - prevT
			if (dt <= 0.0 || dt > BackgroundReferenceEstimator.GAP_RESET_S) break
			prevT = curT
			subEnd++
		}
		val m = subEnd - subStart
		val doFilter = (nSeg >= 4 && m >= 8)
		val pad = if (doFilter) {
			(3.0 * tau / max(dtMed, 1e-4)).roundToInt().coerceIn(4, min(BackgroundReferenceEstimator.MAX_PAD, m - 1))
		} else {
			0
		}
		if (doFilter) {
			if (!precomputeCrit2SubsegDtAndExp(
					a, segSeq0, subStart, m, pad, t0Abs, wn, BackgroundReferenceEstimator.GAP_RESET_S, epoch, paced, startSeq,
				)
			) {
				return false
			}
		}
		val firstEven = (subStart + 1) and 1.inv()

		// 3 world accel channels -> zpSVF4(4.2 Hz) -> 2:1 decimated dstBuf[j*12 + 0..2]
		for (c in 0 until 3) {
			for (i in 0 until m) {
				if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				a.filtXExt[pad + i] = a.ringImuAcc[ringIdx(segSeq0 + subStart + i) * 27 + accSlotOff + c].toDouble()
			}
			if (doFilter && !runPrecomputedZpSvf4Subseg(a, pad, m, wn, wn2, epoch, paced, startSeq)) {
				return false
			}
			var ie = firstEven
			while (ie < subEnd) {
				if ((ie and 127) == 0 && checkAbort(paced, epoch, startSeq)) return false
				dstBuf[(ie ushr 1) * 12 + c] = a.filtXExt[pad + (ie - subStart)].toFloat()
				ie += 2
			}
		}

		// 9 rotation matrix entries -> zpSVF4(4.2 Hz) -> inline 2:1 d2 -> dstBuf[j*12 + 3..11]
		for (elem in 0 until 9) {
			for (i in 0 until m) {
				if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				a.filtXExt[pad + i] = unpackQuat3MatElem(a.ringImuQ3, ringIdx(segSeq0 + subStart + i) * 27 + qSlotOff, elem)
			}
			if (doFilter && !runPrecomputedZpSvf4Subseg(a, pad, m, wn, wn2, epoch, paced, startSeq)) {
				return false
			}
			if (!emitSubsegD2Decimated2(
					a, segSeq0, subStart, m, pad, doFilter, dstBuf, 12, 3 + elem, epoch, paced, startSeq,
				)
			) {
				return false
			}
		}
		subStart = subEnd
	}
	return true
}

/** Streams cervical neck pivot `p_nk` through 4.2 Hz `zpSVF4` + inline 2:1 `d2` -> 25 Hz `a.hmdAhf[j*3 + 0..2]`. */
internal fun BackgroundReferenceEstimator.streamHmdToCache(
	a: Arena,
	segSeq0: Long,
	nSeg: Int,
	dtMed: Double,
	epoch: Long,
	paced: Boolean,
	startSeq: Long,
): Boolean {
	if (nSeg <= 0) return true
	val tau = 1.0 / (2.0 * PI * BackgroundReferenceEstimator.SVF4_FC_HZ)
	val wn = 1.0 / tau
	val wn2 = wn * wn
	val t0Abs = a.ringTSec[ringIdx(segSeq0)]
	val hs = headShiftM
	val nl = neckLengthM

	var subStart = 0
	while (subStart < nSeg) {
		if (checkAbort(paced, epoch, startSeq)) return false
		var subEnd = subStart + 1
		var prevT = a.ringTSec[ringIdx(segSeq0 + subStart)] - t0Abs
		while (subEnd < nSeg) {
			if ((subEnd and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
			val curT = a.ringTSec[ringIdx(segSeq0 + subEnd)] - t0Abs
			val dt = curT - prevT
			if (dt <= 0.0 || dt > BackgroundReferenceEstimator.GAP_RESET_S) break
			prevT = curT
			subEnd++
		}
		val m = subEnd - subStart
		val doFilter = (nSeg >= 4 && m >= 8)
		val pad = if (doFilter) {
			(3.0 * tau / max(dtMed, 1e-4)).roundToInt().coerceIn(4, min(BackgroundReferenceEstimator.MAX_PAD, m - 1))
		} else {
			0
		}
		if (doFilter) {
			if (!precomputeCrit2SubsegDtAndExp(
					a, segSeq0, subStart, m, pad, t0Abs, wn, BackgroundReferenceEstimator.GAP_RESET_S, epoch, paced, startSeq,
				)
			) {
				return false
			}
		}
		for (axis in 0 until 3) {
			val rCol2 = axis * 3 + 2
			val rCol1 = axis * 3 + 1
			for (i in 0 until m) {
				if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				val rIdx = ringIdx(segSeq0 + subStart + i)
				val ph = a.ringHmdPos[rIdx * 3 + axis].toDouble()
				val r2 = unpackQuat3MatElem(a.ringHmdQ3, rIdx * 3, rCol2)
				val r1 = unpackQuat3MatElem(a.ringHmdQ3, rIdx * 3, rCol1)
				a.filtXExt[pad + i] = ph + hs * r2 - nl * r1
			}
			if (doFilter && !runPrecomputedZpSvf4Subseg(a, pad, m, wn, wn2, epoch, paced, startSeq)) {
				return false
			}
			if (!emitSubsegD2Decimated2(
					a, segSeq0, subStart, m, pad, doFilter, a.hmdAhf, 3, axis, epoch, paced, startSeq,
				)
			) {
				return false
			}
		}
		subStart = subEnd
	}
	return true
}

/**
 * Streams `[0.25, 0.90] Hz` CoM bandpass (`ah_com[3]` -> `trkBufB[0..22500)`,
 * `ach_com[3]` = `a_com_ch + k_com_ch * uCh` -> `trkBufB[22500..45000)`) and 3 Hz `w_hmd_f`
 * (`trkBufB[45000..52500)`) without allocating any extra arrays.
 */
internal fun BackgroundReferenceEstimator.streamComAndWhmdToBufB(
	a: Arena,
	segSeq0: Long,
	nSeg: Int,
	dtMed: Double,
	uCh3: DoubleArray,
	epoch: Long,
	paced: Boolean,
	startSeq: Long,
): Boolean {
	val nCache = (nSeg + 1) ushr 1
	val tau09 = 1.0 / (2.0 * PI * 0.90)
	val tau025 = 1.0 / (2.0 * PI * 0.25)
	val hs = headShiftM
	val nl = neckLengthM

	// Zero ach_com accumulator region
	a.trkBufB.fill(0f, BackgroundReferenceEstimator.COM_ACH_OFF, BackgroundReferenceEstimator.COM_ACH_OFF + nCache * 3)
	if (nSeg <= 0) return true

	// 1. ah_com[0..2] from p_nk -> zpSVF4(4.2) -> v_neck_xz (d1) + (LP0.90 - LP0.25) -> d2
	for (axis in 0 until 3) {
		val rCol2 = axis * 3 + 2
		val rCol1 = axis * 3 + 1
		for (i in 0 until nSeg) {
			if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
			val rIdx = ringIdx(segSeq0 + i)
			a.filtFwd[i] = a.ringHmdPos[rIdx * 3 + axis].toDouble() +
				hs *
				unpackQuat3MatElem(a.ringHmdQ3, rIdx * 3, rCol2) -
				nl *
				unpackQuat3MatElem(a.ringHmdQ3, rIdx * 3, rCol1)
		}
		if (!zpSvf41ChPaced(a, segSeq0, nSeg, dtMed, BackgroundReferenceEstimator.SVF4_FC_HZ, BackgroundReferenceEstimator.GAP_RESET_S, epoch, paced, startSeq)) return false
		if (axis == 0) {
			centralD1NonUniform1Ch(a, segSeq0, nSeg, BackgroundReferenceEstimator.GAP_RESET_S)
			for (j in 0 until nCache) {
				if ((j and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				a.trkBufB[BackgroundReferenceEstimator.COM_VNECK_OFF + j] = a.filtXExt[j shl 1].toFloat()
			}
		} else if (axis == 2) {
			centralD1NonUniform1Ch(a, segSeq0, nSeg, BackgroundReferenceEstimator.GAP_RESET_S)
			for (j in 0 until nCache) {
				if ((j and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				a.trkBufB[BackgroundReferenceEstimator.COM_VNECK_OFF + j] =
					hypot(a.trkBufB[BackgroundReferenceEstimator.COM_VNECK_OFF + j].toDouble(), a.filtXExt[j shl 1]).toFloat()
			}
		}
		if (!bandpass09Minus025InPlace(a, segSeq0, nSeg, dtMed, tau09, tau025, epoch, paced, startSeq)) return false
		centralD2NonUniform1Ch(a, segSeq0, nSeg, BackgroundReferenceEstimator.GAP_RESET_S)
		for (j in 0 until nCache) {
			if ((j and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
			a.trkBufB[j * 3 + axis] = a.filtXExt[j shl 1].toFloat()
		}
	}

	// 2. a_com_ch[0..2] from a_w[CHEST=2] -> (LP0.90 - LP0.25) -> add into ach_com
	val chAccOff = 2 * 3
	for (axis in 0 until 3) {
		for (i in 0 until nSeg) {
			if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
			a.filtFwd[i] = a.ringImuAcc[ringIdx(segSeq0 + i) * 27 + chAccOff + axis].toDouble()
		}
		if (!bandpass09Minus025InPlace(a, segSeq0, nSeg, dtMed, tau09, tau025, epoch, paced, startSeq)) return false
		for (j in 0 until nCache) {
			if ((j and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
			a.trkBufB[BackgroundReferenceEstimator.COM_ACH_OFF + j * 3 + axis] += a.filtFwd[j shl 1].toFloat()
		}
	}

	// 3. k_com_ch[r,c] * uCh[c] -> (LP0.90 - LP0.25) -> d2 -> add into ach_com[r]
	val chQOff = 2 * 3
	for (r in 0 until 3) {
		for (c in 0 until 3) {
			val uc = uCh3[c]
			if (abs(uc) < 1e-9) continue
			val elem = r * 3 + c
			for (i in 0 until nSeg) {
				if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				a.filtFwd[i] = unpackQuat3MatElem(a.ringImuQ3, ringIdx(segSeq0 + i) * 27 + chQOff, elem)
			}
			if (!bandpass09Minus025InPlace(a, segSeq0, nSeg, dtMed, tau09, tau025, epoch, paced, startSeq)) return false
			centralD2NonUniform1Ch(a, segSeq0, nSeg, BackgroundReferenceEstimator.GAP_RESET_S)
			for (j in 0 until nCache) {
				if ((j and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				a.trkBufB[BackgroundReferenceEstimator.COM_ACH_OFF + j * 3 + r] += (a.filtXExt[j shl 1] * uc).toFloat()
			}
		}
	}

	// 4. w_hmd_f (3.0 Hz ZP Butterworth of HMD angular speed deg/s) -> trkBufB[COM_WHMD_OFF..]
	a.filtFwd[0] = 0.0
	for (i in 1 until nSeg) {
		if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
		val rCur = ringIdx(segSeq0 + i)
		val rPrv = ringIdx(segSeq0 + i - 1)
		val dt = (a.ringTSec[rCur] - a.ringTSec[rPrv]).coerceIn(1e-4, 0.25)
		val dq = quatAngleDegFromUnit3(a.ringHmdQ3, rCur * 3, rPrv * 3)
		a.filtFwd[i] = dq / dt
	}
	if (!zpFiltFilt1ChPaced(a, segSeq0, nSeg, dtMed, 1.0 / (2.0 * PI * 3.0), BackgroundReferenceEstimator.Z_BUTTER, BackgroundReferenceEstimator.GAP_RESET_S, epoch, paced, startSeq)) {
		return false
	}
	for (j in 0 until nCache) {
		if ((j and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
		a.trkBufB[BackgroundReferenceEstimator.COM_WHMD_OFF + j] = a.filtFwd[j shl 1].toFloat()
	}

	// 5. w_ch_f (3.0 Hz ZP Butterworth of CHEST angular speed deg/s) -> trkBufB[COM_WCH_OFF..]
	a.filtFwd[0] = 0.0
	for (i in 1 until nSeg) {
		if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
		val rCur = ringIdx(segSeq0 + i)
		val rPrv = ringIdx(segSeq0 + i - 1)
		val dt = (a.ringTSec[rCur] - a.ringTSec[rPrv]).coerceIn(1e-4, 0.25)
		val dq = quatAngleDegFromUnit3(a.ringImuQ3, rCur * 27 + chQOff, rPrv * 27 + chQOff)
		a.filtFwd[i] = dq / dt
	}
	if (!zpFiltFilt1ChPaced(a, segSeq0, nSeg, dtMed, 1.0 / (2.0 * PI * 3.0), BackgroundReferenceEstimator.Z_BUTTER, BackgroundReferenceEstimator.GAP_RESET_S, epoch, paced, startSeq)) {
		return false
	}
	for (j in 0 until nCache) {
		if ((j and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
		a.trkBufB[BackgroundReferenceEstimator.COM_WCH_OFF + j] = a.filtFwd[j shl 1].toFloat()
	}

	// 6. gaze = wrapRad(hmdYaw - chestYaw) -> trkBufB[COM_GAZE_OFF..] (reusing dead vec9A/vec9B)
	for (j in 0 until nCache) {
		if ((j and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
		val rIdx = ringIdx(segSeq0 + (j shl 1))
		unpackQuat3ToMat3(a.ringHmdQ3, rIdx * 3, a.vec9A, 0)
		unpackQuat3ToMat3(a.ringImuQ3, rIdx * 27 + chQOff, a.vec9B, 0)
		a.trkBufB[BackgroundReferenceEstimator.COM_GAZE_OFF + j] =
			IkMath.wrapRad(IkMath.hmdYawRadFromMat3(a.vec9A, 0) - IkMath.hmdYawRadFromMat3(a.vec9B, 0)).toFloat()
	}
	return true
}

/** Replaces `a.filtFwd[0..nSeg-1]` with `LP(0.90 Hz) - LP(0.25 Hz)` using zero extra heap. */
internal fun BackgroundReferenceEstimator.bandpass09Minus025InPlace(
	a: Arena,
	segSeq0: Long,
	nSeg: Int,
	dtMed: Double,
	tau09: Double,
	tau025: Double,
	epoch: Long,
	paced: Boolean,
	startSeq: Long,
): Boolean {
	for (i in 0 until nSeg) {
		if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
		a.trkBufB[BackgroundReferenceEstimator.COM_SPARE_OFF + i] = a.filtFwd[i].toFloat()
	}
	if (!zpFiltFilt1ChPaced(a, segSeq0, nSeg, dtMed, tau09, BackgroundReferenceEstimator.Z_BUTTER, BackgroundReferenceEstimator.GAP_RESET_S, epoch, paced, startSeq)) return false
	// Swap lp09 into COM_SPARE_OFF and restore raw into filtFwd
	for (i in 0 until nSeg) {
		if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
		val raw = a.trkBufB[BackgroundReferenceEstimator.COM_SPARE_OFF + i].toDouble()
		a.trkBufB[BackgroundReferenceEstimator.COM_SPARE_OFF + i] = a.filtFwd[i].toFloat()
		a.filtFwd[i] = raw
	}
	if (!zpFiltFilt1ChPaced(a, segSeq0, nSeg, dtMed, tau025, BackgroundReferenceEstimator.Z_BUTTER, BackgroundReferenceEstimator.GAP_RESET_S, epoch, paced, startSeq)) return false
	for (i in 0 until nSeg) {
		if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
		a.filtFwd[i] = a.trkBufB[BackgroundReferenceEstimator.COM_SPARE_OFF + i].toDouble() - a.filtFwd[i]
	}
	return true
}

/**
 * Zero-allocation 6x6 Cauchy-4 IRLS strap lever-arm solver on 25 Hz cached edge `(trkBufA=p, trkBufB=c)`.
 * Optionally applies continuous yaw pre-alignment from `thGridRad` (Pass 1) and fuses `gPrior / rhsPrior`.
 */
internal fun BackgroundReferenceEstimator.solveEdgeStrapFromCache(
	a: Arena,
	edgeIdx: Int,
	segOff: Int,
	segSeq0: Long,
	nSeg: Int,
	nCache: Int,
	useAlign: Boolean,
	mOff: Int,
	mLen: Int,
	usePrior: Boolean,
	outU6: DoubleArray,
	outUOff: Int,
	outG36: DoubleArray?,
	outGOff: Int,
	outRhs6: DoubleArray?,
	outRhsOff: Int,
	useFrozenAnchor: Boolean = false,
): Double {
	val uPrOff = edgeIdx * 6
	val gPrOff = edgeIdx * 36
	val p = BackgroundReferenceEstimator.EDGE_PARENT[edgeIdx]
	val c = BackgroundReferenceEstimator.EDGE_CHILD[edgeIdx]

	// Count upright-active 25 Hz samples
	var nAct = 0
	for (j in 0 until nCache) {
		if ((j and 63) == 0 && checkAbortActive()) return -1.0
		val fl = a.segFlags[segOff + (j shl 1)].toInt()
		if ((fl and BackgroundReferenceEstimator.SFLAG_UPRIGHT_ACT) != 0) nAct++
	}
	var uAnc = uNom
	var lamE = BackgroundReferenceEstimator.STRAP_LAM
	if (useFrozenAnchor &&
		BackgroundReferenceEstimator.cyclicJacobi6x6Eigenvalues(a.gRun, gPrOff, a.vec6C, a.mat6C) < BackgroundReferenceEstimator.GREEN_MIN_EIG_BG
	) {
		uAnc = snapFrozenOnlineU
		lamE = BackgroundReferenceEstimator.STRAP_WARM_LAM
	}
	if (nAct < 12) {
		if (usePrior) {
			for (i in 0 until 36) a.mat6A[i] = a.gRun[gPrOff + i]
			for (i in 0 until 6) {
				a.mat6A[i * 6 + i] += lamE
				a.vec6A[i] = a.rhsRun[uPrOff + i] + lamE * uAnc[uPrOff + i]
			}
			if (IkMath.solveSpdCholeskyInPlace(6, a.mat6A, a.vec6A, a.vec6B, a.mat6B)) {
				clampEdgeAnatomical(edgeIdx, a.vec6B)
				System.arraycopy(a.vec6B, 0, outU6, outUOff, 6)
			} else {
				System.arraycopy(uAnc, uPrOff, outU6, outUOff, 6)
			}
			return BackgroundReferenceEstimator.cyclicJacobi6x6Eigenvalues(a.gRun, gPrOff, a.vec6C, a.mat6C)
		} else {
			System.arraycopy(uAnc, uPrOff, outU6, outUOff, 6)
			return 0.0
		}
	}

	// Initialize u from active ridge anchor (uNom or current-epoch frozen online strap)
	for (i in 0 until 6) a.vec6B[i] = uAnc[uPrOff + i]
	val t0Abs = a.ringTSec[ringIdx(segSeq0)]

	for (it in 0 until BackgroundReferenceEstimator.STRAP_N_IRLS) {
		a.mat6A.fill(0.0)
		a.vec6A.fill(0.0)
		for (j in 0 until nCache) {
			if ((j and 31) == 0 && checkAbortActiveNow()) return -1.0
			val i50 = j shl 1
			val fl = a.segFlags[segOff + i50].toInt()
			if ((fl and BackgroundReferenceEstimator.SFLAG_UPRIGHT_ACT) == 0) continue
			val dtEff = cacheStepDt(a, segSeq0, nSeg, j)
			val bOff = j * 12

			var apx = a.trkBufA[bOff + 0].toDouble()
			var apy = a.trkBufA[bOff + 1].toDouble()
			var apz = a.trkBufA[bOff + 2].toDouble()
			var acx = a.trkBufB[bOff + 0].toDouble()
			var acy = a.trkBufB[bOff + 1].toDouble()
			var acz = a.trkBufB[bOff + 2].toDouble()

			var cp = 1.0
			var sp = 0.0
			var cc = 1.0
			var sc = 0.0
			if (useAlign) {
				val tRel = a.ringTSec[ringIdx(segSeq0 + i50)] - t0Abs
				val thP = interpGridYawRad(a, mOff, mLen, tRel, p)
				val thC = interpGridYawRad(a, mOff, mLen, tRel, c)
				cp = cos(thP)
				sp = sin(thP)
				cc = cos(thC)
				sc = sin(thC)
				val napx = cp * apx + sp * apz
				val napz = -sp * apx + cp * apz
				apx = napx
				apz = napz
				val nacx = cc * acx + sc * acz
				val nacz = -sc * acx + cc * acz
				acx = nacx
				acz = nacz
			}
			val yx = acx - apx
			val yy = acy - apy
			val yz = acz - apz

			// Build 3x6 row A = [R_y(thP) K_p, -R_y(thC) K_c] directly in scalars
			val kp00 = a.trkBufA[bOff + 3].toDouble()
			val kp01 = a.trkBufA[bOff + 4].toDouble()
			val kp02 = a.trkBufA[bOff + 5].toDouble()
			val kp10 = a.trkBufA[bOff + 6].toDouble()
			val kp11 = a.trkBufA[bOff + 7].toDouble()
			val kp12 = a.trkBufA[bOff + 8].toDouble()
			val kp20 = a.trkBufA[bOff + 9].toDouble()
			val kp21 = a.trkBufA[bOff + 10].toDouble()
			val kp22 = a.trkBufA[bOff + 11].toDouble()
			val kc00 = a.trkBufB[bOff + 3].toDouble()
			val kc01 = a.trkBufB[bOff + 4].toDouble()
			val kc02 = a.trkBufB[bOff + 5].toDouble()
			val kc10 = a.trkBufB[bOff + 6].toDouble()
			val kc11 = a.trkBufB[bOff + 7].toDouble()
			val kc12 = a.trkBufB[bOff + 8].toDouble()
			val kc20 = a.trkBufB[bOff + 9].toDouble()
			val kc21 = a.trkBufB[bOff + 10].toDouble()
			val kc22 = a.trkBufB[bOff + 11].toDouble()

			// Rotational excitation (kFrob) gate matching OnlineTrackerPositionEstimator (zero-sqrt fast path)
			val kpFrobSq = kp00 * kp00 + kp01 * kp01 + kp02 * kp02 + kp10 * kp10 + kp11 * kp11 + kp12 * kp12 + kp20 * kp20 + kp21 * kp21 + kp22 * kp22
			val kcFrobSq = kc00 * kc00 + kc01 * kc01 + kc02 * kc02 + kc10 * kc10 + kc11 * kc11 + kc12 * kc12 + kc20 * kc20 + kc21 * kc21 + kc22 * kc22
			val kMaxSq = max(kpFrobSq, kcFrobSq)
			val kRamp = if (edgeIdx == 6 || edgeIdx == 7) {
				if (kMaxSq < 16.0) continue
				1.0
			} else {
				if (kMaxSq < 1.44) continue
				if (kMaxSq >= 7.84) {
					1.0
				} else {
					(sqrt(kMaxSq) - OnlineTrackerPositionEstimator.TORSO_K_FROB_MIN) /
						(OnlineTrackerPositionEstimator.TORSO_K_FROB_FULL - OnlineTrackerPositionEstimator.TORSO_K_FROB_MIN)
				}
			}

			val a00 = cp * kp00 + sp * kp20
			val a01 = cp * kp01 + sp * kp21
			val a02 = cp * kp02 + sp * kp22
			val a03 = -(cc * kc00 + sc * kc20)
			val a04 = -(cc * kc01 + sc * kc21)
			val a05 = -(cc * kc02 + sc * kc22)
			val a10 = kp10
			val a11 = kp11
			val a12 = kp12
			val a13 = -kc10
			val a14 = -kc11
			val a15 = -kc12
			val a20 = -sp * kp00 + cp * kp20
			val a21 = -sp * kp01 + cp * kp21
			val a22 = -sp * kp02 + cp * kp22
			val a23 = -(-sc * kc00 + cc * kc20)
			val a24 = -(-sc * kc01 + cc * kc21)
			val a25 = -(-sc * kc02 + cc * kc22)

			val u0 = a.vec6B[0]
			val u1 = a.vec6B[1]
			val u2 = a.vec6B[2]
			val u3 = a.vec6B[3]
			val u4 = a.vec6B[4]
			val u5 = a.vec6B[5]
			val rx = yx - (a00 * u0 + a01 * u1 + a02 * u2 + a03 * u3 + a04 * u4 + a05 * u5)
			val ry = yy - (a10 * u0 + a11 * u1 + a12 * u2 + a13 * u3 + a14 * u4 + a15 * u5)
			val rz = yz - (a20 * u0 + a21 * u1 + a22 * u2 + a23 * u3 + a24 * u4 + a25 * u5)
			val rSq = rx * rx + ry * ry + rz * rz
			val dSc = 0.25 + 0.25 * sqrt(yx * yx + yy * yy + yz * yz)
			val rat = rSq / (dSc * dSc)
			val wt = (dtEff * kRamp) / (1.0 + rat * rat)

			a.vec6C[0] = a00
			a.vec6C[1] = a01
			a.vec6C[2] = a02
			a.vec6C[3] = a03
			a.vec6C[4] = a04
			a.vec6C[5] = a05
			accumulateRank1(a.mat6A, a.vec6A, a.vec6C, yx, wt)
			a.vec6C[0] = a10
			a.vec6C[1] = a11
			a.vec6C[2] = a12
			a.vec6C[3] = a13
			a.vec6C[4] = a14
			a.vec6C[5] = a15
			accumulateRank1(a.mat6A, a.vec6A, a.vec6C, yy, wt)
			a.vec6C[0] = a20
			a.vec6C[1] = a21
			a.vec6C[2] = a22
			a.vec6C[3] = a23
			a.vec6C[4] = a24
			a.vec6C[5] = a25
			accumulateRank1(a.mat6A, a.vec6A, a.vec6C, yz, wt)
		}

		// Accumulate final iteration pure-window (G_data, rhs_data) before adding prior + ridge
		val isFinalIter = (it == BackgroundReferenceEstimator.STRAP_N_IRLS - 1)
		if (isFinalIter) {
			if (outG36 != null) {
				for (i in 0 until 36) outG36[outGOff + i] += a.mat6A[i]
			}
			if (outRhs6 != null) {
				for (i in 0 until 6) outRhs6[outRhsOff + i] += a.vec6A[i]
			}
		}
		for (i in 0 until 36) {
			a.mat6C[i] = a.mat6A[i] + if (usePrior) a.gRun[gPrOff + i] else 0.0
		}
		System.arraycopy(a.mat6C, 0, a.mat6D, 0, 36)
		for (i in 0 until 6) {
			a.mat6C[i * 6 + i] += lamE
			a.vec6D[i] = a.vec6A[i] + (if (usePrior) a.rhsRun[uPrOff + i] else 0.0) + lamE * uAnc[uPrOff + i]
		}
		if (isFinalIter) {
			if (outG36 != null) {
				for (i in 0 until 36) a.gRun[gPrOff + i] += a.mat6A[i]
			}
			if (outRhs6 != null) {
				for (i in 0 until 6) a.rhsRun[uPrOff + i] += a.vec6A[i]
			}
		}
		if (!IkMath.solveSpdCholeskyInPlace(6, a.mat6C, a.vec6D, a.vec6B, a.mat6B)) {
			System.arraycopy(uAnc, uPrOff, a.vec6B, 0, 6)
			break
		}
	}

	clampEdgeAnatomical(edgeIdx, a.vec6B)
	System.arraycopy(a.vec6B, 0, outU6, outUOff, 6)
	return BackgroundReferenceEstimator.cyclicJacobi6x6Eigenvalues(a.mat6D, 0, a.vec6C, a.mat6B)
}

/** Accumulates strictly exiting-slice Cauchy-4 `(G_exit, rhs_exit)` (zero overlap double-counting). */
internal fun BackgroundReferenceEstimator.accumulateExitingEdgeGram(
	a: Arena,
	edgeIdx: Int,
	segOff: Int,
	segSeq0: Long,
	nSeg: Int,
	nCache: Int,
	mOff: Int,
	mLen: Int,
	uFullOff: Int,
): Int {
	val p = BackgroundReferenceEstimator.EDGE_PARENT[edgeIdx]
	val c = BackgroundReferenceEstimator.EDGE_CHILD[edgeIdx]
	val gOff = edgeIdx * 36
	val rOff = edgeIdx * 6
	val u0 = a.uPass1[uFullOff + 0]
	val u1 = a.uPass1[uFullOff + 1]
	val u2 = a.uPass1[uFullOff + 2]
	val u3 = a.uPass1[uFullOff + 3]
	val u4 = a.uPass1[uFullOff + 4]
	val u5 = a.uPass1[uFullOff + 5]
	val t0Abs = a.ringTSec[ringIdx(segSeq0)]
	var count = 0
	a.mat6A.fill(0.0)
	a.vec6A.fill(0.0)
	for (j in 0 until nCache) {
		if ((j and 31) == 0 && checkAbortActiveNow()) return -1
		val i50 = j shl 1
		val fl = a.segFlags[segOff + i50].toInt()
		if ((fl and BackgroundReferenceEstimator.SFLAG_UPRIGHT_ACT) == 0 || (fl and BackgroundReferenceEstimator.SFLAG_EXIT_SLICE) == 0) continue
		val dtEff = cacheStepDt(a, segSeq0, nSeg, j)
		val bOff = j * 12
		val tRel = a.ringTSec[ringIdx(segSeq0 + i50)] - t0Abs
		val thP = interpGridYawRad(a, mOff, mLen, tRel, p)
		val thC = interpGridYawRad(a, mOff, mLen, tRel, c)
		val cp = cos(thP)
		val sp = sin(thP)
		val cc = cos(thC)
		val sc = sin(thC)

		val apx0 = a.trkBufA[bOff + 0].toDouble()
		val apy = a.trkBufA[bOff + 1].toDouble()
		val apz0 = a.trkBufA[bOff + 2].toDouble()
		val acx0 = a.trkBufB[bOff + 0].toDouble()
		val acy = a.trkBufB[bOff + 1].toDouble()
		val acz0 = a.trkBufB[bOff + 2].toDouble()
		val yx = (cc * acx0 + sc * acz0) - (cp * apx0 + sp * apz0)
		val yy = acy - apy
		val yz = (-sc * acx0 + cc * acz0) - (-sp * apx0 + cp * apz0)

		val kp00 = a.trkBufA[bOff + 3].toDouble()
		val kp01 = a.trkBufA[bOff + 4].toDouble()
		val kp02 = a.trkBufA[bOff + 5].toDouble()
		val kp10 = a.trkBufA[bOff + 6].toDouble()
		val kp11 = a.trkBufA[bOff + 7].toDouble()
		val kp12 = a.trkBufA[bOff + 8].toDouble()
		val kp20 = a.trkBufA[bOff + 9].toDouble()
		val kp21 = a.trkBufA[bOff + 10].toDouble()
		val kp22 = a.trkBufA[bOff + 11].toDouble()
		val kc00 = a.trkBufB[bOff + 3].toDouble()
		val kc01 = a.trkBufB[bOff + 4].toDouble()
		val kc02 = a.trkBufB[bOff + 5].toDouble()
		val kc10 = a.trkBufB[bOff + 6].toDouble()
		val kc11 = a.trkBufB[bOff + 7].toDouble()
		val kc12 = a.trkBufB[bOff + 8].toDouble()
		val kc20 = a.trkBufB[bOff + 9].toDouble()
		val kc21 = a.trkBufB[bOff + 10].toDouble()
		val kc22 = a.trkBufB[bOff + 11].toDouble()

		// Rotational excitation (kFrob) gate matching solveEdgeStrapFromCache (zero-sqrt fast path)
		val kpFrobSq = kp00 * kp00 + kp01 * kp01 + kp02 * kp02 + kp10 * kp10 + kp11 * kp11 + kp12 * kp12 + kp20 * kp20 + kp21 * kp21 + kp22 * kp22
		val kcFrobSq = kc00 * kc00 + kc01 * kc01 + kc02 * kc02 + kc10 * kc10 + kc11 * kc11 + kc12 * kc12 + kc20 * kc20 + kc21 * kc21 + kc22 * kc22
		val kMaxSq = max(kpFrobSq, kcFrobSq)
		val kRamp = if (edgeIdx == 6 || edgeIdx == 7) {
			if (kMaxSq < 16.0) continue
			1.0
		} else {
			if (kMaxSq < 1.44) continue
			if (kMaxSq >= 7.84) {
				1.0
			} else {
				(sqrt(kMaxSq) - OnlineTrackerPositionEstimator.TORSO_K_FROB_MIN) /
					(OnlineTrackerPositionEstimator.TORSO_K_FROB_FULL - OnlineTrackerPositionEstimator.TORSO_K_FROB_MIN)
			}
		}
		count++

		val a00 = cp * kp00 + sp * kp20
		val a01 = cp * kp01 + sp * kp21
		val a02 = cp * kp02 + sp * kp22
		val a03 = -(cc * kc00 + sc * kc20)
		val a04 = -(cc * kc01 + sc * kc21)
		val a05 = -(cc * kc02 + sc * kc22)
		val a20 = -sp * kp00 + cp * kp20
		val a21 = -sp * kp01 + cp * kp21
		val a22 = -sp * kp02 + cp * kp22
		val a23 = -(-sc * kc00 + cc * kc20)
		val a24 = -(-sc * kc01 + cc * kc21)
		val a25 = -(-sc * kc02 + cc * kc22)

		val rx = yx - (a00 * u0 + a01 * u1 + a02 * u2 + a03 * u3 + a04 * u4 + a05 * u5)
		val ry = yy - (kp10 * u0 + kp11 * u1 + kp12 * u2 - kc10 * u3 - kc11 * u4 - kc12 * u5)
		val rz = yz - (a20 * u0 + a21 * u1 + a22 * u2 + a23 * u3 + a24 * u4 + a25 * u5)
		val dSc = 0.25 + 0.25 * sqrt(yx * yx + yy * yy + yz * yz)
		val rat = (rx * rx + ry * ry + rz * rz) / (dSc * dSc)
		val wt = (dtEff * kRamp) / (1.0 + rat * rat)

		a.vec6C[0] = a00
		a.vec6C[1] = a01
		a.vec6C[2] = a02
		a.vec6C[3] = a03
		a.vec6C[4] = a04
		a.vec6C[5] = a05
		accumulateRank1(a.mat6A, a.vec6A, a.vec6C, yx, wt)
		a.vec6C[0] = kp10
		a.vec6C[1] = kp11
		a.vec6C[2] = kp12
		a.vec6C[3] = -kc10
		a.vec6C[4] = -kc11
		a.vec6C[5] = -kc12
		accumulateRank1(a.mat6A, a.vec6A, a.vec6C, yy, wt)
		a.vec6C[0] = a20
		a.vec6C[1] = a21
		a.vec6C[2] = a22
		a.vec6C[3] = a23
		a.vec6C[4] = a24
		a.vec6C[5] = a25
		accumulateRank1(a.mat6A, a.vec6A, a.vec6C, yz, wt)
	}
	for (i in 0 until 36) a.gExitNext[gOff + i] += a.mat6A[i]
	for (i in 0 until 6) a.rhsExitNext[rOff + i] += a.vec6A[i]
	return count
}

internal fun BackgroundReferenceEstimator.resetWindowStrapQualityStats() {
	winTrkBpSqSum.fill(0.0)
	winTrkLoSqSum.fill(0.0)
	winTrkKfrobSum.fill(0.0)
	winTrkUpCnt.fill(0)
	winTrkExitKfrobSum.fill(0.0)
	winTrkExitUpCnt.fill(0)
	winEdgeRelRmsNum.fill(0.0)
	winEdgeRelRmsDen.fill(0.0)
	winEdgeRelRmsCnt.fill(0)
	winEdgeExitGateOk.fill(false)
	winEdgeStrapClean.fill(false)
}

/** Clears only non-exiting window strap quality accumulators (preserves pre-pause exiting slice stats). */
internal fun BackgroundReferenceEstimator.resetNonExitWindowStrapQualityStats() {
	winTrkBpSqSum.fill(0.0)
	winTrkLoSqSum.fill(0.0)
	winTrkKfrobSum.fill(0.0)
	winTrkUpCnt.fill(0)
	winEdgeRelRmsNum.fill(0.0)
	winEdgeRelRmsDen.fill(0.0)
	winEdgeRelRmsCnt.fill(0)
}

/** Decays body/leg strap normal matrices (`E0..E5, E8`; `E6/E7` untouched) with `< 1e-20` FTZ flush. */
internal fun BackgroundReferenceEstimator.decayStrapGramBodyLegs(gArr: DoubleArray, rhsArr: DoubleArray, decay: Double) {
	for (e in 0 until BackgroundReferenceEstimator.NUM_EDGES_TOTAL) {
		if (e == 6 || e == 7) continue
		val gOff = e * 36
		val rOff = e * 6
		for (i in 0 until 36) {
			val v = gArr[gOff + i] * decay
			gArr[gOff + i] = if (abs(v) < 1e-20) 0.0 else v
		}
		for (i in 0 until 6) {
			val v = rhsArr[rOff + i] * decay
			rhsArr[rOff + i] = if (abs(v) < 1e-20) 0.0 else v
		}
	}
}

/**
 * Accumulates per-tracker 25 Hz `kFrob` / low-band accel RMS (from hot `dstBuf`) and 50 Hz
 * `[5.0, 14.0] Hz` zero-phase Butterworth bounce power (`LP(14 Hz) - LP(5 Hz)` from `ringImuAcc`,
 * `0 B` Arena growth) once per active body/leg tracker (`0..6`) per segment on Pass 1.
 */
internal fun BackgroundReferenceEstimator.accumulateTrackerQualityStatsForSeg(
	a: Arena,
	segOff: Int,
	segSeq0: Long,
	nSeg: Int,
	nCache: Int,
	dtMed: Double,
	slot: Int,
	dstBuf: FloatArray,
	epoch: Long,
	paced: Boolean,
	startSeq: Long,
): Boolean {
	if (slot !in 0 until BackgroundReferenceEstimator.MOUNT_SLOTS || nSeg <= 0 || nCache <= 0) return true
	var loSq = 0.0
	var kfSum = 0.0
	var upCnt = 0
	var exKfSum = 0.0
	var exCnt = 0
	for (j in 0 until nCache) {
		if ((j and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
		val fl = a.segFlags[segOff + (j shl 1)].toInt()
		if ((fl and BackgroundReferenceEstimator.SFLAG_UPRIGHT_ACT) == 0) continue
		val bOff = j * 12
		val ax = dstBuf[bOff + 0].toDouble()
		val ay = dstBuf[bOff + 1].toDouble()
		val az = dstBuf[bOff + 2].toDouble()
		loSq += ax * ax + ay * ay + az * az
		var kSq = 0.0
		for (m in 3 until 12) {
			val kv = dstBuf[bOff + m].toDouble()
			kSq += kv * kv
		}
		val kf = sqrt(kSq)
		kfSum += kf
		upCnt++
		if ((fl and BackgroundReferenceEstimator.SFLAG_EXIT_SLICE) != 0) {
			exKfSum += kf
			exCnt++
		}
	}
	winTrkLoSqSum[slot] += loSq
	winTrkKfrobSum[slot] += kfSum
	winTrkUpCnt[slot] += upCnt
	winTrkExitKfrobSum[slot] += exKfSum
	winTrkExitUpCnt[slot] += exCnt

	if (upCnt == 0 || nSeg < 8) return true
	val tauHi = 1.0 / (2.0 * PI * BackgroundReferenceEstimator.BOUNCE_BP_HI_HZ)
	val tauLo = 1.0 / (2.0 * PI * BackgroundReferenceEstimator.BOUNCE_BP_LO_HZ)
	val accSlotOff = slot * 3
	val t0Abs = a.ringTSec[ringIdx(segSeq0)]
	var bpSq = 0.0
	for (c in 0 until 3) {
		for (i in 0 until nSeg) {
			if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
			a.filtFwd[i] = a.ringImuAcc[ringIdx(segSeq0 + i) * 27 + accSlotOff + c].toDouble()
		}
		if (!zpFiltFilt1ChPaced(a, segSeq0, nSeg, dtMed, tauHi, BackgroundReferenceEstimator.Z_BUTTER, BackgroundReferenceEstimator.GAP_RESET_S, epoch, paced, startSeq)) {
			return false
		}
		var subStart = 0
		while (subStart < nSeg) {
			if (checkAbort(paced, epoch, startSeq)) return false
			var subEnd = subStart + 1
			var prevT = a.ringTSec[ringIdx(segSeq0 + subStart)] - t0Abs
			while (subEnd < nSeg) {
				if ((subEnd and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				val curT = a.ringTSec[ringIdx(segSeq0 + subEnd)] - t0Abs
				val dt = curT - prevT
				if (dt <= 0.0 || dt > BackgroundReferenceEstimator.GAP_RESET_S) break
				prevT = curT
				subEnd++
			}
			val m = subEnd - subStart
			if (m >= 8) {
				val pad = (3.0 * tauLo / max(dtMed, 1e-4)).roundToInt().coerceIn(4, min(BackgroundReferenceEstimator.MAX_PAD, m - 1))
				val nExt = m + 2 * pad
				val tFirst = a.ringTSec[ringIdx(segSeq0 + subStart)] - t0Abs
				val xFirst = a.ringImuAcc[ringIdx(segSeq0 + subStart) * 27 + accSlotOff + c].toDouble()
				for (i in 0 until pad) {
					val j = subStart + pad - i
					val rj = ringIdx(segSeq0 + j)
					val tj = a.ringTSec[rj] - t0Abs
					a.filtTExt[i] = tFirst - (tj - tFirst)
					a.filtXExt[i] = 2.0 * xFirst - a.ringImuAcc[rj * 27 + accSlotOff + c].toDouble()
				}
				for (i in 0 until m) {
					if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
					val ri = ringIdx(segSeq0 + subStart + i)
					a.filtTExt[pad + i] = a.ringTSec[ri] - t0Abs
					a.filtXExt[pad + i] = a.ringImuAcc[ri * 27 + accSlotOff + c].toDouble()
				}
				val tLast = a.ringTSec[ringIdx(segSeq0 + subEnd - 1)] - t0Abs
				val xLast = a.ringImuAcc[ringIdx(segSeq0 + subEnd - 1) * 27 + accSlotOff + c].toDouble()
				for (i in 0 until pad) {
					val j = subEnd - 2 - i
					val rj = ringIdx(segSeq0 + j)
					val tj = a.ringTSec[rj] - t0Abs
					a.filtTExt[pad + m + i] = tLast + (tLast - tj)
					a.filtXExt[pad + m + i] = 2.0 * xLast - a.ringImuAcc[rj * 27 + accSlotOff + c].toDouble()
				}
				if (!damp2ExactForwardInPlace1ChPaced(a.filtXExt, a.filtTExt, nExt, tauLo, BackgroundReferenceEstimator.Z_BUTTER, BackgroundReferenceEstimator.GAP_RESET_S, epoch, paced, startSeq)) {
					return false
				}
				if (!damp2ExactBackwardInPlace1ChPaced(a.filtXExt, a.filtTExt, nExt, tauLo, BackgroundReferenceEstimator.Z_BUTTER, BackgroundReferenceEstimator.GAP_RESET_S, epoch, paced, startSeq)) {
					return false
				}
				var ie = (subStart + 1) and 1.inv()
				while (ie < subEnd) {
					if ((ie and 127) == 0 && checkAbort(paced, epoch, startSeq)) return false
					if ((a.segFlags[segOff + ie].toInt() and BackgroundReferenceEstimator.SFLAG_UPRIGHT_ACT) != 0) {
						val bp = a.filtFwd[ie] - a.filtXExt[pad + (ie - subStart)]
						bpSq += bp * bp
					}
					ie += 2
				}
			}
			subStart = subEnd
		}
	}
	winTrkBpSqSum[slot] += bpSq
	return true
}

/**
 * Accumulates unweighted `w_e = dtEff * kRamp` pure-window residual `rel_rms` numerator/denominator
 * for `E0..E5` directly from hot `trkBufA`/`trkBufB` evaluated at the pure-window solution `uPure`
 * (`lam = 2.0`, unbiased by decayed `gPrior`, matching Stage D `bgref_streaming_core.py`).
 */
internal fun BackgroundReferenceEstimator.accumulateEdgeRelRmsForSeg(
	a: Arena,
	edgeIdx: Int,
	segOff: Int,
	segSeq0: Long,
	nSeg: Int,
	nCache: Int,
	mOff: Int,
	mLen: Int,
): Boolean {
	if (edgeIdx !in 0 until BackgroundReferenceEstimator.M4A_EDGE_COUNT || nCache < 12) return true
	val gOff = edgeIdx * 36
	val rOff = edgeIdx * 6
	for (r in 0 until 6) {
		val r6 = r * 6
		for (c in 0 until 6) {
			a.mat6A[r6 + c] = 0.5 * (a.gDataSeg[gOff + r6 + c] + a.gDataSeg[gOff + c * 6 + r])
		}
		a.mat6A[r6 + r] += BackgroundReferenceEstimator.M4A_FALLBACK_LAM
		a.vec6A[r] = a.rhsDataSeg[rOff + r] + BackgroundReferenceEstimator.M4A_FALLBACK_LAM * uNom[rOff + r]
	}
	if (IkMath.solveSpdCholeskyInPlace(6, a.mat6A, a.vec6A, a.vec6B, a.mat6B)) {
		clampEdgeAnatomical(edgeIdx, a.vec6B)
	} else {
		System.arraycopy(uNom, rOff, a.vec6B, 0, 6)
	}
	val u0 = a.vec6B[0]
	val u1 = a.vec6B[1]
	val u2 = a.vec6B[2]
	val u3 = a.vec6B[3]
	val u4 = a.vec6B[4]
	val u5 = a.vec6B[5]
	val p = BackgroundReferenceEstimator.EDGE_PARENT[edgeIdx]
	val c = BackgroundReferenceEstimator.EDGE_CHILD[edgeIdx]
	val t0Abs = a.ringTSec[ringIdx(segSeq0)]
	var num = 0.0
	var den = 0.0
	var selCnt = 0
	for (j in 0 until nCache) {
		if ((j and 31) == 0 && checkAbortActiveNow()) return false
		val i50 = j shl 1
		if ((a.segFlags[segOff + i50].toInt() and BackgroundReferenceEstimator.SFLAG_UPRIGHT_ACT) == 0) continue
		val bOff = j * 12
		val kp00 = a.trkBufA[bOff + 3].toDouble()
		val kp01 = a.trkBufA[bOff + 4].toDouble()
		val kp02 = a.trkBufA[bOff + 5].toDouble()
		val kp10 = a.trkBufA[bOff + 6].toDouble()
		val kp11 = a.trkBufA[bOff + 7].toDouble()
		val kp12 = a.trkBufA[bOff + 8].toDouble()
		val kp20 = a.trkBufA[bOff + 9].toDouble()
		val kp21 = a.trkBufA[bOff + 10].toDouble()
		val kp22 = a.trkBufA[bOff + 11].toDouble()
		val kc00 = a.trkBufB[bOff + 3].toDouble()
		val kc01 = a.trkBufB[bOff + 4].toDouble()
		val kc02 = a.trkBufB[bOff + 5].toDouble()
		val kc10 = a.trkBufB[bOff + 6].toDouble()
		val kc11 = a.trkBufB[bOff + 7].toDouble()
		val kc12 = a.trkBufB[bOff + 8].toDouble()
		val kc20 = a.trkBufB[bOff + 9].toDouble()
		val kc21 = a.trkBufB[bOff + 10].toDouble()
		val kc22 = a.trkBufB[bOff + 11].toDouble()
		val kpFrobSq = kp00 * kp00 + kp01 * kp01 + kp02 * kp02 + kp10 * kp10 + kp11 * kp11 + kp12 * kp12 + kp20 * kp20 + kp21 * kp21 + kp22 * kp22
		val kcFrobSq = kc00 * kc00 + kc01 * kc01 + kc02 * kc02 + kc10 * kc10 + kc11 * kc11 + kc12 * kc12 + kc20 * kc20 + kc21 * kc21 + kc22 * kc22
		val kMaxSq = max(kpFrobSq, kcFrobSq)
		if (kMaxSq < 1.44) continue
		val kRamp = if (kMaxSq >= 7.84) {
			1.0
		} else {
			(sqrt(kMaxSq) - OnlineTrackerPositionEstimator.TORSO_K_FROB_MIN) /
				(OnlineTrackerPositionEstimator.TORSO_K_FROB_FULL - OnlineTrackerPositionEstimator.TORSO_K_FROB_MIN)
		}
		val dtEff = cacheStepDt(a, segSeq0, nSeg, j)
		val tRel = a.ringTSec[ringIdx(segSeq0 + i50)] - t0Abs
		val thP = interpGridYawRad(a, mOff, mLen, tRel, p)
		val thC = interpGridYawRad(a, mOff, mLen, tRel, c)
		val cp = cos(thP)
		val sp = sin(thP)
		val cc = cos(thC)
		val sc = sin(thC)
		val apx0 = a.trkBufA[bOff + 0].toDouble()
		val apy = a.trkBufA[bOff + 1].toDouble()
		val apz0 = a.trkBufA[bOff + 2].toDouble()
		val acx0 = a.trkBufB[bOff + 0].toDouble()
		val acy = a.trkBufB[bOff + 1].toDouble()
		val acz0 = a.trkBufB[bOff + 2].toDouble()
		val yx = (cc * acx0 + sc * acz0) - (cp * apx0 + sp * apz0)
		val yy = acy - apy
		val yz = (-sc * acx0 + cc * acz0) - (-sp * apx0 + cp * apz0)
		val a00 = cp * kp00 + sp * kp20
		val a01 = cp * kp01 + sp * kp21
		val a02 = cp * kp02 + sp * kp22
		val a03 = -(cc * kc00 + sc * kc20)
		val a04 = -(cc * kc01 + sc * kc21)
		val a05 = -(cc * kc02 + sc * kc22)
		val a20 = -sp * kp00 + cp * kp20
		val a21 = -sp * kp01 + cp * kp21
		val a22 = -sp * kp02 + cp * kp22
		val a23 = -(-sc * kc00 + cc * kc20)
		val a24 = -(-sc * kc01 + cc * kc21)
		val a25 = -(-sc * kc02 + cc * kc22)
		val rx = yx - (a00 * u0 + a01 * u1 + a02 * u2 + a03 * u3 + a04 * u4 + a05 * u5)
		val ry = yy - (kp10 * u0 + kp11 * u1 + kp12 * u2 - kc10 * u3 - kc11 * u4 - kc12 * u5)
		val rz = yz - (a20 * u0 + a21 * u1 + a22 * u2 + a23 * u3 + a24 * u4 + a25 * u5)
		val w = dtEff * kRamp
		num += w * (rx * rx + ry * ry + rz * rz)
		den += w * (yx * yx + yy * yy + yz * yz)
		selCnt++
	}
	winEdgeRelRmsNum[edgeIdx] += num
	winEdgeRelRmsDen[edgeIdx] += den
	winEdgeRelRmsCnt[edgeIdx] += selCnt
	return true
}

/**
 * Finalizes per-edge M3 exiting EIV/bounce gates (`E0..E5, E8`; `E6/E7` untouched) and M4a
 * pure-window `uWinBg` + `windowStrapClean` (`E0..E5` ONLY) outside locks (`0 B` alloc).
 * Uses free scratch `a.vec9A..D` (`vec9E..J` mounting state preserved untouched).
 */
internal fun BackgroundReferenceEstimator.finalizeWindowStrapMetricsAndM4a(
	a: Arena,
	winEpochDurS: Double,
	mode6T: Boolean,
	hasLeftArm: Boolean,
	hasRightArm: Boolean,
	epoch: Long,
	paced: Boolean,
	startSeq: Long,
): Boolean {
	winEpochDurSec = winEpochDurS
	for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
		if (k < BackgroundReferenceEstimator.MOUNT_SLOTS && winTrkUpCnt[k] >= 12) {
			val invN = 1.0 / winTrkUpCnt[k]
			val bpRms = sqrt(max(0.0, winTrkBpSqSum[k] * invN))
			val loRms = sqrt(max(0.0, winTrkLoSqSum[k] * invN))
			a.vec9A[k] = bpRms
			a.vec9B[k] = bpRms / max(loRms, 0.15)
			a.vec9C[k] = winTrkKfrobSum[k] * invN
		} else {
			a.vec9A[k] = 0.0
			a.vec9B[k] = 0.0
			a.vec9C[k] = 0.0
		}
		a.vec9D[k] = if (k < BackgroundReferenceEstimator.MOUNT_SLOTS && winTrkExitUpCnt[k] >= 8) {
			winTrkExitKfrobSum[k] / winTrkExitUpCnt[k]
		} else {
			0.0
		}
	}

	for (e in 0 until BackgroundReferenceEstimator.NUM_EDGES_TOTAL) {
		if (checkAbortNow(paced, epoch, startSeq)) return false
		winEdgeExitGateOk[e] = false
		winEdgeStrapClean[e] = false
		System.arraycopy(uNom, e * 6, winEdgeUWin, e * 6, 6)
		if (!isEdgeActiveForTopology(e, mode6T, hasLeftArm, hasRightArm)) continue
		if (e == 6 || e == 7) {
			// Keep E6/E7 arms untouched for M3 exiting prior and excluded from M4a re-anchor
			winEdgeExitGateOk[e] = true
			continue
		}
		val p = BackgroundReferenceEstimator.EDGE_PARENT[e]
		val c = BackgroundReferenceEstimator.EDGE_CHILD[e]
		val isTorso = (e == 0 || e == 1 || e == 8)
		val bpLim = if (isTorso) BackgroundReferenceEstimator.M4A_BOUNCE_RMS_TORSO_MAX else BackgroundReferenceEstimator.M4A_BOUNCE_RMS_LEG_MAX
		val bpMax = max(a.vec9A[p], a.vec9A[c])
		val brMax = max(a.vec9B[p], a.vec9B[c])
		val bounceOk = bpMax <= bpLim && brMax <= BackgroundReferenceEstimator.M4A_BOUNCE_RATIO_MAX
		val exitKfrob = 0.5 * (a.vec9D[p] + a.vec9D[c])
		winEdgeExitGateOk[e] = bounceOk && (exitKfrob >= BackgroundReferenceEstimator.M4A_MIN_MEAN_KFROB)

		if (e !in 0 until BackgroundReferenceEstimator.M4A_EDGE_COUNT) continue
		val gOff = e * 36
		val rOff = e * 6
		val minEigWin = BackgroundReferenceEstimator.cyclicJacobi6x6Eigenvalues(a.gDataSeg, gOff, a.vec6C, a.mat6B)
		val meanKfrob = 0.5 * (a.vec9C[p] + a.vec9C[c])
		val relRms = if (winEdgeRelRmsCnt[e] >= 8 && winEdgeRelRmsDen[e] > 1e-9) {
			sqrt(max(0.0, winEdgeRelRmsNum[e] / max(winEdgeRelRmsDen[e], 1e-12)))
		} else {
			1.0
		}
		val relLim = if (e == 0) BackgroundReferenceEstimator.M4A_MAX_REL_RMS_E0 else BackgroundReferenceEstimator.M4A_MAX_REL_RMS
		val slipClean = !a.segSlipFound[p] && !a.segSlipFound[c]
		val clean = (winEpochDurS >= BackgroundReferenceEstimator.M4A_MIN_WINDOW_DUR_S) &&
			slipClean &&
			bounceOk &&
			(minEigWin >= BackgroundReferenceEstimator.M4A_MIN_EIG_WIN) &&
			(meanKfrob >= BackgroundReferenceEstimator.M4A_MIN_MEAN_KFROB) &&
			(relRms <= relLim)

		// Anchor pure-window solve weakly at lam=20 toward frozen uOnlineHat when locked for this edge
		// (exact Stage D M4a_on50); fallback to lam=2 toward uNom if edge is unlocked or no snapshot supplied yet.
		val useFrozenAnchor = snapHasFrozenOnlineU && ((snapFrozenOnlineLockedMask and (1 shl e)) != 0)
		val anchorArr = if (useFrozenAnchor) snapFrozenOnlineU else uNom
		val lam = if (useFrozenAnchor) BackgroundReferenceEstimator.STRAP_LAM else BackgroundReferenceEstimator.M4A_FALLBACK_LAM
		for (r in 0 until 6) {
			val r6 = r * 6
			for (col in 0 until 6) {
				a.mat6A[r6 + col] = 0.5 * (a.gDataSeg[gOff + r6 + col] + a.gDataSeg[gOff + col * 6 + r])
			}
			a.mat6A[r6 + r] += lam
			a.vec6A[r] = a.rhsDataSeg[rOff + r] + lam * anchorArr[rOff + r]
		}
		if (IkMath.solveSpdCholeskyInPlace(6, a.mat6A, a.vec6A, a.vec6B, a.mat6B)) {
			var allFinite = true
			for (i in 0 until 6) {
				if (!a.vec6B[i].isFinite()) {
					allFinite = false
					break
				}
			}
			if (allFinite) {
				clampEdgeAnatomical(e, a.vec6B)
				System.arraycopy(a.vec6B, 0, winEdgeUWin, rOff, 6)
				winEdgeStrapClean[e] = clean
			} else {
				System.arraycopy(anchorArr, rOff, winEdgeUWin, rOff, 6)
			}
		} else {
			System.arraycopy(anchorArr, rOff, winEdgeUWin, rOff, 6)
		}
	}
	return true
}

/** Zero-alloc 3-DOF CHEST->HMD lever-arm solver using `trkBufA` (CHEST=2) + `hmdAhf`. */
internal fun BackgroundReferenceEstimator.solveChestHeadUFromCache(
	a: Arena,
	segOff: Int,
	segSeq0: Long,
	nSeg: Int,
	nCache: Int,
	useAlign: Boolean,
	mOff: Int,
	mLen: Int,
	outUCh3: DoubleArray,
): Boolean {
	val lamCh = max(BackgroundReferenceEstimator.STRAP_LAM, 120.0)
	var u0 = uChNom[0]
	var u1 = uChNom[1]
	var u2 = uChNom[2]
	val t0Abs = a.ringTSec[ringIdx(segSeq0)]
	for (it in 0 until BackgroundReferenceEstimator.STRAP_N_IRLS) {
		a.vec9A.fill(0.0) // 3x3 G3
		a.vec9B[0] = 0.0
		a.vec9B[1] = 0.0
		a.vec9B[2] = 0.0
		for (j in 0 until nCache) {
			if ((j and 31) == 0 && checkAbortActiveNow()) return false
			val i50 = j shl 1
			if ((a.segFlags[segOff + i50].toInt() and BackgroundReferenceEstimator.SFLAG_UPRIGHT_ACT) == 0) continue
			val dtEff = cacheStepDt(a, segSeq0, nSeg, j)
			val bOff = j * 12
			var ax = a.trkBufA[bOff + 0].toDouble()
			val ay = a.trkBufA[bOff + 1].toDouble()
			var az = a.trkBufA[bOff + 2].toDouble()
			var c2 = 1.0
			var s2 = 0.0
			if (useAlign) {
				val th2 = interpGridYawRad(a, mOff, mLen, a.ringTSec[ringIdx(segSeq0 + i50)] - t0Abs, 2)
				c2 = cos(th2)
				s2 = sin(th2)
				val nax = c2 * ax + s2 * az
				val naz = -s2 * ax + c2 * az
				ax = nax
				az = naz
			}
			val yx = a.hmdAhf[j * 3 + 0].toDouble() - ax
			val yy = a.hmdAhf[j * 3 + 1].toDouble() - ay
			val yz = a.hmdAhf[j * 3 + 2].toDouble() - az
			val k00 = a.trkBufA[bOff + 3].toDouble()
			val k01 = a.trkBufA[bOff + 4].toDouble()
			val k02 = a.trkBufA[bOff + 5].toDouble()
			val k10 = a.trkBufA[bOff + 6].toDouble()
			val k11 = a.trkBufA[bOff + 7].toDouble()
			val k12 = a.trkBufA[bOff + 8].toDouble()
			val k20 = a.trkBufA[bOff + 9].toDouble()
			val k21 = a.trkBufA[bOff + 10].toDouble()
			val k22 = a.trkBufA[bOff + 11].toDouble()
			val a00 = c2 * k00 + s2 * k20
			val a01 = c2 * k01 + s2 * k21
			val a02 = c2 * k02 + s2 * k22
			val a20 = -s2 * k00 + c2 * k20
			val a21 = -s2 * k01 + c2 * k21
			val a22 = -s2 * k02 + c2 * k22
			val rx = yx - (a00 * u0 + a01 * u1 + a02 * u2)
			val ry = yy - (k10 * u0 + k11 * u1 + k12 * u2)
			val rz = yz - (a20 * u0 + a21 * u1 + a22 * u2)
			val dSc = 0.25 + 0.25 * sqrt(yx * yx + yy * yy + yz * yz)
			val rat = (rx * rx + ry * ry + rz * rz) / (dSc * dSc)
			val wt = dtEff / (1.0 + rat * rat)
			accumulateRank13(a.vec9A, a.vec9B, a00, a01, a02, yx, wt)
			accumulateRank13(a.vec9A, a.vec9B, k10, k11, k12, yy, wt)
			accumulateRank13(a.vec9A, a.vec9B, a20, a21, a22, yz, wt)
		}
		a.vec9A[0] += lamCh
		a.vec9A[4] += lamCh
		a.vec9A[8] += lamCh
		a.vec9B[0] += lamCh * uChNom[0]
		a.vec9B[1] += lamCh * uChNom[1]
		a.vec9B[2] += lamCh * uChNom[2]
		if (!IkMath.solveSpdCholeskyInPlace(3, a.vec9A, a.vec9B, a.vec9C, a.vec9D)) {
			u0 = uChNom[0]
			u1 = uChNom[1]
			u2 = uChNom[2]
			break
		}
		u0 = a.vec9C[0]
		u1 = a.vec9C[1]
		u2 = a.vec9C[2]
	}
	val nrm = sqrt(u0 * u0 + u1 * u1 + u2 * u2)
	if (nrm > 0.45 && nrm > 1e-12) {
		val s = 0.45 / nrm
		u0 *= s
		u1 *= s
		u2 *= s
	}
	outUCh3[0] = u0
	outUCh3[1] = u1
	outUCh3[2] = u2
	return true
}

internal fun BackgroundReferenceEstimator.accumulateRank1(g36: DoubleArray, rhs6: DoubleArray, row6: DoubleArray, y: Double, wt: Double) {
	for (r in 0 until 6) {
		val wr = wt * row6[r]
		rhs6[r] += wr * y
		val rOff = r * 6
		for (c in r until 6) {
			val v = wr * row6[c]
			g36[rOff + c] += v
			if (c != r) g36[c * 6 + r] += v
		}
	}
}

internal fun BackgroundReferenceEstimator.accumulateRank13(g9: DoubleArray, rhs3: DoubleArray, a0: Double, a1: Double, a2: Double, y: Double, wt: Double) {
	val w0 = wt * a0
	val w1 = wt * a1
	val w2 = wt * a2
	rhs3[0] += w0 * y
	rhs3[1] += w1 * y
	rhs3[2] += w2 * y
	g9[0] += w0 * a0
	g9[1] += w0 * a1
	g9[2] += w0 * a2
	g9[3] += w1 * a0
	g9[4] += w1 * a1
	g9[5] += w1 * a2
	g9[6] += w2 * a0
	g9[7] += w2 * a1
	g9[8] += w2 * a2
}

internal fun BackgroundReferenceEstimator.clampEdgeAnatomical(e: Int, u6: DoubleArray) {
	val frac = 0.15
	when (e) {
		0 -> {
			u6[1] = u6[1].coerceIn(-0.02, boneHipLen)
			u6[4] = min(u6[4], 0.02)
		}

		1, BackgroundReferenceEstimator.EDGE_HIP_CHEST_DIRECT -> {
			u6[1] = max(u6[1], -0.02)
			u6[4] = min(u6[4], -frac * boneLCh)
		}

		2, 3 -> {
			u6[4] = max(u6[4], frac * boneUpperLegLen)
		}

		4, 5 -> {
			u6[1] = min(u6[1], -frac * boneUpperLegLen)
			u6[4] = max(u6[4], frac * boneLowerLegLen)
		}

		6, 7 -> {
			u6[4] = max(u6[4], frac * boneUpperArmLen)
		}
	}
	IkDefaults.clampVec3Norm(u6, 0, 0.35)
	IkDefaults.clampVec3Norm(u6, 3, 0.45)
}

internal fun BackgroundReferenceEstimator.cacheStepDt(a: Arena, segSeq0: Long, nSeg: Int, j: Int): Double {
	val i0 = j shl 1
	val i1 = min(nSeg - 1, i0 + 2)
	val dt = if (i1 > i0) a.ringTSec[ringIdx(segSeq0 + i1)] - a.ringTSec[ringIdx(segSeq0 + i0)] else 0.04
	return dt.coerceIn(1e-4, 0.25)
}

internal fun BackgroundReferenceEstimator.computeEdgeOmYawCompDelta(edgeIdx: Int, ycSlot: Int): Double {
	if (ycSlot < 0) return 0.0
	val base = ycSlot * BackgroundReferenceEstimator.MOUNT_SLOTS
	val p = BackgroundReferenceEstimator.EDGE_PARENT[edgeIdx]
	val c = BackgroundReferenceEstimator.EDGE_CHILD[edgeIdx]
	val yp = if (p < BackgroundReferenceEstimator.MOUNT_SLOTS) {
		val v = snapOmYcRad[base + p]
		if (v.isFinite()) v else 0.0
	} else {
		0.0
	}
	val yc = if (c < BackgroundReferenceEstimator.MOUNT_SLOTS) {
		val v = snapOmYcRad[base + c]
		if (v.isFinite()) v else 0.0
	} else {
		0.0
	}
	return yc - yp
}

/** Optional quality-gated `cal_edge_yaw` extraction on an already-cached edge pair. */
internal fun BackgroundReferenceEstimator.computeCalEdgeYawFromCache(
	a: Arena,
	edgeIdx: Int,
	segOff: Int,
	segSeq0: Long,
	nSeg: Int,
	nCache: Int,
	durS: Double,
	u6Off: Int,
	dycE: Double = 0.0,
) {
	val t0Abs = a.ringTSec[ringIdx(segSeq0)]
	val calEndS = min(BackgroundReferenceEstimator.CAL_WINDOW_MAX_S, max(20.0, 0.45 * durS))
	val u0 = a.uPass1[u6Off + 0]
	val u1 = a.uPass1[u6Off + 1]
	val u2 = a.uPass1[u6Off + 2]
	val u3 = a.uPass1[u6Off + 3]
	val u4 = a.uPass1[u6Off + 4]
	val u5 = a.uPass1[u6Off + 5]
	var nCal = 0
	var jEnd = 0
	for (j in 0 until nCache) {
		if ((j and 63) == 0 && checkAbortActive()) return
		val i50 = j shl 1
		val tRel = a.ringTSec[ringIdx(segSeq0 + i50)] - t0Abs
		if (tRel > calEndS) break
		jEnd = j + 1
		if ((a.segFlags[segOff + i50].toInt() and BackgroundReferenceEstimator.SFLAG_UPRIGHT_ACT) != 0) nCal++
	}
	if (nCal < 40) return
	val stride = max(1, (nCal + BackgroundReferenceEstimator.HUBER_CAP - 1) / BackgroundReferenceEstimator.HUBER_CAP)
	var cnt = 0
	var seen = 0
	for (j in 0 until jEnd) {
		if ((j and 63) == 0 && checkAbortActive()) return
		val i50 = j shl 1
		if ((a.segFlags[segOff + i50].toInt() and BackgroundReferenceEstimator.SFLAG_UPRIGHT_ACT) == 0) continue
		if ((seen++ % stride) != 0) continue
		if (cnt >= BackgroundReferenceEstimator.HUBER_CAP) break
		val bOff = j * 12
		a.huberTx[cnt] = a.trkBufA[bOff + 0].toDouble() +
			a.trkBufA[bOff + 3] *
			u0 +
			a.trkBufA[bOff + 4] *
			u1 +
			a.trkBufA[bOff + 5] *
			u2
		a.huberTz[cnt] = a.trkBufA[bOff + 2].toDouble() +
			a.trkBufA[bOff + 9] *
			u0 +
			a.trkBufA[bOff + 10] *
			u1 +
			a.trkBufA[bOff + 11] *
			u2
		a.huberSx[cnt] = a.trkBufB[bOff + 0].toDouble() +
			a.trkBufB[bOff + 3] *
			u3 +
			a.trkBufB[bOff + 4] *
			u4 +
			a.trkBufB[bOff + 5] *
			u5
		a.huberSz[cnt] = a.trkBufB[bOff + 2].toDouble() +
			a.trkBufB[bOff + 9] *
			u3 +
			a.trkBufB[bOff + 10] *
			u4 +
			a.trkBufB[bOff + 11] *
			u5
		cnt++
	}
	BackgroundReferenceEstimator.huber2dYawAlign3Out(
		a.huberTx, a.huberTz, a.huberSx, a.huberSz, cnt,
		a.huberActIdx, a.huberW, 0.5, 6, 0.25, 1.0 / stride.toDouble(), a.vec9A,
	)
	val minCalInf = (12.0 * (nCal / 25.0)).coerceIn(120.0, 180.0)
	if (a.vec9A[1] >= minCalInf && a.vec9A[2] >= 0.80) {
		a.calEdgeYaw[edgeIdx] = IkMath.wrapRad(a.vec9A[0] - dycE)
		a.calEdgeLocked[edgeIdx] = true
	}
}

package dev.slimevr.tracking.processor.ik

import dev.slimevr.config.ArmsResetModes
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.CaptureInput
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.MAX_BODY_SLOTS
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.PreprocessedStream
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

// -----------------------------------------------------------------------
// Shared Brick 1 scratch, DSP & resampling helpers
// -----------------------------------------------------------------------

private const val SNAP_DOT_MIN = 0.9537 // cos(35 deg / 2): reject > 35 deg single-tick IMU snaps
private const val CONNECT_JUMP_DOT_MIN = 0.9962 // cos(10 deg / 2): > 10 deg startup connect jump
private const val HMD_ROT_JUMP_DOT_MIN = 0.976 // cos(25 deg / 2): > 25 deg single-tick HMD jump
private const val OPTICAL_POS_INTERP_CAP_M = 0.05 // min raw bracket displacement for linear optical interpolation
private const val MIN_FILTER_RUN = 12 // 0.30 s @ 40 Hz minimum zero-phase chunk length
private const val MAX_PERIOD_SAMPLES = 4096 // <= 32 KiB cap preventing nRaw >= 65,535 humongous cliff

private fun opticalPosInterpCapSq(dtSeg: Double): Double {
	val cap = max(OPTICAL_POS_INTERP_CAP_M, 4.0 * max(0.0, dtSeg))
	return cap * cap
}

private fun isSlotConnectedRaw(input: CaptureInput, frame: Int, rawSlot: Int): Boolean {
	val mask = 1 shl rawSlot
	return ((input.connMask?.get(frame) ?: -1) and (input.freshMask?.get(frame) ?: -1) and mask) != 0
}

private fun isIdentityQuat(qx: Double, qy: Double, qz: Double, qw: Double): Boolean = abs(abs(qw) - 1.0) < 1e-6 && (qx * qx + qy * qy + qz * qz) < 1e-12

private fun isFiniteXYZD(x: Double, y: Double, z: Double): Boolean = x.isFinite() && y.isFinite() && z.isFinite()

private fun isFiniteNonZeroQuat4D(qx: Double, qy: Double, qz: Double, qw: Double): Boolean {
	val n2 = qx * qx + qy * qy + qz * qz + qw * qw
	if (!n2.isFinite() || n2 <= 1e-12) return false
	return abs(sqrt(n2) - 1.0) <= 0.10
}

private fun quatAbsDot(
	ax: Double,
	ay: Double,
	az: Double,
	aw: Double,
	bx: Double,
	by: Double,
	bz: Double,
	bw: Double,
): Double {
	val na = sqrt(ax * ax + ay * ay + az * az + aw * aw)
	val nb = sqrt(bx * bx + by * by + bz * bz + bw * bw)
	if (!na.isFinite() || !nb.isFinite() || na <= 1e-9 || nb <= 1e-9) return -1.0
	return (abs(ax * bx + ay * by + az * bz + aw * bw) / (na * nb)).coerceIn(0.0, 1.0)
}

private fun normalizeQuatSeriesInPlace(q: DoubleArray, n: Int) {
	for (u in 0 until n) {
		val o = u * 4
		val qx = q[o + 0]
		val qy = q[o + 1]
		val qz = q[o + 2]
		val qw = q[o + 3]
		val nm = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
		if (nm.isFinite() && nm > 1e-12) {
			val inv = 1.0 / nm
			q[o + 0] = qx * inv
			q[o + 1] = qy * inv
			q[o + 2] = qz * inv
			q[o + 3] = qw * inv
		} else {
			q[o + 0] = 0.0
			q[o + 1] = 0.0
			q[o + 2] = 0.0
			q[o + 3] = 1.0
		}
	}
}

/**
 * Shortest-arc FP64 quaternion SLERP from `(x0..w0)` to `(x1..w1)` (both assumed unit) into `dst[dstOff..dstOff+3]`.
 * Zero allocations; hemisphere-aligns `(x1..w1)` to `(x0..w0)` before interpolating.
 */
private fun slerpUnitQuatInto(
	x0: Double,
	y0: Double,
	z0: Double,
	w0: Double,
	x1In: Double,
	y1In: Double,
	z1In: Double,
	w1In: Double,
	alpha: Double,
	dst: DoubleArray,
	dstOff: Int,
) {
	var x1 = x1In
	var y1 = y1In
	var z1 = z1In
	var w1 = w1In
	var dot = x0 * x1 + y0 * y1 + z0 * z1 + w0 * w1
	if (dot < 0.0) {
		x1 = -x1
		y1 = -y1
		z1 = -z1
		w1 = -w1
		dot = -dot
	}
	val s0: Double
	val s1: Double
	if (dot > 0.9995) {
		s0 = 1.0 - alpha
		s1 = alpha
	} else {
		val theta = acos(dot.coerceIn(-1.0, 1.0))
		val sinTheta = sin(theta)
		if (sinTheta > 1e-9) {
			val invSin = 1.0 / sinTheta
			s0 = sin((1.0 - alpha) * theta) * invSin
			s1 = sin(alpha * theta) * invSin
		} else {
			s0 = 1.0 - alpha
			s1 = alpha
		}
	}
	val rx = s0 * x0 + s1 * x1
	val ry = s0 * y0 + s1 * y1
	val rz = s0 * z0 + s1 * z1
	val rw = s0 * w0 + s1 * w1
	val nm = sqrt(rx * rx + ry * ry + rz * rz + rw * rw)
	if (nm.isFinite() && nm > 1e-12) {
		val inv = 1.0 / nm
		dst[dstOff + 0] = rx * inv
		dst[dstOff + 1] = ry * inv
		dst[dstOff + 2] = rz * inv
		dst[dstOff + 3] = rw * inv
	} else {
		dst[dstOff + 0] = x0
		dst[dstOff + 1] = y0
		dst[dstOff + 2] = z0
		dst[dstOff + 3] = w0
	}
}

/** Sparse Guardian vertical step table (`< 128 B` typical), eliminating `O(nRaw)` `DoubleArray` humongous cliffs. */
internal class SparseYSteps {
	private var rawIdx = IntArray(8)
	private var cumStep = DoubleArray(8)
	private var size = 0

	fun add(idx: Int, cumY: Double) {
		if (size == rawIdx.size) {
			rawIdx = rawIdx.copyOf(rawIdx.size * 2)
			cumStep = cumStep.copyOf(cumStep.size * 2)
		}
		rawIdx[size] = idx
		cumStep[size] = cumY
		size++
	}

	fun at(ri: Int): Double {
		var res = 0.0
		for (k in 0 until size) {
			if (rawIdx[k] <= ri) res = cumStep[k] else break
		}
		return res
	}
}

/** Reusable per-stream filter scratch (`~3.3 MiB` at `limit = 12,041`, max array `376.30 KiB < 512 KiB`). */
internal class FilterScratch(val limit: Int) {
	val zp = ZpFilterScratch(limit)
	val work4A = DoubleArray(limit * 4)
	val work4B = DoubleArray(limit * 4)
	val work3A = DoubleArray(limit * 3)
	val work3B = DoubleArray(limit * 3)
	val work3C = DoubleArray(limit * 3)
	val chunkIn = DoubleArray(limit * 4)
	val chunkOut = DoubleArray(limit * 4)
	val chunkT = DoubleArray(limit)
	val quatValid = BooleanArray(limit)
	val accelValid = BooleanArray(limit)
	val qFiltValid = BooleanArray(limit)
	val aFiltValid = BooleanArray(limit)
	val derivObs = BooleanArray(limit)
	val derivFilt = BooleanArray(limit)
	val hmdRi = IntArray(limit)
}

/** Shared filter scratch and worker-owned output storage for [LiveSwapMonitor]. Only [PreprocessedStream.n] entries are live. */
internal class IdentificationScratch(val limit: Int = SharedRawPoseRing.CAP) {
	val filter = FilterScratch(limit)
	val zp: ZpFilterScratch get() = filter.zp
	val work4A: DoubleArray get() = filter.work4A
	val work4B: DoubleArray get() = filter.work4B
	val work3A: DoubleArray get() = filter.work3A
	val work3B: DoubleArray get() = filter.work3B
	val work3C: DoubleArray get() = filter.work3C
	val chunkIn: DoubleArray get() = filter.chunkIn
	val chunkOut: DoubleArray get() = filter.chunkOut
	val chunkT: DoubleArray get() = filter.chunkT
	val quatValid: BooleanArray get() = filter.quatValid
	val accelValid: BooleanArray get() = filter.accelValid

	val hmdPosOut = FloatArray(limit * 3)
	val hmdVelOut = FloatArray(limit * 3)
	val hmdAccOut = FloatArray(limit * 3)
	val hmdQuatOut = FloatArray(limit * 4)
	val hmdWOut = FloatArray(limit * 3)
	val hmdAlphaOut = FloatArray(limit * 3)
	val ctrlPosOut = Array(2) { FloatArray(limit * 3) }
	val ctrlAccOut = Array(2) { FloatArray(limit * 3) }
	val qFilt = Array(MAX_BODY_SLOTS) { FloatArray(limit * 4) }
	val wFilt = Array(MAX_BODY_SLOTS) { FloatArray(limit * 3) }
	val alphaFilt = Array(MAX_BODY_SLOTS) { FloatArray(limit * 3) }
	val aFilt = Array(MAX_BODY_SLOTS) { FloatArray(limit * 3) }
	val qOk = Array(MAX_BODY_SLOTS) { BooleanArray(limit) }
	val aOk = Array(MAX_BODY_SLOTS) { BooleanArray(limit) }
}

internal class UniformTimeGrid(
	val nU: Int,
	val dt: Double,
	val t0Raw: Double,
	val tU: DoubleArray,
	val nearIdx: IntArray,
	val binStart: IntArray,
	val binEnd: IntArray,
	val gapOk: BooleanArray,
	val bridgeOk: BooleanArray,
)

internal class HmdPreprocessResult(
	val pos: FloatArray,
	val vel: FloatArray,
	val acc: FloatArray,
	val quat: FloatArray,
	val w: FloatArray,
	val alpha: FloatArray,
	val ok: BooleanArray,
	val posRaw: FloatArray?,
	val quatRaw: FloatArray?,
	val filtOk: BooleanArray?,
)

// -----------------------------------------------------------------------
// DSP helpers (moved from UnifiedCalibrationSolver.kt)
// -----------------------------------------------------------------------

internal fun UnifiedCalibrationSolver.buildKWorldOnMat3(
	r: DoubleArray,
	rOff: Int,
	wx: Double,
	wy: Double,
	wz: Double,
	ax: Double,
	ay: Double,
	az: Double,
	out9: DoubleArray,
	outOff: Int,
) {
	// K_w = [alpha]_x + [omega]_x^2
	val kw0 = -(wy * wy + wz * wz)
	val kw1 = -az + wx * wy
	val kw2 = ay + wx * wz
	val kw3 = az + wx * wy
	val kw4 = -(wx * wx + wz * wz)
	val kw5 = -ax + wy * wz
	val kw6 = -ay + wx * wz
	val kw7 = ax + wy * wz
	val kw8 = -(wx * wx + wy * wy)
	val r0 = r[rOff + 0]
	val r1 = r[rOff + 1]
	val r2 = r[rOff + 2]
	val r3 = r[rOff + 3]
	val r4 = r[rOff + 4]
	val r5 = r[rOff + 5]
	val r6 = r[rOff + 6]
	val r7 = r[rOff + 7]
	val r8 = r[rOff + 8]
	out9[outOff + 0] = kw0 * r0 + kw1 * r3 + kw2 * r6
	out9[outOff + 1] = kw0 * r1 + kw1 * r4 + kw2 * r7
	out9[outOff + 2] = kw0 * r2 + kw1 * r5 + kw2 * r8
	out9[outOff + 3] = kw3 * r0 + kw4 * r3 + kw5 * r6
	out9[outOff + 4] = kw3 * r1 + kw4 * r4 + kw5 * r7
	out9[outOff + 5] = kw3 * r2 + kw4 * r5 + kw5 * r8
	out9[outOff + 6] = kw6 * r0 + kw7 * r3 + kw8 * r6
	out9[outOff + 7] = kw6 * r1 + kw7 * r4 + kw8 * r7
	out9[outOff + 8] = kw6 * r2 + kw7 * r5 + kw8 * r8
}

internal fun UnifiedCalibrationSolver.zeroPhaseFilterChunks(
	x: DoubleArray,
	n: Int,
	d: Int,
	t: DoubleArray,
	valid: BooleanArray,
	tauS: Double,
	scratch: ZpFilterScratch,
	out: DoubleArray,
	chunkIn: DoubleArray,
	chunkOut: DoubleArray,
	chunkT: DoubleArray,
	pacer: CooperativePacer?,
) {
	if (x !== out) System.arraycopy(x, 0, out, 0, n * d)
	var i = 0
	while (i < n) {
		if (!valid[i]) {
			i++
			continue
		}
		var j = i
		while (j < n && valid[j]) j++
		val len = j - i
		if (len >= MIN_FILTER_RUN) {
			System.arraycopy(t, i, chunkT, 0, len)
			System.arraycopy(x, i * d, chunkIn, 0, len * d)
			if (!DspFilters.zpFiltFiltExact(
					x = chunkIn,
					n = len,
					d = d,
					t = chunkT,
					tauS = tauS,
					zeta = 0.7071067811865476,
					gapResetS = GAP_RESET_S,
					out = chunkOut,
					scratch = scratch,
					pacer = pacer,
				)
			) {
				throw java.util.concurrent.CancellationException()
			}
			System.arraycopy(chunkOut, 0, out, i * d, len * d)
		}
		i = j
	}
}

internal fun UnifiedCalibrationSolver.zeroPhaseSvf4Chunks3(
	x: DoubleArray,
	n: Int,
	t: DoubleArray,
	valid: BooleanArray,
	fcHz: Double,
	scratch: ZpFilterScratch,
	outFilt: DoubleArray?,
	outD2: DoubleArray?,
	chunkIn: DoubleArray,
	chunkOut: DoubleArray?,
	chunkD2: DoubleArray?,
	chunkT: DoubleArray,
	pacer: CooperativePacer?,
) {
	outFilt?.fill(0.0, 0, n * 3)
	outD2?.fill(0.0, 0, n * 3)
	var i = 0
	while (i < n) {
		if (!valid[i]) {
			i++
			continue
		}
		var j = i
		while (j < n && valid[j]) j++
		val len = j - i
		if (len >= MIN_FILTER_RUN) {
			System.arraycopy(t, i, chunkT, 0, len)
			System.arraycopy(x, i * 3, chunkIn, 0, len * 3)
			if (!DspFilters.zpSvf4AndAccel(
					x = chunkIn,
					n = len,
					d = 3,
					t = chunkT,
					fcHz = fcHz,
					gapResetS = GAP_RESET_S,
					outFilt = chunkOut,
					outD2 = chunkD2,
					scratch = scratch,
					pacer = pacer,
				)
			) {
				throw java.util.concurrent.CancellationException()
			}
			if (outFilt != null && chunkOut != null) {
				System.arraycopy(chunkOut, 0, outFilt, i * 3, len * 3)
			}
			if (outD2 != null && chunkD2 != null) {
				System.arraycopy(chunkD2, 0, outD2, i * 3, len * 3)
			}
		} else if (outFilt != null) {
			System.arraycopy(x, i * 3, outFilt, i * 3, len * 3)
		}
		i = j
	}
}

internal fun UnifiedCalibrationSolver.zeroPhaseButter2Chunks3(
	x: DoubleArray,
	n: Int,
	t: DoubleArray,
	valid: BooleanArray,
	fcHz: Double,
	scratch: ZpFilterScratch,
	outFilt: DoubleArray?,
	outD2: DoubleArray?,
	chunkIn: DoubleArray,
	chunkOut: DoubleArray,
	chunkD2: DoubleArray?,
	chunkT: DoubleArray,
	pacer: CooperativePacer?,
	passes: Int = 1,
) {
	outFilt?.fill(0.0, 0, n * 3)
	outD2?.fill(0.0, 0, n * 3)
	val tauS = 1.0 / (2.0 * PI * fcHz)
	val nPasses = max(1, passes)
	var i = 0
	while (i < n) {
		if (!valid[i]) {
			i++
			continue
		}
		var j = i
		while (j < n && valid[j]) j++
		val len = j - i
		if (len >= MIN_FILTER_RUN) {
			System.arraycopy(t, i, chunkT, 0, len)
			System.arraycopy(x, i * 3, chunkIn, 0, len * 3)
			val pass1 = if (nPasses > 1) {
				scratch.ensureSlice(len, 3, needD2 = false)
				scratch.pass1Slice
			} else {
				chunkOut
			}
			for (p in 0 until nPasses) {
				val rem = nPasses - 1 - p
				val dst = if ((rem and 1) == 0) chunkOut else pass1
				val src = if (p == 0) {
					chunkIn
				} else if (dst === chunkOut) {
					pass1
				} else {
					chunkOut
				}
				if (!DspFilters.zpFiltFiltExact(
						x = src,
						n = len,
						d = 3,
						t = chunkT,
						tauS = tauS,
						zeta = DspFilters.ZETA_BUTTER2,
						gapResetS = GAP_RESET_S,
						out = dst,
						scratch = scratch,
						pacer = pacer,
					)
				) {
					throw java.util.concurrent.CancellationException()
				}
			}
			if (outFilt != null) {
				System.arraycopy(chunkOut, 0, outFilt, i * 3, len * 3)
			}
			if (outD2 != null && chunkD2 != null) {
				DspFilters.centralDiff2NonUniform(
					y = chunkOut,
					n = len,
					d = 3,
					t = chunkT,
					gapResetS = GAP_RESET_S,
					outD2 = chunkD2,
				)
				System.arraycopy(chunkD2, 0, outD2, i * 3, len * 3)
			}
		} else if (outFilt != null) {
			System.arraycopy(x, i * 3, outFilt, i * 3, len * 3)
		}
		i = j
	}
}

// Central differences inside a run, one-sided at its two ends. A singleton
// contributes no derivative. Never cross an invalid sample to find a neighbor.
private inline fun differentiate(n: Int, valid: BooleanArray, dt: Double, emit: (Int, Int, Int, Double) -> Unit) {
	val rate = 1.0 / dt
	for (i in 0 until n) {
		if (!valid[i]) continue
		val left = if (i > 0 && valid[i - 1]) i - 1 else i
		val right = if (i + 1 < n && valid[i + 1]) i + 1 else i
		if (right > left) emit(i, left, right, rate / (right - left))
	}
}

internal fun UnifiedCalibrationSolver.omegaWorldFromQuats(q: DoubleArray, n: Int, dt: Double, out: DoubleArray, valid: BooleanArray) {
	out.fill(0.0, 0, n * 3)
	val a = DoubleArray(9)
	val b = DoubleArray(9)
	val rotation = DoubleArray(9)
	val vector = DoubleArray(3)
	differentiate(n, valid, dt) { i, left, right, scale ->
		val l = left * 4
		val r = right * 4
		IkMath.quatToMat3(q[l], q[l + 1], q[l + 2], q[l + 3], a, 0)
		IkMath.quatToMat3(q[r], q[r + 1], q[r + 2], q[r + 3], b, 0)
		IkMath.mat3MulTransB(b, 0, a, 0, rotation, 0)
		IkMath.so3Log(rotation, 0, vector, 0)
		for (j in 0..2) out[3 * i + j] = vector[j] * scale
	}
}

internal fun UnifiedCalibrationSolver.uniformGrad(src: DoubleArray, n: Int, d: Int, dt: Double, out: DoubleArray, valid: BooleanArray) {
	out.fill(0.0, 0, n * d)
	differentiate(n, valid, dt) { i, left, right, scale ->
		for (j in 0 until d) out[i * d + j] = (src[right * d + j] - src[left * d + j]) * scale
	}
}

// -----------------------------------------------------------------------
// Interior <= 0.15 s flicker bridge & < 12-sample island guard (Bug #3)
// -----------------------------------------------------------------------

private fun clearShortFilterIslands(
	filtValidU: BooleanArray,
	observedOk: BooleanArray,
	nU: Int,
	minRun: Int = MIN_FILTER_RUN,
) {
	var i = 0
	while (i < nU) {
		if (!filtValidU[i]) {
			i++
			continue
		}
		var j = i
		while (j < nU && filtValidU[j]) j++
		if (j - i < minRun) {
			for (g in i until j) {
				filtValidU[g] = false
				observedOk[g] = false
			}
		}
		i = j
	}
}

private fun canBridgeInteriorGap(
	u: Int,
	v: Int,
	nU: Int,
	tU: DoubleArray,
	gapOk: BooleanArray,
	extraGate: BooleanArray?,
	gapResetS: Double,
): Boolean {
	if (u <= 0 || v >= nU) return false
	if (tU[v] - tU[u - 1] > gapResetS + 1e-9) return false
	for (g in u until v) {
		if (!gapOk[g]) return false
		if (extraGate != null && !extraGate[g]) return false
	}
	return true
}

/**
 * Builds derivative observation mask excluding bridged interior frames (`!observedOk`) AND their
 * immediate endpoints so linear/SLERP bridge chord slopes and C^1 kinks never enter derivatives.
 */
private fun fillDerivObservedMask(
	observedOk: BooleanArray,
	filtValidU: BooleanArray,
	nU: Int,
	derivObsOut: BooleanArray,
) {
	for (u in 0 until nU) {
		val adjBridged = (u > 0 && filtValidU[u - 1] && !observedOk[u - 1]) ||
			(u + 1 < nU && filtValidU[u + 1] && !observedOk[u + 1])
		derivObsOut[u] = observedOk[u] && !adjBridged
	}
	for (i in 0 until nU) {
		if (!derivObsOut[i]) continue
		val hasPrev = i > 0 && derivObsOut[i - 1]
		val hasNext = i + 1 < nU && derivObsOut[i + 1]
		if (!hasPrev && !hasNext) derivObsOut[i] = false
	}
}

/** Shortest-hemisphere SLERP bridge for interior `<= 0.15 s` quaternion gaps, keeping `observedOk` untouched. */
private fun bridgeQuatFlickerRuns(
	q: DoubleArray,
	observedOk: BooleanArray,
	filtValidU: BooleanArray,
	tU: DoubleArray,
	bridgeOk: BooleanArray,
	nU: Int,
	gapResetS: Double,
	maxDotMin: Double = SNAP_DOT_MIN,
) {
	System.arraycopy(observedOk, 0, filtValidU, 0, nU)
	var u = 0
	while (u < nU) {
		if (observedOk[u]) {
			u++
			continue
		}
		var v = u
		while (v < nU && !observedOk[v]) v++
		if (canBridgeInteriorGap(u, v, nU, tU, bridgeOk, null, gapResetS)) {
			val p0 = (u - 1) * 4
			val p1 = v * 4
			val q0x = q[p0 + 0]
			val q0y = q[p0 + 1]
			val q0z = q[p0 + 2]
			val q0w = q[p0 + 3]
			val q1x = q[p1 + 0]
			val q1y = q[p1 + 1]
			val q1z = q[p1 + 2]
			val q1w = q[p1 + 3]
			val dot = q0x * q1x + q0y * q1y + q0z * q1z + q0w * q1w
			if (abs(dot) >= maxDotMin) {
				val t0 = tU[u - 1]
				val dtSpan = tU[v] - t0
				val invSpan = if (dtSpan > 1e-9) 1.0 / dtSpan else 1.0 / (v - u + 1).toDouble()
				for (g in u until v) {
					val alpha = (if (dtSpan > 1e-9) (tU[g] - t0) * invSpan else (g - (u - 1)).toDouble() * invSpan).coerceIn(0.0, 1.0)
					slerpUnitQuatInto(q0x, q0y, q0z, q0w, q1x, q1y, q1z, q1w, alpha, q, g * 4)
					filtValidU[g] = true
				}
			}
		}
		u = v
	}
}

/** Linear bridge for interior `<= 0.15 s` 3D vector gaps (accel / HMD pos / deriv), keeping `observedOk` untouched. */
private fun bridgeVec3FlickerRuns(
	vec3: DoubleArray,
	observedOk: BooleanArray,
	filtValidU: BooleanArray,
	tU: DoubleArray,
	bridgeOk: BooleanArray,
	extraGate: BooleanArray?,
	nU: Int,
	gapResetS: Double,
	maxJumpM: Double = Double.POSITIVE_INFINITY,
) {
	System.arraycopy(observedOk, 0, filtValidU, 0, nU)
	val maxJumpSq = if (maxJumpM.isFinite()) maxJumpM * maxJumpM else Double.POSITIVE_INFINITY
	var u = 0
	while (u < nU) {
		if (observedOk[u]) {
			u++
			continue
		}
		var v = u
		while (v < nU && !observedOk[v]) v++
		if (canBridgeInteriorGap(u, v, nU, tU, bridgeOk, extraGate, gapResetS)) {
			val p0 = (u - 1) * 3
			val p1 = v * 3
			val dx = vec3[p1 + 0] - vec3[p0 + 0]
			val dy = vec3[p1 + 1] - vec3[p0 + 1]
			val dz = vec3[p1 + 2] - vec3[p0 + 2]
			if (!maxJumpSq.isFinite() || dx * dx + dy * dy + dz * dz <= maxJumpSq) {
				val t0 = tU[u - 1]
				val dtSpan = tU[v] - t0
				val invSpan = if (dtSpan > 1e-9) 1.0 / dtSpan else 1.0 / (v - u + 1).toDouble()
				for (g in u until v) {
					val alpha = (if (dtSpan > 1e-9) (tU[g] - t0) * invSpan else (g - (u - 1)).toDouble() * invSpan).coerceIn(0.0, 1.0)
					vec3[g * 3 + 0] = vec3[p0 + 0] + alpha * dx
					vec3[g * 3 + 1] = vec3[p0 + 1] + alpha * dy
					vec3[g * 3 + 2] = vec3[p0 + 2] + alpha * dz
					filtValidU[g] = true
				}
			}
		}
		u = v
	}
}

// -----------------------------------------------------------------------
// HMD uninitialized, startup prefix & Guardian vertical-step / splice detection
// -----------------------------------------------------------------------

internal fun UnifiedCalibrationSolver.computeMaxHmdNorm(input: CaptureInput): Double {
	var maxNorm2 = 0.0
	for (i in 0 until input.nFrames) {
		val px = input.hmdPos[i * 3 + 0].toDouble()
		val py = input.hmdPos[i * 3 + 1].toDouble()
		val pz = input.hmdPos[i * 3 + 2].toDouble()
		if (isFiniteXYZD(px, py, pz)) {
			val n2 = px * px + py * py + pz * pz
			if (n2 > maxNorm2) maxNorm2 = n2
		}
	}
	return sqrt(maxNorm2)
}

internal fun UnifiedCalibrationSolver.isHmdFrameUninitialized(input: CaptureInput, ri: Int, maxHmdNorm: Double): Boolean {
	val px = input.hmdPos[ri * 3 + 0].toDouble()
	val py = input.hmdPos[ri * 3 + 1].toDouble()
	val pz = input.hmdPos[ri * 3 + 2].toDouble()
	if (!isFiniteXYZD(px, py, pz)) return true
	return maxHmdNorm > 0.25 && abs(px) < 1e-6 && abs(py) < 1e-6 && abs(pz) < 1e-6
}

private fun UnifiedCalibrationSolver.isHmdRawValid(input: CaptureInput, ri: Int, maxHmdNorm: Double): Boolean {
	if (isHmdFrameUninitialized(input, ri, maxHmdNorm)) return false
	val off = ri * 4
	val qx = input.hmdRot[off + 0].toDouble()
	val qy = input.hmdRot[off + 1].toDouble()
	val qz = input.hmdRot[off + 2].toDouble()
	val qw = input.hmdRot[off + 3].toDouble()
	return isFiniteNonZeroQuat4D(qx, qy, qz, qw)
}

private fun UnifiedCalibrationSolver.buildStartupUninitializedImuMask(
	input: CaptureInput,
	activeSlots: IntArray,
	rawIdxForSlot: IntArray,
	maxHmdNorm: Double,
): BooleanArray {
	val nRaw = input.nFrames
	val uninitMask = BooleanArray(nRaw)
	if (activeSlots.size < 3 || nRaw < 2) return uninitMask
	val qStride = input.kSlots * 4
	var prefixEnd = 0
	var hmdWasUninit = false
	while (prefixEnd < nRaw) {
		if (isHmdFrameUninitialized(input, prefixEnd, maxHmdNorm)) hmdWasUninit = true
		var identCnt = 0
		for (kSlot in activeSlots) {
			val bi = rawIdxForSlot[kSlot]
			if (!isSlotConnectedRaw(input, prefixEnd, bi)) continue
			val o = prefixEnd * qStride + bi * 4
			if (isIdentityQuat(input.qRaw[o].toDouble(), input.qRaw[o + 1].toDouble(), input.qRaw[o + 2].toDouble(), input.qRaw[o + 3].toDouble())) {
				identCnt++
			}
		}
		if (identCnt >= 3) prefixEnd++ else break
	}
	if (prefixEnd <= 0 || prefixEnd >= nRaw) return uninitMask
	var jumpCnt = 0
	for (kSlot in activeSlots) {
		val bi = rawIdxForSlot[kSlot]
		var sEnd = 0
		var hadIdent = false
		while (sEnd < nRaw) {
			if (!isSlotConnectedRaw(input, sEnd, bi)) {
				sEnd++
				continue
			}
			val o = sEnd * qStride + bi * 4
			if (isIdentityQuat(input.qRaw[o].toDouble(), input.qRaw[o + 1].toDouble(), input.qRaw[o + 2].toDouble(), input.qRaw[o + 3].toDouble())) {
				hadIdent = true
				sEnd++
			} else {
				break
			}
		}
		if (!hadIdent || sEnd <= 0 || sEnd >= nRaw) continue
		val riCheckEnd = min(nRaw - 1, sEnd + 4)
		var jumped = false
		for (ri1 in sEnd..riCheckEnd) {
			if (!isSlotConnectedRaw(input, ri1, bi)) continue
			val o1 = ri1 * qStride + bi * 4
			val bx = input.qRaw[o1 + 0].toDouble()
			val by = input.qRaw[o1 + 1].toDouble()
			val bz = input.qRaw[o1 + 2].toDouble()
			val bw = input.qRaw[o1 + 3].toDouble()
			val dotI = if (isSlotConnectedRaw(input, ri1 - 1, bi)) {
				val o0 = (ri1 - 1) * qStride + bi * 4
				quatAbsDot(
					input.qRaw[o0 + 0].toDouble(),
					input.qRaw[o0 + 1].toDouble(),
					input.qRaw[o0 + 2].toDouble(),
					input.qRaw[o0 + 3].toDouble(),
					bx,
					by,
					bz,
					bw,
				)
			} else if (ri1 == sEnd) {
				quatAbsDot(0.0, 0.0, 0.0, 1.0, bx, by, bz, bw)
			} else {
				continue
			}
			if (dotI >= 0.0 && dotI < CONNECT_JUMP_DOT_MIN) {
				jumped = true
				break
			}
		}
		if (jumped) jumpCnt++
	}
	if (jumpCnt >= 3 || hmdWasUninit) {
		for (i in 0 until prefixEnd) uninitMask[i] = true
	}
	return uninitMask
}

private fun maskPerSlotStartupIdentityPrefix(
	work4A: DoubleArray,
	okU: BooleanArray,
	nU: Int,
	hadGlobalUninit: Boolean,
) {
	var slotPrefixEnd = 0
	var hasUnmaskedIdent = false
	while (slotPrefixEnd < nU) {
		if (!okU[slotPrefixEnd]) {
			slotPrefixEnd++
			continue
		}
		val o = slotPrefixEnd * 4
		if (isIdentityQuat(work4A[o], work4A[o + 1], work4A[o + 2], work4A[o + 3])) {
			hasUnmaskedIdent = true
			slotPrefixEnd++
		} else {
			break
		}
	}
	if (!hasUnmaskedIdent || slotPrefixEnd <= 0 || slotPrefixEnd >= nU) return
	var slotConnectJump = hadGlobalUninit
	if (!slotConnectJump) {
		val checkEnd = min(nU - 1, slotPrefixEnd + 3)
		for (uj in slotPrefixEnd..checkEnd) {
			if (!okU[uj]) continue
			val cOff = uj * 4
			val dotStep = if (okU[uj - 1]) {
				val pOff = (uj - 1) * 4
				abs(
					work4A[pOff + 0] *
						work4A[cOff + 0] +
						work4A[pOff + 1] *
						work4A[cOff + 1] +
						work4A[pOff + 2] *
						work4A[cOff + 2] +
						work4A[pOff + 3] *
						work4A[cOff + 3],
				)
			} else if (uj == slotPrefixEnd) {
				abs(work4A[cOff + 3])
			} else {
				1.0
			}
			if (dotStep < CONNECT_JUMP_DOT_MIN) {
				slotConnectJump = true
				break
			}
		}
	}
	if (slotConnectJump) {
		for (u in 0 until slotPrefixEnd) okU[u] = false
	}
}

private fun UnifiedCalibrationSolver.detectHmdStepAndSpliceBreaks(
	input: CaptureInput,
	activeSlots: IntArray,
	rawIdxForSlot: IntArray,
	nearIdx: IntArray,
	tU: DoubleArray,
	trim: Int,
	maxHmdNorm: Double,
	uninitImuMask: BooleanArray,
	gapOk: BooleanArray,
	bridgeOk: BooleanArray,
	ySteps: SparseYSteps,
): ArrayList<Double> {
	val nRaw = input.nFrames
	val nU = nearIdx.size
	var cumStepY = 0.0
	var lastFinIdx = -1
	var lastFinX = 0.0
	var lastFinY = 0.0
	var lastFinZ = 0.0
	val preMedBuf = DoubleArray(5)
	val postMedBuf = DoubleArray(5)
	for (i in 0 until nRaw) {
		if (!isHmdFrameUninitialized(input, i, maxHmdNorm)) {
			val px = input.hmdPos[i * 3 + 0].toDouble()
			val py = input.hmdPos[i * 3 + 1].toDouble()
			val pz = input.hmdPos[i * 3 + 2].toDouble()
			if (lastFinIdx >= 0) {
				val dtStep = input.tSec[i] - input.tSec[lastFinIdx]
				val dyStep = py - lastFinY
				val dxzStep = hypot(px - lastFinX, pz - lastFinZ)
				if (dtStep in 1e-6..0.10 && abs(dyStep) > 0.12 && dxzStep < 0.08) {
					var nPre = 0
					var p = lastFinIdx
					while (p >= 0 && nPre < 5 && (input.tSec[lastFinIdx] - input.tSec[p]) <= 0.15) {
						if (!isHmdFrameUninitialized(input, p, maxHmdNorm)) {
							preMedBuf[nPre++] = input.hmdPos[p * 3 + 1].toDouble()
						}
						p--
					}
					var nPost = 0
					var q = i
					while (q < nRaw && nPost < 5 && (input.tSec[q] - input.tSec[i]) <= 0.15) {
						if (!isHmdFrameUninitialized(input, q, maxHmdNorm)) {
							postMedBuf[nPost++] = input.hmdPos[q * 3 + 1].toDouble()
						}
						q++
					}
					if (nPre >= 2 && nPost >= 2) {
						val mPre = IkMath.medianInPlace(preMedBuf, nPre)
						val mPost = IkMath.medianInPlace(postMedBuf, nPost)
						if (abs(mPost - mPre) > 0.12) {
							cumStepY += dyStep
							ySteps.add(i, cumStepY)
						}
					}
				}
			}
			lastFinIdx = i
			lastFinX = px
			lastFinY = py
			lastFinZ = pz
		}
	}

	val spliceBreaksList = ArrayList<Double>(2)
	val qStride = input.kSlots * 4
	for (u in 1 until nU) {
		if (!gapOk[u] || !gapOk[u - 1]) continue
		val ri0 = nearIdx[u - 1]
		val ri1 = nearIdx[u]
		val isStartupConnect = isHmdFrameUninitialized(input, ri0, maxHmdNorm) ||
			isHmdFrameUninitialized(input, ri1, maxHmdNorm) ||
			uninitImuMask[ri0] ||
			uninitImuMask[ri1]
		val dx = input.hmdPos[ri1 * 3 + 0].toDouble() - input.hmdPos[ri0 * 3 + 0].toDouble()
		val dz = input.hmdPos[ri1 * 3 + 2].toDouble() - input.hmdPos[ri0 * 3 + 2].toDouble()
		val dHmdXz = if (dx.isFinite() && dz.isFinite()) hypot(dx, dz) else 0.0
		val dotH = quatAbsDot(
			input.hmdRot[ri0 * 4 + 0].toDouble(),
			input.hmdRot[ri0 * 4 + 1].toDouble(),
			input.hmdRot[ri0 * 4 + 2].toDouble(),
			input.hmdRot[ri0 * 4 + 3].toDouble(),
			input.hmdRot[ri1 * 4 + 0].toDouble(),
			input.hmdRot[ri1 * 4 + 1].toDouble(),
			input.hmdRot[ri1 * 4 + 2].toDouble(),
			input.hmdRot[ri1 * 4 + 3].toDouble(),
		)
		val rotJump = dotH >= 0.0 && dotH < HMD_ROT_JUMP_DOT_MIN
		if (dHmdXz > 0.12 || rotJump) {
			gapOk[u - 1] = false
			gapOk[u] = false
			bridgeOk[u - 1] = false
			bridgeOk[u] = false
		}
		if (!isStartupConnect && dHmdXz > 0.10) {
			var imuJumpCnt = 0
			for (kSlot in activeSlots) {
				val bi = rawIdxForSlot[kSlot]
				if (!isSlotConnectedRaw(input, ri0, bi) || !isSlotConnectedRaw(input, ri1, bi)) continue
				val o0 = ri0 * qStride + bi * 4
				val o1 = ri1 * qStride + bi * 4
				val dotI = quatAbsDot(
					input.qRaw[o0 + 0].toDouble(),
					input.qRaw[o0 + 1].toDouble(),
					input.qRaw[o0 + 2].toDouble(),
					input.qRaw[o0 + 3].toDouble(),
					input.qRaw[o1 + 0].toDouble(),
					input.qRaw[o1 + 1].toDouble(),
					input.qRaw[o1 + 2].toDouble(),
					input.qRaw[o1 + 3].toDouble(),
				)
				if (dotI >= 0.0 && dotI < CONNECT_JUMP_DOT_MIN) imuJumpCnt++
			}
			if (imuJumpCnt >= 3) {
				gapOk[u - 1] = false
				gapOk[u] = false
				bridgeOk[u - 1] = false
				bridgeOk[u] = false
				val tBreak = tU[u] - tU[trim]
				if (tBreak > 0.0 && (spliceBreaksList.isEmpty() || (tBreak - spliceBreaksList.last()) >= 0.5) && spliceBreaksList.size < 2) {
					spliceBreaksList.add(tBreak)
				}
			}
		}
	}
	return spliceBreaksList
}

internal fun UnifiedCalibrationSolver.copyTrimFloat(src: DoubleArray, d: Int, trim: Int, nTrim: Int, out: FloatArray = FloatArray(nTrim * d)): FloatArray {
	for (i in 0 until nTrim) {
		val sOff = (trim + i) * d
		val dOff = i * d
		for (c in 0 until d) out[dOff + c] = src[sOff + c].toFloat()
	}
	return out
}

// -----------------------------------------------------------------------
// Controller preprocessing (C3 freeze onset + jump despiker + pinned ABI)
// -----------------------------------------------------------------------

internal fun UnifiedCalibrationSolver.prepCtrlPos(
	tRaw: DoubleArray,
	tU: DoubleArray,
	nearIdx: IntArray,
	gapOk: BooleanArray,
	yStepCorr: DoubleArray,
	hh: BooleanArray,
	hp: FloatArray,
	hmdPosRaw: FloatArray,
	hmdPosTrim: FloatArray,
	trim: Int,
	nTrim: Int,
	fsWork: Double,
	work3A: DoubleArray,
	validU: BooleanArray,
	filtValidU: BooleanArray,
	coresetValidU: BooleanArray,
): Boolean = prepCtrlPosCore(
	tRaw = tRaw,
	nRaw = tRaw.size,
	t0Raw = if (tRaw.isNotEmpty()) tRaw[0] else 0.0,
	tU = tU,
	nearIdx = nearIdx,
	binStart = null,
	binEnd = null,
	ctrlRiOut = null,
	gapOk = gapOk,
	yStepArray = yStepCorr,
	ySteps = null,
	hh = hh,
	hp = hp,
	hmdPosRaw = hmdPosRaw,
	hmdPosTrim = hmdPosTrim,
	trim = trim,
	nTrim = nTrim,
	fsWork = fsWork,
	work3A = work3A,
	validU = validU,
	filtValidU = filtValidU,
	coresetValidU = coresetValidU,
)

/** Pre-resample validity & quaternion step-jump scan on raw controller hand rotations. */
private fun buildRawCtrlRotFlags(
	tRaw: DoubleArray,
	nRaw: Int,
	hhr: BooleanArray,
	hr: FloatArray,
	rawOk: BooleanArray,
	rawJump: BooleanArray,
) {
	var prevOk = -1
	var qx0 = 0.0
	var qy0 = 0.0
	var qz0 = 0.0
	var qw0 = 1.0
	for (ri in 0 until nRaw) {
		if (ri >= hhr.size || !hhr[ri] || ri * 4 + 3 >= hr.size) continue
		var qx = hr[ri * 4 + 0].toDouble()
		var qy = hr[ri * 4 + 1].toDouble()
		var qz = hr[ri * 4 + 2].toDouble()
		var qw = hr[ri * 4 + 3].toDouble()
		if (!isFiniteNonZeroQuat4D(qx, qy, qz, qw)) continue
		val inv = 1.0 / sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
		qx *= inv
		qy *= inv
		qz *= inv
		qw *= inv
		rawOk[ri] = true
		if (prevOk >= 0) {
			val dtRaw = tRaw[ri] - tRaw[prevOk]
			if (dtRaw > 0.0 && dtRaw <= UnifiedCalibrationSolver.GAP_RESET_S) {
				// Scale angular cap with actual raw dt so fast wrist flicks across 0.06-0.15 s drops pass.
				val maxDeg = min(179.0, max(35.0, 1800.0 * dtRaw))
				val dotMin = cos(maxDeg * PI / 360.0)
				if (abs(qx0 * qx + qy0 * qy + qz0 * qz + qw0 * qw) < dotMin) {
					rawJump[ri] = true
				}
			}
		}
		prevOk = ri
		qx0 = qx
		qy0 = qy
		qz0 = qz
		qw0 = qw
	}
}

/** Pre-resample optical freeze & step-jump scan on raw unshifted controller positions. */
private fun buildRawCtrlPosFlags(
	tRaw: DoubleArray,
	rawCount: Int,
	hh: BooleanArray,
	hp: FloatArray,
	yStepArray: DoubleArray?,
	ySteps: SparseYSteps?,
	rawOk: BooleanArray,
	rawJump: BooleanArray,
	rawLongFreeze: BooleanArray,
) {
	var prevOk = -1
	var freezeStartT = 0.0
	var freezeStartIdx = -1
	var freezeActive = false
	var sawFreezeSinceGood = false
	var prevX = 0.0
	var prevY = 0.0
	var prevZ = 0.0
	for (ri in 0 until rawCount) {
		if (ri >= hh.size || !hh[ri] || ri * 3 + 2 >= hp.size) {
			freezeActive = false
			continue
		}
		val yStep = yStepArray?.get(ri) ?: ySteps?.at(ri) ?: 0.0
		val x = hp[ri * 3 + 0].toDouble()
		val y = hp[ri * 3 + 1].toDouble() - yStep
		val z = hp[ri * 3 + 2].toDouble()
		if (!isFiniteXYZD(x, y, z)) {
			freezeActive = false
			continue
		}
		rawOk[ri] = true
		if (prevOk >= 0) {
			val dx = x - prevX
			val dy = y - prevY
			val dz = z - prevZ
			val d = sqrt(dx * dx + dy * dy + dz * dz)
			val dtRaw = tRaw[ri] - tRaw[prevOk]
			if (d < 1e-7) {
				if (!freezeActive) {
					freezeActive = true
					freezeStartT = tRaw[prevOk]
					freezeStartIdx = prevOk
				}
				if (tRaw[ri] - freezeStartT >= 0.15 - 1e-6) {
					sawFreezeSinceGood = true
					for (g in freezeStartIdx..ri) {
						if (g < rawCount) rawLongFreeze[g] = true
					}
					freezeStartIdx = ri
				}
			} else {
				freezeActive = false
			}
			var jumped = false
			if (dtRaw > 0.0) {
				val rawStepCap = if (dtRaw < 0.015) OPTICAL_POS_INTERP_CAP_M else max(0.14, 4.0 * dtRaw)
				val cap = if (sawFreezeSinceGood && dtRaw > 0.15) min(rawStepCap, 0.35) else rawStepCap
				if (d > cap) jumped = true
			}
			if (jumped) {
				rawJump[ri] = true
			}
		}
		prevOk = ri
		prevX = x
		prevY = y
		prevZ = z
		if (sawFreezeSinceGood && rawJump[ri]) {
			sawFreezeSinceGood = false
		}
	}
}

private fun UnifiedCalibrationSolver.prepCtrlPosCore(
	tRaw: DoubleArray,
	nRaw: Int = tRaw.size,
	t0Raw: Double,
	tU: DoubleArray,
	nearIdx: IntArray,
	binStart: IntArray?,
	binEnd: IntArray?,
	ctrlRiOut: IntArray?,
	gapOk: BooleanArray,
	yStepArray: DoubleArray?,
	ySteps: SparseYSteps?,
	hh: BooleanArray,
	hp: FloatArray,
	hmdPosRaw: FloatArray,
	hmdPosTrim: FloatArray,
	trim: Int,
	nTrim: Int,
	fsWork: Double,
	work3A: DoubleArray,
	validU: BooleanArray,
	filtValidU: BooleanArray,
	coresetValidU: BooleanArray,
	longFreezeOut: BooleanArray? = null,
	jumpOut: BooleanArray? = null,
): Boolean {
	val nU = tU.size
	val rawCount = min(nRaw, tRaw.size)
	val rawPosOk = BooleanArray(rawCount)
	val rawPosJump = BooleanArray(rawCount)
	val rawLongFreeze = BooleanArray(rawCount)
	buildRawCtrlPosFlags(tRaw, rawCount, hh, hp, yStepArray, ySteps, rawPosOk, rawPosJump, rawLongFreeze)
	val cc = BooleanArray(nU)
	val bracketRejU = BooleanArray(nU)
	var ccCnt = 0
	for (u in 0 until nU) {
		var ri = nearIdx[u]
		var found = ri < rawCount &&
			rawPosOk[ri] &&
			!rawPosJump[ri] &&
			isFiniteXYZD(
				hp[ri * 3 + 0].toDouble(),
				hp[ri * 3 + 1].toDouble(),
				hp[ri * 3 + 2].toDouble(),
			)
		if (!found && binStart != null && binEnd != null && gapOk[u]) {
			val targetT = t0Raw + tU[u]
			var bestRi = -1
			var bestDist = Double.POSITIVE_INFINITY
			for (cand in binStart[u] until binEnd[u]) {
				if (cand >= rawCount || !rawPosOk[cand] || rawPosJump[cand]) continue
				if (!IkMath.isFiniteXYZ(hp[cand * 3], hp[cand * 3 + 1], hp[cand * 3 + 2])) continue
				val d = abs(tRaw[cand] - targetT)
				if (d < bestDist) {
					bestDist = d
					bestRi = cand
				}
			}
			if (bestRi >= 0) {
				ri = bestRi
				found = true
			}
		}
		if (ctrlRiOut != null) ctrlRiOut[u] = ri
		if (found) {
			val yStep = yStepArray?.get(ri) ?: ySteps?.at(ri) ?: 0.0
			var cx = hp[ri * 3 + 0].toDouble()
			var cy = hp[ri * 3 + 1].toDouble() - yStep
			var cz = hp[ri * 3 + 2].toDouble()
			var rejectedJump = false
			var interpOk = true
			if (gapOk[u]) {
				val targetT = t0Raw + tU[u]
				if (abs(tRaw[ri] - targetT) > 1e-6) {
					var lo = nearIdx[u]
					if (tRaw[lo] > targetT && lo > 0) lo--
					val hi = lo + 1
					if (lo >= 0 &&
						hi < rawCount &&
						tRaw[lo] <= targetT &&
						targetT <= tRaw[hi] &&
						tRaw[hi] > tRaw[lo] &&
						(tRaw[hi] - tRaw[lo]) <= GAP_RESET_S &&
						rawPosOk[lo] &&
						rawPosOk[hi]
					) {
						interpOk = false
						val dtSeg = tRaw[hi] - tRaw[lo]
						val yLo = yStepArray?.get(lo) ?: ySteps?.at(lo) ?: 0.0
						val yHi = yStepArray?.get(hi) ?: ySteps?.at(hi) ?: 0.0
						val x0 = hp[lo * 3 + 0].toDouble()
						val y0 = hp[lo * 3 + 1].toDouble() - yLo
						val z0 = hp[lo * 3 + 2].toDouble()
						val x1 = hp[hi * 3 + 0].toDouble()
						val y1 = hp[hi * 3 + 1].toDouble() - yHi
						val z1 = hp[hi * 3 + 2].toDouble()
						val dx = x1 - x0
						val dy = y1 - y0
						val dz = z1 - z0
						if (yLo == yHi && isFiniteXYZD(x0, y0, z0) && isFiniteXYZD(x1, y1, z1)) {
							if (!rawPosJump[lo] && !rawPosJump[hi] && dx * dx + dy * dy + dz * dz <= opticalPosInterpCapSq(dtSeg)) {
								val alpha = ((targetT - tRaw[lo]) / dtSeg).coerceIn(0.0, 1.0)
								cx = x0 + alpha * dx
								cy = y0 + alpha * dy
								cz = z0 + alpha * dz
								interpOk = true
							} else {
								rejectedJump = true
							}
						} else {
							rejectedJump = true
						}
					}
				}
			}
			bracketRejU[u] = rejectedJump
			val fin = interpOk && !rejectedJump && isFiniteXYZD(cx, cy, cz)
			if (gapOk[u] && fin) {
				cc[u] = true
				ccCnt++
			}
			work3A[u * 3 + 0] = if (fin) cx else 0.0
			work3A[u * 3 + 1] = if (fin) cy else 0.0
			work3A[u * 3 + 2] = if (fin) cz else 0.0
		} else {
			work3A[u * 3 + 0] = 0.0
			work3A[u * 3 + 1] = 0.0
			work3A[u * 3 + 2] = 0.0
		}
	}
	if (ccCnt.toDouble() / nU.toDouble() <= 0.05) return false

	val jumpU = BooleanArray(nU)
	val freezeLongU = BooleanArray(nU)
	var runFreeze = 0
	var lastGoodU = -1
	var sawFreezeSinceLastGood = false
	var stableRun = 0
	for (u in 0 until nU) {
		val ri = ctrlRiOut?.get(u) ?: nearIdx[u]
		val dxPrev = if (u > 0) work3A[u * 3 + 0] - work3A[(u - 1) * 3 + 0] else 0.0
		val dyPrev = if (u > 0) work3A[u * 3 + 1] - work3A[(u - 1) * 3 + 1] else 0.0
		val dzPrev = if (u > 0) work3A[u * 3 + 2] - work3A[(u - 1) * 3 + 2] else 0.0
		val dpPrev = sqrt(dxPrev * dxPrev + dyPrev * dyPrev + dzPrev * dzPrev)
		if (u > 0 && cc[u] && cc[u - 1] && dpPrev < 1e-7) runFreeze++ else runFreeze = 0
		val frozen = runFreeze >= 3
		if (runFreeze == 3) {
			val fbLo = max(0, u - 2)
			for (fb in fbLo until u) validU[fb] = false
		}
		if ((ri in 0 until rawCount && rawLongFreeze[ri]) || runFreeze >= 6) {
			sawFreezeSinceLastGood = true
			if (runFreeze == 6) {
				val fbLo = max(0, u - 5)
				for (fb in fbLo..u) freezeLongU[fb] = true
			} else {
				freezeLongU[u] = true
			}
		}
		var jump = false
		if (lastGoodU >= 0) {
			val dtGood = tU[u] - tU[lastGoodU]
			if (dtGood > 0.0) {
				val gx = work3A[u * 3 + 0] - work3A[lastGoodU * 3 + 0]
				val gy = work3A[u * 3 + 1] - work3A[lastGoodU * 3 + 1]
				val gz = work3A[u * 3 + 2] - work3A[lastGoodU * 3 + 2]
				val maxJumpDist = if (sawFreezeSinceLastGood && dtGood > 0.15) {
					min(max(0.14, 4.0 * dtGood), 0.35)
				} else {
					max(0.14, 4.0 * dtGood)
				}
				if (sqrt(gx * gx + gy * gy + gz * gz) > maxJumpDist) jump = true
			}
		}
		var rawJump = false
		if (ri > 0 && ri < hh.size && ri * 3 + 2 < hp.size && hh[ri] && hh[ri - 1]) {
			val dtRaw = tRaw[ri] - tRaw[ri - 1]
			if (dtRaw > 0.0 && dtRaw < 0.015) {
				val rdx = hp[ri * 3 + 0] - hp[(ri - 1) * 3 + 0]
				val rdy = hp[ri * 3 + 1] - hp[(ri - 1) * 3 + 1]
				val rdz = hp[ri * 3 + 2] - hp[(ri - 1) * 3 + 2]
				if (rdx * rdx + rdy * rdy + rdz * rdz > 0.05f * 0.05f) rawJump = true
			}
		}
		if (!jump && (rawJump || bracketRejU[u])) jump = true
		val hOff = if (u in trim until trim + nTrim) (u - trim) * 3 else -1
		val hx = if (hOff >= 0) hmdPosTrim[hOff + 0].toDouble() else hmdPosRaw[ri * 3 + 0].toDouble()
		val hy = if (hOff >= 0) {
			hmdPosTrim[hOff + 1].toDouble()
		} else {
			hmdPosRaw[ri * 3 + 1].toDouble() - (yStepArray?.get(ri) ?: ySteps?.at(ri) ?: 0.0)
		}
		val hz = if (hOff >= 0) hmdPosTrim[hOff + 2].toDouble() else hmdPosRaw[ri * 3 + 2].toDouble()
		val rx = work3A[u * 3 + 0] - hx
		val ry = work3A[u * 3 + 1] - hy
		val rz = work3A[u * 3 + 2] - hz
		val reach = sqrt(rx * rx + ry * ry + rz * rz)
		val smoothLocal = cc[u] && !frozen && !rawJump && dpPrev <= 0.14 && reach > 0.08 && reach < 1.55
		if (sawFreezeSinceLastGood && jump && smoothLocal && lastGoodU >= 0 && (tU[u] - tU[lastGoodU]) > 0.50) {
			stableRun++
			if (stableRun >= 10) {
				jump = false
				stableRun = 0
			}
		} else {
			stableRun = 0
		}
		val isValid = cc[u] && !frozen && !jump && reach > 0.08 && reach < 1.55
		validU[u] = isValid
		jumpU[u] = jump
		if (isValid) {
			lastGoodU = u
			sawFreezeSinceLastGood = false
		}
	}
	val bridgeGap = max(8, (1.00 * fsWork).roundToInt())
	var prevFrzEnd = -1
	var fu = 0
	while (fu < nU) {
		if (!freezeLongU[fu]) {
			fu++
			continue
		}
		var fe = fu
		while (fe < nU && freezeLongU[fe]) fe++
		// Only expand cluster mask when a jump occurred nearby (never penalize noiseless static holds).
		val chkLo = max(0, fu - 2)
		val chkHi = min(nU - 1, fe + 4)
		var hasJump = false
		for (g in chkLo..chkHi) {
			if (jumpU[g]) {
				hasJump = true
				break
			}
		}
		if (hasJump) {
			val maskLo = if (prevFrzEnd >= 0 && fu - prevFrzEnd <= bridgeGap) {
				prevFrzEnd
			} else {
				fu
			}
			val maskHi = fe - 1
			for (g in maskLo..maskHi) validU[g] = false
			prevFrzEnd = fe
		}
		fu = fe
	}
	if (longFreezeOut != null) {
		for (i in 0 until nTrim) longFreezeOut[i] = freezeLongU[trim + i]
	}
	if (jumpOut != null) {
		for (i in 0 until nTrim) jumpOut[i] = jumpU[trim + i]
	}

	// Bridge short <= 4-frame invalid/teleport runs by linear interpolation strictly for zero-phase filtering.
	System.arraycopy(validU, 0, filtValidU, 0, nU)
	var u = 0
	while (u < nU) {
		if (validU[u] || filtValidU[u]) {
			u++
			continue
		}
		var v = u
		while (v < nU && !validU[v] && !filtValidU[v]) v++
		val gapLen = v - u
		val spanCont = if (gapLen <= 4 && u > 0 && v < nU) {
			val spanDt = tU[v] - tU[u - 1]
			val p0 = (u - 1) * 3
			val p1 = v * 3
			val ex = work3A[p1 + 0] - work3A[p0 + 0]
			val ey = work3A[p1 + 1] - work3A[p0 + 1]
			val ez = work3A[p1 + 2] - work3A[p0 + 2]
			val endDistSq = ex * ex + ey * ey + ez * ez
			// Distinguish transient 1-2 sample teleport spikes (clean endpoints stay close / on pre-gap
			// trajectory) from persistent <= 0.50 m step jumps where p(v) jumps away from p(u-1).
			val tightCap = if (u >= 2 && validU[u - 2]) {
				val dtPre = tU[u - 1] - tU[u - 2]
				val pm = (u - 2) * 3
				val vpx = if (dtPre > 1e-6) (work3A[p0 + 0] - work3A[pm + 0]) / dtPre else 0.0
				val vpy = if (dtPre > 1e-6) (work3A[p0 + 1] - work3A[pm + 1]) / dtPre else 0.0
				val vpz = if (dtPre > 1e-6) (work3A[p0 + 2] - work3A[pm + 2]) / dtPre else 0.0
				val rx = ex - vpx * spanDt
				val ry = ey - vpy * spanDt
				val rz = ez - vpz * spanDt
				spanDt <= GAP_RESET_S && endDistSq <= 0.14 * 0.14 && rx * rx + ry * ry + rz * rz <= 0.08 * 0.08
			} else {
				spanDt <= GAP_RESET_S && endDistSq <= 0.14 * 0.14
			}
			tightCap
		} else {
			false
		}
		// Bridge <= 4-frame gaps (including transient single-sample teleport glitches) strictly for
		// zero-phase filtering whenever the flanking clean endpoints remain physically continuous;
		// real persistent step jumps fail spanCont and remain unbridged. validU stays false on spikes.
		if (spanCont) {
			val p0 = (u - 1) * 3
			val p1 = v * 3
			val invSpan = 1.0 / (gapLen + 1).toDouble()
			for (g in u until v) {
				val alpha = (g - (u - 1)).toDouble() * invSpan
				work3A[g * 3 + 0] = work3A[p0 + 0] + alpha * (work3A[p1 + 0] - work3A[p0 + 0])
				work3A[g * 3 + 1] = work3A[p0 + 1] + alpha * (work3A[p1 + 1] - work3A[p0 + 1])
				work3A[g * 3 + 2] = work3A[p0 + 2] + alpha * (work3A[p1 + 2] - work3A[p0 + 2])
				filtValidU[g] = true
			}
		}
		u = v
	}

	// Exclude ~0.125 s around non-bridged tracking step jumps from coreset eligibility.
	System.arraycopy(validU, 0, coresetValidU, 0, nU)
	val padSamples = max(3, (0.125 * fsWork).roundToInt())
	for (idx in 0 until nU) {
		val isEdge = idx > 0 && (filtValidU[idx] != filtValidU[idx - 1])
		if ((jumpU[idx] && !filtValidU[idx]) || isEdge) {
			val lo = max(0, idx - padSamples)
			val hi = min(nU - 1, idx + padSamples)
			for (g in lo..hi) coresetValidU[g] = false
		}
	}
	return true
}

private fun isHandRotStreamUsable(
	input: CaptureInput,
	uaBi: Int,
	ctrlRi: IntArray,
	tU: DoubleArray,
	validU: BooleanArray,
	hhr: BooleanArray,
	hr: FloatArray,
): Boolean {
	val nU = tU.size
	val qStrideIn = input.kSlots * 4
	var validCnt = 0
	var rotNonIdentCount = 0
	var adjStepCount = 0
	var noisyJumpCount = 0
	var prevValidU = -1
	var prevQx = 0.0
	var prevQy = 0.0
	var prevQz = 0.0
	var prevQw = 1.0
	for (u in 0 until nU) {
		if (!validU[u]) continue
		validCnt++
		val ri = ctrlRi[u]
		if (ri >= hhr.size || !hhr[ri] || ri * 4 + 3 >= hr.size) {
			prevValidU = -1
			continue
		}
		val qx = hr[ri * 4 + 0].toDouble()
		val qy = hr[ri * 4 + 1].toDouble()
		val qz = hr[ri * 4 + 2].toDouble()
		val qw = hr[ri * 4 + 3].toDouble()
		val qNormSq = qx * qx + qy * qy + qz * qz + qw * qw
		val qVecSq = qx * qx + qy * qy + qz * qz
		if (!qNormSq.isFinite() || qNormSq <= 1e-12 || abs(sqrt(qNormSq) - 1.0) > 0.10) {
			prevValidU = -1
			continue
		}
		val invNm = 1.0 / sqrt(qNormSq)
		val ux = qx * invNm
		val uy = qy * invNm
		val uz = qz * invNm
		val uw = qw * invNm
		if ((qVecSq / qNormSq) > 1e-8) rotNonIdentCount++
		if (prevValidU >= 0) {
			val dtStep = tU[u] - tU[prevValidU]
			if (dtStep > 0.0 && dtStep <= 0.2) {
				adjStepCount++
				val handJumpDeg = IkMath.quatAngleDeg(prevQx, prevQy, prevQz, prevQw, ux, uy, uz, uw)
				if (handJumpDeg > 30.0) {
					var uaJumpDeg = 0.0
					if (uaBi >= 0) {
						val oPrev = ctrlRi[prevValidU] * qStrideIn + uaBi * 4
						val oCur = ri * qStrideIn + uaBi * 4
						uaJumpDeg = IkMath.quatAngleDeg(
							input.qRaw[oPrev + 0].toDouble(),
							input.qRaw[oPrev + 1].toDouble(),
							input.qRaw[oPrev + 2].toDouble(),
							input.qRaw[oPrev + 3].toDouble(),
							input.qRaw[oCur + 0].toDouble(),
							input.qRaw[oCur + 1].toDouble(),
							input.qRaw[oCur + 2].toDouble(),
							input.qRaw[oCur + 3].toDouble(),
						)
					}
					if (uaJumpDeg < max(15.0, 0.5 * handJumpDeg)) noisyJumpCount++
				}
			}
		}
		prevValidU = u
		prevQx = ux
		prevQy = uy
		prevQz = uz
		prevQw = uw
	}
	val rotPresent = validCnt > 0 && rotNonIdentCount >= max(10, validCnt / 10)
	val rotNoisy = adjStepCount > 0 && noisyJumpCount > 0.10 * adjStepCount
	return rotPresent && !rotNoisy
}

private fun UnifiedCalibrationSolver.preprocessControllerHandRot(
	input: CaptureInput,
	pacer: CooperativePacer?,
	sideS: Int,
	rawIdxForSlot: IntArray,
	ctrlRi: IntArray,
	tU: DoubleArray,
	validU: BooleanArray,
	filtValidU: BooleanArray,
	hhr: BooleanArray,
	hr: FloatArray,
	hnr: BooleanArray?,
	trim: Int,
	nTrim: Int,
	tauS: Double,
	fs: FilterScratch,
	ctrlRotOut: Array<FloatArray?>,
	ctrlNeedResetOut: Array<BooleanArray?>,
	ctrlRotUsableOut: BooleanArray,
	ctrlRotRawOut: Array<FloatArray?>? = null,
	ctrlRotFiltOkOut: Array<BooleanArray?>? = null,
) {
	val nU = tU.size
	val uaBi = rawIdxForSlot[if (sideS == 0) SLOT_L_UA else SLOT_R_UA]
	val usable = isHandRotStreamUsable(input, uaBi, ctrlRi, tU, validU, hhr, hr)
	ctrlRotUsableOut[sideS] = usable
	if (!usable) return

	val rawRotOk = BooleanArray(input.nFrames)
	val rawRotJump = BooleanArray(input.nFrames)
	buildRawCtrlRotFlags(input.tSec, input.nFrames, hhr, hr, rawRotOk, rawRotJump)
	val rotValidU = BooleanArray(nU)
	val rotFiltValidU = BooleanArray(nU)
	val t0Raw = input.tSec[0]
	val work4A = fs.work4A
	val work4B = fs.work4B
	var lastQx = 0.0
	var lastQy = 0.0
	var lastQz = 0.0
	var lastQw = 1.0
	for (u in 0 until nU) {
		var okSample = false
		val ri = ctrlRi[u]
		if (validU[u] && ri < input.nFrames && rawRotOk[ri] && !rawRotJump[ri]) {
			var qx = hr[ri * 4 + 0].toDouble()
			var qy = hr[ri * 4 + 1].toDouble()
			var qz = hr[ri * 4 + 2].toDouble()
			var qw = hr[ri * 4 + 3].toDouble()
			val nm = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
			if (isFiniteNonZeroQuat4D(qx, qy, qz, qw)) {
				val inv = 1.0 / nm
				qx *= inv
				qy *= inv
				qz *= inv
				qw *= inv
				var interpOk = true
				if (input.nFrames >= 2) {
					val targetT = t0Raw + tU[u]
					if (abs(input.tSec[ri] - targetT) > 1e-6) {
						var lo = ri
						if (input.tSec[lo] > targetT && lo > 0) lo--
						val hi = lo + 1
						if (lo >= 0 &&
							hi < input.nFrames &&
							input.tSec[lo] <= targetT &&
							targetT <= input.tSec[hi] &&
							input.tSec[hi] > input.tSec[lo] &&
							(input.tSec[hi] - input.tSec[lo]) <= GAP_RESET_S &&
							rawRotOk[lo] &&
							rawRotOk[hi]
						) {
							interpOk = false
							if (!rawRotJump[lo] && !rawRotJump[hi]) {
								var q0x = hr[lo * 4 + 0].toDouble()
								var q0y = hr[lo * 4 + 1].toDouble()
								var q0z = hr[lo * 4 + 2].toDouble()
								var q0w = hr[lo * 4 + 3].toDouble()
								var q1x = hr[hi * 4 + 0].toDouble()
								var q1y = hr[hi * 4 + 1].toDouble()
								var q1z = hr[hi * 4 + 2].toDouble()
								var q1w = hr[hi * 4 + 3].toDouble()
								val i0 = 1.0 / sqrt(q0x * q0x + q0y * q0y + q0z * q0z + q0w * q0w)
								q0x *= i0
								q0y *= i0
								q0z *= i0
								q0w *= i0
								val i1 = 1.0 / sqrt(q1x * q1x + q1y * q1y + q1z * q1z + q1w * q1w)
								q1x *= i1
								q1y *= i1
								q1z *= i1
								q1w *= i1
								val dtSegR = input.tSec[hi] - input.tSec[lo]
								val ctrlDotMinR = cos(min(179.0, max(35.0, 1800.0 * dtSegR)) * PI / 360.0)
								if (abs(q0x * q1x + q0y * q1y + q0z * q1z + q0w * q1w) >= ctrlDotMinR) {
									val alpha = ((targetT - input.tSec[lo]) / dtSegR).coerceIn(0.0, 1.0)
									slerpUnitQuatInto(q0x, q0y, q0z, q0w, q1x, q1y, q1z, q1w, alpha, work4A, u * 4)
									qx = work4A[u * 4 + 0]
									qy = work4A[u * 4 + 1]
									qz = work4A[u * 4 + 2]
									qw = work4A[u * 4 + 3]
									interpOk = true
								}
							}
						}
					}
				}
				if (interpOk) {
					if (qx * lastQx + qy * lastQy + qz * lastQz + qw * lastQw < 0.0) {
						qx = -qx
						qy = -qy
						qz = -qz
						qw = -qw
					}
					lastQx = qx
					lastQy = qy
					lastQz = qz
					lastQw = qw
					okSample = true
				}
			}
		}
		rotValidU[u] = okSample
		work4A[u * 4 + 0] = lastQx
		work4A[u * 4 + 1] = lastQy
		work4A[u * 4 + 2] = lastQz
		work4A[u * 4 + 3] = lastQw
	}
	for (u in 0 until nU) rotFiltValidU[u] = filtValidU[u] && (rotValidU[u] || !validU[u])

	// NLERP-bridge short <= 4-frame invalid/teleport runs matching rotFiltValidU.
	var u = 0
	while (u < nU) {
		if (rotValidU[u] || !rotFiltValidU[u]) {
			u++
			continue
		}
		var v = u
		while (v < nU && !rotValidU[v] && rotFiltValidU[v]) v++
		val gapLen = v - u
		if (gapLen > 0 && u > 0 && v < nU && rotValidU[u - 1] && rotValidU[v]) {
			val p0 = (u - 1) * 4
			val p1 = v * 4
			val q0x = work4A[p0 + 0]
			val q0y = work4A[p0 + 1]
			val q0z = work4A[p0 + 2]
			val q0w = work4A[p0 + 3]
			var q1x = work4A[p1 + 0]
			var q1y = work4A[p1 + 1]
			var q1z = work4A[p1 + 2]
			var q1w = work4A[p1 + 3]
			val dotQ = q0x * q1x + q0y * q1y + q0z * q1z + q0w * q1w
			val dtSpan = tU[v] - tU[u - 1]
			val maxDeg = min(179.0, max(35.0, 1800.0 * dtSpan))
			val dotMin = cos(maxDeg * PI / 360.0)
			if (abs(dotQ) < dotMin) {
				for (g in u until v) rotFiltValidU[g] = false
				u = v
				continue
			}
			if (dotQ < 0.0) {
				q1x = -q1x
				q1y = -q1y
				q1z = -q1z
				q1w = -q1w
			}
			val invSpan = 1.0 / (gapLen + 1).toDouble()
			for (g in u until v) {
				val alpha = (g - (u - 1)).toDouble() * invSpan
				var qx = q0x + alpha * (q1x - q0x)
				var qy = q0y + alpha * (q1y - q0y)
				var qz = q0z + alpha * (q1z - q0z)
				var qw = q0w + alpha * (q1w - q0w)
				val nm = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
				if (nm > 1e-12) {
					val inv = 1.0 / nm
					qx *= inv
					qy *= inv
					qz *= inv
					qw *= inv
				}
				work4A[g * 4 + 0] = qx
				work4A[g * 4 + 1] = qy
				work4A[g * 4 + 2] = qz
				work4A[g * 4 + 3] = qw
			}
		} else {
			for (g in u until v) rotFiltValidU[g] = false
		}
		u = v
	}
	if (ctrlRotRawOut != null) {
		ctrlRotRawOut[sideS] = copyTrimFloat(work4A, 4, trim, nTrim)
	}
	if (ctrlRotFiltOkOut != null) {
		ctrlRotFiltOkOut[sideS] = BooleanArray(nTrim) { rotFiltValidU[trim + it] }
	}
	zeroPhaseFilterChunks(work4A, nU, 4, tU, rotFiltValidU, tauS, fs.zp, work4B, fs.chunkIn, fs.chunkOut, fs.chunkT, pacer)
	normalizeQuatSeriesInPlace(work4B, nU)
	ctrlRotOut[sideS] = copyTrimFloat(work4B, 4, trim, nTrim)
	ctrlNeedResetOut[sideS] = BooleanArray(nTrim) { i ->
		val ri = ctrlRi[trim + i]
		if (hnr != null && ri < hnr.size) hnr[ri] else true
	}
}

// -----------------------------------------------------------------------
// Stage 0A sub-passes (uniform grid, HMD, controllers, body trackers)
// -----------------------------------------------------------------------

private fun UnifiedCalibrationSolver.buildUniformTimeGrid(input: CaptureInput, fsWork: Double): UniformTimeGrid {
	val nRaw = input.nFrames
	val t0Raw = input.tSec[0]
	val dur = input.tSec[nRaw - 1] - t0Raw
	val dt = 1.0 / fsWork
	val nU = max(12, (dur * fsWork).toInt() + 1)
	val tU = DoubleArray(nU) { it * dt }
	val nearIdx = IntArray(nU)
	val binStart = IntArray(nU)
	val binEnd = IntArray(nU)
	val gapOk = BooleanArray(nU)
	val bridgeOk = BooleanArray(nU)

	val nInt = nRaw - 1
	val sampleCount = min(nInt, MAX_PERIOD_SAMPLES)
	val intervals = DoubleArray(sampleCount) { j ->
		val idx = if (sampleCount == nInt) j else ((j.toLong() * (nInt - 1).toLong()) / (sampleCount - 1).toLong()).toInt()
		input.tSec[idx + 1] - input.tSec[idx]
	}
	val period = IkMath.medianInPlace(intervals, sampleCount).coerceIn(0.0, GAP_RESET_S)
	val halfDt = 0.5 * dt
	// Derive observed-bin support from the stream's own raw packet interval so healthy 23-25 Hz
	// streams (40-43 ms period) remain observed while dropped 50 Hz midpoints (> 1.5 * period) are masked.
	val rawHalfPeriod = if (period > 0.0) min(0.5 * GAP_RESET_S, 0.5 * period) else halfDt
	val support = if (period > 0.0) max(halfDt, min(0.5 * GAP_RESET_S, 0.75 * period)) else halfDt
	val maxObsBracket = if (period > 0.0) min(GAP_RESET_S, 1.5 * period) else GAP_RESET_S

	var rPtr = 0
	var bPtrL = 0
	var bPtrR = 0
	for (u in 0 until nU) {
		val targetT = t0Raw + tU[u]
		while (rPtr + 1 < nRaw && input.tSec[rPtr + 1] < targetT) rPtr++
		var best = rPtr
		if (rPtr + 1 < nRaw && abs(input.tSec[rPtr + 1] - targetT) < abs(input.tSec[rPtr] - targetT)) {
			best = rPtr + 1
		}
		nearIdx[u] = best
		val distance = abs(input.tSec[best] - targetT)
		val bracketLen = if (rPtr + 1 < nRaw) input.tSec[rPtr + 1] - input.tSec[rPtr] else Double.POSITIVE_INFINITY
		val bracket = bracketLen <= GAP_RESET_S
		val obs = distance <= support && (distance <= max(halfDt, rawHalfPeriod) || bracketLen <= maxObsBracket)
		gapOk[u] = obs
		// Keep filter continuity across <= GAP_RESET_S wireless bursts without marking bridged bins observed.
		bridgeOk[u] = obs || bracket
		val tLo = targetT - halfDt
		val tHi = targetT + halfDt
		while (bPtrL < nRaw && input.tSec[bPtrL] < tLo) bPtrL++
		while (bPtrR < nRaw && input.tSec[bPtrR] <= tHi) bPtrR++
		if (bPtrR == bPtrL && gapOk[u] && period > dt) {
			binStart[u] = best
			binEnd[u] = best + 1
		} else {
			binStart[u] = bPtrL
			binEnd[u] = bPtrR
		}
	}
	return UniformTimeGrid(nU, dt, t0Raw, tU, nearIdx, binStart, binEnd, gapOk, bridgeOk)
}

private fun discoverActiveSlots(
	input: CaptureInput,
	grid: UniformTimeGrid,
	rawIdxForSlot: IntArray,
	slotIsImu: BooleanArray,
	slotHasAccel: BooleanArray,
): IntArray {
	val kIn = if (input.slotMapping != null) min(input.kSlots, input.slotMapping.size) else min(input.kSlots, MAX_BODY_SLOTS)
	val activeList = ArrayList<Int>(MAX_BODY_SLOTS)
	for (bi in 0 until kIn) {
		val canSlot = if (input.slotMapping != null && bi < input.slotMapping.size) input.slotMapping[bi] else bi
		if (canSlot !in 0 until MAX_BODY_SLOTS || rawIdxForSlot[canSlot] >= 0) continue
		var connCnt = 0
		for (u in 0 until grid.nU) {
			if (!grid.gapOk[u]) continue
			if (isSlotConnectedRaw(input, grid.nearIdx[u], bi)) {
				connCnt++
			} else {
				var foundInBin = false
				for (ri in grid.binStart[u] until grid.binEnd[u]) {
					if (isSlotConnectedRaw(input, ri, bi)) {
						foundInBin = true
						break
					}
				}
				if (foundInBin) connCnt++
			}
		}
		if (connCnt.toDouble() / grid.nU.toDouble() > 0.5) {
			rawIdxForSlot[canSlot] = bi
			val imuFlag = if (input.isImu != null && bi < input.isImu.size) input.isImu[bi] else true
			val accFlag = if (input.hasAcceleration != null && bi < input.hasAcceleration.size) input.hasAcceleration[bi] else true
			slotIsImu[canSlot] = imuFlag
			slotHasAccel[canSlot] = imuFlag && accFlag
			activeList.add(canSlot)
		}
	}
	activeList.sort()
	return activeList.toIntArray()
}

/** Pre-resample step-jump and bit-identical freeze scan on raw unshifted HMD pose packets (pos and rot). */
private fun UnifiedCalibrationSolver.buildRawHmdJumpFlags(
	input: CaptureInput,
	maxHmdNorm: Double,
	ySteps: SparseYSteps,
	rawValid: BooleanArray,
	rawJump: BooleanArray,
) {
	val nRaw = input.nFrames
	var prevOk = -1
	var freezeActive = false
	var freezeEntryJump = false
	var freezeStartT = 0.0
	var freezeStartIdx = -1
	var px0 = 0.0
	var py0 = 0.0
	var pz0 = 0.0
	var qx0 = 0.0
	var qy0 = 0.0
	var qz0 = 0.0
	var qw0 = 1.0
	for (ri in 0 until nRaw) {
		if (!isHmdRawValid(input, ri, maxHmdNorm)) {
			freezeActive = false
			freezeEntryJump = false
			continue
		}
		val yS = ySteps.at(ri)
		val px = input.hmdPos[ri * 3 + 0].toDouble()
		val py = input.hmdPos[ri * 3 + 1].toDouble() - yS
		val pz = input.hmdPos[ri * 3 + 2].toDouble()
		var qx = input.hmdRot[ri * 4 + 0].toDouble()
		var qy = input.hmdRot[ri * 4 + 1].toDouble()
		var qz = input.hmdRot[ri * 4 + 2].toDouble()
		var qw = input.hmdRot[ri * 4 + 3].toDouble()
		if (!isFiniteXYZD(px, py, pz) || !isFiniteNonZeroQuat4D(qx, qy, qz, qw)) {
			freezeActive = false
			freezeEntryJump = false
			continue
		}
		val inv = 1.0 / sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
		qx *= inv
		qy *= inv
		qz *= inv
		qw *= inv
		rawValid[ri] = true
		if (prevOk >= 0) {
			val dtRaw = input.tSec[ri] - input.tSec[prevOk]
			val sameFloor = yS == ySteps.at(prevOk)
			if (sameFloor && dtRaw > 0.0 && dtRaw <= GAP_RESET_S) {
				val dx = px - px0
				val dy = py - py0
				val dz = pz - pz0
				val dp = sqrt(dx * dx + dy * dy + dz * dz)
				val dot = qx0 * qx + qy0 * qy + qz0 * qz + qw0 * qw
				val sgn = if (dot >= 0.0) 1.0 else -1.0
				val dqx = sgn * qx - qx0
				val dqy = sgn * qy - qy0
				val dqz = sgn * qz - qz0
				val dqw = sgn * qw - qw0
				val dq = sqrt(dqx * dqx + dqy * dqy + dqz * dqz + dqw * dqw)
				val posCap = if (dtRaw < 0.015) OPTICAL_POS_INTERP_CAP_M else max(0.14, 4.0 * dtRaw)
				val posJump = dp > posCap
				// Scale HMD angular cap with actual raw dt so fast head turns across drops are not falsely flagged.
				val maxHmdDeg = min(179.0, max(25.0, 900.0 * dtRaw))
				val hmdDotMin = cos(maxHmdDeg * PI / 360.0)
				val rotJump = abs(dot) < hmdDotMin
				val isJump = posJump || rotJump
				// Flag a >= 0.15 s bit-identical HMD hold only when paired with a jump/teleport (entry or exit),
				// matching buildRawCtrlPosFlags so calm standing and stationary synthetic headsets stay unflagged.
				if (dp < 1e-7 && dq < 1e-7) {
					if (!freezeActive) {
						freezeActive = true
						freezeStartT = input.tSec[prevOk]
						freezeStartIdx = prevOk
						freezeEntryJump = rawJump[prevOk]
					}
					if (freezeEntryJump && input.tSec[ri] - freezeStartT >= 0.15 - 1e-6) {
						for (g in freezeStartIdx..ri) {
							if (g < nRaw) rawJump[g] = true
						}
						freezeStartIdx = ri
					}
				} else {
					if (freezeActive) {
						if (isJump && input.tSec[prevOk] - freezeStartT >= 0.15 - 1e-6) {
							for (g in freezeStartIdx..prevOk) {
								if (g < nRaw) rawJump[g] = true
							}
						}
						freezeActive = false
						freezeEntryJump = false
					}
				}
				if (isJump) {
					rawJump[ri] = true
				}
			} else {
				freezeActive = false
				freezeEntryJump = false
			}
		}
		prevOk = ri
		px0 = px
		py0 = py
		pz0 = pz
		qx0 = qx
		qy0 = qy
		qz0 = qz
		qw0 = qw
	}
}

private fun UnifiedCalibrationSolver.preprocessHmdKinematics(
	input: CaptureInput,
	grid: UniformTimeGrid,
	maxHmdNorm: Double,
	ySteps: SparseYSteps,
	trim: Int,
	nTrim: Int,
	tauS: Double,
	fs: FilterScratch,
	workspace: IdentificationScratch?,
	pacer: CooperativePacer?,
	bridgeFlickerRuns: Boolean,
): HmdPreprocessResult {
	val nU = grid.nU
	val hmdOkU = BooleanArray(nU)
	val rawHmdValid = BooleanArray(input.nFrames)
	val rawHmdJump = BooleanArray(input.nFrames)
	buildRawHmdJumpFlags(input, maxHmdNorm, ySteps, rawHmdValid, rawHmdJump)
	val work3A = fs.work3A
	val work3B = fs.work3B
	val work3C = fs.work3C
	val work4A = fs.work4A
	val work4B = fs.work4B
	var lastValidU = -1

	for (u in 0 until nU) {
		val targetT = grid.t0Raw + grid.tU[u]
		var ri = grid.nearIdx[u]
		var valid = grid.gapOk[u] && rawHmdValid[ri] && !rawHmdJump[ri]
		if (!valid && grid.gapOk[u]) {
			var bestRi = -1
			var bestDist = Double.POSITIVE_INFINITY
			for (cand in grid.binStart[u] until grid.binEnd[u]) {
				if (!rawHmdValid[cand] || rawHmdJump[cand]) continue
				val d = abs(input.tSec[cand] - targetT)
				if (d < bestDist) {
					bestDist = d
					bestRi = cand
				}
			}
			if (bestRi >= 0) {
				ri = bestRi
				valid = true
			}
		}
		var px = 0.0
		var py = 0.0
		var pz = 0.0
		var qx = 0.0
		var qy = 0.0
		var qz = 0.0
		var qw = 1.0
		if (valid) {
			px = input.hmdPos[ri * 3 + 0].toDouble()
			py = input.hmdPos[ri * 3 + 1].toDouble() - ySteps.at(ri)
			pz = input.hmdPos[ri * 3 + 2].toDouble()
			qx = input.hmdRot[ri * 4 + 0].toDouble()
			qy = input.hmdRot[ri * 4 + 1].toDouble()
			qz = input.hmdRot[ri * 4 + 2].toDouble()
			qw = input.hmdRot[ri * 4 + 3].toDouble()
			if (!isFiniteXYZD(px, py, pz) || !isFiniteNonZeroQuat4D(qx, qy, qz, qw)) {
				valid = false
			} else {
				val inv = 1.0 / sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
				qx *= inv
				qy *= inv
				qz *= inv
				qw *= inv
			}
			if (valid && grid.gapOk[u]) {
				if (abs(input.tSec[ri] - targetT) > 1e-6) {
					var lo = grid.nearIdx[u]
					if (input.tSec[lo] > targetT && lo > 0) lo--
					val hi = lo + 1
					if (lo >= 0 &&
						hi < input.nFrames &&
						input.tSec[lo] <= targetT &&
						targetT <= input.tSec[hi] &&
						input.tSec[hi] > input.tSec[lo] &&
						(input.tSec[hi] - input.tSec[lo]) <= GAP_RESET_S &&
						rawHmdValid[lo] &&
						rawHmdValid[hi] &&
						!rawHmdJump[lo] &&
						!rawHmdJump[hi] &&
						ySteps.at(lo) == ySteps.at(hi)
					) {
						valid = false
						val dtSeg = input.tSec[hi] - input.tSec[lo]
						val alpha = ((targetT - input.tSec[lo]) / dtSeg).coerceIn(0.0, 1.0)
						val yLo = ySteps.at(lo)
						val dx = input.hmdPos[hi * 3 + 0].toDouble() - input.hmdPos[lo * 3 + 0].toDouble()
						val dy = input.hmdPos[hi * 3 + 1].toDouble() - input.hmdPos[lo * 3 + 1].toDouble()
						val dz = input.hmdPos[hi * 3 + 2].toDouble() - input.hmdPos[lo * 3 + 2].toDouble()
						var q0x = input.hmdRot[lo * 4 + 0].toDouble()
						var q0y = input.hmdRot[lo * 4 + 1].toDouble()
						var q0z = input.hmdRot[lo * 4 + 2].toDouble()
						var q0w = input.hmdRot[lo * 4 + 3].toDouble()
						var q1x = input.hmdRot[hi * 4 + 0].toDouble()
						var q1y = input.hmdRot[hi * 4 + 1].toDouble()
						var q1z = input.hmdRot[hi * 4 + 2].toDouble()
						var q1w = input.hmdRot[hi * 4 + 3].toDouble()
						val posCapOk = dx * dx + dy * dy + dz * dz <= opticalPosInterpCapSq(dtSeg)
						if (posCapOk &&
							isFiniteNonZeroQuat4D(q0x, q0y, q0z, q0w) &&
							isFiniteNonZeroQuat4D(q1x, q1y, q1z, q1w)
						) {
							val i0 = 1.0 / sqrt(q0x * q0x + q0y * q0y + q0z * q0z + q0w * q0w)
							q0x *= i0
							q0y *= i0
							q0z *= i0
							q0w *= i0
							val i1 = 1.0 / sqrt(q1x * q1x + q1y * q1y + q1z * q1z + q1w * q1w)
							q1x *= i1
							q1y *= i1
							q1z *= i1
							q1w *= i1
							val hmdDotMin = cos(min(179.0, max(25.0, 900.0 * dtSeg)) * PI / 360.0)
							if (abs(q0x * q1x + q0y * q1y + q0z * q1z + q0w * q1w) >= hmdDotMin) {
								px = input.hmdPos[lo * 3 + 0] + alpha * dx
								py = (input.hmdPos[lo * 3 + 1] - yLo) + alpha * dy
								pz = input.hmdPos[lo * 3 + 2] + alpha * dz
								slerpUnitQuatInto(q0x, q0y, q0z, q0w, q1x, q1y, q1z, q1w, alpha, work4A, u * 4)
								qx = work4A[u * 4 + 0]
								qy = work4A[u * 4 + 1]
								qz = work4A[u * 4 + 2]
								qw = work4A[u * 4 + 3]
								valid = isFiniteXYZD(px, py, pz)
							}
						}
					}
				}
			}
		}
		hmdOkU[u] = valid
		if (valid) {
			work3A[u * 3 + 0] = px
			work3A[u * 3 + 1] = py
			work3A[u * 3 + 2] = pz
			if (lastValidU >= 0) {
				val pOff = lastValidU * 4
				if (work4A[pOff] * qx + work4A[pOff + 1] * qy + work4A[pOff + 2] * qz + work4A[pOff + 3] * qw < 0.0) {
					qx = -qx
					qy = -qy
					qz = -qz
					qw = -qw
				}
			}
			work4A[u * 4 + 0] = qx
			work4A[u * 4 + 1] = qy
			work4A[u * 4 + 2] = qz
			work4A[u * 4 + 3] = qw
			lastValidU = u
		} else {
			work3A[u * 3 + 0] = 0.0
			work3A[u * 3 + 1] = 0.0
			work3A[u * 3 + 2] = 0.0
			work4A[u * 4 + 0] = 0.0
			work4A[u * 4 + 1] = 0.0
			work4A[u * 4 + 2] = 0.0
			work4A[u * 4 + 3] = 1.0
		}
	}

	val hmdFiltValidU = fs.qFiltValid
	if (bridgeFlickerRuns) {
		bridgeQuatFlickerRuns(work4A, hmdOkU, hmdFiltValidU, grid.tU, grid.bridgeOk, nU, GAP_RESET_S, HMD_ROT_JUMP_DOT_MIN)
		bridgeVec3FlickerRuns(work3A, hmdOkU, fs.aFiltValid, grid.tU, grid.bridgeOk, hmdFiltValidU, nU, GAP_RESET_S, maxJumpM = 0.25)
		for (u in 0 until nU) hmdFiltValidU[u] = hmdFiltValidU[u] && fs.aFiltValid[u]
		clearShortFilterIslands(hmdFiltValidU, hmdOkU, nU)
	} else {
		System.arraycopy(hmdOkU, 0, hmdFiltValidU, 0, nU)
	}

	val derivObs = fs.derivObs
	val derivFilt = fs.derivFilt
	if (bridgeFlickerRuns) {
		fillDerivObservedMask(hmdOkU, hmdFiltValidU, nU, derivObs)
	} else {
		System.arraycopy(hmdFiltValidU, 0, derivObs, 0, nU)
	}

	val posRawOut = if (workspace == null) copyTrimFloat(work3A, 3, trim, nTrim) else null
	val quatRawOut = if (workspace == null) copyTrimFloat(work4A, 4, trim, nTrim) else null
	val filtOkOut = if (workspace == null) BooleanArray(nTrim) { hmdFiltValidU[trim + it] } else null

	zeroPhaseFilterChunks(work3A, nU, 3, grid.tU, hmdFiltValidU, tauS, fs.zp, work3B, fs.chunkIn, fs.chunkOut, fs.chunkT, pacer)
	val posOut = copyTrimFloat(work3B, 3, trim, nTrim, workspace?.hmdPosOut ?: FloatArray(nTrim * 3))

	uniformGrad(work3B, nU, 3, grid.dt, work3A, derivObs)
	if (bridgeFlickerRuns) {
		bridgeVec3FlickerRuns(work3A, derivObs, derivFilt, grid.tU, grid.bridgeOk, hmdFiltValidU, nU, GAP_RESET_S, maxJumpM = 1.5)
	} else {
		System.arraycopy(derivObs, 0, derivFilt, 0, nU)
	}
	zeroPhaseFilterChunks(work3A, nU, 3, grid.tU, derivFilt, tauS, fs.zp, work3C, fs.chunkIn, fs.chunkOut, fs.chunkT, pacer)
	val velOut = copyTrimFloat(work3C, 3, trim, nTrim, workspace?.hmdVelOut ?: FloatArray(nTrim * 3))

	uniformGrad(work3C, nU, 3, grid.dt, work3A, derivObs)
	if (bridgeFlickerRuns) {
		bridgeVec3FlickerRuns(work3A, derivObs, derivFilt, grid.tU, grid.bridgeOk, hmdFiltValidU, nU, GAP_RESET_S, maxJumpM = 15.0)
	} else {
		System.arraycopy(derivObs, 0, derivFilt, 0, nU)
	}
	zeroPhaseFilterChunks(work3A, nU, 3, grid.tU, derivFilt, tauS, fs.zp, work3B, fs.chunkIn, fs.chunkOut, fs.chunkT, pacer)
	val accOut = copyTrimFloat(work3B, 3, trim, nTrim, workspace?.hmdAccOut ?: FloatArray(nTrim * 3))

	zeroPhaseFilterChunks(work4A, nU, 4, grid.tU, hmdFiltValidU, tauS, fs.zp, work4B, fs.chunkIn, fs.chunkOut, fs.chunkT, pacer)
	normalizeQuatSeriesInPlace(work4B, nU)
	val quatOut = copyTrimFloat(work4B, 4, trim, nTrim, workspace?.hmdQuatOut ?: FloatArray(nTrim * 4))

	omegaWorldFromQuats(work4B, nU, grid.dt, work3A, derivObs)
	if (bridgeFlickerRuns) {
		bridgeVec3FlickerRuns(work3A, derivObs, derivFilt, grid.tU, grid.bridgeOk, hmdFiltValidU, nU, GAP_RESET_S, maxJumpM = 6.0)
	} else {
		System.arraycopy(derivObs, 0, derivFilt, 0, nU)
	}
	zeroPhaseFilterChunks(work3A, nU, 3, grid.tU, derivFilt, tauS, fs.zp, work3B, fs.chunkIn, fs.chunkOut, fs.chunkT, pacer)
	val wOut = copyTrimFloat(work3B, 3, trim, nTrim, workspace?.hmdWOut ?: FloatArray(nTrim * 3))

	uniformGrad(work3B, nU, 3, grid.dt, work3A, derivObs)
	if (bridgeFlickerRuns) {
		bridgeVec3FlickerRuns(work3A, derivObs, derivFilt, grid.tU, grid.bridgeOk, hmdFiltValidU, nU, GAP_RESET_S, maxJumpM = 80.0)
	} else {
		System.arraycopy(derivObs, 0, derivFilt, 0, nU)
	}
	zeroPhaseFilterChunks(work3A, nU, 3, grid.tU, derivFilt, tauS, fs.zp, work3C, fs.chunkIn, fs.chunkOut, fs.chunkT, pacer)
	val alphaOut = copyTrimFloat(work3C, 3, trim, nTrim, workspace?.hmdAlphaOut ?: FloatArray(nTrim * 3))

	val okOut = BooleanArray(nTrim) { hmdOkU[trim + it] }
	return HmdPreprocessResult(posOut, velOut, accOut, quatOut, wOut, alphaOut, okOut, posRawOut, quatRawOut, filtOkOut)
}

private fun findNearestValidBodyRaw(
	input: CaptureInput,
	t0Raw: Double,
	targetT: Double,
	nearRi: Int,
	b0: Int,
	b1: Int,
	bi: Int,
	qStride: Int,
	uninitImuMask: BooleanArray,
	rawImuValid: BooleanArray,
	rawImuJump: BooleanArray,
): Int {
	if (rawImuValid[nearRi] && !rawImuJump[nearRi]) {
		return nearRi
	}
	var bestRi = -1
	var bestDist = Double.POSITIVE_INFINITY
	for (ri in b0 until b1) {
		if (!rawImuValid[ri] || rawImuJump[ri]) continue
		val d = abs(input.tSec[ri] - targetT)
		if (d < bestDist) {
			bestDist = d
			bestRi = ri
		}
	}
	return bestRi
}

private fun computeRawFlatClip(
	input: CaptureInput,
	bi: Int,
	aStride: Int,
	clipThr: Double,
	clipDThr: Double,
): BooleanArray {
	val flags = BooleanArray(input.nFrames)
	var hasPrevRaw = false
	var hasPrev2Raw = false
	var prevRi = -1
	var prevAx = 0.0
	var prevAy = 0.0
	var prevAz = 0.0
	var prev2Ax = 0.0
	var prev2Ay = 0.0
	var prev2Az = 0.0
	for (ri in 0 until input.nFrames) {
		if (!isSlotConnectedRaw(input, ri, bi)) {
			hasPrevRaw = false
			hasPrev2Raw = false
			prevRi = -1
			continue
		}
		val aOff = ri * aStride + bi * 3
		val ax = input.aRaw[aOff + 0].toDouble()
		val ay = input.aRaw[aOff + 1].toDouble()
		val az = input.aRaw[aOff + 2].toDouble()
		if (!isFiniteXYZD(ax, ay, az)) {
			hasPrevRaw = false
			hasPrev2Raw = false
			prevRi = -1
			continue
		}
		if (prevRi >= 0 && (input.tSec[ri] - input.tSec[prevRi]) > UnifiedCalibrationSolver.GAP_RESET_S) {
			hasPrevRaw = false
			hasPrev2Raw = false
		}
		val flatClip = hasPrev2Raw &&
			(
				(abs(ax) > clipThr && abs(ax - prevAx) < clipDThr && abs(prevAx - prev2Ax) < clipDThr) ||
					(abs(ay) > clipThr && abs(ay - prevAy) < clipDThr && abs(prevAy - prev2Ay) < clipDThr) ||
					(abs(az) > clipThr && abs(az - prevAz) < clipDThr && abs(prevAz - prev2Az) < clipDThr)
				)
		if (flatClip) flags[ri] = true
		prev2Ax = prevAx
		prev2Ay = prevAy
		prev2Az = prevAz
		hasPrev2Raw = hasPrevRaw
		prevAx = ax
		prevAy = ay
		prevAz = az
		hasPrevRaw = true
		prevRi = ri
	}
	return flags
}

private fun aggregateSlotAccelBins(
	input: CaptureInput,
	grid: UniformTimeGrid,
	bi: Int,
	observedQOk: BooleanArray,
	rawImuValid: BooleanArray,
	rawImuJump: BooleanArray,
	work3A: DoubleArray,
	observedAOk: BooleanArray,
): Double {
	val nU = grid.nU
	val aStride = input.kSlots * 3
	val maxPhysicalAccelMps2 = 35.0
	val maxPhysicalAccelSq = maxPhysicalAccelMps2 * maxPhysicalAccelMps2
	val maxImpulseRejectSq = 80.0 * 80.0
	val clipThr = 7.8 * 9.80665
	val clipDThr = 0.02 * 9.80665
	val binRejected = BooleanArray(nU)
	val rawFlatClip = computeRawFlatClip(input, bi, aStride, clipThr, clipDThr)
	for (u in 0 until nU) {
		val b0 = grid.binStart[u]
		val b1 = grid.binEnd[u]
		var sx = 0.0
		var sy = 0.0
		var sz = 0.0
		var nClean = 0
		var sxClamped = 0.0
		var syClamped = 0.0
		var szClamped = 0.0
		var nClamped = 0
		var rej = false
		val targetT = grid.t0Raw + grid.tU[u]
		var hasPrevBinA = false
		var prevBinAx = 0.0
		var prevBinAy = 0.0
		var prevBinAz = 0.0
		var nUnique = 0
		var sumDtU = 0.0
		for (ri in b0 until b1) {
			if (!isSlotConnectedRaw(input, ri, bi)) {
				hasPrevBinA = false
				continue
			}
			val aOff = ri * aStride + bi * 3
			val ax = input.aRaw[aOff + 0].toDouble()
			val ay = input.aRaw[aOff + 1].toDouble()
			val az = input.aRaw[aOff + 2].toDouble()
			if (!isFiniteXYZD(ax, ay, az)) {
				rej = true
				continue
			}
			val magSq = ax * ax + ay * ay + az * az
			if (rawFlatClip[ri]) {
				rej = true
			} else if (magSq <= maxPhysicalAccelSq) {
				sx += ax
				sy += ay
				sz += az
				nClean++
				if (!hasPrevBinA || ax != prevBinAx || ay != prevBinAy || az != prevBinAz) {
					nUnique++
					sumDtU += input.tSec[ri] - targetT
					prevBinAx = ax
					prevBinAy = ay
					prevBinAz = az
					hasPrevBinA = true
				}
			} else if (magSq <= maxImpulseRejectSq) {
				val sc = maxPhysicalAccelMps2 / sqrt(magSq)
				sxClamped += ax * sc
				syClamped += ay * sc
				szClamped += az * sc
				nClamped++
			}
			// Single-sample impossible spikes (> 80 m/s^2) are dropped.
		}
		if (rej) binRejected[u] = true
		var fx = 0.0
		var fy = 0.0
		var fz = 0.0
		var interpolated = false
		// Centered multi-unique-sample bins keep boxcar anti-aliasing; sparse (nUnique < 2) or off-center bursty/ZOH clusters phase-lock linearly to qRaw SLERP.
		val offCenter = nUnique >= 2 && abs(sumDtU / nUnique.toDouble()) > 0.20 * grid.dt
		if ((nUnique < 2 || offCenter) && grid.gapOk[u] && observedQOk[u] && !rej) {
			var lo = grid.nearIdx[u]
			if (lo >= 0 && lo < input.nFrames) {
				if (input.tSec[lo] > targetT && lo > 0) lo--
				val hi = lo + 1
				if (hi < input.nFrames &&
					input.tSec[lo] <= targetT &&
					targetT <= input.tSec[hi]
				) {
					val dtSeg = input.tSec[hi] - input.tSec[lo]
					if (dtSeg > 0.0 &&
						dtSeg <= UnifiedCalibrationSolver.GAP_RESET_S &&
						rawImuValid[lo] &&
						rawImuValid[hi] &&
						!rawImuJump[lo] &&
						!rawImuJump[hi] &&
						isSlotConnectedRaw(input, lo, bi) &&
						isSlotConnectedRaw(input, hi, bi) &&
						!(rawFlatClip[lo] || rawFlatClip[hi])
					) {
						val o0 = lo * aStride + bi * 3
						val o1 = hi * aStride + bi * 3
						val ax0 = input.aRaw[o0 + 0].toDouble()
						val ay0 = input.aRaw[o0 + 1].toDouble()
						val az0 = input.aRaw[o0 + 2].toDouble()
						val ax1 = input.aRaw[o1 + 0].toDouble()
						val ay1 = input.aRaw[o1 + 1].toDouble()
						val az1 = input.aRaw[o1 + 2].toDouble()
						if (isFiniteXYZD(ax0, ay0, az0) && isFiniteXYZD(ax1, ay1, az1)) {
							val m0Sq = ax0 * ax0 + ay0 * ay0 + az0 * az0
							val m1Sq = ax1 * ax1 + ay1 * ay1 + az1 * az1
							if (m0Sq <= maxPhysicalAccelSq && m1Sq <= maxPhysicalAccelSq) {
								val alpha = ((targetT - input.tSec[lo]) / dtSeg).coerceIn(0.0, 1.0)
								fx = ax0 + alpha * (ax1 - ax0)
								fy = ay0 + alpha * (ay1 - ay0)
								fz = az0 + alpha * (az1 - az0)
								interpolated = true
							}
						}
					}
				}
			}
		}
		if (!interpolated) {
			if (!rej && nClean > 0) {
				val invN = 1.0 / nClean.toDouble()
				fx = sx * invN
				fy = sy * invN
				fz = sz * invN
			} else if (!rej && nClamped > 0) {
				val invN = 1.0 / nClamped.toDouble()
				fx = sxClamped * invN
				fy = syClamped * invN
				fz = szClamped * invN
			} else {
				fx = 0.0
				fy = 0.0
				fz = 0.0
			}
		}
		work3A[u * 3 + 0] = fx
		work3A[u * 3 + 1] = fy
		work3A[u * 3 + 2] = fz
		observedAOk[u] = observedQOk[u] && !rej && (interpolated || nClean + nClamped > 0)
	}
	val padBins = max(1, ceil(0.15 / grid.dt).toInt())
	for (u in 0 until nU) {
		if (!binRejected[u]) continue
		val lo = max(0, u - padBins)
		val hi = min(nU - 1, u + padBins)
		for (g in lo..hi) {
			observedAOk[g] = false
			work3A[g * 3 + 0] = 0.0
			work3A[g * 3 + 1] = 0.0
			work3A[g * 3 + 2] = 0.0
		}
	}
	var sumSqA = 0.0
	var cntA = 0
	for (u in 0 until nU) {
		if (observedAOk[u]) {
			val fx = work3A[u * 3 + 0]
			val fy = work3A[u * 3 + 1]
			val fz = work3A[u * 3 + 2]
			sumSqA += fx * fx + fy * fy + fz * fz
			cntA++
		}
	}
	return if (cntA > 0) sqrt(sumSqA / cntA.toDouble()) else 0.0
}

private fun UnifiedCalibrationSolver.preprocessBodyTrackers(
	input: CaptureInput,
	pacer: CooperativePacer?,
	activeSlots: IntArray,
	rawIdxForSlot: IntArray,
	slotHasAccel: BooleanArray,
	grid: UniformTimeGrid,
	uninitImuMask: BooleanArray,
	hadGlobalUninit: Boolean,
	trim: Int,
	nTrim: Int,
	tauS: Double,
	fs: FilterScratch,
	workspace: IdentificationScratch?,
	bridgeFlickerRuns: Boolean,
	qFilt: Array<FloatArray?>,
	aFilt: Array<FloatArray?>,
	wFilt: Array<FloatArray?>,
	alphaFilt: Array<FloatArray?>,
	imuOkOut: Array<BooleanArray?>,
	accelOk: Array<BooleanArray?>,
	qRawU: Array<FloatArray?>,
	aRawU: Array<FloatArray?>,
	qFiltOk: Array<BooleanArray?>,
	aFiltOk: Array<BooleanArray?>,
) {
	val nU = grid.nU
	val qStride = input.kSlots * 4
	val work4A = fs.work4A
	val work4B = fs.work4B
	val work3A = fs.work3A
	val work3B = fs.work3B
	val work3C = fs.work3C
	val observedQOk = fs.quatValid
	val observedAOk = fs.accelValid
	val qFiltValidU = fs.qFiltValid
	val aFiltValidU = fs.aFiltValid

	val rawImuValid = BooleanArray(input.nFrames)
	val rawImuJump = BooleanArray(input.nFrames)
	for (k in activeSlots) {
		checkCalculation(pacer)
		val bi = rawIdxForSlot[k]
		// Pre-resample raw IMU quaternion validity & jump scan (before uniform grid resampling).
		rawImuValid.fill(false)
		rawImuJump.fill(false)
		var prevOkRaw = -1
		var pqx = 0.0
		var pqy = 0.0
		var pqz = 0.0
		var pqw = 1.0
		for (ri in 0 until input.nFrames) {
			if (uninitImuMask[ri] || !isSlotConnectedRaw(input, ri, bi)) continue
			val o = ri * qStride + bi * 4
			var qx = input.qRaw[o + 0].toDouble()
			var qy = input.qRaw[o + 1].toDouble()
			var qz = input.qRaw[o + 2].toDouble()
			var qw = input.qRaw[o + 3].toDouble()
			if (!isFiniteNonZeroQuat4D(qx, qy, qz, qw)) continue
			val inv = 1.0 / sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
			qx *= inv
			qy *= inv
			qz *= inv
			qw *= inv
			rawImuValid[ri] = true
			if (prevOkRaw >= 0) {
				val dtRaw = input.tSec[ri] - input.tSec[prevOkRaw]
				if (dtRaw > 0.0 && dtRaw <= UnifiedCalibrationSolver.GAP_RESET_S) {
					// Use true raw dt (no grid.dt floor): catches single-tick 200 Hz spikes while passing <= 30 rad/s (1719 deg/s) swings.
					val thetaMaxDeg = min(179.0, max(25.0, 2000.0 * dtRaw))
					val dotMin = cos(thetaMaxDeg * PI / 360.0)
					if (abs(pqx * qx + pqy * qy + pqz * qz + pqw * qw) < dotMin) {
						rawImuJump[ri] = true
					}
				}
			}
			prevOkRaw = ri
			pqx = qx
			pqy = qy
			pqz = qz
			pqw = qw
		}
		for (u in 0 until nU) {
			val targetT = grid.t0Raw + grid.tU[u]
			val ri = if (grid.gapOk[u]) {
				findNearestValidBodyRaw(
					input, grid.t0Raw, targetT, grid.nearIdx[u],
					grid.binStart[u], grid.binEnd[u], bi, qStride, uninitImuMask,
					rawImuValid, rawImuJump,
				)
			} else {
				-1
			}
			if (ri >= 0) {
				observedQOk[u] = true
				val qOff = ri * qStride + bi * 4
				var qx = input.qRaw[qOff + 0].toDouble()
				var qy = input.qRaw[qOff + 1].toDouble()
				var qz = input.qRaw[qOff + 2].toDouble()
				var qw = input.qRaw[qOff + 3].toDouble()
				val inv = 1.0 / sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
				qx *= inv
				qy *= inv
				qz *= inv
				qw *= inv
				if (grid.gapOk[u]) {
					if (abs(input.tSec[ri] - targetT) > 1e-6) {
						var lo = grid.nearIdx[u]
						if (input.tSec[lo] > targetT && lo > 0) lo--
						val hi = lo + 1
						if (lo >= 0 &&
							hi < input.nFrames &&
							input.tSec[lo] <= targetT &&
							targetT <= input.tSec[hi] &&
							input.tSec[hi] > input.tSec[lo] &&
							(input.tSec[hi] - input.tSec[lo]) <= GAP_RESET_S &&
							rawImuValid[lo] &&
							rawImuValid[hi] &&
							!rawImuJump[lo] &&
							!rawImuJump[hi]
						) {
							observedQOk[u] = false
							val dtSeg = input.tSec[hi] - input.tSec[lo]
							val o0 = lo * qStride + bi * 4
							val o1 = hi * qStride + bi * 4
							var q0x = input.qRaw[o0 + 0].toDouble()
							var q0y = input.qRaw[o0 + 1].toDouble()
							var q0z = input.qRaw[o0 + 2].toDouble()
							var q0w = input.qRaw[o0 + 3].toDouble()
							var q1x = input.qRaw[o1 + 0].toDouble()
							var q1y = input.qRaw[o1 + 1].toDouble()
							var q1z = input.qRaw[o1 + 2].toDouble()
							var q1w = input.qRaw[o1 + 3].toDouble()
							val i0 = 1.0 / sqrt(q0x * q0x + q0y * q0y + q0z * q0z + q0w * q0w)
							q0x *= i0
							q0y *= i0
							q0z *= i0
							q0w *= i0
							val i1 = 1.0 / sqrt(q1x * q1x + q1y * q1y + q1z * q1z + q1w * q1w)
							q1x *= i1
							q1y *= i1
							q1z *= i1
							q1w *= i1
							val thetaMaxDeg = min(179.0, max(35.0, 2000.0 * max(dtSeg, grid.dt)))
							val dotMin = cos(thetaMaxDeg * 0.5 * PI / 180.0)
							if (abs(q0x * q1x + q0y * q1y + q0z * q1z + q0w * q1w) >= dotMin) {
								val alpha = ((targetT - input.tSec[lo]) / dtSeg).coerceIn(0.0, 1.0)
								slerpUnitQuatInto(q0x, q0y, q0z, q0w, q1x, q1y, q1z, q1w, alpha, work4A, u * 4)
								qx = work4A[u * 4 + 0]
								qy = work4A[u * 4 + 1]
								qz = work4A[u * 4 + 2]
								qw = work4A[u * 4 + 3]
								observedQOk[u] = true
							}
						}
					}
				}
				if (observedQOk[u]) {
					work4A[u * 4 + 0] = qx
					work4A[u * 4 + 1] = qy
					work4A[u * 4 + 2] = qz
					work4A[u * 4 + 3] = qw
				} else {
					work4A[u * 4 + 0] = 0.0
					work4A[u * 4 + 1] = 0.0
					work4A[u * 4 + 2] = 0.0
					work4A[u * 4 + 3] = 1.0
				}
			} else {
				observedQOk[u] = false
				work4A[u * 4 + 0] = 0.0
				work4A[u * 4 + 1] = 0.0
				work4A[u * 4 + 2] = 0.0
				work4A[u * 4 + 3] = 1.0
			}
		}
		maskPerSlotStartupIdentityPrefix(work4A, observedQOk, nU, hadGlobalUninit)

		val snapReject = BooleanArray(nU)
		var lastValidU = -1
		for (u in 0 until nU) {
			if (!observedQOk[u]) continue
			val cOff = u * 4
			if (lastValidU >= 0) {
				val pOff = lastValidU * 4
				val dotPrev = work4A[pOff + 0] *
					work4A[cOff + 0] +
					work4A[pOff + 1] *
					work4A[cOff + 1] +
					work4A[pOff + 2] *
					work4A[cOff + 2] +
					work4A[pOff + 3] *
					work4A[cOff + 3]
				if (dotPrev < 0.0) {
					work4A[cOff + 0] = -work4A[cOff + 0]
					work4A[cOff + 1] = -work4A[cOff + 1]
					work4A[cOff + 2] = -work4A[cOff + 2]
					work4A[cOff + 3] = -work4A[cOff + 3]
				}
				val dtGood = grid.tU[u] - grid.tU[lastValidU]
				val thetaMaxDeg = min(179.0, max(35.0, 2000.0 * max(dtGood, grid.dt)))
				val dotMin = cos(thetaMaxDeg * 0.5 * PI / 180.0)
				if (dtGood > 0.0 && abs(dotPrev) < dotMin) {
					var confirmed = false
					if (u + 2 < nU && observedQOk[u + 1] && observedQOk[u + 2]) {
						val d01 = quatAbsDot(
							work4A[cOff + 0],
							work4A[cOff + 1],
							work4A[cOff + 2],
							work4A[cOff + 3],
							work4A[(u + 1) * 4 + 0],
							work4A[(u + 1) * 4 + 1],
							work4A[(u + 1) * 4 + 2],
							work4A[(u + 1) * 4 + 3],
						)
						val d12 = quatAbsDot(
							work4A[(u + 1) * 4 + 0],
							work4A[(u + 1) * 4 + 1],
							work4A[(u + 1) * 4 + 2],
							work4A[(u + 1) * 4 + 3],
							work4A[(u + 2) * 4 + 0],
							work4A[(u + 2) * 4 + 1],
							work4A[(u + 2) * 4 + 2],
							work4A[(u + 2) * 4 + 3],
						)
						if (d01 >= SNAP_DOT_MIN && d12 >= SNAP_DOT_MIN) {
							confirmed = true
						}
					}
					if (!confirmed) {
						snapReject[u] = true
						observedQOk[u] = false
						continue
					}
				}
			}
			lastValidU = u
		}
		val padBins = max(1, (0.15 / grid.dt).roundToInt())
		for (u in 0 until nU) {
			if (!snapReject[u]) continue
			val lo = max(0, u - padBins)
			val hi = min(nU - 1, u + padBins)
			for (g in lo..hi) observedQOk[g] = false
		}
		if (bridgeFlickerRuns) {
			bridgeQuatFlickerRuns(work4A, observedQOk, qFiltValidU, grid.tU, grid.bridgeOk, nU, GAP_RESET_S)
			clearShortFilterIslands(qFiltValidU, observedQOk, nU)
		} else {
			System.arraycopy(observedQOk, 0, qFiltValidU, 0, nU)
		}

		val derivObs = fs.derivObs
		val derivFilt = fs.derivFilt
		if (bridgeFlickerRuns) {
			fillDerivObservedMask(observedQOk, qFiltValidU, nU, derivObs)
		} else {
			System.arraycopy(qFiltValidU, 0, derivObs, 0, nU)
		}

		if (workspace == null) {
			qRawU[k] = copyTrimFloat(work4A, 4, trim, nTrim)
			qFiltOk[k] = BooleanArray(nTrim) { qFiltValidU[trim + it] }
		}

		zeroPhaseFilterChunks(work4A, nU, 4, grid.tU, qFiltValidU, tauS, fs.zp, work4B, fs.chunkIn, fs.chunkOut, fs.chunkT, pacer)
		normalizeQuatSeriesInPlace(work4B, nU)
		qFilt[k] = copyTrimFloat(work4B, 4, trim, nTrim, workspace?.qFilt?.get(k) ?: FloatArray(nTrim * 4))

		omegaWorldFromQuats(work4B, nU, grid.dt, work3A, derivObs)
		if (bridgeFlickerRuns) {
			bridgeVec3FlickerRuns(work3A, derivObs, derivFilt, grid.tU, grid.bridgeOk, qFiltValidU, nU, GAP_RESET_S, maxJumpM = 6.0)
		} else {
			System.arraycopy(derivObs, 0, derivFilt, 0, nU)
		}
		zeroPhaseFilterChunks(work3A, nU, 3, grid.tU, derivFilt, tauS, fs.zp, work3B, fs.chunkIn, fs.chunkOut, fs.chunkT, pacer)
		wFilt[k] = copyTrimFloat(work3B, 3, trim, nTrim, workspace?.wFilt?.get(k) ?: FloatArray(nTrim * 3))

		uniformGrad(work3B, nU, 3, grid.dt, work3A, derivObs)
		if (bridgeFlickerRuns) {
			bridgeVec3FlickerRuns(work3A, derivObs, derivFilt, grid.tU, grid.bridgeOk, qFiltValidU, nU, GAP_RESET_S, maxJumpM = 80.0)
		} else {
			System.arraycopy(derivObs, 0, derivFilt, 0, nU)
		}
		zeroPhaseFilterChunks(work3A, nU, 3, grid.tU, derivFilt, tauS, fs.zp, work3C, fs.chunkIn, fs.chunkOut, fs.chunkT, pacer)
		alphaFilt[k] = copyTrimFloat(work3C, 3, trim, nTrim, workspace?.alphaFilt?.get(k) ?: FloatArray(nTrim * 3))

		if (slotHasAccel[k]) {
			val rmsA = aggregateSlotAccelBins(input, grid, bi, observedQOk, rawImuValid, rawImuJump, work3A, observedAOk)
			if (rmsA < 0.01) {
				slotHasAccel[k] = false
				aFilt[k] = null
			} else {
				if (bridgeFlickerRuns) {
					bridgeVec3FlickerRuns(work3A, observedAOk, aFiltValidU, grid.tU, grid.bridgeOk, qFiltValidU, nU, GAP_RESET_S, maxJumpM = 15.0)
					clearShortFilterIslands(aFiltValidU, observedAOk, nU)
				} else {
					System.arraycopy(observedAOk, 0, aFiltValidU, 0, nU)
				}
				if (workspace == null) {
					aRawU[k] = copyTrimFloat(work3A, 3, trim, nTrim)
					aFiltOk[k] = BooleanArray(nTrim) { aFiltValidU[trim + it] }
				}
				zeroPhaseFilterChunks(work3A, nU, 3, grid.tU, aFiltValidU, tauS, fs.zp, work3B, fs.chunkIn, fs.chunkOut, fs.chunkT, pacer)
				val aOkOut = workspace?.aOk?.get(k) ?: BooleanArray(nTrim)
				observedAOk.copyInto(aOkOut, 0, trim, trim + nTrim)
				accelOk[k] = aOkOut
				aFilt[k] = copyTrimFloat(work3B, 3, trim, nTrim, workspace?.aFilt?.get(k) ?: FloatArray(nTrim * 3))
			}
		}

		val qOkOut = workspace?.qOk?.get(k) ?: BooleanArray(nTrim)
		observedQOk.copyInto(qOkOut, 0, trim, trim + nTrim)
		imuOkOut[k] = qOkOut
	}
}

private fun populatePriorPolarity(
	input: CaptureInput,
	usable: IntArray,
	rawIdxForSlot: IntArray,
	slotIsImu: BooleanArray,
	slotHasAccel: BooleanArray,
	priorPolO24: IntArray,
	priorPolQuar: BooleanArray,
) {
	val priorO24In = input.priorPolarityO24Idx
	val priorQuarIn = input.priorPolarityQuarantined
	if (priorO24In == null && priorQuarIn == null) return
	for (k in usable) {
		if (!slotIsImu[k] || !slotHasAccel[k]) continue
		val bi = rawIdxForSlot[k]
		if (bi < 0) continue
		val qFlag = priorQuarIn != null && bi < priorQuarIn.size && priorQuarIn[bi]
		priorPolQuar[k] = qFlag
		val rawOp = if (qFlag) {
			0
		} else if (priorO24In != null && bi < priorO24In.size) {
			priorO24In[bi]
		} else {
			0
		}
		priorPolO24[k] = if (rawOp in 1 until IkMath.O24_COUNT) rawOp else 0
	}
}

// -----------------------------------------------------------------------
// Stage 0A public pinned entry point
// -----------------------------------------------------------------------

private class CtrlPreprocessBundle(
	val pos: Array<FloatArray?>,
	val acc: Array<FloatArray?>,
	val valid: Array<BooleanArray>,
	val hasHandRotInput: Boolean,
	val rot: Array<FloatArray?>,
	val needReset: Array<BooleanArray?>,
	val rotUsable: BooleanArray,
	val posRaw: Array<FloatArray?>,
	val rotRaw: Array<FloatArray?>,
	val filtOk: Array<BooleanArray?>,
	val rotFiltOk: Array<BooleanArray?>,
)

private fun UnifiedCalibrationSolver.preprocessControllersAll(
	input: CaptureInput,
	grid: UniformTimeGrid,
	ySteps: SparseYSteps,
	hmdPosTrim: FloatArray,
	rawIdxForSlot: IntArray,
	trim: Int,
	nTrim: Int,
	tauS: Double,
	fs: FilterScratch,
	workspace: IdentificationScratch?,
	pacer: CooperativePacer?,
	includeCtrl: Boolean,
): CtrlPreprocessBundle {
	val nU = grid.nU
	val fsWork = 1.0 / grid.dt
	val ctrlPosOut = arrayOfNulls<FloatArray>(2)
	val ctrlAccOut = arrayOfNulls<FloatArray>(2)
	val ctrlValidOut = Array(2) { BooleanArray(nTrim) }
	val hasHandRotInput = includeCtrl && (input.hasHandRotL != null || input.hasHandRotR != null)
	val ctrlRotOut = arrayOfNulls<FloatArray>(2)
	val ctrlNeedResetOut = arrayOfNulls<BooleanArray>(2)
	val ctrlRotUsableOut = BooleanArray(2)
	val ctrlPosRawOut = arrayOfNulls<FloatArray>(2)
	val ctrlRotRawOut = arrayOfNulls<FloatArray>(2)
	val ctrlFiltOkOut = arrayOfNulls<BooleanArray>(2)
	val ctrlRotFiltOkOut = arrayOfNulls<BooleanArray>(2)
	if (!includeCtrl) {
		return CtrlPreprocessBundle(
			ctrlPosOut, ctrlAccOut, ctrlValidOut, hasHandRotInput, ctrlRotOut,
			ctrlNeedResetOut, ctrlRotUsableOut, ctrlPosRawOut, ctrlRotRawOut, ctrlFiltOkOut, ctrlRotFiltOkOut,
		)
	}
	val nRaw = input.nFrames
	val hasHands = arrayOf(input.hasHandL, input.hasHandR)
	val handPoss = arrayOf(input.handPosL, input.handPosR)
	val hasHandRots = arrayOf(input.hasHandRotL, input.hasHandRotR)
	val handRots = arrayOf(input.handRotL, input.handRotR)
	val handNeedRsts = arrayOf(input.handNeedResetL, input.handNeedResetR)
	val keepCtrlRaw = workspace == null
	val ctrlLongFrz = Array(2) { BooleanArray(nTrim) }
	val ctrlJump = Array(2) { BooleanArray(nTrim) }
	val validU = fs.quatValid
	val filtValidU = fs.qFiltValid
	val coresetValidU = fs.aFiltValid
	val ctrlRi = fs.hmdRi
	for (s in 0 until 2) {
		val hh = hasHands[s] ?: continue
		val hp = handPoss[s] ?: continue
		if (!prepCtrlPosCore(
				tRaw = input.tSec,
				nRaw = nRaw,
				t0Raw = grid.t0Raw,
				tU = grid.tU,
				nearIdx = grid.nearIdx,
				binStart = grid.binStart,
				binEnd = grid.binEnd,
				ctrlRiOut = ctrlRi,
				gapOk = grid.gapOk,
				yStepArray = null,
				ySteps = ySteps,
				hh = hh,
				hp = hp,
				hmdPosRaw = input.hmdPos,
				hmdPosTrim = hmdPosTrim,
				trim = trim,
				nTrim = nTrim,
				fsWork = fsWork,
				work3A = fs.work3A,
				validU = validU,
				filtValidU = filtValidU,
				coresetValidU = coresetValidU,
				longFreezeOut = ctrlLongFrz[s],
				jumpOut = ctrlJump[s],
			)
		) {
			continue
		}
		if (keepCtrlRaw) {
			ctrlPosRawOut[s] = copyTrimFloat(fs.work3A, 3, trim, nTrim)
			ctrlFiltOkOut[s] = BooleanArray(nTrim) { filtValidU[trim + it] }
		}
		zeroPhaseFilterChunks(fs.work3A, nU, 3, grid.tU, filtValidU, tauS, fs.zp, fs.work3B, fs.chunkIn, fs.chunkOut, fs.chunkT, pacer)
		ctrlPosOut[s] = copyTrimFloat(fs.work3B, 3, trim, nTrim, workspace?.ctrlPosOut?.get(s) ?: FloatArray(nTrim * 3))

		fillDerivObservedMask(validU, filtValidU, nU, fs.derivObs)
		uniformGrad(fs.work3B, nU, 3, grid.dt, fs.work3A, fs.derivObs)
		zeroPhaseFilterChunks(fs.work3A, nU, 3, grid.tU, fs.derivObs, tauS, fs.zp, fs.work3C, fs.chunkIn, fs.chunkOut, fs.chunkT, pacer)
		uniformGrad(fs.work3C, nU, 3, grid.dt, fs.work3A, fs.derivObs)
		zeroPhaseFilterChunks(fs.work3A, nU, 3, grid.tU, fs.derivObs, tauS, fs.zp, fs.work3B, fs.chunkIn, fs.chunkOut, fs.chunkT, pacer)
		ctrlAccOut[s] = copyTrimFloat(fs.work3B, 3, trim, nTrim, workspace?.ctrlAccOut?.get(s) ?: FloatArray(nTrim * 3))

		for (i in 0 until nTrim) ctrlValidOut[s][i] = coresetValidU[trim + i]
		val hhr = hasHandRots[s]
		val hr = handRots[s]
		if (hasHandRotInput && hhr != null && hr != null) {
			preprocessControllerHandRot(
				input, pacer, s, rawIdxForSlot, ctrlRi, grid.tU, validU, filtValidU,
				hhr, hr, handNeedRsts[s], trim, nTrim, tauS, fs, ctrlRotOut, ctrlNeedResetOut, ctrlRotUsableOut,
				ctrlRotRawOut = if (keepCtrlRaw) ctrlRotRawOut else null,
				ctrlRotFiltOkOut = if (keepCtrlRaw) ctrlRotFiltOkOut else null,
			)
		}
	}

	if (ctrlPosOut[0] != null && ctrlPosOut[1] != null) {
		val minFrzBins = max(8, (0.50 * fsWork).roundToInt())
		val mergeBins = max(16, (2.00 * fsWork).roundToInt())
		val tailBins = max(8, (0.50 * fsWork).roundToInt())
		val f0 = ctrlLongFrz[0]
		val f1 = ctrlLongFrz[1]
		val j0 = ctrlJump[0]
		val j1 = ctrlJump[1]
		val v0 = ctrlValidOut[0]
		val v1 = ctrlValidOut[1]
		var u = 0
		while (u < nTrim) {
			if (!f0[u] && !f1[u]) {
				u++
				continue
			}
			val clLo = u
			var clHi = u
			var cnt0 = 0
			var cnt1 = 0
			var scan = u
			while (scan < nTrim) {
				if (f0[scan] || f1[scan]) {
					if (f0[scan]) cnt0++
					if (f1[scan]) cnt1++
					clHi = scan
					scan++
				} else if (scan - clHi <= mergeBins) {
					scan++
				} else {
					break
				}
			}
			if (cnt0 >= minFrzBins && cnt1 >= minFrzBins) {
				val lo = max(0, clLo - 2)
				val hi = min(nTrim - 1, clHi + tailBins)
				var anyJump = false
				for (g in lo..hi) {
					if (j0[g] || j1[g]) {
						anyJump = true
						break
					}
				}
				if (anyJump) {
					for (g in lo..hi) {
						v0[g] = false
						v1[g] = false
						ctrlFiltOkOut[0]?.set(g, false)
						ctrlFiltOkOut[1]?.set(g, false)
					}
				}
			}
			u = clHi + 1
		}
	}
	return CtrlPreprocessBundle(
		ctrlPosOut, ctrlAccOut, ctrlValidOut, hasHandRotInput, ctrlRotOut,
		ctrlNeedResetOut, ctrlRotUsableOut, ctrlPosRawOut, ctrlRotRawOut, ctrlFiltOkOut, ctrlRotFiltOkOut,
	)
}

internal fun UnifiedCalibrationSolver.preprocessCapture(
	input: CaptureInput,
	pacer: CooperativePacer? = null,
	workspace: IdentificationScratch? = null,
	bridgeFlickerRuns: Boolean = true,
): PreprocessedStream? {
	checkCalculation(pacer)
	val nRaw = input.nFrames
	if (nRaw < 8) return null
	val dur = input.tSec[nRaw - 1] - input.tSec[0]
	if (!dur.isFinite() || dur < 0.25 || dur > 301.0) return null
	for (i in 1 until nRaw) {
		if (!input.tSec[i].isFinite() || input.tSec[i] < input.tSec[i - 1]) return null
	}

	val fsWork = 40.0
	val grid = buildUniformTimeGrid(input, fsWork)
	val nU = grid.nU
	if (workspace != null && workspace.limit < nU) return null
	val fs = workspace?.filter ?: FilterScratch(nU)

	val rawIdxForSlot = IntArray(MAX_BODY_SLOTS) { -1 }
	val slotIsImu = BooleanArray(MAX_BODY_SLOTS) { true }
	val slotHasAccel = BooleanArray(MAX_BODY_SLOTS) { true }
	val activeSlots = discoverActiveSlots(input, grid, rawIdxForSlot, slotIsImu, slotHasAccel)
	if (activeSlots.isEmpty()) return null

	val tauS = 1.0 / (2.0 * PI * min(FC_WORK_HZ, 0.45 * fsWork))
	val rawTrim = min((0.50 * fsWork).roundToInt(), nU / 10)
	val trim = if (nU - 2 * rawTrim >= 20) rawTrim else 0
	val nTrim = nU - 2 * trim
	val tTrim = DoubleArray(nTrim) { grid.tU[trim + it] - grid.tU[trim] }

	// 0. Guard startup (0,0,0) HMD / identity-IMU connect prefixes, stitch vertical Guardian steps, split splice breaks.
	val maxHmdNorm = computeMaxHmdNorm(input)
	val uninitImuMask = buildStartupUninitializedImuMask(input, activeSlots, rawIdxForSlot, maxHmdNorm)
	var hadGlobalUninit = false
	for (ri in 0 until nRaw) {
		if (uninitImuMask[ri]) {
			hadGlobalUninit = true
			break
		}
	}
	val ySteps = SparseYSteps()
	val spliceBreaksList = detectHmdStepAndSpliceBreaks(
		input, activeSlots, rawIdxForSlot, grid.nearIdx, grid.tU, trim, maxHmdNorm, uninitImuMask, grid.gapOk, grid.bridgeOk, ySteps,
	)

	// 1. HMD pose & kinematics
	val hmd = preprocessHmdKinematics(input, grid, maxHmdNorm, ySteps, trim, nTrim, tauS, fs, workspace, pacer, bridgeFlickerRuns)

	// 2. Controllers with G1 bit-identical freeze, G2 jump despiker & optional hand-rotation filtering
	val ctrl = preprocessControllersAll(
		input, grid, ySteps, hmd.pos, rawIdxForSlot, trim, nTrim, tauS, fs, workspace, pacer, includeCtrl = true,
	)

	// 3. Active body trackers (streamed one tracker at a time reusing FilterScratch)
	val qFilt = arrayOfNulls<FloatArray>(MAX_BODY_SLOTS)
	val aFilt = arrayOfNulls<FloatArray>(MAX_BODY_SLOTS)
	val wFilt = arrayOfNulls<FloatArray>(MAX_BODY_SLOTS)
	val alphaFilt = arrayOfNulls<FloatArray>(MAX_BODY_SLOTS)
	val imuOkOut = arrayOfNulls<BooleanArray>(MAX_BODY_SLOTS)
	val accelOk = arrayOfNulls<BooleanArray>(MAX_BODY_SLOTS)
	val qRawU = arrayOfNulls<FloatArray>(MAX_BODY_SLOTS)
	val aRawU = arrayOfNulls<FloatArray>(MAX_BODY_SLOTS)
	val qFiltOk = arrayOfNulls<BooleanArray>(MAX_BODY_SLOTS)
	val aFiltOk = arrayOfNulls<BooleanArray>(MAX_BODY_SLOTS)
	preprocessBodyTrackers(
		input, pacer, activeSlots, rawIdxForSlot, slotHasAccel, grid, uninitImuMask, hadGlobalUninit,
		trim, nTrim, tauS, fs, workspace, bridgeFlickerRuns, qFilt, aFilt, wFilt, alphaFilt, imuOkOut, accelOk,
		qRawU, aRawU, qFiltOk, aFiltOk,
	)

	if (hmd.ok.none { it }) return null
	val usable = activeSlots.filter { k ->
		val ok = imuOkOut[k] ?: return@filter false
		var count = 0
		for (i in 0 until nTrim) if (ok[i]) count++
		if (count <= nTrim / 2) rawIdxForSlot[k] = -1
		count > nTrim / 2
	}.toIntArray()
	// All stand-relative rotations must be anchored in one observed physical pose (not fabricated
	// by bin-aware resampling across disjoint raw timestamps where sensors never co-existed).
	if (usable.isEmpty() || (0 until nTrim).none { i -> hmd.ok[i] && usable.all { imuOkOut[it]!![i] } }) return null
	var hasRawSharedPose = false
	for (ri in 0 until input.nFrames) {
		var allRaw = true
		for (k in usable) {
			if (!isSlotConnectedRaw(input, ri, rawIdxForSlot[k])) {
				allRaw = false
				break
			}
		}
		if (allRaw) {
			hasRawSharedPose = true
			break
		}
	}
	if (!hasRawSharedPose) return null

	val armsModesOut = Array(MAX_BODY_SLOTS) { k ->
		val bi = rawIdxForSlot[k]
		val arr = input.armsResetModes
		if (bi >= 0 && arr != null && bi < arr.size) arr[bi] else ArmsResetModes.BACK
	}
	val priorPolO24 = IntArray(MAX_BODY_SLOTS)
	val priorPolQuar = BooleanArray(MAX_BODY_SLOTS)
	populatePriorPolarity(input, usable, rawIdxForSlot, slotIsImu, slotHasAccel, priorPolO24, priorPolQuar)

	return PreprocessedStream(
		fs = fsWork,
		dt = grid.dt,
		n = nTrim,
		tSec = tTrim,
		activeSlots = usable,
		rawIdxForSlot = rawIdxForSlot,
		slotIsImu = slotIsImu,
		slotHasAccel = slotHasAccel,
		hmdPos = hmd.pos,
		hmdVel = hmd.vel,
		hmdAcc = hmd.acc,
		hmdQuat = hmd.quat,
		hmdW = hmd.w,
		hmdAlpha = hmd.alpha,
		hmdOk = hmd.ok,
		ctrlPos = ctrl.pos,
		ctrlAcc = ctrl.acc,
		ctrlValid = ctrl.valid,
		hasHandRotInput = ctrl.hasHandRotInput,
		ctrlRot = ctrl.rot,
		ctrlNeedReset = ctrl.needReset,
		ctrlRotUsable = ctrl.rotUsable,
		qFilt = qFilt,
		aFilt = aFilt,
		wFilt = wFilt,
		alphaFilt = alphaFilt,
		imuOk = imuOkOut,
		accelOk = accelOk,
		armsResetModes = armsModesOut,
		spliceBreakTimes = DoubleArray(spliceBreaksList.size) { spliceBreaksList[it] },
		priorPolarityO24Idx = priorPolO24,
		priorPolarityQuarantined = priorPolQuar,
		hmdPosRaw = hmd.posRaw,
		hmdQuatRaw = hmd.quatRaw,
		hmdFiltOk = hmd.filtOk,
		qRawU = qRawU,
		aRawU = aRawU,
		qFiltOk = qFiltOk,
		aFiltOk = aFiltOk,
		ctrlPosRaw = ctrl.posRaw,
		ctrlRotRaw = ctrl.rotRaw,
		ctrlFiltOk = ctrl.filtOk,
		ctrlRotFiltOk = ctrl.rotFiltOk,
	)
}

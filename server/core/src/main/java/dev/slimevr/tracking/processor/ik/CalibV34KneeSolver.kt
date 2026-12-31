package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_GEOM
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.DT_GRID
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_CHUNK_OK
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_DERIV_OBS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_OBSERVED
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.GRID_HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_L_SH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_L_TH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_R_SH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_R_TH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.hasFlag
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.round
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Standalone 10 Hz two-tracker knee offset and relative-yaw solver (port of `knee_solver.py`).
 *
 * Applies 2 cascaded zero-phase 2nd-order critically damped (svf4) `sosfiltfilt` passes at 10 Hz
 * to all 9 unprojected `R_lin` matrix entries (row-major from sensor quaternion) and 3 `lin_acc`
 * components on contiguous `chunk_ok` runs, computes centered `d2(R_lin)/dt2`, runs a 24-angle
 * global linear least-squares scan (plus `dphiInit`) via streaming 6x6 Givens QR, and refines the
 * 7-parameter residual `(u_th[3], u_an[3], dphi)` with component-wise Cauchy IRLS-LM matching
 * `scipy.optimize.least_squares(..., loss="cauchy", f_scale=fsc)`.
 *
 * Memory safety (`-Xmx128M`):
 * - Uses overlapping tiled float64 SOS filtering (`TILE_LEN = 4096`, `HALO_LEN = 200`, ~36 KiB
 *   reusable scratch) so no full-length `DoubleArray(n)` is ever allocated while staying accurate
 *   to float64 machine precision for arbitrarily long contiguous chunks.
 * - Compacts filtered `K` and `a` directly into per-axis `FloatArray(nBase)` buffers (`<= 317 KiB`
 *   at 79,200 frames, well under the 512 KiB G1 region half) and solves L/R sequentially.
 */
internal object CalibV34KneeSolver {

	private const val FC_HZ: Double = 10.0
	private const val MIN_USED_FRAMES: Int = 20
	private const val MIN_CHUNK_FILT: Int = 12
	private const val FTZ_EPS: Double = 1e-20
	private const val TILE_LEN: Int = 4096
	private const val HALO_LEN: Int = 200 // (0.5095)^96 ~ 7.7e-29 per pass; 2x margin for 2 passes
	private const val NUM_ANGLE_CANDS: Int = 24
	private const val CAUCHY_F_SCALE_MIN: Double = 0.15
	private const val MAD_TO_SIGMA: Double = 1.4826
	private const val MAX_LM_ITERS: Int = 80
	private const val LM_XTOL: Double = 1e-9
	private const val LM_FTOL: Double = 1e-12
	private const val QR_COND_TOL: Double = 1e-10
	private const val TWO_PI: Double = 2.0 * PI

	private fun unavailable(nUsed: Int = 0): CalibV34KneeSide = CalibV34KneeSide(
		available = false,
		uThBoard = DoubleArray(3),
		uAnBoard = DoubleArray(3),
		dphiRad = 0.0,
		nUsed = nUsed,
		rmsMps2 = Double.NaN,
	)

	/**
	 * Solve `(u_th_board, u_an_board, dphi_rad)` on all valid paired 10 Hz frames for one leg.
	 *
	 * Reads `FLAG_CHUNK_OK` from `thSensor.flags` / `anSensor.flags`, and reads
	 * `FLAG_OBSERVED | FLAG_DERIV_OBS` from `thMaskOverride` / `anMaskOverride` when provided
	 * (otherwise from `sensor.flags`).
	 */
	fun solveKneeOffsets10Hz(
		thSensor: CalibV34PrecondSensor,
		anSensor: CalibV34PrecondSensor,
		dt: Double = DT_GRID,
		dphiInit: Double = 0.0,
		thMaskOverride: ByteArray? = null,
		anMaskOverride: ByteArray? = null,
	): CalibV34KneeSide {
		val n = thSensor.nGrid
		if (!thSensor.present || !anSensor.present || !thSensor.hasAcceleration || !anSensor.hasAcceleration) {
			return unavailable()
		}
		if (n < MIN_USED_FRAMES || anSensor.nGrid != n || dt <= 0.0 || !dt.isFinite()) {
			return unavailable()
		}
		val thMask = if (thMaskOverride != null && thMaskOverride.size == n) thMaskOverride else thSensor.flags
		val anMask = if (anMaskOverride != null && anMaskOverride.size == n) anMaskOverride else anSensor.flags

		val baseOk = BooleanArray(n)
		var nBase = 0
		val obsAndDeriv = FLAG_OBSERVED or FLAG_DERIV_OBS
		for (i in 0 until n) {
			val ckOk = hasFlag(thSensor.flags, i, FLAG_CHUNK_OK) && hasFlag(anSensor.flags, i, FLAG_CHUNK_OK)
			val thOk = (thMask[i].toInt() and obsAndDeriv) == obsAndDeriv
			val anOk = (anMask[i].toInt() and obsAndDeriv) == obsAndDeriv
			if (ckOk && thOk && anOk) {
				baseOk[i] = true
				nBase++
			}
		}
		if (nBase < MIN_USED_FRAMES) return unavailable()

		val sos = CalibV34Precond.buildSos(isButter = false, fcHz = FC_HZ, fsHz = GRID_HZ)
		val wantPad = max(12, round(3.0 / (2.0 * PI * FC_HZ) * GRID_HZ).toInt())
		val maxWin = TILE_LEN + 2 * HALO_LEN
		val buf = DoubleArray(maxWin)
		val extBuf = DoubleArray(maxWin + 2 * wantPad + 4)

		val kTh = Array(9) { FloatArray(nBase) }
		val aTh = Array(3) { FloatArray(nBase) }
		val kAn = Array(9) { FloatArray(nBase) }
		val aAn = Array(3) { FloatArray(nBase) }

		prepSensor10Hz(thSensor, baseOk, sos, wantPad, dt, buf, extBuf, kTh, aTh)
		prepSensor10Hz(anSensor, baseOk, sos, wantPad, dt, buf, extBuf, kAn, aAn)

		// Filter out any non-finite rows produced by invalid raw samples inside valid chunks.
		var nUsed = 0
		for (i in 0 until nBase) {
			if (isRowFinite(kTh, aTh, kAn, aAn, i)) {
				if (nUsed != i) copyRow(kTh, aTh, kAn, aAn, i, nUsed)
				nUsed++
			}
		}
		if (nUsed < MIN_USED_FRAMES) return unavailable(nUsed)

		// 24-angle global linear LS scan + dphiInit
		val bestLin = scanBestLinearAngle(kTh, aTh, kAn, aAn, nUsed, dphiInit)
		if (!bestLin.valid) return unavailable(nUsed)

		// Component-wise Cauchy IRLS-LM refinement over p = [u_th(3), u_an(3), dphi]
		val p = bestLin.p
		val fsc = computeInitialCauchyScale(kTh, aTh, kAn, aAn, nUsed, p)
		refineCauchyLm(kTh, aTh, kAn, aAn, nUsed, p, fsc)

		val dphi = wrapMinusPiToPi(p[6])
		p[6] = dphi
		val rms = computeRmsMps2(kTh, aTh, kAn, aAn, nUsed, p)

		return CalibV34KneeSide(
			available = true,
			uThBoard = doubleArrayOf(p[0], p[1], p[2]),
			uAnBoard = doubleArrayOf(p[3], p[4], p[5]),
			dphiRad = dphi,
			nUsed = nUsed,
			rmsMps2 = rms,
		)
	}

	/**
	 * Solve both left and right knee hinge offsets sequentially from [precond], optionally using
	 * `BAND_GEOM` masks from [balance]. Returns unavailable sides when sensors are missing.
	 */
	fun solveBoth(
		precond: CalibV34PrecondResult,
		balance: CalibV34BalanceResult? = null,
		dphiInitL: Double = 0.0,
		dphiInitR: Double = 0.0,
	): CalibV34KneeResult {
		val dt = balance?.dtS ?: DT_GRID
		val geomMasks = balance?.bandMasks?.getOrNull(BAND_GEOM)
		val left = solveSide(precond, S_L_TH, S_L_SH, dt, dphiInitL, geomMasks)
		val right = solveSide(precond, S_R_TH, S_R_SH, dt, dphiInitR, geomMasks)
		return CalibV34KneeResult(left = left, right = right)
	}

	private fun solveSide(
		precond: CalibV34PrecondResult,
		thIdx: Int,
		anIdx: Int,
		dt: Double,
		dphiInit: Double,
		geomMasks: Array<ByteArray?>?,
	): CalibV34KneeSide {
		val th = precond.sensors.getOrNull(thIdx) ?: return unavailable()
		val an = precond.sensors.getOrNull(anIdx) ?: return unavailable()
		val thMask = geomMasks?.getOrNull(thIdx)
		val anMask = geomMasks?.getOrNull(anIdx)
		return solveKneeOffsets10Hz(
			thSensor = th,
			anSensor = an,
			dt = dt,
			dphiInit = dphiInit,
			thMaskOverride = thMask,
			anMaskOverride = anMask,
		)
	}

	private fun prepSensor10Hz(
		sensor: CalibV34PrecondSensor,
		baseOk: BooleanArray,
		sos: DoubleArray,
		wantPad: Int,
		dt: Double,
		buf: DoubleArray,
		extBuf: DoubleArray,
		kOut: Array<FloatArray>,
		aOut: Array<FloatArray>,
	) {
		val n = sensor.nGrid
		val flags = sensor.flags
		val invDt2 = 1.0 / (dt * dt)

		for (c in 0 until 9) {
			filterChannelTiled(sensor, flags, baseOk, c, sos, wantPad, invDt2, true, buf, extBuf, kOut[c])
		}
		for (axis in 0 until 3) {
			filterChannelTiled(sensor, flags, baseOk, 9 + axis, sos, wantPad, invDt2, false, buf, extBuf, aOut[axis])
		}
	}

	/**
	 * Apply 2 cascaded zero-phase `sosfiltfilt` passes (svf4, 10 Hz) per contiguous `chunk_ok`
	 * run using overlapping float64 tiles so peak scratch stays under 40 KiB regardless of `n`.
	 * When [takeD2] is true, writes centered `d2/dt2` at `baseOk` frames; otherwise writes the
	 * filtered sample value directly.
	 */
	private fun filterChannelTiled(
		sensor: CalibV34PrecondSensor,
		flags: ByteArray,
		baseOk: BooleanArray,
		channel: Int,
		sos: DoubleArray,
		wantPad: Int,
		invDt2: Double,
		takeD2: Boolean,
		buf: DoubleArray,
		extBuf: DoubleArray,
		dstCompact: FloatArray,
	) {
		val n = flags.size
		var outIdx = 0
		var i = 0
		while (i < n) {
			if (!hasFlag(flags, i, FLAG_CHUNK_OK)) {
				i++
				continue
			}
			val s = i
			while (i < n && hasFlag(flags, i, FLAG_CHUNK_OK)) i++
			val e = i
			val m = e - s

			var tStart = s
			while (tStart < e) {
				val tEnd = min(e, tStart + TILE_LEN)
				val needFilt = m >= MIN_CHUNK_FILT
				val wStart = if (needFilt) max(s, tStart - HALO_LEN) else max(s, tStart - 2)
				val wEnd = if (needFilt) min(e, tEnd + HALO_LEN) else min(e, tEnd + 2)
				val wLen = wEnd - wStart

				loadChannelWindow(sensor, channel, wStart, wLen, buf)
				if (needFilt) {
					val pad = min(m - 1, wantPad)
					val leftPad = if (wStart == s) pad else 0
					val rightPad = if (wEnd == e) pad else 0
					sosFiltFiltOnce(buf, wLen, sos, leftPad, rightPad, buf, extBuf)
					sosFiltFiltOnce(buf, wLen, sos, leftPad, rightPad, buf, extBuf)
				}

				for (g in tStart until tEnd) {
					if (!baseOk[g]) continue
					val v = if (takeD2) {
						evalD2At(buf, wStart, s, e, g, invDt2)
					} else {
						buf[g - wStart]
					}
					dstCompact[outIdx++] = v.toFloat()
				}
				tStart = tEnd
			}
		}
	}

	private fun evalD2At(buf: DoubleArray, wStart: Int, s: Int, e: Int, g: Int, invDt2: Double): Double {
		if (e - s < 3) return 0.0
		val center = when {
			g == s -> s + 1
			g == e - 1 -> e - 2
			else -> g
		}
		val ci = center - wStart
		return (buf[ci + 1] - 2.0 * buf[ci] + buf[ci - 1]) * invDt2
	}

	private fun loadChannelWindow(
		sensor: CalibV34PrecondSensor,
		channel: Int,
		wStart: Int,
		wLen: Int,
		dst: DoubleArray,
	) {
		when (channel) {
			9 -> {
				val src = sensor.vx
				for (k in 0 until wLen) dst[k] = src[wStart + k].toDouble()
			}

			10 -> {
				val src = sensor.vy
				for (k in 0 until wLen) dst[k] = src[wStart + k].toDouble()
			}

			11 -> {
				val src = sensor.vz
				for (k in 0 until wLen) dst[k] = src[wStart + k].toDouble()
			}

			else -> {
				val qx = sensor.qx
				val qy = sensor.qy
				val qz = sensor.qz
				val qw = sensor.qw
				for (k in 0 until wLen) {
					val idx = wStart + k
					dst[k] = quatMat3Elem(
						qx[idx].toDouble(),
						qy[idx].toDouble(),
						qz[idx].toDouble(),
						qw[idx].toDouble(),
						channel,
					)
				}
			}
		}
	}

	private fun quatMat3Elem(qx: Double, qy: Double, qz: Double, qw: Double, c: Int): Double {
		val n = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
		val inv = if (n > 1e-12) 1.0 / n else 1.0
		val ux = qx * inv
		val uy = qy * inv
		val uz = qz * inv
		val uw = qw * inv
		return when (c) {
			0 -> 1.0 - 2.0 * (uy * uy + uz * uz)
			1 -> 2.0 * (ux * uy - uz * uw)
			2 -> 2.0 * (ux * uz + uy * uw)
			3 -> 2.0 * (ux * uy + uz * uw)
			4 -> 1.0 - 2.0 * (ux * ux + uz * uz)
			5 -> 2.0 * (uy * uz - ux * uw)
			6 -> 2.0 * (ux * uz - uy * uw)
			7 -> 2.0 * (uy * uz + ux * uw)
			else -> 1.0 - 2.0 * (ux * ux + uy * uy)
		}
	}

	private fun sosFiltFiltOnce(
		src: DoubleArray,
		m: Int,
		sos: DoubleArray,
		leftPad: Int,
		rightPad: Int,
		dst: DoubleArray,
		ext: DoubleArray,
	) {
		val x0 = src[0]
		val xLast = src[m - 1]
		for (j in 0 until leftPad) {
			ext[j] = 2.0 * x0 - src[leftPad - j]
		}
		System.arraycopy(src, 0, ext, leftPad, m)
		for (j in 0 until rightPad) {
			ext[leftPad + m + j] = 2.0 * xLast - src[m - 2 - j]
		}
		val extLen = m + leftPad + rightPad
		val b0 = sos[0]
		val b1 = sos[1]
		val b2 = sos[2]
		val a1 = sos[3]
		val a2 = sos[4]
		val zi0 = sos[5]
		val zi1 = sos[6]

		var z0 = zi0 * ext[0]
		var z1 = zi1 * ext[0]
		for (j in 0 until extLen) {
			val x = ext[j]
			val y = b0 * x + z0
			z0 = b1 * x - a1 * y + z1
			z1 = b2 * x - a2 * y
			if (abs(z0) < FTZ_EPS) z0 = 0.0
			if (abs(z1) < FTZ_EPS) z1 = 0.0
			ext[j] = y
		}

		z0 = zi0 * ext[extLen - 1]
		z1 = zi1 * ext[extLen - 1]
		for (j in extLen - 1 downTo 0) {
			val x = ext[j]
			val y = b0 * x + z0
			z0 = b1 * x - a1 * y + z1
			z1 = b2 * x - a2 * y
			if (abs(z0) < FTZ_EPS) z0 = 0.0
			if (abs(z1) < FTZ_EPS) z1 = 0.0
			if (j >= leftPad && j < leftPad + m) {
				dst[j - leftPad] = y
			}
		}
	}

	private fun isRowFinite(
		kTh: Array<FloatArray>,
		aTh: Array<FloatArray>,
		kAn: Array<FloatArray>,
		aAn: Array<FloatArray>,
		i: Int,
	): Boolean {
		if (!aTh[0][i].isFinite() || !aTh[1][i].isFinite() || !aTh[2][i].isFinite()) return false
		if (!aAn[0][i].isFinite() || !aAn[1][i].isFinite() || !aAn[2][i].isFinite()) return false
		for (c in 0 until 9) {
			if (!kTh[c][i].isFinite() || !kAn[c][i].isFinite()) return false
		}
		return true
	}

	private fun copyRow(
		kTh: Array<FloatArray>,
		aTh: Array<FloatArray>,
		kAn: Array<FloatArray>,
		aAn: Array<FloatArray>,
		src: Int,
		dst: Int,
	) {
		for (a in 0 until 3) {
			aTh[a][dst] = aTh[a][src]
			aAn[a][dst] = aAn[a][src]
		}
		for (c in 0 until 9) {
			kTh[c][dst] = kTh[c][src]
			kAn[c][dst] = kAn[c][src]
		}
	}

	private class LinScanBest(val valid: Boolean, val p: DoubleArray)

	private fun scanBestLinearAngle(
		kTh: Array<FloatArray>,
		aTh: Array<FloatArray>,
		kAn: Array<FloatArray>,
		aAn: Array<FloatArray>,
		nUsed: Int,
		dphiInit: Double,
	): LinScanBest {
		val rQr = DoubleArray(36)
		val rhsQr = DoubleArray(6)
		val row = DoubleArray(6)
		val uCand = DoubleArray(6)
		val bestP = DoubleArray(7)
		var bestSs = Double.POSITIVE_INFINITY
		var found = false
		val nCands = NUM_ANGLE_CANDS + 1
		val step = TWO_PI / NUM_ANGLE_CANDS
		for (ci in 0 until nCands) {
			val psi = if (ci < NUM_ANGLE_CANDS) -PI + ci * step else dphiInit
			if (!psi.isFinite()) continue
			val ss = solveLinearForAngle(kTh, aTh, kAn, aAn, nUsed, psi, rQr, rhsQr, row, uCand)
			if (ss.isFinite() && allFinite(uCand, 6) && ss < bestSs) {
				bestSs = ss
				for (j in 0 until 6) bestP[j] = uCand[j]
				bestP[6] = psi
				found = true
			}
		}
		return LinScanBest(found, bestP)
	}

	/**
	 * Streaming Givens-QR least squares for fixed `psi`:
	 *   `min_u || [K_t, -R_y(psi) K_a] u - (R_y(psi) a_a - a_t) ||^2`
	 */
	private fun solveLinearForAngle(
		kTh: Array<FloatArray>,
		aTh: Array<FloatArray>,
		kAn: Array<FloatArray>,
		aAn: Array<FloatArray>,
		nUsed: Int,
		psi: Double,
		rQr: DoubleArray,
		rhsQr: DoubleArray,
		row: DoubleArray,
		uOut: DoubleArray,
	): Double {
		rQr.fill(0.0)
		rhsQr.fill(0.0)
		val cp = cos(psi)
		val sp = sin(psi)

		for (t in 0 until nUsed) {
			val aax = aAn[0][t].toDouble()
			val aay = aAn[1][t].toDouble()
			val aaz = aAn[2][t].toDouble()
			val k00 = kAn[0][t].toDouble()
			val k01 = kAn[1][t].toDouble()
			val k02 = kAn[2][t].toDouble()
			val k10 = kAn[3][t].toDouble()
			val k11 = kAn[4][t].toDouble()
			val k12 = kAn[5][t].toDouble()
			val k20 = kAn[6][t].toDouble()
			val k21 = kAn[7][t].toDouble()
			val k22 = kAn[8][t].toDouble()

			// Row 0: [K_t[0,:], -(cp*K_a[0,:] + sp*K_a[2,:])] | (cp*aax + sp*aaz) - atx
			row[0] = kTh[0][t].toDouble()
			row[1] = kTh[1][t].toDouble()
			row[2] = kTh[2][t].toDouble()
			row[3] = -(cp * k00 + sp * k20)
			row[4] = -(cp * k01 + sp * k21)
			row[5] = -(cp * k02 + sp * k22)
			givensUpdate6(rQr, rhsQr, row, (cp * aax + sp * aaz) - aTh[0][t].toDouble())

			// Row 1: [K_t[1,:], -K_a[1,:]] | aay - aty
			row[0] = kTh[3][t].toDouble()
			row[1] = kTh[4][t].toDouble()
			row[2] = kTh[5][t].toDouble()
			row[3] = -k10
			row[4] = -k11
			row[5] = -k12
			givensUpdate6(rQr, rhsQr, row, aay - aTh[1][t].toDouble())

			// Row 2: [K_t[2,:], -(-sp*K_a[0,:] + cp*K_a[2,:])] | (-sp*aax + cp*aaz) - atz
			row[0] = kTh[6][t].toDouble()
			row[1] = kTh[7][t].toDouble()
			row[2] = kTh[8][t].toDouble()
			row[3] = sp * k00 - cp * k20
			row[4] = sp * k01 - cp * k21
			row[5] = sp * k02 - cp * k22
			givensUpdate6(rQr, rhsQr, row, (-sp * aax + cp * aaz) - aTh[2][t].toDouble())
		}

		if (!solveUpperTriangularOrSvd6(rQr, rhsQr, uOut)) return Double.POSITIVE_INFINITY
		return computeSumSq6(kTh, aTh, kAn, aAn, nUsed, uOut, cp, sp)
	}

	private fun givensUpdate6(r: DoubleArray, rhs: DoubleArray, x: DoubleArray, yIn: Double) {
		var y = yIn
		for (i in 0 until 6) {
			val xi = x[i]
			if (xi == 0.0) continue
			val diag = r[i * 6 + i]
			val hyp = hypot(diag, xi)
			if (hyp == 0.0) continue
			val c = diag / hyp
			val s = xi / hyp
			r[i * 6 + i] = hyp
			x[i] = 0.0
			for (j in i + 1 until 6) {
				val rij = r[i * 6 + j]
				val xj = x[j]
				r[i * 6 + j] = c * rij + s * xj
				x[j] = -s * rij + c * xj
			}
			val ri = rhs[i]
			rhs[i] = c * ri + s * y
			y = -s * ri + c * y
		}
	}

	private fun solveUpperTriangularOrSvd6(r: DoubleArray, rhs: DoubleArray, uOut: DoubleArray): Boolean {
		var maxDiag = 0.0
		var minDiag = Double.POSITIVE_INFINITY
		for (i in 0 until 6) {
			val d = abs(r[i * 6 + i])
			if (d > maxDiag) maxDiag = d
			if (d < minDiag) minDiag = d
		}
		if (maxDiag <= 1e-18 || !maxDiag.isFinite()) return false
		if (minDiag > QR_COND_TOL * maxDiag) {
			for (i in 5 downTo 0) {
				var sum = rhs[i]
				for (j in i + 1 until 6) sum -= r[i * 6 + j] * uOut[j]
				uOut[i] = sum / r[i * 6 + i]
			}
			return allFinite(uOut, 6)
		}
		// Rank-deficient fallback matching np.linalg.lstsq truncated SVD via Jacobi on R^T R
		val aTa = DoubleArray(36)
		val aTb = DoubleArray(6)
		for (i in 0 until 6) {
			var g = 0.0
			for (k in 0..i) g += r[k * 6 + i] * rhs[k]
			aTb[i] = g
			for (j in i until 6) {
				var s = 0.0
				for (k in 0..i) s += r[k * 6 + i] * r[k * 6 + j]
				aTa[i * 6 + j] = s
				aTa[j * 6 + i] = s
			}
		}
		return solveSymmetricPseudoinverse(6, aTa, aTb, 1e-15, uOut)
	}

	private fun solveSymmetricPseudoinverse(
		n: Int,
		hSym: DoubleArray,
		rhs: DoubleArray,
		relTol: Double,
		out: DoubleArray,
	): Boolean {
		val nn = n * n
		val eigs = DoubleArray(n)
		val work = DoubleArray(nn)
		val vecs = DoubleArray(nn)
		if (!IkMath.cyclicJacobiSymmetric(n, hSym, 0, eigs, work, vecs, ascending = false, maxSweeps = 30)) {
			return false
		}
		var maxEig = 0.0
		for (i in 0 until n) {
			val ae = abs(eigs[i])
			if (ae > maxEig) maxEig = ae
		}
		val tol = max(1e-24, relTol * maxEig)
		out.fill(0.0)
		for (k in 0 until n) {
			val lam = eigs[k]
			if (lam <= tol) continue
			var dot = 0.0
			for (i in 0 until n) dot += vecs[i * n + k] * rhs[i]
			val coeff = dot / lam
			for (i in 0 until n) out[i] += vecs[i * n + k] * coeff
		}
		return allFinite(out, n)
	}

	private fun computeSumSq6(
		kTh: Array<FloatArray>,
		aTh: Array<FloatArray>,
		kAn: Array<FloatArray>,
		aAn: Array<FloatArray>,
		nUsed: Int,
		u: DoubleArray,
		cp: Double,
		sp: Double,
	): Double {
		var ss = 0.0
		val u0 = u[0]
		val u1 = u[1]
		val u2 = u[2]
		val u3 = u[3]
		val u4 = u[4]
		val u5 = u[5]
		for (t in 0 until nUsed) {
			val vx = aAn[0][t].toDouble() + kAn[0][t] * u3 + kAn[1][t] * u4 + kAn[2][t] * u5
			val vy = aAn[1][t].toDouble() + kAn[3][t] * u3 + kAn[4][t] * u4 + kAn[5][t] * u5
			val vz = aAn[2][t].toDouble() + kAn[6][t] * u3 + kAn[7][t] * u4 + kAn[8][t] * u5
			val rx = (aTh[0][t].toDouble() + kTh[0][t] * u0 + kTh[1][t] * u1 + kTh[2][t] * u2) - (cp * vx + sp * vz)
			val ry = (aTh[1][t].toDouble() + kTh[3][t] * u0 + kTh[4][t] * u1 + kTh[5][t] * u2) - vy
			val rz = (aTh[2][t].toDouble() + kTh[6][t] * u0 + kTh[7][t] * u1 + kTh[8][t] * u2) - (-sp * vx + cp * vz)
			ss += rx * rx + ry * ry + rz * rz
		}
		return ss
	}

	private fun computeInitialCauchyScale(
		kTh: Array<FloatArray>,
		aTh: Array<FloatArray>,
		kAn: Array<FloatArray>,
		aAn: Array<FloatArray>,
		nUsed: Int,
		p: DoubleArray,
	): Double {
		val norms = FloatArray(nUsed)
		val cp = cos(p[6])
		val sp = sin(p[6])
		val u0 = p[0]
		val u1 = p[1]
		val u2 = p[2]
		val u3 = p[3]
		val u4 = p[4]
		val u5 = p[5]
		for (t in 0 until nUsed) {
			val vx = aAn[0][t].toDouble() + kAn[0][t] * u3 + kAn[1][t] * u4 + kAn[2][t] * u5
			val vy = aAn[1][t].toDouble() + kAn[3][t] * u3 + kAn[4][t] * u4 + kAn[5][t] * u5
			val vz = aAn[2][t].toDouble() + kAn[6][t] * u3 + kAn[7][t] * u4 + kAn[8][t] * u5
			val rx = (aTh[0][t].toDouble() + kTh[0][t] * u0 + kTh[1][t] * u1 + kTh[2][t] * u2) - (cp * vx + sp * vz)
			val ry = (aTh[1][t].toDouble() + kTh[3][t] * u0 + kTh[4][t] * u1 + kTh[5][t] * u2) - vy
			val rz = (aTh[2][t].toDouble() + kTh[6][t] * u0 + kTh[7][t] * u1 + kTh[8][t] * u2) - (-sp * vx + cp * vz)
			norms[t] = sqrt(rx * rx + ry * ry + rz * rz).toFloat()
		}
		val med = medianFloatInPlace(norms, nUsed)
		return max(CAUCHY_F_SCALE_MIN, MAD_TO_SIGMA * med)
	}

	/**
	 * Streaming Levenberg-Marquardt IRLS solver minimizing component-wise Cauchy cost
	 *   `0.5 * fsc^2 * sum_i ln(1 + (r_i / fsc)^2)`
	 * over `p = [u_th(3), u_an(3), dphi]`.
	 */
	private fun refineCauchyLm(
		kTh: Array<FloatArray>,
		aTh: Array<FloatArray>,
		kAn: Array<FloatArray>,
		aAn: Array<FloatArray>,
		nUsed: Int,
		p: DoubleArray,
		fsc: Double,
	) {
		val h = DoubleArray(49)
		val hDamped = DoubleArray(49)
		val chol = DoubleArray(49)
		val g = DoubleArray(7)
		val negG = DoubleArray(7)
		val dp = DoubleArray(7)
		val pTry = DoubleArray(7)
		val diag = DoubleArray(7)
		val j0 = DoubleArray(7)
		val j1 = DoubleArray(7)
		val j2 = DoubleArray(7)
		val fsc2 = fsc * fsc
		val invFsc2 = 1.0 / fsc2

		var lambda = 1e-3
		var cost = accumCauchyHg(kTh, aTh, kAn, aAn, nUsed, p, fsc2, invFsc2, true, h, g, j0, j1, j2)

		for (iter in 0 until MAX_LM_ITERS) {
			for (i in 0 until 7) {
				diag[i] = max(h[i * 7 + i], 1e-6)
				negG[i] = -g[i]
			}
			var accepted = false
			var tryCount = 0
			while (tryCount < 16) {
				System.arraycopy(h, 0, hDamped, 0, 49)
				for (i in 0 until 7) hDamped[i * 7 + i] += lambda * diag[i]
				if (!solveSpdOrPin7(hDamped, negG, dp, chol)) {
					lambda = min(1e12, lambda * 10.0)
					tryCount++
					continue
				}
				var pNormSq = 0.0
				var dpNormSq = 0.0
				for (i in 0 until 7) {
					pTry[i] = p[i] + dp[i]
					pNormSq += p[i] * p[i]
					dpNormSq += dp[i] * dp[i]
				}
				val dpNorm = sqrt(dpNormSq)
				val pNorm = sqrt(pNormSq)
				if (dpNorm <= LM_XTOL * (1.0 + pNorm)) {
					return
				}
				val costTry = accumCauchyHg(kTh, aTh, kAn, aAn, nUsed, pTry, fsc2, invFsc2, false, hDamped, g, j0, j1, j2)
				val actRed = cost - costTry
				if (costTry.isFinite() && actRed > 0.0) {
					System.arraycopy(pTry, 0, p, 0, 7)
					val prevCost = cost
					cost = accumCauchyHg(kTh, aTh, kAn, aAn, nUsed, p, fsc2, invFsc2, true, h, g, j0, j1, j2)
					lambda = max(1e-12, lambda / 3.0)
					accepted = true
					if (abs(actRed) <= LM_FTOL * max(1.0, prevCost)) return
					break
				}
				lambda = min(1e12, lambda * 5.0)
				tryCount++
			}
			if (!accepted) return
		}
	}

	private fun accumCauchyHg(
		kTh: Array<FloatArray>,
		aTh: Array<FloatArray>,
		kAn: Array<FloatArray>,
		aAn: Array<FloatArray>,
		nUsed: Int,
		p: DoubleArray,
		fsc2: Double,
		invFsc2: Double,
		accumHg: Boolean,
		h: DoubleArray,
		g: DoubleArray,
		j0: DoubleArray,
		j1: DoubleArray,
		j2: DoubleArray,
	): Double {
		if (accumHg) {
			h.fill(0.0)
			g.fill(0.0)
		}
		val cp = cos(p[6])
		val sp = sin(p[6])
		val u0 = p[0]
		val u1 = p[1]
		val u2 = p[2]
		val u3 = p[3]
		val u4 = p[4]
		val u5 = p[5]
		var cost = 0.0

		for (t in 0 until nUsed) {
			val k00 = kAn[0][t].toDouble()
			val k01 = kAn[1][t].toDouble()
			val k02 = kAn[2][t].toDouble()
			val k10 = kAn[3][t].toDouble()
			val k11 = kAn[4][t].toDouble()
			val k12 = kAn[5][t].toDouble()
			val k20 = kAn[6][t].toDouble()
			val k21 = kAn[7][t].toDouble()
			val k22 = kAn[8][t].toDouble()

			val vx = aAn[0][t].toDouble() + k00 * u3 + k01 * u4 + k02 * u5
			val vy = aAn[1][t].toDouble() + k10 * u3 + k11 * u4 + k12 * u5
			val vz = aAn[2][t].toDouble() + k20 * u3 + k21 * u4 + k22 * u5

			val r0 = (aTh[0][t].toDouble() + kTh[0][t] * u0 + kTh[1][t] * u1 + kTh[2][t] * u2) - (cp * vx + sp * vz)
			val r1 = (aTh[1][t].toDouble() + kTh[3][t] * u0 + kTh[4][t] * u1 + kTh[5][t] * u2) - vy
			val r2 = (aTh[2][t].toDouble() + kTh[6][t] * u0 + kTh[7][t] * u1 + kTh[8][t] * u2) - (-sp * vx + cp * vz)

			val z0 = r0 * r0 * invFsc2
			val z1 = r1 * r1 * invFsc2
			val z2 = r2 * r2 * invFsc2
			cost += 0.5 * fsc2 * (ln(1.0 + z0) + ln(1.0 + z1) + ln(1.0 + z2))

			if (accumHg) {
				j0[0] = kTh[0][t].toDouble()
				j0[1] = kTh[1][t].toDouble()
				j0[2] = kTh[2][t].toDouble()
				j0[3] = -(cp * k00 + sp * k20)
				j0[4] = -(cp * k01 + sp * k21)
				j0[5] = -(cp * k02 + sp * k22)
				j0[6] = sp * vx - cp * vz

				j1[0] = kTh[3][t].toDouble()
				j1[1] = kTh[4][t].toDouble()
				j1[2] = kTh[5][t].toDouble()
				j1[3] = -k10
				j1[4] = -k11
				j1[5] = -k12
				j1[6] = 0.0

				j2[0] = kTh[6][t].toDouble()
				j2[1] = kTh[7][t].toDouble()
				j2[2] = kTh[8][t].toDouble()
				j2[3] = sp * k00 - cp * k20
				j2[4] = sp * k01 - cp * k21
				j2[5] = sp * k02 - cp * k22
				j2[6] = cp * vx + sp * vz

				val w0 = 1.0 / (1.0 + z0)
				val w1 = 1.0 / (1.0 + z1)
				val w2 = 1.0 / (1.0 + z2)
				accumRank1(h, g, j0, w0, r0)
				accumRank1(h, g, j1, w1, r1)
				accumRank1(h, g, j2, w2, r2)
			}
		}
		if (accumHg) {
			for (i in 0 until 7) {
				for (j in i + 1 until 7) h[j * 7 + i] = h[i * 7 + j]
			}
		}
		return cost
	}

	private fun accumRank1(h: DoubleArray, g: DoubleArray, jRow: DoubleArray, w: Double, r: Double) {
		val wr = w * r
		for (a in 0 until 7) {
			val ja = jRow[a]
			if (ja == 0.0) continue
			g[a] += wr * ja
			val wja = w * ja
			val off = a * 7
			for (b in a until 7) {
				val jb = jRow[b]
				if (jb != 0.0) h[off + b] += wja * jb
			}
		}
	}

	private fun solveSpdOrPin7(h: DoubleArray, rhs: DoubleArray, out: DoubleArray, chol: DoubleArray): Boolean {
		if (IkMath.solveSpdCholeskyInPlace(7, h, rhs, out, chol, regEps = 1e-12, strictSpd = true) && allFinite(out, 7)) {
			return true
		}
		return solveSymmetricPseudoinverse(7, h, rhs, 1e-12, out)
	}

	private fun computeRmsMps2(
		kTh: Array<FloatArray>,
		aTh: Array<FloatArray>,
		kAn: Array<FloatArray>,
		aAn: Array<FloatArray>,
		nUsed: Int,
		p: DoubleArray,
	): Double {
		val ss = computeSumSq6(kTh, aTh, kAn, aAn, nUsed, p, cos(p[6]), sin(p[6]))
		return sqrt(ss / nUsed)
	}

	private fun wrapMinusPiToPi(rad: Double): Double {
		var w = (rad + PI) % TWO_PI
		if (w < 0.0) w += TWO_PI
		return w - PI
	}

	private fun allFinite(a: DoubleArray, len: Int): Boolean {
		for (i in 0 until len) {
			if (!a[i].isFinite()) return false
		}
		return true
	}

	private fun medianFloatInPlace(buf: FloatArray, count: Int): Double {
		if (count <= 0) return 0.0
		val mid = count / 2
		val vMid = quickSelectFloat(buf, 0, count - 1, mid).toDouble()
		if ((count and 1) == 1) return vMid
		var maxLeft = Float.NEGATIVE_INFINITY
		for (i in 0 until mid) {
			if (buf[i] > maxLeft) maxLeft = buf[i]
		}
		return 0.5 * (maxLeft.toDouble() + vMid)
	}

	private fun quickSelectFloat(a: FloatArray, loIn: Int, hiIn: Int, k: Int): Float {
		var lo = loIn
		var hi = hiIn
		while (lo < hi) {
			val pivot = a[(lo + hi) ushr 1]
			var i = lo
			var j = hi
			while (i <= j) {
				while (a[i] < pivot) i++
				while (a[j] > pivot) j--
				if (i <= j) {
					val tmp = a[i]
					a[i] = a[j]
					a[j] = tmp
					i++
					j--
				}
			}
			if (j < k) lo = i
			if (k < i) hi = j
		}
		return a[k]
	}
}

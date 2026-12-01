package dev.slimevr.tracking.processor.ik

import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.apache.commons.math3.linear.Array2DRowRealMatrix
import org.apache.commons.math3.linear.ArrayRealVector
import org.apache.commons.math3.linear.CholeskyDecomposition
import org.apache.commons.math3.linear.LUDecomposition
import org.apache.commons.math3.linear.SingularValueDecomposition
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Centralized math helpers for the Pure-Kotlin IK stack.
 * Hot-loop helpers are zero-allocation flat-array routines; non-hot-path matrix factorizations
 * delegate to stock `commons-math3`.
 */
object IkMath {

	@JvmStatic
	fun wrapDeg(deg: Double): Double {
		var x = (deg + 180.0) % 360.0
		if (x < 0.0) x += 360.0
		return x - 180.0
	}

	@JvmStatic
	fun wrapRad(rad: Double): Double {
		var x = (rad + PI) % (2.0 * PI)
		if (x < 0.0) x += 2.0 * PI
		return x - PI
	}

	@JvmStatic
	fun quatToMat3(q: Quaternion, out: DoubleArray) = quatToMat3(q.x.toDouble(), q.y.toDouble(), q.z.toDouble(), q.w.toDouble(), out, 0)

	@JvmStatic
	fun quatToMat3(q: Quaternion, out: DoubleArray, off: Int = 0) = quatToMat3(q.x.toDouble(), q.y.toDouble(), q.z.toDouble(), q.w.toDouble(), out, off)

	@JvmStatic
	fun quatToMat3(x: Double, y: Double, z: Double, w: Double, out: DoubleArray) = quatToMat3(x, y, z, w, out, 0)

	@JvmStatic
	fun quatToMat3(x: Double, y: Double, z: Double, w: Double, out: DoubleArray, off: Int = 0) {
		val n = sqrt(x * x + y * y + z * z + w * w)
		val inv = if (n > 1e-12) 1.0 / n else 1.0
		val qx = x * inv
		val qy = y * inv
		val qz = z * inv
		val qw = w * inv
		val xx = qx * qx
		val yy = qy * qy
		val zz = qz * qz
		val xy = qx * qy
		val xz = qx * qz
		val yz = qy * qz
		val xw = qx * qw
		val yw = qy * qw
		val zw = qz * qw
		out[off + 0] = 1.0 - 2.0 * (yy + zz)
		out[off + 1] = 2.0 * (xy - zw)
		out[off + 2] = 2.0 * (xz + yw)
		out[off + 3] = 2.0 * (xy + zw)
		out[off + 4] = 1.0 - 2.0 * (xx + zz)
		out[off + 5] = 2.0 * (yz - xw)
		out[off + 6] = 2.0 * (xz - yw)
		out[off + 7] = 2.0 * (yz + xw)
		out[off + 8] = 1.0 - 2.0 * (xx + yy)
	}

	@JvmStatic
	fun mat3ToQuat(m: DoubleArray): Quaternion = mat3ToQuat(m, 0)

	@JvmStatic
	fun mat3ToQuat(m: DoubleArray, off: Int = 0): Quaternion {
		val m0 = m[off + 0]
		val m1 = m[off + 1]
		val m2 = m[off + 2]
		val m3 = m[off + 3]
		val m4 = m[off + 4]
		val m5 = m[off + 5]
		val m6 = m[off + 6]
		val m7 = m[off + 7]
		val m8 = m[off + 8]
		val tr = m0 + m4 + m8
		val w: Double
		val x: Double
		val y: Double
		val z: Double
		if (tr > 0.0) {
			val s = sqrt(tr + 1.0) * 2.0
			w = 0.25 * s
			x = (m7 - m5) / s
			y = (m2 - m6) / s
			z = (m3 - m1) / s
		} else if (m0 > m4 && m0 > m8) {
			val s = sqrt(1.0 + m0 - m4 - m8) * 2.0
			w = (m7 - m5) / s
			x = 0.25 * s
			y = (m1 + m3) / s
			z = (m2 + m6) / s
		} else if (m4 > m8) {
			val s = sqrt(1.0 + m4 - m0 - m8) * 2.0
			w = (m2 - m6) / s
			x = (m1 + m3) / s
			y = 0.25 * s
			z = (m5 + m7) / s
		} else {
			val s = sqrt(1.0 + m8 - m0 - m4) * 2.0
			w = (m3 - m1) / s
			x = (m2 + m6) / s
			y = (m5 + m7) / s
			z = 0.25 * s
		}
		return Quaternion(w.toFloat(), x.toFloat(), y.toFloat(), z.toFloat()).unit()
	}

	/** Geodesic angle in degrees between two unit quaternions (Double atan2 avoids acos 1-ULP noise). */
	@JvmStatic
	fun quatAngleDeg(a: Quaternion, b: Quaternion): Double {
		val ax = a.x.toDouble()
		val ay = a.y.toDouble()
		val az = a.z.toDouble()
		val aw = a.w.toDouble()
		val bx = b.x.toDouble()
		val by = b.y.toDouble()
		val bz = b.z.toDouble()
		val bw = b.w.toDouble()
		val rw = abs(aw * bw + ax * bx + ay * by + az * bz)
		val rx = aw * bx - ax * bw - ay * bz + az * by
		val ry = aw * by + ax * bz - ay * bw - az * bx
		val rz = aw * bz - ax * by + ay * bx - az * bw
		return 2.0 * atan2(sqrt(rx * rx + ry * ry + rz * rz), rw) * IkDefaults.RAD_TO_DEG
	}

	/** Zero-allocation geodesic angle in degrees between two raw `(x, y, z, w)` quaternions. */
	@JvmStatic
	fun quatAngleDeg(ax: Double, ay: Double, az: Double, aw: Double, bx: Double, by: Double, bz: Double, bw: Double): Double {
		val na = ax * ax + ay * ay + az * az + aw * aw
		val nb = bx * bx + by * by + bz * bz + bw * bw
		val denom = sqrt(na * nb)
		if (!denom.isFinite() || denom < 1e-12) return 0.0
		val d = (abs(ax * bx + ay * by + az * bz + aw * bw) / denom).coerceIn(0.0, 1.0)
		val ang = 2.0 * acos(d) * IkDefaults.RAD_TO_DEG
		return if (ang.isFinite()) ang else 0.0
	}

	/** Zero-allocation geodesic angle in degrees between [q] and 4-element `[x, y, z, w]` anchor. */
	@JvmStatic
	fun quatAngleDeg(q: Quaternion, anchor4: DoubleArray): Double = quatAngleDeg(q.x.toDouble(), q.y.toDouble(), q.z.toDouble(), q.w.toDouble(), anchor4[0], anchor4[1], anchor4[2], anchor4[3])

	@JvmStatic
	fun hmdYawRad(qx: Double, qy: Double, qz: Double, qw: Double): Double {
		val n = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
		val inv = if (n > 1e-8) 1.0 / n else 1.0
		val nx = qx * inv
		val ny = qy * inv
		val nz = qz * inv
		val nw = qw * inv
		val fx = 2.0 * (nx * nz + nw * ny)
		val fz = 1.0 - 2.0 * (nx * nx + ny * ny)
		return atan2(fx, fz)
	}

	@JvmStatic
	fun hmdYawRad(q: Quaternion): Double = hmdYawRad(q.x.toDouble(), q.y.toDouble(), q.z.toDouble(), q.w.toDouble())

	/** Zero-allocation 2x2 symmetric scatter SVD writing `[cos(theta), sin(theta), lam1, lam0]` to [out4]. */
	@JvmStatic
	fun svd2x2ScatterInto(sxx: Double, sxz: Double, szz: Double, out4: DoubleArray) {
		val tr = sxx + szz
		val diff = sxx - szz
		val disc = hypot(diff, 2.0 * sxz)
		val lam1 = max(0.0, 0.5 * (tr + disc))
		val lam0 = max(0.0, 0.5 * (tr - disc))
		val theta = 0.5 * atan2(2.0 * sxz, diff)
		out4[0] = cos(theta)
		out4[1] = sin(theta)
		out4[2] = lam1
		out4[3] = lam0
	}

	@JvmStatic
	fun svd2x2Scatter(sxx: Double, sxz: Double, szz: Double): DoubleArray {
		val out4 = DoubleArray(4)
		svd2x2ScatterInto(sxx, sxz, szz, out4)
		val planarity = if (out4[2] > 1e-12) sqrt(out4[2]) / max(sqrt(out4[3]), 1e-6) else 0.0
		return doubleArrayOf(out4[0], out4[1], planarity)
	}

	/** Zero-allocation in-place ascending sort (insertion sort for `<= 64`, in-place heapsort for `> 64`). */
	@JvmStatic
	fun sortInPlace(buf: DoubleArray, count: Int) {
		if (count <= 1) return
		if (count <= 64) {
			for (i in 1 until count) {
				val key = buf[i]
				var j = i - 1
				while (j >= 0 && buf[j] > key) {
					buf[j + 1] = buf[j]
					j--
				}
				buf[j + 1] = key
			}
		} else {
			// Strict 0-allocation in-place heapsort (avoids JDK17 DualPivotQuicksort merge-buffer allocations)
			for (start in (count ushr 1) - 1 downTo 0) {
				var root = start
				while (true) {
					var child = (root shl 1) + 1
					if (child >= count) break
					if (child + 1 < count && buf[child] < buf[child + 1]) child++
					if (buf[root] < buf[child]) {
						val tmp = buf[root]
						buf[root] = buf[child]
						buf[child] = tmp
						root = child
					} else {
						break
					}
				}
			}
			for (end in count - 1 downTo 1) {
				val tmp = buf[end]
				buf[end] = buf[0]
				buf[0] = tmp
				var root = 0
				while (true) {
					var child = (root shl 1) + 1
					if (child >= end) break
					if (child + 1 < end && buf[child] < buf[child + 1]) child++
					if (buf[root] < buf[child]) {
						val t2 = buf[root]
						buf[root] = buf[child]
						buf[child] = t2
						root = child
					} else {
						break
					}
				}
			}
		}
	}

	/** Linearly interpolated percentile (`pct` in `0..100`) on a pre-sorted prefix of length [count]. */
	@JvmStatic
	fun percentileSorted(sorted: DoubleArray, count: Int, pct: Double): Double {
		if (count <= 0) return 0.0
		if (count == 1) return sorted[0]
		val pos = (pct / 100.0) * (count - 1)
		val lo = pos.toInt().coerceIn(0, count - 1)
		val hi = min(count - 1, lo + 1)
		val frac = pos - lo
		return sorted[lo] * (1.0 - frac) + sorted[hi] * frac
	}

	/** Zero-allocation in-place median (insertion sort for small arrays, `DoubleArray.sort` for large). */
	@JvmStatic
	fun medianInPlace(buf: DoubleArray, count: Int): Double {
		if (count <= 0) return 0.0
		if (count == 1) return buf[0]
		sortInPlace(buf, count)
		val mid = count ushr 1
		return if ((count and 1) == 1) buf[mid] else 0.5 * (buf[mid - 1] + buf[mid])
	}

	@JvmStatic
	fun medianSmall(vals: DoubleArray, count: Int): Double {
		if (count <= 0) return 0.0
		if (count == 1) return vals[0]
		return medianInPlace(vals.copyOf(count), count)
	}

	private fun zeroOut2(outInfo2: DoubleArray?): Double {
		if (outInfo2 != null) {
			outInfo2[0] = 0.0
			outInfo2[1] = 0.0
		}
		return 0.0
	}

	/**
	 * Zero-allocation Huber-IRLS 2D horizontal yaw alignment solving `theta` (`R_y(theta) * s ~= t`),
	 * returning `theta` in radians and optionally writing `[theta, max(0.0, info)]` to [outInfo2].
	 */
	@JvmStatic
	@JvmOverloads
	fun huber2dYawAlignInto(tx: DoubleArray, tz: DoubleArray, sx: DoubleArray, sz: DoubleArray, count: Int, actIdx: IntArray, w: DoubleArray, deltaHub: Double = 0.5, nIter: Int = 6, magThresh: Double = 0.25, outInfo2: DoubleArray? = null): Double {
		val safeDeltaHub = if (deltaHub.isFinite() && deltaHub > 1e-6) deltaHub else 0.5
		val magThreshSq = magThresh * magThresh
		var nAct = 0
		for (i in 0 until count) {
			val txi = tx[i]
			val tzi = tz[i]
			val sxi = sx[i]
			val szi = sz[i]
			if (!txi.isFinite() || !tzi.isFinite() || !sxi.isFinite() || !szi.isFinite()) continue
			val m2 = txi * txi + tzi * tzi + sxi * sxi + szi * szi
			if (m2 > magThreshSq) actIdx[nAct++] = i
		}
		if (nAct < 8) return zeroOut2(outInfo2)
		for (k in 0 until nAct) w[k] = 1.0
		var theta = 0.0
		for (it in 0 until nIter) {
			var dot = 0.0
			var crs = 0.0
			for (k in 0 until nAct) {
				val i = actIdx[k]
				val wk = w[k]
				dot += wk * (tx[i] * sx[i] + tz[i] * sz[i])
				crs += wk * (sz[i] * tx[i] - sx[i] * tz[i])
			}
			if (!dot.isFinite() || !crs.isFinite()) return zeroOut2(outInfo2)
			theta = atan2(crs, dot)
			val c = cos(theta)
			val s = sin(theta)
			for (k in 0 until nAct) {
				val i = actIdx[k]
				val rx = (c * sx[i] + s * sz[i]) - tx[i]
				val rz = (-s * sx[i] + c * sz[i]) - tz[i]
				w[k] = 1.0 / max(safeDeltaHub, sqrt(rx * rx + rz * rz))
			}
		}
		val c = cos(theta)
		val s = sin(theta)
		var info = 0.0
		for (k in 0 until nAct) {
			val i = actIdx[k]
			info += w[k] * (tx[i] * (c * sx[i] + s * sz[i]) + tz[i] * (-s * sx[i] + c * sz[i]))
		}
		if (!theta.isFinite() || !info.isFinite()) return zeroOut2(outInfo2)
		if (outInfo2 != null) {
			outInfo2[0] = theta
			outInfo2[1] = max(0.0, info)
		}
		return theta
	}

	/** Convenience Huber-IRLS 2D yaw alignment allocating scratch buffers internally. */
	@JvmStatic
	@JvmOverloads
	fun huber2dYawAlign(tx: DoubleArray, tz: DoubleArray, sx: DoubleArray, sz: DoubleArray, count: Int, deltaHub: Double = 0.5, nIter: Int = 6, magThresh: Double = 0.25, outInfo2: DoubleArray? = null): Double {
		if (count < 8) return zeroOut2(outInfo2)
		return huber2dYawAlignInto(tx, tz, sx, sz, count, IntArray(count), DoubleArray(count), deltaHub, nIter, magThresh, outInfo2)
	}

	@JvmStatic
	fun isFiniteVec3(v: Vector3): Boolean = v.x.isFinite() && v.y.isFinite() && v.z.isFinite()

	@JvmStatic
	fun isFiniteXYZ(x: Float, y: Float, z: Float): Boolean = x.isFinite() && y.isFinite() && z.isFinite()

	@JvmStatic
	fun isFiniteNonZeroQuat(q: Quaternion): Boolean = isFiniteNonZeroQuat(q, 1e-24)

	@JvmStatic
	fun isFiniteNonZeroQuat(q: Quaternion, minNormSq: Double): Boolean {
		val x = q.x.toDouble()
		val y = q.y.toDouble()
		val z = q.z.toDouble()
		val w = q.w.toDouble()
		val n2 = x * x + y * y + z * z + w * w
		return n2.isFinite() && n2 > minNormSq
	}

	@JvmStatic
	fun angSpeedDegFlat(rA: DoubleArray, offA: Int, rB: DoubleArray, offB: Int, dt: Double): Double {
		var tr = 0.0
		for (c in 0 until 9) tr += rA[offA + c] * rB[offB + c]
		val cosA = ((tr - 1.0) * 0.5).coerceIn(-1.0, 1.0)
		return acos(cosA) * IkDefaults.RAD_TO_DEG / max(dt, 1e-3)
	}

	@JvmStatic
	fun angSpeedDegFlat(rA: FloatArray, offA: Int, rB: FloatArray, offB: Int, dt: Double): Double {
		var tr = 0.0
		for (c in 0 until 9) tr += rA[offA + c].toDouble() * rB[offB + c].toDouble()
		val cosA = ((tr - 1.0) * 0.5).coerceIn(-1.0, 1.0)
		return acos(cosA) * IkDefaults.RAD_TO_DEG / max(dt, 1e-3)
	}

	@JvmStatic
	fun cosTiltRelativeFlat(curR: DoubleArray, offCur: Int, refR: DoubleArray?, offRef: Int): Double = if (refR == null) curR[offCur + 4].coerceIn(-1.0, 1.0) else (curR[offCur + 3] * refR[offRef + 3] + curR[offCur + 4] * refR[offRef + 4] + curR[offCur + 5] * refR[offRef + 5]).coerceIn(-1.0, 1.0)

	/** Closest proper rotation matrix in SO(3) via stock `commons-math3` SVD (Procrustes). */
	@JvmStatic
	fun projectToSo3(m9: DoubleArray): DoubleArray {
		val mat = Array2DRowRealMatrix(
			arrayOf(
				doubleArrayOf(m9[0], m9[1], m9[2]),
				doubleArrayOf(m9[3], m9[4], m9[5]),
				doubleArrayOf(m9[6], m9[7], m9[8]),
			),
			false,
		)
		val svd = SingularValueDecomposition(mat)
		val u = svd.u
		val vt = svd.vt
		var r = u.multiply(vt)
		val det = LUDecomposition(r).determinant
		if (det < 0.0) {
			val uData = u.data
			for (i in 0 until 3) uData[i][2] = -uData[i][2]
			r = Array2DRowRealMatrix(uData, false).multiply(vt)
		}
		val d = r.data
		return doubleArrayOf(
			d[0][0], d[0][1], d[0][2],
			d[1][0], d[1][1], d[1][2],
			d[2][0], d[2][1], d[2][2],
		)
	}

	@JvmStatic
	fun meanRotationSo3(mats: List<DoubleArray>): DoubleArray {
		if (mats.isEmpty()) return doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
		val sum = DoubleArray(9)
		for (m in mats) {
			for (i in 0 until 9) sum[i] += m[i]
		}
		return projectToSo3(sum)
	}

	/** Solves SPD linear system `A x = b` via stock `commons-math3` Cholesky (LU fallback). */
	@JvmStatic
	fun solveLinearSystem(a: Array<DoubleArray>, b: DoubleArray, fallback: DoubleArray): DoubleArray = try {
		val m = Array2DRowRealMatrix(a, false)
		val v = ArrayRealVector(b, false)
		CholeskyDecomposition(m).solver.solve(v).toArray()
	} catch (_: Exception) {
		try {
			val m = Array2DRowRealMatrix(a, false)
			val v = ArrayRealVector(b, false)
			LUDecomposition(m).solver.solve(v).toArray()
		} catch (_: Exception) {
			fallback.copyOf()
		}
	}

	/**
	 * Zero-allocation in-place Cholesky (`A = L L^T`) solver for small dense SPD systems (`n <= 9`).
	 * Symmetrizes upper-lower triangle internally; leaves `aFlat` untouched and writes lower factor into `lFlat`.
	 */
	@JvmStatic
	@JvmOverloads
	fun solveSpdCholeskyInPlace(
		n: Int,
		aFlat: DoubleArray,
		b: DoubleArray,
		xOut: DoubleArray,
		lFlat: DoubleArray,
		regEps: Double = 1e-12,
	): Boolean {
		if (n <= 0 || !regEps.isFinite() || regEps <= 0.0) return false
		if (aFlat.size < n * n || b.size < n || xOut.size < n || lFlat.size < n * n) return false
		for (i in 0 until n) {
			if (!b[i].isFinite()) {
				xOut.fill(0.0, 0, n)
				return false
			}
		}
		for (idx in 0 until n * n) {
			if (!aFlat[idx].isFinite()) {
				xOut.fill(0.0, 0, n)
				return false
			}
			lFlat[idx] = 0.0
		}
		for (i in 0 until n) {
			val iOff = i * n
			var diagSum = 0.0
			for (k in 0 until i) {
				val lIk = lFlat[iOff + k]
				diagSum += lIk * lIk
			}
			val d = aFlat[iOff + i] - diagSum
			if (!d.isFinite()) {
				xOut.fill(0.0, 0, n)
				return false
			}
			val lIi = if (d > regEps) sqrt(d) else sqrt(regEps)
			if (!lIi.isFinite() || lIi <= 0.0) {
				xOut.fill(0.0, 0, n)
				return false
			}
			lFlat[iOff + i] = lIi
			val invL = 1.0 / lIi
			for (j in (i + 1) until n) {
				val jOff = j * n
				var s = 0.0
				for (k in 0 until i) {
					s += lFlat[jOff + k] * lFlat[iOff + k]
				}
				val aJi = 0.5 * (aFlat[jOff + i] + aFlat[iOff + j])
				val lJi = (aJi - s) * invL
				if (!lJi.isFinite()) {
					xOut.fill(0.0, 0, n)
					return false
				}
				lFlat[jOff + i] = lJi
			}
		}
		// Forward substitution: L * y = b (store y in xOut temporarily)
		for (i in 0 until n) {
			val iOff = i * n
			var s = b[i]
			for (k in 0 until i) {
				s -= lFlat[iOff + k] * xOut[k]
			}
			val yI = s / lFlat[iOff + i]
			if (!yI.isFinite()) {
				xOut.fill(0.0, 0, n)
				return false
			}
			xOut[i] = yI
		}
		// Backward substitution: L^T * x = y
		for (i in (n - 1) downTo 0) {
			var s = xOut[i]
			for (k in (i + 1) until n) {
				s -= lFlat[k * n + i] * xOut[k]
			}
			val xI = s / lFlat[i * n + i]
			if (!xI.isFinite()) {
				xOut.fill(0.0, 0, n)
				return false
			}
			xOut[i] = xI
		}
		return true
	}

	/**
	 * Extracts exact inverse diagonal `diagInv[k] = (A^{-1})_{kk}` from a factored Cholesky matrix `L`
	 * (`L * z = e_k => diagInv[k] = ||z||^2`), zero allocations.
	 */
	@JvmStatic
	fun invertSpdDiagFromCholesky(
		n: Int,
		lFlat: DoubleArray,
		outDiagInv: DoubleArray,
		scratchZ: DoubleArray,
	) {
		for (k in 0 until n) {
			var norm2 = 0.0
			for (i in k until n) {
				val iOff = i * n
				var rhs = if (i == k) 1.0 else 0.0
				for (m in k until i) {
					rhs -= lFlat[iOff + m] * scratchZ[m]
				}
				val zI = rhs / lFlat[iOff + i]
				scratchZ[i] = zI
				norm2 += zI * zI
			}
			outDiagInv[k] = norm2
		}
	}

	/**
	 * Exact continuous-time ZOH trapezoidal state transition for physical `(y, v = y')`:
	 * `y'' + (2*zeta/tau)*y' + (1/tau^2)*(y - u) = 0`, invariant to variable `dt`.
	 * Resets state `(y = x[k+1], v = 0)` whenever `dt > gapResetS || dt <= 0.0`.
	 */
	private fun damp2ExactForward(
		x: DoubleArray,
		n: Int,
		d: Int,
		t: DoubleArray,
		tauS: Double,
		zeta: Double,
		gapResetS: Double,
		out: DoubleArray,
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
		val y = DoubleArray(d) { c -> x[c] }
		val v = DoubleArray(d)

		for (k in 0 until n - 1) {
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
				val en = cEe * e0 + cEv * v[c]
				val vNew = cVe * e0 + cVv * v[c]
				val yNew = uk + en
				y[c] = yNew
				v[c] = vNew
				out[nOff + c] = yNew
			}
		}
	}

	/**
	 * Zero-phase continuous-state forward-backward filter (`filtfilt`) over `n` variable-dt samples
	 * of dimension `d` (row-major `x[i * d + c]`). Uses reflection padding (`pad = round(3*tauS/dtMed)`)
	 * and gap resets (`dt > gapResetS || dt <= 0.0`) so phase lag is exact `0.0 ms` across any rate.
	 */
	@JvmStatic
	@JvmOverloads
	fun zpFiltFiltExact(
		x: DoubleArray,
		n: Int,
		d: Int,
		t: DoubleArray,
		tauS: Double,
		zeta: Double = 0.7071067811865476,
		gapResetS: Double = 0.15,
		out: DoubleArray,
	) {
		if (n <= 0 || d <= 0) return
		if (n < 4 || tauS <= 1e-6) {
			if (x !== out) System.arraycopy(x, 0, out, 0, n * d)
			return
		}
		val dts = DoubleArray(n - 1)
		for (i in 0 until n - 1) {
			dts[i] = max(1e-4, t[i + 1] - t[i])
		}
		val dtMed = medianInPlace(dts, n - 1)
		val pad = (3.0 * tauS / dtMed).roundToInt().coerceIn(1, n - 1)
		val nExt = n + 2 * pad
		val tExt = DoubleArray(nExt)
		val tFirst = t[0]
		for (i in 0 until pad) {
			tExt[i] = tFirst - (t[pad - i] - tFirst)
		}
		System.arraycopy(t, 0, tExt, pad, n)
		val tLast = t[n - 1]
		for (i in 0 until pad) {
			tExt[pad + n + i] = tLast + (tLast - t[n - 2 - i])
		}
		val tExtRev = DoubleArray(nExt) { idx -> -tExt[nExt - 1 - idx] }

		val sliceW = if (d <= 3) d else 3
		val xExt = DoubleArray(nExt * sliceW)
		val fwd = DoubleArray(nExt * sliceW)

		var c0 = 0
		while (c0 < d) {
			val dc = min(sliceW, d - c0)
			for (i in 0 until pad) {
				val j = pad - i
				val dstOff = i * dc
				val srcOff = j * d + c0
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
				val j = n - 2 - i
				val dstOff = (pad + n + i) * dc
				val srcOff = j * d + c0
				for (c in 0 until dc) {
					xExt[dstOff + c] = 2.0 * x[lastOff + c] - x[srcOff + c]
				}
			}

			damp2ExactForward(xExt, nExt, dc, tExt, tauS, zeta, gapResetS, fwd)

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

			damp2ExactForward(fwd, nExt, dc, tExtRev, tauS, zeta, gapResetS, xExt)

			for (i in 0 until n) {
				val srcOff = (nExt - 1 - (pad + i)) * dc
				val dstOff = i * d + c0
				for (c in 0 until dc) {
					out[dstOff + c] = xExt[srcOff + c]
				}
			}
			c0 += dc
		}
	}

	/**
	 * Hemisphere-aligned zero-phase quaternion smoothing (`fc = 4.0 Hz` default).
	 * Reads `(x, y, z, w)` from `qFlat[i * stride + offset + 0..3]` and writes unit quaternions to
	 * `outQ[i * outStride + outOffset + 0..3]`.
	 */
	@JvmStatic
	@JvmOverloads
	fun zpFiltFiltQuat(
		qFlat: DoubleArray,
		n: Int,
		stride: Int,
		offset: Int,
		t: DoubleArray,
		tauS: Double = 1.0 / (2.0 * PI * 4.0),
		gapResetS: Double = 0.15,
		outQ: DoubleArray,
		outStride: Int = stride,
		outOffset: Int = offset,
	) {
		if (n <= 0) return
		val qa = DoubleArray(n * 4)
		for (i in 0 until n) {
			val sOff = i * stride + offset
			var qx = qFlat[sOff + 0]
			var qy = qFlat[sOff + 1]
			var qz = qFlat[sOff + 2]
			var qw = qFlat[sOff + 3]
			val norm = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
			if (norm > 1e-12) {
				val inv = 1.0 / norm
				qx *= inv
				qy *= inv
				qz *= inv
				qw *= inv
			} else {
				qx = 0.0
				qy = 0.0
				qz = 0.0
				qw = 1.0
			}
			if (i > 0) {
				val pOff = (i - 1) * 4
				val dot = qa[pOff + 0] * qx + qa[pOff + 1] * qy + qa[pOff + 2] * qz + qa[pOff + 3] * qw
				if (dot < 0.0) {
					qx = -qx
					qy = -qy
					qz = -qz
					qw = -qw
				}
			}
			val dOff = i * 4
			qa[dOff + 0] = qx
			qa[dOff + 1] = qy
			qa[dOff + 2] = qz
			qa[dOff + 3] = qw
		}

		val qFilt = DoubleArray(n * 4)
		zpFiltFiltExact(qa, n, 4, t, tauS, 0.7071067811865476, gapResetS, qFilt)

		for (i in 0 until n) {
			val fOff = i * 4
			var qx = qFilt[fOff + 0]
			var qy = qFilt[fOff + 1]
			var qz = qFilt[fOff + 2]
			var qw = qFilt[fOff + 3]
			val norm = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
			if (norm > 1e-12) {
				val inv = 1.0 / norm
				qx *= inv
				qy *= inv
				qz *= inv
				qw *= inv
			} else {
				qx = 0.0
				qy = 0.0
				qz = 0.0
				qw = 1.0
			}
			val dstOff = i * outStride + outOffset
			outQ[dstOff + 0] = qx
			outQ[dstOff + 1] = qy
			outQ[dstOff + 2] = qz
			outQ[dstOff + 3] = qw
		}
	}

	/**
	 * Non-uniform centered 1st derivative (`dy/dt`) with gap awareness (`0.0` if both sides are gaps).
	 */
	@JvmStatic
	@JvmOverloads
	fun centralDiff1NonUniform(
		y: DoubleArray,
		n: Int,
		d: Int,
		t: DoubleArray,
		gapResetS: Double = 0.15,
		outD1: DoubleArray,
	) {
		if (n <= 0 || d <= 0) return
		if (n == 1) {
			outD1.fill(0.0, 0, d)
			return
		}
		val dtFirst = t[1] - t[0]
		if (dtFirst > 0.0 && dtFirst <= gapResetS) {
			val inv = 1.0 / max(dtFirst, 1e-4)
			for (c in 0 until d) outD1[c] = (y[d + c] - y[c]) * inv
		} else {
			for (c in 0 until d) outD1[c] = 0.0
		}

		val lastOff = (n - 1) * d
		val prevLastOff = (n - 2) * d
		val dtLast = t[n - 1] - t[n - 2]
		if (dtLast > 0.0 && dtLast <= gapResetS) {
			val inv = 1.0 / max(dtLast, 1e-4)
			for (c in 0 until d) outD1[lastOff + c] = (y[lastOff + c] - y[prevLastOff + c]) * inv
		} else {
			for (c in 0 until d) outD1[lastOff + c] = 0.0
		}

		for (i in 1 until n - 1) {
			val dt1 = t[i] - t[i - 1]
			val dt2 = t[i + 1] - t[i]
			val ok1 = dt1 > 0.0 && dt1 <= gapResetS
			val ok2 = dt2 > 0.0 && dt2 <= gapResetS
			val curOff = i * d
			val pOff = (i - 1) * d
			val nOff = (i + 1) * d
			if (ok1 && ok2) {
				val h1 = max(dt1, 1e-4)
				val h2 = max(dt2, 1e-4)
				val c0 = -h2 / (h1 * (h1 + h2))
				val c1 = (h2 - h1) / (h1 * h2)
				val c2 = h1 / (h2 * (h1 + h2))
				for (c in 0 until d) {
					outD1[curOff + c] = c0 * y[pOff + c] + c1 * y[curOff + c] + c2 * y[nOff + c]
				}
			} else if (ok2) {
				val inv = 1.0 / max(dt2, 1e-4)
				for (c in 0 until d) outD1[curOff + c] = (y[nOff + c] - y[curOff + c]) * inv
			} else if (ok1) {
				val inv = 1.0 / max(dt1, 1e-4)
				for (c in 0 until d) outD1[curOff + c] = (y[curOff + c] - y[pOff + c]) * inv
			} else {
				for (c in 0 until d) outD1[curOff + c] = 0.0
			}
		}
	}

	/**
	 * Non-uniform centered 2nd derivative (`d2y/dt2`), outputting `0.0` at gaps (`dt > gapResetS || dt <= 0.0`).
	 */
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

	/**
	 * Zero-phase 8th-order critically damped SVF (`zpSVF4`: two forward-backward passes of
	 * `Crit2` at `fcHz = 4.2 Hz` default) followed by non-uniform central 2nd difference.
	 * Matches `OnlineTrackerPositionEstimator`'s causal `3.0 Hz` SVF4 amplitude band with `0.0 ms` phase lag.
	 */
	@JvmStatic
	@JvmOverloads
	fun zpSvf4AndAccel(
		x: DoubleArray,
		n: Int,
		d: Int,
		t: DoubleArray,
		fcHz: Double = 4.2,
		gapResetS: Double = 0.15,
		outFilt: DoubleArray,
		outD2: DoubleArray,
	) {
		zpSvf4AndAccelOptional(x, n, d, t, fcHz, gapResetS, outFilt, outD2)
	}

	/**
	 * Bounded-scratch [zpSvf4AndAccel] supporting optional outputs (`outFilt = null` or
	 * `outD2 = null`) and channel slicing (`<= 3` channels per pass) so high-dimensional callers
	 * keep peak temporary heap small and identical bit-for-bit to full-width execution.
	 */
	@JvmStatic
	@JvmOverloads
	fun zpSvf4AndAccelOptional(
		x: DoubleArray,
		n: Int,
		d: Int,
		t: DoubleArray,
		fcHz: Double = 4.2,
		gapResetS: Double = 0.15,
		outFilt: DoubleArray? = null,
		outD2: DoubleArray? = null,
	) {
		if (n <= 0 || d <= 0 || (outFilt == null && outD2 == null)) return
		val tauS = 1.0 / (2.0 * PI * fcHz)
		if (d <= 3 && outFilt != null && outD2 != null && x !== outFilt && x !== outD2) {
			val pass1 = DoubleArray(n * d)
			zpFiltFiltExact(x, n, d, t, tauS, zeta = 1.0, gapResetS = gapResetS, out = pass1)
			zpFiltFiltExact(pass1, n, d, t, tauS, zeta = 1.0, gapResetS = gapResetS, out = outFilt)
			centralDiff2NonUniform(outFilt, n, d, t, gapResetS = gapResetS, outD2 = outD2)
			return
		}
		val sliceW = min(3, d)
		val inSlice = DoubleArray(n * sliceW)
		val pass1Slice = DoubleArray(n * sliceW)
		val filtSlice = DoubleArray(n * sliceW)
		val d2Slice = if (outD2 != null) DoubleArray(n * sliceW) else null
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
			zpFiltFiltExact(inSlice, n, dc, t, tauS, zeta = 1.0, gapResetS = gapResetS, out = pass1Slice)
			zpFiltFiltExact(pass1Slice, n, dc, t, tauS, zeta = 1.0, gapResetS = gapResetS, out = filtSlice)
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
	}
}

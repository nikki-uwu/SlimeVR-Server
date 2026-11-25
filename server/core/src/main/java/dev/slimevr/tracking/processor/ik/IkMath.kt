package dev.slimevr.tracking.processor.ik

import io.github.axisangles.ktmath.Quaternion
import org.apache.commons.math3.linear.Array2DRowRealMatrix
import org.apache.commons.math3.linear.ArrayRealVector
import org.apache.commons.math3.linear.CholeskyDecomposition
import org.apache.commons.math3.linear.LUDecomposition
import org.apache.commons.math3.linear.SingularValueDecomposition
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Centralized math helpers for the Pure-Kotlin IK stack.
 * Hot-loop helpers are zero-allocation flat-array routines; non-hot-path matrix factorizations
 * delegate to stock `commons-math3`.
 */
object IkMath {

	fun wrapDeg(deg: Double): Double {
		var x = (deg + 180.0) % 360.0
		if (x < 0.0) x += 360.0
		return x - 180.0
	}

	fun wrapRad(rad: Double): Double {
		var x = (rad + PI) % (2.0 * PI)
		if (x < 0.0) x += 2.0 * PI
		return x - PI
	}

	fun quatToMat3(q: Quaternion, out: DoubleArray, off: Int = 0) {
		quatToMat3(q.x.toDouble(), q.y.toDouble(), q.z.toDouble(), q.w.toDouble(), out, off)
	}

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

	fun mat3ToQuat(m: DoubleArray): Quaternion {
		val tr = m[0] + m[4] + m[8]
		val w: Double
		val x: Double
		val y: Double
		val z: Double
		if (tr > 0.0) {
			val s = sqrt(tr + 1.0) * 2.0
			w = 0.25 * s
			x = (m[7] - m[5]) / s
			y = (m[2] - m[6]) / s
			z = (m[3] - m[1]) / s
		} else if (m[0] > m[4] && m[0] > m[8]) {
			val s = sqrt(1.0 + m[0] - m[4] - m[8]) * 2.0
			w = (m[7] - m[5]) / s
			x = 0.25 * s
			y = (m[1] + m[3]) / s
			z = (m[2] + m[6]) / s
		} else if (m[4] > m[8]) {
			val s = sqrt(1.0 + m[4] - m[0] - m[8]) * 2.0
			w = (m[2] - m[6]) / s
			x = (m[1] + m[3]) / s
			y = 0.25 * s
			z = (m[5] + m[7]) / s
		} else {
			val s = sqrt(1.0 + m[8] - m[0] - m[4]) * 2.0
			w = (m[3] - m[1]) / s
			x = (m[2] + m[6]) / s
			y = (m[5] + m[7]) / s
			z = 0.25 * s
		}
		return Quaternion(w.toFloat(), x.toFloat(), y.toFloat(), z.toFloat()).unit()
	}

	/** Geodesic angle in degrees between two unit quaternions (Double atan2 avoids acos 1-ULP noise). */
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

	fun hmdYawRad(qx: Double, qy: Double, qz: Double, qw: Double): Double {
		val fx = 2.0 * (qx * qz + qw * qy)
		val fz = 1.0 - 2.0 * (qx * qx + qy * qy)
		return atan2(fx, fz)
	}

	fun svd2x2Scatter(sxx: Double, sxz: Double, szz: Double): DoubleArray {
		val tr = sxx + szz
		val diff = sxx - szz
		val disc = hypot(diff, 2.0 * sxz)
		val lam1 = max(0.0, 0.5 * (tr + disc))
		val lam2 = max(0.0, 0.5 * (tr - disc))
		val theta = 0.5 * atan2(2.0 * sxz, diff)
		val planarity = if (lam1 > 1e-12) sqrt(lam1) / max(sqrt(lam2), 1e-6) else 0.0
		return doubleArrayOf(cos(theta), sin(theta), planarity)
	}

	/** Zero-allocation in-place median (insertion sort; ideal for small hot-path scratch buffers). */
	fun medianInPlace(buf: DoubleArray, count: Int): Double {
		if (count <= 0) return 0.0
		if (count == 1) return buf[0]
		for (i in 1 until count) {
			val key = buf[i]
			var j = i - 1
			while (j >= 0 && buf[j] > key) {
				buf[j + 1] = buf[j]
				j--
			}
			buf[j + 1] = key
		}
		val mid = count ushr 1
		return if ((count and 1) == 1) buf[mid] else 0.5 * (buf[mid - 1] + buf[mid])
	}

	fun medianSmall(vals: DoubleArray, count: Int): Double {
		if (count <= 0) return 0.0
		if (count == 1) return vals[0]
		return medianInPlace(vals.copyOf(count), count)
	}

	/** Closest proper rotation matrix in SO(3) via stock `commons-math3` SVD (Procrustes). */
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

	fun meanRotationSo3(mats: List<DoubleArray>): DoubleArray {
		if (mats.isEmpty()) return doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
		val sum = DoubleArray(9)
		for (m in mats) {
			for (i in 0 until 9) sum[i] += m[i]
		}
		return projectToSo3(sum)
	}

	/** Solves SPD linear system `A x = b` via stock `commons-math3` Cholesky (LU fallback). */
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
	fun solveSpdCholeskyInPlace(
		n: Int,
		aFlat: DoubleArray,
		b: DoubleArray,
		xOut: DoubleArray,
		lFlat: DoubleArray,
		regEps: Double = 1e-12,
	): Boolean {
		if (n <= 0) return false
		for (i in 0 until n * n) lFlat[i] = 0.0
		for (i in 0 until n) {
			val iOff = i * n
			var diagSum = 0.0
			for (k in 0 until i) {
				val lIk = lFlat[iOff + k]
				diagSum += lIk * lIk
			}
			val d = aFlat[iOff + i] - diagSum
			val lIi = if (d > regEps) sqrt(d) else sqrt(regEps)
			lFlat[iOff + i] = lIi
			val invL = 1.0 / lIi
			for (j in (i + 1) until n) {
				val jOff = j * n
				var s = 0.0
				for (k in 0 until i) {
					s += lFlat[jOff + k] * lFlat[iOff + k]
				}
				val aJi = 0.5 * (aFlat[jOff + i] + aFlat[iOff + j])
				lFlat[jOff + i] = (aJi - s) * invL
			}
		}
		// Forward substitution: L * y = b (store y in xOut temporarily)
		for (i in 0 until n) {
			val iOff = i * n
			var s = b[i]
			for (k in 0 until i) {
				s -= lFlat[iOff + k] * xOut[k]
			}
			xOut[i] = s / lFlat[iOff + i]
		}
		// Backward substitution: L^T * x = y
		for (i in (n - 1) downTo 0) {
			var s = xOut[i]
			for (k in (i + 1) until n) {
				s -= lFlat[k * n + i] * xOut[k]
			}
			xOut[i] = s / lFlat[i * n + i]
		}
		return true
	}

	/**
	 * Extracts exact inverse diagonal `diagInv[k] = (A^{-1})_{kk}` from a factored Cholesky matrix `L`
	 * (`L * z = e_k => diagInv[k] = ||z||^2`), zero allocations.
	 */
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
}

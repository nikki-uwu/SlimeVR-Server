package dev.slimevr.tracking.processor.ik

import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import org.apache.commons.math3.linear.Array2DRowRealMatrix
import org.apache.commons.math3.linear.ArrayRealVector
import org.apache.commons.math3.linear.CholeskyDecomposition
import org.apache.commons.math3.linear.LUDecomposition
import org.apache.commons.math3.linear.SingularValueDecomposition
import java.util.concurrent.atomic.AtomicLong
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

	/** Zero-allocation Float32 quaternion-to-3x3 rotation matrix (row-major). */
	@JvmStatic
	@JvmOverloads
	fun quatToMat3(x: Float, y: Float, z: Float, wq: Float, out: FloatArray, off: Int = 0) {
		val n = sqrt((x * x + y * y + z * z + wq * wq).toDouble()).toFloat()
		val inv = if (n > 1e-8f) 1f / n else 1f
		val qx = x * inv
		val qy = y * inv
		val qz = z * inv
		val qw = wq * inv
		val xx = qx * qx
		val yy = qy * qy
		val zz = qz * qz
		val xy = qx * qy
		val xz = qx * qz
		val yz = qy * qz
		val xw = qx * qw
		val yw = qy * qw
		val zw = qz * qw
		out[off + 0] = 1f - 2f * (yy + zz)
		out[off + 1] = 2f * (xy - zw)
		out[off + 2] = 2f * (xz + yw)
		out[off + 3] = 2f * (xy + zw)
		out[off + 4] = 1f - 2f * (xx + zz)
		out[off + 5] = 2f * (yz - xw)
		out[off + 6] = 2f * (xz - yw)
		out[off + 7] = 2f * (yz + xw)
		out[off + 8] = 1f - 2f * (xx + yy)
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

	/**
	 * Pitch/roll-free HMD horizontal yaw in radians from a row-major 3x3 rotation matrix.
	 * Uses the horizontal forward vector `(-r[2], -r[8])` when not looking near vertical;
	 * falls back to the head-up vector with a zenith `-r[5] > 0.0` sign guard near poles.
	 */
	@JvmStatic
	@JvmOverloads
	fun hmdYawRadFromMat3(r: DoubleArray, off: Int = 0): Double {
		val fx = -r[off + 2]
		val fz = -r[off + 8]
		val hn = hypot(fx, fz)
		val ux = r[off + 1]
		val uz = r[off + 7]
		val yf = atan2(-fx, -fz)
		val yb = if (-r[off + 5] > 0.0) atan2(ux, uz) else atan2(-ux, -uz)
		return wrapRad(if (hn >= 0.25) yf else yb)
	}

	/**
	 * Frobenius-guarded vertical yaw in radians from a row-major 3x3 rotation matrix.
	 * Returns `0.0` for non-finite entries or near 180-degree inverted singularities (`s*s + c*c < 1e-12`).
	 */
	@JvmStatic
	@JvmOverloads
	fun verticalYawRadFromMat3(r9: DoubleArray, off: Int = 0): Double {
		val s = r9[off + 2] - r9[off + 6]
		val c = r9[off + 0] + r9[off + 8]
		if (!s.isFinite() || !c.isFinite() || s * s + c * c < 1e-12) return 0.0
		return atan2(s, c)
	}

	/** Frobenius-guarded vertical yaw in degrees from a row-major 3x3 rotation matrix. */
	@JvmStatic
	@JvmOverloads
	fun verticalYawDegFromMat3(r9: DoubleArray, off: Int = 0): Double = verticalYawRadFromMat3(r9, off) * IkDefaults.RAD_TO_DEG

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

	/**
	 * Zero-allocation 2x2 symmetric scatter dominant-axis SVD for mounting estimation,
	 * writing `[vx, vz, planarity, l1]` into [out4].
	 */
	@JvmStatic
	fun svd2x2MountAxisInto(sxx: Double, sxz: Double, szz: Double, out4: DoubleArray) {
		val tr = sxx + szz
		val diff = sxx - szz
		val disc = hypot(0.5 * diff, sxz)
		val l1 = 0.5 * tr + disc
		val l2 = max(1e-12, 0.5 * tr - disc)
		var vx = 1.0
		var vz = 0.0
		if (abs(sxz) > 1e-12 || abs(sxx - l1) > 1e-12) {
			val tx = sxz
			val tz = l1 - sxx
			val nrm = hypot(tx, tz)
			if (nrm > 1e-12) {
				vx = tx / nrm
				vz = tz / nrm
			}
		}
		out4[0] = vx
		out4[1] = vz
		out4[2] = if (l1 > 1e-12) sqrt(max(l1, 0.0) / l2) else 0.0
		out4[3] = l1
	}

	/** C1-smooth cubic step clamped on `[0, 1]`. */
	@JvmStatic
	fun smoothstep(u: Double): Double {
		val c = if (u <= 0.0) 0.0 else (if (u >= 1.0) 1.0 else u)
		return c * c * (3.0 - 2.0 * c)
	}

	/** C0 linear-ramp deadband in radians with deadband [dbDeg] and transition width [widthDeg]. */
	@JvmStatic
	fun rampDeadbandRad(mRaw: Double, dbDeg: Double, widthDeg: Double): Double {
		if (dbDeg <= 0.0) return mRaw
		val aDeg = abs(mRaw * IkDefaults.RAD_TO_DEG)
		if (aDeg <= dbDeg) return 0.0
		if (aDeg >= dbDeg + widthDeg) return mRaw
		val s = (aDeg - dbDeg) / widthDeg
		val mag = (aDeg * s) * IkDefaults.DEG_TO_RAD
		return if (mRaw >= 0.0) mag else -mag
	}

	/** Fast branchless-guard Euclidean norm for non-negative scalars `(a, b)`. */
	@JvmStatic
	fun fastHypotNonNeg(a: Double, b: Double): Double = when {
		a <= 0.0 -> b
		b <= 0.0 -> a
		else -> sqrt(a * a + b * b)
	}

	/** Euclidean norm of a 3-element slice in [arr] starting at [off]. */
	@JvmStatic
	@JvmOverloads
	fun norm3(arr: DoubleArray, off: Int = 0): Double {
		val x = arr[off + 0]
		val y = arr[off + 1]
		val z = arr[off + 2]
		return sqrt(x * x + y * y + z * z)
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
	@JvmOverloads
	fun isFiniteNonZeroQuat4(arr: DoubleArray, off: Int = 0, minNormSq: Double = 1e-12): Boolean {
		if (off + 3 >= arr.size) return false
		val x = arr[off + 0]
		val y = arr[off + 1]
		val z = arr[off + 2]
		val w = arr[off + 3]
		val n2 = x * x + y * y + z * z + w * w
		return x.isFinite() && y.isFinite() && z.isFinite() && w.isFinite() && n2.isFinite() && n2 > minNormSq
	}

	@JvmStatic
	@JvmOverloads
	fun isFiniteVec3Arr(arr: DoubleArray, off: Int = 0): Boolean {
		if (off + 2 >= arr.size) return false
		return arr[off + 0].isFinite() && arr[off + 1].isFinite() && arr[off + 2].isFinite()
	}

	/** Zero-allocation vector rotation by a unit quaternion `(qx, qy, qz, qw)` into [out] (`length >= 3`). */
	@JvmStatic
	fun rotateVecByQuatInto(
		qx: Double,
		qy: Double,
		qz: Double,
		qw: Double,
		vx: Double,
		vy: Double,
		vz: Double,
		out: DoubleArray,
	) {
		val tx = 2.0 * (qy * vz - qz * vy)
		val ty = 2.0 * (qz * vx - qx * vz)
		val tz = 2.0 * (qx * vy - qy * vx)
		out[0] = vx + qw * tx + (qy * tz - qz * ty)
		out[1] = vy + qw * ty + (qz * tx - qx * tz)
		out[2] = vz + qw * tz + (qx * ty - qy * tx)
	}

	/** Zero-allocation vector rotation by an unnormalized quaternion `(qxIn, qyIn, qzIn, qwIn)` into [out]. */
	@JvmStatic
	fun rotateVecByQuatNormInto(
		qxIn: Double,
		qyIn: Double,
		qzIn: Double,
		qwIn: Double,
		vx: Double,
		vy: Double,
		vz: Double,
		out: DoubleArray,
	) {
		val inv = 1.0 / sqrt(qxIn * qxIn + qyIn * qyIn + qzIn * qzIn + qwIn * qwIn)
		rotateVecByQuatInto(qxIn * inv, qyIn * inv, qzIn * inv, qwIn * inv, vx, vy, vz, out)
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

	/**
	 * Zero-allocation symmetric `n x n` cyclic Jacobi eigensolver (`A = V * diag(outEigs) * V^T`).
	 *
	 * Symmetrizes `aFlat` into `workA`, runs cyclic Givens rotations until the largest off-diagonal
	 * entry falls below `max(1e-15, 1e-13 * matScale)` (or `maxSweeps` completes), and sorts
	 * eigenvalues deterministically (`ascending = true` by default; `false` for descending).
	 * When `outVFlat` is non-null, column `k` (`outVFlat[row * n + k]`) stores the unit eigenvector
	 * paired with `outEigs[k]`.
	 *
	 * Safe for any small symmetric matrix (`n <= 9`, including indefinite `G - B` BCLS differences):
	 * returns `false` and writes zero eigenvalues / identity eigenvectors if any input is non-finite.
	 */
	@JvmStatic
	@JvmOverloads
	fun cyclicJacobiSymmetric(
		n: Int,
		aFlat: DoubleArray,
		aOff: Int = 0,
		outEigs: DoubleArray,
		workA: DoubleArray,
		outVFlat: DoubleArray? = null,
		ascending: Boolean = true,
		maxSweeps: Int = 20,
	): Boolean {
		if (n <= 0 || aOff < 0 || maxSweeps <= 0) return false
		val nn = n * n
		if (aFlat.size < aOff + nn || outEigs.size < n || workA.size < nn) return false
		if (outVFlat != null && outVFlat.size < nn) return false

		var matScale = 0.0
		for (r in 0 until n) {
			val rOff = r * n
			for (c in r until n) {
				val v = 0.5 * (aFlat[aOff + rOff + c] + aFlat[aOff + c * n + r])
				if (!v.isFinite()) {
					outEigs.fill(0.0, 0, n)
					if (outVFlat != null) {
						outVFlat.fill(0.0, 0, nn)
						for (i in 0 until n) outVFlat[i * n + i] = 1.0
					}
					return false
				}
				workA[rOff + c] = v
				workA[c * n + r] = v
				val av = abs(v)
				if (av > matScale) matScale = av
			}
		}

		if (outVFlat != null) {
			outVFlat.fill(0.0, 0, nn)
			for (i in 0 until n) outVFlat[i * n + i] = 1.0
		}

		if (matScale > 0.0) {
			val eps = max(1e-15, 1e-13 * matScale)
			for (sweep in 0 until maxSweeps) {
				var maxOff = 0.0
				for (p in 0 until n - 1) {
					val pOff = p * n
					for (q in (p + 1) until n) {
						val apq = workA[pOff + q]
						val absApq = abs(apq)
						if (absApq > maxOff) maxOff = absApq
						if (absApq <= eps) continue
						val qOff = q * n
						val app = workA[pOff + p]
						val aqq = workA[qOff + q]
						// Numerically stable Rutishauser formula: chooses the smaller rotation angle |t| <= 1
						val tau = (aqq - app) / (2.0 * apq)
						val t = if (tau >= 0.0) 1.0 / (tau + hypot(1.0, tau)) else -1.0 / (-tau + hypot(1.0, tau))
						val c = 1.0 / hypot(1.0, t)
						val s = t * c
						workA[pOff + p] = app - t * apq
						workA[qOff + q] = aqq + t * apq
						workA[pOff + q] = 0.0
						workA[qOff + p] = 0.0
						for (r in 0 until n) {
							if (r == p || r == q) continue
							val rOff = r * n
							val arp = workA[rOff + p]
							val arq = workA[rOff + q]
							val nrp = c * arp - s * arq
							val nrq = s * arp + c * arq
							workA[rOff + p] = nrp
							workA[pOff + r] = nrp
							workA[rOff + q] = nrq
							workA[qOff + r] = nrq
						}
						if (outVFlat != null) {
							for (r in 0 until n) {
								val rOff = r * n
								val vrp = outVFlat[rOff + p]
								val vrq = outVFlat[rOff + q]
								outVFlat[rOff + p] = c * vrp - s * vrq
								outVFlat[rOff + q] = s * vrp + c * vrq
							}
						}
					}
				}
				if (maxOff <= eps) break
			}
		}

		for (i in 0 until n) {
			val ev = workA[i * n + i]
			if (!ev.isFinite()) {
				outEigs.fill(0.0, 0, n)
				if (outVFlat != null) {
					outVFlat.fill(0.0, 0, nn)
					for (k in 0 until n) outVFlat[k * n + k] = 1.0
				}
				return false
			}
			outEigs[i] = ev
		}

		// Deterministic selection sort of eigenvalues (and paired columns of outVFlat if requested)
		for (i in 0 until n - 1) {
			var best = i
			var bestVal = outEigs[i]
			for (j in (i + 1) until n) {
				val v = outEigs[j]
				if (if (ascending) v < bestVal else v > bestVal) {
					best = j
					bestVal = v
				}
			}
			if (best != i) {
				outEigs[best] = outEigs[i]
				outEigs[i] = bestVal
				if (outVFlat != null) {
					for (r in 0 until n) {
						val rOff = r * n
						val tmp = outVFlat[rOff + i]
						outVFlat[rOff + i] = outVFlat[rOff + best]
						outVFlat[rOff + best] = tmp
					}
				}
			}
		}
		return true
	}

	/**
	 * Zero-allocation closest proper rotation matrix in `SO(3)` (Kabsch / Umeyama Procrustes)
	 * solved via 3x3 cyclic Jacobi on `M^T M`.
	 *
	 * Enforcing `det(V) = +1` and setting `u2 = u0 x u1` guarantees `det(U * V^T) = +1` and
	 * flips the smallest singular value automatically when `det(M) < 0`, matching SVD Procrustes
	 * to machine precision (`< 1e-13`) with 0 B heap allocation. Falls back to identity if `M`
	 * is non-finite or rank < 2.
	 */
	@JvmStatic
	fun projectToSo3InPlace(
		m9: DoubleArray,
		mOff: Int,
		out9: DoubleArray,
		outOff: Int,
		workMtM9: DoubleArray,
		workA9: DoubleArray,
		workV9: DoubleArray,
		workEigs3: DoubleArray,
	): Boolean {
		for (i in 0 until 9) {
			if (!m9[mOff + i].isFinite()) {
				writeIdentity3(out9, outOff)
				return false
			}
		}
		val m00 = m9[mOff + 0]
		val m01 = m9[mOff + 1]
		val m02 = m9[mOff + 2]
		val m10 = m9[mOff + 3]
		val m11 = m9[mOff + 4]
		val m12 = m9[mOff + 5]
		val m20 = m9[mOff + 6]
		val m21 = m9[mOff + 7]
		val m22 = m9[mOff + 8]

		// Build symmetric 3x3 Gram matrix S = M^T * M
		workMtM9[0] = m00 * m00 + m10 * m10 + m20 * m20
		workMtM9[1] = m00 * m01 + m10 * m11 + m20 * m21
		workMtM9[2] = m00 * m02 + m10 * m12 + m20 * m22
		workMtM9[3] = workMtM9[1]
		workMtM9[4] = m01 * m01 + m11 * m11 + m21 * m21
		workMtM9[5] = m01 * m02 + m11 * m12 + m21 * m22
		workMtM9[6] = workMtM9[2]
		workMtM9[7] = workMtM9[5]
		workMtM9[8] = m02 * m02 + m12 * m12 + m22 * m22

		if (!cyclicJacobiSymmetric(3, workMtM9, 0, workEigs3, workA9, workV9, ascending = false)) {
			writeIdentity3(out9, outOff)
			return false
		}

		// Right singular vectors v0, v1, v2 (columns of workV9 ordered by s0 >= s1 >= s2)
		val v00 = workV9[0]
		val v10 = workV9[3]
		val v20 = workV9[6]
		val v01 = workV9[1]
		val v11 = workV9[4]
		val v21 = workV9[7]
		var v02 = workV9[2]
		var v12 = workV9[5]
		var v22 = workV9[8]

		// Keep V right-handed (det(V) = +1) by flipping the smallest singular vector v2 if needed
		val detV = v00 * (v11 * v22 - v21 * v12) - v10 * (v01 * v22 - v21 * v02) + v20 * (v01 * v12 - v11 * v02)
		if (detV < 0.0) {
			v02 = -v02
			v12 = -v12
			v22 = -v22
		}

		val s0 = sqrt(max(0.0, workEigs3[0]))
		val s1 = sqrt(max(0.0, workEigs3[1]))
		if (s0 <= 1e-9 || s1 <= 1e-9) {
			writeIdentity3(out9, outOff)
			return false
		}

		// Left singular vectors u0 = (M * v0) / s0 and u1 = unit((M * v1) / s1 - (u0 . u1) * u0)
		var u00 = (m00 * v00 + m01 * v10 + m02 * v20) / s0
		var u10 = (m10 * v00 + m11 * v10 + m12 * v20) / s0
		var u20 = (m20 * v00 + m21 * v10 + m22 * v20) / s0
		val n0 = sqrt(u00 * u00 + u10 * u10 + u20 * u20)
		if (n0 <= 1e-9) {
			writeIdentity3(out9, outOff)
			return false
		}
		u00 /= n0
		u10 /= n0
		u20 /= n0

		var u01 = (m00 * v01 + m01 * v11 + m02 * v21) / s1
		var u11 = (m10 * v01 + m11 * v11 + m12 * v21) / s1
		var u21 = (m20 * v01 + m21 * v11 + m22 * v21) / s1
		val dot01 = u00 * u01 + u10 * u11 + u20 * u21
		u01 -= dot01 * u00
		u11 -= dot01 * u10
		u21 -= dot01 * u20
		val n1 = sqrt(u01 * u01 + u11 * u11 + u21 * u21)
		if (n1 <= 1e-9) {
			writeIdentity3(out9, outOff)
			return false
		}
		u01 /= n1
		u11 /= n1
		u21 /= n1

		// u2 = u0 x u1 ensures det(U) = +1, hence det(U * V^T) = +1
		val u02 = u10 * u21 - u20 * u11
		val u12 = u20 * u01 - u00 * u21
		val u22 = u00 * u11 - u10 * u01

		// R = U * V^T
		out9[outOff + 0] = u00 * v00 + u01 * v01 + u02 * v02
		out9[outOff + 1] = u00 * v10 + u01 * v11 + u02 * v12
		out9[outOff + 2] = u00 * v20 + u01 * v21 + u02 * v22
		out9[outOff + 3] = u10 * v00 + u11 * v01 + u12 * v02
		out9[outOff + 4] = u10 * v10 + u11 * v11 + u12 * v12
		out9[outOff + 5] = u10 * v20 + u11 * v21 + u12 * v22
		out9[outOff + 6] = u20 * v00 + u21 * v01 + u22 * v02
		out9[outOff + 7] = u20 * v10 + u21 * v11 + u22 * v12
		out9[outOff + 8] = u20 * v20 + u21 * v21 + u22 * v22
		return true
	}

	private fun writeIdentity3(out9: DoubleArray, off: Int) {
		out9[off + 0] = 1.0
		out9[off + 1] = 0.0
		out9[off + 2] = 0.0
		out9[off + 3] = 0.0
		out9[off + 4] = 1.0
		out9[off + 5] = 0.0
		out9[off + 6] = 0.0
		out9[off + 7] = 0.0
		out9[off + 8] = 1.0
	}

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
		strictSpd: Boolean = false,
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
			if (!d.isFinite() || (strictSpd && d <= regEps)) {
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
		return solveFromCholeskyInPlace(n, lFlat, b, xOut)
	}

	/**
	 * Zero-allocation forward/backward solve `L * L^T * x = b` from an already-factored
	 * lower-triangular Cholesky matrix [lFlat].
	 */
	@JvmStatic
	fun solveFromCholeskyInPlace(
		n: Int,
		lFlat: DoubleArray,
		b: DoubleArray,
		xOut: DoubleArray,
	): Boolean {
		if (n <= 0 || lFlat.size < n * n || b.size < n || xOut.size < n) return false
		// Forward substitution: L * y = b (store y in xOut temporarily)
		for (i in 0 until n) {
			val iOff = i * n
			var s = b[i]
			for (k in 0 until i) {
				s -= lFlat[iOff + k] * xOut[k]
			}
			val diag = lFlat[iOff + i]
			if (!diag.isFinite() || diag <= 0.0) {
				xOut.fill(0.0, 0, n)
				return false
			}
			val yI = s / diag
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
	 * Reusable scratch buffers for zero-phase `Crit2` / `zpSVF4` filtering so periodic callers
	 * (such as `LiveSwapMonitor`) avoid multi-MB temporary allocations on every evaluation.
	 */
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
		yBuf: DoubleArray? = null,
		vBuf: DoubleArray? = null,
		pacer: CooperativePacer? = null,
		paceEpoch: Long = 0L,
		paceEpochSource: AtomicLong? = null,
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
		zpFiltFiltExactWithScratch(x, n, d, t, tauS, zeta, gapResetS, out, scratch = null, pacer = null, paceEpoch = 0L)
	}

	/**
	 * Reusable-scratch, cooperatively-paced variant of [zpFiltFiltExact].
	 * Bit-exact arithmetic with [zpFiltFiltExact] while reusing caller-owned scratch arrays
	 * and optionally yielding via [pacer] inside inner filter sweeps.
	 */
	internal fun zpFiltFiltExactWithScratch(
		x: DoubleArray,
		n: Int,
		d: Int,
		t: DoubleArray,
		tauS: Double,
		zeta: Double = 0.7071067811865476,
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
		val dts = if (scratch != null) {
			scratch.ensureDts(n)
		} else {
			DoubleArray(n - 1)
		}
		for (i in 0 until n - 1) {
			dts[i] = max(1e-4, t[i + 1] - t[i])
		}
		val dtMed = medianInPlace(dts, n - 1)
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
		zpSvf4AndAccelWithScratch(x, n, d, t, fcHz, gapResetS, outFilt, outD2, scratch = null, pacer = null, paceEpoch = 0L)
	}

	/**
	 * Reusable-scratch, cooperatively-paced variant of [zpSvf4AndAccelOptional].
	 * Returns `false` if [pacer] signalled an epoch/interrupt abort mid-pass.
	 */
	internal fun zpSvf4AndAccelWithScratch(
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
			if (!zpFiltFiltExactWithScratch(x, n, d, t, tauS, zeta = 1.0, gapResetS = gapResetS, out = pass1, scratch = scratch, pacer = pacer, paceEpoch = paceEpoch, paceEpochSource = paceEpochSource)) return false
			if (!zpFiltFiltExactWithScratch(pass1, n, d, t, tauS, zeta = 1.0, gapResetS = gapResetS, out = outFilt, scratch = scratch, pacer = pacer, paceEpoch = paceEpoch, paceEpochSource = paceEpochSource)) return false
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
			if (!zpFiltFiltExactWithScratch(inSlice, n, dc, t, tauS, zeta = 1.0, gapResetS = gapResetS, out = pass1Slice, scratch = scratch, pacer = pacer, paceEpoch = paceEpoch, paceEpochSource = paceEpochSource)) return false
			if (!zpFiltFiltExactWithScratch(pass1Slice, n, dc, t, tauS, zeta = 1.0, gapResetS = gapResetS, out = filtSlice, scratch = scratch, pacer = pacer, paceEpoch = paceEpoch, paceEpochSource = paceEpochSource)) return false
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

	/**
	 * Zero-allocation FP64 Rodrigues exponential map `SO(3) = exp([wx, wy, wz]_x)`
	 * writing a row-major `3x3` rotation matrix into [out9] at [outOff].
	 */
	@JvmStatic
	@JvmOverloads
	fun so3Exp(wx: Double, wy: Double, wz: Double, out9: DoubleArray, outOff: Int = 0) {
		val th2 = wx * wx + wy * wy + wz * wz
		if (!wx.isFinite() || !wy.isFinite() || !wz.isFinite() || !th2.isFinite()) {
			out9[outOff + 0] = 1.0
			out9[outOff + 1] = 0.0
			out9[outOff + 2] = 0.0
			out9[outOff + 3] = 0.0
			out9[outOff + 4] = 1.0
			out9[outOff + 5] = 0.0
			out9[outOff + 6] = 0.0
			out9[outOff + 7] = 0.0
			out9[outOff + 8] = 1.0
			return
		}
		val th = sqrt(th2)
		val a: Double
		val b: Double
		if (th < 1e-6) {
			a = 1.0 - th2 / 6.0
			b = 0.5 - th2 / 24.0
		} else {
			a = sin(th) / th
			b = (1.0 - cos(th)) / th2
		}
		val xx = wx * wx
		val yy = wy * wy
		val zz = wz * wz
		val xy = wx * wy
		val xz = wx * wz
		val yz = wy * wz
		out9[outOff + 0] = 1.0 - b * (yy + zz)
		out9[outOff + 1] = -a * wz + b * xy
		out9[outOff + 2] = a * wy + b * xz
		out9[outOff + 3] = a * wz + b * xy
		out9[outOff + 4] = 1.0 - b * (xx + zz)
		out9[outOff + 5] = -a * wx + b * yz
		out9[outOff + 6] = -a * wy + b * xz
		out9[outOff + 7] = a * wx + b * yz
		out9[outOff + 8] = 1.0 - b * (xx + yy)
	}

	/**
	 * Zero-allocation FP64 Lie-group logarithm `so(3) = log(R)` using `atan2(0.5 * wn, 0.5 * (tr - 1))`
	 * with small-angle Taylor series and near-`pi` symmetric-eigenvector branch guards.
	 */
	@JvmStatic
	@JvmOverloads
	fun so3Log(r9: DoubleArray, rOff: Int = 0, out3: DoubleArray, outOff: Int = 0) {
		so3LogScalars(
			r9[rOff + 0], r9[rOff + 1], r9[rOff + 2],
			r9[rOff + 3], r9[rOff + 4], r9[rOff + 5],
			r9[rOff + 6], r9[rOff + 7], r9[rOff + 8],
			out3,
			outOff,
		)
	}

	private fun so3LogScalars(
		r0: Double,
		r1: Double,
		r2: Double,
		r3: Double,
		r4: Double,
		r5: Double,
		r6: Double,
		r7: Double,
		r8: Double,
		out3: DoubleArray,
		outOff: Int,
	) {
		val vx = r7 - r5
		val vy = r2 - r6
		val vz = r3 - r1
		val wn = sqrt(vx * vx + vy * vy + vz * vz)
		val tr = r0 + r4 + r8
		val th = atan2(0.5 * wn, 0.5 * (tr - 1.0))
		if (!th.isFinite()) {
			out3[outOff + 0] = 0.0
			out3[outOff + 1] = 0.0
			out3[outOff + 2] = 0.0
			return
		}
		if (th < 1e-5) {
			val scale = 0.5 + (th * th) / 12.0
			out3[outOff + 0] = scale * vx
			out3[outOff + 1] = scale * vy
			out3[outOff + 2] = scale * vz
			return
		}
		if (th < PI - 1e-3 && wn > 1e-12) {
			val scale = th / wn
			out3[outOff + 0] = scale * vx
			out3[outOff + 1] = scale * vy
			out3[outOff + 2] = scale * vz
			return
		}
		// Near-pi branch: extract unit axis from largest column of 0.5 * (R + R^T) + I
		val d0 = r0 + 1.0
		val d1 = r4 + 1.0
		val d2 = r8 + 1.0
		val s01 = 0.5 * (r1 + r3)
		val s02 = 0.5 * (r2 + r6)
		val s12 = 0.5 * (r5 + r7)
		var ax: Double
		var ay: Double
		var az: Double
		if (d0 >= d1 && d0 >= d2) {
			ax = d0
			ay = s01
			az = s02
		} else if (d1 >= d2) {
			ax = s01
			ay = d1
			az = s12
		} else {
			ax = s02
			ay = s12
			az = d2
		}
		val an = sqrt(ax * ax + ay * ay + az * az)
		if (an > 1e-12) {
			ax /= an
			ay /= an
			az /= an
			if (wn > 1e-12 && ax * vx + ay * vy + az * vz < 0.0) {
				ax = -ax
				ay = -ay
				az = -az
			}
			out3[outOff + 0] = th * ax
			out3[outOff + 1] = th * ay
			out3[outOff + 2] = th * az
		} else {
			out3[outOff + 0] = 0.0
			out3[outOff + 1] = th
			out3[outOff + 2] = 0.0
		}
	}

	/** Zero-allocation pure Y-axis rotation matrix `R_y(rad)` written into [out9] at [outOff]. */
	@JvmStatic
	@JvmOverloads
	fun rotYMat3(rad: Double, out9: DoubleArray, outOff: Int = 0) {
		val c = cos(rad)
		val s = sin(rad)
		out9[outOff + 0] = c
		out9[outOff + 1] = 0.0
		out9[outOff + 2] = s
		out9[outOff + 3] = 0.0
		out9[outOff + 4] = 1.0
		out9[outOff + 5] = 0.0
		out9[outOff + 6] = -s
		out9[outOff + 7] = 0.0
		out9[outOff + 8] = c
	}

	/**
	 * Exact zero-allocation Y-XZ swing-twist factorization `R = R_y(gamma) * exp([d_x, 0, d_z]_x)`.
	 * Returns `gamma` (radians) and writes `[d_x, d_z]` into [outTiltXZ2] at [outOff].
	 */
	@JvmStatic
	@JvmOverloads
	fun swingTwistYXZ(r9: DoubleArray, rOff: Int = 0, outTiltXZ2: DoubleArray, outOff: Int = 0): Double {
		val r0 = r9[rOff + 0]
		val r1 = r9[rOff + 1]
		val r2 = r9[rOff + 2]
		val r3 = r9[rOff + 3]
		val r4 = r9[rOff + 4]
		val r5 = r9[rOff + 5]
		val r6 = r9[rOff + 6]
		val r7 = r9[rOff + 7]
		val r8 = r9[rOff + 8]
		if (
			!r0.isFinite() ||
			!r1.isFinite() ||
			!r2.isFinite() ||
			!r3.isFinite() ||
			!r4.isFinite() ||
			!r5.isFinite() ||
			!r6.isFinite() ||
			!r7.isFinite() ||
			!r8.isFinite()
		) {
			outTiltXZ2[outOff + 0] = 0.0
			outTiltXZ2[outOff + 1] = 0.0
			return 0.0
		}
		val gammaRaw = verticalYawRadFromMat3(r9, rOff)
		val gamma = if (gammaRaw.isFinite()) gammaRaw else 0.0
		val c = cos(gamma)
		val s = sin(gamma)
		// Q = R_y(-gamma) * R = exp([d_x, 0, d_z]_x)
		val q0 = c * r0 - s * r6
		val q1 = c * r1 - s * r7
		val q2 = c * r2 - s * r8
		val q6 = s * r0 + c * r6
		val q7 = s * r1 + c * r7
		val q8 = s * r2 + c * r8
		val vx = q7 - r5
		val vy = q2 - q6
		val vz = r3 - q1
		val wn = sqrt(vx * vx + vy * vy + vz * vz)
		val th = atan2(0.5 * wn, 0.5 * (q0 + r4 + q8 - 1.0))
		if (!th.isFinite()) {
			outTiltXZ2[outOff + 0] = 0.0
			outTiltXZ2[outOff + 1] = 0.0
			return gamma
		}
		val dx: Double
		val dz: Double
		if (th < 1e-5) {
			val scale = 0.5 + (th * th) / 12.0
			dx = scale * vx
			dz = scale * vz
		} else if (th < PI - 1e-3 && wn > 1e-12) {
			val scale = th / wn
			dx = scale * vx
			dz = scale * vz
		} else {
			val d0 = q0 + 1.0
			val d1 = r4 + 1.0
			val d2 = q8 + 1.0
			val s01 = 0.5 * (q1 + r3)
			val s02 = 0.5 * (q2 + q6)
			val s12 = 0.5 * (r5 + q7)
			var ax: Double
			var ay: Double
			var az: Double
			if (d0 >= d1 && d0 >= d2) {
				ax = d0
				ay = s01
				az = s02
			} else if (d1 >= d2) {
				ax = s01
				ay = d1
				az = s12
			} else {
				ax = s02
				ay = s12
				az = d2
			}
			val an = sqrt(ax * ax + ay * ay + az * az)
			if (an > 1e-12) {
				ax /= an
				az /= an
				if (wn > 1e-12 && ax * vx + (ay / an) * vy + az * vz < 0.0) {
					ax = -ax
					az = -az
				}
				dx = th * ax
				dz = th * az
			} else {
				dx = th
				dz = 0.0
			}
		}
		outTiltXZ2[outOff + 0] = if (dx.isFinite()) dx else 0.0
		outTiltXZ2[outOff + 1] = if (dz.isFinite()) dz else 0.0
		return gamma
	}

	/** Zero-allocation `3x3` product `out = A * B` (safe when [out9] aliases [a] or [b]). */
	@JvmStatic
	@JvmOverloads
	fun mat3Mul(a: DoubleArray, aOff: Int, b: DoubleArray, bOff: Int, out9: DoubleArray, outOff: Int = 0) {
		val a0 = a[aOff + 0]
		val a1 = a[aOff + 1]
		val a2 = a[aOff + 2]
		val a3 = a[aOff + 3]
		val a4 = a[aOff + 4]
		val a5 = a[aOff + 5]
		val a6 = a[aOff + 6]
		val a7 = a[aOff + 7]
		val a8 = a[aOff + 8]
		val b0 = b[bOff + 0]
		val b1 = b[bOff + 1]
		val b2 = b[bOff + 2]
		val b3 = b[bOff + 3]
		val b4 = b[bOff + 4]
		val b5 = b[bOff + 5]
		val b6 = b[bOff + 6]
		val b7 = b[bOff + 7]
		val b8 = b[bOff + 8]
		out9[outOff + 0] = a0 * b0 + a1 * b3 + a2 * b6
		out9[outOff + 1] = a0 * b1 + a1 * b4 + a2 * b7
		out9[outOff + 2] = a0 * b2 + a1 * b5 + a2 * b8
		out9[outOff + 3] = a3 * b0 + a4 * b3 + a5 * b6
		out9[outOff + 4] = a3 * b1 + a4 * b4 + a5 * b7
		out9[outOff + 5] = a3 * b2 + a4 * b5 + a5 * b8
		out9[outOff + 6] = a6 * b0 + a7 * b3 + a8 * b6
		out9[outOff + 7] = a6 * b1 + a7 * b4 + a8 * b7
		out9[outOff + 8] = a6 * b2 + a7 * b5 + a8 * b8
	}

	/** Zero-allocation `3x3` product `out = A^T * B` (safe when [out9] aliases [a] or [b]). */
	@JvmStatic
	@JvmOverloads
	fun mat3MulTransA(a: DoubleArray, aOff: Int, b: DoubleArray, bOff: Int, out9: DoubleArray, outOff: Int = 0) {
		val a0 = a[aOff + 0]
		val a1 = a[aOff + 1]
		val a2 = a[aOff + 2]
		val a3 = a[aOff + 3]
		val a4 = a[aOff + 4]
		val a5 = a[aOff + 5]
		val a6 = a[aOff + 6]
		val a7 = a[aOff + 7]
		val a8 = a[aOff + 8]
		val b0 = b[bOff + 0]
		val b1 = b[bOff + 1]
		val b2 = b[bOff + 2]
		val b3 = b[bOff + 3]
		val b4 = b[bOff + 4]
		val b5 = b[bOff + 5]
		val b6 = b[bOff + 6]
		val b7 = b[bOff + 7]
		val b8 = b[bOff + 8]
		out9[outOff + 0] = a0 * b0 + a3 * b3 + a6 * b6
		out9[outOff + 1] = a0 * b1 + a3 * b4 + a6 * b7
		out9[outOff + 2] = a0 * b2 + a3 * b5 + a6 * b8
		out9[outOff + 3] = a1 * b0 + a4 * b3 + a7 * b6
		out9[outOff + 4] = a1 * b1 + a4 * b4 + a7 * b7
		out9[outOff + 5] = a1 * b2 + a4 * b5 + a7 * b8
		out9[outOff + 6] = a2 * b0 + a5 * b3 + a8 * b6
		out9[outOff + 7] = a2 * b1 + a5 * b4 + a8 * b7
		out9[outOff + 8] = a2 * b2 + a5 * b5 + a8 * b8
	}

	/** Zero-allocation `3x3` product `out = A * B^T` (safe when [out9] aliases [a] or [b]). */
	@JvmStatic
	@JvmOverloads
	fun mat3MulTransB(a: DoubleArray, aOff: Int, b: DoubleArray, bOff: Int, out9: DoubleArray, outOff: Int = 0) {
		val a0 = a[aOff + 0]
		val a1 = a[aOff + 1]
		val a2 = a[aOff + 2]
		val a3 = a[aOff + 3]
		val a4 = a[aOff + 4]
		val a5 = a[aOff + 5]
		val a6 = a[aOff + 6]
		val a7 = a[aOff + 7]
		val a8 = a[aOff + 8]
		val b0 = b[bOff + 0]
		val b1 = b[bOff + 1]
		val b2 = b[bOff + 2]
		val b3 = b[bOff + 3]
		val b4 = b[bOff + 4]
		val b5 = b[bOff + 5]
		val b6 = b[bOff + 6]
		val b7 = b[bOff + 7]
		val b8 = b[bOff + 8]
		out9[outOff + 0] = a0 * b0 + a1 * b1 + a2 * b2
		out9[outOff + 1] = a0 * b3 + a1 * b4 + a2 * b5
		out9[outOff + 2] = a0 * b6 + a1 * b7 + a2 * b8
		out9[outOff + 3] = a3 * b0 + a4 * b1 + a5 * b2
		out9[outOff + 4] = a3 * b3 + a4 * b4 + a5 * b5
		out9[outOff + 5] = a3 * b6 + a4 * b7 + a5 * b8
		out9[outOff + 6] = a6 * b0 + a7 * b1 + a8 * b2
		out9[outOff + 7] = a6 * b3 + a7 * b4 + a8 * b5
		out9[outOff + 8] = a6 * b6 + a7 * b7 + a8 * b8
	}

	/** Zero-allocation matrix-vector product `out3 = R * v`. */
	@JvmStatic
	@JvmOverloads
	fun mat3MulVec(r: DoubleArray, rOff: Int, vx: Double, vy: Double, vz: Double, out3: DoubleArray, outOff: Int = 0) {
		out3[outOff + 0] = r[rOff + 0] * vx + r[rOff + 1] * vy + r[rOff + 2] * vz
		out3[outOff + 1] = r[rOff + 3] * vx + r[rOff + 4] * vy + r[rOff + 5] * vz
		out3[outOff + 2] = r[rOff + 6] * vx + r[rOff + 7] * vy + r[rOff + 8] * vz
	}

	/** Zero-allocation transpose matrix-vector product `out3 = R^T * v`. */
	@JvmStatic
	@JvmOverloads
	fun mat3MulTransVec(r: DoubleArray, rOff: Int, vx: Double, vy: Double, vz: Double, out3: DoubleArray, outOff: Int = 0) {
		out3[outOff + 0] = r[rOff + 0] * vx + r[rOff + 3] * vy + r[rOff + 6] * vz
		out3[outOff + 1] = r[rOff + 1] * vx + r[rOff + 4] * vy + r[rOff + 7] * vz
		out3[outOff + 2] = r[rOff + 2] * vx + r[rOff + 5] * vy + r[rOff + 8] * vz
	}

	/** Zero-allocation in-place 3x3 rotation of a 3-vector `vec[vecOff..+2] = mat9 * vec[vecOff..+2]`. */
	@JvmStatic
	fun rotateVec3InPlace(mat9: DoubleArray, matOff: Int, vec: DoubleArray, vecOff: Int) {
		val x = vec[vecOff + 0]
		val y = vec[vecOff + 1]
		val z = vec[vecOff + 2]
		vec[vecOff + 0] = mat9[matOff + 0] * x + mat9[matOff + 1] * y + mat9[matOff + 2] * z
		vec[vecOff + 1] = mat9[matOff + 3] * x + mat9[matOff + 4] * y + mat9[matOff + 5] * z
		vec[vecOff + 2] = mat9[matOff + 6] * x + mat9[matOff + 7] * y + mat9[matOff + 8] * z
	}

	/** Returns `(A^T * B)[r, c]` for row-major 3x3 matrices [a9] and [b9]. */
	@JvmStatic
	fun mat3TransMulElem(a9: DoubleArray, b9: DoubleArray, r: Int, c: Int): Double = a9[0 * 3 + r] * b9[0 * 3 + c] + a9[1 * 3 + r] * b9[1 * 3 + c] + a9[2 * 3 + r] * b9[2 * 3 + c]

	/** Allocates a fresh row-major 3x3 identity matrix. */
	@JvmStatic
	fun identityMat3(): DoubleArray = doubleArrayOf(
		1.0, 0.0, 0.0,
		0.0, 1.0, 0.0,
		0.0, 0.0, 1.0,
	)

	/** Writes a row-major 3x3 identity matrix into [dst] starting at [off]. */
	@JvmStatic
	@JvmOverloads
	fun setIdentityMat3(dst: DoubleArray, off: Int = 0) {
		dst[off + 0] = 1.0
		dst[off + 1] = 0.0
		dst[off + 2] = 0.0
		dst[off + 3] = 0.0
		dst[off + 4] = 1.0
		dst[off + 5] = 0.0
		dst[off + 6] = 0.0
		dst[off + 7] = 0.0
		dst[off + 8] = 1.0
	}

	/** Zero-allocation SO(3) geodesic SLERP between two row-major 3x3 matrices [r0] and [r1]. */
	@JvmStatic
	fun slerpMat3(
		r0: DoubleArray,
		r0Off: Int,
		r1: DoubleArray,
		r1Off: Int,
		alpha: Double,
		out9: DoubleArray,
		outOff: Int,
		work9: DoubleArray,
		work3: DoubleArray,
	) {
		mat3MulTransA(r0, r0Off, r1, r1Off, work9, 0)
		so3Log(work9, 0, work3, 0)
		so3Exp(work3[0] * alpha, work3[1] * alpha, work3[2] * alpha, work9, 0)
		mat3Mul(r0, r0Off, work9, 0, out9, outOff)
	}

	/**
	 * Zero-allocation clamped FP64 `so(3) = log(R)` matching `HighDisturbanceTrackerFilter` (`K9_Final`)
	 * with `th < 1e-7` Taylor branch, `sn > 1e-8` branch, and `max(0, 0.5*(r_ii + 1))` near-pi axis recovery.
	 */
	@JvmStatic
	fun so3LogClampedInto(r: DoubleArray, out: DoubleArray) {
		val r00 = r[0]
		val r01 = r[1]
		val r02 = r[2]
		val r10 = r[3]
		val r11 = r[4]
		val r12 = r[5]
		val r20 = r[6]
		val r21 = r[7]
		val r22 = r[8]
		val tr = r00 + r11 + r22
		val vx = r21 - r12
		val vy = r02 - r20
		val vz = r10 - r01
		val sn = sqrt(vx * vx + vy * vy + vz * vz) * 0.5
		val cs = (0.5 * (tr - 1.0)).coerceIn(-1.0, 1.0)
		val th = atan2(sn, cs)
		if (th < 1e-7) {
			val sc = 0.5 * (1.0 + th * th / 6.0)
			out[0] = sc * vx
			out[1] = sc * vy
			out[2] = sc * vz
			return
		}
		if (sn > 1e-8) {
			val sc = th / (2.0 * sn)
			out[0] = sc * vx
			out[1] = sc * vy
			out[2] = sc * vz
			return
		}
		val d0 = max(0.0, 0.5 * (r00 + 1.0))
		val d1 = max(0.0, 0.5 * (r11 + 1.0))
		val d2 = max(0.0, 0.5 * (r22 + 1.0))
		val ax: Double
		val ay: Double
		val az: Double
		if (d0 >= d1 && d0 >= d2) {
			ax = sqrt(d0)
			val inv = 0.5 / max(ax, 1e-8)
			ay = (r01 + r10) * inv
			az = (r02 + r20) * inv
		} else if (d1 >= d2) {
			ay = sqrt(d1)
			val inv = 0.5 / max(ay, 1e-8)
			ax = (r01 + r10) * inv
			az = (r12 + r21) * inv
		} else {
			az = sqrt(d2)
			val inv = 0.5 / max(az, 1e-8)
			ax = (r02 + r20) * inv
			ay = (r12 + r21) * inv
		}
		val nrm = sqrt(ax * ax + ay * ay + az * az)
		if (nrm < 1e-12) {
			out[0] = 0.0
			out[1] = 0.0
			out[2] = 0.0
			return
		}
		val sc = th / nrm
		out[0] = sc * ax
		out[1] = sc * ay
		out[2] = sc * az
	}

	/** Zero-allocation symmetric world covariance transform `out = R * diag(g0, g1, g2) * R^T`. */
	@JvmStatic
	fun rotDiagWorldInto(r: DoubleArray, rOff: Int, g0: Double, g1: Double, g2: Double, out: DoubleArray) {
		val r00 = r[rOff + 0]
		val r01 = r[rOff + 1]
		val r02 = r[rOff + 2]
		val r10 = r[rOff + 3]
		val r11 = r[rOff + 4]
		val r12 = r[rOff + 5]
		val r20 = r[rOff + 6]
		val r21 = r[rOff + 7]
		val r22 = r[rOff + 8]
		val m00 = g0 * r00 * r00 + g1 * r01 * r01 + g2 * r02 * r02
		val m01 = g0 * r00 * r10 + g1 * r01 * r11 + g2 * r02 * r12
		val m02 = g0 * r00 * r20 + g1 * r01 * r21 + g2 * r02 * r22
		val m11 = g0 * r10 * r10 + g1 * r11 * r11 + g2 * r12 * r12
		val m12 = g0 * r10 * r20 + g1 * r11 * r21 + g2 * r12 * r22
		val m22 = g0 * r20 * r20 + g1 * r21 * r21 + g2 * r22 * r22
		out[0] = m00
		out[1] = m01
		out[2] = m02
		out[3] = m01
		out[4] = m11
		out[5] = m12
		out[6] = m02
		out[7] = m12
		out[8] = m22
	}

	/** Zero-allocation FP64 rotation-matrix-to-quaternion writing `[qw, qx, qy, qz]` into [out4Wxyz]. */
	@JvmStatic
	fun mat3ToQuatWxyz(m: DoubleArray, o: Int, out4Wxyz: DoubleArray) {
		val m00 = m[o + 0]
		val m11 = m[o + 4]
		val m22 = m[o + 8]
		val tr = m00 + m11 + m22
		val qw: Double
		val qx: Double
		val qy: Double
		val qz: Double
		if (tr > 0.0) {
			val s = sqrt(max(1e-12, tr + 1.0)) * 2.0
			qw = 0.25 * s
			qx = (m[o + 7] - m[o + 5]) / s
			qy = (m[o + 2] - m[o + 6]) / s
			qz = (m[o + 3] - m[o + 1]) / s
		} else if (m00 >= m11 && m00 >= m22) {
			val s = sqrt(max(1e-12, 1.0 + m00 - m11 - m22)) * 2.0
			qw = (m[o + 7] - m[o + 5]) / s
			qx = 0.25 * s
			qy = (m[o + 1] + m[o + 3]) / s
			qz = (m[o + 2] + m[o + 6]) / s
		} else if (m11 >= m22) {
			val s = sqrt(max(1e-12, 1.0 + m11 - m00 - m22)) * 2.0
			qw = (m[o + 2] - m[o + 6]) / s
			qx = (m[o + 1] + m[o + 3]) / s
			qy = 0.25 * s
			qz = (m[o + 5] + m[o + 7]) / s
		} else {
			val s = sqrt(max(1e-12, 1.0 + m22 - m00 - m11)) * 2.0
			qw = (m[o + 3] - m[o + 1]) / s
			qx = (m[o + 2] + m[o + 6]) / s
			qy = (m[o + 5] + m[o + 7]) / s
			qz = 0.25 * s
		}
		val inv = 1.0 / max(sqrt(qw * qw + qx * qx + qy * qy + qz * qz), 1e-12)
		out4Wxyz[0] = qw * inv
		out4Wxyz[1] = qx * inv
		out4Wxyz[2] = qy * inv
		out4Wxyz[3] = qz * inv
	}

	/** Zero-allocation shortest-arc FP64 quaternion SLERP writing `[qw, qx, qy, qz]` into [out4Wxyz]. */
	@JvmStatic
	fun slerpQuatsWxyzInto(
		aw: Double,
		ax: Double,
		ay: Double,
		az: Double,
		bwIn: Double,
		bxIn: Double,
		byIn: Double,
		bzIn: Double,
		t: Double,
		out4Wxyz: DoubleArray,
	) {
		var bw = bwIn
		var bx = bxIn
		var by = byIn
		var bz = bzIn
		var dot = aw * bw + ax * bx + ay * by + az * bz
		if (dot < 0.0) {
			bw = -bw
			bx = -bx
			by = -by
			bz = -bz
			dot = -dot
		}
		val s0: Double
		val s1: Double
		if (dot > 0.9999995) {
			s0 = 1.0 - t
			s1 = t
		} else {
			val th = acos(dot.coerceIn(-1.0, 1.0))
			val sinTh = sqrt(max(1.0 - dot * dot, 1e-24))
			s0 = sin((1.0 - t) * th) / sinTh
			s1 = sin(t * th) / sinTh
		}
		val ow = s0 * aw + s1 * bw
		val ox = s0 * ax + s1 * bx
		val oy = s0 * ay + s1 * by
		val oz = s0 * az + s1 * bz
		val invO = 1.0 / max(sqrt(ow * ow + ox * ox + oy * oy + oz * oz), 1e-12)
		out4Wxyz[0] = ow * invO
		out4Wxyz[1] = ox * invO
		out4Wxyz[2] = oy * invO
		out4Wxyz[3] = oz * invO
	}

	/**
	 * Zero-allocation FloatArray-backed hemisphere-aligned zero-phase quaternion smoothing
	 * reusing caller-owned [scratch], [qIn4] (`>= n * 4`), and [qOut4] (`>= n * 4`).
	 * Returns `false` if [pacer] signalled an abort.
	 */
	internal fun zpFiltFiltQuatFloatWithScratch(
		qFlat: FloatArray,
		n: Int,
		stride: Int,
		offset: Int,
		t: DoubleArray,
		tauS: Double = 1.0 / (2.0 * PI * 4.2),
		gapResetS: Double = 0.15,
		outQ: FloatArray,
		outStride: Int = stride,
		outOffset: Int = offset,
		scratch: ZpFilterScratch,
		qIn4: DoubleArray,
		qOut4: DoubleArray,
		pacer: CooperativePacer? = null,
		paceEpoch: Long = 0L,
	): Boolean {
		if (n <= 0) return true
		for (i in 0 until n) {
			val sOff = i * stride + offset
			var qx = qFlat[sOff + 0].toDouble()
			var qy = qFlat[sOff + 1].toDouble()
			var qz = qFlat[sOff + 2].toDouble()
			var qw = qFlat[sOff + 3].toDouble()
			val norm = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
			if (norm.isFinite() && norm > 1e-12) {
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
				val dot = qIn4[pOff + 0] * qx + qIn4[pOff + 1] * qy + qIn4[pOff + 2] * qz + qIn4[pOff + 3] * qw
				if (dot < 0.0) {
					qx = -qx
					qy = -qy
					qz = -qz
					qw = -qw
				}
			}
			val dOff = i * 4
			qIn4[dOff + 0] = qx
			qIn4[dOff + 1] = qy
			qIn4[dOff + 2] = qz
			qIn4[dOff + 3] = qw
		}
		if (!zpFiltFiltExactWithScratch(qIn4, n, 4, t, tauS, 0.7071067811865476, gapResetS, qOut4, scratch = scratch, pacer = pacer, paceEpoch = paceEpoch)) {
			return false
		}
		for (i in 0 until n) {
			val fOff = i * 4
			var qx = qOut4[fOff + 0]
			var qy = qOut4[fOff + 1]
			var qz = qOut4[fOff + 2]
			var qw = qOut4[fOff + 3]
			val norm = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
			if (norm.isFinite() && norm > 1e-12) {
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
			outQ[dstOff + 0] = qx.toFloat()
			outQ[dstOff + 1] = qy.toFloat()
			outQ[dstOff + 2] = qz.toFloat()
			outQ[dstOff + 3] = qw.toFloat()
		}
		return true
	}

	const val O24_COUNT = 24
	const val O24_IDX_IDENTITY = 0
	const val O24_IDX_RX180 = 1
	const val O24_IDX_RY180 = 2
	const val O24_IDX_RZ180 = 3

	/**
	 * Proper chiral octahedral rotation group `O_24` (`24` row-major `3x3` matrices with `det = +1`,
	 * flat `24 * 9 = 216` doubles). Indices `0..3` are fixed as `I`, `Rx180`, `Ry180`, `Rz180`.
	 */
	@JvmField
	val OCTAHEDRAL_O24_MATS: DoubleArray = DoubleArray(O24_COUNT * 9)

	/** Human-readable pure-ASCII labels matching [OCTAHEDRAL_O24_MATS]. */
	@JvmField
	val OCTAHEDRAL_O24_LABELS: Array<String> = Array(O24_COUNT) { "" }

	init {
		val perms = arrayOf(
			intArrayOf(0, 1, 2),
			intArrayOf(0, 2, 1),
			intArrayOf(1, 0, 2),
			intArrayOf(1, 2, 0),
			intArrayOf(2, 0, 1),
			intArrayOf(2, 1, 0),
		)
		val matList = ArrayList<DoubleArray>(O24_COUNT)
		val lblList = ArrayList<String>(O24_COUNT)
		val signs = doubleArrayOf(-1.0, 1.0)
		for (p in perms) {
			for (s0 in signs) {
				for (s1 in signs) {
					for (s2 in signs) {
						val m = DoubleArray(9)
						m[0 * 3 + p[0]] = s0
						m[1 * 3 + p[1]] = s1
						m[2 * 3 + p[2]] = s2
						val det = m[0] *
							(m[4] * m[8] - m[5] * m[7]) -
							m[1] *
							(m[3] * m[8] - m[5] * m[6]) +
							m[2] *
							(m[3] * m[7] - m[4] * m[6])
						if (det < 0.5) continue
						val lbl = if (p[0] == 0 && p[1] == 1 && p[2] == 2) {
							when {
								s0 > 0 && s1 > 0 && s2 > 0 -> "I"
								s0 > 0 && s1 < 0 && s2 < 0 -> "Rx180"
								s0 < 0 && s1 > 0 && s2 < 0 -> "Ry180"
								else -> "Rz180"
							}
						} else {
							val c0 = if (s0 > 0) '+' else '-'
							val c1 = if (s1 > 0) '+' else '-'
							val c2 = if (s2 > 0) '+' else '-'
							"p${p[0]}${p[1]}${p[2]}s$c0$c1$c2"
						}
						matList.add(m)
						lblList.add(lbl)
					}
				}
			}
		}
		// Place I, Rx180, Ry180, Rz180 deterministically at indices 0..3
		val pinned = arrayOf("I", "Rx180", "Ry180", "Rz180")
		val order = IntArray(O24_COUNT)
		var outIdx = 0
		for (nm in pinned) {
			val found = lblList.indexOf(nm)
			order[outIdx++] = found
		}
		for (i in 0 until lblList.size) {
			if (lblList[i] !in pinned) order[outIdx++] = i
		}
		for (i in 0 until O24_COUNT) {
			val src = order[i]
			System.arraycopy(matList[src], 0, OCTAHEDRAL_O24_MATS, i * 9, 9)
			OCTAHEDRAL_O24_LABELS[i] = lblList[src]
		}
	}
}

package dev.slimevr.tracking.processor.ik

import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Zero-dependency FP64 math primitives for the Pure-Kotlin IK stack.
 */
object IkMath {

	internal fun sq(x: Double) = x * x

	/** Recover the real component of a unit quaternion stored in the w >= 0 hemisphere. */
	internal fun positiveQuatW(x: Double, y: Double, z: Double) = sqrt(max(0.0, 1.0 - x * x - y * y - z * z))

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
	@JvmOverloads
	fun quatToMat3(q: Quaternion, out: DoubleArray, off: Int = 0) = quatToMat3(q.x.toDouble(), q.y.toDouble(), q.z.toDouble(), q.w.toDouble(), out, off)

	/** FloatArray convenience overload matching [quatToMat3] row-major layout (`x, y, z, w`). */
	internal fun quatToMat3F(q: FloatArray, off: Int, out: DoubleArray, outOff: Int = 0) = quatToMat3(
		q[off].toDouble(),
		q[off + 1].toDouble(),
		q[off + 2].toDouble(),
		q[off + 3].toDouble(),
		out,
		outOff,
	)

	@JvmStatic
	@JvmOverloads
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
	@JvmOverloads
	fun mat3ToQuat(m: DoubleArray, off: Int = 0): Quaternion = fromMatrix(m, off) { x, y, z, w ->
		Quaternion(w.toFloat(), x.toFloat(), y.toFloat(), z.toFloat()).unit()
	}

	internal fun mat3ToQuatInto(m: DoubleArray, off: Int, out: DoubleArray, dst: Int) {
		fromMatrix(m, off) { x, y, z, w ->
			val inv = 1.0 / sqrt(x * x + y * y + z * z + w * w)
			out[dst] = x * inv
			out[dst + 1] = y * inv
			out[dst + 2] = z * inv
			out[dst + 3] = w * inv
		}
	}

	private inline fun <T> fromMatrix(m: DoubleArray, off: Int, emit: (Double, Double, Double, Double) -> T): T {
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
		return emit(x, y, z, w)
	}

	/** Row Y of the raw rotation, expressed in chip coordinates. */
	@JvmStatic
	fun computeGpcbFromQuat(x: Double, y: Double, z: Double, w: Double, outG3: DoubleArray): Boolean {
		val n2 = x * x + y * y + z * z + w * w
		if (!n2.isFinite() || n2 <= 1e-24) return false
		val scale = 2.0 / n2
		outG3[0] = scale * (x * y + z * w)
		outG3[1] = 1.0 - scale * (x * x + z * z)
		outG3[2] = scale * (y * z - x * w)
		return true
	}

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

	/**
	 * World-frame angular velocity vector (`deg/s`) from normalized quaternion delta
	 * `dq = q_cur * conj(q_prev)` with inputs in `(w, x, y, z)` order.
	 * Matches `log(R_cur * R_prev^T) / dt` in sign and is singularity-free near `pi`.
	 */
	@JvmStatic
	@JvmOverloads
	fun quatDeltaOmegaDps(
		cw: Double,
		cx: Double,
		cy: Double,
		cz: Double,
		pw: Double,
		px: Double,
		py: Double,
		pz: Double,
		dtS: Double,
		out3: DoubleArray,
		outOff: Int = 0,
	) {
		val rw = cw * pw + cx * px + cy * py + cz * pz
		val rx = -cw * px + cx * pw - cy * pz + cz * py
		val ry = -cw * py + cx * pz + cy * pw - cz * px
		val rz = -cw * pz - cx * py + cy * px + cz * pw
		val nSq = rw * rw + rx * rx + ry * ry + rz * rz
		if (!nSq.isFinite() || nSq <= 1e-24) {
			out3[outOff + 0] = 0.0
			out3[outOff + 1] = 0.0
			out3[outOff + 2] = 0.0
			return
		}
		val inv = if (rw < 0.0) -1.0 / sqrt(nSq) else 1.0 / sqrt(nSq)
		val dqw = rw * inv
		val dqx = rx * inv
		val dqy = ry * inv
		val dqz = rz * inv
		val vn = sqrt(dqx * dqx + dqy * dqy + dqz * dqz)
		val scale = (if (vn > 1e-12) 2.0 * atan2(vn, dqw) / vn else 2.0) * IkDefaults.RAD_TO_DEG / max(dtS, 1e-4)
		out3[outOff + 0] = dqx * scale
		out3[outOff + 1] = dqy * scale
		out3[outOff + 2] = dqz * scale
	}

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

	@JvmStatic
	@JvmOverloads
	fun verticalYawRadFromMat3(r9: DoubleArray, off: Int = 0): Double {
		val s = r9[off + 2] - r9[off + 6]
		val c = r9[off + 0] + r9[off + 8]
		if (!s.isFinite() || !c.isFinite() || s * s + c * c < 1e-12) return 0.0
		return atan2(s, c)
	}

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

	/** Zero-allocation 2x2 symmetric scatter dominant-axis SVD writing `[vx, vz, planarity, l1]` to [out4]. */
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

	/** Zero-allocation in-place ascending sort (insertion sort `<= 64`, heapsort `> 64`). */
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

	/** Zero-allocation Huber-IRLS 2D horizontal yaw alignment solving `R_y(theta) * s ~= t`. */
	@JvmStatic
	@JvmOverloads
	fun huber2dYawAlignInto(
		tx: DoubleArray,
		tz: DoubleArray,
		sx: DoubleArray,
		sz: DoubleArray,
		count: Int,
		actIdx: IntArray,
		w: DoubleArray,
		deltaHub: Double = 0.5,
		nIter: Int = 6,
		magThresh: Double = 0.25,
		outInfo2: DoubleArray? = null,
	): Double {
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

	@JvmStatic
	fun isFiniteVec3(v: Vector3): Boolean = v.x.isFinite() && v.y.isFinite() && v.z.isFinite()

	@JvmStatic
	fun isFiniteXYZ(x: Float, y: Float, z: Float): Boolean = x.isFinite() && y.isFinite() && z.isFinite()

	@JvmStatic
	@JvmOverloads
	fun isFiniteNonZeroQuat(q: Quaternion, minNormSq: Double = 1e-24): Boolean {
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
	fun cosTiltRelativeFlat(curR: DoubleArray, offCur: Int, refR: DoubleArray?, offRef: Int): Double = if (refR == null) {
		curR[offCur + 4].coerceIn(-1.0, 1.0)
	} else {
		(curR[offCur + 3] * refR[offRef + 3] + curR[offCur + 4] * refR[offRef + 4] + curR[offCur + 5] * refR[offRef + 5]).coerceIn(-1.0, 1.0)
	}

	/** Zero-allocation symmetric `n x n` cyclic Jacobi eigensolver (`A = V * diag(outEigs) * V^T`). */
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

	/** Zero-allocation closest proper rotation matrix in `SO(3)` (Kabsch/Procrustes via 3x3 Jacobi). */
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
				setIdentityMat3(out9, outOff)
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
			setIdentityMat3(out9, outOff)
			return false
		}

		val v00 = workV9[0]
		val v10 = workV9[3]
		val v20 = workV9[6]
		val v01 = workV9[1]
		val v11 = workV9[4]
		val v21 = workV9[7]
		var v02 = workV9[2]
		var v12 = workV9[5]
		var v22 = workV9[8]

		val detV = v00 * (v11 * v22 - v21 * v12) - v10 * (v01 * v22 - v21 * v02) + v20 * (v01 * v12 - v11 * v02)
		if (detV < 0.0) {
			v02 = -v02
			v12 = -v12
			v22 = -v22
		}

		val s0 = sqrt(max(0.0, workEigs3[0]))
		val s1 = sqrt(max(0.0, workEigs3[1]))
		if (s0 <= 1e-9 || s1 <= 1e-9) {
			setIdentityMat3(out9, outOff)
			return false
		}

		var u00 = (m00 * v00 + m01 * v10 + m02 * v20) / s0
		var u10 = (m10 * v00 + m11 * v10 + m12 * v20) / s0
		var u20 = (m20 * v00 + m21 * v10 + m22 * v20) / s0
		val n0 = sqrt(u00 * u00 + u10 * u10 + u20 * u20)
		if (n0 <= 1e-9) {
			setIdentityMat3(out9, outOff)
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
			setIdentityMat3(out9, outOff)
			return false
		}
		u01 /= n1
		u11 /= n1
		u21 /= n1

		val u02 = u10 * u21 - u20 * u11
		val u12 = u20 * u01 - u00 * u21
		val u22 = u00 * u11 - u10 * u01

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

	@JvmStatic
	fun projectToSo3(m9: DoubleArray): DoubleArray {
		val out9 = DoubleArray(9)
		projectToSo3InPlace(m9, 0, out9, 0, DoubleArray(9), DoubleArray(9), DoubleArray(9), DoubleArray(3))
		return out9
	}

	internal fun choleskyFactorSpdInPlace(
		n: Int,
		a: DoubleArray,
		l: DoubleArray,
		regEps: Double,
		strictSpd: Boolean,
	): Boolean {
		val nn = n * n
		for (idx in 0 until nn) {
			if (!a[idx].isFinite()) {
				l.fill(0.0, 0, nn)
				return false
			}
			l[idx] = 0.0
		}
		for (i in 0 until n) {
			val iOff = i * n
			var diagSum = 0.0
			for (k in 0 until i) {
				val lIk = l[iOff + k]
				diagSum += lIk * lIk
			}
			val d = a[iOff + i] - diagSum
			if (!d.isFinite() || (strictSpd && d <= regEps)) {
				l.fill(0.0, 0, nn)
				return false
			}
			val lIi = if (d > regEps) sqrt(d) else sqrt(regEps)
			if (!lIi.isFinite() || lIi <= 0.0) {
				l.fill(0.0, 0, nn)
				return false
			}
			l[iOff + i] = lIi
			val invL = 1.0 / lIi
			for (j in (i + 1) until n) {
				val jOff = j * n
				var s = 0.0
				for (k in 0 until i) {
					s += l[jOff + k] * l[iOff + k]
				}
				val aJi = 0.5 * (a[jOff + i] + a[iOff + j])
				val lJi = (aJi - s) * invL
				if (!lJi.isFinite()) {
					l.fill(0.0, 0, nn)
					return false
				}
				l[jOff + i] = lJi
			}
		}
		return true
	}

	/** Zero-allocation in-place Cholesky (`A = L L^T`) solver for small dense SPD systems. */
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
		if (!choleskyFactorSpdInPlace(n, aFlat, lFlat, regEps, strictSpd)) {
			xOut.fill(0.0, 0, n)
			return false
		}
		return solveFromCholeskyInPlace(n, lFlat, b, xOut)
	}

	/** Zero-allocation forward/backward solve `L * L^T * x = b` from factored Cholesky [lFlat]. */
	@JvmStatic
	fun solveFromCholeskyInPlace(
		n: Int,
		lFlat: DoubleArray,
		b: DoubleArray,
		xOut: DoubleArray,
	): Boolean {
		if (n <= 0 || lFlat.size < n * n || b.size < n || xOut.size < n) return false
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

	/** Leading 3 x 3 covariance from an n x n Cholesky factor. z holds three columns of the inverse factor. */
	internal fun inverseLeading3FromCholesky(n: Int, l: DoubleArray, aInv: DoubleArray, z: DoubleArray) {
		for (j in 0 until 3) {
			val jBase = j * n
			for (r in 0 until j) z[jBase + r] = 0.0
			z[jBase + j] = 1.0 / l[j * n + j]
			for (r in (j + 1) until n) {
				var s = 0.0
				val rOff = r * n
				for (k in j until r) s -= l[rOff + k] * z[jBase + k]
				z[jBase + r] = s / l[rOff + r]
			}
		}

		for (i in 0 until 3) {
			val iBase = i * n
			for (j in i until 3) {
				val jBase = j * n
				var s = 0.0
				for (r in j until n) s += z[iBase + r] * z[jBase + r]
				aInv[i * 3 + j] = s
				aInv[j * 3 + i] = s
			}
		}
	}

	/** Extracts exact inverse diagonal `diagInv[k] = (A^{-1})_{kk}` from Cholesky factor `L`. */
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
	 * Zero-allocation in-place `n x n` information-form random-walk prediction:
	 * `L_pred = (L_post^{-1} + diag(qDiag))^{-1} = L_post - Y^T Y`,
	 * where `M = I + D L_post D = L_m L_m^T`, `D = diag(sqrt(qDiag))`, and `L_m Y = D L_post`.
	 * Safe even if [outLPred] aliases [lPost]. Returns `false` (and zeroes [outLPred]) on invalid input.
	 */
	@JvmStatic
	fun woodburyInfoPredictInPlace(
		n: Int,
		lPost: DoubleArray,
		qDiag: DoubleArray,
		outLPred: DoubleArray,
		workM: DoubleArray,
		workLm: DoubleArray,
		workY: DoubleArray,
	): Boolean {
		val nn = n * n
		if (n <= 0 ||
			lPost.size < nn ||
			qDiag.size < n ||
			outLPred.size < nn ||
			workM.size < nn ||
			workLm.size < nn ||
			workY.size < nn
		) {
			return false
		}
		var maxL = 0.0
		for (i in 0 until nn) {
			val v = lPost[i]
			if (!v.isFinite()) {
				outLPred.fill(0.0, 0, nn)
				return false
			}
			val av = abs(v)
			if (av > maxL) maxL = av
		}
		for (i in 0 until n) {
			val q = qDiag[i]
			if (!q.isFinite() || q < 0.0) {
				outLPred.fill(0.0, 0, nn)
				return false
			}
			workLm[i] = sqrt(q)
		}
		if (maxL < 1e-12) {
			outLPred.fill(0.0, 0, nn)
			return true
		}
		for (i in 0 until n) {
			val di = workLm[i]
			val iOff = i * n
			for (j in 0 until n) {
				val dj = workLm[j]
				val lij = 0.5 * (lPost[iOff + j] + lPost[j * n + i])
				workY[iOff + j] = di * lij
				workM[iOff + j] = (if (i == j) 1.0 else 0.0) + di * lij * dj
			}
		}
		if (!choleskyFactorSpdInPlace(n, workM, workLm, 1e-12, false)) {
			outLPred.fill(0.0, 0, nn)
			return false
		}
		for (col in 0 until n) {
			for (i in 0 until n) {
				val iOff = i * n
				var s = workY[iOff + col]
				for (k in 0 until i) s -= workLm[iOff + k] * workY[k * n + col]
				val yv = s / workLm[iOff + i]
				if (!yv.isFinite()) {
					outLPred.fill(0.0, 0, nn)
					return false
				}
				workY[iOff + col] = yv
			}
		}
		for (i in 0 until n) {
			val iOff = i * n
			for (j in i until n) {
				var dot = 0.0
				for (k in 0 until n) dot += workY[k * n + i] * workY[k * n + j]
				val v = 0.5 * (lPost[iOff + j] + lPost[j * n + i]) - dot
				if (!v.isFinite()) {
					outLPred.fill(0.0, 0, nn)
					return false
				}
				outLPred[iOff + j] = v
				outLPred[j * n + i] = v
			}
		}
		return true
	}

	/** Zero-allocation FP64 Rodrigues exponential map `SO(3) = exp([wx, wy, wz]_x)`. */
	@JvmStatic
	@JvmOverloads
	fun so3Exp(wx: Double, wy: Double, wz: Double, out9: DoubleArray, outOff: Int = 0) {
		val th2 = wx * wx + wy * wy + wz * wz
		if (!wx.isFinite() || !wy.isFinite() || !wz.isFinite() || !th2.isFinite()) {
			setIdentityMat3(out9, outOff)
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

	/** Zero-allocation FP64 Lie-group logarithm `so(3) = log(R)` via `atan2` with small-angle and near-pi guards. */
	@JvmStatic
	@JvmOverloads
	fun so3Log(r9: DoubleArray, rOff: Int = 0, out3: DoubleArray, outOff: Int = 0) {
		val r0 = r9[rOff + 0]
		val r1 = r9[rOff + 1]
		val r2 = r9[rOff + 2]
		val r3 = r9[rOff + 3]
		val r4 = r9[rOff + 4]
		val r5 = r9[rOff + 5]
		val r6 = r9[rOff + 6]
		val r7 = r9[rOff + 7]
		val r8 = r9[rOff + 8]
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

	@JvmStatic
	@JvmOverloads
	fun mat3MulVec(r: DoubleArray, rOff: Int, vx: Double, vy: Double, vz: Double, out3: DoubleArray, outOff: Int = 0) {
		out3[outOff + 0] = r[rOff + 0] * vx + r[rOff + 1] * vy + r[rOff + 2] * vz
		out3[outOff + 1] = r[rOff + 3] * vx + r[rOff + 4] * vy + r[rOff + 5] * vz
		out3[outOff + 2] = r[rOff + 6] * vx + r[rOff + 7] * vy + r[rOff + 8] * vz
	}

	@JvmStatic
	@JvmOverloads
	fun mat3MulTransVec(r: DoubleArray, rOff: Int, vx: Double, vy: Double, vz: Double, out3: DoubleArray, outOff: Int = 0) {
		out3[outOff + 0] = r[rOff + 0] * vx + r[rOff + 3] * vy + r[rOff + 6] * vz
		out3[outOff + 1] = r[rOff + 1] * vx + r[rOff + 4] * vy + r[rOff + 7] * vz
		out3[outOff + 2] = r[rOff + 2] * vx + r[rOff + 5] * vy + r[rOff + 8] * vz
	}

	@JvmStatic
	fun rotateVec3InPlace(mat9: DoubleArray, matOff: Int, vec: DoubleArray, vecOff: Int) {
		val x = vec[vecOff + 0]
		val y = vec[vecOff + 1]
		val z = vec[vecOff + 2]
		vec[vecOff + 0] = mat9[matOff + 0] * x + mat9[matOff + 1] * y + mat9[matOff + 2] * z
		vec[vecOff + 1] = mat9[matOff + 3] * x + mat9[matOff + 4] * y + mat9[matOff + 5] * z
		vec[vecOff + 2] = mat9[matOff + 6] * x + mat9[matOff + 7] * y + mat9[matOff + 8] * z
	}

	@JvmStatic
	fun mat3TransMulElem(a9: DoubleArray, b9: DoubleArray, r: Int, c: Int): Double = a9[0 * 3 + r] * b9[0 * 3 + c] + a9[1 * 3 + r] * b9[1 * 3 + c] + a9[2 * 3 + r] * b9[2 * 3 + c]

	@JvmStatic
	fun identityMat3(): DoubleArray = doubleArrayOf(
		1.0, 0.0, 0.0,
		0.0, 1.0, 0.0,
		0.0, 0.0, 1.0,
	)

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
	val OCTAHEDRAL_O24_LABELS: Array<String> = arrayOf(
		"", "", "", "", "", "", "", "",
		"", "", "", "", "", "", "", "",
		"", "", "", "", "", "", "", "",
	)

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

package dev.slimevr.tracking.processor.ik

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Local 100 Hz gap filler mirroring Python v4.1 `gap_filler.py`.
 *
 * Clusters short internal gaps (`MAX_GAP_TICKS = 35`, `MAX_CLUSTER_MISSING_TICKS = 50`,
 * `CONTEXT_TICKS = 50`) bounded on both sides by valid samples and fills:
 * - Rotations (sign-unwrapped unit quaternions) via order-2 Whittaker (`lambda = 431.0`)
 * - Optical positions via order-2 Whittaker (`lambda = 431.0`)
 * - IMU linear acceleration via linear interpolation
 *
 * Never extrapolates past stream endpoints or across hard faults.
 * Uses a symmetric pentadiagonal banded Cholesky solver (`O(n)` time, `O(n)` scratch)
 * matching `scipy.sparse.linalg.spsolve(A.tocsc(), rhs)` to floating-point precision.
 */
internal object CalibV34GapFiller {

	const val MAX_GAP_TICKS: Int = 35
	const val MAX_CLUSTER_MISSING_TICKS: Int = 50
	const val CONTEXT_TICKS: Int = 50
	const val WHITTAKER_LAMBDA: Double = 431.0

	private fun collectWindows(missing: BooleanArray, good: BooleanArray): ArrayList<IntArray> {
		val n = good.size
		val clusters = ArrayList<IntArray>()
		var i = 0
		while (i < n) {
			if (!missing[i]) {
				i++
				continue
			}
			val a = i
			while (i < n && missing[i]) i++
			val b = i
			if (a == 0 || b == n || b - a > MAX_GAP_TICKS) continue
			if (!(good[a - 1] && good[b])) continue
			if (clusters.isNotEmpty()) {
				val prev = clusters[clusters.size - 1]
				val prevB = prev[1]
				if (a - prevB <= CONTEXT_TICKS) {
					var allGood = true
					for (k in prevB until a) {
						if (!good[k]) {
							allGood = false
							break
						}
					}
					if (allGood) {
						prev[1] = b
						continue
					}
				}
			}
			clusters.add(intArrayOf(a, b))
		}

		val windows = ArrayList<IntArray>(clusters.size)
		for (c in clusters) {
			val a = c[0]
			val b = c[1]
			var missInCluster = 0
			for (k in a until b) {
				if (!good[k]) missInCluster++
			}
			if (missInCluster > MAX_CLUSTER_MISSING_TICKS) continue
			val lo = max(0, a - CONTEXT_TICKS)
			val hi = min(n, b + CONTEXT_TICKS)
			var winLo = lo
			for (k in a - 1 downTo lo) {
				if (!good[k]) {
					winLo = k + 1
					break
				}
			}
			var winHi = hi
			for (k in b until hi) {
				if (!good[k]) {
					winHi = k
					break
				}
			}
			if (winHi - winLo >= 3) {
				windows.add(intArrayOf(winLo, winHi))
			}
		}
		return windows
	}

	/**
	 * Factor SPD pentadiagonal matrix `A = diag(good) + lambda * D^T D` (`D` = 2nd diff)
	 * into banded lower Cholesky factors `L0`, `L1` (subdiag 1), `L2` (subdiag 2).
	 */
	private fun factorWhittaker(
		good: BooleanArray,
		winLo: Int,
		len: Int,
		l0: DoubleArray,
		l1: DoubleArray,
		l2: DoubleArray,
	): Boolean {
		for (i in 0 until len) {
			var d0 = 0.0
			if (i <= len - 3) d0 += 1.0
			if (i in 1..len - 2) d0 += 4.0
			if (i >= 2) d0 += 1.0
			val a0 = (if (good[winLo + i]) 1.0 else 0.0) + WHITTAKER_LAMBDA * d0

			val prevL1 = if (i >= 1) l1[i - 1] else 0.0
			val prevL2 = if (i >= 2) l2[i - 2] else 0.0
			val diag = a0 - prevL1 * prevL1 - prevL2 * prevL2
			if (!diag.isFinite() || diag <= 1e-18) return false
			val li0 = sqrt(diag)
			l0[i] = li0
			if (i + 1 < len) {
				var d1 = 0.0
				if (i <= len - 3) d1 -= 2.0
				if (i >= 1) d1 -= 2.0
				val a1 = WHITTAKER_LAMBDA * d1
				val sub1 = a1 - (if (i >= 1) l2[i - 1] * l1[i - 1] else 0.0)
				l1[i] = sub1 / li0
			}
			if (i + 2 < len) {
				l2[i] = WHITTAKER_LAMBDA / li0
			}
		}
		return true
	}

	private fun solveWhittakerRhs(
		len: Int,
		l0: DoubleArray,
		l1: DoubleArray,
		l2: DoubleArray,
		rhs: DoubleArray,
		sol: DoubleArray,
	) {
		for (i in 0 until len) {
			var s = rhs[i]
			if (i >= 1) s -= l1[i - 1] * sol[i - 1]
			if (i >= 2) s -= l2[i - 2] * sol[i - 2]
			sol[i] = s / l0[i]
		}
		for (i in len - 1 downTo 0) {
			var s = sol[i]
			if (i + 1 < len) s -= l1[i] * sol[i + 1]
			if (i + 2 < len) s -= l2[i] * sol[i + 2]
			sol[i] = s / l0[i]
		}
	}

	fun fillQuatGapInPlace(
		qx: FloatArray,
		qy: FloatArray,
		qz: FloatArray,
		qw: FloatArray,
		missing: BooleanArray,
	): BooleanArray {
		val n = missing.size
		val estimated = BooleanArray(n)
		var anyMissing = false
		for (i in 0 until n) {
			if (missing[i]) {
				anyMissing = true
				break
			}
		}
		if (!anyMissing) return estimated

		val good = BooleanArray(n)
		for (i in 0 until n) {
			if (missing[i]) continue
			val x = qx[i].toDouble()
			val y = qy[i].toDouble()
			val z = qz[i].toDouble()
			val w = qw[i].toDouble()
			if (x.isFinite() && y.isFinite() && z.isFinite() && w.isFinite()) {
				val n2 = x * x + y * y + z * z + w * w
				good[i] = n2 > 1e-12
			}
		}

		val windows = collectWindows(missing, good)
		if (windows.isEmpty()) return estimated

		var maxLen = 0
		for (w in windows) maxLen = max(maxLen, w[1] - w[0])
		val l0 = DoubleArray(maxLen)
		val l1 = DoubleArray(maxLen)
		val l2 = DoubleArray(maxLen)
		val rhs = DoubleArray(maxLen)
		val solX = DoubleArray(maxLen)
		val solY = DoubleArray(maxLen)
		val solZ = DoubleArray(maxLen)
		val solW = DoubleArray(maxLen)
		val obsIdx = IntArray(maxLen)
		val obsX = DoubleArray(maxLen)
		val obsY = DoubleArray(maxLen)
		val obsZ = DoubleArray(maxLen)
		val obsW = DoubleArray(maxLen)

		for (w in windows) {
			val winLo = w[0]
			val winHi = w[1]
			val len = winHi - winLo
			if (!factorWhittaker(good, winLo, len, l0, l1, l2)) continue

			var nObs = 0
			var pqx = 0.0
			var pqy = 0.0
			var pqz = 0.0
			var pqw = 1.0
			for (k in 0 until len) {
				val g = winLo + k
				if (!good[g]) continue
				var ux = qx[g].toDouble()
				var uy = qy[g].toDouble()
				var uz = qz[g].toDouble()
				var uw = qw[g].toDouble()
				val inv = 1.0 / sqrt(ux * ux + uy * uy + uz * uz + uw * uw)
				ux *= inv
				uy *= inv
				uz *= inv
				uw *= inv
				if (nObs > 0 && ux * pqx + uy * pqy + uz * pqz + uw * pqw < 0.0) {
					ux = -ux
					uy = -uy
					uz = -uz
					uw = -uw
				}
				pqx = ux
				pqy = uy
				pqz = uz
				pqw = uw
				obsIdx[nObs] = k
				obsX[nObs] = ux
				obsY[nObs] = uy
				obsZ[nObs] = uz
				obsW[nObs] = uw
				nObs++
			}
			if (nObs < 2) continue

			solveComponent(len, l0, l1, l2, obsIdx, obsX, nObs, rhs, solX)
			solveComponent(len, l0, l1, l2, obsIdx, obsY, nObs, rhs, solY)
			solveComponent(len, l0, l1, l2, obsIdx, obsZ, nObs, rhs, solZ)
			solveComponent(len, l0, l1, l2, obsIdx, obsW, nObs, rhs, solW)

			for (k in 0 until len) {
				val g = winLo + k
				if (good[g]) continue
				var fx = solX[k]
				var fy = solY[k]
				var fz = solZ[k]
				var fw = solW[k]
				var norm = sqrt(fx * fx + fy * fy + fz * fz + fw * fw)
				if (!norm.isFinite() || norm < 1e-9) {
					var bestJ = 0
					var bestD = abs(obsIdx[0] - k)
					for (j in 1 until nObs) {
						val d = abs(obsIdx[j] - k)
						if (d < bestD) {
							bestD = d
							bestJ = j
						}
					}
					fx = obsX[bestJ]
					fy = obsY[bestJ]
					fz = obsZ[bestJ]
					fw = obsW[bestJ]
					norm = sqrt(fx * fx + fy * fy + fz * fz + fw * fw)
				}
				val inv = 1.0 / norm
				qx[g] = (fx * inv).toFloat()
				qy[g] = (fy * inv).toFloat()
				qz[g] = (fz * inv).toFloat()
				qw[g] = (fw * inv).toFloat()
				estimated[g] = true
			}
		}
		return estimated
	}

	private fun solveComponent(
		len: Int,
		l0: DoubleArray,
		l1: DoubleArray,
		l2: DoubleArray,
		obsIdx: IntArray,
		obsVal: DoubleArray,
		nObs: Int,
		rhs: DoubleArray,
		sol: DoubleArray,
	) {
		for (k in 0 until len) rhs[k] = 0.0
		for (j in 0 until nObs) rhs[obsIdx[j]] = obsVal[j]
		solveWhittakerRhs(len, l0, l1, l2, rhs, sol)
	}

	fun fillVec3GapWhittakerInPlace(
		vx: FloatArray,
		vy: FloatArray,
		vz: FloatArray,
		missing: BooleanArray,
	): BooleanArray {
		val n = missing.size
		val estimated = BooleanArray(n)
		var anyMissing = false
		for (i in 0 until n) {
			if (missing[i]) {
				anyMissing = true
				break
			}
		}
		if (!anyMissing) return estimated

		val good = BooleanArray(n)
		for (i in 0 until n) {
			if (!missing[i]) {
				good[i] = vx[i].isFinite() && vy[i].isFinite() && vz[i].isFinite()
			}
		}

		val windows = collectWindows(missing, good)
		if (windows.isEmpty()) return estimated

		var maxLen = 0
		for (w in windows) maxLen = max(maxLen, w[1] - w[0])
		val l0 = DoubleArray(maxLen)
		val l1 = DoubleArray(maxLen)
		val l2 = DoubleArray(maxLen)
		val rhs = DoubleArray(maxLen)
		val sol = DoubleArray(maxLen)

		for (w in windows) {
			val winLo = w[0]
			val winHi = w[1]
			val len = winHi - winLo
			if (!factorWhittaker(good, winLo, len, l0, l1, l2)) continue

			for (c in 0 until 3) {
				val arr = when (c) {
					0 -> vx
					1 -> vy
					else -> vz
				}
				for (k in 0 until len) {
					val g = winLo + k
					rhs[k] = if (good[g]) arr[g].toDouble() else 0.0
				}
				solveWhittakerRhs(len, l0, l1, l2, rhs, sol)
				for (k in 0 until len) {
					val g = winLo + k
					if (!good[g]) {
						arr[g] = sol[k].toFloat()
					}
				}
			}
			for (k in 0 until len) {
				val g = winLo + k
				if (!good[g]) estimated[g] = true
			}
		}
		return estimated
	}

	fun fillVec3GapLinearInPlace(
		vx: FloatArray,
		vy: FloatArray,
		vz: FloatArray,
		missing: BooleanArray,
	): BooleanArray {
		val n = missing.size
		val estimated = BooleanArray(n)
		var anyMissing = false
		for (i in 0 until n) {
			if (missing[i]) {
				anyMissing = true
				break
			}
		}
		if (!anyMissing) return estimated

		val good = BooleanArray(n)
		for (i in 0 until n) {
			if (!missing[i]) {
				good[i] = vx[i].isFinite() && vy[i].isFinite() && vz[i].isFinite()
			}
		}

		val windows = collectWindows(missing, good)
		if (windows.isEmpty()) return estimated

		for (w in windows) {
			val winLo = w[0]
			val winHi = w[1]
			var prev = -1
			var k = winLo
			while (k < winHi) {
				if (good[k]) {
					prev = k
					k++
					continue
				}
				val gapStart = k
				while (k < winHi && !good[k]) k++
				val gapEnd = k
				if (prev < 0 || gapEnd >= winHi) continue
				val span = (gapEnd - prev).toDouble()
				val x0 = vx[prev].toDouble()
				val y0 = vy[prev].toDouble()
				val z0 = vz[prev].toDouble()
				val dx = vx[gapEnd].toDouble() - x0
				val dy = vy[gapEnd].toDouble() - y0
				val dz = vz[gapEnd].toDouble() - z0
				for (g in gapStart until gapEnd) {
					val alpha = (g - prev).toDouble() / span
					vx[g] = (x0 + alpha * dx).toFloat()
					vy[g] = (y0 + alpha * dy).toFloat()
					vz[g] = (z0 + alpha * dz).toFloat()
					estimated[g] = true
				}
				prev = gapEnd
			}
		}
		return estimated
	}
}

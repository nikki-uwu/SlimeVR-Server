package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.IkMath.wrapRad
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * One instant of the body graph, in radians. A relative measurement is child minus parent.
 * This elimination needs one room anchor and no temporal priors. Keep the final edge
 * weights for temporal estimation, where the leaves are no longer free.
 */
internal class BodyHeading {
	companion object {
		private const val MIN_STRAP_EIG = 3.0
		internal const val LOOP_STRAP_EIG_HI = 1.5
		val edges = intArrayOf(0, 1, 2, 3, 4, 5, IkDefaults.EDGE_HIP_CHEST_DIRECT)
		val parent = intArrayOf(0, 1, 0, 0, 3, 4, -1, -1, 0)
		val child = intArrayOf(1, 2, 3, 4, 5, 6, -1, -1, 2)

		fun ramp(lo: Double, hi: Double, x: Double): Double = if (x.isFinite()) PostureAndStandingState.smoothstep((x - lo) / (hi - lo)) else 0.0

		/** A child cannot have better strap support than the best complete path to its parent. */
		fun strapWeights(strength: DoubleArray, hasWaist: Boolean, out: DoubleArray, torsoSupport: Double = 0.0) {
			val hip = if (hasWaist) max(strength[8], min(strength[0], strength[1])) else strength[8]
			val waist = if (hasWaist) max(strength[1], min(strength[8], strength[0])) else 0.0
			val loop = if (hasWaist && torsoSupport.isFinite() && torsoSupport > 0.0) {
				torsoSupport * ramp(0.0, LOOP_STRAP_EIG_HI, min(strength[8], min(strength[0], strength[1])))
			} else {
				0.0
			}
			out[2] = 1.0
			out[0] = max(strap(hip), loop)
			out[1] = max(strap(waist), loop)
			for (k in 3..6) out[k] = min(out[parent[k - 1]], strap(strength[k - 1]))
		}

		private fun strap(x: Double) = ramp(MIN_STRAP_EIG, BackgroundReferenceEstimator.GREEN_MIN_EIG_BG, x)
	}

	val delta = DoubleArray(9)
	val info = DoubleArray(9)
	val weight = DoubleArray(9)
	val yaw = DoubleArray(7)
	private var connected = 0

	fun solve(chestRad: Double, chestInfo: Double, scale: Double): Int {
		yaw.fill(0.0)
		connected = 0
		if (!chestRad.isFinite() || !(chestInfo > 0.0) || !chestInfo.isFinite()) return 0
		connected = 1 shl 2
		yaw[2] = wrapRad(chestRad)
		for (e in edges) {
			if (!delta[e].isFinite() || !info[e].isFinite() || info[e] <= 0.0 || !weight[e].isFinite() || weight[e] <= 0.0) {
				weight[e] = 0.0
			}
		}

		// Widest-path initialization from chest. Direct wins a tie.
		inherit(8, 2, 0, -1.0)
		inherit(1, 2, 1, -1.0)
		if (weight[0] > 0.0) {
			val direct = if (weight[8] > 0.0) min(info[8], chestInfo) else 0.0
			val waist = if (weight[1] > 0.0) min(info[1], chestInfo) else 0.0
			if (min(waist, info[0]) > direct) inherit(0, 1, 0, -1.0)
			if (min(direct, info[0]) > waist) inherit(0, 0, 1, 1.0)
			if (direct > 0.0 && waist > 0.0) closeLoop(scale)
		}

		// Every free branch can satisfy every connected measurement exactly.
		for (e in 2..5) inherit(e, parent[e], child[e], 1.0)
		for (e in edges) {
			if (connected and (1 shl parent[e]) == 0 || connected and (1 shl child[e]) == 0) weight[e] = 0.0
		}
		return connected
	}

	private fun inherit(edge: Int, from: Int, to: Int, sign: Double) {
		if (weight[edge] <= 0.0 || connected and (1 shl from) == 0) return
		yaw[to] = wrapRad(yaw[from] + sign * delta[edge])
		connected = connected or (1 shl to)
	}

	private fun residual(e: Int) = wrapRad(yaw[child[e]] - yaw[parent[e]] - delta[e])

	private fun inverseWeight(e: Int, residual: Double, scale: Double): Double {
		val z = residual / scale
		return (1.0 + z * z) / weight[e]
	}

	// With the current circular branches fixed, split loop error inversely to
	// the three Cauchy weights. The chord has the opposite sign in the loop.
	private fun closeLoop(scale: Double) {
		for (iteration in 0 until 8) {
			val r0 = residual(0)
			val r1 = residual(1)
			val r8 = residual(8)
			val v0 = inverseWeight(0, r0, scale)
			val v1 = inverseWeight(1, r1, scale)
			val v8 = inverseWeight(8, r8, scale)
			val flow = (r0 + r1 - r8) / (v0 + v1 + v8)
			val hipStep = (r8 + flow * v8).coerceIn(-0.35, 0.35)
			val waistStep = (r1 - flow * v1).coerceIn(-0.35, 0.35)
			yaw[0] = wrapRad(yaw[0] + hipStep)
			yaw[1] = wrapRad(yaw[1] + waistStep)
			if (max(abs(hipStep), abs(waistStep)) < 1e-7) break
		}
		weight[0] = 1.0 / inverseWeight(0, residual(0), scale)
		weight[1] = 1.0 / inverseWeight(1, residual(1), scale)
		weight[8] = 1.0 / inverseWeight(8, residual(8), scale)
	}
}

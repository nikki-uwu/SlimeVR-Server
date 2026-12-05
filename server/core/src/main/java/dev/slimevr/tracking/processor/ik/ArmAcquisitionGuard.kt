package dev.slimevr.tracking.processor.ik

import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Compare holding and turning on the native arm solver's measured hand positions.
 * Both hypotheses integrate over their own plausible elbow-to-grip distance. Only
 * the first unilateral acquisition is eligible. The caller retains publication
 * authority and owns all storage, including the native HMM's reusable scratch.
 */
internal class ArmAcquisitionGuard(private val work: DoubleArray) {
	private var bins = 0
	private var totalWeight = 0.0
	private var firstSlope = 0.0
	private var secondSlope = 0.0

	fun begin() {
		bins = 0
		totalWeight = 0.0
		firstSlope = 0.0
		secondSlope = 0.0
	}

	/** Same selected G3 samples, packed A/B/C, optical hand and chest basis as the native likelihood. */
	fun addBin(
		packed: FloatArray,
		chest: FloatArray,
		neck: FloatArray,
		column1: Int,
		stride: Int,
		indices: IntArray,
		count: Int,
		weight: Double,
		signedHalfWidth: Double,
		shoulderDistance: Double,
		length: Double,
		heldDeg: Double,
	) {
		if (count !in 5..MAX_SAMPLES || !(weight > 0.0)) return
		val meta = META + bins * BIN_STRIDE
		work[meta + COUNT] = count.toDouble()
		work[meta + RAW] = weight
		val held = heldDeg * IkDefaults.DEG_TO_RAD
		val co = cos(held)
		val si = sin(held)
		var sx = 0.0
		var sy = 0.0
		var sz = 0.0
		var norm = 0.0
		var derivative = 0.0
		var derivativeSq = 0.0
		for (i in 0 until count) {
			val q = indices[i] * stride
			work[bins * MAX_SAMPLES + i] = q.toDouble()
			val j = 3 * packed[q + 9].toInt()
			val bx = chest[j].toDouble()
			val by = chest[j + 1].toDouble()
			val bz = chest[j + 2].toDouble()
			val cx = chest[column1 + j].toDouble()
			val cy = chest[column1 + j + 1].toDouble()
			val cz = chest[column1 + j + 2].toDouble()
			val dx = packed[q + 6] - (neck[j] + signedHalfWidth * bx - shoulderDistance * cx)
			val dy = packed[q + 7] - (neck[j + 1] + signedHalfWidth * by - shoulderDistance * cy)
			val dz = packed[q + 8] - (neck[j + 2] + signedHalfWidth * bz - shoulderDistance * cz)
			val x = bx * dx + by * dy + bz * dz
			val y = cx * dx + cy * dy + cz * dz
			val z = (by * cz - bz * cy) * dx + (bz * cx - bx * cz) * dy + (bx * cy - by * cx) * dz
			sx += x
			sy += y
			sz += z
			norm += x * x + y * y + z * z
			val radius = separation(packed, q, length, co, si)
			val slope = length * (packed[q + 1] * si - packed[q + 2] * co) / radius
			derivative += slope
			derivativeSq += slope * slope
		}
		sx /= count
		sy /= count
		sz /= count
		work[meta + X] = sx
		work[meta + Y] = sy
		work[meta + Z] = sz
		work[meta + VAR] = max(0.0, (norm / count - sx * sx - sy * sy - sz * sz) / 3.0)
		totalWeight += weight
		firstSlope += weight * derivative / count
		secondSlope += weight * derivativeSq / count
		bins++
	}

	fun prefersHolding(
		packed: FloatArray,
		length: Double,
		forearm: Double,
		held: Double,
		requested: Double,
		cauchyDelta: Double,
		sigma: Double,
		abort: () -> Boolean,
	): Boolean {
		if (bins < 2 || firstSlope * firstSlope <= 0.5 * totalWeight * max(secondSlope, 1e-18)) return false
		val low = max(0.05, forearm - 0.06)
		var nRadii = 0
		while (nRadii < MAX_RADII && low + nRadii * 0.005 < forearm + 0.1451) nRadii++
		if (nRadii == 0) return false
		for (i in 0 until bins) discountRepeatedPoses(i)
		val deltaSq = cauchyDelta * cauchyDelta
		val temperature = -deltaSq / (2 * sigma * sigma)
		for (a in 0 until ANGLES) {
			val angle = angleDeg(a, held, requested) * IkDefaults.DEG_TO_RAD
			val co = cos(angle)
			val si = sin(angle)
			val row = SCORES + a * MAX_RADII
			for (k in 0 until nRadii) {
				val radius = low + k * 0.005
				val ctrl = (radius - forearm - 0.095) / 0.025
				val hand = (radius - forearm - 0.015) / 0.025
				val prior = -min(0.5 * ctrl * ctrl, 0.5 * hand * hand + 2.5)
				work[row + k] = prior
				if (a < 2) work[BASE + a * MAX_RADII + k] = prior
			}
			for (b in 0 until bins) {
				if (abort()) return false
				val meta = META + b * BIN_STRIDE
				val n = work[meta + COUNT].toInt()
				for (i in 0 until n) {
					work[DIST + i] = separation(packed, work[b * MAX_SAMPLES + i].toInt(), length, co, si)
				}
				for (k in 0 until nRadii) {
					val radius = low + k * 0.005
					var loss = 0.0
					for (i in 0 until n) {
						val error = work[DIST + i] - radius
						loss += ln1p(error * error / deltaSq)
					}
					val ll = temperature * loss / n
					work[row + k] += work[meta + WEIGHT] * ll
					if (a < 2) work[BASE + a * MAX_RADII + k] += work[meta + RAW] * ll
				}
			}
			if (a == 1 && (turnFitsBetter(SCORES, nRadii) || turnFitsBetter(BASE, nRadii))) return false
		}
		return hasOpposingRadiusMass(nRadii, IkMath.wrapDeg(requested - held))
	}

	private fun discountRepeatedPoses(bin: Int) {
		val p = META + bin * BIN_STRIDE
		var repeated = 0.0
		for (j in 0 until bins) {
			if (j == bin) continue
			val o = META + j * BIN_STRIDE
			val x = work[p + X] - work[o + X]
			val y = work[p + Y] - work[o + Y]
			val z = work[p + Z] - work[o + Z]
			val variance = 0.01 + work[p + VAR] + work[o + VAR]
			val scale = 0.01 / variance
			repeated += work[o + RAW] * scale * sqrt(scale) * exp(-0.5 * (x * x + y * y + z * z) / variance)
		}
		work[p + WEIGHT] = work[p + RAW] / max(1.0, work[p + RAW] + 0.5 * repeated)
	}

	private fun turnFitsBetter(table: Int, n: Int): Boolean = logSumExp(table + MAX_RADII, 1, n) > logSumExp(table, 1, n)

	private fun logSumExp(start: Int, stride: Int, count: Int): Double {
		var peak = Double.NEGATIVE_INFINITY
		for (i in 0 until count) peak = max(peak, work[start + i * stride])
		var sum = 0.0
		for (i in 0 until count) sum += exp(work[start + i * stride] - peak)
		return peak + ln(sum)
	}

	private fun hasOpposingRadiusMass(n: Int, move: Double): Boolean {
		for (k in 0 until n) {
			val start = SCORES + 2 * MAX_RADII + k
			var best = 0
			for (i in 1 until ANGLES - 2) {
				if (work[start + i * MAX_RADII] > work[start + best * MAX_RADII]) best = i
			}
			work[MODES + k] = -60.0 + 2 * best
			work[MASS + k] = logSumExp(start, MAX_RADII, ANGLES - 2)
		}
		val normalizer = logSumExp(MASS, 1, n)
		var opposing = 0.0
		for (k in 0 until n) {
			if (work[MODES + k] * move <= 0.0) opposing += exp(work[MASS + k] - normalizer)
		}
		return opposing >= 0.05
	}

	companion object {
		private const val MAX_SAMPLES = 128
		private const val MAX_RADII = 42
		private const val ANGLES = 63
		private const val BIN_STRIDE = 7
		private const val COUNT = 0
		private const val RAW = 1
		private const val WEIGHT = 2
		private const val X = 3
		private const val Y = 4
		private const val Z = 5
		private const val VAR = 6

		// Reuse the completed HMM's likelihood/forward workspace below its bin metadata.
		private const val META = BackgroundReferenceEstimator.ARM_HMM_MAX_BINS * MAX_SAMPLES
		private const val DIST = META + BackgroundReferenceEstimator.ARM_HMM_MAX_BINS * BIN_STRIDE
		private const val SCORES = DIST + MAX_SAMPLES
		private const val BASE = SCORES + ANGLES * MAX_RADII
		private const val MODES = BASE + 2 * MAX_RADII
		private const val MASS = MODES + MAX_RADII
		internal const val SCRATCH_DOUBLES = MASS + MAX_RADII

		fun isUnresolved(held: Double, target: Double, sigma: Double): Boolean = abs(IkMath.wrapDeg(target - held)) <= 1.6448536269514722 * sigma

		private fun angleDeg(index: Int, held: Double, requested: Double): Double = when (index) {
			0 -> held
			1 -> requested
			else -> held - 60.0 + 2 * (index - 2)
		}

		private fun separation(packed: FloatArray, offset: Int, length: Double, co: Double, si: Double): Double = sqrt(max(1e-12, packed[offset + 3] - 2 * length * (packed[offset + 1] * co + packed[offset + 2] * si)))
	}
}

package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.IkDefaults.DEG_TO_RAD
import dev.slimevr.tracking.processor.ik.IkMath.sq
import dev.slimevr.tracking.processor.ik.IkMath.wrapRad
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

private const val SAMPLES = 120
private const val RADII_FINE = 42

/** For a statistically unresolved first turn, integrate over plausible *shared* grip
 * lengths under both hypotheses. Also check the signs of the opposing elbow modes. */
internal class ArmAcquisitionGuard(private val arm: BackgroundArms) {
	private val index get() = arm.selected
	private val sample get() = arm.w.posture
	private val count = IntArray(BINS)
	private val raw = DoubleArray(BINS)
	private val weight = DoubleArray(BINS)
	private val mean = DoubleArray(BINS * 3)
	private val variance = DoubleArray(BINS)
	private val xyz = DoubleArray(3)
	private val length = DoubleArray(SAMPLES)
	private val scores get() = arm.w.filter.c
	private val original = DoubleArray(2 * RADII_FINE)
	private val mass = DoubleArray(RADII_FINE)
	private var n = 0

	// Borrowed views (sample in w.posture, scores in w.filter.c) are counted at their owners.
	val payloadBytes
		get() = count.payloadBytes +
			raw.payloadBytes +
			weight.payloadBytes +
			mean.payloadBytes +
			variance.payloadBytes +
			xyz.payloadBytes +
			length.payloadBytes +
			original.payloadBytes +
			mass.payloadBytes

	fun hold(bins: Array<ArmBin>, size: Int, held: Double, requested: Double, sigma: Double): Boolean {
		val delta = wrapRad(requested - held)
		if (abs(delta) > 1.6448536269514722 * DEG_TO_RAD * sigma) return false
		if (!ambiguous(bins, size, held)) return false
		arm.w.filter.invalidateCoefficients()
		for (i in 0 until n) discount(i)
		for (i in 0..62) {
			val angle = when (i) {
				0 -> held
				1 -> requested
				else -> held + (i - 32) * ANGLE_STEP
			}
			evaluate(i, angle)
			if (i == 1 && (better(scores, ARM_GUARD_SCORES_OFFSET) || better(original, 0))) return false
		}
		var opposing = 0.0
		for (j in 0 until RADII_FINE) {
			val first = ARM_GUARD_SCORES_OFFSET + 2 * RADII_FINE + j
			var best = 0
			for (i in 1..60) if (scores[first + i * RADII_FINE] > scores[first + best * RADII_FINE]) best = i
			mass[j] = logTotal(scores, first, RADII_FINE, 61)
			if ((best - 30) * delta <= 0.0) opposing += exp(mass[j])
		}
		return opposing >= 0.05 * exp(logTotal(mass, 0, 1, RADII_FINE))
	}

	private fun ambiguous(bins: Array<ArmBin>, size: Int, held: Double): Boolean {
		val c = cos(held)
		val s = sin(held)
		n = 0
		var slopes = 0.0
		var squares = 0.0
		var total = 0.0
		for (m in 0 until size) {
			val bin = bins[m]
			if (bin.span != arm.w.spans - 1 || bin.weight <= 0.0) continue
			val passed = arm.select(bin, index)
			if (passed < 5) continue
			val step = max(1, passed / 60)
			count[n] = (passed + step - 1) / step
			raw[n] = bin.weight
			total += bin.weight
			mean.fill(0.0, n * 3, n * 3 + 3)
			var norm = 0.0
			for (i in 0 until count[n]) {
				val j = index[i * step]
				sample[ARM_GUARD_SAMPLE_OFFSET + n * SAMPLES + i] = j.toShort()
				arm.relativePose(j, xyz)
				for (d in 0..2) {
					mean[n * 3 + d] += xyz[d] / count[n]
					norm += sq(xyz[d]) / count[n]
				}
				val slope = arm.slope(j, c, s, arm.separation(j, c, s))
				slopes += raw[n] * slope / count[n]
				squares += raw[n] * slope * slope / count[n]
			}
			for (d in 0..2) norm -= sq(mean[n * 3 + d])
			variance[n] = max(0.0, norm / 3.0)
			n++
		}
		return n >= 2 && slopes * slopes > 0.5 * total * max(squares, 1e-18)
	}

	private fun discount(i: Int) {
		var repeats = 0.0
		for (j in 0 until n) {
			if (j == i) continue
			var distance = 0.0
			for (k in 0..2) distance += sq(mean[3 * i + k] - mean[3 * j + k])
			val noise = 0.01 + variance[i] + variance[j]
			val scale = 0.01 / noise
			repeats += raw[j] * scale * sqrt(scale) * exp(-0.5 * distance / noise)
		}
		weight[i] = raw[i] / max(1.0, raw[i] + 0.5 * repeats)
	}

	private fun evaluate(row: Int, angle: Double) {
		val base = row * RADII_FINE
		val scoreBase = ARM_GUARD_SCORES_OFFSET + base
		val c = cos(angle)
		val s = sin(angle)
		for (j in 0 until RADII_FINE) {
			val prior = -arm.gripPrior(arm.low + j * 0.005, false)
			scores[scoreBase + j] = prior
			if (row < 2) original[base + j] = prior
		}
		for (i in 0 until n) {
			arm.w.check()
			val sampleBase = ARM_GUARD_SAMPLE_OFFSET + i * SAMPLES
			for (k in 0 until count[i]) length[k] = arm.separation(sample[sampleBase + k].toInt(), c, s)
			for (j in 0 until RADII_FINE) {
				val radius = arm.low + j * 0.005
				var cost = 0.0
				for (k in 0 until count[i]) cost += ln1p(sq((length[k] - radius) / GRIP_SCALE))
				val loss = 0.5 * sq(GRIP_SCALE / ARM_NOISE) * cost / count[i]
				scores[scoreBase + j] -= weight[i] * loss
				if (row < 2) original[base + j] -= raw[i] * loss
			}
		}
	}

	private fun better(a: DoubleArray, offset: Int) = logTotal(a, offset + RADII_FINE, 1, RADII_FINE) > logTotal(a, offset, 1, RADII_FINE)

	private fun logTotal(a: DoubleArray, from: Int, stride: Int, count: Int): Double {
		var peak = Double.NEGATIVE_INFINITY
		for (i in 0 until count) peak = max(peak, a[from + i * stride])
		var sum = 0.0
		for (i in 0 until count) sum += exp(a[from + i * stride] - peak)
		return peak + ln(sum)
	}
}

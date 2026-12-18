package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.IkDefaults.DEG_TO_RAD
import dev.slimevr.tracking.processor.ik.IkDefaults.RAD_TO_DEG
import dev.slimevr.tracking.processor.ik.IkMath.sq
import dev.slimevr.tracking.processor.ik.IkMath.wrapRad
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

internal const val CELLS = 180
internal const val BINS = 48
internal const val RADII = 21
internal const val ANGLE_STEP = 2.0 * DEG_TO_RAD
internal val armCos = DoubleArray(CELLS) { cos(it * ANGLE_STEP - PI) }
internal val armSin = DoubleArray(CELLS) { sin(it * ANGLE_STEP - PI) }

internal class ArmDistribution {
	val mass = DoubleArray(CELLS)
	var gauge = -1
	var time = 0.0

	fun copyFrom(src: ArmDistribution) {
		src.mass.copyInto(mass)
		gauge = src.gauge
		time = src.time
	}

	fun same(other: ArmDistribution) = gauge == other.gauge && (gauge < 0 || (time == other.time && mass.contentEquals(other.mass)))
}

internal class ArmPrior {
	val distance = ArmDistribution()
	val combined = ArmDistribution()
	val gripLoss = DoubleArray(RADII)
	var weight = 0.0
	var radius = 0.0
	var twist = Double.NaN
	var calibrationTime = Double.NEGATIVE_INFINITY
	var support = 0.0
	var lastEvidence = Double.NEGATIVE_INFINITY
	var lyingEvidence = Double.NEGATIVE_INFINITY
	var retiredSeq = 0L
	var gauge = -1
	var v2GripX = 0.0
	var v2GripY = 0.0
	var v2GripZ = 0.0
	var v2GripDist = 0.0
	var v2GripCount = 0
	var v2LastGripT = Double.NEGATIVE_INFINITY
	var v2KfPsiDeg = 0.0
	var v2KfVarDeg2 = Double.POSITIVE_INFINITY
	var v2KfLastT = Double.NEGATIVE_INFINITY
	var v2KfGauge = -1
	var v2KfChestIndependent = false
	var v2HingeRad = Double.NaN
	var v2HingeCos = 0.0
	var v2HingeSin = 0.0
	var v2HingeCount = 0
	var v2InwNeutralDeg = 28.0
	var v2InwSum = 0.0
	var v2InwCount = 0

	val payloadBytes get() = distance.mass.payloadBytes + combined.mass.payloadBytes + gripLoss.payloadBytes

	fun clear() {
		distance.gauge = -1
		combined.gauge = -1
		gripLoss.fill(0.0)
		weight = 0.0
		radius = 0.0
		twist = Double.NaN
		calibrationTime = Double.NEGATIVE_INFINITY
		support = 0.0
		lastEvidence = Double.NEGATIVE_INFINITY
		lyingEvidence = Double.NEGATIVE_INFINITY
		gauge = -1
		v2GripX = 0.0
		v2GripY = 0.0
		v2GripZ = 0.0
		v2GripDist = 0.0
		v2GripCount = 0
		v2LastGripT = Double.NEGATIVE_INFINITY
		v2KfPsiDeg = 0.0
		v2KfVarDeg2 = Double.POSITIVE_INFINITY
		v2KfLastT = Double.NEGATIVE_INFINITY
		v2KfGauge = -1
		v2KfChestIndependent = false
		v2HingeRad = Double.NaN
		v2HingeCos = 0.0
		v2HingeSin = 0.0
		v2HingeCount = 0
		v2InwNeutralDeg = 28.0
		v2InwSum = 0.0
		v2InwCount = 0
	}

	fun copyFrom(src: ArmPrior) {
		distance.copyFrom(src.distance)
		combined.copyFrom(src.combined)
		src.gripLoss.copyInto(gripLoss)
		weight = src.weight
		radius = src.radius
		twist = src.twist
		calibrationTime = src.calibrationTime
		support = src.support
		lastEvidence = src.lastEvidence
		lyingEvidence = src.lyingEvidence
		retiredSeq = src.retiredSeq
		gauge = src.gauge
		v2GripX = src.v2GripX
		v2GripY = src.v2GripY
		v2GripZ = src.v2GripZ
		v2GripDist = src.v2GripDist
		v2GripCount = src.v2GripCount
		v2LastGripT = src.v2LastGripT
		v2KfPsiDeg = src.v2KfPsiDeg
		v2KfVarDeg2 = src.v2KfVarDeg2
		v2KfLastT = src.v2KfLastT
		v2KfGauge = src.v2KfGauge
		v2KfChestIndependent = src.v2KfChestIndependent
		v2HingeRad = src.v2HingeRad
		v2HingeCos = src.v2HingeCos
		v2HingeSin = src.v2HingeSin
		v2HingeCount = src.v2HingeCount
		v2InwNeutralDeg = src.v2InwNeutralDeg
		v2InwSum = src.v2InwSum
		v2InwCount = src.v2InwCount
	}
}

internal class ArmBin {
	var span = 0
	var time = 0.0
	var stop = 0.0
	var lo = 0
	var hi = 0
	var spread = 0.0
	var radius = 0.0
	var rangeWeight = 0.0
	var planeWeight = 0.0
	var swap = false
	var median = 0.0
	var mad = 0.0
	var error = Double.NaN
	var alternative = false
	var yaw = 0.0
	var sigma = 90.0
	var local = 0.0
	var margin = 0.0
	var source = Double.NEGATIVE_INFINITY
	val weight get() = rangeWeight + planeWeight

	fun reset(d: Double) {
		radius = d
		rangeWeight = 0.0
		planeWeight = 0.0
		swap = false
		error = Double.NaN
		alternative = false
		source = Double.NEGATIVE_INFINITY
	}

	fun standard() = local >= 0.85 && sigma <= 10.0 && margin >= 3.0
}

/**
 * Circular forward/backward inference. Keep both sphere-intersection roots. Only reduce
 * to a local mean after smoothing. Emissions are log scores, messages are normalized
 * probabilities (each ordinary prediction has a strictly positive uniform component).
 */
internal class ArmHeading(private val w: BgWindow) {
	// One contiguous row per bin. Neither body inference nor filtering runs while these scores are live.
	val scores = w.signal
	private val forward get() = w.filter.c
	private val kernel = DoubleArray(CELLS)
	private val slip = DoubleArray(CELLS)
	private val beta = DoubleArray(CELLS)
	private val observation = DoubleArray(CELLS)
	private val reset = DoubleArray(CELLS) { exp(-0.5 * sq((it - 90) * 2.0 / 35.0)) }

	val payloadBytes
		get() = kernel.payloadBytes +
			slip.payloadBytes +
			beta.payloadBytes +
			observation.payloadBytes +
			reset.payloadBytes

	fun infer(bins: Array<ArmBin>, size: Int, side: Int, prior: ArmDistribution?, outgoing: ArmDistribution) {
		w.filter.invalidateCoefficients()
		val fwd = forward
		val initial = w.span[bins[0].span]
		var exiting = -1
		for (m in 0 until size) {
			w.check()
			val x = bins[m]
			val outOff = ARM_FORWARD_OFFSET + m * CELLS
			if (m == 0) {
				when {
					prior != null -> {
						val dt = x.time - prior.time
						if (dt <= 0.1) prior.mass.copyInto(fwd, outOff, 0, CELLS) else predict(prior.mass, 0, fwd, outOff, dt)
					}

					initial.anchor -> reset.copyInto(fwd, outOff, 0, CELLS)

					else -> fwd.fill(1.0 / CELLS, outOff, outOff + CELLS)
				}
			} else {
				val prev = bins[m - 1]
				val boundary = if (prev.span == x.span) null else w.span[x.span]
				predict(fwd, ARM_FORWARD_OFFSET + (m - 1) * CELLS, fwd, outOff, x.time - prev.time, boundary, side)
				if (boundary != null) for (k in 0 until CELLS) fwd[outOff + k] *= reset[k]
			}
			for (k in 0 until CELLS) fwd[outOff + k] *= exp(scores[m * CELLS + k])
			normalize(fwd, outOff)
			if (x.stop <= w.exit && x.source < w.exit) exiting = m
		}
		if (exiting >= 0) {
			val x = bins[exiting]
			val exOff = ARM_FORWARD_OFFSET + exiting * CELLS
			fwd.copyInto(outgoing.mass, 0, exOff, exOff + CELLS)
			outgoing.time = x.time
			outgoing.gauge = w.span[x.span].gauge
			if (exiting + 1 < size && bins[exiting + 1].span != x.span) {
				val after = w.span[bins[exiting + 1].span]
				if (after.start <= w.exit) {
					predict(fwd, exOff, outgoing.mass, 0, after.start - x.time, after, side)
					for (k in 0 until CELLS) outgoing.mass[k] *= reset[k]
					normalize(outgoing.mass, 0)
					outgoing.time = after.start
					outgoing.gauge = after.gauge
				}
			}
		}

		beta.fill(1.0)
		for (m in size - 1 downTo 0) {
			w.check()
			val x = bins[m]
			summarize(x, fwd, ARM_FORWARD_OFFSET + m * CELLS)
			if (m == 0) break
			val prev = bins[m - 1]
			val boundary = if (x.span == prev.span) null else w.span[x.span]
			for (k in 0 until CELLS) {
				val anchor = if (boundary != null) reset[k] else 1.0
				observation[k] = beta[k] * exp(scores[m * CELLS + k]) * anchor
			}
			normalize(observation, 0)
			predict(observation, 0, beta, 0, x.time - prev.time, boundary, side, reverse = true)
		}
	}

	private fun summarize(bin: ArmBin, alpha: DoubleArray, alphaOff: Int) {
		var peak = 0
		for (k in 0 until CELLS) {
			observation[k] = alpha[alphaOff + k] * beta[k]
			if (observation[k] > observation[peak]) peak = k
		}
		normalize(observation, 0)
		var total = 0.0
		var c = 0.0
		var s = 0.0
		var far = 0.0
		for (k in 0 until CELLS) {
			val d = abs(k - peak)
			val distance = min(d, CELLS - d)
			val mass = observation[k]
			if (distance <= 15) {
				total += mass
				c += mass * armCos[k]
				s += mass * armSin[k]
			} else if (distance > 22) {
				far = max(far, mass)
			}
		}
		val norm = sqrt(s * s + c * c)
		bin.local = total
		bin.yaw = if (total > 0.10 && norm > 1e-12) atan2(s, c) else peak * ANGLE_STEP - PI
		bin.sigma = (sqrt(-2.0 * ln((norm / total).coerceIn(1e-12, 1.0))) * RAD_TO_DEG).coerceIn(2.5, 45.0)
		bin.margin = ln(observation[peak] / max(1e-300, far))
	}

	private fun predict(
		src: DoubleArray,
		srcOff: Int,
		dst: DoubleArray,
		dstOff: Int,
		elapsed: Double,
		boundary: Span? = null,
		side: Int = 0,
		reverse: Boolean = false,
	) {
		val variance = 0.30 * 0.30 * elapsed.coerceIn(0.1, 3600.0)
		val sigma = sqrt(variance + if (boundary != null) 0.25 else 0.0) * DEG_TO_RAD
		if (boundary == null && sigma <= 2.5 * DEG_TO_RAD) {
			val sd = max(sigma, ANGLE_STEP / 4.0)
			var sum = 0.0
			for (i in -3..3) {
				kernel[i + 3] = exp(-0.5 * sq(i * ANGLE_STEP / sd))
				sum += kernel[i + 3]
			}
			for (k in 0 until CELLS) {
				var value = 0.0
				for (i in -3..3) value += kernel[i + 3] * src[srcOff + (k - i + CELLS) % CELLS]
				dst[dstOff + k] = 0.9999 * value / sum + 0.0001 / CELLS
			}
			return
		}
		val change = boundary?.shift?.get(7 + side) ?: 0.0
		val shift = if (reverse) change else -change
		wrapped(kernel, sigma, shift)
		if (boundary != null) {
			wrapped(slip, 45 * DEG_TO_RAD, shift)
			for (k in 0 until CELLS) kernel[k] = 0.995 * kernel[k] + 0.005 * slip[k]
		}
		for (k in 0 until CELLS) {
			if (k and 15 == 0) w.check()
			var sum = 0.0
			for (j in 0 until CELLS) sum += src[srcOff + j] * kernel[(k - j + CELLS) % CELLS]
			dst[dstOff + k] = sum
		}
	}

	private fun wrapped(out: DoubleArray, sigma: Double, shift: Double) {
		val scale = -0.5 / sq(max(ANGLE_STEP / 4.0, sigma))
		for (k in 0 until CELLS) {
			val d = wrapRad(k * ANGLE_STEP - shift)
			out[k] = exp(scale * sq(d)) + exp(scale * sq(d + 2.0 * PI)) + exp(scale * sq(d - 2.0 * PI))
		}
		normalize(out, 0)
	}

	private fun normalize(distribution: DoubleArray, off: Int) {
		var sum = 0.0
		for (k in 0 until CELLS) sum += distribution[off + k]
		if (!(sum > 0.0) || !sum.isFinite()) throw BgCancelled
		for (k in 0 until CELLS) distribution[off + k] /= sum
	}
}

package dev.slimevr.tracking.processor.ik

import io.github.axisangles.ktmath.Quaternion
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin

/**
 * Select a quiet second at the start of Auto-Mount. The capture itself holds that
 * second until lock. Hand movement must not disqualify an otherwise quiet body.
 */
internal class StandLock {
	private var quiet = -1
	private var candidateStart = -1
	private var candidateEnd = -1
	private var candidateRate = Double.POSITIVE_INFINITY
	private var candidateY = 0.0
	private var high = Double.NEGATIVE_INFINITY
	private var first = 0
	private var sumSpeed = 0.0
	private var sumVertical = 0.0
	private var sumY = 0.0
	private val speed = DoubleArray(IkCaptureBuffer.DEFAULT_MAX_FRAMES)
	private val vertical = DoubleArray(IkCaptureBuffer.DEFAULT_MAX_FRAMES)

	fun observe(b: IkCaptureBuffer, expectedHeight: Double): UnifiedCalibrationSolver.StandAnchorInput? {
		val i = b.count - 1
		val t = b.t
		val now = t[i]
		val y = b.hPos[3 * i + 1].toDouble()
		high = max(high, y)
		// 200 ms displacement suppresses single-packet rotation jitter.
		var j = i
		while (j > 0 && now - t[j] < 0.20 - 1e-4) j--
		val mask = b.valid[j] and b.valid[i]
		val dt = now - t[j]
		val supported = dt >= 0.15 && mask != 0
		val body = if (supported) b.bodyRate(j, i, if (mask and 127 == 0) 9 else 7) else 0.0
		val head = if (supported) b.headRate(j, i) else 0.0
		vertical[i] = if (supported) abs(y - b.hPos[3 * j + 1]) / dt else 0.0
		speed[i] = max(body, head)

		if (supported && body < 3.5 && head < 6.0 && vertical[i] < 0.12) {
			if (quiet < 0 || abs(y - b.hPos[quiet * 3 + 1]) >= 0.06) quiet = i
			if (now - t[quiet] >= 1.0 - 1e-6) return lock(b, quiet, i)
		} else {
			quiet = -1
		}

		// After six seconds of fidgeting, use the quietest upright second.
		sumSpeed += speed[i]
		sumVertical += vertical[i]
		sumY += y
		while (first < i && now - t[first + 1] >= 1.0 - 1e-6) {
			sumSpeed -= speed[first]
			sumVertical -= vertical[first]
			sumY -= b.hPos[first * 3 + 1]
			first++
		}
		val n = i - first + 1
		val minY = high - 0.15 * expectedHeight
		if (candidateY < minY || (candidateStart >= 0 && now - t[candidateStart] > 6.05)) {
			candidateRate = Double.POSITIVE_INFINITY
		}
		if (supported && now - t[first] >= 0.95 && sumVertical / n < 0.12 && sumY / n >= minY && sumSpeed / n < candidateRate) {
			candidateStart = first
			candidateEnd = i
			candidateY = sumY / n
			candidateRate = sumSpeed / n
		}
		if (now - t[0] >= 6.0 && candidateRate < 12.0) return lock(b, candidateStart, candidateEnd)
		return null
	}

	private fun lock(b: IkCaptureBuffer, from: Int, through: Int): UnifiedCalibrationSolver.StandAnchorInput {
		var sine = 0.0
		var cosine = 0.0
		var y = 0.0
		for (i in from..through) {
			val o = i * 4
			val r = b.hRot
			val yaw = IkMath.hmdYawRad(r[o].toDouble(), r[o + 1].toDouble(), r[o + 2].toDouble(), r[o + 3].toDouble())
			sine += sin(yaw)
			cosine += cos(yaw)
			y += b.hPos[i * 3 + 1]
		}
		val tmp = DoubleArray(9)
		val mean = Array(b.slots) { k ->
			val sum = DoubleArray(9)
			var n = 0
			for (i in from..through) {
				if (b.valid[i] and (1 shl k) == 0) continue
				val o = (i * b.slots + k) * 4
				val r = b.q
				IkMath.quatToMat3(r[o].toDouble(), r[o + 1].toDouble(), r[o + 2].toDouble(), r[o + 3].toDouble(), tmp, 0)
				for (j in 0..8) sum[j] += tmp[j]
				n++
			}
			// A missing reference must not impersonate a measured identity.
			if (n > 0) IkMath.mat3ToQuat(IkMath.projectToSo3(sum)) else Quaternion(0f, 0f, 0f, 0f)
		}
		b.discardBefore(through + 1)
		return UnifiedCalibrationSolver.StandAnchorInput(false, mean, atan2(sine, cosine), y / (through - from + 1))
	}
}

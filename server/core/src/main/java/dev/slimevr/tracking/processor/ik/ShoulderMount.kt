package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.IkDefaults.DEG_TO_RAD
import dev.slimevr.tracking.processor.ik.IkDefaults.RAD_TO_DEG
import dev.slimevr.tracking.processor.ik.IkMath.sq
import dev.slimevr.tracking.processor.ik.IkMath.wrapRad
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Only the shoulder needs a historical mounting angle. A full forward bend supplies
 * its plane directly. In steady gait use the common swing plane of both thighs.
 * Head yaw screens out lateral steps and independent turns, never sets chest yaw.
 *
 * The body fit is finished. Reuse its two scratch arrays before filtering arms.
 */
internal class ShoulderMount(private val w: BgWindow) {
	private val x get() = w.a
	private val sample get() = w.b
	private val filter get() = w.filter
	private val matrix = DoubleArray(9)
	private val before = DoubleArray(9)
	private val axis = DoubleArray(4)
	val payloadBytes get() = matrix.payloadBytes + before.payloadBytes + axis.payloadBytes
	private var flex = 0
	private var gait = 0
	private var mean = 0.0
	private var weight = 0.0
	private val full get() = if (w.result.topologyMode6T) 125 else 127

	fun estimate(): Double {
		if (w.idle) return if (w.next.shoulderMount.isFinite()) w.next.shoulderMount else w.chestMount
		flex = 0
		gait = 0
		for (s in 0 until w.spans) {
			val p = w.span[s]
			if (p.g1 == p.g0 || p.stop <= w.next.shoulderSince) continue
			energy(p)
			filter.runs(p, HMD or 5) {
				if (filter.end - filter.first >= 25) trajectory(p)
			}
		}
		// 5 Hz observations. Require at least 0.6 s bending or 2 s walking.
		if (flex < 3) flex = 0
		if (gait < 10) gait = 0
		// Losing the last bend from the window does not move the shoulder.
		// A retained fit supplies geometry only, never a new observation.
		if (flex + gait == 0) {
			if (!w.next.shoulderMount.isFinite()) return w.chestMount
			w.result.mountObserved = false
			return w.next.shoulderMount
		}
		mean = 0.0
		for (pass in 0..12) {
			w.check()
			var sum = 0.0
			weight = 0.0
			for (i in 0 until flex + gait) {
				val j = if (i < flex) i else 1600 + i - flex
				val delta = x[4 * MAX_FRAMES + j] - mean
				val sigma = x[5 * MAX_FRAMES + j]
				val q = 1.0 / (sigma * sigma)
				val gain = if (pass == 0) q else q / (1.0 + sq(delta / (6 * DEG_TO_RAD)))
				sum += gain * delta
				weight += gain
			}
			mean += sum / weight
		}
		w.next.shoulderMount = mean.coerceIn(-30 * DEG_TO_RAD, 30 * DEG_TO_RAD)
		w.result.mountObserved = true
		return w.next.shoulderMount
	}

	private fun yaw(i: Int, k: Int): Double {
		w.matrix(i, k, matrix)
		return if (k == 9) IkMath.hmdYawRadFromMat3(matrix) else IkMath.verticalYawRadFromMat3(matrix)
	}

	private fun axisYaw(p: Span, i: Int, k: Int) = wrapRad(atan2(-w.element(i, k, 1), -w.element(i, k, 7)) + w.body.yawAt(p, w.time(i), k))

	private fun rate(i: Int, k: Int): Double {
		w.matrix(i - 1, k, before)
		w.matrix(i, k, matrix)
		return IkMath.angSpeedDegFlat(before, 0, matrix, 0, w.time(i) - w.time(i - 1))
	}

	// Heel strikes must not cut a walk into short fragments. Test the envelope
	// of chest acceleration, separately from the vertical impact veto.
	private fun energy(p: Span) {
		val horiz = MAX_FRAMES
		val vertical = 2 * MAX_FRAMES
		sample.fill(0f, horiz + p.lo, horiz + p.hi)
		filter.runs(p, 4 or (4 shl ACC)) {
			for (k in 0..2) {
				filter.load { w.ring.accel[2][3 * w.slot(it) + k].toDouble() }
				filter.svf()
				filter.emit { i, value ->
					if (k == 1) sample[vertical + i] = abs(value).toFloat() else sample[horiz + i] += sq(value).toFloat()
				}
			}
			var envelope = 0.0
			for (i in filter.first until filter.end) {
				if (i and 255 == 0) w.check()
				val power = sqrt(sample[horiz + i].toDouble())
				val memory = if (i == filter.first) 0.0 else exp((w.time(i - 1) - w.time(i)) / 0.35)
				envelope = power + memory * (envelope - power)
				sample[horiz + i] = envelope.toFloat()
			}
			for (i in filter.end - 2 downTo filter.first) {
				if (i and 255 == 0) w.check()
				val power = sample[horiz + i]
				envelope = power + exp((w.time(i) - w.time(i + 1)) / 0.35) * (envelope - power)
				sample[horiz + i] = envelope.toFloat()
			}
		}
	}

	private fun trajectory(p: Span) {
		val start = filter.first
		val end = filter.end
		for (k in 0..2) {
			filter.load { i -> w.ring.position[3 * w.slot(i) + k].toDouble() }
			filter.butter(3.0)
			filter.emit { i, value -> x[3 * i + k] = value.toFloat() }
		}
		var last = Double.NEGATIVE_INFINITY
		for (i in start until end) {
			if (i and 63 == 0) w.check()
			x[3 * MAX_FRAMES + i] = yaw(i, 9).toFloat()
			var tall = w.valid(i, full) && w.status[i] and BAD == 0
			for (k in 0..6) {
				if (!tall) break
				if (k == 1 && w.result.topologyMode6T) continue
				if (w.element(i, k, 4) < 0.86 || (i > start && rate(i, k) >= 60)) tall = false
			}
			if (tall) last = w.time(i)
			sample[i] = (w.time(i) - last).toFloat()
		}
		last = Double.POSITIVE_INFINITY
		for (i in end - 1 downTo start) {
			if (sample[i] == 0f) last = w.time(i)
			sample[i] = min(sample[i], (last - w.time(i)).toFloat())
		}
		var l = start
		var h = start
		var next = w.time(start)
		sample.fill(0f, 3 * MAX_FRAMES + start, 3 * MAX_FRAMES + end)
		for (i in start until end) {
			if (i and 31 == 0) w.check()
			val t = w.time(i)
			while (l < i && t - 0.5 * (w.time(l) + w.time(l + 1)) > 0.2) l++
			while (h + 1 < end && 0.5 * (w.time(h) + w.time(h + 1)) - t <= 0.2) h++
			val dt = w.time(h) - w.time(l)
			val uprightDistance = sample[i]
			sample[i] = 0f
			if (dt < 0.15 || t <= w.next.shoulderSince || w.status[i] and (BAD or LIE or SIT or KNEEL) != 0) continue
			val gaze = x[3 * MAX_FRAMES + i].toDouble()
			val turn = abs(wrapRad((x[3 * MAX_FRAMES + h] - x[3 * MAX_FRAMES + l]).toDouble())) * RAD_TO_DEG / dt
			val hip = abs(wrapRad(yaw(h, 0) - yaw(l, 0))) * RAD_TO_DEG / dt
			val ratio = 1.0 - (max(0.85, w.next.stand) - x[3 * i + 1]) / w.geometry.stature
			val vx = (x[3 * h] - x[3 * l]) / dt
			val vz = (x[3 * h + 2] - x[3 * l + 2]) / dt
			val vy = (x[3 * h + 1] - x[3 * l + 1]) / dt
			val speed = sqrt(vx * vx + vz * vz)
			if (speed >= 0.38 && turn <= 26.0) sample[3 * MAX_FRAMES + i] = 1f
			if (turn <= 26.0 &&
				hip <= 34.0 &&
				speed >= 0.48 &&
				vy in -0.15..0.25 &&
				ratio >= 0.8 &&
				w.element(i, 0, 4) >= 0.8 &&
				w.element(i, 2, 4) >= 0.78 &&
				abs(sin(atan2(-vx, -vz) - gaze)) <= sin(16 * DEG_TO_RAD) &&
				w.valid(i, 4 shl ACC)
			) {
				if (sample[MAX_FRAMES + i] in 0.12f..1.35f && sample[2 * MAX_FRAMES + i] <= 2.8f) {
					sample[3 * MAX_FRAMES + i] = 2f
					if (w.valid(i, full and 31) && w.body.sharp(p.nearest(t), 28)) sample[i] = 1f
				}
			} else if (turn <= 35.0 &&
				hip <= 40.0 &&
				ratio in 0.52..0.87 &&
				uprightDistance <= 5f &&
				i > start &&
				w.valid(i, full) &&
				w.element(i, 0, 4) < cos(25 * DEG_TO_RAD) &&
				(w.result.topologyMode6T || w.element(i, 1, 4) < cos(25 * DEG_TO_RAD)) &&
				w.element(i, 2, 4) in cos(82 * DEG_TO_RAD)..cos(20 * DEG_TO_RAD) &&
				min(w.element(i, 3, 4), w.element(i, 4, 4)) > 0.45 &&
				min(w.element(i, 5, 4), w.element(i, 6, 4)) > 0.84 &&
				rate(i, 2) <= 150.0
			) {
				val direction = axisYaw(p, i, 2)
				if (abs(wrapRad(direction - gaze)) <= 12 * DEG_TO_RAD &&
					abs(wrapRad(direction - axisYaw(p, i, 0))) <= 12 * DEG_TO_RAD
				) {
					sample[i] = 2f
				}
			}
		}
		for (i in start until end) {
			if (i and 63 == 0) w.check()
			val t = w.time(i)
			if (t < next) continue
			next += 0.20
			if (sample[i] == 2f || (sample[i] == 1f && sustained(i, start, end))) measure(p, i, start, end, sample[i] == 1f)
		}
	}

	private fun sustained(i: Int, first: Int, end: Int): Boolean {
		var a = i
		var b = i
		var k = i
		while (--k >= first && sample[3 * MAX_FRAMES + k] > 0f && w.time(a) - w.time(k) <= 0.25) {
			if (sample[3 * MAX_FRAMES + k] == 2f) a = k
			if (w.time(i) - w.time(a) >= 0.8) return true
		}
		k = i
		while (++k < end && sample[3 * MAX_FRAMES + k] > 0f && w.time(k) - w.time(b) <= 0.25) {
			if (sample[3 * MAX_FRAMES + k] == 2f) b = k
			if (w.time(b) - w.time(a) >= 0.8) return true
		}
		return false
	}

	private fun plane(p: Span, start: Int, end: Int, k: Int): Double {
		var xx = 0.0
		var xz = 0.0
		var zz = 0.0
		var sx = 0.0
		var sz = 0.0
		var n = 0
		val walk = k != 2
		for (i in start until end) {
			if (i and 63 == 0) w.check()
			if (sample[i] != (if (walk) 1f else 2f)) continue
			val reference = if (walk) x[3 * MAX_FRAMES + i] - w.body.yawAt(p, w.time(i), k) else yaw(i, k)
			val a = w.element(i, k, 1)
			val b = w.element(i, k, 7)
			val dx = cos(reference) * a - sin(reference) * b
			val dz = sin(reference) * a + cos(reference) * b
			sx += dx
			sz += dz
			xx += dx * dx
			xz += dx * dz
			zz += dz * dz
			n++
		}
		if (n < 4) return Double.NaN
		if (walk) {
			xx -= sx * sx / n
			xz -= sx * sz / n
			zz -= sz * sz / n
		} else if (sx * sx + sz * sz < sq(0.20 * n)) {
			return Double.NaN
		}
		IkMath.svd2x2MountAxisInto(xx, xz, zz, axis)
		if ((walk && (axis[2] < 2.2 || axis[3] < 0.05)) || (!walk && axis[2] < 2.5)) return Double.NaN
		val flip = if (walk) axis[1] > 0.0 else axis[0] * sx + axis[1] * sz < 0.0
		val sign = if (flip) -1 else 1
		return atan2(sign * axis[0] * (if (walk) -1 else 1), -sign * axis[1])
	}

	private fun measure(p: Span, center: Int, start: Int, end: Int, walk: Boolean) {
		w.check()
		val half = if (walk) 1.5 else 1.25
		var a = center
		var b = center + 1
		while (a > start && w.time(center) - w.time(a - 1) <= half) a--
		while (b < end && w.time(b) - w.time(center) <= half) b++
		val angle: Double
		val index: Int
		if (walk) {
			var n = 0
			var seconds = 0.0
			for (i in a until b) {
				if (sample[i] != 1f) continue
				if (i > a) seconds += min(w.time(i) - w.time(i - 1), p.medianDt)
				if (n == w.temp.size) return
				w.temp[n++] = wrapRad(yaw(i, 2) + w.body.yawAt(p, w.time(i), 2) - x[3 * MAX_FRAMES + i])
			}
			if (n < 14 || seconds < 0.70) return
			val left = plane(p, a, b, 3)
			val right = plane(p, a, b, 4)
			if (max(abs(left), abs(right)) > 22 * DEG_TO_RAD || abs(left - right) > 12 * DEG_TO_RAD) return
			angle = wrapRad(IkMath.medianInPlace(w.temp, n) - 0.5 * (left + right))
			index = 1600 + gait
		} else {
			angle = plane(p, a, b, 2)
			index = flex
		}
		if (!angle.isFinite() || abs(angle) > 40 * DEG_TO_RAD) return
		x[4 * MAX_FRAMES + index] = angle.toFloat()
		x[5 * MAX_FRAMES + index] = if (walk) 4.5f else 3f
		if (walk) gait++ else flex++
	}
}

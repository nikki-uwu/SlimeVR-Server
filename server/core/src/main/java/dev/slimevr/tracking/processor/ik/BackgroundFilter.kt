package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.IkMath.sq
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

internal const val SVF_HZ = 4.2
private const val PAD = 128
internal const val FILTER_SIZE = MAX_FRAMES + 2 * PAD

/**
 * Streaming zero-phase sections. Share the exact irregular sample intervals between
 * channels. A run is bracketed by invalid measurements, real gaps or coordinate changes.
 * Recomputing a sine or exponential per channel and sweep dominates a five minute solve.
 */
internal class BackgroundFilter(val w: BgWindow) {
	val x = w.signal
	val c = DoubleArray(FILTER_SIZE)
	val d = DoubleArray(FILTER_SIZE)
	private val bandSamples = w.samples
	val payloadBytes get() = c.payloadBytes + d.payloadBytes
	var first = 0
	var end = 0
	var offset = 0
	private var period = 0.02
	private var pad = 0
	private var critical = false
	private var hz = 0.0

	inline fun runs(p: Span, bits: Int, required: Int = 0, block: () -> Unit) {
		var i = p.lo
		while (i < p.hi) {
			if (i and 255 == 0) w.check()
			if (!w.valid(i, bits)) {
				i++
				continue
			}
			val start = i++
			while (i < p.hi && w.valid(i, bits) && w.status[i] and CUT == 0) {
				if (i and 255 == 0) w.check()
				i++
			}
			if (i - start >= 8) {
				select(start, i, p.medianDt)
				block()
			} else if (required != 0) {
				// Skipped filter rows are absent, never measurements of zero.
				for (j in start until i) w.status[j] = w.status[j] and required.inv()
			}
		}
	}

	fun invalidateCoefficients() {
		hz = 0.0
	}

	// Only the aligned strap fit needs a second rotation buffer.
	fun borrowForRotation(): DoubleArray {
		invalidateCoefficients()
		return c
	}

	fun borrowC(): DoubleArray {
		invalidateCoefficients()
		return c
	}

	fun borrowD(): DoubleArray {
		invalidateCoefficients()
		return d
	}

	fun select(lo: Int, hi: Int, dt: Double) {
		if (first == lo && end == hi && period == dt) return
		invalidateCoefficients()
		first = lo
		end = hi
		period = dt
		offset = PAD - first
	}

	inline fun load(read: (Int) -> Double) {
		for (i in first until end) {
			if (i and 255 == 0) w.check()
			x[offset + i] = read(i)
		}
	}

	inline fun emit(write: (Int, Double) -> Unit) {
		for (i in first until end) {
			if (i and 255 == 0) w.check()
			write(i, x[offset + i])
		}
	}

	inline fun decimate(origin: Int, write: (Int, Int, Double) -> Unit) {
		var i = first + ((first - origin) and 1)
		while (i < end) {
			val j = (i - origin) / 2
			if (j and 127 == 0) w.check()
			write(i, j, x[offset + i])
			i += 2
		}
	}

	private fun coefficients(frequency: Double, crit: Boolean) {
		if (frequency == hz && critical == crit) return
		hz = frequency
		critical = crit
		val omega = 2 * PI * frequency
		val rate = if (crit) omega else omega * DspFilters.ZETA_BUTTER2
		val maxPad = min(PAD, end - first - 1)
		pad = (3.0 / (omega * period)).roundToInt().coerceIn(min(4, maxPad), maxPad)
		// Exact equality only. Preserve every irregular interval and the reflected ends.
		var previousDt = 0.0
		var decay = 0.0
		var velocity = 0.0
		for (i in first until end - 1) {
			if (i and 255 == 0) w.check()
			val dt = max(1e-6, w.time(i + 1) - w.time(i))
			if (dt != previousDt) {
				val a = rate * dt
				val damping = exp(-a)
				decay = if (crit) damping else damping * cos(a)
				velocity = if (crit) damping * a else damping * sin(a)
				previousDt = dt
			}
			c[offset + i] = decay
			d[offset + i] = velocity
		}
		val last = offset + end - 1
		for (k in 1..pad) {
			c[PAD - k] = c[PAD + k - 1]
			d[PAD - k] = d[PAD + k - 1]
			c[last + k - 1] = c[last - k]
			d[last + k - 1] = d[last - k]
		}
	}

	private fun both() {
		val last = end + offset - 1
		for (i in 1..pad) {
			x[PAD - i] = 2.0 * x[PAD] - x[PAD + i]
			x[last + i] = 2.0 * x[last] - x[last - i]
		}
		val multiplier = if (critical) 1.0 else 2.0
		DspFilters.sweepDamped(x, c, d, PAD - pad, last + pad, multiplier) { w.check() }
		DspFilters.sweepDamped(x, c, d, last + pad, PAD - pad, multiplier) { w.check() }
	}

	fun svf(hz: Double = SVF_HZ) {
		coefficients(hz, true)
		both()
		both()
	}

	inline fun svfSegment(
		from: Int,
		to: Int,
		dt: Double,
		hz: Double = SVF_HZ,
		read: (Int) -> Double,
		write: (Int, Double) -> Unit,
	): Boolean {
		if (to - from < 5) return false
		select(from, to, dt)
		load(read)
		svf(hz)
		emit(write)
		return true
	}

	inline fun svfSegmentD2(
		from: Int,
		to: Int,
		dt: Double,
		hz: Double = SVF_HZ,
		read: (Int) -> Double,
		write: (Int, Double) -> Unit,
	): Boolean {
		if (to - from < 5) return false
		select(from, to, dt)
		load(read)
		svf(hz)
		for (i in first until end) {
			if (i and 255 == 0) w.check()
			write(i, acceleration(i))
		}
		return true
	}

	fun butter(frequency: Double) {
		coefficients(frequency, false)
		both()
	}

	fun band(low: Double, top: Double) {
		emit { i, value -> bandSamples[i] = value.toFloat() }
		butter(top)
		emit { i, value -> bandSamples[MAX_FRAMES + i] = value.toFloat() }
		load { bandSamples[it].toDouble() }
		butter(low)
		emit { i, value -> x[offset + i] = bandSamples[MAX_FRAMES + i] - value }
	}

	fun velocity(i: Int): Double {
		val l = max(i - 1, first)
		val h = min(i + 1, end - 1)
		return (x[offset + h] - x[offset + l]) / max(1e-4, w.time(h) - w.time(l))
	}

	fun acceleration(i: Int): Double {
		val j = i.coerceIn(first + 1, end - 2)
		val a = max(1e-4, w.time(j) - w.time(j - 1))
		val b = max(1e-4, w.time(j + 1) - w.time(j))
		val k = offset + j
		return 2.0 * ((x[k + 1] - x[k]) / b - (x[k] - x[k - 1]) / a) / (a + b)
	}

	fun tracker(p: Span, k: Int, dst: FloatArray) {
		val acc = w.ring.accel[k]
		val mask = (1 shl k) or (1 shl (k + ACC))
		dst.fill(0f, 0, p.count * 12)
		runs(p, mask, required = 1 shl (k + ACC)) {
			for (axis in 0..2) {
				load { acc[w.slot(it) * 3 + axis].toDouble() }
				svf()
				decimate(p.lo) { _, j, value -> dst[j * 12 + axis] = value.toFloat() }
			}
			for (m in 0..8) {
				load { w.element(it, k, m) }
				svf()
				decimate(p.lo) { i, j, _ -> dst[j * 12 + 3 + m] = acceleration(i).toFloat() }
			}
		}
	}

	fun neckAcceleration(p: Span) {
		w.neck.fill(0f, 0, p.count * 3)
		runs(p, HMD, required = HMD or UP) {
			for (axis in 0..2) {
				load { w.neckPoint(it, axis) }
				svf()
				decimate(p.lo) { i, j, _ -> w.neck[j * 3 + axis] = acceleration(i).toFloat() }
			}
		}
	}

	// Only horizontal components enter yaw alignment. The chest lever differs
	// between passes, so re-evaluate the corresponding components of R*u.
	fun headset(p: Span, lever: DoubleArray) {
		val data = w.b
		// Views have fixed HALF strides even for a short segment.
		for (block in 6..9) data.fill(0f, block * HALF, block * HALF + p.count)
		data.fill(0f, 0, 3 * p.count)
		data.fill(0f, 3 * HALF, 3 * HALF + 3 * p.count)
		runs(p, HMD, required = HMD or UP) {
			for (axis in 0..2) {
				if (axis == 1) continue
				load { w.neckPoint(it, axis) }
				svf()
				decimate(p.lo) { i, j, _ -> data[6 * HALF + j] += sq(velocity(i)).toFloat() }
				band(0.25, 0.90)
				decimate(p.lo) { i, j, _ -> data[j * 3 + axis] = acceleration(i).toFloat() }
			}
		}
		runs(p, 4 or (4 shl ACC)) {
			for (axis in 0..2) {
				if (axis == 1) continue
				load { w.ring.accel[2][w.slot(it) * 3 + axis].toDouble() }
				band(0.25, 0.90)
				decimate(p.lo) { _, j, value -> data[3 * HALF + j * 3 + axis] = value.toFloat() }
				load {
					val m = axis * 3
					lever[0] * w.element(it, 2, m) + lever[1] * w.element(it, 2, m + 1) + lever[2] * w.element(it, 2, m + 2)
				}
				band(0.25, 0.90)
				decimate(p.lo) { i, j, _ -> data[3 * HALF + j * 3 + axis] += acceleration(i).toFloat() }
			}
		}
		for (sensor in 0..1) {
			val k = if (sensor == 0) 9 else 2
			runs(p, 1 shl k) {
				load { if (it == first) 0.0 else speed(it, k) }
				butter(3.0)
				decimate(p.lo) { i, j, velocity ->
					data[(7 + sensor) * HALF + j] = velocity.toFloat()
					w.matrix(i, k, w.temp)
					val yaw = IkMath.hmdYawRadFromMat3(w.temp)
					data[9 * HALF + j] += (if (sensor == 0) yaw else -yaw).toFloat()
				}
			}
		}
	}

	private fun speed(i: Int, k: Int): Double {
		val q = w.ring.q[k]
		val j = w.slot(i - 1) * 3
		val h = w.slot(i) * 3
		val a = q[j].toDouble()
		val b = q[j + 1].toDouble()
		val c = q[j + 2].toDouble()
		val x = q[h].toDouble()
		val y = q[h + 1].toDouble()
		val z = q[h + 2].toDouble()
		return IkMath.quatAngleDeg(
			a,
			b,
			c,
			IkMath.positiveQuatW(a, b, c),
			x,
			y,
			z,
			IkMath.positiveQuatW(x, y, z),
		) /
			max(1e-4, w.time(i) - w.time(i - 1))
	}
}

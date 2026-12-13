package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.Companion.GREEN_MIN_EIG_BG
import dev.slimevr.tracking.processor.ik.BodyHeading.Companion.child
import dev.slimevr.tracking.processor.ik.BodyHeading.Companion.edges
import dev.slimevr.tracking.processor.ik.BodyHeading.Companion.parent
import dev.slimevr.tracking.processor.ik.IkDefaults.DEG_TO_RAD
import dev.slimevr.tracking.processor.ik.IkMath.sq
import dev.slimevr.tracking.processor.ik.IkMath.wrapRad
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

internal class Gram {
	val g = DoubleArray(36)
	val rhs = DoubleArray(6)
	val payloadBytes get() = g.payloadBytes + rhs.payloadBytes

	fun clear() {
		g.fill(0.0)
		rhs.fill(0.0)
	}

	fun copyFrom(other: Gram) {
		other.g.copyInto(g)
		other.rhs.copyInto(rhs)
	}

	fun add(other: Gram) {
		for (i in g.indices) g[i] += other.g[i]
		for (i in rhs.indices) rhs[i] += other.rhs[i]
	}

	fun age(seconds: Double) {
		// Finite memory for a worn strap. Do not retain an infinite amount of geometry.
		if (seconds <= 0.0) return
		val factor = exp(-seconds / 1800.0)
		for (i in g.indices) g[i] *= factor
		for (i in rhs.indices) rhs[i] *= factor
	}

	fun observe(rows: DoubleArray, y: DoubleArray, weight: Double, width: Int) {
		// A sample contributes three outer products. Load each matrix entry only once.
		for (i in 0 until width) {
			val a = weight * rows[i]
			val b = weight * rows[i + 6]
			val c = weight * rows[i + 12]
			rhs[i] += a * y[0] + b * y[1] + c * y[2]
			for (j in 0 until width) {
				g[i * width + j] += a * rows[j] + b * rows[j + 6] + c * rows[j + 12]
			}
		}
	}
}

/** An edge sees the intersection of its two physical measurements. The same residual
 * gives a robust strap fit, exiting history and an independent window quality check. */
private class JointResidual {
	val rows = DoubleArray(18)
	val y = DoubleArray(3)
	val payloadBytes get() = rows.payloadBytes + y.payloadBytes
	var power = 0.0
	private var excitation = 0.0

	fun endpoint(data: FloatArray, offset: Int, block: Int, c: Double, s: Double) {
		val sign = if (block == 0) 1.0 else -1.0
		val x = data[offset].toDouble()
		val z = data[offset + 2].toDouble()
		if (block == 0) {
			y[0] = -(c * x + s * z)
			y[1] = -data[offset + 1].toDouble()
			y[2] = s * x - c * z
		} else {
			y[0] += c * x + s * z
			y[1] += data[offset + 1]
			y[2] += c * z - s * x
		}
		var norm = 0.0
		for (k in 0..2) {
			val dx = data[offset + 3 + k].toDouble()
			val dy = data[offset + 6 + k].toDouble()
			val dz = data[offset + 9 + k].toDouble()
			norm += dx * dx + dy * dy + dz * dz
			rows[block + k] = sign * (c * dx + s * dz)
			rows[block + k + 6] = sign * dy
			rows[block + k + 12] = sign * (c * dz - s * dx)
		}
		excitation = if (block == 0) norm else max(excitation, norm)
	}

	fun ramp() = ((sqrt(excitation) - 1.2) / 1.6).coerceIn(0.0, 1.0)

	fun residual(u: DoubleArray): Double {
		var r = 0.0
		power = 0.0
		for (axis in 0..2) {
			var value = 0.0
			for (k in u.indices) value += rows[axis * 6 + k] * u[k]
			r += sq(y[axis] - value)
			power += sq(y[axis])
		}
		return r
	}

	fun weighted(u: DoubleArray, dt: Double): Double {
		val r2 = residual(u)
		val scale = 0.25 + 0.25 * sqrt(power)
		return dt / (1.0 + sq(r2 / (scale * scale)))
	}
}

private class StrapMotion {
	var n = 0
	var exitN = 0
	var low = 0.0
	var high = 0.0
	var sum = 0.0
	var departing = 0.0

	fun reset(clearExit: Boolean) {
		n = 0
		sum = 0.0
		low = 0.0
		high = 0.0
		if (clearExit) {
			departing = 0.0
			exitN = 0
		}
	}

	fun clean(limit: Double): Boolean {
		if (n < 12) return false
		val bounce = sqrt(high / n)
		return bounce <= limit && bounce <= 0.95 * max(0.15, sqrt(low / n))
	}

	fun mean() = if (n < 12) 0.0 else sum / n
	fun exitMean() = if (exitN < 8) 0.0 else departing / exitN
}

private class Alignment(
	size: Int = 256,
	sharedTarget: DoubleArray? = null,
) {
	val tx = sharedTarget ?: DoubleArray(size)
	val tz = DoubleArray(size)
	val sx = DoubleArray(size)
	val sz = DoubleArray(size)
	private val active = IntArray(size)
	private val weight = DoubleArray(size)
	private val answer = DoubleArray(2)
	val payloadBytes = (if (sharedTarget == null) tx.payloadBytes else 0L) +
		tz.payloadBytes +
		sx.payloadBytes +
		sz.payloadBytes +
		active.payloadBytes +
		weight.payloadBytes +
		answer.payloadBytes
	var count = 0
	var yaw = 0.0
	var info = 0.0
	var correlation = 0.0

	fun fit(delta: Double = 0.5, threshold: Double = 0.25) {
		yaw = IkMath.huber2dYawAlignInto(tx, tz, sx, sz, count, active, weight, delta, 6, threshold, answer)
		info = answer[1]
		var dot = 0.0
		var cross = 0.0
		var left = 0.0
		var right = 0.0
		for (i in 0 until count) {
			val l = sq(tx[i]) + sq(tz[i])
			val r = sq(sx[i]) + sq(sz[i])
			if (l + r <= threshold * threshold) continue
			left += l
			right += r
			dot += sx[i] * tx[i] + sz[i] * tz[i]
			cross += sz[i] * tx[i] - sx[i] * tz[i]
		}
		correlation = (cos(yaw) * dot + sin(yaw) * cross) / (sqrt(left * right) + 1e-12)
		count = 0
	}
}

private fun FloatArray.joint(j: Int, axis: Int, u: DoubleArray, base: Int): Double {
	val a = j * 12
	val r = a + 3 + axis * 3
	return this[a + axis] + this[r] * u[base] + this[r + 1] * u[base + 1] + this[r + 2] * u[base + 2]
}

internal class BackgroundStraps(private val w: BgWindow) {
	private val filter = w.filter
	private val a = w.a
	private val b = w.b
	private val motion = Array(7) { StrapMotion() }
	private val run = Array(9) { Gram() }
	private val data = Array(9) { Gram() }
	private val leaving = Array(9) { Gram() }
	private val num = DoubleArray(9)
	private val den = DoubleArray(9)
	private val selected = IntArray(9)
	private val joint = JointResidual()
	private val fit = Gram()
	private val system = Gram()
	private val factor = DoubleArray(36)
	private val u = DoubleArray(6)
	private val observed = DoubleArray(6)
	private val anchor = DoubleArray(6)
	private val neck = DoubleArray(3)
	private val eigen = DoubleArray(6)

	// Up to 60 s at 25 Hz. Striding at gait harmonics biases the stored reset angle.
	// Borrow the signal plane after the last rotation read. Keep time coefficients intact.
	private val normal = Alignment(1536, filter.x)
	private val com = Alignment()
	private val from = IntArray(GRID)
	private val to = IntArray(GRID)
	private val active = w.indices
	private val yaw = DoubleArray(9)
	private var start = 0.0

	val payloadBytes
		get() = run.sumOf { it.payloadBytes } +
			data.sumOf { it.payloadBytes } +
			leaving.sumOf { it.payloadBytes } +
			num.payloadBytes +
			den.payloadBytes +
			selected.payloadBytes +
			joint.payloadBytes +
			fit.payloadBytes +
			system.payloadBytes +
			factor.payloadBytes +
			u.payloadBytes +
			observed.payloadBytes +
			anchor.payloadBytes +
			neck.payloadBytes +
			eigen.payloadBytes +
			normal.payloadBytes +
			com.payloadBytes +
			from.payloadBytes +
			to.payloadBytes +
			yaw.payloadBytes

	fun begin() {
		// A cancelled calibration may have filled only part of its alignment.
		normal.count = 0
		com.count = 0
		start = w.time(0)
		for (e in edges) {
			run[e].copyFrom(w.next.straps[e])
			run[e].age(max(0.0, start - w.next.until))
			leaving[e].clear()
		}
		resetQuality(true)
	}

	fun onGap(gap: Double, time: Double) {
		start = time
		for (e in edges) {
			run[e].age(gap)
			if (time < w.exit) leaving[e].age(gap)
		}
		resetQuality(time < w.exit)
	}

	private fun resetQuality(clearExit: Boolean) {
		num.fill(0.0)
		den.fill(0.0)
		selected.fill(0)
		for (e in edges) data[e].clear()
		for (m in motion) m.reset(clearExit)
	}

	/** Edges are scheduled to retain one filtered endpoint for the next pair. */
	fun fit(p: Span, aligned: Boolean) {
		w.body.resetObservations(p)
		val cal = w.next.calibration[p.gauge and (MAX_SEGMENTS - 1)]
		yaw.fill(Double.NaN)
		if (aligned && !w.calibrated && cal.id == p.gauge && !p.anchor) cal.yaw.copyInto(yaw)
		filter.tracker(p, 0, a)
		if (aligned) trackerQuality(p, 0, a) else activity(p)
		for (e in HIP_EDGES) {
			if (!w.active(e)) continue
			filter.tracker(p, child[e], b)
			if (aligned) trackerQuality(p, child[e], b)
			edge(p, e, aligned)
		}
		for (e in OTHER_EDGES) {
			if (!w.active(e)) continue
			if (e == 5 && w.active(3)) b.copyInto(a, endIndex = p.count * 12) else filter.tracker(p, parent[e], a)
			filter.tracker(p, child[e], b)
			if (aligned && e != 1) trackerQuality(p, child[e], b)
			edge(p, e, aligned)
		}
		if (w.active(1)) b.copyInto(a, endIndex = p.count * 12) else filter.tracker(p, 2, a)
		if (aligned && !w.calibrated && p.anchor) {
			cal.id = p.gauge
			yaw.copyInto(cal.yaw)
		}
		fitNeck(p, aligned)
		filter.headset(p, neck)
		observeRoom(p)
	}

	private fun activity(p: Span) {
		var first = 0
		var last = 0
		for (g in p.g0 until p.g1) {
			w.check()
			val t = w.timeGrid[g]
			while (first < p.count && w.time(p.lo + first * 2) < t - 2.0) first++
			while (last < p.count && w.time(p.lo + last * 2) <= t + 2.0) last++
			from[g] = first
			to[g] = last
			var moving = 0
			var sit = 0
			var lie = 0
			var kneel = 0
			var horizontal = 0.0
			var vertical = 0.0
			for (j in first until last) {
				val i = p.lo + 2 * j
				val flags = w.status[i]
				when {
					flags and SIT != 0 -> sit++

					flags and LIE != 0 -> lie++

					flags and KNEEL != 0 -> kneel++

					flags and UP != 0 -> {
						val fallback = !w.valid(i, 1 or (1 shl ACC))
						if (fallback && !w.valid(i, 4 or (4 shl ACC))) continue
						val row = j * 12
						val raw = w.ring.accel[2]
						val off = w.slot(i) * 3
						val x = if (fallback) raw[off] else a[row]
						val y = if (fallback) raw[off + 1] else a[row + 1]
						val z = if (fallback) raw[off + 2] else a[row + 2]
						horizontal += sq(x.toDouble()) + sq(z.toDouble())
						vertical += sq(y.toDouble())
						moving++
					}
				}
			}
			val count = last - first
			w.body.canBridge[g] = sit < 0.45 * count && lie < 0.25 * count && kneel < 0.45 * count
			w.body.motion[g] = moving >= 6 &&
				moving >= 0.45 * count &&
				sqrt((horizontal + vertical) / moving) in 0.16..2.40 &&
				vertical <= 4.0 * max(horizontal, moving * sq(0.05))
		}
	}

	private fun trackerQuality(p: Span, k: Int, values: FloatArray) {
		val m = motion[k]
		val mask = (1 shl k) or (1 shl (k + ACC))
		for (j in 0 until p.count) {
			if (j and 127 == 0) w.check()
			val i = p.lo + 2 * j
			if (!w.valid(i, mask or UP) || !w.measured(i, 1 shl k)) continue
			val row = j * 12
			for (axis in 0..2) m.low += sq(values[row + axis].toDouble())
			var power = 0.0
			for (d in 3..11) power += sq(values[row + d].toDouble())
			val norm = sqrt(power)
			m.n++
			m.sum += norm
			if (leaving(w.time(i))) {
				m.exitN++
				m.departing += norm
			}
		}
		filter.runs(p, mask) {
			for (axis in 0..2) {
				filter.load { w.ring.accel[k][w.slot(it) * 3 + axis].toDouble() }
				filter.band(5.0, 14.0)
				filter.decimate(p.lo) { i, _, x -> if (w.valid(i, UP) && w.measured(i, 1 shl k)) m.high += x * x }
			}
		}
	}

	private fun leaving(time: Double) = time >= w.next.until && time < w.exit

	private fun usable(p: Span, e: Int): Int {
		val slots = if (e < 0) 4 else endpoints(e)
		val mask = slots or (slots shl ACC) or UP
		var count = 0
		for (j in 0 until p.count) {
			if (j and 255 == 0) w.check()
			val i = p.lo + 2 * j
			if (w.valid(i, mask) && w.measured(i, if (e < 0) slots or HMD else slots)) active[count++] = j
		}
		return count
	}

	private fun dt(p: Span, i: Int): Double {
		val end = min(i + 2, p.hi - 1)
		if (end == i || w.status[end] and CUT != 0 || w.status[i + 1] and CUT != 0) return 0.0
		return (w.time(end) - w.time(i)).coerceIn(0.0, 2.0 * p.medianDt)
	}

	private fun strength(value: Gram): Double = if (IkMath.cyclicJacobiSymmetric(6, value.g, 0, eigen, factor)) max(0.0, eigen[0]) else 0.0

	private fun bound(e: Int, v: DoubleArray) {
		val g = w.geometry
		IkDefaults.clampEdgeAnatomical(e, v, g.hip, g.chest, g.thigh, g.shin, g.upper, 0.45)
		IkDefaults.clampVec3Norm(v, 0, 0.35)
	}

	private fun solve(n: Int, source: Gram, prior: Gram?, nominal: DoubleArray, ridge: Double, out: DoubleArray): Boolean {
		system.copyFrom(source)
		if (prior != null) system.add(prior)
		for (k in 0 until n) {
			system.g[k * (n + 1)] += ridge
			system.rhs[k] += ridge * nominal[k]
		}
		if (IkMath.solveSpdCholeskyInPlace(n, system.g, system.rhs, out, factor)) return true
		nominal.copyInto(out)
		return false
	}

	// The aligned pass reuses the filter planes after both endpoints have been
	// filtered. The same rotations serve all IRLS iterations and the exit check.
	private val rotation get() = filter.x
	private lateinit var rightRotation: DoubleArray

	private fun cacheRotation(p: Span, count: Int, k: Int, out: DoubleArray) {
		for (n in 0 until count) {
			if (n and 255 == 0) w.check()
			val j = active[n]
			val angle = w.body.yawAt(p, w.time(p.lo + j * 2), k)
			out[j * 2] = cos(angle)
			out[j * 2 + 1] = sin(angle)
		}
	}

	private fun linearize(p: Span, j: Int, e: Int, aligned: Boolean): Double {
		val i = p.lo + 2 * j
		val x = j * 2
		joint.endpoint(a, j * 12, 0, if (aligned) rotation[x] else 1.0, if (aligned) rotation[x + 1] else 0.0)
		if (e < 0) {
			for (k in 0..2) joint.y[k] += w.neck[j * 3 + k]
			return dt(p, i)
		}
		joint.endpoint(b, j * 12, 3, if (aligned) rightRotation[x] else 1.0, if (aligned) rightRotation[x + 1] else 0.0)
		return joint.ramp() * dt(p, i)
	}

	private fun iterate(p: Span, e: Int, aligned: Boolean, count: Int, ridge: Double, u: DoubleArray, nominal: DoubleArray) {
		val prior = if (e >= 0) run[e] else null
		if (aligned) {
			cacheRotation(p, count, if (e < 0) 2 else parent[e], rotation)
			if (e >= 0) {
				rightRotation = filter.borrowForRotation()
				cacheRotation(p, count, child[e], rightRotation)
			}
		}
		nominal.copyInto(u)
		for (iteration in 0 until 4) {
			fit.clear()
			for (k in 0 until count) {
				if (k and 63 == 0) w.check()
				val dt = linearize(p, active[k], e, aligned)
				if (dt > 0.0) fit.observe(joint.rows, joint.y, joint.weighted(u, dt), u.size)
			}
			if (!solve(u.size, fit, prior, nominal, ridge, u) || count == 0) break
		}
	}

	private fun fitNeck(p: Span, aligned: Boolean) {
		iterate(p, -1, aligned, usable(p, -1), 120.0, neck, w.geometry.neckLever)
		IkDefaults.clampVec3Norm(neck, 0, 0.45)
	}

	private fun edge(p: Span, e: Int, aligned: Boolean) {
		val n = usable(p, e)
		val warm = w.locked and (1 shl e) != 0 && strength(run[e]) < GREEN_MIN_EIG_BG
		if (warm) w.frozen.copyInto(anchor, 0, e * 6, e * 6 + 6) else w.geometry.nominal[e].copyInto(anchor)
		iterate(p, e, aligned, if (n >= 12) n else 0, if (warm) 150.0 else 20.0, u, anchor)
		bound(e, u)
		if (aligned) {
			u.copyInto(w.result.uBg[e])
			run[e].add(fit)
			data[e].add(fit)
			if (n >= 12) checkWindow(p, e, n)
			if (!w.calibrated && p.anchor) calibrate(p, e, n)
		}
		if (aligned && p.anchor && !w.calibrated && !yaw[e].isFinite() && p.stop - p.start <= 60.0) return
		val correction = if (aligned && yaw[e].isFinite()) yaw[e] else 0.0
		val mask = endpoints(e)
		for (g in p.g0 until p.g1) {
			if (!w.body.motion[g]) continue
			w.check()
			for (j in from[g] until to[g]) {
				val i = p.lo + 2 * j
				if (w.valid(i, mask or (mask shl ACC) or UP) && w.measured(i, mask)) pair(j)
			}
			normal.fit()
			w.body.edge(g, e, wrapRad(normal.yaw - correction), normal.info, normal.correlation)
		}
	}

	private fun checkWindow(p: Span, e: Int, count: Int) {
		val assess = e < 6 && p.count >= 12
		if (assess) {
			solve(6, data[e], null, w.geometry.nominal[e], 2.0, observed)
			bound(e, observed)
		}
		for (k in 0 until count) {
			if (k and 63 == 0) w.check()
			val j = active[k]
			val departing = leaving(w.time(p.lo + 2 * j))
			if (!assess && !departing) continue
			val dt = linearize(p, j, e, true)
			if (dt <= 0.0) continue
			if (assess) {
				num[e] += dt * joint.residual(observed)
				den[e] += dt * joint.power
				selected[e]++
			}
			if (departing) leaving[e].observe(joint.rows, joint.y, joint.weighted(u, dt), 6)
		}
	}

	private fun pair(j: Int) {
		val i = normal.count++
		normal.tx[i] = a.joint(j, 0, u, 0)
		normal.tz[i] = a.joint(j, 2, u, 0)
		normal.sx[i] = b.joint(j, 0, u, 3)
		normal.sz[i] = b.joint(j, 2, u, 3)
	}

	private fun calibrate(p: Span, e: Int, count: Int) {
		val end = p.start + (0.45 * (p.stop - p.start)).coerceIn(20.0, 60.0)
		var n = 0
		while (n < count && w.time(p.lo + 2 * active[n]) <= end) n++
		if (n < 40) return
		for (i in 0 until n) {
			if (i and 127 == 0) w.check()
			pair(active[i])
		}
		normal.fit()
		if (normal.info >= (12.0 * n / 25.0).coerceIn(120.0, 180.0) && normal.correlation >= 0.80) {
			val delta = p.compensation[child[e]] - p.compensation[parent[e]]
			yaw[e] = wrapRad(normal.yaw - delta)
		}
	}

	private fun observeRoom(p: Span) {
		val bits = HMD or 4 or (4 shl ACC) or UP
		for (g in p.g0 until p.g1) {
			if (!w.body.motion[g]) continue
			w.check()
			var distance = 0.0
			var headRate = 0.0
			var chestRate = 0.0
			for (j in from[g] until to[g]) {
				if (!w.valid(p.lo + j * 2, bits) || !w.measured(p.lo + j * 2, HMD or 4) || b[7 * HALF + j] > 180f) continue
				val i = normal.count++
				com.count++
				normal.tx[i] = w.neck[j * 3].toDouble()
				normal.tz[i] = w.neck[j * 3 + 2].toDouble()
				normal.sx[i] = a.joint(j, 0, neck, 0)
				normal.sz[i] = a.joint(j, 2, neck, 0)
				com.tx[i] = b[j * 3].toDouble()
				com.tz[i] = b[j * 3 + 2].toDouble()
				com.sx[i] = b[HALF * 3 + j * 3].toDouble()
				com.sz[i] = b[HALF * 3 + j * 3 + 2].toDouble()
				distance += b[6 * HALF + j]
				headRate += sq(b[7 * HALF + j] * DEG_TO_RAD)
				chestRate += sq(b[8 * HALF + j] * DEG_TO_RAD)
			}
			val n = normal.count
			normal.fit()
			com.fit(0.15, 0.10)
			if (n < 5) continue

			// A 3 cm uncertainty at each end of the neck lever can mimic translation.
			val speed = max(0.03, sqrt(distance / n))
			val rho = 0.03 * (sqrt(headRate / n) + sqrt(chestRate / n)) / speed
			var heading = normal.yaw
			var info = normal.info
			var quality = normal.correlation
			if (com.info >= 15.0 && com.correlation >= 0.90) {
				val extra = 2.0 * com.info / (1.0 + sq(rho / 0.15))
				val diff = wrapRad(com.yaw - heading)
				if (info >= 17.5 && abs(diff) <= 12 * DEG_TO_RAD) {
					heading = wrapRad(heading + extra * diff / (info + extra))
					info += extra
				} else if (info < 17.5 && com.correlation >= 0.94 && com.info >= 25.0 && rho < 0.18) {
					heading = com.yaw
					info = extra
					quality = com.correlation
				}
			}
			if (info < 17.5 || quality < 0.72) continue
			var gaze = 0.0
			for (j in from[g] until to[g]) {
				if (w.valid(p.lo + j * 2, bits) && w.measured(p.lo + j * 2, HMD or 4) && b[7 * HALF + j] <= 180f) {
					gaze += sq(sin(b[9 * HALF + j] - heading))
				}
			}
			val v = rho / 0.20
			val rotational = 5 * v * v * v
			val translational = 4 * sq(0.10 * (1 + 2 * gaze / n) / speed)
			val confidence = max(0.15, 2 * min(0.999, quality) - 1.0)
			val systematic = sq(rotational) + sq(translational)
			w.body.room(g, heading, 1.0 / (1.0 / info + sq(confidence) * systematic / 871.2), confidence)
		}
	}

	fun finish() {
		val r = w.result
		r.windowDurSec = r.windowEndTSec - start
		for (e in edges) {
			w.check()
			if (!w.active(e)) continue
			val m = motion[parent[e]]
			val n = motion[child[e]]
			val ceiling = if (e == 0 || e == 1 || e == 8) 0.60 else 1.35
			val clean = m.clean(ceiling) && n.clean(ceiling)
			val fixed = w.locked and (1 shl e) != 0
			val stable = w.body.slips and endpoints(e) == 0
			val prior = w.next.straps[e]
			prior.age(w.exit - w.next.until)
			if (clean && stable && m.exitMean() + n.exitMean() >= 2.4) prior.add(leaving[e])
			run[e].g.copyInto(r.gBg[e])
			run[e].rhs.copyInto(r.rhsBg[e])
			val value = strength(run[e])
			r.minEigBg[e] = value
			r.hasRhsBg[e] = value >= GREEN_MIN_EIG_BG
			r.slipCleanBg[e] = stable

			// Only the six tree edges can replace a strap from disjoint clean windows.
			if (e >= 6) continue
			val rms = if (selected[e] >= 8 && den[e] > 1e-9) sqrt(num[e] / den[e]) else 1.0
			val threshold = if (e == 0) 0.55 else 0.35
			if (fixed) w.frozen.copyInto(anchor, 0, e * 6, e * 6 + 6) else w.geometry.nominal[e].copyInto(anchor)
			val ok = solve(6, data[e], null, anchor, if (fixed) 20.0 else 2.0, u)
			bound(e, u)
			u.copyInto(r.uWinBg, e * 6)
			if (ok &&
				stable &&
				clean &&
				r.windowDurSec >= 239.0 &&
				strength(data[e]) >= 25.0 &&
				m.mean() + n.mean() >= 2.4 &&
				rms <= threshold
			) {
				r.windowStrapClean[e] = true
				r.windowStrapCleanMask = r.windowStrapCleanMask or (1 shl e)
			}
		}
	}

	private companion object {
		val HIP_EDGES = intArrayOf(0, 8, 2, 3)
		val OTHER_EDGES = intArrayOf(5, 4, 1)
	}
}

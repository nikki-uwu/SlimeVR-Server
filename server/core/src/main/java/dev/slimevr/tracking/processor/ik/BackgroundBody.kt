package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.Companion.OBS_BRIDGED
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.Companion.OBS_OBSERVED
import dev.slimevr.tracking.processor.ik.BodyHeading.Companion.child
import dev.slimevr.tracking.processor.ik.BodyHeading.Companion.edges
import dev.slimevr.tracking.processor.ik.BodyHeading.Companion.parent
import dev.slimevr.tracking.processor.ik.IkDefaults.DEG_TO_RAD
import dev.slimevr.tracking.processor.ik.IkDefaults.RAD_TO_DEG
import dev.slimevr.tracking.processor.ik.IkMath.sq
import dev.slimevr.tracking.processor.ik.IkMath.wrapDeg
import dev.slimevr.tracking.processor.ik.IkMath.wrapRad
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

private const val ACTIVE_VAR = 0.70 * 0.70 * DEG_TO_RAD * DEG_TO_RAD
private const val IDLE_VAR = 1.50 * 1.50 * DEG_TO_RAD * DEG_TO_RAD
private const val SLIP_VAR = 35.0 * 35.0 * DEG_TO_RAD * DEG_TO_RAD
private const val Q_LYING_QUIET_VAR = 0.35 * 0.35 * DEG_TO_RAD * DEG_TO_RAD
private const val ARM_CHEST_ANCHOR_MAX_SIGMA_DEG = 12.0

internal open class BodyEstimate {
	val yaw = DoubleArray(7)
	val precision = DoubleArray(49)
	val payloadBytes get() = yaw.payloadBytes + precision.payloadBytes

	fun clear() {
		yaw.fill(0.0)
		precision.fill(0.0)
	}

	fun set(other: BodyEstimate) {
		other.yaw.copyInto(yaw)
		other.precision.copyInto(precision)
	}

	fun reset(anchor: Boolean) {
		clear()
		for (k in 0..6) {
			val sigma = if (!anchor) {
				120.0
			} else if (k < 3) {
				6.0
			} else {
				15.0
			}
			precision[k * 8] = 1.0 / sq(sigma * DEG_TO_RAD)
		}
	}

	/** Marginalize an old sensor. Zeroing its diagonal alone would leave fictitious
	 * information on its neighbors. */
	fun retire(mask: Int) {
		for (k in 0..6) {
			if (mask and (1 shl k) == 0) continue
			val pivot = precision[k * 8]
			if (pivot > 1e-12) {
				for (i in 0..6) {
					if (i == k) continue
					val scale = precision[i * 7 + k] / pivot
					for (j in 0..6) {
						if (j != k) precision[i * 7 + j] -= scale * precision[k * 7 + j]
					}
				}
			}
			for (i in 0..6) {
				precision[i * 7 + k] = 0.0
				precision[k * 7 + i] = 0.0
			}
			yaw[k] = 0.0
		}
	}
}

internal class BodyPrior : BodyEstimate() {
	var gauge = -1
	var time = 0.0
	fun copyFrom(other: BodyPrior) {
		set(other)
		gauge = other.gauge
		time = other.time
	}
}

/** Small dense work applies only to temporal prediction. Spatial closure is common
 * with the fast observer and needs no dense solve. */
private class BodyMath {
	private val work = DoubleArray(49)
	private val chol = DoubleArray(49)
	private val mat = DoubleArray(49)
	private val v = DoubleArray(7)
	private val rhs = DoubleArray(7)
	private val dx = DoubleArray(7)
	val payloadBytes get() = work.payloadBytes + chol.payloadBytes + mat.payloadBytes + v.payloadBytes + rhs.payloadBytes + dx.payloadBytes

	fun predict(x: BodyEstimate, q: DoubleArray) {
		if (!IkMath.woodburyInfoPredictInPlace(7, x.precision, q, x.precision, work, chol, mat)) throw BgCancelled
	}

	fun add(x: BodyEstimate, y: BodyEstimate) {
		var difference = 0.0
		for (k in 0..6) difference += x.precision[k * 8] - y.precision[k * 8]
		val base = if (difference >= 0.0) x else y
		val other = if (base === x) y else x
		for (k in 0..6) v[k] = wrapRad(other.yaw[k] - base.yaw[k])
		for (i in 0..6) {
			var value = 0.0
			for (j in 0..6) value += other.precision[i * 7 + j] * v[j]
			rhs[i] = value
		}
		for (i in 0..48) work[i] = x.precision[i] + y.precision[i]
		work.copyInto(x.precision)
		for (k in 0..6) work[k * 8] += 1e-9
		if (!IkMath.solveSpdCholeskyInPlace(7, work, rhs, dx, chol)) throw BgCancelled
		for (i in 0..6) x.yaw[i] = wrapRad(base.yaw[i] + dx[i])
	}

	fun covariance(x: BodyEstimate, out: DoubleArray, relative: IntArray? = null, ridge: Double = 1e-4) {
		x.precision.copyInto(work)
		for (k in 0..6) work[k * 8] += ridge
		rhs.fill(0.0)
		if (!IkMath.solveSpdCholeskyInPlace(7, work, rhs, dx, chol)) throw BgCancelled
		if (relative == null) {
			IkMath.invertSpdDiagFromCholesky(7, chol, out, v)
			return
		}
		for (k in 0..6) {
			var norm = 0.0
			// ||L^-1 (e_k - e_parent)||^2 cancels any common room-heading shift.
			for (i in 0..6) {
				var value = when (i) {
					k -> 1.0
					relative[k] -> -1.0
					else -> 0.0
				}
				for (j in 0 until i) value -= chol[i * 7 + j] * v[j]
				v[i] = value / chol[i * 8]
				norm += sq(v[i])
			}
			out[k] = norm
		}
	}
}

// Forecasts live only between the diagnostic sweep and inflate, within a single span.
private class Forecast(private val data: FloatArray, private val base: Int) {
	fun yaw(i: Int) = data[base + 3 * i]
	fun strength(i: Int) = data[base + 3 * i + 1]
	fun variance(i: Int) = data[base + 3 * i + 2]

	fun save(g: Int, x: BodyEstimate, relative: DoubleArray) {
		for (k in 0..6) {
			val i = base + 3 * (g * 7 + k)
			data[i] = x.yaw[k].toFloat()
			data[i + 1] = x.precision[k * 8].toFloat()
			data[i + 2] = relative[k].toFloat()
		}
	}
}

internal class BackgroundBody(private val w: BgWindow) {
	val motion = BooleanArray(GRID)
	val canBridge = BooleanArray(GRID)
	private val graph = BodyHeading()
	private val math = BodyMath()
	private val heading = DoubleArray(GRID * 7)
	private val strength = DoubleArray(GRID * 7)
	private val quality = FloatArray(GRID * 7)
	private val root = DoubleArray(GRID)
	private val rootInfo = DoubleArray(GRID)
	private val rootWeight = DoubleArray(GRID)
	private val observed = IntArray(GRID)
	private val confident = IntArray(GRID)

	fun sharp(g: Int, mask: Int) = confident[g] and mask == mask

	// spatial reads each edge row into graph before replacing it with the node solution.
	private val local = heading
	private val reliability = strength

	// The backward sweep reads each forward yaw once, then replaces it in place.
	private val smoothed = DoubleArray(GRID * 7)
	private val forwardYaw = smoothed
	private val forwardInfo = w.signal
	private val randomWalk = DoubleArray(GRID * 7)
	private val past = Forecast(w.samples, 0)
	private val future = Forecast(w.samples, 3 * GRID * 7)
	private val reference = intArrayOf(1, 2, 1, 0, 0, 3, 4)
	private val state = BodyEstimate()
	private val sample = BodyEstimate()
	private val publication = BodyEstimate()
	private val q = DoubleArray(7)
	private val variance = DoubleArray(7)
	private val outgoing = BodyPrior()
	private val scores = DoubleArray(GRID)
	private val shift = DoubleArray(GRID)
	private val deviation = DoubleArray(7)
	private val early = DoubleArray(64)
	private val late = DoubleArray(64)
	private var publish = 0
	private var lastObsChestG = -1
	private var lastObsChestVar = Double.POSITIVE_INFINITY
	var slips = 0
		private set
	var chestShift = -1.0
		private set
	var lyingChestYaw = 0.0
		private set
	var lyingChestSigmaDeg = 90.0
		private set

	val payloadBytes
		get() = motion.payloadBytes +
			canBridge.payloadBytes +
			graph.delta.payloadBytes +
			graph.info.payloadBytes +
			graph.weight.payloadBytes +
			graph.yaw.payloadBytes +
			math.payloadBytes +
			heading.payloadBytes +
			strength.payloadBytes +
			quality.payloadBytes +
			root.payloadBytes +
			rootInfo.payloadBytes +
			rootWeight.payloadBytes +
			observed.payloadBytes +
			confident.payloadBytes +
			smoothed.payloadBytes +
			randomWalk.payloadBytes +
			reference.payloadBytes +
			state.payloadBytes +
			sample.payloadBytes +
			publication.payloadBytes +
			q.payloadBytes +
			variance.payloadBytes +
			outgoing.payloadBytes +
			scores.payloadBytes +
			shift.payloadBytes +
			deviation.payloadBytes +
			early.payloadBytes +
			late.payloadBytes

	fun begin() {
		reference[0] = if (w.result.topologyMode6T) 2 else 1
		reference[2] = if (w.result.topologyMode6T) 0 else 1
		slips = 0
		chestShift = -1.0
		lastObsChestG = -1
		lastObsChestVar = Double.POSITIVE_INFINITY
		lyingChestYaw = 0.0
		lyingChestSigmaDeg = 90.0
		outgoing.gauge = -1
		outgoing.time = Double.NEGATIVE_INFINITY
		val tail = w.span[w.spans - 1]
		publish = tail.nearest(w.result.tSolveSec - w.lag)
		w.result.tPubSec = w.timeGrid[publish]
	}

	fun coast() {
		slips = 0
		chestShift = -1.0
		lyingChestYaw = 0.0
		lyingChestSigmaDeg = 90.0
		val p = w.next.body
		val tail = w.span[w.spans - 1]
		if (p.gauge != tail.gauge || w.spans != 1) return
		val r = w.result
		r.tPubSec = max(tail.start, r.tSolveSec - w.lag)
		state.set(p)
		q.fill(max(0.0, r.tPubSec - p.time) * IDLE_VAR)
		math.predict(state, q)
		report(false)
		if (w.exit > p.time) {
			q.fill((w.exit - p.time) * IDLE_VAR)
			math.predict(p, q)
			p.time = w.exit
		}
		r.valid = true
	}

	fun resetObservations(part: Span) {
		strength.fill(0.0, part.g0 * 7, part.g1 * 7)
		rootInfo.fill(0.0, part.g0, part.g1)
		rootWeight.fill(0.0, part.g0, part.g1)
	}

	fun edge(g: Int, e: Int, delta: Double, info: Double, correlation: Double) {
		val i = g * 7 + min(6, e)
		heading[i] = delta
		strength[i] = info
		quality[i] = correlation.toFloat()
	}

	fun room(g: Int, yaw: Double, info: Double, confidence: Double) {
		val i = g * 7
		var witnesses = 0
		var inconsistent = false
		for (j in 0..2) {
			val u = i + if (j == 2) 6 else j
			if (strength[u] >= 20.0) {
				witnesses++
				if (quality[u] < 0.70f) inconsistent = true
			}
		}
		if (witnesses >= 2 && inconsistent) return
		root[g] = yaw
		rootInfo[g] = info
		// Four-second support slides in half-second steps. These observations overlap.
		rootWeight[g] = sq(confidence) / (8 * sq(DEG_TO_RAD) * (2.25 + 871.2 / max(info, 1e-4)))
	}

	private fun spatial(g: Int) {
		val start = g * 7
		observed[g] = 0
		if (!(rootInfo[g] > 0.0)) {
			reliability.fill(0.0, start, start + 7)
			return
		}
		for (e in edges) {
			val i = start + min(6, e)
			val power = strength[i]
			val r = quality[i].toDouble()
			graph.delta[e] = heading[i]
			graph.info[e] = power
			graph.weight[e] = if (power >= 35 && r >= 0.70) {
				sq(2 * min(0.999, r) - 1) / (8 * sq(DEG_TO_RAD) * (1.44 + 1200.0 / power))
			} else {
				0.0
			}
		}
		val mask = graph.solve(root[g], rootInfo[g], 7 * DEG_TO_RAD)
		if (rootInfo[g] >= 5.0) observed[g] = mask
		graph.yaw.copyInto(local, start)
		for (e in edges) reliability[start + min(6, e)] = graph.weight[e]
	}

	fun yawAt(p: Span, time: Double, k: Int): Double {
		if (p.g1 == p.g0) return 0.0
		val t = (time - w.timeGrid[p.g0]) * 2.0
		val i = p.g0 + t.toInt().coerceIn(0, p.g1 - p.g0 - 1)
		val y = smoothed[i * 7 + k]
		if (i + 1 >= p.g1 || t <= 0.0) return y
		return wrapRad(y + (t - t.toInt()) * wrapRad(smoothed[i * 7 + k + 7] - y))
	}

	fun chestYawAt(p: Span, time: Double, lying: Boolean): Double = if (lying) lyingChestYaw else yawAt(p, time, 2)

	fun prepareLyingChestAnchor(tail: Span, tPub: Double): Boolean {
		lyingChestYaw = 0.0
		lyingChestSigmaDeg = 90.0
		if (w.optical and 4 != 0) return false
		val slipT = max(w.next.shoulderSince, chestShift)
		if (w.next.chestAnchorGauge == tail.gauge && w.next.chestAnchorTime <= slipT) {
			w.next.clearChestAnchor()
		}
		if (w.next.chestAnchorGauge != tail.gauge) {
			if (tail.anchor && tail.start > slipT) {
				w.next.chestAnchorYaw = 0.0
				w.next.chestAnchorVar = sq(6.0 * DEG_TO_RAD)
				w.next.chestAnchorTime = tail.start
				w.next.chestAnchorGauge = tail.gauge
			} else {
				return false
			}
		}
		if (!w.next.chestAnchorVar.isFinite() || !w.next.chestAnchorTime.isFinite()) return false
		val advanceTo = min(tPub, w.exit)
		if (advanceTo > w.next.chestAnchorTime) {
			w.next.chestAnchorVar = propagateChestAnchorVar(tail, w.next.chestAnchorTime, advanceTo, w.next.chestAnchorVar)
			w.next.chestAnchorTime = advanceTo
		}
		val varAtPub = propagateChestAnchorVar(tail, w.next.chestAnchorTime, tPub, w.next.chestAnchorVar)
		val sigmaDeg = sqrt(varAtPub) * RAD_TO_DEG
		if (!sigmaDeg.isFinite() || sigmaDeg > ARM_CHEST_ANCHOR_MAX_SIGMA_DEG) return false
		lyingChestYaw = w.next.chestAnchorYaw
		lyingChestSigmaDeg = sigmaDeg
		return true
	}

	private fun propagateChestAnchorVar(tail: Span, fromT: Double, toT: Double, startVar: Double): Double {
		if (toT <= fromT) return startVar
		var v = startVar
		var curT = fromT
		if (tail.start > curT) {
			val gapEnd = min(toT, tail.start)
			v += IDLE_VAR * (gapEnd - curT)
			curT = gapEnd
			if (curT >= toT) return v
		}
		val yRef = w.lyingYRef()
		val qCh = w.ring.q[2]
		val aCh = w.ring.accel[2]
		var i = tail.lo
		while (i < tail.hi && w.time(i) < curT) i++
		while (i < tail.hi && curT < toT) {
			w.check()
			val blockEndT = min(toT, (kotlin.math.floor(curT * 0.5) + 1.0) * 2.0)
			var validCount = 0
			var lieCount = 0
			var firstValid = -1
			var lastValid = -1
			var x0 = 0.0
			var y0 = 0.0
			var z0 = 0.0
			var w0 = 1.0
			var maxDThetaDeg = 0.0
			var accSqSum = 0.0
			var accCount = 0
			while (i < tail.hi && w.time(i) <= blockEndT) {
				val st = w.status[i]
				if (w.valid(i, HMD or 4) && st and BAD == 0) {
					validCount++
					if (firstValid < 0) {
						firstValid = i
						val o0 = w.slot(i) * 3
						x0 = qCh[o0].toDouble()
						y0 = qCh[o0 + 1].toDouble()
						z0 = qCh[o0 + 2].toDouble()
						w0 = IkMath.positiveQuatW(x0, y0, z0)
					} else if (validCount % 5 == 0) {
						val o1 = w.slot(i) * 3
						val x1 = qCh[o1].toDouble()
						val y1 = qCh[o1 + 1].toDouble()
						val z1 = qCh[o1 + 2].toDouble()
						val w1 = IkMath.positiveQuatW(x1, y1, z1)
						val d = IkMath.quatAngleDeg(x0, y0, z0, w0, x1, y1, z1, w1)
						if (d > maxDThetaDeg) maxDThetaDeg = d
					}
					lastValid = i
					if (w.isLyingAnchorSample(i, yRef)) lieCount++
					if (w.valid(i, 4 shl ACC)) {
						val ao = w.slot(i) * 3
						val ax = aCh[ao].toDouble()
						val ay = aCh[ao + 1].toDouble()
						val az = aCh[ao + 2].toDouble()
						val an2 = ax * ax + ay * ay + az * az
						if (an2.isFinite()) {
							accSqSum += an2
							accCount++
						}
					}
				}
				i++
			}
			val dt = blockEndT - curT
			if (dt > 0.0) {
				val minSamples = max(2, (dt * 15.0).toInt())
				if (validCount >= minSamples && accCount > 0 && lieCount * 5 >= validCount * 4 && firstValid >= 0 && lastValid >= firstValid) {
					var dv = Q_LYING_QUIET_VAR * dt
					if (lastValid > firstValid) {
						val o1 = w.slot(lastValid) * 3
						val x1 = qCh[o1].toDouble()
						val y1 = qCh[o1 + 1].toDouble()
						val z1 = qCh[o1 + 2].toDouble()
						val w1 = IkMath.positiveQuatW(x1, y1, z1)
						val dEnd = IkMath.quatAngleDeg(x0, y0, z0, w0, x1, y1, z1, w1)
						if (dEnd > maxDThetaDeg) maxDThetaDeg = dEnd
						if (maxDThetaDeg > 5.0) dv += sq(0.05 * (maxDThetaDeg - 5.0) * DEG_TO_RAD)
					}
					val accRms = sqrt(accSqSum / accCount)
					if (accRms > 1.5) dv += sq(2.0 * (accRms - 1.5) * DEG_TO_RAD)
					v += dv
				} else {
					v += IDLE_VAR * dt
				}
			}
			curT = blockEndT
		}
		if (curT < toT) v += IDLE_VAR * (toT - curT)
		return v
	}

	private fun assimilate(g: Int) {
		if (rootWeight[g] <= 0.0) return
		local.copyInto(sample.yaw, 0, g * 7, g * 7 + 7)
		val m = sample.precision
		m.fill(0.0)
		m[16] = rootWeight[g]
		for (e in edges) {
			val weight = reliability[g * 7 + min(6, e)]
			val p = parent[e]
			val c = child[e]
			m[p * 8] += weight
			m[c * 8] += weight
			m[p * 7 + c] -= weight
			m[c * 7 + p] -= weight
		}
		math.add(state, sample)
	}

	private fun transition(g: Int) {
		randomWalk.copyInto(q, 0, g * 7, g * 7 + 7)
		math.predict(state, q)
	}

	private fun initialize(p: Span, first: Boolean) {
		val prior = w.next.body
		if (first && !p.anchor && prior.gauge == p.gauge && prior.time < w.timeGrid[p.g0]) {
			state.set(prior)
			q.fill(max(0.25, w.timeGrid[p.g0] - prior.time) * IDLE_VAR)
			math.predict(state, q)
		} else {
			state.reset(p.anchor)
		}
	}

	private fun transport(part: Span, forward: Boolean, anchors: Boolean) {
		if (!forward && anchors) {
			sample.reset(true)
			math.add(state, sample)
		}
		state.retire(part.transport.inv() and 127)
		for (k in 0..6) {
			if (part.transport and (1 shl k) == 0) continue
			val shift = if (forward) -part.shift[k] else part.shift[k]
			state.yaw[k] = wrapRad(state.yaw[k] + shift)
		}
		math.predict(state, part.priorQ)
		if (forward && anchors) {
			sample.reset(true)
			math.add(state, sample)
		}
	}

	private fun retainForward(g: Int, part: Span) {
		state.yaw.copyInto(forwardYaw, g * 7)
		var cursor = g * 28
		for (i in 0..6) for (j in i..6) forwardInfo[cursor++] = state.precision[i * 7 + j]
		// Transfer only complete observations. Their support extends 2 s past the centre.
		val stop = min(part.stop, w.timeGrid[g] + 2.0)
		if (stop <= w.exit && stop >= w.next.until && w.timeGrid[g] >= outgoing.time) {
			outgoing.set(state)
			outgoing.gauge = part.gauge
			outgoing.time = w.timeGrid[g]
		}
	}

	private fun merge(g: Int, output: Boolean) {
		forwardYaw.copyInto(sample.yaw, 0, g * 7, g * 7 + 7)
		var cursor = g * 28
		for (i in 0..6) {
			for (j in i..6) {
				val v = forwardInfo[cursor++]
				sample.precision[7 * i + j] = v
				sample.precision[7 * j + i] = v
			}
		}
		math.add(sample, state)
		sample.yaw.copyInto(smoothed, g * 7)
		if (output && g == publish) publication.set(sample)
		var covReady = false
		var mask = observed[g] and 28
		if (mask == 28) {
			math.covariance(sample, variance)
			covReady = true
			for (k in 2..4) if (variance[k] > sq(6.0 * DEG_TO_RAD)) mask = 0
		}
		confident[g] = mask
		if (output && observed[g] and 4 != 0) {
			val tail = w.span[w.spans - 1]
			if (g >= tail.g0 && g < tail.g1 && g >= lastObsChestG) {
				if (!covReady) math.covariance(sample, variance)
				val vCh = variance[2]
				if (vCh.isFinite() && vCh > 0.0) {
					lastObsChestG = g
					lastObsChestVar = vCh
				}
			}
		}
	}

	private fun forecast(g: Int, destination: Forecast) {
		math.covariance(state, variance, reference)
		destination.save(g, state, variance)
	}

	/** One forward/backward recurrence serves both a single interval and a chain of
	 * gauge changes. A diagnostic pass excludes each sample from its own forecasts. */
	private fun sweep(head: Int, end: Int, diagnose: Boolean, anchors: Boolean, forward: Boolean = true) {
		if (forward) {
			if (anchors) initialize(w.span[head], head == 0) else state.clear()
			for (s in head until end) {
				val p = w.span[s]
				if (s != head) transport(p, true, anchors)
				for (g in p.g0 until p.g1) {
					w.check()
					if (g > p.g0) transition(g - 1)
					if (diagnose) forecast(g, past)
					assimilate(g)
					if (anchors) retainForward(g, p)
				}
				p.last.set(state)
			}
		}
		state.clear()
		for (s in end - 1 downTo head) {
			val p = w.span[s]
			if (s + 1 < end) transport(w.span[s + 1], false, anchors)
			for (g in p.g1 - 1 downTo p.g0) {
				w.check()
				if (g < p.g1 - 1) transition(g)
				if (diagnose) forecast(g, future)
				if (anchors && !diagnose) merge(g, true)
				assimilate(g)
			}
			if (!anchors) p.first.set(state)
		}
	}

	fun estimate(s: Int, second: Boolean) {
		val p = w.span[s]
		for (g in p.g0 until p.g1) {
			w.check()
			spatial(g)
			if (g > p.g0) {
				val rate = if (motion[g] || motion[g - 1]) ACTIVE_VAR else IDLE_VAR
				randomWalk.fill(rate * (w.timeGrid[g] - w.timeGrid[g - 1]), (g - 1) * 7, g * 7)
			}
		}
		sweep(s, s + 1, diagnose = second, anchors = true)
		if (second) {
			// A disturbance changes the random walk. Otherwise retain all forward work.
			sweep(s, s + 1, diagnose = false, anchors = true, forward = inflate(p))
		}
	}

	private fun confidence(g: Int, k: Int): Double {
		if (observed[g] and (1 shl k) == 0) return 0.0
		var value = if (k == 2) rootWeight[g] else 0.0
		for (e in edges) {
			if (k == parent[e] || k == child[e]) value += reliability[g * 7 + min(6, e)]
		}
		return value
	}

	private fun forecastChange(l: Int, h: Int, k: Int): Double {
		if (past.strength(l * 7 + k) <= 35f || future.strength(h * 7 + k) <= 35f) return Double.NaN
		return wrapDeg((future.yaw(h * 7 + k).toDouble() - past.yaw(l * 7 + k)) * RAD_TO_DEG)
	}

	private fun scoreShift(p: Span, g: Int, k: Int) {
		val l = max(p.g0, g - 4)
		val h = min(p.g1 - 1, g + 4)
		val self = forecastChange(l, h, k)
		val other = forecastChange(l, h, reference[k])
		if (!self.isFinite() || !other.isFinite()) return
		val change = wrapDeg(self - other)
		val elapsed = w.timeGrid[h] - w.timeGrid[l]
		val noise = past.variance(l * 7 + k) + future.variance(h * 7 + k) + 2.0 * ACTIVE_VAR * elapsed
		val z = abs(change) / max(2.0, sqrt(max(0.0, noise)) * RAD_TO_DEG)
		if (abs(change) < 4.5 || z < 2.15) return
		var n = 0
		for (j in 0..6) {
			if (j == 1 && w.result.topologyMode6T) continue
			val x = forecastChange(l, h, j)
			if (x.isFinite()) deviation[n++] = wrapDeg(x - other)
		}
		val center = if (n >= 3) IkMath.medianInPlace(deviation, n) else -other
		val local = wrapDeg(change - center)
		if (local * change > 0.0 && abs(local) >= abs(center)) {
			scores[g] = abs(change) * z
			shift[g] = change
		}
	}

	private fun increase(p: Span, g: Int, k: Int, width: Int, angle: Double) {
		val l = max(p.g0, g - width)
		val h = min(p.g1 - 2, g + width)
		val extra = sq(angle * DEG_TO_RAD) / (h - l + 1)
		for (t in l..h) randomWalk[t * 7 + k] += extra
	}

	private fun persistent(p: Span, g: Int, k: Int): Boolean {
		val other = reference[k]
		val mask = (1 shl k) or (1 shl other)
		var before = 0
		var after = 0
		for (i in max(p.g0, g - 28)..min(p.g1 - 1, g + 28)) {
			if (observed[i] and mask != mask || abs(g - i) < 6) continue
			val relative = wrapRad(local[i * 7 + k] - local[i * 7 + other]) * RAD_TO_DEG
			if (i < g) early[before++] = relative else late[after++] = relative
		}
		return before < 3 || after < 3 || abs(wrapDeg(IkMath.medianInPlace(early, before) - IkMath.medianInPlace(late, after))) >= 3.5
	}

	private fun transient(p: Span, g: Int, k: Int): Double {
		if (confidence(g, k) < sq(RAD_TO_DEG / 4.5)) return 0.0
		var before = 0
		var after = 0
		for (i in max(p.g0, g - 44)..min(p.g1 - 1, g + 44)) {
			if (abs(i - g) < 13 || confidence(i, k) < sq(RAD_TO_DEG / 5.5)) continue
			val x = local[i * 7 + k] * RAD_TO_DEG
			if (i < g) early[before++] = x else late[after++] = x
		}
		if (before < 5 || after < 5) return 0.0
		val left = IkMath.medianInPlace(early, before)
		val delta = wrapDeg(IkMath.medianInPlace(late, after) - left)
		if (abs(delta) >= 3.0) return 0.0
		val center = left + 0.5 * delta
		val excess = wrapDeg(local[g * 7 + k] * RAD_TO_DEG - center)
		if (abs(excess) < 5.5) return 0.0
		var count = 0
		for (i in max(p.g0, g - 5)..min(p.g1 - 1, g + 5)) {
			if (confidence(i, k) >= sq(RAD_TO_DEG / 5.0)) early[count++] = wrapDeg(local[i * 7 + k] * RAD_TO_DEG - center)
		}
		if (count < 7) return 0.0
		val median = IkMath.medianInPlace(early, count)
		return if (median * excess > 0.0 && abs(median) >= 5.0) max(6.0, abs(excess)) else 0.0
	}

	private fun inflate(p: Span): Boolean {
		if (p.g1 - p.g0 < 6) return false
		var changed = false
		for (k in 0..6) {
			if (k == 1 && w.result.topologyMode6T) continue
			scores.fill(0.0, p.g0, p.g1)
			var lastBump = -100
			for (g in p.g0 until p.g1) {
				if (g and 15 == 0) w.check()
				scoreShift(p, g, k)
				if (g - lastBump <= 16) continue
				val excess = transient(p, g, k)
				if (excess > 0.0) {
					increase(p, g, k, 8, excess)
					lastBump = g
					changed = true
				}
			}
			while (true) {
				w.check()
				var best = p.g0
				for (g in p.g0 until p.g1) if (scores[g] > scores[best]) best = g
				if (scores[best] == 0.0) break
				scores.fill(0.0, max(p.g0, best - 24), min(p.g1, best + 25))
				if (!persistent(p, best, k)) continue
				slips = slips or (1 shl k)
				if (k == 2) chestShift = max(chestShift, w.timeGrid[best])
				increase(p, best, k, 5, max(abs(shift[best]), 8.0))
				changed = true
			}
		}
		return changed
	}

	private fun continuity(s: Int) {
		val a = w.span[s - 1]
		val b = w.span[s]
		val elapsed = max(0.0, w.timeGrid[b.g0] - w.timeGrid[a.g1 - 1])
		val rate = if (motion[a.g1 - 1] || motion[b.g0]) ACTIVE_VAR else IDLE_VAR
		val process = sq(0.25 * DEG_TO_RAD) + rate * elapsed
		val latest = s == w.spans - 1
		math.covariance(a.last, early)
		math.covariance(b.first, late)
		for (k in 0..6) {
			val previous = max(0.0, 1.0 / early[k] - 1e-4)
			val current = max(0.0, 1.0 / late[k] - 1e-4)
			if (!latest && min(previous, current) < 10.0) {
				b.priorQ[k] = process
				continue
			}
			if (latest && current <= 1e-6) {
				b.priorQ[k] = SLIP_VAR
				continue
			}
			val error = wrapRad(a.last.yaw[k] - b.shift[k] - b.first.yaw[k])
			val noise = early[k] + late[k] + process
			val cauchy = 1.0 / (1.0 + sq(error / (3.0 * DEG_TO_RAD)))
			val robust = if (abs(error) > 2.2 * sqrt(noise)) sq(cauchy) else cauchy
			val odds = ln(0.04 / 0.96) +
				0.5 *
				(
					ln(noise / (noise + SLIP_VAR)) +
						sq(error) *
						(1.0 / noise - 1.0 / (noise + SLIP_VAR))
					)
			val smooth = 1.0 / (1.0 + exp(odds.coerceIn(-50.0, 50.0)))
			val q = min(SLIP_VAR, 1.0 / (smooth * robust / process + (1 - smooth) / SLIP_VAR))
			val alpha = current / (current + sq(RAD_TO_DEG / 10.0))
			val value = if (latest) {
				(early[k] * (alpha * q + (1 - alpha) * SLIP_VAR) + q * SLIP_VAR) /
					(early[k] + alpha * SLIP_VAR + (1 - alpha) * q)
			} else {
				q
			}
			b.priorQ[k] = value.coerceIn(process, max(process, SLIP_VAR))
		}
	}

	fun finish() {
		if (w.calibrated) {
			var head = 0
			while (head < w.spans) {
				var end = head + 1
				while (end < w.spans && w.span[end].yaw && w.span[end - 1].g1 > w.span[end - 1].g0 && w.span[end].g1 > w.span[end].g0) end++
				if (end > head + 1) {
					for (s in head + 1 until end) w.span[s].priorQ.fill(SLIP_VAR)
					for (pass in 0..1) {
						sweep(head, end, diagnose = false, anchors = false)
						for (s in head + 1 until end) continuity(s)
					}
					sweep(head, end, diagnose = false, anchors = true)
				}
				head = end
			}
		}
		if (outgoing.gauge >= 0) w.next.body.copyFrom(outgoing)
		state.set(publication)
		report(true)
		val tail = w.span[w.spans - 1]
		val slipT = max(w.next.shoulderSince, chestShift)
		if (lastObsChestG >= tail.g0 && lastObsChestG < tail.g1) {
			val tObs = w.timeGrid[lastObsChestG]
			if (tObs > slipT) {
				w.next.chestAnchorYaw = smoothed[lastObsChestG * 7 + 2]
				w.next.chestAnchorVar = max(sq(3.5 * DEG_TO_RAD), lastObsChestVar)
				w.next.chestAnchorTime = tObs
				w.next.chestAnchorGauge = tail.gauge
			}
		} else if (tail.anchor && w.next.chestAnchorGauge != tail.gauge && tail.start > slipT) {
			w.next.chestAnchorYaw = 0.0
			w.next.chestAnchorVar = sq(6.0 * DEG_TO_RAD)
			w.next.chestAnchorTime = tail.start
			w.next.chestAnchorGauge = tail.gauge
		}
	}

	private fun report(measured: Boolean) {
		val r = w.result
		val tail = w.span[w.spans - 1]
		state.retire(w.optical or if (r.topologyMode6T) 2 else 0)
		math.covariance(state, variance, ridge = sq(RAD_TO_DEG / 90.0))
		state.precision.copyInto(r.lsPub7x7)
		for (k in 0..6) {
			val bit = 1 shl k
			if ((k == 1 && r.topologyMode6T) || w.optical and bit != 0) continue
			r.psiBgDeg[k] = wrapDeg(state.yaw[k] * RAD_TO_DEG)
			r.sigmaBgDeg[k] = sqrt(variance[k]) * RAD_TO_DEG
			if (!measured) continue
			if (observed[publish] and bit != 0) {
				r.obsState[k] = OBS_OBSERVED
			} else if (canBridge[publish] && r.sigmaBgDeg[k] <= 6.0) {
				for (g in max(tail.g0, publish - 20)..min(tail.g1 - 1, publish + 20)) {
					if (observed[g] and bit != 0) {
						r.obsState[k] = OBS_BRIDGED
						break
					}
				}
			}
		}
	}
}

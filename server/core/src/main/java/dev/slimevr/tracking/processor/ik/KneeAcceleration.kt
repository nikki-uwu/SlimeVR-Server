package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.IkDefaults.RAD_TO_DEG
import dev.slimevr.tracking.processor.ik.IkMath.sq
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Causal change witness in fixed mounted sensor coordinates. Do not feed
 * heading, applied roll, skeleton geometry or fitted online straps into this
 * path. Estimate the two knee vectors from earlier, completed motion only.
 * On later blocks test transporting just one known vector according to the
 * observed change of gravity. Each block gets its own relative yaw.
 */
internal class KneeAcceleration(private val side: Int) {
	companion object {
		// Match the 50 Hz joint-acceleration comparison. A centered
		// 55 ms Gaussian and its matched second derivative suppress
		// sensor wobble. Discard edges so no future samples are read.
		private const val BIN_NS = 20_000_000L
		private const val GAP_NS = 150_000_000L
		private const val MAX_GAP_BINS = 7
		private const val BLOCK = 250
		private const val HALF = 15
		private const val N = 2 * HALF + 1
		private const val D = 24

		// Reserve two disjoint groups of three five-second bouts for
		// independent validation. The fit sees none of those inputs.
		private const val VALIDATION = 6

		// Retain at most 180 s. At least 12 informative preceding
		// blocks are needed to identify all six lever components.
		private const val HISTORY = 36
		private const val MIN_BLOCKS = 18
		private const val SIGMA = 0.055

		// Robust acceleration loss scale in m/s^2 for the knee fit.
		private const val DAMPING = 0.25
		private val g = DoubleArray(N)
		private val gdd = DoubleArray(N)

		init {
			for (i in 0 until N) g[i] = exp(-0.5 * sq((i - HALF) / (50 * SIGMA)))
			val sum = g.sum()
			for (i in 0 until N) {
				g[i] /= sum
				gdd[i] = g[i] * (sq((i - HALF) / (50 * SIGMA)) - 1) / sq(SIGMA)
			}
			val dc = gdd.sum()
			for (i in 0 until N) gdd[i] -= g[i] * dc
		}
	}

	private val knee = PairFit()
	private val sum = DoubleArray(D)
	private val bins = DoubleArray(N * D)
	private val real = BooleanArray(N)
	private val prevBin = DoubleArray(D)
	private val currBin = DoubleArray(D)
	private val f = DoubleArray(D)
	private var end = 0L
	private var count = 0
	private var bucket = 0
	private var run = 0
	private var hasPrev = false
	private var gapBins = 0
	private var lastThighStamp = 0L
	private var lastShinStamp = 0L
	private var n = 0
	private var next = 0
	private var stamp = 0L
	private val stance = IntArray(HISTORY)
	private val upper = DoubleArray(HISTORY)
	private val lower = DoubleArray(HISTORY)
	private var sumT = 0.0
	private var sumS = 0.0
	private var near = 0
	private var lastTick = 0L
	var time = 0L
		private set
	var carrier = 0
		private set
	var delta = 0.0
		private set
	var prior = 0.0
		private set
	var current = 0.0
		private set
	var decisions = 0L
		private set

	// Retain the last independent pre-change bracket only while its
	// correction is active. It cannot authorize further motion. A pure
	// room-yaw reset leaves these two local vectors unchanged.
	private var heldLink = 0
	private var heldDifferential = 0.0
	private val before = DoubleArray(7)
	var returning = false
		private set

	fun remember() {
		if (heldLink != 0 || carrier == 0) return
		heldLink = carrier
		heldDifferential = prior
		knee.y.copyInto(before)
	}

	fun clear() {
		heldLink = 0
		interrupt()
		n = 0
		next = 0
		lastTick = 0L
		decisions = 0L
	}

	fun interrupt() {
		if (end == 0L) return
		// No differential or horizontal cross-power across a reset.
		run = 0
		hasPrev = false
		gapBins = 0
		lastThighStamp = 0L
		lastShinStamp = 0L
		real.fill(false)
		count = 0
		end = 0L
		bucket = 0
		near = 0
		sumT = 0.0
		sumS = 0.0
		sum.fill(0.0)
		knee.reset()
		time = 0L
		carrier = 0
	}

	@JvmOverloads
	fun step(
		now: Long,
		r: DoubleArray,
		acc: DoubleArray?,
		upperHeld: Double = 0.0,
		lowerHeld: Double = 0.0,
		thighStampNs: Long = 0L,
		shinStampNs: Long = 0L,
	) {
		if (lastTick != 0L && (now < lastTick || now - lastTick > GAP_NS)) interrupt()
		lastTick = now
		if (end == 0L) end = now + BIN_NS
		while (now >= end) {
			finishBin()
			end += BIN_NS
		}
		if (acc == null) {
			count = -1
			lastThighStamp = 0L
			lastShinStamp = 0L
			carrier = 0
			time = 0L
		} else if (count >= 0) {
			if (thighStampNs != 0L &&
				shinStampNs != 0L &&
				(thighStampNs == lastThighStamp || shinStampNs == lastShinStamp)
			) {
				// Leave bin empty on repeated ZOH ticks so the 50 Hz bridge runs cleanly.
				return
			}
			for (p in 0..1) {
				val k = 3 + 2 * p + side
				val j = 12 * k
				val base = 12 * p
				val a2 = sq(acc[j]) + sq(acc[j + 1]) + sq(acc[j + 2])
				if (!a2.isFinite() || a2 > 4900.0) {
					count = -1
					break
				}
				for (i in 0..2) sum[base + i] += acc[j + i]
				for (i in 0..8) {
					val value = r[k * 9 + i]
					if (!value.isFinite()) count = -1
					sum[base + 3 + i] += value
				}
			}
			if (count >= 0) {
				count++
				if (thighStampNs != 0L && shinStampNs != 0L) {
					lastThighStamp = thighStampNs
					lastShinStamp = shinStampNs
				}
			}
		}
		// Defer a pending solve through any unusable sensor bin. It
		// cannot publish or grant authority on an unavailable tick.
		if (count < 0) {
			time = 0L
			carrier = 0
			return
		}
		if (knee.running) {
			knee.advance(n - VALIDATION)
			if (!knee.running && knee.usable) {
				val held = if (heldLink == 1) upperHeld else lowerHeld
				returning = heldLink != 0 && held != 0.0 && returned(held)
				if (returning) {
					carrier = heldLink
					time = stamp
				} else {
					observe()
					if (held == 0.0 && carrier != heldLink) heldLink = 0
				}
			}
		}
	}

	private fun returned(held: Double): Boolean {
		// Demand a return of the original near-extension difference
		// independently in both later bouts. No timed expiry or decay.
		for (half in 0..1) {
			var samples = 0
			var difference = 0.0
			for (j in 1..(VALIDATION / 2)) {
				val i = (next - half * (VALIDATION / 2) - j + HISTORY) % HISTORY
				difference += upper[i] - lower[i]
				samples += stance[i]
			}
			if (samples == 0 || abs(difference / samples - heldDifferential) > 3.0) return false
		}
		return knee.restored(next, before, heldLink, held)
	}

	// Reading this state never authorizes delivery. A new acceleration
	// solve is pending; reserve its preceding votes while it completes.
	fun pending() = count >= 0 && knee.running

	private val stamps = LongArray(HISTORY)

	private fun finishBin() {
		if (count < 0) {
			run = 0
			hasPrev = false
			gapBins = 0
			real[bucket % N] = false
		} else if (count == 0) {
			real[bucket % N] = false
			if (hasPrev && gapBins < MAX_GAP_BINS) {
				gapBins++
			} else {
				run = 0
				hasPrev = false
				gapBins = 0
			}
		} else {
			for (i in 0 until D) currBin[i] = sum[i] / count
			if (hasPrev && gapBins > 0) {
				// Linearly bridge short empty gaps (<= 140 ms, within GAP_NS)
				// so 50 Hz arrival jitter and brief drops do not reset the
				// 31-tap Gaussian window or inject ZOH spikes into gdd.
				val inv = 1.0 / (gapBins + 1)
				for (m in 1..gapBins) {
					val slotPos = bucket - gapBins - 1 + m
					val alpha = m * inv
					val slot = slotPos % N
					val p = slot * D
					for (i in 0 until D) bins[p + i] = prevBin[i] + alpha * (currBin[i] - prevBin[i])
					real[slot] = false
					if (++run >= N) accumulate(slotPos)
				}
			}
			val slot = bucket % N
			currBin.copyInto(bins, slot * D)
			currBin.copyInto(prevBin)
			real[slot] = true
			hasPrev = true
			gapBins = 0
			if (++run >= N) accumulate(bucket)
		}
		count = 0
		sum.fill(0.0)
		if (++bucket < BLOCK) return
		bucket = 0
		run = 0
		hasPrev = false
		gapBins = 0
		lastThighStamp = 0L
		lastShinStamp = 0L
		real.fill(false)
		stamp = end
		knee.close(next)
		stamps[next] = stamp
		stance[next] = near
		upper[next] = sumT
		lower[next] = sumS
		next = (next + 1) % HISTORY
		n = min(HISTORY, n + 1)
		while (n > 0 && stamp - stamps[(next - n + HISTORY) % HISTORY] >= HISTORY * BLOCK * BIN_NS) n--
		time = 0L
		carrier = 0
		near = 0
		sumT = 0.0
		sumS = 0.0
		if (n >= MIN_BLOCKS && knee.recent) knee.begin((next - n + HISTORY) % HISTORY)
	}

	private fun accumulate(pos: Int) {
		val center = (pos + 1 + HALF) % N
		if (!real[center]) return
		f.fill(0.0)
		for (i in 0 until N) {
			var j = ((pos + 1 + i) % N) * D
			for (p in 0..1) {
				val base = 12 * p
				for (k in 0..2) f[base + k] += g[i] * bins[j++]
				for (k in 3..11) f[base + k] += gdd[i] * bins[j++]
			}
		}
		knee.add(f)
		val j = center * D + 6
		val t = bins[j + 2]
		val s = bins[j + 14]
		// Same near-extension gauge used by the gravity fit.
		if (abs(t) < 0.23 && abs(s) < 0.23 && abs(t - s) < 0.24 && bins[j + 1] > 0.6 && bins[j + 13] > 0.6) {
			near++
			sumT += atan2(bins[j], bins[j + 1]) * RAD_TO_DEG
			sumS += atan2(bins[j + 12], bins[j + 13]) * RAD_TO_DEG
		}
	}

	// Only the change is observed. No prior at cold start, and never force
	// the first accepted physical motion to define the mounting zero.
	private fun observe() {
		if (knee.y[4] !in 0.15..0.65) return
		var nt = 0
		var nv = 0
		var a = 0.0
		var b = 0.0
		var c = 0.0
		var d = 0.0
		for (offset in 1..n) {
			val i = (next - offset + HISTORY) % HISTORY
			if (offset <= VALIDATION) {
				nv += stance[i]
				c += upper[i]
				d += lower[i]
			} else {
				nt += stance[i]
				a += upper[i]
				b += lower[i]
			}
		}
		if (nt == 0 || nv == 0) return
		val dt = c / nv - a / nt
		val ds = d / nv - b / nt
		prior = (a - b) / nt
		current = (c - d) / nv
		delta = dt - ds
		// The relative change must exceed the same uncertainty used
		// by the gravity fit. Check that the other board remained
		// compatible with its earlier inclination, then test both
		// carriers and HOLD on two disjoint groups of later motion.
		if (abs(delta) !in 3.0..14.0 || min(abs(ds), abs(dt)) > 3.0) return
		val candidate = if (abs(ds) > abs(dt)) 2 else 1
		if (!knee.confirm(next, candidate, delta)) return
		time = stamp
		carrier = candidate
		decisions++
	}

	private class PairFit {
		// Block-centered 12x12 Gram, unfolded into four symmetric matrices
		// (vertical, total, real and imaginary cross-power).
		private val data = DoubleArray(HISTORY * 196)
		private val raw = DoubleArray(144)
		private val mean = DoubleArray(12)
		private val row = DoubleArray(12)
		private val a = DoubleArray(36)
		private val m = DoubleArray(49)
		private val yawLoss = DoubleArray(36)
		private val nuisance = DoubleArray(6)
		private val b = DoubleArray(6)
		private val l = DoubleArray(36)
		private val tmp = DoubleArray(6)
		private var samples = 0
		private var iter = 0
		private var index = 0
		private var change = 0.0
		private var good = 0
		private var strength = 0.0
		var recent = false
		var running = false
		var usable = false
		val y = DoubleArray(7)
		fun reset() {
			running = false
			usable = false
			mean.fill(0.0)
			raw.fill(0.0)
			otherMean.fill(0.0)
			second.fill(0.0)
			both.fill(0.0)
			samples = 0
		}

		fun add(f: DoubleArray) {
			// Sum covariances for x/z self-powers, vertical and both horizontal
			// cross-powers. Remove each coordinate mean at the block boundary.
			for (axis in 0..2) {
				val i = axis * 4
				val p = 3 + axis * 3
				val q = 12 + 3 + axis * 3
				for (k in 0..2) {
					row[i + k] = f[p + k]
					other[i + k] = f[q + k]
				}
				row[i + 3] = f[axis]
				other[i + 3] = f[12 + axis]
			}
			for (i in 0..11) {
				mean[i] += row[i]
				otherMean[i] += other[i]
				val base = i / 4 * 4
				for (k in base until base + 4) {
					raw[i * 12 + k] += row[i] * row[k]
					second[i * 12 + k] += other[i] * other[k]
					both[i * 12 + k] += row[i] * other[k]
					if (base != 4) both[i * 12 + k + 8 - 2 * base] += row[i] * other[k + 8 - 2 * base]
				}
			}
			samples++
		}

		private val other = DoubleArray(12)
		private val otherMean = DoubleArray(12)
		private val second = DoubleArray(144)
		private val both = DoubleArray(144)

		private fun cov(raw: DoubleArray, u: DoubleArray, v: DoubleArray, i: Int, k: Int) = (raw[i * 12 + k] - u[i] * v[k] / samples) / BLOCK

		fun close(block: Int) {
			val base = block * 196
			data.fill(0.0, base, base + 196)
			if (samples >= 100) {
				for (i in 0..3) {
					val x = if (i == 3) 6 else i
					for (k in 0..3) {
						val z = if (k == 3) 6 else k
						val u = base + 7 * x + z
						val v = base + 7 * (i + 3) + k + 3
						val w = base + 7 * x + k + 3
						val p = base + 7 * (k + 3) + x
						for (a in 0..2) {
							val j = 4 * a
							val e = cov(raw, mean, mean, i + j, k + j)
							val f = cov(second, otherMean, otherMean, i + j, k + j)
							val c = cov(both, mean, otherMean, i + j, k + j)
							data[u + 49] += e
							data[v + 49] += f
							if (a == 1) {
								data[u] += e
								data[v] += f
								data[w] -= c
								data[p] -= c
								data[w + 49] -= c
								data[p + 49] -= c
							} else {
								val s = cov(both, mean, otherMean, i + j, k + 8 - j) * (1 - a)
								data[w + 98] += c
								data[p + 98] += c
								data[w + 147] += s
								data[p + 147] += s
							}
						}
					}
				}
			}
			reset()
			val t = base + 49
			var power = 0.0
			for (i in 0..5) power += data[t + i * 8]
			recent = data[t + 48] > sq(0.20) && power > 1.0
		}

		private var start = 0

		fun begin(first: Int) {
			start = first
			running = true
			usable = false
			index = 0
			iter = 0
			good = 0
			y.fill(0.0)
			y[6] = 1.0
			yawLoss.fill(0.0)
			a.fill(0.0)
			b.fill(0.0)
		}

		fun advance(n: Int) {
			if (!running) return
			val stop = min(n, index + 3)
			while (index < stop) contribute((start + index++) % HISTORY * 196)
			if (index < n) return
			if (good < 12 || !IkMath.solveSpdCholeskyInPlace(6, a, b, tmp, l, strictSpd = true)) {
				running = false
				return
			}
			change = 0.0
			for (i in 0..5) {
				change += sq(tmp[i] - y[i])
				y[i] = tmp[i]
			}
			index = 0
			iter++
			if (iter >= 12 || (iter > 5 && change < 1e-10)) {
				running = false
				// Profile the per-bout yaw also in the information check.
				// Otherwise a direction free to trade with yaw appears known.
				for (i in 0..35) a[i] -= yawLoss[i]
				if (!IkMath.solveSpdCholeskyInPlace(6, a, b, tmp, l, strictSpd = true)) return
				strength = 0.0
				for (i in 0..5) {
					b.fill(0.0)
					b[i] = 1.0
					if (!IkMath.solveFromCholeskyInPlace(6, l, b, tmp)) return
					strength += tmp[i]
				}
				// Refuse a poorly constrained direction, systematic
				// divergence or an implausibly distant fitted point.
				usable = strength > 0.0 &&
					strength < 0.20 &&
					change < 1e-5 &&
					sq(y[0]) + sq(y[1]) + sq(y[2]) < 0.64 &&
					sq(y[3]) + sq(y[4]) + sq(y[5]) < 0.64
				return
			}
			good = 0
			yawLoss.fill(0.0)
			a.fill(0.0)
			b.fill(0.0)
		}

		private fun quad(base: Int, data: DoubleArray, vector: DoubleArray = y): Double {
			var value = 0.0
			for (i in 0..6) {
				var s = 0.0
				for (k in 0..6) s += data[base + i * 7 + k] * vector[k]
				value += s * vector[i]
			}
			return value
		}

		private val first = DoubleArray(7)
		private val secondLink = DoubleArray(7)

		private fun transport(out: DoubleArray, off: Int, change: Double, input: DoubleArray = y) {
			input.copyInto(out)
			val c = kotlin.math.cos(change)
			val s = kotlin.math.sin(change)
			out[off] = input[off] * c - input[off + 1] * s
			out[off + 1] = input[off] * s + input[off + 1] * c
		}

		private fun error(base: Int, v: DoubleArray): Double {
			val c = quad(base + 98, data, v)
			val s = quad(base + 147, data, v)
			return max(0.0, quad(base + 49, data, v) - sqrt(sq(c) + sq(s)))
		}

		fun restored(next: Int, before: DoubleArray, link: Int, held: Double): Boolean {
			// Compare against the actual retained correction, not an
			// assumed full excursion. The other sensor could have moved
			// by the same angle, restoring the differential but not the
			// physical attachment. Neither alternative enters the fit.
			val off = if (link == 1) 0 else 3
			transport(first, off, held / RAD_TO_DEG, before)
			transport(secondLink, 3 - off, held / RAD_TO_DEG, first)
			return prefers(next, before, first, secondLink)
		}

		fun confirm(next: Int, carrier: Int, delta: Double): Boolean {
			// A positive measured change can be undone by a negative
			// rotation of the thigh vector or a positive one on the shin.
			transport(first, 0, -delta / RAD_TO_DEG)
			transport(secondLink, 3, delta / RAD_TO_DEG)
			return if (carrier == 1) prefers(next, first, y, secondLink) else prefers(next, secondLink, y, first)
		}

		private fun prefers(next: Int, choice: DoubleArray, other: DoubleArray, alternate: DoubleArray): Boolean {
			for (half in 0..1) {
				var usableBlocks = 0
				var gain = 0.0
				var separation = 0.0
				for (j in 1..(VALIDATION / 2)) {
					val offset = half * (VALIDATION / 2) + j
					val base = ((next - offset + HISTORY) % HISTORY) * 196
					if (data[base + 49 + 48] <= sq(0.20)) continue
					usableBlocks++
					val best = error(base, choice)
					gain += error(base, other) - best
					separation += error(base, alternate) - best
				}
				if (usableBlocks < 2 || gain <= 0.0 || separation <= 0.0) return false
			}
			return true
		}

		private fun contribute(base: Int) {
			if (data[base + 49 + 48] < 1e-6) return
			var scale = 0.0
			if (iter < 4) {
				System.arraycopy(data, base, m, 0, 49)
			} else {
				val c = quad(base + 98, data)
				val s = quad(base + 147, data)
				val norm = sqrt(sq(c) + sq(s))
				if (norm < 1e-12) return
				val re = c / norm
				val im = s / norm
				scale = 2.0 / norm
				for (i in 0..5) {
					var g = 0.0
					for (j in 0..6) {
						val h = base + 7 * i + j
						g += (re * data[h + 147] - im * data[h + 98]) * y[j]
					}
					nuisance[i] = g
				}
				for (i in 0..48) m[i] = data[base + 49 + i] - re * data[base + 98 + i] - im * data[base + 147 + i]
			}
			good++
			val e = max(0.0, quad(0, m))
			val weight = if (iter == 0) 1.0 else 1 / (1.0 + e / sq(DAMPING))
			for (i in 0..5) {
				for (k in 0..5) {
					a[i * 6 + k] += weight * m[i * 7 + k]
					yawLoss[i * 6 + k] += weight * scale * nuisance[i] * nuisance[k]
				}
				b[i] -= weight * m[i * 7 + 6]
			}
		}
	}
}

package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.IkDefaults.DEG_TO_RAD
import dev.slimevr.tracking.processor.ik.IkDefaults.RAD_TO_DEG
import dev.slimevr.tracking.processor.ik.IkMath.sq
import kotlin.math.abs
import kotlin.math.asin
import kotlin.math.atan2
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * A knee hinge gives two local X axes with the same dot product with up,
 * independent of room yaw. Bending changes how a local Z error on either
 * sensor projects onto this difference. Test each placement separately,
 * allowing the two twist terms to vary as nuisance parameters. If a
 * persistent anatomical offset explains the motion just as well, hold.
 *
 * The zero is the mounted sensor frame, not the first motion in this wear.
 * Rotation is applied once, downstream of heading. No room yaw or FK feeds
 * back into either leg, and the opposite leg supplies no evidence.
 */
internal class LegRollObserver {
	companion object {
		fun mask(side: Int) = 0x28 shl side
		private const val SAMPLE_NS = 100_000_000L
		private const val UPDATE_NS = 5_000_000_000L
		private const val HISTORY_NS = 240_000_000_000L
		private const val LIMIT = 1200

		// 10 Hz. Preserve the active snapshot across a complete five-second fit.
		private const val CAP = LIMIT + 64

		// Even with a second fit, 2 * 5 * ceil(1200 / 50) = 240 valid
		// pose ticks finish inside five seconds at 50 Hz.
		private const val CHUNK = 50
		private const val NOISE_DEG = 3.0
		private const val RIDGE = 0.25
		private const val MAX_ROLL = 14.0
	}

	private val leg = Array(2) { Fit(it) }

	fun cutBouts() {
		for (side in leg) side.motion.interrupt()
	}

	fun forgetAcceleration() {
		for (side in leg) side.motion.clear()
	}
	private var nextSample = 0L
	private var nextFit = 0L
	private var lastTick = 0L
	fun clear() {
		lastTick = 0L
		nextSample = 0L
		nextFit = 0L
		for (side in leg) side.clear()
	}

	fun clear(side: Int) = leg[side].clear()

	fun suspendEvidence() {
		for (side in leg) side.interrupt()
	}

	fun degrees(side: Int) = leg[side].servo.applied

	fun shinDegrees(side: Int) = leg[side].shinServo.applied

	fun step(now: Long, r: DoubleArray, valid: Boolean) = step(now, r, if (valid) 3 else 0)

	// A stalled server never plays back a burst of missed samples.
	fun step(now: Long, r: DoubleArray, fresh: Int) = step(now, r, fresh, null, 0)

	@JvmOverloads
	fun step(
		now: Long,
		r: DoubleArray,
		fresh: Int,
		acc: DoubleArray?,
		acceleration: Int,
		thighStampL: Long = 0L,
		shinStampL: Long = 0L,
		thighStampR: Long = 0L,
		shinStampR: Long = 0L,
	) {
		if (lastTick != 0L && now < lastTick) clear()
		if (now == lastTick) return
		val dt = if (lastTick == 0L) 0.0 else (now - lastTick) * 1e-9
		lastTick = now
		if (nextFit == 0L) nextFit = now + UPDATE_NS
		val sample = now >= nextSample
		val fit = now >= nextFit
		if (sample) nextSample = if (nextSample == 0L || now - nextSample >= SAMPLE_NS) now + SAMPLE_NS else nextSample + SAMPLE_NS
		if (fit) nextFit = if (now - nextFit >= UPDATE_NS) now + UPDATE_NS else nextFit + UPDATE_NS
		for (s in 0..1) {
			val side = leg[s]
			val j = 30 + 9 * s
			if (fresh and (1 shl s) == 0 || !validGravity(r, j) || !validGravity(r, j + 18)) {
				side.interrupt()
				continue
			}
			if (dt > 0.15) side.interrupt()
			if (acc != null) {
				side.motion.step(
					now,
					r,
					if (acceleration and (1 shl s) != 0) acc else null,
					side.servo.applied,
					side.shinServo.applied,
					if (s == 0) thighStampL else thighStampR,
					if (s == 0) shinStampL else shinStampR,
				)
			}
			if (sample) side.sample(now, r, j)
			if (fit) side.begin(now)
			side.tick(now, dt)
		}
	}

	private fun validGravity(r: DoubleArray, j: Int): Boolean {
		val n = sq(r[j]) + sq(r[j + 1]) + sq(r[j + 2])
		return abs(n - 1.0) <= 0.001
	}

	internal class Delivery {
		private var goal = 0.0
		private var candidate = 0.0
		private var prior = 0.0
		private var priorSample = 0L
		private var lastSample = 0L
		private var lastSupport = 0L
		var applied = 0.0
			private set

		// Forget pending evidence only. A committed goal retains its original
		// short lifetime unless a contrary accepted observation supersedes it.
		fun discardVotes() {
			priorSample = 0L
			lastSample = 0L
		}

		fun hold() {
			goal = applied
		}

		fun pending() = abs(goal - applied)

		fun clear() {
			discardVotes()
			lastSupport = 0L
			goal = 0.0
			applied = 0.0
		}

		fun tick(now: Long, dt: Double, share: Double = 1.0) {
			if (goal == applied || dt > 0.15 || now - lastSupport > 2L * UPDATE_NS) return
			// A fixed target, never an integrated rate. At most 0.5 deg/s.
			val delta = goal - applied
			applied += (delta * (1.0 - exp(-dt / 2.0))).coerceIn(-0.5 * dt * share, 0.5 * dt * share)
			if (abs(goal - applied) < 1e-6) applied = goal
		}

		fun offer(fitTime: Long, estimate: Double, oldest: Long, newest: Long) {
			// Require three agreeing fits. A failed gate supplies no vote.
			// One earlier vote may bridge a gap only while its last observation
			// remains inside the current (possibly split) fit. Always require
			// two consecutive fresh offers and use only the newest target.
			// Do not let a later wider fit revive a pre-split observation.
			if (lastSample != 0L && lastSample < oldest) discardVotes()
			if (lastSample != 0L && newest <= lastSample) return
			// A neutral reading cannot vote for the onset of a new slip.
			val sameDirection = estimate == 0.0 || (estimate * prior > 0.0 && estimate * candidate > 0.0)
			val confirmed = sameDirection &&
				priorSample >= oldest &&
				priorSample != 0L &&
				fitTime - lastSupport <= UPDATE_NS + SAMPLE_NS &&
				abs(estimate - candidate) <= NOISE_DEG &&
				abs(estimate - prior) <= NOISE_DEG &&
				abs(prior - candidate) <= NOISE_DEG
			prior = candidate
			priorSample = lastSample
			candidate = estimate
			lastSample = newest
			lastSupport = fitTime
			// Never refresh an old slew with a new, contradictory fit.
			val trim = applied != 0.0 && estimate * applied >= 0.0 && abs(estimate - applied) < 1.0
			goal = if (confirmed || trim) estimate else applied
		}
	}

	/**
	 * Independent motion sometimes distinguishes both coefficients. In a
	 * straight leg the two vertical projections are collinear. No ridge
	 * may create evidence there. Compare against both reduced fits and
	 * the competing anatomical offset using the very same weighted rows.
	 */
	private class PairProjection {
		private val gram = DoubleArray(16)
		private val rhs = DoubleArray(4)
		private val l = DoubleArray(16)
		private val x = DoubleArray(4)
		private val row = DoubleArray(4)
		var solved = false
			private set
		var cost = 0.0
			private set
		private var thighDistance = 0.0
		private var shinDistance = 0.0
		private var anatomyDistance = 0.0
		val thigh get() = atan2(x[0], 1.0) * RAD_TO_DEG
		val shank get() = -atan2(x[1], 1.0) * RAD_TO_DEG

		fun clear() {
			gram.fill(0.0)
			rhs.fill(0.0)
			cost = 0.0
			thighDistance = 0.0
			shinDistance = 0.0
			anatomyDistance = 0.0
		}

		fun add(t: Double, s: Double, u: Double, v: Double, d: Double, w: Double) {
			row[0] = t
			row[1] = s
			row[2] = u
			row[3] = v
			for (i in 0..3) {
				val a = w * row[i]
				rhs[i] += a * d
				for (j in 0..3) gram[4 * i + j] += a * row[j]
			}
		}

		fun solve() {
			solved = IkMath.solveSpdCholeskyInPlace(4, gram, rhs, x, l, strictSpd = true)
		}

		fun score(t: Double, s: Double, u: Double, v: Double, d: Double, w: Double, a: Double, b: Double, c: Double) {
			if (!solved) return
			val error = d - (t * x[0] + s * x[1] + u * x[2] + v * x[3])
			cost += w * sq(error)
			thighDistance += sq(w * (error - a))
			shinDistance += sq(w * (error - b))
			anatomyDistance += sq(w * (error - c))
		}

		fun beatsBoth(a: Double, b: Double, weight: Double): Boolean = solved && beats(a, thighDistance, cost / weight) && beats(b, shinDistance, cost / weight)

		private fun beats(other: Double, distance: Double, variance: Double) = other - cost > max(1e-10 * sq(DEG_TO_RAD), 4.0 * sqrt(distance * variance))

		fun supported(weight: Double, a: Double, b: Double, c: Double, upper: Double, lower: Double): Boolean {
			if (!solved || max(abs(x[2]), abs(x[3])) > 0.35) return false
			if (min(abs(thigh), abs(shank)) < 2.0 || max(abs(thigh), abs(shank)) > MAX_ROLL) return false
			if (max(abs(thigh - upper), abs(shank - lower)) > NOISE_DEG) return false
			if (abs(thigh - shank - (upper - lower)) > NOISE_DEG) return false
			val variance = cost / weight
			return variance <= sq(2.5 * DEG_TO_RAD) &&
				beats(a, thighDistance, variance) &&
				beats(b, shinDistance, variance) &&
				beats(c, anatomyDistance, variance)
		}
	}

	private class Fit(side: Int) {
		val motion = KneeAcceleration(side)
		private var corroborated = 0L
		private var lastMotion = 0L
		private val stamp = LongArray(CAP)
		private val y = DoubleArray(CAP)
		private val z = DoubleArray(CAP)
		private val v = DoubleArray(CAP)
		private val diff = DoubleArray(CAP)
		private val intercept = DoubleArray(CAP)
		private val shinY = DoubleArray(CAP)
		private val pairDelta = DoubleArray(CAP)
		private val localShin = DoubleArray(CAP)
		private val flags = IntArray(CAP)
		private val mat = DoubleArray(9)
		private val rhs = DoubleArray(3)
		private val b = DoubleArray(3)
		private val l = DoubleArray(9)
		private val altMat = DoubleArray(9)
		private val altRhs = DoubleArray(3)
		private val shinMat = DoubleArray(9)
		private val shinRhs = DoubleArray(3)
		private val shin = DoubleArray(3)
		private var shinSq = 0.0
		private var shinSeparation = 0.0
		private var shinSupport = 0.0
		private var straightDelta = 0.0
		private var straightWeight = 0.0
		private var straightShin = 0.0
		private val pair = PairProjection()
		private val natural = PairProjection()
		private var neutralDelta = Double.NaN
		private var neutralLower = Double.NaN
		private var firstThigh = 0.0
		private var firstShin = 0.0
		private var originalDelta = 0.0
		private var originalShank = 0.0
		private var swept = false
		private var freshStrokes = 0
		private var travel = 0.0
		private var head = 0
		private var size = 0
		private var end = 0
		private var pass = -1
		private var offset = 0
		private var used = 0
		private var fitTime = 0L
		private var flex = 0
		private var extend = 0
		private var neutralShin = 0
		private var neutralThigh = 0
		private var localCount = 0
		private var sumSq = 0.0
		private var sumW = 0.0
		private val alt = DoubleArray(3)
		private var altSq = 0.0
		private var separation = 0.0
		private var support = 0.0
		private var signedSum = 0.0
		private var partialW = 0.0
		private var partialSum = 0.0
		private var hasSplit = false
		private var refitting = false
		private var bestGain = 0.0
		private var newerRows = 0
		val servo = Delivery()
		val shinServo = Delivery()
		private var accepted = 0L
		private var moving = false
		private var lastSample = 0L
		private var phi = 0.0

		private fun discard() {
			servo.hold()
			shinServo.hold()
			servo.discardVotes()
			shinServo.discardVotes()
		}

		fun interrupt() {
			motion.interrupt()
			lastMotion = 0L
			if (lastSample == 0L) return
			moving = false
			travel = 0.0
			swept = false
			freshStrokes = 0
			lastSample = 0L
			pass = -1
			discard()
		}

		fun clear() {
			interrupt()
			head = 0
			size = 0
			accepted = 0L
			corroborated = 0L
			lastMotion = 0L
			motion.clear()
			neutralDelta = Double.NaN
			neutralLower = Double.NaN
			firstThigh = 0.0
			firstShin = 0.0
			originalDelta = 0.0
			originalShank = 0.0
			refitting = false
			servo.clear()
			shinServo.clear()
		}

		fun sample(now: Long, r: DoubleArray, j: Int) {
			val ft = r[j + 2]
			val fs = r[j + 20]
			val angle = RAD_TO_DEG * (asin(fs.coerceIn(-1.0, 1.0)) - asin(ft.coerceIn(-1.0, 1.0)))
			val interval = (now - lastSample) * 1e-9
			val speed = if (lastSample != 0L && interval > 0.0 && interval <= 0.25) (angle - phi) / interval else 0.0
			val delta = angle - phi
			// A reversal starts a new stroke. High angular speed in a tiny
			// arc is still jitter, even with a well-conditioned older fit.
			travel = if (speed == 0.0 || travel * delta < 0.0) 0.0 else travel + delta
			lastSample = now
			phi = angle
			// Static poses cannot vote. The low motion floor (0.2 degrees
			// per sample) is below the speeds used to certify both strokes.
			val usable = r[j + 1] > 0.6 && r[j + 19] > 0.6 && angle > -8.0 && angle < 55.0 && abs(speed) > 2.0
			// A repeated excursion beyond the measurement noise authorizes
			// a fresh vote. A tiny mid-flex oscillation does not.
			// A resolved swing travels outside the uncertainty of both
			// endpoints. Count its approach to extension as new motion.
			moving = usable && (abs(travel) > 3.0 * NOISE_DEG || (abs(angle) < 14.0 && abs(travel) > NOISE_DEG))
			if (usable && abs(travel) > 3.0 * NOISE_DEG) swept = true
			if (!usable) return
			stamp[head] = now
			y[head] = r[j + 1]
			shinY[head] = r[j + 19]
			z[head] = ft
			v[head] = -fs
			diff[head] = r[j] - r[j + 18]
			intercept[head] = sqrt(max(0.0, 1.0 - sq(r[j + 18])))
			var mask = 0
			if (angle > 18.0 && angle < 52.0) {
				if (speed > 20.0) mask = 1
				if (speed < -20.0) mask = 2
			}
			if (abs(ft) < 0.23 && abs(fs) < 0.23 && abs(angle) < 14.0) {
				val thigh = atan2(r[j], r[j + 1]) * RAD_TO_DEG
				val lower = atan2(r[j + 18], r[j + 19]) * RAD_TO_DEG
				pairDelta[head] = thigh - lower
				localShin[head] = lower
				mask = mask or 4
				if (abs(lower) < 3.5) mask = mask or 8
				if (abs(thigh) < 3.5) mask = mask or 16
			}
			freshStrokes = freshStrokes or mask
			flags[head] = mask
			head = (head + 1) % CAP
			if (size < LIMIT) size++
		}

		fun begin(now: Long) {
			// A split must be resolved by a successful recent fit. An
			// aborted or rejected refit cannot bridge a change of state.
			if (refitting) discard()
			pass = -1
			// A new fit can only be sponsored by a fresh bend and return.
			// Timestamp turnover, isolated jitter and pauses give no vote.
			val stroked = freshStrokes and 7 == 7 && swept
			// A quiet interval cannot carry old flexion evidence into a
			// new posture. Require a complete fresh cycle before resuming.
			if (!swept) freshStrokes = 0
			swept = false
			if (size < 100 || !stroked || lastSample == 0L || now - stamp[(head + CAP - 1) % CAP] > UPDATE_NS) {
				servo.hold()
				shinServo.hold()
				return
			}
			fitTime = now
			end = head
			refitting = false
			restart(size)
		}

		private fun restart(rows: Int) {
			hasSplit = false
			newerRows = 0
			bestGain = 0.0
			used = rows
			offset = 0
			pass = 0
			flex = 0
			extend = 0
			neutralShin = 0
			neutralThigh = 0
			localCount = 0
			shinSq = 0.0
			shinSeparation = 0.0
			shinSupport = 0.0
			straightDelta = 0.0
			straightWeight = 0.0
			straightShin = 0.0
			pair.clear()
			natural.clear()
			shinMat.fill(0.0)
			shinRhs.fill(0.0)
			sumSq = 0.0
			sumW = 0.0
			altSq = 0.0
			separation = 0.0
			support = 0.0
			signedSum = 0.0
			partialW = 0.0
			partialSum = 0.0
			mat.fill(0.0)
			rhs.fill(0.0)
			altMat.fill(0.0)
			altRhs.fill(0.0)
		}

		fun tick(now: Long, dt: Double) {
			if (corroborate(now)) {
				pass = -1
				refitting = false
			} else if (pass >= 0) {
				advance()
			}
			if (moving) {
				// Changing the carrier must not double the slew budget.
				val thigh = servo.pending()
				val total = thigh + shinServo.pending()
				if (total == 0.0) return
				val share = thigh / total
				servo.tick(now, dt, share)
				shinServo.tick(now, dt, 1.0 - share)
			}
		}

		// At short flexion the change of tibial twist with bending is
		// steepest, then flattens. Use a smooth quadratic of the
		// relative sagittal projection, with zero slope at full range.
		private fun screwHome(i: Int): Double {
			val flex = v[i] + z[i]
			return v[i] * flex * (2.0 + flex)
		}

		private fun advance() {
			val stop = min(used, offset + CHUNK)
			while (offset < stop) {
				val i = (end - 1 - offset + CAP) % CAP
				if (fitTime - stamp[i] > HISTORY_NS) {
					used = offset
					break
				}
				offset++
				if (pass == 0) admission(i)
				val error = if (pass == 0) 0.0 else diff[i] - (b[0] * y[i] + b[1] * z[i] + b[2] * v[i])
				val w = 1.0 / (1.0 + sq(error * RAD_TO_DEG / NOISE_DEG))
				if (pass < 3) {
					add(mat, rhs, i, y[i], w)
				} else if (pass == 3) {
					signedSum += w * error
					// Test the competing (anatomical) intercept using the same weights.
					add(altMat, altRhs, i, intercept[i], w)
					add(shinMat, shinRhs, i, shinY[i], w)
					pair.add(y[i], shinY[i], z[i], v[i], diff[i], w)
					// The shin can turn as the knee bends. Permit either sign
					// of twist change proportional to the flexion projection.
					natural.add(intercept[i], screwHome(i), z[i], v[i], diff[i], w)
					sumSq += w * sq(error)
					sumW += w
				} else {
					val alternative = diff[i] - (alt[0] * intercept[i] + alt[1] * z[i] + alt[2] * v[i])
					val lower = diff[i] - (shin[0] * shinY[i] + shin[1] * z[i] + shin[2] * v[i])
					if (flags[i] and 4 != 0) {
						// Independent of the choice of carrier. A flexion-dependent
						// regression cannot spend more differential than actually
						// seen near extension, where twist has least leverage.
						straightDelta += w * pairDelta[i]
						straightShin += w * localShin[i]
						straightWeight += w
						support += 1.0 / (1.0 + sq((pairDelta[i] - b[0] * RAD_TO_DEG) / NOISE_DEG))
						shinSupport += 1.0 / (1.0 + sq((pairDelta[i] - shin[0] * RAD_TO_DEG) / NOISE_DEG))
					}
					pair.score(y[i], shinY[i], z[i], v[i], diff[i], w, error, lower, alternative)
					natural.score(intercept[i], screwHome(i), z[i], v[i], diff[i], w, error, lower, alternative)
					shinSq += w * sq(lower)
					shinSeparation += sq(w * (alternative - lower))
					altSq += w * sq(alternative)
					separation += sq(w * (alternative - error))
					// A transition between two stable postures can favor the wrong
					// intercept in a single pooled fit. Compare the signed residual
					// of each side of a split using at least two seconds per side.
					partialW += w
					partialSum += w * error
					if (offset >= 20 && used - offset >= 20) {
						val recent = partialSum / partialW
						val previous = (signedSum - partialSum) / (sumW - partialW)
						val gap = abs(recent - previous)
						if (gap > 0.5 * NOISE_DEG * DEG_TO_RAD) hasSplit = true
						// Reduction of weighted squared error, times total weight.
						val gain = sq(gap) * partialW * (sumW - partialW)
						if (gain > bestGain) {
							bestGain = gain
							newerRows = offset
						}
					}
				}
			}
			if (offset < used) return
			offset = 0
			if (pass == 0 && !supported()) {
				discard()
				pass = -1
				return
			}
			if (pass == 3) {
				pair.solve()
				natural.solve()
				if (!solve(altMat, altRhs, alt) || !solve(shinMat, shinRhs, shin)) {
					discard()
					pass = -1
					return
				}
				pass++
				return
			}
			if (pass == 4) {
				pass = -1
				if (!hasSplit) {
					publish()
				} else if (!refitting && newerRows >= 100) {
					// Re-test the newer subset with the same admission checks.
					// Do not truncate the ring or discard the current correction.
					refitting = true
					restart(newerRows)
				} else {
					// An unresolved change is stronger than missing information.
					discard()
				}
				return
			}
			if (!solve(mat, rhs, b) || (pass == 2 && !pitchSpread())) {
				discard()
				pass = -1
				return
			}
			pass++
			mat.fill(0.0)
			rhs.fill(0.0)
		}

		private fun pitchSpread(): Boolean {
			val a = mat
			val det = a[0] * (a[4] * a[8] - sq(a[5])) - a[1] * (a[1] * a[8] - a[5] * a[2]) + a[2] * (a[1] * a[5] - a[4] * a[2])
			return det >= sq(0.05 * used) * a[0] * 0.05
		}

		private fun admission(i: Int) {
			val mask = flags[i]
			if (mask and 1 != 0) flex++
			if (mask and 2 != 0) extend++
			if (mask and 4 != 0) localCount++
			if (mask and 8 != 0) neutralShin++
			if (mask and 16 != 0) neutralThigh++
		}

		private fun supported() = used >= 100 && min(flex, extend) >= 5 && localCount >= 15

		private fun add(a: DoubleArray, q: DoubleArray, i: Int, x: Double, w: Double) {
			val u = z[i]
			val h = v[i]
			a[0] += w * x * x
			a[1] += w * x * u
			a[2] += w * x * h
			a[4] += w * u * u
			a[5] += w * u * h
			a[8] += w * h * h
			q[0] += w * x * diff[i]
			q[1] += w * u * diff[i]
			q[2] += w * h * diff[i]
		}

		private fun solve(a: DoubleArray, q: DoubleArray, out: DoubleArray): Boolean {
			a[3] = a[1]
			a[6] = a[2]
			a[7] = a[5]
			a[4] += RIDGE
			a[8] += RIDGE
			return IkMath.solveSpdCholeskyInPlace(3, a, q, out, l, strictSpd = true)
		}

		private fun supportedTilt(t: DoubleArray, cost: Double, distance: Double, weight: Double): Boolean {
			if (max(abs(t[1]), abs(t[2])) > 0.35 || abs(t[0]) > MAX_ROLL * DEG_TO_RAD) return false
			if (cost > sq(2.5 * DEG_TO_RAD) * sumW || weight < 0.4 * localCount) return false
			// Compare paired residuals, not nominally independent model costs.
			val margin = max(1e-10 * sq(DEG_TO_RAD), 4.0 * sqrt(distance * cost / sumW))
			return altSq - cost > margin && !natural.beatsBoth(sumSq, shinSq, sumW)
		}

		private fun target(tilt: Double): Double {
			// Natural knee alignment varies by a few degrees. Blend through
			// the noise band, then shrink according to the same uncertainty.
			val t = ((abs(tilt) - 2.0) / NOISE_DEG).coerceIn(0.0, 1.0)
			return tilt * t * t * (3.0 - 2.0 * t) * (sq(tilt) / (sq(tilt) + 4.0))
		}

		// A better fit from varying natural rotation cannot unwind a
		// still-present error. Require a measured change at extension,
		// or direct agreement of both link fits on a neutral placement.
		private fun returned(straight: Double, displaced: Boolean): Boolean {
			val noise = sq(2.5 * DEG_TO_RAD) * sumW
			if (max(sumSq, shinSq) < noise &&
				target(straight) == 0.0 &&
				target(b[0] * RAD_TO_DEG) == 0.0 &&
				target(shin[0] * RAD_TO_DEG) == 0.0
			) {
				return true
			}
			return displaced &&
				natural.beatsBoth(sumSq, shinSq, sumW) &&
				natural.cost < pair.cost &&
				natural.cost < noise
		}

		// If a formerly resolved placement fits the single-link evidence
		// better than shrinkage toward zero, preserve it. Losing support
		// for one tracker must not erase the other's independent estimate.
		private fun singleTarget(raw: Double, applied: Double): Double {
			val proposed = target(raw)
			return if (abs(applied) > abs(proposed) && abs(applied - raw) < abs(proposed - raw)) applied else proposed
		}

		// An acceleration witness measures a change relative to earlier
		// raw motion. Only an independently confirmed placement on the
		// other link can turn that into an absolute second adjustment.
		private fun corroborate(now: Long): Boolean {
			val t = motion.time
			if (t == 0L || now - t > UPDATE_NS) {
				if (lastMotion != 0L) {
					servo.hold()
					shinServo.hold()
					// When both block boundaries coincide, the old mixed
					// gravity fit can reject before the acceleration fit
					// finishes. Hold delivery, retaining only its votes.
					if (motion.pending()) return true
					lastMotion = 0L
				}
				return false
			}
			if (freshStrokes and 7 != 7) return false
			if (motion.returning) {
				if (lastMotion != t) {
					val link = if (motion.carrier == 1) servo else shinServo
					link.offer(t, 0.0, t - HISTORY_NS, t)
					lastMotion = t
				}
				return true
			}
			if (abs(motion.prior - originalDelta) > NOISE_DEG) return false
			if (motion.carrier == 2 && abs(firstThigh) > NOISE_DEG && firstShin == 0.0) {
				if (abs(servo.applied - firstThigh) > NOISE_DEG) return false
				val goal = firstThigh + motion.current
				if (abs(goal - motion.delta) > NOISE_DEG || abs(goal) > MAX_ROLL) return false
				if (lastMotion == t) return true
				servo.hold()
				shinServo.offer(t, goal, t - HISTORY_NS, t)
				motion.remember()
			} else if (motion.carrier == 1 && abs(firstShin) > NOISE_DEG && firstThigh == 0.0) {
				if (abs(shinServo.applied - firstShin) > NOISE_DEG) return false
				val goal = firstShin - motion.current
				if (abs(goal + motion.delta) > NOISE_DEG || abs(goal) > MAX_ROLL) return false
				if (lastMotion == t) return true
				shinServo.hold()
				servo.offer(t, goal, t - HISTORY_NS, t)
				motion.remember()
			} else {
				return false
			}
			lastMotion = t
			corroborated++
			return true
		}

		private fun publish() {
			// Spend the difference once. A near-extension pose alone is no
			// anchor. Require it to agree with the repeated dynamic fit and
			// the competing anatomy test. Ambiguous changes stay held.
			val thighOk = 2 * neutralShin > localCount && supportedTilt(b, sumSq, separation, support)
			val shinOk = 2 * neutralThigh > localCount && supportedTilt(shin, shinSq, shinSeparation, shinSupport)
			val straight = straightDelta / straightWeight
			val shank = straightShin / straightWeight
			// A repeated natural inclination is only a veto. Register it
			// when the natural flexion fit outperforms both isolated slips
			// and the free coupled fit.
			// Never declare arbitrary opening motion to be a valid zero.
			// A slight improvement over a noisy moving fit is not a
			// baseline. Require more explained variance than residual noise.
			if (neutralDelta.isNaN() &&
				servo.applied == 0.0 &&
				shinServo.applied == 0.0 &&
				2.0 * natural.cost < min(sumSq, shinSq) &&
				natural.beatsBoth(sumSq, shinSq, sumW) &&
				natural.cost < pair.cost &&
				natural.cost < sq(2.5 * DEG_TO_RAD) * sumW
			) {
				neutralDelta = straight
				neutralLower = shank
			}
			val bound = if (neutralDelta.isNaN()) abs(straight) else min(abs(straight), abs(straight - neutralDelta))
			val upper = singleTarget(-(b[0] * RAD_TO_DEG).coerceIn(-bound, bound), servo.applied)
			val lower = singleTarget((shin[0] * RAD_TO_DEG).coerceIn(-bound, bound), shinServo.applied)
			val oldest = stamp[(end - used + CAP) % CAP]
			val newest = stamp[(end - 1 + CAP) % CAP]
			val movedShin = neutralDelta.isNaN() || ((neutralLower - shank) * lower > 0.0 && abs(neutralLower - shank) > NOISE_DEG)
			val movedThigh = neutralDelta.isNaN() || ((neutralLower + neutralDelta - shank - straight) * upper > 0.0 && abs(neutralLower + neutralDelta - shank - straight) > NOISE_DEG)
			// The paired regression alone can misinterpret screw-home
			// rotation as a common tilt. Only use it to identify a later
			// change on a second sensor while an independently established
			// first sensor remains consistent with fresh motion.
			val anchored = (abs(firstThigh) > NOISE_DEG && abs(firstThigh + pair.thigh) < NOISE_DEG) ||
				(abs(firstShin) > NOISE_DEG && abs(firstShin + pair.shank) < NOISE_DEG)
			val displaced = abs(straight - originalDelta) >= 2.0
			val changed = displaced && abs(straight) > 0.5 * NOISE_DEG
			val beatsAnatomy = !natural.solved || pair.cost < natural.cost
			// A differential can disappear because the mate moved. Do not
			// unwind or reassign a supported angle on that evidence alone.
			val lowerChange = shank - originalShank
			val upperChange = straight - originalDelta + lowerChange
			val thighFixed = abs(firstThigh) < 2.0 ||
				abs(shank + straight) < NOISE_DEG ||
				(upperChange * firstThigh > 0.0 && abs(upperChange) > abs(lowerChange))
			val shinFixed = abs(firstShin) < 2.0 ||
				abs(shank) < NOISE_DEG ||
				(lowerChange * firstShin > 0.0 && abs(lowerChange) > abs(upperChange))
			if (anchored && changed && beatsAnatomy && pair.supported(sumW, sumSq, shinSq, altSq, shank + straight, shank)) {
				// Each local error beats the best fit with the other alone.
				// The two parameters already share one measured differential.
				servo.offer(fitTime, -pair.thigh, oldest, newest)
				shinServo.offer(fitTime, -pair.shank, oldest, newest)
			} else if (thighFixed && shinFixed && returned(straight, displaced)) {
				// A fresh sequence supports an unshifted anatomical model.
				firstThigh = 0.0
				firstShin = 0.0
				servo.offer(fitTime, 0.0, oldest, newest)
				shinServo.offer(fitTime, 0.0, oldest, newest)
			} else if (thighOk && movedThigh && shinFixed && !shinOk && upper * straight < 0.0) {
				servo.offer(fitTime, upper, oldest, newest)
				if (servo.pending() > 0.0) {
					firstThigh = upper
					firstShin = 0.0
					originalDelta = straight
					originalShank = shank
				}
				shinServo.offer(fitTime, 0.0, oldest, newest)
			} else if (shinOk && movedShin && thighFixed && !thighOk && lower * straight > 0.0) {
				shinServo.offer(fitTime, lower, oldest, newest)
				if (shinServo.pending() > 0.0) {
					firstShin = lower
					firstThigh = 0.0
					originalDelta = straight
					originalShank = shank
				}
				servo.offer(fitTime, 0.0, oldest, newest)
			} else {
				discard()
				return
			}
			accepted++
			refitting = false
		}
	}
}

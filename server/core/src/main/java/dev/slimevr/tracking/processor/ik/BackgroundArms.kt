package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.Companion.OBS_BRIDGED
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.Companion.OBS_OBSERVED
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.Companion.OBS_UNOBSERVABLE
import dev.slimevr.tracking.processor.ik.BodyHeading.Companion.ramp
import dev.slimevr.tracking.processor.ik.IkDefaults.DEG_TO_RAD
import dev.slimevr.tracking.processor.ik.IkDefaults.RAD_TO_DEG
import dev.slimevr.tracking.processor.ik.IkMath.medianInPlace
import dev.slimevr.tracking.processor.ik.IkMath.sq
import dev.slimevr.tracking.processor.ik.IkMath.wrapDeg
import dev.slimevr.tracking.processor.ik.IkMath.wrapRad
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.asin
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

internal const val GRIP_SCALE = 0.055
internal const val ARM_NOISE = 0.040
private const val MIN_RANGE_TILT = 22.0
private const val OK = 1 shl 30
private const val COLUMN = 3 * HALF
private const val FULL = 70.0 // 35% of 8 seconds at 25 Hz
private const val MIN_GRIP_ROWS = 10
private const val CLEAN_GRIP_BINS = 4
private const val MAX_GRIP_WEIGHT = 12.0

// When averaging independently fitted reset spans, a long gesture in one bin
// contributes at most one profile. A gesture crossing a bin edge can still count.
internal fun gripBinSupport(rows: Int) = min(1.0, rows.toDouble() / MIN_GRIP_ROWS)

// Confidence against the anatomical prior and the opposite hand depends on
// measured coverage. Use the same saturation as a range observation. Four
// full groups (the minimum group count for sharing) earn the full grip weight.
internal fun gripBinCoverage(rows: Int) = min(1.0, rows / FULL)

internal fun gripConfidence(coverage: Double, exit: Boolean): Double {
	if (coverage <= 0.0) return 0.0
	val weight = MAX_GRIP_WEIGHT * coverage / CLEAN_GRIP_BINS
	return if (exit) weight.coerceIn(0.25, 3.0) else weight.coerceIn(1.0, MAX_GRIP_WEIGHT)
}

/**
 * Eliminate one unknown grip displacement per eight-second interval. A hard window
 * boundary can bisect a useful change of arm direction. Average the retained
 * curvature over staggered starts without multiplying the amount of evidence.
 */
private class GripVariation {
	private var group = -1
	private var cross = 0.0
	private var weight = 0.0
	private var loss = 0.0

	fun reset() {
		group = -1
		cross = 0.0
		weight = 0.0
		loss = 0.0
	}

	fun add(interval: Int, slope: Double, w: Double) {
		if (group != interval) {
			loss = eliminated()
			group = interval
			cross = 0.0
			weight = 0.0
		}
		cross += w * slope
		weight += w
	}

	fun eliminated() = loss + if (weight > 1e-12) cross * cross / weight else 0.0
}

private class Side {
	val bins = Array(BINS) { ArmBin() }
	var size = 0
	var head = 0
	var clean = false
	val combined = DoubleArray(RADII)
	val exiting = DoubleArray(RADII)
	var weight = 0.0
	var exitWeight = 0.0
	var single = 0.0

	fun begin() {
		size = 0
		clean = false
		weight = 0.0
		exitWeight = 0.0
		single = 0.0
	}
}

/**
 * The shoulder, hand and upper-arm frame share a clock. Estimate a grip length for each
 * side first. Only the length evidence can be pooled, and only on compatible grips.
 * Distance supplies its own reference for learning humeral twist, never the reverse.
 */
internal class BackgroundArms(val w: BgWindow) {
	private val filter = w.filter
	private val mountFit = ShoulderMount(w)
	private val sides = Array(2) { Side() }
	private val heading = ArmHeading(w)
	private val guard = ArmAcquisitionGuard(this)
	private val v2 = BackgroundArmV2(w)
	private val variation = Array(8) { GripVariation() }
	private val pureOut = ArmDistribution()
	private val fusedOut = ArmDistribution()
	val selected = w.indices
	private val tmp = DoubleArray(256)
	private val distances = DoubleArray(256)
	private val score = DoubleArray(RADII)
	private val sumCurve = DoubleArray(RADII)
	private val subCurve = DoubleArray(RADII)
	private val terms = w.samples
	private val pose = DoubleArray(9)
	private val local = DoubleArray(9)
	private val beta = DoubleArray(256)
	private val planeWeight = DoubleArray(256)
	private val basis = DoubleArray(256 * 6)
	private val medians = DoubleArray(BINS)
	private var lower = 0.0
	private var width = 0.0
	private var globalInfo = 0.0
	private var independent = 0.0
	private var switched = false
	private var possible = false
	private var lyingMode = false
	private var lyingPubSec = 0.0
	private var lyingPressedUntilLeftSec = Double.NEGATIVE_INFINITY
	private var lyingPressedUntilRightSec = Double.NEGATIVE_INFINITY
	private var lyingLastMutedLeftJ = -1
	private var lyingLastMutedRightJ = -1
	private var side = 0
	val payloadBytes
		get() = mountFit.payloadBytes +
			sides.sumOf { it.combined.payloadBytes + it.exiting.payloadBytes } +
			heading.payloadBytes +
			guard.payloadBytes +
			v2.payloadBytes +
			pureOut.mass.payloadBytes +
			fusedOut.mass.payloadBytes +
			tmp.payloadBytes +
			distances.payloadBytes +
			score.payloadBytes +
			sumCurve.payloadBytes +
			subCurve.payloadBytes +
			pose.payloadBytes +
			local.payloadBytes +
			beta.payloadBytes +
			planeWeight.payloadBytes +
			basis.payloadBytes +
			medians.payloadBytes

	// Bit-packed per-side support in w.posture[0..HALF) (bit 0 = L, bit 1 = R),
	// disjoint from ArmAcquisitionGuard at w.posture[HALF..13260).
	private fun isEligible(j: Int): Boolean = (w.posture[j].toInt() and (1 shl side)) != 0

	private fun setEligible(j: Int, value: Boolean) {
		val bit = 1 shl side
		val cur = w.posture[j].toInt()
		w.posture[j] = (if (value) cur or bit else cur and bit.inv()).toShort()
	}

	private fun clearEligible() {
		val invBit = (1 shl side).inv()
		for (j in 0 until HALF) w.posture[j] = (w.posture[j].toInt() and invBit).toShort()
	}

	val upper get() = w.geometry.upper
	val forearm get() = w.geometry.lower
	val low get() = max(0.05, forearm - 0.06)
	private val sign get() = if (side == 0) -1.0 else 1.0
	private val handBase get() = side * COLUMN * 2
	private val jointBase get() = (2 + side) * COLUMN
	private val bins get() = sides[side].bins
	private val size get() = sides[side].size
	private fun pubTime() = if (lyingMode) lyingPubSec else w.result.tPubSec

	internal fun lyingPressedUntilSec(side: Int): Double = if (side == 0) lyingPressedUntilLeftSec else lyingPressedUntilRightSec

	internal fun resetLyingPress() {
		lyingPressedUntilLeftSec = Double.NEGATIVE_INFINITY
		lyingPressedUntilRightSec = Double.NEGATIVE_INFINITY
		lyingLastMutedLeftJ = -1
		lyingLastMutedRightJ = -1
	}

	fun hasAnyLiveArmController(): Boolean = available(0) || available(1)

	fun tailIsLying(tail: Span, nowSec: Double): Boolean {
		val yRef = w.lyingYRef()
		val tMin = max(tail.start, nowSec - 15.0)
		var validCount = 0
		var lieCount = 0
		for (i in tail.lo until tail.hi) {
			if (i and 255 == 0) w.check()
			if (w.time(i) < tMin) continue
			if (!w.valid(i, HMD or 4) || w.status[i] and BAD != 0) continue
			validCount++
			if (w.isLieSample(i, yRef)) lieCount++
		}
		return lieCount >= 25 && lieCount * 5 >= validCount * 4
	}

	private fun isLyingArmMuted(side: Int, j: Int): Boolean {
		val k3 = j * 3
		val b0x = w.b[k3].toDouble()
		val b0y = w.b[k3 + 1].toDouble()
		val b0z = w.b[k3 + 2].toDouble()
		val b1x = w.b[COLUMN + k3].toDouble()
		val b1z = w.b[COLUMN + k3 + 2].toDouble()
		val gChX = b0y
		val gChZ = b0z * b1x - b0x * b1z
		if (gChZ > 0.55) return true
		return if (side == 0) gChX > 0.35 else gChX < -0.35
	}

	// Body workspaces are released by this stage. a stores both filtered arm and
	// hand vectors. b holds the two chest columns and the two upper-arm hinge axes.
	private fun hand(j: Int, axis: Int) = w.a[handBase + j * 3 + axis].toDouble()
	private fun up(j: Int, axis: Int) = w.a[handBase + COLUMN + j * 3 + axis].toDouble()
	private fun neck(j: Int, axis: Int) = w.neck[j * 3 + axis].toDouble()
	private fun shoulder(j: Int, axis: Int, half: Double = width): Double {
		val k = j * 3 + axis
		return w.neck[k] + half * w.b[k] - w.geometry.drop * w.b[COLUMN + k]
	}
	private fun t(j: Int) = w.time(j * 2)
	private fun evidenceTime(j: Int): Double {
		val i = j * 2
		val seq = w.start + i - 1L
		return if (i > 0 && w.measured(i, HAND_CARRIED shl side)) {
			w.ring.t[index(seq)]
		} else {
			w.time(i)
		}
	}
	private fun tilt(j: Int) = terms[7 * j + 3].toDouble()
	private fun reach(j: Int) = terms[7 * j + 4].toDouble()
	private fun near(j: Int) = terms[7 * j + 5].toDouble()
	private fun far(j: Int) = terms[7 * j + 6].toDouble()

	fun separation(j: Int, co: Double, si: Double): Double {
		val i = j * 7
		return sqrt(max(1e-12, terms[i + 2] - 2 * upper * (terms[i] * co + terms[i + 1] * si)))
	}

	fun slope(j: Int, co: Double, si: Double, length: Double) = upper * (terms[7 * j] * si - terms[7 * j + 1] * co) / length

	fun relativePose(j: Int, out: DoubleArray) {
		val k = j * 3
		val x = hand(j, 0) - shoulder(j, 0)
		val y = hand(j, 1) - shoulder(j, 1)
		val z = hand(j, 2) - shoulder(j, 2)
		val a = w.b[k].toDouble()
		val b = w.b[k + 1].toDouble()
		val c = w.b[k + 2].toDouble()
		val d = w.b[COLUMN + k].toDouble()
		val e = w.b[COLUMN + k + 1].toDouble()
		val f = w.b[COLUMN + k + 2].toDouble()
		out[0] = a * x + b * y + c * z
		out[1] = d * x + e * y + f * z
		out[2] = (b * f - c * e) * x + (c * d - a * f) * y + (a * e - b * d) * z
	}

	private fun fitGrips(skipMask: Int = 0): Int {
		val r = w.result
		if (r.obsState[2] == 0 || r.sigmaBgDeg[2] > 15.0 || (!r.hasLeftArm && !r.hasRightArm)) return -1
		val left = (skipMask and 1) == 0 && available(0)
		val right = (skipMask and 2) == 0 && available(1)
		if (!left && !right) return -1
		sharedGeometry()
		var last = -1
		for (s in 0..1) {
			val item = sides[s]
			item.begin()
			if (if (s == 0) !left else !right) continue
			selectSide(s)
			prepare(item)
			if (item.size == 0) continue
			geometry(item)
			fitGrip(item)
			last = s
		}
		return last
	}

	fun estimate() {
		lyingMode = false
		val tail = if (w.spans > 0) w.span[w.spans - 1] else null
		var availMask = 0
		var v2Mask = 0
		if (tail != null) {
			for (s in 0..1) {
				if (available(s)) {
					availMask = availMask or (1 shl s)
					if (v2.hasRigidControllerStream(s, tail)) v2Mask = v2Mask or (1 shl s)
				}
			}
		}
		val legacyMask = availMask and v2Mask.inv()
		val last = if (legacyMask == 0) -1 else fitGrips(v2Mask)
		// Current profiles used the incoming prior. Advance it once to the
		// next window boundary even if no hand can publish on this solve.
		val elapsed = w.exit - w.next.armUntil
		if (elapsed > 0.0) {
			val decay = exp(ln(0.98) * elapsed / 30.0)
			for (arm in w.next.arms) {
				if (arm.weight == 0.0) continue
				arm.weight = DspFilters.flushDenormal(arm.weight * decay)
				for (i in arm.gripLoss.indices) arm.gripLoss[i] = if (arm.weight > 0.0) arm.gripLoss[i] * decay else 0.0
			}
		}
		w.next.armUntil = max(w.next.armUntil, w.exit)
		if (last != -1) {
			for (i in 0..1) {
				val s = last xor i
				if ((v2Mask and (1 shl s)) != 0 || sides[s].size == 0) continue
				selectSide(s)
				if (i == 1) geometry(sides[s])
				solveSide()
			}
		}
		// Maintain ShoulderMount parity when Arm v2 handles all available sides and live chest mount is absent.
		val r = w.result
		if (v2Mask != 0 &&
			legacyMask == 0 &&
			!w.chestMount.isFinite() &&
			r.obsState[2] != OBS_UNOBSERVABLE &&
			r.sigmaBgDeg[2] <= 15.0
		) {
			mountFit.estimate()
		}
		// Run Arm v2 after any legacy optical side finishes so shared scratch buffers never collide.
		if (tail != null) {
			for (s in 0..1) {
				if ((v2Mask and (1 shl s)) != 0) {
					v2.solveSide(s, tail, w.next.arms[s], w.result)
				}
			}
		}
	}

	fun estimateLying(tPub: Double) {
		resetLyingPress()
		val r = w.result
		if (!r.hasLeftArm && !r.hasRightArm) return
		val left = available(0)
		val right = available(1)
		if (!left && !right) return
		lyingMode = true
		lyingPubSec = tPub
		try {
			sharedGeometry()
			lyingPressedUntilLeftSec = if (lyingLastMutedLeftJ >= 0) t(lyingLastMutedLeftJ) else Double.NEGATIVE_INFINITY
			lyingPressedUntilRightSec = if (lyingLastMutedRightJ >= 0) t(lyingLastMutedRightJ) else Double.NEGATIVE_INFINITY
			var last = -1
			for (s in 0..1) {
				val item = sides[s]
				item.begin()
				if (if (s == 0) !left else !right) continue
				selectSide(s)
				prepare(item)
				if (item.size == 0) continue
				geometry(item)
				fitGrip(item)
				last = s
			}
			if (last == -1) return
			for (i in 0..1) {
				val s = last xor i
				if (sides[s].size == 0) continue
				selectSide(s)
				if (i == 1) geometry(sides[s])
				solveSide()
			}
		} finally {
			lyingMode = false
		}
	}

	private fun available(s: Int): Boolean {
		if (w.optical and (128 shl s) != 0) return false
		if ((s == 0 && !w.result.hasLeftArm) || (s == 1 && !w.result.hasRightArm)) return false
		val mask = (128 shl s) or (HAND shl s)
		for (i in 0 until w.n) {
			if (i and 255 == 0) w.check()
			if (w.valid(i, mask) && w.status[i] and (FROZEN shl s) == 0) return true
		}
		return false
	}

	private fun selectSide(s: Int) {
		side = s
		width = sign * 0.5 * w.geometry.width
		lower = forearm + 0.095
	}

	private fun sharedGeometry() {
		val estimate = if (lyingMode) {
			if (w.next.shoulderMount.isFinite()) w.next.shoulderMount else w.chestMount
		} else {
			mountFit.estimate()
		}
		val mount = if (estimate.isFinite()) estimate else 0.0
		val cm = cos(mount)
		val sm = sin(mount)
		val firstSpan = if (lyingMode) w.spans - 1 else 0
		for (s in firstSpan until w.spans) {
			val p = w.span[s]
			if (p.hi - p.lo < 25) continue
			filter.runs(p, HMD or 4) {
				for (axis in 0..2) {
					filter.load { w.neckPoint(it, axis) }
					filter.butter(4.0)
					filter.decimate(0) { _, j, value -> w.neck[j * 3 + axis] = value.toFloat() }
				}
				// Raw-gauge yaw acts on the left. The inverse local mount acts on the right.
				for (col in 0..1) {
					for (axis in 0..2) {
						filter.load {
							if (axis == 1) {
								chest(it, col, 1, cm, sm)
							} else {
								val angle = w.body.chestYawAt(p, w.time(it), lyingMode)
								val x = chest(it, col, 0, cm, sm)
								val z = chest(it, col, 2, cm, sm)
								if (axis == 0) cos(angle) * x + sin(angle) * z else cos(angle) * z - sin(angle) * x
							}
						}
						filter.butter(4.0)
						filter.decimate(0) { _, j, value -> w.b[col * COLUMN + j * 3 + axis] = value.toFloat() }
					}
				}
				if (lyingMode && s == w.spans - 1) {
					var i = filter.first + (filter.first and 1)
					while (i < filter.end) {
						val j = i / 2
						if (w.status[i] and BAD == 0) {
							if (isLyingArmMuted(0, j)) lyingLastMutedLeftJ = j
							if (isLyingArmMuted(1, j)) lyingLastMutedRightJ = j
						}
						i += 2
					}
				}
			}
		}
	}

	private fun chest(i: Int, col: Int, axis: Int, c: Double, s: Double) = if (col == 1) w.element(i, 2, axis * 3 + 1) else c * w.element(i, 2, axis * 3) + s * w.element(i, 2, axis * 3 + 2)

	private fun prepare(item: Side) {
		val mask = 128 shl side
		val head: Int
		if (lyingMode) {
			head = w.spans - 1
			item.head = head
		} else {
			var h = w.spans - 1
			while (h > 0 && w.span[h].yaw && w.span[h].transport and mask != 0) h--
			head = h
			item.head = head
			val prior = w.next.arms[side]
			val headGauge = w.span[head].gauge
			if (head > 0 && prior.gauge != headGauge) prior.clear()
			prior.gauge = headGauge
		}
		clearEligible()
		val yRef = if (lyingMode) w.lyingYRef() else 0.0
		for (s in head until w.spans) {
			val p = w.span[s]
			if (p.hi - p.lo < 25) continue
			clean(p)
			filter.runs(p, OK) {
				if (filter.end - filter.first >= 25) {
					for (axis in 0..2) {
						filter.load { w.ring.hand[side][w.slot(it) * 3 + axis].toDouble() }
						filter.butter(4.0)
						filter.decimate(0) { i, j, value ->
							w.a[handBase + j * 3 + axis] = value.toFloat()
							val st = w.status[i]
							setEligible(
								j,
								w.measured(i, HMD or 4 or mask or (HAND shl side)) &&
									if (lyingMode) {
										st and (BAD or KNEEL) == 0 && w.isLieSample(i, yRef)
									} else {
										st and (BAD or LIE or SIT or KNEEL) == 0
									},
							)
						}
					}
				}
			}
			filter.runs(p, mask) {
				for (axis in 0..2) {
					for (col in 0..1) {
						val off = if (col == 1) handBase + COLUMN else jointBase
						filter.load { w.element(it, side + 7, axis * 3 + col) }
						filter.butter(4.0)
						filter.decimate(0) { _, j, value ->
							if (col == 1) w.a[off + j * 3 + axis] = value.toFloat() else w.b[off + j * 3 + axis] = value.toFloat()
						}
					}
				}
			}
			makeBins(p, s, item)
		}
	}

	private fun clean(p: Span) {
		val valid = HMD or 4 or (128 shl side) or (HAND shl side)
		var prev = false
		var spoiled = -1
		for (i in p.lo until p.hi) {
			if (i and 255 == 0) w.check()
			val bits = w.status[i] and OK.inv()
			val ok = bits and valid == valid && bits and (FROZEN shl side) == 0 && w.time(i) > w.next.shoulderSince
			if ((i > p.lo && prev != ok) || bits and ((JUMP shl side) or CUT) != 0) {
				for (j in max(p.lo, i - EDGE_PAD) until i) w.status[j] = w.status[j] and OK.inv()
				spoiled = i + EDGE_PAD
			}
			w.status[i] = if (ok && i > spoiled) bits or OK else bits
			prev = ok
		}
	}

	/** Align the outgoing boundary by sample time. A partial bin never appears in
	 * both the prior and the next window. */
	private fun makeBins(p: Span, s: Int, item: Side) {
		val duration = p.stop - p.start
		// Two equal groups per 15-second stride. This preserves the same group
		// boundaries across successive windows without reassigning samples.
		val step = BackgroundReferenceEstimator.STRIDE_S / 2
		val count = max(1, ceil(duration / step).toInt())
		var start = p.start
		var cursor = (p.lo + 1) / 2
		val end = (p.hi + 1) / 2
		for (m in 1..count) {
			val bin = item.bins[item.size++]
			var stop = if (m == count) p.stop else p.start + m * step
			if (m < count && abs(stop - w.exit) < step / 2) stop = w.exit
			bin.span = s
			bin.time = 0.5 * (start + stop)
			bin.stop = stop
			bin.lo = cursor
			while (cursor < end && (m == count || t(cursor) < stop)) cursor++
			bin.hi = cursor
			start = stop
		}
	}

	private fun geometry(item: Side) {
		val limit = min(1.10, upper + forearm + 0.25)
		val neckMax = max(1.45, abs(width) + w.geometry.drop + upper + forearm + 0.40)
		val cutJ = if (lyingMode) {
			val lastMuted = if (side == 0) lyingLastMutedLeftJ else lyingLastMutedRightJ
			if (lastMuted >= 0) lastMuted + EDGE_PAD / 2 else -1
		} else {
			-1
		}
		for (m in 0 until item.size) {
			val bin = item.bins[m]
			var last = -1
			for (j in bin.lo until bin.hi) {
				if (j and 63 == 0) w.check()
				if (!isEligible(j)) continue
				setEligible(j, false)
				if (j <= cutJ) continue
				if (lyingMode && isLyingArmMuted(side, j)) continue
				var neckDist = 0.0
				var delta = 0.0
				for (d in 0..2) {
					neckDist += sq(hand(j, d) - neck(j, d))
					if (last >= 0) delta += sq(hand(j, d) - hand(last, d))
				}
				if (neckDist > sq(neckMax)) continue
				val x = hand(j, 0) - shoulder(j, 0)
				val y = hand(j, 1) - shoulder(j, 1)
				val z = hand(j, 2) - shoulder(j, 2)
				val r2 = x * x + y * y + z * z
				if (r2 < 0.01 || r2 > limit * limit) continue
				val dt = if (last < 0) 0.0 else t(j) - t(last)
				last = j
				if (dt > 1e-4 && dt <= 0.25 && delta > sq(4.5 * dt)) continue
				val norm = sqrt(sq(up(j, 0)) + sq(up(j, 1)) + sq(up(j, 2)))
				if (!(norm > 1e-6)) continue
				val ux = up(j, 0) / norm
				val uy = up(j, 1) / norm
				val uz = up(j, 2) / norm
				val a = -x * ux - z * uz
				val b = z * ux - x * uz
				val c = r2 + upper * upper + 2.0 * upper * y * uy
				val amp = 2.0 * upper * sqrt(a * a + b * b)
				val index = j * 7
				terms[index] = a.toFloat()
				terms[index + 1] = b.toFloat()
				terms[index + 2] = c.toFloat()
				terms[index + 3] = (acos(uy.coerceIn(-1.0, 1.0)) * RAD_TO_DEG).toFloat()
				terms[index + 4] = sqrt(r2).toFloat()
				terms[index + 5] = sqrt(max(1e-12, c - amp)).toFloat()
				terms[index + 6] = sqrt(max(1e-12, c + amp)).toFloat()
				setEligible(j, true)
			}
			bin.spread = spread(bin)
		}
	}

	private fun motion(j: Int, k: Int, slot: Int): Double {
		w.matrix(2 * j, slot, pose)
		w.matrix(2 * k, slot, local)
		return IkMath.angSpeedDegFlat(pose, 0, local, 0, 1.0)
	}

	// Desk rests and incoherent IMU/optical motion compromise both channels.
	private fun plausible(count: Int): Boolean {
		var i = 0
		while (i < count) {
			val j = selected[i]
			var end = i + 1
			while (end < count && t(selected[end]) - t(j) < 1.5) end++
			if (end < count && end - i >= 10) {
				var still = true
				var travel = 0.0
				for (d in 0..2) {
					var lo = Double.POSITIVE_INFINITY
					var hi = Double.NEGATIVE_INFINITY
					for (k in i..end) {
						val v = hand(selected[k], d)
						lo = min(lo, v)
						hi = max(hi, v)
					}
					if (hi - lo >= 0.002) still = false
					travel += sq(neck(j, d) - neck(selected[end], d))
				}
				if (still && (travel > sq(0.03) || motion(j, selected[end], 7 + side) > 10)) return false
			}
			i += 10
		}
		i = 0
		while (i < count) {
			val j = selected[i]
			var end = i + 1
			while (end < count && t(selected[end]) - t(j) < 2.0) end++
			if (end < count && end - i >= 8) {
				val h = selected[end]
				var travel = 0.0
				for (d in 0..2) travel += sq(hand(h, d) - neck(h, d) - hand(j, d) + neck(j, d))
				if (travel >= sq(0.08) && motion(j, h, 7 + side) < 4.0) {
					var moves = false
					var k = i + 1
					while (k <= end) {
						val a = selected[k - 1]
						val b = selected[k]
						val dt = t(b) - t(a)
						if (dt > 1e-4 && dt <= 0.25 && max(motion(a, b, 7 + side), motion(a, b, 2)) >= 8.0 * dt) {
							moves = true
							break
						}
						k += 2
					}
					if (!moves) return false
				}
			}
			i += 12
		}
		return true
	}

	private fun spread(bin: ArmBin): Double {
		w.check()
		var count = 0
		for (j in bin.lo until bin.hi) if (isEligible(j)) selected[count++] = j
		if (count < 5) return 0.0
		var world = 0.0
		var relative = 0.0
		for (axis in 0..2) {
			var sumWorld = 0.0
			var sumRel = 0.0
			for (i in 0 until count) {
				val j = selected[i]
				val h = hand(j, axis)
				val r = h - neck(j, axis)
				sumWorld += h
				sumRel += r
				world += h * h
				relative += r * r
			}
			world -= sumWorld * sumWorld / count
			relative -= sumRel * sumRel / count
		}
		val variance = min(world, relative) / count
		return if (variance >= sq(0.015) && plausible(count)) sqrt(variance) else 0.0
	}

	private fun reachLimit(d: Double) = sqrt(sq(upper) + sq(d) + 2 * upper * d * cos(40 * DEG_TO_RAD))

	fun select(bin: ArmBin, dest: IntArray): Int {
		val d = bin.radius
		val maximum = reachLimit(d)
		val minimum = max(0.10, abs(upper - d) + 0.04)
		var count = 0
		for (j in bin.lo until bin.hi) {
			if (!isEligible(j) || tilt(j) < MIN_RANGE_TILT || reach(j) !in minimum..maximum) continue
			if (far(j) - near(j) >= 0.08 && near(j) <= d + 0.03 && far(j) >= d - 0.03) dest[count++] = j
		}
		return count
	}

	private fun sample(count: Int): Int {
		val stride = max(1, count / 60)
		val n = (count + stride - 1) / stride
		for (i in 0 until n) selected[i] = selected[i * stride]
		return n
	}

	fun gripPrior(radius: Double, switch: Boolean): Double {
		val delta = radius - forearm
		return min(0.5 * sq((delta - 0.095) / 0.025), 0.5 * sq((delta - 0.015) / 0.025) + if (switch) 0.0 else 2.5)
	}

	private fun radius(i: Int) = low + i * 0.01

	private fun minimum(loss: DoubleArray): Double {
		var best = 0
		for (i in 1 until RADII) if (loss[i] < loss[best]) best = i
		if (best == 0 || best == RADII - 1) return radius(best)
		val a = loss[best - 1]
		val b = loss[best]
		val c = loss[best + 1]
		val curvature = a - 2 * b + c
		val step = if (curvature > 1e-12) (0.5 * (a - c) / curvature).coerceIn(-0.5, 0.5) else 0.0
		return (radius(best) + step * 0.01).coerceIn(low, forearm + 0.145)
	}

	/** One distance evaluation per angle and pose across all trial grip radii. */
	private fun profile(start: Int, n: Int) {
		val step = max(1, n / 150)
		val count = min(256, (n + step - 1) / step)
		subCurve.fill(Double.POSITIVE_INFINITY)
		for (sample in 0 until CELLS / 2) {
			val k = 2 * sample
			w.check()
			for (i in 0 until count) distances[i] = separation(selected[start + i * step], armCos[k], armSin[k])
			for (h in 0 until RADII) {
				if (h and 3 == 0) w.check()
				val r = radius(h)
				var loss = 0.0
				for (j in 0 until count) loss += ln(1.0 + sq((distances[j] - r) / GRIP_SCALE))
				subCurve[h] = min(subCurve[h], sq(GRIP_SCALE) * loss / count)
			}
		}
	}

	private fun gripCurve(from: Int, to: Int, clean: Boolean, exit: Boolean, out: DoubleArray): Double {
		val lo = max(0.10, abs(upper - forearm) + 0.04)
		val hi = reachLimit(lower)
		var count = 0
		var start = 0
		var spanWeight = 0.0
		var spanCoverage = 0.0
		var totalWeight = 0.0
		var coverage = 0.0
		sumCurve.fill(0.0)
		for (m in from until to) {
			w.check()
			val bin = bins[m]
			if (!clean || bin.spread >= 0.04) {
				val first = count
				for (j in bin.lo until bin.hi) {
					if (!isEligible(j) || (exit && (t(j) < w.next.armUntil || t(j) >= w.exit))) continue
					if (tilt(j) >= MIN_RANGE_TILT && reach(j) in lo..hi && far(j) - near(j) >= 0.08) selected[count++] = j
				}
				spanWeight += gripBinSupport(count - first)
				spanCoverage += gripBinCoverage(count - first)
			}
			if (m + 1 < to && bins[m + 1].span == bin.span) continue
			if (count - start >= MIN_GRIP_ROWS) {
				profile(start, count - start)
				totalWeight += spanWeight
				coverage += spanCoverage
				for (h in 0 until RADII) sumCurve[h] += spanWeight * subCurve[h]
			}
			start = count
			spanWeight = 0.0
			spanCoverage = 0.0
		}
		if (count < 15 || totalWeight == 0.0) return 0.0
		for (h in 0 until RADII) out[h] = sumCurve[h] / totalWeight
		return gripConfidence(coverage, exit)
	}

	private fun regularize(loss: DoubleArray, total: Double, alternative: Boolean = false): Double {
		val scale = (if (alternative) 0.5 else 2.0) * sq(ARM_NOISE) / max(1.0, total)
		for (i in 0 until RADII) score[i] = loss[i] / total + scale * gripPrior(radius(i), alternative)
		return minimum(score)
	}

	private fun fitGrip(item: Side) {
		val history = w.next.arms[side]
		var weight = gripCurve(0, size, true, false, item.combined)
		if (weight > 0.0) {
			var clean = 0
			for (m in 0 until size) if (bins[m].spread >= 0.04) clean++
			item.clean = clean >= CLEAN_GRIP_BINS
			if (!lyingMode && w.exit > max(w.time(0), w.next.armUntil) + 1.0) {
				item.exitWeight = gripCurve(0, size, true, true, item.exiting)
			}
		} else {
			weight = gripCurve(0, size, false, false, item.combined)
		}
		if (weight == 0.0) item.combined.fill(0.0)
		for (i in 0 until RADII) item.combined[i] *= weight
		if (!lyingMode && history.weight > 0.5 && weight >= 6.0) {
			val current = regularize(item.combined, weight)
			if (abs(current - minimum(history.gripLoss)) > 0.055) {
				history.weight = 0.0
				history.gripLoss.fill(0.0)
			}
		}
		for (i in 0 until RADII) item.combined[i] += history.gripLoss[i]
		item.weight = weight + history.weight
		item.single = when {
			item.weight > 0.0 -> regularize(item.combined, item.weight)
			history.radius > 0.0 -> history.radius
			else -> lower
		}
	}

	private fun pooledRadius(): Double {
		val item = sides[side]
		val other = sides[1 - side]
		if (!item.clean || !other.clean || abs(item.single - other.single) > 0.035 || other.weight < 1.0) return item.single
		for (i in 0 until RADII) sumCurve[i] = item.combined[i] + 0.5 * other.combined[i]
		return regularize(sumCurve, item.weight + 0.5 * other.weight)
	}

	private fun updateGrip(history: ArmPrior, radius: Double) {
		history.radius = radius
		val item = sides[side]
		if (switched) {
			history.weight = 0.0
			history.gripLoss.fill(0.0)
		} else if (item.exitWeight > 0.0) {
			val weight = history.weight + item.exitWeight
			val cap = min(1.0, 24.0 / weight)
			for (i in 0 until RADII) {
				history.gripLoss[i] = cap * (history.gripLoss[i] + item.exitWeight * item.exiting[i])
			}
			history.weight = min(weight, 24.0)
		}
	}

	private fun swapped(n: Int, radius: Double, crossCheck: Boolean): Boolean {
		val other = 1 - side
		var valid = 0
		var closer = 0
		for (i in 0 until n) {
			val j = selected[i]
			if (!otherValid(j, other)) continue
			valid++
			var distance = 0.0
			for (axis in 0..2) distance += sq(hand(j, axis) - shoulder(j, axis, -width))
			if (reach(j) > sqrt(distance) + 0.15) closer++
		}
		if (valid < 5) return false
		if (10 * closer >= 6 * valid) return true
		if (!crossCheck) return false
		for (sample in 0 until CELLS / 4) {
			val k = 4 * sample
			w.check()
			var count = 0
			for (i in 0 until n) {
				val j = selected[i]
				if (!otherValid(j, other)) continue
				val h = w.ring.hand[other]
				val a = w.slot(j * 2) * 3
				val x = up(j, 0)
				val y = up(j, 1)
				val z = up(j, 2)
				val u = upper / max(1e-6, sqrt(x * x + y * y + z * z))
				val dx = h[a] - shoulder(j, 0) + u * (armCos[k] * x + armSin[k] * z)
				val dy = h[a + 1] - shoulder(j, 1) + u * y
				val dz = h[a + 2] - shoulder(j, 2) + u * (armCos[k] * z - armSin[k] * x)
				tmp[count++] = abs(sqrt(dx * dx + dy * dy + dz * dz) - radius)
			}
			if (count >= 5 && medianInPlace(tmp, count) < 0.04) return true
		}
		return false
	}

	private fun otherValid(j: Int, side: Int) = w.valid(j * 2, HAND shl side) && w.status[j * 2] and ((FROZEN or JUMP) shl side) == 0

	private fun distances(n: Int, k: Int, d: Double): Int {
		var good = 0
		for (i in 0 until n) {
			val value = separation(selected[i], armCos[k], armSin[k]) - d
			distances[i] = value
			tmp[i] = abs(value)
			if (abs(value) <= 0.07) good++
		}
		return good
	}

	private fun mad(n: Int, median: Double): Double {
		for (i in 0 until n) tmp[i] = abs(distances[i] - median)
		return medianInPlace(tmp, n)
	}

	private fun range(m: Int, d: Double) {
		val bin = bins[m]
		val ll = heading.scores
		val base = m * CELLS
		ll.fill(0.0, base, base + CELLS)
		bin.reset(d)
		if (bin.spread < 0.04) return
		val count = select(bin, selected)
		if (count < 5) return
		val n = sample(count)
		val last = selected[n - 1]
		val weight = min(1.0, count / FULL)
		var best = 0
		var least = Double.POSITIVE_INFINITY
		var uniform = -1
		for (k in 0 until CELLS) {
			if (k and 7 == 0) w.check()
			var sum = 0.0
			var square = 0.0
			var loss = 0.0
			for (i in 0 until n) {
				val length = separation(selected[i], armCos[k], armSin[k])
				sum += length
				square += length * length
				loss += ln(1.0 + sq((length - d) / GRIP_SCALE))
			}
			ll[base + k] = -weight * 0.5 * sq(GRIP_SCALE / ARM_NOISE) * loss / n
			if (ll[base + k] > ll[base + best]) best = k
			val mean = sum / n
			val variance = max(0.0, square / n - mean * mean)
			if (variance < least && mean in low..(forearm + 0.145)) {
				least = variance
				uniform = k
			}
		}

		val inliers = distances(n, best, d)
		bin.error = medianInPlace(tmp, n)
		bin.median = medianInPlace(distances, n)
		bin.mad = mad(n, bin.median)
		val failed = bin.error > 0.055 || abs(bin.median) > 0.04
		val noisy = bin.mad > 0.018 && bin.error > 0.020
		if ((failed || noisy) && uniform >= 0 && uniform != best) {
			distances(n, uniform, d)
			val alternative = medianInPlace(distances, n)
			val scatter = mad(n, alternative)
			val improved = if (failed) {
				scatter <= 0.015 && (scatter < bin.mad || (abs(alternative) > 0.05 && abs(bin.median) <= 0.05))
			} else {
				scatter <= 0.012 && scatter < 0.5 * bin.mad && abs(alternative) > 0.05
			}
			if (improved) {
				bin.alternative = true
				bin.median = alternative
				bin.mad = scatter
			}
		}
		bin.swap = swapped(n, d, bin.error > 0.07)
		if (bin.swap || bin.error > 0.055 || inliers < 0.60 * n) {
			ll.fill(0.0, base, base + CELLS)
			return
		}
		val peak = ll[base + best]
		for (k in base until base + CELLS) ll[k] -= peak
		bin.rangeWeight = weight
		bin.source = evidenceTime(last)
	}

	private fun direction(failed: Boolean, change: Double) = when {
		!failed -> 0
		change > 0.05 -> 1
		change < -0.05 -> -1
		else -> 0
	}

	// A possible change against the first clean radius and a confirmed change
	// against the running mean are different tests. Compute their streaks together.
	private fun findSwitch(): Int {
		var first = Double.NaN
		var mean = 0.0
		var clean = 0
		var absolute = 0
		var relative = 0
		var moving = 0
		var absBin = -1
		var meanBin = -1
		possible = false
		for (m in 0 until size) {
			val b = bins[m]
			val ok = b.error.isFinite() && !b.swap && b.mad <= 0.015
			val failed = ok && (b.error > 0.055 || b.alternative)
			val raw = direction(failed, b.median)
			val shift = direction(failed, b.median - first)
			val step = direction(failed && clean > 0, b.median - mean)
			if (shift != 0 && shift == relative) possible = true
			if (raw != 0 && raw == absolute) {
				possible = true
				if (absBin < 0) absBin = m - 1
			}
			if (step != 0 && step == moving && meanBin < 0) meanBin = m - 1
			absolute = raw
			relative = shift
			moving = step
			if (ok && !failed) {
				if (clean == 0) first = b.median
				mean += (b.median - mean) / (++clean)
			}
		}
		return if (meanBin >= 0) meanBin else absBin
	}

	private fun alternateGrip(from: Int, to: Int): Double {
		val weight = gripCurve(from, to, false, false, subCurve)
		if (weight == 0.0) return lower
		for (i in subCurve.indices) subCurve[i] *= weight
		return regularize(subCurve, weight, true)
	}

	private fun error(from: Int, fallback: Double): Double {
		var count = 0
		for (m in from until size) if (!bins[m].swap && bins[m].error.isFinite()) tmp[count++] = bins[m].error
		return if (count < 2) fallback else medianInPlace(tmp, count)
	}

	private fun resolveGrip(): Double {
		switched = false
		val radius = pooledRadius()
		for (m in 0 until size) range(m, radius)
		val start = findSwitch()
		if (start < 0) return radius
		val next = alternateGrip(start, size)
		val previous = if (start > 0) alternateGrip(0, start) else radius
		if (max(abs(next - radius), abs(previous - radius)) <= 0.03) return radius
		val before = error(start, 0.0)
		for (m in start until size) range(m, next)
		val after = error(start, 1.0)
		if (after >= 0.035 || after >= before - 0.010) {
			for (m in start until size) range(m, radius)
			return radius
		}
		switched = true
		if (abs(previous - radius) > 0.015) for (m in 0 until start) range(m, previous)
		return next
	}

	/** Orthogonalize the measured hinge against the humerus and project the hand
	 * onto that frame. Each component becomes a*cos(yaw)+b*sin(yaw)+c. */
	private fun frame(j: Int, off: Int): Boolean {
		val ux = up(j, 0)
		val uy = up(j, 1)
		val uz = up(j, 2)
		val norm = sqrt(ux * ux + uy * uy + uz * uz)
		if (!(norm > 1e-6)) return false
		val o = jointBase + j * 3
		var jx = w.b[o].toDouble()
		var jy = w.b[o + 1].toDouble()
		var jz = w.b[o + 2].toDouble()
		val scale = (jx * ux + jy * uy + jz * uz) / (norm * norm)
		jx -= ux * scale
		jy -= uy * scale
		jz -= uz * scale
		val nj = sqrt(jx * jx + jy * jy + jz * jz)
		if (!(nj > 1e-6)) return false
		jx /= nj
		jy /= nj
		jz /= nj
		val fx = (uy * jz - uz * jy) / norm
		val fy = (uz * jx - ux * jz) / norm
		val fz = (ux * jy - uy * jx) / norm
		val x = hand(j, 0) - shoulder(j, 0)
		val y = hand(j, 1) - shoulder(j, 1)
		val z = hand(j, 2) - shoulder(j, 2)
		basis[off] = x * jx + z * jz
		basis[off + 1] = x * jz - z * jx
		basis[off + 2] = y * jy
		basis[off + 3] = x * fx + z * fz
		basis[off + 4] = x * fz - z * fx
		basis[off + 5] = y * fy
		return true
	}

	private fun bend(j: Int, d: Double): Double {
		if (!isEligible(j) ||
			tilt(j) >= 45 ||
			reach(j) !in 0.12..(upper + d + 0.08) ||
			near(j) > min(0.45, d + 0.08) ||
			far(j) < max(0.16, d - 0.08)
		) {
			return 0.0
		}
		return acos(((sq(reach(j)) - sq(upper) - sq(d)) / (2 * upper * d)).coerceIn(-1.0, 1.0)) * RAD_TO_DEG
	}

	private fun carryingOffset(degrees: Double, d: Double) = d * sin(sign * 15 * DEG_TO_RAD * max(0.0, 1.0 - degrees / 115.0))

	private fun center(samples: DoubleArray, n: Int): Double {
		var c = 0.0
		var s = 0.0
		for (i in 0 until n) {
			c += cos(samples[i])
			s += sin(samples[i])
		}
		val mean = atan2(s, c)
		for (i in 0 until n) samples[i] = wrapRad(samples[i] - mean)
		return wrapRad(mean + medianInPlace(samples, n))
	}

	private fun supported(bin: ArmBin): Boolean {
		if (bin.swap || bin.sigma > 8.0 || bin.local < 0.85 || bin.margin < 3.0) return false
		for (i in 0 until size) {
			if (bins[i].rangeWeight > 0.0 && abs(bin.time - bins[i].time) <= 60.0) return true
		}
		return false
	}

	/** The distance-only posterior calibrates the elbow plane. Never train the
	 * plane from its own posterior, even after a long quiet interval. */
	private fun calibrate(history: ArmPrior, disjoint: Boolean) {
		var count = 0
		var total = 0
		var newest = Double.NEGATIVE_INFINITY
		for (m in 0 until size) {
			w.check()
			val bin = bins[m]
			if (!supported(bin)) continue
			val c = cos(bin.yaw)
			val s = sin(bin.yaw)
			var n = 0
			var last = 0.0
			for (j in bin.lo until bin.hi) {
				// A weak cold distance fit must not train its own corroboration.
				// Use only lower poses that could not enter that distance fit.
				if (disjoint && tilt(j) >= MIN_RANGE_TILT) continue
				val phi = bend(j, bin.radius)
				if (phi < 55.0 || !frame(j, 0)) continue
				val x = basis[0] * c + basis[1] * s + basis[2]
				val z = basis[3] * c + basis[4] * s + basis[5]
				val r = sqrt(x * x + z * z)
				if (z <= 0.05 || r < 0.12) continue
				val tilt = asin((carryingOffset(phi, bin.radius) / r).coerceIn(-0.90, 0.90))
				if (n < tmp.size) tmp[n++] = wrapRad(atan2(x, z) - tilt)
				last = evidenceTime(j)
			}
			if (n >= 10) {
				medians[count++] = center(tmp, n)
				total += n
				newest = last
			}
		}
		if ((count < 2 && total < 40) || newest <= history.calibrationTime) return
		val limit = 35 * DEG_TO_RAD
		val angle = center(medians, count).coerceIn(-limit, limit)
		val dt = min(30.0, newest - history.calibrationTime)
		val fraction = dt / 30.0
		var gain = 1.0 - exp(ln(0.75) * fraction)
		if (history.support < 3.0) gain = max(gain, fraction / (fraction + history.support))
		if (!history.twist.isFinite()) {
			history.twist = angle
		} else {
			history.twist = wrapRad(history.twist + gain * wrapRad(angle - history.twist)).coerceIn(-limit, limit)
		}
		history.support += fraction
		history.calibrationTime = newest
	}

	private fun plane(m: Int, twist: Double) {
		val bin = bins[m]
		if (bin.swap || bin.spread < 0.015) return
		val d = bin.radius
		var count = 0
		var weight = 0.0
		for (j in bin.lo until bin.hi) {
			val phi = bend(j, d)
			if (phi <= 45) continue
			val gain = ramp(45.0, 90.0, phi) * (1.0 - ramp(22.0, 45.0, tilt(j)))
			if (gain <= 0.01 || count >= beta.size) continue
			weight += gain
			selected[count] = j
			beta[count] = carryingOffset(phi, d)
			planeWeight[count++] = gain
		}
		if (weight < 8.0) return
		val stride = max(1, count / 60)
		val n = sample(count)
		val last = selected[n - 1]
		if (bin.rangeWeight == 0.0 && swapped(n, d, false)) {
			bin.swap = true
			return
		}
		var sum = 0.0
		val c = cos(twist)
		val s = sin(twist)
		for (i in 0 until n) {
			val o = i * 6
			if (!frame(selected[i], o)) return
			for (j in o until o + 3) {
				val x = basis[j]
				val z = basis[j + 3]
				basis[j] = c * x - s * z
				basis[j + 3] = s * x + c * z
			}
			beta[i] = beta[i * stride]
			planeWeight[i] = planeWeight[i * stride]
			sum += planeWeight[i]
		}
		val scores = heading.scores
		val base = m * CELLS
		bin.planeWeight = min(1.0, weight / FULL)
		val scale = bin.planeWeight * 0.5 * sq(1.2) / sum
		var peak = Double.NEGATIVE_INFINITY
		for (k in 0 until CELLS) {
			if (k and 15 == 0) w.check()
			var loss = 0.0
			for (i in 0 until n) {
				val o = i * 6
				val x = basis[o] * armCos[k] + basis[o + 1] * armSin[k] + basis[o + 2]
				val z = basis[o + 3] * armCos[k] + basis[o + 4] * armSin[k] + basis[o + 5]
				loss += planeWeight[i] * ln(1.0 + (sq(x - beta[i]) + sq(min(0.0, z))) / sq(1.2 * 0.08))
			}
			scores[base + k] -= scale * loss
			peak = max(peak, scores[base + k])
		}
		for (k in base until base + CELLS) scores[k] -= peak
		bin.source = max(evidenceTime(last), bin.source)
	}

	/** The distance slope that is constant within one pose group may be a grip
	 * offset. Opposite slopes in two such groups cannot certify a genuine turn. */
	private fun leverage() {
		var aa = 0.0
		var ab = 0.0
		var bb = 0.0
		for (v in variation) v.reset()
		for (m in 0 until size) {
			val bin = bins[m]
			if (bin.rangeWeight <= 0.0) continue
			w.check()
			val n = sample(select(bin, selected))
			if (n < 5) continue
			val c = cos(bin.yaw)
			val s = sin(bin.yaw)
			val start = w.span[bin.span].start
			for (i in 0 until n) {
				val j = selected[i]
				val length = separation(j, c, s)
				val g = slope(j, c, s, length)
				val weight = bin.rangeWeight / n / (1.0 + sq((length - bin.radius) / GRIP_SCALE))
				aa += weight * g * g
				ab += weight * g
				bb += weight
				// One-second subintervals. Each span owns a disjoint range of indices.
				val second = (t(j) - start).toInt()
				for (phase in variation.indices) {
					val interval = (bin.span shl 8) + (second + phase) / 8
					variation[phase].add(interval, g, weight)
				}
			}
		}
		var removed = 0.0
		for (v in variation) removed += v.eliminated()
		val separate = aa - removed / variation.size
		globalInfo = if (aa > 1e-12 && bb > 1e-12) (1.0 - ab * ab / (aa * bb)).coerceIn(0.0, 1.0) else 0.0
		independent = if (aa > 1e-12) (separate / aa).coerceIn(0.0, 1.0) else 0.0
	}

	private fun candidate(time: Double): Double {
		val tail = w.spans - 1
		var m = size - 1
		while (m > 0 && bins[m - 1].span == tail && bins[m - 1].time >= time) m--
		val b = bins[m]
		if (m == 0 || bins[m - 1].span != tail) return b.yaw
		val a = bins[m - 1]
		val alpha = ((time - a.time) / max(1e-6, b.time - a.time)).coerceIn(0.0, 1.0)
		return wrapRad(a.yaw + alpha * wrapRad(b.yaw - a.yaw))
	}

	private fun weakTurn() = globalInfo < 0.25 &&
		abs(wrapRad(candidate(pubTime()) - w.applied[side] * DEG_TO_RAD)) < 10 * DEG_TO_RAD

	private fun mirage() = globalInfo >= 0.45 && independent < 0.095

	private fun accept(pub: ArmBin, prior: ArmDistribution?, active: Int, swapped: Int, plane: Int): Boolean {
		val standard = (active >= 2 || prior != null) && pub.standard()
		// After calibrate(history, cold && weakTurn()), any plane != 0 on a cold weakTurn comes strictly
		// from disjoint lower-tilt (< MIN_RANGE_TILT) bent-elbow poses excluded from Ch1.
		if (plane != 0) return standard
		var rescue = swapped * 4 < active && active >= 4
		if (rescue) {
			var n = 0
			for (m in 0 until size) if (bins[m].rangeWeight > 0.0) tmp[n++] = bins[m].error
			rescue = n >= 4 && medianInPlace(tmp, n) <= 0.025
		}
		if (!standard && !rescue) return false
		val cold = w.anchored and (1 shl side) == 0
		if (cold || !standard) leverage()
		if (cold) {
			val scale = when {
				mirage() -> independent
				standard && weakTurn() -> globalInfo
				else -> 1.0
			}
			if (scale < 1.0) {
				for (k in 0 until size * CELLS) heading.scores[k] *= scale
				heading.infer(bins, size, side, prior, fusedOut)
				if (rescue) leverage()
			}
		}
		return ((active >= 2 || prior != null) && pub.standard()) ||
			(
				rescue &&
					globalInfo >= 0.45 &&
					independent >= 0.095 &&
					pub.local >= 0.92 &&
					pub.sigma <= 13.0 &&
					pub.margin >= 3.5
				)
	}

	private fun restoreCalibration(history: ArmPrior, twist: Double, support: Double, time: Double) {
		history.twist = twist
		history.support = support
		history.calibrationTime = time
	}

	private fun rollbackColdCalibration(history: ArmPrior, twist: Double, support: Double, time: Double, planes: Int) {
		restoreCalibration(history, twist, support, time)
		if (planes > 0) {
			if (pureOut.gauge >= 0) history.combined.copyFrom(pureOut) else history.combined.gauge = -1
		} else if (fusedOut.gauge >= 0) {
			history.combined.copyFrom(fusedOut)
		}
	}

	private fun solveSide() {
		val history = w.next.arms[side]
		val radius = resolveGrip()
		val initial = w.span[bins[0].span]
		val pure = if (lyingMode) null else history.distance.takeIf { it.gauge == initial.gauge && !initial.anchor && it.time < initial.start }
		val prior = if (lyingMode) null else history.combined.takeIf { it.gauge == initial.gauge && !initial.anchor && it.time < initial.start }
		var ranges = 0
		var swaps = 0
		for (m in 0 until size) {
			if (bins[m].rangeWeight > 0.0) ranges++
			if (bins[m].swap) swaps++
		}
		if (swaps > 0 && swaps >= ranges) return
		val prevTwist = history.twist
		val prevSupport = history.support
		val prevCalTime = history.calibrationTime
		val cold = w.anchored and (1 shl side) == 0
		val inferred = pure != null || ranges >= 2
		pureOut.gauge = -1
		fusedOut.gauge = -1
		if (inferred) {
			heading.infer(bins, size, side, pure, pureOut)
			if (!lyingMode && ranges > 0) {
				// A tight global distance fit can result from opposing shoulder shifts.
				// Do not use this unresolved first fit to train the plane that checks it.
				if (cold) leverage()
				if (!cold || !mirage()) calibrate(history, cold && weakTurn())
			}
		}
		var active = 0
		var planes = 0
		var newest = Double.NEGATIVE_INFINITY
		var pub = -1
		val r = w.result
		val tPub = pubTime()
		swaps = 0
		for (m in 0 until size) {
			val b = bins[m]
			if (history.twist.isFinite()) plane(m, history.twist)
			if (b.swap) swaps++
			if (b.weight > 0.0) active++
			if (b.planeWeight > 0.0) planes++
			if (b.span == w.spans - 1 && (pub < 0 || abs(b.time - tPub) < abs(bins[pub].time - tPub))) pub = m
			newest = max(newest, b.source)
		}
		if (pub < 0 || (swaps > 0 && swaps >= active) || (active == 0 && prior == null)) {
			if (!lyingMode && cold && !prevTwist.isFinite()) restoreCalibration(history, prevTwist, prevSupport, prevCalTime)
			return
		}
		val same = if (pure == null || prior == null) pure === prior else pure.same(prior)
		if (inferred && planes == 0 && same) {
			fusedOut.copyFrom(pureOut)
		} else {
			heading.infer(bins, size, side, prior, fusedOut)
		}
		val nearest = bins[pub]
		val accepted = accept(nearest, prior, active, swaps, planes)
		if (lyingMode) {
			val pressedUntil = lyingPressedUntilSec(side)
			if (!accepted || newest <= history.lyingEvidence || newest <= pressedUntil || tPub < pressedUntil) return
			val armSigma = nearest.sigma
			val pubSigma = hypot(armSigma, w.body.lyingChestSigmaDeg)
			if (!armSigma.isFinite() || !pubSigma.isFinite() || pubSigma > 15.0) return
			val angle = candidate(tPub)
			val bit = 1 shl side
			if (cold &&
				!switched &&
				!possible &&
				guard.hold(bins, size, w.applied[side] * DEG_TO_RAD, angle, pubSigma)
			) {
				w.armResult.guardHeldMask = w.armResult.guardHeldMask or bit
				return
			}
			history.lyingEvidence = newest
			val la = w.armResult
			la.valid = true
			la.chestAnchored = true
			la.topologyMode6T = r.topologyMode6T
			la.tPubSec = tPub
			la.windowEndTSec = r.windowEndTSec
			la.chestYawDeg = wrapDeg(w.body.lyingChestYaw * RAD_TO_DEG)
			la.chestSigmaDeg = w.body.lyingChestSigmaDeg
			la.setSide(
				side = side,
				psiDeg = angle * RAD_TO_DEG,
				sigmaDeg = pubSigma,
				obs = if (nearest.weight > 0.0) OBS_OBSERVED else OBS_BRIDGED,
				evidenceSec = newest,
				deffM = radius.toFloat(),
				armSigmaDeg = armSigma,
			)
			return
		}
		if (pureOut.gauge >= 0) history.distance.copyFrom(pureOut)
		if (!accepted || newest <= history.lastEvidence) {
			if (cold && !prevTwist.isFinite()) {
				rollbackColdCalibration(history, prevTwist, prevSupport, prevCalTime, planes)
			} else if (fusedOut.gauge >= 0) {
				history.combined.copyFrom(fusedOut)
			}
			return
		}

		val angle = candidate(tPub)
		val bit = 1 shl side
		if (cold &&
			!switched &&
			!possible &&
			guard.hold(bins, size, w.applied[side] * DEG_TO_RAD, angle, nearest.sigma)
		) {
			if (!prevTwist.isFinite()) {
				rollbackColdCalibration(history, prevTwist, prevSupport, prevCalTime, planes)
			} else if (fusedOut.gauge >= 0) {
				history.combined.copyFrom(fusedOut)
			}
			r.armGuardHeldMask = r.armGuardHeldMask or bit
			return
		}
		if (fusedOut.gauge >= 0) history.combined.copyFrom(fusedOut)
		val k = side + 7
		history.lastEvidence = newest
		updateGrip(history, radius)
		r.armCtrlActiveMask = r.armCtrlActiveMask or bit
		r.armDiagPrec[side] = 1.0 / sq(max(3.5, nearest.sigma) * DEG_TO_RAD)
		r.armCtrlDeffM[side] = radius.toFloat()
		r.armCtrlSigmaDeg[side] = nearest.sigma.toFloat()
		r.armEvidenceSec[side] = newest
		r.obsState[k] = if (nearest.weight > 0.0) OBS_OBSERVED else OBS_BRIDGED
		r.psiBgDeg[k] = angle * RAD_TO_DEG
		r.sigmaBgDeg[k] = nearest.sigma
	}
}

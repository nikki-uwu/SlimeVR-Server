package dev.slimevr.tracking.processor.ik

import java.util.Arrays
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tan

/**
 * Reusable capture of a single sensor frame. Slots are HMD, left/right controller,
 * chest, left/right upper arm. Positions are xyz and rotations are xyzw. IMU
 * rotations include tracker resets/mount adjustments, before SHARK heading.
 */
internal class OpticalArmFrame {
	val position = FloatArray(9)
	val rotation = FloatArray(24)
	val ageMs = FloatArray(6)
	val sourceId = IntArray(6)
	var connected = 0
	var paused = false
	var headShift = 0.0
	var neckLength = 0.0
	var shoulderWidth = 0.0
	var shoulderDistance = 0.0
	var upperArmLength = 0.0
	var lowerArmLength = 0.0

	fun copyFrom(src: OpticalArmFrame) {
		src.position.copyInto(position)
		src.rotation.copyInto(rotation)
		src.ageMs.copyInto(ageMs)
		src.sourceId.copyInto(sourceId)
		connected = src.connected
		paused = src.paused
		headShift = src.headShift
		neckLength = src.neckLength
		shoulderWidth = src.shoulderWidth
		shoulderDistance = src.shoulderDistance
		upperArmLength = src.upperArmLength
		lowerArmLength = src.lowerArmLength
	}
}

internal fun interface OpticalArmWitnessSink {
	fun onWitness(
		side: Int,
		generation: Long,
		sourceBlock: Long,
		targetBlock: Long,
		replacesTargetBlock: Long,
		startS: Double,
		endS: Double,
		availableS: Double,
		deltaDeg: Double,
		varianceDeg2: Double,
	)
}

/** Worker-owned. Ingest and poll on the same thread, in source-time order. */
internal class OpticalArmObservations {
	val sideValid = BooleanArray(2)
	val sideFresh = BooleanArray(2)
	val sideFloorS = DoubleArray(2) { -1.0 }
	val sideGeneration = LongArray(2)

	/** Installed once by the worker. May yield; true cancels the current search. */
	var abortWork: (() -> Boolean)? = null

	private val previous = OpticalArmFrame()
	private var originNs = Long.MIN_VALUE
	private var previousNs = Long.MIN_VALUE
	private var polled = false
	private var awaitingEpochPoll = false
	private var nextGrid = 0L
	private val lastChangedNs = LongArray(2)
	private val lastFreshNs = LongArray(2)
	private val sides = Array(2) { Side() }
	private val quats = DoubleArray(24)
	private val quatValid = BooleanArray(6)
	private val option = Witness()
	private val bestUnused = Witness()
	private val bestReusable = Witness()
	private val sampleIndices = IntArray(40)
	private val donorIndices = IntArray(40)
	private val matchCosts = DoubleArray(40)
	private val angles = DoubleArray(40)
	private val temp = DoubleArray(40)
	private val seen = BooleanArray(40)

	private class Block {
		var id = -1L
		var generation = -1L
		var admitted = false
		var used = false
		var lastTarget = -1L
		val flags = BooleanArray(40)
		val features = DoubleArray(40 * WIDTH)

		// Indexed by sample number, not elapsed time: used for the optical floor.
		var upperArmLength = 0.0
	}

	private class Witness {
		var rank = Double.POSITIVE_INFINITY
		var firstMatch = 40
		var source = -1L
		var target = -1L
		var replaces = -1L
		var generation = -1L
		var startS = 0.0
		var endS = 0.0
		var delta = 0.0
		var variance = 0.0

		fun take(other: Witness) {
			rank = other.rank
			firstMatch = other.firstMatch
			source = other.source
			target = other.target
			replaces = other.replaces
			generation = other.generation
			startS = other.startS
			endS = other.endS
			delta = other.delta
			variance = other.variance
		}
	}

	private class Side {
		// A block older than 75 cannot be queried, even if some blocks were invalid.
		val bank = Array(76) { Block() }
		val lagPos = DoubleArray(5 * 3)
		val lagRadius = DoubleArray(5)
		val lagValid = BooleanArray(5)
		val lagTime = DoubleArray(5)
		val lagLastChange = DoubleArray(5)
		val lastGridPose = FloatArray(7)
		var lastGridChangeS = 0.0
		var haloStartS = 0.0
		var lastBaseValid = -1
		var maxSpacing = 0
		var previousGridTime = -1.0
		var monotonic = true
		val pending = Array(76) { Witness() }
		var read = 0L
		var written = 0L
	}

	/** A changed calibration gauge invalidates old comparisons but keeps the grid origin. */
	fun reset(nowNs: Long) {
		if (originNs == Long.MIN_VALUE) return
		val now = (nowNs - originNs) * 1e-9
		awaitingEpochPoll = polled
		for (side in 0..1) invalidate(side, now)
	}

	private fun invalidate(side: Int, at: Double) {
		sideGeneration[side]++
		sideFloorS[side] = at
		sideValid[side] = false
		sideFresh[side] = false
		val state = sides[side]
		state.read = state.written
	}

	/** [nowNs] is the acquisition clock shared by the replay/live input adapter. */
	fun ingest(nowNs: Long, frame: OpticalArmFrame) {
		if (originNs == Long.MIN_VALUE) {
			originNs = nowNs
			previousNs = nowNs
			previous.copyFrom(frame)
			for (side in 0..1) {
				lastFreshNs[side] = nowNs
				lastChangedNs[side] = nowNs
			}
			advanceHealth(nowNs, frame)
			// Python clamps pre-recording samples in the first one-second halo to frame 0.
			for (grid in -5L..0L) sampleGrid(grid, nowNs, frame)
			nextGrid = 1L
			return
		}
		if (nowNs <= previousNs) return
		val elapsed = nowNs - originNs
		if (nowNs - previousNs > 250_000_000L) {
			// Crossing a real capture gap invalidates every block that spans it.
			// Avoid replaying an unbounded queue of fictitious repeated samples.
			nextGrid = ceil(elapsed.toDouble() / PERIOD_NS).toLong()
		} else {
			while (nextGrid * PERIOD_NS < elapsed) {
				sampleGrid(nextGrid++, previousNs, previous)
			}
		}
		advanceHealth(nowNs, frame)
		if (nextGrid * PERIOD_NS == elapsed) sampleGrid(nextGrid++, nowNs, frame)
		previous.copyFrom(frame)
		previousNs = nowNs
	}

	private fun advanceHealth(nowNs: Long, frame: OpticalArmFrame) {
		val dt = (nowNs - previousNs) * 1e-9
		val t = (nowNs - originNs) * 1e-9
		for (side in 0..1) {
			val hand = 1 + side
			val arm = 4 + side
			val p = hand * 3
			val q = hand * 4
			var change = false
			var distance2 = 0.0
			var finitePosition = true
			for (i in 0..2) {
				val value = frame.position[p + i]
				val d = (value - previous.position[p + i]).toDouble()
				distance2 += d * d
				if (value != previous.position[p + i]) change = true
				if (!value.isFinite()) finitePosition = false
			}
			for (i in 0..3) if (frame.rotation[q + i] != previous.rotation[q + i]) change = true
			if (change) lastChangedNs[side] = nowNs
			val roles = 1 or (1 shl 3) or (1 shl hand) or (1 shl arm)
			val connected = !frame.paused && (frame.connected and roles) == roles
			val fresh = connected && fresh(frame, 0) && fresh(frame, 3) && fresh(frame, hand) && fresh(frame, arm)
			sideFresh[side] = fresh
			if (fresh) lastFreshNs[side] = nowNs
			val ok = connected &&
				finitePosition &&
				nowNs - lastFreshNs[side] <= FREEZE_NS &&
				nowNs - lastChangedNs[side] <= FREEZE_NS
			val jumpLimit = max(0.08, 4.5 * dt)
			val jump = dt > 0.25 ||
				distance2 > jumpLimit * jumpLimit ||
				frame.sourceId[0] != previous.sourceId[0] ||
				frame.sourceId[3] != previous.sourceId[3] ||
				frame.sourceId[hand] != previous.sourceId[hand] ||
				frame.sourceId[arm] != previous.sourceId[arm]
			val wasValid = sideValid[side]
			if (wasValid && (!ok || jump)) invalidate(side, t)
			if (ok && (!wasValid || jump)) sideFloorS[side] = t
			sideValid[side] = ok
			sideFresh[side] = fresh
		}
	}

	/** Match Python's first safe source time in a changed gauge, measured at the poll. */
	fun preparePoll(throughNs: Long) {
		if (originNs == Long.MIN_VALUE) return
		if (awaitingEpochPoll) {
			val now = (throughNs - originNs) * 1e-9
			for (side in 0..1) sideFloorS[side] = max(sideFloorS[side], now)
			awaitingEpochPoll = false
		}
		polled = true
	}

	fun poll(throughNs: Long, sink: OpticalArmWitnessSink) {
		if (originNs == Long.MIN_VALUE) return
		preparePoll(throughNs)
		for (side in 0..1) {
			val state = sides[side]
			while (state.read < state.written) {
				val w = state.pending[(state.read % state.pending.size).toInt()]
				val availableNs = (w.target + 1) * 8_000_000_000L
				if (throughNs - originNs < availableNs) break
				state.read++
				if (w.generation != sideGeneration[side]) continue
				sink.onWitness(side, w.generation, w.source, w.target, w.replaces, w.startS, w.endS, availableNs * 1e-9, w.delta, w.variance)
			}
		}
	}

	private fun sampleGrid(grid: Long, sourceNs: Long, frame: OpticalArmFrame) {
		val t = (sourceNs - originNs) * 1e-9
		val index = Math.floorMod(grid, 40L).toInt()
		val id = Math.floorDiv(grid, 40L)
		if (index == 0 && id > 0) {
			for (side in 0..1) finishBlock(side, id - 1)
		}
		for (slot in 0 until 6) {
			val q = 4 * slot
			val x = frame.rotation[q].toDouble()
			val y = frame.rotation[q + 1].toDouble()
			val z = frame.rotation[q + 2].toDouble()
			val w = frame.rotation[q + 3].toDouble()
			val n = sqrt(x * x + y * y + z * z + w * w)
			quatValid[slot] = n.isFinite() && n > 0.9
			if (quatValid[slot]) {
				quats[q] = x / n
				quats[q + 1] = y / n
				quats[q + 2] = z / n
				quats[q + 3] = w / n
			} else {
				quats[q] = 0.0
				quats[q + 1] = 0.0
				quats[q + 2] = 0.0
				quats[q + 3] = 1.0
			}
		}
		val x = quats[0]
		val y = quats[1]
		val z = quats[2]
		val w = quats[3]
		val neckX = frame.position[0] + frame.headShift * 2 * (x * z + w * y) - frame.neckLength * 2 * (x * y - w * z)
		val neckY = frame.position[1] + frame.headShift * 2 * (y * z - w * x) - frame.neckLength * (1 - 2 * (x * x + z * z))
		val neckZ = frame.position[2] + frame.headShift * (1 - 2 * (x * x + y * y)) - frame.neckLength * 2 * (y * z + w * x)
		for (side in 0..1) sampleSide(frame, side, id, index, t, neckX, neckY, neckZ)
	}

	private fun sampleSide(f: OpticalArmFrame, side: Int, id: Long, index: Int, t: Double, nx: Double, ny: Double, nz: Double) {
		val s = sides[side]
		val block = s.bank[Math.floorMod(id, 76L).toInt()]
		val lag = index % 5
		if (index == 0 || block.id != id) {
			block.id = id
			block.generation = if (index == 0) sideGeneration[side] else -1
			block.admitted = false
			block.used = false
			block.lastTarget = -1
			block.upperArmLength = f.upperArmLength
			s.lastBaseValid = -1
			s.maxSpacing = 0
			s.monotonic = index == 0
			s.haloStartS = s.lagTime[lag]
		}
		if (index > 0 && t <= s.previousGridTime) s.monotonic = false
		s.previousGridTime = t
		val p = (1 + side) * 3
		val q = (1 + side) * 4
		var changed = false
		for (i in 0..2) {
			if (f.position[p + i] != s.lastGridPose[i]) changed = true
			s.lastGridPose[i] = f.position[p + i]
		}
		for (i in 0..3) {
			if (f.rotation[q + i] != s.lastGridPose[i + 3]) changed = true
			s.lastGridPose[i + 3] = f.rotation[q + i]
		}
		if (changed) s.lastGridChangeS = t
		val rx = f.position[p] - nx
		val ry = f.position[p + 1] - ny
		val rz = f.position[p + 2] - nz
		val radius = sqrt(rx * rx + rz * rz)
		val bearing = atan2(rx, rz)
		val x = quats[12]
		val y = quats[13]
		val z = quats[14]
		val w = quats[15]
		val chestYaw = atan2(2 * (x * z + w * y), 1 - 2 * (x * x + y * y))
		val half = 0.5 * (bearing - chestYaw)
		val sn = sin(half)
		val cs = cos(half)
		// Rotate the chest's horizontal heading onto the optical ray. Keep its tilt.
		val cx = cs * x + sn * z
		val cy = cs * y + sn * w
		val cz = cs * z - sn * x
		val cw = cs * w - sn * y
		val px = (1 - 2 * (cy * cy + cz * cz)) *
			rx +
			2 *
			(cx * cy + cw * cz) *
			ry +
			2 *
			(cx * cz - cw * cy) *
			rz -
			(2 * side - 1) *
			f.shoulderWidth *
			0.5
		val py = 2 *
			(cx * cy - cw * cz) *
			rx +
			(1 - 2 * (cx * cx + cz * cz)) *
			ry +
			2 *
			(cy * cz + cw * cx) *
			rz +
			f.shoulderDistance
		val pz = 2 * (cx * cz + cw * cy) * rx + 2 * (cy * cz - cw * cx) * ry + (1 - 2 * (cx * cx + cy * cy)) * rz
		val rows = block.features
		val o = index * WIDTH
		rows[o] = px
		rows[o + 1] = py
		rows[o + 2] = pz
		val tx = quats[q]
		val ty = quats[q + 1]
		val tz = quats[q + 2]
		val tw = quats[q + 3]
		// Controller rotation in the optical frame, conjugate(C) * controller.
		rows[o + CTRL] = cw * tx - cx * tw - cy * tz + cz * ty
		rows[o + CTRL + 1] = cw * ty - cy * tw - cz * tx + cx * tz
		rows[o + CTRL + 2] = cw * tz - cz * tw - cx * ty + cy * tx
		rows[o + CTRL + 3] = cw * tw + cx * tx + cy * ty + cz * tz
		val a = (4 + side) * 4
		val ax = quats[a]
		val ay = quats[a + 1]
		val az = quats[a + 2]
		val aw = quats[a + 3]
		rows[o + GRAV] = 2 * (ax * ay + aw * az)
		rows[o + GRAV + 1] = 1 - 2 * (ax * ax + az * az)
		rows[o + GRAV + 2] = 2 * (ay * az - aw * ax)
		rows[o + CHEST] = 2 * (cx * cy + cw * cz)
		rows[o + CHEST + 1] = 1 - 2 * (cx * cx + cz * cz)
		rows[o + CHEST + 2] = 2 * (cy * cz - cw * cx)
		rows[o + HEIGHT] = f.position[1].toDouble()
		rows[o + TRAVEL] = px - s.lagPos[3 * lag]
		rows[o + TRAVEL + 1] = py - s.lagPos[3 * lag + 1]
		rows[o + TRAVEL + 2] = pz - s.lagPos[3 * lag + 2]
		val inverseHeading = -0.5 * atan2(2 * (cx * cz + cw * cy), 1 - 2 * (cx * cx + cy * cy))
		val sh = sin(inverseHeading)
		val ch = cos(inverseHeading)
		rows[o + BODY] = ch * ax + sh * az
		rows[o + BODY + 1] = ch * ay + sh * aw
		rows[o + BODY + 2] = ch * az - sh * ax
		rows[o + BODY + 3] = ch * aw - sh * ay
		rows[o + TIME] = t
		rows[o + RADIUS] = radius
		val dSquared = px * px + py * py + pz * pz
		val upper = f.upperArmLength + f.lowerArmLength + 0.20
		val roles = 1 or (1 shl 3) or (1 shl (1 + side)) or (1 shl (4 + side))
		val base = !f.paused &&
			(f.connected and roles) == roles &&
			quatValid[0] &&
			quatValid[3] &&
			quatValid[1 + side] &&
			quatValid[4 + side] &&
			fresh(f, 0) &&
			fresh(f, 3) &&
			fresh(f, 1 + side) &&
			fresh(f, 4 + side) &&
			dSquared > 0.10 * 0.10 &&
			dSquared < upper * upper
		val available = base && t - max(s.haloStartS, s.lastGridChangeS) < 0.4
		if (available) {
			s.maxSpacing = max(s.maxSpacing, index - s.lastBaseValid)
			s.lastBaseValid = index
		}
		block.flags[index] = available &&
			s.lagValid[lag] &&
			s.lagTime[lag] - max(s.haloStartS, s.lagLastChange[lag]) < 0.4 &&
			radius >= MIN_RAY &&
			s.lagRadius[lag] >= MIN_RAY
		s.lagValid[lag] = base
		s.lagTime[lag] = t
		s.lagLastChange[lag] = s.lastGridChangeS
		s.lagRadius[lag] = radius
		s.lagPos[3 * lag] = px
		s.lagPos[3 * lag + 1] = py
		s.lagPos[3 * lag + 2] = pz
	}

	private fun finishBlock(side: Int, id: Long) {
		if (awaitingEpochPoll) return
		val s = sides[side]
		val current = s.bank[(id % 76).toInt()]
		if (current.id != id ||
			current.generation != sideGeneration[side] ||
			!sideValid[side] ||
			sideFloorS[side] > id * 8.0 ||
			!s.monotonic ||
			s.maxSpacing > 6 ||
			40 - s.lastBaseValid > 6
		) {
			return
		}
		current.admitted = true
		bestUnused.rank = Double.POSITIVE_INFINITY
		bestReusable.rank = Double.POSITIVE_INFINITY
		var candidateId = max(0L, id - 75)
		while (candidateId <= id - 3) {
			val donor = s.bank[(candidateId % 76).toInt()]
			if (donor.id == candidateId && donor.admitted && donor.generation == current.generation && (!donor.used || donor.lastTarget >= 0)) {
				if (abortWork?.invoke() == true) return
				val best = if (donor.used) bestReusable else bestUnused
				if (fit(current, donor)) {
					// When ranks tie, Python's insertion order is first matching sample, then older donor.
					if (option.rank < best.rank || (option.rank == best.rank && option.firstMatch < best.firstMatch)) {
						best.take(option)
					}
				}
			}
			candidateId++
		}
		val best = if (bestUnused.rank.isFinite()) bestUnused else bestReusable
		if (!best.rank.isFinite()) return
		val donor = s.bank[(best.source % 76).toInt()]
		best.replaces = donor.lastTarget
		best.generation = current.generation
		donor.lastTarget = current.id
		donor.used = true
		current.used = true
		if (s.written - s.read == s.pending.size.toLong()) s.read++
		s.pending[(s.written % s.pending.size).toInt()].take(best)
		s.written++
	}

	private fun fit(current: Block, old: Block): Boolean {
		seen.fill(false)
		val query = current.features
		val bank = old.features
		var pairs = 0
		var unique = 0
		for (i in 0 until 40) {
			if (!current.flags[i]) continue
			val a = i * WIDTH
			var bestCost = Double.POSITIVE_INFINITY
			var bestSample = -1
			for (j in 0 until 40) {
				if (!old.flags[j]) continue
				val b = j * WIDTH
				val d = distanceSquared(query, a, bank, b)
				if (d > POSITION_TOL_SQ) continue
				val g = dot3(query, a + GRAV, bank, b + GRAV)
				if (g < COS_5 ||
					dot3(query, a + CHEST, bank, b + CHEST) < COS_5 ||
					abs(query[a + HEIGHT] - bank[b + HEIGHT]) > 0.10
				) {
					continue
				}
				val orientation = abs(dot4(query, a + CTRL, bank, b + CTRL))
				if (orientation < COS_6) continue
				val path = distanceSquared(query, a + TRAVEL, bank, b + TRAVEL)
				if (path > POSITION_TOL_SQ) continue
				val ga = Math.toDegrees(acos(g.coerceIn(-1.0, 1.0))) / 5.0
				val oa = Math.toDegrees(acos(orientation.coerceIn(-1.0, 1.0))) / 6.0
				val cost = d / POSITION_TOL_SQ + ga * ga + oa * oa + path / POSITION_TOL_SQ
				if (cost < bestCost) {
					bestCost = cost
					bestSample = j
				}
			}
			if (bestSample >= 0) {
				sampleIndices[pairs] = i
				donorIndices[pairs] = bestSample
				matchCosts[pairs] = bestCost
				if (!seen[bestSample]) {
					seen[bestSample] = true
					unique++
				}
				pairs++
			}
		}
		if (unique < 3) return false
		return measure(current, old, pairs, unique)
	}

	private fun measure(current: Block, old: Block, count: Int, coverage: Int): Boolean {
		val query = current.features
		val bank = old.features
		for (i in 0 until count) {
			val a = donorIndices[i] * WIDTH + BODY
			val b = sampleIndices[i] * WIDTH + BODY
			// Closest rotation around room Y in old * inverse(current). The equivalent
			// matrix formula is atan2(R02 - R20, R00 + R22).
			val y = bank[a + 1] *
				query[b + 3] -
				bank[a + 3] *
				query[b + 1] -
				bank[a + 2] *
				query[b] +
				bank[a] *
				query[b + 2]
			val w = dot4(bank, a, query, b)
			val angle = wrapDegrees(Math.toDegrees(2 * atan2(y, w)))
			angles[i] = if (i == 0) angle else angles[0] + wrapDegrees(angle - angles[0])
		}
		Arrays.sort(angles, 0, count)
		if (quantile(angles, count, 0.9) - quantile(angles, count, 0.1) > 10.0) return false
		val change = quantile(angles, count, 0.5)
		for (i in 0 until count) temp[i] = abs(angles[i] - change)
		val scatter = 1.4826 * median(temp, count)
		val geom = median(matchCosts, count)
		option.rank = geom + 1.0 / sqrt(coverage.toDouble())
		option.firstMatch = sampleIndices[0]
		option.source = old.id
		option.target = current.id
		option.delta = wrapDegrees(change)

		var oldMin = Double.POSITIVE_INFINITY
		var oldMax = Double.NEGATIVE_INFINITY
		for (i in 0 until count) {
			val t = bank[donorIndices[i] * WIDTH + TIME]
			temp[i] = t
			oldMin = min(oldMin, t)
			oldMax = max(oldMax, t)
		}
		option.startS = median(temp, count)
		val newMin = query[sampleIndices[0] * WIDTH + TIME]
		val newMax = query[sampleIndices[count - 1] * WIDTH + TIME]
		for (i in 0 until count) temp[i] = query[sampleIndices[i] * WIDTH + TIME]
		option.endS = median(temp, count)
		val ray = min(spanMedian(old, oldMin, oldMax, false), spanMedian(current, newMin, newMax, false))
		val lever = current.upperArmLength * min(spanMedian(old, oldMin, oldMax, true), spanMedian(current, newMin, newMax, true))
		val rayFloor = Math.toDegrees(atan2(0.04, ray))
		val armFloor = Math.toDegrees(atan2(0.03, lever))
		option.variance = max(25.0 * (1.0 + geom) + scatter * scatter, max(rayFloor * rayFloor, armFloor * armFloor))
		return true
	}

	/** Include every valid pose inside the reported span, as in the Python ray/lever floor. */
	private fun spanMedian(block: Block, start: Double, end: Double, arm: Boolean): Double {
		var n = 0
		for (i in 0 until 40) {
			val o = i * WIDTH
			val row = block.features
			if (!block.flags[i] || row[o + TIME] < start || row[o + TIME] > end) continue
			val up = row[o + GRAV + 1]
			temp[n++] = if (arm) sqrt(max(0.0, 1.0 - up * up)) else row[o + RADIUS]
		}
		return median(temp, n)
	}

	private companion object {
		const val PERIOD_NS = 200_000_000L
		const val FREEZE_NS = 400_000_000L
		const val CTRL = 3
		const val GRAV = 7
		const val CHEST = 10
		const val HEIGHT = 13
		const val TRAVEL = 14
		const val BODY = 17
		const val TIME = 21
		const val RADIUS = 22
		const val WIDTH = 23
		const val POSITION_TOL_SQ = 0.04 * 0.04
		val COS_5 = cos(Math.toRadians(5.0))
		val COS_6 = cos(Math.toRadians(6.0))
		val MIN_RAY = 0.04 / tan(Math.toRadians(12.0))

		fun fresh(frame: OpticalArmFrame, slot: Int): Boolean {
			val age = frame.ageMs[slot]
			return age >= -10f && age <= 50f
		}

		fun wrapDegrees(x: Double): Double = x - 360.0 * kotlin.math.floor((x + 180.0) / 360.0)

		fun dot3(a: DoubleArray, i: Int, b: DoubleArray, j: Int): Double = a[i] * b[j] + a[i + 1] * b[j + 1] + a[i + 2] * b[j + 2]

		fun dot4(a: DoubleArray, i: Int, b: DoubleArray, j: Int): Double = dot3(a, i, b, j) + a[i + 3] * b[j + 3]

		fun distanceSquared(a: DoubleArray, i: Int, b: DoubleArray, j: Int): Double {
			val x = a[i] - b[j]
			val y = a[i + 1] - b[j + 1]
			val z = a[i + 2] - b[j + 2]
			return x * x + y * y + z * z
		}

		fun median(values: DoubleArray, count: Int): Double {
			Arrays.sort(values, 0, count)
			return quantile(values, count, 0.5)
		}

		fun quantile(sorted: DoubleArray, count: Int, fraction: Double): Double {
			val index = fraction * (count - 1)
			val lo = index.toInt()
			val hi = min(lo + 1, count - 1)
			return sorted[lo] + (index - lo) * (sorted[hi] - sorted[lo])
		}
	}
}

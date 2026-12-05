package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.IkMath.wrapDeg
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * One arm's delayed absolute heading and timestamped relative changes, in degrees.
 * The owner confines this object (including its Cholesky workspace) to the optical worker.
 * Times are seconds from the first input frame. Only the resulting target lease is
 * handed to the pose thread.
 */
internal class OpticalArmTrack {
	companion object {
		const val HISTORY_S = 600.0
		private const val PROCESS_VAR = 0.70 * 0.70

		// One emission per completed eight-second block, kept for two history windows.
		// Allow both boundary blocks and a delayed poll without evicting current factors.
		private const val CAPACITY = 154
	}

	private val source = LongArray(CAPACITY)
	private val endpoint = LongArray(CAPACITY)
	private val start = DoubleArray(CAPACITY)
	private val end = DoubleArray(CAPACITY)
	private val degrees = DoubleArray(CAPACITY)
	private val variance = DoubleArray(CAPACITY)
	private var count = 0

	// Each family contributes one row. A previous endpoint on the other side of a
	// revised absolute anchor can cancel the shared donor in the latest observation.
	private val latest = IntArray(CAPACITY)
	private val previous = IntArray(CAPACITY)
	private val from = DoubleArray(CAPACITY)
	private val to = DoubleArray(CAPACITY)
	private val measured = DoubleArray(CAPACITY)
	private val noise = DoubleArray(CAPACITY)
	private val factor = DoubleArray(CAPACITY * (CAPACITY + 1) / 2)
	private val solved = DoubleArray(CAPACITY)
	private var rows = 0
	private var matrixReady = false

	/** Worker pacing hook. A canceled partial factorization is never published. */
	var abortWork: (() -> Boolean)? = null
	private var since = 0.0
	private var lastAvailable = Double.NEGATIVE_INFINITY
	private var sequence = Long.MIN_VALUE
	private var gapStart = Double.NaN

	var anchorTime = Double.NaN
		private set
	var anchorYaw = 0.0
		private set
	var anchorVariance = 0.0
		private set
	var rejectedOlderAnchor = false
		private set
	var target = 0.0
		private set
	var targetVariance = 0.0
		private set
	var change = 0.0
		private set
	private var incrementVariance = 0.0

	val lastObservationTime: Double get() = lastAvailable

	fun reset(floorS: Double) {
		since = floorS
		lastAvailable = Double.NEGATIVE_INFINITY
		sequence = Long.MIN_VALUE
		anchorTime = Double.NaN
		gapStart = Double.NaN
		count = 0
		matrixReady = false
	}

	fun observe(
		sourceBlock: Long,
		targetBlock: Long,
		replaces: Long,
		startS: Double,
		endS: Double,
		availableS: Double,
		delta: Double,
		varDeg2: Double,
		nowS: Double,
	): Boolean {
		if (!startS.isFinite() ||
			!endS.isFinite() ||
			!availableS.isFinite() ||
			!nowS.isFinite() ||
			!delta.isFinite() ||
			kotlin.math.abs(delta) >= 180.0 ||
			!varDeg2.isFinite() ||
			varDeg2 <= 0.0 ||
			startS < since ||
			endS <= startS ||
			endS > availableS + 1e-6 ||
			availableS > nowS + 1e-6 ||
			endS < nowS - HISTORY_S ||
			endS - startS > HISTORY_S
		) {
			return false
		}

		var newest = -1
		for (i in 0 until count) {
			if (source[i] != sourceBlock) continue
			if (endpoint[i] == targetBlock) return false
			if (newest < 0 || end[newest] < end[i]) newest = i
		}
		if (newest >= 0 && endS <= end[newest]) return false
		if (replaces >= 0 && (newest < 0 || endpoint[newest] != replaces)) return false

		var kept = 0
		for (i in 0 until count) {
			if (end[i] < nowS - 2.0 * HISTORY_S) continue
			if (i != kept) {
				source[kept] = source[i]
				endpoint[kept] = endpoint[i]
				start[kept] = start[i]
				end[kept] = end[i]
				degrees[kept] = degrees[i]
				variance[kept] = variance[i]
			}
			kept++
		}
		if (kept == CAPACITY) return false
		source[kept] = sourceBlock
		endpoint[kept] = targetBlock
		start[kept] = startS
		end[kept] = endS
		degrees[kept] = delta
		variance[kept] = varDeg2
		count = kept + 1
		lastAvailable = max(lastAvailable, availableS)
		matrixReady = false
		return true
	}

	fun absolute(seq: Long, effectiveS: Double, nowS: Double, yaw: Double, sigma: Double): Boolean {
		rejectedOlderAnchor = false
		if (!effectiveS.isFinite() ||
			!nowS.isFinite() ||
			!yaw.isFinite() ||
			!sigma.isFinite() ||
			sigma <= 0.0 ||
			sigma > 10.00001 ||
			effectiveS < since ||
			effectiveS > nowS + 1e-6 ||
			nowS - effectiveS > HISTORY_S
		) {
			return false
		}
		if (anchorTime.isFinite() && (seq <= sequence || effectiveS < anchorTime)) {
			rejectedOlderAnchor = true
			return false
		}
		anchorTime = effectiveS
		anchorYaw = wrapDeg(yaw)
		anchorVariance = sigma * sigma
		sequence = seq
		gapStart = Double.NaN
		matrixReady = false
		return true
	}

	fun startGap(nowS: Double, applied: Double) {
		if (gapStart.isNaN() && anchorTime.isFinite() && applied.isFinite()) gapStart = nowS
	}

	/** Condition the physical increment trajectory on one observation per donor family. */
	private fun prepare(): Boolean {
		if (matrixReady) return true
		rows = 0
		for (i in 0 until count) {
			var f = 0
			while (f < rows && source[latest[f]] != source[i]) f++
			if (f == rows) {
				latest[f] = i
				previous[f] = -1
				rows++
			} else if (end[i] > end[latest[f]]) {
				latest[f] = i
			}
			if (end[i] <= anchorTime && (previous[f] < 0 || end[i] > end[previous[f]])) previous[f] = i
		}
		for (i in 0 until rows) {
			if (i and 3 == 0 && abortWork?.invoke() == true) return false
			val a = latest[i]
			val b = previous[i]
			to[i] = end[a]
			if (b >= 0 && end[a] > anchorTime) {
				from[i] = end[b]
				measured[i] = wrapDeg(degrees[a] - degrees[b])
				noise[i] = variance[a] + variance[b]
			} else {
				from[i] = start[a]
				measured[i] = degrees[a]
				noise[i] = variance[a]
			}
			val base = i * (i + 1) / 2
			for (j in 0..i) {
				val baseJ = j * (j + 1) / 2
				var value = PROCESS_VAR * max(0.0, min(to[i], to[j]) - max(from[i], from[j]))
				if (i == j) value += noise[i]
				for (k in 0 until j) value -= factor[base + k] * factor[baseJ + k]
				if (i == j && !(value > 0.0)) return false
				factor[base + j] = if (i == j) sqrt(value) else value / factor[baseJ + j]
			}
		}
		matrixReady = true
		return true
	}

	private fun increment(origin: Double, nowS: Double): Boolean {
		if (!prepare()) return false
		var supported = false
		incrementVariance = PROCESS_VAR * max(0.0, nowS - origin)
		for (i in 0 until rows) {
			val base = i * (i + 1) / 2
			var cov = PROCESS_VAR * max(0.0, min(to[i], nowS) - max(from[i], origin))
			if (cov > 0.0) supported = true
			for (j in 0 until i) cov -= factor[base + j] * solved[j]
			solved[i] = cov / factor[base + i]
			incrementVariance -= solved[i] * solved[i]
		}
		if (!supported) return false
		incrementVariance = max(0.0, incrementVariance)
		change = 0.0
		for (i in rows - 1 downTo 0) {
			var w = solved[i]
			for (j in i + 1 until rows) w -= factor[j * (j + 1) / 2 + i] * solved[j]
			solved[i] = w / factor[i * (i + 1) / 2 + i]
			change += solved[i] * measured[i]
		}
		return true
	}

	fun estimate(nowS: Double, nativeArm: Boolean): Boolean {
		if (!anchorTime.isFinite() || nowS < anchorTime || nowS - anchorTime > HISTORY_S) return false
		if (!nativeArm) {
			if (!gapStart.isFinite() || lastAvailable <= gapStart || nowS - lastAvailable > 11.5) return false
			if (!increment(gapStart, nowS) || incrementVariance > 100.0) return false
		}
		if (!increment(anchorTime, nowS) || (nativeArm && incrementVariance > 100.0)) return false
		target = wrapDeg(anchorYaw + change)
		targetVariance = anchorVariance + incrementVariance
		return true
	}
}

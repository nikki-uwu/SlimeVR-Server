package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.BackgroundReferenceResult
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.Companion.STRIDE_S
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.Companion.WINDOW_S
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.LyingArmResult
import dev.slimevr.tracking.processor.ik.IkDefaults.RAD_TO_DEG
import dev.slimevr.tracking.processor.ik.IkMath.wrapDeg
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

internal const val HALF = MAX_FRAMES / 2
internal const val GRID = 610
internal const val EDGE_PAD = 18
internal const val BAD = 1 shl 25
internal const val UP = 1 shl 26
internal const val SIT = 1 shl 27
internal const val LIE = 1 shl 28
internal const val KNEEL = 1 shl 29

// Non-overlapping post-filter arm-stage borrow layout in filter.c[0..FILTER_SIZE) and w.posture[0..MAX_FRAMES).
internal const val ARM_FORWARD_OFFSET = 0 // 48 * 180 = 8,640 doubles in filter.c[0..8640)
internal const val ARM_GUARD_SCORES_OFFSET = 11_200 // 63 * 42 = 2,646 doubles in filter.c[11200..13846)
internal const val ARM_GUARD_SAMPLE_OFFSET = HALF // 48 * 120 = 5,760 shorts in posture[7500..13260)

// Count primitive storage at the owner. Borrowed stage views are excluded.
internal val DoubleArray.payloadBytes get() = 8L * size
internal val LongArray.payloadBytes get() = 8L * size
internal val FloatArray.payloadBytes get() = 4L * size
internal val IntArray.payloadBytes get() = 4L * size
internal val ShortArray.payloadBytes get() = 2L * size
internal val ByteArray.payloadBytes get() = size.toLong()
internal val BooleanArray.payloadBytes get() = size.toLong()

internal object BgCancelled : RuntimeException(null, null, false, false)

internal class BgHistory {
	val straps = Array(9) { Gram() }
	val body = BodyPrior()
	val arms = Array(2) { ArmPrior() }
	val calibration = Array(MAX_SEGMENTS) { Calibration() }

	// A room yaw reset leaves the physical chest attachment unchanged.
	var shoulderMount = Double.NaN
	var shoulderSince = -1.0
		private set
	var until = 0.0
	var armUntil = 0.0
	var stand = 0.0
	var solved = Double.NEGATIVE_INFINITY
	var chestAnchorYaw = 0.0
	var chestAnchorVar = Double.POSITIVE_INFINITY
	var chestAnchorTime = Double.NEGATIVE_INFINITY
	var chestAnchorGauge = -1

	val payloadBytes
		get() = straps.sumOf { it.payloadBytes } +
			body.payloadBytes +
			arms.sumOf { it.payloadBytes } +
			calibration.sumOf { it.yaw.payloadBytes }

	fun clearChestAnchor() {
		chestAnchorYaw = 0.0
		chestAnchorVar = Double.POSITIVE_INFINITY
		chestAnchorTime = Double.NEGATIVE_INFINITY
		chestAnchorGauge = -1
	}

	fun copyFrom(src: BgHistory) {
		for (e in BodyHeading.edges) straps[e].copyFrom(src.straps[e])
		body.copyFrom(src.body)
		for (side in 0..1) arms[side].copyFrom(src.arms[side])
		for (i in calibration.indices) calibration[i].copyFrom(src.calibration[i])
		shoulderMount = src.shoulderMount
		shoulderSince = src.shoulderSince
		until = src.until
		armUntil = src.armUntil
		stand = src.stand
		solved = src.solved
		chestAnchorYaw = src.chestAnchorYaw
		chestAnchorVar = src.chestAnchorVar
		chestAnchorTime = src.chestAnchorTime
		chestAnchorGauge = src.chestAnchorGauge
	}

	fun chestShift(time: Double) {
		if (time > chestAnchorTime) clearChestAnchor()
		if (time <= shoulderSince) return
		shoulderSince = time
		shoulderMount = Double.NaN
		for (arm in arms) arm.clear()
	}

	fun retire(mask: Int) {
		for (e in BodyHeading.edges) {
			if (mask and endpoints(e) == 0) continue
			straps[e].clear()
			for (c in calibration) c.yaw[e] = Double.NaN
		}
		if (mask and 127 != 0) body.retire(mask)
		if (mask and 4 != 0) {
			shoulderMount = Double.NaN
			clearChestAnchor()
		}
		for (side in 0..1) {
			if (mask and (4 or (128 shl side)) != 0) arms[side].clear()
		}
	}

	fun clear() {
		retire(511)
		shoulderSince = -1.0
		body.gauge = -1
		for (arm in arms) arm.retiredSeq = 0L
		for (c in calibration) c.id = -1
		until = 0.0
		armUntil = 0.0
		stand = 0.0
		solved = Double.NEGATIVE_INFINITY
		clearChestAnchor()
	}
}

internal class Calibration {
	var id = -1
	val yaw = DoubleArray(9) { Double.NaN }

	fun copyFrom(other: Calibration) {
		id = other.id
		other.yaw.copyInto(yaw)
	}
}

internal class Span {
	var lo = 0
	var hi = 0
	var start = 0.0
	var stop = 0.0
	var g0 = 0
	var g1 = 0
	var medianDt = 0.02
	var gauge = 0
	var anchor = false
	var yaw = false
	var transport = 0
	val shift = DoubleArray(9)
	val compensation = DoubleArray(7)
	val priorQ = DoubleArray(7)
	val first = BodyEstimate()
	val last = BodyEstimate()

	val payloadBytes get() = shift.payloadBytes + compensation.payloadBytes + priorQ.payloadBytes + first.payloadBytes + last.payloadBytes
	val count get() = (hi - lo + 1) / 2
	fun nearest(t: Double) = g0 + ((t - start) * 2.0).toInt().coerceIn(0, g1 - g0 - 1)
}

/** Reusable window state. The pose thread writes the ring, the worker owns all scratch.
 * No writable references survive a publication except the history exchanged under lock. */
internal class BgWindow(private val epoch: AtomicLong) {
	val ring = BgSamples()
	val first = BackgroundReferenceResult()
	val second = BackgroundReferenceResult()
	var result = first
	val armFirst = LyingArmResult()
	val armSecond = LyingArmResult()
	var armResult = armFirst
	var prior = BgHistory()
	var next = BgHistory()
	val pacer = CooperativePacer()
	var geometryRevision = 0L
	var revision = 0L
	var lastSolved = 0L
	var dispatched = false
	var paced = false
	var calibrated = false
	var idle = false
	lateinit var geometry: BgGeometry
	var chestMount = Double.NaN
	var optical = 0
	val applied = DoubleArray(2)
	var anchored = 0
	val frozen = DoubleArray(54)
	var locked = 0
	var armCalMask = 0
	var armStrapMeasuredMask = 0
	val armGripRayAndDist = DoubleArray(8)
	var armGripValidMask = 0
	var start = 0L
	var end = 0L
	var n = 0
	var lag = 0.0
	var exit = 0.0
	val span = Array(MAX_SEGMENTS) { Span() }
	var spans = 0
	val status = IntArray(MAX_FRAMES)
	val timeGrid = DoubleArray(GRID)
	val a = FloatArray(HALF * 12)
	val b = FloatArray(HALF * 12)
	val neck = FloatArray(HALF * 3)
	val temp = DoubleArray(256)

	// Each span alternates filtering and body inference. All arm emissions follow
	// the last filter run. No view below may be retained by a history or a result.
	val signal = DoubleArray(maxOf(FILTER_SIZE, GRID * 28, BINS * CELLS))
	val samples = FloatArray(maxOf(2 * MAX_FRAMES, 6 * GRID * 7, HALF * 7))
	val indices = IntArray(HALF)
	val posture = ShortArray(MAX_FRAMES)
	val filter = BackgroundFilter(this)
	val body = BackgroundBody(this)
	val straps = BackgroundStraps(this)
	val arms = BackgroundArms(this)
	private val events = Array(MAX_SEGMENTS) { Gauge() }
	private val retired = LongArray(12)
	private var lowerBound = 0L
	private var dropPrior = false
	private var snapChestChanged = -1.0

	@Volatile
	private var armReadFence: Int = 0

	// Fixed-size worker arrays are allocated once, together with the window.
	val allocatedBytes = ring.payloadBytes +
		first.payloadBytes +
		second.payloadBytes +
		prior.payloadBytes +
		next.payloadBytes +
		applied.payloadBytes +
		frozen.payloadBytes +
		armGripRayAndDist.payloadBytes +
		span.sumOf { it.payloadBytes } +
		status.payloadBytes +
		timeGrid.payloadBytes +
		a.payloadBytes +
		b.payloadBytes +
		neck.payloadBytes +
		temp.payloadBytes +
		signal.payloadBytes +
		samples.payloadBytes +
		indices.payloadBytes +
		filter.payloadBytes +
		body.payloadBytes +
		straps.payloadBytes +
		arms.payloadBytes +
		events.sumOf { it.payloadBytes } +
		retired.payloadBytes +
		posture.payloadBytes

	// Until the next snapshot a replaced geometry may still be in use by the worker.
	fun retainedGeometryBytes(current: BgGeometry) = if (::geometry.isInitialized && geometry !== current) geometry.payloadBytes else 0L

	fun snapshot(bones: BgGeometry, fixed: Boolean, delay: Double, pacing: Boolean) {
		end = ring.end
		lowerBound = ring.floor
		start = max(lowerBound, end - MAX_FRAMES)
		ring.retired.copyInto(retired)
		for (i in events.indices) events[i].copyFrom(ring.gauges[i])
		next.copyFrom(prior)
		geometry = bones
		lag = if (delay.isFinite()) delay.coerceIn(0.0, WINDOW_S) else 15.0
		calibrated = fixed
		paced = pacing
		snapChestChanged = ring.chestChanged
		next.chestShift(snapChestChanged)
		chestMount = ring.chestMount
		result.mountObserved = chestMount.isFinite()
		revision = geometryRevision
		optical = ring.optical
	}

	private fun overwritten() = ring.writing - start >= CAPACITY - 64
	fun cancelled() = overwritten() || pacer.shouldAbort(result.solveEpoch, epoch.get())

	fun check() {
		// The pacer checks epoch and interrupt on entry and after waking.
		// Also guard against the producer overtaking us during the park.
		val abort = if (paced) overwritten() || pacer.maybeYieldNow(epoch) || overwritten() else cancelled()
		if (abort) throw BgCancelled
	}

	fun slot(i: Int) = index(start + i)
	fun time(i: Int) = ring.t[slot(i)]
	fun height(i: Int) = ring.position[slot(i) * 3 + 1].toDouble()
	fun lyingYRef() = if (next.stand > 0.0) max(0.85, next.stand) else max(0.85, geometry.stature)
	fun isLieSample(i: Int, yRef: Double) = status[i] and LIE != 0 || (element(i, 2, 4) < 0.45 && height(i) / yRef < 0.70)
	fun isLyingAnchorSample(i: Int, yRef: Double) = status[i] and LIE != 0 ||
		(height(i) / yRef < 0.70 && (element(i, 2, 4) < 0.55 || abs(element(i, 2, 3)) > 0.40 || element(i, 2, 5) > 0.55))
	fun active(e: Int) = (e >= 2 || !result.topologyMode6T) && optical and endpoints(e) == 0
	fun valid(i: Int, mask: Int) = status[i] and mask == mask
	fun measured(i: Int, mask: Int) = ring.measured[slot(i)].toInt() and mask == mask

	fun hasArmSample(i: Int): Boolean {
		val seq = start + i
		val c1 = ring.armCommitted
		val maxAge = ARM_RING_CAP - if (paced) 64L else 0L
		return seq >= lowerBound && seq < end && seq < c1 && c1 - seq <= maxAge && ring.writing - seq <= maxAge
	}

	fun armMeta(i: Int): Int {
		val seq = start + i
		val c1 = ring.armCommitted
		val maxAge = ARM_RING_CAP - if (paced) 64L else 0L
		if (seq < lowerBound || seq >= end || seq >= c1 || c1 - seq > maxAge) return 0
		val meta = ring.armMetaAt(seq)
		armReadFence = 1
		val w2 = ring.writing
		return if (w2 - seq <= maxAge) meta else 0
	}

	fun isHandRepeat(i: Int, side: Int): Boolean = armMeta(i) and (ARM_META_HREP_L shl side) != 0

	fun readArmAccel(i: Int, side: Int, out3: DoubleArray): Boolean {
		val seq = start + i
		val c1 = ring.armCommitted
		val maxAge = ARM_RING_CAP - if (paced) 64L else 0L
		if (seq < lowerBound || seq >= end || seq >= c1 || c1 - seq > maxAge) return false
		if (!ring.readArmAccelAt(seq, side, out3)) return false
		armReadFence = 1
		val w2 = ring.writing
		return w2 - seq <= maxAge
	}

	fun readHandQuat(i: Int, side: Int, out4: DoubleArray): Boolean {
		val seq = start + i
		val c1 = ring.armCommitted
		val maxAge = ARM_RING_CAP - if (paced) 64L else 0L
		if (seq < lowerBound || seq >= end || seq >= c1 || c1 - seq > maxAge) return false
		if (!ring.readHandQuatAt(seq, side, out4)) return false
		armReadFence = 1
		val w2 = ring.writing
		return w2 - seq <= maxAge
	}

	fun matrix(i: Int, k: Int, dst: DoubleArray) {
		val q = ring.q[k]
		val offset = slot(i) * 3
		val x = q[offset].toDouble()
		val y = q[offset + 1].toDouble()
		val z = q[offset + 2].toDouble()
		IkMath.quatToMat3(x, y, z, IkMath.positiveQuatW(x, y, z), dst)
	}

	fun element(i: Int, k: Int, m: Int): Double {
		val q = ring.q[k]
		val offset = slot(i) * 3
		val x = q[offset].toDouble()
		val y = q[offset + 1].toDouble()
		val z = q[offset + 2].toDouble()
		if (m == 4) return 1.0 - 2 * (x * x + z * z)
		if (m == 0) return 1.0 - 2 * (y * y + z * z)
		if (m == 8) return 1.0 - 2 * (x * x + y * y)
		val real = IkMath.positiveQuatW(x, y, z)
		return 2 *
			when (m) {
				1 -> x * y - z * real
				2 -> x * z + y * real
				3 -> x * y + z * real
				5 -> y * z - x * real
				6 -> x * z - y * real
				else -> y * z + x * real
			}
	}

	fun neckPoint(i: Int, axis: Int) = ring.position[slot(i) * 3 + axis] +
		geometry.head *
		element(i, 9, axis * 3 + 2) -
		geometry.neck *
		element(i, 9, axis * 3 + 1)

	fun run() {
		check()
		filter.invalidateCoefficients()
		split()
		arms.resetLyingPress()
		val r = result
		r.tSolveSec = time(n - 1)
		r.windowEndTSec = r.tSolveSec
		r.topologyMode6T = ring.flags[slot(n - 1)] and WAIST == 0
		r.hasLeftArm = ring.flags[slot(n - 1)] and 128 != 0
		r.hasRightArm = ring.flags[slot(n - 1)] and 256 != 0
		exit = max(0.0, r.tSolveSec + STRIDE_S - WINDOW_S)
		idle = !prepareSignals()
		val tail = span[spans - 1]
		if (idle || tail.g1 == tail.g0) {
			body.coast()
			if (BackgroundReferenceEstimator.lyingArmsEnabled &&
				(r.hasLeftArm || r.hasRightArm) &&
				arms.hasAnyLiveArmController() &&
				tail.hi - tail.lo >= 25 &&
				arms.tailIsLying(tail, r.tSolveSec)
			) {
				val tPub = max(tail.start, r.tSolveSec - lag)
				armResult.tPubSec = tPub
				armResult.windowEndTSec = r.windowEndTSec
				armResult.topologyMode6T = r.topologyMode6T
				if (body.prepareLyingChestAnchor(tail, tPub)) {
					armResult.chestAnchored = true
					armResult.chestYawDeg = wrapDeg(body.lyingChestYaw * RAD_TO_DEG)
					armResult.chestSigmaDeg = body.lyingChestSigmaDeg
					classify(tail)
					arms.estimateLying(tPub)
				}
			}
			check()
			return
		}

		straps.begin()
		body.begin()
		for (s in 0 until spans) {
			val part = span[s]
			if (s > 0 && part.start - span[s - 1].stop > 30.0) straps.onGap(part.start - span[s - 1].stop, part.start)
			if (part.g0 == part.g1) continue
			classify(part)
			filter.neckAcceleration(part)
			straps.fit(part, false)
			body.estimate(s, false)
			straps.fit(part, true)
			body.estimate(s, true)
		}
		body.finish()
		straps.finish()
		next.chestShift(body.chestShift)
		val lyingTail = BackgroundReferenceEstimator.lyingArmsEnabled &&
			(r.hasLeftArm || r.hasRightArm) &&
			arms.hasAnyLiveArmController() &&
			tail.hi - tail.lo >= 25 &&
			arms.tailIsLying(tail, r.tSolveSec)
		if (lyingTail) {
			armResult.tPubSec = r.tPubSec
			armResult.windowEndTSec = r.windowEndTSec
			armResult.topologyMode6T = r.topologyMode6T
		}
		if (lyingTail && body.prepareLyingChestAnchor(tail, r.tPubSec)) {
			armResult.chestAnchored = true
			armResult.chestYawDeg = wrapDeg(body.lyingChestYaw * RAD_TO_DEG)
			armResult.chestSigmaDeg = body.lyingChestSigmaDeg
			arms.estimateLying(r.tPubSec)
		} else {
			arms.estimate()
		}
		next.until = max(next.until, exit)
		next.solved = r.tSolveSec
		r.valid = true
		check()
	}

	/** Walk backwards. A ninth reset discards the oldest interval, never joins two gauges. */
	private fun split() {
		val target = max(next.until, ring.t[index(end - 1)] - WINDOW_S)
		var hi = end
		spans = 0
		dropPrior = false
		while (hi > start) {
			if (spans == MAX_SEGMENTS) {
				dropPrior = true
				break
			}
			var lo = hi - 1
			val id = ring.gaugeId[index(lo)]
			while (lo > start) {
				if (lo.toInt() and 255 == 0) check()
				val prior = index(lo - 1)
				if (ring.t[prior] < target || ring.gaugeId[prior] != id || ring.t[index(lo)] - ring.t[prior] > 30.0) break
				lo--
			}
			span[spans++].hi = (hi - end).toInt()
			hi = lo
			if (hi > start && ring.t[index(hi - 1)] < target) break
		}
		start = hi
		n = (end - start).toInt()
		if (dropPrior) {
			val prevShoulder = next.shoulderSince
			val rs0 = next.arms[0].retiredSeq
			val rs1 = next.arms[1].retiredSeq
			val le0 = next.arms[0].lastEvidence
			val le1 = next.arms[1].lastEvidence
			val lie0 = next.arms[0].lyingEvidence
			val lie1 = next.arms[1].lyingEvidence
			val g0 = next.arms[0].gauge
			val g1 = next.arms[1].gauge
			next.clear()
			next.chestShift(max(prevShoulder, snapChestChanged))
			next.arms[0].retiredSeq = rs0
			next.arms[1].retiredSeq = rs1
			if (snapChestChanged <= prevShoulder) {
				if (maxOf(retired[2], retired[7], retired[10]) <= rs0) {
					next.arms[0].lastEvidence = le0
					next.arms[0].lyingEvidence = lie0
					next.arms[0].gauge = g0
				}
				if (maxOf(retired[2], retired[8], retired[11]) <= rs1) {
					next.arms[1].lastEvidence = le1
					next.arms[1].lyingEvidence = lie1
					next.arms[1].gauge = g1
				}
			}
		}
		var cursor = 0
		var lo = 0
		for (s in 0 until spans / 2) {
			val k = spans - 1 - s
			val v = span[s]
			span[s] = span[k]
			span[k] = v
		}
		for (s in 0 until spans) {
			val part = span[s]
			part.lo = lo
			part.hi += n
			part.start = time(lo)
			part.stop = time(part.hi - 1)
			part.gauge = ring.gaugeId[slot(lo)]
			val event = events[part.gauge and (MAX_SEGMENTS - 1)]
			val known = event.id == part.gauge
			val atReset = known && event.sequence == start + lo
			part.anchor = atReset && event.type != BgReset.MOUNT_ONLY
			part.yaw = atReset && event.type == BgReset.YAW && s != 0 && part.start - span[s - 1].stop <= GAP
			part.transport = if (part.yaw) event.known else 0
			event.shift.copyInto(part.shift)
			if (known) event.compensation.copyInto(part.compensation) else part.compensation.fill(0.0)
			part.g0 = cursor
			val duration = part.stop - part.start
			if (part.hi - lo >= 10) cursor += max(1, (duration * 2.0).roundToInt())
			if (cursor > GRID) throw BgCancelled
			part.g1 = cursor
			for (g in part.g0 until part.g1) timeGrid[g] = part.start + min(duration / 2.0, 0.25) + (g - part.g0) * 0.5
			part.medianDt = cadence(part)
			lo = part.hi
		}
	}

	private fun cadence(part: Span): Double {
		val stride = max(1, (part.hi - part.lo - 1) / temp.size)
		var count = 0
		var i = part.lo
		while (i + 1 < part.hi && count < temp.size) {
			val d = time(i + 1) - time(i)
			if (d in 1e-4..GAP) temp[count++] = d
			i += stride
		}
		return if (count > 0) IkMath.medianInPlace(temp, count) else 0.02
	}

	private fun prepareSignals(): Boolean {
		status.fill(0, 0, n)
		for (i in max(-EDGE_PAD, (lowerBound - start).toInt()) until n) {
			if (i and 255 == 0) check()
			var mask = ring.flags[slot(i)]
			if (mask and CUT != 0 || (i > 0 && time(i) - time(i - 1) > GAP)) {
				mask = mask or CUT
				for (j in max(0, i - EDGE_PAD)..min(n - 1, i + EDGE_PAD)) status[j] = status[j] or BAD
			}
			if (i < 0) continue
			for (k in 0..11) {
				if (i + start < retired[k]) {
					mask = mask and (1 shl k).inv()
					if (k < 7) mask = mask and (1 shl (ACC + k)).inv()
				}
			}
			status[i] = status[i] or mask
		}
		for (side in 0..1) {
			val cutoff = maxOf(retired[2], retired[7 + side], retired[10 + side])
			if (cutoff > next.arms[side].retiredSeq) {
				next.arms[side].clear()
				next.arms[side].retiredSeq = cutoff
			}
		}
		var sum = 0.0
		var count = 0
		var possible = 0
		for (i in 0 until n) {
			if (i and 255 == 0) check()
			if (!valid(i, HMD or 4) || status[i] and BAD != 0) continue
			val y = height(i)
			val ch = element(i, 2, 4)
			if (ch > 0.50 && y > 0.65 * max(0.85, next.stand)) possible++
			if (valid(i, 25) &&
				ch > 0.72 &&
				y > 0.85 &&
				element(i, 0, 4) > 0.72 &&
				element(i, 3, 4) > 0.70 &&
				element(i, 4, 4) > 0.70
			) {
				sum += y
				count++
			}
		}
		if (count >= 25) {
			val elapsed = (result.tSolveSec - next.solved).coerceIn(1.0, 120.0)
			val alpha = if (next.stand == 0.0) 1.0 else 1.0 - exp(-elapsed * 0.0118891648)
			next.stand += alpha * (sum / count - next.stand)
		}
		return possible >= 25
	}

	/** Smooth each real orientation separately. Absent legs cannot attest to standing,
	 * nor may an absent shin veto motion of an independently supported upper body. */
	private fun classify(p: Span) {
		posture.fill(0, p.lo, p.hi)
		for (k in 0..6) {
			filter.runs(p, 1 shl k) {
				filter.load { i -> element(i, k, 4) }
				filter.butter(4.0)
				filter.emit { i, up ->
					var flags = if (up > (if (k == 2) 0.72 else 0.70)) 1 shl k else 0
					if (k < 3 && up > 0.60) flags = flags or (1 shl (k + 7))
					if (k > 2 && up < (if (k < 5) 0.40 else 0.35)) flags = flags or (1 shl (k + 7))
					if (k >= 3 && k <= 4 && up > 0.50) flags = flags or (1 shl 14)
					if (k == 2 && up < 0.45) flags = flags or (1 shl 15)
					posture[i] = (posture[i].toInt() or flags).toShort()
				}
			}
		}
		var count = 0
		val stride = (p.hi - p.lo + temp.size - 1) / temp.size
		var i = p.lo
		while (i < p.hi && count < temp.size) {
			if (posture[i].toInt() and 124 == 124 && valid(i, HMD)) temp[count++] = height(i)
			i += stride
		}
		val standing = if (count >= 10) {
			IkMath.sortInPlace(temp, count)
			max(0.80, IkMath.percentileSorted(temp, count, 80.0))
		} else {
			max(0.85, next.stand)
		}
		for (j in p.lo until p.hi) {
			if (j and 255 == 0) check()
			if (!valid(j, HMD) || status[j] and BAD != 0) continue
			val pose = posture[j].toInt()
			val orientation = pose shr 7
			val y = height(j) / standing
			val waist = if (result.topologyMode6T) 1 else 2
			val postureFlag = when {
				y < 0.70 && pose < 0 -> LIE
				orientation and 96 == 96 && pose and (1 shl 14) != 0 -> KNEEL
				orientation and 24 == 24 && y < 0.88 -> SIT
				y > 0.75 && orientation and 4 != 0 && (!valid(j, waist) || orientation and waist != 0) -> UP
				else -> 0
			}
			status[j] = status[j] or postureFlag
		}
	}
}

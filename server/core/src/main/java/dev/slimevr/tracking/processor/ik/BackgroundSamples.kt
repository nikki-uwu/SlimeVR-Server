package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.IkMath.sq
import dev.slimevr.tracking.processor.skeleton.HighRateRecorder
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

internal const val MAX_FRAMES = 15_000
internal const val MAX_SEGMENTS = 8
internal const val GAP = 0.15
internal const val CAPACITY = 16_384
internal const val HMD = 1 shl 9
internal const val HAND = 1 shl 10
internal const val HAND_CARRIED = 1 shl 12
internal const val CUT = 1 shl 12
internal const val ACC = 13
internal const val WAIST = 1 shl 20
internal const val JUMP = 1 shl 21
internal const val FROZEN = 1 shl 23
internal const val ARM_RETIRED_LEFT = 1
internal const val ARM_RETIRED_RIGHT = 2
internal const val ARM_RETIRED_CHEST_SLIP = 4

internal fun endpoints(e: Int) = (1 shl BodyHeading.parent[e]) or (1 shl BodyHeading.child[e])
internal fun index(seq: Long) = seq.toInt() and (CAPACITY - 1)

internal class BgGeometry(
	val head: Double = 0.08,
	val neck: Double = 0.145,
	val chest: Double = 0.39982,
	val waist: Double = 0.18464,
	val hip: Double = 0.041,
	hipsWidth: Double = 0.26,
	val thigh: Double = 0.418,
	val shin: Double = 0.508,
	val width: Double = 0.35,
	val drop: Double = 0.08,
	val upper: Double = 0.26,
	val lower: Double = 0.25,
) {
	val stature = (neck + chest + waist + hip + thigh + shin + 0.02).coerceIn(1.0, 2.2)
	val nominal = OnlineTrackerPositionEstimator.buildAnatColdPriors(
		chest / 2, chest / 2, waist, hip, thigh, shin, upper, hipsWidth, width,
	)
	val neckLever = doubleArrayOf(0.0, max(0.15, 0.75 * chest), 0.0)
	val payloadBytes get() = neckLever.payloadBytes + nominal.sumOf { it.payloadBytes }
}

internal enum class BgReset { START, FULL, MOUNT, MOUNT_ONLY, YAW }

internal class Gauge {
	var id = -1
	var type = BgReset.START
	var sequence = -1L
	var time = 0.0
	var known = 0
	val shift = DoubleArray(9)
	val compensation = DoubleArray(7)

	val payloadBytes get() = shift.payloadBytes + compensation.payloadBytes

	fun copyFrom(other: Gauge) {
		id = other.id
		type = other.type
		sequence = other.sequence
		time = other.time
		known = other.known
		other.shift.copyInto(shift)
		other.compensation.copyInto(compensation)
	}
}

/** Same analog anti-alias response on every position, orientation and acceleration.
 * Seed each channel at the first valid measurement of its own continuous run. */
private class AntiAlias {
	val input = DoubleArray(70)
	val out = DoubleArray(70)
	private val prev = DoubleArray(70)
	private val velocity = DoubleArray(70)
	private var ee = 0.0
	private var ev = 0.0
	private var ve = 0.0
	private var vv = 0.0
	private var cached = -1.0

	val payloadBytes get() = input.payloadBytes + out.payloadBytes + prev.payloadBytes + velocity.payloadBytes

	fun begin(dt: Double) {
		if (abs(dt - cached) <= 1e-9) return
		cached = dt
		val rate = 2 * PI * 12.0 * DspFilters.ZETA_BUTTER2
		val x = dt * rate
		val decay = exp(-x)
		val c = decay * cos(x)
		val s = decay * sin(x)
		ee = c + s
		ev = s / rate
		ve = -2 * rate * s
		vv = c - s
	}

	fun filter(offset: Int, n: Int, seed: Boolean) {
		val flip = !seed && n == 4 && dot4(input, offset, prev, offset) < 0.0
		for (i in offset until offset + n) {
			val sample = if (flip) -input[i] else input[i]
			if (seed) {
				out[i] = sample
				velocity[i] = 0.0
			} else {
				val u = 0.5 * (prev[i] + sample)
				val error = out[i] - u
				val v = velocity[i]
				out[i] = DspFilters.flushDenormal(u + ee * error + ev * v)
				velocity[i] = DspFilters.flushDenormal(ve * error + vv * v)
			}
			prev[i] = sample
		}
	}
}

private fun dot4(x: DoubleArray, i: Int, y: DoubleArray, j: Int): Double = x[i] * y[j] + x[i + 1] * y[j + 1] + x[i + 2] * y[j + 2] + x[i + 3] * y[j + 3]

private fun moved(x: DoubleArray, i: Int, y: DoubleArray, j: Int) = sq(x[i] - y[j]) + sq(x[i + 1] - y[j + 1]) + sq(x[i + 2] - y[j + 2])

private fun angle(x: DoubleArray, y: DoubleArray, i: Int) = IkMath.quatAngleDeg(x[i], x[i + 1], x[i + 2], x[i + 3], y[i], y[i + 1], y[i + 2], y[i + 3])

/** Single writer. A committed position is never edited. Producer state and reset metadata
 * are copied under the estimator monitor before the solver touches any samples. */
internal class BgSamples {
	// Packed unit quaternions (positive real hemisphere). Each channel is < 512 KiB.
	val q = Array(10) { FloatArray(CAPACITY * 3) }
	val accel = Array(7) { FloatArray(CAPACITY * 3) }
	val position = FloatArray(CAPACITY * 3)
	val hand = Array(2) { FloatArray(CAPACITY * 3) }
	val t = DoubleArray(CAPACITY)
	val flags = IntArray(CAPACITY)
	val measured = ShortArray(CAPACITY)
	private val receipts = Array(2) { LongArray(12) }
	val gaugeId = IntArray(CAPACITY)
	val gauges = Array(MAX_SEGMENTS) { Gauge() }
	val retired = LongArray(12)
	var tick = 0L
		private set
	var end = 0L
		private set

	@Volatile var writing = 0L
		private set
	var floor = 0L
		private set
	var interrupted = true
		private set
	var chestMount = Double.NaN
		private set
	var optical = 0
		private set
	private var gauge = 0
	private val aa = AntiAlias()
	private val previous = DoubleArray(70)
	private val rawHand = DoubleArray(6)
	private val rawPose = DoubleArray(70)
	private val handFreeze = DoubleArray(2)
	private val handSource = arrayOfNulls<Tracker>(2)
	private val lastStamp = LongArray(2)
	private val rawBefore = DoubleArray(81)
	private val change = DoubleArray(9)
	private val hands = arrayOfNulls<Tracker>(2)
	private var lastResolveNs = 0L
	private var pendingYaw = false
	private var preValid = 0
	private var lastValid = 0
	private var priorPush = 0
	private var nextNs = 0L
	private var bad = 0
	private var lastHeadChange = 0L
	private var oldHead: Tracker? = null
	private var chestSlip = false
	private var retiredEvent = 0
	var chestChanged = -1.0
		private set

	init {
		receipts[1][10] = -2L
		receipts[1][11] = -2L
	}

	val payloadBytes
		get() = q.sumOf { it.payloadBytes } +
			accel.sumOf { it.payloadBytes } +
			hand.sumOf { it.payloadBytes } +
			position.payloadBytes +
			t.payloadBytes +
			flags.payloadBytes +
			measured.payloadBytes +
			gaugeId.payloadBytes +
			receipts.sumOf { it.payloadBytes } +
			gauges.sumOf { it.payloadBytes } +
			retired.payloadBytes +
			aa.payloadBytes +
			previous.payloadBytes +
			rawHand.payloadBytes +
			rawPose.payloadBytes +
			handFreeze.payloadBytes +
			lastStamp.payloadBytes +
			rawBefore.payloadBytes +
			change.payloadBytes

	fun seconds(n: Int) = t[index(end - 1)] - t[index(end - n)]

	fun interrupt() {
		interrupted = true
		nextNs = 0L
		lastValid = 0
		priorPush = 0
		bad = 0
		handFreeze.fill(0.0)
		for (stamps in receipts) stamps.fill(0L)
		receipts[1][10] = -2L
		receipts[1][11] = -2L
	}

	fun discard() {
		floor = end
		interrupt()
	}

	fun reset(kind: BgReset, counter: Int) {
		if (kind != BgReset.YAW) discard()
		receipts[1][10] = -2L
		receipts[1][11] = -2L
		gauge = counter
		val event = gauges[counter and (MAX_SEGMENTS - 1)]
		event.type = kind
		event.sequence = -1
		event.id = counter
		event.known = 0
		event.shift.fill(0.0)
		event.compensation.fill(0.0)
		pendingYaw = kind == BgReset.YAW
	}

	fun retire(mask: Int) {
		for (k in 0..8) {
			if (mask and (1 shl k) != 0) retired[k] = end
		}
		if (mask and 4 != 0) {
			for (side in 0..1) retired[10 + side] = end
		}
		if (mask and (4 or 128) != 0) receipts[1][10] = -2L
		if (mask and (4 or 256) != 0) receipts[1][11] = -2L
	}

	fun setCompensation(yc: DoubleArray) {
		val entry = gauges[gauge and (MAX_SEGMENTS - 1)]
		if (entry.id == gauge) yc.copyInto(entry.compensation)
	}

	private fun stampReset(bus: FrontEndSignalBus, time: Double, fresh: Int) {
		val event = gauges[gauge and (MAX_SEGMENTS - 1)]
		if (event.id == gauge && event.sequence < 0) {
			event.sequence = end
			event.time = time
			if (pendingYaw && tick != 0L && bus.lastTickNs - tick <= 150_000_000L) {
				event.known = fresh and preValid and 511
				for (k in 0..8) {
					if (event.known and (1 shl k) == 0) continue
					IkMath.mat3MulTransB(bus.rAdjLatest, k * 9, rawBefore, k * 9, change)
					event.shift[k] = IkMath.verticalYawRadFromMat3(change)
				}
			}
			pendingYaw = false
		}
	}

	private fun resolveHands(s: HumanSkeleton, now: Long) {
		if (now - lastResolveNs < 1_000_000_000L && lastResolveNs != 0L) return
		lastResolveNs = now
		val left = s.leftHandTracker
		val right = s.rightHandTracker
		if (s.highRateRecorder.fallbackTrackersOverride != null || s.humanPoseManager.server != null) {
			hands[0] = if (left == null) HighRateRecorder.resolveControllerTracker(s, true, right) else null
			hands[1] = if (right == null) HighRateRecorder.resolveControllerTracker(s, false, left ?: hands[0]) else null
		}
	}

	private fun readHand(side: Int, source: Tracker?, now: Long): Boolean {
		if (source == null || !source.status.sendData || !source.hasPosition) return false
		if (source !== handSource[side]) {
			if (handSource[side] != null) {
				retired[10 + side] = end
				bad = bad or (JUMP shl side)
				retiredEvent = retiredEvent or (1 shl side)
			}
			handSource[side] = source
			lastStamp[side] = 0L
			receipts[0][10 + side] = 0L
			receipts[1][10 + side] = -2L
		}
		val stamp = source.lastDataTickNs
		if (stamp <= 0L || stamp < lastStamp[side] || (now - stamp) * 1e-6 > IkDefaults.hardPacketAgeMs(source)) return false
		lastStamp[side] = stamp
		val p = source.position
		if (!IkMath.isFiniteVec3(p) || p.x * p.x + p.y * p.y + p.z * p.z <= 1e-8f) return false
		val i = 64 + side * 3
		aa.input[i] = p.x.toDouble()
		aa.input[i + 1] = p.y.toDouble()
		aa.input[i + 2] = p.z.toDouble()
		return true
	}

	private fun readPose(bus: FrontEndSignalBus): Int {
		val x = aa.input
		var valid = bus.orientationFreshMask and bus.slotOpticalMask.inv() and 511
		for (k in 0..6) {
			if (bus.slotFresh[k] && valid and (1 shl k) != 0) {
				bus.xNow.copyInto(x, k * 3, k * 12, k * 12 + 3)
				valid = valid or (1 shl (ACC + k))
			}
		}
		bus.qAdjLatest.copyInto(x, 24)
		bus.pHmd.copyInto(x, 21)
		bus.qHmd.copyInto(x, 60)
		return valid or HMD
	}

	fun ingest(s: HumanSkeleton, bus: FrontEndSignalBus, now: Long, time: Double, mounting: OnlineMountingEstimator): Int {
		if (tick >= now && tick > 0) return 0
		retiredEvent = 0
		val dt = (now - tick) * 1e-9
		if (dt > GAP || s.headTracker !== oldHead) interrupt()
		oldHead = s.headTracker
		val x = aa.input
		var valid = readPose(bus)
		val dp = moved(x, 21, previous, 21)
		val dq = angle(x, previous, 60)
		if (dp > 0.25 * 0.25 || dq > 30.0) interrupt()
		if (interrupted || dp >= 1e-14 || dq >= 1e-7) lastHeadChange = now
		if (now - lastHeadChange >= 60_000_000L) valid = valid and HMD.inv()
		resolveHands(s, now)
		val left = s.leftHandTracker ?: hands[0]
		val right = s.rightHandTracker ?: hands[1]
		if (readHand(0, left, now)) valid = valid or HAND
		if (right !== left && readHand(1, right, now)) valid = valid or (HAND shl 1)

		val cut = lastValid xor valid
		bad = bad or (lastValid and valid.inv())
		aa.begin(dt.coerceIn(1e-6, GAP))
		for (k in 0..9) {
			val bit = 1 shl k
			if (valid and bit != 0) aa.filter(24 + k * 4, 4, cut and bit != 0)
			if (k < 7 && valid and (bit shl ACC) != 0) aa.filter(k * 3, 3, cut and (bit shl ACC) != 0)
		}
		if (valid and HMD != 0) aa.filter(21, 3, cut and HMD != 0)
		for (side in 0..1) {
			val bit = HAND shl side
			if (valid and bit != 0) aa.filter(64 + side * 3, 3, cut and bit != 0 || bad and (JUMP shl side) != 0)
		}
		lastValid = valid
		x.copyInto(previous)
		val slip = mounting.chestSlipping
		if (slip) {
			chestChanged = time
			retired[10] = end
			retired[11] = end
			receipts[1][10] = -2L
			receipts[1][11] = -2L
			if (!chestSlip) retiredEvent = retiredEvent or ARM_RETIRED_CHEST_SLIP
		}
		chestSlip = slip
		if (now >= nextNs) {
			stampReset(bus, time, valid)
			chestMount = mounting.supportedChestMountRad
			optical = bus.slotOpticalMask
			recordSupport(bus, valid)
			push(time, valid, bus.hasWaist)
			if (slip) {
				retired[10] = end
				retired[11] = end
				receipts[1][10] = -2L
				receipts[1][11] = -2L
			}
			nextNs = DspFilters.nextDeadlineNs(now, nextNs, 20_000_000L)
			bad = 0
			interrupted = false
		}
		preValid = valid
		bus.rAdjLatest.copyInto(rawBefore)
		tick = now
		return retiredEvent
	}

	// Two interleaved histories for body/HMD 25 Hz decimation phases.
	// For hands, receipts[0] holds the last unique packet stamp and receipts[1] holds its first
	// 50 Hz sequence: a held packet may carry at most one adjacent slot for alternate-parity
	// 25 Hz decimation, tagged HAND_CARRIED so arm evidence stays pinned to end - 1.
	private fun recordSupport(bus: FrontEndSignalBus, valid: Int) {
		writing = end + 1
		val stamps = receipts[(end and 1L).toInt()]
		var fresh = 0
		for (k in 0..9) {
			val bit = 1 shl k
			if (valid and bit == 0) continue
			val stamp = if (k == 9) bus.hmdSampleNs else bus.slotSampleNs[k]
			if (stamp != stamps[k]) fresh = fresh or bit
			stamps[k] = stamp
		}
		for (side in 0..1) {
			val bit = HAND shl side
			if (valid and bit == 0) continue
			val stamp = lastStamp[side]
			val k = 10 + side
			if (stamp != receipts[0][k]) {
				fresh = fresh or bit
				receipts[0][k] = stamp
				receipts[1][k] = end
			} else if (end == receipts[1][k] + 1L) {
				fresh = fresh or bit or (HAND_CARRIED shl side)
			}
		}
		measured[index(end)] = fresh.toShort()
	}

	private fun push(time: Double, valid: Int, hasWaist: Boolean) {
		val i = index(end)
		val off = i * 3
		val y = aa.out
		var usable = valid and bad.inv()
		if (interrupted) usable = usable or CUT
		if (hasWaist) usable = usable or WAIST
		for (k in 0..9) {
			val start = 24 + 4 * k
			val n2 = dot4(y, start, y, start)
			if (!(n2 > 1e-24) || !n2.isFinite()) {
				usable = usable and (1 shl k).inv()
				continue
			}
			val scale = (if (y[start + 3] < 0.0) -1 else 1) / sqrt(n2)
			for (d in 0..2) q[k][off + d] = (scale * y[start + d]).toFloat()
		}
		for (k in 0..6) {
			for (d in 0..2) accel[k][off + d] = y[k * 3 + d].toFloat()
		}
		for (d in 0..2) position[off + d] = y[21 + d].toFloat()
		val dt = if (end > floor) time - t[index(end - 1)] else 0.0
		val x = aa.input
		val moving = dt > 0.0 && moved(x, 21, rawPose, 21) > sq(0.05 * dt)
		for (side in 0..1) {
			val bit = HAND shl side
			val h = side * 3
			val src = 64 + h
			val ok = usable and priorPush and bit != 0 && dt > 0.0 && dt <= GAP
			val d2 = moved(x, src, rawHand, h)
			handFreeze[side] = if (ok && d2 < 1e-12) handFreeze[side] + dt else 0.0
			val turning = valid and (1 shl (7 + side)) != 0 && angle(x, rawPose, 52 + side * 4) > 10 * dt
			if (handFreeze[side] >= if (moving || turning) 0.20 else 0.50) {
				usable = usable or (FROZEN shl side)
			}
			if ((ok && d2 > sq(4.5 * dt)) || bad and (JUMP shl side) != 0) usable = usable or (JUMP shl side)
			for (d in 0..2) {
				rawHand[h + d] = x[src + d]
				hand[side][off + d] = y[src + d].toFloat()
			}
		}
		priorPush = usable
		x.copyInto(rawPose)
		t[i] = time
		flags[i] = usable
		gaugeId[i] = gauge
		end++
	}
}

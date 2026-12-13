package dev.slimevr.tracking.processor.ik

import dev.slimevr.config.ArmsResetModes
import dev.slimevr.tracking.processor.skeleton.HighRateRecorder
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.udp.UDPDevice
import kotlin.math.max
import kotlin.math.min

/**
 * Frame-major raw IMUs. Pages grow independently, never copying the whole capture or
 * crossing the 512 KiB humongous threshold on a 128 MiB G1 heap.
 */
class CaptureFloats(val size: Int) {
	/** A short, already bounded LiveSwap snapshot fits in one page. */
	constructor(flat: FloatArray) : this(flat.size) {
		require(flat.size in 1 until 131068)
		direct = flat
	}

	private var direct: FloatArray? = null
	private val pages = arrayOfNulls<FloatArray>((size + 65535) ushr 16)

	operator fun get(index: Int): Float {
		val data = direct
		if (data != null) return data[index]
		val page = pages[index ushr 16] ?: return 0f
		return page[index and 65535]
	}

	operator fun set(index: Int, x: Float) {
		val data = direct
		if (data != null) {
			data[index] = x
			return
		}
		val p = index ushr 16
		val page = pages[p] ?: FloatArray(min(65536, size - (p shl 16))).also { pages[p] = it }
		page[index and 65535] = x
	}

	internal fun move(from: Int, to: Int, length: Int) {
		for (i in 0 until length) this[to + i] = this[from + i]
	}
}

/** A single writer owns a capture until stop. No tracker or skeleton goes to the solver. */
internal class IkCaptureBuffer(val slots: Int = UnifiedCalibrationSolver.MAX_BODY_SLOTS) {
	companion object {
		const val DEFAULT_MAX_FRAMES = 24_000
		private const val INITIAL_PERIOD_NS = 5_000_000L
		private const val CAPTURE_AGE_NS = 100_000_000L
	}

	class Hand {
		private var _present: BooleanArray? = null
		private var _position: FloatArray? = null
		private var _rotated: BooleanArray? = null
		private var _rotation: FloatArray? = null
		private var _needReset: BooleanArray? = null

		val present: BooleanArray get() = _present ?: BooleanArray(DEFAULT_MAX_FRAMES).also { _present = it }
		val position: FloatArray get() = _position ?: FloatArray(DEFAULT_MAX_FRAMES * 3).also { _position = it }
		val rotated: BooleanArray get() = _rotated ?: BooleanArray(DEFAULT_MAX_FRAMES).also { _rotated = it }
		val rotation: FloatArray get() = _rotation ?: FloatArray(DEFAULT_MAX_FRAMES * 4).also { _rotation = it }
		val needReset: BooleanArray get() = _needReset ?: BooleanArray(DEFAULT_MAX_FRAMES) { true }.also { _needReset = it }

		internal fun presentOrNull(): BooleanArray? = _present
		internal fun positionOrNull(): FloatArray? = _position
		internal fun rotatedOrNull(): BooleanArray? = _rotated
		internal fun rotationOrNull(): FloatArray? = _rotation
		internal fun needResetOrNull(): BooleanArray? = _needReset

		fun move(from: Int, to: Int) {
			_present?.let { it[to] = it[from] }
			_rotated?.let { it[to] = it[from] }
			_needReset?.let { it[to] = it[from] }
			_position?.let { it.copyInto(it, to * 3, from * 3, from * 3 + 3) }
			_rotation?.let { it.copyInto(it, to * 4, from * 4, from * 4 + 4) }
		}

		fun read(i: Int, tr: Tracker?, fromController: Boolean, now: Long) {
			if (tr == null || !tr.status.sendData || !tr.hasPosition) {
				_present?.set(i, false)
				_rotated?.set(i, false)
				_needReset?.set(i, true)
				return
			}
			val stamp = tr.lastDataTickNs
			if (stamp <= 0L || now - stamp > CAPTURE_AGE_NS) {
				_present?.set(i, false)
				_rotated?.set(i, false)
				_needReset?.set(i, true)
				return
			}
			val p = tr.position
			if (!IkMath.isFiniteVec3(p)) {
				_present?.set(i, false)
				_rotated?.set(i, false)
				_needReset?.set(i, true)
				return
			}
			present[i] = true
			val pos = position
			pos[i * 3] = p.x
			pos[i * 3 + 1] = p.y
			pos[i * 3 + 2] = p.z
			needReset[i] = tr.needReset || !fromController
			if (tr.hasRotation) {
				val q = tr.getRotation()
				if (IkMath.isFiniteNonZeroQuat(q)) {
					rotated[i] = true
					val rot = rotation
					rot[i * 4] = q.x
					rot[i * 4 + 1] = q.y
					rot[i * 4 + 2] = q.z
					rot[i * 4 + 3] = q.w
					return
				}
			}
			_rotated?.set(i, false)
		}
	}

	val t = DoubleArray(DEFAULT_MAX_FRAMES)
	val hPos = FloatArray(DEFAULT_MAX_FRAMES * 3)
	val hRot = FloatArray(DEFAULT_MAX_FRAMES * 4)
	val valid = IntArray(DEFAULT_MAX_FRAMES)
	val q = CaptureFloats(DEFAULT_MAX_FRAMES * slots * 4)
	val a = CaptureFloats(DEFAULT_MAX_FRAMES * slots * 3)
	val left = Hand()
	val right = Hand()
	val arms = Array(slots) { ArmsResetModes.BACK }
	val isImu = BooleanArray(slots) { true }
	val hasAcceleration = BooleanArray(slots) { true }
	val mountable = BooleanArray(slots) { true }
	val priorPolarityO24Idx = IntArray(slots)
	val priorPolarityQuarantined = BooleanArray(slots)
	private val priorCaptured = BooleanArray(slots)
	private val priorHwGen = LongArray(slots) { -1L }
	private val priorProtoVer = IntArray(slots) { -1 }
	private val hands = HandFallbackCache()
	private val lastStamp = LongArray(slots)
	private val lastAccelStamp = LongArray(slots)
	private var lastHead = 0L
	private var lastNs = Long.MIN_VALUE
	private var nextNs = Long.MIN_VALUE
	private var startNs = Long.MIN_VALUE
	private var stride = 1
	private var sequence = 0
	private var runStart = 0
	var count = 0
		private set
	var turns = 0
		private set
	var bends = 0
		private set
	val duration get() = if (count < 2) 0.0 else t[count - 1] - t[0]

	fun gap() {
		runStart = count
		lastNs = Long.MIN_VALUE
		nextNs = Long.MIN_VALUE
		hands.clear()
	}

	private fun move(from: Int, to: Int) {
		t[to] = t[from]
		valid[to] = valid[from]
		hPos.copyInto(hPos, to * 3, from * 3, from * 3 + 3)
		hRot.copyInto(hRot, to * 4, from * 4, from * 4 + 4)
		q.move(from * slots * 4, to * slots * 4, slots * 4)
		a.move(from * slots * 3, to * slots * 3, slots * 3)
		left.move(from, to)
		right.move(from, to)
	}

	fun discardBefore(first: Int) {
		if (first == 0) return
		for (i in first until count) move(i, i - first)
		count -= first
		runStart = 0
		sequence = count
	}

	private fun reserve(): Int {
		if (count >= DEFAULT_MAX_FRAMES) {
			for (i in 1 until count / 2) move(i * 2, i)
			count /= 2
			runStart = (runStart + 1) / 2
			stride *= 2
		}
		return count++
	}

	fun read(s: HumanSkeleton, sources: Array<out Tracker?>, now: Long, origin: Long = Long.MIN_VALUE): Boolean {
		val head = s.headTracker
		val headStamp = head?.lastDataTickNs ?: 0L
		if (s.getPauseTracking() ||
			head == null ||
			!head.status.sendData ||
			!head.hasRotation ||
			!head.hasPosition ||
			headStamp <= 0L ||
			headStamp < lastHead ||
			now - headStamp > CAPTURE_AGE_NS
		) {
			gap()
			return false
		}
		if (now < nextNs || now <= lastNs) return false
		val hp = head.position
		val hq = head.getRotation()
		if (!IkMath.isFiniteVec3(hp) || !IkMath.isFiniteNonZeroQuat(hq)) {
			gap()
			return false
		}
		var advanced = headStamp > lastHead
		for (k in 0 until slots) {
			val tr = sources[k] ?: continue
			if (tr.status.sendData && (tr.lastDataTickNs > lastStamp[k] || tr.accelReceiptTickNs() > lastAccelStamp[k])) {
				advanced = true
			}
		}
		if (!advanced) return false
		lastHead = headStamp
		if (startNs == Long.MIN_VALUE) startNs = if (origin == Long.MIN_VALUE) now else origin
		val i = reserve()
		lastNs = now
		nextNs = now + INITIAL_PERIOD_NS * stride
		t[i] = (now - startNs) * 1e-9
		hPos[i * 3] = hp.x
		hPos[i * 3 + 1] = hp.y
		hPos[i * 3 + 2] = hp.z
		hRot[i * 4] = hq.x
		hRot[i * 4 + 1] = hq.y
		hRot[i * 4 + 2] = hq.z
		hRot[i * 4 + 3] = hq.w
		var mask = 0
		for (k in 0 until slots) {
			val tr = sources[k] ?: continue
			val stamp = tr.lastDataTickNs
			if (!tr.status.sendData || !tr.hasRotation) continue
			val imu = IkDefaults.isPhysicalBodyImuBase(tr)
			// Batch capture tolerates a 100 ms hold, or the longer adaptive limit on slow IMUs.
			val limit = if (imu) max(CAPTURE_AGE_NS, (IkDefaults.hardPacketAgeMs(tr) * 1e6).toLong()) else CAPTURE_AGE_NS
			if (stamp <= 0L || stamp < lastStamp[k] || now - stamp > limit) continue
			lastStamp[k] = stamp
			val qr = tr.getRawRotation()
			if (!IkMath.isFiniteNonZeroQuat(qr)) continue
			val hasAcc = imu && IkDefaults.isPhysicalImuWithAccel(tr)
			var accelFresh = false
			if (hasAcc) {
				val accStamp = tr.accelReceiptTickNs()
				if (accStamp > 0L && accStamp >= lastAccelStamp[k] && (now - accStamp) <= limit) {
					lastAccelStamp[k] = accStamp
					accelFresh = true
				}
			}
			mask = mask or (1 shl k)
			val o = i * slots + k
			q[o * 4] = qr.x
			q[o * 4 + 1] = qr.y
			q[o * 4 + 2] = qr.z
			q[o * 4 + 3] = qr.w
			isImu[k] = imu
			mountable[k] = imu && tr.allowMounting
			arms[k] = tr.resetsHandler.armsResetMode
			hasAcceleration[k] = hasAcc
			if (hasAcc) {
				val g0 = tr.accelPolarityHwGen
				val proto = (tr.device as? UDPDevice)?.protocolVersion ?: -1
				if (!priorCaptured[k]) {
					val quar = tr.accelPolarityConfirmedQuarantine
					val rawOp = if (!quar && tr.accelPolarityTrusted && tr.accelPolarityOp in 1 until IkDefaults.O24_COUNT) {
						IkDefaults.ikDefaultsO24ToIkMathO24(tr.accelPolarityOp)
					} else {
						0
					}
					val g1 = tr.accelPolarityHwGen
					if (g1 == g0) {
						priorPolarityO24Idx[k] = rawOp
						priorPolarityQuarantined[k] = quar
						priorHwGen[k] = g0
					} else {
						priorPolarityO24Idx[k] = 0
						priorPolarityQuarantined[k] = false
						priorHwGen[k] = g1
					}
					priorProtoVer[k] = proto
					priorCaptured[k] = true
				} else if (g0 != priorHwGen[k] || proto != priorProtoVer[k]) {
					priorPolarityO24Idx[k] = 0
					priorPolarityQuarantined[k] = false
					priorHwGen[k] = g0
					priorProtoVer[k] = proto
				}
			} else {
				priorPolarityO24Idx[k] = 0
				priorPolarityQuarantined[k] = false
			}
			if (accelFresh) {
				val acc = tr.getRawAcceleration()
				if (IkMath.isFiniteXYZ(acc.x, acc.y, acc.z)) {
					a[o * 3] = acc.x
					a[o * 3 + 1] = acc.y
					a[o * 3 + 2] = acc.z
				} else {
					for (j in 0..2) a[o * 3 + j] = Float.NaN
				}
			} else {
				for (j in 0..2) a[o * 3 + j] = Float.NaN
			}
		}
		valid[i] = mask
		hands.resolve(s, now)
		left.read(i, hands.resolvedL, s.isTrackingLeftArmFromController, now)
		right.read(i, hands.resolvedR, s.isTrackingRightArmFromController, now)
		progress(i)
		return true
	}

	fun direct(time: Double, mask: Int, raw: FloatArray, accel: FloatArray, mode: ArmsResetModes): Int {
		val seq = sequence++
		if (seq % stride != 0) return -1
		val i = reserve()
		t[i] = time
		valid[i] = mask
		arms.fill(mode)
		for (j in 0 until slots * 4) q[i * slots * 4 + j] = if (j < raw.size) raw[j] else 0f
		for (j in 0 until slots * 3) a[i * slots * 3 + j] = if (j < accel.size) accel[j] else Float.NaN
		return i
	}

	fun headRate(start: Int, end: Int): Double {
		val l = start * 4
		val r = end * 4
		return IkMath.quatAngleDeg(
			hRot[l].toDouble(),
			hRot[l + 1].toDouble(),
			hRot[l + 2].toDouble(),
			hRot[l + 3].toDouble(),
			hRot[r].toDouble(),
			hRot[r + 1].toDouble(),
			hRot[r + 2].toDouble(),
			hRot[r + 3].toDouble(),
		) /
			(t[end] - t[start])
	}

	fun bodyRate(start: Int, end: Int, limit: Int = slots): Double {
		val mask = valid[start] and valid[end]
		var omega = 0.0
		for (k in 0 until limit) {
			if ((mask and (1 shl k)) == 0) continue
			val l = (start * slots + k) * 4
			val r = (end * slots + k) * 4
			omega = max(
				omega,
				IkMath.quatAngleDeg(
					q[l].toDouble(),
					q[l + 1].toDouble(),
					q[l + 2].toDouble(),
					q[l + 3].toDouble(),
					q[r].toDouble(),
					q[r + 1].toDouble(),
					q[r + 2].toDouble(),
					q[r + 3].toDouble(),
				),
			)
		}
		return omega / (t[end] - t[start])
	}

	// Guidance only. No UI counter contributes to physical observability.
	fun progress(i: Int) {
		if (i <= runStart || t[i] <= t[i - 1]) return
		if (headRate(i - 1, i) > 25.0 && bodyRate(i - 1, i) < 15.0) turns++
		if (hPos[runStart * 3 + 1] - hPos[i * 3 + 1] >= 0.15f) bends++
	}

	fun input(mapping: IntArray?) = UnifiedCalibrationSolver.CaptureInput(
		count, slots, t, hPos, hRot, valid, null, q, a,
		left.presentOrNull(), left.positionOrNull(), left.rotatedOrNull(), left.rotationOrNull(), left.needResetOrNull(),
		right.presentOrNull(), right.positionOrNull(), right.rotatedOrNull(), right.rotationOrNull(), right.needResetOrNull(),
		arms, mapping, isImu, hasAcceleration,
		priorPolarityO24Idx = priorPolarityO24Idx,
		priorPolarityQuarantined = priorPolarityQuarantined,
	)
}

/** Zero-allocation hand/controller fallback resolver shared across 200 Hz IK loops and [LiveSwapMonitor]. */
internal class HandFallbackCache {
	companion object {
		const val FALLBACK_LOOKUP_INTERVAL_NS = 500_000_000L
	}

	private var cachedFallbackL: Tracker? = null
	private var cachedFallbackR: Tracker? = null
	private var lastCtrlLookupNs: Long = 0L
	private var hasCtrlLookup: Boolean = false
	var resolvedL: Tracker? = null
		private set
	var resolvedR: Tracker? = null
		private set

	fun clear() {
		cachedFallbackL = null
		cachedFallbackR = null
		lastCtrlLookupNs = 0L
		hasCtrlLookup = false
		resolvedL = null
		resolvedR = null
	}

	fun resolve(skeleton: HumanSkeleton, nowNs: Long) {
		var lHand = skeleton.leftHandTracker
		var rHand = skeleton.rightHandTracker
		if (lHand == null || rHand == null) {
			val fbList = skeleton.highRateRecorder.fallbackTrackersOverride
			if (fbList != null) {
				if (lHand == null) lHand = HighRateRecorder.resolveControllerTracker(skeleton, wantLeft = true, exclude = rHand, allTrackersOverride = fbList)
				if (rHand == null) rHand = HighRateRecorder.resolveControllerTracker(skeleton, wantLeft = false, exclude = lHand, allTrackersOverride = fbList)
			} else {
				if (cachedFallbackL?.status?.sendData != true) cachedFallbackL = null
				if (cachedFallbackR?.status?.sendData != true) cachedFallbackR = null
				if (!hasCtrlLookup || (nowNs - lastCtrlLookupNs) >= FALLBACK_LOOKUP_INTERVAL_NS) {
					lastCtrlLookupNs = nowNs
					hasCtrlLookup = true
					if (lHand == null) cachedFallbackL = HighRateRecorder.resolveControllerTracker(skeleton, wantLeft = true, exclude = rHand)
					if (rHand == null) cachedFallbackR = HighRateRecorder.resolveControllerTracker(skeleton, wantLeft = false, exclude = lHand ?: cachedFallbackL)
				}
				if (lHand == null) lHand = cachedFallbackL
				if (rHand == null) rHand = cachedFallbackR
			}
		}
		resolvedL = lHand
		resolvedR = rHand
	}
}

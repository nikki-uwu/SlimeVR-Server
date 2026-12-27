package dev.slimevr.tracking.processor.ik

import dev.slimevr.config.ArmsResetModes
import dev.slimevr.tracking.processor.skeleton.HighRateRecorder
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.TrackerPosition
import dev.slimevr.tracking.trackers.udp.TrackerDataType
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

/**
 * Frame-major packed 16-bit metadata (e.g. packet age in 0.1 ms). Pages grow
 * independently (65,536 shorts = 128 KiB/page, well below the 512 KiB G1 humongous limit).
 */
class CaptureShorts(val size: Int, private val defaultValue: Short = -1) {
	/** A short, already bounded snapshot fits in one page. */
	constructor(flat: ShortArray, defaultValue: Short = -1) : this(flat.size, defaultValue) {
		require(flat.size in 1 until 262136)
		direct = flat
	}

	private var direct: ShortArray? = null
	private val pages = arrayOfNulls<ShortArray>((size + 65535) ushr 16)

	operator fun get(index: Int): Short {
		val data = direct
		if (data != null) return data[index]
		val page = pages[index ushr 16] ?: return defaultValue
		return page[index and 65535]
	}

	operator fun set(index: Int, x: Short) {
		val data = direct
		if (data != null) {
			data[index] = x
			return
		}
		val p = index ushr 16
		var page = pages[p]
		if (page == null) {
			if (x == defaultValue) return
			page = ShortArray(min(65536, size - (p shl 16)))
			if (defaultValue != 0.toShort()) page.fill(defaultValue)
			pages[p] = page
		}
		page[index and 65535] = x
	}

	internal fun move(from: Int, to: Int, length: Int) {
		for (i in 0 until length) this[to + i] = this[from + i]
	}
}

/** Encodes `(nowNs - stampNs)` in 0.1 ms units (`[0, 32767]`), or `-1` if absent/invalid. */
internal fun encodeAge01Ms(nowNs: Long, stampNs: Long): Short {
	if (stampNs <= 0L) return -1
	val ageMs = (nowNs - stampNs) * 1e-6
	if (!ageMs.isFinite() || ageMs <= -0.5) return -1
	return Math.round(max(0.0, ageMs) * 10.0).coerceIn(0L, 32767L).toInt().toShort()
}

private fun isFiniteNonZeroQuatXyzw(x: Float, y: Float, z: Float, w: Float): Boolean {
	val dx = x.toDouble()
	val dy = y.toDouble()
	val dz = z.toDouble()
	val dw = w.toDouble()
	val n2 = dx * dx + dy * dy + dz * dz + dw * dw
	return n2.isFinite() && n2 > 1e-24
}

/** A single writer owns a capture until stop. No tracker or skeleton goes to the solver. */
internal class IkCaptureBuffer(val slots: Int = UnifiedCalibrationSolver.MAX_BODY_SLOTS) {
	companion object {
		const val DEFAULT_MAX_FRAMES = 30_000
		private const val INITIAL_PERIOD_NS = 10_000_000L
		private const val CAPTURE_AGE_NS = 100_000_000L
	}

	class Hand {
		private var _present: BooleanArray? = null
		private var _position: FloatArray? = null
		private var _rotated: BooleanArray? = null
		private var _rotation: FloatArray? = null
		private var _needReset: BooleanArray? = null
		private var _age: ShortArray? = null
		private val optPos = FloatArray(3)
		private val optRot = FloatArray(4)
		private val optVel = FloatArray(3)
		private val optAng = FloatArray(3)

		val present: BooleanArray get() = _present ?: BooleanArray(DEFAULT_MAX_FRAMES).also { _present = it }
		val position: FloatArray get() = _position ?: FloatArray(DEFAULT_MAX_FRAMES * 3).also { _position = it }
		val rotated: BooleanArray get() = _rotated ?: BooleanArray(DEFAULT_MAX_FRAMES).also { _rotated = it }
		val rotation: FloatArray get() = _rotation ?: FloatArray(DEFAULT_MAX_FRAMES * 4).also { _rotation = it }
		val needReset: BooleanArray get() = _needReset ?: BooleanArray(DEFAULT_MAX_FRAMES) { true }.also { _needReset = it }
		val age: ShortArray get() = _age ?: ShortArray(DEFAULT_MAX_FRAMES) { -1 }.also { _age = it }

		internal fun presentOrNull(): BooleanArray? = _present
		internal fun positionOrNull(): FloatArray? = _position
		internal fun rotatedOrNull(): BooleanArray? = _rotated
		internal fun rotationOrNull(): FloatArray? = _rotation
		internal fun needResetOrNull(): BooleanArray? = _needReset
		internal fun ageOrNull(): ShortArray? = _age

		fun move(from: Int, to: Int) {
			_present?.let { it[to] = it[from] }
			_rotated?.let { it[to] = it[from] }
			_needReset?.let { it[to] = it[from] }
			_age?.let { it[to] = it[from] }
			_position?.let { it.copyInto(it, to * 3, from * 3, from * 3 + 3) }
			_rotation?.let { it.copyInto(it, to * 4, from * 4, from * 4 + 4) }
		}

		fun read(i: Int, tr: Tracker?, fromController: Boolean, now: Long) {
			if (tr == null || !tr.status.sendData || !tr.hasPosition) {
				_present?.set(i, false)
				_rotated?.set(i, false)
				_needReset?.set(i, true)
				_age?.set(i, -1)
				return
			}
			var useRealOpt = false
			var stamp = tr.lastDataTickNs
			if (tr.opticalOpenVrActive) {
				val realTick = tr.copyRealOpticalSnapshot(optPos, optRot, optVel, optAng)
				if (realTick > 0L) {
					useRealOpt = true
					stamp = realTick
				}
			}
			if (stamp <= 0L || now - stamp > CAPTURE_AGE_NS) {
				_present?.set(i, false)
				_rotated?.set(i, false)
				_needReset?.set(i, true)
				_age?.set(i, -1)
				return
			}
			val px: Float
			val py: Float
			val pz: Float
			if (useRealOpt) {
				px = optPos[0]
				py = optPos[1]
				pz = optPos[2]
			} else {
				val p = tr.position
				px = p.x
				py = p.y
				pz = p.z
			}
			if (!IkMath.isFiniteXYZ(px, py, pz)) {
				_present?.set(i, false)
				_rotated?.set(i, false)
				_needReset?.set(i, true)
				_age?.set(i, -1)
				return
			}
			present[i] = true
			val pos = position
			pos[i * 3] = px
			pos[i * 3 + 1] = py
			pos[i * 3 + 2] = pz
			needReset[i] = tr.needReset || !fromController
			age[i] = encodeAge01Ms(now, stamp)
			if (tr.hasRotation) {
				val qx: Float
				val qy: Float
				val qz: Float
				val qw: Float
				if (useRealOpt) {
					val isHmdHead = tr.isHmd && tr.trackerPosition == TrackerPosition.HEAD
					if (tr.allowReset &&
						!(tr.isComputed && tr.isInternal) &&
						tr.trackerDataType == TrackerDataType.ROTATION &&
						!isHmdHead
					) {
						// Match Tracker.writePhysicsRotationXyzw() / applyRotationFixes() with zero
						// allocations: applies the tracker's actual mountingOrientation (HalfHorizontal
						// by default on SteamVR controllers) plus any active reset/drift fixes in place.
						tr.resetsHandler.applyReferenceAndDriftXyzw(optRot, 0, false)
					}
					qx = optRot[0]
					qy = optRot[1]
					qz = optRot[2]
					qw = optRot[3]
				} else {
					val q = tr.getPhysicsRotation()
					qx = q.x
					qy = q.y
					qz = q.z
					qw = q.w
				}
				if (isFiniteNonZeroQuatXyzw(qx, qy, qz, qw)) {
					rotated[i] = true
					val rot = rotation
					rot[i * 4] = qx
					rot[i * 4 + 1] = qy
					rot[i * 4 + 2] = qz
					rot[i * 4 + 3] = qw
					return
				}
			}
			_rotated?.set(i, false)
		}
	}

	val t = DoubleArray(DEFAULT_MAX_FRAMES)
	val hPos = FloatArray(DEFAULT_MAX_FRAMES * 3)
	val hRot = FloatArray(DEFAULT_MAX_FRAMES * 4)
	val hAge = ShortArray(DEFAULT_MAX_FRAMES) { -1 }
	val valid = IntArray(DEFAULT_MAX_FRAMES)
	val q = CaptureFloats(DEFAULT_MAX_FRAMES * slots * 4)
	val a = CaptureFloats(DEFAULT_MAX_FRAMES * slots * 3)
	val qAge = CaptureShorts(DEFAULT_MAX_FRAMES * slots, -1)
	val aAge = CaptureShorts(DEFAULT_MAX_FRAMES * slots, -1)
	private val optPos = FloatArray(3)
	private val optRot = FloatArray(4)
	private val optVel = FloatArray(3)
	private val optAng = FloatArray(3)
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
		hAge[to] = hAge[from]
		q.move(from * slots * 4, to * slots * 4, slots * 4)
		a.move(from * slots * 3, to * slots * 3, slots * 3)
		qAge.move(from * slots, to * slots, slots)
		aAge.move(from * slots, to * slots, slots)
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
		if (s.getPauseTracking() ||
			head == null ||
			!head.status.sendData ||
			!head.hasRotation ||
			!head.hasPosition
		) {
			gap()
			return false
		}
		var useRealHeadOpt = false
		var headStamp = head.lastDataTickNs
		if (head.opticalOpenVrActive) {
			val realTick = head.copyRealOpticalSnapshot(optPos, optRot, optVel, optAng)
			if (realTick > 0L) {
				useRealHeadOpt = true
				headStamp = realTick
			}
		}
		if (headStamp <= 0L || headStamp < lastHead || now - headStamp > CAPTURE_AGE_NS) {
			gap()
			return false
		}
		if (now < nextNs || now <= lastNs) return false
		val hpx: Float
		val hpy: Float
		val hpz: Float
		val hqx: Float
		val hqy: Float
		val hqz: Float
		val hqw: Float
		if (useRealHeadOpt) {
			hpx = optPos[0]
			hpy = optPos[1]
			hpz = optPos[2]
			hqx = optRot[0]
			hqy = optRot[1]
			hqz = optRot[2]
			hqw = optRot[3]
		} else {
			val hp = head.position
			val hq = head.getRotation()
			hpx = hp.x
			hpy = hp.y
			hpz = hp.z
			hqx = hq.x
			hqy = hq.y
			hqz = hq.z
			hqw = hq.w
		}
		if (!IkMath.isFiniteXYZ(hpx, hpy, hpz) || !isFiniteNonZeroQuatXyzw(hqx, hqy, hqz, hqw)) {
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
		hPos[i * 3] = hpx
		hPos[i * 3 + 1] = hpy
		hPos[i * 3 + 2] = hpz
		hRot[i * 4] = hqx
		hRot[i * 4 + 1] = hqy
		hRot[i * 4 + 2] = hqz
		hRot[i * 4 + 3] = hqw
		hAge[i] = encodeAge01Ms(now, headStamp)
		var mask = 0
		for (k in 0 until slots) {
			val o = i * slots + k
			qAge[o] = -1
			aAge[o] = -1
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
			var accStamp = 0L
			if (hasAcc) {
				accStamp = tr.accelReceiptTickNs()
				if (accStamp > 0L && accStamp >= lastAccelStamp[k] && (now - accStamp) <= limit) {
					lastAccelStamp[k] = accStamp
					accelFresh = true
				}
			}
			mask = mask or (1 shl k)
			q[o * 4] = qr.x
			q[o * 4 + 1] = qr.y
			q[o * 4 + 2] = qr.z
			q[o * 4 + 3] = qr.w
			qAge[o] = encodeAge01Ms(now, stamp)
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
					aAge[o] = encodeAge01Ms(now, accStamp)
				} else {
					for (j in 0..2) a[o * 3 + j] = Float.NaN
					aAge[o] = -1
				}
			} else {
				for (j in 0..2) a[o * 3 + j] = Float.NaN
				aAge[o] = -1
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
		hAge[i] = 0
		arms.fill(mode)
		for (j in 0 until slots * 4) q[i * slots * 4 + j] = if (j < raw.size) raw[j] else 0f
		for (j in 0 until slots * 3) a[i * slots * 3 + j] = if (j < accel.size) accel[j] else Float.NaN
		for (k in 0 until slots) {
			val o = i * slots + k
			val conn = (mask and (1 shl k)) != 0
			val aOff = k * 3
			val accOk = conn && (aOff + 2) < accel.size && IkMath.isFiniteXYZ(accel[aOff], accel[aOff + 1], accel[aOff + 2])
			qAge[o] = if (conn) 0 else -1
			aAge[o] = if (accOk) 0 else -1
		}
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
		headAge01Ms = hAge,
		handAge01MsL = left.ageOrNull(),
		handAge01MsR = right.ageOrNull(),
		imuAge01Ms = qAge,
		imuAccelAge01Ms = aAge,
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

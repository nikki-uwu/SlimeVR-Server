package dev.slimevr.tracking.trackers

import dev.slimevr.VRServer
import dev.slimevr.config.TrackerConfig
import dev.slimevr.math.Angle
import dev.slimevr.math.leftMultiplyXyzw
import dev.slimevr.tracking.processor.ik.IkDefaults
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.stayaligned.trackers.StayAlignedTrackerState
import dev.slimevr.tracking.trackers.TrackerPosition.Companion.getByDesignation
import dev.slimevr.tracking.trackers.udp.IMUType
import dev.slimevr.tracking.trackers.udp.MagnetometerStatus
import dev.slimevr.tracking.trackers.udp.TrackerDataType
import dev.slimevr.util.InterpolationHandler
import io.eiren.util.BufferedTimer
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import java.util.concurrent.locks.StampedLock
import kotlin.properties.Delegates
import kotlin.time.Duration.Companion.microseconds
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.DurationUnit
import kotlin.time.TimeSource

const val TIMEOUT_MS = 2_000L
const val DISCONNECT_MS = 3_000L + TIMEOUT_MS

/**
 * Generic tracker class for input and output tracker,
 * with flags on instantiation.
 */
class Tracker @JvmOverloads constructor(
	val device: Device?,
	/**
	 * VRServer.nextLocalTrackerId
	 */
	val id: Int,
	/**
	 * unique, for config
	 */
	val name: String,
	/**
	 * default display GUI name
	 */
	val displayName: String = "Tracker #$id",
	trackerPosition: TrackerPosition?,
	/**
	 * It's like the ID, but it should be local to the device if it has one
	 */
	trackerNum: Int? = null,
	val hasPosition: Boolean = false,
	val hasRotation: Boolean = false,
	val hasAcceleration: Boolean = false,
	/**
	 * User can change TrackerPosition, mounting...
	 */
	val userEditable: Boolean = false,
	/**
	 * Is used within SlimeVR (shareable trackers)
	 */
	val isInternal: Boolean = false,
	/**
	 * Has solved position + rotation (Vive trackers)
	 */
	val isComputed: Boolean = false,
	val imuType: IMUType? = null,
	/**
	 * Automatically set the status to DISCONNECTED
	 */
	val usesTimeout: Boolean = false,
	/**
	 * If true, smoothing and prediction may be enabled. If either are enabled, then
	 * rotations will be updated with [tick]. This will not have any effect if
	 * [trackRotDirection] is set to false.
	 */
	val allowFiltering: Boolean = false,

	/**
	 * If true, the tracker can be reset
	 */
	val allowReset: Boolean = false,
	/**
	 * If true, the tracker can do mounting calibration
	 */
	val allowMounting: Boolean = false,

	/**
	 * If true, the tracker will send Derived Velocity.
	 */
	var allowVelocity: Boolean = false,

	val isHmd: Boolean = false,

	/**
	 * If true, the tracker need the user to perform a reset
	 */
	var needReset: Boolean = false,

	/**
	 * Whether to track the direction of the tracker's rotation
	 * (positive vs negative rotation). This needs to be disabled for AutoBone and
	 * unit tests, where the rotation is absolute and not temporal.
	 *
	 * If true, the output rotation will only be updated after [dataTick]. If false, the
	 * output rotation will be updated immediately with the raw rotation.
	 */
	val trackRotDirection: Boolean = true,
	magStatus: MagnetometerStatus = MagnetometerStatus.NOT_SUPPORTED,
	/**
	 * Rotation by default.
	 * NOT the same as hasRotation (other data types emulate rotation)
	 */
	val trackerDataType: TrackerDataType = TrackerDataType.ROTATION,

	/**
	 * Set status when tracker is sleeping
	 */
	val usesSleep: Boolean = false,
) {
	private val timer = BufferedTimer(1f)
	private var timeAtLastUpdate: Long = System.currentTimeMillis()

	@Volatile
	var lastDataTickNs: Long = 0L
		private set

	@Volatile
	var lastAccelTickNs: Long = 0L
		private set

	@Volatile
	private var lastDataTickWallNs: Long = 0L

	@Volatile
	private var lastAccelTickWallNs: Long = 0L

	@Volatile
	var nominalDataIntervalMs: Float = 0f
		private set
	private var prevNominalTickNs: Long = 0L

	/**
	 * Verified runtime O_24 proper rotation index applied to sensor-local [_acceleration] inside
	 * [getAcceleration] (0 = identity fast path, 0..23 = O_24 index in [IkDefaults]).
	 */
	@Volatile
	var accelPolarityOp: Int = 0

	/**
	 * False while a suspected sensor-local acceleration polarity anomaly is quarantined
	 * pending 3D peer-edge verification.
	 */
	@Volatile
	var accelPolarityTrusted: Boolean = true

	/** Precomputed immutable classification flags for zero-overhead 200 Hz hot-path checks. */
	@JvmField
	val isExternal6DofOpticalFlag: Boolean = !isInternal &&
		!isHmd &&
		hasRotation &&
		(hasPosition || isComputed) &&
		!(imuType != null && trackerDataType == TrackerDataType.ROTATION)

	@JvmField
	val isPhysicalBodyImuBaseFlag: Boolean = !isInternal &&
		!isHmd &&
		!isComputed &&
		!hasPosition &&
		hasRotation &&
		trackerDataType == TrackerDataType.ROTATION &&
		(device == null || imuType != null)

	@JvmField
	val isPhysicalImuWithAccelFlag: Boolean = isPhysicalBodyImuBaseFlag && hasAcceleration

	private var timeScheduledSleep: Long = Long.MAX_VALUE
	private val poseWriteLock = Any()
	private val poseLock = StampedLock()
	private var _rotation = Quaternion.IDENTITY
	private val physCacheLock = StampedLock()
	private var cachedPhysRawRot: Quaternion = Quaternion.IDENTITY
	private var cachedPhysRot: Quaternion = Quaternion.IDENTITY
	private var cachedPhysFixStamp: Long = 0L
	private var cachedPhysIsHmdHead: Boolean = false

	// IMU: +z forward, +x left, +y up
	// SlimeVR: +z backward, +x right, +y up
	private var _acceleration = Vector3.NULL
	private var _velocity = Vector3.NULL
	private var _magVector = Vector3.NULL

	/**
	 * Velocity state server-side differentiation based on sent poses
	 */
	private data class VelocityState(
		var prevMark: TimeSource.Monotonic.ValueTimeMark? = null,
		var prevPos: Vector3 = Vector3(0f, 0f, 0f),
	)

	private val velocityState = VelocityState()

	var position = Vector3.NULL
	val resetsHandler: TrackerResetsHandler = TrackerResetsHandler(this)
	val filteringHandler: TrackerFilteringHandler = TrackerFilteringHandler()
	val trackerFlexHandler: TrackerFlexHandler = TrackerFlexHandler(this)
	var batteryVoltage: Float? = null
	var batteryLevel: Float? = null
	var batteryRemainingRuntime: Long? = null
	var ping: Int? = null
	var signalStrength: Int? = null
	var temperature: Float? = null
	var button: Int? = null
	var packetsReceived: Int? = null
	var packetsLost: Int? = null
	var packetLoss: Float? = null
	var customName: String? = null

	/**
	 * Please don't use this and instead set it via [Device.setMag]
	 */
	var magStatus: MagnetometerStatus = magStatus
		internal set

	/**
	 * Watch the rest calibration status
	 */
	var hasCompletedRestCalibration: Boolean? = null

	/**
	 * If the tracker has gotten disconnected after it was initialized first time
	 */
	var status: TrackerStatus by Delegates.observable(TrackerStatus.DISCONNECTED) { _, old, new ->
		if (old == new) return@observable

		if (allowReset && !old.reset && new.reset && !needReset) {
			needReset = true
		}

		if (!isInternal && VRServer.instanceInitialized) {
			// If the status of a non-internal tracker has changed, inform
			// the VRServer to recreate the skeleton, as it may need to
			// assign or un-assign the tracker to a body part
			VRServer.instance.updateSkeletonModel()
			VRServer.instance.refreshTrackersDriftCompensationEnabled()
			VRServer.instance.trackerStatusChanged(this, old, new)
		}
	}

	var trackerPosition: TrackerPosition? by Delegates.observable(trackerPosition) { _, old, new ->
		if (old == new) return@observable

		if (allowReset && !needReset) {
			needReset = true
		}

		if (!isInternal) {
			// Set default mounting orientation for that body part
			new?.let { resetsHandler.mountingOrientation = it.defaultMounting() }
		}
	}

	// Computed value to simplify availability checks
	val hasAdjustedRotation = hasRotation && (allowFiltering || allowReset)

	/**
	 * It's like the ID, but it should be local to the device if it has one
	 */
	val trackerNum: Int = trackerNum ?: id

	val stayAligned = StayAlignedTrackerState(this)
	val yawResetSmoothing = InterpolationHandler()

	init {
		// IMPORTANT: Look here for the required states of inputs
		require(!allowReset || (hasRotation && allowReset)) {
			"If ${::allowReset.name} is true, then ${::hasRotation.name} must also be true"
		}
		require(!allowMounting || (allowReset && allowMounting)) {
			"If ${::allowMounting.name} is true, then ${::allowReset.name} must also be true"
		}
		require(!isHmd || (hasPosition && isHmd)) {
			"If ${::isHmd.name} is true, then ${::hasPosition.name} must also be true"
		}
// 		require(device != null && _trackerNum == null) {
// 			"If ${::device.name} exists, then ${::trackerNum.name} must not be null"
// 		}
	}

	/**
	 * Reads/loads from the given config
	 */
	fun readConfig(config: TrackerConfig) {
		config.customName?.let {
			customName = it
		}
		config.designation?.let { designation ->
			getByDesignation(designation)?.let { trackerPosition = it }
		} ?: run { trackerPosition = null }
		if (allowMounting) {
			// Load manual mounting
			config.mountingOrientation?.let { resetsHandler.mountingOrientation = it.toValue() }
		}
		if (this.isImu() && config.allowDriftCompensation == null) {
			// If value didn't exist, default to true and save
			resetsHandler.allowDriftCompensation = true
			VRServer.instance.configManager.vrConfig.getTracker(this).allowDriftCompensation = true
			VRServer.instance.configManager.saveConfig()
		} else {
			config.allowDriftCompensation?.let {
				resetsHandler.allowDriftCompensation = it
			}
		}
	}

	/**
	 * Writes/saves to the given config
	 */
	fun writeConfig(config: TrackerConfig) {
		trackerPosition?.let { config.designation = it.designation } ?: run { config.designation = null }
		customName?.let { config.customName = it }
		if (allowMounting) {
			// Save manual mounting
			config.mountingOrientation = resetsHandler.mountingOrientation.toObject()
		}
		if (this.isImu()) {
			config.allowDriftCompensation = resetsHandler.allowDriftCompensation
		}
	}

	/**
	 * Loads the mounting reset quaternion from disk
	 */
	fun saveMountingResetOrientation(config: TrackerConfig) {
		// Load automatic mounting
		config.mountingResetOrientation?.let {
			resetsHandler.trySetMountingReset(it.toValue())
		}
	}

	/**
	 * Saves the mounting reset quaternion to disk
	 */
	fun saveMountingResetOrientation(quat: Quaternion?) {
		val configManager = VRServer.instance.configManager
		configManager.vrConfig.getTracker(this).mountingResetOrientation = quat?.toObject()
		configManager.saveConfig()
	}

	/**
	 * Synchronized with the VRServer's 1000hz while loop
	 */
	fun tick(deltaTime: Float) {
		if (usesTimeout || usesSleep) {
			val nowMs = System.currentTimeMillis()
			if (usesTimeout) {
				if (nowMs - timeAtLastUpdate > DISCONNECT_MS) {
					status = TrackerStatus.DISCONNECTED
				} else if (nowMs - timeAtLastUpdate > TIMEOUT_MS) {
					status = TrackerStatus.TIMED_OUT
				}
			}

			if (usesSleep && status != TrackerStatus.DISCONNECTED) {
				if (nowMs > timeScheduledSleep || nowMs - timeAtLastUpdate > TIMEOUT_MS) {
					status = TrackerStatus.TIMED_OUT
				}
			}
		}

		filteringHandler.update()
		yawResetSmoothing.tick(deltaTime)
		stayAligned.update()
	}

	/**
	 * Tells the tracker that it received new data
	 * NOTE: Use only when rotation is received
	 */
	@JvmOverloads
	fun dataTick(hasAccel: Boolean = false) {
		timer.update()
		timeAtLastUpdate = System.currentTimeMillis()
		val nowNs = System.nanoTime()
		val prevNs = prevNominalTickNs
		prevNominalTickNs = nowNs
		if (hasAccel) {
			lastAccelTickWallNs = nowNs
			lastAccelTickNs = nowNs
		}
		lastDataTickWallNs = nowNs
		lastDataTickNs = nowNs
		if (prevNs > 0L) {
			val dtMs = (nowNs - prevNs) * 1e-6f
			// Track healthy inter-packet spacing (25..1000 Hz); ignore freeze gaps (> 40 ms) and bursts (< 1 ms)
			if (dtMs in 1.0f..40.0f) {
				val cur = nominalDataIntervalMs
				nominalDataIntervalMs = if (cur <= 0f) dtMs else cur + 0.05f * (dtMs - cur)
			}
		}
		if (trackRotDirection) {
			filteringHandler.dataTick(getAdjustedRotation())
		}
	}

	/**
	 * Tells the tracker that it received a standalone linear acceleration packet
	 * (e.g. UDPPacket4Acceleration) without advancing rotation freshness or TPS.
	 */
	fun accelTick() {
		heartbeat()
		val nowNs = System.nanoTime()
		lastAccelTickWallNs = nowNs
		lastAccelTickNs = nowNs
	}

	/**
	 * Returns the receipt timestamp (ns) of the latest linear acceleration sample.
	 * Isolates real UDP/HID streams and explicit synthetic-clock stamps while keeping
	 * legacy reflection tests that only overwrite [lastDataTickNs] backward-compatible.
	 */
	fun accelReceiptTickNs(): Long {
		val rotNs = lastDataTickNs
		val accNs = lastAccelTickNs
		if (rotNs > 0L && rotNs == lastDataTickWallNs) return accNs
		if (accNs != lastAccelTickWallNs) return accNs
		return rotNs
	}

	internal fun stampSyntheticReceiptNs(rotNs: Long, accelNs: Long) {
		lastDataTickWallNs = Long.MIN_VALUE
		lastAccelTickWallNs = Long.MIN_VALUE
		lastAccelTickNs = accelNs
		lastDataTickNs = rotNs
	}

	/**
	 * Rate-adaptive soft packet-age threshold (ms): 20 ms at >= 150 Hz or mock, 44 ms at 50 Hz, cap 55 ms.
	 */
	fun softPacketAgeMs(): Double {
		val dtMs = nominalDataIntervalMs.toDouble()
		if (dtMs <= 0.0) return 20.0
		return (1.8 * dtMs + 8.0).coerceIn(20.0, 55.0)
	}

	/**
	 * Rate-adaptive hard packet-age threshold (ms): 50 ms at >= 100 Hz or mock, 80 ms at 50 Hz, cap 120 ms.
	 */
	fun hardPacketAgeMs(): Double {
		val dtMs = nominalDataIntervalMs.toDouble()
		if (dtMs <= 0.0) return 50.0
		return (3.0 * dtMs + 20.0).coerceIn(50.0, 120.0)
	}

	/**
	 * Resets runtime acceleration polarity normalization state to identity and trusted.
	 */
	fun resetAccelPolarity() {
		accelPolarityOp = 0
		accelPolarityTrusted = true
	}

	/**
	 * A way to delay the timeout of the tracker
	 */
	fun heartbeat() {
		timeAtLastUpdate = System.currentTimeMillis()
	}

	private fun readRawRotation(): Quaternion {
		var spins = 0
		while (true) {
			val stamp = poseLock.tryOptimisticRead()
			if (stamp != 0L) {
				val r = _rotation
				if (poseLock.validate(stamp)) return r
			}
			if (++spins >= 64) {
				if (spins >= 512) return readRawRotationFallback()
				Thread.yield()
			}
		}
	}

	private fun readRawRotationFallback(): Quaternion {
		val readStamp = poseLock.readLock()
		try {
			return _rotation
		} finally {
			poseLock.unlockRead(readStamp)
		}
	}

	private fun readRawAcceleration(): Vector3 {
		var spins = 0
		while (true) {
			val stamp = poseLock.tryOptimisticRead()
			if (stamp != 0L) {
				val a = _acceleration
				if (poseLock.validate(stamp)) return a
			}
			if (++spins >= 64) {
				if (spins >= 512) return readRawAccelerationFallback()
				Thread.yield()
			}
		}
	}

	private fun readRawAccelerationFallback(): Vector3 {
		val readStamp = poseLock.readLock()
		try {
			return _acceleration
		} finally {
			poseLock.unlockRead(readStamp)
		}
	}

	/**
	 * Gets the adjusted tracker rotation after the resetsHandler's corrections
	 * (reset, mounting and drift compensation).
	 * This is the rotation that is applied on the SlimeVR skeleton bones.
	 * Warning: This performs several Quaternion multiplications, so calling
	 * it too much should be avoided for performance reasons.
	 */
	private fun getAdjustedRotation(): Quaternion {
		var rot = readRawRotation()

		if (!stayAligned.hideCorrection && stayAligned.yawCorrection != Angle.ZERO) {
			// Yaw drift happens in the raw rotation space
			rot = Quaternion.rotationAroundYAxis(stayAligned.yawCorrection.toRad()) * rot
		}

		// Reset if needed and is not computed and internal
		return if (allowReset && !(isComputed && isInternal) && trackerDataType == TrackerDataType.ROTATION) {
			// Adjust to reset, mounting and drift compensation
			resetsHandler.getReferenceAdjustedDriftRotationFrom(rot)
		} else {
			rot
		}
	}

	/**
	 * Same as getAdjustedRotation except that Stay Aligned correction is always
	 * applied. This allows Stay Aligned to do gradient descent with the tracker's
	 * rotation.
	 */
	fun getAdjustedRotationForceStayAligned(): Quaternion {
		var rot = readRawRotation()

		// Yaw drift happens in the raw rotation space
		rot = Quaternion.rotationAroundYAxis(stayAligned.yawCorrection.toRad()) * rot

		// Reset if needed and is not computed and internal
		return if (allowReset && !(isComputed && isInternal) && trackerDataType == TrackerDataType.ROTATION) {
			// Adjust to reset, mounting and drift compensation
			resetsHandler.getReferenceAdjustedDriftRotationFrom(rot)
		} else {
			rot
		}
	}

	/**
	 * If derived velocity is enabled, updates the derived velocity of the tracker,
	 * calculating it based on the position displacement since the last update,
	 * applying a sanity check on the time delta to filter out noise and ensure data stability.
	 */
	fun updateDerivedVelocity() {
		if (!allowVelocity || !hasPosition) {
			velocityState.prevMark = null
			_velocity = Vector3.NULL
			return
		}

		val pos = position
		val now = TimeSource.Monotonic.markNow()

		val prevMark = velocityState.prevMark
		if (prevMark != null) {
			val dt = now - prevMark
			if (dt in 100.microseconds..250.milliseconds) {
				val dtSeconds = dt.toDouble(DurationUnit.SECONDS)
				_velocity = Vector3(
					((pos.x - velocityState.prevPos.x) / dtSeconds).toFloat(),
					((pos.y - velocityState.prevPos.y) / dtSeconds).toFloat(),
					((pos.z - velocityState.prevPos.z) / dtSeconds).toFloat(),
				)
			} else {
				_velocity = Vector3.NULL
			}
		}
		velocityState.prevMark = now
		velocityState.prevPos = pos
	}

	/**
	 * Gets the identity-adjusted tracker rotation after the resetsHandler's corrections
	 * (identity reset, drift and identity mounting).
	 * This is used for debugging/visualizing tracker data
	 */
	fun getIdentityAdjustedRotation(): Quaternion {
		var rot = readRawRotation()

		if (!stayAligned.hideCorrection) {
			// Yaw drift happens in the raw rotation space
			rot = Quaternion.rotationAroundYAxis(stayAligned.yawCorrection.toRad()) * rot
		}

		// Reset if needed or is a computed tracker besides head
		return if (allowReset && !(isComputed && trackerPosition != TrackerPosition.HEAD) && trackerDataType == TrackerDataType.ROTATION) {
			// Adjust to reset and mounting
			resetsHandler.getIdentityAdjustedDriftRotationFrom(rot)
		} else {
			rot
		}
	}

	/**
	 * Get the rotation of the tracker after the resetsHandler's corrections, filtering,
	 * and reset smoothing if applicable
	 */
	fun getRotation(): Quaternion {
		var rot = getRotationNoResetSmooth()

		if (yawResetSmoothing.remainingTime > 0f) {
			rot = yawResetSmoothing.curRotation * rot
		}

		return rot
	}

	/** The recorder's adjusted/filtered pose in xyzw order, written into caller-owned storage. */
	internal fun writeRotationXyzw(out: FloatArray, offset: Int) {
		if (trackRotDirection) {
			filteringHandler.writeFilteredRotationXyzw(out, offset)
		} else {
			writeRawRotationXyzw(out, offset)
			if (!stayAligned.hideCorrection && stayAligned.yawCorrection != Angle.ZERO) {
				val half = stayAligned.yawCorrection.toRad() * 0.5f
				leftMultiplyXyzw(out, offset, kotlin.math.cos(half), 0f, kotlin.math.sin(half), 0f)
			}
			applyRotationFixes(out, offset)
		}
		if (yawResetSmoothing.remainingTime > 0f) {
			yawResetSmoothing.applyCurrentRotationXyzw(out, offset)
		}
	}

	/** Unfiltered [getPhysicsRotation] in caller-owned storage, without display yaw or smoothing. */
	internal fun writePhysicsRotationXyzw(out: FloatArray, offset: Int): Boolean {
		writeRawRotationXyzw(out, offset)
		applyRotationFixes(out, offset)
		return IkMath.isFiniteNonZeroQuat(Quaternion(out[offset + 3], out[offset], out[offset + 1], out[offset + 2]))
	}

	private fun applyRotationFixes(out: FloatArray, offset: Int) {
		if (allowReset && !(isComputed && isInternal) && trackerDataType == TrackerDataType.ROTATION) {
			resetsHandler.applyReferenceAndDriftXyzw(out, offset, isHmd && trackerPosition == TrackerPosition.HEAD)
		}
	}

	private fun writeRawRotationXyzw(out: FloatArray, offset: Int) {
		var spins = 0
		while (true) {
			val locked = spins >= 512
			val stamp = if (locked) poseLock.readLock() else poseLock.tryOptimisticRead()
			if (stamp != 0L) {
				// Copy all four components under the same stamp, as in readRawRotation().
				val x = _rotation.x
				val y = _rotation.y
				val z = _rotation.z
				val w = _rotation.w
				if (locked) poseLock.unlockRead(stamp)
				if (locked || poseLock.validate(stamp)) {
					out[offset] = x
					out[offset + 1] = y
					out[offset + 2] = z
					out[offset + 3] = w
					return
				}
			}
			if (++spins >= 64) Thread.yield()
		}
	}

	private fun isFiniteNonZeroQuat(x: Float, y: Float, z: Float, w: Float): Boolean {
		val dx = x.toDouble()
		val dy = y.toDouble()
		val dz = z.toDouble()
		val dw = w.toDouble()
		val n2 = dx * dx + dy * dy + dz * dz + dw * dw
		return dx.isFinite() && dy.isFinite() && dz.isFinite() && dw.isFinite() && n2.isFinite() && n2 > 1e-24
	}

	private fun selectAxis(axis: Int, x: Float, y: Float, z: Float): Float = when (axis) {
		0 -> x
		1 -> y
		else -> z
	}

	/**
	 * Atomically snapshots raw rotation and sensor-local acceleration under one [poseLock] stamp,
	 * writes unfiltered physics rotation (`xyzw`) into [rotOut] and, when [writeWorldAccel] is true,
	 * writes canonicalized (O_24 + world-heading) world acceleration into [accelOut].
	 * Returns bit 0 = finite non-zero physics rotation written, bit 1 = finite world accel written.
	 */
	internal fun writePhysicsRotationAndWorldAccel(
		rotOut: FloatArray,
		rotOffset: Int,
		writeWorldAccel: Boolean,
		accelOut: DoubleArray,
		accelOffset: Int,
	): Int {
		var spins = 0
		var rx: Float
		var ry: Float
		var rz: Float
		var rw: Float
		var ax: Float
		var ay: Float
		var az: Float
		while (true) {
			val locked = spins >= 512
			val stamp = if (locked) poseLock.readLock() else poseLock.tryOptimisticRead()
			if (stamp != 0L) {
				rx = _rotation.x
				ry = _rotation.y
				rz = _rotation.z
				rw = _rotation.w
				ax = _acceleration.x
				ay = _acceleration.y
				az = _acceleration.z
				if (locked) poseLock.unlockRead(stamp)
				if (locked || poseLock.validate(stamp)) break
			}
			if (++spins >= 64) Thread.yield()
		}
		rotOut[rotOffset] = rx
		rotOut[rotOffset + 1] = ry
		rotOut[rotOffset + 2] = rz
		rotOut[rotOffset + 3] = rw
		applyRotationFixes(rotOut, rotOffset)
		if (!isFiniteNonZeroQuat(rotOut[rotOffset], rotOut[rotOffset + 1], rotOut[rotOffset + 2], rotOut[rotOffset + 3])) {
			return 0
		}
		if (!writeWorldAccel) return 1
		val refX: Float
		val refY: Float
		val refZ: Float
		if (!allowReset) {
			refX = ax
			refY = ay
			refZ = az
		} else if (ax == 0f && ay == 0f && az == 0f) {
			accelOut[accelOffset] = 0.0
			accelOut[accelOffset + 1] = 0.0
			accelOut[accelOffset + 2] = 0.0
			return 3
		} else {
			var lx = ax
			var ly = ay
			var lz = az
			val op = accelPolarityOp
			if (op in 1 until IkDefaults.O24_COUNT) {
				val base = op * 3
				lx = selectAxis(IkDefaults.O24_PERM[base], ax, ay, az) * IkDefaults.O24_SIGN[base]
				ly = selectAxis(IkDefaults.O24_PERM[base + 1], ax, ay, az) * IkDefaults.O24_SIGN[base + 1]
				lz = selectAxis(IkDefaults.O24_PERM[base + 2], ax, ay, az) * IkDefaults.O24_SIGN[base + 2]
			}
			val lenSq = rw * rw + rx * rx + ry * ry + rz * rz
			val pw = -rx * lx - ry * ly - rz * lz
			val px = rw * lx - rz * ly + ry * lz
			val py = rz * lx + rw * ly - rx * lz
			val pz = -ry * lx + rx * ly + rw * lz
			val iw = rw / lenSq
			val ix = -rx / lenSq
			val iy = -ry / lenSq
			val iz = -rz / lenSq
			refX = px * iw + pw * ix - pz * iy + py * iz
			refY = py * iw + pz * ix + pw * iy - px * iz
			refZ = pz * iw - py * ix + px * iy + pw * iz
		}
		if (!IkMath.isFiniteXYZ(refX, refY, refZ)) return 1
		return if (resetsHandler.writeWorldAdjustedAccel(Vector3(refX, refY, refZ), accelOut, accelOffset)) 3 else 1
	}

	/**
	 * Atomically snapshots raw rotation (`xyzw`) and raw world-frame acceleration (`rawRot.sandwich(rawAcc)`,
	 * without O_24 polarity normalization or world heading fix) for lossless batch capture.
	 * Returns bit 0 = finite non-zero raw rotation written, bit 1 = finite raw world accel written.
	 */
	internal fun writeRawRotationAndRawWorldAccel(
		rotOut: FloatArray,
		rotOffset: Int,
		writeRawWorldAccel: Boolean,
		accelOut: FloatArray,
		accelOffset: Int,
	): Int = writeRawRotationAndAccel(rotOut, rotOffset, writeRawWorldAccel, applyO24 = false, accelOut, accelOffset)

	/**
	 * Atomically snapshots raw rotation (`xyzw`) and canonicalized acceleration (`rawRot.sandwich(O24(rawAcc))`,
	 * without world heading fix) for shared raw pose rings.
	 * Returns bit 0 = finite non-zero raw rotation written, bit 1 = finite canonical accel written.
	 */
	internal fun writeRawRotationAndCanonicalAccel(
		rotOut: FloatArray,
		rotOffset: Int,
		writeAccel: Boolean,
		accelOut: FloatArray,
		accelOffset: Int,
	): Int = writeRawRotationAndAccel(rotOut, rotOffset, writeAccel, applyO24 = true, accelOut, accelOffset)

	private fun writeRawRotationAndAccel(
		rotOut: FloatArray,
		rotOffset: Int,
		writeAccel: Boolean,
		applyO24: Boolean,
		accelOut: FloatArray,
		accelOffset: Int,
	): Int {
		var spins = 0
		var rx: Float
		var ry: Float
		var rz: Float
		var rw: Float
		var ax: Float
		var ay: Float
		var az: Float
		while (true) {
			val locked = spins >= 512
			val stamp = if (locked) poseLock.readLock() else poseLock.tryOptimisticRead()
			if (stamp != 0L) {
				rx = _rotation.x
				ry = _rotation.y
				rz = _rotation.z
				rw = _rotation.w
				ax = _acceleration.x
				ay = _acceleration.y
				az = _acceleration.z
				if (locked) poseLock.unlockRead(stamp)
				if (locked || poseLock.validate(stamp)) break
			}
			if (++spins >= 64) Thread.yield()
		}
		if (!isFiniteNonZeroQuat(rx, ry, rz, rw)) return 0
		rotOut[rotOffset] = rx
		rotOut[rotOffset + 1] = ry
		rotOut[rotOffset + 2] = rz
		rotOut[rotOffset + 3] = rw
		if (!writeAccel) return 1
		val wx: Float
		val wy: Float
		val wz: Float
		if (!allowReset) {
			wx = ax
			wy = ay
			wz = az
		} else if (ax == 0f && ay == 0f && az == 0f) {
			wx = 0f
			wy = 0f
			wz = 0f
		} else {
			var lx = ax
			var ly = ay
			var lz = az
			if (applyO24) {
				val op = accelPolarityOp
				if (op in 1 until IkDefaults.O24_COUNT) {
					val base = op * 3
					lx = selectAxis(IkDefaults.O24_PERM[base], ax, ay, az) * IkDefaults.O24_SIGN[base]
					ly = selectAxis(IkDefaults.O24_PERM[base + 1], ax, ay, az) * IkDefaults.O24_SIGN[base + 1]
					lz = selectAxis(IkDefaults.O24_PERM[base + 2], ax, ay, az) * IkDefaults.O24_SIGN[base + 2]
				}
			}
			val lenSq = rw * rw + rx * rx + ry * ry + rz * rz
			val pw = -rx * lx - ry * ly - rz * lz
			val px = rw * lx - rz * ly + ry * lz
			val py = rz * lx + rw * ly - rx * lz
			val pz = -ry * lx + rx * ly + rw * lz
			val iw = rw / lenSq
			val ix = -rx / lenSq
			val iy = -ry / lenSq
			val iz = -rz / lenSq
			wx = px * iw + pw * ix - pz * iy + py * iz
			wy = py * iw + pz * ix + pw * iy - px * iz
			wz = pz * iw - py * ix + px * iy + pw * iz
		}
		if (!IkMath.isFiniteXYZ(wx, wy, wz)) return 1
		accelOut[accelOffset] = wx
		accelOut[accelOffset + 1] = wy
		accelOut[accelOffset + 2] = wz
		return 3
	}

	internal fun writePositionXyz(out: FloatArray, offset: Int) {
		val p = position
		out[offset] = p.x
		out[offset + 1] = p.y
		out[offset + 2] = p.z
	}

	/**
	 * Get the rotation of the tracker after the resetsHandler's corrections and
	 * filtering if applicable
	 */
	fun getRotationNoResetSmooth(): Quaternion = if (trackRotDirection) {
		filteringHandler.getFilteredRotation()
	} else {
		// Get non-filtered rotation
		getAdjustedRotation()
	}

	/**
	 * Gets the unfiltered, unsmoothed tracker rotation adjusted for resets, mounting,
	 * and drift compensation (bypassing [filteringHandler], [yawResetSmoothing], and
	 * [stayAligned]). Algebraically phase-locked (0.00 ms) and yaw-locked (0.00 deg)
	 * with [TrackerResetsHandler.getWorldAdjustedAccel] applied to [getAcceleration].
	 */
	fun getPhysicsRotation(): Quaternion {
		val raw = readRawRotation()
		if (!allowReset || (isComputed && isInternal) || trackerDataType != TrackerDataType.ROTATION) {
			return raw
		}
		val rh = resetsHandler
		if (!rh.isDriftCompensationActive) {
			val fixStamp = rh.readFixStamp()
			if (fixStamp != 0L) {
				val isHmdHead = isHmd && trackerPosition == TrackerPosition.HEAD
				val cacheStamp = physCacheLock.tryOptimisticRead()
				if (cacheStamp != 0L) {
					val hit = fixStamp == cachedPhysFixStamp &&
						isHmdHead == cachedPhysIsHmdHead &&
						raw.w == cachedPhysRawRot.w &&
						raw.x == cachedPhysRawRot.x &&
						raw.y == cachedPhysRawRot.y &&
						raw.z == cachedPhysRawRot.z
					if (hit) {
						val cached = cachedPhysRot
						if (physCacheLock.validate(cacheStamp)) {
							return cached
						}
					}
				}
				val computed = rh.adjustToReferenceWithHmdFlag(raw, isHmdHead)
				if (rh.validateFixStamp(fixStamp) && !rh.isDriftCompensationActive) {
					val wStamp = physCacheLock.tryWriteLock()
					if (wStamp != 0L) {
						try {
							if (rh.validateFixStamp(fixStamp) && !rh.isDriftCompensationActive) {
								cachedPhysRawRot = raw
								cachedPhysFixStamp = fixStamp
								cachedPhysIsHmdHead = isHmdHead
								cachedPhysRot = computed
							}
						} finally {
							physCacheLock.unlockWrite(wStamp)
						}
					}
					return computed
				} else if (rh.isDriftCompensationActive) {
					return rh.getReferenceAdjustedDriftRotationFrom(raw)
				}
				return computed
			}
		}
		return rh.getReferenceAdjustedDriftRotationFrom(raw)
	}

	/**
	 * Gets the world-adjusted acceleration with any verified runtime O_24 polarity fix applied.
	 */
	fun getAcceleration(): Vector3 = withAcceleration { it }

	internal fun writeWorldAcceleration(out: DoubleArray, offset: Int): Boolean = withAcceleration { accel -> resetsHandler.writeWorldAdjustedAccel(accel, out, offset) }

	private inline fun <T> withAcceleration(result: (Vector3) -> T): T {
		var spins = 0
		var rot: Quaternion
		var acc: Vector3
		while (true) {
			val locked = spins >= 512
			val stamp = if (locked) poseLock.readLock() else poseLock.tryOptimisticRead()
			if (stamp != 0L) {
				rot = _rotation
				acc = _acceleration
				if (locked) poseLock.unlockRead(stamp)
				if (locked || poseLock.validate(stamp)) break
			}
			if (++spins >= 64) Thread.yield()
		}
		if (!allowReset) return result(acc)
		if (acc.x == 0f && acc.y == 0f && acc.z == 0f) return result(Vector3.NULL)
		val op = accelPolarityOp
		val localAcc = if (op == 0) acc else IkDefaults.applyO24ToVec3(op, acc)
		return result(resetsHandler.getReferenceAdjustedAccel(rot, localAcc))
	}

	/**
	 * Gets the reference-adjusted acceleration WITHOUT runtime polarity normalization.
	 * Preserves raw sensor behavior for lossless forensic recordings (e.g. HighRateRecorder).
	 */
	fun getRawAcceleration(): Vector3 {
		var spins = 0
		var rot: Quaternion
		var acc: Vector3
		while (true) {
			val locked = spins >= 512
			val stamp = if (locked) poseLock.readLock() else poseLock.tryOptimisticRead()
			if (stamp != 0L) {
				rot = _rotation
				acc = _acceleration
				if (locked) poseLock.unlockRead(stamp)
				if (locked || poseLock.validate(stamp)) break
			}
			if (++spins >= 64) Thread.yield()
		}
		return if (allowReset) {
			resetsHandler.getReferenceAdjustedAccel(rot, acc)
		} else {
			acc
		}
	}

	/**
	 * Gets the raw sensor-local acceleration WITHOUT rotation or runtime polarity normalization.
	 * Used by TrackerAccelPolarityMonitor to avoid self-feedback.
	 */
	fun getRawSensorAcceleration(): Vector3 = readRawAcceleration()

	/**
	 * Gets the raw (unadjusted) rotation of the tracker.
	 * If this is an IMU, this will be the raw sensor rotation.
	 */
	fun getRawRotation(): Quaternion = readRawRotation()

	/**
	 * Sets the raw (unadjusted) rotation of the tracker.
	 */
	fun setRotation(rotation: Quaternion) {
		synchronized(poseWriteLock) {
			val stamp = poseLock.writeLock()
			try {
				this._rotation = rotation
			} finally {
				poseLock.unlockWrite(stamp)
			}
		}
	}

	/**
	 * Sets the raw (unadjusted) acceleration of the tracker.
	 */
	fun setAcceleration(vec: Vector3) {
		synchronized(poseWriteLock) {
			val stamp = poseLock.writeLock()
			try {
				this._acceleration = vec
			} finally {
				poseLock.unlockWrite(stamp)
			}
		}
		val nowNs = System.nanoTime()
		lastAccelTickWallNs = nowNs
		lastAccelTickNs = nowNs
	}

	/**
	 * Sets raw rotation and sensor-local acceleration atomically under one pose write lock
	 * so combined packet streams and paired readers never observe torn (q, a) pairs.
	 */
	fun setRotationAndAcceleration(rotation: Quaternion, acceleration: Vector3) {
		synchronized(poseWriteLock) {
			val stamp = poseLock.writeLock()
			try {
				this._rotation = rotation
				this._acceleration = acceleration
			} finally {
				poseLock.unlockWrite(stamp)
			}
		}
		val nowNs = System.nanoTime()
		lastAccelTickWallNs = nowNs
		lastAccelTickNs = nowNs
	}

	/**
	 * Sets the derived velocity of the tracker.
	 */
	fun setVelocity(vec: Vector3) {
		this._velocity = if (allowVelocity) vec else Vector3.NULL
	}

	/**
	 * Gets the derived velocity of the tracker.
	 */
	fun getVelocity(): Vector3 = _velocity

	/**
	 * True if the tracker has valid velocity data.
	 */
	val hasVelocity: Boolean
		get() = allowVelocity && _velocity != Vector3.NULL

	/**
	 * True if the raw rotation is coming directly from an IMU (no cameras or lighthouses)
	 * For example, flex sensor trackers are not considered as IMU trackers (see TrackerDataType)
	 */
	fun isImu(): Boolean = imuType != null && trackerDataType == TrackerDataType.ROTATION

	/**
	 * Gets the magnetic field vector, in mGauss.
	 */
	fun getMagVector() = if (allowReset) {
		resetsHandler.getReferenceAdjustedAccel(readRawRotation(), _magVector)
	} else {
		_magVector
	}

	/**
	 * Sets the magnetic field vector.
	 */
	fun setMagVector(vec: Vector3) {
		this._magVector = vec
	}

	/**
	 * Gets the current TPS of the tracker
	 */
	val tps: Float
		get() = timer.averageFPS

	/**
	 * Call when doing a full reset to reset the tracking of rotations >180 degrees
	 */
	fun resetFilteringQuats(reference: Quaternion) {
		filteringHandler.resetMovingAverage(getAdjustedRotation(), reference)
	}

	/**
	 * Sets time in future if a tracker is expected to sleep
	 */
	fun setSleepTime(time: Long) {
		this.timeScheduledSleep = time
	}
}

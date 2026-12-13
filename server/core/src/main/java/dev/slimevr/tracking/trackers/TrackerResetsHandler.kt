package dev.slimevr.tracking.trackers

import com.jme3.math.FastMath
import dev.slimevr.VRServer
import dev.slimevr.config.ArmsResetModes
import dev.slimevr.config.DriftCompensationConfig
import dev.slimevr.config.ResetsConfig
import dev.slimevr.filtering.CircularArrayList
import dev.slimevr.math.leftMultiplyXyzw
import dev.slimevr.math.rightMultiplyXyzw
import dev.slimevr.tracking.trackers.udp.TrackerDataType
import io.github.axisangles.ktmath.EulerAngles
import io.github.axisangles.ktmath.EulerOrder
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import java.util.concurrent.locks.StampedLock
import kotlin.math.*

private const val DRIFT_COOLDOWN_MS = 50000L

// Near EulerOrder.YZX gimbal lock (|sin(z)| = |R[1,0]| -> 1, local +X near vertical),
// toEulerAngles(YZX).y can jump 134-180 deg across a 1 deg lean.
private const val YZX_GIMBAL_FALLBACK_SIN_Z = 0.95f
private const val YZX_GIMBAL_PRESERVE_SIN_Z = 0.85f

/** Class taking care of full reset, yaw reset, mounting reset, and drift compensation logic. */
class TrackerResetsHandler(val tracker: Tracker) {

	private val HalfHorizontal = EulerAngles(
		EulerOrder.YZX,
		0f,
		Math.PI.toFloat(),
		0f,
	).toQuaternion()
	private val fixWriteLock = Any()
	private val fixLock = StampedLock()

	private inline fun writeFixLock(block: () -> Unit) {
		synchronized(fixWriteLock) {
			val stamp = fixLock.writeLock()
			try {
				block()
			} finally {
				fixLock.unlockWrite(stamp)
			}
		}
	}

	private var driftAmount = 0f
	private var averagedDriftQuat = Quaternion.IDENTITY
	private var rotationSinceReset = Quaternion.IDENTITY
	private var driftQuats = CircularArrayList<Quaternion>(0)
	private var driftTimes = CircularArrayList<Long>(0)

	@Volatile
	private var totalDriftTime: Long = 0
	private var driftSince: Long = 0
	private var timeAtLastReset: Long = 0
	private var compensateDrift = false
	private var driftPrediction = false

	@Volatile
	private var driftCompensationEnabled = false
	var armsResetMode = ArmsResetModes.BACK
		private set
	private var yawResetSmoothTime = 0.0f
	var saveMountingReset = false
	var resetHmdPitch = false
	var allowDriftCompensation = false
	var lastResetQuaternion: Quaternion? = null

	// Calibrated anatomical resting yaw offset (radians), non-zero only for Wave 3 calibrated upper arms
	@Volatile
	var yawResetOffsetRad: Float = 0f

	// Tracks whether R_right = mountingOrientation * attachmentFix * mountRotFix represents an active
	// body-calibrated mounting frame and whether the last gyroFix used the non-YZX gimbal-lock fallback.
	@Volatile
	private var hasValidRightMount = false

	@Volatile
	private var lastGyroFixUsedFallback = false

	val hasResetApplied: Boolean
		get() = lastResetQuaternion != null

	// Manual mounting orientation
	var mountingOrientation = HalfHorizontal
		set(value) {
			// Hold the reentrant monitor fixWriteLock across both the field write and clearMounting()
			// so manual orientation + mounting reset stay atomic to other writers, while releasing
			// the non-reentrant StampedLock fixLock before clearMounting() re-enters writeFixLock.
			synchronized(fixWriteLock) {
				writeFixLock {
					field = value
					referenceFixGeneration++
				}
				// Clear the mounting reset now that it's been set manually
				clearMounting()
			}
		}

	// Reference adjustment quats

	/**
	 * Gyro fix is set by full reset. This sets the current y rotation to 0, correcting
	 * for initial yaw rotation and the rotation incurred by mounting orientation. This
	 * is a local offset in rotation and does not affect the axes of rotation.
	 *
	 * This rotation is only used to compute [attachmentFix], otherwise [yawFix] would
	 * correct for the same rotation.
	 */
	private var gyroFix = Quaternion.IDENTITY
		set(value) = writeFixLock {
			field = value
			updateCachedLeftFixUnderWriteLock()
		}

	/**
	 * Attachment fix is set by full reset. This sets the current x and z rotations to
	 * 0, correcting for initial pitch and roll rotation. This is a global offset in
	 * rotation and affects the axes of rotation.
	 *
	 * This effectively sets the rotation at the moment of a full reset to be
	 * zero-reference in the x and z axes.
	 */
	private var attachmentFix = Quaternion.IDENTITY
		set(value) = writeFixLock {
			field = value
			referenceFixGeneration++
		}

	/**
	 * Mounting rotation fix is set by mounting reset. This corrects for the mounting
	 * orientation, then the inverse is used to correct for the rotation incurred. This
	 * value is computed after [yawFix], but takes effect before [yawFix]. This affects
	 * the axes of rotation, but does not incur an offset in rotation.
	 *
	 * This rotation is done in addition to [mountingOrientation] as to not interfere
	 * with the functionality of manual mounting orientation. This effectively sets the
	 * rotation at the moment of a mounting reset to be zero-reference in the y-axis. If
	 * no mounting reset is done, then this rotation will not be used and only
	 * [mountingOrientation] will apply.
	 */
	var mountRotFix = Quaternion.IDENTITY
		private set(value) = writeFixLock {
			field = value
			updateCachedLeftFixUnderWriteLock()
		}

	/**
	 * Yaw fix is set by yaw reset. This sets the current y rotation to match the
	 * provided reference, correlating the tracker to the provided frame of reference.
	 * This is a local offset in rotation and does not affect the axes of rotation.
	 *
	 * This effectively aligns the current yaw rotation to the head tracker's yaw
	 * rotation.
	 */
	private var yawFix = Quaternion.IDENTITY
		set(value) = writeFixLock {
			field = value
			updateCachedLeftFixUnderWriteLock()
		}

	/**
	 * Constraint fix is set by skeleton constraints. This corrects for any yaw rotation
	 * that violates the skeleton constraints. This is a local offset in rotation and
	 * does not affect the axes of rotation.
	 */
	private var constraintFix = Quaternion.IDENTITY
		set(value) = writeFixLock {
			field = value
			updateCachedLeftFixUnderWriteLock()
		}

	// Zero-reference/identity adjustment quats for IMU debugging
	private var gyroFixNoMounting = Quaternion.IDENTITY
	private var attachmentFixNoMounting = Quaternion.IDENTITY
	private var yawFixZeroReference = Quaternion.IDENTITY

	/**
	 * T-Pose down fix is set by full reset. This corrects for the pitch of the rotation
	 * assuming a t-pose reference, adjusting to match our expected i-pose reference.
	 * This is a global offset in rotation and affects the axes of rotation.
	 */
	var tposeDownFix = Quaternion.IDENTITY
		private set(value) = writeFixLock {
			field = value
			referenceFixGeneration++
		}

	// Precomputed composite left reference fix for O(1) hot-path getWorldHeadingFix and getWorldAdjustedAccel
	private var cachedLeftFix = Quaternion.IDENTITY
	private var cachedLeftIsIdentity = true

	@Volatile
	internal var referenceFixGeneration: Int = 0
		private set

	internal val isDriftCompensationActive: Boolean
		get() = driftCompensationEnabled && totalDriftTime > 0L

	internal fun readFixStamp(): Long = fixLock.tryOptimisticRead()

	internal fun validateFixStamp(stamp: Long): Boolean = stamp != 0L && fixLock.validate(stamp)

	private fun isExactIdentity(q: Quaternion): Boolean = q.w == 1f && q.x == 0f && q.y == 0f && q.z == 0f

	private fun updateCachedLeftFixUnderWriteLock() {
		val left = constraintFix * yawFix * mountRotFix.inv() * gyroFix
		cachedLeftFix = left
		cachedLeftIsIdentity = isExactIdentity(left)
		referenceFixGeneration++
	}

	/**
	 * Reads/loads drift compensation settings from given config
	 */
	fun readDriftCompensationConfig(config: DriftCompensationConfig) {
		compensateDrift = false
		synchronized(fixWriteLock) {
			val stamp = fixLock.writeLock()
			try {
				driftPrediction = config.prediction
				driftAmount = config.amount
			} finally {
				fixLock.unlockWrite(stamp)
			}
		}
		val maxResets = config.maxResets

		if (compensateDrift && maxResets != driftQuats.capacity()) {
			driftQuats = CircularArrayList<Quaternion>(maxResets)
			driftTimes = CircularArrayList<Long>(maxResets)
		}

		refreshDriftCompensationEnabled()
	}

	/**
	 * Clears drift compensation data
	 */
	fun clearDriftCompensation() {
		synchronized(fixWriteLock) {
			val stamp = fixLock.writeLock()
			try {
				driftSince = 0L
				totalDriftTime = 0L
			} finally {
				fixLock.unlockWrite(stamp)
			}
		}
		timeAtLastReset = 0L
		driftQuats.clear()
		driftTimes.clear()
	}

	/**
	 * Checks for compensateDrift, allowDriftCompensation, and if
	 * a computed head tracker exists.
	 */
	fun refreshDriftCompensationEnabled() {
		val enabled = compensateDrift &&
			allowDriftCompensation &&
			TrackerUtils.getNonInternalNonImuTrackerForBodyPosition(
				VRServer.instance.allTrackers,
				TrackerPosition.HEAD,
			) != null
		synchronized(fixWriteLock) {
			val stamp = fixLock.writeLock()
			try {
				driftCompensationEnabled = enabled
			} finally {
				fixLock.unlockWrite(stamp)
			}
		}
	}

	/**
	 * Reads/loads reset settings from the given config
	 */
	fun readResetConfig(config: ResetsConfig) {
		armsResetMode = config.mode
		yawResetSmoothTime = config.yawResetSmoothTime
		saveMountingReset = config.saveMountingReset
		resetHmdPitch = config.resetHmdPitch
	}

	fun trySetMountingReset(quat: Quaternion) {
		if (saveMountingReset) {
			mountRotFix = quat
		}
	}

	/**
	 * Takes a rotation and adjusts it to resets, mounting,
	 * and drift compensation, with the HMD as the reference.
	 */
	fun getReferenceAdjustedDriftRotationFrom(rotation: Quaternion): Quaternion = adjustToDrift(adjustToReference(rotation))

	/**
	 * Takes a rotation and adjusts it to resets and mounting,
	 * with the identity Quaternion as the reference.
	 */
	fun getIdentityAdjustedDriftRotationFrom(rotation: Quaternion): Quaternion = adjustToDrift(adjustToIdentity(rotation))

	/**
	 * Get the reference adjusted accel.
	 */
	// TODO: Make this actually adjusted to the corrected IMU heading. The current
	//  implementation for heading correction doesn't appear to be correct and may simply
	//  make acceleration worse, so I'm just leaving this until we work that out. The
	//  output of this will be world space, but with an unknown offset to heading (yaw).
	//  - Butterscotch
	fun getReferenceAdjustedAccel(rawRot: Quaternion, accel: Vector3): Vector3 = rawRot.sandwich(accel)

	/**
	 * Exact left-multiplied world heading transform mapping raw IMU world-frame vectors
	 * (such as [Tracker.getAcceleration] = rawRot.sandwich(localAccel)) into SteamVR
	 * world coordinates matching [getReferenceAdjustedDriftRotationFrom].
	 */
	fun getWorldHeadingFix(): Quaternion {
		var spins = 0
		while (true) {
			val stamp = fixLock.tryOptimisticRead()
			if (stamp != 0L) {
				val left = cachedLeftFix
				if (fixLock.validate(stamp)) {
					return adjustToDrift(left)
				}
			}
			if (++spins >= 64) {
				if (spins >= 512) return getWorldHeadingFixFallback()
				Thread.yield()
			}
		}
	}

	private fun getWorldHeadingFixFallback(): Quaternion {
		val readStamp = fixLock.readLock()
		val left = try {
			cachedLeftFix
		} finally {
			fixLock.unlockRead(readStamp)
		}
		return adjustToDrift(left)
	}

	/**
	 * Returns linear acceleration rotated into SteamVR world coordinates.
	 */
	fun getWorldAdjustedAccel(accel: Vector3): Vector3 = withWorldAdjustedAccel(accel) { it }

	/** Fill the live sensor bus without returning a boxed Vector3 from the stamped read. */
	internal fun writeWorldAdjustedAccel(accel: Vector3, out: DoubleArray, offset: Int): Boolean = withWorldAdjustedAccel(accel) { value ->
		out[offset] = value.x.toDouble()
		out[offset + 1] = value.y.toDouble()
		out[offset + 2] = value.z.toDouble()
		value.x.isFinite() && value.y.isFinite() && value.z.isFinite()
	}

	private inline fun <T> withWorldAdjustedAccel(accel: Vector3, result: (Vector3) -> T): T {
		if (accel.x == 0f && accel.y == 0f && accel.z == 0f) return result(Vector3.NULL)
		var spins = 0
		while (true) {
			val locked = spins >= 512
			val stamp = if (locked) fixLock.readLock() else fixLock.tryOptimisticRead()
			if (stamp != 0L) {
				val isId = cachedLeftIsIdentity
				val left = cachedLeftFix
				if (locked) fixLock.unlockRead(stamp)
				if (locked || fixLock.validate(stamp)) {
					if (isId && !isDriftCompensationActive) return result(accel)
					return result(adjustToDrift(left).sandwich(accel))
				}
			}
			if (++spins >= 64) Thread.yield()
		}
	}

	/**
	 * Applies a pure world-Y playspace recenter yaw shift on the left of [yawFix],
	 * rotating both adjusted tracker rotation and world-adjusted acceleration by exact
	 * [deltaYawRad] around +Y while preserving pitch, roll, and mounting calibration.
	 */
	fun applyPlayspaceYawShift(deltaYawRad: Float, reference: Quaternion = Quaternion.IDENTITY) {
		if (!deltaYawRad.isFinite() || abs(deltaYawRad) < 1e-6f) return
		if (tracker.trackerDataType == TrackerDataType.FLEX_RESISTANCE ||
			tracker.trackerDataType == TrackerDataType.FLEX_ANGLE
		) {
			return
		}
		synchronized(fixWriteLock) {
			val qShift = Quaternion.rotationAroundYAxis(deltaYawRad)
			yawFix = (qShift * yawFix).unit()
		}
		tracker.resetFilteringQuats(reference)
	}

	/**
	 * Full right-side sensor-to-bone frame `R_right` matching [adjustToReferenceWithHmdFlag]:
	 * `R_right = mountingOrientation * attachmentFix * mountRotFix * tposeDownFix`
	 * (omitting `mountingOrientation` for HMD head). Eliminates `gyroFix` room-turn leak
	 * because `q_phys = L_world * q_raw * R_right`.
	 */
	fun getRightMountRot(): Quaternion {
		if (!tracker.allowReset ||
			(tracker.isComputed && tracker.isInternal) ||
			tracker.trackerDataType != TrackerDataType.ROTATION
		) {
			return Quaternion.IDENTITY
		}
		val isHmdHead = tracker.isHmd && tracker.trackerPosition == TrackerPosition.HEAD
		var spins = 0
		while (true) {
			val locked = spins >= 512
			val stamp = if (locked) fixLock.readLock() else fixLock.tryOptimisticRead()
			if (stamp != 0L) {
				val mntOri = mountingOrientation
				val aFix = attachmentFix
				val mRotFix = mountRotFix
				val tpFix = tposeDownFix
				if (locked) fixLock.unlockRead(stamp)
				if (locked || fixLock.validate(stamp)) {
					val base = if (!isHmdHead) mntOri * aFix else aFix
					return (base * mRotFix * tpFix).unit()
				}
			}
			if (++spins >= 64) Thread.yield()
		}
	}

	/**
	 * Copies the full right-side sensor-to-bone frame `R_right` in FP64 (`[x, y, z, w]`) into [out4]
	 * without FP32 intermediate quaternion multiplication rounding.
	 */
	fun copyRightMountRotD(out4: DoubleArray) {
		if (!tracker.allowReset ||
			(tracker.isComputed && tracker.isInternal) ||
			tracker.trackerDataType != TrackerDataType.ROTATION
		) {
			out4[0] = 0.0
			out4[1] = 0.0
			out4[2] = 0.0
			out4[3] = 1.0
			return
		}
		val isHmdHead = tracker.isHmd && tracker.trackerPosition == TrackerPosition.HEAD
		var spins = 0
		while (true) {
			val locked = spins >= 512
			val stamp = if (locked) fixLock.readLock() else fixLock.tryOptimisticRead()
			if (stamp != 0L) {
				val mntOri = mountingOrientation
				val aFix = attachmentFix
				val mRotFix = mountRotFix
				val tpFix = tposeDownFix
				if (locked) fixLock.unlockRead(stamp)
				if (locked || fixLock.validate(stamp)) {
					val rx: Double
					val ry: Double
					val rz: Double
					val rw: Double
					if (!isHmdHead) {
						val ax = mntOri.x.toDouble()
						val ay = mntOri.y.toDouble()
						val az = mntOri.z.toDouble()
						val aw = mntOri.w.toDouble()
						val bx = aFix.x.toDouble()
						val by = aFix.y.toDouble()
						val bz = aFix.z.toDouble()
						val bw = aFix.w.toDouble()
						rx = aw * bx + ax * bw + ay * bz - az * by
						ry = aw * by - ax * bz + ay * bw + az * bx
						rz = aw * bz + ax * by - ay * bx + az * bw
						rw = aw * bw - ax * bx - ay * by - az * bz
					} else {
						rx = aFix.x.toDouble()
						ry = aFix.y.toDouble()
						rz = aFix.z.toDouble()
						rw = aFix.w.toDouble()
					}
					val mx = mRotFix.x.toDouble()
					val my = mRotFix.y.toDouble()
					val mz = mRotFix.z.toDouble()
					val mw = mRotFix.w.toDouble()
					val cx = rw * mx + rx * mw + ry * mz - rz * my
					val cy = rw * my - rx * mz + ry * mw + rz * mx
					val cz = rw * mz + rx * my - ry * mx + rz * mw
					val cw = rw * mw - rx * mx - ry * my - rz * mz
					val tx = tpFix.x.toDouble()
					val ty = tpFix.y.toDouble()
					val tz = tpFix.z.toDouble()
					val tw = tpFix.w.toDouble()
					var qx = cw * tx + cx * tw + cy * tz - cz * ty
					var qy = cw * ty - cx * tz + cy * tw + cz * tx
					var qz = cw * tz + cx * ty - cy * tx + cz * tw
					var qw = cw * tw - cx * tx - cy * ty - cz * tz
					val n2 = qx * qx + qy * qy + qz * qz + qw * qw
					if (!n2.isFinite() || n2 < 1e-12) {
						qx = 0.0
						qy = 0.0
						qz = 0.0
						qw = 1.0
					} else {
						val inv = 1.0 / sqrt(n2)
						qx *= inv
						qy *= inv
						qz *= inv
						qw *= inv
					}
					out4[0] = qx
					out4[1] = qy
					out4[2] = qz
					out4[3] = qw
					return
				}
			}
			if (++spins >= 64) Thread.yield()
		}
	}

	/**
	 * Converts raw or filtered rotation into reference- and
	 * mounting-reset-adjusted by applying quaternions produced after
	 * full reset, yaw rest and mounting reset
	 */
	private fun adjustToReference(rotation: Quaternion): Quaternion = adjustToReferenceWithHmdFlag(rotation, tracker.isHmd && tracker.trackerPosition == TrackerPosition.HEAD)

	internal fun adjustToReferenceWithHmdFlag(rotation: Quaternion, isHmdHead: Boolean): Quaternion {
		var spins = 0
		while (true) {
			val stamp = fixLock.tryOptimisticRead()
			if (stamp != 0L) {
				val mntOri = mountingOrientation
				val gFix = gyroFix
				val aFix = attachmentFix
				val mRotFix = mountRotFix
				val tpFix = tposeDownFix
				val yFix = yawFix
				val cFix = constraintFix
				if (fixLock.validate(stamp)) {
					var rot = rotation
					if (!isHmdHead) {
						rot *= mntOri
					}
					rot = gFix * rot
					rot *= aFix
					rot = mRotFix.inv() * (rot * mRotFix)
					rot *= tpFix
					rot = yFix * rot
					rot = cFix * rot
					return rot
				}
			}
			if (++spins >= 64) {
				if (spins >= 512) return adjustToReferenceFallback(rotation, isHmdHead)
				Thread.yield()
			}
		}
	}

	/** Float-array version of adjustToDrift(adjustToReference(rotation)) for zero-allocation rotation reads. */
	internal fun applyReferenceAndDriftXyzw(out: FloatArray, i: Int, isHmdHead: Boolean) {
		var spins = 0
		while (true) {
			val locked = spins >= 512
			val stamp = if (locked) fixLock.readLock() else fixLock.tryOptimisticRead()
			if (stamp != 0L) {
				val mnt = mountingOrientation
				val gyro = gyroFix
				val attach = attachmentFix
				val mount = mountRotFix
				val tpose = tposeDownFix
				val yaw = yawFix
				val constraint = constraintFix
				val enabled = driftCompensationEnabled
				val total = totalDriftTime
				val since = driftSince
				val pred = driftPrediction
				val amount = driftAmount
				val drift = averagedDriftQuat
				if (locked) fixLock.unlockRead(stamp)
				if (locked || fixLock.validate(stamp)) {
					if (!isHmdHead) rightMultiplyXyzw(out, i, mnt)
					leftMultiplyXyzw(out, i, gyro.w, gyro.x, gyro.y, gyro.z)
					rightMultiplyXyzw(out, i, attach)
					rightMultiplyXyzw(out, i, mount)
					val len = mount.lenSq()
					leftMultiplyXyzw(out, i, mount.w / len, -mount.x / len, -mount.y / len, -mount.z / len)
					rightMultiplyXyzw(out, i, tpose)
					leftMultiplyXyzw(out, i, yaw.w, yaw.x, yaw.y, yaw.z)
					leftMultiplyXyzw(out, i, constraint.w, constraint.x, constraint.y, constraint.z)
					if (enabled && total > 0L) {
						val elapsed = (System.currentTimeMillis() - since).toFloat() / total
						applyDriftPower(out, i, drift, amount * if (pred) elapsed else min(1f, elapsed))
					}
					return
				}
			}
			if (++spins >= 64) Thread.yield()
		}
	}

	// Same log-scale-exp operation as Quaternion.pow; all intermediate axes are scalar.
	private fun applyDriftPower(out: FloatArray, i: Int, q: Quaternion, power: Float) {
		val v = sqrt(q.x * q.x + q.y * q.y + q.z * q.z)
		val k = if (v == 0f) 0f else atan2(v, q.w) / v
		val x = (if (v == 0f) q.x / q.w else k * q.x) * power
		val y = (if (v == 0f) q.y / q.w else k * q.y) * power
		val z = (if (v == 0f) q.z / q.w else k * q.z) * power
		val w = exp(ln(q.len()) * power)
		val len = sqrt(x * x + y * y + z * z)
		val scale = if (len == 0f) w else w * sin(len) / len
		leftMultiplyXyzw(out, i, if (len == 0f) w else w * cos(len), scale * x, scale * y, scale * z)
	}

	private fun adjustToReferenceFallback(rotation: Quaternion, isHmdHead: Boolean): Quaternion {
		val readStamp = fixLock.readLock()
		val mntOri: Quaternion
		val gFix: Quaternion
		val aFix: Quaternion
		val mRotFix: Quaternion
		val tpFix: Quaternion
		val yFix: Quaternion
		val cFix: Quaternion
		try {
			mntOri = mountingOrientation
			gFix = gyroFix
			aFix = attachmentFix
			mRotFix = mountRotFix
			tpFix = tposeDownFix
			yFix = yawFix
			cFix = constraintFix
		} finally {
			fixLock.unlockRead(readStamp)
		}
		var rot = rotation
		if (!isHmdHead) {
			rot *= mntOri
		}
		rot = gFix * rot
		rot *= aFix
		rot = mRotFix.inv() * (rot * mRotFix)
		rot *= tpFix
		rot = yFix * rot
		rot = cFix * rot
		return rot
	}

	/**
	 * Converts raw or filtered rotation into zero-reference-adjusted by
	 * applying quaternions produced after full reset and yaw reset only
	 */
	// This is essentially just adjustToReference but aligning to quaternion identity
	//  rather than to the bone.
	private fun adjustToIdentity(rotation: Quaternion): Quaternion {
		var rot = rotation
		rot = gyroFixNoMounting * rot
		rot *= attachmentFixNoMounting
		rot = yawFixZeroReference * rot
		rot = constraintFix * rot
		return rot
	}

	/**
	 * Adjust the given rotation for drift compensation if enabled,
	 * and returns it
	 */
	private fun adjustToDrift(rotation: Quaternion): Quaternion {
		if (!driftCompensationEnabled || totalDriftTime <= 0L) return rotation
		var spins = 0
		while (true) {
			val stamp = fixLock.tryOptimisticRead()
			if (stamp != 0L) {
				val enabled = driftCompensationEnabled
				val total = totalDriftTime
				val since = driftSince
				val pred = driftPrediction
				val amt = driftAmount
				val avg = averagedDriftQuat
				if (fixLock.validate(stamp)) {
					if (!enabled || total <= 0L) return rotation
					var driftTimeRatio = ((System.currentTimeMillis() - since).toFloat() / total)
					if (!pred) {
						driftTimeRatio = min(1.0f, driftTimeRatio)
					}
					return avg.pow(amt * driftTimeRatio) * rotation
				}
			}
			if (++spins >= 64) {
				if (spins >= 512) return adjustToDriftFallback(rotation)
				Thread.yield()
			}
		}
	}

	private fun adjustToDriftFallback(rotation: Quaternion): Quaternion {
		val readStamp = fixLock.readLock()
		val enabled: Boolean
		val total: Long
		val since: Long
		val pred: Boolean
		val amt: Float
		val avg: Quaternion
		try {
			enabled = driftCompensationEnabled
			total = totalDriftTime
			since = driftSince
			pred = driftPrediction
			amt = driftAmount
			avg = averagedDriftQuat
		} finally {
			fixLock.unlockRead(readStamp)
		}
		if (!enabled || total <= 0L) return rotation
		var driftTimeRatio = ((System.currentTimeMillis() - since).toFloat() / total)
		if (!pred) {
			driftTimeRatio = min(1.0f, driftTimeRatio)
		}
		return avg.pow(amt * driftTimeRatio) * rotation
	}

	/**
	 * Reset the tracker so that its current rotation is counted as (0, HMD Yaw,
	 * 0). This allows the tracker to be strapped to body at any pitch and roll.
	 */
	fun resetFull(reference: Quaternion) {
		constraintFix = Quaternion.IDENTITY
		yawResetOffsetRad = 0f

		if (tracker.trackerDataType == TrackerDataType.FLEX_RESISTANCE) {
			tracker.trackerFlexHandler.resetMin()
			postProcessResetFull(reference)
			return
		} else if (tracker.trackerDataType == TrackerDataType.FLEX_ANGLE) {
			postProcessResetFull(reference)
			return
		}

		// Adjust for T-Pose (down)
		val prevTposeDownFix = tposeDownFix
		tposeDownFix = if (((tracker.trackerPosition.isLeftArm() || tracker.trackerPosition.isLeftFinger()) && armsResetMode == ArmsResetModes.TPOSE_DOWN)) {
			EulerAngles(EulerOrder.YZX, 0f, 0f, -FastMath.HALF_PI).toQuaternion()
		} else if (((tracker.trackerPosition.isRightArm() || tracker.trackerPosition.isRightFinger()) && armsResetMode == ArmsResetModes.TPOSE_DOWN)) {
			EulerAngles(EulerOrder.YZX, 0f, 0f, FastMath.HALF_PI).toQuaternion()
		} else {
			Quaternion.IDENTITY
		}

		// Old rot for drift compensation
		val oldRot = adjustToReference(tracker.getRawRotation())
		lastResetQuaternion = oldRot

		// Adjust raw rotation to mountingOrientation
		val mountingAdjustedRotation = tracker.getRawRotation() * mountingOrientation

		// Near YZX gimbal lock (sideways or flat-pitched trackers), preserve calibrated R_right yaw
		// from the upright bone frame so a small standing lean cannot jump gyroFix and flip mounting.
		var preservedBoneYaw: Quaternion? = null
		if (!tracker.isComputed &&
			tracker.allowMounting &&
			hasValidRightMount &&
			tposeDownFix == Quaternion.IDENTITY &&
			prevTposeDownFix == Quaternion.IDENTITY
		) {
			val nearYzxGimbalLock = abs(yzxSinZ(mountingAdjustedRotation)) > YZX_GIMBAL_PRESERVE_SIN_Z
			if (nearYzxGimbalLock || lastGyroFixUsedFallback) {
				val qBoneBefore = (mountingAdjustedRotation * attachmentFix * mountRotFix).unit()
				val boneUpY = 1f - 2f * (qBoneBefore.x * qBoneBefore.x + qBoneBefore.z * qBoneBefore.z)
				if (boneUpY.isFinite() && boneUpY > 0.7f) {
					preservedBoneYaw = getYawQuaternion(qBoneBefore)
				}
			}
		}

		// Gyrofix
		if (tracker.allowMounting || (tracker.trackerPosition == TrackerPosition.HEAD && !tracker.isHmd)) {
			if (tracker.isComputed) {
				gyroFix = fixGyroscope(tracker.getRawRotation())
			} else {
				val gyroTarget = mountingAdjustedRotation * tposeDownFix
				gyroFix = fixGyroscope(gyroTarget)
				if (tracker.allowMounting) {
					lastGyroFixUsedFallback = abs(yzxSinZ(gyroTarget)) > YZX_GIMBAL_FALLBACK_SIN_Z
				}
			}
		}

		// Mounting for computed trackers
		if (tracker.isComputed && tracker.trackerPosition != TrackerPosition.HEAD) {
			// Set mounting to the reference's yaw so that a computed
			// tracker goes forward according to the head tracker.
			mountRotFix = getYawQuaternion(reference)
		}

		// Attachment fix
		attachmentFix = if (tracker.trackerPosition == TrackerPosition.HEAD && tracker.isHmd) {
			if (resetHmdPitch) {
				// Reset the HMD's pitch if it's assigned to head and resetHmdPitch is true
				// Get rotation without yaw (make sure to use the raw rotation directly!)
				val rotBuf = getYawQuaternion(tracker.getRawRotation()).inv() * tracker.getRawRotation()
				// Isolate pitch
				Quaternion(rotBuf.w, -rotBuf.x, 0f, 0f).unit()
			} else {
				// Don't reset the HMD at all
				Quaternion.IDENTITY
			}
		} else {
			fixAttachment(mountingAdjustedRotation)
		}

		// Rotate attachmentFix by 180 degrees as a workaround for t-pose (down)
		if (tposeDownFix != Quaternion.IDENTITY && tracker.allowMounting) {
			attachmentFix *= HalfHorizontal
		}

		if (preservedBoneYaw != null) {
			mountRotFix = (gyroFix * preservedBoneYaw).unit()
		}
		if (!tracker.isComputed && tracker.allowMounting) {
			hasValidRightMount = true
		}

		makeIdentityAdjustmentQuatsFull()

		// Don't adjust yaw if head and computed
		if (tracker.trackerPosition != TrackerPosition.HEAD || !tracker.isComputed) {
			yawFix = fixYaw(mountingAdjustedRotation, reference)
			tracker.yawResetSmoothing.reset()
		}

		calculateDrift(oldRot)

		// Reset Stay Aligned (before resetting filtering, which depends on the
		// tracker's rotation)
		tracker.stayAligned.reset()

		postProcessResetFull(reference)
	}

	private fun postProcessResetFull(reference: Quaternion) {
		if (this.tracker.needReset) {
			this.tracker.needReset = false
		}

		tracker.resetFilteringQuats(reference)
	}

	/**
	 * Reset the tracker so that its current yaw rotation is aligned with the HMD's
	 * Yaw. This allows the tracker to have yaw independent of the HMD. Tracker
	 * should still report yaw as if it was mounted facing HMD, mounting
	 * position should be corrected in the source.
	 */
	@JvmOverloads
	fun resetYaw(reference: Quaternion, extraYawOffsetRad: Float = 0f) {
		// TODO HMD doesn't get yaw reset, which makes it so tracker.resetFilteringQuats() doesn't get called

		constraintFix = Quaternion.IDENTITY

		if (tracker.trackerDataType == TrackerDataType.FLEX_RESISTANCE ||
			tracker.trackerDataType == TrackerDataType.FLEX_ANGLE
		) {
			// Don't do anything as these don't have yaw anyways
			return
		}

		// Old rot for drift compensation
		val oldRot = adjustToReference(tracker.getRawRotation())
		lastResetQuaternion = oldRot

		val yawFixOld = yawFix
		val preYawRot = computePreYawRot(tracker.getRawRotation() * mountingOrientation)
		val extraOff = if (extraYawOffsetRad.isFinite()) extraYawOffsetRad else 0f
		val baseOff = if (yawResetOffsetRad.isFinite()) yawResetOffsetRad else 0f
		var effBaseOff = 0f
		if (abs(baseOff) > 1e-6f) {
			val prw = preYawRot.w.toDouble()
			val prx = preYawRot.x.toDouble()
			val pry = preYawRot.y.toDouble()
			val prz = preYawRot.z.toDouble()
			val lenSq = prw * prw + prx * prx + pry * pry + prz * prz
			val armUpY = if (lenSq.isFinite() && lenSq > 1e-12) {
				1.0 - 2.0 * (prx * prx + prz * prz) / lenSq
			} else {
				1.0
			}
			val u = (armUpY - 0.50) / 0.35
			val wUp = when {
				u <= 0.0 -> 0.0
				u >= 1.0 -> 1.0
				else -> u * u * (3.0 - 2.0 * u)
			}
			effBaseOff = (baseOff.toDouble() * wUp).toFloat()
		}
		val yrOff = effBaseOff + extraOff
		val effRef = if (yrOff.isFinite() && abs(yrOff) > 1e-6f) {
			reference * EulerAngles(EulerOrder.YZX, 0f, yrOff, 0f).toQuaternion()
		} else {
			reference
		}
		yawFix = fixYawFromPreYaw(preYawRot, effRef)
		tracker.yawResetSmoothing.reset()

		makeIdentityAdjustmentQuatsYaw()

		calculateDrift(oldRot)

		// Start at yaw before reset if smoothing enabled
		if (yawResetSmoothTime > 0.0f) {
			tracker.yawResetSmoothing.interpolate(
				yawFixOld / yawFix,
				Quaternion.IDENTITY,
				yawResetSmoothTime,
			)
		}

		// Reset Stay Aligned (before resetting filtering, which depends on the
		// tracker's rotation)
		tracker.stayAligned.reset()

		tracker.resetFilteringQuats(reference)
	}

	/**
	 * Perform the math to align the tracker to go forward
	 * and stores it in mountRotFix, and adjusts yawFix
	 */
	fun resetMounting(reference: Quaternion) {
		if (tracker.trackerDataType == TrackerDataType.FLEX_RESISTANCE) {
			tracker.trackerFlexHandler.resetMax()
			tracker.resetFilteringQuats(reference)
			return
		} else if (tracker.trackerDataType == TrackerDataType.FLEX_ANGLE) {
			return
		}

		constraintFix = Quaternion.IDENTITY
		yawResetOffsetRad = 0f

		// Get the current calibrated rotation
		var rotBuf = adjustToDrift(tracker.getRawRotation() * mountingOrientation)
		rotBuf = gyroFix * rotBuf
		rotBuf *= attachmentFix
		rotBuf = yawFix * rotBuf

		// Adjust buffer to reference
		rotBuf = reference.project(Vector3.POS_Y).inv().unit() * rotBuf

		// Rotate a vector pointing up by the quat
		val rotVector = rotBuf.sandwich(Vector3.POS_Y)

		// Calculate the yaw angle using tan
		var yawAngle = atan2(rotVector.x, rotVector.z)

		// Adjust for T-Pose and fingers
		if ((tracker.trackerPosition.isLeftArm() && armsResetMode == ArmsResetModes.TPOSE_DOWN) ||
			(tracker.trackerPosition.isRightArm() && armsResetMode == ArmsResetModes.TPOSE_UP) ||
			tracker.trackerPosition.isLeftFinger()
		) {
			// Tracker goes right
			yawAngle -= FastMath.HALF_PI
		}
		if ((tracker.trackerPosition.isLeftArm() && armsResetMode == ArmsResetModes.TPOSE_UP) ||
			(tracker.trackerPosition.isRightArm() && armsResetMode == ArmsResetModes.TPOSE_DOWN) ||
			tracker.trackerPosition.isRightFinger()
		) {
			// Tracker goes left
			yawAngle += FastMath.HALF_PI
		}

		// Adjust for forward/back arms and thighs
		val isLowerArmBack = armsResetMode == ArmsResetModes.BACK && (tracker.trackerPosition.isLeftLowerArm() || tracker.trackerPosition.isRightLowerArm())
		val isArmForward = armsResetMode == ArmsResetModes.FORWARD && (tracker.trackerPosition.isLeftArm() || tracker.trackerPosition.isRightArm())
		if (!tracker.trackerPosition.isThigh() && !isArmForward && !isLowerArmBack) {
			// Tracker goes back
			yawAngle -= FastMath.PI
		}

		// Make an adjustment quaternion from the angle
		mountRotFix = EulerAngles(EulerOrder.YZX, 0f, yawAngle, 0f).toQuaternion()
		if (!tracker.isComputed && tracker.allowMounting) {
			hasValidRightMount = true
		}

		// save mounting reset
		if (saveMountingReset) tracker.saveMountingResetOrientation(mountRotFix)

		tracker.resetFilteringQuats(reference)
	}

	/**
	 * Applies an exact 1-click continuous mounting + upright stand reset computed by
	 * [dev.slimevr.tracking.processor.ik.ContinuousMountingCalibrator] directly from the
	 * locked standing raw orientation [qRawStand], standing HMD yaw [hmdYawStandRad],
	 * and solved mounting azimuth [mountPhiRad] (radians).
	 *
	 * Algebraically satisfies (for standard trackers where `tposeDownFix == IDENTITY`):
	 *   `adjustToReference(qRaw) == Ry(hmdYawStandRad + mountPhiRad) * qRaw * qRawStand.inv() * Ry(-mountPhiRad)`
	 *   `getWorldHeadingFix()    == Ry(hmdYawStandRad + mountPhiRad)`
	 * regardless of the user's static [mountingOrientation] preset.
	 */
	@JvmOverloads
	fun applyContinuousMountingFromStand(
		qRawStand: Quaternion,
		hmdYawStandRad: Float,
		mountPhiRad: Float,
		yawResetOffsetRad: Float = 0f,
	) {
		if (tracker.trackerDataType == TrackerDataType.FLEX_RESISTANCE ||
			tracker.trackerDataType == TrackerDataType.FLEX_ANGLE
		) {
			return
		}

		constraintFix = Quaternion.IDENTITY
		this.yawResetOffsetRad = if (yawResetOffsetRad.isFinite()) yawResetOffsetRad else 0f

		// Continuous mounting always locks an upright I-pose stand reference (never T-pose down)
		tposeDownFix = Quaternion.IDENTITY

		val qStandUnit = qRawStand.unit()
		val mountingAdjustedStand = qStandUnit * mountingOrientation

		if (tracker.allowMounting || (tracker.trackerPosition == TrackerPosition.HEAD && !tracker.isHmd)) {
			if (tracker.isComputed) {
				gyroFix = fixGyroscope(qStandUnit)
			} else {
				gyroFix = fixGyroscope(mountingAdjustedStand)
				if (tracker.allowMounting) {
					lastGyroFixUsedFallback = abs(yzxSinZ(mountingAdjustedStand)) > YZX_GIMBAL_FALLBACK_SIN_Z
				}
			}
		}

		attachmentFix = fixAttachment(mountingAdjustedStand)

		// Set mountRotFix = gyroFix * Ry(-mountPhiRad) so gyroFix cancels identically in
		// mountRotFix.inv() * (gyroFix * R_m * attachmentFix * mountRotFix).
		mountRotFix = (gyroFix * EulerAngles(EulerOrder.YZX, 0f, -mountPhiRad, 0f).toQuaternion()).unit()
		if (!tracker.isComputed && tracker.allowMounting) {
			hasValidRightMount = true
		}

		// Identity-adjustment quats anchored at the standing pose
		gyroFixNoMounting = fixGyroscope(qStandUnit)
		attachmentFixNoMounting = (gyroFixNoMounting * qStandUnit).inv()
		yawFixZeroReference = Quaternion.IDENTITY

		val refStand = EulerAngles(EulerOrder.YZX, 0f, hmdYawStandRad, 0f).toQuaternion()
		if (tracker.trackerPosition != TrackerPosition.HEAD || !tracker.isComputed) {
			yawFix = fixYaw(mountingAdjustedStand, refStand)
			tracker.yawResetSmoothing.reset()
		}

		val nowMs = System.currentTimeMillis()
		timeAtLastReset = nowMs
		synchronized(fixWriteLock) {
			val stamp = fixLock.writeLock()
			try {
				driftSince = nowMs
			} finally {
				fixLock.unlockWrite(stamp)
			}
		}
		lastResetQuaternion = adjustToReference(tracker.getRawRotation())

		tracker.stayAligned.reset()
		if (saveMountingReset) {
			tracker.saveMountingResetOrientation(mountRotFix)
		}
		if (tracker.needReset) {
			tracker.needReset = false
		}
		tracker.resetFilteringQuats(refStand)
	}

	/**
	 * Apply a corrective rotation to the gyroFix
	 */
	fun updateConstraintFix(correctedRotation: Quaternion) {
		synchronized(fixWriteLock) {
			constraintFix *= correctedRotation
		}
	}

	fun clearMounting() {
		mountRotFix = Quaternion.IDENTITY
		yawResetOffsetRad = 0f
		hasValidRightMount = false
		lastGyroFixUsedFallback = false
	}

	private fun fixGyroscope(sensorRotation: Quaternion): Quaternion = getYawQuaternion(sensorRotation).inv()

	private fun fixAttachment(sensorRotation: Quaternion): Quaternion = (gyroFix * sensorRotation).inv()

	private fun computePreYawRot(sensorRotation: Quaternion): Quaternion {
		var rot = gyroFix * sensorRotation
		rot *= attachmentFix
		return mountRotFix.inv() * (rot * mountRotFix)
	}

	private fun fixYawFromPreYaw(preYawRot: Quaternion, reference: Quaternion): Quaternion {
		val rot = getYawQuaternion(preYawRot)
		return rot.inv() * reference.project(Vector3.POS_Y).unit()
	}

	private fun fixYaw(sensorRotation: Quaternion, reference: Quaternion): Quaternion = fixYawFromPreYaw(computePreYawRot(sensorRotation), reference)

	private fun yzxSinZ(rot: Quaternion): Float {
		val lenSq = rot.lenSq()
		if (!lenSq.isFinite() || lenSq < 1e-12f) return 0f
		return 2f * (rot.x * rot.y + rot.w * rot.z) / lenSq
	}

	// TODO : isolating yaw for yaw reset bad.
	// The way we isolate the tracker's yaw for yaw reset is
	// incorrect. Projection around the Y-axis is worse.
	// In both cases, the isolated yaw value changes
	// with the tracker's roll when pointing forward.
	// calling twinNearest() makes sure this rotation has the wanted polarity (+-).
	private fun getYawQuaternion(rot: Quaternion): Quaternion {
		val yaw = if (abs(yzxSinZ(rot)) > YZX_GIMBAL_FALLBACK_SIN_Z) {
			// Near YZX gimbal lock (local +X vertical), local +Z is guaranteed horizontal
			// (|R[1,2]| <= sqrt(1 - 0.95^2) = 0.312), so YXZ yaw atan2(R[0,2], R[2,2]) is
			// nonsingular and left-Y-equivariant.
			atan2(
				2f * (rot.x * rot.z + rot.w * rot.y),
				rot.w * rot.w - rot.x * rot.x - rot.y * rot.y + rot.z * rot.z,
			)
		} else {
			rot.toEulerAngles(EulerOrder.YZX).y
		}
		return EulerAngles(EulerOrder.YZX, 0f, yaw, 0f).toQuaternion().twinNearest(rot)
	}

	private fun makeIdentityAdjustmentQuatsFull() {
		val sensorRotation = tracker.getRawRotation()
		gyroFixNoMounting = fixGyroscope(sensorRotation)
		attachmentFixNoMounting = (gyroFixNoMounting * sensorRotation).inv()
		yawFixZeroReference = Quaternion.IDENTITY
	}

	private fun makeIdentityAdjustmentQuatsYaw() {
		var sensorRotation = tracker.getRawRotation()
		sensorRotation = gyroFixNoMounting * sensorRotation
		sensorRotation *= attachmentFixNoMounting
		yawFixZeroReference = fixGyroscope(sensorRotation)
	}

	/**
	 * Calculates drift since last reset and store the data related to it in
	 * driftQuat and timeAtLastReset
	 */
	private fun calculateDrift(beforeQuat: Quaternion) {
		if (driftCompensationEnabled) {
			val rotQuat = adjustToReference(tracker.getRawRotation())

			if (driftSince > 0 && System.currentTimeMillis() - timeAtLastReset > DRIFT_COOLDOWN_MS) {
				// Check and remove from lists to keep them under the reset limit
				if (driftQuats.size == driftQuats.capacity()) {
					driftQuats.removeLast()
					driftTimes.removeLast()
				}

				// Add new drift quaternion
				driftQuats.add(getYawQuaternion(rotQuat) / getYawQuaternion(beforeQuat))

				// Add drift time to total
				driftTimes.add(System.currentTimeMillis() - driftSince)
				var newTotalDriftTime = 0L
				for (time in driftTimes) {
					newTotalDriftTime += time
				}

				// Calculate drift Quaternions' weights
				val driftWeights = ArrayList<Float>(driftTimes.size)
				for (time in driftTimes) {
					driftWeights.add(time.toFloat() / newTotalDriftTime.toFloat())
				}

				// Make it so recent Quaternions weigh more
				for (i in driftWeights.size - 1 downTo 1) {
					// Add some of i-1's value to i
					driftWeights[i] = driftWeights[i] + driftWeights[i - 1] / driftWeights.size
					// Remove the value that was added to i from i-1
					driftWeights[i - 1] = driftWeights[i - 1] - driftWeights[i - 1] / driftWeights.size
				}

				// Set final averaged drift Quaternion
				val newAveragedDriftQuat = fromAveragedQuaternions(driftQuats, driftWeights)
				val nowMs = System.currentTimeMillis()
				synchronized(fixWriteLock) {
					val stamp = fixLock.writeLock()
					try {
						totalDriftTime = newTotalDriftTime
						averagedDriftQuat = newAveragedDriftQuat
						driftSince = nowMs
					} finally {
						fixLock.unlockWrite(stamp)
					}
				}

				// Save tracker rotation and current time
				rotationSinceReset = driftQuats.latest
				timeAtLastReset = nowMs
			} else if (System.currentTimeMillis() - timeAtLastReset < DRIFT_COOLDOWN_MS && driftQuats.size > 0) {
				// Replace latest drift quaternion
				rotationSinceReset *= (getYawQuaternion(rotQuat) / getYawQuaternion(beforeQuat))
				driftQuats[driftQuats.size - 1] = rotationSinceReset

				// Add drift time to total
				driftTimes[driftTimes.size - 1] = driftTimes.latest + System.currentTimeMillis() - driftSince
				var newTotalDriftTime = 0L
				for (time in driftTimes) {
					newTotalDriftTime += time
				}

				// Calculate drift Quaternions' weights
				val driftWeights = ArrayList<Float>(driftTimes.size)
				for (time in driftTimes) {
					driftWeights.add(time.toFloat() / newTotalDriftTime.toFloat())
				}

				// Make it so recent Quaternions weigh more
				for (i in driftWeights.size - 1 downTo 1) {
					// Add some of i-1's value to i
					driftWeights[i] = driftWeights[i] + driftWeights[i - 1] / driftWeights.size
					// Remove the value that was added to i from i-1
					driftWeights[i - 1] = driftWeights[i - 1] - driftWeights[i - 1] / driftWeights.size
				}

				// Set final averaged drift Quaternion
				val newAveragedDriftQuat = fromAveragedQuaternions(driftQuats, driftWeights)
				val nowMs = System.currentTimeMillis()
				synchronized(fixWriteLock) {
					val stamp = fixLock.writeLock()
					try {
						totalDriftTime = newTotalDriftTime
						averagedDriftQuat = newAveragedDriftQuat
						driftSince = nowMs
					} finally {
						fixLock.unlockWrite(stamp)
					}
				}
			} else {
				val nowMs = System.currentTimeMillis()
				timeAtLastReset = nowMs
				synchronized(fixWriteLock) {
					val stamp = fixLock.writeLock()
					try {
						driftSince = nowMs
					} finally {
						fixLock.unlockWrite(stamp)
					}
				}
			}
		}
	}

	/**
	 * Calculates and returns the averaged Quaternion
	 * from the given Quaternions and weights.
	 */
	private fun fromAveragedQuaternions(
		qn: CircularArrayList<Quaternion>,
		tn: ArrayList<Float>,
	): Quaternion {
		var totalMatrix = qn[0].toMatrix() * tn[0]
		for (i in 1 until qn.size) {
			totalMatrix += (qn[i].toMatrix() * tn[i])
		}
		return totalMatrix.toQuaternion()
	}
}

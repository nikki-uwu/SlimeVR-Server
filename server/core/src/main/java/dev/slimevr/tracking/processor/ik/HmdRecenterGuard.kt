package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.trackers.Tracker
import io.eiren.util.logging.LogManager
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Self-contained Playspace Recenter Auto-Yaw-Shift and HMD Tracking-Loss / Glitch Guard.
 *
 * Runs at the start of every skeleton tick with zero heap allocations:
 *  - Detects HMD tracking loss, stale packets (> 50 ms), and SteamVR linear dead-reckoning
 *    (non-zero velocity bit-identical for >= 0.10 s), requiring 0.25 s continuous live frames
 *    before releasing the stabilization hold.
 *  - Guards against host timing stalls (dt > 0.10 s or > 10x running median dt) without shifting.
 *  - Guards against re-don / wake glitches (pre-cut HMD frozen >= 0.25 s) without composing stale yaw.
 *  - On a clean playspace recenter (HMD jumps > 0.15 m, > 15 deg, or > 50 m/s^2 while body IMUs
 *    rotate < 10 deg), extracts exact vertical-only world-Y delta yaw via SO(2) projection and
 *    shifts all active physical IMU trackers' `yawFix` atomically while preserving pitch, roll,
 *    and mounting calibration.
 */
class HmdRecenterGuard {

	enum class Event {
		NONE,
		RECENTER_SHIFT,
		HMD_LOST,
		STALL_HOLD,
		GLITCH_HOLD,
	}

	companion object {
		const val JUMP_POS_M = 0.15
		const val JUMP_ROT_DEG = 15.0
		const val JUMP_ACCEL_MPS2 = 50.0
		const val ACCEL_MIN_DP_M = 0.05
		const val ACCEL_NO_VEL_MIN_DP_M = 0.10
		const val IMU_STILL_MAX_ROT_DEG = 10.0
		const val MAX_HMD_AGE_MS = 50.0
		const val VEL_SILENCE_S = 0.10
		const val PRECUT_FROZEN_S = 0.25
		const val BIT_FREEZE_STALL_S = 0.05
		const val RETURN_DEBOUNCE_S = 0.25
		const val HOST_STALL_DT_S = 0.10
		const val STALL_MEDIAN_MULT = 10.0
		const val STALL_MIN_DT_S = 0.04
		const val MICRO_DRIFT_POS_M = 0.0005
		const val MICRO_DRIFT_ROT_DEG = 0.06
		const val MICRO_DRIFT_ANCHOR_STEP_S = 0.15

		private const val DT_HIST_CAP = 15
		private const val IMU_SNAP_CAP = 24
		private const val RAD_TO_DEG = 180.0 / PI

		/**
		 * Exact SO(2) Frobenius projection of `qNow * qPrev.inv()` onto pure world-Y rotation.
		 * Preserves exact vertical yaw even in the presence of small simultaneous pitch/roll noise.
		 */
		fun extractVerticalYawRad(qPrev: Quaternion, qNow: Quaternion): Float {
			val qd = (qNow * qPrev.inv()).unit()
			val x = qd.x.toDouble()
			val y = qd.y.toDouble()
			val z = qd.z.toDouble()
			val w = qd.w.toDouble()
			val r00 = 1.0 - 2.0 * (y * y + z * z)
			val r02 = 2.0 * (x * z + y * w)
			val r20 = 2.0 * (x * z - y * w)
			val r22 = 1.0 - 2.0 * (x * x + y * y)
			val s = r02 - r20
			val c = r00 + r22
			if (s * s + c * c < 1e-12) return 0f
			return atan2(s, c).toFloat()
		}

		private fun canonicalizeQuat(q: Quaternion): Quaternion {
			val w = q.w
			val x = q.x
			val y = q.y
			val z = q.z
			return if (w < 0f || (w == 0f && (x < 0f || (x == 0f && (y < 0f || (y == 0f && z < 0f)))))) {
				Quaternion(-w, -x, -y, -z)
			} else {
				q
			}
		}

		private fun isFreshImu(t: Tracker, nowNs: Long): Boolean {
			val ldt = t.lastDataTickNs
			return ldt <= 0L || (nowNs - ldt) * 1e-6 <= IkDefaults.hardPacketAgeMs(t)
		}

		private fun isPhysicalBodyImu(t: Tracker): Boolean = t.allowReset &&
			IkDefaults.isPhysicalBodyImuBase(t) &&
			t.status.sendData
	}

	var lastEvent: Event = Event.NONE
		private set
	var lastDeltaYawRad: Float = 0f
		private set
	var isStabilizing: Boolean = false
		private set
	var isHmdLost: Boolean = false
		private set
	var recenterCount: Long = 0L
		private set
	var totalShiftDeg: Double = 0.0
		private set

	private var lastTickNs: Long = 0L
	private var hasPrev: Boolean = false
	private var prevPos: Vector3 = Vector3.NULL
	private var prevRot: Quaternion = Quaternion.IDENTITY
	private var prevVel: Vector3 = Vector3.NULL
	private var hasPrevVelSample: Boolean = false
	private var prevStepVel: Vector3 = Vector3.NULL
	private var hasPrevStepVel: Boolean = false

	private var prevVxBits: Int = 0
	private var prevVyBits: Int = 0
	private var prevVzBits: Int = 0
	private var hasPrevVelBits: Boolean = false
	private var velSameAccumS: Double = 0.0

	private var lastMovedNs: Long = 0L
	private var frozenAccumS: Double = 0.0
	private var holdRemainingS: Double = 0.0
	private var wasHmdLost: Boolean = false

	private val dtHist = DoubleArray(DT_HIST_CAP)
	private val dtScratch = DoubleArray(DT_HIST_CAP)
	private var dtHistWrite: Int = 0
	private var dtHistCount: Int = 0

	// Fixed-capacity IMU raw-rotation snapshot tables (flat primitive FloatArray to avoid Quaternion value-class boxing)
	private val snapIds = IntArray(IMU_SNAP_CAP) { -1 }
	private val snapQ4 = FloatArray(IMU_SNAP_CAP * 4)
	private var snapCount: Int = 0
	private var snapAnchorNs: Long = 0L

	// Older rolling anchor during omitted-velocity micro-drift streaks (0.15..0.30 s span)
	private val prevSnapIds = IntArray(IMU_SNAP_CAP) { -1 }
	private val prevSnapQ4 = FloatArray(IMU_SNAP_CAP * 4)
	private var prevSnapCount: Int = 0

	fun reset() {
		lastEvent = Event.NONE
		lastDeltaYawRad = 0f
		isStabilizing = false
		isHmdLost = false
		lastTickNs = 0L
		hasPrev = false
		hasPrevVelSample = false
		hasPrevStepVel = false
		hasPrevVelBits = false
		velSameAccumS = 0.0
		lastMovedNs = 0L
		frozenAccumS = 0.0
		holdRemainingS = 0.0
		wasHmdLost = false
		dtHistWrite = 0
		dtHistCount = 0
		snapCount = 0
		snapAnchorNs = 0L
		prevSnapCount = 0
	}

	fun update(headTracker: Tracker?, bodyTrackers: List<Tracker>, nowNs: Long): Event {
		lastEvent = Event.NONE
		lastDeltaYawRad = 0f

		val dtS = if (lastTickNs == 0L || nowNs <= lastTickNs) {
			0.0
		} else {
			(nowNs - lastTickNs) * 1e-9
		}
		lastTickNs = nowNs

		// 1. Validate HMD availability, status, finite pose, and packet freshness (<= 50 ms)
		if (headTracker == null || !headTracker.status.sendData || !headTracker.hasPosition || !headTracker.hasRotation) {
			return enterLost(dtS)
		}
		val pNow = headTracker.position
		val qRawNow = headTracker.getRotation()
		if (!IkMath.isFiniteVec3(pNow) || !IkMath.isFiniteNonZeroQuat(qRawNow, 1e-8)) {
			return enterLost(dtS)
		}
		val qNow = canonicalizeQuat(qRawNow)
		val ldt = headTracker.lastDataTickNs
		if (ldt > 0L && (nowNs - ldt) * 1e-6 > MAX_HMD_AGE_MS) {
			return enterLost(dtS)
		}

		// 2. SteamVR linear dead-reckoning detector: non-zero velocity bit-identical >= 0.10 s
		val hasVel = headTracker.hasVelocity
		val vNow = if (hasVel) headTracker.getVelocity() else Vector3.NULL
		if (hasVel && IkMath.isFiniteVec3(vNow)) {
			val vNormSq = vNow.x * vNow.x + vNow.y * vNow.y + vNow.z * vNow.z
			if (vNormSq > 1e-10f) {
				val xb = vNow.x.toRawBits()
				val yb = vNow.y.toRawBits()
				val zb = vNow.z.toRawBits()
				if (hasPrevVelBits && xb == prevVxBits && yb == prevVyBits && zb == prevVzBits) {
					velSameAccumS += dtS.coerceIn(0.0, 1.0)
				} else {
					velSameAccumS = 0.0
					prevVxBits = xb
					prevVyBits = yb
					prevVzBits = zb
					hasPrevVelBits = true
				}
				if (velSameAccumS >= VEL_SILENCE_S) {
					return enterLost(dtS)
				}
			} else {
				velSameAccumS = 0.0
				hasPrevVelBits = false
			}
		} else {
			velSameAccumS = 0.0
			hasPrevVelBits = false
		}

		// 3. First valid frame initialization
		if (!hasPrev) {
			snapshotState(pNow, qNow, hasVel, vNow, bodyTrackers, nowNs)
			hasPrev = true
			lastMovedNs = nowNs
			frozenAccumS = 0.0
			wasHmdLost = false
			isHmdLost = false
			isStabilizing = false
			return Event.NONE
		}

		// 4. Returning from an HMD outage -> debounce 0.25 s, never compose stale jump
		if (wasHmdLost) {
			wasHmdLost = false
			frozenAccumS = 0.0
			holdRemainingS = RETURN_DEBOUNCE_S
			lastMovedNs = nowNs
			hasPrevStepVel = false
			snapshotState(pNow, qNow, hasVel, vNow, bodyTrackers, nowNs)
			isHmdLost = false
			isStabilizing = true
			lastEvent = Event.GLITCH_HOLD
			return Event.GLITCH_HOLD
		}

		// 5. Host timing stall guard (dt > 0.10 s or > 10x running median dt)
		val isStall = if (dtS > HOST_STALL_DT_S) {
			true
		} else if (dtHistCount >= 5 && dtS > STALL_MIN_DT_S) {
			System.arraycopy(dtHist, 0, dtScratch, 0, dtHistCount)
			val dtMed = IkMath.medianInPlace(dtScratch, dtHistCount)
			dtMed > 0.0 && dtS > STALL_MEDIAN_MULT * dtMed
		} else {
			false
		}
		if (isStall) {
			holdRemainingS = RETURN_DEBOUNCE_S
			frozenAccumS = 0.0
			lastMovedNs = nowNs
			hasPrevStepVel = false
			snapshotState(pNow, qNow, hasVel, vNow, bodyTrackers, nowNs)
			isHmdLost = false
			isStabilizing = true
			lastEvent = Event.STALL_HOLD
			return Event.STALL_HOLD
		}

		// 6. Compute single-tick deltas & capture pre-cut frozen duration BEFORE updating lastMovedNs
		val preCutFrozenS = max(frozenAccumS, (nowNs - lastMovedNs) * 1e-9)
		val dx = (pNow.x - prevPos.x).toDouble()
		val dy = (pNow.y - prevPos.y).toDouble()
		val dz = (pNow.z - prevPos.z).toDouble()
		val dp = sqrt(dx * dx + dy * dy + dz * dz)
		val dRotDeg = IkMath.quatAngleDeg(qNow, prevRot)

		val poseChanged = (pNow.x.toRawBits() != prevPos.x.toRawBits()) ||
			(pNow.y.toRawBits() != prevPos.y.toRawBits()) ||
			(pNow.z.toRawBits() != prevPos.z.toRawBits()) ||
			(qNow.w.toRawBits() != prevRot.w.toRawBits()) ||
			(qNow.x.toRawBits() != prevRot.x.toRawBits()) ||
			(qNow.y.toRawBits() != prevRot.y.toRawBits()) ||
			(qNow.z.toRawBits() != prevRot.z.toRawBits())
		if (poseChanged) {
			lastMovedNs = nowNs
		}

		var accelJump = false
		if (dtS >= 0.004) {
			if (hasVel && hasPrevVelSample && IkMath.isFiniteVec3(vNow) && dp > ACCEL_MIN_DP_M) {
				val dvx = (vNow.x - prevVel.x).toDouble()
				val dvy = (vNow.y - prevVel.y).toDouble()
				val dvz = (vNow.z - prevVel.z).toDouble()
				if (sqrt(dvx * dvx + dvy * dvy + dvz * dvz) / dtS > JUMP_ACCEL_MPS2) {
					accelJump = true
				}
			} else if (!hasVel && dp > ACCEL_NO_VEL_MIN_DP_M && hasPrevStepVel) {
				val svx = (dx / dtS) - prevStepVel.x.toDouble()
				val svy = (dy / dtS) - prevStepVel.y.toDouble()
				val svz = (dz / dtS) - prevStepVel.z.toDouble()
				if (sqrt(svx * svx + svy * svy + svz * svz) / dtS > JUMP_ACCEL_MPS2) {
					accelJump = true
				}
			}
			prevStepVel = Vector3((dx / dtS).toFloat(), (dy / dtS).toFloat(), (dz / dtS).toFloat())
			hasPrevStepVel = true
		}

		val isJump = (dp > JUMP_POS_M) || (dRotDeg > JUMP_ROT_DEG) || accelJump

		if (isJump) {
			holdRemainingS = RETURN_DEBOUNCE_S
			frozenAccumS = 0.0
			hasPrevStepVel = false
			if (preCutFrozenS >= PRECUT_FROZEN_S) {
				// Re-don / wake after frozen HMD pose -> never compose stale yaw!
				snapshotState(pNow, qNow, hasVel, vNow, bodyTrackers, nowNs)
				isHmdLost = false
				isStabilizing = true
				lastEvent = Event.GLITCH_HOLD
				return Event.GLITCH_HOLD
			}
			if (preCutFrozenS >= BIT_FREEZE_STALL_S) {
				// Bit-identical HMD stream freeze >= 50 ms (e.g. SteamVR/Link re-sending stale pose) -> STALL_HOLD
				snapshotState(pNow, qNow, hasVel, vNow, bodyTrackers, nowNs)
				isHmdLost = false
				isStabilizing = true
				lastEvent = Event.STALL_HOLD
				return Event.STALL_HOLD
			}
			val maxImuRotDeg = computeMaxImuRotDeg(bodyTrackers, nowNs)
			if (!maxImuRotDeg.isFinite() || maxImuRotDeg >= IMU_STILL_MAX_ROT_DEG) {
				// Physical body moved simultaneously OR 0 fresh matched body IMUs -> not a verified playspace shift
				snapshotState(pNow, qNow, hasVel, vNow, bodyTrackers, nowNs)
				isHmdLost = false
				isStabilizing = true
				lastEvent = Event.STALL_HOLD
				return Event.STALL_HOLD
			}

			// Clean playspace recenter: apply exact vertical-only world-Y yaw shift to all active physical IMUs
			val deltaYawRad = extractVerticalYawRad(prevRot, qNow)
			var shiftedCount = 0
			for (i in bodyTrackers.indices) {
				val t = bodyTrackers[i]
				if (isPhysicalBodyImu(t)) {
					t.resetsHandler.applyPlayspaceYawShift(deltaYawRad, qNow)
					shiftedCount++
				}
			}
			lastDeltaYawRad = deltaYawRad
			recenterCount++
			totalShiftDeg += deltaYawRad * RAD_TO_DEG
			snapshotState(pNow, qNow, hasVel, vNow, bodyTrackers, nowNs)
			isHmdLost = false
			isStabilizing = true
			lastEvent = Event.RECENTER_SHIFT
			LogManager.info(
				"[HmdRecenterGuard] Playspace recenter: dYaw=${"%.2f".format(deltaYawRad * RAD_TO_DEG)} deg, " +
					"dp=${"%.3f".format(dp)} m, dRot=${"%.2f".format(dRotDeg)} deg, shifted $shiftedCount IMUs",
			)
			return Event.RECENTER_SHIFT
		}

		// 7. Normal live frame: advance running dt median and stabilization debounce timer
		if (dtS in 0.0005..HOST_STALL_DT_S) {
			dtHist[dtHistWrite] = dtS
			dtHistWrite = (dtHistWrite + 1) % DT_HIST_CAP
			if (dtHistCount < DT_HIST_CAP) dtHistCount++
		}
		frozenAccumS = 0.0
		if (holdRemainingS > 0.0) {
			holdRemainingS = max(0.0, holdRemainingS - dtS.coerceIn(0.0, HOST_STALL_DT_S))
		}
		// Preserve a bounded 0.15..0.30 s rolling IMU anchor whenever the HMD pose is bit-identical
		// (e.g. fast 500-950 Hz server ticks or 35-49 ms wireless stalls even when velocity is present)
		// OR when velocity is omitted and HMD exhibits only micro-drift (< 0.5 mm, < 0.06 deg/frame):
		// stationary playspace recenters still pass (< 10 deg body rotation), while turning stalls
		// (HMD stalled while body rotates >= 10 deg) are caught cleanly as STALL_HOLD.
		val preserveImuAnchor = !poseChanged || (!hasVel && (dp < MICRO_DRIFT_POS_M) && (dRotDeg < MICRO_DRIFT_ROT_DEG))
		if (preserveImuAnchor && snapCount > 0) {
			prevPos = pNow
			prevRot = qNow
			if (hasVel && IkMath.isFiniteVec3(vNow)) {
				prevVel = vNow
				hasPrevVelSample = true
			} else {
				hasPrevVelSample = false
			}
			val anchorAgeS = if (snapAnchorNs > 0L && nowNs > snapAnchorNs) (nowNs - snapAnchorNs) * 1e-9 else 0.0
			if (anchorAgeS >= MICRO_DRIFT_ANCHOR_STEP_S) {
				System.arraycopy(snapIds, 0, prevSnapIds, 0, snapCount)
				System.arraycopy(snapQ4, 0, prevSnapQ4, 0, snapCount * 4)
				prevSnapCount = snapCount
				captureImuSnapshot(bodyTrackers, nowNs)
			}
		} else {
			snapshotState(pNow, qNow, hasVel, vNow, bodyTrackers, nowNs)
		}
		isHmdLost = false
		isStabilizing = holdRemainingS > 0.0
		lastEvent = Event.NONE
		return Event.NONE
	}

	private fun enterLost(dtS: Double): Event {
		wasHmdLost = true
		frozenAccumS += dtS.coerceIn(0.0, 1.0)
		holdRemainingS = RETURN_DEBOUNCE_S
		hasPrevStepVel = false
		isHmdLost = true
		isStabilizing = true
		lastEvent = Event.HMD_LOST
		return Event.HMD_LOST
	}

	private fun computeMaxImuRotDeg(bodyTrackers: List<Tracker>, nowNs: Long): Double {
		var maxDeg = 0.0
		var matchedFresh = 0
		for (i in bodyTrackers.indices) {
			val t = bodyTrackers[i]
			if (!isPhysicalBodyImu(t) || !isFreshImu(t, nowNs)) continue
			val qCur = t.getRawRotation()
			if (!IkMath.isFiniteNonZeroQuat(qCur, 1e-8)) continue
			var matchedThis = false
			for (j in 0 until snapCount) {
				if (snapIds[j] == t.id) {
					val o = j * 4
					val ang = IkMath.quatAngleDeg(
						qCur.x.toDouble(),
						qCur.y.toDouble(),
						qCur.z.toDouble(),
						qCur.w.toDouble(),
						snapQ4[o + 0].toDouble(),
						snapQ4[o + 1].toDouble(),
						snapQ4[o + 2].toDouble(),
						snapQ4[o + 3].toDouble(),
					)
					if (ang.isFinite() && ang > maxDeg) maxDeg = ang
					matchedThis = true
					break
				}
			}
			for (j in 0 until prevSnapCount) {
				if (prevSnapIds[j] == t.id) {
					val o = j * 4
					val ang = IkMath.quatAngleDeg(
						qCur.x.toDouble(),
						qCur.y.toDouble(),
						qCur.z.toDouble(),
						qCur.w.toDouble(),
						prevSnapQ4[o + 0].toDouble(),
						prevSnapQ4[o + 1].toDouble(),
						prevSnapQ4[o + 2].toDouble(),
						prevSnapQ4[o + 3].toDouble(),
					)
					if (ang.isFinite() && ang > maxDeg) maxDeg = ang
					matchedThis = true
					break
				}
			}
			if (matchedThis) matchedFresh++
		}
		return if (matchedFresh > 0) maxDeg else Double.POSITIVE_INFINITY
	}

	private fun captureImuSnapshot(bodyTrackers: List<Tracker>, nowNs: Long) {
		var n = 0
		for (i in bodyTrackers.indices) {
			val t = bodyTrackers[i]
			if (!isPhysicalBodyImu(t) || !isFreshImu(t, nowNs)) continue
			val qRaw = t.getRawRotation()
			if (!IkMath.isFiniteNonZeroQuat(qRaw, 1e-8)) continue
			if (n >= IMU_SNAP_CAP) break
			snapIds[n] = t.id
			val o = n * 4
			snapQ4[o + 0] = qRaw.x
			snapQ4[o + 1] = qRaw.y
			snapQ4[o + 2] = qRaw.z
			snapQ4[o + 3] = qRaw.w
			n++
		}
		snapCount = n
		snapAnchorNs = nowNs
	}

	private fun snapshotState(
		pNow: Vector3,
		qNow: Quaternion,
		hasVel: Boolean,
		vNow: Vector3,
		bodyTrackers: List<Tracker>,
		nowNs: Long,
	) {
		prevPos = pNow
		prevRot = qNow
		if (hasVel && IkMath.isFiniteVec3(vNow)) {
			prevVel = vNow
			hasPrevVelSample = true
		} else {
			hasPrevVelSample = false
		}
		prevSnapCount = 0
		captureImuSnapshot(bodyTrackers, nowNs)
	}
}

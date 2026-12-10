package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.trackers.Tracker
import io.eiren.util.logging.LogManager
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import java.util.Locale
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Self-contained Playspace Recenter Auto-Yaw-Shift and HMD Tracking-Loss / Glitch Guard.
 *
 * First-principles physical model (zero heap allocations on the 200+ Hz tick):
 *  - Detects HMD tracking loss, stale packets (> 50 ms), and SteamVR velocity dead-reckoning
 *    (non-zero velocity bit-identical >= 0.10 s), requiring 0.25 s continuous live frames
 *    before releasing stabilization hold.
 *  - Integrates 0th-order (bit-identical freeze) and 1st-order (6-DoF constant-screw linear
 *    dead-reckoning) into one unified pre-cut optical-hold timer (`opticalHoldS >= 0.055 s`),
 *    catching wireless VRLink catch-up snaps with zero reliance on HMD velocity or controllers.
 *  - Verifies candidate playspace recenters over a 90 ms rigid gravity-aligned SE(2) settlement
 *    window (`qHyp = Ry(dyaw) * qPre`, continuous envelope `6.0 + 35.0 * t deg`, sign-free optical
 *    smoothness ceiling `250 deg/s` for `dRot > 1.5 deg`, optional fresh non-G1-frozen controller
 *    SE(2) consistency `<= 8 cm / 15 deg` with 25 ms pipe-stagger grace, and natural multi-cut
 *    composition) before applying exact vertical-only world-Y `yawFix` shifts to active IMUs.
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

		// Unified optical-hold (1st-order dead-reckoning) & SE(2) settlement filter constants
		const val DR_HOLD_STALL_S = 0.055
		const val DR_MIN_DP_M = 0.0001
		const val DR_MIN_DROT_DEG = 0.025
		const val DR_COS_THRESH = 0.999657
		const val DR_RATIO_REL_TOL = 0.08
		const val SE2_TILT_MAX_DEG = 6.0
		const val SE2_SETTLE_RATE_DEG_S = 35.0
		const val CONFIRM_WINDOW_S = 0.090
		const val SNAPBACK_STEP_DEG = 1.5
		const val SNAPBACK_OMEGA_DEG_S = 250.0
		const val CTRL_G1_FREEZE_S = 0.10
		const val CTRL_SE2_MAX_POS_M = 0.08
		const val CTRL_SE2_MAX_ROT_DEG = 15.0
		const val CTRL_STAGGER_S = 0.025

		private const val DT_HIST_CAP = 15
		private const val IMU_SNAP_CAP = 24
		private const val RAD_TO_DEG = 180.0 / PI
		private const val REVERSAL_MIN_RAD = 10.0 * PI / 180.0

		/**
		 * Exact SO(2) Frobenius projection of `qNow * qPrev.inv()` onto pure world-Y rotation.
		 * Preserves exact vertical yaw even in the presence of small simultaneous pitch/roll noise.
		 */
		fun extractVerticalYawRad(qPrev: Quaternion, qNow: Quaternion): Float = extractVerticalYawRadD(
			qPrev.w.toDouble(),
			qPrev.x.toDouble(),
			qPrev.y.toDouble(),
			qPrev.z.toDouble(),
			qNow.w.toDouble(),
			qNow.x.toDouble(),
			qNow.y.toDouble(),
			qNow.z.toDouble(),
		).toFloat()

		private fun extractVerticalYawRadD(
			pw: Double,
			px: Double,
			py: Double,
			pz: Double,
			nw: Double,
			nx: Double,
			ny: Double,
			nz: Double,
		): Double {
			// qd = qNow * qPrev.inv() (using conjugate for unit quaternions, normalized below)
			val dw = nw * pw + nx * px + ny * py + nz * pz
			val dx = -nw * px + nx * pw - ny * pz + nz * py
			val dy = -nw * py + nx * pz + ny * pw - nz * px
			val dz = -nw * pz - nx * py + ny * px + nz * pw
			val n2 = dw * dw + dx * dx + dy * dy + dz * dz
			if (!n2.isFinite() || n2 < 1e-24) return 0.0
			val inv = 1.0 / sqrt(n2)
			val w = dw * inv
			val x = dx * inv
			val y = dy * inv
			val z = dz * inv
			val r00 = 1.0 - 2.0 * (y * y + z * z)
			val r02 = 2.0 * (x * z + y * w)
			val r20 = 2.0 * (x * z - y * w)
			val r22 = 1.0 - 2.0 * (x * x + y * y)
			val s = r02 - r20
			val c = r00 + r22
			if (s * s + c * c < 1e-12) return 0.0
			return atan2(s, c)
		}

		private fun wrapRad(rad: Double): Double {
			val twoPi = 2.0 * PI
			var a = rad
			while (a > PI) a -= twoPi
			while (a < -PI) a += twoPi
			return a
		}

		private fun quatAngleDegWxyz(
			aw: Double,
			ax: Double,
			ay: Double,
			az: Double,
			bw: Double,
			bx: Double,
			by: Double,
			bz: Double,
		): Double = IkMath.quatAngleDeg(ax, ay, az, aw, bx, by, bz, bw)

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
	val isPendingRecenter: Boolean
		get() = pendActive
	var recenterCount: Long = 0L
		private set
	var totalShiftDeg: Double = 0.0
		private set
	var lastCommitDpM: Double = 0.0
		private set
	var lastCommitDRotDeg: Double = 0.0
		private set
	var lastCommitShiftedCount: Int = 0
		private set

	private var lastTickNs: Long = 0L
	private var hasPrev: Boolean = false
	private var prevPosX: Float = 0f
	private var prevPosY: Float = 0f
	private var prevPosZ: Float = 0f
	private var prevRotW: Float = 1f
	private var prevRotX: Float = 0f
	private var prevRotY: Float = 0f
	private var prevRotZ: Float = 0f
	private var prevVelX: Float = 0f
	private var prevVelY: Float = 0f
	private var prevVelZ: Float = 0f
	private var hasPrevVelSample: Boolean = false
	private var prevStepVelX: Double = 0.0
	private var prevStepVelY: Double = 0.0
	private var prevStepVelZ: Double = 0.0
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

	// Unified 0th + 1st-order optical-hold (6-DoF constant-screw dead-reckoning) state
	private var opticalHoldS: Double = 0.0
	private var drHasRef: Boolean = false
	private var drRefVx: Double = 0.0
	private var drRefVy: Double = 0.0
	private var drRefVz: Double = 0.0
	private var drRefWx: Double = 0.0
	private var drRefWy: Double = 0.0
	private var drRefWz: Double = 0.0
	private var drRefRat: Double = 0.0

	// Post-cut rigid SE(2) settlement filter state
	private var pendActive: Boolean = false
	private var pendStartNs: Long = 0L
	private var pendDyawRad: Double = 0.0
	private var pendCutDyawRad: Double = 0.0
	private var pendDpM: Double = 0.0
	private var pendDRotDeg: Double = 0.0
	private var pendPPreX: Double = 0.0
	private var pendPPreY: Double = 0.0
	private var pendPPreZ: Double = 0.0
	private var pendQHypW: Double = 1.0
	private var pendQHypX: Double = 0.0
	private var pendQHypY: Double = 0.0
	private var pendQHypZ: Double = 0.0
	private var pendCtrlMask: Int = 0
	private var pendCtrlOk: Boolean = false

	// Optional 2-slot live controller G1 freeze & pre-cut SE(2) snapshot buffers ([x,y,z], [w,x,y,z])
	private val ctrlPos = DoubleArray(6)
	private val ctrlRot = DoubleArray(8)
	private val ctrlPrevPos = DoubleArray(6)
	private val ctrlPrevRot = DoubleArray(8)
	private val ctrlFrzS = DoubleArray(2)
	private val ctrlHasPrev = BooleanArray(2)
	private val pendCtrlPrePos = DoubleArray(6)
	private val pendCtrlPreRot = DoubleArray(8)

	private val dtHist = DoubleArray(DT_HIST_CAP)
	private val dtScratch = DoubleArray(DT_HIST_CAP)
	private var dtHistWrite: Int = 0
	private var dtHistCount: Int = 0

	// Fixed-capacity IMU raw-rotation snapshot tables (flat primitive FloatArray to avoid Quaternion boxing)
	private val snapIds = IntArray(IMU_SNAP_CAP) { -1 }
	private val snapQ4 = FloatArray(IMU_SNAP_CAP * 4)
	private var snapCount: Int = 0
	private var snapAnchorNs: Long = 0L

	// Older rolling anchor during omitted-velocity micro-drift / optical-hold streaks (0.15..0.30 s span)
	private val prevSnapIds = IntArray(IMU_SNAP_CAP) { -1 }
	private val prevSnapQ4 = FloatArray(IMU_SNAP_CAP * 4)
	private var prevSnapCount: Int = 0

	fun reset() {
		lastEvent = Event.NONE
		lastDeltaYawRad = 0f
		isStabilizing = false
		isHmdLost = false
		lastCommitDpM = 0.0
		lastCommitDRotDeg = 0.0
		lastCommitShiftedCount = 0
		lastTickNs = 0L
		hasPrev = false
		prevPosX = 0f
		prevPosY = 0f
		prevPosZ = 0f
		prevRotW = 1f
		prevRotX = 0f
		prevRotY = 0f
		prevRotZ = 0f
		prevVelX = 0f
		prevVelY = 0f
		prevVelZ = 0f
		hasPrevVelSample = false
		prevStepVelX = 0.0
		prevStepVelY = 0.0
		prevStepVelZ = 0.0
		hasPrevStepVel = false
		hasPrevVelBits = false
		velSameAccumS = 0.0
		lastMovedNs = 0L
		frozenAccumS = 0.0
		holdRemainingS = 0.0
		wasHmdLost = false
		opticalHoldS = 0.0
		drHasRef = false
		drRefVx = 0.0
		drRefVy = 0.0
		drRefVz = 0.0
		drRefWx = 0.0
		drRefWy = 0.0
		drRefWz = 0.0
		drRefRat = 0.0
		pendActive = false
		pendStartNs = 0L
		pendDyawRad = 0.0
		pendCutDyawRad = 0.0
		pendDpM = 0.0
		pendDRotDeg = 0.0
		pendPPreX = 0.0
		pendPPreY = 0.0
		pendPPreZ = 0.0
		pendQHypW = 1.0
		pendQHypX = 0.0
		pendQHypY = 0.0
		pendQHypZ = 0.0
		pendCtrlMask = 0
		pendCtrlOk = false
		ctrlPos.fill(0.0)
		ctrlRot.fill(0.0)
		ctrlPrevPos.fill(0.0)
		ctrlPrevRot.fill(0.0)
		ctrlFrzS.fill(0.0)
		ctrlHasPrev.fill(false)
		pendCtrlPrePos.fill(0.0)
		pendCtrlPreRot.fill(0.0)
		dtHistWrite = 0
		dtHistCount = 0
		snapCount = 0
		snapAnchorNs = 0L
		prevSnapCount = 0
	}

	@JvmOverloads
	fun update(
		headTracker: Tracker?,
		bodyTrackers: List<Tracker>,
		nowNs: Long,
		leftHandTracker: Tracker? = null,
		rightHandTracker: Tracker? = null,
	): Event {
		lastEvent = Event.NONE
		lastDeltaYawRad = 0f

		val dtS = if (lastTickNs == 0L || nowNs <= lastTickNs) {
			0.0
		} else {
			(nowNs - lastTickNs) * 1e-9
		}
		lastTickNs = nowNs

		// Capture pre-tick non-frozen controller availability before updating G1 freeze timers
		var preCtrlMask = 0
		if (ctrlHasPrev[0] && ctrlFrzS[0] < CTRL_G1_FREEZE_S) preCtrlMask = preCtrlMask or 1
		if (ctrlHasPrev[1] && ctrlFrzS[1] < CTRL_G1_FREEZE_S) preCtrlMask = preCtrlMask or 2
		val validCtrlMask = captureController(0, leftHandTracker, nowNs) or captureController(1, rightHandTracker, nowNs)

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

		// 2. SteamVR velocity dead-reckoning detector: non-zero velocity bit-identical >= 0.10 s
		val hasVel = headTracker.hasVelocity
		val vNow = if (hasVel) headTracker.getVelocity() else Vector3.NULL
		val vFin = hasVel && IkMath.isFiniteVec3(vNow)
		if (vFin) {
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

		// 3. First valid frame / returning from outage / host timing stall
		val isStall = if (dtS > HOST_STALL_DT_S) {
			true
		} else if (hasPrev && !wasHmdLost && dtHistCount >= 5 && dtS > STALL_MIN_DT_S) {
			System.arraycopy(dtHist, 0, dtScratch, 0, dtHistCount)
			val dtMed = IkMath.medianInPlace(dtScratch, dtHistCount)
			dtMed > 0.0 && dtS > STALL_MEDIAN_MULT * dtMed
		} else {
			false
		}
		if (!hasPrev || wasHmdLost || isStall) {
			val ev = if (!hasPrev) {
				Event.NONE
			} else if (wasHmdLost) {
				Event.GLITCH_HOLD
			} else {
				Event.STALL_HOLD
			}
			snapshotState(pNow, qNow, vFin, vNow, bodyTrackers, nowNs)
			hasPrev = true
			pendActive = false
			drHasRef = false
			opticalHoldS = 0.0
			lastMovedNs = nowNs
			frozenAccumS = 0.0
			wasHmdLost = false
			isHmdLost = false
			lastEvent = ev
			updateCtrlG1(validCtrlMask, 0.0)
			if (ev == Event.NONE) {
				isStabilizing = false
			} else {
				holdRemainingS = RETURN_DEBOUNCE_S
				hasPrevStepVel = false
				isStabilizing = true
			}
			return ev
		}

		// 4. Single-tick deltas & pre-cut hold/freeze capture BEFORE updating lastMovedNs
		val preCutFrozenS = max(frozenAccumS, (nowNs - lastMovedNs) * 1e-9)
		val preHoldS = max(preCutFrozenS, opticalHoldS)
		val dx = (pNow.x - prevPosX).toDouble()
		val dy = (pNow.y - prevPosY).toDouble()
		val dz = (pNow.z - prevPosZ).toDouble()
		val dp = sqrt(dx * dx + dy * dy + dz * dz)
		val dRotDeg = quatAngleDegWxyz(
			qNow.w.toDouble(),
			qNow.x.toDouble(),
			qNow.y.toDouble(),
			qNow.z.toDouble(),
			prevRotW.toDouble(),
			prevRotX.toDouble(),
			prevRotY.toDouble(),
			prevRotZ.toDouble(),
		)

		val poseChanged = (pNow.x.toRawBits() != prevPosX.toRawBits()) ||
			(pNow.y.toRawBits() != prevPosY.toRawBits()) ||
			(pNow.z.toRawBits() != prevPosZ.toRawBits()) ||
			(qNow.w.toRawBits() != prevRotW.toRawBits()) ||
			(qNow.x.toRawBits() != prevRotX.toRawBits()) ||
			(qNow.y.toRawBits() != prevRotY.toRawBits()) ||
			(qNow.z.toRawBits() != prevRotZ.toRawBits())
		val dtChgS = if (poseChanged) max((nowNs - lastMovedNs) * 1e-9, 0.004) else max(dtS, 0.004)
		if (poseChanged) {
			lastMovedNs = nowNs
		}

		var accelJump = false
		if (dtS >= 0.004) {
			if (vFin && hasPrevVelSample && dp > ACCEL_MIN_DP_M) {
				val dvx = (vNow.x - prevVelX).toDouble()
				val dvy = (vNow.y - prevVelY).toDouble()
				val dvz = (vNow.z - prevVelZ).toDouble()
				if (sqrt(dvx * dvx + dvy * dvy + dvz * dvz) / dtS > JUMP_ACCEL_MPS2) {
					accelJump = true
				}
			} else if (!hasVel && dp > ACCEL_NO_VEL_MIN_DP_M && hasPrevStepVel) {
				val svx = (dx / dtS) - prevStepVelX
				val svy = (dy / dtS) - prevStepVelY
				val svz = (dz / dtS) - prevStepVelZ
				if (sqrt(svx * svx + svy * svy + svz * svz) / dtS > JUMP_ACCEL_MPS2) {
					accelJump = true
				}
			}
			prevStepVelX = dx / dtS
			prevStepVelY = dy / dtS
			prevStepVelZ = dz / dtS
			hasPrevStepVel = true
		}

		val isJump = (dp > JUMP_POS_M) || (dRotDeg > JUMP_ROT_DEG) || accelJump

		// 5. Unified 0th + 1st-order optical-hold integrator on non-jump ticks
		val inOpticalHold = if (!isJump) {
			updateOpticalHold(
				poseChanged,
				dp,
				dRotDeg,
				dx,
				dy,
				dz,
				qNow.w.toDouble(),
				qNow.x.toDouble(),
				qNow.y.toDouble(),
				qNow.z.toDouble(),
				dtS,
			)
		} else {
			false
		}

		if (isJump) {
			return handleJumpCut(
				pNow,
				qNow,
				vFin,
				vNow,
				dp,
				dRotDeg,
				preCutFrozenS,
				preHoldS,
				preCtrlMask,
				validCtrlMask,
				dtS,
				bodyTrackers,
				nowNs,
			)
		}

		updateCtrlG1(validCtrlMask, dtS)

		// 6. Normal live frame: advance running dt median & check pending SE(2) settlement
		if (dtS in 0.0005..HOST_STALL_DT_S) {
			dtHist[dtHistWrite] = dtS
			dtHistWrite = (dtHistWrite + 1) % DT_HIST_CAP
			if (dtHistCount < DT_HIST_CAP) dtHistCount++
		}
		frozenAccumS = 0.0

		if (pendActive) {
			val settleEv = stepPendingSettlement(
				pNow,
				qNow,
				vFin,
				vNow,
				dRotDeg,
				dtChgS,
				validCtrlMask,
				bodyTrackers,
				nowNs,
			)
			if (settleEv != null) return settleEv
		}

		if (holdRemainingS > 0.0 && !pendActive) {
			holdRemainingS = max(0.0, holdRemainingS - dtS.coerceIn(0.0, HOST_STALL_DT_S))
		}

		// Preserve bounded 0.15..0.30 s rolling IMU anchor during optical holds (bit-freeze or 6-DoF DR)
		// or omitted-velocity micro-drift so turning stalls are caught cleanly while quiet recenters pass.
		val preserveImuAnchor = inOpticalHold || (!hasVel && (dp < MICRO_DRIFT_POS_M) && (dRotDeg < MICRO_DRIFT_ROT_DEG))
		if (preserveImuAnchor && snapCount > 0) {
			prevPosX = pNow.x
			prevPosY = pNow.y
			prevPosZ = pNow.z
			prevRotW = qNow.w
			prevRotX = qNow.x
			prevRotY = qNow.y
			prevRotZ = qNow.z
			if (vFin) {
				prevVelX = vNow.x
				prevVelY = vNow.y
				prevVelZ = vNow.z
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
			snapshotState(pNow, qNow, vFin, vNow, bodyTrackers, nowNs)
		}
		isHmdLost = false
		isStabilizing = holdRemainingS > 0.0 || pendActive
		lastEvent = Event.NONE
		return Event.NONE
	}

	private fun captureController(slot: Int, trk: Tracker?, nowNs: Long): Int {
		if (trk == null || !trk.status.sendData || !trk.hasPosition || !trk.hasRotation) return 0
		val ldt = trk.lastDataTickNs
		if (ldt > 0L && (nowNs - ldt) * 1e-6 > MAX_HMD_AGE_MS) return 0
		val p = trk.position
		val q = trk.getRotation()
		val px = p.x.toDouble()
		val py = p.y.toDouble()
		val pz = p.z.toDouble()
		if (!(px + py + pz).isFinite()) return 0
		var cw = q.w.toDouble()
		var cx = q.x.toDouble()
		var cy = q.y.toDouble()
		var cz = q.z.toDouble()
		val cn2 = cw * cw + cx * cx + cy * cy + cz * cz
		if (!cn2.isFinite() || cn2 <= 1e-8) return 0
		val inv = 1.0 / sqrt(cn2)
		cw *= inv
		cx *= inv
		cy *= inv
		cz *= inv
		if (cw < 0.0 || (cw == 0.0 && (cx < 0.0 || (cx == 0.0 && (cy < 0.0 || (cy == 0.0 && cz < 0.0)))))) {
			cw = -cw
			cx = -cx
			cy = -cy
			cz = -cz
		}
		val po = slot * 3
		ctrlPos[po + 0] = px
		ctrlPos[po + 1] = py
		ctrlPos[po + 2] = pz
		val qo = slot * 4
		ctrlRot[qo + 0] = cw
		ctrlRot[qo + 1] = cx
		ctrlRot[qo + 2] = cy
		ctrlRot[qo + 3] = cz
		return 1 shl slot
	}

	private fun updateCtrlG1(validCtrlMask: Int, dtS: Double) {
		val dtC = dtS.coerceIn(0.0, 1.0)
		for (c in 0 until 2) {
			if ((validCtrlMask and (1 shl c)) != 0) {
				val po = c * 3
				val qo = c * 4
				val cSame = ctrlHasPrev[c] &&
					ctrlPos[po + 0].toRawBits() == ctrlPrevPos[po + 0].toRawBits() &&
					ctrlPos[po + 1].toRawBits() == ctrlPrevPos[po + 1].toRawBits() &&
					ctrlPos[po + 2].toRawBits() == ctrlPrevPos[po + 2].toRawBits() &&
					ctrlRot[qo + 0].toRawBits() == ctrlPrevRot[qo + 0].toRawBits() &&
					ctrlRot[qo + 1].toRawBits() == ctrlPrevRot[qo + 1].toRawBits() &&
					ctrlRot[qo + 2].toRawBits() == ctrlPrevRot[qo + 2].toRawBits() &&
					ctrlRot[qo + 3].toRawBits() == ctrlPrevRot[qo + 3].toRawBits()
				ctrlFrzS[c] = if (cSame) ctrlFrzS[c] + dtC else 0.0
				ctrlPrevPos[po + 0] = ctrlPos[po + 0]
				ctrlPrevPos[po + 1] = ctrlPos[po + 1]
				ctrlPrevPos[po + 2] = ctrlPos[po + 2]
				ctrlPrevRot[qo + 0] = ctrlRot[qo + 0]
				ctrlPrevRot[qo + 1] = ctrlRot[qo + 1]
				ctrlPrevRot[qo + 2] = ctrlRot[qo + 2]
				ctrlPrevRot[qo + 3] = ctrlRot[qo + 3]
				ctrlHasPrev[c] = true
			} else {
				ctrlHasPrev[c] = false
				ctrlFrzS[c] = 0.0
			}
		}
	}

	private fun checkCtrlSe2(
		px: Double,
		py: Double,
		pz: Double,
		pPreX: Double,
		pPreY: Double,
		pPreZ: Double,
		dyawRad: Double,
		ctrlMaskNow: Int,
		preMask: Int,
	): Boolean {
		if (preMask == 0) return true
		if ((preMask and ctrlMaskNow) != preMask) return false
		val cy = cos(dyawRad)
		val sy = sin(dyawRad)
		val hy = 0.5 * dyawRad
		val ryw = cos(hy)
		val ryy = sin(hy)
		var checked = 0
		for (c in 0 until 2) {
			val bit = 1 shl c
			if ((preMask and bit) != 0) {
				val po = c * 3
				val qo = c * 4
				val rx0 = pendCtrlPrePos[po + 0] - pPreX
				val ry0 = pendCtrlPrePos[po + 1] - pPreY
				val rz0 = pendCtrlPrePos[po + 2] - pPreZ
				val ddx = (ctrlPos[po + 0] - px) - (cy * rx0 + sy * rz0)
				val ddy = (ctrlPos[po + 1] - py) - ry0
				val ddz = (ctrlPos[po + 2] - pz) - (-sy * rx0 + cy * rz0)
				if (sqrt(ddx * ddx + ddy * ddy + ddz * ddz) > CTRL_SE2_MAX_POS_M) return false
				val pw = pendCtrlPreRot[qo + 0]
				val p1 = pendCtrlPreRot[qo + 1]
				val p2 = pendCtrlPreRot[qo + 2]
				val p3 = pendCtrlPreRot[qo + 3]
				val ew = ryw * pw - ryy * p2
				val e1 = ryw * p1 + ryy * p3
				val e2 = ryw * p2 + ryy * pw
				val e3 = ryw * p3 - ryy * p1
				val rotErr = quatAngleDegWxyz(
					ctrlRot[qo + 0],
					ctrlRot[qo + 1],
					ctrlRot[qo + 2],
					ctrlRot[qo + 3],
					ew,
					e1,
					e2,
					e3,
				)
				if (rotErr > CTRL_SE2_MAX_ROT_DEG) return false
				checked++
			}
		}
		return checked > 0
	}

	private fun updateOpticalHold(
		poseChanged: Boolean,
		dp: Double,
		dRotDeg: Double,
		dx: Double,
		dy: Double,
		dz: Double,
		nw: Double,
		nx: Double,
		ny: Double,
		nz: Double,
		dtS: Double,
	): Boolean {
		if (!poseChanged) {
			if (drHasRef) {
				opticalHoldS += dtS.coerceIn(0.0, 1.0)
			}
			return true
		}
		val rw = prevRotW.toDouble()
		val rx = prevRotX.toDouble()
		val ry = prevRotY.toDouble()
		val rz = prevRotZ.toDouble()
		var qdw = nw * rw + nx * rx + ny * ry + nz * rz
		var qdx = -nw * rx + nx * rw - ny * rz + nz * ry
		var qdy = -nw * ry + nx * rz + ny * rw - nz * rx
		var qdz = -nw * rz - nx * ry + ny * rx + nz * rw
		if (qdw < 0.0) {
			qdw = -qdw
			qdx = -qdx
			qdy = -qdy
			qdz = -qdz
		}
		val vn = sqrt(qdx * qdx + qdy * qdy + qdz * qdz)
		if (dp > DR_MIN_DP_M && dRotDeg > DR_MIN_DROT_DEG && vn > 1e-12) {
			val vhx = dx / dp
			val vhy = dy / dp
			val vhz = dz / dp
			val whx = qdx / vn
			val why = qdy / vn
			val whz = qdz / vn
			val rat = dp / dRotDeg
			var sameScrew = false
			if (drHasRef) {
				val c1 = vhx * drRefVx + vhy * drRefVy + vhz * drRefVz
				val c2 = whx * drRefWx + why * drRefWy + whz * drRefWz
				if (c1 >= DR_COS_THRESH &&
					c2 >= DR_COS_THRESH &&
					abs(rat - drRefRat) <= DR_RATIO_REL_TOL * max(drRefRat, 1e-9)
				) {
					sameScrew = true
				}
			}
			if (sameScrew) {
				opticalHoldS += dtS.coerceIn(0.0, 1.0)
				return true
			}
			opticalHoldS = 0.0
			drHasRef = true
			drRefVx = vhx
			drRefVy = vhy
			drRefVz = vhz
			drRefWx = whx
			drRefWy = why
			drRefWz = whz
			drRefRat = rat
			return false
		}
		opticalHoldS = 0.0
		drHasRef = false
		return false
	}

	private fun handleJumpCut(
		pNow: Vector3,
		qNow: Quaternion,
		vFin: Boolean,
		vNow: Vector3,
		dp: Double,
		dRotDeg: Double,
		preCutFrozenS: Double,
		preHoldS: Double,
		preCtrlMask: Int,
		validCtrlMask: Int,
		dtS: Double,
		bodyTrackers: List<Tracker>,
		nowNs: Long,
	): Event {
		holdRemainingS = RETURN_DEBOUNCE_S
		frozenAccumS = 0.0
		opticalHoldS = 0.0
		drHasRef = false
		hasPrevStepVel = false
		isHmdLost = false
		isStabilizing = true

		val rw = prevRotW.toDouble()
		val rx = prevRotX.toDouble()
		val ry = prevRotY.toDouble()
		val rz = prevRotZ.toDouble()
		val nw = qNow.w.toDouble()
		val nx = qNow.x.toDouble()
		val ny = qNow.y.toDouble()
		val nz = qNow.z.toDouble()
		val dyaw = extractVerticalYawRadD(rw, rx, ry, rz, nw, nx, ny, nz)
		val hy = 0.5 * dyaw
		val ryw = cos(hy)
		val ryy = sin(hy)
		val qhw = ryw * rw - ryy * ry
		val qhx = ryw * rx + ryy * rz
		val qhy = ryw * ry + ryy * rw
		val qhz = ryw * rz - ryy * rx
		val se2Err0 = quatAngleDegWxyz(nw, nx, ny, nz, qhw, qhx, qhy, qhz)

		var ev = when {
			preCutFrozenS >= PRECUT_FROZEN_S -> Event.GLITCH_HOLD
			preHoldS >= DR_HOLD_STALL_S || preCutFrozenS >= BIT_FREEZE_STALL_S || se2Err0 > SE2_TILT_MAX_DEG -> Event.STALL_HOLD
			else -> Event.RECENTER_SHIFT
		}
		if (ev == Event.RECENTER_SHIFT) {
			val maxImuRotDeg = computeMaxImuRotDeg(bodyTrackers, nowNs)
			if (!maxImuRotDeg.isFinite() || maxImuRotDeg >= IMU_STILL_MAX_ROT_DEG) {
				ev = Event.STALL_HOLD
			}
		}

		if (ev == Event.RECENTER_SHIFT) {
			if (pendActive) {
				if (!pendCtrlOk) {
					pendActive = false
					ev = Event.STALL_HOLD
				} else {
					val prevTot = pendDyawRad
					val newTot = wrapRad(prevTot + dyaw)
					if (abs(prevTot) > REVERSAL_MIN_RAD && abs(newTot) < 0.5 * abs(prevTot)) {
						pendActive = false
						ev = Event.GLITCH_HOLD
					} else {
						pendDyawRad = newTot
					}
				}
			} else {
				pendDyawRad = dyaw
			}
			if (ev == Event.RECENTER_SHIFT) {
				pendActive = true
				pendStartNs = nowNs
				pendCutDyawRad = dyaw
				pendDpM = dp
				pendDRotDeg = dRotDeg
				pendPPreX = prevPosX.toDouble()
				pendPPreY = prevPosY.toDouble()
				pendPPreZ = prevPosZ.toDouble()
				pendQHypW = qhw
				pendQHypX = qhx
				pendQHypY = qhy
				pendQHypZ = qhz
				pendCtrlMask = preCtrlMask
				System.arraycopy(ctrlPrevPos, 0, pendCtrlPrePos, 0, 6)
				System.arraycopy(ctrlPrevRot, 0, pendCtrlPreRot, 0, 8)
				pendCtrlOk = (preCtrlMask == 0) ||
					checkCtrlSe2(
						pNow.x.toDouble(),
						pNow.y.toDouble(),
						pNow.z.toDouble(),
						pendPPreX,
						pendPPreY,
						pendPPreZ,
						dyaw,
						validCtrlMask,
						preCtrlMask,
					)
				ev = Event.STALL_HOLD
			}
		} else {
			pendActive = false
		}

		updateCtrlG1(validCtrlMask, dtS)
		snapshotState(pNow, qNow, vFin, vNow, bodyTrackers, nowNs)
		lastEvent = ev
		return ev
	}

	private fun stepPendingSettlement(
		pNow: Vector3,
		qNow: Quaternion,
		vFin: Boolean,
		vNow: Vector3,
		dRotDeg: Double,
		dtChgS: Double,
		validCtrlMask: Int,
		bodyTrackers: List<Tracker>,
		nowNs: Long,
	): Event? {
		holdRemainingS = RETURN_DEBOUNCE_S
		val elapsedS = (nowNs - pendStartNs) * 1e-9
		if (!pendCtrlOk && elapsedS <= CTRL_STAGGER_S) {
			if (checkCtrlSe2(
					pNow.x.toDouble(),
					pNow.y.toDouble(),
					pNow.z.toDouble(),
					pendPPreX,
					pendPPreY,
					pendPPreZ,
					pendCutDyawRad,
					validCtrlMask,
					pendCtrlMask,
				)
			) {
				pendCtrlOk = true
			}
		}

		val se2Err = quatAngleDegWxyz(
			qNow.w.toDouble(),
			qNow.x.toDouble(),
			qNow.y.toDouble(),
			qNow.z.toDouble(),
			pendQHypW,
			pendQHypX,
			pendQHypY,
			pendQHypZ,
		)
		val stepOmega = dRotDeg / dtChgS

		val abortEv = when {
			!pendCtrlOk && elapsedS > CTRL_STAGGER_S -> Event.STALL_HOLD
			dRotDeg > SNAPBACK_STEP_DEG && stepOmega > SNAPBACK_OMEGA_DEG_S -> Event.GLITCH_HOLD
			se2Err > SE2_TILT_MAX_DEG + SE2_SETTLE_RATE_DEG_S * elapsedS -> Event.STALL_HOLD
			opticalHoldS >= DR_HOLD_STALL_S -> Event.STALL_HOLD
			else -> Event.NONE
		}
		if (abortEv != Event.NONE) {
			pendActive = false
			hasPrevStepVel = false
			isHmdLost = false
			isStabilizing = true
			snapshotState(pNow, qNow, vFin, vNow, bodyTrackers, nowNs)
			lastEvent = abortEv
			return abortEv
		}

		if (elapsedS >= CONFIRM_WINDOW_S) {
			pendActive = false
			val deltaYawRad = pendDyawRad.toFloat()
			var shiftedCount = 0
			for (i in bodyTrackers.indices) {
				val t = bodyTrackers[i]
				if (isPhysicalBodyImu(t)) {
					t.resetsHandler.applyPlayspaceYawShift(deltaYawRad, qNow)
					shiftedCount++
				}
			}
			lastDeltaYawRad = deltaYawRad
			lastCommitDpM = pendDpM
			lastCommitDRotDeg = pendDRotDeg
			lastCommitShiftedCount = shiftedCount
			recenterCount++
			totalShiftDeg += pendDyawRad * RAD_TO_DEG
			isHmdLost = false
			isStabilizing = true
			snapshotState(pNow, qNow, vFin, vNow, bodyTrackers, nowNs)
			lastEvent = Event.RECENTER_SHIFT
			LogManager.info(
				String.format(
					Locale.US,
					"[HmdRecenterGuard] Playspace recenter: dYaw=%.2f deg, dp=%.3f m, dRot=%.2f deg, shifted %d IMUs",
					pendDyawRad * RAD_TO_DEG,
					pendDpM,
					pendDRotDeg,
					shiftedCount,
				),
			)
			return Event.RECENTER_SHIFT
		}
		return null
	}

	private fun enterLost(dtS: Double): Event {
		wasHmdLost = true
		pendActive = false
		drHasRef = false
		opticalHoldS = 0.0
		frozenAccumS += dtS.coerceIn(0.0, 1.0)
		holdRemainingS = RETURN_DEBOUNCE_S
		hasPrevStepVel = false
		isHmdLost = true
		isStabilizing = true
		lastEvent = Event.HMD_LOST
		updateCtrlG1(0, dtS)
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
		vFin: Boolean,
		vNow: Vector3,
		bodyTrackers: List<Tracker>,
		nowNs: Long,
	) {
		prevPosX = pNow.x
		prevPosY = pNow.y
		prevPosZ = pNow.z
		prevRotW = qNow.w
		prevRotX = qNow.x
		prevRotY = qNow.y
		prevRotZ = qNow.z
		if (vFin) {
			prevVelX = vNow.x
			prevVelY = vNow.y
			prevVelZ = vNow.z
			hasPrevVelSample = true
		} else {
			hasPrevVelSample = false
		}
		prevSnapCount = 0
		captureImuSnapshot(bodyTrackers, nowNs)
	}
}

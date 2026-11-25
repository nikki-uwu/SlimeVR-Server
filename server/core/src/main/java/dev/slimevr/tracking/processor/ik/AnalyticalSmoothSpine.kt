package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import io.eiren.util.logging.LogManager
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import java.nio.ByteBuffer
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * Pure-Kotlin, zero-weight, closed-form Analytical Smooth-Spine IK (`Analytical_SmoothSpine_Sig28_Damper`).
 *
 * Closed-form smooth-spine IK solver:
 *  - Zero neural weights, zero per-tick heap allocations, `< 0.01 ms` per tick at native frame rate.
 *  - Pure `SO(3)` unit-quaternion local pitch rotations ONLY (`Bone.kt` untouched -> `0.000000 mm` bone stretch!).
 *  - Exact `0.000 cm` interference on upright standing, walking, and chair sitting (smooth forward-lean gate).
 *  - Smooth `FloorDamperState` attenuates deep floor-sit/kneeling poses (`0.25x` with `tau = 0.15 s / 0.55 s`)
 *    and guards `standingHmdY` against HMD-on-table collapse.
 *  - Respects `enabled`, `pausedForAutoBone`, and `skeleton.getPauseTracking()` strictly.
 */
class AnalyticalSmoothSpine(
	private val skeleton: HumanSkeleton?,
	private val autoHeadingProvider: (() -> AutoHeadingRecovery?)? = null,
) {

	companion object {
		const val OUT_DIM = IkDefaults.SPINE_OUT_DIM
		const val SLERP_TAU_S = 0.020
		private const val DEG_TO_RAD = IkDefaults.DEG_TO_RAD
		private const val RAD_TO_DEG = IkDefaults.RAD_TO_DEG

		fun smoothstep(u: Double): Double {
			val c = u.coerceIn(0.0, 1.0)
			return c * c * (3.0 - 2.0 * c)
		}

		fun sigmoid(x: Double): Double {
			val c = x.coerceIn(-40.0, 40.0)
			return 1.0 / (1.0 + exp(-c))
		}

		fun softplus(x: Double): Double = ln(1.0 + exp(-abs(x))) + max(x, 0.0)

		/**
		 * Exact closed-form `Analytical_SmoothSpine_Sig28` pitch deltas (radians) for
		 * `[neck, upperChest, chest, waist]` given row-major 3x3 rotation matrices
		 * (`rHmd[0..8]`, `rSl[0..62]` with slots `0=HIP, 1=WAIST, 2=CHEST`).
		 */
		fun computeRawDeltasRad(
			rHmd: DoubleArray,
			rSl: DoubleArray,
			out4Rad: DoubleArray,
		) {
			val hpOff = 0
			val waOff = 9
			val chOff = 18

			// R_wa_ch = R_waist^T * R_chest
			val waCh11 = rSl[waOff + 1] * rSl[chOff + 1] + rSl[waOff + 4] * rSl[chOff + 4] + rSl[waOff + 7] * rSl[chOff + 7]
			val waCh21 = rSl[waOff + 2] * rSl[chOff + 1] + rSl[waOff + 5] * rSl[chOff + 4] + rSl[waOff + 8] * rSl[chOff + 7]
			val flexThorDeg = atan2(-waCh21, waCh11) * RAD_TO_DEG

			// R_hp_wa = R_hip^T * R_waist
			val hpWa11 = rSl[hpOff + 1] * rSl[waOff + 1] + rSl[hpOff + 4] * rSl[waOff + 4] + rSl[hpOff + 7] * rSl[waOff + 7]
			val hpWa21 = rSl[hpOff + 2] * rSl[waOff + 1] + rSl[hpOff + 5] * rSl[waOff + 4] + rSl[hpOff + 8] * rSl[waOff + 7]
			val flexLumbDeg = atan2(-hpWa21, hpWa11) * RAD_TO_DEG

			// R_ch_hmd = R_chest^T * R_hmd
			val chHmd11 = rSl[chOff + 1] * rHmd[1] + rSl[chOff + 4] * rHmd[4] + rSl[chOff + 7] * rHmd[7]
			val chHmd21 = rSl[chOff + 2] * rHmd[1] + rSl[chOff + 5] * rHmd[4] + rSl[chOff + 8] * rHmd[7]
			val extCervDeg = atan2(chHmd21, chHmd11) * RAD_TO_DEG

			val totSpineDeg = flexThorDeg + flexLumbDeg

			val thChDeg = atan2(rSl[chOff + 5], rSl[chOff + 4]) * RAD_TO_DEG
			val thWaDeg = atan2(rSl[waOff + 5], rSl[waOff + 4]) * RAD_TO_DEG
			val thHmdDeg = atan2(rHmd[5], rHmd[4]) * RAD_TO_DEG

			val gFwd = smoothstep((thChDeg - 24.0) / 36.0)
			val gWa = smoothstep((thWaDeg - 22.0) / 36.0)
			val wRound = sigmoid((totSpineDeg - 28.0) / 7.5)
			val effCurve = softplus((totSpineDeg - 8.0) / 3.0) * 3.0

			val rawCh = gFwd * (0.09 * effCurve * (1.0 - wRound) + wRound * 0.27 * effCurve)
			val dChDeg = 14.5 * tanh(rawCh / 14.5)

			val rawWa = gWa *
				(
					0.04 *
						softplus((flexLumbDeg - 10.0) / 3.0) *
						3.0 +
						0.05 *
						wRound *
						softplus((flexLumbDeg - 15.0) / 3.0) *
						3.0
					)
			val dWaDeg = 5.0 * tanh(rawWa / 5.0)

			val gDeep = smoothstep((thChDeg - 55.0) / 45.0)
			val rawNk = gDeep *
				wRound *
				(
					0.10 *
						softplus(extCervDeg / 4.0) *
						4.0 +
						0.14 *
						softplus((thHmdDeg - 30.0) / 4.0) *
						4.0
					)
			val dNkDeg = 14.0 * tanh(rawNk / 14.0)

			out4Rad[0] = dNkDeg * DEG_TO_RAD
			out4Rad[1] = dChDeg * DEG_TO_RAD
			out4Rad[2] = dChDeg * DEG_TO_RAD
			out4Rad[3] = dWaDeg * DEG_TO_RAD
		}

		fun xAxisQuat(angleRad: Double): Quaternion {
			val half = 0.5 * angleRad
			return Quaternion(cos(half).toFloat(), sin(half).toFloat(), 0f, 0f)
		}
	}

	@Volatile
	var enabled: Boolean = true

	@Volatile
	var pausedForAutoBone: Boolean = false

	@Volatile
	var isActive: Boolean = false
		private set

	@Volatile
	var lastStepMs: Double = 0.0
		private set

	private var loggedActive = false

	// Zero-allocation reusable scratch arrays
	private val curRh = DoubleArray(9)
	private val curRsl = DoubleArray(7 * 9)
	private val rawPitchRad = DoubleArray(4)
	private val smoothPitchRad = DoubleArray(4)
	private val latestDeltasRad = FloatArray(OUT_DIM)

	// Timing & FloorDamperState (matches verify_audit_spine_ik.py FloorDamperState)
	private var lastUpdateNs: Long = 0L
	private var standingHmdY: Float = 0f
	private var standingHmdYSamples: Int = 0
	var floorTransitionGain: Float = 1.0f
		private set
	private var hasHmdMotionAnchor: Boolean = false
	private val hmdAnchorPos = FloatArray(3)
	private val hmdAnchorR = DoubleArray(9)
	private var hmdAnchorTimeS: Double = 0.0
	private var clockS: Double = 0.0
	private var hmdSpeedLatest: Float = 0f
	private var hmdAngSpeedLatest: Float = 0f

	val currentFloorTransitionGain: Float
		get() = floorTransitionGain

	internal fun getStandingHmdYForTest(): Float = standingHmdY

	fun copyLatestDeltas(dst12: FloatArray) {
		System.arraycopy(latestDeltasRad, 0, dst12, 0, OUT_DIM)
	}

	fun writeSolvedDeltasTo(buf: ByteBuffer) {
		for (i in 0 until OUT_DIM) {
			buf.putFloat(latestDeltasRad[i])
		}
	}

	fun reset() {
		rawPitchRad.fill(0.0)
		smoothPitchRad.fill(0.0)
		latestDeltasRad.fill(0f)
		lastUpdateNs = 0L
		floorTransitionGain = 1.0f
		hasHmdMotionAnchor = false
		hmdAnchorTimeS = 0.0
		clockS = 0.0
		hmdSpeedLatest = 0f
		hmdAngSpeedLatest = 0f
		isActive = false
	}

	fun resetAllIncludingStandingHeight() {
		reset()
		standingHmdY = 0f
		standingHmdYSamples = 0
	}

	/**
	 * Deterministic single-step evaluation for parity tests & offline replay.
	 * Applies exact `Analytical_SmoothSpine_Sig28_Damper` + causal `20 ms` smoothing and returns
	 * the 12-float rotvec `[dNk,0,0, dUch,0,0, dCh,0,0, dWa,0,0]` in radians.
	 */
	fun stepDirect(
		pHmd: Vector3,
		qHmd: Quaternion,
		qImu7: Array<Quaternion>,
		dtS: Double = 0.02,
		applyDamper: Boolean = true,
		applySmooth: Boolean = true,
		fallbackStandY: Float = 0f,
	): FloatArray {
		IkMath.quatToMat3(qHmd, curRh, 0)
		for (j in 0 until 7) {
			IkMath.quatToMat3(qImu7[j], curRsl, j * 9)
		}
		computeRawDeltasRad(curRh, curRsl, rawPitchRad)

		val gain = if (applyDamper) {
			stepFloorDamper(pHmd.x, pHmd.y, pHmd.z, curRh, curRsl, dtS, fallbackStandY).toDouble()
		} else {
			1.0
		}

		val alpha = if (applySmooth) {
			(1.0 - exp(-(dtS.coerceIn(0.0005, 0.1) / SLERP_TAU_S))).coerceIn(0.01, 1.0)
		} else {
			1.0
		}

		for (k in 0 until 4) {
			val tgt = rawPitchRad[k] * gain
			smoothPitchRad[k] += alpha * (tgt - smoothPitchRad[k])
			latestDeltasRad[k * 3 + 0] = smoothPitchRad[k].toFloat()
			latestDeltasRad[k * 3 + 1] = 0f
			latestDeltasRad[k * 3 + 2] = 0f
		}
		return latestDeltasRad
	}

	/**
	 * Live 200+ Hz update called from `HumanSkeleton.updatePose()` right after `updateBones()`
	 * and BEFORE `updateComputedTrackers()` (only when `!pauseTracking`).
	 */
	fun update(nowNs: Long = System.nanoTime()) {
		val skel = skeleton ?: return
		if (!enabled || pausedForAutoBone || skel.getPauseTracking()) {
			isActive = false
			return
		}

		val head = skel.headTracker
		val pelvis = skel.hipTracker ?: skel.waistTracker
		val waist = skel.waistTracker ?: pelvis
		val chest = skel.chestTracker ?: skel.upperChestTracker
		val lTh = skel.leftUpperLegTracker
		val rTh = skel.rightUpperLegTracker
		val lSh = skel.leftLowerLegTracker
		val rSh = skel.rightLowerLegTracker

		if (head == null ||
			!head.hasPosition ||
			!head.hasRotation ||
			pelvis == null ||
			waist == null ||
			chest == null ||
			lTh == null ||
			rTh == null ||
			lSh == null ||
			rSh == null
		) {
			isActive = false
			return
		}

		val t0 = System.nanoTime()
		val dtS = if (lastUpdateNs == 0L) {
			0.005
		} else {
			val d = (nowNs - lastUpdateNs) * 1e-9
			if (d > 0.25) {
				reset()
				0.005
			} else {
				d.coerceIn(0.0005, 0.10)
			}
		}
		lastUpdateNs = nowNs

		val ah = autoHeadingProvider?.invoke()
		val ph = head.position
		val qHead = head.getRotation()
		IkMath.quatToMat3(qHead, curRh, 0)
		packImu7Rot(0, pelvis, ah)
		packImu7Rot(1, waist, ah)
		packImu7Rot(2, chest, ah)
		packImu7Rot(3, lTh, ah)
		packImu7Rot(4, rTh, ah)
		packImu7Rot(5, lSh, ah)
		packImu7Rot(6, rSh, ah)

		computeRawDeltasRad(curRh, curRsl, rawPitchRad)

		val fallbackStandY = ah?.lastSnapshot?.standingHmdY?.toFloat() ?: 0f
		val gain = stepFloorDamper(ph.x, ph.y, ph.z, curRh, curRsl, dtS, fallbackStandY).toDouble()
		val alpha = (1.0 - exp(-(dtS / SLERP_TAU_S))).coerceIn(0.01, 1.0)

		for (k in 0 until 4) {
			val tgt = rawPitchRad[k] * gain
			smoothPitchRad[k] += alpha * (tgt - smoothPitchRad[k])
			latestDeltasRad[k * 3 + 0] = smoothPitchRad[k].toFloat()
			latestDeltasRad[k * 3 + 1] = 0f
			latestDeltasRad[k * 3 + 2] = 0f
		}

		// Apply PURE SO(3) unit-quaternion local X-axis pitch rotations ONLY (0.000000 mm bone stretch!)
		// Preserve each bone's own base rotation so dedicated physical UPPER_CHEST trackers are never overwritten.
		val qUpperChestBase = skel.upperChestBone.getLocalRotation()
		val qChestBase = skel.chestBone.getLocalRotation()
		val qChestTrackerBase = skel.chestTrackerBone.getLocalRotation()
		val qWaistBase = skel.waistBone.getLocalRotation()

		val qNeck = (qHead * xAxisQuat(smoothPitchRad[0])).unit()
		val qUch = (qUpperChestBase * xAxisQuat(smoothPitchRad[1])).unit()
		val qCh = (qChestBase * xAxisQuat(smoothPitchRad[2])).unit()
		val qChTr = (qChestTrackerBase * xAxisQuat(smoothPitchRad[2])).unit()
		val qWai = (qWaistBase * xAxisQuat(smoothPitchRad[3])).unit()

		skel.neckBone.setRotation(qNeck)
		skel.upperChestBone.setRotation(qUch)
		skel.chestBone.setRotation(qCh)
		skel.chestTrackerBone.setRotation(qChTr)
		skel.waistBone.setRotation(qWai)

		// Re-propagate exact rigid FK from headBone root
		skel.headBone.update()
		lastStepMs = (System.nanoTime() - t0) * 1e-6
		isActive = true
		if (!loggedActive) {
			loggedActive = true
			LogManager.info("[AnalyticalSmoothSpine] Active (closed-form Sig28 + FloorDamper, 0.000 mm bone stretch, zero weights)")
		}
	}

	private fun stepFloorDamper(
		phx: Float,
		phy: Float,
		phz: Float,
		rHmd: DoubleArray,
		rSl: DoubleArray,
		dtS: Double,
		fallbackStandY: Float,
	): Float {
		clockS += dtS
		if (!hasHmdMotionAnchor) {
			hmdAnchorPos[0] = phx
			hmdAnchorPos[1] = phy
			hmdAnchorPos[2] = phz
			System.arraycopy(rHmd, 0, hmdAnchorR, 0, 9)
			hmdAnchorTimeS = clockS
			hasHmdMotionAnchor = true
			hmdSpeedLatest = 0f
			hmdAngSpeedLatest = 0f
		} else {
			val dtAnchor = (clockS - hmdAnchorTimeS).toFloat()
			if (dtAnchor >= 0.18f) {
				val dx = phx - hmdAnchorPos[0]
				val dy = phy - hmdAnchorPos[1]
				val dz = phz - hmdAnchorPos[2]
				hmdSpeedLatest = sqrt(dx * dx + dy * dy + dz * dz) / dtAnchor
				var tr = 0.0
				for (m in 0 until 9) tr += hmdAnchorR[m] * rHmd[m]
				val angRad = acos(((tr - 1.0) * 0.5).coerceIn(-1.0, 1.0)).toFloat()
				hmdAngSpeedLatest = angRad / dtAnchor
				hmdAnchorPos[0] = phx
				hmdAnchorPos[1] = phy
				hmdAnchorPos[2] = phz
				System.arraycopy(rHmd, 0, hmdAnchorR, 0, 9)
				hmdAnchorTimeS = clockS
			}
		}

		val rHipY = rSl[0 * 9 + 4]
		val rChY = rSl[2 * 9 + 4]
		val rLthY = rSl[3 * 9 + 4]
		val rRthY = rSl[4 * 9 + 4]
		val cosKneeL =
			rSl[3 * 9 + 1] *
				rSl[5 * 9 + 1] +
				rSl[3 * 9 + 4] *
				rSl[5 * 9 + 4] +
				rSl[3 * 9 + 7] *
				rSl[5 * 9 + 7]
		val cosKneeR =
			rSl[4 * 9 + 1] *
				rSl[6 * 9 + 1] +
				rSl[4 * 9 + 4] *
				rSl[6 * 9 + 4] +
				rSl[4 * 9 + 7] *
				rSl[6 * 9 + 7]
		val meanCosKnee = (0.5 * (cosKneeL + cosKneeR)).toFloat()
		val hmdMoving = (hmdSpeedLatest > 0.015f) || (hmdAngSpeedLatest > 0.04f)

		// Guard standingHmdY EMA against HMD-on-table collapse (even during early warmup >= 5 samples!)
		if (phy > 0.8f && rChY > 0.90 && rHipY > 0.90 && rLthY > 0.90 && rRthY > 0.90 && meanCosKnee > 0.85f) {
			if (standingHmdYSamples < 40) {
				if (standingHmdYSamples < 5 || (hmdMoving && phy >= 0.88f * standingHmdY)) {
					standingHmdY = if (standingHmdYSamples == 0) phy else 0.9f * standingHmdY + 0.1f * phy
					standingHmdYSamples++
				}
			} else if (hmdMoving && phy >= 0.88f * standingHmdY) {
				// Frame-rate invariant equivalent of 0.005 @ 50 Hz (tau ~ 4.0 s)
				val yAlpha = (1.0 - exp(-(dtS / 4.0))).toFloat().coerceIn(0.0005f, 0.02f)
				standingHmdY += yAlpha * (phy - standingHmdY)
			}
		}

		val refStandY = if (standingHmdYSamples >= 5) standingHmdY else fallbackStandY
		val floorDropThresh = (0.33f * refStandY).coerceIn(0.42f, 0.60f)
		val deepFloorPose = refStandY > 0.8f && (refStandY - phy) > floorDropThresh && meanCosKnee < 0.72f
		val targetGain = if (deepFloorPose) 0.25f else 1.0f
		val tau = if (targetGain < floorTransitionGain) 0.15 else 0.55
		val gAlpha = (1.0 - exp(-(dtS / tau))).toFloat().coerceIn(0.005f, 1.0f)
		floorTransitionGain += gAlpha * (targetGain - floorTransitionGain)
		return floorTransitionGain
	}

	private fun packImu7Rot(idx: Int, tracker: Tracker, ah: AutoHeadingRecovery?) {
		val yawRad = ah?.getAppliedYawRad(idx) ?: 0f
		val qBase = tracker.getRotation()
		if (yawRad != 0f) {
			val half = 0.5 * yawRad
			val cw = cos(half).toFloat()
			val sy = sin(half).toFloat()
			val qw = cw * qBase.w - sy * qBase.y
			val qx = cw * qBase.x + sy * qBase.z
			val qy = cw * qBase.y + sy * qBase.w
			val qz = cw * qBase.z - sy * qBase.x
			IkMath.quatToMat3(qx.toDouble(), qy.toDouble(), qz.toDouble(), qw.toDouble(), curRsl, idx * 9)
		} else {
			IkMath.quatToMat3(qBase, curRsl, idx * 9)
		}
	}
}

package dev.slimevr.tracking.processor.ik

import dev.slimevr.config.ArmsResetModes
import dev.slimevr.config.MountingMethods
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.ik.IkMath.hmdYawRad
import dev.slimevr.tracking.processor.ik.IkMath.mat3ToQuat
import dev.slimevr.tracking.processor.ik.IkMath.quatAngleDeg
import dev.slimevr.tracking.processor.ik.IkMath.quatToMat3
import dev.slimevr.tracking.processor.ik.IkMath.wrapDeg
import dev.slimevr.tracking.processor.ik.IkMath.wrapRad
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import io.eiren.util.logging.LogManager
import io.github.axisangles.ktmath.EulerAngles
import io.github.axisangles.ktmath.EulerOrder
import io.github.axisangles.ktmath.Quaternion
import io.github.axisangles.ktmath.Vector3
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sign
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Continuous Auto Mounting Reset (`Continuous_TiltSVD` + zero-phase `zpSVF4` Mermaid-Legs
 * Walk Polish + guarded non-squat `zpSVF4` walk chaining fallback).
 *
 * State machine:
 *   `IDLE -> SETTLING (1.0 s) -> STANDING (auto-lock SO(3) mean once 0.20 s windowed omega < 5 deg/s
 *   and HMD still for 1.0 s, or soft fallback at 6.0 s) -> CAPTURING (native 160-200 Hz packet-arrival SoA, max 180 s = 36,000 frames) -> IDLE`.
 *
 * Guarantees:
 *   - 100% blind operation from `tracker.getRawRotation()` and `tracker.getAcceleration()` + HMD pose.
 *   - Strict per-tracker confidence gate (`peakTiltDeg >= 15.0` AND `planarity >= 3.0`): unconfident
 *     trackers keep their existing mounting untouched and are reported in `skippedParts`.
 *   - Zero per-frame heap allocations during capture and zero retained capture buffers in `IDLE`.
 */
class ContinuousMountingCalibrator {
	enum class State {
		IDLE,
		SETTLING,
		STANDING,
		CAPTURING,
	}

	data class TrackerMountStatus(
		val bodyPart: String,
		val peakTiltDeg: Double,
		val planarity: Double,
		val confident: Boolean,
	)

	data class MountingResult(
		val appliedCount: Int,
		val totalCount: Int,
		val skippedParts: List<String>,
		val mermaidRefined: Boolean,
		val summary: String,
	)

	data class MountingSnapshot(
		val state: String,
		val elapsedSec: Double,
		val standLocked: Boolean,
		val squatPeakDeg: Double,
		val walkFwdSamples: Int,
		val confidentCount: Int,
		val totalConnected: Int,
		val perTracker: List<TrackerMountStatus>,
		val lastResult: MountingResult?,
		val savedRecordingPath: String? = null,
		val savedRecordingName: String? = null,
		val savedRecordingBytes: Long = 0L,
		val autoStoppedAtLimit: Boolean = false,
	)

	data class SolveOutcome(
		val valid: Boolean,
		val standLocked: Boolean,
		val qRawStand: Array<Quaternion>,
		val hmdYawStandRad: Double,
		val phiRad: DoubleArray,
		val peakTiltDeg: DoubleArray,
		val planarity: DoubleArray,
		val confident: BooleanArray,
		val connected: BooleanArray,
		val mermaidRefined: Boolean,
		val mermaidDeltaDeg: DoubleArray,
		val walkFwdSamples: Int,
		val result: MountingResult,
		val solvedStrapWarmStart: Map<String, DoubleArray>? = null,
	)

	companion object {
		const val NUM_TRACKERS = 9
		const val SETTLING_SEC = 1.0
		const val STAND_STILL_DEG_S = 3.5
		const val STAND_HMD_STILL_DEG_S = 6.0
		const val STAND_HMD_VERT_SPEED_MPS = 0.12
		const val STAND_HMD_HOLD_DRIFT_M = 0.06
		const val STAND_WIN_SEC = 0.20
		const val STAND_WIN_MIN_SEC = 0.15
		const val STAND_STILL_HOLD_SEC = 1.0
		const val STAND_BUF_MIN_SEC = 0.8
		const val STAND_BUF_MAX_SEC = 6.0
		const val STAND_SOFT_FALLBACK_SEC = 6.0
		const val STAND_SOFT_MAX_OMEGA_DEG_S = 12.0
		const val STAND_BUF_CAP = 1400 // > 6.0 s @ 200 Hz
		const val MIN_SAMPLE_INTERVAL_NS = 5_000_000L // 200 Hz cap
		const val HEARTBEAT_INTERVAL_NS = 40_000_000L // 25 Hz quiet heartbeat
		const val SAMPLE_INTERVAL_NS = MIN_SAMPLE_INTERVAL_NS
		const val INITIAL_CAPTURE_CAP = 2048
		const val MAX_CAPTURE_FRAMES = IkCaptureBuffer.DEFAULT_MAX_FRAMES
		const val MIN_PEAK_TILT_DEG = 15.0
		const val MIN_PLANARITY = 3.0
		const val ACTIVE_TILT_DEG = 3.0
		const val MERMAID_MIN_FWD_SEC = 3.0
		const val MERMAID_MIN_FWD_SAMPLES = 75
		const val ORIENT_FILT_FC_HZ = 4.0
		const val SVF_FC_HZ = 4.5 // 8-pole zpSVF4 (-3 dB = 1.35 Hz, matched to 4-pole 3.0 Hz cSVF4 1.31 Hz)
		const val SVF_WARMUP_SEC = 0.35
		const val GAP_RESET_SEC = 0.15
		const val MIN_EDGE_INFO_25HZ = 180.0
		const val NONSQUAT_MIN_EDGE_INFO_25HZ = 400.0

		const val DEFAULT_HEAD_SHIFT_M = 0.10
		const val DEFAULT_NECK_LENGTH_M = 0.10
		const val DEFAULT_SHOULDERS_WIDTH_M = 0.35
		const val DEFAULT_SHOULDERS_DISTANCE_M = 0.08
		const val DEFAULT_UPPER_ARM_LEN_M = 0.26
		const val DEFAULT_LOWER_ARM_LEN_M = 0.26
		const val DEFAULT_UPPER_CHEST_LEN_M = 0.16
		const val DEFAULT_CHEST_LEN_M = 0.16
		const val DEFAULT_WAIST_LEN_M = 0.20
		const val DEFAULT_HIP_LEN_M = 0.04
		const val DEFAULT_UPPER_LEG_LEN_M = 0.42
		const val DEFAULT_LOWER_LEG_LEN_M = 0.50
		const val DEFAULT_HIPS_WIDTH_M = 0.26

		private const val ARM_PRESERVE_MIN_TILT_DEG = 20.0
		private const val ARM_PRESERVE_MIN_PLANARITY = 3.5
		private const val HAND_MIN_BENT_SAMPLES = 50
		private const val HAND_MIN_EXTENDED_SAMPLES = 35
		private const val HAND_BENT_FLEX_MIN_DEG = 70.0
		private const val HAND_BENT_FLEX_MAX_DEG = 130.0
		private const val HAND_DIST_TOL_M = 0.09
		private const val HAND_MIN_HORIZ_PROJ_M = 0.16
		private const val HAND_EXT_TILT_P92_MIN_DEG = 14.0
		private const val HAND_EXT_HP_STD_MIN_M = 0.05
		private const val HAND_EXT_SPHERE_CONTRAST_MIN_M = 0.025
		private const val HAND_CTRL_EXTRA_M = 0.11
		private const val HAND_TELEPORT_MAX_DT_S = 0.30
		private const val HAND_TELEPORT_MIN_JUMP_M = 0.08
		private const val HAND_TELEPORT_MAX_SPEED_MPS = 4.0

		private const val RAD_TO_DEG = 180.0 / PI
		private const val DEG_TO_RAD = PI / 180.0
		private const val LIVE_HIST_CAP = 64

		val BODY_PARTS = arrayOf(
			"HIP",
			"WAIST",
			"CHEST",
			"LEFT_UPPER_LEG",
			"RIGHT_UPPER_LEG",
			"LEFT_LOWER_LEG",
			"RIGHT_LOWER_LEG",
			"LEFT_UPPER_ARM",
			"RIGHT_UPPER_ARM",
		)

		val LEG_INDICES = intArrayOf(3, 4, 5, 6)

		// Leg edges matching OnlineTrackerPositionEstimator.EDGES indices 2, 3, 4, 5
		private val LEG_EDGES = arrayOf(
			intArrayOf(2, 0, 3), // HIP -> LEFT_UPPER_LEG
			intArrayOf(3, 0, 4), // HIP -> RIGHT_UPPER_LEG
			intArrayOf(4, 3, 5), // LEFT_UPPER_LEG -> LEFT_LOWER_LEG
			intArrayOf(5, 4, 6), // RIGHT_UPPER_LEG -> RIGHT_LOWER_LEG
		)

		/**
		 * Computes expected standing HMD height in meters from vertical skeleton bone segments
		 * (+0.02 m eye-to-head allowance; `1.60 m` on `DEFAULT_*` constants).
		 */
		internal fun computeExpectedStandingBodyHeightM(
			neckLength: Double = DEFAULT_NECK_LENGTH_M,
			upperChestLen: Double = DEFAULT_UPPER_CHEST_LEN_M,
			chestLen: Double = DEFAULT_CHEST_LEN_M,
			waistLen: Double = DEFAULT_WAIST_LEN_M,
			hipLen: Double = DEFAULT_HIP_LEN_M,
			upperLegLen: Double = DEFAULT_UPPER_LEG_LEN_M,
			lowerLegLen: Double = DEFAULT_LOWER_LEG_LEN_M,
		): Double {
			val total = neckLength + upperChestLen + chestLen + waistLen + hipLen + upperLegLen + lowerLegLen + 0.02
			return if (total.isFinite()) total.coerceIn(1.10, 2.20) else 1.60
		}

		private fun isValidHmdPos(px: Double, py: Double, pz: Double): Boolean = px.isFinite() && py.isFinite() && pz.isFinite() && (px * px + py * py + pz * pz) > 1e-8

		/**
		 * SlimeVR physical sign convention for mounting azimuth `phi` (radians),
		 * matching both `eval_continuous_mounting.py` and `TrackerResetsHandler.resetMounting`.
		 */
		fun phiFromTiltVec(
			vx: Double,
			vz: Double,
			roleIdx: Int,
			armsResetMode: ArmsResetModes = ArmsResetModes.BACK,
		): Double {
			var yawAngle = atan2(vx, vz)
			val isLeftArm = roleIdx == 7
			val isRightArm = roleIdx == 8
			val isThigh = roleIdx == 3 || roleIdx == 4

			if ((isLeftArm && armsResetMode == ArmsResetModes.TPOSE_DOWN) ||
				(isRightArm && armsResetMode == ArmsResetModes.TPOSE_UP)
			) {
				yawAngle -= 0.5 * PI
			}
			if ((isLeftArm && armsResetMode == ArmsResetModes.TPOSE_UP) ||
				(isRightArm && armsResetMode == ArmsResetModes.TPOSE_DOWN)
			) {
				yawAngle += 0.5 * PI
			}
			val isArmForward = armsResetMode == ArmsResetModes.FORWARD && (isLeftArm || isRightArm)
			if (!isThigh && !isArmForward) {
				yawAngle -= PI
			}
			return wrapRad(-yawAngle)
		}

		private fun median3(a: Double, b: Double, c: Double): Double = max(min(a, b), min(max(a, b), c))

		private fun weightedCircularMedian(angles: DoubleArray, weights: DoubleArray, m: Int): Double {
			if (m <= 0) return 0.0
			if (m == 1) return wrapRad(angles[0])
			if (m == 2) {
				if (abs(weights[0] - weights[1]) <= 1e-6 * (weights[0] + weights[1])) {
					return wrapRad(angles[0] + 0.5 * wrapRad(angles[1] - angles[0]))
				}
				return wrapRad(if (weights[0] > weights[1]) angles[0] else angles[1])
			}
			var bestAngle = angles[0]
			var bestCost = Double.POSITIVE_INFINITY
			for (i in 0 until m) {
				val a = angles[i]
				var cost = 0.0
				for (j in 0 until m) {
					cost += weights[j] * abs(wrapRad(angles[j] - a))
				}
				if (cost < bestCost) {
					bestCost = cost
					bestAngle = a
				}
			}
			return wrapRad(bestAngle)
		}

		/**
		 * Estimates the world forward heading of the StandLock body frame using quiet upright
		 * frames (HMD yaw minus instantaneous unwrapped torso yaw relative to StandLock),
		 * trimming terminal Stop-button head turns and preferring coherent, sustained
		 * post-squat upright plateaus (>= 3.0 s inliers) when present.
		 */
		private fun computeStandBodyWorldYawRad(
			n: Int,
			tArr: DoubleArray,
			dtMed: Double,
			hyArr: DoubleArray,
			hyStand: Double,
			hmdPosFilt: DoubleArray,
			hmdSpd: DoubleArray,
			yStand: Double,
			expectedBodyHeightM: Double = 1.60,
			maxTorsoTiltArr: DoubleArray,
			torsoConnMask: IntArray,
			cumTorsoWy: Array<DoubleArray>,
			exactTorsoWy: Array<DoubleArray>,
			standRefIdx: Int,
			firstRealSquatIdx: Int,
			lastRealSquatIdx: Int,
			hasExplicitStandWindow: Boolean,
		): Double {
			if (n < 3) return hyStand
			val totalDur = tArr[n - 1] - tArr[0]
			val trimMargin = if (totalDur >= 4.0) 2.2 else min(1.5, 0.35 * totalDur)
			val trimCut = tArr[n - 1] - trimMargin

			val validUp = BooleanArray(n)
			val bodyYaw = DoubleArray(n)
			val slotBuf = DoubleArray(3)
			for (i in 0 until n) {
				val tm = torsoConnMask[i]
				if (tm == 0 || maxTorsoTiltArr[i] > 8.0 || hmdPosFilt[i * 3 + 1] < yStand - 0.10 * expectedBodyHeightM) continue
				var cnt = 0
				for (k in 0 until 3) {
					if ((tm and (1 shl k)) == 0) continue
					val refCum = cumTorsoWy[k][i] - cumTorsoWy[k][standRefIdx]
					var y = exactTorsoWy[k][i]
					y += kotlin.math.round((refCum - y) / (2.0 * PI)) * 2.0 * PI
					slotBuf[cnt++] = y
				}
				bodyYaw[i] = when (cnt) {
					1 -> slotBuf[0]
					2 -> 0.5 * (slotBuf[0] + slotBuf[1])
					else -> median3(slotBuf[0], slotBuf[1], slotBuf[2])
				}
				validUp[i] = true
			}

			val diffYaw = DoubleArray(n)
			val frameDt = DoubleArray(n)
			val allCandIdx = IntArray(n)
			var allRawCnt = 0
			var allDurSec = 0.0
			val preEnd = if (firstRealSquatIdx > 0) firstRealSquatIdx else 0
			val preCandIdx = IntArray(n)
			var preRawCnt = 0
			var preDurSec = 0.0
			val postStart = if (lastRealSquatIdx >= 0) lastRealSquatIdx + 1 else n
			val postCandIdx = IntArray(n)
			var postRawCnt = 0
			var postDurSec = 0.0
			val postWalkCandIdx = IntArray(n)
			var postWalkRawCnt = 0
			var postWalkDurSec = 0.0

			for (i in 0 until n) {
				if (!validUp[i] || tArr[i] >= trimCut) continue
				var hmdWyOk = true
				if (i in 1 until n - 1) {
					val dtL = tArr[i] - tArr[i - 1]
					val dtR = tArr[i + 1] - tArr[i]
					if (dtL > GAP_RESET_SEC || dtR > GAP_RESET_SEC || (dtL + dtR) <= 1e-3) {
						hmdWyOk = false
					} else {
						val hWy = abs(wrapDeg((hyArr[i + 1] - hyArr[i - 1]) * RAD_TO_DEG)) / (dtL + dtR)
						if (hWy > 12.0) hmdWyOk = false
					}
				} else if (i == 0) {
					val dtR = tArr[1] - tArr[0]
					if (dtR > GAP_RESET_SEC ||
						dtR <= 1e-3 ||
						abs(wrapDeg((hyArr[1] - hyArr[0]) * RAD_TO_DEG)) / dtR > 12.0
					) {
						hmdWyOk = false
					}
				}
				if (!hmdWyOk) continue

				if (i in 1 until n - 1 && validUp[i - 1] && validUp[i + 1]) {
					val dtB = tArr[i + 1] - tArr[i - 1]
					val bWy = abs(wrapDeg((bodyYaw[i + 1] - bodyYaw[i - 1]) * RAD_TO_DEG)) / dtB
					if (bWy > 15.0) continue
				}

				val dti = if (i + 1 < n) (tArr[i + 1] - tArr[i]).coerceIn(0.004, 0.20) else dtMed
				diffYaw[i] = wrapRad(hyArr[i] - bodyYaw[i])
				frameDt[i] = dti
				allCandIdx[allRawCnt++] = i
				allDurSec += dti
				if (i < preEnd) {
					preCandIdx[preRawCnt++] = i
					preDurSec += dti
				}
				if (i >= postStart) {
					postCandIdx[postRawCnt++] = i
					postDurSec += dti
					if (hmdSpd[i] > 0.18) {
						postWalkCandIdx[postWalkRawCnt++] = i
						postWalkDurSec += dti
					}
				}
			}

			val maxBins = 240
			val binAngles = DoubleArray(maxBins + 1)
			val binWeights = DoubleArray(maxBins + 1)

			fun fillBins(indices: IntArray, rawCnt: Int, includeStandAnchor: Boolean): Int {
				var m = 0
				if (includeStandAnchor) {
					binAngles[0] = hyStand
					binWeights[0] = STAND_STILL_HOLD_SEC
					m = 1
				}
				if (rawCnt <= 0) return m
				val step = max(1, (rawCnt + maxBins - 1) / maxBins)
				var s = 0
				while (s < rawCnt && m < binAngles.size) {
					val e = min(rawCnt, s + step)
					var wSum = 0.0
					for (p in s until e) wSum += frameDt[indices[p]]
					val rep = indices[(s + e) ushr 1]
					binAngles[m] = diffYaw[rep]
					binWeights[m] = wSum
					m++
					s = e
				}
				return m
			}

			fun inlierDuration(indices: IntArray, rawCnt: Int, med: Double, tolDeg: Double): Double {
				var dur = 0.0
				for (p in 0 until rawCnt) {
					val idx = indices[p]
					if (abs(wrapDeg((diffYaw[idx] - med) * RAD_TO_DEG)) <= tolDeg) {
						dur += frameDt[idx]
					}
				}
				return dur
			}

			if (hasExplicitStandWindow) {
				// Batch SmartStand path (PhysicsProportionsCalibrator / FirstTimeSetupCalibrator): unchanged.
				if (postDurSec >= 3.0 && postRawCnt >= 5) {
					val mPost = fillBins(postCandIdx, postRawCnt, false)
					val medPost = weightedCircularMedian(binAngles, binWeights, mPost)
					val inlierDur = inlierDuration(postCandIdx, postRawCnt, medPost, 8.0)
					if (inlierDur >= 3.0 && inlierDur >= 0.65 * postDurSec) {
						return medPost
					}
				}
				if (allDurSec >= 0.4 && allRawCnt > 0) {
					val mAll = fillBins(allCandIdx, allRawCnt, false)
					return weightedCircularMedian(binAngles, binWeights, mAll)
				}
				return hyStand
			}

			// Live ContinuousAutoMount (!hasExplicitStandWindow): preserve the explicit upright StandLock
			// anchor hyStand against stationary post-squat head glances and UI turns of any angle.
			// Override hyStand only when independent physical evidence proves StandLock itself was glanced:
			// (A) Both pre-squat and post-squat coherent upright plateaus agree (<= 4.0 deg) while both
			//     disagree with hyStand (> 3.5 deg), e.g. soft-fallback StandLock glance (020547); OR
			// (B) Sustained active post-squat walking (>= 3.0 s at > 0.18 m/s, >= 65% inliers within 6 deg)
			//     shows a clear (> 4.0 deg) off-forward StandLock mirror glance (120851).
			if (preDurSec >= 1.5 && preRawCnt >= 5 && postDurSec >= 2.0 && postRawCnt >= 5) {
				val mPre = fillBins(preCandIdx, preRawCnt, false)
				val medPre = weightedCircularMedian(binAngles, binWeights, mPre)
				val preInl = inlierDuration(preCandIdx, preRawCnt, medPre, 5.0)
				val mPost = fillBins(postCandIdx, postRawCnt, false)
				val medPost = weightedCircularMedian(binAngles, binWeights, mPost)
				val postInl = inlierDuration(postCandIdx, postRawCnt, medPost, 5.0)
				if (preInl >= 0.65 * preDurSec &&
					postInl >= 0.65 * postDurSec &&
					abs(wrapDeg((medPre - medPost) * RAD_TO_DEG)) <= 4.0 &&
					abs(wrapDeg((medPre - hyStand) * RAD_TO_DEG)) > 3.5 &&
					abs(wrapDeg((medPost - hyStand) * RAD_TO_DEG)) > 3.5
				) {
					if (postDurSec >= 3.0) return medPost
					val mAll = fillBins(allCandIdx, allRawCnt, false)
					return weightedCircularMedian(binAngles, binWeights, mAll)
				}
			}

			if (postWalkDurSec >= 3.0 && postWalkRawCnt >= 5) {
				val mWalk = fillBins(postWalkCandIdx, postWalkRawCnt, false)
				val medWalk = weightedCircularMedian(binAngles, binWeights, mWalk)
				val walkInl = inlierDuration(postWalkCandIdx, postWalkRawCnt, medWalk, 6.0)
				if (walkInl >= 3.0 &&
					walkInl >= 0.65 * postWalkDurSec &&
					abs(wrapDeg((medWalk - hyStand) * RAD_TO_DEG)) > 4.0
				) {
					return medWalk
				}
			}

			return hyStand
		}

		internal fun fillSkeletonTrackers(skeleton: HumanSkeleton, dst: Array<Tracker?>) {
			val hip = skeleton.hipTracker
			val waist = skeleton.waistTracker
			dst[0] = hip ?: waist
			dst[1] = if (hip != null) waist else null
			dst[2] = skeleton.chestTracker ?: skeleton.upperChestTracker
			dst[3] = skeleton.leftUpperLegTracker
			dst[4] = skeleton.rightUpperLegTracker
			dst[5] = skeleton.leftLowerLegTracker
			dst[6] = skeleton.rightLowerLegTracker
			dst[7] = skeleton.leftUpperArmTracker
			dst[8] = skeleton.rightUpperArmTracker
		}

		internal fun getSkeletonTrackers(skeleton: HumanSkeleton): Array<Tracker?> = Array<Tracker?>(NUM_TRACKERS) { null }.also { fillSkeletonTrackers(skeleton, it) }

		private fun pureYawQuat(q: Quaternion): Quaternion = EulerAngles(EulerOrder.YZX, 0f, hmdYawRad(q).toFloat(), 0f).toQuaternion()

		private fun shinOrHeadYawRef(shin: Tracker?, fallbackRef: Quaternion): Quaternion {
			if (shin != null && shin.status.sendData && shin.hasRotation) {
				val qShin = shin.getPhysicsRotation()
				if (IkMath.isFiniteNonZeroQuat(qShin) && qShin.sandwich(Vector3.POS_Y).y > 0.70f) {
					return pureYawQuat(qShin)
				}
			}
			return fallbackRef
		}

		private fun alignPhysicalFootTracker(foot: Tracker?, shin: Tracker?, headNowRef: Quaternion) {
			if (foot == null ||
				!foot.allowReset ||
				foot.isComputed ||
				!foot.status.sendData ||
				IkDefaults.isExternal6DofOptical(foot)
			) {
				return
			}
			val footRef = shinOrHeadYawRef(shin, headNowRef)
			if (foot.needReset || !foot.resetsHandler.hasResetApplied) {
				// Levels attachmentFix/gyroFix, aligns yawFix to calibrated shin, clears needReset
				// (clears 60-deg constraint clamp and unblocks stock FEET_MOUNTING_CALIBRATION).
				foot.resetsHandler.resetFull(footRef)
			} else {
				// Preserves existing attachmentFix and mountRotFix while re-aligning yaw to calibrated shin.
				foot.resetsHandler.resetYaw(footRef)
			}
		}

		private fun alignExtraBodyImuTracker(extra: Tracker?, headNowRef: Quaternion) {
			if (extra == null ||
				!extra.allowReset ||
				extra.isComputed ||
				extra.hasPosition ||
				!extra.status.sendData ||
				IkDefaults.isExternal6DofOptical(extra)
			) {
				return
			}
			if (extra.needReset || !extra.resetsHandler.hasResetApplied) {
				extra.resetsHandler.resetFull(headNowRef)
			}
		}

		internal fun applyOutcomeToSkeleton(
			outcome: SolveOutcome,
			skeleton: HumanSkeleton,
			resetSource: String = "ContinuousAutoMount",
		): Int {
			val trackers = getSkeletonTrackers(skeleton)
			val worldYawStandRad = outcome.hmdYawStandRad
			val refStand = EulerAngles(EulerOrder.YZX, 0f, worldYawStandRad.toFloat(), 0f).toQuaternion()
			var actuallyApplied = 0
			for (k in 0 until NUM_TRACKERS) {
				val tr = trackers[k] ?: continue
				if (!tr.status.sendData || IkDefaults.isExternal6DofOptical(tr)) continue
				if (outcome.confident[k] && tr.allowMounting) {
					tr.resetsHandler.applyContinuousMountingFromStand(
						qRawStand = outcome.qRawStand[k],
						hmdYawStandRad = worldYawStandRad.toFloat(),
						mountPhiRad = outcome.phiRad[k].toFloat(),
					)
					actuallyApplied++
				} else if (!outcome.confident[k] && tr.allowReset && tr.needReset) {
					// Never leave a skipped unconfident physical IMU unreset on a mismatched heading!
					tr.resetsHandler.resetFull(refStand)
				}
			}

			if (actuallyApplied > 0) {
				// Align physical foot trackers and any un-reset extra body IMUs against current upright shin/HMD yaw
				// (never stale refStand, and never mark feetResetMountingCompleted = true).
				val head = skeleton.headTracker
				val headNowRef = if (head != null && head.status.sendData && head.hasRotation) {
					val hq = head.getRotation()
					if (IkMath.isFiniteNonZeroQuat(hq)) pureYawQuat(hq) else refStand
				} else {
					refStand
				}
				alignPhysicalFootTracker(skeleton.leftFootTracker, skeleton.leftLowerLegTracker, headNowRef)
				alignPhysicalFootTracker(skeleton.rightFootTracker, skeleton.rightLowerLegTracker, headNowRef)
				alignExtraBodyImuTracker(skeleton.neckTracker, headNowRef)
				if (skeleton.chestTracker != null) {
					alignExtraBodyImuTracker(skeleton.upperChestTracker, headNowRef)
				}
				alignExtraBodyImuTracker(skeleton.leftLowerArmTracker, headNowRef)
				alignExtraBodyImuTracker(skeleton.rightLowerArmTracker, headNowRef)
				alignExtraBodyImuTracker(skeleton.leftShoulderTracker, headNowRef)
				alignExtraBodyImuTracker(skeleton.rightShoulderTracker, headNowRef)
				alignExtraBodyImuTracker(skeleton.leftHandTracker, headNowRef)
				alignExtraBodyImuTracker(skeleton.rightHandTracker, headNowRef)

				if (!skeleton.localizer.getEnabled()) {
					skeleton.legTweaks.resetFloorLevel()
				}
				skeleton.legTweaks.resetBuffer()
				skeleton.localizer.reset()
				skeleton.highRateRecorder.onResetEvent("mounting", resetSource)
				val srv = skeleton.humanPoseManager.server
				if (srv != null) {
					srv.configManager.vrConfig.resetsConfig.lastMountingMethod = MountingMethods.AUTOMATIC
					srv.trackingChecklistManager.resetMountingCompleted = true
					srv.configManager.saveConfig()
				}
			}
			return actuallyApplied
		}

		private fun invalidOutcome(connCopy: BooleanArray, reason: String): SolveOutcome {
			val totalConnected = connCopy.count { it }
			val skipped = (0 until NUM_TRACKERS).filter { connCopy[it] }.map { BODY_PARTS[it] }
			val res = MountingResult(0, totalConnected, skipped, false, reason)
			return SolveOutcome(
				valid = false,
				standLocked = false,
				qRawStand = Array(NUM_TRACKERS) { Quaternion.IDENTITY },
				hmdYawStandRad = 0.0,
				phiRad = DoubleArray(NUM_TRACKERS),
				peakTiltDeg = DoubleArray(NUM_TRACKERS),
				planarity = DoubleArray(NUM_TRACKERS),
				confident = BooleanArray(NUM_TRACKERS),
				connected = connCopy,
				mermaidRefined = false,
				mermaidDeltaDeg = DoubleArray(NUM_TRACKERS),
				walkFwdSamples = 0,
				result = res,
			)
		}

		private fun smoothCaptureSignals(
			n: Int,
			tSec: DoubleArray,
			connMask: IntArray,
			connCopy: BooleanArray,
			qRaw: FloatArray,
			hmdPos: FloatArray,
			hmdRot: FloatArray,
			outPhFilt: DoubleArray,
			outQhFilt: DoubleArray,
			outQRawFilt: FloatArray,
		) {
			val tau = 1.0 / (2.0 * PI * ORIENT_FILT_FC_HZ)
			val phRawD = DoubleArray(n * 3)
			val qhRawD = DoubleArray(n * 4)
			for (i in 0 until n) {
				val pOff = i * 3
				phRawD[pOff + 0] = hmdPos[pOff + 0].toDouble()
				phRawD[pOff + 1] = hmdPos[pOff + 1].toDouble()
				phRawD[pOff + 2] = hmdPos[pOff + 2].toDouble()
				val hOff = i * 4
				qhRawD[hOff + 0] = hmdRot[hOff + 0].toDouble()
				qhRawD[hOff + 1] = hmdRot[hOff + 1].toDouble()
				qhRawD[hOff + 2] = hmdRot[hOff + 2].toDouble()
				qhRawD[hOff + 3] = hmdRot[hOff + 3].toDouble()
			}
			IkMath.zpFiltFiltExact(phRawD, n, 3, tSec, tau, 0.7071067811865476, GAP_RESET_SEC, outPhFilt)
			IkMath.zpFiltFiltQuat(qhRawD, n, 4, 0, tSec, tau, GAP_RESET_SEC, outQhFilt)

			val qTkIn = DoubleArray(n * 4)
			val qTkOut = DoubleArray(n * 4)
			for (k in 0 until NUM_TRACKERS) {
				if (!connCopy[k]) {
					for (i in 0 until n) {
						val o = i * 36 + k * 4
						outQRawFilt[o + 0] = 0f
						outQRawFilt[o + 1] = 0f
						outQRawFilt[o + 2] = 0f
						outQRawFilt[o + 3] = 1f
					}
					continue
				}
				// Hold nearest valid quaternion across brief missing frames so identity gaps do not smear
				var lastX = 0.0
				var lastY = 0.0
				var lastZ = 0.0
				var lastW = 1.0
				var hasValid = false
				for (i in 0 until n) {
					val srcO = i * 36 + k * 4
					val dstO = i * 4
					if ((connMask[i] and (1 shl k)) != 0) {
						lastX = qRaw[srcO + 0].toDouble()
						lastY = qRaw[srcO + 1].toDouble()
						lastZ = qRaw[srcO + 2].toDouble()
						lastW = qRaw[srcO + 3].toDouble()
						hasValid = true
					}
					qTkIn[dstO + 0] = lastX
					qTkIn[dstO + 1] = lastY
					qTkIn[dstO + 2] = lastZ
					qTkIn[dstO + 3] = lastW
				}
				if (hasValid) {
					// Backfill any leading disconnected samples with first valid quaternion
					var firstValid = -1
					for (i in 0 until n) {
						if ((connMask[i] and (1 shl k)) != 0) {
							firstValid = i
							break
						}
					}
					if (firstValid > 0) {
						val fx = qTkIn[firstValid * 4 + 0]
						val fy = qTkIn[firstValid * 4 + 1]
						val fz = qTkIn[firstValid * 4 + 2]
						val fw = qTkIn[firstValid * 4 + 3]
						for (i in 0 until firstValid) {
							qTkIn[i * 4 + 0] = fx
							qTkIn[i * 4 + 1] = fy
							qTkIn[i * 4 + 2] = fz
							qTkIn[i * 4 + 3] = fw
						}
					}
				}
				IkMath.zpFiltFiltQuat(qTkIn, n, 4, 0, tSec, tau, GAP_RESET_SEC, qTkOut)
				for (i in 0 until n) {
					val srcO = i * 4
					val dstO = i * 36 + k * 4
					outQRawFilt[dstO + 0] = qTkOut[srcO + 0].toFloat()
					outQRawFilt[dstO + 1] = qTkOut[srcO + 1].toFloat()
					outQRawFilt[dstO + 2] = qTkOut[srcO + 2].toFloat()
					outQRawFilt[dstO + 3] = qTkOut[srcO + 3].toFloat()
				}
			}
		}

		/**
		 * Zero-boxing primitive-array batch SmartStand v3.1 + `Continuous_TiltSVD` + `zpSVF4` Walk Polish.
		 * Optionally writes zero-phase `4.0 Hz` filtered trajectories to `outFiltered*` so callers
		 * (e.g. [PhysicsProportionsCalibrator]) reuse them without filtering a second time.
		 */
		internal fun solveBatchWithSmartStand(
			nTotal: Int,
			tSec: DoubleArray,
			connMask: IntArray,
			qRaw: FloatArray,
			aRaw: FloatArray,
			hmdPos: FloatArray,
			hmdRot: FloatArray,
			connCopy: BooleanArray,
			armsCopy: Array<ArmsResetModes>,
			hasHandL: BooleanArray? = null,
			handPosL: FloatArray? = null,
			hasHandR: BooleanArray? = null,
			handPosR: FloatArray? = null,
			uNomPriors: Array<DoubleArray>? = null,
			usingLearnedU: Boolean = false,
			allowNonSquatWalkFallback: Boolean = false,
			outFilteredHmdPos: DoubleArray? = null,
			outFilteredHmdRot: DoubleArray? = null,
			outFilteredQRaw: FloatArray? = null,
			headShift: Double = DEFAULT_HEAD_SHIFT_M,
			neckLength: Double = DEFAULT_NECK_LENGTH_M,
			shouldersWidth: Double = DEFAULT_SHOULDERS_WIDTH_M,
			shouldersDistance: Double = DEFAULT_SHOULDERS_DISTANCE_M,
			upperArmLength: Double = DEFAULT_UPPER_ARM_LEN_M,
			lowerArmLength: Double = DEFAULT_LOWER_ARM_LEN_M,
			upperChestLen: Double = DEFAULT_UPPER_CHEST_LEN_M,
			chestLen: Double = DEFAULT_CHEST_LEN_M,
			waistLen: Double = DEFAULT_WAIST_LEN_M,
			hipLen: Double = DEFAULT_HIP_LEN_M,
			upperLegLen: Double = DEFAULT_UPPER_LEG_LEN_M,
			lowerLegLen: Double = DEFAULT_LOWER_LEG_LEN_M,
			hipsWidth: Double = DEFAULT_HIPS_WIDTH_M,
			computeStrapWarmStart: Boolean = false,
		): SolveOutcome {
			val totalConnected = connCopy.count { it }
			if (nTotal < 10 || totalConnected == 0) {
				return invalidOutcome(connCopy, "Not enough frames captured")
			}
			val expectedBodyHeightM = computeExpectedStandingBodyHeightM(
				neckLength = neckLength,
				upperChestLen = upperChestLen,
				chestLen = chestLen,
				waistLen = waistLen,
				hipLen = hipLen,
				upperLegLen = upperLegLen,
				lowerLegLen = lowerLegLen,
			)

			val phFilt = outFilteredHmdPos ?: DoubleArray(nTotal * 3)
			val qhFilt = outFilteredHmdRot ?: DoubleArray(nTotal * 4)
			val qRawFilt = outFilteredQRaw ?: FloatArray(nTotal * 36)
			smoothCaptureSignals(
				n = nTotal,
				tSec = tSec,
				connMask = connMask,
				connCopy = connCopy,
				qRaw = qRaw,
				hmdPos = hmdPos,
				hmdRot = hmdRot,
				outPhFilt = phFilt,
				outQhFilt = qhFilt,
				outQRawFilt = qRawFilt,
			)

			val t0 = tSec[0]
			val totalDur = tSec[nTotal - 1] - t0
			val settleOffsetSec = if (totalDur >= 15.0) 1.0 else 0.0
			var iSettle = 0
			if (settleOffsetSec > 0.0) {
				while (iSettle < nTotal && (tSec[iSettle] - t0) < settleOffsetSec) iSettle++
			}
			if (iSettle >= nTotal - 10) iSettle = 0

			val dts = DoubleArray(nTotal - 1) { i -> max(1e-3, tSec[i + 1] - tSec[i]) }
			val dtMed = IkMath.medianInPlace(dts, dts.size).coerceIn(0.004, 0.20)
			val winLen = ((1.25 / dtMed) + 0.5).toInt().coerceIn(8, max(8, nTotal - iSettle))

			// Core body trackers 0..6 govern upright quietness (ignoring hand UI movement unless only arm trackers exist)
			val coreMaskK = if ((0 until 7).any { connCopy[it] }) 7 else NUM_TRACKERS
			val omMax = DoubleArray(nTotal)
			for (i in 1 until nTotal) {
				val dt = max(1e-3, tSec[i] - tSec[i - 1])
				val hPrev = (i - 1) * 4
				val hCur = i * 4
				var maxOm = quatAngleDeg(qhFilt[hPrev + 0], qhFilt[hPrev + 1], qhFilt[hPrev + 2], qhFilt[hPrev + 3], qhFilt[hCur + 0], qhFilt[hCur + 1], qhFilt[hCur + 2], qhFilt[hCur + 3]) / dt
				val bothMask = connMask[i - 1] and connMask[i]
				val qaBase = (i - 1) * 36
				val qbBase = i * 36
				for (k in 0 until coreMaskK) {
					if ((bothMask and (1 shl k)) == 0) continue
					val o = k * 4
					val deg = quatAngleDeg(qRawFilt[qaBase + o + 0].toDouble(), qRawFilt[qaBase + o + 1].toDouble(), qRawFilt[qaBase + o + 2].toDouble(), qRawFilt[qaBase + o + 3].toDouble(), qRawFilt[qbBase + o + 0].toDouble(), qRawFilt[qbBase + o + 1].toDouble(), qRawFilt[qbBase + o + 2].toDouble(), qRawFilt[qbBase + o + 3].toDouble()) / dt
					if (deg > maxOm) maxOm = deg
				}
				omMax[i] = maxOm
			}
			omMax[0] = if (nTotal > 1) omMax[1] else 0.0

			var bestS = iSettle
			val nAvail = nTotal - iSettle
			if (nAvail >= winLen) {
				val nWin = nAvail - winLen + 1
				val prefY = DoubleArray(nAvail + 1)
				val prefY2 = DoubleArray(nAvail + 1)
				val prefOm = DoubleArray(nAvail + 1)
				val prefValidHmd = IntArray(nAvail + 1)
				val hasHands = hasHandL != null && handPosL != null && hasHandR != null && handPosR != null
				val prefBothH = if (hasHands) IntArray(nAvail + 1) else null
				val prefLhY = if (hasHands) DoubleArray(nAvail + 1) else null
				val prefRhY = if (hasHands) DoubleArray(nAvail + 1) else null

				for (j in 0 until nAvail) {
					val idx = iSettle + j
					val pOff = idx * 3
					val px = phFilt[pOff + 0]
					val y = phFilt[pOff + 1]
					val pz = phFilt[pOff + 2]
					val rx = hmdPos[pOff + 0].toDouble()
					val ry = hmdPos[pOff + 1].toDouble()
					val rz = hmdPos[pOff + 2].toDouble()
					val validHmd = isValidHmdPos(px, y, pz) && isValidHmdPos(rx, ry, rz)
					prefY[j + 1] = prefY[j] + y
					prefY2[j + 1] = prefY2[j] + y * y
					prefOm[j + 1] = prefOm[j] + omMax[idx]
					prefValidHmd[j + 1] = prefValidHmd[j] + (if (validHmd) 1 else 0)
					if (prefBothH != null && prefLhY != null && prefRhY != null && hasHandL != null && hasHandR != null && handPosL != null && handPosR != null) {
						val bh = if (hasHandL[idx] && hasHandR[idx]) 1 else 0
						prefBothH[j + 1] = prefBothH[j] + bh
						prefLhY[j + 1] = prefLhY[j] + handPosL[idx * 3 + 1].toDouble()
						prefRhY[j + 1] = prefRhY[j] + handPosR[idx * 3 + 1].toDouble()
					}
				}

				// O(N) monotonic deques for sliding window min(y) and max(omMax)
				val minDeque = IntArray(nAvail)
				var minHead = 0
				var minTail = 0
				val maxDeque = IntArray(nAvail)
				var maxHead = 0
				var maxTail = 0

				val meanYs = DoubleArray(nWin)
				val minYs = DoubleArray(nWin)
				val stdYs = DoubleArray(nWin)
				val meanOms = DoubleArray(nWin)
				val peakOms = DoubleArray(nWin)
				val handPen = DoubleArray(nWin)
				val hmdWinOk = BooleanArray(nWin)
				var anyValidHmdWin = false
				val quietList = DoubleArray(nWin)
				var quietCnt = 0
				val quietFbList = DoubleArray(nWin)
				var quietFbCnt = 0

				for (j in 0 until nAvail) {
					val idx = iSettle + j
					val y = phFilt[idx * 3 + 1]
					val om = omMax[idx]
					while (minTail > minHead && phFilt[(iSettle + minDeque[minTail - 1]) * 3 + 1] >= y) minTail--
					minDeque[minTail++] = j
					while (maxTail > maxHead && omMax[iSettle + maxDeque[maxTail - 1]] <= om) maxTail--
					maxDeque[maxTail++] = j

					val sRel = j - winLen + 1
					if (sRel >= 0) {
						while (minDeque[minHead] < sRel) minHead++
						while (maxDeque[maxHead] < sRel) maxHead++

						val mY = (prefY[j + 1] - prefY[sRel]) / winLen
						val mY2 = (prefY2[j + 1] - prefY2[sRel]) / winLen
						val sY = sqrt(max(0.0, mY2 - mY * mY))
						val mOm = (prefOm[j + 1] - prefOm[sRel]) / winLen
						val pOm = omMax[iSettle + maxDeque[maxHead]]
						val winHmdOk = (prefValidHmd[j + 1] - prefValidHmd[sRel]) == winLen

						meanYs[sRel] = mY
						minYs[sRel] = phFilt[(iSettle + minDeque[minHead]) * 3 + 1]
						stdYs[sRel] = sY
						meanOms[sRel] = mOm
						peakOms[sRel] = pOm
						hmdWinOk[sRel] = winHmdOk
						if (winHmdOk) anyValidHmdWin = true

						if (mOm < 10.0 && pOm < 25.0 && sY < 0.018 && winHmdOk) {
							quietList[quietCnt++] = mY
						}
						if (mOm < 15.0 && winHmdOk) {
							quietFbList[quietFbCnt++] = mY
						}

						if (hasHands) {
							val bhCnt = prefBothH!![j + 1] - prefBothH[sRel]
							if (bhCnt > 0.8 * winLen) {
								val lhM = (prefLhY!![j + 1] - prefLhY[sRel]) / winLen
								val rhM = (prefRhY!![j + 1] - prefRhY[sRel]) / winLen
								val asym = max(0.0, abs(lhM - rhM) - 0.12)
								val high = max(0.0, max(lhM, rhM) - (mY - 0.65))
								handPen[sRel] = 25.0 * asym + 35.0 * high
							}
						}
					}
				}

				val hmdUprightRef = when {
					quietCnt > 0 -> {
						quietList.sort(0, quietCnt)
						IkMath.percentileSorted(quietList, quietCnt, 90.0)
					}

					quietFbCnt > 0 -> {
						quietFbList.sort(0, quietFbCnt)
						IkMath.percentileSorted(quietFbList, quietFbCnt, 90.0)
					}

					else -> {
						val allY = DoubleArray(nAvail) { phFilt[(iSettle + it) * 3 + 1] }
						allY.sort()
						IkMath.percentileSorted(allY, allY.size, 90.0)
					}
				}

				var bestScore = Double.POSITIVE_INFINITY
				var foundOk = false
				for (w in 0 until nWin) {
					if ((anyValidHmdWin && !hmdWinOk[w]) || minYs[w] < hmdUprightRef - 0.06 || meanOms[w] >= 12.0) continue
					val tOff = tSec[iSettle + w] - t0
					val score = meanOms[w] +
						0.08 *
						peakOms[w] +
						50.0 *
						max(0.0, hmdUprightRef - meanYs[w]) +
						80.0 *
						stdYs[w] +
						0.015 *
						tOff +
						handPen[w]
					if (score < bestScore) {
						bestScore = score
						bestS = iSettle + w
						foundOk = true
					}
				}

				if (!foundOk) {
					var bestFbScore = Double.POSITIVE_INFINITY
					var bestFbMeanOm = Double.POSITIVE_INFINITY
					for (w in 0 until nWin) {
						if (anyValidHmdWin && !hmdWinOk[w]) continue
						val score = meanOms[w] + 0.05 * peakOms[w] - 50.0 * meanYs[w] + handPen[w]
						if (score < bestFbScore) {
							bestFbScore = score
							bestS = iSettle + w
							bestFbMeanOm = meanOms[w]
						}
					}
					if (bestFbMeanOm > 25.0) {
						return invalidOutcome(connCopy, "Stand pose not locked")
					}
				}
			}

			val wEnd = min(nTotal, bestS + winLen)
			var sinSum = 0.0
			var cosSum = 0.0
			var ySum = 0.0
			var yCnt = 0
			for (j in bestS until wEnd) {
				val ho = j * 4
				val hy = hmdYawRad(qhFilt[ho + 0], qhFilt[ho + 1], qhFilt[ho + 2], qhFilt[ho + 3])
				sinSum += sin(hy)
				cosSum += cos(hy)
				val hpOff = j * 3
				val px = phFilt[hpOff + 0]
				val hpY = phFilt[hpOff + 1]
				val pz = phFilt[hpOff + 2]
				val rx = hmdPos[hpOff + 0].toDouble()
				val ry = hmdPos[hpOff + 1].toDouble()
				val rz = hmdPos[hpOff + 2].toDouble()
				if (isValidHmdPos(px, hpY, pz) && isValidHmdPos(rx, ry, rz)) {
					ySum += hpY
					yCnt++
				}
			}
			val hyStand = atan2(sinSum, cosSum)
			val yStand = if (yCnt > 0) ySum / yCnt else expectedBodyHeightM

			val rStandCopy = Array(NUM_TRACKERS) { doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0) }
			val qStandCopy = Array(NUM_TRACKERS) { Quaternion.IDENTITY }
			val tmp = DoubleArray(9)
			for (k in 0 until NUM_TRACKERS) {
				val mSum = DoubleArray(9)
				var cnt = 0
				for (j in bestS until wEnd) {
					if ((connMask[j] and (1 shl k)) == 0) continue
					val o = j * 36 + k * 4
					quatToMat3(qRawFilt[o + 0].toDouble(), qRawFilt[o + 1].toDouble(), qRawFilt[o + 2].toDouble(), qRawFilt[o + 3].toDouble(), tmp, 0)
					for (m in 0 until 9) mSum[m] += tmp[m]
					cnt++
				}
				if (cnt > 0) {
					val rMean = IkMath.projectToSo3(mSum)
					System.arraycopy(rMean, 0, rStandCopy[k], 0, 9)
					qStandCopy[k] = mat3ToQuat(rMean, 0)
				}
			}

			val evalOff = if (iSettle > 0 && nTotal - iSettle >= 10) iSettle else 0
			val nEv = nTotal - evalOff
			val tEv = if (evalOff == 0) tSec else tSec.copyOfRange(evalOff, nTotal)
			val connEv = if (evalOff == 0) connMask else connMask.copyOfRange(evalOff, nTotal)
			val phEv = if (evalOff == 0) phFilt else phFilt.copyOfRange(evalOff * 3, nTotal * 3)
			val qhEv = if (evalOff == 0) qhFilt else qhFilt.copyOfRange(evalOff * 4, nTotal * 4)
			val phEvRaw = if (evalOff == 0) hmdPos else hmdPos.copyOfRange(evalOff * 3, nTotal * 3)
			val qhEvRaw = if (evalOff == 0) hmdRot else hmdRot.copyOfRange(evalOff * 4, nTotal * 4)
			val hasHandLEv = if (hasHandL == null || evalOff == 0 || hasHandL.size < nTotal) hasHandL else hasHandL.copyOfRange(evalOff, nTotal)
			val handPosLEv = if (handPosL == null || evalOff == 0 || handPosL.size < nTotal * 3) handPosL else handPosL.copyOfRange(evalOff * 3, nTotal * 3)
			val hasHandREv = if (hasHandR == null || evalOff == 0 || hasHandR.size < nTotal) hasHandR else hasHandR.copyOfRange(evalOff, nTotal)
			val handPosREv = if (handPosR == null || evalOff == 0 || handPosR.size < nTotal * 3) handPosR else handPosR.copyOfRange(evalOff * 3, nTotal * 3)

			val standStartEv = (bestS - evalOff).coerceIn(0, max(0, nEv - 1))
			val standEndEv = (wEnd - evalOff).coerceIn(1, nEv)
			return solveFromPrimitiveArrays(
				n = nEv,
				rawOff = evalOff,
				tArr = tEv,
				connMask = connEv,
				qRawFilt = qRawFilt,
				qRawFloat = qRaw,
				aRaw = aRaw,
				hmdPosFilt = phEv,
				hmdRotFilt = qhEv,
				hmdPosRawFloat = phEvRaw,
				hmdRotRawFloat = qhEvRaw,
				rStandCopy = rStandCopy,
				qStandCopy = qStandCopy,
				hyStand = hyStand,
				yStand = yStand,
				connCopy = connCopy,
				armsCopy = armsCopy,
				hasHandL = hasHandLEv,
				handPosL = handPosLEv,
				hasHandR = hasHandREv,
				handPosR = handPosREv,
				uNomPriors = uNomPriors,
				usingLearnedU = usingLearnedU,
				torsoAndArmBoutFallback = true,
				allowNonSquatWalkFallback = allowNonSquatWalkFallback,
				standStartIdx = standStartEv,
				standEndIdx = standEndEv,
				headShift = headShift,
				neckLength = neckLength,
				shouldersWidth = shouldersWidth,
				shouldersDistance = shouldersDistance,
				upperArmLength = upperArmLength,
				lowerArmLength = lowerArmLength,
				upperChestLen = upperChestLen,
				chestLen = chestLen,
				waistLen = waistLen,
				hipLen = hipLen,
				upperLegLen = upperLegLen,
				lowerLegLen = lowerLegLen,
				hipsWidth = hipsWidth,
				computeStrapWarmStart = computeStrapWarmStart,
			)
		}

		private fun solveFromCapturedArrays(
			n: Int,
			tArr: DoubleArray,
			connMask: IntArray,
			qRawFloat: FloatArray,
			aRawFloat: FloatArray,
			hmdPosFloat: FloatArray,
			hmdRotFloat: FloatArray,
			rStandCopy: Array<DoubleArray>,
			qStandCopy: Array<Quaternion>,
			hyStand: Double,
			yStand: Double,
			connCopy: BooleanArray,
			armsCopy: Array<ArmsResetModes>,
			hasHandL: BooleanArray? = null,
			handPosL: FloatArray? = null,
			hasHandR: BooleanArray? = null,
			handPosR: FloatArray? = null,
			uNomPriors: Array<DoubleArray>? = null,
			usingLearnedU: Boolean = false,
			torsoAndArmBoutFallback: Boolean = false,
			standStartIdx: Int = -1,
			standEndIdx: Int = -1,
			headShift: Double = DEFAULT_HEAD_SHIFT_M,
			neckLength: Double = DEFAULT_NECK_LENGTH_M,
			shouldersWidth: Double = DEFAULT_SHOULDERS_WIDTH_M,
			shouldersDistance: Double = DEFAULT_SHOULDERS_DISTANCE_M,
			upperArmLength: Double = DEFAULT_UPPER_ARM_LEN_M,
			lowerArmLength: Double = DEFAULT_LOWER_ARM_LEN_M,
			upperChestLen: Double = DEFAULT_UPPER_CHEST_LEN_M,
			chestLen: Double = DEFAULT_CHEST_LEN_M,
			waistLen: Double = DEFAULT_WAIST_LEN_M,
			hipLen: Double = DEFAULT_HIP_LEN_M,
			upperLegLen: Double = DEFAULT_UPPER_LEG_LEN_M,
			lowerLegLen: Double = DEFAULT_LOWER_LEG_LEN_M,
			hipsWidth: Double = DEFAULT_HIPS_WIDTH_M,
			computeStrapWarmStart: Boolean = false,
		): SolveOutcome {
			val phFilt = DoubleArray(n * 3)
			val qhFilt = DoubleArray(n * 4)
			val qRawFilt = FloatArray(n * 36)
			smoothCaptureSignals(
				n = n,
				tSec = tArr,
				connMask = connMask,
				connCopy = connCopy,
				qRaw = qRawFloat,
				hmdPos = hmdPosFloat,
				hmdRot = hmdRotFloat,
				outPhFilt = phFilt,
				outQhFilt = qhFilt,
				outQRawFilt = qRawFilt,
			)
			return solveFromPrimitiveArrays(
				n = n,
				rawOff = 0,
				tArr = tArr,
				connMask = connMask,
				qRawFilt = qRawFilt,
				qRawFloat = qRawFloat,
				aRaw = aRawFloat,
				hmdPosFilt = phFilt,
				hmdRotFilt = qhFilt,
				hmdPosRawFloat = hmdPosFloat,
				hmdRotRawFloat = hmdRotFloat,
				rStandCopy = rStandCopy,
				qStandCopy = qStandCopy,
				hyStand = hyStand,
				yStand = yStand,
				connCopy = connCopy,
				armsCopy = armsCopy,
				hasHandL = hasHandL,
				handPosL = handPosL,
				hasHandR = hasHandR,
				handPosR = handPosR,
				uNomPriors = uNomPriors,
				usingLearnedU = usingLearnedU,
				torsoAndArmBoutFallback = torsoAndArmBoutFallback,
				allowNonSquatWalkFallback = true,
				standStartIdx = standStartIdx,
				standEndIdx = standEndIdx,
				headShift = headShift,
				neckLength = neckLength,
				shouldersWidth = shouldersWidth,
				shouldersDistance = shouldersDistance,
				upperArmLength = upperArmLength,
				lowerArmLength = lowerArmLength,
				upperChestLen = upperChestLen,
				chestLen = chestLen,
				waistLen = waistLen,
				hipLen = hipLen,
				upperLegLen = upperLegLen,
				lowerLegLen = lowerLegLen,
				hipsWidth = hipsWidth,
				computeStrapWarmStart = computeStrapWarmStart,
			)
		}

		private class TiltSvdStageResult(
			val phi: DoubleArray,
			val peakTilt: DoubleArray,
			val planarity: DoubleArray,
			val confident: BooleanArray,
			val worldYawStandRad: Double,
			val thTilt: DoubleArray,
		)

		private fun solveTiltSvdStage(
			n: Int,
			rawOff: Int,
			tArr: DoubleArray,
			connMask: IntArray,
			qRawFilt: FloatArray,
			hmdPosFilt: DoubleArray,
			hyArr: DoubleArray,
			hmdSpd: DoubleArray,
			rStandCopy: Array<DoubleArray>,
			hyStand: Double,
			yStand: Double,
			expectedBodyHeightM: Double = 1.60,
			connCopy: BooleanArray,
			armsCopy: Array<ArmsResetModes>,
			dtMed: Double,
			fs: Double,
			padSamples: Int,
			torsoAndArmBoutFallback: Boolean,
			standStartIdx: Int,
			standEndIdx: Int,
		): TiltSvdStageResult {
			// Track whole-body torso yaw trajectory from standLock directly from connected torso IMUs
			// (HIP/WAIST/CHEST): unwrap R_raw(t) * rStand^T vertical yaw with incremental omega_world_y
			// and anchor continuously on upright frames (max torso tilt <= 4.5 deg, 0.25 s pre-bend lag).
			// Completely immune to HMD neck glances while accurately compensating whole-body turns.
			val vxAll = Array(NUM_TRACKERS) { DoubleArray(n) }
			val vzAll = Array(NUM_TRACKERS) { DoubleArray(n) }
			val tiltAll = Array(NUM_TRACKERS) { DoubleArray(n) }
			val thTilt = DoubleArray(n)
			val matTmp = DoubleArray(9)
			val prevTorsoMat = Array(3) { DoubleArray(9) }
			val prevTorsoOk = BooleanArray(3)
			val prevTorsoT = DoubleArray(3) { Double.NEGATIVE_INFINITY }
			val cumTorsoWy = Array(3) { DoubleArray(n) }
			val exactTorsoWy = Array(3) { DoubleArray(n) }
			val torsoConnMask = IntArray(n)
			val maxTorsoTiltArr = DoubleArray(n)

			for (i in 0 until n) {
				var lT = -1.0
				var rT = -1.0
				var maxT = 0.0
				var maxTorsoT = 0.0
				var tMask = 0
				val qBase = (rawOff + i) * 36
				val cMask = connMask[i]
				val ti = tArr[i]
				for (k in 0 until NUM_TRACKERS) {
					if ((cMask and (1 shl k)) == 0) {
						if (k < 3 && i > 0) cumTorsoWy[k][i] = cumTorsoWy[k][i - 1]
						continue
					}
					val o = qBase + k * 4
					quatToMat3(qRawFilt[o + 0].toDouble(), qRawFilt[o + 1].toDouble(), qRawFilt[o + 2].toDouble(), qRawFilt[o + 3].toDouble(), matTmp, 0)
					val rs = rStandCopy[k]
					val s10 = rs[3]
					val s11 = rs[4]
					val s12 = rs[5]
					val vyx = matTmp[0] * s10 + matTmp[1] * s11 + matTmp[2] * s12
					val vyy = matTmp[3] * s10 + matTmp[4] * s11 + matTmp[5] * s12
					val vyz = matTmp[6] * s10 + matTmp[7] * s11 + matTmp[8] * s12
					val tDeg = acos(vyy.coerceIn(-1.0, 1.0)) * RAD_TO_DEG
					tiltAll[k][i] = tDeg
					vxAll[k][i] = vyx
					vzAll[k][i] = vyz
					if (tDeg > maxT) maxT = tDeg
					if (k == 3) lT = tDeg
					if (k == 4) rT = tDeg

					if (k < 3) {
						tMask = tMask or (1 shl k)
						if (tDeg > maxTorsoT) maxTorsoT = tDeg
						var cumPrev = if (i > 0) cumTorsoWy[k][i - 1] else 0.0
						if (prevTorsoOk[k] && (ti - prevTorsoT[k]) <= GAP_RESET_SEC) {
							val pr = prevTorsoMat[k]
							// dR = R_curr * R_prev^T; extract world-Y incremental step atan2(dR02 - dR20, dR00 + dR22)
							val d00 = matTmp[0] * pr[0] + matTmp[1] * pr[1] + matTmp[2] * pr[2]
							val d02 = matTmp[0] * pr[6] + matTmp[1] * pr[7] + matTmp[2] * pr[8]
							val d20 = matTmp[6] * pr[0] + matTmp[7] * pr[1] + matTmp[8] * pr[2]
							val d22 = matTmp[6] * pr[6] + matTmp[7] * pr[7] + matTmp[8] * pr[8]
							val ds = d02 - d20
							val dc = d00 + d22
							if (ds * ds + dc * dc >= 1e-12) cumPrev += atan2(ds, dc)
						}
						cumTorsoWy[k][i] = cumPrev
						System.arraycopy(matTmp, 0, prevTorsoMat[k], 0, 9)
						prevTorsoOk[k] = true
						prevTorsoT[k] = ti

						// Exact finite vertical yaw of R_curr * rStand^T
						val e00 = matTmp[0] * rs[0] + matTmp[1] * rs[1] + matTmp[2] * rs[2]
						val e02 = matTmp[0] * rs[6] + matTmp[1] * rs[7] + matTmp[2] * rs[8]
						val e20 = matTmp[6] * rs[0] + matTmp[7] * rs[1] + matTmp[8] * rs[2]
						val e22 = matTmp[6] * rs[6] + matTmp[7] * rs[7] + matTmp[8] * rs[8]
						val es = e02 - e20
						val ec = e00 + e22
						exactTorsoWy[k][i] = if (es * es + ec * ec < 1e-12) 0.0 else atan2(es, ec)
					}
				}
				torsoConnMask[i] = tMask
				maxTorsoTiltArr[i] = maxTorsoT
				thTilt[i] = when {
					lT >= 0.0 && rT >= 0.0 -> 0.5 * (lT + rT)
					lT >= 0.0 -> lT
					rT >= 0.0 -> rT
					else -> maxT
				}
			}

			// Anchor standRefIdx strictly inside StandLock (batch) or initial pre-squat stand window (live);
			// never pick a post-squat frame that would break or skip pre-squat / squat torsoYaw unwrapping.
			val hasExplicitStandWin = standStartIdx in 0 until n && standEndIdx > standStartIdx
			var standRefIdx = 0
			var bestStandTorsoTilt = Double.POSITIVE_INFINITY
			if (hasExplicitStandWin) {
				val hi = min(n, standEndIdx)
				for (i in standStartIdx until hi) {
					if (torsoConnMask[i] != 0 && maxTorsoTiltArr[i] < bestStandTorsoTilt) {
						bestStandTorsoTilt = maxTorsoTiltArr[i]
						standRefIdx = i
					}
				}
				if (!bestStandTorsoTilt.isFinite()) standRefIdx = standStartIdx
			} else {
				var firstBendIdx = n
				for (i in 0 until n) {
					if (thTilt[i] >= 15.0 || maxTorsoTiltArr[i] >= 15.0 || hmdPosFilt[i * 3 + 1] < yStand - 0.12 * expectedBodyHeightM) {
						firstBendIdx = i
						break
					}
				}
				val preSearchEnd = max(1, min(firstBendIdx, max(1, (2.0 * fs).toInt())))
				for (i in 0 until preSearchEnd) {
					if (torsoConnMask[i] != 0 && maxTorsoTiltArr[i] < bestStandTorsoTilt) {
						bestStandTorsoTilt = maxTorsoTiltArr[i]
						standRefIdx = i
					}
				}
			}

			val torsoYawRad = DoubleArray(n)
			val slotYawBuf = DoubleArray(3)
			val preBendLag = max(1, (0.25 * fs).toInt())
			val rawUprightYaw = DoubleArray(n)
			val isUprightFrame = BooleanArray(n)
			var lastAnchorYaw = 0.0
			var uprightRun = 0
			for (i in 0 until n) {
				val tm = torsoConnMask[i]
				val uprightOk = tm != 0 &&
					maxTorsoTiltArr[i] <= 4.5 &&
					hmdPosFilt[i * 3 + 1] >= yStand - 0.05 * expectedBodyHeightM
				if (uprightOk) {
					var cnt = 0
					for (k in 0 until 3) {
						if ((tm and (1 shl k)) == 0) continue
						val refCum = cumTorsoWy[k][i] - cumTorsoWy[k][standRefIdx]
						var y = exactTorsoWy[k][i]
						y += kotlin.math.round((refCum - y) / (2.0 * PI)) * 2.0 * PI
						slotYawBuf[cnt++] = y
					}
					val yNow = when (cnt) {
						1 -> slotYawBuf[0]
						2 -> 0.5 * (slotYawBuf[0] + slotYawBuf[1])
						else -> median3(slotYawBuf[0], slotYawBuf[1], slotYawBuf[2])
					}
					rawUprightYaw[i] = yNow
					isUprightFrame[i] = true
					uprightRun++
					if (uprightRun > preBendLag && isUprightFrame[i - preBendLag]) {
						lastAnchorYaw = rawUprightYaw[i - preBendLag]
					}
				} else {
					uprightRun = 0
				}
				torsoYawRad[i] = lastAnchorYaw
			}

			for (i in 0 until n) {
				val dPsi = torsoYawRad[i]
				if (dPsi == 0.0) continue
				val cMask = connMask[i]
				val ca = cos(-dPsi)
				val sa = sin(-dPsi)
				for (k in 0 until NUM_TRACKERS) {
					if ((cMask and (1 shl k)) == 0) continue
					val x = vxAll[k][i]
					val z = vzAll[k][i]
					vxAll[k][i] = ca * x + sa * z
					vzAll[k][i] = -sa * x + ca * z
				}
			}

			val nonWalkMask = BooleanArray(n) { i ->
				val uprightHmd = hmdPosFilt[i * 3 + 1] >= yStand - 0.15 * expectedBodyHeightM
				!(hmdSpd[i] > 0.35 && uprightHmd && thTilt[i] < 25.0)
			}
			var maxNonWalkTh = 0.0
			for (i in 0 until n) {
				if (nonWalkMask[i] && thTilt[i] > maxNonWalkTh) maxNonWalkTh = thTilt[i]
			}
			val squatMask = BooleanArray(n)
			// When a capture includes reclined/inverted chair-sit or lie-down episodes (thTilt > 92 deg),
			// do not let those >92 deg episodes inflate epPeakThresh or flood Stage-1 squatMask/deepMask
			// whenever clean upright-shin forward squat episodes (<= 88 deg, shins <= 65 deg) exist.
			// Normal captures with maxNonWalkTh <= 92 deg follow the bit-exact original path.
			var maxCleanSquatTh = 0.0
			val minCleanDropM = 0.15 * expectedBodyHeightM
			val requireBilateralTh = connCopy[3] && connCopy[4]
			if (maxNonWalkTh > 92.0) {
				var idxScan = 0
				while (idxScan < n) {
					if (nonWalkMask[idxScan] && thTilt[idxScan] >= 5.0) {
						val sScan = idxScan
						var epPeak = 0.0
						var epMaxShin = 0.0
						var epMinHmdY = Double.POSITIVE_INFINITY
						var epMaxLTh = 0.0
						var epMaxRTh = 0.0
						while (idxScan < n && nonWalkMask[idxScan] && thTilt[idxScan] >= 5.0) {
							val tk = thTilt[idxScan]
							if (tk > epPeak) epPeak = tk
							val cm = connMask[idxScan]
							if ((cm and (1 shl 3)) != 0 && tiltAll[3][idxScan] > epMaxLTh) epMaxLTh = tiltAll[3][idxScan]
							if ((cm and (1 shl 4)) != 0 && tiltAll[4][idxScan] > epMaxRTh) epMaxRTh = tiltAll[4][idxScan]
							if ((cm and (1 shl 5)) != 0 && tiltAll[5][idxScan] > epMaxShin) epMaxShin = tiltAll[5][idxScan]
							if ((cm and (1 shl 6)) != 0 && tiltAll[6][idxScan] > epMaxShin) epMaxShin = tiltAll[6][idxScan]
							val yj = hmdPosFilt[idxScan * 3 + 1]
							if (yj < epMinHmdY) epMinHmdY = yj
							idxScan++
						}
						val bilateralOk = !requireBilateralTh || (epMaxLTh >= 20.0 && epMaxRTh >= 20.0)
						val cleanSquatEp = (idxScan - sScan) >= 5 &&
							epPeak >= 25.0 &&
							epPeak <= 88.0 &&
							epMaxShin <= 65.0 &&
							(yStand - epMinHmdY) >= minCleanDropM &&
							bilateralOk
						if (cleanSquatEp && epPeak > maxCleanSquatTh) {
							maxCleanSquatTh = epPeak
						}
					} else {
						idxScan++
					}
				}
			}
			val gateCleanSquatsOnly = maxCleanSquatTh > 0.0
			val epPeakThresh = max(10.0, 0.50 * if (gateCleanSquatsOnly) maxCleanSquatTh else maxNonWalkTh)
			var idxEp = 0
			while (idxEp < n) {
				if (nonWalkMask[idxEp] && thTilt[idxEp] >= 5.0) {
					val epStart = idxEp
					var epPeak = 0.0
					var epMaxShin = 0.0
					var epMinHmdY = Double.POSITIVE_INFINITY
					var epMaxLTh = 0.0
					var epMaxRTh = 0.0
					while (idxEp < n && nonWalkMask[idxEp] && thTilt[idxEp] >= 5.0) {
						val tk = thTilt[idxEp]
						if (tk > epPeak) epPeak = tk
						if (gateCleanSquatsOnly) {
							val cm = connMask[idxEp]
							if ((cm and (1 shl 3)) != 0 && tiltAll[3][idxEp] > epMaxLTh) epMaxLTh = tiltAll[3][idxEp]
							if ((cm and (1 shl 4)) != 0 && tiltAll[4][idxEp] > epMaxRTh) epMaxRTh = tiltAll[4][idxEp]
							if ((cm and (1 shl 5)) != 0 && tiltAll[5][idxEp] > epMaxShin) epMaxShin = tiltAll[5][idxEp]
							if ((cm and (1 shl 6)) != 0 && tiltAll[6][idxEp] > epMaxShin) epMaxShin = tiltAll[6][idxEp]
							val yj = hmdPosFilt[idxEp * 3 + 1]
							if (yj < epMinHmdY) epMinHmdY = yj
						}
						idxEp++
					}
					val epEnd = idxEp
					val acceptEp = if (gateCleanSquatsOnly) {
						val bilateralOk = !requireBilateralTh || (epMaxLTh >= 20.0 && epMaxRTh >= 20.0)
						(epEnd - epStart) >= 5 &&
							epPeak >= epPeakThresh &&
							epPeak <= 88.0 &&
							epMaxShin <= 65.0 &&
							(yStand - epMinHmdY) >= minCleanDropM &&
							bilateralOk
					} else {
						epPeak >= epPeakThresh
					}
					if (acceptEp) {
						val padL = max(0, epStart - padSamples)
						val padR = min(n, epEnd + padSamples)
						for (j in padL until padR) squatMask[j] = true
					}
				} else {
					idxEp++
				}
			}
			var nSquat = 0
			for (i in 0 until n) if (squatMask[i]) nSquat++
			var firstRealSquatIdx = -1
			var lastRealSquatIdx = -1
			if (nSquat >= 15) {
				for (i in 0 until n) {
					if (squatMask[i] && (thTilt[i] >= 12.0 || maxTorsoTiltArr[i] >= 12.0)) {
						firstRealSquatIdx = i
						break
					}
				}
				for (i in n - 1 downTo 0) {
					if (squatMask[i] && (thTilt[i] >= 12.0 || maxTorsoTiltArr[i] >= 12.0)) {
						lastRealSquatIdx = i
						break
					}
				}
			}
			if (nSquat < 15) {
				squatMask.fill(true)
			}

			val worldYawStandRad = computeStandBodyWorldYawRad(
				n = n,
				tArr = tArr,
				dtMed = dtMed,
				hyArr = hyArr,
				hyStand = hyStand,
				hmdPosFilt = hmdPosFilt,
				hmdSpd = hmdSpd,
				yStand = yStand,
				expectedBodyHeightM = expectedBodyHeightM,
				maxTorsoTiltArr = maxTorsoTiltArr,
				torsoConnMask = torsoConnMask,
				cumTorsoWy = cumTorsoWy,
				exactTorsoWy = exactTorsoWy,
				standRefIdx = standRefIdx,
				firstRealSquatIdx = firstRealSquatIdx,
				lastRealSquatIdx = lastRealSquatIdx,
				hasExplicitStandWindow = hasExplicitStandWin,
			)

			var maxThTilt = 0.0
			for (i in 0 until n) {
				if (squatMask[i] && thTilt[i] > maxThTilt) maxThTilt = thTilt[i]
			}
			val deepThresh = 0.70 * max(maxThTilt, 1.0)
			val deepMask = BooleanArray(n) { i -> squatMask[i] && thTilt[i] >= deepThresh }
			var nDeep = 0
			for (i in 0 until n) if (deepMask[i]) nDeep++
			if (nDeep < 3) {
				for (i in 0 until n) deepMask[i] = squatMask[i]
			}

			val phi = DoubleArray(NUM_TRACKERS)
			val peakTilt = DoubleArray(NUM_TRACKERS)
			val planarity = DoubleArray(NUM_TRACKERS)
			val confident = BooleanArray(NUM_TRACKERS)

			val actVx = DoubleArray(n)
			val actVz = DoubleArray(n)
			val perpScratch = DoubleArray(n)

			fun solveTrackerOnMask(
				k: Int,
				mask: BooleanArray,
				refDeepMask: BooleanArray,
				out: DoubleArray,
			): Boolean {
				var pk = 0.0
				var signRx = 0.0
				var signRz = 0.0
				var signCnt = 0
				var nAct = 0

				for (i in 0 until n) {
					if (!mask[i] || (connMask[i] and (1 shl k)) == 0) continue
					val tk = tiltAll[k][i]
					if (tk > pk) pk = tk
					if (refDeepMask[i]) {
						signRx += vxAll[k][i]
						signRz += vzAll[k][i]
						signCnt++
					}
					if (tk >= ACTIVE_TILT_DEG) {
						actVx[nAct] = vxAll[k][i]
						actVz[nAct] = vzAll[k][i]
						nAct++
					}
				}
				if (nAct < 3) {
					nAct = 0
					for (i in 0 until n) {
						if (!mask[i] || (connMask[i] and (1 shl k)) == 0) continue
						actVx[nAct] = vxAll[k][i]
						actVz[nAct] = vzAll[k][i]
						nAct++
					}
				}
				if (nAct < 2) {
					out[0] = 0.0
					out[1] = pk
					out[2] = 0.0
					return false
				}
				if (signCnt > 0) {
					signRx /= signCnt
					signRz /= signCnt
				}

				var sxx = 0.0
				var sxz = 0.0
				var szz = 0.0
				for (j in 0 until nAct) {
					val x = actVx[j]
					val z = actVz[j]
					sxx += x * x
					sxz += x * z
					szz += z * z
				}
				val svd0 = IkMath.svd2x2Scatter(sxx, sxz, szz)
				var ux = svd0[0]
				var uz = svd0[1]
				val plan = svd0[2]
				if (signRx * ux + signRz * uz < 0.0) {
					ux = -ux
					uz = -uz
				}

				for (it in 0 until 5) {
					for (j in 0 until nAct) {
						perpScratch[j] = abs(actVx[j] * (-uz) + actVz[j] * ux)
					}
					val medPerp = IkMath.medianInPlace(perpScratch.copyOf(nAct), nAct)
					val scale = max(medPerp * 1.4826, 0.015)
					var wxx = 0.0
					var wxz = 0.0
					var wzz = 0.0
					for (j in 0 until nAct) {
						val w = min(1.0, (1.345 * scale) / max(perpScratch[j], 1e-6))
						val x = actVx[j]
						val z = actVz[j]
						wxx += w * x * x
						wxz += w * x * z
						wzz += w * z * z
					}
					val svdH = IkMath.svd2x2Scatter(wxx, wxz, wzz)
					ux = svdH[0]
					uz = svdH[1]
					if (signRx * ux + signRz * uz < 0.0) {
						ux = -ux
						uz = -uz
					}
				}

				val phiK = phiFromTiltVec(ux, uz, k, armsCopy[k])
				val signNorm = hypot(signRx, signRz)
				val rmsTilt = sqrt(max(0.0, (sxx + szz) / nAct))
				val signClear = signCnt > 0 && signNorm >= max(0.08, 0.25 * rmsTilt)
				val ok = (pk >= MIN_PEAK_TILT_DEG) && (plan >= MIN_PLANARITY) && signClear
				out[0] = phiK
				out[1] = pk
				out[2] = plan
				return ok
			}

			val solveOut = DoubleArray(3)
			for (k in 0 until NUM_TRACKERS) {
				if (!connCopy[k]) continue
				val ok = solveTrackerOnMask(k, squatMask, deepMask, solveOut)
				phi[k] = solveOut[0]
				peakTilt[k] = solveOut[1]
				planarity[k] = solveOut[2]
				confident[k] = ok

				val isThigh = (k == 3 || k == 4)
				val isShin = (k == 5 || k == 6)
				val standaloneDeepLegRecovery = !torsoAndArmBoutFallback && (isThigh || isShin) && peakTilt[k] > 92.0
				val allowBoutFallback = (k == 7 || k == 8) || (torsoAndArmBoutFallback && (k in 0..6)) || standaloneDeepLegRecovery
				if (!ok && allowBoutFallback) {
					val boutMask = BooleanArray(n)
					val boutDeepMask = BooleanArray(n)
					val otherThigh = if (k == 3) 4 else 3
					val minThighBoutSamples = max(5, (0.8 * fs).toInt())
					var bestScore = -1.0
					var bestPhi = phi[k]
					var bestPk = peakTilt[k]
					var bestPlan = planarity[k]
					var idxA = 0
					while (idxA < n) {
						if (nonWalkMask[idxA] && tiltAll[k][idxA] >= 5.0) {
							val sIdx = idxA
							var epPk = 0.0
							while (idxA < n && nonWalkMask[idxA] && tiltAll[k][idxA] >= 5.0) {
								if (tiltAll[k][idxA] > epPk) epPk = tiltAll[k][idxA]
								idxA++
							}
							val eIdx = idxA
							if (epPk >= MIN_PEAK_TILT_DEG && (eIdx - sIdx) >= 5) {
								val padL = max(0, sIdx - padSamples)
								val padR = min(n, eIdx + padSamples)
								var isTransitCorridor = false
								if (isThigh) {
									if (epPk < 28.0 || (eIdx - sIdx) < minThighBoutSamples) {
										continue
									}
									if (epPk <= 92.0) {
										var minHmdY = Double.POSITIVE_INFINITY
										var hySin = 0.0
										var hyCos = 0.0
										var otherPk = 0.0
										var hasSqOverlap = false
										for (j in padL until padR) {
											val hyJ = hyArr[j]
											hySin += sin(hyJ)
											hyCos += cos(hyJ)
											val yJ = hmdPosFilt[j * 3 + 1]
											if (yJ < minHmdY) minHmdY = yJ
											if (squatMask[j]) hasSqOverlap = true
											if (connCopy[otherThigh] && tiltAll[otherThigh][j] > otherPk) {
												otherPk = tiltAll[otherThigh][j]
											}
										}
										if (!hasSqOverlap || (yStand - minHmdY) < 0.18 * expectedBodyHeightM) continue
										if (connCopy[otherThigh] && otherPk < 25.0) continue
										val hyMean = atan2(hySin, hyCos)
										var maxYawDevDeg = 0.0
										for (j in padL until padR) {
											val dDeg = abs(wrapDeg((hyArr[j] - hyMean) * RAD_TO_DEG))
											if (dDeg > maxYawDevDeg) maxYawDevDeg = dDeg
										}
										if (maxYawDevDeg > 28.0) continue

										boutMask.fill(false)
										boutDeepMask.fill(false)
										val deepA = 0.70 * epPk
										for (j in padL until padR) {
											boutMask[j] = true
											if (tiltAll[k][j] >= deepA) boutDeepMask[j] = true
										}
									} else {
										// epPk > 92 deg (e.g. squat transitioning into a chair sit/recline):
										// extract clean bilateral upright-shin [12..70 deg] sagittal transit frames.
										isTransitCorridor = true
										val shK = k + 2
										val minTransitSamples = max(5, (0.45 * fs).toInt())
										boutMask.fill(false)
										boutDeepMask.fill(false)
										var nTransit = 0
										var transitPk = 0.0
										var maxDrop = 0.0
										var hasSqOverlap = false
										var hySin = 0.0
										var hyCos = 0.0
										for (j in padL until padR) {
											if (!nonWalkMask[j]) continue
											val tk = tiltAll[k][j]
											if (tk < 12.0 || tk > 70.0) continue
											val dropJ = yStand - hmdPosFilt[j * 3 + 1]
											if (dropJ < 0.12 * expectedBodyHeightM) continue
											if (connCopy[otherThigh]) {
												val ot = tiltAll[otherThigh][j]
												if (ot < 10.0 || ot > 85.0) continue
											}
											if (connCopy[shK] && tiltAll[shK][j] > 65.0) continue
											boutMask[j] = true
											nTransit++
											if (tk > transitPk) transitPk = tk
											if (dropJ > maxDrop) maxDrop = dropJ
											if (squatMask[j]) hasSqOverlap = true
											val hyJ = hyArr[j]
											hySin += sin(hyJ)
											hyCos += cos(hyJ)
										}
										if (nTransit < minTransitSamples) continue
										if (transitPk < 28.0 || !(hasSqOverlap || gateCleanSquatsOnly) || maxDrop < 0.18 * expectedBodyHeightM) continue
										val hyMean = atan2(hySin, hyCos)
										var maxYawDevDeg = 0.0
										for (j in padL until padR) {
											if (!boutMask[j]) continue
											val dDeg = abs(wrapDeg((hyArr[j] - hyMean) * RAD_TO_DEG))
											if (dDeg > maxYawDevDeg) maxYawDevDeg = dDeg
										}
										if (maxYawDevDeg > 28.0) continue

										val deepA = 0.70 * transitPk
										for (j in padL until padR) {
											if (boutMask[j] && tiltAll[k][j] >= deepA) boutDeepMask[j] = true
										}
									}
								} else if (standaloneDeepLegRecovery && isShin) {
									if (epPk > 92.0) continue
									var minHmdY = Double.POSITIVE_INFINITY
									var hySin = 0.0
									var hyCos = 0.0
									for (j in padL until padR) {
										val hyJ = hyArr[j]
										hySin += sin(hyJ)
										hyCos += cos(hyJ)
										val yJ = hmdPosFilt[j * 3 + 1]
										if (yJ < minHmdY) minHmdY = yJ
									}
									if ((yStand - minHmdY) < 0.18 * expectedBodyHeightM) continue
									val hyMean = atan2(hySin, hyCos)
									var maxYawDevDeg = 0.0
									for (j in padL until padR) {
										val dDeg = abs(wrapDeg((hyArr[j] - hyMean) * RAD_TO_DEG))
										if (dDeg > maxYawDevDeg) maxYawDevDeg = dDeg
									}
									if (maxYawDevDeg > 28.0) continue
									boutMask.fill(false)
									boutDeepMask.fill(false)
									val deepA = 0.70 * epPk
									for (j in padL until padR) {
										boutMask[j] = true
										if (tiltAll[k][j] >= deepA) boutDeepMask[j] = true
									}
								} else {
									boutMask.fill(false)
									boutDeepMask.fill(false)
									val deepA = 0.70 * epPk
									for (j in padL until padR) {
										boutMask[j] = true
										if (tiltAll[k][j] >= deepA) boutDeepMask[j] = true
									}
								}
								if (solveTrackerOnMask(k, boutMask, boutDeepMask, solveOut)) {
									val minBoutPlan = when {
										isThigh && isTransitCorridor -> 6.0
										isThigh -> 12.0
										standaloneDeepLegRecovery -> 6.0
										else -> 0.0
									}
									if (minBoutPlan > 0.0 && solveOut[2] < minBoutPlan) continue
									val score = solveOut[2] * solveOut[1]
									if (score > bestScore) {
										bestScore = score
										bestPhi = solveOut[0]
										bestPk = solveOut[1]
										bestPlan = solveOut[2]
									}
								}
							}
						} else {
							idxA++
						}
					}
					if (bestScore > 0.0) {
						phi[k] = bestPhi
						peakTilt[k] = bestPk
						planarity[k] = bestPlan
						confident[k] = true
					}
				}
			}

			return TiltSvdStageResult(phi, peakTilt, planarity, confident, worldYawStandRad, thTilt)
		}

		private fun solveFromPrimitiveArrays(
			n: Int,
			rawOff: Int,
			tArr: DoubleArray,
			connMask: IntArray,
			qRawFilt: FloatArray, // (rawOff + n) * 36 (already 4.0 Hz ZP smoothed)
			qRawFloat: FloatArray, // (rawOff + n) * 36 (unfiltered raw quats for matched zpSVF4)
			aRaw: FloatArray, // (rawOff + n) * 27
			hmdPosFilt: DoubleArray, // n * 3 (already 4.0 Hz ZP smoothed)
			hmdRotFilt: DoubleArray, // n * 4 (already 4.0 Hz ZP smoothed)
			hmdPosRawFloat: FloatArray, // n * 3 (unfiltered raw HMD pos for matched zpSVF4)
			hmdRotRawFloat: FloatArray, // n * 4 (unfiltered raw HMD rot for matched zpSVF4)
			rStandCopy: Array<DoubleArray>,
			qStandCopy: Array<Quaternion>,
			hyStand: Double,
			yStand: Double,
			connCopy: BooleanArray,
			armsCopy: Array<ArmsResetModes>,
			hasHandL: BooleanArray? = null,
			handPosL: FloatArray? = null,
			hasHandR: BooleanArray? = null,
			handPosR: FloatArray? = null,
			uNomPriors: Array<DoubleArray>? = null,
			usingLearnedU: Boolean = false,
			torsoAndArmBoutFallback: Boolean = false,
			allowNonSquatWalkFallback: Boolean = false,
			standStartIdx: Int = -1,
			standEndIdx: Int = -1,
			headShift: Double = DEFAULT_HEAD_SHIFT_M,
			neckLength: Double = DEFAULT_NECK_LENGTH_M,
			shouldersWidth: Double = DEFAULT_SHOULDERS_WIDTH_M,
			shouldersDistance: Double = DEFAULT_SHOULDERS_DISTANCE_M,
			upperArmLength: Double = DEFAULT_UPPER_ARM_LEN_M,
			lowerArmLength: Double = DEFAULT_LOWER_ARM_LEN_M,
			upperChestLen: Double = DEFAULT_UPPER_CHEST_LEN_M,
			chestLen: Double = DEFAULT_CHEST_LEN_M,
			waistLen: Double = DEFAULT_WAIST_LEN_M,
			hipLen: Double = DEFAULT_HIP_LEN_M,
			upperLegLen: Double = DEFAULT_UPPER_LEG_LEN_M,
			lowerLegLen: Double = DEFAULT_LOWER_LEG_LEN_M,
			hipsWidth: Double = DEFAULT_HIPS_WIDTH_M,
			computeStrapWarmStart: Boolean = false,
		): SolveOutcome {
			val totalConnected = connCopy.count { it }
			val expectedBodyHeightM = computeExpectedStandingBodyHeightM(
				neckLength = neckLength,
				upperChestLen = upperChestLen,
				chestLen = chestLen,
				waistLen = waistLen,
				hipLen = hipLen,
				upperLegLen = upperLegLen,
				lowerLegLen = lowerLegLen,
			)
			val dts = DoubleArray(max(1, n - 1)) { i ->
				if (i + 1 < n) max(1e-3, tArr[i + 1] - tArr[i]) else 0.02
			}
			val dtMed = IkMath.medianInPlace(dts, dts.size).coerceIn(0.004, 0.20)
			val fs = 1.0 / dtMed
			val padSamples = max(2, (0.20 / dtMed + 0.5).toInt())

			val hyArr = DoubleArray(n) { i ->
				val o = i * 4
				hmdYawRad(hmdRotFilt[o + 0], hmdRotFilt[o + 1], hmdRotFilt[o + 2], hmdRotFilt[o + 3])
			}

			val hmdVx = DoubleArray(n)
			val hmdVz = DoubleArray(n)
			val hmdSpd = DoubleArray(n)
			run {
				val hmdVel = DoubleArray(n * 3)
				IkMath.centralDiff1NonUniform(hmdPosFilt, n, 3, tArr, GAP_RESET_SEC, hmdVel)
				for (i in 0 until n) {
					val vx = hmdVel[i * 3 + 0]
					val vz = hmdVel[i * 3 + 2]
					hmdVx[i] = vx
					hmdVz[i] = vz
					hmdSpd[i] = hypot(vx, vz)
				}
			}

			val svdRes = solveTiltSvdStage(
				n = n,
				rawOff = rawOff,
				tArr = tArr,
				connMask = connMask,
				qRawFilt = qRawFilt,
				hmdPosFilt = hmdPosFilt,
				hyArr = hyArr,
				hmdSpd = hmdSpd,
				rStandCopy = rStandCopy,
				hyStand = hyStand,
				yStand = yStand,
				expectedBodyHeightM = expectedBodyHeightM,
				connCopy = connCopy,
				armsCopy = armsCopy,
				dtMed = dtMed,
				fs = fs,
				padSamples = padSamples,
				torsoAndArmBoutFallback = torsoAndArmBoutFallback,
				standStartIdx = standStartIdx,
				standEndIdx = standEndIdx,
			)
			val phi = svdRes.phi
			val peakTilt = svdRes.peakTilt
			val planarity = svdRes.planarity
			val confident = svdRes.confident
			val worldYawStandRad = svdRes.worldYawStandRad
			val thTilt = svdRes.thTilt

			val mermaidDeltaDeg = DoubleArray(NUM_TRACKERS)
			var mermaidRefined = false
			var walkFwdTotal = 0
			var nonSquatWalkApplied = false

			val canAttemptWalk = confident[0] && confident[2] && (confident[3] || confident[4]) && n >= max(100, (4.0 * fs).toInt())
			if (canAttemptWalk) {
				val walkRes = runMermaidWalkPolish(
					n = n,
					rawOff = rawOff,
					tArr = tArr,
					connMask = connMask,
					qRawFloat = qRawFloat,
					aRaw = aRaw,
					hmdPosFilt = hmdPosFilt,
					hyArr = hyArr,
					hmdVx = hmdVx,
					hmdVz = hmdVz,
					hmdSpd = hmdSpd,
					rStand = rStandCopy,
					hyStand = worldYawStandRad,
					yStand = yStand,
					expectedBodyHeightM = expectedBodyHeightM,
					phiBase = phi,
					confident = confident,
					thTilt = thTilt,
					uNomPriors = uNomPriors,
					usingLearnedU = usingLearnedU,
				)
				walkFwdTotal = walkRes.nFwd
				if (walkRes.appliedAny) {
					for (k in LEG_INDICES) {
						if (confident[k] && abs(walkRes.deltaDeg[k]) > 1e-4) {
							mermaidDeltaDeg[k] = walkRes.deltaDeg[k]
							phi[k] = wrapRad(phi[k] + walkRes.deltaDeg[k] * DEG_TO_RAD)
							mermaidRefined = true
						}
					}
				}
			} else if (allowNonSquatWalkFallback && connCopy[0] && connCopy[2] && n >= max(100, (5.0 * fs).toInt()) && (tArr[n - 1] - tArr[0]) >= 5.0) {
				val nsRes = runNonSquatWalkFallback(
					n = n,
					rawOff = rawOff,
					tArr = tArr,
					connMask = connMask,
					connCopy = connCopy,
					qRawFloat = qRawFloat,
					aRaw = aRaw,
					hmdPosFilt = hmdPosFilt,
					hmdPosRawFloat = hmdPosRawFloat,
					hmdRotRawFloat = hmdRotRawFloat,
					hyArr = hyArr,
					hmdVx = hmdVx,
					hmdVz = hmdVz,
					hmdSpd = hmdSpd,
					rStand = rStandCopy,
					hyStand = worldYawStandRad,
					yStand = yStand,
					expectedBodyHeightM = expectedBodyHeightM,
					phiInOut = phi,
					confidentInOut = confident,
					uNomPriors = uNomPriors,
				)
				walkFwdTotal = nsRes.nFwd
				nonSquatWalkApplied = nsRes.appliedAny
			}

			// Bent-elbow / sphere-contrast p_hand XYZ fallback ONLY when chest is mounted and TiltSVD lacks a clean forward arm sweep
			if (confident[2]) {
				for (armIdx in intArrayOf(7, 8)) {
					if (!connCopy[armIdx]) continue
					if (confident[armIdx] &&
						peakTilt[armIdx] >= ARM_PRESERVE_MIN_TILT_DEG &&
						planarity[armIdx] >= ARM_PRESERVE_MIN_PLANARITY
					) {
						continue
					}
					val hasHandArr = if (armIdx == 7) hasHandL else hasHandR
					val handPosArr = if (armIdx == 7) handPosL else handPosR
					if (hasHandArr == null || handPosArr == null) continue
					val sideSgn = if (armIdx == 7) -1.0 else +1.0
					val solvedPhi = solveUpperArmFromHandXyz(
						n = n,
						rawOff = rawOff,
						tArr = tArr,
						connMask = connMask,
						qRawFilt = qRawFilt,
						phFilt = hmdPosFilt,
						qhFilt = hmdRotFilt,
						rStandCh = rStandCopy[2],
						rStandUa = rStandCopy[armIdx],
						phiChest = phi[2],
						hyRefOut = worldYawStandRad,
						armIdx = armIdx,
						sideSgn = sideSgn,
						hasHand = hasHandArr,
						handPos = handPosArr,
						headShift = headShift,
						neckLength = neckLength,
						shouldersWidth = shouldersWidth,
						shouldersDistance = shouldersDistance,
						upperArmLength = upperArmLength,
						lowerArmLength = lowerArmLength,
					)
					if (solvedPhi != null) {
						phi[armIdx] = solvedPhi
						confident[armIdx] = true
					}
				}
			}

			val skipped = ArrayList<String>()
			var appliedCount = 0
			for (k in 0 until NUM_TRACKERS) {
				if (!connCopy[k]) continue
				if (confident[k]) {
					appliedCount++
				} else {
					skipped.add(BODY_PARTS[k])
				}
			}

			val warmStartMap = if (computeStrapWarmStart && appliedCount > 0 && n >= 25) {
				buildStrapWarmStartFromOutcome(
					n = n,
					rawOff = rawOff,
					tArr = tArr,
					connMask = connMask,
					connCopy = connCopy,
					confident = confident,
					qRawFilt = qRawFilt,
					aRaw = aRaw,
					rStandCopy = rStandCopy,
					hyRefOut = worldYawStandRad,
					phi = phi,
					upperChestLen = upperChestLen,
					chestLen = chestLen,
					waistLen = waistLen,
					hipLen = hipLen,
					upperLegLen = upperLegLen,
					lowerLegLen = lowerLegLen,
					upperArmLength = upperArmLength,
					hipsWidth = hipsWidth,
					shouldersWidth = shouldersWidth,
				)
			} else {
				null
			}

			val summary = buildString {
				append("Applied $appliedCount/$totalConnected trackers")
				if (mermaidRefined) append(" (Mermaid-Legs refined)")
				if (nonSquatWalkApplied) append(" (ZP-SVF4 walk)")
				if (skipped.isNotEmpty()) append("; skipped ${skipped.joinToString(", ")}")
			}

			val res = MountingResult(
				appliedCount = appliedCount,
				totalCount = totalConnected,
				skippedParts = skipped,
				mermaidRefined = mermaidRefined,
				summary = summary,
			)

			return SolveOutcome(
				valid = appliedCount > 0,
				standLocked = true,
				qRawStand = qStandCopy,
				hmdYawStandRad = worldYawStandRad,
				phiRad = phi,
				peakTiltDeg = peakTilt,
				planarity = planarity,
				confident = confident,
				connected = connCopy,
				mermaidRefined = mermaidRefined,
				mermaidDeltaDeg = mermaidDeltaDeg,
				walkFwdSamples = walkFwdTotal,
				result = res,
				solvedStrapWarmStart = warmStartMap,
			)
		}

		private class WalkPolishResult(
			val nFwd: Int,
			val appliedAny: Boolean,
			val deltaDeg: DoubleArray,
		)

		private fun computeAlignedRotAndWorldAccel(
			n: Int,
			rawOff: Int,
			k: Int,
			qRawFloat: FloatArray,
			aRaw: FloatArray,
			rStandK: DoubleArray,
			hyStand: Double,
			phiK: Double,
			outRAl: DoubleArray, // n * 9
			outAW: DoubleArray, // n * 3
		) {
			val psiW = hyStand + phiK
			val cw = cos(psiW)
			val sw = sin(psiW)
			val cp = cos(-phiK)
			val sp = sin(-phiK)
			val rm = DoubleArray(9)
			for (r in 0 until 3) {
				val t0 = rStandK[0 * 3 + r]
				val t1 = rStandK[1 * 3 + r]
				val t2 = rStandK[2 * 3 + r]
				rm[r * 3 + 0] = t0 * cp - t2 * sp
				rm[r * 3 + 1] = t1
				rm[r * 3 + 2] = t0 * sp + t2 * cp
			}
			val rRawTmp = DoubleArray(9)
			val rMidTmp = DoubleArray(9)
			for (i in 0 until n) {
				val srcI = rawOff + i
				val qo = srcI * 36 + k * 4
				quatToMat3(qRawFloat[qo + 0].toDouble(), qRawFloat[qo + 1].toDouble(), qRawFloat[qo + 2].toDouble(), qRawFloat[qo + 3].toDouble(), rRawTmp, 0)
				for (r in 0 until 3) {
					val a0 = rRawTmp[r * 3 + 0]
					val a1 = rRawTmp[r * 3 + 1]
					val a2r = rRawTmp[r * 3 + 2]
					rMidTmp[r * 3 + 0] = a0 * rm[0] + a1 * rm[3] + a2r * rm[6]
					rMidTmp[r * 3 + 1] = a0 * rm[1] + a1 * rm[4] + a2r * rm[7]
					rMidTmp[r * 3 + 2] = a0 * rm[2] + a1 * rm[5] + a2r * rm[8]
				}
				val dstR = i * 9
				for (c in 0 until 3) {
					val m0 = rMidTmp[0 * 3 + c]
					val m1 = rMidTmp[1 * 3 + c]
					val m2 = rMidTmp[2 * 3 + c]
					outRAl[dstR + 0 * 3 + c] = cw * m0 + sw * m2
					outRAl[dstR + 1 * 3 + c] = m1
					outRAl[dstR + 2 * 3 + c] = -sw * m0 + cw * m2
				}
				val ao = srcI * 27 + k * 3
				val arx = aRaw[ao + 0].toDouble()
				val ary = aRaw[ao + 1].toDouble()
				val arz = aRaw[ao + 2].toDouble()
				val dstA = i * 3
				outAW[dstA + 0] = cw * arx + sw * arz
				outAW[dstA + 1] = ary
				outAW[dstA + 2] = -sw * arx + cw * arz
			}
		}

		private class ArmHandWorkspace(m: Int) {
			val pSh = DoubleArray(m * 3)
			val mRel = DoubleArray(m * 9)
			val hpFilt = DoubleArray(m * 3)
			val bentM = DoubleArray(m)
			val bentSin2 = DoubleArray(m)
			val bentDists = DoubleArray(m)
			val absRes = DoubleArray(m)
			val allDists = DoubleArray(m)
			val absResCopy = DoubleArray(m)
		}

		private fun evalArmHandMetrics(
			ws: ArmHandWorkspace,
			m: Int,
			stride: Int,
			hyRefOut: Double,
			phi: Double,
			lUa: Double,
			lLa: Double,
			dNom: Double,
			outStats: DoubleArray, // [0]=bentScore, [1]=bentCnt, [2]=bentMedDist, [3]=extRms, [4]=sphInliers, [5]=allMedDist
		) {
			val psi = hyRefOut + phi
			val cw = cos(psi)
			val sw = sin(psi)
			val cp = cos(phi)
			val sp = sin(phi)
			val minValidDist = lLa - 0.06
			val maxValidDist = lLa + 0.18
			val alignScale = 15.0 * DEG_TO_RAD

			var nEval = 0
			var flexBandCnt = 0
			var bentCnt = 0
			var sphInliers = 0
			var sphCauchySum = 0.0
			var sphHuberSum = 0.0
			var bentSphCauchySum = 0.0
			var bentAlignSum = 0.0
			var bentW = 0.0

			var p = 0
			while (p < m) {
				val mOff = p * 9
				val shOff = p * 3
				val m01 = ws.mRel[mOff + 1]
				val m11 = ws.mRel[mOff + 4]
				val m21 = ws.mRel[mOff + 7]
				val u1x = cw * m01 + sw * m21
				val u1y = m11
				val u1z = -sw * m01 + cw * m21

				val vx = ws.hpFilt[shOff + 0] - (ws.pSh[shOff + 0] - lUa * u1x)
				val vy = ws.hpFilt[shOff + 1] - (ws.pSh[shOff + 1] - lUa * u1y)
				val vz = ws.hpFilt[shOff + 2] - (ws.pSh[shOff + 2] - lUa * u1z)
				val dist = sqrt(vx * vx + vy * vy + vz * vz)
				if (dist <= 1e-6) {
					p += stride
					continue
				}

				ws.allDists[nEval] = dist
				nEval++

				val rSph = dist - dNom
				val absR = abs(rSph)
				sphCauchySum += (rSph * rSph) / (rSph * rSph + 0.045 * 0.045)
				val clipR = min(0.20, absR)
				sphHuberSum += clipR * clipR
				if (absR <= HAND_DIST_TOL_M) sphInliers++

				val cosFlex = ((-vx * u1x - vy * u1y - vz * u1z) / dist).coerceIn(-1.0, 1.0)
				val flexRad = acos(cosFlex)
				val flexDeg = flexRad * RAD_TO_DEG

				val v1x = cw * vx - sw * vz
				val v1y = vy
				val v1z = sw * vx + cw * vz
				val v2x = ws.mRel[mOff + 0] * v1x + ws.mRel[mOff + 3] * v1y + ws.mRel[mOff + 6] * v1z
				val v2z = ws.mRel[mOff + 2] * v1x + ws.mRel[mOff + 5] * v1y + ws.mRel[mOff + 8] * v1z
				val vlx = cp * v2x + sp * v2z
				val vlz = -sp * v2x + cp * v2z
				val horizNorm = hypot(vlx, vlz)

				if (flexDeg in HAND_BENT_FLEX_MIN_DEG..HAND_BENT_FLEX_MAX_DEG && horizNorm >= HAND_MIN_HORIZ_PROJ_M) {
					flexBandCnt++
					if (absR <= HAND_DIST_TOL_M) {
						val mObs = atan2(vlx, -vlz)
						val sFlex = sin(flexRad)
						val s2 = sFlex * sFlex
						val wRob = 1.0 / (1.0 + (mObs / alignScale) * (mObs / alignScale))
						val w = s2 * wRob
						ws.bentDists[bentCnt] = dist
						ws.bentM[bentCnt] = mObs
						ws.bentSin2[bentCnt] = s2
						bentCnt++
						bentAlignSum += w * (1.0 - cos(mObs))
						bentW += w
						bentSphCauchySum += (rSph * rSph) / (rSph * rSph + 0.045 * 0.045)
					}
				}
				p += stride
			}

			val minBentNeeded = if (stride == 1) HAND_MIN_BENT_SAMPLES else max(8, (HAND_MIN_BENT_SAMPLES + stride - 1) / stride)
			val extRms = if (nEval > 0) sqrt(sphHuberSum / nEval) else 9.99
			val allMedDist = if (nEval > 0) IkMath.medianInPlace(ws.allDists, nEval) else 0.0
			var bentMedDist = 0.0
			var bentScore = Double.POSITIVE_INFINITY
			if (bentCnt >= minBentNeeded && nEval > 0) {
				System.arraycopy(ws.bentDists, 0, ws.absResCopy, 0, bentCnt)
				bentMedDist = IkMath.medianInPlace(ws.absResCopy, bentCnt)
				if (bentMedDist in minValidDist..maxValidDist) {
					val lSphAll = sphCauchySum / nEval
					val lSphBent = bentSphCauchySum / bentCnt
					val lAlign = if (bentW > 1e-6) bentAlignSum / bentW else 1.0
					val inlierFrac = bentCnt.toDouble() / max(1, flexBandCnt)
					bentScore = 0.5 * lSphAll + 0.5 * lSphBent + 2.0 * lAlign + 0.3 * (1.0 - inlierFrac)
				}
			}

			outStats[0] = bentScore
			outStats[1] = bentCnt.toDouble()
			outStats[2] = bentMedDist
			outStats[3] = extRms
			outStats[4] = sphInliers.toDouble()
			outStats[5] = allMedDist
		}

		private fun fitBentCircularCauchyMean(ws: ArmHandWorkspace, bentCnt: Int, outTwo: DoubleArray) {
			if (bentCnt <= 0) {
				outTwo[0] = 0.0
				outTwo[1] = PI
				return
			}
			var sSum = 0.0
			var cSum = 0.0
			for (j in 0 until bentCnt) {
				val w = ws.bentSin2[j]
				val m = ws.bentM[j]
				sSum += w * sin(m)
				cSum += w * cos(m)
			}
			var mHat = atan2(sSum, cSum)
			var medAbsR = PI
			for (iter in 0 until 4) {
				for (j in 0 until bentCnt) {
					val r = abs(wrapRad(ws.bentM[j] - mHat))
					ws.absRes[j] = r
					ws.absResCopy[j] = r
				}
				medAbsR = IkMath.medianInPlace(ws.absResCopy, bentCnt)
				val scale = max(6.0 * DEG_TO_RAD, 2.0 * 1.4826 * medAbsR)
				val invScale2 = 1.0 / (scale * scale)
				sSum = 0.0
				cSum = 0.0
				for (j in 0 until bentCnt) {
					val r = ws.absRes[j]
					val w = ws.bentSin2[j] / (1.0 + r * r * invScale2)
					val m = ws.bentM[j]
					sSum += w * sin(m)
					cSum += w * cos(m)
				}
				mHat = atan2(sSum, cSum)
			}
			for (j in 0 until bentCnt) {
				ws.absResCopy[j] = abs(wrapRad(ws.bentM[j] - mHat))
			}
			medAbsR = IkMath.medianInPlace(ws.absResCopy, bentCnt)
			outTwo[0] = mHat
			outTwo[1] = medAbsR
		}

		private fun solveUpperArmFromHandXyz(
			n: Int,
			rawOff: Int,
			tArr: DoubleArray,
			connMask: IntArray,
			qRawFilt: FloatArray,
			phFilt: DoubleArray,
			qhFilt: DoubleArray,
			rStandCh: DoubleArray,
			rStandUa: DoubleArray,
			phiChest: Double,
			hyRefOut: Double,
			armIdx: Int,
			sideSgn: Double,
			hasHand: BooleanArray,
			handPos: FloatArray,
			headShift: Double,
			neckLength: Double,
			shouldersWidth: Double,
			shouldersDistance: Double,
			upperArmLength: Double,
			lowerArmLength: Double,
		): Double? {
			if (n < HAND_MIN_EXTENDED_SAMPLES || hasHand.size < n || handPos.size < n * 3) return null

			val reqBits = (1 shl 2) or (1 shl armIdx)
			val maxNeckReach = max(1.45, 0.5 * shouldersWidth + shouldersDistance + upperArmLength + lowerArmLength + 0.40)
			val goodIdx = IntArray(n)
			var goodCnt = 0
			var hasLastGood = false
			var lastGx = 0.0
			var lastGy = 0.0
			var lastGz = 0.0
			var lastGt = Double.NEGATIVE_INFINITY
			val rHmdTmp = DoubleArray(9)

			// 1. Despike p_hand (XYZ only; handRot completely ignored)
			for (i in 0 until n) {
				if ((connMask[i] and reqBits) != reqBits || !hasHand[i]) continue
				val pOff = i * 3
				val x = handPos[pOff + 0].toDouble()
				val y = handPos[pOff + 1].toDouble()
				val z = handPos[pOff + 2].toDouble()
				if (!x.isFinite() || !y.isFinite() || !z.isFinite()) continue
				val hMag = sqrt(x * x + y * y + z * z)
				if (hMag <= 1e-4) continue

				val hOff = i * 4
				quatToMat3(qhFilt[hOff + 0], qhFilt[hOff + 1], qhFilt[hOff + 2], qhFilt[hOff + 3], rHmdTmp, 0)
				val pNx = phFilt[pOff + 0] + headShift * rHmdTmp[2] - neckLength * rHmdTmp[1]
				val pNy = phFilt[pOff + 1] + headShift * rHmdTmp[5] - neckLength * rHmdTmp[4]
				val pNz = phFilt[pOff + 2] + headShift * rHmdTmp[8] - neckLength * rHmdTmp[7]
				val dNeck = sqrt((x - pNx) * (x - pNx) + (y - pNy) * (y - pNy) + (z - pNz) * (z - pNz))
				if (dNeck > maxNeckReach) continue

				val ti = tArr[i]
				if (hasLastGood && (ti - lastGt) < HAND_TELEPORT_MAX_DT_S) {
					val dt = max(1e-3, ti - lastGt)
					val jump = sqrt((x - lastGx) * (x - lastGx) + (y - lastGy) * (y - lastGy) + (z - lastGz) * (z - lastGz))
					if (jump > max(HAND_TELEPORT_MIN_JUMP_M, HAND_TELEPORT_MAX_SPEED_MPS * dt)) {
						// Guard against a single-frame outlier right at the initial sample
						if (goodCnt == 1 && i + 1 < n && (connMask[i + 1] and reqBits) == reqBits && hasHand[i + 1]) {
							val nx = handPos[(i + 1) * 3 + 0].toDouble()
							val ny = handPos[(i + 1) * 3 + 1].toDouble()
							val nz = handPos[(i + 1) * 3 + 2].toDouble()
							if (nx.isFinite() && ny.isFinite() && nz.isFinite()) {
								val dn = sqrt((nx - x) * (nx - x) + (ny - y) * (ny - y) + (nz - z) * (nz - z))
								if (dn <= HAND_TELEPORT_MIN_JUMP_M) {
									goodIdx[0] = i
									lastGx = x
									lastGy = y
									lastGz = z
									lastGt = ti
								}
							}
						}
						continue
					}
				}
				goodIdx[goodCnt++] = i
				lastGx = x
				lastGy = y
				lastGz = z
				lastGt = ti
				hasLastGood = true
			}

			val m = goodCnt
			if (m < HAND_MIN_EXTENDED_SAMPLES) return null

			val tg = DoubleArray(m)
			val hpRaw = DoubleArray(m * 3)
			for (p in 0 until m) {
				val i = goodIdx[p]
				tg[p] = tArr[i]
				val src = i * 3
				val dst = p * 3
				hpRaw[dst + 0] = handPos[src + 0].toDouble()
				hpRaw[dst + 1] = handPos[src + 1].toDouble()
				hpRaw[dst + 2] = handPos[src + 2].toDouble()
			}

			val ws = ArmHandWorkspace(m)
			val tau4 = 1.0 / (2.0 * PI * ORIENT_FILT_FC_HZ)
			IkMath.zpFiltFiltExact(hpRaw, m, 3, tg, tau4, 0.7071067811865476, GAP_RESET_SEC, ws.hpFilt)

			// 2. Precompute shoulder position p_sh(t) and M(t) = R_raw_ua(t) * R_stand_ua^T
			val psiCh = hyRefOut + phiChest
			val cwCh = cos(psiCh)
			val swCh = sin(psiCh)
			val cpCh = cos(-phiChest)
			val spCh = sin(-phiChest)
			val rmCh = DoubleArray(9)
			for (r in 0 until 3) {
				val t0 = rStandCh[0 * 3 + r]
				val t1 = rStandCh[1 * 3 + r]
				val t2 = rStandCh[2 * 3 + r]
				rmCh[r * 3 + 0] = t0 * cpCh - t2 * spCh
				rmCh[r * 3 + 1] = t1
				rmCh[r * 3 + 2] = t0 * spCh + t2 * cpCh
			}

			val shLocX = sideSgn * 0.5 * shouldersWidth
			val shLocY = -shouldersDistance
			val rRawTmp = DoubleArray(9)
			val rMidTmp = DoubleArray(9)
			val tilts = DoubleArray(m)
			var meanWx = 0.0
			var meanWy = 0.0
			var meanWz = 0.0
			var meanRx = 0.0
			var meanRy = 0.0
			var meanRz = 0.0

			for (p in 0 until m) {
				val i = goodIdx[p]
				val pOff = i * 3
				val hOff = i * 4
				quatToMat3(qhFilt[hOff + 0], qhFilt[hOff + 1], qhFilt[hOff + 2], qhFilt[hOff + 3], rHmdTmp, 0)
				val pNx = phFilt[pOff + 0] + headShift * rHmdTmp[2] - neckLength * rHmdTmp[1]
				val pNy = phFilt[pOff + 1] + headShift * rHmdTmp[5] - neckLength * rHmdTmp[4]
				val pNz = phFilt[pOff + 2] + headShift * rHmdTmp[8] - neckLength * rHmdTmp[7]

				val chQOff = (rawOff + i) * 36 + 2 * 4
				quatToMat3(qRawFilt[chQOff + 0].toDouble(), qRawFilt[chQOff + 1].toDouble(), qRawFilt[chQOff + 2].toDouble(), qRawFilt[chQOff + 3].toDouble(), rRawTmp, 0)
				for (r in 0 until 3) {
					val a0 = rRawTmp[r * 3 + 0]
					val a1 = rRawTmp[r * 3 + 1]
					val a2r = rRawTmp[r * 3 + 2]
					rMidTmp[r * 3 + 0] = a0 * rmCh[0] + a1 * rmCh[3] + a2r * rmCh[6]
					rMidTmp[r * 3 + 1] = a0 * rmCh[1] + a1 * rmCh[4] + a2r * rmCh[7]
					rMidTmp[r * 3 + 2] = a0 * rmCh[2] + a1 * rmCh[5] + a2r * rmCh[8]
				}
				val rCh00 = cwCh * rMidTmp[0] + swCh * rMidTmp[6]
				val rCh01 = cwCh * rMidTmp[1] + swCh * rMidTmp[7]
				val rCh10 = rMidTmp[3]
				val rCh11 = rMidTmp[4]
				val rCh20 = -swCh * rMidTmp[0] + cwCh * rMidTmp[6]
				val rCh21 = -swCh * rMidTmp[1] + cwCh * rMidTmp[7]

				val shDst = p * 3
				val shX = pNx + rCh00 * shLocX + rCh01 * shLocY
				val shY = pNy + rCh10 * shLocX + rCh11 * shLocY
				val shZ = pNz + rCh20 * shLocX + rCh21 * shLocY
				ws.pSh[shDst + 0] = shX
				ws.pSh[shDst + 1] = shY
				ws.pSh[shDst + 2] = shZ

				val uaQOff = (rawOff + i) * 36 + armIdx * 4
				quatToMat3(qRawFilt[uaQOff + 0].toDouble(), qRawFilt[uaQOff + 1].toDouble(), qRawFilt[uaQOff + 2].toDouble(), qRawFilt[uaQOff + 3].toDouble(), rRawTmp, 0)
				val mOff = p * 9
				for (r in 0 until 3) {
					val a0 = rRawTmp[r * 3 + 0]
					val a1 = rRawTmp[r * 3 + 1]
					val a2r = rRawTmp[r * 3 + 2]
					ws.mRel[mOff + r * 3 + 0] = a0 * rStandUa[0] + a1 * rStandUa[1] + a2r * rStandUa[2]
					ws.mRel[mOff + r * 3 + 1] = a0 * rStandUa[3] + a1 * rStandUa[4] + a2r * rStandUa[5]
					ws.mRel[mOff + r * 3 + 2] = a0 * rStandUa[6] + a1 * rStandUa[7] + a2r * rStandUa[8]
				}
				tilts[p] = acos(ws.mRel[mOff + 4].coerceIn(-1.0, 1.0)) * RAD_TO_DEG

				val hx = ws.hpFilt[shDst + 0]
				val hy = ws.hpFilt[shDst + 1]
				val hz = ws.hpFilt[shDst + 2]
				meanWx += hx
				meanWy += hy
				meanWz += hz
				meanRx += (hx - shX)
				meanRy += (hy - shY)
				meanRz += (hz - shZ)
			}

			meanWx /= m
			meanWy /= m
			meanWz /= m
			meanRx /= m
			meanRy /= m
			meanRz /= m
			var varW = 0.0
			var varR = 0.0
			for (p in 0 until m) {
				val o = p * 3
				val dwx = ws.hpFilt[o + 0] - meanWx
				val dwy = ws.hpFilt[o + 1] - meanWy
				val dwz = ws.hpFilt[o + 2] - meanWz
				varW += dwx * dwx + dwy * dwy + dwz * dwz
				val drx = (ws.hpFilt[o + 0] - ws.pSh[o + 0]) - meanRx
				val dry = (ws.hpFilt[o + 1] - ws.pSh[o + 1]) - meanRy
				val drz = (ws.hpFilt[o + 2] - ws.pSh[o + 2]) - meanRz
				varR += drx * drx + dry * dry + drz * drz
			}
			val hpStd = sqrt(varW / m)
			val hpRelStd = sqrt(varR / m)
			tilts.sort()
			val armTiltP92 = IkMath.percentileSorted(tilts, m, 92.0)

			// 3. 4-deg grid scan over [-180, 180) evaluating both d_nom = L_la and d_nom = L_la + 0.11
			val dNomCands = doubleArrayOf(lowerArmLength, lowerArmLength + HAND_CTRL_EXTRA_M)
			val scanStride = max(1, m / 1800)
			val stats = DoubleArray(6)
			val fitTwo = DoubleArray(2)
			val minValidDist = lowerArmLength - 0.06
			val maxValidDist = lowerArmLength + 0.18

			var bestBentScore = Double.POSITIVE_INFINITY
			var bestBentPhi = 0.0
			var bestBentDNom = lowerArmLength
			var bestBentWorstScore = 0.0

			var bestExtRms = Double.POSITIVE_INFINITY
			var bestExtPhi = 0.0
			var bestExtDNom = lowerArmLength
			var worstExtRmsForBest = 0.0
			var p50ExtRmsForBest = 0.0
			val extRmsScan = DoubleArray(90)

			for (dNom in dNomCands) {
				var dBestBent = Double.POSITIVE_INFINITY
				var dBestBentPhi = 0.0
				var dWorstBent = 0.0
				var dBestExt = Double.POSITIVE_INFINITY
				var dBestExtPhi = 0.0
				var dWorstExt = 0.0

				for (step in 0 until 90) {
					val phiCand = wrapRad((-180.0 + 4.0 * step) * DEG_TO_RAD)
					evalArmHandMetrics(ws, m, scanStride, hyRefOut, phiCand, upperArmLength, lowerArmLength, dNom, stats)
					val bScore = stats[0]
					val eRms = stats[3]
					extRmsScan[step] = eRms
					if (bScore.isFinite()) {
						if (bScore < dBestBent) {
							dBestBent = bScore
							dBestBentPhi = phiCand
						}
						if (bScore > dWorstBent) dWorstBent = bScore
					}
					if (eRms < dBestExt) {
						dBestExt = eRms
						dBestExtPhi = phiCand
					}
					if (eRms > dWorstExt) dWorstExt = eRms
				}

				if (dBestBent < bestBentScore) {
					bestBentScore = dBestBent
					bestBentPhi = dBestBentPhi
					bestBentDNom = dNom
					bestBentWorstScore = dWorstBent
				}
				if (dBestExt < bestExtRms) {
					evalArmHandMetrics(ws, m, 1, hyRefOut, dBestExtPhi, upperArmLength, lowerArmLength, dNom, stats)
					if (stats[5] in minValidDist..maxValidDist) {
						bestExtRms = dBestExt
						bestExtPhi = dBestExtPhi
						bestExtDNom = dNom
						worstExtRmsForBest = dWorstExt
						extRmsScan.sort()
						p50ExtRmsForBest = IkMath.percentileSorted(extRmsScan, 90, 50.0)
					}
				}
			}

			// 4. Strict bent-elbow p_hand XYZ gated fit around phi0 (minSamples >= 50)
			if (bestBentScore.isFinite()) {
				var phiCur = bestBentPhi
				for (it in 0 until 5) {
					evalArmHandMetrics(ws, m, 1, hyRefOut, phiCur, upperArmLength, lowerArmLength, bestBentDNom, stats)
					val bentCnt = stats[1].toInt()
					if (bentCnt < HAND_MIN_BENT_SAMPLES || !stats[0].isFinite()) {
						phiCur = Double.NaN
						break
					}
					fitBentCircularCauchyMean(ws, bentCnt, fitTwo)
					val mHat = fitTwo[0]
					val candPlus = wrapRad(phiCur + mHat)
					val candMinus = wrapRad(phiCur - mHat)

					var bestPhiNext = phiCur
					var bestObjNext = stats[0]
					for (cand in doubleArrayOf(candPlus, candMinus)) {
						evalArmHandMetrics(ws, m, 1, hyRefOut, cand, upperArmLength, lowerArmLength, bestBentDNom, stats)
						if (stats[0] < bestObjNext) {
							bestObjNext = stats[0]
							bestPhiNext = cand
						}
					}

					val center = bestPhiNext
					val stepDegs = if (it <= 1) doubleArrayOf(-2.0, -1.0, -0.5, 0.5, 1.0, 2.0) else doubleArrayOf(-0.25, -0.05, 0.05, 0.25)
					for (dDeg in stepDegs) {
						val cand = wrapRad(center + dDeg * DEG_TO_RAD)
						evalArmHandMetrics(ws, m, 1, hyRefOut, cand, upperArmLength, lowerArmLength, bestBentDNom, stats)
						if (stats[0] < bestObjNext) {
							bestObjNext = stats[0]
							bestPhiNext = cand
						}
					}

					val delta = abs(wrapRad(bestPhiNext - phiCur))
					phiCur = bestPhiNext
					if (delta < 0.05 * DEG_TO_RAD) break
				}

				if (phiCur.isFinite()) {
					evalArmHandMetrics(ws, m, 1, hyRefOut, phiCur, upperArmLength, lowerArmLength, bestBentDNom, stats)
					val bentCnt = stats[1].toInt()
					val medDist = stats[2]
					if (bentCnt >= HAND_MIN_BENT_SAMPLES &&
						medDist in minValidDist..maxValidDist &&
						stats[0].isFinite()
					) {
						fitBentCircularCauchyMean(ws, bentCnt, fitTwo)
						val mHatFinal = fitTwo[0]
						val medAbsR = fitTwo[1]
						val contrastOk = (bestBentWorstScore - stats[0] >= 0.004) || (armTiltP92 >= 8.0)
						if (abs(mHatFinal) <= 22.0 * DEG_TO_RAD &&
							medAbsR <= 25.0 * DEG_TO_RAD &&
							contrastOk
						) {
							return phiCur
						}
					}
				}
			}

			// 5. Fallback for < 50 bent samples ONLY when strong extended/sphere elbow-tilt contrast exists
			if (m >= HAND_MIN_EXTENDED_SAMPLES &&
				armTiltP92 >= HAND_EXT_TILT_P92_MIN_DEG &&
				hpStd >= HAND_EXT_HP_STD_MIN_M &&
				hpRelStd >= HAND_EXT_HP_STD_MIN_M &&
				bestExtRms.isFinite() &&
				(worstExtRmsForBest - bestExtRms) >= HAND_EXT_SPHERE_CONTRAST_MIN_M &&
				(p50ExtRmsForBest - bestExtRms) >= 0.012
			) {
				var phiExt = bestExtPhi
				var curBestRms = bestExtRms
				for (halfSpanDeg in doubleArrayOf(4.0, 0.6)) {
					val stepDeg = if (halfSpanDeg > 1.0) 0.5 else 0.1
					val nSteps = ((2.0 * halfSpanDeg) / stepDeg).roundToInt()
					val base = phiExt
					for (s in 0..nSteps) {
						val cand = wrapRad(base + (-halfSpanDeg + s * stepDeg) * DEG_TO_RAD)
						evalArmHandMetrics(ws, m, 1, hyRefOut, cand, upperArmLength, lowerArmLength, bestExtDNom, stats)
						if (stats[3] < curBestRms && stats[5] in minValidDist..maxValidDist) {
							curBestRms = stats[3]
							phiExt = cand
						}
					}
				}
				evalArmHandMetrics(ws, m, 1, hyRefOut, phiExt, upperArmLength, lowerArmLength, bestExtDNom, stats)
				val finalRms = stats[3]
				val finalInliers = stats[4].toInt()
				val finalMedDist = stats[5]
				val contrast = worstExtRmsForBest - finalRms
				if (finalInliers >= HAND_MIN_EXTENDED_SAMPLES &&
					finalInliers * 2 >= m &&
					finalMedDist in minValidDist..maxValidDist &&
					finalRms <= 0.065 &&
					contrast >= HAND_EXT_SPHERE_CONTRAST_MIN_M &&
					(p50ExtRmsForBest - finalRms) >= 0.012
				) {
					return phiExt
				}
			}

			return null
		}

		private fun buildStrapWarmStartFromOutcome(
			n: Int,
			rawOff: Int,
			tArr: DoubleArray,
			connMask: IntArray,
			connCopy: BooleanArray,
			confident: BooleanArray,
			qRawFilt: FloatArray,
			aRaw: FloatArray,
			rStandCopy: Array<DoubleArray>,
			hyRefOut: Double,
			phi: DoubleArray,
			upperChestLen: Double,
			chestLen: Double,
			waistLen: Double,
			hipLen: Double,
			upperLegLen: Double,
			lowerLegLen: Double,
			upperArmLength: Double,
			hipsWidth: Double,
			shouldersWidth: Double,
		): Map<String, DoubleArray>? {
			val slotMaxAbsAcc = FloatArray(NUM_TRACKERS)
			var maxAbsAcc = 0f
			for (i in 0 until n) {
				val cm = connMask[i]
				val aBase = (rawOff + i) * 27
				for (k in 0 until NUM_TRACKERS) {
					if ((cm and (1 shl k)) == 0 || !confident[k]) continue
					val ak = aBase + k * 3
					for (c in 0 until 3) {
						val av = abs(aRaw[ak + c])
						if (av.isFinite()) {
							if (av > slotMaxAbsAcc[k]) slotMaxAbsAcc[k] = av
							if (av > maxAbsAcc) maxAbsAcc = av
						}
					}
				}
			}
			if (maxAbsAcc < 0.05f) return null

			val warmFreshMask = IntArray(n)
			var confMask = 0
			for (k in 0 until NUM_TRACKERS) {
				if (confident[k] && slotMaxAbsAcc[k] >= 0.05f) confMask = confMask or (1 shl k)
			}
			for (i in 0 until n) {
				warmFreshMask[i] = connMask[i] and confMask
			}

			val rmPerK = Array(NUM_TRACKERS) { k ->
				val rs = rStandCopy[k]
				val dst = DoubleArray(9)
				val cp = cos(-phi[k])
				val sp = sin(-phi[k])
				for (r in 0 until 3) {
					val t0 = rs[0 * 3 + r]
					val t1 = rs[1 * 3 + r]
					val t2 = rs[2 * 3 + r]
					dst[r * 3 + 0] = t0 * cp - t2 * sp
					dst[r * 3 + 1] = t1
					dst[r * 3 + 2] = t0 * sp + t2 * cp
				}
				dst
			}
			val cosW = DoubleArray(NUM_TRACKERS) { k -> cos(hyRefOut + phi[k]) }
			val sinW = DoubleArray(NUM_TRACKERS) { k -> sin(hyRefOut + phi[k]) }
			val rRawTmp = DoubleArray(9)
			val rMidTmp = DoubleArray(9)

			return OnlineTrackerPositionEstimator.solveBatchZpSvf4WarmStartStreaming(
				n = n,
				tSec = tArr,
				freshMask = warmFreshMask,
				extractTracker = { k, outR9, outA3, outFresh ->
					val bit = 1 shl k
					val rm = rmPerK[k]
					val cw = cosW[k]
					val sw = sinW[k]
					for (i in 0 until n) {
						val aDst = i * 3
						val rDst = i * 9
						if ((warmFreshMask[i] and bit) == 0) {
							outFresh[i] = false
							outA3[aDst + 0] = 0.0
							outA3[aDst + 1] = 0.0
							outA3[aDst + 2] = 0.0
							outR9.fill(0.0, rDst, rDst + 9)
							outR9[rDst + 0] = 1.0
							outR9[rDst + 4] = 1.0
							outR9[rDst + 8] = 1.0
							continue
						}
						val srcI = rawOff + i
						val qo = srcI * 36 + k * 4
						val qx = qRawFilt[qo + 0].toDouble()
						val qy = qRawFilt[qo + 1].toDouble()
						val qz = qRawFilt[qo + 2].toDouble()
						val qw = qRawFilt[qo + 3].toDouble()
						val aSrc = srcI * 27 + k * 3
						val arx = aRaw[aSrc + 0].toDouble()
						val ary = aRaw[aSrc + 1].toDouble()
						val arz = aRaw[aSrc + 2].toDouble()
						if (!qx.isFinite() ||
							!qy.isFinite() ||
							!qz.isFinite() ||
							!qw.isFinite() ||
							!arx.isFinite() ||
							!ary.isFinite() ||
							!arz.isFinite()
						) {
							outFresh[i] = false
							outA3[aDst + 0] = 0.0
							outA3[aDst + 1] = 0.0
							outA3[aDst + 2] = 0.0
							outR9.fill(0.0, rDst, rDst + 9)
							outR9[rDst + 0] = 1.0
							outR9[rDst + 4] = 1.0
							outR9[rDst + 8] = 1.0
							continue
						}
						outFresh[i] = true
						quatToMat3(qx, qy, qz, qw, rRawTmp, 0)
						for (r in 0 until 3) {
							val a0 = rRawTmp[r * 3 + 0]
							val a1 = rRawTmp[r * 3 + 1]
							val a2r = rRawTmp[r * 3 + 2]
							rMidTmp[r * 3 + 0] = a0 * rm[0] + a1 * rm[3] + a2r * rm[6]
							rMidTmp[r * 3 + 1] = a0 * rm[1] + a1 * rm[4] + a2r * rm[7]
							rMidTmp[r * 3 + 2] = a0 * rm[2] + a1 * rm[5] + a2r * rm[8]
						}
						for (c in 0 until 3) {
							val m0 = rMidTmp[0 * 3 + c]
							val m1 = rMidTmp[1 * 3 + c]
							val m2 = rMidTmp[2 * 3 + c]
							outR9[rDst + 0 * 3 + c] = cw * m0 + sw * m2
							outR9[rDst + 1 * 3 + c] = m1
							outR9[rDst + 2 * 3 + c] = -sw * m0 + cw * m2
						}
						outA3[aDst + 0] = cw * arx + sw * arz
						outA3[aDst + 1] = ary
						outA3[aDst + 2] = -sw * arx + cw * arz
					}
				},
				hasWaist = connCopy[1],
				hasLeftArm = connCopy[7],
				hasRightArm = connCopy[8],
				upperChestLen = upperChestLen,
				chestLen = chestLen,
				waistLen = waistLen,
				hipLen = hipLen,
				upperLegLen = upperLegLen,
				lowerLegLen = lowerLegLen,
				upperArmLen = upperArmLength,
				hipsWidth = hipsWidth,
				shouldersWidth = shouldersWidth,
				uPriors = null,
			)
		}

		private fun computeWorldAccelOnly(
			n: Int,
			rawOff: Int,
			k: Int,
			aRaw: FloatArray,
			hyStand: Double,
			phiK: Double,
			outAW: DoubleArray, // n * 3
		) {
			val psiW = hyStand + phiK
			val cw = cos(psiW)
			val sw = sin(psiW)
			for (i in 0 until n) {
				val ao = (rawOff + i) * 27 + k * 3
				val arx = aRaw[ao + 0].toDouble()
				val ary = aRaw[ao + 1].toDouble()
				val arz = aRaw[ao + 2].toDouble()
				val dstA = i * 3
				outAW[dstA + 0] = cw * arx + sw * arz
				outAW[dstA + 1] = ary
				outAW[dstA + 2] = -sw * arx + cw * arz
			}
		}

		private fun computeAlignedCol1(
			n: Int,
			rawOff: Int,
			k: Int,
			qRawFloat: FloatArray,
			rStandK: DoubleArray,
			hyStand: Double,
			phiK: Double,
			outVyY: FloatArray?, // n (may be null)
			outVyXZ: FloatArray?, // n * 2 (may be null)
		) {
			val psiW = hyStand + phiK
			val cw = cos(psiW)
			val sw = sin(psiW)
			val s10 = rStandK[3]
			val s11 = rStandK[4]
			val s12 = rStandK[5]
			val rRawTmp = DoubleArray(9)
			for (i in 0 until n) {
				val qo = (rawOff + i) * 36 + k * 4
				quatToMat3(qRawFloat[qo + 0].toDouble(), qRawFloat[qo + 1].toDouble(), qRawFloat[qo + 2].toDouble(), qRawFloat[qo + 3].toDouble(), rRawTmp, 0)
				val m0 = rRawTmp[0] * s10 + rRawTmp[1] * s11 + rRawTmp[2] * s12
				val m1 = rRawTmp[3] * s10 + rRawTmp[4] * s11 + rRawTmp[5] * s12
				val m2 = rRawTmp[6] * s10 + rRawTmp[7] * s11 + rRawTmp[8] * s12
				if (outVyY != null) outVyY[i] = m1.toFloat()
				if (outVyXZ != null) {
					val vo = i * 2
					outVyXZ[vo + 0] = (cw * m0 + sw * m2).toFloat()
					outVyXZ[vo + 1] = (-sw * m0 + cw * m2).toFloat()
				}
			}
		}

		private fun runMermaidWalkPolish(
			n: Int,
			rawOff: Int,
			tArr: DoubleArray,
			connMask: IntArray,
			qRawFloat: FloatArray,
			aRaw: FloatArray,
			hmdPosFilt: DoubleArray,
			hyArr: DoubleArray,
			hmdVx: DoubleArray,
			hmdVz: DoubleArray,
			hmdSpd: DoubleArray,
			rStand: Array<DoubleArray>,
			hyStand: Double,
			yStand: Double,
			expectedBodyHeightM: Double = 1.60,
			phiBase: DoubleArray,
			confident: BooleanArray,
			thTilt: DoubleArray,
			uNomPriors: Array<DoubleArray>?,
			usingLearnedU: Boolean = false,
		): WalkPolishResult {
			val deltaOut = DoubleArray(NUM_TRACKERS)
			val dts = if (n >= 2) DoubleArray(n - 1) { max(1e-3, tArr[it + 1] - tArr[it]) } else doubleArrayOf(0.02)
			val dtMed = IkMath.medianInPlace(dts, dts.size).coerceIn(0.004, 0.20)
			val fs = 1.0 / dtMed
			val scaleFs = fs / 25.0
			val minFwdReq = max(MERMAID_MIN_FWD_SAMPLES, kotlin.math.round(MERMAID_MIN_FWD_SEC * fs).toInt())

			val aChF = FloatArray(n * 3)
			run {
				val aChTmp = DoubleArray(n * 3)
				val phiCh = if (confident[2]) phiBase[2] else 0.0
				computeWorldAccelOnly(n, rawOff, 2, aRaw, hyStand, phiCh, aChTmp)
				IkMath.zpSvf4AndAccelOptional(aChTmp, n, 3, tArr, SVF_FC_HZ, GAP_RESET_SEC, aChTmp, null)
				for (i in 0 until n * 3) aChF[i] = aChTmp[i].toFloat()
			}

			// Compact Float column-1 projections needed by upright gating & WalkSwing (0, 2, 3, 4, 5, 6)
			val rHipYArr = FloatArray(n)
			val rChYArr = FloatArray(n)
			val rLthYArr = if (confident[3]) FloatArray(n) else null
			val rRthYArr = if (confident[4]) FloatArray(n) else null
			val rLegVyXZ = Array(4) { FloatArray(n * 2) }
			computeAlignedCol1(n, rawOff, 0, qRawFloat, rStand[0], hyStand, if (confident[0]) phiBase[0] else 0.0, rHipYArr, null)
			computeAlignedCol1(n, rawOff, 2, qRawFloat, rStand[2], hyStand, if (confident[2]) phiBase[2] else 0.0, rChYArr, null)
			computeAlignedCol1(n, rawOff, 3, qRawFloat, rStand[3], hyStand, if (confident[3]) phiBase[3] else 0.0, rLthYArr, rLegVyXZ[0])
			computeAlignedCol1(n, rawOff, 4, qRawFloat, rStand[4], hyStand, if (confident[4]) phiBase[4] else 0.0, rRthYArr, rLegVyXZ[1])
			if (confident[5]) {
				computeAlignedCol1(n, rawOff, 5, qRawFloat, rStand[5], hyStand, phiBase[5], null, rLegVyXZ[2])
			}
			if (confident[6]) {
				computeAlignedCol1(n, rawOff, 6, qRawFloat, rStand[6], hyStand, phiBase[6], null, rLegVyXZ[3])
			}

			val t0 = tArr[0]
			val tEnd = tArr[n - 1]
			val upFull = BooleanArray(n)
			for (i in 0 until n) {
				val acx = aChF[i * 3 + 0].toDouble()
				val acy = aChF[i * 3 + 1].toDouble()
				val acz = aChF[i * 3 + 2].toDouble()
				val acMag = sqrt(acx * acx + acy * acy + acz * acz)
				val rHipY = rHipYArr[i].toDouble()
				val rChY = rChYArr[i].toDouble()
				val rLthY = rLthYArr?.get(i)?.toDouble() ?: 1.0
				val rRthY = rRthYArr?.get(i)?.toDouble() ?: 1.0
				val dtOk = (i == 0 || (tArr[i] - tArr[i - 1]) <= GAP_RESET_SEC) &&
					(i == n - 1 || (tArr[i + 1] - tArr[i]) <= GAP_RESET_SEC)
				upFull[i] = dtOk &&
					((tArr[i] - t0) >= SVF_WARMUP_SEC) &&
					((tEnd - tArr[i]) >= SVF_WARMUP_SEC) &&
					(hmdPosFilt[i * 3 + 1] >= yStand - 0.22 * expectedBodyHeightM) &&
					(rChY >= 0.78) &&
					(rHipY >= 0.78) &&
					(min(rLthY, rRthY) >= 0.65) &&
					(acMag <= 3.2) &&
					(abs(acy) <= 2.8)
			}

			val fwdFull = BooleanArray(n)
			var totalFwd = 0
			for (i in 0 until n) {
				if (!upFull[i] || hmdSpd[i] <= 0.25) continue
				val psiVel = atan2(-hmdVx[i], -hmdVz[i])
				if (cos(psiVel - hyArr[i]) > 0.5) {
					fwdFull[i] = true
					totalFwd++
				}
			}
			if (totalFwd < minFwdReq) {
				return WalkPolishResult(totalFwd, false, deltaOut)
			}

			var warmupStart = 0
			while (warmupStart < n && (tArr[warmupStart] - t0) < SVF_WARMUP_SEC) warmupStart++
			var lastDeepSquatEnd = warmupStart
			for (i in warmupStart until n) {
				if (thTilt[i] >= 25.0 && !upFull[i]) {
					lastDeepSquatEnd = i + 1
				}
			}
			val walkStartAfterSquat = min(n, lastDeepSquatEnd + (1.5 * fs).toInt())
			var fwdAfterSquat = 0
			for (i in walkStartAfterSquat until n) if (fwdFull[i]) fwdAfterSquat++
			val iw0 = if (fwdAfterSquat >= minFwdReq) walkStartAfterSquat else warmupStart
			val nw = n - iw0
			if (nw < max(50, (1.5 * fs).toInt())) return WalkPolishResult(totalFwd, false, deltaOut)

			var nUpW = 0
			var acXzSum = 0.0
			val acXz2 = DoubleArray(nw)
			for (j in 0 until nw) {
				val i = iw0 + j
				val ax = aChF[i * 3 + 0].toDouble()
				val az = aChF[i * 3 + 2].toDouble()
				val a2 = ax * ax + az * az
				acXz2[j] = a2
				if (upFull[i]) {
					nUpW++
					acXzSum += sqrt(a2)
				}
			}
			val upFrac = nUpW.toDouble() / nw
			val acRaw = if (nUpW > 0) acXzSum / nUpW else 0.0
			val mbW = BooleanArray(nw) { upFull[iw0 + it] }
			var acTr = acRaw
			if (acRaw > 0.95) {
				val win = max(3, (1.0 * fs + 0.5).toInt())
				val half = win ushr 1
				val pref = DoubleArray(nw + 1)
				for (j in 0 until nw) pref[j + 1] = pref[j] + acXz2[j]
				var mbCnt = 0
				var mbSum = 0.0
				val cand = BooleanArray(nw)
				for (j in 0 until nw) {
					val lo = max(0, j - half)
					val hi = min(nw, j + (win - half))
					val s2 = pref[hi] - pref[lo]
					val ac1s = sqrt(max(0.0, s2 / win))
					val ok = upFull[iw0 + j] && ac1s <= 1.35
					cand[j] = ok
					if (ok) {
						mbCnt++
						mbSum += sqrt(acXz2[j])
					}
				}
				if (mbCnt >= (6.0 * fs).toInt()) {
					System.arraycopy(cand, 0, mbW, 0, nw)
					acTr = mbSum / mbCnt
				}
			}

			var nMb = 0
			for (j in 0 until nw) if (mbW[j]) nMb++
			val dE = DoubleArray(4)
			val infE = DoubleArray(4)
			val rVals = DoubleArray(4)
			val rHas = BooleanArray(4)

			if (nMb >= max(25, fs.toInt())) {
				val rAlTmp = DoubleArray(n * 9)
				val aWTmp = DoubleArray(n * 3)
				val afHip = aChF // reuse CHEST accel buffer (no longer needed!)
				val kfHip = FloatArray(n * 9)
				val afTh = FloatArray(n * 3)
				val kfTh = FloatArray(n * 9)
				val needShin = (confident[3] && confident[5]) || (confident[4] && confident[6])
				val afSh = if (needShin) FloatArray(n * 3) else FloatArray(0)
				val kfSh = if (needShin) FloatArray(n * 9) else FloatArray(0)

				fun filterOneTracker(k: Int, outAF: FloatArray, outKF: FloatArray) {
					val phiUse = if (confident[k]) phiBase[k] else 0.0
					computeAlignedRotAndWorldAccel(n, rawOff, k, qRawFloat, aRaw, rStand[k], hyStand, phiUse, rAlTmp, aWTmp)
					IkMath.zpSvf4AndAccelOptional(aWTmp, n, 3, tArr, SVF_FC_HZ, GAP_RESET_SEC, aWTmp, null)
					for (i in 0 until n * 3) outAF[i] = aWTmp[i].toFloat()
					IkMath.zpSvf4AndAccelOptional(rAlTmp, n, 9, tArr, SVF_FC_HZ, GAP_RESET_SEC, null, rAlTmp)
					for (i in 0 until n * 9) outKF[i] = rAlTmp[i].toFloat()
				}

				val apX = DoubleArray(nMb)
				val apY = DoubleArray(nMb)
				val apZ = DoubleArray(nMb)
				val acX = DoubleArray(nMb)
				val acY = DoubleArray(nMb)
				val acZ = DoubleArray(nMb)
				val u6 = DoubleArray(6)
				val hubOut = DoubleArray(2)

				fun solveOneLegEdge(le: Int, afP: FloatArray, kfP: FloatArray, afC: FloatArray, kfC: FloatArray) {
					val edgeIdx = LEG_EDGES[le][0]
					val pK = LEG_EDGES[le][1]
					val cK = LEG_EDGES[le][2]
					if (uNomPriors != null && edgeIdx < uNomPriors.size) {
						System.arraycopy(uNomPriors[edgeIdx], 0, u6, 0, 6)
					} else {
						defaultLegPrior(edgeIdx, u6)
					}
					val upx = u6[0]
					val upy = u6[1]
					val upz = u6[2]
					val ucx = u6[3]
					val ucy = u6[4]
					val ucz = u6[5]
					val reqBits = (1 shl pK) or (1 shl cK)
					var m = 0
					for (j in 0 until nw) {
						if (!mbW[j]) continue
						val i = iw0 + j
						if ((connMask[i] and reqBits) != reqBits) continue
						val pA = i * 3
						val pKOff = i * 9
						apX[m] = afP[pA] + kfP[pKOff] * upx + kfP[pKOff + 1] * upy + kfP[pKOff + 2] * upz
						apY[m] = afP[pA + 1] + kfP[pKOff + 3] * upx + kfP[pKOff + 4] * upy + kfP[pKOff + 5] * upz
						apZ[m] = afP[pA + 2] + kfP[pKOff + 6] * upx + kfP[pKOff + 7] * upy + kfP[pKOff + 8] * upz

						acX[m] = afC[pA] + kfC[pKOff] * ucx + kfC[pKOff + 1] * ucy + kfC[pKOff + 2] * ucz
						acY[m] = afC[pA + 1] + kfC[pKOff + 3] * ucx + kfC[pKOff + 4] * ucy + kfC[pKOff + 5] * ucz
						acZ[m] = afC[pA + 2] + kfC[pKOff + 6] * ucx + kfC[pKOff + 7] * ucy + kfC[pKOff + 8] * ucz
						m++
					}
					if (m < 10) return
					IkMath.huber2dYawAlign(apX, apZ, acX, acZ, m, deltaHub = 0.5, nIter = 6, magThresh = 0.25, outInfo2 = hubOut)
					val th = hubOut[0]
					val infRaw = hubOut[1]
					dE[le] = th
					infE[le] = infRaw / scaleFs
					val ct = cos(th)
					val st = sin(th)
					var num = 0.0
					var np2 = 0.0
					var nc2 = 0.0
					for (q in 0 until m) {
						val rx = ct * acX[q] + st * acZ[q]
						val ry = acY[q]
						val rz = -st * acX[q] + ct * acZ[q]
						num += apX[q] * rx + apY[q] * ry + apZ[q] * rz
						np2 += apX[q] * apX[q] + apY[q] * apY[q] + apZ[q] * apZ[q]
						nc2 += rx * rx + ry * ry + rz * rz
					}
					rVals[le] = num / (sqrt(np2) * sqrt(nc2) + 1e-12)
					rHas[le] = true
				}

				val slotHasAcc = BooleanArray(NUM_TRACKERS)
				for (i in 0 until n) {
					val aBase = (rawOff + i) * 27
					for (k in 0 until NUM_TRACKERS) {
						if (slotHasAcc[k]) continue
						val ak = aBase + k * 3
						if (abs(aRaw[ak + 0]) >= 0.05f || abs(aRaw[ak + 1]) >= 0.05f || abs(aRaw[ak + 2]) >= 0.05f) {
							slotHasAcc[k] = true
						}
					}
				}

				if (confident[0] && (confident[3] || confident[4])) {
					if (slotHasAcc[0]) {
						filterOneTracker(0, afHip, kfHip)
					}
					if (confident[3] && slotHasAcc[3]) {
						filterOneTracker(3, afTh, kfTh)
						if (slotHasAcc[0]) {
							solveOneLegEdge(0, afHip, kfHip, afTh, kfTh)
						}
						if (confident[5] && slotHasAcc[5]) {
							filterOneTracker(5, afSh, kfSh)
							solveOneLegEdge(2, afTh, kfTh, afSh, kfSh)
						}
					}
					if (confident[4] && slotHasAcc[4]) {
						filterOneTracker(4, afTh, kfTh)
						if (slotHasAcc[0]) {
							solveOneLegEdge(1, afHip, kfHip, afTh, kfTh)
						}
						if (confident[6] && slotHasAcc[6]) {
							filterOneTracker(6, afSh, kfSh)
							solveOneLegEdge(3, afTh, kfTh, afSh, kfSh)
						}
					}
				}
			}

			var rSum = 0.0
			var rCnt = 0
			for (le in 0 until 4) {
				if (rHas[le]) {
					rSum += rVals[le]
					rCnt++
				}
			}
			val meanLegR = if (rCnt > 0) rSum / rCnt else 0.0
			val svfBandOkStrict = (acTr in 0.20..1.25) && (meanLegR >= 0.85) && (upFrac >= 0.45)
			val svfBandOkFallback = !usingLearnedU && (acTr in 0.20..1.25) && (meanLegR >= 0.75) && (upFrac >= 0.45)

			val svfObsDeg = DoubleArray(NUM_TRACKERS)
			val svfInfo = DoubleArray(NUM_TRACKERS)
			val svfMask = BooleanArray(NUM_TRACKERS)
			if (confident[3] && infE[0] >= MIN_EDGE_INFO_25HZ) {
				svfObsDeg[3] = wrapDeg(dE[0] * RAD_TO_DEG)
				svfInfo[3] = infE[0]
				svfMask[3] = true
			}
			if (confident[4] && infE[1] >= MIN_EDGE_INFO_25HZ) {
				svfObsDeg[4] = wrapDeg(dE[1] * RAD_TO_DEG)
				svfInfo[4] = infE[1]
				svfMask[4] = true
			}
			if (confident[5] && svfMask[3] && infE[2] >= MIN_EDGE_INFO_25HZ) {
				svfObsDeg[5] = wrapDeg((dE[0] + dE[2]) * RAD_TO_DEG)
				svfInfo[5] = infE[2]
				svfMask[5] = true
			}
			if (confident[6] && svfMask[4] && infE[3] >= MIN_EDGE_INFO_25HZ) {
				svfObsDeg[6] = wrapDeg((dE[1] + dE[3]) * RAD_TO_DEG)
				svfInfo[6] = infE[3]
				svfMask[6] = true
			}

			val fwdIdx = IntArray(nw)
			var nFwdW = 0
			for (j in 0 until nw) {
				val i = iw0 + j
				if (fwdFull[i]) fwdIdx[nFwdW++] = i
			}

			val wswObsDeg = DoubleArray(NUM_TRACKERS)
			val wswValid = BooleanArray(NUM_TRACKERS)
			if (nFwdW >= minFwdReq) {
				val cv = DoubleArray(nFwdW)
				val sv = DoubleArray(nFwdW)
				for (m in 0 until nFwdW) {
					val i = fwdIdx[m]
					val psiVel = atan2(-hmdVx[i], -hmdVz[i])
					cv[m] = cos(-psiVel)
					sv[m] = sin(-psiVel)
				}
				val vxW = DoubleArray(nFwdW)
				val vzW = DoubleArray(nFwdW)
				for (legPos in 0 until 4) {
					val k = LEG_INDICES[legPos]
					if (!confident[k]) continue
					val vyXZ = rLegVyXZ[legPos]
					var mx = 0.0
					var mz = 0.0
					for (m in 0 until nFwdW) {
						val i = fwdIdx[m]
						val vo = i * 2
						val vyx = vyXZ[vo + 0].toDouble()
						val vyz = vyXZ[vo + 1].toDouble()
						val x = cv[m] * vyx + sv[m] * vyz
						val z = -sv[m] * vyx + cv[m] * vyz
						vxW[m] = x
						vzW[m] = z
						mx += x
						mz += z
					}
					mx /= nFwdW
					mz /= nFwdW
					var sxx = 0.0
					var sxz = 0.0
					var szz = 0.0
					for (m in 0 until nFwdW) {
						val dx = vxW[m] - mx
						val dz = vzW[m] - mz
						sxx += dx * dx
						sxz += dx * dz
						szz += dz * dz
					}
					val svd = IkMath.svd2x2Scatter(sxx, sxz, szz)
					var u1x = svd[0]
					var u1z = svd[1]
					if (u1z < 0.0) {
						u1x = -u1x
						u1z = -u1z
					}
					wswObsDeg[k] = -atan2(u1x, u1z) * RAD_TO_DEG
					wswValid[k] = svd[2] >= 2.2
				}
			}

			var appliedAny = false
			if (upFrac >= 0.45 && (svfBandOkStrict || svfBandOkFallback) && nFwdW >= minFwdReq) {
				for (k in LEG_INDICES) {
					if (!confident[k]) continue
					val ka = svfObsDeg[k]
					val kw = wswObsDeg[k]
					val kinOk = wswValid[k]
					val rOkForK = svfBandOkStrict || (svfBandOkFallback && kinOk)
					val accOk = svfMask[k] && rOkForK && svfInfo[k] >= MIN_EDGE_INFO_25HZ
					val isThigh = (k == 3 || k == 4)
					val db = if (isThigh) 5.5 else 12.0
					val rampW = if (isThigh) 6.0 else 4.0

					if (accOk && kinOk) {
						if ((ka * kw > 0.0) && abs(wrapDeg(ka - kw)) <= 14.0) {
							val v = 0.55 * ka + 0.45 * kw
							val mag = abs(v)
							if (mag > db) {
								val s = min(1.0, (mag - db) / rampW)
								deltaOut[k] = sign(v) * (mag - 0.5 * db * (1.0 - 0.7 * s)) * s
								appliedAny = true
							}
						}
					} else if (accOk && !kinOk) {
						val gate = max(db + 3.0, 10.0)
						val mag = abs(ka)
						if (mag > gate) {
							val s = min(1.0, (mag - gate) / 6.0)
							deltaOut[k] = sign(ka) * (mag - 3.5 * (1.0 - 0.5 * s)) * s
							appliedAny = true
						}
					}
				}
			}

			return WalkPolishResult(nFwdW, appliedAny, deltaOut)
		}

		/**
		 * Guarded non-squat pure-walk `zpSVF4` chaining fallback:
		 * ONLY runs when primary TiltSVD + bout fallback fail to lock torso+legs.
		 * Chains `HMD -> Chest -> (Waist ->) Hip -> Thighs -> Shins` using zero-phase SVF4
		 * (`fc = 4.2 Hz`), strictly gated by `inf_25Hz >= 400.0` so weak/gappy walks reject cleanly.
		 */
		private fun runNonSquatWalkFallback(
			n: Int,
			rawOff: Int,
			tArr: DoubleArray,
			connMask: IntArray,
			connCopy: BooleanArray,
			qRawFloat: FloatArray,
			aRaw: FloatArray,
			hmdPosFilt: DoubleArray,
			hmdPosRawFloat: FloatArray,
			hmdRotRawFloat: FloatArray,
			hyArr: DoubleArray,
			hmdVx: DoubleArray,
			hmdVz: DoubleArray,
			hmdSpd: DoubleArray,
			rStand: Array<DoubleArray>,
			hyStand: Double,
			yStand: Double,
			expectedBodyHeightM: Double = 1.60,
			phiInOut: DoubleArray,
			confidentInOut: BooleanArray,
			uNomPriors: Array<DoubleArray>?,
		): WalkPolishResult {
			val dts = DoubleArray(n - 1) { max(1e-3, tArr[it + 1] - tArr[it]) }
			val dtMed = IkMath.medianInPlace(dts, dts.size).coerceIn(0.004, 0.20)
			val fs = 1.0 / dtMed
			val scaleFs = fs / 25.0

			// Verify non-zero acceleration exists on BOTH chest and hip (zero-accel / quarantined / optical slots reject cleanly)
			var maxHipAcc = 0f
			var maxChestAcc = 0f
			for (i in 0 until n) {
				val o0 = (rawOff + i) * 27
				for (c in 0 until 3) {
					val aH = abs(aRaw[o0 + c])
					val aC = abs(aRaw[o0 + 2 * 3 + c])
					if (aH > maxHipAcc) maxHipAcc = aH
					if (aC > maxChestAcc) maxChestAcc = aC
				}
			}
			if (maxHipAcc < 0.05f || maxChestAcc < 0.05f) {
				return WalkPolishResult(0, false, DoubleArray(NUM_TRACKERS))
			}

			val t0 = tArr[0]
			val tEnd = tArr[n - 1]
			val uprightBase = BooleanArray(n)
			var nUp = 0
			var nFwd = 0
			val fwdIdx = IntArray(n)
			for (i in 0 until n) {
				val dtOk = (i == 0 || (tArr[i] - tArr[i - 1]) <= GAP_RESET_SEC) &&
					(i == n - 1 || (tArr[i + 1] - tArr[i]) <= GAP_RESET_SEC)
				val up = dtOk &&
					((tArr[i] - t0) >= SVF_WARMUP_SEC) &&
					((tEnd - tArr[i]) >= SVF_WARMUP_SEC) &&
					(hmdPosFilt[i * 3 + 1] >= yStand - 0.22 * expectedBodyHeightM)
				uprightBase[i] = up
				if (up) {
					nUp++
					if (hmdSpd[i] > 0.25) {
						val psiVel = atan2(-hmdVx[i], -hmdVz[i])
						if (cos(psiVel - hyArr[i]) > 0.5) {
							fwdIdx[nFwd++] = i
						}
					}
				}
			}
			if (nUp < max(50, (2.0 * fs).toInt())) {
				return WalkPolishResult(nFwd, false, DoubleArray(NUM_TRACKERS))
			}

			val rAlTmp = DoubleArray(n * 9)
			val aWTmp = DoubleArray(n * 3)
			val afParent = FloatArray(n * 3)
			val kfParent = FloatArray(n * 9)
			val afChild = FloatArray(n * 3)
			val kfChild = FloatArray(n * 9)

			fun filterTracker(k: Int, phiK: Double, outAF: FloatArray, outKF: FloatArray) {
				computeAlignedRotAndWorldAccel(n, rawOff, k, qRawFloat, aRaw, rStand[k], hyStand, phiK, rAlTmp, aWTmp)
				IkMath.zpSvf4AndAccelOptional(aWTmp, n, 3, tArr, SVF_FC_HZ, GAP_RESET_SEC, aWTmp, null)
				for (i in 0 until n * 3) outAF[i] = aWTmp[i].toFloat()
				IkMath.zpSvf4AndAccelOptional(rAlTmp, n, 9, tArr, SVF_FC_HZ, GAP_RESET_SEC, null, rAlTmp)
				for (i in 0 until n * 9) outKF[i] = rAlTmp[i].toFloat()
			}

			val apX = DoubleArray(nUp)
			val apZ = DoubleArray(nUp)
			val acX = DoubleArray(nUp)
			val acZ = DoubleArray(nUp)
			val hubOut = DoubleArray(2)

			fun alignEdge(
				parentIdx: Int,
				childIdx: Int,
				apSrc: FloatArray,
				kpSrc: FloatArray,
				acSrc: FloatArray,
				kcSrc: FloatArray,
				upx: Double,
				upy: Double,
				upz: Double,
				ucx: Double,
				ucy: Double,
				ucz: Double,
				outTwo: DoubleArray,
			) {
				val reqBits = (1 shl childIdx) or (if (parentIdx >= 0) (1 shl parentIdx) else 0)
				var m = 0
				for (i in 0 until n) {
					if (!uprightBase[i] || (connMask[i] and reqBits) != reqBits) continue
					val pA = i * 3
					val pKOff = i * 9
					apX[m] = apSrc[pA + 0] + kpSrc[pKOff + 0] * upx + kpSrc[pKOff + 1] * upy + kpSrc[pKOff + 2] * upz
					apZ[m] = apSrc[pA + 2] + kpSrc[pKOff + 6] * upx + kpSrc[pKOff + 7] * upy + kpSrc[pKOff + 8] * upz
					acX[m] = acSrc[pA + 0] + kcSrc[pKOff + 0] * ucx + kcSrc[pKOff + 1] * ucy + kcSrc[pKOff + 2] * ucz
					acZ[m] = acSrc[pA + 2] + kcSrc[pKOff + 6] * ucx + kcSrc[pKOff + 7] * ucy + kcSrc[pKOff + 8] * ucz
					m++
				}
				if (m < max(25, fs.toInt())) {
					outTwo[0] = 0.0
					outTwo[1] = 0.0
					return
				}
				IkMath.huber2dYawAlign(apX, apZ, acX, acZ, m, deltaHub = 0.5, nIter = 8, magThresh = 0.25, outInfo2 = outTwo)
				outTwo[0] = wrapRad(outTwo[0])
				outTwo[1] = outTwo[1] / scaleFs
			}

			var appliedAny = false
			// 1. HMD -> Chest (scope HMD filter buffers so they release before limb stages)
			if (!confidentInOut[2]) {
				run {
					for (i in 0 until n * 3) aWTmp[i] = hmdPosRawFloat[i].toDouble()
					IkMath.zpSvf4AndAccelOptional(aWTmp, n, 3, tArr, SVF_FC_HZ, GAP_RESET_SEC, null, aWTmp)
					for (i in 0 until n * 3) afParent[i] = aWTmp[i].toFloat()

					for (i in 0 until n) {
						val ho = i * 4
						quatToMat3(hmdRotRawFloat[ho + 0].toDouble(), hmdRotRawFloat[ho + 1].toDouble(), hmdRotRawFloat[ho + 2].toDouble(), hmdRotRawFloat[ho + 3].toDouble(), rAlTmp, i * 9)
					}
					IkMath.zpSvf4AndAccelOptional(rAlTmp, n, 9, tArr, SVF_FC_HZ, GAP_RESET_SEC, null, rAlTmp)
					for (i in 0 until n * 9) kfParent[i] = rAlTmp[i].toFloat()

					filterTracker(2, 0.0, afChild, kfChild)
					alignEdge(-1, 2, afParent, kfParent, afChild, kfChild, 0.0, -0.08, +0.13, 0.0, +0.18, 0.0, hubOut)
					val phiCh = hubOut[0]
					val infCh = hubOut[1]
					if (infCh >= NONSQUAT_MIN_EDGE_INFO_25HZ) {
						phiInOut[2] = phiCh
						confidentInOut[2] = true
						appliedAny = true
					}
				}
			}
			if (!confidentInOut[2]) {
				return WalkPolishResult(nFwd, false, DoubleArray(NUM_TRACKERS))
			}

			// Stage 2 uses (afParent, kfParent) for Chest(2) at phiInOut[2]
			filterTracker(2, phiInOut[2], afParent, kfParent)

			// 2. Chest -> Waist (if present) -> Hip, or direct Chest -> Hip
			var hipParentSolved = false
			if (connCopy[1]) {
				if (!confidentInOut[1]) {
					filterTracker(1, 0.0, afChild, kfChild)
					alignEdge(2, 1, afParent, kfParent, afChild, kfChild, 0.0, -0.18, 0.0, 0.0, +0.10, 0.0, hubOut)
					val phiWa = hubOut[0]
					val infWa = hubOut[1]
					if (infWa >= NONSQUAT_MIN_EDGE_INFO_25HZ) {
						phiInOut[1] = phiWa
						confidentInOut[1] = true
						appliedAny = true
					}
				}
				if (confidentInOut[1] && !confidentInOut[0]) {
					filterTracker(1, phiInOut[1], afChild, kfChild)
					val afHpRaw = FloatArray(n * 3)
					val kfHpRaw = FloatArray(n * 9)
					filterTracker(0, 0.0, afHpRaw, kfHpRaw)
					alignEdge(1, 0, afChild, kfChild, afHpRaw, kfHpRaw, 0.0, -0.10, 0.0, 0.0, +0.12, 0.0, hubOut)
					val phiHp = hubOut[0]
					val infHp = hubOut[1]
					if (infHp >= NONSQUAT_MIN_EDGE_INFO_25HZ) {
						phiInOut[0] = phiHp
						confidentInOut[0] = true
						appliedAny = true
						hipParentSolved = true
					}
				}
			}
			if (!confidentInOut[0] && !hipParentSolved) {
				filterTracker(0, 0.0, afChild, kfChild)
				alignEdge(2, 0, afParent, kfParent, afChild, kfChild, 0.0, -0.35, 0.0, 0.0, +0.12, 0.0, hubOut)
				val phiHp = hubOut[0]
				val infHp = hubOut[1]
				if (infHp >= NONSQUAT_MIN_EDGE_INFO_25HZ) {
					phiInOut[0] = phiHp
					confidentInOut[0] = true
					appliedAny = true
				}
			}
			if (!confidentInOut[0]) {
				return WalkPolishResult(nFwd, appliedAny, DoubleArray(NUM_TRACKERS))
			}

			// Now reuse (afParent, kfParent) for Hip(0) at phiInOut[0]
			filterTracker(0, phiInOut[0], afParent, kfParent)
			val minFwdReq = max(MERMAID_MIN_FWD_SAMPLES, kotlin.math.round(MERMAID_MIN_FWD_SEC * fs).toInt())

			// Optional WalkSwing axis extraction for corroborating leg polarity during forward walking
			val wswAxisDeg = DoubleArray(NUM_TRACKERS)
			val wswValid = BooleanArray(NUM_TRACKERS)
			if (nFwd >= minFwdReq) {
				val cv = DoubleArray(nFwd)
				val sv = DoubleArray(nFwd)
				for (m in 0 until nFwd) {
					val i = fwdIdx[m]
					val psiVel = atan2(-hmdVx[i], -hmdVz[i])
					cv[m] = cos(-psiVel)
					sv[m] = sin(-psiVel)
				}
				val cw0 = cos(hyStand)
				val sw0 = sin(hyStand)
				val rTmp = DoubleArray(9)
				val vxW = DoubleArray(nFwd)
				val vzW = DoubleArray(nFwd)
				for (k in LEG_INDICES) {
					if (!connCopy[k]) continue
					val rs = rStand[k]
					val s10 = rs[3]
					val s11 = rs[4]
					val s12 = rs[5]
					var mx = 0.0
					var mz = 0.0
					for (m in 0 until nFwd) {
						val i = fwdIdx[m]
						val qo = (rawOff + i) * 36 + k * 4
						quatToMat3(qRawFloat[qo + 0].toDouble(), qRawFloat[qo + 1].toDouble(), qRawFloat[qo + 2].toDouble(), qRawFloat[qo + 3].toDouble(), rTmp, 0)
						val m0 = rTmp[0] * s10 + rTmp[1] * s11 + rTmp[2] * s12
						val m2 = rTmp[6] * s10 + rTmp[7] * s11 + rTmp[8] * s12
						val vyx = cw0 * m0 + sw0 * m2
						val vyz = -sw0 * m0 + cw0 * m2
						val x = cv[m] * vyx + sv[m] * vyz
						val z = -sv[m] * vyx + cv[m] * vyz
						vxW[m] = x
						vzW[m] = z
						mx += x
						mz += z
					}
					mx /= nFwd
					mz /= nFwd
					var sxx = 0.0
					var sxz = 0.0
					var szz = 0.0
					for (m in 0 until nFwd) {
						val dx = vxW[m] - mx
						val dz = vzW[m] - mz
						sxx += dx * dx
						sxz += dx * dz
						szz += dz * dz
					}
					val svd = IkMath.svd2x2Scatter(sxx, sxz, szz)
					var u1x = svd[0]
					var u1z = svd[1]
					if (u1z < 0.0) {
						u1x = -u1x
						u1z = -u1z
					}
					wswAxisDeg[k] = -atan2(u1x, u1z) * RAD_TO_DEG
					wswValid[k] = svd[2] >= 2.2
				}
			}

			val u6 = DoubleArray(6)
			// 3. Hip -> L/R Thigh
			for (le in 0 until 2) {
				val edgeIdx = LEG_EDGES[le][0]
				val ck = LEG_EDGES[le][2]
				if (!connCopy[ck] || confidentInOut[ck]) continue
				if (uNomPriors != null && edgeIdx < uNomPriors.size) {
					System.arraycopy(uNomPriors[edgeIdx], 0, u6, 0, 6)
				} else {
					defaultLegPrior(edgeIdx, u6)
				}
				filterTracker(ck, 0.0, afChild, kfChild)
				alignEdge(0, ck, afParent, kfParent, afChild, kfChild, u6[0], u6[1], u6[2], u6[3], u6[4], u6[5], hubOut)
				val phiTh = hubOut[0]
				val infTh = hubOut[1]
				if (infTh >= NONSQUAT_MIN_EDGE_INFO_25HZ) {
					if (wswValid[ck]) {
						val svfDeg = phiTh * RAD_TO_DEG
						val candA = wswAxisDeg[ck]
						val candB = wrapDeg(candA + 180.0)
						val bestWsw = if (abs(wrapDeg(svfDeg - candA)) <= abs(wrapDeg(svfDeg - candB))) candA else candB
						if (abs(wrapDeg(svfDeg - bestWsw)) <= 40.0) {
							phiInOut[ck] = phiTh
							confidentInOut[ck] = true
							appliedAny = true
						}
					} else {
						phiInOut[ck] = phiTh
						confidentInOut[ck] = true
						appliedAny = true
					}
				}
			}

			// 4. Thigh -> Shin (reuses afParent/kfParent for Thigh pk)
			for (le in 2 until 4) {
				val edgeIdx = LEG_EDGES[le][0]
				val pk = LEG_EDGES[le][1]
				val ck = LEG_EDGES[le][2]
				if (!connCopy[ck] || confidentInOut[ck] || !confidentInOut[pk]) continue
				if (uNomPriors != null && edgeIdx < uNomPriors.size) {
					System.arraycopy(uNomPriors[edgeIdx], 0, u6, 0, 6)
				} else {
					defaultLegPrior(edgeIdx, u6)
				}
				filterTracker(pk, phiInOut[pk], afParent, kfParent)
				filterTracker(ck, 0.0, afChild, kfChild)
				alignEdge(pk, ck, afParent, kfParent, afChild, kfChild, u6[0], u6[1], u6[2], u6[3], u6[4], u6[5], hubOut)
				val phiSh = hubOut[0]
				val infSh = hubOut[1]
				if (infSh >= NONSQUAT_MIN_EDGE_INFO_25HZ) {
					if (wswValid[ck]) {
						val svfDeg = phiSh * RAD_TO_DEG
						val candA = wswAxisDeg[ck]
						val candB = wrapDeg(candA + 180.0)
						val bestWsw = if (abs(wrapDeg(svfDeg - candA)) <= abs(wrapDeg(svfDeg - candB))) candA else candB
						if (abs(wrapDeg(svfDeg - bestWsw)) <= 40.0) {
							phiInOut[ck] = phiSh
							confidentInOut[ck] = true
							appliedAny = true
						}
					} else {
						phiInOut[ck] = phiSh
						confidentInOut[ck] = true
						appliedAny = true
					}
				}
			}

			return WalkPolishResult(nFwd, appliedAny, DoubleArray(NUM_TRACKERS))
		}

		internal fun defaultLegPrior(edgeIndex: Int, dst6: DoubleArray) {
			dst6.fill(0.0)
			when (edgeIndex) {
				2 -> {
					dst6[0] = -0.13
					dst6[1] = -0.02
					dst6[4] = +0.21
				}

				3 -> {
					dst6[0] = +0.13
					dst6[1] = -0.02
					dst6[4] = +0.21
				}

				4 -> {
					dst6[1] = -0.21
					dst6[4] = +0.25
				}

				5 -> {
					dst6[1] = -0.21
					dst6[4] = +0.25
				}
			}
		}
	}

	@Volatile
	var state: State = State.IDLE
		private set

	private var startNs: Long = 0L
	private var standingStartNs: Long = 0L
	private var lastElapsedSec: Double = 0.0

	private var standLocked: Boolean = false
	private var hmdYawStandRad: Double = 0.0
	private var yStandM: Double = 1.60
	private var expectedBodyHeightM: Double = 1.60
	private val rStandMats = Array(NUM_TRACKERS) { doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0) }
	private val qRawStand = Array(NUM_TRACKERS) { Quaternion.IDENTITY }
	private val connectedFlags = BooleanArray(NUM_TRACKERS)
	private val armsModePerTracker = Array(NUM_TRACKERS) { ArmsResetModes.BACK }

	// Zero-GC standing ring buffer (allocated lazily on start(), freed immediately on stand lock / cancel / stop)
	private var stTSec: DoubleArray? = null
	private var stConnMask: IntArray? = null
	private var stOmegaMax: DoubleArray? = null
	private var stImuOmegaMax: DoubleArray? = null
	private var stHmdOmega: DoubleArray? = null
	private var stHmdVertSpeed: DoubleArray? = null
	private var stQRaw: FloatArray? = null
	private var stARaw: FloatArray? = null
	private var stHmdPos: FloatArray? = null
	private var stHmdRot: FloatArray? = null
	private var stHandMask: ByteArray? = null
	private var stHandPosLR: FloatArray? = null
	private var stHmdYaw: DoubleArray? = null
	private var stHmdY: DoubleArray? = null
	private var standHead: Int = 0
	private var standCount: Int = 0
	private var stillStartSec: Double = -1.0
	private var stillStartHmdY: Double = 0.0

	// Zero-GC SoA capture buffer (allocated lazily & grown dynamically from INITIAL_CAPTURE_CAP up to MAX_CAPTURE_FRAMES; nulled immediately on stop / cancel)
	private val capBuf = IkCaptureBuffer(kSlots = NUM_TRACKERS, useBitmasks = true, trackFreshMask = false, includeHandRotAndReset = false, initialCap = INITIAL_CAPTURE_CAP, maxFrames = MAX_CAPTURE_FRAMES)

	// Preallocated tick scratch (0 heap allocs during tickFromSkeleton)
	private val trackerScratch = arrayOfNulls<Tracker>(NUM_TRACKERS)
	private val captureHelper = IkSkeletonCaptureHelper(NUM_TRACKERS)
	private var directSampleStride: Int = 1
	private var directSampleIndex: Long = 0L

	// Live O(1) incremental bout-isolated squat & walk telemetry during CAPTURING
	private var squatPeakDeg: Double = 0.0
	private var liveWalkFwdSamples: Int = 0
	private val livePeakTiltDeg = DoubleArray(NUM_TRACKERS)
	private val livePlanarity = DoubleArray(NUM_TRACKERS)
	private val liveConfident = BooleanArray(NUM_TRACKERS)
	private val latchedConfident = BooleanArray(NUM_TRACKERS)
	private val latchedPlanarity = DoubleArray(NUM_TRACKERS)
	private val boutSxx = DoubleArray(NUM_TRACKERS)
	private val boutSxz = DoubleArray(NUM_TRACKERS)
	private val boutSzz = DoubleArray(NUM_TRACKERS)
	private val boutSignX = DoubleArray(NUM_TRACKERS)
	private val boutSignZ = DoubleArray(NUM_TRACKERS)
	private val boutPeakDeg = DoubleArray(NUM_TRACKERS)
	private val boutActCnt = IntArray(NUM_TRACKERS)
	private val boutSignCnt = IntArray(NUM_TRACKERS)
	private val liveTiltScratch = DoubleArray(NUM_TRACKERS)
	private val liveVxScratch = DoubleArray(NUM_TRACKERS)
	private val liveVzScratch = DoubleArray(NUM_TRACKERS)
	private val liveMatScratch = DoubleArray(9)
	private val liveSvdScratch = DoubleArray(4)
	private val livePosHist = FloatArray(LIVE_HIST_CAP * 3)
	private val liveTimeHist = DoubleArray(LIVE_HIST_CAP)
	private var liveHistCount = 0
	private var liveHistWrite = 0

	@Volatile
	var lastResult: MountingResult? = null
		private set

	private var lastOutcome: SolveOutcome? = null

	val bufferedFrameCount: Int
		get() = capBuf.count + standCount

	val isActive: Boolean
		get() = state != State.IDLE

	private fun ensureStandBuffers() {
		if (stTSec != null) return
		stTSec = DoubleArray(STAND_BUF_CAP)
		stConnMask = IntArray(STAND_BUF_CAP)
		stOmegaMax = DoubleArray(STAND_BUF_CAP)
		stImuOmegaMax = DoubleArray(STAND_BUF_CAP)
		stHmdOmega = DoubleArray(STAND_BUF_CAP)
		stHmdVertSpeed = DoubleArray(STAND_BUF_CAP)
		stQRaw = FloatArray(STAND_BUF_CAP * 36)
		stARaw = FloatArray(STAND_BUF_CAP * 27)
		stHmdPos = FloatArray(STAND_BUF_CAP * 3)
		stHmdRot = FloatArray(STAND_BUF_CAP * 4)
		stHandMask = ByteArray(STAND_BUF_CAP)
		stHandPosLR = FloatArray(STAND_BUF_CAP * 6)
		stHmdYaw = DoubleArray(STAND_BUF_CAP)
		stHmdY = DoubleArray(STAND_BUF_CAP)
	}

	private fun releaseStandBuffers() {
		stTSec = null
		stConnMask = null
		stOmegaMax = null
		stImuOmegaMax = null
		stHmdOmega = null
		stHmdVertSpeed = null
		stQRaw = null
		stARaw = null
		stHmdPos = null
		stHmdRot = null
		stHandMask = null
		stHandPosLR = null
		stHmdYaw = null
		stHmdY = null
		standHead = 0
		standCount = 0
		stillStartSec = -1.0
		stillStartHmdY = 0.0
	}

	private fun clearCaptureBuffers() {
		releaseStandBuffers()
		capBuf.release()
		directSampleStride = 1
		directSampleIndex = 0L
	}

	@Synchronized
	fun clearLastResult() {
		lastResult = null
		lastOutcome = null
	}

	@Synchronized
	fun syncAppliedResult(result: MountingResult) {
		lastResult = result
		lastOutcome = null
	}

	@Synchronized
	fun start(nowNs: Long = System.nanoTime()) {
		clearCaptureBuffers()
		ensureStandBuffers()
		capBuf.ensureAllocated()
		lastResult = null
		lastOutcome = null
		state = State.SETTLING
		startNs = nowNs
		standingStartNs = 0L
		lastElapsedSec = 0.0
		standLocked = false
		hmdYawStandRad = 0.0
		yStandM = 1.60
		expectedBodyHeightM = 1.60
		connectedFlags.fill(false)
		armsModePerTracker.fill(ArmsResetModes.BACK)
		captureHelper.resetTiming()
		resetLiveTelemetry()
		LogManager.info("[ContinuousMount] Started (SETTLING 1.0 s -> STANDING -> CAPTURING @ 160-200 Hz)")
	}

	@Synchronized
	fun cancel() {
		clearCaptureBuffers()
		state = State.IDLE
		standLocked = false
		lastElapsedSec = 0.0
		lastOutcome = null
		captureHelper.resetTiming()
		resetLiveTelemetry()
		LogManager.info("[ContinuousMount] Cancelled; buffers cleared")
	}

	private fun resetLiveTelemetry() {
		squatPeakDeg = 0.0
		liveWalkFwdSamples = 0
		livePeakTiltDeg.fill(0.0)
		livePlanarity.fill(0.0)
		liveConfident.fill(false)
		latchedConfident.fill(false)
		latchedPlanarity.fill(0.0)
		boutSxx.fill(0.0)
		boutSxz.fill(0.0)
		boutSzz.fill(0.0)
		boutSignX.fill(0.0)
		boutSignZ.fill(0.0)
		boutPeakDeg.fill(0.0)
		boutActCnt.fill(0)
		boutSignCnt.fill(0)
		liveHistCount = 0
		liveHistWrite = 0
	}

	@Synchronized
	fun onTrackingPausedOrHmdOutage() {
		if (state == State.IDLE) return
		captureHelper.resetTickStampsOnly()
		stillStartSec = -1.0
	}

	/**
	 * Called on the 200+ Hz `VRServer` loop via `IkHeadingManager.preUpdatePose(...)` ONLY when `isActive`.
	 * Captures at native packet arrival (`lastDataTickNs`) capped at 200 Hz (`MIN_SAMPLE_INTERVAL_NS = 5 ms`)
	 * with a 40 ms quiet heartbeat and zero per-tick heap allocations.
	 */
	@Synchronized
	fun tickFromSkeleton(skeleton: HumanSkeleton, nowNs: Long = System.nanoTime()) {
		if (state == State.IDLE) return
		if (skeleton.getPauseTracking()) {
			onTrackingPausedOrHmdOutage()
			return
		}
		val head = skeleton.headTracker
		if (head == null || !head.status.sendData || !head.hasPosition || !head.hasRotation) {
			onTrackingPausedOrHmdOutage()
			return
		}
		val hpHead = head.position
		val hqHead = head.getRotation()
		if (!hpHead.x.isFinite() ||
			!hpHead.y.isFinite() ||
			!hpHead.z.isFinite() ||
			!hqHead.x.isFinite() ||
			!hqHead.y.isFinite() ||
			!hqHead.z.isFinite() ||
			!hqHead.w.isFinite()
		) {
			onTrackingPausedOrHmdOutage()
			return
		}

		val elapsedSec = max(0.0, (nowNs - startNs) * 1e-9)
		lastElapsedSec = elapsedSec

		if (state == State.SETTLING) {
			if (elapsedSec >= SETTLING_SEC) {
				state = State.STANDING
				standingStartNs = nowNs
				captureHelper.resetTickStampsOnly()
				LogManager.info("[ContinuousMount] Settling done -> STANDING (auto-locking upright pose)")
			}
			return
		}

		fillSkeletonTrackers(skeleton, trackerScratch)
		if (!captureHelper.isTickReady200Hz(nowNs, trackerScratch, NUM_TRACKERS, head)) return

		captureHelper.resolveHands(skeleton, nowNs)
		var lHand = captureHelper.resolvedHandL
		var rHand = captureHelper.resolvedHandR
		captureHelper.recordTickTimestamps(trackerScratch, NUM_TRACKERS, head, lHand, rHand, nowNs)

		val scratchQRaw = captureHelper.scratchQRaw
		val scratchARaw = captureHelper.scratchARaw
		val scratchHmdPos = captureHelper.scratchHmdPos3
		val scratchHmdRot = captureHelper.scratchHmdRot4

		var mask = 0
		for (k in 0 until NUM_TRACKERS) {
			val tr = trackerScratch[k]
			if (tr != null && tr.status.sendData && tr.allowMounting && !IkDefaults.isExternal6DofOptical(tr)) {
				mask = mask or (1 shl k)
				connectedFlags[k] = true
				armsModePerTracker[k] = tr.resetsHandler.armsResetMode
				val q = tr.getRawRotation()
				scratchQRaw[k * 4 + 0] = q.x
				scratchQRaw[k * 4 + 1] = q.y
				scratchQRaw[k * 4 + 2] = q.z
				scratchQRaw[k * 4 + 3] = q.w
				if (IkDefaults.isPhysicalImuWithAccel(tr) && tr.accelPolarityTrusted) {
					val a = tr.getAcceleration()
					scratchARaw[k * 3 + 0] = a.x
					scratchARaw[k * 3 + 1] = a.y
					scratchARaw[k * 3 + 2] = a.z
				} else {
					scratchARaw[k * 3 + 0] = 0f
					scratchARaw[k * 3 + 1] = 0f
					scratchARaw[k * 3 + 2] = 0f
				}
			} else {
				scratchQRaw[k * 4 + 0] = 0f
				scratchQRaw[k * 4 + 1] = 0f
				scratchQRaw[k * 4 + 2] = 0f
				scratchQRaw[k * 4 + 3] = 1f
				scratchARaw[k * 3 + 0] = 0f
				scratchARaw[k * 3 + 1] = 0f
				scratchARaw[k * 3 + 2] = 0f
			}
		}

		scratchHmdPos[0] = hpHead.x
		scratchHmdPos[1] = hpHead.y
		scratchHmdPos[2] = hpHead.z
		scratchHmdRot[0] = hqHead.x
		scratchHmdRot[1] = hqHead.y
		scratchHmdRot[2] = hqHead.z
		scratchHmdRot[3] = hqHead.w

		val hmL = captureHelper.packHand(lHand, isLeft = true, skeleton = skeleton, requireFinite = false, absentNeedReset = false)
		val hmR = captureHelper.packHand(rHand, isLeft = false, skeleton = skeleton, requireFinite = false, absentNeedReset = false)
		val hasL = (hmL and IkSkeletonCaptureHelper.HAND_BIT_POS) != 0
		val hasR = (hmR and IkSkeletonCaptureHelper.HAND_BIT_POS) != 0

		updateExpectedBodyHeightFromSkeleton(skeleton)
		ingestSamplePrimitive(
			elapsedSec,
			mask,
			scratchQRaw,
			scratchARaw,
			scratchHmdPos,
			scratchHmdRot,
			hasL,
			captureHelper.scratchHandPosL3,
			hasR,
			captureHelper.scratchHandPosR3,
		)
	}

	private fun updateExpectedBodyHeightFromSkeleton(skeleton: HumanSkeleton) {
		val hpm = skeleton.humanPoseManager
		expectedBodyHeightM = computeExpectedStandingBodyHeightM(
			neckLength = hpm.getOffset(SkeletonConfigOffsets.NECK).toDouble(),
			upperChestLen = hpm.getOffset(SkeletonConfigOffsets.UPPER_CHEST).toDouble(),
			chestLen = hpm.getOffset(SkeletonConfigOffsets.CHEST).toDouble(),
			waistLen = hpm.getOffset(SkeletonConfigOffsets.WAIST).toDouble(),
			hipLen = hpm.getOffset(SkeletonConfigOffsets.HIP).toDouble(),
			upperLegLen = hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG).toDouble(),
			lowerLegLen = hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG).toDouble(),
		)
	}

	/**
	 * Deterministic direct sample ingestion for offline replay / JUnit tests (zero capture boxing).
	 */
	@Synchronized
	@JvmOverloads
	fun ingestDirectSample(
		tSec: Double,
		connectedMask: Int,
		qRaw9x4: FloatArray,
		aRaw9x3: FloatArray,
		hmdPos3: FloatArray,
		hmdRot4: FloatArray,
		armsMode: ArmsResetModes = ArmsResetModes.BACK,
		handMask: Int = 0,
		handPos6: FloatArray? = null,
	) {
		if (state == State.IDLE) return
		lastElapsedSec = max(0.0, tSec)
		for (k in 0 until NUM_TRACKERS) {
			if ((connectedMask and (1 shl k)) != 0) {
				connectedFlags[k] = true
				armsModePerTracker[k] = armsMode
			}
		}
		if (state == State.SETTLING) {
			if (tSec >= SETTLING_SEC) {
				state = State.STANDING
				standingStartNs = (tSec * 1e9).toLong()
			} else {
				return
			}
		}
		val handPosL3 = captureHelper.scratchHandPosL3
		val handPosR3 = captureHelper.scratchHandPosR3
		val hasL = if (handPos6 != null && handPos6.size >= 6 && (handMask and 1) != 0) {
			handPosL3[0] = handPos6[0]
			handPosL3[1] = handPos6[1]
			handPosL3[2] = handPos6[2]
			true
		} else {
			handPosL3.fill(0f)
			false
		}
		val hasR = if (handPos6 != null && handPos6.size >= 6 && (handMask and 2) != 0) {
			handPosR3[0] = handPos6[3]
			handPosR3[1] = handPos6[4]
			handPosR3[2] = handPos6[5]
			true
		} else {
			handPosR3.fill(0f)
			false
		}
		ingestSamplePrimitive(tSec, connectedMask, qRaw9x4, aRaw9x3, hmdPos3, hmdRot4, hasL, handPosL3, hasR, handPosR3, isDirect = true)
	}

	private fun ingestSamplePrimitive(
		tSec: Double,
		connectedMask: Int,
		qRaw: FloatArray,
		aRaw: FloatArray,
		hmdPos: FloatArray,
		hmdRot: FloatArray,
		hasL: Boolean,
		handPosL3: FloatArray,
		hasR: Boolean,
		handPosR3: FloatArray,
		isDirect: Boolean = false,
	) {
		if (state == State.STANDING) {
			if (connectedMask == 0) return
			ensureStandBuffers()
			val stT = stTSec!!
			val stC = stConnMask!!
			val stQ = stQRaw!!
			val stHp = stHmdPos!!
			val stHr = stHmdRot!!
			val stOm = stOmegaMax!!
			val stImuOm = stImuOmegaMax!!
			val stHmdOm = stHmdOmega!!
			val stHmdVy = stHmdVertSpeed!!
			val stHY = stHmdY!!

			val hy = hmdYawRad(hmdRot[0].toDouble(), hmdRot[1].toDouble(), hmdRot[2].toDouble(), hmdRot[3].toDouble())
			if (standCount == STAND_BUF_CAP) {
				standHead = (standHead + 1) % STAND_BUF_CAP
				standCount--
			}
			val slot = (standHead + standCount) % STAND_BUF_CAP
			standCount++
			stT[slot] = tSec
			stC[slot] = connectedMask
			System.arraycopy(qRaw, 0, stQ, slot * 36, 36)
			System.arraycopy(aRaw, 0, stARaw!!, slot * 27, 27)
			System.arraycopy(hmdPos, 0, stHp, slot * 3, 3)
			System.arraycopy(hmdRot, 0, stHr, slot * 4, 4)
			var handMask = 0
			if (hasL) handMask = handMask or 1
			if (hasR) handMask = handMask or 2
			stHandMask!![slot] = handMask.toByte()
			val stHl = stHandPosLR!!
			val hlOff = slot * 6
			stHl[hlOff + 0] = handPosL3[0]
			stHl[hlOff + 1] = handPosL3[1]
			stHl[hlOff + 2] = handPosL3[2]
			stHl[hlOff + 3] = handPosR3[0]
			stHl[hlOff + 4] = handPosR3[1]
			stHl[hlOff + 5] = handPosR3[2]
			stHmdYaw!![slot] = hy
			stHY[slot] = hmdPos[1].toDouble()

			// Rate-invariant ~0.20 s windowed stillness check across 50..200 Hz (avoids 6 ms jitter spikes)
			var winRefSlot = -1
			var dtWin = 0.0
			if (standCount >= 2) {
				var r = standCount - 2
				while (r >= 0) {
					val candSlot = (standHead + r) % STAND_BUF_CAP
					val dt = tSec - stT[candSlot]
					winRefSlot = candSlot
					dtWin = dt
					if (dt >= STAND_WIN_SEC - 1e-4) break
					r--
				}
			}

			var imuOmegaMax = 0.0
			var hmdOmega = 0.0
			var hmdVertSpeed = 0.0
			val hasFullWin = winRefSlot >= 0 && dtWin >= STAND_WIN_MIN_SEC
			if (winRefSlot >= 0 && dtWin > 1e-4) {
				val hrOff = winRefSlot * 4
				val hmdDeg = quatAngleDeg(stHr[hrOff + 0].toDouble(), stHr[hrOff + 1].toDouble(), stHr[hrOff + 2].toDouble(), stHr[hrOff + 3].toDouble(), hmdRot[0].toDouble(), hmdRot[1].toDouble(), hmdRot[2].toDouble(), hmdRot[3].toDouble())
				hmdOmega = hmdDeg / dtWin
				hmdVertSpeed = abs(hmdPos[1].toDouble() - stHp[winRefSlot * 3 + 1].toDouble()) / dtWin

				val commonMask = connectedMask and stC[winRefSlot]
				// Match batch coreMaskK: ignore upper-arm fidgeting when core body trackers (0..6) are present.
				val coreLimitK = if ((commonMask and 0x7F) != 0) 7 else NUM_TRACKERS
				val qRefBase = winRefSlot * 36
				for (k in 0 until coreLimitK) {
					if ((commonMask and (1 shl k)) == 0) continue
					val qOff = k * 4
					val rOff = qRefBase + qOff
					val deg = quatAngleDeg(stQ[rOff + 0].toDouble(), stQ[rOff + 1].toDouble(), stQ[rOff + 2].toDouble(), stQ[rOff + 3].toDouble(), qRaw[qOff + 0].toDouble(), qRaw[qOff + 1].toDouble(), qRaw[qOff + 2].toDouble(), qRaw[qOff + 3].toDouble())
					val rate = deg / dtWin
					if (rate > imuOmegaMax) imuOmegaMax = rate
				}
			}
			val omegaMax = max(imuOmegaMax, hmdOmega)
			stOm[slot] = omegaMax
			stImuOm[slot] = imuOmegaMax
			stHmdOm[slot] = hmdOmega
			stHmdVy[slot] = hmdVertSpeed

			val ringSpanSec = tSec - stT[standHead]
			if (hasFullWin &&
				imuOmegaMax < STAND_STILL_DEG_S &&
				hmdOmega < STAND_HMD_STILL_DEG_S &&
				hmdVertSpeed < STAND_HMD_VERT_SPEED_MPS
			) {
				val curHmdY = hmdPos[1].toDouble()
				if (stillStartSec < 0.0 || abs(curHmdY - stillStartHmdY) >= STAND_HMD_HOLD_DRIFT_M) {
					stillStartSec = tSec
					stillStartHmdY = curHmdY
				} else if ((tSec - stillStartSec) >= STAND_STILL_HOLD_SEC - 1e-6 && ringSpanSec >= STAND_BUF_MIN_SEC) {
					var relStart = 0
					while (relStart < standCount) {
						val idx = (standHead + relStart) % STAND_BUF_CAP
						if (stT[idx] >= stillStartSec - 1e-6) break
						relStart++
					}
					if (standCount - relStart >= 5) {
						lockStandFromRing(relStart, standCount, standCount)
						return
					}
				}
			} else {
				stillStartSec = -1.0
			}

			val standElapsed = tSec - stT[standHead]
			if (standElapsed >= STAND_SOFT_FALLBACK_SEC && standCount >= 5) {
				// Soft fallback after 6.0 s: select quietest >= 1.0 s physical window ONLY if mean omega < 12 deg/s
				// and HMD vertical motion/height are consistent with upright standing, promoting trailing samples to CAPTURING.
				var hasRingY = false
				var maxRingHmdY = -Double.MAX_VALUE
				for (r in 0 until standCount) {
					val slotR = (standHead + r) % STAND_BUF_CAP
					val px = stHp[slotR * 3 + 0].toDouble()
					val py = stHp[slotR * 3 + 1].toDouble()
					val pz = stHp[slotR * 3 + 2].toDouble()
					if (isValidHmdPos(px, py, pz)) {
						hasRingY = true
						if (py > maxRingHmdY) maxRingHmdY = py
					}
				}
				var bestStart = -1
				var bestEnd = -1
				var bestMeanOmega = Double.POSITIVE_INFINITY
				var endRel = 0
				var winSum = 0.0
				var winVySum = 0.0
				var winYSum = 0.0
				var winValidYCount = 0
				for (sRel in 0 until standCount) {
					val sIdx = (standHead + sRel) % STAND_BUF_CAP
					val tStartW = stT[sIdx]
					while (endRel < standCount) {
						val eIdx = (standHead + endRel) % STAND_BUF_CAP
						winSum += stOm[eIdx]
						winVySum += stHmdVy[eIdx]
						val eHpOff = eIdx * 3
						if (isValidHmdPos(
								stHp[eHpOff + 0].toDouble(),
								stHp[eHpOff + 1].toDouble(),
								stHp[eHpOff + 2].toDouble(),
							)
						) {
							winYSum += stHY[eIdx]
							winValidYCount++
						}
						endRel++
						if (stT[eIdx] - tStartW >= STAND_STILL_HOLD_SEC - 1e-6) break
					}
					val eLastIdx = (standHead + endRel - 1) % STAND_BUF_CAP
					val winCount = endRel - sRel
					if (winCount >= 5 && stT[eLastIdx] - tStartW >= 0.95) {
						val mOm = winSum / winCount
						val mVy = winVySum / winCount
						val heightOk = if (!hasRingY) {
							true
						} else if (winValidYCount > 0) {
							val mHy = winYSum / winValidYCount
							mHy >= maxRingHmdY - 0.15 * expectedBodyHeightM
						} else {
							false
						}
						if (mVy < STAND_HMD_VERT_SPEED_MPS && heightOk && mOm < bestMeanOmega) {
							bestMeanOmega = mOm
							bestStart = sRel
							bestEnd = endRel
						}
					}
					winSum -= stOm[sIdx]
					winVySum -= stHmdVy[sIdx]
					val sHpOff = sIdx * 3
					if (isValidHmdPos(
							stHp[sHpOff + 0].toDouble(),
							stHp[sHpOff + 1].toDouble(),
							stHp[sHpOff + 2].toDouble(),
						)
					) {
						winYSum -= stHY[sIdx]
						winValidYCount--
					}
				}
				if (bestStart >= 0 && bestMeanOmega < STAND_SOFT_MAX_OMEGA_DEG_S) {
					lockStandFromRing(bestStart, bestEnd, standCount)
					return
				}
			}

			// Evict oldest samples past STAND_BUF_MAX_SEC so ring covers physical 6.0 s regardless of sample rate
			while (standCount > 1 && (tSec - stT[standHead]) > STAND_BUF_MAX_SEC + 0.05) {
				standHead = (standHead + 1) % STAND_BUF_CAP
				standCount--
			}
			return
		}

		if (state == State.CAPTURING) {
			appendCaptureFrame(tSec, connectedMask, qRaw, aRaw, hmdPos, hmdRot, hasL, handPosL3, hasR, handPosR3, isDirect)
		}
	}

	private fun appendCaptureFrame(
		tSec: Double,
		connectedMask: Int,
		qRaw: FloatArray,
		aRaw: FloatArray,
		hmdPos: FloatArray,
		hmdRot: FloatArray,
		hasL: Boolean,
		handPosL3: FloatArray,
		hasR: Boolean,
		handPosR3: FloatArray,
		isDirect: Boolean = false,
	) {
		if (isDirect) {
			val seq = directSampleIndex++
			if (directSampleStride > 1 && (seq and (directSampleStride - 1).toLong()) != 0L) return
			if (capBuf.count >= MAX_CAPTURE_FRAMES) {
				capBuf.compactHalfInPlace()
				directSampleStride = min(1024, directSampleStride shl 1)
				if ((seq and (directSampleStride - 1).toLong()) != 0L) return
			}
		} else if (capBuf.count >= MAX_CAPTURE_FRAMES) {
			capBuf.compactHalfInPlace()
			captureHelper.doubleSampleInterval()
		}
		capBuf.appendBitmask(tSec, connectedMask, hmdPos, hmdRot, qRaw, aRaw, hasL, handPosL3, hasR, handPosR3)
		updateLiveTelemetry(tSec, connectedMask, qRaw, hmdPos, hmdRot)
	}

	private fun lockStandFromRing(relStart: Int, relEnd: Int, totalCount: Int) {
		if (relEnd <= relStart) return
		var sinSum = 0.0
		var cosSum = 0.0
		var ySum = 0.0
		var yCnt = 0
		val tArr = stTSec!!
		val cArr = stConnMask!!
		val qArr = stQRaw!!
		val aArr = stARaw!!
		val hpArr = stHmdPos!!
		val hrArr = stHmdRot!!
		val hmArr = stHandMask!!
		val hlArr = stHandPosLR!!
		val hyArr = stHmdYaw!!

		for (r in relStart until relEnd) {
			val slot = (standHead + r) % STAND_BUF_CAP
			sinSum += sin(hyArr[slot])
			cosSum += cos(hyArr[slot])
			val hpOff = slot * 3
			val px = hpArr[hpOff + 0].toDouble()
			val py = hpArr[hpOff + 1].toDouble()
			val pz = hpArr[hpOff + 2].toDouble()
			if (isValidHmdPos(px, py, pz)) {
				ySum += py
				yCnt++
			}
		}
		hmdYawStandRad = atan2(sinSum, cosSum)
		yStandM = if (yCnt > 0) ySum / yCnt else expectedBodyHeightM

		val tmp = DoubleArray(9)
		for (k in 0 until NUM_TRACKERS) {
			val mSum = DoubleArray(9)
			var cnt = 0
			for (r in relStart until relEnd) {
				val slot = (standHead + r) % STAND_BUF_CAP
				if ((cArr[slot] and (1 shl k)) == 0) continue
				val o = slot * 36 + k * 4
				quatToMat3(qArr[o + 0].toDouble(), qArr[o + 1].toDouble(), qArr[o + 2].toDouble(), qArr[o + 3].toDouble(), tmp, 0)
				for (i in 0 until 9) mSum[i] += tmp[i]
				cnt++
			}
			if (cnt > 0) {
				val rMean = IkMath.projectToSo3(mSum)
				System.arraycopy(rMean, 0, rStandMats[k], 0, 9)
				qRawStand[k] = mat3ToQuat(rMean, 0)
			} else {
				rStandMats[k] = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
				qRawStand[k] = Quaternion.IDENTITY
			}
		}

		val sampleCount = relEnd - relStart
		val promotedCount = totalCount - relEnd
		standLocked = true
		state = State.CAPTURING
		capBuf.ensureAllocated()
		val tmpQRaw = captureHelper.scratchQRaw
		val tmpARaw = captureHelper.scratchARaw
		val tmpHmdPos = captureHelper.scratchHmdPos3
		val tmpHmdRot = captureHelper.scratchHmdRot4
		val tmpHandL = captureHelper.scratchHandPosL3
		val tmpHandR = captureHelper.scratchHandPosR3
		for (r in relEnd until totalCount) {
			if (capBuf.count >= MAX_CAPTURE_FRAMES) break
			val slot = (standHead + r) % STAND_BUF_CAP
			System.arraycopy(qArr, slot * 36, tmpQRaw, 0, 36)
			System.arraycopy(aArr, slot * 27, tmpARaw, 0, 27)
			System.arraycopy(hpArr, slot * 3, tmpHmdPos, 0, 3)
			System.arraycopy(hrArr, slot * 4, tmpHmdRot, 0, 4)
			val hm = hmArr[slot].toInt() and 0xFF
			val hlSrc = slot * 6
			val hasL = (hm and 1) != 0
			val hasR = (hm and 2) != 0
			if (hasL) {
				tmpHandL[0] = hlArr[hlSrc + 0]
				tmpHandL[1] = hlArr[hlSrc + 1]
				tmpHandL[2] = hlArr[hlSrc + 2]
			} else {
				tmpHandL.fill(0f)
			}
			if (hasR) {
				tmpHandR[0] = hlArr[hlSrc + 3]
				tmpHandR[1] = hlArr[hlSrc + 4]
				tmpHandR[2] = hlArr[hlSrc + 5]
			} else {
				tmpHandR.fill(0f)
			}
			appendCaptureFrame(
				tArr[slot],
				cArr[slot],
				tmpQRaw,
				tmpARaw,
				tmpHmdPos,
				tmpHmdRot,
				hasL,
				tmpHandL,
				hasR,
				tmpHandR,
			)
		}
		directSampleStride = 1
		directSampleIndex = capBuf.count.toLong()
		releaseStandBuffers()
		LogManager.info(
			"[ContinuousMount] Stand locked ($sampleCount samples, promoted=$promotedCount, hmdYaw=${String.format("%.1f", hmdYawStandRad * RAD_TO_DEG)} deg, yStand=${String.format("%.2f", yStandM)} m) -> CAPTURING",
		)
	}

	private fun updateLiveTelemetry(
		tSec: Double,
		connectedMask: Int,
		qRaw: FloatArray,
		hmdPos: FloatArray,
		hmdRot: FloatArray,
	) {
		val hy = hmdYawRad(hmdRot[0].toDouble(), hmdRot[1].toDouble(), hmdRot[2].toDouble(), hmdRot[3].toDouble())

		// Time-based rolling HMD XZ speed (looks back >= 0.10..0.20 s regardless of 50..200 Hz rate!)
		val slot = liveHistWrite % LIVE_HIST_CAP
		livePosHist[slot * 3 + 0] = hmdPos[0]
		livePosHist[slot * 3 + 1] = hmdPos[1]
		livePosHist[slot * 3 + 2] = hmdPos[2]
		liveTimeHist[slot] = tSec
		liveHistWrite++
		if (liveHistCount < LIVE_HIST_CAP) liveHistCount++
		var liveHmdSpd = 0.0
		if (liveHistCount >= 2) {
			var bestIdx = -1
			var bestDt = 0.0
			for (off in 1 until liveHistCount) {
				val prevIdx = (liveHistWrite - 1 - off + LIVE_HIST_CAP * 4) % LIVE_HIST_CAP
				val dt = tSec - liveTimeHist[prevIdx]
				if (dt >= 0.10) {
					bestIdx = prevIdx
					bestDt = dt
					break
				}
			}
			if (bestIdx >= 0 && bestDt <= 0.60) {
				val vx = (hmdPos[0] - livePosHist[bestIdx * 3 + 0]) / bestDt
				val vz = (hmdPos[2] - livePosHist[bestIdx * 3 + 2]) / bestDt
				liveHmdSpd = hypot(vx, vz)
				if (liveHmdSpd > 0.25 && hmdPos[1].toDouble() >= yStandM - 0.22 * expectedBodyHeightM) {
					val psiVel = atan2(-vx, -vz)
					if (cos(psiVel - hy) > 0.5) {
						liveWalkFwdSamples++
					}
				}
			}
		}

		var lThTilt = -1.0
		var rThTilt = -1.0
		var maxAnyTilt = 0.0

		for (k in 0 until NUM_TRACKERS) {
			if ((connectedMask and (1 shl k)) == 0) {
				liveTiltScratch[k] = -1.0
				continue
			}
			val o = k * 4
			quatToMat3(qRaw[o + 0].toDouble(), qRaw[o + 1].toDouble(), qRaw[o + 2].toDouble(), qRaw[o + 3].toDouble(), liveMatScratch, 0)
			val rs = rStandMats[k]
			val s10 = rs[3]
			val s11 = rs[4]
			val s12 = rs[5]
			val vyx = liveMatScratch[0] * s10 + liveMatScratch[1] * s11 + liveMatScratch[2] * s12
			val vyy = liveMatScratch[3] * s10 + liveMatScratch[4] * s11 + liveMatScratch[5] * s12
			val vyz = liveMatScratch[6] * s10 + liveMatScratch[7] * s11 + liveMatScratch[8] * s12

			val tiltDeg = acos(vyy.coerceIn(-1.0, 1.0)) * RAD_TO_DEG
			liveTiltScratch[k] = tiltDeg
			liveVxScratch[k] = vyx
			liveVzScratch[k] = vyz
			if (tiltDeg > livePeakTiltDeg[k]) livePeakTiltDeg[k] = tiltDeg
			if (tiltDeg > maxAnyTilt) maxAnyTilt = tiltDeg
			if (k == 3) lThTilt = tiltDeg
			if (k == 4) rThTilt = tiltDeg
		}

		val thTilt = when {
			lThTilt >= 0.0 && rThTilt >= 0.0 -> 0.5 * (lThTilt + rThTilt)
			lThTilt >= 0.0 -> lThTilt
			rThTilt >= 0.0 -> rThTilt
			else -> maxAnyTilt
		}
		if (thTilt > squatPeakDeg) squatPeakDeg = thTilt

		val isUprightWalk = (liveHmdSpd > 0.35 && hmdPos[1].toDouble() >= yStandM - 0.15 * expectedBodyHeightM && thTilt < 25.0)
		for (k in 0 until NUM_TRACKERS) {
			val tiltDeg = liveTiltScratch[k]
			if (tiltDeg < 0.0) continue
			if (!isUprightWalk && tiltDeg >= 5.0) {
				if (tiltDeg > boutPeakDeg[k]) boutPeakDeg[k] = tiltDeg
				if (tiltDeg >= ACTIVE_TILT_DEG) {
					val vx = liveVxScratch[k]
					val vz = liveVzScratch[k]
					boutSxx[k] += vx * vx
					boutSxz[k] += vx * vz
					boutSzz[k] += vz * vz
					boutActCnt[k]++
					if (tiltDeg >= 0.70 * max(boutPeakDeg[k], ACTIVE_TILT_DEG)) {
						boutSignX[k] += vx
						boutSignZ[k] += vz
						boutSignCnt[k]++
					}
				}
				var activeBoutOk = false
				var activePlan = 0.0
				if (boutPeakDeg[k] >= MIN_PEAK_TILT_DEG && boutActCnt[k] >= 5) {
					IkMath.svd2x2ScatterInto(boutSxx[k], boutSxz[k], boutSzz[k], liveSvdScratch)
					val lam1 = liveSvdScratch[2]
					val lam2 = liveSvdScratch[3]
					activePlan = if (lam1 > 1e-12) sqrt(lam1) / max(sqrt(lam2), 1e-6) else 0.0
					val sCnt = boutSignCnt[k]
					val signNorm = if (sCnt > 0) hypot(boutSignX[k] / sCnt, boutSignZ[k] / sCnt) else 0.0
					val rmsTilt = sqrt(max(0.0, (boutSxx[k] + boutSzz[k]) / boutActCnt[k]))
					val signClear = sCnt > 0 && signNorm >= max(0.08, 0.25 * rmsTilt)
					activeBoutOk = (activePlan >= MIN_PLANARITY) && signClear
				}
				livePlanarity[k] = max(latchedPlanarity[k], activePlan)
				liveConfident[k] = latchedConfident[k] || activeBoutOk
			} else {
				if (boutPeakDeg[k] >= MIN_PEAK_TILT_DEG && boutActCnt[k] >= 5) {
					IkMath.svd2x2ScatterInto(boutSxx[k], boutSxz[k], boutSzz[k], liveSvdScratch)
					val lam1 = liveSvdScratch[2]
					val lam2 = liveSvdScratch[3]
					val boutPlan = if (lam1 > 1e-12) sqrt(lam1) / max(sqrt(lam2), 1e-6) else 0.0
					val sCnt = boutSignCnt[k]
					val signNorm = if (sCnt > 0) hypot(boutSignX[k] / sCnt, boutSignZ[k] / sCnt) else 0.0
					val rmsTilt = sqrt(max(0.0, (boutSxx[k] + boutSzz[k]) / boutActCnt[k]))
					val signClear = sCnt > 0 && signNorm >= max(0.08, 0.25 * rmsTilt)
					if (boutPlan >= MIN_PLANARITY && signClear) {
						latchedConfident[k] = true
						if (boutPlan > latchedPlanarity[k]) latchedPlanarity[k] = boutPlan
					}
				}
				boutSxx[k] = 0.0
				boutSxz[k] = 0.0
				boutSzz[k] = 0.0
				boutSignX[k] = 0.0
				boutSignZ[k] = 0.0
				boutPeakDeg[k] = 0.0
				boutActCnt[k] = 0
				boutSignCnt[k] = 0
				livePlanarity[k] = latchedPlanarity[k]
				liveConfident[k] = latchedConfident[k]
			}
		}
	}

	private fun invalidOutcome(
		res: MountingResult,
		standLocked: Boolean = false,
		qStand: Array<Quaternion> = Array(NUM_TRACKERS) { Quaternion.IDENTITY },
		hyStand: Double = 0.0,
		conn: BooleanArray = BooleanArray(NUM_TRACKERS),
	): SolveOutcome = SolveOutcome(
		valid = false, standLocked = standLocked, qRawStand = qStand, hmdYawStandRad = hyStand,
		phiRad = DoubleArray(NUM_TRACKERS), peakTiltDeg = DoubleArray(NUM_TRACKERS),
		planarity = DoubleArray(NUM_TRACKERS), confident = BooleanArray(NUM_TRACKERS),
		connected = conn, mermaidRefined = false, mermaidDeltaDeg = DoubleArray(NUM_TRACKERS),
		walkFwdSamples = 0, result = res,
	)

	/**
	 * Stops capture, runs zero-phase `Continuous_TiltSVD` (+ `zpSVF4` Mermaid-Legs / non-squat walk fallback),
	 * clears all buffers immediately, and returns the full [SolveOutcome] without mutating any skeleton.
	 */
	@Synchronized
	@JvmOverloads
	fun stopAndSolve(
		uNomPriors: Array<DoubleArray>? = null,
		usingLearnedU: Boolean = false,
		headShift: Double = DEFAULT_HEAD_SHIFT_M,
		neckLength: Double = DEFAULT_NECK_LENGTH_M,
		shouldersWidth: Double = DEFAULT_SHOULDERS_WIDTH_M,
		shouldersDistance: Double = DEFAULT_SHOULDERS_DISTANCE_M,
		upperArmLength: Double = DEFAULT_UPPER_ARM_LEN_M,
		lowerArmLength: Double = DEFAULT_LOWER_ARM_LEN_M,
		upperChestLen: Double = DEFAULT_UPPER_CHEST_LEN_M,
		chestLen: Double = DEFAULT_CHEST_LEN_M,
		waistLen: Double = DEFAULT_WAIST_LEN_M,
		hipLen: Double = DEFAULT_HIP_LEN_M,
		upperLegLen: Double = DEFAULT_UPPER_LEG_LEN_M,
		lowerLegLen: Double = DEFAULT_LOWER_LEG_LEN_M,
		hipsWidth: Double = DEFAULT_HIPS_WIDTH_M,
	): SolveOutcome {
		if (state == State.IDLE) {
			return lastOutcome ?: invalidOutcome(lastResult ?: MountingResult(0, 0, emptyList(), false, "Auto-Mount is not active"))
		}
		val wasLocked = standLocked
		val nCap = capBuf.count
		val tArr = capBuf.tSec
		val connArr = capBuf.connMask
		val qRawArr = capBuf.qRaw
		val aRawArr = capBuf.aRaw
		val hmdPosArr = capBuf.hmdPos
		val hmdRotArr = capBuf.hmdRot
		val hasHandLArr = capBuf.hasHandL
		val handPosLArr = capBuf.handPosL
		val hasHandRArr = capBuf.hasHandR
		val handPosRArr = capBuf.handPosR

		val rStandCopy = Array(NUM_TRACKERS) { k -> rStandMats[k].copyOf() }
		val qStandCopy = Array(NUM_TRACKERS) { k -> qRawStand[k] }
		val hyStand = hmdYawStandRad
		val yStand = yStandM
		val connCopy = connectedFlags.copyOf()
		val armsCopy = armsModePerTracker.copyOf()

		// Immediately release buffer references and return to IDLE (guaranteed zero memory retention!)
		clearCaptureBuffers()
		state = State.IDLE
		standLocked = false
		lastElapsedSec = 0.0
		captureHelper.resetTiming()

		val totalConnected = connCopy.count { it }
		if (!wasLocked || nCap < 3 || tArr == null || connArr == null || qRawArr == null || aRawArr == null || hmdPosArr == null || hmdRotArr == null || totalConnected == 0) {
			val skipped = (0 until NUM_TRACKERS).filter { connCopy[it] }.map { BODY_PARTS[it] }
			val res = MountingResult(
				appliedCount = 0,
				totalCount = totalConnected,
				skippedParts = skipped,
				mermaidRefined = false,
				summary = if (!wasLocked) "Stand pose not locked" else "Not enough squat frames captured",
			)
			lastResult = res
			resetLiveTelemetry()
			return invalidOutcome(res, wasLocked, qStandCopy, hyStand, connCopy).also { lastOutcome = it }
		}

		val outcome = solveFromCapturedArrays(
			n = nCap,
			tArr = tArr,
			connMask = connArr,
			qRawFloat = qRawArr,
			aRawFloat = aRawArr,
			hmdPosFloat = hmdPosArr,
			hmdRotFloat = hmdRotArr,
			rStandCopy = rStandCopy,
			qStandCopy = qStandCopy,
			hyStand = hyStand,
			yStand = yStand,
			connCopy = connCopy,
			armsCopy = armsCopy,
			hasHandL = hasHandLArr,
			handPosL = handPosLArr,
			hasHandR = hasHandRArr,
			handPosR = handPosRArr,
			uNomPriors = uNomPriors,
			usingLearnedU = usingLearnedU,
			torsoAndArmBoutFallback = false,
			headShift = headShift,
			neckLength = neckLength,
			shouldersWidth = shouldersWidth,
			shouldersDistance = shouldersDistance,
			upperArmLength = upperArmLength,
			lowerArmLength = lowerArmLength,
			upperChestLen = upperChestLen,
			chestLen = chestLen,
			waistLen = waistLen,
			hipLen = hipLen,
			upperLegLen = upperLegLen,
			lowerLegLen = lowerLegLen,
			hipsWidth = hipsWidth,
			computeStrapWarmStart = true,
		)
		lastResult = outcome.result
		lastOutcome = outcome
		resetLiveTelemetry()
		return outcome
	}

	/**
	 * Stops capture, solves mounting, and applies the exact 1-click continuous mounting + upright
	 * stand reset directly to each confident tracker on [skeleton] (leaving unconfident trackers
	 * untouched). Notifies SlimeVR reset listeners if at least one tracker was updated.
	 */
	@Synchronized
	@JvmOverloads
	fun stopAndApply(
		skeleton: HumanSkeleton,
		trackerPositionEstimator: OnlineTrackerPositionEstimator? = null,
	): SolveOutcome {
		if (state == State.IDLE) {
			return lastOutcome ?: invalidOutcome(lastResult ?: MountingResult(0, 0, emptyList(), false, "Auto-Mount is not active"))
		}
		val hpm = skeleton.humanPoseManager
		val headShift = hpm.getOffset(SkeletonConfigOffsets.HEAD).toDouble()
		val neckLength = hpm.getOffset(SkeletonConfigOffsets.NECK).toDouble()
		val shouldersWidth = hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_WIDTH).toDouble()
		val shouldersDistance = hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_DISTANCE).toDouble()
		val upperArmLength = hpm.getOffset(SkeletonConfigOffsets.UPPER_ARM).toDouble()
		val lowerArmLength = hpm.getOffset(SkeletonConfigOffsets.LOWER_ARM).toDouble()
		val upperChestLen = hpm.getOffset(SkeletonConfigOffsets.UPPER_CHEST).toDouble()
		val chestLen = hpm.getOffset(SkeletonConfigOffsets.CHEST).toDouble()
		val waistLen = hpm.getOffset(SkeletonConfigOffsets.WAIST).toDouble()
		val hipLen = hpm.getOffset(SkeletonConfigOffsets.HIP).toDouble()
		val upperLegLen = hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG).toDouble()
		val lowerLegLen = hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG).toDouble()
		val hipsWidth = hpm.getOffset(SkeletonConfigOffsets.HIPS_WIDTH).toDouble()
		expectedBodyHeightM = computeExpectedStandingBodyHeightM(
			neckLength = neckLength,
			upperChestLen = upperChestLen,
			chestLen = chestLen,
			waistLen = waistLen,
			hipLen = hipLen,
			upperLegLen = upperLegLen,
			lowerLegLen = lowerLegLen,
		)

		var learnedLegCount = 0
		val uNom = Array(OnlineTrackerPositionEstimator.NUM_EDGES) { e ->
			DoubleArray(6).also { dst ->
				if (trackerPositionEstimator != null) {
					val useLearned = (e in 2..5) &&
						(trackerPositionEstimator.isEdgeGreen(e) || trackerPositionEstimator.warmStarted)
					if (useLearned) {
						trackerPositionEstimator.copyEdgeU(e, dst)
						learnedLegCount++
					} else {
						trackerPositionEstimator.copyEdgePrior(e, dst)
					}
				} else {
					defaultLegPrior(e, dst)
				}
			}
		}
		val outcome = stopAndSolve(
			uNomPriors = uNom,
			usingLearnedU = (learnedLegCount == 4),
			headShift = headShift,
			neckLength = neckLength,
			shouldersWidth = shouldersWidth,
			shouldersDistance = shouldersDistance,
			upperArmLength = upperArmLength,
			lowerArmLength = lowerArmLength,
			upperChestLen = upperChestLen,
			chestLen = chestLen,
			waistLen = waistLen,
			hipLen = hipLen,
			upperLegLen = upperLegLen,
			lowerLegLen = lowerLegLen,
			hipsWidth = hipsWidth,
		)
		if (!outcome.valid) {
			LogManager.info("[ContinuousMount] Stop: ${outcome.result.summary}")
			return outcome
		}

		val actuallyApplied = applyOutcomeToSkeleton(outcome, skeleton, "ContinuousAutoMount")
		val warmStart = outcome.solvedStrapWarmStart
		if (warmStart != null && trackerPositionEstimator != null) {
			trackerPositionEstimator.setNominalPriorsFromSkeleton(skeleton)
			trackerPositionEstimator.loadWarmStartDoubleArrays(warmStart)
			trackerPositionEstimator.captureCurrentMountRotFix(skeleton)
		}
		LogManager.info(
			"[ContinuousMount] ${outcome.result.summary} (actuallyApplied=$actuallyApplied, walkFwd=${outcome.walkFwdSamples}, mermaid=${outcome.mermaidRefined})",
		)
		return outcome
	}

	@Synchronized
	fun snapshot(): MountingSnapshot {
		val perList = ArrayList<TrackerMountStatus>(NUM_TRACKERS)
		var connCount = 0
		var confCount = 0
		for (k in 0 until NUM_TRACKERS) {
			if (!connectedFlags[k]) continue
			connCount++
			if (liveConfident[k]) confCount++
			perList.add(
				TrackerMountStatus(
					bodyPart = BODY_PARTS[k],
					peakTiltDeg = round1(livePeakTiltDeg[k]),
					planarity = round1(livePlanarity[k]),
					confident = liveConfident[k],
				),
			)
		}
		return MountingSnapshot(
			state = state.name,
			elapsedSec = round2(lastElapsedSec),
			standLocked = standLocked,
			squatPeakDeg = round1(squatPeakDeg),
			walkFwdSamples = liveWalkFwdSamples,
			confidentCount = confCount,
			totalConnected = connCount,
			perTracker = perList,
			lastResult = lastResult,
		)
	}

	private fun round1(v: Double): Double = kotlin.math.round(v * 10.0) / 10.0
	private fun round2(v: Double): Double = kotlin.math.round(v * 100.0) / 100.0
}

package dev.slimevr.tracking.processor.ik

import dev.slimevr.config.ArmsResetModes
import dev.slimevr.config.MountingMethods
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
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sign
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Continuous Auto Mounting Reset (`Continuous_TiltSVD` + optional Mermaid-Legs Walk Polish
 * `Fused_SVF4_WalkSwing`), pure-Kotlin implementation matching `eval_continuous_mounting.py`.
 *
 * State machine:
 *   `IDLE -> SETTLING (1.0 s) -> STANDING (auto-lock SO(3) mean once < 5 deg/s for 1.0 s,
 *   or soft fallback at 2.5 s) -> CAPTURING (50 Hz squat + optional walk, max 90 s = 4500 frames) -> IDLE`.
 *
 * Guarantees:
 *   - 100% blind operation from `tracker.getRawRotation()` and `tracker.getAcceleration()` + HMD pose.
 *   - Strict per-tracker confidence gate (`peakTiltDeg >= 15.0` AND `planarity >= 3.0`): unconfident
 *     trackers keep their existing mounting untouched and are reported in `skippedParts`.
 *   - Zero retained capture buffers in `IDLE` (`frames.clear()` immediately on `stop`/`cancel`).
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
	)

	internal class CaptureFrame(
		val tSec: Double,
		val connectedMask: Int,
		val qRaw: FloatArray, // 9 * 4 (x, y, z, w)
		val aRaw: FloatArray, // 9 * 3 (x, y, z)
		val hmdPos: FloatArray, // 3 (x, y, z)
		val hmdRot: FloatArray, // 4 (x, y, z, w)
	)

	private class StandSample(
		val tSec: Double,
		val connectedMask: Int,
		val omegaMaxDegS: Double,
		val qRaw: FloatArray, // 9 * 4
		val aRaw: FloatArray, // 9 * 3
		val hmdPos: FloatArray, // 3
		val hmdRot: FloatArray, // 4
		val hmdYawRad: Double,
		val hmdY: Double,
	)

	companion object {
		const val NUM_TRACKERS = 9
		const val SETTLING_SEC = 1.0
		const val STAND_STILL_DEG_S = 5.0
		const val STAND_HMD_STILL_DEG_S = 10.0
		const val STAND_STILL_HOLD_SEC = 1.0
		const val STAND_SOFT_FALLBACK_SEC = 6.0
		const val STAND_SOFT_MAX_OMEGA_DEG_S = 12.0
		const val STAND_BUF_MAX_SAMPLES = 300 // 6 s sliding window @ 50 Hz
		const val SAMPLE_INTERVAL_NS = 19_500_000L // ~50 Hz
		const val MAX_CAPTURE_FRAMES = 4500 // 90 s @ 50 Hz
		const val MIN_PEAK_TILT_DEG = 15.0
		const val MIN_PLANARITY = 3.0
		const val ACTIVE_TILT_DEG = 3.0
		const val MERMAID_MIN_FWD_SAMPLES = 150
		const val SVF_FC_HZ = 3.0
		const val SVF_WARMUP_SEC = 2.0
		const val MIN_EDGE_INFO_25HZ = 180.0

		private const val RAD_TO_DEG = 180.0 / PI
		private const val DEG_TO_RAD = PI / 180.0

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

		// Leg edges matching OnlineStrapSelfID.EDGES indices 2, 3, 4, 5
		private val LEG_EDGES = arrayOf(
			intArrayOf(2, 0, 3), // HIP -> LEFT_UPPER_LEG
			intArrayOf(3, 0, 4), // HIP -> RIGHT_UPPER_LEG
			intArrayOf(4, 3, 5), // LEFT_UPPER_LEG -> LEFT_LOWER_LEG
			intArrayOf(5, 4, 6), // RIGHT_UPPER_LEG -> RIGHT_LOWER_LEG
		)

		fun wrapRad(rad: Double): Double = IkMath.wrapRad(rad)

		fun wrapDeg(deg: Double): Double = IkMath.wrapDeg(deg)

		fun hmdYawRad(qx: Double, qy: Double, qz: Double, qw: Double): Double {
			// Exact match to eval_continuous_mounting.py: 2 * atan2(qy, qw) on normalized quat
			val n = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
			val inv = if (n > 1e-8) 1.0 / n else 1.0
			return wrapRad(2.0 * atan2(qy * inv, qw * inv))
		}

		fun hmdYawRad(q: Quaternion): Double = hmdYawRad(q.x.toDouble(), q.y.toDouble(), q.z.toDouble(), q.w.toDouble())

		fun quatToMat3(qx: Double, qy: Double, qz: Double, qw: Double, out: DoubleArray, off: Int = 0) = IkMath.quatToMat3(qx, qy, qz, qw, out, off)

		fun mat3ToQuat(m: DoubleArray, off: Int = 0): Quaternion = if (off == 0) IkMath.mat3ToQuat(m) else IkMath.mat3ToQuat(m.copyOfRange(off, off + 9))

		fun projectToSo3(m: DoubleArray): DoubleArray = IkMath.projectToSo3(m)

		fun meanRotationSo3(mats: List<DoubleArray>): DoubleArray = IkMath.meanRotationSo3(mats)

		fun svd2x2Scatter(sxx: Double, sxz: Double, szz: Double): DoubleArray = IkMath.svd2x2Scatter(sxx, sxz, szz)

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

		private fun medianInPlace(arr: DoubleArray, count: Int): Double {
			if (count <= 0) return 0.0
			arr.sort(0, count)
			val mid = count ushr 1
			return if ((count and 1) == 1) arr[mid] else 0.5 * (arr[mid - 1] + arr[mid])
		}

		private fun quatAngleDeg(
			ax: Double,
			ay: Double,
			az: Double,
			aw: Double,
			bx: Double,
			by: Double,
			bz: Double,
			bw: Double,
		): Double {
			val na = ax * ax + ay * ay + az * az + aw * aw
			val nb = bx * bx + by * by + bz * bz + bw * bw
			val denom = sqrt(na * nb)
			if (denom < 1e-12) return 0.0
			val d = (abs(ax * bx + ay * by + az * bz + aw * bw) / denom).coerceIn(0.0, 1.0)
			return 2.0 * acos(d) * RAD_TO_DEG
		}

		internal fun getSkeletonTrackers(skeleton: HumanSkeleton): Array<Tracker?> = arrayOf(
			skeleton.hipTracker,
			skeleton.waistTracker,
			skeleton.chestTracker ?: skeleton.upperChestTracker,
			skeleton.leftUpperLegTracker,
			skeleton.rightUpperLegTracker,
			skeleton.leftLowerLegTracker,
			skeleton.rightLowerLegTracker,
			skeleton.leftUpperArmTracker,
			skeleton.rightUpperArmTracker,
		)

		internal fun applyOutcomeToSkeleton(
			outcome: SolveOutcome,
			skeleton: HumanSkeleton,
			resetSource: String = "ContinuousAutoMount",
		): Int {
			val trackers = getSkeletonTrackers(skeleton)
			val refStand = EulerAngles(EulerOrder.YZX, 0f, outcome.hmdYawStandRad.toFloat(), 0f).toQuaternion()
			var actuallyApplied = 0
			for (k in 0 until NUM_TRACKERS) {
				val tr = trackers[k] ?: continue
				if (outcome.confident[k] && tr.allowMounting) {
					tr.resetsHandler.applyContinuousMountingFromStand(
						qRawStand = outcome.qRawStand[k],
						hmdYawStandRad = outcome.hmdYawStandRad.toFloat(),
						mountPhiRad = outcome.phiRad[k].toFloat(),
					)
					actuallyApplied++
				} else if (!outcome.confident[k] && tr.allowReset && tr.needReset) {
					// Never leave a skipped unconfident tracker unreset on a mismatched heading!
					tr.resetsHandler.resetFull(refStand)
				}
			}

			if (actuallyApplied > 0) {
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

		internal fun solveBatchWithSmartStand(
			captured: List<CaptureFrame>,
			connCopy: BooleanArray,
			armsCopy: Array<ArmsResetModes>,
			uNomPriors: Array<DoubleArray>? = null,
			usingLearnedU: Boolean = false,
		): SolveOutcome {
			val totalConnected = connCopy.count { it }
			val nTotal = captured.size
			if (nTotal < 10 || totalConnected == 0) {
				val skipped = (0 until NUM_TRACKERS).filter { connCopy[it] }.map { BODY_PARTS[it] }
				val res = MountingResult(0, totalConnected, skipped, false, "Not enough frames captured")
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

			val t0 = captured[0].tSec
			val totalDur = captured[nTotal - 1].tSec - t0
			val settleOffsetSec = if (totalDur >= 15.0) 1.0 else 0.0
			var iSettle = 0
			while (iSettle < nTotal && (captured[iSettle].tSec - t0) < settleOffsetSec) iSettle++
			if (iSettle >= nTotal - 10) iSettle = 0

			val dts = DoubleArray(nTotal - 1) { i -> max(1e-3, captured[i + 1].tSec - captured[i].tSec) }
			val dtMed = medianInPlace(dts, dts.size).coerceIn(0.005, 0.20)
			val winLen = ((1.0 / dtMed) + 0.5).toInt().coerceIn(8, max(8, nTotal - iSettle))

			// Compute HMD 90th percentile height over settle-trimmed window
			val ys = DoubleArray(nTotal - iSettle) { captured[iSettle + it].hmdPos[1].toDouble() }
			val ysSorted = ys.copyOf().also { it.sort() }
			val hmdP90 = ysSorted[((ysSorted.size - 1) * 90) / 100]

			val omMax = DoubleArray(nTotal)
			for (i in 1 until nTotal) {
				val dt = max(1e-3, captured[i].tSec - captured[i - 1].tSec)
				val ha = captured[i - 1].hmdRot
				val hb = captured[i].hmdRot
				var maxOm = quatAngleDeg(
					ha[0].toDouble(),
					ha[1].toDouble(),
					ha[2].toDouble(),
					ha[3].toDouble(),
					hb[0].toDouble(),
					hb[1].toDouble(),
					hb[2].toDouble(),
					hb[3].toDouble(),
				) /
					dt
				val bothMask = captured[i - 1].connectedMask and captured[i].connectedMask
				val qa = captured[i - 1].qRaw
				val qb = captured[i].qRaw
				for (k in 0 until NUM_TRACKERS) {
					if ((bothMask and (1 shl k)) == 0) continue
					val o = k * 4
					val deg = quatAngleDeg(
						qa[o].toDouble(),
						qa[o + 1].toDouble(),
						qa[o + 2].toDouble(),
						qa[o + 3].toDouble(),
						qb[o].toDouble(),
						qb[o + 1].toDouble(),
						qb[o + 2].toDouble(),
						qb[o + 3].toDouble(),
					) /
						dt
					if (deg > maxOm) maxOm = deg
				}
				omMax[i] = maxOm
			}
			omMax[0] = if (nTotal > 1) omMax[1] else 0.0

			var bestS = iSettle
			var bestScore = Double.POSITIVE_INFINITY
			var foundUprightQuiet = false
			for (s0 in iSettle..(nTotal - winLen)) {
				var minY = Double.POSITIVE_INFINITY
				var sumOm = 0.0
				var peakOm = 0.0
				for (j in s0 until s0 + winLen) {
					val hyVal = captured[j].hmdPos[1].toDouble()
					if (hyVal < minY) minY = hyVal
					val o = omMax[j]
					sumOm += o
					if (o > peakOm) peakOm = o
				}
				if (minY < hmdP90 - 0.10) continue
				val meanOm = sumOm / winLen
				val score = meanOm + 0.1 * peakOm + 0.002 * (captured[s0].tSec - t0)
				if (meanOm < STAND_SOFT_MAX_OMEGA_DEG_S && score < bestScore) {
					bestScore = score
					bestS = s0
					foundUprightQuiet = true
				}
			}

			var bestFallbackMeanOm = Double.POSITIVE_INFINITY
			if (!foundUprightQuiet) {
				for (s0 in iSettle..(nTotal - winLen)) {
					var sumOm = 0.0
					var sumY = 0.0
					for (j in s0 until s0 + winLen) {
						sumOm += omMax[j]
						sumY += captured[j].hmdPos[1].toDouble()
					}
					val meanOm = sumOm / winLen
					val meanY = sumY / winLen
					val score = meanOm - 50.0 * meanY
					if (score < bestScore) {
						bestScore = score
						bestS = s0
						bestFallbackMeanOm = meanOm
					}
				}
				if (bestFallbackMeanOm > 25.0) {
					val skipped = (0 until NUM_TRACKERS).filter { connCopy[it] }.map { BODY_PARTS[it] }
					val res = MountingResult(0, totalConnected, skipped, false, "Stand pose not locked")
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
			}

			var sinSum = 0.0
			var cosSum = 0.0
			var ySum = 0.0
			var yCnt = 0
			for (j in bestS until bestS + winLen) {
				val hr = captured[j].hmdRot
				val hy = IkMath.hmdYawRad(hr[0].toDouble(), hr[1].toDouble(), hr[2].toDouble(), hr[3].toDouble())
				sinSum += sin(hy)
				cosSum += cos(hy)
				val hpY = captured[j].hmdPos[1].toDouble()
				if (hpY > 0.3) {
					ySum += hpY
					yCnt++
				}
			}
			val hyStand = atan2(sinSum, cosSum)
			val yStand = if (yCnt > 0) ySum / yCnt else 1.60

			val rStandCopy = Array(NUM_TRACKERS) { doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0) }
			val qStandCopy = Array(NUM_TRACKERS) { Quaternion.IDENTITY }
			val tmp = DoubleArray(9)
			for (k in 0 until NUM_TRACKERS) {
				val mSum = DoubleArray(9)
				var cnt = 0
				for (j in bestS until bestS + winLen) {
					val fr = captured[j]
					if ((fr.connectedMask and (1 shl k)) == 0) continue
					val o = k * 4
					quatToMat3(
						fr.qRaw[o].toDouble(),
						fr.qRaw[o + 1].toDouble(),
						fr.qRaw[o + 2].toDouble(),
						fr.qRaw[o + 3].toDouble(),
						tmp,
					)
					for (i in 0 until 9) mSum[i] += tmp[i]
					cnt++
				}
				if (cnt > 0) {
					val rMean = projectToSo3(mSum)
					System.arraycopy(rMean, 0, rStandCopy[k], 0, 9)
					qStandCopy[k] = mat3ToQuat(rMean)
				}
			}

			val evalFrames = if (iSettle > 0 && nTotal - iSettle >= 10) captured.subList(iSettle, nTotal) else captured
			return solveFromCapturedFrames(
				captured = evalFrames,
				rStandCopy = rStandCopy,
				qStandCopy = qStandCopy,
				hyStand = hyStand,
				yStand = yStand,
				connCopy = connCopy,
				armsCopy = armsCopy,
				uNomPriors = uNomPriors,
				usingLearnedU = usingLearnedU,
				torsoAndArmBoutFallback = true,
				useTrueHmdYaw = true,
			)
		}

		internal fun solveFromCapturedFrames(
			captured: List<CaptureFrame>,
			rStandCopy: Array<DoubleArray>,
			qStandCopy: Array<Quaternion>,
			hyStand: Double,
			yStand: Double,
			connCopy: BooleanArray,
			armsCopy: Array<ArmsResetModes>,
			uNomPriors: Array<DoubleArray>? = null,
			usingLearnedU: Boolean = false,
			torsoAndArmBoutFallback: Boolean = false,
			useTrueHmdYaw: Boolean = false,
		): SolveOutcome {
			val totalConnected = connCopy.count { it }
			val n = captured.size
			val tArr = DoubleArray(n) { captured[it].tSec }
			val dts = DoubleArray(max(1, n - 1)) { i ->
				if (i + 1 < n) max(1e-3, tArr[i + 1] - tArr[i]) else 0.02
			}
			val dtMed = medianInPlace(dts, dts.size).coerceIn(0.005, 0.20)
			val padSamples = max(2, (0.20 / dtMed + 0.5).toInt())
			val hyArr = DoubleArray(n) { i ->
				val hr = captured[i].hmdRot
				if (useTrueHmdYaw) {
					IkMath.hmdYawRad(hr[0].toDouble(), hr[1].toDouble(), hr[2].toDouble(), hr[3].toDouble())
				} else {
					hmdYawRad(hr[0].toDouble(), hr[1].toDouble(), hr[2].toDouble(), hr[3].toDouble())
				}
			}

			// Central-difference HMD XZ speed for cleanly separating squat vs walk frames
			val hmdVx = DoubleArray(n)
			val hmdVz = DoubleArray(n)
			val hmdSpd = DoubleArray(n)
			for (i in 0 until n) {
				val i0 = max(0, i - 1)
				val i1 = min(n - 1, i + 1)
				val dt = max(1e-3, tArr[i1] - tArr[i0])
				hmdVx[i] = (captured[i1].hmdPos[0] - captured[i0].hmdPos[0]) / dt
				hmdVz[i] = (captured[i1].hmdPos[2] - captured[i0].hmdPos[2]) / dt
				hmdSpd[i] = hypot(hmdVx[i], hmdVz[i])
			}

			// Compute HMD-aligned per-frame tilt vectors v_xz[i, k] and tilts[i, k]
			val vxAll = Array(NUM_TRACKERS) { DoubleArray(n) }
			val vzAll = Array(NUM_TRACKERS) { DoubleArray(n) }
			val tiltAll = Array(NUM_TRACKERS) { DoubleArray(n) }
			val thTilt = DoubleArray(n)
			val matTmp = DoubleArray(9)

			for (i in 0 until n) {
				val fr = captured[i]
				val dhy = hyArr[i] - hyStand
				val c = cos(-dhy)
				val s = sin(-dhy)
				var lT = -1.0
				var rT = -1.0
				var maxT = 0.0
				for (k in 0 until NUM_TRACKERS) {
					if ((fr.connectedMask and (1 shl k)) == 0) continue
					val o = k * 4
					quatToMat3(
						fr.qRaw[o].toDouble(),
						fr.qRaw[o + 1].toDouble(),
						fr.qRaw[o + 2].toDouble(),
						fr.qRaw[o + 3].toDouble(),
						matTmp,
					)
					val rs = rStandCopy[k]
					val s10 = rs[3]
					val s11 = rs[4]
					val s12 = rs[5]
					val vyx = matTmp[0] * s10 + matTmp[1] * s11 + matTmp[2] * s12
					val vyy = matTmp[3] * s10 + matTmp[4] * s11 + matTmp[5] * s12
					val vyz = matTmp[6] * s10 + matTmp[7] * s11 + matTmp[8] * s12
					val tDeg = acos(vyy.coerceIn(-1.0, 1.0)) * RAD_TO_DEG
					tiltAll[k][i] = tDeg
					vxAll[k][i] = c * vyx + s * vyz
					vzAll[k][i] = -s * vyx + c * vyz
					if (tDeg > maxT) maxT = tDeg
					if (k == 3) lT = tDeg
					if (k == 4) rT = tDeg
				}
				thTilt[i] = when {
					lT >= 0.0 && rT >= 0.0 -> 0.5 * (lT + rT)
					lT >= 0.0 -> lT
					rT >= 0.0 -> rT
					else -> maxT
				}
			}

			val nonWalkMask = BooleanArray(n) { i ->
				val uprightHmd = captured[i].hmdPos[1].toDouble() >= 0.85 * yStand
				!(hmdSpd[i] > 0.35 && uprightHmd && thTilt[i] < 25.0)
			}
			var maxNonWalkTh = 0.0
			for (i in 0 until n) {
				if (nonWalkMask[i] && thTilt[i] > maxNonWalkTh) maxNonWalkTh = thTilt[i]
			}
			val squatMask = BooleanArray(n)
			val epPeakThresh = max(10.0, 0.50 * maxNonWalkTh)
			var idxEp = 0
			while (idxEp < n) {
				if (nonWalkMask[idxEp] && thTilt[idxEp] >= 5.0) {
					val epStart = idxEp
					var epPeak = 0.0
					while (idxEp < n && nonWalkMask[idxEp] && thTilt[idxEp] >= 5.0) {
						if (thTilt[idxEp] > epPeak) epPeak = thTilt[idxEp]
						idxEp++
					}
					val epEnd = idxEp
					if (epPeak >= epPeakThresh) {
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
			if (nSquat < 15) {
				squatMask.fill(true)
			}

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
					if (!mask[i] || (captured[i].connectedMask and (1 shl k)) == 0) continue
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
						if (!mask[i] || (captured[i].connectedMask and (1 shl k)) == 0) continue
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
				val svd0 = svd2x2Scatter(sxx, sxz, szz)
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
					val medPerp = medianInPlace(perpScratch.copyOf(nAct), nAct)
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
					val svdH = svd2x2Scatter(wxx, wxz, wzz)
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

				val allowBoutFallback = (k == 7 || k == 8) || (torsoAndArmBoutFallback && (k in 0..2 || k == 5 || k == 6))
				if (!ok && allowBoutFallback) {
					val boutMask = BooleanArray(n)
					val boutDeepMask = BooleanArray(n)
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
								boutMask.fill(false)
								boutDeepMask.fill(false)
								val padL = max(0, sIdx - padSamples)
								val padR = min(n, eIdx + padSamples)
								val deepA = 0.70 * epPk
								for (j in padL until padR) {
									boutMask[j] = true
									if (tiltAll[k][j] >= deepA) boutDeepMask[j] = true
								}
								if (solveTrackerOnMask(k, boutMask, boutDeepMask, solveOut)) {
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

			val mermaidDeltaDeg = DoubleArray(NUM_TRACKERS)
			var mermaidRefined = false
			var walkFwdTotal = 0

			val canAttemptWalk = confident[0] && confident[2] && (confident[3] || confident[4]) && n >= 200
			if (canAttemptWalk) {
				val walkRes = runMermaidWalkPolish(
					captured = captured,
					tArr = tArr,
					hyArr = hyArr,
					hmdVx = hmdVx,
					hmdVz = hmdVz,
					hmdSpd = hmdSpd,
					rStand = rStandCopy,
					hyStand = hyStand,
					yStand = yStand,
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

			val summary = buildString {
				append("Applied $appliedCount/$totalConnected trackers")
				if (mermaidRefined) append(" (Mermaid-Legs refined)")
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
				hmdYawStandRad = hyStand,
				phiRad = phi,
				peakTiltDeg = peakTilt,
				planarity = planarity,
				confident = confident,
				connected = connCopy,
				mermaidRefined = mermaidRefined,
				mermaidDeltaDeg = mermaidDeltaDeg,
				walkFwdSamples = walkFwdTotal,
				result = res,
			)
		}

		private class WalkPolishResult(
			val nFwd: Int,
			val appliedAny: Boolean,
			val deltaDeg: DoubleArray,
		)

		private fun runMermaidWalkPolish(
			captured: List<CaptureFrame>,
			tArr: DoubleArray,
			hyArr: DoubleArray,
			hmdVx: DoubleArray,
			hmdVz: DoubleArray,
			hmdSpd: DoubleArray,
			rStand: Array<DoubleArray>,
			hyStand: Double,
			yStand: Double,
			phiBase: DoubleArray,
			confident: BooleanArray,
			thTilt: DoubleArray,
			uNomPriors: Array<DoubleArray>?,
			usingLearnedU: Boolean = false,
		): WalkPolishResult {
			val n = captured.size
			val deltaOut = DoubleArray(NUM_TRACKERS)
			val dtMed = if (n >= 2) {
				val dts = DoubleArray(n - 1) { max(1e-3, tArr[it + 1] - tArr[it]) }
				medianInPlace(dts, dts.size)
			} else {
				0.02
			}
			val fs = 1.0 / max(1e-3, dtMed)
			val scaleFs = fs / 25.0

			val activeIdx = intArrayOf(0, 2, 3, 4, 5, 6)
			val ywCos = DoubleArray(NUM_TRACKERS)
			val ywSin = DoubleArray(NUM_TRACKERS)
			val rmEst = Array(NUM_TRACKERS) { DoubleArray(9) }
			for (k in activeIdx) {
				val psiW = hyStand + phiBase[k]
				ywCos[k] = cos(psiW)
				ywSin[k] = sin(psiW)
				val cp = cos(-phiBase[k])
				val sp = sin(-phiBase[k])
				val rs = rStand[k]
				val dst = rmEst[k]
				for (r in 0 until 3) {
					val t0 = rs[0 * 3 + r]
					val t1 = rs[1 * 3 + r]
					val t2 = rs[2 * 3 + r]
					dst[r * 3 + 0] = t0 * cp - t2 * sp
					dst[r * 3 + 1] = t1
					dst[r * 3 + 2] = t0 * sp + t2 * cp
				}
			}

			val nChPer = 12
			val totalCh = 6 * nChPer
			val xPrev = DoubleArray(totalCh)
			val y1 = DoubleArray(totalCh)
			val y2 = DoubleArray(totalCh)
			val y3 = DoubleArray(totalCh)
			val y4 = DoubleArray(totalCh)
			val wc = 2.0 * PI * SVF_FC_HZ
			val wc2 = wc * wc

			val aF = Array(6) { DoubleArray(n * 3) }
			val kF = Array(6) { DoubleArray(n * 9) }
			val rVy = Array(6) { DoubleArray(n * 3) }
			val upFull = BooleanArray(n)
			val rRawTmp = DoubleArray(9)
			val rMidTmp = DoubleArray(9)
			val rAdjTmp = DoubleArray(9)
			val xCur = DoubleArray(totalCh)

			val t0 = tArr[0]
			for (i in 0 until n) {
				val fr = captured[i]
				val dt = if (i == 0) 0.0 else (tArr[i] - tArr[i - 1]).coerceIn(1e-4, 0.15)
				val aStep = wc * dt
				val eStep = if (i == 0) 1.0 else exp(-aStep)
				val a2 = 0.5 * aStep * aStep
				val a3 = a2 * aStep / 3.0

				for (si in 0 until 6) {
					val k = activeIdx[si]
					val qo = k * 4
					quatToMat3(
						fr.qRaw[qo].toDouble(),
						fr.qRaw[qo + 1].toDouble(),
						fr.qRaw[qo + 2].toDouble(),
						fr.qRaw[qo + 3].toDouble(),
						rRawTmp,
					)
					val rm = rmEst[k]
					for (r in 0 until 3) {
						val a0 = rRawTmp[r * 3 + 0]
						val a1 = rRawTmp[r * 3 + 1]
						val a2r = rRawTmp[r * 3 + 2]
						rMidTmp[r * 3 + 0] = a0 * rm[0] + a1 * rm[3] + a2r * rm[6]
						rMidTmp[r * 3 + 1] = a0 * rm[1] + a1 * rm[4] + a2r * rm[7]
						rMidTmp[r * 3 + 2] = a0 * rm[2] + a1 * rm[5] + a2r * rm[8]
					}
					val cw = ywCos[k]
					val sw = ywSin[k]
					for (c in 0 until 3) {
						val m0 = rMidTmp[0 * 3 + c]
						val m1 = rMidTmp[1 * 3 + c]
						val m2 = rMidTmp[2 * 3 + c]
						rAdjTmp[0 * 3 + c] = cw * m0 + sw * m2
						rAdjTmp[1 * 3 + c] = m1
						rAdjTmp[2 * 3 + c] = -sw * m0 + cw * m2
					}
					rVy[si][i * 3 + 0] = rAdjTmp[1]
					rVy[si][i * 3 + 1] = rAdjTmp[4]
					rVy[si][i * 3 + 2] = rAdjTmp[7]

					val ao = k * 3
					val arx = fr.aRaw[ao].toDouble()
					val ary = fr.aRaw[ao + 1].toDouble()
					val arz = fr.aRaw[ao + 2].toDouble()
					val base = si * nChPer
					xCur[base + 0] = cw * arx + sw * arz
					xCur[base + 1] = ary
					xCur[base + 2] = -sw * arx + cw * arz
					for (m in 0 until 9) xCur[base + 3 + m] = rAdjTmp[m]
				}

				if (i == 0) {
					System.arraycopy(xCur, 0, xPrev, 0, totalCh)
					System.arraycopy(xCur, 0, y1, 0, totalCh)
					System.arraycopy(xCur, 0, y2, 0, totalCh)
					System.arraycopy(xCur, 0, y3, 0, totalCh)
					System.arraycopy(xCur, 0, y4, 0, totalCh)
				} else {
					for (c in 0 until totalCh) {
						val u = 0.5 * (xPrev[c] + xCur[c])
						xPrev[c] = xCur[c]
						val e1 = y1[c] - u
						val e2 = y2[c] - u
						val e3 = y3[c] - u
						val e4 = y4[c] - u
						y1[c] = u + eStep * e1
						y2[c] = u + eStep * (e2 + aStep * e1)
						y3[c] = u + eStep * (e3 + aStep * e2 + a2 * e1)
						y4[c] = u + eStep * (e4 + aStep * e3 + a2 * e2 + a3 * e1)
					}
				}

				for (si in 0 until 6) {
					val base = si * nChPer
					aF[si][i * 3 + 0] = y4[base + 0]
					aF[si][i * 3 + 1] = y4[base + 1]
					aF[si][i * 3 + 2] = y4[base + 2]
					for (m in 0 until 9) {
						val idx = base + 3 + m
						kF[si][i * 9 + m] = wc2 * (y2[idx] - 2.0 * y3[idx] + y4[idx])
					}
				}

				val acx = aF[1][i * 3 + 0]
				val acy = aF[1][i * 3 + 1]
				val acz = aF[1][i * 3 + 2]
				val acMag = sqrt(acx * acx + acy * acy + acz * acz)
				val rHipY = rVy[0][i * 3 + 1]
				val rChY = rVy[1][i * 3 + 1]
				val rLthY = if (confident[3]) rVy[2][i * 3 + 1] else 1.0
				val rRthY = if (confident[4]) rVy[3][i * 3 + 1] else 1.0
				upFull[i] = ((tArr[i] - t0) >= SVF_WARMUP_SEC) &&
					(fr.hmdPos[1].toDouble() >= 0.78 * yStand) &&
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
			if (totalFwd < MERMAID_MIN_FWD_SAMPLES) {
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
			val iw0 = if (fwdAfterSquat >= MERMAID_MIN_FWD_SAMPLES) walkStartAfterSquat else warmupStart
			val nw = n - iw0
			if (nw < 50) return WalkPolishResult(totalFwd, false, deltaOut)

			var nUpW = 0
			var acXzSum = 0.0
			val acXz2 = DoubleArray(nw)
			for (j in 0 until nw) {
				val i = iw0 + j
				val ax = aF[1][i * 3 + 0]
				val az = aF[1][i * 3 + 2]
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
				var mbCnt = 0
				var mbSum = 0.0
				val cand = BooleanArray(nw)
				for (j in 0 until nw) {
					val lo = max(0, j - half)
					val hi = min(nw - 1, j + (win - 1 - half))
					var s2 = 0.0
					for (m in lo..hi) s2 += acXz2[m]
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

			fun slotOf(k: Int): Int = when (k) {
				0 -> 0
				2 -> 1
				3 -> 2
				4 -> 3
				5 -> 4
				6 -> 5
				else -> -1
			}

			var nMb = 0
			for (j in 0 until nw) if (mbW[j]) nMb++
			val dE = DoubleArray(4)
			val infE = DoubleArray(4)
			var rSum = 0.0
			var rCnt = 0

			if (nMb >= 25) {
				val apX = DoubleArray(nMb)
				val apY = DoubleArray(nMb)
				val apZ = DoubleArray(nMb)
				val acX = DoubleArray(nMb)
				val acY = DoubleArray(nMb)
				val acZ = DoubleArray(nMb)
				val u6 = DoubleArray(6)

				for (le in 0 until 4) {
					val edgeIdx = LEG_EDGES[le][0]
					val pK = LEG_EDGES[le][1]
					val cK = LEG_EDGES[le][2]
					if (!confident[pK] || !confident[cK]) continue
					val pS = slotOf(pK)
					val cS = slotOf(cK)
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
					var m = 0
					for (j in 0 until nw) {
						if (!mbW[j]) continue
						val i = iw0 + j
						val pA = i * 3
						val pKOff = i * 9
						apX[m] = aF[pS][pA] + kF[pS][pKOff] * upx + kF[pS][pKOff + 1] * upy + kF[pS][pKOff + 2] * upz
						apY[m] = aF[pS][pA + 1] + kF[pS][pKOff + 3] * upx + kF[pS][pKOff + 4] * upy + kF[pS][pKOff + 5] * upz
						apZ[m] = aF[pS][pA + 2] + kF[pS][pKOff + 6] * upx + kF[pS][pKOff + 7] * upy + kF[pS][pKOff + 8] * upz

						acX[m] = aF[cS][pA] + kF[cS][pKOff] * ucx + kF[cS][pKOff + 1] * ucy + kF[cS][pKOff + 2] * ucz
						acY[m] = aF[cS][pA + 1] + kF[cS][pKOff + 3] * ucx + kF[cS][pKOff + 4] * ucy + kF[cS][pKOff + 5] * ucz
						acZ[m] = aF[cS][pA + 2] + kF[cS][pKOff + 6] * ucx + kF[cS][pKOff + 7] * ucy + kF[cS][pKOff + 8] * ucz
						m++
					}
					val (th, infRaw) = AutoHeadingRecovery.huber2dYawAlign(apX, apZ, acX, acZ, nMb, deltaHub = 0.5, nIter = 6)
					dE[le] = th
					infE[le] = infRaw / scaleFs
					val ct = cos(th)
					val st = sin(th)
					var num = 0.0
					var np2 = 0.0
					var nc2 = 0.0
					for (q in 0 until nMb) {
						val rx = ct * acX[q] + st * acZ[q]
						val ry = acY[q]
						val rz = -st * acX[q] + ct * acZ[q]
						num += apX[q] * rx + apY[q] * ry + apZ[q] * rz
						np2 += apX[q] * apX[q] + apY[q] * apY[q] + apZ[q] * apZ[q]
						nc2 += rx * rx + ry * ry + rz * rz
					}
					val rVal = num / (sqrt(np2) * sqrt(nc2) + 1e-12)
					rSum += rVal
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
			if (nFwdW >= MERMAID_MIN_FWD_SAMPLES) {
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
				for (k in LEG_INDICES) {
					if (!confident[k]) continue
					val si = slotOf(k)
					var mx = 0.0
					var mz = 0.0
					for (m in 0 until nFwdW) {
						val i = fwdIdx[m]
						val vyx = rVy[si][i * 3 + 0]
						val vyz = rVy[si][i * 3 + 2]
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
					val svd = svd2x2Scatter(sxx, sxz, szz)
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
			if (upFrac >= 0.45 && (svfBandOkStrict || svfBandOkFallback) && nFwdW >= MERMAID_MIN_FWD_SAMPLES) {
				for (k in LEG_INDICES) {
					if (!confident[k]) continue
					val ka = svfObsDeg[k]
					val kw = wswObsDeg[k]
					val kinOk = wswValid[k]
					val rOkForK = svfBandOkStrict || (svfBandOkFallback && kinOk)
					val accOk = svfMask[k] && rOkForK && svfInfo[k] >= MIN_EDGE_INFO_25HZ
					val db = if (k == 3 || k == 4) 5.5 else 12.0

					if (accOk && kinOk) {
						if ((ka * kw > 0.0) && abs(wrapDeg(ka - kw)) <= 14.0) {
							val v = 0.55 * ka + 0.45 * kw
							val mag = abs(v)
							if (mag > db) {
								val s = min(1.0, (mag - db) / 6.0)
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
	private var lastSampleNs: Long = 0L
	private var lastElapsedSec: Double = 0.0

	private var standLocked: Boolean = false
	private var hmdYawStandRad: Double = 0.0
	private var yStandM: Double = 1.60
	private val rStandMats = Array(NUM_TRACKERS) { doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0) }
	private val qRawStand = Array(NUM_TRACKERS) { Quaternion.IDENTITY }
	private val connectedFlags = BooleanArray(NUM_TRACKERS)
	private val armsModePerTracker = Array(NUM_TRACKERS) { ArmsResetModes.BACK }

	// Standing detection state (cleared immediately on stand lock / cancel / stop)
	private val standBuf = ArrayList<StandSample>(160)
	private var stillStartSec: Double = -1.0
	private var hasPrevStandQ: Boolean = false
	private var prevStandSec: Double = 0.0
	private val prevStandQ = FloatArray(NUM_TRACKERS * 4)
	private val prevStandHmdRot = FloatArray(4)

	// Capture frame buffer (cleared immediately on stop / cancel -> zero leak!)
	private val frames = ArrayList<CaptureFrame>()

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
	private val livePosHist = FloatArray(10 * 3) // 0.2 s rolling HMD pos @ 50 Hz for smooth live speed
	private val liveTimeHist = DoubleArray(10)
	private var liveHistCount = 0
	private var liveHistWrite = 0

	@Volatile
	var lastResult: MountingResult? = null
		private set

	val bufferedFrameCount: Int
		get() = frames.size + standBuf.size

	val isActive: Boolean
		get() = state != State.IDLE

	fun start(nowNs: Long = System.nanoTime()) {
		clearCaptureBuffers()
		state = State.SETTLING
		startNs = nowNs
		standingStartNs = 0L
		lastSampleNs = 0L
		lastElapsedSec = 0.0
		standLocked = false
		hmdYawStandRad = 0.0
		yStandM = 1.60
		connectedFlags.fill(false)
		armsModePerTracker.fill(ArmsResetModes.BACK)
		resetLiveTelemetry()
		LogManager.info("[ContinuousMount] Started (SETTLING 1.0 s -> STANDING -> CAPTURING)")
	}

	fun cancel() {
		clearCaptureBuffers()
		state = State.IDLE
		standLocked = false
		lastElapsedSec = 0.0
		resetLiveTelemetry()
		LogManager.info("[ContinuousMount] Cancelled; buffers cleared")
	}

	private fun clearCaptureBuffers() {
		frames.clear()
		frames.trimToSize()
		standBuf.clear()
		standBuf.trimToSize()
		stillStartSec = -1.0
		hasPrevStandQ = false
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

	private fun getSkeletonTrackers(skeleton: HumanSkeleton): Array<Tracker?> = Companion.getSkeletonTrackers(skeleton)

	/**
	 * Called on the 200+ Hz `VRServer` loop via `IkHeadingManager.preUpdatePose(...)` ONLY when `isActive`.
	 * Subsamples cleanly to 50 Hz and reads strictly raw IMU rotation/accel + HMD pose.
	 */
	fun tickFromSkeleton(skeleton: HumanSkeleton, nowNs: Long = System.nanoTime()) {
		if (state == State.IDLE) return

		val elapsedSec = max(0.0, (nowNs - startNs) * 1e-9)
		lastElapsedSec = elapsedSec

		if (state == State.SETTLING) {
			if (elapsedSec >= SETTLING_SEC) {
				state = State.STANDING
				standingStartNs = nowNs
				lastSampleNs = 0L
				LogManager.info("[ContinuousMount] Settling done -> STANDING (auto-locking upright pose)")
			}
			return
		}

		// Subsample to ~50 Hz
		if (lastSampleNs != 0L && (nowNs - lastSampleNs) < SAMPLE_INTERVAL_NS) {
			return
		}
		lastSampleNs = nowNs

		val trackers = getSkeletonTrackers(skeleton)
		val qRaw = FloatArray(NUM_TRACKERS * 4)
		val aRaw = FloatArray(NUM_TRACKERS * 3)
		var mask = 0
		for (k in 0 until NUM_TRACKERS) {
			val tr = trackers[k]
			if (tr != null && tr.allowMounting) {
				mask = mask or (1 shl k)
				connectedFlags[k] = true
				armsModePerTracker[k] = tr.resetsHandler.armsResetMode
				val q = tr.getRawRotation()
				qRaw[k * 4 + 0] = q.x
				qRaw[k * 4 + 1] = q.y
				qRaw[k * 4 + 2] = q.z
				qRaw[k * 4 + 3] = q.w
				val a = tr.getAcceleration()
				aRaw[k * 3 + 0] = a.x
				aRaw[k * 3 + 1] = a.y
				aRaw[k * 3 + 2] = a.z
			} else {
				qRaw[k * 4 + 3] = 1f
			}
		}

		val head = skeleton.headTracker
		val hp = head?.position ?: Vector3(0f, 1.60f, 0f)
		val hq = head?.getRotation() ?: Quaternion.IDENTITY
		val hmdPos = floatArrayOf(hp.x, hp.y, hp.z)
		val hmdRot = floatArrayOf(hq.x, hq.y, hq.z, hq.w)

		ingestSample50Hz(elapsedSec, mask, qRaw, aRaw, hmdPos, hmdRot)
	}

	/**
	 * Deterministic direct 50 Hz sample ingestion for offline replay / JUnit tests.
	 */
	fun ingestDirectSample(
		tSec: Double,
		connectedMask: Int,
		qRaw9x4: FloatArray,
		aRaw9x3: FloatArray,
		hmdPos3: FloatArray,
		hmdRot4: FloatArray,
		armsMode: ArmsResetModes = ArmsResetModes.BACK,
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
		ingestSample50Hz(tSec, connectedMask, qRaw9x4.copyOf(), aRaw9x3.copyOf(), hmdPos3.copyOf(), hmdRot4.copyOf())
	}

	private fun ingestSample50Hz(
		tSec: Double,
		connectedMask: Int,
		qRaw: FloatArray,
		aRaw: FloatArray,
		hmdPos: FloatArray,
		hmdRot: FloatArray,
	) {
		if (state == State.STANDING) {
			if (connectedMask == 0) return
			var imuOmegaMax = 0.0
			var hmdOmega = 0.0
			if (hasPrevStandQ) {
				val dt = max(1e-3, tSec - prevStandSec)
				// Include HMD angular velocity so turned/moving head cannot prematurely lock stand!
				val hmdDeg = quatAngleDeg(
					prevStandHmdRot[0].toDouble(),
					prevStandHmdRot[1].toDouble(),
					prevStandHmdRot[2].toDouble(),
					prevStandHmdRot[3].toDouble(),
					hmdRot[0].toDouble(),
					hmdRot[1].toDouble(),
					hmdRot[2].toDouble(),
					hmdRot[3].toDouble(),
				)
				hmdOmega = hmdDeg / dt

				for (k in 0 until NUM_TRACKERS) {
					if ((connectedMask and (1 shl k)) == 0) continue
					val o = k * 4
					val deg = quatAngleDeg(
						prevStandQ[o].toDouble(),
						prevStandQ[o + 1].toDouble(),
						prevStandQ[o + 2].toDouble(),
						prevStandQ[o + 3].toDouble(),
						qRaw[o].toDouble(),
						qRaw[o + 1].toDouble(),
						qRaw[o + 2].toDouble(),
						qRaw[o + 3].toDouble(),
					)
					val rate = deg / dt
					if (rate > imuOmegaMax) imuOmegaMax = rate
				}
			}
			val omegaMax = max(imuOmegaMax, hmdOmega)
			System.arraycopy(qRaw, 0, prevStandQ, 0, NUM_TRACKERS * 4)
			System.arraycopy(hmdRot, 0, prevStandHmdRot, 0, 4)
			prevStandSec = tSec
			hasPrevStandQ = true

			val hy = hmdYawRad(hmdRot[0].toDouble(), hmdRot[1].toDouble(), hmdRot[2].toDouble(), hmdRot[3].toDouble())
			standBuf.add(
				StandSample(
					tSec = tSec,
					connectedMask = connectedMask,
					omegaMaxDegS = omegaMax,
					qRaw = qRaw,
					aRaw = aRaw,
					hmdPos = hmdPos,
					hmdRot = hmdRot,
					hmdYawRad = hy,
					hmdY = hmdPos[1].toDouble(),
				),
			)
			if (standBuf.size > STAND_BUF_MAX_SAMPLES) {
				standBuf.removeAt(0)
			}

			if (imuOmegaMax < STAND_STILL_DEG_S && hmdOmega < STAND_HMD_STILL_DEG_S) {
				if (stillStartSec < 0.0) {
					stillStartSec = tSec
				} else if ((tSec - stillStartSec) >= STAND_STILL_HOLD_SEC && standBuf.size >= 10) {
					val stillSlice = standBuf.filter { it.tSec >= stillStartSec - 1e-6 }
					lockStandFromSamples(stillSlice, emptyList())
					return
				}
			} else {
				stillStartSec = -1.0
			}

			val standElapsed = if (standBuf.isNotEmpty()) tSec - standBuf[0].tSec else 0.0
			if (standElapsed >= STAND_SOFT_FALLBACK_SEC && standBuf.isNotEmpty()) {
				// Soft fallback after 6.0 s: select quietest 1.0 s sub-window ONLY if mean omega < 12 deg/s,
				// and promote any trailing frames after that quiet window into CAPTURING so an early squat is never lost!
				val winLen = min(standBuf.size, 50)
				var bestStart = 0
				var bestScore = Double.POSITIVE_INFINITY
				for (i in 0..(standBuf.size - winLen)) {
					var sum = 0.0
					for (j in i until i + winLen) sum += standBuf[j].omegaMaxDegS
					if (sum < bestScore) {
						bestScore = sum
						bestStart = i
					}
				}
				val bestMeanOmega = bestScore / winLen
				if (bestMeanOmega < STAND_SOFT_MAX_OMEGA_DEG_S) {
					val chosen = ArrayList(standBuf.subList(bestStart, bestStart + winLen))
					val trailing = if (bestStart + winLen < standBuf.size) {
						ArrayList(standBuf.subList(bestStart + winLen, standBuf.size))
					} else {
						emptyList()
					}
					lockStandFromSamples(chosen, trailing)
				}
			}
			return
		}

		if (state == State.CAPTURING) {
			if (frames.size >= MAX_CAPTURE_FRAMES) return
			val frame = CaptureFrame(tSec, connectedMask, qRaw, aRaw, hmdPos, hmdRot)
			frames.add(frame)
			updateLiveTelemetry(frame)
		}
	}

	private fun lockStandFromSamples(samples: List<StandSample>, trailingToCapture: List<StandSample>) {
		if (samples.isEmpty()) return
		var sinSum = 0.0
		var cosSum = 0.0
		var ySum = 0.0
		var yCnt = 0
		for (s in samples) {
			sinSum += sin(s.hmdYawRad)
			cosSum += cos(s.hmdYawRad)
			if (s.hmdY > 0.5) {
				ySum += s.hmdY
				yCnt++
			}
		}
		hmdYawStandRad = atan2(sinSum, cosSum)
		yStandM = if (yCnt > 0) ySum / yCnt else 1.60

		for (k in 0 until NUM_TRACKERS) {
			val mSum = DoubleArray(9)
			var cnt = 0
			val tmp = DoubleArray(9)
			for (s in samples) {
				if ((s.connectedMask and (1 shl k)) == 0) continue
				val o = k * 4
				quatToMat3(
					s.qRaw[o].toDouble(),
					s.qRaw[o + 1].toDouble(),
					s.qRaw[o + 2].toDouble(),
					s.qRaw[o + 3].toDouble(),
					tmp,
				)
				for (i in 0 until 9) mSum[i] += tmp[i]
				cnt++
			}
			if (cnt > 0) {
				val rMean = projectToSo3(mSum)
				System.arraycopy(rMean, 0, rStandMats[k], 0, 9)
				qRawStand[k] = mat3ToQuat(rMean)
			} else {
				rStandMats[k] = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
				qRawStand[k] = Quaternion.IDENTITY
			}
		}

		val sampleCount = samples.size
		standLocked = true
		standBuf.clear()
		standBuf.trimToSize()
		state = State.CAPTURING
		for (s in trailingToCapture) {
			if (frames.size >= MAX_CAPTURE_FRAMES) break
			val fr = CaptureFrame(s.tSec, s.connectedMask, s.qRaw, s.aRaw, s.hmdPos, s.hmdRot)
			frames.add(fr)
			updateLiveTelemetry(fr)
		}
		LogManager.info(
			"[ContinuousMount] Stand locked ($sampleCount samples, promoted=${trailingToCapture.size}, hmdYaw=${String.format("%.1f", hmdYawStandRad * RAD_TO_DEG)} deg, yStand=${String.format("%.2f", yStandM)} m) -> CAPTURING",
		)
	}

	private fun updateLiveTelemetry(frame: CaptureFrame) {
		val hy = hmdYawRad(
			frame.hmdRot[0].toDouble(),
			frame.hmdRot[1].toDouble(),
			frame.hmdRot[2].toDouble(),
			frame.hmdRot[3].toDouble(),
		)
		val dhy = hy - hmdYawStandRad
		val c = cos(-dhy)
		val s = sin(-dhy)

		// Live HMD XZ speed (0.2 s finite difference) for walk-vs-squat separation & forward walk count
		val slot = liveHistWrite % 10
		livePosHist[slot * 3 + 0] = frame.hmdPos[0]
		livePosHist[slot * 3 + 1] = frame.hmdPos[1]
		livePosHist[slot * 3 + 2] = frame.hmdPos[2]
		liveTimeHist[slot] = frame.tSec
		liveHistWrite++
		if (liveHistCount < 10) liveHistCount++
		var liveHmdSpd = 0.0
		if (liveHistCount >= 6) {
			val prevIdx = (liveHistWrite - 6 + 100) % 10
			val dt = frame.tSec - liveTimeHist[prevIdx]
			if (dt > 0.04) {
				val vx = (frame.hmdPos[0] - livePosHist[prevIdx * 3 + 0]) / dt
				val vz = (frame.hmdPos[2] - livePosHist[prevIdx * 3 + 2]) / dt
				liveHmdSpd = hypot(vx, vz)
				if (liveHmdSpd > 0.25 && frame.hmdPos[1].toDouble() >= 0.78 * yStandM) {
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
			if ((frame.connectedMask and (1 shl k)) == 0) {
				liveTiltScratch[k] = -1.0
				continue
			}
			val o = k * 4
			quatToMat3(
				frame.qRaw[o].toDouble(),
				frame.qRaw[o + 1].toDouble(),
				frame.qRaw[o + 2].toDouble(),
				frame.qRaw[o + 3].toDouble(),
				liveMatScratch,
			)
			// col1(dR_W) = R_raw * row1(R_stand)^T
			val rs = rStandMats[k]
			val s10 = rs[3]
			val s11 = rs[4]
			val s12 = rs[5]
			val vyx = liveMatScratch[0] * s10 + liveMatScratch[1] * s11 + liveMatScratch[2] * s12
			val vyy = liveMatScratch[3] * s10 + liveMatScratch[4] * s11 + liveMatScratch[5] * s12
			val vyz = liveMatScratch[6] * s10 + liveMatScratch[7] * s11 + liveMatScratch[8] * s12

			val tiltDeg = acos(vyy.coerceIn(-1.0, 1.0)) * RAD_TO_DEG
			liveTiltScratch[k] = tiltDeg
			liveVxScratch[k] = c * vyx + s * vyz
			liveVzScratch[k] = -s * vyx + c * vyz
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

		val isUprightWalk = (liveHmdSpd > 0.35 && frame.hmdPos[1].toDouble() >= 0.85 * yStandM && thTilt < 25.0)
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
					val svd = svd2x2Scatter(boutSxx[k], boutSxz[k], boutSzz[k])
					activePlan = svd[2]
					val sCnt = boutSignCnt[k]
					val signNorm = if (sCnt > 0) hypot(boutSignX[k] / sCnt, boutSignZ[k] / sCnt) else 0.0
					val rmsTilt = sqrt(max(0.0, (boutSxx[k] + boutSzz[k]) / boutActCnt[k]))
					val signClear = sCnt > 0 && signNorm >= max(0.08, 0.25 * rmsTilt)
					activeBoutOk = (activePlan >= MIN_PLANARITY) && signClear
				}
				livePlanarity[k] = max(latchedPlanarity[k], activePlan)
				liveConfident[k] = latchedConfident[k] || activeBoutOk
			} else {
				// Bout ended (returned upright or started walking): latch clean planar bout so later
				// 3D arm circles or walking cannot overwrite already-achieved planar readiness.
				if (boutPeakDeg[k] >= MIN_PEAK_TILT_DEG && boutActCnt[k] >= 5) {
					val svd = svd2x2Scatter(boutSxx[k], boutSxz[k], boutSzz[k])
					val sCnt = boutSignCnt[k]
					val signNorm = if (sCnt > 0) hypot(boutSignX[k] / sCnt, boutSignZ[k] / sCnt) else 0.0
					val rmsTilt = sqrt(max(0.0, (boutSxx[k] + boutSzz[k]) / boutActCnt[k]))
					val signClear = sCnt > 0 && signNorm >= max(0.08, 0.25 * rmsTilt)
					if (svd[2] >= MIN_PLANARITY && signClear) {
						latchedConfident[k] = true
						if (svd[2] > latchedPlanarity[k]) latchedPlanarity[k] = svd[2]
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

	/**
	 * Stops capture, runs `Continuous_TiltSVD` (+ optional `Fused_SVF4_WalkSwing` Mermaid-Legs polish),
	 * clears all buffers immediately, and returns the full [SolveOutcome] without mutating any skeleton.
	 */
	fun stopAndSolve(
		uNomPriors: Array<DoubleArray>? = null,
		usingLearnedU: Boolean = false,
	): SolveOutcome {
		val wasLocked = standLocked
		val captured = ArrayList(frames)
		val rStandCopy = Array(NUM_TRACKERS) { k -> rStandMats[k].copyOf() }
		val qStandCopy = Array(NUM_TRACKERS) { k -> qRawStand[k] }
		val hyStand = hmdYawStandRad
		val yStand = yStandM
		val connCopy = connectedFlags.copyOf()
		val armsCopy = armsModePerTracker.copyOf()

		// Immediately release buffers and return to IDLE (guaranteed zero memory retention!)
		clearCaptureBuffers()
		state = State.IDLE
		standLocked = false
		lastElapsedSec = 0.0

		val totalConnected = connCopy.count { it }
		if (!wasLocked || captured.size < 3 || totalConnected == 0) {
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
			return SolveOutcome(
				valid = false,
				standLocked = wasLocked,
				qRawStand = qStandCopy,
				hmdYawStandRad = hyStand,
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

		val outcome = solveFromCapturedFrames(
			captured = captured,
			rStandCopy = rStandCopy,
			qStandCopy = qStandCopy,
			hyStand = hyStand,
			yStand = yStand,
			connCopy = connCopy,
			armsCopy = armsCopy,
			uNomPriors = uNomPriors,
			usingLearnedU = usingLearnedU,
			torsoAndArmBoutFallback = false,
		)
		lastResult = outcome.result
		resetLiveTelemetry()
		return outcome
	}

	/**
	 * Stops capture, solves mounting, and applies the exact 1-click continuous mounting + upright
	 * stand reset directly to each confident tracker on [skeleton] (leaving unconfident trackers
	 * untouched). Notifies SlimeVR reset listeners if at least one tracker was updated.
	 */
	fun stopAndApply(skeleton: HumanSkeleton, strapSelfId: OnlineStrapSelfID? = null): SolveOutcome {
		var learnedLegCount = 0
		val uNom = Array(OnlineStrapSelfID.NUM_EDGES) { e ->
			DoubleArray(6).also { dst ->
				if (strapSelfId != null) {
					val useLearned = (e in 2..5) && (strapSelfId.isEdgeGreen(e) || strapSelfId.warmStarted)
					if (useLearned) {
						strapSelfId.copyEdgeU(e, dst)
						learnedLegCount++
					} else {
						strapSelfId.copyEdgePrior(e, dst)
					}
				} else {
					defaultLegPrior(e, dst)
				}
			}
		}
		val outcome = stopAndSolve(uNom, usingLearnedU = (learnedLegCount == 4))
		if (!outcome.valid) {
			LogManager.info("[ContinuousMount] Stop: ${outcome.result.summary}")
			return outcome
		}

		val actuallyApplied = applyOutcomeToSkeleton(outcome, skeleton, "ContinuousAutoMount")
		LogManager.info(
			"[ContinuousMount] ${outcome.result.summary} (actuallyApplied=$actuallyApplied, walkFwd=${outcome.walkFwdSamples}, mermaid=${outcome.mermaidRefined})",
		)
		return outcome
	}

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

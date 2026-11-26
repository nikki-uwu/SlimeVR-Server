package dev.slimevr.tracking.processor.ik

import dev.slimevr.VRServer
import dev.slimevr.config.ArmsResetModes
import dev.slimevr.tracking.processor.HumanPoseManager
import dev.slimevr.tracking.processor.config.SkeletonConfigOffsets
import dev.slimevr.tracking.processor.skeleton.HighRateRecorder
import dev.slimevr.tracking.processor.skeleton.HumanSkeleton
import dev.slimevr.tracking.trackers.Tracker
import io.github.axisangles.ktmath.Quaternion
import org.apache.commons.math3.linear.Array2DRowRealMatrix
import org.apache.commons.math3.linear.EigenDecomposition
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Proportions v2: Zero-Prerequisite Mounting-Invariant Proportions + Joint Mounting Reset +
 * Guarded Arm Length Estimation (`upperArmLength` / `lowerArmLength`).
 *
 * Key properties:
 *  1. Records raw IMU orientations (`tracker.getRawRotation()` & accel) + HMD + assigned/unassigned
 *     controllers at 25 Hz and runs an internal smart-upright [ContinuousMountingCalibrator] batch
 *     pass before solving — works cleanly even when `reset_counter == 0` with arbitrary strap angles.
 *  2. Completely immune to miscalibrated Guardian/SteamVR floor height offsets (`yFloorM`):
 *     solves `[L_sp, d_spl, L_th, L_sn, w_hip]` strictly from per-bout weighted demeaned 3D foot
 *     constancy (`p_foot - mean_w(p_foot)`), rather than tying `lowerLegLength` to `hmd.y - yFloor`.
 *  3. Uses pose-diversity ("Magnetometer Sphere") quantized 21-D inverse-density weights with
 *     2-pass bout extraction + Jacobian SVD & mounting confidence gates so standing/walking/sitting
 *     never drown out deep bends/squats or rail bone lengths.
 *  4. Solves 2-DOF `[upperArmLength, lowerArmLength]` via elbow-sphere constancy
 *     (`|| p_wrist - p_elbow || = L_la`), accounting for `TrackerResetsHandler.HalfHorizontal`
 *     when controllers are un-reset/fallback and gating strictly on excitation, reach, jumps, and RMS.
 *  5. Supports 1-click joint Apply of solved proportions + mounting reset + clean state reset of
 *     `vrConfig.skeleton.hmdHeight`, `LegTweaks`, `Localizer`, `OnlineStrapSelfID`, and spine IK.
 */
class PhysicsProportionsCalibrator {

	enum class ProportionsStatus {
		RAW_DEFAULT,
		HEIGHT_SCALED_ONLY,
		CALIBRATED,
	}

	enum class CaptureState {
		IDLE,
		CAPTURING,
		SOLVED,
		ERROR,
	}

	data class DetectorResult(
		val status: ProportionsStatus,
		val maxDiffRawCm: Double,
		val maxDiffScaledCm: Double,
		val currentHeightCm: Double,
	)

	data class OffsetDiff(
		val key: String,
		val oldCm: Double,
		val proposedCm: Double,
		val deltaCm: Double,
	)

	data class CalibrationProposal(
		val ok: Boolean,
		val message: String,
		val hmdHeightCm: Double,
		val eyeHeightCm: Double,
		val estimatedFullHeightCm: Double,
		val footSlideOldCm: Double,
		val footSlideNewCm: Double,
		val headTurnFrames: Int,
		val squatBendFrames: Int,
		val mountingAvailable: Boolean,
		val mountingAppliedCount: Int,
		val mountingTotalCount: Int,
		val mountingSkippedParts: List<String>,
		val mountingMermaidRefined: Boolean,
		val mountingSummary: String,
		val armsSolved: Boolean,
		val armFrames: Int,
		val armSphereRmsCm: Double,
		val armSummary: String,
		val floorMismatchDetected: Boolean,
		val estimatedFloorOffsetCm: Double,
		val diffs: List<OffsetDiff>,
		val proposedMeters: Map<SkeletonConfigOffsets, Float>,
	)

	data class CalibratorSnapshot(
		val status: String,
		val captureState: String,
		val maxDiffRawCm: Double,
		val maxDiffScaledCm: Double,
		val currentHeightCm: Double,
		val eyeHeightCm: Double,
		val estimatedFullHeightCm: Double,
		val elapsedSec: Double,
		val frameCount: Int,
		val headTurnFrames: Int,
		val squatBendFrames: Int,
		val readyToSolve: Boolean,
		val proposal: CalibrationProposal?,
		val errorMessage: String?,
	)

	private class SampleFrame(
		val tS: Double,
		val phX: Double,
		val phY: Double,
		val phZ: Double,
		val qH: Quaternion,
		val rH: DoubleArray, // 9
		val connectedMask: Int, // bits 0..8 matching ContinuousMountingCalibrator
		val freshMask: Int, // bits 0..8 non-stale IMUs
		val hasRawImu: Boolean,
		val qRaw9x4: FloatArray, // 9 * 4
		val aRaw9x3: FloatArray, // 9 * 3
		val rAligned: Array<DoubleArray>, // 9 x 9
		val hasHandL: Boolean,
		val handPosL: DoubleArray, // 3
		val handRotL: DoubleArray, // 9
		val handRawNeedResetL: Boolean,
		val hasHandR: Boolean,
		val handPosR: DoubleArray, // 3
		val handRotR: DoubleArray, // 9
		val handRawNeedResetR: Boolean,
	)

	private class PlantedSegment(
		val side: Int,
		val startIdx: Int,
		val endIdx: Int, // exclusive
	)

	private class ArmSolveResult(
		val ok: Boolean,
		val uaCm: Double,
		val laCm: Double,
		val rmsCm: Double,
		val usedFrames: Int,
		val summary: String,
	)

	companion object {
		const val DEFAULT_HEIGHT_M = 1.58 // 0.10 + 0.16 + 0.16 + 0.20 + 0.04 + 0.42 + 0.50
		const val EYE_HEIGHT_TO_FULL_RATIO = 0.936
		const val MAX_FRAMES = 4500 // 3 min @ 25 Hz
		const val SAMPLE_INTERVAL_NS = 40_000_000L // 25 Hz

		private const val NUM_TRACKERS = ContinuousMountingCalibrator.NUM_TRACKERS
		private const val RAD_TO_DEG = 180.0 / PI
		private const val STALE_IMU_NS = 100_000_000L // 100 ms
		private const val MAX_BOUT_DUR_S = 18.0
		private const val POSE_DIV_BIN_RAD = 0.22
		private const val ARM_DIV_BIN_RAD = 0.25
		private const val DEFAULT_CHEST_SPINE_FRAC = 0.32 / 0.52
		private const val HAND_OFFSET_Y = 0.035
		private const val HAND_OFFSET_Z = 0.13

		private val SCALABLE_KEYS = arrayOf(
			SkeletonConfigOffsets.NECK,
			SkeletonConfigOffsets.UPPER_CHEST,
			SkeletonConfigOffsets.CHEST,
			SkeletonConfigOffsets.WAIST,
			SkeletonConfigOffsets.HIP,
			SkeletonConfigOffsets.UPPER_LEG,
			SkeletonConfigOffsets.LOWER_LEG,
			SkeletonConfigOffsets.UPPER_ARM,
			SkeletonConfigOffsets.LOWER_ARM,
		)

		private val FIXED_KEYS = arrayOf(
			SkeletonConfigOffsets.HEAD,
			SkeletonConfigOffsets.HIPS_WIDTH,
			SkeletonConfigOffsets.SHOULDERS_WIDTH,
			SkeletonConfigOffsets.SHOULDERS_DISTANCE,
		)

		fun detectStatus(hpm: HumanPoseManager): DetectorResult {
			val heightM = hpm.getOffset(SkeletonConfigOffsets.NECK).toDouble() +
				hpm.getOffset(SkeletonConfigOffsets.UPPER_CHEST).toDouble() +
				hpm.getOffset(SkeletonConfigOffsets.CHEST).toDouble() +
				hpm.getOffset(SkeletonConfigOffsets.WAIST).toDouble() +
				hpm.getOffset(SkeletonConfigOffsets.HIP).toDouble() +
				hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG).toDouble() +
				hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG).toDouble()
			val scale = if (DEFAULT_HEIGHT_M > 0.1) heightM / DEFAULT_HEIGHT_M else 1.0

			var maxRawCm = 0.0
			var maxScaledCm = 0.0
			for (k in SCALABLE_KEYS) {
				val v = hpm.getOffset(k).toDouble()
				val d = k.defaultValue.toDouble()
				maxRawCm = max(maxRawCm, abs(v - d) * 100.0)
				maxScaledCm = max(maxScaledCm, abs(v - d * scale) * 100.0)
			}
			for (k in FIXED_KEYS) {
				val v = hpm.getOffset(k).toDouble()
				val d = k.defaultValue.toDouble()
				maxRawCm = max(maxRawCm, abs(v - d) * 100.0)
				maxScaledCm = max(maxScaledCm, abs(v - d) * 100.0)
			}
			val status = when {
				maxRawCm < 0.3 -> ProportionsStatus.RAW_DEFAULT
				maxScaledCm < 0.8 -> ProportionsStatus.HEIGHT_SCALED_ONLY
				else -> ProportionsStatus.CALIBRATED
			}
			return DetectorResult(
				status = status,
				maxDiffRawCm = maxRawCm,
				maxDiffScaledCm = maxScaledCm,
				currentHeightCm = heightM * 100.0,
			)
		}

		fun detectStatusFromMap(offsets: Map<SkeletonConfigOffsets, Double>): DetectorResult {
			fun get(k: SkeletonConfigOffsets): Double = offsets[k] ?: k.defaultValue.toDouble()
			val heightM = get(SkeletonConfigOffsets.NECK) +
				get(SkeletonConfigOffsets.UPPER_CHEST) +
				get(SkeletonConfigOffsets.CHEST) +
				get(SkeletonConfigOffsets.WAIST) +
				get(SkeletonConfigOffsets.HIP) +
				get(SkeletonConfigOffsets.UPPER_LEG) +
				get(SkeletonConfigOffsets.LOWER_LEG)
			val scale = if (DEFAULT_HEIGHT_M > 0.1) heightM / DEFAULT_HEIGHT_M else 1.0

			var maxRawCm = 0.0
			var maxScaledCm = 0.0
			for (k in SCALABLE_KEYS) {
				val v = get(k)
				val d = k.defaultValue.toDouble()
				maxRawCm = max(maxRawCm, abs(v - d) * 100.0)
				maxScaledCm = max(maxScaledCm, abs(v - d * scale) * 100.0)
			}
			for (k in FIXED_KEYS) {
				val v = get(k)
				val d = k.defaultValue.toDouble()
				maxRawCm = max(maxRawCm, abs(v - d) * 100.0)
				maxScaledCm = max(maxScaledCm, abs(v - d) * 100.0)
			}

			val status = when {
				maxRawCm < 0.3 -> ProportionsStatus.RAW_DEFAULT
				maxScaledCm < 0.8 -> ProportionsStatus.HEIGHT_SCALED_ONLY
				else -> ProportionsStatus.CALIBRATED
			}
			return DetectorResult(
				status = status,
				maxDiffRawCm = maxRawCm,
				maxDiffScaledCm = maxScaledCm,
				currentHeightCm = heightM * 100.0,
			)
		}

		private fun quatToMat9(q: Quaternion): DoubleArray {
			val out = DoubleArray(9)
			OnlineStrapSelfID.quatToRowMajor3x3(q, out, 0)
			return out
		}

		private fun angSpeedDeg(rPrev: DoubleArray, rCur: DoubleArray, dt: Double): Double {
			var tr = 0.0
			for (c in 0 until 3) {
				tr += rPrev[0 + c] * rCur[0 + c] + rPrev[3 + c] * rCur[3 + c] + rPrev[6 + c] * rCur[6 + c]
			}
			val cosA = ((tr - 1.0) * 0.5).coerceIn(-1.0, 1.0)
			return acos(cosA) * RAD_TO_DEG / max(dt, 1e-3)
		}

		private fun cosTiltRelative(curR: DoubleArray, refR: DoubleArray?): Double = if (refR == null) {
			curR[4].coerceIn(-1.0, 1.0)
		} else {
			// v_world_up = curR * row1(refR)^T -> Y component = row1(curR) dot row1(refR)
			(curR[3] * refR[3] + curR[4] * refR[4] + curR[5] * refR[5]).coerceIn(-1.0, 1.0)
		}

		private fun symGramSingularValuesDesc(gram: DoubleArray, dim: Int, countForMean: Int): DoubleArray {
			val denom = max(1, countForMean).toDouble()
			val mat = Array(dim) { r ->
				DoubleArray(dim) { c -> gram[r * dim + c] / denom }
			}
			val eig = EigenDecomposition(Array2DRowRealMatrix(mat, false)).realEigenvalues
			val out = DoubleArray(dim) { i -> sqrt(max(0.0, eig[i])) }
			out.sortDescending()
			return out
		}

		private fun solveSymmetricLinearSystem(aFlat: DoubleArray, b: DoubleArray, dim: Int, xOut: DoubleArray): Boolean {
			val mat = Array(dim) { r -> DoubleArray(dim) { c -> aFlat[r * dim + c] } }
			val sol = IkMath.solveLinearSystem(mat, b, DoubleArray(dim) { Double.NaN })
			for (i in 0 until dim) {
				if (!sol[i].isFinite()) return false
				xOut[i] = sol[i]
			}
			return true
		}
	}

	private val frames = ArrayList<SampleFrame>(1024)
	private val armsResetModes = Array(NUM_TRACKERS) { ArmsResetModes.BACK }

	@Volatile
	var captureState: CaptureState = CaptureState.IDLE
		private set

	@Volatile
	var lastProposal: CalibrationProposal? = null
		private set

	@Volatile
	var lastError: String? = null
		private set

	private var pendingMountingOutcome: ContinuousMountingCalibrator.SolveOutcome? = null

	private var startNs: Long = 0L
	private var lastSampleNs: Long = 0L
	private var liveHeadTurnFrames: Int = 0
	private var liveSquatBendFrames: Int = 0
	private val liveRawRefMats = arrayOfNulls<DoubleArray>(NUM_TRACKERS)
	private var livePrevRawMats: Array<DoubleArray>? = null

	@Synchronized
	fun startCapture() {
		frames.clear()
		frames.trimToSize()
		armsResetModes.fill(ArmsResetModes.BACK)
		pendingMountingOutcome = null
		lastProposal = null
		lastError = null
		startNs = 0L
		lastSampleNs = 0L
		liveHeadTurnFrames = 0
		liveSquatBendFrames = 0
		liveRawRefMats.fill(null)
		livePrevRawMats = null
		captureState = CaptureState.CAPTURING
	}

	@Synchronized
	fun cancelCapture() {
		frames.clear()
		frames.trimToSize()
		pendingMountingOutcome = null
		liveRawRefMats.fill(null)
		livePrevRawMats = null
		captureState = CaptureState.IDLE
		lastError = null
	}

	@Synchronized
	fun captureTickFromSkeleton(skeleton: HumanSkeleton, nowNs: Long = System.nanoTime()) {
		if (captureState != CaptureState.CAPTURING) return
		if (frames.size >= MAX_FRAMES) return
		if (lastSampleNs != 0L && (nowNs - lastSampleNs) < SAMPLE_INTERVAL_NS) return

		val head = skeleton.headTracker ?: return
		if (!head.hasPosition || !head.hasRotation) return
		val hip = skeleton.hipTracker ?: skeleton.waistTracker ?: return
		val waist = skeleton.waistTracker ?: hip
		val chest = skeleton.chestTracker ?: skeleton.upperChestTracker ?: return
		val lTh = skeleton.leftUpperLegTracker ?: return
		val rTh = skeleton.rightUpperLegTracker ?: return
		val lSh = skeleton.leftLowerLegTracker ?: return
		val rSh = skeleton.rightLowerLegTracker ?: return

		if (startNs == 0L) startNs = nowNs
		lastSampleNs = nowNs
		val tS = (nowNs - startNs) * 1e-9

		val trackers = ContinuousMountingCalibrator.getSkeletonTrackers(skeleton)
		val qRaw = FloatArray(NUM_TRACKERS * 4)
		val aRaw = FloatArray(NUM_TRACKERS * 3)
		val rAdj = Array(NUM_TRACKERS) { DoubleArray(9) }
		var connMask = 0
		var freshMask = 0
		val rawCurMats = Array(NUM_TRACKERS) { DoubleArray(9) }

		for (k in 0 until NUM_TRACKERS) {
			val tr = trackers[k]
			if (tr != null && tr.status.sendData) {
				connMask = connMask or (1 shl k)
				armsResetModes[k] = tr.resetsHandler.armsResetMode
				val tickNs = tr.lastDataTickNs
				if (tickNs == 0L || (nowNs - tickNs) <= STALE_IMU_NS) {
					freshMask = freshMask or (1 shl k)
				}
				val qr = tr.getRawRotation()
				qRaw[k * 4 + 0] = qr.x
				qRaw[k * 4 + 1] = qr.y
				qRaw[k * 4 + 2] = qr.z
				qRaw[k * 4 + 3] = qr.w
				val acc = tr.getAcceleration()
				aRaw[k * 3 + 0] = acc.x
				aRaw[k * 3 + 1] = acc.y
				aRaw[k * 3 + 2] = acc.z
				OnlineStrapSelfID.quatToRowMajor3x3(qr, rawCurMats[k], 0)
				OnlineStrapSelfID.quatToRowMajor3x3(tr.getRotation(), rAdj[k], 0)
			} else {
				qRaw[k * 4 + 3] = 1f
				val fb = when (k) {
					0 -> hip
					1 -> waist
					2 -> chest
					3 -> lTh
					4 -> rTh
					5 -> lSh
					6 -> rSh
					else -> null
				}
				if (fb != null) {
					OnlineStrapSelfID.quatToRowMajor3x3(fb.getRotation(), rAdj[k], 0)
					OnlineStrapSelfID.quatToRowMajor3x3(fb.getRawRotation(), rawCurMats[k], 0)
				} else {
					rAdj[k][0] = 1.0
					rAdj[k][4] = 1.0
					rAdj[k][8] = 1.0
					rawCurMats[k][0] = 1.0
					rawCurMats[k][4] = 1.0
					rawCurMats[k][8] = 1.0
				}
			}
		}

		// Controllers (assigned OR SteamVR unassigned fallback via shared HighRateRecorder resolver)
		val lHand = HighRateRecorder.resolveControllerTracker(skeleton, wantLeft = true)
		val rHand = HighRateRecorder.resolveControllerTracker(skeleton, wantLeft = false, exclude = lHand)
		val hasL = lHand != null && lHand.hasPosition && lHand.hasRotation && lHand.status.sendData
		val hasR = rHand != null && rHand.hasPosition && rHand.hasRotation && rHand.status.sendData
		val posL = if (hasL) {
			val p = lHand.position
			doubleArrayOf(p.x.toDouble(), p.y.toDouble(), p.z.toDouble())
		} else {
			DoubleArray(3)
		}
		val rotL = if (hasL) quatToMat9(lHand.getRotation()) else DoubleArray(9)
		val needRstL = if (hasL) (!skeleton.isTrackingLeftArmFromController || lHand.needReset) else false
		val posR = if (hasR) {
			val p = rHand.position
			doubleArrayOf(p.x.toDouble(), p.y.toDouble(), p.z.toDouble())
		} else {
			DoubleArray(3)
		}
		val rotR = if (hasR) quatToMat9(rHand.getRotation()) else DoubleArray(9)
		val needRstR = if (hasR) (!skeleton.isTrackingRightArmFromController || rHand.needReset) else false

		val ph = head.position
		val qh = head.getRotation()
		val f = SampleFrame(
			tS = tS,
			phX = ph.x.toDouble(),
			phY = ph.y.toDouble(),
			phZ = ph.z.toDouble(),
			qH = qh,
			rH = quatToMat9(qh),
			connectedMask = connMask,
			freshMask = freshMask,
			hasRawImu = true,
			qRaw9x4 = qRaw,
			aRaw9x3 = aRaw,
			rAligned = rAdj,
			hasHandL = hasL,
			handPosL = posL,
			handRotL = rotL,
			handRawNeedResetL = needRstL,
			hasHandR = hasR,
			handPosR = posR,
			handRotR = rotR,
			handRawNeedResetR = needRstR,
		)
		updateLiveCounters(f, rawCurMats)
		frames.add(f)
	}

	/**
	 * Direct frame injection preserving backward compatibility with existing JUnit tests
	 * passing post-reset adjusted orientations (no raw IMU mounting stage).
	 */
	@Synchronized
	fun addDirectSample(
		tS: Double,
		phX: Double,
		phY: Double,
		phZ: Double,
		qH: Quaternion,
		qHip: Quaternion,
		qWaist: Quaternion,
		qChest: Quaternion,
		qLTh: Quaternion,
		qRTh: Quaternion,
		qLSh: Quaternion,
		qRSh: Quaternion,
	) {
		if (captureState != CaptureState.CAPTURING) captureState = CaptureState.CAPTURING
		val rAligned = Array(NUM_TRACKERS) { k ->
			when (k) {
				0 -> quatToMat9(qHip)
				1 -> quatToMat9(qWaist)
				2 -> quatToMat9(qChest)
				3 -> quatToMat9(qLTh)
				4 -> quatToMat9(qRTh)
				5 -> quatToMat9(qLSh)
				6 -> quatToMat9(qRSh)
				else -> doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
			}
		}
		val coreMask = 0x7F
		val f = SampleFrame(
			tS = tS,
			phX = phX,
			phY = phY,
			phZ = phZ,
			qH = qH,
			rH = quatToMat9(qH),
			connectedMask = coreMask,
			freshMask = coreMask,
			hasRawImu = false,
			qRaw9x4 = FloatArray(NUM_TRACKERS * 4),
			aRaw9x3 = FloatArray(NUM_TRACKERS * 3),
			rAligned = rAligned,
			hasHandL = false,
			handPosL = DoubleArray(3),
			handRotL = DoubleArray(9),
			handRawNeedResetL = false,
			hasHandR = false,
			handPosR = DoubleArray(3),
			handRotR = DoubleArray(9),
			handRawNeedResetR = false,
		)
		updateLiveCounters(f, null)
		frames.add(f)
	}

	/**
	 * Full v2 direct sample injection with raw IMU quaternions/accels, tracker connectivity mask,
	 * optional upper-arm IMUs, and optional SteamVR hand controller telemetry.
	 */
	@Synchronized
	fun addDirectSampleV2(
		tS: Double,
		connectedMask: Int,
		phX: Double,
		phY: Double,
		phZ: Double,
		qH: Quaternion,
		qRaw9x4: FloatArray,
		aRaw9x3: FloatArray = FloatArray(NUM_TRACKERS * 3),
		freshMask: Int = connectedMask,
		hasHandL: Boolean = false,
		handPosL: DoubleArray = DoubleArray(3),
		qHandL: Quaternion = Quaternion.IDENTITY,
		handRawNeedResetL: Boolean = true,
		hasHandR: Boolean = false,
		handPosR: DoubleArray = DoubleArray(3),
		qHandR: Quaternion = Quaternion.IDENTITY,
		handRawNeedResetR: Boolean = true,
		armsMode: ArmsResetModes = ArmsResetModes.BACK,
	) {
		if (captureState != CaptureState.CAPTURING) captureState = CaptureState.CAPTURING
		for (k in 0 until NUM_TRACKERS) {
			if ((connectedMask and (1 shl k)) != 0) armsResetModes[k] = armsMode
		}
		val rawMats = Array(NUM_TRACKERS) { k ->
			val r = DoubleArray(9)
			if ((connectedMask and (1 shl k)) != 0) {
				val o = k * 4
				IkMath.quatToMat3(
					qRaw9x4[o].toDouble(),
					qRaw9x4[o + 1].toDouble(),
					qRaw9x4[o + 2].toDouble(),
					qRaw9x4[o + 3].toDouble(),
					r,
					0,
				)
			} else {
				r[0] = 1.0
				r[4] = 1.0
				r[8] = 1.0
			}
			r
		}
		val rFallback = Array(NUM_TRACKERS) { k -> rawMats[k].copyOf() }
		val f = SampleFrame(
			tS = tS,
			phX = phX,
			phY = phY,
			phZ = phZ,
			qH = qH,
			rH = quatToMat9(qH),
			connectedMask = connectedMask,
			freshMask = freshMask,
			hasRawImu = true,
			qRaw9x4 = qRaw9x4.copyOf(),
			aRaw9x3 = aRaw9x3.copyOf(),
			rAligned = rFallback,
			hasHandL = hasHandL,
			handPosL = handPosL.copyOf(),
			handRotL = if (hasHandL) quatToMat9(qHandL) else DoubleArray(9),
			handRawNeedResetL = handRawNeedResetL,
			hasHandR = hasHandR,
			handPosR = handPosR.copyOf(),
			handRotR = if (hasHandR) quatToMat9(qHandR) else DoubleArray(9),
			handRawNeedResetR = handRawNeedResetR,
		)
		updateLiveCounters(f, rawMats)
		frames.add(f)
	}

	private fun updateLiveCounters(f: SampleFrame, rawCurMats: Array<DoubleArray>?) {
		val curMats = rawCurMats ?: f.rAligned
		if (frames.isEmpty()) {
			livePrevRawMats = Array(NUM_TRACKERS) { k -> curMats[k].copyOf() }
			return
		}
		val prev = frames[frames.size - 1]
		val prevMats = livePrevRawMats ?: prev.rAligned
		val dt = max(f.tS - prev.tS, 1e-3)
		val wh = angSpeedDeg(prev.rH, f.rH, dt)
		val wc = angSpeedDeg(prevMats[2], curMats[2], dt)
		val whip = angSpeedDeg(prevMats[0], curMats[0], dt)
		val wlth = angSpeedDeg(prevMats[3], curMats[3], dt)
		val wrth = angSpeedDeg(prevMats[4], curMats[4], dt)

		// Lock quiet raw reference orientation automatically once motion settles (for rc=0 live counters!)
		if (f.hasRawImu && liveRawRefMats[0] == null && max(wh, max(wc, max(whip, max(wlth, wrth)))) < 15.0) {
			for (k in 0 until NUM_TRACKERS) {
				liveRawRefMats[k] = curMats[k].copyOf()
			}
		}

		val upChest = cosTiltRelative(curMats[2], if (f.hasRawImu) liveRawRefMats[2] else null)
		val upHip = cosTiltRelative(curMats[0], if (f.hasRawImu) liveRawRefMats[0] else null)
		val upLTh = cosTiltRelative(curMats[3], if (f.hasRawImu) liveRawRefMats[3] else null)
		val upRTh = cosTiltRelative(curMats[4], if (f.hasRawImu) liveRawRefMats[4] else null)
		val upLSh = cosTiltRelative(curMats[5], if (f.hasRawImu) liveRawRefMats[5] else null)
		val upRSh = cosTiltRelative(curMats[6], if (f.hasRawImu) liveRawRefMats[6] else null)

		val upright = (upChest > 0.92 && upLTh > 0.92 && upRTh > 0.92)
		if (upright && wh > 25.0 && wc < 15.0 && whip < 12.0) {
			liveHeadTurnFrames++
		}
		val bentOrSquat = (upChest < 0.94 || upLTh < 0.94 || upRTh < 0.94) &&
			(upHip > 0.15 && upLSh > 0.45 && upRSh > 0.45)
		if (bentOrSquat) {
			liveSquatBendFrames++
		}
		for (k in 0 until NUM_TRACKERS) {
			System.arraycopy(curMats[k], 0, prevMats[k], 0, 9)
		}
	}

	@Synchronized
	fun stopAndSolve(hpm: HumanPoseManager, yFloorM: Double = 0.0): CalibrationProposal {
		pendingMountingOutcome = null
		if (frames.size < 60) {
			return failSolve(
				"Not enough frames captured (${frames.size}). Record at least 5 seconds of standing, head turns, and squats/bends.",
			)
		}

		val nFrames = frames.size
		val hasRawImu = frames.any { it.hasRawImu }
		var mountingAvailable = false
		var mountingApplied = 0
		var mountingTotal = 0
		var mountingSkipped = emptyList<String>()
		var mountingMermaid = false
		var mountingSummary = "Direct post-reset samples (no mounting solve needed)"
		var mountOutcome: ContinuousMountingCalibrator.SolveOutcome? = null

		// Stage 0: Internal zero-prerequisite smart upright mounting solve + alignment when raw IMU telemetry is present
		if (hasRawImu) {
			val connFlags = BooleanArray(NUM_TRACKERS)
			val batchFrames = ArrayList<ContinuousMountingCalibrator.CaptureFrame>(nFrames)
			for (f in frames) {
				for (k in 0 until NUM_TRACKERS) {
					if ((f.connectedMask and (1 shl k)) != 0) connFlags[k] = true
				}
				batchFrames.add(
					ContinuousMountingCalibrator.CaptureFrame(
						tSec = f.tS,
						connectedMask = f.connectedMask,
						qRaw = f.qRaw9x4,
						aRaw = f.aRaw9x3,
						hmdPos = floatArrayOf(f.phX.toFloat(), f.phY.toFloat(), f.phZ.toFloat()),
						hmdRot = floatArrayOf(f.qH.x, f.qH.y, f.qH.z, f.qH.w),
					),
				)
			}
			val outcome = ContinuousMountingCalibrator.solveBatchWithSmartStand(
				captured = batchFrames,
				connCopy = connFlags,
				armsCopy = armsResetModes.copyOf(),
			)
			val hasWaist = outcome.connected[1]
			val torsoConf = (if (outcome.confident[0]) 1 else 0) +
				(if (!hasWaist || outcome.confident[1]) 1 else 0) +
				(if (outcome.confident[2]) 1 else 0)
			val thighConf = (if (outcome.confident[3]) 1 else 0) + (if (outcome.confident[4]) 1 else 0)
			val chestPeak = max(outcome.peakTiltDeg[2], if (hasWaist) outcome.peakTiltDeg[1] else 0.0)
			val thighPeak = max(outcome.peakTiltDeg[3], outcome.peakTiltDeg[4])
			val bendsMountOk = (torsoConf == 3) && chestPeak >= 35.0 && thighPeak < 25.0

			if (!outcome.valid || torsoConf < 3 || (thighConf < 2 && !bendsMountOk)) {
				val reason = "Mounting not observable cleanly (${outcome.result.summary}); stand still upright briefly then do clear squats or bends."
				return failSolve(reason)
			}

			applyMountingAlignmentToFrames(outcome)
			mountOutcome = outcome
			mountingAvailable = outcome.valid && outcome.result.appliedCount > 0
			mountingApplied = outcome.result.appliedCount
			mountingTotal = outcome.result.totalCount
			mountingSkipped = outcome.result.skippedParts
			mountingMermaid = outcome.mermaidRefined
			mountingSummary = outcome.result.summary
		}

		val statusBefore = detectStatus(hpm).status
		val curHeadShift = hpm.getOffset(SkeletonConfigOffsets.HEAD).toDouble()
		val curNeck = hpm.getOffset(SkeletonConfigOffsets.NECK).toDouble()
		val curUch = hpm.getOffset(SkeletonConfigOffsets.UPPER_CHEST).toDouble()
		val curCh = hpm.getOffset(SkeletonConfigOffsets.CHEST).toDouble()
		val curWaist = hpm.getOffset(SkeletonConfigOffsets.WAIST).toDouble()
		val curHip = hpm.getOffset(SkeletonConfigOffsets.HIP).toDouble()
		val curUleg = hpm.getOffset(SkeletonConfigOffsets.UPPER_LEG).toDouble()
		val curLleg = hpm.getOffset(SkeletonConfigOffsets.LOWER_LEG).toDouble()
		val curHipsW = hpm.getOffset(SkeletonConfigOffsets.HIPS_WIDTH).toDouble()
		val curShDist = hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_DISTANCE).toDouble()
		val curShWidth = hpm.getOffset(SkeletonConfigOffsets.SHOULDERS_WIDTH).toDouble()
		val curUarm = hpm.getOffset(SkeletonConfigOffsets.UPPER_ARM).toDouble()
		val curLarm = hpm.getOffset(SkeletonConfigOffsets.LOWER_ARM).toDouble()

		// Stage 1: Head & neck from head-turn bouts (using mounting-aligned chest/waist/hip!)
		val (solvedNeck, solvedHeadShift, nHeadUsed) = solveHeadNeck(
			defaultNeck = curNeck,
			defaultHeadShift = curHeadShift,
			lTorsoEst = curUch + curCh + curWaist + curHip,
		)

		val fracCh = if (statusBefore == ProportionsStatus.CALIBRATED && (curUch + curCh + curWaist) > 1e-4) {
			((curUch + curCh) / (curUch + curCh + curWaist)).coerceIn(0.48, 0.74)
		} else {
			DEFAULT_CHEST_SPINE_FRAC
		}
		val uchFrac = if ((curUch + curCh) > 1e-4) (curUch / (curUch + curCh)).coerceIn(0.2, 0.8) else 0.5

		val initSpineParams = doubleArrayOf(
			curUch + curCh + curWaist,
			0.0,
			curUleg,
			curLleg,
			curHipsW,
		)
		var curParams = initSpineParams.copyOf()
		var lastBouts: List<PlantedSegment> = emptyList()
		var phYStand = 0.0
		var lastSv3: DoubleArray = DoubleArray(3)
		var lastBendsOnly = false

		// Stage 2: 2-Pass Floor-Immune Bout Refinement + Pose-Diversity Regularized Lower-Body/Spine Solve
		for (pass in 0 until 2) {
			val lChCur = fracCh * curParams[0] + curParams[1]
			val lWaCur = (1.0 - fracCh) * curParams[0] - curParams[1]
			val (segs, upYStand) = detectCleanPlantedBouts(
				neckLength = solvedNeck,
				headShift = solvedHeadShift,
				lCh = lChCur,
				lWa = lWaCur,
				lHip = curHip,
				lTh = curParams[2],
				lSn = curParams[3],
				wHip = curParams[4],
				mountConf = mountOutcome?.confident,
			)
			var totPlanted = 0
			for (s in segs) totPlanted += (s.endIdx - s.startIdx)
			if (segs.isEmpty() || totPlanted < 40 || !upYStand.isFinite()) {
				return failSolve(
					"Not enough planted lower-body stance frames ($totPlanted < 40). Keep feet planted while squatting/bending.",
					headUsed = nHeadUsed,
				)
			}

			val plantedIdxList = collectUniqueSortedFrameIndices(segs)
			var chMax = 0.0
			var thMax = 0.0
			var shMax = 0.0
			var nDynPlanted = 0
			for (idx in plantedIdxList) {
				val f = frames[idx]
				val chDeg = acos(f.rAligned[2][4].coerceIn(-1.0, 1.0)) * RAD_TO_DEG
				val thDeg = acos(min(f.rAligned[3][4], f.rAligned[4][4]).coerceIn(-1.0, 1.0)) * RAD_TO_DEG
				val shDeg = acos(min(f.rAligned[5][4], f.rAligned[6][4]).coerceIn(-1.0, 1.0)) * RAD_TO_DEG
				if (chDeg > chMax) chMax = chDeg
				if (thDeg > thMax) thMax = thDeg
				if (shDeg > shMax) shMax = shDeg
				if (chDeg > 18.0 || thDeg > 18.0) nDynPlanted++
			}
			if (max(chMax, thMax) < 22.0 || nDynPlanted < 25) {
				return failSolve(
					"Not enough dynamic squat/bend excitation in planted stance (peak=${"%.1f".format(max(chMax, thMax))} deg, dyn=$nDynPlanted).",
					headUsed = nHeadUsed,
				)
			}

			val wDiv = computePoseDiversityWeights(plantedIdxList)
			val (sv2p, sv3p) = evalPlantedJacobianSvs(segs, wDiv, fracCh)
			val bendsOnly = (thMax < 25.0) || (sv2p[1] < 5.0)
			if (bendsOnly && sv2p[0] < 15.0) {
				return failSolve(
					"Torso/leg motion is too weakly conditioned (sv1=${"%.1f".format(sv2p[0])}). Perform deeper forward bends or squats.",
					headUsed = nHeadUsed,
				)
			}
			if (!bendsOnly && sv2p[1] < 5.0) {
				return failSolve(
					"Lower-body squat excitation is weakly conditioned (sv2=${"%.1f".format(sv2p[1])}). Keep feet planted through full squats.",
					headUsed = nHeadUsed,
				)
			}

			val shinsConf = if (mountOutcome != null) (mountOutcome.confident[5] && mountOutcome.confident[6]) else true
			val shinExcited = (shMax >= 18.0) && (sv3p[2] >= 8.0) && shinsConf
			val curH = solvedNeck + curParams[0] + curHip + curParams[2] + curParams[3]
			val ankleM = if (shinExcited) (0.025 * curH).coerceIn(0.032, 0.048) else 0.0

			val nextParams = solveLowerBodyIrlsV2(
				startParams = curParams,
				initRefParams = initSpineParams,
				segments = segs,
				wDiv = wDiv,
				fracCh = fracCh,
				neckLength = solvedNeck,
				headShift = solvedHeadShift,
				hipLength = curHip,
				bendsOnly = bendsOnly,
				shinExcited = shinExcited,
				ankleOffsetM = ankleM,
			)
			val prevH = curH
			val nextH = solvedNeck + nextParams[0] + curHip + nextParams[2] + nextParams[3]
			curParams = nextParams
			lastBouts = segs
			phYStand = upYStand
			lastSv3 = sv3p
			lastBendsOnly = bendsOnly
			if (pass == 0 && abs(nextH - prevH) < 0.005) break
		}

		val lSp = curParams[0]
		val dSpl = curParams[1]
		val lTh = curParams[2]
		val lSn = curParams[3]
		val wHip = curParams[4]
		val lChTot = fracCh * lSp + dSpl
		val lWa = (1.0 - fracCh) * lSp - dSpl
		val newUch = uchFrac * lChTot
		val newCh = (1.0 - uchFrac) * lChTot

		val solvedEyeHeightM = solvedNeck + lChTot + lWa + curHip + lTh + lSn
		val solvedEyeHeightCm = solvedEyeHeightM * 100.0
		val estimatedFullHeightCm = solvedEyeHeightCm / EYE_HEIGHT_TO_FULL_RATIO

		val measuredAbovePassedFloorM = phYStand - yFloorM
		val floorOffsetFromEyeM = measuredAbovePassedFloorM - solvedEyeHeightM
		val floorMismatchDetected = abs(floorOffsetFromEyeM) > 0.10
		val hmdHeightCm = if (floorMismatchDetected) solvedEyeHeightCm else measuredAbovePassedFloorM * 100.0

		val slideOldCm = evalFootSlideRmsCm(
			neckLength = solvedNeck,
			headShift = solvedHeadShift,
			lCh = curUch + curCh,
			lWa = curWaist,
			lHip = curHip,
			lTh = curUleg,
			lSn = curLleg,
			wHip = curHipsW,
			segments = lastBouts,
		)
		val slideNewCm = evalFootSlideRmsCm(
			neckLength = solvedNeck,
			headShift = solvedHeadShift,
			lCh = lChTot,
			lWa = lWa,
			lHip = curHip,
			lTh = lTh,
			lSn = lSn,
			wHip = wHip,
			segments = lastBouts,
		)

		// Stage 3: Guarded 3-DOF Elbow-Sphere Arm Calibration ([upperArmLength, lowerArmLength] with regularized shoulder drop)
		val armRes = solveArmsGuarded(
			mountOutcome = mountOutcome,
			neckLength = solvedNeck,
			headShift = solvedHeadShift,
			curShWidth = curShWidth,
			curShDist = curShDist,
			curUarm = curUarm,
			curLarm = curLarm,
		)

		val proposedMap = LinkedHashMap<SkeletonConfigOffsets, Float>()
		proposedMap[SkeletonConfigOffsets.HEAD] = solvedHeadShift.toFloat()
		proposedMap[SkeletonConfigOffsets.NECK] = solvedNeck.toFloat()
		proposedMap[SkeletonConfigOffsets.UPPER_CHEST] = newUch.toFloat()
		proposedMap[SkeletonConfigOffsets.CHEST] = newCh.toFloat()
		proposedMap[SkeletonConfigOffsets.WAIST] = lWa.toFloat()
		proposedMap[SkeletonConfigOffsets.UPPER_LEG] = lTh.toFloat()
		proposedMap[SkeletonConfigOffsets.LOWER_LEG] = lSn.toFloat()
		proposedMap[SkeletonConfigOffsets.HIPS_WIDTH] = wHip.toFloat()

		val diffs = ArrayList<OffsetDiff>(10)
		diffs.add(makeDiff("headShift", curHeadShift, solvedHeadShift))
		diffs.add(makeDiff("neckLength", curNeck, solvedNeck))
		diffs.add(makeDiff("upperChestLength", curUch, newUch))
		diffs.add(makeDiff("chestLength", curCh, newCh))
		diffs.add(makeDiff("waistLength", curWaist, lWa))
		diffs.add(makeDiff("upperLegLength", curUleg, lTh))
		diffs.add(makeDiff("lowerLegLength", curLleg, lSn))
		diffs.add(makeDiff("hipsWidth", curHipsW, wHip))
		if (armRes.ok) {
			val uaM = armRes.uaCm / 100.0
			val laM = armRes.laCm / 100.0
			proposedMap[SkeletonConfigOffsets.UPPER_ARM] = uaM.toFloat()
			proposedMap[SkeletonConfigOffsets.LOWER_ARM] = laM.toFloat()
			diffs.add(makeDiff("upperArmLength", curUarm, uaM))
			diffs.add(makeDiff("lowerArmLength", curLarm, laM))
		}

		val summaryMsg = buildString {
			append("Solved from $nFrames frames (headTurns=$nHeadUsed, squats/bends=$liveSquatBendFrames")
			if (lastBendsOnly) append(", bends-only legs anchored")
			if (mountingAvailable) append(", mounting=$mountingApplied/$mountingTotal")
			if (armRes.ok) append(", arms=${"%.1f".format(armRes.uaCm)}/${"%.1f".format(armRes.laCm)} cm")
			append(", sv3[2]=${"%.1f".format(lastSv3[2])})")
		}

		val prop = CalibrationProposal(
			ok = true,
			message = summaryMsg,
			hmdHeightCm = hmdHeightCm,
			eyeHeightCm = solvedEyeHeightCm,
			estimatedFullHeightCm = estimatedFullHeightCm,
			footSlideOldCm = slideOldCm,
			footSlideNewCm = slideNewCm,
			headTurnFrames = nHeadUsed,
			squatBendFrames = liveSquatBendFrames,
			mountingAvailable = mountingAvailable,
			mountingAppliedCount = mountingApplied,
			mountingTotalCount = mountingTotal,
			mountingSkippedParts = mountingSkipped,
			mountingMermaidRefined = mountingMermaid,
			mountingSummary = mountingSummary,
			armsSolved = armRes.ok,
			armFrames = armRes.usedFrames,
			armSphereRmsCm = armRes.rmsCm,
			armSummary = armRes.summary,
			floorMismatchDetected = floorMismatchDetected,
			estimatedFloorOffsetCm = floorOffsetFromEyeM * 100.0,
			diffs = diffs,
			proposedMeters = proposedMap,
		)
		pendingMountingOutcome = mountOutcome
		lastProposal = prop
		captureState = CaptureState.SOLVED
		lastError = null
		releaseCaptureFrames()
		return prop
	}

	@Synchronized
	fun applyLastProposal(hpm: HumanPoseManager): Boolean = applyLastProposalInternal(hpm, hpm.skeleton, applyMounting = true)

	@Synchronized
	fun applyLastProposal(skeleton: HumanSkeleton, applyMounting: Boolean = true): Boolean = applyLastProposalInternal(skeleton.humanPoseManager, skeleton, applyMounting = applyMounting)

	private fun applyLastProposalInternal(
		hpm: HumanPoseManager,
		skeleton: HumanSkeleton?,
		applyMounting: Boolean,
	): Boolean {
		val prop = lastProposal ?: return false
		if (!prop.ok || prop.proposedMeters.isEmpty()) return false
		for ((key, value) in prop.proposedMeters) {
			hpm.setOffset(key, value)
		}
		hpm.updateNodeOffsetsInSkeleton()

		val srv = hpm.server
		if (srv != null && prop.eyeHeightCm > 40.0) {
			val skelCfg = srv.configManager.vrConfig.skeleton
			skelCfg.hmdHeight = (prop.eyeHeightCm / 100.0).toFloat()
			skelCfg.floorHeight = 0f
		}
		if (VRServer.instanceInitialized) {
			hpm.saveConfig()
			srv?.configManager?.saveConfig()
		}

		val mntOutcome = pendingMountingOutcome
		pendingMountingOutcome = null
		if (skeleton != null) {
			if (applyMounting && mntOutcome != null && mntOutcome.valid) {
				ContinuousMountingCalibrator.applyOutcomeToSkeleton(
					mntOutcome,
					skeleton,
					resetSource = "PhysicsProportionsV2",
				)
			} else {
				if (!skeleton.localizer.getEnabled()) {
					skeleton.legTweaks.resetFloorLevel()
				}
				skeleton.legTweaks.resetBuffer()
				skeleton.localizer.reset()
			}
		}

		captureState = CaptureState.IDLE
		return true
	}

	@Synchronized
	fun snapshot(hpm: HumanPoseManager): CalibratorSnapshot {
		val det = detectStatus(hpm)
		val elapsed = if (frames.size >= 2) frames[frames.size - 1].tS - frames[0].tS else 0.0
		val ready = captureState == CaptureState.CAPTURING &&
			frames.size >= 150 &&
			(liveSquatBendFrames >= 25 || liveHeadTurnFrames >= 20)
		return CalibratorSnapshot(
			status = det.status.name,
			captureState = captureState.name,
			maxDiffRawCm = det.maxDiffRawCm,
			maxDiffScaledCm = det.maxDiffScaledCm,
			currentHeightCm = det.currentHeightCm,
			eyeHeightCm = det.currentHeightCm,
			estimatedFullHeightCm = det.currentHeightCm / EYE_HEIGHT_TO_FULL_RATIO,
			elapsedSec = elapsed,
			frameCount = frames.size,
			headTurnFrames = liveHeadTurnFrames,
			squatBendFrames = liveSquatBendFrames,
			readyToSolve = ready,
			proposal = lastProposal,
			errorMessage = lastError,
		)
	}

	private fun failSolve(reason: String, headUsed: Int = liveHeadTurnFrames): CalibrationProposal {
		captureState = CaptureState.ERROR
		lastError = reason
		pendingMountingOutcome = null
		releaseCaptureFrames()
		return CalibrationProposal(
			ok = false,
			message = reason,
			hmdHeightCm = 0.0,
			eyeHeightCm = 0.0,
			estimatedFullHeightCm = 0.0,
			footSlideOldCm = 0.0,
			footSlideNewCm = 0.0,
			headTurnFrames = headUsed,
			squatBendFrames = liveSquatBendFrames,
			mountingAvailable = false,
			mountingAppliedCount = 0,
			mountingTotalCount = 0,
			mountingSkippedParts = emptyList(),
			mountingMermaidRefined = false,
			mountingSummary = "",
			armsSolved = false,
			armFrames = 0,
			armSphereRmsCm = 0.0,
			armSummary = "",
			floorMismatchDetected = false,
			estimatedFloorOffsetCm = 0.0,
			diffs = emptyList(),
			proposedMeters = emptyMap(),
		)
	}

	private fun releaseCaptureFrames() {
		frames.clear()
		frames.trimToSize()
		liveRawRefMats.fill(null)
		livePrevRawMats = null
	}

	private fun applyMountingAlignmentToFrames(outcome: ContinuousMountingCalibrator.SolveOutcome) {
		val rStandMats = Array(NUM_TRACKERS) { k ->
			DoubleArray(9).also { IkMath.quatToMat3(outcome.qRawStand[k], it, 0) }
		}
		val rightPerK = Array(NUM_TRACKERS) { k ->
			val rs = rStandMats[k]
			val dst = DoubleArray(9)
			if (outcome.confident[k]) {
				val cp = cos(-outcome.phiRad[k])
				val sp = sin(-outcome.phiRad[k])
				for (r in 0 until 3) {
					val t0 = rs[0 * 3 + r]
					val t1 = rs[1 * 3 + r]
					val t2 = rs[2 * 3 + r]
					dst[r * 3 + 0] = t0 * cp - t2 * sp
					dst[r * 3 + 1] = t1
					dst[r * 3 + 2] = t0 * sp + t2 * cp
				}
			} else {
				for (r in 0 until 3) {
					dst[r * 3 + 0] = rs[0 * 3 + r]
					dst[r * 3 + 1] = rs[1 * 3 + r]
					dst[r * 3 + 2] = rs[2 * 3 + r]
				}
			}
			dst
		}
		val cosW = DoubleArray(NUM_TRACKERS)
		val sinW = DoubleArray(NUM_TRACKERS)
		for (k in 0 until NUM_TRACKERS) {
			val psi = if (outcome.confident[k]) outcome.hmdYawStandRad + outcome.phiRad[k] else outcome.hmdYawStandRad
			cosW[k] = cos(psi)
			sinW[k] = sin(psi)
		}

		val rRaw = DoubleArray(9)
		val rMid = DoubleArray(9)
		val hasWaist = outcome.connected[1]
		for (f in frames) {
			for (k in 0 until NUM_TRACKERS) {
				if ((f.connectedMask and (1 shl k)) == 0) continue
				val o = k * 4
				IkMath.quatToMat3(
					f.qRaw9x4[o].toDouble(),
					f.qRaw9x4[o + 1].toDouble(),
					f.qRaw9x4[o + 2].toDouble(),
					f.qRaw9x4[o + 3].toDouble(),
					rRaw,
					0,
				)
				val rm = rightPerK[k]
				for (r in 0 until 3) {
					val a0 = rRaw[r * 3 + 0]
					val a1 = rRaw[r * 3 + 1]
					val a2 = rRaw[r * 3 + 2]
					rMid[r * 3 + 0] = a0 * rm[0] + a1 * rm[3] + a2 * rm[6]
					rMid[r * 3 + 1] = a0 * rm[1] + a1 * rm[4] + a2 * rm[7]
					rMid[r * 3 + 2] = a0 * rm[2] + a1 * rm[5] + a2 * rm[8]
				}
				val cw = cosW[k]
				val sw = sinW[k]
				val dst = f.rAligned[k]
				for (c in 0 until 3) {
					val m0 = rMid[0 * 3 + c]
					val m1 = rMid[1 * 3 + c]
					val m2 = rMid[2 * 3 + c]
					dst[0 * 3 + c] = cw * m0 + sw * m2
					dst[1 * 3 + c] = m1
					dst[2 * 3 + c] = -sw * m0 + cw * m2
				}
			}
			if (!hasWaist && (f.connectedMask and (1 shl 0)) != 0) {
				if ((f.connectedMask and (1 shl 2)) != 0) {
					val qH = IkMath.mat3ToQuat(f.rAligned[0])
					val qC = IkMath.mat3ToQuat(f.rAligned[2])
					val dot = qH.w * qC.w + qH.x * qC.x + qH.y * qC.y + qH.z * qC.z
					val wc = if (dot < 0f) -0.45f else 0.45f
					val qMid = Quaternion(
						0.55f * qH.w + wc * qC.w,
						0.55f * qH.x + wc * qC.x,
						0.55f * qH.y + wc * qC.y,
						0.55f * qH.z + wc * qC.z,
					).unit()
					IkMath.quatToMat3(qMid, f.rAligned[1], 0)
				} else {
					System.arraycopy(f.rAligned[0], 0, f.rAligned[1], 0, 9)
				}
			}
		}
	}

	private fun makeDiff(key: String, oldM: Double, newM: Double): OffsetDiff = OffsetDiff(
		key = key,
		oldCm = oldM * 100.0,
		proposedCm = newM * 100.0,
		deltaCm = (newM - oldM) * 100.0,
	)

	private fun solveHeadNeck(defaultNeck: Double, defaultHeadShift: Double, lTorsoEst: Double): Triple<Double, Double, Int> {
		val nF = frames.size
		if (nF < 25) return Triple(defaultNeck, defaultHeadShift, 0)

		val upright = BooleanArray(nF)
		val wH = DoubleArray(nF)
		val wC = DoubleArray(nF)
		val wHip = DoubleArray(nF)
		val matchedIdx = ArrayList<Int>()
		for (i in 1 until nF) {
			val prev = frames[i - 1]
			val cur = frames[i]
			val dt = max(cur.tS - prev.tS, 1e-3)
			wH[i] = angSpeedDeg(prev.rH, cur.rH, dt)
			wC[i] = angSpeedDeg(prev.rAligned[2], cur.rAligned[2], dt)
			wHip[i] = angSpeedDeg(prev.rAligned[0], cur.rAligned[0], dt)
			val up = cur.rAligned[2][4] > 0.92 && cur.rAligned[3][4] > 0.92 && cur.rAligned[4][4] > 0.92
			upright[i] = up
			if (up && wH[i] > 25.0 && wC[i] < 15.0 && wHip[i] < 12.0) {
				matchedIdx.add(i)
			}
		}
		if (matchedIdx.size < 20) {
			return Triple(defaultNeck, defaultHeadShift, matchedIdx.size)
		}

		val bouts = ArrayList<IntArray>()
		fun finalizeBout(cur: List<Int>) {
			if (cur.size < 20) return
			val expanded = ArrayList<Int>(cur.last() - cur.first() + 1)
			for (idx in cur.first()..cur.last()) {
				if (upright[idx] && wC[idx] < 20.0) {
					expanded.add(idx)
				}
			}
			if (expanded.size >= 20) {
				bouts.add(expanded.toIntArray())
			}
		}
		var curBout = ArrayList<Int>()
		curBout.add(matchedIdx[0])
		for (m in 1 until matchedIdx.size) {
			val k = matchedIdx[m]
			val prevK = curBout[curBout.size - 1]
			if (frames[k].tS - frames[prevK].tS <= 0.8) {
				curBout.add(k)
			} else {
				finalizeBout(curBout)
				curBout = ArrayList()
				curBout.add(k)
			}
		}
		finalizeBout(curBout)

		if (bouts.isEmpty()) {
			return Triple(defaultNeck, defaultHeadShift, matchedIdx.size)
		}

		var totalN = 0
		for (b in bouts) totalN += b.size

		val dr1 = Array(totalN) { DoubleArray(3) }
		val dr2 = Array(totalN) { DoubleArray(3) }
		val dptc = Array(totalN) { DoubleArray(3) }
		var outIdx = 0
		for (b in bouts) {
			val nb = b.size
			val mR1 = DoubleArray(3)
			val mR2 = DoubleArray(3)
			val mP = DoubleArray(3)
			val br1 = Array(nb) { DoubleArray(3) }
			val br2 = Array(nb) { DoubleArray(3) }
			val bptc = Array(nb) { DoubleArray(3) }
			for (k in 0 until nb) {
				val f = frames[b[k]]
				for (a in 0 until 3) {
					val uTo = (0.57143 * f.rAligned[2][a * 3 + 1] + 0.35714 * f.rAligned[1][a * 3 + 1] + 0.07143 * f.rAligned[0][a * 3 + 1])
					val pVal = when (a) {
						0 -> f.phX
						1 -> f.phY
						else -> f.phZ
					} -
						lTorsoEst *
						uTo
					br1[k][a] = f.rH[a * 3 + 1]
					br2[k][a] = f.rH[a * 3 + 2]
					bptc[k][a] = pVal
					mR1[a] += br1[k][a]
					mR2[a] += br2[k][a]
					mP[a] += pVal
				}
			}
			for (a in 0 until 3) {
				mR1[a] /= nb
				mR2[a] /= nb
				mP[a] /= nb
			}
			for (k in 0 until nb) {
				for (a in 0 until 3) {
					dr1[outIdx][a] = br1[k][a] - mR1[a]
					dr2[outIdx][a] = br2[k][a] - mR2[a]
					dptc[outIdx][a] = bptc[k][a] - mP[a]
				}
				outIdx++
			}
		}

		var h0 = -defaultNeck
		var h1 = defaultHeadShift
		val weights = DoubleArray(totalN * 3) { 1.0 }
		val fScale = 0.015
		for (it in 0 until 8) {
			var a00 = 1e-4
			var a01 = 0.0
			var a11 = 1e-4
			var b0 = 0.0
			var b1 = 0.0
			for (k in 0 until totalN) {
				for (a in 0 until 3) {
					val w = weights[k * 3 + a]
					val c0 = dr1[k][a]
					val c1 = dr2[k][a]
					val y = -dptc[k][a]
					a00 += w * c0 * c0
					a01 += w * c0 * c1
					a11 += w * c1 * c1
					b0 += w * c0 * y
					b1 += w * c1 * y
				}
			}
			val det = a00 * a11 - a01 * a01
			if (abs(det) < 1e-12) break
			h0 = ((a11 * b0 - a01 * b1) / det).coerceIn(-0.18, -0.03)
			h1 = ((-a01 * b0 + a00 * b1) / det).coerceIn(0.04, 0.20)
			for (k in 0 until totalN) {
				for (a in 0 until 3) {
					val res = dr1[k][a] * h0 + dr2[k][a] * h1 + dptc[k][a]
					val u = abs(res) / fScale
					weights[k * 3 + a] = 1.0 / sqrt(1.0 + u * u)
				}
			}
		}
		return Triple(-h0, h1, totalN)
	}

	private fun footPos(
		f: SampleFrame,
		side: Int,
		sgn: Double,
		neckLength: Double,
		headShift: Double,
		lCh: Double,
		lWa: Double,
		lHi: Double,
		lTh: Double,
		lSn: Double,
		wHip: Double,
		hAnkM: Double = 0.0,
	): DoubleArray {
		val rHi = f.rAligned[0]
		val rWa = f.rAligned[1]
		val rCh = f.rAligned[2]
		val rTh = f.rAligned[if (side == 0) 3 else 4]
		val rSh = f.rAligned[if (side == 0) 5 else 6]
		val lShRot = max(0.25, lSn - hAnkM)
		val out = DoubleArray(3)
		for (a in 0 until 3) {
			val pH = when (a) {
				0 -> f.phX
				1 -> f.phY
				else -> f.phZ
			}
			val pNeck = pH + f.rH[a * 3 + 2] * headShift - f.rH[a * 3 + 1] * neckLength
			var pVal = pNeck -
				lCh *
				rCh[a * 3 + 1] -
				lWa *
				rWa[a * 3 + 1] -
				lHi *
				rHi[a * 3 + 1] +
				wHip *
				sgn *
				rHi[a * 3 + 0] -
				lTh *
				rTh[a * 3 + 1] -
				lShRot *
				rSh[a * 3 + 1]
			if (a == 1) pVal -= hAnkM
			out[a] = pVal
		}
		return out
	}

	/**
	 * Detects contiguous planted-foot stance bouts purely from foot velocity + non-stale IMUs +
	 * local relative height consistency (`|pf.y - y_stand| < 0.28 m` — zero dependency on `yFloorM`!),
	 * splitting long bouts > 18 s at upright pauses so gradual weight shifts never corrupt demeaning.
	 */
	private fun detectCleanPlantedBouts(
		neckLength: Double,
		headShift: Double,
		lCh: Double,
		lWa: Double,
		lHip: Double,
		lTh: Double,
		lSn: Double,
		wHip: Double,
		mountConf: BooleanArray? = null,
	): Pair<List<PlantedSegment>, Double> {
		val n = frames.size
		if (n < 10) return Pair(emptyList(), Double.NaN)

		val dts = DoubleArray(n - 1) { i -> max(1e-3, frames[i + 1].tS - frames[i].tS) }
		dts.sort()
		val dtMed = dts[dts.size / 2].coerceIn(0.01, 0.20)
		val step = max(1, (0.20 / dtMed + 0.5).toInt())
		val minRun = max(5, (0.80 / dtMed + 0.5).toInt())

		val upM = BooleanArray(n)
		var upCnt = 0
		for (i in 0 until n) {
			val f = frames[i]
			val up = f.rAligned[2][4] > 0.95 &&
				f.rAligned[0][4] > 0.95 &&
				f.rAligned[3][4] > 0.95 &&
				f.rAligned[4][4] > 0.95 &&
				f.rAligned[5][4] > 0.95 &&
				f.rAligned[6][4] > 0.95
			upM[i] = up
			if (up) upCnt++
		}
		if (upCnt < 5) {
			upCnt = 0
			for (i in 0 until n) {
				val f = frames[i]
				val up = f.rAligned[2][4] > 0.90 && f.rAligned[3][4] > 0.90 && f.rAligned[4][4] > 0.90
				upM[i] = up
				if (up) upCnt++
			}
		}
		if (upCnt == 0) return Pair(emptyList(), Double.NaN)

		val upPhY = DoubleArray(upCnt)
		var ui = 0
		for (i in 0 until n) {
			if (upM[i]) upPhY[ui++] = frames[i].phY
		}
		upPhY.sort()
		val phYStand = upPhY[upPhY.size / 2]

		val chTilt = DoubleArray(n) { i -> acos(frames[i].rAligned[2][4].coerceIn(-1.0, 1.0)) * RAD_TO_DEG }
		val thTilt = DoubleArray(n) { i -> acos(min(frames[i].rAligned[3][4], frames[i].rAligned[4][4]).coerceIn(-1.0, 1.0)) * RAD_TO_DEG }

		val segs = ArrayList<PlantedSegment>()
		val pfYUp = DoubleArray(upCnt)
		for (side in 0..1) {
			val sgn = if (side == 0) -0.5 else +0.5
			val thBit = if (side == 0) (1 shl 3) else (1 shl 4)
			val shBit = if (side == 0) (1 shl 5) else (1 shl 6)
			val pf = Array(n) { i ->
				footPos(frames[i], side, sgn, neckLength, headShift, lCh, lWa, lHip, lTh, lSn, wHip)
			}
			var pyi = 0
			for (i in 0 until n) if (upM[i]) pfYUp[pyi++] = pf[i][1]
			pfYUp.sort()
			val yStandFoot = pfYUp[pfYUp.size / 2]

			val vel = DoubleArray(n)
			if (n > step) {
				for (i in step until n) {
					val dtWin = max(frames[i].tS - frames[i - step].tS, 1e-3)
					val dx = pf[i][0] - pf[i - step][0]
					val dy = pf[i][1] - pf[i - step][1]
					val dz = pf[i][2] - pf[i - step][2]
					vel[i] = sqrt(dx * dx + dy * dy + dz * dz) / dtWin
				}
				for (i in 0 until step) vel[i] = vel[step]
			}

			val requiredFresh = (1 shl 0) or (1 shl 2) or thBit or shBit
			val skipTiltedUnmountedShin = mountConf != null && !mountConf[5 + side] && mountConf[5 + (1 - side)]
			val mask = BooleanArray(n) { i ->
				val f = frames[i]
				val rSh = f.rAligned[if (side == 0) 5 else 6]
				val freshOk = (f.freshMask and requiredFresh) == requiredFresh
				val hipOk = f.rAligned[0][4] > 0.15
				val shOk = rSh[4] > 0.45
				val shinMountedOk = !skipTiltedUnmountedShin || rSh[4] > 0.966 // cos(15 deg)
				val velOk = vel[i] < 0.25
				val flOk = abs(pf[i][1] - yStandFoot) < 0.28
				freshOk && hipOk && shOk && shinMountedOk && velOk && flOk
			}

			var i = 0
			while (i < n) {
				if (!mask[i]) {
					i++
					continue
				}
				val a = i
				i++
				while (i < n && mask[i] && (frames[i].tS - frames[i - 1].tS) <= 0.30) {
					i++
				}
				val b = i
				val durS = frames[b - 1].tS - frames[a].tS
				if ((b - a) >= minRun || ((b - a) >= 5 && durS >= 0.75)) {
					var curA = a
					while (curA < b) {
						val targetEndT = frames[curA].tS + MAX_BOUT_DUR_S
						if (frames[b - 1].tS <= targetEndT + 3.0) {
							segs.add(PlantedSegment(side, curA, b))
							break
						}
						var k0 = curA
						while (k0 < b && frames[k0].tS < targetEndT - 3.0) k0++
						var k1 = curA
						while (k1 < b && frames[k1].tS < targetEndT + 3.0) k1++
						k0 = max(curA + minRun, k0)
						k1 = min(b - minRun, k1)
						if (k1 <= k0) {
							segs.add(PlantedSegment(side, curA, b))
							break
						}
						var bestK = k0
						var bestTilt = chTilt[k0] + thTilt[k0]
						for (k in k0 + 1 until k1) {
							val tt = chTilt[k] + thTilt[k]
							if (tt < bestTilt) {
								bestTilt = tt
								bestK = k
							}
						}
						segs.add(PlantedSegment(side, curA, bestK))
						curA = bestK
					}
				}
			}
		}
		return Pair(segs, phYStand)
	}

	private fun collectUniqueSortedFrameIndices(segments: List<PlantedSegment>): IntArray {
		val n = frames.size
		val present = BooleanArray(n)
		var cnt = 0
		for (seg in segments) {
			for (idx in seg.startIdx until seg.endIdx) {
				if (!present[idx]) {
					present[idx] = true
					cnt++
				}
			}
		}
		val out = IntArray(cnt)
		var p = 0
		for (i in 0 until n) {
			if (present[i]) out[p++] = i
		}
		return out
	}

	/**
	 * Pose-diversity ("Magnetometer Sphere") quantized inverse-density weighting across
	 * `(HIP, WAIST, CHEST, L_THIGH, R_THIGH, L_SHIN, R_SHIN)` world UP orientation bins.
	 */
	private fun computePoseDiversityWeights(plantedIndices: IntArray): DoubleArray {
		val nF = frames.size
		val out = DoubleArray(nF) { 1.0 }
		if (plantedIndices.isEmpty()) return out

		val counts = HashMap<Long, Int>(plantedIndices.size * 2)
		val frameHashes = LongArray(plantedIndices.size)
		for (p in plantedIndices.indices) {
			val f = frames[plantedIndices[p]]
			// 21-D integer bin key hash across the 7 core segments' UP columns (bin_res = 0.22 rad)
			var h = 1125899906842597L
			for (k in 0 until 7) {
				val m = f.rAligned[k]
				for (a in 0 until 3) {
					val q = (m[a * 3 + 1] / POSE_DIV_BIN_RAD).roundToInt()
					h = h * 1315423911L + (q + 128).toLong()
				}
			}
			frameHashes[p] = h
			counts[h] = (counts[h] ?: 0) + 1
		}

		val rawW = DoubleArray(plantedIndices.size)
		var sumW = 0.0
		for (p in plantedIndices.indices) {
			val inv = 1.0 / (counts[frameHashes[p]] ?: 1)
			rawW[p] = inv
			sumW += inv
		}
		val meanW = sumW / plantedIndices.size
		val scale = if (meanW > 1e-12) 1.0 / meanW else 1.0
		var sumClipped = 0.0
		for (p in plantedIndices.indices) {
			val cw = (rawW[p] * scale).coerceIn(0.05, 6.0)
			rawW[p] = cw
			sumClipped += cw
		}
		val postScale = plantedIndices.size / max(sumClipped, 1e-12)
		for (p in plantedIndices.indices) {
			out[plantedIndices[p]] = rawW[p] * postScale
		}
		return out
	}

	private fun evalPlantedJacobianSvs(
		segments: List<PlantedSegment>,
		wDiv: DoubleArray,
		fracCh: Double,
	): Pair<DoubleArray, DoubleArray> {
		val gram3 = DoubleArray(9)
		var totalRows = 0
		val oneMinusCh = 1.0 - fracCh
		for (seg in segments) {
			val m = seg.endIdx - seg.startIdx
			if (m < 5) continue
			val side = seg.side
			val mJ = Array(3) { DoubleArray(3) }
			var sumW = 0.0
			for (idx in seg.startIdx until seg.endIdx) {
				val f = frames[idx]
				val wd = wDiv[idx]
				sumW += wd
				val rCh = f.rAligned[2]
				val rWa = f.rAligned[1]
				val rTh = f.rAligned[if (side == 0) 3 else 4]
				val rSh = f.rAligned[if (side == 0) 5 else 6]
				for (a in 0 until 3) {
					val o = a * 3 + 1
					mJ[a][0] += wd * -(fracCh * rCh[o] + oneMinusCh * rWa[o])
					mJ[a][1] += wd * -rTh[o]
					mJ[a][2] += wd * -rSh[o]
				}
			}
			if (sumW <= 1e-12) continue
			for (a in 0 until 3) {
				for (c in 0 until 3) mJ[a][c] /= sumW
			}
			for (idx in seg.startIdx until seg.endIdx) {
				val f = frames[idx]
				val wd = wDiv[idx]
				val rCh = f.rAligned[2]
				val rWa = f.rAligned[1]
				val rTh = f.rAligned[if (side == 0) 3 else 4]
				val rSh = f.rAligned[if (side == 0) 5 else 6]
				for (a in 0 until 3) {
					val o = a * 3 + 1
					val j0 = (-(fracCh * rCh[o] + oneMinusCh * rWa[o]) - mJ[a][0]) * 100.0
					val j1 = (-rTh[o] - mJ[a][1]) * 100.0
					val j2 = (-rSh[o] - mJ[a][2]) * 100.0
					gram3[0] += wd * j0 * j0
					gram3[1] += wd * j0 * j1
					gram3[2] += wd * j0 * j2
					gram3[4] += wd * j1 * j1
					gram3[5] += wd * j1 * j2
					gram3[8] += wd * j2 * j2
				}
				totalRows++
			}
		}
		gram3[3] = gram3[1]
		gram3[6] = gram3[2]
		gram3[7] = gram3[5]
		val gram2 = doubleArrayOf(gram3[0], gram3[1], gram3[3], gram3[4])
		val sv2p = symGramSingularValuesDesc(gram2, 2, totalRows)
		val sv3p = symGramSingularValuesDesc(gram3, 3, totalRows)
		return Pair(sv2p, sv3p)
	}

	private fun evalFootSlideRmsCm(
		neckLength: Double,
		headShift: Double,
		lCh: Double,
		lWa: Double,
		lHip: Double,
		lTh: Double,
		lSn: Double,
		wHip: Double,
		segments: List<PlantedSegment>,
	): Double {
		var sumSq = 0.0
		var cnt = 0
		for (seg in segments) {
			val m = seg.endIdx - seg.startIdx
			if (m < 5) continue
			val sgn = if (seg.side == 0) -0.5 else +0.5
			var mx = 0.0
			var my = 0.0
			var mz = 0.0
			val pts = Array(m) { idx ->
				val p = footPos(frames[seg.startIdx + idx], seg.side, sgn, neckLength, headShift, lCh, lWa, lHip, lTh, lSn, wHip)
				mx += p[0]
				my += p[1]
				mz += p[2]
				p
			}
			mx /= m
			my /= m
			mz /= m
			for (idx in 0 until m) {
				val dx = (pts[idx][0] - mx) * 100.0
				val dy = (pts[idx][1] - my) * 100.0
				val dz = (pts[idx][2] - mz) * 100.0
				sumSq += dx * dx + dy * dy + dz * dz
				cnt++
			}
		}
		return if (cnt > 0) sqrt(sumSq / cnt) else 0.0
	}

	/**
	 * Floor-height-invariant damped Gauss-Newton Huber-IRLS solver for
	 * `x = [L_sp, d_spl, L_th, L_sn, w_hip]` with pose-diversity weighting, consistent weighted
	 * demeaning, torso internal split prior, scaled `hipsWidth` prior, shin/thigh ratio prior,
	 * and bends-only leg preservation.
	 */
	private fun solveLowerBodyIrlsV2(
		startParams: DoubleArray,
		initRefParams: DoubleArray,
		segments: List<PlantedSegment>,
		wDiv: DoubleArray,
		fracCh: Double,
		neckLength: Double,
		headShift: Double,
		hipLength: Double,
		bendsOnly: Boolean,
		shinExcited: Boolean,
		ankleOffsetM: Double,
	): DoubleArray {
		val lb = doubleArrayOf(0.38, -0.06, 0.32, 0.36, 0.18)
		val ub = doubleArrayOf(0.74, +0.06, 0.54, 0.62, 0.34)
		val x = DoubleArray(5) { i -> startParams[i].coerceIn(lb[i], ub[i]) }
		val oneMinusCh = 1.0 - fracCh

		var nEff = 0.0
		var maxSegLen = 0
		for (seg in segments) {
			val m = seg.endIdx - seg.startIdx
			if (m > maxSegLen) maxSegLen = m
			for (idx in seg.startIdx until seg.endIdx) nEff += wDiv[idx]
		}
		if (nEff < 20.0 || maxSegLen == 0) return x

		val fScale = 2.0 // cm
		val cm2PerM2 = 100.0 * 100.0
		val jtJ = DoubleArray(25)
		val jtR = DoubleArray(5)
		val jRow = DoubleArray(5)
		val delta = DoubleArray(5)
		val segPts = Array(maxSegLen) { DoubleArray(3) }
		val segJ = Array(maxSegLen) { DoubleArray(15) }

		fun accum5(j0: Double, j1: Double, j2: Double, j3: Double, j4: Double, res: Double, w: Double) {
			jRow[0] = j0
			jRow[1] = j1
			jRow[2] = j2
			jRow[3] = j3
			jRow[4] = j4
			for (r in 0 until 5) {
				val wjr = w * jRow[r]
				jtR[r] += wjr * res
				for (c in r until 5) {
					val v = wjr * jRow[c]
					jtJ[r * 5 + c] += v
					if (c != r) jtJ[c * 5 + r] += v
				}
			}
		}

		for (iter in 0 until 18) {
			val lSp = x[0]
			val dSpl = x[1]
			val lTh = x[2]
			val lSn = x[3]
			val wHip = x[4]
			val lCh = fracCh * lSp + dSpl
			val lWa = oneMinusCh * lSp - dSpl

			jtJ.fill(0.0)
			jtR.fill(0.0)

			// 1. Torso internal split regularization (d_spl ~ N(0, 1.8 cm))
			val pSpl = ((0.20 * nEff) / (1.8 * 1.8)) * cm2PerM2
			jtJ[1 * 5 + 1] += pSpl
			jtR[1] += pSpl * dSpl

			// 2. Protected hipsWidth prior scaled by solved eye height (~0.26 * H / 1.58, sigma = 1.5 cm)
			val wHipPrior = 0.26 * ((lSp + hipLength + lTh + lSn + neckLength) / DEFAULT_HEIGHT_M)
			val pWh = ((0.25 * nEff) / (1.5 * 1.5)) * cm2PerM2
			jtJ[4 * 5 + 4] += pWh
			jtR[4] += pWh * (wHip - wHipPrior)

			// 3. Shin-to-thigh anatomical ratio prior (L_sn - 1.18 * L_th ~ N(0, 3.5 cm))
			val nRat = if (shinExcited) 20.0 else (0.35 * nEff)
			val pRat = (nRat / (3.5 * 3.5)) * cm2PerM2
			val rRat = lSn - 1.18 * lTh
			accum5(0.0, 0.0, -1.18, 1.0, 0.0, rRat, pRat)

			// 4. Straight-leg bends-only guard: tie thigh to torso ratio so vertical legs do not soak torso slack
			if (bendsOnly) {
				val pThSp = ((0.35 * nEff) / (3.0 * 3.0)) * cm2PerM2
				accum5(-0.808, 0.0, 1.0, 0.0, 0.0, lTh - 0.808 * lSp, pThSp)
			}

			// 5. Gentle Tikhonov anchor toward initial reference offsets
			val pInit = (5.0 / (20.0 * 20.0)) * cm2PerM2
			jtJ[0 * 5 + 0] += pInit
			jtR[0] += pInit * (lSp - initRefParams[0])
			jtJ[2 * 5 + 2] += pInit
			jtR[2] += pInit * (lTh - initRefParams[2])

			// 6. Per-bout weighted demeaned 3D foot constancy terms
			for (seg in segments) {
				val m = seg.endIdx - seg.startIdx
				if (m < 5) continue
				val side = seg.side
				val sgn = if (side == 0) -0.5 else +0.5
				var sumW = 0.0
				val mp = DoubleArray(3)
				val mj = DoubleArray(15)

				for (localIdx in 0 until m) {
					val i = seg.startIdx + localIdx
					val f = frames[i]
					val wd = wDiv[i]
					sumW += wd
					val pt = footPos(
						f = f,
						side = side,
						sgn = sgn,
						neckLength = neckLength,
						headShift = headShift,
						lCh = lCh,
						lWa = lWa,
						lHi = hipLength,
						lTh = lTh,
						lSn = lSn,
						wHip = wHip,
						hAnkM = ankleOffsetM,
					)
					segPts[localIdx][0] = pt[0]
					segPts[localIdx][1] = pt[1]
					segPts[localIdx][2] = pt[2]

					val rHi = f.rAligned[0]
					val rWa = f.rAligned[1]
					val rCh = f.rAligned[2]
					val rTh = f.rAligned[if (side == 0) 3 else 4]
					val rSh = f.rAligned[if (side == 0) 5 else 6]
					val jDst = segJ[localIdx]
					for (a in 0 until 3) {
						val o1 = a * 3 + 1
						val o0 = a * 3 + 0
						val j0 = -(fracCh * rCh[o1] + oneMinusCh * rWa[o1])
						val j1 = -(rCh[o1] - rWa[o1])
						val j2 = -rTh[o1]
						val j3 = -rSh[o1]
						val j4 = sgn * rHi[o0]
						jDst[a * 5 + 0] = j0
						jDst[a * 5 + 1] = j1
						jDst[a * 5 + 2] = j2
						jDst[a * 5 + 3] = j3
						jDst[a * 5 + 4] = j4
						mp[a] += wd * pt[a]
						mj[a * 5 + 0] += wd * j0
						mj[a * 5 + 1] += wd * j1
						mj[a * 5 + 2] += wd * j2
						mj[a * 5 + 3] += wd * j3
						mj[a * 5 + 4] += wd * j4
					}
				}
				if (sumW <= 1e-12) continue
				for (a in 0 until 3) {
					mp[a] /= sumW
					for (c in 0 until 5) mj[a * 5 + c] /= sumW
				}

				for (localIdx in 0 until m) {
					val wd = wDiv[seg.startIdx + localIdx]
					val pt = segPts[localIdx]
					val jArr = segJ[localIdx]
					for (a in 0 until 3) {
						val resCm = (pt[a] - mp[a]) * 100.0
						val wHub = 1.0 / sqrt(1.0 + (resCm / fScale) * (resCm / fScale))
						val wt = wd * wHub
						val base = a * 5
						accum5(
							(jArr[base + 0] - mj[base + 0]) * 100.0,
							(jArr[base + 1] - mj[base + 1]) * 100.0,
							(jArr[base + 2] - mj[base + 2]) * 100.0,
							(jArr[base + 3] - mj[base + 3]) * 100.0,
							(jArr[base + 4] - mj[base + 4]) * 100.0,
							resCm,
							wt,
						)
					}
				}
			}

			for (p in 0 until 5) jtJ[p * 5 + p] += 5.0
			if (!solveSymmetricLinearSystem(jtJ, jtR, 5, delta)) break
			var maxStep = 0.0
			for (p in 0 until 5) {
				val stepM = (-delta[p]).coerceIn(-0.04, 0.04)
				val nx = (x[p] + stepM).coerceIn(lb[p], ub[p])
				maxStep = max(maxStep, abs(nx - x[p]))
				x[p] = nx
			}
			if (maxStep < 1e-4) break
		}
		return x
	}

	/**
	 * Strictly guarded 2-DOF Elbow-Sphere Constancy solver for `[L_ua, L_la]`:
	 * `p_elbow = p_shoulder - L_ua * col1(R_UA)` and `|| p_wrist - p_elbow || = L_la`.
	 * Accounts for `HalfHorizontal` on un-reset/fallback controllers and rejects stationary,
	 * set-down, occluded/teleporting, or unconditioned arm streams cleanly.
	 */
	private fun solveArmsGuarded(
		mountOutcome: ContinuousMountingCalibrator.SolveOutcome?,
		neckLength: Double,
		headShift: Double,
		curShWidth: Double,
		curShDist: Double,
		curUarm: Double,
		curLarm: Double,
	): ArmSolveResult {
		val chestConf = if (mountOutcome != null) mountOutcome.confident[2] else true
		val lUaConf = if (mountOutcome != null) mountOutcome.confident[7] else false
		val rUaConf = if (mountOutcome != null) mountOutcome.confident[8] else false
		if (!chestConf || (!lUaConf && !rUaConf)) {
			return ArmSolveResult(false, curUarm * 100.0, curLarm * 100.0, 0.0, 0, "Upper-arm IMUs not excited cleanly (kept current)")
		}

		val shDist = curShDist.coerceIn(0.04, 0.16)
		val shWidth = curShWidth

		// Filter per-frame valid hand samples for L & R separately (reach, non-zero, fresh IMU, anti-teleport)
		val validL = ArrayList<Int>()
		val validR = ArrayList<Int>()
		val allPSh0L = Array(frames.size) { DoubleArray(3) }
		val allPSh0R = Array(frames.size) { DoubleArray(3) }
		var lastGoodPosL: DoubleArray? = null
		var lastGoodTL = -1e9
		var lastGoodPosR: DoubleArray? = null
		var lastGoodTR = -1e9
		var rawControllerCount = 0

		for (i in frames.indices) {
			val f = frames[i]
			val rCh = f.rAligned[2]
			val pNx = f.phX + f.rH[2] * headShift - f.rH[1] * neckLength
			val pNy = f.phY + f.rH[5] * headShift - f.rH[4] * neckLength
			val pNz = f.phZ + f.rH[8] * headShift - f.rH[7] * neckLength

			val lSh0X = pNx + rCh[0] * (-0.5 * shWidth)
			val lSh0Y = pNy + rCh[3] * (-0.5 * shWidth)
			val lSh0Z = pNz + rCh[6] * (-0.5 * shWidth)
			allPSh0L[i][0] = lSh0X
			allPSh0L[i][1] = lSh0Y
			allPSh0L[i][2] = lSh0Z
			val lShX = lSh0X - rCh[1] * shDist
			val lShY = lSh0Y - rCh[4] * shDist
			val lShZ = lSh0Z - rCh[7] * shDist

			val rSh0X = pNx + rCh[0] * (+0.5 * shWidth)
			val rSh0Y = pNy + rCh[3] * (+0.5 * shWidth)
			val rSh0Z = pNz + rCh[6] * (+0.5 * shWidth)
			allPSh0R[i][0] = rSh0X
			allPSh0R[i][1] = rSh0Y
			allPSh0R[i][2] = rSh0Z
			val rShX = rSh0X - rCh[1] * shDist
			val rShY = rSh0Y - rCh[4] * shDist
			val rShZ = rSh0Z - rCh[7] * shDist

			val freshBase = ((f.freshMask and (1 shl 2)) != 0)
			if (f.hasHandL) rawControllerCount++
			if (f.hasHandR) rawControllerCount++

			if (f.hasHandL && lUaConf && freshBase && (f.freshMask and (1 shl 7)) != 0) {
				val hp = f.handPosL
				val hMag = sqrt(hp[0] * hp[0] + hp[1] * hp[1] + hp[2] * hp[2])
				val reach = sqrt((hp[0] - lShX) * (hp[0] - lShX) + (hp[1] - lShY) * (hp[1] - lShY) + (hp[2] - lShZ) * (hp[2] - lShZ))
				val jumpOk = if (lastGoodPosL != null && (f.tS - lastGoodTL) <= 0.25) {
					val j = sqrt((hp[0] - lastGoodPosL[0]) * (hp[0] - lastGoodPosL[0]) + (hp[1] - lastGoodPosL[1]) * (hp[1] - lastGoodPosL[1]) + (hp[2] - lastGoodPosL[2]) * (hp[2] - lastGoodPosL[2]))
					j <= 0.22
				} else {
					true
				}
				if (hMag > 1e-4 && reach in 0.12..0.92 && jumpOk) {
					validL.add(i)
					lastGoodPosL = hp
					lastGoodTL = f.tS
				}
			}

			if (f.hasHandR && rUaConf && freshBase && (f.freshMask and (1 shl 8)) != 0) {
				val hp = f.handPosR
				val hMag = sqrt(hp[0] * hp[0] + hp[1] * hp[1] + hp[2] * hp[2])
				val reach = sqrt((hp[0] - rShX) * (hp[0] - rShX) + (hp[1] - rShY) * (hp[1] - rShY) + (hp[2] - rShZ) * (hp[2] - rShZ))
				val jumpOk = if (lastGoodPosR != null && (f.tS - lastGoodTR) <= 0.25) {
					val j = sqrt((hp[0] - lastGoodPosR[0]) * (hp[0] - lastGoodPosR[0]) + (hp[1] - lastGoodPosR[1]) * (hp[1] - lastGoodPosR[1]) + (hp[2] - lastGoodPosR[2]) * (hp[2] - lastGoodPosR[2]))
					j <= 0.22
				} else {
					true
				}
				if (hMag > 1e-4 && reach in 0.12..0.92 && jumpOk) {
					validR.add(i)
					lastGoodPosR = hp
					lastGoodTR = f.tS
				}
			}
		}

		if (rawControllerCount < 30) {
			return ArmSolveResult(false, curUarm * 100.0, curLarm * 100.0, 0.0, 0, "Controllers not tracked (kept current)")
		}

		fun armExcited(indices: List<Int>, armIdx: Int, isLeft: Boolean): Boolean {
			if (indices.size < 30) return false
			val m = indices.size
			val muU = DoubleArray(3)
			val muP = DoubleArray(3)
			for (idx in indices) {
				val f = frames[idx]
				val rUa = f.rAligned[armIdx]
				val hp = if (isLeft) f.handPosL else f.handPosR
				for (a in 0 until 3) {
					muU[a] += rUa[a * 3 + 1]
					muP[a] += hp[a]
				}
			}
			for (a in 0 until 3) {
				muU[a] /= m
				muP[a] /= m
			}
			val muUNorm = sqrt(muU[0] * muU[0] + muU[1] * muU[1] + muU[2] * muU[2]).coerceAtLeast(1e-6)
			val nx = muU[0] / muUNorm
			val ny = muU[1] / muUNorm
			val nz = muU[2] / muUNorm

			val angs = DoubleArray(m)
			val covU = DoubleArray(9)
			var pVarSum = 0.0
			for (p in 0 until m) {
				val f = frames[indices[p]]
				val rUa = f.rAligned[armIdx]
				val hp = if (isLeft) f.handPosL else f.handPosR
				val ux = rUa[1]
				val uy = rUa[4]
				val uz = rUa[7]
				val dot = (ux * nx + uy * ny + uz * nz).coerceIn(-1.0, 1.0)
				angs[p] = acos(dot) * RAD_TO_DEG
				val dx = ux - muU[0]
				val dy = uy - muU[1]
				val dz = uz - muU[2]
				covU[0] += dx * dx
				covU[1] += dx * dy
				covU[2] += dx * dz
				covU[4] += dy * dy
				covU[5] += dy * dz
				covU[8] += dz * dz
				for (a in 0 until 3) {
					val dp = hp[a] - muP[a]
					pVarSum += dp * dp
				}
			}
			covU[3] = covU[1]
			covU[6] = covU[2]
			covU[7] = covU[5]
			angs.sort()
			val ang95 = angs[((m - 1) * 95) / 100]
			val svU = symGramSingularValuesDesc(covU, 3, m)
			val posStdCm = sqrt(pVarSum / m) * 100.0
			return ang95 >= 20.0 && svU[1] >= 0.08 && posStdCm >= 5.0
		}

		val useL = armExcited(validL, 7, true)
		val useR = armExcited(validR, 8, false)
		if (!useL && !useR) {
			return ArmSolveResult(false, curUarm * 100.0, curLarm * 100.0, 0.0, validL.size + validR.size, "Stationary or unexcited arms (kept current)")
		}

		// Stack valid L & R observations with expected hand-offset sign (+Z if reset, -Z if SteamVR HalfHorizontal)
		// and compare against opposite sign, solving 3-DOF [L_ua, L_la, shDist] (with soft sigma=4.5 cm prior on shDist)
		// so shoulder-to-neck drop differences do not bias L_ua, while gating 2-DOF [L_ua, L_la] conditioning strictly.
		data class ArmObs(
			val sideIdx: Int, // 0=L, 1=R
			val pSh0X: Double,
			val pSh0Y: Double,
			val pSh0Z: Double,
			val rChY0: Double,
			val rChY1: Double,
			val rChY2: Double,
			val rUaY0: Double,
			val rUaY1: Double,
			val rUaY2: Double,
			val pwX: Double,
			val pwY: Double,
			val pwZ: Double,
			var weight: Double,
		)

		fun fitWithSignFlip(flipExpectedZ: Boolean): Triple<DoubleArray, Double, Double> {
			val obs = ArrayList<ArmObs>(
				(if (useL) validL.size else 0) + (if (useR) validR.size else 0),
			)
			fun addSide(indices: List<Int>, sideIdx: Int, armIdx: Int) {
				val hashCounts = HashMap<Long, Int>(indices.size * 2)
				val hashes = LongArray(indices.size)
				val tmpPw = Array(indices.size) { DoubleArray(3) }
				for (p in indices.indices) {
					val i = indices[p]
					val f = frames[i]
					val hp = if (sideIdx == 0) f.handPosL else f.handPosR
					val hr = if (sideIdx == 0) f.handRotL else f.handRotR
					val needRst = if (sideIdx == 0) f.handRawNeedResetL else f.handRawNeedResetR
					val useNegZ = if (flipExpectedZ) !needRst else needRst
					val oz = if (useNegZ) -HAND_OFFSET_Z else +HAND_OFFSET_Z
					val pwx = hp[0] + hr[1] * HAND_OFFSET_Y + hr[2] * oz
					val pwy = hp[1] + hr[4] * HAND_OFFSET_Y + hr[5] * oz
					val pwz = hp[2] + hr[7] * HAND_OFFSET_Y + hr[8] * oz
					tmpPw[p][0] = pwx
					tmpPw[p][1] = pwy
					tmpPw[p][2] = pwz

					val pSh0 = if (sideIdx == 0) allPSh0L[i] else allPSh0R[i]
					val rCh = f.rAligned[2]
					val vx = pwx - (pSh0[0] - rCh[1] * shDist)
					val vy = pwy - (pSh0[1] - rCh[4] * shDist)
					val vz = pwz - (pSh0[2] - rCh[7] * shDist)
					val vn = sqrt(vx * vx + vy * vy + vz * vz).coerceAtLeast(1e-6)
					val rUa = f.rAligned[armIdx]
					var h = if (sideIdx == 0) 17L else 31L
					for (a in 0 until 3) {
						val q1 = (rUa[a * 3 + 1] / ARM_DIV_BIN_RAD).roundToInt()
						val vComp = when (a) {
							0 -> vx / vn
							1 -> vy / vn
							else -> vz / vn
						}
						val q2 = (vComp / ARM_DIV_BIN_RAD).roundToInt()
						h = h * 1315423911L + (q1 + 128).toLong()
						h = h * 1315423911L + (q2 + 128).toLong()
					}
					hashes[p] = h
					hashCounts[h] = (hashCounts[h] ?: 0) + 1
				}
				var sumW = 0.0
				val rawW = DoubleArray(indices.size)
				for (p in indices.indices) {
					val w = 1.0 / (hashCounts[hashes[p]] ?: 1)
					rawW[p] = w
					sumW += w
				}
				val scale = if (sumW > 1e-12) indices.size / sumW else 1.0
				var sumClipped = 0.0
				for (p in indices.indices) {
					val cw = (rawW[p] * scale).coerceIn(0.05, 6.0)
					rawW[p] = cw
					sumClipped += cw
				}
				val postScale = indices.size / max(sumClipped, 1e-12)
				for (p in indices.indices) {
					val i = indices[p]
					val f = frames[i]
					val rUa = f.rAligned[armIdx]
					val rCh = f.rAligned[2]
					val pSh0 = if (sideIdx == 0) allPSh0L[i] else allPSh0R[i]
					obs.add(
						ArmObs(
							sideIdx = sideIdx,
							pSh0X = pSh0[0],
							pSh0Y = pSh0[1],
							pSh0Z = pSh0[2],
							rChY0 = rCh[1],
							rChY1 = rCh[4],
							rChY2 = rCh[7],
							rUaY0 = rUa[1],
							rUaY1 = rUa[4],
							rUaY2 = rUa[7],
							pwX = tmpPw[p][0],
							pwY = tmpPw[p][1],
							pwZ = tmpPw[p][2],
							weight = rawW[p] * postScale,
						),
					)
				}
			}
			if (useL) addSide(validL, 0, 7)
			if (useR) addSide(validR, 1, 8)
			if (obs.size < 30) return Triple(doubleArrayOf(curUarm, curLarm), 999.0, 999.0)

			var lua = curUarm.coerceIn(0.15, 0.45)
			var lla = curLarm.coerceIn(0.15, 0.45)
			var sd = shDist
			val h3 = DoubleArray(9)
			val g3 = DoubleArray(3)
			val step3 = DoubleArray(3)
			val gramJ2 = DoubleArray(4)
			val pSd = ((0.15 * obs.size) / (4.5 * 4.5)) * 100.0 * 100.0

			for (it in 0 until 25) {
				h3.fill(0.0)
				g3.fill(0.0)
				h3[8] = pSd
				g3[2] = pSd * (sd - shDist)
				if (it == 24) gramJ2.fill(0.0)
				for (ob in obs) {
					val vx = ob.pwX - (ob.pSh0X - sd * ob.rChY0 - lua * ob.rUaY0)
					val vy = ob.pwY - (ob.pSh0Y - sd * ob.rChY1 - lua * ob.rUaY1)
					val vz = ob.pwZ - (ob.pSh0Z - sd * ob.rChY2 - lua * ob.rUaY2)
					val norm = sqrt(vx * vx + vy * vy + vz * vz).coerceAtLeast(1e-6)
					val ux = vx / norm
					val uy = vy / norm
					val uz = vz / norm
					val resCm = (norm - lla) * 100.0
					val j0 = (ux * ob.rUaY0 + uy * ob.rUaY1 + uz * ob.rUaY2) * 100.0
					val j1 = -100.0
					val j2 = (ux * ob.rChY0 + uy * ob.rChY1 + uz * ob.rChY2) * 100.0
					val wt = ob.weight / sqrt(1.0 + (resCm / 2.0) * (resCm / 2.0))
					h3[0] += wt * j0 * j0
					h3[1] += wt * j0 * j1
					h3[2] += wt * j0 * j2
					h3[4] += wt * j1 * j1
					h3[5] += wt * j1 * j2
					h3[8] += wt * j2 * j2
					g3[0] += wt * j0 * resCm
					g3[1] += wt * j1 * resCm
					g3[2] += wt * j2 * resCm
					if (it == 24) {
						gramJ2[0] += j0 * j0
						gramJ2[1] += j0 * j1
						gramJ2[3] += j1 * j1
					}
				}
				h3[3] = h3[1]
				h3[6] = h3[2]
				h3[7] = h3[5]
				h3[0] += 1e-2
				h3[4] += 1e-2
				h3[8] += 1e-2
				if (!solveSymmetricLinearSystem(h3, g3, 3, step3)) break
				val nUa = (lua + (-step3[0]).coerceIn(-0.04, 0.04)).coerceIn(0.15, 0.45)
				val nLa = (lla + (-step3[1]).coerceIn(-0.04, 0.04)).coerceIn(0.15, 0.45)
				val nSd = (sd + (-step3[2]).coerceIn(-0.04, 0.04)).coerceIn(0.04, 0.16)
				val diff = max(max(abs(nUa - lua), abs(nLa - lla)), abs(nSd - sd))
				lua = nUa
				lla = nLa
				sd = nSd
				if (diff < 1e-5) {
					gramJ2.fill(0.0)
					for (ob in obs) {
						val vx = ob.pwX - (ob.pSh0X - sd * ob.rChY0 - lua * ob.rUaY0)
						val vy = ob.pwY - (ob.pSh0Y - sd * ob.rChY1 - lua * ob.rUaY1)
						val vz = ob.pwZ - (ob.pSh0Z - sd * ob.rChY2 - lua * ob.rUaY2)
						val norm = sqrt(vx * vx + vy * vy + vz * vz).coerceAtLeast(1e-6)
						val j0 = ((vx * ob.rUaY0 + vy * ob.rUaY1 + vz * ob.rUaY2) / norm) * 100.0
						val j1 = -100.0
						gramJ2[0] += j0 * j0
						gramJ2[1] += j0 * j1
						gramJ2[3] += j1 * j1
					}
					break
				}
			}

			gramJ2[2] = gramJ2[1]
			val svJ = symGramSingularValuesDesc(gramJ2, 2, obs.size)
			val cond = if (svJ[1] > 1e-6) svJ[0] / svJ[1] else 999.0

			var errSq = 0.0
			for (ob in obs) {
				val vx = ob.pwX - (ob.pSh0X - sd * ob.rChY0 - lua * ob.rUaY0)
				val vy = ob.pwY - (ob.pSh0Y - sd * ob.rChY1 - lua * ob.rUaY1)
				val vz = ob.pwZ - (ob.pSh0Z - sd * ob.rChY2 - lua * ob.rUaY2)
				val norm = sqrt(vx * vx + vy * vy + vz * vz)
				val eCm = (norm - lla) * 100.0
				errSq += eCm * eCm
			}
			val rmsCm = sqrt(errSq / obs.size)
			val svOkCond = if (svJ[1] >= 12.0 && cond <= 12.0) cond else (1000.0 + cond)
			return Triple(doubleArrayOf(lua, lla), rmsCm, svOkCond)
		}

		val candExpected = fitWithSignFlip(false)
		val candFlipped = fitWithSignFlip(true)
		val best = if (candFlipped.second + 0.3 < candExpected.second) candFlipped else candExpected
		val bestUa = best.first[0]
		val bestLa = best.first[1]
		val bestRms = best.second
		val condMetric = best.third
		val usedN = (if (useL) validL.size else 0) + (if (useR) validR.size else 0)

		if (bestRms > 4.0) {
			return ArmSolveResult(false, curUarm * 100.0, curLarm * 100.0, bestRms, usedN, "High arm sphere error (${"%.1f".format(bestRms)} cm > 4 cm; kept current)")
		}
		if (condMetric >= 1000.0) {
			return ArmSolveResult(false, curUarm * 100.0, curLarm * 100.0, bestRms, usedN, "Need shoulder lifts + elbow bends together (kept current)")
		}
		if (bestUa !in 0.152..0.448 || bestLa !in 0.152..0.448) {
			return ArmSolveResult(false, curUarm * 100.0, curLarm * 100.0, bestRms, usedN, "Arm fit hit safety limit (kept current)")
		}

		return ArmSolveResult(
			ok = true,
			uaCm = bestUa * 100.0,
			laCm = bestLa * 100.0,
			rmsCm = bestRms,
			usedFrames = usedN,
			summary = "Solved from $usedN samples (sphere RMS ${"%.2f".format(bestRms)} cm)",
		)
	}
}

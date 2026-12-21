package dev.slimevr.tracking.processor.ik

import dev.slimevr.config.ArmsResetModes
import io.github.axisangles.ktmath.Quaternion
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/** Mutually exclusive 5-way per-edge saved-strap fit verification code. */
enum class StrapFitCode(val code: Int) {
	COLD_UNOBSERVED(0),
	REUSED_UNVERIFIED(1),
	VERIFIED_PRIOR(2),
	CONVERGED_SOLVE(3),
	PRIOR_MISMATCH_SHIFTED(4),
}

/** Dispersion-calibrated Rao-score saved-strap fit verification report (sidecar to SolveResult). */
data class StrapPriorFitReport(
	val statusCode: IntArray,
	val strapGamma: DoubleArray,
	val minCompGamma: DoubleArray,
	val dEff: DoubleArray,
	val relRmsPrior: DoubleArray,
	val relRmsMap: DoubleArray,
	val duMaxM: DoubleArray,
	val t2Score: DoubleArray,
	val t2Crit: DoubleArray,
	val verifiedMask: Int,
	val shiftedMask: Int,
	val uResolved: Map<String, DoubleArray>,
)

/**
 * Unified Continuous Full-Body System Identification (SysID) calibration engine.
 *
 * Pure-Kotlin FP64, zero external dependencies, Android API 26 clean, and `-Xmx128M` / `300 s` safe.
 * Jointly solves for skeleton bone lengths (or holds them strictly fixed when
 * [SolveConfig.fixedBoneLengths] is true), arbitrary `SO(3)` tracker mounting orientations,
 * continuous playspace floor offset `yFloorM`, 3D strap lever arms `uHat`, per-IMU yaw-drift
 * splines `dpsi_i(t)`, `Rz` accelerometer polarity quarantine, role verification, and
 * block-clustered Huber-White sandwich Laplace covariance (`sigma_post`, `gamma_j`).
 *
 * External 6-DoF optical trackers (`isImu == false` or `hasAcceleration == false`) are gated out of
 * Stage 0 `Rz` polarity checks, `R5` `zpSVF4` accel edges, IMU-accel role terms, and `R8`
 * yaw-drift splines (`dpsi(t) == 0`) while participating at full weight in kinematic pose/FK factors.
 */
internal object UnifiedCalibrationSolver {

	const val NUM_BONES = 13
	const val BONE_HEAD = 0
	const val BONE_NECK = 1
	const val BONE_UPPER_CHEST = 2
	const val BONE_CHEST = 3
	const val BONE_WAIST = 4
	const val BONE_HIP = 5
	const val BONE_UPPER_LEG = 6
	const val BONE_LOWER_LEG = 7
	const val BONE_HIPS_WIDTH = 8
	const val BONE_SHOULDERS_WIDTH = 9
	const val BONE_SHOULDERS_DISTANCE = 10
	const val BONE_UPPER_ARM = 11
	const val BONE_LOWER_ARM = 12

	const val MAX_BODY_SLOTS = 11
	const val SLOT_HMD = -1
	const val SLOT_HIP = IkDefaults.IMU_HIP
	const val SLOT_WAIST = IkDefaults.IMU_WAIST
	const val SLOT_CHEST = IkDefaults.IMU_CHEST
	const val SLOT_L_TH = IkDefaults.IMU_L_THIGH
	const val SLOT_R_TH = IkDefaults.IMU_R_THIGH
	const val SLOT_L_SH = IkDefaults.IMU_L_SHIN
	const val SLOT_R_SH = IkDefaults.IMU_R_SHIN
	const val SLOT_L_UA = IkDefaults.IMU_L_UA
	const val SLOT_R_UA = IkDefaults.IMU_R_UA
	const val SLOT_L_FOOT = 9
	const val SLOT_R_FOOT = 10

	val SLOT_NAMES = arrayOf(
		"HIP", "WAIST", "CHEST", "L_TH", "R_TH", "L_SH", "R_SH", "L_UA", "R_UA", "L_FT", "R_FT",
	)

	internal const val R_AX_CTRL = 0.13
	internal const val R_RAD_CTRL = 0.035
	internal const val EYE_TO_FULL_RATIO = 0.936
	internal const val GAP_RESET_S = 0.15
	internal const val FC_WORK_HZ = 4.2
	internal const val NR_NULL_EDGE = 0.95
	internal const val NR_NULL_HINGE = 0.55
	internal const val NR_NULL_CTRL = 1.35

	internal const val BIT_R1 = 1
	internal const val BIT_R236 = 2
	internal const val BIT_R4 = 4
	internal const val BIT_R5 = 8
	internal const val BIT_PRIOR = 16
	internal const val BIT_ALL = BIT_R1 or BIT_R236 or BIT_R4 or BIT_R5 or BIT_PRIOR
	internal const val STAGE_ALL = 0
	internal const val STAGE_BODY = 1
	internal const val STAGE_ARM = 2

	// Physical duration-scaled MEMS yaw-drift guards (non-spliced continuous captures):
	// - Upper-arm drift splines are unobservable on < 60 s Auto-Mount captures and collinear with
	//   3-6 cm scapula protraction between early arm swings and late resting/Stop-click poses.
	// - Body/leg closed-chain slots allow up to 45 deg/min + 5 deg floor.
	// - Arm slots (when enabled on >= 60 s Auto-Mount captures) allow up to 15 deg/min + 3 deg floor.
	const val DRIFT_BOUND_RAD = 1.2
	const val SHORT_CAPTURE_ARM_DRIFT_MIN_SEC = 60.0
	const val SHORT_CAPTURE_ARM_DRIFT_MIN_TRAVEL_DEG = 720.0
	const val DRIFT_BODY_FLOOR_DEG = 5.0
	const val DRIFT_BODY_MAX_RATE_DPM = 45.0
	const val DRIFT_ARM_FLOOR_DEG = 3.0
	const val DRIFT_ARM_MAX_RATE_DPM = 15.0

	// Card-6 defaults
	// Stage 3A closed-chain body/leg slots retain heavy-tailed Student-t(1) (4.2 deg/min scale,
	// 0.06 deg/s/sqrt(s) BI) paired with duration-scaled box bounds; Stage 3B open-chain floating
	// upper-arm slots default to strictly convex Pseudo-Huber (d = 3.0)
	// to eliminate redescending Cauchy cliff runaway under unmodeled scapula protraction.
	const val DEFAULT_R8_SIGMA_BIAS_DEG = 0.07
	const val DEFAULT_R8_Q_BI_DEG = 0.06
	const val DEFAULT_R8_PSEUDO_HUBER_D = 3.0
	const val DEFAULT_R5_SVF_FC_HZ = 3.5
	const val DEFAULT_STRAP_BUTTER2_FC_HZ = 4.2

	// 2 cascaded zero-phase 2nd-order Butterworth passes (8th-order, -48 dB/oct -> -36 dB/oct after d2/dt2)
	// kill 6-20 Hz ZOH/wobble derivative EIV inflation on quiet shins while preserving 2..3 Hz lever-arm SNR.
	const val DEFAULT_STRAP_BUTTER2_PASSES = 2
	const val DEFAULT_R5_SIGMA_MPS2 = 0.70
	const val DEFAULT_SPINE_COPL_SIGMA_RAD = 0.065
	const val DEFAULT_ARM_SIG_DIST_M = 0.025
	const val ARM_KSTA_PRIOR_MU: Double = 0.955
	const val ARM_KSTA_PRIOR_SIG: Double = 0.025
	const val ARM_KSTA_LB: Double = 0.91
	const val ARM_KSTA_UB: Double = 1.04
	const val STOCK_DEFAULT_SHOULDERS_WIDTH_M: Double = 0.35
	const val SOLVER_DEFAULT_SHOULDERS_WIDTH_M: Double = 0.36
	const val DEFAULT_SHOULDERS_WIDTH_TOL_M: Double = 0.002

	fun maxPhysicalDriftRad(dtSec: Double, isArm: Boolean): Double {
		val dtPos = if (dtSec.isFinite()) max(0.0, dtSec) else 0.0
		val limDeg = if (isArm) {
			DRIFT_ARM_FLOOR_DEG + DRIFT_ARM_MAX_RATE_DPM * (dtPos / 60.0)
		} else {
			DRIFT_BODY_FLOOR_DEG + DRIFT_BODY_MAX_RATE_DPM * (dtPos / 60.0)
		}
		return min(DRIFT_BOUND_RAD, limDeg * (PI / 180.0))
	}

	internal data class SolveWithStrapFitOutcome(
		val result: SolveResult,
		val fitReport: StrapPriorFitReport,
		val hasSpliceBreaks: Boolean,
		val torsoYawTravelDeg: Double = 0.0,
	)

	fun isCustomCalibratedShouldersWidth(
		status: PhysicsProportionsCalibrator.ProportionsStatus,
		shouldersWidthM: Double?,
	): Boolean {
		if (shouldersWidthM == null || status != PhysicsProportionsCalibrator.ProportionsStatus.CALIBRATED) return false
		if (!shouldersWidthM.isFinite() || shouldersWidthM <= 0.15) return false
		if (abs(shouldersWidthM - STOCK_DEFAULT_SHOULDERS_WIDTH_M) <= DEFAULT_SHOULDERS_WIDTH_TOL_M) return false
		if (abs(shouldersWidthM - SOLVER_DEFAULT_SHOULDERS_WIDTH_M) <= DEFAULT_SHOULDERS_WIDTH_TOL_M) return false
		return true
	}

	data class AccelPolarityFault(
		val slot: Int,
		val o24Index: Int,
		val label: String,
		val votes: Int,
		val r2: Double,
		val vertCorr: Double,
	) {
		val polarityOp: Int get() = o24Index
	}

	data class StandAnchorInput(
		val hasExplicitStandWindow: Boolean,
		val qRawStand: Array<Quaternion>,
		val hmdYawStandRad: Double,
		val yStandM: Double,
	)

	class CaptureInput(
		val nFrames: Int,
		val kSlots: Int,
		val tSec: DoubleArray,
		val hmdPos: FloatArray,
		val hmdRot: FloatArray,
		val connMask: IntArray?,
		val freshMask: IntArray?,
		val qRaw: CaptureFloats,
		val aRaw: CaptureFloats,
		val hasHandL: BooleanArray? = null,
		val handPosL: FloatArray? = null,
		val hasHandRotL: BooleanArray? = null,
		val handRotL: FloatArray? = null,
		val handNeedResetL: BooleanArray? = null,
		val hasHandR: BooleanArray? = null,
		val handPosR: FloatArray? = null,
		val hasHandRotR: BooleanArray? = null,
		val handRotR: FloatArray? = null,
		val handNeedResetR: BooleanArray? = null,
		val armsResetModes: Array<ArmsResetModes>? = null,
		val slotMapping: IntArray? = null,
		val isImu: BooleanArray? = null,
		val hasAcceleration: BooleanArray? = null,
		val priorPolarityO24Idx: IntArray? = null,
		val priorPolarityQuarantined: BooleanArray? = null,
	)

	data class SolveConfig(
		val fixedBoneLengths: Boolean,
		val initialBoneLengthsM: DoubleArray,
		val priorStatus: PhysicsProportionsCalibrator.ProportionsStatus = PhysicsProportionsCalibrator.ProportionsStatus.RAW_DEFAULT,
		val yFloorHintM: Double = 0.0,
		val standAnchor: StandAnchorInput? = null,
		val uNomPriors: Array<DoubleArray>? = null,
		val usingLearnedU: Boolean = false,
		val enableRoleVerification: Boolean = true,
		val blindUnassignedMode: Boolean = false,
		val polarityMode: String = "auto",
		val handOffsetY: Double = R_RAD_CTRL,
		val handOffsetZ: Double = R_AX_CTRL,
	)

	data class SolveResult(
		val solved: Boolean,
		val message: String,
		// 1. Proportions & Floor
		val boneLengthsM: DoubleArray,
		val boneSigmaM: DoubleArray,
		val boneGamma: DoubleArray,
		val eyeHeightM: Double,
		val eyeHeightSigmaM: Double,
		val eyeHeightGamma: Double,
		val estimatedFullHeightM: Double,
		val hmdStandYM: Double,
		val yFloorM: Double,
		val yFloorSigmaM: Double,
		val zFloor: Double,
		val floorMismatchDetected: Boolean,
		val footSlideOldCm: Double,
		val footSlideNewCm: Double,
		val floorBranch: String,
		val w6t: Double,
		// 2. Arbitrary SO(3) Mounting (length MAX_BODY_SLOTS = 11)
		val standLocked: Boolean,
		val standRefIdx: Int,
		val worldYawStandRad: Double,
		val qRawStandEff: Array<Quaternion>,
		val rSensorToBone: Array<DoubleArray>,
		val alphaRad: DoubleArray,
		val phiWorldRad: DoubleArray,
		val stanceDyRad: DoubleArray,
		val slouchXZRad: DoubleArray,
		val endDriftRad: DoubleArray,
		val mountSigmaDeg: DoubleArray,
		val mountGamma: DoubleArray,
		val mountConfident: BooleanArray,
		val connected: BooleanArray,
		val peakTiltDeg: DoubleArray,
		val planarity: DoubleArray,
		val walkFwdSamples: Int,
		// 3. Arms & Activity Counters
		val armsSolved: Boolean,
		val armFrames: Int,
		val armRmsCm: Double,
		val armSummary: String,
		val headTurnFrames: Int,
		val squatBendFrames: Int,
		// 4. 3D Strap Lever Arms (OTPE ALL_EDGES map)
		val strapWarmStart: Map<String, DoubleArray>?,
		val strapGamma: DoubleArray,
		// 5. O_24 Accel Polarity Quarantine
		val accelPolarityO24Idx: IntArray,
		val accelPolarityQuarantinedMask: Int,
		val accelPolarityFaults: List<AccelPolarityFault>,
		// 6. Role Verification / Blind Auto-ID
		val predictedSlots: IntArray,
		val swapCandidates: List<SwapCandidate>,
		val swapSnrLr: Double,
		val swapLrConfident: Boolean,
		val armSidesKnown: Boolean,
		val swapBayesLogFactor: Double,
		// 7. Diagnostics
		val chi2PerDof: Double,
		val lmIterations: Int,
		val rawFloorOffsetM: Double = 0.0,
		val rawSlotForCanonical: IntArray = IntArray(MAX_BODY_SLOTS) { it },
		val accelPolarityFaultMask: Int = 0,
		val accelPolarityEvaluatedMask: Int = 0,
		val torsoYawTravelDeg: Double = 0.0,
		val armCalMask: Int = 0,
		val armGripRayAndDist: DoubleArray? = null,
	) {
		val accelPolarityOp: IntArray get() = accelPolarityO24Idx
	}

	/**
	 * Exact algebraic bridge mapping Unified SysID's stand-canonicalized `SO(3)` mounting
	 * parameters into both `R_{S, B}` and `TrackerResetsHandler.applyContinuousMountingFromStand`
	 * inputs `(qRawStandEff, hmdYawStandEff = psiBody0 - endDriftRad, mountPhiRad = -alphaEffRad)`.
	 *
	 * Satisfies identically (`< 1e-12` FP64):
	 *   `R_y(hmdYawStandEff + mountPhiRad) * R_raw(t) * R_rawStandEff^T * R_y(-mountPhiRad)`
	 *   `== R_y(phiWorld - endDriftRad) * R_raw(t) * R_{S, B}`
	 *   `== R_y(phiWorld - endDriftRad) * R_tilde(t) * R_y(psiBody0 + stanceDy - phiWorld) * exp([slouchDx, 0, slouchDz])`
	 */
	fun computeStandCanonicalMount(
		rRaw0: DoubleArray,
		psiBody0: Double,
		phiWorld: Double,
		stanceDy: Double,
		slouchDx: Double,
		slouchDz: Double,
		outRSensorToBone9: DoubleArray,
		outRRawStandEff9: DoubleArray,
	): Double {
		val alphaEff = IkMath.wrapRad(psiBody0 - phiWorld)
		val alphaMount = IkMath.wrapRad(psiBody0 + stanceDy - phiWorld)
		val dRst = DoubleArray(9)
		val ryMount = DoubleArray(9)
		val ryDy = DoubleArray(9)
		val qStance = DoubleArray(9)
		val ryAlpha = DoubleArray(9)
		val ryNegAlpha = DoubleArray(9)
		val tmp = DoubleArray(9)
		val tmp2 = DoubleArray(9)

		IkMath.so3Exp(slouchDx, 0.0, slouchDz, dRst, 0)
		IkMath.rotYMat3(alphaMount, ryMount, 0)
		IkMath.mat3Mul(ryMount, 0, dRst, 0, tmp, 0)
		IkMath.mat3MulTransA(rRaw0, 0, tmp, 0, outRSensorToBone9, 0)

		IkMath.rotYMat3(stanceDy, ryDy, 0)
		IkMath.mat3Mul(ryDy, 0, dRst, 0, qStance, 0)
		IkMath.rotYMat3(alphaEff, ryAlpha, 0)
		IkMath.rotYMat3(-alphaEff, ryNegAlpha, 0)
		IkMath.mat3MulTransB(ryAlpha, 0, qStance, 0, tmp, 0)
		IkMath.mat3Mul(tmp, 0, ryNegAlpha, 0, tmp2, 0)
		IkMath.mat3Mul(tmp2, 0, rRaw0, 0, outRRawStandEff9, 0)
		return alphaEff
	}

	// -----------------------------------------------------------------------
	// Internal numeric utilities
	// -----------------------------------------------------------------------

	internal fun softplus(x: Double, beta: Double): Double {
		val z = beta * x
		if (z > 20.0) return z / beta
		if (z < -30.0) return 0.0
		return ln1p(exp(z)) / beta
	}

	internal fun sigmoid(x: Double): Double {
		if (x >= 20.0) return 1.0
		if (x <= -20.0) return 0.0
		return 1.0 / (1.0 + exp(-x))
	}

	/**
	 * Strictly convex Pseudo-Huber residual matching `0.5 * r(z)^2 = delta^2 * (sqrt(1 + (z/delta)^2) - 1)`.
	 * Matches Gaussian `r(z) = z` (`r'(0) = 1`) at small `|z|` without cancellation and grows as `sqrt(2*delta*|z|)`
	 * for large `|z|` (linear loss tail, Card-6 Part A).
	 */
	internal fun pseudoHuberResidual(z: Double, delta: Double): Double {
		val u = z / delta
		val u2 = u * u
		if (u2 < 1e-12) return z
		val mag = delta * sqrt(2.0 * u2 / (sqrt(1.0 + u2) + 1.0))
		return if (z >= 0.0) mag else -mag
	}

	/**
	 * Exact residual for a 1-DoF Student-t(nu=1)/Cauchy prior `0.5 * r(z)^2 = 0.5 * delta^2 * ln(1 + (z/delta)^2)`.
	 * Matches Gaussian `r(z) = z` (`r'(0) = 1`) at small drift (zero Stage-4 variance inflation on clean captures)
	 * while its heavy tail avoids shrinking large constant MEMS turn-on gyro bias into constant mounting `phi`/`dy`.
	 */
	internal fun studentT1Residual(z: Double, delta: Double): Double {
		val u = z / delta
		val u2 = u * u
		if (u2 < 1e-12) return z
		val mag = delta * sqrt(ln1p(u2))
		return if (z >= 0.0) mag else -mag
	}

	internal fun rollingMeanSame(src: DoubleArray, win: Int, out: DoubleArray, n: Int = src.size, psum: DoubleArray = DoubleArray(n + 1)) {
		if (n == 0) return
		val w = max(1, win)
		val halfL = w / 2
		val halfR = w - 1 - halfL
		for (i in 0 until n) psum[i + 1] = psum[i] + src[i]
		val invW = 1.0 / w
		for (i in 0 until n) {
			val lo = max(0, i - halfL)
			val hi = min(n, i + halfR + 1)
			out[i] = (psum[hi] - psum[lo]) * invW
		}
	}

	internal fun percentileCopy(src: DoubleArray, pct: Double): Double {
		if (src.isEmpty()) return 0.0
		val tmp = src.copyOf()
		IkMath.sortInPlace(tmp, tmp.size)
		return IkMath.percentileSorted(tmp, tmp.size, pct)
	}

	// -----------------------------------------------------------------------
	// Stage 0: Compact 40 Hz Preprocessed Stream (bounded memory for 300 s!)
	// -----------------------------------------------------------------------

	internal class PreprocessedStream(
		val fs: Double,
		val dt: Double,
		val n: Int,
		val tSec: DoubleArray,
		val activeSlots: IntArray,
		val rawIdxForSlot: IntArray, // canonical slot 0..10 -> original input slot index (-1 if absent)
		val slotIsImu: BooleanArray, // length MAX_BODY_SLOTS
		val slotHasAccel: BooleanArray, // length MAX_BODY_SLOTS
		val hmdPos: FloatArray, // n * 3
		val hmdVel: FloatArray, // n * 3
		val hmdAcc: FloatArray, // n * 3
		val hmdQuat: FloatArray, // n * 4
		val hmdW: FloatArray, // n * 3
		val hmdAlpha: FloatArray, // n * 3
		val hmdOk: BooleanArray, // n
		val ctrlPos: Array<FloatArray?>, // 2 x (n * 3)
		val ctrlAcc: Array<FloatArray?>, // 2 x (n * 3)
		val ctrlValid: Array<BooleanArray>, // 2 x n
		val hasHandRotInput: Boolean,
		val ctrlRot: Array<FloatArray?>, // 2 x (n * 4) optional filtered hand rot
		val ctrlNeedReset: Array<BooleanArray?>, // 2 x n optional hand needReset
		val ctrlRotUsable: BooleanArray, // 2
		val qFilt: Array<FloatArray?>, // MAX_BODY_SLOTS x (n * 4)
		val aFilt: Array<FloatArray?>, // MAX_BODY_SLOTS x (n * 3)
		val wFilt: Array<FloatArray?>, // MAX_BODY_SLOTS x (n * 3)
		val alphaFilt: Array<FloatArray?>, // MAX_BODY_SLOTS x (n * 3)
		val accelOk: Array<BooleanArray?>,
		val imuOk: Array<BooleanArray?>, // MAX_BODY_SLOTS x n
		val armsResetModes: Array<ArmsResetModes> = Array(MAX_BODY_SLOTS) { ArmsResetModes.BACK },
		val spliceBreakTimes: DoubleArray = DoubleArray(0),
		val priorPolarityO24Idx: IntArray = IntArray(MAX_BODY_SLOTS),
		val priorPolarityQuarantined: BooleanArray = BooleanArray(MAX_BODY_SLOTS),
		var hmdPosRaw: FloatArray? = null, // n * 3 (pre-Butterworth 40 Hz, stitched + bridged)
		var hmdQuatRaw: FloatArray? = null, // n * 4 (pre-Butterworth 40 Hz, aligned + bridged)
		var hmdFiltOk: BooleanArray? = null, // n (exact filter-valid chunk mask)
		val qRawU: Array<FloatArray?> = arrayOfNulls(MAX_BODY_SLOTS), // MAX_BODY_SLOTS x (n * 4)
		val aRawU: Array<FloatArray?> = arrayOfNulls(MAX_BODY_SLOTS), // MAX_BODY_SLOTS x (n * 3)
		val qFiltOk: Array<BooleanArray?> = arrayOfNulls(MAX_BODY_SLOTS), // MAX_BODY_SLOTS x n
		val aFiltOk: Array<BooleanArray?> = arrayOfNulls(MAX_BODY_SLOTS), // MAX_BODY_SLOTS x n
		val ctrlPosRaw: Array<FloatArray?> = arrayOfNulls(2), // 2 x (n * 3), pre-Butterworth 40 Hz (Ch A)
		val ctrlRotRaw: Array<FloatArray?> = arrayOfNulls(2), // 2 x (n * 4), aligned pre-Butterworth 40 Hz (Ch A)
		val ctrlFiltOk: Array<BooleanArray?> = arrayOfNulls(2), // 2 x n (Ch A)
		val ctrlRotFiltOk: Array<BooleanArray?> = arrayOfNulls(2), // 2 x n (Ch A)
	) {
		fun release() {
			qFilt.fill(null)
			aFilt.fill(null)
			wFilt.fill(null)
			alphaFilt.fill(null)
			imuOk.fill(null)
			accelOk.fill(null)
			ctrlPos.fill(null)
			ctrlAcc.fill(null)
			ctrlRot.fill(null)
			ctrlNeedReset.fill(null)
			hmdPosRaw = null
			hmdQuatRaw = null
			hmdFiltOk = null
			qRawU.fill(null)
			aRawU.fill(null)
			qFiltOk.fill(null)
			aFiltOk.fill(null)
			ctrlPosRaw.fill(null)
			ctrlRotRaw.fill(null)
			ctrlFiltOk.fill(null)
			ctrlRotFiltOk.fill(null)
		}
	}

	internal class StandAnchorResult(
		val i0: Int,
		val t0Sec: Double,
		val yStandHmd: Double,
		val yHighP95: Double,
		val rHmd0: DoubleArray, // 9
		val psiHmd0: Double,
		val rRaw0: Array<DoubleArray>, // MAX_BODY_SLOTS x 9
	)

	internal fun finiteBone(bones: DoubleArray, idx: Int, default: Double): Double {
		if (idx < bones.size) {
			val v = bones[idx]
			if (v.isFinite()) return v
		}
		return default
	}

	internal fun slimevrBonesToInternal(bones13: DoubleArray): DoubleArray {
		val lHead = finiteBone(bones13, BONE_HEAD, 0.10)
		val lNeck = finiteBone(bones13, BONE_NECK, 0.085)
		val lUch = finiteBone(bones13, BONE_UPPER_CHEST, 0.180)
		val lCh = finiteBone(bones13, BONE_CHEST, 0.180)
		val lWa = finiteBone(bones13, BONE_WAIST, 0.215)
		val lSp = lUch + lCh + lWa
		val dSpl = (lUch + lCh) - 0.6154 * lSp
		val lHip = finiteBone(bones13, BONE_HIP, 0.040)
		val wHip = finiteBone(bones13, BONE_HIPS_WIDTH, 0.260)
		val lTh = finiteBone(bones13, BONE_UPPER_LEG, 0.410)
		val lLleg = finiteBone(bones13, BONE_LOWER_LEG, 0.495)
		val hAnk = 0.125 * lLleg
		val lTi = max(0.20, lLleg - hAnk)
		val wSh = finiteBone(bones13, BONE_SHOULDERS_WIDTH, 0.360)
		val dSh = finiteBone(bones13, BONE_SHOULDERS_DISTANCE, 0.090)
		val lUa = finiteBone(bones13, BONE_UPPER_ARM, 0.310)
		val lLa = finiteBone(bones13, BONE_LOWER_ARM, 0.290)
		return doubleArrayOf(lHead, lNeck, lSp, dSpl, lHip, wHip, lTh, lTi, hAnk, wSh, dSh, lUa, lLa)
	}

	internal val DEFAULT_INTERNAL_BONES13: DoubleArray = slimevrBonesToInternal(DoubleArray(0))

	// -----------------------------------------------------------------------
	// Public Entry Point
	// -----------------------------------------------------------------------

	internal class PostSwapPolarityMasks(
		val quarantinedMask: Int,
		val faultMask: Int,
		val evaluatedMask: Int,
	)

	private class AssembledSolveOutput(
		val result: SolveResult,
		val rSensorToBone: Array<DoubleArray>,
		val mountConfident: BooleanArray,
	)

	private fun buildFallbackResult(config: SolveConfig, kSlots: Int, msg: String): SolveResult {
		val bones = DoubleArray(NUM_BONES) { finiteBone(config.initialBoneLengthsM, it, 0.1) }
		val eye = bones[BONE_NECK] +
			bones[BONE_UPPER_CHEST] +
			bones[BONE_CHEST] +
			bones[BONE_WAIST] +
			bones[BONE_HIP] +
			bones[BONE_UPPER_LEG] +
			bones[BONE_LOWER_LEG]
		return SolveResult(
			solved = false, message = msg,
			boneLengthsM = bones, boneSigmaM = DoubleArray(NUM_BONES) { 0.10 }, boneGamma = DoubleArray(NUM_BONES),
			eyeHeightM = eye, eyeHeightSigmaM = 0.25, eyeHeightGamma = 0.0,
			estimatedFullHeightM = eye / EYE_TO_FULL_RATIO, hmdStandYM = eye,
			yFloorM = config.yFloorHintM, yFloorSigmaM = 0.70, zFloor = 0.0, floorMismatchDetected = false,
			footSlideOldCm = 0.0, footSlideNewCm = 0.0, floorBranch = "fallback", w6t = 0.70,
			standLocked = false, standRefIdx = 0, worldYawStandRad = 0.0,
			qRawStandEff = Array(MAX_BODY_SLOTS) { Quaternion.IDENTITY },
			rSensorToBone = Array(MAX_BODY_SLOTS) { IkMath.identityMat3() },
			alphaRad = DoubleArray(MAX_BODY_SLOTS), phiWorldRad = DoubleArray(MAX_BODY_SLOTS),
			stanceDyRad = DoubleArray(MAX_BODY_SLOTS), slouchXZRad = DoubleArray(MAX_BODY_SLOTS * 2),
			endDriftRad = DoubleArray(MAX_BODY_SLOTS), mountSigmaDeg = DoubleArray(MAX_BODY_SLOTS) { 180.0 },
			mountGamma = DoubleArray(MAX_BODY_SLOTS), mountConfident = BooleanArray(MAX_BODY_SLOTS),
			connected = BooleanArray(MAX_BODY_SLOTS), peakTiltDeg = DoubleArray(MAX_BODY_SLOTS),
			planarity = DoubleArray(MAX_BODY_SLOTS), walkFwdSamples = 0,
			armsSolved = false, armFrames = 0, armRmsCm = 0.0, armSummary = "No arm data",
			headTurnFrames = 0, squatBendFrames = 0,
			strapWarmStart = null, strapGamma = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
			accelPolarityO24Idx = IntArray(MAX_BODY_SLOTS), accelPolarityQuarantinedMask = 0,
			accelPolarityFaults = emptyList(), predictedSlots = IntArray(kSlots) { -1 },
			swapCandidates = emptyList(), swapSnrLr = 0.0, swapLrConfident = false,
			armSidesKnown = false, swapBayesLogFactor = 0.0, chi2PerDof = 0.0, lmIterations = 0,
			rawSlotForCanonical = IntArray(MAX_BODY_SLOTS) { -1 },
			accelPolarityFaultMask = 0, accelPolarityEvaluatedMask = 0,
		)
	}

	internal fun buildPostSwapPolarityMasks(activeSlots: IntArray, pol: PolarityReport): PostSwapPolarityMasks {
		var quarantinedMask = 0
		var faultMask = 0
		var evaluatedMask = 0
		for (k in activeSlots) {
			val bit = 1 shl k
			if (pol.quarantinedForSolver[k]) {
				quarantinedMask = quarantinedMask or bit
				faultMask = faultMask or bit
			} else if (pol.o24Idx[k] != IkMath.O24_IDX_IDENTITY) {
				faultMask = faultMask or bit
			}
			if (pol.evaluatedForSlot[k]) {
				evaluatedMask = evaluatedMask or bit
			}
		}
		return PostSwapPolarityMasks(quarantinedMask, faultMask, evaluatedMask)
	}

	private fun assembleMountAndSolveResult(
		kSlots: Int,
		activeSlots: IntArray,
		rawIdxForSlot: IntArray,
		stand: StandAnchorResult,
		coresets: ChainCoresets,
		roleCheck: RoleCheckResult,
		pol: PolarityReport,
		polMasks: PostSwapPolarityMasks,
		mapOut: MapSolveOutput,
		fixedBoneLengths: Boolean,
		torsoYawTravelDeg: Double,
	): AssembledSolveOutput {
		val connected = BooleanArray(MAX_BODY_SLOTS)
		val rSensorToBone = Array(MAX_BODY_SLOTS) { IkMath.identityMat3() }
		val qRawStandEff = Array(MAX_BODY_SLOTS) { Quaternion.IDENTITY }
		val alphaRad = DoubleArray(MAX_BODY_SLOTS)
		val mountConfident = BooleanArray(MAX_BODY_SLOTS)
		val rStandEff9 = DoubleArray(9)
		for (k in activeSlots) {
			connected[k] = true
			alphaRad[k] = computeStandCanonicalMount(
				stand.rRaw0[k],
				mapOut.psiBody0,
				mapOut.phiWorld[k],
				mapOut.stanceDy[k],
				mapOut.slouchXZ[k * 2 + 0],
				mapOut.slouchXZ[k * 2 + 1],
				rSensorToBone[k],
				rStandEff9,
			)
			qRawStandEff[k] = IkMath.mat3ToQuat(rStandEff9, 0)
			val gammaK = mapOut.mountGamma[k]
			val sigmaDegK = mapOut.mountSigmaDeg[k]
			mountConfident[k] = gammaK.isFinite() &&
				sigmaDegK.isFinite() &&
				gammaK >= 0.35 &&
				sigmaDegK >= 0.0 &&
				sigmaDegK <= 20.0
		}
		val armGammaMin = min(mapOut.bonesGamma13[BONE_UPPER_ARM], mapOut.bonesGamma13[BONE_LOWER_ARM])
		val armsSolved = coresets.arms.isNotEmpty() &&
			(fixedBoneLengths || armGammaMin >= 0.25) &&
			mapOut.armRmsCm <= 5.0 &&
			mapOut.armBentElbowOk
		val armCalMask = (if (armsSolved && mountConfident[SLOT_L_UA]) 1 else 0) or
			(if (armsSolved && mountConfident[SLOT_R_UA]) 2 else 0)
		val armGripRayAndDist = filterArmGripRayForMask(mapOut.armGripRayAndDist, armCalMask)
		val zFloorRaw = abs(mapOut.rawFloorOffsetM) / max(mapOut.yFloorRawSigmaM, 1e-4)
		val floorMismatch = abs(mapOut.rawFloorOffsetM) >= 0.05 && zFloorRaw >= 2.5
		val predictedSlots = IntArray(kSlots) { -1 }
		val rawSlotForCanonical = IntArray(MAX_BODY_SLOTS) { -1 }
		for (canSlot in activeSlots) {
			val origRaw = rawIdxForSlot[canSlot]
			if (origRaw in 0 until kSlots) {
				predictedSlots[origRaw] = canSlot
				rawSlotForCanonical[canSlot] = origRaw
			}
		}
		val armSummary = when {
			armsSolved -> "Arms solved (${coresets.arms.size} side(s), RMS ${String.format(java.util.Locale.ROOT, "%.2f", mapOut.armRmsCm)} cm)"
			coresets.arms.isEmpty() -> "No active arm controllers"
			else -> "Arm motion insufficient for confident length solve (RMS ${String.format(java.util.Locale.ROOT, "%.2f", mapOut.armRmsCm)} cm)"
		}
		val solveRes = SolveResult(
			solved = true, message = "Unified SysID converged (${mapOut.lmIterations} LM iters, branch=${mapOut.floorBranch})",
			boneLengthsM = mapOut.bones13, boneSigmaM = mapOut.bonesSigma13, boneGamma = mapOut.bonesGamma13,
			eyeHeightM = mapOut.eyeHeightM, eyeHeightSigmaM = mapOut.eyeHeightSigmaM, eyeHeightGamma = mapOut.eyeHeightGamma,
			estimatedFullHeightM = mapOut.eyeHeightM / EYE_TO_FULL_RATIO, hmdStandYM = stand.yStandHmd,
			yFloorM = mapOut.yFloorM, yFloorSigmaM = mapOut.yFloorSigmaM, zFloor = mapOut.zFloor,
			floorMismatchDetected = floorMismatch, footSlideOldCm = mapOut.footSlideOldCm, footSlideNewCm = mapOut.footSlideNewCm,
			floorBranch = mapOut.floorBranch, w6t = mapOut.w6t,
			standLocked = true, standRefIdx = stand.i0, worldYawStandRad = mapOut.psiBody0,
			qRawStandEff = qRawStandEff, rSensorToBone = rSensorToBone, alphaRad = alphaRad,
			phiWorldRad = mapOut.phiWorld, stanceDyRad = mapOut.stanceDy, slouchXZRad = mapOut.slouchXZ,
			endDriftRad = mapOut.endDrift, mountSigmaDeg = mapOut.mountSigmaDeg, mountGamma = mapOut.mountGamma,
			mountConfident = mountConfident, connected = connected,
			peakTiltDeg = coresets.peakTiltDeg, planarity = coresets.planarity, walkFwdSamples = coresets.walkFwdSamples,
			armsSolved = armsSolved, armFrames = coresets.totalArmFrames, armRmsCm = mapOut.armRmsCm, armSummary = armSummary,
			headTurnFrames = coresets.headTurnFrames, squatBendFrames = coresets.squatBendFrames,
			strapWarmStart = mapOut.strapWarmStart, strapGamma = mapOut.strapGamma,
			accelPolarityO24Idx = pol.o24Idx, accelPolarityQuarantinedMask = polMasks.quarantinedMask,
			accelPolarityFaults = pol.faults, predictedSlots = predictedSlots,
			swapCandidates = roleCheck.swapCandidates, swapSnrLr = roleCheck.snrLr, swapLrConfident = roleCheck.lrConfident,
			armSidesKnown = roleCheck.armKnown, swapBayesLogFactor = roleCheck.margin,
			chi2PerDof = mapOut.chi2PerDof, lmIterations = mapOut.lmIterations,
			rawFloorOffsetM = mapOut.rawFloorOffsetM, rawSlotForCanonical = rawSlotForCanonical,
			accelPolarityFaultMask = polMasks.faultMask, accelPolarityEvaluatedMask = polMasks.evaluatedMask,
			torsoYawTravelDeg = torsoYawTravelDeg,
			armCalMask = armCalMask, armGripRayAndDist = armGripRayAndDist,
		)
		return AssembledSolveOutput(solveRes, rSensorToBone, mountConfident)
	}

	private fun filterArmGripRayForMask(raw: DoubleArray?, armCalMask: Int): DoubleArray? {
		if (raw == null || raw.size < 8 || armCalMask == 0) return null
		val out = DoubleArray(8)
		var any = false
		for (side in 0..1) {
			if ((armCalMask and (1 shl side)) == 0) continue
			val base = side * 4
			val d = raw[base + 3]
			if (d.isFinite() && d > 0.20 && d < 0.55) {
				out[base + 0] = raw[base + 0]
				out[base + 1] = raw[base + 1]
				out[base + 2] = raw[base + 2]
				out[base + 3] = d
				any = true
			}
		}
		return if (any) out else null
	}

	internal fun runRoleVerificationScoped(
		proc: PreprocessedStream,
		stand: StandAnchorResult,
		quarantined: BooleanArray,
		enable: Boolean,
		blindMode: Boolean,
	): RoleCheckResult {
		if (!enable || proc.activeSlots.size < 4) {
			val idMap = IntArray(MAX_BODY_SLOTS) { -1 }
			for (k in proc.activeSlots) idMap[k] = k
			return RoleCheckResult(false, idMap, 0.0, 0.0, emptyList())
		}
		// Memory Barrier #1: scope ~10.1 MiB RoleScratch inside this helper so it is
		// 100% unreachable and GC-eligible before Stage 2 buildChainCoresets allocates.
		val roleWork = RoleScratch(proc.n)
		return verifyAndReassignRoles(
			proc = proc,
			stand = stand,
			quarantined = quarantined,
			blindMode = blindMode,
			pacer = null,
			work = roleWork,
			enable = true,
		)
	}

	fun solve(input: CaptureInput, config: SolveConfig): SolveResult = solveWithStrapFitAndSpliceFlag(
		input = input,
		config = config,
		computeFitReport = false,
	).result

	internal fun solveWithStrapFitAndSpliceFlag(
		input: CaptureInput,
		config: SolveConfig,
		computeFitReport: Boolean = true,
		priorUInBnew: Array<DoubleArray>? = null,
		priorValidMask: Int = 0,
		priorRRightOldQ4: DoubleArray? = null,
		priorHasMnt: BooleanArray? = null,
	): SolveWithStrapFitOutcome {
		var proc: PreprocessedStream? = null
		try {
			// Stage 0A: Zero-phase 40 Hz streaming preprocessing
			proc = preprocessCapture(input)
				?: return SolveWithStrapFitOutcome(
					result = buildFallbackResult(config, input.kSlots, "Capture too short or no connected body trackers"),
					fitReport = buildEmptyStrapFitReport(),
					hasSpliceBreaks = false,
				)

			// Stage 0B: O_24 accel polarity verification via iterative sparse peeling (IMU slots only!)
			val pol = detectAndHandleAccelPolarity(proc, mode = config.polarityMode)

			// Stage 1A: Floor-invariant stand anchor t_0 (or external StandLock passthrough)
			var stand = selectStandAnchor(
				proc = proc,
				standAnchor = config.standAnchor,
				work = StandAnchorScratch(proc.n),
				useAllSlotsForCore = config.blindUnassignedMode,
			)

			// Stage 1B: Centered Bayes-factor role verification + forearm-sphere constancy
			val roleCheck = runRoleVerificationScoped(
				proc = proc,
				stand = stand,
				quarantined = pol.quarantinedForSolver,
				enable = config.enableRoleVerification,
				blindMode = config.blindUnassignedMode,
			)
			if (config.blindUnassignedMode && !roleCheck.identified) {
				return SolveWithStrapFitOutcome(
					result = buildFallbackResult(config, input.kSlots, "Not enough shared motion to identify every tracker"),
					fitReport = buildEmptyStrapFitReport(),
					hasSpliceBreaks = proc.spliceBreakTimes.isNotEmpty(),
				)
			}
			if (roleCheck.swapped) {
				applyRolePermutationInPlace(proc, stand, pol, roleCheck.permToCanonical)
				if (config.standAnchor == null) {
					// Re-anchor stand on now-canonical core slots (0..6) for exact permutation invariance.
					stand = selectStandAnchor(proc, null, StandAnchorScratch(proc.n), useAllSlotsForCore = false)
				}
			}

			// Stage 2: Independent per-chain pose-space FPS coresets ("white balls on water")
			val coresets = buildChainCoresets(proc, stand)

			// Stage 1C: Exact global S^1 azimuth basin search
			val s1Init = globalS1AzimuthInit(proc, stand, coresets, pol.quarantinedForSolver, config)

			// Snapshot metadata needed for Stage 3/4, then IMMEDIATELY release full-length Stage 0/1/2 arrays!
			val activeSlots = proc.activeSlots.copyOf()
			val slotIsImu = proc.slotIsImu.copyOf()
			val slotHasAccel = proc.slotHasAccel.copyOf()
			val rawIdxForSlot = proc.rawIdxForSlot.copyOf()
			val durSec = max(proc.tSec[proc.n - 1] - proc.tSec[0], proc.dt)
			val tStartSec = proc.tSec[0]
			val tEndSec = proc.tSec[proc.n - 1]
			val spliceBreakTimes = proc.spliceBreakTimes.copyOf()
			val hasSpliceBreaks = spliceBreakTimes.isNotEmpty()
			val torsoYawTravelDeg = computeTorsoYawTravelDeg(proc)
			proc.release()
			proc = null

			if (coresets.arms.isNotEmpty()) {
				resolveArmWristTargets(coresets, s1Init, config)
			}

			val polMasks = buildPostSwapPolarityMasks(activeSlots, pol)

			// Prior rows belong to old *roles*, not the discovery order of a capture.
			// Exclude moved and quarantined endpoints before the fit, not only
			// during verification. Missing rows use the anatomical cold prior.
			val oldRoles = roleCheck.permToCanonical
			val fitConfig = if (config.uNomPriors != null && (roleCheck.swapped || polMasks.quarantinedMask != 0)) {
				val keep = ContinuousMountingCalibrator.buildAllowKeepMask(oldRoles, polMasks.quarantinedMask)
				val prior = config.uNomPriors.copyOf()
				for (e in keep.indices) if (!keep[e] && e < prior.size) prior[e] = DoubleArray(0)
				config.copy(uNomPriors = prior)
			} else {
				config
			}

			// Stage 3 & 4: Unified Lie-Group MAP Bundle Adjustment + Huber-White Sandwich Laplace Covariance
			val mapBundle = solveUnifiedMap(
				activeSlots = activeSlots,
				slotIsImu = slotIsImu,
				slotHasAccel = slotHasAccel,
				quarantined = pol.quarantinedForSolver,
				quarantinedMask = polMasks.quarantinedMask,
				durSec = durSec,
				tStartSec = tStartSec,
				tEndSec = tEndSec,
				spliceBreakTimes = spliceBreakTimes,
				stand = stand,
				coresets = coresets,
				s1Init = s1Init,
				config = fitConfig,
				torsoYawTravelDeg = torsoYawTravelDeg,
			)
			val mapOut = mapBundle.mapOut
			val assembled = assembleMountAndSolveResult(
				kSlots = input.kSlots,
				activeSlots = activeSlots,
				rawIdxForSlot = rawIdxForSlot,
				stand = stand,
				coresets = coresets,
				roleCheck = roleCheck,
				pol = pol,
				polMasks = polMasks,
				mapOut = mapOut,
				fixedBoneLengths = config.fixedBoneLengths,
				torsoYawTravelDeg = torsoYawTravelDeg,
			)
			val fitReport = if (computeFitReport) {
				evaluateStrapPriorFitReport(
					ctx = mapBundle.ctx,
					stage3 = mapBundle.stage3,
					bonesOut = mapOut.bones13,
					strapGamma = mapOut.strapGamma,
					minCompGamma = mapBundle.minCompGamma,
					strapWarmStart = mapOut.strapWarmStart,
					rSensorToBone = assembled.rSensorToBone,
					priorRoles = oldRoles,
					mountConfident = assembled.mountConfident,
					priorUInBnew = priorUInBnew,
					priorValidMask = priorValidMask,
					priorRRightOldQ4 = priorRRightOldQ4,
					priorHasMnt = priorHasMnt,
					precomputedEdgeEqs = mapBundle.strapEdgeEqs,
				)
			} else {
				buildEmptyStrapFitReport(mapOut.strapGamma, mapBundle.minCompGamma)
			}
			return SolveWithStrapFitOutcome(
				result = assembled.result,
				fitReport = fitReport,
				hasSpliceBreaks = hasSpliceBreaks,
				torsoYawTravelDeg = torsoYawTravelDeg,
			)
		} finally {
			proc?.release()
		}
	}
}

/** Cancellation is cooperative. Inference never commits results itself. */
internal fun checkCalculation(pacer: CooperativePacer? = null) {
	if (Thread.currentThread().isInterrupted || pacer?.maybeYieldNow() == true) {
		throw java.util.concurrent.CancellationException()
	}
}

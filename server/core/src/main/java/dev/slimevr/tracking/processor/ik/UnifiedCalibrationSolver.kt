package dev.slimevr.tracking.processor.ik

import dev.slimevr.config.ArmsResetModes
import dev.slimevr.tracking.trackers.Tracker
import dev.slimevr.tracking.trackers.udp.UDPDevice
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

/** Frozen physical-tracker & hardware-generation snapshot for calibration handoff. */
class PolarityBindingSnapshot(
	val trackers: Array<Tracker?>,
	val hwGen: LongArray,
	val protoVer: IntArray,
	val priorO24IkMath: IntArray,
	val priorConfirmedQuar: BooleanArray,
)

internal fun trackerProtocolVersion(tr: Tracker?): Int = (tr?.device as? UDPDevice)?.protocolVersion ?: -1

internal fun makeEmptyPolaritySnapshot(kSlots: Int): PolarityBindingSnapshot {
	val k = max(0, kSlots)
	return PolarityBindingSnapshot(
		trackers = arrayOfNulls(k),
		hwGen = LongArray(k) { -1L },
		protoVer = IntArray(k) { -1 },
		priorO24IkMath = IntArray(k),
		priorConfirmedQuar = BooleanArray(k),
	)
}

internal fun recordPolaritySnapshotSlot(snap: PolarityBindingSnapshot, bi: Int, tr: Tracker?) {
	if (bi !in snap.trackers.indices) return
	if (tr == null || !IkDefaults.isPhysicalImuWithAccel(tr)) return
	val prevTr = snap.trackers[bi]
	if (prevTr == null) {
		var g0 = tr.accelPolarityHwGen
		var pv = trackerProtocolVersion(tr)
		var quar = tr.accelPolarityConfirmedQuarantine
		val trusted = tr.accelPolarityTrusted
		val rawOp = tr.accelPolarityOp
		var opM = if (!quar && trusted && rawOp in 1 until IkDefaults.O24_COUNT) {
			IkDefaults.ikDefaultsO24ToIkMathO24(rawOp)
		} else {
			0
		}
		val g1 = tr.accelPolarityHwGen
		if (g1 != g0) {
			g0 = g1
			pv = trackerProtocolVersion(tr)
			quar = false
			opM = 0
		}
		snap.trackers[bi] = tr
		snap.hwGen[bi] = g0
		snap.protoVer[bi] = pv
		snap.priorO24IkMath[bi] = opM
		snap.priorConfirmedQuar[bi] = quar
	} else if (
		prevTr !== tr ||
		tr.accelPolarityHwGen != snap.hwGen[bi] ||
		trackerProtocolVersion(tr) != snap.protoVer[bi]
	) {
		snap.priorO24IkMath[bi] = 0
		snap.priorConfirmedQuar[bi] = false
	}
}

internal fun snapshotPriorPolarity(trackers: Array<out Tracker?>): PolarityBindingSnapshot {
	val snap = makeEmptyPolaritySnapshot(trackers.size)
	for (bi in trackers.indices) {
		recordPolaritySnapshotSlot(snap, bi, trackers[bi])
	}
	return snap
}

internal fun revalidatePolaritySnapshotInPlace(
	snap: PolarityBindingSnapshot,
	currentTrackers: Array<out Tracker?>? = null,
) {
	for (bi in snap.trackers.indices) {
		val snapTr = snap.trackers[bi] ?: continue
		val curTr = if (currentTrackers == null || bi !in currentTrackers.indices) snapTr else currentTrackers[bi]
		if (
			curTr !== snapTr ||
			curTr.accelPolarityHwGen != snap.hwGen[bi] ||
			trackerProtocolVersion(curTr) != snap.protoVer[bi]
		) {
			snap.priorO24IkMath[bi] = 0
			snap.priorConfirmedQuar[bi] = false
		}
	}
}

/**
 * Unified Continuous Full-Body System Identification (SysID) calibration engine.
 *
 * Pure-Kotlin FP64, zero external dependencies, Android API 26 clean, and `-Xmx128M` / `300 s` safe.
 * Jointly solves for skeleton bone lengths (or holds them strictly fixed when
 * [SolveConfig.fixedBoneLengths] is true), arbitrary `SO(3)` tracker mounting orientations,
 * continuous playspace floor offset `yFloorM`, 3D strap lever arms `uHat`, per-IMU yaw-drift
 * splines `dpsi_i(t)`, `O_24` accelerometer polarity quarantine, role verification, and
 * block-clustered Huber-White sandwich Laplace covariance (`sigma_post`, `gamma_j`).
 *
 * External 6-DoF optical trackers (`isImu == false` or `hasAcceleration == false`) are gated out of
 * Stage 0 `O_24` polarity checks, `R5` `zpSVF4` accel edges, IMU-accel role terms, and `R8`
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

	// Card-6 defaults (runtime-parameterized via SolveConfig)
	// Stage 3A closed-chain body/leg slots retain heavy-tailed Student-t(1) (4.2 deg/min scale,
	// 0.06 deg/s/sqrt(s) BI) paired with duration-scaled box bounds; Stage 3B open-chain floating
	// upper-arm slots default to strictly convex Pseudo-Huber (r8ArmUsePseudoHuber = true, d = 3.0)
	// to eliminate redescending Cauchy cliff runaway under unmodeled scapula protraction.
	const val DEFAULT_R8_SIGMA_BIAS_DEG = 0.07
	const val DEFAULT_R8_Q_BI_DEG = 0.06
	const val DEFAULT_R8_USE_PSEUDO_HUBER = false
	const val DEFAULT_R8_ARM_USE_PSEUDO_HUBER = true
	const val DEFAULT_R8_PSEUDO_HUBER_D = 3.0
	const val DEFAULT_SPINE_COPL_SIGMA_RAD = 0.065
	const val DEFAULT_SPINE_PRIOR_NEFF_NORM = true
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
		/** Uses [IkMath] O_24 ordering (0=I, 1=Rx180, 2=Ry180, 3=Rz180); never pass directly into Tracker.accelPolarityOp (which uses [IkDefaults] ordering). */
		val o24Index: Int,
		val label: String,
		val votes: Int,
		val r2: Double,
		val vertCorr: Double,
	)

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
		val connPerSlot: BooleanArray?,
		val freshPerSlot: BooleanArray?,
		val qRaw: FloatArray,
		val aRaw: FloatArray,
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
		val trackerWorldPos: FloatArray? = null,
		val hasTrackerWorldPos: BooleanArray? = null,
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
		val enableO24PolarityCheck: Boolean = true,
		val enableRoleVerification: Boolean = true,
		val blindUnassignedMode: Boolean = false,
		val enableDriftSplines: Boolean = true,
		val computeStrapWarmStart: Boolean = true,
		val pacer: CooperativePacer? = null,
		val polarityMode: String = "auto",
		val uniformSampling: Boolean = true,
		val fsWork: Double = 40.0,
		val handOffsetY: Double = R_RAD_CTRL,
		val handOffsetZ: Double = R_AX_CTRL,
		// Runtime-parameterized Card-6 physics fields
		val r8SigmaBiasDeg: Double = DEFAULT_R8_SIGMA_BIAS_DEG,
		val r8QBiDeg: Double = DEFAULT_R8_Q_BI_DEG,
		val r8UsePseudoHuber: Boolean = DEFAULT_R8_USE_PSEUDO_HUBER,
		val r8PseudoHuberD: Double = DEFAULT_R8_PSEUDO_HUBER_D,
		val spineCoplSigmaRad: Double = DEFAULT_SPINE_COPL_SIGMA_RAD,
		val spinePriorNeffNorm: Boolean = DEFAULT_SPINE_PRIOR_NEFF_NORM,
		val armSigDistM: Double = DEFAULT_ARM_SIG_DIST_M,
		val r8ArmUsePseudoHuber: Boolean = DEFAULT_R8_ARM_USE_PSEUDO_HUBER,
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
		val mermaidRefined: Boolean,
		val mermaidDeltaDeg: DoubleArray,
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
		val swapBayesLogFactor: Double,
		// 7. Diagnostics
		val chi2PerDof: Double,
		val lmIterations: Int,
		val rawFloorOffsetM: Double = 0.0,
		val rawSlotForCanonical: IntArray = IntArray(MAX_BODY_SLOTS) { it },
		val accelPolarityFaultMask: Int = 0,
		val accelPolarityEvaluatedMask: Int = 0,
		val torsoYawTravelDeg: Double = 0.0,
	)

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

	internal fun buildKWorldOnMat3(
		r: DoubleArray,
		rOff: Int,
		wx: Double,
		wy: Double,
		wz: Double,
		ax: Double,
		ay: Double,
		az: Double,
		out9: DoubleArray,
		outOff: Int,
	) {
		// K_w = [alpha]_x + [omega]_x^2
		val kw0 = -(wy * wy + wz * wz)
		val kw1 = -az + wx * wy
		val kw2 = ay + wx * wz
		val kw3 = az + wx * wy
		val kw4 = -(wx * wx + wz * wz)
		val kw5 = -ax + wy * wz
		val kw6 = -ay + wx * wz
		val kw7 = ax + wy * wz
		val kw8 = -(wx * wx + wy * wy)
		val r0 = r[rOff + 0]
		val r1 = r[rOff + 1]
		val r2 = r[rOff + 2]
		val r3 = r[rOff + 3]
		val r4 = r[rOff + 4]
		val r5 = r[rOff + 5]
		val r6 = r[rOff + 6]
		val r7 = r[rOff + 7]
		val r8 = r[rOff + 8]
		out9[outOff + 0] = kw0 * r0 + kw1 * r3 + kw2 * r6
		out9[outOff + 1] = kw0 * r1 + kw1 * r4 + kw2 * r7
		out9[outOff + 2] = kw0 * r2 + kw1 * r5 + kw2 * r8
		out9[outOff + 3] = kw3 * r0 + kw4 * r3 + kw5 * r6
		out9[outOff + 4] = kw3 * r1 + kw4 * r4 + kw5 * r7
		out9[outOff + 5] = kw3 * r2 + kw4 * r5 + kw5 * r8
		out9[outOff + 6] = kw6 * r0 + kw7 * r3 + kw8 * r6
		out9[outOff + 7] = kw6 * r1 + kw7 * r4 + kw8 * r7
		out9[outOff + 8] = kw6 * r2 + kw7 * r5 + kw8 * r8
	}

	internal fun rollingMeanSame(src: DoubleArray, win: Int, out: DoubleArray) {
		val n = src.size
		if (n == 0) return
		val w = max(1, win)
		val halfL = w / 2
		val halfR = w - 1 - halfL
		val psum = DoubleArray(n + 1)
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

	internal fun zeroPhaseFilterChunks(
		x: DoubleArray,
		n: Int,
		d: Int,
		t: DoubleArray,
		valid: BooleanArray,
		tauS: Double,
		scratch: IkMath.ZpFilterScratch,
		out: DoubleArray,
		chunkIn: DoubleArray,
		chunkOut: DoubleArray,
		chunkT: DoubleArray,
		pacer: CooperativePacer?,
	) {
		if (x !== out) System.arraycopy(x, 0, out, 0, n * d)
		var i = 0
		while (i < n) {
			if (!valid[i]) {
				i++
				continue
			}
			var j = i
			while (j < n && valid[j]) j++
			val len = j - i
			if (len >= 12) {
				System.arraycopy(t, i, chunkT, 0, len)
				System.arraycopy(x, i * d, chunkIn, 0, len * d)
				IkMath.zpFiltFiltExactWithScratch(
					x = chunkIn,
					n = len,
					d = d,
					t = chunkT,
					tauS = tauS,
					zeta = 0.7071067811865476,
					gapResetS = GAP_RESET_S,
					out = chunkOut,
					scratch = scratch,
					pacer = pacer,
				)
				System.arraycopy(chunkOut, 0, out, i * d, len * d)
			}
			i = j
		}
	}

	internal fun omegaWorldFromQuats(
		qFlat: DoubleArray,
		n: Int,
		dt: Double,
		outW3: DoubleArray,
		valid: BooleanArray? = null,
	) {
		outW3.fill(0.0, 0, n * 3)
		if (valid == null) {
			if (n < 3) return
		} else if (n <= 1) {
			return
		}
		val rPrev = DoubleArray(9)
		val rNext = DoubleArray(9)
		val dR = DoubleArray(9)
		val rv = DoubleArray(3)
		val invDt = 1.0 / max(dt, 1e-4)
		val inv2Dt = 0.5 * invDt
		if (valid == null) {
			for (i in 1 until n - 1) {
				val pOff = (i - 1) * 4
				val nOff = (i + 1) * 4
				IkMath.quatToMat3(qFlat[pOff], qFlat[pOff + 1], qFlat[pOff + 2], qFlat[pOff + 3], rPrev, 0)
				IkMath.quatToMat3(qFlat[nOff], qFlat[nOff + 1], qFlat[nOff + 2], qFlat[nOff + 3], rNext, 0)
				IkMath.mat3MulTransB(rNext, 0, rPrev, 0, dR, 0)
				IkMath.so3Log(dR, 0, rv, 0)
				val oOff = i * 3
				outW3[oOff + 0] = rv[0] * inv2Dt
				outW3[oOff + 1] = rv[1] * inv2Dt
				outW3[oOff + 2] = rv[2] * inv2Dt
			}
			System.arraycopy(outW3, 3, outW3, 0, 3)
			System.arraycopy(outW3, (n - 2) * 3, outW3, (n - 1) * 3, 3)
			return
		}
		for (i in 0 until n) {
			if (!valid[i]) continue
			val hasPrev = i > 0 && valid[i - 1]
			val hasNext = i + 1 < n && valid[i + 1]
			val pIdx: Int
			val nIdx: Int
			val scale: Double
			when {
				hasPrev && hasNext -> {
					pIdx = i - 1
					nIdx = i + 1
					scale = inv2Dt
				}

				hasNext -> {
					pIdx = i
					nIdx = i + 1
					scale = invDt
				}

				hasPrev -> {
					pIdx = i - 1
					nIdx = i
					scale = invDt
				}

				else -> continue
			}
			val pOff = pIdx * 4
			val nOff = nIdx * 4
			IkMath.quatToMat3(qFlat[pOff], qFlat[pOff + 1], qFlat[pOff + 2], qFlat[pOff + 3], rPrev, 0)
			IkMath.quatToMat3(qFlat[nOff], qFlat[nOff + 1], qFlat[nOff + 2], qFlat[nOff + 3], rNext, 0)
			IkMath.mat3MulTransB(rNext, 0, rPrev, 0, dR, 0)
			IkMath.so3Log(dR, 0, rv, 0)
			val oOff = i * 3
			outW3[oOff + 0] = rv[0] * scale
			outW3[oOff + 1] = rv[1] * scale
			outW3[oOff + 2] = rv[2] * scale
		}
	}

	internal fun uniformGrad(
		src: DoubleArray,
		n: Int,
		d: Int,
		dt: Double,
		out: DoubleArray,
		valid: BooleanArray? = null,
	) {
		if (n <= 1) {
			out.fill(0.0, 0, n * d)
			return
		}
		val invDt = 1.0 / max(dt, 1e-4)
		val inv2Dt = 0.5 * invDt
		if (valid == null) {
			for (c in 0 until d) {
				out[c] = (src[d + c] - src[c]) * invDt
			}
			for (i in 1 until n - 1) {
				val pOff = (i - 1) * d
				val nOff = (i + 1) * d
				val oOff = i * d
				for (c in 0 until d) {
					out[oOff + c] = (src[nOff + c] - src[pOff + c]) * inv2Dt
				}
			}
			val lastOff = (n - 1) * d
			val prevOff = (n - 2) * d
			for (c in 0 until d) {
				out[lastOff + c] = (src[lastOff + c] - src[prevOff + c]) * invDt
			}
			return
		}
		for (i in 0 until n) {
			val oOff = i * d
			if (!valid[i]) {
				for (c in 0 until d) out[oOff + c] = 0.0
				continue
			}
			val hasPrev = i > 0 && valid[i - 1]
			val hasNext = i + 1 < n && valid[i + 1]
			when {
				hasPrev && hasNext -> {
					val pOff = (i - 1) * d
					val nOff = (i + 1) * d
					for (c in 0 until d) out[oOff + c] = (src[nOff + c] - src[pOff + c]) * inv2Dt
				}

				hasNext -> {
					val nOff = (i + 1) * d
					for (c in 0 until d) out[oOff + c] = (src[nOff + c] - src[oOff + c]) * invDt
				}

				hasPrev -> {
					val pOff = (i - 1) * d
					for (c in 0 until d) out[oOff + c] = (src[oOff + c] - src[pOff + c]) * invDt
				}

				else -> {
					for (c in 0 until d) out[oOff + c] = 0.0
				}
			}
		}
	}

	// -----------------------------------------------------------------------
	// O(M) Thomas Tridiagonal VarPro foot-anchor elimination
	// -----------------------------------------------------------------------

	internal class TridiagVarPro(
		val m: Int,
		val lam: DoubleArray,
		val sqrtLam: DoubleArray,
		val kap: DoubleArray,
		val sqrtKap: DoubleArray,
		val off: DoubleArray,
		val invD: DoubleArray,
		val cp: DoubleArray,
	) {
		fun solveXZ(px: DoubleArray, pz: DoubleArray, cxOut: DoubleArray, czOut: DoubleArray, yxWork: DoubleArray, yzWork: DoubleArray) {
			if (m <= 0) return
			if (m == 1) {
				cxOut[0] = px[0]
				czOut[0] = pz[0]
				return
			}
			yxWork[0] = lam[0] * px[0] * invD[0]
			yzWork[0] = lam[0] * pz[0] * invD[0]
			for (i in 1 until m) {
				val o = off[i - 1]
				val id = invD[i]
				yxWork[i] = (lam[i] * px[i] - o * yxWork[i - 1]) * id
				yzWork[i] = (lam[i] * pz[i] - o * yzWork[i - 1]) * id
			}
			cxOut[m - 1] = yxWork[m - 1]
			czOut[m - 1] = yzWork[m - 1]
			for (i in m - 2 downTo 0) {
				val cpi = cp[i]
				cxOut[i] = yxWork[i] - cpi * cxOut[i + 1]
				czOut[i] = yzWork[i] - cpi * czOut[i + 1]
			}
		}

		fun evalCostXZ(px: DoubleArray, pz: DoubleArray, cx: DoubleArray, cz: DoubleArray, yx: DoubleArray, yz: DoubleArray): Double {
			if (m <= 0) return 0.0
			solveXZ(px, pz, cx, cz, yx, yz)
			var cost = 0.0
			var totW = 1e-9
			for (i in 0 until m) {
				val dx = px[i] - cx[i]
				val dz = pz[i] - cz[i]
				val li = lam[i]
				cost += li * (dx * dx + dz * dz)
				totW += li
			}
			for (i in 0 until m - 1) {
				val dx = cx[i + 1] - cx[i]
				val dz = cz[i + 1] - cz[i]
				cost += kap[i] * (dx * dx + dz * dz)
			}
			return cost / totW
		}

		companion object {
			fun factor(lamIn: DoubleArray, kapIn: DoubleArray): TridiagVarPro {
				val m = lamIn.size
				val lam = DoubleArray(m) { max(0.0, lamIn[it]) }
				val sqrtLam = DoubleArray(m) { sqrt(lam[it]) }
				val kapLen = max(0, m - 1)
				val kap = DoubleArray(kapLen) { max(1e-9, kapIn[it]) }
				val sqrtKap = DoubleArray(kapLen) { sqrt(kap[it]) }
				if (m <= 1) {
					return TridiagVarPro(
						m = m,
						lam = lam,
						sqrtLam = sqrtLam,
						kap = kap,
						sqrtKap = sqrtKap,
						off = DoubleArray(0),
						invD = DoubleArray(m) { 1.0 },
						cp = DoubleArray(0),
					)
				}
				val d = DoubleArray(m) { lam[it] + 1e-9 }
				for (i in 0 until m - 1) {
					d[i] += kap[i]
					d[i + 1] += kap[i]
				}
				val off = DoubleArray(m - 1) { -kap[it] }
				val invD = DoubleArray(m)
				val cp = DoubleArray(m - 1)
				invD[0] = 1.0 / d[0]
				cp[0] = off[0] * invD[0]
				for (i in 1 until m) {
					val denom = d[i] - off[i - 1] * cp[i - 1]
					invD[i] = 1.0 / max(denom, 1e-12)
					if (i < m - 1) cp[i] = off[i] * invD[i]
				}
				return TridiagVarPro(m, lam, sqrtLam, kap, sqrtKap, off, invD, cp)
			}
		}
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
		val imuOk: Array<BooleanArray?>, // MAX_BODY_SLOTS x n
		val trackerPosOpt: Array<FloatArray?>, // MAX_BODY_SLOTS x (n * 3) optional 6-DoF optical world pos
		val armsResetModes: Array<ArmsResetModes> = Array(MAX_BODY_SLOTS) { ArmsResetModes.BACK },
		val spliceBreakTimes: DoubleArray = DoubleArray(0),
		val priorPolarityO24Idx: IntArray = IntArray(MAX_BODY_SLOTS),
		val priorPolarityQuarantined: BooleanArray = BooleanArray(MAX_BODY_SLOTS),
	) {
		fun release() {
			for (k in 0 until MAX_BODY_SLOTS) {
				qFilt[k] = null
				aFilt[k] = null
				wFilt[k] = null
				alphaFilt[k] = null
				imuOk[k] = null
				trackerPosOpt[k] = null
			}
			ctrlPos[0] = null
			ctrlPos[1] = null
			ctrlAcc[0] = null
			ctrlAcc[1] = null
			ctrlRot[0] = null
			ctrlRot[1] = null
			ctrlNeedReset[0] = null
			ctrlNeedReset[1] = null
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

	// Stage forwarding members (keep package-external callers and unit tests source-compatible)
	internal fun prepCtrlPos(
		tRaw: DoubleArray,
		tU: DoubleArray,
		nearIdx: IntArray,
		gapOk: BooleanArray,
		yStepCorr: DoubleArray,
		hh: BooleanArray,
		hp: FloatArray,
		hmdPosRaw: FloatArray,
		hmdPosTrim: FloatArray,
		trim: Int,
		nTrim: Int,
		fsWork: Double,
		work3A: DoubleArray,
		validU: BooleanArray,
		filtValidU: BooleanArray,
		coresetValidU: BooleanArray,
	): Boolean = prepCtrlPosImpl(
		tRaw, tU, nearIdx, gapOk, yStepCorr, hh, hp, hmdPosRaw, hmdPosTrim,
		trim, nTrim, fsWork, work3A, validU, filtValidU, coresetValidU,
	)

	internal fun preprocessCapture(input: CaptureInput, config: SolveConfig): PreprocessedStream? = preprocessCaptureImpl(input, config)

	internal fun selectStandAnchor(
		proc: PreprocessedStream,
		standAnchor: StandAnchorInput?,
	): StandAnchorResult = selectStandAnchorImpl(proc, standAnchor)

	internal fun sanitizeInternalBonesToBounds(
		bf: DoubleArray,
		lb: DoubleArray,
		ub: DoubleArray,
		out: DoubleArray,
	) = sanitizeInternalBonesToBoundsImpl(bf, lb, ub, out)

	internal fun projectStrapEdgeWarmStart(
		eIdx: Int,
		raw6: DoubleArray,
		bonesOut: DoubleArray,
	): DoubleArray = projectStrapEdgeWarmStartImpl(eIdx, raw6, bonesOut)

	// -----------------------------------------------------------------------
	// Public Entry Point
	// -----------------------------------------------------------------------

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
			solved = false,
			message = msg,
			boneLengthsM = bones,
			boneSigmaM = DoubleArray(NUM_BONES) { 0.10 },
			boneGamma = DoubleArray(NUM_BONES),
			eyeHeightM = eye,
			eyeHeightSigmaM = 0.25,
			eyeHeightGamma = 0.0,
			estimatedFullHeightM = eye / EYE_TO_FULL_RATIO,
			hmdStandYM = eye,
			yFloorM = config.yFloorHintM,
			yFloorSigmaM = 0.70,
			zFloor = 0.0,
			floorMismatchDetected = false,
			footSlideOldCm = 0.0,
			footSlideNewCm = 0.0,
			floorBranch = "fallback",
			w6t = 0.70,
			standLocked = false,
			standRefIdx = 0,
			worldYawStandRad = 0.0,
			qRawStandEff = Array(MAX_BODY_SLOTS) { Quaternion.IDENTITY },
			rSensorToBone = Array(MAX_BODY_SLOTS) { IkMath.identityMat3() },
			alphaRad = DoubleArray(MAX_BODY_SLOTS),
			phiWorldRad = DoubleArray(MAX_BODY_SLOTS),
			stanceDyRad = DoubleArray(MAX_BODY_SLOTS),
			slouchXZRad = DoubleArray(MAX_BODY_SLOTS * 2),
			endDriftRad = DoubleArray(MAX_BODY_SLOTS),
			mountSigmaDeg = DoubleArray(MAX_BODY_SLOTS) { 180.0 },
			mountGamma = DoubleArray(MAX_BODY_SLOTS),
			mountConfident = BooleanArray(MAX_BODY_SLOTS),
			connected = BooleanArray(MAX_BODY_SLOTS),
			peakTiltDeg = DoubleArray(MAX_BODY_SLOTS),
			planarity = DoubleArray(MAX_BODY_SLOTS),
			mermaidRefined = false,
			mermaidDeltaDeg = DoubleArray(MAX_BODY_SLOTS),
			walkFwdSamples = 0,
			armsSolved = false,
			armFrames = 0,
			armRmsCm = 0.0,
			armSummary = "No arm data",
			headTurnFrames = 0,
			squatBendFrames = 0,
			strapWarmStart = null,
			strapGamma = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
			accelPolarityO24Idx = IntArray(MAX_BODY_SLOTS),
			accelPolarityQuarantinedMask = 0,
			accelPolarityFaults = emptyList(),
			predictedSlots = IntArray(kSlots) { it },
			swapCandidates = emptyList(),
			swapSnrLr = 0.0,
			swapLrConfident = false,
			swapBayesLogFactor = 0.0,
			chi2PerDof = 0.0,
			lmIterations = 0,
			rawSlotForCanonical = IntArray(MAX_BODY_SLOTS) { if (it < kSlots) it else -1 },
		)
	}

	fun solve(input: CaptureInput, config: SolveConfig): SolveResult = solveWithStrapFitAndSpliceFlag(
		input = input,
		config = config,
		computeFitReport = false,
	).result

	@JvmOverloads
	fun solveWithStrapFit(
		input: CaptureInput,
		config: SolveConfig,
		priorUInBnew: Array<DoubleArray>? = null,
		priorUInBnewMap: Map<String, DoubleArray>? = null,
		priorValidMask: Int = 0,
		priorRRightOldQ4: DoubleArray? = null,
		priorHasMnt: BooleanArray? = null,
	): Pair<SolveResult, StrapPriorFitReport> {
		val out = solveWithStrapFitAndSpliceFlag(
			input = input,
			config = config,
			computeFitReport = true,
			priorUInBnew = priorUInBnew,
			priorUInBnewMap = priorUInBnewMap,
			priorValidMask = priorValidMask,
			priorRRightOldQ4 = priorRRightOldQ4,
			priorHasMnt = priorHasMnt,
		)
		return out.result to out.fitReport
	}

	internal fun solveWithStrapFitAndSpliceFlag(
		input: CaptureInput,
		config: SolveConfig,
		computeFitReport: Boolean = true,
		priorUInBnew: Array<DoubleArray>? = null,
		priorUInBnewMap: Map<String, DoubleArray>? = null,
		priorValidMask: Int = 0,
		priorRRightOldQ4: DoubleArray? = null,
		priorHasMnt: BooleanArray? = null,
	): SolveWithStrapFitOutcome {
		var proc: PreprocessedStream? = null
		try {
			// Stage 0A: Zero-phase 40 Hz streaming preprocessing
			proc = preprocessCapture(input, config)
				?: return SolveWithStrapFitOutcome(
					result = buildFallbackResult(config, input.kSlots, "Capture too short or no connected body trackers"),
					fitReport = buildEmptyStrapFitReport(),
					hasSpliceBreaks = false,
				)

			// Stage 0B: O_24 accel polarity verification via iterative sparse peeling (IMU slots only!)
			val polMode = if (config.enableO24PolarityCheck) config.polarityMode else "off"
			val pol = detectAndHandleAccelPolarity(proc, polMode, config.pacer)

			// Stage 1A: Floor-invariant stand anchor t_0 (or external StandLock passthrough)
			val stand = selectStandAnchor(proc, config.standAnchor)

			// Stage 1B: Centered Bayes-factor role verification + forearm-sphere constancy
			val roleCheck = verifyAndReassignRoles(
				proc = proc,
				stand = stand,
				quarantined = pol.quarantinedForSolver,
				enable = config.enableRoleVerification,
				blindMode = config.blindUnassignedMode,
				pacer = config.pacer,
			)
			if (roleCheck.swapped) {
				applyRolePermutationInPlace(proc, stand, pol, roleCheck.permToCanonical)
			}

			// Stage 2: Independent per-chain pose-space FPS coresets ("white balls on water")
			val coresets = buildChainCoresets(proc, stand, config.uniformSampling, config.pacer)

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

			// Remap polarity masks to post-swap canonical slots:
			// - postQuarantinedMask: strictly uncompensated/unresolvable slots excluded from solver/straps
			// - postFaultMask: diagnostic mask of all slots with detected polarity fault (compensated or quarantined)
			// - postEvaluatedMask: slots evaluated with sufficient accel excitation in Stage 0B
			var postQuarantinedMask = 0
			var postFaultMask = 0
			var postEvaluatedMask = 0
			for (k in activeSlots) {
				val bit = 1 shl k
				if (pol.quarantinedForSolver[k]) {
					postQuarantinedMask = postQuarantinedMask or bit
					postFaultMask = postFaultMask or bit
				} else if (pol.o24Idx[k] != IkMath.O24_IDX_IDENTITY) {
					postFaultMask = postFaultMask or bit
				}
				if (pol.evaluatedForSlot[k]) {
					postEvaluatedMask = postEvaluatedMask or bit
				}
			}

			// Stage 3 & 4: Unified Lie-Group MAP Bundle Adjustment + Huber-White Sandwich Laplace Covariance
			val mapBundle = solveUnifiedMapInternal(
				activeSlots = activeSlots,
				slotIsImu = slotIsImu,
				slotHasAccel = slotHasAccel,
				quarantined = pol.quarantinedForSolver,
				quarantinedMask = postQuarantinedMask,
				durSec = durSec,
				tStartSec = tStartSec,
				tEndSec = tEndSec,
				spliceBreakTimes = spliceBreakTimes,
				stand = stand,
				coresets = coresets,
				s1Init = s1Init,
				config = config,
				torsoYawTravelDeg = torsoYawTravelDeg,
			)
			val mapOut = mapBundle.mapOut

			// Assemble exact SO(3) mounting matrices and StandLock-compatible qRawStandEff / alphaRad
			val connected = BooleanArray(MAX_BODY_SLOTS)
			val rSensorToBone = Array(MAX_BODY_SLOTS) { IkMath.identityMat3() }
			val qRawStandEff = Array(MAX_BODY_SLOTS) { Quaternion.IDENTITY }
			val alphaRad = DoubleArray(MAX_BODY_SLOTS)
			val mountConfident = BooleanArray(MAX_BODY_SLOTS)
			val rStandEff9 = DoubleArray(9)
			for (k in activeSlots) {
				connected[k] = true
				alphaRad[k] = computeStandCanonicalMount(
					rRaw0 = stand.rRaw0[k],
					psiBody0 = mapOut.psiBody0,
					phiWorld = mapOut.phiWorld[k],
					stanceDy = mapOut.stanceDy[k],
					slouchDx = mapOut.slouchXZ[k * 2 + 0],
					slouchDz = mapOut.slouchXZ[k * 2 + 1],
					outRSensorToBone9 = rSensorToBone[k],
					outRRawStandEff9 = rStandEff9,
				)
				qRawStandEff[k] = IkMath.mat3ToQuat(rStandEff9, 0)
				val gammaK = mapOut.mountGamma[k]
				val sigmaDegK = mapOut.mountSigmaDeg[k]
				mountConfident[k] = connected[k] &&
					gammaK.isFinite() &&
					sigmaDegK.isFinite() &&
					gammaK >= 0.35 &&
					sigmaDegK >= 0.0 &&
					sigmaDegK <= 20.0
			}

			val armGammaMin = min(mapOut.bonesGamma13[BONE_UPPER_ARM], mapOut.bonesGamma13[BONE_LOWER_ARM])
			val armsSolved = coresets.arms.isNotEmpty() &&
				(if (config.fixedBoneLengths) true else armGammaMin >= 0.25) &&
				mapOut.armRmsCm <= 5.0 &&
				mapOut.armBentElbowOk
			val zFloorRaw = abs(mapOut.rawFloorOffsetM) / max(mapOut.yFloorRawSigmaM, 1e-4)
			val floorMismatch = abs(mapOut.rawFloorOffsetM) >= 0.05 && zFloorRaw >= 2.5

			// Map raw input tracker index <-> predicted canonical slot
			val predictedSlots = IntArray(input.kSlots) { -1 }
			val rawSlotForCanonical = IntArray(MAX_BODY_SLOTS) { -1 }
			for (canSlot in activeSlots) {
				val origRaw = rawIdxForSlot[canSlot]
				if (origRaw in 0 until input.kSlots) {
					predictedSlots[origRaw] = canSlot
					rawSlotForCanonical[canSlot] = origRaw
				}
			}
			val lrSnr = abs(roleCheck.lrSignedM) / 0.004
			val armSummary = if (armsSolved) {
				"Arms solved (${coresets.arms.size} side(s), RMS ${String.format(java.util.Locale.ROOT, "%.2f", mapOut.armRmsCm)} cm)"
			} else if (coresets.arms.isEmpty()) {
				"No active arm controllers"
			} else {
				"Arm motion insufficient for confident length solve (RMS ${String.format(java.util.Locale.ROOT, "%.2f", mapOut.armRmsCm)} cm)"
			}

			val solveRes = SolveResult(
				solved = true,
				message = "Unified SysID converged (${mapOut.lmIterations} LM iters, branch=${mapOut.floorBranch})",
				boneLengthsM = mapOut.bones13,
				boneSigmaM = mapOut.bonesSigma13,
				boneGamma = mapOut.bonesGamma13,
				eyeHeightM = mapOut.eyeHeightM,
				eyeHeightSigmaM = mapOut.eyeHeightSigmaM,
				eyeHeightGamma = mapOut.eyeHeightGamma,
				estimatedFullHeightM = mapOut.eyeHeightM / EYE_TO_FULL_RATIO,
				hmdStandYM = stand.yStandHmd,
				yFloorM = mapOut.yFloorM,
				yFloorSigmaM = mapOut.yFloorSigmaM,
				zFloor = mapOut.zFloor,
				floorMismatchDetected = floorMismatch,
				footSlideOldCm = mapOut.footSlideOldCm,
				footSlideNewCm = mapOut.footSlideNewCm,
				floorBranch = mapOut.floorBranch,
				w6t = mapOut.w6t,
				standLocked = true,
				standRefIdx = stand.i0,
				worldYawStandRad = mapOut.psiBody0,
				qRawStandEff = qRawStandEff,
				rSensorToBone = rSensorToBone,
				alphaRad = alphaRad,
				phiWorldRad = mapOut.phiWorld,
				stanceDyRad = mapOut.stanceDy,
				slouchXZRad = mapOut.slouchXZ,
				endDriftRad = mapOut.endDrift,
				mountSigmaDeg = mapOut.mountSigmaDeg,
				mountGamma = mapOut.mountGamma,
				mountConfident = mountConfident,
				connected = connected,
				peakTiltDeg = coresets.peakTiltDeg,
				planarity = coresets.planarity,
				mermaidRefined = false,
				mermaidDeltaDeg = DoubleArray(MAX_BODY_SLOTS),
				walkFwdSamples = coresets.walkFwdSamples,
				armsSolved = armsSolved,
				armFrames = coresets.totalArmFrames,
				armRmsCm = mapOut.armRmsCm,
				armSummary = armSummary,
				headTurnFrames = coresets.headTurnFrames,
				squatBendFrames = coresets.squatBendFrames,
				strapWarmStart = mapOut.strapWarmStart,
				strapGamma = mapOut.strapGamma,
				accelPolarityO24Idx = pol.o24Idx,
				accelPolarityQuarantinedMask = postQuarantinedMask,
				accelPolarityFaults = pol.faults,
				predictedSlots = predictedSlots,
				swapCandidates = roleCheck.swapCandidates,
				swapSnrLr = lrSnr,
				swapLrConfident = abs(roleCheck.lrSignedM) > 0.06,
				swapBayesLogFactor = roleCheck.margin,
				chi2PerDof = mapOut.chi2PerDof,
				lmIterations = mapOut.lmIterations,
				rawFloorOffsetM = mapOut.rawFloorOffsetM,
				rawSlotForCanonical = rawSlotForCanonical,
				accelPolarityFaultMask = postFaultMask,
				accelPolarityEvaluatedMask = postEvaluatedMask,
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
					rSensorToBone = rSensorToBone,
					rawSlotForCanonical = rawSlotForCanonical,
					mountConfident = mountConfident,
					priorUInBnew = priorUInBnew,
					priorUInBnewMap = priorUInBnewMap,
					priorValidMask = priorValidMask,
					priorRRightOldQ4 = priorRRightOldQ4,
					priorHasMnt = priorHasMnt,
				)
			} else {
				buildEmptyStrapFitReport(mapOut.strapGamma, mapBundle.minCompGamma)
			}
			return SolveWithStrapFitOutcome(
				result = solveRes,
				fitReport = fitReport,
				hasSpliceBreaks = hasSpliceBreaks,
				torsoYawTravelDeg = torsoYawTravelDeg,
			)
		} finally {
			proc?.release()
		}
	}
}

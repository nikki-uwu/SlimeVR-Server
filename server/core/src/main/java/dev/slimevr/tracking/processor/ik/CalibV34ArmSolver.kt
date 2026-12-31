package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_ARM_1_5HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_GEOM
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_HEAD
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_LOWER_ARM
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_NECK
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_SHOULDERS_DISTANCE
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_SHOULDERS_WIDTH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_UPPER_ARM
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_CHUNK_OK
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_DERIV_OBS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_OBSERVED
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_HIP
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_WAIST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SUBSYS_ARM_L
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SUBSYS_ARM_R
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_HEAD
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_HIP
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_L_CTRL
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_L_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_R_CTRL
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_R_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_WAIST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.hasFlag
import java.util.Collections
import java.util.WeakHashMap
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Brick 4 (Stage R9): Decoupled L/R upper-arm NLLS solver (`1.5 Hz` ARM_CHA,
 * strict `pos_scale = 1.0` final polish, exact analytical Jacobians, 2-thread L/R
 * parallelism, orthogonal-invariant collinear Aitken acceleration, and `ARM_CHA`
 * Fisher drift gate for both short linear and `> 150 s` `spline_t0` captures).
 *
 * Streaming `-Xmx128M` design: zero dense `O(N*P)` Jacobian arrays; `H = J^T W J`
 * and `g = J^T W r` are accumulated directly per frame into `<= 32 x 32` matrices.
 */
internal object CalibV34ArmSolver {

	private const val RAD_TO_DEG = 180.0 / PI
	private const val DEG_TO_RAD = PI / 180.0
	private const val EFF_CORR_TIME_S = 0.30
	private const val MIN_W_BAL_REL = 1e-3
	private const val MIN_CLEAN_FRAMES = 12

	private const val G_NORM_MIN_M = 0.18
	private const val G_NORM_MAX_M = 0.50

	private const val V2_FALLBACK_HAND_Z = 0.13
	private const val V2_FALLBACK_HAND_Y = 0.035

	private const val ARM_KSTA_MU = 0.955
	private const val ARM_KSTA_SIG = 0.025
	private const val ARM_KSTA_LB = UnifiedCalibrationSolver.ARM_KSTA_LB
	private const val ARM_KSTA_UB = UnifiedCalibrationSolver.ARM_KSTA_UB

	private const val SIG_EL_CLOSURE_M = 0.045
	private const val SIG_DIST_FALLBACK_M = 0.045
	private const val SIG_FWD_BASE = 0.16
	private const val SIG_CHA_MPS2 = 0.50
	private const val SIG_CARRY_BASE_RPS = 0.75

	private const val ELEV_SHRUG_START_DEG = 35.0
	private const val ELEV_SHRUG_SPAN_DEG = 40.0
	private const val ELEV_SHRUG_ATTEN = 0.95

	private const val BILAT_SIG_W_SH_M = 0.020
	private const val BILAT_SIG_L_UA_M = 0.020
	private const val BILAT_SIG_D_SH_M = 0.018
	private const val BILAT_SIG_S_Z_M = 0.020
	private const val BILAT_SIG_SCURVE_M = 0.012
	private const val W_SH_BOUNDS_MIN = 0.20
	private const val W_SH_BOUNDS_MAX = 0.50
	private const val S_Z_BOUNDS_MIN = -0.15
	private const val S_Z_BOUNDS_MAX = 0.15
	private const val SI40_MAX_STD_M = 0.10

	private const val M2_FLEX_MIN_DEG = 35.0
	private const val M2_FLEX_MAX_DEG = 120.0
	private const val M2_ELEV_MAX_DEG = 40.0
	private const val M2_DW_MIN_DPS = 40.0
	private const val M2_ROLL_MAX_DPS = 30.0
	private const val M2_S21_MAX = 0.40
	private const val M2_MIN_SAMPLES = 30

	private const val PASS1_POS_SCALE = 0.50
	private const val DECOUPLED_MAX_OUTER = 2
	private const val DECOUPLED_PHI_TOL_DEG = 0.10
	private const val DECOUPLED_LUA_TOL_MM = 2.0
	private const val DRIFT_CHA_FISHER_RATIO_MIN = 2.0
	private const val DRIFT_CHA_DC_MIN = 1.5

	private const val SIG_DX_RAD = 0.025
	private const val SIG_DZ_RAD = 0.25
	private const val DX_BOUND_RAD = 0.35
	private const val DZ_BOUND_RAD = 0.45
	private const val DRIFT_BOUND_RAD = 1.2
	private const val DRIFT_KNOT_SPACING_S = 40.0
	private const val DRIFT_KNOT_MAX = 21
	private const val QBI_DT_REF_S = 40.0
	private const val LOW_INFO_REL_FRAC = 0.30
	private const val LOW_INFO_CURV_DAMP = 3.0

	private const val RIDGE_COND_THRESH = 10.0
	private const val RIDGE_SV_MIN_THRESH = 0.06

	private const val SCURVE_MIN_EXCIT_S = 0.40
	private const val SCURVE_MIN_FRAMES_60 = 30
	private const val SCURVE_COV_EIG_FLOOR_M2 = 1e-8
	private val SCURVE_UB_M = doubleArrayOf(0.16, 0.08, 0.14, 0.12)

	private const val RATIO_SH_WIDTH = 0.220
	private const val RATIO_SH_DIST = 0.052
	private const val RATIO_UPPER_ARM = 0.168
	private const val RATIO_LOWER_ARM = 0.158

	private const val REF_MOUNT_SIGMA_RAD = 35.0 * DEG_TO_RAD
	private const val W6T_DEFAULT = 0.68
	private const val CAUCHY_C2 = 2.5 * 2.5

	private const val LOSS_L2 = 0
	private const val LOSS_SOFT_L1 = 1
	private const val LOSS_CAUCHY = 2

	// Keeps 2T L/R arms on <= 160 s captures while keeping 200-300 s 9T captures 1T for -Xmx128M + 45 MB ballast headroom
	private const val PARALLEL_ARM_MAX_GRID = 16_000

	private class ScurveImuGls(
		val activeIdx: IntArray,
		val lScHalf: DoubleArray, // k x k row-major
		val cHat: DoubleArray, // k
	)

	private class BoneFisher3d(
		val sigUaM: Double,
		val sigDM: Double,
		val sigWM: Double,
		val cond3d: Double,
		val svMin3d: Double,
	)

	private class ArmExtras(
		val wShM: Double,
		val dShM: Double,
		val sZM: Double,
		val scurveM: DoubleArray,
		val segLowInfo: BooleanArray,
		val mountTwistSource: String,
		val m2DyRad: Double?,
		val shouldersWidthSource: String,
		val shouldersWidthStatus: String,
		val shoulderEvidence: CalibV34ShoulderInertia.FullEvidence?,
		val r10RawResult: CalibV34ArmSingleResult? = null,
	)

	private class ArmCtxSnapshot(
		val posScale: Double,
		val lb: DoubleArray,
		val ub: DoubleArray,
		val wElevG: DoubleArray,
		val wBendG: DoubleArray,
		val wCarryG: DoubleArray,
		val invSigCarryG: DoubleArray,
	)

	private fun snapshotArmCtx(ctx: ArmCtx): ArmCtxSnapshot = ArmCtxSnapshot(
		posScale = ctx.posScale,
		lb = ctx.lb.copyOf(),
		ub = ctx.ub.copyOf(),
		wElevG = ctx.wElevG.copyOf(),
		wBendG = ctx.wBendG.copyOf(),
		wCarryG = ctx.wCarryG.copyOf(),
		invSigCarryG = ctx.invSigCarryG.copyOf(),
	)

	private fun restoreArmCtx(ctx: ArmCtx, snap: ArmCtxSnapshot) {
		ctx.posScale = snap.posScale
		System.arraycopy(snap.lb, 0, ctx.lb, 0, ctx.nParams)
		System.arraycopy(snap.ub, 0, ctx.ub, 0, ctx.nParams)
		System.arraycopy(snap.wElevG, 0, ctx.wElevG, 0, ctx.mG)
		System.arraycopy(snap.wBendG, 0, ctx.wBendG, 0, ctx.mG)
		System.arraycopy(snap.wCarryG, 0, ctx.wCarryG, 0, ctx.mG)
		System.arraycopy(snap.invSigCarryG, 0, ctx.invSigCarryG, 0, ctx.mG)
	}

	private fun refineSingleArmFisherFallback(bundle: SolvedArmBundle): CalibV34ArmSingleResult {
		val r = bundle.result
		val ctx = bundle.ctx ?: return r
		val xOpt = bundle.xOpt ?: return r
		if (!r.solved) return r
		ctx.posScale = 1.0
		updateArmFrozenWeights(ctx, xOpt)
		val f3 = computeArm3dBoneFisher(ctx, xOpt)
		val out = CalibV34ArmSingleResult(
			side = r.side,
			imuSlot = r.imuSlot,
			solved = r.solved,
			mode = r.mode,
			reason = r.reason,
			phiRad = r.phiRad,
			dyRad = r.dyRad,
			dxRad = r.dxRad,
			dzRad = r.dzRad,
			uB = r.uB,
			uRt = r.uRt,
			lUaM = r.lUaM,
			kSta = r.kSta,
			dCtrlElbow = r.dCtrlElbow,
			driftMode = r.driftMode,
			knotT = r.knotT,
			driftCoeffs = r.driftCoeffs,
			driftActive = r.driftActive,
			driftMaxSpanDeg = r.driftMaxSpanDeg,
			chaFisherRatio = r.chaFisherRatio,
			chaDc = r.chaDc,
			el3dRmsM = r.el3dRmsM,
			condNumber = f3.cond3d,
			svMin = f3.svMin3d,
			ridgeGated = r.ridgeGated,
			localSigmaDeg = r.localSigmaDeg,
			localGamma = r.localGamma,
			hPoseFlat = r.hPoseFlat,
			nfev = r.nfev,
			wallS = r.wallS,
			shouldersWidthM = r.shouldersWidthM,
			shouldersDistanceM = r.shouldersDistanceM,
			endDriftRad = r.endDriftRad,
			usedVarproGrip = r.usedVarproGrip,
			bentElbowOk = r.bentElbowOk,
			nCleanGeom = r.nCleanGeom,
			armRmsM = r.armRmsM,
			shouldersWidthSource = r.shouldersWidthSource,
			shouldersWidthStatus = r.shouldersWidthStatus,
			c1cCalmHangUsed = r.c1cCalmHangUsed,
			ctrlFaultFlagged = r.ctrlFaultFlagged,
			r9ChestYawInfo = r.r9ChestYawInfo,
			rStandUa = r.rStandUa,
			available = r.available,
			forearmEvidence = r.forearmEvidence,
			rStandUaYawReferenceIdx = r.rStandUaYawReferenceIdx,
		)
		val ex = extrasCache[r]
		if (ex != null) extrasCache[out] = ex
		return out
	}

	private class ArmCtxBuildResult(
		val ctx: ArmCtx?,
		val reason: String,
	)

	private class SolvedArmBundle(
		val result: CalibV34ArmSingleResult,
		val ctx: ArmCtx?,
		val xOpt: DoubleArray?,
		val driftAccepted: Boolean,
		val chaFisherRatio: Double,
		val chaDc: Double,
		val ridgeGated: Boolean,
		val driftLockedZero: Boolean,
	)

	private val extrasCache: MutableMap<CalibV34ArmSingleResult, ArmExtras> =
		Collections.synchronizedMap(WeakHashMap())

	private class BodyFkForArms(
		val valid: Boolean,
		val nGrid: Int,
		val pNeckX: FloatArray,
		val pNeckY: FloatArray,
		val pNeckZ: FloatArray,
		val rCh: Array<FloatArray>, // 9 x nGrid
		val uChYX: FloatArray,
		val uChYY: FloatArray,
		val uChYZ: FloatArray,
		val uChZX: FloatArray,
		val uChZY: FloatArray,
		val uChZZ: FloatArray,
		val chTiltDeg: FloatArray,
	)

	private class GeomSelection(
		val mG: Int,
		val idxG: IntArray,
		val tG: DoubleArray,
		val freeGeometry: Boolean,
		val meanKnown: Double,
		val meanNz: Double,
		val keptMean: Double,
		val corrN: Double,
	)

	private class ChaSource(
		val precond: CalibV34PrecondResult,
		val abHead: CalibV34BandSensor,
		val abCh: CalibV34BandSensor,
		val abUa: CalibV34BandSensor,
		val abCtrl: CalibV34BandSensor,
		val kh: Array<FloatArray>,
		val kc: Array<FloatArray>,
		val ku: Array<FloatArray>,
		val ktCtrl: Array<FloatArray>,
		val rStandUa: DoubleArray,
		val rStandCh: DoubleArray,
		val lHead: Double,
		val lNeck: Double,
		val phiCh: Double,
		val t0S: Double,
		val rrCh: DoubleArray,
		val driftMode: Int,
		val knotT: DoubleArray,
		val fullDrift: DoubleArray,
		val driftOffset: Double,
	) {
		fun evalChestDrift(tS: Double): Double = when (driftMode) {
			1 -> fullDrift[0] * (tS - t0S)
			2 -> interpPiecewiseLinear(tS, knotT, fullDrift) - driftOffset
			else -> 0.0
		}
	}

	private class ChaFrameBuf {
		var aNeckX = 0.0
		var aNeckY = 0.0
		var aNeckZ = 0.0
		var aCtrlX = 0.0
		var aCtrlY = 0.0
		var aCtrlZ = 0.0
		val kChW = DoubleArray(9)
		val ktUa = DoubleArray(9)
		val kCtrl = DoubleArray(9)
		val kRaw = DoubleArray(9)
		val ktTmp = DoubleArray(9)
		val kRot = DoubleArray(9)
		val kOut = DoubleArray(9)
	}

	private class ArmCtx(
		val side: Int,
		val imuSlot: Int,
		val uaSensor: Int,
		val ctrlSensor: Int,
		val sign: Double,
		val mode: String,
		val lockBones: Boolean,
		val ancLUa: Double,
		val ancLLa: Double,
		val ancWSh: Double,
		val ancDSh: Double,
		val psi0: Double,
		val dtS: Double,
		val t0S: Double,
		val mG: Int,
		val idxG: IntArray,
		val tG: DoubleArray,
		val fk: BodyFkForArms,
		val rStandUa: DoubleArray, // 9
		val rtUa: Array<FloatArray>, // 9 x mG
		val pCtrlX: FloatArray,
		val pCtrlY: FloatArray,
		val pCtrlZ: FloatArray,
		val rCtrl: Array<FloatArray>, // 9 x mG
		val wUaX: FloatArray,
		val wUaY: FloatArray,
		val wUaZ: FloatArray,
		val wCtrlX: FloatArray,
		val wCtrlY: FloatArray,
		val wCtrlZ: FloatArray,
		val okOmegaG: BooleanArray,
		val okChaG: BooleanArray,
		val nCleanCha: Int,
		val chaSrc: ChaSource?,
		val wG: DoubleArray,
		val sqrtWG: DoubleArray,
		val sqrtWGNosq: DoubleArray,
		val knotT: DoubleArray,
		val fixedK: Int,
		val freeCols: IntArray,
		val nFreeK: Int,
		val effDriftMode: String,
		val tRefDrift: Double,
		val bRefDrift: DoubleArray,
		val ratePriorDpm: Double,
		var segLowInfo: BooleanArray,
		val idxPhi: Int,
		val idxDy: Int,
		val idxDx: Int,
		val idxDz: Int,
		val idxLUa: Int,
		val idxWSh: Int,
		val idxDSh: Int,
		val idxKSta: Int,
		val idxSZ: Int,
		val idxScStart: Int, // 4 contiguous cols [c_up_abd, c_in_abd, c_bk_abd, c_up_flx], or -1
		val idxGStart: Int,
		val idxDriftStart: Int,
		val idxDriftEnd: Int,
		val nParams: Int,
		val lb: DoubleArray,
		val ub: DoubleArray,
		val ctrlRotUsable: Boolean,
		val useLaidigCarry: Boolean,
		val useVarproGrip: Boolean,
		var gateShouldersDistance: Boolean,
		var posScale: Double,
		val wElevG: DoubleArray,
		val wBendG: DoubleArray,
		val wCarryG: DoubleArray,
		val invSigCarryG: DoubleArray,
		val gFixed: DoubleArray,
		val ancSZ: Double,
		val ancScurve: DoubleArray,
		val shoulderEvidence: CalibV34ShoulderInertia.FullEvidence?,
		val scurveImuGls: ScurveImuGls?,
		var scurveObsAbdOk: Boolean,
		var scurveObsFlxOk: Boolean,
		val rStandUaTier: String,
		val c1cCalmHangUsed: Boolean,
		val ctrlFaultFlagged: Int,
		var mountTwistSource: String,
		var m2DyRad: Double?,
		var x0: DoubleArray,
		val uaG: CalibV34PrecondSensor,
		val yawReferenceIdx: Int = -1,
	)

	private class ArmFrameParams {
		var phi = 0.0
		var dy = 0.0
		var dx = 0.0
		var dz = 0.0
		var lUa = 0.0
		var wSh = 0.0
		var dSh = 0.0
		var kSta = 1.0
		var sZ = 0.0
		var cUpAbd = 0.0
		var cInAbd = 0.0
		var cBkAbd = 0.0
		var cUpFlx = 0.0
		var gx = 0.0
		var gy = 0.0
		var gz = 0.0
		val rRight = DoubleArray(9)
		var uaRtX = 0.0
		var uaRtY = 0.0
		var uaRtZ = 0.0
		var shVecX = 0.0
		var shVecY = 0.0
		var shVecZ = 0.0
		var gNorm = 0.0
		var gxUnit = 0.0
		var gyUnit = 0.0
		var gzUnit = 0.0
	}

	private class ArmRRightDerivs {
		val zRt = DoubleArray(3)
		val dUaRtDy = DoubleArray(3)
		val dUaRtDx = DoubleArray(3)
		val dUaRtDz = DoubleArray(3)
		val dZRtDy = DoubleArray(3)
		val dZRtDx = DoubleArray(3)
		val dZRtDz = DoubleArray(3)
	}

	private class ArmFrameAnalyticWork(
		nP: Int,
		nFreeK: Int,
		val actPhi: Boolean,
		val actDy: Boolean,
		val actDx: Boolean,
		val actDz: Boolean,
		val actLUa: Boolean,
		val actWSh: Boolean,
		val actDSh: Boolean,
		val actKSta: Boolean,
		val actSZ: Boolean,
		val actSc0: Boolean,
		val actSc1: Boolean,
		val actSc2: Boolean,
		val actSc3: Boolean,
		val actG0: Boolean,
		val actG1: Boolean,
		val actG2: Boolean,
		val anyDrift: Boolean,
	) {
		val needAng: Boolean = actPhi || anyDrift
		val needDy: Boolean = actDy || actPhi
		val anyG: Boolean = actG0 || actG1 || actG2
		val r0 = DoubleArray(8)
		val wRow = DoubleArray(8)
		val jFrame = DoubleArray(8 * nP)
		val dAng = DoubleArray(8)
		val bRow = DoubleArray(nFreeK)
		val actCols = IntArray(nP)
		val aMat = DoubleArray(9)

		// 6 slots of 3: [0]=ang, [1]=phi, [2]=dy, [3]=dx, [4]=dz, [5]=kSta
		val duUa = DoubleArray(18)
		val dzUa = DoubleArray(15)
		val uUa = DoubleArray(3)
		val zUa = DoubleArray(3)
		val fh = DoubleArray(3)
		val chaBuf = ChaFrameBuf()
		var fNormRaw = 0.0
		var invFn = 0.0
		var ca = 1.0
		var sa = 0.0
	}

	private class DriftGateResult(
		val xOut: DoubleArray,
		val nfev: Int,
		val accepted: Boolean,
		val fisherRatio: Double,
		val chaDc: Double,
	)

	private class LmResult(
		val xOut: DoubleArray,
		val nfev: Int,
	)

	fun runArmsSolve(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		r8: CalibV34BodyResult,
		armBand: CalibV34BandCopy,
		config: CalibV34Config,
		segmentMask: CalibV34SegmentMask = CalibV34SegmentMask(),
		initState: CalibV34ArmsResult? = null,
	): CalibV34ArmsResult {
		val fk = computeBodyFkForArms(precond, regimes, r8)
		val lockBones = config.calibratedBonesM != null
		val ctrlKeepL = if (config.c1bExcludeCtrlGlides) precond.ctrlFaultKeepL else null
		val ctrlKeepR = if (config.c1bExcludeCtrlGlides) precond.ctrlFaultKeepR else null
		val ctrlFlagL = if (config.c1bExcludeCtrlGlides) precond.ctrlFaultFlaggedCountL else 0
		val ctrlFlagR = if (config.c1bExcludeCtrlGlides) precond.ctrlFaultFlaggedCountR else 0

		val fullEvidence = if (!lockBones && config.useShoulderInertia) {
			CalibV34ShoulderInertia.observe(
				precond = precond,
				polarity = polarity,
				regimes = regimes,
				balance = balance,
				r8 = r8,
				armBand = armBand,
				segmentMask = segmentMask,
				correlationS = EFF_CORR_TIME_S,
				includeBilateralWidth = true,
				supportOnAllValid = true,
				ctrlFaultKeepL = ctrlKeepL,
				ctrlFaultKeepR = ctrlKeepR,
				maskArmR10InBilat = false,
			)
		} else {
			null
		}

		val hasL = precond.sensors[S_L_UA]?.present == true
		val hasR = precond.sensors[S_R_UA]?.present == true
		val effW = if (hasL && hasR && precond.nGrid <= PARALLEL_ARM_MAX_GRID) 2 else 1
		val (bLeft, bRight) = CalibV34Parallel.runPair(
			first = {
				solveSingleArmBundle(
					precond, polarity, regimes, balance, r8, armBand, fk, config, segmentMask,
					side = 0, initSingle = initState?.left, maxNfev = 80,
					shoulderEvidence = fullEvidence,
					ctrlFaultKeep = ctrlKeepL, ctrlFaultFlagged = ctrlFlagL,
				)
			},
			second = {
				solveSingleArmBundle(
					precond, polarity, regimes, balance, r8, armBand, fk, config, segmentMask,
					side = 1, initSingle = initState?.right, maxNfev = 80,
					shoulderEvidence = fullEvidence,
					ctrlFaultKeep = ctrlKeepR, ctrlFaultFlagged = ctrlFlagR,
				)
			},
			maxWorkers = effW,
		)

		var outL = bLeft.result
		var outR = bRight.result
		if (!lockBones) {
			val maxPol = (80 / 2).coerceIn(12, 30)
			if (bLeft.result.solved &&
				bRight.result.solved &&
				bLeft.ctx != null &&
				bRight.ctx != null &&
				bLeft.xOpt != null &&
				bRight.xOpt != null
			) {
				val snapL = snapshotArmCtx(bLeft.ctx)
				val snapR = snapshotArmCtx(bRight.ctx)
				var bilatAccepted = false
				try {
					val (bilatL, bilatR) = runBilateralPass2AndPolish(
						bLeft,
						bRight,
						maxPolishIter = maxPol,
						bilateralWidthObs = fullEvidence?.bilateralWidth,
					)
					// A failed joint polish cannot contaminate the independent side.
					// Falling back matches Python _run_single_arm_w_fisher_refine early return.
					if (bilatL.solved && bilatR.solved) {
						outL = bilatL
						outR = bilatR
						bilatAccepted = true
					}
				} finally {
					if (!bilatAccepted) {
						restoreArmCtx(bLeft.ctx, snapL)
						restoreArmCtx(bRight.ctx, snapR)
					}
				}
				if (!bilatAccepted) {
					outL = refineSingleArmFisherFallback(bLeft)
					outR = refineSingleArmFisherFallback(bRight)
				}
			}
		}

		// R10 may still isolate a local failure and re-run R9. Keep provisional residual
		// state via extrasCache, but never export a failed wrist fit as a bone or mounting.
		val mode = if (lockBones) "auto_mount" else "fts"
		outL = maskFailedArm(outL, mode)
		outR = maskFailedArm(outR, mode)

		val topWSrc: String
		val topWStatus: String
		if (lockBones) {
			topWSrc = "calibrated_bones"
			topWStatus = "LOCKED"
		} else if (outL.solved) {
			topWSrc = outL.shouldersWidthSource
			topWStatus = outL.shouldersWidthStatus
		} else if (outR.solved) {
			topWSrc = outR.shouldersWidthSource
			topWStatus = outR.shouldersWidthStatus
		} else {
			topWSrc = "unavailable"
			topWStatus = "UNAVAILABLE"
		}
		return CalibV34ArmsResult(
			left = outL,
			right = outR,
			shoulderEvidence = fullEvidence?.toSummary(),
			shouldersWidthSource = topWSrc,
			shouldersWidthStatus = topWStatus,
		)
	}

	/**
	 * Evaluate single-arm Cauchy-2.5 deviance & effective sample count for R11 flip check.
	 * Returns `[devRaw, effN, rss]`.
	 */
	fun evalArmStatsForR11(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		r8: CalibV34BodyResult,
		armBand: CalibV34BandCopy,
		config: CalibV34Config,
		segmentMask: CalibV34SegmentMask,
		side: Int,
		armBase: CalibV34ArmSingleResult,
		perturbedPhiRad: Double,
		perturbedDyRad: Double,
		perturbedDxRad: Double,
		perturbedDzRad: Double,
	): DoubleArray {
		if (!armBase.solved) return doubleArrayOf(0.0, 0.0, 0.0)
		val fk = computeBodyFkForArms(precond, regimes, r8)
		val ex = extrasCache[armBase]
		val ctrlKeep = if (config.c1bExcludeCtrlGlides) {
			if (side == 0) precond.ctrlFaultKeepL else precond.ctrlFaultKeepR
		} else {
			null
		}
		val ctrlFlag = if (config.c1bExcludeCtrlGlides) {
			if (side == 0) precond.ctrlFaultFlaggedCountL else precond.ctrlFaultFlaggedCountR
		} else {
			0
		}
		val ctx = buildArmContext(
			precond, polarity, regimes, balance, r8, armBand, fk, config, segmentMask,
			side = side, initSingle = armBase, gateShouldersDistance = armBase.ridgeGated,
			shoulderEvidence = ex?.shoulderEvidence,
			ctrlFaultKeep = ctrlKeep, ctrlFaultFlagged = ctrlFlag,
		).ctx ?: return doubleArrayOf(0.0, 0.0, 0.0)

		val x = reconstructStateVector(ctx, armBase)
		x[ctx.idxPhi] = perturbedPhiRad
		x[ctx.idxDy] = perturbedDyRad
		x[ctx.idxDx] = perturbedDxRad
		x[ctx.idxDz] = perturbedDzRad
		for (j in 0 until ctx.nParams) {
			x[j] = x[j].coerceIn(ctx.lb[j], ctx.ub[j])
		}
		updateArmFrozenWeights(ctx, x)

		val p = ArmFrameParams()
		fillFrameParams(ctx, x, p)
		val r8Buf = DoubleArray(8)
		val scratch = DoubleArray(18)
		val chaBuf = ChaFrameBuf()
		var dev = 0.0
		var rss = 0.0
		var effN = 0.0
		for (k in 0 until ctx.mG) {
			val dpsi = evalDriftAtFrame(ctx, x, k)
			val nActive = evalArmFrameResiduals(ctx, k, p, dpsi, r8Buf, scratch, chaBuf)
			for (row in 0 until nActive) {
				val v = r8Buf[row]
				val v2 = v * v
				rss += v2
				dev += 0.5 * CAUCHY_C2 * ln1p(v2 / CAUCHY_C2)
			}
			val swPos = ctx.sqrtWG[k] * ctx.wElevG[k] * ctx.posScale
			effN += (if (ctx.useVarproGrip) 3.0 else 1.0) * swPos * swPos
			val wb = ctx.wBendG[k]
			effN += wb * wb
			if (ctx.nCleanCha > 0 && ctx.okChaG[k]) {
				val wc = ctx.sqrtWGNosq[k]
				effN += 3.0 * wc * wc
			}
			if (ctx.useLaidigCarry) {
				val wca = ctx.wCarryG[k]
				effN += wca * wca
			}
		}
		return doubleArrayOf(dev, effN, rss)
	}

	/**
	 * Export per-channel unit-variance raw_whitened residuals for Stage R10 bout/step scoring.
	 */
	internal fun evalArmChannelResidualsForR10(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		r8: CalibV34BodyResult,
		armBand: CalibV34BandCopy,
		config: CalibV34Config,
		armBase: CalibV34ArmSingleResult,
	): Map<String, CalibV34ChannelResidual> {
		if (!armBase.available) return emptyMap()
		val fk = computeBodyFkForArms(precond, regimes, r8)
		val ex = extrasCache[armBase]
		val stateBase = ex?.r10RawResult ?: armBase
		val stateEx = extrasCache[stateBase] ?: ex
		val ctrlKeep = if (config.c1bExcludeCtrlGlides) {
			if (armBase.side == 0) precond.ctrlFaultKeepL else precond.ctrlFaultKeepR
		} else {
			null
		}
		val ctrlFlag = if (config.c1bExcludeCtrlGlides) {
			if (armBase.side == 0) precond.ctrlFaultFlaggedCountL else precond.ctrlFaultFlaggedCountR
		} else {
			0
		}
		val ctx = buildArmContext(
			precond, polarity, regimes, balance, r8, armBand, fk, config, CalibV34SegmentMask(),
			side = armBase.side, initSingle = stateBase, gateShouldersDistance = stateBase.ridgeGated,
			shoulderEvidence = stateEx?.shoulderEvidence,
			ctrlFaultKeep = ctrlKeep, ctrlFaultFlagged = ctrlFlag,
		).ctx ?: return emptyMap()
		val x = reconstructStateVector(ctx, stateBase)
		updateArmFrozenWeights(ctx, x)

		val mG = ctx.mG
		val sideTag = if (ctx.side == 0) "L" else "R"
		val p = ArmFrameParams()
		fillFrameParams(ctx, x, p)
		val r8Buf = DoubleArray(8)
		val scratch = DoubleArray(18)
		val chaBuf = ChaFrameBuf()

		val posDim = if (ctx.useVarproGrip) 3 else 1
		val posRes = FloatArray(mG * posDim)
		val posW = FloatArray(mG)
		val plRes = FloatArray(mG)
		val plW = FloatArray(mG)
		val chaRes = if (ctx.nCleanCha > 0) FloatArray(mG * 3) else null
		val chaW = if (ctx.nCleanCha > 0) FloatArray(mG) else null
		val carRes = if (ctx.useLaidigCarry) FloatArray(mG) else null
		val carW = if (ctx.useLaidigCarry) FloatArray(mG) else null

		for (k in 0 until mG) {
			val dpsi = evalDriftAtFrame(ctx, x, k)
			evalArmFrameRawResiduals(ctx, k, p, dpsi, r8Buf, scratch, chaBuf)
			val swPos = ctx.sqrtWG[k] * ctx.wElevG[k] * ctx.posScale
			posW[k] = (swPos * swPos).toFloat()
			if (posDim == 3) {
				posRes[k * 3] = r8Buf[0].toFloat()
				posRes[k * 3 + 1] = r8Buf[1].toFloat()
				posRes[k * 3 + 2] = r8Buf[2].toFloat()
			} else {
				posRes[k] = r8Buf[0].toFloat()
			}
			val wb = ctx.wBendG[k]
			plRes[k] = r8Buf[3].toFloat()
			plW[k] = (wb * wb).toFloat()
			if (chaRes != null && chaW != null) {
				val wc = if (ctx.okChaG[k]) ctx.sqrtWGNosq[k] else 0.0
				chaRes[k * 3] = r8Buf[4].toFloat()
				chaRes[k * 3 + 1] = r8Buf[5].toFloat()
				chaRes[k * 3 + 2] = r8Buf[6].toFloat()
				chaW[k] = (wc * wc).toFloat()
			}
			if (carRes != null && carW != null) {
				val wca = ctx.wCarryG[k]
				carRes[k] = r8Buf[7].toFloat()
				carW[k] = (wca * wca).toFloat()
			}
		}

		val out = LinkedHashMap<String, CalibV34ChannelResidual>(4)
		out["ARM_$sideTag"] = CalibV34ChannelResidual("ARM_$sideTag", mG, posDim, ctx.idxG, posRes, posW)
		out["ARM_${sideTag}_PLANE"] = CalibV34ChannelResidual("ARM_${sideTag}_PLANE", mG, 1, ctx.idxG, plRes, plW)
		if (chaRes != null && chaW != null) {
			out["ARM_${sideTag}_CHA"] = CalibV34ChannelResidual("ARM_${sideTag}_CHA", mG, 3, ctx.idxG, chaRes, chaW)
		}
		if (carRes != null && carW != null) {
			out["ARM_${sideTag}_CARRY"] = CalibV34ChannelResidual("ARM_${sideTag}_CARRY", mG, 1, ctx.idxG, carRes, carW)
		}
		return out
	}

	// -----------------------------------------------------------------------
	// Ported chest/shoulder FK from r8_body_legs_solve.py compute_body_fk
	// -----------------------------------------------------------------------
	private fun computeBodyFkForArms(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		r8: CalibV34BodyResult,
	): BodyFkForArms {
		val n = precond.nGrid
		val head = precond.sensors[S_HEAD]
		val chest = precond.sensors[S_CHEST]
		val hip = precond.sensors[S_HIP]
		val hasChest = r8.activeImus.contains(IMU_CHEST) && chest != null && chest.present
		val hasHip = r8.activeImus.contains(IMU_HIP) && hip != null && hip.present
		if (head == null || !head.present || chest == null || !chest.present || hip == null || !hip.present || !hasChest || !hasHip) {
			return BodyFkForArms(
				false, 0, FloatArray(0), FloatArray(0), FloatArray(0),
				Array(9) { FloatArray(0) }, FloatArray(0), FloatArray(0), FloatArray(0),
				FloatArray(0), FloatArray(0), FloatArray(0), FloatArray(0),
			)
		}
		val waist = precond.sensors[S_WAIST]
		val waistActive = if (r8.activeImus.contains(IMU_WAIST) && waist != null && waist.present) waist else null
		val t0S = precond.tGridS(regimes.standAnchorIdx)
		val lHead = r8.bonesM[BONE_HEAD]
		val lNeck = r8.bonesM[BONE_NECK]
		val psi0 = r8.psiBody0Rad

		val rrCh = computeRRight(psi0, r8.phiRad[IMU_CHEST], r8.dyRad[IMU_CHEST], r8.dxRad[IMU_CHEST], r8.dzRad[IMU_CHEST])
		val rrHp = computeRRight(psi0, r8.phiRad[IMU_HIP], r8.dyRad[IMU_HIP], r8.dxRad[IMU_HIP], r8.dzRad[IMU_HIP])
		val rrWa = if (waistActive != null) {
			computeRRight(psi0, r8.phiRad[IMU_WAIST], r8.dyRad[IMU_WAIST], r8.dxRad[IMU_WAIST], r8.dzRad[IMU_WAIST])
		} else {
			DoubleArray(9)
		}

		val pNeckX = FloatArray(n)
		val pNeckY = FloatArray(n)
		val pNeckZ = FloatArray(n)
		val rChArr = Array(9) { FloatArray(n) }
		val uChYX = FloatArray(n)
		val uChYY = FloatArray(n)
		val uChYZ = FloatArray(n)
		val uChZX = FloatArray(n)
		val uChZY = FloatArray(n)
		val uChZZ = FloatArray(n)
		val chTiltDeg = FloatArray(n)

		val rHmd = DoubleArray(9)
		val rG = DoubleArray(9)
		val rt = DoubleArray(9)
		val rTmp = DoubleArray(9)
		val rSl = DoubleArray(27) // [0..8]=HIP, [9..17]=WAIST, [18..26]=CHEST
		val slWork9 = DoubleArray(9)
		val slWork3 = DoubleArray(3)
		val sigOut4 = DoubleArray(4)

		for (t in 0 until n) {
			val ts = precond.tGridS(t)
			IkMath.quatToMat3(head.qx[t].toDouble(), head.qy[t].toDouble(), head.qz[t].toDouble(), head.qw[t].toDouble(), rHmd, 0)

			// CHEST world rotation -> rSl[18..26]
			IkMath.quatToMat3(chest.qx[t].toDouble(), chest.qy[t].toDouble(), chest.qz[t].toDouble(), chest.qw[t].toDouble(), rG, 0)
			IkMath.mat3MulTransB(rG, 0, r8.rStand[IMU_CHEST], 0, rt, 0)
			IkMath.mat3Mul(rt, 0, rrCh, 0, rTmp, 0)
			val angCh = r8.phiRad[IMU_CHEST] - evalR8DriftAt(r8, IMU_CHEST, ts, t0S)
			applyRotYLeft(angCh, rTmp, rSl, 18)

			// HIP world rotation -> rSl[0..8]
			IkMath.quatToMat3(hip.qx[t].toDouble(), hip.qy[t].toDouble(), hip.qz[t].toDouble(), hip.qw[t].toDouble(), rG, 0)
			IkMath.mat3MulTransB(rG, 0, r8.rStand[IMU_HIP], 0, rt, 0)
			IkMath.mat3Mul(rt, 0, rrHp, 0, rTmp, 0)
			val angHp = r8.phiRad[IMU_HIP] - evalR8DriftAt(r8, IMU_HIP, ts, t0S)
			applyRotYLeft(angHp, rTmp, rSl, 0)

			// WAIST world rotation -> rSl[9..17]
			if (waistActive != null) {
				IkMath.quatToMat3(waistActive.qx[t].toDouble(), waistActive.qy[t].toDouble(), waistActive.qz[t].toDouble(), waistActive.qw[t].toDouble(), rG, 0)
				IkMath.mat3MulTransB(rG, 0, r8.rStand[IMU_WAIST], 0, rt, 0)
				IkMath.mat3Mul(rt, 0, rrWa, 0, rTmp, 0)
				val angWa = r8.phiRad[IMU_WAIST] - evalR8DriftAt(r8, IMU_WAIST, ts, t0S)
				applyRotYLeft(angWa, rTmp, rSl, 9)
			} else {
				IkMath.slerpMat3(rSl, 0, rSl, 18, W6T_DEFAULT, rSl, 9, slWork9, slWork3)
			}

			// Python v4.1 _curved_spine_deltas_rad (r8_body_legs_solve.py:308-322) is lumbar-only:
			// d_nk = 0, d_ch = 0 (ribcage CHEST-WAIST pitches rigidly).
			val dNk = 0.0
			val dCh = 0.0
			val cNk = 1.0
			val sNk = 0.0
			val cCh = 1.0
			val sCh = 0.0

			pNeckX[t] = (head.vx[t].toDouble() + lHead * rHmd[2] - lNeck * (rHmd[1] * cNk + rHmd[2] * sNk)).toFloat()
			pNeckY[t] = (head.vy[t].toDouble() + lHead * rHmd[5] - lNeck * (rHmd[4] * cNk + rHmd[5] * sNk)).toFloat()
			pNeckZ[t] = (head.vz[t].toDouble() + lHead * rHmd[8] - lNeck * (rHmd[7] * cNk + rHmd[8] * sNk)).toFloat()

			for (c in 0 until 9) rChArr[c][t] = rSl[18 + c].toFloat()
			val uyx = rSl[19] * cCh + rSl[20] * sCh
			val uyy = rSl[22] * cCh + rSl[23] * sCh
			val uyz = rSl[25] * cCh + rSl[26] * sCh
			uChYX[t] = uyx.toFloat()
			uChYY[t] = uyy.toFloat()
			uChYZ[t] = uyz.toFloat()
			val uxx = rSl[18]
			val uxy = rSl[21]
			val uxz = rSl[24]
			val czx = uxy * uyz - uxz * uyy
			val czy = uxz * uyx - uxx * uyz
			val czz = uxx * uyy - uxy * uyx
			val czn = max(sqrt(czx * czx + czy * czy + czz * czz), 1e-12)
			uChZX[t] = (czx / czn).toFloat()
			uChZY[t] = (czy / czn).toFloat()
			uChZZ[t] = (czz / czn).toFloat()
			chTiltDeg[t] = (acos(rSl[22].coerceIn(-1.0, 1.0)) * RAD_TO_DEG).toFloat()
		}

		return BodyFkForArms(true, n, pNeckX, pNeckY, pNeckZ, rChArr, uChYX, uChYY, uChYZ, uChZX, uChZY, uChZZ, chTiltDeg)
	}

	internal fun evalR8DriftAt(r8: CalibV34BodyResult, imuSlot: Int, tS: Double, t0S: Double): Double {
		if (imuSlot !in r8.driftCoeffs.indices) return 0.0
		val coeffs = r8.driftCoeffs[imuSlot]
		if (coeffs.isEmpty()) return 0.0
		val kt = r8.knotT
		if (r8.driftMode == "linear" && coeffs.size == 1) {
			return coeffs[0] * (tS - t0S)
		}
		if (kt.isEmpty()) return 0.0
		if (coeffs.size == kt.size) {
			return interpPiecewiseLinear(tS, kt, coeffs)
		}
		if (coeffs.size == kt.size - 1 && kt.size >= 2) {
			val tRef = t0S.coerceIn(kt[0], kt[kt.size - 1])
			var fixedK = 0
			var bestD = abs(kt[0] - tRef)
			for (k in 1 until kt.size) {
				val d = abs(kt[k] - tRef)
				if (d < bestD) {
					bestD = d
					fixedK = k
				}
			}
			val full = DoubleArray(kt.size)
			var ci = 0
			for (k in kt.indices) {
				if (k != fixedK) full[k] = coeffs[ci++]
			}
			val vRef = interpPiecewiseLinear(tRef, kt, full)
			return interpPiecewiseLinear(tS, kt, full) - vRef
		}
		return 0.0
	}

	internal fun interpPiecewiseLinear(t: Double, xs: DoubleArray, ys: DoubleArray): Double {
		val n = xs.size
		if (n == 0) return 0.0
		if (n == 1 || t <= xs[0]) return ys[0]
		if (t >= xs[n - 1]) return ys[n - 1]
		var lo = 0
		var hi = n - 1
		while (hi - lo > 1) {
			val mid = (lo + hi) ushr 1
			if (xs[mid] <= t) lo = mid else hi = mid
		}
		val dt = xs[hi] - xs[lo]
		if (dt <= 1e-12) return ys[lo]
		val u = ((t - xs[lo]) / dt).coerceIn(0.0, 1.0)
		return ys[lo] * (1.0 - u) + ys[hi] * u
	}

	// -----------------------------------------------------------------------
	// Context builder (strictly decoupled per side)
	// -----------------------------------------------------------------------
	private fun buildArmContext(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		r8: CalibV34BodyResult,
		armBand: CalibV34BandCopy,
		fk: BodyFkForArms,
		config: CalibV34Config,
		segmentMask: CalibV34SegmentMask,
		side: Int,
		initSingle: CalibV34ArmSingleResult?,
		gateShouldersDistance: Boolean,
		shoulderEvidence: CalibV34ShoulderInertia.FullEvidence? = null,
		ctrlFaultKeep: BooleanArray? = null,
		ctrlFaultFlagged: Int = 0,
	): ArmCtxBuildResult {
		val uaImu = if (side == 0) IMU_L_UA else IMU_R_UA
		val uaSensor = if (side == 0) S_L_UA else S_R_UA
		val ctrlSensor = if (side == 0) S_L_CTRL else S_R_CTRL
		val subIdx = if (side == 0) SUBSYS_ARM_L else SUBSYS_ARM_R
		val sign = if (side == 0) -1.0 else 1.0
		val sideTag = if (side == 0) "L" else "R"

		if (!fk.valid) return ArmCtxBuildResult(null, "unavailable")
		val uaG = precond.sensors[uaSensor] ?: return ArmCtxBuildResult(null, "unavailable")
		val ctrlG = precond.sensors[ctrlSensor] ?: return ArmCtxBuildResult(null, "unavailable")
		if (!uaG.present || !ctrlG.present) return ArmCtxBuildResult(null, "unavailable")
		if (polarity.quarantined[uaImu]) return ArmCtxBuildResult(null, "unavailable")
		val useUaAccel = uaG.hasAcceleration
		val subArm = balance.subsystems[subIdx]
		if (!subArm.available) return ArmCtxBuildResult(null, "unavailable")

		val nGrid = precond.nGrid
		val dtS = balance.dtS
		val mGeomHead = balance.bandMasks[BAND_GEOM][S_HEAD] ?: return ArmCtxBuildResult(null, "unavailable")
		val mGeomCh = balance.bandMasks[BAND_GEOM][S_CHEST] ?: return ArmCtxBuildResult(null, "unavailable")
		val mGeomUa = balance.bandMasks[BAND_GEOM][uaSensor] ?: return ArmCtxBuildResult(null, "unavailable")
		val mGeomCtrl = balance.bandMasks[BAND_GEOM][ctrlSensor] ?: return ArmCtxBuildResult(null, "unavailable")

		val segHead = segmentMask.get("HEAD")
		val segCh = segmentMask.get("CHEST")
		val segUa = segmentMask.get(if (side == 0) "L_UA" else "R_UA")
		val segCtrl = segmentMask.get(if (side == 0) "L_CTRL" else "R_CTRL")
		val segArm = segmentMask.get("ARM_$sideTag")
		val freeGeometry = config.calibratedBonesM == null
		val headG = precond.sensors[S_HEAD] ?: return ArmCtxBuildResult(null, "unavailable")
		val chG = precond.sensors[S_CHEST] ?: return ArmCtxBuildResult(null, "unavailable")

		// Keep direct positions separate from the slow acceleration filter in FTS (r9_arms_solve.py:1078-1088).
		val gs = buildArmGeomSelection(
			precond, subArm, headG, chG, uaG, ctrlG,
			mGeomHead, mGeomCh, mGeomUa, mGeomCtrl,
			segHead, segCh, segUa, segCtrl, segArm,
			ctrlFaultKeep, freeGeometry, nGrid, dtS,
		) ?: return ArmCtxBuildResult(null, "unavailable")
		val mG = gs.mG
		val idxG = gs.idxG
		val tG = gs.tG

		// Extract controller rotations and check usability first
		val rCtrl = Array(9) { FloatArray(mG) }
		val pCtrlX = FloatArray(mG)
		val pCtrlY = FloatArray(mG)
		val pCtrlZ = FloatArray(mG)
		val rTmp = DoubleArray(9)
		for (k in 0 until mG) {
			val t = idxG[k]
			IkMath.quatToMat3(ctrlG.qx[t].toDouble(), ctrlG.qy[t].toDouble(), ctrlG.qz[t].toDouble(), ctrlG.qw[t].toDouble(), rTmp, 0)
			for (c in 0 until 9) rCtrl[c][k] = rTmp[c].toFloat()
			pCtrlX[k] = ctrlG.vx[t]
			pCtrlY[k] = ctrlG.vy[t]
			pCtrlZ[k] = ctrlG.vz[t]
		}
		val ctrlRotUsable = checkCtrlRotUsable(rCtrl, mG)

		// ChA mask on arm_1_5hz (unprojected R_lin'' and centered d^2(pos)/dt^2)
		val mArmHead = balance.bandMasks[BAND_ARM_1_5HZ][S_HEAD]
		val mArmCh = balance.bandMasks[BAND_ARM_1_5HZ][S_CHEST]
		val mArmUa = balance.bandMasks[BAND_ARM_1_5HZ][uaSensor]
		val mArmCtrl = balance.bandMasks[BAND_ARM_1_5HZ][ctrlSensor]
		val pairKey = if (side == 0) "arm_L_ch_a" else "arm_R_ch_a"
		val pairPacked = balance.pairedMasks[pairKey]
		val pairBool = balance.pairedMasks["${pairKey}_deriv_ok"]
		val abHead = armBand.sensors[S_HEAD]
		val abCh = armBand.sensors[S_CHEST]
		val abUa = armBand.sensors[uaSensor]
		val abCtrl = armBand.sensors[ctrlSensor]
		var hasArmBand = false
		val okChaG = BooleanArray(mG)
		var nCleanCha = 0
		if (useUaAccel &&
			abHead != null &&
			abCh != null &&
			abUa != null &&
			abCtrl != null &&
			abHead.k != null &&
			abCh.k != null &&
			abUa.k != null &&
			abCtrl.k != null
		) {
			hasArmBand = true
			if (mArmHead != null &&
				mArmCh != null &&
				mArmUa != null &&
				mArmCtrl != null
			) {
				for (k in 0 until mG) {
					val t = idxG[k]
					val pairOk = when {
						pairPacked != null -> hasFlag(pairPacked, t, FLAG_DERIV_OBS)
						pairBool != null -> pairBool[t].toInt() != 0
						else -> hasFlag(mArmUa, t, FLAG_DERIV_OBS) && hasFlag(mArmCtrl, t, FLAG_DERIV_OBS)
					}
					val ok = pairOk &&
						hasFlag(mArmHead, t, FLAG_DERIV_OBS) &&
						hasFlag(mArmCh, t, FLAG_DERIV_OBS) &&
						abCtrl.ax[t].isFinite() &&
						abCtrl.ay[t].isFinite() &&
						abCtrl.az[t].isFinite() &&
						abUa.ax[t].isFinite() &&
						abUa.ay[t].isFinite() &&
						abUa.az[t].isFinite() &&
						abHead.ax[t].isFinite() &&
						abHead.ay[t].isFinite() &&
						abHead.az[t].isFinite()
					okChaG[k] = ok
					if (ok) nCleanCha++
				}
			}
		}

		// Bones & anchor ratios (zero 1.62 m hardcoded prior)
		val calBones = config.calibratedBonesM
		val lockBones = calBones != null
		val mode = if (lockBones) "auto_mount" else "fts"
		val hRef = if (r8.eyeHeightM.isFinite() && r8.eyeHeightM >= 0.80) r8.eyeHeightM else regimes.yStandM
		val ancWSh = if (calBones != null && calBones[BONE_SHOULDERS_WIDTH] > 0.0) calBones[BONE_SHOULDERS_WIDTH] else RATIO_SH_WIDTH * hRef
		val ancDSh = if (calBones != null && calBones[BONE_SHOULDERS_DISTANCE] > 0.0) calBones[BONE_SHOULDERS_DISTANCE] else RATIO_SH_DIST * hRef
		val ancLUa = if (calBones != null && calBones[BONE_UPPER_ARM] > 0.0) calBones[BONE_UPPER_ARM] else RATIO_UPPER_ARM * hRef
		val ancLLa = if (calBones != null && calBones[BONE_LOWER_ARM] > 0.0) calBones[BONE_LOWER_ARM] else RATIO_LOWER_ARM * hRef

		// R8 can move the chest reference when the nominal stand was masked.
		// The arm shares its physical yaw epoch, independently of the drift origin.
		val t0S = precond.tGridS(regimes.standAnchorIdx)
		if (nGrid <= 0) return ArmCtxBuildResult(null, "no_shared_arm_yaw_reference")
		var i0 = when {
			r8.rStandChestYawIdx >= 0 -> r8.rStandChestYawIdx
			r8.rStandI0 >= 0 -> r8.rStandI0
			else -> regimes.standAnchorIdx
		}.coerceIn(0, nGrid - 1)
		val segRefUa = segmentMask.get(if (side == 0) "REFERENCE_L_UA" else "REFERENCE_R_UA")
		val segRefCh = segmentMask.get("REFERENCE_CHEST")
		val okYaw = BooleanArray(nGrid)
		for (t in 0 until nGrid) {
			if (!hasFlag(mGeomUa, t, FLAG_OBSERVED)) continue
			if (!hasFlag(mGeomCh, t, FLAG_OBSERVED)) continue
			if (segUa != null && t < segUa.size && !segUa[t]) continue
			if (segRefUa != null && t < segRefUa.size && !segRefUa[t]) continue
			if (segRefCh != null && t < segRefCh.size && !segRefCh[t]) continue
			if (!uaG.qx[t].isFinite() || !uaG.qy[t].isFinite() || !uaG.qz[t].isFinite() || !uaG.qw[t].isFinite()) continue
			okYaw[t] = true
		}
		val yawRef = i0
		if (i0 !in 0 until nGrid || !okYaw[i0]) {
			var bestIdx = -1
			var bestDist = Int.MAX_VALUE
			for (t in 0 until nGrid) {
				if (!okYaw[t]) continue
				val d = abs(t - i0)
				if (d < bestDist) {
					bestDist = d
					bestIdx = t
				}
			}
			if (bestIdx < 0) return ArmCtxBuildResult(null, "no_shared_arm_yaw_reference")
			i0 = bestIdx
		}
		var rStandUa: DoubleArray
		val rStandUaTier: String
		val c1cCalmHangUsed: Boolean
		if (config.standAnchorOverride != null &&
			uaImu < regimes.rStand.size &&
			isValidRotMat3(regimes.rStand[uaImu])
		) {
			rStandUa = regimes.rStand[uaImu].copyOf()
			rStandUaTier = "legacy_i0"
			c1cCalmHangUsed = false
		} else if (config.c1cCalmHangRStandUa) {
			val chRes = getRStandUaCalmHang(
				uaG = uaG,
				ctrlG = ctrlG,
				fk = fk,
				mGeomUa = mGeomUa,
				mGeomCtrl = mGeomCtrl,
				ctrlFaultKeep = ctrlFaultKeep,
				segUa = segUa,
				segCtrl = segCtrl,
				i0 = i0,
				dtS = dtS,
				sharedYaw = config.c1cSharedYaw,
				okI0 = okYaw,
			)
			rStandUa = chRes.first
			rStandUaTier = chRes.second
			c1cCalmHangUsed = rStandUaTier != "fallback_i0"
		} else {
			rStandUa = getRStandSingle(uaG, mGeomUa, i0, okYaw)
			rStandUaTier = "legacy_i0"
			c1cCalmHangUsed = false
		}
		// A missing arm sample can put the nearest valid tick across a turn.
		// Transport its heading back with the measured chest rotation, retaining tilt.
		if (config.standAnchorOverride == null &&
			yawRef != i0 &&
			(config.c1cSharedYaw || !config.c1cCalmHangRStandUa)
		) {
			if (yawRef !in 0 until nGrid ||
				!hasFlag(mGeomCh, yawRef, FLAG_OBSERVED) ||
				(segRefCh != null && yawRef < segRefCh.size && !segRefCh[yawRef]) ||
				!chG.qx[i0].isFinite() ||
				!chG.qy[i0].isFinite() ||
				!chG.qz[i0].isFinite() ||
				!chG.qw[i0].isFinite() ||
				!chG.qx[yawRef].isFinite() ||
				!chG.qy[yawRef].isFinite() ||
				!chG.qz[yawRef].isFinite() ||
				!chG.qw[yawRef].isFinite()
			) {
				return ArmCtxBuildResult(null, "undefined_arm_yaw_transport")
			}
			val chI = DoubleArray(9)
			val chR = DoubleArray(9)
			for (c in 0 until 9) {
				val vi = fk.rCh[c][i0].toDouble()
				val vr = fk.rCh[c][yawRef].toDouble()
				if (!vi.isFinite() || !vr.isFinite()) {
					return ArmCtxBuildResult(null, "undefined_arm_yaw_transport")
				}
				chI[c] = vi
				chR[c] = vr
			}
			val turn = DoubleArray(9)
			IkMath.mat3MulTransB(chI, 0, chR, 0, turn, 0)
			val a = turn[2] - turn[6]
			val b = turn[0] + turn[8]
			if (!(a + b).isFinite() || hypot(a, b) <= Math.ulp(1.0)) {
				return ArmCtxBuildResult(null, "undefined_arm_yaw_transport")
			}
			val transported = DoubleArray(9)
			applyRotYLeft(-atan2(a, b), rStandUa, transported, 0)
			rStandUa = transported
		}
		val rStandCh = r8.rStand[IMU_CHEST]

		// Stand-relative UA rotations and weights on idxG (chest FK read via shared fk[idxG[k]])
		val rtUa = Array(9) { FloatArray(mG) }
		val wG = DoubleArray(mG)
		val sqrtWG = DoubleArray(mG)
		val sqrtWGNosq = DoubleArray(mG)
		val rMat = DoubleArray(9)
		for (k in 0 until mG) {
			val t = idxG[k]
			IkMath.quatToMat3(uaG.qx[t].toDouble(), uaG.qy[t].toDouble(), uaG.qz[t].toDouble(), uaG.qw[t].toDouble(), rMat, 0)
			IkMath.mat3MulTransB(rMat, 0, rStandUa, 0, rTmp, 0)
			for (c in 0 until 9) rtUa[c][k] = rTmp[c].toFloat()
			val rel = armWeightVal(subArm.wBal[t], gs.freeGeometry, gs.meanKnown) / gs.meanNz
			val wGNosqK = (rel / gs.keptMean) / gs.corrN
			val wSq = 1.0 - 0.80 * smoothstep((fk.chTiltDeg[t].toDouble() - 30.0) / 30.0)
			wG[k] = wGNosqK * wSq
			sqrtWG[k] = sqrt(max(0.0, wG[k]))
			sqrtWGNosq[k] = sqrt(max(0.0, wGNosqK))
		}

		// World angular velocities from geom R_so3 ONLY (zero SteamVR ang_vel!)
		val wUaX = FloatArray(mG)
		val wUaY = FloatArray(mG)
		val wUaZ = FloatArray(mG)
		val wCtrlX = FloatArray(mG)
		val wCtrlY = FloatArray(mG)
		val wCtrlZ = FloatArray(mG)
		computeWorldOmegaAtIdx(uaG, idxG, dtS, wUaX, wUaY, wUaZ)
		computeWorldOmegaAtIdx(ctrlG, idxG, dtS, wCtrlX, wCtrlY, wCtrlZ)

		val okOmegaG = BooleanArray(mG)
		var anyOmega = false
		if (ctrlRotUsable) {
			for (k in 0 until mG) {
				val t = idxG[k]
				val ok = hasFlag(mGeomUa, t, FLAG_DERIV_OBS) && hasFlag(mGeomCtrl, t, FLAG_DERIV_OBS)
				okOmegaG[k] = ok
				if (ok) anyOmega = true
			}
		}

		// ChA kinematics computed on-the-fly from armBand to avoid 33 full-length FloatArray(mG) buffers
		val chaSrc: ChaSource? = if (hasArmBand && nCleanCha > 0) {
			buildChaSource(precond, r8, armBand, uaSensor, ctrlSensor, rStandUa, rStandCh, t0S)
		} else {
			null
		}

		// Drift model: zero for 6-DoF optical sensors without accel or polarity-quarantined IMUs; linear_short for IMUs
		val tObs0 = tG[0]
		val tObs1 = tG[mG - 1]
		val durS = max(0.0, tObs1 - tObs0)
		val effDriftMode = if (!useUaAccel) {
			"zero"
		} else if (durS <= config.r9DriftShortMaxS) {
			"linear"
		} else {
			"spline_t0"
		}
		val tRefDrift = t0S.coerceIn(tObs0, tObs1)
		val knotT: DoubleArray
		val fixedK: Int
		val freeCols: IntArray
		val bRefDrift: DoubleArray
		if (effDriftMode == "zero") {
			knotT = DoubleArray(0)
			fixedK = 0
			freeCols = IntArray(0)
			bRefDrift = DoubleArray(0)
		} else if (effDriftMode == "linear") {
			knotT = doubleArrayOf(min(tObs0, t0S), max(tObs1, t0S))
			fixedK = 0
			freeCols = intArrayOf(0)
			bRefDrift = DoubleArray(0)
		} else {
			val nKnots = ((durS / DRIFT_KNOT_SPACING_S).roundToInt() + 1).coerceIn(2, DRIFT_KNOT_MAX)
			knotT = DoubleArray(nKnots) { i ->
				if (nKnots <= 1) tObs0 else tObs0 + (tObs1 - tObs0) * i.toDouble() / (nKnots - 1).toDouble()
			}
			var fkIdx = 0
			var bestD = abs(knotT[0] - tRefDrift)
			for (i in 1 until nKnots) {
				val d = abs(knotT[i] - tRefDrift)
				if (d < bestD) {
					bestD = d
					fkIdx = i
				}
			}
			fixedK = fkIdx
			freeCols = IntArray(nKnots - 1)
			var ci = 0
			for (i in 0 until nKnots) {
				if (i != fixedK) freeCols[ci++] = i
			}
			bRefDrift = DoubleArray(freeCols.size)
			evalSplineBasisRowRaw(tRefDrift, knotT, fixedK, bRefDrift)
		}
		val nFreeK = freeCols.size

		// Parameter index layout
		var ptr = 0
		val idxPhi = ptr++
		val idxDy = ptr++
		val idxDx = ptr++
		val idxDz = ptr++
		val idxLUa = if (!lockBones) ptr++ else -1
		val idxWSh = if (!lockBones) ptr++ else -1
		val idxDSh = if (!lockBones) ptr++ else -1
		val idxKSta = if (!lockBones) ptr++ else -1
		val idxSZ = if (!lockBones) ptr++ else -1
		val idxScStart = if (!lockBones) {
			val s = ptr
			ptr += 4
			s
		} else {
			-1
		}
		val effVarproGrip = ctrlRotUsable
		val idxGStart = if (effVarproGrip) {
			val s = ptr
			ptr += 3
			s
		} else {
			-1
		}
		val idxDriftStart = ptr
		ptr += nFreeK
		val idxDriftEnd = ptr
		val nParams = ptr

		val lb = DoubleArray(nParams) { -1e6 }
		val ub = DoubleArray(nParams) { +1e6 }
		lb[idxDx] = -DX_BOUND_RAD
		ub[idxDx] = +DX_BOUND_RAD
		lb[idxDz] = -DZ_BOUND_RAD
		ub[idxDz] = +DZ_BOUND_RAD
		if (!lockBones) {
			lb[idxLUa] = 0.16
			ub[idxLUa] = 0.44
			lb[idxWSh] = W_SH_BOUNDS_MIN
			ub[idxWSh] = W_SH_BOUNDS_MAX
			if (gateShouldersDistance) {
				lb[idxDSh] = ancDSh - 1e-6
				ub[idxDSh] = ancDSh + 1e-6
			} else {
				lb[idxDSh] = max(0.01, 0.35 * ancDSh)
				ub[idxDSh] = min(0.22, 2.20 * ancDSh)
			}
			lb[idxKSta] = ARM_KSTA_LB
			ub[idxKSta] = ARM_KSTA_UB
			lb[idxSZ] = S_Z_BOUNDS_MIN
			ub[idxSZ] = S_Z_BOUNDS_MAX
			for (j in 0..3) {
				lb[idxScStart + j] = 0.0
				ub[idxScStart + j] = SCURVE_UB_M[j]
			}
		}
		if (idxGStart >= 0) {
			for (c in 0 until 3) {
				lb[idxGStart + c] = -G_NORM_MAX_M
				ub[idxGStart + c] = +G_NORM_MAX_M
			}
		}
		if (effDriftMode == "linear" && nFreeK == 1) {
			val limR = min(0.5, max(0.005, 10.0 * config.r9DriftRatePriorDpm / 60.0)) * DEG_TO_RAD
			lb[idxDriftStart] = -limR
			ub[idxDriftStart] = +limR
		} else if (nFreeK > 0) {
			for (c in 0 until nFreeK) {
				val dtK = abs(knotT[freeCols[c]] - tRefDrift)
				val limD = min(DRIFT_BOUND_RAD, (12.0 + 18.0 * (dtK / 60.0)) * DEG_TO_RAD)
				lb[idxDriftStart + c] = -limD
				ub[idxDriftStart + c] = +limD
			}
		}

		val ctx = ArmCtx(
			side = side,
			imuSlot = uaImu,
			uaSensor = uaSensor,
			ctrlSensor = ctrlSensor,
			sign = sign,
			mode = mode,
			lockBones = lockBones,
			ancLUa = ancLUa,
			ancLLa = ancLLa,
			ancWSh = ancWSh,
			ancDSh = ancDSh,
			psi0 = r8.psiBody0Rad,
			dtS = dtS,
			t0S = t0S,
			mG = mG,
			idxG = idxG,
			tG = tG,
			fk = fk,
			rStandUa = rStandUa,
			rtUa = rtUa,
			pCtrlX = pCtrlX,
			pCtrlY = pCtrlY,
			pCtrlZ = pCtrlZ,
			rCtrl = rCtrl,
			wUaX = wUaX,
			wUaY = wUaY,
			wUaZ = wUaZ,
			wCtrlX = wCtrlX,
			wCtrlY = wCtrlY,
			wCtrlZ = wCtrlZ,
			okOmegaG = okOmegaG,
			okChaG = okChaG,
			nCleanCha = nCleanCha,
			chaSrc = chaSrc,
			wG = wG,
			sqrtWG = sqrtWG,
			sqrtWGNosq = sqrtWGNosq,
			knotT = knotT,
			fixedK = fixedK,
			freeCols = freeCols,
			nFreeK = nFreeK,
			effDriftMode = effDriftMode,
			tRefDrift = tRefDrift,
			bRefDrift = bRefDrift,
			ratePriorDpm = config.r9DriftRatePriorDpm,
			segLowInfo = BooleanArray(max(0, knotT.size - 1)),
			idxPhi = idxPhi,
			idxDy = idxDy,
			idxDx = idxDx,
			idxDz = idxDz,
			idxLUa = idxLUa,
			idxWSh = idxWSh,
			idxDSh = idxDSh,
			idxKSta = idxKSta,
			idxSZ = idxSZ,
			idxScStart = idxScStart,
			idxGStart = idxGStart,
			idxDriftStart = idxDriftStart,
			idxDriftEnd = idxDriftEnd,
			nParams = nParams,
			lb = lb,
			ub = ub,
			ctrlRotUsable = ctrlRotUsable,
			useLaidigCarry = ctrlRotUsable && anyOmega,
			useVarproGrip = effVarproGrip,
			gateShouldersDistance = gateShouldersDistance,
			posScale = 1.0,
			wElevG = DoubleArray(mG) { 1.0 },
			wBendG = DoubleArray(mG),
			wCarryG = DoubleArray(mG),
			invSigCarryG = DoubleArray(mG) { 1.0 / SIG_CARRY_BASE_RPS },
			gFixed = doubleArrayOf(0.0, 0.0, 0.35),
			ancSZ = 0.0,
			ancScurve = DoubleArray(4),
			shoulderEvidence = shoulderEvidence,
			scurveImuGls = prepareScurveImuGls(lockBones, idxScStart, dtS, shoulderEvidence),
			scurveObsAbdOk = !lockBones,
			scurveObsFlxOk = !lockBones,
			rStandUaTier = rStandUaTier,
			c1cCalmHangUsed = c1cCalmHangUsed,
			ctrlFaultFlagged = ctrlFaultFlagged,
			mountTwistSource = if (rStandUaTier != "fallback_i0" && rStandUaTier != "legacy_i0") {
				"calm_hang_fallback"
			} else {
				"single_tick_fallback"
			},
			m2DyRad = null,
			x0 = DoubleArray(nParams),
			uaG = uaG,
			yawReferenceIdx = yawRef,
		)
		ctx.x0 = initializeArmState(ctx, initSingle)
		return ArmCtxBuildResult(ctx, "ok")
	}

	private fun isCloudCompOk(
		headFlags: ByteArray,
		chFlags: ByteArray,
		uaFlags: ByteArray,
		ctrlFlags: ByteArray,
		t: Int,
	): Boolean = hasFlag(headFlags, t, FLAG_CHUNK_OK) &&
		hasFlag(chFlags, t, FLAG_CHUNK_OK) &&
		hasFlag(uaFlags, t, FLAG_CHUNK_OK) &&
		hasFlag(ctrlFlags, t, FLAG_CHUNK_OK)

	private fun armWeightVal(wbRaw: Float, freeGeometry: Boolean, meanKnown: Double): Double {
		val wb = wbRaw.toDouble()
		return if (freeGeometry) {
			sqrt(if (wb.isFinite() && wb > 0.0) wb else meanKnown)
		} else {
			if (wb.isFinite() && wb > 0.0) wb else 0.0
		}
	}

	private fun buildArmGeomSelection(
		precond: CalibV34PrecondResult,
		subArm: CalibV34SubsysBalance,
		headG: CalibV34PrecondSensor,
		chG: CalibV34PrecondSensor,
		uaG: CalibV34PrecondSensor,
		ctrlG: CalibV34PrecondSensor,
		mGeomHead: ByteArray,
		mGeomCh: ByteArray,
		mGeomUa: ByteArray,
		mGeomCtrl: ByteArray,
		segHead: BooleanArray?,
		segCh: BooleanArray?,
		segUa: BooleanArray?,
		segCtrl: BooleanArray?,
		segArm: BooleanArray?,
		ctrlFaultKeep: BooleanArray?,
		freeGeometry: Boolean,
		nGrid: Int,
		dtS: Double,
	): GeomSelection? {
		val radius = if (freeGeometry) kotlin.math.ceil(0.25 / max(dtS, 1e-6)).toInt() + 2 else 0
		var winLo = 0
		var winHi = 0
		var badInWin = 0
		if (freeGeometry) {
			val initHi = min(nGrid, radius + 1)
			while (winHi < initHi) {
				if (!isCloudCompOk(headG.flags, chG.flags, uaG.flags, ctrlG.flags, winHi)) badInWin++
				winHi++
			}
		}

		val okGeom = BooleanArray(nGrid)
		var nzSum = 0.0
		var nzCnt = 0
		for (t in 0 until nGrid) {
			val wbRaw = subArm.wBal[t]
			val cloudOk = if (wbRaw.isFinite() && wbRaw > 0.0f) {
				true
			} else if (freeGeometry) {
				badInWin == 0
			} else {
				false
			}
			val ok = hasFlag(mGeomHead, t, FLAG_OBSERVED) &&
				hasFlag(mGeomCh, t, FLAG_OBSERVED) &&
				hasFlag(mGeomUa, t, FLAG_OBSERVED) &&
				hasFlag(mGeomCtrl, t, FLAG_OBSERVED) &&
				cloudOk &&
				ctrlG.vx[t].isFinite() &&
				ctrlG.vy[t].isFinite() &&
				ctrlG.vz[t].isFinite() &&
				(segHead == null || segHead[t]) &&
				(segCh == null || segCh[t]) &&
				(segUa == null || segUa[t]) &&
				(segCtrl == null || segCtrl[t]) &&
				(segArm == null || segArm[t]) &&
				(ctrlFaultKeep == null || ctrlFaultKeep.size != nGrid || ctrlFaultKeep[t])
			okGeom[t] = ok
			if (ok && wbRaw.isFinite() && wbRaw > 0.0f) {
				nzSum += wbRaw.toDouble()
				nzCnt++
			}
			if (freeGeometry) {
				val nextT = t + 1
				val nextLo = max(0, nextT - radius)
				while (winLo < nextLo) {
					if (!isCloudCompOk(headG.flags, chG.flags, uaG.flags, ctrlG.flags, winLo)) badInWin--
					winLo++
				}
				val nextHi = min(nGrid, nextT + radius + 1)
				while (winHi < nextHi) {
					if (!isCloudCompOk(headG.flags, chG.flags, uaG.flags, ctrlG.flags, winHi)) badInWin++
					winHi++
				}
			}
		}
		if (nzCnt < MIN_CLEAN_FRAMES || nzSum <= 1e-18) return null
		val meanKnown = nzSum / nzCnt.toDouble()
		var effSum = 0.0
		var effCnt = 0
		for (t in 0 until nGrid) {
			if (!okGeom[t]) continue
			val wv = armWeightVal(subArm.wBal[t], freeGeometry, meanKnown)
			if (wv > 0.0) {
				effSum += wv
				effCnt++
			}
		}
		if (effCnt < MIN_CLEAN_FRAMES || effSum <= 1e-18) return null
		val meanNz = effSum / effCnt.toDouble()
		var keptSum = 0.0
		var mG = 0
		for (t in 0 until nGrid) {
			if (!okGeom[t]) continue
			val rel = armWeightVal(subArm.wBal[t], freeGeometry, meanKnown) / meanNz
			if (rel > MIN_W_BAL_REL) {
				keptSum += rel
				mG++
			}
		}
		if (mG < MIN_CLEAN_FRAMES || keptSum <= 1e-18) return null
		val keptMean = keptSum / mG.toDouble()
		val corrN = max(1.0, EFF_CORR_TIME_S / max(dtS, 1e-6))

		val idxG = IntArray(mG)
		val tG = DoubleArray(mG)
		var ki = 0
		for (t in 0 until nGrid) {
			if (!okGeom[t]) continue
			val rel = armWeightVal(subArm.wBal[t], freeGeometry, meanKnown) / meanNz
			if (rel > MIN_W_BAL_REL) {
				idxG[ki] = t
				tG[ki] = precond.tGridS(t)
				ki++
			}
		}
		return GeomSelection(mG, idxG, tG, freeGeometry, meanKnown, meanNz, keptMean, corrN)
	}

	private fun buildChaSource(
		precond: CalibV34PrecondResult,
		r8: CalibV34BodyResult,
		armBand: CalibV34BandCopy,
		uaSensor: Int,
		ctrlSensor: Int,
		rStandUa: DoubleArray,
		rStandCh: DoubleArray,
		t0S: Double,
	): ChaSource {
		val abHead = armBand.sensors[S_HEAD]!!
		val abCh = armBand.sensors[S_CHEST]!!
		val abUa = armBand.sensors[uaSensor]!!
		val abCtrl = armBand.sensors[ctrlSensor]!!
		val rrCh = computeRRight(
			r8.psiBody0Rad,
			r8.phiRad[IMU_CHEST],
			r8.dyRad[IMU_CHEST],
			r8.dxRad[IMU_CHEST],
			r8.dzRad[IMU_CHEST],
		)
		val coeffs = if (IMU_CHEST in r8.driftCoeffs.indices) r8.driftCoeffs[IMU_CHEST] else DoubleArray(0)
		val kt = r8.knotT
		val driftMode: Int
		val fullDrift: DoubleArray
		val driftOffset: Double
		if (coeffs.isEmpty()) {
			driftMode = 0
			fullDrift = DoubleArray(0)
			driftOffset = 0.0
		} else if (r8.driftMode == "linear" && coeffs.size == 1) {
			driftMode = 1
			fullDrift = doubleArrayOf(coeffs[0])
			driftOffset = 0.0
		} else if (kt.isEmpty()) {
			driftMode = 0
			fullDrift = DoubleArray(0)
			driftOffset = 0.0
		} else if (coeffs.size == kt.size) {
			driftMode = 2
			fullDrift = coeffs.copyOf()
			driftOffset = 0.0
		} else if (coeffs.size == kt.size - 1 && kt.size >= 2) {
			val tRef = t0S.coerceIn(kt[0], kt[kt.size - 1])
			var fixedK = 0
			var bestD = abs(kt[0] - tRef)
			for (k in 1 until kt.size) {
				val d = abs(kt[k] - tRef)
				if (d < bestD) {
					bestD = d
					fixedK = k
				}
			}
			val full = DoubleArray(kt.size)
			var ci = 0
			for (k in kt.indices) {
				if (k != fixedK) full[k] = coeffs[ci++]
			}
			driftMode = 2
			fullDrift = full
			driftOffset = interpPiecewiseLinear(tRef, kt, full)
		} else {
			driftMode = 0
			fullDrift = DoubleArray(0)
			driftOffset = 0.0
		}
		return ChaSource(
			precond = precond,
			abHead = abHead,
			abCh = abCh,
			abUa = abUa,
			abCtrl = abCtrl,
			kh = abHead.k!!,
			kc = abCh.k!!,
			ku = abUa.k!!,
			ktCtrl = abCtrl.k!!,
			rStandUa = rStandUa,
			rStandCh = rStandCh,
			lHead = r8.bonesM[BONE_HEAD],
			lNeck = r8.bonesM[BONE_NECK],
			phiCh = r8.phiRad[IMU_CHEST],
			t0S = t0S,
			rrCh = rrCh,
			driftMode = driftMode,
			knotT = kt,
			fullDrift = fullDrift,
			driftOffset = driftOffset,
		)
	}

	private fun fillChaKinematicsAt(src: ChaSource, t: Int, out: ChaFrameBuf) {
		val ts = src.precond.tGridS(t)
		val kh = src.kh
		val kc = src.kc
		val ku = src.ku
		val ktCtrl = src.ktCtrl
		val lHead = src.lHead
		val lNeck = src.lNeck
		out.aNeckX = (src.abHead.ax[t].toDouble() - lNeck * kh[1][t].toDouble() + lHead * kh[2][t].toDouble()).toFloat().toDouble()
		out.aNeckY = (src.abHead.ay[t].toDouble() - lNeck * kh[4][t].toDouble() + lHead * kh[5][t].toDouble()).toFloat().toDouble()
		out.aNeckZ = (src.abHead.az[t].toDouble() - lNeck * kh[7][t].toDouble() + lHead * kh[8][t].toDouble()).toFloat().toDouble()

		for (c in 0 until 9) out.kRaw[c] = kc[c][t].toDouble()
		IkMath.mat3MulTransB(out.kRaw, 0, src.rStandCh, 0, out.ktTmp, 0)
		val angCh = src.phiCh - src.evalChestDrift(ts)
		applyRotYLeft(angCh, out.ktTmp, out.kRot, 0)
		IkMath.mat3Mul(out.kRot, 0, src.rrCh, 0, out.kOut, 0)
		for (c in 0 until 9) out.kChW[c] = out.kOut[c].toFloat().toDouble()

		for (c in 0 until 9) out.kRaw[c] = ku[c][t].toDouble()
		IkMath.mat3MulTransB(out.kRaw, 0, src.rStandUa, 0, out.ktTmp, 0)
		for (c in 0 until 9) out.ktUa[c] = out.ktTmp[c].toFloat().toDouble()

		out.aCtrlX = src.abCtrl.ax[t].toDouble()
		out.aCtrlY = src.abCtrl.ay[t].toDouble()
		out.aCtrlZ = src.abCtrl.az[t].toDouble()
		for (c in 0 until 9) out.kCtrl[c] = ktCtrl[c][t].toDouble()
	}

	private fun checkCtrlRotUsable(rCtrl: Array<FloatArray>, mG: Int): Boolean {
		if (mG < MIN_CLEAN_FRAMES) return false
		val step = max(1, mG / 200)
		for (k in 0 until mG) {
			for (c in 0 until 9) {
				if (!rCtrl[c][k].isFinite()) return false
			}
			if (k % step == 0) {
				val m0 = rCtrl[0][k].toDouble()
				val m1 = rCtrl[1][k].toDouble()
				val m2 = rCtrl[2][k].toDouble()
				val m3 = rCtrl[3][k].toDouble()
				val m4 = rCtrl[4][k].toDouble()
				val m5 = rCtrl[5][k].toDouble()
				val m6 = rCtrl[6][k].toDouble()
				val m7 = rCtrl[7][k].toDouble()
				val m8 = rCtrl[8][k].toDouble()
				val det = m0 * (m4 * m8 - m5 * m7) - m1 * (m3 * m8 - m5 * m6) + m2 * (m3 * m7 - m4 * m6)
				if (abs(det - 1.0) > 0.15) return false
			}
		}
		var mz0 = 0.0
		var mz1 = 0.0
		var mz2 = 0.0
		var my0 = 0.0
		var my1 = 0.0
		var my2 = 0.0
		for (k in 0 until mG) {
			mz0 += rCtrl[2][k]
			mz1 += rCtrl[5][k]
			mz2 += rCtrl[8][k]
			my0 += rCtrl[1][k]
			my1 += rCtrl[4][k]
			my2 += rCtrl[7][k]
		}
		val inv = 1.0 / mG.toDouble()
		mz0 *= inv
		mz1 *= inv
		mz2 *= inv
		my0 *= inv
		my1 *= inv
		my2 *= inv
		var vz = 0.0
		var vy = 0.0
		for (k in 0 until mG) {
			val dz0 = rCtrl[2][k] - mz0
			val dz1 = rCtrl[5][k] - mz1
			val dz2 = rCtrl[8][k] - mz2
			vz += dz0 * dz0 + dz1 * dz1 + dz2 * dz2
			val dy0 = rCtrl[1][k] - my0
			val dy1 = rCtrl[4][k] - my1
			val dy2 = rCtrl[7][k] - my2
			vy += dy0 * dy0 + dy1 * dy1 + dy2 * dy2
		}
		return sqrt(vz * inv) > 0.08 || sqrt(vy * inv) > 0.08
	}

	private fun isValidRotMat3(m: DoubleArray): Boolean {
		if (m.size < 9) return false
		for (i in 0 until 9) {
			if (!m[i].isFinite()) return false
		}
		val det = m[0] *
			(m[4] * m[8] - m[5] * m[7]) -
			m[1] *
			(m[3] * m[8] - m[5] * m[6]) +
			m[2] *
			(m[3] * m[7] - m[4] * m[6])
		return det > 0.5
	}

	private fun getRStandSingle(
		sensor: CalibV34PrecondSensor,
		obsMask: ByteArray,
		i0: Int,
		okI0: BooleanArray? = null,
	): DoubleArray {
		val n = sensor.nGrid
		val okMask = if (okI0 != null && okI0.size == n) okI0 else null
		var pick = -1
		if (i0 in 0 until n && (if (okMask != null) okMask[i0] else hasFlag(obsMask, i0, FLAG_OBSERVED))) {
			pick = i0
		} else {
			var bestDist = Int.MAX_VALUE
			for (t in 0 until n) {
				if (if (okMask != null) okMask[t] else hasFlag(obsMask, t, FLAG_OBSERVED)) {
					val d = abs(t - i0)
					if (d < bestDist) {
						bestDist = d
						pick = t
					}
				}
			}
		}
		if (pick < 0) return IkMath.identityMat3()
		val out = DoubleArray(9)
		IkMath.quatToMat3(
			sensor.qx[pick].toDouble(),
			sensor.qy[pick].toDouble(),
			sensor.qz[pick].toDouble(),
			sensor.qw[pick].toDouble(),
			out,
			0,
		)
		return out
	}

	private fun computeWorldOmegaAtIdx(
		sensor: CalibV34PrecondSensor,
		idxG: IntArray,
		dtS: Double,
		outX: FloatArray,
		outY: FloatArray,
		outZ: FloatArray,
	) {
		val n = sensor.nGrid
		val mG = idxG.size
		if (n < 3 || mG == 0) return
		val inv2Dt = 0.5 / dtS
		val rPrev = DoubleArray(9)
		val rCur = DoubleArray(9)
		val rNext = DoubleArray(9)
		val dR = DoubleArray(9)
		val sMat = DoubleArray(9)

		var gi = 0
		var t = 0
		while (t < n && gi < mG) {
			if (!hasFlag(sensor.flags, t, FLAG_CHUNK_OK)) {
				while (gi < mG && idxG[gi] <= t) gi++
				t++
				continue
			}
			val s = t
			while (t < n && hasFlag(sensor.flags, t, FLAG_CHUNK_OK)) t++
			val e = t
			if (e - s < 3) {
				while (gi < mG && idxG[gi] < e) gi++
				continue
			}
			while (gi < mG && idxG[gi] < e) {
				val idx = idxG[gi]
				val tc = when (idx) {
					s -> s + 1
					e - 1 -> e - 2
					else -> idx
				}
				IkMath.quatToMat3(sensor.qx[tc - 1].toDouble(), sensor.qy[tc - 1].toDouble(), sensor.qz[tc - 1].toDouble(), sensor.qw[tc - 1].toDouble(), rPrev, 0)
				IkMath.quatToMat3(sensor.qx[tc].toDouble(), sensor.qy[tc].toDouble(), sensor.qz[tc].toDouble(), sensor.qw[tc].toDouble(), rCur, 0)
				IkMath.quatToMat3(sensor.qx[tc + 1].toDouble(), sensor.qy[tc + 1].toDouble(), sensor.qz[tc + 1].toDouble(), sensor.qw[tc + 1].toDouble(), rNext, 0)
				for (c in 0 until 9) dR[c] = (rNext[c] - rPrev[c]) * inv2Dt
				IkMath.mat3MulTransB(dR, 0, rCur, 0, sMat, 0)
				outX[gi] = (0.5 * (sMat[7] - sMat[5])).toFloat()
				outY[gi] = (0.5 * (sMat[2] - sMat[6])).toFloat()
				outZ[gi] = (0.5 * (sMat[3] - sMat[1])).toFloat()
				gi++
			}
		}
	}

	// -----------------------------------------------------------------------
	// SCoRE linear g initialization & 36-point S^1 azimuth/dy initialization
	// -----------------------------------------------------------------------
	private fun scoreInitialPhi(
		ctx: ArmCtx,
		lUa: Double,
		halfSignW: Double,
		dSh: Double,
		sw: Double,
		phiC: Double,
	): Double {
		val mG = ctx.mG
		val c = cos(phiC)
		val s = sin(phiC)
		var mu = 0.0
		for (k in 0 until mG) {
			val t = ctx.idxG[k]
			val px = ctx.fk.pNeckX[t] + halfSignW * ctx.fk.rCh[0][t] - dSh * ctx.fk.uChYX[t]
			val py = ctx.fk.pNeckY[t] + halfSignW * ctx.fk.rCh[3][t] - dSh * ctx.fk.uChYY[t]
			val pz = ctx.fk.pNeckZ[t] + halfSignW * ctx.fk.rCh[6][t] - dSh * ctx.fk.uChYZ[t]
			val uyX = ctx.rtUa[1][k].toDouble()
			val uyY = ctx.rtUa[4][k].toDouble()
			val uyZ = ctx.rtUa[7][k].toDouble()
			val dx = ctx.pCtrlX[k] - (px - lUa * (c * uyX + s * uyZ))
			val dy = ctx.pCtrlY[k] - (py - lUa * uyY)
			val dz = ctx.pCtrlZ[k] - (pz - lUa * (-s * uyX + c * uyZ))
			mu += ctx.wG[k] * sqrt(dx * dx + dy * dy + dz * dz)
		}
		mu /= sw
		var vSum = 0.0
		for (k in 0 until mG) {
			val t = ctx.idxG[k]
			val px = ctx.fk.pNeckX[t] + halfSignW * ctx.fk.rCh[0][t] - dSh * ctx.fk.uChYX[t]
			val py = ctx.fk.pNeckY[t] + halfSignW * ctx.fk.rCh[3][t] - dSh * ctx.fk.uChYY[t]
			val pz = ctx.fk.pNeckZ[t] + halfSignW * ctx.fk.rCh[6][t] - dSh * ctx.fk.uChYZ[t]
			val uyX = ctx.rtUa[1][k].toDouble()
			val uyY = ctx.rtUa[4][k].toDouble()
			val uyZ = ctx.rtUa[7][k].toDouble()
			val dx = ctx.pCtrlX[k] - (px - lUa * (c * uyX + s * uyZ))
			val dy = ctx.pCtrlY[k] - (py - lUa * uyY)
			val dz = ctx.pCtrlZ[k] - (pz - lUa * (-s * uyX + c * uyZ))
			val dd = sqrt(dx * dx + dy * dy + dz * dz) - mu
			vSum += ctx.wG[k] * dd * dd
		}
		val penLo = max(0.0, 0.18 - mu)
		val penHi = max(0.0, mu - 0.52)
		return vSum / sw + 2.0 * (penLo * penLo + penHi * penHi)
	}

	private fun searchInitialPhiDy(ctx: ArmCtx): DoubleArray {
		val lUa = ctx.ancLUa
		val wSh = ctx.ancWSh
		val dSh = ctx.ancDSh
		val halfSignW = 0.5 * ctx.sign * wSh
		val mG = ctx.mG
		var swTmp = 0.0
		for (k in 0 until mG) swTmp += ctx.wG[k]
		val sw = if (swTmp < 1e-9) 1e-9 else swTmp

		var bestPhi = 0.0
		var bestScore = Double.POSITIVE_INFINITY
		for (i in 0 until 36) {
			val ph = -PI + (2.0 * PI * i.toDouble()) / 36.0
			val sc = scoreInitialPhi(ctx, lUa, halfSignW, dSh, sw, ph)
			if (sc < bestScore) {
				bestScore = sc
				bestPhi = ph
			}
		}
		val coarse = bestPhi
		bestScore = Double.POSITIVE_INFINITY
		for (degOff in -9..9) {
			val ph = coarse + degOff.toDouble() * DEG_TO_RAD
			val sc = scoreInitialPhi(ctx, lUa, halfSignW, dSh, sw, ph)
			if (sc < bestScore) {
				bestScore = sc
				bestPhi = ph
			}
		}
		val phi0 = IkMath.wrapRad(bestPhi)

		// Bent-elbow humeral roll dy0 search (36-pt)
		val c0 = cos(phi0)
		val s0 = sin(phi0)
		val wbArr = DoubleArray(mG)
		val d0Arr = DoubleArray(mG)
		val d2Arr = DoubleArray(mG)
		var wbSum = 0.0
		for (k in 0 until mG) {
			val t = ctx.idxG[k]
			val px = ctx.fk.pNeckX[t] + halfSignW * ctx.fk.rCh[0][t] - dSh * ctx.fk.uChYX[t]
			val py = ctx.fk.pNeckY[t] + halfSignW * ctx.fk.rCh[3][t] - dSh * ctx.fk.uChYY[t]
			val pz = ctx.fk.pNeckZ[t] + halfSignW * ctx.fk.rCh[6][t] - dSh * ctx.fk.uChYZ[t]
			val uyX = ctx.rtUa[1][k].toDouble()
			val uyY = ctx.rtUa[4][k].toDouble()
			val uyZ = ctx.rtUa[7][k].toDouble()
			val uwX = c0 * uyX + s0 * uyZ
			val uwZ = -s0 * uyX + c0 * uyZ
			val fx = ctx.pCtrlX[k] - (px - lUa * uwX)
			val fy = ctx.pCtrlY[k] - (py - lUa * uyY)
			val fz = ctx.pCtrlZ[k] - (pz - lUa * uwZ)
			val fn = max(sqrt(fx * fx + fy * fy + fz * fz), 1e-9)
			val fhx = fx / fn
			val fhy = fy / fn
			val fhz = fz / fn
			val cosEl = ((-uwX) * fhx + (-uyY) * fhy + (-uwZ) * fhz).coerceIn(-1.0, 1.0)
			val wb = (1.0 - cosEl * cosEl) * ctx.wG[k]
			wbArr[k] = wb
			wbSum += wb
			val ux0 = ctx.rtUa[0][k].toDouble()
			val ux1 = ctx.rtUa[3][k].toDouble()
			val ux2 = ctx.rtUa[6][k].toDouble()
			val uz0 = ctx.rtUa[2][k].toDouble()
			val uz1 = ctx.rtUa[5][k].toDouble()
			val uz2 = ctx.rtUa[8][k].toDouble()
			d0Arr[k] = (c0 * ux0 + s0 * ux2) * fhx + ux1 * fhy + (-s0 * ux0 + c0 * ux2) * fhz
			d2Arr[k] = (c0 * uz0 + s0 * uz2) * fhx + uz1 * fhy + (-s0 * uz0 + c0 * uz2) * fhz
		}
		var dy0 = 0.0
		if (wbSum > 1e-6) {
			var bestC = Double.POSITIVE_INFINITY
			for (i in 0 until 36) {
				val dyG = -PI + (2.0 * PI * i.toDouble()) / 36.0
				val ang = ctx.psi0 + dyG - phi0
				val cR = cos(ang)
				val sR = sin(ang)
				var cVal = 0.0
				for (k in 0 until mG) {
					val orth = d0Arr[k] * cR - d2Arr[k] * sR
					val back = max(0.0, d0Arr[k] * sR + d2Arr[k] * cR)
					cVal += wbArr[k] * (orth * orth + 1.5 * back * back)
				}
				if (cVal < bestC) {
					bestC = cVal
					dy0 = dyG
				}
			}
			dy0 = IkMath.wrapRad(dy0)
		}
		return doubleArrayOf(phi0, dy0)
	}

	private fun solveScoreGLinear(ctx: ArmCtx, x: DoubleArray): DoubleArray {
		val p = ArmFrameParams()
		fillFrameParams(ctx, x, p)
		val h = DoubleArray(9)
		h[0] = 1e-3
		h[4] = 1e-3
		h[8] = 1e-3
		val rhs = DoubleArray(3)
		val chaSrc = ctx.chaSrc
		val useAcc = ctx.nCleanCha >= 10 && chaSrc != null
		val invSigP = 1.0 / 0.040
		val invSigA = 1.0 / SIG_CHA_MPS2
		val rUa = DoubleArray(9)
		val uUa = DoubleArray(3)
		val chaBuf = ChaFrameBuf()
		val halfSignW = 0.5 * ctx.sign * p.wSh

		for (k in 0 until ctx.mG) {
			val t = ctx.idxG[k]
			val dpsi = evalDriftAtFrame(ctx, x, k)
			val ang = p.phi - dpsi
			computeRUaAndLag(ctx, k, p, ang, rUa, uUa)
			val pShX = ctx.fk.pNeckX[t] + halfSignW * ctx.fk.rCh[0][t] - p.dSh * ctx.fk.uChYX[t]
			val pShY = ctx.fk.pNeckY[t] + halfSignW * ctx.fk.rCh[3][t] - p.dSh * ctx.fk.uChYY[t]
			val pShZ = ctx.fk.pNeckZ[t] + halfSignW * ctx.fk.rCh[6][t] - p.dSh * ctx.fk.uChYZ[t]
			val bx = (pShX - p.lUa * uUa[0]) - ctx.pCtrlX[k]
			val by = (pShY - p.lUa * uUa[1]) - ctx.pCtrlY[k]
			val bz = (pShZ - p.lUa * uUa[2]) - ctx.pCtrlZ[k]
			val wp = ctx.wG[k] * invSigP * invSigP
			if (wp > 0.0) {
				accumulate3x3NormalEq(ctx.rCtrl, k, wp, bx, by, bz, h, rhs)
			}
			if (useAcc && ctx.okChaG[k]) {
				fillChaKinematicsAt(chaSrc!!, t, chaBuf)
				val wa = ctx.wG[k] * invSigA * invSigA
				val aShX = chaBuf.aNeckX + chaBuf.kChW[0] * p.shVecX + chaBuf.kChW[1] * p.shVecY
				val aShY = chaBuf.aNeckY + chaBuf.kChW[3] * p.shVecX + chaBuf.kChW[4] * p.shVecY
				val aShZ = chaBuf.aNeckZ + chaBuf.kChW[6] * p.shVecX + chaBuf.kChW[7] * p.shVecY
				val aRtX = chaBuf.ktUa[0] * p.uaRtX + chaBuf.ktUa[1] * p.uaRtY + chaBuf.ktUa[2] * p.uaRtZ
				val aRtY = chaBuf.ktUa[3] * p.uaRtX + chaBuf.ktUa[4] * p.uaRtY + chaBuf.ktUa[5] * p.uaRtZ
				val aRtZ = chaBuf.ktUa[6] * p.uaRtX + chaBuf.ktUa[7] * p.uaRtY + chaBuf.ktUa[8] * p.uaRtZ
				val ca = cos(ang)
				val sa = sin(ang)
				val bax = (aShX - p.lUa * (ca * aRtX + sa * aRtZ)) - chaBuf.aCtrlX
				val bay = (aShY - p.lUa * aRtY) - chaBuf.aCtrlY
				val baz = (aShZ - p.lUa * (-sa * aRtX + ca * aRtZ)) - chaBuf.aCtrlZ
				accumulate3x3NormalEqFlat(chaBuf.kCtrl, wa, bax, bay, baz, h, rhs)
			}
		}

		val gOut = DoubleArray(3)
		val lFlat = DoubleArray(9)
		if (!IkMath.solveSpdCholeskyInPlace(3, h, rhs, gOut, lFlat, 1e-12, false)) {
			gOut[0] = 0.0
			gOut[1] = 0.0
			gOut[2] = 0.35
		}
		clampGBoxInPlace(gOut, 0)
		return gOut
	}

	private fun accumulate3x3NormalEq(
		mat: Array<FloatArray>,
		k: Int,
		w: Double,
		bx: Double,
		by: Double,
		bz: Double,
		h: DoubleArray,
		rhs: DoubleArray,
	) {
		val m00 = mat[0][k].toDouble()
		val m01 = mat[1][k].toDouble()
		val m02 = mat[2][k].toDouble()
		val m10 = mat[3][k].toDouble()
		val m11 = mat[4][k].toDouble()
		val m12 = mat[5][k].toDouble()
		val m20 = mat[6][k].toDouble()
		val m21 = mat[7][k].toDouble()
		val m22 = mat[8][k].toDouble()
		h[0] += w * (m00 * m00 + m10 * m10 + m20 * m20)
		h[1] += w * (m00 * m01 + m10 * m11 + m20 * m21)
		h[2] += w * (m00 * m02 + m10 * m12 + m20 * m22)
		h[4] += w * (m01 * m01 + m11 * m11 + m21 * m21)
		h[5] += w * (m01 * m02 + m11 * m12 + m21 * m22)
		h[8] += w * (m02 * m02 + m12 * m12 + m22 * m22)
		h[3] = h[1]
		h[6] = h[2]
		h[7] = h[5]
		rhs[0] += w * (m00 * bx + m10 * by + m20 * bz)
		rhs[1] += w * (m01 * bx + m11 * by + m21 * bz)
		rhs[2] += w * (m02 * bx + m12 * by + m22 * bz)
	}

	private fun accumulate3x3NormalEqFlat(
		mat: DoubleArray,
		w: Double,
		bx: Double,
		by: Double,
		bz: Double,
		h: DoubleArray,
		rhs: DoubleArray,
	) {
		val m00 = mat[0]
		val m01 = mat[1]
		val m02 = mat[2]
		val m10 = mat[3]
		val m11 = mat[4]
		val m12 = mat[5]
		val m20 = mat[6]
		val m21 = mat[7]
		val m22 = mat[8]
		h[0] += w * (m00 * m00 + m10 * m10 + m20 * m20)
		h[1] += w * (m00 * m01 + m10 * m11 + m20 * m21)
		h[2] += w * (m00 * m02 + m10 * m12 + m20 * m22)
		h[4] += w * (m01 * m01 + m11 * m11 + m21 * m21)
		h[5] += w * (m01 * m02 + m11 * m12 + m21 * m22)
		h[8] += w * (m02 * m02 + m12 * m12 + m22 * m22)
		h[3] = h[1]
		h[6] = h[2]
		h[7] = h[5]
		rhs[0] += w * (m00 * bx + m10 * by + m20 * bz)
		rhs[1] += w * (m01 * bx + m11 * by + m21 * bz)
		rhs[2] += w * (m02 * bx + m12 * by + m22 * bz)
	}

	private fun initializeArmState(ctx: ArmCtx, initSingle: CalibV34ArmSingleResult?): DoubleArray {
		val x0 = DoubleArray(ctx.nParams)
		if (!ctx.lockBones) {
			x0[ctx.idxLUa] = ctx.ancLUa
			x0[ctx.idxWSh] = ctx.ancWSh
			x0[ctx.idxDSh] = ctx.ancDSh
			x0[ctx.idxKSta] = ARM_KSTA_MU
			if (ctx.idxSZ >= 0) x0[ctx.idxSZ] = ctx.ancSZ
			if (ctx.idxScStart >= 0) {
				for (j in 0..3) x0[ctx.idxScStart + j] = 0.0
			}
		}
		if (initSingle != null && initSingle.solved) {
			x0[ctx.idxPhi] = initSingle.phiRad
			x0[ctx.idxDy] = initSingle.dyRad
			x0[ctx.idxDx] = initSingle.dxRad
			x0[ctx.idxDz] = initSingle.dzRad
			if (!ctx.lockBones) {
				x0[ctx.idxLUa] = initSingle.lUaM
				x0[ctx.idxKSta] = initSingle.kSta
				val ex = extrasCache[initSingle]
				if (ex != null) {
					x0[ctx.idxWSh] = ex.wShM
					x0[ctx.idxDSh] = ex.dShM
					if (ctx.idxSZ >= 0) x0[ctx.idxSZ] = ex.sZM
					if (ctx.idxScStart >= 0 && ex.scurveM.size == 4) {
						for (j in 0..3) x0[ctx.idxScStart + j] = ex.scurveM[j]
					}
				}
			}
			if (ctx.idxGStart >= 0 && initSingle.dCtrlElbow.size == 3) {
				x0[ctx.idxGStart] = initSingle.dCtrlElbow[0]
				x0[ctx.idxGStart + 1] = initSingle.dCtrlElbow[1]
				x0[ctx.idxGStart + 2] = initSingle.dCtrlElbow[2]
				clampGBoxInPlace(x0, ctx.idxGStart)
			}
		} else {
			val pd = searchInitialPhiDy(ctx)
			x0[ctx.idxPhi] = pd[0]
			x0[ctx.idxDy] = pd[1]
			if (ctx.idxGStart >= 0) {
				val g0 = solveScoreGLinear(ctx, x0)
				x0[ctx.idxGStart] = g0[0]
				x0[ctx.idxGStart + 1] = g0[1]
				x0[ctx.idxGStart + 2] = g0[2]
			}
		}
		for (j in 0 until ctx.nParams) {
			val lo = ctx.lb[j] + 1e-9
			val hi = ctx.ub[j] - 1e-9
			x0[j] = if (lo <= hi) x0[j].coerceIn(lo, hi) else 0.5 * (ctx.lb[j] + ctx.ub[j])
		}
		return x0
	}

	private fun reconstructStateVector(ctx: ArmCtx, armBase: CalibV34ArmSingleResult): DoubleArray {
		val x = DoubleArray(ctx.nParams)
		x[ctx.idxPhi] = armBase.phiRad
		x[ctx.idxDy] = armBase.dyRad
		x[ctx.idxDx] = armBase.dxRad
		x[ctx.idxDz] = armBase.dzRad
		if (!ctx.lockBones) {
			x[ctx.idxLUa] = armBase.lUaM
			x[ctx.idxKSta] = armBase.kSta
			val ex = extrasCache[armBase]
			x[ctx.idxWSh] = ex?.wShM ?: ctx.ancWSh
			x[ctx.idxDSh] = ex?.dShM ?: ctx.ancDSh
			if (ctx.idxSZ >= 0) x[ctx.idxSZ] = ex?.sZM ?: ctx.ancSZ
			if (ctx.idxScStart >= 0) {
				val sc = ex?.scurveM
				for (j in 0..3) x[ctx.idxScStart + j] = if (sc != null && sc.size == 4) sc[j] else ctx.ancScurve[j]
			}
		}
		if (ctx.idxGStart >= 0 && armBase.dCtrlElbow.size == 3) {
			x[ctx.idxGStart] = armBase.dCtrlElbow[0]
			x[ctx.idxGStart + 1] = armBase.dCtrlElbow[1]
			x[ctx.idxGStart + 2] = armBase.dCtrlElbow[2]
		}
		if (armBase.driftActive && ctx.nFreeK > 0 && armBase.driftCoeffs.size == ctx.nFreeK) {
			for (c in 0 until ctx.nFreeK) x[ctx.idxDriftStart + c] = armBase.driftCoeffs[c]
		}
		val ex = extrasCache[armBase]
		if (ex != null && ex.segLowInfo.size == ctx.segLowInfo.size) {
			ctx.segLowInfo = ex.segLowInfo.copyOf()
		}
		if (!armBase.driftActive && ctx.nFreeK > 0) {
			for (c in ctx.idxDriftStart until ctx.idxDriftEnd) {
				ctx.lb[c] = 0.0
				ctx.ub[c] = 0.0
				x[c] = 0.0
			}
		}
		return x
	}

	// -----------------------------------------------------------------------
	// Frozen weight updates & low-info spline segment computation
	// -----------------------------------------------------------------------
	private fun updateArmFrozenWeights(ctx: ArmCtx, x: DoubleArray) {
		val p = ArmFrameParams()
		fillFrameParams(ctx, x, p)
		val rUa = DoubleArray(9)
		val uUa = DoubleArray(3)
		val scDelta = DoubleArray(3)
		val halfSignW = 0.5 * ctx.sign * p.wSh

		for (k in 0 until ctx.mG) {
			val dpsi = evalDriftAtFrame(ctx, x, k)
			val ang = p.phi - dpsi
			computeRUaAndLag(ctx, k, p, ang, rUa, uUa)
			evalScurveDeltaAt(ctx, k, uUa[0], uUa[1], uUa[2], p.cUpAbd, p.cInAbd, p.cBkAbd, p.cUpFlx, scDelta)

			val t = ctx.idxG[k]
			val pShX = ctx.fk.pNeckX[t] + halfSignW * ctx.fk.rCh[0][t] - p.dSh * ctx.fk.uChYX[t] + p.sZ * ctx.fk.uChZX[t]
			val pShY = ctx.fk.pNeckY[t] + halfSignW * ctx.fk.rCh[3][t] - p.dSh * ctx.fk.uChYY[t] + p.sZ * ctx.fk.uChZY[t]
			val pShZ = ctx.fk.pNeckZ[t] + halfSignW * ctx.fk.rCh[6][t] - p.dSh * ctx.fk.uChYZ[t] + p.sZ * ctx.fk.uChZZ[t]
			val fx = ctx.pCtrlX[k] - (pShX + scDelta[0] - p.lUa * uUa[0])
			val fy = ctx.pCtrlY[k] - (pShY + scDelta[1] - p.lUa * uUa[1])
			val fz = ctx.pCtrlZ[k] - (pShZ + scDelta[2] - p.lUa * uUa[2])
			val fn = max(sqrt(fx * fx + fy * fy + fz * fz), 1e-9)
			val fhx = fx / fn
			val fhy = fy / fn
			val fhz = fz / fn

			val cosEl = ((-uUa[0]) * fhx + (-uUa[1]) * fhy + (-uUa[2]) * fhz).coerceIn(-1.0, 1.0)
			val flexDeg = acos(cosEl) * RAD_TO_DEG
			val wBell = smoothstep((flexDeg - 24.0) / 24.0) * (1.0 - smoothstep((flexDeg - 108.0) / 32.0))

			// Safe-pocket humeral-STA weighting: R_rel = R_ch^T @ r_ua
			val c00 = ctx.fk.rCh[0][t] * rUa[0] + ctx.fk.rCh[3][t] * rUa[3] + ctx.fk.rCh[6][t] * rUa[6]
			val c02 = ctx.fk.rCh[0][t] * rUa[2] + ctx.fk.rCh[3][t] * rUa[5] + ctx.fk.rCh[6][t] * rUa[8]
			val c20 = ctx.fk.rCh[2][t] * rUa[0] + ctx.fk.rCh[5][t] * rUa[3] + ctx.fk.rCh[8][t] * rUa[6]
			val c22 = ctx.fk.rCh[2][t] * rUa[2] + ctx.fk.rCh[5][t] * rUa[5] + ctx.fk.rCh[8][t] * rUa[8]
			val axTwistDeg = abs(atan2(c02 - c20, c00 + c22) * RAD_TO_DEG)
			val wSta = 1.0 - 0.65 * smoothstep((axTwistDeg - 15.0) / 30.0)

			// With the moving-pivot scapulohumeral S-curve active, high-elevation frames
			// inform clavicle elevation, retraction, and inward contraction instead of being attenuated.
			val wElev = 1.0
			ctx.wElevG[k] = wElev
			ctx.wBendG[k] = sqrt(max(0.0, wBell * wSta)) * ctx.sqrtWG[k] * wElev

			if (ctx.useLaidigCarry) {
				if (ctx.okOmegaG[k]) {
					val sinFl = sqrt(max(0.0, 1.0 - cosEl * cosEl))
					val gFl = smoothstep((sinFl - 0.30) / 0.25)
					ctx.wCarryG[k] = sqrt(max(0.0, gFl)) * ctx.sqrtWG[k] * wElev
					val ca = cos(ang)
					val sa = sin(ang)
					val wx = ctx.wUaX[k].toDouble()
					val wy = ctx.wUaY[k].toDouble()
					val wz = ctx.wUaZ[k].toDouble()
					val dwx = (ca * wx + sa * wz) - ctx.wCtrlX[k]
					val dwy = wy - ctx.wCtrlY[k]
					val dwz = (-sa * wx + ca * wz) - ctx.wCtrlZ[k]
					val dw2 = dwx * dwx + dwy * dwy + dwz * dwz
					ctx.invSigCarryG[k] = 1.0 / sqrt(SIG_CARRY_BASE_RPS * SIG_CARRY_BASE_RPS + 0.04 * dw2)
				} else {
					ctx.wCarryG[k] = 0.0
					ctx.invSigCarryG[k] = 1.0 / SIG_CARRY_BASE_RPS
				}
			} else {
				ctx.wCarryG[k] = 0.0
			}
		}
	}

	private fun computeArmSegLowInfo(ctx: ArmCtx): BooleanArray {
		val nKnots = ctx.knotT.size
		if (nKnots < 2 || ctx.mG == 0) return BooleanArray(0)
		val nSeg = nKnots - 1
		val wSeg = DoubleArray(nSeg)
		var tot = 0.0
		var sumInfo = 0.0
		for (k in 0 until ctx.mG) {
			sumInfo += ctx.wBendG[k] * ctx.wBendG[k] + ctx.wCarryG[k] * ctx.wCarryG[k]
		}
		val useFallback = sumInfo <= 1e-12
		for (k in 0 until ctx.mG) {
			val seg = findSegmentRight(ctx.knotT, ctx.tG[k], nSeg)
			val wi = if (useFallback) ctx.wG[k] else (ctx.wBendG[k] * ctx.wBendG[k] + ctx.wCarryG[k] * ctx.wCarryG[k])
			wSeg[seg] += wi
			tot += wi
		}
		if (tot <= 1e-12) return BooleanArray(nSeg) { true }
		return BooleanArray(nSeg) { s -> (wSeg[s] / tot) * nSeg.toDouble() < LOW_INFO_REL_FRAC }
	}

	// -----------------------------------------------------------------------
	// Zero-allocation per-frame residual & prior evaluators
	// -----------------------------------------------------------------------
	private fun fillFrameParams(ctx: ArmCtx, x: DoubleArray, out: ArmFrameParams) {
		out.phi = x[ctx.idxPhi]
		out.dy = x[ctx.idxDy]
		out.dx = x[ctx.idxDx]
		out.dz = x[ctx.idxDz]
		if (ctx.lockBones) {
			out.lUa = ctx.ancLUa
			out.wSh = ctx.ancWSh
			out.dSh = ctx.ancDSh
			out.kSta = 1.0
			out.sZ = ctx.ancSZ
			out.cUpAbd = ctx.ancScurve[0]
			out.cInAbd = ctx.ancScurve[1]
			out.cBkAbd = ctx.ancScurve[2]
			out.cUpFlx = ctx.ancScurve[3]
		} else {
			out.lUa = x[ctx.idxLUa]
			out.wSh = x[ctx.idxWSh]
			out.dSh = x[ctx.idxDSh]
			out.kSta = x[ctx.idxKSta]
			out.sZ = if (ctx.idxSZ >= 0) x[ctx.idxSZ] else ctx.ancSZ
			if (ctx.idxScStart >= 0) {
				out.cUpAbd = x[ctx.idxScStart]
				out.cInAbd = x[ctx.idxScStart + 1]
				out.cBkAbd = x[ctx.idxScStart + 2]
				out.cUpFlx = x[ctx.idxScStart + 3]
			} else {
				out.cUpAbd = ctx.ancScurve[0]
				out.cInAbd = ctx.ancScurve[1]
				out.cBkAbd = ctx.ancScurve[2]
				out.cUpFlx = ctx.ancScurve[3]
			}
		}
		if (ctx.idxGStart >= 0) {
			out.gx = x[ctx.idxGStart]
			out.gy = x[ctx.idxGStart + 1]
			out.gz = x[ctx.idxGStart + 2]
		} else {
			out.gx = ctx.gFixed[0]
			out.gy = ctx.gFixed[1]
			out.gz = ctx.gFixed[2]
		}
		computeRRightInto(ctx.psi0, out.phi, out.dy, out.dx, out.dz, out.rRight)
		out.uaRtX = out.rRight[1]
		out.uaRtY = out.rRight[4]
		out.uaRtZ = out.rRight[7]
		out.shVecX = 0.5 * ctx.sign * out.wSh
		out.shVecY = -out.dSh
		out.shVecZ = out.sZ
		val gn = sqrt(out.gx * out.gx + out.gy * out.gy + out.gz * out.gz)
		out.gNorm = gn
		if (gn > 1e-9) {
			out.gxUnit = out.gx / gn
			out.gyUnit = out.gy / gn
			out.gzUnit = out.gz / gn
		} else {
			out.gxUnit = 0.0
			out.gyUnit = 0.0
			out.gzUnit = 1.0
		}
	}

	private fun computeRUaAndLag(
		ctx: ArmCtx,
		k: Int,
		p: ArmFrameParams,
		ang: Double,
		outRUa: DoubleArray,
		outUUa: DoubleArray,
	) {
		val r0 = ctx.rtUa[0][k].toDouble()
		val r1 = ctx.rtUa[1][k].toDouble()
		val r2 = ctx.rtUa[2][k].toDouble()
		val r3 = ctx.rtUa[3][k].toDouble()
		val r4 = ctx.rtUa[4][k].toDouble()
		val r5 = ctx.rtUa[5][k].toDouble()
		val r6 = ctx.rtUa[6][k].toDouble()
		val r7 = ctx.rtUa[7][k].toDouble()
		val r8 = ctx.rtUa[8][k].toDouble()
		val rr = p.rRight
		val m00 = r0 * rr[0] + r1 * rr[3] + r2 * rr[6]
		val m01 = r0 * rr[1] + r1 * rr[4] + r2 * rr[7]
		val m02 = r0 * rr[2] + r1 * rr[5] + r2 * rr[8]
		val m10 = r3 * rr[0] + r4 * rr[3] + r5 * rr[6]
		val m11 = r3 * rr[1] + r4 * rr[4] + r5 * rr[7]
		val m12 = r3 * rr[2] + r4 * rr[5] + r5 * rr[8]
		val m20 = r6 * rr[0] + r7 * rr[3] + r8 * rr[6]
		val m21 = r6 * rr[1] + r7 * rr[4] + r8 * rr[7]
		val m22 = r6 * rr[2] + r7 * rr[5] + r8 * rr[8]
		val c = cos(ang)
		val s = sin(ang)
		outRUa[0] = c * m00 + s * m20
		outRUa[1] = c * m01 + s * m21
		outRUa[2] = c * m02 + s * m22
		outRUa[3] = m10
		outRUa[4] = m11
		outRUa[5] = m12
		outRUa[6] = -s * m00 + c * m20
		outRUa[7] = -s * m01 + c * m21
		outRUa[8] = -s * m02 + c * m22

		val ux = outRUa[1]
		val uy = outRUa[4]
		val uz = outRUa[7]
		if (abs(p.kSta - 1.0) <= 1e-6) {
			outUUa[0] = ux
			outUUa[1] = uy
			outUUa[2] = uz
			return
		}
		val t = ctx.idxG[k]
		val cyX = ctx.fk.uChYX[t].toDouble()
		val cyY = ctx.fk.uChYY[t].toDouble()
		val cyZ = ctx.fk.uChYZ[t].toDouble()
		val ct = (ux * cyX + uy * cyY + uz * cyZ).coerceIn(-1.0, 1.0)
		val px = ux - ct * cyX
		val py = uy - ct * cyY
		val pz = uz - ct * cyZ
		val pn = sqrt(px * px + py * py + pz * pz)
		if (pn > 1e-9) {
			val thE = min(3.08, acos(ct) / max(p.kSta, 1e-3))
			val ce = cos(thE)
			val se = sin(thE) / pn
			outUUa[0] = ce * cyX + se * px
			outUUa[1] = ce * cyY + se * py
			outUUa[2] = ce * cyZ + se * pz
		} else {
			outUUa[0] = ux
			outUUa[1] = uy
			outUUa[2] = uz
		}
	}

	/**
	 * Evaluates weighted data residuals for frame `k` into `out8`:
	 * `[0..2] = ARM_pos, [3] = ARM_PLANE, [4..6] = ARM_CHA, [7] = ARM_CARRY`.
	 * Returns 8 (inactive slots are zeroed).
	 */
	private fun evalArmFrameResiduals(
		ctx: ArmCtx,
		k: Int,
		p: ArmFrameParams,
		dpsi: Double,
		out8: DoubleArray,
		scratch18: DoubleArray,
		chaBuf: ChaFrameBuf,
	): Int {
		evalArmFrameRawResiduals(ctx, k, p, dpsi, out8, scratch18, chaBuf)
		val swPos = ctx.sqrtWG[k] * ctx.wElevG[k] * ctx.posScale
		out8[0] *= swPos
		out8[1] *= swPos
		out8[2] *= swPos
		out8[3] *= ctx.wBendG[k]
		if (ctx.nCleanCha > 0 && ctx.okChaG[k]) {
			val swCha = ctx.sqrtWGNosq[k]
			out8[4] *= swCha
			out8[5] *= swCha
			out8[6] *= swCha
		} else {
			out8[4] = 0.0
			out8[5] = 0.0
			out8[6] = 0.0
		}
		out8[7] = if (ctx.useLaidigCarry) out8[7] * ctx.wCarryG[k] else 0.0
		return 8
	}

	/**
	 * Evaluates unweighted unit-variance `raw_whitened` residuals for frame `k` into `out8`.
	 */
	private fun evalArmFrameRawResiduals(
		ctx: ArmCtx,
		k: Int,
		p: ArmFrameParams,
		dpsi: Double,
		out8: DoubleArray,
		scratch18: DoubleArray,
		chaBuf: ChaFrameBuf,
	) {
		val ang = p.phi - dpsi
		val ca = cos(ang)
		val sa = sin(ang)
		val rUa = scratch18 // [0..8]
		val uUaX: Double
		val uUaY: Double
		val uUaZ: Double
		// Compute rUa and lagged uUa inline into scratch18[0..11]
		run {
			val r0 = ctx.rtUa[0][k].toDouble()
			val r1 = ctx.rtUa[1][k].toDouble()
			val r2 = ctx.rtUa[2][k].toDouble()
			val r3 = ctx.rtUa[3][k].toDouble()
			val r4 = ctx.rtUa[4][k].toDouble()
			val r5 = ctx.rtUa[5][k].toDouble()
			val r6 = ctx.rtUa[6][k].toDouble()
			val r7 = ctx.rtUa[7][k].toDouble()
			val r8 = ctx.rtUa[8][k].toDouble()
			val rr = p.rRight
			val m01 = r0 * rr[1] + r1 * rr[4] + r2 * rr[7]
			val m02 = r0 * rr[2] + r1 * rr[5] + r2 * rr[8]
			val m11 = r3 * rr[1] + r4 * rr[4] + r5 * rr[7]
			val m12 = r3 * rr[2] + r4 * rr[5] + r5 * rr[8]
			val m21 = r6 * rr[1] + r7 * rr[4] + r8 * rr[7]
			val m22 = r6 * rr[2] + r7 * rr[5] + r8 * rr[8]
			rUa[1] = ca * m01 + sa * m21
			rUa[2] = ca * m02 + sa * m22
			rUa[4] = m11
			rUa[5] = m12
			rUa[7] = -sa * m01 + ca * m21
			rUa[8] = -sa * m02 + ca * m22
			val ux = rUa[1]
			val uy = rUa[4]
			val uz = rUa[7]
			if (abs(p.kSta - 1.0) <= 1e-6) {
				uUaX = ux
				uUaY = uy
				uUaZ = uz
			} else {
				val t = ctx.idxG[k]
				val cyX = ctx.fk.uChYX[t].toDouble()
				val cyY = ctx.fk.uChYY[t].toDouble()
				val cyZ = ctx.fk.uChYZ[t].toDouble()
				val ct = (ux * cyX + uy * cyY + uz * cyZ).coerceIn(-1.0, 1.0)
				val px = ux - ct * cyX
				val py = uy - ct * cyY
				val pz = uz - ct * cyZ
				val pn = sqrt(px * px + py * py + pz * pz)
				if (pn > 1e-9) {
					val thE = min(3.08, acos(ct) / max(p.kSta, 1e-3))
					val ce = cos(thE)
					val se = sin(thE) / pn
					uUaX = ce * cyX + se * px
					uUaY = ce * cyY + se * py
					uUaZ = ce * cyZ + se * pz
				} else {
					uUaX = ux
					uUaY = uy
					uUaZ = uz
				}
			}
		}

		// 1. Primary 3D elbow closure on geom (40 Hz BW)
		val scDelta = doubleArrayOf(0.0, 0.0, 0.0)
		evalScurveDeltaAt(ctx, k, uUaX, uUaY, uUaZ, p.cUpAbd, p.cInAbd, p.cBkAbd, p.cUpFlx, scDelta)
		val t = ctx.idxG[k]
		val pShX = ctx.fk.pNeckX[t] + p.shVecX * ctx.fk.rCh[0][t] + p.shVecY * ctx.fk.uChYX[t] + p.shVecZ * ctx.fk.uChZX[t]
		val pShY = ctx.fk.pNeckY[t] + p.shVecX * ctx.fk.rCh[3][t] + p.shVecY * ctx.fk.uChYY[t] + p.shVecZ * ctx.fk.uChZY[t]
		val pShZ = ctx.fk.pNeckZ[t] + p.shVecX * ctx.fk.rCh[6][t] + p.shVecY * ctx.fk.uChYZ[t] + p.shVecZ * ctx.fk.uChZZ[t]
		val pElX = pShX + scDelta[0] - p.lUa * uUaX
		val pElY = pShY + scDelta[1] - p.lUa * uUaY
		val pElZ = pShZ + scDelta[2] - p.lUa * uUaZ

		if (ctx.useVarproGrip) {
			val pCtrlElX = ctx.pCtrlX[k] + ctx.rCtrl[0][k] * p.gx + ctx.rCtrl[1][k] * p.gy + ctx.rCtrl[2][k] * p.gz
			val pCtrlElY = ctx.pCtrlY[k] + ctx.rCtrl[3][k] * p.gx + ctx.rCtrl[4][k] * p.gy + ctx.rCtrl[5][k] * p.gz
			val pCtrlElZ = ctx.pCtrlZ[k] + ctx.rCtrl[6][k] * p.gx + ctx.rCtrl[7][k] * p.gy + ctx.rCtrl[8][k] * p.gz
			out8[0] = (pElX - pCtrlElX) / SIG_EL_CLOSURE_M
			out8[1] = (pElY - pCtrlElY) / SIG_EL_CLOSURE_M
			out8[2] = (pElZ - pCtrlElZ) / SIG_EL_CLOSURE_M
		} else {
			val dEffCtrl = hypot(ctx.ancLLa + V2_FALLBACK_HAND_Z, V2_FALLBACK_HAND_Y)
			val dx = ctx.pCtrlX[k] - pElX
			val dy = ctx.pCtrlY[k] - pElY
			val dz = ctx.pCtrlZ[k] - pElZ
			out8[0] = (sqrt(dx * dx + dy * dy + dz * dz) - dEffCtrl) / SIG_DIST_FALLBACK_M
			out8[1] = 0.0
			out8[2] = 0.0
		}

		// 2. Balanced bent-elbow anti-hyperextension guard
		val fx = ctx.pCtrlX[k] - pElX
		val fy = ctx.pCtrlY[k] - pElY
		val fz = ctx.pCtrlZ[k] - pElZ
		val fn = max(sqrt(fx * fx + fy * fy + fz * fz), 1e-9)
		val fhx = fx / fn
		val fhy = fy / fn
		val fhz = fz / fn
		val fwdDot = (-rUa[2]) * fhx + (-rUa[5]) * fhy + (-rUa[8]) * fhz
		out8[3] = max(0.0, -fwdDot) / SIG_FWD_BASE

		// 3. ChA elbow acceleration on arm_1_5hz (unprojected R_lin'')
		val chaSrc = ctx.chaSrc
		if (ctx.nCleanCha > 0 && ctx.okChaG[k] && chaSrc != null) {
			fillChaKinematicsAt(chaSrc, t, chaBuf)
			val aShX = chaBuf.aNeckX + chaBuf.kChW[0] * p.shVecX + chaBuf.kChW[1] * p.shVecY + chaBuf.kChW[2] * p.shVecZ
			val aShY = chaBuf.aNeckY + chaBuf.kChW[3] * p.shVecX + chaBuf.kChW[4] * p.shVecY + chaBuf.kChW[5] * p.shVecZ
			val aShZ = chaBuf.aNeckZ + chaBuf.kChW[6] * p.shVecX + chaBuf.kChW[7] * p.shVecY + chaBuf.kChW[8] * p.shVecZ
			val aRtX = chaBuf.ktUa[0] * p.uaRtX + chaBuf.ktUa[1] * p.uaRtY + chaBuf.ktUa[2] * p.uaRtZ
			val aRtY = chaBuf.ktUa[3] * p.uaRtX + chaBuf.ktUa[4] * p.uaRtY + chaBuf.ktUa[5] * p.uaRtZ
			val aRtZ = chaBuf.ktUa[6] * p.uaRtX + chaBuf.ktUa[7] * p.uaRtY + chaBuf.ktUa[8] * p.uaRtZ
			val aElShX = aShX - p.lUa * (ca * aRtX + sa * aRtZ)
			val aElShY = aShY - p.lUa * aRtY
			val aElShZ = aShZ - p.lUa * (-sa * aRtX + ca * aRtZ)
			val aElCtrlX = if (ctx.useVarproGrip) {
				chaBuf.aCtrlX + chaBuf.kCtrl[0] * p.gx + chaBuf.kCtrl[1] * p.gy + chaBuf.kCtrl[2] * p.gz
			} else {
				chaBuf.aCtrlX
			}
			val aElCtrlY = if (ctx.useVarproGrip) {
				chaBuf.aCtrlY + chaBuf.kCtrl[3] * p.gx + chaBuf.kCtrl[4] * p.gy + chaBuf.kCtrl[5] * p.gz
			} else {
				chaBuf.aCtrlY
			}
			val aElCtrlZ = if (ctx.useVarproGrip) {
				chaBuf.aCtrlZ + chaBuf.kCtrl[6] * p.gx + chaBuf.kCtrl[7] * p.gy + chaBuf.kCtrl[8] * p.gz
			} else {
				chaBuf.aCtrlZ
			}
			out8[4] = (aElShX - aElCtrlX) / SIG_CHA_MPS2
			out8[5] = (aElShY - aElCtrlY) / SIG_CHA_MPS2
			out8[6] = (aElShZ - aElCtrlZ) / SIG_CHA_MPS2
		} else {
			out8[4] = 0.0
			out8[5] = 0.0
			out8[6] = 0.0
		}

		// 4. Laidig (2022) 2-DOF elbow carry-axis angular velocity residual
		if (ctx.useLaidigCarry && ctx.okOmegaG[k]) {
			val wx = ctx.wUaX[k].toDouble()
			val wy = ctx.wUaY[k].toDouble()
			val wz = ctx.wUaZ[k].toDouble()
			val dwx = (ca * wx + sa * wz) - ctx.wCtrlX[k]
			val dwy = wy - ctx.wCtrlY[k]
			val dwz = (-sa * wx + ca * wz) - ctx.wCtrlZ[k]
			out8[7] = evalArmCarryRawFrame(
				ctx, k, uUaX, uUaY, uUaZ, dwx, dwy, dwz, p.gx, p.gy, p.gz, fhx, fhy, fhz,
			)
		} else {
			out8[7] = 0.0
		}
	}

	private fun evalArmCarryRawFrame(
		ctx: ArmCtx,
		k: Int,
		uUaX: Double,
		uUaY: Double,
		uUaZ: Double,
		dwx: Double,
		dwy: Double,
		dwz: Double,
		gx: Double,
		gy: Double,
		gz: Double,
		fhx: Double,
		fhy: Double,
		fhz: Double,
	): Double {
		if (!ctx.okOmegaG[k]) return 0.0
		val gNorm = sqrt(gx * gx + gy * gy + gz * gz)
		val uFaX: Double
		val uFaY: Double
		val uFaZ: Double
		if (gNorm > 0.15) {
			val inv = -1.0 / gNorm
			val ux = gx * inv
			val uy = gy * inv
			val uz = gz * inv
			uFaX = ctx.rCtrl[0][k] * ux + ctx.rCtrl[1][k] * uy + ctx.rCtrl[2][k] * uz
			uFaY = ctx.rCtrl[3][k] * ux + ctx.rCtrl[4][k] * uy + ctx.rCtrl[5][k] * uz
			uFaZ = ctx.rCtrl[6][k] * ux + ctx.rCtrl[7][k] * uy + ctx.rCtrl[8][k] * uz
		} else {
			uFaX = fhx
			uFaY = fhy
			uFaZ = fhz
		}
		val jbx = uUaY * uFaZ - uUaZ * uFaY
		val jby = uUaZ * uFaX - uUaX * uFaZ
		val jbz = uUaX * uFaY - uUaY * uFaX
		val jbn = sqrt(jbx * jbx + jby * jby + jbz * jbz)
		if (jbn <= 0.18) return 0.0
		val jux = jbx / jbn
		val juy = jby / jbn
		val juz = jbz / jbn
		val jcx = juy * uFaZ - juz * uFaY
		val jcy = juz * uFaX - jux * uFaZ
		val jcz = jux * uFaY - juy * uFaX
		val jcn = max(sqrt(jcx * jcx + jcy * jcy + jcz * jcz), 1e-9)
		val dot = (dwx * jcx + dwy * jcy + dwz * jcz) / jcn
		return dot * ctx.invSigCarryG[k]
	}

	private fun evalArmPriors(ctx: ArmCtx, x: DoubleArray, outPriors: DoubleArray): Int {
		var idx = 0
		val dyLocked = ctx.mountTwistSource == "hinge_m2" || ctx.mountTwistSource == "calm_hang_fallback"
		outPriors[idx++] = if (dyLocked) 0.0 else IkMath.wrapRad(x[ctx.idxDy]) / 0.35
		outPriors[idx++] = x[ctx.idxDx] / SIG_DX_RAD
		outPriors[idx++] = x[ctx.idxDz] / SIG_DZ_RAD
		val luaObs = if (!ctx.lockBones) ctx.shoulderEvidence?.lUaBySide(ctx.side) else null
		val hasLuaImu = luaObs != null && luaObs.lUaM.isFinite() && luaObs.lUaStdM.isFinite() && luaObs.lUaStdM > 0.0
		if (!ctx.lockBones) {
			outPriors[idx++] = if (hasLuaImu) 0.0 else (x[ctx.idxLUa] - ctx.ancLUa) / 0.045
			outPriors[idx++] = 0.0 // d_sh eye-height prior removed (x0 init only)
			outPriors[idx++] = 0.0 // k_sta unlocked in [0.65, 1.15] with zero soft 0.955 prior
		}
		if (ctx.idxGStart >= 0) {
			val gx = x[ctx.idxGStart]
			val gy = x[ctx.idxGStart + 1]
			val gz = x[ctx.idxGStart + 2]
			val gn = sqrt(gx * gx + gy * gy + gz * gz)
			outPriors[idx++] = when {
				gn < G_NORM_MIN_M -> (G_NORM_MIN_M - gn) / 0.015
				gn > G_NORM_MAX_M -> (gn - G_NORM_MAX_M) / 0.015
				else -> 0.0
			}
		}
		// Per-arm 1.5 Hz UA <-> CTRL inertial elbow grip & yaw, l_ua, and S-curve MAP priors (FTS only).
		val ev = ctx.shoulderEvidence
		if (ev != null && !ctx.lockBones) {
			val obs = ev.bySide(ctx.side)
			if (obs != null) {
				if (ctx.idxGStart >= 0 && obs.gripStd > 0.0) {
					val invGs = 1.0 / obs.gripStd
					outPriors[idx++] = (x[ctx.idxGStart] - obs.grip[0]) * invGs
					outPriors[idx++] = (x[ctx.idxGStart + 1] - obs.grip[1]) * invGs
					outPriors[idx++] = (x[ctx.idxGStart + 2] - obs.grip[2]) * invGs
				}
				if (obs.yawStd > 0.0) {
					outPriors[idx++] = IkMath.wrapRad(x[ctx.idxPhi] - obs.phiRad) / obs.yawStd
				}
			}
			if (hasLuaImu) {
				val corrScale = sqrt(max(EFF_CORR_TIME_S / max(ctx.dtS, 1e-4), 1.0))
				val sigLua = max(luaObs!!.lUaStdM / corrScale, 0.002)
				outPriors[idx++] = (x[ctx.idxLUa] - luaObs.lUaM) / sigLua
			}
			val scGls = ctx.scurveImuGls
			if (scGls != null && ctx.idxScStart >= 0) {
				val k = scGls.activeIdx.size
				for (r in 0 until k) {
					var s = 0.0
					for (c in 0 until k) {
						val cv = x[ctx.idxScStart + scGls.activeIdx[c]] - scGls.cHat[c]
						s += scGls.lScHalf[r * k + c] * cv
					}
					outPriors[idx++] = s
				}
			}
		}
		// Drift priors (FIX-2 exact 1-sigma Brownian + 3.0x low-info curvature damping)
		val nFk = ctx.nFreeK
		val nKnots = ctx.knotT.size
		if (ctx.effDriftMode == "linear" && nFk == 1) {
			val sigRateRps = max((ctx.ratePriorDpm / 60.0) * DEG_TO_RAD, 1e-9)
			outPriors[idx++] = x[ctx.idxDriftStart] / sigRateRps
		} else if (ctx.effDriftMode == "spline_t0" && nFk > 0 && nKnots >= 2) {
			val fullC = DoubleArray(nKnots)
			for (c in 0 until nFk) fullC[ctx.freeCols[c]] = x[ctx.idxDriftStart + c]
			val totDt = max(ctx.knotT[nKnots - 1] - ctx.knotT[0], 1.0)
			val sigRateRps = max((ctx.ratePriorDpm / 60.0) * DEG_TO_RAD, 1e-9)
			val sigQbiRps = max(0.25 * sigRateRps, 0.005 * DEG_TO_RAD)
			val nSeg = nKnots - 1
			val dtSeg = DoubleArray(nSeg)
			val rates = DoubleArray(nSeg)
			for (s in 0 until nSeg) {
				val ds = max(ctx.knotT[s + 1] - ctx.knotT[s], 1e-6)
				dtSeg[s] = ds
				rates[s] = (fullC[s + 1] - fullC[s]) / ds
				val sigSeg = sigRateRps * sqrt(totDt / ds)
				outPriors[idx++] = rates[s] / sigSeg
			}
			if (nKnots >= 3) {
				val hasLow = ctx.segLowInfo.size == nSeg
				for (s in 0 until nKnots - 2) {
					val midDt = max(0.5 * (dtSeg[s] + dtSeg[s + 1]), 1.0)
					val sigQbi = sigQbiRps * sqrt(midDt / QBI_DT_REF_S)
					val mult = if (hasLow && (ctx.segLowInfo[s] || ctx.segLowInfo[s + 1])) LOW_INFO_CURV_DAMP else 1.0
					outPriors[idx++] = ((rates[s + 1] - rates[s]) / sigQbi) * mult
				}
			}
		}
		return idx
	}

	private fun evalDriftAtFrame(ctx: ArmCtx, x: DoubleArray, k: Int): Double {
		val nFk = ctx.nFreeK
		if (nFk == 0) return 0.0
		if (ctx.effDriftMode == "linear") {
			return x[ctx.idxDriftStart] * (ctx.tG[k] - ctx.t0S)
		}
		val kt = ctx.knotT
		val nKnots = kt.size
		val t = ctx.tG[k]
		val seg = findSegmentRight(kt, t, nKnots - 1)
		val dt = max(kt[seg + 1] - kt[seg], 1e-9)
		val u = ((t - kt[seg]) / dt).coerceIn(0.0, 1.0)
		val c0 = if (seg == ctx.fixedK) 0.0 else x[ctx.idxDriftStart + knotToFreeCol(seg, ctx.fixedK)]
		val c1 = if (seg + 1 == ctx.fixedK) 0.0 else x[ctx.idxDriftStart + knotToFreeCol(seg + 1, ctx.fixedK)]
		var refVal = 0.0
		for (c in 0 until nFk) {
			val br = ctx.bRefDrift[c]
			if (br != 0.0) refVal += br * x[ctx.idxDriftStart + c]
		}
		return (c0 * (1.0 - u) + c1 * u) - refVal
	}

	private fun fillDriftBasisRow(ctx: ArmCtx, t: Double, outB: DoubleArray) {
		val nFk = ctx.nFreeK
		if (nFk == 0) return
		if (ctx.effDriftMode == "linear") {
			outB[0] = t - ctx.t0S
			return
		}
		evalSplineBasisRowRaw(t, ctx.knotT, ctx.fixedK, outB)
		for (c in 0 until nFk) outB[c] -= ctx.bRefDrift[c]
	}

	private fun evalSplineBasisRowRaw(t: Double, knotT: DoubleArray, fixedK: Int, outB: DoubleArray) {
		outB.fill(0.0)
		val nKnots = knotT.size
		if (nKnots <= 1 || outB.isEmpty()) return
		val seg = findSegmentRight(knotT, t, nKnots - 1)
		val dt = max(knotT[seg + 1] - knotT[seg], 1e-9)
		val u = ((t - knotT[seg]) / dt).coerceIn(0.0, 1.0)
		if (seg != fixedK) outB[knotToFreeCol(seg, fixedK)] = 1.0 - u
		if (seg + 1 != fixedK) outB[knotToFreeCol(seg + 1, fixedK)] = u
	}

	private fun knotToFreeCol(knotIdx: Int, fixedK: Int): Int = if (knotIdx < fixedK) knotIdx else knotIdx - 1

	private fun findSegmentRight(knotT: DoubleArray, t: Double, nSeg: Int): Int {
		var lo = 0
		var hi = knotT.size
		while (lo < hi) {
			val mid = (lo + hi) ushr 1
			if (knotT[mid] <= t) lo = mid + 1 else hi = mid
		}
		return (lo - 1).coerceIn(0, nSeg - 1)
	}

	// -----------------------------------------------------------------------
	// Streaming cost & normal equations (ZERO O(N*P) Jacobian allocation!)
	// -----------------------------------------------------------------------
	private fun irlsWeight(r: Double, loss: Int, fScale: Double): Double {
		val z = (r / fScale) * (r / fScale)
		return when (loss) {
			LOSS_SOFT_L1 -> 1.0 / sqrt(1.0 + z)
			LOSS_CAUCHY -> 1.0 / (1.0 + z)
			else -> 1.0
		}
	}

	private fun irlsRowCost(r: Double, loss: Int, fScale: Double): Double {
		val f2 = fScale * fScale
		val z = (r * r) / f2
		return when (loss) {
			LOSS_SOFT_L1 -> f2 * (sqrt(1.0 + z) - 1.0)
			LOSS_CAUCHY -> 0.5 * f2 * ln1p(z)
			else -> 0.5 * r * r
		}
	}

	private fun evalArmTotalCost(ctx: ArmCtx, x: DoubleArray, loss: Int, fScale: Double): Double {
		val p = ArmFrameParams()
		fillFrameParams(ctx, x, p)
		val r8Buf = DoubleArray(8)
		val scratch = DoubleArray(18)
		val chaBuf = ChaFrameBuf()
		var cost = 0.0
		for (k in 0 until ctx.mG) {
			val dpsi = evalDriftAtFrame(ctx, x, k)
			evalArmFrameResiduals(ctx, k, p, dpsi, r8Buf, scratch, chaBuf)
			for (row in 0 until 8) {
				val v = r8Buf[row]
				if (v != 0.0) cost += irlsRowCost(v, loss, fScale)
			}
		}
		val prBuf = DoubleArray(64)
		val nPr = evalArmPriors(ctx, x, prBuf)
		for (i in 0 until nPr) cost += 0.5 * prBuf[i] * prBuf[i]
		return cost
	}

	private fun evalChaBlockCost(ctx: ArmCtx, x: DoubleArray, loss: Int, fScale: Double): Double {
		if (ctx.nCleanCha <= 0) return 0.0
		val p = ArmFrameParams()
		fillFrameParams(ctx, x, p)
		val r8Buf = DoubleArray(8)
		val scratch = DoubleArray(18)
		val chaBuf = ChaFrameBuf()
		var cost = 0.0
		for (k in 0 until ctx.mG) {
			if (!ctx.okChaG[k]) continue
			val dpsi = evalDriftAtFrame(ctx, x, k)
			evalArmFrameResiduals(ctx, k, p, dpsi, r8Buf, scratch, chaBuf)
			cost += irlsRowCost(r8Buf[4], loss, fScale)
			cost += irlsRowCost(r8Buf[5], loss, fScale)
			cost += irlsRowCost(r8Buf[6], loss, fScale)
		}
		return cost
	}

	/**
	 * Streaming accumulation of `H = J^T W J` and `g = J^T W r` over all frames and priors.
	 * Uses exact closed-form analytical Jacobians for pose, bones, STA, grip `g`, and drift
	 * columns with at most one `cos/sin(ang)` and one `acos(ct)` per frame. Zero `O(N*P)` arrays!
	 */
	private fun accumulateArmNormalEqs(
		ctx: ArmCtx,
		x: DoubleArray,
		loss: Int,
		fScale: Double,
		includePriors: Boolean,
		channelWeights: DoubleArray?, // null -> IRLS; length 4 -> [pos, plane, cha, carry] fixed weights
		chaOnly: Boolean,
		outH: DoubleArray,
		outG: DoubleArray,
	) {
		val nP = ctx.nParams
		outH.fill(0.0, 0, nP * nP)
		outG.fill(0.0, 0, nP)

		val p0 = ArmFrameParams()
		fillFrameParams(ctx, x, p0)
		val rrD = ArmRRightDerivs()
		fillRRightDerivs(ctx, p0, rrD)

		val w = createAnalyticWork(ctx)
		val nBaseAct = fillBaseActiveCols(ctx, w)
		val dStart = ctx.idxDriftStart
		val rLo = if (chaOnly) 4 else 0
		val rHi = if (chaOnly) 7 else 8

		for (k in 0 until ctx.mG) {
			if (chaOnly && !ctx.okChaG[k]) continue
			val dpsi = evalDriftAtFrame(ctx, x, k)
			w.jFrame.fill(0.0)
			if (chaOnly) {
				evalArmFrameChaOnlyResAndJac(ctx, k, p0, rrD, dpsi, w)
			} else {
				evalArmFrameResAndJac(ctx, k, p0, rrD, dpsi, w)
			}

			var nAct = nBaseAct
			if (w.anyDrift) {
				fillDriftBasisRow(ctx, ctx.tG[k], w.bRow)
				for (c in 0 until ctx.nFreeK) {
					val col = dStart + c
					if ((ctx.ub[col] - ctx.lb[col]) <= 1e-12) continue
					val bc = -w.bRow[c]
					if (abs(bc) <= 1e-15) continue
					for (row in rLo until rHi) {
						w.jFrame[row * nP + col] = w.dAng[row] * bc
					}
					w.actCols[nAct++] = col
				}
			}

			if (chaOnly) {
				for (row in 4 until 7) w.wRow[row] = irlsWeight(w.r0[row], loss, fScale)
			} else if (channelWeights != null) {
				w.wRow[0] = channelWeights[0]
				w.wRow[1] = channelWeights[0]
				w.wRow[2] = channelWeights[0]
				w.wRow[3] = channelWeights[1]
				w.wRow[4] = channelWeights[2]
				w.wRow[5] = channelWeights[2]
				w.wRow[6] = channelWeights[2]
				w.wRow[7] = channelWeights[3]
			} else {
				for (row in 0 until 8) w.wRow[row] = irlsWeight(w.r0[row], loss, fScale)
			}

			for (row in rLo until rHi) {
				val wr = w.wRow[row]
				if (wr <= 0.0) continue
				val rOff = row * nP
				val wrRes = wr * w.r0[row]
				for (ai in 0 until nAct) {
					val ci = w.actCols[ai]
					val ji = w.jFrame[rOff + ci]
					if (ji == 0.0) continue
					outG[ci] += ji * wrRes
					val wji = wr * ji
					val hRowOff = ci * nP
					for (aj in ai until nAct) {
						val cj = w.actCols[aj]
						val jj = w.jFrame[rOff + cj]
						if (jj != 0.0) outH[hRowOff + cj] += wji * jj
					}
				}
			}
		}

		// Symmetrize H from upper triangle before adding prior rows
		for (i in 0 until nP) {
			for (j in i + 1 until nP) {
				val v = outH[i * nP + j]
				outH[j * nP + i] = v
			}
		}

		if (includePriors && !chaOnly) {
			accumulatePriorNormalEqs(ctx, x, outH, outG)
		}
	}

	private fun isActiveCol(ctx: ArmCtx, col: Int): Boolean = col >= 0 && (ctx.ub[col] - ctx.lb[col]) > 1e-12

	private fun createAnalyticWork(ctx: ArmCtx): ArmFrameAnalyticWork {
		val gs = ctx.idxGStart
		var anyD = false
		for (col in ctx.idxDriftStart until ctx.idxDriftEnd) {
			if ((ctx.ub[col] - ctx.lb[col]) > 1e-12) {
				anyD = true
				break
			}
		}
		return ArmFrameAnalyticWork(
			nP = ctx.nParams,
			nFreeK = ctx.nFreeK,
			actPhi = isActiveCol(ctx, ctx.idxPhi),
			actDy = isActiveCol(ctx, ctx.idxDy),
			actDx = isActiveCol(ctx, ctx.idxDx),
			actDz = isActiveCol(ctx, ctx.idxDz),
			actLUa = isActiveCol(ctx, ctx.idxLUa),
			actWSh = isActiveCol(ctx, ctx.idxWSh),
			actDSh = isActiveCol(ctx, ctx.idxDSh),
			actKSta = isActiveCol(ctx, ctx.idxKSta),
			actSZ = isActiveCol(ctx, ctx.idxSZ),
			actSc0 = ctx.idxScStart >= 0 && isActiveCol(ctx, ctx.idxScStart),
			actSc1 = ctx.idxScStart >= 0 && isActiveCol(ctx, ctx.idxScStart + 1),
			actSc2 = ctx.idxScStart >= 0 && isActiveCol(ctx, ctx.idxScStart + 2),
			actSc3 = ctx.idxScStart >= 0 && isActiveCol(ctx, ctx.idxScStart + 3),
			actG0 = gs >= 0 && isActiveCol(ctx, gs),
			actG1 = gs >= 0 && isActiveCol(ctx, gs + 1),
			actG2 = gs >= 0 && isActiveCol(ctx, gs + 2),
			anyDrift = anyD,
		)
	}

	private fun fillBaseActiveCols(ctx: ArmCtx, w: ArmFrameAnalyticWork): Int {
		var n = 0
		if (w.actPhi) w.actCols[n++] = ctx.idxPhi
		if (w.actDy) w.actCols[n++] = ctx.idxDy
		if (w.actDx) w.actCols[n++] = ctx.idxDx
		if (w.actDz) w.actCols[n++] = ctx.idxDz
		if (w.actLUa) w.actCols[n++] = ctx.idxLUa
		if (w.actWSh) w.actCols[n++] = ctx.idxWSh
		if (w.actDSh) w.actCols[n++] = ctx.idxDSh
		if (w.actKSta) w.actCols[n++] = ctx.idxKSta
		if (w.actSZ) w.actCols[n++] = ctx.idxSZ
		if (w.actSc0) w.actCols[n++] = ctx.idxScStart
		if (w.actSc1) w.actCols[n++] = ctx.idxScStart + 1
		if (w.actSc2) w.actCols[n++] = ctx.idxScStart + 2
		if (w.actSc3) w.actCols[n++] = ctx.idxScStart + 3
		if (w.actG0) w.actCols[n++] = ctx.idxGStart
		if (w.actG1) w.actCols[n++] = ctx.idxGStart + 1
		if (w.actG2) w.actCols[n++] = ctx.idxGStart + 2
		return n
	}

	private fun fillRRightDerivs(ctx: ArmCtx, p: ArmFrameParams, out: ArmRRightDerivs) {
		val rr = p.rRight
		out.zRt[0] = rr[2]
		out.zRt[1] = rr[5]
		out.zRt[2] = rr[8]
		// d(rRight)/d(dy) = S_y @ rRight -> col1 = [rr[7], 0, -rr[1]], col2 = [rr[8], 0, -rr[2]]
		out.dUaRtDy[0] = rr[7]
		out.dUaRtDy[1] = 0.0
		out.dUaRtDy[2] = -rr[1]
		out.dZRtDy[0] = rr[8]
		out.dZRtDy[1] = 0.0
		out.dZRtDy[2] = -rr[2]

		val ry = DoubleArray(9)
		val eMat = DoubleArray(9)
		val dEdx = DoubleArray(9)
		val dEdz = DoubleArray(9)
		val dRrDx = DoubleArray(9)
		val dRrDz = DoubleArray(9)
		IkMath.rotYMat3(ctx.psi0 + p.dy - p.phi, ry, 0)
		so3ExpDxzWithDerivs(p.dx, p.dz, eMat, dEdx, dEdz)
		IkMath.mat3Mul(ry, 0, dEdx, 0, dRrDx, 0)
		IkMath.mat3Mul(ry, 0, dEdz, 0, dRrDz, 0)
		out.dUaRtDx[0] = dRrDx[1]
		out.dUaRtDx[1] = dRrDx[4]
		out.dUaRtDx[2] = dRrDx[7]
		out.dZRtDx[0] = dRrDx[2]
		out.dZRtDx[1] = dRrDx[5]
		out.dZRtDx[2] = dRrDx[8]
		out.dUaRtDz[0] = dRrDz[1]
		out.dUaRtDz[1] = dRrDz[4]
		out.dUaRtDz[2] = dRrDz[7]
		out.dZRtDz[0] = dRrDz[2]
		out.dZRtDz[1] = dRrDz[5]
		out.dZRtDz[2] = dRrDz[8]
	}

	private fun evalArmFrameChaOnlyResAndJac(
		ctx: ArmCtx,
		k: Int,
		p: ArmFrameParams,
		rrD: ArmRRightDerivs,
		dpsi: Double,
		w: ArmFrameAnalyticWork,
	) {
		val ang = p.phi - dpsi
		w.ca = cos(ang)
		w.sa = sin(ang)
		w.r0[0] = 0.0
		w.r0[1] = 0.0
		w.r0[2] = 0.0
		w.r0[3] = 0.0
		w.r0[7] = 0.0
		w.dAng[0] = 0.0
		w.dAng[1] = 0.0
		w.dAng[2] = 0.0
		w.dAng[3] = 0.0
		w.dAng[7] = 0.0
		fillArmChaResAndJac(ctx, k, p, rrD, w)
	}

	private fun evalArmFrameResAndJac(
		ctx: ArmCtx,
		k: Int,
		p: ArmFrameParams,
		rrD: ArmRRightDerivs,
		dpsi: Double,
		w: ArmFrameAnalyticWork,
	) {
		val ang = p.phi - dpsi
		val ca = cos(ang)
		val sa = sin(ang)
		w.ca = ca
		w.sa = sa
		fillArmUUaAndDerivs(ctx, k, p, rrD, w)

		val nP = ctx.nParams
		val uUaX = w.uUa[0]
		val uUaY = w.uUa[1]
		val uUaZ = w.uUa[2]
		val scDelta = doubleArrayOf(0.0, 0.0, 0.0)
		evalScurveDeltaAt(ctx, k, uUaX, uUaY, uUaZ, p.cUpAbd, p.cInAbd, p.cBkAbd, p.cUpFlx, scDelta)
		val t = ctx.idxG[k]
		val pShX = ctx.fk.pNeckX[t] + p.shVecX * ctx.fk.rCh[0][t] + p.shVecY * ctx.fk.uChYX[t] + p.shVecZ * ctx.fk.uChZX[t]
		val pShY = ctx.fk.pNeckY[t] + p.shVecX * ctx.fk.rCh[3][t] + p.shVecY * ctx.fk.uChYY[t] + p.shVecZ * ctx.fk.uChZY[t]
		val pShZ = ctx.fk.pNeckZ[t] + p.shVecX * ctx.fk.rCh[6][t] + p.shVecY * ctx.fk.uChYZ[t] + p.shVecZ * ctx.fk.uChZZ[t]
		val pElX = pShX + scDelta[0] - p.lUa * uUaX
		val pElY = pShY + scDelta[1] - p.lUa * uUaY
		val pElZ = pShZ + scDelta[2] - p.lUa * uUaZ
		val fx = ctx.pCtrlX[k] - pElX
		val fy = ctx.pCtrlY[k] - pElY
		val fz = ctx.pCtrlZ[k] - pElZ
		val fNormRaw = sqrt(fx * fx + fy * fy + fz * fz)
		val fn = max(fNormRaw, 1e-9)
		val invFn = 1.0 / fn
		val fhx = fx * invFn
		val fhy = fy * invFn
		val fhz = fz * invFn
		w.fNormRaw = fNormRaw
		w.invFn = invFn
		w.fh[0] = fhx
		w.fh[1] = fhy
		w.fh[2] = fhz

		fillArmPosAndPlaneResAndJac(ctx, k, p, rrD, pElX, pElY, pElZ, w)

		if (ctx.nCleanCha > 0 && ctx.okChaG[k]) {
			fillArmChaResAndJac(ctx, k, p, rrD, w)
		} else {
			w.r0[4] = 0.0
			w.r0[5] = 0.0
			w.r0[6] = 0.0
			w.dAng[4] = 0.0
			w.dAng[5] = 0.0
			w.dAng[6] = 0.0
		}

		if (ctx.useLaidigCarry && ctx.okOmegaG[k]) {
			fillArmCarryResAndJac(ctx, k, p, w)
		} else {
			w.r0[7] = 0.0
			w.dAng[7] = 0.0
		}
		if (nP < 0) w.r0[0] = 0.0 // unreachable; keeps linter quiet
	}

	private fun fillArmUUaAndDerivs(
		ctx: ArmCtx,
		k: Int,
		p: ArmFrameParams,
		rrD: ArmRRightDerivs,
		w: ArmFrameAnalyticWork,
	) {
		val ca = w.ca
		val sa = w.sa
		val r0 = ctx.rtUa[0][k].toDouble()
		val r1 = ctx.rtUa[1][k].toDouble()
		val r2 = ctx.rtUa[2][k].toDouble()
		val r3 = ctx.rtUa[3][k].toDouble()
		val r4 = ctx.rtUa[4][k].toDouble()
		val r5 = ctx.rtUa[5][k].toDouble()
		val r6 = ctx.rtUa[6][k].toDouble()
		val r7 = ctx.rtUa[7][k].toDouble()
		val r8 = ctx.rtUa[8][k].toDouble()
		val a = w.aMat
		a[0] = ca * r0 + sa * r6
		a[1] = ca * r1 + sa * r7
		a[2] = ca * r2 + sa * r8
		a[3] = r3
		a[4] = r4
		a[5] = r5
		a[6] = -sa * r0 + ca * r6
		a[7] = -sa * r1 + ca * r7
		a[8] = -sa * r2 + ca * r8

		val ux = a[0] * p.uaRtX + a[1] * p.uaRtY + a[2] * p.uaRtZ
		val uy = a[3] * p.uaRtX + a[4] * p.uaRtY + a[5] * p.uaRtZ
		val uz = a[6] * p.uaRtX + a[7] * p.uaRtY + a[8] * p.uaRtZ
		w.zUa[0] = a[0] * rrD.zRt[0] + a[1] * rrD.zRt[1] + a[2] * rrD.zRt[2]
		w.zUa[1] = a[3] * rrD.zRt[0] + a[4] * rrD.zRt[1] + a[5] * rrD.zRt[2]
		w.zUa[2] = a[6] * rrD.zRt[0] + a[7] * rrD.zRt[1] + a[8] * rrD.zRt[2]

		val d = w.duUa
		// Temporarily place raw d(u)/d(pose) in slots 0..4: [0]=ang, [1]=phi, [2]=dy, [3]=dx, [4]=dz
		if (w.needAng) {
			d[0] = uz
			d[1] = 0.0
			d[2] = -ux
		}
		if (w.needDy) {
			d[6] = a[0] * rrD.dUaRtDy[0] + a[1] * rrD.dUaRtDy[1] + a[2] * rrD.dUaRtDy[2]
			d[7] = a[3] * rrD.dUaRtDy[0] + a[4] * rrD.dUaRtDy[1] + a[5] * rrD.dUaRtDy[2]
			d[8] = a[6] * rrD.dUaRtDy[0] + a[7] * rrD.dUaRtDy[1] + a[8] * rrD.dUaRtDy[2]
		}
		if (w.actPhi) {
			d[3] = d[0] - d[6]
			d[4] = d[1] - d[7]
			d[5] = d[2] - d[8]
		}
		if (w.actDx) {
			d[9] = a[0] * rrD.dUaRtDx[0] + a[1] * rrD.dUaRtDx[1] + a[2] * rrD.dUaRtDx[2]
			d[10] = a[3] * rrD.dUaRtDx[0] + a[4] * rrD.dUaRtDx[1] + a[5] * rrD.dUaRtDx[2]
			d[11] = a[6] * rrD.dUaRtDx[0] + a[7] * rrD.dUaRtDx[1] + a[8] * rrD.dUaRtDx[2]
		}
		if (w.actDz) {
			d[12] = a[0] * rrD.dUaRtDz[0] + a[1] * rrD.dUaRtDz[1] + a[2] * rrD.dUaRtDz[2]
			d[13] = a[3] * rrD.dUaRtDz[0] + a[4] * rrD.dUaRtDz[1] + a[5] * rrD.dUaRtDz[2]
			d[14] = a[6] * rrD.dUaRtDz[0] + a[7] * rrD.dUaRtDz[1] + a[8] * rrD.dUaRtDz[2]
		}

		if (abs(p.kSta - 1.0) <= 1e-6) {
			w.uUa[0] = ux
			w.uUa[1] = uy
			w.uUa[2] = uz
			if (w.actKSta) {
				val t = ctx.idxG[k]
				val cyX = ctx.fk.uChYX[t].toDouble()
				val cyY = ctx.fk.uChYY[t].toDouble()
				val cyZ = ctx.fk.uChYZ[t].toDouble()
				val ct = (ux * cyX + uy * cyY + uz * cyZ).coerceIn(-1.0, 1.0)
				val px = ux - ct * cyX
				val py = uy - ct * cyY
				val pz = uz - ct * cyZ
				val pn = sqrt(px * px + py * py + pz * pz)
				if (pn > 1e-9) {
					val th = acos(ct)
					if (th < 3.08) {
						val invPn = 1.0 / pn
						val sTh = sin(th)
						val cTh = cos(th)
						d[15] = -th * (-sTh * cyX + cTh * px * invPn)
						d[16] = -th * (-sTh * cyY + cTh * py * invPn)
						d[17] = -th * (-sTh * cyZ + cTh * pz * invPn)
					} else {
						d[15] = 0.0
						d[16] = 0.0
						d[17] = 0.0
					}
				} else {
					d[15] = 0.0
					d[16] = 0.0
					d[17] = 0.0
				}
			}
			return
		}

		val t = ctx.idxG[k]
		val cyX = ctx.fk.uChYX[t].toDouble()
		val cyY = ctx.fk.uChYY[t].toDouble()
		val cyZ = ctx.fk.uChYZ[t].toDouble()
		val ct = (ux * cyX + uy * cyY + uz * cyZ).coerceIn(-1.0, 1.0)
		val px = ux - ct * cyX
		val py = uy - ct * cyY
		val pz = uz - ct * cyZ
		val pn = sqrt(px * px + py * py + pz * pz)
		if (pn <= 1e-9) {
			w.uUa[0] = ux
			w.uUa[1] = uy
			w.uUa[2] = uz
			d[15] = 0.0
			d[16] = 0.0
			d[17] = 0.0
			return
		}

		val kEff = max(p.kSta, 1e-3)
		val thRaw = acos(ct) / kEff
		val clampedTh = thRaw >= 3.08
		val thE = if (clampedTh) 3.08 else thRaw
		val ce = cos(thE)
		val sinThE = sin(thE)
		val invPn = 1.0 / pn
		val phx = px * invPn
		val phy = py * invPn
		val phz = pz * invPn
		val se = sinThE * invPn
		w.uUa[0] = ce * cyX + se * px
		w.uUa[1] = ce * cyY + se * py
		w.uUa[2] = ce * cyZ + se * pz

		val teX = -sinThE * cyX + ce * phx
		val teY = -sinThE * cyY + ce * phy
		val teZ = -sinThE * cyZ + ce * phz
		val sDen2 = 1.0 - ct * ct
		val dThDCt = if (!clampedTh && sDen2 > 1e-18) -1.0 / (sqrt(sDen2) * kEff) else 0.0

		if (w.needAng) pushStaInPlace(d, 0, cyX, cyY, cyZ, phx, phy, phz, teX, teY, teZ, dThDCt, se)
		if (w.actPhi) pushStaInPlace(d, 3, cyX, cyY, cyZ, phx, phy, phz, teX, teY, teZ, dThDCt, se)
		if (w.actDy) pushStaInPlace(d, 6, cyX, cyY, cyZ, phx, phy, phz, teX, teY, teZ, dThDCt, se)
		if (w.actDx) pushStaInPlace(d, 9, cyX, cyY, cyZ, phx, phy, phz, teX, teY, teZ, dThDCt, se)
		if (w.actDz) pushStaInPlace(d, 12, cyX, cyY, cyZ, phx, phy, phz, teX, teY, teZ, dThDCt, se)
		if (w.actKSta) {
			val dThDK = if (!clampedTh) -thE / kEff else 0.0
			d[15] = dThDK * teX
			d[16] = dThDK * teY
			d[17] = dThDK * teZ
		}
	}

	private fun pushStaInPlace(
		arr: DoubleArray,
		off: Int,
		cyX: Double,
		cyY: Double,
		cyZ: Double,
		phx: Double,
		phy: Double,
		phz: Double,
		teX: Double,
		teY: Double,
		teZ: Double,
		dThDCt: Double,
		sinThEOverPn: Double,
	) {
		val dux = arr[off]
		val duy = arr[off + 1]
		val duz = arr[off + 2]
		val dct = dux * cyX + duy * cyY + duz * cyZ
		val dpx = dux - dct * cyX
		val dpy = duy - dct * cyY
		val dpz = duz - dct * cyZ
		val dpDot = dpx * phx + dpy * phy + dpz * phz
		val dTh = dThDCt * dct
		arr[off] = dTh * teX + sinThEOverPn * (dpx - dpDot * phx)
		arr[off + 1] = dTh * teY + sinThEOverPn * (dpy - dpDot * phy)
		arr[off + 2] = dTh * teZ + sinThEOverPn * (dpz - dpDot * phz)
	}

	private fun fillArmPosAndPlaneResAndJac(
		ctx: ArmCtx,
		k: Int,
		p: ArmFrameParams,
		rrD: ArmRRightDerivs,
		pElX: Double,
		pElY: Double,
		pElZ: Double,
		w: ArmFrameAnalyticWork,
	) {
		val nP = ctx.nParams
		val swPos = ctx.sqrtWG[k] * ctx.wElevG[k] * ctx.posScale
		val d = w.duUa
		val fhx = w.fh[0]
		val fhy = w.fh[1]
		val fhz = w.fh[2]
		val halfSign = 0.5 * ctx.sign
		val t = ctx.idxG[k]
		val rCh0 = ctx.fk.rCh[0][t].toDouble()
		val rCh3 = ctx.fk.rCh[3][t].toDouble()
		val rCh6 = ctx.fk.rCh[6][t].toDouble()
		val uChX = ctx.fk.uChYX[t].toDouble()
		val uChY = ctx.fk.uChYY[t].toDouble()
		val uChZ = ctx.fk.uChYZ[t].toDouble()
		val uChZX = ctx.fk.uChZX[t].toDouble()
		val uChZY = ctx.fk.uChZY[t].toDouble()
		val uChZZ = ctx.fk.uChZZ[t].toDouble()

		// 1. Primary 3D elbow closure or 1D fallback distance (Rows 0..2)
		if (ctx.useVarproGrip) {
			val scPos = swPos / SIG_EL_CLOSURE_M
			val pCtrlElX = ctx.pCtrlX[k] + ctx.rCtrl[0][k] * p.gx + ctx.rCtrl[1][k] * p.gy + ctx.rCtrl[2][k] * p.gz
			val pCtrlElY = ctx.pCtrlY[k] + ctx.rCtrl[3][k] * p.gx + ctx.rCtrl[4][k] * p.gy + ctx.rCtrl[5][k] * p.gz
			val pCtrlElZ = ctx.pCtrlZ[k] + ctx.rCtrl[6][k] * p.gx + ctx.rCtrl[7][k] * p.gy + ctx.rCtrl[8][k] * p.gz
			w.r0[0] = (pElX - pCtrlElX) * scPos
			w.r0[1] = (pElY - pCtrlElY) * scPos
			w.r0[2] = (pElZ - pCtrlElZ) * scPos
			val scLUa = -p.lUa * scPos
			if (w.needAng) {
				w.dAng[0] = scLUa * d[0]
				w.dAng[1] = scLUa * d[1]
				w.dAng[2] = scLUa * d[2]
			}
			if (w.actPhi) setVec3Col(w.jFrame, nP, 0, ctx.idxPhi, scLUa * d[3], scLUa * d[4], scLUa * d[5])
			if (w.actDy) setVec3Col(w.jFrame, nP, 0, ctx.idxDy, scLUa * d[6], scLUa * d[7], scLUa * d[8])
			if (w.actDx) setVec3Col(w.jFrame, nP, 0, ctx.idxDx, scLUa * d[9], scLUa * d[10], scLUa * d[11])
			if (w.actDz) setVec3Col(w.jFrame, nP, 0, ctx.idxDz, scLUa * d[12], scLUa * d[13], scLUa * d[14])
			if (w.actLUa) setVec3Col(w.jFrame, nP, 0, ctx.idxLUa, -scPos * w.uUa[0], -scPos * w.uUa[1], -scPos * w.uUa[2])
			if (w.actWSh) {
				val scW = halfSign * scPos
				setVec3Col(w.jFrame, nP, 0, ctx.idxWSh, scW * rCh0, scW * rCh3, scW * rCh6)
			}
			if (w.actDSh) setVec3Col(w.jFrame, nP, 0, ctx.idxDSh, -scPos * uChX, -scPos * uChY, -scPos * uChZ)
			if (w.actKSta) setVec3Col(w.jFrame, nP, 0, ctx.idxKSta, scLUa * d[15], scLUa * d[16], scLUa * d[17])
			if (w.actSZ) setVec3Col(w.jFrame, nP, 0, ctx.idxSZ, scPos * uChZX, scPos * uChZY, scPos * uChZZ)
			if (w.actSc0 || w.actSc1 || w.actSc2 || w.actSc3) {
				val b0 = DoubleArray(3)
				val b1 = DoubleArray(3)
				val b2 = DoubleArray(3)
				val b3 = DoubleArray(3)
				evalScurveBasisAt(ctx, k, w.uUa[0], w.uUa[1], w.uUa[2], b0, b1, b2, b3)
				val scS = ctx.idxScStart
				if (w.actSc0) setVec3Col(w.jFrame, nP, 0, scS, scPos * b0[0], scPos * b0[1], scPos * b0[2])
				if (w.actSc1) setVec3Col(w.jFrame, nP, 0, scS + 1, scPos * b1[0], scPos * b1[1], scPos * b1[2])
				if (w.actSc2) setVec3Col(w.jFrame, nP, 0, scS + 2, scPos * b2[0], scPos * b2[1], scPos * b2[2])
				if (w.actSc3) setVec3Col(w.jFrame, nP, 0, scS + 3, scPos * b3[0], scPos * b3[1], scPos * b3[2])
			}
			applyScurveDuJacPos3(ctx, k, p, w, scPos)
			if (w.anyG) {
				val gs = ctx.idxGStart
				val mSc = -scPos
				if (w.actG0) setVec3Col(w.jFrame, nP, 0, gs, ctx.rCtrl[0][k] * mSc, ctx.rCtrl[3][k] * mSc, ctx.rCtrl[6][k] * mSc)
				if (w.actG1) setVec3Col(w.jFrame, nP, 0, gs + 1, ctx.rCtrl[1][k] * mSc, ctx.rCtrl[4][k] * mSc, ctx.rCtrl[7][k] * mSc)
				if (w.actG2) setVec3Col(w.jFrame, nP, 0, gs + 2, ctx.rCtrl[2][k] * mSc, ctx.rCtrl[5][k] * mSc, ctx.rCtrl[8][k] * mSc)
			}
		} else {
			val scDist = swPos / SIG_DIST_FALLBACK_M
			val dEffCtrl = hypot(ctx.ancLLa + V2_FALLBACK_HAND_Z, V2_FALLBACK_HAND_Y)
			w.r0[0] = (w.fNormRaw - dEffCtrl) * scDist
			w.r0[1] = 0.0
			w.r0[2] = 0.0
			w.dAng[1] = 0.0
			w.dAng[2] = 0.0
			if (w.fNormRaw > 1e-12) {
				val scLUa = p.lUa * scDist
				if (w.needAng) w.dAng[0] = scLUa * (fhx * d[0] + fhy * d[1] + fhz * d[2])
				if (w.actPhi) w.jFrame[ctx.idxPhi] = scLUa * (fhx * d[3] + fhy * d[4] + fhz * d[5])
				if (w.actDy) w.jFrame[ctx.idxDy] = scLUa * (fhx * d[6] + fhy * d[7] + fhz * d[8])
				if (w.actDx) w.jFrame[ctx.idxDx] = scLUa * (fhx * d[9] + fhy * d[10] + fhz * d[11])
				if (w.actDz) w.jFrame[ctx.idxDz] = scLUa * (fhx * d[12] + fhy * d[13] + fhz * d[14])
				if (w.actLUa) w.jFrame[ctx.idxLUa] = scDist * (fhx * w.uUa[0] + fhy * w.uUa[1] + fhz * w.uUa[2])
				if (w.actWSh) w.jFrame[ctx.idxWSh] = -halfSign * scDist * (fhx * rCh0 + fhy * rCh3 + fhz * rCh6)
				if (w.actDSh) w.jFrame[ctx.idxDSh] = scDist * (fhx * uChX + fhy * uChY + fhz * uChZ)
				if (w.actKSta) w.jFrame[ctx.idxKSta] = scLUa * (fhx * d[15] + fhy * d[16] + fhz * d[17])
				if (w.actSZ) w.jFrame[ctx.idxSZ] = -scDist * (fhx * uChZX + fhy * uChZY + fhz * uChZZ)
				if (w.actSc0 || w.actSc1 || w.actSc2 || w.actSc3) {
					val b0 = DoubleArray(3)
					val b1 = DoubleArray(3)
					val b2 = DoubleArray(3)
					val b3 = DoubleArray(3)
					evalScurveBasisAt(ctx, k, w.uUa[0], w.uUa[1], w.uUa[2], b0, b1, b2, b3)
					val scS = ctx.idxScStart
					if (w.actSc0) w.jFrame[scS] = -scDist * (fhx * b0[0] + fhy * b0[1] + fhz * b0[2])
					if (w.actSc1) w.jFrame[scS + 1] = -scDist * (fhx * b1[0] + fhy * b1[1] + fhz * b1[2])
					if (w.actSc2) w.jFrame[scS + 2] = -scDist * (fhx * b2[0] + fhy * b2[1] + fhz * b2[2])
					if (w.actSc3) w.jFrame[scS + 3] = -scDist * (fhx * b3[0] + fhy * b3[1] + fhz * b3[2])
				}
				applyScurveDuJacDot(ctx, k, p, w, -scDist, fhx, fhy, fhz, 0)
			} else {
				w.dAng[0] = 0.0
			}
		}

		// 2. Balanced bent-elbow anti-hyperextension guard (Row 3)
		val wBend = ctx.wBendG[k]
		val zX = w.zUa[0]
		val zY = w.zUa[1]
		val zZ = w.zUa[2]
		val fwdDot = (-zX) * fhx + (-zY) * fhy + (-zZ) * fhz
		if (wBend <= 0.0 || fwdDot >= 0.0) {
			w.r0[3] = 0.0
			w.dAng[3] = 0.0
			return
		}
		val scFwd = wBend / SIG_FWD_BASE
		val zDotFh = -fwdDot
		w.r0[3] = zDotFh * scFwd

		val vfx: Double
		val vfy: Double
		val vfz: Double
		if (w.fNormRaw > 1e-9) {
			vfx = (zX - zDotFh * fhx) * w.invFn
			vfy = (zY - zDotFh * fhy) * w.invFn
			vfz = (zZ - zDotFh * fhz) * w.invFn
		} else {
			vfx = zX * w.invFn
			vfy = zY * w.invFn
			vfz = zZ * w.invFn
		}

		val a = w.aMat
		val dz = w.dzUa
		if (w.needAng) {
			dz[0] = zZ
			dz[1] = 0.0
			dz[2] = -zX
		}
		if (w.needDy) {
			dz[6] = a[0] * rrD.dZRtDy[0] + a[1] * rrD.dZRtDy[1] + a[2] * rrD.dZRtDy[2]
			dz[7] = a[3] * rrD.dZRtDy[0] + a[4] * rrD.dZRtDy[1] + a[5] * rrD.dZRtDy[2]
			dz[8] = a[6] * rrD.dZRtDy[0] + a[7] * rrD.dZRtDy[1] + a[8] * rrD.dZRtDy[2]
		}
		if (w.actPhi) {
			dz[3] = dz[0] - dz[6]
			dz[4] = dz[1] - dz[7]
			dz[5] = dz[2] - dz[8]
		}
		if (w.actDx) {
			dz[9] = a[0] * rrD.dZRtDx[0] + a[1] * rrD.dZRtDx[1] + a[2] * rrD.dZRtDx[2]
			dz[10] = a[3] * rrD.dZRtDx[0] + a[4] * rrD.dZRtDx[1] + a[5] * rrD.dZRtDx[2]
			dz[11] = a[6] * rrD.dZRtDx[0] + a[7] * rrD.dZRtDx[1] + a[8] * rrD.dZRtDx[2]
		}
		if (w.actDz) {
			dz[12] = a[0] * rrD.dZRtDz[0] + a[1] * rrD.dZRtDz[1] + a[2] * rrD.dZRtDz[2]
			dz[13] = a[3] * rrD.dZRtDz[0] + a[4] * rrD.dZRtDz[1] + a[5] * rrD.dZRtDz[2]
			dz[14] = a[6] * rrD.dZRtDz[0] + a[7] * rrD.dZRtDz[1] + a[8] * rrD.dZRtDz[2]
		}

		val r3Off = 3 * nP
		if (w.needAng) {
			w.dAng[3] = scFwd *
				(
					dz[0] * fhx + dz[1] * fhy + dz[2] * fhz + p.lUa * (vfx * d[0] + vfy * d[1] + vfz * d[2])
					)
		}
		if (w.actPhi) {
			w.jFrame[r3Off + ctx.idxPhi] = scFwd *
				(
					dz[3] * fhx + dz[4] * fhy + dz[5] * fhz + p.lUa * (vfx * d[3] + vfy * d[4] + vfz * d[5])
					)
		}
		if (w.actDy) {
			w.jFrame[r3Off + ctx.idxDy] = scFwd *
				(
					dz[6] * fhx + dz[7] * fhy + dz[8] * fhz + p.lUa * (vfx * d[6] + vfy * d[7] + vfz * d[8])
					)
		}
		if (w.actDx) {
			w.jFrame[r3Off + ctx.idxDx] = scFwd *
				(
					dz[9] * fhx + dz[10] * fhy + dz[11] * fhz + p.lUa * (vfx * d[9] + vfy * d[10] + vfz * d[11])
					)
		}
		if (w.actDz) {
			w.jFrame[r3Off + ctx.idxDz] = scFwd *
				(
					dz[12] * fhx + dz[13] * fhy + dz[14] * fhz + p.lUa * (vfx * d[12] + vfy * d[13] + vfz * d[14])
					)
		}
		if (w.actLUa) w.jFrame[r3Off + ctx.idxLUa] = scFwd * (vfx * w.uUa[0] + vfy * w.uUa[1] + vfz * w.uUa[2])
		if (w.actWSh) w.jFrame[r3Off + ctx.idxWSh] = -halfSign * scFwd * (vfx * rCh0 + vfy * rCh3 + vfz * rCh6)
		if (w.actDSh) w.jFrame[r3Off + ctx.idxDSh] = scFwd * (vfx * uChX + vfy * uChY + vfz * uChZ)
		if (w.actKSta) w.jFrame[r3Off + ctx.idxKSta] = scFwd * p.lUa * (vfx * d[15] + vfy * d[16] + vfz * d[17])
		if (w.actSZ) w.jFrame[r3Off + ctx.idxSZ] = -scFwd * (vfx * uChZX + vfy * uChZY + vfz * uChZZ)
		if (w.actSc0 || w.actSc1 || w.actSc2 || w.actSc3) {
			val b0 = DoubleArray(3)
			val b1 = DoubleArray(3)
			val b2 = DoubleArray(3)
			val b3 = DoubleArray(3)
			evalScurveBasisAt(ctx, k, w.uUa[0], w.uUa[1], w.uUa[2], b0, b1, b2, b3)
			val scS = ctx.idxScStart
			if (w.actSc0) w.jFrame[r3Off + scS] = -scFwd * (vfx * b0[0] + vfy * b0[1] + vfz * b0[2])
			if (w.actSc1) w.jFrame[r3Off + scS + 1] = -scFwd * (vfx * b1[0] + vfy * b1[1] + vfz * b1[2])
			if (w.actSc2) w.jFrame[r3Off + scS + 2] = -scFwd * (vfx * b2[0] + vfy * b2[1] + vfz * b2[2])
			if (w.actSc3) w.jFrame[r3Off + scS + 3] = -scFwd * (vfx * b3[0] + vfy * b3[1] + vfz * b3[2])
		}
		applyScurveDuJacDot(ctx, k, p, w, -scFwd, vfx, vfy, vfz, 3)
	}

	private fun evalScurveJSc3x3(
		ctx: ArmCtx,
		k: Int,
		p: ArmFrameParams,
		uUaX: Double,
		uUaY: Double,
		uUaZ: Double,
		outJ9: DoubleArray,
	): Boolean {
		if (abs(p.cUpAbd) <= 1e-12 && abs(p.cInAbd) <= 1e-12 && abs(p.cBkAbd) <= 1e-12 && abs(p.cUpFlx) <= 1e-12) {
			return false
		}
		val t = ctx.idxG[k]
		val uxx = ctx.fk.rCh[0][t].toDouble()
		val uxy = ctx.fk.rCh[3][t].toDouble()
		val uxz = ctx.fk.rCh[6][t].toDouble()
		val uyx = ctx.fk.uChYX[t].toDouble()
		val uyy = ctx.fk.uChYY[t].toDouble()
		val uyz = ctx.fk.uChYZ[t].toDouble()
		val uzx = ctx.fk.uChZX[t].toDouble()
		val uzy = ctx.fk.uChZY[t].toDouble()
		val uzz = ctx.fk.uChZZ[t].toDouble()
		val sgn = ctx.sign
		val dDnX = -uUaX
		val dDnY = -uUaY
		val dDnZ = -uUaZ
		val dLat = sgn * (dDnX * uxx + dDnY * uxy + dDnZ * uxz)
		val dUp = dDnX * uyx + dDnY * uyy + dDnZ * uyz
		val dBk = dDnX * uzx + dDnY * uzy + dDnZ * uzz
		val sElRaw = 1.0 + dUp
		val sEl = sElRaw.coerceIn(0.0, 2.0)
		val dsEl = if (sElRaw in 0.0..2.0) 1.0 else 0.0
		val h2Raw = dLat * dLat + dBk * dBk
		val h2 = max(h2Raw, 1e-6)
		val invH2 = 1.0 / h2
		val invH4 = invH2 * invH2
		var fAbd = 0.0
		var dfAbdDL = 0.0
		var dfAbdDB = 0.0
		if (dLat > 0.0) {
			fAbd = dLat * dLat * invH2
			if (h2Raw > 1e-6) {
				dfAbdDL = 2.0 * dLat * dBk * dBk * invH4
				dfAbdDB = -2.0 * dLat * dLat * dBk * invH4
			} else {
				dfAbdDL = 2.0 * dLat * invH2
			}
		}
		var fFlx = 0.0
		var dfFlxDL = 0.0
		var dfFlxDB = 0.0
		if (dBk < 0.0) {
			fFlx = dBk * dBk * invH2
			if (h2Raw > 1e-6) {
				dfFlxDB = 2.0 * dBk * dLat * dLat * invH4
				dfFlxDL = -2.0 * dBk * dBk * dLat * invH4
			} else {
				dfFlxDB = 2.0 * dBk * invH2
			}
		}
		// Partial derivatives of local offsets [offX, offY, offZ] wrt (dLat, dUp, dBk)
		val gL0 = -sgn * sEl * dfAbdDL * p.cInAbd
		val gU0 = -sgn * dsEl * fAbd * p.cInAbd
		val gB0 = -sgn * sEl * dfAbdDB * p.cInAbd
		val gL1 = sEl * (dfAbdDL * p.cUpAbd + dfFlxDL * p.cUpFlx)
		val gU1 = dsEl * (fAbd * p.cUpAbd + fFlx * p.cUpFlx)
		val gB1 = sEl * (dfAbdDB * p.cUpAbd + dfFlxDB * p.cUpFlx)
		val gL2 = sEl * dfAbdDL * p.cBkAbd
		val gU2 = dsEl * fAbd * p.cBkAbd
		val gB2 = sEl * dfAbdDB * p.cBkAbd
		// grad(dLat) = -sgn * u_x, grad(dUp) = -u_y, grad(dBk) = -u_z
		val ux0 = -sgn * uxx
		val ux1 = -sgn * uxy
		val ux2 = -sgn * uxz
		val uy0 = -uyx
		val uy1 = -uyy
		val uy2 = -uyz
		val uz0 = -uzx
		val uz1 = -uzy
		val uz2 = -uzz
		val j00 = gL0 * ux0 + gU0 * uy0 + gB0 * uz0
		val j01 = gL0 * ux1 + gU0 * uy1 + gB0 * uz1
		val j02 = gL0 * ux2 + gU0 * uy2 + gB0 * uz2
		val j10 = gL1 * ux0 + gU1 * uy0 + gB1 * uz0
		val j11 = gL1 * ux1 + gU1 * uy1 + gB1 * uz1
		val j12 = gL1 * ux2 + gU1 * uy2 + gB1 * uz2
		val j20 = gL2 * ux0 + gU2 * uy0 + gB2 * uz0
		val j21 = gL2 * ux1 + gU2 * uy1 + gB2 * uz1
		val j22 = gL2 * ux2 + gU2 * uy2 + gB2 * uz2
		// world J_sc = [u_x, u_y, u_z] @ j_local
		outJ9[0] = uxx * j00 + uyx * j10 + uzx * j20
		outJ9[1] = uxx * j01 + uyx * j11 + uzx * j21
		outJ9[2] = uxx * j02 + uyx * j12 + uzx * j22
		outJ9[3] = uxy * j00 + uyy * j10 + uzy * j20
		outJ9[4] = uxy * j01 + uyy * j11 + uzy * j21
		outJ9[5] = uxy * j02 + uyy * j12 + uzy * j22
		outJ9[6] = uxz * j00 + uyz * j10 + uzz * j20
		outJ9[7] = uxz * j01 + uyz * j11 + uzz * j21
		outJ9[8] = uxz * j02 + uyz * j12 + uzz * j22
		return true
	}

	private fun applyScurveDuJacPos3(
		ctx: ArmCtx,
		k: Int,
		p: ArmFrameParams,
		w: ArmFrameAnalyticWork,
		scPos: Double,
	) {
		val j9 = DoubleArray(9)
		if (!evalScurveJSc3x3(ctx, k, p, w.uUa[0], w.uUa[1], w.uUa[2], j9)) return
		val nP = ctx.nParams
		val d = w.duUa
		if (w.needAng) {
			w.dAng[0] += scPos * (j9[0] * d[0] + j9[1] * d[1] + j9[2] * d[2])
			w.dAng[1] += scPos * (j9[3] * d[0] + j9[4] * d[1] + j9[5] * d[2])
			w.dAng[2] += scPos * (j9[6] * d[0] + j9[7] * d[1] + j9[8] * d[2])
		}
		if (w.actPhi) addJScVec3(w.jFrame, nP, ctx.idxPhi, j9, d, 3, scPos)
		if (w.actDy) addJScVec3(w.jFrame, nP, ctx.idxDy, j9, d, 6, scPos)
		if (w.actDx) addJScVec3(w.jFrame, nP, ctx.idxDx, j9, d, 9, scPos)
		if (w.actDz) addJScVec3(w.jFrame, nP, ctx.idxDz, j9, d, 12, scPos)
		if (w.actKSta) addJScVec3(w.jFrame, nP, ctx.idxKSta, j9, d, 15, scPos)
	}

	private fun addJScVec3(jFrame: DoubleArray, nP: Int, col: Int, j9: DoubleArray, d: DoubleArray, dOff: Int, sc: Double) {
		jFrame[col] += sc * (j9[0] * d[dOff] + j9[1] * d[dOff + 1] + j9[2] * d[dOff + 2])
		jFrame[nP + col] += sc * (j9[3] * d[dOff] + j9[4] * d[dOff + 1] + j9[5] * d[dOff + 2])
		jFrame[2 * nP + col] += sc * (j9[6] * d[dOff] + j9[7] * d[dOff + 1] + j9[8] * d[dOff + 2])
	}

	private fun applyScurveDuJacDot(
		ctx: ArmCtx,
		k: Int,
		p: ArmFrameParams,
		w: ArmFrameAnalyticWork,
		scale: Double,
		vx: Double,
		vy: Double,
		vz: Double,
		row: Int,
	) {
		val j9 = DoubleArray(9)
		if (!evalScurveJSc3x3(ctx, k, p, w.uUa[0], w.uUa[1], w.uUa[2], j9)) return
		val nP = ctx.nParams
		val rOff = row * nP
		val d = w.duUa
		val vt0 = scale * (vx * j9[0] + vy * j9[3] + vz * j9[6])
		val vt1 = scale * (vx * j9[1] + vy * j9[4] + vz * j9[7])
		val vt2 = scale * (vx * j9[2] + vy * j9[5] + vz * j9[8])
		if (w.needAng) w.dAng[row] += vt0 * d[0] + vt1 * d[1] + vt2 * d[2]
		if (w.actPhi) w.jFrame[rOff + ctx.idxPhi] += vt0 * d[3] + vt1 * d[4] + vt2 * d[5]
		if (w.actDy) w.jFrame[rOff + ctx.idxDy] += vt0 * d[6] + vt1 * d[7] + vt2 * d[8]
		if (w.actDx) w.jFrame[rOff + ctx.idxDx] += vt0 * d[9] + vt1 * d[10] + vt2 * d[11]
		if (w.actDz) w.jFrame[rOff + ctx.idxDz] += vt0 * d[12] + vt1 * d[13] + vt2 * d[14]
		if (w.actKSta) w.jFrame[rOff + ctx.idxKSta] += vt0 * d[15] + vt1 * d[16] + vt2 * d[17]
	}

	private fun fillArmChaResAndJac(
		ctx: ArmCtx,
		k: Int,
		p: ArmFrameParams,
		rrD: ArmRRightDerivs,
		w: ArmFrameAnalyticWork,
	) {
		val chaSrc = ctx.chaSrc ?: return
		val chaBuf = w.chaBuf
		fillChaKinematicsAt(chaSrc, ctx.idxG[k], chaBuf)
		val nP = ctx.nParams
		val ca = w.ca
		val sa = w.sa
		val scCha = ctx.sqrtWGNosq[k] / SIG_CHA_MPS2
		val aShX = chaBuf.aNeckX + chaBuf.kChW[0] * p.shVecX + chaBuf.kChW[1] * p.shVecY + chaBuf.kChW[2] * p.shVecZ
		val aShY = chaBuf.aNeckY + chaBuf.kChW[3] * p.shVecX + chaBuf.kChW[4] * p.shVecY + chaBuf.kChW[5] * p.shVecZ
		val aShZ = chaBuf.aNeckZ + chaBuf.kChW[6] * p.shVecX + chaBuf.kChW[7] * p.shVecY + chaBuf.kChW[8] * p.shVecZ
		val kt0 = chaBuf.ktUa[0]
		val kt1 = chaBuf.ktUa[1]
		val kt2 = chaBuf.ktUa[2]
		val kt3 = chaBuf.ktUa[3]
		val kt4 = chaBuf.ktUa[4]
		val kt5 = chaBuf.ktUa[5]
		val kt6 = chaBuf.ktUa[6]
		val kt7 = chaBuf.ktUa[7]
		val kt8 = chaBuf.ktUa[8]
		val aRtX = kt0 * p.uaRtX + kt1 * p.uaRtY + kt2 * p.uaRtZ
		val aRtY = kt3 * p.uaRtX + kt4 * p.uaRtY + kt5 * p.uaRtZ
		val aRtZ = kt6 * p.uaRtX + kt7 * p.uaRtY + kt8 * p.uaRtZ
		val aUaWX = ca * aRtX + sa * aRtZ
		val aUaWY = aRtY
		val aUaWZ = -sa * aRtX + ca * aRtZ

		val aElCtrlX = if (ctx.useVarproGrip) {
			chaBuf.aCtrlX + chaBuf.kCtrl[0] * p.gx + chaBuf.kCtrl[1] * p.gy + chaBuf.kCtrl[2] * p.gz
		} else {
			chaBuf.aCtrlX
		}
		val aElCtrlY = if (ctx.useVarproGrip) {
			chaBuf.aCtrlY + chaBuf.kCtrl[3] * p.gx + chaBuf.kCtrl[4] * p.gy + chaBuf.kCtrl[5] * p.gz
		} else {
			chaBuf.aCtrlY
		}
		val aElCtrlZ = if (ctx.useVarproGrip) {
			chaBuf.aCtrlZ + chaBuf.kCtrl[6] * p.gx + chaBuf.kCtrl[7] * p.gy + chaBuf.kCtrl[8] * p.gz
		} else {
			chaBuf.aCtrlZ
		}
		w.r0[4] = (aShX - p.lUa * aUaWX - aElCtrlX) * scCha
		w.r0[5] = (aShY - p.lUa * aUaWY - aElCtrlY) * scCha
		w.r0[6] = (aShZ - p.lUa * aUaWZ - aElCtrlZ) * scCha

		val scLUa = -p.lUa * scCha
		val dAng0 = scLUa * aUaWZ
		val dAng2 = -scLUa * aUaWX
		if (w.needAng) {
			w.dAng[4] = dAng0
			w.dAng[5] = 0.0
			w.dAng[6] = dAng2
		}
		if (w.needDy) {
			val bx = kt0 * rrD.dUaRtDy[0] + kt1 * rrD.dUaRtDy[1] + kt2 * rrD.dUaRtDy[2]
			val by = kt3 * rrD.dUaRtDy[0] + kt4 * rrD.dUaRtDy[1] + kt5 * rrD.dUaRtDy[2]
			val bz = kt6 * rrD.dUaRtDy[0] + kt7 * rrD.dUaRtDy[1] + kt8 * rrD.dUaRtDy[2]
			val dy0 = scLUa * (ca * bx + sa * bz)
			val dy1 = scLUa * by
			val dy2 = scLUa * (-sa * bx + ca * bz)
			if (w.actDy) setVec3Col(w.jFrame, nP, 4, ctx.idxDy, dy0, dy1, dy2)
			if (w.actPhi) setVec3Col(w.jFrame, nP, 4, ctx.idxPhi, dAng0 - dy0, -dy1, dAng2 - dy2)
		}
		if (w.actDx) {
			val bx = kt0 * rrD.dUaRtDx[0] + kt1 * rrD.dUaRtDx[1] + kt2 * rrD.dUaRtDx[2]
			val by = kt3 * rrD.dUaRtDx[0] + kt4 * rrD.dUaRtDx[1] + kt5 * rrD.dUaRtDx[2]
			val bz = kt6 * rrD.dUaRtDx[0] + kt7 * rrD.dUaRtDx[1] + kt8 * rrD.dUaRtDx[2]
			setVec3Col(w.jFrame, nP, 4, ctx.idxDx, scLUa * (ca * bx + sa * bz), scLUa * by, scLUa * (-sa * bx + ca * bz))
		}
		if (w.actDz) {
			val bx = kt0 * rrD.dUaRtDz[0] + kt1 * rrD.dUaRtDz[1] + kt2 * rrD.dUaRtDz[2]
			val by = kt3 * rrD.dUaRtDz[0] + kt4 * rrD.dUaRtDz[1] + kt5 * rrD.dUaRtDz[2]
			val bz = kt6 * rrD.dUaRtDz[0] + kt7 * rrD.dUaRtDz[1] + kt8 * rrD.dUaRtDz[2]
			setVec3Col(w.jFrame, nP, 4, ctx.idxDz, scLUa * (ca * bx + sa * bz), scLUa * by, scLUa * (-sa * bx + ca * bz))
		}
		if (w.actLUa) setVec3Col(w.jFrame, nP, 4, ctx.idxLUa, -scCha * aUaWX, -scCha * aUaWY, -scCha * aUaWZ)
		if (w.actWSh) {
			val scW = 0.5 * ctx.sign * scCha
			setVec3Col(w.jFrame, nP, 4, ctx.idxWSh, chaBuf.kChW[0] * scW, chaBuf.kChW[3] * scW, chaBuf.kChW[6] * scW)
		}
		if (w.actDSh) {
			setVec3Col(w.jFrame, nP, 4, ctx.idxDSh, -chaBuf.kChW[1] * scCha, -chaBuf.kChW[4] * scCha, -chaBuf.kChW[7] * scCha)
		}
		if (w.actSZ) {
			setVec3Col(w.jFrame, nP, 4, ctx.idxSZ, chaBuf.kChW[2] * scCha, chaBuf.kChW[5] * scCha, chaBuf.kChW[8] * scCha)
		}
		if (w.anyG && ctx.useVarproGrip) {
			val gs = ctx.idxGStart
			val mSc = -scCha
			if (w.actG0) setVec3Col(w.jFrame, nP, 4, gs, chaBuf.kCtrl[0] * mSc, chaBuf.kCtrl[3] * mSc, chaBuf.kCtrl[6] * mSc)
			if (w.actG1) setVec3Col(w.jFrame, nP, 4, gs + 1, chaBuf.kCtrl[1] * mSc, chaBuf.kCtrl[4] * mSc, chaBuf.kCtrl[7] * mSc)
			if (w.actG2) setVec3Col(w.jFrame, nP, 4, gs + 2, chaBuf.kCtrl[2] * mSc, chaBuf.kCtrl[5] * mSc, chaBuf.kCtrl[8] * mSc)
		}
	}

	private fun fillArmCarryResAndJac(
		ctx: ArmCtx,
		k: Int,
		p: ArmFrameParams,
		w: ArmFrameAnalyticWork,
	) {
		val wCar = ctx.wCarryG[k]
		if (wCar <= 0.0) {
			w.r0[7] = 0.0
			w.dAng[7] = 0.0
			return
		}
		val uUaX = w.uUa[0]
		val uUaY = w.uUa[1]
		val uUaZ = w.uUa[2]
		val gNorm = p.gNorm
		val useGripDir = gNorm > 0.15
		val uFaX: Double
		val uFaY: Double
		val uFaZ: Double
		if (useGripDir) {
			val ux = -p.gxUnit
			val uy = -p.gyUnit
			val uz = -p.gzUnit
			uFaX = ctx.rCtrl[0][k] * ux + ctx.rCtrl[1][k] * uy + ctx.rCtrl[2][k] * uz
			uFaY = ctx.rCtrl[3][k] * ux + ctx.rCtrl[4][k] * uy + ctx.rCtrl[5][k] * uz
			uFaZ = ctx.rCtrl[6][k] * ux + ctx.rCtrl[7][k] * uy + ctx.rCtrl[8][k] * uz
		} else {
			uFaX = w.fh[0]
			uFaY = w.fh[1]
			uFaZ = w.fh[2]
		}

		val jbx = uUaY * uFaZ - uUaZ * uFaY
		val jby = uUaZ * uFaX - uUaX * uFaZ
		val jbz = uUaX * uFaY - uUaY * uFaX
		val jbn = sqrt(jbx * jbx + jby * jby + jbz * jbz)
		if (jbn <= 0.18) {
			w.r0[7] = 0.0
			w.dAng[7] = 0.0
			return
		}

		val invJbn = 1.0 / jbn
		val jux = jbx * invJbn
		val juy = jby * invJbn
		val juz = jbz * invJbn
		val jcx = juy * uFaZ - juz * uFaY
		val jcy = juz * uFaX - jux * uFaZ
		val jcz = jux * uFaY - juy * uFaX
		val jcnRaw = sqrt(jcx * jcx + jcy * jcy + jcz * jcz)
		val jcn = max(jcnRaw, 1e-9)
		val invJcn = 1.0 / jcn
		val jchx = jcx * invJcn
		val jchy = jcy * invJcn
		val jchz = jcz * invJcn

		val ca = w.ca
		val sa = w.sa
		val wx = ctx.wUaX[k].toDouble()
		val wy = ctx.wUaY[k].toDouble()
		val wz = ctx.wUaZ[k].toDouble()
		val wUaWX = ca * wx + sa * wz
		val wUaWZ = -sa * wx + ca * wz
		val dwx = wUaWX - ctx.wCtrlX[k]
		val dwy = wy - ctx.wCtrlY[k]
		val dwz = wUaWZ - ctx.wCtrlZ[k]
		val scCar = wCar * ctx.invSigCarryG[k]
		w.r0[7] = scCar * (dwx * jchx + dwy * jchy + dwz * jchz)

		// Reverse-mode adjoints: (dwx, dwy, dwz), uUa, uFa -> exact derivatives incl. g
		val dwBarX = scCar * jchx
		val dwBarZ = scCar * jchz
		val jchBarX = scCar * dwx
		val jchBarY = scCar * dwy
		val jchBarZ = scCar * dwz
		val jcBarX: Double
		val jcBarY: Double
		val jcBarZ: Double
		if (jcnRaw > 1e-9) {
			val dotJc = jchBarX * jchx + jchBarY * jchy + jchBarZ * jchz
			jcBarX = (jchBarX - dotJc * jchx) * invJcn
			jcBarY = (jchBarY - dotJc * jchy) * invJcn
			jcBarZ = (jchBarZ - dotJc * jchz) * invJcn
		} else {
			jcBarX = jchBarX * invJcn
			jcBarY = jchBarY * invJcn
			jcBarZ = jchBarZ * invJcn
		}
		// j_c = j_u x u_fa -> j_u_bar = u_fa x j_c_bar; u_fa_bar1 = j_c_bar x j_u
		val juBarX = uFaY * jcBarZ - uFaZ * jcBarY
		val juBarY = uFaZ * jcBarX - uFaX * jcBarZ
		val juBarZ = uFaX * jcBarY - uFaY * jcBarX
		val dotJu = juBarX * jux + juBarY * juy + juBarZ * juz
		val jbBarX = (juBarX - dotJu * jux) * invJbn
		val jbBarY = (juBarY - dotJu * juy) * invJbn
		val jbBarZ = (juBarZ - dotJu * juz) * invJbn
		// j_b = u_ua x u_fa -> u_ua_bar = u_fa x j_b_bar; u_fa_bar = (j_c_bar x j_u) + (j_b_bar x u_ua)
		val uUaBarX = uFaY * jbBarZ - uFaZ * jbBarY
		val uUaBarY = uFaZ * jbBarX - uFaX * jbBarZ
		val uUaBarZ = uFaX * jbBarY - uFaY * jbBarX
		val uFaBarX = (jcBarY * juz - jcBarZ * juy) + (jbBarY * uUaZ - jbBarZ * uUaY)
		val uFaBarY = (jcBarZ * jux - jcBarX * juz) + (jbBarZ * uUaX - jbBarX * uUaZ)
		val uFaBarZ = (jcBarX * juy - jcBarY * jux) + (jbBarX * uUaY - jbBarY * uUaX)

		val r7Off = 7 * ctx.nParams
		val d = w.duUa
		val dDwAng = dwBarX * wUaWZ - dwBarZ * wUaWX
		if (useGripDir) {
			if (w.needAng) w.dAng[7] = dDwAng + uUaBarX * d[0] + uUaBarY * d[1] + uUaBarZ * d[2]
			if (w.actPhi) w.jFrame[r7Off + ctx.idxPhi] = dDwAng + uUaBarX * d[3] + uUaBarY * d[4] + uUaBarZ * d[5]
			if (w.actDy) w.jFrame[r7Off + ctx.idxDy] = uUaBarX * d[6] + uUaBarY * d[7] + uUaBarZ * d[8]
			if (w.actDx) w.jFrame[r7Off + ctx.idxDx] = uUaBarX * d[9] + uUaBarY * d[10] + uUaBarZ * d[11]
			if (w.actDz) w.jFrame[r7Off + ctx.idxDz] = uUaBarX * d[12] + uUaBarY * d[13] + uUaBarZ * d[14]
			if (w.actKSta) w.jFrame[r7Off + ctx.idxKSta] = uUaBarX * d[15] + uUaBarY * d[16] + uUaBarZ * d[17]
			if (w.anyG) {
				val gs = ctx.idxGStart
				val ucX = ctx.rCtrl[0][k] * uFaBarX + ctx.rCtrl[3][k] * uFaBarY + ctx.rCtrl[6][k] * uFaBarZ
				val ucY = ctx.rCtrl[1][k] * uFaBarX + ctx.rCtrl[4][k] * uFaBarY + ctx.rCtrl[7][k] * uFaBarZ
				val ucZ = ctx.rCtrl[2][k] * uFaBarX + ctx.rCtrl[5][k] * uFaBarY + ctx.rCtrl[8][k] * uFaBarZ
				val dotG = ucX * p.gxUnit + ucY * p.gyUnit + ucZ * p.gzUnit
				val negInvG = -1.0 / gNorm
				if (w.actG0) w.jFrame[r7Off + gs] = (ucX - dotG * p.gxUnit) * negInvG
				if (w.actG1) w.jFrame[r7Off + gs + 1] = (ucY - dotG * p.gyUnit) * negInvG
				if (w.actG2) w.jFrame[r7Off + gs + 2] = (ucZ - dotG * p.gzUnit) * negInvG
			}
		} else {
			val pBarX: Double
			val pBarY: Double
			val pBarZ: Double
			if (w.fNormRaw > 1e-9) {
				val dotFh = uFaBarX * w.fh[0] + uFaBarY * w.fh[1] + uFaBarZ * w.fh[2]
				pBarX = (uFaBarX - dotFh * w.fh[0]) * w.invFn
				pBarY = (uFaBarY - dotFh * w.fh[1]) * w.invFn
				pBarZ = (uFaBarZ - dotFh * w.fh[2]) * w.invFn
			} else {
				pBarX = uFaBarX * w.invFn
				pBarY = uFaBarY * w.invFn
				pBarZ = uFaBarZ * w.invFn
			}
			val effX = uUaBarX + p.lUa * pBarX
			val effY = uUaBarY + p.lUa * pBarY
			val effZ = uUaBarZ + p.lUa * pBarZ
			if (w.needAng) w.dAng[7] = dDwAng + effX * d[0] + effY * d[1] + effZ * d[2]
			if (w.actPhi) w.jFrame[r7Off + ctx.idxPhi] = dDwAng + effX * d[3] + effY * d[4] + effZ * d[5]
			if (w.actDy) w.jFrame[r7Off + ctx.idxDy] = effX * d[6] + effY * d[7] + effZ * d[8]
			if (w.actDx) w.jFrame[r7Off + ctx.idxDx] = effX * d[9] + effY * d[10] + effZ * d[11]
			if (w.actDz) w.jFrame[r7Off + ctx.idxDz] = effX * d[12] + effY * d[13] + effZ * d[14]
			if (w.actLUa) w.jFrame[r7Off + ctx.idxLUa] = pBarX * uUaX + pBarY * uUaY + pBarZ * uUaZ
			val tFk = ctx.idxG[k]
			if (w.actWSh) {
				w.jFrame[r7Off + ctx.idxWSh] = -0.5 *
					ctx.sign *
					(
						pBarX * ctx.fk.rCh[0][tFk] + pBarY * ctx.fk.rCh[3][tFk] + pBarZ * ctx.fk.rCh[6][tFk]
						)
			}
			if (w.actDSh) {
				w.jFrame[r7Off + ctx.idxDSh] = pBarX * ctx.fk.uChYX[tFk] + pBarY * ctx.fk.uChYY[tFk] + pBarZ * ctx.fk.uChYZ[tFk]
			}
			if (w.actKSta) w.jFrame[r7Off + ctx.idxKSta] = effX * d[15] + effY * d[16] + effZ * d[17]
			if (w.actSZ) {
				w.jFrame[r7Off + ctx.idxSZ] = -(pBarX * ctx.fk.uChZX[tFk] + pBarY * ctx.fk.uChZY[tFk] + pBarZ * ctx.fk.uChZZ[tFk])
			}
			if (w.actSc0 || w.actSc1 || w.actSc2 || w.actSc3) {
				val b0 = DoubleArray(3)
				val b1 = DoubleArray(3)
				val b2 = DoubleArray(3)
				val b3 = DoubleArray(3)
				evalScurveBasisAt(ctx, k, uUaX, uUaY, uUaZ, b0, b1, b2, b3)
				val scS = ctx.idxScStart
				if (w.actSc0) w.jFrame[r7Off + scS] = -(pBarX * b0[0] + pBarY * b0[1] + pBarZ * b0[2])
				if (w.actSc1) w.jFrame[r7Off + scS + 1] = -(pBarX * b1[0] + pBarY * b1[1] + pBarZ * b1[2])
				if (w.actSc2) w.jFrame[r7Off + scS + 2] = -(pBarX * b2[0] + pBarY * b2[1] + pBarZ * b2[2])
				if (w.actSc3) w.jFrame[r7Off + scS + 3] = -(pBarX * b3[0] + pBarY * b3[1] + pBarZ * b3[2])
			}
			applyScurveDuJacDot(ctx, k, p, w, -1.0, pBarX, pBarY, pBarZ, 7)
		}
	}

	private fun setVec3Col(
		jFrame: DoubleArray,
		nP: Int,
		rowBase: Int,
		col: Int,
		v0: Double,
		v1: Double,
		v2: Double,
	) {
		jFrame[rowBase * nP + col] = v0
		jFrame[(rowBase + 1) * nP + col] = v1
		jFrame[(rowBase + 2) * nP + col] = v2
	}

	/**
	 * Test helper comparing analytical per-frame Jacobian vs central FD on [evalArmFrameResiduals].
	 * Returns `DoubleArray(3)` = `[maxAbsDiffAll, maxAbsDiffPoseBones, maxAbsDiffGripDrift]`.
	 */
	internal fun verifyFrameJacobianVsCentralFdForTest(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		r8: CalibV34BodyResult,
		armBand: CalibV34BandCopy,
		config: CalibV34Config,
		side: Int,
		xOverride: DoubleArray?,
		chaOnly: Boolean,
		frameStride: Int = 1,
		forceNoVarproGrip: Boolean = false,
	): DoubleArray {
		val fk = computeBodyFkForArms(precond, regimes, r8)
		val baseCtx = buildArmContext(
			precond, polarity, regimes, balance, r8, armBand, fk, config, CalibV34SegmentMask(),
			side = side, initSingle = null, gateShouldersDistance = false,
		).ctx ?: return doubleArrayOf(Double.NaN, Double.NaN, Double.NaN)
		val ctx = if (forceNoVarproGrip && baseCtx.useVarproGrip) {
			ArmCtx(
				side = baseCtx.side, imuSlot = baseCtx.imuSlot, uaSensor = baseCtx.uaSensor,
				ctrlSensor = baseCtx.ctrlSensor, sign = baseCtx.sign, mode = baseCtx.mode,
				lockBones = baseCtx.lockBones, ancLUa = baseCtx.ancLUa, ancLLa = baseCtx.ancLLa,
				ancWSh = baseCtx.ancWSh, ancDSh = baseCtx.ancDSh, psi0 = baseCtx.psi0,
				dtS = baseCtx.dtS, t0S = baseCtx.t0S, mG = baseCtx.mG, idxG = baseCtx.idxG,
				tG = baseCtx.tG, fk = baseCtx.fk, rStandUa = baseCtx.rStandUa, rtUa = baseCtx.rtUa,
				pCtrlX = baseCtx.pCtrlX, pCtrlY = baseCtx.pCtrlY, pCtrlZ = baseCtx.pCtrlZ,
				rCtrl = baseCtx.rCtrl, wUaX = baseCtx.wUaX, wUaY = baseCtx.wUaY, wUaZ = baseCtx.wUaZ,
				wCtrlX = baseCtx.wCtrlX, wCtrlY = baseCtx.wCtrlY, wCtrlZ = baseCtx.wCtrlZ,
				okOmegaG = baseCtx.okOmegaG, okChaG = baseCtx.okChaG, nCleanCha = baseCtx.nCleanCha,
				chaSrc = baseCtx.chaSrc, wG = baseCtx.wG, sqrtWG = baseCtx.sqrtWG,
				sqrtWGNosq = baseCtx.sqrtWGNosq, knotT = baseCtx.knotT, fixedK = baseCtx.fixedK,
				freeCols = baseCtx.freeCols, nFreeK = baseCtx.nFreeK, effDriftMode = baseCtx.effDriftMode,
				tRefDrift = baseCtx.tRefDrift, bRefDrift = baseCtx.bRefDrift,
				ratePriorDpm = baseCtx.ratePriorDpm, segLowInfo = baseCtx.segLowInfo,
				idxPhi = baseCtx.idxPhi, idxDy = baseCtx.idxDy, idxDx = baseCtx.idxDx, idxDz = baseCtx.idxDz,
				idxLUa = baseCtx.idxLUa, idxWSh = baseCtx.idxWSh, idxDSh = baseCtx.idxDSh, idxKSta = baseCtx.idxKSta,
				idxSZ = baseCtx.idxSZ, idxScStart = baseCtx.idxScStart,
				idxGStart = -1, idxDriftStart = baseCtx.idxDriftStart, idxDriftEnd = baseCtx.idxDriftEnd,
				nParams = baseCtx.nParams, lb = baseCtx.lb.copyOf(), ub = baseCtx.ub.copyOf(),
				ctrlRotUsable = baseCtx.ctrlRotUsable, useLaidigCarry = baseCtx.useLaidigCarry,
				useVarproGrip = false, gateShouldersDistance = baseCtx.gateShouldersDistance,
				posScale = baseCtx.posScale, wElevG = baseCtx.wElevG, wBendG = baseCtx.wBendG,
				wCarryG = baseCtx.wCarryG, invSigCarryG = baseCtx.invSigCarryG,
				gFixed = doubleArrayOf(0.0, 0.0, 0.10),
				ancSZ = baseCtx.ancSZ, ancScurve = baseCtx.ancScurve,
				shoulderEvidence = baseCtx.shoulderEvidence, scurveImuGls = baseCtx.scurveImuGls,
				scurveObsAbdOk = baseCtx.scurveObsAbdOk, scurveObsFlxOk = baseCtx.scurveObsFlxOk,
				rStandUaTier = baseCtx.rStandUaTier, c1cCalmHangUsed = baseCtx.c1cCalmHangUsed,
				ctrlFaultFlagged = baseCtx.ctrlFaultFlagged, mountTwistSource = baseCtx.mountTwistSource,
				m2DyRad = baseCtx.m2DyRad, x0 = baseCtx.x0.copyOf(),
				uaG = baseCtx.uaG, yawReferenceIdx = baseCtx.yawReferenceIdx,
			)
		} else {
			baseCtx
		}
		val x = (xOverride?.copyOf() ?: ctx.x0.copyOf())
		updateArmFrozenWeights(ctx, x)
		val nP = ctx.nParams
		val p0 = ArmFrameParams()
		fillFrameParams(ctx, x, p0)
		val rrD = ArmRRightDerivs()
		fillRRightDerivs(ctx, p0, rrD)
		val w = createAnalyticWork(ctx)
		val rLo = if (chaOnly) 4 else 0
		val rHi = if (chaOnly) 7 else 8
		val rP = DoubleArray(8)
		val rM = DoubleArray(8)
		val scratch = DoubleArray(18)
		val chaBuf = ChaFrameBuf()
		val pTmp = ArmFrameParams()
		val xTmp = x.copyOf()
		var maxAll = 0.0
		var maxPoseBone = 0.0
		var maxGripDrift = 0.0
		var worstK = -1
		var worstRow = -1
		var worstJ = -1
		var worstAna = 0.0
		var worstFd = 0.0

		var k = 0
		while (k < ctx.mG) {
			if (!chaOnly || ctx.okChaG[k]) {
				val dpsi0 = evalDriftAtFrame(ctx, x, k)
				w.jFrame.fill(0.0)
				if (chaOnly) {
					evalArmFrameChaOnlyResAndJac(ctx, k, p0, rrD, dpsi0, w)
				} else {
					evalArmFrameResAndJac(ctx, k, p0, rrD, dpsi0, w)
				}
				if (w.anyDrift) {
					fillDriftBasisRow(ctx, ctx.tG[k], w.bRow)
					for (c in 0 until ctx.nFreeK) {
						val col = ctx.idxDriftStart + c
						if ((ctx.ub[col] - ctx.lb[col]) <= 1e-12) continue
						val bc = -w.bRow[c]
						for (row in rLo until rHi) w.jFrame[row * nP + col] = w.dAng[row] * bc
					}
				}
				// Verify residual equality against evalArmFrameResiduals too
				evalArmFrameResiduals(ctx, k, p0, dpsi0, rP, scratch, chaBuf)
				for (row in rLo until rHi) {
					val rErr = abs(w.r0[row] - rP[row])
					if (rErr > maxAll) {
						maxAll = rErr
						worstK = k
						worstRow = row
						worstJ = -1
						worstAna = w.r0[row]
						worstFd = rP[row]
					}
				}
				// Compare every active column vs central FD (skip non-smooth kink transitions across +/-h)
				for (j in 0 until nP) {
					if ((ctx.ub[j] - ctx.lb[j]) <= 1e-12) continue
					if (ctx.idxGStart < 0 && j >= (if (ctx.lockBones) 4 else 8) && j < ctx.idxDriftStart) continue
					val isLinearDrift = ctx.effDriftMode == "linear" && j == ctx.idxDriftStart
					val h = if (isLinearDrift) {
						1e-7
					} else {
						1e-6 * max(1.0, abs(x[j]))
					}
					if (x[j] - h < ctx.lb[j] || x[j] + h > ctx.ub[j]) continue
					xTmp[j] = x[j] + h
					fillFrameParams(ctx, xTmp, pTmp)
					evalArmFrameResiduals(ctx, k, pTmp, evalDriftAtFrame(ctx, xTmp, k), rP, scratch, chaBuf)
					xTmp[j] = x[j] - h
					fillFrameParams(ctx, xTmp, pTmp)
					evalArmFrameResiduals(ctx, k, pTmp, evalDriftAtFrame(ctx, xTmp, k), rM, scratch, chaBuf)
					xTmp[j] = x[j]
					val isGripOrDrift = (ctx.idxGStart >= 0 && j in ctx.idxGStart until ctx.idxGStart + 3) ||
						(j in ctx.idxDriftStart until ctx.idxDriftEnd)
					for (row in rLo until rHi) {
						// Skip non-smooth kink crossings where one side of +/-h is zero and the other is non-zero
						if ((row == 3 || row == 7) && ((rP[row] == 0.0) != (rM[row] == 0.0))) continue
						val jFd = (rP[row] - rM[row]) / (2.0 * h)
						val err = abs(w.jFrame[row * nP + j] - jFd)
						if (err > maxAll) {
							maxAll = err
							worstK = k
							worstRow = row
							worstJ = j
							worstAna = w.jFrame[row * nP + j]
							worstFd = jFd
						}
						if (isGripOrDrift) {
							if (err > maxGripDrift) maxGripDrift = err
						} else {
							if (err > maxPoseBone) maxPoseBone = err
						}
					}
				}
			}
			k += max(1, frameStride)
		}
		if (maxAll > 1e-7) {
			println(
				"[ArmJacDiag] side=$side chaOnly=$chaOnly noGrip=$forceNoVarproGrip maxAll=$maxAll " +
					"maxPoseBone=$maxPoseBone maxGripDrift=$maxGripDrift worst=(k=$worstK,row=$worstRow,j=$worstJ,ana=$worstAna,fd=$worstFd)",
			)
		}
		return doubleArrayOf(maxAll, maxPoseBone, maxGripDrift)
	}

	private fun accumulatePriorNormalEqs(
		ctx: ArmCtx,
		x: DoubleArray,
		outH: DoubleArray,
		outG: DoubleArray,
	) {
		val nP = ctx.nParams
		val pr0 = DoubleArray(64)
		val prP = DoubleArray(64)
		val prM = DoubleArray(64)
		val nPr = evalArmPriors(ctx, x, pr0)
		if (nPr == 0) return

		val jPr = DoubleArray(nPr * nP)
		val xTmp = x.copyOf()
		for (j in 0 until nP) {
			if ((ctx.ub[j] - ctx.lb[j]) <= 1e-12) continue
			val isG = ctx.idxGStart >= 0 && j >= ctx.idxGStart && j < ctx.idxGStart + 3
			if (isG) continue
			val isD = j >= ctx.idxDriftStart && j < ctx.idxDriftEnd
			var h = if (isD) 1e-5 else 1e-6 * max(1.0, abs(x[j]))
			if (!isD && x[j] - h >= ctx.lb[j] && x[j] + h <= ctx.ub[j]) {
				xTmp[j] = x[j] + h
				evalArmPriors(ctx, xTmp, prP)
				xTmp[j] = x[j] - h
				evalArmPriors(ctx, xTmp, prM)
				xTmp[j] = x[j]
				val inv2h = 0.5 / h
				for (r in 0 until nPr) jPr[r * nP + j] = (prP[r] - prM[r]) * inv2h
			} else {
				if (x[j] + h > ctx.ub[j]) h = -h
				if (x[j] + h < ctx.lb[j]) continue
				xTmp[j] = x[j] + h
				evalArmPriors(ctx, xTmp, prP)
				xTmp[j] = x[j]
				val invH = 1.0 / h
				for (r in 0 until nPr) jPr[r * nP + j] = (prP[r] - pr0[r]) * invH
			}
		}
		if (ctx.idxGStart >= 0) {
			val gs = ctx.idxGStart
			val gx = x[gs]
			val gy = x[gs + 1]
			val gz = x[gs + 2]
			val gn = sqrt(gx * gx + gy * gy + gz * gz)
			val gRow = if (ctx.lockBones) 3 else 6
			if (gn > 1e-9 && (gn < G_NORM_MIN_M || gn > G_NORM_MAX_M)) {
				val sgn = if (gn < G_NORM_MIN_M) -1.0 else +1.0
				val sc = sgn / (0.015 * gn)
				jPr[gRow * nP + gs] = gx * sc
				jPr[gRow * nP + gs + 1] = gy * sc
				jPr[gRow * nP + gs + 2] = gz * sc
			}
		}

		// Exact analytical Jacobian for PRIOR_ELBOW_* (g rows)
		val ev = ctx.shoulderEvidence
		if (ev != null && !ctx.lockBones) {
			var pRow = if (ctx.idxGStart >= 0) 7 else 6
			val obs = ev.bySide(ctx.side)
			if (obs != null) {
				if (ctx.idxGStart >= 0 && obs.gripStd > 0.0) {
					val invGs = 1.0 / obs.gripStd
					val gs = ctx.idxGStart
					jPr[(pRow) * nP + gs] = invGs
					jPr[(pRow + 1) * nP + gs + 1] = invGs
					jPr[(pRow + 2) * nP + gs + 2] = invGs
					pRow += 3
				}
				if (obs.yawStd > 0.0) pRow++
			}
			// PRIOR_LUA_IMU and PRIOR_SCURVE_IMU are handled accurately by the FD loop above.
		}
		for (r in 0 until nPr) {
			val rOff = r * nP
			val rv = pr0[r]
			for (i in 0 until nP) {
				val ji = jPr[rOff + i]
				if (ji == 0.0) continue
				outG[i] += ji * rv
				val hOff = i * nP
				for (j in 0 until nP) {
					val jj = jPr[rOff + j]
					if (jj != 0.0) outH[hOff + j] += ji * jj
				}
			}
		}
	}

	// -----------------------------------------------------------------------
	// Projected Boxed Levenberg-Marquardt with exact active-set & Aitken
	// -----------------------------------------------------------------------
	internal interface BoxedLmProblem {
		val nParams: Int
		val lb: DoubleArray
		val ub: DoubleArray
		fun postProject(x: DoubleArray) {}
		fun evalCost(x: DoubleArray): Double
		fun evalNormalEqs(x: DoubleArray, outH: DoubleArray, outG: DoubleArray)
	}

	internal fun runBoxedLmGeneric(
		problem: BoxedLmProblem,
		xInit: DoubleArray,
		maxIter: Int,
		ftol: Double = 1e-6,
		xtol: Double = 1e-6,
	): Pair<DoubleArray, Int> {
		val nP = problem.nParams
		val lb = problem.lb
		val ub = problem.ub
		val x = DoubleArray(nP) { j -> xInit[j].coerceIn(lb[j], ub[j]) }
		var lam = 1e-3
		var nfev = 1
		var cost = problem.evalCost(x)

		val hFull = DoubleArray(nP * nP)
		val gFull = DoubleArray(nP)
		val freeIdx = IntArray(nP)
		val dx = DoubleArray(nP)
		val xNew = DoubleArray(nP)
		val stepVec = DoubleArray(nP)
		val xEx = DoubleArray(nP)
		var prevDx: DoubleArray? = null
		var flatStreak = 0

		for (iter in 0 until maxIter) {
			checkCalculation()
			problem.evalNormalEqs(x, hFull, gFull)
			var nFree = 0
			var gInf = 0.0
			for (j in 0 until nP) {
				val pinned = (ub[j] - lb[j]) <= 1e-12
				val atLb = (x[j] <= lb[j] + 1e-12) && (gFull[j] > 0.0)
				val atUb = (x[j] >= ub[j] - 1e-12) && (gFull[j] < 0.0)
				if (!pinned && !atLb && !atUb) {
					freeIdx[nFree++] = j
					val ag = abs(gFull[j])
					if (ag > gInf) gInf = ag
				}
			}
			if (nFree == 0) break
			if (ftol < 1e-6 && gInf < 1e-3) break

			val hF = DoubleArray(nFree * nFree)
			val gF = DoubleArray(nFree)
			val diag = DoubleArray(nFree)
			for (a in 0 until nFree) {
				val ia = freeIdx[a]
				gF[a] = -gFull[ia]
				diag[a] = max(hFull[ia * nP + ia], 1e-6)
				for (b in 0 until nFree) {
					hF[a * nFree + b] = hFull[ia * nP + freeIdx[b]]
				}
			}
			val aMat = DoubleArray(nFree * nFree)
			val lMat = DoubleArray(nFree * nFree)
			val dxF = DoubleArray(nFree)

			var accepted = false
			for (tryIdx in 0 until 10) {
				System.arraycopy(hF, 0, aMat, 0, nFree * nFree)
				for (a in 0 until nFree) aMat[a * nFree + a] += lam * diag[a] + 1e-9
				if (!IkMath.solveSpdCholeskyInPlace(nFree, aMat, gF, dxF, lMat, 1e-15, true)) {
					lam = min(lam * 10.0, 1e8)
					continue
				}
				dx.fill(0.0)
				for (a in 0 until nFree) dx[freeIdx[a]] = dxF[a]
				for (j in 0 until nP) xNew[j] = (x[j] + dx[j]).coerceIn(lb[j], ub[j])
				problem.postProject(xNew)

				var stepNorm2 = 0.0
				var xNorm2 = 0.0
				for (j in 0 until nP) {
					val sv = xNew[j] - x[j]
					stepVec[j] = sv
					stepNorm2 += sv * sv
					xNorm2 += x[j] * x[j]
				}
				var stepNorm = sqrt(stepNorm2)
				if (stepNorm < xtol * (1.0 + sqrt(xNorm2))) {
					return Pair(xNew.copyOf(), nfev)
				}
				val costNew = problem.evalCost(xNew)
				nfev++
				if (costNew < cost) {
					val costPrev = cost
					val xPrev = x.copyOf()
					var relImpr = (costPrev - costNew) / max(1.0, costPrev)
					System.arraycopy(xNew, 0, x, 0, nP)
					cost = costNew
					lam = max(lam * 0.35, 1e-8)
					accepted = true

					// Collinear Aitken acceleration (orthogonal-invariant, strictly-descent)
					val pd = prevDx
					if (pd != null && lam <= 1e-3) {
						val nPrev = vecNorm(pd)
						if (nPrev > 1e-9 && stepNorm > 1e-7) {
							var dot = 0.0
							for (j in 0 until nP) dot += stepVec[j] * pd[j]
							val cosA = dot / (stepNorm * nPrev)
							val ratio = stepNorm / nPrev
							if (cosA > 0.95 && ratio > 0.45 && ratio < 0.96) {
								val alpha0 = min(ratio / (1.0 - ratio), 8.0)
								val nAlphas = if (alpha0 > 1.5) 2 else 1
								var jumped = false
								for (ai in 0 until nAlphas) {
									val alpha = if (ai == 0) alpha0 else 0.5 * alpha0
									for (j in 0 until nP) xEx[j] = (x[j] + alpha * stepVec[j]).coerceIn(lb[j], ub[j])
									problem.postProject(xEx)
									val costEx = problem.evalCost(xEx)
									nfev++
									if (costEx < cost) {
										relImpr = (costPrev - costEx) / max(1.0, costPrev)
										var sn2 = 0.0
										for (j in 0 until nP) {
											val d = xEx[j] - xPrev[j]
											sn2 += d * d
										}
										stepNorm = sqrt(sn2)
										System.arraycopy(xEx, 0, x, 0, nP)
										cost = costEx
										prevDx = null
										flatStreak = 0
										jumped = true
										break
									}
								}
								if (!jumped) prevDx = stepVec.copyOf()
							} else {
								prevDx = stepVec.copyOf()
							}
						} else {
							prevDx = stepVec.copyOf()
						}
					} else {
						prevDx = stepVec.copyOf()
					}

					if (ftol >= 1e-6) {
						if (relImpr < ftol) return Pair(x, nfev)
					} else {
						if (relImpr < ftol && stepNorm < 2e-5 && gInf < 5e-3) flatStreak++ else flatStreak = 0
						if (gInf < 5e-3 && ((relImpr < ftol && stepNorm < max(1e-5, 10.0 * xtol)) || relImpr < 1e-12 || flatStreak >= 3)) {
							return Pair(x, nfev)
						}
					}
					break
				}
				lam = min(lam * 4.0, 1e8)
			}
			if (!accepted) break
		}
		return Pair(x, nfev)
	}

	private fun runArmBoxedLm(
		ctx: ArmCtx,
		xInit: DoubleArray,
		loss: Int,
		fScale: Double,
		maxIter: Int,
		ftol: Double = 1e-6,
		xtol: Double = 1e-6,
	): LmResult {
		val problem = object : BoxedLmProblem {
			override val nParams: Int = ctx.nParams
			override val lb: DoubleArray = ctx.lb
			override val ub: DoubleArray = ctx.ub
			override fun postProject(x: DoubleArray) {
				if (ctx.idxGStart >= 0) clampGBoxInPlace(x, ctx.idxGStart)
			}
			override fun evalCost(x: DoubleArray): Double = evalArmTotalCost(ctx, x, loss, fScale)
			override fun evalNormalEqs(x: DoubleArray, outH: DoubleArray, outG: DoubleArray) {
				accumulateArmNormalEqs(ctx, x, loss, fScale, true, null, false, outH, outG)
			}
		}
		val (xOut, nfev) = runBoxedLmGeneric(problem, xInit, maxIter, ftol, xtol)
		return LmResult(xOut, nfev)
	}

	// -----------------------------------------------------------------------
	// Dynamic ARM_CHA Fisher drift gate (BOTH linear <= 150s AND spline_t0 > 150s)
	// -----------------------------------------------------------------------
	private fun evalLinearDriftChaGate(
		ctx: ArmCtx,
		xZero: DoubleArray,
		loss: Int,
		fScale: Double,
		maxIter: Int,
		ftol: Double,
		xtol: Double,
	): DriftGateResult {
		val nFk = ctx.nFreeK
		val d0 = ctx.idxDriftStart
		if ((ctx.effDriftMode != "linear" && ctx.effDriftMode != "spline_t0") || nFk <= 0) {
			return DriftGateResult(xZero, 0, false, 0.0, 0.0)
		}
		if (ctx.nCleanCha < 10) {
			return DriftGateResult(xZero, 0, false, 0.0, 0.0)
		}

		val sigRateRps = max((ctx.ratePriorDpm / 60.0) * DEG_TO_RAD, 1e-9)
		val hPrior = 1.0 / (sigRateRps * sigRateRps)

		val nP = ctx.nParams
		val hCha = DoubleArray(nP * nP)
		val gCha = DoubleArray(nP)
		accumulateArmNormalEqs(ctx, xZero, loss, fScale, false, null, true, hCha, gCha)

		val hChaVal = if (nFk == 1) {
			hCha[d0 * nP + d0]
		} else {
			val eRate = DoubleArray(nFk) { c -> ctx.knotT[ctx.freeCols[c]] - ctx.knotT[ctx.fixedK] }
			var acc = 0.0
			for (a in 0 until nFk) {
				for (b in 0 until nFk) {
					acc += eRate[a] * hCha[(d0 + a) * nP + (d0 + b)] * eRate[b]
				}
			}
			acc
		}
		val fisherRatio = hChaVal / max(hPrior, 1e-12)
		if (fisherRatio < DRIFT_CHA_FISHER_RATIO_MIN) {
			return DriftGateResult(xZero, 0, false, fisherRatio, 0.0)
		}

		val chaC0 = evalChaBlockCost(ctx, xZero, loss, fScale)
		val cand = runArmBoxedLm(ctx, xZero, loss, fScale, maxIter, ftol, xtol)
		val chaC1 = evalChaBlockCost(ctx, cand.xOut, loss, fScale)
		val chaDc = chaC0 - chaC1
		return if (chaDc >= DRIFT_CHA_DC_MIN) {
			DriftGateResult(cand.xOut, cand.nfev, true, fisherRatio, chaDc)
		} else {
			DriftGateResult(xZero, cand.nfev, false, fisherRatio, chaDc)
		}
	}

	// -----------------------------------------------------------------------
	// Ridge conditioning gate (l_ua <-> d_sh) & R12 local obs / pose Hessian
	// -----------------------------------------------------------------------
	private fun computeArmRidgeConditioning(ctx: ArmCtx, x: DoubleArray): DoubleArray {
		val nP = ctx.nParams
		val hData = DoubleArray(nP * nP)
		val gTmp = DoubleArray(nP)
		accumulateArmNormalEqs(ctx, x, LOSS_L2, 1.0, false, null, false, hData, gTmp)

		if (!ctx.lockBones && !ctx.gateShouldersDistance) {
			val t0 = ctx.idxLUa
			val t1 = ctx.idxDSh
			val others = IntArray(nP - 2)
			var oi = 0
			for (j in 0 until nP) {
				if (j != t0 && j != t1) others[oi++] = j
			}
			val hEff = DoubleArray(4)
			hEff[0] = hData[t0 * nP + t0]
			hEff[1] = hData[t0 * nP + t1]
			hEff[2] = hData[t1 * nP + t0]
			hEff[3] = hData[t1 * nP + t1]
			if (oi > 0) {
				val hBB = DoubleArray(oi * oi)
				for (a in 0 until oi) {
					for (b in 0 until oi) hBB[a * oi + b] = hData[others[a] * nP + others[b]]
					hBB[a * oi + a] += 1e-6
				}
				val lBB = DoubleArray(oi * oi)
				val rhs0 = DoubleArray(oi) { a -> hData[t0 * nP + others[a]] }
				val rhs1 = DoubleArray(oi) { a -> hData[t1 * nP + others[a]] }
				val sol0 = DoubleArray(oi)
				val sol1 = DoubleArray(oi)
				if (IkMath.choleskyFactorSpdInPlace(oi, hBB, lBB, 1e-12, false) &&
					IkMath.solveFromCholeskyInPlace(oi, lBB, rhs0, sol0) &&
					IkMath.solveFromCholeskyInPlace(oi, lBB, rhs1, sol1)
				) {
					var s00 = 0.0
					var s01 = 0.0
					var s11 = 0.0
					for (a in 0 until oi) {
						s00 += rhs0[a] * sol0[a]
						s01 += rhs0[a] * sol1[a]
						s11 += rhs1[a] * sol1[a]
					}
					hEff[0] -= s00
					hEff[1] -= s01
					hEff[2] -= s01
					hEff[3] -= s11
				}
			}
			val cm2 = 0.01 * 0.01
			val hCm = doubleArrayOf(
				hEff[0] * cm2,
				0.5 * (hEff[1] + hEff[2]) * cm2,
				0.5 * (hEff[1] + hEff[2]) * cm2,
				hEff[3] * cm2,
			)
			val eigs = DoubleArray(2)
			IkMath.cyclicJacobiSymmetric(2, hCm, 0, eigs, DoubleArray(4), null, true)
			val svMin = sqrt(max(0.0, eigs[0]))
			val svMax = sqrt(max(0.0, eigs[1]))
			val cond = if (svMin > 1e-12) svMax / svMin else 999.0
			return doubleArrayOf(cond, svMin)
		}

		// AM or already-gated mode: pose + g correlation conditioning
		val pCols = if (ctx.idxGStart >= 0) {
			intArrayOf(ctx.idxPhi, ctx.idxDy, ctx.idxGStart, ctx.idxGStart + 1, ctx.idxGStart + 2)
		} else {
			intArrayOf(ctx.idxPhi, ctx.idxDy)
		}
		val m = pCols.size
		val dScale = DoubleArray(m) { i -> sqrt(max(hData[pCols[i] * nP + pCols[i]], 1e-12)) }
		val hn = DoubleArray(m * m)
		for (i in 0 until m) {
			for (j in 0 until m) {
				hn[i * m + j] = 0.5 * (hData[pCols[i] * nP + pCols[j]] + hData[pCols[j] * nP + pCols[i]]) / (dScale[i] * dScale[j])
			}
		}
		val eigs = DoubleArray(m)
		IkMath.cyclicJacobiSymmetric(m, hn, 0, eigs, DoubleArray(m * m), null, true)
		val svMin = sqrt(max(0.0, eigs[0]))
		val svMax = sqrt(max(0.0, eigs[m - 1]))
		val cond = if (svMin > 1e-12) svMax / svMin else 999.0
		return doubleArrayOf(cond, svMin)
	}

	/**
	 * Compute R12-exact Bartlett-inflated pure-data arm Hessian, local phi sigma/gamma,
	 * and Schur-marginalized 4x4 pose Hessian `hPoseFlat`.
	 */
	private class ArmLocalObs(
		val localSigDeg: Double,
		val localGamma: Double,
		val hPoseFlat: DoubleArray,
		val r9ChestYawInfo: Double,
	)

	private fun computeArmLocalObsAndPoseHessian(
		ctx: ArmCtx,
		x: DoubleArray,
	): ArmLocalObs {
		val corrN = max(1, (EFF_CORR_TIME_S / max(ctx.dtS, 1e-6)).roundToInt())
		val nDec = (ctx.mG + corrN - 1) / corrN
		val posDim = if (ctx.useVarproGrip) 3 else 1
		val posDec = DoubleArray(nDec * posDim)
		val plDec = DoubleArray(nDec)
		val chaDec = DoubleArray(nDec * 3)
		val carDec = DoubleArray(nDec)

		val p = ArmFrameParams()
		fillFrameParams(ctx, x, p)
		val r8Buf = DoubleArray(8)
		val scratch = DoubleArray(18)
		val chaBuf = ChaFrameBuf()
		var di = 0
		var k = 0
		while (k < ctx.mG && di < nDec) {
			val dpsi = evalDriftAtFrame(ctx, x, k)
			evalArmFrameRawResiduals(ctx, k, p, dpsi, r8Buf, scratch, chaBuf)
			if (posDim == 3) {
				posDec[di * 3] = r8Buf[0]
				posDec[di * 3 + 1] = r8Buf[1]
				posDec[di * 3 + 2] = r8Buf[2]
			} else {
				posDec[di] = r8Buf[0]
			}
			plDec[di] = r8Buf[3]
			chaDec[di * 3] = r8Buf[4]
			chaDec[di * 3 + 1] = r8Buf[5]
			chaDec[di * 3 + 2] = r8Buf[6]
			carDec[di] = r8Buf[7]
			di++
			k += corrN
		}

		val gPos = bartlettLag2InflationLocal(posDec, di, 1.0, 12.0)
		val gPl = bartlettLag2InflationLocal(plDec, di, 1.0, 12.0)
		val gCha = if (ctx.nCleanCha > 0) bartlettLag2InflationLocal(chaDec, di, 1.0, 12.0) else 1.0
		val gCar = if (ctx.useLaidigCarry) bartlettLag2InflationLocal(carDec, di, 1.0, 12.0) else 1.0
		val chW = doubleArrayOf(1.0 / gPos, 1.0 / gPl, 1.0 / gCha, 1.0 / gCar)

		val nP = ctx.nParams
		val hArm = DoubleArray(nP * nP)
		val gTmp = DoubleArray(nP)
		accumulateArmNormalEqs(ctx, x, LOSS_L2, 1.0, false, chW, false, hArm, gTmp)
		for (i in 0 until nP) {
			for (j in i + 1 until nP) {
				val v = 0.5 * (hArm[i * nP + j] + hArm[j * nP + i])
				hArm[i * nP + j] = v
				hArm[j * nP + i] = v
			}
		}

		val pinned = BooleanArray(nP) { j -> (ctx.ub[j] - ctx.lb[j]) <= 1e-12 }
		val infoPhi = schurScalarInfo(hArm, nP, ctx.idxPhi, pinned, 1e-7)
		val varRef = REF_MOUNT_SIGMA_RAD * REF_MOUNT_SIGMA_RAD
		val sigDeg: Double
		val gamma: Double
		if (infoPhi > 1e-12) {
			val varPhi = 1.0 / infoPhi
			sigDeg = sqrt(varPhi) * RAD_TO_DEG
			gamma = (1.0 - min(varPhi, varRef) / varRef).coerceIn(0.0, 1.0)
		} else {
			sigDeg = 999.0
			gamma = 0.0
		}

		// Schur-marginalized 4x4 pose block [phi, dy, dx, dz] for R12
		val hPose = computeSchurBlock4x4(hArm, nP, pinned, 1e-7)
		val r9ChInfo = computeArmR9ChestYawInfo(ctx, x, hArm, pinned, chW)
		return ArmLocalObs(sigDeg, gamma, hPose, r9ChInfo)
	}

	/**
	 * Streaming pure-data R9 shoulder-axis CHEST yaw Fisher (`r12_strap_offsets_obs.py:1003-1028`).
	 * Perturbs `R_ch_G` and `K_ch_w_15` by right-multiplication with `R_y(-/+eps)` (`eps = 1e-5` rad)
	 * and Schur-marginalizes all free arm parameters against the Bartlett-inflated `hArm`.
	 */
	private fun computeArmR9ChestYawInfo(
		ctx: ArmCtx,
		x: DoubleArray,
		hArm: DoubleArray,
		armPinned: BooleanArray,
		chW: DoubleArray,
	): Double {
		if (ctx.mG < MIN_CLEAN_FRAMES) return 0.0
		val nP = ctx.nParams
		val eps = 1e-5
		val inv2Eps = 0.5 / eps
		val ce = cos(eps)
		val se = sin(eps)
		val p0 = ArmFrameParams()
		fillFrameParams(ctx, x, p0)
		val rrD = ArmRRightDerivs()
		fillRRightDerivs(ctx, p0, rrD)
		val w = createAnalyticWork(ctx)
		val nBaseAct = fillBaseActiveCols(ctx, w)
		val dStart = ctx.idxDriftStart
		val hAugSize = nP + 1
		val h00Buf = DoubleArray(1)
		val h0j = DoubleArray(nP)
		val rChP = DoubleArray(8)
		val rChM = DoubleArray(8)
		val jCh = DoubleArray(8)
		val rUaScratch = DoubleArray(18)
		val scDelta = DoubleArray(3)
		val rShBuf = DoubleArray(3)
		val rowW = doubleArrayOf(chW[0], chW[0], chW[0], chW[1], chW[2], chW[2], chW[2], chW[3])

		for (k in 0 until ctx.mG) {
			val dpsi = evalDriftAtFrame(ctx, x, k)
			w.jFrame.fill(0.0)
			evalArmFrameResAndJac(ctx, k, p0, rrD, dpsi, w)
			var nAct = nBaseAct
			if (w.anyDrift) {
				fillDriftBasisRow(ctx, ctx.tG[k], w.bRow)
				for (c in 0 until ctx.nFreeK) {
					val col = dStart + c
					if ((ctx.ub[col] - ctx.lb[col]) <= 1e-12) continue
					val bc = -w.bRow[c]
					if (abs(bc) <= 1e-15) continue
					for (row in 0 until 8) w.jFrame[row * nP + col] = w.dAng[row] * bc
					w.actCols[nAct++] = col
				}
			}
			// Evaluate residuals at perturbed R_ch_p = R_ch * R_y(-eps) and R_ch_m = R_ch * R_y(+eps)
			evalArmFrameWithChestYawPert(ctx, k, p0, dpsi, ce, -se, rChP, rUaScratch, scDelta, rShBuf, w.chaBuf)
			evalArmFrameWithChestYawPert(ctx, k, p0, dpsi, ce, +se, rChM, rUaScratch, scDelta, rShBuf, w.chaBuf)
			for (row in 0 until 8) {
				val wr = rowW[row]
				if (wr <= 0.0) continue
				val jv = (rChP[row] - rChM[row]) * inv2Eps
				jCh[row] = jv
				if (jv == 0.0) continue
				h00Buf[0] += wr * jv * jv
				val rOff = row * nP
				val wjv = wr * jv
				for (ai in 0 until nAct) {
					val ci = w.actCols[ai]
					val jj = w.jFrame[rOff + ci]
					if (jj != 0.0) h0j[ci] += wjv * jj
				}
			}
		}
		val h00 = h00Buf[0]
		if (!h00.isFinite() || h00 <= 1e-10) return 0.0
		val hAug = DoubleArray(hAugSize * hAugSize)
		hAug[0] = h00
		for (j in 0 until nP) {
			hAug[j + 1] = h0j[j]
			hAug[(j + 1) * hAugSize] = h0j[j]
			val srcOff = j * nP
			val dstOff = (j + 1) * hAugSize + 1
			for (c in 0 until nP) hAug[dstOff + c] = hArm[srcOff + c]
		}
		val augPinned = BooleanArray(hAugSize)
		for (j in 0 until nP) augPinned[j + 1] = armPinned[j]
		val info = schurScalarInfo(hAug, hAugSize, 0, augPinned, 1e-7)
		return if (info.isFinite() && info > 0.0) info else 0.0
	}

	private fun evalArmFrameWithChestYawPert(
		ctx: ArmCtx,
		k: Int,
		p: ArmFrameParams,
		dpsi: Double,
		ce: Double,
		se: Double,
		out8: DoubleArray,
		scratch18: DoubleArray,
		scDelta: DoubleArray,
		rChXBuf: DoubleArray,
		chaBuf: ChaFrameBuf,
	) {
		val ang = p.phi - dpsi
		computeRUaAndLag(ctx, k, p, ang, scratch18, scDelta)
		val uUaX = scDelta[0]
		val uUaY = scDelta[1]
		val uUaZ = scDelta[2]
		val zX = scratch18[2]
		val zY = scratch18[5]
		val zZ = scratch18[8]
		val t = ctx.idxG[k]
		// Column 0 of (R_ch @ R_y(da)): c * col0 - s * col2 (for row-major R_y: [c,0,s; 0,1,0; -s,0,c])
		rChXBuf[0] = ce * ctx.fk.rCh[0][t] - se * ctx.fk.rCh[2][t]
		rChXBuf[1] = ce * ctx.fk.rCh[3][t] - se * ctx.fk.rCh[5][t]
		rChXBuf[2] = ce * ctx.fk.rCh[6][t] - se * ctx.fk.rCh[8][t]
		evalScurveDeltaAt(ctx, k, uUaX, uUaY, uUaZ, p.cUpAbd, p.cInAbd, p.cBkAbd, p.cUpFlx, scDelta)
		val pShX = ctx.fk.pNeckX[t] + p.shVecX * rChXBuf[0] + p.shVecY * ctx.fk.uChYX[t] + p.shVecZ * ctx.fk.uChZX[t]
		val pShY = ctx.fk.pNeckY[t] + p.shVecX * rChXBuf[1] + p.shVecY * ctx.fk.uChYY[t] + p.shVecZ * ctx.fk.uChZY[t]
		val pShZ = ctx.fk.pNeckZ[t] + p.shVecX * rChXBuf[2] + p.shVecY * ctx.fk.uChYZ[t] + p.shVecZ * ctx.fk.uChZZ[t]
		val pElX = pShX + scDelta[0] - p.lUa * uUaX
		val pElY = pShY + scDelta[1] - p.lUa * uUaY
		val pElZ = pShZ + scDelta[2] - p.lUa * uUaZ
		val swPos = ctx.sqrtWG[k] * ctx.wElevG[k] * ctx.posScale
		val fx = ctx.pCtrlX[k] - pElX
		val fy = ctx.pCtrlY[k] - pElY
		val fz = ctx.pCtrlZ[k] - pElZ
		val fn = max(sqrt(fx * fx + fy * fy + fz * fz), 1e-9)
		val fhx = fx / fn
		val fhy = fy / fn
		val fhz = fz / fn
		if (ctx.useVarproGrip) {
			val scPos = swPos / SIG_EL_CLOSURE_M
			val pCtrlElX = ctx.pCtrlX[k] + ctx.rCtrl[0][k] * p.gx + ctx.rCtrl[1][k] * p.gy + ctx.rCtrl[2][k] * p.gz
			val pCtrlElY = ctx.pCtrlY[k] + ctx.rCtrl[3][k] * p.gx + ctx.rCtrl[4][k] * p.gy + ctx.rCtrl[5][k] * p.gz
			val pCtrlElZ = ctx.pCtrlZ[k] + ctx.rCtrl[6][k] * p.gx + ctx.rCtrl[7][k] * p.gy + ctx.rCtrl[8][k] * p.gz
			out8[0] = (pElX - pCtrlElX) * scPos
			out8[1] = (pElY - pCtrlElY) * scPos
			out8[2] = (pElZ - pCtrlElZ) * scPos
		} else {
			val dEffCtrl = hypot(ctx.ancLLa + V2_FALLBACK_HAND_Z, V2_FALLBACK_HAND_Y)
			out8[0] = (fn - dEffCtrl) * (swPos / SIG_DIST_FALLBACK_M)
			out8[1] = 0.0
			out8[2] = 0.0
		}
		val wBend = ctx.wBendG[k]
		val fwdDot = (-zX) * fhx + (-zY) * fhy + (-zZ) * fhz
		out8[3] = if (wBend > 0.0 && fwdDot < 0.0) (-fwdDot) * (wBend / SIG_FWD_BASE) else 0.0
		val chaSrc = ctx.chaSrc
		if (ctx.nCleanCha > 0 && ctx.okChaG[k] && chaSrc != null) {
			fillChaKinematicsAt(chaSrc, t, chaBuf)
			val ca = cos(ang)
			val sa = sin(ang)
			val scCha = ctx.sqrtWGNosq[k] / SIG_CHA_MPS2
			// (K_ch @ R_y(da)) @ shVec = K_ch @ (R_y(da) @ shVec)
			val sx = ce * p.shVecX + se * p.shVecZ
			val sy = p.shVecY
			val sz = -se * p.shVecX + ce * p.shVecZ
			val aShX = chaBuf.aNeckX + chaBuf.kChW[0] * sx + chaBuf.kChW[1] * sy + chaBuf.kChW[2] * sz
			val aShY = chaBuf.aNeckY + chaBuf.kChW[3] * sx + chaBuf.kChW[4] * sy + chaBuf.kChW[5] * sz
			val aShZ = chaBuf.aNeckZ + chaBuf.kChW[6] * sx + chaBuf.kChW[7] * sy + chaBuf.kChW[8] * sz
			val aRtX = chaBuf.ktUa[0] * p.uaRtX + chaBuf.ktUa[1] * p.uaRtY + chaBuf.ktUa[2] * p.uaRtZ
			val aRtY = chaBuf.ktUa[3] * p.uaRtX + chaBuf.ktUa[4] * p.uaRtY + chaBuf.ktUa[5] * p.uaRtZ
			val aRtZ = chaBuf.ktUa[6] * p.uaRtX + chaBuf.ktUa[7] * p.uaRtY + chaBuf.ktUa[8] * p.uaRtZ
			val aElCtrlX = if (ctx.useVarproGrip) chaBuf.aCtrlX + chaBuf.kCtrl[0] * p.gx + chaBuf.kCtrl[1] * p.gy + chaBuf.kCtrl[2] * p.gz else chaBuf.aCtrlX
			val aElCtrlY = if (ctx.useVarproGrip) chaBuf.aCtrlY + chaBuf.kCtrl[3] * p.gx + chaBuf.kCtrl[4] * p.gy + chaBuf.kCtrl[5] * p.gz else chaBuf.aCtrlY
			val aElCtrlZ = if (ctx.useVarproGrip) chaBuf.aCtrlZ + chaBuf.kCtrl[6] * p.gx + chaBuf.kCtrl[7] * p.gy + chaBuf.kCtrl[8] * p.gz else chaBuf.aCtrlZ
			out8[4] = (aShX - p.lUa * (ca * aRtX + sa * aRtZ) - aElCtrlX) * scCha
			out8[5] = (aShY - p.lUa * aRtY - aElCtrlY) * scCha
			out8[6] = (aShZ - p.lUa * (-sa * aRtX + ca * aRtZ) - aElCtrlZ) * scCha
		} else {
			out8[4] = 0.0
			out8[5] = 0.0
			out8[6] = 0.0
		}
		if (ctx.useLaidigCarry && ctx.okOmegaG[k] && ctx.wCarryG[k] > 0.0) {
			val ca = cos(ang)
			val sa = sin(ang)
			val dwx = (ca * ctx.wUaX[k] + sa * ctx.wUaZ[k]) - ctx.wCtrlX[k]
			val dwy = ctx.wUaY[k].toDouble() - ctx.wCtrlY[k].toDouble()
			val dwz = (-sa * ctx.wUaX[k] + ca * ctx.wUaZ[k]) - ctx.wCtrlZ[k]
			out8[7] = evalArmCarryRawFrame(ctx, k, uUaX, uUaY, uUaZ, dwx, dwy, dwz, p.gx, p.gy, p.gz, fhx, fhy, fhz) * ctx.wCarryG[k]
		} else {
			out8[7] = 0.0
		}
	}

	private fun schurScalarInfo(
		h: DoubleArray,
		n: Int,
		aIdx: Int,
		pinned: BooleanArray,
		ridge: Double,
	): Double {
		if (n <= 0 || aIdx !in 0 until n) return 0.0
		if (pinned[aIdx]) return Double.POSITIVE_INFINITY
		val hAa = h[aIdx * n + aIdx]
		if (!hAa.isFinite() || hAa <= 1e-10) return 0.0
		val bIdx = IntArray(n)
		var nb = 0
		for (j in 0 until n) {
			if (j != aIdx && !pinned[j]) {
				val d = h[j * n + j]
				if (d.isFinite() && d > 1e-10) bIdx[nb++] = j
			}
		}
		if (nb == 0) return hAa
		val invSqrt = DoubleArray(nb) { i -> 1.0 / sqrt(max(h[bIdx[i] * n + bIdx[i]], 1e-30)) }
		val hn = DoubleArray(nb * nb)
		val gn = DoubleArray(nb)
		for (i in 0 until nb) {
			val bi = bIdx[i]
			gn[i] = h[aIdx * n + bi] * invSqrt[i]
			for (j in 0 until nb) {
				val bj = bIdx[j]
				hn[i * nb + j] = 0.5 * (h[bi * n + bj] + h[bj * n + bi]) * invSqrt[i] * invSqrt[j]
			}
			hn[i * nb + i] += ridge
		}
		val sol = DoubleArray(nb)
		val lMat = DoubleArray(nb * nb)
		val info: Double
		if (IkMath.solveSpdCholeskyInPlace(nb, hn, gn, sol, lMat, 1e-15, true)) {
			var dot = 0.0
			for (i in 0 until nb) dot += gn[i] * sol[i]
			info = hAa - dot
		} else {
			for (i in 0 until nb) hn[i * nb + i] -= ridge
			val eigs = DoubleArray(nb)
			val vecs = DoubleArray(nb * nb)
			IkMath.cyclicJacobiSymmetric(nb, hn, 0, eigs, DoubleArray(nb * nb), vecs, true)
			var maxAbs = 0.0
			for (i in 0 until nb) maxAbs = max(maxAbs, abs(eigs[i]))
			val tol = max(1e-8, 1e-10 * maxAbs)
			var sum = 0.0
			for (c in 0 until nb) {
				if (eigs[c] > tol) {
					var pr = 0.0
					for (r in 0 until nb) pr += vecs[r * nb + c] * gn[r]
					sum += (pr * pr) / eigs[c]
				}
			}
			info = hAa - sum
		}
		return if (info.isFinite() && info > 0.0) info else 0.0
	}

	private fun computeSchurBlock4x4(
		h: DoubleArray,
		n: Int,
		pinned: BooleanArray,
		ridge: Double,
	): DoubleArray {
		val out = DoubleArray(16)
		for (r in 0 until 4) {
			for (c in 0 until 4) out[r * 4 + c] = h[r * n + c]
		}
		val bIdx = IntArray(n)
		var nb = 0
		for (j in 4 until n) {
			if (!pinned[j]) {
				val d = h[j * n + j]
				if (d.isFinite() && d > 1e-10) bIdx[nb++] = j
			}
		}
		if (nb == 0) return out
		val invSqrt = DoubleArray(nb) { i -> 1.0 / sqrt(max(h[bIdx[i] * n + bIdx[i]], 1e-30)) }
		val hn = DoubleArray(nb * nb)
		for (i in 0 until nb) {
			val bi = bIdx[i]
			for (j in 0 until nb) {
				val bj = bIdx[j]
				hn[i * nb + j] = 0.5 * (h[bi * n + bj] + h[bj * n + bi]) * invSqrt[i] * invSqrt[j]
			}
			hn[i * nb + i] += ridge
		}
		val lMat = DoubleArray(nb * nb)
		if (!IkMath.choleskyFactorSpdInPlace(nb, hn, lMat, 1e-15, true)) return out
		val gn = Array(4) { r -> DoubleArray(nb) { i -> h[r * n + bIdx[i]] * invSqrt[i] } }
		val zn = Array(4) { DoubleArray(nb) }
		for (r in 0 until 4) {
			if (!IkMath.solveFromCholeskyInPlace(nb, lMat, gn[r], zn[r])) return out
		}
		for (r in 0 until 4) {
			for (c in r until 4) {
				var dot = 0.0
				for (i in 0 until nb) dot += gn[r][i] * zn[c][i]
				val v = out[r * 4 + c] - dot
				out[r * 4 + c] = v
				out[c * 4 + r] = v
			}
		}
		return out
	}

	private fun bartlettLag2InflationLocal(res: DoubleArray, nTime: Int, lo: Double, hi: Double): Double {
		if (nTime < 4 || res.isEmpty() || res.size % nTime != 0) return lo
		val dim = res.size / nTime
		val actIdx = IntArray(nTime)
		var nAct = 0
		var meanSq = 0.0
		for (t in 0 until nTime) {
			var rowSq = 0.0
			var fin = true
			for (c in 0 until dim) {
				val v = res[t * dim + c]
				if (!v.isFinite()) {
					fin = false
					break
				}
				rowSq += v * v
			}
			if (fin && rowSq > 1e-24) {
				actIdx[nAct++] = t
				meanSq += rowSq
			}
		}
		if (nAct < 4) return lo
		meanSq /= (nAct * dim).toDouble()
		if (meanSq <= 1e-24) return lo
		var c1 = 0.0
		var n1 = 0
		var c2 = 0.0
		var n2 = 0
		for (i in 0 until nAct - 1) {
			val t0 = actIdx[i]
			val t1 = actIdx[i + 1]
			if (t1 == t0 + 1) {
				for (c in 0 until dim) c1 += res[t0 * dim + c] * res[t1 * dim + c]
				n1 += dim
			}
		}
		for (i in 0 until nAct - 2) {
			val t0 = actIdx[i]
			val t2 = actIdx[i + 2]
			if (t2 == t0 + 2) {
				for (c in 0 until dim) c2 += res[t0 * dim + c] * res[t2 * dim + c]
				n2 += dim
			}
		}
		val r1 = if (n1 > 0) ((c1 / n1.toDouble()) / meanSq).coerceIn(0.0, 0.99) else 0.0
		val r2 = if (n2 > 0) ((c2 / n2.toDouble()) / meanSq).coerceIn(0.0, 0.99) else 0.0
		return (1.0 + 2.0 * ((2.0 / 3.0) * r1 + (1.0 / 3.0) * r2)).coerceIn(lo, hi)
	}

	// -----------------------------------------------------------------------
	// 2-Pass Decoupled Single-Arm Solver (exact pos_scale = 1.0 final polish)
	// -----------------------------------------------------------------------
	private fun solveSingleArmBundle(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		r8: CalibV34BodyResult,
		armBand: CalibV34BandCopy,
		fk: BodyFkForArms,
		config: CalibV34Config,
		segmentMask: CalibV34SegmentMask,
		side: Int,
		initSingle: CalibV34ArmSingleResult?,
		maxNfev: Int,
		shoulderEvidence: CalibV34ShoulderInertia.FullEvidence? = null,
		ctrlFaultKeep: BooleanArray? = null,
		ctrlFaultFlagged: Int = 0,
	): SolvedArmBundle {
		checkCalculation()
		val tStartNs = System.nanoTime()
		val mode = if (config.calibratedBonesM != null) "auto_mount" else "fts"
		val ctxRes = buildArmContext(
			precond, polarity, regimes, balance, r8, armBand, fk, config, segmentMask,
			side = side, initSingle = initSingle, gateShouldersDistance = false,
			shoulderEvidence = shoulderEvidence,
			ctrlFaultKeep = ctrlFaultKeep, ctrlFaultFlagged = ctrlFaultFlagged,
		)
		val ctx = ctxRes.ctx ?: return SolvedArmBundle(
			result = emptyArmResult(side, mode, ctxRes.reason, (System.nanoTime() - tStartNs) * 1e-9),
			ctx = null,
			xOpt = null,
			driftAccepted = false,
			chaFisherRatio = 0.0,
			chaDc = 0.0,
			ridgeGated = false,
			driftLockedZero = false,
		)

		var xCur = ctx.x0.copyOf()
		updateArmFrozenWeights(ctx, xCur)
		if (ctx.effDriftMode == "spline_t0") {
			ctx.segLowInfo = computeArmSegLowInfo(ctx)
		}

		val itA = max(15, maxNfev)
		val itB = max(10, maxNfev / 2)
		var totalNfev = 0
		var driftAccepted = false
		var chaFisherRatio = 0.0
		var chaDc = 0.0
		var ridgeGated = false
		var condNum = Double.NaN
		var svMin = Double.NaN

		val baseLb = ctx.lb.copyOf()
		val baseUb = ctx.ub.copyOf()
		val boneCols = if (!ctx.lockBones) {
			intArrayOf(
				ctx.idxLUa, ctx.idxWSh, ctx.idxDSh, ctx.idxKSta, ctx.idxSZ,
				ctx.idxScStart, ctx.idxScStart + 1, ctx.idxScStart + 2, ctx.idxScStart + 3,
			)
		} else {
			IntArray(0)
		}
		val poseCols = intArrayOf(ctx.idxPhi, ctx.idxDy, ctx.idxDx, ctx.idxDz)
		val driftCols = IntArray(ctx.nFreeK) { c -> ctx.idxDriftStart + c }
		val p1PosScale = if (ctx.nCleanCha >= 10) PASS1_POS_SCALE else 1.0
		val useLinearGate = (ctx.effDriftMode == "linear" || ctx.effDriftMode == "spline_t0") && ctx.nFreeK > 0
		var driftLockedZero = false
		var prevP1Phi = xCur[ctx.idxPhi]
		var prevP1Dy = xCur[ctx.idxDy]

		for (outer in 0 until DECOUPLED_MAX_OUTER) {
			// --- Pass 1: Dynamic Azimuth & Grip (bones/STA pinned; dy stays free matching r9_arms_solve.py:3269-3274) ---
			restoreBounds(ctx, baseLb, baseUb, driftCols, driftLockedZero)
			pinCols(ctx, baseLb, baseUb, boneCols, xCur)
			if (useLinearGate && (outer == 0 || driftLockedZero)) {
				for (c in driftCols) {
					xCur[c] = 0.0
					ctx.lb[c] = 0.0
					ctx.ub[c] = 0.0
				}
			}

			val xP1: DoubleArray
			val nf1: Int
			if (outer == 0) {
				ctx.posScale = p1PosScale
				val p1Tol = if (p1PosScale < 1.0) 1e-6 else 1e-8
				updateArmFrozenWeights(ctx, xCur)
				val res1a = runArmBoxedLm(ctx, xCur, LOSS_SOFT_L1, 2.0, itA, 1e-6, 1e-6)
				updateArmFrozenWeights(ctx, res1a.xOut)
				val res1b = runArmBoxedLm(ctx, res1a.xOut, LOSS_CAUCHY, 2.5, itB, p1Tol, p1Tol)
				var xCand = res1b.xOut
				var nfSum = res1a.nfev + res1b.nfev

				if (useLinearGate) {
					for (c in driftCols) {
						ctx.lb[c] = baseLb[c]
						ctx.ub[c] = baseUb[c]
					}
					val gRes = evalLinearDriftChaGate(ctx, xCand, LOSS_CAUCHY, 2.5, itB, p1Tol, p1Tol)
					xCand = gRes.xOut
					nfSum += gRes.nfev
					driftAccepted = gRes.accepted
					chaFisherRatio = gRes.fisherRatio
					chaDc = gRes.chaDc
					driftLockedZero = !driftAccepted
					if (driftLockedZero) {
						for (c in driftCols) xCand[c] = 0.0
					}
				}
				xP1 = xCand
				nf1 = nfSum
			} else {
				ctx.posScale = 1.0
				updateArmFrozenWeights(ctx, xCur)
				val res1 = runArmBoxedLm(ctx, xCur, LOSS_CAUCHY, 2.5, itB, 1e-8, 1e-8)
				xP1 = res1.xOut
				nf1 = res1.nfev
			}

			totalNfev += nf1
			val dPhiDeg = if (outer > 0) abs(IkMath.wrapRad(xP1[ctx.idxPhi] - prevP1Phi)) * RAD_TO_DEG else 0.0
			val dDyDeg = if (outer > 0) abs(IkMath.wrapRad(xP1[ctx.idxDy] - prevP1Dy)) * RAD_TO_DEG else 0.0
			prevP1Phi = xP1[ctx.idxPhi]
			prevP1Dy = xP1[ctx.idxDy]
			xCur = xP1
			ctx.posScale = 1.0
			// Direct anatomical elbow-hinge mounting M2 = (u_ua_shaft, h_pcb)
			xCur = applyM2HingeTwist(ctx, xCur)

			if (ctx.lockBones) {
				val twistLocked = ctx.mountTwistSource == "hinge_m2" || ctx.mountTwistSource == "calm_hang_fallback"
				if (p1PosScale < 1.0 || twistLocked) {
					val pol = runPosePolish(ctx, xCur, baseLb, baseUb, boneCols, driftCols, driftLockedZero, itB)
					xCur = pol.xOut
					totalNfev += pol.nfev
				}
				break
			}

			// --- Pass 2: Rigid-Shoulder Bones & STA (pose/drift pinned) ---
			if (outer == 0) {
				gateUnexcitedScurve(ctx, xCur, baseLb, baseUb)
			}
			val b0 = xCur[ctx.idxLUa]
			val b1 = xCur[ctx.idxWSh]
			val b2 = xCur[ctx.idxDSh]
			val b3 = xCur[ctx.idxKSta]
			restoreBounds(ctx, baseLb, baseUb, driftCols, driftLockedZero)
			pinCols(ctx, baseLb, baseUb, poseCols, xCur)
			pinCols(ctx, baseLb, baseUb, driftCols, xCur)
			ctx.posScale = 1.0
			updateArmFrozenWeights(ctx, xCur)
			val res2 = runArmBoxedLm(ctx, xCur, LOSS_CAUCHY, 2.5, itB, 1e-8, 1e-8)
			totalNfev += res2.nfev
			xCur = res2.xOut

			if (outer == 0) {
				restoreBounds(ctx, baseLb, baseUb, driftCols, driftLockedZero)
				updateArmFrozenWeights(ctx, xCur)
				val cs = computeArmRidgeConditioning(ctx, xCur)
				condNum = cs[0]
				svMin = cs[1]
				if (condNum > RIDGE_COND_THRESH || svMin < RIDGE_SV_MIN_THRESH) {
					ridgeGated = true
					val dShPin = ctx.ancDSh
					baseLb[ctx.idxDSh] = dShPin - 1e-6
					baseUb[ctx.idxDSh] = dShPin + 1e-6
					ctx.gateShouldersDistance = true
					xCur[ctx.idxDSh] = dShPin
					restoreBounds(ctx, baseLb, baseUb, driftCols, driftLockedZero)
					pinCols(ctx, baseLb, baseUb, poseCols, xCur)
					pinCols(ctx, baseLb, baseUb, driftCols, xCur)
					updateArmFrozenWeights(ctx, xCur)
					val res2g = runArmBoxedLm(ctx, xCur, LOSS_CAUCHY, 2.5, itB, 1e-8, 1e-8)
					totalNfev += res2g.nfev
					xCur = res2g.xOut
				}
			}

			val dLUaMm = abs(xCur[ctx.idxLUa] - b0) * 1000.0
			val maxDBoneMm = max(dLUaMm, max(abs(xCur[ctx.idxWSh] - b1), abs(xCur[ctx.idxDSh] - b2)) * 1000.0)
			val dKSta = abs(xCur[ctx.idxKSta] - b3)
			val bonesMoved = maxDBoneMm > 0.25 || dKSta > 1e-3

			if (outer == 0) {
				if (!ridgeGated && dLUaMm <= DECOUPLED_LUA_TOL_MM) {
					if (p1PosScale < 1.0 || bonesMoved) {
						val pol = runPosePolish(ctx, xCur, baseLb, baseUb, boneCols, driftCols, driftLockedZero, itB)
						xCur = pol.xOut
						totalNfev += pol.nfev
					}
					break
				}
			} else {
				if ((max(dPhiDeg, dDyDeg) <= DECOUPLED_PHI_TOL_DEG && dLUaMm <= DECOUPLED_LUA_TOL_MM) ||
					outer == DECOUPLED_MAX_OUTER - 1
				) {
					if (bonesMoved) {
						val pol = runPosePolish(ctx, xCur, baseLb, baseUb, boneCols, driftCols, driftLockedZero, itB)
						xCur = pol.xOut
						totalNfev += pol.nfev
					}
					break
				}
			}
		}

		restoreBounds(ctx, baseLb, baseUb, driftCols, driftLockedZero)
		pinLockedTwistDy(ctx, xCur)
		ctx.posScale = 1.0
		val xOpt = DoubleArray(ctx.nParams) { j -> xCur[j].coerceIn(ctx.lb[j], ctx.ub[j]) }
		updateArmFrozenWeights(ctx, xOpt)
		if (!condNum.isFinite()) {
			val cs = computeArmRidgeConditioning(ctx, xOpt)
			condNum = cs[0]
			svMin = cs[1]
		}
		val localObs = computeArmLocalObsAndPoseHessian(ctx, xOpt)
		val wallS = (System.nanoTime() - tStartNs) * 1e-9
		val wSrc = if (ctx.lockBones) "calibrated_bones" else "optical_only_low_obs"
		val wStatus = if (ctx.lockBones) "LOCKED" else "LOW_OBS"

		val res = summarizeArmResult(
			ctx, xOpt, driftAccepted, chaFisherRatio, chaDc,
			condNum, svMin, ridgeGated, localObs.localSigDeg, localObs.localGamma, localObs.hPoseFlat, totalNfev, wallS,
			wSrc, wStatus, localObs.r9ChestYawInfo,
		)
		return SolvedArmBundle(
			result = res,
			ctx = ctx,
			xOpt = xOpt,
			driftAccepted = driftAccepted,
			chaFisherRatio = chaFisherRatio,
			chaDc = chaDc,
			ridgeGated = ridgeGated,
			driftLockedZero = driftLockedZero,
		)
	}

	private fun pinCols(ctx: ArmCtx, baseLb: DoubleArray, baseUb: DoubleArray, cols: IntArray, vals: DoubleArray) {
		for (c in cols) {
			val v = vals[c].coerceIn(baseLb[c], baseUb[c])
			ctx.lb[c] = v
			ctx.ub[c] = v
		}
	}

	private fun restoreBounds(
		ctx: ArmCtx,
		baseLb: DoubleArray,
		baseUb: DoubleArray,
		driftCols: IntArray,
		driftLockedZero: Boolean,
	) {
		System.arraycopy(baseLb, 0, ctx.lb, 0, ctx.nParams)
		System.arraycopy(baseUb, 0, ctx.ub, 0, ctx.nParams)
		if (driftLockedZero) {
			for (c in driftCols) {
				ctx.lb[c] = 0.0
				ctx.ub[c] = 0.0
			}
		}
	}

	private fun runPosePolish(
		ctx: ArmCtx,
		xCur: DoubleArray,
		baseLb: DoubleArray,
		baseUb: DoubleArray,
		boneCols: IntArray,
		driftCols: IntArray,
		driftLockedZero: Boolean,
		maxIter: Int,
	): LmResult {
		restoreBounds(ctx, baseLb, baseUb, driftCols, driftLockedZero)
		pinCols(ctx, baseLb, baseUb, boneCols, xCur)
		val xIn = xCur.copyOf()
		pinLockedTwistDy(ctx, xIn)
		if (driftLockedZero) {
			for (c in driftCols) xIn[c] = 0.0
		}
		ctx.posScale = 1.0
		updateArmFrozenWeights(ctx, xIn)
		return runArmBoxedLm(ctx, xIn, LOSS_CAUCHY, 2.5, maxIter, 1e-8, 1e-8)
	}

	private fun pinLockedTwistDy(ctx: ArmCtx, x: DoubleArray) {
		val m2Dy = ctx.m2DyRad ?: return
		if (ctx.mountTwistSource == "hinge_m2" || ctx.mountTwistSource == "calm_hang_fallback") {
			x[ctx.idxDy] = m2Dy
			ctx.lb[ctx.idxDy] = m2Dy
			ctx.ub[ctx.idxDy] = m2Dy
		}
	}

	private class ForearmFrameWork {
		val rUa = DoubleArray(9)
		val uUa = DoubleArray(3)
		val rRaw = DoubleArray(9)
		val board = DoubleArray(9)
		val scDelta = DoubleArray(3)

		// [0]=rad, [1]=shRad, [2..4]=obs, [5..7]=mod, [8..10]=localGrip
		val out = DoubleArray(11)
	}

	private fun evalForearmFrame(
		ctx: ArmCtx,
		x: DoubleArray,
		p: ArmFrameParams,
		k: Int,
		useVarpro: Boolean,
		fw: ForearmFrameWork,
	): Boolean {
		val dpsi = evalDriftAtFrame(ctx, x, k)
		val ang = p.phi - dpsi
		if (!ang.isFinite()) return false
		computeRUaAndLag(ctx, k, p, ang, fw.rUa, fw.uUa)
		fw.scDelta[0] = 0.0
		fw.scDelta[1] = 0.0
		fw.scDelta[2] = 0.0
		evalScurveDeltaAt(
			ctx, k, fw.uUa[0], fw.uUa[1], fw.uUa[2],
			p.cUpAbd, p.cInAbd, p.cBkAbd, p.cUpFlx, fw.scDelta,
		)
		val t = ctx.idxG[k]
		val pShX = ctx.fk.pNeckX[t] + p.shVecX * ctx.fk.rCh[0][t] + p.shVecY * ctx.fk.uChYX[t] + p.shVecZ * ctx.fk.uChZX[t]
		val pShY = ctx.fk.pNeckY[t] + p.shVecX * ctx.fk.rCh[3][t] + p.shVecY * ctx.fk.uChYY[t] + p.shVecZ * ctx.fk.uChZY[t]
		val pShZ = ctx.fk.pNeckZ[t] + p.shVecX * ctx.fk.rCh[6][t] + p.shVecY * ctx.fk.uChYZ[t] + p.shVecZ * ctx.fk.uChZZ[t]
		val pElX = pShX + fw.scDelta[0] - p.lUa * fw.uUa[0]
		val pElY = pShY + fw.scDelta[1] - p.lUa * fw.uUa[1]
		val pElZ = pShZ + fw.scDelta[2] - p.lUa * fw.uUa[2]
		val wx = ctx.pCtrlX[k].toDouble()
		val wy = ctx.pCtrlY[k].toDouble()
		val wz = ctx.pCtrlZ[k].toDouble()
		if (!pShX.isFinite() ||
			!pShY.isFinite() ||
			!pShZ.isFinite() ||
			!pElX.isFinite() ||
			!pElY.isFinite() ||
			!pElZ.isFinite() ||
			!wx.isFinite() ||
			!wy.isFinite() ||
			!wz.isFinite()
		) {
			return false
		}
		val rayX = wx - pElX
		val rayY = wy - pElY
		val rayZ = wz - pElZ
		val rad = sqrt(rayX * rayX + rayY * rayY + rayZ * rayZ)
		val sx = wx - pShX
		val sy = wy - pShY
		val sz = wz - pShZ
		val shRad = sqrt(sx * sx + sy * sy + sz * sz)
		if (!rad.isFinite() || !shRad.isFinite()) return false
		fw.out[0] = rad
		fw.out[1] = shRad

		if (useVarpro) {
			val uaG = ctx.uaG
			val qx = uaG.qx[t].toDouble()
			val qy = uaG.qy[t].toDouble()
			val qz = uaG.qz[t].toDouble()
			val qw = uaG.qw[t].toDouble()
			if (!qx.isFinite() || !qy.isFinite() || !qz.isFinite() || !qw.isFinite()) return false
			IkMath.quatToMat3(qx, qy, qz, qw, fw.rRaw, 0)
			applyRotYLeft(ang, fw.rRaw, fw.board, 0)
			val b = fw.board
			for (i in 0 until 9) {
				if (!b[i].isFinite()) return false
			}
			val c0 = ctx.rCtrl[0][k].toDouble()
			val c1 = ctx.rCtrl[1][k].toDouble()
			val c2 = ctx.rCtrl[2][k].toDouble()
			val c3 = ctx.rCtrl[3][k].toDouble()
			val c4 = ctx.rCtrl[4][k].toDouble()
			val c5 = ctx.rCtrl[5][k].toDouble()
			val c6 = ctx.rCtrl[6][k].toDouble()
			val c7 = ctx.rCtrl[7][k].toDouble()
			val c8 = ctx.rCtrl[8][k].toDouble()
			if (!c0.isFinite() ||
				!c1.isFinite() ||
				!c2.isFinite() ||
				!c3.isFinite() ||
				!c4.isFinite() ||
				!c5.isFinite() ||
				!c6.isFinite() ||
				!c7.isFinite() ||
				!c8.isFinite()
			) {
				return false
			}
			val mx = -(c0 * p.gx + c1 * p.gy + c2 * p.gz)
			val my = -(c3 * p.gx + c4 * p.gy + c5 * p.gz)
			val mz = -(c6 * p.gx + c7 * p.gy + c8 * p.gz)
			// observed = board^T @ ray, modeled = board^T @ -(ctrl @ grip)
			fw.out[2] = b[0] * rayX + b[3] * rayY + b[6] * rayZ
			fw.out[3] = b[1] * rayX + b[4] * rayY + b[7] * rayZ
			fw.out[4] = b[2] * rayX + b[5] * rayY + b[8] * rayZ
			fw.out[5] = b[0] * mx + b[3] * my + b[6] * mz
			fw.out[6] = b[1] * mx + b[4] * my + b[7] * mz
			fw.out[7] = b[2] * mx + b[5] * my + b[8] * mz
			// local_grip = -(ctrl^T @ ray)
			fw.out[8] = -(c0 * rayX + c3 * rayY + c6 * rayZ)
			fw.out[9] = -(c1 * rayX + c4 * rayY + c7 * rayZ)
			fw.out[10] = -(c2 * rayX + c5 * rayY + c8 * rayZ)
			for (i in 2 until 11) {
				if (!fw.out[i].isFinite()) return false
			}
		}
		return true
	}

	private fun computeForearmEvidence(
		ctx: ArmCtx,
		x: DoubleArray,
		p: ArmFrameParams,
	): CalibV34ForearmEvidence {
		val mG = ctx.mG
		// Pass 0: count active weights, validate finiteness, and determine half-split index.
		var nUsed = 0
		var wSum = 0.0
		var nonFiniteW = false
		for (k in 0 until mG) {
			val wk = ctx.wG[k]
			if (!wk.isFinite()) {
				nonFiniteW = true
			} else if (wk > 0.0) {
				nUsed++
				wSum += wk
			}
		}
		if (nUsed < 2) {
			return CalibV34ForearmEvidence(ok = false, reason = "no_wrist_motion")
		}
		val useVarpro = ctx.useVarproGrip
		if (nonFiniteW ||
			!wSum.isFinite() ||
			wSum <= 0.0 ||
			!p.phi.isFinite() ||
			(useVarpro && (!p.gx.isFinite() || !p.gy.isFinite() || !p.gz.isFinite()))
		) {
			return CalibV34ForearmEvidence(ok = false, reason = "nonfinite_forearm_evidence")
		}
		val invWSum = 1.0 / wSum
		val split = (nUsed + 1) / 2
		val fw = ForearmFrameWork()

		// Pass 1: streaming weighted means and half-split local grip averages (O(1) heap).
		var meanR = 0.0
		var meanSr = 0.0
		var muOX = 0.0
		var muOY = 0.0
		var muOZ = 0.0
		var muMX = 0.0
		var muMY = 0.0
		var muMZ = 0.0
		var wBef = 0.0
		var gxBef = 0.0
		var gyBef = 0.0
		var gzBef = 0.0
		var wAft = 0.0
		var gxAft = 0.0
		var gyAft = 0.0
		var gzAft = 0.0
		var u = 0
		for (k in 0 until mG) {
			val wk = ctx.wG[k]
			if (wk <= 0.0) continue
			val wi = wk * invWSum
			if (!evalForearmFrame(ctx, x, p, k, useVarpro, fw)) {
				return CalibV34ForearmEvidence(ok = false, reason = "nonfinite_forearm_evidence")
			}
			meanR += wi * fw.out[0]
			meanSr += wi * fw.out[1]
			if (useVarpro) {
				muOX += wi * fw.out[2]
				muOY += wi * fw.out[3]
				muOZ += wi * fw.out[4]
				muMX += wi * fw.out[5]
				muMY += wi * fw.out[6]
				muMZ += wi * fw.out[7]
				if (u < split) {
					wBef += wi
					gxBef += wi * fw.out[8]
					gyBef += wi * fw.out[9]
					gzBef += wi * fw.out[10]
				} else {
					wAft += wi
					gxAft += wi * fw.out[8]
					gyAft += wi * fw.out[9]
					gzAft += wi * fw.out[10]
				}
			}
			u++
		}
		if (useVarpro) {
			if (!wBef.isFinite() || !wAft.isFinite() || wBef <= 0.0 || wAft <= 0.0) {
				return CalibV34ForearmEvidence(ok = false, reason = "nonfinite_forearm_evidence")
			}
			gxBef /= wBef
			gyBef /= wBef
			gzBef /= wBef
			gxAft /= wAft
			gyAft /= wAft
			gzAft /= wAft
		}

		// Pass 2: streaming weighted spreads, closure residual, and cross-half transfer.
		var radiusSpreadM2 = 0.0
		var shoulderSpreadM2 = 0.0
		var measured = 0.0
		var predicted = 0.0
		var residual = 0.0
		var transfer = 0.0
		u = 0
		for (k in 0 until mG) {
			val wk = ctx.wG[k]
			if (wk <= 0.0) continue
			val wi = wk * invWSum
			if (!evalForearmFrame(ctx, x, p, k, useVarpro, fw)) {
				return CalibV34ForearmEvidence(ok = false, reason = "nonfinite_forearm_evidence")
			}
			val dr = fw.out[0] - meanR
			val ds = fw.out[1] - meanSr
			radiusSpreadM2 += wi * dr * dr
			shoulderSpreadM2 += wi * ds * ds
			if (useVarpro) {
				val dOX = fw.out[2] - muOX
				val dOY = fw.out[3] - muOY
				val dOZ = fw.out[4] - muOZ
				measured += wi * (dOX * dOX + dOY * dOY + dOZ * dOZ)
				val dMX = fw.out[5] - muMX
				val dMY = fw.out[6] - muMY
				val dMZ = fw.out[7] - muMZ
				predicted += wi * (dMX * dMX + dMY * dMY + dMZ * dMZ)
				val rX = fw.out[2] - fw.out[5]
				val rY = fw.out[3] - fw.out[6]
				val rZ = fw.out[4] - fw.out[7]
				residual += wi * (rX * rX + rY * rY + rZ * rZ)
				val tX = if (u < split) fw.out[8] - gxAft else fw.out[8] - gxBef
				val tY = if (u < split) fw.out[9] - gyAft else fw.out[9] - gyBef
				val tZ = if (u < split) fw.out[10] - gzAft else fw.out[10] - gzBef
				transfer += wi * (tX * tX + tY * tY + tZ * tZ)
			}
			u++
		}

		// Keep position-only evidence separate. A smaller spread alone does not prove a joint.
		if (!radiusSpreadM2.isFinite() || !shoulderSpreadM2.isFinite()) {
			return CalibV34ForearmEvidence(
				ok = false,
				reason = "nonfinite_forearm_evidence",
				radiusSpreadM2 = radiusSpreadM2,
				shoulderSpreadM2 = shoulderSpreadM2,
			)
		}
		if (!useVarpro) {
			return CalibV34ForearmEvidence(
				ok = false,
				reason = "unobserved_wrist_rotation",
				radiusSpreadM2 = radiusSpreadM2,
				shoulderSpreadM2 = shoulderSpreadM2,
			)
		}
		if (!measured.isFinite() || !predicted.isFinite() || !residual.isFinite() || !transfer.isFinite()) {
			return CalibV34ForearmEvidence(
				ok = false,
				reason = "nonfinite_forearm_evidence",
				radiusSpreadM2 = radiusSpreadM2,
				shoulderSpreadM2 = shoulderSpreadM2,
				measuredM2 = measured,
				predictedM2 = predicted,
				closureM2 = residual,
				transferM2 = transfer,
			)
		}
		val supported = max(residual, transfer) < min(measured, predicted)
		return CalibV34ForearmEvidence(
			ok = supported,
			reason = if (supported) "ok" else "unresolved_forearm_motion",
			radiusSpreadM2 = radiusSpreadM2,
			shoulderSpreadM2 = shoulderSpreadM2,
			measuredM2 = measured,
			predictedM2 = predicted,
			closureM2 = residual,
			transferM2 = transfer,
		)
	}

	private fun maskFailedArm(arm: CalibV34ArmSingleResult, mode: String): CalibV34ArmSingleResult {
		if (!arm.available || arm.solved) return arm
		val masked = emptyArmResult(
			side = arm.side,
			mode = mode,
			reason = arm.reason,
			wallS = arm.wallS,
			available = true,
			forearmEvidence = arm.forearmEvidence,
			armRmsM = arm.armRmsM,
			el3dRmsM = arm.el3dRmsM,
			rStandUaYawReferenceIdx = arm.rStandUaYawReferenceIdx,
		)
		val oldEx = extrasCache[arm]
		if (oldEx != null) {
			extrasCache[masked] = ArmExtras(
				wShM = oldEx.wShM,
				dShM = oldEx.dShM,
				sZM = oldEx.sZM,
				scurveM = oldEx.scurveM,
				segLowInfo = oldEx.segLowInfo,
				mountTwistSource = oldEx.mountTwistSource,
				m2DyRad = oldEx.m2DyRad,
				shouldersWidthSource = oldEx.shouldersWidthSource,
				shouldersWidthStatus = oldEx.shouldersWidthStatus,
				shoulderEvidence = oldEx.shoulderEvidence,
				r10RawResult = arm,
			)
		}
		return masked
	}

	private fun summarizeArmResult(
		ctx: ArmCtx,
		x: DoubleArray,
		driftAccepted: Boolean,
		chaFisherRatio: Double,
		chaDc: Double,
		condNum: Double,
		svMin: Double,
		ridgeGated: Boolean,
		localSigDeg: Double,
		localGamma: Double,
		hPoseFlat: DoubleArray,
		nfev: Int,
		wallS: Double,
		shouldersWidthSource: String,
		shouldersWidthStatus: String,
		r9ChestYawInfo: Double = 0.0,
	): CalibV34ArmSingleResult {
		val p = ArmFrameParams()
		fillFrameParams(ctx, x, p)

		// Compute drift coeffs, max span (deg), and endDriftRad (final knot after bRefDrift subtraction)
		val driftCoeffs = DoubleArray(ctx.nFreeK) { c -> x[ctx.idxDriftStart + c] }
		val driftMaxSpanDeg: Double = if (!driftAccepted || ctx.nFreeK == 0) {
			0.0
		} else if (ctx.effDriftMode == "linear") {
			val spanS = if (ctx.knotT.size >= 2) abs(ctx.knotT[ctx.knotT.size - 1] - ctx.knotT[0]) else 0.0
			abs(driftCoeffs[0]) * spanS * RAD_TO_DEG
		} else {
			val full = DoubleArray(ctx.knotT.size)
			for (c in 0 until ctx.nFreeK) full[ctx.freeCols[c]] = driftCoeffs[c]
			var lo = full[0]
			var hi = full[0]
			for (v in full) {
				if (v < lo) lo = v
				if (v > hi) hi = v
			}
			(hi - lo) * RAD_TO_DEG
		}
		val endDriftRad = computeArmEndDriftRad(ctx, driftCoeffs, driftAccepted)
		val forearm = computeForearmEvidence(ctx, x, p)
		val metrics = computeArmSummaryMetrics(ctx, x, p)

		val uRt = doubleArrayOf(-p.lUa * p.uaRtX, -p.lUa * p.uaRtY, -p.lUa * p.uaRtZ)
		val uB = doubleArrayOf(0.0, -p.lUa, 0.0)
		val gOut = if (ctx.useVarproGrip) {
			doubleArrayOf(p.gx, p.gy, p.gz)
		} else {
			val dEffCtrl = hypot(ctx.ancLLa + V2_FALLBACK_HAND_Z, V2_FALLBACK_HAND_Y)
			doubleArrayOf(0.0, V2_FALLBACK_HAND_Y, dEffCtrl)
		}

		val res = CalibV34ArmSingleResult(
			side = ctx.side,
			imuSlot = ctx.imuSlot,
			solved = forearm.ok,
			mode = ctx.mode,
			reason = forearm.reason,
			phiRad = IkMath.wrapRad(p.phi),
			dyRad = IkMath.wrapRad(p.dy),
			dxRad = p.dx,
			dzRad = p.dz,
			uB = uB,
			uRt = uRt,
			lUaM = p.lUa,
			kSta = p.kSta,
			dCtrlElbow = gOut,
			driftMode = ctx.effDriftMode,
			knotT = ctx.knotT.copyOf(),
			driftCoeffs = driftCoeffs,
			driftActive = driftAccepted,
			driftMaxSpanDeg = driftMaxSpanDeg,
			chaFisherRatio = chaFisherRatio,
			chaDc = chaDc,
			el3dRmsM = metrics.el3dRmsM,
			condNumber = condNum,
			svMin = svMin,
			ridgeGated = ridgeGated,
			localSigmaDeg = localSigDeg,
			localGamma = localGamma,
			hPoseFlat = hPoseFlat,
			nfev = nfev,
			wallS = wallS,
			shouldersWidthM = p.wSh,
			shouldersDistanceM = p.dSh,
			endDriftRad = endDriftRad,
			usedVarproGrip = ctx.useVarproGrip,
			bentElbowOk = metrics.bentElbowOk,
			nCleanGeom = ctx.mG,
			armRmsM = metrics.armRmsM,
			shouldersWidthSource = shouldersWidthSource,
			shouldersWidthStatus = shouldersWidthStatus,
			c1cCalmHangUsed = ctx.c1cCalmHangUsed,
			ctrlFaultFlagged = ctx.ctrlFaultFlagged,
			r9ChestYawInfo = r9ChestYawInfo,
			rStandUa = if (ctx.c1cCalmHangUsed) ctx.rStandUa.copyOf() else null,
			available = true,
			forearmEvidence = forearm,
			rStandUaYawReferenceIdx = ctx.yawReferenceIdx,
		)
		val scOut = doubleArrayOf(p.cUpAbd, p.cInAbd, p.cBkAbd, p.cUpFlx)
		extrasCache[res] = ArmExtras(
			wShM = p.wSh,
			dShM = p.dSh,
			sZM = p.sZ,
			scurveM = scOut,
			segLowInfo = ctx.segLowInfo.copyOf(),
			mountTwistSource = ctx.mountTwistSource,
			m2DyRad = ctx.m2DyRad,
			shouldersWidthSource = shouldersWidthSource,
			shouldersWidthStatus = shouldersWidthStatus,
			shoulderEvidence = ctx.shoulderEvidence,
		)
		return res
	}

	private class ArmSummaryMetrics(
		val el3dRmsM: Double,
		val armRmsM: Double,
		val bentElbowOk: Boolean,
	)

	private fun computeArmEndDriftRad(
		ctx: ArmCtx,
		driftCoeffs: DoubleArray,
		driftAccepted: Boolean,
	): Double {
		if (!driftAccepted || ctx.nFreeK == 0 || ctx.knotT.isEmpty()) return 0.0
		if (ctx.effDriftMode == "linear") {
			return driftCoeffs[0] * (ctx.knotT[ctx.knotT.size - 1] - ctx.t0S)
		}
		var refShift = 0.0
		for (c in 0 until ctx.nFreeK) {
			if (c < ctx.bRefDrift.size) refShift += ctx.bRefDrift[c] * driftCoeffs[c]
		}
		val lastK = ctx.knotT.size - 1
		val lastVal = if (lastK == ctx.fixedK) {
			0.0
		} else {
			driftCoeffs[knotToFreeCol(lastK, ctx.fixedK)]
		}
		return lastVal - refShift
	}

	private fun computeArmSummaryMetrics(
		ctx: ArmCtx,
		x: DoubleArray,
		p: ArmFrameParams,
	): ArmSummaryMetrics {
		val r8Buf = DoubleArray(8)
		val scratch = DoubleArray(18)
		val chaBuf = ChaFrameBuf()
		val rUa = DoubleArray(9)
		val uUa = DoubleArray(3)
		val dRef = if (ctx.useVarproGrip) p.gNorm else hypot(ctx.ancLLa + V2_FALLBACK_HAND_Z, V2_FALLBACK_HAND_Y)
		var wSum = 0.0
		var wMSum = 0.0
		var err3dSum = 0.0
		var err1dSum = 0.0
		var usedFrames = 0
		var bentFrames = 0

		for (k in 0 until ctx.mG) {
			val dpsi = evalDriftAtFrame(ctx, x, k)
			evalArmFrameRawResiduals(ctx, k, p, dpsi, r8Buf, scratch, chaBuf)
			val sw = ctx.sqrtWG[k] * ctx.wElevG[k] * ctx.posScale
			val wb = sw * sw
			val ex = r8Buf[0] * SIG_EL_CLOSURE_M
			val ey = r8Buf[1] * SIG_EL_CLOSURE_M
			val ez = r8Buf[2] * SIG_EL_CLOSURE_M
			wSum += wb
			err3dSum += wb * (ex * ex + ey * ey + ez * ez)

			computeRUaAndLag(ctx, k, p, p.phi - dpsi, rUa, uUa)
			val scDelta = doubleArrayOf(0.0, 0.0, 0.0)
			evalScurveDeltaAt(ctx, k, uUa[0], uUa[1], uUa[2], p.cUpAbd, p.cInAbd, p.cBkAbd, p.cUpFlx, scDelta)
			val t = ctx.idxG[k]
			val pShX = ctx.fk.pNeckX[t] + p.shVecX * ctx.fk.rCh[0][t] + p.shVecY * ctx.fk.uChYX[t] + p.shVecZ * ctx.fk.uChZX[t]
			val pShY = ctx.fk.pNeckY[t] + p.shVecX * ctx.fk.rCh[3][t] + p.shVecY * ctx.fk.uChYY[t] + p.shVecZ * ctx.fk.uChZY[t]
			val pShZ = ctx.fk.pNeckZ[t] + p.shVecX * ctx.fk.rCh[6][t] + p.shVecY * ctx.fk.uChYZ[t] + p.shVecZ * ctx.fk.uChZZ[t]
			val fx = ctx.pCtrlX[k] - (pShX + scDelta[0] - p.lUa * uUa[0])
			val fy = ctx.pCtrlY[k] - (pShY + scDelta[1] - p.lUa * uUa[1])
			val fz = ctx.pCtrlZ[k] - (pShZ + scDelta[2] - p.lUa * uUa[2])
			val faD = sqrt(fx * fx + fy * fy + fz * fz)
			if (ctx.useVarproGrip) {
				val pElCtrlX = ctx.pCtrlX[k] + ctx.rCtrl[0][k] * p.gx + ctx.rCtrl[1][k] * p.gy + ctx.rCtrl[2][k] * p.gz
				val pElCtrlY = ctx.pCtrlY[k] + ctx.rCtrl[3][k] * p.gx + ctx.rCtrl[4][k] * p.gy + ctx.rCtrl[5][k] * p.gz
				val pElCtrlZ = ctx.pCtrlZ[k] + ctx.rCtrl[6][k] * p.gx + ctx.rCtrl[7][k] * p.gy + ctx.rCtrl[8][k] * p.gz
				val rx = pElCtrlX - pShX
				val ry = pElCtrlY - pShY
				val rz = pElCtrlZ - pShZ
				val e1d = sqrt(rx * rx + ry * ry + rz * rz) - p.lUa
				val wm = ctx.wG[k]
				wMSum += wm
				err1dSum += wm * e1d * e1d
			} else {
				val e1d = faD - dRef
				err1dSum += wb * e1d * e1d
			}

			if (ctx.wG[k] > 0.0) {
				usedFrames++
				val dotUa = if (faD > 1e-9) (fx * uUa[0] + fy * uUa[1] + fz * uUa[2]) / faD else 0.0
				val flexDeg = acos((-dotUa).coerceIn(-1.0, 1.0)) * RAD_TO_DEG
				if (flexDeg in 45.0..135.0) {
					bentFrames++
				}
			}
		}

		val el3dRmsM = if (ctx.useVarproGrip && wSum > 1e-12) sqrt(err3dSum / wSum) else Double.NaN
		val armRmsM = if (ctx.useVarproGrip) {
			if (wSum > 1e-12) sqrt(err1dSum / max(wMSum, 1e-12)) else Double.NaN
		} else {
			if (wSum > 1e-12) sqrt(err1dSum / wSum) else Double.NaN
		}
		val bentFrac = if (usedFrames > 0) bentFrames.toDouble() / usedFrames.toDouble() else 0.0
		val bentElbowOk = bentFrac >= 0.08 && bentFrames >= 15
		return ArmSummaryMetrics(el3dRmsM, armRmsM, bentElbowOk)
	}

	private fun emptyArmResult(
		side: Int,
		mode: String,
		reason: String,
		wallS: Double,
		available: Boolean = false,
		forearmEvidence: CalibV34ForearmEvidence? = null,
		armRmsM: Double = Double.NaN,
		el3dRmsM: Double = Double.NaN,
		rStandUaYawReferenceIdx: Int = -1,
	): CalibV34ArmSingleResult = CalibV34ArmSingleResult(
		side = side,
		imuSlot = if (side == 0) IMU_L_UA else IMU_R_UA,
		solved = false,
		mode = mode,
		reason = reason,
		phiRad = 0.0,
		dyRad = 0.0,
		dxRad = 0.0,
		dzRad = 0.0,
		uB = DoubleArray(3),
		uRt = DoubleArray(3),
		lUaM = Double.NaN,
		kSta = 1.0,
		dCtrlElbow = DoubleArray(3),
		driftMode = "zero",
		knotT = DoubleArray(0),
		driftCoeffs = DoubleArray(0),
		driftActive = false,
		driftMaxSpanDeg = 0.0,
		chaFisherRatio = 0.0,
		chaDc = 0.0,
		el3dRmsM = el3dRmsM,
		condNumber = Double.NaN,
		svMin = Double.NaN,
		ridgeGated = false,
		localSigmaDeg = 999.0,
		localGamma = 0.0,
		hPoseFlat = null,
		nfev = 0,
		wallS = wallS,
		armRmsM = armRmsM,
		available = available,
		forearmEvidence = forearmEvidence,
		rStandUaYawReferenceIdx = rStandUaYawReferenceIdx,
	)

	// -----------------------------------------------------------------------
	// Small pure-FP64 math helpers
	// -----------------------------------------------------------------------
	private fun smoothstep(x: Double): Double {
		val t = x.coerceIn(0.0, 1.0)
		return t * t * (3.0 - 2.0 * t)
	}

	private fun vecNorm(v: DoubleArray): Double {
		var s = 0.0
		for (x in v) s += x * x
		return sqrt(s)
	}

	private fun clampGBoxInPlace(arr: DoubleArray, off: Int) {
		val gx = arr[off]
		val gy = arr[off + 1]
		val gz = arr[off + 2]
		val n = sqrt(gx * gx + gy * gy + gz * gz)
		if (!n.isFinite() || n < 1e-9) {
			arr[off] = 0.0
			arr[off + 1] = 0.0
			arr[off + 2] = 0.35
			return
		}
		if (n < G_NORM_MIN_M) {
			val s = G_NORM_MIN_M / n
			arr[off] = gx * s
			arr[off + 1] = gy * s
			arr[off + 2] = gz * s
		} else if (n > G_NORM_MAX_M) {
			val s = G_NORM_MAX_M / n
			arr[off] = gx * s
			arr[off + 1] = gy * s
			arr[off + 2] = gz * s
		}
	}

	internal fun computeRRight(psi0: Double, phi: Double, dy: Double, dx: Double, dz: Double): DoubleArray {
		val out = DoubleArray(9)
		computeRRightInto(psi0, phi, dy, dx, dz, out)
		return out
	}

	internal fun computeRRightInto(psi0: Double, phi: Double, dy: Double, dx: Double, dz: Double, out9: DoubleArray) {
		val ry = DoubleArray(9)
		val rxz = DoubleArray(9)
		IkMath.rotYMat3(psi0 + dy - phi, ry, 0)
		so3ExpDxzInto(dx, dz, rxz)
		IkMath.mat3Mul(ry, 0, rxz, 0, out9, 0)
	}

	internal fun so3ExpDxzWithDerivs(
		dx: Double,
		dz: Double,
		outE: DoubleArray,
		outDdx: DoubleArray,
		outDdz: DoubleArray,
	) {
		val t2 = dx * dx + dz * dz
		val th = sqrt(t2)
		val c: Double
		val a: Double
		val b: Double
		val a1: Double
		val b1: Double
		if (th < 1e-3) {
			val t4 = t2 * t2
			c = 1.0 - 0.5 * t2 + t4 / 24.0
			a = 1.0 - t2 / 6.0 + t4 / 120.0
			b = 0.5 - t2 / 24.0 + t4 / 720.0
			a1 = -1.0 / 3.0 + t2 / 30.0 - t4 / 840.0
			b1 = -1.0 / 12.0 + t2 / 180.0 - t4 / 6720.0
		} else {
			c = cos(th)
			val s = sin(th)
			val invT2 = 1.0 / t2
			a = s / th
			b = (1.0 - c) * invT2
			a1 = (c - a) * invT2
			b1 = (a - 2.0 * b) * invT2
		}
		val dx2 = dx * dx
		val dz2 = dz * dz
		val dxdz = dx * dz
		outE[0] = c + b * dx2
		outE[1] = -a * dz
		outE[2] = b * dxdz
		outE[3] = a * dz
		outE[4] = c
		outE[5] = -a * dx
		outE[6] = b * dxdz
		outE[7] = a * dx
		outE[8] = c + b * dz2

		outDdx[0] = (2.0 * b - a + b1 * dx2) * dx
		outDdx[1] = -a1 * dxdz
		outDdx[2] = (b + b1 * dx2) * dz
		outDdx[3] = a1 * dxdz
		outDdx[4] = -a * dx
		outDdx[5] = -(a + a1 * dx2)
		outDdx[6] = (b + b1 * dx2) * dz
		outDdx[7] = a + a1 * dx2
		outDdx[8] = (-a + b1 * dz2) * dx

		outDdz[0] = (-a + b1 * dx2) * dz
		outDdz[1] = -(a + a1 * dz2)
		outDdz[2] = (b + b1 * dz2) * dx
		outDdz[3] = a + a1 * dz2
		outDdz[4] = -a * dz
		outDdz[5] = -a1 * dxdz
		outDdz[6] = (b + b1 * dz2) * dx
		outDdz[7] = a1 * dxdz
		outDdz[8] = (2.0 * b - a + b1 * dz2) * dz
	}

	internal fun so3ExpDxzInto(dx: Double, dz: Double, out9: DoubleArray) {
		val th = hypot(dx, dz)
		if (th < 1e-10) {
			out9[0] = 1.0
			out9[1] = -dz
			out9[2] = 0.0
			out9[3] = dz
			out9[4] = 1.0
			out9[5] = -dx
			out9[6] = 0.0
			out9[7] = dx
			out9[8] = 1.0
			return
		}
		val kx = dx / th
		val kz = dz / th
		val c = cos(th)
		val s = sin(th)
		val om = 1.0 - c
		out9[0] = c + om * kx * kx
		out9[1] = -s * kz
		out9[2] = om * kx * kz
		out9[3] = s * kz
		out9[4] = c
		out9[5] = -s * kx
		out9[6] = om * kx * kz
		out9[7] = s * kx
		out9[8] = c + om * kz * kz
	}

	internal fun applyRotYLeft(ang: Double, m9: DoubleArray, out: DoubleArray, outOff: Int) {
		val c = cos(ang)
		val s = sin(ang)
		out[outOff + 0] = c * m9[0] + s * m9[6]
		out[outOff + 1] = c * m9[1] + s * m9[7]
		out[outOff + 2] = c * m9[2] + s * m9[8]
		out[outOff + 3] = m9[3]
		out[outOff + 4] = m9[4]
		out[outOff + 5] = m9[5]
		out[outOff + 6] = -s * m9[0] + c * m9[6]
		out[outOff + 7] = -s * m9[1] + c * m9[7]
		out[outOff + 8] = -s * m9[2] + c * m9[8]
	}

	// -----------------------------------------------------------------------
	// v4.1 helpers: S-curve, calm-hang R_stand_ua, M2 hinge twist, Bilateral Pass 2
	// -----------------------------------------------------------------------
	private fun prepareScurveImuGls(
		lockBones: Boolean,
		idxScStart: Int,
		dtS: Double,
		evidence: CalibV34ShoulderInertia.FullEvidence?,
	): ScurveImuGls? {
		if (lockBones || idxScStart < 0 || evidence == null) return null
		val sc = evidence.scurveObs ?: return null
		if (!sc.available || sc.scActiveIdx.isEmpty()) return null
		val act = sc.scActiveIdx.filter { it in 0..3 }.toIntArray()
		if (act.isEmpty()) return null
		val k = act.size
		val covSub = DoubleArray(k * k)
		for (r in 0 until k) {
			for (c in 0 until k) {
				val v = sc.covSc16[act[r] * 4 + act[c]]
				if (!v.isFinite()) return null
				covSub[r * k + c] = v
			}
		}
		for (r in 0 until k) {
			for (c in r + 1 until k) {
				val v = 0.5 * (covSub[r * k + c] + covSub[c * k + r])
				covSub[r * k + c] = v
				covSub[c * k + r] = v
			}
		}
		val ev = DoubleArray(k)
		val evec = DoubleArray(k * k)
		CalibV34ShoulderInertia.jacobiEigenSym(covSub, k, ev, evec)
		for (v in ev) if (!v.isFinite()) return null
		val corrScale = sqrt(max(sc.corrS / max(if (sc.dtS > 1e-4) sc.dtS else dtS, 1e-4), 1.0)) * sqrt(0.5)
		val lScHalf = DoubleArray(k * k)
		for (r in 0 until k) {
			for (c in 0 until k) {
				var s = 0.0
				for (m in 0 until k) {
					val invSqrtEv = 1.0 / sqrt(max(ev[m], SCURVE_COV_EIG_FLOOR_M2))
					s += evec[r * k + m] * invSqrtEv * evec[c * k + m]
				}
				val valS = s * corrScale
				if (!valS.isFinite()) return null
				lScHalf[r * k + c] = valS
			}
		}
		val cHat = DoubleArray(k) { sc.cHatM[act[it]] }
		for (v in cHat) if (!v.isFinite()) return null
		return ScurveImuGls(activeIdx = act, lScHalf = lScHalf, cHat = cHat)
	}

	private fun evalScurveBasisAt(
		ctx: ArmCtx,
		k: Int,
		uUaX: Double,
		uUaY: Double,
		uUaZ: Double,
		outUpAbd: DoubleArray,
		outInAbd: DoubleArray,
		outBkAbd: DoubleArray,
		outUpFlx: DoubleArray,
	) {
		val dDnX = -uUaX
		val dDnY = -uUaY
		val dDnZ = -uUaZ
		val t = ctx.idxG[k]
		val uxx = ctx.fk.rCh[0][t].toDouble()
		val uxy = ctx.fk.rCh[3][t].toDouble()
		val uxz = ctx.fk.rCh[6][t].toDouble()
		val uyx = ctx.fk.uChYX[t].toDouble()
		val uyy = ctx.fk.uChYY[t].toDouble()
		val uyz = ctx.fk.uChYZ[t].toDouble()
		val uzx = ctx.fk.uChZX[t].toDouble()
		val uzy = ctx.fk.uChZY[t].toDouble()
		val uzz = ctx.fk.uChZZ[t].toDouble()
		val sgn = ctx.sign
		val dLat = sgn * (dDnX * uxx + dDnY * uxy + dDnZ * uxz)
		val dUp = dDnX * uyx + dDnY * uyy + dDnZ * uyz
		val dBk = dDnX * uzx + dDnY * uzy + dDnZ * uzz
		val sEl = (1.0 + dUp).coerceIn(0.0, 2.0)
		val h2 = max(dLat * dLat + dBk * dBk, 1e-6)
		val fAbd = if (dLat > 0.0) (dLat * dLat) / h2 else 0.0
		val fFlx = if (dBk < 0.0) (dBk * dBk) / h2 else 0.0
		val fa = sEl * fAbd
		val ff = sEl * fFlx
		outUpAbd[0] = fa * uyx
		outUpAbd[1] = fa * uyy
		outUpAbd[2] = fa * uyz
		outInAbd[0] = -sgn * fa * uxx
		outInAbd[1] = -sgn * fa * uxy
		outInAbd[2] = -sgn * fa * uxz
		outBkAbd[0] = fa * uzx
		outBkAbd[1] = fa * uzy
		outBkAbd[2] = fa * uzz
		outUpFlx[0] = ff * uyx
		outUpFlx[1] = ff * uyy
		outUpFlx[2] = ff * uyz
	}

	private fun evalScurveDeltaAt(
		ctx: ArmCtx,
		k: Int,
		uUaX: Double,
		uUaY: Double,
		uUaZ: Double,
		cUpAbd: Double,
		cInAbd: Double,
		cBkAbd: Double,
		cUpFlx: Double,
		out3: DoubleArray,
	) {
		if (abs(cUpAbd) <= 1e-12 && abs(cInAbd) <= 1e-12 && abs(cBkAbd) <= 1e-12 && abs(cUpFlx) <= 1e-12) {
			out3[0] = 0.0
			out3[1] = 0.0
			out3[2] = 0.0
			return
		}
		val dDnX = -uUaX
		val dDnY = -uUaY
		val dDnZ = -uUaZ
		val t = ctx.idxG[k]
		val uxx = ctx.fk.rCh[0][t].toDouble()
		val uxy = ctx.fk.rCh[3][t].toDouble()
		val uxz = ctx.fk.rCh[6][t].toDouble()
		val uyx = ctx.fk.uChYX[t].toDouble()
		val uyy = ctx.fk.uChYY[t].toDouble()
		val uyz = ctx.fk.uChYZ[t].toDouble()
		val uzx = ctx.fk.uChZX[t].toDouble()
		val uzy = ctx.fk.uChZY[t].toDouble()
		val uzz = ctx.fk.uChZZ[t].toDouble()
		val sgn = ctx.sign
		val dLat = sgn * (dDnX * uxx + dDnY * uxy + dDnZ * uxz)
		val dUp = dDnX * uyx + dDnY * uyy + dDnZ * uyz
		val dBk = dDnX * uzx + dDnY * uzy + dDnZ * uzz
		val sEl = (1.0 + dUp).coerceIn(0.0, 2.0)
		val h2 = max(dLat * dLat + dBk * dBk, 1e-6)
		val fAbd = if (dLat > 0.0) (dLat * dLat) / h2 else 0.0
		val fFlx = if (dBk < 0.0) (dBk * dBk) / h2 else 0.0
		val offX = -sgn * sEl * fAbd * cInAbd
		val offY = sEl * (fAbd * cUpAbd + fFlx * cUpFlx)
		val offZ = sEl * fAbd * cBkAbd
		out3[0] = offX * uxx + offY * uyx + offZ * uzx
		out3[1] = offX * uxy + offY * uyy + offZ * uzy
		out3[2] = offX * uxz + offY * uyz + offZ * uzz
	}

	private fun gateUnexcitedScurve(
		ctx: ArmCtx,
		xRef: DoubleArray,
		baseLb: DoubleArray,
		baseUb: DoubleArray,
	) {
		if (ctx.lockBones || ctx.idxScStart < 0) {
			ctx.scurveObsAbdOk = false
			ctx.scurveObsFlxOk = false
			return
		}
		val p = ArmFrameParams()
		fillFrameParams(ctx, xRef, p)
		val rUa = DoubleArray(9)
		val uUa = DoubleArray(3)
		val sgn = ctx.sign
		var eAbd = 0.0
		var eFlx = 0.0
		var nAbd60 = 0
		var nFlx60 = 0
		for (k in 0 until ctx.mG) {
			if (!ctx.okChaG[k]) continue
			val dpsi = evalDriftAtFrame(ctx, xRef, k)
			computeRUaAndLag(ctx, k, p, p.phi - dpsi, rUa, uUa)
			val dDnX = -uUa[0]
			val dDnY = -uUa[1]
			val dDnZ = -uUa[2]
			val t = ctx.idxG[k]
			val dLat = sgn * (dDnX * ctx.fk.rCh[0][t] + dDnY * ctx.fk.rCh[3][t] + dDnZ * ctx.fk.rCh[6][t])
			val dUp = dDnX * ctx.fk.uChYX[t] + dDnY * ctx.fk.uChYY[t] + dDnZ * ctx.fk.uChYZ[t]
			val dBk = dDnX * ctx.fk.uChZX[t] + dDnY * ctx.fk.uChZY[t] + dDnZ * ctx.fk.uChZZ[t]
			val elevDeg = acos((-dUp).coerceIn(-1.0, 1.0)) * RAD_TO_DEG
			val sEl = (1.0 + dUp).coerceIn(0.0, 2.0)
			val h2 = max(dLat * dLat + dBk * dBk, 1e-6)
			val fAbd = if (dLat > 0.0) (dLat * dLat) / h2 else 0.0
			val fFlx = if (dBk < 0.0) (dBk * dBk) / h2 else 0.0
			eAbd += (sEl * fAbd) * (sEl * fAbd)
			eFlx += (sEl * fFlx) * (sEl * fFlx)
			if (elevDeg >= 60.0 && fAbd >= 0.5) nAbd60++
			if (elevDeg >= 60.0 && fFlx >= 0.5) nFlx60++
		}
		val dtG = if (ctx.mG > 1) {
			val dts = DoubleArray(min(ctx.mG - 1, 512)) { ctx.tG[it + 1] - ctx.tG[it] }
			IkMath.medianInPlace(dts, dts.size)
		} else {
			0.02
		}
		eAbd *= dtG
		eFlx *= dtG
		val imuSc = ctx.shoulderEvidence?.scurveObs
		val abdOk = if (imuSc != null) {
			nAbd60 >= SCURVE_MIN_FRAMES_60 && imuSc.abdActive
		} else {
			eAbd >= SCURVE_MIN_EXCIT_S && nAbd60 >= SCURVE_MIN_FRAMES_60
		}
		val flxOk = if (imuSc != null) {
			nFlx60 >= SCURVE_MIN_FRAMES_60 && imuSc.flxActive
		} else {
			eFlx >= SCURVE_MIN_EXCIT_S && nFlx60 >= SCURVE_MIN_FRAMES_60
		}
		ctx.scurveObsAbdOk = abdOk
		ctx.scurveObsFlxOk = flxOk
		for (j in 0..3) {
			val col = ctx.idxScStart + j
			val act = if (j < 3) abdOk else flxOk
			val hi = if (act) SCURVE_UB_M[j] else 0.0
			ctx.lb[col] = 0.0
			ctx.ub[col] = hi
			baseLb[col] = 0.0
			baseUb[col] = hi
			if (!act) xRef[col] = 0.0
		}
	}

	private fun minAngleRotVec(vFrom: DoubleArray, vTo: DoubleArray): DoubleArray {
		val na = vecNorm(vFrom)
		val nb = vecNorm(vTo)
		val eye = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
		if (na <= 1e-12 || nb <= 1e-12) return eye
		val ax = vFrom[0] / na
		val ay = vFrom[1] / na
		val az = vFrom[2] / na
		val bx = vTo[0] / nb
		val by = vTo[1] / nb
		val bz = vTo[2] / nb
		val c = (ax * bx + ay * by + az * bz).coerceIn(-1.0, 1.0)
		if (c > 1.0 - 1e-12) return eye
		if (c < -1.0 + 1e-9) {
			val rx = if (abs(ax) < 0.9) 1.0 else 0.0
			val rz = if (abs(ax) < 0.9) 0.0 else 1.0
			var ux = ay * rz
			var uy = az * rx - ax * rz
			var uz = -ay * rx
			val un = max(sqrt(ux * ux + uy * uy + uz * uz), 1e-12)
			ux /= un
			uy /= un
			uz /= un
			return doubleArrayOf(
				2.0 * ux * ux - 1.0, 2.0 * ux * uy, 2.0 * ux * uz,
				2.0 * uy * ux, 2.0 * uy * uy - 1.0, 2.0 * uy * uz,
				2.0 * uz * ux, 2.0 * uz * uy, 2.0 * uz * uz - 1.0,
			)
		}
		val vx = ay * bz - az * by
		val vy = az * bx - ax * bz
		val vz = ax * by - ay * bx
		val s = 1.0 / (1.0 + c)
		return doubleArrayOf(
			1.0 - s * (vy * vy + vz * vz), -vz + s * vx * vy, vy + s * vx * vz,
			vz + s * vy * vx, 1.0 - s * (vx * vx + vz * vz), -vx + s * vy * vz,
			-vy + s * vz * vx, vx + s * vz * vy, 1.0 - s * (vx * vx + vy * vy),
		)
	}

	private fun getRStandUaCalmHang(
		uaG: CalibV34PrecondSensor,
		ctrlG: CalibV34PrecondSensor,
		fk: BodyFkForArms,
		mGeomUa: ByteArray,
		mGeomCtrl: ByteArray,
		ctrlFaultKeep: BooleanArray?,
		segUa: BooleanArray?,
		segCtrl: BooleanArray?,
		i0: Int,
		dtS: Double,
		sharedYaw: Boolean,
		minTicks: Int = 50,
		sigmaDeg: Double = 2.0,
		okI0: BooleanArray? = null,
	): Pair<DoubleArray, String> {
		val rI0 = getRStandSingle(uaG, mGeomUa, i0, okI0)
		val n = uaG.nGrid
		val cand55 = IntArray(n)
		val cand45 = IntArray(n)
		var n55 = 0
		var n45 = 0
		val rp = DoubleArray(9)
		val rm = DoubleArray(9)
		val scale = 0.5 / (2.0 * max(dtS, 1e-6))
		for (t in 0 until n) {
			if (!hasFlag(mGeomUa, t, FLAG_OBSERVED) || !hasFlag(mGeomCtrl, t, FLAG_OBSERVED)) continue
			if (ctrlFaultKeep != null && ctrlFaultKeep.size == n && !ctrlFaultKeep[t]) continue
			if (segUa != null && segUa.size == n && !segUa[t]) continue
			if (segCtrl != null && segCtrl.size == n && !segCtrl[t]) continue
			val relY = ctrlG.vy[t].toDouble() - fk.pNeckY[t].toDouble()
			if (!relY.isFinite() || relY >= -0.45) continue
			var wDps = Double.NaN
			if (t > 0 &&
				t < n - 1 &&
				hasFlag(uaG.flags, t - 1, FLAG_CHUNK_OK) &&
				hasFlag(uaG.flags, t, FLAG_CHUNK_OK) &&
				hasFlag(uaG.flags, t + 1, FLAG_CHUNK_OK)
			) {
				IkMath.quatToMat3(uaG.qx[t + 1].toDouble(), uaG.qy[t + 1].toDouble(), uaG.qz[t + 1].toDouble(), uaG.qw[t + 1].toDouble(), rp, 0)
				IkMath.quatToMat3(uaG.qx[t - 1].toDouble(), uaG.qy[t - 1].toDouble(), uaG.qz[t - 1].toDouble(), uaG.qw[t - 1].toDouble(), rm, 0)
				val wx = ((rp[6] * rm[3] + rp[7] * rm[4] + rp[8] * rm[5]) - (rp[3] * rm[6] + rp[4] * rm[7] + rp[5] * rm[8])) * scale
				val wy = ((rp[0] * rm[6] + rp[1] * rm[7] + rp[2] * rm[8]) - (rp[6] * rm[0] + rp[7] * rm[1] + rp[8] * rm[2])) * scale
				val wz = ((rp[3] * rm[0] + rp[4] * rm[1] + rp[5] * rm[2]) - (rp[0] * rm[3] + rp[1] * rm[4] + rp[2] * rm[5])) * scale
				wDps = sqrt(wx * wx + wy * wy + wz * wz) * RAD_TO_DEG
			}
			if (!wDps.isFinite() || wDps >= 10.0) continue
			cand45[n45++] = t
			if (relY < -0.55) cand55[n55++] = t
		}
		val tier: String
		val cand: IntArray
		val nCand: Int
		if (n55 >= minTicks) {
			tier = "hang_55"
			cand = cand55
			nCand = n55
		} else if (n45 >= minTicks) {
			tier = "hang_45"
			cand = cand45
			nCand = n45
		} else {
			return Pair(rI0, "fallback_i0")
		}
		// S^2 Gaussian mean shift on yaw-invariant tracker-local gravity row R_ua[t, 1, :].
		val ux = DoubleArray(nCand)
		val uy = DoubleArray(nCand)
		val uz = DoubleArray(nCand)
		var mx = 0.0
		var my = 0.0
		var mz = 0.0
		for (i in 0 until nCand) {
			val t = cand[i]
			IkMath.quatToMat3(uaG.qx[t].toDouble(), uaG.qy[t].toDouble(), uaG.qz[t].toDouble(), uaG.qw[t].toDouble(), rp, 0)
			val un = max(sqrt(rp[3] * rp[3] + rp[4] * rp[4] + rp[5] * rp[5]), 1e-12)
			ux[i] = rp[3] / un
			uy[i] = rp[4] / un
			uz[i] = rp[5] / un
			mx += ux[i]
			my += uy[i]
			mz += uz[i]
		}
		var mn = sqrt(mx * mx + my * my + mz * mz)
		if (mn > 1e-9) {
			mx /= mn
			my /= mn
			mz /= mn
		} else {
			mx = ux[0]
			my = uy[0]
			mz = uz[0]
		}
		val inv2s2 = 0.5 / ((sigmaDeg * DEG_TO_RAD) * (sigmaDeg * DEG_TO_RAD))
		for (iter in 0 until 10) {
			var sw = 0.0
			var sx = 0.0
			var sy = 0.0
			var sz = 0.0
			for (i in 0 until nCand) {
				val d = (ux[i] * mx + uy[i] * my + uz[i] * mz).coerceIn(-1.0, 1.0)
				val ang = acos(d)
				val w = kotlin.math.exp(-(ang * ang) * inv2s2)
				sw += w
				sx += w * ux[i]
				sy += w * uy[i]
				sz += w * uz[i]
			}
			if (sw <= 1e-12) break
			sx /= sw
			sy /= sw
			sz /= sw
			mn = sqrt(sx * sx + sy * sy + sz * sz)
			if (mn <= 1e-9) break
			mx = sx / mn
			my = sy / mn
			mz = sz / mn
		}
		var bestIdx = 0
		var bestDot = -2.0
		for (i in 0 until nCand) {
			val d = ux[i] * mx + uy[i] * my + uz[i] * mz
			if (d > bestDot) {
				bestDot = d
				bestIdx = i
			}
		}
		if (sharedYaw) {
			val vFrom = doubleArrayOf(
				rI0[0] * mx + rI0[1] * my + rI0[2] * mz,
				rI0[3] * mx + rI0[4] * my + rI0[5] * mz,
				rI0[6] * mx + rI0[7] * my + rI0[8] * mz,
			)
			val rTilt = minAngleRotVec(vFrom, doubleArrayOf(0.0, 1.0, 0.0))
			val out = DoubleArray(9)
			IkMath.mat3Mul(rTilt, 0, rI0, 0, out, 0)
			return Pair(out, tier)
		}
		val chosen = cand[bestIdx]
		val out = DoubleArray(9)
		IkMath.quatToMat3(uaG.qx[chosen].toDouble(), uaG.qy[chosen].toDouble(), uaG.qz[chosen].toDouble(), uaG.qw[chosen].toDouble(), out, 0)
		return Pair(out, tier)
	}

	private fun decomposeRyExpDxz(s: DoubleArray): DoubleArray {
		val dy = atan2(s[2] - s[6], s[0] + s[8])
		val e = DoubleArray(9)
		applyRotYLeft(-dy, s, e, 0)
		val tr = ((e[0] + e[4] + e[8] - 1.0) * 0.5).coerceIn(-1.0, 1.0)
		val th = acos(tr)
		val dx: Double
		val dz: Double
		if (th < 1e-8) {
			dx = 0.5 * (e[7] - e[5])
			dz = 0.5 * (e[3] - e[1])
		} else if (th > PI - 1e-4) {
			dx = 0.0
			dz = 0.0
		} else {
			val scale = 0.5 * th / sin(th)
			dx = (e[7] - e[5]) * scale
			dz = (e[3] - e[1]) * scale
		}
		return doubleArrayOf(IkMath.wrapRad(dy), dx, dz)
	}

	private fun extractElbowHingePcb(
		ctx: ArmCtx,
		angByK: DoubleArray,
		uUaShaftPcb: DoubleArray,
		dFaW: Array<FloatArray>,
	): DoubleArray? {
		val uN = vecNorm(uUaShaftPcb)
		if (!uN.isFinite() || uN <= 1e-12) return null
		val us0 = uUaShaftPcb[0] / uN
		val us1 = uUaShaftPcb[1] / uN
		val us2 = uUaShaftPcb[2] / uN
		val yp0 = -us0
		val yp1 = -us1
		val yp2 = -us2
		val mG = ctx.mG
		val flexDeg = DoubleArray(mG) { Double.NaN }
		val dwUa0 = DoubleArray(mG)
		val dwUa1 = DoubleArray(mG)
		val dwUa2 = DoubleArray(mG)
		val dFaPcb0 = DoubleArray(mG)
		val dFaPcb1 = DoubleArray(mG)
		val dFaPcb2 = DoubleArray(mG)
		val cand = BooleanArray(mG)
		val rRaw = DoubleArray(9)
		val rW = DoubleArray(9)
		val rtK = DoubleArray(9)

		for (k in 0 until mG) {
			val fx = dFaW[0][k].toDouble()
			val fy = dFaW[1][k].toDouble()
			val fz = dFaW[2][k].toDouble()
			val fn = sqrt(fx * fx + fy * fy + fz * fz)
			if (!fn.isFinite() || fn <= 1e-6) continue
			val df0 = fx / fn
			val df1 = fy / fn
			val df2 = fz / fn

			for (c in 0..8) rtK[c] = ctx.rtUa[c][k].toDouble()
			IkMath.mat3Mul(rtK, 0, ctx.rStandUa, 0, rRaw, 0)
			applyRotYLeft(angByK[k], rRaw, rW, 0)
			val uwx = rW[0] * us0 + rW[1] * us1 + rW[2] * us2
			val uwy = rW[3] * us0 + rW[4] * us1 + rW[5] * us2
			val uwz = rW[6] * us0 + rW[7] * us1 + rW[8] * us2
			val fl = acos((uwx * df0 + uwy * df1 + uwz * df2).coerceIn(-1.0, 1.0)) * RAD_TO_DEG
			flexDeg[k] = fl
			val tFk = ctx.idxG[k]
			val el = acos(((-uwx) * ctx.fk.uChYX[tFk] + (-uwy) * ctx.fk.uChYY[tFk] + (-uwz) * ctx.fk.uChYZ[tFk]).coerceIn(-1.0, 1.0)) * RAD_TO_DEG
			if (ctx.wG[k] <= 0.0 || !ctx.okOmegaG[k]) continue
			val ca = cos(angByK[k])
			val sa = sin(angByK[k])
			val wux = ca * ctx.wUaX[k] + sa * ctx.wUaZ[k]
			val wuy = ctx.wUaY[k].toDouble()
			val wuz = -sa * ctx.wUaX[k] + ca * ctx.wUaZ[k]
			val dwx = ctx.wCtrlX[k] - wux
			val dwy = ctx.wCtrlY[k] - wuy
			val dwz = ctx.wCtrlZ[k] - wuz
			val dwMagDps = sqrt(dwx * dwx + dwy * dwy + dwz * dwz) * RAD_TO_DEG
			val rollDps = abs((dwx * df0 + dwy * df1 + dwz * df2) * RAD_TO_DEG)
			if (fl in M2_FLEX_MIN_DEG..M2_FLEX_MAX_DEG &&
				el <= M2_ELEV_MAX_DEG &&
				dwMagDps >= M2_DW_MIN_DPS &&
				rollDps <= M2_ROLL_MAX_DPS
			) {
				dwUa0[k] = rW[0] * dwx + rW[3] * dwy + rW[6] * dwz
				dwUa1[k] = rW[1] * dwx + rW[4] * dwy + rW[7] * dwz
				dwUa2[k] = rW[2] * dwx + rW[5] * dwy + rW[8] * dwz
				dFaPcb0[k] = rW[0] * df0 + rW[3] * df1 + rW[6] * df2
				dFaPcb1[k] = rW[1] * df0 + rW[4] * df1 + rW[7] * df2
				dFaPcb2[k] = rW[2] * df0 + rW[5] * df1 + rW[8] * df2
				cand[k] = true
			}
		}

		// Split bend vs return runs at flexion extrema.
		val dflex = DoubleArray(mG) { Double.NaN }
		for (k in 1 until mG) {
			val dt = ctx.tG[k] - ctx.tG[k - 1]
			if (dt > 0.002 && dt < 0.05 && flexDeg[k].isFinite() && flexDeg[k - 1].isFinite()) {
				dflex[k] = (flexDeg[k] - flexDeg[k - 1]) / dt
			}
		}
		val idxCandList = IntArray(mG)
		var nCand = 0
		for (k in 0 until mG) if (cand[k]) idxCandList[nCand++] = k
		val selList = IntArray(nCand)
		var nSel = 0
		if (nCand >= 15) {
			var gs = 0
			while (gs < nCand) {
				var ge = gs + 1
				while (ge < nCand && (ctx.tG[idxCandList[ge]] - ctx.tG[idxCandList[ge - 1]]) <= 0.5) ge++
				val len = ge - gs
				if (len >= 8) {
					val sgn = IntArray(len)
					var last = 0
					for (j in 0 until len) {
						val df = dflex[idxCandList[gs + j]]
						val sv = when {
							df.isFinite() && df > 15.0 -> 1
							df.isFinite() && df < -15.0 -> -1
							else -> 0
						}
						if (sv != 0) last = sv
						sgn[j] = if (sv != 0) sv else last
					}
					var a = 0
					for (j in 1..len) {
						val isCut = j == len || (sgn[j] != 0 && sgn[j - 1] != 0 && sgn[j] != sgn[j - 1])
						if (isCut) {
							if (j - a >= 6) {
								for (q in a until j) selList[nSel++] = idxCandList[gs + q]
							}
							a = j
						}
					}
				}
				gs = ge
			}
		}
		val useArr = if (nSel >= M2_MIN_SAMPLES) selList else idxCandList
		val nUseRaw = if (nSel >= M2_MIN_SAMPLES) nSel else nCand
		if (nUseRaw < M2_MIN_SAMPLES) return null

		val dwU0 = DoubleArray(nUseRaw)
		val dwU1 = DoubleArray(nUseRaw)
		val dwU2 = DoubleArray(nUseRaw)
		val useIdx = IntArray(nUseRaw)
		var nU = 0
		for (i in 0 until nUseRaw) {
			val k = useArr[i]
			val nrm = sqrt(dwUa0[k] * dwUa0[k] + dwUa1[k] * dwUa1[k] + dwUa2[k] * dwUa2[k])
			if (nrm.isFinite() && nrm > 1e-6) {
				dwU0[nU] = dwUa0[k] / nrm
				dwU1[nU] = dwUa1[k] / nrm
				dwU2[nU] = dwUa2[k] / nrm
				useIdx[nU] = k
				nU++
			}
		}
		if (nU < M2_MIN_SAMPLES) return null

		fun eig3OfUnit(ids: IntArray, cnt: Int): Pair<DoubleArray, DoubleArray> {
			val g = DoubleArray(9)
			for (i in 0 until cnt) {
				val ix = ids[i]
				val a = dwU0[ix]
				val b = dwU1[ix]
				val c = dwU2[ix]
				g[0] += a * a
				g[1] += a * b
				g[2] += a * c
				g[4] += b * b
				g[5] += b * c
				g[8] += c * c
			}
			g[3] = g[1]
			g[6] = g[2]
			g[7] = g[5]
			val ev = DoubleArray(3)
			val evec = DoubleArray(9)
			CalibV34ShoulderInertia.jacobiEigenSym(g, 3, ev, evec)
			return Pair(ev, evec)
		}

		var curIds = IntArray(nU) { it }
		var curN = nU
		var (ev, evec) = eig3OfUnit(curIds, curN)
		var s1 = sqrt(max(ev[1], 0.0))
		var s2 = sqrt(max(ev[2], 0.0))
		if (!s2.isFinite() || s2 <= 1e-9) return null
		var s21 = s1 / s2

		if (s21 > M2_S21_MAX) {
			val clean = IntArray(nU)
			var nClean = 0
			var gs = 0
			while (gs < nU) {
				var ge = gs + 1
				while (ge < nU && (ctx.tG[useIdx[ge]] - ctx.tG[useIdx[ge - 1]]) <= 0.5) ge++
				if (ge - gs >= 15) {
					val sub = IntArray(ge - gs) { gs + it }
					val (evG, _) = eig3OfUnit(sub, ge - gs)
					val sg1 = sqrt(max(evG[1], 0.0))
					val sg2 = sqrt(max(evG[2], 0.0))
					if (sg2 > 1e-9 && (sg1 / sg2) <= 0.35) {
						for (q in gs until ge) clean[nClean++] = q
					}
				}
				gs = ge
			}
			if (nClean >= M2_MIN_SAMPLES) {
				val (evC, evecC) = eig3OfUnit(clean, nClean)
				val sc1 = sqrt(max(evC[1], 0.0))
				val sc2 = sqrt(max(evC[2], 0.0))
				if (sc2.isFinite() && sc2 > 1e-9 && (sc1 / sc2) <= M2_S21_MAX) {
					curIds = clean
					curN = nClean
					ev = evC
					evec = evecC
					s21 = sc1 / sc2
				}
			}
		}
		if (s21 > M2_S21_MAX) return null

		val hx = evec[2]
		val hy = evec[5]
		val hz = evec[8]
		val dotY = hx * yp0 + hy * yp1 + hz * yp2
		var xp0 = hx - dotY * yp0
		var xp1 = hy - dotY * yp1
		var xp2 = hz - dotY * yp2
		val xn = sqrt(xp0 * xp0 + xp1 * xp1 + xp2 * xp2)
		if (!xn.isFinite() || xn <= 1e-6) return null
		xp0 /= xn
		xp1 /= xn
		xp2 /= xn

		// Enforce ray_x > 0 sign via median(u_ua_shaft_pcb x d_fa_pcb . x_pcb).
		val projs = DoubleArray(curN)
		for (i in 0 until curN) {
			val k = useIdx[curIds[i]]
			val cx = us1 * dFaPcb2[k] - us2 * dFaPcb1[k]
			val cy = us2 * dFaPcb0[k] - us0 * dFaPcb2[k]
			val cz = us0 * dFaPcb1[k] - us1 * dFaPcb0[k]
			projs[i] = cx * xp0 + cy * xp1 + cz * xp2
		}
		if (IkMath.medianInPlace(projs, curN) < 0.0) {
			xp0 = -xp0
			xp1 = -xp1
			xp2 = -xp2
		}
		return doubleArrayOf(xp0, xp1, xp2)
	}

	private fun applyM2HingeTwist(ctx: ArmCtx, x: DoubleArray): DoubleArray {
		val p = ArmFrameParams()
		fillFrameParams(ctx, x, p)
		val mCur = DoubleArray(9)
		IkMath.mat3MulTransA(ctx.rStandUa, 0, p.rRight, 0, mCur, 0)
		var yp0 = mCur[1]
		var yp1 = mCur[4]
		var yp2 = mCur[7]
		val yn = sqrt(yp0 * yp0 + yp1 * yp1 + yp2 * yp2)
		if (yn > 1e-12) {
			yp0 /= yn
			yp1 /= yn
			yp2 /= yn
		}
		val uShaft = doubleArrayOf(-yp0, -yp1, -yp2)

		val mG = ctx.mG
		val angByK = DoubleArray(mG) { p.phi - evalDriftAtFrame(ctx, x, it) }
		val dFaW = Array(3) { FloatArray(mG) }
		val rUa = DoubleArray(9)
		val uUa = DoubleArray(3)
		val scDelta = DoubleArray(3)
		if (ctx.useVarproGrip && p.gNorm > 0.15) {
			val ux = -p.gx / p.gNorm
			val uy = -p.gy / p.gNorm
			val uz = -p.gz / p.gNorm
			for (k in 0 until mG) {
				dFaW[0][k] = (ctx.rCtrl[0][k] * ux + ctx.rCtrl[1][k] * uy + ctx.rCtrl[2][k] * uz).toFloat()
				dFaW[1][k] = (ctx.rCtrl[3][k] * ux + ctx.rCtrl[4][k] * uy + ctx.rCtrl[5][k] * uz).toFloat()
				dFaW[2][k] = (ctx.rCtrl[6][k] * ux + ctx.rCtrl[7][k] * uy + ctx.rCtrl[8][k] * uz).toFloat()
			}
		} else {
			for (k in 0 until mG) {
				computeRUaAndLag(ctx, k, p, angByK[k], rUa, uUa)
				evalScurveDeltaAt(ctx, k, uUa[0], uUa[1], uUa[2], p.cUpAbd, p.cInAbd, p.cBkAbd, p.cUpFlx, scDelta)
				val t = ctx.idxG[k]
				val pShX = ctx.fk.pNeckX[t] + p.shVecX * ctx.fk.rCh[0][t] + p.shVecY * ctx.fk.uChYX[t] + p.shVecZ * ctx.fk.uChZX[t]
				val pShY = ctx.fk.pNeckY[t] + p.shVecX * ctx.fk.rCh[3][t] + p.shVecY * ctx.fk.uChYY[t] + p.shVecZ * ctx.fk.uChZY[t]
				val pShZ = ctx.fk.pNeckZ[t] + p.shVecX * ctx.fk.rCh[6][t] + p.shVecY * ctx.fk.uChYZ[t] + p.shVecZ * ctx.fk.uChZZ[t]
				dFaW[0][k] = (ctx.pCtrlX[k] - (pShX + scDelta[0] - p.lUa * uUa[0])).toFloat()
				dFaW[1][k] = (ctx.pCtrlY[k] - (pShY + scDelta[1] - p.lUa * uUa[1])).toFloat()
				dFaW[2][k] = (ctx.pCtrlZ[k] - (pShZ + scDelta[2] - p.lUa * uUa[2])).toFloat()
			}
		}

		val xOut = x.copyOf()
		val xPcb = extractElbowHingePcb(ctx, angByK, uShaft, dFaW)
		if (xPcb != null) {
			var zp0 = xPcb[1] * yp2 - xPcb[2] * yp1
			var zp1 = xPcb[2] * yp0 - xPcb[0] * yp2
			var zp2 = xPcb[0] * yp1 - xPcb[1] * yp0
			val zn = sqrt(zp0 * zp0 + zp1 * zp1 + zp2 * zp2)
			if (zn > 1e-9) {
				zp0 /= zn
				zp1 /= zn
				zp2 /= zn
				val m2 = doubleArrayOf(
					xPcb[0], yp0, zp0,
					xPcb[1], yp1, zp1,
					xPcb[2], yp2, zp2,
				)
				val tmp = DoubleArray(9)
				val sMat = DoubleArray(9)
				IkMath.mat3Mul(ctx.rStandUa, 0, m2, 0, tmp, 0)
				applyRotYLeft(p.phi - ctx.psi0, tmp, sMat, 0)
				val dydxdz = decomposeRyExpDxz(sMat)
				xOut[ctx.idxDy] = dydxdz[0]
				xOut[ctx.idxDx] = dydxdz[1].coerceIn(ctx.lb[ctx.idxDx], ctx.ub[ctx.idxDx])
				xOut[ctx.idxDz] = dydxdz[2].coerceIn(ctx.lb[ctx.idxDz], ctx.ub[ctx.idxDz])
				ctx.mountTwistSource = "hinge_m2"
				ctx.m2DyRad = dydxdz[0]
				return xOut
			}
		}

		if (ctx.rStandUaTier != "fallback_i0" && ctx.rStandUaTier != "legacy_i0") {
			ctx.mountTwistSource = "calm_hang_fallback"
			val tws = DoubleArray(mG)
			var nTw = 0
			for (pass in 0..1) {
				val elLim = if (pass == 0) 25.0 else 30.0
				val flLim = if (pass == 0) 35.0 else 999.0
				val wLim = if (pass == 0) 15.0 else 20.0
				nTw = 0
				for (k in 0 until mG) {
					if (ctx.wG[k] <= 0.0) continue
					computeRUaAndLag(ctx, k, p, angByK[k], rUa, uUa)
					val t = ctx.idxG[k]
					val elev = acos((uUa[0] * ctx.fk.uChYX[t] + uUa[1] * ctx.fk.uChYY[t] + uUa[2] * ctx.fk.uChYZ[t]).coerceIn(-1.0, 1.0)) * RAD_TO_DEG
					if (elev >= elLim) continue
					val fx = dFaW[0][k].toDouble()
					val fy = dFaW[1][k].toDouble()
					val fz = dFaW[2][k].toDouble()
					val fn = max(sqrt(fx * fx + fy * fy + fz * fz), 1e-12)
					val flex = acos((((-uUa[0]) * fx + (-uUa[1]) * fy + (-uUa[2]) * fz) / fn).coerceIn(-1.0, 1.0)) * RAD_TO_DEG
					if (flex >= flLim) continue
					val wDps = sqrt(ctx.wUaX[k] * ctx.wUaX[k] + ctx.wUaY[k] * ctx.wUaY[k] + ctx.wUaZ[k] * ctx.wUaZ[k]) * RAD_TO_DEG
					if (wDps >= wLim) continue
					val c00 = ctx.fk.rCh[0][t] * rUa[0] + ctx.fk.rCh[3][t] * rUa[3] + ctx.fk.rCh[6][t] * rUa[6]
					val c02 = ctx.fk.rCh[0][t] * rUa[2] + ctx.fk.rCh[3][t] * rUa[5] + ctx.fk.rCh[6][t] * rUa[8]
					val c20 = ctx.fk.uChZX[t] * rUa[0] + ctx.fk.uChZY[t] * rUa[3] + ctx.fk.uChZZ[t] * rUa[6]
					val c22 = ctx.fk.uChZX[t] * rUa[2] + ctx.fk.uChZY[t] * rUa[5] + ctx.fk.uChZZ[t] * rUa[8]
					tws[nTw++] = atan2(c02 - c20, c00 + c22)
				}
				if (nTw >= 20 || pass == 1) break
			}
			val dyCalm = if (nTw >= 15) {
				var sSin = 0.0
				var sCos = 0.0
				for (i in 0 until nTw) {
					sSin += sin(tws[i])
					sCos += cos(tws[i])
				}
				val muTw = atan2(sSin, sCos)
				val diffs = DoubleArray(nTw) { IkMath.wrapRad(tws[it] - muTw) }
				val twMed = IkMath.wrapRad(muTw + IkMath.medianInPlace(diffs, nTw))
				IkMath.wrapRad(p.dy - twMed)
			} else {
				0.0
			}
			xOut[ctx.idxDy] = dyCalm
			ctx.m2DyRad = dyCalm
		} else {
			ctx.mountTwistSource = "single_tick_fallback"
			ctx.m2DyRad = null
		}
		return xOut
	}

	private fun validSi3dObs(bw: CalibV34ShoulderInertia.BilateralWidthObs?): Boolean {
		if (bw == null || !bw.usedLt40) return false
		return bw.widthM.isFinite() &&
			bw.widthStdM.isFinite() &&
			bw.widthStdM > 0.0 &&
			bw.widthStdM <= SI40_MAX_STD_M &&
			bw.widthM in W_SH_BOUNDS_MIN..W_SH_BOUNDS_MAX
	}

	private fun armBoneGripCols(ctx: ArmCtx): IntArray {
		val tmp = IntArray(12)
		var n = 0
		tmp[n++] = ctx.idxLUa
		tmp[n++] = ctx.idxWSh
		tmp[n++] = ctx.idxDSh
		tmp[n++] = ctx.idxKSta
		if (ctx.idxSZ >= 0) tmp[n++] = ctx.idxSZ
		if (ctx.idxScStart >= 0) {
			for (j in 0..3) tmp[n++] = ctx.idxScStart + j
		}
		if (ctx.idxGStart >= 0) {
			tmp[n++] = ctx.idxGStart
			tmp[n++] = ctx.idxGStart + 1
			tmp[n++] = ctx.idxGStart + 2
		}
		return tmp.copyOf(n)
	}

	private fun computeArm3dBoneFisher(ctx: ArmCtx, x: DoubleArray): BoneFisher3d {
		if (ctx.lockBones) return BoneFisher3d(0.0, 0.0, 0.0, 1.0, 1.0)
		val nP = ctx.nParams
		val h = DoubleArray(nP * nP)
		val gTmp = DoubleArray(nP)
		accumulateArmNormalEqs(ctx, x, LOSS_CAUCHY, 2.5, includePriors = false, channelWeights = null, chaOnly = false, h, gTmp)
		val dShGated = ctx.gateShouldersDistance
		val target = if (dShGated) intArrayOf(ctx.idxLUa, ctx.idxWSh) else intArrayOf(ctx.idxLUa, ctx.idxDSh, ctx.idxWSh)
		val nt = target.size
		val excl = BooleanArray(nP)
		for (t in target) excl[t] = true
		if (dShGated) excl[ctx.idxDSh] = true
		val othersTmp = IntArray(nP)
		var nOth = 0
		for (j in 0 until nP) {
			if (!excl[j] && (ctx.ub[j] - ctx.lb[j]) > 1e-12) othersTmp[nOth++] = j
		}
		val hEff = DoubleArray(nt * nt)
		for (a in 0 until nt) for (b in 0 until nt) hEff[a * nt + b] = h[target[a] * nP + target[b]]
		if (nOth > 0) {
			val hBb = DoubleArray(nOth * nOth)
			for (a in 0 until nOth) {
				for (b in 0 until nOth) hBb[a * nOth + b] = h[othersTmp[a] * nP + othersTmp[b]]
				hBb[a * nOth + a] += 1e-6
			}
			val lBb = DoubleArray(nOth * nOth)
			if (IkMath.choleskyFactorSpdInPlace(nOth, hBb, lBb, 1e-12, false)) {
				val rhs = DoubleArray(nOth)
				val sol = DoubleArray(nOth)
				for (a in 0 until nt) {
					for (i in 0 until nOth) rhs[i] = h[target[a] * nP + othersTmp[i]]
					if (IkMath.solveFromCholeskyInPlace(nOth, lBb, rhs, sol)) {
						for (b in 0 until nt) {
							var s = 0.0
							for (i in 0 until nOth) s += h[target[b] * nP + othersTmp[i]] * sol[i]
							hEff[a * nt + b] -= s
						}
					}
				}
			}
		}
		for (a in 0 until nt) {
			for (b in a + 1 until nt) {
				val v = 0.5 * (hEff[a * nt + b] + hEff[b * nt + a])
				hEff[a * nt + b] = v
				hEff[b * nt + a] = v
			}
		}
		val hScaled = DoubleArray(nt * nt) { hEff[it] * 1e-4 }
		val eigs = DoubleArray(nt)
		CalibV34ShoulderInertia.jacobiEigenSym(hScaled, nt, eigs, null)
		val svMin = sqrt(max(eigs[0], 0.0))
		val svMax = sqrt(max(eigs[nt - 1], 0.0))
		val cond = if (svMin > 1e-12) svMax / svMin else 999.0

		val hReg = hEff.copyOf()
		for (a in 0 until nt) hReg[a * nt + a] += 1e-6
		val lReg = DoubleArray(nt * nt)
		val diagCov = DoubleArray(nt) { 1e6 }
		if (IkMath.choleskyFactorSpdInPlace(nt, hReg, lReg, 1e-12, false)) {
			val e = DoubleArray(nt)
			val col = DoubleArray(nt)
			for (a in 0 until nt) {
				e.fill(0.0)
				e[a] = 1.0
				if (IkMath.solveFromCholeskyInPlace(nt, lReg, e, col)) diagCov[a] = max(col[a], 0.0)
			}
		}
		return if (dShGated) {
			BoneFisher3d(sqrt(diagCov[0]), 0.0, sqrt(diagCov[1]), cond, svMin)
		} else {
			BoneFisher3d(sqrt(diagCov[0]), sqrt(diagCov[1]), sqrt(diagCov[2]), cond, svMin)
		}
	}

	private fun evalBilatExtraCost(
		zv: DoubleArray,
		nL: Int,
		si3dActive: Boolean,
		si3dWM: Double,
		si3dSigM: Double,
		szLocL: Int,
		szLocR: Int,
		scPairsL: IntArray,
		scPairsR: IntArray,
		nScPairs: Int,
	): Double {
		var c = 0.0
		if (si3dActive) {
			val rL = (zv[1] - si3dWM) / si3dSigM
			val rR = (zv[nL + 1] - si3dWM) / si3dSigM
			c += 0.5 * (rL * rL + rR * rR)
		}
		val rw = (zv[1] - zv[nL + 1]) / BILAT_SIG_W_SH_M
		val ru = (zv[0] - zv[nL + 0]) / BILAT_SIG_L_UA_M
		val rd = (zv[2] - zv[nL + 2]) / BILAT_SIG_D_SH_M
		c += 0.5 * (rw * rw + ru * ru + rd * rd)
		if (szLocL >= 0 && szLocR >= 0) {
			val rz = (zv[szLocL] - zv[nL + szLocR]) / BILAT_SIG_S_Z_M
			c += 0.5 * rz * rz
		}
		for (p in 0 until nScPairs) {
			val rs = (zv[scPairsL[p]] - zv[scPairsR[p]]) / BILAT_SIG_SCURVE_M
			c += 0.5 * rs * rs
		}
		return c
	}

	private fun pushBilatPair(
		zv: DoubleArray,
		h: DoubleArray,
		g: DoubleArray,
		nZ: Int,
		iA: Int,
		iB: Int,
		sig: Double,
	) {
		val invS = 1.0 / sig
		val invS2 = invS * invS
		val r = (zv[iA] - zv[iB]) * invS
		g[iA] += r * invS
		g[iB] -= r * invS
		h[iA * nZ + iA] += invS2
		h[iB * nZ + iB] += invS2
		h[iA * nZ + iB] -= invS2
		h[iB * nZ + iA] -= invS2
	}

	private fun addBilatExtraToNormalEqs(
		zv: DoubleArray,
		h: DoubleArray,
		g: DoubleArray,
		nL: Int,
		nZ: Int,
		si3dActive: Boolean,
		si3dWM: Double,
		si3dSigM: Double,
		szLocL: Int,
		szLocR: Int,
		scPairsL: IntArray,
		scPairsR: IntArray,
		nScPairs: Int,
	) {
		if (si3dActive) {
			val invS2 = 1.0 / (si3dSigM * si3dSigM)
			g[1] += (zv[1] - si3dWM) * invS2
			h[1 * nZ + 1] += invS2
			g[nL + 1] += (zv[nL + 1] - si3dWM) * invS2
			h[(nL + 1) * nZ + (nL + 1)] += invS2
		}
		pushBilatPair(zv, h, g, nZ, 1, nL + 1, BILAT_SIG_W_SH_M)
		pushBilatPair(zv, h, g, nZ, 0, nL + 0, BILAT_SIG_L_UA_M)
		pushBilatPair(zv, h, g, nZ, 2, nL + 2, BILAT_SIG_D_SH_M)
		if (szLocL >= 0 && szLocR >= 0) {
			pushBilatPair(zv, h, g, nZ, szLocL, nL + szLocR, BILAT_SIG_S_Z_M)
		}
		for (p in 0 until nScPairs) {
			pushBilatPair(zv, h, g, nZ, scPairsL[p], scPairsR[p], BILAT_SIG_SCURVE_M)
		}
	}

	private fun polishBilatSide(
		bundle: SolvedArmBundle,
		ctx: ArmCtx,
		xb: DoubleArray,
		savedLb: DoubleArray,
		savedUb: DoubleArray,
		maxPolishIter: Int,
		bilatWallS: Double,
		bilatNfev: Int,
		wSrc: String,
		wStatus: String,
	): CalibV34ArmSingleResult {
		val tSideNs = System.nanoTime()
		System.arraycopy(savedLb, 0, ctx.lb, 0, ctx.nParams)
		System.arraycopy(savedUb, 0, ctx.ub, 0, ctx.nParams)
		val pinBones = intArrayOf(
			ctx.idxLUa, ctx.idxWSh, ctx.idxDSh, ctx.idxKSta, ctx.idxSZ,
			ctx.idxScStart, ctx.idxScStart + 1, ctx.idxScStart + 2, ctx.idxScStart + 3,
		)
		val driftCols = IntArray(ctx.nFreeK) { c -> ctx.idxDriftStart + c }
		val pol = runPosePolish(ctx, xb, savedLb, savedUb, pinBones, driftCols, bundle.driftLockedZero, maxPolishIter)
		restoreBounds(ctx, savedLb, savedUb, driftCols, bundle.driftLockedZero)
		val xFin = pol.xOut.copyOf()
		pinLockedTwistDy(ctx, xFin)
		for (j in 0 until ctx.nParams) xFin[j] = xFin[j].coerceIn(ctx.lb[j], ctx.ub[j])
		updateArmFrozenWeights(ctx, xFin)
		val f3 = computeArm3dBoneFisher(ctx, xFin)
		val localObs = computeArmLocalObsAndPoseHessian(ctx, xFin)
		val sideWall = bundle.result.wallS + 0.5 * bilatWallS + (System.nanoTime() - tSideNs) * 1e-9
		return summarizeArmResult(
			ctx, xFin, bundle.driftAccepted, bundle.chaFisherRatio, bundle.chaDc,
			f3.cond3d, f3.svMin3d, bundle.ridgeGated, localObs.localSigDeg, localObs.localGamma, localObs.hPoseFlat,
			bundle.result.nfev + bilatNfev + pol.nfev, sideWall, wSrc, wStatus, localObs.r9ChestYawInfo,
		)
	}

	private fun runBilateralPass2AndPolish(
		bL: SolvedArmBundle,
		bR: SolvedArmBundle,
		maxPolishIter: Int,
		bilateralWidthObs: CalibV34ShoulderInertia.BilateralWidthObs?,
	): Pair<CalibV34ArmSingleResult, CalibV34ArmSingleResult> {
		val t0Ns = System.nanoTime()
		val ctxL = bL.ctx!!
		val ctxR = bR.ctx!!
		val xL0 = bL.xOpt!!.copyOf()
		val xR0 = bR.xOpt!!.copyOf()
		ctxL.posScale = 1.0
		ctxR.posScale = 1.0
		updateArmFrozenWeights(ctxL, xL0)
		updateArmFrozenWeights(ctxR, xR0)

		val si3dActive = validSi3dObs(bilateralWidthObs)
		val si3dWM: Double
		val si3dSigM: Double
		if (si3dActive && bilateralWidthObs != null) {
			si3dWM = bilateralWidthObs.widthM
			val corrScaleW = sqrt(max(EFF_CORR_TIME_S / max(ctxL.dtS, 1e-4), 1.0))
			si3dSigM = max(bilateralWidthObs.widthStdM / corrScaleW, 0.002) * sqrt(2.0)
			xL0[ctxL.idxWSh] = si3dWM.coerceIn(ctxL.lb[ctxL.idxWSh], ctxL.ub[ctxL.idxWSh])
			xR0[ctxR.idxWSh] = si3dWM.coerceIn(ctxR.lb[ctxR.idxWSh], ctxR.ub[ctxR.idxWSh])
		} else {
			si3dWM = 0.0
			si3dSigM = 1.0
		}

		val colsL = armBoneGripCols(ctxL)
		val colsR = armBoneGripCols(ctxR)
		val nL = colsL.size
		val nR = colsR.size
		val nZ = nL + nR
		val savedLbL = ctxL.lb.copyOf()
		val savedUbL = ctxL.ub.copyOf()
		val savedLbR = ctxR.lb.copyOf()
		val savedUbR = ctxR.ub.copyOf()

		val z = DoubleArray(nZ)
		val lbZ = DoubleArray(nZ)
		val ubZ = DoubleArray(nZ)
		for (i in 0 until nL) {
			z[i] = xL0[colsL[i]]
			lbZ[i] = savedLbL[colsL[i]]
			ubZ[i] = savedUbL[colsL[i]]
		}
		for (i in 0 until nR) {
			z[nL + i] = xR0[colsR[i]]
			lbZ[nL + i] = savedLbR[colsR[i]]
			ubZ[nL + i] = savedUbR[colsR[i]]
		}

		// Pin pose + drift temporarily during bilateral bone solve.
		val keepL = BooleanArray(ctxL.nParams)
		for (c in colsL) keepL[c] = true
		for (j in 0 until ctxL.nParams) {
			if (!keepL[j]) {
				ctxL.lb[j] = xL0[j]
				ctxL.ub[j] = xL0[j]
			}
		}
		val keepR = BooleanArray(ctxR.nParams)
		for (c in colsR) keepR[c] = true
		for (j in 0 until ctxR.nParams) {
			if (!keepR[j]) {
				ctxR.lb[j] = xR0[j]
				ctxR.ub[j] = xR0[j]
			}
		}

		val szLocL = if (ctxL.idxSZ >= 0) colsL.indexOf(ctxL.idxSZ) else -1
		val szLocR = if (ctxR.idxSZ >= 0) colsR.indexOf(ctxR.idxSZ) else -1
		val scPairsL = IntArray(4)
		val scPairsR = IntArray(4)
		var nScPairs = 0
		if (ctxL.idxScStart >= 0 && ctxR.idxScStart >= 0) {
			for (j in 0..3) {
				val cL = ctxL.idxScStart + j
				val cR = ctxR.idxScStart + j
				if ((savedUbL[cL] - savedLbL[cL]) > 1e-9 && (savedUbR[cR] - savedLbR[cR]) > 1e-9) {
					scPairsL[nScPairs] = colsL.indexOf(cL)
					scPairsR[nScPairs] = nL + colsR.indexOf(cR)
					nScPairs++
				}
			}
		}

		for (i in 0 until nZ) z[i] = z[i].coerceIn(lbZ[i], ubZ[i])
		val xL = xL0.copyOf()
		val xR = xR0.copyOf()
		for (i in 0 until nL) xL[colsL[i]] = z[i]
		for (i in 0 until nR) xR[colsR[i]] = z[nL + i]
		var cost = evalArmTotalCost(ctxL, xL, LOSS_CAUCHY, 2.5) +
			evalArmTotalCost(ctxR, xR, LOSS_CAUCHY, 2.5) +
			evalBilatExtraCost(z, nL, si3dActive, si3dWM, si3dSigM, szLocL, szLocR, scPairsL, scPairsR, nScPairs)
		var bilatNfev = 1
		var lam = 1e-3
		val hLFull = DoubleArray(ctxL.nParams * ctxL.nParams)
		val gLFull = DoubleArray(ctxL.nParams)
		val hRFull = DoubleArray(ctxR.nParams * ctxR.nParams)
		val gRFull = DoubleArray(ctxR.nParams)
		val h = DoubleArray(nZ * nZ)
		val g = DoubleArray(nZ)
		val zTry = DoubleArray(nZ)
		val xLTry = xL.copyOf()
		val xRTry = xR.copyOf()

		for (it in 0 until 25) {
			accumulateArmNormalEqs(ctxL, xL, LOSS_CAUCHY, 2.5, true, null, false, hLFull, gLFull)
			accumulateArmNormalEqs(ctxR, xR, LOSS_CAUCHY, 2.5, true, null, false, hRFull, gRFull)
			h.fill(0.0)
			g.fill(0.0)
			for (a in 0 until nL) {
				g[a] = gLFull[colsL[a]]
				for (b in 0 until nL) h[a * nZ + b] = hLFull[colsL[a] * ctxL.nParams + colsL[b]]
			}
			for (a in 0 until nR) {
				g[nL + a] = gRFull[colsR[a]]
				for (b in 0 until nR) h[(nL + a) * nZ + (nL + b)] = hRFull[colsR[a] * ctxR.nParams + colsR[b]]
			}
			addBilatExtraToNormalEqs(z, h, g, nL, nZ, si3dActive, si3dWM, si3dSigM, szLocL, szLocR, scPairsL, scPairsR, nScPairs)

			val freeIdx = IntArray(nZ)
			var nFree = 0
			var gInf = 0.0
			for (i in 0 until nZ) {
				val isFree = !(
					(ubZ[i] - lbZ[i]) <= 1e-12 ||
						(z[i] <= lbZ[i] + 1e-12 && g[i] > 0.0) ||
						(z[i] >= ubZ[i] - 1e-12 && g[i] < 0.0)
					)
				if (isFree) {
					freeIdx[nFree++] = i
					gInf = max(gInf, abs(g[i]))
				}
			}
			if (nFree == 0 || gInf < 1e-3) break

			var accepted = false
			var converged = false
			for (tr in 0 until 8) {
				val hf = DoubleArray(nFree * nFree)
				val gf = DoubleArray(nFree)
				for (a in 0 until nFree) {
					val ia = freeIdx[a]
					gf[a] = -g[ia]
					for (b in 0 until nFree) hf[a * nFree + b] = h[ia * nZ + freeIdx[b]]
					val diag = max(hf[a * nFree + a], 1e-6)
					hf[a * nFree + a] += lam * diag + 1e-9
				}
				val dz = DoubleArray(nFree)
				if (!solveLinearSym(hf, gf, dz, nFree)) {
					lam = min(lam * 10.0, 1e8)
					continue
				}
				System.arraycopy(z, 0, zTry, 0, nZ)
				for (a in 0 until nFree) {
					val ia = freeIdx[a]
					zTry[ia] = (z[ia] + dz[a]).coerceIn(lbZ[ia], ubZ[ia])
				}
				for (i in 0 until nL) xLTry[colsL[i]] = zTry[i]
				for (i in 0 until nR) xRTry[colsR[i]] = zTry[nL + i]
				val cTry = evalArmTotalCost(ctxL, xLTry, LOSS_CAUCHY, 2.5) +
					evalArmTotalCost(ctxR, xRTry, LOSS_CAUCHY, 2.5) +
					evalBilatExtraCost(zTry, nL, si3dActive, si3dWM, si3dSigM, szLocL, szLocR, scPairsL, scPairsR, nScPairs)
				bilatNfev++
				if (cTry < cost) {
					val rel = (cost - cTry) / max(1.0, cost)
					System.arraycopy(zTry, 0, z, 0, nZ)
					System.arraycopy(xLTry, 0, xL, 0, ctxL.nParams)
					System.arraycopy(xRTry, 0, xR, 0, ctxR.nParams)
					cost = cTry
					lam = max(lam * 0.35, 1e-8)
					accepted = true
					if (rel < 1e-8) converged = true
					break
				}
				lam = min(lam * 4.0, 1e8)
			}
			if (!accepted || converged) break
		}

		val bilatWallS = (System.nanoTime() - t0Ns) * 1e-9
		val wSrc = if (si3dActive && bilateralWidthObs != null) bilateralWidthObs.source3d else "optical_only_low_obs"
		val wStatus = if (si3dActive) "OBSERVED" else "LOW_OBS"
		val outL = polishBilatSide(bL, ctxL, xL, savedLbL, savedUbL, maxPolishIter, bilatWallS, bilatNfev, wSrc, wStatus)
		val outR = polishBilatSide(bR, ctxR, xR, savedLbR, savedUbR, maxPolishIter, bilatWallS, bilatNfev, wSrc, wStatus)
		return Pair(outL, outR)
	}

	private fun solveLinearSym(aIn: DoubleArray, bIn: DoubleArray, outX: DoubleArray, n: Int): Boolean {
		val a = aIn.copyOf()
		val b = bIn.copyOf()
		for (col in 0 until n) {
			var piv = col
			var maxAbs = abs(a[col * n + col])
			for (r in col + 1 until n) {
				val v = abs(a[r * n + col])
				if (v > maxAbs) {
					maxAbs = v
					piv = r
				}
			}
			if (maxAbs <= 1e-18 || !maxAbs.isFinite()) return false
			if (piv != col) {
				for (c in col until n) {
					val tmp = a[col * n + c]
					a[col * n + c] = a[piv * n + c]
					a[piv * n + c] = tmp
				}
				val tb = b[col]
				b[col] = b[piv]
				b[piv] = tb
			}
			val diag = a[col * n + col]
			for (r in col + 1 until n) {
				val f = a[r * n + col] / diag
				a[r * n + col] = 0.0
				for (c in col + 1 until n) a[r * n + c] -= f * a[col * n + c]
				b[r] -= f * b[col]
			}
		}
		for (r in n - 1 downTo 0) {
			var s = b[r]
			for (c in r + 1 until n) s -= a[r * n + c] * outX[c]
			val v = s / a[r * n + r]
			if (!v.isFinite()) return false
			outX[r] = v
		}
		return true
	}
}

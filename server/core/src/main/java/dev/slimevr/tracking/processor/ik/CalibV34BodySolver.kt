package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_BODY_3_5HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_GEOM
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_STRAP_4_2HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BODY_IMU_ORDER
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_HEAD
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_HIP
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_HIPS_WIDTH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_LOWER_ARM
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_LOWER_LEG
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_NECK
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_SHOULDERS_DISTANCE
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_SHOULDERS_WIDTH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_UPPER_ARM
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_UPPER_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_UPPER_LEG
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_WAIST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.DEFAULT_FOOT_SHIFT_M
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.DEFAULT_FTS_FOOT_SHIFT_M
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.DEFAULT_H_ANK_RATIO
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_CHUNK_OK
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_DERIV_OBS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_OBSERVED
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_HIP
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_SH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_TH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_NAMES
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_SH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_TH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_WAIST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_BONES
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_IMU
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SENSOR_NAMES
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SUBSYS_HEAD
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SUBSYS_LOWER
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SUBSYS_SVF_BODY
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_HEAD
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.TORSO_IMU_ORDER
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.hasFlag
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.imuToSensor
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.sensorToImu
import java.util.Collections
import java.util.WeakHashMap
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Brick 3B (Stage R8): Decoupled body+legs NLLS solver (`decoupled_v32`:
 * Pass A1 heading/u_rt -> Pass B1 torso + B2 P8 legs -> Pass C1 bones + 2-step floor gate),
 * empirical active-noise SVF drift gate, shared masked Bartlett lag-2 inflation,
 * duration-scaled Brownian spline knots, pinned-column Jacobian pruning, and
 * zero-dense-Jacobian streaming normal-equation accumulation (`-Xmx128M` safe).
 */
internal object CalibV34BodySolver {

	private const val RAD_TO_DEG = IkDefaults.RAD_TO_DEG
	private const val DEG_TO_RAD = IkDefaults.DEG_TO_RAD

	private const val R5_SIGMA_MPS2 = 0.25
	private const val R3_COM_SINTH = 0.02
	private const val R3_DIFF_SINTH = 0.10
	private const val R8_DRIFT_BOUND_RAD = 1.2
	private const val SPINE_COPL_SIGMA_RAD = 0.065
	private const val EFF_CORR_TIME_S = 0.30
	private const val MIN_W_BAL_REL = 1e-3
	private const val PLANTED_EP_THRESH = 0.15
	private const val P1_ISO_U_RIDGE_M = 0.25
	private const val P1_MIN_HC_YAW_INFO = 5.0
	private const val V32_PHI_TOL_DEG = 0.10
	private const val V32_U_TOL_MM = 2.0
	private const val V32_L_TOL_MM = 2.0
	private const val DEFAULT_GTOL = 1e-7
	private const val DRIFT_GATE_H_RATIO = 1.0
	private const val DRIFT_GATE_DC = 0.75
	private const val DRIFT_GATE_MIN_SPAN_DEG = 2.5
	private const val DRIFT_EMP_SIG_FLOOR_MPS2 = 0.15
	private const val DRIFT_KNOT_SPACING_S = 40.0
	private const val DRIFT_KNOT_MAX = 21
	private const val DRIFT_QBI_DT_REF_S = 40.0
	private const val DRIFT_LOW_INFO_REL_FRAC = 0.30
	private const val DRIFT_LOW_INFO_CURV_DAMP = 3.0
	private const val B2_W_CAP = 2.5
	private const val DECOUPLED_MAX_PASSES = 3
	private const val FLOOR_WARN_THRESH_M = 0.075
	private const val V41_DEFAULT_FOOT_SHIFT_M = 0.0
	private const val V41_DEFAULT_BASE_R2_M = 0.040
	private const val V41_DEFAULT_H_AK_M = 0.062
	private const val V41_DEFAULT_L_HP_M = 0.042
	private const val V41_DEFAULT_D_SP_M = 0.0
	private const val HIPS_WIDTH_MIN_M = 0.10
	private const val HIPS_WIDTH_MAX_M = 0.45
	private const val WHP_LP_HZ = 4.5
	private const val WHP_ENV_WIN_S = 1.00
	private const val WHP_ACT_THRESH_MPS2 = 0.15
	private const val WHP_KAPPA_25 = 1.6045
	private const val WHP_TUKEY_K = 4.685
	private const val WHP_TUKEY_SIG_FLOOR = 0.0
	private const val WHP_TUKEY_N_ITER = 30
	private const val WHP_TUKEY_RLX_MULT = 1.35
	private const val WHP_TUKEY_MAX_ATTEMPTS = 4
	private const val WHP_CAUCHY_INIT_C = 1.5
	private const val WHP_COND_MAX = 35.0
	private const val WHP_MIN_NEFF = 200
	private const val WHP_MIN_TUKEY_POS = 80
	private const val WHP_MIN_BILAT_ROWS = 40
	private const val WHP_MIN_ACT_ROWS = 80
	private const val WHP_CAUCHY_INIT_MIN_ROWS = 30
	private const val WHP_CAUCHY_INIT_N_ITER = 20
	private const val WHP_FTZ_EPS = 1.0e-20
	private val WHP_R_COLS = intArrayOf(0, 1, 2, 3, 7, 8, 9)
	private const val R_STAND_MEAN_SHIFT_SIGMA_DEG = 2.0
	private const val R_STAND_MEAN_SHIFT_ITERS = 10
	private const val R_STAND_MEDIAN_ITERS = 10
	private const val R_STAND_MIN_CALM_S = 1.0
	private const val MP_SOFT_CAP_START_M = 0.15
	private const val MP_HARD_CAP_M = 0.18
	private const val MP_SOFT_CAP_SPAN_M = MP_HARD_CAP_M - MP_SOFT_CAP_START_M
	private const val MP_HIP_CORR_MIN_RUN_S = 0.40
	private const val MP_HIP_CORR_MAX_HALF_S = 0.75
	private const val MP_HIP_CORR_MIN_DT_LEG_M = 0.003
	private const val MP_HIP_CORR_LO = 0.50
	private const val MP_HIP_CORR_HI = 0.70
	private const val MP_HIP_REL_ERR_HI = 0.65
	private const val MP_HIP_REL_ERR_LO = 0.45
	private const val DEFAULT_MAX_NFEV = 80
	private const val EPS_FD = 1e-6
	private const val KT_CHUNK = 4096
	private const val KT_CHUNK_SHIFT = 12
	private const val KT_CHUNK_MASK = KT_CHUNK - 1
	private const val KT_CACHE_MAX_BYTES = 8L * 1024L * 1024L
	private const val SVF_PAR_MIN_MS = 256

	@Volatile
	internal var ktCacheEnabled: Boolean = true

	private const val ANAT_NECK = 0.055
	private const val ANAT_SPINE = 0.352
	private const val ANAT_HIP = 0.025
	private const val ANAT_HIPS_WIDTH = 0.1646
	private const val ANAT_THIGH = 0.260
	private const val ANAT_LOWER_LEG = 0.2985

	private const val LOSS_LINEAR = 0
	private const val LOSS_SOFT_L1 = 1
	private const val LOSS_CAUCHY = 2

	private const val SUB_P1_HEADING = 0
	private const val SUB_P2A_TORSO = 1
	private const val SUB_P2B_BONES = 2

	private val BODY_SVF_CANDIDATES_P = intArrayOf(
		IMU_CHEST,
		IMU_WAIST,
		IMU_CHEST,
		IMU_HIP,
		IMU_HIP,
		IMU_L_TH,
		IMU_R_TH,
	)
	private val BODY_SVF_CANDIDATES_C = intArrayOf(
		IMU_WAIST,
		IMU_HIP,
		IMU_HIP,
		IMU_L_TH,
		IMU_R_TH,
		IMU_L_SH,
		IMU_R_SH,
	)

	private class SolvedSnapshot(
		val xOpt: DoubleArray,
		val floorEnforcedZero: Boolean,
		val rawYFloorM: Double,
		val freeEyeHeightM: Double,
		val activeImus: IntArray,
		val svfEdgeP: IntArray,
		val svfEdgeC: IntArray,
	)

	private val solvedSnapshots: MutableMap<CalibV34BodyResult, SolvedSnapshot> =
		Collections.synchronizedMap(WeakHashMap())

	internal fun aliasSolvedSnapshot(src: CalibV34BodyResult, dst: CalibV34BodyResult) {
		if (src === dst) return
		synchronized(solvedSnapshots) {
			val snap = solvedSnapshots[src]
			if (snap != null) solvedSnapshots[dst] = snap
		}
	}

	internal class BlockScales(
		var r1Head: Double = 1.0,
		var r2LegL: Double = 1.0,
		var r2LegR: Double = 1.0,
		var r3FloorL: Double = 1.0,
		var r3FloorR: Double = 1.0,
		var ptTwist: Double = 1.0,
		var ptSag: Double = 1.0,
		var ptCopl: Double = 1.0,
		var ptWhinge: Double = 1.0,
		var ptQlean: Double = 1.0,
		var svfAll: Double = 1.0,
		var priorHipWidth: Double = 1.0,
		var priorBones: Double = 1.0,
		var priorGauge: Double = 1.0,
		var priorGaugeBones: Double = 1.0,
		var priorDy: Double = 1.0,
		var priorDxz: Double = 1.0,
		var priorDyTorsoZero: Double = 0.0,
		var priorDxzTorso: Double = 0.0,
		var priorDxzLegs: Double = 0.0,
		var priorDyCohTorso: Double = 0.0,
		var priorDyCohLegs: Double = 0.0,
		var priorU: Double = 1.0,
		var priorUIso: Double = 0.0,
		var priorDyCoh: Double = 1.0,
		var priorDrift: Double = 1.0,
		var useBlockScales: Boolean = false,
	)

	internal class BodyCtx(
		val precond: CalibV34PrecondResult,
		val regimes: CalibV34RegimesResult,
		val bodyBand: CalibV34BandCopy,
		val mode: String,
		val lockCalBones: Boolean,
		val explicitHAnkM: Double?,
		val yFloorHintM: Double,
		val initBones: DoubleArray,
		val initFootShiftM: Double,
		val yStandHmdM: Double,
		val psi0Init: Double,
		val dtS: Double,
		val t0S: Double,
		val i0: Int,
		val nGrid: Int,
		val activeImus: IntArray,
		val hasAccelBySlot: BooleanArray,
		val slotIdx: IntArray,
		val kImu: Int,
		val hasChest: Boolean,
		val hasWaist: Boolean,
		val hasHip: Boolean,
		val hasLegL: Boolean,
		val hasLegR: Boolean,
		val rStand: Array<DoubleArray>,
		var idxL: IntArray,
		var idxH: IntArray,
		val idxS: IntArray,
		val mL: Int,
		val mH: Int,
		val mS: Int,
		val corrN: Double,
		var wLBal: DoubleArray,
		var wLBalOrig: DoubleArray,
		var wHBal: DoubleArray,
		val sqrtWSOrig: DoubleArray,
		val sqrtWSUnifConst: Double,
		var useUniformSvfW: Boolean,
		var chestSagGuardL: DoubleArray,
		var legLMask: BooleanArray,
		var legRMask: BooleanArray,
		var epL: IntArray,
		val nEpL: Int,
		var epR: IntArray,
		val nEpR: Int,
		var headEp: IntArray,
		val nEpH: Int,
		var sigmaR2L: DoubleArray,
		var sigmaR3L: DoubleArray,
		var sigmaR3ComL: DoubleArray,
		var sigmaR3DiffL: DoubleArray,
		val svfEdgeP: IntArray,
		val svfEdgeC: IntArray,
		val edgeObsS: Array<BooleanArray>,
		val knotT: DoubleArray,
		val fixedK: Int,
		val freeCols: IntArray,
		val nFreeK: Int,
		val effDriftMode: String,
		val tRefDrift: Double,
		val bRefDrift: DoubleArray,
		val segLowInfo: BooleanArray,
		val driftRatePriorDpm: Double,
		val bonesStart: Int,
		val nBones: Int,
		val yFloorIdx: Int,
		val psi0Idx: Int,
		val w6tIdx: Int,
		val phiStart: Int,
		val dyStart: Int,
		val dxzStart: Int,
		val uStart: Int,
		val uEnd: Int,
		val uEdgeOff: IntArray,
		val driftStart: Int,
		val driftEnd: Int,
		val nParams: Int,
		var lb: DoubleArray,
		var ub: DoubleArray,
		val x0: DoubleArray,
		val uPriorVec: DoubleArray,
		val sigDy: DoubleArray,
		val sigDx: DoubleArray,
		val sigDz: DoubleArray,
		val torsoOmegaX: Array<FloatArray?>,
		val torsoOmegaY: Array<FloatArray?>,
		val torsoOmegaZ: Array<FloatArray?>,
		var pC7H: DoubleArray,
		var r3RollScaleL: DoubleArray,
		val sagNormInv: Double,
		val twistNormInv: Double,
		val coplNormInvHip: Double,
		val coplNormInvWaist: Double,
		val whingeNormInv: DoubleArray,
		val qleanNormInv: DoubleArray,
		val qleanPlanGate: DoubleArray,
		val scales: BlockScales = BlockScales(),
		var lastGInf: Double = 0.0,
		var p1HcYawInfo: Double = 0.0,
		var hcYawObs: Boolean = true,
		var ktRot: Array<Array<DoubleArray>?>? = null,
		var svfEdgeScaleOverride: DoubleArray? = null,
		var lbLockedSlots: IntArray = IntArray(0),
		val enableLowerBodySolver: Boolean = true,
		val headOpticalLeadMode: String = "head_r8",
		val r8HcTauS: Double = 0.0,
		val r8R1TauS: Double = 0.0,
		val lyingOnlyClip: Boolean = false,
		val imuYBiasMps2: DoubleArray = DoubleArray(NUM_IMU),
		var pHmdLX: FloatArray? = null,
		var pHmdLY: FloatArray? = null,
		var pHmdLZ: FloatArray? = null,
		var rHmdL: Array<FloatArray>? = null, // 9 scalar FloatArray(mL)
		var pHmdHX: FloatArray? = null,
		var pHmdHY: FloatArray? = null,
		var pHmdHZ: FloatArray? = null,
		var rHmdH: Array<FloatArray>? = null, // 9 scalar FloatArray(mH)
		var aHeadSX: FloatArray? = null,
		var aHeadSY: FloatArray? = null,
		var aHeadSZ: FloatArray? = null,
		var kHeadS: Array<FloatArray>? = null, // 9 scalar FloatArray(mS)
		var effChRotScale: Boolean = true,
		var chSqrtRotScaleS: FloatArray? = null,
		val rStandI0: Int = -1,
		val rStandAnchorSource: String = "stand_anchor",
		val rStandChestYawIdx: Int = -1,
	) {
		fun releaseSvfScratch() {
			ktRot = null
			aHeadSX = null
			aHeadSY = null
			aHeadSZ = null
			kHeadS = null
			chSqrtRotScaleS = null
		}

		fun sqrtWLAt(k: Int): Double = sqrt(max(0.0, wLBal[k]))

		fun sqrtWHAt(k: Int): Double = sqrt(max(0.0, wHBal[k]))

		fun sqrtWSAt(k: Int): Double = if (useUniformSvfW) sqrtWSUnifConst else sqrtWSOrig[k]

		fun plantedLAt(k: Int): Double {
			val g = idxL[k]
			return regimes.plantedLW[g].toDouble().coerceIn(0.0, 1.0) *
				regimes.nonSeatedW[g].toDouble().coerceIn(0.0, 1.0)
		}

		fun plantedRAt(k: Int): Double {
			val g = idxL[k]
			return regimes.plantedRW[g].toDouble().coerceIn(0.0, 1.0) *
				regimes.nonSeatedW[g].toDouble().coerceIn(0.0, 1.0)
		}

		fun bendExcAt(k: Int): Double {
			val src = regimes.bendExcCleanW ?: regimes.bendExcW
			return src[idxL[k]].toDouble().coerceIn(0.0, 1.0)
		}

		fun nonSeatedCleanAt(k: Int): Double {
			val src = regimes.nonSeatedCleanW ?: regimes.nonSeatedW
			return src[idxL[k]].toDouble().coerceIn(0.0, 1.0)
		}

		fun releaseTorsoExportScratch() {
			for (i in torsoOmegaX.indices) {
				torsoOmegaX[i] = null
				torsoOmegaY[i] = null
				torsoOmegaZ[i] = null
			}
			chestSagGuardL = DoubleArray(0)
		}

		fun releaseHeadExportScratch() {
			pC7H = DoubleArray(0)
			wHBal = DoubleArray(0)
			headEp = IntArray(0)
			idxH = IntArray(0)
			pHmdHX = null
			pHmdHY = null
			pHmdHZ = null
			rHmdH = null
		}

		fun releaseLowerExportScratch() {
			wLBal = DoubleArray(0)
			wLBalOrig = DoubleArray(0)
			sigmaR2L = DoubleArray(0)
			sigmaR3L = DoubleArray(0)
			sigmaR3ComL = DoubleArray(0)
			sigmaR3DiffL = DoubleArray(0)
			r3RollScaleL = DoubleArray(0)
			epL = IntArray(0)
			epR = IntArray(0)
			idxL = IntArray(0)
			legLMask = BooleanArray(0)
			legRMask = BooleanArray(0)
			pHmdLX = null
			pHmdLY = null
			pHmdLZ = null
			rHmdL = null
		}
	}

	private class DriftGateReport(
		val active: BooleanArray,
		val hRatio: DoubleArray,
		val dC: DoubleArray,
		val estSpanDeg: DoubleArray,
	)

	private class SolveOutcome(
		val xOpt: DoubleArray,
		val totalNfev: Int,
		val driftGate: DriftGateReport,
		val p8Result: CalibV34P8Result?,
		val rawYFloorM: Double,
		val freeEyeHeightM: Double,
		val floorEnforcedZero: Boolean,
		val floorStatus: String,
		val kneeResult: CalibV34KneeResult? = null,
		val lowerBodyLocks: CalibV34LowerBodyLocks? = null,
		val floorHeightWarning: Boolean = false,
		val suggestedFloorOffsetM: Double? = null,
	)

	/**
	 * Shared masked Bartlett lag-2 Newey-West autocorrelation inflation factor `g_ac`.
	 * Masks strictly active non-zero rows (`sum(|row|) > 1e-15`), requires `m >= 4`,
	 * and applies lag-1 (`2/3`) and lag-2 (`1/3`) weights with `m / (m - lag)` scaling.
	 */
	fun bartlettLag2Inflation(res: DoubleArray, nSamples: Int, lo: Double = 1.0, hi: Double = 3.0): Double {
		if (res.isEmpty() || nSamples < 4) return 1.0
		val ndim: Int
		val nRows: Int
		if (res.size % nSamples == 0) {
			ndim = res.size / nSamples
			nRows = nSamples
		} else {
			ndim = 1
			nRows = res.size
		}
		val actRows = IntArray(nRows)
		var m = 0
		for (r in 0 until nRows) {
			val base = r * ndim
			var sAbs = 0.0
			for (d in 0 until ndim) sAbs += abs(res[base + d])
			if (sAbs > 1e-15) actRows[m++] = r
		}
		if (m < 4) return 1.0
		var sum0 = 0.0
		for (i in 0 until m) {
			val base = actRows[i] * ndim
			for (d in 0 until ndim) {
				val v = res[base + d]
				sum0 += v * v
			}
		}
		val c0 = sum0 / (m.toDouble() * ndim.toDouble())
		if (!c0.isFinite() || c0 <= 1e-18) return 1.0
		var sum1 = 0.0
		for (i in 0 until m - 1) {
			val b0 = actRows[i] * ndim
			val b1 = actRows[i + 1] * ndim
			for (d in 0 until ndim) sum1 += res[b1 + d] * res[b0 + d]
		}
		var sum2 = 0.0
		for (i in 0 until m - 2) {
			val b0 = actRows[i] * ndim
			val b2 = actRows[i + 2] * ndim
			for (d in 0 until ndim) sum2 += res[b2 + d] * res[b0 + d]
		}
		val r1 = (sum1 / ((m - 1).toDouble() * ndim.toDouble())) / c0
		val r2 = (sum2 / ((m - 2).toDouble() * ndim.toDouble())) / c0
		val g = 1.0 + 2.0 * ((2.0 / 3.0) * r1 + (1.0 / 3.0) * r2)
		return if (g.isFinite()) g.coerceIn(lo, hi) else 1.0
	}

	fun runBodyLegsSolve(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		coarse: CalibV34CoarseResult,
		bodyBand: CalibV34BandCopy,
		config: CalibV34Config,
		segmentMask: CalibV34SegmentMask = CalibV34SegmentMask(),
		initState: CalibV34BodyResult? = null,
		exportChannelResiduals: Boolean = false,
	): CalibV34BodyResult {
		val tStartNs = System.nanoTime()
		val ctx = buildProblemContext(
			precond = precond,
			polarity = polarity,
			regimes = regimes,
			balance = balance,
			coarse = coarse,
			bodyBand = bodyBand,
			config = config,
			segmentMask = segmentMask,
			initState = initState,
		)
		val initSnap = if (initState != null) solvedSnapshots[initState] else null
		val pinInitFl0 = false // v4.1: Guardian y = 0 is strictly a read-only offset check
		applyBasePins(ctx, pinInitFl0)

		val outcome = solveDecoupledV32(
			ctx = ctx,
			precond = precond,
			regimes = regimes,
			balance = balance,
			segmentMask = segmentMask,
			maxNfev = DEFAULT_MAX_NFEV,
			initState = initState,
			initSnap = initSnap,
			pinInitFl0 = pinInitFl0,
		)
		setFullContext(ctx)
		updateFrozenWeights(ctx, outcome.xOpt)
		val wallS = (System.nanoTime() - tStartNs) * 1e-9
		return buildBodyResult(ctx, outcome, exportChannelResiduals, wallS)
	}

	internal class R11BodyEvalCache internal constructor(
		internal val ctx: BodyCtx,
		internal val baseX: DoubleArray,
	)

	internal class R11FrozenScratch internal constructor(
		val pC7H: DoubleArray,
		val r3RollScaleL: DoubleArray,
	)

	internal fun createR11FrozenScratch(cache: R11BodyEvalCache): R11FrozenScratch = R11FrozenScratch(
		pC7H = DoubleArray(cache.ctx.mH * 3),
		r3RollScaleL = DoubleArray(cache.ctx.mL),
	)

	/**
	 * Build reusable R11 body evaluation context and base state for fast repeated
	 * perturbed R11 evaluations (`evalBodyStatsForR11Cached`).
	 */
	fun buildR11BodyEvalCache(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		coarse: CalibV34CoarseResult,
		bodyBand: CalibV34BandCopy,
		config: CalibV34Config,
		segmentMask: CalibV34SegmentMask,
		r8Base: CalibV34BodyResult,
		buildKtCache: Boolean = true,
	): R11BodyEvalCache {
		val ctx = buildProblemContext(
			precond = precond,
			polarity = polarity,
			regimes = regimes,
			balance = balance,
			coarse = coarse,
			bodyBand = bodyBand,
			config = config,
			segmentMask = segmentMask,
			initState = r8Base,
			buildKtCache = buildKtCache,
		)
		val pinFl0 = false // v4.1: single free-floor solve; never pin y_floor = 0
		applyBasePins(ctx, pinFl0)
		ctx.useUniformSvfW = true
		ctx.scales.useBlockScales = true
		setR11R12DataScales(ctx.scales)
		return R11BodyEvalCache(ctx, ctx.x0.copyOf())
	}

	/**
	 * Evaluate R8 Cauchy-2.5 deviance & effective sample count using a prebuilt
	 * [R11BodyEvalCache]. Bit-exact with [evalBodyStatsForR11].
	 * Returns `[devRaw, effN, rss]`.
	 */
	fun evalBodyStatsForR11Cached(
		cache: R11BodyEvalCache,
		r8Base: CalibV34BodyResult,
		perturbedPhiRad: DoubleArray,
		perturbedDyRad: DoubleArray,
		perturbedDxRad: DoubleArray,
		perturbedDzRad: DoubleArray,
		perturbedURt: Array<DoubleArray>,
		frozenScratch: R11FrozenScratch? = null,
	): DoubleArray {
		val ctx = cache.ctx
		val x = cache.baseX.copyOf()
		applyPerturbedR11State(ctx, x, r8Base, perturbedPhiRad, perturbedDyRad, perturbedDxRad, perturbedDzRad, perturbedURt)
		val pC7H = frozenScratch?.pC7H ?: ctx.pC7H
		val r3Roll = frozenScratch?.r3RollScaleL ?: ctx.r3RollScaleL
		updateFrozenWeightsInto(ctx, x, pC7H, r3Roll)

		val stats = DoubleArray(3) // [devRaw, effN, rss]
		val dummyH = DoubleArray(0)
		val dummyG = DoubleArray(0)
		evalAndAccumR1Head(ctx, x, LOSS_CAUCHY, 2.5, 1.0, false, dummyH, dummyG, stats, null, pC7H)
		evalAndAccumLowerR2R3(ctx, x, LOSS_CAUCHY, 2.5, 1.0, 1.0, 1.0, 1.0, false, dummyH, dummyG, stats, null, null, r3Roll)
		evalAndAccumSvfEdges(ctx, x, LOSS_CAUCHY, 2.5, null, -1, false, dummyH, dummyG, stats, null, allowParallel = false)
		return stats
	}

	/**
	 * Evaluate R8 Cauchy-2.5 deviance & effective sample count with `w_S_unif` and
	 * legacy `R6_KNEE` disabled (P8 dynamic deviance is added by R11 via [CalibV34LegP8]).
	 * Returns `[devRaw, effN, rss]`.
	 */
	fun evalBodyStatsForR11(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		coarse: CalibV34CoarseResult,
		bodyBand: CalibV34BandCopy,
		config: CalibV34Config,
		segmentMask: CalibV34SegmentMask,
		r8Base: CalibV34BodyResult,
		perturbedPhiRad: DoubleArray,
		perturbedDyRad: DoubleArray,
		perturbedDxRad: DoubleArray,
		perturbedDzRad: DoubleArray,
		perturbedURt: Array<DoubleArray>,
	): DoubleArray {
		val cache = buildR11BodyEvalCache(
			precond = precond,
			polarity = polarity,
			regimes = regimes,
			balance = balance,
			coarse = coarse,
			bodyBand = bodyBand,
			config = config,
			segmentMask = segmentMask,
			r8Base = r8Base,
			buildKtCache = false,
		)
		return evalBodyStatsForR11Cached(
			cache = cache,
			r8Base = r8Base,
			perturbedPhiRad = perturbedPhiRad,
			perturbedDyRad = perturbedDyRad,
			perturbedDxRad = perturbedDxRad,
			perturbedDzRad = perturbedDzRad,
			perturbedURt = perturbedURt,
		)
	}

	/**
	 * Compute R8 Gauss-Newton data + prior + dynamic-only Hessians for R12 Fisher
	 * observability (with legacy `R6_KNEE` excluded so R12 injects exact P8 6x6 `H_dyn`).
	 */
	fun computeBodyHessianForR12(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		coarse: CalibV34CoarseResult,
		bodyBand: CalibV34BandCopy,
		config: CalibV34Config,
		segmentMask: CalibV34SegmentMask,
		r8: CalibV34BodyResult,
	): CalibV34BodyHessian {
		val ctx = buildProblemContext(
			precond = precond,
			polarity = polarity,
			regimes = regimes,
			balance = balance,
			coarse = coarse,
			bodyBand = bodyBand,
			config = config,
			segmentMask = segmentMask,
			initState = r8,
			buildKtCache = false,
		)
		val snap = solvedSnapshots[r8]
		val pinFl0 = false // v4.1: single free-floor solve; never pin y_floor = 0
		applyBasePins(ctx, pinFl0)
		val x = ctx.x0.copyOf()
		val nP = ctx.nParams
		val pinned = BooleanArray(nP) { (ctx.ub[it] - ctx.lb[it]) <= 1e-12 }

		ctx.useUniformSvfW = true
		ctx.scales.useBlockScales = true
		setR11R12DataScales(ctx.scales)
		updateFrozenWeights(ctx, x)

		// Compute per-channel decimated Bartlett lag-2 inflation factors (streaming SVF + cleared chMap for -Xmx128M)
		val corrNInt = max(1, (EFF_CORR_TIME_S / max(ctx.dtS, 1e-6)).roundToInt())
		val chMap = LinkedHashMap<String, CalibV34ChannelResidual>(4)
		val stats = DoubleArray(3)
		val emptyArr = DoubleArray(0)
		evalAndAccumR1Head(ctx, x, LOSS_LINEAR, 1.0, 1.0, false, emptyArr, emptyArr, stats, chMap)
		val invGR1 = 1.0 / channelBartlettDecim(chMap["R1_HEAD"], corrNInt)
		chMap.clear()

		evalAndAccumLowerR2R3(ctx, x, LOSS_LINEAR, 1.0, 1.0, 1.0, 1.0, 1.0, false, emptyArr, emptyArr, stats, chMap)
		val invGR2L = 1.0 / channelBartlettDecim(chMap["R2_LEG_L"], corrNInt)
		val invGR2R = 1.0 / channelBartlettDecim(chMap["R2_LEG_R"], corrNInt)
		val invGR3L = 1.0 / channelBartlettDecim(chMap["R3_FLOOR_L"], corrNInt)
		val invGR3R = 1.0 / channelBartlettDecim(chMap["R3_FLOOR_R"], corrNInt)
		chMap.clear()

		val nEdges = ctx.svfEdgeP.size
		val invGSvf = DoubleArray(nEdges)
		val nDecS = if (ctx.mS > 0) (ctx.mS + corrNInt - 1) / corrNInt else 0
		val decS = DoubleArray(nDecS * 3)
		for (e in 0 until nEdges) {
			decS.fill(0.0)
			evalAndAccumSvfEdges(ctx, x, LOSS_LINEAR, 1.0, null, e, false, emptyArr, emptyArr, stats, null, corrNInt, decS, null)
			val gAc = if (ctx.mS >= 4 && nDecS >= 4) bartlettLag2Inflation(decS, nDecS, 1.0, 12.0) else 1.0
			invGSvf[e] = 1.0 / gAc
		}

		val hData = DoubleArray(nP * nP)
		val hDynOnly = DoubleArray(nP * nP)
		val hPrior = DoubleArray(nP * nP)
		val hDriftPrior = DoubleArray(nP * nP)
		val gTmp = DoubleArray(nP)

		// Accumulate dynamic-only SVF into hDynOnly first, then copy into hData
		evalAndAccumSvfEdges(ctx, x, LOSS_LINEAR, 1.0, invGSvf, -1, true, hDynOnly, gTmp, null, null)
		System.arraycopy(hDynOnly, 0, hData, 0, nP * nP)

		// Add static kinematic data channels (R1_HEAD, R2_LEG_L/R, R3_FLOOR_L/R) into hData.
		// Temporarily unpin yFloorIdx when pinFl0 so R12 can query raw floor uncertainty without
		// altering pinnedMask or any other entry of hData.
		gTmp.fill(0.0)
		evalAndAccumR1Head(ctx, x, LOSS_LINEAR, 1.0, invGR1, true, hData, gTmp, null, null)
		val savedFlLb = ctx.lb[ctx.yFloorIdx]
		val savedFlUb = ctx.ub[ctx.yFloorIdx]
		if (pinFl0 && ctx.yFloorIdx in 0 until nP) {
			ctx.lb[ctx.yFloorIdx] = min(ctx.yStandHmdM - 3.5, ctx.yFloorHintM - 0.5)
			ctx.ub[ctx.yFloorIdx] = max(ctx.yStandHmdM + 1.5, ctx.yFloorHintM + 0.5)
		}
		try {
			evalAndAccumLowerR2R3(ctx, x, LOSS_LINEAR, 1.0, invGR2L, invGR2R, invGR3L, invGR3R, true, hData, gTmp, null, null)
		} finally {
			ctx.lb[ctx.yFloorIdx] = savedFlLb
			ctx.ub[ctx.yFloorIdx] = savedFlUb
		}

		// Accumulate all priors (PT_* + PRIOR_*) into hPrior, and PRIOR_DRIFT into hDriftPrior
		gTmp.fill(0.0)
		evalAndAccumTorsoPriors(ctx, x, LOSS_LINEAR, 1.0, true, hPrior, gTmp)
		evalAndAccumSmallPriors(ctx, x, false, true, hPrior, gTmp)
		gTmp.fill(0.0)
		evalAndAccumSmallPriors(ctx, x, true, true, hDriftPrior, gTmp)

		// Physical gyro drift-rate smoothness ONLY into hData and hDynOnly (zero psi0/phi/dy prior leakage!)
		for (k in 0 until nP * nP) {
			hData[k] += hDriftPrior[k]
			hDynOnly[k] += hDriftPrior[k]
		}
		symmetrizeInPlace(hData, nP)
		symmetrizeInPlace(hDynOnly, nP)
		symmetrizeInPlace(hPrior, nP)

		val phiColByImu = IntArray(NUM_IMU) { -1 }
		val dyColByImu = IntArray(NUM_IMU) { -1 }
		val dxzColByImu = IntArray(NUM_IMU) { -1 }
		for (i in 0 until ctx.kImu) {
			val s = ctx.activeImus[i]
			phiColByImu[s] = ctx.phiStart + i
			dyColByImu[s] = ctx.dyStart + i
			dxzColByImu[s] = ctx.dxzStart + 2 * i
		}
		val dof = max(1.0, stats[1] - nP.toDouble())
		val s2Eff = max(1.0, stats[2] / dof)

		var uHipLThCol = -1
		var uHipRThCol = -1
		for (e in ctx.svfEdgeP.indices) {
			if (ctx.svfEdgeP[e] != S_HEAD && sensorToImu(ctx.svfEdgeP[e]) == IMU_HIP) {
				if (ctx.svfEdgeC[e] == IMU_L_TH) uHipLThCol = ctx.uEdgeOff[e]
				if (ctx.svfEdgeC[e] == IMU_R_TH) uHipRThCol = ctx.uEdgeOff[e]
			}
		}
		return CalibV34BodyHessian(
			nParams = nP,
			activeImus = ctx.activeImus.copyOf(),
			psi0Idx = ctx.psi0Idx,
			phiColByImu = phiColByImu,
			dyColByImu = dyColByImu,
			dxzColByImu = dxzColByImu,
			pinnedMask = pinned,
			hData = hData,
			hPrior = hPrior,
			hDynOnly = hDynOnly,
			s2Eff = s2Eff,
			bonesStart = ctx.bonesStart,
			yFloorIdx = ctx.yFloorIdx,
			lockCalBones = ctx.lockCalBones,
			uHipLThCol = uHipLThCol,
			uHipRThCol = uHipRThCol,
		)
	}

	private fun prepareFloorSensP2bCtx(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		coarse: CalibV34CoarseResult,
		bodyBand: CalibV34BandCopy,
		config: CalibV34Config,
		segmentMask: CalibV34SegmentMask,
		r8: CalibV34BodyResult,
	): Pair<BodyCtx, DoubleArray> {
		val ctx = buildProblemContext(
			precond = precond,
			polarity = polarity,
			regimes = regimes,
			balance = balance,
			coarse = coarse,
			bodyBand = bodyBand,
			config = config,
			segmentMask = segmentMask,
			initState = r8,
			buildKtCache = false,
		)
		applyBasePins(ctx, false)
		val x = ctx.x0.copyOf()
		val lbPerm = ctx.lb.copyOf()
		val ubPerm = ctx.ub.copyOf()
		val lbBoneCur = r8.lowerBodyLocks
		if (lbBoneCur != null) applyLbBoneLocks(ctx, lbBoneCur, lbPerm, ubPerm, x)
		if (!ctx.lockCalBones && ctx.nBones > 5) {
			val wHpIdx = ctx.bonesStart + 5
			val wHpUse = x[wHpIdx].coerceIn(lbPerm[wHpIdx], ubPerm[wHpIdx])
			lbPerm[wHpIdx] = wHpUse
			ubPerm[wHpIdx] = wHpUse
			x[wHpIdx] = wHpUse
		}

		setPassScales(ctx.scales, SUB_P2B_BONES)
		ctx.useUniformSvfW = true
		ctx.effChRotScale = false
		ctx.wLBal = ctx.wLBalOrig
		applyV32Pins(ctx, lbPerm, ubPerm, x, SUB_P2B_BONES, null, false, false)
		return Pair(ctx, x)
	}

	/**
	 * Solve the Pass-2B free-floor subproblem at a perturbed [segmentMask] (for
	 * `floor_sensitivity.py` Parts 2 and 3) and return the converged `y_floor` (m).
	 */
	internal fun solveFloorProbeP2b(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		coarse: CalibV34CoarseResult,
		bodyBand: CalibV34BandCopy,
		config: CalibV34Config,
		segmentMask: CalibV34SegmentMask,
		r8: CalibV34BodyResult,
		maxNfev: Int = 80,
	): Double {
		val (ctx, x) = prepareFloorSensP2bCtx(
			precond = precond,
			polarity = polarity,
			regimes = regimes,
			balance = balance,
			coarse = coarse,
			bodyBand = bodyBand,
			config = config,
			segmentMask = segmentMask,
			r8 = r8,
		)
		val budget = min(maxNfev, 80)
		ctx.svfEdgeScaleOverride = buildP2bSvfOverride(ctx)
		return try {
			val (xOpt, _) = solveTwoStage(ctx, x, budget)
			if (ctx.yFloorIdx in xOpt.indices) xOpt[ctx.yFloorIdx] else Double.NaN
		} finally {
			ctx.svfEdgeScaleOverride = null
		}
	}

	/**
	 * Compute the local Pass-2B free-floor IRLS Gauss-Newton Hessian (Cauchy `f_scale = 2.5`,
	 * zero Bartlett `g_ac` inflation, zero drift/torso/mount priors) matching
	 * `floor_sensitivity.py:_compute_local_sigma_floor_cm` verbatim.
	 */
	internal fun computeFloorSensHessianP2b(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		coarse: CalibV34CoarseResult,
		bodyBand: CalibV34BandCopy,
		config: CalibV34Config,
		segmentMask: CalibV34SegmentMask,
		r8: CalibV34BodyResult,
	): CalibV34BodyHessian {
		val (ctx, x) = prepareFloorSensP2bCtx(
			precond = precond,
			polarity = polarity,
			regimes = regimes,
			balance = balance,
			coarse = coarse,
			bodyBand = bodyBand,
			config = config,
			segmentMask = segmentMask,
			r8 = r8,
		)

		val nP = ctx.nParams
		val pinned = BooleanArray(nP)
		for (j in 0 until nP) pinned[j] = (ctx.ub[j] - ctx.lb[j]) <= 1e-12

		val hData = DoubleArray(nP * nP)
		val hPrior = DoubleArray(nP * nP)
		val gTmp = DoubleArray(nP)

		ctx.svfEdgeScaleOverride = buildP2bSvfOverride(ctx)
		try {
			updateFrozenWeights(ctx, x)
			evalAndAccumSvfEdges(ctx, x, LOSS_CAUCHY, 2.5, null, -1, true, hData, gTmp, null, null)
			gTmp.fill(0.0)
			evalAndAccumR1Head(ctx, x, LOSS_CAUCHY, 2.5, 1.0, true, hData, gTmp, null, null)
			gTmp.fill(0.0)
			evalAndAccumLowerR2R3(ctx, x, LOSS_CAUCHY, 2.5, 1.0, 1.0, 1.0, 1.0, true, hData, gTmp, null, null)
			gTmp.fill(0.0)
			evalAndAccumSmallPriors(ctx, x, false, true, hPrior, gTmp)
		} finally {
			ctx.svfEdgeScaleOverride = null
		}

		symmetrizeInPlace(hData, nP)
		symmetrizeInPlace(hPrior, nP)

		val phiColByImu = IntArray(NUM_IMU) { -1 }
		val dyColByImu = IntArray(NUM_IMU) { -1 }
		val dxzColByImu = IntArray(NUM_IMU) { -1 }
		for (i in 0 until ctx.kImu) {
			val s = ctx.activeImus[i]
			phiColByImu[s] = ctx.phiStart + i
			dyColByImu[s] = ctx.dyStart + i
			dxzColByImu[s] = ctx.dxzStart + 2 * i
		}
		var uHipLThCol = -1
		var uHipRThCol = -1
		for (e in ctx.svfEdgeP.indices) {
			if (ctx.svfEdgeP[e] != S_HEAD && sensorToImu(ctx.svfEdgeP[e]) == IMU_HIP) {
				if (ctx.svfEdgeC[e] == IMU_L_TH) uHipLThCol = ctx.uEdgeOff[e]
				if (ctx.svfEdgeC[e] == IMU_R_TH) uHipRThCol = ctx.uEdgeOff[e]
			}
		}
		return CalibV34BodyHessian(
			nParams = nP,
			activeImus = ctx.activeImus.copyOf(),
			psi0Idx = ctx.psi0Idx,
			phiColByImu = phiColByImu,
			dyColByImu = dyColByImu,
			dxzColByImu = dxzColByImu,
			pinnedMask = pinned,
			hData = hData,
			hPrior = hPrior,
			hDynOnly = DoubleArray(0),
			s2Eff = 1.0,
			bonesStart = ctx.bonesStart,
			yFloorIdx = ctx.yFloorIdx,
			lockCalBones = ctx.lockCalBones,
			uHipLThCol = uHipLThCol,
			uHipRThCol = uHipRThCol,
		)
	}

	// -----------------------------------------------------------------------
	// Math & signal helpers
	// -----------------------------------------------------------------------

	private fun smoothstep(x: Double): Double {
		val t = x.coerceIn(0.0, 1.0)
		return t * t * (3.0 - 2.0 * t)
	}

	private fun sigmoid(x: Double): Double = 1.0 / (1.0 + exp(-x.coerceIn(-40.0, 40.0)))

	private fun so3ExpDxz(dx: Double, dz: Double, out9: DoubleArray) {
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

	private fun rotYMulMat3CosSin(c: Double, s: Double, m: DoubleArray, out9: DoubleArray) {
		val m0 = m[0]
		val m1 = m[1]
		val m2 = m[2]
		val m3 = m[3]
		val m4 = m[4]
		val m5 = m[5]
		val m6 = m[6]
		val m7 = m[7]
		val m8 = m[8]
		out9[0] = c * m0 + s * m6
		out9[1] = c * m1 + s * m7
		out9[2] = c * m2 + s * m8
		out9[3] = m3
		out9[4] = m4
		out9[5] = m5
		out9[6] = -s * m0 + c * m6
		out9[7] = -s * m1 + c * m7
		out9[8] = -s * m2 + c * m8
	}

	private fun rotYMulMat3(ang: Double, m: DoubleArray, out9: DoubleArray) {
		rotYMulMat3CosSin(cos(ang), sin(ang), m, out9)
	}

	private fun quatAtToMat3(s: CalibV34PrecondSensor, idx: Int, out9: DoubleArray) {
		IkMath.quatToMat3(
			s.qx[idx].toDouble(),
			s.qy[idx].toDouble(),
			s.qz[idx].toDouble(),
			s.qw[idx].toDouble(),
			out9,
			0,
		)
	}

	private fun computeRtAt(s: CalibV34PrecondSensor, rStand9: DoubleArray, idx: Int, tmp9: DoubleArray, out9: DoubleArray) {
		quatAtToMat3(s, idx, tmp9)
		IkMath.mat3MulTransB(tmp9, 0, rStand9, 0, out9, 0)
	}

	private fun computeKtAt(bs: CalibV34BandSensor, rStand9: DoubleArray, idx: Int, tmp9: DoubleArray, out9: DoubleArray) {
		val kArr = bs.k!!
		for (c in 0 until 9) tmp9[c] = kArr[c][idx].toDouble()
		IkMath.mat3MulTransB(tmp9, 0, rStand9, 0, out9, 0)
	}

	private fun maskedBoxMean(x: DoubleArray, mask: BooleanArray, winS: Double, gridHz: Double, fillVal: Double): DoubleArray {
		val n = x.size
		val w = max(1, (winS * gridHz).roundToInt())
		val out = DoubleArray(n) { fillVal }
		if (n == 0) return out
		if (w <= 1 || n == 1) {
			for (i in 0 until n) if (mask[i] && x[i].isFinite()) out[i] = x[i]
			return out
		}
		val psX = DoubleArray(n + 1)
		val psM = DoubleArray(n + 1)
		for (i in 0 until n) {
			val ok = mask[i] && x[i].isFinite()
			psX[i + 1] = psX[i] + if (ok) x[i] else 0.0
			psM[i + 1] = psM[i] + if (ok) 1.0 else 0.0
		}
		val half = w / 2
		val x0 = if (mask[0] && x[0].isFinite()) x[0] else 0.0
		val m0 = if (mask[0] && x[0].isFinite()) 1.0 else 0.0
		val xL = if (mask[n - 1] && x[n - 1].isFinite()) x[n - 1] else 0.0
		val mL = if (mask[n - 1] && x[n - 1].isFinite()) 1.0 else 0.0
		val minDen = 0.20 / max(1.0, w.toDouble())
		val invW = 1.0 / w.toDouble()
		for (i in 0 until n) {
			val lo = i - half
			val hi = lo + w - 1
			var sx = 0.0
			var sm = 0.0
			if (lo < 0) {
				val pad = -lo
				sx += pad * x0
				sm += pad * m0
			}
			if (hi >= n) {
				val pad = hi - (n - 1)
				sx += pad * xL
				sm += pad * mL
			}
			val a = max(0, lo)
			val b = min(n - 1, hi)
			if (a <= b) {
				sx += psX[b + 1] - psX[a]
				sm += psM[b + 1] - psM[a]
			}
			val den = sm * invW
			if (den > minDen) out[i] = (sx * invW) / max(den, 1e-12)
		}
		return out
	}

	private fun maskedBoxRms(x: DoubleArray, mask: BooleanArray, winS: Double, gridHz: Double): DoubleArray {
		val x2 = DoubleArray(x.size) { x[it] * x[it] }
		val m2 = maskedBoxMean(x2, mask, winS, gridHz, 0.0)
		for (i in m2.indices) m2[i] = sqrt(max(0.0, m2[i]))
		return m2
	}

	private fun slidingMaxNearest(x: DoubleArray, winN: Int): DoubleArray {
		val n = x.size
		if (n <= 1 || winN <= 1) return x.copyOf()
		val out = DoubleArray(n)
		val half = winN / 2
		val dq = IntArray(n)
		var head = 0
		var tail = 0
		var prevHi = -1
		for (i in 0 until n) {
			val lo = max(0, i - half)
			val hi = min(n - 1, i - half + winN - 1)
			while (prevHi < hi) {
				prevHi++
				val v = x[prevHi]
				while (tail > head && x[dq[tail - 1]] <= v) tail--
				dq[tail++] = prevHi
			}
			while (head < tail && dq[head] < lo) head++
			out[i] = x[dq[head]]
		}
		return out
	}

	private fun computeHeadVyMps(precond: CalibV34PrecondResult, dtS: Double): DoubleArray {
		val n = precond.nGrid
		val head = precond.sensors[S_HEAD] ?: return DoubleArray(n)
		val gridHz = 1.0 / max(dtS, 1e-6)
		val finPos = BooleanArray(n)
		val ckFin = BooleanArray(n)
		val dokFin = BooleanArray(n)
		val py = DoubleArray(n)
		for (i in 0 until n) {
			val obs = hasFlag(head.flags, i, FLAG_OBSERVED)
			val fin = obs && head.vx[i].isFinite() && head.vy[i].isFinite() && head.vz[i].isFinite()
			finPos[i] = fin
			ckFin[i] = fin && hasFlag(head.flags, i, FLAG_CHUNK_OK)
			dokFin[i] = fin && hasFlag(head.flags, i, FLAG_DERIV_OBS)
			py[i] = if (fin) head.vy[i].toDouble() else 0.0
		}
		val pySm = maskedBoxMean(py, finPos, 0.15, gridHz, 0.0)
		val vyRaw = DoubleArray(n)
		val inv2Dt = 0.5 / max(dtS, 1e-12)
		val invDt = 1.0 / max(dtS, 1e-12)
		var i = 0
		while (i < n) {
			if (!ckFin[i]) {
				i++
				continue
			}
			val s = i
			while (i < n && ckFin[i]) i++
			val e = i
			val len = e - s
			if (len == 2) {
				val v = (pySm[s + 1] - pySm[s]) * invDt
				vyRaw[s] = v
				vyRaw[s + 1] = v
			} else if (len >= 3) {
				for (k in s + 1 until e - 1) vyRaw[k] = (pySm[k + 1] - pySm[k - 1]) * inv2Dt
				vyRaw[s] = (pySm[s + 1] - pySm[s]) * invDt
				vyRaw[e - 1] = (pySm[e - 1] - pySm[e - 2]) * invDt
			}
		}
		return maskedBoxMean(vyRaw, dokFin, 0.25, gridHz, 0.0)
	}

	private fun computeWorldOmegaSensor(
		sensor: CalibV34PrecondSensor,
		dtS: Double,
		outWx: DoubleArray,
		outWy: DoubleArray,
		outWz: DoubleArray,
	) {
		val n = sensor.nGrid
		if (n < 3) return
		val inv2Dt = 0.5 / max(dtS, 1e-12)
		val rPrev = DoubleArray(9)
		val rCur = DoubleArray(9)
		val rNext = DoubleArray(9)
		var i = 0
		while (i < n) {
			if (!hasFlag(sensor.flags, i, FLAG_CHUNK_OK)) {
				i++
				continue
			}
			val s = i
			while (i < n && hasFlag(sensor.flags, i, FLAG_CHUNK_OK)) i++
			val e = i
			if (e - s < 3) continue
			quatAtToMat3(sensor, s, rPrev)
			quatAtToMat3(sensor, s + 1, rCur)
			for (k in s + 1 until e - 1) {
				quatAtToMat3(sensor, k + 1, rNext)
				var s21 = 0.0
				var s12 = 0.0
				var s02 = 0.0
				var s20 = 0.0
				var s10 = 0.0
				var s01 = 0.0
				for (j in 0 until 3) {
					val d0 = (rNext[j] - rPrev[j]) * inv2Dt
					val d1 = (rNext[3 + j] - rPrev[3 + j]) * inv2Dt
					val d2 = (rNext[6 + j] - rPrev[6 + j]) * inv2Dt
					val c0 = rCur[j]
					val c1 = rCur[3 + j]
					val c2 = rCur[6 + j]
					s21 += d2 * c1
					s12 += d1 * c2
					s02 += d0 * c2
					s20 += d2 * c0
					s10 += d1 * c0
					s01 += d0 * c1
				}
				outWx[k] = 0.5 * (s21 - s12)
				outWy[k] = 0.5 * (s02 - s20)
				outWz[k] = 0.5 * (s10 - s01)
				System.arraycopy(rCur, 0, rPrev, 0, 9)
				System.arraycopy(rNext, 0, rCur, 0, 9)
			}
			outWx[s] = outWx[s + 1]
			outWy[s] = outWy[s + 1]
			outWz[s] = outWz[s + 1]
			outWx[e - 1] = outWx[e - 2]
			outWy[e - 1] = outWy[e - 2]
			outWz[e - 1] = outWz[e - 2]
		}
	}

	private fun computeSensorOmyOmm(
		sensor: CalibV34PrecondSensor,
		dtS: Double,
		gridHz: Double,
	): Pair<DoubleArray, DoubleArray> {
		val n = sensor.nGrid
		val ok = BooleanArray(n) {
			hasFlag(sensor.flags, it, FLAG_OBSERVED) && hasFlag(sensor.flags, it, FLAG_DERIV_OBS)
		}
		val wx = DoubleArray(n)
		val wy = DoubleArray(n)
		val wz = DoubleArray(n)
		computeWorldOmegaSensor(sensor, dtS, wx, wy, wz)
		for (i in 0 until n) {
			if (ok[i]) {
				wx[i] = sqrt(wx[i] * wx[i] + wy[i] * wy[i] + wz[i] * wz[i])
			} else {
				wx[i] = 0.0
				wy[i] = 0.0
			}
		}
		val omySm = maskedBoxRms(wy, ok, 1.00, gridHz)
		val ommSm = maskedBoxRms(wx, ok, 1.00, gridHz)
		return Pair(omySm, ommSm)
	}

	private fun computeChestSagGuardOnIdxL(
		precond: CalibV34PrecondResult,
		rStand: Array<DoubleArray>,
		idxL: IntArray,
		dtS: Double,
	): DoubleArray {
		val n = precond.nGrid
		val mL = idxL.size
		if (mL == 0) return DoubleArray(0)
		val gridHz = 1.0 / max(dtS, 1e-6)
		val ch = precond.sensors[imuToSensor(IMU_CHEST)]
		val hp = precond.sensors[imuToSensor(IMU_HIP)]

		val chTiltSm: DoubleArray
		val torsoOmy: DoubleArray
		val torsoOmm: DoubleArray
		if (ch != null && ch.present) {
			val obs = BooleanArray(n) { hasFlag(ch.flags, it, FLAG_OBSERVED) }
			val tilt = DoubleArray(n)
			val r9 = DoubleArray(9)
			val rs = rStand[IMU_CHEST]
			for (i in 0 until n) {
				quatAtToMat3(ch, i, r9)
				val cosT = (r9[3] * rs[3] + r9[4] * rs[4] + r9[5] * rs[5]).coerceIn(-1.0, 1.0)
				tilt[i] = acos(cosT) * RAD_TO_DEG
			}
			chTiltSm = maskedBoxMean(tilt, obs, 1.00, gridHz, 0.0)
			val (cOmy, cOmm) = computeSensorOmyOmm(ch, dtS, gridHz)
			torsoOmy = cOmy
			torsoOmm = cOmm
		} else {
			chTiltSm = DoubleArray(n)
			torsoOmy = DoubleArray(n)
			torsoOmm = DoubleArray(n)
		}

		if (hp != null && hp.present) {
			val (hOmy, hOmm) = computeSensorOmyOmm(hp, dtS, gridHz)
			for (i in 0 until n) {
				if (hOmy[i] > torsoOmy[i]) torsoOmy[i] = hOmy[i]
				if (hOmm[i] > torsoOmm[i]) torsoOmm[i] = hOmm[i]
			}
		}

		// Reuse torsoOmm in-place as torsoFracRaw to avoid extra DoubleArray(n)
		for (i in 0 until n) {
			torsoOmm[i] = torsoOmy[i] / (torsoOmm[i] + 0.05)
		}
		val envN = max(1, (1.40 * gridHz).roundToInt())
		val omyEnv = slidingMaxNearest(torsoOmy, envN)
		val fracEnv = slidingMaxNearest(torsoOmm, envN)
		return DoubleArray(mL) { k ->
			val i = idxL[k]
			val deepW = sigmoid((chTiltSm[i] - 30.0) / 8.0)
			val risk = sigmoid((omyEnv[i] * RAD_TO_DEG - 10.0) / 3.5) * sigmoid((fracEnv[i] - 0.12) / 0.05)
			(1.0 - deepW * risk).coerceIn(0.0, 1.0)
		}
	}

	private fun computeStanceEpisodesForSide(
		regimes: CalibV34RegimesResult,
		isLeft: Boolean,
		idxL: IntArray,
		dtS: Double,
		thresh: Double,
		maxGapS: Double,
	): Pair<IntArray, Int> {
		val m = idxL.size
		val ep = IntArray(m) { -1 }
		val plArr = if (isLeft) regimes.plantedLW else regimes.plantedRW
		var prev = -1
		var curEp = -1
		for (k in 0 until m) {
			val g = idxL[k]
			val pw = plArr[g].toDouble().coerceIn(0.0, 1.0) * regimes.nonSeatedW[g].toDouble().coerceIn(0.0, 1.0)
			if (pw <= thresh) continue
			if (prev < 0) {
				curEp = 0
			} else if ((idxL[k] - idxL[prev]) * dtS > maxGapS) {
				curEp++
			}
			ep[k] = curEp
			prev = k
		}
		return Pair(ep, if (curEp < 0) 0 else curEp + 1)
	}

	private fun computeHeadEpisodes(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		idxH: IntArray,
		dtS: Double,
	): Pair<IntArray, Int> {
		val m = idxH.size
		if (m == 0) return Pair(IntArray(0), 0)
		val vYFull = computeHeadVyMps(precond, dtS)
		val dropFull = regimes.dropFrac
		val baseOk = BooleanArray(m)
		val upOk = BooleanArray(m)
		var nUp = 0
		for (k in 0 until m) {
			val g = idxH[k]
			val ns = regimes.nonSeatedW[g].toDouble().coerceIn(0.0, 1.0)
			val pl = max(regimes.plantedLW[g].toDouble().coerceIn(0.0, 1.0), regimes.plantedRW[g].toDouble().coerceIn(0.0, 1.0))
			val vxzRaw = abs(regimes.vXzMps[g].toDouble())
			val vxz = if (vxzRaw.isFinite()) vxzRaw else 0.0
			if (!(ns > 0.5 && pl > 0.5 && vxz < 0.35)) continue
			baseOk[k] = true
			val vy = vYFull[g]
			val dr = if (g < dropFull.size) dropFull[g].toDouble() else Double.NaN
			if (vy.isFinite() && abs(vy) < 0.25 && dr.isFinite() && dr < 0.09) {
				upOk[k] = true
				nUp++
			}
		}
		val hOk = if (nUp >= 30) upOk else baseOk
		val rawEp = IntArray(m) { -1 }
		var prev = -1
		var curRaw = -1
		for (k in 0 until m) {
			if (!hOk[k]) continue
			if (prev < 0) {
				curRaw = 0
			} else if ((idxH[k] - idxH[prev]) * dtS > 0.30) {
				curRaw++
			}
			rawEp[k] = curRaw
			prev = k
		}
		val rawN = if (curRaw < 0) 0 else curRaw + 1
		val headEp = IntArray(m) { -1 }
		var curEp = 0
		for (e0 in 0 until rawN) {
			var cnt = 0
			for (k in 0 until m) if (rawEp[k] == e0) cnt++
			if (cnt < 5) continue
			var tStartE = Double.NaN
			for (k in 0 until m) {
				if (rawEp[k] != e0) continue
				val tk = idxH[k] * dtS
				if (tStartE.isNaN()) {
					tStartE = tk
				} else if (tk - tStartE > 3.0) {
					curEp++
					tStartE = tk
				}
				headEp[k] = curEp
			}
			curEp++
		}
		return Pair(headEp, curEp)
	}

	private fun buildIndexedWeights(
		rawW: FloatArray,
		validMask: BooleanArray,
		corrN: Double,
		takeSqrt: Boolean = false,
	): Pair<IntArray, DoubleArray> {
		val n = validMask.size
		var sumNz = 0.0
		var cntNz = 0
		for (i in 0 until n) {
			val v = rawW[i].toDouble()
			if (validMask[i] && v.isFinite() && v > 0.0) {
				sumNz += v
				cntNz++
			}
		}
		if (cntNz == 0) return Pair(IntArray(0), DoubleArray(0))
		val meanNz = sumNz / cntNz
		if (meanNz <= 1e-18) return Pair(IntArray(0), DoubleArray(0))
		var sumKeep = 0.0
		var cntKeep = 0
		for (i in 0 until n) {
			val v = rawW[i].toDouble()
			if (validMask[i] && v.isFinite() && v > 0.0) {
				val rel = v / meanNz
				if (rel > MIN_W_BAL_REL) {
					sumKeep += rel
					cntKeep++
				}
			}
		}
		if (cntKeep == 0) return Pair(IntArray(0), DoubleArray(0))
		val keptMean = sumKeep / cntKeep
		val scale = 1.0 / (meanNz * keptMean * corrN)
		val idx = IntArray(cntKeep)
		val w = DoubleArray(cntKeep)
		var p = 0
		for (i in 0 until n) {
			val v = rawW[i].toDouble()
			if (validMask[i] && v.isFinite() && v > 0.0 && (v / meanNz) > MIN_W_BAL_REL) {
				val wv = v * scale
				if (wv > 0.0) {
					idx[p] = i
					w[p] = if (takeSqrt) sqrt(max(0.0, wv)) else wv
					p++
				}
			}
		}
		return if (p == cntKeep) Pair(idx, w) else Pair(idx.copyOf(p), w.copyOf(p))
	}

	private fun bonesFromRatios(hEst: Double): DoubleArray {
		val b = DoubleArray(NUM_BONES)
		val lLl = ANAT_LOWER_LEG * hEst
		val lSp = ANAT_SPINE * hEst
		val lChTot = 0.6154 * lSp
		val lWa = 0.3846 * lSp
		b[BONE_HEAD] = 0.115
		b[BONE_NECK] = ANAT_NECK * hEst
		b[BONE_UPPER_CHEST] = 0.5 * lChTot
		b[BONE_CHEST] = 0.5 * lChTot
		b[BONE_WAIST] = lWa
		b[BONE_HIP] = ANAT_HIP * hEst
		b[BONE_HIPS_WIDTH] = ANAT_HIPS_WIDTH * hEst
		b[BONE_UPPER_LEG] = ANAT_THIGH * hEst
		b[BONE_LOWER_LEG] = lLl
		b[BONE_SHOULDERS_WIDTH] = 0.220 * hEst
		b[BONE_SHOULDERS_DISTANCE] = 0.052 * hEst
		b[BONE_UPPER_ARM] = 0.168 * hEst
		b[BONE_LOWER_ARM] = 0.158 * hEst
		return b
	}

	private fun extractLockedBones(calBones: DoubleArray): DoubleArray {
		val defaults = doubleArrayOf(0.115, 0.085, 0.18, 0.18, 0.20, 0.04, 0.41, 0.49, 0.25, 0.35, 0.08, 0.27, 0.25)
		return DoubleArray(NUM_BONES) { i ->
			if (i < calBones.size && calBones[i].isFinite() && calBones[i] > 0.0) calBones[i] else defaults[i]
		}
	}

	private fun eyeHeightFromBones(b: DoubleArray): Double = b[BONE_NECK] +
		b[BONE_UPPER_CHEST] +
		b[BONE_CHEST] +
		b[BONE_WAIST] +
		b[BONE_HIP] +
		b[BONE_UPPER_LEG] +
		b[BONE_LOWER_LEG]

	private fun buildAnatUPrior(pSensor: Int, cImu: Int, bones: DoubleArray, outUp: DoubleArray, outUc: DoubleArray) {
		val lCh = max(0.10, bones[BONE_UPPER_CHEST] + bones[BONE_CHEST])
		val lWa = max(0.05, bones[BONE_WAIST])
		val lHp = max(0.02, bones[BONE_HIP])
		val lTh = max(0.10, bones[BONE_UPPER_LEG])
		val lLl = max(0.10, bones[BONE_LOWER_LEG])
		val wh = 0.5 * bones[BONE_HIPS_WIDTH]
		outUp[0] = 0.0
		outUp[1] = 0.0
		outUp[2] = 0.0
		outUc[0] = 0.0
		outUc[1] = 0.0
		outUc[2] = 0.0
		if (pSensor == S_HEAD && cImu == IMU_CHEST) {
			outUc[1] = max(0.14, 0.45 * lCh)
			return
		}
		val pImu = sensorToImu(pSensor)
		when {
			pImu == IMU_CHEST && cImu == IMU_WAIST -> {
				outUp[1] = -0.5 * lCh
				outUp[2] = 0.115
				outUc[1] = 0.5 * lWa
				outUc[2] = -0.055
			}

			pImu == IMU_WAIST && cImu == IMU_HIP -> {
				outUp[1] = -0.062
				outUp[2] = -0.025
				outUc[1] = 0.032
				outUc[2] = -0.032
			}

			pImu == IMU_CHEST && cImu == IMU_HIP -> {
				outUp[1] = -min(0.40, 0.5 * (lWa + lCh))
				outUc[1] = min(0.40, 0.5 * (lHp + lWa))
			}

			pImu == IMU_HIP && cImu == IMU_L_TH -> {
				outUp[0] = -0.9 * wh
				outUp[1] = -0.065
				outUp[2] = -0.105
				outUc[1] = 0.65 * lTh
				outUc[2] = 0.040
			}

			pImu == IMU_HIP && cImu == IMU_R_TH -> {
				outUp[0] = 0.9 * wh
				outUp[1] = -0.065
				outUp[2] = -0.105
				outUc[1] = 0.65 * lTh
				outUc[2] = 0.040
			}

			pImu == IMU_L_TH && cImu == IMU_L_SH -> {
				outUp[1] = -0.26 * lTh
				outUp[2] = 0.055
				outUc[1] = 0.70 * lLl
				outUc[2] = -0.045
			}

			pImu == IMU_R_TH && cImu == IMU_R_SH -> {
				outUp[1] = -0.26 * lTh
				outUp[2] = 0.055
				outUc[1] = 0.70 * lLl
				outUc[2] = -0.045
			}
		}
	}

	private fun svfEdgeName(pSensor: Int, cImu: Int): String = "SVF_${SENSOR_NAMES[pSensor]}_${IMU_NAMES[cImu]}"

	// -----------------------------------------------------------------------
	// Problem context builder (decomposed for < 4,000 B bytecode per method)
	// -----------------------------------------------------------------------

	private fun segOk(segmentMask: CalibV34SegmentMask, key: String, i: Int): Boolean {
		val arr = segmentMask.get(key) ?: return true
		return if (i < arr.size) arr[i] else true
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

	/**
	 * Lumbar-only smooth spine curvature matching Python v4.1 `_curved_spine_deltas_rad`.
	 * Writes `[dNk, 0.0, dCh, dWa]` into `out4` with `dNk = dCh = 0.0`.
	 */
	private fun computeLumbarOnlyDeltasRad(rHp: DoubleArray, rWa: DoubleArray, out4: DoubleArray) {
		val hpWa11 = rHp[1] * rWa[1] + rHp[4] * rWa[4] + rHp[7] * rWa[7]
		val hpWa21 = rHp[2] * rWa[1] + rHp[5] * rWa[4] + rHp[8] * rWa[7]
		val flexLumbDeg = atan2(-hpWa21, hpWa11) * RAD_TO_DEG
		val thWaDeg = atan2(rWa[5], rWa[4]) * RAD_TO_DEG
		val gWa = smoothstep((thWaDeg - 22.0) / 36.0)
		val spArg = (flexLumbDeg - 10.0) / 3.0
		val spVal = if (spArg > 30.0) spArg else ln(1.0 + exp(spArg))
		val rawWa = gWa * 0.05 * spVal * 3.0
		val dWaDeg = 5.0 * kotlin.math.tanh(rawWa / 5.0)
		out4[0] = 0.0
		out4[1] = 0.0
		out4[2] = 0.0
		out4[3] = dWaDeg * DEG_TO_RAD
	}

	/**
	 * Parameter-free missing-waist orientation (`flex_w68`) matching Python v4.1
	 * `_waist_without_tracker`: fixed 0.68 upright blend plus forward flexion follow.
	 */
	private fun waistWithoutTracker(
		rHp: DoubleArray,
		rCh: DoubleArray,
		outWa: DoubleArray,
		w9: DoubleArray,
		w3: DoubleArray,
	) {
		IkMath.slerpMat3(rHp, 0, rCh, 0, 0.68, outWa, 0, w9, w3)
		val pitch = kotlin.math.asin(rCh[5].coerceIn(-1.0, 1.0)) * RAD_TO_DEG
		val gain = smoothstep((pitch - 22.0) / 36.0)
		if (gain <= 0.0) return
		val dot = (outWa[2] * rCh[1] + outWa[5] * rCh[4] + outWa[8] * rCh[7]).coerceIn(-1.0, 1.0)
		val angle = gain * kotlin.math.asin(dot)
		val ca = cos(angle)
		val sa = sin(angle)
		for (row in 0 until 3) {
			val yi = outWa[row * 3 + 1]
			val zi = outWa[row * 3 + 2]
			outWa[row * 3 + 1] = ca * yi + sa * zi
			outWa[row * 3 + 2] = ca * zi - sa * yi
		}
	}

	/** Gaussian Mean Shift mode on S^2 initialized from Weiszfeld spherical median. */
	private fun meanShiftS2Up(
		ux: DoubleArray,
		uy: DoubleArray,
		uz: DoubleArray,
		count: Int,
		sigmaDeg: Double = R_STAND_MEAN_SHIFT_SIGMA_DEG,
	): DoubleArray? {
		if (count <= 0) return null
		var m0x = 0.0
		var m0y = 0.0
		var m0z = 0.0
		for (i in 0 until count) {
			m0x += ux[i]
			m0y += uy[i]
			m0z += uz[i]
		}
		val n0 = sqrt(m0x * m0x + m0y * m0y + m0z * m0z)
		if (!n0.isFinite() || n0 < 1e-9) return null
		var mx = m0x / n0
		var my = m0y / n0
		var mz = m0z / n0
		for (it in 0 until R_STAND_MEDIAN_ITERS) {
			var nx = 0.0
			var ny = 0.0
			var nz = 0.0
			for (i in 0 until count) {
				val dot = (ux[i] * mx + uy[i] * my + uz[i] * mz).coerceIn(-1.0, 1.0)
				val invD = 1.0 / sqrt(max(2.0 * (1.0 - dot), 1e-12))
				nx += invD * ux[i]
				ny += invD * uy[i]
				nz += invD * uz[i]
			}
			val nm = sqrt(nx * nx + ny * ny + nz * nz)
			if (!nm.isFinite() || nm < 1e-12) break
			mx = nx / nm
			my = ny / nm
			mz = nz / nm
		}
		val sigRad = sigmaDeg * DEG_TO_RAD
		val inv2Sig2 = 0.5 / (sigRad * sigRad)
		for (it in 0 until R_STAND_MEAN_SHIFT_ITERS) {
			var nx = 0.0
			var ny = 0.0
			var nz = 0.0
			for (i in 0 until count) {
				val cosTh = (ux[i] * mx + uy[i] * my + uz[i] * mz).coerceIn(-1.0, 1.0)
				val th = acos(cosTh)
				val w = exp(-(th * th) * inv2Sig2)
				nx += w * ux[i]
				ny += w * uy[i]
				nz += w * uz[i]
			}
			val nm = sqrt(nx * nx + ny * ny + nz * nz)
			if (!nm.isFinite() || nm < 1e-12) break
			val mxN = nx / nm
			val myN = ny / nm
			val mzN = nz / nm
			val converged = (mxN * mx + myN * my + mzN * mz) > (1.0 - 1e-14)
			mx = mxN
			my = myN
			mz = mzN
			if (converged) break
		}
		return doubleArrayOf(mx, my, mz)
	}

	/** Minimal-angle SO(3) world-frame tilt aligning `rRaw0 @ muSensor` to `+Y` (yaw-invariant). */
	private fun alignUpMinimalWorld(rRaw0: DoubleArray, mu: DoubleArray, out9: DoubleArray) {
		val vx0 = rRaw0[0] * mu[0] + rRaw0[1] * mu[1] + rRaw0[2] * mu[2]
		val vy0 = rRaw0[3] * mu[0] + rRaw0[4] * mu[1] + rRaw0[5] * mu[2]
		val vz0 = rRaw0[6] * mu[0] + rRaw0[7] * mu[1] + rRaw0[8] * mu[2]
		val vn = sqrt(vx0 * vx0 + vy0 * vy0 + vz0 * vz0)
		if (!vn.isFinite() || vn < 1e-12) {
			System.arraycopy(rRaw0, 0, out9, 0, 9)
			return
		}
		val vx = vx0 / vn
		val vy = vy0 / vn
		val vz = vz0 / vn
		val c = vy.coerceIn(-1.0, 1.0)
		val s = hypot(vx, vz)
		if (s < 1e-12) {
			if (c >= 0.0) {
				System.arraycopy(rRaw0, 0, out9, 0, 9)
			} else {
				for (j in 0 until 3) {
					out9[j] = rRaw0[j]
					out9[3 + j] = -rRaw0[3 + j]
					out9[6 + j] = -rRaw0[6 + j]
				}
			}
			return
		}
		val kx = -vz / s
		val kz = vx / s
		val omc = 1.0 - c
		// R_tilt = I + s * K + (1 - c) * K^2, where K = [[0,-kz,0],[kz,0,-kx],[0,kx,0]]
		val rt = doubleArrayOf(
			1.0 - omc * kz * kz, -s * kz, omc * kx * kz,
			s * kz, 1.0 - omc * (kx * kx + kz * kz), -s * kx,
			omc * kx * kz, s * kx, 1.0 - omc * kx * kx,
		)
		IkMath.mat3Mul(rt, 0, rRaw0, 0, out9, 0)
	}

	private class RStandBuildResult(
		val rStand: Array<DoubleArray>,
		val i0: Int,
		val anchorSource: String,
		val chestYawIdx: Int,
	)

	private fun buildCalmUprightMask(
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		nGrid: Int,
		lyingOnly: Boolean,
	): BooleanArray {
		val out = BooleanArray(nGrid)
		if (nGrid <= 0 || lyingOnly) return out
		val headMask = balance.bandMasks[BAND_GEOM][S_HEAD]
		val qs = regimes.quietStandCleanW ?: regimes.bodyStillW
		val ns = regimes.nonSeatedCleanW ?: regimes.nonSeatedW
		val df = regimes.dropFrac
		for (i in 0 until nGrid) {
			if (headMask != null && !hasFlag(headMask, i, FLAG_OBSERVED)) continue
			val qv = qs[i]
			val nsv = ns[i]
			if (!qv.isFinite() || qv < 0.50f) continue
			if (!nsv.isFinite() || nsv < 0.80f) continue
			if (i < df.size) {
				val dv = df[i]
				if (!dv.isFinite() || dv > 0.06f || dv < -0.06f) continue
			}
			out[i] = true
		}
		return out
	}

	private fun buildRStand(
		precond: CalibV34PrecondResult,
		balance: CalibV34BalanceResult,
		regimes: CalibV34RegimesResult,
		activeImus: IntArray,
		i0: Int,
		useStandAnchorOverride: Boolean,
		segmentMask: CalibV34SegmentMask = CalibV34SegmentMask(),
		dtS: Double = CalibV34Contracts.DT_GRID,
	): RStandBuildResult {
		val rStand = Array(NUM_IMU) { IkMath.identityMat3() }
		val geomMasks = balance.bandMasks[BAND_GEOM]
		val nGrid = precond.nGrid
		val lyingOnly = isLyingOnlyClip(regimes)
		val anchorSel = resolveRStandAnchor(regimes, nGrid, i0)
		val i0Eff = anchorSel.i0
		val anchorSource = anchorSel.source
		var chestYawIdx = -1
		val nMinCalm = max(1, (R_STAND_MIN_CALM_S / max(dtS, 1e-6)).roundToInt())
		val calmBase = buildCalmUprightMask(regimes, balance, nGrid, lyingOnly)
		val rRaw0 = DoubleArray(9)
		val rTmp = DoubleArray(9)

		for (s in activeImus) {
			if (useStandAnchorOverride && s < regimes.rStand.size && isValidRotMat3(regimes.rStand[s])) {
				System.arraycopy(regimes.rStand[s], 0, rStand[s], 0, 9)
				continue
			}
			val sIdx = imuToSensor(s)
			val ps = precond.sensors[sIdx]
			val gm = geomMasks[sIdx]
			if (ps == null || !ps.present || gm == null) {
				if (s < regimes.rStand.size) System.arraycopy(regimes.rStand[s], 0, rStand[s], 0, 9)
				continue
			}
			val refKey = "REFERENCE_${IMU_NAMES[s]}"
			val segArr = segmentMask.get(refKey)
			var jYaw = i0Eff.coerceIn(0, max(0, ps.nGrid - 1))
			val okYaw0 = hasFlag(gm, jYaw, FLAG_OBSERVED) && (segArr == null || jYaw >= segArr.size || segArr[jYaw])
			if (!okYaw0) {
				var bestJ = -1
				var bestDist = Int.MAX_VALUE
				for (j in 0 until ps.nGrid) {
					if (!hasFlag(gm, j, FLAG_OBSERVED)) continue
					if (segArr != null && j < segArr.size && !segArr[j]) continue
					val d = abs(j - i0Eff)
					if (d < bestDist) {
						bestDist = d
						bestJ = j
					}
				}
				if (bestJ >= 0) {
					jYaw = bestJ
				} else {
					var fbJ = -1
					var fbDist = Int.MAX_VALUE
					for (j in 0 until ps.nGrid) {
						if (!hasFlag(gm, j, FLAG_OBSERVED)) continue
						val d = abs(j - i0Eff)
						if (d < fbDist) {
							fbDist = d
							fbJ = j
						}
					}
					if (fbJ >= 0) jYaw = fbJ
				}
			}
			if (s == IMU_CHEST) chestYawIdx = jYaw
			if (jYaw in 0 until ps.nGrid && hasFlag(gm, jYaw, FLAG_OBSERVED)) {
				quatAtToMat3(ps, jYaw, rRaw0)
			} else if (s < regimes.rStand.size && isValidRotMat3(regimes.rStand[s])) {
				System.arraycopy(regimes.rStand[s], 0, rRaw0, 0, 9)
			} else {
				System.arraycopy(IkMath.identityMat3(), 0, rRaw0, 0, 9)
			}
			if (lyingOnly) {
				System.arraycopy(rRaw0, 0, rStand[s], 0, 9)
				continue
			}
			var nCalm = 0
			for (j in 0 until ps.nGrid) {
				if (!calmBase[j] || !hasFlag(gm, j, FLAG_OBSERVED)) continue
				if (segArr != null && j < segArr.size && !segArr[j]) continue
				nCalm++
			}
			if (nCalm < nMinCalm) {
				System.arraycopy(rRaw0, 0, rStand[s], 0, 9)
				continue
			}
			val ux = DoubleArray(nCalm)
			val uy = DoubleArray(nCalm)
			val uz = DoubleArray(nCalm)
			var p = 0
			for (j in 0 until ps.nGrid) {
				if (!calmBase[j] || !hasFlag(gm, j, FLAG_OBSERVED)) continue
				if (segArr != null && j < segArr.size && !segArr[j]) continue
				quatAtToMat3(ps, j, rTmp)
				// Local-up unit vector in sensor frame: row 1 of R_so3
				val vx = rTmp[3]
				val vy = rTmp[4]
				val vz = rTmp[5]
				val vn = sqrt(vx * vx + vy * vy + vz * vz)
				if (vn.isFinite() && vn > 1e-9) {
					ux[p] = vx / vn
					uy[p] = vy / vn
					uz[p] = vz / vn
					p++
				}
			}
			val mu = meanShiftS2Up(ux, uy, uz, p, R_STAND_MEAN_SHIFT_SIGMA_DEG)
			if (mu == null) {
				System.arraycopy(rRaw0, 0, rStand[s], 0, 9)
			} else {
				alignUpMinimalWorld(rRaw0, mu, rStand[s])
			}
		}
		return RStandBuildResult(
			rStand = rStand,
			i0 = i0Eff,
			anchorSource = anchorSource,
			chestYawIdx = chestYawIdx,
		)
	}

	private fun buildKtRotCache(
		bodyBand: CalibV34BandCopy,
		svfEdgeP: IntArray,
		svfEdgeC: IntArray,
		rStand: Array<DoubleArray>,
		idxS: IntArray,
	): Array<Array<DoubleArray>?>? {
		val mS = idxS.size
		if (!ktCacheEnabled || mS <= 0 || svfEdgeP.isEmpty()) return null
		val usedImu = BooleanArray(NUM_IMU)
		var kSvfImu = 0
		for (e in svfEdgeP.indices) {
			val pS = svfEdgeP[e]
			if (pS != S_HEAD) {
				val pImu = sensorToImu(pS)
				if (pImu in 0 until NUM_IMU && !usedImu[pImu] && bodyBand.sensors[pS]?.k != null) {
					usedImu[pImu] = true
					kSvfImu++
				}
			}
			val cImu = svfEdgeC[e]
			if (cImu in 0 until NUM_IMU && !usedImu[cImu] && bodyBand.sensors[imuToSensor(cImu)]?.k != null) {
				usedImu[cImu] = true
				kSvfImu++
			}
		}
		if (kSvfImu == 0) return null
		val estBytes = kSvfImu.toLong() * 9L * mS.toLong() * 8L
		if (estBytes > KT_CACHE_MAX_BYTES) return null

		val nChunks = (mS + KT_CHUNK - 1) ushr KT_CHUNK_SHIFT
		val out = arrayOfNulls<Array<DoubleArray>>(NUM_IMU)
		val tmp9 = DoubleArray(9)
		for (imu in 0 until NUM_IMU) {
			if (!usedImu[imu]) continue
			val kArr = bodyBand.sensors[imuToSensor(imu)]?.k ?: continue
			val rs = rStand[imu]
			val chunks = Array(nChunks) { ci ->
				val start = ci shl KT_CHUNK_SHIFT
				DoubleArray(min(KT_CHUNK, mS - start) * 9)
			}
			for (k in 0 until mS) {
				val g = idxS[k]
				for (c in 0 until 9) tmp9[c] = kArr[c][g].toDouble()
				val chunk = chunks[k ushr KT_CHUNK_SHIFT]
				val off = (k and KT_CHUNK_MASK) * 9
				IkMath.mat3MulTransB(tmp9, 0, rs, 0, chunk, off)
			}
			out[imu] = chunks
		}
		return out
	}

	private class HeadTauShiftPack(
		val pLX: FloatArray?,
		val pLY: FloatArray?,
		val pLZ: FloatArray?,
		val rL: Array<FloatArray>?,
		val pHX: FloatArray?,
		val pHY: FloatArray?,
		val pHZ: FloatArray?,
		val rH: Array<FloatArray>?,
		val aSX: FloatArray?,
		val aSY: FloatArray?,
		val aSZ: FloatArray?,
		val kS: Array<FloatArray>?,
		val hcOkS: BooleanArray?,
	)

	private fun buildShiftBracketOk(
		mask: ByteArray,
		bit: Int,
		tauS: Double,
		dtS: Double,
		nGrid: Int,
	): BooleanArray {
		val out = BooleanArray(nGrid)
		if (nGrid < 4) return out
		val tEnd = (nGrid - 1) * dtS
		for (i in 0 until nGrid) {
			val tQRaw = i * dtS + tauS
			if (tQRaw < -1e-9 || tQRaw > tEnd + 1e-9) continue
			val tQ = tQRaw.coerceIn(0.0, tEnd)
			val idxF = tQ / dtS
			val iFl = kotlin.math.floor(idxF).toInt()
			val iCe = kotlin.math.ceil(idxF).toInt()
			if (iFl < 1 || iCe > nGrid - 2) continue
			if (hasFlag(mask, iFl - 1, bit) &&
				hasFlag(mask, iFl, bit) &&
				hasFlag(mask, iCe, bit) &&
				hasFlag(mask, iCe + 1, bit)
			) {
				out[i] = true
			}
		}
		return out
	}

	private fun applyHandNearExclusion(
		precond: CalibV34PrecondResult,
		geomMasks: Array<ByteArray?>,
		headPs: CalibV34PrecondSensor,
		idxS: IntArray,
		edgeObs: BooleanArray,
	) {
		val mS = idxS.size
		for (hSlot in intArrayOf(CalibV34Contracts.OPT_L_CTRL, CalibV34Contracts.OPT_R_CTRL)) {
			val hPs = precond.sensors[hSlot] ?: continue
			if (!hPs.present) continue
			val hMask = geomMasks[hSlot]
			for (k in 0 until mS) {
				if (!edgeObs[k]) continue
				val g = idxS[k]
				if (hMask != null && !hasFlag(hMask, g, FLAG_OBSERVED)) continue
				val hx = headPs.vx[g].toDouble()
				val hy = headPs.vy[g].toDouble()
				val hz = headPs.vz[g].toDouble()
				val cx = hPs.vx[g].toDouble()
				val cy = hPs.vy[g].toDouble()
				val cz = hPs.vz[g].toDouble()
				if (!hx.isFinite() || !hy.isFinite() || !hz.isFinite() || !cx.isFinite() || !cy.isFinite() || !cz.isFinite()) continue
				val dx = cx - hx
				val dy = cy - hy
				val dz = cz - hz
				if (dx * dx + dy * dy + dz * dz < 0.25 * 0.25) edgeObs[k] = false
			}
		}
	}

	private fun nanSafeNaturalSplineAt(
		src: FloatArray,
		nGrid: Int,
		dtS: Double,
		idxQ: IntArray,
		tauS: Double,
	): FloatArray {
		val mQ = idxQ.size
		val out = FloatArray(mQ) { Float.NaN }
		if (mQ == 0) return out
		var nFin = 0
		for (i in 0 until nGrid) if (src[i].isFinite()) nFin++
		if (nFin < 2) return out
		val tF = DoubleArray(nFin)
		val yF = DoubleArray(nFin)
		var p = 0
		for (i in 0 until nGrid) {
			val v = src[i].toDouble()
			if (v.isFinite()) {
				tF[p] = i * dtS
				yF[p] = v
				p++
			}
		}
		val tEnd = (nGrid - 1) * dtS
		val tQ = DoubleArray(mQ) { k -> (idxQ[k] * dtS + tauS).coerceIn(0.0, tEnd) }
		val vals = CalibV34Precond.evalCubicSpline(tF, 0, nFin, yF, notAKnot = false, tQuery = tQ)
		for (k in 0 until mQ) {
			val near = (tQ[k] / dtS).roundToInt().coerceIn(0, nGrid - 1)
			if (src[near].isFinite() && vals[k].isFinite()) out[k] = vals[k].toFloat()
		}
		return out
	}

	private fun nanSafeSlerpHeadAt(
		headPs: CalibV34PrecondSensor,
		nGrid: Int,
		dtS: Double,
		idxQ: IntArray,
		tauS: Double,
	): Array<FloatArray> {
		val mQ = idxQ.size
		val out = Array(9) { FloatArray(mQ) }
		for (k in 0 until mQ) {
			out[0][k] = 1f
			out[4][k] = 1f
			out[8][k] = 1f
		}
		if (mQ == 0) return out
		var nFin = 0
		for (i in 0 until nGrid) {
			if (headPs.qx[i].isFinite() && headPs.qy[i].isFinite() && headPs.qz[i].isFinite() && headPs.qw[i].isFinite()) nFin++
		}
		if (nFin == 0) return out
		val finIdx = IntArray(nFin)
		var p = 0
		for (i in 0 until nGrid) {
			if (headPs.qx[i].isFinite() && headPs.qy[i].isFinite() && headPs.qz[i].isFinite() && headPs.qw[i].isFinite()) {
				finIdx[p++] = i
			}
		}
		val r0 = DoubleArray(9)
		val r1 = DoubleArray(9)
		val rOut = DoubleArray(9)
		val w9 = DoubleArray(9)
		val w3 = DoubleArray(3)
		if (nFin == 1) {
			quatAtToMat3(headPs, finIdx[0], r0)
			for (k in 0 until mQ) for (c in 0 until 9) out[c][k] = r0[c].toFloat()
			return out
		}
		val tFirst = finIdx[0] * dtS
		val tLast = finIdx[nFin - 1] * dtS
		var hi = 1
		for (k in 0 until mQ) {
			val tQ = (idxQ[k] * dtS + tauS).coerceIn(tFirst, tLast)
			while (hi < nFin - 1 && finIdx[hi] * dtS < tQ) hi++
			val lo = hi - 1
			val t0 = finIdx[lo] * dtS
			val t1 = finIdx[hi] * dtS
			val alpha = if (t1 > t0 + 1e-12) ((tQ - t0) / (t1 - t0)).coerceIn(0.0, 1.0) else 0.0
			quatAtToMat3(headPs, finIdx[lo], r0)
			quatAtToMat3(headPs, finIdx[hi], r1)
			IkMath.slerpMat3(r0, 0, r1, 0, alpha, rOut, 0, w9, w3)
			for (c in 0 until 9) out[c][k] = rOut[c].toFloat()
		}
		return out
	}

	private fun buildHeadTauShiftPack(
		precond: CalibV34PrecondResult,
		bodyBand: CalibV34BandCopy,
		tauHEff: Double,
		dtS: Double,
		nGrid: Int,
		idxL: IntArray,
		idxH: IntArray,
		idxS: IntArray,
		doR1: Boolean,
		doHc: Boolean,
	): HeadTauShiftPack {
		val headPs = precond.sensors[S_HEAD]
		var pLX: FloatArray? = null
		var pLY: FloatArray? = null
		var pLZ: FloatArray? = null
		var rL: Array<FloatArray>? = null
		var pHX: FloatArray? = null
		var pHY: FloatArray? = null
		var pHZ: FloatArray? = null
		var rH: Array<FloatArray>? = null
		if (doR1 && headPs != null) {
			if (idxL.isNotEmpty()) {
				pLX = nanSafeNaturalSplineAt(headPs.vx, nGrid, dtS, idxL, tauHEff)
				pLY = nanSafeNaturalSplineAt(headPs.vy, nGrid, dtS, idxL, tauHEff)
				pLZ = nanSafeNaturalSplineAt(headPs.vz, nGrid, dtS, idxL, tauHEff)
				rL = nanSafeSlerpHeadAt(headPs, nGrid, dtS, idxL, tauHEff)
				for (k in idxL.indices) {
					if (!pLX[k].isFinite() || !pLY[k].isFinite() || !pLZ[k].isFinite()) {
						pLX[k] = 0f
						pLY[k] = 0f
						pLZ[k] = 0f
						for (c in 0 until 9) rL[c][k] = if (c == 0 || c == 4 || c == 8) 1f else 0f
					}
				}
			}
			if (idxH.isNotEmpty()) {
				pHX = nanSafeNaturalSplineAt(headPs.vx, nGrid, dtS, idxH, tauHEff)
				pHY = nanSafeNaturalSplineAt(headPs.vy, nGrid, dtS, idxH, tauHEff)
				pHZ = nanSafeNaturalSplineAt(headPs.vz, nGrid, dtS, idxH, tauHEff)
				rH = nanSafeSlerpHeadAt(headPs, nGrid, dtS, idxH, tauHEff)
				for (k in idxH.indices) {
					if (!pHX[k].isFinite() || !pHY[k].isFinite() || !pHZ[k].isFinite()) {
						pHX[k] = 0f
						pHY[k] = 0f
						pHZ[k] = 0f
						for (c in 0 until 9) rH[c][k] = if (c == 0 || c == 4 || c == 8) 1f else 0f
					}
				}
			}
		}
		var aSX: FloatArray? = null
		var aSY: FloatArray? = null
		var aSZ: FloatArray? = null
		var kS: Array<FloatArray>? = null
		var hcOkS: BooleanArray? = null
		val headBs = bodyBand.sensors[S_HEAD]
		val headK = headBs?.k
		if (doHc && headBs != null && headK != null && idxS.isNotEmpty()) {
			val mS = idxS.size
			aSX = nanSafeNaturalSplineAt(headBs.ax, nGrid, dtS, idxS, tauHEff)
			aSY = nanSafeNaturalSplineAt(headBs.ay, nGrid, dtS, idxS, tauHEff)
			aSZ = nanSafeNaturalSplineAt(headBs.az, nGrid, dtS, idxS, tauHEff)
			kS = Array(9) { c -> nanSafeNaturalSplineAt(headK[c], nGrid, dtS, idxS, tauHEff) }
			hcOkS = BooleanArray(mS)
			for (k in 0 until mS) {
				var fin = aSX[k].isFinite() && aSY[k].isFinite() && aSZ[k].isFinite()
				if (fin) {
					for (c in 0 until 9) {
						if (!kS[c][k].isFinite()) {
							fin = false
							break
						}
					}
				}
				hcOkS[k] = fin
				if (!fin) {
					aSX[k] = 0f
					aSY[k] = 0f
					aSZ[k] = 0f
					for (c in 0 until 9) kS[c][k] = 0f
				}
			}
		}
		return HeadTauShiftPack(pLX, pLY, pLZ, rL, pHX, pHY, pHZ, rH, aSX, aSY, aSZ, kS, hcOkS)
	}

	private fun buildProblemContext(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		coarse: CalibV34CoarseResult,
		bodyBand: CalibV34BandCopy,
		config: CalibV34Config,
		segmentMask: CalibV34SegmentMask,
		initState: CalibV34BodyResult?,
		buildKtCache: Boolean = true,
	): BodyCtx {
		val nGrid = precond.nGrid
		val dtS = if (balance.dtS > 1e-6) balance.dtS else CalibV34Contracts.DT_GRID
		val i0 = regimes.standAnchorIdx.coerceIn(0, max(0, nGrid - 1))
		val t0S = i0 * dtS
		val yStandHmdM = regimes.yStandM
		val calBones = config.calibratedBonesM
		val lockCalBones = calBones != null
		val mode = if (lockCalBones) "auto_mount" else "fts"
		val initBones = if (calBones != null) {
			extractLockedBones(calBones)
		} else {
			bonesFromRatios(yStandHmdM.coerceIn(0.90, 2.30))
		}
		val initFootShift = if (lockCalBones) {
			config.calibratedFootShiftM ?: V41_DEFAULT_FOOT_SHIFT_M
		} else {
			V41_DEFAULT_FOOT_SHIFT_M
		}

		val geomMasks = balance.bandMasks[BAND_GEOM]
		val bodyMasks = balance.bandMasks[BAND_BODY_3_5HZ]
		val activeList = ArrayList<Int>(7)
		for (s in BODY_IMU_ORDER) {
			val sIdx = imuToSensor(s)
			val ps = precond.sensors[sIdx] ?: continue
			val gm = geomMasks[sIdx] ?: continue
			if (!ps.present) continue
			var cnt = 0
			for (i in 0 until nGrid) if (hasFlag(gm, i, FLAG_OBSERVED)) cnt++
			if (cnt >= 10) activeList.add(s)
		}
		val activeImus = IntArray(activeList.size) { activeList[it] }
		val kImu = activeImus.size
		val hasAccelBySlot = BooleanArray(kImu) { i ->
			val s = activeImus[i]
			precond.sensors[imuToSensor(s)]?.hasAcceleration == true && !polarity.quarantined[s]
		}
		val slotIdx = IntArray(NUM_IMU) { -1 }
		for (i in 0 until kImu) slotIdx[activeImus[i]] = i

		val hasChest = slotIdx[IMU_CHEST] >= 0
		val hasWaist = slotIdx[IMU_WAIST] >= 0
		val hasHip = slotIdx[IMU_HIP] >= 0
		val hasLegL = hasChest && hasHip && slotIdx[IMU_L_TH] >= 0 && slotIdx[IMU_L_SH] >= 0
		val hasLegR = hasChest && hasHip && slotIdx[IMU_R_TH] >= 0 && slotIdx[IMU_R_SH] >= 0
		val rStandRes = buildRStand(
			precond,
			balance,
			regimes,
			activeImus,
			i0,
			config.standAnchorOverride != null,
			segmentMask = segmentMask,
			dtS = dtS,
		)
		val rStand = rStandRes.rStand
		val corrN = max(1.0, EFF_CORR_TIME_S / max(dtS, 1e-6))

		// Lower-body, head, and SVF sample indices (+ HEAD-only optical lead shift bracket masks)
		val tauHEff = if (config.headOpticalLeadMode != "off") {
			precond.opticalTauBySlotS[CalibV34Contracts.OPT_HEAD]
		} else {
			0.0
		}
		val headGeomMask = geomMasks[S_HEAD]
		val headBodyMask = bodyMasks[S_HEAD]
		val r1ShiftOkFull = if (config.headOpticalLeadMode == "head_r8" && abs(tauHEff) >= 1e-12 && nGrid >= 4 && headGeomMask != null) {
			buildShiftBracketOk(headGeomMask, FLAG_OBSERVED, tauHEff, dtS, nGrid)
		} else {
			null
		}
		val hcShiftOkFull = if ((config.headOpticalLeadMode == "head_svf" || config.headOpticalLeadMode == "head_r8") && abs(tauHEff) >= 1e-12 && nGrid >= 4 && headBodyMask != null) {
			buildShiftBracketOk(headBodyMask, FLAG_DERIV_OBS, tauHEff, dtS, nGrid)
		} else {
			null
		}
		val leftLegObsOk = BooleanArray(nGrid)
		val rightLegObsOk = BooleanArray(nGrid)
		if (hasLegL) {
			val lThGm = geomMasks[imuToSensor(IMU_L_TH)]
			val lShGm = geomMasks[imuToSensor(IMU_L_SH)]
			if (lThGm != null && lShGm != null) {
				for (i in 0 until nGrid) {
					leftLegObsOk[i] = hasFlag(lThGm, i, FLAG_OBSERVED) &&
						hasFlag(lShGm, i, FLAG_OBSERVED) &&
						segOk(segmentMask, "L_TH", i) &&
						segOk(segmentMask, "L_SH", i)
				}
			}
		}
		if (hasLegR) {
			val rThGm = geomMasks[imuToSensor(IMU_R_TH)]
			val rShGm = geomMasks[imuToSensor(IMU_R_SH)]
			if (rThGm != null && rShGm != null) {
				for (i in 0 until nGrid) {
					rightLegObsOk[i] = hasFlag(rThGm, i, FLAG_OBSERVED) &&
						hasFlag(rShGm, i, FLAG_OBSERVED) &&
						segOk(segmentMask, "R_TH", i) &&
						segOk(segmentMask, "R_SH", i)
				}
			}
		}
		val okLower = BooleanArray(nGrid) { i ->
			var ok = headGeomMask != null &&
				hasFlag(headGeomMask, i, FLAG_OBSERVED) &&
				(r1ShiftOkFull == null || r1ShiftOkFull[i]) &&
				segOk(segmentMask, "HEAD", i)
			if (ok) {
				for (s in activeImus) {
					if ((hasLegL || hasLegR) && (s == IMU_L_TH || s == IMU_R_TH || s == IMU_L_SH || s == IMU_R_SH)) continue
					val gm = geomMasks[imuToSensor(s)]
					if (gm == null || !hasFlag(gm, i, FLAG_OBSERVED) || !segOk(segmentMask, IMU_NAMES[s], i)) {
						ok = false
						break
					}
				}
			}
			if (ok && (hasLegL || hasLegR)) {
				ok = leftLegObsOk[i] || rightLegObsOk[i]
			}
			ok
		}
		val subLower = balance.subsystems[SUBSYS_LOWER]
		val wLowerRaw = if (subLower.available) subLower.wBal else FloatArray(nGrid)
		val (idxL, wLBal) = buildIndexedWeights(wLowerRaw, okLower, corrN, takeSqrt = false)

		val subHead = balance.subsystems[SUBSYS_HEAD]
		val (idxH, wHBal) = if (hasChest && subHead.available) {
			val chGm = geomMasks[imuToSensor(IMU_CHEST)]
			val okHead = BooleanArray(nGrid) { i ->
				headGeomMask != null &&
					chGm != null &&
					hasFlag(headGeomMask, i, FLAG_OBSERVED) &&
					(r1ShiftOkFull == null || r1ShiftOkFull[i]) &&
					hasFlag(chGm, i, FLAG_OBSERVED) &&
					segOk(segmentMask, "HEAD", i) &&
					segOk(segmentMask, "R1_HEAD", i) &&
					segOk(segmentMask, "CHEST", i)
			}
			buildIndexedWeights(subHead.wBal, okHead, corrN, takeSqrt = false)
		} else {
			Pair(IntArray(0), DoubleArray(0))
		}

		// SVF edges (skip 6-DoF optical sensors without linear acceleration and polarity-quarantined IMUs)
		val edgePList = ArrayList<Int>(7)
		val edgeCList = ArrayList<Int>(7)
		if (hasChest && hasAccelBySlot[slotIdx[IMU_CHEST]]) {
			val hm = bodyMasks[S_HEAD]
			val cm = bodyMasks[imuToSensor(IMU_CHEST)]
			if (hm != null && cm != null && bodyBand.sensors[S_HEAD]?.k != null && bodyBand.sensors[imuToSensor(IMU_CHEST)]?.k != null) {
				var cnt = 0
				for (i in 0 until nGrid) {
					if (hasFlag(hm, i, FLAG_DERIV_OBS) &&
						(hcShiftOkFull == null || hcShiftOkFull[i]) &&
						hasFlag(cm, i, FLAG_DERIV_OBS)
					) {
						cnt++
					}
				}
				if (cnt >= 20) {
					edgePList.add(S_HEAD)
					edgeCList.add(IMU_CHEST)
				}
			}
		}
		for (k in BODY_SVF_CANDIDATES_P.indices) {
			val pImu = BODY_SVF_CANDIDATES_P[k]
			val cImu = BODY_SVF_CANDIDATES_C[k]
			val iP = slotIdx[pImu]
			val iC = slotIdx[cImu]
			if (iP < 0 || iC < 0) continue
			if (pImu == IMU_CHEST && cImu == IMU_HIP && hasWaist && hasAccelBySlot[slotIdx[IMU_WAIST]]) continue
			if (!hasAccelBySlot[iP] || !hasAccelBySlot[iC]) continue
			val pS = imuToSensor(pImu)
			val cS = imuToSensor(cImu)
			val pm = bodyMasks[pS]
			val cm = bodyMasks[cS]
			if (pm == null || cm == null || bodyBand.sensors[pS]?.k == null || bodyBand.sensors[cS]?.k == null) continue
			var cnt = 0
			for (i in 0 until nGrid) if (hasFlag(pm, i, FLAG_DERIV_OBS) && hasFlag(cm, i, FLAG_DERIV_OBS)) cnt++
			if (cnt >= 20) {
				edgePList.add(pS)
				edgeCList.add(cImu)
			}
		}
		val nEdges = edgePList.size
		val svfEdgeP = IntArray(nEdges) { edgePList[it] }
		val svfEdgeC = IntArray(nEdges) { edgeCList[it] }

		val anyEdgeOk = BooleanArray(nGrid)
		for (e in 0 until nEdges) {
			val pS = svfEdgeP[e]
			val cImu = svfEdgeC[e]
			val cS = imuToSensor(cImu)
			val pm = bodyMasks[pS]!!
			val cm = bodyMasks[cS]!!
			val pNm = SENSOR_NAMES[pS]
			val cNm = IMU_NAMES[cImu]
			val eNm = svfEdgeName(pS, cImu)
			for (i in 0 until nGrid) {
				if (hasFlag(pm, i, FLAG_DERIV_OBS) &&
					(pS != S_HEAD || hcShiftOkFull == null || hcShiftOkFull[i]) &&
					hasFlag(cm, i, FLAG_DERIV_OBS) &&
					segOk(segmentMask, pNm, i) &&
					segOk(segmentMask, cNm, i) &&
					segOk(segmentMask, eNm, i)
				) {
					anyEdgeOk[i] = true
				}
			}
		}
		val subSvf = balance.subsystems[SUBSYS_SVF_BODY]
		val wSvfRaw = if (subSvf.available) subSvf.wBal else FloatArray(nGrid)
		val wSvfComb = FloatArray(nGrid) { i -> max(wSvfRaw[i], 0.5f * wLowerRaw[i]) }
		val (idxS, sqrtWSOrig) = buildIndexedWeights(wSvfComb, anyEdgeOk, corrN, takeSqrt = true)
		val mS = idxS.size
		val edgeObsS = Array(nEdges) { e ->
			val pS = svfEdgeP[e]
			val cImu = svfEdgeC[e]
			val cS = imuToSensor(cImu)
			val pm = bodyMasks[pS]!!
			val cm = bodyMasks[cS]!!
			val pNm = SENSOR_NAMES[pS]
			val cNm = IMU_NAMES[cImu]
			val eNm = svfEdgeName(pS, cImu)
			BooleanArray(mS) { k ->
				val g = idxS[k]
				hasFlag(pm, g, FLAG_DERIV_OBS) &&
					(pS != S_HEAD || hcShiftOkFull == null || hcShiftOkFull[g]) &&
					hasFlag(cm, g, FLAG_DERIV_OBS) &&
					segOk(segmentMask, pNm, g) &&
					segOk(segmentMask, cNm, g) &&
					segOk(segmentMask, eNm, g)
			}
		}
		// Hand-near exclusion (< 0.25 m) on SVF_HEAD_CHEST matching r8_body_legs_solve.py:1681-1706
		val headPsForNear = precond.sensors[S_HEAD]
		if (headPsForNear != null && mS > 0) {
			for (e in 0 until nEdges) {
				if (svfEdgeP[e] == S_HEAD && svfEdgeC[e] == IMU_CHEST) {
					applyHandNearExclusion(precond, geomMasks, headPsForNear, idxS, edgeObsS[e])
				}
			}
		}
		val headShiftPack = if (r1ShiftOkFull != null || hcShiftOkFull != null) {
			buildHeadTauShiftPack(precond, bodyBand, tauHEff, dtS, nGrid, idxL, idxH, idxS, r1ShiftOkFull != null, hcShiftOkFull != null)
		} else {
			null
		}
		if (headShiftPack != null && hcShiftOkFull != null) {
			for (e in 0 until nEdges) {
				if (svfEdgeP[e] == S_HEAD && svfEdgeC[e] == IMU_CHEST) {
					val okS = headShiftPack.hcOkS
					if (okS != null) {
						val eo = edgeObsS[e]
						for (k in 0 until mS) eo[k] = eo[k] && okS[k]
					}
				}
			}
		}

		// Drift model: linear_short (linear <= shortMaxS, spline_t0 > shortMaxS)
		val tEnd = if (nGrid > 0) (nGrid - 1) * dtS else 0.0
		val durS = max(0.0, tEnd)
		val effDriftMode = if (durS <= config.r8DriftShortMaxS) "linear" else "spline_t0"
		val tRefDrift = t0S.coerceIn(0.0, tEnd)
		val knotT: DoubleArray
		val fixedK: Int
		val freeCols: IntArray
		val bRefDrift: DoubleArray
		if (effDriftMode == "linear") {
			knotT = doubleArrayOf(min(0.0, t0S), max(tEnd, t0S))
			fixedK = 0
			freeCols = intArrayOf(0)
			bRefDrift = DoubleArray(0)
		} else {
			val nKnots = (durS / DRIFT_KNOT_SPACING_S + 1.0).roundToInt().coerceIn(2, DRIFT_KNOT_MAX)
			knotT = DoubleArray(nKnots) { j -> if (nKnots > 1) tEnd * j / (nKnots - 1).toDouble() else tRefDrift }
			var fk = 0
			var bestD = Double.POSITIVE_INFINITY
			for (j in 0 until nKnots) {
				val d = abs(knotT[j] - tRefDrift)
				if (d < bestD) {
					bestD = d
					fk = j
				}
			}
			fixedK = fk
			freeCols = IntArray(nKnots - 1)
			var c = 0
			for (j in 0 until nKnots) if (j != fixedK) freeCols[c++] = j
			bRefDrift = evalSplineBasisRaw(tRefDrift, knotT, fixedK, freeCols)
		}
		val nFreeK = freeCols.size
		val segLowInfo = if (effDriftMode == "spline_t0") {
			computeSegLowInfo(knotT, idxS, dtS, bodyBand, activeImus)
		} else {
			BooleanArray(0)
		}

		// Regime weights and sigmas on idxL (compute planted/bendExc on the fly from regimes for -Xmx128M)
		val mL = idxL.size
		val mH = idxH.size
		val sqrtWSUnifConst = sqrt(1.0 / corrN)

		val chestSagClean = regimes.chestSagGuardCleanW
		val chestSagL = if (chestSagClean != null) {
			DoubleArray(mL) { k -> chestSagClean[idxL[k]].toDouble().coerceIn(0.0, 1.0) }
		} else {
			computeChestSagGuardOnIdxL(precond, rStand, idxL, dtS)
		}
		val legLMask = BooleanArray(mL)
		val legRMask = BooleanArray(mL)
		for (k in 0 until mL) {
			val g = idxL[k]
			legLMask[k] = leftLegObsOk[g] && segOk(segmentMask, "LEG_L", g)
			legRMask[k] = rightLegObsOk[g] && segOk(segmentMask, "LEG_R", g)
		}

		val (epL, nEpL) = if (hasLegL) computeStanceEpisodesForSide(regimes, true, idxL, dtS, PLANTED_EP_THRESH, 0.25) else Pair(IntArray(0), 0)
		val (epR, nEpR) = if (hasLegR) computeStanceEpisodesForSide(regimes, false, idxL, dtS, PLANTED_EP_THRESH, 0.25) else Pair(IntArray(0), 0)
		val (headEp, nEpH) = computeHeadEpisodes(precond, regimes, idxH, dtS)

		val sigmaR2L = DoubleArray(mL)
		val sigmaR3L = DoubleArray(mL)
		val sigmaR3ComL = DoubleArray(mL)
		val sigmaR3DiffL = DoubleArray(mL)
		computeLowerSigmas(
			precond, regimes, rStand, idxL, dtS,
			hasWaist, hasLegL, hasLegR, sigmaR2L, sigmaR3L, sigmaR3ComL, sigmaR3DiffL,
		)

		// Parameter layout
		var ptr = 0
		val bonesStart: Int
		val nBones: Int
		if (!lockCalBones) {
			bonesStart = ptr
			nBones = 10 // 9 bone params + foot_shift
			ptr += nBones
		} else {
			bonesStart = -1
			nBones = 0
		}
		val yFloorIdx = ptr++
		val psi0Idx = ptr++
		val w6tIdx = -1 // flex_w68: parameter-free missing-waist curve (zero w6t param/bounds/prior)
		val phiStart = ptr
		ptr += kImu
		val dyStart = ptr
		ptr += kImu
		val dxzStart = ptr
		ptr += 2 * kImu
		val uStart = ptr
		val uEdgeOff = IntArray(nEdges)
		for (e in 0 until nEdges) {
			uEdgeOff[e] = ptr
			ptr += if (svfEdgeP[e] == S_HEAD) 3 else 6
		}
		val uEnd = ptr
		val driftStart = ptr
		ptr += kImu * nFreeK
		val driftEnd = ptr
		val nParams = ptr

		val lb = DoubleArray(nParams) { -1e6 }
		val ub = DoubleArray(nParams) { 1e6 }
		val x0 = DoubleArray(nParams)
		val uPriorVec = DoubleArray(uEnd - uStart)
		initLayoutBoundsAndX0(
			lockCalBones, hasWaist, yStandHmdM, initBones, initFootShift, coarse, activeImus,
			svfEdgeP, svfEdgeC, uEdgeOff, uStart, uEnd, bonesStart, yFloorIdx, psi0Idx, w6tIdx,
			phiStart, dyStart, dxzStart, driftStart, effDriftMode, knotT, freeCols, tRefDrift,
			config.r8DriftRatePriorDpm, initState, lb, ub, x0, uPriorVec,
		)

		val sigDy = DoubleArray(kImu) { i ->
			val s = activeImus[i]
			if (s == IMU_L_TH || s == IMU_R_TH || s == IMU_L_SH || s == IMU_R_SH) 0.31 else 0.21
		}
		val sigDx = DoubleArray(kImu) { i ->
			val s = activeImus[i]
			when {
				s == IMU_HIP && !hasWaist -> 0.010
				s == IMU_L_TH || s == IMU_R_TH || s == IMU_L_SH || s == IMU_R_SH -> 0.014
				else -> 0.022
			}
		}
		val sigDz = DoubleArray(kImu) { i ->
			if (activeImus[i] == IMU_HIP && !hasWaist) 0.010 else 0.022
		}

		// Torso omegas on idxL (<= 3 IMUs -> <= 2.8 MB even at 792 s)
		val torsoOx = arrayOfNulls<FloatArray>(3)
		val torsoOy = arrayOfNulls<FloatArray>(3)
		val torsoOz = arrayOfNulls<FloatArray>(3)
		computeTorsoOmegasOnIdxL(precond, slotIdx, idxL, dtS, torsoOx, torsoOy, torsoOz)

		val whingeNormInv = DoubleArray(3) { 1.0 }
		val qleanNormInv = DoubleArray(3) { 1.0 }
		val qleanPlanGate = DoubleArray(3)
		val torsoNorms = DoubleArray(4) { 1.0 } // [sagNormInv, twistNormInv, coplHip, coplWaist]
		computeTorsoPriorNorms(
			precond, regimes, rStand, slotIdx, idxL, wLBal, chestSagL,
			torsoOx, torsoOy, torsoOz, torsoNorms, whingeNormInv, qleanNormInv, qleanPlanGate,
		)

		return BodyCtx(
			precond = precond,
			regimes = regimes,
			bodyBand = bodyBand,
			mode = mode,
			lockCalBones = lockCalBones,
			explicitHAnkM = config.calibratedHAnkM,
			yFloorHintM = config.yFloorHintM,
			initBones = initBones,
			initFootShiftM = initFootShift,
			yStandHmdM = yStandHmdM,
			psi0Init = coarse.psiBody0Rad,
			dtS = dtS,
			t0S = t0S,
			i0 = i0,
			nGrid = nGrid,
			activeImus = activeImus,
			hasAccelBySlot = hasAccelBySlot,
			slotIdx = slotIdx,
			kImu = kImu,
			hasChest = hasChest,
			hasWaist = hasWaist,
			hasHip = hasHip,
			hasLegL = hasLegL,
			hasLegR = hasLegR,
			rStand = rStand,
			idxL = idxL,
			idxH = idxH,
			idxS = idxS,
			mL = mL,
			mH = mH,
			mS = mS,
			corrN = corrN,
			wLBal = wLBal,
			wLBalOrig = wLBal,
			wHBal = wHBal,
			sqrtWSOrig = sqrtWSOrig,
			sqrtWSUnifConst = sqrtWSUnifConst,
			useUniformSvfW = false,
			chestSagGuardL = chestSagL,
			legLMask = legLMask,
			legRMask = legRMask,
			epL = epL,
			nEpL = nEpL,
			epR = epR,
			nEpR = nEpR,
			headEp = headEp,
			nEpH = nEpH,
			sigmaR2L = sigmaR2L,
			sigmaR3L = sigmaR3L,
			sigmaR3ComL = sigmaR3ComL,
			sigmaR3DiffL = sigmaR3DiffL,
			svfEdgeP = svfEdgeP,
			svfEdgeC = svfEdgeC,
			edgeObsS = edgeObsS,
			knotT = knotT,
			fixedK = fixedK,
			freeCols = freeCols,
			nFreeK = nFreeK,
			effDriftMode = effDriftMode,
			tRefDrift = tRefDrift,
			bRefDrift = bRefDrift,
			segLowInfo = segLowInfo,
			driftRatePriorDpm = config.r8DriftRatePriorDpm,
			bonesStart = bonesStart,
			nBones = nBones,
			yFloorIdx = yFloorIdx,
			psi0Idx = psi0Idx,
			w6tIdx = w6tIdx,
			phiStart = phiStart,
			dyStart = dyStart,
			dxzStart = dxzStart,
			uStart = uStart,
			uEnd = uEnd,
			uEdgeOff = uEdgeOff,
			driftStart = driftStart,
			driftEnd = driftEnd,
			nParams = nParams,
			lb = lb,
			ub = ub,
			x0 = x0,
			uPriorVec = uPriorVec,
			sigDy = sigDy,
			sigDx = sigDx,
			sigDz = sigDz,
			torsoOmegaX = torsoOx,
			torsoOmegaY = torsoOy,
			torsoOmegaZ = torsoOz,
			pC7H = DoubleArray(mH * 3),
			r3RollScaleL = DoubleArray(mL) { 1.0 },
			sagNormInv = torsoNorms[0],
			twistNormInv = torsoNorms[1],
			coplNormInvHip = torsoNorms[2],
			coplNormInvWaist = torsoNorms[3],
			whingeNormInv = whingeNormInv,
			qleanNormInv = qleanNormInv,
			qleanPlanGate = qleanPlanGate,
			ktRot = if (buildKtCache) buildKtRotCache(bodyBand, svfEdgeP, svfEdgeC, rStand, idxS) else null,
			enableLowerBodySolver = config.enableLowerBodySolver,
			headOpticalLeadMode = config.headOpticalLeadMode,
			r8HcTauS = if (config.headOpticalLeadMode != "off") precond.opticalTauBySlotS[CalibV34Contracts.OPT_HEAD] else 0.0,
			r8R1TauS = if (config.headOpticalLeadMode == "head_r8") precond.opticalTauBySlotS[CalibV34Contracts.OPT_HEAD] else 0.0,
			lyingOnlyClip = isLyingOnlyClip(regimes),
			imuYBiasMps2 = precond.accelBiasAppliedYMps2.copyOf(),
			pHmdLX = headShiftPack?.pLX,
			pHmdLY = headShiftPack?.pLY,
			pHmdLZ = headShiftPack?.pLZ,
			rHmdL = headShiftPack?.rL,
			pHmdHX = headShiftPack?.pHX,
			pHmdHY = headShiftPack?.pHY,
			pHmdHZ = headShiftPack?.pHZ,
			rHmdH = headShiftPack?.rH,
			aHeadSX = headShiftPack?.aSX,
			aHeadSY = headShiftPack?.aSY,
			aHeadSZ = headShiftPack?.aSZ,
			kHeadS = headShiftPack?.kS,
			rStandI0 = rStandRes.i0,
			rStandAnchorSource = rStandRes.anchorSource,
			rStandChestYawIdx = rStandRes.chestYawIdx,
		)
	}

	private fun evalSplineBasisRaw(t: Double, knotT: DoubleArray, fixedK: Int, freeCols: IntArray): DoubleArray {
		val nK = knotT.size
		val nF = freeCols.size
		val out = DoubleArray(nF)
		if (nF == 0) return out
		if (nK == 1) {
			out[0] = 1.0
			return out
		}
		var seg = 0
		while (seg < nK - 2 && knotT[seg + 1] <= t) seg++
		val dt = max(knotT[seg + 1] - knotT[seg], 1e-9)
		val u = ((t - knotT[seg]) / dt).coerceIn(0.0, 1.0)
		for (c in 0 until nF) {
			val k = freeCols[c]
			if (k == seg) {
				out[c] = 1.0 - u
			} else if (k == seg + 1) {
				out[c] = u
			}
		}
		return out
	}

	private fun computeSegLowInfo(
		knotT: DoubleArray,
		idxS: IntArray,
		dtS: Double,
		bodyBand: CalibV34BandCopy,
		activeImus: IntArray,
	): BooleanArray {
		val nK = knotT.size
		val mS = idxS.size
		if (nK < 2 || mS == 0) return BooleanArray(0)
		val nSeg = nK - 1
		val wSeg = DoubleArray(nSeg)
		for (k in 0 until mS) {
			val g = idxS[k]
			val t = g * dtS
			var seg = 0
			while (seg < nSeg - 1 && knotT[seg + 1] <= t) seg++
			var a2 = 0.0
			for (s in activeImus) {
				val bs = bodyBand.sensors[imuToSensor(s)] ?: continue
				val ax = bs.ax[g].toDouble()
				val az = bs.az[g].toDouble()
				a2 += ax * ax + az * az
			}
			wSeg[seg] += a2
		}
		var tot = 0.0
		for (v in wSeg) tot += v
		if (tot <= 1e-12) return BooleanArray(nSeg) { true }
		return BooleanArray(nSeg) { (wSeg[it] / tot) * nSeg < DRIFT_LOW_INFO_REL_FRAC }
	}

	private fun computeLowerSigmas(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		rStand: Array<DoubleArray>,
		idxL: IntArray,
		dtS: Double,
		hasWaist: Boolean,
		hasLegL: Boolean,
		hasLegR: Boolean,
		sigmaR2L: DoubleArray,
		sigmaR3L: DoubleArray,
		sigmaR3ComL: DoubleArray,
		sigmaR3DiffL: DoubleArray,
	) {
		val vYFull = computeHeadVyMps(precond, dtS)
		val baseR2 = V41_DEFAULT_BASE_R2_M
		val baseR3 = if (hasWaist) 0.013 else 0.015
		val tauLag = 0.012
		val lSh = precond.sensors[imuToSensor(IMU_L_SH)]
		val rSh = precond.sensors[imuToSensor(IMU_R_SH)]
		val lTh = precond.sensors[imuToSensor(IMU_L_TH)]
		val rTh = precond.sensors[imuToSensor(IMU_R_TH)]
		val r9 = DoubleArray(9)
		for (k in idxL.indices) {
			val g = idxL[k]
			val ns = regimes.nonSeatedW[g].toDouble().coerceIn(0.0, 1.0)
			val plL = regimes.plantedLW[g].toDouble().coerceIn(0.0, 1.0) * ns
			val plR = regimes.plantedRW[g].toDouble().coerceIn(0.0, 1.0) * ns
			val vxzRaw = abs(regimes.vXzMps[g].toDouble())
			val vxz = if (vxzRaw.isFinite()) vxzRaw else 0.0
			val vyRaw = abs(vYFull[g])
			val vy = if (vyRaw.isFinite()) vyRaw else 0.0
			val sSingle = if (hasLegL && hasLegR) sigmoid((0.55 - min(plL, plR)) / 0.06) else 1.0
			val sinL = if (lSh != null && lSh.present) sinTiltRt(lSh, rStand[IMU_L_SH], g, r9) else 0.0
			val sinR = if (rSh != null && rSh.present) sinTiltRt(rSh, rStand[IMU_R_SH], g, r9) else 0.0
			val spSum = plL + plR
			val sinSh = if (spSum > 1e-6) (plL * sinL + plR * sinR) / spSum else max(sinL, sinR)
			val sglVar = (0.040 * sSingle) * (0.040 * sSingle) + (0.080 * sinSh * sSingle) * (0.080 * sinSh * sSingle)
			val sinThL = if (lTh != null && lTh.present) sinTiltRt(lTh, rStand[IMU_L_TH], g, r9) else 0.0
			val sinThR = if (rTh != null && rTh.present) sinTiltRt(rTh, rStand[IMU_R_TH], g, r9) else 0.0
			val sinThMax = max(sinThL, sinThR)
			val flexVar = (0.030 * sinSh) * (0.030 * sinSh) + (0.030 * sinThMax) * (0.030 * sinThMax)
			sigmaR2L[k] = sqrt(baseR2 * baseR2 + (tauLag * vxz) * (tauLag * vxz) + sglVar + flexVar)
			val s3 = sqrt(baseR3 * baseR3 + (tauLag * vy) * (tauLag * vy))
			sigmaR3L[k] = s3
			sigmaR3ComL[k] = sqrt(s3 * s3 + (R3_COM_SINTH * sinThMax) * (R3_COM_SINTH * sinThMax))
			sigmaR3DiffL[k] = sqrt(s3 * s3 + (R3_DIFF_SINTH * sinThMax) * (R3_DIFF_SINTH * sinThMax))
		}
	}

	private fun sinTiltRt(s: CalibV34PrecondSensor, rStand9: DoubleArray, g: Int, r9: DoubleArray): Double {
		quatAtToMat3(s, g, r9)
		val c11 = (r9[3] * rStand9[3] + r9[4] * rStand9[4] + r9[5] * rStand9[5]).coerceIn(-1.0, 1.0)
		return sqrt(max(0.0, 1.0 - c11 * c11))
	}

	private fun initLayoutBoundsAndX0(
		lockCalBones: Boolean,
		hasWaist: Boolean,
		yStandHmdM: Double,
		initBones: DoubleArray,
		initFootShift: Double,
		coarse: CalibV34CoarseResult,
		activeImus: IntArray,
		svfEdgeP: IntArray,
		svfEdgeC: IntArray,
		uEdgeOff: IntArray,
		uStart: Int,
		uEnd: Int,
		bonesStart: Int,
		yFloorIdx: Int,
		psi0Idx: Int,
		w6tIdx: Int,
		phiStart: Int,
		dyStart: Int,
		dxzStart: Int,
		driftStart: Int,
		effDriftMode: String,
		knotT: DoubleArray,
		freeCols: IntArray,
		tRefDrift: Double,
		driftRatePriorDpm: Double,
		initState: CalibV34BodyResult?,
		lb: DoubleArray,
		ub: DoubleArray,
		x0: DoubleArray,
		uPriorVec: DoubleArray,
	) {
		val kImu = activeImus.size
		val nFreeK = freeCols.size
		if (!lockCalBones) {
			val bLb = doubleArrayOf(0.02, 0.03, 0.25, V41_DEFAULT_D_SP_M, V41_DEFAULT_L_HP_M, HIPS_WIDTH_MIN_M, 0.20, 0.18, V41_DEFAULT_H_AK_M, -0.10)
			val bUb = doubleArrayOf(0.25, 0.16, 0.85, V41_DEFAULT_D_SP_M, V41_DEFAULT_L_HP_M, HIPS_WIDTH_MAX_M, 0.60, 0.56, V41_DEFAULT_H_AK_M, 0.02)
			for (j in 0 until 10) {
				lb[bonesStart + j] = bLb[j]
				ub[bonesStart + j] = bUb[j]
			}
			val lCh0 = initBones[BONE_UPPER_CHEST] + initBones[BONE_CHEST]
			val lSp0 = lCh0 + initBones[BONE_WAIST]
			val lLl0 = initBones[BONE_LOWER_LEG]
			val hAnk0 = V41_DEFAULT_H_AK_M
			x0[bonesStart + 0] = initBones[BONE_HEAD]
			x0[bonesStart + 1] = initBones[BONE_NECK]
			x0[bonesStart + 2] = lSp0
			x0[bonesStart + 3] = V41_DEFAULT_D_SP_M
			x0[bonesStart + 4] = V41_DEFAULT_L_HP_M
			x0[bonesStart + 5] = initBones[BONE_HIPS_WIDTH].coerceIn(HIPS_WIDTH_MIN_M, HIPS_WIDTH_MAX_M)
			x0[bonesStart + 6] = initBones[BONE_UPPER_LEG]
			x0[bonesStart + 7] = max(0.05, lLl0 - hAnk0)
			x0[bonesStart + 8] = hAnk0
			x0[bonesStart + 9] = initFootShift
		}

		lb[yFloorIdx] = yStandHmdM - 3.5
		ub[yFloorIdx] = yStandHmdM + 1.5
		lb[psi0Idx] = -20.0
		ub[psi0Idx] = 20.0
		if (w6tIdx >= 0) {
			lb[w6tIdx] = 0.54
			ub[w6tIdx] = 0.82
			x0[w6tIdx] = 0.68
		}
		for (i in 0 until kImu) {
			val limDxz = if (activeImus[i] == IMU_HIP && !hasWaist) 0.05 else 0.175
			lb[dxzStart + 2 * i] = -limDxz
			ub[dxzStart + 2 * i] = limDxz
			lb[dxzStart + 2 * i + 1] = -limDxz
			ub[dxzStart + 2 * i + 1] = limDxz
		}
		for (j in uStart until uEnd) {
			lb[j] = -0.45
			ub[j] = 0.45
		}
		if (effDriftMode == "linear" && nFreeK == 1) {
			val limR = min(0.5, max(0.005, 10.0 * driftRatePriorDpm / 60.0)) * DEG_TO_RAD
			for (i in 0 until kImu) {
				lb[driftStart + i] = -limR
				ub[driftStart + i] = limR
			}
		} else if (effDriftMode == "spline_t0" && nFreeK > 0) {
			for (i in 0 until kImu) {
				val base = driftStart + i * nFreeK
				for (c in 0 until nFreeK) {
					val dtK = abs(knotT[freeCols[c]] - tRefDrift)
					val limD = min(R8_DRIFT_BOUND_RAD, (12.0 + 18.0 * (dtK / 60.0)) * DEG_TO_RAD)
					lb[base + c] = -limD
					ub[base + c] = limD
				}
			}
		}

		val up = DoubleArray(3)
		val uc = DoubleArray(3)
		for (e in svfEdgeP.indices) {
			buildAnatUPrior(svfEdgeP[e], svfEdgeC[e], initBones, up, uc)
			val off = uEdgeOff[e] - uStart
			if (svfEdgeP[e] == S_HEAD) {
				for (d in 0 until 3) uPriorVec[off + d] = uc[d].coerceIn(-0.449, 0.449)
			} else {
				for (d in 0 until 3) uPriorVec[off + d] = up[d].coerceIn(-0.449, 0.449)
				for (d in 0 until 3) uPriorVec[off + 3 + d] = uc[d].coerceIn(-0.449, 0.449)
			}
		}

		val hInit = eyeHeightFromBones(initBones)
		x0[yFloorIdx] = (yStandHmdM - hInit).coerceIn(lb[yFloorIdx] + 0.1, ub[yFloorIdx] - 0.1)
		x0[psi0Idx] = coarse.psiBody0Rad
		for (i in 0 until kImu) {
			x0[phiStart + i] = coarse.phiInitRad[activeImus[i]]
			x0[dyStart + i] = 0.0
		}
		System.arraycopy(uPriorVec, 0, x0, uStart, uEnd - uStart)

		if (initState != null) {
			val snap = solvedSnapshots[initState]
			if (snap != null &&
				snap.xOpt.size == x0.size &&
				snap.activeImus.contentEquals(activeImus) &&
				snap.svfEdgeP.contentEquals(svfEdgeP) &&
				snap.svfEdgeC.contentEquals(svfEdgeC)
			) {
				System.arraycopy(snap.xOpt, 0, x0, 0, x0.size)
			} else {
				x0[yFloorIdx] = initState.yFloorM
				x0[psi0Idx] = initState.psiBody0Rad
				if (!lockCalBones) {
					val b = initState.bonesM
					val lCh = b[BONE_UPPER_CHEST] + b[BONE_CHEST]
					val lSp = lCh + b[BONE_WAIST]
					x0[bonesStart + 0] = b[BONE_HEAD]
					x0[bonesStart + 1] = b[BONE_NECK]
					x0[bonesStart + 2] = lSp
					x0[bonesStart + 3] = lCh - 0.6154 * lSp
					x0[bonesStart + 4] = b[BONE_HIP]
					x0[bonesStart + 5] = b[BONE_HIPS_WIDTH]
					x0[bonesStart + 6] = b[BONE_UPPER_LEG]
					x0[bonesStart + 7] = max(0.05, b[BONE_LOWER_LEG] - initState.hAnkM)
					x0[bonesStart + 8] = initState.hAnkM
					x0[bonesStart + 9] = initState.footShiftM
				}
				for (i in 0 until kImu) {
					val s = activeImus[i]
					x0[phiStart + i] = initState.phiRad[s]
					x0[dyStart + i] = initState.dyRad[s]
					x0[dxzStart + 2 * i] = initState.dxRad[s]
					x0[dxzStart + 2 * i + 1] = initState.dzRad[s]
					if (nFreeK > 0 && initState.driftCoeffs[s].size == nFreeK) {
						System.arraycopy(initState.driftCoeffs[s], 0, x0, driftStart + i * nFreeK, nFreeK)
					}
				}
				for (e in svfEdgeP.indices) {
					val cImu = svfEdgeC[e]
					val off = uEdgeOff[e]
					val dst = if (svfEdgeP[e] == S_HEAD) off else off + 3
					for (d in 0 until 3) x0[dst + d] = initState.uB[cImu][d]
				}
			}
		}
		for (j in x0.indices) {
			x0[j] = if (ub[j] - lb[j] <= 2e-9) 0.5 * (lb[j] + ub[j]) else x0[j].coerceIn(lb[j] + 1e-9, ub[j] - 1e-9)
		}
	}

	private fun computeTorsoOmegasOnIdxL(
		precond: CalibV34PrecondResult,
		slotIdx: IntArray,
		idxL: IntArray,
		dtS: Double,
		outX: Array<FloatArray?>,
		outY: Array<FloatArray?>,
		outZ: Array<FloatArray?>,
	) {
		val mL = idxL.size
		if (mL == 0) return
		val n = precond.nGrid
		val wx = DoubleArray(n)
		val wy = DoubleArray(n)
		val wz = DoubleArray(n)
		for (s in TORSO_IMU_ORDER) {
			if (slotIdx[s] < 0) continue
			val ps = precond.sensors[imuToSensor(s)] ?: continue
			if (!ps.present) continue
			wx.fill(0.0)
			wy.fill(0.0)
			wz.fill(0.0)
			computeWorldOmegaSensor(ps, dtS, wx, wy, wz)
			val fx = FloatArray(mL)
			val fy = FloatArray(mL)
			val fz = FloatArray(mL)
			for (k in 0 until mL) {
				val g = idxL[k]
				fx[k] = wx[g].toFloat()
				fy[k] = wy[g].toFloat()
				fz[k] = wz[g].toFloat()
			}
			outX[s] = fx
			outY[s] = fy
			outZ[s] = fz
		}
	}

	private fun computeTorsoPriorNorms(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		rStand: Array<DoubleArray>,
		slotIdx: IntArray,
		idxL: IntArray,
		wLBal: DoubleArray,
		chestSagL: DoubleArray,
		torsoOx: Array<FloatArray?>,
		torsoOy: Array<FloatArray?>,
		torsoOz: Array<FloatArray?>,
		outNorms4: DoubleArray,
		whingeNormInv: DoubleArray,
		qleanNormInv: DoubleArray,
		qleanPlanGate: DoubleArray,
	) {
		val mL = idxL.size
		if (mL == 0 || slotIdx[IMU_CHEST] < 0) return
		val chPs = precond.sensors[imuToSensor(IMU_CHEST)] ?: return
		val hpPs = precond.sensors[imuToSensor(IMU_HIP)]
		val waPs = precond.sensors[imuToSensor(IMU_WAIST)]
		val r9 = DoubleArray(9)
		val rt9 = DoubleArray(9)
		var sagNeff = 0.0
		var twNeff = 0.0
		var coplHipNeff = 0.0
		var coplWaNeff = 0.0
		val nsCleanArr = regimes.nonSeatedCleanW ?: regimes.nonSeatedW
		val beCleanArr = regimes.bendExcCleanW ?: regimes.bendExcW
		for (k in 0 until mL) {
			val g = idxL[k]
			val wk = wLBal[k]
			twNeff += wk
			val sinCh = sinTiltRt(chPs, rStand[IMU_CHEST], g, r9)
			val nsCleanK = nsCleanArr[g].toDouble().coerceIn(0.0, 1.0)
			val gSag = ((sinCh - 0.18) / 0.18).coerceIn(0.0, 1.0) * nsCleanK * chestSagL[k]
			sagNeff += wk * gSag * gSag
			val wChC = ((sinCh - 0.34) / 0.14).coerceIn(0.0, 1.0)
			if (hpPs != null && slotIdx[IMU_HIP] >= 0) {
				val wHp = ((sinTiltRt(hpPs, rStand[IMU_HIP], g, r9) - 0.18) / 0.16).coerceIn(0.0, 1.0)
				val wp = wChC * wHp
				coplHipNeff += wk * wp * wp
			}
			if (waPs != null && slotIdx[IMU_WAIST] >= 0) {
				val wWa = ((sinTiltRt(waPs, rStand[IMU_WAIST], g, r9) - 0.18) / 0.16).coerceIn(0.0, 1.0)
				val wp = wChC * wWa
				coplWaNeff += wk * wp * wp
			}
		}
		outNorms4[0] = 1.0 / sqrt(max(1.0, sagNeff))
		outNorms4[1] = 1.0 / sqrt(max(1.0, twNeff))
		outNorms4[2] = 1.0 / sqrt(max(1.0, coplHipNeff))
		outNorms4[3] = 1.0 / sqrt(max(1.0, coplWaNeff))

		val svd4 = DoubleArray(4)
		for (s in TORSO_IMU_ORDER) {
			if (slotIdx[s] < 0) continue
			val ps = precond.sensors[imuToSensor(s)] ?: continue
			val ox = torsoOx[s] ?: continue
			val oy = torsoOy[s] ?: continue
			val oz = torsoOz[s] ?: continue
			var whNeff = 0.0
			var qlNeff = 0.0
			var sxx = 0.0
			var sxz = 0.0
			var szz = 0.0
			var nSel = 0
			for (k in 0 until mL) {
				val g = idxL[k]
				val wk = wLBal[k]
				val beK = beCleanArr[g].toDouble().coerceIn(0.0, 1.0)
				val symBe = smoothstep((beK - 0.20) / 0.15) * smoothstep((chestSagL[k] - 0.45) / 0.15)
				computeRtAt(ps, rStand[s], g, r9, rt9)
				val wx = ox[k].toDouble()
				val wy = oy[k].toDouble()
				val wz = oz[k].toDouble()
				val wbdX = rt9[0] * wx + rt9[3] * wy + rt9[6] * wz
				val wbdZ = rt9[2] * wx + rt9[5] * wy + rt9[8] * wz
				val wXz = hypot(wbdX, wbdZ)
				val wWy = abs(wy)
				val wXzW = hypot(wx, wz)
				val gPureWy = 1.0 - smoothstep((wWy - 10.0 * DEG_TO_RAD) / (10.0 * DEG_TO_RAD))
				val gPureDir = smoothstep((wXzW / max(hypot(wXzW, wWy), 1e-6) - 0.85) / 0.12)
				val gw = symBe * smoothstep((wXz - 12.0 * DEG_TO_RAD) / (10.0 * DEG_TO_RAD)) * gPureWy * gPureDir
				whNeff += wk * gw * gw

				val cSl = rt9[4].coerceIn(-1.0, 1.0)
				val sinSl = sqrt(max(0.0, 1.0 - cSl * cSl))
				val gq = symBe * smoothstep((sinSl - 0.16) / 0.14)
				qlNeff += wk * gq * gq
				if (beK > 0.25 && chestSagL[k] > 0.5 && sinSl > 0.18 && wk > 0.0) {
					val ux = rt9[1]
					val uz = rt9[7]
					sxx += wk * ux * ux
					sxz += wk * ux * uz
					szz += wk * uz * uz
					nSel++
				}
			}
			whingeNormInv[s] = 1.0 / sqrt(max(1.0, whNeff))
			qleanNormInv[s] = 1.0 / sqrt(max(1.0, qlNeff))
			if (nSel >= 10) {
				IkMath.svd2x2ScatterInto(sxx, sxz, szz, svd4)
				val sv0 = sqrt(max(0.0, svd4[2]))
				val sv1 = sqrt(max(0.0, svd4[3]))
				val planA = sv0 / max(sv1, 1e-6)
				qleanPlanGate[s] = smoothstep((planA - 2.0) / 1.0)
			}
		}
	}

	private fun applyBasePins(ctx: BodyCtx, pinInitFl0: Boolean) {
		if (!ctx.lockCalBones) {
			val ifs = ctx.bonesStart + 9
			ctx.lb[ifs] = V41_DEFAULT_FOOT_SHIFT_M
			ctx.ub[ifs] = V41_DEFAULT_FOOT_SHIFT_M
			ctx.x0[ifs] = V41_DEFAULT_FOOT_SHIFT_M
		}
		if (pinInitFl0) {
			// v4.1 keeps Guardian y = 0 strictly read-only; never pin yFloorIdx.
		}
		if (ctx.nFreeK > 0) {
			for (i in 0 until ctx.kImu) {
				if (!ctx.hasAccelBySlot[i]) {
					val base = ctx.driftStart + i * ctx.nFreeK
					for (m in 0 until ctx.nFreeK) {
						ctx.lb[base + m] = 0.0
						ctx.ub[base + m] = 0.0
						ctx.x0[base + m] = 0.0
					}
				}
			}
		}
	}

	// -----------------------------------------------------------------------
	// State unpacking, drift evaluation, R_right, and frozen weights
	// -----------------------------------------------------------------------

	private fun unpackBones(ctx: BodyCtx, x: DoubleArray, out10: DoubleArray) {
		if (ctx.lockCalBones) {
			val b = ctx.initBones
			val lLl = b[BONE_LOWER_LEG]
			val hAnk = ctx.explicitHAnkM ?: (DEFAULT_H_ANK_RATIO * lLl)
			out10[0] = b[BONE_HEAD]
			out10[1] = b[BONE_NECK]
			out10[2] = b[BONE_UPPER_CHEST] + b[BONE_CHEST]
			out10[3] = b[BONE_WAIST]
			out10[4] = b[BONE_HIP]
			out10[5] = b[BONE_HIPS_WIDTH]
			out10[6] = b[BONE_UPPER_LEG]
			out10[7] = max(0.05, lLl - hAnk)
			out10[8] = hAnk
			out10[9] = ctx.initFootShiftM
			return
		}
		val bs = ctx.bonesStart
		val lSp = x[bs + 2]
		val dSpl = x[bs + 3]
		out10[0] = x[bs + 0]
		out10[1] = x[bs + 1]
		out10[2] = 0.6154 * lSp + dSpl
		out10[3] = 0.3846 * lSp - dSpl
		out10[4] = x[bs + 4]
		out10[5] = x[bs + 5]
		out10[6] = x[bs + 6]
		out10[7] = x[bs + 7]
		out10[8] = x[bs + 8]
		out10[9] = x[bs + 9]
	}

	private fun evalDriftAtT(ctx: BodyCtx, iSlot: Int, tS: Double, x: DoubleArray): Double {
		val nFk = ctx.nFreeK
		if (nFk == 0) return 0.0
		val base = ctx.driftStart + iSlot * nFk
		if (ctx.effDriftMode == "linear") {
			return x[base] * (tS - ctx.t0S)
		}
		val knotT = ctx.knotT
		val nK = knotT.size
		if (nK == 1) return 0.0
		var seg = 0
		while (seg < nK - 2 && knotT[seg + 1] <= tS) seg++
		val dt = max(knotT[seg + 1] - knotT[seg], 1e-9)
		val u = ((tS - knotT[seg]) / dt).coerceIn(0.0, 1.0)
		var v = 0.0
		val fc = ctx.freeCols
		val br = ctx.bRefDrift
		for (c in 0 until nFk) {
			val k = fc[c]
			val raw = if (k == seg) {
				1.0 - u
			} else if (k == seg + 1) {
				u
			} else {
				0.0
			}
			v += (raw - br[c]) * x[base + c]
		}
		return v
	}

	private fun evalDriftBasisRow(ctx: BodyCtx, tS: Double, outRow: DoubleArray) {
		val nFk = ctx.nFreeK
		if (nFk == 0) return
		if (ctx.effDriftMode == "linear") {
			outRow[0] = tS - ctx.t0S
			return
		}
		val knotT = ctx.knotT
		val nK = knotT.size
		var seg = 0
		while (seg < nK - 2 && knotT[seg + 1] <= tS) seg++
		val dt = max(knotT[seg + 1] - knotT[seg], 1e-9)
		val u = ((tS - knotT[seg]) / dt).coerceIn(0.0, 1.0)
		val fc = ctx.freeCols
		val br = ctx.bRefDrift
		for (c in 0 until nFk) {
			val k = fc[c]
			val raw = if (k == seg) {
				1.0 - u
			} else if (k == seg + 1) {
				u
			} else {
				0.0
			}
			outRow[c] = raw - br[c]
		}
	}

	private fun evalDriftBasisRowMonotonic(ctx: BodyCtx, tS: Double, segHint: Int, outRow: DoubleArray): Int {
		val nFk = ctx.nFreeK
		if (nFk == 0) return segHint
		if (ctx.effDriftMode == "linear") {
			outRow[0] = tS - ctx.t0S
			return segHint
		}
		val knotT = ctx.knotT
		val nK = knotT.size
		if (nK == 1) {
			for (c in 0 until nFk) outRow[c] = 0.0
			return 0
		}
		var seg = segHint
		while (seg < nK - 2 && knotT[seg + 1] <= tS) seg++
		val dt = max(knotT[seg + 1] - knotT[seg], 1e-9)
		val u = ((tS - knotT[seg]) / dt).coerceIn(0.0, 1.0)
		val fc = ctx.freeCols
		val br = ctx.bRefDrift
		for (c in 0 until nFk) {
			val k = fc[c]
			val raw = if (k == seg) {
				1.0 - u
			} else if (k == seg + 1) {
				u
			} else {
				0.0
			}
			outRow[c] = raw - br[c]
		}
		return seg
	}

	private fun evalDriftDot(ctx: BodyCtx, iSlot: Int, x: DoubleArray, bRow: DoubleArray): Double {
		val nFk = ctx.nFreeK
		if (nFk == 0) return 0.0
		val base = ctx.driftStart + iSlot * nFk
		if (ctx.effDriftMode == "linear") return x[base] * bRow[0]
		if (ctx.knotT.size == 1) return 0.0
		var v = 0.0
		for (c in 0 until nFk) {
			v += bRow[c] * x[base + c]
		}
		return v
	}

	private fun computeRRightAll(ctx: BodyCtx, x: DoubleArray, outRr: Array<DoubleArray>) {
		val psi0 = x[ctx.psi0Idx]
		val tmpE = DoubleArray(9)
		val tmpY = DoubleArray(9)
		for (i in 0 until ctx.kImu) {
			val phi = x[ctx.phiStart + i]
			val dy = x[ctx.dyStart + i]
			val dx = x[ctx.dxzStart + 2 * i]
			val dz = x[ctx.dxzStart + 2 * i + 1]
			IkMath.rotYMat3(psi0 + dy - phi, tmpY, 0)
			so3ExpDxz(dx, dz, tmpE)
			IkMath.mat3Mul(tmpY, 0, tmpE, 0, outRr[i], 0)
		}
	}

	private fun computeSlotWorldRotAt(
		ctx: BodyCtx,
		iSlot: Int,
		gridIdx: Int,
		tS: Double,
		x: DoubleArray,
		rRight9: DoubleArray,
		tmp1: DoubleArray,
		tmp2: DoubleArray,
		out9: DoubleArray,
	) {
		val imu = ctx.activeImus[iSlot]
		val ps = ctx.precond.sensors[imuToSensor(imu)]!!
		computeRtAt(ps, ctx.rStand[imu], gridIdx, tmp1, tmp2)
		IkMath.mat3Mul(tmp2, 0, rRight9, 0, tmp1, 0)
		val ang = x[ctx.phiStart + iSlot] - evalDriftAtT(ctx, iSlot, tS, x)
		rotYMulMat3(ang, tmp1, out9)
	}

	/**
	 * Compute `[0, 1]` HIP-IMU zero-derivative double-integral corroboration gate
	 * for one double-planted head episode (1-to-1 with `pelvis_motion.py`).
	 */
	private fun hipImuCorroborationGate(
		dispX: DoubleArray,
		dispZ: DoubleArray,
		idxG: IntArray,
		hipAccX: DoubleArray,
		hipAccZ: DoubleArray,
		hipOk: BooleanArray,
		n: Int,
		dtS: Double,
	): Double {
		val dtEff = max(dtS, 1e-4)
		val minRun = max(11, (MP_HIP_CORR_MIN_RUN_S / dtEff).roundToInt() + 1)
		if (n < minRun) return 1.0
		var nValid = 0
		for (i in 0 until n) {
			if (hipOk[i] &&
				hipAccX[i].isFinite() &&
				hipAccZ[i].isFinite() &&
				dispX[i].isFinite() &&
				dispZ[i].isFinite()
			) {
				nValid++
			}
		}
		if (nValid < minRun) return 1.0

		val halfMin = max(5, (0.5 * MP_HIP_CORR_MIN_RUN_S / dtEff).roundToInt())
		val halfMax = max(halfMin, (MP_HIP_CORR_MAX_HALF_S / dtEff).roundToInt())
		val dt2 = dtS * dtS
		var nTot = 0
		var sumLeg2 = 0.0
		var sumHip2 = 0.0
		var sumErr2 = 0.0
		var dotLH = 0.0
		var normL2 = 0.0
		var normH2 = 0.0

		var start = 0
		while (start < n) {
			val okS = hipOk[start] &&
				hipAccX[start].isFinite() &&
				hipAccZ[start].isFinite() &&
				dispX[start].isFinite() &&
				dispZ[start].isFinite()
			if (!okS) {
				start++
				continue
			}
			var end = start + 1
			while (end < n &&
				idxG[end] == idxG[end - 1] + 1 &&
				hipOk[end] &&
				hipAccX[end].isFinite() &&
				hipAccZ[end].isFinite() &&
				dispX[end].isFinite() &&
				dispZ[end].isFinite()
			) {
				end++
			}
			val runLen = end - start
			if (runLen >= 2 * halfMin + 1) {
				val hS = min(halfMax, (runLen - 1) / 2)
				val ker = DoubleArray(2 * hS + 1) { m -> 0.5 * (hS - abs(m - hS)) * dt2 }
				for (c in start + hS until end - hS) {
					val dx = dispX[c] - 0.5 * (dispX[c - hS] + dispX[c + hS])
					val dz = dispZ[c] - 0.5 * (dispZ[c - hS] + dispZ[c + hS])
					var ix = 0.0
					var iz = 0.0
					val base = c - hS
					for (m in 0 until ker.size) {
						val km = ker[m]
						ix += hipAccX[base + m] * km
						iz += hipAccZ[base + m] * km
					}
					val l2 = dx * dx + dz * dz
					val h2 = ix * ix + iz * iz
					val ex = dx + ix
					val ez = dz + iz
					sumLeg2 += l2
					sumHip2 += h2
					sumErr2 += ex * ex + ez * ez
					dotLH += dx * (-ix) + dz * (-iz)
					normL2 += l2
					normH2 += h2
					nTot++
				}
			}
			start = end
		}
		if (nTot == 0) return 1.0
		val sigLeg = sqrt(sumLeg2 / nTot)
		if (!sigLeg.isFinite() || sigLeg <= MP_HIP_CORR_MIN_DT_LEG_M) return 1.0
		val sigHip = sqrt(sumHip2 / nTot)
		val err = sqrt(sumErr2 / nTot)
		val denom = sqrt(normL2 * normH2)
		val corr = if (denom > 1e-12) dotLH / denom else 0.0
		val relErr = err / max(max(sigLeg, sigHip), 1e-12)
		val gCorr = ((corr - MP_HIP_CORR_LO) / max(MP_HIP_CORR_HI - MP_HIP_CORR_LO, 1e-9)).coerceIn(0.0, 1.0)
		val gErr = ((MP_HIP_REL_ERR_HI - relErr) / max(MP_HIP_REL_ERR_HI - MP_HIP_REL_ERR_LO, 1e-9)).coerceIn(0.0, 1.0)
		return gCorr * gErr
	}

	/**
	 * Estimate guarded horizontal-only (XZ) relative pelvis displacement per head episode
	 * from the two planted leg chains (1-to-1 with `pelvis_motion.py`).
	 * Vertical Y component is strictly 0.0 so deep squats never leak vertical displacement.
	 */
	private fun addMovingPelvisInto(
		ctx: BodyCtx,
		x: DoubleArray,
		rr: Array<DoubleArray>,
		bones: DoubleArray,
		pC7HOut: DoubleArray,
	) {
		val mH = ctx.mH
		val mL = ctx.mL
		val nEp = ctx.nEpH
		if (nEp <= 0 || mH <= 0 || mL <= 0 || !ctx.hasLegL || !ctx.hasLegR || !ctx.hasHip) return
		val iHp = ctx.slotIdx[IMU_HIP]
		val iLTh = ctx.slotIdx[IMU_L_TH]
		val iLSh = ctx.slotIdx[IMU_L_SH]
		val iRTh = ctx.slotIdx[IMU_R_TH]
		val iRSh = ctx.slotIdx[IMU_R_SH]
		val hw = bones[5]
		val lTh = bones[6]
		val lTi = bones[7]
		val fs = bones[9]

		val rows = IntArray(mH) { -1 }
		val valid = BooleanArray(mH)
		val epSamples = IntArray(nEp)
		val epSupport = DoubleArray(nEp)
		val rHp = DoubleArray(9)
		val rLTh = DoubleArray(9)
		val rLSh = DoubleArray(9)
		val rRTh = DoubleArray(9)
		val rRSh = DoubleArray(9)
		val tmp1 = DoubleArray(9)
		val tmp2 = DoubleArray(9)

		var lp = 0
		for (k in 0 until mH) {
			val ep = ctx.headEp[k]
			if (ep < 0) continue
			val g = ctx.idxH[k]
			while (lp < mL && ctx.idxL[lp] < g) lp++
			if (lp >= mL || ctx.idxL[lp] != g) continue
			if (!ctx.wHBal[k].isFinite()) continue
			if (!ctx.legLMask[lp] || !ctx.legRMask[lp]) continue
			val sup = min(ctx.plantedLAt(lp), ctx.plantedRAt(lp))
			if (!sup.isFinite()) continue
			rows[k] = lp
			valid[k] = true
			epSamples[ep]++
			epSupport[ep] += sup
		}
		val eligible = BooleanArray(nEp) { e -> epSamples[e] > 0 && epSupport[e] > PLANTED_EP_THRESH * epSamples[e] }
		var anyElig = false
		for (k in 0 until mH) {
			if (valid[k] && eligible[ctx.headEp[k]]) {
				anyElig = true
			} else {
				valid[k] = false
			}
		}
		if (!anyElig) return

		val sw = DoubleArray(nEp)
		val mLx = DoubleArray(nEp)
		val mLz = DoubleArray(nEp)
		val mRx = DoubleArray(nEp)
		val mRz = DoubleArray(nEp)
		val pLx = DoubleArray(mH)
		val pLz = DoubleArray(mH)
		val pRx = DoubleArray(mH)
		val pRz = DoubleArray(mH)
		for (k in 0 until mH) {
			if (!valid[k]) continue
			val ep = ctx.headEp[k]
			val g = ctx.idxH[k]
			val t = g * ctx.dtS
			val w = ctx.wHBal[k]
			computeSlotWorldRotAt(ctx, iHp, g, t, x, rr[iHp], tmp1, tmp2, rHp)
			computeSlotWorldRotAt(ctx, iLTh, g, t, x, rr[iLTh], tmp1, tmp2, rLTh)
			computeSlotWorldRotAt(ctx, iLSh, g, t, x, rr[iLSh], tmp1, tmp2, rLSh)
			computeSlotWorldRotAt(ctx, iRTh, g, t, x, rr[iRTh], tmp1, tmp2, rRTh)
			computeSlotWorldRotAt(ctx, iRSh, g, t, x, rr[iRSh], tmp1, tmp2, rRSh)
			pLx[k] = lTh * rLTh[1] + lTi * rLSh[1] + fs * rLSh[2] + 0.5 * hw * rHp[0]
			pLz[k] = lTh * rLTh[7] + lTi * rLSh[7] + fs * rLSh[8] + 0.5 * hw * rHp[6]
			pRx[k] = lTh * rRTh[1] + lTi * rRSh[1] + fs * rRSh[2] - 0.5 * hw * rHp[0]
			pRz[k] = lTh * rRTh[7] + lTi * rRSh[7] + fs * rRSh[8] - 0.5 * hw * rHp[6]
			sw[ep] += w
			mLx[ep] += w * pLx[k]
			mLz[ep] += w * pLz[k]
			mRx[ep] += w * pRx[k]
			mRz[ep] += w * pRz[k]
		}
		for (e in 0 until nEp) {
			val inv = 1.0 / max(sw[e], 1e-15)
			mLx[e] *= inv
			mLz[e] *= inv
			mRx[e] *= inv
			mRz[e] *= inv
		}

		val comX = DoubleArray(mH)
		val comZ = DoubleArray(mH)
		val comE = DoubleArray(nEp)
		val misE = DoubleArray(nEp)
		for (k in 0 until mH) {
			if (!valid[k]) continue
			val ep = ctx.headEp[k]
			val w = ctx.wHBal[k]
			val cLx = pLx[k] - mLx[ep]
			val cLz = pLz[k] - mLz[ep]
			val cRx = pRx[k] - mRx[ep]
			val cRz = pRz[k] - mRz[ep]
			val cx = 0.5 * (cLx + cRx)
			val cz = 0.5 * (cLz + cRz)
			val mx = 0.5 * (cLx - cRx)
			val mz = 0.5 * (cLz - cRz)
			comX[k] = cx
			comZ[k] = cz
			comE[ep] += w * (cx * cx + cz * cz)
			misE[ep] += w * (mx * mx + mz * mz)
		}
		val gain = DoubleArray(nEp) { e ->
			(1.0 - misE[e] / max(comE[e], 1e-15)).coerceIn(0.0, 1.0)
		}

		// Optional HIP-IMU double-integral corroboration (blocks coherent dual-leg faults)
		val bsHip = ctx.bodyBand.sensors[imuToSensor(IMU_HIP)]
		val kHip = bsHip?.k
		if (bsHip != null && kHip != null) {
			var uMid0 = 0.0
			var uMid1 = 0.0
			var uMid2 = 0.0
			var uCnt = 0
			for (e in ctx.svfEdgeP.indices) {
				if (ctx.svfEdgeP[e] != S_HEAD &&
					sensorToImu(ctx.svfEdgeP[e]) == IMU_HIP &&
					(ctx.svfEdgeC[e] == IMU_L_TH || ctx.svfEdgeC[e] == IMU_R_TH)
				) {
					val off = ctx.uEdgeOff[e]
					uMid0 += x[off]
					uMid1 += x[off + 1]
					uMid2 += x[off + 2]
					uCnt++
				}
			}
			if (uCnt > 0) {
				val invU = 1.0 / uCnt
				uMid0 *= invU
				uMid1 *= invU
				uMid2 *= invU
			}
			val uRt = DoubleArray(3)
			IkMath.mat3MulVec(rr[iHp], 0, uMid0, uMid1, uMid2, uRt, 0)
			val kt = DoubleArray(9)
			val rs = ctx.rStand[IMU_HIP]
			val bRow = DoubleArray(max(1, ctx.nFreeK))
			for (ep in 0 until nEp) {
				if (gain[ep] <= 1e-9) continue
				var cnt = 0
				for (k in 0 until mH) if (valid[k] && ctx.headEp[k] == ep) cnt++
				if (cnt == 0) continue
				val dx = DoubleArray(cnt)
				val dz = DoubleArray(cnt)
				val idxG = IntArray(cnt)
				val ax = DoubleArray(cnt)
				val az = DoubleArray(cnt)
				val hOk = BooleanArray(cnt)
				var p = 0
				for (k in 0 until mH) {
					if (!valid[k] || ctx.headEp[k] != ep) continue
					val g = ctx.idxH[k]
					val t = g * ctx.dtS
					dx[p] = comX[k]
					dz[p] = comZ[k]
					idxG[p] = g
					val flOk = hasFlag(bsHip.flags, g, FLAG_DERIV_OBS)
					hOk[p] = flOk
					if (flOk) {
						computeKtAt(bsHip, rs, g, tmp1, kt)
						val aRtX = bsHip.ax[g].toDouble() + kt[0] * uRt[0] + kt[1] * uRt[1] + kt[2] * uRt[2]
						val aRtZ = bsHip.az[g].toDouble() + kt[6] * uRt[0] + kt[7] * uRt[1] + kt[8] * uRt[2]
						val ang = x[ctx.phiStart + iHp] -
							if (ctx.nFreeK > 0) {
								evalDriftBasisRow(ctx, t, bRow)
								evalDriftDot(ctx, iHp, x, bRow)
							} else {
								0.0
							}
						val ca = cos(ang)
						val sa = sin(ang)
						ax[p] = ca * aRtX + sa * aRtZ
						az[p] = -sa * aRtX + ca * aRtZ
					}
					p++
				}
				gain[ep] *= hipImuCorroborationGate(dx, dz, idxG, ax, az, hOk, cnt, ctx.dtS)
			}
		}

		for (k in 0 until mH) {
			if (!valid[k]) continue
			val ep = ctx.headEp[k]
			val gEp = gain[ep]
			var dx = comX[k] * gEp
			var dz = comZ[k] * gEp
			val rXz = hypot(dx, dz)
			if (rXz > MP_SOFT_CAP_START_M) {
				val rEff = MP_SOFT_CAP_START_M + MP_SOFT_CAP_SPAN_M * kotlin.math.tanh((rXz - MP_SOFT_CAP_START_M) / MP_SOFT_CAP_SPAN_M)
				val s = rEff / max(rXz, 1e-12)
				dx *= s
				dz *= s
			}
			val base = k * 3
			pC7HOut[base] += dx
			pC7HOut[base + 2] += dz
		}
	}

	/** Median signed `sole_y - y_floor` (cm) across planted frames with HMD drop >= 0.25 m. */
	private fun computeDeep25pSoleYCm(ctx: BodyCtx, x: DoubleArray): Double {
		if (ctx.mL <= 0 || !ctx.hasChest || !ctx.hasHip) return Double.NaN
		val head = ctx.precond.sensors[S_HEAD] ?: return Double.NaN
		val bones = DoubleArray(10)
		unpackBones(ctx, x, bones)
		val hAnk = bones[8]
		val yFloor = x[ctx.yFloorIdx]
		val rr = Array(ctx.kImu) { DoubleArray(9) }
		computeRRightAll(ctx, x, rr)
		val iCh = ctx.slotIdx[IMU_CHEST]
		val iWa = ctx.slotIdx[IMU_WAIST]
		val iHp = ctx.slotIdx[IMU_HIP]
		val iLTh = ctx.slotIdx[IMU_L_TH]
		val iLSh = ctx.slotIdx[IMU_L_SH]
		val iRTh = ctx.slotIdx[IMU_R_TH]
		val iRSh = ctx.slotIdx[IMU_R_SH]
		val rt0 = Array(ctx.kImu) { DoubleArray(9) }
		val rW0 = Array(ctx.kImu) { DoubleArray(9) }
		val rHmd = DoubleArray(9)
		val rWa0 = DoubleArray(9)
		val tmp1 = DoubleArray(9)
		val w9 = DoubleArray(9)
		val w3 = DoubleArray(3)
		val rSl27 = DoubleArray(27)
		val d4 = DoubleArray(4)
		val ank0 = DoubleArray(6)
		val vals = ArrayList<Double>()
		for (k in 0 until ctx.mL) {
			val g = ctx.idxL[k]
			val hy = if (ctx.pHmdLY != null) ctx.pHmdLY!![k].toDouble() else head.vy[g].toDouble()
			if ((ctx.yStandHmdM - hy) < 0.25) continue
			val plL = if (ctx.hasLegL && ctx.legLMask[k]) ctx.plantedLAt(k) else 0.0
			val plR = if (ctx.hasLegR && ctx.legRMask[k]) ctx.plantedRAt(k) else 0.0
			val useL = plL > PLANTED_EP_THRESH
			val useR = plR > PLANTED_EP_THRESH
			if (!useL && !useR) continue
			val t = g * ctx.dtS
			val rHL = ctx.rHmdL
			if (rHL != null) {
				for (c in 0 until 9) rHmd[c] = rHL[c][k].toDouble()
			} else {
				quatAtToMat3(head, g, rHmd)
			}
			val hx = if (ctx.pHmdLX != null) ctx.pHmdLX!![k].toDouble() else head.vx[g].toDouble()
			val hz = if (ctx.pHmdLZ != null) ctx.pHmdLZ!![k].toDouble() else head.vz[g].toDouble()
			computeFrameSlotWorldRots(ctx, g, t, x, rr, tmp1, rt0, rW0)
			if (iWa >= 0) {
				System.arraycopy(rW0[iWa], 0, rWa0, 0, 9)
			} else {
				waistWithoutTracker(rW0[iHp], rW0[iCh], rWa0, w9, w3)
			}
			computeFrameAnkles(
				rHmd, hx, hy, hz,
				rW0[iCh], rWa0, rW0[iHp],
				if (useL) rW0[iLTh] else null, if (useL) rW0[iLSh] else null,
				if (useR) rW0[iRTh] else null, if (useR) rW0[iRSh] else null,
				bones, rSl27, d4, ank0,
			)
			if (useL) vals.add((ank0[1] - hAnk) - yFloor)
			if (useR) vals.add((ank0[4] - hAnk) - yFloor)
		}
		if (vals.size < 20) return Double.NaN
		val arr = vals.toDoubleArray()
		arr.sort()
		val mid = arr.size / 2
		val med = if ((arr.size and 1) == 1) arr[mid] else 0.5 * (arr[mid - 1] + arr[mid])
		return med * 100.0
	}

	/**
	 * Compute `ref_v5`-style `ch_rot_scale` precision factor on `idx_S` matching Python v4.1
	 * `_compute_ch_rot_scale_S` (`r8_body_legs_solve.py:2449-2494`).
	 */
	private fun computeChSqrtRotScaleS(ctx: BodyCtx, x: DoubleArray, rr: Array<DoubleArray>): FloatArray? {
		val mS = ctx.mS
		if (mS <= 0 || !ctx.effChRotScale) return null
		val iCh = ctx.slotIdx[IMU_CHEST]
		if (iCh < 0) return null
		var hcEdge = -1
		for (e in ctx.svfEdgeP.indices) {
			if (ctx.svfEdgeP[e] == S_HEAD && ctx.svfEdgeC[e] == IMU_CHEST) {
				hcEdge = e
				break
			}
		}
		if (hcEdge < 0) return null
		val bsCh = ctx.bodyBand.sensors[imuToSensor(IMU_CHEST)] ?: return null
		val bsHd = ctx.bodyBand.sensors[S_HEAD] ?: return null
		val headK = bsHd.k ?: return null
		val us = ctx.uEdgeOff[hcEdge]
		val uChRt = DoubleArray(3)
		IkMath.mat3MulVec(rr[iCh], 0, x[us], x[us + 1], x[us + 2], uChRt, 0)
		val bones = DoubleArray(10)
		unpackBones(ctx, x, bones)
		val lHead = bones[0]
		val lNeck = bones[1]
		val ktChunksCh = ctx.ktRot?.get(IMU_CHEST)
		val tmp1 = DoubleArray(9)
		val ktCh = DoubleArray(9)
		val csAc = DoubleArray(mS + 1)
		val csKuc = DoubleArray(mS + 1)
		val csAhn = DoubleArray(mS + 1)
		val csKuh = DoubleArray(mS + 1)
		val aSX = ctx.aHeadSX
		val aSZ = ctx.aHeadSZ
		val kHS = ctx.kHeadS
		for (k in 0 until mS) {
			val g = ctx.idxS[k]
			if (ktChunksCh != null) {
				System.arraycopy(ktChunksCh[k ushr KT_CHUNK_SHIFT], (k and KT_CHUNK_MASK) * 9, ktCh, 0, 9)
			} else {
				computeKtAt(bsCh, ctx.rStand[IMU_CHEST], g, tmp1, ktCh)
			}
			val acx = bsCh.ax[g].toDouble()
			val acz = bsCh.az[g].toDouble()
			val kucx = ktCh[0] * uChRt[0] + ktCh[1] * uChRt[1] + ktCh[2] * uChRt[2]
			val kucz = ktCh[6] * uChRt[0] + ktCh[7] * uChRt[1] + ktCh[8] * uChRt[2]
			val ahx: Double
			val ahz: Double
			val kuhx: Double
			val kuhz: Double
			if (kHS != null && aSX != null && aSZ != null) {
				ahx = aSX[k].toDouble()
				ahz = aSZ[k].toDouble()
				kuhx = -lNeck * kHS[1][k].toDouble() + lHead * kHS[2][k].toDouble()
				kuhz = -lNeck * kHS[7][k].toDouble() + lHead * kHS[8][k].toDouble()
			} else {
				ahx = bsHd.ax[g].toDouble()
				ahz = bsHd.az[g].toDouble()
				kuhx = -lNeck * headK[1][g].toDouble() + lHead * headK[2][g].toDouble()
				kuhz = -lNeck * headK[7][g].toDouble() + lHead * headK[8][g].toDouble()
			}
			val ahnx = ahx + kuhx
			val ahnz = ahz + kuhz
			val ac2 = acx * acx + acz * acz
			val kuc2 = kucx * kucx + kucz * kucz
			val ahn2 = ahnx * ahnx + ahnz * ahnz
			val kuh2 = kuhx * kuhx + kuhz * kuhz
			csAc[k + 1] = csAc[k] + if (ac2.isFinite()) ac2 else 0.0
			csKuc[k + 1] = csKuc[k] + if (kuc2.isFinite()) kuc2 else 0.0
			csAhn[k + 1] = csAhn[k] + if (ahn2.isFinite()) ahn2 else 0.0
			csKuh[k + 1] = csKuh[k] + if (kuh2.isFinite()) kuh2 else 0.0
		}
		val out = FloatArray(mS) { 1f }
		val halfW = 0.75
		var lo = 0
		var hi = 0
		for (k in 0 until mS) {
			val tk = ctx.idxS[k] * ctx.dtS
			val tLo = tk - halfW
			val tHi = tk + halfW
			while (lo < mS && ctx.idxS[lo] * ctx.dtS < tLo) lo++
			while (hi < mS && ctx.idxS[hi] * ctx.dtS <= tHi) hi++
			val cnt = max(hi - lo, 1).toDouble()
			val rmsAc = sqrt(max(0.0, (csAc[hi] - csAc[lo]) / cnt))
			val rmsKuc = sqrt(max(0.0, (csKuc[hi] - csKuc[lo]) / cnt))
			val rmsAhn = sqrt(max(0.0, (csAhn[hi] - csAhn[lo]) / cnt))
			val rmsKuh = sqrt(max(0.0, (csKuh[hi] - csKuh[lo]) / cnt))
			val rhoCh = rmsKuc / max(rmsAc, 1e-4)
			val rhoHd = rmsKuh / max(rmsAhn, 1e-4)
			val rhoRot2 = rhoCh * rhoCh + rhoHd * rhoHd
			val q = rhoRot2 / 0.45
			val sc = 1.0 / (1.0 + q * q)
			out[k] = if (sc.isFinite()) sqrt(sc.coerceIn(0.0, 1.0)).toFloat() else 1f
		}
		return out
	}

	private fun updateFrozenWeights(ctx: BodyCtx, x: DoubleArray) {
		updateFrozenWeightsInto(ctx, x, ctx.pC7H, ctx.r3RollScaleL)
	}

	private fun updateFrozenWeightsInto(
		ctx: BodyCtx,
		x: DoubleArray,
		pC7HOut: DoubleArray,
		r3RollScaleLOut: DoubleArray,
	) {
		val rr = Array(ctx.kImu) { DoubleArray(9) }
		computeRRightAll(ctx, x, rr)
		ctx.chSqrtRotScaleS = if (ctx.effChRotScale) computeChSqrtRotScaleS(ctx, x, rr) else null
		val bones = DoubleArray(10)
		unpackBones(ctx, x, bones)
		val lChTot = bones[2]
		val lWa = bones[3]
		val lHip = bones[4]
		val w6t = if (ctx.w6tIdx >= 0) x[ctx.w6tIdx] else 0.68

		val tmp1 = DoubleArray(9)
		val tmp2 = DoubleArray(9)
		val rCh = DoubleArray(9)
		val rHp = DoubleArray(9)
		val rWa = DoubleArray(9)
		val w9 = DoubleArray(9)
		val w3 = DoubleArray(3)

		// 1. Head torso counter-sway p_c7_H
		if (ctx.mH > 0 && ctx.hasChest) {
			val iCh = ctx.slotIdx[IMU_CHEST]
			val iWa = ctx.slotIdx[IMU_WAIST]
			val iHp = ctx.slotIdx[IMU_HIP]
			for (k in 0 until ctx.mH) {
				val g = ctx.idxH[k]
				val t = g * ctx.dtS
				computeSlotWorldRotAt(ctx, iCh, g, t, x, rr[iCh], tmp1, tmp2, rCh)
				var px = lChTot * rCh[1]
				var py = lChTot * rCh[4]
				var pz = lChTot * rCh[7]
				if (iHp >= 0) {
					computeSlotWorldRotAt(ctx, iHp, g, t, x, rr[iHp], tmp1, tmp2, rHp)
					if (iWa >= 0) {
						computeSlotWorldRotAt(ctx, iWa, g, t, x, rr[iWa], tmp1, tmp2, rWa)
					} else {
						waistWithoutTracker(rHp, rCh, rWa, w9, w3)
					}
					px += lWa * rWa[1] + lHip * rHp[1]
					py += lWa * rWa[4] + lHip * rHp[4]
					pz += lWa * rWa[7] + lHip * rHp[7]
				}
				val base = k * 3
				pC7HOut[base + 0] = px
				pC7HOut[base + 1] = py
				pC7HOut[base + 2] = pz
			}
			if (ctx.scales.r1Head != 0.0) {
				addMovingPelvisInto(ctx, x, rr, bones, pC7HOut)
			}
		}

		// 2. R3 hip roll scale
		if (ctx.mL > 0 && ctx.hasHip) {
			val iHp = ctx.slotIdx[IMU_HIP]
			val psHp = ctx.precond.sensors[imuToSensor(IMU_HIP)]!!
			val rrHp = rr[iHp]
			val rx0 = rrHp[0]
			val rx1 = rrHp[3]
			val rx2 = rrHp[6]
			for (k in 0 until ctx.mL) {
				val g = ctx.idxL[k]
				computeRtAt(psHp, ctx.rStand[IMU_HIP], g, tmp1, tmp2)
				val rollY = 0.28 * (tmp2[3] * rx0 + tmp2[4] * rx1 + tmp2[5] * rx2)
				val q = rollY / 0.013
				r3RollScaleLOut[k] = 1.0 / sqrt(1.0 + q * q)
			}
		} else {
			r3RollScaleLOut.fill(1.0)
		}
	}

	// -----------------------------------------------------------------------
	// Loss / IRLS helpers
	// -----------------------------------------------------------------------

	private fun scalarLossWeightAndCost(r: Double, loss: Int, fScale: Double, out2: DoubleArray) {
		if (loss == LOSS_LINEAR) {
			out2[0] = 1.0
			out2[1] = 0.5 * r * r
			return
		}
		val fs2 = fScale * fScale
		val z = (r * r) / fs2
		if (loss == LOSS_SOFT_L1) {
			val sq = sqrt(1.0 + z)
			out2[0] = 1.0 / sq
			out2[1] = fs2 * (sq - 1.0)
		} else {
			out2[0] = 1.0 / (1.0 + z)
			out2[1] = 0.5 * fs2 * ln(1.0 + z)
		}
	}

	private fun vec3LossWeightAndCostUnDiluted(
		r0: Double,
		r1: Double,
		r2: Double,
		sw: Double,
		loss: Int,
		fScale: Double,
		out2: DoubleArray,
	) {
		val r2Sum = r0 * r0 + r1 * r1 + r2 * r2
		if (loss == LOSS_LINEAR) {
			out2[0] = 1.0
			out2[1] = 0.5 * r2Sum
			return
		}
		if (sw <= 1e-12) {
			out2[0] = 1.0
			out2[1] = 0.5 * r2Sum
			return
		}
		val cSvf = if (loss == LOSS_CAUCHY) {
			3.0
		} else if (loss == LOSS_SOFT_L1) {
			2.0
		} else {
			fScale
		}
		val fEff = sw * cSvf
		val fs2 = fEff * fEff
		val z = r2Sum / fs2
		if (loss == LOSS_SOFT_L1) {
			val sq = sqrt(1.0 + z)
			out2[0] = 1.0 / sq
			out2[1] = fs2 * (sq - 1.0)
		} else {
			out2[0] = 1.0 / (1.0 + z)
			out2[1] = 0.5 * fs2 * ln(1.0 + z)
		}
	}

	private fun vec3LossWeightAndCost(r0: Double, r1: Double, r2: Double, loss: Int, fScale: Double, out2: DoubleArray) {
		val r2Sum = r0 * r0 + r1 * r1 + r2 * r2
		if (loss == LOSS_LINEAR) {
			out2[0] = 1.0
			out2[1] = 0.5 * r2Sum
			return
		}
		val fs2 = fScale * fScale
		val z = r2Sum / fs2
		if (loss == LOSS_SOFT_L1) {
			val sq = sqrt(1.0 + z)
			out2[0] = 1.0 / sq
			out2[1] = fs2 * (sq - 1.0)
		} else {
			out2[0] = 1.0 / (1.0 + z)
			out2[1] = 0.5 * fs2 * ln(1.0 + z)
		}
	}

	private fun addLocalHgToGlobal(
		cols: IntArray,
		nc: Int,
		hLoc: DoubleArray,
		gLoc: DoubleArray,
		hGlobal: DoubleArray,
		gGlobal: DoubleArray,
		nP: Int,
	) {
		for (a in 0 until nc) {
			val ja = cols[a]
			gGlobal[ja] += gLoc[a]
			val rowL = a * nc
			for (b in a until nc) {
				val jb = cols[b]
				val v = hLoc[rowL + b]
				hGlobal[ja * nP + jb] += v
				if (ja != jb) hGlobal[jb * nP + ja] += v
			}
		}
	}

	private fun symmetrizeInPlace(h: DoubleArray, n: Int) {
		for (i in 0 until n) {
			for (j in i + 1 until n) {
				val v = 0.5 * (h[i * n + j] + h[j * n + i])
				h[i * n + j] = v
				h[j * n + i] = v
			}
		}
	}

	// -----------------------------------------------------------------------
	// Streaming Block 1: R1_HEAD (exact analytical affine + VarPro)
	// -----------------------------------------------------------------------

	private fun evalAndAccumR1Head(
		ctx: BodyCtx,
		x: DoubleArray,
		loss: Int,
		fScale: Double,
		invG: Double,
		accumHg: Boolean,
		hGlobal: DoubleArray,
		gGlobal: DoubleArray,
		statsOut: DoubleArray?,
		chOut: MutableMap<String, CalibV34ChannelResidual>?,
		pC7H: DoubleArray = ctx.pC7H,
	): Double {
		val sc = ctx.scales.r1Head
		if (sc == 0.0 || ctx.mH <= 0 || !ctx.hasChest || ctx.nEpH <= 0) return 0.0
		val head = ctx.precond.sensors[S_HEAD] ?: return 0.0
		val mH = ctx.mH
		val nEp = ctx.nEpH
		val bones = DoubleArray(10)
		unpackBones(ctx, x, bones)
		val lHead = bones[0]
		val lNeck = bones[1]

		val jHeadFree = accumHg && !ctx.lockCalBones && (ctx.ub[ctx.bonesStart] - ctx.lb[ctx.bonesStart]) > 1e-12
		val jNeckFree = accumHg && !ctx.lockCalBones && (ctx.ub[ctx.bonesStart + 1] - ctx.lb[ctx.bonesStart + 1]) > 1e-12
		val sw = DoubleArray(nEp)
		val cEp = DoubleArray(nEp * 3)
		val dcHead = if (jHeadFree) DoubleArray(nEp * 3) else DoubleArray(0)
		val dcNeck = if (jNeckFree) DoubleArray(nEp * 3) else DoubleArray(0)
		val rHmd = DoubleArray(9)

		// Pass 1: episode weighted means
		for (k in 0 until mH) {
			val ep = ctx.headEp[k]
			if (ep < 0) continue
			val g = ctx.idxH[k]
			val w = ctx.wHBal[k]
			val rHH = ctx.rHmdH
			if (rHH != null) {
				for (c in 0 until 9) rHmd[c] = rHH[c][k].toDouble()
			} else {
				quatAtToMat3(head, g, rHmd)
			}
			val cBase = k * 3
			val pHX = ctx.pHmdHX
			val pHY = ctx.pHmdHY
			val pHZ = ctx.pHmdHZ
			val hx = if (pHX != null) pHX[k].toDouble() else head.vx[g].toDouble()
			val hy = if (pHY != null) pHY[k].toDouble() else head.vy[g].toDouble()
			val hz = if (pHZ != null) pHZ[k].toDouble() else head.vz[g].toDouble()
			val px = hx - pC7H[cBase] - lNeck * rHmd[1] + lHead * rHmd[2]
			val py = hy - pC7H[cBase + 1] - lNeck * rHmd[4] + lHead * rHmd[5]
			val pz = hz - pC7H[cBase + 2] - lNeck * rHmd[7] + lHead * rHmd[8]
			sw[ep] += w
			val eBase = ep * 3
			cEp[eBase] += w * px
			cEp[eBase + 1] += w * py
			cEp[eBase + 2] += w * pz
			if (jHeadFree) {
				dcHead[eBase] += w * rHmd[2]
				dcHead[eBase + 1] += w * rHmd[5]
				dcHead[eBase + 2] += w * rHmd[8]
			}
			if (jNeckFree) {
				dcNeck[eBase] -= w * rHmd[1]
				dcNeck[eBase + 1] -= w * rHmd[4]
				dcNeck[eBase + 2] -= w * rHmd[7]
			}
		}
		for (e in 0 until nEp) {
			if (sw[e] > 1e-12) {
				val inv = 1.0 / sw[e]
				val eb = e * 3
				cEp[eb] *= inv
				cEp[eb + 1] *= inv
				cEp[eb + 2] *= inv
				if (jHeadFree) {
					dcHead[eb] *= inv
					dcHead[eb + 1] *= inv
					dcHead[eb + 2] *= inv
				}
				if (jNeckFree) {
					dcNeck[eb] *= inv
					dcNeck[eb + 1] *= inv
					dcNeck[eb + 2] *= inv
				}
			}
		}

		// Pass 2: residuals, cost, stats, and 2x2 analytical normal equations
		val chRes = if (chOut != null) FloatArray(mH * 3) else null
		val chW = if (chOut != null) FloatArray(mH) else null
		val invSig = 1.0 / 0.014
		val lw = DoubleArray(2)
		var cost = 0.0
		var h00 = 0.0
		var h01 = 0.0
		var h11 = 0.0
		var g0 = 0.0
		var g1 = 0.0
		val c2 = 6.25
		for (k in 0 until mH) {
			val ep = ctx.headEp[k]
			if (ep < 0) continue
			val g = ctx.idxH[k]
			val rHH = ctx.rHmdH
			if (rHH != null) {
				for (c in 0 until 9) rHmd[c] = rHH[c][k].toDouble()
			} else {
				quatAtToMat3(head, g, rHmd)
			}
			val cBase = k * 3
			val eBase = ep * 3
			val pHX = ctx.pHmdHX
			val pHY = ctx.pHmdHY
			val pHZ = ctx.pHmdHZ
			val hx = if (pHX != null) pHX[k].toDouble() else head.vx[g].toDouble()
			val hy = if (pHY != null) pHY[k].toDouble() else head.vy[g].toDouble()
			val hz = if (pHZ != null) pHZ[k].toDouble() else head.vz[g].toDouble()
			val dx = hx - pC7H[cBase] - lNeck * rHmd[1] + lHead * rHmd[2] - cEp[eBase]
			val dy = hy - pC7H[cBase + 1] - lNeck * rHmd[4] + lHead * rHmd[5] - cEp[eBase + 1]
			val dz = hz - pC7H[cBase + 2] - lNeck * rHmd[7] + lHead * rHmd[8] - cEp[eBase + 2]
			val rw0 = dx * invSig
			val rw1 = dy * invSig
			val rw2 = dz * invSig
			val sW = ctx.sqrtWHAt(k) * sc
			val r0 = rw0 * sW
			val r1 = rw1 * sW
			val r2 = rw2 * sW

			if (chRes != null && chW != null) {
				chRes[cBase] = rw0.toFloat()
				chRes[cBase + 1] = rw1.toFloat()
				chRes[cBase + 2] = rw2.toFloat()
				chW[k] = (sW * sW).toFloat()
			}
			if (statsOut != null) {
				statsOut[0] += 0.5 * c2 * (ln(1.0 + r0 * r0 / c2) + ln(1.0 + r1 * r1 / c2) + ln(1.0 + r2 * r2 / c2))
				statsOut[1] += (sW * sW) * 3.0
				statsOut[2] += r0 * r0 + r1 * r1 + r2 * r2
			}
			val wMul = sW * invSig
			for (d in 0 until 3) {
				val rd = if (d == 0) {
					r0
				} else if (d == 1) {
					r1
				} else {
					r2
				}
				scalarLossWeightAndCost(rd, loss, fScale, lw)
				cost += lw[1]
				if (jHeadFree || jNeckFree) {
					val wd = lw[0] * invG
					val j0 = if (jHeadFree) (rHmd[d * 3 + 2] - dcHead[eBase + d]) * wMul else 0.0
					val j1 = if (jNeckFree) (-rHmd[d * 3 + 1] - dcNeck[eBase + d]) * wMul else 0.0
					h00 += wd * j0 * j0
					h01 += wd * j0 * j1
					h11 += wd * j1 * j1
					g0 += wd * j0 * rd
					g1 += wd * j1 * rd
				}
			}
		}
		if (jHeadFree || jNeckFree) {
			val jH = ctx.bonesStart
			val jN = ctx.bonesStart + 1
			val nP = ctx.nParams
			if (jHeadFree) {
				hGlobal[jH * nP + jH] += h00
				gGlobal[jH] += g0
			}
			if (jNeckFree) {
				hGlobal[jN * nP + jN] += h11
				gGlobal[jN] += g1
			}
			if (jHeadFree && jNeckFree) {
				hGlobal[jH * nP + jN] += h01
				hGlobal[jN * nP + jH] += h01
			}
		}
		if (chOut != null && chRes != null && chW != null) {
			chOut["R1_HEAD"] = CalibV34ChannelResidual("R1_HEAD", mH, 3, ctx.idxH, chRes, chW)
		}
		return cost
	}

	// -----------------------------------------------------------------------
	// Streaming Block 2: Lower Kinematics (R2_LEG_L/R + R3_FLOOR_L/R)
	// -----------------------------------------------------------------------

	private fun computeFrameAnkles(
		rHmd: DoubleArray,
		pHmdX: Double,
		pHmdY: Double,
		pHmdZ: Double,
		rCh: DoubleArray,
		rWa: DoubleArray,
		rHp: DoubleArray,
		rLTh: DoubleArray?,
		rLSh: DoubleArray?,
		rRTh: DoubleArray?,
		rRSh: DoubleArray?,
		bones: DoubleArray,
		rSl27: DoubleArray,
		d4: DoubleArray,
		outAnk6: DoubleArray,
	) {
		computeLumbarOnlyDeltasRad(rHp, rWa, d4)
		val cNk = cos(d4[0])
		val sNk = sin(d4[0])
		val cCh = cos(d4[2])
		val sCh = sin(d4[2])
		val cWa = cos(d4[3])
		val sWa = sin(d4[3])
		val lHd = bones[0]
		val lNk = bones[1]
		val lCh = bones[2]
		val lWa = bones[3]
		val lHp = bones[4]
		val wHp = bones[5]
		val lTh = bones[6]
		val lTi = bones[7]
		val fs = bones[9]

		val pNkX = pHmdX + lHd * rHmd[2] - lNk * (rHmd[1] * cNk + rHmd[2] * sNk)
		val pNkY = pHmdY + lHd * rHmd[5] - lNk * (rHmd[4] * cNk + rHmd[5] * sNk)
		val pNkZ = pHmdZ + lHd * rHmd[8] - lNk * (rHmd[7] * cNk + rHmd[8] * sNk)

		val pHpX = pNkX - lCh * (rCh[1] * cCh + rCh[2] * sCh) - lWa * (rWa[1] * cWa + rWa[2] * sWa) - lHp * rHp[1]
		val pHpY = pNkY - lCh * (rCh[4] * cCh + rCh[5] * sCh) - lWa * (rWa[4] * cWa + rWa[5] * sWa) - lHp * rHp[4]
		val pHpZ = pNkZ - lCh * (rCh[7] * cCh + rCh[8] * sCh) - lWa * (rWa[7] * cWa + rWa[8] * sWa) - lHp * rHp[7]

		if (rLTh != null && rLSh != null) {
			outAnk6[0] = pHpX - 0.5 * wHp * rHp[0] - lTh * rLTh[1] - lTi * rLSh[1] - fs * rLSh[2]
			// v4.1 R3_FLOOR uses ankle joint height (p_ank_joint_y - h_ank) without foot_shift leakage.
			outAnk6[1] = pHpY - 0.5 * wHp * rHp[3] - lTh * rLTh[4] - lTi * rLSh[4]
			outAnk6[2] = pHpZ - 0.5 * wHp * rHp[6] - lTh * rLTh[7] - lTi * rLSh[7] - fs * rLSh[8]
		}
		if (rRTh != null && rRSh != null) {
			outAnk6[3] = pHpX + 0.5 * wHp * rHp[0] - lTh * rRTh[1] - lTi * rRSh[1] - fs * rRSh[2]
			outAnk6[4] = pHpY + 0.5 * wHp * rHp[3] - lTh * rRTh[4] - lTi * rRSh[4]
			outAnk6[5] = pHpZ + 0.5 * wHp * rHp[6] - lTh * rRTh[7] - lTi * rRSh[7] - fs * rRSh[8]
		}
	}

	private fun collectLowerActiveCols(ctx: BodyCtx): IntArray {
		val cols = ArrayList<Int>(48)
		if (!ctx.lockCalBones) {
			for (j in ctx.bonesStart until ctx.bonesStart + ctx.nBones) {
				if ((ctx.ub[j] - ctx.lb[j]) > 1e-12) cols.add(j)
			}
		}
		if ((ctx.ub[ctx.yFloorIdx] - ctx.lb[ctx.yFloorIdx]) > 1e-12) cols.add(ctx.yFloorIdx)
		if (ctx.w6tIdx >= 0 && (ctx.ub[ctx.w6tIdx] - ctx.lb[ctx.w6tIdx]) > 1e-12) cols.add(ctx.w6tIdx)
		if ((ctx.ub[ctx.psi0Idx] - ctx.lb[ctx.psi0Idx]) > 1e-12) cols.add(ctx.psi0Idx)
		for (i in 0 until ctx.kImu) {
			val p = ctx.phiStart + i
			val d = ctx.dyStart + i
			val x1 = ctx.dxzStart + 2 * i
			val x2 = x1 + 1
			if ((ctx.ub[p] - ctx.lb[p]) > 1e-12) cols.add(p)
			if ((ctx.ub[d] - ctx.lb[d]) > 1e-12) cols.add(d)
			if ((ctx.ub[x1] - ctx.lb[x1]) > 1e-12) cols.add(x1)
			if ((ctx.ub[x2] - ctx.lb[x2]) > 1e-12) cols.add(x2)
		}
		if (ctx.nFreeK > 0) {
			for (i in 0 until ctx.kImu) {
				val base = ctx.driftStart + i * ctx.nFreeK
				for (c in 0 until ctx.nFreeK) {
					if ((ctx.ub[base + c] - ctx.lb[base + c]) > 1e-12) cols.add(base + c)
				}
			}
		}
		return IntArray(cols.size) { cols[it] }
	}

	private fun computeFrameSlotWorldRots(
		ctx: BodyCtx,
		gridIdx: Int,
		tS: Double,
		x: DoubleArray,
		rr0: Array<DoubleArray>,
		tmp1: DoubleArray,
		rt0: Array<DoubleArray>,
		rW0: Array<DoubleArray>,
	) {
		for (i in 0 until ctx.kImu) {
			val imu = ctx.activeImus[i]
			val ps = ctx.precond.sensors[imuToSensor(imu)]!!
			computeRtAt(ps, ctx.rStand[imu], gridIdx, tmp1, rt0[i])
			IkMath.mat3Mul(rt0[i], 0, rr0[i], 0, tmp1, 0)
			val ang = x[ctx.phiStart + i] - evalDriftAtT(ctx, i, tS, x)
			rotYMulMat3(ang, tmp1, rW0[i])
		}
	}

	private fun computeFrameAnkleDerivs(
		ctx: BodyCtx,
		x: DoubleArray,
		cols: IntArray,
		nc: Int,
		tS: Double,
		rHmd: DoubleArray,
		pHmdX: Double,
		pHmdY: Double,
		pHmdZ: Double,
		rt0: Array<DoubleArray>,
		rW0: Array<DoubleArray>,
		rWp: Array<DoubleArray>,
		rWa0: DoubleArray,
		bones0: DoubleArray,
		ank0: DoubleArray,
		dAnkLX: DoubleArray,
		dAnkLZ: DoubleArray,
		dAnkRX: DoubleArray,
		dAnkRZ: DoubleArray,
		dSoleLY: DoubleArray,
		dSoleRY: DoubleArray,
		bRow: DoubleArray,
		rSl27: DoubleArray,
		d4: DoubleArray,
		w9: DoubleArray,
		w3: DoubleArray,
		tmp1: DoubleArray,
		tmp2: DoubleArray,
		tmpR: DoubleArray,
		tmpRr: DoubleArray,
		tmpB: DoubleArray,
		ankP: DoubleArray,
	) {
		val iCh = ctx.slotIdx[IMU_CHEST]
		val iWa = ctx.slotIdx[IMU_WAIST]
		val iHp = ctx.slotIdx[IMU_HIP]
		val iLTh = ctx.slotIdx[IMU_L_TH]
		val iLSh = ctx.slotIdx[IMU_L_SH]
		val iRTh = ctx.slotIdx[IMU_R_TH]
		val iRSh = ctx.slotIdx[IMU_R_SH]
		val w6t0 = if (ctx.w6tIdx >= 0) x[ctx.w6tIdx] else 0.68
		val rCh0 = rW0[iCh]
		val rHp0 = rW0[iHp]
		val rLTh0 = if (ctx.hasLegL) rW0[iLTh] else null
		val rLSh0 = if (ctx.hasLegL) rW0[iLSh] else null
		val rRTh0 = if (ctx.hasLegR) rW0[iRTh] else null
		val rRSh0 = if (ctx.hasLegR) rW0[iRSh] else null

		// Precompute exact analytical bone + y_floor basis from lumbar-only spine deltas
		computeLumbarOnlyDeltasRad(rHp0, rWa0, d4)
		val cNk = cos(d4[0])
		val sNk = sin(d4[0])
		val cCh = cos(d4[2])
		val sCh = sin(d4[2])
		val cWa = cos(d4[3])
		val sWa = sin(d4[3])
		val vChX = rCh0[1] * cCh + rCh0[2] * sCh
		val vChY = rCh0[4] * cCh + rCh0[5] * sCh
		val vChZ = rCh0[7] * cCh + rCh0[8] * sCh
		val vWaX = rWa0[1] * cWa + rWa0[2] * sWa
		val vWaY = rWa0[4] * cWa + rWa0[5] * sWa
		val vWaZ = rWa0[7] * cWa + rWa0[8] * sWa

		// Track d/d(ang_s) per slot for drift chain rule
		var hasDriftCol = false
		for (a in 0 until nc) {
			if (cols[a] >= ctx.driftStart) {
				hasDriftCol = true
				break
			}
		}
		val dAngLX = if (hasDriftCol) DoubleArray(ctx.kImu) else DoubleArray(0)
		val dAngLZ = if (hasDriftCol) DoubleArray(ctx.kImu) else DoubleArray(0)
		val dAngRX = if (hasDriftCol) DoubleArray(ctx.kImu) else DoubleArray(0)
		val dAngRZ = if (hasDriftCol) DoubleArray(ctx.kImu) else DoubleArray(0)
		val dAngLY = if (hasDriftCol) DoubleArray(ctx.kImu) else DoubleArray(0)
		val dAngRY = if (hasDriftCol) DoubleArray(ctx.kImu) else DoubleArray(0)
		val angComputed = if (hasDriftCol) BooleanArray(ctx.kImu) else BooleanArray(0)
		if (hasDriftCol) evalDriftBasisRow(ctx, tS, bRow)

		for (a in 0 until nc) {
			val j = cols[a]
			dAnkLX[a] = 0.0
			dAnkLZ[a] = 0.0
			dAnkRX[a] = 0.0
			dAnkRZ[a] = 0.0
			dSoleLY[a] = 0.0
			dSoleRY[a] = 0.0
			if (j == ctx.yFloorIdx) {
				dSoleLY[a] = -1.0
				dSoleRY[a] = -1.0
				continue
			}
			if (!ctx.lockCalBones && j >= ctx.bonesStart && j < ctx.bonesStart + ctx.nBones) {
				when (j - ctx.bonesStart) {
					0 -> { // l_head
						dAnkLX[a] = rHmd[2]
						dAnkLZ[a] = rHmd[8]
						dSoleLY[a] = rHmd[5]
						dAnkRX[a] = rHmd[2]
						dAnkRZ[a] = rHmd[8]
						dSoleRY[a] = rHmd[5]
					}

					1 -> { // l_neck
						val vx = -(rHmd[1] * cNk + rHmd[2] * sNk)
						val vy = -(rHmd[4] * cNk + rHmd[5] * sNk)
						val vz = -(rHmd[7] * cNk + rHmd[8] * sNk)
						dAnkLX[a] = vx
						dAnkLZ[a] = vz
						dSoleLY[a] = vy
						dAnkRX[a] = vx
						dAnkRZ[a] = vz
						dSoleRY[a] = vy
					}

					2 -> { // l_spine
						val vx = -(0.6154 * vChX + 0.3846 * vWaX)
						val vy = -(0.6154 * vChY + 0.3846 * vWaY)
						val vz = -(0.6154 * vChZ + 0.3846 * vWaZ)
						dAnkLX[a] = vx
						dAnkLZ[a] = vz
						dSoleLY[a] = vy
						dAnkRX[a] = vx
						dAnkRZ[a] = vz
						dSoleRY[a] = vy
					}

					3 -> { // d_spl
						val vx = -(vChX - vWaX)
						val vy = -(vChY - vWaY)
						val vz = -(vChZ - vWaZ)
						dAnkLX[a] = vx
						dAnkLZ[a] = vz
						dSoleLY[a] = vy
						dAnkRX[a] = vx
						dAnkRZ[a] = vz
						dSoleRY[a] = vy
					}

					4 -> { // l_hip
						dAnkLX[a] = -rHp0[1]
						dAnkLZ[a] = -rHp0[7]
						dSoleLY[a] = -rHp0[4]
						dAnkRX[a] = -rHp0[1]
						dAnkRZ[a] = -rHp0[7]
						dSoleRY[a] = -rHp0[4]
					}

					5 -> { // w_hip
						dAnkLX[a] = -0.5 * rHp0[0]
						dAnkLZ[a] = -0.5 * rHp0[6]
						dSoleLY[a] = -0.5 * rHp0[3]
						dAnkRX[a] = 0.5 * rHp0[0]
						dAnkRZ[a] = 0.5 * rHp0[6]
						dSoleRY[a] = 0.5 * rHp0[3]
					}

					6 -> { // l_th
						if (rLTh0 != null) {
							dAnkLX[a] = -rLTh0[1]
							dAnkLZ[a] = -rLTh0[7]
							dSoleLY[a] = -rLTh0[4]
						}
						if (rRTh0 != null) {
							dAnkRX[a] = -rRTh0[1]
							dAnkRZ[a] = -rRTh0[7]
							dSoleRY[a] = -rRTh0[4]
						}
					}

					7 -> { // l_ti
						if (rLSh0 != null) {
							dAnkLX[a] = -rLSh0[1]
							dAnkLZ[a] = -rLSh0[7]
							dSoleLY[a] = -rLSh0[4]
						}
						if (rRSh0 != null) {
							dAnkRX[a] = -rRSh0[1]
							dAnkRZ[a] = -rRSh0[7]
							dSoleRY[a] = -rRSh0[4]
						}
					}

					8 -> { // h_ank
						dSoleLY[a] = -1.0
						dSoleRY[a] = -1.0
					}

					9 -> { // foot_shift (R2 XZ only; R3_FLOOR uses ankle joint Y)
						if (rLSh0 != null) {
							dAnkLX[a] = -rLSh0[2]
							dAnkLZ[a] = -rLSh0[8]
							dSoleLY[a] = 0.0
						}
						if (rRSh0 != null) {
							dAnkRX[a] = -rRSh0[2]
							dAnkRZ[a] = -rRSh0[8]
							dSoleRY[a] = 0.0
						}
					}
				}
				continue
			}
			if (j == ctx.w6tIdx) {
				var h = EPS_FD * max(1.0, abs(w6t0))
				if (w6t0 + h > ctx.ub[j]) h = -h
				IkMath.slerpMat3(rHp0, 0, rCh0, 0, w6t0 + h, tmpR, 0, w9, w3)
				computeFrameAnkles(rHmd, pHmdX, pHmdY, pHmdZ, rCh0, tmpR, rHp0, rLTh0, rLSh0, rRTh0, rRSh0, bones0, rSl27, d4, ankP)
				val invH = 1.0 / h
				dAnkLX[a] = (ankP[0] - ank0[0]) * invH
				dAnkLZ[a] = (ankP[2] - ank0[2]) * invH
				dSoleLY[a] = (ankP[1] - ank0[1]) * invH
				dAnkRX[a] = (ankP[3] - ank0[3]) * invH
				dAnkRZ[a] = (ankP[5] - ank0[5]) * invH
				dSoleRY[a] = (ankP[4] - ank0[4]) * invH
				continue
			}
			if (j == ctx.psi0Idx) {
				var h = EPS_FD * max(1.0, abs(x[j]))
				if (x[j] + h > ctx.ub[j]) h = -h
				val psiP = x[j] + h
				for (i in 0 until ctx.kImu) {
					val phi = x[ctx.phiStart + i]
					val dy = x[ctx.dyStart + i]
					val dx = x[ctx.dxzStart + 2 * i]
					val dz = x[ctx.dxzStart + 2 * i + 1]
					IkMath.rotYMat3(psiP + dy - phi, tmp1, 0)
					so3ExpDxz(dx, dz, tmp2)
					IkMath.mat3Mul(tmp1, 0, tmp2, 0, tmpRr, 0)
					IkMath.mat3Mul(rt0[i], 0, tmpRr, 0, tmp1, 0)
					val ang = phi - evalDriftAtT(ctx, i, tS, x)
					rotYMulMat3(ang, tmp1, rWp[i])
				}
				val rWaP = if (iWa >= 0) {
					rWp[iWa]
				} else {
					waistWithoutTracker(rWp[iHp], rWp[iCh], tmpR, w9, w3)
					tmpR
				}
				computeFrameAnkles(
					rHmd, pHmdX, pHmdY, pHmdZ, rWp[iCh], rWaP, rWp[iHp],
					if (ctx.hasLegL) rWp[iLTh] else null, if (ctx.hasLegL) rWp[iLSh] else null,
					if (ctx.hasLegR) rWp[iRTh] else null, if (ctx.hasLegR) rWp[iRSh] else null,
					bones0, rSl27, d4, ankP,
				)
				val invH = 1.0 / h
				dAnkLX[a] = (ankP[0] - ank0[0]) * invH
				dAnkLZ[a] = (ankP[2] - ank0[2]) * invH
				dSoleLY[a] = (ankP[1] - ank0[1]) * invH
				dAnkRX[a] = (ankP[3] - ank0[3]) * invH
				dAnkRZ[a] = (ankP[5] - ank0[5]) * invH
				dSoleRY[a] = (ankP[4] - ank0[4]) * invH
				continue
			}
			if (j >= ctx.driftStart && j < ctx.driftEnd) {
				val rel = j - ctx.driftStart
				val iSlot = rel / ctx.nFreeK
				val cK = rel % ctx.nFreeK
				if (!angComputed[iSlot]) {
					// Perturb ang_s = phi_s - dpsi_s cleanly by rotating rW0[iSlot] on left by Ry(+h)
					val h = EPS_FD
					rotYMulMat3(h, rW0[iSlot], tmpR)
					evalSingleSlotPerturbedAnkles(
						ctx, iSlot, tmpR, w6t0, rHmd, pHmdX, pHmdY, pHmdZ, rCh0, rWa0, rHp0,
						rLTh0, rLSh0, rRTh0, rRSh0, bones0, rSl27, d4, w9, w3, tmpB, ankP,
					)
					val invH = 1.0 / h
					dAngLX[iSlot] = (ankP[0] - ank0[0]) * invH
					dAngLZ[iSlot] = (ankP[2] - ank0[2]) * invH
					dAngLY[iSlot] = (ankP[1] - ank0[1]) * invH
					dAngRX[iSlot] = (ankP[3] - ank0[3]) * invH
					dAngRZ[iSlot] = (ankP[5] - ank0[5]) * invH
					dAngRY[iSlot] = (ankP[4] - ank0[4]) * invH
					angComputed[iSlot] = true
				}
				val bc = -bRow[cK]
				dAnkLX[a] = dAngLX[iSlot] * bc
				dAnkLZ[a] = dAngLZ[iSlot] * bc
				dSoleLY[a] = dAngLY[iSlot] * bc
				dAnkRX[a] = dAngRX[iSlot] * bc
				dAnkRZ[a] = dAngRZ[iSlot] * bc
				dSoleRY[a] = dAngRY[iSlot] * bc
				continue
			}
			// Single-slot rotation param: phi, dy, dx, or dz
			val iSlot: Int
			var phi = 0.0
			var dy = 0.0
			var dx = 0.0
			var dz = 0.0
			var h = EPS_FD * max(1.0, abs(x[j]))
			if (x[j] + h > ctx.ub[j]) h = -h
			if (j in ctx.phiStart until ctx.dyStart) {
				iSlot = j - ctx.phiStart
				phi = x[ctx.phiStart + iSlot] + h
				dy = x[ctx.dyStart + iSlot]
				dx = x[ctx.dxzStart + 2 * iSlot]
				dz = x[ctx.dxzStart + 2 * iSlot + 1]
			} else if (j in ctx.dyStart until ctx.dxzStart) {
				iSlot = j - ctx.dyStart
				phi = x[ctx.phiStart + iSlot]
				dy = x[ctx.dyStart + iSlot] + h
				dx = x[ctx.dxzStart + 2 * iSlot]
				dz = x[ctx.dxzStart + 2 * iSlot + 1]
			} else {
				val rel = j - ctx.dxzStart
				iSlot = rel / 2
				phi = x[ctx.phiStart + iSlot]
				dy = x[ctx.dyStart + iSlot]
				dx = x[ctx.dxzStart + 2 * iSlot] + if ((rel and 1) == 0) h else 0.0
				dz = x[ctx.dxzStart + 2 * iSlot + 1] + if ((rel and 1) == 1) h else 0.0
			}
			IkMath.rotYMat3(x[ctx.psi0Idx] + dy - phi, tmp1, 0)
			so3ExpDxz(dx, dz, tmp2)
			IkMath.mat3Mul(tmp1, 0, tmp2, 0, tmpRr, 0)
			IkMath.mat3Mul(rt0[iSlot], 0, tmpRr, 0, tmp1, 0)
			val angP = phi - evalDriftAtT(ctx, iSlot, tS, x)
			rotYMulMat3(angP, tmp1, tmpR)
			evalSingleSlotPerturbedAnkles(
				ctx, iSlot, tmpR, w6t0, rHmd, pHmdX, pHmdY, pHmdZ, rCh0, rWa0, rHp0,
				rLTh0, rLSh0, rRTh0, rRSh0, bones0, rSl27, d4, w9, w3, tmpB, ankP,
			)
			val invH = 1.0 / h
			dAnkLX[a] = (ankP[0] - ank0[0]) * invH
			dAnkLZ[a] = (ankP[2] - ank0[2]) * invH
			dSoleLY[a] = (ankP[1] - ank0[1]) * invH
			dAnkRX[a] = (ankP[3] - ank0[3]) * invH
			dAnkRZ[a] = (ankP[5] - ank0[5]) * invH
			dSoleRY[a] = (ankP[4] - ank0[4]) * invH
		}
	}

	private fun evalSingleSlotPerturbedAnkles(
		ctx: BodyCtx,
		iSlot: Int,
		rPert: DoubleArray,
		w6t: Double,
		rHmd: DoubleArray,
		pHmdX: Double,
		pHmdY: Double,
		pHmdZ: Double,
		rCh0: DoubleArray,
		rWa0: DoubleArray,
		rHp0: DoubleArray,
		rLTh0: DoubleArray?,
		rLSh0: DoubleArray?,
		rRTh0: DoubleArray?,
		rRSh0: DoubleArray?,
		bones: DoubleArray,
		rSl27: DoubleArray,
		d4: DoubleArray,
		w9: DoubleArray,
		w3: DoubleArray,
		tmpWa9: DoubleArray,
		outAnk6: DoubleArray,
	) {
		val imu = ctx.activeImus[iSlot]
		val rCh = if (imu == IMU_CHEST) rPert else rCh0
		val rHp = if (imu == IMU_HIP) rPert else rHp0
		val rWa = when {
			imu == IMU_WAIST -> rPert

			!ctx.hasWaist && (imu == IMU_CHEST || imu == IMU_HIP) -> {
				waistWithoutTracker(rHp, rCh, tmpWa9, w9, w3)
				tmpWa9
			}

			else -> rWa0
		}
		computeFrameAnkles(
			rHmd, pHmdX, pHmdY, pHmdZ, rCh, rWa, rHp,
			if (imu == IMU_L_TH) rPert else rLTh0,
			if (imu == IMU_L_SH) rPert else rLSh0,
			if (imu == IMU_R_TH) rPert else rRTh0,
			if (imu == IMU_R_SH) rPert else rRSh0,
			bones, rSl27, d4, outAnk6,
		)
	}

	private fun evalAndAccumLowerR2R3(
		ctx: BodyCtx,
		x: DoubleArray,
		loss: Int,
		fScale: Double,
		invGR2L: Double,
		invGR2R: Double,
		invGR3L: Double,
		invGR3R: Double,
		accumHg: Boolean,
		hGlobal: DoubleArray,
		gGlobal: DoubleArray,
		statsOut: DoubleArray?,
		chOut: MutableMap<String, CalibV34ChannelResidual>?,
		footSlideAcc: DoubleArray? = null,
		r3RollScaleL: DoubleArray = ctx.r3RollScaleL,
	): Double {
		val scR2L = ctx.scales.r2LegL
		val scR2R = ctx.scales.r2LegR
		val scR3L = ctx.scales.r3FloorL
		val scR3R = ctx.scales.r3FloorR
		if ((scR2L == 0.0 && scR2R == 0.0 && scR3L == 0.0 && scR3R == 0.0) ||
			ctx.mL <= 0 ||
			!ctx.hasChest ||
			!ctx.hasHip ||
			(!ctx.hasLegL && !ctx.hasLegR)
		) {
			return 0.0
		}
		val head = ctx.precond.sensors[S_HEAD] ?: return 0.0
		val mL = ctx.mL
		val bones = DoubleArray(10)
		unpackBones(ctx, x, bones)
		val hAnk = bones[8]
		val yFloor = x[ctx.yFloorIdx]
		val w6t = if (ctx.w6tIdx >= 0) x[ctx.w6tIdx] else 0.68
		val rr0 = Array(ctx.kImu) { DoubleArray(9) }
		computeRRightAll(ctx, x, rr0)

		val cols = if (accumHg) collectLowerActiveCols(ctx) else IntArray(0)
		val nc = cols.size
		val swEpL = DoubleArray(ctx.nEpL)
		val cEpL = DoubleArray(ctx.nEpL * 2)
		val swEpR = DoubleArray(ctx.nEpR)
		val cEpR = DoubleArray(ctx.nEpR * 2)
		val dcEpL = if (accumHg && ctx.hasLegL && scR2L != 0.0) DoubleArray(nc * ctx.nEpL * 2) else DoubleArray(0)
		val dcEpR = if (accumHg && ctx.hasLegR && scR2R != 0.0) DoubleArray(nc * ctx.nEpR * 2) else DoubleArray(0)

		val rt0 = Array(ctx.kImu) { DoubleArray(9) }
		val rW0 = Array(ctx.kImu) { DoubleArray(9) }
		val rWp = if (accumHg) Array(ctx.kImu) { DoubleArray(9) } else emptyArray()
		val rHmd = DoubleArray(9)
		val rWa0 = DoubleArray(9)
		val rSl27 = DoubleArray(27)
		val d4 = DoubleArray(4)
		val w9 = DoubleArray(9)
		val w3 = DoubleArray(3)
		val tmp1 = DoubleArray(9)
		val tmp2 = DoubleArray(9)
		val tmpR = DoubleArray(9)
		val tmpRr = DoubleArray(9)
		val tmpWa = DoubleArray(9)
		val ank0 = DoubleArray(6)
		val ankP = DoubleArray(6)
		val dAnkLX = DoubleArray(nc)
		val dAnkLZ = DoubleArray(nc)
		val dAnkRX = DoubleArray(nc)
		val dAnkRZ = DoubleArray(nc)
		val dSoleLY = DoubleArray(nc)
		val dSoleRY = DoubleArray(nc)
		val bRow = DoubleArray(max(1, ctx.nFreeK))

		val iCh = ctx.slotIdx[IMU_CHEST]
		val iWa = ctx.slotIdx[IMU_WAIST]
		val iHp = ctx.slotIdx[IMU_HIP]
		val iLTh = ctx.slotIdx[IMU_L_TH]
		val iLSh = ctx.slotIdx[IMU_L_SH]
		val iRTh = ctx.slotIdx[IMU_R_TH]
		val iRSh = ctx.slotIdx[IMU_R_SH]

		// Pass 1: episode weighted means c_ep (and dc_ep if accumHg) for R2_LEG_L/R
		val needR2Pass1 = (ctx.hasLegL && scR2L != 0.0 && ctx.nEpL > 0) || (ctx.hasLegR && scR2R != 0.0 && ctx.nEpR > 0)
		if (needR2Pass1) {
			for (k in 0 until mL) {
				val epL = if (ctx.hasLegL) ctx.epL[k] else -1
				val epR = if (ctx.hasLegR) ctx.epR[k] else -1
				val okL = epL >= 0 && ctx.legLMask[k] && scR2L != 0.0
				val okR = epR >= 0 && ctx.legRMask[k] && scR2R != 0.0
				if (!okL && !okR) continue
				val g = ctx.idxL[k]
				val t = g * ctx.dtS
				val rHL = ctx.rHmdL
				if (rHL != null) {
					for (c in 0 until 9) rHmd[c] = rHL[c][k].toDouble()
				} else {
					quatAtToMat3(head, g, rHmd)
				}
				computeFrameSlotWorldRots(ctx, g, t, x, rr0, tmp1, rt0, rW0)
				if (iWa >= 0) {
					System.arraycopy(rW0[iWa], 0, rWa0, 0, 9)
				} else {
					waistWithoutTracker(rW0[iHp], rW0[iCh], rWa0, w9, w3)
				}
				val pLX = ctx.pHmdLX
				val pLY = ctx.pHmdLY
				val pLZ = ctx.pHmdLZ
				val hx = if (pLX != null) pLX[k].toDouble() else head.vx[g].toDouble()
				val hy = if (pLY != null) pLY[k].toDouble() else head.vy[g].toDouble()
				val hz = if (pLZ != null) pLZ[k].toDouble() else head.vz[g].toDouble()
				computeFrameAnkles(
					rHmd, hx, hy, hz, rW0[iCh], rWa0, rW0[iHp],
					if (ctx.hasLegL) rW0[iLTh] else null, if (ctx.hasLegL) rW0[iLSh] else null,
					if (ctx.hasLegR) rW0[iRTh] else null, if (ctx.hasLegR) rW0[iRSh] else null,
					bones, rSl27, d4, ank0,
				)
				val invSig2 = 1.0 / max(ctx.sigmaR2L[k] * ctx.sigmaR2L[k], 1e-12)
				val wEpL = if (okL) ctx.wLBal[k] * ctx.plantedLAt(k) * invSig2 else 0.0
				val wEpR = if (okR) ctx.wLBal[k] * ctx.plantedRAt(k) * invSig2 else 0.0
				if (okL) {
					swEpL[epL] += wEpL
					cEpL[epL * 2] += wEpL * ank0[0]
					cEpL[epL * 2 + 1] += wEpL * ank0[2]
				}
				if (okR) {
					swEpR[epR] += wEpR
					cEpR[epR * 2] += wEpR * ank0[3]
					cEpR[epR * 2 + 1] += wEpR * ank0[5]
				}
				if (accumHg && nc > 0) {
					computeFrameAnkleDerivs(
						ctx, x, cols, nc, t, rHmd, hx, hy, hz, rt0, rW0, rWp, rWa0, bones, ank0,
						dAnkLX, dAnkLZ, dAnkRX, dAnkRZ, dSoleLY, dSoleRY, bRow, rSl27, d4, w9, w3,
						tmp1, tmp2, tmpR, tmpRr, tmpWa, ankP,
					)
					if (okL) {
						for (a in 0 until nc) {
							val off = (a * ctx.nEpL + epL) * 2
							dcEpL[off] += wEpL * dAnkLX[a]
							dcEpL[off + 1] += wEpL * dAnkLZ[a]
						}
					}
					if (okR) {
						for (a in 0 until nc) {
							val off = (a * ctx.nEpR + epR) * 2
							dcEpR[off] += wEpR * dAnkRX[a]
							dcEpR[off + 1] += wEpR * dAnkRZ[a]
						}
					}
				}
			}
			for (e in 0 until ctx.nEpL) {
				if (swEpL[e] > 1e-12) {
					val inv = 1.0 / swEpL[e]
					cEpL[e * 2] *= inv
					cEpL[e * 2 + 1] *= inv
					if (dcEpL.isNotEmpty()) {
						for (a in 0 until nc) {
							val off = (a * ctx.nEpL + e) * 2
							dcEpL[off] *= inv
							dcEpL[off + 1] *= inv
						}
					}
				}
			}
			for (e in 0 until ctx.nEpR) {
				if (swEpR[e] > 1e-12) {
					val inv = 1.0 / swEpR[e]
					cEpR[e * 2] *= inv
					cEpR[e * 2 + 1] *= inv
					if (dcEpR.isNotEmpty()) {
						for (a in 0 until nc) {
							val off = (a * ctx.nEpR + e) * 2
							dcEpR[off] *= inv
							dcEpR[off + 1] *= inv
						}
					}
				}
			}
		}

		// Pass 2: residuals, cost, R3 orthogonal common/diff, and streaming H/g accumulation
		val hLoc = if (accumHg) DoubleArray(nc * nc) else DoubleArray(0)
		val gLoc = if (accumHg) DoubleArray(nc) else DoubleArray(0)
		val jRow = if (accumHg) DoubleArray(nc) else DoubleArray(0)
		val jRow2 = if (accumHg) DoubleArray(nc) else DoubleArray(0)
		val lw = DoubleArray(2)
		val c2 = 6.25

		val chR2L = if (chOut != null && ctx.hasLegL && scR2L != 0.0) FloatArray(mL * 2) else null
		val chR2LW = if (chR2L != null) FloatArray(mL) else null
		val chR2R = if (chOut != null && ctx.hasLegR && scR2R != 0.0) FloatArray(mL * 2) else null
		val chR2RW = if (chR2R != null) FloatArray(mL) else null
		val chR3L = if (chOut != null && ctx.hasLegL && scR3L != 0.0) FloatArray(mL) else null
		val chR3LW = if (chR3L != null) FloatArray(mL) else null
		val chR3R = if (chOut != null && ctx.hasLegR && scR3R != 0.0) FloatArray(mL) else null
		val chR3RW = if (chR3R != null) FloatArray(mL) else null

		var cost = 0.0
		for (k in 0 until mL) {
			val g = ctx.idxL[k]
			val t = g * ctx.dtS
			val rHL = ctx.rHmdL
			if (rHL != null) {
				for (c in 0 until 9) rHmd[c] = rHL[c][k].toDouble()
			} else {
				quatAtToMat3(head, g, rHmd)
			}
			computeFrameSlotWorldRots(ctx, g, t, x, rr0, tmp1, rt0, rW0)
			if (iWa >= 0) {
				System.arraycopy(rW0[iWa], 0, rWa0, 0, 9)
			} else {
				waistWithoutTracker(rW0[iHp], rW0[iCh], rWa0, w9, w3)
			}
			val pLX = ctx.pHmdLX
			val pLY = ctx.pHmdLY
			val pLZ = ctx.pHmdLZ
			val hx = if (pLX != null) pLX[k].toDouble() else head.vx[g].toDouble()
			val hy = if (pLY != null) pLY[k].toDouble() else head.vy[g].toDouble()
			val hz = if (pLZ != null) pLZ[k].toDouble() else head.vz[g].toDouble()
			computeFrameAnkles(
				rHmd, hx, hy, hz, rW0[iCh], rWa0, rW0[iHp],
				if (ctx.hasLegL) rW0[iLTh] else null, if (ctx.hasLegL) rW0[iLSh] else null,
				if (ctx.hasLegR) rW0[iRTh] else null, if (ctx.hasLegR) rW0[iRSh] else null,
				bones, rSl27, d4, ank0,
			)
			if (accumHg && nc > 0) {
				computeFrameAnkleDerivs(
					ctx, x, cols, nc, t, rHmd, hx, hy, hz, rt0, rW0, rWp, rWa0, bones, ank0,
					dAnkLX, dAnkLZ, dAnkRX, dAnkRZ, dSoleLY, dSoleRY, bRow, rSl27, d4, w9, w3,
					tmp1, tmp2, tmpR, tmpRr, tmpWa, ankP,
				)
			}

			val invSigR2 = 1.0 / ctx.sigmaR2L[k]
			val sqrtWLk = ctx.sqrtWLAt(k)
			val plLk = ctx.plantedLAt(k)
			val plRk = ctx.plantedRAt(k)
			// R2_LEG_L
			if (ctx.hasLegL && scR2L != 0.0) {
				val epL = ctx.epL[k]
				if (epL >= 0 && ctx.legLMask[k]) {
					val rwX = (ank0[0] - cEpL[epL * 2]) * invSigR2
					val rwZ = (ank0[2] - cEpL[epL * 2 + 1]) * invSigR2
					val wR2 = sqrtWLk * sqrt(plLk) * scR2L
					val rX = rwX * wR2
					val rZ = rwZ * wR2
					if (chR2L != null && chR2LW != null) {
						chR2L[k * 2] = rwX.toFloat()
						chR2L[k * 2 + 1] = rwZ.toFloat()
						chR2LW[k] = (wR2 * wR2).toFloat()
					}
					if (footSlideAcc != null) {
						val wF = (wR2 * wR2).toFloat().toDouble()
						if (wF > 0.0 && wF.isFinite()) {
							val sig = ctx.sigmaR2L[k]
							val dx = rwX.toFloat().toDouble() * sig
							val dz = rwZ.toFloat().toDouble() * sig
							footSlideAcc[0] += wF
							footSlideAcc[1] += wF * (dx * dx + dz * dz)
						}
					}
					if (statsOut != null) {
						statsOut[0] += 0.5 * c2 * (ln(1.0 + rX * rX / c2) + ln(1.0 + rZ * rZ / c2))
						statsOut[1] += (wR2 * wR2) * 2.0
						statsOut[2] += rX * rX + rZ * rZ
					}
					val jMul = wR2 * invSigR2
					scalarLossWeightAndCost(rX, loss, fScale, lw)
					cost += lw[1]
					val wX = lw[0] * invGR2L
					scalarLossWeightAndCost(rZ, loss, fScale, lw)
					cost += lw[1]
					val wZ = lw[0] * invGR2L
					if (accumHg && nc > 0) {
						for (a in 0 until nc) {
							val off = (a * ctx.nEpL + epL) * 2
							jRow[a] = (dAnkLX[a] - dcEpL[off]) * jMul
							jRow2[a] = (dAnkLZ[a] - dcEpL[off + 1]) * jMul
						}
						rank2Accum(nc, jRow, wX, rX, jRow2, wZ, rZ, hLoc, gLoc)
					}
				}
			}
			// R2_LEG_R
			if (ctx.hasLegR && scR2R != 0.0) {
				val epR = ctx.epR[k]
				if (epR >= 0 && ctx.legRMask[k]) {
					val rwX = (ank0[3] - cEpR[epR * 2]) * invSigR2
					val rwZ = (ank0[5] - cEpR[epR * 2 + 1]) * invSigR2
					val wR2 = sqrtWLk * sqrt(plRk) * scR2R
					val rX = rwX * wR2
					val rZ = rwZ * wR2
					if (chR2R != null && chR2RW != null) {
						chR2R[k * 2] = rwX.toFloat()
						chR2R[k * 2 + 1] = rwZ.toFloat()
						chR2RW[k] = (wR2 * wR2).toFloat()
					}
					if (footSlideAcc != null) {
						val wF = (wR2 * wR2).toFloat().toDouble()
						if (wF > 0.0 && wF.isFinite()) {
							val sig = ctx.sigmaR2L[k]
							val dx = rwX.toFloat().toDouble() * sig
							val dz = rwZ.toFloat().toDouble() * sig
							footSlideAcc[2] += wF
							footSlideAcc[3] += wF * (dx * dx + dz * dz)
						}
					}
					if (statsOut != null) {
						statsOut[0] += 0.5 * c2 * (ln(1.0 + rX * rX / c2) + ln(1.0 + rZ * rZ / c2))
						statsOut[1] += (wR2 * wR2) * 2.0
						statsOut[2] += rX * rX + rZ * rZ
					}
					val jMul = wR2 * invSigR2
					scalarLossWeightAndCost(rX, loss, fScale, lw)
					cost += lw[1]
					val wX = lw[0] * invGR2R
					scalarLossWeightAndCost(rZ, loss, fScale, lw)
					cost += lw[1]
					val wZ = lw[0] * invGR2R
					if (accumHg && nc > 0) {
						for (a in 0 until nc) {
							val off = (a * ctx.nEpR + epR) * 2
							jRow[a] = (dAnkRX[a] - dcEpR[off]) * jMul
							jRow2[a] = (dAnkRZ[a] - dcEpR[off + 1]) * jMul
						}
						rank2Accum(nc, jRow, wX, rX, jRow2, wZ, rZ, hLoc, gLoc)
					}
				}
			}

			// R3_FLOOR_L and R3_FLOOR_R (exact orthogonal common/diff with fix_r3_partial_ds=true)
			if (scR3L != 0.0 || scR3R != 0.0) {
				val plL = if (ctx.hasLegL && ctx.legLMask[k]) plLk else 0.0
				val plR = if (ctx.hasLegR && ctx.legRMask[k]) plRk else 0.0
				val plSum = plL + plR
				if (plSum > 1e-12) {
					val eL = if (ctx.hasLegL) (ank0[1] - hAnk - yFloor) else 0.0
					val eR = if (ctx.hasLegR) (ank0[4] - hAnk - yFloor) else 0.0
					val pl2Sum = plL * plL + plR * plR
					val effSum = pl2Sum / plSum
					val scale = sqrtWLk * sqrt(effSum) * r3RollScaleL[k]
					val invNorm = if (pl2Sum > 1e-24) 1.0 / sqrt(pl2Sum) else 0.0
					val uL = plL * invNorm
					val uR = plR * invNorm
					val w3L = sqrtWLk * sqrt((plL * plL) / plSum) * r3RollScaleL[k] * (if (ctx.legLMask[k]) 1.0 else 0.0)
					val w3R = sqrtWLk * sqrt((plR * plR) / plSum) * r3RollScaleL[k] * (if (ctx.legRMask[k]) 1.0 else 0.0)
					val useOrth = ctx.hasLegL && ctx.hasLegR && (ctx.sigmaR3ComL[k] != ctx.sigmaR3DiffL[k])
					val invC = 1.0 / ctx.sigmaR3ComL[k]
					val invD = if (useOrth) 1.0 / ctx.sigmaR3DiffL[k] else 1.0 / ctx.sigmaR3L[k]
					val delta = if (useOrth) (invC - invD) else 0.0

					val zL = uL * eL
					val zR = uR * eR
					val dot = uL * zL + uR * zR
					val r3L = if (ctx.hasLegL && scR3L != 0.0) {
						(if (useOrth) (invD * zL + delta * dot * uL) * scale else (eL / ctx.sigmaR3L[k]) * w3L) * scR3L
					} else {
						0.0
					}
					val r3R = if (ctx.hasLegR && scR3R != 0.0) {
						(if (useOrth) (invD * zR + delta * dot * uR) * scale else (eR / ctx.sigmaR3L[k]) * w3R) * scR3R
					} else {
						0.0
					}
					if (chR3L != null && chR3LW != null) {
						val rawL = if (useOrth) invD * eL + delta * dot else eL / ctx.sigmaR3L[k]
						chR3L[k] = if (ctx.legLMask[k]) rawL.toFloat() else 0f
						chR3LW[k] = (w3L * scR3L * w3L * scR3L).toFloat()
					}
					if (chR3R != null && chR3RW != null) {
						val rawR = if (useOrth) invD * eR + delta * dot else eR / ctx.sigmaR3L[k]
						chR3R[k] = if (ctx.legRMask[k]) rawR.toFloat() else 0f
						chR3RW[k] = (w3R * scR3R * w3R * scR3R).toFloat()
					}
					if (statsOut != null) {
						if (ctx.hasLegL && scR3L != 0.0) {
							statsOut[0] += 0.5 * c2 * ln(1.0 + r3L * r3L / c2)
							statsOut[1] += (w3L * scR3L) * (w3L * scR3L)
							statsOut[2] += r3L * r3L
						}
						if (ctx.hasLegR && scR3R != 0.0) {
							statsOut[0] += 0.5 * c2 * ln(1.0 + r3R * r3R / c2)
							statsOut[1] += (w3R * scR3R) * (w3R * scR3R)
							statsOut[2] += r3R * r3R
						}
					}
					var wFL = 0.0
					var wFR = 0.0
					if (ctx.hasLegL && scR3L != 0.0) {
						scalarLossWeightAndCost(r3L, loss, fScale, lw)
						cost += lw[1]
						wFL = lw[0] * invGR3L
					}
					if (ctx.hasLegR && scR3R != 0.0) {
						scalarLossWeightAndCost(r3R, loss, fScale, lw)
						cost += lw[1]
						wFR = lw[0] * invGR3R
					}
					if (accumHg && nc > 0) {
						if (useOrth) {
							val sL = scale * scR3L
							val sR = scale * scR3R
							for (a in 0 until nc) {
								val dzL = uL * dSoleLY[a]
								val dzR = uR * dSoleRY[a]
								val dd = uL * dzL + uR * dzR
								jRow[a] = if (ctx.hasLegL && scR3L != 0.0) (invD * dzL + delta * dd * uL) * sL else 0.0
								jRow2[a] = if (ctx.hasLegR && scR3R != 0.0) (invD * dzR + delta * dd * uR) * sR else 0.0
							}
						} else {
							val invS3 = 1.0 / ctx.sigmaR3L[k]
							val mL3 = w3L * scR3L * invS3
							val mR3 = w3R * scR3R * invS3
							for (a in 0 until nc) {
								jRow[a] = if (ctx.hasLegL && scR3L != 0.0) dSoleLY[a] * mL3 else 0.0
								jRow2[a] = if (ctx.hasLegR && scR3R != 0.0) dSoleRY[a] * mR3 else 0.0
							}
						}
						rank2Accum(nc, jRow, wFL, r3L, jRow2, wFR, r3R, hLoc, gLoc)
					}
				}
			}
		}
		if (accumHg && nc > 0) {
			addLocalHgToGlobal(cols, nc, hLoc, gLoc, hGlobal, gGlobal, ctx.nParams)
		}
		if (chOut != null) {
			var r2Sig: FloatArray? = null
			if ((chR2L != null && chR2LW != null) || (chR2R != null && chR2RW != null)) {
				val sigArr = FloatArray(mL)
				for (k in 0 until mL) sigArr[k] = ctx.sigmaR2L[k].toFloat()
				r2Sig = sigArr
			}
			if (chR2L != null && chR2LW != null) chOut["R2_LEG_L"] = CalibV34ChannelResidual("R2_LEG_L", mL, 2, ctx.idxL, chR2L, chR2LW, sigma = r2Sig)
			if (chR2R != null && chR2RW != null) chOut["R2_LEG_R"] = CalibV34ChannelResidual("R2_LEG_R", mL, 2, ctx.idxL, chR2R, chR2RW, sigma = r2Sig)
			if (chR3L != null && chR3LW != null) chOut["R3_FLOOR_L"] = CalibV34ChannelResidual("R3_FLOOR_L", mL, 1, ctx.idxL, chR3L, chR3LW)
			if (chR3R != null && chR3RW != null) chOut["R3_FLOOR_R"] = CalibV34ChannelResidual("R3_FLOOR_R", mL, 1, ctx.idxL, chR3R, chR3RW)
		}
		return cost
	}

	private fun rank2Accum(
		nc: Int,
		jA: DoubleArray,
		wA: Double,
		rA: Double,
		jB: DoubleArray,
		wB: Double,
		rB: Double,
		hLoc: DoubleArray,
		gLoc: DoubleArray,
	) {
		for (a in 0 until nc) {
			val waJa = wA * jA[a]
			val wbJb = wB * jB[a]
			if (waJa == 0.0 && wbJb == 0.0) continue
			gLoc[a] += waJa * rA + wbJb * rB
			val row = a * nc
			for (b in a until nc) {
				hLoc[row + b] += waJa * jA[b] + wbJb * jB[b]
			}
		}
	}

	// -----------------------------------------------------------------------
	// Streaming Block 3: Torso Priors (PT_twist, PT_sag, PT_whinge, PT_copl, PT_qlean)
	// -----------------------------------------------------------------------

	private fun collectTorsoActiveCols(ctx: BodyCtx): IntArray {
		val cols = ArrayList<Int>(20)
		if ((ctx.ub[ctx.psi0Idx] - ctx.lb[ctx.psi0Idx]) > 1e-12) cols.add(ctx.psi0Idx)
		for (s in TORSO_IMU_ORDER) {
			val i = ctx.slotIdx[s]
			if (i < 0) continue
			val p = ctx.phiStart + i
			val d = ctx.dyStart + i
			val x1 = ctx.dxzStart + 2 * i
			val x2 = x1 + 1
			if ((ctx.ub[p] - ctx.lb[p]) > 1e-12) cols.add(p)
			if ((ctx.ub[d] - ctx.lb[d]) > 1e-12) cols.add(d)
			if ((ctx.ub[x1] - ctx.lb[x1]) > 1e-12) cols.add(x1)
			if ((ctx.ub[x2] - ctx.lb[x2]) > 1e-12) cols.add(x2)
			if (ctx.nFreeK > 0) {
				val base = ctx.driftStart + i * ctx.nFreeK
				for (c in 0 until ctx.nFreeK) {
					if ((ctx.ub[base + c] - ctx.lb[base + c]) > 1e-12) cols.add(base + c)
				}
			}
		}
		return IntArray(cols.size) { cols[it] }
	}

	private fun evalTorsoFrameLocal(
		ctx: BodyCtx,
		k: Int,
		rCh: DoubleArray,
		rWa: DoubleArray?,
		rHp: DoubleArray,
		angCh: Double,
		angWa: Double,
		angHp: Double,
		sinCh0: Double,
		sinWa0: Double,
		sinHp0: Double,
		outRes: DoubleArray,
	): Int {
		var p = 0
		val sw = ctx.sqrtWLAt(k)
		val scTw = ctx.scales.ptTwist
		if (scTw != 0.0 && (ctx.hasLegL || ctx.hasLegR)) {
			val twSc = (1.0 / 0.48) * ctx.twistNormInv * scTw * sw
			if (rWa != null) {
				outRes[p++] = twistAngle(rCh, rWa) * twSc
				outRes[p++] = twistAngle(rWa, rHp) * twSc
			} else {
				outRes[p++] = twistAngle(rCh, rHp) * twSc
			}
		}
		val scSag = ctx.scales.ptSag
		if (scSag != 0.0) {
			val gSag = ((sinCh0 - 0.18) / 0.18).coerceIn(0.0, 1.0) * ctx.nonSeatedCleanAt(k) * ctx.chestSagGuardL[k]
			outRes[p++] = rCh[3] * (sw * gSag * (1.0 / 0.065) * ctx.sagNormInv * scSag)
		}
		val scWh = if (ctx.scales.useBlockScales) ctx.scales.ptWhinge else 0.0
		if (scWh != 0.0) {
			val symBe = smoothstep((ctx.bendExcAt(k) - 0.20) / 0.15) * smoothstep((ctx.chestSagGuardL[k] - 0.45) / 0.15)
			outRes[p++] = evalWhingeOne(ctx, IMU_CHEST, k, rCh, angCh, symBe, sw, scWh)
			if (rWa != null) outRes[p++] = evalWhingeOne(ctx, IMU_WAIST, k, rWa, angWa, symBe, sw, scWh)
			outRes[p++] = evalWhingeOne(ctx, IMU_HIP, k, rHp, angHp, symBe, sw, scWh)
		}
		val scQl = if (ctx.scales.useBlockScales) ctx.scales.ptQlean else 0.0
		if (scQl != 0.0) {
			val symBe = smoothstep((ctx.bendExcAt(k) - 0.20) / 0.15) * smoothstep((ctx.chestSagGuardL[k] - 0.45) / 0.15)
			if (ctx.qleanPlanGate[IMU_CHEST] > 1e-6) {
				val gq = symBe * smoothstep((sinCh0 - 0.16) / 0.14) * ctx.qleanPlanGate[IMU_CHEST]
				outRes[p++] = rCh[3] * (sw * gq * (1.0 / 0.065) * ctx.qleanNormInv[IMU_CHEST] * scQl)
			}
			if (rWa != null && ctx.qleanPlanGate[IMU_WAIST] > 1e-6) {
				val gq = symBe * smoothstep((sinWa0 - 0.16) / 0.14) * ctx.qleanPlanGate[IMU_WAIST]
				outRes[p++] = rWa[3] * (sw * gq * (1.0 / 0.065) * ctx.qleanNormInv[IMU_WAIST] * scQl)
			}
			if (ctx.qleanPlanGate[IMU_HIP] > 1e-6) {
				val gq = symBe * smoothstep((sinHp0 - 0.16) / 0.14) * ctx.qleanPlanGate[IMU_HIP]
				outRes[p++] = rHp[3] * (sw * gq * (1.0 / 0.065) * ctx.qleanNormInv[IMU_HIP] * scQl)
			}
		}
		return p
	}

	private fun twistAngle(ra: DoubleArray, rb: DoubleArray): Double {
		val s = ra[0] * rb[2] + ra[3] * rb[5] + ra[6] * rb[8]
		val c = ra[0] * rb[0] + ra[3] * rb[3] + ra[6] * rb[6]
		return if (s * s + c * c > 1e-12) atan2(s, c) else 0.0
	}

	private fun evalWhingeOne(
		ctx: BodyCtx,
		imu: Int,
		k: Int,
		rW: DoubleArray,
		ang: Double,
		symBe: Double,
		sw: Double,
		scWh: Double,
	): Double {
		val ox = ctx.torsoOmegaX[imu] ?: return 0.0
		val oy = ctx.torsoOmegaY[imu] ?: return 0.0
		val oz = ctx.torsoOmegaZ[imu] ?: return 0.0
		val wx0 = ox[k].toDouble()
		val wy0 = oy[k].toDouble()
		val wz0 = oz[k].toDouble()
		val c = cos(ang)
		val s = sin(ang)
		val wwx = c * wx0 + s * wz0
		val wwy = wy0
		val wwz = -s * wx0 + c * wz0
		val wbX = rW[0] * wwx + rW[3] * wwy + rW[6] * wwz
		val wbZ = rW[2] * wwx + rW[5] * wwy + rW[8] * wwz
		val wXz = hypot(wbX, wbZ)
		val wWy = abs(wwy)
		val wXzW = hypot(wwx, wwz)
		val gPureWy = 1.0 - smoothstep((wWy - 10.0 * DEG_TO_RAD) / (10.0 * DEG_TO_RAD))
		val gPureDir = smoothstep((wXzW / max(hypot(wXzW, wWy), 1e-6) - 0.85) / 0.12)
		val gw = symBe * smoothstep((wXz - 12.0 * DEG_TO_RAD) / (10.0 * DEG_TO_RAD)) * gPureWy * gPureDir
		val sinErr = if (wXz > 1e-6) wbZ / wXz else 0.0
		return sinErr * (sw * gw * (1.0 / 0.065) * ctx.whingeNormInv[imu] * scWh)
	}

	private fun evalAndAccumTorsoPriors(
		ctx: BodyCtx,
		x: DoubleArray,
		loss: Int,
		fScale: Double,
		accumHg: Boolean,
		hGlobal: DoubleArray,
		gGlobal: DoubleArray,
	): Double {
		if (ctx.mL <= 0 || !ctx.hasChest || !ctx.hasHip) return 0.0
		val sc = ctx.scales
		val anyLocal = sc.ptTwist != 0.0 ||
			sc.ptSag != 0.0 ||
			(sc.useBlockScales && (sc.ptWhinge != 0.0 || sc.ptQlean != 0.0))
		var cost = 0.0
		if (anyLocal) {
			cost += evalAndAccumTorsoLocal(ctx, x, loss, fScale, accumHg, hGlobal, gGlobal)
		}
		if (sc.ptCopl != 0.0) {
			cost += evalAndAccumTorsoCopl(ctx, x, loss, fScale, accumHg, hGlobal, gGlobal)
		}
		return cost
	}

	private fun evalAndAccumTorsoLocal(
		ctx: BodyCtx,
		x: DoubleArray,
		loss: Int,
		fScale: Double,
		accumHg: Boolean,
		hGlobal: DoubleArray,
		gGlobal: DoubleArray,
	): Double {
		val iCh = ctx.slotIdx[IMU_CHEST]
		val iWa = ctx.slotIdx[IMU_WAIST]
		val iHp = ctx.slotIdx[IMU_HIP]
		val chPs = ctx.precond.sensors[imuToSensor(IMU_CHEST)]!!
		val waPs = if (iWa >= 0) ctx.precond.sensors[imuToSensor(IMU_WAIST)] else null
		val hpPs = ctx.precond.sensors[imuToSensor(IMU_HIP)]!!

		val cols = if (accumHg) collectTorsoActiveCols(ctx) else IntArray(0)
		val nc = cols.size
		val rr0 = Array(ctx.kImu) { DoubleArray(9) }
		computeRRightAll(ctx, x, rr0)
		val hLoc = if (accumHg) DoubleArray(nc * nc) else DoubleArray(0)
		val gLoc = if (accumHg) DoubleArray(nc) else DoubleArray(0)
		val jMat = if (accumHg) DoubleArray(10 * nc) else DoubleArray(0)

		val rCh0 = DoubleArray(9)
		val rWa0 = DoubleArray(9)
		val rHp0 = DoubleArray(9)
		val rtCh = DoubleArray(9)
		val rtWa = DoubleArray(9)
		val rtHp = DoubleArray(9)
		val rChP = DoubleArray(9)
		val rWaP = DoubleArray(9)
		val rHpP = DoubleArray(9)
		val tmp1 = DoubleArray(9)
		val tmp2 = DoubleArray(9)
		val res0 = DoubleArray(10)
		val resP = DoubleArray(10)
		val lw = DoubleArray(2)
		val xp = x.copyOf()

		val colH = if (accumHg && nc > 0) DoubleArray(nc) else DoubleArray(0)
		val colInvH = if (accumHg && nc > 0) DoubleArray(nc) else DoubleArray(0)
		val colAffChRr = if (accumHg && nc > 0) BooleanArray(nc) else BooleanArray(0)
		val colAffChAng = if (accumHg && nc > 0) BooleanArray(nc) else BooleanArray(0)
		val colAffWaRr = if (accumHg && nc > 0) BooleanArray(nc) else BooleanArray(0)
		val colAffWaAng = if (accumHg && nc > 0) BooleanArray(nc) else BooleanArray(0)
		val colAffHpRr = if (accumHg && nc > 0) BooleanArray(nc) else BooleanArray(0)
		val colAffHpAng = if (accumHg && nc > 0) BooleanArray(nc) else BooleanArray(0)
		val rrChP = if (accumHg && nc > 0) Array(nc) { rr0[iCh] } else emptyArray()
		val rrWaP = if (accumHg && nc > 0 && iWa >= 0) Array(nc) { rr0[iWa] } else emptyArray()
		val rrHpP = if (accumHg && nc > 0) Array(nc) { rr0[iHp] } else emptyArray()
		if (accumHg && nc > 0) {
			for (a in 0 until nc) {
				val j = cols[a]
				val orig = x[j]
				var h = EPS_FD * max(1.0, abs(orig))
				if (orig + h > ctx.ub[j]) h = -h
				colH[a] = h
				colInvH[a] = 1.0 / h
				val affChRr = (j == ctx.psi0Idx) ||
					(j == ctx.phiStart + iCh) ||
					(j == ctx.dyStart + iCh) ||
					(j == ctx.dxzStart + 2 * iCh) ||
					(j == ctx.dxzStart + 2 * iCh + 1)
				val affChAng = (j == ctx.phiStart + iCh) ||
					(ctx.nFreeK > 0 && j >= ctx.driftStart + iCh * ctx.nFreeK && j < ctx.driftStart + (iCh + 1) * ctx.nFreeK)
				val affWaRr = (iWa >= 0) &&
					(
						(j == ctx.psi0Idx) ||
							(j == ctx.phiStart + iWa) ||
							(j == ctx.dyStart + iWa) ||
							(j == ctx.dxzStart + 2 * iWa) ||
							(j == ctx.dxzStart + 2 * iWa + 1)
						)
				val affWaAng = (iWa >= 0) &&
					(
						(j == ctx.phiStart + iWa) ||
							(ctx.nFreeK > 0 && j >= ctx.driftStart + iWa * ctx.nFreeK && j < ctx.driftStart + (iWa + 1) * ctx.nFreeK)
						)
				val affHpRr = (j == ctx.psi0Idx) ||
					(j == ctx.phiStart + iHp) ||
					(j == ctx.dyStart + iHp) ||
					(j == ctx.dxzStart + 2 * iHp) ||
					(j == ctx.dxzStart + 2 * iHp + 1)
				val affHpAng = (j == ctx.phiStart + iHp) ||
					(ctx.nFreeK > 0 && j >= ctx.driftStart + iHp * ctx.nFreeK && j < ctx.driftStart + (iHp + 1) * ctx.nFreeK)
				colAffChRr[a] = affChRr
				colAffChAng[a] = affChAng
				colAffWaRr[a] = affWaRr
				colAffWaAng[a] = affWaAng
				colAffHpRr[a] = affHpRr
				colAffHpAng[a] = affHpAng
				xp[j] = orig + h
				if (affChRr) {
					val m = DoubleArray(9)
					computeOneRr(ctx, xp, iCh, tmp1, tmp2, m)
					rrChP[a] = m
				}
				if (affWaRr) {
					val m = DoubleArray(9)
					computeOneRr(ctx, xp, iWa, tmp1, tmp2, m)
					rrWaP[a] = m
				}
				if (affHpRr) {
					val m = DoubleArray(9)
					computeOneRr(ctx, xp, iHp, tmp1, tmp2, m)
					rrHpP[a] = m
				}
				xp[j] = orig
			}
		}
		var cost = 0.0

		for (k in 0 until ctx.mL) {
			val g = ctx.idxL[k]
			val t = g * ctx.dtS
			computeRtAt(chPs, ctx.rStand[IMU_CHEST], g, tmp1, rtCh)
			val sinCh0 = sqrt(max(0.0, 1.0 - rtCh[4].coerceIn(-1.0, 1.0) * rtCh[4].coerceIn(-1.0, 1.0)))
			val angCh0 = x[ctx.phiStart + iCh] - evalDriftAtT(ctx, iCh, t, x)
			IkMath.mat3Mul(rtCh, 0, rr0[iCh], 0, tmp1, 0)
			rotYMulMat3(angCh0, tmp1, rCh0)

			var sinWa0 = 0.0
			var angWa0 = 0.0
			if (waPs != null && iWa >= 0) {
				computeRtAt(waPs, ctx.rStand[IMU_WAIST], g, tmp1, rtWa)
				sinWa0 = sqrt(max(0.0, 1.0 - rtWa[4].coerceIn(-1.0, 1.0) * rtWa[4].coerceIn(-1.0, 1.0)))
				angWa0 = x[ctx.phiStart + iWa] - evalDriftAtT(ctx, iWa, t, x)
				IkMath.mat3Mul(rtWa, 0, rr0[iWa], 0, tmp1, 0)
				rotYMulMat3(angWa0, tmp1, rWa0)
			}

			computeRtAt(hpPs, ctx.rStand[IMU_HIP], g, tmp1, rtHp)
			val sinHp0 = sqrt(max(0.0, 1.0 - rtHp[4].coerceIn(-1.0, 1.0) * rtHp[4].coerceIn(-1.0, 1.0)))
			val angHp0 = x[ctx.phiStart + iHp] - evalDriftAtT(ctx, iHp, t, x)
			IkMath.mat3Mul(rtHp, 0, rr0[iHp], 0, tmp1, 0)
			rotYMulMat3(angHp0, tmp1, rHp0)

			val nR = evalTorsoFrameLocal(
				ctx, k, rCh0, if (iWa >= 0) rWa0 else null, rHp0,
				angCh0, angWa0, angHp0, sinCh0, sinWa0, sinHp0, res0,
			)
			if (accumHg && nc > 0) {
				for (a in 0 until nc) {
					val j = cols[a]
					val orig = x[j]
					val invH = colInvH[a]
					val anyAng = colAffChAng[a] || colAffWaAng[a] || colAffHpAng[a]
					if (anyAng) xp[j] = orig + colH[a]

					val aChP: Double
					val rChUse: DoubleArray
					if (colAffChRr[a] || colAffChAng[a]) {
						aChP = if (colAffChAng[a]) xp[ctx.phiStart + iCh] - evalDriftAtT(ctx, iCh, t, xp) else angCh0
						IkMath.mat3Mul(rtCh, 0, rrChP[a], 0, tmp1, 0)
						rotYMulMat3(aChP, tmp1, rChP)
						rChUse = rChP
					} else {
						aChP = angCh0
						rChUse = rCh0
					}

					val aWaP: Double
					val rWaUse: DoubleArray?
					if (iWa >= 0) {
						if (colAffWaRr[a] || colAffWaAng[a]) {
							aWaP = if (colAffWaAng[a]) xp[ctx.phiStart + iWa] - evalDriftAtT(ctx, iWa, t, xp) else angWa0
							IkMath.mat3Mul(rtWa, 0, rrWaP[a], 0, tmp1, 0)
							rotYMulMat3(aWaP, tmp1, rWaP)
							rWaUse = rWaP
						} else {
							aWaP = angWa0
							rWaUse = rWa0
						}
					} else {
						aWaP = 0.0
						rWaUse = null
					}

					val aHpP: Double
					val rHpUse: DoubleArray
					if (colAffHpRr[a] || colAffHpAng[a]) {
						aHpP = if (colAffHpAng[a]) xp[ctx.phiStart + iHp] - evalDriftAtT(ctx, iHp, t, xp) else angHp0
						IkMath.mat3Mul(rtHp, 0, rrHpP[a], 0, tmp1, 0)
						rotYMulMat3(aHpP, tmp1, rHpP)
						rHpUse = rHpP
					} else {
						aHpP = angHp0
						rHpUse = rHp0
					}

					if (anyAng) xp[j] = orig

					evalTorsoFrameLocal(
						ctx, k, rChUse, rWaUse, rHpUse,
						aChP, aWaP, aHpP, sinCh0, sinWa0, sinHp0, resP,
					)
					for (r in 0 until nR) jMat[r * nc + a] = (resP[r] - res0[r]) * invH
				}
			}
			for (r in 0 until nR) {
				val rv = res0[r]
				scalarLossWeightAndCost(rv, loss, fScale, lw)
				cost += lw[1]
				if (accumHg && nc > 0) {
					val wr = lw[0]
					val rowOff = r * nc
					for (a in 0 until nc) {
						val wja = wr * jMat[rowOff + a]
						if (wja == 0.0) continue
						gLoc[a] += wja * rv
						val hRow = a * nc
						for (b in a until nc) hLoc[hRow + b] += wja * jMat[rowOff + b]
					}
				}
			}
		}
		if (accumHg && nc > 0) {
			addLocalHgToGlobal(cols, nc, hLoc, gLoc, hGlobal, gGlobal, ctx.nParams)
		}
		return cost
	}

	private fun computeOneRr(ctx: BodyCtx, x: DoubleArray, iSlot: Int, tmpY: DoubleArray, tmpE: DoubleArray, out9: DoubleArray) {
		val psi0 = x[ctx.psi0Idx]
		IkMath.rotYMat3(psi0 + x[ctx.dyStart + iSlot] - x[ctx.phiStart + iSlot], tmpY, 0)
		so3ExpDxz(x[ctx.dxzStart + 2 * iSlot], x[ctx.dxzStart + 2 * iSlot + 1], tmpE)
		IkMath.mat3Mul(tmpY, 0, tmpE, 0, out9, 0)
	}

	private class CoplPairPrep(
		val rrCh0: DoubleArray,
		val rrSl0: DoubleArray,
		val colH: DoubleArray,
		val colInvH: DoubleArray,
		val colAffChRr: BooleanArray,
		val colAffChAng: BooleanArray,
		val colAffSlRr: BooleanArray,
		val colAffSlAng: BooleanArray,
		val colAff: BooleanArray,
		val rrChP: Array<DoubleArray>,
		val rrSlP: Array<DoubleArray>,
		val cb0: Double,
		val sb0: Double,
		val cbP: DoubleArray,
		val sbP: DoubleArray,
		val okP: BooleanArray,
	)

	private fun prepareCoplPairBetas(
		ctx: BodyCtx,
		x: DoubleArray,
		slImu: Int,
		iCh: Int,
		iSl: Int,
		chPs: CalibV34PrecondSensor,
		slPs: CalibV34PrecondSensor,
		cols: IntArray,
		nc: Int,
		accumHg: Boolean,
		priorK: Double,
	): CoplPairPrep? {
		val rrCh0 = DoubleArray(9)
		val rrSl0 = DoubleArray(9)
		val tmp1 = DoubleArray(9)
		val tmp2 = DoubleArray(9)
		computeOneRr(ctx, x, iCh, tmp1, tmp2, rrCh0)
		computeOneRr(ctx, x, iSl, tmp1, tmp2, rrSl0)

		val doFd = accumHg && nc > 0
		val colH = if (doFd) DoubleArray(nc) else DoubleArray(0)
		val colInvH = if (doFd) DoubleArray(nc) else DoubleArray(0)
		val colAffChRr = if (doFd) BooleanArray(nc) else BooleanArray(0)
		val colAffChAng = if (doFd) BooleanArray(nc) else BooleanArray(0)
		val colAffSlRr = if (doFd) BooleanArray(nc) else BooleanArray(0)
		val colAffSlAng = if (doFd) BooleanArray(nc) else BooleanArray(0)
		val colAff = if (doFd) BooleanArray(nc) else BooleanArray(0)
		val rrChP = if (doFd) Array(nc) { rrCh0 } else emptyArray()
		val rrSlP = if (doFd) Array(nc) { rrSl0 } else emptyArray()
		val xp = if (doFd) x.copyOf() else DoubleArray(0)

		if (doFd) {
			for (a in 0 until nc) {
				val j = cols[a]
				val orig = x[j]
				var h = EPS_FD * max(1.0, abs(orig))
				if (orig + h > ctx.ub[j]) h = -h
				colH[a] = h
				colInvH[a] = 1.0 / h
				val affChRr = (j == ctx.psi0Idx) ||
					(j == ctx.phiStart + iCh) ||
					(j == ctx.dyStart + iCh) ||
					(j == ctx.dxzStart + 2 * iCh) ||
					(j == ctx.dxzStart + 2 * iCh + 1)
				val affChAng = (j == ctx.phiStart + iCh) ||
					(ctx.nFreeK > 0 && j >= ctx.driftStart + iCh * ctx.nFreeK && j < ctx.driftStart + (iCh + 1) * ctx.nFreeK)
				val affSlRr = (j == ctx.psi0Idx) ||
					(j == ctx.phiStart + iSl) ||
					(j == ctx.dyStart + iSl) ||
					(j == ctx.dxzStart + 2 * iSl) ||
					(j == ctx.dxzStart + 2 * iSl + 1)
				val affSlAng = (j == ctx.phiStart + iSl) ||
					(ctx.nFreeK > 0 && j >= ctx.driftStart + iSl * ctx.nFreeK && j < ctx.driftStart + (iSl + 1) * ctx.nFreeK)
				colAffChRr[a] = affChRr
				colAffChAng[a] = affChAng
				colAffSlRr[a] = affSlRr
				colAffSlAng[a] = affSlAng
				colAff[a] = affChRr || affChAng || affSlRr || affSlAng
				if (affChRr || affSlRr) {
					xp[j] = orig + h
					if (affChRr) {
						val m = DoubleArray(9)
						computeOneRr(ctx, xp, iCh, tmp1, tmp2, m)
						rrChP[a] = m
					}
					if (affSlRr) {
						val m = DoubleArray(9)
						computeOneRr(ctx, xp, iSl, tmp1, tmp2, m)
						rrSlP[a] = m
					}
					xp[j] = orig
				}
			}
		}

		// Streaming Pass 1: accumulate base (cSum0, sSum0) and perturbed (cSumP[a], sSumP[a]) in O(nc) memory
		val rtCh = DoubleArray(9)
		val rtSl = DoubleArray(9)
		val rCh0 = DoubleArray(9)
		val rSl0 = DoubleArray(9)
		val rChP = DoubleArray(9)
		val rSlP = DoubleArray(9)
		var cSum0 = 0.0
		var sSum0 = 0.0
		var anyOk0 = false
		val cSumP = if (doFd) DoubleArray(nc) else DoubleArray(0)
		val sSumP = if (doFd) DoubleArray(nc) else DoubleArray(0)
		val anyOkP = if (doFd) BooleanArray(nc) else BooleanArray(0)
		val mL = ctx.mL

		for (k in 0 until mL) {
			val g = ctx.idxL[k]
			val t = g * ctx.dtS
			computeRtAt(chPs, ctx.rStand[IMU_CHEST], g, tmp1, rtCh)
			val chC = rtCh[4].coerceIn(-1.0, 1.0)
			val sinCh0 = sqrt(max(0.0, 1.0 - chC * chC))
			val wChC = ((sinCh0 - 0.34) / 0.14).coerceIn(0.0, 1.0)
			if (wChC <= 0.0) continue

			computeRtAt(slPs, ctx.rStand[slImu], g, tmp1, rtSl)
			val slC = rtSl[4].coerceIn(-1.0, 1.0)
			val sinSl0 = sqrt(max(0.0, 1.0 - slC * slC))
			val wSl = ((sinSl0 - 0.18) / 0.16).coerceIn(0.0, 1.0)
			if (wSl <= 0.0) continue

			val angCh0 = x[ctx.phiStart + iCh] - evalDriftAtT(ctx, iCh, t, x)
			IkMath.mat3Mul(rtCh, 0, rrCh0, 0, tmp1, 0)
			rotYMulMat3(angCh0, tmp1, rCh0)
			val sinCh = hypot(rCh0[1], rCh0[7])
			val chOk0 = sinCh > 1e-6
			val chX0 = if (chOk0) rCh0[1] / sinCh else 0.0
			val chZ0 = if (chOk0) rCh0[7] / sinCh else 0.0

			val angSl0 = x[ctx.phiStart + iSl] - evalDriftAtT(ctx, iSl, t, x)
			IkMath.mat3Mul(rtSl, 0, rrSl0, 0, tmp1, 0)
			rotYMulMat3(angSl0, tmp1, rSl0)
			val sinSl = hypot(rSl0[1], rSl0[7])
			val slOk0 = sinSl > 1e-6
			val slX0 = if (slOk0) rSl0[1] / sinSl else 0.0
			val slZ0 = if (slOk0) rSl0[7] / sinSl else 0.0

			val wm = ctx.sqrtWLAt(k) * wChC * wSl
			val w2 = wm * wm
			if (chOk0 && slOk0) {
				anyOk0 = true
				cSum0 += w2 * (chX0 * slX0 + chZ0 * slZ0)
				sSum0 += w2 * (chZ0 * slX0 - chX0 * slZ0)
			}

			if (doFd) {
				for (a in 0 until nc) {
					if (!colAff[a]) continue
					val j = cols[a]
					val orig = x[j]
					val anyAng = colAffChAng[a] || colAffSlAng[a]
					if (anyAng) xp[j] = orig + colH[a]

					val chOkP: Boolean
					val chXp: Double
					val chZp: Double
					if (colAffChRr[a] || colAffChAng[a]) {
						val aChP = if (colAffChAng[a]) xp[ctx.phiStart + iCh] - evalDriftAtT(ctx, iCh, t, xp) else angCh0
						IkMath.mat3Mul(rtCh, 0, rrChP[a], 0, tmp1, 0)
						rotYMulMat3(aChP, tmp1, rChP)
						val sChP = hypot(rChP[1], rChP[7])
						if (sChP > 1e-6) {
							chOkP = true
							chXp = rChP[1] / sChP
							chZp = rChP[7] / sChP
						} else {
							chOkP = false
							chXp = 0.0
							chZp = 0.0
						}
					} else {
						chOkP = chOk0
						chXp = chX0
						chZp = chZ0
					}

					val slOkP: Boolean
					val slXp: Double
					val slZp: Double
					if (colAffSlRr[a] || colAffSlAng[a]) {
						val aSlP = if (colAffSlAng[a]) xp[ctx.phiStart + iSl] - evalDriftAtT(ctx, iSl, t, xp) else angSl0
						IkMath.mat3Mul(rtSl, 0, rrSlP[a], 0, tmp1, 0)
						rotYMulMat3(aSlP, tmp1, rSlP)
						val sSlP = hypot(rSlP[1], rSlP[7])
						if (sSlP > 1e-6) {
							slOkP = true
							slXp = rSlP[1] / sSlP
							slZp = rSlP[7] / sSlP
						} else {
							slOkP = false
							slXp = 0.0
							slZp = 0.0
						}
					} else {
						slOkP = slOk0
						slXp = slX0
						slZp = slZ0
					}

					if (anyAng) xp[j] = orig
					if (chOkP && slOkP) {
						anyOkP[a] = true
						cSumP[a] += w2 * (chXp * slXp + chZp * slZp)
						sSumP[a] += w2 * (chZp * slXp - chXp * slZp)
					}
				}
			}
		}

		if (!anyOk0) return null
		val cReg0 = cSum0 + priorK
		val rn0 = hypot(cReg0, sSum0)
		if (rn0 <= 1e-12) return null
		val cb0 = cReg0 / rn0
		val sb0 = sSum0 / rn0

		val cbP = if (doFd) DoubleArray(nc) else DoubleArray(0)
		val sbP = if (doFd) DoubleArray(nc) else DoubleArray(0)
		val okP = if (doFd) BooleanArray(nc) else BooleanArray(0)
		if (doFd) {
			for (a in 0 until nc) {
				if (!colAff[a]) {
					cbP[a] = cb0
					sbP[a] = sb0
					okP[a] = true
				} else if (anyOkP[a]) {
					val cRegP = cSumP[a] + priorK
					val rnP = hypot(cRegP, sSumP[a])
					if (rnP > 1e-12) {
						cbP[a] = cRegP / rnP
						sbP[a] = sSumP[a] / rnP
						okP[a] = true
					}
				}
			}
		}

		return CoplPairPrep(
			rrCh0 = rrCh0,
			rrSl0 = rrSl0,
			colH = colH,
			colInvH = colInvH,
			colAffChRr = colAffChRr,
			colAffChAng = colAffChAng,
			colAffSlRr = colAffSlRr,
			colAffSlAng = colAffSlAng,
			colAff = colAff,
			rrChP = rrChP,
			rrSlP = rrSlP,
			cb0 = cb0,
			sb0 = sb0,
			cbP = cbP,
			sbP = sbP,
			okP = okP,
		)
	}

	private fun evalAndAccumCoplPair(
		ctx: BodyCtx,
		x: DoubleArray,
		slImu: Int,
		iCh: Int,
		iSl: Int,
		chPs: CalibV34PrecondSensor,
		slPs: CalibV34PrecondSensor,
		cols: IntArray,
		nc: Int,
		loss: Int,
		fScale: Double,
		accumHg: Boolean,
		hGlobal: DoubleArray,
		gGlobal: DoubleArray,
	): Double {
		val invBetaSig = 1.0 / (4.0 * DEG_TO_RAD)
		val coplNormInv = if (slImu == IMU_HIP) ctx.coplNormInvHip else ctx.coplNormInvWaist
		val coplSc = (1.0 / SPINE_COPL_SIGMA_RAD) * coplNormInv
		val scCopl = ctx.scales.ptCopl
		val mul = coplSc * scCopl
		val priorK = (invBetaSig / max(coplSc, 1e-12)) * (invBetaSig / max(coplSc, 1e-12))

		val prep = prepareCoplPairBetas(ctx, x, slImu, iCh, iSl, chPs, slPs, cols, nc, accumHg, priorK) ?: return 0.0

		val doFd = accumHg && nc > 0
		val hLoc = if (doFd) DoubleArray(nc * nc) else DoubleArray(0)
		val gLoc = if (doFd) DoubleArray(nc) else DoubleArray(0)
		val jx = if (doFd) DoubleArray(nc) else DoubleArray(0)
		val jz = if (doFd) DoubleArray(nc) else DoubleArray(0)
		val xp = if (doFd) x.copyOf() else DoubleArray(0)
		val tmp1 = DoubleArray(9)
		val rtCh = DoubleArray(9)
		val rtSl = DoubleArray(9)
		val rCh0 = DoubleArray(9)
		val rSl0 = DoubleArray(9)
		val rChP = DoubleArray(9)
		val rSlP = DoubleArray(9)
		val lw = DoubleArray(2)
		var cost = 0.0
		val mL = ctx.mL

		// Streaming Pass 2: accumulate per-frame residuals and Jacobians directly in O(nc) memory
		for (k in 0 until mL) {
			val g = ctx.idxL[k]
			val t = g * ctx.dtS
			computeRtAt(chPs, ctx.rStand[IMU_CHEST], g, tmp1, rtCh)
			val chC = rtCh[4].coerceIn(-1.0, 1.0)
			val sinCh0 = sqrt(max(0.0, 1.0 - chC * chC))
			val wChC = ((sinCh0 - 0.34) / 0.14).coerceIn(0.0, 1.0)
			if (wChC <= 0.0) continue

			computeRtAt(slPs, ctx.rStand[slImu], g, tmp1, rtSl)
			val slC = rtSl[4].coerceIn(-1.0, 1.0)
			val sinSl0 = sqrt(max(0.0, 1.0 - slC * slC))
			val wSl = ((sinSl0 - 0.18) / 0.16).coerceIn(0.0, 1.0)
			if (wSl <= 0.0) continue

			val angCh0 = x[ctx.phiStart + iCh] - evalDriftAtT(ctx, iCh, t, x)
			IkMath.mat3Mul(rtCh, 0, prep.rrCh0, 0, tmp1, 0)
			rotYMulMat3(angCh0, tmp1, rCh0)
			val sinCh = hypot(rCh0[1], rCh0[7])
			val chOk0 = sinCh > 1e-6
			val chX0 = if (chOk0) rCh0[1] / sinCh else 0.0
			val chZ0 = if (chOk0) rCh0[7] / sinCh else 0.0

			val angSl0 = x[ctx.phiStart + iSl] - evalDriftAtT(ctx, iSl, t, x)
			IkMath.mat3Mul(rtSl, 0, prep.rrSl0, 0, tmp1, 0)
			rotYMulMat3(angSl0, tmp1, rSl0)
			val sinSl = hypot(rSl0[1], rSl0[7])
			val slOk0 = sinSl > 1e-6
			val slX0 = if (slOk0) rSl0[1] / sinSl else 0.0
			val slZ0 = if (slOk0) rSl0[7] / sinSl else 0.0

			val sc = ctx.sqrtWLAt(k) * wChC * wSl * mul
			val r0x = if (chOk0 && slOk0) ((prep.cb0 * slX0 - prep.sb0 * slZ0) - chX0) * sc else 0.0
			val r0z = if (chOk0 && slOk0) ((prep.sb0 * slX0 + prep.cb0 * slZ0) - chZ0) * sc else 0.0

			scalarLossWeightAndCost(r0x, loss, fScale, lw)
			val wx = lw[0]
			cost += lw[1]
			scalarLossWeightAndCost(r0z, loss, fScale, lw)
			val wz = lw[0]
			cost += lw[1]

			if (doFd) {
				for (a in 0 until nc) {
					if (!prep.colAff[a]) {
						jx[a] = 0.0
						jz[a] = 0.0
						continue
					}
					if (!prep.okP[a]) {
						jx[a] = -r0x * prep.colInvH[a]
						jz[a] = -r0z * prep.colInvH[a]
						continue
					}
					val j = cols[a]
					val orig = x[j]
					val anyAng = prep.colAffChAng[a] || prep.colAffSlAng[a]
					if (anyAng) xp[j] = orig + prep.colH[a]

					val chOkP: Boolean
					val chXp: Double
					val chZp: Double
					if (prep.colAffChRr[a] || prep.colAffChAng[a]) {
						val aChP = if (prep.colAffChAng[a]) xp[ctx.phiStart + iCh] - evalDriftAtT(ctx, iCh, t, xp) else angCh0
						IkMath.mat3Mul(rtCh, 0, prep.rrChP[a], 0, tmp1, 0)
						rotYMulMat3(aChP, tmp1, rChP)
						val sChP = hypot(rChP[1], rChP[7])
						if (sChP > 1e-6) {
							chOkP = true
							chXp = rChP[1] / sChP
							chZp = rChP[7] / sChP
						} else {
							chOkP = false
							chXp = 0.0
							chZp = 0.0
						}
					} else {
						chOkP = chOk0
						chXp = chX0
						chZp = chZ0
					}

					val slOkP: Boolean
					val slXp: Double
					val slZp: Double
					if (prep.colAffSlRr[a] || prep.colAffSlAng[a]) {
						val aSlP = if (prep.colAffSlAng[a]) xp[ctx.phiStart + iSl] - evalDriftAtT(ctx, iSl, t, xp) else angSl0
						IkMath.mat3Mul(rtSl, 0, prep.rrSlP[a], 0, tmp1, 0)
						rotYMulMat3(aSlP, tmp1, rSlP)
						val sSlP = hypot(rSlP[1], rSlP[7])
						if (sSlP > 1e-6) {
							slOkP = true
							slXp = rSlP[1] / sSlP
							slZp = rSlP[7] / sSlP
						} else {
							slOkP = false
							slXp = 0.0
							slZp = 0.0
						}
					} else {
						slOkP = slOk0
						slXp = slX0
						slZp = slZ0
					}

					if (anyAng) xp[j] = orig
					val rPx: Double
					val rPz: Double
					if (chOkP && slOkP) {
						rPx = ((prep.cbP[a] * slXp - prep.sbP[a] * slZp) - chXp) * sc
						rPz = ((prep.sbP[a] * slXp + prep.cbP[a] * slZp) - chZp) * sc
					} else {
						rPx = 0.0
						rPz = 0.0
					}
					jx[a] = (rPx - r0x) * prep.colInvH[a]
					jz[a] = (rPz - r0z) * prep.colInvH[a]
				}
				rank2Accum(nc, jx, wx, r0x, jz, wz, r0z, hLoc, gLoc)
			}
		}

		// Two prior residuals on (cb, sb): (cb - 1) * invBetaSig * scCopl and sb * invBetaSig * scCopl
		val betaPriorScale = invBetaSig * scCopl
		val rCb0 = (prep.cb0 - 1.0) * betaPriorScale
		val rSb0 = prep.sb0 * betaPriorScale
		scalarLossWeightAndCost(rCb0, loss, fScale, lw)
		val wCb = lw[0]
		cost += lw[1]
		scalarLossWeightAndCost(rSb0, loss, fScale, lw)
		val wSb = lw[0]
		cost += lw[1]

		if (doFd) {
			for (a in 0 until nc) {
				if (!prep.colAff[a]) {
					jx[a] = 0.0
					jz[a] = 0.0
				} else if (!prep.okP[a]) {
					jx[a] = -rCb0 * prep.colInvH[a]
					jz[a] = -rSb0 * prep.colInvH[a]
				} else {
					val rCbP = (prep.cbP[a] - 1.0) * betaPriorScale
					val rSbP = prep.sbP[a] * betaPriorScale
					jx[a] = (rCbP - rCb0) * prep.colInvH[a]
					jz[a] = (rSbP - rSb0) * prep.colInvH[a]
				}
			}
			rank2Accum(nc, jx, wCb, rCb0, jz, wSb, rSb0, hLoc, gLoc)
			addLocalHgToGlobal(cols, nc, hLoc, gLoc, hGlobal, gGlobal, ctx.nParams)
		}

		return cost
	}

	private fun evalAndAccumTorsoCopl(
		ctx: BodyCtx,
		x: DoubleArray,
		loss: Int,
		fScale: Double,
		accumHg: Boolean,
		hGlobal: DoubleArray,
		gGlobal: DoubleArray,
	): Double {
		// Called only in computeBodyHessianForR12 (disabled in Pass B1 since p2a_lock_torso_tilt=True)
		val iCh = ctx.slotIdx[IMU_CHEST]
		if (iCh < 0) return 0.0
		val chPs = ctx.precond.sensors[imuToSensor(IMU_CHEST)] ?: return 0.0
		val cols = if (accumHg) collectTorsoActiveCols(ctx) else IntArray(0)
		val nc = cols.size
		var cost = 0.0
		for (slImu in intArrayOf(IMU_HIP, IMU_WAIST)) {
			val iSl = ctx.slotIdx[slImu]
			if (iSl < 0) continue
			val slPs = ctx.precond.sensors[imuToSensor(slImu)] ?: continue
			cost += evalAndAccumCoplPair(
				ctx, x, slImu, iCh, iSl, chPs, slPs, cols, nc, loss, fScale, accumHg, hGlobal, gGlobal,
			)
		}
		return cost
	}

	// -----------------------------------------------------------------------
	// Streaming Block 4: SVF Edges (100% analytical frame-by-frame, 0 B dense J!)
	// -----------------------------------------------------------------------

	private fun computeDRRightDxz(
		ctx: BodyCtx,
		x: DoubleArray,
		iSlot: Int,
		outDdx9: DoubleArray,
		outDdz9: DoubleArray,
	) {
		val psi0 = x[ctx.psi0Idx]
		val phi = x[ctx.phiStart + iSlot]
		val dy = x[ctx.dyStart + iSlot]
		val dx = x[ctx.dxzStart + 2 * iSlot]
		val dz = x[ctx.dxzStart + 2 * iSlot + 1]
		val rY = DoubleArray(9)
		val e0 = DoubleArray(9)
		val eP = DoubleArray(9)
		val rr0 = DoubleArray(9)
		val rrP = DoubleArray(9)
		IkMath.rotYMat3(psi0 + dy - phi, rY, 0)
		so3ExpDxz(dx, dz, e0)
		IkMath.mat3Mul(rY, 0, e0, 0, rr0, 0)
		val h = 1e-6
		so3ExpDxz(dx + h, dz, eP)
		IkMath.mat3Mul(rY, 0, eP, 0, rrP, 0)
		for (k in 0 until 9) outDdx9[k] = (rrP[k] - rr0[k]) / h
		so3ExpDxz(dx, dz + h, eP)
		IkMath.mat3Mul(rY, 0, eP, 0, rrP, 0)
		for (k in 0 until 9) outDdz9[k] = (rrP[k] - rr0[k]) / h
	}

	private class SvfEdgeOut(
		val cols: IntArray,
		val nc: Int,
		val hLoc: DoubleArray,
		val gLoc: DoubleArray,
		val cost: Double,
	)

	private fun evalAndAccumSvfEdges(
		ctx: BodyCtx,
		x: DoubleArray,
		loss: Int,
		fScale: Double,
		edgeInvG: DoubleArray?,
		edgeFilterIdx: Int,
		accumHg: Boolean,
		hGlobal: DoubleArray,
		gGlobal: DoubleArray,
		statsOut: DoubleArray?,
		chOut: MutableMap<String, CalibV34ChannelResidual>?,
		decStride: Int = 0,
		decOut: DoubleArray? = null,
		driftAccOut: DoubleArray? = null,
		allowParallel: Boolean = true,
	): Double {
		val scSvf = ctx.scales.svfAll
		if (scSvf == 0.0 || ctx.mS <= 0 || ctx.svfEdgeP.isEmpty()) return 0.0
		val rr0 = Array(ctx.kImu) { DoubleArray(9) }
		computeRRightAll(ctx, x, rr0)
		val bones = DoubleArray(10)
		unpackBones(ctx, x, bones)
		val nEdges = ctx.svfEdgeP.size
		val canParallel = allowParallel &&
			edgeFilterIdx < 0 &&
			statsOut == null &&
			chOut == null &&
			decOut == null &&
			driftAccOut == null &&
			nEdges >= 2 &&
			ctx.mS >= SVF_PAR_MIN_MS &&
			CalibV34Parallel.parallelEnabled &&
			CalibV34Parallel.maxConcurrency > 1
		if (canParallel) {
			val edgeOuts = arrayOfNulls<SvfEdgeOut>(nEdges)
			val nW = min(CalibV34Parallel.maxConcurrency, nEdges)
			CalibV34Parallel.runWorkers(nW) { w, nw ->
				var e = w
				while (e < nEdges) {
					checkCalculation()
					val ov = ctx.svfEdgeScaleOverride
					if (ov == null || ov[e] != 0.0) {
						val invG = if (edgeInvG != null) edgeInvG[e] else 1.0
						evalAndAccumOneSvfEdge(
							ctx, x, rr0, bones, e, scSvf, loss, fScale, invG, accumHg, hGlobal, gGlobal,
							null, null, 0, null, null, edgeOuts,
						)
					}
					e += nw
				}
			}
			var totalCost = 0.0
			for (e in 0 until nEdges) {
				val eo = edgeOuts[e] ?: continue
				totalCost += eo.cost
				if (accumHg && eo.nc > 0) {
					addLocalHgToGlobal(eo.cols, eo.nc, eo.hLoc, eo.gLoc, hGlobal, gGlobal, ctx.nParams)
				}
			}
			return totalCost
		}
		var totalCost = 0.0
		for (e in 0 until nEdges) {
			if (edgeFilterIdx >= 0 && e != edgeFilterIdx) continue
			val ov = ctx.svfEdgeScaleOverride
			if (ov != null && ov[e] == 0.0) continue
			val invG = if (edgeInvG != null) edgeInvG[e] else 1.0
			totalCost += evalAndAccumOneSvfEdge(
				ctx, x, rr0, bones, e, scSvf, loss, fScale, invG, accumHg, hGlobal, gGlobal, statsOut, chOut,
				decStride, decOut, driftAccOut, null,
			)
		}
		return totalCost
	}

	private fun accumSvfDriftNoise(
		bsP: CalibV34BandSensor,
		bsC: CalibV34BandSensor,
		g: Int,
		rw0f: Float,
		rw1f: Float,
		rw2f: Float,
		driftAccOut: DoubleArray,
	) {
		val ac2 = bsC.ax[g].toDouble() * bsC.ax[g].toDouble() + bsC.az[g].toDouble() * bsC.az[g].toDouble()
		val ap2 = bsP.ax[g].toDouble() * bsP.ax[g].toDouble() + bsP.az[g].toDouble() * bsP.az[g].toDouble()
		val aw = 0.5 * (ac2 + ap2)
		val r0e = rw0f.toDouble() * R5_SIGMA_MPS2
		val r1e = rw1f.toDouble() * R5_SIGMA_MPS2
		val r2e = rw2f.toDouble() * R5_SIGMA_MPS2
		driftAccOut[0] += aw
		driftAccOut[1] += aw * (r0e * r0e + r1e * r1e + r2e * r2e) / 3.0
	}

	private fun evalAndAccumOneSvfEdge(
		ctx: BodyCtx,
		x: DoubleArray,
		rr0: Array<DoubleArray>,
		bones: DoubleArray,
		e: Int,
		scSvf: Double,
		loss: Int,
		fScale: Double,
		invG: Double,
		accumHg: Boolean,
		hGlobal: DoubleArray,
		gGlobal: DoubleArray,
		statsOut: DoubleArray?,
		chOut: MutableMap<String, CalibV34ChannelResidual>?,
		decStride: Int,
		decOut: DoubleArray?,
		driftAccOut: DoubleArray?,
		edgeOutArr: Array<SvfEdgeOut?>?,
	): Double {
		val pSensor = ctx.svfEdgeP[e]
		val cImu = ctx.svfEdgeC[e]
		val isHead = (pSensor == S_HEAD)
		val pImu = if (isHead) -1 else sensorToImu(pSensor)
		val ic = ctx.slotIdx[cImu]
		val ip = if (isHead) -1 else ctx.slotIdx[pImu]
		val bsP = ctx.bodyBand.sensors[pSensor] ?: return 0.0
		val bsC = ctx.bodyBand.sensors[imuToSensor(cImu)] ?: return 0.0
		val obs = ctx.edgeObsS[e]
		val mS = ctx.mS
		val us = ctx.uEdgeOff[e]
		val ucOff = if (isHead) us else us + 3
		val invSig = 1.0 / R5_SIGMA_MPS2
		val c2 = 6.25

		// Active columns for this edge (pinned columns pruned!)
		val colsList = ArrayList<Int>(32)
		val nU = if (isHead) 3 else 6
		for (j in us until us + nU) if (accumHg && (ctx.ub[j] - ctx.lb[j]) > 1e-12) colsList.add(j)
		if (accumHg && isHead && !ctx.lockCalBones) {
			if ((ctx.ub[ctx.bonesStart] - ctx.lb[ctx.bonesStart]) > 1e-12) colsList.add(ctx.bonesStart)
			if ((ctx.ub[ctx.bonesStart + 1] - ctx.lb[ctx.bonesStart + 1]) > 1e-12) colsList.add(ctx.bonesStart + 1)
		}
		if (accumHg && (ctx.ub[ctx.psi0Idx] - ctx.lb[ctx.psi0Idx]) > 1e-12) colsList.add(ctx.psi0Idx)
		if (accumHg) {
			addActiveSlotCols(ctx, ic, colsList)
			if (!isHead) addActiveSlotCols(ctx, ip, colsList)
		}
		val nc = colsList.size
		val cols = IntArray(nc) { colsList[it] }
		val colPos = IntArray(ctx.nParams) { -1 }
		for (a in 0 until nc) colPos[cols[a]] = a

		// Precompute u_rt and d(rRight)/d(dx,dz) once before frame loop
		val ucB0 = x[ucOff]
		val ucB1 = x[ucOff + 1]
		val ucB2 = x[ucOff + 2]
		val ucRt = DoubleArray(3)
		IkMath.mat3MulVec(rr0[ic], 0, ucB0, ucB1, ucB2, ucRt, 0)
		// S_y * ucRt = [ucRt[2], 0, -ucRt[0]]
		val syUcX = ucRt[2]
		val syUcZ = -ucRt[0]
		val dRrDxC = DoubleArray(9)
		val dRrDzC = DoubleArray(9)
		val dUcDx = DoubleArray(3)
		val dUcDz = DoubleArray(3)
		if (accumHg) {
			computeDRRightDxz(ctx, x, ic, dRrDxC, dRrDzC)
			IkMath.mat3MulVec(dRrDxC, 0, ucB0, ucB1, ucB2, dUcDx, 0)
			IkMath.mat3MulVec(dRrDzC, 0, ucB0, ucB1, ucB2, dUcDz, 0)
		}
		val upRt = DoubleArray(3)
		var syUpX = 0.0
		var syUpZ = 0.0
		val dUpDx = DoubleArray(3)
		val dUpDz = DoubleArray(3)
		if (!isHead) {
			val upB0 = x[us]
			val upB1 = x[us + 1]
			val upB2 = x[us + 2]
			IkMath.mat3MulVec(rr0[ip], 0, upB0, upB1, upB2, upRt, 0)
			syUpX = upRt[2]
			syUpZ = -upRt[0]
			if (accumHg) {
				val dRrDxP = DoubleArray(9)
				val dRrDzP = DoubleArray(9)
				computeDRRightDxz(ctx, x, ip, dRrDxP, dRrDzP)
				IkMath.mat3MulVec(dRrDxP, 0, upB0, upB1, upB2, dUpDx, 0)
				IkMath.mat3MulVec(dRrDzP, 0, upB0, upB1, upB2, dUpDz, 0)
			}
		}

		val hLoc = if (accumHg) DoubleArray(nc * nc) else DoubleArray(0)
		val gLoc = if (accumHg) DoubleArray(nc) else DoubleArray(0)
		val j0 = if (accumHg) DoubleArray(nc) else DoubleArray(0)
		val j1 = if (accumHg) DoubleArray(nc) else DoubleArray(0)
		val j2 = if (accumHg) DoubleArray(nc) else DoubleArray(0)
		val bRow = DoubleArray(max(1, ctx.nFreeK))
		val tmp1 = DoubleArray(9)
		val ktC = DoubleArray(9)
		val ktP = DoubleArray(9)
		val rKtC = DoubleArray(9)
		val rKtP = DoubleArray(9)
		val jUcM = DoubleArray(9)
		val jUpM = DoubleArray(9)
		val vTmp = DoubleArray(3)
		val lw = DoubleArray(2)
		val chRes = if (chOut != null) FloatArray(mS * 3) else null
		val chW = if (chOut != null) FloatArray(mS) else null
		val chDrive = if (chOut != null) FloatArray(mS) else null
		val lHead = bones[0]
		val lNeck = bones[1]
		val ktChunksC = ctx.ktRot?.get(cImu)
		val ktChunksP = if (!isHead) ctx.ktRot?.get(pImu) else null
		val hasDrift = ctx.nFreeK > 0
		var segHint = 0
		var cost = 0.0

		val chSqrtScale = if (isHead && ctx.effChRotScale) ctx.chSqrtRotScaleS else null
		for (k in 0 until mS) {
			if (!obs[k]) continue
			val g = ctx.idxS[k]
			val t = g * ctx.dtS
			val chM = if (chSqrtScale != null) chSqrtScale[k].toDouble() else 1.0
			val sw = ctx.sqrtWSAt(k) * chM * scSvf
			val swE = sw * invSig
			if (hasDrift) segHint = evalDriftBasisRowMonotonic(ctx, t, segHint, bRow)

			// Child rotated acceleration
			if (ktChunksC != null) {
				System.arraycopy(ktChunksC[k ushr KT_CHUNK_SHIFT], (k and KT_CHUNK_MASK) * 9, ktC, 0, 9)
			} else {
				computeKtAt(bsC, ctx.rStand[cImu], g, tmp1, ktC)
			}
			val acRtX = bsC.ax[g].toDouble() + ktC[0] * ucRt[0] + ktC[1] * ucRt[1] + ktC[2] * ucRt[2]
			val acRtY = bsC.ay[g].toDouble() + ktC[3] * ucRt[0] + ktC[4] * ucRt[1] + ktC[5] * ucRt[2]
			val acRtZ = bsC.az[g].toDouble() + ktC[6] * ucRt[0] + ktC[7] * ucRt[1] + ktC[8] * ucRt[2]
			val angC = x[ctx.phiStart + ic] - evalDriftDot(ctx, ic, x, bRow)
			val cC = cos(angC)
			val sC = sin(angC)
			val acWX = cC * acRtX + sC * acRtZ
			val acWY = acRtY
			val acWZ = -sC * acRtX + cC * acRtZ

			// Parent rotated acceleration
			val apWX: Double
			val apWY: Double
			val apWZ: Double
			var cP = 0.0
			var sP = 0.0
			if (isHead) {
				val kHS = ctx.kHeadS
				val aSX = ctx.aHeadSX
				val aSY = ctx.aHeadSY
				val aSZ = ctx.aHeadSZ
				if (kHS != null && aSX != null && aSY != null && aSZ != null) {
					for (m in 0 until 9) ktP[m] = kHS[m][k].toDouble()
					apWX = aSX[k].toDouble() - lNeck * ktP[1] + lHead * ktP[2]
					apWY = aSY[k].toDouble() - lNeck * ktP[4] + lHead * ktP[5]
					apWZ = aSZ[k].toDouble() - lNeck * ktP[7] + lHead * ktP[8]
				} else {
					val kH = bsP.k!!
					for (m in 0 until 9) ktP[m] = kH[m][g].toDouble()
					apWX = bsP.ax[g].toDouble() - lNeck * ktP[1] + lHead * ktP[2]
					apWY = bsP.ay[g].toDouble() - lNeck * ktP[4] + lHead * ktP[5]
					apWZ = bsP.az[g].toDouble() - lNeck * ktP[7] + lHead * ktP[8]
				}
			} else {
				if (ktChunksP != null) {
					System.arraycopy(ktChunksP[k ushr KT_CHUNK_SHIFT], (k and KT_CHUNK_MASK) * 9, ktP, 0, 9)
				} else {
					computeKtAt(bsP, ctx.rStand[pImu], g, tmp1, ktP)
				}
				val apRtX = bsP.ax[g].toDouble() + ktP[0] * upRt[0] + ktP[1] * upRt[1] + ktP[2] * upRt[2]
				val apRtY = bsP.ay[g].toDouble() + ktP[3] * upRt[0] + ktP[4] * upRt[1] + ktP[5] * upRt[2]
				val apRtZ = bsP.az[g].toDouble() + ktP[6] * upRt[0] + ktP[7] * upRt[1] + ktP[8] * upRt[2]
				val angP = x[ctx.phiStart + ip] - evalDriftDot(ctx, ip, x, bRow)
				cP = cos(angP)
				sP = sin(angP)
				apWX = cP * apRtX + sP * apRtZ
				apWY = apRtY
				apWZ = -sP * apRtX + cP * apRtZ
			}

			val rw0 = (apWX - acWX) * invSig
			val rw1 = (apWY - acWY) * invSig
			val rw2 = (apWZ - acWZ) * invSig
			val r0 = rw0 * sw
			val r1 = rw1 * sw
			val r2 = rw2 * sw

			if (chRes != null && chW != null && chDrive != null) {
				val b = k * 3
				chRes[b] = rw0.toFloat()
				chRes[b + 1] = rw1.toFloat()
				chRes[b + 2] = rw2.toFloat()
				chW[k] = (sw * sw).toFloat()
				val eP = apWX * apWX + apWY * apWY + apWZ * apWZ
				val eC = acWX * acWX + acWY * acWY + acWZ * acWZ
				chDrive[k] = sqrt(0.5 * (eP + eC)).toFloat()
			}
			if (decOut != null && decStride > 0 && (k % decStride) == 0) {
				val dOff = (k / decStride) * 3
				decOut[dOff] = rw0.toFloat().toDouble()
				decOut[dOff + 1] = rw1.toFloat().toDouble()
				decOut[dOff + 2] = rw2.toFloat().toDouble()
			}
			if (driftAccOut != null) {
				accumSvfDriftNoise(bsP, bsC, g, rw0.toFloat(), rw1.toFloat(), rw2.toFloat(), driftAccOut)
			}
			if (statsOut != null) {
				statsOut[0] += 0.5 * c2 * (ln(1.0 + r0 * r0 / c2) + ln(1.0 + r1 * r1 / c2) + ln(1.0 + r2 * r2 / c2))
				statsOut[1] += (sw * sw) * 3.0
				statsOut[2] += r0 * r0 + r1 * r1 + r2 * r2
			}
			vec3LossWeightAndCostUnDiluted(r0, r1, r2, sw, loss, fScale, lw)
			cost += lw[1]

			if (!accumHg || nc == 0) continue
			val w3 = lw[0] * invG
			j0.fill(0.0)
			j1.fill(0.0)
			j2.fill(0.0)

			// Child analytical Jacobians: rKtC = Ry(angC) @ ktC
			rotYMulMat3CosSin(cC, sC, ktC, rKtC)
			// d/d(uc_b) = -swE * rKtC @ rr0[ic]
			IkMath.mat3Mul(rKtC, 0, rr0[ic], 0, jUcM, 0)
			for (d in 0 until 3) {
				val a = colPos[ucOff + d]
				if (a >= 0) {
					j0[a] = -swE * jUcM[d]
					j1[a] = -swE * jUcM[3 + d]
					j2[a] = -swE * jUcM[6 + d]
				}
			}
			// d/d(dy_c) = -swE * rKtC @ (S_y * ucRt)
			val dyC0 = -swE * (rKtC[0] * syUcX + rKtC[2] * syUcZ)
			val dyC1 = -swE * (rKtC[3] * syUcX + rKtC[5] * syUcZ)
			val dyC2 = -swE * (rKtC[6] * syUcX + rKtC[8] * syUcZ)
			val aDyC = colPos[ctx.dyStart + ic]
			if (aDyC >= 0) {
				j0[aDyC] = dyC0
				j1[aDyC] = dyC1
				j2[aDyC] = dyC2
			}
			// d/d(ang_c) = swE * [-acWZ, 0, +acWX]; d/d(phi_c) = d/d(ang_c) - d/d(dy_c)
			val dac0 = -swE * acWZ
			val dac2 = swE * acWX
			val aPhiC = colPos[ctx.phiStart + ic]
			if (aPhiC >= 0) {
				j0[aPhiC] = dac0 - dyC0
				j1[aPhiC] = -dyC1
				j2[aPhiC] = dac2 - dyC2
			}
			// Child drift knots: -bRow[m] * d/d(ang_c)
			if (ctx.nFreeK > 0) {
				val b0 = ctx.driftStart + ic * ctx.nFreeK
				for (m in 0 until ctx.nFreeK) {
					val a = colPos[b0 + m]
					if (a >= 0) {
						val bm = -bRow[m]
						j0[a] = dac0 * bm
						j2[a] = dac2 * bm
					}
				}
			}
			// Child dx, dz
			val aDxC = colPos[ctx.dxzStart + 2 * ic]
			if (aDxC >= 0) {
				IkMath.mat3MulVec(rKtC, 0, dUcDx[0], dUcDx[1], dUcDx[2], vTmp, 0)
				j0[aDxC] = -swE * vTmp[0]
				j1[aDxC] = -swE * vTmp[1]
				j2[aDxC] = -swE * vTmp[2]
			}
			val aDzC = colPos[ctx.dxzStart + 2 * ic + 1]
			if (aDzC >= 0) {
				IkMath.mat3MulVec(rKtC, 0, dUcDz[0], dUcDz[1], dUcDz[2], vTmp, 0)
				j0[aDzC] = -swE * vTmp[0]
				j1[aDzC] = -swE * vTmp[1]
				j2[aDzC] = -swE * vTmp[2]
			}
			// psi0 contribution from child
			val aPsi = colPos[ctx.psi0Idx]
			if (aPsi >= 0) {
				j0[aPsi] += dyC0
				j1[aPsi] += dyC1
				j2[aPsi] += dyC2
			}

			if (isHead) {
				if (!ctx.lockCalBones) {
					val aHd = colPos[ctx.bonesStart]
					if (aHd >= 0) {
						j0[aHd] = swE * ktP[2]
						j1[aHd] = swE * ktP[5]
						j2[aHd] = swE * ktP[8]
					}
					val aNk = colPos[ctx.bonesStart + 1]
					if (aNk >= 0) {
						j0[aNk] = -swE * ktP[1]
						j1[aNk] = -swE * ktP[4]
						j2[aNk] = -swE * ktP[7]
					}
				}
			} else {
				rotYMulMat3CosSin(cP, sP, ktP, rKtP)
				IkMath.mat3Mul(rKtP, 0, rr0[ip], 0, jUpM, 0)
				for (d in 0 until 3) {
					val a = colPos[us + d]
					if (a >= 0) {
						j0[a] = swE * jUpM[d]
						j1[a] = swE * jUpM[3 + d]
						j2[a] = swE * jUpM[6 + d]
					}
				}
				val dyP0 = swE * (rKtP[0] * syUpX + rKtP[2] * syUpZ)
				val dyP1 = swE * (rKtP[3] * syUpX + rKtP[5] * syUpZ)
				val dyP2 = swE * (rKtP[6] * syUpX + rKtP[8] * syUpZ)
				val aDyP = colPos[ctx.dyStart + ip]
				if (aDyP >= 0) {
					j0[aDyP] = dyP0
					j1[aDyP] = dyP1
					j2[aDyP] = dyP2
				}
				val dap0 = swE * apWZ
				val dap2 = -swE * apWX
				val aPhiP = colPos[ctx.phiStart + ip]
				if (aPhiP >= 0) {
					j0[aPhiP] = dap0 - dyP0
					j1[aPhiP] = -dyP1
					j2[aPhiP] = dap2 - dyP2
				}
				if (ctx.nFreeK > 0) {
					val b0 = ctx.driftStart + ip * ctx.nFreeK
					for (m in 0 until ctx.nFreeK) {
						val a = colPos[b0 + m]
						if (a >= 0) {
							val bm = -bRow[m]
							j0[a] = dap0 * bm
							j2[a] = dap2 * bm
						}
					}
				}
				val aDxP = colPos[ctx.dxzStart + 2 * ip]
				if (aDxP >= 0) {
					IkMath.mat3MulVec(rKtP, 0, dUpDx[0], dUpDx[1], dUpDx[2], vTmp, 0)
					j0[aDxP] = swE * vTmp[0]
					j1[aDxP] = swE * vTmp[1]
					j2[aDxP] = swE * vTmp[2]
				}
				val aDzP = colPos[ctx.dxzStart + 2 * ip + 1]
				if (aDzP >= 0) {
					IkMath.mat3MulVec(rKtP, 0, dUpDz[0], dUpDz[1], dUpDz[2], vTmp, 0)
					j0[aDzP] = swE * vTmp[0]
					j1[aDzP] = swE * vTmp[1]
					j2[aDzP] = swE * vTmp[2]
				}
				if (aPsi >= 0) {
					j0[aPsi] += dyP0
					j1[aPsi] += dyP1
					j2[aPsi] += dyP2
				}
			}

			// Accumulate 3xnc into hLoc, gLoc
			for (a in 0 until nc) {
				val w0 = w3 * j0[a]
				val w1 = w3 * j1[a]
				val w2 = w3 * j2[a]
				if (w0 == 0.0 && w1 == 0.0 && w2 == 0.0) continue
				gLoc[a] += w0 * r0 + w1 * r1 + w2 * r2
				val row = a * nc
				for (b in a until nc) {
					hLoc[row + b] += w0 * j0[b] + w1 * j1[b] + w2 * j2[b]
				}
			}
		}

		if (edgeOutArr != null) {
			edgeOutArr[e] = SvfEdgeOut(cols, nc, hLoc, gLoc, cost)
		} else if (accumHg && nc > 0) {
			addLocalHgToGlobal(cols, nc, hLoc, gLoc, hGlobal, gGlobal, ctx.nParams)
		}
		if (chOut != null && chRes != null && chW != null && chDrive != null) {
			val nm = svfEdgeName(pSensor, cImu)
			chOut[nm] = CalibV34ChannelResidual(nm, mS, 3, ctx.idxS, chRes, chW, driveMps2 = chDrive)
		}
		return cost
	}

	private fun addActiveSlotCols(ctx: BodyCtx, iSlot: Int, out: ArrayList<Int>) {
		val p = ctx.phiStart + iSlot
		val d = ctx.dyStart + iSlot
		val x1 = ctx.dxzStart + 2 * iSlot
		val x2 = x1 + 1
		if ((ctx.ub[p] - ctx.lb[p]) > 1e-12) out.add(p)
		if ((ctx.ub[d] - ctx.lb[d]) > 1e-12) out.add(d)
		if ((ctx.ub[x1] - ctx.lb[x1]) > 1e-12) out.add(x1)
		if ((ctx.ub[x2] - ctx.lb[x2]) > 1e-12) out.add(x2)
		if (ctx.nFreeK > 0) {
			val b0 = ctx.driftStart + iSlot * ctx.nFreeK
			for (m in 0 until ctx.nFreeK) {
				if ((ctx.ub[b0 + m] - ctx.lb[b0 + m]) > 1e-12) out.add(b0 + m)
			}
		}
	}

	// -----------------------------------------------------------------------
	// Streaming Block 5: Small Priors (quadratic MAP priors, <= ~350 rows)
	// -----------------------------------------------------------------------

	internal fun evalDriftPriorOnlyForTest(
		effDriftMode: String,
		knotT: DoubleArray,
		freeCols: IntArray,
		segLowInfo: BooleanArray,
		driftRatePriorDpm: Double,
		theta: DoubleArray,
	): DoubleArray {
		val out = DoubleArray(max(4, knotT.size * 2))
		val n = evalDriftPriorOneImu(effDriftMode, knotT, freeCols, segLowInfo, driftRatePriorDpm, theta, 0, out, 0)
		return out.copyOf(n)
	}

	private fun evalDriftPriorOneImu(
		effDriftMode: String,
		knotT: DoubleArray,
		freeCols: IntArray,
		segLowInfo: BooleanArray,
		driftRatePriorDpm: Double,
		x: DoubleArray,
		base: Int,
		out: DoubleArray,
		startIdx: Int,
	): Int {
		var p = startIdx
		val nFk = freeCols.size
		val nKnots = knotT.size
		if (effDriftMode == "linear" && nFk == 1) {
			val sigRate = max((driftRatePriorDpm / 60.0) * DEG_TO_RAD, 1e-9)
			out[p++] = x[base] / sigRate
		} else if (effDriftMode == "spline_t0" && nFk > 0 && nKnots >= 2) {
			val sigRate = max((driftRatePriorDpm / 60.0) * DEG_TO_RAD, 1e-9)
			val sigQbi = max(0.25 * sigRate, 0.005 * DEG_TO_RAD)
			val totDt = max(knotT[nKnots - 1] - knotT[0], 1.0)
			val fullC = DoubleArray(nKnots)
			for (c in 0 until nFk) fullC[freeCols[c]] = x[base + c]
			val nSeg = nKnots - 1
			val dtSeg = DoubleArray(nSeg) { max(knotT[it + 1] - knotT[it], 1e-6) }
			val rates = DoubleArray(nSeg) { (fullC[it + 1] - fullC[it]) / dtSeg[it] }
			for (m in 0 until nSeg) {
				val sigSeg = sigRate * sqrt(totDt / dtSeg[m])
				out[p++] = rates[m] / sigSeg
			}
			if (nKnots >= 3) {
				for (m in 0 until nKnots - 2) {
					val midDt = max(0.5 * (dtSeg[m] + dtSeg[m + 1]), 1.0)
					val sigQ = sigQbi * sqrt(midDt / DRIFT_QBI_DT_REF_S)
					val mult = if (segLowInfo.size == nSeg && (segLowInfo[m] || segLowInfo[m + 1])) {
						DRIFT_LOW_INFO_CURV_DAMP
					} else {
						1.0
					}
					out[p++] = ((rates[m + 1] - rates[m]) / sigQ) * mult
				}
			}
		}
		return p - startIdx
	}

	private fun evalSmallPriorsVec(ctx: BodyCtx, x: DoubleArray, onlyDriftPrior: Boolean, out: DoubleArray): Int {
		var p = 0
		val sc = ctx.scales
		if (!onlyDriftPrior) {
			val bones = DoubleArray(10)
			unpackBones(ctx, x, bones)
			if (sc.priorHipWidth != 0.0 && ctx.mS > 0) {
				var uL = -1
				var uR = -1
				for (e in ctx.svfEdgeP.indices) {
					val pI = if (ctx.svfEdgeP[e] == S_HEAD) -1 else sensorToImu(ctx.svfEdgeP[e])
					if (pI == IMU_HIP && ctx.svfEdgeC[e] == IMU_L_TH) uL = ctx.uEdgeOff[e]
					if (pI == IMU_HIP && ctx.svfEdgeC[e] == IMU_R_TH) uR = ctx.uEdgeOff[e]
				}
				if (uL >= 0 && uR >= 0) {
					out[p++] = (((x[uR] - x[uL]) - bones[5]) / 0.10) * sc.priorHipWidth
				}
			}
			if (sc.priorBones != 0.0 && !ctx.lockCalBones) {
				// v4.1 FTS: zero forced proportion priors; generic ratios stay in x0 only.
			}
			if (sc.priorGauge != 0.0) {
				val s = sc.priorGauge
				out[p++] = (IkMath.wrapRad(x[ctx.psi0Idx] - ctx.psi0Init) / 1.50) * s
				if (ctx.w6tIdx >= 0) out[p++] = ((x[ctx.w6tIdx] - 0.68) / 0.045) * s
			}
			if (sc.useBlockScales && sc.priorGaugeBones != 0.0 && ctx.w6tIdx >= 0) {
				out[p++] = ((x[ctx.w6tIdx] - 0.68) / 0.045) * sc.priorGaugeBones
			}
			if (sc.priorDy != 0.0) {
				val s = sc.priorDy
				for (i in 0 until ctx.kImu) out[p++] = (IkMath.wrapRad(x[ctx.dyStart + i]) / ctx.sigDy[i]) * s
			}
			if (sc.priorDxz != 0.0) {
				val s = sc.priorDxz
				for (i in 0 until ctx.kImu) {
					out[p++] = (x[ctx.dxzStart + 2 * i] / ctx.sigDx[i]) * s
					out[p++] = (x[ctx.dxzStart + 2 * i + 1] / ctx.sigDz[i]) * s
				}
			}
			if (sc.useBlockScales) {
				if (sc.priorDyTorsoZero != 0.0) {
					var sum = 0.0
					var cnt = 0
					for (s in TORSO_IMU_ORDER) {
						val i = ctx.slotIdx[s]
						if (i >= 0) {
							sum += IkMath.wrapRad(x[ctx.dyStart + i])
							cnt++
						}
					}
					if (cnt > 0) out[p++] = ((sum / cnt) / 1e-3) * sc.priorDyTorsoZero
				}
				if (sc.priorDxzTorso != 0.0) {
					val scD = sc.priorDxzTorso
					for (s in TORSO_IMU_ORDER) {
						val i = ctx.slotIdx[s]
						if (i >= 0) {
							out[p++] = (x[ctx.dxzStart + 2 * i] / ctx.sigDx[i]) * scD
							out[p++] = (x[ctx.dxzStart + 2 * i + 1] / ctx.sigDz[i]) * scD
						}
					}
				}
				if (sc.priorDxzLegs != 0.0) {
					val scD = sc.priorDxzLegs
					for (s in intArrayOf(IMU_L_TH, IMU_R_TH, IMU_L_SH, IMU_R_SH)) {
						val i = ctx.slotIdx[s]
						if (i >= 0) {
							out[p++] = (x[ctx.dxzStart + 2 * i] / ctx.sigDx[i]) * scD
							out[p++] = (x[ctx.dxzStart + 2 * i + 1] / ctx.sigDz[i]) * scD
						}
					}
				}
				if (sc.priorDyCohTorso != 0.0) {
					p = emitTorsoDyCoh(ctx, x, sc.priorDyCohTorso, out, p)
				}
				if (sc.priorDyCohLegs != 0.0) {
					p = emitLegsDyCoh(ctx, x, sc.priorDyCohLegs, out, p)
				}
				if (sc.priorUIso != 0.0) {
					val inv = sc.priorUIso / P1_ISO_U_RIDGE_M
					for (j in ctx.uStart until ctx.uEnd) out[p++] = x[j] * inv
				}
			}
			if (sc.priorU != 0.0) {
				val invSig = doubleArrayOf(1.0 / 0.07, 1.0 / 0.20, 1.0 / 0.09)
				val s = sc.priorU
				for (e in ctx.svfEdgeP.indices) {
					val us = ctx.uEdgeOff[e]
					val cImu = ctx.svfEdgeC[e]
					val isShin = (cImu == IMU_L_SH || cImu == IMU_R_SH)
					val nv = if (ctx.svfEdgeP[e] == S_HEAD) 3 else 6
					for (k in 0 until nv) {
						val isShinCx = isShin && nv == 6 && k == 3
						val w = if (isShinCx) 0.0 else invSig[k % 3] * s
						out[p++] = (x[us + k] - ctx.uPriorVec[us - ctx.uStart + k]) * w
					}
				}
			}
			if (sc.priorDyCoh != 0.0) {
				p = emitTorsoDyCoh(ctx, x, sc.priorDyCoh, out, p)
				p = emitLegsDyCoh(ctx, x, sc.priorDyCoh, out, p)
			}
		}
		if (sc.priorDrift != 0.0 && ctx.nFreeK > 0) {
			val s = sc.priorDrift
			for (i in 0 until ctx.kImu) {
				val added = evalDriftPriorOneImu(
					ctx.effDriftMode, ctx.knotT, ctx.freeCols, ctx.segLowInfo,
					ctx.driftRatePriorDpm, x, ctx.driftStart + i * ctx.nFreeK, out, p,
				)
				if (s != 1.0) {
					for (k in 0 until added) out[p + k] *= s
				}
				p += added
			}
		}
		return p
	}

	private fun emitTorsoDyCoh(ctx: BodyCtx, x: DoubleArray, sc: Double, out: DoubleArray, startP: Int): Int {
		var p = startP
		val iCh = ctx.slotIdx[IMU_CHEST]
		val iWa = ctx.slotIdx[IMU_WAIST]
		val iHp = ctx.slotIdx[IMU_HIP]
		if (iCh >= 0 && iWa >= 0 && iHp >= 0) {
			out[p++] = (IkMath.wrapRad(x[ctx.dyStart + iCh] - x[ctx.dyStart + iWa]) / 0.12) * sc
			out[p++] = (IkMath.wrapRad(x[ctx.dyStart + iWa] - x[ctx.dyStart + iHp]) / 0.12) * sc
		} else if (iCh >= 0 && iHp >= 0) {
			out[p++] = (IkMath.wrapRad(x[ctx.dyStart + iCh] - x[ctx.dyStart + iHp]) / 0.12) * sc
		}
		return p
	}

	private fun emitLegsDyCoh(ctx: BodyCtx, x: DoubleArray, sc: Double, out: DoubleArray, startP: Int): Int {
		var p = startP
		val iHp = ctx.slotIdx[IMU_HIP]
		if (iHp < 0) return p
		val dyHp = x[ctx.dyStart + iHp]
		val invBilat = (sqrt(2.0) / 0.15) * sc
		val iLTh = ctx.slotIdx[IMU_L_TH]
		val iRTh = ctx.slotIdx[IMU_R_TH]
		if (iLTh >= 0 && iRTh >= 0) {
			val dL = IkMath.wrapRad(x[ctx.dyStart + iLTh] - dyHp)
			val dR = IkMath.wrapRad(x[ctx.dyStart + iRTh] - dyHp)
			out[p++] = 0.5 * (dL + dR) * invBilat
		}
		val iLSh = ctx.slotIdx[IMU_L_SH]
		val iRSh = ctx.slotIdx[IMU_R_SH]
		if (iLSh >= 0 && iRSh >= 0) {
			val dL = IkMath.wrapRad(x[ctx.dyStart + iLSh] - dyHp)
			val dR = IkMath.wrapRad(x[ctx.dyStart + iRSh] - dyHp)
			out[p++] = 0.5 * (dL + dR) * invBilat
		}
		return p
	}

	private fun evalAndAccumSmallPriors(
		ctx: BodyCtx,
		x: DoubleArray,
		onlyDriftPrior: Boolean,
		accumHg: Boolean,
		hGlobal: DoubleArray,
		gGlobal: DoubleArray,
	): Double {
		val maxRows = 128 + ctx.kImu * max(2, ctx.knotT.size * 2) + (ctx.uEnd - ctx.uStart) * 2
		val r0 = DoubleArray(maxRows)
		val nR = evalSmallPriorsVec(ctx, x, onlyDriftPrior, r0)
		var cost = 0.0
		for (r in 0 until nR) cost += 0.5 * r0[r] * r0[r]
		if (!accumHg || nR == 0) return cost

		val nP = ctx.nParams
		val colStart = if (onlyDriftPrior) ctx.driftStart else 0
		val colEnd = if (onlyDriftPrior) ctx.driftEnd else nP
		val activeCols = ArrayList<Int>(colEnd - colStart)
		for (j in colStart until colEnd) {
			if ((ctx.ub[j] - ctx.lb[j]) > 1e-12) activeCols.add(j)
		}
		val nc = activeCols.size
		if (nc == 0) return cost
		val cols = IntArray(nc) { activeCols[it] }
		val rP = DoubleArray(maxRows)
		val jCols = Array(nc) { DoubleArray(nR) }
		val xp = x.copyOf()
		for (a in 0 until nc) {
			val j = cols[a]
			val orig = x[j]
			var h = EPS_FD * max(1.0, abs(orig))
			if (orig + h > ctx.ub[j]) h = -h
			xp[j] = orig + h
			evalSmallPriorsVec(ctx, xp, onlyDriftPrior, rP)
			xp[j] = orig
			val invH = 1.0 / h
			val jc = jCols[a]
			for (r in 0 until nR) jc[r] = (rP[r] - r0[r]) * invH
		}
		val hLoc = DoubleArray(nc * nc)
		val gLoc = DoubleArray(nc)
		for (a in 0 until nc) {
			val ja = jCols[a]
			var ga = 0.0
			for (r in 0 until nR) ga += ja[r] * r0[r]
			gLoc[a] = ga
			val row = a * nc
			for (b in a until nc) {
				val jb = jCols[b]
				var s = 0.0
				for (r in 0 until nR) s += ja[r] * jb[r]
				hLoc[row + b] = s
			}
		}
		addLocalHgToGlobal(cols, nc, hLoc, gLoc, hGlobal, gGlobal, nP)
		return cost
	}

	// -----------------------------------------------------------------------
	// Boxed Levenberg-Marquardt & Two-Stage Solver
	// -----------------------------------------------------------------------

	private fun evalCostAndNormalEqs(
		ctx: BodyCtx,
		x: DoubleArray,
		loss: Int,
		fScale: Double,
		accumHg: Boolean,
		h: DoubleArray,
		g: DoubleArray,
	): Double {
		if (accumHg) {
			h.fill(0.0)
			g.fill(0.0)
		}
		var cost = 0.0
		cost += evalAndAccumR1Head(ctx, x, loss, fScale, 1.0, accumHg, h, g, null, null)
		cost += evalAndAccumLowerR2R3(ctx, x, loss, fScale, 1.0, 1.0, 1.0, 1.0, accumHg, h, g, null, null)
		cost += evalAndAccumTorsoPriors(ctx, x, loss, fScale, accumHg, h, g)
		cost += evalAndAccumSvfEdges(ctx, x, loss, fScale, null, -1, accumHg, h, g, null, null)
		cost += evalAndAccumSmallPriors(ctx, x, false, accumHg, h, g)
		return cost
	}

	private fun runBoxedLm(
		ctx: BodyCtx,
		xInit: DoubleArray,
		loss: Int,
		fScale: Double,
		maxIter: Int,
		ftol: Double,
		xtol: Double,
		gtol: Double,
	): Pair<DoubleArray, Int> {
		val nP = ctx.nParams
		val x = DoubleArray(nP) { xInit[it].coerceIn(ctx.lb[it], ctx.ub[it]) }
		val h = DoubleArray(nP * nP)
		val g = DoubleArray(nP)
		val dummyH = DoubleArray(0)
		val dummyG = DoubleArray(0)
		var lam = 1e-3
		var nfev = 1
		var lastGInf = 0.0
		var cost = evalCostAndNormalEqs(ctx, x, loss, fScale, true, h, g)

		val freeIdx = IntArray(nP)
		val aFlat = DoubleArray(nP * nP)
		val lFlat = DoubleArray(nP * nP)
		val negGf = DoubleArray(nP)
		val dxF = DoubleArray(nP)
		val xNew = DoubleArray(nP)

		for (it in 0 until maxIter) {
			if (it > 0) {
				cost = evalCostAndNormalEqs(ctx, x, loss, fScale, true, h, g)
			}
			var nf = 0
			lastGInf = 0.0
			for (j in 0 until nP) {
				val pinned = (ctx.ub[j] - ctx.lb[j]) <= 1e-12
				val atLb = (x[j] <= ctx.lb[j] + 1e-12) && (g[j] > 0.0)
				val atUb = (x[j] >= ctx.ub[j] - 1e-12) && (g[j] < 0.0)
				if (!pinned && !atLb && !atUb) {
					freeIdx[nf++] = j
					val ag = abs(g[j])
					if (ag > lastGInf) lastGInf = ag
				}
			}
			if (nf == 0 || lastGInf < gtol) break

			var accepted = false
			var xNormSq = 0.0
			for (j in 0 until nP) xNormSq += x[j] * x[j]
			val xNorm = sqrt(xNormSq)

			for (tryIdx in 0 until 10) {
				for (a in 0 until nf) {
					val ja = freeIdx[a]
					negGf[a] = -g[ja]
					val diag = max(h[ja * nP + ja], 1e-6)
					for (b in 0 until nf) {
						val jb = freeIdx[b]
						var v = h[ja * nP + jb]
						if (a == b) v += lam * diag + 1e-9
						aFlat[a * nf + b] = v
					}
				}
				if (!IkMath.solveSpdCholeskyInPlace(nf, aFlat, negGf, dxF, lFlat, 1e-12, true)) {
					lam = min(lam * 10.0, 1e8)
					continue
				}
				System.arraycopy(x, 0, xNew, 0, nP)
				var stepSq = 0.0
				for (a in 0 until nf) {
					val j = freeIdx[a]
					val nv = (x[j] + dxF[a]).coerceIn(ctx.lb[j], ctx.ub[j])
					val dv = nv - x[j]
					stepSq += dv * dv
					xNew[j] = nv
				}
				val stepNorm = sqrt(stepSq)
				if (stepNorm < xtol * (1.0 + xNorm)) {
					val costChk = evalCostAndNormalEqs(ctx, xNew, loss, fScale, false, dummyH, dummyG)
					nfev++
					ctx.lastGInf = lastGInf
					return if (costChk < cost) Pair(xNew.copyOf(), nfev) else Pair(x, nfev)
				}
				val costNew = evalCostAndNormalEqs(ctx, xNew, loss, fScale, false, dummyH, dummyG)
				nfev++
				if (costNew < cost) {
					val relImpr = (cost - costNew) / max(1.0, cost)
					System.arraycopy(xNew, 0, x, 0, nP)
					cost = costNew
					lam = max(lam * 0.35, 1e-8)
					accepted = true
					if (relImpr < ftol) {
						ctx.lastGInf = lastGInf
						return Pair(x, nfev)
					}
					break
				}
				lam = min(lam * 4.0, 1e8)
			}
			if (!accepted) break
		}
		ctx.lastGInf = lastGInf
		return Pair(x, nfev)
	}

	private fun solveTwoStage(ctx: BodyCtx, xStart: DoubleArray, maxNfev: Int): Pair<DoubleArray, Int> {
		var xCur = DoubleArray(ctx.nParams) { xStart[it].coerceIn(ctx.lb[it], ctx.ub[it]) }
		updateFrozenWeights(ctx, xCur)
		val (xA, nfA) = runBoxedLm(ctx, xCur, LOSS_SOFT_L1, 2.0, max(15, maxNfev), 1e-5, 1e-5, DEFAULT_GTOL)
		xCur = xA
		updateFrozenWeights(ctx, xCur)
		val (xB, nfB) = runBoxedLm(ctx, xCur, LOSS_CAUCHY, 2.5, max(10, maxNfev / 2), 1e-9, 1e-8, DEFAULT_GTOL)
		return Pair(xB, nfA + nfB)
	}

	// -----------------------------------------------------------------------
	// v3.4 Physics Gates: hc_yaw_obs & Empirical Active-Noise SVF Drift Gate
	// -----------------------------------------------------------------------

	private fun channelBartlettDecim(ch: CalibV34ChannelResidual?, corrN: Int): Double {
		if (ch == null || ch.nSamples < 4) return 1.0
		val nDec = (ch.nSamples + corrN - 1) / corrN
		if (nDec < 4) return 1.0
		val dim = ch.dim
		val dec = DoubleArray(nDec * dim)
		var out = 0
		var i = 0
		while (i < ch.nSamples) {
			val base = i * dim
			for (d in 0 until dim) dec[out++] = ch.res[base + d].toDouble()
			i += corrN
		}
		return bartlettLag2Inflation(dec, nDec, 1.0, 12.0)
	}

	private fun computeHcYawInfo(ctx: BodyCtx, x: DoubleArray): Double {
		if (ctx.mS <= 0) return 0.0
		val ic = ctx.slotIdx[IMU_CHEST]
		if (ic < 0) return 0.0
		var hcIdx = -1
		for (e in ctx.svfEdgeP.indices) {
			if (ctx.svfEdgeP[e] == S_HEAD && ctx.svfEdgeC[e] == IMU_CHEST) {
				hcIdx = e
				break
			}
		}
		if (hcIdx < 0) return 0.0
		var obsCnt = 0
		for (ok in ctx.edgeObsS[hcIdx]) if (ok) obsCnt++
		if (obsCnt < 10) return 0.0

		val emptyArr = DoubleArray(0)
		val corrNInt = max(1, (EFF_CORR_TIME_S / max(ctx.dtS, 1e-6)).roundToInt())
		if (ctx.effChRotScale) {
			val rrHc = Array(ctx.kImu) { DoubleArray(9) }
			computeRRightAll(ctx, x, rrHc)
			ctx.chSqrtRotScaleS = computeChSqrtRotScaleS(ctx, x, rrHc)
		}
		val nDec = (ctx.mS + corrNInt - 1) / corrNInt
		val dec = DoubleArray(nDec * 3)
		evalAndAccumSvfEdges(ctx, x, LOSS_CAUCHY, 2.5, null, hcIdx, false, emptyArr, emptyArr, null, null, corrNInt, dec, null)
		val gAc = if (ctx.mS >= 4 && nDec >= 4) bartlettLag2Inflation(dec, nDec, 1.0, 12.0) else 1.0
		val invG = DoubleArray(ctx.svfEdgeP.size) { 1.0 / gAc }

		val jPhi = ctx.phiStart + ic
		val us = ctx.uEdgeOff[hcIdx]
		val savedLb = ctx.lb
		val savedUb = ctx.ub
		val lbEval = savedLb.copyOf()
		val ubEval = savedUb.copyOf()
		for (j in intArrayOf(jPhi, us, us + 1, us + 2)) {
			if ((ubEval[j] - lbEval[j]) <= 1e-12) {
				lbEval[j] = x[j] - 1.0
				ubEval[j] = x[j] + 1.0
			}
		}
		val nP = ctx.nParams
		val h = DoubleArray(nP * nP)
		val g = DoubleArray(nP)
		try {
			ctx.lb = lbEval
			ctx.ub = ubEval
			evalAndAccumSvfEdges(ctx, x, LOSS_CAUCHY, 2.5, invG, hcIdx, true, h, g, null, null)
		} finally {
			ctx.lb = savedLb
			ctx.ub = savedUb
		}
		val hPp = h[jPhi * nP + jPhi]
		val hPu = doubleArrayOf(h[jPhi * nP + us], h[jPhi * nP + us + 1], h[jPhi * nP + us + 2])
		val ridge = 1.0 / (P1_ISO_U_RIDGE_M * P1_ISO_U_RIDGE_M)
		val hUu = DoubleArray(9)
		for (a in 0 until 3) {
			for (b in 0 until 3) {
				hUu[a * 3 + b] = 0.5 * (h[(us + a) * nP + (us + b)] + h[(us + b) * nP + (us + a)]) + if (a == b) ridge else 0.0
			}
		}
		val sol = DoubleArray(3)
		val l3 = DoubleArray(9)
		if (!IkMath.solveSpdCholeskyInPlace(3, hUu, hPu, sol, l3, 1e-12, true)) return 0.0
		val info = hPp - (hPu[0] * sol[0] + hPu[1] * sol[1] + hPu[2] * sol[2])
		return if (info.isFinite() && info > 0.0) info else 0.0
	}

	private fun computeSvfDriftGate(
		ctx: BodyCtx,
		xZero: DoubleArray,
		lbPerm: DoubleArray,
		ubPerm: DoubleArray,
	): DriftGateReport {
		val kImu = ctx.kImu
		val nFk = ctx.nFreeK
		val active = BooleanArray(kImu)
		val hRatio = DoubleArray(kImu)
		val dCArr = DoubleArray(kImu)
		val estSpan = DoubleArray(kImu)
		if (nFk == 0 || ctx.mS <= 0 || ctx.svfEdgeP.isEmpty()) {
			return DriftGateReport(active, hRatio, dCArr, estSpan)
		}

		val savedLb = ctx.lb
		val savedUb = ctx.ub
		try {
			ctx.lb = lbPerm.copyOf()
			ctx.ub = ubPerm.copyOf()
			val xZ = DoubleArray(ctx.nParams) { xZero[it].coerceIn(lbPerm[it], ubPerm[it]) }
			for (j in ctx.driftStart until ctx.driftEnd) xZ[j] = 0.0

			// Per-edge active-motion-weighted empirical SVF noise + masked Bartlett lag-2 (streaming, 0 humongous allocs)
			val emptyArr = DoubleArray(0)
			val corrNInt = max(1, (EFF_CORR_TIME_S / max(ctx.dtS, 1e-6)).roundToInt())
			val nDec = (ctx.mS + corrNInt - 1) / corrNInt
			val dec = DoubleArray(nDec * 3)
			val driftAcc = DoubleArray(2)
			val nEdges = ctx.svfEdgeP.size
			val edgeCal = DoubleArray(nEdges) { 1.0 }
			for (e in 0 until nEdges) {
				val pS = ctx.svfEdgeP[e]
				val cImu = ctx.svfEdgeC[e]
				if (ctx.bodyBand.sensors[pS] == null || ctx.bodyBand.sensors[imuToSensor(cImu)] == null) continue
				dec.fill(0.0)
				driftAcc[0] = 0.0
				driftAcc[1] = 0.0
				evalAndAccumSvfEdges(ctx, xZ, LOSS_CAUCHY, 2.5, null, e, false, emptyArr, emptyArr, null, null, corrNInt, dec, driftAcc)
				val wSum = driftAcc[0]
				val e2Sum = driftAcc[1]
				if (wSum > 1e-6) {
					val rmsAct = sqrt(e2Sum / wSum)
					val gAc = if (ctx.mS >= 4 && nDec >= 4) bartlettLag2Inflation(dec, nDec, 1.0, 12.0) else 1.0
					val sigEff = (rmsAct * sqrt(gAc)).coerceIn(DRIFT_EMP_SIG_FLOOR_MPS2, 0.50)
					val ratio = R5_SIGMA_MPS2 / sigEff
					edgeCal[e] = ratio * ratio
				}
			}

			val nP = ctx.nParams
			val hSvf = DoubleArray(nP * nP)
			val gSvf = DoubleArray(nP)
			val hPr = DoubleArray(nP * nP)
			val gPr = DoubleArray(nP)
			evalAndAccumSvfEdges(ctx, xZ, LOSS_CAUCHY, 2.5, edgeCal, -1, true, hSvf, gSvf, null, null)
			evalAndAccumSmallPriors(ctx, xZ, true, true, hPr, gPr)

			// Schur complement profiling out nuis = [psi0, phi_0..k-1, u_start..u_end-1]
			val nD = ctx.driftEnd - ctx.driftStart
			val nuis = IntArray(1 + kImu + (ctx.uEnd - ctx.uStart))
			var np = 0
			nuis[np++] = ctx.psi0Idx
			for (i in 0 until kImu) nuis[np++] = ctx.phiStart + i
			for (j in ctx.uStart until ctx.uEnd) nuis[np++] = j

			val hSch = DoubleArray(nD * nD)
			val gSch = DoubleArray(nD)
			val hPd = DoubleArray(nD * nD)
			computeDriftGateSchur(hSvf, gSvf, hPr, nP, nuis, ctx.driftStart, nD, hSch, gSch, hPd)

			val durS = if (ctx.nGrid >= 2) (ctx.nGrid - 1) * ctx.dtS else 0.0
			for (i in 0 until kImu) {
				if (!ctx.hasAccelBySlot[i]) {
					hRatio[i] = 0.0
					dCArr[i] = 0.0
					estSpan[i] = 0.0
					active[i] = false
					continue
				}
				val off = i * nFk
				if (nFk == 1) {
					val hs = hSch[off * nD + off]
					val hp = max(hPd[off * nD + off], 1e-12)
					val ratio = hs / hp
					val gs = gSch[off]
					val dc = 0.5 * gs * gs / max(hs + hp, 1e-12)
					val rMap = sqrt(max(2.0 * dc, 0.0) / max(hs + hp, 1e-12))
					val spanDeg = rMap * durS * RAD_TO_DEG
					hRatio[i] = ratio
					dCArr[i] = dc
					estSpan[i] = spanDeg
					active[i] = (ratio >= DRIFT_GATE_H_RATIO) && (dc >= DRIFT_GATE_DC) && (spanDeg >= DRIFT_GATE_MIN_SPAN_DEG)
				} else {
					val hsSub = DoubleArray(nFk * nFk)
					val hpSub = DoubleArray(nFk * nFk)
					val gSub = DoubleArray(nFk)
					val aSub = DoubleArray(nFk * nFk)
					for (a in 0 until nFk) {
						gSub[a] = gSch[off + a]
						for (b in 0 until nFk) {
							val hsV = 0.5 * (hSch[(off + a) * nD + (off + b)] + hSch[(off + b) * nD + (off + a)])
							val hpV = 0.5 * (hPd[(off + a) * nD + (off + b)] + hPd[(off + b) * nD + (off + a)])
							hsSub[a * nFk + b] = hsV
							hpSub[a * nFk + b] = hpV
							aSub[a * nFk + b] = hsV + hpV + if (a == b) 1e-12 else 0.0
						}
					}
					val eRate = DoubleArray(nFk) { ctx.knotT[ctx.freeCols[it]] - ctx.knotT[ctx.fixedK] }
					var en = 0.0
					for (v in eRate) en += v * v
					val hsRate: Double
					val hpRate: Double
					if (en > 1e-12) {
						hsRate = quadForm(eRate, hsSub, nFk)
						hpRate = max(quadForm(eRate, hpSub, nFk), 1e-12)
					} else {
						var ts = 0.0
						var tp = 0.0
						for (a in 0 until nFk) {
							ts += hsSub[a * nFk + a]
							tp += hpSub[a * nFk + a]
						}
						hsRate = ts
						hpRate = max(tp, 1e-12)
					}
					val dMap = DoubleArray(nFk)
					val lSub = DoubleArray(nFk * nFk)
					var dc = 0.0
					var spanDeg = 0.0
					if (IkMath.solveSpdCholeskyInPlace(nFk, aSub, gSub, dMap, lSub, 1e-12, true)) {
						var dot = 0.0
						for (a in 0 until nFk) dot += gSub[a] * dMap[a]
						dc = max(0.0, 0.5 * dot)
						var mn = 0.0
						var mx = 0.0
						for (a in 0 until nFk) {
							if (dMap[a] < mn) mn = dMap[a]
							if (dMap[a] > mx) mx = dMap[a]
						}
						spanDeg = (mx - mn) * RAD_TO_DEG
					}
					val ratio = hsRate / hpRate
					hRatio[i] = ratio
					dCArr[i] = dc
					estSpan[i] = spanDeg
					active[i] = (ratio >= DRIFT_GATE_H_RATIO) && (dc >= DRIFT_GATE_DC) && (spanDeg >= DRIFT_GATE_MIN_SPAN_DEG)
				}
			}
		} finally {
			ctx.lb = savedLb
			ctx.ub = savedUb
		}
		return DriftGateReport(active, hRatio, dCArr, estSpan)
	}

	private fun quadForm(v: DoubleArray, m: DoubleArray, n: Int): Double {
		var s = 0.0
		for (a in 0 until n) {
			var r = 0.0
			for (b in 0 until n) r += m[a * n + b] * v[b]
			s += v[a] * r
		}
		return s
	}

	private fun computeDriftGateSchur(
		hSvf: DoubleArray,
		gSvf: DoubleArray,
		hPr: DoubleArray,
		nP: Int,
		nuis: IntArray,
		driftStart: Int,
		nD: Int,
		hSchOut: DoubleArray,
		gSchOut: DoubleArray,
		hPdOut: DoubleArray,
	) {
		val nN = nuis.size
		val hNn = DoubleArray(nN * nN)
		val gN = DoubleArray(nN)
		for (a in 0 until nN) {
			val ja = nuis[a]
			gN[a] = gSvf[ja]
			for (b in 0 until nN) {
				val jb = nuis[b]
				hNn[a * nN + b] = 0.5 * (hSvf[ja * nP + jb] + hSvf[jb * nP + ja]) + if (a == b) 1e-9 else 0.0
			}
		}
		for (a in 0 until nD) {
			val ja = driftStart + a
			gSchOut[a] = gSvf[ja]
			for (b in 0 until nD) {
				val jb = driftStart + b
				hSchOut[a * nD + b] = 0.5 * (hSvf[ja * nP + jb] + hSvf[jb * nP + ja])
				hPdOut[a * nD + b] = 0.5 * (hPr[ja * nP + jb] + hPr[jb * nP + ja])
			}
		}
		val lNn = DoubleArray(nN * nN)
		if (!IkMath.choleskyFactorSpdInPlace(nN, hNn, lNn, 1e-12, true)) return
		val solG = DoubleArray(nN)
		if (!IkMath.solveFromCholeskyInPlace(nN, lNn, gN, solG)) return
		val colNd = DoubleArray(nN)
		val solCols = Array(nD) { DoubleArray(nN) }
		for (d in 0 until nD) {
			val jd = driftStart + d
			var gDot = 0.0
			for (a in 0 until nN) {
				val v = hSvf[nuis[a] * nP + jd]
				colNd[a] = v
				gDot += v * solG[a]
			}
			gSchOut[d] -= gDot
			if (!IkMath.solveFromCholeskyInPlace(nN, lNn, colNd, solCols[d])) return
		}
		for (a in 0 until nD) {
			val ja = driftStart + a
			for (b in a until nD) {
				var s = 0.0
				val sb = solCols[b]
				for (r in 0 until nN) s += hSvf[nuis[r] * nP + ja] * sb[r]
				val v = hSchOut[a * nD + b] - s
				hSchOut[a * nD + b] = v
				hSchOut[b * nD + a] = v
			}
		}
	}

	// -----------------------------------------------------------------------
	// Decoupled v3.2 Schedule (Pass A1 -> B1 + B2 P8 -> C1 + 2-step floor gate)
	// -----------------------------------------------------------------------

	private fun setPassScales(sc: BlockScales, subMode: Int) {
		sc.useBlockScales = true
		sc.r1Head = 0.0
		sc.r2LegL = 0.0
		sc.r2LegR = 0.0
		sc.r3FloorL = 0.0
		sc.r3FloorR = 0.0
		sc.ptTwist = 0.0
		sc.ptSag = 0.0
		sc.ptCopl = 0.0
		sc.ptWhinge = 0.0
		sc.ptQlean = 0.0
		sc.svfAll = 0.0
		sc.priorHipWidth = 0.0
		sc.priorBones = 0.0
		sc.priorGauge = 0.0
		sc.priorGaugeBones = 0.0
		sc.priorDy = 0.0
		sc.priorDxz = 0.0
		sc.priorDyTorsoZero = 0.0
		sc.priorDxzTorso = 0.0
		sc.priorDxzLegs = 0.0
		sc.priorDyCohTorso = 0.0
		sc.priorDyCohLegs = 0.0
		sc.priorU = 0.0
		sc.priorUIso = 0.0
		sc.priorDyCoh = 0.0
		sc.priorDrift = 0.0

		when (subMode) {
			SUB_P1_HEADING -> {
				sc.svfAll = 1.0
				sc.priorUIso = 1.0
				sc.priorDrift = 1.0
			}

			SUB_P2A_TORSO -> {
				sc.ptTwist = 1.0
				sc.ptSag = 1.0
				sc.ptWhinge = 1.0
				sc.priorDyTorsoZero = 1.0
				sc.priorDyCohTorso = 1.0
			}

			SUB_P2B_BONES -> {
				sc.r1Head = 1.0
				sc.r2LegL = 1.0
				sc.r2LegR = 1.0
				sc.r3FloorL = 1.0
				sc.r3FloorR = 1.0
				sc.svfAll = 1.0
				sc.priorBones = 0.0
				sc.priorGaugeBones = 1.0
			}
		}
	}

	private fun setR11R12DataScales(sc: BlockScales) {
		sc.useBlockScales = true
		sc.r1Head = 1.0
		sc.r2LegL = 1.0
		sc.r2LegR = 1.0
		sc.r3FloorL = 1.0
		sc.r3FloorR = 1.0
		sc.ptTwist = 1.0
		sc.ptSag = 1.0
		sc.ptCopl = 1.0
		sc.ptWhinge = 1.0
		sc.ptQlean = 1.0
		sc.svfAll = 1.0
		sc.priorHipWidth = 1.0
		sc.priorBones = 0.0
		sc.priorGauge = 1.0
		sc.priorGaugeBones = 1.0
		sc.priorDy = 1.0
		sc.priorDxz = 1.0
		sc.priorDyTorsoZero = 1.0
		sc.priorDxzTorso = 1.0
		sc.priorDxzLegs = 1.0
		sc.priorDyCohTorso = 1.0
		sc.priorDyCohLegs = 1.0
		sc.priorU = 1.0
		sc.priorUIso = 1.0
		sc.priorDyCoh = 1.0
		sc.priorDrift = 1.0
	}

	private fun setFullContext(ctx: BodyCtx) {
		ctx.wLBal = ctx.wLBalOrig
		ctx.useUniformSvfW = false
		val sc = ctx.scales
		sc.useBlockScales = false
		sc.r1Head = 1.0
		sc.r2LegL = 1.0
		sc.r2LegR = 1.0
		sc.r3FloorL = 1.0
		sc.r3FloorR = 1.0
		sc.ptTwist = 1.0
		sc.ptSag = 1.0
		sc.ptCopl = 1.0
		sc.ptWhinge = 0.0
		sc.ptQlean = 0.0
		sc.svfAll = 1.0
		sc.priorHipWidth = 1.0
		sc.priorBones = 0.0
		sc.priorGauge = 1.0
		sc.priorGaugeBones = 0.0
		sc.priorDy = 1.0
		sc.priorDxz = 1.0
		sc.priorDyTorsoZero = 0.0
		sc.priorDxzTorso = 0.0
		sc.priorDxzLegs = 0.0
		sc.priorDyCohTorso = 0.0
		sc.priorDyCohLegs = 0.0
		sc.priorU = 1.0
		sc.priorUIso = 0.0
		sc.priorDyCoh = 1.0
		sc.priorDrift = 1.0
	}

	private fun makeCappedLowerWeights(ctx: BodyCtx, wCap: Double): DoubleArray {
		val orig = ctx.wLBalOrig
		val m = orig.size
		if (m == 0 || wCap <= 0.0) return orig
		var sum = 0.0
		var cnt = 0
		for (k in 0 until m) {
			if (orig[k] > 0.0) {
				sum += min(orig[k] * ctx.corrN, wCap)
				cnt++
			}
		}
		if (cnt == 0 || sum <= 1e-18) return orig
		val meanC = sum / cnt
		return DoubleArray(m) { k ->
			val v = if (orig[k] > 0.0) min(orig[k] * ctx.corrN, wCap) else 0.0
			(v / meanC) / ctx.corrN
		}
	}

	private fun applyV32Pins(
		ctx: BodyCtx,
		lbPerm: DoubleArray,
		ubPerm: DoubleArray,
		xCur: DoubleArray,
		subMode: Int,
		driftActive: BooleanArray?,
		pinPhiCh: Boolean,
		pinYFloorZero: Boolean,
	) {
		val lb = lbPerm.copyOf()
		val ub = ubPerm.copyOf()
		val xc = DoubleArray(ctx.nParams) { xCur[it].coerceIn(lbPerm[it], ubPerm[it]) }

		fun pin(j: Int, v: Double = xc[j]) {
			lb[j] = v
			ub[j] = v
		}

		when (subMode) {
			SUB_P1_HEADING -> {
				if (!ctx.lockCalBones) for (j in ctx.bonesStart until ctx.bonesStart + ctx.nBones) pin(j)
				pin(ctx.yFloorIdx)
				if (ctx.w6tIdx >= 0) pin(ctx.w6tIdx)
				pin(ctx.psi0Idx)
				for (i in 0 until ctx.kImu) {
					pin(ctx.dyStart + i)
					pin(ctx.dxzStart + 2 * i)
					pin(ctx.dxzStart + 2 * i + 1)
				}
				if (pinPhiCh && ctx.slotIdx[IMU_CHEST] >= 0) {
					val iCh = ctx.slotIdx[IMU_CHEST]
					pin(ctx.phiStart + iCh)
					if (ctx.nFreeK > 0) {
						val bCh = ctx.driftStart + iCh * ctx.nFreeK
						for (m in 0 until ctx.nFreeK) pin(bCh + m, 0.0)
					}
				}
				if (ctx.nFreeK > 0) {
					for (i in 0 until ctx.kImu) {
						if (driftActive == null || !driftActive[i]) {
							val b0 = ctx.driftStart + i * ctx.nFreeK
							for (m in 0 until ctx.nFreeK) pin(b0 + m)
						}
					}
				}
			}

			SUB_P2A_TORSO -> {
				if (!ctx.lockCalBones) for (j in ctx.bonesStart until ctx.bonesStart + ctx.nBones) pin(j)
				pin(ctx.yFloorIdx)
				if (ctx.w6tIdx >= 0) pin(ctx.w6tIdx)
				for (j in ctx.phiStart until ctx.phiStart + ctx.kImu) pin(j)
				for (j in ctx.uStart until ctx.uEnd) pin(j)
				for (j in ctx.driftStart until ctx.driftEnd) pin(j)
				if (ctx.lbLockedSlots.isNotEmpty()) pin(ctx.psi0Idx)
				for (i in 0 until ctx.kImu) {
					val s = ctx.activeImus[i]
					val isLbLocked = ctx.lbLockedSlots.contains(s)
					if (isLbLocked) {
						pin(ctx.dyStart + i)
						pin(ctx.dxzStart + 2 * i)
						pin(ctx.dxzStart + 2 * i + 1)
					} else if (s == IMU_CHEST || s == IMU_WAIST || s == IMU_HIP) {
						pin(ctx.dxzStart + 2 * i, 0.0)
						pin(ctx.dxzStart + 2 * i + 1, 0.0)
					} else {
						pin(ctx.dyStart + i)
						pin(ctx.dxzStart + 2 * i)
						pin(ctx.dxzStart + 2 * i + 1)
					}
				}
			}

			SUB_P2B_BONES -> {
				pin(ctx.psi0Idx)
				for (j in ctx.phiStart until ctx.phiStart + ctx.kImu) pin(j)
				for (j in ctx.dyStart until ctx.dyStart + ctx.kImu) pin(j)
				for (j in ctx.dxzStart until ctx.dxzStart + 2 * ctx.kImu) pin(j)
				for (j in ctx.uStart until ctx.uEnd) pin(j)
				for (j in ctx.driftStart until ctx.driftEnd) pin(j)
				// v4.1 Pass 2B keeps HEAD-CHEST u unpinned in FTS and keeps y_floor strictly free.
				if (!ctx.lockCalBones) {
					for (e in ctx.svfEdgeP.indices) {
						if (ctx.svfEdgeP[e] == S_HEAD && ctx.svfEdgeC[e] == IMU_CHEST) {
							val us = ctx.uEdgeOff[e]
							for (d in 0 until 3) {
								lb[us + d] = lbPerm[us + d]
								ub[us + d] = ubPerm[us + d]
							}
						}
					}
				}
				if (pinYFloorZero) pin(ctx.yFloorIdx, ctx.yFloorHintM)
			}
		}
		ctx.lb = lb
		ctx.ub = ub
	}

	private fun captureURt(ctx: BodyCtx, x: DoubleArray): DoubleArray {
		val rr = Array(ctx.kImu) { DoubleArray(9) }
		computeRRightAll(ctx, x, rr)
		val out = DoubleArray(ctx.uEnd - ctx.uStart)
		val v3 = DoubleArray(3)
		for (e in ctx.svfEdgeP.indices) {
			val us = ctx.uEdgeOff[e]
			val off = us - ctx.uStart
			val ic = ctx.slotIdx[ctx.svfEdgeC[e]]
			if (ctx.svfEdgeP[e] == S_HEAD) {
				IkMath.mat3MulVec(rr[ic], 0, x[us], x[us + 1], x[us + 2], v3, 0)
				out[off] = v3[0]
				out[off + 1] = v3[1]
				out[off + 2] = v3[2]
			} else {
				val ip = ctx.slotIdx[sensorToImu(ctx.svfEdgeP[e])]
				IkMath.mat3MulVec(rr[ip], 0, x[us], x[us + 1], x[us + 2], v3, 0)
				out[off] = v3[0]
				out[off + 1] = v3[1]
				out[off + 2] = v3[2]
				IkMath.mat3MulVec(rr[ic], 0, x[us + 3], x[us + 4], x[us + 5], v3, 0)
				out[off + 3] = v3[0]
				out[off + 4] = v3[1]
				out[off + 5] = v3[2]
			}
		}
		return out
	}

	private fun restoreURt(ctx: BodyCtx, x: DoubleArray, uRtLocked: DoubleArray, lbPerm: DoubleArray, ubPerm: DoubleArray) {
		val rr = Array(ctx.kImu) { DoubleArray(9) }
		computeRRightAll(ctx, x, rr)
		val v3 = DoubleArray(3)
		for (e in ctx.svfEdgeP.indices) {
			val us = ctx.uEdgeOff[e]
			val off = us - ctx.uStart
			val ic = ctx.slotIdx[ctx.svfEdgeC[e]]
			if (ctx.svfEdgeP[e] == S_HEAD) {
				IkMath.mat3MulTransVec(rr[ic], 0, uRtLocked[off], uRtLocked[off + 1], uRtLocked[off + 2], v3, 0)
				for (d in 0 until 3) x[us + d] = v3[d].coerceIn(lbPerm[us + d], ubPerm[us + d])
			} else {
				val ip = ctx.slotIdx[sensorToImu(ctx.svfEdgeP[e])]
				IkMath.mat3MulTransVec(rr[ip], 0, uRtLocked[off], uRtLocked[off + 1], uRtLocked[off + 2], v3, 0)
				for (d in 0 until 3) x[us + d] = v3[d].coerceIn(lbPerm[us + d], ubPerm[us + d])
				IkMath.mat3MulTransVec(rr[ic], 0, uRtLocked[off + 3], uRtLocked[off + 4], uRtLocked[off + 5], v3, 0)
				for (d in 0 until 3) x[us + 3 + d] = v3[d].coerceIn(lbPerm[us + 3 + d], ubPerm[us + 3 + d])
			}
		}
	}

	private fun maxURtDiffMm(uA: DoubleArray, uB: DoubleArray): Double {
		var mx = 0.0
		var i = 0
		while (i + 2 < uA.size) {
			val dx = uA[i] - uB[i]
			val dy = uA[i + 1] - uB[i + 1]
			val dz = uA[i + 2] - uB[i + 2]
			val dMm = sqrt(dx * dx + dy * dy + dz * dz) * 1000.0
			if (dMm > mx) mx = dMm
			i += 3
		}
		return mx
	}

	private fun findSvfEdgeIdx(ctx: BodyCtx, pImu: Int, cImu: Int): Int {
		val pS = imuToSensor(pImu)
		for (e in ctx.svfEdgeP.indices) {
			if (ctx.svfEdgeP[e] == pS && ctx.svfEdgeC[e] == cImu) return e
		}
		return -1
	}

	private fun lbEdgeAnat(lbRes: CalibV34LowerBodySolver.Result, pImu: Int, cImu: Int): Pair<DoubleArray, DoubleArray>? = lbRes.uEdgesAnat[Pair(pImu, cImu)]

	private fun lbMByslot(lbRes: CalibV34LowerBodySolver.Result, slot: Int): DoubleArray? = when (slot) {
		IMU_HIP -> lbRes.mHip
		IMU_L_TH -> lbRes.mThL
		IMU_R_TH -> lbRes.mThR
		IMU_L_SH -> lbRes.mAnL
		IMU_R_SH -> lbRes.mAnR
		else -> null
	}

	private fun buildLbP1ScaleOverride(
		ctx: BodyCtx,
		knees: CalibV34KneeResult?,
		lbLocks: CalibV34LowerBodyLocks?,
	): DoubleArray {
		val ov = DoubleArray(ctx.svfEdgeP.size) { 1.0 }
		if (knees != null) {
			if (knees.left.available) {
				val e = findSvfEdgeIdx(ctx, IMU_L_TH, IMU_L_SH)
				if (e >= 0) ov[e] = 0.0
			}
			if (knees.right.available) {
				val e = findSvfEdgeIdx(ctx, IMU_R_TH, IMU_R_SH)
				if (e >= 0) ov[e] = 0.0
			}
		}
		if (lbLocks != null && lbLocks.mountLocked) {
			for ((pI, cI) in lbLocks.lockedEdges) {
				val e = findSvfEdgeIdx(ctx, pI, cI)
				if (e >= 0) ov[e] = 0.0
			}
		}
		return ov
	}

	private fun buildP2bSvfOverride(ctx: BodyCtx): DoubleArray {
		val n = ctx.svfEdgeP.size
		val ov = DoubleArray(n)
		for (e in 0 until n) {
			if (ctx.svfEdgeP[e] == S_HEAD && ctx.svfEdgeC[e] == IMU_CHEST) {
				ov[e] = 1.0
			}
		}
		return ov
	}

	private fun whpSosFiltFiltOnce(
		src: DoubleArray,
		srcOff: Int,
		m: Int,
		sos: DoubleArray,
		padlen: Int,
		dst: DoubleArray,
		dstOff: Int,
		ext: DoubleArray,
	) {
		val x0 = src[srcOff]
		val xLast = src[srcOff + m - 1]
		for (j in 0 until padlen) {
			ext[j] = 2.0 * x0 - src[srcOff + padlen - j]
		}
		System.arraycopy(src, srcOff, ext, padlen, m)
		for (j in 0 until padlen) {
			ext[padlen + m + j] = 2.0 * xLast - src[srcOff + m - 2 - j]
		}
		val extLen = m + 2 * padlen
		val b0 = sos[0]
		val b1 = sos[1]
		val b2 = sos[2]
		val a1 = sos[3]
		val a2 = sos[4]
		val zi0 = sos[5]
		val zi1 = sos[6]
		var z0 = zi0 * ext[0]
		var z1 = zi1 * ext[0]
		for (j in 0 until extLen) {
			val x = ext[j]
			val y = b0 * x + z0
			z0 = b1 * x - a1 * y + z1
			z1 = b2 * x - a2 * y
			if (abs(z0) < WHP_FTZ_EPS) z0 = 0.0
			if (abs(z1) < WHP_FTZ_EPS) z1 = 0.0
			ext[j] = y
		}
		z0 = zi0 * ext[extLen - 1]
		z1 = zi1 * ext[extLen - 1]
		for (j in extLen - 1 downTo 0) {
			val x = ext[j]
			val y = b0 * x + z0
			z0 = b1 * x - a1 * y + z1
			z1 = b2 * x - a2 * y
			if (abs(z0) < WHP_FTZ_EPS) z0 = 0.0
			if (abs(z1) < WHP_FTZ_EPS) z1 = 0.0
			if (j >= padlen && j < padlen + m) {
				dst[dstOff + (j - padlen)] = y
			}
		}
	}

	private fun whpApplySos2PassChunked(
		src: DoubleArray,
		ck: BooleanArray,
		sos: DoubleArray,
		wantPad: Int,
		dst: DoubleArray,
		extBuf: DoubleArray,
	) {
		val n = ck.size
		if (dst !== src) System.arraycopy(src, 0, dst, 0, n)
		var i = 0
		while (i < n) {
			if (!ck[i]) {
				i++
				continue
			}
			val s = i
			while (i < n && ck[i]) i++
			val m = i - s
			if (m < 12) continue
			val padlen = min(m - 1, wantPad)
			whpSosFiltFiltOnce(src, s, m, sos, padlen, dst, s, extBuf)
			whpSosFiltFiltOnce(dst, s, m, sos, padlen, dst, s, extBuf)
		}
	}

	private fun whpD2At(arr: DoubleArray, ck: BooleanArray, n: Int, g: Int, invDt2: Double): Double {
		// Exact 1-to-1 with r3_filter_bank.py:d2_uniform_chunked (3-point centered stencil + edge copy)
		val hasPrev = g > 0 && ck[g - 1]
		val hasNext = g + 1 < n && ck[g + 1]
		if (hasPrev && hasNext) {
			return (arr[g + 1] - 2.0 * arr[g] + arr[g - 1]) * invDt2
		}
		if (!hasPrev && g + 2 < n && ck[g + 1] && ck[g + 2]) {
			return (arr[g + 2] - 2.0 * arr[g + 1] + arr[g]) * invDt2
		}
		if (!hasNext && g >= 2 && ck[g - 1] && ck[g - 2]) {
			return (arr[g] - 2.0 * arr[g - 1] + arr[g - 2]) * invDt2
		}
		return 0.0
	}

	private fun whpFilterStrap45Candidates(
		ps: CalibV34PrecondSensor,
		rStand9: DoubleArray,
		candG: IntArray,
		okCand: BooleanArray,
		sos: DoubleArray,
		wantPad: Int,
		dtS: Double,
		src: DoubleArray,
		dst: DoubleArray,
		extBuf: DoubleArray,
		ck: BooleanArray,
	): Pair<DoubleArray, DoubleArray> {
		val n = ps.nGrid
		val nCand = candG.size
		val ktOut = DoubleArray(nCand * 9)
		val aOut = DoubleArray(nCand * 3)
		for (i in 0 until n) ck[i] = hasFlag(ps.flags, i, FLAG_CHUNK_OK)
		val invDt2 = 1.0 / (dtS * dtS)
		val m9 = DoubleArray(9)
		for (c in 0 until 9) {
			for (i in 0 until n) {
				val qx = ps.qx[i].toDouble()
				val qy = ps.qy[i].toDouble()
				val qz = ps.qz[i].toDouble()
				val qw = ps.qw[i].toDouble()
				val n2 = qx * qx + qy * qy + qz * qz + qw * qw
				if (n2.isFinite() && n2 > 1e-24) {
					val inv = 1.0 / sqrt(n2)
					IkMath.quatToMat3(qx * inv, qy * inv, qz * inv, qw * inv, m9, 0)
					src[i] = m9[c]
				} else {
					src[i] = Double.NaN
				}
			}
			whpApplySos2PassChunked(src, ck, sos, wantPad, dst, extBuf)
			val r = c / 3
			val k = c % 3
			for (p in 0 until nCand) {
				if (!okCand[p]) continue
				val d2 = whpD2At(dst, ck, n, candG[p], invDt2)
				if (!d2.isFinite()) {
					okCand[p] = false
					continue
				}
				val base = p * 9 + r * 3
				ktOut[base] += d2 * rStand9[k]
				ktOut[base + 1] += d2 * rStand9[3 + k]
				ktOut[base + 2] += d2 * rStand9[6 + k]
			}
		}
		for (p in 0 until nCand) {
			if (!okCand[p]) continue
			val base = p * 9
			for (t in 0 until 9) {
				if (!ktOut[base + t].isFinite()) {
					okCand[p] = false
					break
				}
			}
		}
		for (ax in 0 until 3) {
			val raw = if (ax == 0) {
				ps.vx
			} else if (ax == 1) {
				ps.vy
			} else {
				ps.vz
			}
			for (i in 0 until n) src[i] = raw[i].toDouble()
			whpApplySos2PassChunked(src, ck, sos, wantPad, dst, extBuf)
			for (p in 0 until nCand) {
				if (!okCand[p]) continue
				val v = dst[candG[p]]
				if (!v.isFinite()) {
					okCand[p] = false
					continue
				}
				aOut[p * 3 + ax] = v
			}
		}
		return Pair(ktOut, aOut)
	}

	private fun whpUniformFilterAt(
		vals: DoubleArray,
		idxObs: IntArray,
		nTot: Int,
		kWin: Int,
		pref: DoubleArray,
		out: DoubleArray,
	) {
		java.util.Arrays.fill(pref, 0.0)
		for (m in idxObs.indices) {
			pref[idxObs[m] + 1] += vals[m]
		}
		for (i in 1..nTot) pref[i] += pref[i - 1]
		val v0 = pref[1] - pref[0]
		val vLast = pref[nTot] - pref[nTot - 1]
		val half = kWin / 2
		val invK = 1.0 / kWin.toDouble()
		for (m in idxObs.indices) {
			val lo = idxObs[m] - half
			val hi = lo + kWin - 1
			val leftPad = if (lo < 0) -lo else 0
			val rightPad = if (hi >= nTot) hi - nTot + 1 else 0
			val loC = if (lo < 0) 0 else lo
			val hiC = if (hi >= nTot) nTot - 1 else hi
			val sumMid = if (hiC >= loC) pref[hiC + 1] - pref[loC] else 0.0
			out[m] = (leftPad * v0 + sumMid + rightPad * vLast) * invK
		}
	}

	private fun whpSlidingRmsEnv(
		sqObs: DoubleArray,
		idxObs: IntArray,
		nTot: Int,
		kWin: Int,
		den: DoubleArray,
		pref: DoubleArray,
		out: DoubleArray,
	) {
		whpUniformFilterAt(sqObs, idxObs, nTot, kWin, pref, out)
		for (m in out.indices) {
			val q = out[m] / den[m]
			out[m] = if (q > 0.0) sqrt(q) else 0.0
		}
	}

	private fun whpJacobiMinMaxEig(hSym: DoubleArray, n: Int, work: DoubleArray, outMinMax2: DoubleArray): Boolean {
		val nn = n * n
		for (i in 0 until nn) {
			val v = hSym[i]
			if (!v.isFinite()) return false
			work[i] = v
		}
		for (iter in 0 until 200) {
			var p = 0
			var q = 1
			var mx = 0.0
			for (i in 0 until n) {
				for (j in i + 1 until n) {
					val a = abs(work[i * n + j])
					if (a > mx) {
						mx = a
						p = i
						q = j
					}
				}
			}
			if (mx <= 1e-14) break
			val app = work[p * n + p]
			val aqq = work[q * n + q]
			val apq = work[p * n + q]
			val tau = (aqq - app) / (2.0 * apq)
			val t = if (tau >= 0.0) {
				1.0 / (tau + sqrt(1.0 + tau * tau))
			} else {
				-1.0 / (-tau + sqrt(1.0 + tau * tau))
			}
			val c = 1.0 / sqrt(1.0 + t * t)
			val s = t * c
			work[p * n + p] = app - t * apq
			work[q * n + q] = aqq + t * apq
			work[p * n + q] = 0.0
			work[q * n + p] = 0.0
			for (k in 0 until n) {
				if (k == p || k == q) continue
				val akp = work[k * n + p]
				val akq = work[k * n + q]
				val nkp = c * akp - s * akq
				val nkq = s * akp + c * akq
				work[k * n + p] = nkp
				work[p * n + k] = nkp
				work[k * n + q] = nkq
				work[q * n + k] = nkq
			}
		}
		var evMin = Double.POSITIVE_INFINITY
		var evMax = Double.NEGATIVE_INFINITY
		for (i in 0 until n) {
			val d = work[i * n + i]
			if (!d.isFinite()) return false
			if (d < evMin) evMin = d
			if (d > evMax) evMax = d
		}
		outMinMax2[0] = evMin
		outMinMax2[1] = evMax
		return true
	}

	private fun whpSolveLinear(a: DoubleArray, b: DoubleArray, n: Int, mat: DoubleArray, rhs: DoubleArray, out: DoubleArray): Boolean {
		System.arraycopy(a, 0, mat, 0, n * n)
		System.arraycopy(b, 0, rhs, 0, n)
		for (col in 0 until n) {
			var piv = col
			var mx = abs(mat[col * n + col])
			for (r in col + 1 until n) {
				val v = abs(mat[r * n + col])
				if (v > mx) {
					mx = v
					piv = r
				}
			}
			if (!mx.isFinite() || mx <= 1e-18) return false
			if (piv != col) {
				for (j in col until n) {
					val tmp = mat[col * n + j]
					mat[col * n + j] = mat[piv * n + j]
					mat[piv * n + j] = tmp
				}
				val rt = rhs[col]
				rhs[col] = rhs[piv]
				rhs[piv] = rt
			}
			val diag = mat[col * n + col]
			for (r in col + 1 until n) {
				val f = mat[r * n + col] / diag
				mat[r * n + col] = 0.0
				for (j in col + 1 until n) mat[r * n + j] -= f * mat[col * n + j]
				rhs[r] -= f * rhs[col]
			}
		}
		for (r in n - 1 downTo 0) {
			var s = rhs[r]
			for (j in r + 1 until n) s -= mat[r * n + j] * out[j]
			val v = s / mat[r * n + r]
			if (!v.isFinite()) return false
			out[r] = v
		}
		return true
	}

	private fun whpSolveC3dInitEdge(
		kH: DoubleArray,
		kSide: DoubleArray,
		bSide: DoubleArray,
		sw0: DoubleArray,
		n: Int,
	): DoubleArray? {
		if (n < WHP_CAUCHY_INIT_MIN_ROWS) return null
		val h6 = DoubleArray(36)
		val g6 = DoubleArray(6)
		val work6 = DoubleArray(36)
		val mat6 = DoubleArray(36)
		val rhs6 = DoubleArray(6)
		val ev2 = DoubleArray(2)
		val row6 = DoubleArray(6)
		val u = DoubleArray(6)
		val uNew = DoubleArray(6)
		val invC2 = 1.0 / (WHP_CAUCHY_INIT_C * WHP_CAUCHY_INIT_C)
		for (m in 0 until n) {
			val w = sw0[m] * sw0[m]
			val bOff = m * 3
			val kOff = m * 9
			for (r in 0 until 3) {
				val kr = kOff + r * 3
				row6[0] = kH[kr]
				row6[1] = kH[kr + 1]
				row6[2] = kH[kr + 2]
				row6[3] = -kSide[kr]
				row6[4] = -kSide[kr + 1]
				row6[5] = -kSide[kr + 2]
				val y = bSide[bOff + r]
				for (a in 0 until 6) {
					val wa = w * row6[a]
					g6[a] += wa * y
					for (b in a until 6) h6[a * 6 + b] += wa * row6[b]
				}
			}
		}
		for (a in 0 until 6) for (b in 0 until a) h6[a * 6 + b] = h6[b * 6 + a]
		if (!whpJacobiMinMaxEig(h6, 6, work6, ev2) || ev2[0] <= 1e-10) return null
		if (!whpSolveLinear(h6, g6, 6, mat6, rhs6, u)) return null
		for (it in 0 until WHP_CAUCHY_INIT_N_ITER) {
			java.util.Arrays.fill(h6, 0.0)
			java.util.Arrays.fill(g6, 0.0)
			for (m in 0 until n) {
				val bOff = m * 3
				val kOff = m * 9
				var rn2 = 0.0
				for (r in 0 until 3) {
					val kr = kOff + r * 3
					val rm = kH[kr] *
						u[0] +
						kH[kr + 1] *
						u[1] +
						kH[kr + 2] *
						u[2] -
						kSide[kr] *
						u[3] -
						kSide[kr + 1] *
						u[4] -
						kSide[kr + 2] *
						u[5] -
						bSide[bOff + r]
					rn2 += rm * rm
				}
				val w = (1.0 / (1.0 + rn2 * invC2)) * sw0[m] * sw0[m]
				for (r in 0 until 3) {
					val kr = kOff + r * 3
					row6[0] = kH[kr]
					row6[1] = kH[kr + 1]
					row6[2] = kH[kr + 2]
					row6[3] = -kSide[kr]
					row6[4] = -kSide[kr + 1]
					row6[5] = -kSide[kr + 2]
					val y = bSide[bOff + r]
					for (a in 0 until 6) {
						val wa = w * row6[a]
						g6[a] += wa * y
						for (b in a until 6) h6[a * 6 + b] += wa * row6[b]
					}
				}
			}
			for (a in 0 until 6) for (b in 0 until a) h6[a * 6 + b] = h6[b * 6 + a]
			if (!whpJacobiMinMaxEig(h6, 6, work6, ev2) || ev2[0] <= 1e-10) break
			if (!whpSolveLinear(h6, g6, 6, mat6, rhs6, uNew)) break
			var d2 = 0.0
			for (a in 0 until 6) {
				val d = uNew[a] - u[a]
				d2 += d * d
				u[a] = uNew[a]
			}
			if (sqrt(d2) < 1e-8) break
		}
		return u
	}

	private fun whpAccum10DofNormal(
		kH: DoubleArray,
		kL: DoubleArray,
		kR: DoubleArray,
		bL: DoubleArray,
		bR: DoubleArray,
		sw0: DoubleArray,
		wTuk: DoubleArray,
		n: Int,
		h10: DoubleArray,
		g10: DoubleArray,
	) {
		java.util.Arrays.fill(h10, 0.0)
		java.util.Arrays.fill(g10, 0.0)
		val rowL = DoubleArray(7)
		val rowR = DoubleArray(7)
		for (m in 0 until n) {
			val w = sw0[m] * sw0[m] * wTuk[m]
			if (w <= 0.0) continue
			val kOff = m * 9
			val bOff = m * 3
			for (r in 0 until 3) {
				val kr = kOff + r * 3
				val h0 = kH[kr]
				val h1 = kH[kr + 1]
				val h2 = kH[kr + 2]
				rowL[0] = h0
				rowL[1] = h1
				rowL[2] = h2
				rowL[3] = -h0
				rowL[4] = -kL[kr]
				rowL[5] = -kL[kr + 1]
				rowL[6] = -kL[kr + 2]
				val yL = bL[bOff + r]
				for (a in 0 until 7) {
					val wa = w * rowL[a]
					g10[a] += wa * yL
					for (b in a until 7) h10[a * 10 + b] += wa * rowL[b]
				}
				rowR[0] = h0
				rowR[1] = h1
				rowR[2] = h2
				rowR[3] = h0
				rowR[4] = -kR[kr]
				rowR[5] = -kR[kr + 1]
				rowR[6] = -kR[kr + 2]
				val yR = bR[bOff + r]
				for (a in 0 until 7) {
					val ca = WHP_R_COLS[a]
					val wa = w * rowR[a]
					g10[ca] += wa * yR
					for (b in a until 7) h10[ca * 10 + WHP_R_COLS[b]] += wa * rowR[b]
				}
			}
		}
		for (a in 0 until 10) for (b in 0 until a) h10[a * 10 + b] = h10[b * 10 + a]
	}

	private fun whpPercentile25(
		vals: DoubleArray,
		actB: BooleanArray,
		nActive: Int,
		nTotal: Int,
		sortBuf: DoubleArray,
	): Double {
		val len: Int
		if (nActive >= WHP_MIN_ACT_ROWS) {
			var p = 0
			for (m in 0 until nTotal) {
				if (actB[m]) sortBuf[p++] = vals[m]
			}
			len = p
		} else {
			System.arraycopy(vals, 0, sortBuf, 0, nTotal)
			len = nTotal
		}
		java.util.Arrays.sort(sortBuf, 0, len)
		val pos = 0.25 * (len - 1)
		val lo = pos.toInt()
		val hi = min(lo + 1, len - 1)
		return sortBuf[lo] + (pos - lo) * (sortBuf[hi] - sortBuf[lo])
	}

	/**
	 * Estimate bilateral symmetric hipsWidth = 2 * half_w on full-band 4.5 Hz butter2x2
	 * using exact Pass 1 headings/drift, uniform-grid 1.0 s sliding RMS residual envelope,
	 * p25(E_env) / kappa_25 scale on active rows, and Beaton-Tukey biweight IRLS.
	 * Port of r8_body_legs_solve.py:_estimate_hips_width_strap_score.
	 */
	private fun estimateHipsWidthStrapScore(
		ctx: BodyCtx,
		balance: CalibV34BalanceResult,
		xCur: DoubleArray,
		x0FallbackM: Double,
	): Double {
		val fbVal = x0FallbackM.coerceIn(
			CalibV34LowerBodySolver.HIPS_WIDTH_MIN_M,
			CalibV34LowerBodySolver.HIPS_WIDTH_MAX_M,
		)
		if (ctx.mS <= 0) return fbVal
		val eHL = findSvfEdgeIdx(ctx, IMU_HIP, IMU_L_TH)
		val eHR = findSvfEdgeIdx(ctx, IMU_HIP, IMU_R_TH)
		if (eHL < 0 || eHR < 0) return fbVal
		val iHp = ctx.slotIdx[IMU_HIP]
		val iL = ctx.slotIdx[IMU_L_TH]
		val iR = ctx.slotIdx[IMU_R_TH]
		if (iHp < 0 || iL < 0 || iR < 0) return fbVal
		val sHp = imuToSensor(IMU_HIP)
		val sL = imuToSensor(IMU_L_TH)
		val sR = imuToSensor(IMU_R_TH)
		val psHp = ctx.precond.sensors[sHp] ?: return fbVal
		val psL = ctx.precond.sensors[sL] ?: return fbVal
		val psR = ctx.precond.sensors[sR] ?: return fbVal
		val nTot = ctx.nGrid
		if (!psHp.present || !psL.present || !psR.present) return fbVal
		if (psHp.nGrid != nTot || psL.nGrid != nTot || psR.nGrid != nTot) return fbVal
		val mHp = balance.bandMasks[BAND_STRAP_4_2HZ][sHp] ?: return fbVal
		val mL = balance.bandMasks[BAND_STRAP_4_2HZ][sL] ?: return fbVal
		val mR = balance.bandMasks[BAND_STRAP_4_2HZ][sR] ?: return fbVal
		val obsL = ctx.edgeObsS[eHL]
		val obsR = ctx.edgeObsS[eHR]

		var nCand = 0
		for (k in 0 until ctx.mS) {
			if (!obsL[k] || !obsR[k] || ctx.sqrtWSOrig[k] <= 0.0) continue
			val g = ctx.idxS[k]
			if (hasFlag(mHp, g, FLAG_DERIV_OBS) &&
				hasFlag(mL, g, FLAG_DERIV_OBS) &&
				hasFlag(mR, g, FLAG_DERIV_OBS) &&
				hasFlag(psHp.flags, g, FLAG_CHUNK_OK) &&
				hasFlag(psL.flags, g, FLAG_CHUNK_OK) &&
				hasFlag(psR.flags, g, FLAG_CHUNK_OK)
			) {
				nCand++
			}
		}
		if (nCand < WHP_MIN_BILAT_ROWS) return fbVal

		val candG = IntArray(nCand)
		val candSw = DoubleArray(nCand)
		val invR5 = 1.0 / R5_SIGMA_MPS2
		var p = 0
		for (k in 0 until ctx.mS) {
			if (!obsL[k] || !obsR[k] || ctx.sqrtWSOrig[k] <= 0.0) continue
			val g = ctx.idxS[k]
			if (hasFlag(mHp, g, FLAG_DERIV_OBS) &&
				hasFlag(mL, g, FLAG_DERIV_OBS) &&
				hasFlag(mR, g, FLAG_DERIV_OBS) &&
				hasFlag(psHp.flags, g, FLAG_CHUNK_OK) &&
				hasFlag(psL.flags, g, FLAG_CHUNK_OK) &&
				hasFlag(psR.flags, g, FLAG_CHUNK_OK)
			) {
				candG[p] = g
				candSw[p] = ctx.sqrtWSOrig[k] * invR5
				p++
			}
		}

		val okCand = BooleanArray(nCand) { true }
		val sos = CalibV34Precond.buildSos(isButter = true, fcHz = WHP_LP_HZ, fsHz = 1.0 / ctx.dtS)
		val wantPad = max(12, (3.0 / (2.0 * Math.PI * WHP_LP_HZ) / ctx.dtS).roundToInt())
		val srcBuf = DoubleArray(nTot)
		val dstBuf = DoubleArray(nTot)
		val extBuf = DoubleArray(nTot + 2 * wantPad + 4)
		val ckBuf = BooleanArray(nTot)
		val (ktCandH, aCandH) = whpFilterStrap45Candidates(
			psHp, ctx.rStand[IMU_HIP], candG, okCand, sos, wantPad, ctx.dtS, srcBuf, dstBuf, extBuf, ckBuf,
		)
		val (ktCandL, aCandL) = whpFilterStrap45Candidates(
			psL, ctx.rStand[IMU_L_TH], candG, okCand, sos, wantPad, ctx.dtS, srcBuf, dstBuf, extBuf, ckBuf,
		)
		val (ktCandR, aCandR) = whpFilterStrap45Candidates(
			psR, ctx.rStand[IMU_R_TH], candG, okCand, sos, wantPad, ctx.dtS, srcBuf, dstBuf, extBuf, ckBuf,
		)

		var nBilat = 0
		for (i in 0 until nCand) if (okCand[i]) nBilat++
		if (nBilat < WHP_MIN_BILAT_ROWS) return fbVal

		val rr = Array(ctx.kImu) { DoubleArray(9) }
		computeRRightAll(ctx, xCur, rr)
		val kH = DoubleArray(nBilat * 9)
		val kL = DoubleArray(nBilat * 9)
		val kR = DoubleArray(nBilat * 9)
		val bL = DoubleArray(nBilat * 3)
		val bR = DoubleArray(nBilat * 3)
		val sw0 = DoubleArray(nBilat)
		val idxObs = IntArray(nBilat)
		val tmpIn = DoubleArray(9)
		val tmpRot = DoubleArray(9)
		val tmpOut = DoubleArray(9)
		var q = 0
		for (i in 0 until nCand) {
			if (!okCand[i]) continue
			val g = candG[i]
			val tS = g * ctx.dtS
			val angH = xCur[ctx.phiStart + iHp] - evalDriftAtT(ctx, iHp, tS, xCur)
			val angL = xCur[ctx.phiStart + iL] - evalDriftAtT(ctx, iL, tS, xCur)
			val angR = xCur[ctx.phiStart + iR] - evalDriftAtT(ctx, iR, tS, xCur)
			val cH = cos(angH)
			val sH = sin(angH)
			val cL = cos(angL)
			val sL = sin(angL)
			val cR = cos(angR)
			val sR = sin(angR)
			val kOff = i * 9
			val dOff = q * 9
			System.arraycopy(ktCandH, kOff, tmpIn, 0, 9)
			rotYMulMat3CosSin(cH, sH, tmpIn, tmpRot)
			IkMath.mat3Mul(tmpRot, 0, rr[iHp], 0, tmpOut, 0)
			System.arraycopy(tmpOut, 0, kH, dOff, 9)
			System.arraycopy(ktCandL, kOff, tmpIn, 0, 9)
			rotYMulMat3CosSin(cL, sL, tmpIn, tmpRot)
			IkMath.mat3Mul(tmpRot, 0, rr[iL], 0, tmpOut, 0)
			System.arraycopy(tmpOut, 0, kL, dOff, 9)
			System.arraycopy(ktCandR, kOff, tmpIn, 0, 9)
			rotYMulMat3CosSin(cR, sR, tmpIn, tmpRot)
			IkMath.mat3Mul(tmpRot, 0, rr[iR], 0, tmpOut, 0)
			System.arraycopy(tmpOut, 0, kR, dOff, 9)

			val aOff = i * 3
			val bOff = q * 3
			val aHx = cH * aCandH[aOff] + sH * aCandH[aOff + 2]
			val aHy = aCandH[aOff + 1]
			val aHz = -sH * aCandH[aOff] + cH * aCandH[aOff + 2]
			val aLx = cL * aCandL[aOff] + sL * aCandL[aOff + 2]
			val aLy = aCandL[aOff + 1]
			val aLz = -sL * aCandL[aOff] + cL * aCandL[aOff + 2]
			val aRx = cR * aCandR[aOff] + sR * aCandR[aOff + 2]
			val aRy = aCandR[aOff + 1]
			val aRz = -sR * aCandR[aOff] + cR * aCandR[aOff + 2]
			bL[bOff] = aLx - aHx
			bL[bOff + 1] = aLy - aHy
			bL[bOff + 2] = aLz - aHz
			bR[bOff] = aRx - aHx
			bR[bOff + 1] = aRy - aHy
			bR[bOff + 2] = aRz - aHz
			sw0[q] = candSw[i]
			idxObs[q] = g
			if (!sw0[q].isFinite()) return fbVal
			for (t in 0 until 9) {
				if (!kH[dOff + t].isFinite() || !kL[dOff + t].isFinite() || !kR[dOff + t].isFinite()) return fbVal
			}
			for (t in 0 until 3) {
				if (!bL[bOff + t].isFinite() || !bR[bOff + t].isFinite()) return fbVal
			}
			q++
		}

		val initL = whpSolveC3dInitEdge(kH, kL, bL, sw0, nBilat) ?: return fbVal
		val initR = whpSolveC3dInitEdge(kH, kR, bR, sw0, nBilat) ?: return fbVal
		var thCur = doubleArrayOf(
			0.5 * (initL[0] + initR[0]),
			0.5 * (initL[1] + initR[1]),
			0.5 * (initL[2] + initR[2]),
			0.5 * (initR[0] - initL[0]),
			initL[3], initL[4], initL[5],
			initR[3], initR[4], initR[5],
		)

		val kWin = max(5, (WHP_ENV_WIN_S / max(ctx.dtS, 1e-4)).roundToInt())
		val prefBuf = DoubleArray(nTot + 1)
		val ones = DoubleArray(nBilat) { 1.0 }
		val den = DoubleArray(nBilat)
		whpUniformFilterAt(ones, idxObs, nTot, kWin, prefBuf, den)
		for (m in 0 until nBilat) if (den[m] < 1e-6) den[m] = 1e-6
		val sqBuf = DoubleArray(nBilat)
		val envBuf = DoubleArray(nBilat)
		for (m in 0 until nBilat) {
			val bo = m * 3
			sqBuf[m] = 0.5 *
				(
					bL[bo] *
						bL[bo] +
						bL[bo + 1] *
						bL[bo + 1] +
						bL[bo + 2] *
						bL[bo + 2] +
						bR[bo] *
						bR[bo] +
						bR[bo + 1] *
						bR[bo + 1] +
						bR[bo + 2] *
						bR[bo + 2]
					)
		}
		whpSlidingRmsEnv(sqBuf, idxObs, nTot, kWin, den, prefBuf, envBuf)
		val actB = BooleanArray(nBilat)
		var nActive = 0
		for (m in 0 until nBilat) {
			if (envBuf[m] > WHP_ACT_THRESH_MPS2) {
				actB[m] = true
				nActive++
			}
		}

		val wTuk = DoubleArray(nBilat)
		val sortBuf = DoubleArray(nBilat)
		val h10 = DoubleArray(100)
		val g10 = DoubleArray(10)
		val work10 = DoubleArray(100)
		val mat10 = DoubleArray(100)
		val rhs10 = DoubleArray(10)
		val ev2 = DoubleArray(2)
		val thNew = DoubleArray(10)
		var kEff = WHP_TUKEY_K
		var hasHLast = false
		var condLast = 0.0
		var nEff = 0

		for (att in 0 until WHP_TUKEY_MAX_ATTEMPTS) {
			var thA = thCur.copyOf()
			var okAtt = true
			for (it in 0 until WHP_TUKEY_N_ITER) {
				val uM0 = thA[0]
				val uM1 = thA[1]
				val uM2 = thA[2]
				val hw = thA[3]
				val cL0 = thA[4]
				val cL1 = thA[5]
				val cL2 = thA[6]
				val cR0 = thA[7]
				val cR1 = thA[8]
				val cR2 = thA[9]
				for (m in 0 until nBilat) {
					val ko = m * 9
					val bo = m * 3
					var s2 = 0.0
					for (r in 0 until 3) {
						val kr = ko + r * 3
						val h0 = kH[kr]
						val h1 = kH[kr + 1]
						val h2 = kH[kr + 2]
						val rL = h0 *
							uM0 +
							h1 *
							uM1 +
							h2 *
							uM2 -
							h0 *
							hw -
							kL[kr] *
							cL0 -
							kL[kr + 1] *
							cL1 -
							kL[kr + 2] *
							cL2 -
							bL[bo + r]
						val rR = h0 *
							uM0 +
							h1 *
							uM1 +
							h2 *
							uM2 +
							h0 *
							hw -
							kR[kr] *
							cR0 -
							kR[kr + 1] *
							cR1 -
							kR[kr + 2] *
							cR2 -
							bR[bo + r]
						s2 += rL * rL + rR * rR
					}
					sqBuf[m] = 0.5 * s2
				}
				whpSlidingRmsEnv(sqBuf, idxObs, nTot, kWin, den, prefBuf, envBuf)
				val sLast = max(whpPercentile25(envBuf, actB, nActive, nBilat, sortBuf) / WHP_KAPPA_25, 1e-4)
				val cLast = max(kEff * sLast, WHP_TUKEY_SIG_FLOOR)
				val invC = 1.0 / max(cLast, 1e-12)
				var nPos = 0
				for (m in 0 until nBilat) {
					val uT = envBuf[m] * invC
					if (uT < 1.0) {
						val om = 1.0 - uT * uT
						wTuk[m] = om * om
						nPos++
					} else {
						wTuk[m] = 0.0
					}
				}
				if (nPos < WHP_MIN_TUKEY_POS) {
					okAtt = false
					break
				}
				whpAccum10DofNormal(kH, kL, kR, bL, bR, sw0, wTuk, nBilat, h10, g10)
				if (!whpJacobiMinMaxEig(h10, 10, work10, ev2) || ev2[0] <= 1e-10) {
					okAtt = false
					break
				}
				if (!whpSolveLinear(h10, g10, 10, mat10, rhs10, thNew)) {
					okAtt = false
					break
				}
				condLast = ev2[1] / ev2[0]
				hasHLast = true
				nEff = 0
				for (m in 0 until nBilat) if (wTuk[m] > 1e-3) nEff++
				var d2 = 0.0
				for (a in 0 until 10) {
					val d = thNew[a] - thA[a]
					d2 += d * d
					thA[a] = thNew[a]
				}
				if (sqrt(d2) < 1e-8) break
			}
			if (okAtt && condLast <= WHP_COND_MAX && nEff >= WHP_MIN_NEFF) {
				thCur = thA
				break
			}
			kEff *= WHP_TUKEY_RLX_MULT
			thCur = thA
		}

		if (!hasHLast) return fbVal
		for (a in 0 until 10) if (!thCur[a].isFinite()) return fbVal
		val normM = 2.0 * thCur[3]
		if (!normM.isFinite() ||
			normM < CalibV34LowerBodySolver.HIPS_WIDTH_MIN_M ||
			normM > CalibV34LowerBodySolver.HIPS_WIDTH_MAX_M
		) {
			return fbVal
		}
		return normM
	}

	private fun applyLbBoneLocks(
		ctx: BodyCtx,
		lbLocks: CalibV34LowerBodyLocks,
		lbPerm: DoubleArray,
		ubPerm: DoubleArray,
		xc: DoubleArray,
	) {
		if (ctx.lockCalBones) return
		val bs = ctx.bonesStart
		if (lbLocks.hipsWidthLocked &&
			lbLocks.hipsWidthM.isFinite() &&
			lbLocks.hipsWidthM in CalibV34LowerBodySolver.HIPS_WIDTH_MIN_M..CalibV34LowerBodySolver.HIPS_WIDTH_MAX_M
		) {
			val w = lbLocks.hipsWidthM
			lbPerm[bs + 5] = w
			ubPerm[bs + 5] = w
			xc[bs + 5] = w
		}
		if (lbLocks.upperLegLocked &&
			lbLocks.upperLegM.isFinite() &&
			lbLocks.upperLegM in CalibV34LowerBodySolver.UPPER_LEG_MIN_M..CalibV34LowerBodySolver.UPPER_LEG_MAX_M
		) {
			val ul = lbLocks.upperLegM
			lbPerm[bs + 6] = ul
			ubPerm[bs + 6] = ul
			xc[bs + 6] = ul
		}
		if (lbLocks.lowerLegLocked &&
			lbLocks.lowerLegRotM.isFinite() &&
			lbLocks.lowerLegRotM in CalibV34LowerBodySolver.LOWER_LEG_ROT_MIN_M..CalibV34LowerBodySolver.LOWER_LEG_ROT_MAX_M
		) {
			val ll = lbLocks.lowerLegRotM
			lbPerm[bs + 7] = ll
			ubPerm[bs + 7] = ll
			xc[bs + 7] = ll
		}
	}

	/**
	 * Apply locked lower-body state at `phiHipVal`: locks shared relative yaws for all 5 slots
	 * (HIP + L/R TH/SH), locks ONLY `M_hip` (HIP dy/dx/dz; P8 owns `M_th` and `M_an`), and
	 * writes exact anatomical-frame offsets for the 4 lower-body edges into `xc` / bounds.
	 */
	private fun applyLbStateAtPhiHip(
		ctx: BodyCtx,
		lbRes: CalibV34LowerBodySolver.Result,
		phiHipVal: Double,
		lbPerm: DoubleArray,
		ubPerm: DoubleArray,
		xc: DoubleArray,
	) {
		val locks = lbRes.locks
		if (!locks.mountLocked) return
		val dphiRel = locks.dphiRelRad ?: return
		val psi0V = xc[ctx.psi0Idx]
		val tmpY = DoubleArray(9)
		val tmpQ = DoubleArray(9)
		val tmpM = DoubleArray(9)
		val adx = DoubleArray(3)
		for (sl in locks.lockedYawSlots) {
			val iS = ctx.slotIdx[sl]
			if (iS < 0) continue
			xc[ctx.phiStart + iS] = IkMath.wrapRad(phiHipVal + dphiRel[sl])
			if (ctx.nFreeK > 0) {
				val b0 = ctx.driftStart + iS * ctx.nFreeK
				for (m in 0 until ctx.nFreeK) xc[b0 + m] = 0.0
			}
		}
		for (sl in locks.lockedSlots) {
			val iS = ctx.slotIdx[sl]
			if (iS < 0) continue
			val bMat = lbMByslot(lbRes, sl) ?: continue
			val phiS = IkMath.wrapRad(phiHipVal + dphiRel[sl])
			// Q_s = Ry(phi_s - psi0) @ (R_stand[s] @ M_s^T) matching r8_body_legs_solve.py:5416
			IkMath.mat3MulTransB(ctx.rStand[sl], 0, bMat, 0, tmpM, 0)
			IkMath.rotYMat3(phiS - psi0V, tmpY, 0)
			IkMath.mat3Mul(tmpY, 0, tmpM, 0, tmpQ, 0)
			CalibV34LegP8.decomposeRyExpDxz(tmpQ, adx)
			val dyS = IkMath.wrapRad(adx[0])
			val dxS = adx[1]
			val dzS = adx[2]
			val jDy = ctx.dyStart + iS
			val jDx = ctx.dxzStart + 2 * iS
			val jDz = jDx + 1
			xc[jDy] = dyS
			xc[jDx] = dxS
			xc[jDz] = dzS
			lbPerm[jDy] = min(lbPerm[jDy], dyS)
			ubPerm[jDy] = max(ubPerm[jDy], dyS)
			lbPerm[jDx] = min(lbPerm[jDx], dxS)
			ubPerm[jDx] = max(ubPerm[jDx], dxS)
			lbPerm[jDz] = min(lbPerm[jDz], dzS)
			ubPerm[jDz] = max(ubPerm[jDz], dzS)
		}
		for ((pI, cI) in locks.lockedEdges) {
			val e = findSvfEdgeIdx(ctx, pI, cI)
			if (e < 0) continue
			val uPair = lbEdgeAnat(lbRes, pI, cI) ?: continue
			val us = ctx.uEdgeOff[e]
			for (d in 0 until 3) {
				val vp = uPair.first[d]
				val vc = uPair.second[d]
				xc[us + d] = vp
				lbPerm[us + d] = min(lbPerm[us + d], vp)
				ubPerm[us + d] = max(ubPerm[us + d], vp)
				xc[us + 3 + d] = vc
				lbPerm[us + 3 + d] = min(lbPerm[us + 3 + d], vc)
				ubPerm[us + 3 + d] = max(ubPerm[us + 3 + d], vc)
			}
		}
	}

	private fun pinLbAndKneeP1(
		ctx: BodyCtx,
		lbLocks: CalibV34LowerBodyLocks?,
		knees: CalibV34KneeResult?,
		xc: DoubleArray,
	) {
		if (lbLocks != null && lbLocks.mountLocked) {
			for (sl in lbLocks.lockedYawSlots) {
				val iS = ctx.slotIdx[sl]
				if (iS < 0) continue
				val jPhi = ctx.phiStart + iS
				val vp = xc[jPhi]
				ctx.lb[jPhi] = vp
				ctx.ub[jPhi] = vp
				if (ctx.nFreeK > 0) {
					val b0 = ctx.driftStart + iS * ctx.nFreeK
					for (m in 0 until ctx.nFreeK) {
						xc[b0 + m] = 0.0
						ctx.lb[b0 + m] = 0.0
						ctx.ub[b0 + m] = 0.0
					}
				}
			}
			for (sl in lbLocks.lockedSlots) {
				val iS = ctx.slotIdx[sl]
				if (iS < 0) continue
				val jDy = ctx.dyStart + iS
				val jDx = ctx.dxzStart + 2 * iS
				val jDz = jDx + 1
				ctx.lb[jDy] = xc[jDy]
				ctx.ub[jDy] = xc[jDy]
				ctx.lb[jDx] = xc[jDx]
				ctx.ub[jDx] = xc[jDx]
				ctx.lb[jDz] = xc[jDz]
				ctx.ub[jDz] = xc[jDz]
			}
			for ((pI, cI) in lbLocks.lockedEdges) {
				val e = findSvfEdgeIdx(ctx, pI, cI)
				if (e < 0) continue
				val us = ctx.uEdgeOff[e]
				for (d in 0 until 6) {
					val v = xc[us + d]
					ctx.lb[us + d] = v
					ctx.ub[us + d] = v
				}
			}
			return
		}
		if (knees == null) return
		for (side in 0..1) {
			val ks = if (side == 0) knees.left else knees.right
			if (!ks.available) continue
			val th = if (side == 0) IMU_L_TH else IMU_R_TH
			val sh = if (side == 0) IMU_L_SH else IMU_R_SH
			val e = findSvfEdgeIdx(ctx, th, sh)
			val iSh = ctx.slotIdx[sh]
			if (e < 0 || iSh < 0) continue
			val us = ctx.uEdgeOff[e]
			for (d in 0 until 6) {
				val v = xc[us + d]
				ctx.lb[us + d] = v
				ctx.ub[us + d] = v
			}
			val jPhi = ctx.phiStart + iSh
			ctx.lb[jPhi] = xc[jPhi]
			ctx.ub[jPhi] = xc[jPhi]
			if (ctx.nFreeK > 0) {
				val b0 = ctx.driftStart + iSh * ctx.nFreeK
				for (m in 0 until ctx.nFreeK) {
					xc[b0 + m] = 0.0
					ctx.lb[b0 + m] = 0.0
					ctx.ub[b0 + m] = 0.0
				}
			}
		}
	}

	private fun syncKneeP1(
		ctx: BodyCtx,
		lbRes: CalibV34LowerBodySolver.Result?,
		knees: CalibV34KneeResult?,
		driftActive: BooleanArray,
		lbPerm: DoubleArray,
		ubPerm: DoubleArray,
		xc: DoubleArray,
	) {
		if (lbRes != null && lbRes.locks.mountLocked) {
			val iHp = ctx.slotIdx[IMU_HIP]
			if (iHp >= 0) applyLbStateAtPhiHip(ctx, lbRes, xc[ctx.phiStart + iHp], lbPerm, ubPerm, xc)
			return
		}
		if (knees == null) return
		val rr = Array(ctx.kImu) { DoubleArray(9) }
		for (side in 0..1) {
			val ks = if (side == 0) knees.left else knees.right
			if (!ks.available) continue
			val th = if (side == 0) IMU_L_TH else IMU_R_TH
			val sh = if (side == 0) IMU_L_SH else IMU_R_SH
			val iTh = ctx.slotIdx[th]
			val iSh = ctx.slotIdx[sh]
			if (iTh < 0 || iSh < 0) continue
			xc[ctx.phiStart + iSh] = IkMath.wrapRad(xc[ctx.phiStart + iTh] + ks.dphiRad)
			if (ctx.nFreeK > 0) {
				val bSh = ctx.driftStart + iSh * ctx.nFreeK
				val bTh = ctx.driftStart + iTh * ctx.nFreeK
				for (m in 0 until ctx.nFreeK) {
					xc[bSh + m] = if (driftActive[iTh]) xc[bTh + m] else 0.0
				}
			}
		}
		computeRRightAll(ctx, xc, rr)
		val vTmp = DoubleArray(3)
		val vOut = DoubleArray(3)
		for (side in 0..1) {
			val ks = if (side == 0) knees.left else knees.right
			if (!ks.available) continue
			val th = if (side == 0) IMU_L_TH else IMU_R_TH
			val sh = if (side == 0) IMU_L_SH else IMU_R_SH
			val e = findSvfEdgeIdx(ctx, th, sh)
			val iTh = ctx.slotIdx[th]
			val iSh = ctx.slotIdx[sh]
			if (e < 0 || iTh < 0 || iSh < 0) continue
			val us = ctx.uEdgeOff[e]
			IkMath.mat3MulVec(ctx.rStand[th], 0, ks.uThBoard[0], ks.uThBoard[1], ks.uThBoard[2], vTmp, 0)
			IkMath.mat3MulTransVec(rr[iTh], 0, vTmp[0], vTmp[1], vTmp[2], vOut, 0)
			for (d in 0 until 3) xc[us + d] = vOut[d].coerceIn(lbPerm[us + d], ubPerm[us + d])
			IkMath.mat3MulVec(ctx.rStand[sh], 0, ks.uAnBoard[0], ks.uAnBoard[1], ks.uAnBoard[2], vTmp, 0)
			IkMath.mat3MulTransVec(rr[iSh], 0, vTmp[0], vTmp[1], vTmp[2], vOut, 0)
			for (d in 0 until 3) xc[us + 3 + d] = vOut[d].coerceIn(lbPerm[us + 3 + d], ubPerm[us + 3 + d])
		}
	}

	private fun evalSharedPhiHipObj(
		apWx: DoubleArray,
		apWy: DoubleArray,
		apWz: DoubleArray,
		acRtX: DoubleArray,
		acRtY: DoubleArray,
		acRtZ: DoubleArray,
		wb: DoubleArray,
		invFsc2: Double,
		n: Int,
		phiTry: Double,
	): Double {
		val c = cos(phiTry)
		val s = sin(phiTry)
		var sum = 0.0
		for (i in 0 until n) {
			val ax = c * acRtX[i] + s * acRtZ[i]
			val az = -s * acRtX[i] + c * acRtZ[i]
			val rx = apWx[i] - ax
			val ry = apWy[i] - acRtY[i]
			val rz = apWz[i] - az
			sum += wb[i] * ln(1.0 + (rx * rx + ry * ry + rz * rz) * invFsc2)
		}
		return sum
	}

	private fun optimizeSharedPhiHip(
		ctx: BodyCtx,
		lbRes: CalibV34LowerBodySolver.Result,
		lbPerm: DoubleArray,
		ubPerm: DoubleArray,
		xc: DoubleArray,
	): Double {
		if (!lbRes.locks.mountLocked || ctx.mS <= 0) return 0.0
		var eConn = findSvfEdgeIdx(ctx, IMU_WAIST, IMU_HIP)
		var pImu = IMU_WAIST
		if (eConn < 0) {
			eConn = findSvfEdgeIdx(ctx, IMU_CHEST, IMU_HIP)
			pImu = IMU_CHEST
		}
		val iHp = ctx.slotIdx[IMU_HIP]
		val iP = ctx.slotIdx[pImu]
		if (eConn < 0 || iHp < 0 || iP < 0) {
			return if (iHp >= 0) xc[ctx.phiStart + iHp] else 0.0
		}
		val bsP = ctx.bodyBand.sensors[imuToSensor(pImu)] ?: return xc[ctx.phiStart + iHp]
		val bsC = ctx.bodyBand.sensors[imuToSensor(IMU_HIP)] ?: return xc[ctx.phiStart + iHp]
		val obs = ctx.edgeObsS[eConn]
		var nObs = 0
		for (k in 0 until ctx.mS) if (obs[k]) nObs++
		if (nObs == 0) return xc[ctx.phiStart + iHp]

		val rr = Array(ctx.kImu) { DoubleArray(9) }
		computeRRightAll(ctx, xc, rr)
		val us = ctx.uEdgeOff[eConn]
		val upRt = DoubleArray(3)
		val ucRt = DoubleArray(3)
		IkMath.mat3MulVec(rr[iP], 0, xc[us], xc[us + 1], xc[us + 2], upRt, 0)
		IkMath.mat3MulVec(rr[iHp], 0, xc[us + 3], xc[us + 4], xc[us + 5], ucRt, 0)
		val apWx = DoubleArray(nObs)
		val apWy = DoubleArray(nObs)
		val apWz = DoubleArray(nObs)
		val acRtX = DoubleArray(nObs)
		val acRtY = DoubleArray(nObs)
		val acRtZ = DoubleArray(nObs)
		val wb = DoubleArray(nObs)
		val tmp1 = DoubleArray(9)
		val ktP = DoubleArray(9)
		val ktC = DoubleArray(9)
		val bRow = DoubleArray(max(1, ctx.nFreeK))
		val wConst = ctx.sqrtWSUnifConst * ctx.sqrtWSUnifConst
		var p = 0
		for (k in 0 until ctx.mS) {
			if (!obs[k]) continue
			val g = ctx.idxS[k]
			val t = g * ctx.dtS
			computeKtAt(bsP, ctx.rStand[pImu], g, tmp1, ktP)
			computeKtAt(bsC, ctx.rStand[IMU_HIP], g, tmp1, ktC)
			val apX0 = bsP.ax[g].toDouble() + ktP[0] * upRt[0] + ktP[1] * upRt[1] + ktP[2] * upRt[2]
			val apY0 = bsP.ay[g].toDouble() + ktP[3] * upRt[0] + ktP[4] * upRt[1] + ktP[5] * upRt[2]
			val apZ0 = bsP.az[g].toDouble() + ktP[6] * upRt[0] + ktP[7] * upRt[1] + ktP[8] * upRt[2]
			val angP = xc[ctx.phiStart + iP] -
				if (ctx.nFreeK > 0) {
					evalDriftBasisRow(ctx, t, bRow)
					evalDriftDot(ctx, iP, xc, bRow)
				} else {
					0.0
				}
			val cp = cos(angP)
			val sp = sin(angP)
			apWx[p] = cp * apX0 + sp * apZ0
			apWy[p] = apY0
			apWz[p] = -sp * apX0 + cp * apZ0
			acRtX[p] = bsC.ax[g].toDouble() + ktC[0] * ucRt[0] + ktC[1] * ucRt[1] + ktC[2] * ucRt[2]
			acRtY[p] = bsC.ay[g].toDouble() + ktC[3] * ucRt[0] + ktC[4] * ucRt[1] + ktC[5] * ucRt[2]
			acRtZ[p] = bsC.az[g].toDouble() + ktC[6] * ucRt[0] + ktC[7] * ucRt[1] + ktC[8] * ucRt[2]
			wb[p] = wConst
			p++
		}
		val fSc = 2.5 * R5_SIGMA_MPS2
		val invFsc2 = 1.0 / (fSc * fSc)
		val phiCur = xc[ctx.phiStart + iHp]
		val curVal = evalSharedPhiHipObj(apWx, apWy, apWz, acRtX, acRtY, acRtZ, wb, invFsc2, nObs, phiCur)
		var bestG = phiCur
		var bestV = curVal
		for (gi in 0 until 36) {
			val ang = -kotlin.math.PI + gi * (2.0 * kotlin.math.PI / 36.0)
			val v = evalSharedPhiHipObj(apWx, apWy, apWz, acRtX, acRtY, acRtZ, wb, invFsc2, nObs, ang)
			if (v < bestV) {
				bestV = v
				bestG = ang
			}
		}
		// 1D golden-section refinement on [bestG - 0.25, bestG + 0.25]
		val invPhi = 0.6180339887498949
		var a = bestG - 0.25
		var b = bestG + 0.25
		var c = b - invPhi * (b - a)
		var d = a + invPhi * (b - a)
		var fc = evalSharedPhiHipObj(apWx, apWy, apWz, acRtX, acRtY, acRtZ, wb, invFsc2, nObs, c)
		var fd = evalSharedPhiHipObj(apWx, apWy, apWz, acRtX, acRtY, acRtZ, wb, invFsc2, nObs, d)
		for (it in 0 until 40) {
			if (b - a < 1e-7) break
			if (fc < fd) {
				b = d
				d = c
				fd = fc
				c = b - invPhi * (b - a)
				fc = evalSharedPhiHipObj(apWx, apWy, apWz, acRtX, acRtY, acRtZ, wb, invFsc2, nObs, c)
			} else {
				a = c
				c = d
				fc = fd
				d = a + invPhi * (b - a)
				fd = evalSharedPhiHipObj(apWx, apWy, apWz, acRtX, acRtY, acRtZ, wb, invFsc2, nObs, d)
			}
		}
		val phiBest = IkMath.wrapRad(0.5 * (a + b))
		val bestOpt = evalSharedPhiHipObj(apWx, apWy, apWz, acRtX, acRtY, acRtZ, wb, invFsc2, nObs, phiBest)
		if (bestOpt < curVal) {
			applyLbStateAtPhiHip(ctx, lbRes, phiBest, lbPerm, ubPerm, xc)
			return phiBest
		}
		return phiCur
	}

	private fun refreshLowerBodyWithP8(
		ctx: BodyCtx,
		precond: CalibV34PrecondResult,
		balance: CalibV34BalanceResult,
		regimes: CalibV34RegimesResult,
		segmentMask: CalibV34SegmentMask,
		knees: CalibV34KneeResult,
		xP2a: DoubleArray,
		lbPerm: DoubleArray,
		ubPerm: DoubleArray,
		uRtLocked: DoubleArray,
	): CalibV34LowerBodySolver.Result? {
		val legSlots = intArrayOf(IMU_L_TH, IMU_R_TH, IMU_L_SH, IMU_R_SH)
		for (sl in legSlots) {
			if (ctx.slotIdx[sl] < 0) return null
		}
		val rrP8 = Array(ctx.kImu) { DoubleArray(9) }
		computeRRightAll(ctx, xP2a, rrP8)
		val p8MBySlot = LinkedHashMap<Int, DoubleArray>(4)
		val tmp = DoubleArray(9)
		for (sl in legSlots) {
			val iS = ctx.slotIdx[sl]
			// (R_stand[s]^T @ rRight[s])^T == rRight[s]^T @ R_stand[s]
			val m = DoubleArray(9)
			IkMath.mat3MulTransA(ctx.rStand[sl], 0, rrP8[iS], 0, tmp, 0)
			for (r in 0 until 3) {
				for (c in 0 until 3) m[r * 3 + c] = tmp[c * 3 + r]
			}
			p8MBySlot[sl] = m
		}
		val lbRefreshed = CalibV34LowerBodySolver.runLowerBodyStages1To5(
			precond = precond,
			balance = balance,
			regimesIn = regimes,
			knees = knees,
			segmentMask = segmentMask,
			p8MBySlot = p8MBySlot,
		)
		val locks = lbRefreshed.locks
		ctx.lbLockedSlots = if (locks.mountLocked) locks.lockedSlots else IntArray(0)
		applyLbBoneLocks(ctx, locks, lbPerm, ubPerm, xP2a)
		if (locks.mountLocked) {
			val iHp = ctx.slotIdx[IMU_HIP]
			if (iHp >= 0) applyLbStateAtPhiHip(ctx, lbRefreshed, xP2a[ctx.phiStart + iHp], lbPerm, ubPerm, xP2a)
			// Refresh uRtLocked for the 4 locked lower-body edges so restoreURt preserves them identically.
			val rrAfter = Array(ctx.kImu) { DoubleArray(9) }
			computeRRightAll(ctx, xP2a, rrAfter)
			val v3 = DoubleArray(3)
			for ((pI, cI) in locks.lockedEdges) {
				val e = findSvfEdgeIdx(ctx, pI, cI)
				if (e < 0) continue
				val us = ctx.uEdgeOff[e]
				val off = us - ctx.uStart
				val ip = ctx.slotIdx[pI]
				val ic = ctx.slotIdx[cI]
				if (ip < 0 || ic < 0) continue
				IkMath.mat3MulVec(rrAfter[ip], 0, xP2a[us], xP2a[us + 1], xP2a[us + 2], v3, 0)
				uRtLocked[off] = v3[0]
				uRtLocked[off + 1] = v3[1]
				uRtLocked[off + 2] = v3[2]
				IkMath.mat3MulVec(rrAfter[ic], 0, xP2a[us + 3], xP2a[us + 4], xP2a[us + 5], v3, 0)
				uRtLocked[off + 3] = v3[0]
				uRtLocked[off + 4] = v3[1]
				uRtLocked[off + 5] = v3[2]
			}
		}
		return lbRefreshed
	}

	private fun solveDecoupledV32(
		ctx: BodyCtx,
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		segmentMask: CalibV34SegmentMask,
		maxNfev: Int,
		initState: CalibV34BodyResult?,
		initSnap: SolvedSnapshot?,
		pinInitFl0: Boolean,
	): SolveOutcome {
		val lbPerm = ctx.lb.copyOf()
		val ubPerm = ctx.ub.copyOf()
		var xCur = DoubleArray(ctx.nParams) { ctx.x0[it].coerceIn(lbPerm[it], ubPerm[it]) }
		val x0WhpFallback = if (!ctx.lockCalBones) xCur[ctx.bonesStart + 5] else ctx.initBones[BONE_HIPS_WIDTH]
		for (i in 0 until ctx.kImu) {
			val s = ctx.activeImus[i]
			if (s == IMU_CHEST || s == IMU_WAIST || s == IMU_HIP) {
				xCur[ctx.dxzStart + 2 * i] = 0.0
				xCur[ctx.dxzStart + 2 * i + 1] = 0.0
			}
		}
		var totalNfev = 0
		var driftGate = DriftGateReport(
			BooleanArray(ctx.kImu),
			DoubleArray(ctx.kImu),
			DoubleArray(ctx.kImu),
			DoubleArray(ctx.kImu),
		)
		var pinPhiCh = false
		var p8Last: CalibV34P8Result? = null
		var kneesRes: CalibV34KneeResult? = null
		var lbRes: CalibV34LowerBodySolver.Result? = null
		val floorEnforcedZero = false
		var floorStatus = if (ctx.mode == "auto_mount") "FREE_FLOOR_AM" else "FLOOR_OK"
		var floorHeightWarning = false
		var suggestedFloorOffsetM: Double? = null
		var rawYFloorM = xCur[ctx.yFloorIdx]
		var freeEyeHeightM = eyeHeightFromBones(ctx.initBones)

		// Stage 0: standalone 10 Hz knee hinge offset solve + decoupled Stages 1-5 lower-body solver
		if (ctx.enableLowerBodySolver && ctx.hasLegL && ctx.hasLegR) {
			val iLTh = ctx.slotIdx[IMU_L_TH]
			val iLSh = ctx.slotIdx[IMU_L_SH]
			val iRTh = ctx.slotIdx[IMU_R_TH]
			val iRSh = ctx.slotIdx[IMU_R_SH]
			val dphi0L = if (iLTh >= 0 && iLSh >= 0) xCur[ctx.phiStart + iLSh] - xCur[ctx.phiStart + iLTh] else 0.0
			val dphi0R = if (iRTh >= 0 && iRSh >= 0) xCur[ctx.phiStart + iRSh] - xCur[ctx.phiStart + iRTh] else 0.0
			val kn = CalibV34KneeSolver.solveBoth(precond, balance, dphi0L, dphi0R)
			kneesRes = kn
			val lb0 = CalibV34LowerBodySolver.runLowerBodyStages1To5(
				precond = precond,
				balance = balance,
				regimesIn = regimes,
				knees = kn,
				segmentMask = segmentMask,
			)
			lbRes = lb0
			ctx.lbLockedSlots = if (lb0.locks.mountLocked) lb0.locks.lockedSlots else IntArray(0)
			applyLbBoneLocks(ctx, lb0.locks, lbPerm, ubPerm, xCur)
			if (lb0.locks.mountLocked) {
				val iHp = ctx.slotIdx[IMU_HIP]
				if (iHp >= 0) applyLbStateAtPhiHip(ctx, lb0, xCur[ctx.phiStart + iHp], lbPerm, ubPerm, xCur)
			}
		}

		try {
			for (cycle in 0 until DECOUPLED_MAX_PASSES) {
				val xPrev = xCur.copyOf()
				val uPrev = captureURt(ctx, xPrev)

				// Pass A1: p1_heading (uniform SVF + PRIOR_U_ISO + PRIOR_DRIFT + hc_yaw_obs + drift gate)
				setPassScales(ctx.scales, SUB_P1_HEADING)
				ctx.svfEdgeScaleOverride = buildLbP1ScaleOverride(ctx, kneesRes, lbRes?.locks)
				ctx.useUniformSvfW = true
				ctx.effChRotScale = true
				ctx.wLBal = ctx.wLBalOrig
				var xP1 = xCur.copyOf()
				if (cycle == 0) {
					for (j in ctx.driftStart until ctx.driftEnd) xP1[j] = 0.0
					val hcInfo0 = computeHcYawInfo(ctx, xP1)
					ctx.p1HcYawInfo = hcInfo0
					pinPhiCh = (hcInfo0 < P1_MIN_HC_YAW_INFO)
					applyV32Pins(ctx, lbPerm, ubPerm, xP1, SUB_P1_HEADING, BooleanArray(ctx.kImu), pinPhiCh, false)
					pinLbAndKneeP1(ctx, lbRes?.locks, kneesRes, xP1)
					val (x1, nf1) = solveTwoStage(ctx, xP1, maxNfev)
					xP1 = x1
					totalNfev += nf1
					val lbCur0 = lbRes
					if (lbCur0 != null && lbCur0.locks.mountLocked) {
						optimizeSharedPhiHip(ctx, lbCur0, lbPerm, ubPerm, xP1)
						applyV32Pins(ctx, lbPerm, ubPerm, xP1, SUB_P1_HEADING, BooleanArray(ctx.kImu), pinPhiCh, false)
						pinLbAndKneeP1(ctx, lbCur0.locks, kneesRes, xP1)
						val (x1b, nf1b) = solveTwoStage(ctx, xP1, max(20, maxNfev / 2))
						xP1 = x1b
						totalNfev += nf1b
					}
					val hcInfoPost = computeHcYawInfo(ctx, xP1)
					ctx.p1HcYawInfo = hcInfoPost
					pinPhiCh = pinPhiCh || (hcInfoPost < P1_MIN_HC_YAW_INFO)
					ctx.hcYawObs = !pinPhiCh
					driftGate = computeSvfDriftGate(ctx, xP1, lbPerm, ubPerm)
					val lbLocksGate = lbRes?.locks
					if (lbLocksGate != null && lbLocksGate.mountLocked) {
						for (slLb in lbLocksGate.lockedYawSlots) {
							val iLb = ctx.slotIdx[slLb]
							if (iLb >= 0) {
								driftGate.active[iLb] = false
								if (ctx.nFreeK > 0) {
									val b0 = ctx.driftStart + iLb * ctx.nFreeK
									for (m in 0 until ctx.nFreeK) xP1[b0 + m] = 0.0
								}
							}
						}
					}
					val knGate = kneesRes
					if (knGate != null) {
						if (knGate.left.available && ctx.slotIdx[IMU_L_SH] >= 0) {
							val iSh = ctx.slotIdx[IMU_L_SH]
							driftGate.active[iSh] = false
							if (ctx.nFreeK > 0) {
								val b0 = ctx.driftStart + iSh * ctx.nFreeK
								for (m in 0 until ctx.nFreeK) xP1[b0 + m] = 0.0
							}
						}
						if (knGate.right.available && ctx.slotIdx[IMU_R_SH] >= 0) {
							val iSh = ctx.slotIdx[IMU_R_SH]
							driftGate.active[iSh] = false
							if (ctx.nFreeK > 0) {
								val b0 = ctx.driftStart + iSh * ctx.nFreeK
								for (m in 0 until ctx.nFreeK) xP1[b0 + m] = 0.0
							}
						}
					}
					if (pinPhiCh && ctx.slotIdx[IMU_CHEST] >= 0) {
						val iCh = ctx.slotIdx[IMU_CHEST]
						driftGate.active[iCh] = false
						if (ctx.nFreeK > 0) {
							val bCh = ctx.driftStart + iCh * ctx.nFreeK
							for (m in 0 until ctx.nFreeK) xP1[bCh + m] = 0.0
						}
					}
					var anyDrift = false
					for (a in driftGate.active) {
						if (a) {
							anyDrift = true
							break
						}
					}
					if (anyDrift) {
						applyV32Pins(ctx, lbPerm, ubPerm, xP1, SUB_P1_HEADING, driftGate.active, pinPhiCh, false)
						pinLbAndKneeP1(ctx, lbRes?.locks, kneesRes, xP1)
						val (x1d, nf1d) = solveTwoStage(ctx, xP1, maxNfev)
						xP1 = x1d
						totalNfev += nf1d
					}
				} else {
					applyV32Pins(ctx, lbPerm, ubPerm, xP1, SUB_P1_HEADING, driftGate.active, pinPhiCh, false)
					pinLbAndKneeP1(ctx, lbRes?.locks, kneesRes, xP1)
					updateFrozenWeights(ctx, xP1)
					val (x1b, nf1b) = runBoxedLm(ctx, xP1, LOSS_CAUCHY, 2.5, max(10, maxNfev / 2), 1e-9, 1e-8, DEFAULT_GTOL)
					xP1 = x1b
					totalNfev += nf1b
				}
				syncKneeP1(ctx, lbRes, kneesRes, driftGate.active, lbPerm, ubPerm, xP1)
				ctx.svfEdgeScaleOverride = null

				val uP1 = captureURt(ctx, xP1)
				if (cycle >= 1) {
					var maxDPhi = 0.0
					for (i in 0 until ctx.kImu) {
						val d = abs(IkMath.wrapRad(xP1[ctx.phiStart + i] - xPrev[ctx.phiStart + i])) * RAD_TO_DEG
						if (d > maxDPhi) maxDPhi = d
					}
					val maxDU = maxURtDiffMm(uPrev, uP1)
					if (maxDPhi <= V32_PHI_TOL_DEG && maxDU <= V32_U_TOL_MM) {
						xCur = xP1
						break
					}
				}

				// Pass B1: p2a_torso (b2_w_cap = 2.5, gravity-locked torso tilt, PT_twist + PT_sag + PT_whinge)
				val xP2a = xP1.copyOf()
				val uRtLocked = captureURt(ctx, xP2a)
				setPassScales(ctx.scales, SUB_P2A_TORSO)
				ctx.useUniformSvfW = false
				ctx.wLBal = makeCappedLowerWeights(ctx, B2_W_CAP)
				applyV32Pins(ctx, lbPerm, ubPerm, xP2a, SUB_P2A_TORSO, driftGate.active, false, false)
				val (xTorso, nfT) = solveTwoStage(ctx, xP2a, maxNfev)
				totalNfev += nfT
				System.arraycopy(xTorso, 0, xP2a, 0, ctx.nParams)
				restoreURt(ctx, xP2a, uRtLocked, lbPerm, ubPerm)
				ctx.wLBal = ctx.wLBalOrig

				// Pass B2: P8 3D SO(3) leg mounts (Untwist + Refit intact for M_th & M_an)
				val phiAll = DoubleArray(NUM_IMU)
				val tDy = DoubleArray(NUM_IMU)
				val tDx = DoubleArray(NUM_IMU)
				val tDz = DoubleArray(NUM_IMU)
				for (i in 0 until ctx.kImu) {
					val s = ctx.activeImus[i]
					phiAll[s] = xP2a[ctx.phiStart + i]
					if (s == IMU_CHEST || s == IMU_WAIST || s == IMU_HIP) {
						tDy[s] = xP2a[ctx.dyStart + i]
						tDx[s] = xP2a[ctx.dxzStart + 2 * i]
						tDz[s] = xP2a[ctx.dxzStart + 2 * i + 1]
					}
				}
				val xSnapForDrift = xP2a.copyOf()
				val p8Res = CalibV34LegP8.solveLegMounts(
					precond = precond,
					regimes = regimes,
					balance = balance,
					segmentMask = segmentMask,
					rStand = ctx.rStand,
					phiRad = phiAll,
					psi0Rad = xP2a[ctx.psi0Idx],
					torsoDyRad = tDy,
					torsoDxRad = tDx,
					torsoDzRad = tDz,
					driftEval = { imuSlot, tS ->
						val iS = ctx.slotIdx[imuSlot]
						if (iS >= 0) evalDriftAtT(ctx, iS, tS, xSnapForDrift) else 0.0
					},
				)
				p8Last = p8Res
				for ((imuSlot, mnt) in p8Res.slots) {
					val iS = ctx.slotIdx[imuSlot]
					if (iS < 0) continue
					val dxRaw = mnt.dxRad
					val dzRaw = mnt.dzRad
					val dxC = dxRaw.coerceIn(lbPerm[ctx.dxzStart + 2 * iS], ubPerm[ctx.dxzStart + 2 * iS])
					val dzC = dzRaw.coerceIn(lbPerm[ctx.dxzStart + 2 * iS + 1], ubPerm[ctx.dxzStart + 2 * iS + 1])
					val alphaUse = if (dxC != dxRaw || dzC != dzRaw) {
						CalibV34LegP8.clipRefitAlpha(mnt.mMat3, dxC, dzC)
					} else {
						mnt.alphaRad
					}
					xP2a[ctx.dxzStart + 2 * iS] = dxC
					xP2a[ctx.dxzStart + 2 * iS + 1] = dzC
					xP2a[ctx.dyStart + iS] = IkMath.wrapRad(alphaUse).coerceIn(lbPerm[ctx.dyStart + iS], ubPerm[ctx.dyStart + iS])
				}
				val knRefresh = kneesRes
				if (ctx.enableLowerBodySolver && knRefresh != null) {
					val lbRef = refreshLowerBodyWithP8(
						ctx, precond, balance, regimes, segmentMask, knRefresh, xP2a, lbPerm, ubPerm, uRtLocked,
					)
					if (lbRef != null) lbRes = lbRef
				}
				restoreURt(ctx, xP2a, uRtLocked, lbPerm, ubPerm)

				// Pass C1: SINGLE origin-invariant free-floor solve (never pin y_floor = 0)
				val lbBoneCur = lbRes?.locks
				if (lbBoneCur != null) applyLbBoneLocks(ctx, lbBoneCur, lbPerm, ubPerm, xP2a)
				if (!ctx.lockCalBones &&
					(
						lbBoneCur == null ||
							!lbBoneCur.hipsWidthLocked ||
							!lbBoneCur.hipsWidthM.isFinite() ||
							lbBoneCur.hipsWidthM !in CalibV34LowerBodySolver.HIPS_WIDTH_MIN_M..CalibV34LowerBodySolver.HIPS_WIDTH_MAX_M
						)
				) {
					val wHpUse = estimateHipsWidthStrapScore(ctx, balance, xP2a, x0WhpFallback)
					val bs = ctx.bonesStart
					lbPerm[bs + 5] = wHpUse
					ubPerm[bs + 5] = wHpUse
					xP2a[bs + 5] = wHpUse
				}
				setPassScales(ctx.scales, SUB_P2B_BONES)
				ctx.useUniformSvfW = true
				ctx.effChRotScale = false
				ctx.wLBal = ctx.wLBalOrig
				var xP2b = xP2a.copyOf()
				applyV32Pins(ctx, lbPerm, ubPerm, xP2b, SUB_P2B_BONES, driftGate.active, false, false)
				ctx.svfEdgeScaleOverride = buildP2bSvfOverride(ctx)
				try {
					val (xb, nfb) = solveTwoStage(ctx, xP2b, maxNfev)
					xP2b = xb
					totalNfev += nfb
				} finally {
					ctx.svfEdgeScaleOverride = null
				}

				xCur = xP2b
				if (ctx.lockCalBones) break
				if (cycle >= 1 && ctx.nBones > 0) {
					var maxDBoneMm = 0.0
					for (j in ctx.bonesStart until ctx.bonesStart + ctx.nBones) {
						val dm = abs(xCur[j] - xPrev[j]) * 1000.0
						if (dm > maxDBoneMm) maxDBoneMm = dm
					}
					if (maxDBoneMm <= V32_L_TOL_MM) break
				}
			}

			// Read-only post-convergence floor check (origin-invariant free floor)
			rawYFloorM = xCur[ctx.yFloorIdx]
			freeEyeHeightM = eyeHeightFromBones(extractBonesArray(ctx, xCur))
			if (!ctx.lockCalBones) {
				if (abs(rawYFloorM - ctx.yFloorHintM) >= FLOOR_WARN_THRESH_M) {
					floorStatus = "FLOOR_HEIGHT_SUSPECT"
					floorHeightWarning = true
					suggestedFloorOffsetM = rawYFloorM - ctx.yFloorHintM
				} else {
					floorStatus = "FLOOR_OK"
					floorHeightWarning = false
					suggestedFloorOffsetM = 0.0
				}
			} else {
				floorStatus = "FREE_FLOOR_AM"
				floorHeightWarning = false
				suggestedFloorOffsetM = 0.0
			}
		} finally {
			ctx.svfEdgeScaleOverride = null
			ctx.lbLockedSlots = IntArray(0)
			ctx.lb = lbPerm.copyOf()
			ctx.ub = ubPerm.copyOf()
			setFullContext(ctx)
		}

		return SolveOutcome(
			xOpt = xCur,
			totalNfev = totalNfev,
			driftGate = driftGate,
			p8Result = p8Last,
			rawYFloorM = rawYFloorM,
			freeEyeHeightM = freeEyeHeightM,
			floorEnforcedZero = floorEnforcedZero,
			floorStatus = floorStatus,
			kneeResult = kneesRes,
			lowerBodyLocks = lbRes?.locks,
			floorHeightWarning = floorHeightWarning,
			suggestedFloorOffsetM = suggestedFloorOffsetM,
		)
	}

	private fun extractBonesArray(ctx: BodyCtx, x: DoubleArray): DoubleArray {
		val b = ctx.initBones.copyOf()
		val u = DoubleArray(10)
		unpackBones(ctx, x, u)
		if (!ctx.lockCalBones) {
			b[BONE_HEAD] = u[0]
			b[BONE_NECK] = u[1]
			b[BONE_UPPER_CHEST] = 0.5 * u[2]
			b[BONE_CHEST] = 0.5 * u[2]
			b[BONE_WAIST] = u[3]
			b[BONE_HIP] = u[4]
			b[BONE_HIPS_WIDTH] = u[5]
			b[BONE_UPPER_LEG] = u[6]
			b[BONE_LOWER_LEG] = u[7] + u[8]
			val hEye = eyeHeightFromBones(b)
			b[BONE_SHOULDERS_WIDTH] = 0.220 * hEye
			b[BONE_SHOULDERS_DISTANCE] = 0.052 * hEye
			b[BONE_UPPER_ARM] = 0.168 * hEye
			b[BONE_LOWER_ARM] = 0.158 * hEye
		}
		return b
	}

	private fun buildBodyResult(
		ctx: BodyCtx,
		outcome: SolveOutcome,
		exportChannelResiduals: Boolean,
		wallS: Double,
	): CalibV34BodyResult {
		val x = outcome.xOpt
		val u10 = DoubleArray(10)
		unpackBones(ctx, x, u10)
		val bonesM = extractBonesArray(ctx, x)
		val eyeHeightM = eyeHeightFromBones(bonesM)

		val phiRad = DoubleArray(NUM_IMU)
		val dyRad = DoubleArray(NUM_IMU)
		val dxRad = DoubleArray(NUM_IMU)
		val dzRad = DoubleArray(NUM_IMU)
		val driftCoeffs = Array(NUM_IMU) { DoubleArray(ctx.nFreeK) }
		val driftActive = BooleanArray(NUM_IMU)
		val driftMaxSpanDeg = DoubleArray(NUM_IMU)
		val endDriftRad = DoubleArray(NUM_IMU)
		val driftGateHRatio = DoubleArray(NUM_IMU)
		val driftGateDc = DoubleArray(NUM_IMU)
		val driftGateEstSpan = DoubleArray(NUM_IMU)

		val nKnots = ctx.knotT.size
		for (i in 0 until ctx.kImu) {
			val s = ctx.activeImus[i]
			phiRad[s] = IkMath.wrapRad(x[ctx.phiStart + i])
			dyRad[s] = IkMath.wrapRad(x[ctx.dyStart + i])
			dxRad[s] = x[ctx.dxzStart + 2 * i]
			dzRad[s] = x[ctx.dxzStart + 2 * i + 1]
			driftActive[s] = outcome.driftGate.active[i]
			driftGateHRatio[s] = outcome.driftGate.hRatio[i]
			driftGateDc[s] = outcome.driftGate.dC[i]
			driftGateEstSpan[s] = outcome.driftGate.estSpanDeg[i]
			if (ctx.nFreeK > 0) {
				val base = ctx.driftStart + i * ctx.nFreeK
				System.arraycopy(x, base, driftCoeffs[s], 0, ctx.nFreeK)
				val fullC = DoubleArray(nKnots)
				if (ctx.effDriftMode == "linear" && ctx.nFreeK == 1) {
					val rRps = x[base]
					for (k in 0 until nKnots) fullC[k] = rRps * (ctx.knotT[k] - ctx.t0S)
				} else if (ctx.effDriftMode == "spline_t0") {
					var refShift = 0.0
					for (c in 0 until ctx.nFreeK) {
						fullC[ctx.freeCols[c]] = x[base + c]
						refShift += ctx.bRefDrift[c] * x[base + c]
					}
					for (k in 0 until nKnots) fullC[k] -= refShift
				}
				var mn = Double.POSITIVE_INFINITY
				var mx = Double.NEGATIVE_INFINITY
				for (v in fullC) {
					if (v < mn) mn = v
					if (v > mx) mx = v
				}
				driftMaxSpanDeg[s] = if (mn.isFinite() && mx.isFinite()) (mx - mn) * RAD_TO_DEG else 0.0
				endDriftRad[s] = if (driftActive[s] && fullC.isNotEmpty()) fullC[fullC.size - 1] else 0.0
			}
		}

		val rr = Array(ctx.kImu) { DoubleArray(9) }
		computeRRightAll(ctx, x, rr)
		val uB = Array(NUM_IMU) { DoubleArray(3) }
		val uRt = Array(NUM_IMU) { DoubleArray(3) }
		for (e in ctx.svfEdgeP.indices) {
			val cImu = ctx.svfEdgeC[e]
			val ic = ctx.slotIdx[cImu]
			val off = if (ctx.svfEdgeP[e] == S_HEAD) ctx.uEdgeOff[e] else ctx.uEdgeOff[e] + 3
			uB[cImu][0] = x[off]
			uB[cImu][1] = x[off + 1]
			uB[cImu][2] = x[off + 2]
			IkMath.mat3MulVec(rr[ic], 0, x[off], x[off + 1], x[off + 2], uRt[cImu], 0)
		}

		val metrics = computeBodyExportMetrics(ctx, x, exportChannelResiduals)
		val w6t = if (ctx.w6tIdx >= 0) x[ctx.w6tIdx] else 0.68

		val res = CalibV34BodyResult(
			mode = ctx.mode,
			activeImus = ctx.activeImus.copyOf(),
			psiBody0Rad = IkMath.wrapRad(x[ctx.psi0Idx]),
			phiRad = phiRad,
			dyRad = dyRad,
			dxRad = dxRad,
			dzRad = dzRad,
			uRt = uRt,
			uB = uB,
			bonesM = bonesM,
			footShiftM = u10[9],
			hAnkM = u10[8],
			eyeHeightM = eyeHeightM,
			yFloorM = x[ctx.yFloorIdx],
			rawYFloorM = outcome.rawYFloorM,
			floorStatus = outcome.floorStatus,
			hcYawObs = ctx.hcYawObs,
			hcYawInfo = ctx.p1HcYawInfo,
			driftMode = ctx.effDriftMode,
			knotT = ctx.knotT.copyOf(),
			driftCoeffs = driftCoeffs,
			driftActive = driftActive,
			driftMaxSpanDeg = driftMaxSpanDeg,
			driftGateHRatio = driftGateHRatio,
			driftGateDc = driftGateDc,
			driftGateEstSpanDeg = driftGateEstSpan,
			rStand = Array(NUM_IMU) { ctx.rStand[it].copyOf() },
			p8Result = outcome.p8Result,
			channelResiduals = metrics.channelResiduals,
			nfev = outcome.totalNfev,
			wallS = wallS,
			endDriftRad = endDriftRad,
			w6t = w6t,
			footSlideOldCm = metrics.footSlideOldCm,
			footSlideNewCm = metrics.footSlideNewCm,
			chi2PerDof = metrics.chi2PerDof,
			r8HeadTauMode = ctx.headOpticalLeadMode,
			r8HcTauS = ctx.r8HcTauS,
			r8R1TauS = ctx.r8R1TauS,
			kneeResult = outcome.kneeResult,
			lowerBodyLocks = outcome.lowerBodyLocks,
			deep25pSoleYCm = metrics.deep25pSoleYCm,
			suggestedFloorOffsetM = outcome.suggestedFloorOffsetM,
			floorHeightWarning = outcome.floorHeightWarning,
			lyingOnlyClip = ctx.lyingOnlyClip,
			imuYBiasMps2 = ctx.imuYBiasMps2.copyOf(),
			rStandI0 = ctx.rStandI0,
			rStandAnchorSource = ctx.rStandAnchorSource,
			rStandChestYawIdx = ctx.rStandChestYawIdx,
		)
		solvedSnapshots[res] = SolvedSnapshot(
			xOpt = x.copyOf(),
			floorEnforcedZero = outcome.floorEnforcedZero,
			rawYFloorM = outcome.rawYFloorM,
			freeEyeHeightM = outcome.freeEyeHeightM,
			activeImus = ctx.activeImus.copyOf(),
			svfEdgeP = ctx.svfEdgeP.copyOf(),
			svfEdgeC = ctx.svfEdgeC.copyOf(),
		)
		return res
	}

	private class BodyExportMetrics(
		val channelResiduals: Map<String, CalibV34ChannelResidual>,
		val footSlideOldCm: Double,
		val footSlideNewCm: Double,
		val chi2PerDof: Double,
		val deep25pSoleYCm: Double,
	)

	private fun computeBodyExportMetrics(
		ctx: BodyCtx,
		x: DoubleArray,
		exportChannelResiduals: Boolean,
	): BodyExportMetrics {
		ctx.releaseTorsoExportScratch()
		val ch = LinkedHashMap<String, CalibV34ChannelResidual>()
		val empty = DoubleArray(0)
		val stats = DoubleArray(3)
		evalAndAccumR1Head(ctx, x, LOSS_LINEAR, 1.0, 1.0, false, empty, empty, stats, if (exportChannelResiduals) ch else null)
		ctx.releaseHeadExportScratch()

		val newSlideAcc = DoubleArray(4)
		evalAndAccumLowerR2R3(ctx, x, LOSS_LINEAR, 1.0, 1.0, 1.0, 1.0, 1.0, false, empty, empty, stats, if (exportChannelResiduals) ch else null, newSlideAcc)
		val footSlideNewCm = footSlideCmFromAcc(newSlideAcc)
		var footSlideOldCm = footSlideNewCm
		if (ctx.mL > 0 && (ctx.hasLegL || ctx.hasLegR)) {
			val oldSlideAcc = DoubleArray(4)
			evalAndAccumLowerR2R3(ctx, ctx.x0, LOSS_LINEAR, 1.0, 1.0, 1.0, 1.0, 1.0, false, empty, empty, null, null, oldSlideAcc)
			footSlideOldCm = footSlideCmFromAcc(oldSlideAcc)
		}
		val deep25pSoleYCm = computeDeep25pSoleYCm(ctx, x)
		ctx.releaseLowerExportScratch()

		evalAndAccumSvfEdges(ctx, x, LOSS_LINEAR, 1.0, null, -1, false, empty, empty, stats, if (exportChannelResiduals) ch else null)
		ctx.releaseSvfScratch()

		var nFree = 0
		for (j in 0 until ctx.nParams) {
			if ((ctx.ub[j] - ctx.lb[j]) > 1e-12) nFree++
		}
		val dof = max(1.0, stats[1] - nFree.toDouble())
		val chi2PerDof = if (stats[1] > 1e-9 && stats[2].isFinite()) stats[2] / dof else 1.0
		val outCh: Map<String, CalibV34ChannelResidual> = if (exportChannelResiduals) ch else emptyMap()
		return BodyExportMetrics(outCh, footSlideOldCm, footSlideNewCm, chi2PerDof, deep25pSoleYCm)
	}

	private fun footSlideCmFromAcc(acc: DoubleArray): Double {
		val wSum = acc[0] + acc[2]
		val err2Sum = acc[1] + acc[3]
		return if (wSum > 1e-12) sqrt(err2Sum / wSum) * 100.0 else 0.0
	}

	private fun applyPerturbedR11State(
		ctx: BodyCtx,
		x: DoubleArray,
		r8Base: CalibV34BodyResult,
		perturbedPhiRad: DoubleArray,
		perturbedDyRad: DoubleArray,
		perturbedDxRad: DoubleArray,
		perturbedDzRad: DoubleArray,
		perturbedURt: Array<DoubleArray>,
	) {
		val dphiByImu = DoubleArray(NUM_IMU)
		for (i in 0 until ctx.kImu) {
			val s = ctx.activeImus[i]
			val oldPhi = x[ctx.phiStart + i]
			val newPhi = perturbedPhiRad[s]
			dphiByImu[s] = IkMath.wrapRad(newPhi - oldPhi)
			x[ctx.phiStart + i] = newPhi
			x[ctx.dyStart + i] = perturbedDyRad[s]
			x[ctx.dxzStart + 2 * i] = perturbedDxRad[s]
			x[ctx.dxzStart + 2 * i + 1] = perturbedDzRad[s]
		}
		val rrNew = Array(ctx.kImu) { DoubleArray(9) }
		computeRRightAll(ctx, x, rrNew)
		val v3 = DoubleArray(3)
		for (e in ctx.svfEdgeP.indices) {
			val pS = ctx.svfEdgeP[e]
			val cImu = ctx.svfEdgeC[e]
			val us = ctx.uEdgeOff[e]
			if (pS != S_HEAD) {
				val pImu = sensorToImu(pS)
				val dp = dphiByImu[pImu]
				if (abs(dp) > 1e-9) {
					val c = cos(dp)
					val s = sin(dp)
					val ux = x[us]
					val uz = x[us + 2]
					x[us] = c * ux + s * uz
					x[us + 2] = -s * ux + c * uz
				}
			}
			val offC = if (pS == S_HEAD) us else us + 3
			val uRtBase = r8Base.uRt[cImu]
			val uRtNew = perturbedURt[cImu]
			val uRtChanged = abs(uRtNew[0] - uRtBase[0]) + abs(uRtNew[1] - uRtBase[1]) + abs(uRtNew[2] - uRtBase[2]) > 1e-9
			if (uRtChanged) {
				val ic = ctx.slotIdx[cImu]
				IkMath.mat3MulTransVec(rrNew[ic], 0, uRtNew[0], uRtNew[1], uRtNew[2], v3, 0)
				x[offC] = v3[0]
				x[offC + 1] = v3[1]
				x[offC + 2] = v3[2]
			} else {
				val dc = dphiByImu[cImu]
				if (abs(dc) > 1e-9) {
					val c = cos(dc)
					val s = sin(dc)
					val ux = x[offC]
					val uz = x[offC + 2]
					x[offC] = c * ux + s * uz
					x[offC + 2] = -s * ux + c * uz
				}
			}
		}
		for (j in x.indices) {
			if ((ctx.ub[j] - ctx.lb[j]) > 2e-9) {
				x[j] = x[j].coerceIn(ctx.lb[j] + 1e-9, ctx.ub[j] - 1e-9)
			} else {
				x[j] = 0.5 * (ctx.lb[j] + ctx.ub[j])
			}
		}
	}
}

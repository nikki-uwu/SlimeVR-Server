package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_BODY_3_5HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_GEOM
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
	) {
		fun releaseSvfScratch() {
			ktRot = null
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

		fun bendExcAt(k: Int): Double = regimes.bendExcW[idxL[k]].toDouble().coerceIn(0.0, 1.0)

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
		val pinInitFl0 = !ctx.lockCalBones &&
			initState != null &&
			(initSnap?.floorEnforcedZero ?: (initState.floorStatus == "FLOOR_OK"))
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
		val snap = solvedSnapshots[r8Base]
		val pinFl0 = !ctx.lockCalBones && (snap?.floorEnforcedZero ?: (r8Base.floorStatus == "FLOOR_OK"))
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
		val pinFl0 = !ctx.lockCalBones && (snap?.floorEnforcedZero ?: (r8.floorStatus == "FLOOR_OK"))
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

	private fun computeHeadEpisodes(regimes: CalibV34RegimesResult, idxH: IntArray, dtS: Double): Pair<IntArray, Int> {
		val m = idxH.size
		if (m == 0) return Pair(IntArray(0), 0)
		val rawEp = IntArray(m) { -1 }
		var prev = -1
		var curRaw = -1
		for (k in 0 until m) {
			val g = idxH[k]
			val ns = regimes.nonSeatedW[g].toDouble().coerceIn(0.0, 1.0)
			val pl = max(regimes.plantedLW[g].toDouble().coerceIn(0.0, 1.0), regimes.plantedRW[g].toDouble().coerceIn(0.0, 1.0))
			val vxzRaw = abs(regimes.vXzMps[g].toDouble())
			val vxz = if (vxzRaw.isFinite()) vxzRaw else 0.0
			if (!(ns > 0.5 && pl > 0.5 && vxz < 0.35)) continue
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

	private fun buildRStand(
		precond: CalibV34PrecondResult,
		balance: CalibV34BalanceResult,
		regimes: CalibV34RegimesResult,
		activeImus: IntArray,
		i0: Int,
		useStandAnchorOverride: Boolean,
	): Array<DoubleArray> {
		val rStand = Array(NUM_IMU) { IkMath.identityMat3() }
		val geomMasks = balance.bandMasks[BAND_GEOM]
		for (s in activeImus) {
			if (useStandAnchorOverride && s < regimes.rStand.size && isValidRotMat3(regimes.rStand[s])) {
				System.arraycopy(regimes.rStand[s], 0, rStand[s], 0, 9)
				continue
			}
			val sIdx = imuToSensor(s)
			val ps = precond.sensors[sIdx]
			val gm = geomMasks[sIdx]
			if (ps != null && ps.present && gm != null) {
				if (i0 in 0 until ps.nGrid && hasFlag(gm, i0, FLAG_OBSERVED)) {
					quatAtToMat3(ps, i0, rStand[s])
				} else {
					var bestJ = -1
					var bestDist = Int.MAX_VALUE
					for (j in 0 until ps.nGrid) {
						if (hasFlag(gm, j, FLAG_OBSERVED)) {
							val d = abs(j - i0)
							if (d < bestDist) {
								bestDist = d
								bestJ = j
							}
						}
					}
					if (bestJ >= 0) {
						quatAtToMat3(ps, bestJ, rStand[s])
					} else if (s < regimes.rStand.size) {
						System.arraycopy(regimes.rStand[s], 0, rStand[s], 0, 9)
					}
				}
			} else if (s < regimes.rStand.size) {
				System.arraycopy(regimes.rStand[s], 0, rStand[s], 0, 9)
			}
		}
		return rStand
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
			config.calibratedFootShiftM ?: DEFAULT_FOOT_SHIFT_M
		} else {
			DEFAULT_FOOT_SHIFT_M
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
		val rStand = buildRStand(precond, balance, regimes, activeImus, i0, config.standAnchorOverride != null)
		val corrN = max(1.0, EFF_CORR_TIME_S / max(dtS, 1e-6))

		// Lower-body, head, and SVF sample indices
		val headGeomMask = geomMasks[S_HEAD]
		val okLower = BooleanArray(nGrid) { i ->
			var ok = headGeomMask != null && hasFlag(headGeomMask, i, FLAG_OBSERVED) && segOk(segmentMask, "HEAD", i)
			if (ok) {
				for (s in activeImus) {
					val gm = geomMasks[imuToSensor(s)]
					if (gm == null || !hasFlag(gm, i, FLAG_OBSERVED) || !segOk(segmentMask, IMU_NAMES[s], i)) {
						ok = false
						break
					}
				}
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
					hasFlag(chGm, i, FLAG_OBSERVED) &&
					segOk(segmentMask, "HEAD", i) &&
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
				for (i in 0 until nGrid) if (hasFlag(hm, i, FLAG_DERIV_OBS) && hasFlag(cm, i, FLAG_DERIV_OBS)) cnt++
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
					hasFlag(cm, g, FLAG_DERIV_OBS) &&
					segOk(segmentMask, pNm, g) &&
					segOk(segmentMask, cNm, g) &&
					segOk(segmentMask, eNm, g)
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

		val chestSagL = computeChestSagGuardOnIdxL(precond, rStand, idxL, dtS)
		val legLMask = BooleanArray(mL)
		val legRMask = BooleanArray(mL)
		for (k in 0 until mL) {
			val g = idxL[k]
			legLMask[k] = segOk(segmentMask, "LEG_L", g) && segOk(segmentMask, "L_TH", g) && segOk(segmentMask, "L_SH", g)
			legRMask[k] = segOk(segmentMask, "LEG_R", g) && segOk(segmentMask, "R_TH", g) && segOk(segmentMask, "R_SH", g)
		}

		val (epL, nEpL) = if (hasLegL) computeStanceEpisodesForSide(regimes, true, idxL, dtS, PLANTED_EP_THRESH, 0.25) else Pair(IntArray(0), 0)
		val (epR, nEpR) = if (hasLegR) computeStanceEpisodesForSide(regimes, false, idxL, dtS, PLANTED_EP_THRESH, 0.25) else Pair(IntArray(0), 0)
		val (headEp, nEpH) = computeHeadEpisodes(regimes, idxH, dtS)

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
		val w6tIdx = if (!hasWaist) ptr++ else -1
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
		val baseR2 = if (hasWaist) 0.016 else 0.018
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
			val sWalk = (vxz * vxz) / (vxz * vxz + 0.25 * 0.25)
			val sSingle = if (hasLegL && hasLegR) sigmoid((0.55 - min(plL, plR)) / 0.06) else 1.0
			val sRock = sWalk * sSingle
			val sinL = if (lSh != null && lSh.present) sinTiltRt(lSh, rStand[IMU_L_SH], g, r9) else 0.0
			val sinR = if (rSh != null && rSh.present) sinTiltRt(rSh, rStand[IMU_R_SH], g, r9) else 0.0
			val spSum = plL + plR
			val sinSh = if (spSum > 1e-6) (plL * sinL + plR * sinR) / spSum else max(sinL, sinR)
			val rockVar = (0.025 * sRock) * (0.025 * sRock) + (0.080 * sinSh * sRock) * (0.080 * sinSh * sRock)
			val sinThL = if (lTh != null && lTh.present) sinTiltRt(lTh, rStand[IMU_L_TH], g, r9) else 0.0
			val sinThR = if (rTh != null && rTh.present) sinTiltRt(rTh, rStand[IMU_R_TH], g, r9) else 0.0
			val sinThMax = max(sinThL, sinThR)
			sigmaR2L[k] = sqrt(baseR2 * baseR2 + (tauLag * vxz) * (tauLag * vxz) + rockVar)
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
			val bLb = doubleArrayOf(0.02, 0.03, 0.25, -0.10, 0.015, 0.16, 0.20, 0.18, 0.025, -0.10)
			val bUb = doubleArrayOf(0.25, 0.16, 0.85, 0.10, 0.085, 0.36, 0.60, 0.56, 0.110, 0.02)
			for (j in 0 until 10) {
				lb[bonesStart + j] = bLb[j]
				ub[bonesStart + j] = bUb[j]
			}
			val lCh0 = initBones[BONE_UPPER_CHEST] + initBones[BONE_CHEST]
			val lSp0 = lCh0 + initBones[BONE_WAIST]
			val lLl0 = initBones[BONE_LOWER_LEG]
			val hAnk0 = DEFAULT_H_ANK_RATIO * lLl0
			x0[bonesStart + 0] = initBones[BONE_HEAD]
			x0[bonesStart + 1] = initBones[BONE_NECK]
			x0[bonesStart + 2] = lSp0
			x0[bonesStart + 3] = lCh0 - 0.6154 * lSp0
			x0[bonesStart + 4] = initBones[BONE_HIP]
			x0[bonesStart + 5] = initBones[BONE_HIPS_WIDTH]
			x0[bonesStart + 6] = initBones[BONE_UPPER_LEG]
			x0[bonesStart + 7] = lLl0 - hAnk0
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
		for (j in x0.indices) x0[j] = x0[j].coerceIn(lb[j] + 1e-9, ub[j] - 1e-9)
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
		for (k in 0 until mL) {
			val g = idxL[k]
			val wk = wLBal[k]
			twNeff += wk
			val sinCh = sinTiltRt(chPs, rStand[IMU_CHEST], g, r9)
			val gSag = ((sinCh - 0.18) / 0.18).coerceIn(0.0, 1.0) * chestSagL[k]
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
				val beK = regimes.bendExcW[g].toDouble().coerceIn(0.0, 1.0)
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
			ctx.lb[ifs] = DEFAULT_FTS_FOOT_SHIFT_M
			ctx.ub[ifs] = DEFAULT_FTS_FOOT_SHIFT_M
			ctx.x0[ifs] = DEFAULT_FTS_FOOT_SHIFT_M
		}
		if (pinInitFl0) {
			val yPin = ctx.yFloorHintM
			ctx.lb[ctx.yFloorIdx] = yPin
			ctx.ub[ctx.yFloorIdx] = yPin
			ctx.x0[ctx.yFloorIdx] = yPin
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
						IkMath.slerpMat3(rHp, 0, rCh, 0, w6t, rWa, 0, w9, w3)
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
			quatAtToMat3(head, g, rHmd)
			val cBase = k * 3
			val px = head.vx[g].toDouble() - pC7H[cBase] - lNeck * rHmd[1] + lHead * rHmd[2]
			val py = head.vy[g].toDouble() - pC7H[cBase + 1] - lNeck * rHmd[4] + lHead * rHmd[5]
			val pz = head.vz[g].toDouble() - pC7H[cBase + 2] - lNeck * rHmd[7] + lHead * rHmd[8]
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
			quatAtToMat3(head, g, rHmd)
			val cBase = k * 3
			val eBase = ep * 3
			val dx = head.vx[g].toDouble() - pC7H[cBase] - lNeck * rHmd[1] + lHead * rHmd[2] - cEp[eBase]
			val dy = head.vy[g].toDouble() - pC7H[cBase + 1] - lNeck * rHmd[4] + lHead * rHmd[5] - cEp[eBase + 1]
			val dz = head.vz[g].toDouble() - pC7H[cBase + 2] - lNeck * rHmd[7] + lHead * rHmd[8] - cEp[eBase + 2]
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
		System.arraycopy(rHp, 0, rSl27, 0, 9)
		System.arraycopy(rWa, 0, rSl27, 9, 9)
		System.arraycopy(rCh, 0, rSl27, 18, 9)
		CalibrationSig28.computeRawDeltasRad(rHmd, rSl27, d4)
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
			outAnk6[1] = pHpY - 0.5 * wHp * rHp[3] - lTh * rLTh[4] - lTi * rLSh[4] - fs * rLSh[5]
			outAnk6[2] = pHpZ - 0.5 * wHp * rHp[6] - lTh * rLTh[7] - lTi * rLSh[7] - fs * rLSh[8]
		}
		if (rRTh != null && rRSh != null) {
			outAnk6[3] = pHpX + 0.5 * wHp * rHp[0] - lTh * rRTh[1] - lTi * rRSh[1] - fs * rRSh[2]
			outAnk6[4] = pHpY + 0.5 * wHp * rHp[3] - lTh * rRTh[4] - lTi * rRSh[4] - fs * rRSh[5]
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

		// Precompute exact analytical bone + y_floor basis from curved spine deltas
		System.arraycopy(rHp0, 0, rSl27, 0, 9)
		System.arraycopy(rWa0, 0, rSl27, 9, 9)
		System.arraycopy(rCh0, 0, rSl27, 18, 9)
		CalibrationSig28.computeRawDeltasRad(rHmd, rSl27, d4)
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

					9 -> { // foot_shift
						if (rLSh0 != null) {
							dAnkLX[a] = -rLSh0[2]
							dAnkLZ[a] = -rLSh0[8]
							dSoleLY[a] = -rLSh0[5]
						}
						if (rRSh0 != null) {
							dAnkRX[a] = -rRSh0[2]
							dAnkRZ[a] = -rRSh0[8]
							dSoleRY[a] = -rRSh0[5]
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
					IkMath.slerpMat3(rWp[iHp], 0, rWp[iCh], 0, w6t0, tmpR, 0, w9, w3)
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
				IkMath.slerpMat3(rHp, 0, rCh, 0, w6t, tmpWa9, 0, w9, w3)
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
				quatAtToMat3(head, g, rHmd)
				computeFrameSlotWorldRots(ctx, g, t, x, rr0, tmp1, rt0, rW0)
				if (iWa >= 0) {
					System.arraycopy(rW0[iWa], 0, rWa0, 0, 9)
				} else {
					IkMath.slerpMat3(rW0[iHp], 0, rW0[iCh], 0, w6t, rWa0, 0, w9, w3)
				}
				val hx = head.vx[g].toDouble()
				val hy = head.vy[g].toDouble()
				val hz = head.vz[g].toDouble()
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
			quatAtToMat3(head, g, rHmd)
			computeFrameSlotWorldRots(ctx, g, t, x, rr0, tmp1, rt0, rW0)
			if (iWa >= 0) {
				System.arraycopy(rW0[iWa], 0, rWa0, 0, 9)
			} else {
				IkMath.slerpMat3(rW0[iHp], 0, rW0[iCh], 0, w6t, rWa0, 0, w9, w3)
			}
			val hx = head.vx[g].toDouble()
			val hy = head.vy[g].toDouble()
			val hz = head.vz[g].toDouble()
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
			if (chR2L != null && chR2LW != null) chOut["R2_LEG_L"] = CalibV34ChannelResidual("R2_LEG_L", mL, 2, ctx.idxL, chR2L, chR2LW)
			if (chR2R != null && chR2RW != null) chOut["R2_LEG_R"] = CalibV34ChannelResidual("R2_LEG_R", mL, 2, ctx.idxL, chR2R, chR2RW)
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
			val gSag = ((sinCh0 - 0.18) / 0.18).coerceIn(0.0, 1.0) * ctx.chestSagGuardL[k]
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
					val invG = if (edgeInvG != null) edgeInvG[e] else 1.0
					evalAndAccumOneSvfEdge(
						ctx, x, rr0, bones, e, scSvf, loss, fScale, invG, accumHg, hGlobal, gGlobal,
						null, null, 0, null, null, edgeOuts,
					)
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
		val lHead = bones[0]
		val lNeck = bones[1]
		val ktChunksC = ctx.ktRot?.get(cImu)
		val ktChunksP = if (!isHead) ctx.ktRot?.get(pImu) else null
		val hasDrift = ctx.nFreeK > 0
		var segHint = 0
		var cost = 0.0

		for (k in 0 until mS) {
			if (!obs[k]) continue
			val g = ctx.idxS[k]
			val t = g * ctx.dtS
			val sw = ctx.sqrtWSAt(k) * scSvf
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
				val kH = bsP.k!!
				for (m in 0 until 9) ktP[m] = kH[m][g].toDouble()
				apWX = bsP.ax[g].toDouble() - lNeck * ktP[1] + lHead * ktP[2]
				apWY = bsP.ay[g].toDouble() - lNeck * ktP[4] + lHead * ktP[5]
				apWZ = bsP.az[g].toDouble() - lNeck * ktP[7] + lHead * ktP[8]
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

			if (chRes != null && chW != null) {
				val b = k * 3
				chRes[b] = rw0.toFloat()
				chRes[b + 1] = rw1.toFloat()
				chRes[b + 2] = rw2.toFloat()
				chW[k] = (sw * sw).toFloat()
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
			vec3LossWeightAndCost(r0, r1, r2, loss, fScale, lw)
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
		if (chOut != null && chRes != null && chW != null) {
			val nm = svfEdgeName(pSensor, cImu)
			chOut[nm] = CalibV34ChannelResidual(nm, mS, 3, ctx.idxS, chRes, chW)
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
				val bs = ctx.bonesStart
				val lHd = x[bs]
				val lNk = x[bs + 1]
				val lSp = x[bs + 2]
				val dSp = x[bs + 3]
				val lHp = x[bs + 4]
				val wHp = x[bs + 5]
				val lTh = x[bs + 6]
				val lTi = x[bs + 7]
				val hAk = x[bs + 8]
				val lLl = max(0.20, lTi + hAk)
				val hEst = max(0.80, lNk + lSp + lHp + lTh + lLl)
				val sigDSpl = if (ctx.hasWaist) 0.018 else 0.005
				val s = sc.priorBones
				out[p++] = ((hEst - ctx.yStandHmdM) / 0.45) * s
				out[p++] = ((lHd - 0.115) / 0.08) * s
				out[p++] = ((lNk / hEst - ANAT_NECK) / 0.015) * s
				out[p++] = ((lSp / hEst - ANAT_SPINE) / 0.042) * s
				out[p++] = (dSp / sigDSpl) * s
				out[p++] = ((lHp / hEst - ANAT_HIP) / 0.006) * s
				out[p++] = ((wHp / hEst - ANAT_HIPS_WIDTH) / 0.0095) * s
				out[p++] = ((lTh / hEst - ANAT_THIGH) / 0.028) * s
				out[p++] = ((lLl / hEst - ANAT_LOWER_LEG) / 0.028) * s
				out[p++] = ((hAk / lLl - DEFAULT_H_ANK_RATIO) / 0.025) * s
				out[p++] = ((lLl / max(lTh, 0.15) - (ANAT_LOWER_LEG / ANAT_THIGH)) / 0.065) * s
				out[p++] = ((x[bs + 9] - DEFAULT_FOOT_SHIFT_M) / 0.030) * s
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
					val sigEff = (rmsAct * sqrt(gAc)).coerceIn(DRIFT_EMP_SIG_FLOOR_MPS2, R5_SIGMA_MPS2)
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
				sc.priorBones = 1.0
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
		sc.priorBones = 1.0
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
		sc.priorBones = 1.0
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
				for (i in 0 until ctx.kImu) {
					val s = ctx.activeImus[i]
					if (s == IMU_CHEST || s == IMU_WAIST || s == IMU_HIP) {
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
		var floorEnforcedZero = pinInitFl0
		var floorStatus = if (ctx.mode == "auto_mount") "FREE_FLOOR_AM" else "FLOOR_OK"
		var rawYFloorM = if (pinInitFl0 && initState != null) initState.rawYFloorM else xCur[ctx.yFloorIdx]
		var freeEyeHeightM = if (pinInitFl0 && initSnap != null) initSnap.freeEyeHeightM else eyeHeightFromBones(ctx.initBones)

		try {
			for (cycle in 0 until DECOUPLED_MAX_PASSES) {
				val xPrev = xCur.copyOf()
				val uPrev = captureURt(ctx, xPrev)

				// Pass A1: p1_heading (uniform SVF + PRIOR_U_ISO + PRIOR_DRIFT + hc_yaw_obs + drift gate)
				setPassScales(ctx.scales, SUB_P1_HEADING)
				ctx.useUniformSvfW = true
				ctx.wLBal = ctx.wLBalOrig
				var xP1 = xCur.copyOf()
				if (cycle == 0) {
					for (j in ctx.driftStart until ctx.driftEnd) xP1[j] = 0.0
					val hcInfo0 = computeHcYawInfo(ctx, xP1)
					ctx.p1HcYawInfo = hcInfo0
					pinPhiCh = (hcInfo0 < P1_MIN_HC_YAW_INFO)
					applyV32Pins(ctx, lbPerm, ubPerm, xP1, SUB_P1_HEADING, BooleanArray(ctx.kImu), pinPhiCh, false)
					val (x1, nf1) = solveTwoStage(ctx, xP1, maxNfev)
					xP1 = x1
					totalNfev += nf1
					val hcInfoPost = computeHcYawInfo(ctx, xP1)
					ctx.p1HcYawInfo = hcInfoPost
					pinPhiCh = pinPhiCh || (hcInfoPost < P1_MIN_HC_YAW_INFO)
					ctx.hcYawObs = !pinPhiCh
					driftGate = computeSvfDriftGate(ctx, xP1, lbPerm, ubPerm)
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
						val (x1d, nf1d) = solveTwoStage(ctx, xP1, maxNfev)
						xP1 = x1d
						totalNfev += nf1d
					}
				} else {
					applyV32Pins(ctx, lbPerm, ubPerm, xP1, SUB_P1_HEADING, driftGate.active, pinPhiCh, false)
					updateFrozenWeights(ctx, xP1)
					val (x1b, nf1b) = runBoxedLm(ctx, xP1, LOSS_CAUCHY, 2.5, max(10, maxNfev / 2), 1e-9, 1e-8, DEFAULT_GTOL)
					xP1 = x1b
					totalNfev += nf1b
				}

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

				// Pass B2: P8 3D SO(3) leg mounts (independent of torso psi0!)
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
				restoreURt(ctx, xP2a, uRtLocked, lbPerm, ubPerm)

				// Pass C1: p2b_bones + 2-step 0.075 m floor gate in FTS
				setPassScales(ctx.scales, SUB_P2B_BONES)
				ctx.useUniformSvfW = false
				ctx.wLBal = ctx.wLBalOrig
				var xP2b = xP2a.copyOf()
				if (pinInitFl0 || (floorEnforcedZero && cycle > 0)) {
					xP2b[ctx.yFloorIdx] = ctx.yFloorHintM
					applyV32Pins(ctx, lbPerm, ubPerm, xP2b, SUB_P2B_BONES, driftGate.active, false, true)
					val (xb, nfb) = solveTwoStage(ctx, xP2b, maxNfev)
					xP2b = xb
					totalNfev += nfb
					if (cycle == 0 && pinInitFl0) {
						floorEnforcedZero = true
						floorStatus = "FLOOR_OK"
					}
				} else {
					applyV32Pins(ctx, lbPerm, ubPerm, xP2b, SUB_P2B_BONES, driftGate.active, false, false)
					val (xb, nfb) = solveTwoStage(ctx, xP2b, maxNfev)
					xP2b = xb
					totalNfev += nfb
					if (cycle == 0) {
						rawYFloorM = xP2b[ctx.yFloorIdx]
						val bonesFree = extractBonesArray(ctx, xP2b)
						freeEyeHeightM = eyeHeightFromBones(bonesFree)
						if (!ctx.lockCalBones && initState == null) {
							if (abs(rawYFloorM - ctx.yFloorHintM) < FLOOR_WARN_THRESH_M) {
								val xFl = xP2b.copyOf()
								xFl[ctx.yFloorIdx] = ctx.yFloorHintM
								applyV32Pins(ctx, lbPerm, ubPerm, xFl, SUB_P2B_BONES, driftGate.active, false, true)
								val (xf, nff) = solveTwoStage(ctx, xFl, maxNfev)
								xP2b = xf
								totalNfev += nff
								floorEnforcedZero = true
								floorStatus = "FLOOR_OK"
							} else {
								floorStatus = "FLOOR_HEIGHT_SUSPECT"
							}
						} else if (ctx.lockCalBones) {
							floorStatus = "FREE_FLOOR_AM"
						} else {
							floorStatus = if (abs(rawYFloorM - ctx.yFloorHintM) >= FLOOR_WARN_THRESH_M) {
								"FLOOR_HEIGHT_SUSPECT"
							} else {
								"FREE_FLOOR_DISABLED"
							}
						}
					}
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
		} finally {
			ctx.lb = lbPerm.copyOf()
			ctx.ub = ubPerm.copyOf()
			setFullContext(ctx)
		}

		if (floorEnforcedZero) {
			ctx.lb[ctx.yFloorIdx] = ctx.yFloorHintM
			ctx.ub[ctx.yFloorIdx] = ctx.yFloorHintM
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
		return BodyExportMetrics(outCh, footSlideOldCm, footSlideNewCm, chi2PerDof)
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
			if ((ctx.ub[j] - ctx.lb[j]) > 1e-12) {
				x[j] = x[j].coerceIn(ctx.lb[j] + 1e-9, ctx.ub[j] - 1e-9)
			}
		}
	}
}

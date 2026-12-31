package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_GEOM
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_STRAP_4_2HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_CHUNK_OK
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_DERIV_OBS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_OBSERVED
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_HIP
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_SH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_TH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_NAMES
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_SH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_TH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_IMU
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.hasFlag
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.imuToSensor
import java.util.Arrays
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.round
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Locked Stage 0-5 Decoupled Lower-Body Solver (port of v4.1 lower_body_solver.py).
 *
 * Fixed untouchable knees come from [CalibV34KneeResult] (10 Hz paired ball-joint).
 * Full 3D XYZ everywhere (zero dropped axes).
 * Zero priors, zero clamps, zero magic body scalers, zero subject tailoring.
 *
 * Frame convention (right-handed Y-up RUB, +X right, +Y up, -Z forward):
 *   Ry(psi) = [[cos(psi), 0, sin(psi)], [0, 1, 0], [-sin(psi), 0, cos(psi)]]
 *   M_s = B_s^T maps board-frame vectors to anatomical/body-frame vectors:
 *     v_anat = M_s @ v_board,   v_board = M_s^T @ v_anat = B_s @ v_anat
 *   World-Y yaw alignment from sensor s raw frame into reference r raw frame:
 *     R_s_in_r(t) = Ry(dphi_s) @ R_s_raw(t)
 *     a_s_in_r(t) = Ry(dphi_s) @ a_s_raw(t)
 */
internal object CalibV34LowerBodySolver {

	// Anatomical rejection bounds (single source of truth shared with BodySolver)
	internal const val HIPS_WIDTH_MIN_M: Double = 0.10
	internal const val HIPS_WIDTH_MAX_M: Double = 0.45
	internal const val UPPER_LEG_MIN_M: Double = 0.20
	internal const val UPPER_LEG_MAX_M: Double = 0.60
	internal const val LOWER_LEG_ROT_MIN_M: Double = 0.18
	internal const val LOWER_LEG_ROT_MAX_M: Double = 0.56

	// Wide per-leg guard matching Python bilateral-mean semantics while blocking multi-meter blowups
	private const val LEG_BLOWUP_MAX_M: Double = 1.50

	const val MIN_RUN_SAMPLES: Int = 20
	const val DEFAULT_VEL_CHUNK_S: Double = 1.5

	// Linear-algebra observability thresholds (rank/conditioning/excitation only)
	const val OBS_MAX_COND: Double = 1.0e4
	const val OBS_MIN_SV_NORM: Double = 1.0e-5
	const val OBS_MIN_DRIVE_MPS: Double = 1.0e-3
	const val OBS_MIN_DRIVE_MPS2: Double = 1.0e-3
	const val OBS_MIN_BEND_SV12: Double = 1.5

	private const val FTZ_EPS: Double = 1.0e-20
	private const val GRID_FS_HZ: Double = 100.0
	private const val BAND_10HZ_FC: Double = 10.0
	private const val BAND_42HZ_FC: Double = 4.2

	private const val WANT_R1: Int = 1
	private const val WANT_R2: Int = 2

	private val SOS_10HZ: DoubleArray = CalibV34Precond.buildSos(
		isButter = false,
		fcHz = BAND_10HZ_FC,
		fsHz = GRID_FS_HZ,
	)
	private val SOS_STRAP_4_2HZ: DoubleArray = CalibV34Precond.buildSos(
		isButter = true,
		fcHz = BAND_42HZ_FC,
		fsHz = GRID_FS_HZ,
	)

	/** Complete lower-body Stages 0-5 result returned to R8 / BodySolver. */
	internal class Result(
		val locks: CalibV34LowerBodyLocks,
		val mHip: DoubleArray?,
		val mThL: DoubleArray?,
		val mThR: DoubleArray?,
		val mAnL: DoubleArray?,
		val mAnR: DoubleArray?,
		val dphiRelL: Double,
		val dphiRelR: Double,
		val dphiKneeL: Double,
		val dphiKneeR: Double,
		val dphiRelLSh: Double,
		val dphiRelRSh: Double,
		val uMidPelvM: DoubleArray?,
		val uMidBoardM: DoubleArray?,
		val uEdgesAnat: Map<Pair<Int, Int>, Pair<DoubleArray, DoubleArray>>,
		val hipsWidthN: Int,
		val upperLegLM: Double,
		val upperLegRM: Double,
		val lowerLegRotLM: Double,
		val lowerLegRotRM: Double,
		val phiHipStandRad: Double,
		val stage0BpL: Boolean,
		val stage0BpR: Boolean,
		val flippedByCueA: Boolean,
		val flippedByWSign: Boolean,
		val legYawSpreadDeg: Double,
		val standPitchDeg: Double,
		val standRollDeg: Double,
		val stage4HipsWidthOlsM: Double,
		val stage4RmsMps: Double,
		val stage5RmsMps: Double,
		val stage1RmsLMps: Double,
		val stage1RmsRMps: Double,
		val stage2RmsLMps2: Double,
		val stage2RmsRMps2: Double,
	)

	/** Compact scalar-SoA filtered stream for one IMU slot (all arrays <= 317 KiB @ 792 s). */
	private class StreamSoA(
		val n: Int,
		var ax: FloatArray,
		var ay: FloatArray,
		var az: FloatArray,
		var r1: Array<FloatArray>?, // 9 scalar FloatArray(n) when requested
		var r2: Array<FloatArray>?, // 9 scalar FloatArray(n) when requested
		var ok: BooleanArray,
	) {
		fun release() {
			ax = FloatArray(0)
			ay = FloatArray(0)
			az = FloatArray(0)
			r1 = null
			r2 = null
			ok = BooleanArray(0)
		}
	}

	private class RegimesData(
		val standM: BooleanArray,
		val bend1M: BooleanArray,
		val bendAllM: BooleanArray,
		val bendCleanM: BooleanArray,
		val walkM: BooleanArray,
		val dynamicM: BooleanArray,
		val turnM: BooleanArray,
		val straightM: BooleanArray,
		val turnThrDps: Double,
		val plantedBendL: BooleanArray,
		val plantedBendR: BooleanArray,
	)

	private class BendPlaneRes(
		val available: Boolean,
		val reason: String? = null,
		val n: Int = 0,
		val sv12: Double = Double.NaN,
		val xBendBoard: DoubleArray? = null,
		val xStandW: DoubleArray? = null,
		val phiKneeStandRad: Double = Double.NaN,
		val rTh0: DoubleArray? = null,
		val rAn0: DoubleArray? = null,
	)

	private class Stage0Side(
		val available: Boolean,
		val reason: String? = null,
		val mountSource: String = "identity_fallback",
		val bpAvailable: Boolean = false,
		val bpReason: String? = null,
		val uThKneeBoard: DoubleArray? = null,
		val uAnKneeBoard: DoubleArray? = null,
		val dphiKneeRad: Double = Double.NaN,
		val mTh: DoubleArray? = null,
		val mAn: DoubleArray? = null,
		val xBendBoard: DoubleArray? = null,
		val xBendStandW: DoubleArray? = null,
		val phiKneeStandRad: Double = Double.NaN,
		val rTh0: DoubleArray? = null,
		val rAn0: DoubleArray? = null,
		val bendSv12: Double = Double.NaN,
		val ballJointN: Int = 0,
		val ballJointRmsMps2: Double = Double.NaN,
		val ballJointMedianMps2: Double = Double.NaN,
	)

	private class Stage1Side(
		val available: Boolean,
		val reason: String? = null,
		val n: Int = 0,
		val nSegments: Int = 0,
		val uAnPivotBoard: DoubleArray? = null,
		val uAnPivotCauchyBoard: DoubleArray? = null,
		val vLowerLegBoard: DoubleArray? = null,
		val lowerLegRotLenM: Double = Double.NaN,
		val lowerLegRotLenCauchyM: Double = Double.NaN,
		val sigmaLenM: Double = Double.NaN,
		val rank: Int = 0,
		val cond: Double = Double.POSITIVE_INFINITY,
		val rmsMps: Double = Double.NaN,
		val rmsCauchyMps: Double = Double.NaN,
		val medianCauchyMps: Double = Double.NaN,
	)

	private class Stage1Res(
		val left: Stage1Side,
		val right: Stage1Side,
		val meanLenM: Double,
		val meanLenCauchyM: Double,
	)

	private class Stage2Side(
		val available: Boolean,
		val reason: String? = null,
		val n: Int = 0,
		val dphiRad: Double = Double.NaN,
		val dphiOlsRad: Double = Double.NaN,
		val uHipBoard: DoubleArray? = null,
		val uThHipBoard: DoubleArray? = null,
		val vThighBoard: DoubleArray? = null,
		val upperLegLenM: Double = Double.NaN,
		val upperLegLenOlsM: Double = Double.NaN,
		val rank: Int = 0,
		val cond: Double = Double.POSITIVE_INFINITY,
		val rmsMps2: Double = Double.NaN,
		val medianMps2: Double = Double.NaN,
		val rmsOlsMps2: Double = Double.NaN,
	)

	private class Stage2Res(
		val left: Stage2Side,
		val right: Stage2Side,
		val meanUpperLegM: Double,
		val meanUpperLegOlsM: Double,
		val fullRotatingLegMeanM: Double,
	)

	private class Stage3Res(
		val available: Boolean,
		val reason: String? = null,
		val nLegsUsed: Int = 0,
		val nStand: Int = 0,
		val rH0: DoubleArray? = null,
		val standPitchDeg: Double = Double.NaN,
		val standRollDeg: Double = Double.NaN,
		val phiHipRad: Double = Double.NaN,
		val mHip: DoubleArray? = null,
		val bHip: DoubleArray? = null,
		val xHipBoard: DoubleArray? = null,
		val xHipUpr: DoubleArray? = null,
		val toeOutLDeg: Double = Double.NaN,
		val toeOutRDeg: Double = Double.NaN,
		val flippedByCueA: Boolean = false,
		val flippedByWSign: Boolean = false,
		val legYawSpreadDeg: Double = Double.NaN,
		val cueAAvailable: Boolean = false,
		val cueASv12: Double = Double.NaN,
		val cueADiffDeg: Double = Double.NaN,
	)

	private class Stage4Res(
		val available: Boolean,
		val reason: String? = null,
		val n: Int = 0,
		val nSegments: Int = 0,
		val hipsWidthM: Double = Double.NaN,
		val hipsWidthOlsM: Double = Double.NaN,
		val dLr3dPelvM: DoubleArray? = null,
		val fScale: Double = Double.NaN,
		val activeQ75Scale: Double = Double.NaN,
		val nActiveQ75: Int = 0,
		val rmsMps: Double = Double.NaN,
		val medianMps: Double = Double.NaN,
		val rmsOlsMps: Double = Double.NaN,
		val cond: Double = Double.POSITIVE_INFINITY,
	)

	private class Stage5Res(
		val available: Boolean,
		val reason: String? = null,
		val n: Int = 0,
		val nSegments: Int = 0,
		val uMidPelvM: DoubleArray? = null,
		val uMidBoardM: DoubleArray? = null,
		val uMidOlsPelvM: DoubleArray? = null,
		val fScale: Double = Double.NaN,
		val rmsMps: Double = Double.NaN,
		val medianMps: Double = Double.NaN,
		val rmsOlsMps: Double = Double.NaN,
		val rank: Int = 0,
		val cond: Double = Double.POSITIVE_INFINITY,
	)

	private class AlignMetrics(
		val available: Boolean,
		val n: Int,
		val rmsObs: Double = 0.0,
		val rmsFit: Double = 0.0,
		val rmsRes: Double = 0.0,
		val r2Total: Double = Double.NaN,
		val corr3d: Double = Double.NaN,
		val slope3d: Double = Double.NaN,
	)

	private class LinearSol(
		val x: DoubleArray,
		val rank: Int,
		val svNorm: DoubleArray,
		val cond: Double,
		val rms: Double,
		val median: Double,
		val fScale: Double,
		val activeQ75Scale: Double,
		val nActiveQ75: Int,
		val align: AlignMetrics,
	)

	private class BallJointSol(
		val available: Boolean,
		val reason: String? = null,
		val n: Int = 0,
		val rank: Int = 0,
		val uP: DoubleArray? = null,
		val uC: DoubleArray? = null,
		val dphiRad: Double = Double.NaN,
		val fScale: Double = Double.NaN,
		val rms: Double = Double.NaN,
		val median: Double = Double.NaN,
		val cond: Double = Double.POSITIVE_INFINITY,
		val svNorm: DoubleArray = DoubleArray(0),
		val align: AlignMetrics = AlignMetrics(false, 0),
	)

	private class ChunkSlice(val start: Int, val end: Int)

	/**
	 * Run decoupled lower-body Stages 0 (wrap locked 10 Hz knees) through 5.
	 *
	 * @param p8MBySlot Optional map of IMU slot (`IMU_L_TH`, `IMU_R_TH`, `IMU_L_SH`, `IMU_R_SH`)
	 *   to row-major 3x3 mounting matrix M_s (board -> anatomical). When supplied, Stage 3
	 *   refreshes M_hip from p8's thigh +X axes and board-frame offsets are re-expressed cleanly.
	 */
	fun runLowerBodyStages1To5(
		precond: CalibV34PrecondResult,
		balance: CalibV34BalanceResult,
		regimesIn: CalibV34RegimesResult,
		knees: CalibV34KneeResult,
		segmentMask: CalibV34SegmentMask? = null,
		velChunkS: Double? = DEFAULT_VEL_CHUNK_S,
		stage4ScaleMode: String = "active_q75_mad",
		p8MBySlot: Map<Int, DoubleArray>? = null,
	): Result {
		val dt = balance.dtS
		val nTot = precond.nGrid
		val reqLegs = intArrayOf(IMU_L_TH, IMU_R_TH, IMU_L_SH, IMU_R_SH)
		for (s in reqLegs) {
			val ps = precond.sensors[imuToSensor(s)]
			if (ps == null || !ps.present || !ps.hasAcceleration) {
				return emptyUnavailableResult("missing_lower_body_slots")
			}
		}
		val hipPs = precond.sensors[imuToSensor(IMU_HIP)]
		val hasHip = hipPs != null && hipPs.present && hipPs.hasAcceleration

		val regimes = detectRegimes(precond, balance, regimesIn, dt)

		// Stage 0: wrap frozen 10 Hz knees and extract bend-plane normals
		val evalAll = BooleanArray(nTot) { true }
		val s0L = solveStage0Side(
			precond, balance, regimes, dt,
			thSlot = IMU_L_TH, anSlot = IMU_L_SH, knee = knees.left,
			p8MBySlot = p8MBySlot, evalMask = evalAll,
		)
		val s0R = solveStage0Side(
			precond, balance, regimes, dt,
			thSlot = IMU_R_TH, anSlot = IMU_R_SH, knee = knees.right,
			p8MBySlot = p8MBySlot, evalMask = evalAll,
		)

		// Stage 1: planted-ankle pivot (stream one ankle sensor at a time, release immediately)
		val s1 = solveStage1LowerLeg(
			precond, balance, s0L, s0R, regimes, dt,
			detrendMode = "lin", chunkS = null, segmentMask = segmentMask,
		)

		// Stage 2: hip sockets (stream strap_4_2hz R2+a for HIP, L_TH, R_TH; release R2 after)
		val s2 = solveStage2HipSockets(
			precond,
			balance,
			s0L,
			s0R,
			regimes.walkM,
			s1,
			hasHip = hasHip,
			segmentMask = segmentMask,
		)

		// Stage 3: pelvis M_hip mounting (uses Cue B bend-plane normals + Cue A sign check)
		val s3 = if (hasHip && hipPs != null) {
			val hipOk42 = buildOk42MaskOnly(hipPs, balance)
			solveStage3HipMounting(hipPs, hipOk42, s0L, s0R, s2, regimes, dt)
		} else {
			Stage3Res(available = false, reason = "missing_hip_slot")
		}

		// Stages 4 & 5: load strap_4_2hz R1+a for HIP, L_TH, R_TH once and release in finally
		var s3Use = s3
		val s4: Stage4Res
		val s5: Stage5Res
		if (hasHip && s2.left.available && s2.right.available && s3Use.available) {
			val sh = filterSlotBand(precond.sensors[imuToSensor(IMU_HIP)]!!, balance, BAND_STRAP_4_2HZ, WANT_R1)
			val sL = filterSlotBand(precond.sensors[imuToSensor(IMU_L_TH)]!!, balance, BAND_STRAP_4_2HZ, WANT_R1)
			val sR = filterSlotBand(precond.sensors[imuToSensor(IMU_R_TH)]!!, balance, BAND_STRAP_4_2HZ, WANT_R1)
			try {
				val dynM = regimes.dynamicM
				val segM = buildOrthoSegMask(segmentMask, nTot)
				val okOrtho = BooleanArray(nTot)
				for (i in 0 until nTot) {
					okOrtho[i] = dynM[i] && sh.ok[i] && sL.ok[i] && sR.ok[i] && segM[i]
				}
				val slices = buildChunkSlices(okOrtho, dt, velChunkS, MIN_RUN_SAMPLES)
				var s4Try = solveStage4WithStreams(sh, sL, sR, slices, s2, s3Use, regimes.walkM, dt, stage4ScaleMode)
				// Positive socket-ordering guard: (s_R - s_L) . x_hip > 0 <=> w_m > 0
				if (!s4Try.available && s4Try.reason == "nonpositive_or_nonfinite_width" && slices.isNotEmpty()) {
					val wOlsChk = checkStage4OlsSign(sh, sL, sR, slices, s2, s3Use, dt)
					if (wOlsChk.isFinite() && wOlsChk < 0.0) {
						s3Use = flipStage3ByPi(s3Use)
						s4Try = solveStage4WithStreams(sh, sL, sR, slices, s2, s3Use, regimes.walkM, dt, stage4ScaleMode)
					}
				}
				s4 = s4Try
				s5 = solveStage5WithStreams(sh, sL, sR, slices, s2, s3Use, dt)
			} finally {
				sh.release()
				sL.release()
				sR.release()
			}
		} else {
			s4 = Stage4Res(available = false, reason = "no_ortho_arrays")
			s5 = Stage5Res(available = false, reason = if (s3Use.available) "no_ortho_arrays" else "stage3_unavailable")
		}

		return assembleResult(s0L, s0R, s1, s2, s3Use, s4, s5, regimes.turnThrDps)
	}

	private fun emptyUnavailableResult(reason: String): Result {
		val obsReasons = LinkedHashMap<String, String>()
		obsReasons["global"] = reason
		val locks = CalibV34LowerBodyLocks(available = false, obsReasons = obsReasons)
		return Result(
			locks = locks,
			mHip = null, mThL = null, mThR = null, mAnL = null, mAnR = null,
			dphiRelL = Double.NaN, dphiRelR = Double.NaN,
			dphiKneeL = Double.NaN, dphiKneeR = Double.NaN,
			dphiRelLSh = Double.NaN, dphiRelRSh = Double.NaN,
			uMidPelvM = null, uMidBoardM = null,
			uEdgesAnat = emptyMap(),
			hipsWidthN = 0,
			upperLegLM = Double.NaN, upperLegRM = Double.NaN,
			lowerLegRotLM = Double.NaN, lowerLegRotRM = Double.NaN,
			phiHipStandRad = Double.NaN,
			stage0BpL = false, stage0BpR = false,
			flippedByCueA = false, flippedByWSign = false,
			legYawSpreadDeg = Double.NaN,
			standPitchDeg = Double.NaN, standRollDeg = Double.NaN,
			stage4HipsWidthOlsM = Double.NaN,
			stage4RmsMps = Double.NaN, stage5RmsMps = Double.NaN,
			stage1RmsLMps = Double.NaN, stage1RmsRMps = Double.NaN,
			stage2RmsLMps2 = Double.NaN, stage2RmsRMps2 = Double.NaN,
		)
	}

	private fun assembleResult(
		s0L: Stage0Side,
		s0R: Stage0Side,
		s1: Stage1Res,
		s2: Stage2Res,
		s3: Stage3Res,
		s4: Stage4Res,
		s5: Stage5Res,
		turnThrDps: Double,
	): Result {
		val obsS0L = s0L.available
		val obsS0R = s0R.available
		val obsS0Both = obsS0L && obsS0R
		val bpOkL = obsS0L && s0L.bpAvailable && s0L.bendSv12.isFinite() && s0L.bendSv12 >= OBS_MIN_BEND_SV12
		val bpOkR = obsS0R && s0R.bpAvailable && s0R.bendSv12.isFinite() && s0R.bendSv12 >= OBS_MIN_BEND_SV12
		val obsS1L = s1.left.available
		val obsS1R = s1.right.available
		val obsS1Any = obsS1L || obsS1R
		val obsS2L = s2.left.available
		val obsS2R = s2.right.available
		val obsS2Both = obsS2L && obsS2R
		val obsS3 = s3.available && s3.nLegsUsed >= 2 && bpOkL && bpOkR
		val obsS4 = s4.available
		val obsS5 = s5.available

		val mountLocked = obsS0Both && obsS2Both && obsS3 && obsS4 && obsS5
		val hipsWidthLocked = obsS4
		val upperLegLocked = obsS2Both &&
			s2.meanUpperLegM.isFinite() &&
			s2.meanUpperLegM in UPPER_LEG_MIN_M..UPPER_LEG_MAX_M
		val lowerLegLocked = obsS1Any &&
			s1.meanLenM.isFinite() &&
			s1.meanLenM in LOWER_LEG_ROT_MIN_M..LOWER_LEG_ROT_MAX_M

		val reasons = LinkedHashMap<String, String>()
		if (!obsS0L) reasons["stage0_L"] = s0L.reason ?: "unavailable"
		if (!obsS0R) reasons["stage0_R"] = s0R.reason ?: "unavailable"
		if (!bpOkL) reasons["stage0_bp_L"] = s0L.bpReason ?: "low_bend_sv12"
		if (!bpOkR) reasons["stage0_bp_R"] = s0R.bpReason ?: "low_bend_sv12"
		if (!obsS1L) reasons["stage1_L"] = s1.left.reason ?: "unavailable"
		if (!obsS1R) reasons["stage1_R"] = s1.right.reason ?: "unavailable"
		if (!obsS2L) reasons["stage2_L"] = s2.left.reason ?: "unavailable"
		if (!obsS2R) reasons["stage2_R"] = s2.right.reason ?: "unavailable"
		if (!obsS3) reasons["stage3"] = s3.reason ?: "requires_bilateral_bend_planes"
		if (!obsS4) reasons["stage4"] = s4.reason ?: "unavailable"
		if (!obsS5) reasons["stage5"] = s5.reason ?: "unavailable"
		if (obsS2Both && !upperLegLocked) reasons["upper_leg"] = "out_of_anatomical_range"
		if (obsS1Any && !lowerLegLocked) reasons["lower_leg"] = "out_of_anatomical_range"

		var mHipOut: DoubleArray? = null
		var mThLOut: DoubleArray? = null
		var mThROut: DoubleArray? = null
		var mAnLOut: DoubleArray? = null
		var mAnROut: DoubleArray? = null
		var uMidPelvOut: DoubleArray? = null
		var uMidBoardOut: DoubleArray? = null
		var dphiArrOut: DoubleArray? = null
		var uEdgesBoardOut: Map<Pair<Int, Int>, Pair<DoubleArray, DoubleArray>> = emptyMap()
		var uEdgesAnatOut: Map<Pair<Int, Int>, Pair<DoubleArray, DoubleArray>> = emptyMap()
		var lockedSlots = IntArray(0)
		var lockedYawSlots = IntArray(0)
		var lockedEdges: List<Pair<Int, Int>> = emptyList()

		val dphiL = if (obsS2L) s2.left.dphiRad else Double.NaN
		val dphiR = if (obsS2R) s2.right.dphiRad else Double.NaN
		val dphiKL = if (obsS0L) s0L.dphiKneeRad else Double.NaN
		val dphiKR = if (obsS0R) s0R.dphiKneeRad else Double.NaN
		val dphiLSh = if (obsS0L && obsS2L) wrapRad(dphiL + dphiKL) else Double.NaN
		val dphiRSh = if (obsS0R && obsS2R) wrapRad(dphiR + dphiKR) else Double.NaN

		if (mountLocked) {
			val wHip = s4.hipsWidthM
			val uMidPelv = s5.uMidPelvM!!.copyOf()
			val uMidBoard = s5.uMidBoardM!!.copyOf()
			val mHip = s3.mHip!!.copyOf()
			val xHipB = s3.xHipBoard!!
			val mThL = s0L.mTh!!.copyOf()
			val mThR = s0R.mTh!!.copyOf()
			val mAnL = s0L.mAn!!.copyOf()
			val mAnR = s0R.mAn!!.copyOf()

			val uHipLPelv = doubleArrayOf(uMidPelv[0] - 0.5 * wHip, uMidPelv[1], uMidPelv[2])
			val uHipRPelv = doubleArrayOf(uMidPelv[0] + 0.5 * wHip, uMidPelv[1], uMidPelv[2])
			val uHipLBoard = doubleArrayOf(
				uMidBoard[0] - 0.5 * wHip * xHipB[0],
				uMidBoard[1] - 0.5 * wHip * xHipB[1],
				uMidBoard[2] - 0.5 * wHip * xHipB[2],
			)
			val uHipRBoard = doubleArrayOf(
				uMidBoard[0] + 0.5 * wHip * xHipB[0],
				uMidBoard[1] + 0.5 * wHip * xHipB[1],
				uMidBoard[2] + 0.5 * wHip * xHipB[2],
			)
			val uThHipLB = s2.left.uThHipBoard!!.copyOf()
			val uThHipRB = s2.right.uThHipBoard!!.copyOf()
			val uThKneeLB = s0L.uThKneeBoard!!.copyOf()
			val uAnKneeLB = s0L.uAnKneeBoard!!.copyOf()
			val uThKneeRB = s0R.uThKneeBoard!!.copyOf()
			val uAnKneeRB = s0R.uAnKneeBoard!!.copyOf()

			mHipOut = mHip
			mThLOut = mThL
			mThROut = mThR
			mAnLOut = mAnL
			mAnROut = mAnR
			uMidPelvOut = uMidPelv
			uMidBoardOut = uMidBoard

			val dphiArr = DoubleArray(NUM_IMU)
			dphiArr[IMU_HIP] = 0.0
			dphiArr[IMU_L_TH] = dphiL
			dphiArr[IMU_R_TH] = dphiR
			dphiArr[IMU_L_SH] = dphiLSh
			dphiArr[IMU_R_SH] = dphiRSh
			dphiArrOut = dphiArr

			val eb = LinkedHashMap<Pair<Int, Int>, Pair<DoubleArray, DoubleArray>>()
			eb[IMU_HIP to IMU_L_TH] = uHipLBoard to uThHipLB
			eb[IMU_HIP to IMU_R_TH] = uHipRBoard to uThHipRB
			eb[IMU_L_TH to IMU_L_SH] = uThKneeLB to uAnKneeLB
			eb[IMU_R_TH to IMU_R_SH] = uThKneeRB to uAnKneeRB
			uEdgesBoardOut = eb

			val ea = LinkedHashMap<Pair<Int, Int>, Pair<DoubleArray, DoubleArray>>()
			ea[IMU_HIP to IMU_L_TH] = uHipLPelv to mat3MulVec(mThL, uThHipLB)
			ea[IMU_HIP to IMU_R_TH] = uHipRPelv to mat3MulVec(mThR, uThHipRB)
			ea[IMU_L_TH to IMU_L_SH] = mat3MulVec(mThL, uThKneeLB) to mat3MulVec(mAnL, uAnKneeLB)
			ea[IMU_R_TH to IMU_R_SH] = mat3MulVec(mThR, uThKneeRB) to mat3MulVec(mAnR, uAnKneeRB)
			uEdgesAnatOut = ea

			// Lock ONLY M_hip (HIP dy/dx/dz); p8 owns M_th and M_an for L_TH/R_TH/L_SH/R_SH
			lockedSlots = intArrayOf(IMU_HIP)
			lockedYawSlots = intArrayOf(IMU_HIP, IMU_L_TH, IMU_R_TH, IMU_L_SH, IMU_R_SH)
			lockedEdges = listOf(
				IMU_HIP to IMU_L_TH,
				IMU_HIP to IMU_R_TH,
				IMU_L_TH to IMU_L_SH,
				IMU_R_TH to IMU_R_SH,
			)
		}

		val locks = CalibV34LowerBodyLocks(
			available = true,
			mountLocked = mountLocked,
			hipsWidthLocked = hipsWidthLocked,
			upperLegLocked = upperLegLocked,
			lowerLegLocked = lowerLegLocked,
			stage0L = obsS0L,
			stage0R = obsS0R,
			stage1L = obsS1L,
			stage1R = obsS1R,
			stage2L = obsS2L,
			stage2R = obsS2R,
			stage3 = obsS3,
			stage4 = obsS4,
			stage5 = obsS5,
			lockedSlots = lockedSlots,
			lockedYawSlots = lockedYawSlots,
			lockedEdges = lockedEdges,
			hipsWidthM = if (hipsWidthLocked) s4.hipsWidthM else Double.NaN,
			upperLegM = if (upperLegLocked) s2.meanUpperLegM else Double.NaN,
			lowerLegRotM = if (lowerLegLocked) s1.meanLenM else Double.NaN,
			uMidPelvM = uMidPelvOut,
			uMidBoardM = uMidBoardOut,
			mHip = mHipOut,
			dphiRelRad = dphiArrOut,
			uEdgesBoard = uEdgesBoardOut,
			obsReasons = reasons,
			turnThrDps = turnThrDps,
		)

		return Result(
			locks = locks,
			mHip = mHipOut,
			mThL = mThLOut,
			mThR = mThROut,
			mAnL = mAnLOut,
			mAnR = mAnROut,
			dphiRelL = dphiL,
			dphiRelR = dphiR,
			dphiKneeL = dphiKL,
			dphiKneeR = dphiKR,
			dphiRelLSh = dphiLSh,
			dphiRelRSh = dphiRSh,
			uMidPelvM = uMidPelvOut,
			uMidBoardM = uMidBoardOut,
			uEdgesAnat = uEdgesAnatOut,
			hipsWidthN = s4.n,
			upperLegLM = if (obsS2L) s2.left.upperLegLenM else Double.NaN,
			upperLegRM = if (obsS2R) s2.right.upperLegLenM else Double.NaN,
			lowerLegRotLM = if (obsS1L) s1.left.lowerLegRotLenM else Double.NaN,
			lowerLegRotRM = if (obsS1R) s1.right.lowerLegRotLenM else Double.NaN,
			phiHipStandRad = if (s3.available) s3.phiHipRad else Double.NaN,
			stage0BpL = bpOkL,
			stage0BpR = bpOkR,
			flippedByCueA = s3.flippedByCueA,
			flippedByWSign = s3.flippedByWSign,
			legYawSpreadDeg = s3.legYawSpreadDeg,
			standPitchDeg = s3.standPitchDeg,
			standRollDeg = s3.standRollDeg,
			stage4HipsWidthOlsM = s4.hipsWidthOlsM,
			stage4RmsMps = s4.rmsMps,
			stage5RmsMps = s5.rmsMps,
			stage1RmsLMps = s1.left.rmsMps,
			stage1RmsRMps = s1.right.rmsMps,
			stage2RmsLMps2 = s2.left.rmsMps2,
			stage2RmsRMps2 = s2.right.rmsMps2,
		)
	}

	// -----------------------------------------------------------------------
	// Auto regime detection (port of detect_regimes)
	// -----------------------------------------------------------------------

	private fun detectRegimes(
		precond: CalibV34PrecondResult,
		balance: CalibV34BalanceResult,
		regimes: CalibV34RegimesResult,
		dt: Double,
	): RegimesData {
		val n = precond.nGrid
		val hipPs = precond.sensors[imuToSensor(IMU_HIP)]
		if (hipPs == null || !hipPs.present) {
			val z = BooleanArray(n)
			return RegimesData(z, z, z, z, z, z, z, z, 0.0, z, z)
		}
		val geomMask = balance.bandMasks[BAND_GEOM][imuToSensor(IMU_HIP)]
		val okHip = BooleanArray(n)
		val tmpM = DoubleArray(9)
		for (i in 0 until n) {
			val obs = if (geomMask != null) hasFlag(geomMask, i, FLAG_OBSERVED) else hasFlag(hipPs.flags, i, FLAG_OBSERVED)
			okHip[i] = obs && readQuatMat3(hipPs, i, tmpM)
		}

		// Prefer clean v4.1 quiet-stand weights when populated, falling back to quiet_stand_w (standMask).
		val qsClean = regimes.quietStandCleanW
		val qsAll = BooleanArray(n)
		for (i in 0 until n) {
			val isQs = if (qsClean != null) qsClean[i] > 0.5f else regimes.standMask[i]
			qsAll[i] = isQs && okHip[i]
		}
		val i0 = regimes.standAnchorCleanIdx.coerceIn(0, max(0, n - 1))
		val standRuns = contiguousRuns(qsAll, minLen = 20, mergeGap = 5)
		val standM = BooleanArray(n)
		var pickedSr: ChunkSlice? = null
		for (r in standRuns) {
			if (r.start <= i0 && i0 < r.end) {
				pickedSr = r
				break
			}
		}
		var qsCount = 0
		for (b in qsAll) if (b) qsCount++
		if (pickedSr != null) {
			for (i in pickedSr.start until pickedSr.end) standM[i] = true
		} else if (qsCount >= 20) {
			System.arraycopy(qsAll, 0, standM, 0, n)
		} else {
			val lo = max(0, i0 - 50)
			val hi = min(n, i0 + 50)
			for (i in lo until hi) standM[i] = okHip[i]
		}

		val walkMotion = regimes.walkMotionW
		val walkM = BooleanArray(n)
		for (i in 0 until n) {
			walkM[i] = regimes.walkSwingW[i] > 0.5f || (walkMotion != null && walkMotion[i] > 0.5f)
		}
		val bendCleanSrc = regimes.bendExcCleanW ?: regimes.bendExcW
		val bendAllM = BooleanArray(n)
		val bendCleanM = BooleanArray(n)
		for (i in 0 until n) {
			if (!walkM[i]) {
				bendAllM[i] = regimes.bendExcW[i] > 0.5f
				bendCleanM[i] = bendCleanSrc[i] > 0.5f
			}
		}

		var bendRuns = contiguousRuns(bendCleanM, minLen = 150, mergeGap = 50)
		if (bendRuns.isEmpty()) {
			bendRuns = contiguousRuns(bendCleanM, minLen = 50, mergeGap = 50)
		}

		val wHip = computeOmegaWorldCd(hipPs, okHip, dt)
		val rH0 = meanRotationFromSensor(hipPs, standM, okHip) ?: identity3()
		val bend1M = pickPrimaryBendEpisode(hipPs, okHip, wHip, rH0, bendRuns, n)

		val dynamicM = BooleanArray(n)
		for (i in 0 until n) {
			val isQs = if (qsClean != null) qsClean[i] > 0.5f else regimes.standMask[i]
			dynamicM[i] = !isQs
		}

		val turnThr = computeTurnThresholdDps(wHip, okHip, walkM, dynamicM, dt)
		val turnM = BooleanArray(n)
		val straightM = BooleanArray(n)
		classifyTurnStraight(wHip, dynamicM, turnThr, dt, turnM, straightM)

		val plantedBendL = BooleanArray(n)
		val plantedBendR = BooleanArray(n)
		for (i in 0 until n) {
			val bx = regimes.bendExcW[i] > 0.5f
			plantedBendL[i] = bx && regimes.plantedLW[i] > 0.5f
			plantedBendR[i] = bx && regimes.plantedRW[i] > 0.5f
		}

		return RegimesData(
			standM = standM,
			bend1M = bend1M,
			bendAllM = bendAllM,
			bendCleanM = bendCleanM,
			walkM = walkM,
			dynamicM = dynamicM,
			turnM = turnM,
			straightM = straightM,
			turnThrDps = turnThr,
			plantedBendL = plantedBendL,
			plantedBendR = plantedBendR,
		)
	}

	private fun pickPrimaryBendEpisode(
		hipPs: CalibV34PrecondSensor,
		okHip: BooleanArray,
		wHip: Array<FloatArray>,
		rH0: DoubleArray,
		bendRuns: List<ChunkSlice>,
		n: Int,
	): BooleanArray {
		val bend1M = BooleanArray(n)
		val rH0T = transpose3(rH0)
		val rm = DoubleArray(9)
		val dR = DoubleArray(9)
		val rv = DoubleArray(3)
		val wx = wHip[0]
		val wy = wHip[1]
		val wz = wHip[2]

		var bestClean: ChunkSlice? = null
		var bestAny: ChunkSlice? = null
		var bestAnySv12 = -1.0
		var bestFallback: ChunkSlice? = null

		for (run in bendRuns) {
			var qCnt = 0
			for (i in run.start until run.end) {
				if (okHip[i] && wx[i].isFinite() && wy[i].isFinite() && wz[i].isFinite()) qCnt++
			}
			if (qCnt < 20) continue
			val wn = FloatArray(qCnt)
			var k = 0
			for (i in run.start until run.end) {
				if (okHip[i] && wx[i].isFinite() && wy[i].isFinite() && wz[i].isFinite()) {
					val a = wx[i].toDouble()
					val b = wy[i].toDouble()
					val c = wz[i].toDouble()
					wn[k++] = sqrt(a * a + b * b + c * c).toFloat()
				}
			}
			val medW = medianFloatInPlace(wn, qCnt)
			val c00 = DoubleArray(6) // upper-triangle symmetric covariance [00,01,02,11,12,22]
			var hiCnt = 0
			for (i in run.start until run.end) {
				if (okHip[i] && wx[i].isFinite() && wy[i].isFinite() && wz[i].isFinite()) {
					val a = wx[i].toDouble()
					val b = wy[i].toDouble()
					val c = wz[i].toDouble()
					if (sqrt(a * a + b * b + c * c) >= medW) {
						c00[0] += a * a
						c00[1] += a * b
						c00[2] += a * c
						c00[3] += b * b
						c00[4] += b * c
						c00[5] += c * c
						hiCnt++
					}
				}
			}
			if (hiCnt < 3) continue
			val sv12 = sv12FromAtA3(c00)

			var minYaw = Double.POSITIVE_INFINITY
			var maxYaw = Double.NEGATIVE_INFINITY
			var maxTilt = 0.0
			for (i in run.start until run.end) {
				if (!okHip[i] || !readQuatMat3(hipPs, i, rm)) continue
				mat3Mul(rm, rH0T, dR)
				val yaw = wrapDeg(mat3YawYxzDeg(dR))
				if (yaw < minYaw) minYaw = yaw
				if (yaw > maxYaw) maxYaw = yaw
				mat3ToRotvec(dR, rv)
				val tiltDeg = Math.toDegrees(sqrt(rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2]))
				if (tiltDeg > maxTilt) maxTilt = tiltDeg
			}
			val yawP2p = if (minYaw.isFinite() && maxYaw.isFinite()) maxYaw - minYaw else 0.0
			val isTurning = yawP2p > 30.0
			if (bestFallback == null) bestFallback = run
			if (maxTilt >= 15.0) {
				if (!isTurning && bestClean == null) bestClean = run
				if (sv12 > bestAnySv12) {
					bestAnySv12 = sv12
					bestAny = run
				}
			}
		}

		val picked = bestClean ?: bestAny ?: bestFallback
		if (picked != null) {
			for (i in picked.start until picked.end) bend1M[i] = true
		}
		return bend1M
	}

	private fun computeTurnThresholdDps(
		wHip: Array<FloatArray>,
		okHip: BooleanArray,
		walkM: BooleanArray,
		dynamicM: BooleanArray,
		dt: Double,
	): Double {
		val n = okHip.size
		val wy = wHip[1]
		val win1s = max(11, round(1.0 / dt).toInt() or 1)
		val half = win1s / 2
		val invW = 1.0 / win1s.toDouble()
		val wySm = FloatArray(n)
		var runSum = 0.0
		for (i in 0 until min(n, half)) {
			runSum += if (wy[i].isFinite()) abs(Math.toDegrees(wy[i].toDouble())) else 0.0
		}
		for (i in 0 until n) {
			val addIdx = i + half
			if (addIdx < n) {
				runSum += if (wy[addIdx].isFinite()) abs(Math.toDegrees(wy[addIdx].toDouble())) else 0.0
			}
			val subIdx = i - half - 1
			if (subIdx >= 0) {
				runSum -= if (wy[subIdx].isFinite()) abs(Math.toDegrees(wy[subIdx].toDouble())) else 0.0
			}
			wySm[i] = (runSum * invW).toFloat()
		}
		var walkCnt = 0
		for (i in 0 until n) if (walkM[i] && okHip[i]) walkCnt++
		val useWalk = walkCnt > 30
		var refCnt = 0
		for (i in 0 until n) {
			if ((if (useWalk) walkM[i] else dynamicM[i]) && okHip[i]) refCnt++
		}
		if (refCnt == 0) return 0.0
		val refVals = FloatArray(refCnt)
		var k = 0
		for (i in 0 until n) {
			if ((if (useWalk) walkM[i] else dynamicM[i]) && okHip[i]) refVals[k++] = wySm[i]
		}
		return medianFloatInPlace(refVals, refCnt)
	}

	private fun classifyTurnStraight(
		wHip: Array<FloatArray>,
		dynamicM: BooleanArray,
		turnThrDps: Double,
		dt: Double,
		turnM: BooleanArray,
		straightM: BooleanArray,
	) {
		val n = dynamicM.size
		val wy = wHip[1]
		val win1s = max(11, round(1.0 / dt).toInt() or 1)
		val half = win1s / 2
		val invW = 1.0 / win1s.toDouble()
		var runSum = 0.0
		for (i in 0 until min(n, half)) {
			runSum += if (wy[i].isFinite()) abs(Math.toDegrees(wy[i].toDouble())) else 0.0
		}
		for (i in 0 until n) {
			val addIdx = i + half
			if (addIdx < n) {
				runSum += if (wy[addIdx].isFinite()) abs(Math.toDegrees(wy[addIdx].toDouble())) else 0.0
			}
			val subIdx = i - half - 1
			if (subIdx >= 0) {
				runSum -= if (wy[subIdx].isFinite()) abs(Math.toDegrees(wy[subIdx].toDouble())) else 0.0
			}
			val sm = runSum * invW
			if (dynamicM[i]) {
				if (sm >= turnThrDps) turnM[i] = true else straightM[i] = true
			}
		}
	}

	// -----------------------------------------------------------------------
	// Stage 0: Locked Knees + Knee Bend-Plane Normal
	// -----------------------------------------------------------------------

	private fun computeKneeBendPlaneNormal(
		thPs: CalibV34PrecondSensor,
		anPs: CalibV34PrecondSensor,
		dphiKneeRad: Double,
		okPair: BooleanArray,
		bendM: BooleanArray,
		standM: BooleanArray,
		dt: Double,
	): BendPlaneRes {
		val n = okPair.size
		val okBend = BooleanArray(n)
		for (i in 0 until n) okBend[i] = okPair[i] && bendM[i]
		val wTh = computeOmegaWorldCd(thPs, okBend, dt)
		val wAn = computeOmegaWorldCd(anPs, okBend, dt, leftYawRad = dphiKneeRad)

		var qCnt = 0
		for (i in 0 until n) {
			if (okBend[i] &&
				wTh[0][i].isFinite() &&
				wTh[1][i].isFinite() &&
				wTh[2][i].isFinite() &&
				wAn[0][i].isFinite() &&
				wAn[1][i].isFinite() &&
				wAn[2][i].isFinite()
			) {
				qCnt++
			}
		}
		if (qCnt < MIN_RUN_SAMPLES) {
			return BendPlaneRes(available = false, reason = "insufficient_bend_frames", n = qCnt)
		}
		var msCnt = 0
		for (i in 0 until n) if (standM[i] && okPair[i]) msCnt++
		if (msCnt < 5) {
			return BendPlaneRes(available = false, reason = "insufficient_stand_frames", n = qCnt)
		}

		// Compute body-frame relative omega norms for median threshold
		val wnArr = FloatArray(qCnt)
		val rTh = DoubleArray(9)
		var k = 0
		for (i in 0 until n) {
			if (!okBend[i] || !wTh[0][i].isFinite() || !wAn[0][i].isFinite()) continue
			val dx = wTh[0][i].toDouble() - wAn[0][i].toDouble()
			val dy = wTh[1][i].toDouble() - wAn[1][i].toDouble()
			val dz = wTh[2][i].toDouble() - wAn[2][i].toDouble()
			wnArr[k++] = sqrt(dx * dx + dy * dy + dz * dz).toFloat()
		}
		val medWn = medianFloatInPlace(wnArr, qCnt)

		val ata = DoubleArray(6) // symmetric 3x3 upper triangle
		var hiCnt = 0
		for (i in 0 until n) {
			if (!okBend[i] || !wTh[0][i].isFinite() || !wAn[0][i].isFinite()) continue
			val rx = wTh[0][i].toDouble() - wAn[0][i].toDouble()
			val ry = wTh[1][i].toDouble() - wAn[1][i].toDouble()
			val rz = wTh[2][i].toDouble() - wAn[2][i].toDouble()
			if (sqrt(rx * rx + ry * ry + rz * rz) < medWn) continue
			if (!readQuatMat3(thPs, i, rTh)) continue
			val bx = rTh[0] * rx + rTh[3] * ry + rTh[6] * rz
			val by = rTh[1] * rx + rTh[4] * ry + rTh[7] * rz
			val bz = rTh[2] * rx + rTh[5] * ry + rTh[8] * rz
			ata[0] += bx * bx
			ata[1] += bx * by
			ata[2] += bx * bz
			ata[3] += by * by
			ata[4] += by * bz
			ata[5] += bz * bz
			hiCnt++
		}
		if (hiCnt < 3) {
			return BendPlaneRes(available = false, reason = "insufficient_hi_omega", n = qCnt)
		}

		val eig = jacobiSym3(ata)
		val sv0 = sqrt(max(0.0, eig.vals[0]))
		val sv1 = sqrt(max(0.0, eig.vals[1]))
		val sv12 = if (sv1 > 1e-12) {
			sv0 / sv1
		} else if (sv0 > 1e-12) {
			Double.POSITIVE_INFINITY
		} else {
			0.0
		}
		val axB = doubleArrayOf(eig.vecs[0], eig.vecs[3], eig.vecs[6])

		val rTh0 = meanRotationFromSensor(thPs, standM, okPair) ?: return BendPlaneRes(false, "insufficient_stand_frames", qCnt)
		val rAn0 = meanRotationFromSensor(anPs, standM, okPair, leftYawRad = dphiKneeRad) ?: return BendPlaneRes(false, "insufficient_stand_frames", qCnt)
		val rTh0T = transpose3(rTh0)

		// Orient axB by pure knee-flexion projection (rejects pure yaw turns)
		val tenDegRad = Math.toRadians(10.0)
		var anyPure = false
		var signVote = 0.0
		var bestAbsProj = -1.0
		var bestProj = 0.0
		val rAn = DoubleArray(9)
		val rAnT = DoubleArray(9)
		val t1 = DoubleArray(9)
		val t2 = DoubleArray(9)
		val rRel = DoubleArray(9)
		val rvW = DoubleArray(3)
		for (i in 0 until n) {
			if (!okBend[i] || !wTh[0][i].isFinite() || !wAn[0][i].isFinite()) continue
			if (!readQuatMat3(thPs, i, rTh)) continue
			if (!readQuatMat3LeftYaw(anPs, i, dphiKneeRad, rAn)) continue
			transpose3Into(rAn, rAnT)
			mat3Mul(rTh, rTh0T, t1)
			mat3Mul(rAn0, rAnT, t2)
			mat3Mul(t1, t2, rRel)
			mat3ToRotvec(rRel, rvW)
			val rvx = rTh[0] * rvW[0] + rTh[3] * rvW[1] + rTh[6] * rvW[2]
			val rvy = rTh[1] * rvW[0] + rTh[4] * rvW[1] + rTh[7] * rvW[2]
			val rvz = rTh[2] * rvW[0] + rTh[5] * rvW[1] + rTh[8] * rvW[2]
			val proj = rvx * axB[0] + rvy * axB[1] + rvz * axB[2]
			val rvNorm = sqrt(rvx * rvx + rvy * rvy + rvz * rvz)
			val absProj = abs(proj)
			val purity = absProj / max(rvNorm, 1e-12)
			if (absProj >= tenDegRad && purity >= 0.70) {
				anyPure = true
				signVote += proj
			}
			if (absProj > bestAbsProj) {
				bestAbsProj = absProj
				bestProj = proj
			}
		}
		val flip = if (anyPure) signVote < 0.0 else bestProj < 0.0
		val sx = if (flip) -axB[0] else axB[0]
		val sy = if (flip) -axB[1] else axB[1]
		val sz = if (flip) -axB[2] else axB[2]
		val xNorm = max(sqrt(sx * sx + sy * sy + sz * sz), 1e-15)
		val xBendB = doubleArrayOf(sx / xNorm, sy / xNorm, sz / xNorm)
		val xStandW = mat3MulVec(rTh0, xBendB)
		val nHz = sqrt(xStandW[0] * xStandW[0] + xStandW[2] * xStandW[2])
		if (!nHz.isFinite() || nHz < 1e-6) {
			return BendPlaneRes(available = false, reason = "vertical_bend_axis", n = qCnt)
		}
		val phiKneeStand = wrapRad(atan2(xStandW[2] / nHz, xStandW[0] / nHz))
		return BendPlaneRes(
			available = true,
			n = qCnt,
			sv12 = sv12,
			xBendBoard = xBendB,
			xStandW = xStandW,
			phiKneeStandRad = phiKneeStand,
			rTh0 = rTh0,
			rAn0 = rAn0,
		)
	}

	private fun buildMountingFromStandAndXbend(r0: DoubleArray, xBendBoard: DoubleArray): DoubleArray {
		val xW = mat3MulVec(r0, xBendBoard)
		val nHz = max(sqrt(xW[0] * xW[0] + xW[2] * xW[2]), 1e-15)
		val phi = wrapRad(atan2(xW[2] / nHz, xW[0] / nHz))
		val ryNeg = ryMat3(-phi)
		val r0T = transpose3(r0)
		val bMat = DoubleArray(9)
		mat3Mul(r0T, ryNeg, bMat)
		return transpose3(bMat) // M = B^T
	}

	private fun solveStage0Side(
		precond: CalibV34PrecondResult,
		balance: CalibV34BalanceResult,
		regimes: RegimesData,
		dt: Double,
		thSlot: Int,
		anSlot: Int,
		knee: CalibV34KneeSide,
		p8MBySlot: Map<Int, DoubleArray>?,
		evalMask: BooleanArray,
	): Stage0Side {
		if (!knee.available) {
			return Stage0Side(available = false, reason = "knee_solver_unavailable")
		}
		val thPs = precond.sensors[imuToSensor(thSlot)]
		val anPs = precond.sensors[imuToSensor(anSlot)]
		if (thPs == null || anPs == null || !thPs.present || !anPs.present) {
			return Stage0Side(available = false, reason = "knee_solver_unavailable")
		}
		val uThB = knee.uThBoard.copyOf()
		val uAnB = knee.uAnBoard.copyOf()
		val dphiK = wrapRad(knee.dphiRad)
		if (!allFinite3(uThB) || !allFinite3(uAnB) || !dphiK.isFinite()) {
			return Stage0Side(available = false, reason = "nonfinite_knee_offset")
		}

		val n = precond.nGrid
		val thGeomMask = balance.bandMasks[BAND_GEOM][imuToSensor(thSlot)]
		val anGeomMask = balance.bandMasks[BAND_GEOM][imuToSensor(anSlot)]
		val okSo3 = BooleanArray(n)
		val mTmp = DoubleArray(9)
		for (i in 0 until n) {
			val thObs = if (thGeomMask != null) hasFlag(thGeomMask, i, FLAG_OBSERVED) else hasFlag(thPs.flags, i, FLAG_OBSERVED)
			val anObs = if (anGeomMask != null) hasFlag(anGeomMask, i, FLAG_OBSERVED) else hasFlag(anPs.flags, i, FLAG_OBSERVED)
			okSo3[i] = thObs && anObs && readQuatMat3(thPs, i, mTmp) && readQuatMat3(anPs, i, mTmp)
		}
		var bp = computeKneeBendPlaneNormal(thPs, anPs, dphiK, okSo3, regimes.bendAllM, regimes.standM, dt)
		if (!bp.available) {
			bp = computeKneeBendPlaneNormal(thPs, anPs, dphiK, okSo3, evalMask, regimes.standM, dt)
		}

		val mTh: DoubleArray
		val mAn: DoubleArray
		val mountSrc: String
		val p8Th = p8MBySlot?.get(thSlot)
		val p8An = p8MBySlot?.get(anSlot)
		if (p8Th != null && p8An != null) {
			mTh = p8Th.copyOf()
			mAn = p8An.copyOf()
			mountSrc = "p8_locked_M"
			val xP8 = doubleArrayOf(mTh[0], mTh[1], mTh[2])
			val nXP8 = vec3Norm(xP8)
			if (nXP8.isFinite() && nXP8 > 1e-6) {
				xP8[0] /= nXP8
				xP8[1] /= nXP8
				xP8[2] /= nXP8
				val rTh0Use = bp.rTh0 ?: meanRotationFromSensor(thPs, regimes.standM, okSo3)
				val rAn0Use = bp.rAn0 ?: meanRotationFromSensor(anPs, regimes.standM, okSo3, leftYawRad = dphiK)
				if (rTh0Use != null && rAn0Use != null) {
					val xWP8 = mat3MulVec(rTh0Use, xP8)
					val nHzP8 = sqrt(xWP8[0] * xWP8[0] + xWP8[2] * xWP8[2])
					if (nHzP8.isFinite() && nHzP8 > 1e-6) {
						val phiP8 = wrapRad(atan2(xWP8[2] / nHzP8, xWP8[0] / nHzP8))
						bp = BendPlaneRes(
							available = true,
							n = bp.n,
							sv12 = bp.sv12,
							xBendBoard = xP8,
							xStandW = xWP8,
							phiKneeStandRad = phiP8,
							rTh0 = rTh0Use,
							rAn0 = rAn0Use,
						)
					}
				}
			}
		} else if (bp.available && bp.rTh0 != null && bp.rAn0 != null && bp.xBendBoard != null) {
			mTh = buildMountingFromStandAndXbend(bp.rTh0, bp.xBendBoard)
			val xW = mat3MulVec(bp.rTh0, bp.xBendBoard)
			val xNeg = mat3MulVec(ryMat3(-dphiK), xW)
			val xAnB = mat3TransposeMulVec(bp.rAn0, xNeg)
			val nAn = max(vec3Norm(xAnB), 1e-15)
			xAnB[0] /= nAn
			xAnB[1] /= nAn
			xAnB[2] /= nAn
			mAn = buildMountingFromStandAndXbend(bp.rAn0, xAnB)
			mountSrc = "knee_bend_plane"
		} else {
			mTh = identity3()
			mAn = identity3()
			mountSrc = "identity_fallback"
		}

		// Optional 10 Hz ball-joint residual diagnostics (stream & release immediately)
		val st10 = filterSlot10Hz(thPs, balance, WANT_R2)
		val sa10 = filterSlot10Hz(anPs, balance, WANT_R2)
		val bjN: Int
		val bjRms: Double
		val bjMed: Double
		try {
			var cnt = 0
			for (i in 0 until n) if (st10.ok[i] && sa10.ok[i] && evalMask[i]) cnt++
			if (cnt >= MIN_RUN_SAMPLES) {
				val cK = cos(dphiK)
				val sK = sin(dphiK)
				val rn = FloatArray(cnt)
				val r2t = st10.r2!!
				val r2a = sa10.r2!!
				var sumSq = 0.0
				var k = 0
				for (i in 0 until n) {
					if (!(st10.ok[i] && sa10.ok[i] && evalMask[i])) continue
					val acx = sa10.ax[i].toDouble() + r2MulRow(r2a, i, 0, uAnB)
					val acy = sa10.ay[i].toDouble() + r2MulRow(r2a, i, 1, uAnB)
					val acz = sa10.az[i].toDouble() + r2MulRow(r2a, i, 2, uAnB)
					val mx = cK * acx + sK * acz - st10.ax[i].toDouble()
					val my = acy - st10.ay[i].toDouble()
					val mz = -sK * acx + cK * acz - st10.az[i].toDouble()
					val fx = r2MulRow(r2t, i, 0, uThB)
					val fy = r2MulRow(r2t, i, 1, uThB)
					val fz = r2MulRow(r2t, i, 2, uThB)
					val ex = mx - fx
					val ey = my - fy
					val ez = mz - fz
					val r2Val = ex * ex + ey * ey + ez * ez
					sumSq += r2Val
					rn[k++] = sqrt(r2Val).toFloat()
				}
				bjN = cnt
				bjRms = sqrt(sumSq / cnt.toDouble())
				bjMed = medianFloatInPlace(rn, cnt)
			} else {
				bjN = cnt
				bjRms = Double.NaN
				bjMed = Double.NaN
			}
		} finally {
			st10.release()
			sa10.release()
		}

		return Stage0Side(
			available = true,
			mountSource = mountSrc,
			bpAvailable = bp.available,
			bpReason = if (bp.available) null else bp.reason,
			uThKneeBoard = uThB,
			uAnKneeBoard = uAnB,
			dphiKneeRad = dphiK,
			mTh = mTh,
			mAn = mAn,
			xBendBoard = bp.xBendBoard,
			xBendStandW = bp.xStandW,
			phiKneeStandRad = bp.phiKneeStandRad,
			rTh0 = bp.rTh0,
			rAn0 = bp.rAn0,
			bendSv12 = bp.sv12,
			ballJointN = bjN,
			ballJointRmsMps2 = bjRms,
			ballJointMedianMps2 = bjMed,
		)
	}

	// -----------------------------------------------------------------------
	// Stage 1: Lower-Leg Rotating Link (planted-ankle pivot, butter2x2 4.2 Hz)
	// -----------------------------------------------------------------------

	private fun solveStage1LowerLeg(
		precond: CalibV34PrecondResult,
		balance: CalibV34BalanceResult,
		s0L: Stage0Side,
		s0R: Stage0Side,
		regimes: RegimesData,
		dt: Double,
		detrendMode: String,
		chunkS: Double?,
		segmentMask: CalibV34SegmentMask?,
	): Stage1Res {
		val s1L = solveStage1Side(
			precond, balance, s0L, IMU_L_SH, regimes.plantedBendL, dt, detrendMode, chunkS, segmentMask,
		)
		val s1R = solveStage1Side(
			precond, balance, s0R, IMU_R_SH, regimes.plantedBendR, dt, detrendMode, chunkS, segmentMask,
		)
		var sumOls = 0.0
		var sumCau = 0.0
		var cnt = 0
		if (s1L.available) {
			sumOls += s1L.lowerLegRotLenM
			sumCau += s1L.lowerLegRotLenCauchyM
			cnt++
		}
		if (s1R.available) {
			sumOls += s1R.lowerLegRotLenM
			sumCau += s1R.lowerLegRotLenCauchyM
			cnt++
		}
		return Stage1Res(
			left = s1L,
			right = s1R,
			meanLenM = if (cnt > 0) sumOls / cnt.toDouble() else Double.NaN,
			meanLenCauchyM = if (cnt > 0) sumCau / cnt.toDouble() else Double.NaN,
		)
	}

	private fun solveStage1Side(
		precond: CalibV34PrecondResult,
		balance: CalibV34BalanceResult,
		s0: Stage0Side,
		anSlot: Int,
		plantedBendM: BooleanArray,
		dt: Double,
		detrendMode: String,
		chunkS: Double?,
		segmentMask: CalibV34SegmentMask?,
	): Stage1Side {
		if (!s0.available || s0.uAnKneeBoard == null) {
			return Stage1Side(available = false, reason = "stage0_unavailable")
		}
		val ps = precond.sensors[imuToSensor(anSlot)]
		if (ps == null || !ps.present) {
			return Stage1Side(available = false, reason = "stage0_unavailable")
		}
		val nTot = precond.nGrid
		val sa = filterSlotBand(ps, balance, BAND_STRAP_4_2HZ, WANT_R1)
		try {
			val segM = segOk(segmentMask, IMU_NAMES[anSlot], nTot)
			val mask = BooleanArray(nTot)
			for (i in 0 until nTot) mask[i] = plantedBendM[i] && sa.ok[i] && segM[i]
			val slices = buildChunkSlices(mask, dt, chunkS, MIN_RUN_SAMPLES)
			if (slices.isEmpty()) {
				return Stage1Side(available = false, reason = "no_planted_bend_segments")
			}

			var totalN = 0
			for (sl in slices) totalN += (sl.end - sl.start)

			// Build compact scalar arrays for integrated+detrended -R1d (9 floats) and Vd (3 floats)
			val r1d = Array(9) { FloatArray(totalN) }
			val vd = Array(3) { FloatArray(totalN) }
			val r1Src = sa.r1!!
			var writePos = 0
			var maxLen = 0
			for (sl in slices) if (sl.end - sl.start > maxLen) maxLen = sl.end - sl.start
			val bufR1 = DoubleArray(maxLen * 9)
			val bufV = DoubleArray(maxLen * 3)
			for (sl in slices) {
				val m = sl.end - sl.start
				integrateAndDetrendSlice(r1Src, sa.ax, sa.ay, sa.az, sl.start, m, dt, detrendMode, bufR1, bufV)
				for (k in 0 until m) {
					val idx = writePos + k
					for (c in 0 until 9) r1d[c][idx] = (-bufR1[k * 9 + c]).toFloat()
					vd[0][idx] = bufV[k * 3].toFloat()
					vd[1][idx] = bufV[k * 3 + 1].toFloat()
					vd[2][idx] = bufV[k * 3 + 2].toFloat()
				}
				writePos += m
			}

			val solOls = solveLinear3dOlsSoA(r1d, vd, totalN, d = 3)
			if (solOls.rank < 3 || !solOls.cond.isFinite() || solOls.cond > OBS_MAX_COND) {
				return Stage1Side(
					available = false,
					reason = "ill_conditioned",
					n = totalN,
					rank = solOls.rank,
					cond = solOls.cond,
				)
			}
			val rmsFit = solOls.align.rmsFit
			if (rmsFit < OBS_MIN_DRIVE_MPS) {
				return Stage1Side(available = false, reason = "low_drive", n = totalN)
			}
			val solCau = solveLinear3dCauchySoA(r1d, vd, totalN, d = 3, scaleMode = "mad", olsInit = solOls)
			val uAnKnee = s0.uAnKneeBoard
			val uPiv = solOls.x
			val uPivCau = solCau.x
			val vLlB = doubleArrayOf(
				uAnKnee[0] - uPiv[0],
				uAnKnee[1] - uPiv[1],
				uAnKnee[2] - uPiv[2],
			)
			val lenOls = vec3Norm(vLlB)
			val lenCau = sqrt(
				(uAnKnee[0] - uPivCau[0]) *
					(uAnKnee[0] - uPivCau[0]) +
					(uAnKnee[1] - uPivCau[1]) *
					(uAnKnee[1] - uPivCau[1]) +
					(uAnKnee[2] - uPivCau[2]) *
					(uAnKnee[2] - uPivCau[2]),
			)
			if (!lenOls.isFinite() || lenOls <= 0.0) {
				return Stage1Side(available = false, reason = "nonfinite_length", n = totalN)
			}
			if (lenOls > LEG_BLOWUP_MAX_M) {
				return Stage1Side(available = false, reason = "out_of_anatomical_range", n = totalN)
			}

			// Formal length uncertainty from OLS covariance
			val sigmaLen = computeStage1SigmaLen(r1d, vd, totalN, uPiv, vLlB, lenOls)
			return Stage1Side(
				available = true,
				n = totalN,
				nSegments = slices.size,
				uAnPivotBoard = uPiv,
				uAnPivotCauchyBoard = uPivCau,
				vLowerLegBoard = vLlB,
				lowerLegRotLenM = lenOls,
				lowerLegRotLenCauchyM = lenCau,
				sigmaLenM = sigmaLen,
				rank = solOls.rank,
				cond = solOls.cond,
				rmsMps = solOls.rms,
				rmsCauchyMps = solCau.rms,
				medianCauchyMps = solCau.median,
			)
		} finally {
			sa.release()
		}
	}

	private fun computeStage1SigmaLen(
		a9: Array<FloatArray>,
		b3: Array<FloatArray>,
		n: Int,
		x: DoubleArray,
		vLlB: DoubleArray,
		lenOls: Double,
	): Double {
		var ss = 0.0
		val ata = DoubleArray(9)
		for (i in 0 until n) {
			for (r in 0 until 3) {
				val a0 = a9[r * 3][i].toDouble()
				val a1 = a9[r * 3 + 1][i].toDouble()
				val a2 = a9[r * 3 + 2][i].toDouble()
				val res = b3[r][i].toDouble() - (a0 * x[0] + a1 * x[1] + a2 * x[2])
				ss += res * res
				ata[0] += a0 * a0
				ata[1] += a0 * a1
				ata[2] += a0 * a2
				ata[3] += a1 * a0
				ata[4] += a1 * a1
				ata[5] += a1 * a2
				ata[6] += a2 * a0
				ata[7] += a2 * a1
				ata[8] += a2 * a2
			}
		}
		val inv = invertSym3(ata) ?: return Double.NaN
		val s2 = ss / max(1, 3 * n - 3).toDouble()
		val invLen = 1.0 / max(lenOls, 1e-12)
		val gx = -vLlB[0] * invLen
		val gy = -vLlB[1] * invLen
		val gz = -vLlB[2] * invLen
		val cgx = inv[0] * gx + inv[1] * gy + inv[2] * gz
		val cgy = inv[3] * gx + inv[4] * gy + inv[5] * gz
		val cgz = inv[6] * gx + inv[7] * gy + inv[8] * gz
		val varLen = s2 * (gx * cgx + gy * cgy + gz * cgz)
		return sqrt(max(0.0, varLen))
	}

	// -----------------------------------------------------------------------
	// Stage 2: Thigh-to-Hip Sockets (HIP <-> L_TH, HIP <-> R_TH, butter2x2 4.2 Hz)
	// -----------------------------------------------------------------------

	private fun solveStage2HipSockets(
		precond: CalibV34PrecondResult,
		balance: CalibV34BalanceResult,
		s0L: Stage0Side,
		s0R: Stage0Side,
		walkM: BooleanArray,
		s1: Stage1Res,
		hasHip: Boolean,
		segmentMask: CalibV34SegmentMask?,
	): Stage2Res {
		if (!hasHip) {
			return Stage2Res(
				left = Stage2Side(false, "missing_hip_slot"),
				right = Stage2Side(false, "missing_hip_slot"),
				meanUpperLegM = Double.NaN,
				meanUpperLegOlsM = Double.NaN,
				fullRotatingLegMeanM = Double.NaN,
			)
		}
		val sh = filterSlotBand(precond.sensors[imuToSensor(IMU_HIP)]!!, balance, BAND_STRAP_4_2HZ, WANT_R2)
		try {
			val hipSeg = segOk(segmentMask, "HIP", precond.nGrid)
			val s2L = solveStage2Side(precond, balance, sh, s0L, IMU_L_TH, walkM, hipSeg, segmentMask)
			val s2R = solveStage2Side(precond, balance, sh, s0R, IMU_R_TH, walkM, hipSeg, segmentMask)

			var sumUl = 0.0
			var cntUl = 0
			var sumOls = 0.0
			var cntOls = 0
			if (s2L.available) {
				sumUl += s2L.upperLegLenM
				cntUl++
				if (s2L.upperLegLenOlsM.isFinite()) {
					sumOls += s2L.upperLegLenOlsM
					cntOls++
				}
			}
			if (s2R.available) {
				sumUl += s2R.upperLegLenM
				cntUl++
				if (s2R.upperLegLenOlsM.isFinite()) {
					sumOls += s2R.upperLegLenOlsM
					cntOls++
				}
			}
			val meanUl = if (cntUl > 0) sumUl / cntUl.toDouble() else Double.NaN
			val meanUlOls = if (cntOls > 0) sumOls / cntOls.toDouble() else Double.NaN
			val fullMean = if (s1.meanLenM.isFinite() && meanUl.isFinite()) s1.meanLenM + meanUl else Double.NaN
			return Stage2Res(
				left = s2L,
				right = s2R,
				meanUpperLegM = meanUl,
				meanUpperLegOlsM = meanUlOls,
				fullRotatingLegMeanM = fullMean,
			)
		} finally {
			sh.release()
		}
	}

	private fun solveStage2Side(
		precond: CalibV34PrecondResult,
		balance: CalibV34BalanceResult,
		sh: StreamSoA,
		s0: Stage0Side,
		thSlot: Int,
		walkM: BooleanArray,
		hipSeg: BooleanArray,
		segmentMask: CalibV34SegmentMask?,
	): Stage2Side {
		if (!s0.available || s0.uThKneeBoard == null) {
			return Stage2Side(available = false, reason = "stage0_unavailable")
		}
		val thPs = precond.sensors[imuToSensor(thSlot)]
		if (thPs == null || !thPs.present) {
			return Stage2Side(available = false, reason = "stage0_unavailable")
		}
		val nTot = precond.nGrid
		val thName = IMU_NAMES[thSlot]
		val edgeSegTh = segOk(segmentMask, thName, nTot)
		val edgeSegSvf = segOk(segmentMask, "SVF_HIP_$thName", nTot)
		val st = filterSlotBand(thPs, balance, BAND_STRAP_4_2HZ, WANT_R2)
		try {
			var cnt = 0
			for (i in 0 until nTot) {
				if (walkM[i] && sh.ok[i] && st.ok[i] && hipSeg[i] && edgeSegTh[i] && edgeSegSvf[i]) cnt++
			}
			if (cnt < MIN_RUN_SAMPLES) {
				return Stage2Side(available = false, reason = "insufficient_samples", n = cnt)
			}
			val idx = IntArray(cnt)
			var k = 0
			for (i in 0 until nTot) {
				if (walkM[i] && sh.ok[i] && st.ok[i] && hipSeg[i] && edgeSegTh[i] && edgeSegSvf[i]) idx[k++] = i
			}

			val solCau = solveBallJoint3d(sh, st, idx, dphiInit = 0.0, useCauchy = true, nSeed = 24)
			if (!solCau.available) {
				return Stage2Side(available = false, reason = solCau.reason, n = cnt)
			}
			val rmsFit = solCau.align.rmsFit
			if (solCau.rank < 6 || !solCau.cond.isFinite() || solCau.cond > OBS_MAX_COND || rmsFit < OBS_MIN_DRIVE_MPS2) {
				return Stage2Side(
					available = false,
					reason = "ill_conditioned_or_low_drive",
					n = solCau.n,
					rank = solCau.rank,
					cond = solCau.cond,
				)
			}
			val solOls = solveBallJoint3d(sh, st, idx, dphiInit = solCau.dphiRad, useCauchy = false, nSeed = 24)
			val uHipB = solCau.uP!!
			val uThHipB = solCau.uC!!
			val uThKnee = s0.uThKneeBoard
			val vThighB = doubleArrayOf(
				uThHipB[0] - uThKnee[0],
				uThHipB[1] - uThKnee[1],
				uThHipB[2] - uThKnee[2],
			)
			val upperLen = vec3Norm(vThighB)
			val upperLenOls = if (solOls.available && solOls.uC != null) {
				val uc = solOls.uC
				sqrt(
					(uc[0] - uThKnee[0]) *
						(uc[0] - uThKnee[0]) +
						(uc[1] - uThKnee[1]) *
						(uc[1] - uThKnee[1]) +
						(uc[2] - uThKnee[2]) *
						(uc[2] - uThKnee[2]),
				)
			} else {
				Double.NaN
			}
			if (!upperLen.isFinite() || upperLen <= 0.0) {
				return Stage2Side(available = false, reason = "nonfinite_length", n = solCau.n)
			}
			if (upperLen > LEG_BLOWUP_MAX_M) {
				return Stage2Side(available = false, reason = "out_of_anatomical_range", n = solCau.n)
			}
			return Stage2Side(
				available = true,
				n = solCau.n,
				dphiRad = solCau.dphiRad,
				dphiOlsRad = if (solOls.available) solOls.dphiRad else Double.NaN,
				uHipBoard = uHipB,
				uThHipBoard = uThHipB,
				vThighBoard = vThighB,
				upperLegLenM = upperLen,
				upperLegLenOlsM = upperLenOls,
				rank = solCau.rank,
				cond = solCau.cond,
				rmsMps2 = solCau.rms,
				medianMps2 = solCau.median,
				rmsOlsMps2 = if (solOls.available) solOls.rms else Double.NaN,
			)
		} finally {
			st.release()
		}
	}

	// -----------------------------------------------------------------------
	// Stage 3: Hip Tracker Mounting (M_hip via Cue B + Cue A 180-deg check)
	// -----------------------------------------------------------------------

	private fun solveStage3HipMounting(
		hipPs: CalibV34PrecondSensor,
		okHip: BooleanArray,
		s0L: Stage0Side,
		s0R: Stage0Side,
		s2: Stage2Res,
		regimes: RegimesData,
		dt: Double,
	): Stage3Res {
		val n = okHip.size
		val okH = BooleanArray(n)
		val tmp = DoubleArray(9)
		var msCnt = 0
		for (i in 0 until n) {
			okH[i] = okHip[i] && readQuatMat3(hipPs, i, tmp)
			if (okH[i] && regimes.standM[i]) msCnt++
		}
		if (msCnt < 5) {
			return Stage3Res(available = false, reason = "insufficient_stand_frames")
		}
		val rH0 = meanRotationFromSensor(hipPs, regimes.standM, okH)
			?: return Stage3Res(available = false, reason = "insufficient_stand_frames")
		// g_up_b = R_h0^T @ [0, 1, 0] = row 1 of R_h0
		val standPitchDeg = Math.toDegrees(atan2(rH0[5], rH0[4]))
		val standRollDeg = Math.toDegrees(atan2(-rH0[3], rH0[4]))

		var hasL = false
		var hasR = false
		var hLx = 0.0
		var hLz = 0.0
		var phiL = Double.NaN
		var hRx = 0.0
		var hRz = 0.0
		var phiR = Double.NaN

		if (s0L.available && s2.left.available && s0L.xBendStandW != null) {
			val xw = mat3MulVec(ryMat3(s2.left.dphiRad), s0L.xBendStandW)
			val nh = sqrt(xw[0] * xw[0] + xw[2] * xw[2])
			if (nh.isFinite() && nh >= 1e-6) {
				hasL = true
				hLx = xw[0] / nh
				hLz = xw[2] / nh
				phiL = wrapRad(atan2(hLz, hLx))
			}
		}
		if (s0R.available && s2.right.available && s0R.xBendStandW != null) {
			val xw = mat3MulVec(ryMat3(s2.right.dphiRad), s0R.xBendStandW)
			val nh = sqrt(xw[0] * xw[0] + xw[2] * xw[2])
			if (nh.isFinite() && nh >= 1e-6) {
				hasR = true
				hRx = xw[0] / nh
				hRz = xw[2] / nh
				phiR = wrapRad(atan2(hRz, hRx))
			}
		}

		var eRx: Double
		var eRz: Double
		val nLegsUsed: Int
		if (hasL && hasR) {
			nLegsUsed = 2
			if (hLx * hRx + hLz * hRz < 0.0) {
				hRx = -hRx
				hRz = -hRz
				phiR = wrapRad(atan2(hRz, hRx))
			}
			val sx = hLx + hRx
			val sz = hLz + hRz
			val nEr = sqrt(sx * sx + sz * sz)
			if (nEr > 1e-12) {
				eRx = sx / nEr
				eRz = sz / nEr
			} else {
				eRx = hLx
				eRz = hLz
			}
		} else if (hasL) {
			nLegsUsed = 1
			eRx = hLx
			eRz = hLz
		} else if (hasR) {
			nLegsUsed = 1
			eRx = hRx
			eRz = hRz
		} else {
			return Stage3Res(available = false, reason = "no_knee_bend_normals")
		}

		var phiHipB = wrapRad(atan2(eRz, eRx))

		// Cue A diagnostic and 180-deg sign cross-check via forward-bend pelvis pitch axis SVD.
		// In RUB (+X right, +Y up, +Z back), bending forward rotates +Y -> -Z (negative around +X).
		var bendCnt = 0
		for (i in 0 until n) if (regimes.bend1M[i] && okH[i]) bendCnt++
		val bendM = if (bendCnt >= MIN_RUN_SAMPLES) regimes.bend1M else regimes.bendAllM
		var bendUseCnt = 0
		for (i in 0 until n) if (bendM[i] && okH[i]) bendUseCnt++

		var cueAAvail = false
		var cueASv12 = Double.NaN
		var cueADiffDeg = Double.NaN
		var flippedByCueA = false

		if (bendUseCnt >= MIN_RUN_SAMPLES) {
			val okB = BooleanArray(n)
			for (i in 0 until n) okB[i] = okH[i] && bendM[i]
			val wHip = computeOmegaWorldCd(hipPs, okB, dt)
			val cue = evalCueABendSign(hipPs, okB, wHip, rH0)
			if (cue != null) {
				cueAAvail = true
				cueASv12 = cue.sv12
				val phiA = cue.phiRad
				cueADiffDeg = wrapDeg(Math.toDegrees(phiA - phiHipB))
				if (cueASv12 >= 2.0 && abs(cueADiffDeg) > 90.0) {
					phiHipB = wrapRad(phiHipB + PI)
					if (hasL) phiL = wrapRad(phiL + PI)
					if (hasR) phiR = wrapRad(phiR + PI)
					cueADiffDeg = wrapDeg(Math.toDegrees(phiA - phiHipB))
					flippedByCueA = true
				}
			}
		}

		val bHip = DoubleArray(9)
		mat3Mul(transpose3(rH0), ryMat3(-phiHipB), bHip)
		val mHip = transpose3(bHip)
		val xHipBoard = doubleArrayOf(bHip[0], bHip[3], bHip[6])
		val xHipUpr = mat3MulVec(rH0, xHipBoard)
		val toeOutL = if (hasL) -wrapDeg(Math.toDegrees(phiL - phiHipB)) else Double.NaN
		val toeOutR = if (hasR) wrapDeg(Math.toDegrees(phiR - phiHipB)) else Double.NaN
		val spread = if (hasL && hasR) wrapDeg(Math.toDegrees(phiR - phiL)) else Double.NaN

		return Stage3Res(
			available = true,
			nLegsUsed = nLegsUsed,
			nStand = msCnt,
			rH0 = rH0,
			standPitchDeg = standPitchDeg,
			standRollDeg = standRollDeg,
			phiHipRad = phiHipB,
			mHip = mHip,
			bHip = bHip,
			xHipBoard = xHipBoard,
			xHipUpr = xHipUpr,
			toeOutLDeg = toeOutL,
			toeOutRDeg = toeOutR,
			flippedByCueA = flippedByCueA,
			flippedByWSign = false,
			legYawSpreadDeg = spread,
			cueAAvailable = cueAAvail,
			cueASv12 = cueASv12,
			cueADiffDeg = cueADiffDeg,
		)
	}

	private class CueARes(val phiRad: Double, val sv12: Double)

	private fun evalCueABendSign(
		hipPs: CalibV34PrecondSensor,
		okB: BooleanArray,
		wHip: Array<FloatArray>,
		rH0: DoubleArray,
	): CueARes? {
		val n = okB.size
		val wx = wHip[0]
		val wy = wHip[1]
		val wz = wHip[2]
		var qCnt = 0
		for (i in 0 until n) {
			if (okB[i] && wx[i].isFinite() && wy[i].isFinite() && wz[i].isFinite()) qCnt++
		}
		if (qCnt < MIN_RUN_SAMPLES) return null
		val wn = FloatArray(qCnt)
		var k = 0
		for (i in 0 until n) {
			if (okB[i] && wx[i].isFinite() && wy[i].isFinite() && wz[i].isFinite()) {
				val a = wx[i].toDouble()
				val b = wy[i].toDouble()
				val c = wz[i].toDouble()
				wn[k++] = sqrt(a * a + b * b + c * c).toFloat()
			}
		}
		val medWn = medianFloatInPlace(wn, qCnt)
		val ata = DoubleArray(6)
		var hiCnt = 0
		for (i in 0 until n) {
			if (!okB[i] || !wx[i].isFinite() || !wy[i].isFinite() || !wz[i].isFinite()) continue
			val a = wx[i].toDouble()
			val b = wy[i].toDouble()
			val c = wz[i].toDouble()
			if (sqrt(a * a + b * b + c * c) < medWn) continue
			ata[0] += a * a
			ata[1] += a * b
			ata[2] += a * c
			ata[3] += b * b
			ata[4] += b * c
			ata[5] += c * c
			hiCnt++
		}
		if (hiCnt < 3) return null
		val eig = jacobiSym3(ata)
		val sv0 = sqrt(max(0.0, eig.vals[0]))
		val sv1 = sqrt(max(0.0, eig.vals[1]))
		val sv12 = if (sv1 > 1e-12) {
			sv0 / sv1
		} else if (sv0 > 1e-12) {
			Double.POSITIVE_INFINITY
		} else {
			0.0
		}
		val bx = eig.vecs[0]
		val bz = eig.vecs[6]
		val ne = sqrt(bx * bx + bz * bz)
		if (ne <= 1e-6) return null
		val ex = bx / ne
		val ez = bz / ne

		val rH0T = transpose3(rH0)
		val rm = DoubleArray(9)
		val dR = DoubleArray(9)
		val rv = DoubleArray(3)
		val eightDeg = Math.toRadians(8.0)
		var anyPure = false
		var signVote = 0.0
		var bestAbs = -1.0
		var bestProj = 0.0
		for (i in 0 until n) {
			if (!okB[i] || !wx[i].isFinite() || !wy[i].isFinite() || !wz[i].isFinite()) continue
			if (!readQuatMat3(hipPs, i, rm)) continue
			mat3Mul(rm, rH0T, dR)
			mat3ToRotvec(dR, rv)
			val proj = rv[0] * ex + rv[2] * ez
			val rvNorm = sqrt(rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2])
			val ap = abs(proj)
			if (ap >= eightDeg && ap / max(rvNorm, 1e-12) >= 0.60) {
				anyPure = true
				signVote += proj
			}
			if (ap > bestAbs) {
				bestAbs = ap
				bestProj = proj
			}
		}
		val flip = if (anyPure) signVote > 0.0 else bestProj > 0.0
		val rx = if (flip) -ex else ex
		val rz = if (flip) -ez else ez
		return CueARes(wrapRad(atan2(rz, rx)), sv12)
	}

	private fun flipStage3ByPi(s3: Stage3Res): Stage3Res {
		val rH0 = s3.rH0!!
		val phiNew = wrapRad(s3.phiHipRad + PI)
		val bNew = DoubleArray(9)
		mat3Mul(transpose3(rH0), ryMat3(-phiNew), bNew)
		val mNew = transpose3(bNew)
		val xHipB = doubleArrayOf(bNew[0], bNew[3], bNew[6])
		val xHipU = mat3MulVec(rH0, xHipB)
		return Stage3Res(
			available = true,
			nLegsUsed = s3.nLegsUsed,
			nStand = s3.nStand,
			rH0 = rH0,
			standPitchDeg = s3.standPitchDeg,
			standRollDeg = s3.standRollDeg,
			phiHipRad = phiNew,
			mHip = mNew,
			bHip = bNew,
			xHipBoard = xHipB,
			xHipUpr = xHipU,
			toeOutLDeg = s3.toeOutLDeg,
			toeOutRDeg = s3.toeOutRDeg,
			flippedByCueA = s3.flippedByCueA,
			flippedByWSign = true,
			legYawSpreadDeg = s3.legYawSpreadDeg,
			cueAAvailable = s3.cueAAvailable,
			cueASv12 = s3.cueASv12,
			cueADiffDeg = s3.cueADiffDeg,
		)
	}

	// -----------------------------------------------------------------------
	// Stages 4 & 5: Streaming orthogonal vel-integrated hip width & u_mid
	// -----------------------------------------------------------------------

	private fun buildOrthoSegMask(segmentMask: CalibV34SegmentMask?, nTot: Int): BooleanArray {
		val m = BooleanArray(nTot) { true }
		if (segmentMask == null || segmentMask.isEmpty()) return m
		val keys = arrayOf("HIP", "L_TH", "R_TH", "SVF_HIP_L_TH", "SVF_HIP_R_TH")
		for (key in keys) {
			val sm = segmentMask.get(key)
			if (sm != null && sm.size == nTot) {
				for (i in 0 until nTot) if (!sm[i]) m[i] = false
			}
		}
		return m
	}

	private class OrthoFrameCache(
		val sh: StreamSoA,
		val sL: StreamSoA,
		val sR: StreamSoA,
		val slices: List<ChunkSlice>,
		val totalN: Int,
		val rPh: DoubleArray,
		val rPhL: DoubleArray,
		val rPhR: DoubleArray,
		val bHip: DoubleArray,
		val uL: DoubleArray,
		val uR: DoubleArray,
		val vhBuf: DoubleArray,
		val ihBuf: DoubleArray,
		val vlBuf: DoubleArray,
		val ilBuf: DoubleArray,
		val vrBuf: DoubleArray,
		val irBuf: DoubleArray,
		val dt: Double,
	)

	private fun makeOrthoCache(
		sh: StreamSoA,
		sL: StreamSoA,
		sR: StreamSoA,
		slices: List<ChunkSlice>,
		s2: Stage2Res,
		s3: Stage3Res,
		dt: Double,
	): OrthoFrameCache {
		var totalN = 0
		var maxLen = 0
		for (sl in slices) {
			val m = sl.end - sl.start
			totalN += m
			if (m > maxLen) maxLen = m
		}
		val phiHip = s3.phiHipRad
		return OrthoFrameCache(
			sh = sh, sL = sL, sR = sR, slices = slices, totalN = totalN,
			rPh = ryMat3(phiHip),
			rPhL = ryMat3(phiHip + s2.left.dphiRad),
			rPhR = ryMat3(phiHip + s2.right.dphiRad),
			bHip = s3.bHip!!,
			uL = s2.left.uThHipBoard!!,
			uR = s2.right.uThHipBoard!!,
			vhBuf = DoubleArray(maxLen * 9),
			ihBuf = DoubleArray(maxLen * 3),
			vlBuf = DoubleArray(maxLen * 9),
			ilBuf = DoubleArray(maxLen * 3),
			vrBuf = DoubleArray(maxLen * 9),
			irBuf = DoubleArray(maxLen * 3),
			dt = dt,
		)
	}

	/** Compute one slice's (V_h_pelv[k*9], y_diff[k*3], y_sum[k*3]) in place. */
	private fun computeOrthoSlice(
		oc: OrthoFrameCache,
		sl: ChunkSlice,
		outVh: DoubleArray,
		outYDiff: DoubleArray,
		outYSum: DoubleArray,
	): Int {
		val m = sl.end - sl.start
		integrateAndDetrendSlice(oc.sh.r1!!, oc.sh.ax, oc.sh.ay, oc.sh.az, sl.start, m, oc.dt, "lin", oc.vhBuf, oc.ihBuf)
		integrateAndDetrendSlice(oc.sL.r1!!, oc.sL.ax, oc.sL.ay, oc.sL.az, sl.start, m, oc.dt, "lin", oc.vlBuf, oc.ilBuf)
		integrateAndDetrendSlice(oc.sR.r1!!, oc.sR.ax, oc.sR.ay, oc.sR.az, sl.start, m, oc.dt, "lin", oc.vrBuf, oc.irBuf)

		val rPh = oc.rPh
		val rPhL = oc.rPhL
		val rPhR = oc.rPhR
		val bH = oc.bHip
		val uL = oc.uL
		val uR = oc.uR
		val tmp9 = DoubleArray(9)
		val mat9 = DoubleArray(9)
		val vTmp = DoubleArray(3)
		for (k in 0 until m) {
			val o9 = k * 9
			val o3 = k * 3
			// V_h_pelv = R_ph @ Vh_d @ B_hip
			mat3MulOff(rPh, 0, oc.vhBuf, o9, tmp9, 0)
			mat3MulOff(tmp9, 0, bH, 0, mat9, 0)
			System.arraycopy(mat9, 0, outVh, o9, 9)

			// I_h_pelv = R_ph @ Ih_d
			val ihx = rPh[0] * oc.ihBuf[o3] + rPh[1] * oc.ihBuf[o3 + 1] + rPh[2] * oc.ihBuf[o3 + 2]
			val ihy = rPh[3] * oc.ihBuf[o3] + rPh[4] * oc.ihBuf[o3 + 1] + rPh[5] * oc.ihBuf[o3 + 2]
			val ihz = rPh[6] * oc.ihBuf[o3] + rPh[7] * oc.ihBuf[o3 + 1] + rPh[8] * oc.ihBuf[o3 + 2]

			// v_L_pelv = R_ph_L @ (IL_d + VL_d @ u_L)
			vTmp[0] = oc.ilBuf[o3] + oc.vlBuf[o9] * uL[0] + oc.vlBuf[o9 + 1] * uL[1] + oc.vlBuf[o9 + 2] * uL[2]
			vTmp[1] = oc.ilBuf[o3 + 1] + oc.vlBuf[o9 + 3] * uL[0] + oc.vlBuf[o9 + 4] * uL[1] + oc.vlBuf[o9 + 5] * uL[2]
			vTmp[2] = oc.ilBuf[o3 + 2] + oc.vlBuf[o9 + 6] * uL[0] + oc.vlBuf[o9 + 7] * uL[1] + oc.vlBuf[o9 + 8] * uL[2]
			val vLx = rPhL[0] * vTmp[0] + rPhL[1] * vTmp[1] + rPhL[2] * vTmp[2]
			val vLy = rPhL[3] * vTmp[0] + rPhL[4] * vTmp[1] + rPhL[5] * vTmp[2]
			val vLz = rPhL[6] * vTmp[0] + rPhL[7] * vTmp[1] + rPhL[8] * vTmp[2]

			// v_R_pelv = R_ph_R @ (IR_d + VR_d @ u_R)
			vTmp[0] = oc.irBuf[o3] + oc.vrBuf[o9] * uR[0] + oc.vrBuf[o9 + 1] * uR[1] + oc.vrBuf[o9 + 2] * uR[2]
			vTmp[1] = oc.irBuf[o3 + 1] + oc.vrBuf[o9 + 3] * uR[0] + oc.vrBuf[o9 + 4] * uR[1] + oc.vrBuf[o9 + 5] * uR[2]
			vTmp[2] = oc.irBuf[o3 + 2] + oc.vrBuf[o9 + 6] * uR[0] + oc.vrBuf[o9 + 7] * uR[1] + oc.vrBuf[o9 + 8] * uR[2]
			val vRx = rPhR[0] * vTmp[0] + rPhR[1] * vTmp[1] + rPhR[2] * vTmp[2]
			val vRy = rPhR[3] * vTmp[0] + rPhR[4] * vTmp[1] + rPhR[5] * vTmp[2]
			val vRz = rPhR[6] * vTmp[0] + rPhR[7] * vTmp[1] + rPhR[8] * vTmp[2]

			outYDiff[o3] = vRx - vLx
			outYDiff[o3 + 1] = vRy - vLy
			outYDiff[o3 + 2] = vRz - vLz
			outYSum[o3] = 0.5 * (vRx + vLx) - ihx
			outYSum[o3 + 1] = 0.5 * (vRy + vLy) - ihy
			outYSum[o3 + 2] = 0.5 * (vRz + vLz) - ihz
		}
		return m
	}

	private fun checkStage4OlsSign(
		sh: StreamSoA,
		sL: StreamSoA,
		sR: StreamSoA,
		slices: List<ChunkSlice>,
		s2: Stage2Res,
		s3: Stage3Res,
		dt: Double,
	): Double {
		val oc = makeOrthoCache(sh, sL, sR, slices, s2, s3, dt)
		val maxLen = oc.ihBuf.size / 3
		val vh = DoubleArray(maxLen * 9)
		val yd = DoubleArray(maxLen * 3)
		val ys = DoubleArray(maxLen * 3)
		var aa = 0.0
		var ab = 0.0
		for (sl in slices) {
			val m = computeOrthoSlice(oc, sl, vh, yd, ys)
			for (k in 0 until m) {
				val o9 = k * 9
				val o3 = k * 3
				val ax = vh[o9]
				val ay = vh[o9 + 3]
				val az = vh[o9 + 6]
				aa += ax * ax + ay * ay + az * az
				ab += ax * yd[o3] + ay * yd[o3 + 1] + az * yd[o3 + 2]
			}
		}
		return if (aa > 1e-30) ab / aa else Double.NaN
	}

	private fun solveStage4WithStreams(
		sh: StreamSoA,
		sL: StreamSoA,
		sR: StreamSoA,
		slices: List<ChunkSlice>,
		s2: Stage2Res,
		s3: Stage3Res,
		walkM: BooleanArray,
		dt: Double,
		scaleMode: String,
	): Stage4Res {
		if (slices.isEmpty()) return Stage4Res(available = false, reason = "no_ortho_arrays")
		val oc = makeOrthoCache(sh, sL, sR, slices, s2, s3, dt)
		val totalN = oc.totalN
		// Compact scalar SoA arrays (each <= 317 KiB @ 792 s) for drive_x and y_diff
		val dx0 = FloatArray(totalN)
		val dx1 = FloatArray(totalN)
		val dx2 = FloatArray(totalN)
		val yd0 = FloatArray(totalN)
		val yd1 = FloatArray(totalN)
		val yd2 = FloatArray(totalN)
		val maxLen = oc.ihBuf.size / 3
		val vh = DoubleArray(maxLen * 9)
		val yd = DoubleArray(maxLen * 3)
		val ys = DoubleArray(maxLen * 3)
		var pos = 0
		for (sl in slices) {
			val m = computeOrthoSlice(oc, sl, vh, yd, ys)
			for (k in 0 until m) {
				val idx = pos + k
				val o9 = k * 9
				val o3 = k * 3
				dx0[idx] = vh[o9].toFloat()
				dx1[idx] = vh[o9 + 3].toFloat()
				dx2[idx] = vh[o9 + 6].toFloat()
				yd0[idx] = yd[o3].toFloat()
				yd1[idx] = yd[o3 + 1].toFloat()
				yd2[idx] = yd[o3 + 2].toFloat()
			}
			pos += m
		}

		val aDrive = arrayOf(dx0, dx1, dx2)
		val bDiff = arrayOf(yd0, yd1, yd2)
		val solOls = solveLinear3dOlsSoA(aDrive, bDiff, totalN, d = 1)
		if (solOls.rank < 1 || !solOls.cond.isFinite() || solOls.cond > OBS_MAX_COND || solOls.align.rmsFit < OBS_MIN_DRIVE_MPS) {
			return Stage4Res(
				available = false,
				reason = "ill_conditioned_or_low_drive",
				n = totalN,
				nSegments = slices.size,
				cond = solOls.cond,
			)
		}
		val solCau = solveLinear3dCauchySoA(aDrive, bDiff, totalN, d = 1, scaleMode = scaleMode, olsInit = solOls)
		val wM = solCau.x[0]
		if (!wM.isFinite() || wM <= 0.0) {
			return Stage4Res(
				available = false,
				reason = "nonpositive_or_nonfinite_width",
				n = totalN,
				nSegments = slices.size,
			)
		}
		if (wM < HIPS_WIDTH_MIN_M || wM > HIPS_WIDTH_MAX_M) {
			return Stage4Res(
				available = false,
				reason = "out_of_anatomical_range",
				n = totalN,
				nSegments = slices.size,
			)
		}
		// Optional 3D diagnostic d_lr_3d_pelv_m via streaming Cauchy on V_h_pelv
		val dLr = solveStage4Diag3d(oc, vh, yd, ys, scaleMode)
		return Stage4Res(
			available = true,
			n = totalN,
			nSegments = slices.size,
			hipsWidthM = wM,
			hipsWidthOlsM = solOls.x[0],
			dLr3dPelvM = dLr,
			fScale = solCau.fScale,
			activeQ75Scale = solCau.activeQ75Scale,
			nActiveQ75 = solCau.nActiveQ75,
			rmsMps = solCau.rms,
			medianMps = solCau.median,
			rmsOlsMps = solOls.rms,
			cond = solOls.cond,
		)
	}

	private fun solveStage4Diag3d(
		oc: OrthoFrameCache,
		vh: DoubleArray,
		yd: DoubleArray,
		ys: DoubleArray,
		scaleMode: String,
	): DoubleArray? {
		val totalN = oc.totalN
		val a9 = Array(9) { FloatArray(totalN) }
		val b3 = Array(3) { FloatArray(totalN) }
		var pos = 0
		for (sl in oc.slices) {
			val m = computeOrthoSlice(oc, sl, vh, yd, ys)
			for (k in 0 until m) {
				val idx = pos + k
				val o9 = k * 9
				val o3 = k * 3
				for (c in 0 until 9) a9[c][idx] = vh[o9 + c].toFloat()
				b3[0][idx] = yd[o3].toFloat()
				b3[1][idx] = yd[o3 + 1].toFloat()
				b3[2][idx] = yd[o3 + 2].toFloat()
			}
			pos += m
		}
		val ols = solveLinear3dOlsSoA(a9, b3, totalN, d = 3)
		val cau = solveLinear3dCauchySoA(a9, b3, totalN, d = 3, scaleMode = scaleMode, olsInit = ols)
		return cau.x
	}

	private fun solveStage5WithStreams(
		sh: StreamSoA,
		sL: StreamSoA,
		sR: StreamSoA,
		slices: List<ChunkSlice>,
		s2: Stage2Res,
		s3: Stage3Res,
		dt: Double,
	): Stage5Res {
		if (!s3.available) return Stage5Res(available = false, reason = "stage3_unavailable")
		if (slices.isEmpty()) return Stage5Res(available = false, reason = "no_ortho_arrays")
		val oc = makeOrthoCache(sh, sL, sR, slices, s2, s3, dt)
		val totalN = oc.totalN
		val a9 = Array(9) { FloatArray(totalN) }
		val b3 = Array(3) { FloatArray(totalN) }
		val maxLen = oc.ihBuf.size / 3
		val vh = DoubleArray(maxLen * 9)
		val yd = DoubleArray(maxLen * 3)
		val ys = DoubleArray(maxLen * 3)
		var pos = 0
		for (sl in slices) {
			val m = computeOrthoSlice(oc, sl, vh, yd, ys)
			for (k in 0 until m) {
				val idx = pos + k
				val o9 = k * 9
				val o3 = k * 3
				for (c in 0 until 9) a9[c][idx] = vh[o9 + c].toFloat()
				b3[0][idx] = ys[o3].toFloat()
				b3[1][idx] = ys[o3 + 1].toFloat()
				b3[2][idx] = ys[o3 + 2].toFloat()
			}
			pos += m
		}

		val solOls = solveLinear3dOlsSoA(a9, b3, totalN, d = 3)
		if (solOls.rank < 3 || !solOls.cond.isFinite() || solOls.cond > OBS_MAX_COND || solOls.align.rmsFit < OBS_MIN_DRIVE_MPS) {
			return Stage5Res(
				available = false,
				reason = "ill_conditioned_or_low_drive",
				n = totalN,
				nSegments = slices.size,
				rank = solOls.rank,
				cond = solOls.cond,
			)
		}
		val solCau = solveLinear3dCauchySoA(a9, b3, totalN, d = 3, scaleMode = "mad", olsInit = solOls)
		val uPelv = solCau.x
		if (!allFinite3(uPelv)) {
			return Stage5Res(available = false, reason = "nonfinite_u_mid", n = totalN, nSegments = slices.size)
		}
		val uBoard = mat3MulVec(s3.bHip!!, uPelv)
		return Stage5Res(
			available = true,
			n = totalN,
			nSegments = slices.size,
			uMidPelvM = uPelv,
			uMidBoardM = uBoard,
			uMidOlsPelvM = solOls.x,
			fScale = solCau.fScale,
			rmsMps = solCau.rms,
			medianMps = solCau.median,
			rmsOlsMps = solOls.rms,
			rank = solOls.rank,
			cond = solOls.cond,
		)
	}

	// -----------------------------------------------------------------------
	// Streaming 3D linear OLS / Cauchy IRLS solvers (d = 1 or d = 3)
	// -----------------------------------------------------------------------

	private fun solveLinear3dOlsSoA(
		aCols: Array<FloatArray>,
		bCols: Array<FloatArray>,
		n: Int,
		d: Int,
	): LinearSol {
		val rSize = d + 1
		val rMat = DoubleArray(rSize * rSize) // upper triangular [A | b] via Givens QR
		val row = DoubleArray(rSize)
		for (i in 0 until n) {
			for (comp in 0 until 3) {
				if (d == 1) {
					row[0] = aCols[comp][i].toDouble()
					row[1] = bCols[comp][i].toDouble()
				} else {
					val base = comp * 3
					row[0] = aCols[base][i].toDouble()
					row[1] = aCols[base + 1][i].toDouble()
					row[2] = aCols[base + 2][i].toDouble()
					row[3] = bCols[comp][i].toDouble()
				}
				givensUpdateRow(rMat, rSize, row)
			}
		}
		val x = DoubleArray(d)
		val sv = computeUpperTriSv(rMat, rSize, d)
		val rank = computeRankFromSv(sv, max(3 * n, d))
		solveUpperTriLstsq(rMat, rSize, d, rank, x)
		val svNorm = DoubleArray(sv.size) { sv[it] / sqrt(max(1, n).toDouble()) }
		val cond = if (sv.isNotEmpty() && sv[sv.size - 1] > 1e-15) sv[0] / sv[sv.size - 1] else Double.POSITIVE_INFINITY

		val rn = FloatArray(n)
		val align = computeAlignAndResSoA(aCols, bCols, n, d, x, rn)
		val rms = align.rmsRes
		val med = medianFloatInPlace(rn, n)
		return LinearSol(x, rank, svNorm, cond, rms, med, Double.NaN, Double.NaN, 0, align)
	}

	private fun solveLinear3dCauchySoA(
		aCols: Array<FloatArray>,
		bCols: Array<FloatArray>,
		n: Int,
		d: Int,
		scaleMode: String,
		olsInit: LinearSol,
		maxIter: Int = 50,
		tol: Double = 1e-12,
	): LinearSol {
		val x = olsInit.x.copyOf()
		val driveNorm = FloatArray(n)
		val rn0 = FloatArray(n)
		for (i in 0 until n) {
			var dn2 = 0.0
			var rs2 = 0.0
			for (comp in 0 until 3) {
				val fit: Double
				if (d == 1) {
					val a = aCols[comp][i].toDouble()
					dn2 += a * a
					fit = a * x[0]
				} else {
					val base = comp * 3
					val a0 = aCols[base][i].toDouble()
					val a1 = aCols[base + 1][i].toDouble()
					val a2 = aCols[base + 2][i].toDouble()
					dn2 += a0 * a0 + a1 * a1 + a2 * a2
					fit = a0 * x[0] + a1 * x[1] + a2 * x[2]
				}
				val e = fit - bCols[comp][i].toDouble()
				rs2 += e * e
			}
			driveNorm[i] = sqrt(dn2).toFloat()
			rn0[i] = sqrt(rs2).toFloat()
		}

		val q75 = quantileFloatCopy(driveNorm, n, 0.75)
		var nAct = 0
		for (i in 0 until n) if (driveNorm[i].toDouble() >= q75) nAct++
		val activeQ75Scale = if (nAct >= 20) {
			val actRn = FloatArray(nAct)
			var k = 0
			for (i in 0 until n) if (driveNorm[i].toDouble() >= q75) actRn[k++] = rn0[i]
			max(1.4826 * medianFloatInPlace(actRn, nAct), 1e-9)
		} else {
			max(1.4826 * medianFloatInPlace(rn0.copyOf(), n), 1e-9)
		}

		val fixS = scaleMode == "active_q75_mad"
		var s = if (fixS) activeQ75Scale else 1.0
		val rSize = d + 1
		val rMat = DoubleArray(rSize * rSize)
		val row = DoubleArray(rSize)
		val xNew = DoubleArray(d)
		val rn = FloatArray(n)

		for (iter in 0 until maxIter) {
			for (i in 0 until n) {
				var rs2 = 0.0
				for (comp in 0 until 3) {
					val fit = if (d == 1) {
						aCols[comp][i].toDouble() * x[0]
					} else {
						val base = comp * 3
						aCols[base][i].toDouble() *
							x[0] +
							aCols[base + 1][i].toDouble() *
							x[1] +
							aCols[base + 2][i].toDouble() *
							x[2]
					}
					val e = fit - bCols[comp][i].toDouble()
					rs2 += e * e
				}
				rn[i] = sqrt(rs2).toFloat()
			}
			if (!fixS) {
				val med = medianFloatCopy(rn, n)
				s = max(1.4826 * med, 1e-12)
			}
			val invS2 = 1.0 / (s * s)
			Arrays.fill(rMat, 0.0)
			for (i in 0 until n) {
				val ri = rn[i].toDouble()
				val sw = 1.0 / sqrt(1.0 + ri * ri * invS2)
				for (comp in 0 until 3) {
					if (d == 1) {
						row[0] = sw * aCols[comp][i].toDouble()
						row[1] = sw * bCols[comp][i].toDouble()
					} else {
						val base = comp * 3
						row[0] = sw * aCols[base][i].toDouble()
						row[1] = sw * aCols[base + 1][i].toDouble()
						row[2] = sw * aCols[base + 2][i].toDouble()
						row[3] = sw * bCols[comp][i].toDouble()
					}
					givensUpdateRow(rMat, rSize, row)
				}
			}
			val sv = computeUpperTriSv(rMat, rSize, d)
			val rk = computeRankFromSv(sv, max(3 * n, d))
			solveUpperTriLstsq(rMat, rSize, d, rk, xNew)
			var dx2 = 0.0
			var xn2 = 0.0
			for (j in 0 until d) {
				val dj = xNew[j] - x[j]
				dx2 += dj * dj
				xn2 += x[j] * x[j]
				x[j] = xNew[j]
			}
			if (sqrt(dx2) < tol * max(1.0, sqrt(xn2))) break
		}

		val align = computeAlignAndResSoA(aCols, bCols, n, d, x, rn)
		val med = medianFloatInPlace(rn, n)
		return LinearSol(
			x = x,
			rank = olsInit.rank,
			svNorm = olsInit.svNorm,
			cond = olsInit.cond,
			rms = align.rmsRes,
			median = med,
			fScale = s,
			activeQ75Scale = activeQ75Scale,
			nActiveQ75 = nAct,
			align = align,
		)
	}

	private fun computeAlignAndResSoA(
		aCols: Array<FloatArray>,
		bCols: Array<FloatArray>,
		n: Int,
		d: Int,
		x: DoubleArray,
		rnOut: FloatArray,
	): AlignMetrics {
		var mBx = 0.0
		var mBy = 0.0
		var mBz = 0.0
		var mFx = 0.0
		var mFy = 0.0
		var mFz = 0.0
		var ssObs = 0.0
		var ssFitRaw = 0.0
		var ssRes = 0.0
		var dotBF = 0.0
		for (i in 0 until n) {
			val bx = bCols[0][i].toDouble()
			val by = bCols[1][i].toDouble()
			val bz = bCols[2][i].toDouble()
			val fx: Double
			val fy: Double
			val fz: Double
			if (d == 1) {
				fx = aCols[0][i].toDouble() * x[0]
				fy = aCols[1][i].toDouble() * x[0]
				fz = aCols[2][i].toDouble() * x[0]
			} else {
				fx = aCols[0][i].toDouble() * x[0] + aCols[1][i].toDouble() * x[1] + aCols[2][i].toDouble() * x[2]
				fy = aCols[3][i].toDouble() * x[0] + aCols[4][i].toDouble() * x[1] + aCols[5][i].toDouble() * x[2]
				fz = aCols[6][i].toDouble() * x[0] + aCols[7][i].toDouble() * x[1] + aCols[8][i].toDouble() * x[2]
			}
			val ex = bx - fx
			val ey = by - fy
			val ez = bz - fz
			val e2 = ex * ex + ey * ey + ez * ez
			rnOut[i] = sqrt(e2).toFloat()
			mBx += bx
			mBy += by
			mBz += bz
			mFx += fx
			mFy += fy
			mFz += fz
			ssObs += bx * bx + by * by + bz * bz
			ssFitRaw += fx * fx + fy * fy + fz * fz
			ssRes += e2
			dotBF += bx * fx + by * fy + bz * fz
		}
		if (n < 5) return AlignMetrics(false, n)
		val invN = 1.0 / n.toDouble()
		mBx *= invN
		mBy *= invN
		mBz *= invN
		mFx *= invN
		mFy *= invN
		mFz *= invN
		var ssTot = 0.0
		var ssFitC = 0.0
		var covBF = 0.0
		for (i in 0 until n) {
			val bx = bCols[0][i].toDouble() - mBx
			val by = bCols[1][i].toDouble() - mBy
			val bz = bCols[2][i].toDouble() - mBz
			val fx: Double
			val fy: Double
			val fz: Double
			if (d == 1) {
				fx = aCols[0][i].toDouble() * x[0] - mFx
				fy = aCols[1][i].toDouble() * x[0] - mFy
				fz = aCols[2][i].toDouble() * x[0] - mFz
			} else {
				fx = aCols[0][i].toDouble() * x[0] + aCols[1][i].toDouble() * x[1] + aCols[2][i].toDouble() * x[2] - mFx
				fy = aCols[3][i].toDouble() * x[0] + aCols[4][i].toDouble() * x[1] + aCols[5][i].toDouble() * x[2] - mFy
				fz = aCols[6][i].toDouble() * x[0] + aCols[7][i].toDouble() * x[1] + aCols[8][i].toDouble() * x[2] - mFz
			}
			ssTot += bx * bx + by * by + bz * bz
			ssFitC += fx * fx + fy * fy + fz * fz
			covBF += bx * fx + by * fy + bz * fz
		}
		val r2 = if (ssTot > 1e-30) 1.0 - ssRes / ssTot else Double.NaN
		val corr = if (ssTot > 1e-30 && ssFitC > 1e-30) covBF / sqrt(ssTot * ssFitC) else Double.NaN
		val slope = if (ssFitRaw > 1e-30) dotBF / ssFitRaw else Double.NaN
		return AlignMetrics(
			available = true,
			n = n,
			rmsObs = sqrt(ssObs * invN),
			rmsFit = sqrt(ssFitRaw * invN),
			rmsRes = sqrt(ssRes * invN),
			r2Total = r2,
			corr3d = corr,
			slope3d = slope,
		)
	}

	// -----------------------------------------------------------------------
	// Streaming 3D ball-joint solver (24-angle global LS + Cauchy LM)
	// -----------------------------------------------------------------------

	private fun solveBallJoint3d(
		sp: StreamSoA,
		sc: StreamSoA,
		idx: IntArray,
		dphiInit: Double,
		useCauchy: Boolean,
		nSeed: Int,
	): BallJointSol {
		val n = idx.size
		if (n < MIN_RUN_SAMPLES) return BallJointSol(false, "insufficient_samples", n = n)

		// 1) Global 24-angle linear LS seed (streaming 6x6 Givens QR, zero O(N*6) allocation)
		var bestSs = Double.POSITIVE_INFINITY
		var bestPsi = dphiInit
		val bestU = DoubleArray(6)
		val uTmp = DoubleArray(6)
		val rMat = DoubleArray(49)
		val row = DoubleArray(7)

		for (sIdx in 0..nSeed) {
			val psi = if (sIdx < nSeed) -PI + (2.0 * PI * sIdx.toDouble()) / nSeed.toDouble() else dphiInit
			val ss = evalBallJointLinSeed(sp, sc, idx, psi, rMat, row, uTmp)
			if (ss.isFinite() && allFinite(uTmp) && ss < bestSs) {
				bestSs = ss
				bestPsi = psi
				System.arraycopy(uTmp, 0, bestU, 0, 6)
			}
		}
		if (!bestSs.isFinite()) return BallJointSol(false, "singular_seed", n = n)

		val p = DoubleArray(7)
		System.arraycopy(bestU, 0, p, 0, 6)
		p[6] = bestPsi

		// 2) Nonlinear refinement with exact analytical 3x7 Jacobian (LM matching Cauchy or linear)
		var fScale = Double.NaN
		if (!useCauchy) {
			runBallJointLm(sp, sc, idx, p, fScale = 0.0, useCauchy = false)
		} else {
			fScale = ballJointMadScale(sp, sc, idx, p)
			runBallJointLm(sp, sc, idx, p, fScale = fScale, useCauchy = true)
			val fScale2 = ballJointMadScale(sp, sc, idx, p)
			if (fScale2 < 0.5 * fScale && fScale2 > 1e-13) {
				fScale = fScale2
				runBallJointLm(sp, sc, idx, p, fScale = fScale, useCauchy = true)
			}
		}
		if (!allFinite(p)) return BallJointSol(false, "nonfinite_solution", n = n)

		val uP = doubleArrayOf(p[0], p[1], p[2])
		val uC = doubleArrayOf(p[3], p[4], p[5])
		val dphi = wrapRad(p[6])

		// Final rank/cond/sv_norm at converged dphi
		evalBallJointLinSeed(sp, sc, idx, dphi, rMat, row, uTmp)
		val sv = computeUpperTriSv(rMat, 7, 6)
		val rank = computeRankFromSv(sv, max(3 * n, 6))
		val cond = if (sv.isNotEmpty() && sv[sv.size - 1] > 1e-15) sv[0] / sv[sv.size - 1] else Double.POSITIVE_INFINITY
		val svNorm = DoubleArray(sv.size) { sv[it] / sqrt(n.toDouble()) }

		val rn = FloatArray(n)
		val align = computeBallJointAlign(sp, sc, idx, uP, uC, dphi, rn)
		val med = medianFloatInPlace(rn, n)

		return BallJointSol(
			available = true,
			n = n,
			rank = rank,
			uP = uP,
			uC = uC,
			dphiRad = dphi,
			fScale = fScale,
			rms = align.rmsRes,
			median = med,
			cond = cond,
			svNorm = svNorm,
			align = align,
		)
	}

	private fun evalBallJointLinSeed(
		sp: StreamSoA,
		sc: StreamSoA,
		idx: IntArray,
		psi: Double,
		rMat: DoubleArray,
		row: DoubleArray,
		uOut: DoubleArray,
	): Double {
		Arrays.fill(rMat, 0.0)
		val c = cos(psi)
		val s = sin(psi)
		val kp = sp.r2!!
		val kc = sc.r2!!
		for (k in idx.indices) {
			val i = idx[k]
			val acx = sc.ax[i].toDouble()
			val acy = sc.ay[i].toDouble()
			val acz = sc.az[i].toDouble()
			val racx = c * acx + s * acz
			val racy = acy
			val racz = -s * acx + c * acz

			// Row 0 (X)
			row[0] = kp[0][i].toDouble()
			row[1] = kp[1][i].toDouble()
			row[2] = kp[2][i].toDouble()
			row[3] = -(c * kc[0][i].toDouble() + s * kc[6][i].toDouble())
			row[4] = -(c * kc[1][i].toDouble() + s * kc[7][i].toDouble())
			row[5] = -(c * kc[2][i].toDouble() + s * kc[8][i].toDouble())
			row[6] = racx - sp.ax[i].toDouble()
			givensUpdateRow(rMat, 7, row)

			// Row 1 (Y)
			row[0] = kp[3][i].toDouble()
			row[1] = kp[4][i].toDouble()
			row[2] = kp[5][i].toDouble()
			row[3] = -kc[3][i].toDouble()
			row[4] = -kc[4][i].toDouble()
			row[5] = -kc[5][i].toDouble()
			row[6] = racy - sp.ay[i].toDouble()
			givensUpdateRow(rMat, 7, row)

			// Row 2 (Z)
			row[0] = kp[6][i].toDouble()
			row[1] = kp[7][i].toDouble()
			row[2] = kp[8][i].toDouble()
			row[3] = -(-s * kc[0][i].toDouble() + c * kc[6][i].toDouble())
			row[4] = -(-s * kc[1][i].toDouble() + c * kc[7][i].toDouble())
			row[5] = -(-s * kc[2][i].toDouble() + c * kc[8][i].toDouble())
			row[6] = racz - sp.az[i].toDouble()
			givensUpdateRow(rMat, 7, row)
		}
		val sv = computeUpperTriSv(rMat, 7, 6)
		val rk = computeRankFromSv(sv, max(3 * idx.size, 6))
		solveUpperTriLstsq(rMat, 7, 6, rk, uOut)
		// Residual sum of squares is R[6,6]^2 for full-rank QR (re-evaluate safely if rank-deficient)
		if (rk == 6) {
			val r66 = rMat[48]
			return r66 * r66
		}
		var ss = 0.0
		for (k in idx.indices) {
			val i = idx[k]
			val vcx = sc.ax[i].toDouble() + r2MulRow(kc, i, 0, uOut, 3)
			val vcy = sc.ay[i].toDouble() + r2MulRow(kc, i, 1, uOut, 3)
			val vcz = sc.az[i].toDouble() + r2MulRow(kc, i, 2, uOut, 3)
			val ex = sp.ax[i].toDouble() + r2MulRow(kp, i, 0, uOut, 0) - (c * vcx + s * vcz)
			val ey = sp.ay[i].toDouble() + r2MulRow(kp, i, 1, uOut, 0) - vcy
			val ez = sp.az[i].toDouble() + r2MulRow(kp, i, 2, uOut, 0) - (-s * vcx + c * vcz)
			ss += ex * ex + ey * ey + ez * ez
		}
		return ss
	}

	private fun ballJointMadScale(
		sp: StreamSoA,
		sc: StreamSoA,
		idx: IntArray,
		p: DoubleArray,
	): Double {
		val n = idx.size
		val c = cos(p[6])
		val s = sin(p[6])
		val kp = sp.r2!!
		val kc = sc.r2!!
		val rn = FloatArray(n)
		for (k in 0 until n) {
			val i = idx[k]
			val vcx = sc.ax[i].toDouble() + r2MulRow(kc, i, 0, p, 3)
			val vcy = sc.ay[i].toDouble() + r2MulRow(kc, i, 1, p, 3)
			val vcz = sc.az[i].toDouble() + r2MulRow(kc, i, 2, p, 3)
			val ex = sp.ax[i].toDouble() + r2MulRow(kp, i, 0, p, 0) - (c * vcx + s * vcz)
			val ey = sp.ay[i].toDouble() + r2MulRow(kp, i, 1, p, 0) - vcy
			val ez = sp.az[i].toDouble() + r2MulRow(kp, i, 2, p, 0) - (-s * vcx + c * vcz)
			rn[k] = sqrt(ex * ex + ey * ey + ez * ez).toFloat()
		}
		return max(1.4826 * medianFloatInPlace(rn, n), 1e-12)
	}

	private fun runBallJointLm(
		sp: StreamSoA,
		sc: StreamSoA,
		idx: IntArray,
		p: DoubleArray,
		fScale: Double,
		useCauchy: Boolean,
		maxIter: Int = 80,
	) {
		val h = DoubleArray(49)
		val g = DoubleArray(7)
		val hD = DoubleArray(49)
		val dp = DoubleArray(7)
		val pTry = DoubleArray(7)
		val invS2 = if (useCauchy) 1.0 / (fScale * fScale) else 0.0
		val s2 = if (useCauchy) fScale * fScale else 1.0

		var lambda = 1e-3
		var costCur = ballJointCostAndNormal(sp, sc, idx, p, invS2, s2, useCauchy, h, g)

		for (iter in 0 until maxIter) {
			var gInf = 0.0
			for (j in 0 until 7) gInf = max(gInf, abs(g[j]))
			if (gInf < 1e-13) break

			var accepted = false
			for (sub in 0 until 14) {
				for (r in 0 until 7) {
					for (c in 0 until 7) {
						hD[r * 7 + c] = h[r * 7 + c]
					}
					val diag = max(h[r * 7 + r], 1e-12)
					hD[r * 7 + r] += lambda * diag
				}
				if (!solveLinearNxN(hD, g, 7, dp, negateRhs = true)) {
					lambda *= 10.0
					if (lambda > 1e14) break
					continue
				}
				var step2 = 0.0
				var p2 = 0.0
				for (j in 0 until 7) {
					pTry[j] = p[j] + dp[j]
					step2 += dp[j] * dp[j]
					p2 += p[j] * p[j]
				}
				val costTry = ballJointCostOnly(sp, sc, idx, pTry, invS2, s2, useCauchy)
				if (costTry.isFinite() && costTry < costCur) {
					val dCost = costCur - costTry
					System.arraycopy(pTry, 0, p, 0, 7)
					lambda = max(1e-12, lambda * 0.3)
					costCur = ballJointCostAndNormal(sp, sc, idx, p, invS2, s2, useCauchy, h, g)
					accepted = true
					if (dCost < 1e-13 * max(1.0, costCur) && sqrt(step2) < 1e-13 * max(1.0, sqrt(p2))) {
						return
					}
					break
				}
				lambda *= 5.0
				if (lambda > 1e14) break
			}
			if (!accepted) break
		}
	}

	private fun ballJointCostOnly(
		sp: StreamSoA,
		sc: StreamSoA,
		idx: IntArray,
		p: DoubleArray,
		invS2: Double,
		s2: Double,
		useCauchy: Boolean,
	): Double {
		val c = cos(p[6])
		val s = sin(p[6])
		val kp = sp.r2!!
		val kc = sc.r2!!
		var cost = 0.0
		for (k in idx.indices) {
			val i = idx[k]
			val vcx = sc.ax[i].toDouble() + r2MulRow(kc, i, 0, p, 3)
			val vcy = sc.ay[i].toDouble() + r2MulRow(kc, i, 1, p, 3)
			val vcz = sc.az[i].toDouble() + r2MulRow(kc, i, 2, p, 3)
			val rx = sp.ax[i].toDouble() + r2MulRow(kp, i, 0, p, 0) - (c * vcx + s * vcz)
			val ry = sp.ay[i].toDouble() + r2MulRow(kp, i, 1, p, 0) - vcy
			val rz = sp.az[i].toDouble() + r2MulRow(kp, i, 2, p, 0) - (-s * vcx + c * vcz)
			if (useCauchy) {
				// SciPy least_squares(loss="cauchy") applies rho(z)=ln(1+z) per scalar residual component
				cost += 0.5 * s2 * (ln(1.0 + rx * rx * invS2) + ln(1.0 + ry * ry * invS2) + ln(1.0 + rz * rz * invS2))
			} else {
				cost += 0.5 * (rx * rx + ry * ry + rz * rz)
			}
		}
		return cost
	}

	private fun ballJointCostAndNormal(
		sp: StreamSoA,
		sc: StreamSoA,
		idx: IntArray,
		p: DoubleArray,
		invS2: Double,
		s2: Double,
		useCauchy: Boolean,
		hOut: DoubleArray,
		gOut: DoubleArray,
	): Double {
		Arrays.fill(hOut, 0.0)
		Arrays.fill(gOut, 0.0)
		val c = cos(p[6])
		val s = sin(p[6])
		val kp = sp.r2!!
		val kc = sc.r2!!
		val jRow = DoubleArray(7)
		var cost = 0.0
		for (k in idx.indices) {
			val i = idx[k]
			val vcx = sc.ax[i].toDouble() + r2MulRow(kc, i, 0, p, 3)
			val vcy = sc.ay[i].toDouble() + r2MulRow(kc, i, 1, p, 3)
			val vcz = sc.az[i].toDouble() + r2MulRow(kc, i, 2, p, 3)
			val rx = sp.ax[i].toDouble() + r2MulRow(kp, i, 0, p, 0) - (c * vcx + s * vcz)
			val ry = sp.ay[i].toDouble() + r2MulRow(kp, i, 1, p, 0) - vcy
			val rz = sp.az[i].toDouble() + r2MulRow(kp, i, 2, p, 0) - (-s * vcx + c * vcz)

			// Component X
			val wx = if (useCauchy) 1.0 / (1.0 + rx * rx * invS2) else 1.0
			jRow[0] = kp[0][i].toDouble()
			jRow[1] = kp[1][i].toDouble()
			jRow[2] = kp[2][i].toDouble()
			jRow[3] = -(c * kc[0][i].toDouble() + s * kc[6][i].toDouble())
			jRow[4] = -(c * kc[1][i].toDouble() + s * kc[7][i].toDouble())
			jRow[5] = -(c * kc[2][i].toDouble() + s * kc[8][i].toDouble())
			jRow[6] = s * vcx - c * vcz
			accumNormalRow7(hOut, gOut, jRow, rx, wx)

			// Component Y
			val wy = if (useCauchy) 1.0 / (1.0 + ry * ry * invS2) else 1.0
			jRow[0] = kp[3][i].toDouble()
			jRow[1] = kp[4][i].toDouble()
			jRow[2] = kp[5][i].toDouble()
			jRow[3] = -kc[3][i].toDouble()
			jRow[4] = -kc[4][i].toDouble()
			jRow[5] = -kc[5][i].toDouble()
			jRow[6] = 0.0
			accumNormalRow7(hOut, gOut, jRow, ry, wy)

			// Component Z
			val wz = if (useCauchy) 1.0 / (1.0 + rz * rz * invS2) else 1.0
			jRow[0] = kp[6][i].toDouble()
			jRow[1] = kp[7][i].toDouble()
			jRow[2] = kp[8][i].toDouble()
			jRow[3] = -(-s * kc[0][i].toDouble() + c * kc[6][i].toDouble())
			jRow[4] = -(-s * kc[1][i].toDouble() + c * kc[7][i].toDouble())
			jRow[5] = -(-s * kc[2][i].toDouble() + c * kc[8][i].toDouble())
			jRow[6] = c * vcx + s * vcz
			accumNormalRow7(hOut, gOut, jRow, rz, wz)

			if (useCauchy) {
				cost += 0.5 * s2 * (ln(1.0 + rx * rx * invS2) + ln(1.0 + ry * ry * invS2) + ln(1.0 + rz * rz * invS2))
			} else {
				cost += 0.5 * (rx * rx + ry * ry + rz * rz)
			}
		}
		return cost
	}

	private fun accumNormalRow7(h: DoubleArray, g: DoubleArray, jRow: DoubleArray, r: Double, w: Double) {
		val wr = w * r
		for (a in 0 until 7) {
			val ja = jRow[a]
			if (ja == 0.0) continue
			g[a] += ja * wr
			val wja = w * ja
			val rowOff = a * 7
			for (b in 0 until 7) {
				h[rowOff + b] += wja * jRow[b]
			}
		}
	}

	private fun computeBallJointAlign(
		sp: StreamSoA,
		sc: StreamSoA,
		idx: IntArray,
		uP: DoubleArray,
		uC: DoubleArray,
		dphi: Double,
		rnOut: FloatArray,
	): AlignMetrics {
		val n = idx.size
		val c = cos(dphi)
		val s = sin(dphi)
		val kp = sp.r2!!
		val kc = sc.r2!!
		var mBx = 0.0
		var mBy = 0.0
		var mBz = 0.0
		var mFx = 0.0
		var mFy = 0.0
		var mFz = 0.0
		var ssObs = 0.0
		var ssFitRaw = 0.0
		var ssRes = 0.0
		var dotBF = 0.0
		for (k in 0 until n) {
			val i = idx[k]
			val vcx = sc.ax[i].toDouble() + r2MulRow(kc, i, 0, uC)
			val vcy = sc.ay[i].toDouble() + r2MulRow(kc, i, 1, uC)
			val vcz = sc.az[i].toDouble() + r2MulRow(kc, i, 2, uC)
			val bx = (c * vcx + s * vcz) - sp.ax[i].toDouble()
			val by = vcy - sp.ay[i].toDouble()
			val bz = (-s * vcx + c * vcz) - sp.az[i].toDouble()
			val fx = r2MulRow(kp, i, 0, uP)
			val fy = r2MulRow(kp, i, 1, uP)
			val fz = r2MulRow(kp, i, 2, uP)
			val ex = bx - fx
			val ey = by - fy
			val ez = bz - fz
			val e2 = ex * ex + ey * ey + ez * ez
			rnOut[k] = sqrt(e2).toFloat()
			mBx += bx
			mBy += by
			mBz += bz
			mFx += fx
			mFy += fy
			mFz += fz
			ssObs += bx * bx + by * by + bz * bz
			ssFitRaw += fx * fx + fy * fy + fz * fz
			ssRes += e2
			dotBF += bx * fx + by * fy + bz * fz
		}
		if (n < 5) return AlignMetrics(false, n)
		val invN = 1.0 / n.toDouble()
		mBx *= invN
		mBy *= invN
		mBz *= invN
		mFx *= invN
		mFy *= invN
		mFz *= invN
		var ssTot = 0.0
		var ssFitC = 0.0
		var covBF = 0.0
		for (k in 0 until n) {
			val i = idx[k]
			val vcx = sc.ax[i].toDouble() + r2MulRow(kc, i, 0, uC)
			val vcy = sc.ay[i].toDouble() + r2MulRow(kc, i, 1, uC)
			val vcz = sc.az[i].toDouble() + r2MulRow(kc, i, 2, uC)
			val bx = (c * vcx + s * vcz) - sp.ax[i].toDouble() - mBx
			val by = vcy - sp.ay[i].toDouble() - mBy
			val bz = (-s * vcx + c * vcz) - sp.az[i].toDouble() - mBz
			val fx = r2MulRow(kp, i, 0, uP) - mFx
			val fy = r2MulRow(kp, i, 1, uP) - mFy
			val fz = r2MulRow(kp, i, 2, uP) - mFz
			ssTot += bx * bx + by * by + bz * bz
			ssFitC += fx * fx + fy * fy + fz * fz
			covBF += bx * fx + by * fy + bz * fz
		}
		val r2 = if (ssTot > 1e-30) 1.0 - ssRes / ssTot else Double.NaN
		val corr = if (ssTot > 1e-30 && ssFitC > 1e-30) covBF / sqrt(ssTot * ssFitC) else Double.NaN
		val slope = if (ssFitRaw > 1e-30) dotBF / ssFitRaw else Double.NaN
		return AlignMetrics(
			available = true,
			n = n,
			rmsObs = sqrt(ssObs * invN),
			rmsFit = sqrt(ssFitRaw * invN),
			rmsRes = sqrt(ssRes * invN),
			r2Total = r2,
			corr3d = corr,
			slope3d = slope,
		)
	}

	// -----------------------------------------------------------------------
	// Filter bank helpers (10 Hz svf4 & 4.2 Hz butter2x2, 2-pass odd-padded)
	// -----------------------------------------------------------------------

	private fun filterSlot10Hz(
		ps: CalibV34PrecondSensor,
		balance: CalibV34BalanceResult,
		derivMask: Int,
	): StreamSoA {
		val geomMask = balance.bandMasks[BAND_GEOM][ps.sensorIdx]
		val n = ps.nGrid
		val okRaw = BooleanArray(n)
		for (i in 0 until n) {
			okRaw[i] = if (geomMask != null) {
				hasFlag(geomMask, i, FLAG_OBSERVED) && hasFlag(geomMask, i, FLAG_DERIV_OBS)
			} else {
				hasFlag(ps.flags, i, FLAG_OBSERVED) && hasFlag(ps.flags, i, FLAG_DERIV_OBS)
			}
		}
		return filterSensorCore(ps, okRaw, SOS_10HZ, BAND_10HZ_FC, derivMask)
	}

	private fun filterSlotBand(
		ps: CalibV34PrecondSensor,
		balance: CalibV34BalanceResult,
		band: Int,
		derivMask: Int,
	): StreamSoA {
		val bMask = balance.bandMasks[band][ps.sensorIdx]
		val n = ps.nGrid
		val okRaw = BooleanArray(n)
		for (i in 0 until n) {
			okRaw[i] = if (bMask != null) hasFlag(bMask, i, FLAG_DERIV_OBS) else hasFlag(ps.flags, i, FLAG_DERIV_OBS)
		}
		return filterSensorCore(ps, okRaw, SOS_STRAP_4_2HZ, BAND_42HZ_FC, derivMask)
	}

	private fun buildOk42MaskOnly(ps: CalibV34PrecondSensor, balance: CalibV34BalanceResult): BooleanArray {
		val s = filterSlotBand(ps, balance, BAND_STRAP_4_2HZ, 0)
		val out = s.ok
		s.release()
		return out
	}

	private fun filterSensorCore(
		ps: CalibV34PrecondSensor,
		okRaw: BooleanArray,
		sos: DoubleArray,
		fcHz: Double,
		derivMask: Int,
	): StreamSoA {
		val n = ps.nGrid
		val dt = 1.0 / GRID_FS_HZ
		val ck = BooleanArray(n)
		for (i in 0 until n) ck[i] = hasFlag(ps.flags, i, FLAG_CHUNK_OK)
		val wantPad = max(12, round(3.0 / (2.0 * PI * fcHz) * GRID_FS_HZ).toInt())
		val extBuf = DoubleArray(n + 2 * wantPad + 4)
		val src = DoubleArray(n)
		val dst = DoubleArray(n)
		val ok = okRaw.copyOf()

		val wantR1 = (derivMask and WANT_R1) != 0
		val wantR2 = (derivMask and WANT_R2) != 0
		val r1Out = if (wantR1) Array(9) { FloatArray(n) } else null
		val r2Out = if (wantR2) Array(9) { FloatArray(n) } else null

		// Filter R_lin element-by-element to avoid holding 9 full DoubleArrays simultaneously
		for (c in 0 until 9) {
			fillRlinChannel(ps, c, src)
			applySos2PassChunked(src, ck, sos, wantPad, dst, extBuf)
			for (i in 0 until n) if (!dst[i].isFinite()) ok[i] = false
			computeD1AndD2Check(dst, ck, dt, ok, r1Out?.get(c), r2Out?.get(c))
		}

		// Filter lin_acc (ax, ay, az)
		val ax = FloatArray(n)
		val ay = FloatArray(n)
		val az = FloatArray(n)
		filterAccAxis(ps.vx, ck, sos, wantPad, src, dst, extBuf, ok, ax)
		filterAccAxis(ps.vy, ck, sos, wantPad, src, dst, extBuf, ok, ay)
		filterAccAxis(ps.vz, ck, sos, wantPad, src, dst, extBuf, ok, az)

		return StreamSoA(n, ax, ay, az, r1Out, r2Out, ok)
	}

	private fun filterAccAxis(
		raw: FloatArray,
		ck: BooleanArray,
		sos: DoubleArray,
		wantPad: Int,
		src: DoubleArray,
		dst: DoubleArray,
		extBuf: DoubleArray,
		ok: BooleanArray,
		out: FloatArray,
	) {
		val n = raw.size
		for (i in 0 until n) src[i] = raw[i].toDouble()
		applySos2PassChunked(src, ck, sos, wantPad, dst, extBuf)
		for (i in 0 until n) {
			val v = dst[i]
			if (!v.isFinite()) ok[i] = false
			out[i] = v.toFloat()
		}
	}

	private fun computeD1AndD2Check(
		arr: DoubleArray,
		ck: BooleanArray,
		dt: Double,
		ok: BooleanArray,
		r1Dst: FloatArray?,
		r2Dst: FloatArray?,
	) {
		val n = arr.size
		val inv2Dt = 1.0 / (2.0 * dt)
		val inv12Dt2 = 1.0 / (12.0 * dt * dt)
		if (r1Dst != null) Arrays.fill(r1Dst, Float.NaN)
		if (r2Dst != null) Arrays.fill(r2Dst, Float.NaN)
		for (i in 0 until n) {
			if (i >= 1 && i < n - 1 && ck[i - 1] && ck[i] && ck[i + 1]) {
				val d1 = (arr[i + 1] - arr[i - 1]) * inv2Dt
				if (!d1.isFinite()) ok[i] = false
				if (r1Dst != null) r1Dst[i] = d1.toFloat()
			} else {
				ok[i] = false
			}
			if (i >= 2 && i < n - 2 && ck[i - 2] && ck[i - 1] && ck[i] && ck[i + 1] && ck[i + 2]) {
				val d2 = (-arr[i + 2] + 16.0 * arr[i + 1] - 30.0 * arr[i] + 16.0 * arr[i - 1] - arr[i - 2]) * inv12Dt2
				if (!d2.isFinite()) ok[i] = false
				if (r2Dst != null) r2Dst[i] = d2.toFloat()
			} else {
				ok[i] = false
			}
		}
	}

	private fun applySos2PassChunked(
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
			sosFiltFiltOnce(src, s, m, sos, padlen, dst, s, extBuf)
			sosFiltFiltOnce(dst, s, m, sos, padlen, dst, s, extBuf)
		}
	}

	private fun sosFiltFiltOnce(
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
			if (abs(z0) < FTZ_EPS) z0 = 0.0
			if (abs(z1) < FTZ_EPS) z1 = 0.0
			ext[j] = y
		}

		z0 = zi0 * ext[extLen - 1]
		z1 = zi1 * ext[extLen - 1]
		for (j in extLen - 1 downTo 0) {
			val x = ext[j]
			val y = b0 * x + z0
			z0 = b1 * x - a1 * y + z1
			z1 = b2 * x - a2 * y
			if (abs(z0) < FTZ_EPS) z0 = 0.0
			if (abs(z1) < FTZ_EPS) z1 = 0.0
			if (j >= padlen && j < padlen + m) {
				dst[dstOff + (j - padlen)] = y
			}
		}
	}

	// -----------------------------------------------------------------------
	// Segmentation, integration & detrending helpers
	// -----------------------------------------------------------------------

	private fun segOk(segmentMask: CalibV34SegmentMask?, key: String, n: Int): BooleanArray {
		val src = segmentMask?.get(key)
		return if (src != null && src.size == n) src else BooleanArray(n) { true }
	}

	private fun contiguousRuns(mask: BooleanArray, minLen: Int, mergeGap: Int): List<ChunkSlice> {
		val n = mask.size
		val out = ArrayList<ChunkSlice>()
		var start = -1
		var end = -1
		for (i in 0 until n) {
			if (!mask[i]) continue
			if (start < 0) {
				start = i
				end = i + 1
			} else if (i <= end + mergeGap) {
				end = i + 1
			} else {
				if (end - start >= minLen) out.add(ChunkSlice(start, end))
				start = i
				end = i + 1
			}
		}
		if (start >= 0 && end - start >= minLen) out.add(ChunkSlice(start, end))
		return out
	}

	private fun buildChunkSlices(
		mask: BooleanArray,
		dt: Double,
		chunkS: Double?,
		minLen: Int,
	): List<ChunkSlice> {
		if (chunkS == null) return contiguousRuns(mask, minLen, mergeGap = 0)
		val chLen = max(minLen, round(chunkS / dt).toInt())
		val minTail = max(minLen, chLen / 2)
		val out = ArrayList<ChunkSlice>()
		for (r in contiguousRuns(mask, minTail, mergeGap = 0)) {
			var pos = r.start
			while (pos < r.end) {
				val rem = r.end - pos
				if (rem < minTail) break
				val end = if (rem >= chLen + minTail) pos + chLen else r.end
				out.add(ChunkSlice(pos, end))
				pos = end
			}
		}
		return out
	}

	private fun integrateAndDetrendSlice(
		r1Src: Array<FloatArray>,
		ax: FloatArray,
		ay: FloatArray,
		az: FloatArray,
		s: Int,
		m: Int,
		dt: Double,
		mode: String,
		outR1: DoubleArray,
		outV: DoubleArray,
	) {
		val halfDt = 0.5 * dt
		var vx = 0.0
		var vy = 0.0
		var vz = 0.0
		outV[0] = 0.0
		outV[1] = 0.0
		outV[2] = 0.0
		for (k in 1 until m) {
			val iPrev = s + k - 1
			val iCur = s + k
			vx += halfDt * (ax[iPrev].toDouble() + ax[iCur].toDouble())
			vy += halfDt * (ay[iPrev].toDouble() + ay[iCur].toDouble())
			vz += halfDt * (az[iPrev].toDouble() + az[iCur].toDouble())
			outV[k * 3] = vx
			outV[k * 3 + 1] = vy
			outV[k * 3 + 2] = vz
		}
		for (k in 0 until m) {
			val idx = s + k
			val base = k * 9
			for (c in 0 until 9) outR1[base + c] = r1Src[c][idx].toDouble()
		}
		detrendInPlace(outR1, m, 9, dt, mode)
		detrendInPlace(outV, m, 3, dt, mode)
	}

	private fun detrendInPlace(buf: DoubleArray, m: Int, cols: Int, dt: Double, mode: String) {
		val invM = 1.0 / m.toDouble()
		if (mode == "c0") {
			for (c in 0 until cols) {
				var sum = 0.0
				for (k in 0 until m) sum += buf[k * cols + c]
				val mean = sum * invM
				for (k in 0 until m) buf[k * cols + c] -= mean
			}
			return
		}
		// Linear detrend with centered t_k = (k - 0.5*(m-1))*dt so [1, t] normal matrix is diagonal
		val tMid = 0.5 * (m - 1).toDouble()
		var t2Sum = 0.0
		for (k in 0 until m) {
			val tk = (k.toDouble() - tMid) * dt
			t2Sum += tk * tk
		}
		val invT2 = if (t2Sum > 1e-30) 1.0 / t2Sum else 0.0
		for (c in 0 until cols) {
			var sumY = 0.0
			var sumTY = 0.0
			for (k in 0 until m) {
				val y = buf[k * cols + c]
				val tk = (k.toDouble() - tMid) * dt
				sumY += y
				sumTY += tk * y
			}
			val c0 = sumY * invM
			val c1 = sumTY * invT2
			for (k in 0 until m) {
				val tk = (k.toDouble() - tMid) * dt
				buf[k * cols + c] -= (c0 + c1 * tk)
			}
		}
	}

	// -----------------------------------------------------------------------
	// Rotation, omega, SO(3) mean & linear algebra utilities
	// -----------------------------------------------------------------------

	private fun computeOmegaWorldCd(
		ps: CalibV34PrecondSensor,
		ok: BooleanArray,
		dt: Double,
		leftYawRad: Double = 0.0,
	): Array<FloatArray> {
		val n = ok.size
		val wx = FloatArray(n) { Float.NaN }
		val wy = FloatArray(n) { Float.NaN }
		val wz = FloatArray(n) { Float.NaN }
		if (n < 3) return arrayOf(wx, wy, wz)
		val inv2Dt = 1.0 / (2.0 * dt)
		val rPrev = DoubleArray(9)
		val rNext = DoubleArray(9)
		val dR = DoubleArray(9)
		val rv = DoubleArray(3)
		for (i in 1 until n - 1) {
			if (!(ok[i - 1] && ok[i] && ok[i + 1])) continue
			val okP = if (leftYawRad == 0.0) readQuatMat3(ps, i - 1, rPrev) else readQuatMat3LeftYaw(ps, i - 1, leftYawRad, rPrev)
			val okN = if (leftYawRad == 0.0) readQuatMat3(ps, i + 1, rNext) else readQuatMat3LeftYaw(ps, i + 1, leftYawRad, rNext)
			if (!okP || !okN) continue
			// dR = R[i+1] @ R[i-1]^T
			mat3MulTransposeB(rNext, rPrev, dR)
			mat3ToRotvec(dR, rv)
			wx[i] = (rv[0] * inv2Dt).toFloat()
			wy[i] = (rv[1] * inv2Dt).toFloat()
			wz[i] = (rv[2] * inv2Dt).toFloat()
		}
		return arrayOf(wx, wy, wz)
	}

	/** Markley chordal L2 mean rotation matching scipy Rotation.from_matrix().mean(). */
	private fun meanRotationFromSensor(
		ps: CalibV34PrecondSensor,
		maskA: BooleanArray,
		maskB: BooleanArray,
		leftYawRad: Double = 0.0,
	): DoubleArray? {
		val n = maskA.size
		val m4 = DoubleArray(16)
		val cHalf = cos(0.5 * leftYawRad)
		val sHalf = sin(0.5 * leftYawRad)
		var count = 0
		for (i in 0 until n) {
			if (!(maskA[i] && maskB[i])) continue
			var qx = ps.qx[i].toDouble()
			var qy = ps.qy[i].toDouble()
			var qz = ps.qz[i].toDouble()
			var qw = ps.qw[i].toDouble()
			if (!qx.isFinite() || !qy.isFinite() || !qz.isFinite() || !qw.isFinite()) continue
			val n2 = qx * qx + qy * qy + qz * qz + qw * qw
			if (n2 <= 1e-24) continue
			val inv = 1.0 / sqrt(n2)
			qx *= inv
			qy *= inv
			qz *= inv
			qw *= inv
			if (leftYawRad != 0.0) {
				// q_out = q_ry * q_in where q_ry = (0, sin(psi/2), 0, cos(psi/2))
				val nx = cHalf * qx + sHalf * qz
				val ny = cHalf * qy + sHalf * qw
				val nz = cHalf * qz - sHalf * qx
				val nw = cHalf * qw - sHalf * qy
				qx = nx
				qy = ny
				qz = nz
				qw = nw
			}
			val q0 = qx
			val q1 = qy
			val q2 = qz
			val q3 = qw
			m4[0] += q0 * q0
			m4[1] += q0 * q1
			m4[2] += q0 * q2
			m4[3] += q0 * q3
			m4[4] += q1 * q0
			m4[5] += q1 * q1
			m4[6] += q1 * q2
			m4[7] += q1 * q3
			m4[8] += q2 * q0
			m4[9] += q2 * q1
			m4[10] += q2 * q2
			m4[11] += q2 * q3
			m4[12] += q3 * q0
			m4[13] += q3 * q1
			m4[14] += q3 * q2
			m4[15] += q3 * q3
			count++
		}
		if (count == 0) return null
		val vecs = DoubleArray(16)
		val vals = DoubleArray(4)
		jacobiSym4(m4, vals, vecs)
		var bestIdx = 0
		for (j in 1 until 4) if (vals[j] > vals[bestIdx]) bestIdx = j
		val qx = vecs[bestIdx]
		val qy = vecs[4 + bestIdx]
		val qz = vecs[8 + bestIdx]
		val qw = vecs[12 + bestIdx]
		val out = DoubleArray(9)
		quatToMat3(qx, qy, qz, qw, out)
		return out
	}

	private fun fillRlinChannel(ps: CalibV34PrecondSensor, c: Int, dst: DoubleArray) {
		val n = ps.nGrid
		val m = DoubleArray(9)
		for (i in 0 until n) {
			if (readQuatMat3(ps, i, m)) dst[i] = m[c] else dst[i] = Double.NaN
		}
	}

	private fun readQuatMat3(ps: CalibV34PrecondSensor, i: Int, out: DoubleArray): Boolean {
		val qx = ps.qx[i].toDouble()
		val qy = ps.qy[i].toDouble()
		val qz = ps.qz[i].toDouble()
		val qw = ps.qw[i].toDouble()
		if (!qx.isFinite() || !qy.isFinite() || !qz.isFinite() || !qw.isFinite()) return false
		val n2 = qx * qx + qy * qy + qz * qz + qw * qw
		if (n2 <= 1e-24) return false
		val inv = 1.0 / sqrt(n2)
		quatToMat3(qx * inv, qy * inv, qz * inv, qw * inv, out)
		return true
	}

	private fun readQuatMat3LeftYaw(ps: CalibV34PrecondSensor, i: Int, yawRad: Double, out: DoubleArray): Boolean {
		val raw = DoubleArray(9)
		if (!readQuatMat3(ps, i, raw)) return false
		mat3Mul(ryMat3(yawRad), raw, out)
		return true
	}

	private fun quatToMat3(x: Double, y: Double, z: Double, w: Double, out: DoubleArray) {
		val xx = x * x
		val yy = y * y
		val zz = z * z
		val xy = x * y
		val xz = x * z
		val yz = y * z
		val wx = w * x
		val wy = w * y
		val wz = w * z
		out[0] = 1.0 - 2.0 * (yy + zz)
		out[1] = 2.0 * (xy - wz)
		out[2] = 2.0 * (xz + wy)
		out[3] = 2.0 * (xy + wz)
		out[4] = 1.0 - 2.0 * (xx + zz)
		out[5] = 2.0 * (yz - wx)
		out[6] = 2.0 * (xz - wy)
		out[7] = 2.0 * (yz + wx)
		out[8] = 1.0 - 2.0 * (xx + yy)
	}

	private fun mat3ToRotvec(m: DoubleArray, out: DoubleArray) {
		// Shepperd quaternion extraction -> canonical shortest rotvec in [0, pi]
		val tr = m[0] + m[4] + m[8]
		var qx: Double
		var qy: Double
		var qz: Double
		var qw: Double
		if (tr > 0.0) {
			val s = 2.0 * sqrt(tr + 1.0)
			qw = 0.25 * s
			qx = (m[7] - m[5]) / s
			qy = (m[2] - m[6]) / s
			qz = (m[3] - m[1]) / s
		} else if (m[0] > m[4] && m[0] > m[8]) {
			val s = 2.0 * sqrt(max(0.0, 1.0 + m[0] - m[4] - m[8]))
			qw = (m[7] - m[5]) / s
			qx = 0.25 * s
			qy = (m[1] + m[3]) / s
			qz = (m[2] + m[6]) / s
		} else if (m[4] > m[8]) {
			val s = 2.0 * sqrt(max(0.0, 1.0 + m[4] - m[0] - m[8]))
			qw = (m[2] - m[6]) / s
			qx = (m[1] + m[3]) / s
			qy = 0.25 * s
			qz = (m[5] + m[7]) / s
		} else {
			val s = 2.0 * sqrt(max(0.0, 1.0 + m[8] - m[0] - m[4]))
			qw = (m[3] - m[1]) / s
			qx = (m[2] + m[6]) / s
			qy = (m[5] + m[7]) / s
			qz = 0.25 * s
		}
		val nq = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
		if (nq > 1e-24) {
			qx /= nq
			qy /= nq
			qz /= nq
			qw /= nq
		}
		if (qw < 0.0) {
			qx = -qx
			qy = -qy
			qz = -qz
			qw = -qw
		}
		val vNorm = sqrt(qx * qx + qy * qy + qz * qz)
		val scale = if (vNorm > 1e-8) {
			2.0 * atan2(vNorm, qw) / vNorm
		} else {
			2.0 / max(qw, 1e-12)
		}
		out[0] = qx * scale
		out[1] = qy * scale
		out[2] = qz * scale
	}

	private fun mat3YawYxzDeg(m: DoubleArray): Double {
		val yaw = if (m[5] <= -1.0 + 1e-7) {
			atan2(-m[3], m[0])
		} else if (m[5] >= 1.0 - 1e-7) {
			atan2(m[3], m[0])
		} else {
			atan2(m[2], m[8])
		}
		return Math.toDegrees(yaw)
	}

	private fun ryMat3(psi: Double): DoubleArray {
		val c = cos(psi)
		val s = sin(psi)
		return doubleArrayOf(c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c)
	}

	private fun identity3(): DoubleArray = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

	private fun transpose3(m: DoubleArray): DoubleArray = doubleArrayOf(
		m[0], m[3], m[6],
		m[1], m[4], m[7],
		m[2], m[5], m[8],
	)

	private fun transpose3Into(m: DoubleArray, out: DoubleArray) {
		out[0] = m[0]
		out[1] = m[3]
		out[2] = m[6]
		out[3] = m[1]
		out[4] = m[4]
		out[5] = m[7]
		out[6] = m[2]
		out[7] = m[5]
		out[8] = m[8]
	}

	private fun mat3Mul(a: DoubleArray, b: DoubleArray, out: DoubleArray) = mat3MulOff(a, 0, b, 0, out, 0)

	private fun mat3MulOff(a: DoubleArray, ao: Int, b: DoubleArray, bo: Int, out: DoubleArray, oo: Int) {
		val a00 = a[ao]
		val a01 = a[ao + 1]
		val a02 = a[ao + 2]
		val a10 = a[ao + 3]
		val a11 = a[ao + 4]
		val a12 = a[ao + 5]
		val a20 = a[ao + 6]
		val a21 = a[ao + 7]
		val a22 = a[ao + 8]
		val b00 = b[bo]
		val b01 = b[bo + 1]
		val b02 = b[bo + 2]
		val b10 = b[bo + 3]
		val b11 = b[bo + 4]
		val b12 = b[bo + 5]
		val b20 = b[bo + 6]
		val b21 = b[bo + 7]
		val b22 = b[bo + 8]
		out[oo] = a00 * b00 + a01 * b10 + a02 * b20
		out[oo + 1] = a00 * b01 + a01 * b11 + a02 * b21
		out[oo + 2] = a00 * b02 + a01 * b12 + a02 * b22
		out[oo + 3] = a10 * b00 + a11 * b10 + a12 * b20
		out[oo + 4] = a10 * b01 + a11 * b11 + a12 * b21
		out[oo + 5] = a10 * b02 + a11 * b12 + a12 * b22
		out[oo + 6] = a20 * b00 + a21 * b10 + a22 * b20
		out[oo + 7] = a20 * b01 + a21 * b11 + a22 * b21
		out[oo + 8] = a20 * b02 + a21 * b12 + a22 * b22
	}

	private fun mat3MulTransposeB(a: DoubleArray, b: DoubleArray, out: DoubleArray) {
		out[0] = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
		out[1] = a[0] * b[3] + a[1] * b[4] + a[2] * b[5]
		out[2] = a[0] * b[6] + a[1] * b[7] + a[2] * b[8]
		out[3] = a[3] * b[0] + a[4] * b[1] + a[5] * b[2]
		out[4] = a[3] * b[3] + a[4] * b[4] + a[5] * b[5]
		out[5] = a[3] * b[6] + a[4] * b[7] + a[5] * b[8]
		out[6] = a[6] * b[0] + a[7] * b[1] + a[8] * b[2]
		out[7] = a[6] * b[3] + a[7] * b[4] + a[8] * b[5]
		out[8] = a[6] * b[6] + a[7] * b[7] + a[8] * b[8]
	}

	private fun mat3MulVec(m: DoubleArray, v: DoubleArray): DoubleArray = doubleArrayOf(
		m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
		m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
		m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
	)

	private fun mat3TransposeMulVec(m: DoubleArray, v: DoubleArray): DoubleArray = doubleArrayOf(
		m[0] * v[0] + m[3] * v[1] + m[6] * v[2],
		m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
		m[2] * v[0] + m[5] * v[1] + m[8] * v[2],
	)

	private fun r2MulRow(r2: Array<FloatArray>, i: Int, row: Int, v: DoubleArray, vOff: Int = 0): Double {
		val base = row * 3
		return r2[base][i].toDouble() *
			v[vOff] +
			r2[base + 1][i].toDouble() *
			v[vOff + 1] +
			r2[base + 2][i].toDouble() *
			v[vOff + 2]
	}

	private fun wrapRad(a: Double): Double {
		val twoPi = 2.0 * PI
		var r = (a + PI) % twoPi
		if (r < 0.0) r += twoPi
		return r - PI
	}

	private fun wrapDeg(a: Double): Double {
		var r = (a + 180.0) % 360.0
		if (r < 0.0) r += 360.0
		return r - 180.0
	}

	private fun vec3Norm(v: DoubleArray): Double = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])

	private fun allFinite3(v: DoubleArray): Boolean = v[0].isFinite() && v[1].isFinite() && v[2].isFinite()

	private fun allFinite(v: DoubleArray): Boolean {
		for (x in v) if (!x.isFinite()) return false
		return true
	}

	private fun medianFloatInPlace(arr: FloatArray, count: Int): Double {
		if (count <= 0) return Double.NaN
		Arrays.sort(arr, 0, count)
		val mid = count / 2
		return if ((count and 1) == 1) {
			arr[mid].toDouble()
		} else {
			0.5 * (arr[mid - 1].toDouble() + arr[mid].toDouble())
		}
	}

	private fun medianFloatCopy(arr: FloatArray, count: Int): Double = medianFloatInPlace(arr.copyOf(count), count)

	private fun quantileFloatCopy(arr: FloatArray, count: Int, q: Double): Double {
		if (count <= 0) return Double.NaN
		val copy = arr.copyOf(count)
		Arrays.sort(copy)
		val pos = q * (count - 1).toDouble()
		val lo = floor(pos).toInt()
		val hi = ceil(pos).toInt()
		return if (lo == hi) copy[lo].toDouble() else copy[lo].toDouble() + (pos - lo.toDouble()) * (copy[hi].toDouble() - copy[lo].toDouble())
	}

	// -----------------------------------------------------------------------
	// Small dense linear algebra (Givens QR, Jacobi eig, NxN Gauss)
	// -----------------------------------------------------------------------

	private fun givensUpdateRow(rMat: DoubleArray, size: Int, row: DoubleArray) {
		for (col in 0 until size) {
			val b = row[col]
			if (b == 0.0) continue
			val diagIdx = col * size + col
			val a = rMat[diagIdx]
			val r = sqrt(a * a + b * b)
			if (r == 0.0) continue
			val c = a / r
			val s = b / r
			rMat[diagIdx] = r
			row[col] = 0.0
			for (j in col + 1 until size) {
				val aj = rMat[col * size + j]
				val bj = row[j]
				rMat[col * size + j] = c * aj + s * bj
				row[j] = -s * aj + c * bj
			}
		}
	}

	private fun computeUpperTriSv(rMat: DoubleArray, stride: Int, d: Int): DoubleArray {
		val rtr = DoubleArray(d * d)
		for (i in 0 until d) {
			for (j in i until d) {
				var sum = 0.0
				for (k in 0..i) {
					sum += rMat[k * stride + i] * rMat[k * stride + j]
				}
				rtr[i * d + j] = sum
				rtr[j * d + i] = sum
			}
		}
		val vals = DoubleArray(d)
		val vecs = DoubleArray(d * d)
		jacobiSymN(rtr, d, vals, vecs)
		val sv = DoubleArray(d) { sqrt(max(0.0, vals[it])) }
		Arrays.sort(sv)
		sv.reverse()
		return sv
	}

	private fun computeRankFromSv(sv: DoubleArray, maxDim: Int): Int {
		if (sv.isEmpty() || sv[0] <= 0.0) return 0
		val thr = maxDim.toDouble() * 2.220446049250313e-16 * sv[0]
		var rk = 0
		for (v in sv) if (v > thr) rk++
		return rk
	}

	private fun solveUpperTriLstsq(rMat: DoubleArray, stride: Int, d: Int, rank: Int, xOut: DoubleArray) {
		Arrays.fill(xOut, 0.0)
		if (rank == d) {
			for (i in d - 1 downTo 0) {
				var sum = rMat[i * stride + d]
				for (j in i + 1 until d) sum -= rMat[i * stride + j] * xOut[j]
				val diag = rMat[i * stride + i]
				xOut[i] = if (abs(diag) > 1e-18) sum / diag else 0.0
			}
			return
		}
		// Rank-deficient minimum-norm fallback via eigendecomposition of R^T R
		val rtr = DoubleArray(d * d)
		val rtb = DoubleArray(d)
		for (i in 0 until d) {
			var sb = 0.0
			for (k in 0..i) sb += rMat[k * stride + i] * rMat[k * stride + d]
			rtb[i] = sb
			for (j in i until d) {
				var s = 0.0
				for (k in 0..i) s += rMat[k * stride + i] * rMat[k * stride + j]
				rtr[i * d + j] = s
				rtr[j * d + i] = s
			}
		}
		val vals = DoubleArray(d)
		val vecs = DoubleArray(d * d)
		jacobiSymN(rtr, d, vals, vecs)
		var maxVal = 0.0
		for (v in vals) if (v > maxVal) maxVal = v
		val thr = maxVal * 1e-12
		for (k in 0 until d) {
			if (vals[k] <= thr) continue
			var dot = 0.0
			for (i in 0 until d) dot += vecs[i * d + k] * rtb[i]
			val coeff = dot / vals[k]
			for (i in 0 until d) xOut[i] += coeff * vecs[i * d + k]
		}
	}

	private fun solveLinearNxN(
		aMat: DoubleArray,
		bVec: DoubleArray,
		n: Int,
		xOut: DoubleArray,
		negateRhs: Boolean = false,
	): Boolean {
		val a = aMat.copyOf()
		val b = DoubleArray(n) { if (negateRhs) -bVec[it] else bVec[it] }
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
			if (maxAbs < 1e-18 || !maxAbs.isFinite()) return false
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
			for (c in r + 1 until n) s -= a[r * n + c] * xOut[c]
			val diag = a[r * n + r]
			if (abs(diag) < 1e-18 || !diag.isFinite()) return false
			xOut[r] = s / diag
		}
		return true
	}

	private fun invertSym3(m: DoubleArray): DoubleArray? {
		val c00 = m[4] * m[8] - m[5] * m[7]
		val c01 = -(m[3] * m[8] - m[5] * m[6])
		val c02 = m[3] * m[7] - m[4] * m[6]
		val det = m[0] * c00 + m[1] * c01 + m[2] * c02
		if (!det.isFinite() || abs(det) < 1e-24) return null
		val invD = 1.0 / det
		return doubleArrayOf(
			c00 * invD,
			c01 * invD,
			c02 * invD,
			c01 * invD,
			(m[0] * m[8] - m[2] * m[6]) * invD,
			-(m[0] * m[7] - m[1] * m[6]) * invD,
			c02 * invD,
			-(m[0] * m[5] - m[2] * m[3]) * invD,
			(m[0] * m[4] - m[1] * m[3]) * invD,
		)
	}

	private class Eig3Res(val vals: DoubleArray, val vecs: DoubleArray)

	/** Symmetric 3x3 eigendecomposition from upper triangle [00,01,02,11,12,22], sorted descending. */
	private fun jacobiSym3(sym6: DoubleArray): Eig3Res {
		val a = doubleArrayOf(
			sym6[0], sym6[1], sym6[2],
			sym6[1], sym6[3], sym6[4],
			sym6[2], sym6[4], sym6[5],
		)
		val vals = DoubleArray(3)
		val vecs = DoubleArray(9)
		jacobiSymN(a, 3, vals, vecs)
		// Sort descending by eigenvalue
		for (i in 0 until 2) {
			var best = i
			for (j in i + 1 until 3) if (vals[j] > vals[best]) best = j
			if (best != i) {
				val tv = vals[i]
				vals[i] = vals[best]
				vals[best] = tv
				for (r in 0 until 3) {
					val te = vecs[r * 3 + i]
					vecs[r * 3 + i] = vecs[r * 3 + best]
					vecs[r * 3 + best] = te
				}
			}
		}
		return Eig3Res(vals, vecs)
	}

	private fun sv12FromAtA3(sym6: DoubleArray): Double {
		val eig = jacobiSym3(sym6)
		val sv0 = sqrt(max(0.0, eig.vals[0]))
		val sv1 = sqrt(max(0.0, eig.vals[1]))
		return if (sv1 > 1e-12) {
			sv0 / sv1
		} else if (sv0 > 1e-12) {
			Double.POSITIVE_INFINITY
		} else {
			0.0
		}
	}

	private fun jacobiSym4(m4: DoubleArray, vals: DoubleArray, vecs: DoubleArray) {
		jacobiSymN(m4.copyOf(), 4, vals, vecs)
	}

	private fun jacobiSymN(a: DoubleArray, n: Int, vals: DoubleArray, vecs: DoubleArray) {
		Arrays.fill(vecs, 0.0)
		var maxDiag = 0.0
		for (i in 0 until n) {
			vecs[i * n + i] = 1.0
			val ad = abs(a[i * n + i])
			if (ad > maxDiag) maxDiag = ad
		}
		val offTol = 1e-15 * max(1.0, maxDiag)
		for (sweep in 0 until 50) {
			var maxOff = 0.0
			var p = 0
			var q = 1
			for (i in 0 until n) {
				for (j in i + 1 until n) {
					val v = abs(a[i * n + j])
					if (v > maxOff) {
						maxOff = v
						p = i
						q = j
					}
				}
			}
			if (maxOff <= offTol) break
			val app = a[p * n + p]
			val aqq = a[q * n + q]
			val apq = a[p * n + q]
			val tau = (aqq - app) / (2.0 * apq)
			val t = if (tau >= 0.0) {
				1.0 / (tau + sqrt(1.0 + tau * tau))
			} else {
				-1.0 / (-tau + sqrt(1.0 + tau * tau))
			}
			val c = 1.0 / sqrt(1.0 + t * t)
			val s = t * c
			a[p * n + p] = app - t * apq
			a[q * n + q] = aqq + t * apq
			a[p * n + q] = 0.0
			a[q * n + p] = 0.0
			for (k in 0 until n) {
				if (k == p || k == q) continue
				val akp = a[k * n + p]
				val akq = a[k * n + q]
				a[k * n + p] = c * akp - s * akq
				a[p * n + k] = a[k * n + p]
				a[k * n + q] = s * akp + c * akq
				a[q * n + k] = a[k * n + q]
			}
			for (k in 0 until n) {
				val vkp = vecs[k * n + p]
				val vkq = vecs[k * n + q]
				vecs[k * n + p] = c * vkp - s * vkq
				vecs[k * n + q] = s * vkp + c * vkq
			}
		}
		for (i in 0 until n) vals[i] = a[i * n + i]
	}
}

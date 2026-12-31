package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_HEAD
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_HIP
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_HIPS_WIDTH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_LOWER_LEG
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_NECK
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_UPPER_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_UPPER_LEG
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_WAIST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.DT_GRID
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
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_IMU
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_HEAD
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.hasFlag
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.imuToSensor
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.asin
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.round
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

/**
 * Brick 4B (Stage R10): Whole-body bad-segment rejection & fault containment
 * (`v4.1` parity with `r10_bad_segment_reject.py`).
 *
 * Implements:
 * 1. Exact Halley/Newton inversion of regularized lower incomplete gamma
 *    `P(df/2, x/2) = p` seeded from Wilson-Hilferty (`chi2CritNorm`).
 * 2. Per-equation mask isolation (`R1_HEAD`, `R2_LEG_L/R`, `R3_FLOOR_L/R`,
 *    `KNEE_L/R`, `SVF_*`, `ARM_L/R`), uniform weight-aware Bartlett lag-2 ACF
 *    and Kish `n_eff` on `R1_HEAD` and `R3_FLOOR_L/R`, and `driveMps2`
 *    quadrature normalization on `SVF_*` channels.
 * 3. Ceiling-guarded shared hip-motion check with simultaneous peer/torso/knee
 *    agreement and exact 3x3 symmetric minimum-eigenvalue bypass test.
 * 4. Full-body upright `g_pcb` tilt-slip and transient burst detectors across
 *    all 7 body IMUs with adjacent torso-chain neighbor checks and universal
 *    6T/7T `REFERENCE_<slot>` stand-lock fallback emission.
 * 5. Localized arm `mag_steps` pre-masking, multi-scale vertical HMD warp
 *    detector (`T=2.0 s`, `T=6.0 s`, persistent bilateral sole step),
 *    physical-meter `HEAD_CORR` refinement, and end-of-capture slip validity
 *    contract (`attachmentStaleAtEnd`, `slipWarnings`).
 *
 * Constraints: pure ASCII, Android API 26 safe, `Ref$ = 0`, `-Xmx128M` scalar
 * arrays (`< 512 KiB` G1 humongous threshold), every method `< 7,000 B` bytecode.
 */
internal object CalibV34SlipReject {

	private const val RAD_TO_DEG = 180.0 / PI
	private const val DEG_TO_RAD = PI / 180.0
	private const val LOG_SQRT_2PI = 0.91893853320467274178
	private const val FPMIN = 1e-300

	// Scale-free deep-bend thresholds (dimensionless fraction of y_stand_hmd_m)
	private const val DEEP_DROP_FRAC = 0.40
	private const val PROTECT_DROP_FRAC = 0.25
	private const val UPRIGHT_DROP_FRAC = 0.09
	private const val DEEP_TILT_DEG = 65.0

	// Physics-based SVF strap-slip consensus thresholds
	private const val SVF_SIGMA_MPS2 = 0.25
	private const val SLIP_MIN_A2_MPS4 = 0.25
	private const val SLIP_MAX_A2_W_MPS4 = 25.0
	private const val SLIP_CLIP_DEG = 60.0
	private const val SLIP_MIN_STEP_DEG = 5.0
	private const val SLIP_MIN_MEAN_STEP_DEG = 7.0
	private const val SLIP_MIN_WEIGHT_FRAC = 0.10
	private const val SLIP_MIN_EDGE_GLR = 1.5
	private const val SLIP_MIN_SIDE_S = 4.0
	private const val SLIP_MAX_LIN_DRIFT_DPS = 0.07

	// Yaw-invariant upright g_pcb pitch/roll strap-slip thresholds
	private const val GPCB_BLOCK_S = 0.50
	private const val GPCB_MIN_STEP_DEG = 7.5
	private const val GPCB_MAX_WITHIN_MED_DEG = 2.5
	private const val GPCB_MIN_SNR = 4.0
	private const val GPCB_MIN_ISOLATION_DEG = 4.5
	private const val GPCB_MIN_STAND_BLOCKS_SIDE = 2
	private const val GPCB_CALM_P95_DEG = 2.2
	private const val GPCB_STAND_MED_TILT_DEG = 18.0

	// Channel residual-magnitude CUSUM/GLR step/burst thresholds
	private const val MAG_BLOCK_S = 0.50
	private const val MAG_MIN_BLOCKS_SIDE = 6
	private const val MAG_MIN_STEP_RATIO = 2.5
	private const val MAG_MIN_GLR_SNR = 3.5

	// Full-body upright g_pcb transient burst thresholds
	private const val GPCB_BURST_BLOCK_S = 0.50
	private const val GPCB_BURST_MIN_ISO_BLOCK_DEG = 8.0
	private const val GPCB_BURST_MIN_MAX_ISO_DEG = 10.0
	private const val GPCB_BURST_MIN_BLOCKS = 4
	private const val GPCB_BURST_MAX_GAP_S = 2.5
	private const val GPCB_BURST_MAX_FRAC = 0.45
	private const val GPCB_BURST_PAD_CAP_S = 4.0

	// Shared hip-motion ceiling guards
	private const val SHARED_HIP_MAX_RMS = 1.25
	private const val SHARED_HIP_MAX_RATIO = 4.0
	private const val SHARED_HIP_NEIGHBOR_Z_MAX = 2.0
	private const val SHARED_HIP_TORSO_RMS_MIN = 0.30
	private const val SHARED_HIP_TORSO_RATIO_MAX = 2.5

	// Vertical HMD warp multi-scale thresholds
	private const val VWARP_TAU_BOUND_S = 0.120
	private const val VWARP_TAU_SAT_FAILSAFE_S = 0.115
	private const val VWARP_SHORT_T_S = 2.0
	private const val VWARP_SHORT_MIN_CM = 2.50
	private const val VWARP_LONG_T_S = 6.0
	private const val VWARP_LONG_MIN_CM = 2.80
	private const val VWARP_MIN_Z_ECH = 5.0
	private const val VWARP_MIN_Z_SOLE = 4.0
	private const val VWARP_STEP_MIN_CM = 6.0
	private const val VWARP_STEP_MAX_WMED_CM = 2.0
	private const val VWARP_STEP_MIN_SNR = 5.0
	private const val VWARP_PAD_S = 0.50

	// Physical-meter HEAD_CORR thresholds
	private const val HEAD_CORR_MIN_R2_RMS_M = 0.029
	private const val HEAD_CORR_MIN_R2_Z = 3.5
	private const val HEAD_CORR_MIN_R2_RATIO = 2.5
	private const val HEAD_CORR_REFINE_BLOCK_S = 0.50
	private const val HEAD_CORR_REFINE_PAD_S = 0.50
	private const val HEAD_CORR_REFINE_RATIO = 2.5
	private const val HEAD_CORR_REFINE_FLOOR_M = 0.020
	private const val R2_FALLBACK_SIGMA_M = 0.028

	// Post-slip end-of-capture validity contract
	private const val POST_SLIP_END_MARGIN_S = 2.0
	private const val POST_SLIP_MIN_CLEAN_S = 8.0
	private const val POST_SLIP_MIN_DYN_S = 2.0
	private const val POST_SLIP_MIN_STAND_S = 0.40

	// Default R10 tuning parameters
	private const val DEFAULT_Z_SCORE_MIN = 3.5
	private const val DEFAULT_Z_DEEP_OVERRIDE = 6.0
	private const val DEFAULT_CUSUM_H = 6.0
	private const val DEFAULT_CUSUM_K = 0.5
	private const val DEFAULT_N_BOUTS_MIN = 4
	private const val DEFAULT_N_BOUTS_MAX = 10
	private const val DEFAULT_MIN_BOUT_S = 2.5

	private val GPCB_BODY_SLOTS = intArrayOf(
		IMU_HIP,
		IMU_WAIST,
		IMU_CHEST,
		IMU_L_TH,
		IMU_R_TH,
		IMU_L_SH,
		IMU_R_SH,
	)

	private val GPCB_TORSO_SLOTS = intArrayOf(
		IMU_HIP,
		IMU_WAIST,
		IMU_CHEST,
	)

	private val TORSO_BURST_KIN_KEYS = arrayOf(
		"R1_HEAD",
		"R2_LEG_L",
		"R2_LEG_R",
		"R3_FLOOR_L",
		"R3_FLOOR_R",
	)

	private val VWARP_MASK_KEYS = arrayOf(
		"R3_FLOOR_L",
		"R3_FLOOR_R",
		"R1_HEAD",
		"SVF_HEAD_CHEST",
	)

	private val BODY_SLIP_CANDIDATES = intArrayOf(
		IMU_HIP,
		IMU_WAIST,
		IMU_L_TH,
		IMU_R_TH,
		IMU_CHEST,
	)

	// Canonical non-HEAD body SVF edges (parent, child)
	private val BODY_SVF_EDGE_P = intArrayOf(
		IMU_CHEST,
		IMU_WAIST,
		IMU_CHEST,
		IMU_HIP,
		IMU_HIP,
		IMU_L_TH,
		IMU_R_TH,
	)
	private val BODY_SVF_EDGE_C = intArrayOf(
		IMU_WAIST,
		IMU_HIP,
		IMU_HIP,
		IMU_L_TH,
		IMU_R_TH,
		IMU_L_SH,
		IMU_R_SH,
	)

	private val LANCZOS_COEFFS = doubleArrayOf(
		0.99999999999980993,
		676.5203681218851,
		-1259.1392167224028,
		771.32342877765313,
		-176.61502916214059,
		12.507343278686905,
		-0.13857109526572012,
		9.9843695780195716e-6,
		1.5056327351493116e-7,
	)

	private class ChannelFlags(
		val isArm: Boolean,
		val isFloorSensitive: Boolean,
		val isNonFloorKinematic: Boolean,
		val absFloor: Double,
		val madRelFloor: Double,
		val side: Int, // -1 none, 0 L, 1 R
		val maskKey: String,
	)

	private class ChannelScore(
		val channel: String,
		val flags: ChannelFlags,
		val hasData: BooleanArray,
		val rms: DoubleArray,
		val medRms: Double,
		val madRms: Double,
		val rmsPhysM: DoubleArray,
		val medRmsPhysM: Double,
		val madRmsPhysM: Double,
		val zPhysM: DoubleArray,
		val dEff: DoubleArray,
		val gAc: DoubleArray,
		val tStat: DoubleArray,
		val chi2CritNorm: DoubleArray,
		val zScore: DoubleArray,
	)

	private class BoutCand(
		val prio: Double,
		val g: Int,
		val b: Int,
	)

	private class BoutRejEntry(
		val channel: String,
		val boutIdx: Int,
	)

	private class BoutDecision(
		val rejected: Array<BooleanArray>,
		val rejectedEntries: ArrayList<BoutRejEntry>,
		val headPromoted: BooleanArray,
		val headCorrBilateral: BooleanArray,
		var r8Rejected: Boolean,
		val r9Rejected: Boolean,
	)

	private class EdgeYawSeries(
		val edgeName: String,
		val tD: DoubleArray,
		val cw: DoubleArray,
		val cwx: DoubleArray,
		val cwx2: DoubleArray,
		val totW: Double,
		val cusumStat: Double,
	)

	private class SvfSlipCandidate(
		val event: CalibV34SlipEvent,
		val minGlr: Double,
		val maxGlr: Double,
		val minStep: Double,
		val edges: Array<String>,
	)

	private class GpcbSlipMeta(
		var event: CalibV34SlipEvent,
		val tPostStartS: Double,
	)

	private class MagStepResult(
		val event: CalibV34SlipEvent,
		val maskKey: String,
		val isArm: Boolean,
		val tStartS: Double,
		val tEndS: Double,
	)

	// -----------------------------------------------------------------------
	// 1. Exact chi2.ppf(p, df) / df via Halley inversion of incomplete gamma
	// -----------------------------------------------------------------------

	fun chi2CritNorm(dEff: Double, p: Double = 0.999): Double {
		val d = max(1.0, dEff)
		if (!p.isFinite() || p <= 0.0 || p >= 1.0) {
			return computeWilsonHilfertyChi2Norm(d)
		}
		val a = 0.5 * d
		val zAlpha = if (abs(p - 0.999) < 1e-15) V5_BOUT_Z_ALPHA_999 else normalQuantile(p)
		val whNorm = computeWilsonHilfertyChi2Norm(d, zAlpha)
		var z = max(1e-8, a * whNorm)
		val lga = lnGamma(a)
		val useUpper = p > 0.5
		val qTarget = 1.0 - p
		val pq = DoubleArray(2)

		for (iter in 0 until 32) {
			regGammaPQ(a, z, lga, pq)
			val err = if (useUpper) qTarget - pq[1] else pq[0] - p
			val logPdf = (a - 1.0) * ln(z) - z - lga
			if (logPdf < -690.0) {
				// Step back toward peak a when initial guess lands in deep underflow tail
				z = if (err > 0.0) 0.5 * (z + a) else z * 1.5
				continue
			}
			val pdf = exp(logPdf)
			if (!pdf.isFinite() || pdf <= FPMIN) break
			val r = err / pdf
			val d2Ratio = (a - 1.0) / z - 1.0
			val denom = 1.0 - 0.5 * r * d2Ratio
			val dz = if (denom > 0.1) r / denom else r
			val zNext = z - dz
			z = if (zNext <= 0.0) 0.5 * z else zNext
			if (abs(dz) <= 1e-14 * max(1.0, z)) break
		}
		val ans = z / a
		return if (ans.isFinite() && ans > 0.0) ans else whNorm
	}

	private fun lnGamma(x: Double): Double {
		val z = x - 1.0
		var sum = LANCZOS_COEFFS[0]
		for (i in 1 until LANCZOS_COEFFS.size) {
			sum += LANCZOS_COEFFS[i] / (z + i.toDouble())
		}
		val t = z + 7.5
		return LOG_SQRT_2PI + (z + 0.5) * ln(t) - t + ln(sum)
	}

	private fun regGammaPQ(a: Double, z: Double, lga: Double, outPQ: DoubleArray) {
		if (z <= 0.0) {
			outPQ[0] = 0.0
			outPQ[1] = 1.0
			return
		}
		val logPref = -z + a * ln(z) - lga
		if (z < a + 1.0) {
			var ap = a
			var term = 1.0 / a
			var sum = term
			for (n in 1..600) {
				ap += 1.0
				term *= z / ap
				sum += term
				if (abs(term) <= abs(sum) * 1e-15) break
			}
			val pVal = (sum * exp(logPref)).coerceIn(0.0, 1.0)
			outPQ[0] = pVal
			outPQ[1] = 1.0 - pVal
		} else {
			var b = z + 1.0 - a
			var c = 1.0 / FPMIN
			var d = if (abs(b) < FPMIN) 1.0 / FPMIN else 1.0 / b
			var h = d
			for (i in 1..600) {
				val an = -i.toDouble() * (i.toDouble() - a)
				b += 2.0
				d = an * d + b
				if (abs(d) < FPMIN) d = FPMIN
				c = b + an / c
				if (abs(c) < FPMIN) c = FPMIN
				d = 1.0 / d
				val del = d * c
				h *= del
				if (abs(del - 1.0) <= 1e-15) break
			}
			val qVal = (h * exp(logPref)).coerceIn(0.0, 1.0)
			outPQ[0] = 1.0 - qVal
			outPQ[1] = qVal
		}
	}

	/** Acklam rational approximation for standard normal quantile (seed for general p). */
	private fun normalQuantile(p: Double): Double {
		val pLo = 0.02425
		val pHi = 1.0 - pLo
		if (p < pLo) {
			val q = sqrt(-2.0 * ln(p))
			val num = (((((-7.784894002430293e-3 * q - 3.223964580411365e-1) * q - 2.400758277161838) * q - 2.549732539343734) * q + 4.374664141464968) * q + 2.938163982698783)
			val den = ((((7.784695709041462e-3 * q + 3.224671290700398e-1) * q + 2.445134137142996) * q + 3.754408661907416) * q + 1.0)
			return num / den
		}
		if (p <= pHi) {
			val q = p - 0.5
			val r = q * q
			val num = (((((-3.969683028665376e1 * r + 2.209460984245205e2) * r - 2.759285104469687e2) * r + 1.383577518672690e2) * r - 3.066479806614716e1) * r + 2.506628277459239) * q
			val den = (((((-5.447609879822406e1 * r + 1.615858368580409e2) * r - 1.556989798598866e2) * r + 6.680131188771972e1) * r - 1.328068155288572e1) * r + 1.0)
			return num / den
		}
		val q = sqrt(-2.0 * ln(1.0 - p))
		val num = (((((-7.784894002430293e-3 * q - 3.223964580411365e-1) * q - 2.400758277161838) * q - 2.549732539343734) * q + 4.374664141464968) * q + 2.938163982698783)
		val den = ((((7.784695709041462e-3 * q + 3.224671290700398e-1) * q + 2.445134137142996) * q + 3.754408661907416) * q + 1.0)
		return -(num / den)
	}

	// -----------------------------------------------------------------------
	// 2. Public entry point
	// -----------------------------------------------------------------------

	fun runBadSegmentReject(
		precond: CalibV34PrecondResult,
		polarity: CalibV34PolarityResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		coarse: CalibV34CoarseResult,
		bodyBand: CalibV34BandCopy,
		armBand: CalibV34BandCopy?,
		r8: CalibV34BodyResult,
		r9: CalibV34ArmsResult,
		config: CalibV34Config,
		doResolve: Boolean = true,
		precomputedArmResiduals: Map<String, CalibV34ChannelResidual>? = null,
	): CalibV34RejectResult {
		val nGrid = precond.nGrid

		// 1. Motion-aware episode-aligned bout segmentation
		val boundariesS = buildMotionAwareBouts(
			precond,
			regimes,
			DEFAULT_N_BOUTS_MIN,
			DEFAULT_N_BOUTS_MAX,
			DEFAULT_MIN_BOUT_S,
		)
		val nBouts = max(1, boundariesS.size + 1)
		val maxDrop = DoubleArray(nBouts)
		val maxTilt = DoubleArray(nBouts)
		val deepProt = BooleanArray(nBouts)
		computeBoutDeepStats(precond, regimes, r8, boundariesS, nBouts, maxDrop, maxTilt, deepProt)

		// 2. Gather unit-variance whitened channels from R8 and optional R9
		val allChannels = LinkedHashMap<String, CalibV34ChannelResidual>(r8.channelResiduals.size + 8)
		for ((name, ch) in r8.channelResiduals) {
			allChannels[name] = ch
		}
		if (precomputedArmResiduals != null) {
			for ((name, ch) in precomputedArmResiduals) {
				allChannels[name] = ch
			}
		} else if (armBand != null) {
			// Provisional residuals can expose a local bad bout even when
			// the full-clip wrist failed and no arm dimensions were exported.
			if (r9.left.available) {
				val armL = CalibV34ArmSolver.evalArmChannelResidualsForR10(
					precond,
					polarity,
					regimes,
					balance,
					r8,
					armBand,
					config,
					r9.left,
				)
				for ((name, ch) in armL) allChannels[name] = ch
			}
			if (r9.right.available) {
				val armR = CalibV34ArmSolver.evalArmChannelResidualsForR10(
					precond,
					polarity,
					regimes,
					balance,
					r8,
					armBand,
					config,
					r9.right,
				)
				for ((name, ch) in armR) allChannels[name] = ch
			}
		}

		// 3. Detect slips, bursts, channel magnitude steps, and vertical HMD warps
		val svfSlips = detectSvfStrapSlips(precond, regimes, bodyBand, r8, DEFAULT_CUSUM_K, DEFAULT_CUSUM_H)
		val gpcbMetas = detectGpcbStrapSlipsWithMeta(precond, regimes, r8)
		val gpcbSensorSeen = BooleanArray(NUM_IMU)
		val activeMetas = ArrayList<GpcbSlipMeta>(gpcbMetas.size + svfSlips.size)
		for (m in gpcbMetas) {
			if (m.event.imuSlot in gpcbSensorSeen.indices) gpcbSensorSeen[m.event.imuSlot] = true
			activeMetas.add(m)
		}
		for (sl in svfSlips) {
			if (sl.imuSlot !in gpcbSensorSeen.indices || !gpcbSensorSeen[sl.imuSlot]) {
				activeMetas.add(GpcbSlipMeta(sl, sl.splitTimeS))
			}
		}

		val attachmentStaleAtEnd = BooleanArray(NUM_IMU)
		val slipWarnings = ArrayList<String>()
		resolveEndOfCaptureSlips(precond, regimes, activeMetas, attachmentStaleAtEnd, slipWarnings)

		val gpcbSlips = ArrayList<CalibV34SlipEvent>(gpcbMetas.size)
		for (m in gpcbMetas) gpcbSlips.add(m.event)

		val activeSlips = ArrayList<CalibV34SlipEvent>(activeMetas.size)
		val exclSlots = BooleanArray(NUM_IMU)
		for (m in activeMetas) {
			activeSlips.add(m.event)
			if (m.event.imuSlot in exclSlots.indices) exclSlots[m.event.imuSlot] = true
		}

		val gpcbBursts = detectBodyGpcbBursts(precond, regimes, r8, exclSlots)

		val magSteps = ArrayList<MagStepResult>()
		val magStepEvents = ArrayList<CalibV34SlipEvent>()
		for ((chName, chData) in allChannels) {
			val st = detectChannelMagnitudeSteps(chName, chData, DEFAULT_CUSUM_K, DEFAULT_CUSUM_H)
			if (st != null) {
				magSteps.add(st)
				magStepEvents.add(st.event)
			}
		}

		val verticalHmdWarps = detectVerticalHmdWarps(precond, regimes, bodyBand, armBand, r8)

		val cusumSlips = ArrayList<CalibV34SlipEvent>(
			activeSlips.size + gpcbBursts.size + magStepEvents.size + verticalHmdWarps.size,
		)
		for (sl in activeSlips) cusumSlips.add(sl)
		for (br in gpcbBursts) cusumSlips.add(br)
		for (ev in magStepEvents) cusumSlips.add(ev)
		for (vw in verticalHmdWarps) cusumSlips.add(vw)

		val gridBouts = IntArray(nGrid)
		for (i in 0 until nGrid) {
			gridBouts[i] = assignBout(precond.tGridS(i), boundariesS)
		}
		val legSlipBout = computeLegSlipBouts(nGrid, nBouts, gridBouts, activeSlips, gpcbBursts)

		// 4. Independent per-channel bout scoring (with localized arm mag-step pre-masking)
		val scores = ArrayList<ChannelScore>(allChannels.size)
		for ((chName, chData) in allChannels) {
			val flags = classifyChannel(chName)
			val chForScore = if (flags.isArm && magSteps.isNotEmpty()) {
				preMaskArmChannelForMagSteps(chData, flags.maskKey, magSteps)
			} else {
				chData
			}
			scores.add(scoreChannelBouts(chName, chForScore, boundariesS, nBouts))
		}
		val decision = selectBoutRejections(
			scores,
			nBouts,
			maxDrop,
			deepProt,
			DEFAULT_Z_SCORE_MIN,
			DEFAULT_Z_DEEP_OVERRIDE,
			legSlipBout,
		)

		// 5. Ceiling-guarded shared hip-motion check & strictly isolated segment_mask
		val maskMap = LinkedHashMap<String, BooleanArray>()
		applySharedHipMotion(
			precond,
			regimes,
			bodyBand,
			r8,
			scores,
			decision,
			activeSlips,
			gpcbBursts,
			magSteps,
			gridBouts,
			maskMap,
		)

		val triggers = applyR10Masks(
			precond,
			regimes,
			r8,
			allChannels,
			scores,
			decision,
			boundariesS,
			nBouts,
			maxDrop,
			gridBouts,
			activeSlips,
			gpcbBursts,
			magSteps,
			verticalHmdWarps,
			maskMap,
		)
		val r8MaskTriggered = triggers[0]
		val r9MaskTriggered = triggers[1]

		val segmentMask = CalibV34SegmentMask(maskMap)

		// 6. Optional single re-solve of only affected stage(s)
		var resolvedR8 = false
		var resolvedR9 = false
		var r8Final = r8
		var r9Final = r9
		if (doResolve && (r8MaskTriggered || r9MaskTriggered)) {
			if (r8MaskTriggered) {
				r8Final = CalibV34BodySolver.runBodyLegsSolve(
					precond,
					polarity,
					regimes,
					balance,
					coarse,
					bodyBand,
					config,
					segmentMask = segmentMask,
				)
				resolvedR8 = true
			}
			if (armBand != null && (r9MaskTriggered || resolvedR8) && (r9.left.available || r9.right.available)) {
				r9Final = CalibV34ArmSolver.runArmsSolve(
					precond,
					polarity,
					regimes,
					balance,
					r8Final,
					armBand,
					config,
					segmentMask = segmentMask,
				)
				resolvedR9 = true
			}
		}

		val rejIdx = IntArray(decision.rejectedEntries.size)
		for (i in 0 until decision.rejectedEntries.size) {
			rejIdx[i] = decision.rejectedEntries[i].boutIdx
		}

		return CalibV34RejectResult(
			rejectedBouts = rejIdx,
			cusumSlips = cusumSlips,
			gpcbSlips = gpcbSlips,
			segmentMask = segmentMask,
			resolvedR8 = resolvedR8,
			resolvedR9 = resolvedR9,
			r8Out = r8Final,
			r9Out = r9Final,
			gpcbBursts = gpcbBursts,
			magSteps = magStepEvents,
			verticalHmdWarps = verticalHmdWarps,
			attachmentStaleAtEnd = attachmentStaleAtEnd,
			slipWarnings = slipWarnings,
		)
	}

	// -----------------------------------------------------------------------
	// 3. Motion-aware bout construction & deep-pose stats
	// -----------------------------------------------------------------------

	internal fun buildMotionAwareBouts(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		nBoutsMin: Int = DEFAULT_N_BOUTS_MIN,
		nBoutsMax: Int = DEFAULT_N_BOUTS_MAX,
		minBoutS: Double = DEFAULT_MIN_BOUT_S,
	): DoubleArray {
		val n = precond.nGrid
		if (n < 20) return DoubleArray(0)
		val t0 = precond.tGridS(0)
		val t1 = precond.tGridS(n - 1)
		val dur = max(0.0, t1 - t0)
		if (dur <= max(1.0, 2.0 * minBoutS)) return DoubleArray(0)

		val dt = DT_GRID
		val maxByLen = max(2, floor(dur / max(minBoutS, 0.5)).toInt())
		val nomBouts = max(nBoutsMin, round(dur / 10.0).toInt())
		val kBouts = min(nomBouts, maxByLen).coerceIn(2, nBoutsMax)
		if (kBouts < 2) return DoubleArray(0)

		val quietW = reconstructQuietStandW(precond, regimes)
		val rawAff = FloatArray(n)
		val inv2Dt = 0.5 / max(dt, 1e-4)
		val invDt = 1.0 / max(dt, 1e-4)
		val dropSrc = regimes.dropFrac
		val stillSrc = regimes.bodyStillW
		val swingSrc = regimes.walkSwingW

		for (i in 0 until n) {
			val still = stillSrc[i].toDouble().coerceIn(0.0, 1.0)
			val quiet = quietW[i].toDouble().coerceIn(0.0, 1.0)
			val swing = swingSrc[i].toDouble().coerceIn(0.0, 1.0)
			val df = cleanDropFrac(dropSrc[i], 0.0, 1.5)
			val dDrop = if (i == 0) {
				abs((cleanDropFrac(dropSrc[1], 0.0, 1.5) - df) * invDt)
			} else if (i == n - 1) {
				abs((df - cleanDropFrac(dropSrc[n - 2], 0.0, 1.5)) * invDt)
			} else {
				abs((cleanDropFrac(dropSrc[i + 1], 0.0, 1.5) - cleanDropFrac(dropSrc[i - 1], 0.0, 1.5)) * inv2Dt)
			}
			val affVal = 0.45 *
				still +
				0.35 *
				quiet +
				0.20 *
				(1.0 - swing) -
				0.30 *
				(df / max(DEEP_DROP_FRAC, 0.1)).coerceIn(0.0, 1.5) -
				0.25 *
				dDrop.coerceIn(0.0, 2.0)
			rawAff[i] = affVal.toFloat()
		}

		val sigmaSamp = max(1.0, 0.35 / max(dt, 1e-4))
		val aff = gaussianFilter1dNearest(rawAff, sigmaSamp)

		val nominalSpan = dur / kBouts
		val slack = 0.35 * nominalSpan
		val boundaries = DoubleArray(kBouts - 1)
		var prevT = t0
		for (j in 1 until kBouts) {
			val tIdeal = t0 + j * nominalSpan
			val tLo = max(prevT + minBoutS, tIdeal - slack)
			val tHi = min(t1 - (kBouts - j) * minBoutS, tIdeal + slack)
			if (tHi <= tLo + 1e-6) {
				boundaries[j - 1] = tIdeal.coerceIn(prevT + 0.5 * minBoutS, t1 - 0.5 * minBoutS)
			} else {
				val iLo = searchSortedLeftGrid(n, tLo)
				val iHi = searchSortedRightGrid(n, tHi).coerceIn(iLo + 1, n)
				var iBest = iLo
				var bestVal = aff[iLo]
				for (idx in (iLo + 1) until iHi) {
					if (aff[idx] > bestVal) {
						bestVal = aff[idx]
						iBest = idx
					}
				}
				boundaries[j - 1] = precond.tGridS(iBest)
			}
			prevT = boundaries[j - 1]
		}
		return boundaries
	}

	private fun reconstructQuietStandW(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
	): FloatArray {
		val n = precond.nGrid
		val out = FloatArray(n)
		val head = precond.sensors[S_HEAD] ?: return out
		if (!head.present || head.nGrid < n) return out

		val headTilt = FloatArray(n)
		val rawYawRate = FloatArray(n)
		val yawOk = BooleanArray(n)
		val rCur = DoubleArray(9)
		val rPrev = DoubleArray(9)
		val rNext = DoubleArray(9)
		val dR = DoubleArray(9)
		val logV = DoubleArray(3)

		for (i in 0 until n) {
			IkMath.quatToMat3(
				head.qx[i].toDouble(),
				head.qy[i].toDouble(),
				head.qz[i].toDouble(),
				head.qw[i].toDouble(),
				rCur,
				0,
			)
			headTilt[i] = (acos(rCur[4].coerceIn(-1.0, 1.0)) * RAD_TO_DEG).toFloat()

			val ck = hasFlag(head.flags, i, FLAG_CHUNK_OK)
			val dok = hasFlag(head.flags, i, FLAG_DERIV_OBS)
			if (ck && dok && n >= 2) {
				val iLo = if (i > 0 && hasFlag(head.flags, i - 1, FLAG_CHUNK_OK)) i - 1 else i
				val iHi = if (i + 1 < n && hasFlag(head.flags, i + 1, FLAG_CHUNK_OK)) i + 1 else i
				val span = (iHi - iLo) * DT_GRID
				if (span > 1e-6) {
					IkMath.quatToMat3(
						head.qx[iLo].toDouble(),
						head.qy[iLo].toDouble(),
						head.qz[iLo].toDouble(),
						head.qw[iLo].toDouble(),
						rPrev,
						0,
					)
					IkMath.quatToMat3(
						head.qx[iHi].toDouble(),
						head.qy[iHi].toDouble(),
						head.qz[iHi].toDouble(),
						head.qw[iHi].toDouble(),
						rNext,
						0,
					)
					IkMath.mat3MulTransB(rNext, 0, rPrev, 0, dR, 0)
					IkMath.so3Log(dR, 0, logV, 0)
					rawYawRate[i] = (abs(logV[1] / span) * RAD_TO_DEG).toFloat()
					yawOk[i] = true
				}
			}
		}

		// 0.25 s masked box mean matching r5_regimes_autoid.py _masked_box_mean
		val half = 12
		var sumVal = 0.0
		var sumCnt = 0
		val smYawRate = FloatArray(n)
		for (j in 0 until min(n, half + 1)) {
			if (yawOk[j]) {
				sumVal += rawYawRate[j].toDouble()
				sumCnt++
			}
		}
		for (i in 0 until n) {
			smYawRate[i] = if (sumCnt > 0) (sumVal / sumCnt).toFloat() else 0.0f
			val outIdx = i - half
			if (outIdx >= 0 && yawOk[outIdx]) {
				sumVal -= rawYawRate[outIdx].toDouble()
				sumCnt--
			}
			val inIdx = i + half + 1
			if (inIdx < n && yawOk[inIdx]) {
				sumVal += rawYawRate[inIdx].toDouble()
				sumCnt++
			}
		}

		for (i in 0 until n) {
			val still = regimes.bodyStillW[i].toDouble()
			val nonSeat = regimes.nonSeatedW[i].toDouble()
			val df = regimes.dropFrac[i].toDouble()
			if (!still.isFinite() || !nonSeat.isFinite() || !df.isFinite()) continue
			val q = still *
				sigmoid((0.075 - df) / 0.025) *
				sigmoid((16.0 - headTilt[i].toDouble()) / 6.0) *
				sigmoid((8.0 - smYawRate[i].toDouble()) / 3.0) *
				nonSeat
			out[i] = q.toFloat()
		}
		return out
	}

	private fun gaussianFilter1dNearest(src: FloatArray, sigma: Double): FloatArray {
		val n = src.size
		val out = FloatArray(n)
		if (n == 0) return out
		val radius = max(1, (4.0 * sigma + 0.5).toInt())
		val kLen = 2 * radius + 1
		val kern = DoubleArray(kLen)
		val inv2Sig2 = 0.5 / (sigma * sigma)
		var kSum = 0.0
		for (d in -radius..radius) {
			val w = exp(-d * d * inv2Sig2)
			kern[d + radius] = w
			kSum += w
		}
		val invSum = 1.0 / kSum
		for (k in 0 until kLen) kern[k] *= invSum

		for (i in 0 until n) {
			var acc = 0.0
			for (d in -radius..radius) {
				val j = (i + d).coerceIn(0, n - 1)
				acc += kern[d + radius] * src[j].toDouble()
			}
			out[i] = acc.toFloat()
		}
		return out
	}

	private fun computeBoutDeepStats(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		r8: CalibV34BodyResult,
		boundariesS: DoubleArray,
		nBouts: Int,
		maxDrop: DoubleArray,
		maxTilt: DoubleArray,
		deepProt: BooleanArray,
	) {
		val n = precond.nGrid
		val chest = precond.sensors[S_CHEST]
		val hasChest = chest != null && chest.present && r8.activeImus.contains(IMU_CHEST)
		val uSegYRaw = DoubleArray(3)
		if (hasChest) {
			val rrCh = DoubleArray(9)
			CalibV34ArmSolver.computeRRightInto(
				r8.psiBody0Rad,
				r8.phiRad[IMU_CHEST],
				r8.dyRad[IMU_CHEST],
				r8.dxRad[IMU_CHEST],
				r8.dzRad[IMU_CHEST],
				rrCh,
			)
			val rSt = r8.rStand[IMU_CHEST]
			// u_seg_y_raw = R_stand^T @ r_right_ch[:, 1]
			val c0 = rrCh[1]
			val c1 = rrCh[4]
			val c2 = rrCh[7]
			uSegYRaw[0] = rSt[0] * c0 + rSt[3] * c1 + rSt[6] * c2
			uSegYRaw[1] = rSt[1] * c0 + rSt[4] * c1 + rSt[7] * c2
			uSegYRaw[2] = rSt[2] * c0 + rSt[5] * c1 + rSt[8] * c2
		}

		val seen = BooleanArray(nBouts)
		for (b in 0 until nBouts) {
			maxDrop[b] = Double.NEGATIVE_INFINITY
			maxTilt[b] = 0.0
		}
		val rCh = DoubleArray(9)
		for (i in 0 until n) {
			val b = assignBout(precond.tGridS(i), boundariesS)
			val df = cleanDropFrac(regimes.dropFrac[i], -0.5, 2.0)
			if (!seen[b] || df > maxDrop[b]) {
				maxDrop[b] = df
			}
			if (hasChest) {
				IkMath.quatToMat3(
					chest.qx[i].toDouble(),
					chest.qy[i].toDouble(),
					chest.qz[i].toDouble(),
					chest.qw[i].toDouble(),
					rCh,
					0,
				)
				val cy = (rCh[3] * uSegYRaw[0] + rCh[4] * uSegYRaw[1] + rCh[5] * uSegYRaw[2]).coerceIn(-1.0, 1.0)
				val tilt = acos(cy) * RAD_TO_DEG
				if (!seen[b] || tilt > maxTilt[b]) {
					maxTilt[b] = tilt
				}
			}
			seen[b] = true
		}
		for (b in 0 until nBouts) {
			if (!seen[b]) maxDrop[b] = 0.0
			deepProt[b] = (maxDrop[b] >= DEEP_DROP_FRAC) || (maxTilt[b] >= DEEP_TILT_DEG)
		}
	}

	// -----------------------------------------------------------------------
	// 4. Per-channel bout scoring & selection
	// -----------------------------------------------------------------------

	private fun classifyChannel(chName: String): ChannelFlags {
		val isArm = chName.startsWith("ARM_")
		var armSide = -1
		if (isArm && chName.length >= 5) {
			val c = chName[4]
			if (c == 'L' && (chName.length == 5 || chName[5] == '_')) {
				armSide = 0
			} else if (c == 'R' && (chName.length == 5 || chName[5] == '_')) {
				armSide = 1
			}
		}
		val isFloorSens = chName == "HEAD" ||
			chName == "R1_HEAD" ||
			chName == "R2_LEG_L" ||
			chName == "R2_LEG_R" ||
			chName == "R3_FLOOR_L" ||
			chName == "R3_FLOOR_R" ||
			chName == "R3_FLOOR_AVG"
		val isNonFloorKin = chName.startsWith("R6_KNEE_") || chName.startsWith("SVF_")

		val absFloor: Double
		val madRelFloor: Double
		if (chName.startsWith("SVF_") || chName.endsWith("_CHA")) {
			absFloor = 0.75
			madRelFloor = 0.35
		} else if (chName.startsWith("R6_KNEE_") || chName.endsWith("_CARRY")) {
			absFloor = 1.20
			madRelFloor = 0.30
		} else {
			absFloor = 1.80
			madRelFloor = 0.25
		}

		val side = if (chName.endsWith("_L") ||
			chName.contains("_L_") ||
			chName.contains("L_TH") ||
			chName.contains("L_SH")
		) {
			0
		} else if (chName.endsWith("_R") ||
			chName.contains("_R_") ||
			chName.contains("R_TH") ||
			chName.contains("R_SH")
		) {
			1
		} else {
			-1
		}

		val maskKey = when {
			chName == "R1_HEAD" ||
				chName == "R2_LEG_L" ||
				chName == "R2_LEG_R" ||
				chName == "R3_FLOOR_L" ||
				chName == "R3_FLOOR_R" -> chName

			chName == "R6_KNEE_L" -> "KNEE_L"

			chName == "R6_KNEE_R" -> "KNEE_R"

			chName.startsWith("SVF_") -> chName

			isArm && armSide == 0 -> "ARM_L"

			isArm && armSide == 1 -> "ARM_R"

			else -> chName
		}
		return ChannelFlags(isArm, isFloorSens, isNonFloorKin, absFloor, madRelFloor, side, maskKey)
	}

	/**
	 * Quadrature noise + joint-accel motion energy scaling factor (`1 / sqrt(1 + (drive / sig3d)^2)`)
	 * for `SVF_*` channels when `driveMps2` is populated. Returns `1.0` when absent (`null`).
	 */
	internal fun normalizeSvfRwScale(
		chName: String,
		ch: CalibV34ChannelResidual,
		sampleIdx: Int,
	): Double {
		if (!chName.startsWith("SVF_")) return 1.0
		val drvArr = ch.driveMps2 ?: return 1.0
		if (drvArr.size != ch.nSamples || sampleIdx !in drvArr.indices) return 1.0
		val drv = drvArr[sampleIdx].toDouble()
		if (!drv.isFinite()) return 1.0
		val sig3d = max(SVF_SIGMA_MPS2 * sqrt(max(1, ch.dim).toDouble()), 1e-6)
		val rel = drv / sig3d
		return 1.0 / sqrt(1.0 + rel * rel)
	}

	private fun preMaskArmChannelForMagSteps(
		ch: CalibV34ChannelResidual,
		maskKey: String,
		magSteps: List<MagStepResult>,
	): CalibV34ChannelResidual {
		var wCopy: FloatArray? = null
		for (ms in magSteps) {
			if (ms.maskKey != maskKey) continue
			for (k in 0 until ch.nSamples) {
				val tS = ch.timeIdx[k] * DT_GRID
				val hit = if (ms.event.maskSide == "window") {
					tS >= ms.tStartS && tS <= ms.tEndS
				} else if (ms.event.maskSide == "post") {
					tS >= ms.event.splitTimeS
				} else {
					tS < ms.event.splitTimeS
				}
				if (hit) {
					if (wCopy == null) wCopy = ch.weight.copyOf()
					wCopy[k] = 0.0f
				}
			}
		}
		if (wCopy == null) return ch
		return CalibV34ChannelResidual(
			ch.name,
			ch.nSamples,
			ch.dim,
			ch.timeIdx,
			ch.res,
			wCopy,
			ch.driveMps2,
		)
	}

	private fun scoreChannelBouts(
		chName: String,
		ch: CalibV34ChannelResidual,
		boundariesS: DoubleArray,
		nBouts: Int,
	): ChannelScore {
		val flags = classifyChannel(chName)
		val nSamp = ch.nSamples
		val dim = max(1, ch.dim)
		val isWeightedCh = chName == "R1_HEAD" || chName == "R3_FLOOR_L" || chName == "R3_FLOOR_R"
		val isR2 = chName == "R2_LEG_L" || chName == "R2_LEG_R"

		val boutCounts = IntArray(nBouts)
		val sampleBout = IntArray(nSamp) { -1 }
		var totalWbW = 0.0
		for (k in 0 until nSamp) {
			val wb = ch.weight[k].toDouble()
			if (!wb.isFinite() || wb <= 1e-12) continue
			val scale = normalizeSvfRwScale(chName, ch, k)
			val base = k * dim
			var sq = 0.0
			var fin = true
			for (d in 0 until dim) {
				val v = ch.res[base + d].toDouble() * scale
				if (!v.isFinite()) {
					fin = false
					break
				}
				sq += v * v
			}
			if (!fin || sq / dim <= 1e-24) continue
			val b = assignBout(ch.timeIdx[k] * DT_GRID, boundariesS)
			sampleBout[k] = b
			boutCounts[b]++
			if (isWeightedCh) totalWbW += wb
		}

		val buckets = Array(nBouts) { b -> IntArray(boutCounts[b]) }
		val cursor = IntArray(nBouts)
		for (k in 0 until nSamp) {
			val b = sampleBout[k]
			if (b >= 0) buckets[b][cursor[b]++] = k
		}

		val hasData = BooleanArray(nBouts)
		val rms = DoubleArray(nBouts)
		val rmsPhysM = DoubleArray(nBouts)
		val gAc = DoubleArray(nBouts) { 1.0 }
		val dEff = DoubleArray(nBouts)
		val chi2Crit = DoubleArray(nBouts)

		for (b in 0 until nBouts) {
			val sel = buckets[b]
			val m = sel.size
			if (m < 5) continue
			ensureSortedByTimeIdx(sel, ch.timeIdx)

			var meanSq = 0.0
			var nValsEff = (m * dim).toDouble()
			var physSumSq = 0.0
			if (isWeightedCh) {
				var wSum = 0.0
				var wSqSum = 0.0
				var wRowMsq = 0.0
				for (i in 0 until m) {
					val ki = sel[i]
					val wi = ch.weight[ki].toDouble()
					val sc = normalizeSvfRwScale(chName, ch, ki)
					val base = ki * dim
					var rowSq = 0.0
					for (d in 0 until dim) {
						val v = ch.res[base + d].toDouble() * sc
						rowSq += v * v
					}
					wSum += wi
					wSqSum += wi * wi
					wRowMsq += wi * (rowSq / dim)
				}
				if (wSum <= 1e-18 || (totalWbW > 1e-18 && wSum < 0.01 * totalWbW)) continue
				meanSq = wRowMsq / wSum
				val nRowsEff = (wSum * wSum) / max(wSqSum, 1e-18)
				nValsEff = nRowsEff * dim
			} else {
				var sumSq = 0.0
				for (i in 0 until m) {
					val ki = sel[i]
					val sc = normalizeSvfRwScale(chName, ch, ki)
					val sigM = if (isR2) r2SigmaM(ch, ki) else 0.0
					val base = ki * dim
					for (d in 0 until dim) {
						val v = ch.res[base + d].toDouble() * sc
						sumSq += v * v
						if (isR2) {
							val pm = v * sigM
							physSumSq += pm * pm
						}
					}
				}
				meanSq = sumSq / (m * dim)
			}
			if (!meanSq.isFinite() || meanSq <= 1e-24) continue

			val posDts = DoubleArray(m - 1)
			var nPos = 0
			for (i in 0 until (m - 1)) {
				val dt = (ch.timeIdx[sel[i + 1]] - ch.timeIdx[sel[i]]) * DT_GRID
				if (dt > 1e-6 && dt.isFinite()) posDts[nPos++] = dt
			}
			val dtCap = if (nPos > 0) {
				IkMath.sortInPlace(posDts, nPos)
				2.5 * computeMedianSorted(posDts, nPos)
			} else {
				0.0
			}

			val acf = computeBartlettAcf(chName, ch, sel, dim, dtCap, meanSq, isWeightedCh)
			val gB = max(1.0, 1.0 + 2.0 * ((2.0 / 3.0) * acf[0] + (1.0 / 3.0) * acf[1]))
			val dB = max(1.0, nValsEff / gB)
			hasData[b] = true
			rms[b] = sqrt(meanSq)
			if (isR2) {
				rmsPhysM[b] = sqrt(max(0.0, physSumSq / (m * dim)))
			}
			gAc[b] = gB
			dEff[b] = dB
			chi2Crit[b] = chi2CritNorm(dB, 0.999)
		}

		val validRms = DoubleArray(nBouts)
		var nVal = 0
		for (b in 0 until nBouts) {
			if (hasData[b]) validRms[nVal++] = rms[b]
		}
		val mm = DoubleArray(2)
		robustMedMad(validRms, nVal, mm)
		val medRms = mm[0]
		val madRms = mm[1]
		val sBase = max(medRms, 0.15)
		val madDenom = max(madRms, max(flags.madRelFloor * sBase, 0.15))

		val tStat = DoubleArray(nBouts)
		val zScore = DoubleArray(nBouts)
		for (b in 0 until nBouts) {
			if (hasData[b]) {
				val ratio = rms[b] / sBase
				tStat[b] = ratio * ratio
				zScore[b] = (rms[b] - medRms) / madDenom
			}
		}

		var medPhysM = 0.0
		var madPhysM = 0.0
		val zPhysM = DoubleArray(nBouts)
		if (isR2) {
			val validPhys = DoubleArray(nBouts)
			var nVp = 0
			for (b in 0 until nBouts) {
				if (hasData[b]) validPhys[nVp++] = rmsPhysM[b]
			}
			val mmP = DoubleArray(2)
			robustMedMad(validPhys, nVp, mmP)
			medPhysM = mmP[0]
			madPhysM = mmP[1]
			val sBaseM = max(medPhysM, 0.005)
			val madDenomM = max(madPhysM, max(0.25 * sBaseM, 0.004))
			for (b in 0 until nBouts) {
				if (hasData[b]) zPhysM[b] = (rmsPhysM[b] - medPhysM) / madDenomM
			}
		}

		return ChannelScore(
			chName, flags, hasData, rms, medRms, madRms,
			rmsPhysM, medPhysM, madPhysM, zPhysM,
			dEff, gAc, tStat, chi2Crit, zScore,
		)
	}

	private fun computeBartlettAcf(
		chName: String,
		ch: CalibV34ChannelResidual,
		sel: IntArray,
		dim: Int,
		dtCap: Double,
		meanSq: Double,
		isWeightedCh: Boolean,
	): DoubleArray {
		val m = sel.size
		val out = DoubleArray(2)
		if (dtCap <= 0.0 || m < 3) return out
		val ok1 = BooleanArray(m - 1)
		var c1Sum = 0.0
		var c1W = 0.0
		for (i in 0 until (m - 1)) {
			val dt = (ch.timeIdx[sel[i + 1]] - ch.timeIdx[sel[i]]) * DT_GRID
			if (dt > 0.0 && dt <= dtCap) {
				ok1[i] = true
				val k0 = sel[i]
				val k1 = sel[i + 1]
				val sc0 = normalizeSvfRwScale(chName, ch, k0)
				val sc1 = normalizeSvfRwScale(chName, ch, k1)
				val b0 = k0 * dim
				val b1 = k1 * dim
				var prod = 0.0
				for (d in 0 until dim) {
					prod += (ch.res[b1 + d].toDouble() * sc1) * (ch.res[b0 + d].toDouble() * sc0)
				}
				if (isWeightedCh) {
					val wp = sqrt(max(ch.weight[k1].toDouble() * ch.weight[k0].toDouble(), 0.0))
					c1Sum += wp * (prod / dim)
					c1W += wp
				} else {
					c1Sum += prod
					c1W += dim
				}
			}
		}
		if (c1W > 1e-18) {
			out[0] = ((c1Sum / c1W) / meanSq).coerceIn(0.0, 0.99)
		}
		var c2Sum = 0.0
		var c2W = 0.0
		for (i in 0 until (m - 2)) {
			if (ok1[i] && ok1[i + 1]) {
				val k0 = sel[i]
				val k2 = sel[i + 2]
				val sc0 = normalizeSvfRwScale(chName, ch, k0)
				val sc2 = normalizeSvfRwScale(chName, ch, k2)
				val b0 = k0 * dim
				val b2 = k2 * dim
				var prod = 0.0
				for (d in 0 until dim) {
					prod += (ch.res[b2 + d].toDouble() * sc2) * (ch.res[b0 + d].toDouble() * sc0)
				}
				if (isWeightedCh) {
					val wp = sqrt(max(ch.weight[k2].toDouble() * ch.weight[k0].toDouble(), 0.0))
					c2Sum += wp * (prod / dim)
					c2W += wp
				} else {
					c2Sum += prod
					c2W += dim
				}
			}
		}
		if (c2W > 1e-18) {
			out[1] = ((c2Sum / c2W) / meanSq).coerceIn(0.0, 0.99)
		}
		return out
	}

	private fun selectBoutRejections(
		scores: List<ChannelScore>,
		nBouts: Int,
		maxDrop: DoubleArray,
		deepProt: BooleanArray,
		zScoreMin: Double,
		zDeepOverride: Double,
		legSlipBout: BooleanArray,
	): BoutDecision {
		val nG = scores.size
		val rejected = Array(nG) { BooleanArray(nBouts) }
		val candFail = Array(nG) { BooleanArray(nBouts) }

		val catNfGlobal = BooleanArray(nBouts)
		val catNfL = BooleanArray(nBouts)
		val catNfR = BooleanArray(nBouts)
		val nfFailL = BooleanArray(nBouts)
		val nfFailR = BooleanArray(nBouts)
		val nfFailAny = BooleanArray(nBouts)

		for (g in 0 until nG) {
			val sc = scores[g]
			if (!sc.flags.isNonFloorKinematic || sc.flags.isArm) continue
			for (b in 0 until nBouts) {
				if (!sc.hasData[b]) continue
				if (sc.zScore[b] > zDeepOverride &&
					sc.tStat[b] > 3.0 * sc.chi2CritNorm[b] &&
					sc.rms[b] > sc.flags.absFloor
				) {
					catNfGlobal[b] = true
					if (sc.flags.side == 0) {
						catNfL[b] = true
					} else if (sc.flags.side == 1) {
						catNfR[b] = true
					}
				}
			}
		}

		for (g in 0 until nG) {
			val sc = scores[g]
			for (b in 0 until nBouts) {
				if (!sc.hasData[b]) continue
				val stdTrig = sc.tStat[b] > sc.chi2CritNorm[b] &&
					sc.zScore[b] > zScoreMin &&
					sc.rms[b] > sc.flags.absFloor
				val extTrig = sc.rms[b] > 4.0 * max(sc.medRms, 0.25) &&
					sc.rms[b] > 1.5 * sc.flags.absFloor &&
					sc.tStat[b] > 2.5 * sc.chi2CritNorm[b]
				if (!stdTrig && !extTrig) continue
				if (deepProt[b] && sc.flags.isFloorSensitive) {
					val ov = when (sc.flags.side) {
						0 -> catNfL[b]
						1 -> catNfR[b]
						else -> catNfGlobal[b]
					}
					if (!ov) continue
				}
				candFail[g][b] = true
				if (sc.flags.isNonFloorKinematic && !sc.flags.isArm) {
					nfFailAny[b] = true
					if (sc.flags.side == 0) {
						nfFailL[b] = true
					} else if (sc.flags.side == 1) {
						nfFailR[b] = true
					}
				}
			}
		}

		val cleanCount = IntArray(nG)
		val cands = ArrayList<BoutCand>()
		for (g in 0 until nG) {
			val sc = scores[g]
			var cc = 0
			for (b in 0 until nBouts) {
				if (sc.hasData[b]) cc++
				if (candFail[g][b]) {
					val corrBonus = if (!sc.flags.isArm && nfFailAny[b]) 10.0 else 0.0
					val prio = sc.zScore[b] + sc.tStat[b] / max(sc.chi2CritNorm[b], 1e-6) + corrBonus
					cands.add(BoutCand(prio, g, b))
				}
			}
			cleanCount[g] = cc
		}
		sortBoutCandsDesc(cands)

		val rejEntries = ArrayList<BoutRejEntry>()
		var r8Rej = false
		var r9Rej = false
		for (ci in 0 until cands.size) {
			val c = cands[ci]
			val g = c.g
			val b = c.b
			val sc = scores[g]
			// Guard 1: never leave fewer than 2 clean bouts
			if (cleanCount[g] <= 2) continue
			// Guard 2: floor-sensitive channels keep >= 1 deep bout
			if (sc.flags.isFloorSensitive && maxDrop[b] >= PROTECT_DROP_FRAC) {
				var otherDeep = false
				for (ob in 0 until nBouts) {
					if (ob != b && sc.hasData[ob] && !rejected[g][ob] && maxDrop[ob] >= PROTECT_DROP_FRAC) {
						otherDeep = true
						break
					}
				}
				if (!otherDeep) continue
			}
			// Guard 3: lower-body floor-sensitive channels require kinematic corroboration
			if (sc.channel.startsWith("R2_LEG_") || sc.channel.startsWith("R3_FLOOR_")) {
				val kinCorr = when (sc.flags.side) {
					0 -> nfFailL[b]
					1 -> nfFailR[b]
					else -> nfFailAny[b]
				}
				if (!kinCorr) continue
				if (maxDrop[b] < UPRIGHT_DROP_FRAC) {
					var otherUp = 0
					for (ob in 0 until nBouts) {
						if (ob != b && sc.hasData[ob] && !rejected[g][ob] && maxDrop[ob] < UPRIGHT_DROP_FRAC) {
							otherUp++
						}
					}
					if (otherUp < 2) continue
				}
			}
			rejected[g][b] = true
			cleanCount[g]--
			if (sc.flags.isArm) r9Rej = true else r8Rej = true
			rejEntries.add(BoutRejEntry(sc.channel, b))
		}

		// Cross-chain corroboration for global "HEAD" promotion
		val headPromoted = BooleanArray(nBouts)
		val headCorrBilateral = BooleanArray(nBouts)
		var gR1 = -1
		var svfHc: ChannelScore? = null
		var r2L: ChannelScore? = null
		var r2R: ChannelScore? = null
		var armL: ChannelScore? = null
		var armR: ChannelScore? = null
		for (g in 0 until nG) {
			when (scores[g].channel) {
				"R1_HEAD" -> gR1 = g
				"SVF_HEAD_CHEST" -> svfHc = scores[g]
				"R2_LEG_L" -> r2L = scores[g]
				"R2_LEG_R" -> r2R = scores[g]
				"ARM_L" -> armL = scores[g]
				"ARM_R" -> armR = scores[g]
			}
		}

		var headPromCount = 0
		for (b in 0 until nBouts) {
			var isBilateral = false
			var promoted = false
			if (gR1 >= 0 &&
				rejected[gR1][b] &&
				svfHc != null &&
				svfHc.hasData[b] &&
				svfHc.zScore[b] > 3.0 &&
				svfHc.rms[b] > 0.75
			) {
				promoted = true
			}
			if (!promoted &&
				!legSlipBout[b] &&
				r2L != null &&
				r2R != null &&
				r2L.hasData[b] &&
				r2R.hasData[b]
			) {
				val minR2RmsM = min(r2L.rmsPhysM[b], r2R.rmsPhysM[b])
				val minR2ZM = min(r2L.zPhysM[b], r2R.zPhysM[b])
				val minR2RatioM = min(
					r2L.rmsPhysM[b] / max(r2L.medRmsPhysM, 1e-6),
					r2R.rmsPhysM[b] / max(r2R.medRmsPhysM, 1e-6),
				)
				var hasAnyArm = false
				var maxArmZ = Double.NEGATIVE_INFINITY
				if (armL != null && armL.hasData[b]) {
					hasAnyArm = true
					maxArmZ = max(maxArmZ, armL.zScore[b])
				}
				if (armR != null && armR.hasData[b]) {
					hasAnyArm = true
					maxArmZ = max(maxArmZ, armR.zScore[b])
				}
				val armOk = !hasAnyArm || maxArmZ >= 1.0
				if (minR2ZM >= HEAD_CORR_MIN_R2_Z &&
					minR2RmsM >= HEAD_CORR_MIN_R2_RMS_M &&
					minR2RatioM >= HEAD_CORR_MIN_R2_RATIO &&
					armOk
				) {
					promoted = true
					isBilateral = true
				}
			}
			if (!promoted) continue
			if ((nBouts - headPromCount) <= 2) continue
			if (maxDrop[b] >= PROTECT_DROP_FRAC) {
				var otherDeep = false
				for (ob in 0 until nBouts) {
					if (ob != b && !headPromoted[ob] && maxDrop[ob] >= PROTECT_DROP_FRAC) {
						otherDeep = true
						break
					}
				}
				if (!otherDeep) continue
			}
			headPromoted[b] = true
			headPromCount++
			if (isBilateral) {
				headCorrBilateral[b] = true
				rejEntries.add(BoutRejEntry("HEAD_CORR", b))
			}
			r8Rej = true
			r9Rej = true
		}

		return BoutDecision(rejected, rejEntries, headPromoted, headCorrBilateral, r8Rej, r9Rej)
	}

	// -----------------------------------------------------------------------
	// 5. Gated SVF yaw-slip detector (incident-edge consensus)
	// -----------------------------------------------------------------------

	internal fun detectSvfStrapSlips(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		bodyBand: CalibV34BandCopy,
		r8: CalibV34BodyResult,
		cusumK: Double = DEFAULT_CUSUM_K,
		cusumH: Double = DEFAULT_CUSUM_H,
	): List<CalibV34SlipEvent> {
		val nGrid = precond.nGrid
		if (nGrid < 2) return emptyList()
		val tStart = precond.tGridS(0)
		val tEnd = precond.tGridS(nGrid - 1)
		if ((tEnd - tStart) <= 2.0 * SLIP_MIN_SIDE_S + 2.0) return emptyList()

		val nCands = 200
		val tCands = DoubleArray(nCands)
		val tLo = tStart + SLIP_MIN_SIDE_S
		val tHi = tEnd - SLIP_MIN_SIDE_S
		val tStep = (tHi - tLo) / (nCands - 1)
		for (j in 0 until nCands) tCands[j] = tLo + j * tStep

		val t0S = precond.tGridS(regimes.standAnchorIdx)
		val candidates = ArrayList<SvfSlipCandidate>()

		for (s in BODY_SLIP_CANDIDATES) {
			if (!r8.activeImus.contains(s)) continue
			val incP = ArrayList<Int>(4)
			val incC = ArrayList<Int>(4)
			for (e in BODY_SVF_EDGE_P.indices) {
				val ep = BODY_SVF_EDGE_P[e]
				val ec = BODY_SVF_EDGE_C[e]
				if (ep != s && ec != s) continue
				val chName = "SVF_${IMU_NAMES[ep]}_${IMU_NAMES[ec]}"
				if (r8.channelResiduals.containsKey(chName)) {
					incP.add(ep)
					incC.add(ec)
				}
			}
			if (incP.size < 2) continue

			val seriesList = ArrayList<EdgeYawSeries>(incP.size)
			var allOk = true
			for (ei in 0 until incP.size) {
				val se = extractEdgeYawSeries(
					precond, bodyBand, r8, t0S, incP[ei], incC[ei], s, cusumK, cusumH,
				)
				if (se == null) {
					allOk = false
					break
				}
				seriesList.add(se)
			}
			if (!allOk || seriesList.size < incP.size) continue

			val cand = scoreSvfConsensusCandidate(s, seriesList, tCands, tStart, tEnd, cusumH)
			if (cand != null) candidates.add(cand)
		}

		if (candidates.isEmpty()) return emptyList()
		sortSvfCandsDesc(candidates)

		val accepted = ArrayList<CalibV34SlipEvent>(candidates.size)
		val usedEdges = HashSet<String>()
		for (c in candidates) {
			var overlap = false
			for (ed in c.edges) {
				if (usedEdges.contains(ed)) {
					overlap = true
					break
				}
			}
			if (overlap) continue
			accepted.add(c.event)
			for (ed in c.edges) usedEdges.add(ed)
		}
		return accepted
	}

	private fun extractEdgeYawSeries(
		precond: CalibV34PrecondResult,
		bodyBand: CalibV34BandCopy,
		r8: CalibV34BodyResult,
		t0S: Double,
		edgeP: Int,
		edgeC: Int,
		targetSlot: Int,
		cusumK: Double,
		cusumH: Double,
	): EdgeYawSeries? {
		val chName = "SVF_${IMU_NAMES[edgeP]}_${IMU_NAMES[edgeC]}"
		val ch = r8.channelResiduals[chName] ?: return null
		if (ch.dim != 3 || ch.nSamples < 50) return null
		val bandSens = bodyBand.sensors[imuToSensor(targetSlot)] ?: return null

		val rr = DoubleArray(9)
		CalibV34ArmSolver.computeRRightInto(
			r8.psiBody0Rad,
			r8.phiRad[targetSlot],
			r8.dyRad[targetSlot],
			r8.dxRad[targetSlot],
			r8.dzRad[targetSlot],
			rr,
		)
		val uB = DoubleArray(3)
		resolveEdgeLeverArmB(r8, edgeP, edgeC, targetSlot, uB)
		val uRt = DoubleArray(3)
		IkMath.mat3MulVec(rr, 0, uB[0], uB[1], uB[2], uRt, 0)
		val vPcb = DoubleArray(3)
		IkMath.mat3MulTransVec(r8.rStand[targetSlot], 0, uRt[0], uRt[1], uRt[2], vPcb, 0)

		val kArr = bandSens.k
		val phi = r8.phiRad[targetSlot]
		val sgn = if (edgeP == targetSlot) 1.0 else -1.0
		val nSamp = ch.nSamples

		// Pass 1: count active dynamic frames
		val a2ActTmp = DoubleArray(nSamp)
		val rwDotTanTmp = DoubleArray(nSamp)
		val dpsiTmp = DoubleArray(nSamp)
		val tActTmp = DoubleArray(nSamp)
		var nAct = 0

		for (i in 0 until nSamp) {
			val wb = ch.weight[i].toDouble()
			if (!wb.isFinite() || wb <= 1e-12) continue
			val tIdx = ch.timeIdx[i]
			if (tIdx !in 0 until bandSens.nGrid) continue

			val rw0 = ch.res[i * 3].toDouble() * SVF_SIGMA_MPS2
			val rw1 = ch.res[i * 3 + 1].toDouble() * SVF_SIGMA_MPS2
			val rw2 = ch.res[i * 3 + 2].toDouble() * SVF_SIGMA_MPS2
			if (!rw0.isFinite() || !rw1.isFinite() || !rw2.isFinite()) continue

			var aRtX = bandSens.ax[tIdx].toDouble()
			var aRtZ = bandSens.az[tIdx].toDouble()
			if (kArr != null && kArr.size >= 9) {
				aRtX += kArr[0][tIdx] * vPcb[0] + kArr[1][tIdx] * vPcb[1] + kArr[2][tIdx] * vPcb[2]
				aRtZ += kArr[6][tIdx] * vPcb[0] + kArr[7][tIdx] * vPcb[1] + kArr[8][tIdx] * vPcb[2]
			}
			val tS = precond.tGridS(tIdx)
			val dpsi = CalibV34ArmSolver.evalR8DriftAt(r8, targetSlot, tS, t0S)
			val ang = phi - dpsi
			val ca = cos(ang)
			val sa = sin(ang)
			val aWx = ca * aRtX + sa * aRtZ
			val aWz = -sa * aRtX + ca * aRtZ
			val tanX = aWz
			val tanZ = -aWx
			val a2 = tanX * tanX + tanZ * tanZ
			if (!a2.isFinite() || a2 <= SLIP_MIN_A2_MPS4) continue

			a2ActTmp[nAct] = a2
			rwDotTanTmp[nAct] = rw0 * tanX + rw2 * tanZ
			dpsiTmp[nAct] = dpsi
			tActTmp[nAct] = tS
			nAct++
		}
		if (nAct < 50) return null

		val tD = DoubleArray(nAct)
		val wD = DoubleArray(nAct)
		val dphiDeg = DoubleArray(nAct)

		var meanT = 0.0
		var meanDpsi = 0.0
		for (i in 0 until nAct) {
			tD[i] = tActTmp[i]
			meanT += tD[i]
			meanDpsi += dpsiTmp[i]
		}
		meanT /= nAct
		meanDpsi /= nAct

		var slopeLin = 0.0
		if (nAct >= 4 && (tD[nAct - 1] - tD[0]) > 1e-3) {
			var num = 0.0
			var den = 0.0
			for (i in 0 until nAct) {
				val tc = tD[i] - meanT
				num += tc * (dpsiTmp[i] - meanDpsi)
				den += tc * tc
			}
			val rawSlope = num / max(den, 1e-12)
			val maxSlope = SLIP_MAX_LIN_DRIFT_DPS * DEG_TO_RAD
			slopeLin = rawSlope.coerceIn(-maxSlope, maxSlope)
		}

		var totW = 0.0
		for (i in 0 until nAct) {
			val a2 = a2ActTmp[i]
			val wi = min(a2, SLIP_MAX_A2_W_MPS4)
			wD[i] = wi
			totW += wi
			val dpsiNl = if (nAct >= 4 && (tD[nAct - 1] - tD[0]) > 1e-3) {
				dpsiTmp[i] - (meanDpsi + slopeLin * (tD[i] - meanT))
			} else {
				0.0
			}
			// Keep exact unclamped a2 in dphi_raw denominator + positive dpsi_nl re-injection
			val dphiRaw = (sgn * rwDotTanTmp[i] / a2) * RAD_TO_DEG + dpsiNl * RAD_TO_DEG
			dphiDeg[i] = dphiRaw.coerceIn(-SLIP_CLIP_DEG, SLIP_CLIP_DEG)
		}
		if (totW <= 1e-9) return null

		// Block-level two-sided CUSUM on 0.5 s weighted blocks
		val tStart = tD[0]
		val nBlk = max(4, ceil((tD[nAct - 1] - tStart) / MAG_BLOCK_S).toInt())
		val bw = DoubleArray(nBlk)
		val bwx = DoubleArray(nBlk)
		for (i in 0 until nAct) {
			val bi = ((tD[i] - tStart) / MAG_BLOCK_S).toInt().coerceIn(0, nBlk - 1)
			bw[bi] += wD[i]
			bwx[bi] += wD[i] * dphiDeg[i]
		}
		var nGood = 0
		for (bi in 0 until nBlk) {
			if (bw[bi] > 0.5) nGood++
		}
		var cusumStat = 0.0
		if (nGood >= 4) {
			val bVals = DoubleArray(nGood)
			var gi = 0
			for (bi in 0 until nBlk) {
				if (bw[bi] > 0.5) bVals[gi++] = bwx[bi] / bw[bi]
			}
			val mm = DoubleArray(2)
			robustMedMad(bVals, nGood, mm)
			val denom = max(mm[1], 3.0)
			val zB = DoubleArray(nGood)
			for (i in 0 until nGood) zB[i] = (bVals[i] - mm[0]) / denom
			val cRes = DoubleArray(3)
			vectorizedTwoSidedCusum(zB, nGood, cusumK, cusumH, cRes)
			cusumStat = cRes[0]
		}

		val cw = DoubleArray(nAct + 1)
		val cwx = DoubleArray(nAct + 1)
		val cwx2 = DoubleArray(nAct + 1)
		for (i in 0 until nAct) {
			val wi = wD[i]
			val xi = dphiDeg[i]
			cw[i + 1] = cw[i] + wi
			cwx[i + 1] = cwx[i] + wi * xi
			cwx2[i + 1] = cwx2[i] + wi * xi * xi
		}
		return EdgeYawSeries(chName, tD, cw, cwx, cwx2, totW, cusumStat)
	}

	private fun resolveEdgeLeverArmB(
		r8: CalibV34BodyResult,
		edgeP: Int,
		edgeC: Int,
		targetSlot: Int,
		out3: DoubleArray,
	) {
		val u = r8.uB[targetSlot]
		out3[0] = u[0]
		out3[1] = u[1]
		out3[2] = u[2]
		if (targetSlot == edgeC) return
		// Parent sensor lever arm shifts from child-edge u_c to the distal joint via body bones
		val b = r8.bonesM
		when {
			edgeP == IMU_CHEST && edgeC == IMU_WAIST -> {
				out3[1] -= b[BONE_UPPER_CHEST] + b[BONE_CHEST]
			}

			edgeP == IMU_CHEST && edgeC == IMU_HIP -> {
				out3[1] -= b[BONE_UPPER_CHEST] + b[BONE_CHEST] + b[BONE_WAIST]
			}

			edgeP == IMU_WAIST && edgeC == IMU_HIP -> {
				out3[1] -= b[BONE_WAIST]
			}

			edgeP == IMU_HIP && edgeC == IMU_L_TH -> {
				out3[0] -= 0.5 * b[BONE_HIPS_WIDTH]
				out3[1] -= b[BONE_HIP]
			}

			edgeP == IMU_HIP && edgeC == IMU_R_TH -> {
				out3[0] += 0.5 * b[BONE_HIPS_WIDTH]
				out3[1] -= b[BONE_HIP]
			}

			edgeP == IMU_L_TH && edgeC == IMU_L_SH -> {
				out3[1] -= b[BONE_UPPER_LEG]
			}

			edgeP == IMU_R_TH && edgeC == IMU_R_SH -> {
				out3[1] -= b[BONE_UPPER_LEG]
			}
		}
	}

	private fun scoreSvfConsensusCandidate(
		sensorSlot: Int,
		seriesList: List<EdgeYawSeries>,
		tCands: DoubleArray,
		tStart: Double,
		tEnd: Double,
		cusumH: Double,
	): SvfSlipCandidate? {
		val nE = seriesList.size
		val nT = tCands.size
		val diffs = Array(nE) { DoubleArray(nT) }
		val glrs = Array(nE) { DoubleArray(nT) }
		val validMask = BooleanArray(nT) { true }

		for (ei in 0 until nE) {
			val se = seriesList[ei]
			val totW = se.totW
			val cwxEnd = se.cwx[se.cwx.size - 1]
			val cwx2End = se.cwx2[se.cwx2.size - 1]
			val minW = SLIP_MIN_WEIGHT_FRAC * totW
			for (j in 0 until nT) {
				val k = searchSortedLeft(se.tD, tCands[j])
				val w1 = se.cw[k]
				val w2 = totW - w1
				if (w1 < minW || w2 < minW) {
					validMask[j] = false
				}
				val w1S = max(w1, 1e-9)
				val w2S = max(w2, 1e-9)
				val mu1 = se.cwx[k] / w1S
				val cwx2Rem = cwxEnd - se.cwx[k]
				val mu2 = cwx2Rem / w2S
				val d = mu2 - mu1
				diffs[ei][j] = d
				val ss1 = se.cwx2[k] - (se.cwx[k] * se.cwx[k]) / w1S
				val ss2 = (cwx2End - se.cwx2[k]) - (cwx2Rem * cwx2Rem) / w2S
				val varS = max((ss1 + ss2) / totW, 1.0)
				glrs[ei][j] = (w1 * w2 / totW) * (d * d) / (varS * 100.0)
			}
		}

		var jBest = -1
		var bestScore = -1.0
		var bestMinStep = 0.0
		var bestMinGlr = 0.0
		var bestMaxGlr = 0.0

		for (j in 0 until nT) {
			if (!validMask[j]) continue
			var allPos = true
			var allNeg = true
			var minAbs = Double.POSITIVE_INFINITY
			var minG = Double.POSITIVE_INFINITY
			var maxG = 0.0
			var sumG = 0.0
			for (ei in 0 until nE) {
				val d = diffs[ei][j]
				if (d <= 0.0) allPos = false
				if (d >= 0.0) allNeg = false
				val ad = abs(d)
				if (ad < minAbs) minAbs = ad
				val g = glrs[ei][j]
				if (g < minG) minG = g
				if (g > maxG) maxG = g
				sumG += g
			}
			if ((!allPos && !allNeg) || minAbs < SLIP_MIN_STEP_DEG) continue
			val score = minG + 0.05 * sumG
			if (score > bestScore) {
				bestScore = score
				jBest = j
				bestMinStep = minAbs
				bestMinGlr = minG
				bestMaxGlr = maxG
			}
		}
		if (jBest < 0) return null

		var wSum = 0.0
		var wdSum = 0.0
		var maxCusum = 0.0
		val edges = Array(nE) { "" }
		for (ei in 0 until nE) {
			val se = seriesList[ei]
			edges[ei] = se.edgeName
			wSum += se.totW
			wdSum += diffs[ei][jBest] * se.totW
			if (se.cusumStat > maxCusum) maxCusum = se.cusumStat
		}
		val meanStep = wdSum / wSum
		if (bestMinStep < SLIP_MIN_STEP_DEG ||
			abs(meanStep) < SLIP_MIN_MEAN_STEP_DEG ||
			bestMinGlr < SLIP_MIN_EDGE_GLR ||
			maxCusum < cusumH
		) {
			return null
		}

		val tSlip = tCands[jBest]
		val maskSide = if ((tSlip - tStart) < (tEnd - tSlip)) "pre" else "post"
		val ev = CalibV34SlipEvent(
			kind = "svf_yaw",
			imuSlot = sensorSlot,
			splitTimeS = tSlip,
			stepDeg = meanStep,
			snrOrGlr = bestMaxGlr,
			maskSide = maskSide,
			maskKeys = sensorMaskKeys(sensorSlot),
		)
		return SvfSlipCandidate(ev, bestMinGlr, bestMaxGlr, bestMinStep, edges)
	}

	// -----------------------------------------------------------------------
	// 6. Yaw-invariant upright g_pcb tilt-slip detector
	// -----------------------------------------------------------------------

	internal fun detectGpcbStrapSlips(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		r8: CalibV34BodyResult,
		minStepDeg: Double = GPCB_MIN_STEP_DEG,
		maxWithinMedDeg: Double = GPCB_MAX_WITHIN_MED_DEG,
		minSnr: Double = GPCB_MIN_SNR,
		minIsolationDeg: Double = GPCB_MIN_ISOLATION_DEG,
		minStandBlocksSide: Int = GPCB_MIN_STAND_BLOCKS_SIDE,
	): List<CalibV34SlipEvent> {
		val metas = detectGpcbStrapSlipsWithMeta(
			precond,
			regimes,
			r8,
			minStepDeg,
			maxWithinMedDeg,
			minSnr,
			minIsolationDeg,
			minStandBlocksSide,
		)
		val out = ArrayList<CalibV34SlipEvent>(metas.size)
		for (m in metas) out.add(m.event)
		return out
	}

	private fun detectGpcbStrapSlipsWithMeta(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		r8: CalibV34BodyResult,
		minStepDeg: Double = GPCB_MIN_STEP_DEG,
		maxWithinMedDeg: Double = GPCB_MAX_WITHIN_MED_DEG,
		minSnr: Double = GPCB_MIN_SNR,
		minIsolationDeg: Double = GPCB_MIN_ISOLATION_DEG,
		minStandBlocksSide: Int = GPCB_MIN_STAND_BLOCKS_SIDE,
	): List<GpcbSlipMeta> {
		val n = precond.nGrid
		if (n < 100) return emptyList()

		val activeList = IntArray(GPCB_BODY_SLOTS.size)
		var nActImu = 0
		for (s in GPCB_BODY_SLOTS) {
			val sens = precond.sensors[imuToSensor(s)]
			if (sens != null && sens.present && r8.activeImus.contains(s)) {
				activeList[nActImu++] = s
			}
		}
		if (nActImu < 4) return emptyList()

		val tStart = precond.tGridS(0)
		val tEnd = precond.tGridS(n - 1)
		val dur = max(0.0, tEnd - tStart)
		val t0Stand = precond.tGridS(regimes.standAnchorIdx)
		val nBlk = floor(dur / GPCB_BLOCK_S).toInt()
		if (nBlk < 2 * minStandBlocksSide) return emptyList()

		// Precompute unit g0 = R_stand[s][1, :] for each active IMU
		val g0X = DoubleArray(nActImu)
		val g0Y = DoubleArray(nActImu)
		val g0Z = DoubleArray(nActImu)
		val hasG0 = BooleanArray(nActImu)
		val sensArr = Array<CalibV34PrecondSensor>(nActImu) { k -> precond.sensors[imuToSensor(activeList[k])]!! }
		for (k in 0 until nActImu) {
			val rSt = r8.rStand[activeList[k]]
			val gx = rSt[3]
			val gy = rSt[4]
			val gz = rSt[5]
			val gn = sqrt(gx * gx + gy * gy + gz * gz)
			if (gn.isFinite() && gn > 0.5) {
				g0X[k] = gx / gn
				g0Y[k] = gy / gn
				g0Z[k] = gz / gn
				hasG0[k] = true
			}
		}

		// Pass 1: build scalar standFrame[n] without allocating n x 3 gravity arrays
		val standFrame = buildGpcbStandFrameMask(n, regimes, sensArr, g0X, g0Y, g0Z, hasG0)

		// Pass 2: collect calm upright 0.5 s blocks
		val bt0List = DoubleArray(nBlk)
		val bt1List = DoubleArray(nBlk)
		val bgX = Array(nActImu) { DoubleArray(nBlk) }
		val bgY = Array(nActImu) { DoubleArray(nBlk) }
		val bgZ = Array(nActImu) { DoubleArray(nBlk) }
		val wCount = collectGpcbCalmBlocks(
			n, tStart, nBlk, standFrame, sensArr, bt0List, bt1List, bgX, bgY, bgZ,
		)

		if (wCount < 2 * minStandBlocksSide) return emptyList()

		// Pass 3: split-point search + simultaneous body & contralateral isolation
		val accepted = ArrayList<GpcbSlipMeta>()
		val minKeepS = max(10.0, 0.20 * dur)
		val spBuf1 = DoubleArray(wCount)
		val spBuf2 = DoubleArray(wCount)
		val otherBuf = DoubleArray(nActImu)

		for (ai in 0 until nActImu) {
			val slot = activeList[ai]
			val gx = bgX[ai]
			val gy = bgY[ai]
			val gz = bgZ[ai]

			var bestStep = 0.0
			var bestK = 0
			var bestWmed = 99.0
			var bestSnr = 0.0

			for (k in minStandBlocksSide..(wCount - minStandBlocksSide)) {
				val step = gpcbMeanAngleStepDeg(gx, gy, gz, 0, k, wCount)
				if (step > bestStep) {
					val sp1 = gpcbSpreadMedianDeg(gx, gy, gz, 0, k, spBuf1)
					val sp2 = gpcbSpreadMedianDeg(gx, gy, gz, k, wCount, spBuf2)
					val wmed = max(sp1, sp2)
					bestStep = step
					bestK = k
					bestWmed = wmed
					bestSnr = step / max(wmed, 0.5)
				}
			}

			if (bestK <= 0 || bestStep < minStepDeg || bestWmed > maxWithinMedDeg || bestSnr < minSnr) {
				continue
			}

			val contraSlot = contraImuSlot(slot)
			var contraStep = Double.NaN
			var nOther = 0
			for (oi in 0 until nActImu) {
				if (oi == ai) continue
				val stO = gpcbMeanAngleStepDeg(bgX[oi], bgY[oi], bgZ[oi], 0, bestK, wCount)
				otherBuf[nOther++] = stO
				if (activeList[oi] == contraSlot) contraStep = stO
			}
			val medOther = if (nOther > 0) {
				IkMath.sortInPlace(otherBuf, nOther)
				computeMedianSorted(otherBuf, nOther)
			} else {
				0.0
			}
			val effContra = if (contraStep.isFinite()) contraStep else medOther
			val isoOther = bestStep - medOther
			val isoContra = bestStep - effContra
			if (isoOther < minIsolationDeg || isoContra < minIsolationDeg) continue

			val tPreEnd = bt1List[bestK - 1]
			val tPostStart = bt0List[bestK]
			val tMid = 0.5 * (tPreEnd + tPostStart)
			val maskSide: String
			var tCut: Double
			if (t0Stand >= tMid) {
				maskSide = "pre"
				tCut = tPostStart
				if ((tEnd - tCut) < minKeepS) tCut = tMid
			} else {
				maskSide = "post"
				tCut = tPreEnd
				if ((tCut - tStart) < minKeepS) tCut = tMid
			}

			val ev = CalibV34SlipEvent(
				kind = "gpcb_tilt",
				imuSlot = slot,
				splitTimeS = tCut,
				stepDeg = bestStep,
				snrOrGlr = bestSnr,
				maskSide = maskSide,
				maskKeys = sensorMaskKeys(slot),
			)
			accepted.add(GpcbSlipMeta(ev, tPostStart))
		}

		sortGpcbMetaDesc(accepted)
		return accepted
	}

	private fun buildGpcbStandFrameMask(
		n: Int,
		regimes: CalibV34RegimesResult,
		sensArr: Array<CalibV34PrecondSensor>,
		g0X: DoubleArray,
		g0Y: DoubleArray,
		g0Z: DoubleArray,
		hasG0: BooleanArray,
	): BooleanArray {
		val nActImu = sensArr.size
		val standFrame = BooleanArray(n)
		val tiltBuf = DoubleArray(nActImu)
		val rBuf = DoubleArray(9)
		for (i in 0 until n) {
			val still = regimes.bodyStillW[i].toDouble()
			val nonSeat = regimes.nonSeatedW[i].toDouble()
			val df = regimes.dropFrac[i].toDouble()
			if (!still.isFinite() || still < 0.55) continue
			if (!nonSeat.isFinite() || nonSeat < 0.80) continue
			if (!df.isFinite() || abs(df) > 0.07) continue

			var allFin = true
			var nTilt = 0
			for (k in 0 until nActImu) {
				val sens = sensArr[k]
				val qx = sens.qx[i].toDouble()
				val qy = sens.qy[i].toDouble()
				val qz = sens.qz[i].toDouble()
				val qw = sens.qw[i].toDouble()
				if (!qx.isFinite() || !qy.isFinite() || !qz.isFinite() || !qw.isFinite()) {
					allFin = false
					break
				}
				if (hasG0[k]) {
					IkMath.quatToMat3(qx, qy, qz, qw, rBuf, 0)
					val dot = (rBuf[3] * g0X[k] + rBuf[4] * g0Y[k] + rBuf[5] * g0Z[k]).coerceIn(-1.0, 1.0)
					tiltBuf[nTilt++] = acos(dot) * RAD_TO_DEG
				}
			}
			if (!allFin) continue
			if (nTilt > 0) {
				IkMath.sortInPlace(tiltBuf, nTilt)
				val medTilt = computeMedianSorted(tiltBuf, nTilt)
				if (medTilt >= GPCB_STAND_MED_TILT_DEG) continue
			}
			standFrame[i] = true
		}
		return standFrame
	}

	private fun collectGpcbCalmBlocks(
		n: Int,
		tStart: Double,
		nBlk: Int,
		standFrame: BooleanArray,
		sensArr: Array<CalibV34PrecondSensor>,
		bt0List: DoubleArray,
		bt1List: DoubleArray,
		bgX: Array<DoubleArray>,
		bgY: Array<DoubleArray>,
		bgZ: Array<DoubleArray>,
	): Int {
		val nActImu = sensArr.size
		val minBlkFrames = max(5, round(0.25 / DT_GRID).toInt())
		val idxBuf = IntArray(64)
		val gSegX = DoubleArray(64)
		val gSegY = DoubleArray(64)
		val gSegZ = DoubleArray(64)
		val angsBuf = DoubleArray(64)
		val curGmX = DoubleArray(nActImu)
		val curGmY = DoubleArray(nActImu)
		val curGmZ = DoubleArray(nActImu)
		val rBuf = DoubleArray(9)
		var wCount = 0

		for (bi in 0 until nBlk) {
			val ts0 = tStart + bi * GPCB_BLOCK_S
			val ts1 = ts0 + GPCB_BLOCK_S
			val iStart = searchSortedLeftGrid(n, ts0)
			val iEnd = searchSortedLeftGrid(n, ts1)
			var cnt = 0
			for (i in iStart until iEnd) {
				if (standFrame[i]) {
					if (cnt < idxBuf.size) idxBuf[cnt] = i
					cnt++
				}
			}
			if (cnt < minBlkFrames || cnt > idxBuf.size) continue

			var calm = true
			for (k in 0 until nActImu) {
				val sens = sensArr[k]
				var sx = 0.0
				var sy = 0.0
				var sz = 0.0
				for (j in 0 until cnt) {
					val fi = idxBuf[j]
					IkMath.quatToMat3(
						sens.qx[fi].toDouble(),
						sens.qy[fi].toDouble(),
						sens.qz[fi].toDouble(),
						sens.qw[fi].toDouble(),
						rBuf,
						0,
					)
					gSegX[j] = rBuf[3]
					gSegY[j] = rBuf[4]
					gSegZ[j] = rBuf[5]
					sx += rBuf[3]
					sy += rBuf[4]
					sz += rBuf[5]
				}
				val mx = sx / cnt
				val my = sy / cnt
				val mz = sz / cnt
				val gn = sqrt(mx * mx + my * my + mz * mz)
				if (!gn.isFinite() || gn < 0.99) {
					calm = false
					break
				}
				val ux = mx / gn
				val uy = my / gn
				val uz = mz / gn
				for (j in 0 until cnt) {
					val dot = (gSegX[j] * ux + gSegY[j] * uy + gSegZ[j] * uz).coerceIn(-1.0, 1.0)
					angsBuf[j] = acos(dot) * RAD_TO_DEG
				}
				IkMath.sortInPlace(angsBuf, cnt)
				if (linearPercentileSorted(angsBuf, cnt, 95.0) > GPCB_CALM_P95_DEG) {
					calm = false
					break
				}
				curGmX[k] = ux
				curGmY[k] = uy
				curGmZ[k] = uz
			}
			if (calm) {
				bt0List[wCount] = ts0
				bt1List[wCount] = ts1
				for (k in 0 until nActImu) {
					bgX[k][wCount] = curGmX[k]
					bgY[k][wCount] = curGmY[k]
					bgZ[k][wCount] = curGmZ[k]
				}
				wCount++
			}
		}
		return wCount
	}

	private fun gpcbMeanAngleStepDeg(
		gx: DoubleArray,
		gy: DoubleArray,
		gz: DoubleArray,
		start: Int,
		split: Int,
		end: Int,
	): Double {
		var x1 = 0.0
		var y1 = 0.0
		var z1 = 0.0
		for (i in start until split) {
			x1 += gx[i]
			y1 += gy[i]
			z1 += gz[i]
		}
		val n1 = max(sqrt(x1 * x1 + y1 * y1 + z1 * z1), 1e-12)
		var x2 = 0.0
		var y2 = 0.0
		var z2 = 0.0
		for (i in split until end) {
			x2 += gx[i]
			y2 += gy[i]
			z2 += gz[i]
		}
		val n2 = max(sqrt(x2 * x2 + y2 * y2 + z2 * z2), 1e-12)
		val dot = ((x1 * x2 + y1 * y2 + z1 * z2) / (n1 * n2)).coerceIn(-1.0, 1.0)
		return acos(dot) * RAD_TO_DEG
	}

	private fun gpcbSpreadMedianDeg(
		gx: DoubleArray,
		gy: DoubleArray,
		gz: DoubleArray,
		start: Int,
		end: Int,
		scratch: DoubleArray,
	): Double {
		val cnt = end - start
		if (cnt <= 0) return 0.0
		var mx = 0.0
		var my = 0.0
		var mz = 0.0
		for (i in start until end) {
			mx += gx[i]
			my += gy[i]
			mz += gz[i]
		}
		val mn = max(sqrt(mx * mx + my * my + mz * mz), 1e-12)
		mx /= mn
		my /= mn
		mz /= mn
		for (j in 0 until cnt) {
			val i = start + j
			val dot = (gx[i] * mx + gy[i] * my + gz[i] * mz).coerceIn(-1.0, 1.0)
			scratch[j] = acos(dot) * RAD_TO_DEG
		}
		IkMath.sortInPlace(scratch, cnt)
		return computeMedianSorted(scratch, cnt)
	}

	// -----------------------------------------------------------------------
	// 7. Single-channel magnitude CUSUM/GLR step & burst detector
	// -----------------------------------------------------------------------

	private fun detectChannelMagnitudeSteps(
		chName: String,
		ch: CalibV34ChannelResidual,
		cusumK: Double,
		cusumH: Double,
	): MagStepResult? {
		val flags = classifyChannel(chName)
		if (flags.isFloorSensitive) return null
		val nSamp = ch.nSamples
		val dim = max(1, ch.dim)
		if (nSamp < 200) return null

		val magTmp = DoubleArray(nSamp)
		val tTmp = DoubleArray(nSamp)
		var nAct = 0
		for (k in 0 until nSamp) {
			val wb = ch.weight[k].toDouble()
			if (!wb.isFinite() || wb <= 1e-12) continue
			val scale = normalizeSvfRwScale(chName, ch, k)
			val base = k * dim
			var sq = 0.0
			var fin = true
			for (d in 0 until dim) {
				val v = ch.res[base + d].toDouble() * scale
				if (!v.isFinite()) {
					fin = false
					break
				}
				sq += v * v
			}
			if (!fin) continue
			magTmp[nAct] = sqrt(sq / dim)
			tTmp[nAct] = ch.timeIdx[k] * DT_GRID
			nAct++
		}
		if (nAct < 200) return null

		val t0Raw = tTmp[0]
		val t1 = tTmp[nAct - 1]
		if ((t1 - t0Raw) < 12.0) return null
		val t0 = floor(t0Raw / MAG_BLOCK_S) * MAG_BLOCK_S

		val nBlk = max(8, ceil((t1 - t0) / MAG_BLOCK_S).toInt())
		val cnt = IntArray(nBlk)
		val sM = DoubleArray(nBlk)
		for (i in 0 until nAct) {
			val bi = ((tTmp[i] - t0) / MAG_BLOCK_S).toInt().coerceIn(0, nBlk - 1)
			cnt[bi]++
			sM[bi] += magTmp[i]
		}
		var nGood = 0
		for (bi in 0 until nBlk) {
			if (cnt[bi] >= 5) nGood++
		}
		if (nGood < 2 * MAG_MIN_BLOCKS_SIDE + 2) return null

		val goodBins = IntArray(nGood)
		val bT = DoubleArray(nGood)
		val bV = DoubleArray(nGood)
		var gi = 0
		for (bi in 0 until nBlk) {
			if (cnt[bi] >= 5) {
				goodBins[gi] = bi
				bT[gi] = t0 + (bi + 0.5) * MAG_BLOCK_S
				bV[gi] = sM[bi] / cnt[bi]
				gi++
			}
		}

		val mm = DoubleArray(2)
		robustMedMad(bV, nGood, mm)
		val med = mm[0]
		val mad = mm[1]
		val sortedV = bV.copyOf()
		IkMath.sortInPlace(sortedV, nGood)
		val q25 = linearPercentileSorted(sortedV, nGood, 25.0)
		val sigBase = max(mad, max(0.25 * max(med, 0.20), 0.15))

		val zCusum = DoubleArray(nGood)
		for (i in 0 until nGood) zCusum[i] = (bV[i] - med) / sigBase
		val cRes = DoubleArray(3)
		vectorizedTwoSidedCusum(zCusum, nGood, cusumK, cusumH, cRes)
		val cusumStat = cRes[0]
		if (cusumStat < cusumH || cRes[2] == 0.0) return null

		// Check single split-point step
		val cs = DoubleArray(nGood + 1)
		for (i in 0 until nGood) cs[i + 1] = cs[i] + bV[i]
		var kBest = MAG_MIN_BLOCKS_SIDE
		var bestAbsDiff = -1.0
		var bestMu1 = 0.0
		var bestMu2 = 0.0
		for (k in MAG_MIN_BLOCKS_SIDE until (nGood - MAG_MIN_BLOCKS_SIDE)) {
			val mu1 = cs[k] / k
			val mu2 = (cs[nGood] - cs[k]) / (nGood - k)
			val ad = abs(mu2 - mu1)
			if (ad > bestAbsDiff) {
				bestAbsDiff = ad
				kBest = k
				bestMu1 = mu1
				bestMu2 = mu2
			}
		}
		val loMu = min(bestMu1, bestMu2)
		val hiMu = max(bestMu1, bestMu2)
		val ratio = hiMu / max(loMu, 0.15)
		val s1 = popStd(bV, 0, kBest, bestMu1)
		val s2 = popStd(bV, kBest, nGood, bestMu2)
		val sp = max(sqrt(0.5 * (s1 * s1 + s2 * s2)), 0.15)
		val snr = bestAbsDiff / sp

		if (ratio >= MAG_MIN_STEP_RATIO && snr >= MAG_MIN_GLR_SNR && hiMu > flags.absFloor) {
			val tSlip = bT[kBest]
			val maskSide = if (bestMu2 > bestMu1) "post" else "pre"
			val tStartS = if (maskSide == "post") tSlip else t0
			val tEndS = if (maskSide == "post") t1 else tSlip
			val ev = CalibV34SlipEvent(
				kind = "mag_step",
				imuSlot = -1,
				splitTimeS = tSlip,
				stepDeg = ratio,
				snrOrGlr = snr,
				maskSide = maskSide,
				maskKeys = arrayOf(flags.maskKey),
				endTimeS = tEndS,
			)
			return MagStepResult(ev, flags.maskKey, flags.isArm, tStartS, tEndS)
		}

		// Check contiguous high-residual burst using true fixed 0.50 s clock-bin index
		// so empty gaps never get bridged into a single burst.
		val highThr = max(flags.absFloor, MAG_MIN_STEP_RATIO * max(med, max(q25, 0.25)))
		var hiCount = 0
		for (i in 0 until nGood) {
			if (bV[i] > highThr) hiCount++
		}
		if (hiCount >= MAG_MIN_BLOCKS_SIDE && (nGood - hiCount) >= MAG_MIN_BLOCKS_SIDE) {
			var bestLen = 0
			var bestSt = 0
			var bestEn = 0
			var curSt = -1
			var prevBin = -2
			for (i in 0..nGood) {
				val isHi = i < nGood && bV[i] > highThr
				if (isHi) {
					if (curSt < 0) {
						curSt = i
					} else if (goodBins[i] != prevBin + 1) {
						val len = i - curSt
						if (len > bestLen) {
							bestLen = len
							bestSt = curSt
							bestEn = i
						}
						curSt = i
					}
					prevBin = goodBins[i]
				} else if (curSt >= 0) {
					val len = i - curSt
					if (len > bestLen) {
						bestLen = len
						bestSt = curSt
						bestEn = i
					}
					curSt = -1
					prevBin = -2
				}
			}
			if (bestLen >= MAG_MIN_BLOCKS_SIDE) {
				val burstMu = (cs[bestEn] - cs[bestSt]) / bestLen
				val bgCnt = nGood - bestLen
				val bgMu = (cs[nGood] - (cs[bestEn] - cs[bestSt])) / bgCnt
				var bgVar = 0.0
				for (i in 0 until nGood) {
					if (i < bestSt || i >= bestEn) {
						val d = bV[i] - bgMu
						bgVar += d * d
					}
				}
				val bgSd = max(sqrt(bgVar / bgCnt), 0.15)
				val bRatio = burstMu / max(bgMu, 0.15)
				val bSnr = (burstMu - bgMu) / bgSd
				if (bRatio >= MAG_MIN_STEP_RATIO && bSnr >= MAG_MIN_GLR_SNR) {
					val tStartS = bT[bestSt] - 0.5 * MAG_BLOCK_S
					val tEndS = bT[bestEn - 1] + 0.5 * MAG_BLOCK_S
					val ev = CalibV34SlipEvent(
						kind = "mag_burst",
						imuSlot = -1,
						splitTimeS = bT[bestSt],
						stepDeg = bRatio,
						snrOrGlr = bSnr,
						maskSide = "window",
						maskKeys = arrayOf(flags.maskKey),
						endTimeS = tEndS,
					)
					return MagStepResult(ev, flags.maskKey, flags.isArm, tStartS, tEndS)
				}
			}
		}
		return null
	}

	// -----------------------------------------------------------------------
	// 7b. v4.1 fault containment: g_pcb bursts, vertical HMD warps,
	//     shared hip-motion guard, end-of-capture slips, universal RefLock
	// -----------------------------------------------------------------------

	internal fun resolveUniversalRefBad(
		slot: Int,
		allChannels: Map<String, CalibV34ChannelResidual>,
		segmentMask: Map<String, BooleanArray>,
		i0: Int,
		nGrid: Int,
	): BooleanArray? {
		val rawKeys = sensorMaskKeys(slot)
		if (rawKeys.isEmpty() || i0 !in 0 until nGrid) return null
		var badOut: BooleanArray? = null
		var nActive = 0
		for (mk in rawKeys) {
			if (mk.startsWith("SVF_")) {
				if (!allChannels.containsKey(mk)) continue
				nActive++
				val m = segmentMask[mk] ?: return null
				if (m[i0]) return null
				if (badOut == null) badOut = BooleanArray(nGrid)
				for (i in 0 until nGrid) if (!m[i]) badOut[i] = true
			} else if (mk == "LEG_L" || mk == "LEG_R") {
				val side = mk[mk.length - 1]
				val r2K = "R2_LEG_$side"
				val r3K = "R3_FLOOR_$side"
				val present = segmentMask.containsKey(mk) ||
					allChannels.containsKey(r2K) ||
					allChannels.containsKey(r3K) ||
					segmentMask.containsKey(r2K) ||
					segmentMask.containsKey(r3K)
				if (!present) continue
				nActive++
				val mDirect = segmentMask[mk]
				val mR2 = segmentMask[r2K]
				val mR3 = segmentMask[r3K]
				val directBad = mDirect != null && !mDirect[i0]
				val scopedBad = mR2 != null && !mR2[i0] && mR3 != null && !mR3[i0]
				if (!directBad && !scopedBad) return null
				if (badOut == null) badOut = BooleanArray(nGrid)
				if (directBad && mDirect != null) {
					for (i in 0 until nGrid) if (!mDirect[i]) badOut[i] = true
				}
				if (scopedBad && mR2 != null && mR3 != null) {
					for (i in 0 until nGrid) if (!mR2[i] || !mR3[i]) badOut[i] = true
				}
			} else if (mk == "KNEE_L" || mk == "KNEE_R") {
				val side = mk[mk.length - 1]
				val chK = "R6_KNEE_$side"
				if (!allChannels.containsKey(chK) && !segmentMask.containsKey(mk)) continue
				nActive++
				val m = segmentMask[mk] ?: return null
				if (m[i0]) return null
				if (badOut == null) badOut = BooleanArray(nGrid)
				for (i in 0 until nGrid) if (!m[i]) badOut[i] = true
			} else {
				if (!allChannels.containsKey(mk) && !segmentMask.containsKey(mk)) continue
				nActive++
				val m = segmentMask[mk] ?: return null
				if (m[i0]) return null
				if (badOut == null) badOut = BooleanArray(nGrid)
				for (i in 0 until nGrid) if (!m[i]) badOut[i] = true
			}
		}
		return if (nActive == 0) null else badOut
	}

	internal fun guardKinematicMaskBouts(
		bad: BooleanArray,
		gridBouts: IntArray,
		nBouts: Int,
		maxDrop: DoubleArray,
		existingBad: BooleanArray? = null,
	): BooleanArray {
		val n = bad.size
		if (nBouts <= 2 || !anyTrueIn(bad)) return BooleanArray(n)
		val outBad = bad.copyOf()
		var hasAnyDeep = false
		for (b in 0 until nBouts) {
			if (maxDrop[b] >= PROTECT_DROP_FRAC) {
				hasAnyDeep = true
				break
			}
		}
		val okB = BooleanArray(nBouts)
		computeBoutCleanFlags(outBad, existingBad, gridBouts, nBouts, okB)

		while (hasAnyDeep) {
			var anyDeepOk = false
			for (b in 0 until nBouts) {
				if (okB[b] && maxDrop[b] >= PROTECT_DROP_FRAC) {
					anyDeepOk = true
					break
				}
			}
			if (anyDeepOk) break
			var bestB = -1
			var bestEx = Int.MAX_VALUE
			var bestOut = Int.MAX_VALUE
			for (b in 0 until nBouts) {
				if (maxDrop[b] < PROTECT_DROP_FRAC) continue
				var exCnt = 0
				var outCnt = 0
				for (i in 0 until n) {
					if (gridBouts[i] == b) {
						if (outBad[i]) outCnt++
						if (existingBad != null && existingBad[i]) exCnt++
					}
				}
				if (outCnt == 0) continue
				if (exCnt < bestEx || (exCnt == bestEx && outCnt < bestOut)) {
					bestEx = exCnt
					bestOut = outCnt
					bestB = b
				}
			}
			if (bestB < 0) break
			for (i in 0 until n) if (gridBouts[i] == bestB) outBad[i] = false
			computeBoutCleanFlags(outBad, existingBad, gridBouts, nBouts, okB)
		}

		while (countTrueIn(okB) < 2) {
			var bestB = -1
			var bestOut = Int.MAX_VALUE
			for (b in 0 until nBouts) {
				if (okB[b]) continue
				var outCnt = 0
				for (i in 0 until n) {
					if (gridBouts[i] == b && outBad[i]) outCnt++
				}
				if (outCnt > 0 && outCnt < bestOut) {
					bestOut = outCnt
					bestB = b
				}
			}
			if (bestB < 0) return BooleanArray(n)
			for (i in 0 until n) if (gridBouts[i] == bestB) outBad[i] = false
			computeBoutCleanFlags(outBad, existingBad, gridBouts, nBouts, okB)
		}
		return outBad
	}

	private fun computeBoutCleanFlags(
		outBad: BooleanArray,
		existingBad: BooleanArray?,
		gridBouts: IntArray,
		nBouts: Int,
		outOk: BooleanArray,
	) {
		val totCnt = IntArray(nBouts)
		val cleanCnt = IntArray(nBouts)
		for (i in outBad.indices) {
			val b = gridBouts[i]
			if (b !in 0 until nBouts) continue
			totCnt[b]++
			val isBad = outBad[i] || (existingBad != null && existingBad[i])
			if (!isBad) cleanCnt[b]++
		}
		for (b in 0 until nBouts) {
			val nSel = totCnt[b]
			outOk[b] = nSel > 0 && cleanCnt[b] >= max(5, (0.25 * nSel).toInt())
		}
	}

	private fun refineHeadCorrMask(
		allChannels: Map<String, CalibV34ChannelResidual>,
		scores: List<ChannelScore>,
		headCorrBouts: BooleanArray,
		boundariesS: DoubleArray,
		nGrid: Int,
		gridBouts: IntArray,
		maxDrop: DoubleArray,
		existingBad: BooleanArray?,
	): BooleanArray {
		val nBouts = headCorrBouts.size
		val bad = BooleanArray(nGrid)
		if (!anyTrueIn(headCorrBouts)) return bad

		val chL = allChannels["R2_LEG_L"]
		val chR = allChannels["R2_LEG_R"]
		var scL: ChannelScore? = null
		var scR: ChannelScore? = null
		for (sc in scores) {
			if (sc.channel == "R2_LEG_L") scL = sc
			if (sc.channel == "R2_LEG_R") scR = sc
		}
		if (chL == null || chR == null || scL == null || scR == null) {
			for (i in 0 until nGrid) {
				val b = gridBouts[i]
				if (b in 0 until nBouts && headCorrBouts[b]) bad[i] = true
			}
			return guardKinematicMaskBouts(bad, gridBouts, nBouts, maxDrop, existingBad)
		}

		val t1 = (nGrid - 1) * DT_GRID
		val blkS = HEAD_CORR_REFINE_BLOCK_S
		val t0 = 0.0
		val nBlk = max(1, ceil((t1 - t0) / blkS).toInt())
		val rmsL = DoubleArray(nBlk)
		val hasL = BooleanArray(nBlk)
		val rmsR = DoubleArray(nBlk)
		val hasR = BooleanArray(nBlk)
		fillR2BlockRmsM(chL, t0, blkS, nBlk, rmsL, hasL)
		fillR2BlockRmsM(chR, t0, blkS, nBlk, rmsR, hasR)

		val thrL = max(HEAD_CORR_REFINE_FLOOR_M, HEAD_CORR_REFINE_RATIO * max(scL.medRmsPhysM, 0.005))
		val thrR = max(HEAD_CORR_REFINE_FLOOR_M, HEAD_CORR_REFINE_RATIO * max(scR.medRmsPhysM, 0.005))
		val hi = BooleanArray(nBlk)
		for (bi in 0 until nBlk) {
			hi[bi] = hasL[bi] && hasR[bi] && rmsL[bi] > thrL && rmsR[bi] > thrR
		}
		if (nBlk >= 3) {
			val bridged = hi.copyOf()
			for (bi in 1 until (nBlk - 1)) {
				if (hi[bi - 1] && hi[bi + 1]) bridged[bi] = true
			}
			for (bi in 1 until (nBlk - 1)) hi[bi] = bridged[bi]
		}

		var anyRefined = false
		var bi = 0
		while (bi < nBlk) {
			if (!hi[bi]) {
				bi++
				continue
			}
			val stI = bi
			while (bi < nBlk && hi[bi]) bi++
			val enI = bi
			val rt0 = t0 + stI * blkS
			val rt1 = min(t1, t0 + enI * blkS)
			var overlaps = false
			for (b in 0 until nBouts) {
				if (!headCorrBouts[b]) continue
				val b0 = if (b == 0) 0.0 else boundariesS[b - 1]
				val b1 = if (b < boundariesS.size) boundariesS[b] else t1
				if (rt1 >= b0 - 2.0 && rt0 <= b1 + 2.0) {
					overlaps = true
					break
				}
			}
			if (overlaps) {
				val p0 = rt0 - HEAD_CORR_REFINE_PAD_S
				val p1 = rt1 + HEAD_CORR_REFINE_PAD_S
				for (i in 0 until nGrid) {
					val t = i * DT_GRID
					if (t >= p0 && t <= p1) bad[i] = true
				}
				anyRefined = true
			}
		}
		if (!anyRefined) {
			for (i in 0 until nGrid) {
				val b = gridBouts[i]
				if (b in 0 until nBouts && headCorrBouts[b]) bad[i] = true
			}
		}
		return guardKinematicMaskBouts(bad, gridBouts, nBouts, maxDrop, existingBad)
	}

	private fun r2SigmaM(ch: CalibV34ChannelResidual, k: Int): Double {
		val sig = ch.sigma
		if (sig != null && k in sig.indices) {
			val sv = sig[k].toDouble()
			if (sv.isFinite() && sv > 0.0) return sv
		}
		return R2_FALLBACK_SIGMA_M
	}

	private fun fillR2BlockRmsM(
		ch: CalibV34ChannelResidual,
		t0: Double,
		blkS: Double,
		nBlk: Int,
		outRms: DoubleArray,
		outHas: BooleanArray,
	) {
		val dim = max(1, ch.dim)
		val cnt = IntArray(nBlk)
		val ssq = DoubleArray(nBlk)
		for (k in 0 until ch.nSamples) {
			val wb = ch.weight[k].toDouble()
			if (!wb.isFinite() || wb <= 1e-12) continue
			val sigM = r2SigmaM(ch, k)
			val base = k * dim
			var sq = 0.0
			var fin = true
			for (d in 0 until dim) {
				val v = ch.res[base + d].toDouble() * sigM
				if (!v.isFinite()) {
					fin = false
					break
				}
				sq += v * v
			}
			if (!fin) continue
			val bi = ((ch.timeIdx[k] * DT_GRID - t0) / blkS).toInt().coerceIn(0, nBlk - 1)
			cnt[bi]++
			ssq[bi] += sq / dim
		}
		for (bi in 0 until nBlk) {
			if (cnt[bi] >= 5) {
				outHas[bi] = true
				outRms[bi] = sqrt(ssq[bi] / cnt[bi])
			}
		}
	}

	internal fun detectBodyGpcbBursts(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		r8: CalibV34BodyResult,
		excludeSlots: BooleanArray? = null,
		minIsoBlockDeg: Double = GPCB_BURST_MIN_ISO_BLOCK_DEG,
		minMaxIsoDeg: Double = GPCB_BURST_MIN_MAX_ISO_DEG,
		minBlocks: Int = GPCB_BURST_MIN_BLOCKS,
	): List<CalibV34SlipEvent> {
		val n = precond.nGrid
		if (n < 100) return emptyList()
		val activeSlots = IntArray(GPCB_BODY_SLOTS.size)
		var nAct = 0
		for (s in GPCB_BODY_SLOTS) {
			val sens = precond.sensors[imuToSensor(s)]
			if (sens != null && sens.present && r8.activeImus.contains(s)) {
				activeSlots[nAct++] = s
			}
		}
		if (nAct < 4) return emptyList()

		val blkN = max(10, round(GPCB_BURST_BLOCK_S / DT_GRID).toInt())
		val nBlk = n / blkN
		if (nBlk < 6) return emptyList()

		val upDbl = BooleanArray(n)
		for (i in 0 until n) {
			val df = regimes.dropFrac[i].toDouble()
			val ns = regimes.nonSeatedW[i].toDouble()
			val plL = regimes.plantedLW[i].toDouble()
			val plR = regimes.plantedRW[i].toDouble()
			if (df.isFinite() &&
				abs(df) < 0.03 &&
				ns.isFinite() &&
				ns > 0.70 &&
				plL.isFinite() &&
				plL > 0.50 &&
				plR.isFinite() &&
				plR > 0.50
			) {
				upDbl[i] = true
			}
		}

		val tB0 = DoubleArray(nBlk) { b -> precond.tGridS(b * blkN) }
		val tB1 = DoubleArray(nBlk) { b -> precond.tGridS(min(n - 1, (b + 1) * blkN - 1)) }
		val slotDev = Array(NUM_IMU) { DoubleArray(nBlk) { Double.NaN } }
		val slotOk = Array(NUM_IMU) { BooleanArray(nBlk) }

		val gxBuf = DoubleArray(blkN)
		val gyBuf = DoubleArray(blkN)
		val gzBuf = DoubleArray(blkN)
		val angBuf = DoubleArray(blkN)
		val rBuf = DoubleArray(9)

		for (ai in 0 until nAct) {
			val s = activeSlots[ai]
			val sens = precond.sensors[imuToSensor(s)] ?: continue
			computeBurstSlotDevs(
				sens, upDbl, blkN, nBlk, gxBuf, gyBuf, gzBuf, angBuf, rBuf, slotDev[s], slotOk[s],
			)
		}

		val bursts = ArrayList<CalibV34SlipEvent>()
		val peerBuf = DoubleArray(nAct)
		val validB = IntArray(nBlk)
		val iso = DoubleArray(nBlk) { Double.NaN }

		for (ai in 0 until nAct) {
			val s = activeSlots[ai]
			if (excludeSlots != null && s in excludeSlots.indices && excludeSlots[s]) continue
			val ok = slotOk[s]
			if (countTrueIn(ok) < 6) continue
			val adj = adjacentBodySlots(s)
			var nv = 0
			for (b in 0 until nBlk) {
				iso[b] = Double.NaN
				if (!ok[b]) continue
				var nP = 0
				for (pi in 0 until nAct) {
					val p = activeSlots[pi]
					if (p != s && slotOk[p][b]) peerBuf[nP++] = slotDev[p][b]
				}
				if (nP == 0) continue
				IkMath.sortInPlace(peerBuf, nP)
				var maxRef = computeMedianSorted(peerBuf, nP)
				for (nb in adj) {
					if (nb in 0 until NUM_IMU && slotOk[nb][b]) {
						val dv = slotDev[nb][b]
						if (dv > maxRef) maxRef = dv
					}
				}
				iso[b] = slotDev[s][b] - maxRef
				validB[nv++] = b
			}
			if (nv < 6) continue
			collectSlotBurstEvents(
				s, validB, nv, iso, slotDev[s], tB0, tB1, nBlk,
				minIsoBlockDeg, minMaxIsoDeg, minBlocks, bursts,
			)
		}
		return bursts
	}

	private fun computeBurstSlotDevs(
		sens: CalibV34PrecondSensor,
		upDbl: BooleanArray,
		blkN: Int,
		nBlk: Int,
		gxBuf: DoubleArray,
		gyBuf: DoubleArray,
		gzBuf: DoubleArray,
		angBuf: DoubleArray,
		rBuf: DoubleArray,
		outDev: DoubleArray,
		outOk: BooleanArray,
	) {
		val gxBlk = DoubleArray(nBlk)
		val gyBlk = DoubleArray(nBlk)
		val gzBlk = DoubleArray(nBlk)
		val minFrames = blkN / 2
		var nOk = 0
		for (b in 0 until nBlk) {
			val base = b * blkN
			var cnt = 0
			var sx = 0.0
			var sy = 0.0
			var sz = 0.0
			for (off in 0 until blkN) {
				val fi = base + off
				if (!upDbl[fi] || !hasFlag(sens.flags, fi, FLAG_OBSERVED)) continue
				val qx = sens.qx[fi].toDouble()
				val qy = sens.qy[fi].toDouble()
				val qz = sens.qz[fi].toDouble()
				val qw = sens.qw[fi].toDouble()
				if (!qx.isFinite() || !qy.isFinite() || !qz.isFinite() || !qw.isFinite()) continue
				IkMath.quatToMat3(qx, qy, qz, qw, rBuf, 0)
				val gx = rBuf[3]
				val gy = rBuf[4]
				val gz = rBuf[5]
				if (!gx.isFinite() || !gy.isFinite() || !gz.isFinite()) continue
				gxBuf[cnt] = gx
				gyBuf[cnt] = gy
				gzBuf[cnt] = gz
				sx += gx
				sy += gy
				sz += gz
				cnt++
			}
			if (cnt < minFrames) continue
			val mx = sx / cnt
			val my = sy / cnt
			val mz = sz / cnt
			val gn = sqrt(mx * mx + my * my + mz * mz)
			if (!gn.isFinite() || gn <= 0.90) continue
			val ux = mx / gn
			val uy = my / gn
			val uz = mz / gn
			for (j in 0 until cnt) {
				val d = (gxBuf[j] * ux + gyBuf[j] * uy + gzBuf[j] * uz).coerceIn(-1.0, 1.0)
				angBuf[j] = acos(d) * RAD_TO_DEG
			}
			IkMath.sortInPlace(angBuf, cnt)
			if (linearPercentileSorted(angBuf, cnt, 90.0) < 3.5) {
				gxBlk[b] = ux
				gyBlk[b] = uy
				gzBlk[b] = uz
				outOk[b] = true
				nOk++
			}
		}
		if (nOk < 6) return
		val xs = DoubleArray(nOk)
		val ys = DoubleArray(nOk)
		val zs = DoubleArray(nOk)
		var gi = 0
		for (b in 0 until nBlk) {
			if (outOk[b]) {
				xs[gi] = gxBlk[b]
				ys[gi] = gyBlk[b]
				zs[gi] = gzBlk[b]
				gi++
			}
		}
		IkMath.sortInPlace(xs, nOk)
		IkMath.sortInPlace(ys, nOk)
		IkMath.sortInPlace(zs, nOk)
		var medX = computeMedianSorted(xs, nOk)
		var medY = computeMedianSorted(ys, nOk)
		var medZ = computeMedianSorted(zs, nOk)
		val medN = max(sqrt(medX * medX + medY * medY + medZ * medZ), 1e-12)
		medX /= medN
		medY /= medN
		medZ /= medN
		for (b in 0 until nBlk) {
			if (outOk[b]) {
				val d = (gxBlk[b] * medX + gyBlk[b] * medY + gzBlk[b] * medZ).coerceIn(-1.0, 1.0)
				outDev[b] = acos(d) * RAD_TO_DEG
			}
		}
	}

	private fun collectSlotBurstEvents(
		slot: Int,
		validB: IntArray,
		nv: Int,
		iso: DoubleArray,
		dev: DoubleArray,
		tB0: DoubleArray,
		tB1: DoubleArray,
		nBlk: Int,
		minIsoBlockDeg: Double,
		minMaxIsoDeg: Double,
		minBlocks: Int,
		outBursts: MutableList<CalibV34SlipEvent>,
	) {
		val runBuf = IntArray(nv)
		val runIsoBuf = DoubleArray(nv)
		val bgBuf = DoubleArray(nv)
		val isTorso = slot == IMU_HIP || slot == IMU_WAIST || slot == IMU_CHEST
		val kindS = if (isTorso) "gpcb_torso_burst" else "gpcb_leg_burst"
		val keys = sensorMaskKeys(slot)

		var k = 0
		while (k < nv) {
			val b0 = validB[k]
			if (iso[b0] < minIsoBlockDeg) {
				k++
				continue
			}
			var rLen = 0
			runBuf[rLen++] = b0
			var k2 = k + 1
			while (k2 < nv) {
				val bn = validB[k2]
				if (iso[bn] >= minIsoBlockDeg && (tB0[bn] - tB1[runBuf[rLen - 1]]) <= GPCB_BURST_MAX_GAP_S) {
					runBuf[rLen++] = bn
					k2++
				} else {
					break
				}
			}
			k = k2
			if (rLen < minBlocks || rLen > GPCB_BURST_MAX_FRAC * nv) continue

			var maxIso = Double.NEGATIVE_INFINITY
			for (i in 0 until rLen) {
				val iv = iso[runBuf[i]]
				runIsoBuf[i] = iv
				if (iv > maxIso) maxIso = iv
			}
			if (maxIso < minMaxIsoDeg) continue
			IkMath.sortInPlace(runIsoBuf, rLen)
			val medIso = computeMedianSorted(runIsoBuf, rLen)

			var nBg = 0
			for (i in 0 until nv) {
				val bi = validB[i]
				var inRun = false
				for (j in 0 until rLen) {
					if (runBuf[j] == bi) {
						inRun = true
						break
					}
				}
				if (!inRun) bgBuf[nBg++] = dev[bi]
			}
			if (nBg < 4) continue
			IkMath.sortInPlace(bgBuf, nBg)
			val bgMed = computeMedianSorted(bgBuf, nBg)
			val snr = medIso / max(bgMed, 1.0)
			if (bgMed > GPCB_MAX_WITHIN_MED_DEG || snr < 6.0) continue

			val bFirst = runBuf[0]
			val bLast = runBuf[rLen - 1]
			var tS0 = tB0[bFirst]
			for (bp in (bFirst - 1) downTo 0) {
				if (iso[bp].isFinite() && iso[bp] < 5.0) {
					tS0 = max(tB0[bFirst] - GPCB_BURST_PAD_CAP_S, tB1[bp])
					break
				}
			}
			var tS1 = tB1[bLast]
			for (bn in (bLast + 1) until nBlk) {
				if (iso[bn].isFinite() && iso[bn] < 5.0) {
					tS1 = min(tB1[bLast] + GPCB_BURST_PAD_CAP_S, tB0[bn])
					break
				}
			}
			outBursts.add(
				CalibV34SlipEvent(
					kind = kindS,
					imuSlot = slot,
					splitTimeS = tS0,
					stepDeg = maxIso,
					snrOrGlr = snr,
					maskSide = "window",
					maskKeys = keys,
					endTimeS = tS1,
				),
			)
		}
	}

	internal fun detectVerticalHmdWarps(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		bodyBand: CalibV34BandCopy,
		armBand: CalibV34BandCopy?,
		r8: CalibV34BodyResult,
	): List<CalibV34SlipEvent> {
		val n = precond.nGrid
		if (n < 250) return emptyList()
		val headG = precond.sensors[S_HEAD] ?: return emptyList()
		val chestG = precond.sensors[S_CHEST] ?: return emptyList()
		val chestB = bodyBand.sensors[S_CHEST] ?: return emptyList()
		val headA = armBand?.sensors?.get(S_HEAD) ?: return emptyList()
		val headAPy = headA.py ?: return emptyList()
		if (!headG.present || !chestG.present) return emptyList()

		val soleLY = FloatArray(n)
		val soleRY = FloatArray(n)
		if (!computeSoleYFromFk(precond, regimes, r8, soleLY, soleRY)) return emptyList()

		val uHeadY = -r8.bonesM[BONE_NECK]
		val uHeadZ = r8.bonesM[BONE_HEAD]
		val pNkHY = FloatArray(n)
		val vHY = FloatArray(n)
		val rcY0 = FloatArray(n)
		val rcY1 = FloatArray(n)
		val rcY2 = FloatArray(n)
		val okH = BooleanArray(n)
		val okC = BooleanArray(n)
		val rBuf = DoubleArray(9)

		for (i in 0 until n) {
			val vy = if (i == 0) {
				(headAPy[1].toDouble() - headAPy[0].toDouble()) / DT_GRID
			} else if (i == n - 1) {
				(headAPy[n - 1].toDouble() - headAPy[n - 2].toDouble()) / DT_GRID
			} else {
				(headAPy[i + 1].toDouble() - headAPy[i - 1].toDouble()) / (2.0 * DT_GRID)
			}
			vHY[i] = vy.toFloat()
			val pHY = headG.vy[i].toDouble()
			val hqx = headG.qx[i].toDouble()
			val hqy = headG.qy[i].toDouble()
			val hqz = headG.qz[i].toDouble()
			val hqw = headG.qw[i].toDouble()
			val hFin = hasFlag(headG.flags, i, FLAG_OBSERVED) &&
				pHY.isFinite() &&
				vy.isFinite() &&
				hqx.isFinite() &&
				hqy.isFinite() &&
				hqz.isFinite() &&
				hqw.isFinite()
			if (hFin) {
				IkMath.quatToMat3(hqx, hqy, hqz, hqw, rBuf, 0)
				pNkHY[i] = (pHY + rBuf[4] * uHeadY + rBuf[5] * uHeadZ).toFloat()
				okH[i] = true
			} else {
				pNkHY[i] = Float.NaN
			}

			val cqx = chestG.qx[i].toDouble()
			val cqy = chestG.qy[i].toDouble()
			val cqz = chestG.qz[i].toDouble()
			val cqw = chestG.qw[i].toDouble()
			val acy = chestB.ay[i].toDouble()
			if (cqx.isFinite() && cqy.isFinite() && cqz.isFinite() && cqw.isFinite()) {
				IkMath.quatToMat3(cqx, cqy, cqz, cqw, rBuf, 0)
				rcY0[i] = rBuf[3].toFloat()
				rcY1[i] = rBuf[4].toFloat()
				rcY2[i] = rBuf[5].toFloat()
				if (hFin &&
					hasFlag(chestG.flags, i, FLAG_OBSERVED) &&
					hasFlag(chestB.flags, i, FLAG_DERIV_OBS) &&
					acy.isFinite()
				) {
					okC[i] = true
				}
			} else {
				rcY0[i] = Float.NaN
				rcY1[i] = Float.NaN
				rcY2[i] = Float.NaN
			}
		}

		// 5-parameter IRLS for u_c (3), tau_s (1), bias (1) at T=2.0 s
		val fit = fitVerticalWarpParams(
			pNkHY,
			vHY,
			rcY0,
			rcY1,
			rcY2,
			chestB.ay,
			okC,
		) ?: return emptyList()
		val uC0 = fit[0]
		val uC1 = fit[1]
		val uC2 = fit[2]
		val tauS = fit[3]
		if (abs(tauS) >= VWARP_TAU_SAT_FAILSAFE_S) return emptyList()

		// Exact shifted evaluation requiring both bracketing knots valid
		val okSh = BooleanArray(n)
		val pNkHSh = FloatArray(n) { Float.NaN }
		val pSoleLSh = FloatArray(n) { Float.NaN }
		val pSoleRSh = FloatArray(n) { Float.NaN }
		val tEnd = (n - 1) * DT_GRID
		for (i in 0 until n) {
			val tSh = (i * DT_GRID + tauS).coerceIn(0.0, tEnd)
			val fPos = tSh / DT_GRID
			val lo = fPos.toInt().coerceIn(0, n - 1)
			val hi = min(lo + 1, n - 1)
			val frac = fPos - lo
			if (okH[lo] && okH[hi]) {
				okSh[i] = true
				val pHSh = headG.vy[lo].toDouble() * (1.0 - frac) + headG.vy[hi].toDouble() * frac
				pNkHSh[i] = (pNkHY[lo].toDouble() * (1.0 - frac) + pNkHY[hi].toDouble() * frac).toFloat()
				if (okH[i]) {
					val dpTau = pHSh - headG.vy[i].toDouble()
					val sL = soleLY[i].toDouble()
					val sR = soleRY[i].toDouble()
					if (sL.isFinite()) pSoleLSh[i] = (sL + dpTau).toFloat()
					if (sR.isFinite()) pSoleRSh[i] = (sR + dpTau).toFloat()
				}
			}
		}

		val warps = ArrayList<CalibV34SlipEvent>()
		scanWarpScale(
			n, regimes, okC, okSh, chestB.ay, pNkHSh, rcY0, rcY1, rcY2,
			uC0, uC1, uC2, pSoleLSh, pSoleRSh,
			VWARP_SHORT_T_S, VWARP_SHORT_MIN_CM, "2s", warps,
		)
		scanWarpScale(
			n, regimes, okC, okSh, chestB.ay, pNkHSh, rcY0, rcY1, rcY2,
			uC0, uC1, uC2, pSoleLSh, pSoleRSh,
			VWARP_LONG_T_S, VWARP_LONG_MIN_CM, "6s", warps,
		)
		detectWarpSoleStep(n, regimes, okSh, pSoleLSh, pSoleRSh, warps)
		return warps
	}

	private fun computeSoleYFromFk(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		r8: CalibV34BodyResult,
		outSoleLY: FloatArray,
		outSoleRY: FloatArray,
	): Boolean {
		val n = precond.nGrid
		val head = precond.sensors[S_HEAD] ?: return false
		val chest = precond.sensors[imuToSensor(IMU_CHEST)] ?: return false
		val hip = precond.sensors[imuToSensor(IMU_HIP)] ?: return false
		val lTh = precond.sensors[imuToSensor(IMU_L_TH)] ?: return false
		val rTh = precond.sensors[imuToSensor(IMU_R_TH)] ?: return false
		val lSh = precond.sensors[imuToSensor(IMU_L_SH)] ?: return false
		val rSh = precond.sensors[imuToSensor(IMU_R_SH)] ?: return false
		if (!r8.activeImus.contains(IMU_CHEST) ||
			!r8.activeImus.contains(IMU_HIP) ||
			!r8.activeImus.contains(IMU_L_TH) ||
			!r8.activeImus.contains(IMU_R_TH) ||
			!r8.activeImus.contains(IMU_L_SH) ||
			!r8.activeImus.contains(IMU_R_SH)
		) {
			return false
		}
		val hasWaist = r8.activeImus.contains(IMU_WAIST) && precond.sensors[imuToSensor(IMU_WAIST)]?.present == true
		val waist = if (hasWaist) precond.sensors[imuToSensor(IMU_WAIST)] else null

		val lHead = r8.bonesM[BONE_HEAD]
		val lNeck = r8.bonesM[BONE_NECK]
		val lChTot = r8.bonesM[BONE_UPPER_CHEST] + r8.bonesM[BONE_CHEST]
		val lWa = r8.bonesM[BONE_WAIST]
		val lHip = r8.bonesM[BONE_HIP]
		val wHip = r8.bonesM[BONE_HIPS_WIDTH]
		val lThM = r8.bonesM[BONE_UPPER_LEG]
		val lTi = max(0.0, r8.bonesM[BONE_LOWER_LEG] - r8.hAnkM)
		val hAnk = r8.hAnkM
		val t0S = precond.tGridS(regimes.standAnchorIdx)

		val rrCh = DoubleArray(9)
		val rrHp = DoubleArray(9)
		val rrWa = DoubleArray(9)
		val rrLTh = DoubleArray(9)
		val rrRTh = DoubleArray(9)
		val rrLSh = DoubleArray(9)
		val rrRSh = DoubleArray(9)
		computeSlotRRight(r8, IMU_CHEST, rrCh)
		computeSlotRRight(r8, IMU_HIP, rrHp)
		if (hasWaist) computeSlotRRight(r8, IMU_WAIST, rrWa)
		computeSlotRRight(r8, IMU_L_TH, rrLTh)
		computeSlotRRight(r8, IMU_R_TH, rrRTh)
		computeSlotRRight(r8, IMU_L_SH, rrLSh)
		computeSlotRRight(r8, IMU_R_SH, rrRSh)

		val rH = DoubleArray(9)
		val rCh = DoubleArray(9)
		val rHp = DoubleArray(9)
		val rWa = DoubleArray(9)
		val rLt = DoubleArray(9)
		val rRt = DoubleArray(9)
		val rLs = DoubleArray(9)
		val rRs = DoubleArray(9)
		val t9a = DoubleArray(9)
		val t9b = DoubleArray(9)
		val t3 = DoubleArray(3)

		for (i in 0 until n) {
			val tS = i * DT_GRID
			IkMath.quatToMat3(head.qx[i].toDouble(), head.qy[i].toDouble(), head.qz[i].toDouble(), head.qw[i].toDouble(), rH, 0)
			computeImuWorldMat3(chest, r8, IMU_CHEST, rrCh, tS, t0S, t9a, t9b, rCh)
			computeImuWorldMat3(hip, r8, IMU_HIP, rrHp, tS, t0S, t9a, t9b, rHp)
			if (waist != null) {
				computeImuWorldMat3(waist, r8, IMU_WAIST, rrWa, tS, t0S, t9a, t9b, rWa)
			} else {
				waistWithoutTracker(rHp, rCh, rWa, t9a, t3)
			}
			computeImuWorldMat3(lTh, r8, IMU_L_TH, rrLTh, tS, t0S, t9a, t9b, rLt)
			computeImuWorldMat3(rTh, r8, IMU_R_TH, rrRTh, tS, t0S, t9a, t9b, rRt)
			computeImuWorldMat3(lSh, r8, IMU_L_SH, rrLSh, tS, t0S, t9a, t9b, rLs)
			computeImuWorldMat3(rSh, r8, IMU_R_SH, rrRSh, tS, t0S, t9a, t9b, rRs)

			// Lumbar-only smooth spine curvature matching r8_body_legs_solve._curved_spine_deltas_rad
			val hpWa11 = rHp[1] * rWa[1] + rHp[4] * rWa[4] + rHp[7] * rWa[7]
			val hpWa21 = rHp[2] * rWa[1] + rHp[5] * rWa[4] + rHp[8] * rWa[7]
			val flexLumbDeg = atan2(-hpWa21, hpWa11) * RAD_TO_DEG
			val thWaDeg = atan2(rWa[5], rWa[4]) * RAD_TO_DEG
			val gWa = smoothstep((thWaDeg - 22.0) / 36.0)
			val rawWa = gWa * 0.05 * softplus((flexLumbDeg - 10.0) / 3.0) * 3.0
			val dWa = 5.0 * tanh(rawWa / 5.0) * DEG_TO_RAD
			val cWa = cos(dWa)
			val sWa = sin(dWa)

			val pNeckY = head.vy[i].toDouble() + lHead * rH[5] - lNeck * rH[4]
			val pChestY = pNeckY - lChTot * rCh[4]
			val pWaistY = pChestY - lWa * (rWa[4] * cWa + rWa[5] * sWa)
			val pHipY = pWaistY - lHip * rHp[4]
			val offHpY = 0.5 * wHip * rHp[3]
			val pHipLY = pHipY - offHpY
			val pHipRY = pHipY + offHpY
			outSoleLY[i] = (pHipLY - lThM * rLt[4] - lTi * rLs[4] - hAnk).toFloat()
			outSoleRY[i] = (pHipRY - lThM * rRt[4] - lTi * rRs[4] - hAnk).toFloat()
		}
		return true
	}

	private fun computeSlotRRight(r8: CalibV34BodyResult, slot: Int, out9: DoubleArray) {
		CalibV34ArmSolver.computeRRightInto(
			r8.psiBody0Rad,
			r8.phiRad[slot],
			r8.dyRad[slot],
			r8.dxRad[slot],
			r8.dzRad[slot],
			out9,
		)
	}

	private fun computeImuWorldMat3(
		sens: CalibV34PrecondSensor,
		r8: CalibV34BodyResult,
		slot: Int,
		rr: DoubleArray,
		tS: Double,
		t0S: Double,
		t9a: DoubleArray,
		t9b: DoubleArray,
		out9: DoubleArray,
	) {
		val i = (tS / DT_GRID + 0.5).toInt().coerceIn(0, sens.nGrid - 1)
		IkMath.quatToMat3(sens.qx[i].toDouble(), sens.qy[i].toDouble(), sens.qz[i].toDouble(), sens.qw[i].toDouble(), t9a, 0)
		// Rt = R_g @ R_stand.T
		IkMath.mat3MulTransB(t9a, 0, r8.rStand[slot], 0, t9b, 0)
		IkMath.mat3Mul(t9b, 0, rr, 0, t9a, 0)
		val ang = r8.phiRad[slot] - CalibV34ArmSolver.evalR8DriftAt(r8, slot, tS, t0S)
		val c = cos(ang)
		val s = sin(ang)
		for (col in 0 until 3) {
			val x = t9a[col]
			val y = t9a[3 + col]
			val z = t9a[6 + col]
			out9[col] = c * x + s * z
			out9[3 + col] = y
			out9[6 + col] = -s * x + c * z
		}
	}

	private fun waistWithoutTracker(
		rHp: DoubleArray,
		rCh: DoubleArray,
		out9: DoubleArray,
		w9: DoubleArray,
		w3: DoubleArray,
	) {
		IkMath.slerpMat3(rHp, 0, rCh, 0, 0.68, out9, 0, w9, w3)
		val pitch = asin(rCh[5].coerceIn(-1.0, 1.0)) * RAD_TO_DEG
		val gain = smoothstep((pitch - 22.0) / 36.0)
		val zDot = (out9[2] * rCh[1] + out9[5] * rCh[4] + out9[8] * rCh[7]).coerceIn(-1.0, 1.0)
		val ang = gain * asin(zDot)
		val ca = cos(ang)
		val sa = sin(ang)
		for (row in 0 until 3) {
			val o = row * 3
			val y = out9[o + 1]
			val z = out9[o + 2]
			out9[o + 1] = ca * y + sa * z
			out9[o + 2] = ca * z - sa * y
		}
	}

	private fun fitVerticalWarpParams(
		pNkHY: FloatArray,
		vHY: FloatArray,
		rcY0: FloatArray,
		rcY1: FloatArray,
		rcY2: FloatArray,
		aCY: FloatArray,
		okC: BooleanArray,
	): DoubleArray? {
		val n = pNkHY.size
		val h2 = round(0.5 * VWARP_SHORT_T_S / DT_GRID).toInt()
		val i2 = FloatArray(n)
		val val2 = BooleanArray(n)
		triDoubleIntegralY(aCY, okC, h2, DT_GRID, i2, val2)
		val idxBuf = IntArray(n)
		var mfCnt = 0
		for (i in h2 until (n - h2)) {
			if (!val2[i]) continue
			val p0 = pNkHY[i].toDouble()
			val pm = pNkHY[i - h2].toDouble()
			val pp = pNkHY[i + h2].toDouble()
			val v0 = vHY[i].toDouble()
			val vm = vHY[i - h2].toDouble()
			val vp = vHY[i + h2].toDouble()
			if (!p0.isFinite() ||
				!pm.isFinite() ||
				!pp.isFinite() ||
				!v0.isFinite() ||
				!vm.isFinite() ||
				!vp.isFinite()
			) {
				continue
			}
			val c0 = rcY0[i].toDouble() - 0.5 * (rcY0[i - h2].toDouble() + rcY0[i + h2].toDouble())
			val c1 = rcY1[i].toDouble() - 0.5 * (rcY1[i - h2].toDouble() + rcY1[i + h2].toDouble())
			val c2 = rcY2[i].toDouble() - 0.5 * (rcY2[i - h2].toDouble() + rcY2[i + h2].toDouble())
			if (c0.isFinite() && c1.isFinite() && c2.isFinite()) idxBuf[mfCnt++] = i
		}
		if (mfCnt < 100) return null

		val th = DoubleArray(5)
		val aMat = DoubleArray(25)
		val bRhs = DoubleArray(5)
		val rowX = DoubleArray(5)
		val wArr = DoubleArray(mfCnt) { 1.0 }
		val ridge = doubleArrayOf(1e-3, 1e-3, 1e-3, 1e-2, 1e-6)

		for (iter in 0 until 15) {
			for (k in 0 until 25) aMat[k] = 0.0
			for (k in 0 until 5) {
				aMat[k * 5 + k] = ridge[k]
				bRhs[k] = 0.0
			}
			for (m in 0 until mfCnt) {
				val i = idxBuf[m]
				rowX[0] = rcY0[i].toDouble() - 0.5 * (rcY0[i - h2].toDouble() + rcY0[i + h2].toDouble())
				rowX[1] = rcY1[i].toDouble() - 0.5 * (rcY1[i - h2].toDouble() + rcY1[i + h2].toDouble())
				rowX[2] = rcY2[i].toDouble() - 0.5 * (rcY2[i - h2].toDouble() + rcY2[i + h2].toDouble())
				rowX[3] = -(vHY[i].toDouble() - 0.5 * (vHY[i - h2].toDouble() + vHY[i + h2].toDouble()))
				rowX[4] = 1.0
				val yv = (pNkHY[i].toDouble() - 0.5 * (pNkHY[i - h2].toDouble() + pNkHY[i + h2].toDouble())) + i2[i].toDouble()
				val wi = wArr[m]
				for (r in 0 until 5) {
					val wr = wi * rowX[r]
					bRhs[r] += wr * yv
					val ro = r * 5
					for (c in 0 until 5) aMat[ro + c] += wr * rowX[c]
				}
			}
			if (!solve5x5Linear(aMat, bRhs, th)) return null
			th[3] = th[3].coerceIn(-VWARP_TAU_BOUND_S, VWARP_TAU_BOUND_S)
			for (m in 0 until mfCnt) {
				val i = idxBuf[m]
				val x0 = rcY0[i].toDouble() - 0.5 * (rcY0[i - h2].toDouble() + rcY0[i + h2].toDouble())
				val x1 = rcY1[i].toDouble() - 0.5 * (rcY1[i - h2].toDouble() + rcY1[i + h2].toDouble())
				val x2 = rcY2[i].toDouble() - 0.5 * (rcY2[i - h2].toDouble() + rcY2[i + h2].toDouble())
				val x3 = -(vHY[i].toDouble() - 0.5 * (vHY[i - h2].toDouble() + vHY[i + h2].toDouble()))
				val yv = (pNkHY[i].toDouble() - 0.5 * (pNkHY[i - h2].toDouble() + pNkHY[i + h2].toDouble())) + i2[i].toDouble()
				val res = yv - (x0 * th[0] + x1 * th[1] + x2 * th[2] + x3 * th[3] + th[4])
				val rr = res / 0.012
				wArr[m] = 1.0 / (1.0 + rr * rr)
			}
		}
		val uNorm = sqrt(th[0] * th[0] + th[1] * th[1] + th[2] * th[2])
		if (uNorm > 0.35) {
			val sc = 0.35 / uNorm
			th[0] *= sc
			th[1] *= sc
			th[2] *= sc
		}
		return th
	}

	private fun triDoubleIntegralY(
		a: FloatArray,
		ok: BooleanArray,
		halfN: Int,
		dt: Double,
		out: FloatArray,
		outValid: BooleanArray,
	) {
		val n = a.size
		val wLen = 2 * halfN + 1
		for (i in 0 until n) {
			out[i] = Float.NaN
			outValid[i] = false
		}
		if (n < wLen || halfN < 1) return

		val okCnt = IntArray(n + 1)
		for (i in 0 until n) {
			val isOk = ok[i] && a[i].isFinite()
			okCnt[i + 1] = okCnt[i] + (if (isOk) 1 else 0)
		}
		val scale = 0.5 * dt * dt
		var haveState = false
		var tri = 0.0
		var winL = 0.0
		var winR = 0.0
		var stepsSinceReset = 0

		for (i in halfN until (n - halfN)) {
			val full = (okCnt[i + halfN + 1] - okCnt[i - halfN]) == wLen
			if (!full) {
				haveState = false
				continue
			}
			if (!haveState || stepsSinceReset >= 1000) {
				tri = 0.0
				winL = 0.0
				winR = 0.0
				for (m in -halfN..halfN) {
					val v = a[i + m].toDouble()
					tri += (halfN - abs(m)) * v
					if (m < 0) {
						winL += v
					} else if (m > 0) {
						winR += v
					}
				}
				haveState = true
				stepsSinceReset = 0
			} else {
				val vPrev = a[i - 1].toDouble()
				val vOutL = a[i - 1 - halfN].toDouble()
				val vInR = a[i + halfN].toDouble()
				// Advance from i-1 to i using exact triangular difference:
				// a[i-1-halfN] stays 0; a[i-halfN..i-1] drops by 1; a[i..i+halfN-1] rises by 1.
				tri += winR - (winL - vOutL + vPrev)
				winL += vPrev - vOutL
				winR += vInR - a[i].toDouble()
				stepsSinceReset++
			}
			outValid[i] = true
			out[i] = (tri * scale).toFloat()
		}
	}

	private fun scanWarpScale(
		n: Int,
		regimes: CalibV34RegimesResult,
		okC: BooleanArray,
		okSh: BooleanArray,
		aCY: FloatArray,
		pNkHSh: FloatArray,
		rcY0: FloatArray,
		rcY1: FloatArray,
		rcY2: FloatArray,
		uC0: Double,
		uC1: Double,
		uC2: Double,
		pSoleLSh: FloatArray,
		pSoleRSh: FloatArray,
		tS: Double,
		minCm: Double,
		tag: String,
		outWarps: MutableList<CalibV34SlipEvent>,
	) {
		val h = round(0.5 * tS / DT_GRID).toInt()
		if (n < 2 * h + 10) return
		val ic = FloatArray(n)
		val valC = BooleanArray(n)
		triDoubleIntegralY(aCY, okC, h, DT_GRID, ic, valC)

		val echRaw = DoubleArray(n) { Double.NaN }
		val mvBuf = DoubleArray(n)
		var nMv = 0
		for (i in h until (n - h)) {
			if (!valC[i] || !okSh[i] || !okSh[i - h] || !okSh[i + h]) continue
			val p0 = pNkHSh[i].toDouble()
			val pm = pNkHSh[i - h].toDouble()
			val pp = pNkHSh[i + h].toDouble()
			val rc0 = rcY0[i].toDouble() * uC0 + rcY1[i].toDouble() * uC1 + rcY2[i].toDouble() * uC2
			val rcm = rcY0[i - h].toDouble() * uC0 + rcY1[i - h].toDouble() * uC1 + rcY2[i - h].toDouble() * uC2
			val rcp = rcY0[i + h].toDouble() * uC0 + rcY1[i + h].toDouble() * uC1 + rcY2[i + h].toDouble() * uC2
			val er = (p0 - 0.5 * (pm + pp)) - (rc0 - 0.5 * (rcm + rcp)) + ic[i].toDouble()
			if (er.isFinite()) {
				echRaw[i] = er
				mvBuf[nMv++] = er
			}
		}
		if (nMv < 50) return
		IkMath.sortInPlace(mvBuf, nMv)
		val medE = computeMedianSorted(mvBuf, nMv)
		for (j in 0 until nMv) mvBuf[j] = abs(mvBuf[j] - medE) * 100.0
		IkMath.sortInPlace(mvBuf, nMv)
		val madEch = max(1.4826 * computeMedianSorted(mvBuf, nMv), 0.25)

		val esole = DoubleArray(n) { Double.NaN }
		val esBuf = DoubleArray(n)
		var nEs = 0
		for (i in h until (n - h)) {
			if (!okSh[i] || !okSh[i - h] || !okSh[i + h]) continue
			val okL = regimes.plantedLW[i] > 0.5f &&
				regimes.nonSeatedW[i] > 0.5f &&
				regimes.plantedLW[i - h] > 0.5f &&
				regimes.nonSeatedW[i - h] > 0.5f &&
				regimes.plantedLW[i + h] > 0.5f &&
				regimes.nonSeatedW[i + h] > 0.5f &&
				pSoleLSh[i].isFinite() &&
				pSoleLSh[i - h].isFinite() &&
				pSoleLSh[i + h].isFinite()
			val okR = regimes.plantedRW[i] > 0.5f &&
				regimes.nonSeatedW[i] > 0.5f &&
				regimes.plantedRW[i - h] > 0.5f &&
				regimes.nonSeatedW[i - h] > 0.5f &&
				regimes.plantedRW[i + h] > 0.5f &&
				regimes.nonSeatedW[i + h] > 0.5f &&
				pSoleRSh[i].isFinite() &&
				pSoleRSh[i - h].isFinite() &&
				pSoleRSh[i + h].isFinite()
			if (!okL && !okR) continue
			val dL = if (okL) (pSoleLSh[i] - 0.5 * (pSoleLSh[i - h] + pSoleLSh[i + h])) * 100.0 else Double.NaN
			val dR = if (okR) (pSoleRSh[i] - 0.5 * (pSoleRSh[i - h] + pSoleRSh[i + h])) * 100.0 else Double.NaN
			val ev = if (okL && okR) {
				0.5 * (dL + dR)
			} else if (okL) {
				dL
			} else {
				dR
			}
			if (ev.isFinite()) {
				esole[i] = ev
				esBuf[nEs++] = abs(ev)
			}
		}
		if (nEs < 20) return
		IkMath.sortInPlace(esBuf, nEs)
		val madSole = max(1.4826 * computeMedianSorted(esBuf, nEs), 0.25)

		val cc = DoubleArray(n)
		val trig = BooleanArray(n)
		var anyTrig = false
		for (i in h until (n - h)) {
			val er = echRaw[i]
			val es = esole[i]
			if (!er.isFinite() || !es.isFinite()) continue
			val ecCm = (er - medE) * 100.0
			if (ecCm * es <= 0.0) continue
			val mag = min(abs(ecCm), abs(es))
			val valCc = if (ecCm > 0.0) mag else -mag
			cc[i] = valCc
			if (mag >= minCm && (mag / madEch) >= VWARP_MIN_Z_ECH && (mag / madSole) >= VWARP_MIN_Z_SOLE) {
				trig[i] = true
				anyTrig = true
			}
		}
		if (!anyTrig) return

		val gapN = max(1, round(1.0 / DT_GRID).toInt())
		val tEnd = (n - 1) * DT_GRID
		var i = 0
		while (i < n) {
			if (!trig[i]) {
				i++
				continue
			}
			val gStart = i
			var gEnd = i
			var pkI = i
			var pkAbs = abs(cc[i])
			var lastTrig = i
			var j = i + 1
			while (j < n && (j - lastTrig) <= gapN) {
				if (trig[j]) {
					lastTrig = j
					gEnd = j
					val aj = abs(cc[j])
					if (aj > pkAbs) {
						pkAbs = aj
						pkI = j
					}
				}
				j++
			}
			val pkVal = cc[pkI]
			val halfThr = max(1.5, 0.5 * abs(pkVal))
			var i0W = gStart
			while (i0W > 0 && abs(cc[i0W - 1]) >= halfThr && cc[i0W - 1] * pkVal > 0.0) i0W--
			var i1W = gEnd
			while (i1W < n - 1 && abs(cc[i1W + 1]) >= halfThr && cc[i1W + 1] * pkVal > 0.0) i1W++
			outWarps.add(
				CalibV34SlipEvent(
					kind = "vertical_hmd_warp_$tag",
					imuSlot = -1,
					splitTimeS = max(0.0, i0W * DT_GRID - VWARP_PAD_S),
					stepDeg = pkVal,
					snrOrGlr = abs(pkVal) / madEch,
					maskSide = "window",
					maskKeys = VWARP_MASK_KEYS,
					endTimeS = min(tEnd, i1W * DT_GRID + VWARP_PAD_S),
				),
			)
			i = gEnd + 1
		}
	}

	private fun detectWarpSoleStep(
		n: Int,
		regimes: CalibV34RegimesResult,
		okSh: BooleanArray,
		pSoleLSh: FloatArray,
		pSoleRSh: FloatArray,
		outWarps: MutableList<CalibV34SlipEvent>,
	) {
		val blkN = max(10, round(0.50 / DT_GRID).toInt())
		val nb = n / blkN
		val bt0 = DoubleArray(nb)
		val bt1 = DoubleArray(nb)
		val aL = DoubleArray(nb)
		val aR = DoubleArray(nb)
		val mBufL = DoubleArray(blkN)
		val mBufR = DoubleArray(blkN)
		var wCnt = 0
		val minFrames = blkN / 2
		for (bi in 0 until nb) {
			val base = bi * blkN
			var cnt = 0
			for (off in 0 until blkN) {
				val fi = base + off
				val df = regimes.dropFrac[fi].toDouble()
				if (okSh[fi] &&
					df.isFinite() &&
					abs(df) < 0.08 &&
					regimes.nonSeatedW[fi] > 0.70f &&
					regimes.plantedLW[fi] > 0.50f &&
					regimes.plantedRW[fi] > 0.50f &&
					pSoleLSh[fi].isFinite() &&
					pSoleRSh[fi].isFinite()
				) {
					mBufL[cnt] = pSoleLSh[fi].toDouble()
					mBufR[cnt] = pSoleRSh[fi].toDouble()
					cnt++
				}
			}
			if (cnt >= minFrames) {
				IkMath.sortInPlace(mBufL, cnt)
				IkMath.sortInPlace(mBufR, cnt)
				bt0[wCnt] = base * DT_GRID
				bt1[wCnt] = min(n - 1, base + blkN - 1) * DT_GRID
				aL[wCnt] = computeMedianSorted(mBufL, cnt) * 100.0
				aR[wCnt] = computeMedianSorted(mBufR, cnt) * 100.0
				wCnt++
			}
		}
		val minSide = 3
		if (wCnt < 2 * minSide + 2) return

		val s1 = DoubleArray(wCnt)
		val s2 = DoubleArray(wCnt)
		var bestStep = 0.0
		var bestK = -1
		var bestWmed = 99.0
		var bestSnr = 0.0
		var bestSigned = 0.0
		for (k in minSide..(wCnt - minSide)) {
			val m1L = medianSlice(aL, 0, k, s1)
			val m2L = medianSlice(aL, k, wCnt, s2)
			val m1R = medianSlice(aR, 0, k, s1)
			val m2R = medianSlice(aR, k, wCnt, s2)
			val dL = m2L - m1L
			val dR = m2R - m1R
			if (dL * dR <= 0.0) continue
			val step = min(abs(dL), abs(dR))
			if (step > bestStep) {
				val sp1L = madSlice(aL, 0, k, m1L, s1)
				val sp2L = madSlice(aL, k, wCnt, m2L, s2)
				val sp1R = madSlice(aR, 0, k, m1R, s1)
				val sp2R = madSlice(aR, k, wCnt, m2R, s2)
				val sp = max(max(sp1L, sp2L), max(sp1R, sp2R)) * 1.4826
				bestStep = step
				bestK = k
				bestWmed = sp
				bestSnr = step / max(sp, 0.5)
				bestSigned = if (dL >= 0.0) step else -step
			}
		}
		if (bestK <= 0 ||
			bestStep < VWARP_STEP_MIN_CM ||
			bestWmed > VWARP_STEP_MAX_WMED_CM ||
			bestSnr < VWARP_STEP_MIN_SNR
		) {
			return
		}
		val t0Stand = regimes.standAnchorIdx * DT_GRID
		val tMid = 0.5 * (bt1[bestK - 1] + bt0[bestK])
		val m1Avg = 0.5 * (medianSlice(aL, 0, bestK, s1) + medianSlice(aR, 0, bestK, s1))
		val m2Avg = 0.5 * (medianSlice(aL, bestK, wCnt, s2) + medianSlice(aR, bestK, wCnt, s2))
		val band = max(1.5, 0.15 * bestStep)
		var kLo = bestK - 1
		while (kLo > 0 && abs(0.5 * (aL[kLo] + aR[kLo]) - m1Avg) > band) kLo--
		var kHi = bestK
		while (kHi < wCnt - 1 && abs(0.5 * (aL[kHi] + aR[kHi]) - m2Avg) > band) kHi++
		val tEnd = (n - 1) * DT_GRID
		val tS0: Double
		val tS1: Double
		if (t0Stand >= tMid) {
			tS0 = 0.0
			tS1 = min(tEnd, bt0[kHi] + VWARP_PAD_S)
		} else {
			tS0 = max(0.0, bt1[kLo] - VWARP_PAD_S)
			tS1 = tEnd
		}
		outWarps.add(
			CalibV34SlipEvent(
				kind = "vertical_hmd_warp_step",
				imuSlot = -1,
				splitTimeS = tS0,
				stepDeg = bestSigned,
				snrOrGlr = bestSnr,
				maskSide = "window",
				maskKeys = VWARP_MASK_KEYS,
				endTimeS = tS1,
			),
		)
	}

	private fun applySharedHipMotion(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		bodyBand: CalibV34BandCopy,
		r8: CalibV34BodyResult,
		scores: List<ChannelScore>,
		decision: BoutDecision,
		activeSlips: List<CalibV34SlipEvent>,
		gpcbBursts: List<CalibV34SlipEvent>,
		magSteps: List<MagStepResult>,
		gridBouts: IntArray,
		maskMap: MutableMap<String, BooleanArray>,
	) {
		val nGrid = precond.nGrid
		val nBouts = decision.headPromoted.size
		val pos = HashMap<String, Int>(scores.size)
		for (i in scores.indices) pos[scores[i].channel] = i
		val iL = pos["SVF_HIP_L_TH"] ?: return
		val iR = pos["SVF_HIP_R_TH"] ?: return

		var anyCand = false
		for (b in 0 until nBouts) {
			if (decision.rejected[iL][b] || decision.rejected[iR][b]) {
				anyCand = true
				break
			}
		}
		if (!anyCand) return

		val blocked = BooleanArray(nGrid)
		if (isBlockedByEvents(activeSlips, nGrid, blocked)) return
		if (isBlockedByEvents(gpcbBursts, nGrid, blocked)) return
		for (ms in magSteps) {
			if (!isHipRelevantKey(ms.maskKey)) continue
			if (ms.event.maskSide != "window") return
			for (i in 0 until nGrid) {
				val t = i * DT_GRID
				if (t >= ms.tStartS && t <= ms.tEndS) blocked[i] = true
			}
		}

		val hipB = bodyBand.sensors[imuToSensor(IMU_HIP)] ?: return
		val torsoName = if (pos.containsKey("SVF_WAIST_HIP")) "SVF_WAIST_HIP" else "SVF_CHEST_HIP"
		val iTorso = pos[torsoName] ?: return
		val scL = scores[iL]
		val scR = scores[iR]
		val scT = scores[iTorso]

		for (b in 0 until nBouts) {
			if (!decision.rejected[iL][b] && !decision.rejected[iR][b]) continue
			if (isBoutBlocked(gridBouts, blocked, b)) continue
			if (!hipAccelHigherInBout(hipB, gridBouts, b)) continue
			if (max(scL.rms[b], scR.rms[b]) > SHARED_HIP_MAX_RMS) continue
			if (isNeighborSuspect(scT, decision.rejected[iTorso][b], b, true)) continue
			if (!scT.hasData[b]) continue
			val paired = decision.rejected[iL][b] && decision.rejected[iR][b]

			for (side in 0 until 2) {
				val iSide = if (side == 0) iL else iR
				val chName = if (side == 0) "SVF_HIP_L_TH" else "SVF_HIP_R_TH"
				val kneeName = if (side == 0) "SVF_L_TH_L_SH" else "SVF_R_TH_R_SH"
				val iKnee = pos[kneeName] ?: continue
				if (!decision.rejected[iSide][b]) continue
				if (decision.rejected[iKnee][b] || !scores[iKnee].hasData[b]) continue
				if (paired) {
					val scS = scores[iSide]
					val ratio = scS.rms[b] / max(scS.medRms, 0.15)
					if (ratio > SHARED_HIP_MAX_RATIO || isNeighborSuspect(scores[iKnee], false, b, false)) {
						continue
					}
				}
				val support = hipSocketAgrees(precond, regimes, bodyBand, r8, gridBouts, b, side, torsoName, paired)
				if (support == null) continue
				decision.rejected[iSide][b] = false
				for (i in 0 until nGrid) {
					if (gridBouts[i] == b && !support[i]) {
						getOrCreateMask(maskMap, nGrid, chName)[i] = false
					}
				}
			}
		}

		var w = 0
		for (r in 0 until decision.rejectedEntries.size) {
			val entry = decision.rejectedEntries[r]
			val idx = pos[entry.channel]
			if (idx == null || decision.rejected[idx][entry.boutIdx]) {
				decision.rejectedEntries[w++] = entry
			}
		}
		while (decision.rejectedEntries.size > w) decision.rejectedEntries.removeAt(decision.rejectedEntries.size - 1)
		var anyR8 = maskMap.isNotEmpty() || anyTrueIn(decision.headPromoted)
		if (!anyR8) {
			for (i in scores.indices) {
				if (scores[i].flags.isArm) continue
				if (anyTrueIn(decision.rejected[i])) {
					anyR8 = true
					break
				}
			}
		}
		decision.r8Rejected = anyR8
	}

	private fun isBlockedByEvents(
		events: List<CalibV34SlipEvent>,
		nGrid: Int,
		outBlocked: BooleanArray,
	): Boolean {
		for (ev in events) {
			var relevant = false
			for (k in ev.maskKeys) {
				if (isHipRelevantKey(k)) {
					relevant = true
					break
				}
			}
			if (!relevant) continue
			if (ev.maskSide != "window" || !ev.endTimeS.isFinite()) return true
			for (i in 0 until nGrid) {
				val t = i * DT_GRID
				if (t >= ev.splitTimeS && t <= ev.endTimeS) outBlocked[i] = true
			}
		}
		return false
	}

	private fun isHipRelevantKey(key: String): Boolean = key == "SVF_HIP_L_TH" ||
		key == "SVF_HIP_R_TH" ||
		key == "SVF_CHEST_HIP" ||
		key == "SVF_WAIST_HIP" ||
		key == "SVF_L_TH_L_SH" ||
		key == "SVF_R_TH_R_SH"

	private fun isBoutBlocked(gridBouts: IntArray, blocked: BooleanArray, b: Int): Boolean {
		for (i in gridBouts.indices) {
			if (gridBouts[i] == b && blocked[i]) return true
		}
		return false
	}

	private fun hipAccelHigherInBout(hipB: CalibV34BandSensor, gridBouts: IntArray, b: Int): Boolean {
		var inSum = 0.0
		var inCnt = 0
		var outSum = 0.0
		var outCnt = 0
		for (i in 0 until hipB.nGrid) {
			if (!hasFlag(hipB.flags, i, FLAG_DERIV_OBS)) continue
			val ax = hipB.ax[i].toDouble()
			val ay = hipB.ay[i].toDouble()
			val az = hipB.az[i].toDouble()
			val a2 = ax * ax + ay * ay + az * az
			if (!a2.isFinite()) continue
			if (gridBouts[i] == b) {
				inSum += a2
				inCnt++
			} else {
				outSum += a2
				outCnt++
			}
		}
		return inCnt > 0 && outCnt > 0 && (inSum / inCnt) > (outSum / outCnt)
	}

	private fun isNeighborSuspect(
		sc: ChannelScore,
		isRejected: Boolean,
		b: Int,
		isTorsoHip: Boolean,
	): Boolean {
		if (isRejected) return true
		if (!sc.hasData[b]) return false
		if (sc.zScore[b] >= SHARED_HIP_NEIGHBOR_Z_MAX) return true
		if (isTorsoHip) {
			val rn = sc.rms[b]
			val mn = sc.medRms
			if (rn >= SHARED_HIP_TORSO_RMS_MIN && (rn / max(mn, 0.08)) > SHARED_HIP_TORSO_RATIO_MAX) {
				return true
			}
		}
		return false
	}

	private fun hipSocketAgrees(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		bodyBand: CalibV34BandCopy,
		r8: CalibV34BodyResult,
		gridBouts: IntArray,
		b: Int,
		side: Int,
		torsoName: String,
		paired: Boolean,
	): BooleanArray? {
		val nGrid = precond.nGrid
		val thSlot = if (side == 0) IMU_L_TH else IMU_R_TH
		val name = if (side == 0) "SVF_HIP_L_TH" else "SVF_HIP_R_TH"
		val oppName = if (side == 0) "SVF_HIP_R_TH" else "SVF_HIP_L_TH"
		val kneeName = if (side == 0) "SVF_L_TH_L_SH" else "SVF_R_TH_R_SH"
		val edge = r8.channelResiduals[name] ?: return null
		val opp = r8.channelResiduals[oppName] ?: return null
		val tor = r8.channelResiduals[torsoName] ?: return null
		val kne = r8.channelResiduals[kneeName] ?: return null
		val hipB = bodyBand.sensors[imuToSensor(IMU_HIP)] ?: return null
		val nSamp = edge.nSamples
		if (opp.nSamples != nSamp || tor.nSamples != nSamp || kne.nSamples != nSamp) return null

		var nInBout = 0
		for (i in 0 until nGrid) if (gridBouts[i] == b) nInBout++
		val common = BooleanArray(nGrid)
		val targetRow = BooleanArray(nSamp)
		for (k in 0 until nSamp) {
			val g = edge.timeIdx[k]
			if (g !in 0 until nGrid || gridBouts[g] != b) continue
			val we = edge.weight[k].toDouble()
			if (!we.isFinite() || we <= 1e-12) continue
			targetRow[k] = true
			val wo = opp.weight[k].toDouble()
			val wt = tor.weight[k].toDouble()
			val wk = kne.weight[k].toDouble()
			if (wo.isFinite() && wo > 1e-12 && wt.isFinite() && wt > 1e-12 && wk.isFinite() && wk > 1e-12) {
				common[g] = true
			}
		}
		// Drop contiguous islands shorter than MAG_BLOCK_S
		var i = 0
		while (i < nGrid) {
			if (!common[i]) {
				i++
				continue
			}
			val lo = i
			while (i < nGrid && common[i]) i++
			val dur = (i - lo) * DT_GRID
			if (dur < MAG_BLOCK_S - 1e-12) {
				for (j in lo until i) common[j] = false
			}
		}
		var nRows = 0
		for (k in 0 until nSamp) {
			val g = edge.timeIdx[k]
			if (g in 0 until nGrid && common[g]) nRows++
		}
		if (2 * nRows <= nInBout || nRows == 0) return null

		var err = 0.0
		var errTarget = 0.0
		var oppEnergy = 0.0
		var enEnergy = 0.0
		var oppNEnergy = 0.0
		val bypGram = DoubleArray(9)
		val eGram = DoubleArray(9)
		for (k in 0 until nSamp) {
			if (targetRow[k]) {
				val ex = edge.res[k * 3].toDouble() * SVF_SIGMA_MPS2
				val ey = edge.res[k * 3 + 1].toDouble() * SVF_SIGMA_MPS2
				val ez = edge.res[k * 3 + 2].toDouble() * SVF_SIGMA_MPS2
				if (!ex.isFinite() || !ey.isFinite() || !ez.isFinite()) return null
				errTarget += ex * ex + ey * ey + ez * ez
			}
			val g = edge.timeIdx[k]
			if (g !in 0 until nGrid || !common[g]) continue
			val ex = edge.res[k * 3].toDouble() * SVF_SIGMA_MPS2
			val ey = edge.res[k * 3 + 1].toDouble() * SVF_SIGMA_MPS2
			val ez = edge.res[k * 3 + 2].toDouble() * SVF_SIGMA_MPS2
			val ox = opp.res[k * 3].toDouble() * SVF_SIGMA_MPS2
			val oy = opp.res[k * 3 + 1].toDouble() * SVF_SIGMA_MPS2
			val oz = opp.res[k * 3 + 2].toDouble() * SVF_SIGMA_MPS2
			val nx = tor.res[k * 3].toDouble() * SVF_SIGMA_MPS2
			val ny = tor.res[k * 3 + 1].toDouble() * SVF_SIGMA_MPS2
			val nz = tor.res[k * 3 + 2].toDouble() * SVF_SIGMA_MPS2
			val kx = kne.res[k * 3].toDouble() * SVF_SIGMA_MPS2
			val ky = kne.res[k * 3 + 1].toDouble() * SVF_SIGMA_MPS2
			val kz = kne.res[k * 3 + 2].toDouble() * SVF_SIGMA_MPS2
			if (!ox.isFinite() ||
				!oy.isFinite() ||
				!oz.isFinite() ||
				!nx.isFinite() ||
				!ny.isFinite() ||
				!nz.isFinite() ||
				!kx.isFinite() ||
				!ky.isFinite() ||
				!kz.isFinite()
			) {
				return null
			}
			err += ex * ex + ey * ey + ez * ez
			oppEnergy += ox * ox + oy * oy + oz * oz
			val enx = ex + nx
			val eny = ey + ny
			val enz = ez + nz
			enEnergy += enx * enx + eny * eny + enz * enz
			val onx = ox + nx
			val ony = oy + ny
			val onz = oz + nz
			oppNEnergy += onx * onx + ony * ony + onz * onz
			val bx = ex + kx
			val by = ey + ky
			val bz = ez + kz
			bypGram[0] += bx * bx
			bypGram[1] += bx * by
			bypGram[2] += bx * bz
			bypGram[4] += by * by
			bypGram[5] += by * bz
			bypGram[8] += bz * bz
			eGram[0] += ex * ex
			eGram[1] += ex * ey
			eGram[2] += ex * ez
			eGram[4] += ey * ey
			eGram[5] += ey * ez
			eGram[8] += ez * ez
		}
		if (!(2.0 * err > errTarget)) return null
		if (!paired && (err > enEnergy || oppEnergy > oppNEnergy)) return null

		val diffGram = DoubleArray(9)
		diffGram[0] = bypGram[0] - eGram[0]
		diffGram[1] = bypGram[1] - eGram[1]
		diffGram[2] = bypGram[2] - eGram[2]
		diffGram[3] = diffGram[1]
		diffGram[4] = bypGram[4] - eGram[4]
		diffGram[5] = bypGram[5] - eGram[5]
		diffGram[6] = diffGram[2]
		diffGram[7] = diffGram[5]
		diffGram[8] = bypGram[8] - eGram[8]
		if (minEigSym3x3(diffGram) <= 0.0) return null

		// Verify varying signal energy of hip socket p and thigh socket c = p - e
		val rr = DoubleArray(9)
		computeSlotRRight(r8, IMU_HIP, rr)
		val uB = DoubleArray(3)
		resolveEdgeLeverArmB(r8, IMU_HIP, thSlot, IMU_HIP, uB)
		val uRt = DoubleArray(3)
		IkMath.mat3MulVec(rr, 0, uB[0], uB[1], uB[2], uRt, 0)
		val vPcb = DoubleArray(3)
		IkMath.mat3MulTransVec(r8.rStand[IMU_HIP], 0, uRt[0], uRt[1], uRt[2], vPcb, 0)
		val kArr = hipB.k
		val phi = r8.phiRad[IMU_HIP]
		val t0S = precond.tGridS(regimes.standAnchorIdx)
		val pxArr = DoubleArray(nRows)
		val pyArr = DoubleArray(nRows)
		val pzArr = DoubleArray(nRows)
		val cxArr = DoubleArray(nRows)
		val cyArr = DoubleArray(nRows)
		val czArr = DoubleArray(nRows)
		var ri = 0
		var pMx = 0.0
		var pMy = 0.0
		var pMz = 0.0
		var cMx = 0.0
		var cMy = 0.0
		var cMz = 0.0
		for (k in 0 until nSamp) {
			val g = edge.timeIdx[k]
			if (g !in 0 until nGrid || !common[g]) continue
			var aRtX = hipB.ax[g].toDouble()
			var aRtY = hipB.ay[g].toDouble()
			var aRtZ = hipB.az[g].toDouble()
			if (kArr != null && kArr.size >= 9) {
				aRtX += kArr[0][g] * vPcb[0] + kArr[1][g] * vPcb[1] + kArr[2][g] * vPcb[2]
				aRtY += kArr[3][g] * vPcb[0] + kArr[4][g] * vPcb[1] + kArr[5][g] * vPcb[2]
				aRtZ += kArr[6][g] * vPcb[0] + kArr[7][g] * vPcb[1] + kArr[8][g] * vPcb[2]
			}
			val tS = g * DT_GRID
			val ang = phi - CalibV34ArmSolver.evalR8DriftAt(r8, IMU_HIP, tS, t0S)
			val ca = cos(ang)
			val sa = sin(ang)
			val px = ca * aRtX + sa * aRtZ
			val py = aRtY
			val pz = -sa * aRtX + ca * aRtZ
			val cx = px - edge.res[k * 3].toDouble() * SVF_SIGMA_MPS2
			val cy = py - edge.res[k * 3 + 1].toDouble() * SVF_SIGMA_MPS2
			val cz = pz - edge.res[k * 3 + 2].toDouble() * SVF_SIGMA_MPS2
			pxArr[ri] = px
			pyArr[ri] = py
			pzArr[ri] = pz
			cxArr[ri] = cx
			cyArr[ri] = cy
			czArr[ri] = cz
			pMx += px
			pMy += py
			pMz += pz
			cMx += cx
			cMy += cy
			cMz += cz
			ri++
		}
		pMx /= nRows
		pMy /= nRows
		pMz /= nRows
		cMx /= nRows
		cMy /= nRows
		cMz /= nRows
		var pVar = 0.0
		var cVar = 0.0
		for (j in 0 until nRows) {
			val dpx = pxArr[j] - pMx
			val dpy = pyArr[j] - pMy
			val dpz = pzArr[j] - pMz
			pVar += dpx * dpx + dpy * dpy + dpz * dpz
			val dcx = cxArr[j] - cMx
			val dcy = cyArr[j] - cMy
			val dcz = czArr[j] - cMz
			cVar += dcx * dcx + dcy * dcy + dcz * dcz
		}
		return if ((2.0 * err < pVar) && (2.0 * err < cVar)) common else null
	}

	private fun minEigSym3x3(sym: DoubleArray): Double {
		val a = sym.copyOf()
		for (iter in 0 until 24) {
			var p = 0
			var q = 1
			var maxOff = abs(a[1])
			if (abs(a[2]) > maxOff) {
				maxOff = abs(a[2])
				p = 0
				q = 2
			}
			if (abs(a[5]) > maxOff) {
				maxOff = abs(a[5])
				p = 1
				q = 2
			}
			if (maxOff <= 1e-14) break
			val app = a[p * 3 + p]
			val aqq = a[q * 3 + q]
			val apq = a[p * 3 + q]
			val phi = 0.5 * atan2(2.0 * apq, aqq - app)
			val c = cos(phi)
			val s = sin(phi)
			for (r in 0 until 3) {
				if (r == p || r == q) continue
				val arp = a[r * 3 + p]
				val arq = a[r * 3 + q]
				a[r * 3 + p] = c * arp - s * arq
				a[p * 3 + r] = a[r * 3 + p]
				a[r * 3 + q] = s * arp + c * arq
				a[q * 3 + r] = a[r * 3 + q]
			}
			a[p * 3 + p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
			a[q * 3 + q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
			a[p * 3 + q] = 0.0
			a[q * 3 + p] = 0.0
		}
		return min(a[0], min(a[4], a[8]))
	}

	internal fun resolveEndOfCaptureSlips(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		activeSlips: List<CalibV34SlipEvent>,
		outStaleAtEnd: BooleanArray,
		outWarnings: MutableList<String>,
		tPostStartOverrides: DoubleArray? = null,
	): List<CalibV34SlipEvent> {
		val metas = ArrayList<GpcbSlipMeta>(activeSlips.size)
		for (i in activeSlips.indices) {
			val sl = activeSlips[i]
			val tp = if (tPostStartOverrides != null && i < tPostStartOverrides.size) {
				tPostStartOverrides[i]
			} else {
				sl.splitTimeS
			}
			metas.add(GpcbSlipMeta(sl, tp))
		}
		resolveEndOfCaptureSlips(precond, regimes, metas, outStaleAtEnd, outWarnings)
		val out = ArrayList<CalibV34SlipEvent>(metas.size)
		for (m in metas) out.add(m.event)
		return out
	}

	private fun resolveEndOfCaptureSlips(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		activeMetas: MutableList<GpcbSlipMeta>,
		outStaleAtEnd: BooleanArray,
		outWarnings: MutableList<String>,
	) {
		val n = precond.nGrid
		if (activeMetas.isEmpty() || n < 2) return
		val tEnd = precond.tGridS(n - 1)
		for (m in activeMetas) {
			val sl = m.event
			if (sl.maskSide != "post") continue
			if (sl.splitTimeS >= (tEnd - POST_SLIP_END_MARGIN_S)) continue
			val slot = sl.imuSlot
			if (slot !in 0 until NUM_IMU) continue
			val sens = precond.sensors[imuToSensor(slot)]
			val tPostStart = m.tPostStartS
			val anchorScoreTs = regimes.anchorScoreTs
			var cleanCnt = 0
			var dynCnt = 0
			var standCnt = 0
			for (i in 0 until n) {
				val t = i * DT_GRID
				if (t < tPostStart) continue
				val obs = sens == null || hasFlag(sens.flags, i, FLAG_OBSERVED)
				if (!obs) continue
				cleanCnt++
				val still = regimes.bodyStillW[i].toDouble()
				if (still.isFinite() && still < 0.70) dynCnt++
				val nonSeat = regimes.nonSeatedW[i].toDouble()
				val df = regimes.dropFrac[i].toDouble()
				if (still.isFinite() &&
					still >= 0.55 &&
					nonSeat.isFinite() &&
					nonSeat >= 0.80 &&
					df.isFinite() &&
					abs(df) <= 0.07 &&
					anchorScoreTs != null &&
					i < anchorScoreTs.size &&
					anchorScoreTs[i] > 0.20f
				) {
					standCnt++
				}
			}
			val postCleanS = cleanCnt * DT_GRID
			val postDynS = dynCnt * DT_GRID
			val postStandS = standCnt * DT_GRID
			val postHasStand = postStandS >= POST_SLIP_MIN_STAND_S
			if (postCleanS >= POST_SLIP_MIN_CLEAN_S && postDynS >= POST_SLIP_MIN_DYN_S && postHasStand) {
				m.event = sl.copy(splitTimeS = tPostStart, maskSide = "pre")
				outStaleAtEnd[slot] = false
			} else {
				outStaleAtEnd[slot] = true
				val name = IMU_NAMES[slot]
				val standStr = if (postHasStand) "True" else "False"
				val tStr = formatOneDecimal(sl.splitTimeS)
				val cleanStr = formatOneDecimal(postCleanS)
				val dynStr = formatOneDecimal(postDynS)
				outWarnings.add(
					"Tracker $name shifted at t=${tStr}s with insufficient post-slip " +
						"clean motion/stand (${cleanStr}s clean, ${dynStr}s dynamic, " +
						"stand=$standStr); pre-slip mount is stale at end of capture " +
						"and will not be certified.",
				)
			}
		}
	}

	private fun computeLegSlipBouts(
		nGrid: Int,
		nBouts: Int,
		gridBouts: IntArray,
		activeSlips: List<CalibV34SlipEvent>,
		gpcbBursts: List<CalibV34SlipEvent>,
	): BooleanArray {
		val legSlipBout = BooleanArray(nBouts)
		for (ev in activeSlips) {
			if (!isBodyImuSlot(ev.imuSlot)) continue
			markEventBouts(nGrid, gridBouts, ev, legSlipBout)
		}
		for (ev in gpcbBursts) {
			if (!isBodyImuSlot(ev.imuSlot)) continue
			markEventBouts(nGrid, gridBouts, ev, legSlipBout)
		}
		return legSlipBout
	}

	private fun markEventBouts(
		nGrid: Int,
		gridBouts: IntArray,
		ev: CalibV34SlipEvent,
		outBout: BooleanArray,
	) {
		val isWin = ev.maskSide == "window"
		val isPost = ev.maskSide == "post"
		for (i in 0 until nGrid) {
			val t = i * DT_GRID
			val hit = if (isWin) {
				t >= ev.splitTimeS && t <= ev.endTimeS
			} else if (isPost) {
				t >= ev.splitTimeS
			} else {
				t < ev.splitTimeS
			}
			if (hit) outBout[gridBouts[i]] = true
		}
	}

	private fun applyR10Masks(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		r8: CalibV34BodyResult,
		allChannels: Map<String, CalibV34ChannelResidual>,
		scores: List<ChannelScore>,
		decision: BoutDecision,
		boundariesS: DoubleArray,
		nBouts: Int,
		maxDrop: DoubleArray,
		gridBouts: IntArray,
		activeSlips: List<CalibV34SlipEvent>,
		gpcbBursts: List<CalibV34SlipEvent>,
		magSteps: List<MagStepResult>,
		verticalHmdWarps: List<CalibV34SlipEvent>,
		maskMap: MutableMap<String, BooleanArray>,
	): BooleanArray {
		val nGrid = precond.nGrid
		var r8Trig = decision.r8Rejected
		var r9Trig = decision.r9Rejected

		for (g in scores.indices) {
			val sc = scores[g]
			val rejG = decision.rejected[g]
			for (b in 0 until nBouts) {
				if (!rejG[b]) continue
				val targetKey = if (sc.channel == "R1_HEAD" &&
					decision.headPromoted[b] &&
					!decision.headCorrBilateral[b]
				) {
					"HEAD"
				} else {
					sc.flags.maskKey
				}
				maskBoutOnKey(maskMap, nGrid, targetKey, gridBouts, b)
			}
		}
		for (b in 0 until nBouts) {
			if (decision.headPromoted[b] && !decision.headCorrBilateral[b]) {
				maskBoutOnKey(maskMap, nGrid, "HEAD", gridBouts, b)
			}
		}
		if (anyTrueIn(decision.headCorrBilateral)) {
			val curHeadBad = invertMaskOrNull(maskMap["HEAD"])
			val badHc = refineHeadCorrMask(
				allChannels,
				scores,
				decision.headCorrBilateral,
				boundariesS,
				nGrid,
				gridBouts,
				maxDrop,
				curHeadBad,
			)
			maskBoolArrayOnKey(maskMap, nGrid, "HEAD", badHc)
			if (anyTrueIn(badHc)) {
				r8Trig = true
				r9Trig = true
			}
		}

		for (sl in activeSlips) {
			val bad = buildStepMask(nGrid, sl)
			val keys = if (sl.maskKeys.isNotEmpty()) sl.maskKeys else sensorMaskKeys(sl.imuSlot)
			for (mk in keys) maskBoolArrayOnKey(maskMap, nGrid, mk, bad)
			if (isBodyImuSlot(sl.imuSlot)) {
				maskBoolArrayOnKey(maskMap, nGrid, "REFERENCE_${IMU_NAMES[sl.imuSlot]}", bad)
			}
			r8Trig = true
		}

		for (br in gpcbBursts) {
			val bad = buildStepMask(nGrid, br)
			val keys = if (br.maskKeys.isNotEmpty()) br.maskKeys else sensorMaskKeys(br.imuSlot)
			for (mk in keys) maskBoolArrayOnKey(maskMap, nGrid, mk, bad)
			if (isBodyImuSlot(br.imuSlot)) {
				maskBoolArrayOnKey(maskMap, nGrid, "REFERENCE_${IMU_NAMES[br.imuSlot]}", bad)
			}
			val isTorso = br.imuSlot == IMU_HIP || br.imuSlot == IMU_WAIST || br.imuSlot == IMU_CHEST
			if (isTorso && br.maskSide == "window") {
				for (kinMk in TORSO_BURST_KIN_KEYS) {
					val curBad = invertMaskOrNull(maskMap[kinMk])
					val guarded = guardKinematicMaskBouts(bad, gridBouts, nBouts, maxDrop, curBad)
					maskBoolArrayOnKey(maskMap, nGrid, kinMk, guarded)
				}
			}
			r8Trig = true
		}

		for (ms in magSteps) {
			if (ms.event.maskSide == "window") {
				maskTimeWindowOnKey(maskMap, nGrid, ms.maskKey, ms.tStartS, ms.tEndS)
			} else {
				maskTimeCutOnKey(maskMap, nGrid, ms.maskKey, ms.event.splitTimeS, ms.event.maskSide == "post")
			}
			if (ms.isArm) r9Trig = true else r8Trig = true
		}

		for (vw in verticalHmdWarps) {
			val badVw = buildStepMask(nGrid, vw)
			val keys = if (vw.maskKeys.isNotEmpty()) vw.maskKeys else VWARP_MASK_KEYS
			for (mk in keys) {
				val curBad = invertMaskOrNull(maskMap[mk])
				val guarded = guardKinematicMaskBouts(badVw, gridBouts, nBouts, maxDrop, curBad)
				maskBoolArrayOnKey(maskMap, nGrid, mk, guarded)
			}
			if (anyTrueIn(badVw)) r8Trig = true
		}

		// Test the reference used by the solve. Slip survivor selection stays independent.
		val i0 = if (r8.rStandI0 >= 0) r8.rStandI0 else regimes.standAnchorIdx
		if (i0 in 0 until nGrid) {
			for (s in GPCB_BODY_SLOTS) {
				val refKey = "REFERENCE_${IMU_NAMES[s]}"
				if (maskMap.containsKey(refKey)) continue
				val badU = resolveUniversalRefBad(s, allChannels, maskMap, i0, nGrid)
				if (badU != null) maskBoolArrayOnKey(maskMap, nGrid, refKey, badU)
			}
		}

		return booleanArrayOf(r8Trig, r9Trig)
	}

	private fun buildStepMask(nGrid: Int, ev: CalibV34SlipEvent): BooleanArray {
		val bad = BooleanArray(nGrid)
		val isWin = ev.maskSide == "window"
		val isPost = ev.maskSide == "post"
		for (i in 0 until nGrid) {
			val t = i * DT_GRID
			bad[i] = if (isWin) {
				t >= ev.splitTimeS && t <= ev.endTimeS
			} else if (isPost) {
				t >= ev.splitTimeS
			} else {
				t < ev.splitTimeS
			}
		}
		return bad
	}

	private fun maskBoolArrayOnKey(
		maskMap: MutableMap<String, BooleanArray>,
		nGrid: Int,
		key: String,
		bad: BooleanArray,
	) {
		if (!anyTrueIn(bad)) return
		val m = getOrCreateMask(maskMap, nGrid, key)
		for (i in 0 until nGrid) if (bad[i]) m[i] = false
	}

	private fun invertMaskOrNull(keep: BooleanArray?): BooleanArray? {
		if (keep == null) return null
		val bad = BooleanArray(keep.size)
		for (i in keep.indices) bad[i] = !keep[i]
		return bad
	}

	private fun isBodyImuSlot(slot: Int): Boolean = slot in 0 until NUM_IMU &&
		(
			slot == IMU_HIP ||
				slot == IMU_WAIST ||
				slot == IMU_CHEST ||
				slot == IMU_L_TH ||
				slot == IMU_R_TH ||
				slot == IMU_L_SH ||
				slot == IMU_R_SH
			)

	private fun adjacentBodySlots(slot: Int): IntArray = when (slot) {
		IMU_L_TH -> intArrayOf(IMU_R_TH, IMU_HIP)
		IMU_R_TH -> intArrayOf(IMU_L_TH, IMU_HIP)
		IMU_L_SH -> intArrayOf(IMU_R_SH, IMU_L_TH)
		IMU_R_SH -> intArrayOf(IMU_L_SH, IMU_R_TH)
		IMU_CHEST -> intArrayOf(IMU_WAIST, IMU_HIP)
		IMU_WAIST -> intArrayOf(IMU_CHEST, IMU_HIP)
		IMU_HIP -> intArrayOf(IMU_WAIST, IMU_CHEST)
		else -> IntArray(0)
	}

	private fun solve5x5Linear(aIn: DoubleArray, bIn: DoubleArray, outX: DoubleArray): Boolean {
		val n = 5
		val a = aIn.copyOf()
		val b = bIn.copyOf()
		for (k in 0 until n) {
			var pivRow = k
			var pivMax = abs(a[k * n + k])
			for (r in (k + 1) until n) {
				val av = abs(a[r * n + k])
				if (av > pivMax) {
					pivMax = av
					pivRow = r
				}
			}
			if (pivMax <= 1e-18 || !pivMax.isFinite()) return false
			if (pivRow != k) {
				for (c in k until n) {
					val tmp = a[k * n + c]
					a[k * n + c] = a[pivRow * n + c]
					a[pivRow * n + c] = tmp
				}
				val tb = b[k]
				b[k] = b[pivRow]
				b[pivRow] = tb
			}
			val diag = a[k * n + k]
			for (r in (k + 1) until n) {
				val f = a[r * n + k] / diag
				a[r * n + k] = 0.0
				for (c in (k + 1) until n) a[r * n + c] -= f * a[k * n + c]
				b[r] -= f * b[k]
			}
		}
		for (r in (n - 1) downTo 0) {
			var sum = b[r]
			for (c in (r + 1) until n) sum -= a[r * n + c] * outX[c]
			val v = sum / a[r * n + r]
			if (!v.isFinite()) return false
			outX[r] = v
		}
		return true
	}

	private fun medianSlice(arr: DoubleArray, start: Int, end: Int, scratch: DoubleArray): Double {
		val cnt = end - start
		for (i in 0 until cnt) scratch[i] = arr[start + i]
		IkMath.sortInPlace(scratch, cnt)
		return computeMedianSorted(scratch, cnt)
	}

	private fun madSlice(arr: DoubleArray, start: Int, end: Int, med: Double, scratch: DoubleArray): Double {
		val cnt = end - start
		for (i in 0 until cnt) scratch[i] = abs(arr[start + i] - med)
		IkMath.sortInPlace(scratch, cnt)
		return computeMedianSorted(scratch, cnt)
	}

	private fun smoothstep(x: Double): Double {
		val t = x.coerceIn(0.0, 1.0)
		return t * t * (3.0 - 2.0 * t)
	}

	private fun softplus(x: Double): Double = if (x > 30.0) x else ln(1.0 + exp(x.coerceIn(-40.0, 30.0)))

	private fun anyTrueIn(arr: BooleanArray): Boolean {
		for (v in arr) if (v) return true
		return false
	}

	private fun countTrueIn(arr: BooleanArray): Int {
		var c = 0
		for (v in arr) if (v) c++
		return c
	}

	private fun formatOneDecimal(v: Double): String {
		val rounded = round(v * 10.0).toLong()
		val absR = abs(rounded)
		val sign = if (rounded < 0L) "-" else ""
		return "$sign${absR / 10L}.${absR % 10L}"
	}

	// -----------------------------------------------------------------------
	// 8. Pure scalar utilities (zero Ref$, zero G1 humongous allocations)
	// -----------------------------------------------------------------------

	internal fun vectorizedTwoSidedCusum(
		z: DoubleArray,
		n: Int,
		k: Double,
		h: Double,
		outResult: DoubleArray,
	) {
		if (n < 4) {
			outResult[0] = 0.0
			outResult[1] = 0.0
			outResult[2] = 0.0
			return
		}
		var cp = 0.0
		var cn = 0.0
		var minCp = 0.0
		var minCn = 0.0
		var argminCp = 0
		var argminCn = 0
		var maxP = Double.NEGATIVE_INFINITY
		var maxN = Double.NEGATIVE_INFINITY
		var cpIdx = 0
		var cnIdx = 0

		for (t in 0 until n) {
			cp += z[t] - k
			val sp = cp - minCp
			if (sp > maxP) {
				maxP = sp
				cpIdx = argminCp
			}
			if (cp < minCp) {
				minCp = cp
				argminCp = t + 1
			}

			cn += -z[t] - k
			val sn = cn - minCn
			if (sn > maxN) {
				maxN = sn
				cnIdx = argminCn
			}
			if (cn < minCn) {
				minCn = cn
				argminCn = t + 1
			}
		}

		if (maxP >= maxN) {
			outResult[0] = maxP
			if (maxP < h) {
				outResult[1] = 0.0
				outResult[2] = 0.0
			} else {
				outResult[1] = cpIdx.toDouble()
				outResult[2] = 1.0
			}
		} else {
			outResult[0] = maxN
			if (maxN < h) {
				outResult[1] = 0.0
				outResult[2] = 0.0
			} else {
				outResult[1] = cnIdx.toDouble()
				outResult[2] = -1.0
			}
		}
	}

	private fun robustMedMad(x: DoubleArray, count: Int, outMedMad: DoubleArray) {
		if (count <= 0) {
			outMedMad[0] = 0.0
			outMedMad[1] = 0.0
			return
		}
		val buf = DoubleArray(count)
		for (i in 0 until count) buf[i] = x[i]
		IkMath.sortInPlace(buf, count)
		val med = computeMedianSorted(buf, count)
		for (i in 0 until count) buf[i] = abs(x[i] - med)
		IkMath.sortInPlace(buf, count)
		val mad = 1.4826 * computeMedianSorted(buf, count)
		outMedMad[0] = med
		outMedMad[1] = mad
	}

	private fun linearPercentileSorted(sorted: DoubleArray, count: Int, pct0to100: Double): Double {
		if (count <= 0) return 0.0
		if (count == 1) return sorted[0]
		val pos = (pct0to100.coerceIn(0.0, 100.0) / 100.0) * (count - 1)
		val lo = pos.toInt().coerceIn(0, count - 1)
		val hi = min(lo + 1, count - 1)
		val frac = pos - lo
		return sorted[lo] * (1.0 - frac) + sorted[hi] * frac
	}

	private fun popStd(arr: DoubleArray, start: Int, end: Int, mean: Double): Double {
		val cnt = end - start
		if (cnt <= 0) return 0.0
		var s2 = 0.0
		for (i in start until end) {
			val d = arr[i] - mean
			s2 += d * d
		}
		return sqrt(s2 / cnt)
	}

	private fun sigmoid(x: Double): Double = 1.0 / (1.0 + exp(-x.coerceIn(-40.0, 40.0)))

	private fun cleanDropFrac(v: Float, lo: Double, hi: Double): Double {
		val d = v.toDouble()
		return if (d.isFinite()) d.coerceIn(lo, hi) else 0.0
	}

	private fun assignBout(tS: Double, boundariesS: DoubleArray): Int {
		var lo = 0
		var hi = boundariesS.size
		while (lo < hi) {
			val mid = (lo + hi) ushr 1
			if (boundariesS[mid] <= tS) lo = mid + 1 else hi = mid
		}
		return lo
	}

	private fun searchSortedLeft(arr: DoubleArray, value: Double): Int {
		var lo = 0
		var hi = arr.size
		while (lo < hi) {
			val mid = (lo + hi) ushr 1
			if (arr[mid] < value) lo = mid + 1 else hi = mid
		}
		return lo
	}

	private fun searchSortedLeftGrid(n: Int, tVal: Double): Int {
		var lo = 0
		var hi = n
		while (lo < hi) {
			val mid = (lo + hi) ushr 1
			if (mid * DT_GRID < tVal) lo = mid + 1 else hi = mid
		}
		return lo
	}

	private fun searchSortedRightGrid(n: Int, tVal: Double): Int {
		var lo = 0
		var hi = n
		while (lo < hi) {
			val mid = (lo + hi) ushr 1
			if (mid * DT_GRID <= tVal) lo = mid + 1 else hi = mid
		}
		return lo
	}

	private fun ensureSortedByTimeIdx(sel: IntArray, timeIdx: IntArray) {
		var sorted = true
		for (i in 1 until sel.size) {
			if (timeIdx[sel[i]] < timeIdx[sel[i - 1]]) {
				sorted = false
				break
			}
		}
		if (sorted) return
		// Shell sort on small/medium bout index array (zero object boxing)
		var gap = sel.size ushr 1
		while (gap > 0) {
			for (i in gap until sel.size) {
				val tmp = sel[i]
				val key = timeIdx[tmp]
				var j = i
				while (j >= gap && timeIdx[sel[j - gap]] > key) {
					sel[j] = sel[j - gap]
					j -= gap
				}
				sel[j] = tmp
			}
			gap = gap ushr 1
		}
	}

	private fun sensorMaskKeys(imuSlot: Int): Array<String> = when (imuSlot) {
		IMU_R_TH -> arrayOf("SVF_HIP_R_TH", "SVF_R_TH_R_SH", "LEG_R", "KNEE_R")
		IMU_L_TH -> arrayOf("SVF_HIP_L_TH", "SVF_L_TH_L_SH", "LEG_L", "KNEE_L")
		IMU_R_SH -> arrayOf("SVF_R_TH_R_SH", "LEG_R", "KNEE_R")
		IMU_L_SH -> arrayOf("SVF_L_TH_L_SH", "LEG_L", "KNEE_L")
		IMU_HIP -> arrayOf("SVF_CHEST_HIP", "SVF_WAIST_HIP", "SVF_HIP_L_TH", "SVF_HIP_R_TH")
		IMU_WAIST -> arrayOf("SVF_CHEST_WAIST", "SVF_WAIST_HIP")
		IMU_CHEST -> arrayOf("SVF_HEAD_CHEST", "SVF_CHEST_WAIST", "SVF_CHEST_HIP")
		else -> emptyArray()
	}

	private fun contraImuSlot(imuSlot: Int): Int = when (imuSlot) {
		IMU_L_TH -> IMU_R_TH
		IMU_R_TH -> IMU_L_TH
		IMU_L_SH -> IMU_R_SH
		IMU_R_SH -> IMU_L_SH
		else -> -1
	}

	private fun getOrCreateMask(maskMap: MutableMap<String, BooleanArray>, nGrid: Int, key: String): BooleanArray {
		val existing = maskMap[key]
		if (existing != null) return existing
		val created = BooleanArray(nGrid) { true }
		maskMap[key] = created
		return created
	}

	private fun maskBoutOnKey(
		maskMap: MutableMap<String, BooleanArray>,
		nGrid: Int,
		key: String,
		gridBouts: IntArray,
		badBout: Int,
	) {
		var any = false
		for (i in 0 until nGrid) {
			if (gridBouts[i] == badBout) {
				any = true
				break
			}
		}
		if (!any) return
		val m = getOrCreateMask(maskMap, nGrid, key)
		for (i in 0 until nGrid) {
			if (gridBouts[i] == badBout) m[i] = false
		}
	}

	private fun maskTimeCutOnKey(
		maskMap: MutableMap<String, BooleanArray>,
		nGrid: Int,
		key: String,
		tCutS: Double,
		maskPost: Boolean,
	) {
		var any = false
		for (i in 0 until nGrid) {
			val t = i * DT_GRID
			if (if (maskPost) t >= tCutS else t < tCutS) {
				any = true
				break
			}
		}
		if (!any) return
		val m = getOrCreateMask(maskMap, nGrid, key)
		for (i in 0 until nGrid) {
			val t = i * DT_GRID
			if (if (maskPost) t >= tCutS else t < tCutS) m[i] = false
		}
	}

	private fun maskTimeWindowOnKey(
		maskMap: MutableMap<String, BooleanArray>,
		nGrid: Int,
		key: String,
		tStartS: Double,
		tEndS: Double,
	) {
		var any = false
		for (i in 0 until nGrid) {
			val t = i * DT_GRID
			if (t >= tStartS && t <= tEndS) {
				any = true
				break
			}
		}
		if (!any) return
		val m = getOrCreateMask(maskMap, nGrid, key)
		for (i in 0 until nGrid) {
			val t = i * DT_GRID
			if (t >= tStartS && t <= tEndS) m[i] = false
		}
	}

	private fun sortBoutCandsDesc(list: ArrayList<BoutCand>) {
		for (i in 1 until list.size) {
			val key = list[i]
			var j = i - 1
			while (j >= 0 && list[j].prio < key.prio) {
				list[j + 1] = list[j]
				j--
			}
			list[j + 1] = key
		}
	}

	private fun sortSvfCandsDesc(list: ArrayList<SvfSlipCandidate>) {
		for (i in 1 until list.size) {
			val key = list[i]
			var j = i - 1
			while (j >= 0 && compareSvfCand(list[j], key) < 0) {
				list[j + 1] = list[j]
				j--
			}
			list[j + 1] = key
		}
	}

	private fun compareSvfCand(a: SvfSlipCandidate, b: SvfSlipCandidate): Int {
		if (a.minGlr != b.minGlr) return if (a.minGlr > b.minGlr) 1 else -1
		if (a.maxGlr != b.maxGlr) return if (a.maxGlr > b.maxGlr) 1 else -1
		if (a.minStep != b.minStep) return if (a.minStep > b.minStep) 1 else -1
		return 0
	}

	private fun sortGpcbMetaDesc(list: ArrayList<GpcbSlipMeta>) {
		for (i in 1 until list.size) {
			val key = list[i]
			var j = i - 1
			while (j >= 0 && compareGpcb(list[j].event, key.event) < 0) {
				list[j + 1] = list[j]
				j--
			}
			list[j + 1] = key
		}
	}

	private fun sortGpcbDesc(list: ArrayList<CalibV34SlipEvent>) {
		for (i in 1 until list.size) {
			val key = list[i]
			var j = i - 1
			while (j >= 0 && compareGpcb(list[j], key) < 0) {
				list[j + 1] = list[j]
				j--
			}
			list[j + 1] = key
		}
	}

	private fun compareGpcb(a: CalibV34SlipEvent, b: CalibV34SlipEvent): Int {
		if (a.stepDeg != b.stepDeg) return if (a.stepDeg > b.stepDeg) 1 else -1
		if (a.snrOrGlr != b.snrOrGlr) return if (a.snrOrGlr > b.snrOrGlr) 1 else -1
		return 0
	}
}

internal const val V5_BOUT_Z_ALPHA_999 = 3.090232306167813

internal fun computeMedianSorted(values: DoubleArray, count: Int): Double {
	if (count <= 0) return 0.0
	val mid = count / 2
	return if ((count and 1) == 1) values[mid] else 0.5 * (values[mid - 1] + values[mid])
}

internal fun computeWilsonHilfertyChi2Norm(dEff: Double, zAlpha: Double = V5_BOUT_Z_ALPHA_999): Double {
	val d = max(1.0, dEff)
	val a = 2.0 / (9.0 * d)
	val t = max(0.0, 1.0 - a + zAlpha * sqrt(a))
	return t * t * t
}

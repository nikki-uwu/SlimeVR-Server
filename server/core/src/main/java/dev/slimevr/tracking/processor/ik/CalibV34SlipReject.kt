package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_HIP
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_HIPS_WIDTH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_UPPER_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_UPPER_LEG
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_WAIST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.DT_GRID
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_CHUNK_OK
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_DERIV_OBS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_HIP
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_SH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_TH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_NAMES
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_SH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_TH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_WAIST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_HEAD
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.hasFlag
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.imuToSensor
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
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

/**
 * Brick 4B (Stage R10): Whole-body bad-segment rejection & physical strap-slip
 * detector (`v3.4` parity with `r10_bad_segment_reject.py`).
 *
 * Implements:
 * 1. Exact Halley/Newton inversion of regularized lower incomplete gamma
 *    `P(df/2, x/2) = p` seeded from Wilson-Hilferty (`chi2CritNorm`).
 * 2. Motion-aware episode-aligned bout segmentation with scale-free deep-bend
 *    protection, Bartlett lag-2 ACF `d_eff`, and kinematic corroboration.
 * 3. Gated SVF yaw-slip consensus detector (same-sign incident edges, clamped
 *    weights `min(a2, 25.0)`, unclamped `a2` denominator, linear drift clamp
 *    `<= 0.07 deg/s`, positive `+degrees(dpsi_nl)` re-injection).
 * 4. Yaw-invariant upright `g_pcb` tilt-slip detector with simultaneous body
 *    and contralateral isolation and stand-anchor-opposite masking.
 * 5. Channel magnitude CUSUM/GLR step/burst detector, strictly channel-isolated
 *    masks (`LEG_L/R`, `KNEE_L/R`, `SVF_*`, `ARM_L/R`), and optional R8/R9 re-solve.
 *
 * Constraints: pure ASCII, Android API 26 safe, `Ref$ = 0`, `-Xmx128M` scalar
 * arrays (`< 512 KiB` G1 humongous threshold), every method `< 5,000 B` bytecode.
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

	private class BoutDecision(
		val rejected: Array<BooleanArray>,
		val rejectedBoutIndices: IntArray,
		val r8Rejected: Boolean,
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
			if (r9.left.solved) {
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
			if (r9.right.solved) {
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

		// 3. Independent per-channel Bartlett lag-2 ACF + chi2 + robust MAD bout scoring
		val scores = ArrayList<ChannelScore>(allChannels.size)
		for ((chName, chData) in allChannels) {
			scores.add(scoreChannelBouts(chName, chData, boundariesS, nBouts))
		}
		val decision = selectBoutRejections(
			scores,
			nBouts,
			maxDrop,
			deepProt,
			DEFAULT_Z_SCORE_MIN,
			DEFAULT_Z_DEEP_OVERRIDE,
		)

		// 4. Mid-session SVF yaw-slip, g_pcb tilt-slip, and channel magnitude steps
		val svfSlips = detectSvfStrapSlips(precond, regimes, bodyBand, r8, DEFAULT_CUSUM_K, DEFAULT_CUSUM_H)
		val gpcbSlips = detectGpcbStrapSlips(precond, regimes, r8)

		val gpcbSensorSeen = BooleanArray(CalibV34Contracts.NUM_IMU)
		for (sl in gpcbSlips) {
			if (sl.imuSlot in gpcbSensorSeen.indices) gpcbSensorSeen[sl.imuSlot] = true
		}
		val activeSlips = ArrayList<CalibV34SlipEvent>(gpcbSlips.size + svfSlips.size)
		for (sl in gpcbSlips) activeSlips.add(sl)
		for (sl in svfSlips) {
			if (sl.imuSlot !in gpcbSensorSeen.indices || !gpcbSensorSeen[sl.imuSlot]) {
				activeSlips.add(sl)
			}
		}

		val magSteps = ArrayList<MagStepResult>()
		for ((chName, chData) in allChannels) {
			val st = detectChannelMagnitudeSteps(chName, chData, DEFAULT_CUSUM_K, DEFAULT_CUSUM_H)
			if (st != null) magSteps.add(st)
		}

		val cusumSlips = ArrayList<CalibV34SlipEvent>(activeSlips.size + magSteps.size)
		for (sl in activeSlips) cusumSlips.add(sl)
		for (ms in magSteps) cusumSlips.add(ms.event)

		// 5. Build strictly channel-isolated segment_mask (True = keep, False = mask)
		val maskMap = LinkedHashMap<String, BooleanArray>()
		var r8MaskTriggered = decision.r8Rejected
		var r9MaskTriggered = decision.r9Rejected

		val gridBouts = IntArray(nGrid)
		for (i in 0 until nGrid) {
			gridBouts[i] = assignBout(precond.tGridS(i), boundariesS)
		}
		for (g in scores.indices) {
			val sc = scores[g]
			val rejG = decision.rejected[g]
			for (b in 0 until nBouts) {
				if (rejG[b]) {
					maskBoutOnKey(maskMap, nGrid, sc.flags.maskKey, gridBouts, b)
				}
			}
		}
		for (sl in activeSlips) {
			val keys = sensorMaskKeys(sl.imuSlot)
			val isPost = sl.maskSide == "post"
			for (mk in keys) {
				maskTimeCutOnKey(maskMap, nGrid, mk, sl.splitTimeS, isPost)
			}
			r8MaskTriggered = true
		}
		for (ms in magSteps) {
			if (ms.event.maskSide == "window") {
				maskTimeWindowOnKey(maskMap, nGrid, ms.maskKey, ms.tStartS, ms.tEndS)
			} else {
				maskTimeCutOnKey(maskMap, nGrid, ms.maskKey, ms.event.splitTimeS, ms.event.maskSide == "post")
			}
			if (ms.isArm) r9MaskTriggered = true else r8MaskTriggered = true
		}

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
			if (armBand != null && (r9MaskTriggered || resolvedR8) && (r9.left.solved || r9.right.solved)) {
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

		return CalibV34RejectResult(
			rejectedBouts = decision.rejectedBoutIndices,
			cusumSlips = cusumSlips,
			gpcbSlips = gpcbSlips,
			segmentMask = segmentMask,
			resolvedR8 = resolvedR8,
			resolvedR9 = resolvedR9,
			r8Out = r8Final,
			r9Out = r9Final,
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
			chName == "R1_HEAD" -> "HEAD"
			chName == "R2_LEG_L" || chName == "R3_FLOOR_L" -> "LEG_L"
			chName == "R2_LEG_R" || chName == "R3_FLOOR_R" -> "LEG_R"
			chName == "R6_KNEE_L" -> "KNEE_L"
			chName == "R6_KNEE_R" -> "KNEE_R"
			chName.startsWith("SVF_") -> chName
			isArm && armSide == 0 -> "ARM_L"
			isArm && armSide == 1 -> "ARM_R"
			else -> chName
		}
		return ChannelFlags(isArm, isFloorSens, isNonFloorKin, absFloor, madRelFloor, side, maskKey)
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

		val boutCounts = IntArray(nBouts)
		val sampleBout = IntArray(nSamp) { -1 }
		for (k in 0 until nSamp) {
			val wb = ch.weight[k].toDouble()
			if (!wb.isFinite() || wb <= 1e-12) continue
			val base = k * dim
			var sq = 0.0
			var fin = true
			for (d in 0 until dim) {
				val v = ch.res[base + d].toDouble()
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
		}

		val buckets = Array(nBouts) { b -> IntArray(boutCounts[b]) }
		val cursor = IntArray(nBouts)
		for (k in 0 until nSamp) {
			val b = sampleBout[k]
			if (b >= 0) buckets[b][cursor[b]++] = k
		}

		val hasData = BooleanArray(nBouts)
		val rms = DoubleArray(nBouts)
		val gAc = DoubleArray(nBouts) { 1.0 }
		val dEff = DoubleArray(nBouts)
		val chi2Crit = DoubleArray(nBouts)

		for (b in 0 until nBouts) {
			val sel = buckets[b]
			val m = sel.size
			if (m < 5) continue
			ensureSortedByTimeIdx(sel, ch.timeIdx)

			var sumSq = 0.0
			for (i in 0 until m) {
				val base = sel[i] * dim
				for (d in 0 until dim) {
					val v = ch.res[base + d].toDouble()
					sumSq += v * v
				}
			}
			val nVals = m * dim
			val meanSq = sumSq / nVals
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

			var r1 = 0.0
			var r2 = 0.0
			if (dtCap > 0.0 && m >= 3) {
				val ok1 = BooleanArray(m - 1)
				var c1Sum = 0.0
				var c1Cnt = 0
				for (i in 0 until (m - 1)) {
					val dt = (ch.timeIdx[sel[i + 1]] - ch.timeIdx[sel[i]]) * DT_GRID
					if (dt > 0.0 && dt <= dtCap) {
						ok1[i] = true
						val b0 = sel[i] * dim
						val b1 = sel[i + 1] * dim
						for (d in 0 until dim) {
							c1Sum += ch.res[b1 + d].toDouble() * ch.res[b0 + d].toDouble()
						}
						c1Cnt += dim
					}
				}
				if (c1Cnt > 0) {
					r1 = ((c1Sum / c1Cnt) / meanSq).coerceIn(0.0, 0.99)
				}
				var c2Sum = 0.0
				var c2Cnt = 0
				for (i in 0 until (m - 2)) {
					if (ok1[i] && ok1[i + 1]) {
						val b0 = sel[i] * dim
						val b2 = sel[i + 2] * dim
						for (d in 0 until dim) {
							c2Sum += ch.res[b2 + d].toDouble() * ch.res[b0 + d].toDouble()
						}
						c2Cnt += dim
					}
				}
				if (c2Cnt > 0) {
					r2 = ((c2Sum / c2Cnt) / meanSq).coerceIn(0.0, 0.99)
				}
			}

			val gB = max(1.0, 1.0 + 2.0 * ((2.0 / 3.0) * r1 + (1.0 / 3.0) * r2))
			val dB = max(1.0, nVals / gB)
			hasData[b] = true
			rms[b] = sqrt(meanSq)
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

		return ChannelScore(
			chName, flags, hasData, rms, medRms, madRms, dEff, gAc, tStat, chi2Crit, zScore,
		)
	}

	private fun selectBoutRejections(
		scores: List<ChannelScore>,
		nBouts: Int,
		maxDrop: DoubleArray,
		deepProt: BooleanArray,
		zScoreMin: Double,
		zDeepOverride: Double,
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

		val rejIdxList = ArrayList<Int>()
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
			rejIdxList.add(b)
		}

		val outRej = IntArray(rejIdxList.size)
		for (i in 0 until rejIdxList.size) outRej[i] = rejIdxList[i]
		return BoutDecision(rejected, outRej, r8Rej, r9Rej)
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
		val accepted = ArrayList<CalibV34SlipEvent>()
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

			accepted.add(
				CalibV34SlipEvent(
					kind = "gpcb_tilt",
					imuSlot = slot,
					splitTimeS = tCut,
					stepDeg = bestStep,
					snrOrGlr = bestSnr,
					maskSide = maskSide,
				),
			)
		}

		sortGpcbDesc(accepted)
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
			val base = k * dim
			var sq = 0.0
			var fin = true
			for (d in 0 until dim) {
				val v = ch.res[base + d].toDouble()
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

		val t0 = tTmp[0]
		val t1 = tTmp[nAct - 1]
		if ((t1 - t0) < 12.0) return null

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

		val bT = DoubleArray(nGood)
		val bV = DoubleArray(nGood)
		var gi = 0
		for (bi in 0 until nBlk) {
			if (cnt[bi] >= 5) {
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
			val ev = CalibV34SlipEvent(
				kind = "mag_step",
				imuSlot = -1,
				splitTimeS = tSlip,
				stepDeg = ratio,
				snrOrGlr = snr,
				maskSide = maskSide,
			)
			val tStartS = if (maskSide == "post") tSlip else t0
			val tEndS = if (maskSide == "post") t1 else tSlip
			return MagStepResult(ev, flags.maskKey, flags.isArm, tStartS, tEndS)
		}

		// Check contiguous high-residual burst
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
			for (i in 0..nGood) {
				val isHi = i < nGood && bV[i] > highThr
				if (isHi && curSt < 0) {
					curSt = i
				} else if (!isHi && curSt >= 0) {
					val len = i - curSt
					if (len > bestLen) {
						bestLen = len
						bestSt = curSt
						bestEn = i
					}
					curSt = -1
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
					val ev = CalibV34SlipEvent(
						kind = "mag_burst",
						imuSlot = -1,
						splitTimeS = bT[bestSt],
						stepDeg = bRatio,
						snrOrGlr = bSnr,
						maskSide = "window",
					)
					return MagStepResult(
						ev,
						flags.maskKey,
						flags.isArm,
						bT[bestSt] - 0.5 * MAG_BLOCK_S,
						bT[bestEn - 1] + 0.5 * MAG_BLOCK_S,
					)
				}
			}
		}
		return null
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

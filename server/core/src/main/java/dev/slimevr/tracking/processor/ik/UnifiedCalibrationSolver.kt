package dev.slimevr.tracking.processor.ik

import dev.slimevr.config.ArmsResetModes
import io.github.axisangles.ktmath.Quaternion
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.math.tanh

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

	private const val R_AX_CTRL = 0.13
	private const val R_RAD_CTRL = 0.035
	private const val EYE_TO_FULL_RATIO = 0.936
	private const val GAP_RESET_S = 0.15
	private const val FC_WORK_HZ = 4.2
	private const val NR_NULL_EDGE = 0.95
	private const val NR_NULL_HINGE = 0.55
	private const val NR_NULL_CTRL = 1.35

	private const val BIT_R1 = 1
	private const val BIT_R236 = 2
	private const val BIT_R4 = 4
	private const val BIT_R5 = 8
	private const val BIT_PRIOR = 16
	private const val BIT_ALL = BIT_R1 or BIT_R236 or BIT_R4 or BIT_R5 or BIT_PRIOR
	private const val STAGE_ALL = 0
	private const val STAGE_BODY = 1
	private const val STAGE_ARM = 2

	// Card-6 defaults (runtime-parameterized via SolveConfig)
	// Unified consumer-MEMS R8 (Student-t(1) redescending, 4.2 deg/min scale, 0.06 deg/s/sqrt(s) BI),
	// unified sagittal-squat coplanarity sigma (0.065 rad = 3.72 deg, matching chest sag-roll) with
	// squat-gated correlated-episode N_eff normalization, and 2.5 cm rigid-shoulder arm compliance.
	const val DEFAULT_R8_SIGMA_BIAS_DEG = 0.07
	const val DEFAULT_R8_Q_BI_DEG = 0.06
	const val DEFAULT_R8_USE_PSEUDO_HUBER = false
	const val DEFAULT_R8_PSEUDO_HUBER_D = 1.0
	const val DEFAULT_SPINE_COPL_SIGMA_RAD = 0.065
	const val DEFAULT_SPINE_PRIOR_NEFF_NORM = true
	const val DEFAULT_ARM_SIG_DIST_M = 0.025
	const val STOCK_DEFAULT_SHOULDERS_WIDTH_M: Double = 0.35
	const val SOLVER_DEFAULT_SHOULDERS_WIDTH_M: Double = 0.36
	const val DEFAULT_SHOULDERS_WIDTH_TOL_M: Double = 0.002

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

	private fun identityMat3(): DoubleArray = doubleArrayOf(
		1.0, 0.0, 0.0,
		0.0, 1.0, 0.0,
		0.0, 0.0, 1.0,
	)

	private fun softplus(x: Double, beta: Double): Double {
		val z = beta * x
		if (z > 20.0) return z / beta
		if (z < -30.0) return 0.0
		return ln1p(exp(z)) / beta
	}

	private fun sigmoid(x: Double): Double {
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

	private fun slerpMat3(
		r0: DoubleArray,
		r0Off: Int,
		r1: DoubleArray,
		r1Off: Int,
		alpha: Double,
		out9: DoubleArray,
		outOff: Int,
		work9: DoubleArray,
		work3: DoubleArray,
	) {
		IkMath.mat3MulTransA(r0, r0Off, r1, r1Off, work9, 0)
		IkMath.so3Log(work9, 0, work3, 0)
		IkMath.so3Exp(work3[0] * alpha, work3[1] * alpha, work3[2] * alpha, work9, 0)
		IkMath.mat3Mul(r0, r0Off, work9, 0, out9, outOff)
	}

	private fun buildKWorldOnMat3(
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

	private fun rollingMeanSame(src: DoubleArray, win: Int, out: DoubleArray) {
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

	private fun percentileCopy(src: DoubleArray, pct: Double): Double {
		if (src.isEmpty()) return 0.0
		val tmp = src.copyOf()
		IkMath.sortInPlace(tmp, tmp.size)
		return IkMath.percentileSorted(tmp, tmp.size, pct)
	}

	private fun zeroPhaseFilterChunks(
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

	private fun omegaWorldFromQuats(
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

	private fun uniformGrad(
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

	private class TridiagVarPro(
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

	private fun isSlotConnectedRaw(input: CaptureInput, frame: Int, rawSlot: Int): Boolean {
		val cm = input.connMask
		if (cm != null) return (cm[frame] and (1 shl rawSlot)) != 0
		val cp = input.connPerSlot
		if (cp != null) return cp[frame * input.kSlots + rawSlot]
		return true
	}

	private fun computeMaxHmdNorm(input: CaptureInput): Double {
		var maxNorm2 = 0.0
		for (i in 0 until input.nFrames) {
			val px = input.hmdPos[i * 3 + 0].toDouble()
			val py = input.hmdPos[i * 3 + 1].toDouble()
			val pz = input.hmdPos[i * 3 + 2].toDouble()
			if (px.isFinite() && py.isFinite() && pz.isFinite()) {
				val n2 = px * px + py * py + pz * pz
				if (n2 > maxNorm2) maxNorm2 = n2
			}
		}
		return sqrt(maxNorm2)
	}

	private fun isHmdFrameUninitialized(input: CaptureInput, ri: Int, maxHmdNorm: Double): Boolean {
		val px = input.hmdPos[ri * 3 + 0].toDouble()
		val py = input.hmdPos[ri * 3 + 1].toDouble()
		val pz = input.hmdPos[ri * 3 + 2].toDouble()
		if (!px.isFinite() || !py.isFinite() || !pz.isFinite()) return true
		return maxHmdNorm > 0.25 && abs(px) < 1e-6 && abs(py) < 1e-6 && abs(pz) < 1e-6
	}

	private fun buildStartupUninitializedImuMask(
		input: CaptureInput,
		activeSlots: IntArray,
		rawIdxForSlot: IntArray,
		maxHmdNorm: Double,
	): BooleanArray {
		val nRaw = input.nFrames
		val uninitMask = BooleanArray(nRaw)
		if (activeSlots.size < 3 || nRaw < 2) return uninitMask
		val qStride = input.kSlots * 4
		var prefixEnd = 0
		var hmdWasUninit = false
		while (prefixEnd < nRaw) {
			if (isHmdFrameUninitialized(input, prefixEnd, maxHmdNorm)) hmdWasUninit = true
			var identCnt = 0
			for (kSlot in activeSlots) {
				val bi = rawIdxForSlot[kSlot]
				if (!isSlotConnectedRaw(input, prefixEnd, bi)) continue
				val o = prefixEnd * qStride + bi * 4
				val qx = input.qRaw[o + 0].toDouble()
				val qy = input.qRaw[o + 1].toDouble()
				val qz = input.qRaw[o + 2].toDouble()
				val qw = input.qRaw[o + 3].toDouble()
				if (abs(abs(qw) - 1.0) < 1e-6 && (qx * qx + qy * qy + qz * qz) < 1e-12) {
					identCnt++
				}
			}
			if (identCnt >= 3) {
				prefixEnd++
			} else {
				break
			}
		}
		if (prefixEnd <= 0 || prefixEnd >= nRaw) return uninitMask
		// Only classify an identity prefix as uninitialized startup telemetry if trackers connect via
		// a real single-frame discontinuity (> 10 deg snap) or accompanied by uninitialized (0,0,0) HMD frames,
		// so smooth synthetic recordings starting upright at identity R_mount = I are untouched.
		// Check each slot at its own identity-prefix exit so staggered tracker connects are still caught.
		var jumpCnt = 0
		for (kSlot in activeSlots) {
			val bi = rawIdxForSlot[kSlot]
			var sEnd = 0
			var hadIdent = false
			while (sEnd < nRaw) {
				if (!isSlotConnectedRaw(input, sEnd, bi)) {
					sEnd++
					continue
				}
				val o = sEnd * qStride + bi * 4
				val qx = input.qRaw[o + 0].toDouble()
				val qy = input.qRaw[o + 1].toDouble()
				val qz = input.qRaw[o + 2].toDouble()
				val qw = input.qRaw[o + 3].toDouble()
				if (abs(abs(qw) - 1.0) < 1e-6 && (qx * qx + qy * qy + qz * qz) < 1e-12) {
					hadIdent = true
					sEnd++
				} else {
					break
				}
			}
			if (!hadIdent || sEnd <= 0 || sEnd >= nRaw) continue
			val riCheckEnd = min(nRaw - 1, sEnd + 4)
			var jumped = false
			for (ri1 in sEnd..riCheckEnd) {
				if (!isSlotConnectedRaw(input, ri1, bi)) continue
				val o1 = ri1 * qStride + bi * 4
				val bx = input.qRaw[o1 + 0].toDouble()
				val by = input.qRaw[o1 + 1].toDouble()
				val bz = input.qRaw[o1 + 2].toDouble()
				val bw = input.qRaw[o1 + 3].toDouble()
				val nb = sqrt(bx * bx + by * by + bz * bz + bw * bw)
				if (nb <= 1e-9) continue
				val dotI: Double
				if (isSlotConnectedRaw(input, ri1 - 1, bi)) {
					val o0 = (ri1 - 1) * qStride + bi * 4
					val ax = input.qRaw[o0 + 0].toDouble()
					val ay = input.qRaw[o0 + 1].toDouble()
					val az = input.qRaw[o0 + 2].toDouble()
					val aw = input.qRaw[o0 + 3].toDouble()
					val na = sqrt(ax * ax + ay * ay + az * az + aw * aw)
					if (na <= 1e-9) continue
					dotI = (abs(ax * bx + ay * by + az * bz + aw * bw) / (na * nb)).coerceIn(0.0, 1.0)
				} else if (ri1 == sEnd) {
					dotI = (abs(bw) / nb).coerceIn(0.0, 1.0)
				} else {
					continue
				}
				if (dotI < 0.9962) {
					jumped = true
					break
				}
			}
			if (jumped) jumpCnt++
		}
		if (jumpCnt >= 3 || hmdWasUninit) {
			for (i in 0 until prefixEnd) uninitMask[i] = true
		}
		return uninitMask
	}

	private fun maskPerSlotStartupIdentityPrefix(
		work4A: DoubleArray,
		okU: BooleanArray,
		nU: Int,
		hadGlobalUninit: Boolean,
	) {
		var slotPrefixEnd = 0
		var hasUnmaskedIdent = false
		while (slotPrefixEnd < nU) {
			if (!okU[slotPrefixEnd]) {
				slotPrefixEnd++
				continue
			}
			val o = slotPrefixEnd * 4
			val qx = work4A[o + 0]
			val qy = work4A[o + 1]
			val qz = work4A[o + 2]
			val qw = work4A[o + 3]
			if (abs(abs(qw) - 1.0) < 1e-6 && (qx * qx + qy * qy + qz * qz) < 1e-12) {
				hasUnmaskedIdent = true
				slotPrefixEnd++
			} else {
				break
			}
		}
		if (!hasUnmaskedIdent || slotPrefixEnd <= 0 || slotPrefixEnd >= nU) return
		var slotConnectJump = hadGlobalUninit
		if (!slotConnectJump) {
			val checkEnd = min(nU - 1, slotPrefixEnd + 3)
			for (uj in slotPrefixEnd..checkEnd) {
				if (!okU[uj]) continue
				val cOff = uj * 4
				val dotStep = if (okU[uj - 1]) {
					val pOff = (uj - 1) * 4
					abs(
						work4A[pOff + 0] *
							work4A[cOff + 0] +
							work4A[pOff + 1] *
							work4A[cOff + 1] +
							work4A[pOff + 2] *
							work4A[cOff + 2] +
							work4A[pOff + 3] *
							work4A[cOff + 3],
					)
				} else if (uj == slotPrefixEnd) {
					abs(work4A[cOff + 3])
				} else {
					1.0
				}
				if (dotStep < 0.9962) {
					slotConnectJump = true
					break
				}
			}
		}
		if (slotConnectJump) {
			for (u in 0 until slotPrefixEnd) okU[u] = false
		}
	}

	private fun detectHmdStepAndSpliceBreaks(
		input: CaptureInput,
		activeSlots: IntArray,
		rawIdxForSlot: IntArray,
		nearIdx: IntArray,
		tU: DoubleArray,
		trim: Int,
		maxHmdNorm: Double,
		uninitImuMask: BooleanArray,
		gapOk: BooleanArray,
		yStepCorr: DoubleArray,
	): ArrayList<Double> {
		val nRaw = input.nFrames
		val nU = nearIdx.size
		var cumStepY = 0.0
		var lastFinIdx = -1
		var lastFinX = 0.0
		var lastFinY = 0.0
		var lastFinZ = 0.0
		val preMedBuf = DoubleArray(5)
		val postMedBuf = DoubleArray(5)
		for (i in 0 until nRaw) {
			if (!isHmdFrameUninitialized(input, i, maxHmdNorm)) {
				val px = input.hmdPos[i * 3 + 0].toDouble()
				val py = input.hmdPos[i * 3 + 1].toDouble()
				val pz = input.hmdPos[i * 3 + 2].toDouble()
				if (lastFinIdx >= 0) {
					val dtStep = input.tSec[i] - input.tSec[lastFinIdx]
					val dyStep = py - lastFinY
					val dxzStep = hypot(px - lastFinX, pz - lastFinZ)
					if (dtStep in 1e-6..0.10 && abs(dyStep) > 0.12 && dxzStep < 0.08) {
						var nPre = 0
						var p = lastFinIdx
						while (p >= 0 && nPre < 5 && (input.tSec[lastFinIdx] - input.tSec[p]) <= 0.15) {
							if (!isHmdFrameUninitialized(input, p, maxHmdNorm)) {
								preMedBuf[nPre++] = input.hmdPos[p * 3 + 1].toDouble()
							}
							p--
						}
						var nPost = 0
						var q = i
						while (q < nRaw && nPost < 5 && (input.tSec[q] - input.tSec[i]) <= 0.15) {
							if (!isHmdFrameUninitialized(input, q, maxHmdNorm)) {
								postMedBuf[nPost++] = input.hmdPos[q * 3 + 1].toDouble()
							}
							q++
						}
						if (nPre >= 2 && nPost >= 2) {
							val mPre = IkMath.medianInPlace(preMedBuf, nPre)
							val mPost = IkMath.medianInPlace(postMedBuf, nPost)
							if (abs(mPost - mPre) > 0.12) {
								cumStepY += dyStep
							}
						}
					}
				}
				lastFinIdx = i
				lastFinX = px
				lastFinY = py
				lastFinZ = pz
			}
			yStepCorr[i] = cumStepY
		}

		// Split filter/derivative chunks cleanly on non-physical single-tick 3D HMD teleports or recenter/splice jumps
		val spliceBreaksList = ArrayList<Double>(2)
		val qStride = input.kSlots * 4
		for (u in 1 until nU) {
			if (!gapOk[u] || !gapOk[u - 1]) continue
			val ri0 = nearIdx[u - 1]
			val ri1 = nearIdx[u]
			val isStartupConnect = isHmdFrameUninitialized(input, ri0, maxHmdNorm) ||
				isHmdFrameUninitialized(input, ri1, maxHmdNorm) ||
				uninitImuMask[ri0] ||
				uninitImuMask[ri1]
			val dx = input.hmdPos[ri1 * 3 + 0].toDouble() - input.hmdPos[ri0 * 3 + 0].toDouble()
			val dz = input.hmdPos[ri1 * 3 + 2].toDouble() - input.hmdPos[ri0 * 3 + 2].toDouble()
			val dHmdXz = if (dx.isFinite() && dz.isFinite()) hypot(dx, dz) else 0.0
			var rotJump = false
			val q0x = input.hmdRot[ri0 * 4 + 0].toDouble()
			val q0y = input.hmdRot[ri0 * 4 + 1].toDouble()
			val q0z = input.hmdRot[ri0 * 4 + 2].toDouble()
			val q0w = input.hmdRot[ri0 * 4 + 3].toDouble()
			val q1x = input.hmdRot[ri1 * 4 + 0].toDouble()
			val q1y = input.hmdRot[ri1 * 4 + 1].toDouble()
			val q1z = input.hmdRot[ri1 * 4 + 2].toDouble()
			val q1w = input.hmdRot[ri1 * 4 + 3].toDouble()
			val n0 = sqrt(q0x * q0x + q0y * q0y + q0z * q0z + q0w * q0w)
			val n1 = sqrt(q1x * q1x + q1y * q1y + q1z * q1z + q1w * q1w)
			if (n0 > 1e-9 && n1 > 1e-9) {
				val dotH = (abs(q0x * q1x + q0y * q1y + q0z * q1z + q0w * q1w) / (n0 * n1)).coerceIn(0.0, 1.0)
				if (dotH < 0.976) rotJump = true // > 25 deg single-tick HMD jump
			}
			val isSpliceJump = dHmdXz > 0.12 || rotJump
			if (isSpliceJump) {
				gapOk[u - 1] = false
				gapOk[u] = false
			}
			// Only add a drift-knot decoupler on a true mid-capture multi-body splice jump, never on
			// startup (0,0,0) HMD or identity-IMU connect transitions or HMD-only head glances.
			if (!isStartupConnect && dHmdXz > 0.10) {
				var imuJumpCnt = 0
				for (kSlot in activeSlots) {
					val bi = rawIdxForSlot[kSlot]
					if (!isSlotConnectedRaw(input, ri0, bi) || !isSlotConnectedRaw(input, ri1, bi)) continue
					val o0 = ri0 * qStride + bi * 4
					val o1 = ri1 * qStride + bi * 4
					val ax = input.qRaw[o0 + 0].toDouble()
					val ay = input.qRaw[o0 + 1].toDouble()
					val az = input.qRaw[o0 + 2].toDouble()
					val aw = input.qRaw[o0 + 3].toDouble()
					val bx = input.qRaw[o1 + 0].toDouble()
					val by = input.qRaw[o1 + 1].toDouble()
					val bz = input.qRaw[o1 + 2].toDouble()
					val bw = input.qRaw[o1 + 3].toDouble()
					val na = sqrt(ax * ax + ay * ay + az * az + aw * aw)
					val nb = sqrt(bx * bx + by * by + bz * bz + bw * bw)
					if (na > 1e-9 && nb > 1e-9) {
						val dotI = (abs(ax * bx + ay * by + az * bz + aw * bw) / (na * nb)).coerceIn(0.0, 1.0)
						if (dotI < 0.9962) imuJumpCnt++ // > 10 deg single-tick IMU jump
					}
				}
				if (imuJumpCnt >= 3) {
					gapOk[u - 1] = false
					gapOk[u] = false
					val tBreak = tU[u] - tU[trim]
					if (tBreak > 0.0 && (spliceBreaksList.isEmpty() || (tBreak - spliceBreaksList.last()) >= 0.5) && spliceBreaksList.size < 2) {
						spliceBreaksList.add(tBreak)
					}
				}
			}
		}
		return spliceBreaksList
	}

	private fun copyTrimFloat(src: DoubleArray, d: Int, trim: Int, nTrim: Int): FloatArray {
		val out = FloatArray(nTrim * d)
		for (i in 0 until nTrim) {
			val sOff = (trim + i) * d
			val dOff = i * d
			for (c in 0 until d) out[dOff + c] = src[sOff + c].toFloat()
		}
		return out
	}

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
	): Boolean {
		val nU = tU.size
		val cc = BooleanArray(nU)
		var ccCnt = 0
		for (u in 0 until nU) {
			val ri = nearIdx[u]
			if (ri < hh.size && hh[ri] && ri * 3 + 2 < hp.size) {
				val cx = hp[ri * 3 + 0].toDouble()
				val cy = hp[ri * 3 + 1].toDouble() - yStepCorr[ri]
				val cz = hp[ri * 3 + 2].toDouble()
				val fin = cx.isFinite() && cy.isFinite() && cz.isFinite()
				if (gapOk[u] && fin) {
					cc[u] = true
					ccCnt++
				}
				work3A[u * 3 + 0] = if (fin) cx else 0.0
				work3A[u * 3 + 1] = if (fin) cy else 0.0
				work3A[u * 3 + 2] = if (fin) cz else 0.0
			} else {
				work3A[u * 3 + 0] = 0.0
				work3A[u * 3 + 1] = 0.0
				work3A[u * 3 + 2] = 0.0
			}
		}
		if (ccCnt.toDouble() / nU.toDouble() <= 0.05) return false

		// Check freeze against previous sample and jump/teleport against last clean sample
		val jumpU = BooleanArray(nU)
		var runFreeze = 0
		var lastGoodU = -1
		for (u in 0 until nU) {
			val dxPrev = if (u > 0) work3A[u * 3 + 0] - work3A[(u - 1) * 3 + 0] else 0.0
			val dyPrev = if (u > 0) work3A[u * 3 + 1] - work3A[(u - 1) * 3 + 1] else 0.0
			val dzPrev = if (u > 0) work3A[u * 3 + 2] - work3A[(u - 1) * 3 + 2] else 0.0
			val dpPrev = sqrt(dxPrev * dxPrev + dyPrev * dyPrev + dzPrev * dzPrev)
			if (u > 0 && dpPrev < 1e-7) runFreeze++ else runFreeze = 0
			val frozen = runFreeze >= 3
			var jump = false
			if (lastGoodU >= 0) {
				val dtGood = tU[u] - tU[lastGoodU]
				if (dtGood > 0.0 && dtGood <= 0.30) {
					val gx = work3A[u * 3 + 0] - work3A[lastGoodU * 3 + 0]
					val gy = work3A[u * 3 + 1] - work3A[lastGoodU * 3 + 1]
					val gz = work3A[u * 3 + 2] - work3A[lastGoodU * 3 + 2]
					val dGood = sqrt(gx * gx + gy * gy + gz * gz)
					if (dGood > max(0.14, 4.0 * dtGood)) jump = true
				}
			}
			val ri = nearIdx[u]
			if (!jump && ri > 0 && ri < hh.size && ri * 3 + 2 < hp.size && hh[ri] && hh[ri - 1]) {
				val dtRaw = tRaw[ri] - tRaw[ri - 1]
				if (dtRaw > 0.0 && dtRaw < 0.015) {
					val rdx = hp[ri * 3 + 0] - hp[(ri - 1) * 3 + 0]
					val rdy = hp[ri * 3 + 1] - hp[(ri - 1) * 3 + 1]
					val rdz = hp[ri * 3 + 2] - hp[(ri - 1) * 3 + 2]
					if (rdx * rdx + rdy * rdy + rdz * rdz > 0.05f * 0.05f) jump = true
				}
			}
			val hOff = if (u in trim until trim + nTrim) (u - trim) * 3 else -1
			val hx = if (hOff >= 0) hmdPosTrim[hOff + 0].toDouble() else hmdPosRaw[ri * 3 + 0].toDouble()
			val hy = if (hOff >= 0) hmdPosTrim[hOff + 1].toDouble() else hmdPosRaw[ri * 3 + 1].toDouble() - yStepCorr[ri]
			val hz = if (hOff >= 0) hmdPosTrim[hOff + 2].toDouble() else hmdPosRaw[ri * 3 + 2].toDouble()
			val rx = work3A[u * 3 + 0] - hx
			val ry = work3A[u * 3 + 1] - hy
			val rz = work3A[u * 3 + 2] - hz
			val reach = sqrt(rx * rx + ry * ry + rz * rz)
			val isValid = cc[u] && !frozen && !jump && reach > 0.08 && reach < 1.55
			validU[u] = isValid
			jumpU[u] = jump
			if (isValid) lastGoodU = u
		}

		// Bridge short <= 4-frame invalid/teleport runs by linear interpolation ONLY for zero-phase filtering
		// so 10% isolated teleports do not fragment chunks below len=12 or smear spikes into uniformGrad;
		// validU stays untouched so teleport frames remain excluded from coresets.
		System.arraycopy(validU, 0, filtValidU, 0, nU)
		var u = 0
		while (u < nU) {
			if (validU[u]) {
				u++
				continue
			}
			var v = u
			while (v < nU && !validU[v]) v++
			val gapLen = v - u
			if (gapLen <= 4 && u > 0 && v < nU && (tU[v] - tU[u - 1]) <= GAP_RESET_S) {
				val p0 = (u - 1) * 3
				val p1 = v * 3
				val invSpan = 1.0 / (gapLen + 1).toDouble()
				for (g in u until v) {
					val alpha = (g - (u - 1)).toDouble() * invSpan
					work3A[g * 3 + 0] = work3A[p0 + 0] + alpha * (work3A[p1 + 0] - work3A[p0 + 0])
					work3A[g * 3 + 1] = work3A[p0 + 1] + alpha * (work3A[p1 + 1] - work3A[p0 + 1])
					work3A[g * 3 + 2] = work3A[p0 + 2] + alpha * (work3A[p1 + 2] - work3A[p0 + 2])
					filtValidU[g] = true
				}
			}
			u = v
		}

		// Exclude ~0.125 s (5 samples) around non-bridged tracking step jumps from coreset eligibility
		// so zero-phase filter edge mismatch between optical hand jumps and IMU streams never leaks into R4.
		System.arraycopy(validU, 0, coresetValidU, 0, nU)
		val padSamples = max(3, (0.125 * fsWork).roundToInt())
		for (idx in 0 until nU) {
			if (jumpU[idx] && !filtValidU[idx]) {
				val lo = max(0, idx - padSamples)
				val hi = min(nU - 1, idx + padSamples)
				for (g in lo..hi) coresetValidU[g] = false
			}
		}
		return true
	}

	private fun preprocessControllerHandRot(
		input: CaptureInput,
		config: SolveConfig,
		sideS: Int,
		rawIdxForSlot: IntArray,
		nearIdx: IntArray,
		tU: DoubleArray,
		validU: BooleanArray,
		filtValidU: BooleanArray,
		hhr: BooleanArray,
		hr: FloatArray,
		hnr: BooleanArray?,
		trim: Int,
		nTrim: Int,
		tauS: Double,
		scratch: IkMath.ZpFilterScratch,
		work4A: DoubleArray,
		work4B: DoubleArray,
		chunkIn: DoubleArray,
		chunkOut: DoubleArray,
		chunkT: DoubleArray,
		ctrlRotOut: Array<FloatArray?>,
		ctrlNeedResetOut: Array<BooleanArray?>,
		ctrlRotUsableOut: BooleanArray,
	) {
		val nU = tU.size
		val qStrideIn = input.kSlots * 4
		val uaBi = rawIdxForSlot[if (sideS == 0) SLOT_L_UA else SLOT_R_UA]
		var validCnt = 0
		var rotNonIdentCount = 0
		var adjStepCount = 0
		var noisyJumpCount = 0
		var prevValidU = -1
		var prevQx = 0.0
		var prevQy = 0.0
		var prevQz = 0.0
		var prevQw = 1.0
		for (u in 0 until nU) {
			if (!validU[u]) continue
			validCnt++
			val ri = nearIdx[u]
			if (ri >= hhr.size || !hhr[ri] || ri * 4 + 3 >= hr.size) {
				prevValidU = -1
				continue
			}
			val qx = hr[ri * 4 + 0].toDouble()
			val qy = hr[ri * 4 + 1].toDouble()
			val qz = hr[ri * 4 + 2].toDouble()
			val qw = hr[ri * 4 + 3].toDouble()
			val qNormSq = qx * qx + qy * qy + qz * qz + qw * qw
			val qVecSq = qx * qx + qy * qy + qz * qz
			if (!qNormSq.isFinite() || qNormSq <= 1e-12) {
				prevValidU = -1
				continue
			}
			val invNm = 1.0 / sqrt(qNormSq)
			val ux = qx * invNm
			val uy = qy * invNm
			val uz = qz * invNm
			val uw = qw * invNm
			if ((qVecSq / qNormSq) > 1e-8) rotNonIdentCount++
			if (prevValidU >= 0) {
				val dtStep = tU[u] - tU[prevValidU]
				if (dtStep > 0.0 && dtStep <= 0.2) {
					adjStepCount++
					val dotH = abs(prevQx * ux + prevQy * uy + prevQz * uz + prevQw * uw).coerceIn(0.0, 1.0)
					val handJumpDeg = 2.0 * acos(dotH) * IkDefaults.RAD_TO_DEG
					if (handJumpDeg > 30.0) {
						var uaJumpDeg = 0.0
						if (uaBi >= 0) {
							val riPrev = nearIdx[prevValidU]
							val oPrev = riPrev * qStrideIn + uaBi * 4
							val oCur = ri * qStrideIn + uaBi * 4
							val px = input.qRaw[oPrev + 0].toDouble()
							val py = input.qRaw[oPrev + 1].toDouble()
							val pz = input.qRaw[oPrev + 2].toDouble()
							val pw = input.qRaw[oPrev + 3].toDouble()
							val cx = input.qRaw[oCur + 0].toDouble()
							val cy = input.qRaw[oCur + 1].toDouble()
							val cz = input.qRaw[oCur + 2].toDouble()
							val cw = input.qRaw[oCur + 3].toDouble()
							val pn = sqrt(px * px + py * py + pz * pz + pw * pw)
							val cn = sqrt(cx * cx + cy * cy + cz * cz + cw * cw)
							if (pn > 1e-9 && cn > 1e-9) {
								val dotU = abs((px * cx + py * cy + pz * cz + pw * cw) / (pn * cn)).coerceIn(0.0, 1.0)
								uaJumpDeg = 2.0 * acos(dotU) * IkDefaults.RAD_TO_DEG
							}
						}
						if (uaJumpDeg < max(15.0, 0.5 * handJumpDeg)) {
							noisyJumpCount++
						}
					}
				}
			}
			prevValidU = u
			prevQx = ux
			prevQy = uy
			prevQz = uz
			prevQw = uw
		}
		val rotPresent = validCnt > 0 && rotNonIdentCount >= max(10, validCnt / 10)
		val rotNoisy = adjStepCount > 0 && noisyJumpCount > 0.10 * adjStepCount
		val usable = rotPresent && !rotNoisy
		ctrlRotUsableOut[sideS] = usable
		if (!usable) return

		var lastQx = 0.0
		var lastQy = 0.0
		var lastQz = 0.0
		var lastQw = 1.0
		for (u in 0 until nU) {
			val ri = nearIdx[u]
			if (validU[u] && ri < hhr.size && hhr[ri] && ri * 4 + 3 < hr.size) {
				var qx = hr[ri * 4 + 0].toDouble()
				var qy = hr[ri * 4 + 1].toDouble()
				var qz = hr[ri * 4 + 2].toDouble()
				var qw = hr[ri * 4 + 3].toDouble()
				val nm = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
				if (nm.isFinite() && nm > 1e-12) {
					qx /= nm
					qy /= nm
					qz /= nm
					qw /= nm
					if (qx * lastQx + qy * lastQy + qz * lastQz + qw * lastQw < 0.0) {
						qx = -qx
						qy = -qy
						qz = -qz
						qw = -qw
					}
					lastQx = qx
					lastQy = qy
					lastQz = qz
					lastQw = qw
				}
			}
			work4A[u * 4 + 0] = lastQx
			work4A[u * 4 + 1] = lastQy
			work4A[u * 4 + 2] = lastQz
			work4A[u * 4 + 3] = lastQw
		}
		// NLERP-bridge short <= 4-frame invalid/teleport runs matching filtValidU
		var u = 0
		while (u < nU) {
			if (validU[u] || !filtValidU[u]) {
				u++
				continue
			}
			var v = u
			while (v < nU && !validU[v] && filtValidU[v]) v++
			val gapLen = v - u
			if (gapLen > 0 && u > 0 && v < nU) {
				val p0 = (u - 1) * 4
				val p1 = v * 4
				val q0x = work4A[p0 + 0]
				val q0y = work4A[p0 + 1]
				val q0z = work4A[p0 + 2]
				val q0w = work4A[p0 + 3]
				var q1x = work4A[p1 + 0]
				var q1y = work4A[p1 + 1]
				var q1z = work4A[p1 + 2]
				var q1w = work4A[p1 + 3]
				if (q0x * q1x + q0y * q1y + q0z * q1z + q0w * q1w < 0.0) {
					q1x = -q1x
					q1y = -q1y
					q1z = -q1z
					q1w = -q1w
				}
				val invSpan = 1.0 / (gapLen + 1).toDouble()
				for (g in u until v) {
					val alpha = (g - (u - 1)).toDouble() * invSpan
					var qx = q0x + alpha * (q1x - q0x)
					var qy = q0y + alpha * (q1y - q0y)
					var qz = q0z + alpha * (q1z - q0z)
					var qw = q0w + alpha * (q1w - q0w)
					val nm = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
					if (nm > 1e-12) {
						qx /= nm
						qy /= nm
						qz /= nm
						qw /= nm
					}
					work4A[g * 4 + 0] = qx
					work4A[g * 4 + 1] = qy
					work4A[g * 4 + 2] = qz
					work4A[g * 4 + 3] = qw
				}
			}
			u = v
		}
		zeroPhaseFilterChunks(work4A, nU, 4, tU, filtValidU, tauS, scratch, work4B, chunkIn, chunkOut, chunkT, config.pacer)
		for (i in 0 until nU) {
			val o = i * 4
			val nm = sqrt(work4B[o] * work4B[o] + work4B[o + 1] * work4B[o + 1] + work4B[o + 2] * work4B[o + 2] + work4B[o + 3] * work4B[o + 3])
			if (nm > 1e-12) {
				work4B[o] /= nm
				work4B[o + 1] /= nm
				work4B[o + 2] /= nm
				work4B[o + 3] /= nm
			} else {
				work4B[o] = 0.0
				work4B[o + 1] = 0.0
				work4B[o + 2] = 0.0
				work4B[o + 3] = 1.0
			}
		}
		ctrlRotOut[sideS] = copyTrimFloat(work4B, 4, trim, nTrim)
		ctrlNeedResetOut[sideS] = BooleanArray(nTrim) { i ->
			val ri = nearIdx[trim + i]
			if (hnr != null && ri < hnr.size) hnr[ri] else true
		}
	}

	private fun preprocessBodyTrackers(
		input: CaptureInput,
		config: SolveConfig,
		activeSlots: IntArray,
		rawIdxForSlot: IntArray,
		slotHasAccel: BooleanArray,
		nearIdx: IntArray,
		binStart: IntArray,
		binEnd: IntArray,
		gapOk: BooleanArray,
		uninitImuMask: BooleanArray,
		hadGlobalUninit: Boolean,
		tU: DoubleArray,
		dt: Double,
		trim: Int,
		nTrim: Int,
		tauS: Double,
		scratch: IkMath.ZpFilterScratch,
		work4A: DoubleArray,
		work4B: DoubleArray,
		work3A: DoubleArray,
		work3B: DoubleArray,
		work3C: DoubleArray,
		chunkIn: DoubleArray,
		chunkOut: DoubleArray,
		chunkT: DoubleArray,
		qFilt: Array<FloatArray?>,
		aFilt: Array<FloatArray?>,
		wFilt: Array<FloatArray?>,
		alphaFilt: Array<FloatArray?>,
		imuOkOut: Array<BooleanArray?>,
		trackerPosOpt: Array<FloatArray?>,
	) {
		val nU = tU.size
		val okU = BooleanArray(nU)
		val qStride = input.kSlots * 4
		val aStride = input.kSlots * 3
		for (k in activeSlots) {
			config.pacer?.maybeYield(0L)
			val bi = rawIdxForSlot[k]
			val qOkU = BooleanArray(nU)
			for (u in 0 until nU) {
				val ri = nearIdx[u]
				okU[u] = gapOk[u] && !uninitImuMask[ri] && isSlotConnectedRaw(input, ri, bi)
				val qOff = ri * qStride + bi * 4
				var qx = input.qRaw[qOff + 0].toDouble()
				var qy = input.qRaw[qOff + 1].toDouble()
				var qz = input.qRaw[qOff + 2].toDouble()
				var qw = input.qRaw[qOff + 3].toDouble()
				val nm = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
				if (nm.isFinite() && nm > 1e-12) {
					qx /= nm
					qy /= nm
					qz /= nm
					qw /= nm
				} else {
					qx = 0.0
					qy = 0.0
					qz = 0.0
					qw = 1.0
				}
				work4A[u * 4 + 0] = qx
				work4A[u * 4 + 1] = qy
				work4A[u * 4 + 2] = qz
				work4A[u * 4 + 3] = qw
			}
			maskPerSlotStartupIdentityPrefix(work4A, okU, nU, hadGlobalUninit)
			for (u in 0 until nU) {
				qOkU[u] = okU[u]
				if (u > 0) {
					val pOff = (u - 1) * 4
					val cOff = u * 4
					val dotPrev = work4A[pOff + 0] *
						work4A[cOff + 0] +
						work4A[pOff + 1] *
						work4A[cOff + 1] +
						work4A[pOff + 2] *
						work4A[cOff + 2] +
						work4A[pOff + 3] *
						work4A[cOff + 3]
					if (dotPrev < 0.0) {
						work4A[cOff + 0] = -work4A[cOff + 0]
						work4A[cOff + 1] = -work4A[cOff + 1]
						work4A[cOff + 2] = -work4A[cOff + 2]
						work4A[cOff + 3] = -work4A[cOff + 3]
					}
					// Split zero-phase filter chunk on impossible instantaneous >35 deg orientation snaps (>1400 deg/s)
					if (okU[u] && okU[u - 1] && abs(dotPrev) < 0.9537) {
						qOkU[u] = false
					}
				}
			}
			zeroPhaseFilterChunks(work4A, nU, 4, tU, qOkU, tauS, scratch, work4B, chunkIn, chunkOut, chunkT, config.pacer)
			for (u in 0 until nU) {
				val o = u * 4
				val nm = sqrt(work4B[o] * work4B[o] + work4B[o + 1] * work4B[o + 1] + work4B[o + 2] * work4B[o + 2] + work4B[o + 3] * work4B[o + 3])
				if (nm > 1e-12) {
					work4B[o] /= nm
					work4B[o + 1] /= nm
					work4B[o + 2] /= nm
					work4B[o + 3] /= nm
				} else {
					work4B[o] = 0.0
					work4B[o + 1] = 0.0
					work4B[o + 2] = 0.0
					work4B[o + 3] = 1.0
				}
			}
			qFilt[k] = copyTrimFloat(work4B, 4, trim, nTrim)

			omegaWorldFromQuats(work4B, nU, dt, work3A, qOkU)
			zeroPhaseFilterChunks(work3A, nU, 3, tU, qOkU, tauS, scratch, work3B, chunkIn, chunkOut, chunkT, config.pacer)
			wFilt[k] = copyTrimFloat(work3B, 3, trim, nTrim)

			uniformGrad(work3B, nU, 3, dt, work3A, qOkU)
			zeroPhaseFilterChunks(work3A, nU, 3, tU, qOkU, tauS, scratch, work3C, chunkIn, chunkOut, chunkT, config.pacer)
			alphaFilt[k] = copyTrimFloat(work3C, 3, trim, nTrim)

			if (slotHasAccel[k]) {
				var sumSqA = 0.0
				var cntA = 0
				var prevAx = 0.0
				var prevAy = 0.0
				var prevAz = 0.0
				val maxPhysicalAccelMps2 = 35.0
				val maxPhysicalAccelSq = maxPhysicalAccelMps2 * maxPhysicalAccelMps2
				val maxImpulseRejectSq = 80.0 * 80.0
				for (u in 0 until nU) {
					val b0 = binStart[u]
					val b1 = binEnd[u]
					var sx = 0.0
					var sy = 0.0
					var sz = 0.0
					var nClean = 0
					var sxClamped = 0.0
					var syClamped = 0.0
					var szClamped = 0.0
					var nClamped = 0
					for (ri in b0 until b1) {
						val aOff = ri * aStride + bi * 3
						val ax = input.aRaw[aOff + 0].toDouble()
						val ay = input.aRaw[aOff + 1].toDouble()
						val az = input.aRaw[aOff + 2].toDouble()
						if (!ax.isFinite() || !ay.isFinite() || !az.isFinite()) continue
						val magSq = ax * ax + ay * ay + az * az
						if (magSq <= maxPhysicalAccelSq) {
							sx += ax
							sy += ay
							sz += az
							nClean++
						} else if (magSq <= maxImpulseRejectSq) {
							val sc = maxPhysicalAccelMps2 / sqrt(magSq)
							sxClamped += ax * sc
							syClamped += ay * sc
							szClamped += az * sc
							nClamped++
						}
					}
					val fx: Double
					val fy: Double
					val fz: Double
					if (nClean > 0) {
						val invN = 1.0 / nClean.toDouble()
						fx = sx * invN
						fy = sy * invN
						fz = sz * invN
						prevAx = fx
						prevAy = fy
						prevAz = fz
					} else if (nClamped > 0) {
						val invN = 1.0 / nClamped.toDouble()
						fx = sxClamped * invN
						fy = syClamped * invN
						fz = szClamped * invN
						prevAx = fx
						prevAy = fy
						prevAz = fz
					} else {
						// Pure Dirac spike bin (> 80 m/s^2 with zero clean neighbors): hold clean neighbor
						fx = prevAx
						fy = prevAy
						fz = prevAz
					}
					work3A[u * 3 + 0] = fx
					work3A[u * 3 + 1] = fy
					work3A[u * 3 + 2] = fz
					if (okU[u]) {
						sumSqA += fx * fx + fy * fy + fz * fz
						cntA++
					}
				}
				val rmsA = if (cntA > 0) sqrt(sumSqA / cntA.toDouble()) else 0.0
				if (rmsA < 0.01) {
					slotHasAccel[k] = false
					aFilt[k] = null
				} else {
					zeroPhaseFilterChunks(work3A, nU, 3, tU, qOkU, tauS, scratch, work3B, chunkIn, chunkOut, chunkT, config.pacer)
					aFilt[k] = copyTrimFloat(work3B, 3, trim, nTrim)
				}
			}

			val tPos = input.trackerWorldPos
			val hasTPos = input.hasTrackerWorldPos
			if (tPos != null && hasTPos != null && bi < hasTPos.size && hasTPos[bi]) {
				val pStride = input.kSlots * 3
				for (u in 0 until nU) {
					val ri = nearIdx[u]
					val pOff = ri * pStride + bi * 3
					val px = tPos[pOff + 0].toDouble()
					val py = tPos[pOff + 1].toDouble()
					val pz = tPos[pOff + 2].toDouble()
					work3A[u * 3 + 0] = if (px.isFinite()) px else 0.0
					work3A[u * 3 + 1] = if (py.isFinite()) py else 0.0
					work3A[u * 3 + 2] = if (pz.isFinite()) pz else 0.0
				}
				zeroPhaseFilterChunks(work3A, nU, 3, tU, okU, tauS, scratch, work3B, chunkIn, chunkOut, chunkT, config.pacer)
				trackerPosOpt[k] = copyTrimFloat(work3B, 3, trim, nTrim)
			}

			imuOkOut[k] = BooleanArray(nTrim) { qOkU[trim + it] }
		}
	}

	internal fun preprocessCapture(input: CaptureInput, config: SolveConfig): PreprocessedStream? {
		val nRaw = input.nFrames
		if (nRaw < 8) return null
		val t0Raw = input.tSec[0]
		val tEndRaw = input.tSec[nRaw - 1]
		val dur = tEndRaw - t0Raw
		if (!dur.isFinite() || dur < 0.25) return null

		val fsWork = config.fsWork.coerceIn(20.0, 50.0)
		val dt = 1.0 / fsWork
		val nU = max(12, (dur * fsWork).toInt() + 1)
		val tU = DoubleArray(nU) { it * dt }

		// Nearest raw sample index map + bin bounds [binStart[u], binEnd[u]) for anti-aliased 40 Hz resampling
		val nearIdx = IntArray(nU)
		val binStart = IntArray(nU)
		val binEnd = IntArray(nU)
		val gapOk = BooleanArray(nU)
		var rPtr = 0
		var bPtrL = 0
		var bPtrR = 0
		val halfDt = 0.5 * dt
		for (u in 0 until nU) {
			val targetT = t0Raw + tU[u]
			while (rPtr + 1 < nRaw && input.tSec[rPtr + 1] < targetT) rPtr++
			var best = rPtr
			if (rPtr + 1 < nRaw && abs(input.tSec[rPtr + 1] - targetT) < abs(input.tSec[rPtr] - targetT)) {
				best = rPtr + 1
			}
			nearIdx[u] = best
			gapOk[u] = abs(input.tSec[best] - targetT) < GAP_RESET_S
			val tLo = targetT - halfDt
			val tHi = targetT + halfDt
			while (bPtrL < nRaw && input.tSec[bPtrL] < tLo) bPtrL++
			while (bPtrR < nRaw && input.tSec[bPtrR] <= tHi) bPtrR++
			if (bPtrR > bPtrL) {
				binStart[u] = bPtrL
				binEnd[u] = bPtrR
			} else {
				binStart[u] = best
				binEnd[u] = best + 1
			}
		}

		// Determine active canonical slots 0..10
		val kIn = if (input.slotMapping != null) {
			min(input.kSlots, input.slotMapping.size)
		} else {
			min(input.kSlots, MAX_BODY_SLOTS)
		}
		val rawIdxForSlot = IntArray(MAX_BODY_SLOTS) { -1 }
		val slotIsImu = BooleanArray(MAX_BODY_SLOTS) { true }
		val slotHasAccel = BooleanArray(MAX_BODY_SLOTS) { true }
		val activeList = ArrayList<Int>(MAX_BODY_SLOTS)
		for (bi in 0 until kIn) {
			val canSlot = if (input.slotMapping != null && bi < input.slotMapping.size) {
				input.slotMapping[bi]
			} else {
				bi
			}
			if (canSlot !in 0 until MAX_BODY_SLOTS) continue
			if (rawIdxForSlot[canSlot] >= 0) continue
			var connCnt = 0
			for (u in 0 until nU) {
				if (isSlotConnectedRaw(input, nearIdx[u], bi)) connCnt++
			}
			if (connCnt.toDouble() / nU.toDouble() > 0.5) {
				rawIdxForSlot[canSlot] = bi
				val imuFlag = if (input.isImu != null && bi < input.isImu.size) input.isImu[bi] else true
				val accFlag = if (input.hasAcceleration != null && bi < input.hasAcceleration.size) input.hasAcceleration[bi] else true
				slotIsImu[canSlot] = imuFlag
				slotHasAccel[canSlot] = imuFlag && accFlag
				activeList.add(canSlot)
			}
		}
		activeList.sort()
		val activeSlots = activeList.toIntArray()
		if (activeSlots.isEmpty()) return null

		val fcEff = min(FC_WORK_HZ, 0.45 * fsWork)
		val tauS = 1.0 / (2.0 * PI * fcEff)
		val scratch = IkMath.ZpFilterScratch()
		val work4A = DoubleArray(nU * 4)
		val work4B = DoubleArray(nU * 4)
		val work3A = DoubleArray(nU * 3)
		val work3B = DoubleArray(nU * 3)
		val work3C = DoubleArray(nU * 3)
		val chunkIn = DoubleArray(nU * 4)
		val chunkOut = DoubleArray(nU * 4)
		val chunkT = DoubleArray(nU)

		// Boundary trim (0.4 s) matching proto.py
		val rawTrim = min(16, nU / 10)
		val trim = if (nU - 2 * rawTrim >= 20) rawTrim else 0
		val nTrim = nU - 2 * trim
		val tTrim = DoubleArray(nTrim) { tU[trim + it] - tU[trim] }

		// 0. Guard startup (0,0,0) HMD / identity-IMU connect prefixes, stitch pure vertical Guardian steps,
		// and split true mid-capture multi-body splice breaks.
		val maxHmdNorm = computeMaxHmdNorm(input)
		val uninitImuMask = buildStartupUninitializedImuMask(input, activeSlots, rawIdxForSlot, maxHmdNorm)
		var hadGlobalUninit = false
		for (ri in 0 until nRaw) {
			if (uninitImuMask[ri]) {
				hadGlobalUninit = true
				break
			}
		}
		val yStepCorr = DoubleArray(nRaw)
		val spliceBreaksList = detectHmdStepAndSpliceBreaks(
			input = input,
			activeSlots = activeSlots,
			rawIdxForSlot = rawIdxForSlot,
			nearIdx = nearIdx,
			tU = tU,
			trim = trim,
			maxHmdNorm = maxHmdNorm,
			uninitImuMask = uninitImuMask,
			gapOk = gapOk,
			yStepCorr = yStepCorr,
		)

		// 1. HMD pose & kinematics
		val hmdOkU = BooleanArray(nU)
		for (u in 0 until nU) {
			val ri = nearIdx[u]
			val hmdValid = !isHmdFrameUninitialized(input, ri, maxHmdNorm)
			val px = input.hmdPos[ri * 3 + 0].toDouble()
			val py = input.hmdPos[ri * 3 + 1].toDouble() - yStepCorr[ri]
			val pz = input.hmdPos[ri * 3 + 2].toDouble()
			hmdOkU[u] = gapOk[u] && hmdValid
			work3A[u * 3 + 0] = if (hmdValid) px else 0.0
			work3A[u * 3 + 1] = if (hmdValid) py else 0.0
			work3A[u * 3 + 2] = if (hmdValid) pz else 0.0
		}
		zeroPhaseFilterChunks(work3A, nU, 3, tU, hmdOkU, tauS, scratch, work3B, chunkIn, chunkOut, chunkT, config.pacer)
		val hmdPosOut = copyTrimFloat(work3B, 3, trim, nTrim)

		uniformGrad(work3B, nU, 3, dt, work3A, hmdOkU)
		zeroPhaseFilterChunks(work3A, nU, 3, tU, hmdOkU, tauS, scratch, work3C, chunkIn, chunkOut, chunkT, config.pacer)
		val hmdVelOut = copyTrimFloat(work3C, 3, trim, nTrim)

		uniformGrad(work3C, nU, 3, dt, work3A, hmdOkU)
		zeroPhaseFilterChunks(work3A, nU, 3, tU, hmdOkU, tauS, scratch, work3B, chunkIn, chunkOut, chunkT, config.pacer)
		val hmdAccOut = copyTrimFloat(work3B, 3, trim, nTrim)

		// HMD orientation
		for (u in 0 until nU) {
			val ri = nearIdx[u]
			var qx = input.hmdRot[ri * 4 + 0].toDouble()
			var qy = input.hmdRot[ri * 4 + 1].toDouble()
			var qz = input.hmdRot[ri * 4 + 2].toDouble()
			var qw = input.hmdRot[ri * 4 + 3].toDouble()
			val nm = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
			if (nm.isFinite() && nm > 1e-12) {
				qx /= nm
				qy /= nm
				qz /= nm
				qw /= nm
			} else {
				qx = 0.0
				qy = 0.0
				qz = 0.0
				qw = 1.0
			}
			if (u > 0) {
				val pOff = (u - 1) * 4
				if (work4A[pOff] * qx + work4A[pOff + 1] * qy + work4A[pOff + 2] * qz + work4A[pOff + 3] * qw < 0.0) {
					qx = -qx
					qy = -qy
					qz = -qz
					qw = -qw
				}
			}
			work4A[u * 4 + 0] = qx
			work4A[u * 4 + 1] = qy
			work4A[u * 4 + 2] = qz
			work4A[u * 4 + 3] = qw
		}
		zeroPhaseFilterChunks(work4A, nU, 4, tU, hmdOkU, tauS, scratch, work4B, chunkIn, chunkOut, chunkT, config.pacer)
		for (u in 0 until nU) {
			val o = u * 4
			val nm = sqrt(work4B[o] * work4B[o] + work4B[o + 1] * work4B[o + 1] + work4B[o + 2] * work4B[o + 2] + work4B[o + 3] * work4B[o + 3])
			if (nm > 1e-12) {
				work4B[o] /= nm
				work4B[o + 1] /= nm
				work4B[o + 2] /= nm
				work4B[o + 3] /= nm
			} else {
				work4B[o] = 0.0
				work4B[o + 1] = 0.0
				work4B[o + 2] = 0.0
				work4B[o + 3] = 1.0
			}
		}
		val hmdQuatOut = copyTrimFloat(work4B, 4, trim, nTrim)

		omegaWorldFromQuats(work4B, nU, dt, work3A, hmdOkU)
		zeroPhaseFilterChunks(work3A, nU, 3, tU, hmdOkU, tauS, scratch, work3B, chunkIn, chunkOut, chunkT, config.pacer)
		val hmdWOut = copyTrimFloat(work3B, 3, trim, nTrim)

		uniformGrad(work3B, nU, 3, dt, work3A, hmdOkU)
		zeroPhaseFilterChunks(work3A, nU, 3, tU, hmdOkU, tauS, scratch, work3C, chunkIn, chunkOut, chunkT, config.pacer)
		val hmdAlphaOut = copyTrimFloat(work3C, 3, trim, nTrim)
		val hmdOkOut = BooleanArray(nTrim) { hmdOkU[trim + it] }

		// 2. Controllers with G1 bit-identical freeze, G2 jump despiker & optional hand-rotation filtering
		val ctrlPosOut = arrayOfNulls<FloatArray>(2)
		val ctrlAccOut = arrayOfNulls<FloatArray>(2)
		val ctrlValidOut = Array(2) { BooleanArray(nTrim) }
		val hasHandRotInput = input.hasHandRotL != null || input.hasHandRotR != null
		val ctrlRotOut = arrayOfNulls<FloatArray>(2)
		val ctrlNeedResetOut = arrayOfNulls<BooleanArray>(2)
		val ctrlRotUsableOut = BooleanArray(2)
		val hasHands = arrayOf(input.hasHandL, input.hasHandR)
		val handPoss = arrayOf(input.handPosL, input.handPosR)
		val hasHandRots = arrayOf(input.hasHandRotL, input.hasHandRotR)
		val handRots = arrayOf(input.handRotL, input.handRotR)
		val handNeedRsts = arrayOf(input.handNeedResetL, input.handNeedResetR)
		val validU = BooleanArray(nU)
		val filtValidU = BooleanArray(nU)
		val coresetValidU = BooleanArray(nU)
		for (s in 0 until 2) {
			val hh = hasHands[s] ?: continue
			val hp = handPoss[s] ?: continue
			if (!prepCtrlPos(
					tRaw = input.tSec,
					tU = tU,
					nearIdx = nearIdx,
					gapOk = gapOk,
					yStepCorr = yStepCorr,
					hh = hh,
					hp = hp,
					hmdPosRaw = input.hmdPos,
					hmdPosTrim = hmdPosOut,
					trim = trim,
					nTrim = nTrim,
					fsWork = fsWork,
					work3A = work3A,
					validU = validU,
					filtValidU = filtValidU,
					coresetValidU = coresetValidU,
				)
			) {
				continue
			}
			zeroPhaseFilterChunks(work3A, nU, 3, tU, filtValidU, tauS, scratch, work3B, chunkIn, chunkOut, chunkT, config.pacer)
			ctrlPosOut[s] = copyTrimFloat(work3B, 3, trim, nTrim)

			uniformGrad(work3B, nU, 3, dt, work3A, filtValidU)
			zeroPhaseFilterChunks(work3A, nU, 3, tU, filtValidU, tauS, scratch, work3C, chunkIn, chunkOut, chunkT, config.pacer)
			uniformGrad(work3C, nU, 3, dt, work3A, filtValidU)
			zeroPhaseFilterChunks(work3A, nU, 3, tU, filtValidU, tauS, scratch, work3B, chunkIn, chunkOut, chunkT, config.pacer)
			ctrlAccOut[s] = copyTrimFloat(work3B, 3, trim, nTrim)

			for (i in 0 until nTrim) ctrlValidOut[s][i] = coresetValidU[trim + i]

			val hhr = hasHandRots[s]
			val hr = handRots[s]
			if (hasHandRotInput && hhr != null && hr != null) {
				preprocessControllerHandRot(
					input = input,
					config = config,
					sideS = s,
					rawIdxForSlot = rawIdxForSlot,
					nearIdx = nearIdx,
					tU = tU,
					validU = validU,
					filtValidU = filtValidU,
					hhr = hhr,
					hr = hr,
					hnr = handNeedRsts[s],
					trim = trim,
					nTrim = nTrim,
					tauS = tauS,
					scratch = scratch,
					work4A = work4A,
					work4B = work4B,
					chunkIn = chunkIn,
					chunkOut = chunkOut,
					chunkT = chunkT,
					ctrlRotOut = ctrlRotOut,
					ctrlNeedResetOut = ctrlNeedResetOut,
					ctrlRotUsableOut = ctrlRotUsableOut,
				)
			}
		}

		// 3. Active body trackers (streamed one tracker at a time reusing single-tracker scratch!)
		val qFilt = arrayOfNulls<FloatArray>(MAX_BODY_SLOTS)
		val aFilt = arrayOfNulls<FloatArray>(MAX_BODY_SLOTS)
		val wFilt = arrayOfNulls<FloatArray>(MAX_BODY_SLOTS)
		val alphaFilt = arrayOfNulls<FloatArray>(MAX_BODY_SLOTS)
		val imuOkOut = arrayOfNulls<BooleanArray>(MAX_BODY_SLOTS)
		val trackerPosOpt = arrayOfNulls<FloatArray>(MAX_BODY_SLOTS)
		preprocessBodyTrackers(
			input = input,
			config = config,
			activeSlots = activeSlots,
			rawIdxForSlot = rawIdxForSlot,
			slotHasAccel = slotHasAccel,
			nearIdx = nearIdx,
			binStart = binStart,
			binEnd = binEnd,
			gapOk = gapOk,
			uninitImuMask = uninitImuMask,
			hadGlobalUninit = hadGlobalUninit,
			tU = tU,
			dt = dt,
			trim = trim,
			nTrim = nTrim,
			tauS = tauS,
			scratch = scratch,
			work4A = work4A,
			work4B = work4B,
			work3A = work3A,
			work3B = work3B,
			work3C = work3C,
			chunkIn = chunkIn,
			chunkOut = chunkOut,
			chunkT = chunkT,
			qFilt = qFilt,
			aFilt = aFilt,
			wFilt = wFilt,
			alphaFilt = alphaFilt,
			imuOkOut = imuOkOut,
			trackerPosOpt = trackerPosOpt,
		)

		val armsModesOut = Array(MAX_BODY_SLOTS) { k ->
			val bi = rawIdxForSlot[k]
			val arr = input.armsResetModes
			if (bi >= 0 && arr != null && bi < arr.size) arr[bi] else ArmsResetModes.BACK
		}

		return PreprocessedStream(
			fs = fsWork,
			dt = dt,
			n = nTrim,
			tSec = tTrim,
			activeSlots = activeSlots,
			rawIdxForSlot = rawIdxForSlot,
			slotIsImu = slotIsImu,
			slotHasAccel = slotHasAccel,
			hmdPos = hmdPosOut,
			hmdVel = hmdVelOut,
			hmdAcc = hmdAccOut,
			hmdQuat = hmdQuatOut,
			hmdW = hmdWOut,
			hmdAlpha = hmdAlphaOut,
			hmdOk = hmdOkOut,
			ctrlPos = ctrlPosOut,
			ctrlAcc = ctrlAccOut,
			ctrlValid = ctrlValidOut,
			hasHandRotInput = hasHandRotInput,
			ctrlRot = ctrlRotOut,
			ctrlNeedReset = ctrlNeedResetOut,
			ctrlRotUsable = ctrlRotUsableOut,
			qFilt = qFilt,
			aFilt = aFilt,
			wFilt = wFilt,
			alphaFilt = alphaFilt,
			imuOk = imuOkOut,
			trackerPosOpt = trackerPosOpt,
			armsResetModes = armsModesOut,
			spliceBreakTimes = DoubleArray(spliceBreaksList.size) { spliceBreaksList[it] },
		)
	}

	// -----------------------------------------------------------------------
	// Pairwise 6-DoF joint-center accel coupling fit (shared by Stage 0/1B/1C)
	// -----------------------------------------------------------------------

	private class PairFitResult(
		val err: Double,
		val psi: Double,
		val ui: DoubleArray,
		val uj: DoubleArray,
	)

	private class PairFitScratch {
		val h6 = DoubleArray(36)
		val l6 = DoubleArray(36)
		val g6 = DoubleArray(6)
		val u6 = DoubleArray(6)
		val bestU = DoubleArray(6)
		val ktkI = DoubleArray(9)
		val ktkJ = DoubleArray(9)
		val ry = DoubleArray(9)
	}

	private fun fillPairFitKtk(
		ki: DoubleArray,
		kj: DoubleArray,
		m: Int,
		zeroKj: Boolean,
		rDiag: Double,
		weights: DoubleArray?,
		ktkI: DoubleArray,
		ktkJ: DoubleArray,
	) {
		ktkI.fill(0.0)
		ktkJ.fill(0.0)
		ktkI[0] = rDiag
		ktkI[4] = rDiag
		ktkI[8] = rDiag
		ktkJ[0] = rDiag
		ktkJ[4] = rDiag
		ktkJ[8] = rDiag
		for (t in 0 until m) {
			val wt = weights?.get(t) ?: 1.0
			val o = t * 9
			for (r in 0 until 3) {
				val k0 = ki[o + r * 3 + 0]
				val k1 = ki[o + r * 3 + 1]
				val k2 = ki[o + r * 3 + 2]
				ktkI[0] += wt * k0 * k0
				ktkI[1] += wt * k0 * k1
				ktkI[2] += wt * k0 * k2
				ktkI[4] += wt * k1 * k1
				ktkI[5] += wt * k1 * k2
				ktkI[8] += wt * k2 * k2
			}
			if (!zeroKj) {
				for (r in 0 until 3) {
					val k0 = kj[o + r * 3 + 0]
					val k1 = kj[o + r * 3 + 1]
					val k2 = kj[o + r * 3 + 2]
					ktkJ[0] += wt * k0 * k0
					ktkJ[1] += wt * k0 * k1
					ktkJ[2] += wt * k0 * k2
					ktkJ[4] += wt * k1 * k1
					ktkJ[5] += wt * k1 * k2
					ktkJ[8] += wt * k2 * k2
				}
			}
		}
		ktkI[3] = ktkI[1]
		ktkI[6] = ktkI[2]
		ktkI[7] = ktkI[5]
		ktkJ[3] = ktkJ[1]
		ktkJ[6] = ktkJ[2]
		ktkJ[7] = ktkJ[5]
	}

	private fun solvePairFitWeightedAtYaw(
		ai: DoubleArray,
		ki: DoubleArray,
		aj: DoubleArray,
		kj: DoubleArray,
		m: Int,
		zeroKj: Boolean,
		rDiag: Double,
		uCap: Double,
		robustCauchy: Boolean,
		cauchyC2: Double,
		psi: Double,
		weights: DoubleArray?,
		updateKtk: Boolean,
		sc: PairFitScratch,
	): Double {
		val ktkI = sc.ktkI
		val ktkJ = sc.ktkJ
		if (updateKtk) fillPairFitKtk(ki, kj, m, zeroKj, rDiag, weights, ktkI, ktkJ)
		val h6 = sc.h6
		val l6 = sc.l6
		val g6 = sc.g6
		val u6 = sc.u6
		val cp = cos(psi)
		val sp = sin(psi)
		h6.fill(0.0)
		g6.fill(0.0)
		for (r in 0 until 3) {
			for (c in 0 until 3) {
				h6[r * 6 + c] = ktkI[r * 3 + c]
				h6[(r + 3) * 6 + (c + 3)] = ktkJ[r * 3 + c]
			}
		}
		for (t in 0 until m) {
			val wt = weights?.get(t) ?: 1.0
			val ao = t * 3
			val ko = t * 9
			val aj0 = aj[ao + 0]
			val aj1 = aj[ao + 1]
			val aj2 = aj[ao + 2]
			val ajr0 = cp * aj0 + sp * aj2
			val ajr1 = aj1
			val ajr2 = -sp * aj0 + cp * aj2
			val d0 = (ajr0 - ai[ao + 0]) * wt
			val d1 = (ajr1 - ai[ao + 1]) * wt
			val d2 = (ajr2 - ai[ao + 2]) * wt

			val ki00 = ki[ko + 0]
			val ki01 = ki[ko + 1]
			val ki02 = ki[ko + 2]
			val ki10 = ki[ko + 3]
			val ki11 = ki[ko + 4]
			val ki12 = ki[ko + 5]
			val ki20 = ki[ko + 6]
			val ki21 = ki[ko + 7]
			val ki22 = ki[ko + 8]

			g6[0] += ki00 * d0 + ki10 * d1 + ki20 * d2
			g6[1] += ki01 * d0 + ki11 * d1 + ki21 * d2
			g6[2] += ki02 * d0 + ki12 * d1 + ki22 * d2

			if (!zeroKj) {
				// Kj_r = R_y(psi) * Kj
				val kj00 = cp * kj[ko + 0] + sp * kj[ko + 6]
				val kj01 = cp * kj[ko + 1] + sp * kj[ko + 7]
				val kj02 = cp * kj[ko + 2] + sp * kj[ko + 8]
				val kj10 = kj[ko + 3]
				val kj11 = kj[ko + 4]
				val kj12 = kj[ko + 5]
				val kj20 = -sp * kj[ko + 0] + cp * kj[ko + 6]
				val kj21 = -sp * kj[ko + 1] + cp * kj[ko + 7]
				val kj22 = -sp * kj[ko + 2] + cp * kj[ko + 8]

				g6[3] -= kj00 * d0 + kj10 * d1 + kj20 * d2
				g6[4] -= kj01 * d0 + kj11 * d1 + kj21 * d2
				g6[5] -= kj02 * d0 + kj12 * d1 + kj22 * d2

				// C = -Ki^T * Kj_r
				h6[0 * 6 + 3] -= wt * (ki00 * kj00 + ki10 * kj10 + ki20 * kj20)
				h6[0 * 6 + 4] -= wt * (ki00 * kj01 + ki10 * kj11 + ki20 * kj21)
				h6[0 * 6 + 5] -= wt * (ki00 * kj02 + ki10 * kj12 + ki20 * kj22)
				h6[1 * 6 + 3] -= wt * (ki01 * kj00 + ki11 * kj10 + ki21 * kj20)
				h6[1 * 6 + 4] -= wt * (ki01 * kj01 + ki11 * kj11 + ki21 * kj21)
				h6[1 * 6 + 5] -= wt * (ki01 * kj02 + ki11 * kj12 + ki21 * kj22)
				h6[2 * 6 + 3] -= wt * (ki02 * kj00 + ki12 * kj10 + ki22 * kj20)
				h6[2 * 6 + 4] -= wt * (ki02 * kj01 + ki12 * kj11 + ki22 * kj21)
				h6[2 * 6 + 5] -= wt * (ki02 * kj02 + ki12 * kj12 + ki22 * kj22)
			}
		}
		for (r in 0 until 3) {
			for (c in 0 until 3) {
				h6[(c + 3) * 6 + r] = h6[r * 6 + (c + 3)]
			}
		}
		val ok = if (zeroKj) {
			val ok3 = IkMath.solveSpdCholeskyInPlace(3, ktkI, g6, u6, l6, regEps = 1e-12)
			u6[3] = 0.0
			u6[4] = 0.0
			u6[5] = 0.0
			ok3
		} else {
			IkMath.solveSpdCholeskyInPlace(6, h6, g6, u6, l6, regEps = 1e-12)
		}
		if (!ok) return 1e18
		for (c in 0 until 6) u6[c] = u6[c].coerceIn(-uCap, uCap)

		var sumLoss = 0.0
		val u0 = u6[0]
		val u1 = u6[1]
		val u2 = u6[2]
		val u3 = u6[3]
		val u4 = u6[4]
		val u5 = u6[5]
		for (t in 0 until m) {
			val ao = t * 3
			val ko = t * 9
			var r0 = ai[ao + 0] + ki[ko + 0] * u0 + ki[ko + 1] * u1 + ki[ko + 2] * u2
			var r1 = ai[ao + 1] + ki[ko + 3] * u0 + ki[ko + 4] * u1 + ki[ko + 5] * u2
			var r2 = ai[ao + 2] + ki[ko + 6] * u0 + ki[ko + 7] * u1 + ki[ko + 8] * u2
			val aj0 = aj[ao + 0] + if (zeroKj) 0.0 else (kj[ko + 0] * u3 + kj[ko + 1] * u4 + kj[ko + 2] * u5)
			val aj1 = aj[ao + 1] + if (zeroKj) 0.0 else (kj[ko + 3] * u3 + kj[ko + 4] * u4 + kj[ko + 5] * u5)
			val aj2 = aj[ao + 2] + if (zeroKj) 0.0 else (kj[ko + 6] * u3 + kj[ko + 7] * u4 + kj[ko + 8] * u5)
			r0 -= (cp * aj0 + sp * aj2)
			r1 -= aj1
			r2 -= (-sp * aj0 + cp * aj2)
			val r2t = r0 * r0 + r1 * r1 + r2 * r2
			sumLoss += if (robustCauchy) cauchyC2 * ln1p(r2t / cauchyC2) else r2t
		}
		return sumLoss / m.toDouble()
	}

	private fun pairAccelFitFast(
		ai: DoubleArray, // m * 3
		ki: DoubleArray, // m * 9
		aj: DoubleArray, // m * 3
		kj: DoubleArray, // m * 9 (may be empty if zeroK_j = true)
		m: Int,
		zeroKj: Boolean = false,
		nYaw: Int = 12,
		ridge: Double = 0.05,
		uCap: Double = 0.45,
		sc: PairFitScratch,
		robustCauchy: Boolean = false,
	): PairFitResult {
		if (m <= 0) return PairFitResult(1e9, 0.0, DoubleArray(3), DoubleArray(3))
		val wFrame = if (robustCauchy) DoubleArray(m) { 1.0 } else null
		var cauchyC2Init = 0.0
		if (robustCauchy && wFrame != null) {
			val normMax = DoubleArray(m)
			for (t in 0 until m) {
				val ao = t * 3
				val ni = sqrt(ai[ao] * ai[ao] + ai[ao + 1] * ai[ao + 1] + ai[ao + 2] * ai[ao + 2])
				val nj = sqrt(aj[ao] * aj[ao] + aj[ao + 1] * aj[ao + 1] + aj[ao + 2] * aj[ao + 2])
				normMax[t] = max(ni, nj)
			}
			val sorted = normMax.copyOf()
			IkMath.sortInPlace(sorted, m)
			val p75 = IkMath.percentileSorted(sorted, m, 75.0)
			val cap = max(2.5, 2.5 * p75)
			val cCauchy = max(0.35, 1.0 * p75)
			cauchyC2Init = cCauchy * cCauchy
			for (t in 0 until m) {
				val nm = normMax[t]
				if (nm > cap) {
					val r = cap / nm
					wFrame[t] = r * r
				}
			}
		}
		val cauchyC2 = cauchyC2Init
		val rDiag = ridge * m
		fillPairFitKtk(ki, kj, m, zeroKj, rDiag, wFrame, sc.ktkI, sc.ktkJ)

		var bestE = 1e18
		var bestPsi = 0.0
		val bestU = sc.bestU
		bestU.fill(0.0)
		val u6 = sc.u6

		for (g in 0 until nYaw) {
			val psi = -PI + 2.0 * PI * g.toDouble() / nYaw.toDouble()
			val e = solvePairFitWeightedAtYaw(
				ai,
				ki,
				aj,
				kj,
				m,
				zeroKj,
				rDiag,
				uCap,
				robustCauchy,
				cauchyC2,
				psi,
				wFrame,
				updateKtk = false,
				sc = sc,
			)
			if (e < bestE) {
				bestE = e
				bestPsi = psi
				System.arraycopy(u6, 0, bestU, 0, 6)
			}
		}
		val basePsi = bestPsi
		for (stepIdx in 0 until 4) {
			val dPsi = when (stepIdx) {
				0 -> -0.13
				1 -> 0.13
				2 -> -0.05
				else -> 0.05
			}
			val psi = IkMath.wrapRad(basePsi + dPsi)
			val e = solvePairFitWeightedAtYaw(
				ai,
				ki,
				aj,
				kj,
				m,
				zeroKj,
				rDiag,
				uCap,
				robustCauchy,
				cauchyC2,
				psi,
				wFrame,
				updateKtk = false,
				sc = sc,
			)
			if (e < bestE) {
				bestE = e
				bestPsi = psi
				System.arraycopy(u6, 0, bestU, 0, 6)
			}
		}

		// 2-iteration Cauchy IRLS refinement at bestPsi so transient single-tracker impulses/belly-pinches cannot bias u or err
		if (robustCauchy && bestE < 1e17) {
			val wIrls = DoubleArray(m) { 1.0 }
			val cp = cos(bestPsi)
			val sp = sin(bestPsi)
			for (it in 0 until 2) {
				val u0 = bestU[0]
				val u1 = bestU[1]
				val u2 = bestU[2]
				val u3 = bestU[3]
				val u4 = bestU[4]
				val u5 = bestU[5]
				for (t in 0 until m) {
					val ao = t * 3
					val ko = t * 9
					var r0 = ai[ao + 0] + ki[ko + 0] * u0 + ki[ko + 1] * u1 + ki[ko + 2] * u2
					var r1 = ai[ao + 1] + ki[ko + 3] * u0 + ki[ko + 4] * u1 + ki[ko + 5] * u2
					var r2 = ai[ao + 2] + ki[ko + 6] * u0 + ki[ko + 7] * u1 + ki[ko + 8] * u2
					val aj0 = aj[ao + 0] + if (zeroKj) 0.0 else (kj[ko + 0] * u3 + kj[ko + 1] * u4 + kj[ko + 2] * u5)
					val aj1 = aj[ao + 1] + if (zeroKj) 0.0 else (kj[ko + 3] * u3 + kj[ko + 4] * u4 + kj[ko + 5] * u5)
					val aj2 = aj[ao + 2] + if (zeroKj) 0.0 else (kj[ko + 6] * u3 + kj[ko + 7] * u4 + kj[ko + 8] * u5)
					r0 -= (cp * aj0 + sp * aj2)
					r1 -= aj1
					r2 -= (-sp * aj0 + cp * aj2)
					val r2t = r0 * r0 + r1 * r1 + r2 * r2
					wIrls[t] = 1.0 / (1.0 + r2t / cauchyC2)
				}
				val eRef = solvePairFitWeightedAtYaw(
					ai,
					ki,
					aj,
					kj,
					m,
					zeroKj,
					rDiag,
					uCap,
					robustCauchy,
					cauchyC2,
					bestPsi,
					wIrls,
					updateKtk = true,
					sc = sc,
				)
				if (eRef < bestE) {
					bestE = eRef
					System.arraycopy(u6, 0, bestU, 0, 6)
				}
			}
		}

		return PairFitResult(
			err = bestE,
			psi = bestPsi,
			ui = doubleArrayOf(bestU[0], bestU[1], bestU[2]),
			uj = doubleArrayOf(bestU[3], bestU[4], bestU[5]),
		)
	}

	private fun sliceSlotMatricesAndK(
		proc: PreprocessedStream,
		slot: Int,
		sel: IntArray,
		rRaw0: DoubleArray?, // if non-null, computes R_tilde = R_raw * R_raw0^T and K_tilde
		outR: DoubleArray, // sel.size * 9
		outK: DoubleArray, // sel.size * 9
		outA: DoubleArray?, // sel.size * 3 (optional)
	) {
		val qArr = proc.qFilt[slot]!!
		val wArr = proc.wFilt[slot]!!
		val alArr = proc.alphaFilt[slot]!!
		val aArr = proc.aFilt[slot]
		val rTmp = DoubleArray(9)
		for (si in sel.indices) {
			val i = sel[si]
			val qOff = i * 4
			IkMath.quatToMat3(
				qArr[qOff + 0].toDouble(),
				qArr[qOff + 1].toDouble(),
				qArr[qOff + 2].toDouble(),
				qArr[qOff + 3].toDouble(),
				rTmp,
				0,
			)
			val ro = si * 9
			if (rRaw0 != null) {
				IkMath.mat3MulTransB(rTmp, 0, rRaw0, 0, outR, ro)
			} else {
				System.arraycopy(rTmp, 0, outR, ro, 9)
			}
			val wOff = i * 3
			buildKWorldOnMat3(
				outR,
				ro,
				wArr[wOff + 0].toDouble(),
				wArr[wOff + 1].toDouble(),
				wArr[wOff + 2].toDouble(),
				alArr[wOff + 0].toDouble(),
				alArr[wOff + 1].toDouble(),
				alArr[wOff + 2].toDouble(),
				outK,
				ro,
			)
			if (outA != null) {
				val ao = si * 3
				if (aArr != null) {
					outA[ao + 0] = aArr[wOff + 0].toDouble()
					outA[ao + 1] = aArr[wOff + 1].toDouble()
					outA[ao + 2] = aArr[wOff + 2].toDouble()
				} else {
					outA[ao + 0] = 0.0
					outA[ao + 1] = 0.0
					outA[ao + 2] = 0.0
				}
			}
		}
	}

	private fun sliceHmdKAndA(
		proc: PreprocessedStream,
		sel: IntArray,
		outR: DoubleArray,
		outK: DoubleArray,
		outA: DoubleArray,
	) {
		for (si in sel.indices) {
			val i = sel[si]
			val qOff = i * 4
			val ro = si * 9
			IkMath.quatToMat3(
				proc.hmdQuat[qOff + 0].toDouble(),
				proc.hmdQuat[qOff + 1].toDouble(),
				proc.hmdQuat[qOff + 2].toDouble(),
				proc.hmdQuat[qOff + 3].toDouble(),
				outR,
				ro,
			)
			val wOff = i * 3
			buildKWorldOnMat3(
				outR,
				ro,
				proc.hmdW[wOff + 0].toDouble(),
				proc.hmdW[wOff + 1].toDouble(),
				proc.hmdW[wOff + 2].toDouble(),
				proc.hmdAlpha[wOff + 0].toDouble(),
				proc.hmdAlpha[wOff + 1].toDouble(),
				proc.hmdAlpha[wOff + 2].toDouble(),
				outK,
				ro,
			)
			outA[si * 3 + 0] = proc.hmdAcc[wOff + 0].toDouble()
			outA[si * 3 + 1] = proc.hmdAcc[wOff + 1].toDouble()
			outA[si * 3 + 2] = proc.hmdAcc[wOff + 2].toDouble()
		}
	}

	private fun selectExcitedIndices(exc: DoubleArray, thresh: Double, minCount: Int, maxCount: Int, fallbackTop: Int): IntArray {
		val n = exc.size
		if (n == 0) return IntArray(0)
		var cnt = 0
		for (i in 0 until n) if (exc[i] > thresh) cnt++
		if (cnt < minCount) {
			val take = min(fallbackTop, n)
			val order = IntArray(n) { it }
			// Partial sort / simple sort by exc descending (n <= 12000; quick primitive indices)
			val sortedIdx = order.sortedBy { exc[it] }
			val out = IntArray(take) { sortedIdx[n - take + it] }
			out.sort()
			return out
		}
		val rawSel = IntArray(cnt)
		var p = 0
		for (i in 0 until n) if (exc[i] > thresh) rawSel[p++] = i
		if (cnt <= maxCount) return rawSel
		return IntArray(maxCount) { j ->
			val pos = if (maxCount > 1) ((j.toLong() * (cnt - 1).toLong()) / (maxCount - 1).toLong()).toInt() else 0
			rawSel[pos]
		}
	}

	// -----------------------------------------------------------------------
	// Stage 0: O_24 Accel Polarity Verification via Iterative Sparse Peeling
	// -----------------------------------------------------------------------

	private class PolarityReport(
		val o24Idx: IntArray,
		var faults: List<AccelPolarityFault>,
		val quarantinedForSolver: BooleanArray, // true if excluded from Stage 1/3 zpSVF4
		val faultDetectedMask: Int, // bitmask of ALL slots with hardware polarity faults (for OTPE/UI)
	)

	private fun detectAndHandleAccelPolarity(
		proc: PreprocessedStream,
		mode: String,
		pacer: CooperativePacer?,
	): PolarityReport {
		val o24Idx = IntArray(MAX_BODY_SLOTS)
		val quarantined = BooleanArray(MAX_BODY_SLOTS)
		val faults = ArrayList<AccelPolarityFault>()
		val imuAccelSlots = proc.activeSlots.filter { proc.slotIsImu[it] && proc.slotHasAccel[it] && proc.aFilt[it] != null }
		if (mode == "off" || imuAccelSlots.size < 2) {
			return PolarityReport(o24Idx, faults, quarantined, 0)
		}

		// Select up to 220 excited frames across IMU-accel slots + HMD
		val n = proc.n
		val exc = DoubleArray(n)
		val tmpMed = DoubleArray(imuAccelSlots.size)
		for (i in 0 until n) {
			for (idx in imuAccelSlots.indices) {
				val aArr = proc.aFilt[imuAccelSlots[idx]]!!
				val ax = aArr[i * 3 + 0].toDouble()
				val ay = aArr[i * 3 + 1].toDouble()
				val az = aArr[i * 3 + 2].toDouble()
				tmpMed[idx] = sqrt(ax * ax + ay * ay + az * az)
			}
			val medA = IkMath.medianInPlace(tmpMed, imuAccelSlots.size)
			val hx = proc.hmdAcc[i * 3 + 0].toDouble()
			val hy = proc.hmdAcc[i * 3 + 1].toDouble()
			val hz = proc.hmdAcc[i * 3 + 2].toDouble()
			exc[i] = max(medA, sqrt(hx * hx + hy * hy + hz * hz))
		}
		val sel = selectExcitedIndices(exc, thresh = 0.35, minCount = 30, maxCount = 220, fallbackTop = 120)
		val m = sel.size
		if (m < 10) return PolarityReport(o24Idx, faults, quarantined, 0)

		val rHmdSel = DoubleArray(m * 9)
		val kHmdSel = DoubleArray(m * 9)
		val aHmdSel = DoubleArray(m * 3)
		sliceHmdKAndA(proc, sel, rHmdSel, kHmdSel, aHmdSel)

		val rSel = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
		val kSel = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
		val aSel = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
		val aPcbSel = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
		val rmsA = DoubleArray(MAX_BODY_SLOTS)
		val v3 = DoubleArray(3)
		for (k in imuAccelSlots) {
			val rk = DoubleArray(m * 9)
			val kk = DoubleArray(m * 9)
			val ak = DoubleArray(m * 3)
			sliceSlotMatricesAndK(proc, k, sel, rRaw0 = null, outR = rk, outK = kk, outA = ak)
			val apk = DoubleArray(m * 3)
			var sum2 = 0.0
			for (t in 0 until m) {
				val ao = t * 3
				val ax = ak[ao + 0]
				val ay = ak[ao + 1]
				val az = ak[ao + 2]
				sum2 += ax * ax + ay * ay + az * az
				IkMath.mat3MulTransVec(rk, t * 9, ax, ay, az, v3, 0)
				apk[ao + 0] = v3[0]
				apk[ao + 1] = v3[1]
				apk[ao + 2] = v3[2]
			}
			rSel[k] = rk
			kSel[k] = kk
			aSel[k] = ak
			aPcbSel[k] = apk
			rmsA[k] = sqrt(sum2 / m.toDouble())
		}

		val unresolved = imuAccelSlots.toMutableList()
		val validRefs = imuAccelSlots.toMutableSet()
		val princ180 = intArrayOf(IkMath.O24_IDX_RX180, IkMath.O24_IDX_RY180, IkMath.O24_IDX_RZ180)
		val pfScratch = PairFitScratch()
		val acAll = Array(IkMath.O24_COUNT) { DoubleArray(m * 3) }
		val preE = DoubleArray(IkMath.O24_COUNT)
		val mp3 = DoubleArray(3)
		val rw3 = DoubleArray(3)
		var faultMask = 0

		class VoteEntry(val ratio: Double, val r2: Double, val vertCorr: Double)
		class SlotCand(val slot: Int, val bestO: Int, val votes: List<VoteEntry>, val strongIdAgree: Int)

		fun scoreSlot(k: Int): SlotCand? {
			if (rmsA[k] < 0.16) return null
			val rk = rSel[k]!!
			val apk = aPcbSel[k]!!
			val kk = kSel[k]!!
			val ak = aSel[k]!!
			var varK = 0.0
			for (t in 0 until m) {
				val ao = t * 3
				varK += ak[ao] * ak[ao] + ak[ao + 1] * ak[ao + 1] + ak[ao + 2] * ak[ao + 2]
			}
			varK = varK / m.toDouble() + 1e-6

			// Precompute transformed candidate world accelerations for all 24 O_24 elements
			for (o in 0 until IkMath.O24_COUNT) {
				val oOff = o * 9
				val dst = acAll[o]
				for (t in 0 until m) {
					val ao = t * 3
					IkMath.mat3MulVec(IkMath.OCTAHEDRAL_O24_MATS, oOff, apk[ao], apk[ao + 1], apk[ao + 2], mp3, 0)
					IkMath.mat3MulVec(rk, t * 9, mp3[0], mp3[1], mp3[2], rw3, 0)
					dst[ao + 0] = rw3[0]
					dst[ao + 1] = rw3[1]
					dst[ao + 2] = rw3[2]
				}
			}

			val refAs = ArrayList<DoubleArray>(validRefs.size + 1)
			val refKs = ArrayList<DoubleArray>(validRefs.size + 1)
			refAs.add(aHmdSel)
			refKs.add(kHmdSel)
			for (j in imuAccelSlots) {
				if (j != k && j in validRefs) {
					refAs.add(aSel[j]!!)
					refKs.add(kSel[j]!!)
				}
			}

			val votesByO = HashMap<Int, ArrayList<VoteEntry>>()
			var strongIdAgree = 0
			for (ri in refAs.indices) {
				pacer?.maybeYield(0L)
				val ar = refAs[ri]
				val kr = refKs[ri]
				var varR = 0.0
				for (t in 0 until m) {
					val ao = t * 3
					varR += ar[ao] * ar[ao] + ar[ao + 1] * ar[ao + 1] + ar[ao + 2] * ar[ao + 2]
				}
				varR = varR / m.toDouble() + 1e-6
				if (sqrt(varR) < 0.16) continue

				val eI = pairAccelFitFast(ak, kk, ar, kr, m, nYaw = 12, ridge = 0.05, uCap = 0.45, sc = pfScratch).err

				// Fast 2D yaw pre-screen over all 24 O_24 rotations
				for (o in 0 until IkMath.O24_COUNT) {
					val ac = acAll[o]
					var cSum = 0.0
					var sSum = 0.0
					for (t in 0 until m) {
						val ao = t * 3
						cSum += ac[ao + 0] * ar[ao + 0] + ac[ao + 2] * ar[ao + 2]
						sSum += ac[ao + 0] * ar[ao + 2] - ac[ao + 2] * ar[ao + 0]
					}
					val psiPre = atan2(sSum, cSum)
					val cp = cos(psiPre)
					val sp = sin(psiPre)
					var se = 0.0
					for (t in 0 until m) {
						val ao = t * 3
						val dx = ac[ao + 0] - (cp * ar[ao + 0] + sp * ar[ao + 2])
						val dy = ac[ao + 1] - ar[ao + 1]
						val dz = ac[ao + 2] - (-sp * ar[ao + 0] + cp * ar[ao + 2])
						se += dx * dx + dy * dy + dz * dz
					}
					preE[o] = se / m.toDouble()
				}

				val order = (0 until IkMath.O24_COUNT).sortedBy { preE[it] }
				val topCands = LinkedHashSet<Int>(12)
				for (j in 0 until min(8, order.size)) topCands.add(order[j])
				for (p in princ180) topCands.add(p)

				var bestO = IkMath.O24_IDX_IDENTITY
				var bestE = eI
				for (o in topCands) {
					if (o == IkMath.O24_IDX_IDENTITY) continue
					val eO = pairAccelFitFast(acAll[o], kk, ar, kr, m, nYaw = 12, ridge = 0.05, uCap = 0.45, sc = pfScratch).err
					if (eO < bestE) {
						bestE = eO
						bestO = o
					}
				}
				val ratio = bestE / (eI + 1e-12)
				val r2B = 1.0 - bestE / varR
				val r2IBoth = 1.0 - eI / min(varK, varR)
				if (bestO != IkMath.O24_IDX_IDENTITY && ratio < 0.55 && r2B > 0.25) {
					// Compute vertical correlation for diagnostics
					var num = 0.0
					var d1 = 0.0
					var d2 = 0.0
					val acBest = acAll[bestO]
					for (t in 0 until m) {
						val ay1 = acBest[t * 3 + 1]
						val ay2 = ar[t * 3 + 1]
						num += ay1 * ay2
						d1 += ay1 * ay1
						d2 += ay2 * ay2
					}
					val vc = if (d1 > 1e-12 && d2 > 1e-12) num / sqrt(d1 * d2) else 0.0
					votesByO.getOrPut(bestO) { ArrayList() }.add(VoteEntry(ratio, r2B, vc))
				} else if (r2IBoth > 0.65 && ratio >= 0.80) {
					strongIdAgree++
				}
			}

			if (votesByO.isEmpty()) return null
			var bestO = IkMath.O24_IDX_IDENTITY
			var bestList: List<VoteEntry> = emptyList()
			var bestMeanRat = 1e9
			for ((o, list) in votesByO) {
				val meanRat = list.sumOf { it.ratio } / list.size.toDouble()
				if (list.size > bestList.size || (list.size == bestList.size && meanRat < bestMeanRat)) {
					bestO = o
					bestList = list
					bestMeanRat = meanRat
				}
			}
			return SlotCand(k, bestO, bestList, strongIdAgree)
		}

		// Iterative sparse peeling: peel single strongest consensus fault per round
		for (round in 0 until imuAccelSlots.size) {
			val cands = ArrayList<SlotCand>()
			for (k in unresolved) {
				val sc = scoreSlot(k)
				if (sc != null) cands.add(sc)
			}
			if (cands.isEmpty()) break

			// Priority 1: multi-voter consensus
			val multi = cands.filter { it.votes.size >= 2 && it.votes.size > it.strongIdAgree }
			val chosen: SlotCand? = if (multi.isNotEmpty()) {
				multi.maxWithOrNull(
					compareBy<SlotCand> { it.votes.size - it.strongIdAgree }
						.thenBy { it.votes.size }
						.thenBy { -(it.votes.sumOf { v -> v.ratio } / it.votes.size.toDouble()) },
				)
			} else {
				// Priority 2: leaf-only fallback only after all multi-vote outliers are peeled
				val leaf = cands.filter {
					it.votes.size == 1 && it.strongIdAgree == 0 && it.votes[0].ratio < 0.32 && it.votes[0].r2 > 0.55
				}
				leaf.maxWithOrNull(compareBy<SlotCand> { -it.votes[0].ratio }.thenBy { it.votes[0].r2 })
			}
			if (chosen == null) break

			val k = chosen.slot
			val bestO = chosen.bestO
			val maxR2 = chosen.votes.maxOf { it.r2 }
			val meanVert = chosen.votes.sumOf { it.vertCorr } / chosen.votes.size.toDouble()
			o24Idx[k] = bestO
			faultMask = faultMask or (1 shl k)
			faults.add(
				AccelPolarityFault(
					slot = k,
					o24Index = bestO,
					label = IkMath.OCTAHEDRAL_O24_LABELS[bestO],
					votes = chosen.votes.size,
					r2 = maxR2,
					vertCorr = meanVert,
				),
			)
			unresolved.remove(k)

			if (mode == "auto" && maxR2 >= 0.42) {
				// Auto-correct full stream in-place and update aSel/aPcbSel for subsequent peeling rounds
				val aFull = proc.aFilt[k]!!
				val qFull = proc.qFilt[k]!!
				val rTmp = DoubleArray(9)
				val oOff = bestO * 9
				for (i in 0 until proc.n) {
					val qOff = i * 4
					val aOff = i * 3
					IkMath.quatToMat3(
						qFull[qOff + 0].toDouble(),
						qFull[qOff + 1].toDouble(),
						qFull[qOff + 2].toDouble(),
						qFull[qOff + 3].toDouble(),
						rTmp,
						0,
					)
					IkMath.mat3MulTransVec(rTmp, 0, aFull[aOff].toDouble(), aFull[aOff + 1].toDouble(), aFull[aOff + 2].toDouble(), v3, 0)
					IkMath.mat3MulVec(IkMath.OCTAHEDRAL_O24_MATS, oOff, v3[0], v3[1], v3[2], mp3, 0)
					IkMath.mat3MulVec(rTmp, 0, mp3[0], mp3[1], mp3[2], rw3, 0)
					aFull[aOff + 0] = rw3[0].toFloat()
					aFull[aOff + 1] = rw3[1].toFloat()
					aFull[aOff + 2] = rw3[2].toFloat()
				}
				val ak = aSel[k]!!
				val apk = aPcbSel[k]!!
				val rk = rSel[k]!!
				for (t in 0 until m) {
					val i = sel[t]
					val ao = t * 3
					ak[ao + 0] = aFull[i * 3 + 0].toDouble()
					ak[ao + 1] = aFull[i * 3 + 1].toDouble()
					ak[ao + 2] = aFull[i * 3 + 2].toDouble()
					IkMath.mat3MulTransVec(rk, t * 9, ak[ao], ak[ao + 1], ak[ao + 2], v3, 0)
					apk[ao + 0] = v3[0]
					apk[ao + 1] = v3[1]
					apk[ao + 2] = v3[2]
				}
			} else {
				validRefs.remove(k)
				quarantined[k] = true
			}
		}

		return PolarityReport(o24Idx, faults, quarantined, faultMask)
	}

	// -----------------------------------------------------------------------
	// Stage 1A: Floor-Invariant Stand Anchor t_0 + Optional StandLock Passthrough
	// -----------------------------------------------------------------------

	internal class StandAnchorResult(
		val i0: Int,
		val t0Sec: Double,
		val yStandHmd: Double,
		val yHighP95: Double,
		val rHmd0: DoubleArray, // 9
		val psiHmd0: Double,
		val rRaw0: Array<DoubleArray>, // MAX_BODY_SLOTS x 9
	)

	internal fun selectStandAnchor(
		proc: PreprocessedStream,
		standAnchor: StandAnchorInput?,
	): StandAnchorResult {
		val n = proc.n
		val hy = DoubleArray(n) { proc.hmdPos[it * 3 + 1].toDouble() }
		val hmdVxz = DoubleArray(n) {
			hypot(proc.hmdVel[it * 3 + 0].toDouble(), proc.hmdVel[it * 3 + 2].toDouble())
		}
		// Pure body angular speed (excludes HMD so head shakes never starve stand lock)
		val wBody = DoubleArray(n)
		val invK = 1.0 / proc.activeSlots.size.toDouble()
		for (i in 0 until n) {
			var s2 = 0.0
			for (k in proc.activeSlots) {
				val wf = proc.wFilt[k]!!
				val wx = wf[i * 3 + 0].toDouble()
				val wy = wf[i * 3 + 1].toDouble()
				val wz = wf[i * 3 + 2].toDouble()
				s2 += wx * wx + wy * wy + wz * wz
			}
			wBody[i] = sqrt(s2 * invK)
		}

		val win = max(3, (0.35 * proc.fs).roundToInt())
		val hmdTilt = DoubleArray(n)
		val rTmp0 = DoubleArray(9)
		for (i in 0 until n) {
			val o = i * 4
			IkMath.quatToMat3(
				proc.hmdQuat[o].toDouble(),
				proc.hmdQuat[o + 1].toDouble(),
				proc.hmdQuat[o + 2].toDouble(),
				proc.hmdQuat[o + 3].toDouble(),
				rTmp0,
				0,
			)
			hmdTilt[i] = acos(rTmp0[4].coerceIn(-1.0, 1.0))
		}
		val wSm = DoubleArray(n)
		val vSm = DoubleArray(n)
		val ySm = DoubleArray(n)
		val tiltSm = DoubleArray(n)
		rollingMeanSame(wBody, win, wSm)
		rollingMeanSame(hmdVxz, win, vSm)
		rollingMeanSame(hy, win, ySm)
		rollingMeanSame(hmdTilt, win, tiltSm)

		// Compute 95th-percentile standing height over level-head frames (tilt <= 18 deg) so looking up at the ceiling
		// during head-nod calibration cannot bias yHigh / StandLock upward by +3..+5 cm.
		val levelY = DoubleArray(n)
		var levelCnt = 0
		for (i in 0 until n) {
			if (tiltSm[i] <= 0.314159265) levelY[levelCnt++] = ySm[i]
		}
		val yHigh = if (levelCnt >= 10) {
			percentileCopy(levelY.copyOf(levelCnt), 95.0)
		} else {
			percentileCopy(ySm, 95.0)
		}
		val isLiveStandLock = standAnchor != null && !standAnchor.hasExplicitStandWindow
		val edge = max(4, win / 2)
		val cpL = proc.ctrlPos[0]
		val cvL = proc.ctrlValid[0]
		val cpR = proc.ctrlPos[1]
		val cvR = proc.ctrlValid[1]
		var bestI0 = 0
		var bestScore = Double.POSITIVE_INFINITY
		for (i in 0 until n) {
			val dyDown = max(0.0, yHigh - ySm[i])
			val tiltPen = tiltSm[i] / 0.18
			var sc = (dyDown / 0.05) *
				(dyDown / 0.05) +
				(wSm[i] / 0.12) *
				(wSm[i] / 0.12) +
				(vSm[i] / 0.12) *
				(vSm[i] / 0.12) +
				tiltPen *
				tiltPen
			// Prefer hands-down relaxed standing when controllers are tracked so raised UI clicks do not bias rRaw0[L_UA/R_UA]
			if (!isLiveStandLock && cpL != null && cvL[i]) {
				val dropL = hy[i] - cpL[i * 3 + 1].toDouble()
				if (dropL < 0.55) {
					val r = (0.55 - dropL) / 0.18
					sc += 0.5 * r * r
				}
			}
			if (!isLiveStandLock && cpR != null && cvR[i]) {
				val dropR = hy[i] - cpR[i * 3 + 1].toDouble()
				if (dropR < 0.55) {
					val r = (0.55 - dropR) / 0.18
					sc += 0.5 * r * r
				}
			}
			if (n > 2 * edge + 4 && (i < edge || i >= n - edge)) sc += 1e3
			if (sc < bestScore) {
				bestScore = sc
				bestI0 = i
			}
		}

		val hw = max(1, (0.15 * proc.fs).roundToInt())
		val lo = max(0, bestI0 - hw)
		val hi = min(n, bestI0 + hw + 1)
		val cnt = max(1, hi - lo).toDouble()

		val workMtM = DoubleArray(9)
		val workA = DoubleArray(9)
		val workV = DoubleArray(9)
		val workE = DoubleArray(3)
		val sum9 = DoubleArray(9)
		val rTmp = DoubleArray(9)

		val rRaw0 = Array(MAX_BODY_SLOTS) { identityMat3() }
		for (k in proc.activeSlots) {
			// If external StandLock provides a valid stand quaternion for this slot, use it directly
			val extQ = standAnchor?.qRawStand?.getOrNull(k)
			if (extQ != null && IkMath.isFiniteNonZeroQuat(extQ)) {
				IkMath.quatToMat3(extQ, rRaw0[k], 0)
			} else {
				sum9.fill(0.0)
				val qf = proc.qFilt[k]!!
				for (i in lo until hi) {
					val o = i * 4
					IkMath.quatToMat3(qf[o].toDouble(), qf[o + 1].toDouble(), qf[o + 2].toDouble(), qf[o + 3].toDouble(), rTmp, 0)
					for (c in 0 until 9) sum9[c] += rTmp[c]
				}
				for (c in 0 until 9) sum9[c] /= cnt
				IkMath.projectToSo3InPlace(sum9, 0, rRaw0[k], 0, workMtM, workA, workV, workE)
			}
		}

		sum9.fill(0.0)
		var yMean = 0.0
		for (i in lo until hi) {
			val o = i * 4
			IkMath.quatToMat3(
				proc.hmdQuat[o].toDouble(),
				proc.hmdQuat[o + 1].toDouble(),
				proc.hmdQuat[o + 2].toDouble(),
				proc.hmdQuat[o + 3].toDouble(),
				rTmp,
				0,
			)
			for (c in 0 until 9) sum9[c] += rTmp[c]
			yMean += hy[i]
		}
		for (c in 0 until 9) sum9[c] /= cnt
		val rHmd0 = DoubleArray(9)
		IkMath.projectToSo3InPlace(sum9, 0, rHmd0, 0, workMtM, workA, workV, workE)

		val yStand = if (standAnchor != null && standAnchor.yStandM.isFinite() && standAnchor.yStandM > 0.3) {
			standAnchor.yStandM
		} else {
			yMean / cnt
		}
		val psiHmd0 = if (standAnchor != null && standAnchor.hmdYawStandRad.isFinite()) {
			IkMath.wrapRad(standAnchor.hmdYawStandRad)
		} else {
			IkMath.hmdYawRadFromMat3(rHmd0, 0)
		}

		return StandAnchorResult(
			i0 = bestI0,
			t0Sec = if (isLiveStandLock) proc.tSec[0] else proc.tSec[bestI0],
			yStandHmd = yStand,
			yHighP95 = yHigh,
			rHmd0 = rHmd0,
			psiHmd0 = psiHmd0,
			rRaw0 = rRaw0,
		)
	}

	// -----------------------------------------------------------------------
	// Stage 1B: Centered Bayes-Factor Role Verification + Forearm Sphere
	// -----------------------------------------------------------------------

	private fun activeTreeEdges(active: IntArray): List<Pair<Int, Int>> {
		val s = active.toSet()
		val edges = ArrayList<Pair<Int, Int>>(10)
		if (SLOT_CHEST in s && SLOT_WAIST in s) {
			edges.add(SLOT_CHEST to SLOT_WAIST)
			if (SLOT_HIP in s) edges.add(SLOT_WAIST to SLOT_HIP)
		} else if (SLOT_CHEST in s && SLOT_HIP in s) {
			edges.add(SLOT_CHEST to SLOT_HIP)
		}
		if (SLOT_HIP in s) {
			if (SLOT_L_TH in s) edges.add(SLOT_HIP to SLOT_L_TH)
			if (SLOT_R_TH in s) edges.add(SLOT_HIP to SLOT_R_TH)
		}
		if (SLOT_L_TH in s && SLOT_L_SH in s) edges.add(SLOT_L_TH to SLOT_L_SH)
		if (SLOT_R_TH in s && SLOT_R_SH in s) edges.add(SLOT_R_TH to SLOT_R_SH)
		if (SLOT_CHEST in s) {
			if (SLOT_L_UA in s) edges.add(SLOT_CHEST to SLOT_L_UA)
			if (SLOT_R_UA in s) edges.add(SLOT_CHEST to SLOT_R_UA)
		}
		if (SLOT_L_SH in s && SLOT_L_FOOT in s) edges.add(SLOT_L_SH to SLOT_L_FOOT)
		if (SLOT_R_SH in s && SLOT_R_FOOT in s) edges.add(SLOT_R_SH to SLOT_R_FOOT)
		return edges
	}

	private fun hingeAxisResidual(w1: FloatArray, w2: FloatArray, n: Int): Double {
		var actCnt = 0
		val g1 = DoubleArray(9)
		val g2 = DoubleArray(9)
		for (i in 0 until n) {
			val o = i * 3
			val x1 = w1[o].toDouble()
			val y1 = w1[o + 1].toDouble()
			val z1 = w1[o + 2].toDouble()
			val x2 = w2[o].toDouble()
			val y2 = w2[o + 1].toDouble()
			val z2 = w2[o + 2].toDouble()
			val n1 = sqrt(x1 * x1 + y1 * y1 + z1 * z1)
			val n2 = sqrt(x2 * x2 + y2 * y2 + z2 * z2)
			if (n1 + n2 > 0.6) {
				actCnt++
				g1[0] += x1 * x1
				g1[1] += x1 * y1
				g1[2] += x1 * z1
				g1[4] += y1 * y1
				g1[5] += y1 * z1
				g1[8] += z1 * z1
				g2[0] += x2 * x2
				g2[1] += x2 * y2
				g2[2] += x2 * z2
				g2[4] += y2 * y2
				g2[5] += y2 * z2
				g2[8] += z2 * z2
			}
		}
		if (actCnt < 20) return 0.5
		g1[3] = g1[1]
		g1[6] = g1[2]
		g1[7] = g1[5]
		g2[3] = g2[1]
		g2[6] = g2[2]
		g2[7] = g2[5]
		val eigs = DoubleArray(3)
		val workA = DoubleArray(9)
		val v1 = DoubleArray(9)
		val v2 = DoubleArray(9)
		if (!IkMath.cyclicJacobiSymmetric(3, g1, 0, eigs, workA, v1, ascending = false)) return 0.5
		if (!IkMath.cyclicJacobiSymmetric(3, g2, 0, eigs, workA, v2, ascending = false)) return 0.5
		val j1x = v1[0]
		val j1y = v1[3]
		val j1z = v1[6]
		val j2x = v2[0]
		val j2y = v2[3]
		val j2z = v2[6]
		var sumC1 = 0.0
		var sumC2 = 0.0
		var sumDiff2 = 0.0
		for (i in 0 until n) {
			val o = i * 3
			val x1 = w1[o].toDouble()
			val y1 = w1[o + 1].toDouble()
			val z1 = w1[o + 2].toDouble()
			val x2 = w2[o].toDouble()
			val y2 = w2[o + 1].toDouble()
			val z2 = w2[o + 2].toDouble()
			if (sqrt(x1 * x1 + y1 * y1 + z1 * z1) + sqrt(x2 * x2 + y2 * y2 + z2 * z2) <= 0.6) continue
			val cx1 = y1 * j1z - z1 * j1y
			val cy1 = z1 * j1x - x1 * j1z
			val cz1 = x1 * j1y - y1 * j1x
			val c1 = sqrt(cx1 * cx1 + cy1 * cy1 + cz1 * cz1)
			val cx2 = y2 * j2z - z2 * j2y
			val cy2 = z2 * j2x - x2 * j2z
			val cz2 = x2 * j2y - y2 * j2x
			val c2 = sqrt(cx2 * cx2 + cy2 * cy2 + cz2 * cz2)
			sumC1 += c1 * c1
			sumC2 += c2 * c2
			val d = c1 - c2
			sumDiff2 += d * d
		}
		val invCnt = 1.0 / actCnt.toDouble()
		val denom = sqrt((sumC1 + sumC2) * invCnt) + 0.1
		return sqrt(sumDiff2 * invCnt) / denom
	}

	private class RoleCheckResult(
		val swapped: Boolean,
		val permToCanonical: IntArray, // length MAX_BODY_SLOTS: canonical slot c -> raw slot r (-1 if inactive)
		val scoreUser: Double,
		val scoreBest: Double,
		val margin: Double,
		val lrSignedM: Double,
		val swapCandidates: List<SwapCandidate>,
	)

	private fun verifyAndReassignRoles(
		proc: PreprocessedStream,
		stand: StandAnchorResult,
		quarantined: BooleanArray,
		enable: Boolean,
		blindMode: Boolean,
		pacer: CooperativePacer?,
		excludeMask: BooleanArray? = null,
	): RoleCheckResult {
		val active = proc.activeSlots
		val idMap = IntArray(MAX_BODY_SLOTS) { -1 }
		for (k in active) idMap[k] = k
		if (!enable || active.size < 4) {
			return RoleCheckResult(false, idMap, 0.0, 0.0, 0.0, 0.0, emptyList())
		}

		// Accel-eligible slots: IMU + accel + not quarantined
		val accelOk = BooleanArray(MAX_BODY_SLOTS) { k ->
			proc.slotIsImu[k] && proc.slotHasAccel[k] && proc.aFilt[k] != null && !quarantined[k]
		}
		val cleanAccelSlots = active.filter { accelOk[it] }

		val n = proc.n
		val exc = DoubleArray(n)
		val tmpMed = DoubleArray(max(1, cleanAccelSlots.size))
		for (i in 0 until n) {
			if (excludeMask != null && excludeMask[i]) {
				exc[i] = 0.0
				continue
			}
			var medA = 0.0
			if (cleanAccelSlots.isNotEmpty()) {
				for (idx in cleanAccelSlots.indices) {
					val aArr = proc.aFilt[cleanAccelSlots[idx]]!!
					val ax = aArr[i * 3 + 0].toDouble()
					val ay = aArr[i * 3 + 1].toDouble()
					val az = aArr[i * 3 + 2].toDouble()
					tmpMed[idx] = sqrt(ax * ax + ay * ay + az * az)
				}
				medA = IkMath.medianInPlace(tmpMed, cleanAccelSlots.size)
			}
			val hx = proc.hmdAcc[i * 3 + 0].toDouble()
			val hy = proc.hmdAcc[i * 3 + 1].toDouble()
			val hz = proc.hmdAcc[i * 3 + 2].toDouble()
			exc[i] = max(medA, sqrt(hx * hx + hy * hy + hz * hz))
		}
		val sel = selectExcitedIndices(exc, thresh = 0.30, minCount = 40, maxCount = 260, fallbackTop = 180)
		val m = sel.size
		if (m < 10 || (!blindMode && (n < 60 || m < 30))) return RoleCheckResult(false, idMap, 0.0, 0.0, 0.0, 0.0, emptyList())

		val rtSel = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
		val ktSel = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
		val aSel = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
		val rmsA = DoubleArray(MAX_BODY_SLOTS)
		val rmsW = DoubleArray(MAX_BODY_SLOTS)
		val cAcc = DoubleArray(MAX_BODY_SLOTS)
		val cAng = DoubleArray(MAX_BODY_SLOTS)

		for (k in active) {
			val rtk = DoubleArray(m * 9)
			val ktk = DoubleArray(m * 9)
			val ak = DoubleArray(m * 3)
			sliceSlotMatricesAndK(proc, k, sel, rRaw0 = stand.rRaw0[k], outR = rtk, outK = ktk, outA = ak)
			rtSel[k] = rtk
			ktSel[k] = ktk
			aSel[k] = ak
			var sa2 = 0.0
			var sw2 = 0.0
			val wf = proc.wFilt[k]!!
			val aNormTmp = if (accelOk[k]) DoubleArray(m) else null
			for (t in 0 until m) {
				val ao = t * 3
				if (accelOk[k] && aNormTmp != null) {
					aNormTmp[t] = sqrt(ak[ao] * ak[ao] + ak[ao + 1] * ak[ao + 1] + ak[ao + 2] * ak[ao + 2])
				}
				val wi = sel[t] * 3
				val wx = wf[wi].toDouble()
				val wy = wf[wi + 1].toDouble()
				val wz = wf[wi + 2].toDouble()
				sw2 += wx * wx + wy * wy + wz * wz
			}
			if (accelOk[k] && aNormTmp != null) {
				val sortedN = aNormTmp.copyOf()
				IkMath.sortInPlace(sortedN, m)
				val capA = max(2.5, 3.0 * IkMath.percentileSorted(sortedN, m, 75.0))
				for (t in 0 until m) {
					val v = min(aNormTmp[t], capA)
					sa2 += v * v
				}
			}
			rmsA[k] = sqrt(sa2 / m.toDouble())
			rmsW[k] = sqrt(sw2 / m.toDouble())
			cAcc[k] = if (accelOk[k]) (rmsA[k] * rmsA[k]) / (rmsA[k] * rmsA[k] + 0.09 * 0.09) else 0.0
			cAng[k] = (rmsW[k] * rmsW[k]) / (rmsW[k] * rmsW[k] + 0.12 * 0.12)
		}

		// Pairwise accel coupling matrices
		val nres = Array(MAX_BODY_SLOTS) { DoubleArray(MAX_BODY_SLOTS) { NR_NULL_EDGE } }
		val pairPsi = Array(MAX_BODY_SLOTS) { DoubleArray(MAX_BODY_SLOTS) }
		val pairUi = Array(MAX_BODY_SLOTS) { Array(MAX_BODY_SLOTS) { DoubleArray(3) } }
		val pairUj = Array(MAX_BODY_SLOTS) { Array(MAX_BODY_SLOTS) { DoubleArray(3) } }
		val pfScratch = PairFitScratch()

		for (aiIdx in active.indices) {
			val i = active[aiIdx]
			for (ajIdx in aiIdx + 1 until active.size) {
				val j = active[ajIdx]
				pacer?.maybeYield(0L)
				if (!accelOk[i] || !accelOk[j]) {
					nres[i][j] = NR_NULL_EDGE
					nres[j][i] = NR_NULL_EDGE
					continue
				}
				val pf = pairAccelFitFast(aSel[i]!!, ktSel[i]!!, aSel[j]!!, ktSel[j]!!, m, nYaw = 12, ridge = 0.04, sc = pfScratch, robustCauchy = true)
				val scale = sqrt(0.5 * (rmsA[i] * rmsA[i] + rmsA[j] * rmsA[j]) + 0.08 * 0.08)
				val nr = sqrt(pf.err) / scale
				nres[i][j] = nr
				nres[j][i] = nr
				pairPsi[i][j] = pf.psi
				pairPsi[j][i] = IkMath.wrapRad(-pf.psi)
				pairUi[i][j] = pf.ui
				pairUj[i][j] = pf.uj
				pairUi[j][i] = pf.uj
				pairUj[j][i] = pf.ui
			}
		}

		// HMD -> node coupling
		val rHmdSel = DoubleArray(m * 9)
		val kHmdSel = DoubleArray(m * 9)
		val aHmdSel = DoubleArray(m * 3)
		sliceHmdKAndA(proc, sel, rHmdSel, kHmdSel, aHmdSel)
		val aNeckNom = DoubleArray(m * 3)
		var sh2 = 0.0
		val v3 = DoubleArray(3)
		for (t in 0 until m) {
			val ao = t * 3
			sh2 += aHmdSel[ao] * aHmdSel[ao] + aHmdSel[ao + 1] * aHmdSel[ao + 1] + aHmdSel[ao + 2] * aHmdSel[ao + 2]
			IkMath.mat3MulVec(kHmdSel, t * 9, 0.0, -0.085, 0.11, v3, 0)
			aNeckNom[ao + 0] = aHmdSel[ao + 0] + v3[0]
			aNeckNom[ao + 1] = aHmdSel[ao + 1] + v3[1]
			aNeckNom[ao + 2] = aHmdSel[ao + 2] + v3[2]
		}
		val rmsH = sqrt(sh2 / m.toDouble())
		val cAccHmd = (rmsH * rmsH) / (rmsH * rmsH + 0.09 * 0.09)
		val hmdNres = DoubleArray(MAX_BODY_SLOTS) { NR_NULL_EDGE }
		val hmdPsi = DoubleArray(MAX_BODY_SLOTS)
		val hmdU = Array(MAX_BODY_SLOTS) { DoubleArray(3) }
		val emptyK = DoubleArray(0)
		for (i in active) {
			if (!accelOk[i]) continue
			val pf = pairAccelFitFast(aSel[i]!!, ktSel[i]!!, aNeckNom, emptyK, m, zeroKj = true, nYaw = 12, ridge = 0.06, sc = pfScratch, robustCauchy = true)
			val scale = sqrt(0.5 * (rmsA[i] * rmsA[i] + rmsH * rmsH) + 0.08 * 0.08)
			hmdNres[i] = sqrt(pf.err) / scale
			hmdPsi[i] = pf.psi
			hmdU[i] = pf.ui
		}

		// Hinge coupling matrix (orientation-only: works even for optical trackers and quarantined slots!)
		val hingeMat = Array(MAX_BODY_SLOTS) { DoubleArray(MAX_BODY_SLOTS) { 0.5 } }
		for (aiIdx in active.indices) {
			val i = active[aiIdx]
			for (ajIdx in aiIdx + 1 until active.size) {
				val j = active[ajIdx]
				val hr = hingeAxisResidual(proc.wFilt[i]!!, proc.wFilt[j]!!, n)
				hingeMat[i][j] = hr
				hingeMat[j][i] = hr
			}
		}

		// Controller-to-arm coupling (independent controller-excited frame selection!)
		val ctrlNres = Array(MAX_BODY_SLOTS) { DoubleArray(2) { NR_NULL_CTRL } }
		val ctrlObsW = Array(MAX_BODY_SLOTS) { DoubleArray(2) }
		val hasCtrl = BooleanArray(2) { s ->
			if (proc.ctrlPos[s] == null) {
				false
			} else {
				var c = 0
				for (i in 0 until n) if (proc.ctrlValid[s][i]) c++
				c.toDouble() / n.toDouble() > 0.25
			}
		}
		for (s in 0 until 2) {
			if (!hasCtrl[s]) continue
			val validIdx = ArrayList<Int>()
			for (i in 0 until n) if (proc.ctrlValid[s][i]) validIdx.add(i)
			if (validIdx.size < 25) continue
			val ca = proc.ctrlAcc[s]!!
			val excC = DoubleArray(validIdx.size) { idx ->
				val f = validIdx[idx]
				val x = ca[f * 3].toDouble()
				val y = ca[f * 3 + 1].toDouble()
				val z = ca[f * 3 + 2].toDouble()
				sqrt(x * x + y * y + z * z)
			}
			val localSel = selectExcitedIndices(excC, thresh = 0.35, minCount = 35, maxCount = 220, fallbackTop = 160)
			val csel = IntArray(localSel.size) { validIdx[localSel[it]] }
			val mc = csel.size
			val ac = DoubleArray(mc * 3)
			var sc2 = 0.0
			for (t in 0 until mc) {
				val f = csel[t]
				val x = ca[f * 3].toDouble()
				val y = ca[f * 3 + 1].toDouble()
				val z = ca[f * 3 + 2].toDouble()
				ac[t * 3 + 0] = x
				ac[t * 3 + 1] = y
				ac[t * 3 + 2] = z
				sc2 += x * x + y * y + z * z
			}
			val rmsC = sqrt(sc2 / mc.toDouble())
			val cCtrlS = (rmsC * rmsC) / (rmsC * rmsC + 0.35 * 0.35)
			val rtTmp = DoubleArray(mc * 9)
			val ktTmp = DoubleArray(mc * 9)
			val aiTmp = DoubleArray(mc * 3)
			for (i in active) {
				if (!accelOk[i]) continue
				sliceSlotMatricesAndK(proc, i, csel, rRaw0 = stand.rRaw0[i], outR = rtTmp, outK = ktTmp, outA = aiTmp)
				var sai2 = 0.0
				for (t in 0 until mc) {
					val o = t * 3
					sai2 += aiTmp[o] * aiTmp[o] + aiTmp[o + 1] * aiTmp[o + 1] + aiTmp[o + 2] * aiTmp[o + 2]
				}
				val rmsAiC = sqrt(sai2 / mc.toDouble())
				val cAiC = (rmsAiC * rmsAiC) / (rmsAiC * rmsAiC + 0.09 * 0.09)
				val pf = pairAccelFitFast(aiTmp, ktTmp, ac, emptyK, mc, zeroKj = true, nYaw = 12, ridge = 0.05, uCap = 0.55, sc = pfScratch, robustCauchy = true)
				val scale = sqrt(0.5 * (rmsAiC * rmsAiC + rmsC * rmsC) + 0.10 * 0.10)
				ctrlNres[i][s] = sqrt(pf.err) / scale
				ctrlObsW[i][s] = sqrt(cCtrlS * cAiC)
			}
		}

		// Lazy-cached Forearm-Sphere Distance-Constancy Bayes factor (works for BOTH IMU & optical UA!)
		val ctrlSub = arrayOfNulls<IntArray>(2)
		for (s in 0 until 2) {
			if (!hasCtrl[s]) continue
			val vs = ArrayList<Int>()
			for (i in 0 until n) if (proc.ctrlValid[s][i] && proc.hmdOk[i]) vs.add(i)
			if (vs.size >= 25) {
				val take = min(160, vs.size)
				ctrlSub[s] = IntArray(take) { j ->
					val pos = if (take > 1) ((j.toLong() * (vs.size - 1).toLong()) / (take - 1).toLong()).toInt() else 0
					vs[pos]
				}
			}
		}
		val sphCos24 = DoubleArray(24) { cos(-PI + 2.0 * PI * it / 24.0) }
		val sphSin24 = DoubleArray(24) { sin(-PI + 2.0 * PI * it / 24.0) }
		val treeEdges = activeTreeEdges(active)
		val activeSet = active.toSet()

		val roleCtx = RoleVerificationContext(
			proc = proc,
			stand = stand,
			active = active,
			activeSet = activeSet,
			treeEdges = treeEdges,
			idMap = idMap,
			quarantined = quarantined,
			accelOk = accelOk,
			rmsA = rmsA,
			cAcc = cAcc,
			cAccHmd = cAccHmd,
			cAng = cAng,
			hmdNres = hmdNres,
			hmdPsi = hmdPsi,
			hmdU = hmdU,
			hasCtrl = hasCtrl,
			ctrlObsW = ctrlObsW,
			ctrlNres = ctrlNres,
			ctrlSub = ctrlSub,
			nres = nres,
			pairPsi = pairPsi,
			pairUi = pairUi,
			pairUj = pairUj,
			hingeMat = hingeMat,
			blindMode = blindMode,
			sphCos24 = sphCos24,
			sphSin24 = sphSin24,
		)

		val userScore = scoreRoleAssignment(roleCtx, idMap)
		val idLrSigned = computeRoleLrSigned(roleCtx, idMap)
		var bestAssign = idMap.copyOf()
		var bestScore = userScore
		var bestAgree = active.size

		// Warm-start with all single-pair IMU swaps (O(K^2)) to tighten B&B upper bound immediately
		for (iIdx in active.indices) {
			val a = active[iIdx]
			if (!proc.slotIsImu[a]) continue
			for (jIdx in iIdx + 1 until active.size) {
				val b = active[jIdx]
				if (!proc.slotIsImu[b]) continue
				val cand = idMap.copyOf()
				cand[a] = idMap[b]
				cand[b] = idMap[a]
				val sc = scoreRoleAssignment(roleCtx, cand)
				if (sc < bestScore - 1e-9) {
					bestScore = sc
					bestAssign = cand
					bestAgree = roleAgreeCount(active, idMap, cand)
				}
			}
		}

		val bnbState = runRoleTreeBranchAndBound(
			ctx = roleCtx,
			userScore = userScore,
			idLrSigned = idLrSigned,
			initBestAssign = bestAssign,
			initBestScore = bestScore,
			initBestAgree = bestAgree,
			pacer = pacer,
		)
		bestAssign = bnbState.bestAssign
		bestScore = bnbState.bestScore

		return resolveRoleSymmetryAndBuildResult(
			ctx = roleCtx,
			userScore = userScore,
			idLrSigned = idLrSigned,
			initBestAssign = bestAssign,
			initBestScore = bestScore,
		)
	}

	private class RoleVerificationContext(
		val proc: PreprocessedStream,
		val stand: StandAnchorResult,
		val active: IntArray,
		val activeSet: Set<Int>,
		val treeEdges: List<Pair<Int, Int>>,
		val idMap: IntArray,
		val quarantined: BooleanArray,
		val accelOk: BooleanArray,
		val rmsA: DoubleArray,
		val cAcc: DoubleArray,
		val cAccHmd: Double,
		val cAng: DoubleArray,
		val hmdNres: DoubleArray,
		val hmdPsi: DoubleArray,
		val hmdU: Array<DoubleArray>,
		val hasCtrl: BooleanArray,
		val ctrlObsW: Array<DoubleArray>,
		val ctrlNres: Array<DoubleArray>,
		val ctrlSub: Array<IntArray?>,
		val nres: Array<DoubleArray>,
		val pairPsi: Array<DoubleArray>,
		val pairUi: Array<Array<DoubleArray>>,
		val pairUj: Array<Array<DoubleArray>>,
		val hingeMat: Array<DoubleArray>,
		val blindMode: Boolean,
		val sphCos24: DoubleArray,
		val sphSin24: DoubleArray,
	) {
		val sphereCache: Array<DoubleArray?> = arrayOfNulls(MAX_BODY_SLOTS * 2)
		val v3 = DoubleArray(3)
	}

	private class RoleBnbState(
		val ctx: RoleVerificationContext,
		val pacer: CooperativePacer?,
		val order: IntArray,
		val kOrd: Int,
		val parentDepth: IntArray,
		val parentCanon: IntArray,
		val unaryCost: Array<DoubleArray>,
		val edgeCost: Array<DoubleArray>,
		val hasSphereSide: IntArray,
		val activeImuSlots: IntArray,
		val minFromParent: Array<DoubleArray>,
		val minNodeUnbound: DoubleArray,
		val hasLegSep: Boolean,
		val dLsh: Int,
		val dRth: Int,
		val dRsh: Int,
		val legHalfLb: DoubleArray,
		val minLegHalfLb: Double,
		val canBreakLegSym: Boolean,
		val curAssign: IntArray,
		val usedRaw: BooleanArray,
		val candRaw: Array<IntArray>,
		val candDelta: Array<DoubleArray>,
		var bestAssign: IntArray,
		var bestScore: Double,
		var bestAgree: Int,
		var bnbCutoff: Double,
		var nodesVisited: Int,
		val maxBnbNodes: Int,
	)

	private fun pairAccWeight(accelOk: BooleanArray, rmsA: DoubleArray, i: Int, j: Int): Double {
		if (!accelOk[i] || !accelOk[j]) return 0.0
		val p2 = 0.5 * (rmsA[i] * rmsA[i] + rmsA[j] * rmsA[j])
		return p2 / (p2 + 0.10 * 0.10)
	}

	private fun roleAgreeCount(active: IntArray, idMap: IntArray, a: IntArray): Int {
		var cnt = 0
		for (c in active) if (a[c] == idMap[c]) cnt++
		return cnt
	}

	private fun computeRobustBodyHeadingForChest(ctx: RoleVerificationContext, rch: Int, phiCh: Double): Double {
		val proc = ctx.proc
		val stand = ctx.stand
		val n = proc.n
		val qCh = proc.qFilt[rch]!!
		val r0Ch = stand.rRaw0[rch]
		val rTmp = DoubleArray(9)
		val rt = DoubleArray(9)
		val rH = DoubleArray(9)
		val sinList = DoubleArray(n)
		val cosList = DoubleArray(n)
		var upCnt = 0
		val cp = cos(phiCh)
		val sp = sin(phiCh)
		for (i in 0 until n) {
			if (!proc.hmdOk[i]) continue
			val qo = i * 4
			IkMath.quatToMat3(qCh[qo].toDouble(), qCh[qo + 1].toDouble(), qCh[qo + 2].toDouble(), qCh[qo + 3].toDouble(), rTmp, 0)
			// rt[1,1] = row1(rTmp) . row1(r0Ch)
			val rt11 = rTmp[3] * r0Ch[3] + rTmp[4] * r0Ch[4] + rTmp[5] * r0Ch[5]
			if (rt11 <= 0.85) continue
			IkMath.mat3MulTransB(rTmp, 0, r0Ch, 0, rt, 0)
			val r02 = cp * rt[2] + sp * rt[8]
			val r22 = -sp * rt[2] + cp * rt[8]
			val dpsi = IkMath.wrapRad(atan2(r02, r22) - phiCh)
			IkMath.quatToMat3(
				proc.hmdQuat[qo].toDouble(),
				proc.hmdQuat[qo + 1].toDouble(),
				proc.hmdQuat[qo + 2].toDouble(),
				proc.hmdQuat[qo + 3].toDouble(),
				rH,
				0,
			)
			val cand = IkMath.wrapRad(atan2(rH[2], rH[8]) - dpsi)
			sinList[upCnt] = sin(cand)
			cosList[upCnt] = cos(cand)
			upCnt++
		}
		if (upCnt < 15) return stand.psiHmd0
		val medS = IkMath.medianInPlace(sinList, upCnt)
		val medC = IkMath.medianInPlace(cosList, upCnt)
		return atan2(medS, medC)
	}

	private fun getRoleSphereScores(ctx: RoleVerificationContext, rch: Int, sideS: Int): DoubleArray {
		val key = rch * 2 + sideS
		val cached = ctx.sphereCache[key]
		if (cached != null) return cached
		val scores = DoubleArray(MAX_BODY_SLOTS)
		val sub = ctx.ctrlSub[sideS]
		if (sub == null) {
			ctx.sphereCache[key] = scores
			return scores
		}
		val proc = ctx.proc
		val stand = ctx.stand
		val v3 = ctx.v3
		val ms = sub.size
		val phiCh = IkMath.wrapRad(-ctx.hmdPsi[rch])
		val psiB0 = computeRobustBodyHeadingForChest(ctx, rch, phiCh)
		val ryLeft = DoubleArray(9)
		val ryRight = DoubleArray(9)
		IkMath.rotYMat3(phiCh, ryLeft, 0)
		IkMath.rotYMat3(psiB0 - phiCh, ryRight, 0)
		val signS = if (sideS == 0) -1.0 else 1.0
		val dpSh = DoubleArray(ms * 3)
		val rTmp = DoubleArray(9)
		val rtTmp = DoubleArray(9)
		val rChW = DoubleArray(9)
		val qCh = proc.qFilt[rch]!!
		val r0Ch = stand.rRaw0[rch]
		val cpArr = proc.ctrlPos[sideS]!!
		var muDpX = 0.0
		var muDpY = 0.0
		var muDpZ = 0.0
		val nullD = DoubleArray(ms)
		var nullSum = 0.0
		for (t in 0 until ms) {
			val f = sub[t]
			val qo = f * 4
			val po = f * 3
			IkMath.quatToMat3(
				proc.hmdQuat[qo].toDouble(),
				proc.hmdQuat[qo + 1].toDouble(),
				proc.hmdQuat[qo + 2].toDouble(),
				proc.hmdQuat[qo + 3].toDouble(),
				rTmp,
				0,
			)
			IkMath.mat3MulVec(rTmp, 0, 0.0, -0.085, 0.11, v3, 0)
			val pnx = proc.hmdPos[po + 0].toDouble() + v3[0]
			val pny = proc.hmdPos[po + 1].toDouble() + v3[1]
			val pnz = proc.hmdPos[po + 2].toDouble() + v3[2]

			IkMath.quatToMat3(qCh[qo].toDouble(), qCh[qo + 1].toDouble(), qCh[qo + 2].toDouble(), qCh[qo + 3].toDouble(), rTmp, 0)
			IkMath.mat3MulTransB(rTmp, 0, r0Ch, 0, rtTmp, 0)
			IkMath.mat3Mul(ryLeft, 0, rtTmp, 0, rTmp, 0)
			IkMath.mat3Mul(rTmp, 0, ryRight, 0, rChW, 0)
			val psx = pnx + 0.18 * signS * rChW[0] - 0.09 * rChW[1]
			val psy = pny + 0.18 * signS * rChW[3] - 0.09 * rChW[4]
			val psz = pnz + 0.18 * signS * rChW[6] - 0.09 * rChW[7]

			val dpx = cpArr[po + 0].toDouble() - psx
			val dpy = cpArr[po + 1].toDouble() - psy
			val dpz = cpArr[po + 2].toDouble() - psz
			dpSh[t * 3 + 0] = dpx
			dpSh[t * 3 + 1] = dpy
			dpSh[t * 3 + 2] = dpz
			muDpX += dpx
			muDpY += dpy
			muDpZ += dpz
			val dn = sqrt(dpx * dpx + dpy * dpy + dpz * dpz)
			nullD[t] = dn
			nullSum += dn
		}
		muDpX /= ms.toDouble()
		muDpY /= ms.toDouble()
		muDpZ /= ms.toDouble()
		var dpVar = 0.0
		for (t in 0 until ms) {
			val dx = dpSh[t * 3 + 0] - muDpX
			val dy = dpSh[t * 3 + 1] - muDpY
			val dz = dpSh[t * 3 + 2] - muDpZ
			dpVar += dx * dx + dy * dy + dz * dz
		}
		val dpStd = sqrt(dpVar / ms.toDouble())
		val wSph = (dpStd * dpStd) / (dpStd * dpStd + 0.12 * 0.12)
		val nullMu = nullSum / ms.toDouble()
		var nullVar = 0.0
		for (t in 0 until ms) {
			val d = nullD[t] - nullMu
			nullVar += d * d
		}
		val nullErr = sqrt(nullVar / ms.toDouble()) + 0.8 * (max(0.0, 0.22 - nullMu) + max(0.0, nullMu - 0.58))
		val denom = max(nullErr, 0.05)

		val uyK = DoubleArray(ms * 3)
		val dists = DoubleArray(ms)
		val sphCos24 = ctx.sphCos24
		val sphSin24 = ctx.sphSin24
		for (k in ctx.active) {
			val qk = proc.qFilt[k]!!
			val r0k = stand.rRaw0[k]
			for (t in 0 until ms) {
				val f = sub[t]
				val qo = f * 4
				IkMath.quatToMat3(qk[qo].toDouble(), qk[qo + 1].toDouble(), qk[qo + 2].toDouble(), qk[qo + 3].toDouble(), rTmp, 0)
				IkMath.mat3MulTransB(rTmp, 0, r0k, 0, rtTmp, 0)
				uyK[t * 3 + 0] = rtTmp[1]
				uyK[t * 3 + 1] = rtTmp[4]
				uyK[t * 3 + 2] = rtTmp[7]
			}
			var bestErr = Double.POSITIVE_INFINITY
			for (g in 0 until 24) {
				val cg = sphCos24[g]
				val sg = sphSin24[g]
				var sumD = 0.0
				for (t in 0 until ms) {
					val u0 = uyK[t * 3 + 0]
					val u1 = uyK[t * 3 + 1]
					val u2 = uyK[t * 3 + 2]
					val vx = (cg * u0 + sg * u2) * (-0.30)
					val vy = u1 * (-0.30)
					val vz = (-sg * u0 + cg * u2) * (-0.30)
					val ex = dpSh[t * 3 + 0] - vx
					val ey = dpSh[t * 3 + 1] - vy
					val ez = dpSh[t * 3 + 2] - vz
					val dn = sqrt(ex * ex + ey * ey + ez * ez)
					dists[t] = dn
					sumD += dn
				}
				val muD = sumD / ms.toDouble()
				var varD = 0.0
				for (t in 0 until ms) {
					val d = dists[t] - muD
					varD += d * d
				}
				val pen = max(0.0, 0.22 - muD) + max(0.0, muD - 0.58)
				val errG = sqrt(varD / ms.toDouble()) + 0.8 * pen
				if (errG < bestErr) bestErr = errG
			}
			val relImp = ((bestErr - nullErr) / denom).coerceIn(-0.8, 0.4)
			scores[k] = 1.0 * wSph * relImp
		}
		ctx.sphereCache[key] = scores
		return scores
	}

	private fun scoreRoleAssignment(ctx: RoleVerificationContext, assign: IntArray): Double {
		val activeSet = ctx.activeSet
		val accelOk = ctx.accelOk
		val rmsA = ctx.rmsA
		val cAcc = ctx.cAcc
		val cAng = ctx.cAng
		val nres = ctx.nres
		val quarantined = ctx.quarantined
		val slotIsImu = ctx.proc.slotIsImu
		val hasCtrl = ctx.hasCtrl
		val ctrlObsW = ctx.ctrlObsW
		val ctrlNres = ctx.ctrlNres
		var total = 0.0
		if (SLOT_CHEST in activeSet) {
			val rc = assign[SLOT_CHEST]
			val wHc = sqrt(cAcc[rc] * ctx.cAccHmd)
			total += 1.8 * wHc * (ctx.hmdNres[rc] - NR_NULL_EDGE)
			val ucY = ctx.hmdU[rc][1]
			if (ucY < -0.06) {
				total += 0.6 * wHc * cAng[rc] * (-ucY - 0.06)
			}
		}
		for ((pSlot, cSlot) in ctx.treeEdges) {
			val rp = assign[pSlot]
			val rc = assign[cSlot]
			val nr = nres[rp][rc]
			val wAccPc = pairAccWeight(accelOk, rmsA, rp, rc)
			val wAngPc = sqrt(cAng[rp] * cAng[rc])
			val wE = if (pSlot == SLOT_CHEST || pSlot == SLOT_WAIST || pSlot == SLOT_HIP) 1.6 else 1.4
			if ((quarantined[rp] || quarantined[rc]) && slotIsImu[rp] && slotIsImu[rc]) {
				total -= 0.35 * wE * wAngPc
			} else {
				total += wE * wAccPc * (nr - NR_NULL_EDGE)
			}
			val up = ctx.pairUi[rp][rc]
			val uc = ctx.pairUj[rp][rc]
			if (cSlot != SLOT_L_UA && cSlot != SLOT_R_UA) {
				val wVert = sqrt(wAccPc * wAngPc)
				val vertSep = uc[1] - up[1]
				if (vertSep < -0.02) total += 2.5 * wVert * (-vertSep - 0.02)
				if (up[1] > 0.06) total += 1.5 * wVert * (up[1] - 0.06)
				if (uc[1] < -0.06) total += 1.5 * wVert * (-uc[1] - 0.06)
			}
			if ((pSlot == SLOT_L_TH && cSlot == SLOT_L_SH) || (pSlot == SLOT_R_TH && cSlot == SLOT_R_SH)) {
				val wHinge = if (ctx.blindMode || quarantined[rp] || quarantined[rc]) wAngPc else (wAngPc * wAccPc)
				total += 0.6 * wHinge * (ctx.hingeMat[rp][rc] - NR_NULL_HINGE)
			}
		}
		if (SLOT_L_TH in activeSet && SLOT_R_TH in activeSet && SLOT_L_SH in activeSet && SLOT_R_SH in activeSet) {
			val rlt = assign[SLOT_L_TH]
			val rrt = assign[SLOT_R_TH]
			val rls = assign[SLOT_L_SH]
			val rrs = assign[SLOT_R_SH]
			val wLegSep = sqrt(pairAccWeight(accelOk, rmsA, rlt, rls) * pairAccWeight(accelOk, rmsA, rrt, rrs))
			val sameLeg = nres[rlt][rls] + nres[rrt][rrs]
			val crossLeg = nres[rlt][rrs] + nres[rrt][rls]
			total += 0.8 * wLegSep * (sameLeg - crossLeg)
		}
		val rchCur = if (SLOT_CHEST in activeSet) assign[SLOT_CHEST] else -1
		if (SLOT_L_UA in activeSet && hasCtrl[0]) {
			val rl = assign[SLOT_L_UA]
			total += 1.2 * ctrlObsW[rl][0] * (ctrlNres[rl][0] - NR_NULL_CTRL)
			if (hasCtrl[1]) total -= 0.4 * ctrlObsW[rl][1] * (ctrlNres[rl][1] - NR_NULL_CTRL)
			if (rchCur >= 0 && accelOk[rchCur]) total += getRoleSphereScores(ctx, rchCur, 0)[rl]
		}
		if (SLOT_R_UA in activeSet && hasCtrl[1]) {
			val rr = assign[SLOT_R_UA]
			total += 1.2 * ctrlObsW[rr][1] * (ctrlNres[rr][1] - NR_NULL_CTRL)
			if (hasCtrl[0]) total -= 0.4 * ctrlObsW[rr][0] * (ctrlNres[rr][0] - NR_NULL_CTRL)
			if (rchCur >= 0 && accelOk[rchCur]) total += getRoleSphereScores(ctx, rchCur, 1)[rr]
		}
		return total
	}

	// Signed bilateral L<->R leg chirality check (with WAIST/CHEST fallback if HIP accel is quarantined)
	private fun computeRoleLrSigned(ctx: RoleVerificationContext, assign: IntArray): Double {
		val activeSet = ctx.activeSet
		if (SLOT_HIP !in activeSet || SLOT_CHEST !in activeSet || SLOT_L_TH !in activeSet || SLOT_R_TH !in activeSet) return 0.0
		val accelOk = ctx.accelOk
		val rhp = assign[SLOT_HIP]
		val rch = assign[SLOT_CHEST]
		val rlt = assign[SLOT_L_TH]
		val rrt = assign[SLOT_R_TH]
		if (!accelOk[rlt] || !accelOk[rrt] || !accelOk[rch]) return 0.0
		val phiCh = IkMath.wrapRad(-ctx.hmdPsi[rch])
		val pairPsi = ctx.pairPsi
		val rRef: Int
		val phiRef: Double
		if (accelOk[rhp]) {
			rRef = rhp
			phiRef = if (SLOT_WAIST in activeSet && accelOk[assign[SLOT_WAIST]]) {
				val rwa = assign[SLOT_WAIST]
				IkMath.wrapRad(phiCh + pairPsi[rch][rwa] + pairPsi[rwa][rhp])
			} else {
				IkMath.wrapRad(phiCh + pairPsi[rch][rhp])
			}
		} else if (SLOT_WAIST in activeSet && accelOk[assign[SLOT_WAIST]]) {
			val rwa = assign[SLOT_WAIST]
			rRef = rwa
			phiRef = IkMath.wrapRad(phiCh + pairPsi[rch][rwa])
		} else {
			rRef = rch
			phiRef = phiCh
		}
		val uRefLt = ctx.pairUi[rRef][rlt]
		val uRefRt = ctx.pairUi[rRef][rrt]
		val psiBodyRob = computeRobustBodyHeadingForChest(ctx, rch, phiCh)
		val rightX = cos(psiBodyRob)
		val rightZ = -sin(psiBodyRob)
		val dux = uRefRt[0] - uRefLt[0]
		val duz = uRefRt[2] - uRefLt[2]
		val cp = cos(phiRef)
		val sp = sin(phiRef)
		val duVrX = cp * dux + sp * duz
		val duVrZ = -sp * dux + cp * duz
		val cAng = ctx.cAng
		val cAcc = ctx.cAcc
		val prod = cAng[rRef] * min(cAng[rlt], cAng[rrt]) * cAcc[rRef] * min(cAcc[rlt], cAcc[rrt])
		val wLrExc = sqrt(sqrt(max(0.0, prod)))
		return (duVrX * rightX + duVrZ * rightZ) * wLrExc
	}

	private fun dfsRoleBnb(st: RoleBnbState, d: Int, accScore: Double) {
		if (st.nodesVisited >= st.maxBnbNodes) return
		st.nodesVisited++
		if ((st.nodesVisited and 4095) == 0) st.pacer?.maybeYield(0L)

		val ctx = st.ctx
		val curAssign = st.curAssign
		if (d == st.kOrd) {
			if (accScore < st.bestScore - 1e-9) {
				st.bestScore = accScore
				st.bestAssign = curAssign.copyOf()
				st.bestAgree = roleAgreeCount(ctx.active, ctx.idMap, curAssign)
				if (st.bestScore < st.bnbCutoff) st.bnbCutoff = st.bestScore
			} else if (abs(accScore - st.bestScore) <= 1e-9) {
				val ag = roleAgreeCount(ctx.active, ctx.idMap, curAssign)
				if (ag > st.bestAgree) {
					st.bestScore = accScore
					st.bestAssign = curAssign.copyOf()
					st.bestAgree = ag
				}
			}
			return
		}

		// Compute exact admissible lower bound for remaining depths j in d until kOrd
		var remLb = 0.0
		val parentDepth = st.parentDepth
		val parentCanon = st.parentCanon
		val minFromParent = st.minFromParent
		val minNodeUnbound = st.minNodeUnbound
		for (j in d until st.kOrd) {
			val pj = parentDepth[j]
			remLb += if (pj in 0 until d) minFromParent[j][curAssign[parentCanon[j]]] else minNodeUnbound[j]
		}
		if (st.hasLegSep && d <= st.dRsh) {
			remLb += if (d <= st.dLsh) {
				2.0 * st.minLegHalfLb
			} else {
				st.legHalfLb[curAssign[SLOT_L_TH] * MAX_BODY_SLOTS + curAssign[SLOT_L_SH]] + st.minLegHalfLb
			}
		}
		if (accScore + remLb > st.bnbCutoff + 1e-9) return

		val cSlot = st.order[d]
		val pSlot = parentCanon[d]
		val rp = if (pSlot >= 0) curAssign[pSlot] else -1
		val sphSide = st.hasSphereSide[d]
		val accelOk = ctx.accelOk
		val sphScores = if (sphSide >= 0) {
			val rch = curAssign[SLOT_CHEST]
			if (rch >= 0 && accelOk[rch]) getRoleSphereScores(ctx, rch, sphSide) else null
		} else {
			null
		}

		val cands = st.candRaw[d]
		val deltas = st.candDelta[d]
		val unaryD = st.unaryCost[d]
		val edgeD = st.edgeCost[d]
		val slotIsImu = ctx.proc.slotIsImu
		val rmsA = ctx.rmsA
		val nres = ctx.nres
		var nCands = 0
		if (!slotIsImu[cSlot]) {
			val r = cSlot
			var delta = unaryD[r]
			if (rp >= 0) delta += edgeD[rp * MAX_BODY_SLOTS + r]
			if (sphScores != null) delta += sphScores[r]
			if (st.hasLegSep && d == st.dRsh) {
				val rlt = curAssign[SLOT_L_TH]
				val rls = curAssign[SLOT_L_SH]
				val rrt = curAssign[SLOT_R_TH]
				val wLeg = sqrt(pairAccWeight(accelOk, rmsA, rlt, rls) * pairAccWeight(accelOk, rmsA, rrt, r))
				delta += 0.8 * wLeg * ((nres[rlt][rls] + nres[rrt][r]) - (nres[rlt][r] + nres[rrt][rls]))
			}
			cands[0] = r
			deltas[0] = delta
			nCands = 1
		} else {
			val minRth = if (st.canBreakLegSym && d == st.dRth) curAssign[SLOT_L_TH] else -1
			val activeImuSlots = st.activeImuSlots
			val usedRaw = st.usedRaw
			for (idx in activeImuSlots.indices) {
				val r = activeImuSlots[idx]
				if (usedRaw[r] || r < minRth) continue
				var delta = unaryD[r]
				if (rp >= 0) delta += edgeD[rp * MAX_BODY_SLOTS + r]
				if (sphScores != null) delta += sphScores[r]
				if (st.hasLegSep && d == st.dRsh) {
					val rlt = curAssign[SLOT_L_TH]
					val rls = curAssign[SLOT_L_SH]
					val rrt = curAssign[SLOT_R_TH]
					val wLeg = sqrt(pairAccWeight(accelOk, rmsA, rlt, rls) * pairAccWeight(accelOk, rmsA, rrt, r))
					delta += 0.8 * wLeg * ((nres[rlt][rls] + nres[rrt][r]) - (nres[rlt][r] + nres[rrt][rls]))
				}
				cands[nCands] = r
				deltas[nCands] = delta
				nCands++
			}
			// Inline insertion sort cheapest-first (nCands <= 11, zero heap alloc)
			for (i in 1 until nCands) {
				val rKey = cands[i]
				val dKey = deltas[i]
				var j = i - 1
				while (j >= 0 && deltas[j] > dKey) {
					cands[j + 1] = cands[j]
					deltas[j + 1] = deltas[j]
					j--
				}
				cands[j + 1] = rKey
				deltas[j + 1] = dKey
			}
		}

		val isImuSlot = slotIsImu[cSlot]
		val usedRaw = st.usedRaw
		for (ci in 0 until nCands) {
			val r = cands[ci]
			curAssign[cSlot] = r
			if (isImuSlot) usedRaw[r] = true
			dfsRoleBnb(st, d + 1, accScore + deltas[ci])
			if (isImuSlot) usedRaw[r] = false
			if (st.nodesVisited >= st.maxBnbNodes) return
		}
	}

	private fun runRoleTreeBranchAndBound(
		ctx: RoleVerificationContext,
		userScore: Double,
		idLrSigned: Double,
		initBestAssign: IntArray,
		initBestScore: Double,
		initBestAgree: Int,
		pacer: CooperativePacer?,
	): RoleBnbState {
		val slotIsImu = ctx.proc.slotIsImu
		val active = ctx.active
		val activeSet = ctx.activeSet
		val idMap = ctx.idMap
		val quarantined = ctx.quarantined
		val accelOk = ctx.accelOk
		val rmsA = ctx.rmsA
		val cAcc = ctx.cAcc
		val cAccHmd = ctx.cAccHmd
		val cAng = ctx.cAng
		val hmdNres = ctx.hmdNres
		val hmdU = ctx.hmdU
		val hasCtrl = ctx.hasCtrl
		val ctrlObsW = ctx.ctrlObsW
		val ctrlNres = ctx.ctrlNres
		val nres = ctx.nres
		val pairUi = ctx.pairUi
		val pairUj = ctx.pairUj
		val hingeMat = ctx.hingeMat
		val blindMode = ctx.blindMode

		// Exact Tree Branch-and-Bound over ALL active IMU permutations (arbitrary cross-region recovery, pinned opticals)
		val canonicalTreeOrder = intArrayOf(
			SLOT_CHEST, SLOT_WAIST, SLOT_HIP,
			SLOT_L_TH, SLOT_L_SH, SLOT_R_TH, SLOT_R_SH,
			SLOT_L_UA, SLOT_R_UA, SLOT_L_FOOT, SLOT_R_FOOT,
		)
		val order = canonicalTreeOrder.filter { it in activeSet }.toIntArray()
		val kOrd = order.size
		val posOf = IntArray(MAX_BODY_SLOTS) { -1 }
		for (d in 0 until kOrd) posOf[order[d]] = d
		val parentDepth = IntArray(kOrd) { -1 }
		val parentCanon = IntArray(kOrd) { -1 }
		for ((pSlot, cSlot) in ctx.treeEdges) {
			val dc = posOf[cSlot]
			val dp = posOf[pSlot]
			if (dc >= 0 && dp in 0 until dc) {
				parentDepth[dc] = dp
				parentCanon[dc] = pSlot
			}
		}

		// Precompute exact unary & tree-edge cost tables matching scoreRoleAssignment bit-for-bit
		val unaryCost = Array(kOrd) { DoubleArray(MAX_BODY_SLOTS) }
		val edgeCost = Array(kOrd) { DoubleArray(MAX_BODY_SLOTS * MAX_BODY_SLOTS) }
		val hasSphereSide = IntArray(kOrd) { -1 }
		for (d in 0 until kOrd) {
			val cSlot = order[d]
			for (r in active) {
				var u = 0.0
				if (cSlot == SLOT_CHEST) {
					val wHc = sqrt(cAcc[r] * cAccHmd)
					u += 1.8 * wHc * (hmdNres[r] - NR_NULL_EDGE)
					val ucY = hmdU[r][1]
					if (ucY < -0.06) u += 0.6 * wHc * cAng[r] * (-ucY - 0.06)
				} else if (cSlot == SLOT_L_UA && hasCtrl[0]) {
					u += 1.2 * ctrlObsW[r][0] * (ctrlNres[r][0] - NR_NULL_CTRL)
					if (hasCtrl[1]) u -= 0.4 * ctrlObsW[r][1] * (ctrlNres[r][1] - NR_NULL_CTRL)
				} else if (cSlot == SLOT_R_UA && hasCtrl[1]) {
					u += 1.2 * ctrlObsW[r][1] * (ctrlNres[r][1] - NR_NULL_CTRL)
					if (hasCtrl[0]) u -= 0.4 * ctrlObsW[r][0] * (ctrlNres[r][0] - NR_NULL_CTRL)
				}
				unaryCost[d][r] = u
			}
			if (cSlot == SLOT_L_UA && hasCtrl[0] && SLOT_CHEST in activeSet) hasSphereSide[d] = 0
			if (cSlot == SLOT_R_UA && hasCtrl[1] && SLOT_CHEST in activeSet) hasSphereSide[d] = 1

			val pSlot = parentCanon[d]
			if (pSlot >= 0) {
				val wE = if (pSlot == SLOT_CHEST || pSlot == SLOT_WAIST || pSlot == SLOT_HIP) 1.6 else 1.4
				val isVert = (cSlot != SLOT_L_UA && cSlot != SLOT_R_UA)
				val isKnee = (pSlot == SLOT_L_TH && cSlot == SLOT_L_SH) || (pSlot == SLOT_R_TH && cSlot == SLOT_R_SH)
				val tbl = edgeCost[d]
				tbl.fill(1e9)
				for (rp in active) {
					for (rc in active) {
						if (rp == rc) continue
						val wAccPc = pairAccWeight(accelOk, rmsA, rp, rc)
						val wAngPc = sqrt(cAng[rp] * cAng[rc])
						var e = if ((quarantined[rp] || quarantined[rc]) && slotIsImu[rp] && slotIsImu[rc]) {
							-0.35 * wE * wAngPc
						} else {
							wE * wAccPc * (nres[rp][rc] - NR_NULL_EDGE)
						}
						if (isVert) {
							val up = pairUi[rp][rc]
							val uc = pairUj[rp][rc]
							val wVert = sqrt(wAccPc * wAngPc)
							val vertSep = uc[1] - up[1]
							if (vertSep < -0.02) e += 2.5 * wVert * (-vertSep - 0.02)
							if (up[1] > 0.06) e += 1.5 * wVert * (up[1] - 0.06)
							if (uc[1] < -0.06) e += 1.5 * wVert * (-uc[1] - 0.06)
						}
						if (isKnee) {
							val wHinge = if (blindMode || quarantined[rp] || quarantined[rc]) wAngPc else (wAngPc * wAccPc)
							e += 0.6 * wHinge * (hingeMat[rp][rc] - NR_NULL_HINGE)
						}
						tbl[rp * MAX_BODY_SLOTS + rc] = e
					}
				}
			}
		}

		// Exact admissible per-depth lower bounds (parent-known and parent-unknown)
		val activeImuSlots = active.filter { slotIsImu[it] }.toIntArray()
		val minFromParent = Array(kOrd) { DoubleArray(MAX_BODY_SLOTS) }
		val minNodeUnbound = DoubleArray(kOrd)
		for (d in 0 until kOrd) {
			val cSlot = order[d]
			val cPinned = !slotIsImu[cSlot]
			val pSlot = parentCanon[d]
			val sphLb = if (hasSphereSide[d] >= 0) -0.8 else 0.0
			var bestAll = Double.POSITIVE_INFINITY
			if (pSlot >= 0) {
				val pPinned = !slotIsImu[pSlot]
				for (rp in active) {
					if (pPinned && rp != pSlot) continue
					if (!pPinned && !slotIsImu[rp]) continue
					var bestForRp = Double.POSITIVE_INFINITY
					for (rc in active) {
						if (rc == rp) continue
						if (cPinned && rc != cSlot) continue
						if (!cPinned && !slotIsImu[rc]) continue
						val v = unaryCost[d][rc] + edgeCost[d][rp * MAX_BODY_SLOTS + rc] + sphLb
						if (v < bestForRp) bestForRp = v
					}
					minFromParent[d][rp] = if (bestForRp.isFinite()) bestForRp else 0.0
					if (bestForRp < bestAll) bestAll = bestForRp
				}
			} else {
				for (rc in active) {
					if (cPinned && rc != cSlot) continue
					if (!cPinned && !slotIsImu[rc]) continue
					val v = unaryCost[d][rc] + sphLb
					if (v < bestAll) bestAll = v
				}
			}
			minNodeUnbound[d] = if (bestAll.isFinite()) bestAll else 0.0
		}

		// Exact admissible 4-way leg separation lower bound: 0.8*sqrt(w1*w2)*(x1+x2) >= legHalfLb[rlt][rls] + legHalfLb[rrt][rrs]
		val hasLegSep = (SLOT_L_TH in activeSet && SLOT_R_TH in activeSet && SLOT_L_SH in activeSet && SLOT_R_SH in activeSet)
		val dLsh = posOf[SLOT_L_SH]
		val dRth = posOf[SLOT_R_TH]
		val dRsh = posOf[SLOT_R_SH]
		val legHalfLb = DoubleArray(MAX_BODY_SLOTS * MAX_BODY_SLOTS)
		var minLegHalfLb = 0.0
		if (hasLegSep) {
			val maxNresFrom = DoubleArray(MAX_BODY_SLOTS)
			for (a in active) {
				var mx = Double.NEGATIVE_INFINITY
				for (b in active) {
					if (b != a && nres[a][b] > mx) mx = nres[a][b]
				}
				maxNresFrom[a] = if (mx.isFinite()) mx else NR_NULL_EDGE
			}
			for (a in active) {
				for (b in active) {
					if (a == b) continue
					val d = min(0.0, nres[a][b] - maxNresFrom[a])
					val lb = 0.8 * sqrt(pairAccWeight(accelOk, rmsA, a, b)) * d
					legHalfLb[a * MAX_BODY_SLOTS + b] = lb
					if (lb < minLegHalfLb) minLegHalfLb = lb
				}
			}
		}

		// Canonical leg mirror symmetry breaking (both orientations tested explicitly after B&B)
		val hasBothImuFeet = (SLOT_L_FOOT in activeSet && SLOT_R_FOOT in activeSet && slotIsImu[SLOT_L_FOOT] && slotIsImu[SLOT_R_FOOT])
		val hasNoFeet = (SLOT_L_FOOT !in activeSet && SLOT_R_FOOT !in activeSet)
		val canBreakLegSym = hasLegSep &&
			slotIsImu[SLOT_L_TH] &&
			slotIsImu[SLOT_R_TH] &&
			slotIsImu[SLOT_L_SH] &&
			slotIsImu[SLOT_R_SH] &&
			(hasNoFeet || hasBothImuFeet)

		// Preallocated zero-heap DFS scratch buffers
		val curAssign = idMap.copyOf()
		val usedRaw = BooleanArray(MAX_BODY_SLOTS)
		for (c in active) {
			if (!slotIsImu[c]) usedRaw[c] = true
		}
		val candRaw = Array(kOrd) { IntArray(MAX_BODY_SLOTS) }
		val candDelta = Array(kOrd) { DoubleArray(MAX_BODY_SLOTS) }
		val bnbCutoff = if (!blindMode && idLrSigned >= -0.12) min(initBestScore, userScore - 0.64) else initBestScore

		val state = RoleBnbState(
			ctx = ctx,
			pacer = pacer,
			order = order,
			kOrd = kOrd,
			parentDepth = parentDepth,
			parentCanon = parentCanon,
			unaryCost = unaryCost,
			edgeCost = edgeCost,
			hasSphereSide = hasSphereSide,
			activeImuSlots = activeImuSlots,
			minFromParent = minFromParent,
			minNodeUnbound = minNodeUnbound,
			hasLegSep = hasLegSep,
			dLsh = dLsh,
			dRth = dRth,
			dRsh = dRsh,
			legHalfLb = legHalfLb,
			minLegHalfLb = minLegHalfLb,
			canBreakLegSym = canBreakLegSym,
			curAssign = curAssign,
			usedRaw = usedRaw,
			candRaw = candRaw,
			candDelta = candDelta,
			bestAssign = initBestAssign,
			bestScore = initBestScore,
			bestAgree = initBestAgree,
			bnbCutoff = bnbCutoff,
			nodesVisited = 0,
			maxBnbNodes = 150_000,
		)
		dfsRoleBnb(state, 0, 0.0)
		return state
	}

	private fun resolveRoleSymmetryAndBuildResult(
		ctx: RoleVerificationContext,
		userScore: Double,
		idLrSigned: Double,
		initBestAssign: IntArray,
		initBestScore: Double,
	): RoleCheckResult {
		val slotIsImu = ctx.proc.slotIsImu
		val active = ctx.active
		val activeSet = ctx.activeSet
		val idMap = ctx.idMap
		val blindMode = ctx.blindMode

		var bestAssign = initBestAssign
		var bestScore = initBestScore
		var lrSignedM = computeRoleLrSigned(ctx, bestAssign)

		val hasLegSep = (SLOT_L_TH in activeSet && SLOT_R_TH in activeSet && SLOT_L_SH in activeSet && SLOT_R_SH in activeSet)
		val hasBothImuFeet = (SLOT_L_FOOT in activeSet && SLOT_R_FOOT in activeSet && slotIsImu[SLOT_L_FOOT] && slotIsImu[SLOT_R_FOOT])
		val hasNoFeet = (SLOT_L_FOOT !in activeSet && SLOT_R_FOOT !in activeSet)

		// Resolve full-leg L<->R mirror symmetry (including L_FT<->R_FT if both feet are IMUs)
		if (hasLegSep &&
			slotIsImu[SLOT_L_TH] &&
			slotIsImu[SLOT_R_TH] &&
			slotIsImu[SLOT_L_SH] &&
			slotIsImu[SLOT_R_SH] &&
			(hasNoFeet || hasBothImuFeet)
		) {
			val bLt = bestAssign[SLOT_L_TH]
			val bRt = bestAssign[SLOT_R_TH]
			val bLs = bestAssign[SLOT_L_SH]
			val bRs = bestAssign[SLOT_R_SH]
			val mirror = bestAssign.copyOf()
			mirror[SLOT_L_TH] = bRt
			mirror[SLOT_R_TH] = bLt
			mirror[SLOT_L_SH] = bRs
			mirror[SLOT_R_SH] = bLs
			if (hasBothImuFeet) {
				mirror[SLOT_L_FOOT] = bestAssign[SLOT_R_FOOT]
				mirror[SLOT_R_FOOT] = bestAssign[SLOT_L_FOOT]
			}
			val scMirr = scoreRoleAssignment(ctx, mirror)
			val lrMirr = -lrSignedM
			var agreeBest = (if (bLt == idMap[SLOT_L_TH]) 1 else 0) +
				(if (bRt == idMap[SLOT_R_TH]) 1 else 0) +
				(if (bLs == idMap[SLOT_L_SH]) 1 else 0) +
				(if (bRs == idMap[SLOT_R_SH]) 1 else 0)
			var agreeMirr = (if (bRt == idMap[SLOT_L_TH]) 1 else 0) +
				(if (bLt == idMap[SLOT_R_TH]) 1 else 0) +
				(if (bRs == idMap[SLOT_L_SH]) 1 else 0) +
				(if (bLs == idMap[SLOT_R_SH]) 1 else 0)
			if (hasBothImuFeet) {
				if (bestAssign[SLOT_L_FOOT] == idMap[SLOT_L_FOOT]) agreeBest++
				if (bestAssign[SLOT_R_FOOT] == idMap[SLOT_R_FOOT]) agreeBest++
				if (mirror[SLOT_L_FOOT] == idMap[SLOT_L_FOOT]) agreeMirr++
				if (mirror[SLOT_R_FOOT] == idMap[SLOT_R_FOOT]) agreeMirr++
			}
			if (abs(scMirr - bestScore) < 0.10) {
				if (lrMirr > 0.06 && lrSignedM < -0.06) {
					bestAssign = mirror
					bestScore = scMirr
					lrSignedM = lrMirr
				} else if (!blindMode && abs(lrSignedM) <= 0.06 && agreeMirr > agreeBest) {
					bestAssign = mirror
					bestScore = scMirr
					lrSignedM = lrMirr
				}
			}
		}

		// Tie-break symmetric L_UA<->R_UA and L_FT<->R_FT in assigned mode when unobservable
		if (!blindMode && SLOT_L_UA in activeSet && SLOT_R_UA in activeSet && slotIsImu[SLOT_L_UA] && slotIsImu[SLOT_R_UA]) {
			val armMirr = bestAssign.copyOf()
			armMirr[SLOT_L_UA] = bestAssign[SLOT_R_UA]
			armMirr[SLOT_R_UA] = bestAssign[SLOT_L_UA]
			val scArmMirr = scoreRoleAssignment(ctx, armMirr)
			val agCur = (if (bestAssign[SLOT_L_UA] == idMap[SLOT_L_UA]) 1 else 0) + (if (bestAssign[SLOT_R_UA] == idMap[SLOT_R_UA]) 1 else 0)
			val agMir = (if (armMirr[SLOT_L_UA] == idMap[SLOT_L_UA]) 1 else 0) + (if (armMirr[SLOT_R_UA] == idMap[SLOT_R_UA]) 1 else 0)
			if (abs(scArmMirr - bestScore) < 0.10 && agMir > agCur) {
				bestAssign = armMirr
				bestScore = scArmMirr
			}
		}
		if (!blindMode && hasBothImuFeet) {
			val ftMirr = bestAssign.copyOf()
			ftMirr[SLOT_L_FOOT] = bestAssign[SLOT_R_FOOT]
			ftMirr[SLOT_R_FOOT] = bestAssign[SLOT_L_FOOT]
			val scFtMirr = scoreRoleAssignment(ctx, ftMirr)
			val agCur = (if (bestAssign[SLOT_L_FOOT] == idMap[SLOT_L_FOOT]) 1 else 0) + (if (bestAssign[SLOT_R_FOOT] == idMap[SLOT_R_FOOT]) 1 else 0)
			val agMir = (if (ftMirr[SLOT_L_FOOT] == idMap[SLOT_L_FOOT]) 1 else 0) + (if (ftMirr[SLOT_R_FOOT] == idMap[SLOT_R_FOOT]) 1 else 0)
			if (abs(scFtMirr - bestScore) < 0.10 && agMir > agCur) {
				bestAssign = ftMirr
				bestScore = scFtMirr
			}
		}

		// Per-cycle ablation pruning in assigned mode: drop any disjoint noisy static-limb cycle (< 0.40 gain)
		if (!blindMode) {
			val cycVis = BooleanArray(MAX_BODY_SLOTS)
			val cycles = ArrayList<IntArray>()
			for (c in active) {
				if (cycVis[c] || bestAssign[c] == c) continue
				val cyc = ArrayList<Int>()
				var cur = c
				while (!cycVis[cur]) {
					cycVis[cur] = true
					cyc.add(cur)
					cur = bestAssign[cur]
				}
				if (cyc.size >= 2) cycles.add(cyc.toIntArray())
			}
			if (cycles.size >= 2) {
				for (cyc in cycles) {
					val rev = bestAssign.copyOf()
					for (s in cyc) rev[s] = idMap[s]
					val scRev = scoreRoleAssignment(ctx, rev)
					val lrRev = computeRoleLrSigned(ctx, rev)
					val breaksLr = (lrSignedM > 0.12 && lrRev < -0.06)
					if (!breaksLr && scRev - bestScore < 0.40) {
						bestAssign = rev
						bestScore = scRev
						lrSignedM = lrRev
					}
				}
			}
		}

		val margin = userScore - bestScore
		val diffFromId = active.any { bestAssign[it] != idMap[it] }
		val accept = if (blindMode) {
			diffFromId
		} else {
			diffFromId && (margin > 0.65 || (margin >= -0.05 && lrSignedM > 0.12 && idLrSigned < -0.12))
		}
		val finalMap = if (accept) bestAssign else idMap

		// Build human-readable SwapCandidate pairs via clean cycle decomposition (handles 2-cycles & k-cycles)
		val swapList = ArrayList<SwapCandidate>()
		if (accept) {
			val visited = BooleanArray(MAX_BODY_SLOTS)
			for (c in active) {
				if (visited[c] || finalMap[c] == c) continue
				val cyc = ArrayList<Int>()
				var cur = c
				while (!visited[cur]) {
					visited[cur] = true
					cyc.add(cur)
					cur = finalMap[cur]
				}
				for (ci in 0 until cyc.size - 1) {
					val a = cyc[ci]
					val b = cyc[ci + 1]
					val lbl = "${SLOT_NAMES[a]}<->${SLOT_NAMES[b]}"
					swapList.add(
						SwapCandidate(
							roleA = a,
							roleB = b,
							label = lbl,
							gapScore = margin,
							reason = if (abs(lrSignedM) > 0.12) "UnifiedSysID Bayes+LR" else "UnifiedSysID Bayes-Factor",
						),
					)
				}
			}
		}

		return RoleCheckResult(
			swapped = accept,
			permToCanonical = finalMap,
			scoreUser = userScore,
			scoreBest = bestScore,
			margin = margin,
			lrSignedM = lrSignedM,
			swapCandidates = swapList,
		)
	}

	private fun applyRolePermutationInPlace(
		proc: PreprocessedStream,
		stand: StandAnchorResult,
		pol: PolarityReport,
		perm: IntArray,
	) {
		val origQ = proc.qFilt.copyOf()
		val origA = proc.aFilt.copyOf()
		val origW = proc.wFilt.copyOf()
		val origAl = proc.alphaFilt.copyOf()
		val origOk = proc.imuOk.copyOf()
		val origPos = proc.trackerPosOpt.copyOf()
		val origIsImu = proc.slotIsImu.copyOf()
		val origHasAcc = proc.slotHasAccel.copyOf()
		val origRawIdx = proc.rawIdxForSlot.copyOf()
		val origArmsModes = proc.armsResetModes.copyOf()
		val origR0 = stand.rRaw0.copyOf()
		val origQuar = pol.quarantinedForSolver.copyOf()
		val origO24 = pol.o24Idx.copyOf()
		val rawToCanon = IntArray(MAX_BODY_SLOTS) { it }

		for (c in proc.activeSlots) {
			val r = perm[c]
			rawToCanon[r] = c
			proc.qFilt[c] = origQ[r]
			proc.aFilt[c] = origA[r]
			proc.wFilt[c] = origW[r]
			proc.alphaFilt[c] = origAl[r]
			proc.imuOk[c] = origOk[r]
			proc.trackerPosOpt[c] = origPos[r]
			proc.slotIsImu[c] = origIsImu[r]
			proc.slotHasAccel[c] = origHasAcc[r]
			proc.rawIdxForSlot[c] = origRawIdx[r]
			proc.armsResetModes[c] = origArmsModes[r]
			stand.rRaw0[c] = origR0[r]
			pol.quarantinedForSolver[c] = origQuar[r]
			pol.o24Idx[c] = origO24[r]
		}
		if (pol.faults.isNotEmpty()) {
			pol.faults = pol.faults.map { f ->
				val newSlot = if (f.slot in 0 until MAX_BODY_SLOTS) rawToCanon[f.slot] else f.slot
				f.copy(slot = newSlot)
			}
		}
	}

	// -----------------------------------------------------------------------
	// Stage 2: Per-Chain Pose-Space FPS ("White Balls on Water") + Foot Mobility
	// -----------------------------------------------------------------------

	private class FpsResult(
		val idx: IntArray,
		val w: DoubleArray,
		val nEff: Double,
	)

	private fun fpsWhiteBalls(
		z: DoubleArray, // n * d
		n: Int,
		d: Int,
		validW: DoubleArray,
		h: Double,
		maxBalls: Int,
		uniformSampling: Boolean,
	): FpsResult {
		var goodCnt = 0
		for (i in 0 until n) if (validW[i] > 0.04) goodCnt++
		val good = if (goodCnt > 0) {
			val g = IntArray(goodCnt)
			var p = 0
			for (i in 0 until n) if (validW[i] > 0.04) g[p++] = i
			g
		} else {
			IntArray(n) { it }
		}
		val m = good.size
		if (m == 0) return FpsResult(IntArray(0), DoubleArray(0), 0.0)

		if (!uniformSampling) {
			val idx = if (m <= maxBalls) {
				good
			} else {
				IntArray(maxBalls) { j ->
					good[((j.toLong() * (m - 1).toLong()) / (maxBalls - 1).toLong()).toInt()]
				}
			}
			val w = DoubleArray(idx.size) { validW[idx[it]] }
			val wSum = w.sum()
			if (wSum > 1e-9) {
				val scale = min(idx.size.toDouble(), 80.0) / wSum
				for (i in w.indices) w[i] *= scale
			}
			return FpsResult(idx, w, w.sum())
		}

		if (m <= 1) {
			val w = doubleArrayOf(validW[good[0]])
			return FpsResult(good, w, w[0])
		}

		// Component-wise median in pose space to pick calm representative start ball
		val med = DoubleArray(d)
		val colBuf = DoubleArray(m)
		for (c in 0 until d) {
			for (i in 0 until m) colBuf[i] = z[good[i] * d + c]
			med[c] = IkMath.medianInPlace(colBuf, m)
		}
		var start = 0
		var bestStartScore = Double.POSITIVE_INFINITY
		for (i in 0 until m) {
			val zOff = good[i] * d
			var d0 = 0.0
			for (c in 0 until d) {
				val diff = z[zOff + c] - med[c]
				d0 += diff * diff
			}
			val sc = d0 / (validW[good[i]] + 1e-3)
			if (sc < bestStartScore) {
				bestStartScore = sc
				start = i
			}
		}

		val chosen = IntArray(min(maxBalls, m))
		var nChosen = 1
		chosen[0] = start
		val minD2 = DoubleArray(m)
		val sOff = good[start] * d
		for (i in 0 until m) {
			val iOff = good[i] * d
			var d2 = 0.0
			for (c in 0 until d) {
				val diff = z[iOff + c] - z[sOff + c]
				d2 += diff * diff
			}
			minD2[i] = d2
		}
		val r2 = h * h
		while (nChosen < maxBalls) {
			var nxt = -1
			var bestVal = -1.0
			for (i in 0 until m) {
				if (validW[good[i]] <= 0.18) continue
				val v = minD2[i]
				if (v > bestVal) {
					bestVal = v
					nxt = i
				}
			}
			if (nxt < 0 || minD2[nxt] < r2) break
			chosen[nChosen++] = nxt
			val nOff = good[nxt] * d
			for (i in 0 until m) {
				val iOff = good[i] * d
				var d2 = 0.0
				for (c in 0 until d) {
					val diff = z[iOff + c] - z[nOff + c]
					d2 += diff * diff
				}
				if (d2 < minD2[i]) minD2[i] = d2
			}
		}
		// Clean low-dimensional pose manifolds (e.g. disciplined planar squats/bends) span large pose arcs with
		// modest volumetric ball count at nominal h; refine down to 0.18*h (above static jitter) ONLY when genuine
		// multi-pose motion filled 8..35 balls, matching real-capture ~130-ball density without inflating
		// tiny 1D/static captures (< 8) or over-packing rich noisy real captures (> 35).
		val targetRefinedBalls = min(maxBalls, 130)
		if (nChosen in 8..35 && nChosen < targetRefinedBalls) {
			val r2Fine = (0.18 * h) * (0.18 * h)
			while (nChosen < targetRefinedBalls) {
				var nxt = -1
				var bestVal = -1.0
				for (i in 0 until m) {
					if (validW[good[i]] <= 0.18) continue
					val v = minD2[i]
					if (v > bestVal) {
						bestVal = v
						nxt = i
					}
				}
				if (nxt < 0 || minD2[nxt] < r2Fine) break
				chosen[nChosen++] = nxt
				val nOff = good[nxt] * d
				for (i in 0 until m) {
					val iOff = good[i] * d
					var d2 = 0.0
					for (c in 0 until d) {
						val diff = z[iOff + c] - z[nOff + c]
						d2 += diff * diff
					}
					if (d2 < minD2[i]) minD2[i] = d2
				}
			}
		}

		val idx = IntArray(nChosen) { good[chosen[it]] }
		idx.sort()

		// Voronoi cell support mass for smooth spike damping
		val kBalls = idx.size
		val ballSumW = DoubleArray(kBalls)
		for (i in 0 until m) {
			val gIdx = good[i]
			val iOff = gIdx * d
			var bestB = 0
			var bestD2 = Double.POSITIVE_INFINITY
			for (b in 0 until kBalls) {
				val bOff = idx[b] * d
				var d2 = 0.0
				for (c in 0 until d) {
					val diff = z[iOff + c] - z[bOff + c]
					d2 += diff * diff
				}
				if (d2 < bestD2) {
					bestD2 = d2
					bestB = b
				}
			}
			ballSumW[bestB] += validW[gIdx]
		}
		val wBall = DoubleArray(kBalls) { b ->
			val damp = ballSumW[b] / (ballSumW[b] + 1.5)
			(damp * validW[idx[b]]).coerceIn(0.05, 1.0)
		}
		return FpsResult(idx, wBall, wBall.sum())
	}

	private class ArmCoresetData(
		val side: Int,
		val sign: Double,
		val slot: Int,
		val m: Int,
		val tSec: DoubleArray,
		val w: DoubleArray,
		val pHmd: DoubleArray, // m * 3
		val rHmd: DoubleArray, // m * 9
		val pHand: DoubleArray, // m * 3
		val rtCh: DoubleArray, // m * 9
		val rtUa: DoubleArray, // m * 9
		val rHand: DoubleArray? = null, // m * 9 optional filtered controller/hand rotation
		val needReset: BooleanArray? = null, // m optional controller needReset
		val handRotUsable: Boolean = false,
		var usesWristPos: Boolean = false,
	)

	private class ChainCoresets(
		// Head R1
		val mHead: Int,
		val headW: DoubleArray,
		val headEp: IntArray,
		val pHmdHead: DoubleArray,
		val rHmdHead: DoubleArray,
		val headTurnFrames: Int,
		// Lower R2/R3/R6
		val mLower: Int,
		val lowerIdx: IntArray,
		val lowerT: DoubleArray,
		val lowerW: DoubleArray,
		val lowerSpL: DoubleArray,
		val lowerSpR: DoubleArray,
		val footQL: DoubleArray, // max(0, mLower - 1)
		val footQR: DoubleArray,
		val pHmdLower: DoubleArray,
		val rHmdLower: DoubleArray,
		val vHmdLowerXZ: DoubleArray,
		val vHmdLowerY: DoubleArray,
		val rtLower: Array<DoubleArray?>, // MAX_BODY_SLOTS x (mLower * 9)
		val wLower: Array<DoubleArray?>, // MAX_BODY_SLOTS x (mLower * 3)
		val optPosLower: Array<DoubleArray?>, // optional 6-DoF optical world pos on lower balls
		val squatBendFrames: Int,
		// Arms R4
		val arms: List<ArmCoresetData>,
		val totalArmFrames: Int,
		// zpSVF4 R5
		val mSvf: Int,
		val svfT: DoubleArray,
		val svfW: DoubleArray,
		val aHmdSvf: DoubleArray,
		val kHmdSvf: DoubleArray,
		val aSvf: Array<DoubleArray?>, // MAX_BODY_SLOTS x (mSvf * 3)
		val ktSvf: Array<DoubleArray?>, // MAX_BODY_SLOTS x (mSvf * 9)
		val svfIsWalk: BooleanArray, // mSvf upright forward-walk mask
		// Diagnostics computed before releasing full stream
		val peakTiltDeg: DoubleArray,
		val planarity: DoubleArray,
		val tiltSignCancelled: BooleanArray,
		val walkFwdSamples: Int,
		val robustPsiBody0ForChest: Double?, // computed across all upright frames once phi_CH known
	)

	private fun computeSlotRt11(
		proc: PreprocessedStream,
		stand: StandAnchorResult,
		slot: Int,
		frame: Int,
		rTmp: DoubleArray,
	): Double {
		val qf = proc.qFilt[slot]!!
		val r0 = stand.rRaw0[slot]
		val qo = frame * 4
		IkMath.quatToMat3(qf[qo].toDouble(), qf[qo + 1].toDouble(), qf[qo + 2].toDouble(), qf[qo + 3].toDouble(), rTmp, 0)
		return (rTmp[3] * r0[3] + rTmp[4] * r0[4] + rTmp[5] * r0[5]).coerceIn(-1.0, 1.0)
	}

	private fun computePlantedAndRockerRates(
		proc: PreprocessedStream,
		stand: StandAnchorResult,
		activeSet: Set<Int>,
		sPlantL: DoubleArray,
		sPlantR: DoubleArray,
		mFootRateL: DoubleArray,
		mFootRateR: DoubleArray,
		rockRateL: DoubleArray,
		rockRateR: DoubleArray,
		legImuOkL: BooleanArray,
		legImuOkR: BooleanArray,
	) {
		val n = proc.n
		val smWin = max(3, (0.18 * proc.fs).roundToInt())
		val aBuf = DoubleArray(n)
		val wBuf = DoubleArray(n)
		val wyBuf = DoubleArray(n)
		val aSm = DoubleArray(n)
		val wSm = DoubleArray(n)
		val wySm = DoubleArray(n)
		val rTmp = DoubleArray(9)
		val chOk = if (SLOT_CHEST in activeSet) proc.imuOk[SLOT_CHEST] else null
		val hpOk = if (SLOT_HIP in activeSet) proc.imuOk[SLOT_HIP] else null
		val shSlots = intArrayOf(SLOT_L_SH, SLOT_R_SH)
		val thSlots = intArrayOf(SLOT_L_TH, SLOT_R_TH)
		for (sIdx in 0 until 2) {
			val shK = shSlots[sIdx]
			val thK = thSlots[sIdx]
			if (shK !in activeSet) continue
			val aSh = proc.aFilt[shK]
			val wSh = proc.wFilt[shK]!!
			val shOk = proc.imuOk[shK]
			val thOk = if (thK in activeSet) proc.imuOk[thK] else null
			for (i in 0 until n) {
				if (shOk != null && !shOk[i]) {
					aBuf[i] = 0.0
					wBuf[i] = 0.0
					wyBuf[i] = 0.0
					continue
				}
				val o = i * 3
				aBuf[i] = if (aSh != null) {
					sqrt(aSh[o] * aSh[o] + aSh[o + 1] * aSh[o + 1] + aSh[o + 2] * aSh[o + 2]).toDouble()
				} else {
					0.0
				}
				val wx = wSh[o].toDouble()
				val wy = wSh[o + 1].toDouble()
				val wz = wSh[o + 2].toDouble()
				wBuf[i] = sqrt(wx * wx + wy * wy + wz * wz)
				wyBuf[i] = abs(wy)
			}
			rollingMeanSame(aBuf, smWin, aSm)
			rollingMeanSame(wBuf, smWin, wSm)
			rollingMeanSame(wyBuf, smWin, wySm)
			val spDst = if (sIdx == 0) sPlantL else sPlantR
			val mrDst = if (sIdx == 0) mFootRateL else mFootRateR
			val rockDst = if (sIdx == 0) rockRateL else rockRateR
			val legOkDst = if (sIdx == 0) legImuOkL else legImuOkR
			for (i in 0 until n) {
				val legImuOk = (shOk == null || shOk[i]) &&
					(thOk == null || thOk[i]) &&
					(chOk == null || chOk[i]) &&
					(hpOk == null || hpOk[i])
				legOkDst[i] = legImuOk
				val rShY = computeSlotRt11(proc, stand, shK, i, rTmp)
				val rThY = if (thK in activeSet) computeSlotRt11(proc, stand, thK, i, rTmp) else 1.0
				val wUp = sigmoid((rShY - 0.52) / 0.08)
				val wThNotInv = sigmoid((rThY + 0.15) / 0.15)
				val exWPl = max(0.0, wSm[i] - 0.85)
				spDst[i] = if (proc.hmdOk[i] && legImuOk) {
					exp(-0.5 * (aSm[i] / 1.15) * (aSm[i] / 1.15)) *
						exp(-0.5 * (exWPl / 1.45) * (exWPl / 1.45)) *
						wUp *
						wThNotInv
				} else {
					0.0
				}
				val exA = softplus(aSm[i] - 0.80, 7.0)
				val exW = softplus(wSm[i] - 0.95, 6.0)
				val exWy = softplus(wySm[i] - 0.55, 7.0)
				val exUp = softplus(0.68 - rShY, 12.0)
				mrDst[i] = (exA / 0.80) *
					(exA / 0.80) +
					(exW / 1.05) *
					(exW / 1.05) +
					(exWy / 0.70) *
					(exWy / 0.70) +
					(exUp / 0.20) *
					(exUp / 0.20)
				val vx = if (proc.hmdOk[i]) {
					hypot(proc.hmdVel[i * 3 + 0].toDouble(), proc.hmdVel[i * 3 + 2].toDouble())
				} else {
					0.0
				}
				val vWalk = (vx * vx) / (vx * vx + 0.20 * 0.20)
				val rRockSq = (0.050 * 0.050) * vWalk
				val rPivSq = 0.040 * 0.040
				rockDst[i] = if (shOk == null || shOk[i]) (rRockSq * wBuf[i] + rPivSq * wyBuf[i]) else 0.0
			}
		}
		// Monotonic heel-toe rocker / pivot foot progression requires single-support unweighting of the opposite leg;
		// during double-support flat-foot squats (both sPlantL and sPlantR > 0.9), dorsiflexion is reversible with zero net drift.
		if (SLOT_L_SH in activeSet && SLOT_R_SH in activeSet) {
			for (i in 0 until n) {
				rockRateL[i] *= sigmoid((0.55 - sPlantR[i]) / 0.06)
				rockRateR[i] *= sigmoid((0.55 - sPlantL[i]) / 0.06)
			}
		}
	}

	private fun buildLowerValidImuMask(
		proc: PreprocessedStream,
		activeSet: Set<Int>,
	): BooleanArray {
		val n = proc.n
		val coreOk = BooleanArray(n)
		coreOk.fill(true)
		val coreSlots = intArrayOf(SLOT_CHEST, SLOT_WAIST, SLOT_HIP, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH)
		for (s in coreSlots) {
			if (s !in activeSet) continue
			val okArr = proc.imuOk[s] ?: continue
			for (i in 0 until n) {
				if (!okArr[i]) coreOk[i] = false
			}
		}
		val footSlots = intArrayOf(SLOT_L_FOOT, SLOT_R_FOOT)
		var hasFootMask = false
		for (s in footSlots) {
			if (s in activeSet && proc.imuOk[s] != null) hasFootMask = true
		}
		if (!hasFootMask) return coreOk
		val allOk = coreOk.copyOf()
		for (s in footSlots) {
			if (s !in activeSet) continue
			val okArr = proc.imuOk[s] ?: continue
			for (i in 0 until n) {
				if (!okArr[i]) allOk[i] = false
			}
		}
		var allCnt = 0
		for (i in 0 until n) {
			if (allOk[i]) allCnt++
		}
		return if (allCnt >= 10) allOk else coreOk
	}

	private fun buildChainCoresets(
		proc: PreprocessedStream,
		stand: StandAnchorResult,
		uniformSampling: Boolean,
		pacer: CooperativePacer?,
		excludeMask: BooleanArray? = null,
	): ChainCoresets {
		val n = proc.n
		val activeSet = proc.activeSlots.toSet()
		val rTmp = DoubleArray(9)
		val rtTmp = DoubleArray(9)

		// 1. Body stillness score for Head-Neck R1 (ZERO HMD speed gate!)
		val sBodyStill = DoubleArray(n)
		val wChArr = proc.wFilt[SLOT_CHEST]
		val wHpArr = proc.wFilt[SLOT_HIP]
		val aChArr = proc.aFilt[SLOT_CHEST]
		val chOkH = proc.imuOk[SLOT_CHEST]
		val hpOkH = proc.imuOk[SLOT_HIP]
		for (i in 0 until n) {
			if (!proc.hmdOk[i] || (chOkH != null && !chOkH[i]) || (hpOkH != null && !hpOkH[i])) continue
			val o = i * 3
			val wCh = if (wChArr != null) sqrt(wChArr[o] * wChArr[o] + wChArr[o + 1] * wChArr[o + 1] + wChArr[o + 2] * wChArr[o + 2]).toDouble() else 0.0
			val wHp = if (wHpArr != null) sqrt(wHpArr[o] * wHpArr[o] + wHpArr[o + 1] * wHpArr[o + 1] + wHpArr[o + 2] * wHpArr[o + 2]).toDouble() else 0.0
			val aCh = if (aChArr != null) sqrt(aChArr[o] * aChArr[o] + aChArr[o + 1] * aChArr[o + 1] + aChArr[o + 2] * aChArr[o + 2]).toDouble() else 0.0
			sBodyStill[i] = exp(-0.5 * (wCh / 0.30) * (wCh / 0.30)) *
				exp(-0.5 * (wHp / 0.30) * (wHp / 0.30)) *
				exp(-0.5 * (aCh / 0.60) * (aCh / 0.60))
		}
		val headEpAll = IntArray(n)
		var epId = 0
		var inGap = false
		var gapLen = 0
		val minHeadGap = max(1, (0.35 * proc.fs).roundToInt())
		for (i in 0 until n) {
			if (sBodyStill[i] < 0.25) {
				gapLen++
				if (gapLen >= minHeadGap) inGap = true
			} else {
				if (inGap) {
					epId++
					inGap = false
				}
				gapLen = 0
			}
			headEpAll[i] = epId
		}

		// Head pose feature log(R_hmd * R_hmd0^T)
		val zHead = DoubleArray(n * 3)
		var headTurnFrames = 0
		for (i in 0 until n) {
			val qo = i * 4
			IkMath.quatToMat3(
				proc.hmdQuat[qo].toDouble(),
				proc.hmdQuat[qo + 1].toDouble(),
				proc.hmdQuat[qo + 2].toDouble(),
				proc.hmdQuat[qo + 3].toDouble(),
				rTmp,
				0,
			)
			IkMath.mat3MulTransB(rTmp, 0, stand.rHmd0, 0, rtTmp, 0)
			IkMath.so3Log(rtTmp, 0, zHead, i * 3)
			val ang = sqrt(zHead[i * 3] * zHead[i * 3] + zHead[i * 3 + 1] * zHead[i * 3 + 1] + zHead[i * 3 + 2] * zHead[i * 3 + 2])
			if (sBodyStill[i] > 0.35 && ang > 0.20) headTurnFrames++
		}
		val headFps = fpsWhiteBalls(zHead, n, 3, sBodyStill, h = 0.14, maxBalls = 180, uniformSampling = uniformSampling)

		// 2. Purely shin-driven planted score s_plant, shuffle mobility rate m_foot_rate, and rocker rate
		val sPlantL = DoubleArray(n)
		val sPlantR = DoubleArray(n)
		val mFootRateL = DoubleArray(n)
		val mFootRateR = DoubleArray(n)
		val rockRateL = DoubleArray(n)
		val rockRateR = DoubleArray(n)
		val legImuOkL = BooleanArray(n)
		val legImuOkR = BooleanArray(n)
		legImuOkL.fill(true)
		legImuOkR.fill(true)
		val dtWork = 1.0 / max(proc.fs, 1.0)
		computePlantedAndRockerRates(
			proc = proc,
			stand = stand,
			activeSet = activeSet,
			sPlantL = sPlantL,
			sPlantR = sPlantR,
			mFootRateL = mFootRateL,
			mFootRateR = mFootRateR,
			rockRateL = rockRateL,
			rockRateR = rockRateR,
			legImuOkL = legImuOkL,
			legImuOkR = legImuOkR,
		)

		// Per-tracker diagnostics (peakTiltDeg, planarity, tiltSignCancelled, walkFwdSamples) computed cleanly on stream
		// Row 1 of rtTmp (rtTmp[3], rtTmp[4], rtTmp[5]) = rtTmp^T * e_y is identically invariant to arbitrary body-Y turns.
		val peakTiltDeg = DoubleArray(MAX_BODY_SLOTS)
		val planarity = DoubleArray(MAX_BODY_SLOTS)
		val tiltSignCancelled = BooleanArray(MAX_BODY_SLOTS)
		val scOut4 = DoubleArray(4)
		val gxBuf = DoubleArray(n)
		val gzBuf = DoubleArray(n)
		val tiltBuf = DoubleArray(n)
		val isUprightWalk = BooleanArray(n)
		val thTiltAvg = DoubleArray(n)
		run {
			val hasLTh = SLOT_L_TH in activeSet
			val hasRTh = SLOT_R_TH in activeSet
			if (hasLTh || hasRTh) {
				val thValidCnt = IntArray(n)
				for (thK in intArrayOf(SLOT_L_TH, SLOT_R_TH)) {
					if (thK !in activeSet) continue
					val qf = proc.qFilt[thK]!!
					val r0 = stand.rRaw0[thK]
					val thOk = proc.imuOk[thK]
					for (i in 0 until n) {
						if (thOk != null && !thOk[i]) continue
						val qo = i * 4
						IkMath.quatToMat3(qf[qo].toDouble(), qf[qo + 1].toDouble(), qf[qo + 2].toDouble(), qf[qo + 3].toDouble(), rTmp, 0)
						val uy = (rTmp[3] * r0[3] + rTmp[4] * r0[4] + rTmp[5] * r0[5]).coerceIn(-1.0, 1.0)
						thTiltAvg[i] += acos(uy) * IkDefaults.RAD_TO_DEG
						thValidCnt[i]++
					}
				}
				for (i in 0 until n) {
					if (thValidCnt[i] > 0) thTiltAvg[i] /= thValidCnt[i].toDouble()
				}
			}
			for (i in 0 until n) {
				if (!proc.hmdOk[i]) continue
				val vxz = hypot(proc.hmdVel[i * 3 + 0].toDouble(), proc.hmdVel[i * 3 + 2].toDouble())
				if (vxz > 0.35 && proc.hmdPos[i * 3 + 1].toDouble() >= stand.yHighP95 - 0.24 && thTiltAvg[i] < 25.0) {
					isUprightWalk[i] = true
				}
			}
		}
		for (k in proc.activeSlots) {
			val qf = proc.qFilt[k]!!
			val r0 = stand.rRaw0[k]
			val kOk = proc.imuOk[k]
			var pk = 0.0
			var sxxAct = 0.0
			var sxzAct = 0.0
			var szzAct = 0.0
			var nAct = 0
			var sxxAll = 0.0
			var sxzAll = 0.0
			var szzAll = 0.0
			var bestBoutPlan = 0.0
			var bSxx = 0.0
			var bSxz = 0.0
			var bSzz = 0.0
			var bPeak = 0.0
			var bCnt = 0
			for (i in 0 until n) {
				if (kOk != null && !kOk[i]) {
					gxBuf[i] = 0.0
					gzBuf[i] = 0.0
					tiltBuf[i] = -1.0
					if (bPeak >= 15.0 && bCnt >= 5) {
						IkMath.svd2x2ScatterInto(bSxx, bSxz, bSzz, scOut4)
						val bp = if (scOut4[2] > 1e-12) sqrt(scOut4[2]) / max(sqrt(scOut4[3]), 1e-6) else 0.0
						if (bp > bestBoutPlan) bestBoutPlan = bp
					}
					bSxx = 0.0
					bSxz = 0.0
					bSzz = 0.0
					bPeak = 0.0
					bCnt = 0
					continue
				}
				val qo = i * 4
				IkMath.quatToMat3(qf[qo].toDouble(), qf[qo + 1].toDouble(), qf[qo + 2].toDouble(), qf[qo + 3].toDouble(), rTmp, 0)
				IkMath.mat3MulTransB(rTmp, 0, r0, 0, rtTmp, 0)
				val uy = rtTmp[4].coerceIn(-1.0, 1.0)
				val tilt = acos(uy) * IkDefaults.RAD_TO_DEG
				if (tilt > pk) pk = tilt
				val gx = rtTmp[3]
				val gz = rtTmp[5]
				gxBuf[i] = gx
				gzBuf[i] = gz
				tiltBuf[i] = tilt
				sxxAll += gx * gx
				sxzAll += gx * gz
				szzAll += gz * gz
				if (tilt >= 3.0) {
					sxxAct += gx * gx
					sxzAct += gx * gz
					szzAct += gz * gz
					nAct++
				}
				if (!isUprightWalk[i] && tilt >= 5.0) {
					if (tilt > bPeak) bPeak = tilt
					bSxx += gx * gx
					bSxz += gx * gz
					bSzz += gz * gz
					bCnt++
				} else {
					if (bPeak >= 15.0 && bCnt >= 5) {
						IkMath.svd2x2ScatterInto(bSxx, bSxz, bSzz, scOut4)
						val bp = if (scOut4[2] > 1e-12) sqrt(scOut4[2]) / max(sqrt(scOut4[3]), 1e-6) else 0.0
						if (bp > bestBoutPlan) bestBoutPlan = bp
					}
					bSxx = 0.0
					bSxz = 0.0
					bSzz = 0.0
					bPeak = 0.0
					bCnt = 0
				}
			}
			if (bPeak >= 15.0 && bCnt >= 5) {
				IkMath.svd2x2ScatterInto(bSxx, bSxz, bSzz, scOut4)
				val bp = if (scOut4[2] > 1e-12) sqrt(scOut4[2]) / max(sqrt(scOut4[3]), 1e-6) else 0.0
				if (bp > bestBoutPlan) bestBoutPlan = bp
			}
			peakTiltDeg[k] = pk
			if (bestBoutPlan > 0.0) {
				planarity[k] = bestBoutPlan
			} else {
				if (nAct >= 5) {
					IkMath.svd2x2ScatterInto(sxxAct, sxzAct, szzAct, scOut4)
				} else {
					IkMath.svd2x2ScatterInto(sxxAll, sxzAll, szzAll, scOut4)
				}
				planarity[k] = if (scOut4[2] > 1e-12) sqrt(scOut4[2]) / max(sqrt(scOut4[3]), 1e-6) else 0.0
			}
			if (pk >= 10.0 && nAct >= 5) {
				val deepCut = 0.70 * pk
				var sxDeep = 0.0
				var szDeep = 0.0
				var nDeep = 0
				for (i in 0 until n) {
					if (tiltBuf[i] >= deepCut) {
						sxDeep += gxBuf[i]
						szDeep += gzBuf[i]
						nDeep++
					}
				}
				if (nDeep > 0) {
					val signNorm = hypot(sxDeep / nDeep, szDeep / nDeep)
					val rmsTilt = sqrt(max(0.0, (sxxAct + szzAct) / nAct))
					if (signNorm < max(0.08, 0.25 * rmsTilt)) {
						tiltSignCancelled[k] = true
					}
				}
			}
		}

		var walkFwdSamples = 0
		var squatBendFrames = 0
		for (i in 0 until n) {
			if (!proc.hmdOk[i]) continue
			val vxz = hypot(proc.hmdVel[i * 3 + 0].toDouble(), proc.hmdVel[i * 3 + 2].toDouble())
			if (vxz > 0.20) walkFwdSamples++
			val dy = stand.yHighP95 - proc.hmdPos[i * 3 + 1].toDouble()
			if (dy > 0.08 && max(sPlantL[i], sPlantR[i]) > 0.3) squatBendFrames++
		}

		// Lower-body pose feature for FPS
		val lowerFeatureSlots = intArrayOf(SLOT_CHEST, SLOT_WAIST, SLOT_HIP, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH)
			.filter { it in activeSet }.toIntArray()
		val hasCh = SLOT_CHEST in activeSet
		val dLow = lowerFeatureSlots.size + 1 + (if (hasCh) 2 else 0)
		val invScaleLow = 1.0 / sqrt((lowerFeatureSlots.size + 1).toDouble())
		val zLower = DoubleArray(n * dLow)
		for (si in lowerFeatureSlots.indices) {
			val k = lowerFeatureSlots[si]
			val qf = proc.qFilt[k]!!
			val r0 = stand.rRaw0[k]
			for (i in 0 until n) {
				val qo = i * 4
				IkMath.quatToMat3(qf[qo].toDouble(), qf[qo + 1].toDouble(), qf[qo + 2].toDouble(), qf[qo + 3].toDouble(), rTmp, 0)
				val rt11 = (rTmp[3] * r0[3] + rTmp[4] * r0[4] + rTmp[5] * r0[5]).coerceIn(-1.0, 1.0)
				zLower[i * dLow + si] = acos(rt11) * invScaleLow
			}
		}
		for (i in 0 until n) {
			val base = i * dLow + lowerFeatureSlots.size
			zLower[base] = ((stand.yHighP95 - proc.hmdPos[i * 3 + 1].toDouble()) / 0.35) * invScaleLow
			if (hasCh) {
				val qf = proc.qFilt[SLOT_CHEST]!!
				val r0 = stand.rRaw0[SLOT_CHEST]
				val qo = i * 4
				IkMath.quatToMat3(qf[qo].toDouble(), qf[qo + 1].toDouble(), qf[qo + 2].toDouble(), qf[qo + 3].toDouble(), rTmp, 0)
				val rt01 = rTmp[0] * r0[3] + rTmp[1] * r0[4] + rTmp[2] * r0[5]
				val rt21 = rTmp[6] * r0[3] + rTmp[7] * r0[4] + rTmp[8] * r0[5]
				zLower[base + 1] = 0.15 * rt01 * invScaleLow
				zLower[base + 2] = 0.15 * rt21 * invScaleLow
			}
		}
		val lowerImuOk = buildLowerValidImuMask(proc, activeSet)
		val hasAnyShin = SLOT_L_SH in activeSet || SLOT_R_SH in activeSet
		val sLowerValid = DoubleArray(n)
		for (i in 0 until n) {
			if ((excludeMask != null && excludeMask[i]) || !proc.hmdOk[i] || !lowerImuOk[i]) {
				sPlantL[i] = 0.0
				sPlantR[i] = 0.0
				sLowerValid[i] = 0.0
			} else if (hasAnyShin) {
				sLowerValid[i] = max(sPlantL[i], sPlantR[i])
			} else {
				sLowerValid[i] = 1.0
			}
		}
		val lowFps = fpsWhiteBalls(zLower, n, dLow, sLowerValid, h = 0.055, maxBalls = 220, uniformSampling = uniformSampling)

		// Guarantee stand anchor i0 is represented in lower coreset
		var lowerIdx = lowFps.idx
		var lowerW = lowFps.w
		if (lowerIdx.none { it == stand.i0 }) {
			val ins = lowerIdx.binarySearch(stand.i0).let { if (it < 0) -(it + 1) else it }
			val newIdx = IntArray(lowerIdx.size + 1)
			val newW = DoubleArray(lowerW.size + 1)
			System.arraycopy(lowerIdx, 0, newIdx, 0, ins)
			System.arraycopy(lowerW, 0, newW, 0, ins)
			newIdx[ins] = stand.i0
			newW[ins] = 1.0
			System.arraycopy(lowerIdx, ins, newIdx, ins + 1, lowerIdx.size - ins)
			System.arraycopy(lowerW, ins, newW, ins + 1, lowerW.size - ins)
			lowerIdx = newIdx
			lowerW = newW
		}
		val mLower = lowerIdx.size

		// Prefix-sum transition variance foot_Q[m] [m^2]
		val footQL = DoubleArray(max(0, mLower - 1)) { 1e-4 }
		val footQR = DoubleArray(max(0, mLower - 1)) { 1e-4 }
		if (mLower > 1) {
			val csumL = DoubleArray(n + 1)
			val csumR = DoubleArray(n + 1)
			val csumRockL = DoubleArray(n + 1)
			val csumRockR = DoubleArray(n + 1)
			val csumBadL = IntArray(n + 1)
			val csumBadR = IntArray(n + 1)
			for (i in 0 until n) {
				csumL[i + 1] = csumL[i] + mFootRateL[i] * dtWork
				csumR[i + 1] = csumR[i] + mFootRateR[i] * dtWork
				csumRockL[i + 1] = csumRockL[i] + rockRateL[i] * dtWork
				csumRockR[i + 1] = csumRockR[i] + rockRateR[i] * dtWork
				csumBadL[i + 1] = csumBadL[i] + (if (proc.hmdOk[i] && legImuOkL[i]) 0 else 1)
				csumBadR[i + 1] = csumBadR[i] + (if (proc.hmdOk[i] && legImuOkR[i]) 0 else 1)
			}
			for (m in 0 until mLower - 1) {
				val iA = lowerIdx[m]
				val iB = lowerIdx[m + 1]
				val dtL = max(proc.tSec[iB] - proc.tSec[iA], dtWork)
				val sL = max(0.0, csumL[iB] - csumL[iA])
				val sR = max(0.0, csumR[iB] - csumR[iA])
				val rockL = max(0.0, csumRockL[iB] - csumRockL[iA])
				val rockR = max(0.0, csumRockR[iB] - csumRockR[iA])
				val gapBreakQL = if (csumBadL[iB] > csumBadL[iA]) 4.0 else 0.0
				val gapBreakQR = if (csumBadR[iB] > csumBadR[iA]) 4.0 else 0.0
				footQL[m] = (0.0025 * 0.0025) * dtL + (0.30 * 0.30) * sL + rockL + gapBreakQL
				footQR[m] = (0.0025 * 0.0025) * dtL + (0.30 * 0.30) * sR + rockR + gapBreakQR
			}
		}

		// Extract FP64 lower chain arrays
		val lowerT = DoubleArray(mLower) { proc.tSec[lowerIdx[it]] }
		val lowerSpL = DoubleArray(mLower) { sPlantL[lowerIdx[it]] }
		val lowerSpR = DoubleArray(mLower) { sPlantR[lowerIdx[it]] }
		val pHmdLower = DoubleArray(mLower * 3)
		val rHmdLower = DoubleArray(mLower * 9)
		val vHmdLowerXZ = DoubleArray(mLower)
		val vHmdLowerY = DoubleArray(mLower)
		for (m in 0 until mLower) {
			val f = lowerIdx[m]
			pHmdLower[m * 3 + 0] = proc.hmdPos[f * 3 + 0].toDouble()
			pHmdLower[m * 3 + 1] = proc.hmdPos[f * 3 + 1].toDouble()
			pHmdLower[m * 3 + 2] = proc.hmdPos[f * 3 + 2].toDouble()
			IkMath.quatToMat3(
				proc.hmdQuat[f * 4 + 0].toDouble(),
				proc.hmdQuat[f * 4 + 1].toDouble(),
				proc.hmdQuat[f * 4 + 2].toDouble(),
				proc.hmdQuat[f * 4 + 3].toDouble(),
				rHmdLower,
				m * 9,
			)
			vHmdLowerXZ[m] = hypot(proc.hmdVel[f * 3 + 0].toDouble(), proc.hmdVel[f * 3 + 2].toDouble())
			vHmdLowerY[m] = abs(proc.hmdVel[f * 3 + 1].toDouble())
		}
		val rtLower = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
		val wLower = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
		val optPosLower = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
		for (k in proc.activeSlots) {
			val rtk = DoubleArray(mLower * 9)
			val wk = DoubleArray(mLower * 3)
			val qf = proc.qFilt[k]!!
			val wf = proc.wFilt[k]!!
			val r0 = stand.rRaw0[k]
			for (m in 0 until mLower) {
				val f = lowerIdx[m]
				val qo = f * 4
				IkMath.quatToMat3(qf[qo].toDouble(), qf[qo + 1].toDouble(), qf[qo + 2].toDouble(), qf[qo + 3].toDouble(), rTmp, 0)
				IkMath.mat3MulTransB(rTmp, 0, r0, 0, rtk, m * 9)
				wk[m * 3 + 0] = wf[f * 3 + 0].toDouble()
				wk[m * 3 + 1] = wf[f * 3 + 1].toDouble()
				wk[m * 3 + 2] = wf[f * 3 + 2].toDouble()
			}
			rtLower[k] = rtk
			wLower[k] = wk
			val op = proc.trackerPosOpt[k]
			if (op != null) {
				val sliced = DoubleArray(mLower * 3)
				for (m in 0 until mLower) {
					val f = lowerIdx[m]
					sliced[m * 3 + 0] = op[f * 3 + 0].toDouble()
					sliced[m * 3 + 1] = op[f * 3 + 1].toDouble()
					sliced[m * 3 + 2] = op[f * 3 + 2].toDouble()
				}
				optPosLower[k] = sliced
			}
		}

		// Extract FP64 head chain arrays
		val mHead = headFps.idx.size
		val pHmdHead = DoubleArray(mHead * 3)
		val rHmdHead = DoubleArray(mHead * 9)
		val headEp = IntArray(mHead)
		for (m in 0 until mHead) {
			val f = headFps.idx[m]
			headEp[m] = headEpAll[f]
			pHmdHead[m * 3 + 0] = proc.hmdPos[f * 3 + 0].toDouble()
			pHmdHead[m * 3 + 1] = proc.hmdPos[f * 3 + 1].toDouble()
			pHmdHead[m * 3 + 2] = proc.hmdPos[f * 3 + 2].toDouble()
			IkMath.quatToMat3(
				proc.hmdQuat[f * 4 + 0].toDouble(),
				proc.hmdQuat[f * 4 + 1].toDouble(),
				proc.hmdQuat[f * 4 + 2].toDouble(),
				proc.hmdQuat[f * 4 + 3].toDouble(),
				rHmdHead,
				m * 9,
			)
		}

		// 3. Independent arm coresets (L_UA, R_UA + controllers)
		val arms = ArrayList<ArmCoresetData>(2)
		var totalArmFrames = 0
		val uaSlots = intArrayOf(SLOT_L_UA, SLOT_R_UA)
		val chOkA = proc.imuOk[SLOT_CHEST]
		for (sideIdx in 0 until 2) {
			val uaK = uaSlots[sideIdx]
			if (uaK !in activeSet || SLOT_CHEST !in activeSet) continue
			val cp = proc.ctrlPos[sideIdx] ?: continue
			val cv = DoubleArray(n)
			var cvSum = 0.0
			val uaOkA = proc.imuOk[uaK]
			for (i in 0 until n) {
				if (proc.ctrlValid[sideIdx][i] &&
					proc.hmdOk[i] &&
					(chOkA == null || chOkA[i]) &&
					(uaOkA == null || uaOkA[i])
				) {
					cv[i] = 1.0
					cvSum += 1.0
				}
			}
			if (cvSum < 25.0) continue
			totalArmFrames += cvSum.toInt()
			val zArm = DoubleArray(n * 6)
			val invS2 = 1.0 / sqrt(2.0)
			val qCh = proc.qFilt[SLOT_CHEST]!!
			val r0Ch = stand.rRaw0[SLOT_CHEST]
			val qUa = proc.qFilt[uaK]!!
			val r0Ua = stand.rRaw0[uaK]
			for (i in 0 until n) {
				val qo = i * 4
				IkMath.quatToMat3(qCh[qo].toDouble(), qCh[qo + 1].toDouble(), qCh[qo + 2].toDouble(), qCh[qo + 3].toDouble(), rTmp, 0)
				val rtCh11 = (rTmp[3] * r0Ch[3] + rTmp[4] * r0Ch[4] + rTmp[5] * r0Ch[5]).coerceIn(-1.0, 1.0)
				IkMath.quatToMat3(qUa[qo].toDouble(), qUa[qo + 1].toDouble(), qUa[qo + 2].toDouble(), qUa[qo + 3].toDouble(), rTmp, 0)
				val rtUa11 = (rTmp[3] * r0Ua[3] + rTmp[4] * r0Ua[4] + rTmp[5] * r0Ua[5]).coerceIn(-1.0, 1.0)
				val dx = (cp[i * 3 + 0] - proc.hmdPos[i * 3 + 0]).toDouble() / 0.45
				val dy = (cp[i * 3 + 1] - proc.hmdPos[i * 3 + 1]).toDouble() / 0.45
				val dz = (cp[i * 3 + 2] - proc.hmdPos[i * 3 + 2]).toDouble() / 0.45
				val zo = i * 6
				zArm[zo + 0] = acos(rtUa11) * invS2
				zArm[zo + 1] = acos(rtCh11) * invS2
				zArm[zo + 2] = sqrt(dx * dx + dy * dy + dz * dz) * invS2
				zArm[zo + 3] = dx * invS2
				zArm[zo + 4] = dy * invS2
				zArm[zo + 5] = dz * invS2
			}
			val aFps = fpsWhiteBalls(zArm, n, 6, cv, h = 0.14, maxBalls = 160, uniformSampling = uniformSampling)
			val ma = aFps.idx.size
			val tArm = DoubleArray(ma)
			val pHmdA = DoubleArray(ma * 3)
			val rHmdA = DoubleArray(ma * 9)
			val pHandA = DoubleArray(ma * 3)
			val rtChA = DoubleArray(ma * 9)
			val rtUaA = DoubleArray(ma * 9)
			val rotUsable = proc.hasHandRotInput && proc.ctrlRotUsable[sideIdx] && proc.ctrlRot[sideIdx] != null
			val rHandA = if (rotUsable) DoubleArray(ma * 9) else null
			val nrA = if (rotUsable) BooleanArray(ma) else null
			val cRot = if (rotUsable) proc.ctrlRot[sideIdx]!! else null
			val cNr = if (rotUsable) proc.ctrlNeedReset[sideIdx] else null
			for (m in 0 until ma) {
				val f = aFps.idx[m]
				tArm[m] = proc.tSec[f]
				val po = f * 3
				val qo = f * 4
				pHmdA[m * 3 + 0] = proc.hmdPos[po + 0].toDouble()
				pHmdA[m * 3 + 1] = proc.hmdPos[po + 1].toDouble()
				pHmdA[m * 3 + 2] = proc.hmdPos[po + 2].toDouble()
				pHandA[m * 3 + 0] = cp[po + 0].toDouble()
				pHandA[m * 3 + 1] = cp[po + 1].toDouble()
				pHandA[m * 3 + 2] = cp[po + 2].toDouble()
				IkMath.quatToMat3(
					proc.hmdQuat[qo].toDouble(),
					proc.hmdQuat[qo + 1].toDouble(),
					proc.hmdQuat[qo + 2].toDouble(),
					proc.hmdQuat[qo + 3].toDouble(),
					rHmdA,
					m * 9,
				)
				IkMath.quatToMat3(qCh[qo].toDouble(), qCh[qo + 1].toDouble(), qCh[qo + 2].toDouble(), qCh[qo + 3].toDouble(), rTmp, 0)
				IkMath.mat3MulTransB(rTmp, 0, r0Ch, 0, rtChA, m * 9)
				IkMath.quatToMat3(qUa[qo].toDouble(), qUa[qo + 1].toDouble(), qUa[qo + 2].toDouble(), qUa[qo + 3].toDouble(), rTmp, 0)
				IkMath.mat3MulTransB(rTmp, 0, r0Ua, 0, rtUaA, m * 9)
				if (rHandA != null && cRot != null && nrA != null) {
					IkMath.quatToMat3(
						cRot[qo + 0].toDouble(),
						cRot[qo + 1].toDouble(),
						cRot[qo + 2].toDouble(),
						cRot[qo + 3].toDouble(),
						rHandA,
						m * 9,
					)
					nrA[m] = if (cNr != null && f < cNr.size) cNr[f] else true
				}
			}
			arms.add(
				ArmCoresetData(
					side = sideIdx,
					sign = if (sideIdx == 0) -1.0 else 1.0,
					slot = uaK,
					m = ma,
					tSec = tArm,
					w = aFps.w,
					pHmd = pHmdA,
					rHmd = rHmdA,
					pHand = pHandA,
					rtCh = rtChA,
					rtUa = rtUaA,
					rHand = rHandA,
					needReset = nrA,
					handRotUsable = rotUsable,
					usesWristPos = false,
				),
			)
		}

		// 4. zpSVF4 excited motion coreset
		val accelSlots = proc.activeSlots.filter { proc.slotHasAccel[it] && proc.aFilt[it] != null }
		val nActiveSvf = proc.activeSlots.size
		val minHalfImuOk = max(1, (nActiveSvf + 1) / 2)
		val allImuOkFrame = BooleanArray(n)
		val halfImuOkFrame = BooleanArray(n)
		var nAllImuOk = 0
		for (i in 0 until n) {
			var okCnt = 0
			for (idx in proc.activeSlots.indices) {
				val okArr = proc.imuOk[proc.activeSlots[idx]]
				if (okArr == null || okArr[i]) okCnt++
			}
			if (okCnt == nActiveSvf) {
				allImuOkFrame[i] = true
				nAllImuOk++
			}
			if (okCnt >= minHalfImuOk) {
				halfImuOkFrame[i] = true
			}
		}
		val imuExcOk = if (nAllImuOk >= 20) allImuOkFrame else halfImuOkFrame
		val sExc = DoubleArray(n)
		val zSvf = DoubleArray(n * 7)
		val invS3 = 1.0 / sqrt(3.0)
		val anTmp = DoubleArray(max(1, accelSlots.size))
		val wnTmp = DoubleArray(proc.activeSlots.size)
		for (i in 0 until n) {
			val po = i * 3
			val excA = if (accelSlots.isNotEmpty()) {
				for (idx in accelSlots.indices) {
					val af = proc.aFilt[accelSlots[idx]]!!
					anTmp[idx] = sqrt(af[po] * af[po] + af[po + 1] * af[po + 1] + af[po + 2] * af[po + 2]).toDouble()
				}
				IkMath.sortInPlace(anTmp, accelSlots.size)
				IkMath.percentileSorted(anTmp, accelSlots.size, 75.0)
			} else {
				sqrt(proc.hmdAcc[po] * proc.hmdAcc[po] + proc.hmdAcc[po + 1] * proc.hmdAcc[po + 1] + proc.hmdAcc[po + 2] * proc.hmdAcc[po + 2]).toDouble()
			}
			for (idx in proc.activeSlots.indices) {
				val wf = proc.wFilt[proc.activeSlots[idx]]!!
				wnTmp[idx] = sqrt(wf[po] * wf[po] + wf[po + 1] * wf[po + 1] + wf[po + 2] * wf[po + 2]).toDouble()
			}
			IkMath.sortInPlace(wnTmp, proc.activeSlots.size)
			val excW = IkMath.percentileSorted(wnTmp, proc.activeSlots.size, 75.0)
			sExc[i] = if (proc.hmdOk[i] && imuExcOk[i] && (excludeMask == null || !excludeMask[i])) {
				((excA * excA) / (excA * excA + 0.35 * 0.35)) * 0.7 + ((excW * excW) / (excW * excW + 0.80 * 0.80)) * 0.3
			} else {
				0.0
			}
			val ahx = proc.hmdAcc[po + 0].toDouble()
			val ahy = proc.hmdAcc[po + 1].toDouble()
			val ahz = proc.hmdAcc[po + 2].toDouble()
			val ahn = sqrt(ahx * ahx + ahy * ahy + ahz * ahz) + 0.3
			val zo = i * 7
			zSvf[zo + 0] = (ahx / ahn) * invS3
			zSvf[zo + 1] = (ahy / ahn) * invS3
			zSvf[zo + 2] = (ahz / ahn) * invS3
			if (wChArr != null) {
				val wcx = wChArr[po + 0].toDouble()
				val wcy = wChArr[po + 1].toDouble()
				val wcz = wChArr[po + 2].toDouble()
				val wcn = sqrt(wcx * wcx + wcy * wcy + wcz * wcz) + 0.3
				zSvf[zo + 3] = (wcx / wcn) * invS3
				zSvf[zo + 4] = (wcy / wcn) * invS3
				zSvf[zo + 5] = (wcz / wcn) * invS3
			}
			zSvf[zo + 6] = tanh(excA / 2.0) * invS3
		}
		val svfFps = fpsWhiteBalls(zSvf, n, 7, sExc, h = 0.22, maxBalls = 180, uniformSampling = uniformSampling)
		val mSvf = svfFps.idx.size
		val svfT = DoubleArray(mSvf) { proc.tSec[svfFps.idx[it]] }
		val svfIsWalk = BooleanArray(mSvf) { m ->
			val f = svfFps.idx[m]
			val vxz = hypot(proc.hmdVel[f * 3 + 0].toDouble(), proc.hmdVel[f * 3 + 2].toDouble())
			proc.hmdOk[f] && vxz > 0.20 && thTiltAvg[f] < 35.0
		}
		val rHmdSvf = DoubleArray(mSvf * 9)
		val kHmdSvf = DoubleArray(mSvf * 9)
		val aHmdSvf = DoubleArray(mSvf * 3)
		sliceHmdKAndA(proc, svfFps.idx, rHmdSvf, kHmdSvf, aHmdSvf)
		val aSvf = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
		val ktSvf = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
		val rtSvfTmp = DoubleArray(mSvf * 9)
		for (k in proc.activeSlots) {
			pacer?.maybeYield(0L)
			val kt = DoubleArray(mSvf * 9)
			val ak = DoubleArray(mSvf * 3)
			sliceSlotMatricesAndK(proc, k, svfFps.idx, rRaw0 = stand.rRaw0[k], outR = rtSvfTmp, outK = kt, outA = ak)
			aSvf[k] = ak
			ktSvf[k] = kt
		}

		return ChainCoresets(
			mHead = mHead,
			headW = headFps.w,
			headEp = headEp,
			pHmdHead = pHmdHead,
			rHmdHead = rHmdHead,
			headTurnFrames = headTurnFrames,
			mLower = mLower,
			lowerIdx = lowerIdx,
			lowerT = lowerT,
			lowerW = lowerW,
			lowerSpL = lowerSpL,
			lowerSpR = lowerSpR,
			footQL = footQL,
			footQR = footQR,
			pHmdLower = pHmdLower,
			rHmdLower = rHmdLower,
			vHmdLowerXZ = vHmdLowerXZ,
			vHmdLowerY = vHmdLowerY,
			rtLower = rtLower,
			wLower = wLower,
			optPosLower = optPosLower,
			squatBendFrames = squatBendFrames,
			arms = arms,
			totalArmFrames = totalArmFrames,
			mSvf = mSvf,
			svfT = svfT,
			svfW = svfFps.w,
			aHmdSvf = aHmdSvf,
			kHmdSvf = kHmdSvf,
			aSvf = aSvf,
			ktSvf = ktSvf,
			svfIsWalk = svfIsWalk,
			peakTiltDeg = peakTiltDeg,
			planarity = planarity,
			tiltSignCancelled = tiltSignCancelled,
			walkFwdSamples = walkFwdSamples,
			robustPsiBody0ForChest = null,
		)
	}

	// -----------------------------------------------------------------------
	// Stage 1C: Exact Global S^1 Basin Search for phi_i & d_y_i
	// -----------------------------------------------------------------------

	private fun finiteBone(bones: DoubleArray, idx: Int, default: Double): Double {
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

	private val DEFAULT_INTERNAL_BONES13: DoubleArray = slimevrBonesToInternal(DoubleArray(0))

	private class S1InitResult(
		val psiBody0: Double,
		val phiInit: DoubleArray, // MAX_BODY_SLOTS
		val dyInit: DoubleArray, // MAX_BODY_SLOTS
		val lowerDamperGain: DoubleArray, // mLower: zero-phase 1.0 Hz FloorDamper gain in [0.20, 1.0]
	)

	private fun evalHmdToSlotAccS1(
		aNeckS: DoubleArray,
		aSlot: DoubleArray,
		svfT: DoubleArray,
		mS: Int,
		usePreBreakSvf: Boolean,
		firstSpliceBreakS1: Double,
		grid36: DoubleArray,
		outCAcc: DoubleArray,
	): DoubleArray {
		var sHmd2 = 0.0
		var sSl2 = 0.0
		var mUse = 0
		for (m in 0 until mS) {
			if (usePreBreakSvf && svfT[m] >= firstSpliceBreakS1) continue
			val o = m * 3
			sHmd2 += aNeckS[o] * aNeckS[o] + aNeckS[o + 1] * aNeckS[o + 1] + aNeckS[o + 2] * aNeckS[o + 2]
			sSl2 += aSlot[o] * aSlot[o] + aSlot[o + 1] * aSlot[o + 1] + aSlot[o + 2] * aSlot[o + 2]
			mUse++
		}
		if (mUse < 6) {
			outCAcc.fill(0.0)
			return doubleArrayOf(0.0, 1.0, 0.0) // [r2, medAcc, phiBest]
		}
		val invM = 1.0 / mUse.toDouble()
		val avgPow = 0.5 * (sHmd2 + sSl2) * invM
		var minAcc = Double.POSITIVE_INFINITY
		var bestG = 0
		for (g in 0 until 36) {
			val cg = cos(grid36[g])
			val sg = sin(grid36[g])
			var s = 0.0
			for (m in 0 until mS) {
				if (usePreBreakSvf && svfT[m] >= firstSpliceBreakS1) continue
				val o = m * 3
				val dx = (cg * aSlot[o] + sg * aSlot[o + 2]) - aNeckS[o]
				val dy = aSlot[o + 1] - aNeckS[o + 1]
				val dz = (-sg * aSlot[o] + cg * aSlot[o + 2]) - aNeckS[o + 2]
				s += dx * dx + dy * dy + dz * dz
			}
			val v = s * invM
			outCAcc[g] = v
			if (v < minAcc) {
				minAcc = v
				bestG = g
			}
		}
		val medAcc = IkMath.medianSmall(outCAcc, 36) + 1e-6
		val r2 = if (avgPow < 0.02) 0.0 else max(0.0, 1.0 - minAcc / (avgPow + 0.01))
		return doubleArrayOf(r2, medAcc, grid36[bestG], avgPow)
	}

	private fun isS1AccelUsable(
		proc: PreprocessedStream,
		coresets: ChainCoresets,
		activeSet: Set<Int>,
		quarantined: BooleanArray,
		k: Int,
	): Boolean = k in activeSet && proc.slotIsImu[k] && proc.slotHasAccel[k] && !quarantined[k] && coresets.aSvf[k] != null

	private fun sliceSvfPreBreak(
		coresets: ChainCoresets,
		mS: Int,
		mSPre: Int,
		firstSpliceBreakS1: Double,
		src: DoubleArray,
		stride: Int,
	): DoubleArray {
		val out = DoubleArray(mSPre * stride)
		var dst = 0
		for (m in 0 until mS) {
			if (coresets.svfT[m] < firstSpliceBreakS1) {
				System.arraycopy(src, m * stride, out, dst * stride, stride)
				dst++
			}
		}
		return out
	}

	private fun computeSvfRelYaw(
		proc: PreprocessedStream,
		coresets: ChainCoresets,
		activeSet: Set<Int>,
		quarantined: BooleanArray,
		firstSpliceBreakS1: Double,
		usePreBreakSvf: Boolean,
		mSPre: Int,
		mS: Int,
		phiInit: DoubleArray,
		pfScratch: PairFitScratch,
		parentK: Int,
		childK: Int,
		outPhiR2: DoubleArray,
	) {
		if (!isS1AccelUsable(proc, coresets, activeSet, quarantined, parentK) ||
			!isS1AccelUsable(proc, coresets, activeSet, quarantined, childK) ||
			mS < 6
		) {
			outPhiR2[0] = 0.0
			outPhiR2[1] = 0.0
			return
		}
		val mUse = if (usePreBreakSvf) mSPre else mS
		val ap = if (usePreBreakSvf) {
			sliceSvfPreBreak(coresets, mS, mSPre, firstSpliceBreakS1, coresets.aSvf[parentK]!!, 3)
		} else {
			coresets.aSvf[parentK]!!
		}
		val kp = if (usePreBreakSvf) {
			sliceSvfPreBreak(coresets, mS, mSPre, firstSpliceBreakS1, coresets.ktSvf[parentK]!!, 9)
		} else {
			coresets.ktSvf[parentK]!!
		}
		val ac = if (usePreBreakSvf) {
			sliceSvfPreBreak(coresets, mS, mSPre, firstSpliceBreakS1, coresets.aSvf[childK]!!, 3)
		} else {
			coresets.aSvf[childK]!!
		}
		val kc = if (usePreBreakSvf) {
			sliceSvfPreBreak(coresets, mS, mSPre, firstSpliceBreakS1, coresets.ktSvf[childK]!!, 9)
		} else {
			coresets.ktSvf[childK]!!
		}
		val pf = pairAccelFitFast(ap, kp, ac, kc, mUse, nYaw = 18, ridge = 0.05, sc = pfScratch)
		var sp2 = 0.0
		var sc2 = 0.0
		for (i in 0 until mUse * 3) {
			sp2 += ap[i] * ap[i]
			sc2 += ac[i] * ac[i]
		}
		val avgPow = 0.5 * (sp2 + sc2) / mUse.toDouble()
		val r2 = if (avgPow < 0.02) 0.0 else max(0.0, 1.0 - pf.err / (avgPow + 0.01))
		outPhiR2[0] = IkMath.wrapRad(phiInit[parentK] + pf.psi)
		outPhiR2[1] = r2
	}

	private fun buildS1VarProFac(mL: Int, w: DoubleArray, qSide: DoubleArray): TridiagVarPro {
		val invSig2 = 1.0 / (0.020 * 0.020)
		val lam = DoubleArray(mL) { w[it] * invSig2 }
		val kap = DoubleArray(max(0, mL - 1)) { 1.0 / max(qSide[it], 1e-8) }
		return TridiagVarPro.factor(lam, kap)
	}

	private fun initTorsoAzimuthS1(
		proc: PreprocessedStream,
		coresets: ChainCoresets,
		activeSet: Set<Int>,
		quarantined: BooleanArray,
		firstSpliceBreakS1: Double,
		usePreBreakSvf: Boolean,
		mSPre: Int,
		mL: Int,
		mS: Int,
		lSpN: Double,
		lHipN: Double,
		grid36: DoubleArray,
		pNeckL: DoubleArray,
		aNeckS: DoubleArray,
		wPlantedAny: DoubleArray,
		facAny: TridiagVarPro,
		pxBuf: DoubleArray,
		pzBuf: DoubleArray,
		cxBuf: DoubleArray,
		czBuf: DoubleArray,
		yxBuf: DoubleArray,
		yzBuf: DoubleArray,
		pfScratch: PairFitScratch,
		phiInit: DoubleArray,
		svfOut: DoubleArray,
	): DoubleArray {
		// 1. CHEST phi_CH (anchored by FK + HMD->CHEST zpSVF4 gated on avgPow >= 0.02 and R^2)
		if (SLOT_CHEST in activeSet) {
			val rtCh = coresets.rtLower[SLOT_CHEST]!!
			val cFk = DoubleArray(36)
			val cAcc = DoubleArray(36)
			val lenTorso = lSpN + lHipN
			for (g in 0 until 36) {
				val cg = cos(grid36[g])
				val sg = sin(grid36[g])
				for (m in 0 until mL) {
					val u0 = rtCh[m * 9 + 1]
					val u2 = rtCh[m * 9 + 7]
					val ux = cg * u0 + sg * u2
					val uz = -sg * u0 + cg * u2
					pxBuf[m] = pNeckL[m * 3 + 0] - ux * lenTorso
					pzBuf[m] = pNeckL[m * 3 + 2] - uz * lenTorso
				}
				cFk[g] = facAny.evalCostXZ(pxBuf, pzBuf, cxBuf, czBuf, yxBuf, yzBuf)
			}
			val medFk = IkMath.medianSmall(cFk, 36) + 1e-6
			var medAcc = 1.0
			var wAccCh = 0.0
			if (isS1AccelUsable(proc, coresets, activeSet, quarantined, SLOT_CHEST) && mS >= 6) {
				val chAccStats = evalHmdToSlotAccS1(
					aNeckS,
					coresets.aSvf[SLOT_CHEST]!!,
					coresets.svfT,
					mS,
					usePreBreakSvf,
					firstSpliceBreakS1,
					grid36,
					cAcc,
				)
				val r2HmdCh = chAccStats[0]
				medAcc = chAccStats[1]
				val avgPowCh = if (chAccStats.size > 3) chAccStats[3] else 0.0
				if (avgPowCh >= 0.02) {
					wAccCh = 1.0 + 1.5 * r2HmdCh
				}
			}
			var bestG = 0
			var bestVal = Double.POSITIVE_INFINITY
			for (g in 0 until 36) {
				val tot = 1.4 * (cFk[g] / medFk) + wAccCh * (cAcc[g] / medAcc)
				if (tot < bestVal) {
					bestVal = tot
					bestG = g
				}
			}
			phiInit[SLOT_CHEST] = grid36[bestG]
		}

		// Compute CHEST world up-vector on lower balls
		val uyChW = DoubleArray(mL * 3)
		if (SLOT_CHEST in activeSet) {
			val cp = cos(phiInit[SLOT_CHEST])
			val sp = sin(phiInit[SLOT_CHEST])
			val rtCh = coresets.rtLower[SLOT_CHEST]!!
			for (m in 0 until mL) {
				val u0 = rtCh[m * 9 + 1]
				val u1 = rtCh[m * 9 + 4]
				val u2 = rtCh[m * 9 + 7]
				uyChW[m * 3 + 0] = cp * u0 + sp * u2
				uyChW[m * 3 + 1] = u1
				uyChW[m * 3 + 2] = -sp * u0 + cp * u2
			}
		} else {
			for (m in 0 until mL) uyChW[m * 3 + 1] = 1.0
		}

		// 2. WAIST phi_WA (tilt-energy gated c_ori so calm sway noise never overrides zpSVF4)
		if (SLOT_WAIST in activeSet) {
			val phiWaAcc: Double
			val r2Wa: Double
			if (isS1AccelUsable(proc, coresets, activeSet, quarantined, SLOT_CHEST) &&
				isS1AccelUsable(proc, coresets, activeSet, quarantined, SLOT_WAIST)
			) {
				computeSvfRelYaw(
					proc, coresets, activeSet, quarantined, firstSpliceBreakS1, usePreBreakSvf,
					mSPre, mS, phiInit, pfScratch, SLOT_CHEST, SLOT_WAIST, svfOut,
				)
				phiWaAcc = svfOut[0]
				r2Wa = svfOut[1]
			} else if (isS1AccelUsable(proc, coresets, activeSet, quarantined, SLOT_WAIST) && mS >= 6) {
				val tmpAcc = DoubleArray(36)
				val st = evalHmdToSlotAccS1(
					aNeckS,
					coresets.aSvf[SLOT_WAIST]!!,
					coresets.svfT,
					mS,
					usePreBreakSvf,
					firstSpliceBreakS1,
					grid36,
					tmpAcc,
				)
				phiWaAcc = st[2]
				r2Wa = st[0]
			} else {
				phiWaAcc = 0.0
				r2Wa = 0.0
			}
			val rtWa = coresets.rtLower[SLOT_WAIST]!!
			val cOri = DoubleArray(36)
			val cFk = DoubleArray(36)
			for (g in 0 until 36) {
				val cg = cos(grid36[g])
				val sg = sin(grid36[g])
				var sOri = 0.0
				for (m in 0 until mL) {
					val u0 = rtWa[m * 9 + 1]
					val u1 = rtWa[m * 9 + 4]
					val u2 = rtWa[m * 9 + 7]
					val wx = cg * u0 + sg * u2
					val wy = u1
					val wz = -sg * u0 + cg * u2
					sOri -= (wx * uyChW[m * 3] + wy * uyChW[m * 3 + 1] + wz * uyChW[m * 3 + 2]) * wPlantedAny[m]
					pxBuf[m] = pNeckL[m * 3 + 0] - 0.615 * lSpN * uyChW[m * 3 + 0] - (0.385 * lSpN + lHipN) * wx
					pzBuf[m] = pNeckL[m * 3 + 2] - 0.615 * lSpN * uyChW[m * 3 + 2] - (0.385 * lSpN + lHipN) * wz
				}
				cOri[g] = sOri / max(1, mL).toDouble()
				cFk[g] = facAny.evalCostXZ(pxBuf, pzBuf, cxBuf, czBuf, yxBuf, yzBuf)
			}
			val minOri = cOri.minOrNull() ?: 0.0
			val ptpOriRaw = max(0.0, (cOri.maxOrNull() ?: 0.0) - minOri)
			val ptpOri = ptpOriRaw + 1e-6
			// Quadratic physical tilt-energy gate (e0 = 0.05 ~= sin^2(13 deg)):
			// suppresses calm sway noise (095645 ptp ~ 0.008..0.019 -> wTiltGate ~ 0.025..0.13) below zpSVF4,
			// while keeping full c_ori dominance (> 2.0 vs 0.5 c_fk) on real squats/bows so backward hip shift never flips WAIST.
			val wTiltGate = (ptpOriRaw * ptpOriRaw) / (ptpOriRaw * ptpOriRaw + 0.05 * 0.05)
			val minFk = cFk.minOrNull() ?: 0.0
			val ptpFk = (cFk.maxOrNull() ?: 0.0) - minFk + 1e-6
			var bestG = 0
			var bestVal = Double.POSITIVE_INFINITY
			for (g in 0 until 36) {
				val tot = (2.2 * wTiltGate) *
					((cOri[g] - minOri) / ptpOri) +
					0.5 *
					((cFk[g] - minFk) / ptpFk) +
					(1.5 * r2Wa) *
					(0.5 * (1.0 - cos(grid36[g] - phiWaAcc)))
				if (tot < bestVal) {
					bestVal = tot
					bestG = g
				}
			}
			phiInit[SLOT_WAIST] = grid36[bestG]
		}

		// 3. HIP phi_HIP (tilt-energy gated c_ori + strong parent/HMD zpSVF4 anchoring)
		if (SLOT_HIP in activeSet) {
			val parK = if (SLOT_WAIST in activeSet) SLOT_WAIST else SLOT_CHEST
			val phiHpAcc: Double
			val r2Hp: Double
			if (isS1AccelUsable(proc, coresets, activeSet, quarantined, parK) &&
				isS1AccelUsable(proc, coresets, activeSet, quarantined, SLOT_HIP)
			) {
				computeSvfRelYaw(
					proc, coresets, activeSet, quarantined, firstSpliceBreakS1, usePreBreakSvf,
					mSPre, mS, phiInit, pfScratch, parK, SLOT_HIP, svfOut,
				)
				phiHpAcc = svfOut[0]
				r2Hp = svfOut[1]
			} else if (isS1AccelUsable(proc, coresets, activeSet, quarantined, SLOT_HIP) && mS >= 6) {
				val tmpAcc = DoubleArray(36)
				val st = evalHmdToSlotAccS1(
					aNeckS,
					coresets.aSvf[SLOT_HIP]!!,
					coresets.svfT,
					mS,
					usePreBreakSvf,
					firstSpliceBreakS1,
					grid36,
					tmpAcc,
				)
				phiHpAcc = st[2]
				r2Hp = st[0]
			} else {
				phiHpAcc = 0.0
				r2Hp = 0.0
			}
			val rtHp = coresets.rtLower[SLOT_HIP]!!
			val uyParW = DoubleArray(mL * 3)
			if (parK in activeSet) {
				val rtPar = coresets.rtLower[parK]!!
				val cp = cos(phiInit[parK])
				val sp = sin(phiInit[parK])
				for (m in 0 until mL) {
					val u0 = rtPar[m * 9 + 1]
					val u1 = rtPar[m * 9 + 4]
					val u2 = rtPar[m * 9 + 7]
					uyParW[m * 3 + 0] = cp * u0 + sp * u2
					uyParW[m * 3 + 1] = u1
					uyParW[m * 3 + 2] = -sp * u0 + cp * u2
				}
			} else {
				for (m in 0 until mL) uyParW[m * 3 + 1] = 1.0
			}
			val cOri = DoubleArray(36)
			val cFk = DoubleArray(36)
			val hasWaist = SLOT_WAIST in activeSet
			for (g in 0 until 36) {
				val cg = cos(grid36[g])
				val sg = sin(grid36[g])
				var sOri = 0.0
				for (m in 0 until mL) {
					val u0 = rtHp[m * 9 + 1]
					val u1 = rtHp[m * 9 + 4]
					val u2 = rtHp[m * 9 + 7]
					val wx = cg * u0 + sg * u2
					val wy = u1
					val wz = -sg * u0 + cg * u2
					sOri -= (wx * uyParW[m * 3] + wy * uyParW[m * 3 + 1] + wz * uyParW[m * 3 + 2]) * wPlantedAny[m]
					if (!hasWaist) {
						pxBuf[m] = pNeckL[m * 3 + 0] - 0.72 * lSpN * uyChW[m * 3 + 0] - (0.28 * lSpN + lHipN) * wx
						pzBuf[m] = pNeckL[m * 3 + 2] - 0.72 * lSpN * uyChW[m * 3 + 2] - (0.28 * lSpN + lHipN) * wz
					}
				}
				cOri[g] = sOri / max(1, mL).toDouble()
				if (!hasWaist) cFk[g] = facAny.evalCostXZ(pxBuf, pzBuf, cxBuf, czBuf, yxBuf, yzBuf)
			}
			val minOri = cOri.minOrNull() ?: 0.0
			val ptpOriRaw = max(0.0, (cOri.maxOrNull() ?: 0.0) - minOri)
			val ptpOri = ptpOriRaw + 1e-6
			val wTiltGate = (ptpOriRaw * ptpOriRaw) / (ptpOriRaw * ptpOriRaw + 0.05 * 0.05)
			val minFk = cFk.minOrNull() ?: 0.0
			val ptpFk = (cFk.maxOrNull() ?: 0.0) - minFk + 1e-6
			var bestG = 0
			var bestVal = Double.POSITIVE_INFINITY
			for (g in 0 until 36) {
				val cFkN = if (!hasWaist) (cFk[g] - minFk) / ptpFk else 0.0
				val tot = (2.2 * wTiltGate) *
					((cOri[g] - minOri) / ptpOri) +
					0.5 *
					cFkN +
					(2.0 * r2Hp) *
					(0.5 * (1.0 - cos(grid36[g] - phiHpAcc)))
				if (tot < bestVal) {
					bestVal = tot
					bestG = g
				}
			}
			phiInit[SLOT_HIP] = grid36[bestG]
		}
		return uyChW
	}

	private fun globalS1AzimuthInit(
		proc: PreprocessedStream,
		stand: StandAnchorResult,
		coresets: ChainCoresets,
		quarantined: BooleanArray,
		config: SolveConfig,
	): S1InitResult {
		val activeSet = proc.activeSlots.toSet()
		val mL = coresets.mLower
		val mS = coresets.mSvf
		// Floor-shift-invariant nominal stature (1.62 m) so Stage 1 init and FloorDamper never depend
		// on raw yStandHmd or potentially wrong/default initial skeleton proportions.
		val hNom = 1.62
		val lNeckN = 0.055 * hNom
		val lHeadN = 0.11
		val lSpN = 0.365 * hNom
		val lHipN = 0.04
		val lThN = 0.255 * hNom
		val lTiN = 0.255 * hNom
		val wShN = 0.220 * hNom
		val dShN = 0.055 * hNom
		val lUaN = 0.195 * hNom

		val grid24 = DoubleArray(24) { -PI + 2.0 * PI * it / 24.0 }
		val grid36 = DoubleArray(36) { -PI + 2.0 * PI * it / 36.0 }
		val phiInit = DoubleArray(MAX_BODY_SLOTS)
		val dyInit = DoubleArray(MAX_BODY_SLOTS)

		val pNeckL = DoubleArray(mL * 3)
		val v3 = DoubleArray(3)
		for (m in 0 until mL) {
			IkMath.mat3MulVec(coresets.rHmdLower, m * 9, 0.0, -lNeckN, lHeadN, v3, 0)
			pNeckL[m * 3 + 0] = coresets.pHmdLower[m * 3 + 0] + v3[0]
			pNeckL[m * 3 + 1] = coresets.pHmdLower[m * 3 + 1] + v3[1]
			pNeckL[m * 3 + 2] = coresets.pHmdLower[m * 3 + 2] + v3[2]
		}
		val aNeckS = DoubleArray(mS * 3)
		for (m in 0 until mS) {
			IkMath.mat3MulVec(coresets.kHmdSvf, m * 9, 0.0, -lNeckN, lHeadN, v3, 0)
			aNeckS[m * 3 + 0] = coresets.aHmdSvf[m * 3 + 0] + v3[0]
			aNeckS[m * 3 + 1] = coresets.aHmdSvf[m * 3 + 1] + v3[1]
			aNeckS[m * 3 + 2] = coresets.aHmdSvf[m * 3 + 2] + v3[2]
		}

		val wPlantedAny = DoubleArray(mL) { m ->
			coresets.lowerW[m] * max(coresets.lowerSpL[m], coresets.lowerSpR[m])
		}
		val qAny = DoubleArray(max(0, mL - 1)) { m -> min(coresets.footQL[m], coresets.footQR[m]) }

		val facAny = buildS1VarProFac(mL, wPlantedAny, qAny)
		val pxBuf = DoubleArray(mL)
		val pzBuf = DoubleArray(mL)
		val cxBuf = DoubleArray(mL)
		val czBuf = DoubleArray(mL)
		val yxBuf = DoubleArray(mL)
		val yzBuf = DoubleArray(mL)
		val pfScratch = PairFitScratch()
		val svfOut = DoubleArray(2)

		val firstSpliceBreakS1 = if (config.fixedBoneLengths && proc.spliceBreakTimes.isNotEmpty()) proc.spliceBreakTimes[0] else Double.POSITIVE_INFINITY
		var mSPreTmp = 0
		if (firstSpliceBreakS1.isFinite()) {
			for (m in 0 until mS) if (coresets.svfT[m] < firstSpliceBreakS1) mSPreTmp++
		}
		val mSPre = mSPreTmp
		val usePreBreakSvf = firstSpliceBreakS1.isFinite() && mSPre >= 6

		// 1-3. CHEST, WAIST, HIP azimuth init (tilt-energy gated c_ori + HMD/parent zpSVF4 anchoring)
		val uyChW = initTorsoAzimuthS1(
			proc = proc,
			coresets = coresets,
			activeSet = activeSet,
			quarantined = quarantined,
			firstSpliceBreakS1 = firstSpliceBreakS1,
			usePreBreakSvf = usePreBreakSvf,
			mSPre = mSPre,
			mL = mL,
			mS = mS,
			lSpN = lSpN,
			lHipN = lHipN,
			grid36 = grid36,
			pNeckL = pNeckL,
			aNeckS = aNeckS,
			wPlantedAny = wPlantedAny,
			facAny = facAny,
			pxBuf = pxBuf,
			pzBuf = pzBuf,
			cxBuf = cxBuf,
			czBuf = czBuf,
			yxBuf = yxBuf,
			yzBuf = yzBuf,
			pfScratch = pfScratch,
			phiInit = phiInit,
			svfOut = svfOut,
		)

		// Compute estimated p_hip trajectory on lower balls
		val uyHpW = DoubleArray(mL * 3)
		if (SLOT_HIP in activeSet) {
			val rtHp = coresets.rtLower[SLOT_HIP]!!
			val cp = cos(phiInit[SLOT_HIP])
			val sp = sin(phiInit[SLOT_HIP])
			for (m in 0 until mL) {
				val u0 = rtHp[m * 9 + 1]
				val u1 = rtHp[m * 9 + 4]
				val u2 = rtHp[m * 9 + 7]
				uyHpW[m * 3 + 0] = cp * u0 + sp * u2
				uyHpW[m * 3 + 1] = u1
				uyHpW[m * 3 + 2] = -sp * u0 + cp * u2
			}
		} else {
			System.arraycopy(uyChW, 0, uyHpW, 0, mL * 3)
		}
		val uyWaW = DoubleArray(mL * 3)
		if (SLOT_WAIST in activeSet) {
			val rtWa = coresets.rtLower[SLOT_WAIST]!!
			val cp = cos(phiInit[SLOT_WAIST])
			val sp = sin(phiInit[SLOT_WAIST])
			for (m in 0 until mL) {
				val u0 = rtWa[m * 9 + 1]
				val u1 = rtWa[m * 9 + 4]
				val u2 = rtWa[m * 9 + 7]
				uyWaW[m * 3 + 0] = cp * u0 + sp * u2
				uyWaW[m * 3 + 1] = u1
				uyWaW[m * 3 + 2] = -sp * u0 + cp * u2
			}
		} else {
			for (m in 0 until mL) {
				val x = 0.82 * uyChW[m * 3 + 0] + 0.18 * uyHpW[m * 3 + 0]
				val y = 0.82 * uyChW[m * 3 + 1] + 0.18 * uyHpW[m * 3 + 1]
				val z = 0.82 * uyChW[m * 3 + 2] + 0.18 * uyHpW[m * 3 + 2]
				val inv = 1.0 / (sqrt(x * x + y * y + z * z) + 1e-12)
				uyWaW[m * 3 + 0] = x * inv
				uyWaW[m * 3 + 1] = y * inv
				uyWaW[m * 3 + 2] = z * inv
			}
		}
		val pHipLX = DoubleArray(mL)
		val pHipLZ = DoubleArray(mL)
		for (m in 0 until mL) {
			pHipLX[m] = pNeckL[m * 3 + 0] - 0.6154 * lSpN * uyChW[m * 3 + 0] - 0.3846 * lSpN * uyWaW[m * 3 + 0] - lHipN * uyHpW[m * 3 + 0]
			pHipLZ[m] = pNeckL[m * 3 + 2] - 0.6154 * lSpN * uyChW[m * 3 + 2] - 0.3846 * lSpN * uyWaW[m * 3 + 2] - lHipN * uyHpW[m * 3 + 2]
		}

		// 4. LEGS: Exact 24x24 Joint Planted-Foot FK + zpSVF4 + Knee-Forward Sign Global Search
		val legThSlots = intArrayOf(SLOT_L_TH, SLOT_R_TH)
		val legShSlots = intArrayOf(SLOT_L_SH, SLOT_R_SH)
		val vThX = Array(24) { DoubleArray(mL) }
		val vThZ = Array(24) { DoubleArray(mL) }
		val vShX = Array(24) { DoubleArray(mL) }
		val vShZ = Array(24) { DoubleArray(mL) }
		val costFk2d = DoubleArray(24 * 24)
		for (sideIdx in 0 until 2) {
			val thK = legThSlots[sideIdx]
			val shK = legShSlots[sideIdx]
			if (thK !in activeSet || shK !in activeSet) continue
			val spSide = if (sideIdx == 0) coresets.lowerSpL else coresets.lowerSpR
			val qSide = if (sideIdx == 0) coresets.footQL else coresets.footQR
			val wS = DoubleArray(mL) { coresets.lowerW[it] * spSide[it] }
			val facSide = buildS1VarProFac(mL, wS, qSide)
			val rtTh = coresets.rtLower[thK]!!
			val rtSh = coresets.rtLower[shK]!!
			for (g in 0 until 24) {
				val cg = cos(grid24[g])
				val sg = sin(grid24[g])
				val tx = vThX[g]
				val tz = vThZ[g]
				val sx = vShX[g]
				val sz = vShZ[g]
				for (m in 0 until mL) {
					val tu0 = rtTh[m * 9 + 1]
					val tu2 = rtTh[m * 9 + 7]
					tx[m] = (cg * tu0 + sg * tu2) * (-lThN)
					tz[m] = (-sg * tu0 + cg * tu2) * (-lThN)
					val su0 = rtSh[m * 9 + 1]
					val su2 = rtSh[m * 9 + 7]
					sx[m] = (cg * su0 + sg * su2) * (-lTiN)
					sz[m] = (-sg * su0 + cg * su2) * (-lTiN)
				}
			}
			var minFk = Double.POSITIVE_INFINITY
			for (gTh in 0 until 24) {
				val tx = vThX[gTh]
				val tz = vThZ[gTh]
				for (gSh in 0 until 24) {
					val sx = vShX[gSh]
					val sz = vShZ[gSh]
					for (m in 0 until mL) {
						pxBuf[m] = pHipLX[m] + tx[m] + sx[m]
						pzBuf[m] = pHipLZ[m] + tz[m] + sz[m]
					}
					val cVal = facSide.evalCostXZ(pxBuf, pzBuf, cxBuf, czBuf, yxBuf, yzBuf)
					costFk2d[gTh * 24 + gSh] = cVal
					if (cVal < minFk) minFk = cVal
				}
			}
			val medFk = IkMath.medianSmall(costFk2d, 576)
			val denomFk = (medFk - minFk) + 1e-6

			val phiThAcc: Double
			val r2Ht: Double
			if (SLOT_HIP in activeSet) {
				computeSvfRelYaw(
					proc, coresets, activeSet, quarantined, firstSpliceBreakS1, usePreBreakSvf,
					mSPre, mS, phiInit, pfScratch, SLOT_HIP, thK, svfOut,
				)
				phiThAcc = svfOut[0]
				r2Ht = svfOut[1]
			} else {
				phiThAcc = 0.0
				r2Ht = 0.0
			}
			var psiTs = 0.0
			var r2Ts = 0.0
			if (isS1AccelUsable(proc, coresets, activeSet, quarantined, thK) &&
				isS1AccelUsable(proc, coresets, activeSet, quarantined, shK) &&
				mS >= 6
			) {
				val a1 = if (usePreBreakSvf) {
					sliceSvfPreBreak(coresets, mS, mSPre, firstSpliceBreakS1, coresets.aSvf[thK]!!, 3)
				} else {
					coresets.aSvf[thK]!!
				}
				val k1 = if (usePreBreakSvf) {
					sliceSvfPreBreak(coresets, mS, mSPre, firstSpliceBreakS1, coresets.ktSvf[thK]!!, 9)
				} else {
					coresets.ktSvf[thK]!!
				}
				val a2 = if (usePreBreakSvf) {
					sliceSvfPreBreak(coresets, mS, mSPre, firstSpliceBreakS1, coresets.aSvf[shK]!!, 3)
				} else {
					coresets.aSvf[shK]!!
				}
				val k2 = if (usePreBreakSvf) {
					sliceSvfPreBreak(coresets, mS, mSPre, firstSpliceBreakS1, coresets.ktSvf[shK]!!, 9)
				} else {
					coresets.ktSvf[shK]!!
				}
				val mUse = if (usePreBreakSvf) mSPre else mS
				val pf = pairAccelFitFast(a1, k1, a2, k2, mUse, nYaw = 18, ridge = 0.05, sc = pfScratch)
				psiTs = pf.psi
				var s1 = 0.0
				var s2 = 0.0
				for (i in 0 until mUse * 3) {
					s1 += a1[i] * a1[i]
					s2 += a2[i] * a2[i]
				}
				val avgPowTs = 0.5 * (s1 + s2) / mUse.toDouble()
				r2Ts = if (avgPowTs < 0.02) 0.0 else max(0.0, 1.0 - pf.err / (avgPowTs + 0.01))
			}

			val invDotDenom = 1.0 / (mL.toDouble() * lThN * lTiN + 1e-9)
			var bestGTh = 0
			var bestGSh = 0
			var bestTot = Double.POSITIVE_INFINITY
			for (gTh in 0 until 24) {
				val tx = vThX[gTh]
				val tz = vThZ[gTh]
				val cAccTh = 0.5 * (1.0 - cos(grid24[gTh] - phiThAcc))
				for (gSh in 0 until 24) {
					val sx = vShX[gSh]
					val sz = vShZ[gSh]
					var dotSum = 0.0
					for (m in 0 until mL) dotSum += tx[m] * sx[m] + tz[m] * sz[m]
					val dotTs = dotSum * invDotDenom
					val cFkN = (costFk2d[gTh * 24 + gSh] - minFk) / denomFk
					val cAccTs = 0.5 * (1.0 - cos((grid24[gSh] - grid24[gTh]) - psiTs))
					val cKneeSign = max(0.0, dotTs) * 3.0
					val tot = 2.0 * cFkN + (1.2 * r2Ht) * cAccTh + (1.2 * r2Ts) * cAccTs + cKneeSign
					if (tot < bestTot) {
						bestTot = tot
						bestGTh = gTh
						bestGSh = gSh
					}
				}
			}
			phiInit[thK] = grid24[bestGTh]
			phiInit[shK] = grid24[bestGSh]
		}

		// 5. Optional FEET (8T / 11T): 36-pt S^1 search combining zpSVF4 + shin angular-velocity sagittal alignment
		val footShSlots = intArrayOf(SLOT_L_SH, SLOT_R_SH)
		val footFtSlots = intArrayOf(SLOT_L_FOOT, SLOT_R_FOOT)
		for (sideIdx in 0 until 2) {
			val shK = footShSlots[sideIdx]
			val ftK = footFtSlots[sideIdx]
			if (ftK !in activeSet) continue
			val phiFtAcc: Double
			val r2Ft: Double
			if (shK in activeSet) {
				computeSvfRelYaw(
					proc, coresets, activeSet, quarantined, firstSpliceBreakS1, usePreBreakSvf,
					mSPre, mS, phiInit, pfScratch, shK, ftK, svfOut,
				)
				phiFtAcc = svfOut[0]
				r2Ft = svfOut[1]
			} else {
				phiFtAcc = 0.0
				r2Ft = 0.0
			}
			if (shK in activeSet) {
				val wSh = coresets.wLower[shK]!!
				val wFt = coresets.wLower[ftK]!!
				val cpSh = cos(phiInit[shK])
				val spSh = sin(phiInit[shK])
				val cAngAlign = DoubleArray(36)
				for (g in 0 until 36) {
					val cg = cos(grid36[g])
					val sg = sin(grid36[g])
					var dotW = 0.0
					for (m in 0 until mL) {
						val o = m * 3
						val shx = cpSh * wSh[o] + spSh * wSh[o + 2]
						val shz = -spSh * wSh[o] + cpSh * wSh[o + 2]
						val ftx = cg * wFt[o] + sg * wFt[o + 2]
						val ftz = -sg * wFt[o] + cg * wFt[o + 2]
						dotW -= (shx * ftx + shz * ftz) * coresets.lowerW[m]
					}
					cAngAlign[g] = dotW
				}
				val minA = cAngAlign.minOrNull() ?: 0.0
				val ptpA = (cAngAlign.maxOrNull() ?: 0.0) - minA + 1e-6
				var bestG = 0
				var bestV = Double.POSITIVE_INFINITY
				for (g in 0 until 36) {
					val tot = 1.0 * ((cAngAlign[g] - minA) / ptpA) + (2.0 * r2Ft) * (0.5 * (1.0 - cos(grid36[g] - phiFtAcc)))
					if (tot < bestV) {
						bestV = tot
						bestG = g
					}
				}
				phiInit[ftK] = grid36[bestG]
			} else {
				phiInit[ftK] = phiFtAcc
			}
		}

		// 6. Robust standing body heading psi_body0 (respects live StandLock two-evidence guard when provided)
		val psiBody0 = estimateRobustPsiBody0(
			proc = proc,
			stand = stand,
			config = config,
			activeSet = activeSet,
			phiInit = phiInit,
			lNeckN = lNeckN,
			lSpN = lSpN,
			lHipN = lHipN,
			lThN = lThN,
			lTiN = lTiN,
		)

		// 7. UPPER ARMS: Exact 36-pt Forearm-Sphere Closure + 36-pt Bent-Elbow Humeral Roll (or SVF fallback)
		initUpperArmAzimuths(
			proc = proc,
			coresets = coresets,
			activeSet = activeSet,
			quarantined = quarantined,
			firstSpliceBreakS1 = firstSpliceBreakS1,
			usePreBreakSvf = usePreBreakSvf,
			mSPre = mSPre,
			mS = mS,
			grid36 = grid36,
			psiBody0 = psiBody0,
			phiInit = phiInit,
			dyInit = dyInit,
			lHeadN = lHeadN,
			lNeckN = lNeckN,
			wShN = wShN,
			dShN = dShN,
			lUaN = lUaN,
			pfScratch = pfScratch,
			svfOut = svfOut,
		)

		// 8. Zero-phase 1.0 Hz Crit2 dimensionless knee-flexion damper gain on full stream
		val lowerDamperGain = computeKneeFlexionDamperGain(proc, stand, coresets, activeSet, phiInit)

		return S1InitResult(
			psiBody0 = psiBody0,
			phiInit = phiInit,
			dyInit = dyInit,
			lowerDamperGain = lowerDamperGain,
		)
	}

	private fun estimateRobustPsiBody0(
		proc: PreprocessedStream,
		stand: StandAnchorResult,
		config: SolveConfig,
		activeSet: Set<Int>,
		phiInit: DoubleArray,
		lNeckN: Double,
		lSpN: Double,
		lHipN: Double,
		lThN: Double,
		lTiN: Double,
	): Double {
		var psiBody0 = stand.psiHmd0
		val isLiveStandLock = config.standAnchor != null && !config.standAnchor.hasExplicitStandWindow
		if (isLiveStandLock) {
			val torsoSlots = intArrayOf(SLOT_HIP, SLOT_WAIST, SLOT_CHEST).filter { it in activeSet }.toIntArray()
			if (torsoSlots.isNotEmpty() && proc.n >= 3) {
				val n = proc.n
				val tArr = proc.tSec
				val totalDur = tArr[n - 1] - tArr[0]
				val trimMargin = if (totalDur >= 4.0) 2.2 else min(1.5, 0.35 * totalDur)
				val trimCut = tArr[n - 1] - trimMargin
				val expBodyH = (lNeckN + lSpN + lHipN + lThN + lTiN + 0.06).coerceIn(1.10, 2.20)
				val rTmp = DoubleArray(9)
				val rt = DoubleArray(9)
				val rH = DoubleArray(9)

				val hyArr = DoubleArray(n)
				for (i in 0 until n) {
					if (!proc.hmdOk[i]) continue
					val qo = i * 4
					IkMath.quatToMat3(
						proc.hmdQuat[qo].toDouble(),
						proc.hmdQuat[qo + 1].toDouble(),
						proc.hmdQuat[qo + 2].toDouble(),
						proc.hmdQuat[qo + 3].toDouble(),
						rH,
						0,
					)
					val yaw = IkMath.hmdYawRadFromMat3(rH, 0)
					hyArr[i] = if (yaw.isFinite()) yaw else 0.0
				}

				val torsoYaw = Array(torsoSlots.size) { DoubleArray(n) }
				val maxTorsoTilt = DoubleArray(n)
				val torsoOkAll = BooleanArray(n) { true }
				for (ti in torsoSlots.indices) {
					val slotK = torsoSlots[ti]
					val qf = proc.qFilt[slotK]!!
					val okSlot = proc.imuOk[slotK]
					val r0 = stand.rRaw0[slotK]
					val cp = cos(phiInit[slotK])
					val sp = sin(phiInit[slotK])
					var prevYaw = 0.0
					var hasPrevYaw = false
					for (i in 0 until n) {
						if (okSlot != null && !okSlot[i]) {
							torsoOkAll[i] = false
							torsoYaw[ti][i] = prevYaw
							continue
						}
						val qo = i * 4
						IkMath.quatToMat3(qf[qo].toDouble(), qf[qo + 1].toDouble(), qf[qo + 2].toDouble(), qf[qo + 3].toDouble(), rTmp, 0)
						IkMath.mat3MulTransB(rTmp, 0, r0, 0, rt, 0)
						val tiltDeg = acos(rt[4].coerceIn(-1.0, 1.0)) * IkDefaults.RAD_TO_DEG
						if (tiltDeg.isFinite() && tiltDeg > maxTorsoTilt[i]) maxTorsoTilt[i] = tiltDeg
						val r02 = cp * rt[2] + sp * rt[8]
						val r22 = -sp * rt[2] + cp * rt[8]
						if (r02.isFinite() && r22.isFinite() && r02 * r02 + r22 * r22 >= 1e-12) {
							val rawY = IkMath.wrapRad(atan2(r02, r22) - phiInit[slotK])
							val unwrapped = if (!hasPrevYaw) rawY else prevYaw + IkMath.wrapRad(rawY - prevYaw)
							torsoYaw[ti][i] = unwrapped
							prevYaw = unwrapped
							hasPrevYaw = true
						} else {
							torsoOkAll[i] = false
							torsoYaw[ti][i] = prevYaw
						}
					}
				}

				val thTilt = DoubleArray(n)
				val hasLTh = SLOT_L_TH in activeSet
				val hasRTh = SLOT_R_TH in activeSet
				if (hasLTh || hasRTh) {
					val qLt = proc.qFilt[SLOT_L_TH]
					val qRt = proc.qFilt[SLOT_R_TH]
					val okLt = proc.imuOk[SLOT_L_TH]
					val okRt = proc.imuOk[SLOT_R_TH]
					val r0Lt = stand.rRaw0[SLOT_L_TH]
					val r0Rt = stand.rRaw0[SLOT_R_TH]
					for (i in 0 until n) {
						val qo = i * 4
						var s = 0.0
						var c = 0
						if (qLt != null && (okLt == null || okLt[i])) {
							IkMath.quatToMat3(qLt[qo].toDouble(), qLt[qo + 1].toDouble(), qLt[qo + 2].toDouble(), qLt[qo + 3].toDouble(), rTmp, 0)
							val rt11 = (rTmp[3] * r0Lt[3] + rTmp[4] * r0Lt[4] + rTmp[5] * r0Lt[5]).coerceIn(-1.0, 1.0)
							s += acos(rt11) * IkDefaults.RAD_TO_DEG
							c++
						}
						if (qRt != null && (okRt == null || okRt[i])) {
							IkMath.quatToMat3(qRt[qo].toDouble(), qRt[qo + 1].toDouble(), qRt[qo + 2].toDouble(), qRt[qo + 3].toDouble(), rTmp, 0)
							val rt11 = (rTmp[3] * r0Rt[3] + rTmp[4] * r0Rt[4] + rTmp[5] * r0Rt[5]).coerceIn(-1.0, 1.0)
							s += acos(rt11) * IkDefaults.RAD_TO_DEG
							c++
						}
						if (c > 0) thTilt[i] = s / c.toDouble()
					}
				}

				var firstRealSquatIdx = -1
				var lastRealSquatIdx = -1
				var nSquatF = 0
				for (i in 0 until n) {
					val isSq = thTilt[i] >= 12.0 || maxTorsoTilt[i] >= 12.0
					if (isSq) {
						nSquatF++
						if (firstRealSquatIdx < 0) firstRealSquatIdx = i
						lastRealSquatIdx = i
					}
				}
				if (nSquatF < 8) {
					firstRealSquatIdx = -1
					lastRealSquatIdx = -1
				}

				val validUp = BooleanArray(n)
				val bodyYaw = DoubleArray(n)
				for (i in 0 until n) {
					val hy = proc.hmdPos[i * 3 + 1].toDouble()
					if (!proc.hmdOk[i] || !torsoOkAll[i] || !hy.isFinite() || maxTorsoTilt[i] > 8.0 || hy < stand.yStandHmd - 0.10 * expBodyH) continue
					bodyYaw[i] = when (torsoSlots.size) {
						1 -> torsoYaw[0][i]

						2 -> 0.5 * (torsoYaw[0][i] + torsoYaw[1][i])

						else -> {
							val a = torsoYaw[0][i]
							val b = torsoYaw[1][i]
							val c = torsoYaw[2][i]
							max(min(a, b), min(max(a, b), c))
						}
					}
					validUp[i] = true
				}

				val diffYaw = DoubleArray(n)
				val frameDt = DoubleArray(n)
				val allIdx = IntArray(n)
				var allCnt = 0
				val preEnd = if (firstRealSquatIdx > 0) firstRealSquatIdx else 0
				val preIdx = IntArray(n)
				var preCnt = 0
				var preDur = 0.0
				val postStart = if (lastRealSquatIdx >= 0) lastRealSquatIdx + 1 else n
				val postIdx = IntArray(n)
				var postCnt = 0
				var postDur = 0.0
				val walkIdx = IntArray(n)
				var walkCnt = 0
				var walkDur = 0.0

				for (i in 0 until n) {
					if (!validUp[i] || tArr[i] >= trimCut) continue
					var hWyOk = true
					if (i in 1 until n - 1) {
						val dt2 = tArr[i + 1] - tArr[i - 1]
						if (!proc.hmdOk[i - 1] || !proc.hmdOk[i + 1] || dt2 <= 1e-3 || (tArr[i] - tArr[i - 1]) > GAP_RESET_S || (tArr[i + 1] - tArr[i]) > GAP_RESET_S) {
							hWyOk = false
						} else if (abs(IkMath.wrapDeg((hyArr[i + 1] - hyArr[i - 1]) * IkDefaults.RAD_TO_DEG)) / dt2 > 12.0) {
							hWyOk = false
						}
					}
					if (!hWyOk) continue
					if (i in 1 until n - 1 && validUp[i - 1] && validUp[i + 1]) {
						val dtB = tArr[i + 1] - tArr[i - 1]
						if (dtB > 1e-3 && abs(IkMath.wrapDeg((bodyYaw[i + 1] - bodyYaw[i - 1]) * IkDefaults.RAD_TO_DEG)) / dtB > 15.0) continue
					}
					val dti = if (i + 1 < n) (tArr[i + 1] - tArr[i]).coerceIn(0.004, 0.20) else proc.dt
					diffYaw[i] = IkMath.wrapRad(hyArr[i] - bodyYaw[i])
					frameDt[i] = dti
					allIdx[allCnt++] = i
					if (i < preEnd) {
						preIdx[preCnt++] = i
						preDur += dti
					}
					if (i >= postStart) {
						postIdx[postCnt++] = i
						postDur += dti
						val vxz = hypot(proc.hmdVel[i * 3 + 0].toDouble(), proc.hmdVel[i * 3 + 2].toDouble())
						if (vxz > 0.18) {
							walkIdx[walkCnt++] = i
							walkDur += dti
						}
					}
				}

				fun weightedCircMed(indices: IntArray, rawCnt: Int): Double {
					if (rawCnt <= 0) return stand.psiHmd0
					val maxBins = 240
					val step = max(1, (rawCnt + maxBins - 1) / maxBins)
					val angs = DoubleArray(min(rawCnt, maxBins + 1))
					val wts = DoubleArray(angs.size)
					var m = 0
					var s = 0
					while (s < rawCnt && m < angs.size) {
						val e = min(rawCnt, s + step)
						var ws = 0.0
						for (p in s until e) ws += frameDt[indices[p]]
						angs[m] = diffYaw[indices[(s + e) ushr 1]]
						wts[m] = ws
						m++
						s = e
					}
					var bestA = angs[0]
					var bestC = Double.POSITIVE_INFINITY
					for (a in 0 until m) {
						var c = 0.0
						for (b in 0 until m) c += wts[b] * abs(IkMath.wrapRad(angs[b] - angs[a]))
						if (c < bestC) {
							bestC = c
							bestA = angs[a]
						}
					}
					return IkMath.wrapRad(bestA)
				}

				fun inlierDur(indices: IntArray, rawCnt: Int, med: Double, tolDeg: Double): Double {
					var dur = 0.0
					for (p in 0 until rawCnt) {
						val idx = indices[p]
						if (abs(IkMath.wrapDeg((diffYaw[idx] - med) * IkDefaults.RAD_TO_DEG)) <= tolDeg) dur += frameDt[idx]
					}
					return dur
				}

				var overrode = false
				// Evidence (A): pre-squat and post-squat coherent plateaus agree (<= 4.0 deg) and both disagree (> 3.5 deg) with StandLock
				if (preDur >= 1.5 && preCnt >= 5 && postDur >= 2.0 && postCnt >= 5) {
					val medPre = weightedCircMed(preIdx, preCnt)
					val preInl = inlierDur(preIdx, preCnt, medPre, 5.0)
					val medPost = weightedCircMed(postIdx, postCnt)
					val postInl = inlierDur(postIdx, postCnt, medPost, 5.0)
					if (preInl >= 0.65 * preDur &&
						postInl >= 0.65 * postDur &&
						abs(IkMath.wrapDeg((medPre - medPost) * IkDefaults.RAD_TO_DEG)) <= 4.0 &&
						abs(IkMath.wrapDeg((medPre - stand.psiHmd0) * IkDefaults.RAD_TO_DEG)) > 3.5 &&
						abs(IkMath.wrapDeg((medPost - stand.psiHmd0) * IkDefaults.RAD_TO_DEG)) > 3.5
					) {
						psiBody0 = if (postDur >= 3.0) medPost else weightedCircMed(allIdx, allCnt)
						overrode = true
					}
				}
				// Evidence (B): sustained post-squat active walking (>= 3.0 s > 0.18 m/s, >= 65% inliers within 6 deg) disagreeing > 4.0 deg
				if (!overrode && walkDur >= 3.0 && walkCnt >= 5) {
					val medWalk = weightedCircMed(walkIdx, walkCnt)
					val walkInl = inlierDur(walkIdx, walkCnt, medWalk, 6.0)
					if (walkInl >= 3.0 &&
						walkInl >= 0.65 * walkDur &&
						abs(IkMath.wrapDeg((medWalk - stand.psiHmd0) * IkDefaults.RAD_TO_DEG)) > 4.0
					) {
						psiBody0 = medWalk
					}
				}
			}
		} else if (SLOT_CHEST in activeSet) {
			val phiCh = phiInit[SLOT_CHEST]
			val qCh = proc.qFilt[SLOT_CHEST]!!
			val okCh = proc.imuOk[SLOT_CHEST]
			val r0Ch = stand.rRaw0[SLOT_CHEST]
			val n = proc.n
			val rTmp = DoubleArray(9)
			val rt = DoubleArray(9)
			val rH = DoubleArray(9)
			val sinAll = DoubleArray(n)
			val cosAll = DoubleArray(n)
			var upCnt = 0
			val cp = cos(phiCh)
			val sp = sin(phiCh)
			for (i in 0 until n) {
				if (!proc.hmdOk[i] || (okCh != null && !okCh[i])) continue
				val qo = i * 4
				IkMath.quatToMat3(qCh[qo].toDouble(), qCh[qo + 1].toDouble(), qCh[qo + 2].toDouble(), qCh[qo + 3].toDouble(), rTmp, 0)
				val rt11 = rTmp[3] * r0Ch[3] + rTmp[4] * r0Ch[4] + rTmp[5] * r0Ch[5]
				if (!rt11.isFinite() || rt11 <= 0.85) continue
				IkMath.mat3MulTransB(rTmp, 0, r0Ch, 0, rt, 0)
				val r02 = cp * rt[2] + sp * rt[8]
				val r22 = -sp * rt[2] + cp * rt[8]
				if (!r02.isFinite() || !r22.isFinite() || r02 * r02 + r22 * r22 < 1e-12) continue
				val dpsi = IkMath.wrapRad(atan2(r02, r22) - phiCh)
				IkMath.quatToMat3(
					proc.hmdQuat[qo].toDouble(),
					proc.hmdQuat[qo + 1].toDouble(),
					proc.hmdQuat[qo + 2].toDouble(),
					proc.hmdQuat[qo + 3].toDouble(),
					rH,
					0,
				)
				val hmdYaw = IkMath.hmdYawRadFromMat3(rH, 0)
				if (!hmdYaw.isFinite()) continue
				val cand = IkMath.wrapRad(hmdYaw - dpsi)
				sinAll[upCnt] = sin(cand)
				cosAll[upCnt] = cos(cand)
				upCnt++
			}
			if (upCnt >= 15) {
				val medSin = IkMath.medianInPlace(sinAll, upCnt)
				val medCos = IkMath.medianInPlace(cosAll, upCnt)
				if (medSin.isFinite() && medCos.isFinite() && medSin * medSin + medCos * medCos >= 1e-12) {
					psiBody0 = atan2(medSin, medCos)
				}
			}
		}
		return psiBody0
	}

	private fun initUpperArmAzimuths(
		proc: PreprocessedStream,
		coresets: ChainCoresets,
		activeSet: Set<Int>,
		quarantined: BooleanArray,
		firstSpliceBreakS1: Double,
		usePreBreakSvf: Boolean,
		mSPre: Int,
		mS: Int,
		grid36: DoubleArray,
		psiBody0: Double,
		phiInit: DoubleArray,
		dyInit: DoubleArray,
		lHeadN: Double,
		lNeckN: Double,
		wShN: Double,
		dShN: Double,
		lUaN: Double,
		pfScratch: PairFitScratch,
		svfOut: DoubleArray,
	) {
		val armBySide = arrayOfNulls<ArmCoresetData>(2)
		for (ad in coresets.arms) armBySide[ad.side] = ad
		val uaSlots = intArrayOf(SLOT_L_UA, SLOT_R_UA)
		val ryChL = DoubleArray(9)
		val ryChR = DoubleArray(9)
		val rTmp1 = DoubleArray(9)
		val rChA = DoubleArray(9)
		val rUaBase = DoubleArray(9)
		val ryUaL = DoubleArray(9)
		val ryUaR = DoubleArray(9)
		val v3 = DoubleArray(3)

		for (sideIdx in 0 until 2) {
			val uaK = uaSlots[sideIdx]
			if (uaK !in activeSet) continue
			val ad = armBySide[sideIdx]
			if (ad != null && ad.m >= 5 && SLOT_CHEST in activeSet) {
				val ma = ad.m
				val pShA = DoubleArray(ma * 3)
				IkMath.rotYMat3(phiInit[SLOT_CHEST], ryChL, 0)
				IkMath.rotYMat3(psiBody0 - phiInit[SLOT_CHEST], ryChR, 0)
				for (m in 0 until ma) {
					IkMath.mat3Mul(ryChL, 0, ad.rtCh, m * 9, rTmp1, 0)
					IkMath.mat3Mul(rTmp1, 0, ryChR, 0, rChA, 0)
					IkMath.mat3MulVec(ad.rHmd, m * 9, 0.0, -lNeckN, lHeadN, v3, 0)
					val pnx = ad.pHmd[m * 3 + 0] + v3[0]
					val pny = ad.pHmd[m * 3 + 1] + v3[1]
					val pnz = ad.pHmd[m * 3 + 2] + v3[2]
					IkMath.mat3MulVec(rChA, 0, 0.5 * ad.sign * wShN, -dShN, 0.0, v3, 0)
					pShA[m * 3 + 0] = pnx + v3[0]
					pShA[m * 3 + 1] = pny + v3[1]
					pShA[m * 3 + 2] = pnz + v3[2]
				}
				val sw = ad.w.sum() + 1e-9
				val dists = DoubleArray(ma)
				var bestG = 0
				var bestScore = Double.POSITIVE_INFINITY
				for (g in 0 until 36) {
					val cg = cos(grid36[g])
					val sg = sin(grid36[g])
					var muD = 0.0
					for (m in 0 until ma) {
						val u0 = ad.rtUa[m * 9 + 1]
						val u1 = ad.rtUa[m * 9 + 4]
						val u2 = ad.rtUa[m * 9 + 7]
						val pelX = pShA[m * 3 + 0] - (cg * u0 + sg * u2) * lUaN
						val pelY = pShA[m * 3 + 1] - u1 * lUaN
						val pelZ = pShA[m * 3 + 2] - (-sg * u0 + cg * u2) * lUaN
						val dx = ad.pHand[m * 3 + 0] - pelX
						val dy = ad.pHand[m * 3 + 1] - pelY
						val dz = ad.pHand[m * 3 + 2] - pelZ
						val dn = sqrt(dx * dx + dy * dy + dz * dz)
						dists[m] = dn
						muD += dn * ad.w[m]
					}
					muD /= sw
					var varD = 0.0
					for (m in 0 until ma) {
						val d = dists[m] - muD
						varD += d * d * ad.w[m]
					}
					varD /= sw
					val pen = max(0.0, 0.18 - muD) * max(0.0, 0.18 - muD) + max(0.0, muD - 0.55) * max(0.0, muD - 0.55)
					val sc = varD + 2.0 * pen
					if (sc < bestScore) {
						bestScore = sc
						bestG = g
					}
				}
				val phiUa = grid36[bestG]
				phiInit[uaK] = phiUa

				// Bent-elbow humeral roll d_y init
				val cpU = cos(phiUa)
				val spU = sin(phiUa)
				val vFaHat = DoubleArray(ma * 3)
				val wBend = DoubleArray(ma)
				var sumBend = 0.0
				for (m in 0 until ma) {
					val u0 = ad.rtUa[m * 9 + 1]
					val u1 = ad.rtUa[m * 9 + 4]
					val u2 = ad.rtUa[m * 9 + 7]
					val uwx = cpU * u0 + spU * u2
					val uwy = u1
					val uwz = -spU * u0 + cpU * u2
					val fx = ad.pHand[m * 3 + 0] - (pShA[m * 3 + 0] - uwx * lUaN)
					val fy = ad.pHand[m * 3 + 1] - (pShA[m * 3 + 1] - uwy * lUaN)
					val fz = ad.pHand[m * 3 + 2] - (pShA[m * 3 + 2] - uwz * lUaN)
					val fn = sqrt(fx * fx + fy * fy + fz * fz) + 1e-9
					val fhx = fx / fn
					val fhy = fy / fn
					val fhz = fz / fn
					vFaHat[m * 3 + 0] = fhx
					vFaHat[m * 3 + 1] = fhy
					vFaHat[m * 3 + 2] = fhz
					val cosEl = ((-uwx) * fhx + (-uwy) * fhy + (-uwz) * fhz).coerceIn(-1.0, 1.0)
					val wb = (1.0 - cosEl * cosEl) * ad.w[m]
					wBend[m] = wb
					sumBend += wb
				}
				if (sumBend > 0.2) {
					IkMath.rotYMat3(phiUa, ryUaL, 0)
					var bestDy = 0.0
					var bestC = Double.POSITIVE_INFINITY
					for (g in 0 until 36) {
						val dy = grid36[g]
						IkMath.rotYMat3(psiBody0 + dy - phiUa, ryUaR, 0)
						val rx0 = ryUaR[0]
						val rx1 = ryUaR[3]
						val rx2 = ryUaR[6]
						val nz0 = -ryUaR[2]
						val nz1 = -ryUaR[5]
						val nz2 = -ryUaR[8]
						var cVal = 0.0
						for (m in 0 until ma) {
							IkMath.mat3Mul(ryUaL, 0, ad.rtUa, m * 9, rUaBase, 0)
							IkMath.mat3MulVec(rUaBase, 0, rx0, rx1, rx2, v3, 0)
							val fhx = vFaHat[m * 3 + 0]
							val fhy = vFaHat[m * 3 + 1]
							val fhz = vFaHat[m * 3 + 2]
							val orth = v3[0] * fhx + v3[1] * fhy + v3[2] * fhz
							IkMath.mat3MulVec(rUaBase, 0, nz0, nz1, nz2, v3, 0)
							val backPen = max(0.0, -(v3[0] * fhx + v3[1] * fhy + v3[2] * fhz))
							cVal += wBend[m] * (orth * orth + 1.5 * backPen * backPen)
						}
						if (cVal < bestC) {
							bestC = cVal
							bestDy = dy
						}
					}
					dyInit[uaK] = bestDy
				}
			} else if (SLOT_CHEST in activeSet) {
				computeSvfRelYaw(
					proc, coresets, activeSet, quarantined, firstSpliceBreakS1, usePreBreakSvf,
					mSPre, mS, phiInit, pfScratch, SLOT_CHEST, uaK, svfOut,
				)
				phiInit[uaK] = svfOut[0]
			}
		}
	}

	/**
	 * Dimensionless, stature- and floor-shift-invariant knee-flexion damper for Sig28:
	 * `g_knee(cosK) = g_min + (1 - g_min) * smoothstep((cosK - 0.70) / (0.94 - 0.70))`
	 * (`g_min = 0.15`, zero-phase `1.0 Hz` Crit2). Keeps `Sig28 = 1.0` on straight-leg forward bows
	 * (`cosK >= 0.94`, knee bend `< 20 deg`) and damps smoothly to `g_min` on squats (`cosK <= 0.70`,
	 * knee bend `>= 45.6 deg`, matching live `AnalyticalSmoothSpine` crouch damper).
	 */
	private fun computeKneeFlexionDamperGain(
		proc: PreprocessedStream,
		stand: StandAnchorResult,
		coresets: ChainCoresets,
		activeSet: Set<Int>,
		phiInit: DoubleArray,
	): DoubleArray {
		val mL = coresets.mLower
		val lowerDamperGain = DoubleArray(mL) { 1.0 }
		if (mL <= 0 ||
			proc.n <= 0 ||
			SLOT_L_TH !in activeSet ||
			SLOT_R_TH !in activeSet ||
			SLOT_L_SH !in activeSet ||
			SLOT_R_SH !in activeSet
		) {
			return lowerDamperGain
		}
		val nFull = proc.n
		val gMin = 0.15
		val rawDamper = DoubleArray(nFull) { 1.0 }
		val smoothDamper = DoubleArray(nFull)
		val qLt = proc.qFilt[SLOT_L_TH]!!
		val qRt = proc.qFilt[SLOT_R_TH]!!
		val qLs = proc.qFilt[SLOT_L_SH]!!
		val qRs = proc.qFilt[SLOT_R_SH]!!
		val okLt = proc.imuOk[SLOT_L_TH]
		val okRt = proc.imuOk[SLOT_R_TH]
		val okLs = proc.imuOk[SLOT_L_SH]
		val okRs = proc.imuOk[SLOT_R_SH]
		val r0Lt = stand.rRaw0[SLOT_L_TH]
		val r0Rt = stand.rRaw0[SLOT_R_TH]
		val r0Ls = stand.rRaw0[SLOT_L_SH]
		val r0Rs = stand.rRaw0[SLOT_R_SH]
		val cLt = cos(phiInit[SLOT_L_TH])
		val sLt = sin(phiInit[SLOT_L_TH])
		val cRt = cos(phiInit[SLOT_R_TH])
		val sRt = sin(phiInit[SLOT_R_TH])
		val cLs = cos(phiInit[SLOT_L_SH])
		val sLs = sin(phiInit[SLOT_L_SH])
		val cRs = cos(phiInit[SLOT_R_SH])
		val sRs = sin(phiInit[SLOT_R_SH])
		val rTmpD = DoubleArray(9)
		val rtTmpD = DoubleArray(9)
		val invSpan = 1.0 / (0.94 - 0.70)
		for (i in 0 until nFull) {
			if ((okLt != null && !okLt[i]) ||
				(okRt != null && !okRt[i]) ||
				(okLs != null && !okLs[i]) ||
				(okRs != null && !okRs[i])
			) {
				continue
			}
			val qo = i * 4
			IkMath.quatToMat3(qLt[qo].toDouble(), qLt[qo + 1].toDouble(), qLt[qo + 2].toDouble(), qLt[qo + 3].toDouble(), rTmpD, 0)
			IkMath.mat3MulTransB(rTmpD, 0, r0Lt, 0, rtTmpD, 0)
			val ltx = cLt * rtTmpD[1] + sLt * rtTmpD[7]
			val lty = rtTmpD[4]
			val ltz = -sLt * rtTmpD[1] + cLt * rtTmpD[7]

			IkMath.quatToMat3(qLs[qo].toDouble(), qLs[qo + 1].toDouble(), qLs[qo + 2].toDouble(), qLs[qo + 3].toDouble(), rTmpD, 0)
			IkMath.mat3MulTransB(rTmpD, 0, r0Ls, 0, rtTmpD, 0)
			val lsx = cLs * rtTmpD[1] + sLs * rtTmpD[7]
			val lsy = rtTmpD[4]
			val lsz = -sLs * rtTmpD[1] + cLs * rtTmpD[7]

			IkMath.quatToMat3(qRt[qo].toDouble(), qRt[qo + 1].toDouble(), qRt[qo + 2].toDouble(), qRt[qo + 3].toDouble(), rTmpD, 0)
			IkMath.mat3MulTransB(rTmpD, 0, r0Rt, 0, rtTmpD, 0)
			val rtx = cRt * rtTmpD[1] + sRt * rtTmpD[7]
			val rty = rtTmpD[4]
			val rtz = -sRt * rtTmpD[1] + cRt * rtTmpD[7]

			IkMath.quatToMat3(qRs[qo].toDouble(), qRs[qo + 1].toDouble(), qRs[qo + 2].toDouble(), qRs[qo + 3].toDouble(), rTmpD, 0)
			IkMath.mat3MulTransB(rTmpD, 0, r0Rs, 0, rtTmpD, 0)
			val rsx = cRs * rtTmpD[1] + sRs * rtTmpD[7]
			val rsy = rtTmpD[4]
			val rsz = -sRs * rtTmpD[1] + cRs * rtTmpD[7]

			val meanCosK = 0.5 * ((ltx * lsx + lty * lsy + ltz * lsz) + (rtx * rsx + rty * rsy + rtz * rsz))
			if (meanCosK.isFinite()) {
				val u = ((meanCosK - 0.70) * invSpan).coerceIn(0.0, 1.0)
				val ss = u * u * (3.0 - 2.0 * u)
				rawDamper[i] = gMin + (1.0 - gMin) * ss
			}
		}
		val damperTauS = 1.0 / (2.0 * PI * 1.0)
		IkMath.zpFiltFiltExact(
			x = rawDamper,
			n = nFull,
			d = 1,
			t = proc.tSec,
			tauS = damperTauS,
			zeta = 1.0,
			gapResetS = GAP_RESET_S,
			out = smoothDamper,
		)
		for (m in 0 until mL) {
			val idx = coresets.lowerIdx[m]
			val g = if (idx in 0 until nFull) smoothDamper[idx] else 1.0
			lowerDamperGain[m] = if (g.isFinite()) g.coerceIn(gMin, 1.0) else 1.0
		}
		return lowerDamperGain
	}

	private class WristCand(
		val lua: Double,
		val lla: Double,
		val rmsInCm: Double,
		val svOkCond: Double,
		val flexOk: Boolean,
		val pwPerArm: Array<DoubleArray>,
		val phiPerArm: DoubleArray,
	)

	private fun isWristCandGeomValid(c: WristCand): Boolean {
		if (!c.rmsInCm.isFinite() || !c.lua.isFinite() || !c.lla.isFinite()) return false
		for (i in c.phiPerArm.indices) {
			if (!c.phiPerArm[i].isFinite()) return false
		}
		return c.rmsInCm <= 4.0 && c.lua in 0.152..0.448 && c.lla in 0.152..0.448
	}

	private fun isWristCandValid(c: WristCand): Boolean = isWristCandGeomValid(c) && c.svOkCond < 1000.0 && c.flexOk

	private fun areAllPwFinite(pwPerArm: Array<DoubleArray>): Boolean {
		for (aIdx in pwPerArm.indices) {
			val pw = pwPerArm[aIdx]
			for (k in pw.indices) {
				if (!pw[k].isFinite()) return false
			}
		}
		return true
	}

	private fun evalArmPhiScore(
		phiCand: Double,
		ma: Int,
		pw: DoubleArray,
		pSh0: DoubleArray,
		rChY: DoubleArray,
		rtUaY0: DoubleArray,
		rtUaY1: DoubleArray,
		rtUaY2: DoubleArray,
		w: DoubleArray,
		sw: Double,
		dShN: Double,
		lUaN: Double,
		muDMax: Double,
		dists: DoubleArray,
	): Double {
		val cg = cos(phiCand)
		val sg = sin(phiCand)
		var muD = 0.0
		for (m in 0 until ma) {
			val u0 = rtUaY0[m]
			val u1 = rtUaY1[m]
			val u2 = rtUaY2[m]
			val sx = pSh0[m * 3 + 0] - dShN * rChY[m * 3 + 0]
			val sy = pSh0[m * 3 + 1] - dShN * rChY[m * 3 + 1]
			val sz = pSh0[m * 3 + 2] - dShN * rChY[m * 3 + 2]
			val dx = pw[m * 3 + 0] - (sx - (cg * u0 + sg * u2) * lUaN)
			val dy = pw[m * 3 + 1] - (sy - u1 * lUaN)
			val dz = pw[m * 3 + 2] - (sz - (-sg * u0 + cg * u2) * lUaN)
			val dn = sqrt(dx * dx + dy * dy + dz * dz)
			dists[m] = dn
			muD += dn * w[m]
		}
		muD /= sw
		var varD = 0.0
		for (m in 0 until ma) {
			val d = dists[m] - muD
			varD += d * d * w[m]
		}
		varD /= sw
		val pen = max(0.0, 0.16 - muD) * max(0.0, 0.16 - muD) + max(0.0, muD - muDMax) * max(0.0, muD - muDMax)
		return varD + 2.0 * pen
	}

	private fun refineArmPhiForWrist(
		ma: Int,
		pw: DoubleArray,
		pSh0: DoubleArray,
		rChY: DoubleArray,
		rtUaY0: DoubleArray,
		rtUaY1: DoubleArray,
		rtUaY2: DoubleArray,
		w: DoubleArray,
		sw: Double,
		s1Phi: Double,
		dShN: Double,
		lUaN: Double,
		muDMax: Double,
		grid36: DoubleArray,
	): Double {
		val dists = DoubleArray(ma)
		var bestPhi = s1Phi
		var bestSc = Double.POSITIVE_INFINITY
		for (g in 0 until 36) {
			val dPhi = IkMath.wrapRad(grid36[g] - s1Phi)
			val sc = evalArmPhiScore(grid36[g], ma, pw, pSh0, rChY, rtUaY0, rtUaY1, rtUaY2, w, sw, dShN, lUaN, muDMax, dists) +
				0.002 *
				dPhi *
				dPhi
			if (sc < bestSc) {
				bestSc = sc
				bestPhi = grid36[g]
			}
		}
		val coarsePhi = bestPhi
		for (df in -9..9) {
			val candPhi = IkMath.wrapRad(coarsePhi + df * IkDefaults.DEG_TO_RAD)
			val dPhi = IkMath.wrapRad(candPhi - s1Phi)
			val sc = evalArmPhiScore(candPhi, ma, pw, pSh0, rChY, rtUaY0, rtUaY1, rtUaY2, w, sw, dShN, lUaN, muDMax, dists) +
				0.002 *
				dPhi *
				dPhi
			if (sc < bestSc) {
				bestSc = sc
				bestPhi = candPhi
			}
		}
		return bestPhi
	}

	private fun runWristIrlsGn(
		nG: Int,
		totalM: Int,
		pSh0A: DoubleArray,
		rChYA: DoubleArray,
		rChXA: DoubleArray,
		rtUaY0A: DoubleArray,
		rtUaY1A: DoubleArray,
		rtUaY2A: DoubleArray,
		armOfObs: IntArray,
		pwA: DoubleArray,
		pwPerArm: Array<DoubleArray>,
		phiPerArm: DoubleArray,
		lUaN: Double,
		lLaN: Double,
		dShN: Double,
		wShN: Double,
		hY: Double,
		hZ: Double,
		useUnprojCtrl: Boolean,
		sigWShCm: Double,
	): WristCand {
		val mObs = totalM
		val rUaYA = DoubleArray(mObs * 3)
		var lua = lUaN
		var lla = lLaN
		var sd = dShN
		var dWSh = 0.0
		val nDim = 4 + nG
		val hN = DoubleArray(nDim * nDim)
		val lN = DoubleArray(nDim * nDim)
		val gN = DoubleArray(nDim)
		val stepN = DoubleArray(nDim)
		val jRow = DoubleArray(nDim)
		val cpArm = DoubleArray(nG)
		val spArm = DoubleArray(nG)
		val pSd = ((0.15 * mObs) / (4.5 * 4.5)) * 100.0 * 100.0
		val pWSh = ((0.15 * mObs) / (sigWShCm * sigWShCm)) * 100.0 * 100.0
		val resArr = DoubleArray(mObs)
		val absResArr = DoubleArray(mObs)
		val absScratch = DoubleArray(mObs)
		val j0Arr = DoubleArray(mObs)
		val j2Arr = DoubleArray(mObs)
		val j3Arr = DoubleArray(mObs)
		val jPhiArr = DoubleArray(mObs)

		for (it in 0 until 20) {
			for (aIdx in 0 until nG) {
				cpArm[aIdx] = cos(phiPerArm[aIdx])
				spArm[aIdx] = sin(phiPerArm[aIdx])
			}
			val dEffCur = if (useUnprojCtrl) hypot(lla + hZ, hY) else lla
			val j1Lla = if (useUnprojCtrl) -100.0 * (lla + hZ) / max(dEffCur, 1e-6) else -100.0
			for (i in 0 until mObs) {
				val o = i * 3
				val aIdx = armOfObs[i]
				val u0 = rtUaY0A[i]
				val u1 = rtUaY1A[i]
				val u2 = rtUaY2A[i]
				val ry0 = cpArm[aIdx] * u0 + spArm[aIdx] * u2
				val ry1 = u1
				val ry2 = -spArm[aIdx] * u0 + cpArm[aIdx] * u2
				rUaYA[o + 0] = ry0
				rUaYA[o + 1] = ry1
				rUaYA[o + 2] = ry2
				val vx = pwA[o + 0] - (pSh0A[o + 0] + dWSh * rChXA[o + 0] - sd * rChYA[o + 0] - lua * ry0)
				val vy = pwA[o + 1] - (pSh0A[o + 1] + dWSh * rChXA[o + 1] - sd * rChYA[o + 1] - lua * ry1)
				val vz = pwA[o + 2] - (pSh0A[o + 2] + dWSh * rChXA[o + 2] - sd * rChYA[o + 2] - lua * ry2)
				val norm = sqrt(vx * vx + vy * vy + vz * vz).coerceAtLeast(1e-6)
				val ux = vx / norm
				val uy = vy / norm
				val uz = vz / norm
				val resCm = (norm - dEffCur) * 100.0
				resArr[i] = resCm
				absResArr[i] = abs(resCm)
				j0Arr[i] = (ux * ry0 + uy * ry1 + uz * ry2) * 100.0
				j2Arr[i] = (ux * rChYA[o + 0] + uy * rChYA[o + 1] + uz * rChYA[o + 2]) * 100.0
				j3Arr[i] = -(ux * rChXA[o + 0] + uy * rChXA[o + 1] + uz * rChXA[o + 2]) * 100.0
				jPhiArr[i] = lua * (ux * ry2 - uz * ry0) * 100.0
			}
			System.arraycopy(absResArr, 0, absScratch, 0, mObs)
			val medAbs = IkMath.medianInPlace(absScratch, mObs)
			val scaleC = max(2.8, 2.0 * 1.4826 * medAbs)
			hN.fill(0.0)
			gN.fill(0.0)
			hN[2 * nDim + 2] = pSd
			gN[2] = pSd * (sd - dShN)
			hN[3 * nDim + 3] = pWSh
			gN[3] = pWSh * dWSh
			for (i in 0 until mObs) {
				val r = resArr[i]
				val wt = if (it < 4) {
					1.0 / sqrt(1.0 + (r / 2.5) * (r / 2.5))
				} else {
					val u = r / scaleC
					1.0 / (1.0 + u * u)
				}
				jRow.fill(0.0)
				jRow[0] = j0Arr[i]
				jRow[1] = j1Lla
				jRow[2] = j2Arr[i]
				jRow[3] = j3Arr[i]
				jRow[4 + armOfObs[i]] = jPhiArr[i]
				for (a in 0 until nDim) {
					val wja = wt * jRow[a]
					if (wja == 0.0) continue
					gN[a] += wja * r
					val aOff = a * nDim
					for (b in a until nDim) {
						val jb = jRow[b]
						if (jb != 0.0) hN[aOff + b] += wja * jb
					}
				}
			}
			for (a in 0 until nDim) {
				for (b in a + 1 until nDim) {
					hN[b * nDim + a] = hN[a * nDim + b]
				}
			}
			for (a in 0 until 4) hN[a * nDim + a] += 1e-2
			for (a in 4 until nDim) hN[a * nDim + a] += 1.0
			if (!IkMath.solveSpdCholeskyInPlace(nDim, hN, gN, stepN, lN)) break
			val nUa = (lua - stepN[0].coerceIn(-0.04, 0.04)).coerceIn(0.15, 0.45)
			val nLa = (lla - stepN[1].coerceIn(-0.04, 0.04)).coerceIn(0.15, 0.45)
			val nSd = (sd - stepN[2].coerceIn(-0.04, 0.04)).coerceIn(0.04, 0.16)
			val nDWSh = (dWSh - stepN[3].coerceIn(-0.04, 0.04)).coerceIn(0.22 - wShN, 0.55 - wShN)
			var diff = max(max(abs(nUa - lua), abs(nLa - lla)), max(abs(nSd - sd), abs(nDWSh - dWSh)))
			lua = nUa
			lla = nLa
			sd = nSd
			dWSh = nDWSh
			for (aIdx in 0 until nG) {
				val dPhi = stepN[4 + aIdx].coerceIn(-0.25, 0.25)
				phiPerArm[aIdx] = IkMath.wrapRad(phiPerArm[aIdx] - dPhi)
				diff = max(diff, abs(dPhi) * 0.25)
			}
			if (diff < 1e-5) break
		}

		for (aIdx in 0 until nG) {
			cpArm[aIdx] = cos(phiPerArm[aIdx])
			spArm[aIdx] = sin(phiPerArm[aIdx])
		}
		for (i in 0 until mObs) {
			val o = i * 3
			val aIdx = armOfObs[i]
			val u0 = rtUaY0A[i]
			val u1 = rtUaY1A[i]
			val u2 = rtUaY2A[i]
			rUaYA[o + 0] = cpArm[aIdx] * u0 + spArm[aIdx] * u2
			rUaYA[o + 1] = u1
			rUaYA[o + 2] = -spArm[aIdx] * u0 + cpArm[aIdx] * u2
		}

		val dEffFin = if (useUnprojCtrl) hypot(lla + hZ, hY) else lla
		val j1Fin = if (useUnprojCtrl) -100.0 * (lla + hZ) / max(dEffFin, 1e-6) else -100.0
		var g00 = 0.0
		var g01 = 0.0
		var g11 = 0.0
		var bentCount = 0
		for (i in 0 until mObs) {
			val o = i * 3
			val vx = pwA[o + 0] - (pSh0A[o + 0] + dWSh * rChXA[o + 0] - sd * rChYA[o + 0] - lua * rUaYA[o + 0])
			val vy = pwA[o + 1] - (pSh0A[o + 1] + dWSh * rChXA[o + 1] - sd * rChYA[o + 1] - lua * rUaYA[o + 1])
			val vz = pwA[o + 2] - (pSh0A[o + 2] + dWSh * rChXA[o + 2] - sd * rChYA[o + 2] - lua * rUaYA[o + 2])
			val norm = sqrt(vx * vx + vy * vy + vz * vz).coerceAtLeast(1e-6)
			val resCm = (norm - dEffFin) * 100.0
			resArr[i] = resCm
			absResArr[i] = abs(resCm)
			val dotUa = (vx * rUaYA[o + 0] + vy * rUaYA[o + 1] + vz * rUaYA[o + 2]) / norm
			val flexDeg = acos((-dotUa).coerceIn(-1.0, 1.0)) * IkDefaults.RAD_TO_DEG
			if (flexDeg in 65.0..135.0) bentCount++
			val j0 = dotUa * 100.0
			val j1 = j1Fin
			g00 += j0 * j0
			g01 += j0 * j1
			g11 += j1 * j1
		}
		val invM = 1.0 / max(1, mObs).toDouble()
		val m00 = g00 * invM
		val m01 = g01 * invM
		val m11 = g11 * invM
		val tr = m00 + m11
		val df = m00 - m11
		val disc = sqrt(max(0.0, df * df + 4.0 * m01 * m01))
		val sv0 = sqrt(max(0.0, 0.5 * (tr + disc)))
		val sv1 = sqrt(max(0.0, 0.5 * (tr - disc)))
		val cond = if (sv1 > 1e-6) sv0 / sv1 else 999.0

		System.arraycopy(absResArr, 0, absScratch, 0, mObs)
		val medAbs = IkMath.medianInPlace(absScratch, mObs)
		val inlierCut = max(6.0, 3.0 * medAbs)
		var errSqIn = 0.0
		var inCnt = 0
		var errSqAll = 0.0
		for (i in 0 until mObs) {
			val e = resArr[i]
			errSqAll += e * e
			if (absResArr[i] <= inlierCut) {
				errSqIn += e * e
				inCnt++
			}
		}
		val rmsInCm = if (inCnt > 0) sqrt(errSqIn / inCnt) else sqrt(errSqAll / max(1, mObs))
		val svOkCond = if (sv1 >= 12.0 && cond <= 12.0) cond else (1000.0 + cond)
		val reqBent = max(if (nG >= 2) 8 else 6, ceil(0.10 * mObs).toInt())
		return WristCand(lua, lla, rmsInCm, svOkCond, bentCount >= reqBent, pwPerArm, phiPerArm)
	}

	private fun evalWristCandidate(
		group: List<ArmCoresetData>,
		totalM: Int,
		pSh0PerArm: Array<DoubleArray>,
		rChYPerArm: Array<DoubleArray>,
		rChXPerArm: Array<DoubleArray>,
		rtUaY0PerArm: Array<DoubleArray>,
		rtUaY1PerArm: Array<DoubleArray>,
		rtUaY2PerArm: Array<DoubleArray>,
		swPerArm: DoubleArray,
		s1PhiPerArm: DoubleArray,
		pSh0A: DoubleArray,
		rChYA: DoubleArray,
		rChXA: DoubleArray,
		rtUaY0A: DoubleArray,
		rtUaY1A: DoubleArray,
		rtUaY2A: DoubleArray,
		armOfObs: IntArray,
		grid36: DoubleArray,
		lUaN: Double,
		lLaN: Double,
		dShN: Double,
		wShN: Double,
		hY: Double,
		hZ: Double,
		sigWShCm: Double,
		flipExpectedZ: Boolean,
		useOpticalZero: Boolean,
		useUnprojCtrl: Boolean = false,
	): WristCand {
		val nG = group.size
		val pwPerArm = Array(nG) { DoubleArray(group[it].m * 3) }
		val phiPerArm = DoubleArray(nG)
		val pwA = DoubleArray(totalM * 3)
		val muDMax = if (useUnprojCtrl) 0.62 else 0.50
		var mObs = 0

		for (aIdx in 0 until nG) {
			val ad = group[aIdx]
			val ma = ad.m
			val pw = pwPerArm[aIdx]
			val rh = ad.rHand
			val nr = ad.needReset
			for (m in 0 until ma) {
				val po = m * 3
				if (useOpticalZero || useUnprojCtrl || rh == null || nr == null) {
					pw[po + 0] = ad.pHand[po + 0]
					pw[po + 1] = ad.pHand[po + 1]
					pw[po + 2] = ad.pHand[po + 2]
				} else {
					val useNegZ = if (flipExpectedZ) !nr[m] else nr[m]
					val oz = if (useNegZ) -hZ else +hZ
					val ro = m * 9
					pw[po + 0] = ad.pHand[po + 0] + rh[ro + 1] * hY + rh[ro + 2] * oz
					pw[po + 1] = ad.pHand[po + 1] + rh[ro + 4] * hY + rh[ro + 5] * oz
					pw[po + 2] = ad.pHand[po + 2] + rh[ro + 7] * hY + rh[ro + 8] * oz
				}
			}
			phiPerArm[aIdx] = refineArmPhiForWrist(
				ma, pw, pSh0PerArm[aIdx], rChYPerArm[aIdx],
				rtUaY0PerArm[aIdx], rtUaY1PerArm[aIdx], rtUaY2PerArm[aIdx],
				ad.w, swPerArm[aIdx], s1PhiPerArm[aIdx], dShN, lUaN, muDMax, grid36,
			)
			System.arraycopy(pw, 0, pwA, mObs * 3, ma * 3)
			mObs += ma
		}
		return runWristIrlsGn(
			nG, totalM, pSh0A, rChYA, rChXA, rtUaY0A, rtUaY1A, rtUaY2A, armOfObs,
			pwA, pwPerArm, phiPerArm, lUaN, lLaN, dShN, wShN, hY, hZ, useUnprojCtrl, sigWShCm,
		)
	}

	private fun tryRefineErgonomicGripCand(
		winner: WristCand,
		pickedFlipZ: Boolean,
		group: List<ArmCoresetData>,
		totalM: Int,
		pSh0PerArm: Array<DoubleArray>,
		rChYPerArm: Array<DoubleArray>,
		rtUaY0PerArm: Array<DoubleArray>,
		rtUaY1PerArm: Array<DoubleArray>,
		rtUaY2PerArm: Array<DoubleArray>,
		swPerArm: DoubleArray,
		s1PhiPerArm: DoubleArray,
		pSh0A: DoubleArray,
		rChYA: DoubleArray,
		rChXA: DoubleArray,
		rtUaY0A: DoubleArray,
		rtUaY1A: DoubleArray,
		rtUaY2A: DoubleArray,
		armOfObs: IntArray,
		grid36: DoubleArray,
		lUaN: Double,
		lLaN: Double,
		dShN: Double,
		wShN: Double,
		hY: Double,
		hZ: Double,
		sigWShCm: Double,
	): WristCand {
		val dHand = hypot(hY, hZ)
		if (dHand <= 1e-4) return winner
		val nG = group.size
		var sumU0 = 0.0
		var sumU1 = 0.0
		var sumU2 = 0.0
		val wLuaInit = winner.lua
		for (aIdx in 0 until nG) {
			val ad = group[aIdx]
			val rh = ad.rHand ?: continue
			val nr = ad.needReset ?: continue
			val ma = ad.m
			val phiU = winner.phiPerArm[aIdx]
			val cp = cos(phiU)
			val sp = sin(phiU)
			val pSh0 = pSh0PerArm[aIdx]
			val rChY = rChYPerArm[aIdx]
			val rtUaY0 = rtUaY0PerArm[aIdx]
			val rtUaY1 = rtUaY1PerArm[aIdx]
			val rtUaY2 = rtUaY2PerArm[aIdx]
			for (m in 0 until ma) {
				val u0 = rtUaY0[m]
				val u1 = rtUaY1[m]
				val u2 = rtUaY2[m]
				val ry0 = cp * u0 + sp * u2
				val ry1 = u1
				val ry2 = -sp * u0 + cp * u2
				val po = m * 3
				val vx = (pSh0[po + 0] - dShN * rChY[po + 0] - wLuaInit * ry0) - ad.pHand[po + 0]
				val vy = (pSh0[po + 1] - dShN * rChY[po + 1] - wLuaInit * ry1) - ad.pHand[po + 1]
				val vz = (pSh0[po + 2] - dShN * rChY[po + 2] - wLuaInit * ry2) - ad.pHand[po + 2]
				val vn = sqrt(vx * vx + vy * vy + vz * vz).coerceAtLeast(1e-6)
				val ux = vx / vn
				val uy = vy / vn
				val uz = vz / vn
				val ro = m * 9
				val lx = rh[ro + 0] * ux + rh[ro + 3] * uy + rh[ro + 6] * uz
				val ly = rh[ro + 1] * ux + rh[ro + 4] * uy + rh[ro + 7] * uz
				val lz = rh[ro + 2] * ux + rh[ro + 5] * uy + rh[ro + 8] * uz
				val useNegZ = if (pickedFlipZ) !nr[m] else nr[m]
				val sgnZ = if (useNegZ) 1.0 else -1.0
				val wm = ad.w[m]
				sumU0 += (-ad.sign * lx) * wm
				sumU1 += ly * wm
				sumU2 += (sgnZ * lz) * wm
			}
		}
		val uNorm = sqrt(sumU0 * sumU0 + sumU1 * sumU1 + sumU2 * sumU2)
		if (uNorm <= 1e-6) return winner
		val cx = sumU0 / uNorm
		val cy = sumU1 / uNorm
		val cz = sumU2 / uNorm
		val cosAng = (cy * (hY / dHand) + cz * (-hZ / dHand)).coerceIn(-1.0, 1.0)
		val angDeg = acos(cosAng) * IkDefaults.RAD_TO_DEG
		if (angDeg !in 5.0..40.0 || cz >= -0.35) return winner

		val pwAdpt = Array(nG) { DoubleArray(group[it].m * 3) }
		val phiAdpt = DoubleArray(nG)
		val pwAdptA = DoubleArray(totalM * 3)
		var mObs = 0
		for (aIdx in 0 until nG) {
			val ad = group[aIdx]
			val rh = ad.rHand ?: return winner
			val nr = ad.needReset ?: return winner
			val ma = ad.m
			val pw = pwAdpt[aIdx]
			val ox = -ad.sign * cx * dHand
			val oy = cy * dHand
			for (m in 0 until ma) {
				val useNegZ = if (pickedFlipZ) !nr[m] else nr[m]
				val oz = if (useNegZ) cz * dHand else -cz * dHand
				val po = m * 3
				val ro = m * 9
				pw[po + 0] = ad.pHand[po + 0] + rh[ro + 0] * ox + rh[ro + 1] * oy + rh[ro + 2] * oz
				pw[po + 1] = ad.pHand[po + 1] + rh[ro + 3] * ox + rh[ro + 4] * oy + rh[ro + 5] * oz
				pw[po + 2] = ad.pHand[po + 2] + rh[ro + 6] * ox + rh[ro + 7] * oy + rh[ro + 8] * oz
			}
			phiAdpt[aIdx] = refineArmPhiForWrist(
				ma, pw, pSh0PerArm[aIdx], rChYPerArm[aIdx],
				rtUaY0PerArm[aIdx], rtUaY1PerArm[aIdx], rtUaY2PerArm[aIdx],
				ad.w, swPerArm[aIdx], s1PhiPerArm[aIdx], dShN, lUaN, 0.50, grid36,
			)
			System.arraycopy(pw, 0, pwAdptA, mObs * 3, ma * 3)
			mObs += ma
		}
		val candAdpt = runWristIrlsGn(
			nG, totalM, pSh0A, rChYA, rChXA, rtUaY0A, rtUaY1A, rtUaY2A, armOfObs,
			pwAdptA, pwAdpt, phiAdpt, lUaN, lLaN, dShN, wShN, hY, hZ, useUnprojCtrl = false, sigWShCm = sigWShCm,
		)
		val adptRatio = candAdpt.lla / candAdpt.lua.coerceAtLeast(1e-6)
		val adptCondOk = if (isWristCandValid(winner)) isWristCandValid(candAdpt) else isWristCandGeomValid(candAdpt)
		if (adptCondOk &&
			adptRatio in 0.62..1.25 &&
			candAdpt.rmsInCm < winner.rmsInCm - 1e-4 &&
			areAllPwFinite(candAdpt.pwPerArm)
		) {
			return candAdpt
		}
		return winner
	}

	/**
	 * 3-candidate wrist selector (`CTRL_EXPECTED`, `CTRL_FLIPPED`, `OPTICAL_ZERO`) executed on the
	 * compact arm coreset (`<= 160` balls/side) when optional hand rotations are supplied.
	 * Evaluates each arm independently, projects `ad.pHand` in place onto wrist center
	 * (`ad.usesWristPos = true`) only when projection succeeds cleanly, and refreshes
	 * `s1Init.phiInit` / `s1Init.dyInit` for that upper-arm slot.
	 */
	private fun resolveArmWristTargets(
		coresets: ChainCoresets,
		s1Init: S1InitResult,
		config: SolveConfig,
	) {
		for (ad in coresets.arms) ad.usesWristPos = false
		if (coresets.arms.isEmpty()) return

		val bonesN = config.initialBoneLengthsM
		val lHeadN = finiteBone(bonesN, BONE_HEAD, 0.10)
		val lNeckN = finiteBone(bonesN, BONE_NECK, 0.10)
		val wShN = finiteBone(bonesN, BONE_SHOULDERS_WIDTH, 0.35)
		val dShN = finiteBone(bonesN, BONE_SHOULDERS_DISTANCE, 0.08)
		val lUaN = finiteBone(bonesN, BONE_UPPER_ARM, 0.26).coerceIn(0.16, 0.44)
		val lLaN = finiteBone(bonesN, BONE_LOWER_ARM, 0.26).coerceIn(0.16, 0.44)
		val hY = config.handOffsetY
		val hZ = config.handOffsetZ
		if (abs(hZ) <= 1e-6 && abs(hY) <= 1e-6) {
			for (ad in coresets.arms) ad.usesWristPos = true
			return
		}
		val psiBody0 = s1Init.psiBody0
		val phiCh = s1Init.phiInit[SLOT_CHEST]

		val ryChL = DoubleArray(9)
		val ryChR = DoubleArray(9)
		val rTmp1 = DoubleArray(9)
		val rChA = DoubleArray(9)
		val v3 = DoubleArray(3)
		IkMath.rotYMat3(phiCh, ryChL, 0)
		IkMath.rotYMat3(psiBody0 - phiCh, ryChR, 0)
		val grid36 = DoubleArray(36) { -PI + 2.0 * PI * it / 36.0 }
		val ryUaL = DoubleArray(9)
		val ryUaR = DoubleArray(9)
		val rUaBase = DoubleArray(9)
		val sigWShCm = if (isCustomCalibratedShouldersWidth(config.priorStatus, wShN)) 0.25 else 7.0

		// Bilateral joint fit whenever >= 2 arms have usable hand rotations; independent per-arm fit otherwise
		val rotArms = coresets.arms.filter { it.m >= 6 && it.handRotUsable && it.rHand != null && it.needReset != null }
		val armGroups = ArrayList<List<ArmCoresetData>>(coresets.arms.size)
		if (rotArms.size >= 2) {
			armGroups.add(rotArms)
			for (ad in coresets.arms) {
				if (ad.m >= 6 && ad !in rotArms) armGroups.add(listOf(ad))
			}
		} else {
			for (ad in coresets.arms) {
				if (ad.m >= 6) armGroups.add(listOf(ad))
			}
		}

		for (group in armGroups) {
			val nG = group.size
			val totalM = group.sumOf { it.m }
			if (totalM < 6) continue
			val hasRot = group.all { it.handRotUsable && it.rHand != null && it.needReset != null }

			// Precompute shoulder base pSh0, chest Y axis, and signed half-width chest X axis per arm in group
			val pSh0PerArm = Array(nG) { DoubleArray(group[it].m * 3) }
			val rChYPerArm = Array(nG) { DoubleArray(group[it].m * 3) }
			val rChXPerArm = Array(nG) { DoubleArray(group[it].m * 3) }
			val rtUaY0PerArm = Array(nG) { aIdx -> DoubleArray(group[aIdx].m) { group[aIdx].rtUa[it * 9 + 1] } }
			val rtUaY1PerArm = Array(nG) { aIdx -> DoubleArray(group[aIdx].m) { group[aIdx].rtUa[it * 9 + 4] } }
			val rtUaY2PerArm = Array(nG) { aIdx -> DoubleArray(group[aIdx].m) { group[aIdx].rtUa[it * 9 + 7] } }
			val swPerArm = DoubleArray(nG) { group[it].w.sum() + 1e-9 }
			val s1PhiPerArm = DoubleArray(nG) { s1Init.phiInit[group[it].slot] }
			val pSh0A = DoubleArray(totalM * 3)
			val rChYA = DoubleArray(totalM * 3)
			val rChXA = DoubleArray(totalM * 3)
			val rtUaY0A = DoubleArray(totalM)
			val rtUaY1A = DoubleArray(totalM)
			val rtUaY2A = DoubleArray(totalM)
			val armOfObs = IntArray(totalM)
			var mObsAll = 0
			for (aIdx in 0 until nG) {
				val ad = group[aIdx]
				val pSh0 = pSh0PerArm[aIdx]
				val rChY = rChYPerArm[aIdx]
				val rChX = rChXPerArm[aIdx]
				val rtUaY0 = rtUaY0PerArm[aIdx]
				val rtUaY1 = rtUaY1PerArm[aIdx]
				val rtUaY2 = rtUaY2PerArm[aIdx]
				for (m in 0 until ad.m) {
					IkMath.mat3Mul(ryChL, 0, ad.rtCh, m * 9, rTmp1, 0)
					IkMath.mat3Mul(rTmp1, 0, ryChR, 0, rChA, 0)
					IkMath.mat3MulVec(ad.rHmd, m * 9, 0.0, -lNeckN, lHeadN, v3, 0)
					val pnx = ad.pHmd[m * 3 + 0] + v3[0]
					val pny = ad.pHmd[m * 3 + 1] + v3[1]
					val pnz = ad.pHmd[m * 3 + 2] + v3[2]
					val hw = 0.5 * ad.sign * wShN
					pSh0[m * 3 + 0] = pnx + hw * rChA[0]
					pSh0[m * 3 + 1] = pny + hw * rChA[3]
					pSh0[m * 3 + 2] = pnz + hw * rChA[6]
					rChY[m * 3 + 0] = rChA[1]
					rChY[m * 3 + 1] = rChA[4]
					rChY[m * 3 + 2] = rChA[7]
					rChX[m * 3 + 0] = 0.5 * ad.sign * rChA[0]
					rChX[m * 3 + 1] = 0.5 * ad.sign * rChA[3]
					rChX[m * 3 + 2] = 0.5 * ad.sign * rChA[6]
					val dst = mObsAll * 3
					pSh0A[dst + 0] = pSh0[m * 3 + 0]
					pSh0A[dst + 1] = pSh0[m * 3 + 1]
					pSh0A[dst + 2] = pSh0[m * 3 + 2]
					rChYA[dst + 0] = rChY[m * 3 + 0]
					rChYA[dst + 1] = rChY[m * 3 + 1]
					rChYA[dst + 2] = rChY[m * 3 + 2]
					rChXA[dst + 0] = rChX[m * 3 + 0]
					rChXA[dst + 1] = rChX[m * 3 + 1]
					rChXA[dst + 2] = rChX[m * 3 + 2]
					rtUaY0A[mObsAll] = rtUaY0[m]
					rtUaY1A[mObsAll] = rtUaY1[m]
					rtUaY2A[mObsAll] = rtUaY2[m]
					armOfObs[mObsAll] = aIdx
					mObsAll++
				}
			}

			var winner: WristCand
			var pickedCtrlWithRot = false
			var pickedFlipZ = false
			if (!hasRot) {
				val candOptical = evalWristCandidate(
					group, totalM, pSh0PerArm, rChYPerArm, rChXPerArm, rtUaY0PerArm, rtUaY1PerArm, rtUaY2PerArm,
					swPerArm, s1PhiPerArm, pSh0A, rChYA, rChXA, rtUaY0A, rtUaY1A, rtUaY2A, armOfObs, grid36,
					lUaN, lLaN, dShN, wShN, hY, hZ, sigWShCm, flipExpectedZ = false, useOpticalZero = true,
				)
				val candCtrl = evalWristCandidate(
					group, totalM, pSh0PerArm, rChYPerArm, rChXPerArm, rtUaY0PerArm, rtUaY1PerArm, rtUaY2PerArm,
					swPerArm, s1PhiPerArm, pSh0A, rChYA, rChXA, rtUaY0A, rtUaY1A, rtUaY2A, armOfObs, grid36,
					lUaN, lLaN, dShN, wShN, hY, hZ, sigWShCm, flipExpectedZ = false, useOpticalZero = false, useUnprojCtrl = true,
				)
				val optRatio = candOptical.lla / candOptical.lua.coerceAtLeast(1e-6)
				val ctrlRatio = candCtrl.lla / candCtrl.lua.coerceAtLeast(1e-6)
				val pickOptical = isWristCandGeomValid(candOptical) &&
					optRatio in 0.55..1.25 &&
					(
						!isWristCandGeomValid(candCtrl) ||
							(ctrlRatio !in 0.65..1.25 && candOptical.rmsInCm <= candCtrl.rmsInCm + 0.3) ||
							candOptical.rmsInCm + 0.25 < candCtrl.rmsInCm
						)
				if (!pickOptical) continue
				winner = candOptical
			} else {
				val candExpected = evalWristCandidate(
					group, totalM, pSh0PerArm, rChYPerArm, rChXPerArm, rtUaY0PerArm, rtUaY1PerArm, rtUaY2PerArm,
					swPerArm, s1PhiPerArm, pSh0A, rChYA, rChXA, rtUaY0A, rtUaY1A, rtUaY2A, armOfObs, grid36,
					lUaN, lLaN, dShN, wShN, hY, hZ, sigWShCm, flipExpectedZ = false, useOpticalZero = false,
				)
				val candFlipped = evalWristCandidate(
					group, totalM, pSh0PerArm, rChYPerArm, rChXPerArm, rtUaY0PerArm, rtUaY1PerArm, rtUaY2PerArm,
					swPerArm, s1PhiPerArm, pSh0A, rChYA, rChXA, rtUaY0A, rtUaY1A, rtUaY2A, armOfObs, grid36,
					lUaN, lLaN, dShN, wShN, hY, hZ, sigWShCm, flipExpectedZ = true, useOpticalZero = false,
				)
				val expRatio = candExpected.lla / candExpected.lua.coerceAtLeast(1e-6)
				val flipRatio = candFlipped.lla / candFlipped.lua.coerceAtLeast(1e-6)
				val pickFlipped = isWristCandGeomValid(candFlipped) &&
					flipRatio in 0.65..1.25 &&
					(
						!isWristCandGeomValid(candExpected) ||
							(expRatio !in 0.60..1.25 && candFlipped.rmsInCm <= candExpected.rmsInCm + 0.3) ||
							(candFlipped.rmsInCm + 0.25 < candExpected.rmsInCm)
						)
				val bestCtrl = if (pickFlipped) candFlipped else candExpected
				val candOptical = evalWristCandidate(
					group, totalM, pSh0PerArm, rChYPerArm, rChXPerArm, rtUaY0PerArm, rtUaY1PerArm, rtUaY2PerArm,
					swPerArm, s1PhiPerArm, pSh0A, rChYA, rChXA, rtUaY0A, rtUaY1A, rtUaY2A, armOfObs, grid36,
					lUaN, lLaN, dShN, wShN, hY, hZ, sigWShCm, flipExpectedZ = false, useOpticalZero = true,
				)
				val ctrlRatio = bestCtrl.lla / bestCtrl.lua.coerceAtLeast(1e-6)
				val optRatio = candOptical.lla / candOptical.lua.coerceAtLeast(1e-6)
				winner = if (!isWristCandGeomValid(bestCtrl)) {
					if (isWristCandValid(candOptical) || candOptical.rmsInCm + 0.5 < bestCtrl.rmsInCm) candOptical else bestCtrl
				} else {
					val pickOptical = isWristCandValid(candOptical) &&
						optRatio in 0.55..1.25 &&
						(
							(ctrlRatio !in 0.68..1.18 && candOptical.rmsInCm <= bestCtrl.rmsInCm + 0.3) ||
								candOptical.rmsInCm + 0.8 < bestCtrl.rmsInCm ||
								(bestCtrl.rmsInCm > 1.0 && candOptical.rmsInCm < 0.6 * bestCtrl.rmsInCm)
							)
					if (pickOptical) candOptical else bestCtrl
				}
				if (winner === bestCtrl) {
					pickedCtrlWithRot = true
					pickedFlipZ = pickFlipped
				}
			}

			if (!isWristCandGeomValid(winner)) continue
			if (!areAllPwFinite(winner.pwPerArm)) continue

			if (pickedCtrlWithRot) {
				winner = tryRefineErgonomicGripCand(
					winner, pickedFlipZ, group, totalM,
					pSh0PerArm, rChYPerArm, rtUaY0PerArm, rtUaY1PerArm, rtUaY2PerArm,
					swPerArm, s1PhiPerArm, pSh0A, rChYA, rChXA, rtUaY0A, rtUaY1A, rtUaY2A,
					armOfObs, grid36, lUaN, lLaN, dShN, wShN, hY, hZ, sigWShCm,
				)
			}

			// Commit winning wrist positions in place for this arm group and refresh S1 upper-arm phi / dy
			for (aIdx in 0 until nG) {
				val ad = group[aIdx]
				val ma = ad.m
				val pSh0 = pSh0PerArm[aIdx]
				val rChY = rChYPerArm[aIdx]
				val rtUaY0A = rtUaY0PerArm[aIdx]
				val rtUaY1A = rtUaY1PerArm[aIdx]
				val rtUaY2A = rtUaY2PerArm[aIdx]
				System.arraycopy(winner.pwPerArm[aIdx], 0, ad.pHand, 0, ma * 3)
				ad.usesWristPos = true
				val phiUa = winner.phiPerArm[aIdx]
				s1Init.phiInit[ad.slot] = phiUa

				val cpU = cos(phiUa)
				val spU = sin(phiUa)
				val vFaHat = DoubleArray(ma * 3)
				val wBend = DoubleArray(ma)
				var sumBend = 0.0
				for (m in 0 until ma) {
					val u0 = rtUaY0A[m]
					val u1 = rtUaY1A[m]
					val u2 = rtUaY2A[m]
					val uwx = cpU * u0 + spU * u2
					val uwy = u1
					val uwz = -spU * u0 + cpU * u2
					val sx = pSh0[m * 3 + 0] - dShN * rChY[m * 3 + 0]
					val sy = pSh0[m * 3 + 1] - dShN * rChY[m * 3 + 1]
					val sz = pSh0[m * 3 + 2] - dShN * rChY[m * 3 + 2]
					val fx = ad.pHand[m * 3 + 0] - (sx - uwx * winner.lua)
					val fy = ad.pHand[m * 3 + 1] - (sy - uwy * winner.lua)
					val fz = ad.pHand[m * 3 + 2] - (sz - uwz * winner.lua)
					val fn = sqrt(fx * fx + fy * fy + fz * fz) + 1e-9
					val fhx = fx / fn
					val fhy = fy / fn
					val fhz = fz / fn
					vFaHat[m * 3 + 0] = fhx
					vFaHat[m * 3 + 1] = fhy
					vFaHat[m * 3 + 2] = fhz
					val cosEl = ((-uwx) * fhx + (-uwy) * fhy + (-uwz) * fhz).coerceIn(-1.0, 1.0)
					val wb = (1.0 - cosEl * cosEl) * ad.w[m]
					wBend[m] = wb
					sumBend += wb
				}
				if (sumBend > 0.2) {
					IkMath.rotYMat3(phiUa, ryUaL, 0)
					var bestDy = s1Init.dyInit[ad.slot]
					var bestC = Double.POSITIVE_INFINITY
					for (g in 0 until 36) {
						val dy = grid36[g]
						IkMath.rotYMat3(psiBody0 + dy - phiUa, ryUaR, 0)
						val rx0 = ryUaR[0]
						val rx1 = ryUaR[3]
						val rx2 = ryUaR[6]
						val nz0 = -ryUaR[2]
						val nz1 = -ryUaR[5]
						val nz2 = -ryUaR[8]
						var cVal = 0.0
						for (m in 0 until ma) {
							IkMath.mat3Mul(ryUaL, 0, ad.rtUa, m * 9, rUaBase, 0)
							IkMath.mat3MulVec(rUaBase, 0, rx0, rx1, rx2, v3, 0)
							val fhx = vFaHat[m * 3 + 0]
							val fhy = vFaHat[m * 3 + 1]
							val fhz = vFaHat[m * 3 + 2]
							val orth = v3[0] * fhx + v3[1] * fhy + v3[2] * fhz
							IkMath.mat3MulVec(rUaBase, 0, nz0, nz1, nz2, v3, 0)
							val backPen = max(0.0, -(v3[0] * fhx + v3[1] * fhy + v3[2] * fhz))
							cVal += wBend[m] * (orth * orth + 1.5 * backPen * backPen)
						}
						if (cVal < bestC) {
							bestC = cVal
							bestDy = dy
						}
					}
					s1Init.dyInit[ad.slot] = bestDy
				}
			}
		}
	}

	// -----------------------------------------------------------------------
	// Stage 3 & 4: Unified Lie-Group MAP Bundle Adjustment + Sandwich Laplace
	// -----------------------------------------------------------------------

	private fun buildSplineBasis(tEval: DoubleArray, knotT: DoubleArray, fixedKnotIdx: Int): DoubleArray {
		val m = tEval.size
		val nK = knotT.size
		val nFree = max(0, nK - 1)
		if (nFree == 0 || m == 0) return DoubleArray(0)
		val out = DoubleArray(m * nFree)
		val freeCols = IntArray(nFree)
		var fp = 0
		for (j in 0 until nK) if (j != fixedKnotIdx) freeCols[fp++] = j
		val fullRow = DoubleArray(nK)
		for (i in 0 until m) {
			val tv = tEval[i]
			fullRow.fill(0.0)
			if (tv <= knotT[0]) {
				fullRow[0] = 1.0
			} else if (tv >= knotT[nK - 1]) {
				fullRow[nK - 1] = 1.0
			} else {
				for (k in 0 until nK - 1) {
					val t0 = knotT[k]
					val t1 = knotT[k + 1]
					val inSeg = if (k == nK - 2) (tv >= t0 && tv <= t1) else (tv >= t0 && tv < t1)
					if (inSeg) {
						val w = (tv - t0) / max(t1 - t0, 1e-9)
						fullRow[k] += 1.0 - w
						fullRow[k + 1] += w
						break
					}
				}
			}
			val base = i * nFree
			for (c in 0 until nFree) out[base + c] = fullRow[freeCols[c]]
		}
		return out
	}

	private class StateLayout(
		val activeSlots: IntArray,
		val slotPos: IntArray, // MAX_BODY_SLOTS -> 0..K-1 or -1
		val svfEdges: List<Pair<Int, Int>>,
		val hasWaist: Boolean,
		val nKnots: Int,
		val knotT: DoubleArray,
		val fixedKnotIdx: Int,
		val enableDrift: Boolean,
		val solveBones: Boolean,
		val driftSlotIndex: IntArray, // length K: index 0..nDriftSlots-1 or -1 if optical (!isImu)
		val nDriftSlots: Int,
	) {
		val k: Int = activeSlots.size
		val bonesStart: Int = 0
		val bonesEnd: Int = if (solveBones) 13 else 0
		val idxFloor: Int = bonesEnd
		val idxPsi0: Int = idxFloor + 1
		val idxW6t: Int = idxPsi0 + 1
		val phiStart: Int = idxW6t + 1
		val dyStart: Int = phiStart + k
		val dxzStart: Int = dyStart + k
		val uEdgesStart: Int = dxzStart + 2 * k
		val nUVecs: Int = svfEdges.sumOf { if (it.first == SLOT_HMD) 1 else 2 }
		val driftStart: Int = uEdgesStart + 3 * nUVecs
		val nFreeKnots: Int = if (enableDrift && nKnots > 1) nKnots - 1 else 0
		val nParams: Int = driftStart + nDriftSlots * nFreeKnots

		// Exact chain dependency bitmask per parameter for bit-exact block-sparse Jacobian evaluation
		val paramMask: IntArray = IntArray(nParams)
		val svfEdgeIsArm: BooleanArray = BooleanArray(svfEdges.size)
		val armSvfSlotMask: Int
		val hasHmdArmSvfEdge: Boolean
		val isArmParam: BooleanArray = BooleanArray(nParams)
		val bodyIdx: IntArray
		val armIdx: IntArray
		val pB: Int
		val pA: Int
		val paramToSubIdx: IntArray = IntArray(nParams)

		init {
			if (solveBones) {
				paramMask[0] = BIT_ALL // L_head
				paramMask[1] = BIT_ALL // L_neck
				paramMask[2] = BIT_R236 or BIT_PRIOR // L_sp
				paramMask[3] = BIT_R236 or BIT_PRIOR // d_spl
				paramMask[4] = BIT_R236 or BIT_PRIOR // L_hip
				paramMask[5] = BIT_R236 or BIT_R5 or BIT_PRIOR // w_hip (enters R5 hip-width!)
				paramMask[6] = BIT_R236 or BIT_PRIOR // L_th
				paramMask[7] = BIT_R236 or BIT_PRIOR // L_ti
				paramMask[8] = BIT_R236 or BIT_PRIOR // h_ank
				paramMask[9] = BIT_R4 or BIT_PRIOR // w_sh
				paramMask[10] = BIT_R4 or BIT_PRIOR // d_sh
				paramMask[11] = BIT_R4 or BIT_PRIOR // L_ua
				paramMask[12] = BIT_R4 or BIT_PRIOR // L_la
			}
			paramMask[idxFloor] = BIT_R236 or BIT_PRIOR
			paramMask[idxPsi0] = BIT_R236 or BIT_R4 or BIT_R5 or BIT_PRIOR
			paramMask[idxW6t] = (if (!hasWaist) BIT_R236 else 0) or BIT_PRIOR
			for (i in 0 until k) {
				val slot = activeSlots[i]
				val sm = when (slot) {
					SLOT_CHEST -> BIT_R236 or BIT_R4 or BIT_R5 or BIT_PRIOR
					SLOT_L_UA, SLOT_R_UA -> BIT_R4 or BIT_R5 or BIT_PRIOR
					else -> BIT_R236 or BIT_R5 or BIT_PRIOR
				}
				paramMask[phiStart + i] = sm
				paramMask[dyStart + i] = sm
				paramMask[dxzStart + 2 * i] = sm
				paramMask[dxzStart + 2 * i + 1] = sm
				val dsi = driftSlotIndex[i]
				if (dsi >= 0 && nFreeKnots > 0) {
					for (c in 0 until nFreeKnots) {
						paramMask[driftStart + dsi * nFreeKnots + c] = sm
					}
				}
			}
			for (j in uEdgesStart until driftStart) {
				paramMask[j] = BIT_R5 or BIT_PRIOR
			}

			var armMaskTmp = 0
			var hmdArmTmp = false
			for (e in svfEdges.indices) {
				val (pK, cK) = svfEdges[e]
				val isArm = cK == SLOT_L_UA || cK == SLOT_R_UA
				svfEdgeIsArm[e] = isArm
				if (isArm) {
					if (pK == SLOT_HMD) {
						hmdArmTmp = true
					} else if (pK >= 0) {
						armMaskTmp = armMaskTmp or (1 shl pK)
					}
					if (cK >= 0) armMaskTmp = armMaskTmp or (1 shl cK)
				}
			}
			armSvfSlotMask = armMaskTmp
			hasHmdArmSvfEdge = hmdArmTmp

			if (solveBones) {
				isArmParam[9] = true // w_sh
				isArmParam[10] = true // d_sh
				isArmParam[11] = true // L_ua
				isArmParam[12] = true // L_la
			}
			for (i in 0 until k) {
				val slot = activeSlots[i]
				if (slot == SLOT_L_UA || slot == SLOT_R_UA) {
					isArmParam[phiStart + i] = true
					isArmParam[dyStart + i] = true
					isArmParam[dxzStart + 2 * i] = true
					isArmParam[dxzStart + 2 * i + 1] = true
					val dsi = driftSlotIndex[i]
					if (dsi >= 0 && nFreeKnots > 0) {
						for (c in 0 until nFreeKnots) {
							isArmParam[driftStart + dsi * nFreeKnots + c] = true
						}
					}
				}
			}
			var uArmPtr = uEdgesStart
			for (e in svfEdges.indices) {
				val nU = if (svfEdges[e].first == SLOT_HMD) 3 else 6
				if (svfEdgeIsArm[e]) {
					for (c in 0 until nU) isArmParam[uArmPtr + c] = true
				}
				uArmPtr += nU
			}
			var cntB = 0
			var cntA = 0
			for (j in 0 until nParams) {
				if (isArmParam[j]) cntA++ else cntB++
			}
			pB = cntB
			pA = cntA
			bodyIdx = IntArray(pB)
			armIdx = IntArray(pA)
			var bi = 0
			var ai = 0
			for (j in 0 until nParams) {
				if (isArmParam[j]) {
					paramToSubIdx[j] = ai
					armIdx[ai++] = j
				} else {
					paramToSubIdx[j] = bi
					bodyIdx[bi++] = j
				}
			}
		}
	}

	private class ResidualLayout(
		val r1Start: Int,
		val r1Len: Int,
		val r236Start: Int,
		val r236Len: Int,
		val r4Start: Int,
		val r4Len: Int,
		val r5Start: Int,
		val r5Len: Int,
		val nData: Int,
		val nPrior: Int,
		val clusterIds: IntArray, // length nData
		val nClusters: Int,
		val clusterFamilyId: IntArray, // length nClusters
		val clusterIsArm: BooleanArray, // length nClusters
		val clusterLocalId: IntArray, // length nClusters
		val bodyClusterFamilyId: IntArray, // length nClustB
		val armClusterFamilyId: IntArray, // length nClustA
		val nClustB: Int,
		val nClustA: Int,
		val nFamilies: Int,
	) {
		val nTotal: Int = nData + nPrior
	}

	private class MapSolveOutput(
		val bones13: DoubleArray,
		val bonesSigma13: DoubleArray,
		val bonesGamma13: DoubleArray,
		val eyeHeightM: Double,
		val eyeHeightSigmaM: Double,
		val eyeHeightGamma: Double,
		val yFloorM: Double,
		val rawFloorOffsetM: Double,
		val yFloorSigmaM: Double,
		val yFloorRawSigmaM: Double,
		val zFloor: Double,
		val floorBranch: String,
		val w6t: Double,
		val psiBody0: Double,
		val phiWorld: DoubleArray, // MAX_BODY_SLOTS
		val stanceDy: DoubleArray, // MAX_BODY_SLOTS
		val slouchXZ: DoubleArray, // MAX_BODY_SLOTS * 2
		val endDrift: DoubleArray, // MAX_BODY_SLOTS
		val mountSigmaDeg: DoubleArray, // MAX_BODY_SLOTS
		val mountGamma: DoubleArray, // MAX_BODY_SLOTS
		val strapWarmStart: Map<String, DoubleArray>?,
		val strapGamma: DoubleArray,
		val footSlideOldCm: Double,
		val footSlideNewCm: Double,
		val armRmsCm: Double,
		val armBentElbowOk: Boolean,
		val chi2PerDof: Double,
		val lmIterations: Int,
	)

	private class IrlsResult(
		val x: DoubleArray,
		val costMap: Double,
		val wIrls: DoubleArray,
	)

	private class Stage3Result(
		val xOpt: DoubleArray,
		val wIrlsOpt: DoubleArray,
		val floorBranch: String,
		val rawFloorOffsetM: Double,
		val footSlideOldCm: Double,
	)

	private class LaplaceState(
		val pDim: Int,
		val pB: Int,
		val pA: Int,
		val bodyIdx: IntArray,
		val armIdx: IntArray,
		val hDataBB: DoubleArray,
		val hDataDispBB: DoubleArray,
		val hDataDispLlBB: DoubleArray,
		val hPriorBB: DoubleArray,
		val hDataAA: DoubleArray,
		val hDataDispAA: DoubleArray,
		val hPriorAA: DoubleArray,
		val hTotAB: DoubleArray,
		val hPriorAB: DoubleArray,
		val gClusterB: Array<DoubleArray>,
		val clusterScaleB: DoubleArray,
		val activeClusterIdxB: IntArray,
		val activeClustersB: Int,
		val gClusterA: Array<DoubleArray>,
		val clusterScaleA: DoubleArray,
		val activeClusterIdxA: IntArray,
		val activeClustersA: Int,
		val lPostBB: DoubleArray,
		val okLPostBB: Boolean,
		val lPostBBCond: DoubleArray,
		val okLPostBBCond: Boolean,
		val lPriorBB: DoubleArray,
		val okLPriorBB: Boolean,
		val lPriorBBCond: DoubleArray,
		val okLPriorBBCond: Boolean,
		val lPostAA: DoubleArray,
		val okLPostAA: Boolean,
		val lPriorAA: DoubleArray,
		val okLPriorAA: Boolean,
		val gEye: DoubleArray,
		val gEyeB: DoubleArray,
		val wEyeCond: Double,
		val vBWork: DoubleArray = DoubleArray(pB),
		val vAWork: DoubleArray = DoubleArray(pA),
		val zBWork: DoubleArray = DoubleArray(pB),
		val zAWork: DoubleArray = DoubleArray(pA),
	)

	private class FloorTieInState(
		val alphaFl: Double,
		val uDisp: DoubleArray,
		val vDisp: Double,
		val active: Boolean,
	)

	private class MapSolveContext(
		val activeSlots: IntArray,
		val slotIsImu: BooleanArray,
		val slotHasAccel: BooleanArray,
		val faultDetectedMask: Int,
		val stand: StandAnchorResult,
		val coresets: ChainCoresets,
		val s1Init: S1InitResult,
		val config: SolveConfig,
		val layout: StateLayout,
		val rLayout: ResidualLayout,
		val bonesFixedVec: DoubleArray?,
		val fixedBonesRef: DoubleArray?,
		val fixedHeightRef: Double,
		val useCalibratedFixedRatios: Boolean,
		val sigmaR2T: DoubleArray,
		val sigmaR3T: DoubleArray,
		val headEpGroups: ArrayList<IntArray>,
		val bL: DoubleArray,
		val sqrtLowerW: DoubleArray,
		val sqrtWSpL: DoubleArray,
		val sqrtWSpR: DoubleArray,
		val r3WeightCommon: DoubleArray,
		val r3FracL: DoubleArray,
		val bS: DoubleArray,
		val swS: DoubleArray,
		val hasLegL: Boolean,
		val hasLegR: Boolean,
		val hasFootL: Boolean,
		val hasFootR: Boolean,
		val nTorsoTwistPairs: Int,
		val hasChestSagRoll: Boolean,
		val nSpineCoplSlots: Int,
		val invCoplSig: Double,
		val twistNormInv: Double,
		val sagRollNormInv: Double,
		val coplNormInv: DoubleArray,
		val torsoDyCohPairs: Array<IntArray>,
		val legDyCohSlots: IntArray,
		val activeArms: List<ArmCoresetData>,
		val hasHipWidthR5: Boolean,
		val isLiveStandLock: Boolean,
		val yFloorHint: Double,
		val yRefKin: Double,
		val calibratedWShM: Double,
		val firstSpliceBreakMap: Double,
		val sigDyArr: DoubleArray,
		val sigDxArr: DoubleArray,
		val sigDzArr: DoubleArray,
		val freeCols: IntArray,
		val driftKnotDt: DoubleArray,
		val driftIsBreak: BooleanArray,
		val driftInvSigBias: Double,
		val driftInvQBi: Double,
		val driftInvSigJump: Double,
		val r8UsePseudoHuber: Boolean,
		val r8PseudoHuberD: Double,
		val epR2L: IntArray,
		val nEpR2L: Int,
		val epR2R: IntArray,
		val nEpR2R: Int,
		val uEdgePrior: DoubleArray,
		val lb: DoubleArray,
		val ub: DoubleArray,
	) {
		val k: Int = layout.k
		val slotPos: IntArray = layout.slotPos
		val solveBones: Boolean = layout.solveBones
		val pDim: Int = layout.nParams
		val nFreeK: Int = layout.nFreeKnots
		val nData: Int = rLayout.nData
		val nTot: Int = rLayout.nTotal
		val mH: Int = coresets.mHead
		val mL: Int = coresets.mLower
		val mS: Int = coresets.mSvf

		// Inferred-type chain helpers (zero guessed element types, initialized once per solve)
		val r2Fac = Array(2) { sideI ->
			val spSide = if (sideI == 0) coresets.lowerSpL else coresets.lowerSpR
			val qSide = if (sideI == 0) coresets.footQL else coresets.footQR
			val lam = DoubleArray(mL) { m -> (coresets.lowerW[m] * spSide[m]) / (sigmaR2T[m] * sigmaR2T[m]) }
			val kap = DoubleArray(max(0, mL - 1)) { m -> 1.0 / max(qSide[m], 1e-8) }
			TridiagVarPro.factor(lam, kap)
		}
		val bArms: Array<DoubleArray> = Array(activeArms.size) { DoubleArray(0) }
		val sqrtWArms: Array<DoubleArray> = Array(activeArms.size) { idx ->
			val ad = activeArms[idx]
			DoubleArray(ad.m) { m -> sqrt(ad.w[m]) }
		}
		val invSigArmDist: DoubleArray = DoubleArray(activeArms.size)
		val invSigArmOrth: DoubleArray = DoubleArray(activeArms.size)
		val invSigArmFwd: DoubleArray = DoubleArray(activeArms.size)

		// Frozen outer-loop weights updated strictly outside runBoxLm
		val r3RollScale: DoubleArray = DoubleArray(mL) { 1.0 }
		val swKn: Array<DoubleArray> = Array(2) { DoubleArray(mL) }
		val invSigR6z: Array<DoubleArray> = Array(2) { DoubleArray(mL) { 1.0 / 0.45 } }
		val invSigR6tw: Array<DoubleArray> = Array(2) { DoubleArray(mL) { 1.0 / 0.30 } }
		val swAnk: Array<DoubleArray> = Array(2) { DoubleArray(mL) }
		val wBendArms: Array<DoubleArray> = Array(activeArms.size) { idx -> DoubleArray(activeArms[idx].m) }

		// Reusable zero-allocation evaluation workspace for LM iterations
		val rRight: DoubleArray = DoubleArray(k * 9)
		val dRst: DoubleArray = DoubleArray(9)
		val ryTmp: DoubleArray = DoubleArray(9)
		val mTmp1: DoubleArray = DoubleArray(9)
		val mTmp2: DoubleArray = DoubleArray(9)
		val v3Tmp: DoubleArray = DoubleArray(3)
		val rHmdSpineTmp: DoubleArray = DoubleArray(9)
		val rSlSpineTmp: DoubleArray = DoubleArray(7 * 9)
		val spineOut4Tmp: DoubleArray = DoubleArray(4)
		val pNeckH: DoubleArray = DoubleArray(mH * 3)
		val rWL: Array<DoubleArray?> = Array(MAX_BODY_SLOTS) { sl ->
			if (slotPos[sl] >= 0 && sl != SLOT_L_UA && sl != SLOT_R_UA && coresets.rtLower[sl] != null) {
				DoubleArray(mL * 9)
			} else {
				null
			}
		}
		val rWaL: DoubleArray = DoubleArray(mL * 9)
		val pNeckL: DoubleArray = DoubleArray(mL * 3)
		val pHipL: DoubleArray = DoubleArray(mL * 3)
		val pxAnk: DoubleArray = DoubleArray(mL)
		val pzAnk: DoubleArray = DoubleArray(mL)
		val cxAnk: DoubleArray = DoubleArray(mL)
		val czAnk: DoubleArray = DoubleArray(mL)
		val yxAnk: DoubleArray = DoubleArray(mL)
		val yzAnk: DoubleArray = DoubleArray(mL)
		val pSoleYL: DoubleArray = DoubleArray(mL)
		val pSoleYR: DoubleArray = DoubleArray(mL)
		val rySvfCos: Array<DoubleArray> = Array(k) { DoubleArray(mS) }
		val rySvfSin: Array<DoubleArray> = Array(k) { DoubleArray(mS) }
		val aHmdNeckS: DoubleArray = DoubleArray(mS * 3)
		val dpsiLBuf: DoubleArray = DoubleArray(mL)
		val dpsiSBuf: DoubleArray = DoubleArray(mS)
		val maxArmM: Int = activeArms.maxOfOrNull { it.m } ?: 1
		val dpsiArmCh: DoubleArray = DoubleArray(maxArmM)
		val dpsiArmUa: DoubleArray = DoubleArray(maxArmM)
		val faDArmBuf: DoubleArray = DoubleArray(maxArmM)
		val fullDriftC: DoubleArray = DoubleArray(layout.nKnots)

		// Reusable LM & Stage-4 Laplace buffers (zero alloc inside LM loops)
		val r0: DoubleArray = DoubleArray(nTot)
		val rPert: DoubleArray = DoubleArray(nTot)
		val rTrial: DoubleArray = DoubleArray(nTot)
		val wLoss: DoubleArray = DoubleArray(nTot)
		val jColMajor: DoubleArray = DoubleArray(pDim * nTot)
		val hMat: DoubleArray = DoubleArray(pDim * pDim)
		val hDataDisp: DoubleArray = DoubleArray(pDim * pDim)
		val aMat: DoubleArray = DoubleArray(pDim * pDim)
		val lMat: DoubleArray = DoubleArray(pDim * pDim)
		val gVec: DoubleArray = DoubleArray(pDim)
		val rhsVec: DoubleArray = DoubleArray(pDim)
		val dxVec: DoubleArray = DoubleArray(pDim)
		val dScale: DoubleArray = DoubleArray(pDim)
		val xTrial: DoubleArray = DoubleArray(pDim)
		val sStep: DoubleArray = DoubleArray(pDim)
		val fixedParam: BooleanArray = BooleanArray(pDim)
		val hWork: DoubleArray = DoubleArray(pDim * pDim)
		val lPost: DoubleArray = DoubleArray(pDim * pDim)
		val lPostCond: DoubleArray = DoubleArray(pDim * pDim)
		val lPrior: DoubleArray = DoubleArray(pDim * pDim)
		val lPriorCond: DoubleArray = DoubleArray(pDim * pDim)
		val dummyRhs: DoubleArray = DoubleArray(pDim)
		val dummyX: DoubleArray = DoubleArray(pDim)
		val zPost: DoubleArray = DoubleArray(pDim)
		val zPrior: DoubleArray = DoubleArray(pDim)

		val blockStarts: IntArray = intArrayOf(
			rLayout.r1Start,
			rLayout.r236Start,
			rLayout.r4Start,
			rLayout.r5Start,
			rLayout.nData,
		)
		val blockLens: IntArray = intArrayOf(
			rLayout.r1Len,
			rLayout.r236Len,
			rLayout.r4Len,
			rLayout.r5Len,
			rLayout.nPrior,
		)
		val blockBits: IntArray = intArrayOf(BIT_R1, BIT_R236, BIT_R4, BIT_R5, BIT_PRIOR)

		var totalLmIters: Int = 0
	}

	private fun isSvfSlotUsable(
		slot: Int,
		slotPos: IntArray,
		slotIsImu: BooleanArray,
		slotHasAccel: BooleanArray,
		quarantined: BooleanArray,
		coresets: ChainCoresets,
	): Boolean = slotPos[slot] >= 0 &&
		slotIsImu[slot] &&
		slotHasAccel[slot] &&
		!quarantined[slot] &&
		coresets.aSvf[slot] != null &&
		coresets.ktSvf[slot] != null

	private fun buildMapStateLayout(
		activeSlots: IntArray,
		slotIsImu: BooleanArray,
		slotHasAccel: BooleanArray,
		quarantined: BooleanArray,
		durSec: Double,
		tStartSec: Double,
		tEndSec: Double,
		spliceBreakTimes: DoubleArray,
		stand: StandAnchorResult,
		coresets: ChainCoresets,
		config: SolveConfig,
	): StateLayout {
		val k = activeSlots.size
		val slotPos = IntArray(MAX_BODY_SLOTS) { -1 }
		for (i in 0 until k) slotPos[activeSlots[i]] = i
		val hasWaist = slotPos[SLOT_WAIST] >= 0 && coresets.rtLower[SLOT_WAIST] != null
		// Always keep bone lengths free as weakly-anchored nuisance variables during MAP solve and Laplace
		// covariance so Auto-Mount shares identical unified physics with Proportions (zero R2 ruler buckling);
		// fixedBoneLengths = true discards solved nuisance bones at the output boundary for 0.000000 cm invariance.
		val solveBones = true

		val svfEdges = ArrayList<Pair<Int, Int>>(11)
		if (isSvfSlotUsable(SLOT_CHEST, slotPos, slotIsImu, slotHasAccel, quarantined, coresets)) {
			svfEdges.add(SLOT_HMD to SLOT_CHEST)
		}
		for ((pK, cK) in activeTreeEdges(activeSlots)) {
			if (isSvfSlotUsable(pK, slotPos, slotIsImu, slotHasAccel, quarantined, coresets) &&
				isSvfSlotUsable(cK, slotPos, slotIsImu, slotHasAccel, quarantined, coresets)
			) {
				svfEdges.add(pK to cK)
			}
		}

		// Drift spline knots (~18 s spacing, pinned at knot nearest t_0); optical slots get 0 drift knots.
		// In fixedBoneLengths mode, decouple drift across detected non-physical teleport/splice breaks so
		// multi-minute gaps spliced into 1 tick do not drag t_0 mountings.
		val baseKnots = if (config.enableDriftSplines) (durSec / 18.0).roundToInt().plus(1).coerceIn(2, 7) else 1
		val knotList = ArrayList<Double>(9)
		if (baseKnots <= 1) {
			knotList.add(tStartSec)
		} else {
			for (j in 0 until baseKnots) {
				knotList.add(tStartSec + (tEndSec - tStartSec) * j.toDouble() / (baseKnots - 1).toDouble())
			}
		}
		if (config.fixedBoneLengths && config.enableDriftSplines && spliceBreakTimes.isNotEmpty() && durSec > 1.0) {
			for (tb in spliceBreakTimes) {
				if (tb <= tStartSec + 0.5 || tb >= tEndSec - 0.5) continue
				knotList.removeAll { it > tStartSec + 0.01 && it < tEndSec - 0.01 && abs(it - tb) < 1.0 }
				knotList.add(tb - 0.001)
				knotList.add(tb + 0.001)
			}
			knotList.sort()
		}
		val nKnots = knotList.size
		val knotT = DoubleArray(nKnots) { knotList[it] }
		var fixedK = 0
		var bestDist = Double.POSITIVE_INFINITY
		for (j in 0 until nKnots) {
			val d = abs(knotT[j] - stand.t0Sec)
			if (d < bestDist) {
				bestDist = d
				fixedK = j
			}
		}
		val driftSlotIndex = IntArray(k) { -1 }
		var nDriftSlots = 0
		for (i in 0 until k) {
			if (slotIsImu[activeSlots[i]]) driftSlotIndex[i] = nDriftSlots++
		}

		return StateLayout(
			activeSlots = activeSlots,
			slotPos = slotPos,
			svfEdges = svfEdges,
			hasWaist = hasWaist,
			nKnots = nKnots,
			knotT = knotT,
			fixedKnotIdx = fixedK,
			enableDrift = config.enableDriftSplines && nDriftSlots > 0,
			solveBones = solveBones,
			driftSlotIndex = driftSlotIndex,
			nDriftSlots = nDriftSlots,
		)
	}

	private fun computeStanceEpisodes(footQ: DoubleArray, spSide: DoubleArray, mL: Int): Pair<IntArray, Int> {
		val ep = IntArray(mL)
		var cur = 0
		val stepBreakQ = 0.10 * 0.10 // sqrt(footQ) > 0.10 m => physical step/swing break
		var seenPlanted = mL > 0 && spSide[0] >= 0.5
		var hadStepBreak = false
		for (m in 1 until mL) {
			if (m - 1 < footQ.size && footQ[m - 1] > stepBreakQ) hadStepBreak = true
			if (spSide[m] >= 0.5) {
				if (seenPlanted && hadStepBreak) cur++
				seenPlanted = true
				hadStepBreak = false
			}
			ep[m] = cur
		}
		return ep to (cur + 1)
	}

	private fun fillLegClusterIds(
		clusterIds: IntArray,
		startPtr: Int,
		cOffR2: Int,
		epR2: IntArray,
		nEpR2: Int,
		cOffR6: Int,
		mL: Int,
		nbL: Int,
		hasFoot: Boolean,
	): Int {
		var rPtr = startPtr
		for (i in 0 until mL) {
			val cid = if (nEpR2 >= 2) cOffR2 + epR2[i] else cOffR2 + (i * nbL) / mL
			clusterIds[rPtr++] = cid
			clusterIds[rPtr++] = cid
		}
		for (i in 0 until max(0, mL - 1)) {
			val cid = if (nEpR2 >= 2) cOffR2 + epR2[i] else cOffR2 + (i * nbL) / mL
			clusterIds[rPtr++] = cid
			clusterIds[rPtr++] = cid
		}
		for (i in 0 until mL) clusterIds[rPtr++] = cOffR6 + (i * nbL) / mL // R6y
		for (i in 0 until mL) clusterIds[rPtr++] = cOffR6 + (i * nbL) / mL // R6z
		for (i in 0 until mL) clusterIds[rPtr++] = cOffR6 + (i * nbL) / mL // R6tw
		if (hasFoot) {
			for (i in 0 until mL) clusterIds[rPtr++] = cOffR6 + (i * nbL) / mL
			for (i in 0 until mL) clusterIds[rPtr++] = cOffR6 + (i * nbL) / mL
			for (i in 0 until mL) clusterIds[rPtr++] = cOffR6 + (i * nbL) / mL
		}
		return rPtr
	}

	private fun buildMapResidualLayout(
		layout: StateLayout,
		coresets: ChainCoresets,
		activeArms: List<ArmCoresetData>,
		hasLegL: Boolean,
		hasLegR: Boolean,
		hasFootL: Boolean,
		hasFootR: Boolean,
		epR2L: IntArray,
		nEpR2L: Int,
		epR2R: IntArray,
		nEpR2R: Int,
		nTorsoTwistPairs: Int,
		hasChestSagRoll: Boolean,
		nSpineCoplSlots: Int,
		nTorsoDyCoh: Int,
		nLegDyCoh: Int,
		hasHipWidthR5: Boolean,
	): ResidualLayout {
		val mH = coresets.mHead
		val mL = coresets.mLower
		val mS = coresets.mSvf
		val k = layout.k
		val nFreeK = layout.nFreeKnots
		val activeArmCounts = ArrayList<Int>(activeArms.size)
		for (ad in activeArms) activeArmCounts.add(ad.m)

		val perLegLen = (mL * 2) + (max(0, mL - 1) * 2) + (mL * 3)
		val perFootLen = mL * 3
		val nR3 = if (hasLegL || hasLegR) mL else 0
		val r1Len = if (mH >= 5) mH * 3 else 0
		val r236Len = (if (hasLegL) perLegLen else 0) +
			(if (hasLegR) perLegLen else 0) +
			(if (hasFootL) perFootLen else 0) +
			(if (hasFootR) perFootLen else 0) +
			nR3
		var r4Len = 0
		for (ma in activeArmCounts) r4Len += ma * 3
		val r5Len = layout.svfEdges.size * mS * 3 + (if (hasHipWidthR5) 1 else 0)
		val nData = r1Len + r236Len + r4Len + r5Len
		val nTorsoPrior = (nTorsoTwistPairs * mL) +
			(if (hasChestSagRoll) mL else 0) +
			(nSpineCoplSlots * 2 * mL)
		val nPrior = (if (layout.solveBones) 15 else 0) +
			1 +
			1 +
			1 +
			k +
			(2 * k) +
			k +
			(3 * layout.nUVecs) +
			(if (layout.enableDrift && nFreeK > 0) layout.nDriftSlots * nFreeK else 0) +
			nTorsoDyCoh +
			nLegDyCoh +
			nTorsoPrior

		// Build separated cluster families: R1, R2_L (stance-episode), R2_R (stance-episode), R6+Foot+R3, R4_a, R5_body, R5_arm, hipW
		val clusterIds = IntArray(nData)
		val maxCl = 4 + 2 * max(mL, 8) + 8 + activeArmCounts.size * 4 + 13
		val famBuf = IntArray(maxCl)
		val armBuf = BooleanArray(maxCl)
		var cOff = 0
		var famOff = 0
		var rPtr = 0
		if (r1Len > 0) {
			val nbH = min(4, mH).coerceAtLeast(1)
			val famR1 = famOff++
			for (i in 0 until mH) {
				val cid = cOff + (i * nbH) / mH
				clusterIds[rPtr++] = cid
				clusterIds[rPtr++] = cid
				clusterIds[rPtr++] = cid
			}
			for (c in 0 until nbH) {
				famBuf[cOff + c] = famR1
				armBuf[cOff + c] = false
			}
			cOff += nbH
		}
		if (r236Len > 0) {
			val nbL = min(8, mL).coerceAtLeast(1)
			var cOffR2L = 0
			if (hasLegL) {
				cOffR2L = cOff
				val nClR2L = if (nEpR2L >= 2) nEpR2L else nbL
				val famR2L = famOff++
				for (c in 0 until nClR2L) {
					famBuf[cOff + c] = famR2L
					armBuf[cOff + c] = false
				}
				cOff += nClR2L
			}
			var cOffR2R = 0
			if (hasLegR) {
				cOffR2R = cOff
				val nClR2R = if (nEpR2R >= 2) nEpR2R else nbL
				val famR2R = famOff++
				for (c in 0 until nClR2R) {
					famBuf[cOff + c] = famR2R
					armBuf[cOff + c] = false
				}
				cOff += nClR2R
			}
			val cOffR63 = cOff
			val famR63 = famOff++
			for (c in 0 until nbL) {
				famBuf[cOff + c] = famR63
				armBuf[cOff + c] = false
			}
			cOff += nbL
			if (hasLegL) rPtr = fillLegClusterIds(clusterIds, rPtr, cOffR2L, epR2L, nEpR2L, cOffR63, mL, nbL, hasFootL)
			if (hasLegR) rPtr = fillLegClusterIds(clusterIds, rPtr, cOffR2R, epR2R, nEpR2R, cOffR63, mL, nbL, hasFootR)
			if (nR3 > 0) {
				for (i in 0 until mL) clusterIds[rPtr++] = cOffR63 + (i * nbL) / mL // R3_common
			}
		}
		for (ma in activeArmCounts) {
			val nbA = min(4, ma).coerceAtLeast(1)
			val famA = famOff++
			for (rep in 0 until 3) {
				for (i in 0 until ma) clusterIds[rPtr++] = cOff + (i * nbA) / ma
			}
			for (c in 0 until nbA) {
				famBuf[cOff + c] = famA
				armBuf[cOff + c] = true
			}
			cOff += nbA
		}
		if (layout.svfEdges.isNotEmpty() && mS > 0) {
			var hasBodyR5 = false
			var hasArmR5 = false
			for (e in layout.svfEdges.indices) {
				if (layout.svfEdgeIsArm[e]) hasArmR5 = true else hasBodyR5 = true
			}
			val nbS = min(6, mS).coerceAtLeast(1)
			var cOffR5Body = -1
			if (hasBodyR5) {
				cOffR5Body = cOff
				val famR5Body = famOff++
				for (c in 0 until nbS) {
					famBuf[cOff + c] = famR5Body
					armBuf[cOff + c] = false
				}
				cOff += nbS
			}
			var cOffR5Arm = -1
			if (hasArmR5) {
				cOffR5Arm = cOff
				val famR5Arm = famOff++
				for (c in 0 until nbS) {
					famBuf[cOff + c] = famR5Arm
					armBuf[cOff + c] = true
				}
				cOff += nbS
			}
			for (e in layout.svfEdges.indices) {
				val baseC = if (layout.svfEdgeIsArm[e]) cOffR5Arm else cOffR5Body
				for (i in 0 until mS) {
					val cid = baseC + (i * nbS) / mS
					clusterIds[rPtr++] = cid
					clusterIds[rPtr++] = cid
					clusterIds[rPtr++] = cid
				}
			}
		}
		if (hasHipWidthR5) {
			val famHw = famOff++
			famBuf[cOff] = famHw
			armBuf[cOff] = false
			clusterIds[rPtr++] = cOff++
		}

		val clusterFamilyId = famBuf.copyOf(cOff)
		val clusterIsArm = armBuf.copyOf(cOff)
		val clusterLocalId = IntArray(cOff)
		var nClustB = 0
		var nClustA = 0
		for (cid in 0 until cOff) {
			if (clusterIsArm[cid]) nClustA++ else nClustB++
		}
		val bodyClusterFamilyId = IntArray(nClustB)
		val armClusterFamilyId = IntArray(nClustA)
		var bi = 0
		var ai = 0
		for (cid in 0 until cOff) {
			if (clusterIsArm[cid]) {
				clusterLocalId[cid] = ai
				armClusterFamilyId[ai++] = clusterFamilyId[cid]
			} else {
				clusterLocalId[cid] = bi
				bodyClusterFamilyId[bi++] = clusterFamilyId[cid]
			}
		}

		return ResidualLayout(
			r1Start = 0,
			r1Len = r1Len,
			r236Start = r1Len,
			r236Len = r236Len,
			r4Start = r1Len + r236Len,
			r4Len = r4Len,
			r5Start = r1Len + r236Len + r4Len,
			r5Len = r5Len,
			nData = nData,
			nPrior = nPrior,
			clusterIds = clusterIds,
			nClusters = cOff,
			clusterFamilyId = clusterFamilyId,
			clusterIsArm = clusterIsArm,
			clusterLocalId = clusterLocalId,
			bodyClusterFamilyId = bodyClusterFamilyId,
			armClusterFamilyId = armClusterFamilyId,
			nClustB = nClustB,
			nClustA = nClustA,
			nFamilies = famOff,
		)
	}

	private fun computeLowerNoiseSigmas(
		coresets: ChainCoresets,
		hasWaist: Boolean,
	): Pair<DoubleArray, DoubleArray> {
		val baseR2Waist = 0.016
		val baseR2NoWaist = 0.017
		val mL = coresets.mLower
		val tauLagS = 0.012
		val sigmaR2T = DoubleArray(mL)
		val sigmaR3T = DoubleArray(mL)
		val rtChL = coresets.rtLower[SLOT_CHEST]
		val rtHpL = coresets.rtLower[SLOT_HIP]
		val rtLSh = coresets.rtLower[SLOT_L_SH]
		val rtRSh = coresets.rtLower[SLOT_R_SH]
		for (m in 0 until mL) {
			val vx = coresets.vHmdLowerXZ[m]
			val vy = coresets.vHmdLowerY[m]
			val sWalk = (vx * vx) / (vx * vx + 0.25 * 0.25)
			val spL = coresets.lowerSpL[m]
			val spR = coresets.lowerSpR[m]
			val sSingle = if (rtLSh != null && rtRSh != null) sigmoid((0.55 - min(spL, spR)) / 0.06) else 1.0
			val sWalkRocker = sWalk * sSingle
			val sinL = if (rtLSh != null) sqrt(max(0.0, 1.0 - rtLSh[m * 9 + 4] * rtLSh[m * 9 + 4])) else 0.0
			val sinR = if (rtRSh != null) sqrt(max(0.0, 1.0 - rtRSh[m * 9 + 4] * rtRSh[m * 9 + 4])) else 0.0
			val spSum = spL + spR
			val sinShPlanted = if (spSum > 1e-6) (spL * sinL + spR * sinR) / spSum else max(sinL, sinR)
			val sigWalkContact = 0.025 * sWalkRocker
			val sigRocker = 0.080 * sinShPlanted * sWalkRocker
			val rockVar = sigWalkContact * sigWalkContact + sigRocker * sigRocker
			if (hasWaist || rtChL == null || rtHpL == null) {
				sigmaR2T[m] = sqrt(baseR2Waist * baseR2Waist + (tauLagS * vx) * (tauLagS * vx) + rockVar)
				sigmaR3T[m] = sqrt(0.013 * 0.013 + (tauLagS * vy) * (tauLagS * vy))
			} else {
				val tiltCh = acos(rtChL[m * 9 + 4].coerceIn(-1.0, 1.0))
				val tiltHp = acos(rtHpL[m * 9 + 4].coerceIn(-1.0, 1.0))
				val lagChHp = max(0.0, tiltCh - tiltHp)
				val exCh = softplus(tiltCh - 1.13, 1.0 / 0.14)
				val exLag = softplus(lagChHp - 0.62, 1.0 / 0.14)
				val kyphEx = sqrt(exCh * exLag)
				sigmaR2T[m] = sqrt(
					baseR2NoWaist *
						baseR2NoWaist +
						(tauLagS * vx) *
						(tauLagS * vx) +
						(0.20 * kyphEx) *
						(0.20 * kyphEx) +
						rockVar,
				)
				sigmaR3T[m] = sqrt(0.014 * 0.014 + (tauLagS * vy) * (tauLagS * vy) + (0.22 * kyphEx) * (0.22 * kyphEx))
			}
		}
		return sigmaR2T to sigmaR3T
	}

	private fun buildMapBoxBounds(
		layout: StateLayout,
		quarantined: BooleanArray,
		faultDetectedMask: Int,
		yFloorHint: Double,
		yRefKin: Double,
	): Pair<DoubleArray, DoubleArray> {
		val pDim = layout.nParams
		val lb = DoubleArray(pDim) { -1e9 }
		val ub = DoubleArray(pDim) { +1e9 }
		if (layout.solveBones) {
			val bLb = doubleArrayOf(0.02, 0.03, 0.25, -0.10, 0.015, 0.18, 0.20, 0.20, 0.025, 0.22, 0.02, 0.15, 0.14)
			val bUb = doubleArrayOf(0.25, 0.16, 0.85, +0.10, 0.080, 0.34, 0.60, 0.58, 0.100, 0.55, 0.18, 0.46, 0.44)
			System.arraycopy(bLb, 0, lb, 0, 13)
			System.arraycopy(bUb, 0, ub, 0, 13)
		}
		lb[layout.idxFloor] = min(yFloorHint, yRefKin) - 2.0
		ub[layout.idxFloor] = max(yFloorHint, yRefKin) + 2.0
		lb[layout.idxW6t] = 0.54
		ub[layout.idxW6t] = 0.82
		for (i in 0 until layout.k) {
			val slot = layout.activeSlots[i]
			val hipFaultOrQuar = slot == SLOT_HIP && (quarantined[slot] || ((faultDetectedMask and (1 shl slot)) != 0))
			val lim = when {
				hipFaultOrQuar -> 0.0175
				slot == SLOT_HIP && !layout.hasWaist -> 0.05
				slot == SLOT_L_UA || slot == SLOT_R_UA -> 0.31
				else -> 0.175
			}
			lb[layout.dxzStart + 2 * i] = -lim
			ub[layout.dxzStart + 2 * i] = +lim
			lb[layout.dxzStart + 2 * i + 1] = -lim
			ub[layout.dxzStart + 2 * i + 1] = +lim
		}
		for (j in layout.uEdgesStart until layout.driftStart) {
			lb[j] = -0.45
			ub[j] = 0.45
		}
		for (j in layout.driftStart until pDim) {
			lb[j] = -1.2
			ub[j] = 1.2
		}
		return lb to ub
	}

	private fun buildMapSolveContext(
		activeSlots: IntArray,
		slotIsImu: BooleanArray,
		slotHasAccel: BooleanArray,
		quarantined: BooleanArray,
		faultDetectedMask: Int,
		durSec: Double,
		tStartSec: Double,
		tEndSec: Double,
		spliceBreakTimes: DoubleArray,
		stand: StandAnchorResult,
		coresets: ChainCoresets,
		s1Init: S1InitResult,
		config: SolveConfig,
	): MapSolveContext {
		val layout = buildMapStateLayout(
			activeSlots = activeSlots,
			slotIsImu = slotIsImu,
			slotHasAccel = slotHasAccel,
			quarantined = quarantined,
			durSec = durSec,
			tStartSec = tStartSec,
			tEndSec = tEndSec,
			spliceBreakTimes = spliceBreakTimes,
			stand = stand,
			coresets = coresets,
			config = config,
		)
		val slotPos = layout.slotPos
		val k = layout.k
		val solveBones = layout.solveBones
		val bonesFixedVec = if (!solveBones) slimevrBonesToInternal(config.initialBoneLengthsM) else null
		val fixedBonesRef = if (config.fixedBoneLengths) slimevrBonesToInternal(config.initialBoneLengthsM) else null
		val fixedHeightRef = if (fixedBonesRef != null) {
			max(
				0.80,
				fixedBonesRef[1] + fixedBonesRef[2] + fixedBonesRef[4] + fixedBonesRef[6] + fixedBonesRef[7] + fixedBonesRef[8],
			)
		} else {
			1.62
		}
		val useCalibratedFixedRatios = config.fixedBoneLengths &&
			config.priorStatus == PhysicsProportionsCalibrator.ProportionsStatus.CALIBRATED &&
			fixedBonesRef != null

		val mH = coresets.mHead
		val headEpGroups = ArrayList<IntArray>()
		if (mH >= 5) {
			val byEp = LinkedHashMap<Int, ArrayList<Int>>()
			for (i in 0 until mH) byEp.getOrPut(coresets.headEp[i]) { ArrayList() }.add(i)
			for (grp in byEp.values) headEpGroups.add(grp.toIntArray())
		}

		val isLiveStandLock = config.standAnchor != null && !config.standAnchor.hasExplicitStandWindow
		val mL = coresets.mLower
		val bL = buildSplineBasis(coresets.lowerT, layout.knotT, layout.fixedKnotIdx)
		val (sigmaR2T, sigmaR3T) = computeLowerNoiseSigmas(coresets, layout.hasWaist)
		val sqrtLowerW = DoubleArray(mL) { sqrt(coresets.lowerW[it]) }
		val sqrtWSpL = DoubleArray(mL) { sqrt(coresets.lowerW[it] * coresets.lowerSpL[it]) / sigmaR3T[it] }
		val sqrtWSpR = DoubleArray(mL) { sqrt(coresets.lowerW[it] * coresets.lowerSpR[it]) / sigmaR3T[it] }
		val r3WeightCommon = DoubleArray(mL)
		val r3FracL = DoubleArray(mL) { 0.5 }
		for (m in 0 until mL) {
			val spL = coresets.lowerSpL[m]
			val spR = coresets.lowerSpR[m]
			val spSum = spL + spR
			if (spSum > 1e-12) {
				r3WeightCommon[m] = sqrt(coresets.lowerW[m] * spSum) / sigmaR3T[m]
				r3FracL[m] = spL / spSum
			}
		}
		val mS = coresets.mSvf
		val bS = buildSplineBasis(coresets.svfT, layout.knotT, layout.fixedKnotIdx)
		val swS = DoubleArray(mS) { sqrt(coresets.svfW[it]) / 0.70 }

		val hasChestLower = slotPos[SLOT_CHEST] >= 0 && coresets.rtLower[SLOT_CHEST] != null
		val hasHipLower = slotPos[SLOT_HIP] >= 0 && coresets.rtLower[SLOT_HIP] != null
		val hasLegL = mL > 0 &&
			hasChestLower &&
			hasHipLower &&
			slotPos[SLOT_L_TH] >= 0 &&
			coresets.rtLower[SLOT_L_TH] != null &&
			coresets.wLower[SLOT_L_TH] != null &&
			slotPos[SLOT_L_SH] >= 0 &&
			coresets.rtLower[SLOT_L_SH] != null &&
			coresets.wLower[SLOT_L_SH] != null
		val hasLegR = mL > 0 &&
			hasChestLower &&
			hasHipLower &&
			slotPos[SLOT_R_TH] >= 0 &&
			coresets.rtLower[SLOT_R_TH] != null &&
			coresets.wLower[SLOT_R_TH] != null &&
			slotPos[SLOT_R_SH] >= 0 &&
			coresets.rtLower[SLOT_R_SH] != null &&
			coresets.wLower[SLOT_R_SH] != null
		val hasFootL = hasLegL &&
			slotPos[SLOT_L_FOOT] >= 0 &&
			coresets.rtLower[SLOT_L_FOOT] != null &&
			coresets.wLower[SLOT_L_FOOT] != null
		val hasFootR = hasLegR &&
			slotPos[SLOT_R_FOOT] >= 0 &&
			coresets.rtLower[SLOT_R_FOOT] != null &&
			coresets.wLower[SLOT_R_FOOT] != null
		val nTorsoTwistPairs = if ((hasLegL || hasLegR) && hasChestLower && hasHipLower) {
			if (layout.hasWaist) 2 else 1
		} else {
			0
		}
		val hasWaistLower = layout.hasWaist && slotPos[SLOT_WAIST] >= 0 && coresets.rtLower[SLOT_WAIST] != null
		val hasChestSagRoll = config.fixedBoneLengths && isLiveStandLock && mL > 0 && hasChestLower
		val nSpineCoplSlots = if (mL > 0 && hasChestLower) {
			(if (hasHipLower) 1 else 0) + (if (hasWaistLower) 1 else 0)
		} else {
			0
		}
		// Card-6 Part A: unified spineCopl sigma + N_eff normalization on squat-gated priors
		val invCoplSig = 1.0 / max(1e-6, config.spineCoplSigmaRad)
		val coplNormInv = doubleArrayOf(1.0, 1.0)
		val twistNormInv = 1.0
		var sagRollNormInv = 1.0
		if (config.spinePriorNeffNorm && mL > 0 && hasChestLower) {
			val rtCh0 = coresets.rtLower[SLOT_CHEST]
			if (rtCh0 != null) {
				var sagNeff = 0.0
				for (m in 0 until mL) {
					val cCh0 = rtCh0[m * 9 + 4].coerceIn(-1.0, 1.0)
					val sinCh0 = sqrt(max(0.0, 1.0 - cCh0 * cCh0))
					val gateSag = ((sinCh0 - 0.18) / 0.18).coerceIn(0.0, 1.0)
					sagNeff += coresets.lowerW[m] * gateSag * gateSag
				}
				sagRollNormInv = 1.0 / sqrt(max(1.0, sagNeff))
				for (si in 0 until 2) {
					val sl = if (si == 0) SLOT_HIP else SLOT_WAIST
					val activeSl = if (si == 0) hasHipLower else hasWaistLower
					if (!activeSl) continue
					val rtSl0 = coresets.rtLower[sl] ?: continue
					var coplNeff = 0.0
					for (m in 0 until mL) {
						val cCh0 = rtCh0[m * 9 + 4].coerceIn(-1.0, 1.0)
						val sinCh0 = sqrt(max(0.0, 1.0 - cCh0 * cCh0))
						val wCh = ((sinCh0 - 0.34) / 0.14).coerceIn(0.0, 1.0)
						val cSl0 = rtSl0[m * 9 + 4].coerceIn(-1.0, 1.0)
						val sinSl0 = sqrt(max(0.0, 1.0 - cSl0 * cSl0))
						val wSl = ((sinSl0 - 0.18) / 0.16).coerceIn(0.0, 1.0)
						val wProd = wCh * wSl
						coplNeff += coresets.lowerW[m] * wProd * wProd
					}
					coplNormInv[si] = 1.0 / sqrt(max(1.0, coplNeff))
				}
			}
		}
		val torsoDyPairsList = ArrayList<IntArray>(2)
		if (config.fixedBoneLengths) {
			val iChP = slotPos[SLOT_CHEST]
			val iWaP = slotPos[SLOT_WAIST]
			val iHpP = slotPos[SLOT_HIP]
			if (iChP >= 0 && iWaP >= 0 && iHpP >= 0) {
				torsoDyPairsList.add(intArrayOf(iChP, iWaP))
				torsoDyPairsList.add(intArrayOf(iWaP, iHpP))
			} else if (iChP >= 0 && iHpP >= 0) {
				torsoDyPairsList.add(intArrayOf(iChP, iHpP))
			} else if (iChP >= 0 && iWaP >= 0) {
				torsoDyPairsList.add(intArrayOf(iChP, iWaP))
			} else if (iWaP >= 0 && iHpP >= 0) {
				torsoDyPairsList.add(intArrayOf(iWaP, iHpP))
			}
		}
		val torsoDyCohPairs = torsoDyPairsList.toTypedArray()
		val legDyList = ArrayList<Int>(6)
		if (config.fixedBoneLengths && spliceBreakTimes.isEmpty() && slotPos[SLOT_HIP] >= 0) {
			val legCandidateSlots = intArrayOf(SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH, SLOT_L_FOOT, SLOT_R_FOOT)
			for (sl in legCandidateSlots) {
				val pos = slotPos[sl]
				if (pos >= 0) legDyList.add(pos)
			}
		}
		val legDyCohSlots = legDyList.toIntArray()

		val activeArms = if (slotPos[SLOT_CHEST] >= 0) {
			coresets.arms.filter { ad -> slotPos[ad.slot] >= 0 && ad.m > 0 }
		} else {
			emptyList()
		}
		val hasHipWidthR5 = layout.svfEdges.any { it.first == SLOT_HIP && it.second == SLOT_L_TH } &&
			layout.svfEdges.any { it.first == SLOT_HIP && it.second == SLOT_R_TH }

		val (epR2L, nEpR2L) = if (hasLegL) computeStanceEpisodes(coresets.footQL, coresets.lowerSpL, mL) else IntArray(0) to 0
		val (epR2R, nEpR2R) = if (hasLegR) computeStanceEpisodes(coresets.footQR, coresets.lowerSpR, mL) else IntArray(0) to 0

		val rLayout = buildMapResidualLayout(
			layout = layout,
			coresets = coresets,
			activeArms = activeArms,
			hasLegL = hasLegL,
			hasLegR = hasLegR,
			hasFootL = hasFootL,
			hasFootR = hasFootR,
			epR2L = epR2L,
			nEpR2L = nEpR2L,
			epR2R = epR2R,
			nEpR2R = nEpR2R,
			nTorsoTwistPairs = nTorsoTwistPairs,
			hasChestSagRoll = hasChestSagRoll,
			nSpineCoplSlots = nSpineCoplSlots,
			nTorsoDyCoh = torsoDyCohPairs.size,
			nLegDyCoh = legDyCohSlots.size,
			hasHipWidthR5 = hasHipWidthR5,
		)

		val yFloorHint = config.yFloorHintM
		val yRefKin = when {
			bonesFixedVec != null -> {
				val hFix = bonesFixedVec[1] +
					bonesFixedVec[2] +
					bonesFixedVec[4] +
					bonesFixedVec[6] +
					bonesFixedVec[7] +
					bonesFixedVec[8]
				stand.yStandHmd - hFix
			}

			useCalibratedFixedRatios -> stand.yStandHmd - fixedHeightRef

			else -> stand.yStandHmd - 1.62
		}
		val (lb, ub) = buildMapBoxBounds(layout, quarantined, faultDetectedMask, yFloorHint, yRefKin)

		val calibratedWShM = if (config.initialBoneLengthsM.size > BONE_SHOULDERS_WIDTH &&
			isCustomCalibratedShouldersWidth(config.priorStatus, config.initialBoneLengthsM[BONE_SHOULDERS_WIDTH])
		) {
			config.initialBoneLengthsM[BONE_SHOULDERS_WIDTH]
		} else {
			Double.NaN
		}
		val firstSpliceBreakMap = if (config.fixedBoneLengths && spliceBreakTimes.isNotEmpty()) {
			spliceBreakTimes[0]
		} else {
			Double.POSITIVE_INFINITY
		}

		val sigDyArr = DoubleArray(k) { i ->
			when (activeSlots[i]) {
				SLOT_L_UA, SLOT_R_UA -> 0.78
				SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH, SLOT_L_FOOT, SLOT_R_FOOT -> 0.31
				else -> 0.21
			}
		}
		val sigDxArr = DoubleArray(k) { i ->
			val sl = activeSlots[i]
			val hipFaultOrQuar = sl == SLOT_HIP && (quarantined[sl] || ((faultDetectedMask and (1 shl sl)) != 0))
			when {
				hipFaultOrQuar -> 0.005
				sl == SLOT_HIP && !layout.hasWaist -> 0.010
				sl == SLOT_L_UA || sl == SLOT_R_UA -> 0.025
				sl == SLOT_L_TH || sl == SLOT_R_TH || sl == SLOT_L_SH || sl == SLOT_R_SH -> 0.014
				else -> 0.022
			}
		}
		val sigDzArr = DoubleArray(k) { i ->
			val sl = activeSlots[i]
			val hipFaultOrQuar = sl == SLOT_HIP && (quarantined[sl] || ((faultDetectedMask and (1 shl sl)) != 0))
			when {
				hipFaultOrQuar -> 0.005
				sl == SLOT_HIP && !layout.hasWaist -> 0.010
				sl == SLOT_L_UA || sl == SLOT_R_UA -> 0.055
				else -> 0.022
			}
		}

		val freeCols = IntArray(layout.nFreeKnots)
		var fp = 0
		for (j in 0 until layout.nKnots) {
			if (j != layout.fixedKnotIdx && fp < freeCols.size) {
				freeCols[fp++] = j
			}
		}
		val nDriftSegs = max(0, layout.nKnots - 1)
		val driftKnotDt = DoubleArray(nDriftSegs) { j ->
			max(layout.knotT[j + 1] - layout.knotT[j], 1e-6)
		}
		val driftIsBreak = BooleanArray(nDriftSegs) { j ->
			config.fixedBoneLengths && (layout.knotT[j + 1] - layout.knotT[j]) <= 0.01
		}
		// Card-6 unified physical MEMS yaw-drift prior (runtime-parameterized via SolveConfig)
		val sigmaBiasDeg = max(1e-6, config.r8SigmaBiasDeg)
		val qBiDeg = max(1e-6, config.r8QBiDeg)
		val driftInvSigBias = 1.0 / (sigmaBiasDeg * IkDefaults.DEG_TO_RAD)
		val driftInvQBi = 1.0 / (qBiDeg * IkDefaults.DEG_TO_RAD)
		val driftInvSigJump = 1.0 / (25.0 * IkDefaults.DEG_TO_RAD)
		val r8UsePseudoHuber = config.r8UsePseudoHuber
		val r8PseudoHuberD = max(1e-6, config.r8PseudoHuberD)
		val uEdgePrior = buildUEdgePriorVec(layout, config.initialBoneLengthsM, config.uNomPriors)

		val ctx = MapSolveContext(
			activeSlots = activeSlots,
			slotIsImu = slotIsImu,
			slotHasAccel = slotHasAccel,
			faultDetectedMask = faultDetectedMask,
			stand = stand,
			coresets = coresets,
			s1Init = s1Init,
			config = config,
			layout = layout,
			rLayout = rLayout,
			bonesFixedVec = bonesFixedVec,
			fixedBonesRef = fixedBonesRef,
			fixedHeightRef = fixedHeightRef,
			useCalibratedFixedRatios = useCalibratedFixedRatios,
			sigmaR2T = sigmaR2T,
			sigmaR3T = sigmaR3T,
			headEpGroups = headEpGroups,
			bL = bL,
			sqrtLowerW = sqrtLowerW,
			sqrtWSpL = sqrtWSpL,
			sqrtWSpR = sqrtWSpR,
			r3WeightCommon = r3WeightCommon,
			r3FracL = r3FracL,
			bS = bS,
			swS = swS,
			hasLegL = hasLegL,
			hasLegR = hasLegR,
			hasFootL = hasFootL,
			hasFootR = hasFootR,
			nTorsoTwistPairs = nTorsoTwistPairs,
			hasChestSagRoll = hasChestSagRoll,
			nSpineCoplSlots = nSpineCoplSlots,
			invCoplSig = invCoplSig,
			twistNormInv = twistNormInv,
			sagRollNormInv = sagRollNormInv,
			coplNormInv = coplNormInv,
			torsoDyCohPairs = torsoDyCohPairs,
			legDyCohSlots = legDyCohSlots,
			activeArms = activeArms,
			hasHipWidthR5 = hasHipWidthR5,
			isLiveStandLock = isLiveStandLock,
			yFloorHint = yFloorHint,
			yRefKin = yRefKin,
			calibratedWShM = calibratedWShM,
			firstSpliceBreakMap = firstSpliceBreakMap,
			sigDyArr = sigDyArr,
			sigDxArr = sigDxArr,
			sigDzArr = sigDzArr,
			freeCols = freeCols,
			driftKnotDt = driftKnotDt,
			driftIsBreak = driftIsBreak,
			driftInvSigBias = driftInvSigBias,
			driftInvQBi = driftInvQBi,
			driftInvSigJump = driftInvSigJump,
			r8UsePseudoHuber = r8UsePseudoHuber,
			r8PseudoHuberD = r8PseudoHuberD,
			epR2L = epR2L,
			nEpR2L = nEpR2L,
			epR2R = epR2R,
			nEpR2R = nEpR2R,
			uEdgePrior = uEdgePrior,
			lb = lb,
			ub = ub,
		)

		val sigCtrlOff = hypot(0.35 * config.handOffsetZ, 0.60 * config.handOffsetY)
		val sigCtrlAng = sigCtrlOff / 0.30
		val sigDistBase = max(1e-6, config.armSigDistM)
		for (aIdx in ctx.activeArms.indices) {
			val ad = ctx.activeArms[aIdx]
			ctx.bArms[aIdx] = buildSplineBasis(ad.tSec, layout.knotT, layout.fixedKnotIdx)
			val sigDist = if (ad.usesWristPos) sigDistBase else hypot(sigDistBase, sigCtrlOff)
			val sigOrth = if (ad.usesWristPos) 0.16 else hypot(0.16, sigCtrlAng)
			val sigFwd = if (ad.usesWristPos) 0.12 else hypot(0.12, sigCtrlAng)
			ctx.invSigArmDist[aIdx] = 1.0 / sigDist
			ctx.invSigArmOrth[aIdx] = 1.0 / sigOrth
			ctx.invSigArmFwd[aIdx] = 1.0 / sigFwd
		}
		return ctx
	}

	internal fun sanitizeInternalBonesToBounds(
		bf: DoubleArray,
		lb: DoubleArray,
		ub: DoubleArray,
		out: DoubleArray,
	) {
		for (j in 0 until NUM_BONES) {
			val raw = if (j < bf.size) bf[j] else DEFAULT_INTERNAL_BONES13[j]
			val safe = if (raw.isFinite()) raw else DEFAULT_INTERNAL_BONES13[j]
			out[j] = safe.coerceIn(lb[j], ub[j])
		}
	}

	private fun makeMapX0(ctx: MapSolveContext, yFloorInit: Double): DoubleArray {
		val layout = ctx.layout
		val x0 = DoubleArray(ctx.pDim)
		val flMin = ctx.lb[layout.idxFloor] + 0.1
		val flMax = ctx.ub[layout.idxFloor] - 0.1
		val yFloorSafe = when {
			yFloorInit.isFinite() -> yFloorInit
			ctx.yRefKin.isFinite() -> ctx.yRefKin
			else -> 0.0
		}
		if (ctx.solveBones) {
			if (ctx.useCalibratedFixedRatios && ctx.fixedBonesRef != null) {
				sanitizeInternalBonesToBounds(ctx.fixedBonesRef, ctx.lb, ctx.ub, x0)
				if (ctx.calibratedWShM.isFinite()) x0[9] = ctx.calibratedWShM.coerceIn(ctx.lb[9], ctx.ub[9])
			} else {
				val rawH0 = ctx.stand.yStandHmd - yFloorSafe
				val h0 = (if (rawH0.isFinite()) rawH0 else 1.62).coerceIn(1.25, 2.05)
				val initHead = ctx.config.initialBoneLengthsM.getOrElse(BONE_HEAD) { 0.10 }
				x0[0] = (if (initHead.isFinite()) initHead else 0.10).coerceIn(ctx.lb[0], ctx.ub[0])
				x0[1] = 0.055 * h0
				x0[2] = 0.365 * h0
				x0[3] = 0.0
				x0[4] = 0.040
				x0[5] = 0.160 * h0
				x0[6] = 0.255 * h0
				x0[7] = 0.255 * h0
				x0[8] = 0.038 * h0
				x0[9] = if (ctx.calibratedWShM.isFinite()) {
					ctx.calibratedWShM.coerceIn(ctx.lb[9], ctx.ub[9])
				} else {
					0.220 * h0
				}
				x0[10] = 0.055 * h0
				x0[11] = 0.195 * h0
				x0[12] = 0.180 * h0
			}
			x0[layout.idxFloor] = yFloorSafe.coerceIn(flMin, flMax)
		} else {
			val bf = ctx.bonesFixedVec!!
			val b1 = if (bf[1].isFinite()) bf[1] else DEFAULT_INTERNAL_BONES13[1]
			val b2 = if (bf[2].isFinite()) bf[2] else DEFAULT_INTERNAL_BONES13[2]
			val b4 = if (bf[4].isFinite()) bf[4] else DEFAULT_INTERNAL_BONES13[4]
			val b6 = if (bf[6].isFinite()) bf[6] else DEFAULT_INTERNAL_BONES13[6]
			val b7 = if (bf[7].isFinite()) bf[7] else DEFAULT_INTERNAL_BONES13[7]
			val b8 = if (bf[8].isFinite()) bf[8] else DEFAULT_INTERNAL_BONES13[8]
			val hFix = b1 + b2 + b4 + b6 + b7 + b8
			val rawFl = ctx.stand.yStandHmd - hFix
			x0[layout.idxFloor] = (if (rawFl.isFinite()) rawFl else 0.0).coerceIn(flMin, flMax)
		}
		x0[layout.idxPsi0] = if (ctx.s1Init.psiBody0.isFinite()) ctx.s1Init.psiBody0 else 0.0
		x0[layout.idxW6t] = 0.68
		for (i in 0 until ctx.k) {
			val slot = ctx.activeSlots[i]
			val phi = ctx.s1Init.phiInit[slot]
			val dy = ctx.s1Init.dyInit[slot]
			x0[layout.phiStart + i] = if (phi.isFinite()) phi else 0.0
			x0[layout.dyStart + i] = if (dy.isFinite()) dy else 0.0
		}
		val uEnd = layout.driftStart
		var uOff = 0
		for (j in layout.uEdgesStart until uEnd) {
			x0[j] = ctx.uEdgePrior[uOff++].coerceIn(ctx.lb[j], ctx.ub[j])
		}
		return x0
	}

	private fun evalDriftForSlot(
		ctx: MapSolveContext,
		slotIdx: Int,
		basis: DoubleArray,
		mLen: Int,
		x: DoubleArray,
		outDpsi: DoubleArray,
	) {
		val dsi = ctx.layout.driftSlotIndex[slotIdx]
		val nFreeK = ctx.nFreeK
		if (dsi < 0 || nFreeK == 0) {
			outDpsi.fill(0.0, 0, mLen)
			return
		}
		val base = ctx.layout.driftStart + dsi * nFreeK
		for (m in 0 until mLen) {
			var s = 0.0
			val bOff = m * nFreeK
			for (c in 0 until nFreeK) s += basis[bOff + c] * x[base + c]
			outDpsi[m] = s
		}
	}

	private fun computeSlotRRight(ctx: MapSolveContext, x: DoubleArray) {
		val layout = ctx.layout
		val psi0 = x[layout.idxPsi0]
		for (i in 0 until ctx.k) {
			val phi = x[layout.phiStart + i]
			val dy = x[layout.dyStart + i]
			val dx = x[layout.dxzStart + 2 * i]
			val dz = x[layout.dxzStart + 2 * i + 1]
			IkMath.so3Exp(dx, 0.0, dz, ctx.dRst, 0)
			IkMath.rotYMat3(psi0 + dy - phi, ctx.ryTmp, 0)
			IkMath.mat3Mul(ctx.ryTmp, 0, ctx.dRst, 0, ctx.rRight, i * 9)
		}
	}

	// Recompute all frozen outer-loop residual weights (r3RollScale, swKn, swAnk, wBendArms)
	// strictly outside runBoxLm so inner LM evaluations optimize a smooth, step-invariant objective.
	private fun updateFrozenWeights(
		ctx: MapSolveContext,
		xSrc: DoubleArray,
		updateR3Roll: Boolean,
		updateArmsOnly: Boolean = false,
	) {
		val layout = ctx.layout
		val slotPos = ctx.slotPos
		val mL = ctx.mL
		computeSlotRRight(ctx, xSrc)

		if (!updateArmsOnly) {
			// 1) Frozen lateral-pelvis roll downweight for R3
			val iHp = slotPos[SLOT_HIP]
			val rtHpL = ctx.coresets.rtLower[SLOT_HIP]
			if (!updateR3Roll || rtHpL == null || iHp < 0 || mL <= 0) {
				ctx.r3RollScale.fill(1.0)
			} else {
				val rrOff = iHp * 9
				val rr0 = ctx.rRight[rrOff + 0]
				val rr3 = ctx.rRight[rrOff + 3]
				val rr6 = ctx.rRight[rrOff + 6]
				for (m in 0 until mL) {
					val ro = m * 9
					val rHp10 = rtHpL[ro + 3] * rr0 + rtHpL[ro + 4] * rr3 + rtHpL[ro + 5] * rr6
					val rollY = 0.28 * rHp10
					ctx.r3RollScale[m] = 1.0 / sqrt(1.0 + (rollY / 0.013) * (rollY / 0.013))
				}
			}

			// 2) Frozen knee-flexion (swKn) and ankle-flexion (swAnk) Gaussian weights for R6
			if (mL > 0 && (ctx.hasLegL || ctx.hasLegR)) {
				for (i in 0 until ctx.k) {
					val slot = ctx.activeSlots[i]
					if (slot != SLOT_L_TH &&
						slot != SLOT_R_TH &&
						slot != SLOT_L_SH &&
						slot != SLOT_R_SH &&
						slot != SLOT_L_FOOT &&
						slot != SLOT_R_FOOT
					) {
						continue
					}
					val dst = ctx.rWL[slot] ?: continue
					val rt = ctx.coresets.rtLower[slot] ?: continue
					evalDriftForSlot(ctx, i, ctx.bL, mL, xSrc, ctx.dpsiLBuf)
					val phi = xSrc[layout.phiStart + i]
					val rrOff = i * 9
					for (m in 0 until mL) {
						IkMath.mat3Mul(rt, m * 9, ctx.rRight, rrOff, ctx.mTmp1, 0)
						IkMath.rotYMat3(phi - ctx.dpsiLBuf[m], ctx.ryTmp, 0)
						IkMath.mat3Mul(ctx.ryTmp, 0, ctx.mTmp1, 0, dst, m * 9)
					}
				}
				for (sideI in 0 until 2) {
					val hasLeg = if (sideI == 0) ctx.hasLegL else ctx.hasLegR
					if (!hasLeg) continue
					val thK = if (sideI == 0) SLOT_L_TH else SLOT_R_TH
					val shK = if (sideI == 0) SLOT_L_SH else SLOT_R_SH
					val rTh = ctx.rWL[thK] ?: continue
					val rSh = ctx.rWL[shK] ?: continue
					val wThRaw = ctx.coresets.wLower[thK]
					val wShRaw = ctx.coresets.wLower[shK]
					val iTh = slotPos[thK]
					val iSh = slotPos[shK]
					val phiTh = xSrc[layout.phiStart + iTh]
					val phiSh = xSrc[layout.phiStart + iSh]
					evalDriftForSlot(ctx, iTh, ctx.bL, mL, xSrc, ctx.cxAnk)
					evalDriftForSlot(ctx, iSh, ctx.bL, mL, xSrc, ctx.czAnk)
					val swKnSide = ctx.swKn[sideI]
					val invSigZSide = ctx.invSigR6z[sideI]
					val invSigTwSide = ctx.invSigR6tw[sideI]
					for (m in 0 until mL) {
						val ro = m * 9
						val cosKn = (rTh[ro + 1] * rSh[ro + 1] + rTh[ro + 4] * rSh[ro + 4] + rTh[ro + 7] * rSh[ro + 7])
							.coerceIn(-1.0, 1.0)
						val phiKn = acos(cosKn)
						val gKn = (phiKn - 0.85) / 0.55
						swKnSide[m] = sqrt(exp(-0.5 * gKn * gKn)) * ctx.sqrtLowerW[m]
						// Propagate angular thigh-STA / hinge-obliquity variance (sigma_sta = 0.25 rad) into dw . rTh[:,2] ONLY;
						// STA-free longitudinal femur axis dw . rTh[:,1] stays at sigma_R6y = 0.45 rad/s.
						if (wThRaw != null && wShRaw != null) {
							val wo = m * 3
							val aTh = phiTh - ctx.cxAnk[m]
							val cTh = cos(aTh)
							val sTh = sin(aTh)
							val aSh = phiSh - ctx.czAnk[m]
							val cSh = cos(aSh)
							val sSh = sin(aSh)
							val dwx = (cTh * wThRaw[wo] + sTh * wThRaw[wo + 2]) - (cSh * wShRaw[wo] + sSh * wShRaw[wo + 2])
							val dwy = wThRaw[wo + 1] - wShRaw[wo + 1]
							val dwz = (-sTh * wThRaw[wo] + cTh * wThRaw[wo + 2]) - (-sSh * wShRaw[wo] + cSh * wShRaw[wo + 2])
							val dwNormSq = dwx * dwx + dwy * dwy + dwz * dwz
							invSigZSide[m] = 1.0 / sqrt(0.45 * 0.45 + (0.25 * 0.25) * dwNormSq)
						} else {
							invSigZSide[m] = 1.0 / 0.45
						}
						// Flexion-coupled thigh-STA variance in R6_tw (never disabling R6_tw)
						invSigTwSide[m] = 1.0 / sqrt(0.30 * 0.30 + (0.15 * phiKn) * (0.15 * phiKn))
					}
					val hasFoot = if (sideI == 0) ctx.hasFootL else ctx.hasFootR
					if (hasFoot) {
						val ftK = if (sideI == 0) SLOT_L_FOOT else SLOT_R_FOOT
						val rFt = ctx.rWL[ftK] ?: continue
						val swAnkSide = ctx.swAnk[sideI]
						for (m in 0 until mL) {
							val ro = m * 9
							val cosAnk = (rSh[ro + 1] * rFt[ro + 1] + rSh[ro + 4] * rFt[ro + 4] + rSh[ro + 7] * rFt[ro + 7])
								.coerceIn(-1.0, 1.0)
							val phiAnk = acos(cosAnk)
							val gAnk = (phiAnk - 0.35) / 0.35
							swAnkSide[m] = sqrt(exp(-0.5 * gAnk * gAnk)) * ctx.sqrtLowerW[m]
						}
					}
				}
			}
		}

		// 3) Frozen elbow-bend sin(theta_elbow) weights (wBendArms) for R4
		val iCh = slotPos[SLOT_CHEST]
		if (ctx.activeArms.isNotEmpty() && iCh >= 0) {
			val b = if (ctx.solveBones) xSrc else ctx.bonesFixedVec!!
			val lHead = b[0]
			val lNeck = b[1]
			val wSh = b[9]
			val dSh = b[10]
			val lUa = b[11]
			val phiCh = xSrc[layout.phiStart + iCh]
			for (aIdx in ctx.activeArms.indices) {
				val ad = ctx.activeArms[aIdx]
				val ma = ad.m
				val iUa = slotPos[ad.slot]
				if (iUa < 0) continue
				val phiUa = xSrc[layout.phiStart + iUa]
				evalDriftForSlot(ctx, iCh, ctx.bArms[aIdx], ma, xSrc, ctx.dpsiArmCh)
				evalDriftForSlot(ctx, iUa, ctx.bArms[aIdx], ma, xSrc, ctx.dpsiArmUa)
				val swArm = ctx.sqrtWArms[aIdx]
				val wBendOut = ctx.wBendArms[aIdx]
				val halfWSh = 0.5 * ad.sign * wSh
				for (m in 0 until ma) {
					IkMath.mat3Mul(ad.rtCh, m * 9, ctx.rRight, iCh * 9, ctx.mTmp1, 0)
					IkMath.rotYMat3(phiCh - ctx.dpsiArmCh[m], ctx.ryTmp, 0)
					IkMath.mat3Mul(ctx.ryTmp, 0, ctx.mTmp1, 0, ctx.mTmp2, 0)
					IkMath.mat3MulVec(ad.rHmd, m * 9, 0.0, -lNeck, lHead, ctx.v3Tmp, 0)
					val pnx = ad.pHmd[m * 3 + 0] + ctx.v3Tmp[0]
					val pny = ad.pHmd[m * 3 + 1] + ctx.v3Tmp[1]
					val pnz = ad.pHmd[m * 3 + 2] + ctx.v3Tmp[2]
					val pshx = pnx + halfWSh * ctx.mTmp2[0] - dSh * ctx.mTmp2[1]
					val pshy = pny + halfWSh * ctx.mTmp2[3] - dSh * ctx.mTmp2[4]
					val pshz = pnz + halfWSh * ctx.mTmp2[6] - dSh * ctx.mTmp2[7]

					IkMath.mat3Mul(ad.rtUa, m * 9, ctx.rRight, iUa * 9, ctx.mTmp1, 0)
					IkMath.rotYMat3(phiUa - ctx.dpsiArmUa[m], ctx.ryTmp, 0)
					IkMath.mat3Mul(ctx.ryTmp, 0, ctx.mTmp1, 0, ctx.mTmp2, 0)
					val vfx = ad.pHand[m * 3 + 0] - (pshx - lUa * ctx.mTmp2[1])
					val vfy = ad.pHand[m * 3 + 1] - (pshy - lUa * ctx.mTmp2[4])
					val vfz = ad.pHand[m * 3 + 2] - (pshz - lUa * ctx.mTmp2[7])
					val invFa = 1.0 / (sqrt(vfx * vfx + vfy * vfy + vfz * vfz) + 1e-9)
					val cosEl = (
						(-ctx.mTmp2[1]) *
							(vfx * invFa) +
							(-ctx.mTmp2[4]) *
							(vfy * invFa) +
							(-ctx.mTmp2[7]) *
							(vfz * invFa)
						).coerceIn(-1.0, 1.0)
					wBendOut[m] = sqrt(max(0.0, 1.0 - cosEl * cosEl)) * swArm[m]
				}
			}
		}
	}

	private fun evalHeadResiduals(
		ctx: MapSolveContext,
		lHead: Double,
		lNeck: Double,
		dataWeights: DoubleArray?,
		outRes: DoubleArray,
	) {
		val coresets = ctx.coresets
		val rLayout = ctx.rLayout
		val mH = ctx.mH
		for (m in 0 until mH) {
			IkMath.mat3MulVec(coresets.rHmdHead, m * 9, 0.0, -lNeck, lHead, ctx.v3Tmp, 0)
			ctx.pNeckH[m * 3 + 0] = coresets.pHmdHead[m * 3 + 0] + ctx.v3Tmp[0]
			ctx.pNeckH[m * 3 + 1] = coresets.pHmdHead[m * 3 + 1] + ctx.v3Tmp[1]
			ctx.pNeckH[m * 3 + 2] = coresets.pHmdHead[m * 3 + 2] + ctx.v3Tmp[2]
		}
		val invSig1 = 1.0 / 0.014
		for (grp in ctx.headEpGroups) {
			var sw = 0.0
			var mx = 0.0
			var my = 0.0
			var mz = 0.0
			for (idx in grp) {
				val w = coresets.headW[idx]
				sw += w
				mx += ctx.pNeckH[idx * 3 + 0] * w
				my += ctx.pNeckH[idx * 3 + 1] * w
				mz += ctx.pNeckH[idx * 3 + 2] * w
			}
			if (sw > 1e-6) {
				mx /= sw
				my /= sw
				mz /= sw
				for (idx in grp) {
					val scale = sqrt(coresets.headW[idx]) * invSig1
					val o = rLayout.r1Start + idx * 3
					outRes[o + 0] = (ctx.pNeckH[idx * 3 + 0] - mx) * scale
					outRes[o + 1] = (ctx.pNeckH[idx * 3 + 1] - my) * scale
					outRes[o + 2] = (ctx.pNeckH[idx * 3 + 2] - mz) * scale
				}
			} else {
				for (idx in grp) {
					val o = rLayout.r1Start + idx * 3
					outRes[o + 0] = 0.0
					outRes[o + 1] = 0.0
					outRes[o + 2] = 0.0
				}
			}
		}
		if (dataWeights != null) {
			for (i in rLayout.r1Start until rLayout.r1Start + rLayout.r1Len) outRes[i] *= dataWeights[i]
		}
	}

	private fun evalTorsoLegKinematicsResiduals(
		ctx: MapSolveContext,
		x: DoubleArray,
		lHead: Double,
		lNeck: Double,
		lSp: Double,
		dSpl: Double,
		lHip: Double,
		wHip: Double,
		lTh: Double,
		lTi: Double,
		hAnk: Double,
		yFloor: Double,
		w6t: Double,
		dataWeights: DoubleArray?,
		outRes: DoubleArray,
	) {
		val layout = ctx.layout
		val rLayout = ctx.rLayout
		val coresets = ctx.coresets
		val mL = ctx.mL
		for (i in 0 until ctx.k) {
			val slot = ctx.activeSlots[i]
			val dst = ctx.rWL[slot] ?: continue
			val rt = coresets.rtLower[slot] ?: continue
			evalDriftForSlot(ctx, i, ctx.bL, mL, x, ctx.dpsiLBuf)
			val phi = x[layout.phiStart + i]
			val rrOff = i * 9
			for (m in 0 until mL) {
				IkMath.mat3Mul(rt, m * 9, ctx.rRight, rrOff, ctx.mTmp1, 0)
				IkMath.rotYMat3(phi - ctx.dpsiLBuf[m], ctx.ryTmp, 0)
				IkMath.mat3Mul(ctx.ryTmp, 0, ctx.mTmp1, 0, dst, m * 9)
			}
		}

		// Null-guard optional torso slots for < 6T partial topologies
		val rCh = ctx.rWL[SLOT_CHEST]
		if (rCh == null) {
			outRes.fill(0.0, rLayout.r236Start, rLayout.r236Start + rLayout.r236Len)
			return
		}
		var ptr = rLayout.r236Start
		val rHp = ctx.rWL[SLOT_HIP]
		if (rHp != null) {
			val lChTot = 0.6154 * lSp + dSpl
			val lWa = 0.3846 * lSp - dSpl
			val rWaOpt = if (layout.hasWaist) ctx.rWL[SLOT_WAIST] else null
			val rWaSrc: DoubleArray
			if (rWaOpt != null) {
				rWaSrc = rWaOpt
			} else {
				for (m in 0 until mL) {
					slerpMat3(rHp, m * 9, rCh, m * 9, w6t, ctx.rWaL, m * 9, ctx.mTmp1, ctx.v3Tmp)
				}
				rWaSrc = ctx.rWaL
			}

			val rLtOpt = ctx.rWL[SLOT_L_TH]
			val rRtOpt = ctx.rWL[SLOT_R_TH]
			val rLsOpt = ctx.rWL[SLOT_L_SH]
			val rRsOpt = ctx.rWL[SLOT_R_SH]
			val damperGains = ctx.s1Init.lowerDamperGain
			for (m in 0 until mL) {
				val ro = m * 9
				val po = m * 3
				// AnalyticalSmoothSpine Sig28 curved-spine chord geometry damped by zero-phase 1.0 Hz FloorDamper (alpha_nk = 0.0)
				System.arraycopy(coresets.rHmdLower, ro, ctx.rHmdSpineTmp, 0, 9)
				System.arraycopy(rHp, ro, ctx.rSlSpineTmp, 0 * 9, 9)
				System.arraycopy(rWaSrc, ro, ctx.rSlSpineTmp, 1 * 9, 9)
				System.arraycopy(rCh, ro, ctx.rSlSpineTmp, 2 * 9, 9)
				if (rLtOpt != null) System.arraycopy(rLtOpt, ro, ctx.rSlSpineTmp, 3 * 9, 9) else System.arraycopy(rHp, ro, ctx.rSlSpineTmp, 3 * 9, 9)
				if (rRtOpt != null) System.arraycopy(rRtOpt, ro, ctx.rSlSpineTmp, 4 * 9, 9) else System.arraycopy(rHp, ro, ctx.rSlSpineTmp, 4 * 9, 9)
				if (rLsOpt != null) System.arraycopy(rLsOpt, ro, ctx.rSlSpineTmp, 5 * 9, 9) else System.arraycopy(rHp, ro, ctx.rSlSpineTmp, 5 * 9, 9)
				if (rRsOpt != null) System.arraycopy(rRsOpt, ro, ctx.rSlSpineTmp, 6 * 9, 9) else System.arraycopy(rHp, ro, ctx.rSlSpineTmp, 6 * 9, 9)
				AnalyticalSmoothSpine.computeRawDeltasRad(ctx.rHmdSpineTmp, ctx.rSlSpineTmp, ctx.spineOut4Tmp)
				val dg = damperGains[m]
				val dNk = ctx.spineOut4Tmp[0] * dg
				val dCh = ctx.spineOut4Tmp[2] * dg
				val dWa = ctx.spineOut4Tmp[3] * dg
				val cNk = cos(dNk)
				val sNk = sin(dNk)
				val cCh = cos(dCh)
				val sCh = sin(dCh)
				val cWa = cos(dWa)
				val sWa = sin(dWa)

				val nkY0 = ctx.rHmdSpineTmp[1] * cNk + ctx.rHmdSpineTmp[2] * sNk
				val nkY1 = ctx.rHmdSpineTmp[4] * cNk + ctx.rHmdSpineTmp[5] * sNk
				val nkY2 = ctx.rHmdSpineTmp[7] * cNk + ctx.rHmdSpineTmp[8] * sNk
				ctx.pNeckL[po + 0] = coresets.pHmdLower[po + 0] + lHead * ctx.rHmdSpineTmp[2] - lNeck * nkY0
				ctx.pNeckL[po + 1] = coresets.pHmdLower[po + 1] + lHead * ctx.rHmdSpineTmp[5] - lNeck * nkY1
				ctx.pNeckL[po + 2] = coresets.pHmdLower[po + 2] + lHead * ctx.rHmdSpineTmp[8] - lNeck * nkY2

				val chY0 = rCh[ro + 1] * cCh + rCh[ro + 2] * sCh
				val chY1 = rCh[ro + 4] * cCh + rCh[ro + 5] * sCh
				val chY2 = rCh[ro + 7] * cCh + rCh[ro + 8] * sCh
				val waY0 = rWaSrc[ro + 1] * cWa + rWaSrc[ro + 2] * sWa
				val waY1 = rWaSrc[ro + 4] * cWa + rWaSrc[ro + 5] * sWa
				val waY2 = rWaSrc[ro + 7] * cWa + rWaSrc[ro + 8] * sWa

				ctx.pHipL[po + 0] = ctx.pNeckL[po + 0] - lChTot * chY0 - lWa * waY0 - lHip * rHp[ro + 1]
				ctx.pHipL[po + 1] = ctx.pNeckL[po + 1] - lChTot * chY1 - lWa * waY1 - lHip * rHp[ro + 4]
				ctx.pHipL[po + 2] = ctx.pNeckL[po + 2] - lChTot * chY2 - lWa * waY2 - lHip * rHp[ro + 7]
			}

			for (sideI in 0 until 2) {
				val hasLeg = if (sideI == 0) ctx.hasLegL else ctx.hasLegR
				if (!hasLeg) continue
				ptr = evalSingleLegResiduals(ctx, x, sideI, rHp, wHip, lTh, lTi, hAnk, yFloor, ptr, outRes)
			}
			// R3 Floor height closure: R3_common only (exact Schur marginalization of collinear L-R thigh-STA)
			if (ctx.hasLegL && ctx.hasLegR) {
				for (m in 0 until mL) {
					val fL = ctx.r3FracL[m]
					val yBar = fL * ctx.pSoleYL[m] + (1.0 - fL) * ctx.pSoleYR[m]
					outRes[ptr++] = (yBar - yFloor) * (ctx.r3WeightCommon[m] * ctx.r3RollScale[m])
				}
			} else if (ctx.hasLegL) {
				for (m in 0 until mL) {
					outRes[ptr++] = (ctx.pSoleYL[m] - yFloor) * (ctx.sqrtWSpL[m] * ctx.r3RollScale[m])
				}
			} else if (ctx.hasLegR) {
				for (m in 0 until mL) {
					outRes[ptr++] = (ctx.pSoleYR[m] - yFloor) * (ctx.sqrtWSpR[m] * ctx.r3RollScale[m])
				}
			}
		}
		if (dataWeights != null) {
			for (i in rLayout.r236Start until rLayout.r236Start + rLayout.r236Len) outRes[i] *= dataWeights[i]
		}
	}

	private fun evalSingleLegResiduals(
		ctx: MapSolveContext,
		x: DoubleArray,
		sideI: Int,
		rHp: DoubleArray,
		wHip: Double,
		lTh: Double,
		lTi: Double,
		hAnk: Double,
		yFloor: Double,
		startPtr: Int,
		outRes: DoubleArray,
	): Int {
		val layout = ctx.layout
		val coresets = ctx.coresets
		val mL = ctx.mL
		val thK = if (sideI == 0) SLOT_L_TH else SLOT_R_TH
		val shK = if (sideI == 0) SLOT_L_SH else SLOT_R_SH
		val ftK = if (sideI == 0) SLOT_L_FOOT else SLOT_R_FOOT
		val signS = if (sideI == 0) -1.0 else +1.0
		val hasFoot = if (sideI == 0) ctx.hasFootL else ctx.hasFootR
		val expectedLen = (mL * 2) + (max(0, mL - 1) * 2) + (mL * 3) + (if (hasFoot) mL * 3 else 0)
		val pSoleSide = if (sideI == 0) ctx.pSoleYL else ctx.pSoleYR

		val rTh = ctx.rWL[thK]
		val rSh = ctx.rWL[shK]
		val wThRaw = coresets.wLower[thK]
		val wShRaw = coresets.wLower[shK]
		if (rTh == null || rSh == null || wThRaw == null || wShRaw == null) {
			pSoleSide.fill(yFloor)
			outRes.fill(0.0, startPtr, startPtr + expectedLen)
			return startPtr + expectedLen
		}

		var ptr = startPtr
		val halfW = 0.5 * signS * wHip
		for (m in 0 until mL) {
			val ro = m * 9
			val po = m * 3
			val hsx = ctx.pHipL[po + 0] + halfW * rHp[ro + 0]
			val hsy = ctx.pHipL[po + 1] + halfW * rHp[ro + 3]
			val hsz = ctx.pHipL[po + 2] + halfW * rHp[ro + 6]
			ctx.pxAnk[m] = hsx - lTh * rTh[ro + 1] - lTi * rSh[ro + 1]
			pSoleSide[m] = (hsy - lTh * rTh[ro + 4] - lTi * rSh[ro + 4]) - hAnk
			ctx.pzAnk[m] = hsz - lTh * rTh[ro + 7] - lTi * rSh[ro + 7]
		}

		// R2 Tridiagonal VarPro XZ residuals
		val fac = ctx.r2Fac[sideI]
		fac.solveXZ(ctx.pxAnk, ctx.pzAnk, ctx.cxAnk, ctx.czAnk, ctx.yxAnk, ctx.yzAnk)
		for (m in 0 until mL) {
			val sl = fac.sqrtLam[m]
			outRes[ptr++] = sl * (ctx.pxAnk[m] - ctx.cxAnk[m])
			outRes[ptr++] = sl * (ctx.pzAnk[m] - ctx.czAnk[m])
		}
		for (m in 0 until mL - 1) {
			val sk = fac.sqrtKap[m]
			outRes[ptr++] = sk * (ctx.cxAnk[m + 1] - ctx.cxAnk[m])
			outRes[ptr++] = sk * (ctx.czAnk[m + 1] - ctx.czAnk[m])
		}

		// R6 Mid-flexion knee hinge using frozen swKn weights
		val iTh = ctx.slotPos[thK]
		val iSh = ctx.slotPos[shK]
		val phiTh = x[layout.phiStart + iTh]
		val phiSh = x[layout.phiStart + iSh]
		evalDriftForSlot(ctx, iTh, ctx.bL, mL, x, ctx.cxAnk)
		evalDriftForSlot(ctx, iSh, ctx.bL, mL, x, ctx.czAnk)
		val swKnSide = ctx.swKn[sideI]
		val invSigZSide = ctx.invSigR6z[sideI]
		val invSigTwSide = ctx.invSigR6tw[sideI]
		val r6yOff = ptr
		val r6zOff = ptr + mL
		val r6twOff = ptr + 2 * mL
		val inv045 = 1.0 / 0.45
		for (m in 0 until mL) {
			val ro = m * 9
			val wo = m * 3
			val swK = swKnSide[m]
			val aTh = phiTh - ctx.cxAnk[m]
			val cTh = cos(aTh)
			val sTh = sin(aTh)
			val aSh = phiSh - ctx.czAnk[m]
			val cSh = cos(aSh)
			val sSh = sin(aSh)
			val dwx = (cTh * wThRaw[wo] + sTh * wThRaw[wo + 2]) - (cSh * wShRaw[wo] + sSh * wShRaw[wo + 2])
			val dwy = wThRaw[wo + 1] - wShRaw[wo + 1]
			val dwz = (-sTh * wThRaw[wo] + cTh * wThRaw[wo + 2]) - (-sSh * wShRaw[wo] + cSh * wShRaw[wo + 2])
			outRes[r6yOff + m] = (dwx * rTh[ro + 1] + dwy * rTh[ro + 4] + dwz * rTh[ro + 7]) * swK * inv045
			outRes[r6zOff + m] = (dwx * rTh[ro + 2] + dwy * rTh[ro + 5] + dwz * rTh[ro + 8]) * swK * invSigZSide[m]
			outRes[r6twOff + m] = if (coresets.lowerT[m] < ctx.firstSpliceBreakMap) {
				(rTh[ro + 0] * rSh[ro + 2] + rTh[ro + 3] * rSh[ro + 5] + rTh[ro + 6] * rSh[ro + 8]) * swK * invSigTwSide[m]
			} else {
				0.0
			}
		}
		ptr += 3 * mL

		// Optional 8T / 11T Foot Ankle Hinge using frozen swAnk weights
		if (hasFoot) {
			val rFt = ctx.rWL[ftK]
			val wFtRaw = coresets.wLower[ftK]
			if (rFt != null && wFtRaw != null) {
				val iFt = ctx.slotPos[ftK]
				val phiFt = x[layout.phiStart + iFt]
				evalDriftForSlot(ctx, iFt, ctx.bL, mL, x, ctx.yxAnk)
				val swAnkSide = ctx.swAnk[sideI]
				val fyOff = ptr
				val fzOff = ptr + mL
				val ftwOff = ptr + 2 * mL
				val inv065 = 1.0 / 0.65
				val inv040 = 1.0 / 0.40
				for (m in 0 until mL) {
					val ro = m * 9
					val wo = m * 3
					val swA = swAnkSide[m]
					val aSh = phiSh - ctx.czAnk[m]
					val cSh = cos(aSh)
					val sSh = sin(aSh)
					val aFt = phiFt - ctx.yxAnk[m]
					val cFt = cos(aFt)
					val sFt = sin(aFt)
					val dwx = (cSh * wShRaw[wo] + sSh * wShRaw[wo + 2]) - (cFt * wFtRaw[wo] + sFt * wFtRaw[wo + 2])
					val dwy = wShRaw[wo + 1] - wFtRaw[wo + 1]
					val dwz = (-sSh * wShRaw[wo] + cSh * wShRaw[wo + 2]) - (-sFt * wFtRaw[wo] + cFt * wFtRaw[wo + 2])
					outRes[fyOff + m] = (dwx * rSh[ro + 1] + dwy * rSh[ro + 4] + dwz * rSh[ro + 7]) * swA * inv065
					outRes[fzOff + m] = (dwx * rSh[ro + 2] + dwy * rSh[ro + 5] + dwz * rSh[ro + 8]) * swA * inv065
					outRes[ftwOff + m] = (rSh[ro + 0] * rFt[ro + 2] + rSh[ro + 3] * rFt[ro + 5] + rSh[ro + 6] * rFt[ro + 8]) * swA * inv040
				}
			} else {
				outRes.fill(0.0, ptr, ptr + 3 * mL)
			}
			ptr += 3 * mL
		}
		return ptr
	}

	private fun evalArmResiduals(
		ctx: MapSolveContext,
		x: DoubleArray,
		lHead: Double,
		lNeck: Double,
		wSh: Double,
		dSh: Double,
		lUa: Double,
		lLa: Double,
		dataWeights: DoubleArray?,
		outRes: DoubleArray,
	) {
		val layout = ctx.layout
		val rLayout = ctx.rLayout
		val iCh = ctx.slotPos[SLOT_CHEST]
		if (iCh < 0) {
			outRes.fill(0.0, rLayout.r4Start, rLayout.r4Start + rLayout.r4Len)
			return
		}
		val dEffCtrl = sqrt(
			(lLa + ctx.config.handOffsetZ) *
				(lLa + ctx.config.handOffsetZ) +
				ctx.config.handOffsetY *
				ctx.config.handOffsetY,
		)
		val phiCh = x[layout.phiStart + iCh]
		var ptr = rLayout.r4Start
		for (aIdx in ctx.activeArms.indices) {
			val ad = ctx.activeArms[aIdx]
			val ma = ad.m
			val iUa = ctx.slotPos[ad.slot]
			if (iUa < 0) {
				outRes.fill(0.0, ptr, ptr + 3 * ma)
				ptr += 3 * ma
				continue
			}
			val dEff = if (ad.usesWristPos) lLa else dEffCtrl
			val invSigDist = ctx.invSigArmDist[aIdx]
			val invSigOrth = ctx.invSigArmOrth[aIdx]
			val invSigFwd = ctx.invSigArmFwd[aIdx]
			val phiUa = x[layout.phiStart + iUa]
			evalDriftForSlot(ctx, iCh, ctx.bArms[aIdx], ma, x, ctx.dpsiArmCh)
			evalDriftForSlot(ctx, iUa, ctx.bArms[aIdx], ma, x, ctx.dpsiArmUa)
			val swArm = ctx.sqrtWArms[aIdx]
			val wBendArm = ctx.wBendArms[aIdx]
			val r4aOff = ptr
			val r4bOrthOff = ptr + ma
			val r4bFwdOff = ptr + 2 * ma
			val halfWSh = 0.5 * ad.sign * wSh
			for (m in 0 until ma) {
				IkMath.mat3Mul(ad.rtCh, m * 9, ctx.rRight, iCh * 9, ctx.mTmp1, 0)
				IkMath.rotYMat3(phiCh - ctx.dpsiArmCh[m], ctx.ryTmp, 0)
				IkMath.mat3Mul(ctx.ryTmp, 0, ctx.mTmp1, 0, ctx.mTmp2, 0) // R_ch_a

				IkMath.mat3MulVec(ad.rHmd, m * 9, 0.0, -lNeck, lHead, ctx.v3Tmp, 0)
				val pnx = ad.pHmd[m * 3 + 0] + ctx.v3Tmp[0]
				val pny = ad.pHmd[m * 3 + 1] + ctx.v3Tmp[1]
				val pnz = ad.pHmd[m * 3 + 2] + ctx.v3Tmp[2]
				val pshx = pnx + halfWSh * ctx.mTmp2[0] - dSh * ctx.mTmp2[1]
				val pshy = pny + halfWSh * ctx.mTmp2[3] - dSh * ctx.mTmp2[4]
				val pshz = pnz + halfWSh * ctx.mTmp2[6] - dSh * ctx.mTmp2[7]

				IkMath.mat3Mul(ad.rtUa, m * 9, ctx.rRight, iUa * 9, ctx.mTmp1, 0)
				IkMath.rotYMat3(phiUa - ctx.dpsiArmUa[m], ctx.ryTmp, 0)
				IkMath.mat3Mul(ctx.ryTmp, 0, ctx.mTmp1, 0, ctx.mTmp2, 0) // R_ua_a

				val pelx = pshx - lUa * ctx.mTmp2[1]
				val pely = pshy - lUa * ctx.mTmp2[4]
				val pelz = pshz - lUa * ctx.mTmp2[7]
				val vfx = ad.pHand[m * 3 + 0] - pelx
				val vfy = ad.pHand[m * 3 + 1] - pely
				val vfz = ad.pHand[m * 3 + 2] - pelz
				val faD = sqrt(vfx * vfx + vfy * vfy + vfz * vfz)
				outRes[r4aOff + m] = (faD - dEff) * (swArm[m] * invSigDist)
				val invFa = 1.0 / (faD + 1e-9)
				val fhx = vfx * invFa
				val fhy = vfy * invFa
				val fhz = vfz * invFa
				val wb = wBendArm[m]
				outRes[r4bOrthOff + m] = (ctx.mTmp2[0] * fhx + ctx.mTmp2[3] * fhy + ctx.mTmp2[6] * fhz) * (wb * invSigOrth)
				val fwdDot = (-ctx.mTmp2[2]) * fhx + (-ctx.mTmp2[5]) * fhy + (-ctx.mTmp2[8]) * fhz
				outRes[r4bFwdOff + m] = max(0.0, -fwdDot) * (wb * invSigFwd)
			}
			ptr += 3 * ma
		}
		if (dataWeights != null) {
			for (i in rLayout.r4Start until rLayout.r4Start + rLayout.r4Len) outRes[i] *= dataWeights[i]
		}
	}

	private fun evalSvfResiduals(
		ctx: MapSolveContext,
		x: DoubleArray,
		lHead: Double,
		lNeck: Double,
		wHip: Double,
		dataWeights: DoubleArray?,
		outRes: DoubleArray,
		stageMode: Int = STAGE_ALL,
	) {
		val layout = ctx.layout
		val rLayout = ctx.rLayout
		val coresets = ctx.coresets
		val mS = ctx.mS
		for (i in 0 until ctx.k) {
			val slot = ctx.activeSlots[i]
			if (stageMode == STAGE_ARM && (layout.armSvfSlotMask and (1 shl slot)) == 0) continue
			evalDriftForSlot(ctx, i, ctx.bS, mS, x, ctx.dpsiSBuf)
			val phi = x[layout.phiStart + i]
			val cArr = ctx.rySvfCos[i]
			val sArr = ctx.rySvfSin[i]
			for (m in 0 until mS) {
				val ang = phi - ctx.dpsiSBuf[m]
				cArr[m] = cos(ang)
				sArr[m] = sin(ang)
			}
		}
		if (stageMode != STAGE_ARM || layout.hasHmdArmSvfEdge) {
			for (m in 0 until mS) {
				IkMath.mat3MulVec(coresets.kHmdSvf, m * 9, 0.0, -lNeck, lHead, ctx.v3Tmp, 0)
				ctx.aHmdNeckS[m * 3 + 0] = coresets.aHmdSvf[m * 3 + 0] + ctx.v3Tmp[0]
				ctx.aHmdNeckS[m * 3 + 1] = coresets.aHmdSvf[m * 3 + 1] + ctx.v3Tmp[1]
				ctx.aHmdNeckS[m * 3 + 2] = coresets.aHmdSvf[m * 3 + 2] + ctx.v3Tmp[2]
			}
		}

		var ptr = rLayout.r5Start
		var uPtr = layout.uEdgesStart
		var uHpLthX = 0.0
		var uHpRthX = 0.0
		for (e in layout.svfEdges.indices) {
			val (pK, cK) = layout.svfEdges[e]
			val isArmEdge = layout.svfEdgeIsArm[e]
			val skipEdge = (stageMode == STAGE_BODY && isArmEdge) || (stageMode == STAGE_ARM && !isArmEdge)
			var upT0 = 0.0
			var upT1 = 0.0
			var upT2 = 0.0
			val ip = if (pK == SLOT_HMD) -1 else ctx.slotPos[pK]
			if (pK != SLOT_HMD) {
				val up0 = x[uPtr + 0]
				val up1 = x[uPtr + 1]
				val up2 = x[uPtr + 2]
				if (stageMode != STAGE_ARM) {
					if (pK == SLOT_HIP && cK == SLOT_L_TH) uHpLthX = up0
					if (pK == SLOT_HIP && cK == SLOT_R_TH) uHpRthX = up0
				}
				uPtr += 3
				if (!skipEdge) {
					IkMath.mat3MulVec(ctx.rRight, ip * 9, up0, up1, up2, ctx.v3Tmp, 0)
					upT0 = ctx.v3Tmp[0]
					upT1 = ctx.v3Tmp[1]
					upT2 = ctx.v3Tmp[2]
				}
			}
			val ic = ctx.slotPos[cK]
			val uc0 = x[uPtr + 0]
			val uc1 = x[uPtr + 1]
			val uc2 = x[uPtr + 2]
			uPtr += 3
			if (skipEdge) {
				outRes.fill(0.0, ptr, ptr + mS * 3)
				ptr += mS * 3
				continue
			}
			IkMath.mat3MulVec(ctx.rRight, ic * 9, uc0, uc1, uc2, ctx.v3Tmp, 0)
			val ucT0 = ctx.v3Tmp[0]
			val ucT1 = ctx.v3Tmp[1]
			val ucT2 = ctx.v3Tmp[2]

			val aC = coresets.aSvf[cK]
			val ktC = coresets.ktSvf[cK]
			if (aC == null || ktC == null) {
				outRes.fill(0.0, ptr, ptr + mS * 3)
				ptr += mS * 3
				continue
			}
			val cCos = ctx.rySvfCos[ic]
			val cSin = ctx.rySvfSin[ic]

			if (pK == SLOT_HMD) {
				for (m in 0 until mS) {
					val ao = m * 3
					val ko = m * 9
					val cr0 = aC[ao + 0] + ktC[ko + 0] * ucT0 + ktC[ko + 1] * ucT1 + ktC[ko + 2] * ucT2
					val cr1 = aC[ao + 1] + ktC[ko + 3] * ucT0 + ktC[ko + 4] * ucT1 + ktC[ko + 5] * ucT2
					val cr2 = aC[ao + 2] + ktC[ko + 6] * ucT0 + ktC[ko + 7] * ucT1 + ktC[ko + 8] * ucT2
					val cc = cCos[m]
					val cs = cSin[m]
					val ajc0 = cc * cr0 + cs * cr2
					val ajc2 = -cs * cr0 + cc * cr2
					val w = ctx.swS[m]
					outRes[ptr++] = (ctx.aHmdNeckS[ao + 0] - ajc0) * w
					outRes[ptr++] = (ctx.aHmdNeckS[ao + 1] - cr1) * w
					outRes[ptr++] = (ctx.aHmdNeckS[ao + 2] - ajc2) * w
				}
			} else {
				val aP = coresets.aSvf[pK]
				val ktP = coresets.ktSvf[pK]
				if (aP == null || ktP == null) {
					outRes.fill(0.0, ptr, ptr + mS * 3)
					ptr += mS * 3
					continue
				}
				val pCos = ctx.rySvfCos[ip]
				val pSin = ctx.rySvfSin[ip]
				for (m in 0 until mS) {
					val ao = m * 3
					val ko = m * 9
					val pr0 = aP[ao + 0] + ktP[ko + 0] * upT0 + ktP[ko + 1] * upT1 + ktP[ko + 2] * upT2
					val pr1 = aP[ao + 1] + ktP[ko + 3] * upT0 + ktP[ko + 4] * upT1 + ktP[ko + 5] * upT2
					val pr2 = aP[ao + 2] + ktP[ko + 6] * upT0 + ktP[ko + 7] * upT1 + ktP[ko + 8] * upT2
					val pc = pCos[m]
					val ps = pSin[m]
					val ajp0 = pc * pr0 + ps * pr2
					val ajp2 = -ps * pr0 + pc * pr2

					val cr0 = aC[ao + 0] + ktC[ko + 0] * ucT0 + ktC[ko + 1] * ucT1 + ktC[ko + 2] * ucT2
					val cr1 = aC[ao + 1] + ktC[ko + 3] * ucT0 + ktC[ko + 4] * ucT1 + ktC[ko + 5] * ucT2
					val cr2 = aC[ao + 2] + ktC[ko + 6] * ucT0 + ktC[ko + 7] * ucT1 + ktC[ko + 8] * ucT2
					val cc = cCos[m]
					val cs = cSin[m]
					val ajc0 = cc * cr0 + cs * cr2
					val ajc2 = -cs * cr0 + cc * cr2

					val w = ctx.swS[m]
					outRes[ptr++] = (ajp0 - ajc0) * w
					outRes[ptr++] = (pr1 - cr1) * w
					outRes[ptr++] = (ajp2 - ajc2) * w
				}
			}
		}
		if (ctx.hasHipWidthR5) {
			outRes[ptr++] = if (stageMode == STAGE_ARM) 0.0 else ((uHpRthX - uHpLthX) - wHip) / 0.10
		}
		if (dataWeights != null) {
			for (i in rLayout.r5Start until rLayout.r5Start + rLayout.r5Len) outRes[i] *= dataWeights[i]
		}
	}

	private fun evalTorsoPriorBlock(
		ctx: MapSolveContext,
		x: DoubleArray,
		refreshTorsoRwl: Boolean,
		startPtr: Int,
		outRes: DoubleArray,
	): Int {
		val nTorsoTwist = ctx.nTorsoTwistPairs
		val hasSagRoll = ctx.hasChestSagRoll
		val nCopl = ctx.nSpineCoplSlots
		if (nTorsoTwist == 0 && !hasSagRoll && nCopl == 0) return startPtr
		val layout = ctx.layout
		val coresets = ctx.coresets
		val mL = ctx.mL
		if (refreshTorsoRwl && mL > 0) {
			val torsoSlots = intArrayOf(SLOT_CHEST, SLOT_WAIST, SLOT_HIP)
			for (sl in torsoSlots) {
				val i = ctx.slotPos[sl]
				if (i < 0) continue
				val dst = ctx.rWL[sl] ?: continue
				val rt = coresets.rtLower[sl] ?: continue
				evalDriftForSlot(ctx, i, ctx.bL, mL, x, ctx.dpsiLBuf)
				val phi = x[layout.phiStart + i]
				val rrOff = i * 9
				for (m in 0 until mL) {
					IkMath.mat3Mul(rt, m * 9, ctx.rRight, rrOff, ctx.mTmp1, 0)
					IkMath.rotYMat3(phi - ctx.dpsiLBuf[m], ctx.ryTmp, 0)
					IkMath.mat3Mul(ctx.ryTmp, 0, ctx.mTmp1, 0, dst, m * 9)
				}
			}
		}

		var ptr = startPtr
		val rCh = ctx.rWL[SLOT_CHEST]
		val rHp = ctx.rWL[SLOT_HIP]
		val rWa = if (layout.hasWaist) ctx.rWL[SLOT_WAIST] else null

		// Non-redescending L2 anatomical spine axial-twist prior (strictly in H_prior, never in H_data)
		if (nTorsoTwist > 0) {
			if (rCh != null && rHp != null) {
				val twScale = (1.0 / 0.48) * ctx.twistNormInv
				if (nTorsoTwist == 2 && rWa != null) {
					for (m in 0 until mL) {
						val ro = m * 9
						val sinTw = rCh[ro + 0] * rWa[ro + 2] + rCh[ro + 3] * rWa[ro + 5] + rCh[ro + 6] * rWa[ro + 8]
						val cosTw = rCh[ro + 0] * rWa[ro + 0] + rCh[ro + 3] * rWa[ro + 3] + rCh[ro + 6] * rWa[ro + 6]
						val twChWa = if (sinTw * sinTw + cosTw * cosTw > 1e-12) atan2(sinTw, cosTw) else 0.0
						outRes[ptr++] = twChWa * (ctx.sqrtLowerW[m] * twScale)
					}
					for (m in 0 until mL) {
						val ro = m * 9
						val sinTw = rWa[ro + 0] * rHp[ro + 2] + rWa[ro + 3] * rHp[ro + 5] + rWa[ro + 6] * rHp[ro + 8]
						val cosTw = rWa[ro + 0] * rHp[ro + 0] + rWa[ro + 3] * rHp[ro + 3] + rWa[ro + 6] * rHp[ro + 6]
						val twWaHp = if (sinTw * sinTw + cosTw * cosTw > 1e-12) atan2(sinTw, cosTw) else 0.0
						outRes[ptr++] = twWaHp * (ctx.sqrtLowerW[m] * twScale)
					}
				} else {
					for (m in 0 until mL) {
						val ro = m * 9
						val sinTw = rCh[ro + 0] * rHp[ro + 2] + rCh[ro + 3] * rHp[ro + 5] + rCh[ro + 6] * rHp[ro + 8]
						val cosTw = rCh[ro + 0] * rHp[ro + 0] + rCh[ro + 3] * rHp[ro + 3] + rCh[ro + 6] * rHp[ro + 6]
						val twChHp = if (sinTw * sinTw + cosTw * cosTw > 1e-12) atan2(sinTw, cosTw) else 0.0
						outRes[ptr++] = twChHp * (ctx.sqrtLowerW[m] * twScale)
					}
				}
			} else {
				val nZero = nTorsoTwist * mL
				outRes.fill(0.0, ptr, ptr + nZero)
				ptr += nZero
			}
		}

		// Non-redescending spine sagittal-roll & coplanarity regularizer (strictly in H_prior, never in H_data)
		val rtCh0 = if (hasSagRoll || nCopl > 0) coresets.rtLower[SLOT_CHEST] else null
		if (hasSagRoll) {
			if (rCh != null && rtCh0 != null) {
				val sagScale = (1.0 / 0.065) * ctx.sagRollNormInv
				for (m in 0 until mL) {
					val ro = m * 9
					val c0 = rtCh0[ro + 4].coerceIn(-1.0, 1.0)
					val sinT0 = sqrt(max(0.0, 1.0 - c0 * c0))
					val gate = ((sinT0 - 0.18) / 0.18).coerceIn(0.0, 1.0)
					outRes[ptr++] = rCh[ro + 3] * (ctx.sqrtLowerW[m] * gate * sagScale)
				}
			} else {
				outRes.fill(0.0, ptr, ptr + mL)
				ptr += mL
			}
		}
		if (nCopl > 0) {
			val iCh = ctx.slotPos[SLOT_CHEST]
			if (iCh >= 0 && rtCh0 != null) {
				val invCoplSig = ctx.invCoplSig
				val phiCh = x[layout.phiStart + iCh]
				evalDriftForSlot(ctx, iCh, ctx.bL, mL, x, ctx.yxAnk)
				for (si in 0 until 2) {
					val sl = if (si == 0) SLOT_HIP else SLOT_WAIST
					val iSl = ctx.slotPos[sl]
					val activeSlot = if (si == 0) {
						iSl >= 0 && coresets.rtLower[SLOT_HIP] != null
					} else {
						layout.hasWaist && iSl >= 0 && coresets.rtLower[SLOT_WAIST] != null
					}
					if (!activeSlot) continue
					val rtSl0 = coresets.rtLower[sl]
					if (rtSl0 == null) {
						outRes.fill(0.0, ptr, ptr + 2 * mL)
						ptr += 2 * mL
						continue
					}
					val phiSl = x[layout.phiStart + iSl]
					evalDriftForSlot(ctx, iSl, ctx.bL, mL, x, ctx.yzAnk)
					val coplSc = invCoplSig * ctx.coplNormInv[si]
					// Evaluate spine coplanarity on pure slouchXZ-free R_y(phi - dpsi) * R_tilde(t) * e_y
					// to prevent standing pitch/roll slouchXZ from aliasing dz / sin(theta) into phi_HIP.
					for (m in 0 until mL) {
						val ro = m * 9
						val cCh0 = rtCh0[ro + 4].coerceIn(-1.0, 1.0)
						val sinCh0 = sqrt(max(0.0, 1.0 - cCh0 * cCh0))
						val cSl0 = rtSl0[ro + 4].coerceIn(-1.0, 1.0)
						val sinSl0 = sqrt(max(0.0, 1.0 - cSl0 * cSl0))
						val wCh = ((sinCh0 - 0.34) / 0.14).coerceIn(0.0, 1.0)
						val wSl = ((sinSl0 - 0.18) / 0.16).coerceIn(0.0, 1.0)
						val uCh0x = rtCh0[ro + 1]
						val uCh0z = rtCh0[ro + 7]
						val sinCh = hypot(uCh0x, uCh0z)
						val uSl0x = rtSl0[ro + 1]
						val uSl0z = rtSl0[ro + 7]
						val sinSl = hypot(uSl0x, uSl0z)
						if (sinCh <= 1e-6 || sinSl <= 1e-6 || wCh <= 0.0 || wSl <= 0.0) {
							outRes[ptr++] = 0.0
							outRes[ptr++] = 0.0
						} else {
							val aCh = phiCh - ctx.yxAnk[m]
							val cCh = cos(aCh)
							val sCh = sin(aCh)
							val uxCh = (cCh * uCh0x + sCh * uCh0z) / sinCh
							val uzCh = (-sCh * uCh0x + cCh * uCh0z) / sinCh
							val aSl = phiSl - ctx.yzAnk[m]
							val cSl = cos(aSl)
							val sSl = sin(aSl)
							val uxSl = (cSl * uSl0x + sSl * uSl0z) / sinSl
							val uzSl = (-sSl * uSl0x + cSl * uSl0z) / sinSl
							val sc = ctx.sqrtLowerW[m] * wCh * wSl * coplSc
							outRes[ptr++] = (uxSl - uxCh) * sc
							outRes[ptr++] = (uzSl - uzCh) * sc
						}
					}
				}
			} else {
				val nExtra = nCopl * 2 * mL
				outRes.fill(0.0, ptr, ptr + nExtra)
				ptr += nExtra
			}
		}
		return ptr
	}

	private fun evalBonePriorResiduals(
		ctx: MapSolveContext,
		b: DoubleArray,
		startPtr: Int,
		outRes: DoubleArray,
		stageMode: Int = STAGE_ALL,
	): Int {
		val layout = ctx.layout
		var ptr = startPtr
		val lHead = b[0]
		val lNeck = b[1]
		val lSp = b[2]
		val dSpl = b[3]
		val lHip = b[4]
		val wHip = b[5]
		val lTh = b[6]
		val lTi = b[7]
		val hAnk = b[8]
		val wSh = b[9]
		val dSh = b[10]
		val lUa = b[11]
		val lLa = b[12]
		val hEst = max(0.80, lNeck + lSp + lHip + lTh + lTi + hAnk)
		val sigDSpl = if (layout.hasWaist) 0.018 else 0.005
		val bf = ctx.fixedBonesRef
		val rawHeadInit = ctx.config.initialBoneLengthsM.getOrElse(BONE_HEAD) { 0.10 }
		val lHeadRef = (if (rawHeadInit.isFinite()) rawHeadInit else 0.10).coerceIn(0.02, 0.25)
		val sigHead = if (ctx.config.priorStatus == PhysicsProportionsCalibrator.ProportionsStatus.CALIBRATED) 0.020 else 0.08
		if (ctx.config.fixedBoneLengths && bf != null && ctx.useCalibratedFixedRatios) {
			val hFix = ctx.fixedHeightRef
			if (stageMode == STAGE_ARM) {
				outRes.fill(0.0, ptr, ptr + 11)
				ptr += 11
			} else {
				outRes[ptr++] = (hEst - hFix) / 0.45
				outRes[ptr++] = (lHead - lHeadRef) / sigHead
				outRes[ptr++] = (lNeck / hEst - bf[1] / hFix) / 0.015
				outRes[ptr++] = (lSp / hEst - bf[2] / hFix) / 0.042
				outRes[ptr++] = (dSpl - bf[3]) / sigDSpl
				outRes[ptr++] = (lHip / hEst - bf[4] / hFix) / 0.006
				outRes[ptr++] = (wHip / hEst - bf[5] / hFix) / 0.0095
				outRes[ptr++] = (lTh / hEst - bf[6] / hFix) / 0.028
				outRes[ptr++] = (lTi / hEst - bf[7] / hFix) / 0.028
				outRes[ptr++] = (hAnk / hEst - bf[8] / hFix) / 0.008
				outRes[ptr++] = (lTi / max(lTh, 0.15) - bf[7] / max(bf[6], 0.15)) / 0.060
			}
			if (stageMode == STAGE_BODY) {
				outRes.fill(0.0, ptr, ptr + 4)
				return ptr + 4
			}
			outRes[ptr++] = if (ctx.calibratedWShM.isFinite()) {
				(wSh - ctx.calibratedWShM) / 0.002
			} else {
				(wSh / hEst - bf[9] / hFix) / 0.015
			}
			outRes[ptr++] = (dSh / hEst - bf[10] / hFix) / 0.032
			outRes[ptr++] = (lUa / hEst - bf[11] / hFix) / 0.024
			outRes[ptr++] = (lLa / hEst - bf[12] / hFix) / 0.024
			return ptr
		}
		if (stageMode == STAGE_ARM) {
			outRes.fill(0.0, ptr, ptr + 11)
			ptr += 11
		} else {
			outRes[ptr++] = (hEst - 1.62) / 0.45
			outRes[ptr++] = (lHead - lHeadRef) / sigHead
			outRes[ptr++] = (lNeck / hEst - 0.055) / 0.015
			outRes[ptr++] = (lSp / hEst - 0.352) / 0.042
			outRes[ptr++] = dSpl / sigDSpl
			outRes[ptr++] = (lHip / hEst - 0.025) / 0.006
			outRes[ptr++] = (wHip / hEst - 0.1646) / 0.0095
			outRes[ptr++] = (lTh / hEst - 0.260) / 0.028
			outRes[ptr++] = (lTi / hEst - 0.260) / 0.028
			outRes[ptr++] = (hAnk / hEst - 0.0385) / 0.008
			outRes[ptr++] = (lTi / max(lTh, 0.15) - 1.00) / 0.060
		}
		if (stageMode == STAGE_BODY) {
			outRes.fill(0.0, ptr, ptr + 4)
			return ptr + 4
		}
		outRes[ptr++] = if (ctx.calibratedWShM.isFinite()) {
			(wSh - ctx.calibratedWShM) / 0.002
		} else {
			(wSh / hEst - 0.220) / 0.015
		}
		outRes[ptr++] = (dSh / hEst - 0.055) / 0.032
		outRes[ptr++] = (lUa / hEst - 0.195) / 0.024
		outRes[ptr++] = (lLa / hEst - 0.180) / 0.024
		return ptr
	}

	private fun evalPriorResiduals(
		ctx: MapSolveContext,
		x: DoubleArray,
		b: DoubleArray,
		refreshTorsoRwl: Boolean,
		outRes: DoubleArray,
		stageMode: Int = STAGE_ALL,
	) {
		val layout = ctx.layout
		val lNeck = b[1]
		val lSp = b[2]
		val lHip = b[4]
		val wHip = b[5]
		val lTh = b[6]
		val lTi = b[7]
		val hAnk = b[8]
		val wSh = b[9]
		val yFloor = x[layout.idxFloor]
		val psi0 = x[layout.idxPsi0]
		val w6t = x[layout.idxW6t]

		var ptr = ctx.nData
		if (ctx.solveBones) {
			ptr = evalBonePriorResiduals(ctx, b, ptr, outRes, stageMode)
		}

		// Floor-free primary solve: ultra-weak stabilizer centered strictly on kinematic yRefKin
		// (100% invariant to yFloorHint; zero non-convex pull-to-zero mixture or fold bifurcations).
		if (stageMode == STAGE_ARM) {
			outRes[ptr++] = 0.0
			outRes[ptr++] = 0.0
			outRes[ptr++] = 0.0
		} else {
			outRes[ptr++] = (yFloor - ctx.yRefKin) / 3.0
			val psi0Sigma = 1.50
			outRes[ptr++] = IkMath.wrapRad(psi0 - ctx.s1Init.psiBody0) / psi0Sigma
			outRes[ptr++] = (w6t - 0.68) / 0.045
		}

		// Stance yaw & tilt priors + weak phi anchor
		for (i in 0 until ctx.k) {
			val slot = ctx.activeSlots[i]
			val isArm = slot == SLOT_L_UA || slot == SLOT_R_UA
			val active = stageMode == STAGE_ALL || (stageMode == STAGE_ARM) == isArm
			outRes[ptr++] = if (active) IkMath.wrapRad(x[layout.dyStart + i]) / ctx.sigDyArr[i] else 0.0
		}
		for (i in 0 until ctx.k) {
			val slot = ctx.activeSlots[i]
			val isArm = slot == SLOT_L_UA || slot == SLOT_R_UA
			val active = stageMode == STAGE_ALL || (stageMode == STAGE_ARM) == isArm
			if (active) {
				outRes[ptr++] = x[layout.dxzStart + 2 * i] / ctx.sigDxArr[i]
				outRes[ptr++] = x[layout.dxzStart + 2 * i + 1] / ctx.sigDzArr[i]
			} else {
				outRes[ptr++] = 0.0
				outRes[ptr++] = 0.0
			}
		}
		for (i in 0 until ctx.k) {
			val slot = ctx.activeSlots[i]
			val isArm = slot == SLOT_L_UA || slot == SLOT_R_UA
			val active = stageMode == STAGE_ALL || (stageMode == STAGE_ARM) == isArm
			outRes[ptr++] = if (active) {
				IkMath.wrapRad(x[layout.phiStart + i] - ctx.s1Init.phiInit[slot]) / 2.5
			} else {
				0.0
			}
		}

		// Strap offset priors (pull toward uEdgePrior: uNomPriors or anatomical cold prior, never zero)
		val invUx = 1.0 / 0.07
		val invUy = 1.0 / 0.20
		val invUz = 1.0 / 0.09
		val uEdgePrior = ctx.uEdgePrior
		var uIdx = layout.uEdgesStart
		var uOff = 0
		for (e in layout.svfEdges.indices) {
			val pK = layout.svfEdges[e].first
			val active = stageMode == STAGE_ALL || (stageMode == STAGE_ARM) == layout.svfEdgeIsArm[e]
			if (pK != SLOT_HMD) {
				if (active) {
					outRes[ptr++] = (x[uIdx++] - uEdgePrior[uOff++]) * invUx
					outRes[ptr++] = (x[uIdx++] - uEdgePrior[uOff++]) * invUy
					outRes[ptr++] = (x[uIdx++] - uEdgePrior[uOff++]) * invUz
				} else {
					uIdx += 3
					uOff += 3
					outRes[ptr++] = 0.0
					outRes[ptr++] = 0.0
					outRes[ptr++] = 0.0
				}
			}
			if (active) {
				outRes[ptr++] = (x[uIdx++] - uEdgePrior[uOff++]) * invUx
				outRes[ptr++] = (x[uIdx++] - uEdgePrior[uOff++]) * invUy
				outRes[ptr++] = (x[uIdx++] - uEdgePrior[uOff++]) * invUz
			} else {
				uIdx += 3
				uOff += 3
				outRes[ptr++] = 0.0
				outRes[ptr++] = 0.0
				outRes[ptr++] = 0.0
			}
		}

		// R8: Physical MEMS yaw-drift prior: weak constant turn-on bias rate + tight 2nd-diff curvature
		// (emits exactly nKnots - 1 = nFreeK full-rank residuals per drift slot, preserving splice breaks).
		if (layout.enableDrift && ctx.nFreeK > 0) {
			val nKnots = layout.nKnots
			val nSeg = nKnots - 1
			val knotT = layout.knotT
			val driftDt = ctx.driftKnotDt
			val isBrk = ctx.driftIsBreak
			val invSigBias = ctx.driftInvSigBias
			val invQBi = ctx.driftInvQBi
			val invSigJump = ctx.driftInvSigJump
			for (dsi in 0 until layout.nDriftSlots) {
				val base = layout.driftStart + dsi * ctx.nFreeK
				val isArmDrift = layout.isArmParam[base]
				if ((stageMode == STAGE_BODY && isArmDrift) || (stageMode == STAGE_ARM && !isArmDrift)) {
					outRes.fill(0.0, ptr, ptr + nSeg)
					ptr += nSeg
					continue
				}
				ctx.fullDriftC.fill(0.0)
				for (c in 0 until ctx.nFreeK) ctx.fullDriftC[ctx.freeCols[c]] = x[base + c]
				var j = 0
				while (j < nSeg) {
					if (isBrk[j]) {
						outRes[ptr++] = (ctx.fullDriftC[j + 1] - ctx.fullDriftC[j]) * invSigJump
						j++
					} else {
						val segStart = j
						while (j < nSeg && !isBrk[j]) j++
						val segEnd = j
						val segDur = max(knotT[segEnd] - knotT[segStart], 1.0)
						val zRate = ((ctx.fullDriftC[segEnd] - ctx.fullDriftC[segStart]) / segDur) * invSigBias
						outRes[ptr++] = if (ctx.r8UsePseudoHuber) {
							pseudoHuberResidual(zRate, ctx.r8PseudoHuberD)
						} else {
							studentT1Residual(zRate, 1.0)
						}
						for (kSeg in segStart until segEnd - 1) {
							val rCur = (ctx.fullDriftC[kSeg + 1] - ctx.fullDriftC[kSeg]) / driftDt[kSeg]
							val rNext = (ctx.fullDriftC[kSeg + 2] - ctx.fullDriftC[kSeg + 1]) / driftDt[kSeg + 1]
							val dtMid = max(0.5 * (driftDt[kSeg] + driftDt[kSeg + 1]), 1.0)
							outRes[ptr++] = (rNext - rCur) * invQBi / sqrt(dtMid)
						}
					}
				}
			}
		}

		if (stageMode == STAGE_ARM) {
			outRes.fill(0.0, ptr, ctx.nTot)
			return
		}

		// Continuous torso and leg standing-yaw coherence priors in fixedBoneLengths Auto-Mount
		for (pair in ctx.torsoDyCohPairs) {
			outRes[ptr++] = IkMath.wrapRad(x[layout.dyStart + pair[0]] - x[layout.dyStart + pair[1]]) / 0.12
		}
		if (ctx.legDyCohSlots.isNotEmpty()) {
			val iHpCoh = ctx.slotPos[SLOT_HIP]
			val dyHp = if (iHpCoh >= 0) x[layout.dyStart + iHpCoh] else 0.0
			for (iLeg in ctx.legDyCohSlots) {
				outRes[ptr++] = IkMath.wrapRad(x[layout.dyStart + iLeg] - dyHp) / 0.15
			}
		}
		evalTorsoPriorBlock(ctx, x, refreshTorsoRwl, ptr, outRes)
	}

	private fun evalResiduals(
		ctx: MapSolveContext,
		x: DoubleArray,
		dataWeights: DoubleArray?,
		chainMask: Int,
		outRes: DoubleArray,
		stageMode: Int = STAGE_ALL,
	) {
		val layout = ctx.layout
		val rLayout = ctx.rLayout
		val b = if (ctx.solveBones) x else ctx.bonesFixedVec!!
		val effMask = when (stageMode) {
			STAGE_BODY -> {
				if ((chainMask and BIT_R4) != 0 && rLayout.r4Len > 0) {
					outRes.fill(0.0, rLayout.r4Start, rLayout.r4Start + rLayout.r4Len)
				}
				chainMask and BIT_R4.inv()
			}

			STAGE_ARM -> {
				if ((chainMask and BIT_R1) != 0 && rLayout.r1Len > 0) {
					outRes.fill(0.0, rLayout.r1Start, rLayout.r1Start + rLayout.r1Len)
				}
				if ((chainMask and BIT_R236) != 0 && rLayout.r236Len > 0) {
					outRes.fill(0.0, rLayout.r236Start, rLayout.r236Start + rLayout.r236Len)
				}
				chainMask and (BIT_R4 or BIT_R5 or BIT_PRIOR)
			}

			else -> chainMask
		}
		val needRRightForTorsoPrior = stageMode != STAGE_ARM &&
			(effMask and BIT_PRIOR) != 0 &&
			(ctx.nTorsoTwistPairs > 0 || ctx.hasChestSagRoll || ctx.nSpineCoplSlots > 0) &&
			((effMask and BIT_R236) == 0 || rLayout.r236Len == 0)
		if ((effMask and (BIT_R236 or BIT_R4 or BIT_R5)) != 0 || needRRightForTorsoPrior) {
			computeSlotRRight(ctx, x)
		}
		if ((effMask and BIT_R1) != 0 && rLayout.r1Len > 0) {
			evalHeadResiduals(ctx, b[0], b[1], dataWeights, outRes)
		}
		if ((effMask and BIT_R236) != 0 && rLayout.r236Len > 0) {
			evalTorsoLegKinematicsResiduals(
				ctx = ctx,
				x = x,
				lHead = b[0],
				lNeck = b[1],
				lSp = b[2],
				dSpl = b[3],
				lHip = b[4],
				wHip = b[5],
				lTh = b[6],
				lTi = b[7],
				hAnk = b[8],
				yFloor = x[layout.idxFloor],
				w6t = x[layout.idxW6t],
				dataWeights = dataWeights,
				outRes = outRes,
			)
		}
		if ((effMask and BIT_R4) != 0 && rLayout.r4Len > 0) {
			evalArmResiduals(ctx, x, b[0], b[1], b[9], b[10], b[11], b[12], dataWeights, outRes)
		}
		if ((effMask and BIT_R5) != 0 && rLayout.r5Len > 0) {
			evalSvfResiduals(ctx, x, b[0], b[1], b[5], dataWeights, outRes, stageMode)
		}
		if ((effMask and BIT_PRIOR) != 0) {
			evalPriorResiduals(ctx, x, b, refreshTorsoRwl = needRRightForTorsoPrior, outRes = outRes, stageMode = stageMode)
		}
	}

	private fun evalMapObjective(r: DoubleArray, nTot: Int, huberK: Double): Double {
		var cost = 0.0
		if (huberK > 0.0) {
			val k2 = huberK * huberK
			for (i in 0 until nTot) {
				val v = r[i]
				val z = v * v
				cost += if (z <= k2) 0.5 * z else huberK * abs(v) - 0.5 * k2
			}
		} else {
			for (i in 0 until nTot) {
				val v = r[i]
				cost += 0.5 * v * v
			}
		}
		return cost
	}

	private fun computeForwardJacobianAndNormalEq(
		ctx: MapSolveContext,
		x: DoubleArray,
		dataWeights: DoubleArray?,
		huberK: Double,
		stageMode: Int = STAGE_ALL,
	) {
		val layout = ctx.layout
		val pDim = ctx.pDim
		val nTot = ctx.nTot
		val r0 = ctx.r0
		val rPert = ctx.rPert
		val wLoss = ctx.wLoss
		val jColMajor = ctx.jColMajor
		val blockStarts = ctx.blockStarts
		val blockLens = ctx.blockLens
		val blockBits = ctx.blockBits
		val stageBlockMask = when (stageMode) {
			STAGE_BODY -> BIT_R1 or BIT_R236 or BIT_R5 or BIT_PRIOR
			STAGE_ARM -> BIT_R4 or BIT_R5 or BIT_PRIOR
			else -> BIT_ALL
		}

		if (huberK > 0.0) {
			for (i in 0 until nTot) {
				val av = abs(r0[i])
				wLoss[i] = if (av <= huberK) 1.0 else huberK / av
			}
		} else {
			wLoss.fill(1.0)
		}

		// Block-sparse forward-difference Jacobian (bit-exact with paramMask and stageMode)
		for (j in 0 until pDim) {
			if ((stageMode == STAGE_BODY && layout.isArmParam[j]) ||
				(stageMode == STAGE_ARM && !layout.isArmParam[j])
			) {
				continue
			}
			val xj = x[j]
			val baseEps = if ((ctx.solveBones && j < 13) || j == layout.idxFloor) 1e-6 else 1e-5
			var hStep = baseEps * max(1.0, abs(xj))
			if (xj + hStep > ctx.ub[j]) hStep = -hStep
			val xNext = (xj + hStep).coerceIn(ctx.lb[j], ctx.ub[j])
			val actualH = xNext - xj
			val colOff = j * nTot
			val maskJ = layout.paramMask[j] and stageBlockMask
			if (abs(actualH) < 1e-12) {
				for (b in 0 until 5) {
					if ((maskJ and blockBits[b]) != 0 && blockLens[b] > 0) {
						jColMajor.fill(0.0, colOff + blockStarts[b], colOff + blockStarts[b] + blockLens[b])
					}
				}
				continue
			}
			x[j] = xNext
			evalResiduals(ctx, x, dataWeights, maskJ, rPert, stageMode)
			x[j] = xj
			val invH = 1.0 / actualH
			for (b in 0 until 5) {
				if ((maskJ and blockBits[b]) != 0) {
					val st = blockStarts[b]
					val en = st + blockLens[b]
					for (i in st until en) {
						jColMajor[colOff + i] = (rPert[i] - r0[i]) * invH
					}
				}
			}
		}

		// Accumulate H = J^T W J and g = J^T W r0 over active block intersections
		val hMat = ctx.hMat
		val gVec = ctx.gVec
		hMat.fill(0.0)
		gVec.fill(0.0)
		for (a in 0 until pDim) {
			if ((stageMode == STAGE_BODY && layout.isArmParam[a]) ||
				(stageMode == STAGE_ARM && !layout.isArmParam[a])
			) {
				continue
			}
			val maskA = layout.paramMask[a] and stageBlockMask
			val offA = a * nTot
			var ga = 0.0
			for (b in 0 until 5) {
				if ((maskA and blockBits[b]) != 0) {
					val st = blockStarts[b]
					val en = st + blockLens[b]
					for (i in st until en) ga += jColMajor[offA + i] * wLoss[i] * r0[i]
				}
			}
			gVec[a] = ga
			for (c in a until pDim) {
				if ((stageMode == STAGE_BODY && layout.isArmParam[c]) ||
					(stageMode == STAGE_ARM && !layout.isArmParam[c])
				) {
					continue
				}
				val shared = maskA and layout.paramMask[c]
				if (shared == 0) continue
				val offC = c * nTot
				var s = 0.0
				for (b in 0 until 5) {
					if ((shared and blockBits[b]) != 0) {
						val st = blockStarts[b]
						val en = st + blockLens[b]
						for (i in st until en) s += jColMajor[offA + i] * wLoss[i] * jColMajor[offC + i]
					}
				}
				hMat[a * pDim + c] = s
				hMat[c * pDim + a] = s
			}
		}
	}

	private fun runBoxLm(
		ctx: MapSolveContext,
		xInit: DoubleArray,
		dataWeights: DoubleArray?,
		huberK: Double,
		maxIter: Int,
		ftol: Double,
		xtol: Double,
		stageMode: Int = STAGE_ALL,
	): DoubleArray {
		val layout = ctx.layout
		val pDim = ctx.pDim
		val nTot = ctx.nTot
		val lb = ctx.lb
		val ub = ctx.ub
		val x = DoubleArray(pDim)
		for (j in 0 until pDim) {
			val frozenByStage = (stageMode == STAGE_BODY && layout.isArmParam[j]) ||
				(stageMode == STAGE_ARM && !layout.isArmParam[j])
			x[j] = if (frozenByStage) xInit[j] else xInit[j].coerceIn(lb[j], ub[j])
		}
		evalResiduals(ctx, x, dataWeights, BIT_ALL, ctx.r0, stageMode)
		var f0 = evalMapObjective(ctx.r0, nTot, huberK)
		var lam = 1e-3

		for (iter in 0 until maxIter) {
			ctx.config.pacer?.maybeYield(0L)
			ctx.totalLmIters++
			computeForwardJacobianAndNormalEq(ctx, x, dataWeights, huberK, stageMode)

			var maxProjGrad = 0.0
			for (j in 0 until pDim) {
				val frozenByStage = (stageMode == STAGE_BODY && layout.isArmParam[j]) ||
					(stageMode == STAGE_ARM && !layout.isArmParam[j])
				if (frozenByStage) {
					ctx.dScale[j] = 1.0
					ctx.fixedParam[j] = true
					continue
				}
				ctx.dScale[j] = max(1e-3, sqrt(max(0.0, ctx.hMat[j * pDim + j])))
				val atLb = x[j] <= lb[j] + 1e-12 && ctx.gVec[j] > 0.0
				val atUb = x[j] >= ub[j] - 1e-12 && ctx.gVec[j] < 0.0
				ctx.fixedParam[j] = atLb || atUb
				if (!ctx.fixedParam[j]) {
					val ag = abs(ctx.gVec[j])
					if (ag > maxProjGrad) maxProjGrad = ag
				}
			}
			if (maxProjGrad < 1e-9) break

			var accepted = false
			for (tryIdx in 0 until 14) {
				System.arraycopy(ctx.hMat, 0, ctx.aMat, 0, pDim * pDim)
				for (j in 0 until pDim) {
					if (ctx.fixedParam[j]) {
						for (c in 0 until pDim) {
							ctx.aMat[j * pDim + c] = 0.0
							ctx.aMat[c * pDim + j] = 0.0
						}
						ctx.aMat[j * pDim + j] = 1.0
						ctx.rhsVec[j] = 0.0
					} else {
						ctx.aMat[j * pDim + j] += lam * ctx.dScale[j] * ctx.dScale[j] + 1e-10
						ctx.rhsVec[j] = -ctx.gVec[j]
					}
				}
				val okChol = IkMath.solveSpdCholeskyInPlace(
					pDim,
					ctx.aMat,
					ctx.rhsVec,
					ctx.dxVec,
					ctx.lMat,
					regEps = 1e-12,
					strictSpd = true,
				)
				if (!okChol) {
					lam = min(1e8, max(lam * 10.0, 1e-4))
					continue
				}
				var maxStep = 0.0
				var maxX = 1.0
				for (j in 0 until pDim) {
					val xt = if (ctx.fixedParam[j]) x[j] else (x[j] + ctx.dxVec[j]).coerceIn(lb[j], ub[j])
					ctx.xTrial[j] = xt
					ctx.sStep[j] = xt - x[j]
					val asv = abs(ctx.sStep[j])
					if (asv > maxStep) maxStep = asv
					val axv = abs(x[j])
					if (axv > maxX) maxX = axv
				}
				if (maxStep < 1e-13) break

				evalResiduals(ctx, ctx.xTrial, dataWeights, BIT_ALL, ctx.rTrial, stageMode)
				val fTrial = evalMapObjective(ctx.rTrial, nTot, huberK)
				if (fTrial.isFinite() && fTrial < f0) {
					val actRed = f0 - fTrial
					var predLin = 0.0
					var predQuad = 0.0
					for (a in 0 until pDim) {
						predLin += ctx.gVec[a] * ctx.sStep[a]
						var hs = 0.0
						val aOff = a * pDim
						for (c in 0 until pDim) hs += ctx.hMat[aOff + c] * ctx.sStep[c]
						predQuad += ctx.sStep[a] * hs
					}
					val predRed = -(predLin + 0.5 * predQuad)
					val rho = if (predRed > 1e-15) actRed / predRed else 1.0
					System.arraycopy(ctx.xTrial, 0, x, 0, pDim)
					System.arraycopy(ctx.rTrial, 0, ctx.r0, 0, nTot)
					f0 = fTrial
					if (rho > 0.75) {
						lam = max(1e-7, lam * 0.3)
					} else if (rho < 0.25) {
						lam = min(1e7, lam * 2.0)
					}
					accepted = true
					if (actRed <= ftol * max(1.0, f0) && maxStep <= xtol * maxX) {
						return x
					}
					break
				} else {
					lam = min(1e8, max(lam * 5.0, 1e-4))
					if (lam >= 1e8) break
				}
			}
			if (!accepted) break
		}
		return x
	}

	private fun runCauchyIrls(
		ctx: MapSolveContext,
		xStart: DoubleArray,
		nOuter: Int,
		stageMode: Int = STAGE_ALL,
		baseWIrls: DoubleArray? = null,
	): IrlsResult {
		val layout = ctx.layout
		val rLayout = ctx.rLayout
		val rowActive = BooleanArray(ctx.nData)
		when (stageMode) {
			STAGE_ALL -> rowActive.fill(true)

			STAGE_BODY -> {
				if (rLayout.r4Start > 0) rowActive.fill(true, 0, rLayout.r4Start)
				var p5 = rLayout.r5Start
				for (e in layout.svfEdges.indices) {
					val next = p5 + ctx.mS * 3
					if (!layout.svfEdgeIsArm[e]) rowActive.fill(true, p5, next)
					p5 = next
				}
				if (ctx.hasHipWidthR5 && p5 < ctx.nData) rowActive[p5] = true
			}

			STAGE_ARM -> {
				if (rLayout.r4Len > 0) rowActive.fill(true, rLayout.r4Start, rLayout.r4Start + rLayout.r4Len)
				var p5 = rLayout.r5Start
				for (e in layout.svfEdges.indices) {
					val next = p5 + ctx.mS * 3
					if (layout.svfEdgeIsArm[e]) rowActive.fill(true, p5, next)
					p5 = next
				}
			}
		}

		var xCur = DoubleArray(ctx.pDim)
		for (j in 0 until ctx.pDim) {
			val frozenByStage = (stageMode == STAGE_BODY && layout.isArmParam[j]) ||
				(stageMode == STAGE_ARM && !layout.isArmParam[j])
			xCur[j] = if (frozenByStage) xStart[j] else xStart[j].coerceIn(ctx.lb[j] + 1e-9, ctx.ub[j] - 1e-9)
		}
		updateFrozenWeights(ctx, xCur, updateR3Roll = (stageMode != STAGE_ARM), updateArmsOnly = (stageMode == STAGE_ARM))
		evalResiduals(ctx, xCur, dataWeights = null, chainMask = BIT_ALL, outRes = ctx.r0, stageMode = stageMode)
		val wIrls = if (baseWIrls != null) {
			baseWIrls.copyOf()
		} else {
			DoubleArray(ctx.nData).also { it.fill(1.0) }
		}
		for (i in 0 until ctx.nData) {
			if (rowActive[i]) {
				val ar = abs(ctx.r0[i])
				wIrls[i] = if (ar <= 2.0) 1.0 else sqrt(2.0 / max(ar, 1e-12))
			}
		}
		for (it in 0 until nOuter) {
			xCur = runBoxLm(
				ctx = ctx,
				xInit = xCur,
				dataWeights = wIrls,
				huberK = 0.0,
				maxIter = if (it < nOuter - 1) 25 else 35,
				ftol = 1e-6,
				xtol = 1e-6,
				stageMode = stageMode,
			)
			updateFrozenWeights(ctx, xCur, updateR3Roll = (stageMode != STAGE_ARM), updateArmsOnly = (stageMode == STAGE_ARM))
			evalResiduals(ctx, xCur, dataWeights = null, chainMask = BIT_ALL, outRes = ctx.r0, stageMode = stageMode)
			for (i in 0 until ctx.nData) {
				if (rowActive[i]) {
					val u = ctx.r0[i] / 2.5
					wIrls[i] = 1.0 / sqrt(1.0 + u * u)
				}
			}
		}
		evalResiduals(ctx, xCur, dataWeights = null, chainMask = BIT_ALL, outRes = ctx.r0, stageMode = stageMode)
		val c = 2.5
		var costData = 0.0
		for (i in 0 until ctx.nData) {
			val u = ctx.r0[i] / c
			costData += 0.5 * c * c * ln1p(u * u)
		}
		var costPrior = 0.0
		for (i in ctx.nData until ctx.nTot) {
			val v = ctx.r0[i]
			costPrior += 0.5 * v * v
		}
		return IrlsResult(xCur, costData + costPrior, wIrls)
	}

	private fun runStage3Arms(
		ctx: MapSolveContext,
		xBodyOpt: DoubleArray,
		wIrlsBody: DoubleArray,
	): IrlsResult {
		if (ctx.layout.pA == 0) return IrlsResult(xBodyOpt, 0.0, wIrlsBody)
		updateFrozenWeights(ctx, xBodyOpt, updateR3Roll = false, updateArmsOnly = true)
		val xArmHuber = runBoxLm(
			ctx = ctx,
			xInit = xBodyOpt,
			dataWeights = null,
			huberK = 2.0,
			maxIter = 35,
			ftol = 1e-5,
			xtol = 1e-5,
			stageMode = STAGE_ARM,
		)
		return runCauchyIrls(ctx, xArmHuber, nOuter = 3, stageMode = STAGE_ARM, baseWIrls = wIrlsBody)
	}

	private fun runStage3FloorFree(ctx: MapSolveContext): Stage3Result {
		// Stage 3A: Grounded body + legs solve with zero arm-chain feedback
		val xFree0 = makeMapX0(ctx, ctx.yRefKin)
		updateFrozenWeights(ctx, xFree0, updateR3Roll = false)
		evalResiduals(ctx, xFree0, dataWeights = null, chainMask = BIT_R236, outRes = ctx.r0, stageMode = STAGE_BODY)
		val footSlideOldCm = computeFootSlideCm(
			ctx.r0,
			ctx.rLayout,
			ctx.mL,
			ctx.hasLegL,
			ctx.hasLegR,
			ctx.hasFootL,
			ctx.hasFootR,
			ctx.r2Fac,
		)
		val xBodyHuber = runBoxLm(
			ctx = ctx,
			xInit = xFree0,
			dataWeights = null,
			huberK = 2.0,
			maxIter = 45,
			ftol = 1e-5,
			xtol = 1e-5,
			stageMode = STAGE_BODY,
		)
		val bodyIrls = runCauchyIrls(ctx, xBodyHuber, nOuter = 3, stageMode = STAGE_BODY)
		// Stage 3B: Floating arms conditioned on frozen Stage 3A body
		val finalIrls = runStage3Arms(ctx, bodyIrls.x, bodyIrls.wIrls)
		val rawFloorOffsetM = finalIrls.x[ctx.layout.idxFloor] - ctx.yFloorHint
		val floorBranch = if (ctx.config.fixedBoneLengths) "fixed_bones_automount" else "floor_free"
		return Stage3Result(
			xOpt = finalIrls.x,
			wIrlsOpt = finalIrls.wIrls,
			floorBranch = floorBranch,
			rawFloorOffsetM = rawFloorOffsetM,
			footSlideOldCm = footSlideOldCm,
		)
	}

	private fun computeArmBentElbowOk(ctx: MapSolveContext, xOpt: DoubleArray): Boolean {
		val layout = ctx.layout
		val iChF = ctx.slotPos[SLOT_CHEST]
		if (ctx.activeArms.isEmpty() || ctx.rLayout.r4Len <= 0 || iChF < 0) return false
		computeSlotRRight(ctx, xOpt)
		val bF = if (ctx.solveBones) xOpt else ctx.bonesFixedVec!!
		val lHeadF = bF[0]
		val lNeckF = bF[1]
		val wShF = bF[9]
		val dShF = bF[10]
		val lUaF = bF[11]
		val phiChF = xOpt[layout.phiStart + iChF]
		var totalArmBalls = 0
		var bentCount = 0
		var g00 = 0.0
		var g01 = 0.0
		var g11 = 0.0
		var anyArmExcited = false

		for (aIdx in ctx.activeArms.indices) {
			val ad = ctx.activeArms[aIdx]
			val ma = ad.m
			val iUa = ctx.slotPos[ad.slot]
			if (iUa < 0) continue
			val phiUa = xOpt[layout.phiStart + iUa]
			evalDriftForSlot(ctx, iChF, ctx.bArms[aIdx], ma, xOpt, ctx.dpsiArmCh)
			evalDriftForSlot(ctx, iUa, ctx.bArms[aIdx], ma, xOpt, ctx.dpsiArmUa)
			val halfWSh = 0.5 * ad.sign * wShF
			var mux = 0.0
			var muy = 0.0
			var muz = 0.0
			var mpx = 0.0
			var mpy = 0.0
			var mpz = 0.0
			val rUaYArr = DoubleArray(ma * 3)
			for (m in 0 until ma) {
				IkMath.mat3Mul(ad.rtCh, m * 9, ctx.rRight, iChF * 9, ctx.mTmp1, 0)
				IkMath.rotYMat3(phiChF - ctx.dpsiArmCh[m], ctx.ryTmp, 0)
				IkMath.mat3Mul(ctx.ryTmp, 0, ctx.mTmp1, 0, ctx.mTmp2, 0)
				IkMath.mat3MulVec(ad.rHmd, m * 9, 0.0, -lNeckF, lHeadF, ctx.v3Tmp, 0)
				val pnx = ad.pHmd[m * 3 + 0] + ctx.v3Tmp[0]
				val pny = ad.pHmd[m * 3 + 1] + ctx.v3Tmp[1]
				val pnz = ad.pHmd[m * 3 + 2] + ctx.v3Tmp[2]
				val pshx = pnx + halfWSh * ctx.mTmp2[0] - dShF * ctx.mTmp2[1]
				val pshy = pny + halfWSh * ctx.mTmp2[3] - dShF * ctx.mTmp2[4]
				val pshz = pnz + halfWSh * ctx.mTmp2[6] - dShF * ctx.mTmp2[7]

				IkMath.mat3Mul(ad.rtUa, m * 9, ctx.rRight, iUa * 9, ctx.mTmp1, 0)
				IkMath.rotYMat3(phiUa - ctx.dpsiArmUa[m], ctx.ryTmp, 0)
				IkMath.mat3Mul(ctx.ryTmp, 0, ctx.mTmp1, 0, ctx.mTmp2, 0)
				val ux = ctx.mTmp2[1]
				val uy = ctx.mTmp2[4]
				val uz = ctx.mTmp2[7]
				rUaYArr[m * 3 + 0] = ux
				rUaYArr[m * 3 + 1] = uy
				rUaYArr[m * 3 + 2] = uz
				mux += ux
				muy += uy
				muz += uz
				val hx = ad.pHand[m * 3 + 0]
				val hy = ad.pHand[m * 3 + 1]
				val hz = ad.pHand[m * 3 + 2]
				mpx += hx
				mpy += hy
				mpz += hz

				val vfx = hx - (pshx - lUaF * ux)
				val vfy = hy - (pshy - lUaF * uy)
				val vfz = hz - (pshz - lUaF * uz)
				val faD = sqrt(vfx * vfx + vfy * vfy + vfz * vfz).coerceAtLeast(1e-6)
				val dotUa = (vfx * ux + vfy * uy + vfz * uz) / faD
				val flexDeg = acos((-dotUa).coerceIn(-1.0, 1.0)) * IkDefaults.RAD_TO_DEG
				if (flexDeg in 65.0..135.0) bentCount++
				val j0 = dotUa * 100.0
				val j1 = -100.0
				g00 += j0 * j0
				g01 += j0 * j1
				g11 += j1 * j1
				totalArmBalls++
			}
			if (ma >= 8) {
				val invMa = 1.0 / ma.toDouble()
				mux *= invMa
				muy *= invMa
				muz *= invMa
				mpx *= invMa
				mpy *= invMa
				mpz *= invMa
				val muN = sqrt(mux * mux + muy * muy + muz * muz).coerceAtLeast(1e-6)
				val nx = mux / muN
				val ny = muy / muN
				val nz = muz / muN
				val angs = DoubleArray(ma)
				var pVar = 0.0
				for (m in 0 until ma) {
					val ux = rUaYArr[m * 3 + 0]
					val uy = rUaYArr[m * 3 + 1]
					val uz = rUaYArr[m * 3 + 2]
					angs[m] = acos((ux * nx + uy * ny + uz * nz).coerceIn(-1.0, 1.0)) * IkDefaults.RAD_TO_DEG
					val dx = ad.pHand[m * 3 + 0] - mpx
					val dy = ad.pHand[m * 3 + 1] - mpy
					val dz = ad.pHand[m * 3 + 2] - mpz
					pVar += dx * dx + dy * dy + dz * dz
				}
				angs.sort()
				val ang95 = angs[((ma - 1) * 95) / 100]
				val posStdM = sqrt(pVar * invMa)
				if (ang95 >= 20.0 && posStdM >= 0.05) anyArmExcited = true
			}
		}
		if (totalArmBalls < 12 || !anyArmExcited) return false
		val invT = 1.0 / totalArmBalls.toDouble()
		val m00 = g00 * invT
		val m01 = g01 * invT
		val m11 = g11 * invT
		val tr = m00 + m11
		val df = m00 - m11
		val disc = sqrt(max(0.0, df * df + 4.0 * m01 * m01))
		val sv0 = sqrt(max(0.0, 0.5 * (tr + disc)))
		val sv1 = sqrt(max(0.0, 0.5 * (tr - disc)))
		val cond = if (sv1 > 1e-6) sv0 / sv1 else 999.0
		val reqBent = max(8, ceil(0.10 * totalArmBalls).toInt())
		return bentCount >= reqBent && sv1 >= 12.0 && cond <= 12.0
	}

	private fun accSeriesDispAndAutocorr(
		r0: DoubleArray,
		offset: Int,
		nSteps: Int,
		nCh: Int,
		acc4: DoubleArray, // [denom, num1, num2, activeCount]
	) {
		if (nSteps <= 0 || nCh <= 0) return
		for (t in 0 until nSteps) {
			val base = offset + t * nCh
			for (ch in 0 until nCh) {
				val v = r0[base + ch]
				if (abs(v) > 1e-9) acc4[3] += 1.0
				acc4[0] += v * v
				if (t >= 1) acc4[1] += v * r0[base - nCh + ch]
				if (t >= 2) acc4[2] += v * r0[base - 2 * nCh + ch]
			}
		}
	}

	private fun computeEpisodeDofScale(
		ep: IntArray,
		nEp: Int,
		weights: DoubleArray,
		mL: Int,
	): Double {
		if (mL <= 1 || nEp < 2) return 1.0 // stationary single-episode capture: zero penalty
		val epW = DoubleArray(nEp)
		var sumW = 0.0
		for (m in 0 until mL) {
			val wm = weights[m]
			epW[ep[m]] += wm
			sumW += wm
		}
		if (sumW <= 1e-12) return 1.0
		var sumW2 = 0.0
		for (e in 0 until nEp) sumW2 += epW[e] * epW[e]
		val gEff = (sumW * sumW) / max(sumW2, 1e-18)
		if (gEff < 1.5) return 1.0 // dominant single bout with minor stray transition
		val dfEff = max(1.0, gEff - 1.0)
		val dofScale = gEff / dfEff // exact G / (G - 1)
		val tQuantSq = 1.0 + 1.5 / dfEff + 0.87 / (dfEff * dfEff) // exact 68.3% Student-t^2
		return (dofScale * tQuantSq).coerceIn(1.0, 8.0)
	}

	private fun computeBlockDispersionAndAutocorr(
		ctx: MapSolveContext,
		includeR2EpisodeDof: Boolean = true,
	): DoubleArray {
		val r0 = ctx.r0
		val rLayout = ctx.rLayout
		val dofRatio = ctx.nData.toDouble() / max(1, ctx.nData - ctx.pDim).toDouble()
		// [0]=R1, [1]=R2_L, [2]=R2_R, [3]=R6_Foot, [4]=R3_common, [5]=R4, [6]=R5
		val inflate = DoubleArray(7)
		inflate.fill(1.0)
		val acc = DoubleArray(4) // [denom, num1, num2, activeCount]

		// Block 0: R1 head-neck (mH x 3 interleaved)
		if (rLayout.r1Len > 0) {
			acc.fill(0.0)
			accSeriesDispAndAutocorr(r0, rLayout.r1Start, ctx.mH, 3, acc)
			inflate[0] = finalizeBlockInflate(acc, rLayout.r1Len, dofRatio)
		}

		// Blocks 1..4: R2_L, R2_R, R6_Foot, R3_common split dispersion
		if (rLayout.r236Len > 0) {
			val mL = ctx.mL
			val mDiff = max(0, mL - 1)
			val accR2L = DoubleArray(4)
			val accR2R = DoubleArray(4)
			val accR6 = DoubleArray(4)
			val accR3 = DoubleArray(4)
			var lenR2L = 0
			var lenR2R = 0
			var lenR6 = 0
			var lenR3 = 0
			var ptr = rLayout.r236Start
			for (sideI in 0 until 2) {
				val hasLeg = if (sideI == 0) ctx.hasLegL else ctx.hasLegR
				if (!hasLeg) continue
				val hasFoot = if (sideI == 0) ctx.hasFootL else ctx.hasFootR
				val accR2Side = if (sideI == 0) accR2L else accR2R
				accSeriesDispAndAutocorr(r0, ptr, mL, 2, accR2Side)
				ptr += mL * 2
				accSeriesDispAndAutocorr(r0, ptr, mDiff, 2, accR2Side)
				ptr += mDiff * 2
				if (sideI == 0) lenR2L += mL * 2 + mDiff * 2 else lenR2R += mL * 2 + mDiff * 2
				accSeriesDispAndAutocorr(r0, ptr, mL, 1, accR6) // R6y
				ptr += mL
				accSeriesDispAndAutocorr(r0, ptr, mL, 1, accR6) // R6z
				ptr += mL
				accSeriesDispAndAutocorr(r0, ptr, mL, 1, accR6) // R6tw
				ptr += mL
				lenR6 += mL * 3
				if (hasFoot) {
					for (c in 0 until 3) {
						accSeriesDispAndAutocorr(r0, ptr, mL, 1, accR6)
						ptr += mL
					}
					lenR6 += mL * 3
				}
			}
			if (ctx.hasLegL || ctx.hasLegR) {
				accSeriesDispAndAutocorr(r0, ptr, mL, 1, accR3) // R3_common
				ptr += mL
				lenR3 += mL
			}
			val wBuf = DoubleArray(mL)
			if (lenR2L > 0) {
				val baseL = finalizeBlockInflate(accR2L, lenR2L, dofRatio)
				for (m in 0 until mL) wBuf[m] = ctx.coresets.lowerW[m] * ctx.coresets.lowerSpL[m]
				val epScaleL = if (includeR2EpisodeDof) computeEpisodeDofScale(ctx.epR2L, ctx.nEpR2L, wBuf, mL) else 1.0
				inflate[1] = (baseL * epScaleL).coerceIn(1.0, 12.0)
			}
			if (lenR2R > 0) {
				val baseR = finalizeBlockInflate(accR2R, lenR2R, dofRatio)
				for (m in 0 until mL) wBuf[m] = ctx.coresets.lowerW[m] * ctx.coresets.lowerSpR[m]
				val epScaleR = if (includeR2EpisodeDof) computeEpisodeDofScale(ctx.epR2R, ctx.nEpR2R, wBuf, mL) else 1.0
				inflate[2] = (baseR * epScaleR).coerceIn(1.0, 12.0)
			}
			if (lenR6 > 0) {
				inflate[3] = finalizeBlockInflate(accR6, lenR6, dofRatio)
			}
			if (lenR3 > 0) {
				inflate[4] = finalizeBlockInflate(accR3, lenR3, dofRatio)
			}
		}

		// Block 5: R4 arms (per active arm: dist, orth, fwd each mA x 1)
		if (rLayout.r4Len > 0) {
			acc.fill(0.0)
			var ptr = rLayout.r4Start
			for (ad in ctx.activeArms) {
				val ma = ad.m
				for (c in 0 until 3) {
					accSeriesDispAndAutocorr(r0, ptr, ma, 1, acc)
					ptr += ma
				}
			}
			inflate[5] = finalizeBlockInflate(acc, rLayout.r4Len, dofRatio)
		}

		// Block 6: R5 zpSVF4 fallback summary (per-edge curvature & inflate computed below)
		if (rLayout.r5Len > 0) {
			acc.fill(0.0)
			val mS = ctx.mS
			var ptr = rLayout.r5Start
			for (e in ctx.layout.svfEdges.indices) {
				accSeriesDispAndAutocorr(r0, ptr, mS, 3, acc)
				ptr += mS * 3
			}
			if (ctx.hasHipWidthR5 && ptr < rLayout.r5Start + rLayout.r5Len) {
				val v = r0[ptr]
				if (abs(v) > 1e-9) acc[3] += 1.0
				acc[0] += v * v
			}
			inflate[6] = finalizeBlockInflate(acc, rLayout.r5Len, dofRatio)
		}
		return inflate
	}

	private fun finalizeBlockInflate(acc4: DoubleArray, lenB: Int, dofRatio: Double): Double {
		if (lenB <= 0) return 1.0
		val denom = acc4[0]
		val nEffRows = max(1.0, acc4[3])
		val msB = denom / nEffRows
		val rho1 = acc4[1] / (denom + 1e-12)
		val rho2 = acc4[2] / (denom + 1e-12)
		val bartlett = (1.0 + 2.0 * ((2.0 / 3.0) * max(0.0, rho1) + (1.0 / 3.0) * max(0.0, rho2))).coerceIn(1.0, 4.0)
		return max(1.0, msB * dofRatio * bartlett).coerceIn(1.0, 12.0)
	}

	// Exact nonlinear curvature ratio kappa_e = max(0, crossE_e) / selfE_e and per-edge Newey-West
	// dispersion inflation for R5 (zpSVF4) edges. In 0.5*||R_y(phi_p)*a_p - R_y(phi_c)*a_c||^2,
	// Gauss-Newton J^T J uses self-energy ||a_c||^2 (inflating curvature from uncorrelated noise!),
	// whereas exact 2nd derivative curvature is the cross-energy a_p . a_c.
	private fun computeSvfEdgeCurvatureAndInflate(
		ctx: MapSolveContext,
		xEval: DoubleArray,
		wIrlsEval: DoubleArray,
		outKappa: DoubleArray,
		outInflate: DoubleArray,
	) {
		val layout = ctx.layout
		val rLayout = ctx.rLayout
		val coresets = ctx.coresets
		val mS = ctx.mS
		val nEdges = layout.svfEdges.size
		if (nEdges == 0 || mS <= 0 || rLayout.r5Len <= 0) return

		computeSlotRRight(ctx, xEval)
		for (i in 0 until ctx.k) {
			evalDriftForSlot(ctx, i, ctx.bS, mS, xEval, ctx.dpsiSBuf)
			val phi = xEval[layout.phiStart + i]
			val cc = ctx.rySvfCos[i]
			val ss = ctx.rySvfSin[i]
			for (m in 0 until mS) {
				val ang = phi - ctx.dpsiSBuf[m]
				cc[m] = cos(ang)
				ss[m] = sin(ang)
			}
		}
		val b = if (ctx.solveBones) xEval else ctx.bonesFixedVec!!
		val lHead = b[0]
		val lNeck = b[1]
		for (m in 0 until mS) {
			IkMath.mat3MulVec(coresets.kHmdSvf, m * 9, 0.0, -lNeck, lHead, ctx.v3Tmp, 0)
			ctx.aHmdNeckS[m * 3 + 0] = coresets.aHmdSvf[m * 3 + 0] + ctx.v3Tmp[0]
			ctx.aHmdNeckS[m * 3 + 1] = coresets.aHmdSvf[m * 3 + 1] + ctx.v3Tmp[1]
			ctx.aHmdNeckS[m * 3 + 2] = coresets.aHmdSvf[m * 3 + 2] + ctx.v3Tmp[2]
		}

		val dofRatio = ctx.nData.toDouble() / max(1, ctx.nData - ctx.pDim).toDouble()
		val acc = DoubleArray(4)
		var uPtr = layout.uEdgesStart
		var rPtr = rLayout.r5Start
		for (e in 0 until nEdges) {
			val (pK, cK) = layout.svfEdges[e]
			var upT0 = 0.0
			var upT1 = 0.0
			var upT2 = 0.0
			val ip = if (pK == SLOT_HMD) -1 else ctx.slotPos[pK]
			if (pK != SLOT_HMD) {
				IkMath.mat3MulVec(ctx.rRight, ip * 9, xEval[uPtr], xEval[uPtr + 1], xEval[uPtr + 2], ctx.v3Tmp, 0)
				upT0 = ctx.v3Tmp[0]
				upT1 = ctx.v3Tmp[1]
				upT2 = ctx.v3Tmp[2]
				uPtr += 3
			}
			val ic = ctx.slotPos[cK]
			IkMath.mat3MulVec(ctx.rRight, ic * 9, xEval[uPtr], xEval[uPtr + 1], xEval[uPtr + 2], ctx.v3Tmp, 0)
			val ucT0 = ctx.v3Tmp[0]
			val ucT1 = ctx.v3Tmp[1]
			val ucT2 = ctx.v3Tmp[2]
			uPtr += 3

			acc.fill(0.0)
			accSeriesDispAndAutocorr(ctx.r0, rPtr, mS, 3, acc)
			outInflate[e] = finalizeBlockInflate(acc, mS * 3, dofRatio)

			val aC = coresets.aSvf[cK]
			val ktC = coresets.ktSvf[cK]
			val aP = if (pK == SLOT_HMD) null else coresets.aSvf[pK]
			val ktP = if (pK == SLOT_HMD) null else coresets.ktSvf[pK]
			if (aC == null || ktC == null || (pK != SLOT_HMD && (aP == null || ktP == null))) {
				outKappa[e] = 0.0
				rPtr += mS * 3
				continue
			}
			val cCos = ctx.rySvfCos[ic]
			val cSin = ctx.rySvfSin[ic]
			val pCos = if (ip >= 0) ctx.rySvfCos[ip] else null
			val pSin = if (ip >= 0) ctx.rySvfSin[ip] else null

			var crossE = 0.0
			var selfP = 0.0
			var selfC = 0.0
			for (m in 0 until mS) {
				val ao = m * 3
				val ko = m * 9
				val w = ctx.swS[m]
				val wx = w * wIrlsEval[rPtr + m * 3 + 0]
				val wz = w * wIrlsEval[rPtr + m * 3 + 2]
				val wx2 = wx * wx
				val wz2 = wz * wz

				val cr0 = aC[ao + 0] + ktC[ko + 0] * ucT0 + ktC[ko + 1] * ucT1 + ktC[ko + 2] * ucT2
				val cr2 = aC[ao + 2] + ktC[ko + 6] * ucT0 + ktC[ko + 7] * ucT1 + ktC[ko + 8] * ucT2
				val cc = cCos[m]
				val cs = cSin[m]
				val ajc0 = cc * cr0 + cs * cr2
				val ajc2 = -cs * cr0 + cc * cr2

				val ajp0: Double
				val ajp2: Double
				if (pK == SLOT_HMD) {
					ajp0 = ctx.aHmdNeckS[ao + 0]
					ajp2 = ctx.aHmdNeckS[ao + 2]
				} else {
					val pr0 = aP!![ao + 0] + ktP!![ko + 0] * upT0 + ktP[ko + 1] * upT1 + ktP[ko + 2] * upT2
					val pr2 = aP[ao + 2] + ktP[ko + 6] * upT0 + ktP[ko + 7] * upT1 + ktP[ko + 8] * upT2
					val pc = pCos!![m]
					val ps = pSin!![m]
					ajp0 = pc * pr0 + ps * pr2
					ajp2 = -ps * pr0 + pc * pr2
				}
				crossE += wx2 * (ajp0 * ajc0) + wz2 * (ajp2 * ajc2)
				selfP += wx2 * (ajp0 * ajp0) + wz2 * (ajp2 * ajp2)
				selfC += wx2 * (ajc0 * ajc0) + wz2 * (ajc2 * ajc2)
			}
			val selfMean = 0.5 * (selfP + selfC)
			outKappa[e] = if (selfMean > 1e-9) (max(0.0, crossE) / selfMean).coerceIn(0.0, 1.0) else 0.0
			rPtr += mS * 3
		}
	}

	private class Stage4Dispersion(
		val blockInflate: DoubleArray,
		val blockInflateLl: DoubleArray,
		val svfEdgeKappa: DoubleArray,
		val svfEdgeInflate: DoubleArray,
	)

	private fun dotColRange(
		jColMajor: DoubleArray,
		offA: Int,
		offC: Int,
		st: Int,
		en: Int,
	): Double {
		var s = 0.0
		for (i in st until en) s += jColMajor[offA + i] * jColMajor[offC + i]
		return s
	}

	private fun accR236SubBlockDots(
		ctx: MapSolveContext,
		jColMajor: DoubleArray,
		offA: Int,
		offC: Int,
		blockInflate: DoubleArray,
		outSd2: DoubleArray,
	) {
		val mL = ctx.mL
		val r2Len = mL * 2 + max(0, mL - 1) * 2
		var ptr = ctx.rLayout.r236Start
		var sd = 0.0
		var sdDisp = 0.0
		if (ctx.hasLegL) {
			val sR2L = dotColRange(jColMajor, offA, offC, ptr, ptr + r2Len)
			sd += sR2L
			sdDisp += blockInflate[1] * sR2L
			ptr += r2Len
			val r6LenL = mL * 3 + (if (ctx.hasFootL) mL * 3 else 0)
			val sR6L = dotColRange(jColMajor, offA, offC, ptr, ptr + r6LenL)
			sd += sR6L
			sdDisp += blockInflate[3] * sR6L
			ptr += r6LenL
		}
		if (ctx.hasLegR) {
			val sR2R = dotColRange(jColMajor, offA, offC, ptr, ptr + r2Len)
			sd += sR2R
			sdDisp += blockInflate[2] * sR2R
			ptr += r2Len
			val r6LenR = mL * 3 + (if (ctx.hasFootR) mL * 3 else 0)
			val sR6R = dotColRange(jColMajor, offA, offC, ptr, ptr + r6LenR)
			sd += sR6R
			sdDisp += blockInflate[3] * sR6R
			ptr += r6LenR
		}
		if (ctx.hasLegL || ctx.hasLegR) {
			val sR3 = dotColRange(jColMajor, offA, offC, ptr, ptr + mL)
			sd += sR3
			sdDisp += blockInflate[4] * sR3
		}
		outSd2[0] = sd
		outSd2[1] = sdDisp
	}

	private fun accumulateDecoupledHessians(
		ctx: MapSolveContext,
		disp: Stage4Dispersion,
		hDataBB: DoubleArray,
		hDataDispBB: DoubleArray,
		hPriorBB: DoubleArray,
		hDataAA: DoubleArray,
		hDataDispAA: DoubleArray,
		hPriorAA: DoubleArray,
		hTotAB: DoubleArray,
		hPriorAB: DoubleArray,
	) {
		val layout = ctx.layout
		val pB = layout.pB
		val pA = layout.pA
		val bodyIdx = layout.bodyIdx
		val armIdx = layout.armIdx
		val nData = ctx.nData
		val nTot = ctx.nTot
		val mS = ctx.mS
		val nSvfEdges = layout.svfEdges.size
		val blockStarts = ctx.blockStarts
		val blockLens = ctx.blockLens
		val jCol = ctx.jColMajor
		val blockInflate = disp.blockInflate
		val svfEdgeKappa = disp.svfEdgeKappa
		val svfEdgeInflate = disp.svfEdgeInflate
		val armBonePriorStart = if (ctx.solveBones) nData + 11 else nTot
		val armBonePriorEnd = if (ctx.solveBones) nData + 15 else nTot
		val dot2 = DoubleArray(2)

		// 1) Body-Body blocks (zero R4, zero arm R5, zero arm-bone priors)
		for (bi in 0 until pB) {
			val a = bodyIdx[bi]
			val maskA = layout.paramMask[a]
			val offA = a * nTot
			for (ci in bi until pB) {
				val c = bodyIdx[ci]
				val shared = maskA and layout.paramMask[c]
				if (shared == 0) continue
				val offC = c * nTot
				var sd = 0.0
				var sdDisp = 0.0
				if ((shared and BIT_R1) != 0 && blockLens[0] > 0) {
					val sb = dotColRange(jCol, offA, offC, blockStarts[0], blockStarts[0] + blockLens[0])
					sd += sb
					sdDisp += blockInflate[0] * sb
				}
				if ((shared and BIT_R236) != 0 && blockLens[1] > 0) {
					accR236SubBlockDots(ctx, jCol, offA, offC, blockInflate, dot2)
					sd += dot2[0]
					sdDisp += dot2[1]
				}
				if ((shared and BIT_R5) != 0 && blockLens[3] > 0) {
					val st = blockStarts[3]
					val en = st + blockLens[3]
					if (nSvfEdges > 0 && mS > 0) {
						for (e in 0 until nSvfEdges) {
							if (layout.svfEdgeIsArm[e]) continue
							val eSt = st + e * mS * 3
							val se = dotColRange(jCol, offA, offC, eSt, eSt + mS * 3)
							sd += svfEdgeKappa[e] * se
							sdDisp += svfEdgeInflate[e] * se
						}
					}
					if (ctx.hasHipWidthR5) {
						val hwIdx = st + nSvfEdges * mS * 3
						if (hwIdx < en) {
							val shw = jCol[offA + hwIdx] * jCol[offC + hwIdx]
							sd += shw
							sdDisp += shw
						}
					}
				}
				hDataBB[bi * pB + ci] = sd
				hDataBB[ci * pB + bi] = sd
				hDataDispBB[bi * pB + ci] = sdDisp
				hDataDispBB[ci * pB + bi] = sdDisp
				if ((shared and BIT_PRIOR) != 0) {
					var sp = dotColRange(jCol, offA, offC, nData, armBonePriorStart)
					if (armBonePriorEnd < nTot) sp += dotColRange(jCol, offA, offC, armBonePriorEnd, nTot)
					hPriorBB[bi * pB + ci] = sp
					hPriorBB[ci * pB + bi] = sp
				}
			}
		}

		// 2) Arm-Arm blocks (R4 + arm R5 + arm priors)
		for (ai in 0 until pA) {
			val a = armIdx[ai]
			val maskA = layout.paramMask[a]
			val offA = a * nTot
			for (ci in ai until pA) {
				val c = armIdx[ci]
				val shared = maskA and layout.paramMask[c]
				if (shared == 0) continue
				val offC = c * nTot
				var sd = 0.0
				var sdDisp = 0.0
				if ((shared and BIT_R4) != 0 && blockLens[2] > 0) {
					val sb = dotColRange(jCol, offA, offC, blockStarts[2], blockStarts[2] + blockLens[2])
					sd += sb
					sdDisp += blockInflate[5] * sb
				}
				if ((shared and BIT_R5) != 0 && blockLens[3] > 0 && nSvfEdges > 0 && mS > 0) {
					val st = blockStarts[3]
					for (e in 0 until nSvfEdges) {
						if (!layout.svfEdgeIsArm[e]) continue
						val eSt = st + e * mS * 3
						val se = dotColRange(jCol, offA, offC, eSt, eSt + mS * 3)
						sd += svfEdgeKappa[e] * se
						sdDisp += svfEdgeInflate[e] * se
					}
				}
				hDataAA[ai * pA + ci] = sd
				hDataAA[ci * pA + ai] = sd
				hDataDispAA[ai * pA + ci] = sdDisp
				hDataDispAA[ci * pA + ai] = sdDisp
				if ((shared and BIT_PRIOR) != 0) {
					val sp = dotColRange(jCol, offA, offC, nData, nTot)
					hPriorAA[ai * pA + ci] = sp
					hPriorAA[ci * pA + ai] = sp
				}
			}
		}

		// 3) Arm-Body cross-Hessian H_AB (pA x pB)
		for (ai in 0 until pA) {
			val a = armIdx[ai]
			val maskA = layout.paramMask[a]
			val offA = a * nTot
			for (bi in 0 until pB) {
				val c = bodyIdx[bi]
				val shared = maskA and layout.paramMask[c]
				if (shared == 0) continue
				val offC = c * nTot
				var sd = 0.0
				if ((shared and BIT_R4) != 0 && blockLens[2] > 0) {
					sd += dotColRange(jCol, offA, offC, blockStarts[2], blockStarts[2] + blockLens[2])
				}
				if ((shared and BIT_R5) != 0 && blockLens[3] > 0 && nSvfEdges > 0 && mS > 0) {
					val st = blockStarts[3]
					for (e in 0 until nSvfEdges) {
						if (!layout.svfEdgeIsArm[e]) continue
						val eSt = st + e * mS * 3
						sd += svfEdgeKappa[e] * dotColRange(jCol, offA, offC, eSt, eSt + mS * 3)
					}
				}
				val sp = if (ctx.solveBones && (shared and BIT_PRIOR) != 0) {
					dotColRange(jCol, offA, offC, armBonePriorStart, armBonePriorEnd)
				} else {
					0.0
				}
				hPriorAB[ai * pB + bi] = sp
				hTotAB[ai * pB + bi] = sd + sp
			}
		}
	}

	private fun accumulateDecoupledClusterScores(
		ctx: MapSolveContext,
		gClusterB: Array<DoubleArray>,
		gClusterA: Array<DoubleArray>,
	) {
		val layout = ctx.layout
		val rLayout = ctx.rLayout
		val pB = layout.pB
		val pA = layout.pA
		val bodyIdx = layout.bodyIdx
		val armIdx = layout.armIdx
		val nTot = ctx.nTot
		val mS = ctx.mS
		val nSvfEdges = layout.svfEdges.size
		val blockStarts = ctx.blockStarts
		val blockLens = ctx.blockLens
		val blockBits = ctx.blockBits
		val jCol = ctx.jColMajor
		val r0 = ctx.r0

		for (bi in 0 until pB) {
			val j = bodyIdx[bi]
			val maskJ = layout.paramMask[j]
			val colOff = j * nTot
			for (b in 0 until 2) {
				if ((maskJ and blockBits[b]) != 0) {
					val st = blockStarts[b]
					val en = st + blockLens[b]
					for (i in st until en) {
						val lid = rLayout.clusterLocalId[rLayout.clusterIds[i]]
						gClusterB[lid][bi] += jCol[colOff + i] * r0[i]
					}
				}
			}
			if ((maskJ and BIT_R5) != 0 && blockLens[3] > 0) {
				val st = blockStarts[3]
				val en = st + blockLens[3]
				if (nSvfEdges > 0 && mS > 0) {
					for (e in 0 until nSvfEdges) {
						if (layout.svfEdgeIsArm[e]) continue
						val eSt = st + e * mS * 3
						val eEn = eSt + mS * 3
						for (i in eSt until eEn) {
							val lid = rLayout.clusterLocalId[rLayout.clusterIds[i]]
							gClusterB[lid][bi] += jCol[colOff + i] * r0[i]
						}
					}
				}
				if (ctx.hasHipWidthR5) {
					val hwIdx = st + nSvfEdges * mS * 3
					if (hwIdx < en) {
						val lid = rLayout.clusterLocalId[rLayout.clusterIds[hwIdx]]
						gClusterB[lid][bi] += jCol[colOff + hwIdx] * r0[hwIdx]
					}
				}
			}
		}

		for (ai in 0 until pA) {
			val j = armIdx[ai]
			val maskJ = layout.paramMask[j]
			val colOff = j * nTot
			if ((maskJ and BIT_R4) != 0 && blockLens[2] > 0) {
				val st = blockStarts[2]
				val en = st + blockLens[2]
				for (i in st until en) {
					val lid = rLayout.clusterLocalId[rLayout.clusterIds[i]]
					gClusterA[lid][ai] += jCol[colOff + i] * r0[i]
				}
			}
			if ((maskJ and BIT_R5) != 0 && blockLens[3] > 0 && nSvfEdges > 0 && mS > 0) {
				val st = blockStarts[3]
				for (e in 0 until nSvfEdges) {
					if (!layout.svfEdgeIsArm[e]) continue
					val eSt = st + e * mS * 3
					val eEn = eSt + mS * 3
					for (i in eSt until eEn) {
						val lid = rLayout.clusterLocalId[rLayout.clusterIds[i]]
						gClusterA[lid][ai] += jCol[colOff + i] * r0[i]
					}
				}
			}
		}
	}

	private fun buildClusterMeatScales(
		nClust: Int,
		dim: Int,
		nFamilies: Int,
		gCluster: Array<DoubleArray>,
		familyId: IntArray,
		activeIdxOut: IntArray,
	): Pair<Int, DoubleArray> {
		val famActive = IntArray(nFamilies)
		var activeCnt = 0
		for (cid in 0 until nClust) {
			val gc = gCluster[cid]
			var norm2 = 0.0
			for (j in 0 until dim) norm2 += gc[j] * gc[j]
			if (norm2 > 1e-18) {
				activeIdxOut[activeCnt++] = cid
				famActive[familyId[cid]]++
			}
		}
		val scales = DoubleArray(nClust)
		scales.fill(1.0)
		for (ai in 0 until activeCnt) {
			val cid = activeIdxOut[ai]
			val gF = famActive[familyId[cid]]
			scales[cid] = if (gF > 1) gF.toDouble() / (gF - 1).toDouble() else 1.0
		}
		return activeCnt to scales
	}

	private fun computeCentralDiffJacobianAndHessians(
		ctx: MapSolveContext,
		xEval: DoubleArray,
		wIrlsEval: DoubleArray,
	): Stage4Dispersion {
		val layout = ctx.layout
		val pDim = ctx.pDim
		val nTot = ctx.nTot
		val blockStarts = ctx.blockStarts
		val blockLens = ctx.blockLens
		val blockBits = ctx.blockBits

		evalResiduals(ctx, xEval, dataWeights = wIrlsEval, chainMask = BIT_ALL, outRes = ctx.r0, stageMode = STAGE_ALL)
		val blockInflate = computeBlockDispersionAndAutocorr(ctx, includeR2EpisodeDof = true)
		val blockInflateLl = computeBlockDispersionAndAutocorr(ctx, includeR2EpisodeDof = false)
		val nSvfEdges = layout.svfEdges.size
		val svfEdgeKappa = DoubleArray(nSvfEdges)
		svfEdgeKappa.fill(1.0)
		val svfEdgeInflate = DoubleArray(nSvfEdges)
		svfEdgeInflate.fill(1.0)
		computeSvfEdgeCurvatureAndInflate(ctx, xEval, wIrlsEval, svfEdgeKappa, svfEdgeInflate)
		ctx.jColMajor.fill(0.0)
		for (j in 0 until pDim) {
			ctx.config.pacer?.maybeYield(0L)
			val eps = if ((ctx.solveBones && j < 14) || j == layout.idxFloor) 1e-5 else 1e-4
			val xj = xEval[j]
			val xp = min(ctx.ub[j], xj + eps)
			val xm = max(ctx.lb[j], xj - eps)
			val step = xp - xm
			if (step < 1e-9) continue
			val maskJ = layout.paramMask[j]
			xEval[j] = xp
			evalResiduals(ctx, xEval, dataWeights = wIrlsEval, chainMask = maskJ, outRes = ctx.rPert, stageMode = STAGE_ALL)
			xEval[j] = xm
			evalResiduals(ctx, xEval, dataWeights = wIrlsEval, chainMask = maskJ, outRes = ctx.rTrial, stageMode = STAGE_ALL)
			xEval[j] = xj
			val invStep = 1.0 / step
			val colOff = j * nTot
			for (b in 0 until 5) {
				if ((maskJ and blockBits[b]) != 0) {
					val st = blockStarts[b]
					val en = st + blockLens[b]
					for (i in st until en) {
						ctx.jColMajor[colOff + i] = (ctx.rPert[i] - ctx.rTrial[i]) * invStep
					}
				}
			}
		}
		return Stage4Dispersion(blockInflate, blockInflateLl, svfEdgeKappa, svfEdgeInflate)
	}

	private fun computeLaplacePrecision(
		ctx: MapSolveContext,
		xEval: DoubleArray,
		wIrlsEval: DoubleArray,
		factorEyeCond: Boolean,
	): LaplaceState {
		val disp = computeCentralDiffJacobianAndHessians(ctx, xEval, wIrlsEval)
		val layout = ctx.layout
		val rLayout = ctx.rLayout
		val pDim = ctx.pDim
		val pB = layout.pB
		val pA = layout.pA

		val hDataBB = DoubleArray(pB * pB)
		val hDataDispBB = DoubleArray(pB * pB)
		val hPriorBB = DoubleArray(pB * pB)
		val hDataAA = DoubleArray(pA * pA)
		val hDataDispAA = DoubleArray(pA * pA)
		val hPriorAA = DoubleArray(pA * pA)
		val hTotAB = DoubleArray(pA * pB)
		val hPriorAB = DoubleArray(pA * pB)
		accumulateDecoupledHessians(
			ctx = ctx,
			disp = disp,
			hDataBB = hDataBB,
			hDataDispBB = hDataDispBB,
			hPriorBB = hPriorBB,
			hDataAA = hDataAA,
			hDataDispAA = hDataDispAA,
			hPriorAA = hPriorAA,
			hTotAB = hTotAB,
			hPriorAB = hPriorAB,
		)
		val hDataDispLlBB = if (rLayout.r236Len > 0 &&
			(
				abs(disp.blockInflate[1] - disp.blockInflateLl[1]) > 1e-12 ||
					abs(disp.blockInflate[2] - disp.blockInflateLl[2]) > 1e-12
				)
		) {
			val out = hDataDispBB.copyOf()
			val mLR2 = ctx.mL
			val r2LenSide = mLR2 * 2 + max(0, mLR2 - 1) * 2
			var ptrR2 = rLayout.r236Start
			val jCol = ctx.jColMajor
			val nTot = ctx.nTot
			val bodyIdx = layout.bodyIdx
			for (sideI in 0 until 2) {
				val hasLeg = if (sideI == 0) ctx.hasLegL else ctx.hasLegR
				if (!hasLeg) continue
				val hasFoot = if (sideI == 0) ctx.hasFootL else ctx.hasFootR
				val deltaInf = disp.blockInflate[1 + sideI] - disp.blockInflateLl[1 + sideI]
				if (abs(deltaInf) > 1e-12 && r2LenSide > 0) {
					val r2End = ptrR2 + r2LenSide
					for (bi in 0 until pB) {
						val a = bodyIdx[bi]
						if ((layout.paramMask[a] and BIT_R236) == 0) continue
						val offA = a * nTot
						for (ci in bi until pB) {
							val c = bodyIdx[ci]
							if ((layout.paramMask[c] and BIT_R236) == 0) continue
							val sub = deltaInf * dotColRange(jCol, offA, c * nTot, ptrR2, r2End)
							out[bi * pB + ci] -= sub
							if (ci != bi) out[ci * pB + bi] -= sub
						}
					}
				}
				ptrR2 += r2LenSide + mLR2 * (if (hasFoot) 6 else 3)
			}
			out
		} else {
			hDataDispBB
		}

		val nClustB = rLayout.nClustB
		val nClustA = rLayout.nClustA
		val gClusterB = Array(nClustB) { DoubleArray(pB) }
		val gClusterA = Array(nClustA) { DoubleArray(pA) }
		accumulateDecoupledClusterScores(ctx, gClusterB, gClusterA)

		val activeClusterIdxB = IntArray(nClustB)
		val (activeClustersB, clusterScaleB) = buildClusterMeatScales(
			nClust = nClustB,
			dim = pB,
			nFamilies = rLayout.nFamilies,
			gCluster = gClusterB,
			familyId = rLayout.bodyClusterFamilyId,
			activeIdxOut = activeClusterIdxB,
		)
		val activeClusterIdxA = IntArray(nClustA)
		val (activeClustersA, clusterScaleA) = buildClusterMeatScales(
			nClust = nClustA,
			dim = pA,
			nFamilies = rLayout.nFamilies,
			gCluster = gClusterA,
			familyId = rLayout.armClusterFamilyId,
			activeIdxOut = activeClusterIdxA,
		)

		val gEye = DoubleArray(pDim)
		val gEyeB = DoubleArray(pB)
		val wEyeCond = 1.0 / (1e-4 * 1e-4)
		if (ctx.solveBones) {
			val eyeBones = intArrayOf(1, 2, 4, 6, 7, 8)
			for (bIdx in eyeBones) {
				gEye[bIdx] = 1.0
				gEyeB[layout.paramToSubIdx[bIdx]] = 1.0
			}
		}

		// Factor body precision P_BB and conditional/prior body Cholesky factors (pB x pB)
		val lPostBB = DoubleArray(pB * pB)
		val lPostBBCond = DoubleArray(pB * pB)
		val lPriorBB = DoubleArray(pB * pB)
		val lPriorBBCond = DoubleArray(pB * pB)
		for (idx in 0 until pB * pB) ctx.hWork[idx] = hDataBB[idx] + hPriorBB[idx]
		for (j in 0 until pB) ctx.hWork[j * pB + j] += 1e-8
		val okLPostBB = IkMath.solveSpdCholeskyInPlace(pB, ctx.hWork, ctx.dummyRhs, ctx.dummyX, lPostBB, regEps = 1e-12)

		var okLPostBBCond = okLPostBB
		var okLPriorBB = false
		var okLPriorBBCond = false
		if (factorEyeCond) {
			okLPostBBCond = if (ctx.solveBones) {
				for (a in 0 until pB) {
					val ga = gEyeB[a]
					if (ga == 0.0) continue
					for (c in 0 until pB) {
						val gc = gEyeB[c]
						if (gc != 0.0) ctx.hWork[a * pB + c] += wEyeCond * ga * gc
					}
				}
				IkMath.solveSpdCholeskyInPlace(pB, ctx.hWork, ctx.dummyRhs, ctx.dummyX, lPostBBCond, regEps = 1e-12)
			} else {
				System.arraycopy(lPostBB, 0, lPostBBCond, 0, pB * pB)
				okLPostBB
			}
			System.arraycopy(hPriorBB, 0, ctx.hWork, 0, pB * pB)
			for (j in 0 until pB) ctx.hWork[j * pB + j] += 1e-8
			okLPriorBB = IkMath.solveSpdCholeskyInPlace(pB, ctx.hWork, ctx.dummyRhs, ctx.dummyX, lPriorBB, regEps = 1e-12)
			okLPriorBBCond = if (ctx.solveBones) {
				for (a in 0 until pB) {
					val ga = gEyeB[a]
					if (ga == 0.0) continue
					for (c in 0 until pB) {
						val gc = gEyeB[c]
						if (gc != 0.0) ctx.hWork[a * pB + c] += wEyeCond * ga * gc
					}
				}
				IkMath.solveSpdCholeskyInPlace(pB, ctx.hWork, ctx.dummyRhs, ctx.dummyX, lPriorBBCond, regEps = 1e-12)
			} else {
				System.arraycopy(lPriorBB, 0, lPriorBBCond, 0, pB * pB)
				okLPriorBB
			}
		}

		// Factor downstream arm precision H_AA and arm prior H_prior_AA (pA x pA)
		val lPostAA = DoubleArray(pA * pA)
		val lPriorAA = DoubleArray(pA * pA)
		var okLPostAA = true
		var okLPriorAA = true
		if (pA > 0) {
			for (idx in 0 until pA * pA) ctx.hWork[idx] = hDataAA[idx] + hPriorAA[idx]
			for (j in 0 until pA) ctx.hWork[j * pA + j] += 1e-8
			okLPostAA = IkMath.solveSpdCholeskyInPlace(pA, ctx.hWork, ctx.dummyRhs, ctx.dummyX, lPostAA, regEps = 1e-12)
			if (factorEyeCond) {
				System.arraycopy(hPriorAA, 0, ctx.hWork, 0, pA * pA)
				for (j in 0 until pA) ctx.hWork[j * pA + j] += 1e-8
				okLPriorAA = IkMath.solveSpdCholeskyInPlace(pA, ctx.hWork, ctx.dummyRhs, ctx.dummyX, lPriorAA, regEps = 1e-12)
			}
		}

		return LaplaceState(
			pDim = pDim,
			pB = pB,
			pA = pA,
			bodyIdx = layout.bodyIdx,
			armIdx = layout.armIdx,
			hDataBB = hDataBB,
			hDataDispBB = hDataDispBB,
			hDataDispLlBB = hDataDispLlBB,
			hPriorBB = hPriorBB,
			hDataAA = hDataAA,
			hDataDispAA = hDataDispAA,
			hPriorAA = hPriorAA,
			hTotAB = hTotAB,
			hPriorAB = hPriorAB,
			gClusterB = gClusterB,
			clusterScaleB = clusterScaleB,
			activeClusterIdxB = activeClusterIdxB,
			activeClustersB = activeClustersB,
			gClusterA = gClusterA,
			clusterScaleA = clusterScaleA,
			activeClusterIdxA = activeClusterIdxA,
			activeClustersA = activeClustersA,
			lPostBB = lPostBB,
			okLPostBB = okLPostBB,
			lPostBBCond = lPostBBCond,
			okLPostBBCond = okLPostBBCond,
			lPriorBB = lPriorBB,
			okLPriorBB = okLPriorBB,
			lPriorBBCond = lPriorBBCond,
			okLPriorBBCond = okLPriorBBCond,
			lPostAA = lPostAA,
			okLPostAA = okLPostAA,
			lPriorAA = lPriorAA,
			okLPriorAA = okLPriorAA,
			gEye = gEye,
			gEyeB = gEyeB,
			wEyeCond = wEyeCond,
		)
	}

	private fun evalLaplacePostVar(
		lap: LaplaceState,
		v: DoubleArray,
		lFacBB: DoubleArray,
		okFacBB: Boolean,
		addEyeCond: Boolean,
		zPost: DoubleArray,
		floorTie: FloorTieInState? = null,
	): Double {
		val pB = lap.pB
		val pA = lap.pA
		val vB = lap.vBWork
		val vA = lap.vAWork
		val zB = lap.zBWork
		val zA = lap.zAWork
		for (bi in 0 until pB) vB[bi] = v[lap.bodyIdx[bi]]
		var anyA = false
		for (ai in 0 until pA) {
			val va = v[lap.armIdx[ai]]
			vA[ai] = va
			if (abs(va) > 1e-18) anyA = true
		}

		var varNaiveA = 0.0
		var meatQuadA = 0.0
		var varDispA = 0.0
		if (anyA && pA > 0) {
			val okA = lap.okLPostAA && IkMath.solveFromCholeskyInPlace(pA, lap.lPostAA, vA, zA)
			if (okA) {
				var dotA = 0.0
				for (ai in 0 until pA) dotA += vA[ai] * zA[ai]
				varNaiveA = max(0.0, dotA)
				for (bi in 0 until pB) {
					var sub = 0.0
					for (ai in 0 until pA) sub += lap.hTotAB[ai * pB + bi] * zA[ai]
					vB[bi] -= sub
				}
				for (ci in 0 until lap.activeClustersA) {
					val cid = lap.activeClusterIdxA[ci]
					val gc = lap.gClusterA[cid]
					var d = 0.0
					for (ai in 0 until pA) d += gc[ai] * zA[ai]
					meatQuadA += lap.clusterScaleA[cid] * d * d
				}
				var priorQuadA = 0.0
				var dispDataQuadA = 0.0
				for (a in 0 until pA) {
					var hpz = 0.0
					var hdz = 0.0
					val aOff = a * pA
					for (c in 0 until pA) {
						val zc = zA[c]
						hpz += lap.hPriorAA[aOff + c] * zc
						hdz += lap.hDataDispAA[aOff + c] * zc
					}
					val za = zA[a]
					priorQuadA += za * hpz
					dispDataQuadA += za * hdz
				}
				val pqA = max(0.0, priorQuadA)
				meatQuadA += pqA
				varDispA = max(0.0, dispDataQuadA) + pqA
			} else {
				zA.fill(0.0)
				varNaiveA = 1e-4
				meatQuadA = 1e-4
				varDispA = 1e-4
			}
		} else if (pA > 0) {
			zA.fill(0.0)
		}

		var dotFl = 0.0
		if (floorTie != null && floorTie.active && !addEyeCond) {
			val uDisp = floorTie.uDisp
			for (bi in 0 until pB) dotFl += vB[bi] * uDisp[bi]
		}

		val okB = okFacBB && IkMath.solveFromCholeskyInPlace(pB, lFacBB, vB, zB)
		var varNaiveB = 0.0
		var meatQuadB = 0.0
		var varDispB = 0.0
		if (okB) {
			var dotB = 0.0
			for (bi in 0 until pB) dotB += vB[bi] * zB[bi]
			varNaiveB = max(0.0, dotB)
			for (ci in 0 until lap.activeClustersB) {
				val cid = lap.activeClusterIdxB[ci]
				val gc = lap.gClusterB[cid]
				var d = 0.0
				for (bi in 0 until pB) d += gc[bi] * zB[bi]
				meatQuadB += lap.clusterScaleB[cid] * d * d
			}
			var priorQuadB = 0.0
			var dispDataQuadB = 0.0
			for (a in 0 until pB) {
				var hpz = 0.0
				var hdz = 0.0
				val aOff = a * pB
				for (c in 0 until pB) {
					val zc = zB[c]
					hpz += lap.hPriorBB[aOff + c] * zc
					hdz += lap.hDataDispBB[aOff + c] * zc
				}
				val za = zB[a]
				priorQuadB += za * hpz
				dispDataQuadB += za * hdz
			}
			if (addEyeCond) {
				var gz = 0.0
				for (bi in 0 until pB) gz += lap.gEyeB[bi] * zB[bi]
				priorQuadB += lap.wEyeCond * gz * gz
			}
			val pqB = max(0.0, priorQuadB)
			meatQuadB += pqB
			varDispB = max(0.0, dispDataQuadB) + pqB
		} else {
			zB.fill(0.0)
			varNaiveB = 1e-4
		}

		for (bi in 0 until pB) zPost[lap.bodyIdx[bi]] = zB[bi]
		for (ai in 0 until pA) zPost[lap.armIdx[ai]] = zA[ai]

		val varNaive = max(1e-12, varNaiveB + varNaiveA)
		val varFree = max(varNaive, max(meatQuadB + meatQuadA, varDispB + varDispA))
		if (floorTie != null && floorTie.active && !addEyeCond) {
			return max(1e-12, varFree - floorTie.alphaFl * (dotFl * dotFl) / floorTie.vDisp)
		}
		return varFree
	}

	private fun evalLaplacePostVarCondUpper(
		lap: LaplaceState,
		vB: DoubleArray,
		lFacBB: DoubleArray,
		okFacBB: Boolean,
		wUpperCond: Double,
		b1: Int,
		b2: Int,
		b4: Int,
		b6: Int,
		zBOut: DoubleArray,
	): Double {
		val pB = lap.pB
		val solved = okFacBB && IkMath.solveFromCholeskyInPlace(pB, lFacBB, vB, zBOut)
		if (!solved) {
			val qFull = DoubleArray(lap.pDim)
			for (bi in 0 until pB) qFull[lap.bodyIdx[bi]] = vB[bi]
			return evalLaplacePostVar(lap, qFull, lap.lPostBB, lap.okLPostBB, addEyeCond = false, zPost = DoubleArray(lap.pDim))
		}
		var varNaive = 0.0
		for (bi in 0 until pB) varNaive += vB[bi] * zBOut[bi]
		varNaive = max(1e-12, varNaive)
		var meatQuad = 0.0
		for (ci in 0 until lap.activeClustersB) {
			val cid = lap.activeClusterIdxB[ci]
			val gc = lap.gClusterB[cid]
			var d = 0.0
			for (bi in 0 until pB) d += gc[bi] * zBOut[bi]
			meatQuad += lap.clusterScaleB[cid] * d * d
		}
		var priorQuad = 0.0
		var dispDataQuad = 0.0
		for (a in 0 until pB) {
			var hpz = 0.0
			var hdz = 0.0
			val aOff = a * pB
			for (c in 0 until pB) {
				val zc = zBOut[c]
				hpz += lap.hPriorBB[aOff + c] * zc
				hdz += lap.hDataDispLlBB[aOff + c] * zc
			}
			val za = zBOut[a]
			priorQuad += za * hpz
			dispDataQuad += za * hdz
		}
		priorQuad += wUpperCond *
			(
				zBOut[b1] *
					zBOut[b1] +
					zBOut[b2] *
					zBOut[b2] +
					zBOut[b4] *
					zBOut[b4] +
					zBOut[b6] *
					zBOut[b6]
				)
		val pq = max(0.0, priorQuad)
		meatQuad += pq
		val varDisp = max(0.0, dispDataQuad) + pq
		return max(varNaive, max(meatQuad, varDisp))
	}

	private fun queryLaplaceObs(
		lap: LaplaceState,
		solveBones: Boolean,
		v: DoubleArray,
		condOnHeight: Boolean,
		zPost: DoubleArray,
		zPrior: DoubleArray,
		floorTie: FloorTieInState? = null,
	): Pair<Double, Double> {
		val pDim = lap.pDim
		var vNorm2 = 0.0
		for (j in 0 until pDim) vNorm2 += v[j] * v[j]
		if (vNorm2 < 1e-18) return 0.0 to 1.0
		val varPost = evalLaplacePostVar(lap, v, lap.lPostBB, lap.okLPostBB, addEyeCond = false, zPost = zPost, floorTie = floorTie)
		val varPostForGamma = if (condOnHeight && solveBones) {
			evalLaplacePostVar(lap, v, lap.lPostBBCond, lap.okLPostBBCond, addEyeCond = true, zPost = zPost, floorTie = null)
		} else {
			varPost
		}
		val pB = lap.pB
		val pA = lap.pA
		val vB = lap.vBWork
		val vA = lap.vAWork
		val zB = lap.zBWork
		val zA = lap.zAWork
		for (bi in 0 until pB) vB[bi] = v[lap.bodyIdx[bi]]
		var anyA = false
		for (ai in 0 until pA) {
			val va = v[lap.armIdx[ai]]
			vA[ai] = va
			if (abs(va) > 1e-18) anyA = true
		}
		var ok0 = true
		var var0A = 0.0
		if (anyA && pA > 0) {
			ok0 = lap.okLPriorAA && IkMath.solveFromCholeskyInPlace(pA, lap.lPriorAA, vA, zA)
			if (ok0) {
				var dotA = 0.0
				for (ai in 0 until pA) dotA += vA[ai] * zA[ai]
				var0A = max(0.0, dotA)
				for (bi in 0 until pB) {
					var sub = 0.0
					for (ai in 0 until pA) sub += lap.hPriorAB[ai * pB + bi] * zA[ai]
					vB[bi] -= sub
				}
			}
		} else if (pA > 0) {
			zA.fill(0.0)
		}
		val l0BB = if (condOnHeight) lap.lPriorBBCond else lap.lPriorBB
		val okL0BB = if (condOnHeight) lap.okLPriorBBCond else lap.okLPriorBB
		val var0 = if (ok0 && okL0BB && IkMath.solveFromCholeskyInPlace(pB, l0BB, vB, zB)) {
			var dotB = 0.0
			for (bi in 0 until pB) dotB += vB[bi] * zB[bi]
			for (bi in 0 until pB) zPrior[lap.bodyIdx[bi]] = zB[bi]
			for (ai in 0 until pA) zPrior[lap.armIdx[ai]] = zA[ai]
			max(1e-12, var0A + max(0.0, dotB))
		} else {
			max(varPostForGamma, 1e-4)
		}
		val capped = min(varPostForGamma, var0)
		val gamma = (1.0 - capped / var0).coerceIn(0.0, 1.0)
		return sqrt(varPost) to gamma
	}

	// Compute upper-chain-conditioned lower-leg observability gLl directly from the floor-free body Laplace Hessians
	// (uses local Cholesky buffers so lap.lPostBBCond / lap.lPriorBBCond remain immutable).
	private fun computeLowerLegObsFromLaplace(
		ctx: MapSolveContext,
		lap: LaplaceState,
	): Double {
		if (!ctx.solveBones) return 1.0
		val layout = ctx.layout
		val pB = lap.pB
		val b1 = layout.paramToSubIdx[1]
		val b2 = layout.paramToSubIdx[2]
		val b4 = layout.paramToSubIdx[4]
		val b6 = layout.paramToSubIdx[6]
		val b7 = layout.paramToSubIdx[7]
		val b8 = layout.paramToSubIdx[8]
		val wUpCond = 1.0 / (1e-4 * 1e-4)
		val lPostUp = DoubleArray(pB * pB)
		val lPriorUp = DoubleArray(pB * pB)

		for (idx in 0 until pB * pB) ctx.hWork[idx] = lap.hDataBB[idx] + lap.hPriorBB[idx]
		for (j in 0 until pB) ctx.hWork[j * pB + j] += 1e-8
		ctx.hWork[b1 * pB + b1] += wUpCond
		ctx.hWork[b2 * pB + b2] += wUpCond
		ctx.hWork[b4 * pB + b4] += wUpCond
		ctx.hWork[b6 * pB + b6] += wUpCond
		val okLPostUp = IkMath.solveSpdCholeskyInPlace(
			pB,
			ctx.hWork,
			ctx.dummyRhs,
			ctx.dummyX,
			lPostUp,
			regEps = 1e-12,
		)

		System.arraycopy(lap.hPriorBB, 0, ctx.hWork, 0, pB * pB)
		for (j in 0 until pB) ctx.hWork[j * pB + j] += 1e-8
		ctx.hWork[b1 * pB + b1] += wUpCond
		ctx.hWork[b2 * pB + b2] += wUpCond
		ctx.hWork[b4 * pB + b4] += wUpCond
		ctx.hWork[b6 * pB + b6] += wUpCond
		val okLPriorUp = IkMath.solveSpdCholeskyInPlace(
			pB,
			ctx.hWork,
			ctx.dummyRhs,
			ctx.dummyX,
			lPriorUp,
			regEps = 1e-12,
		)

		val qvB = DoubleArray(pB)
		qvB[b7] = 1.0
		qvB[b8] = 1.0
		val varLlKin = evalLaplacePostVarCondUpper(
			lap = lap,
			vB = qvB,
			lFacBB = lPostUp,
			okFacBB = okLPostUp,
			wUpperCond = wUpCond,
			b1 = b1,
			b2 = b2,
			b4 = b4,
			b6 = b6,
			zBOut = lap.zBWork,
		)
		val varLlPrior = if (okLPriorUp && IkMath.solveFromCholeskyInPlace(pB, lPriorUp, qvB, lap.zBWork)) {
			var dot = 0.0
			for (j in 0 until pB) dot += qvB[j] * lap.zBWork[j]
			max(1e-12, dot)
		} else {
			max(varLlKin, 1e-4)
		}
		return (1.0 - min(varLlKin, varLlPrior) / varLlPrior).coerceIn(0.0, 1.0)
	}

	private fun evalPureDataDeviance(
		ctx: MapSolveContext,
		res: DoubleArray,
		blockMask: Int,
	): Double {
		val c2 = 2.5 * 2.5
		val r5DataLen = ctx.layout.svfEdges.size * ctx.mS * 3
		var d = 0.0
		for (b in 0 until 4) {
			if ((blockMask and ctx.blockBits[b]) == 0) continue
			val st = ctx.blockStarts[b]
			val len = if (b == 3) min(ctx.blockLens[b], r5DataLen) else ctx.blockLens[b]
			val en = st + len
			for (rIdx in st until en) {
				val r = res[rIdx]
				d += c2 * ln1p((r * r) / c2)
			}
		}
		return d
	}

	private fun buildConnectedZ2CutMasks(activeSlots: IntArray): IntArray {
		var activeMask = 0
		for (sl in activeSlots) activeMask = activeMask or (1 shl sl)
		val rawCuts = ArrayList<Int>(activeSlots.size + 10)
		for (sl in activeSlots) rawCuts.add(1 shl sl)
		val bitHip = 1 shl SLOT_HIP
		val bitWa = 1 shl SLOT_WAIST
		val bitCh = 1 shl SLOT_CHEST
		val bitLegL = (1 shl SLOT_L_TH) or (1 shl SLOT_L_SH) or (1 shl SLOT_L_FOOT)
		val bitLegR = (1 shl SLOT_R_TH) or (1 shl SLOT_R_SH) or (1 shl SLOT_R_FOOT)
		val bitLegs = bitLegL or bitLegR
		val bodyMask = activeMask and (bitCh or bitWa or bitHip or bitLegs)
		val coupled = intArrayOf(
			bitHip or bitWa,
			bitWa or bitCh,
			bitHip or bitWa or bitCh,
			bitLegL,
			bitLegR,
			bitLegs,
			bitHip or bitLegs,
			bitWa or bitHip or bitLegs,
		)
		for (cand in coupled) {
			val m = cand and activeMask
			if (Integer.bitCount(m) >= 2 && m != bodyMask && !rawCuts.contains(m)) rawCuts.add(m)
		}
		return rawCuts.toIntArray()
	}

	private fun applySubtreeZ2AmbiguityCheck(
		ctx: MapSolveContext,
		xOpt: DoubleArray,
		chi2PerDof: Double,
		mountSigmaDeg: DoubleArray,
		mountGamma: DoubleArray,
	) {
		val layout = ctx.layout
		val dataBitMask = BIT_R1 or BIT_R236 or BIT_R4 or BIT_R5
		val s2Eff = max(1.0, chi2PerDof)

		// Evaluate pure physical data deviance once at xOpt (excludes synthetic priors & hasHipWidthR5)
		evalResiduals(ctx, xOpt, dataWeights = null, chainMask = dataBitMask, outRes = ctx.rTrial)
		val blockDOpt = DoubleArray(4) { b ->
			evalPureDataDeviance(ctx, ctx.rTrial, ctx.blockBits[b])
		}

		val cutMasks = buildConnectedZ2CutMasks(ctx.activeSlots)
		val xWork = DoubleArray(ctx.pDim)
		for (cutMask in cutMasks) {
			var anyConf = false
			var maskS = 0
			for (i in 0 until ctx.k) {
				val slot = ctx.activeSlots[i]
				if ((cutMask and (1 shl slot)) == 0) continue
				if (mountGamma[slot] >= 0.35 && mountSigmaDeg[slot] <= 20.0) anyConf = true
				maskS = maskS or (layout.paramMask[layout.phiStart + i] and dataBitMask)
			}
			if ((cutMask and ((1 shl SLOT_L_UA) or (1 shl SLOT_R_UA))) == 0) {
				maskS = maskS and BIT_R4.inv()
			}
			if (!anyConf || maskS == 0) continue

			var dOptS = 0.0
			for (b in 0 until 4) {
				if ((maskS and ctx.blockBits[b]) != 0) dOptS += blockDOpt[b]
			}

			// Variant A: exact Z_2 conjugate (phi += pi, (dx, dz) -> (-dx, -dz), (ux, uz) -> (-ux, -uz) on S)
			System.arraycopy(xOpt, 0, xWork, 0, ctx.pDim)
			for (i in 0 until ctx.k) {
				val slot = ctx.activeSlots[i]
				if ((cutMask and (1 shl slot)) == 0) continue
				val pIdx = layout.phiStart + i
				val dxIdx = layout.dxzStart + 2 * i
				xWork[pIdx] = IkMath.wrapRad(xOpt[pIdx] + PI)
				xWork[dxIdx] = -xOpt[dxIdx]
				xWork[dxIdx + 1] = -xOpt[dxIdx + 1]
			}
			var uPtr = layout.uEdgesStart
			for ((pK, cK) in layout.svfEdges) {
				if (pK != SLOT_HMD) {
					if ((cutMask and (1 shl pK)) != 0) {
						xWork[uPtr] = -xOpt[uPtr]
						xWork[uPtr + 2] = -xOpt[uPtr + 2]
					}
					uPtr += 3
				}
				if ((cutMask and (1 shl cK)) != 0) {
					xWork[uPtr] = -xOpt[uPtr]
					xWork[uPtr + 2] = -xOpt[uPtr + 2]
				}
				uPtr += 3
			}
			evalResiduals(ctx, xWork, dataWeights = null, chainMask = maskS, outRes = ctx.rTrial)
			val dVarA = evalPureDataDeviance(ctx, ctx.rTrial, maskS)

			// Variant B: unflipped (dx, dz), flipped (ux, uz) on S
			for (i in 0 until ctx.k) {
				val slot = ctx.activeSlots[i]
				if ((cutMask and (1 shl slot)) == 0) continue
				val dxIdx = layout.dxzStart + 2 * i
				xWork[dxIdx] = xOpt[dxIdx]
				xWork[dxIdx + 1] = xOpt[dxIdx + 1]
			}
			evalResiduals(ctx, xWork, dataWeights = null, chainMask = maskS, outRes = ctx.rTrial)
			val dVarB = evalPureDataDeviance(ctx, ctx.rTrial, maskS)

			val dFlip = min(dVarA, dVarB)
			if ((dFlip - dOptS) / s2Eff < 4.0) {
				for (i in 0 until ctx.k) {
					val slot = ctx.activeSlots[i]
					if ((cutMask and (1 shl slot)) != 0) {
						mountGamma[slot] = 0.0
						mountSigmaDeg[slot] = 180.0
					}
				}
			}
		}

		// Single-slot symmetric zero-mean tilt-sign cancellation guard
		for (i in 0 until ctx.k) {
			val slot = ctx.activeSlots[i]
			val hasHandArm = (slot == SLOT_L_UA || slot == SLOT_R_UA) && ctx.activeArms.any { it.slot == slot }
			if (!hasHandArm && ctx.coresets.tiltSignCancelled[slot]) {
				mountGamma[slot] = 0.0
				mountSigmaDeg[slot] = 180.0
			}
		}
	}

	private fun clampVec3Norm(v: DoubleArray, off: Int, maxNorm: Double) {
		val nrm = sqrt(v[off] * v[off] + v[off + 1] * v[off + 1] + v[off + 2] * v[off + 2])
		if (nrm > maxNorm && nrm > 1e-12) {
			val sc = maxNorm / nrm
			v[off] *= sc
			v[off + 1] *= sc
			v[off + 2] *= sc
		}
	}

	private fun svfEdgeToOtpeIndex(pK: Int, cK: Int): Int = when {
		pK == SLOT_WAIST && cK == SLOT_HIP -> 0
		pK == SLOT_CHEST && cK == SLOT_WAIST -> 1
		pK == SLOT_CHEST && cK == SLOT_HIP -> IkDefaults.EDGE_HIP_CHEST_DIRECT
		pK == SLOT_HIP && cK == SLOT_L_TH -> 2
		pK == SLOT_HIP && cK == SLOT_R_TH -> 3
		pK == SLOT_L_TH && cK == SLOT_L_SH -> 4
		pK == SLOT_R_TH && cK == SLOT_R_SH -> 5
		pK == SLOT_CHEST && cK == SLOT_L_UA -> 6
		pK == SLOT_CHEST && cK == SLOT_R_UA -> 7
		else -> -1
	}

	private fun svfEdgeSwapsPc(pK: Int, cK: Int): Boolean = (pK == SLOT_WAIST && cK == SLOT_HIP) ||
		(pK == SLOT_CHEST && cK == SLOT_WAIST) ||
		(pK == SLOT_CHEST && cK == SLOT_HIP)

	private fun finiteBoneOrDefault(initB: DoubleArray, idx: Int, defaultVal: Double): Double {
		val v = if (idx in initB.indices) initB[idx] else defaultVal
		return if (v.isFinite()) v else defaultVal
	}

	/**
	 * Build MAP prior mean vector aligned with `x[uEdgesStart until driftStart]`.
	 * Uses `config.uNomPriors` across all active OTPE edges `0..8` when finite, non-zero,
	 * and geometrically valid; falls back per-edge to `buildAnatColdPriors` (never `(0,0,0)`).
	 */
	private fun buildUEdgePriorVec(
		layout: StateLayout,
		initB: DoubleArray,
		uNomPriors: Array<DoubleArray>?,
	): DoubleArray {
		val nUParams = layout.driftStart - layout.uEdgesStart
		if (nUParams <= 0) return DoubleArray(0)
		val uc = finiteBoneOrDefault(initB, BONE_UPPER_CHEST, 0.180)
		val ch = finiteBoneOrDefault(initB, BONE_CHEST, 0.180)
		val wa = finiteBoneOrDefault(initB, BONE_WAIST, 0.215)
		val hp = finiteBoneOrDefault(initB, BONE_HIP, 0.040)
		val ul = finiteBoneOrDefault(initB, BONE_UPPER_LEG, 0.410)
		val ll = finiteBoneOrDefault(initB, BONE_LOWER_LEG, 0.495)
		val ua = finiteBoneOrDefault(initB, BONE_UPPER_ARM, 0.310)
		val hw = finiteBoneOrDefault(initB, BONE_HIPS_WIDTH, 0.260)
		val sw = finiteBoneOrDefault(initB, BONE_SHOULDERS_WIDTH, 0.360)

		val effPriors = OnlineTrackerPositionEstimator.buildAnatColdPriors(
			upperChestLen = uc,
			chestLen = ch,
			waistLen = wa,
			hipLen = hp,
			upperLegLen = ul,
			lowerLegLen = ll,
			upperArmLen = ua,
			hipsWidth = hw,
			shouldersWidth = sw,
		)
		if (uNomPriors != null) {
			val nRows = min(IkDefaults.TOTAL_EDGE_SLOTS, uNomPriors.size)
			for (eIdx in 0 until nRows) {
				val r = uNomPriors[eIdx]
				if (r.size < 6) continue
				val v0 = r[0]
				val v1 = r[1]
				val v2 = r[2]
				val v3 = r[3]
				val v4 = r[4]
				val v5 = r[5]
				val normSq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3 + v4 * v4 + v5 * v5
				if (normSq.isFinite() &&
					normSq > 1e-8 &&
					OnlineTrackerPositionEstimator.isValidSingleEdgeGeometry(eIdx, v0, v1, v2, v3, v4, v5)
				) {
					val dst = effPriors[eIdx]
					dst[0] = v0
					dst[1] = v1
					dst[2] = v2
					dst[3] = v3
					dst[4] = v4
					dst[5] = v5
				}
			}
		}

		val out = DoubleArray(nUParams)
		var uPtr = 0
		for ((pK, cK) in layout.svfEdges) {
			if (pK == SLOT_HMD) {
				out[uPtr + 0] = 0.0
				out[uPtr + 1] = max(0.14, 0.45 * (uc + ch))
				out[uPtr + 2] = 0.0
				uPtr += 3
				continue
			}
			val eIdx = svfEdgeToOtpeIndex(pK, cK)
			if (eIdx >= 0) {
				val u6 = effPriors[eIdx]
				if (svfEdgeSwapsPc(pK, cK)) {
					out[uPtr + 0] = u6[3]
					out[uPtr + 1] = u6[4]
					out[uPtr + 2] = u6[5]
					out[uPtr + 3] = u6[0]
					out[uPtr + 4] = u6[1]
					out[uPtr + 5] = u6[2]
				} else {
					out[uPtr + 0] = u6[0]
					out[uPtr + 1] = u6[1]
					out[uPtr + 2] = u6[2]
					out[uPtr + 3] = u6[3]
					out[uPtr + 4] = u6[4]
					out[uPtr + 5] = u6[5]
				}
			} else {
				// Foot SVF edges (SLOT_L_SH->SLOT_L_FOOT, SLOT_R_SH->SLOT_R_FOOT): anatomical shin-to-ankle prior
				out[uPtr + 0] = 0.0
				out[uPtr + 1] = -0.30 * ll
				out[uPtr + 2] = 0.0
				out[uPtr + 3] = 0.0
				out[uPtr + 4] = 0.05
				out[uPtr + 5] = 0.0
			}
			uPtr += 6
		}
		val lim = 0.45 - 1e-4
		for (i in out.indices) {
			out[i] = out[i].coerceIn(-lim, +lim)
		}
		return out
	}

	private fun clampStrapRadial(
		v: DoubleArray,
		off: Int,
		maxRad: Double,
	) {
		val rad = hypot(v[off], v[off + 2])
		if (rad > maxRad && rad > 1e-12) {
			val sr = maxRad / rad
			v[off] *= sr
			v[off + 2] *= sr
		}
	}

	internal fun projectStrapEdgeWarmStart(
		eIdx: Int,
		raw6: DoubleArray,
		bonesOut: DoubleArray,
	): DoubleArray {
		// MAP already applies Bayesian shrinkage toward uEdgePrior (uNomPriors or anatCold),
		// so no second g6 blend or 15 cm midpoint deviation clamp is applied here.
		val lHpB = max(0.02, bonesOut[BONE_HIP])
		val lWaB = max(0.05, bonesOut[BONE_WAIST])
		val lChB = max(0.10, bonesOut[BONE_UPPER_CHEST] + bonesOut[BONE_CHEST])
		val lThB = max(0.10, bonesOut[BONE_UPPER_LEG])
		val lSnB = max(0.10, bonesOut[BONE_LOWER_LEG])
		val lUaB = max(0.10, bonesOut[BONE_UPPER_ARM])
		val arr6 = raw6.copyOf(6)

		val isChestEdge = (eIdx == 1) || (eIdx == IkDefaults.EDGE_HIP_CHEST_DIRECT)
		val maxRadP = when {
			isChestEdge -> 0.14
			eIdx == 2 || eIdx == 3 || eIdx == 6 || eIdx == 7 -> 0.295
			else -> 0.13
		}
		val maxRadC = when {
			isChestEdge -> 0.22
			eIdx == 4 || eIdx == 5 -> 0.11
			else -> 0.13
		}

		clampStrapRadial(arr6, 0, maxRadP)
		clampStrapRadial(arr6, 3, maxRadC)

		when (eIdx) {
			0 -> {
				arr6[1] = arr6[1].coerceIn(-0.02, lHpB)
				arr6[4] = arr6[4].coerceIn(-0.95 * lWaB, 0.02)
			}

			1 -> {
				arr6[1] = arr6[1].coerceIn(-0.02, 0.95 * lWaB)
				arr6[4] = arr6[4].coerceIn(-0.95 * lChB, -0.10 * lChB)
			}

			IkDefaults.EDGE_HIP_CHEST_DIRECT -> {
				val lHpWa = max(0.05, lHpB + lWaB)
				val lWaCh = max(0.10, lWaB + lChB)
				arr6[1] = arr6[1].coerceIn(-0.02, min(0.42, 0.95 * lHpWa))
				arr6[4] = arr6[4].coerceIn(-min(0.42, 0.95 * lWaCh), -0.10 * lChB)
			}

			2, 3 -> {
				arr6[1] = arr6[1].coerceIn(-0.18, 0.10)
				arr6[4] = arr6[4].coerceIn(0.10 * lThB, 0.95 * lThB)
			}

			4, 5 -> {
				arr6[1] = arr6[1].coerceIn(-0.95 * lThB, -0.10 * lThB)
				arr6[4] = arr6[4].coerceIn(0.10 * lSnB, 0.95 * lSnB)
			}

			6, 7 -> {
				arr6[1] = arr6[1].coerceIn(-0.05, 0.95 * lChB)
				arr6[4] = arr6[4].coerceIn(0.10 * lUaB, 0.95 * lUaB)
			}
		}

		clampVec3Norm(arr6, 0, 0.44)
		clampVec3Norm(arr6, 3, 0.44)

		when {
			isChestEdge -> if (arr6[4] >= -1e-3) arr6[4] = -max(1e-2, 0.10 * lChB)

			eIdx == 2 || eIdx == 3 -> if (arr6[4] <= 1e-3) arr6[4] = max(1e-2, 0.10 * lThB)

			eIdx == 4 || eIdx == 5 -> {
				if (arr6[1] >= -1e-3) arr6[1] = -max(1e-2, 0.10 * lThB)
				if (arr6[4] <= 1e-3) arr6[4] = max(1e-2, 0.10 * lSnB)
			}

			eIdx == 6 || eIdx == 7 -> if (arr6[4] <= 1e-3) arr6[4] = max(1e-2, 0.10 * lUaB)
		}
		return arr6
	}

	private fun buildStrapWarmStart(
		ctx: MapSolveContext,
		xOpt: DoubleArray,
		bonesOut: DoubleArray,
		lap: LaplaceState,
		strapGamma: DoubleArray,
	): Map<String, DoubleArray>? {
		val layout = ctx.layout
		if (!ctx.config.computeStrapWarmStart || layout.svfEdges.isEmpty()) return null

		val map = LinkedHashMap<String, DoubleArray>()
		val qSlot = DoubleArray(ctx.pDim)
		val raw6 = DoubleArray(6)
		var uPtr = layout.uEdgesStart
		for ((pK, cK) in layout.svfEdges) {
			if (pK == SLOT_HMD) {
				uPtr += 3
				continue
			}
			val up0 = xOpt[uPtr + 0]
			val up1 = xOpt[uPtr + 1]
			val up2 = xOpt[uPtr + 2]
			val uc0 = xOpt[uPtr + 3]
			val uc1 = xOpt[uPtr + 4]
			val uc2 = xOpt[uPtr + 5]
			var gSum = 0.0
			for (c in 0 until 6) {
				qSlot.fill(0.0)
				qSlot[uPtr + c] = 1.0
				val gVal = queryLaplaceObs(lap, ctx.solveBones, qSlot, condOnHeight = false, ctx.zPost, ctx.zPrior)
					.second.coerceIn(0.0, 1.0)
				gSum += gVal
			}
			val edgeGam = gSum / 6.0
			uPtr += 6

			if (!ctx.slotIsImu[pK] || !ctx.slotHasAccel[pK] || !ctx.slotIsImu[cK] || !ctx.slotHasAccel[cK]) continue
			if (((ctx.faultDetectedMask and (1 shl pK)) != 0) || ((ctx.faultDetectedMask and (1 shl cK)) != 0)) continue

			val eIdx = svfEdgeToOtpeIndex(pK, cK)
			if (eIdx < 0) continue
			if (svfEdgeSwapsPc(pK, cK)) {
				raw6[0] = uc0
				raw6[1] = uc1
				raw6[2] = uc2
				raw6[3] = up0
				raw6[4] = up1
				raw6[5] = up2
			} else {
				raw6[0] = up0
				raw6[1] = up1
				raw6[2] = up2
				raw6[3] = uc0
				raw6[4] = uc1
				raw6[5] = uc2
			}
			strapGamma[eIdx] = edgeGam
			map[OnlineTrackerPositionEstimator.ALL_EDGES[eIdx].name] = projectStrapEdgeWarmStart(eIdx, raw6, bonesOut)
		}
		return if (map.isNotEmpty()) map else null
	}

	// Exogenous 1-step dispersion-corrected Kalman floor tie-in gated by Tukey Biweight (z_c = 2.5).
	// Reuses Stage 4's already-computed sandwich covariance Sigma_disp = P_BB^-1 (H_dataDisp_BB + H_prior_BB) P_BB^-1
	// with zero extra LM solve, zero step cliffs (|dg/dz| <= 1.000), and zero mutation of floor-free diagnostics.
	private fun computeFloorTieInState(
		ctx: MapSolveContext,
		lap: LaplaceState,
		zFloorRaw: Double,
	): FloorTieInState {
		val hStandM = ctx.stand.yStandHmd - ctx.yFloorHint
		if (ctx.config.fixedBoneLengths || !ctx.solveBones || hStandM !in 0.80..2.30 || zFloorRaw >= 2.5 || !lap.okLPostBB) {
			return FloorTieInState(0.0, DoubleArray(0), 0.0, false)
		}
		val uZ = zFloorRaw / 2.5
		val om = 1.0 - uZ * uZ
		val alphaFl = om * om
		if (alphaFl <= 1e-6) return FloorTieInState(0.0, DoubleArray(0), 0.0, false)
		val pB = lap.pB
		val subFl = ctx.layout.paramToSubIdx[ctx.layout.idxFloor]
		if (subFl !in 0 until pB) return FloorTieInState(0.0, DoubleArray(0), 0.0, false)
		val eFl = DoubleArray(pB)
		eFl[subFl] = 1.0
		val uNaive = DoubleArray(pB)
		if (!IkMath.solveFromCholeskyInPlace(pB, lap.lPostBB, eFl, uNaive)) {
			return FloorTieInState(0.0, DoubleArray(0), 0.0, false)
		}
		val mB = DoubleArray(pB)
		for (a in 0 until pB) {
			var s = 0.0
			val aOff = a * pB
			for (c in 0 until pB) {
				s += (lap.hDataDispBB[aOff + c] + lap.hPriorBB[aOff + c]) * uNaive[c]
			}
			mB[a] = s
		}
		val uDisp = DoubleArray(pB)
		if (!IkMath.solveFromCholeskyInPlace(pB, lap.lPostBB, mB, uDisp)) {
			return FloorTieInState(0.0, DoubleArray(0), 0.0, false)
		}
		val vDisp = uDisp[subFl]
		if (!vDisp.isFinite() || vDisp <= 1e-12) {
			return FloorTieInState(0.0, DoubleArray(0), 0.0, false)
		}
		return FloorTieInState(alphaFl, uDisp, vDisp, true)
	}

	private fun populateSolvedBones(
		ctx: MapSolveContext,
		xOpt: DoubleArray,
		gLl: Double,
		lap: LaplaceState,
		floorTie: FloorTieInState,
		bonesOut: DoubleArray,
		bonesSigma: DoubleArray,
		bonesGamma: DoubleArray,
	) {
		if (ctx.config.fixedBoneLengths) {
			for (j in 0 until NUM_BONES) {
				bonesOut[j] = ctx.config.initialBoneLengthsM.getOrElse(j) { 0.0 }
				bonesSigma[j] = 0.0
				bonesGamma[j] = 1.0
			}
			return
		}
		val lHead = xOpt[0]
		val lNeck = xOpt[1]
		val lSp = xOpt[2]
		val dSpl = xOpt[3]
		val lHip = xOpt[4]
		val wHip = xOpt[5]
		val lTh = xOpt[6]
		val lTi = xOpt[7]
		val hAnk = xOpt[8]
		val wSh = xOpt[9]
		val dSh = xOpt[10]
		val lUa = xOpt[11]
		val lLa = xOpt[12]

		val lChTot = 0.6154 * lSp + dSpl
		val initUch = ctx.config.initialBoneLengthsM.getOrElse(BONE_UPPER_CHEST) { 0.0 }
		val initCh = ctx.config.initialBoneLengthsM.getOrElse(BONE_CHEST) { 0.0 }
		val initChSum = initUch + initCh
		val uchRatio = if (initUch.isFinite() && initCh.isFinite() && initChSum > 1e-4) {
			(initUch / initChSum).coerceIn(0.15, 0.85)
		} else {
			0.5
		}
		val chRatio = 1.0 - uchRatio
		bonesOut[BONE_HEAD] = lHead
		bonesOut[BONE_NECK] = lNeck
		bonesOut[BONE_UPPER_CHEST] = uchRatio * lChTot
		bonesOut[BONE_CHEST] = chRatio * lChTot
		bonesOut[BONE_WAIST] = 0.3846 * lSp - dSpl
		bonesOut[BONE_HIP] = lHip
		bonesOut[BONE_UPPER_LEG] = lTh
		bonesOut[BONE_LOWER_LEG] = lTi + hAnk
		bonesOut[BONE_HIPS_WIDTH] = wHip
		bonesOut[BONE_SHOULDERS_WIDTH] = wSh
		bonesOut[BONE_SHOULDERS_DISTANCE] = dSh
		bonesOut[BONE_UPPER_ARM] = lUa
		bonesOut[BONE_LOWER_ARM] = lLa

		val qv = DoubleArray(ctx.pDim)
		val unitBonePairs = intArrayOf(
			BONE_HEAD, 0,
			BONE_NECK, 1,
			BONE_HIP, 4,
			BONE_UPPER_LEG, 6,
			BONE_HIPS_WIDTH, 5,
			BONE_SHOULDERS_WIDTH, 9,
			BONE_SHOULDERS_DISTANCE, 10,
			BONE_UPPER_ARM, 11,
			BONE_LOWER_ARM, 12,
		)
		var uIdx = 0
		while (uIdx < unitBonePairs.size) {
			val boneIdx = unitBonePairs[uIdx]
			val pIdx = unitBonePairs[uIdx + 1]
			qv.fill(0.0)
			qv[pIdx] = 1.0
			val boneFloorTie = if (pIdx <= 8) floorTie else null
			val (s, g) = queryLaplaceObs(lap, solveBones = true, qv, condOnHeight = true, ctx.zPost, ctx.zPrior, floorTie = boneFloorTie)
			bonesSigma[boneIdx] = s
			bonesGamma[boneIdx] = g
			uIdx += 2
		}

		qv.fill(0.0)
		qv[2] = uchRatio * 0.6154
		qv[3] = uchRatio
		val (sUch, gUch) = queryLaplaceObs(lap, solveBones = true, qv, condOnHeight = true, ctx.zPost, ctx.zPrior, floorTie = floorTie)
		bonesSigma[BONE_UPPER_CHEST] = sUch
		bonesGamma[BONE_UPPER_CHEST] = gUch

		qv.fill(0.0)
		qv[2] = chRatio * 0.6154
		qv[3] = chRatio
		val (sCh, gCh) = queryLaplaceObs(lap, solveBones = true, qv, condOnHeight = true, ctx.zPost, ctx.zPrior, floorTie = floorTie)
		bonesSigma[BONE_CHEST] = sCh
		bonesGamma[BONE_CHEST] = gCh

		qv.fill(0.0)
		qv[2] = 0.3846
		qv[3] = -1.0
		val (sWa, gWa) = queryLaplaceObs(lap, solveBones = true, qv, condOnHeight = true, ctx.zPost, ctx.zPrior, floorTie = floorTie)
		bonesSigma[BONE_WAIST] = sWa
		bonesGamma[BONE_WAIST] = gWa

		qv.fill(0.0)
		qv[7] = 1.0
		qv[8] = 1.0
		val (sLl, _) = queryLaplaceObs(lap, solveBones = true, qv, condOnHeight = true, ctx.zPost, ctx.zPrior, floorTie = floorTie)
		bonesSigma[BONE_LOWER_LEG] = sLl
		bonesGamma[BONE_LOWER_LEG] = gLl
	}

	// Convex exogenous standing-height fallback strictly for whole-stature unobservable captures
	// (e.g. StandOnly / zero-motion aborts where neither thighs/shins nor spine observe stature).
	// Strictly 0.0 on all excited captures and on shallow-bend captures where thighs observe stature.
	private fun applyConvexStandHeightFallback(
		ctx: MapSolveContext,
		eyeHeightM: Double,
		eyeGam: Double,
		yFloorRawSig: Double,
		bonesOut: DoubleArray,
		bonesGamma: DoubleArray,
	): Double {
		if (ctx.config.fixedBoneLengths) return eyeHeightM
		val gUl = bonesGamma[BONE_UPPER_LEG]
		val gLl = bonesGamma[BONE_LOWER_LEG]
		val uGam = ((0.35 - eyeGam) / 0.25).coerceIn(0.0, 1.0)
		val uSig = ((yFloorRawSig - 0.09) / 0.08).coerceIn(0.0, 1.0)
		val uLeg = ((0.30 - max(gUl, gLl)) / 0.20).coerceIn(0.0, 1.0)
		val sGam = uGam * uGam * (3.0 - 2.0 * uGam)
		val sSig = uSig * uSig * (3.0 - 2.0 * uSig)
		val sLeg = uLeg * uLeg * (3.0 - 2.0 * uLeg)
		val wUnobs = sSig * max(sGam, sLeg)
		val hStandM = ctx.stand.yStandHmd - ctx.yFloorHint
		if (wUnobs <= 1e-4 || hStandM !in 1.00..2.25) return eyeHeightM
		val hTarget = eyeHeightM + wUnobs * (hStandM - eyeHeightM)
		val scaleH = (hTarget / max(eyeHeightM, 0.80)).coerceIn(0.75, 1.35)
		val scaleBones = intArrayOf(
			BONE_NECK,
			BONE_UPPER_CHEST,
			BONE_CHEST,
			BONE_WAIST,
			BONE_HIP,
			BONE_UPPER_LEG,
			BONE_LOWER_LEG,
			BONE_HIPS_WIDTH,
			BONE_SHOULDERS_DISTANCE,
			BONE_UPPER_ARM,
			BONE_LOWER_ARM,
		)
		for (bi in scaleBones) bonesOut[bi] *= scaleH
		if (!ctx.calibratedWShM.isFinite()) bonesOut[BONE_SHOULDERS_WIDTH] *= scaleH
		return bonesOut[BONE_NECK] +
			bonesOut[BONE_UPPER_CHEST] +
			bonesOut[BONE_CHEST] +
			bonesOut[BONE_WAIST] +
			bonesOut[BONE_HIP] +
			bonesOut[BONE_UPPER_LEG] +
			bonesOut[BONE_LOWER_LEG]
	}

	private fun assembleMapSolveOutput(
		ctx: MapSolveContext,
		stage3: Stage3Result,
		gLl: Double,
		lap: LaplaceState,
	): MapSolveOutput {
		val layout = ctx.layout
		val xOpt = stage3.xOpt

		// Compute chi2PerDof from weighted floor-free residuals left in ctx.r0 by computeLaplacePrecision
		var sumDataSq = 0.0
		for (i in 0 until ctx.nData) sumDataSq += ctx.r0[i] * ctx.r0[i]
		val dof = max(1, ctx.nData - ctx.pDim).toDouble()
		val chi2PerDof = sumDataSq / dof

		// Unweighted residuals for foot-slide & arm-RMS diagnostics (leaves ctx.r0 intact)
		evalResiduals(
			ctx,
			xOpt,
			dataWeights = null,
			chainMask = BIT_ALL,
			outRes = ctx.rTrial,
		)
		val footSlideNewCm = computeFootSlideCm(
			ctx.rTrial,
			ctx.rLayout,
			ctx.mL,
			ctx.hasLegL,
			ctx.hasLegR,
			ctx.hasFootL,
			ctx.hasFootR,
			ctx.r2Fac,
		)
		val armRmsCm = computeArmRmsCm(ctx.rTrial, ctx.rLayout, ctx.activeArms, ctx.sqrtWArms, ctx.invSigArmDist)
		val armBentElbowOk = computeArmBentElbowOk(ctx, xOpt)

		// Frozen 100% shift-invariant floor-free statistics for mismatch detection and exogenous Tukey gate
		val qFl = DoubleArray(ctx.pDim)
		qFl[layout.idxFloor] = 1.0
		val (yFloorRawSig, _) = queryLaplaceObs(lap, ctx.solveBones, qFl, condOnHeight = false, ctx.zPost, ctx.zPrior)
		val rFl = stage3.rawFloorOffsetM
		val zFloor = abs(rFl) / max(yFloorRawSig, 1e-4)
		val floorTie = computeFloorTieInState(ctx, lap, zFloor)
		val xPost = if (floorTie.active) {
			val xp = xOpt.copyOf()
			val scale = floorTie.alphaFl * rFl / floorTie.vDisp
			for (j in 0..8) {
				val subJ = layout.paramToSubIdx[j]
				if (subJ in 0 until lap.pB) {
					xp[j] = (xOpt[j] - scale * floorTie.uDisp[subJ]).coerceIn(ctx.lb[j], ctx.ub[j])
				}
			}
			xp[layout.idxFloor] = xOpt[layout.idxFloor] - floorTie.alphaFl * rFl
			xp
		} else {
			xOpt
		}

		val bonesOut = DoubleArray(NUM_BONES)
		val bonesSigma = DoubleArray(NUM_BONES)
		val bonesGamma = DoubleArray(NUM_BONES)
		populateSolvedBones(ctx, xPost, gLl, lap, floorTie, bonesOut, bonesSigma, bonesGamma)

		val eyeHeightRawM = bonesOut[BONE_NECK] +
			bonesOut[BONE_UPPER_CHEST] +
			bonesOut[BONE_CHEST] +
			bonesOut[BONE_WAIST] +
			bonesOut[BONE_HIP] +
			bonesOut[BONE_UPPER_LEG] +
			bonesOut[BONE_LOWER_LEG]
		val (eyeSig, eyeGam) = if (!ctx.config.fixedBoneLengths) {
			queryLaplaceObs(lap, solveBones = true, lap.gEye, condOnHeight = false, ctx.zPost, ctx.zPrior, floorTie = floorTie)
		} else {
			0.0 to 1.0
		}

		val yFloorSig = if (floorTie.active) {
			queryLaplaceObs(lap, ctx.solveBones, qFl, condOnHeight = false, ctx.zPost, ctx.zPrior, floorTie = floorTie).first
		} else {
			yFloorRawSig
		}
		val yFloorHat = xPost[layout.idxFloor]
		val eyeHeightM = applyConvexStandHeightFallback(
			ctx = ctx,
			eyeHeightM = eyeHeightRawM,
			eyeGam = eyeGam,
			yFloorRawSig = yFloorRawSig,
			bonesOut = bonesOut,
			bonesGamma = bonesGamma,
		)

		val phiWorld = DoubleArray(MAX_BODY_SLOTS)
		val stanceDy = DoubleArray(MAX_BODY_SLOTS)
		val slouchXZ = DoubleArray(MAX_BODY_SLOTS * 2)
		val endDrift = DoubleArray(MAX_BODY_SLOTS)
		val mountSigmaDeg = DoubleArray(MAX_BODY_SLOTS) { 180.0 }
		val mountGamma = DoubleArray(MAX_BODY_SLOTS)
		val qSlot = DoubleArray(ctx.pDim)
		val refMountRad = 35.0 * IkDefaults.DEG_TO_RAD
		val varRefMount = refMountRad * refMountRad
		for (i in 0 until ctx.k) {
			val slot = ctx.activeSlots[i]
			phiWorld[slot] = IkMath.wrapRad(xOpt[layout.phiStart + i])
			stanceDy[slot] = IkMath.wrapRad(xOpt[layout.dyStart + i])
			slouchXZ[slot * 2 + 0] = xOpt[layout.dxzStart + 2 * i]
			slouchXZ[slot * 2 + 1] = xOpt[layout.dxzStart + 2 * i + 1]
			val dsi = layout.driftSlotIndex[i]
			if (dsi >= 0 && layout.enableDrift && ctx.nFreeK > 0) {
				ctx.fullDriftC.fill(0.0)
				val base = layout.driftStart + dsi * ctx.nFreeK
				for (c in 0 until ctx.nFreeK) ctx.fullDriftC[ctx.freeCols[c]] = xOpt[base + c]
				endDrift[slot] = ctx.fullDriftC[layout.nKnots - 1]
			}
			// Gauge-invariant sensor-to-bone mounting azimuth alphaMount = psi0 + dy_i - phi_i
			// Compare posterior variance against operational 35 deg reference scale (never 143 deg stabilizer).
			qSlot.fill(0.0)
			qSlot[layout.phiStart + i] = 1.0
			qSlot[layout.idxPsi0] = -1.0
			qSlot[layout.dyStart + i] = -1.0
			val (sigPhi, _) = queryLaplaceObs(lap, ctx.solveBones, qSlot, condOnHeight = false, ctx.zPost, ctx.zPrior)
			val varPhi = sigPhi * sigPhi
			mountSigmaDeg[slot] = sigPhi * IkDefaults.RAD_TO_DEG
			mountGamma[slot] = (1.0 - min(varPhi, varRefMount) / varRefMount).coerceIn(0.0, 1.0)
		}
		applySubtreeZ2AmbiguityCheck(ctx, xOpt, chi2PerDof, mountSigmaDeg, mountGamma)

		val strapGamma = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS)
		val strapWarmStart = buildStrapWarmStart(ctx, xOpt, bonesOut, lap, strapGamma)

		return MapSolveOutput(
			bones13 = bonesOut,
			bonesSigma13 = bonesSigma,
			bonesGamma13 = bonesGamma,
			eyeHeightM = eyeHeightM,
			eyeHeightSigmaM = eyeSig,
			eyeHeightGamma = eyeGam,
			yFloorM = yFloorHat,
			rawFloorOffsetM = stage3.rawFloorOffsetM,
			yFloorSigmaM = yFloorSig,
			yFloorRawSigmaM = yFloorRawSig,
			zFloor = zFloor,
			floorBranch = stage3.floorBranch,
			w6t = xOpt[layout.idxW6t],
			psiBody0 = IkMath.wrapRad(xOpt[layout.idxPsi0]),
			phiWorld = phiWorld,
			stanceDy = stanceDy,
			slouchXZ = slouchXZ,
			endDrift = endDrift,
			mountSigmaDeg = mountSigmaDeg,
			mountGamma = mountGamma,
			strapWarmStart = strapWarmStart,
			strapGamma = strapGamma,
			footSlideOldCm = stage3.footSlideOldCm,
			footSlideNewCm = footSlideNewCm,
			armRmsCm = armRmsCm,
			armBentElbowOk = armBentElbowOk,
			chi2PerDof = chi2PerDof,
			lmIterations = ctx.totalLmIters,
		)
	}

	private fun solveUnifiedMap(
		activeSlots: IntArray,
		slotIsImu: BooleanArray,
		slotHasAccel: BooleanArray,
		quarantined: BooleanArray,
		faultDetectedMask: Int,
		durSec: Double,
		tStartSec: Double,
		tEndSec: Double,
		spliceBreakTimes: DoubleArray,
		stand: StandAnchorResult,
		coresets: ChainCoresets,
		s1Init: S1InitResult,
		config: SolveConfig,
	): MapSolveOutput {
		val ctx = buildMapSolveContext(
			activeSlots = activeSlots,
			slotIsImu = slotIsImu,
			slotHasAccel = slotHasAccel,
			quarantined = quarantined,
			faultDetectedMask = faultDetectedMask,
			durSec = durSec,
			tStartSec = tStartSec,
			tEndSec = tEndSec,
			spliceBreakTimes = spliceBreakTimes,
			stand = stand,
			coresets = coresets,
			s1Init = s1Init,
			config = config,
		)
		val stage3 = runStage3FloorFree(ctx)
		updateFrozenWeights(ctx, stage3.xOpt, updateR3Roll = true)
		val lap = computeLaplacePrecision(
			ctx = ctx,
			xEval = stage3.xOpt,
			wIrlsEval = stage3.wIrlsOpt,
			factorEyeCond = true,
		)
		val gLl = computeLowerLegObsFromLaplace(ctx, lap)
		return assembleMapSolveOutput(ctx, stage3, gLl, lap)
	}

	private fun computeFootSlideCm(
		res: DoubleArray,
		rLayout: ResidualLayout,
		mL: Int,
		hasLegL: Boolean,
		hasLegR: Boolean,
		hasFootL: Boolean,
		hasFootR: Boolean,
		r2Fac: Array<TridiagVarPro>,
	): Double {
		if (rLayout.r236Len == 0 || mL == 0) return 0.0
		var ptr = rLayout.r236Start
		var sumSqM2 = 0.0
		var sumW = 0.0
		for (sideI in 0 until 2) {
			val hasLeg = if (sideI == 0) hasLegL else hasLegR
			val hasFoot = if (sideI == 0) hasFootL else hasFootR
			if (!hasLeg) continue
			val fac = r2Fac[sideI]
			for (m in 0 until mL) {
				val rx = res[ptr++]
				val rz = res[ptr++]
				val sl = fac.sqrtLam[m]
				if (sl > 1e-3) {
					// rx = sl * dx, rz = sl * dz -> weight each frame by continuous planted precision lam = sl^2
					// so barely-planted walking steps do not inflate the planted-foot slide RMS.
					sumSqM2 += rx * rx + rz * rz
					sumW += sl * sl
				}
			}
			ptr += max(0, mL - 1) * 2 + mL * 3 + (if (hasFoot) mL * 3 else 0)
		}
		return if (sumW > 1e-9) sqrt(sumSqM2 / sumW) * 100.0 else 0.0
	}

	private fun computeArmRmsCm(
		res: DoubleArray,
		rLayout: ResidualLayout,
		arms: List<ArmCoresetData>,
		sqrtWArms: Array<DoubleArray>,
		invSigArmDist: DoubleArray,
	): Double {
		if (arms.isEmpty() || rLayout.r4Len == 0) return 0.0
		var ptr = rLayout.r4Start
		var sumSq = 0.0
		var cnt = 0
		for (aIdx in arms.indices) {
			val ma = arms[aIdx].m
			val sw = sqrtWArms[aIdx]
			val invSig = invSigArmDist[aIdx]
			for (m in 0 until ma) {
				val v = res[ptr + m]
				val scale = sw[m] * invSig
				if (scale > 1e-4) {
					val d = v / scale
					sumSq += d * d
					cnt++
				}
			}
			ptr += 3 * ma
		}
		return if (cnt > 0) sqrt(sumSq / cnt.toDouble()) * 100.0 else 0.0
	}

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
			rSensorToBone = Array(MAX_BODY_SLOTS) { identityMat3() },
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

	fun solve(input: CaptureInput, config: SolveConfig): SolveResult {
		var proc: PreprocessedStream? = null
		try {
			// Stage 0A: Zero-phase 40 Hz streaming preprocessing
			proc = preprocessCapture(input, config)
				?: return buildFallbackResult(config, input.kSlots, "Capture too short or no connected body trackers")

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
			proc.release()
			proc = null

			if (coresets.arms.isNotEmpty()) {
				resolveArmWristTargets(coresets, s1Init, config)
			}

			// Remap fault mask to post-swap canonical slots
			var postFaultMask = 0
			for (k in activeSlots) {
				if (pol.o24Idx[k] != IkMath.O24_IDX_IDENTITY) postFaultMask = postFaultMask or (1 shl k)
			}

			// Stage 3 & 4: Unified Lie-Group MAP Bundle Adjustment + Huber-White Sandwich Laplace Covariance
			val mapOut = solveUnifiedMap(
				activeSlots = activeSlots,
				slotIsImu = slotIsImu,
				slotHasAccel = slotHasAccel,
				quarantined = pol.quarantinedForSolver,
				faultDetectedMask = postFaultMask,
				durSec = durSec,
				tStartSec = tStartSec,
				tEndSec = tEndSec,
				spliceBreakTimes = spliceBreakTimes,
				stand = stand,
				coresets = coresets,
				s1Init = s1Init,
				config = config,
			)

			// Assemble exact SO(3) mounting matrices and StandLock-compatible qRawStandEff / alphaRad
			val connected = BooleanArray(MAX_BODY_SLOTS)
			val rSensorToBone = Array(MAX_BODY_SLOTS) { identityMat3() }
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

			return SolveResult(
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
				accelPolarityQuarantinedMask = postFaultMask,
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
			)
		} finally {
			proc?.release()
		}
	}
}

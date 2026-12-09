package dev.slimevr.tracking.processor.ik

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Coupled Seated & Lying 3D PCB Yaw-Drift Pre-Compensation (`3D_PCB_RLS_2comp`).
 *
 * Combines:
 * - 5-state RLS (`[bx, by, bz, b_walk, c_0]`) per IMU slot with Schur marginalization of `c_0`,
 *   `tau = 3600 s` forgetting, and exact frequentist noise covariance `Cov_b_noise = (A^-1 A_obs A^-1)[0..2, 0..2]`
 * - Disjoint 5 s (`125` samples @ `25 Hz`) quasi-static block admission (`blk5`) with Huber IRLS
 * - `2048`-pt packed real-pair radix-2 STFT slow-turn veto (`[0, 0.03)` Hz vs `[0.05, 0.30)` Hz)
 *   with ultra-static rigid-bias exemption
 * - Empirical-Bayes Wiener shrinkage for seated/lying drift pre-compensation
 * - Optional relaxed torso consensus safety fence across `HIP`, `WAIST`, and `CHEST`
 *
 * Strictly zero per-tick heap allocations and Android API 26 compatible.
 */
class SeatedLyingDriftEstimator @JvmOverloads constructor(
	private val staggerBlocks: Boolean = false,
) {

	data class SeatedDriftTelemetry(
		val enabled: Boolean,
		val seatedPostureActive: Boolean,
		val activeSeatedCount: Int,
		val estDriftDpm: DoubleArray,
		val appliedSeatedDeg: DoubleArray,
		val learnedAxisCount: IntArray,
		val bPcbNormDpm: DoubleArray,
		val bWalkDpm: DoubleArray,
		val blk5AdmittedCount: LongArray,
		val stftVetoCount: LongArray,
		val svfAnchorCount: LongArray,
	)

	companion object {
		const val NUM_IMUS = IkDefaults.NUM_IMUS
		const val RLS_DIM = 5
		private const val RLS_MAT_SIZE = RLS_DIM * RLS_DIM
		private const val RAD_TO_DEG = 180.0 / PI

		const val SAMPLE_HZ = 25.0
		const val SAMPLE_DT_S = 0.04
		const val BIN_TRIGGER_S = 0.039
		const val MAX_STEP_DT_S = 0.25

		const val BLK_SAMPLES = 125
		const val BLK_MIN_FRESH_FRAC = 0.80
		const val BLK_DYN_HIP_ACC_MAX_MPS2 = 0.55
		const val BLK_MAX_TILT_EXCURSION_DEG = 6.0
		const val BLK_MAX_WXZ_RMS_DPS = 1.20
		const val BLK_MAX_ACC_RMS_MPS2 = 0.30
		const val BLK_MAX_WY_ABS_DPM = 18.0

		const val STFT_WIN_CAP = 1500
		const val STFT_MIN_SAMPLES = 500
		const val STFT_NFFT = 2048
		const val STFT_DC_MAX_HZ = 0.03
		const val STFT_POST_MIN_HZ = 0.05
		const val STFT_POST_MAX_HZ = 0.30
		const val STFT_RATIO_VETO = 0.40

		const val SIGMA_PRIOR_PCB_DPM = 2.5
		const val SIGMA_PRIOR_WALK_DPM = 6.0
		const val LAM_C0 = 1e-4
		const val TAU_FORGET_S = 3600.0
		const val PHI_SVF_SPAN_MAX_MIN = 6.0
		const val SVF_RW_VAR_DEG2_PER_MIN = 2.25
		const val SVF_HUBER_DELTA_DEG = 6.0
		const val YAW_RESET_A_OBS_TRACE_CAP = 15.0

		const val SIGMA_BLK_DPM = 2.5
		const val HUBER_DELTA_BLK_DPM = 3.5
		const val SIGMA_SVF_DEG = 3.5
		const val SIGMA_SVF_LEG_DEG = 5.0
		const val SIGMA_SVF_ARM_DEG = 7.0
		const val MIN_SVF_ANCHOR_SPACING_S = 8.0

		const val DB_FLOOR_DPM = 0.60
		const val Z_DB = 1.20
		const val CAP_RATE_DPM = 12.0
		const val LEARNED_AXIS_INFO_THRESH = 0.50

		const val FENCE_R_HIP_Y_MIN = 0.35
		const val FENCE_R_CHEST_Y_MIN = 0.50
		const val FENCE_DEADBAND_DEG = 25.0
		const val FENCE_HOLD_S = 20.0
		const val FENCE_SLEW_DPS = 0.25
		const val FENCE_MAX_INIT_SPREAD_DEG = 25.0

		private const val STFT_WY_ABS_MIN_DPM = 2.0
		private const val STFT_CONST_BIAS_MAX_DPM = 10.0
		private const val STFT_CONST_BIAS_HALF_DIFF_MAX_DPM = 3.5
		private const val MIN_BLK5_APPLY_BODY_LEG = 0L
		private const val MIN_BLK5_APPLY_ARM = 8L
		private const val ACTIVE_BLK5_STALE_S_BODY_LEG = 360.0
		private const val ACTIVE_BLK5_STALE_S_ARM = 240.0
		private const val ARM_HIGH_MOTION_OMEGA_DPS_SQ = 100.0
		private const val ARM_HIGH_MOTION_ACC_MPS2 = 0.35
		private const val ACTIVE_ARM_HIGH_MOTION_LIMIT_S = 20.0
		private const val ACTIVE_ARM_HIGH_MOTION_CAP_S = 40.0

		/**
		 * World-frame angular velocity vector (`deg/s`) from `dR = R_cur * R_prev^T` via SO(3) log map.
		 */
		fun safeSo3LogVec(
			rCur9: DoubleArray,
			rPrev9: DoubleArray,
			dtS: Double,
			outWorldOmegaDps3: DoubleArray,
		) {
			val dR0 = rCur9[0] * rPrev9[0] + rCur9[1] * rPrev9[1] + rCur9[2] * rPrev9[2]
			val dR1 = rCur9[0] * rPrev9[3] + rCur9[1] * rPrev9[4] + rCur9[2] * rPrev9[5]
			val dR2 = rCur9[0] * rPrev9[6] + rCur9[1] * rPrev9[7] + rCur9[2] * rPrev9[8]
			val dR3 = rCur9[3] * rPrev9[0] + rCur9[4] * rPrev9[1] + rCur9[5] * rPrev9[2]
			val dR4 = rCur9[3] * rPrev9[3] + rCur9[4] * rPrev9[4] + rCur9[5] * rPrev9[5]
			val dR5 = rCur9[3] * rPrev9[6] + rCur9[4] * rPrev9[7] + rCur9[5] * rPrev9[8]
			val dR6 = rCur9[6] * rPrev9[0] + rCur9[7] * rPrev9[1] + rCur9[8] * rPrev9[2]
			val dR7 = rCur9[6] * rPrev9[3] + rCur9[7] * rPrev9[4] + rCur9[8] * rPrev9[5]
			val dR8 = rCur9[6] * rPrev9[6] + rCur9[7] * rPrev9[7] + rCur9[8] * rPrev9[8]

			val w0 = dR7 - dR5
			val w1 = dR2 - dR6
			val w2 = dR3 - dR1
			val wn = sqrt(w0 * w0 + w1 * w1 + w2 * w2)
			val tr = dR0 + dR4 + dR8
			val theta = atan2(0.5 * wn, 0.5 * (tr - 1.0))
			val scale = if (wn > 1e-6) theta / max(wn, 1e-12) else 0.5
			val radToDps = RAD_TO_DEG / max(dtS, 1e-4)
			outWorldOmegaDps3[0] = w0 * scale * radToDps
			outWorldOmegaDps3[1] = w1 * scale * radToDps
			outWorldOmegaDps3[2] = w2 * scale * radToDps
		}

		/**
		 * Extracts unit world-up vector in PCB frame (row 1 of `R_pcb`).
		 */
		fun computeGpcbFromMat3(rPcb9: DoubleArray, outG3: DoubleArray) {
			val gx = rPcb9[3]
			val gy = rPcb9[4]
			val gz = rPcb9[5]
			val norm = max(sqrt(gx * gx + gy * gy + gz * gz), 1e-12)
			val inv = 1.0 / norm
			outG3[0] = gx * inv
			outG3[1] = gy * inv
			outG3[2] = gz * inv
		}

		/**
		 * Extracts unit world-up vector in PCB frame directly from quaternion `(x, y, z, w)`
		 * using the exact FP64 row-1 arithmetic of `IkMath.quatToMat3` + `computeGpcbFromMat3`,
		 * skipping the 6 unused elements on non-bin 200 Hz ticks.
		 */
		fun computeGpcbFromQuat(x: Double, y: Double, z: Double, w: Double, outG3: DoubleArray) {
			val n = sqrt(x * x + y * y + z * z + w * w)
			val inv = if (n > 1e-12) 1.0 / n else 1.0
			val qx = x * inv
			val qy = y * inv
			val qz = z * inv
			val qw = w * inv
			val xx = qx * qx
			val zz = qz * qz
			val xy = qx * qy
			val yz = qy * qz
			val xw = qx * qw
			val zw = qz * qw
			val gx = 2.0 * (xy + zw)
			val gy = 1.0 - 2.0 * (xx + zz)
			val gz = 2.0 * (yz - xw)
			val norm = max(sqrt(gx * gx + gy * gy + gz * gz), 1e-12)
			val invG = 1.0 / norm
			outG3[0] = gx * invG
			outG3[1] = gy * invG
			outG3[2] = gz * invG
		}

		/**
		 * Vertical yaw in degrees from a row-major 3x3 rotation matrix.
		 */
		@JvmOverloads
		fun verticalYawDegFromMat3(r9: DoubleArray, off: Int = 0): Double = IkMath.verticalYawDegFromMat3(r9, off)

		/**
		 * Standard iterative Cooley-Tukey radix-2 DIT FFT in-place.
		 * Expects precomputed `cosTable[k] = cos(2*PI*k/n)` and `sinTable[k] = -sin(2*PI*k/n)`
		 * for `k = 0 until n/2`, plus `bitRev` permutation of length `n`.
		 */
		fun radix2FftInPlace(
			re: DoubleArray,
			im: DoubleArray,
			n: Int,
			cosTable: DoubleArray,
			sinTable: DoubleArray,
			bitRev: IntArray,
		) {
			if (n <= 1 || (n and (n - 1)) != 0) return
			for (i in 0 until n) {
				val j = bitRev[i]
				if (i < j) {
					val tmpRe = re[i]
					re[i] = re[j]
					re[j] = tmpRe
					val tmpIm = im[i]
					im[i] = im[j]
					im[j] = tmpIm
				}
			}
			var len = 2
			while (len <= n) {
				val halfLen = len ushr 1
				val tableStep = n / len
				var i = 0
				while (i < n) {
					var k = 0
					for (j in 0 until halfLen) {
						val wr = cosTable[k]
						val wi = sinTable[k]
						val idxEven = i + j
						val idxOdd = idxEven + halfLen
						val oRe = re[idxOdd]
						val oIm = im[idxOdd]
						val tRe = wr * oRe - wi * oIm
						val tIm = wr * oIm + wi * oRe
						val eRe = re[idxEven]
						val eIm = im[idxEven]
						re[idxEven] = eRe + tRe
						im[idxEven] = eIm + tIm
						re[idxOdd] = eRe - tRe
						im[idxOdd] = eIm - tIm
						k += tableStep
					}
					i += len
				}
				len = len shl 1
			}
		}
	}

	@Volatile
	var enabled: Boolean = true

	@Volatile
	var torsoSafetyFenceEnabled: Boolean = true

	@Volatile
	var pausedForTracking: Boolean = false
		private set

	@Volatile
	var pausedForCalibration: Boolean = false
		private set

	@Volatile
	private var opticalSlotMaskBits: Int = 0

	fun getOpticalSlotMask(): Int = opticalSlotMaskBits

	fun setOpticalSlotMask(mask: Int) {
		opticalSlotMaskBits = mask and ((1 shl NUM_IMUS) - 1)
	}

	private inline fun isOpticalSlot(slot: Int, mask: Int): Boolean = ((mask ushr slot) and 1) != 0

	private val stateLock = Any()

	// Prior normal matrix diagonal (row-major 5x5)
	private val aPriorFlat = DoubleArray(RLS_MAT_SIZE)

	// Per-slot 5-state RLS + frequentist noise covariance (pre-allocated)
	private val aFlat = Array(NUM_IMUS) { DoubleArray(RLS_MAT_SIZE) }
	private val cVec = Array(NUM_IMUS) { DoubleArray(RLS_DIM) }
	private val xCur = Array(NUM_IMUS) { DoubleArray(RLS_DIM) }
	private val covBNoise = Array(NUM_IMUS) { DoubleArray(9) }
	private val lFlat = Array(NUM_IMUS) { DoubleArray(RLS_MAT_SIZE) }
	private val aInvFlat = Array(NUM_IMUS) { DoubleArray(RLS_MAT_SIZE) }
	private val aObsFlat = Array(NUM_IMUS) { DoubleArray(RLS_MAT_SIZE) }
	private val tmp3x5 = Array(NUM_IMUS) { DoubleArray(3 * RLS_DIM) }
	private val colSol = Array(NUM_IMUS) { DoubleArray(RLS_DIM) }
	private val phiPcb = Array(NUM_IMUS) { DoubleArray(3) }
	private val phiWalk = DoubleArray(NUM_IMUS)
	private val anyDataObserved = BooleanArray(NUM_IMUS)

	// SVF anchor tracking
	private val hasLastSvfObs = BooleanArray(NUM_IMUS)
	private val lastSvfUnwrappedDeg = DoubleArray(NUM_IMUS)
	private val lastSvfAnchorTimeS = DoubleArray(NUM_IMUS) { Double.NEGATIVE_INFINITY }

	// Cumulative telemetry & per-slot estimation cache
	private val estDriftDpm = DoubleArray(NUM_IMUS)
	private val appliedSeatedDeg = DoubleArray(NUM_IMUS)
	private val thetaPredDeg = DoubleArray(NUM_IMUS)
	private val learnedAxisCount = IntArray(NUM_IMUS)
	private val blk5AdmittedCount = LongArray(NUM_IMUS)
	private val lastAdmittedBlk5TimeS = DoubleArray(NUM_IMUS) { Double.NEGATIVE_INFINITY }
	private val highMotionSinceBlk5S = DoubleArray(NUM_IMUS)
	private val stftVetoCount = LongArray(NUM_IMUS)
	private val svfAnchorCount = LongArray(NUM_IMUS)

	// 25 Hz bin & 5 s block accumulation state (zero-alloc)
	private var totalTimeS = 0.0
	private var binAccumDtS = 0.0
	private var seatedActiveState = false
	private val blkSampleIdx = IntArray(NUM_IMUS)
	private val blkExpectedSamples = IntArray(NUM_IMUS) { BLK_SAMPLES }
	private val slotFreshThisTick = BooleanArray(NUM_IMUS)
	private val blkDtSum = DoubleArray(NUM_IMUS)
	private val hip5sAccSqRing = DoubleArray(BLK_SAMPLES)
	private val hip5sFreshRing = BooleanArray(BLK_SAMPLES)
	private var hip5sWriteIdx = 0
	private var hip5sCount = 0

	// 1.0 s (25-sample) rolling HIP accel RMS for time-aligned phi_walk separation
	private val hipWalkWinCap = 25
	private val hipWalkAccSqRing = DoubleArray(hipWalkWinCap)
	private var hipWalkRingIdx = 0
	private var hipWalkRingCount = 0
	private var hipWalkAccSqSum = 0.0
	private var hipWalkActiveNow = false

	private val prevSlotActive = BooleanArray(NUM_IMUS)
	private val hasValidGpcb = BooleanArray(NUM_IMUS)
	private val latestGPcb = Array(NUM_IMUS) { DoubleArray(3) }
	private val hasPrevBinR = BooleanArray(NUM_IMUS)
	private val prevBinR = Array(NUM_IMUS) { DoubleArray(9) }
	private val dtSincePrevR = DoubleArray(NUM_IMUS)

	private val blkFreshCount = IntArray(NUM_IMUS)
	private val blkGxBuf = DoubleArray(NUM_IMUS * BLK_SAMPLES)
	private val blkGyBuf = DoubleArray(NUM_IMUS * BLK_SAMPLES)
	private val blkGzBuf = DoubleArray(NUM_IMUS * BLK_SAMPLES)
	private val blkWySum = DoubleArray(NUM_IMUS)
	private val blkValidDtSum = DoubleArray(NUM_IMUS)
	private val blkWxzSqSum = DoubleArray(NUM_IMUS)
	private val blkAccSqSum = DoubleArray(NUM_IMUS)
	private val blkGsum = DoubleArray(NUM_IMUS * 3)

	// STFT 2048-pt scratch & per-slot 1500-sample circular buffers
	private val stftWyRing = Array(NUM_IMUS) { DoubleArray(STFT_WIN_CAP) }
	private val stftWriteIdx = IntArray(NUM_IMUS)
	private val stftCount = IntArray(NUM_IMUS)
	private val stftSeg = DoubleArray(STFT_WIN_CAP)
	private val stftWin = DoubleArray(STFT_WIN_CAP)
	private val stftHann1500 = DoubleArray(STFT_WIN_CAP)
	private var stftHann1500WSq = 0.0
	private val fftRe = DoubleArray(STFT_NFFT)
	private val fftIm = DoubleArray(STFT_NFFT)
	private val fftCos = DoubleArray(STFT_NFFT ushr 1)
	private val fftSin = DoubleArray(STFT_NFFT ushr 1)
	private val fftBitRev = IntArray(STFT_NFFT)

	private var lastStftPDc = 0.0
	private var lastStftPDcAc = 0.0
	private var lastStftPPost = 0.0
	private var lastStftDcSigned = 0.0
	private var lastStftStdWy = 0.0
	private var lastStftHalfDiffDpm = 0.0
	private var lastStftRatioDcPost = 0.0

	// Relaxed torso consensus safety fence state
	private var fenceArmed = false
	private var fenceLockedOut = false
	private val fenceExcessS = DoubleArray(3)
	private val torsoYEff = DoubleArray(3)

	// General hot-path scratches under stateLock
	private val rCurScratch = DoubleArray(9)
	private val omegaScratch = DoubleArray(3)
	private val gScratch = DoubleArray(3)
	private val hBlkScratch = DoubleArray(4)
	private val hSvfScratch = DoubleArray(RLS_DIM)
	private val jacobiMat = DoubleArray(9)

	// Double-buffered telemetry slots for lock-free snapshot publication
	private val telemetrySlots = Array(2) { createEmptyTelemetry() }
	private var telemetryWriteIdx = 0

	@Volatile
	var latestTelemetry: SeatedDriftTelemetry = createEmptyTelemetry()
		private set

	init {
		val invVarPcb = 1.0 / (SIGMA_PRIOR_PCB_DPM * SIGMA_PRIOR_PCB_DPM)
		val invVarWalk = 1.0 / (SIGMA_PRIOR_WALK_DPM * SIGMA_PRIOR_WALK_DPM)
		aPriorFlat[0] = invVarPcb
		aPriorFlat[6] = invVarPcb
		aPriorFlat[12] = invVarPcb
		aPriorFlat[18] = invVarWalk
		aPriorFlat[24] = LAM_C0

		for (k in 0 until NUM_IMUS) {
			System.arraycopy(aPriorFlat, 0, aFlat[k], 0, RLS_MAT_SIZE)
			val startIdx = initialBlkSampleIdx(k)
			blkSampleIdx[k] = startIdx
			blkExpectedSamples[k] = BLK_SAMPLES - startIdx
		}

		val halfN = STFT_NFFT ushr 1
		for (k in 0 until halfN) {
			val angle = 2.0 * PI * k / STFT_NFFT
			fftCos[k] = cos(angle)
			fftSin[k] = -sin(angle)
		}

		var logN = 0
		var tmpN = STFT_NFFT
		while (tmpN > 1) {
			logN++
			tmpN = tmpN ushr 1
		}
		for (i in 0 until STFT_NFFT) {
			var rev = 0
			var x = i
			for (b in 0 until logN) {
				rev = (rev shl 1) or (x and 1)
				x = x ushr 1
			}
			fftBitRev[i] = rev
		}

		var wSq = 0.0
		val denom = (STFT_WIN_CAP - 1).toDouble()
		for (i in 0 until STFT_WIN_CAP) {
			val w = 0.5 * (1.0 - cos(2.0 * PI * i / denom))
			stftHann1500[i] = w
			wSq += w * w
		}
		stftHann1500WSq = wSq

		publishTelemetryLocked()
	}

	private fun createEmptyTelemetry(): SeatedDriftTelemetry = SeatedDriftTelemetry(
		enabled = enabled,
		seatedPostureActive = false,
		activeSeatedCount = 0,
		estDriftDpm = DoubleArray(NUM_IMUS),
		appliedSeatedDeg = DoubleArray(NUM_IMUS),
		learnedAxisCount = IntArray(NUM_IMUS),
		bPcbNormDpm = DoubleArray(NUM_IMUS),
		bWalkDpm = DoubleArray(NUM_IMUS),
		blk5AdmittedCount = LongArray(NUM_IMUS),
		stftVetoCount = LongArray(NUM_IMUS),
		svfAnchorCount = LongArray(NUM_IMUS),
	)

	private fun isSlotActive(slot: Int, hasWaist: Boolean, hasLeftArm: Boolean, hasRightArm: Boolean): Boolean = when (slot) {
		IkDefaults.IMU_WAIST -> hasWaist
		IkDefaults.IMU_L_UA -> hasLeftArm
		IkDefaults.IMU_R_UA -> hasRightArm
		else -> true
	}

	private fun initialBlkSampleIdx(slot: Int): Int = if (staggerBlocks) (slot * 14) % BLK_SAMPLES else 0

	private fun resetSlotBlockAccumulatorsLocked(slot: Int) {
		blkSampleIdx[slot] = 0
		blkExpectedSamples[slot] = BLK_SAMPLES
		blkDtSum[slot] = 0.0
		blkFreshCount[slot] = 0
		blkWySum[slot] = 0.0
		blkValidDtSum[slot] = 0.0
		blkWxzSqSum[slot] = 0.0
		blkAccSqSum[slot] = 0.0
		val gOff = slot * 3
		blkGsum[gOff] = 0.0
		blkGsum[gOff + 1] = 0.0
		blkGsum[gOff + 2] = 0.0
	}

	private fun resetBlockAccumulatorsLocked() {
		hip5sWriteIdx = 0
		hip5sCount = 0
		hip5sAccSqRing.fill(0.0)
		hip5sFreshRing.fill(false)
		for (k in 0 until NUM_IMUS) {
			resetSlotBlockAccumulatorsLocked(k)
			val startIdx = initialBlkSampleIdx(k)
			blkSampleIdx[k] = startIdx
			blkExpectedSamples[k] = BLK_SAMPLES - startIdx
		}
	}

	private fun resetHipWalkWindowLocked() {
		hipWalkRingIdx = 0
		hipWalkRingCount = 0
		hipWalkAccSqSum = 0.0
		hipWalkActiveNow = false
		hipWalkAccSqRing.fill(0.0)
	}

	private fun clearStftSlotLocked(slot: Int) {
		stftWriteIdx[slot] = 0
		stftCount[slot] = 0
	}

	private fun resetPartialBlockLocked() {
		binAccumDtS = 0.0
		resetBlockAccumulatorsLocked()
		resetHipWalkWindowLocked()
		for (k in 0 until NUM_IMUS) {
			hasPrevBinR[k] = false
			dtSincePrevR[k] = 0.0
		}
	}

	private fun clearAllTransientSignalsLocked() {
		resetPartialBlockLocked()
		for (k in 0 until NUM_IMUS) {
			clearStftSlotLocked(k)
		}
	}

	private fun resetFenceLocked() {
		fenceArmed = false
		fenceLockedOut = false
		fenceExcessS[0] = 0.0
		fenceExcessS[1] = 0.0
		fenceExcessS[2] = 0.0
	}

	private fun solveRlsAndNoiseCov(slot: Int) {
		val a = aFlat[slot]
		val c = cVec[slot]
		val x = xCur[slot]
		val l = lFlat[slot]
		val aInv = aInvFlat[slot]
		val aObs = aObsFlat[slot]
		val tmp = tmp3x5[slot]
		val sol = colSol[slot]
		val cov = covBNoise[slot]

		if (!IkMath.solveSpdCholeskyInPlace(RLS_DIM, a, c, x, l, regEps = 1e-12)) {
			return
		}

		for (j in 0 until RLS_DIM) {
			for (i in 0 until RLS_DIM) {
				var s = if (i == j) 1.0 else 0.0
				val iOff = i * RLS_DIM
				for (k in 0 until i) {
					s -= l[iOff + k] * sol[k]
				}
				sol[i] = s / l[iOff + i]
			}
			for (i in (RLS_DIM - 1) downTo 0) {
				var s = sol[i]
				for (k in (i + 1) until RLS_DIM) {
					s -= l[k * RLS_DIM + i] * sol[k]
				}
				sol[i] = s / l[i * RLS_DIM + i]
			}
			for (i in 0 until RLS_DIM) {
				aInv[i * RLS_DIM + j] = sol[i]
			}
		}

		for (idx in 0 until RLS_MAT_SIZE) {
			aObs[idx] = a[idx] - aPriorFlat[idx]
		}

		for (r in 0 until 3) {
			val rOff = r * RLS_DIM
			for (col in 0 until RLS_DIM) {
				var s = 0.0
				for (k in 0 until RLS_DIM) {
					s += aInv[rOff + k] * aObs[k * RLS_DIM + col]
				}
				tmp[rOff + col] = s
			}
		}

		for (r in 0 until 3) {
			val rOff = r * RLS_DIM
			for (col in 0 until 3) {
				var s = 0.0
				for (k in 0 until RLS_DIM) {
					s += tmp[rOff + k] * aInv[k * RLS_DIM + col]
				}
				cov[r * 3 + col] = s
			}
		}

		for (r in 0 until 3) {
			for (col in (r + 1) until 3) {
				val sym = 0.5 * (cov[r * 3 + col] + cov[col * 3 + r])
				cov[r * 3 + col] = sym
				cov[col * 3 + r] = sym
			}
		}

		learnedAxisCount[slot] = countLearnedAxes(slot)
	}

	private fun jacobiStep(p: Int, q: Int, m: DoubleArray) {
		val pqIdx = p * 3 + q
		val apq = m[pqIdx]
		if (abs(apq) <= 1e-15) return
		val ppIdx = p * 3 + p
		val qqIdx = q * 3 + q
		val app = m[ppIdx]
		val aqq = m[qqIdx]
		val tau = (aqq - app) / (2.0 * apq)
		val t = if (tau >= 0.0) {
			1.0 / (tau + sqrt(1.0 + tau * tau))
		} else {
			-1.0 / (-tau + sqrt(1.0 + tau * tau))
		}
		val c = 1.0 / sqrt(1.0 + t * t)
		val s = t * c
		m[ppIdx] = app - t * apq
		m[qqIdx] = aqq + t * apq
		m[pqIdx] = 0.0
		m[q * 3 + p] = 0.0

		val r = 3 - p - q
		val rpIdx = r * 3 + p
		val rqIdx = r * 3 + q
		val arp = m[rpIdx]
		val arq = m[rqIdx]
		val newRp = c * arp - s * arq
		val newRq = s * arp + c * arq
		m[rpIdx] = newRp
		m[p * 3 + r] = newRp
		m[rqIdx] = newRq
		m[q * 3 + r] = newRq
	}

	private fun countLearnedAxes(slot: Int): Int {
		val aObs = aObsFlat[slot]
		val m = jacobiMat
		for (r in 0 until 3) {
			for (c in 0 until 3) {
				m[r * 3 + c] = 0.5 * (aObs[r * RLS_DIM + c] + aObs[c * RLS_DIM + r])
			}
		}
		for (sweep in 0 until 25) {
			jacobiStep(0, 1, m)
			jacobiStep(0, 2, m)
			jacobiStep(1, 2, m)
		}
		var count = 0
		if (m[0] >= LEARNED_AXIS_INFO_THRESH) count++
		if (m[4] >= LEARNED_AXIS_INFO_THRESH) count++
		if (m[8] >= LEARNED_AXIS_INFO_THRESH) count++
		return count
	}

	private fun schurMarginalizeC0Only(slot: Int) {
		val a = aFlat[slot]
		val c = cVec[slot]
		val aCC = max(a[4 * RLS_DIM + 4], 1e-9)
		val c4 = c[4]
		for (i in 0 until 4) {
			val ai4 = a[i * RLS_DIM + 4]
			val gain = ai4 / aCC
			c[i] -= gain * c4
			val iOff = i * RLS_DIM
			for (j in 0 until 4) {
				a[iOff + j] -= gain * a[j * RLS_DIM + 4]
			}
		}
		for (i in 0 until RLS_DIM) {
			a[4 * RLS_DIM + i] = 0.0
			a[i * RLS_DIM + 4] = 0.0
		}
		a[4 * RLS_DIM + 4] = LAM_C0
		c[4] = 0.0
		val p = phiPcb[slot]
		p[0] = 0.0
		p[1] = 0.0
		p[2] = 0.0
		phiWalk[slot] = 0.0
	}

	private fun schurResetC0(slot: Int) {
		schurMarginalizeC0Only(slot)
		hasLastSvfObs[slot] = false
		lastSvfUnwrappedDeg[slot] = 0.0
		lastSvfAnchorTimeS[slot] = Double.NEGATIVE_INFINITY
	}

	private fun schurMarginalizeBWalk(slot: Int) {
		val a = aFlat[slot]
		val c = cVec[slot]
		val aWW = max(a[3 * RLS_DIM + 3], 1e-9)
		val c3 = c[3]
		for (i in 0 until RLS_DIM) {
			if (i == 3) continue
			val ai3 = a[i * RLS_DIM + 3]
			val gain = ai3 / aWW
			c[i] -= gain * c3
			val iOff = i * RLS_DIM
			for (j in 0 until RLS_DIM) {
				if (j == 3) continue
				a[iOff + j] -= gain * a[3 * RLS_DIM + j]
			}
		}
		for (i in 0 until RLS_DIM) {
			a[3 * RLS_DIM + i] = 0.0
			a[i * RLS_DIM + 3] = 0.0
		}
		a[3 * RLS_DIM + 3] = aPriorFlat[3 * RLS_DIM + 3]
		c[3] = 0.0
	}

	private fun evalShrinkageLocked(slot: Int, g3: DoubleArray): Double {
		if (!g3[0].isFinite() || !g3[1].isFinite() || !g3[2].isFinite()) return 0.0
		val b = xCur[slot]
		if (!b[0].isFinite() || !b[1].isFinite() || !b[2].isFinite()) return 0.0
		val rRaw = g3[0] * b[0] + g3[1] * b[1] + g3[2] * b[2]
		val cov = covBNoise[slot]
		val aInv = aInvFlat[slot]
		val cg0 = cov[0] * g3[0] + cov[1] * g3[1] + cov[2] * g3[2]
		val cg1 = cov[3] * g3[0] + cov[4] * g3[1] + cov[5] * g3[2]
		val cg2 = cov[6] * g3[0] + cov[7] * g3[1] + cov[8] * g3[2]
		val varNoise = g3[0] * cg0 + g3[1] * cg1 + g3[2] * cg2
		// Always include posterior A^-1 variance so unobserved orthogonal b_perp axes retain true prior uncertainty even when blk5 >= 1.
		val ag0 = aInv[0] * g3[0] + aInv[1] * g3[1] + aInv[2] * g3[2]
		val ag1 = aInv[RLS_DIM] * g3[0] + aInv[RLS_DIM + 1] * g3[1] + aInv[RLS_DIM + 2] * g3[2]
		val ag2 = aInv[2 * RLS_DIM] * g3[0] + aInv[2 * RLS_DIM + 1] * g3[1] + aInv[2 * RLS_DIM + 2] * g3[2]
		val varPost = g3[0] * ag0 + g3[1] * ag1 + g3[2] * ag2
		val varR = max(varNoise, varPost)
		if (!rRaw.isFinite() || !varR.isFinite()) return 0.0
		val sigR = sqrt(max(0.0, varR))
		val dbEff = max(DB_FLOOR_DPM, Z_DB * sigR)
		val absRaw = abs(rRaw)
		if (absRaw <= dbEff) return 0.0
		val ratio = dbEff / absRaw
		val gain = max(0.0, 1.0 - ratio * ratio)
		val mag = min(CAP_RATE_DPM, absRaw * gain)
		return if (rRaw >= 0.0) mag else -mag
	}

	private fun computeStftStatsLocked(n: Int) {
		var sum = 0.0
		var half1Sum = 0.0
		var half2Sum = 0.0
		val halfIdx = n ushr 1
		for (i in 0 until n) {
			val v = stftSeg[i]
			sum += v
			if (i < halfIdx) half1Sum += v else half2Sum += v
		}
		val dcSigned = sum / n
		val halfDiffDpm = if (halfIdx > 0 && n > halfIdx) {
			abs(half2Sum / (n - halfIdx) - half1Sum / halfIdx)
		} else {
			0.0
		}
		var sqDiffSum = 0.0
		for (i in 0 until n) {
			val d = stftSeg[i] - dcSigned
			sqDiffSum += d * d
		}
		val stdWy = sqrt(sqDiffSum / n)

		var wSq = 0.0
		if (n == STFT_WIN_CAP) {
			System.arraycopy(stftHann1500, 0, stftWin, 0, STFT_WIN_CAP)
			wSq = stftHann1500WSq
		} else {
			val denom = (n - 1).toDouble()
			for (i in 0 until n) {
				val w = 0.5 * (1.0 - cos(2.0 * PI * i / denom))
				stftWin[i] = w
				wSq += w * w
			}
		}

		for (i in 0 until n) {
			val w = stftWin[i]
			val s = stftSeg[i]
			fftRe[i] = s * w
			fftIm[i] = (s - dcSigned) * w
		}
		for (i in n until STFT_NFFT) {
			fftRe[i] = 0.0
			fftIm[i] = 0.0
		}

		radix2FftInPlace(fftRe, fftIm, STFT_NFFT, fftCos, fftSin, fftBitRev)

		val psdScale = 2.0 / (SAMPLE_HZ * max(wSq, 1e-12))
		val df = SAMPLE_HZ / STFT_NFFT
		val halfN = STFT_NFFT ushr 1

		var pDc = 0.0
		var pDcAc = 0.0
		var pPost = 0.0

		// k = 0 (halved one-sided DC bin)
		val u0 = fftRe[0]
		pDc += (0.5 * psdScale * u0 * u0) * df

		for (k in 1 until halfN) {
			val km = STFT_NFFT - k
			val reK = fftRe[k]
			val imK = fftIm[k]
			val reM = fftRe[km]
			val imM = fftIm[km]
			val reSum = reK + reM
			val reDiff = reM - reK
			val imSum = imK + imM
			val imDiff = imK - imM
			val uPow2 = 0.25 * (reSum * reSum + imDiff * imDiff)
			val vPow2 = 0.25 * (imSum * imSum + reDiff * reDiff)
			val f = k * df
			if (f < STFT_DC_MAX_HZ) {
				pDc += (psdScale * uPow2) * df
				pDcAc += (psdScale * vPow2) * df
			}
			if (f >= STFT_POST_MIN_HZ && f < STFT_POST_MAX_HZ) {
				pPost += (psdScale * vPow2) * df
			}
		}

		val fNyq = halfN * df
		if (fNyq < STFT_DC_MAX_HZ) {
			val uN = fftRe[halfN]
			pDc += (0.5 * psdScale * uN * uN) * df
		}
		if (fNyq >= STFT_POST_MIN_HZ && fNyq < STFT_POST_MAX_HZ) {
			val vN = fftIm[halfN]
			pPost += (psdScale * vN * vN) * df
		}

		lastStftPDc = pDc
		lastStftPDcAc = pDcAc
		lastStftPPost = pPost
		lastStftDcSigned = dcSigned
		lastStftStdWy = stdWy
		lastStftHalfDiffDpm = halfDiffDpm
		lastStftRatioDcPost = pDc / (pPost + 1.0)
	}

	/**
	 * Direct STFT `p_dc / (p_post + 1.0)` diagnostic helper matching internal `blk5` FFT parity.
	 */
	fun computeStftRatioDcPost(samplesDpm: DoubleArray, count: Int): Double {
		synchronized(stateLock) {
			val n = min(count, min(samplesDpm.size, STFT_WIN_CAP))
			if (n <= 1) return 0.0
			System.arraycopy(samplesDpm, 0, stftSeg, 0, n)
			computeStftStatsLocked(n)
			return lastStftRatioDcPost
		}
	}

	private fun pushSampleToStftLocked(slot: Int, wyDpm: Double) {
		val ring = stftWyRing[slot]
		var wIdx = stftWriteIdx[slot]
		var cnt = stftCount[slot]
		ring[wIdx] = wyDpm
		wIdx++
		if (wIdx == STFT_WIN_CAP) wIdx = 0
		if (cnt < STFT_WIN_CAP) cnt++
		stftWriteIdx[slot] = wIdx
		stftCount[slot] = cnt
	}

	private fun pushHipWalkSampleLocked(accNormMps2: Double) {
		val acc2 = accNormMps2 * accNormMps2
		val idx = hipWalkRingIdx
		if (hipWalkRingCount == hipWalkWinCap) {
			hipWalkAccSqSum = max(0.0, hipWalkAccSqSum - hipWalkAccSqRing[idx])
		} else {
			hipWalkRingCount++
		}
		hipWalkAccSqRing[idx] = acc2
		hipWalkAccSqSum += acc2
		var nextIdx = idx + 1
		if (nextIdx == hipWalkWinCap) nextIdx = 0
		hipWalkRingIdx = nextIdx
		val rms = sqrt(max(0.0, hipWalkAccSqSum) / hipWalkRingCount)
		hipWalkActiveNow = rms > BLK_DYN_HIP_ACC_MAX_MPS2
	}

	private fun computeHipDynamicOkLocked(): Boolean {
		var freshCnt = 0
		var accSqSum = 0.0
		for (i in 0 until hip5sCount) {
			if (hip5sFreshRing[i]) {
				freshCnt++
				accSqSum += hip5sAccSqRing[i]
			}
		}
		if (freshCnt <= 0) return true
		val hipRms5s = sqrt(max(0.0, accSqSum) / freshCnt)
		return hipRms5s <= BLK_DYN_HIP_ACC_MAX_MPS2
	}

	private fun evaluateSlotBlk5Locked(k: Int, hipDynamicOk: Boolean, hasWaist: Boolean, freshNow: Boolean) {
		val blkDtS = blkDtSum[k]
		val alpha = if (blkDtS > 0.0) exp(-blkDtS / TAU_FORGET_S) else 1.0

		if (anyDataObserved[k] && blkDtS > 0.0) {
			val a = aFlat[k]
			val c = cVec[k]
			for (idx in 0 until RLS_MAT_SIZE) {
				val aObs = a[idx] - aPriorFlat[idx]
				a[idx] = aPriorFlat[idx] + alpha * aObs
			}
			for (i in 0 until RLS_DIM) {
				c[i] *= alpha
			}
		}

		val nFresh = blkFreshCount[k]
		val validDt = blkValidDtSum[k]
		val expSamples = max(1, blkExpectedSamples[k])
		val freshFrac = nFresh.toDouble() / expSamples
		var admitted = false
		if (hipDynamicOk &&
			nFresh >= 2 &&
			validDt > 1e-6 &&
			freshFrac >= BLK_MIN_FRESH_FRAC
		) {
			val gOff = k * 3
			val gmx = blkGsum[gOff]
			val gmy = blkGsum[gOff + 1]
			val gmz = blkGsum[gOff + 2]
			val gNorm = sqrt(gmx * gmx + gmy * gmy + gmz * gmz)
			if (gNorm > 1e-9) {
				val invGNorm = 1.0 / gNorm
				val gbx = gmx * invGNorm
				val gby = gmy * invGNorm
				val gbz = gmz * invGNorm

				val bufOff = k * BLK_SAMPLES
				var maxTiltDeg = 0.0
				for (i in 0 until nFresh) {
					val idx = bufOff + i
					val gx = blkGxBuf[idx]
					val gy = blkGyBuf[idx]
					val gz = blkGzBuf[idx]
					val cx = gy * gbz - gz * gby
					val cy = gz * gbx - gx * gbz
					val cz = gx * gby - gy * gbx
					val dot = gx * gbx + gy * gby + gz * gbz
					val tiltDeg = atan2(sqrt(cx * cx + cy * cy + cz * cz), dot) * RAD_TO_DEG
					if (tiltDeg > maxTiltDeg) maxTiltDeg = tiltDeg
				}

				val wxzRms = sqrt(blkWxzSqSum[k] / nFresh)
				val accRms = sqrt(blkAccSqSum[k] / nFresh)
				val wyBlkMean = blkWySum[k] / validDt
				if (maxTiltDeg < BLK_MAX_TILT_EXCURSION_DEG &&
					wxzRms < BLK_MAX_WXZ_RMS_DPS &&
					accRms < BLK_MAX_ACC_RMS_MPS2 &&
					abs(wyBlkMean) < BLK_MAX_WY_ABS_DPM
				) {
					var vetoed = false
					if (abs(wyBlkMean) > STFT_WY_ABS_MIN_DPM) {
						val stftN = stftCount[k]
						if (stftN >= STFT_MIN_SAMPLES) {
							val ring = stftWyRing[k]
							val start = if (stftN < STFT_WIN_CAP) 0 else stftWriteIdx[k]
							val firstPart = min(stftN, STFT_WIN_CAP - start)
							System.arraycopy(ring, start, stftSeg, 0, firstPart)
							if (firstPart < stftN) {
								System.arraycopy(ring, 0, stftSeg, firstPart, stftN - firstPart)
							}
							computeStftStatsLocked(stftN)
							val ratioDcAcPost = lastStftPDcAc / (lastStftPPost + 1.0)
							val isStationaryConstantBias =
								(abs(lastStftDcSigned) <= STFT_CONST_BIAS_MAX_DPM) &&
									(abs(wyBlkMean) <= STFT_CONST_BIAS_MAX_DPM) &&
									(lastStftHalfDiffDpm <= STFT_CONST_BIAS_HALF_DIFF_MAX_DPM) &&
									(ratioDcAcPost <= STFT_RATIO_VETO)
							if (!isStationaryConstantBias && lastStftRatioDcPost > STFT_RATIO_VETO) {
								vetoed = true
								stftVetoCount[k]++
							}
						}
					}

					if (!vetoed) {
						val h = hBlkScratch
						h[0] = gbx
						h[1] = gby
						h[2] = gbz
						h[3] = 0.0

						val x = xCur[k]
						val yPred = gbx * x[0] + gby * x[1] + gbz * x[2]
						val absRes = abs(wyBlkMean - yPred)
						val huber = if (absRes <= HUBER_DELTA_BLK_DPM) 1.0 else HUBER_DELTA_BLK_DPM / max(absRes, 1e-6)
						val baseBlkSigma = if (expSamples < BLK_SAMPLES) {
							SIGMA_BLK_DPM * sqrt(BLK_SAMPLES.toDouble() / expSamples)
						} else {
							SIGMA_BLK_DPM
						}
						val sigEff = baseBlkSigma * (1.0 + 0.35 * (wxzRms / 1.5))
						val w = huber / (sigEff * sigEff)

						val a = aFlat[k]
						val c = cVec[k]
						for (i in 0 until 3) {
							val hi = h[i]
							c[i] += w * hi * wyBlkMean
							val iOff = i * RLS_DIM
							for (j in 0 until 3) {
								a[iOff + j] += w * hi * h[j]
							}
						}
						anyDataObserved[k] = true
						blk5AdmittedCount[k]++
						lastAdmittedBlk5TimeS[k] = totalTimeS
						highMotionSinceBlk5S[k] = 0.0
						admitted = true
					}
				}
			}
		}

		if (admitted || anyDataObserved[k]) {
			solveRlsAndNoiseCov(k)
			if (freshNow && hasValidGpcb[k]) {
				estDriftDpm[k] = evalShrinkageLocked(k, latestGPcb[k])
			}
		}

		resetSlotBlockAccumulatorsLocked(k)

		if (!hasWaist && k == IkDefaults.IMU_HIP) {
			estDriftDpm[IkDefaults.IMU_WAIST] = estDriftDpm[IkDefaults.IMU_HIP]
			appliedSeatedDeg[IkDefaults.IMU_WAIST] = appliedSeatedDeg[IkDefaults.IMU_HIP]
			learnedAxisCount[IkDefaults.IMU_WAIST] = learnedAxisCount[IkDefaults.IMU_HIP]
			blk5AdmittedCount[IkDefaults.IMU_WAIST] = blk5AdmittedCount[IkDefaults.IMU_HIP]
			stftVetoCount[IkDefaults.IMU_WAIST] = stftVetoCount[IkDefaults.IMU_HIP]
			svfAnchorCount[IkDefaults.IMU_WAIST] = svfAnchorCount[IkDefaults.IMU_HIP]
		}
	}

	private fun computeCircularMedian3Deg(a0: Double, a1: Double, a2: Double): Double {
		val r0 = a0 / RAD_TO_DEG
		val r1 = a1 / RAD_TO_DEG
		val r2 = a2 / RAD_TO_DEG
		val sumSin = sin(r0) + sin(r1) + sin(r2)
		val sumCos = cos(r0) + cos(r1) + cos(r2)
		val mu = atan2(sumSin, sumCos) * RAD_TO_DEG
		val d0 = IkMath.wrapDeg(a0 - mu)
		val d1 = IkMath.wrapDeg(a1 - mu)
		val d2 = IkMath.wrapDeg(a2 - mu)
		val dMed = when {
			(d0 - d1) * (d2 - d0) >= 0.0 -> d0
			(d1 - d0) * (d2 - d1) >= 0.0 -> d1
			else -> d2
		}
		return IkMath.wrapDeg(mu + dMed)
	}

	private fun stepTorsoFenceLocked(
		dt: Double,
		hasWaist: Boolean,
		freshMask: BooleanArray,
		adjYawDeg: DoubleArray,
		adjUpY: DoubleArray,
		curAppliedYawDeg: DoubleArray,
		outDeltaAppliedDeg: DoubleArray,
		opticalMask: Int,
	) {
		if (!torsoSafetyFenceEnabled || !hasWaist) {
			resetFenceLocked()
			return
		}
		if (!freshMask[0] || !freshMask[1] || !freshMask[2]) return
		val up0 = adjUpY[0]
		val up1 = adjUpY[1]
		val up2 = adjUpY[2]
		val y0 = adjYawDeg[0]
		val y1 = adjYawDeg[1]
		val y2 = adjYawDeg[2]
		val a0 = curAppliedYawDeg[0]
		val a1 = curAppliedYawDeg[1]
		val a2 = curAppliedYawDeg[2]
		if (!up0.isFinite() ||
			!up1.isFinite() ||
			!up2.isFinite() ||
			!y0.isFinite() ||
			!y1.isFinite() ||
			!y2.isFinite() ||
			!a0.isFinite() ||
			!a1.isFinite() ||
			!a2.isFinite()
		) {
			return
		}
		if (up0 <= FENCE_R_HIP_Y_MIN || up1 <= FENCE_R_HIP_Y_MIN || up2 <= FENCE_R_CHEST_Y_MIN) {
			fenceExcessS[0] = 0.0
			fenceExcessS[1] = 0.0
			fenceExcessS[2] = 0.0
			return
		}

		torsoYEff[0] = IkMath.wrapDeg(y0 + a0)
		torsoYEff[1] = IkMath.wrapDeg(y1 + a1)
		torsoYEff[2] = IkMath.wrapDeg(y2 + a2)

		if (!fenceArmed) {
			if (fenceLockedOut) return
			val d01 = abs(IkMath.wrapDeg(torsoYEff[0] - torsoYEff[1]))
			val d02 = abs(IkMath.wrapDeg(torsoYEff[0] - torsoYEff[2]))
			val d12 = abs(IkMath.wrapDeg(torsoYEff[1] - torsoYEff[2]))
			val spread = max(d01, max(d02, d12))
			if (spread <= FENCE_MAX_INIT_SPREAD_DEG) {
				fenceArmed = true
			} else {
				fenceLockedOut = true
				return
			}
		}

		val refY = computeCircularMedian3Deg(torsoYEff[0], torsoYEff[1], torsoYEff[2])
		val maxSlew = FENCE_SLEW_DPS * dt
		for (k in 0 until 3) {
			if (isOpticalSlot(k, opticalMask)) {
				fenceExcessS[k] = 0.0
				continue
			}
			val err = IkMath.wrapDeg(torsoYEff[k] - refY)
			val absErr = abs(err)
			if (absErr > FENCE_DEADBAND_DEG) {
				fenceExcessS[k] += dt
				if (fenceExcessS[k] >= FENCE_HOLD_S) {
					val stepMag = min(absErr - FENCE_DEADBAND_DEG, maxSlew)
					val fenceDelta = if (err > 0.0) -stepMag else stepMag
					outDeltaAppliedDeg[k] += fenceDelta
					appliedSeatedDeg[k] += fenceDelta
				}
			} else if (absErr <= FENCE_DEADBAND_DEG - 1.0) {
				fenceExcessS[k] = 0.0
			}
		}
	}

	/**
	 * Advances the estimator by `dtS` seconds on the hot loop with zero heap allocations.
	 */
	@JvmOverloads
	fun stepTick(
		dtS: Double,
		seatedPosture: Boolean,
		hasWaist: Boolean,
		hasLeftArm: Boolean,
		hasRightArm: Boolean,
		rawQx: DoubleArray,
		rawQy: DoubleArray,
		rawQz: DoubleArray,
		rawQw: DoubleArray,
		accNormMps2: DoubleArray,
		freshMask: BooleanArray,
		adjYawDeg: DoubleArray,
		adjUpY: DoubleArray,
		curAppliedYawDeg: DoubleArray,
		outDeltaAppliedDeg: DoubleArray,
		opticalSlotMask: Int = opticalSlotMaskBits,
	) {
		val effOpticalMask = opticalSlotMask and ((1 shl NUM_IMUS) - 1)
		opticalSlotMaskBits = effOpticalMask
		for (k in 0 until NUM_IMUS) {
			outDeltaAppliedDeg[k] = 0.0
		}
		if (!enabled || pausedForTracking || pausedForCalibration || !dtS.isFinite() || dtS <= 0.0) {
			synchronized(stateLock) {
				val desiredActivePosture = enabled && !pausedForTracking && !pausedForCalibration && seatedActiveState
				if (latestTelemetry.enabled != enabled || latestTelemetry.seatedPostureActive != desiredActivePosture) {
					if (!enabled) {
						seatedActiveState = false
						clearAllTransientSignalsLocked()
						resetFenceLocked()
					}
					publishTelemetryLocked()
				}
			}
			return
		}

		synchronized(stateLock) {
			val gapDetected = dtS > MAX_STEP_DT_S
			val dt = if (gapDetected) MAX_STEP_DT_S else dtS
			if (gapDetected) {
				clearAllTransientSignalsLocked()
				resetFenceLocked()
			}

			val prevSeated = seatedActiveState
			seatedActiveState = seatedPosture
			if (prevSeated != seatedPosture) {
				resetFenceLocked()
			}

			totalTimeS += dt
			binAccumDtS += dt
			val runBin = binAccumDtS >= BIN_TRIGGER_S
			val binDt = if (runBin) {
				val b = binAccumDtS
				binAccumDtS = 0.0
				b
			} else {
				0.0
			}

			val dtMin = dt / 60.0
			if (runBin) {
				var hipFresh: Boolean
				var acc0: Double
				if (!isOpticalSlot(IkDefaults.IMU_HIP, effOpticalMask)) {
					hipFresh = freshMask[0] && accNormMps2[0].isFinite()
					acc0 = if (hipFresh) abs(accNormMps2[0]) else 0.0
				} else {
					// M1 (Vive HIP) fallback: pick first available physical IMU accel in
					// [WAIST(1), CHEST(2), max(L_TH(3), R_TH(4))] so walking veto stays active.
					hipFresh = false
					acc0 = 0.0
					if (hasWaist &&
						!isOpticalSlot(IkDefaults.IMU_WAIST, effOpticalMask) &&
						freshMask[IkDefaults.IMU_WAIST] &&
						accNormMps2[IkDefaults.IMU_WAIST].isFinite()
					) {
						hipFresh = true
						acc0 = abs(accNormMps2[IkDefaults.IMU_WAIST])
					} else if (!isOpticalSlot(IkDefaults.IMU_CHEST, effOpticalMask) &&
						freshMask[IkDefaults.IMU_CHEST] &&
						accNormMps2[IkDefaults.IMU_CHEST].isFinite()
					) {
						hipFresh = true
						acc0 = abs(accNormMps2[IkDefaults.IMU_CHEST])
					} else {
						var bestTh = -1.0
						if (!isOpticalSlot(IkDefaults.IMU_L_THIGH, effOpticalMask) &&
							freshMask[IkDefaults.IMU_L_THIGH] &&
							accNormMps2[IkDefaults.IMU_L_THIGH].isFinite()
						) {
							bestTh = max(bestTh, abs(accNormMps2[IkDefaults.IMU_L_THIGH]))
						}
						if (!isOpticalSlot(IkDefaults.IMU_R_THIGH, effOpticalMask) &&
							freshMask[IkDefaults.IMU_R_THIGH] &&
							accNormMps2[IkDefaults.IMU_R_THIGH].isFinite()
						) {
							bestTh = max(bestTh, abs(accNormMps2[IkDefaults.IMU_R_THIGH]))
						}
						if (bestTh >= 0.0) {
							hipFresh = true
							acc0 = bestTh
						}
					}
				}
				hip5sAccSqRing[hip5sWriteIdx] = acc0 * acc0
				hip5sFreshRing[hip5sWriteIdx] = hipFresh
				var nextHip5Idx = hip5sWriteIdx + 1
				if (nextHip5Idx == BLK_SAMPLES) nextHip5Idx = 0
				hip5sWriteIdx = nextHip5Idx
				if (hip5sCount < BLK_SAMPLES) hip5sCount++
				if (hipFresh) {
					pushHipWalkSampleLocked(acc0)
				}
			}

			val hipPhaseBase = blkSampleIdx[0]
			for (k in 0 until NUM_IMUS) {
				val opticalK = isOpticalSlot(k, effOpticalMask)
				val active = !opticalK && isSlotActive(k, hasWaist, hasLeftArm, hasRightArm)
				if (!active) {
					if (prevSlotActive[k]) {
						prevSlotActive[k] = false
						hasPrevBinR[k] = false
						dtSincePrevR[k] = 0.0
						highMotionSinceBlk5S[k] = 0.0
						clearStftSlotLocked(k)
						resetSlotBlockAccumulatorsLocked(k)
						val startIdx = initialBlkSampleIdx(k)
						blkSampleIdx[k] = startIdx
						blkExpectedSamples[k] = BLK_SAMPLES - startIdx
					}
					slotFreshThisTick[k] = false
					estDriftDpm[k] = 0.0
					if (opticalK) {
						outDeltaAppliedDeg[k] = 0.0
						appliedSeatedDeg[k] = 0.0
						thetaPredDeg[k] = 0.0
					}
					continue
				}
				if (!prevSlotActive[k]) {
					prevSlotActive[k] = true
					val startIdx = if (staggerBlocks) (hipPhaseBase + k * 14) % BLK_SAMPLES else hipPhaseBase
					blkSampleIdx[k] = startIdx
					blkExpectedSamples[k] = BLK_SAMPLES - startIdx
				}

				val qx = rawQx[k]
				val qy = rawQy[k]
				val qz = rawQz[k]
				val qw = rawQw[k]
				val quatFinite = qx.isFinite() &&
					qy.isFinite() &&
					qz.isFinite() &&
					qw.isFinite() &&
					(qx * qx + qy * qy + qz * qz + qw * qw > 1e-12)
				val freshK = freshMask[k] && quatFinite
				slotFreshThisTick[k] = freshK

				if (freshK || !hasValidGpcb[k]) {
					if (quatFinite) {
						val gSlot = latestGPcb[k]
						if (runBin && freshK) {
							IkMath.quatToMat3(qx, qy, qz, qw, rCurScratch, 0)
							computeGpcbFromMat3(rCurScratch, gSlot)
						} else {
							computeGpcbFromQuat(qx, qy, qz, qw, gSlot)
						}
						hasValidGpcb[k] = true
					}
				}

				if (freshK && hasValidGpcb[k]) {
					val gSlot = latestGPcb[k]
					val p = phiPcb[k]
					p[0] += gSlot[0] * dtMin
					p[1] += gSlot[1] * dtMin
					p[2] += gSlot[2] * dtMin
					if (hipWalkActiveNow) {
						phiWalk[k] += dtMin
					}
					val rShrunk = evalShrinkageLocked(k, gSlot)
					estDriftDpm[k] = rShrunk

					if (seatedPosture) {
						val isArm = k >= IkDefaults.IMU_L_UA
						val minBlk = if (isArm) MIN_BLK5_APPLY_ARM else MIN_BLK5_APPLY_BODY_LEG
						val staleLim = if (isArm) ACTIVE_BLK5_STALE_S_ARM else ACTIVE_BLK5_STALE_S_BODY_LEG
						val recentStatic = (totalTimeS - lastAdmittedBlk5TimeS[k]) <= staleLim
						val motionOk = !isArm || highMotionSinceBlk5S[k] <= ACTIVE_ARM_HIGH_MOTION_LIMIT_S
						if (blk5AdmittedCount[k] >= minBlk && recentStatic && motionOk) {
							val dThetaPredDeg = (rShrunk / 60.0) * dt
							thetaPredDeg[k] += dThetaPredDeg
							val deltaApplied = -dThetaPredDeg
							outDeltaAppliedDeg[k] = deltaApplied
							appliedSeatedDeg[k] += deltaApplied
						}
					}
				} else if (!freshK) {
					estDriftDpm[k] = 0.0
				}

				if (runBin) {
					blkDtSum[k] += binDt
					blkSampleIdx[k]++
					if (freshK) {
						// rCurScratch and latestGPcb[k] were already populated above when runBin && freshK.
						if (!hasPrevBinR[k]) {
							System.arraycopy(rCurScratch, 0, prevBinR[k], 0, 9)
							hasPrevBinR[k] = true
							dtSincePrevR[k] = 0.0
						} else {
							val omegaDt = dtSincePrevR[k] + binDt
							dtSincePrevR[k] = 0.0
							if (omegaDt > MAX_STEP_DT_S) {
								System.arraycopy(rCurScratch, 0, prevBinR[k], 0, 9)
							} else {
								safeSo3LogVec(rCurScratch, prevBinR[k], omegaDt, omegaScratch)
								val wyDps = omegaScratch[1]
								val wyDpm = wyDps * 60.0
								val wx = omegaScratch[0]
								val wz = omegaScratch[2]
								val omegaMagSq = wx * wx + wyDps * wyDps + wz * wz
								val accVal = accNormMps2[k]
								val absAccK = if (accVal.isFinite()) abs(accVal) else 0.0
								if (omegaMagSq > ARM_HIGH_MOTION_OMEGA_DPS_SQ || absAccK > ARM_HIGH_MOTION_ACC_MPS2) {
									highMotionSinceBlk5S[k] = min(ACTIVE_ARM_HIGH_MOTION_CAP_S, highMotionSinceBlk5S[k] + omegaDt)
								}
								pushSampleToStftLocked(k, wyDpm)

								if (accNormMps2[k].isFinite()) {
									val accK = accNormMps2[k]
									val gSlot = latestGPcb[k]
									val nF = blkFreshCount[k]
									if (nF < BLK_SAMPLES) {
										val idx = k * BLK_SAMPLES + nF
										blkGxBuf[idx] = gSlot[0]
										blkGyBuf[idx] = gSlot[1]
										blkGzBuf[idx] = gSlot[2]
										val gOff = k * 3
										blkGsum[gOff] += gSlot[0]
										blkGsum[gOff + 1] += gSlot[1]
										blkGsum[gOff + 2] += gSlot[2]
										blkFreshCount[k] = nF + 1
										blkWySum[k] += wyDpm * omegaDt
										blkValidDtSum[k] += omegaDt
										blkWxzSqSum[k] += wx * wx + wz * wz
										blkAccSqSum[k] += accK * accK
									}
								}
								System.arraycopy(rCurScratch, 0, prevBinR[k], 0, 9)
							}
						}
					} else if (hasPrevBinR[k]) {
						dtSincePrevR[k] += binDt
					}
				}
			}

			if (seatedPosture) {
				stepTorsoFenceLocked(
					dt = dt,
					hasWaist = hasWaist,
					freshMask = freshMask,
					adjYawDeg = adjYawDeg,
					adjUpY = adjUpY,
					curAppliedYawDeg = curAppliedYawDeg,
					outDeltaAppliedDeg = outDeltaAppliedDeg,
					opticalMask = effOpticalMask,
				)
			}

			if (!hasWaist) {
				slotFreshThisTick[IkDefaults.IMU_WAIST] = slotFreshThisTick[IkDefaults.IMU_HIP]
				outDeltaAppliedDeg[IkDefaults.IMU_WAIST] = outDeltaAppliedDeg[IkDefaults.IMU_HIP]
				estDriftDpm[IkDefaults.IMU_WAIST] = estDriftDpm[IkDefaults.IMU_HIP]
				if (seatedPosture && slotFreshThisTick[IkDefaults.IMU_HIP]) {
					appliedSeatedDeg[IkDefaults.IMU_WAIST] = appliedSeatedDeg[IkDefaults.IMU_HIP]
				}
			}

			var anyBlk5Completed = false
			if (runBin) {
				var hipDynCached = false
				var hipDynOk = true
				for (k in 0 until NUM_IMUS) {
					if (isOpticalSlot(k, effOpticalMask) || !isSlotActive(k, hasWaist, hasLeftArm, hasRightArm)) continue
					if (blkSampleIdx[k] >= BLK_SAMPLES) {
						if (!hipDynCached) {
							hipDynOk = computeHipDynamicOkLocked()
							hipDynCached = true
						}
						evaluateSlotBlk5Locked(k, hipDynOk, hasWaist, slotFreshThisTick[k])
						anyBlk5Completed = true
					}
				}
			}
			if (anyBlk5Completed || prevSeated != seatedPosture || latestTelemetry.enabled != enabled) {
				publishTelemetryLocked()
			}
		}
	}

	/**
	 * Feeds AutoHeading SVF4 room-anchored heading observations into the 5-state RLS.
	 * Converts AutoHeading's negative-drift correction angles to unwrapped positive drift.
	 */
	@JvmOverloads
	fun feedSvfAnchors(
		svfCorObsDeg: DoubleArray,
		svfMaskObs: BooleanArray,
		svfNodeInfo: DoubleArray,
		svfChInfo: Double,
		minEdgeInfo: Double,
		dropWaist: Boolean,
		dropLeftArm: Boolean,
		dropRightArm: Boolean,
		opticalSlotMask: Int = opticalSlotMaskBits,
	) {
		if (!enabled || pausedForTracking || pausedForCalibration) return
		if (!svfChInfo.isFinite() || svfChInfo < minEdgeInfo * 0.5) return

		val effOpticalMask = opticalSlotMask and ((1 shl NUM_IMUS) - 1)
		synchronized(stateLock) {
			var anyUpdated = false
			for (k in 0 until NUM_IMUS) {
				if (isOpticalSlot(k, effOpticalMask)) continue
				if (dropWaist && k == IkDefaults.IMU_WAIST) continue
				if (dropLeftArm && k == IkDefaults.IMU_L_UA) continue
				if (dropRightArm && k == IkDefaults.IMU_R_UA) continue
				if (!svfMaskObs[k]) continue

				val corDeg = svfCorObsDeg[k]
				if (!corDeg.isFinite()) continue

				val nodeInfRaw = svfNodeInfo[k]
				if (!nodeInfRaw.isFinite()) continue
				val infK = if (k == IkDefaults.IMU_CHEST) {
					max(nodeInfRaw, svfChInfo)
				} else {
					nodeInfRaw
				}
				if (!infK.isFinite() || infK < minEdgeInfo) continue

				val p = phiPcb[k]
				val pNorm = sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2])
				if (pNorm < 1e-4 && phiWalk[k] < 1e-4) continue

				if (totalTimeS - lastSvfAnchorTimeS[k] < MIN_SVF_ANCHOR_SPACING_S) continue

				val hadSvf = hasLastSvfObs[k]
				val obsPos = -corDeg
				val ySvf = if (!hadSvf) {
					hasLastSvfObs[k] = true
					obsPos
				} else {
					val prev = lastSvfUnwrappedDeg[k]
					prev + IkMath.wrapDeg(obsPos - prev)
				}
				lastSvfUnwrappedDeg[k] = ySvf
				lastSvfAnchorTimeS[k] = totalTimeS

				val baseSvfSigma = when {
					k <= IkDefaults.IMU_CHEST -> SIGMA_SVF_DEG
					k <= IkDefaults.IMU_R_SHIN -> SIGMA_SVF_LEG_DEG
					else -> SIGMA_SVF_ARM_DEG
				}
				val sigEff = baseSvfSigma * max(1.0, sqrt(300.0 / infK))
				val varEff = sigEff * sigEff + SVF_RW_VAR_DEG2_PER_MIN * max(pNorm, 1.0)
				var huber = 1.0
				if (hadSvf) {
					val x = xCur[k]
					val absRes = abs(ySvf - (p[0] * x[0] + p[1] * x[1] + p[2] * x[2] + phiWalk[k] * x[3] + x[4]))
					if (absRes > SVF_HUBER_DELTA_DEG) {
						huber = SVF_HUBER_DELTA_DEG / absRes
					}
				}
				val wSvf = huber / varEff

				val h = hSvfScratch
				h[0] = p[0]
				h[1] = p[1]
				h[2] = p[2]
				h[3] = phiWalk[k]
				h[4] = 1.0

				val a = aFlat[k]
				val c = cVec[k]
				for (i in 0 until RLS_DIM) {
					val hi = h[i]
					c[i] += wSvf * hi * ySvf
					val iOff = i * RLS_DIM
					for (j in 0 until RLS_DIM) {
						a[iOff + j] += wSvf * hi * h[j]
					}
				}

				if (pNorm >= PHI_SVF_SPAN_MAX_MIN) {
					schurMarginalizeC0Only(k)
					val w0 = huber / (sigEff * sigEff)
					a[4 * RLS_DIM + 4] += w0
					c[4] += w0 * ySvf
				}

				anyDataObserved[k] = true
				svfAnchorCount[k]++
				solveRlsAndNoiseCov(k)
				if (hasValidGpcb[k]) {
					estDriftDpm[k] = evalShrinkageLocked(k, latestGPcb[k])
				}
				anyUpdated = true
			}
			if (anyUpdated) {
				publishTelemetryLocked()
			}
		}
	}

	/**
	 * Yaw reset: marginalizes `c_0` via Schur complement (preserving learned `b_pcb` & `b_walk`),
	 * zeroes `appliedSeatedDeg` & `thetaPredDeg`, and clears transient signal/fence state.
	 */
	fun onYawReset() {
		synchronized(stateLock) {
			for (k in 0 until NUM_IMUS) {
				schurResetC0(k)
				schurMarginalizeBWalk(k)
				val a = aFlat[k]
				val c = cVec[k]
				val trObs = (a[0] - aPriorFlat[0]) + (a[6] - aPriorFlat[6]) + (a[12] - aPriorFlat[12])
				if (trObs.isFinite() && trObs > YAW_RESET_A_OBS_TRACE_CAP) {
					val sc = YAW_RESET_A_OBS_TRACE_CAP / trObs
					for (rI in 0 until 3) {
						c[rI] *= sc
						val rOff = rI * RLS_DIM
						for (cJ in 0 until 3) {
							val idxIJ = rOff + cJ
							a[idxIJ] = aPriorFlat[idxIJ] + sc * (a[idxIJ] - aPriorFlat[idxIJ])
						}
					}
				}
				solveRlsAndNoiseCov(k)
				appliedSeatedDeg[k] = 0.0
				thetaPredDeg[k] = 0.0
				highMotionSinceBlk5S[k] = 0.0
				if (!isOpticalSlot(k, opticalSlotMaskBits) && hasValidGpcb[k]) {
					estDriftDpm[k] = evalShrinkageLocked(k, latestGPcb[k])
				} else {
					estDriftDpm[k] = 0.0
				}
			}
			clearAllTransientSignalsLocked()
			resetFenceLocked()
			publishTelemetryLocked()
		}
	}

	/**
	 * Mounting reset: marginalizes `c_0` via Schur complement (preserving physical PCB bias `b_pcb`),
	 * zeroes `appliedSeatedDeg` & `thetaPredDeg`, and clears transient signal/fence state.
	 */
	fun onMountingReset() {
		onYawReset()
	}

	/**
	 * HMD playspace recenter yaw shift: marginalizes `c_0` (preserving `b_pcb`, `b_walk`, and
	 * accumulated `appliedSeatedDeg`) while flushing transient derivative/block buffers.
	 */
	fun onRecenterShift() {
		synchronized(stateLock) {
			for (k in 0 until NUM_IMUS) {
				schurResetC0(k)
				solveRlsAndNoiseCov(k)
				if (!isOpticalSlot(k, opticalSlotMaskBits) && hasValidGpcb[k]) {
					estDriftDpm[k] = evalShrinkageLocked(k, latestGPcb[k])
				} else {
					estDriftDpm[k] = 0.0
				}
			}
			clearAllTransientSignalsLocked()
			resetFenceLocked()
			publishTelemetryLocked()
		}
	}

	/**
	 * Full cold reset: wipes all RLS priors, learned biases, counters, rings, and applied offsets.
	 */
	fun onFullReset() {
		synchronized(stateLock) {
			totalTimeS = 0.0
			seatedActiveState = false
			for (k in 0 until NUM_IMUS) {
				System.arraycopy(aPriorFlat, 0, aFlat[k], 0, RLS_MAT_SIZE)
				cVec[k].fill(0.0)
				xCur[k].fill(0.0)
				covBNoise[k].fill(0.0)
				lFlat[k].fill(0.0)
				aInvFlat[k].fill(0.0)
				aObsFlat[k].fill(0.0)
				phiPcb[k].fill(0.0)
				phiWalk[k] = 0.0
				anyDataObserved[k] = false
				hasLastSvfObs[k] = false
				lastSvfUnwrappedDeg[k] = 0.0
				lastSvfAnchorTimeS[k] = Double.NEGATIVE_INFINITY
				estDriftDpm[k] = 0.0
				appliedSeatedDeg[k] = 0.0
				thetaPredDeg[k] = 0.0
				learnedAxisCount[k] = 0
				blk5AdmittedCount[k] = 0L
				lastAdmittedBlk5TimeS[k] = Double.NEGATIVE_INFINITY
				highMotionSinceBlk5S[k] = 0.0
				stftVetoCount[k] = 0L
				svfAnchorCount[k] = 0L
				prevSlotActive[k] = false
				hasValidGpcb[k] = false
				latestGPcb[k].fill(0.0)
				prevBinR[k].fill(0.0)
			}
			clearAllTransientSignalsLocked()
			resetFenceLocked()
			publishTelemetryLocked()
		}
	}

	fun setPausedForTracking(paused: Boolean) {
		val changed = (pausedForTracking != paused)
		pausedForTracking = paused
		if (!changed) return
		if (paused) {
			synchronized(stateLock) {
				resetPartialBlockLocked()
				resetFenceLocked()
				publishTelemetryLocked()
			}
		} else {
			onUnpauseTracking()
		}
	}

	fun setPausedForCalibration(paused: Boolean) {
		val changed = (pausedForCalibration != paused)
		pausedForCalibration = paused
		if (!changed) return
		synchronized(stateLock) {
			if (paused) {
				for (k in 0 until NUM_IMUS) {
					schurResetC0(k)
					solveRlsAndNoiseCov(k)
					appliedSeatedDeg[k] = 0.0
					thetaPredDeg[k] = 0.0
				}
			}
			clearAllTransientSignalsLocked()
			resetFenceLocked()
			publishTelemetryLocked()
		}
	}

	fun onUnpauseTracking() {
		pausedForTracking = false
		synchronized(stateLock) {
			resetPartialBlockLocked()
			resetFenceLocked()
			publishTelemetryLocked()
		}
	}

	private fun publishTelemetryLocked() {
		val writeIdx = telemetryWriteIdx
		val dst = telemetrySlots[writeIdx]
		telemetryWriteIdx = writeIdx xor 1

		val en = enabled
		val activePosture = en && !pausedForTracking && !pausedForCalibration && seatedActiveState
		var activeCnt = 0
		for (k in 0 until NUM_IMUS) {
			val x = xCur[k]
			val drift = estDriftDpm[k]
			dst.estDriftDpm[k] = drift
			dst.appliedSeatedDeg[k] = appliedSeatedDeg[k]
			dst.learnedAxisCount[k] = learnedAxisCount[k]
			dst.bPcbNormDpm[k] = sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2])
			dst.bWalkDpm[k] = x[3]
			dst.blk5AdmittedCount[k] = blk5AdmittedCount[k]
			dst.stftVetoCount[k] = stftVetoCount[k]
			dst.svfAnchorCount[k] = svfAnchorCount[k]
			if (activePosture && abs(drift) > 0.0) {
				activeCnt++
			}
		}

		val published = if (dst.enabled == en &&
			dst.seatedPostureActive == activePosture &&
			dst.activeSeatedCount == activeCnt
		) {
			dst
		} else {
			dst.copy(
				enabled = en,
				seatedPostureActive = activePosture,
				activeSeatedCount = activeCnt,
			).also { telemetrySlots[writeIdx] = it }
		}
		latestTelemetry = published
	}

	@JvmOverloads
	fun getTelemetry(copyArrays: Boolean = true): SeatedDriftTelemetry {
		if (!copyArrays) return latestTelemetry
		synchronized(stateLock) {
			val en = enabled
			val activePosture = en && !pausedForTracking && !pausedForCalibration && seatedActiveState
			var activeCnt = 0
			val estCopy = DoubleArray(NUM_IMUS)
			val appCopy = DoubleArray(NUM_IMUS)
			val axCopy = IntArray(NUM_IMUS)
			val bNormCopy = DoubleArray(NUM_IMUS)
			val bWalkCopy = DoubleArray(NUM_IMUS)
			val blk5Copy = LongArray(NUM_IMUS)
			val vetoCopy = LongArray(NUM_IMUS)
			val svfCopy = LongArray(NUM_IMUS)
			for (k in 0 until NUM_IMUS) {
				val x = xCur[k]
				val drift = estDriftDpm[k]
				estCopy[k] = drift
				appCopy[k] = appliedSeatedDeg[k]
				axCopy[k] = learnedAxisCount[k]
				bNormCopy[k] = sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2])
				bWalkCopy[k] = x[3]
				blk5Copy[k] = blk5AdmittedCount[k]
				vetoCopy[k] = stftVetoCount[k]
				svfCopy[k] = svfAnchorCount[k]
				if (activePosture && abs(drift) > 0.0) {
					activeCnt++
				}
			}
			return SeatedDriftTelemetry(
				enabled = en,
				seatedPostureActive = activePosture,
				activeSeatedCount = activeCnt,
				estDriftDpm = estCopy,
				appliedSeatedDeg = appCopy,
				learnedAxisCount = axCopy,
				bPcbNormDpm = bNormCopy,
				bWalkDpm = bWalkCopy,
				blk5AdmittedCount = blk5Copy,
				stftVetoCount = vetoCopy,
				svfAnchorCount = svfCopy,
			)
		}
	}

	fun getEstimatedBpcb(slot: Int): DoubleArray {
		if (slot !in 0 until NUM_IMUS) return DoubleArray(3)
		synchronized(stateLock) {
			val x = xCur[slot]
			return doubleArrayOf(x[0], x[1], x[2])
		}
	}

	fun getEstimatedBWalk(slot: Int): Double {
		if (slot !in 0 until NUM_IMUS) return 0.0
		synchronized(stateLock) {
			return xCur[slot][3]
		}
	}

	fun getThetaPredDeg(slot: Int): Double {
		if (slot !in 0 until NUM_IMUS) return 0.0
		synchronized(stateLock) {
			return thetaPredDeg[slot]
		}
	}

	fun getCovBNoise(slot: Int): DoubleArray {
		if (slot !in 0 until NUM_IMUS) return DoubleArray(9)
		synchronized(stateLock) {
			return covBNoise[slot].copyOf()
		}
	}

	internal fun getAObs3x3ForTest(slot: Int): DoubleArray {
		if (slot !in 0 until NUM_IMUS) return DoubleArray(9)
		synchronized(stateLock) {
			val src = aObsFlat[slot]
			val out = DoubleArray(9)
			for (r in 0 until 3) {
				for (c in 0 until 3) {
					out[r * 3 + c] = src[r * RLS_DIM + c]
				}
			}
			return out
		}
	}

	internal fun getPhiPcbNormForTest(slot: Int): Double {
		if (slot !in 0 until NUM_IMUS) return 0.0
		synchronized(stateLock) {
			val p = phiPcb[slot]
			return sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2])
		}
	}

	internal fun hasLastSvfObsForTest(slot: Int): Boolean {
		if (slot !in 0 until NUM_IMUS) return false
		synchronized(stateLock) {
			return hasLastSvfObs[slot]
		}
	}

	internal fun getLastSvfAnchorTimeSForTest(slot: Int): Double {
		if (slot !in 0 until NUM_IMUS) return Double.NEGATIVE_INFINITY
		synchronized(stateLock) {
			return lastSvfAnchorTimeS[slot]
		}
	}

	internal fun injectRlsDiagForTest(
		slot: Int,
		resetToPrior: Boolean,
		addA0: Double,
		addA6: Double,
		addA12: Double,
		addC0: Double,
		addC1: Double,
		addC2: Double,
		setBlk5Count: Long = -1L,
	) {
		if (slot !in 0 until NUM_IMUS) return
		synchronized(stateLock) {
			val a = aFlat[slot]
			val c = cVec[slot]
			if (resetToPrior) {
				System.arraycopy(aPriorFlat, 0, a, 0, RLS_MAT_SIZE)
				c.fill(0.0)
			}
			a[0] += addA0
			a[6] += addA6
			a[12] += addA12
			c[0] += addC0
			c[1] += addC1
			c[2] += addC2
			if (setBlk5Count >= 0L) {
				blk5AdmittedCount[slot] = setBlk5Count
			}
			solveRlsAndNoiseCov(slot)
			publishTelemetryLocked()
		}
	}

	internal fun evalShrinkageForTest(slot: Int, gx: Double, gy: Double, gz: Double): Double {
		if (slot !in 0 until NUM_IMUS) return 0.0
		synchronized(stateLock) {
			return evalShrinkageLocked(slot, doubleArrayOf(gx, gy, gz))
		}
	}
}

package dev.slimevr.tracking.processor.ik

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Coupled Seated & Lying 3D PCB Yaw-Drift Pre-Compensation (`3D_PCB_RLS_2comp`).
 *
 * Clean-room `alpha/v2` implementation:
 * - 5-state RLS (`[bx, by, bz, b_walk, c_0]`) per IMU slot with unified Schur marginalization,
 *   `tau = 3600 s` forgetting, bounded `6.0 min` SVF4 rollover, yaw-reset `A_obs` trace cap,
 *   and Loewner-dominant posterior variance `varPost = g^T (A^-1)_{0..2,0..2} g` via 3 forward
 *   substitutions on the Cholesky factor `L` (no `5x5` inverse, no `O(5^3)` `Cov_b_noise`).
 * - Row-1-only PCB gravity projection (`computeGpcbFromQuat`) and quaternion-delta `omega`
 *   (`IkMath.quatDeltaOmegaDps`) with zero `quatToMat3` calls on the hot loop.
 * - Disjoint `5 s` (`125` samples @ `25 Hz`) staggered breath-cycle blocks (`blk5`),
 *   `2048`-pt packed real-pair STFT slow-turn veto (`DspFilters.radix2FftInPlace`),
 *   optical 6-DoF isolation + M1 Vive-HIP walk-veto fallback, and a one-way limit on displayed torso increments.
 *
 * Strictly `0 B/tick` heap allocations and Android API 26 compatible.
 */
class SeatedLyingDriftEstimator @JvmOverloads constructor(
	private val staggerBlocks: Boolean = true,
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
		const val MAX_STEP_DT_S = 0.25

		const val BLK_SAMPLES = 125
		const val BLK_MIN_FILL_BINS = 107
		const val BLK_MAX_GAP_BINS = 12
		const val BLK_SUB_BINS = 5
		const val BLK_DYN_HIP_ACC_MAX_MPS2 = 0.55
		const val BLK_MAX_TILT_EXCURSION_DEG = 6.0
		const val BLK_MAX_WXZ_RMS_DPS = 1.20
		const val BLK_MAX_WY_RMS_DPS = 0.90
		const val BLK_MAX_ACC_RMS_MPS2 = 0.30
		const val BLK_MAX_WY_ABS_DPM = 18.0

		const val SLOUCH_RING_CAP = 6
		const val SLOUCH_MAX_TILT_20S_DEG = 2.0
		private const val SLOUCH_NOMINAL_SPAN_S = 20.0
		private const val SLOUCH_MAX_LAG_S = 32.0
		private const val SLOUCH_MIN_LAG_S = 4.0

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

		// Maximum boxcar leakage of a sinusoid above 0.2 Hz, relative to RMS.
		// sqrt(2) * max |sinc(pi*f*T)| for T = 5 s and T = 10 s.
		private const val LEAK_5S = 0.3072
		private const val LEAK_10S = 0.1816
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

		private const val PRIOR_VAR_PCB_DPM2 = SIGMA_PRIOR_PCB_DPM * SIGMA_PRIOR_PCB_DPM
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
		private const val HIP_WALK_WIN_CAP = 25

		// A pose alone supplies no yaw correction. Only limit a prediction
		// separating this tracker from two agreeing peers on the same short arc.
		internal fun boundedTorsoDelta(k: Int, yaw: DoubleArray, proposed: DoubleArray): Double {
			val u = proposed[k]
			if (u == 0.0) return 0.0
			val j = (k + 1) % 3
			val l = (k + 2) % 3
			val sign = if (u > 0.0) 1.0 else -1.0
			val d1 = sign * IkMath.wrapDeg(yaw[k] - yaw[j])
			val d2 = sign * IkMath.wrapDeg(yaw[k] - yaw[l])
			if (d1 <= 0.0 || d2 <= 0.0 || abs(d1 - d2) > FENCE_DEADBAND_DEG) return u
			if (max(d1, d2) >= 180.0 ||
				d1 + sign * (u - proposed[j]) >= 180.0 ||
				d2 + sign * (u - proposed[l]) >= 180.0
			) {
				return u
			}

			// Limit growth in the nearer separation beyond the existing band.
			// Subtract angles before adding peer steps so common motion passes exactly.
			val bound = max(FENCE_DEADBAND_DEG, min(d1, d2))
			val room = max(bound - d1 + sign * proposed[j], bound - d2 + sign * proposed[l])
			return sign * min(abs(u), max(0.0, room))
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

	private fun isOpticalSlot(slot: Int, mask: Int): Boolean = ((mask ushr slot) and 1) != 0

	private val stateLock = Any()

	// Immutable strictly-PD 5x5 prior precision matrix and per-slot RLS state
	private val aPriorFlat = DoubleArray(RLS_MAT_SIZE)
	private val aFlat = Array(NUM_IMUS) { DoubleArray(RLS_MAT_SIZE) }
	private val cVec = Array(NUM_IMUS) { DoubleArray(RLS_DIM) }
	private val xCur = Array(NUM_IMUS) { DoubleArray(RLS_DIM) }
	private val aInv3x3 = Array(NUM_IMUS) { DoubleArray(9) }
	private val phiPcb = Array(NUM_IMUS) { DoubleArray(3) }
	private val phiWalk = DoubleArray(NUM_IMUS)
	private val anyDataObserved = BooleanArray(NUM_IMUS)

	// SVF4 anchor tracking & cumulative telemetry state
	private val hasLastSvfObs = BooleanArray(NUM_IMUS)
	private val lastSvfUnwrappedDeg = DoubleArray(NUM_IMUS)
	private val lastSvfAnchorTimeS = DoubleArray(NUM_IMUS) { Double.NEGATIVE_INFINITY }
	private val estDriftDpm = DoubleArray(NUM_IMUS)
	private val appliedSeatedDeg = DoubleArray(NUM_IMUS)
	private val thetaPredDeg = DoubleArray(NUM_IMUS)
	private val learnedAxisCount = IntArray(NUM_IMUS)
	private val blk5AdmittedCount = LongArray(NUM_IMUS)
	private val lastAdmittedBlk5TimeS = DoubleArray(NUM_IMUS) { Double.NEGATIVE_INFINITY }
	private val highMotionSinceBlk5S = DoubleArray(NUM_IMUS)
	private val stftVetoCount = LongArray(NUM_IMUS)
	private val svfAnchorCount = LongArray(NUM_IMUS)

	// 25 Hz bin, 5 s block, and 1 s rolling HIP walk-veto state
	private var totalTimeS = 0.0
	private var binAccumDtS = 0.0
	private var hipBinAccSq = 0.0
	private var hipBinSupportS = 0.0
	private var seatedActiveState = false
	private val blkSampleIdx = IntArray(NUM_IMUS)
	private val integratedOmega = DoubleArray(NUM_IMUS * 3)
	private val binAccSq = DoubleArray(NUM_IMUS)
	private var hasTimeOrigin = false
	private var phase = 0
	private val slotFreshThisTick = BooleanArray(NUM_IMUS)
	private val blkDtSum = DoubleArray(NUM_IMUS)
	private val hip5sAccSqRing = DoubleArray(BLK_SAMPLES)
	private val hip5sFreshRing = BooleanArray(BLK_SAMPLES)
	private var hip5sWriteIdx = 0
	private var hip5sCount = 0
	private val hipWalkAccSqRing = DoubleArray(HIP_WALK_WIN_CAP)
	private var hipWalkRingIdx = 0
	private var hipWalkRingCount = 0
	private var hipWalkAccSqSum = 0.0
	private var hipWalkActiveNow = false

	// Per-slot PCB gravity, previous 25 Hz quaternion (w, x, y, z), and blk5 accumulators
	private val prevSlotActive = BooleanArray(NUM_IMUS)
	private val hasValidGpcb = BooleanArray(NUM_IMUS)
	private val latestGPcb = Array(NUM_IMUS) { DoubleArray(3) }
	private val hasPrevBinQ = BooleanArray(NUM_IMUS)
	private val prevBinQ = Array(NUM_IMUS) { DoubleArray(4) }
	private val binOmegaSupportS = DoubleArray(NUM_IMUS)
	private val binAccSupportS = DoubleArray(NUM_IMUS)
	private val blkFreshCount = IntArray(NUM_IMUS)
	private val blkBinsElapsed = IntArray(NUM_IMUS)
	private val blkConsecInvalid = IntArray(NUM_IMUS)
	private val blkMaxConsecInvalid = IntArray(NUM_IMUS)
	private val blkSubInIdx = IntArray(NUM_IMUS)
	private val blkSubCnt = IntArray(NUM_IMUS)
	private val blkSubWySumDps = DoubleArray(NUM_IMUS)
	private val blkSubWySqSumDps2 = DoubleArray(NUM_IMUS)
	private val blkGCount = IntArray(NUM_IMUS)
	private val blkGxBuf = DoubleArray(NUM_IMUS * BLK_SAMPLES)
	private val blkGyBuf = DoubleArray(NUM_IMUS * BLK_SAMPLES)
	private val blkGzBuf = DoubleArray(NUM_IMUS * BLK_SAMPLES)
	private val blkWySum = DoubleArray(NUM_IMUS)
	private val blkWySqSum = DoubleArray(NUM_IMUS)
	private val pendingWy = DoubleArray(NUM_IMUS) { Double.NaN }
	private val pendingSigma = DoubleArray(NUM_IMUS)
	private val pendingRms = DoubleArray(NUM_IMUS)
	private val pendingG = DoubleArray(NUM_IMUS * 3)
	private val blkValidDtSum = DoubleArray(NUM_IMUS)
	private val blkWxzSqSum = DoubleArray(NUM_IMUS)
	private val blkAccSqSum = DoubleArray(NUM_IMUS)
	private val blkGsum = DoubleArray(NUM_IMUS * 3)

	// 20 s quiet-gated slow-slouch gravity-shift ring (0 B/tick)
	private val slouchGx = DoubleArray(NUM_IMUS * SLOUCH_RING_CAP)
	private val slouchGy = DoubleArray(NUM_IMUS * SLOUCH_RING_CAP)
	private val slouchGz = DoubleArray(NUM_IMUS * SLOUCH_RING_CAP)
	private val slouchTimeS = DoubleArray(NUM_IMUS * SLOUCH_RING_CAP)
	private val slouchValid = BooleanArray(NUM_IMUS * SLOUCH_RING_CAP)
	private val slouchWriteIdx = IntArray(NUM_IMUS)
	private val slouchCount = IntArray(NUM_IMUS)
	private val slouchVetoCount = LongArray(NUM_IMUS)

	// 2048-pt STFT circular buffers & precomputed tables
	private val stftWyRing = Array(NUM_IMUS) { DoubleArray(STFT_WIN_CAP) }
	private val stftWriteIdx = IntArray(NUM_IMUS)
	private val stftCount = IntArray(NUM_IMUS)
	private val stftConsecInvalid = IntArray(NUM_IMUS)
	private val stftLastValidWyDpm = DoubleArray(NUM_IMUS)
	private val hasStftLastValidWy = BooleanArray(NUM_IMUS)
	private val stftSeg = DoubleArray(STFT_WIN_CAP)
	private val stftWin = DoubleArray(STFT_WIN_CAP)
	private val stftHann1500 = DspFilters.makeHannWindow(STFT_WIN_CAP)
	private var stftHann1500WSq = 0.0
	private val fftRe = DoubleArray(STFT_NFFT)
	private val fftIm = DoubleArray(STFT_NFFT)
	private val fftCos = DoubleArray(STFT_NFFT ushr 1)
	private val fftSin = DoubleArray(STFT_NFFT ushr 1)
	private var lastStftPDcAc = 0.0
	private var lastStftPPost = 0.0
	private var lastStftDcSigned = 0.0
	private var lastStftHalfDiffDpm = 0.0
	private var lastStftRatioDcPost = 0.0

	// Evaluate all three limits against the same unmodified proposals.
	private val torsoYEff = DoubleArray(3)
	private val torsoProposed = DoubleArray(3)
	private val lScratch = DoubleArray(RLS_MAT_SIZE)
	private val zColScratch = DoubleArray(3 * RLS_DIM)
	private val aObsScratch3x3 = DoubleArray(9)
	private val eigScratch3 = DoubleArray(3)
	private val jacobiWork3x3 = DoubleArray(9)
	private val intervalOmega = DoubleArray(NUM_IMUS * 3)
	private val intervalOmegaSupported = BooleanArray(NUM_IMUS)
	private val intervalAccSupported = BooleanArray(NUM_IMUS)
	private val previousAcc = DoubleArray(NUM_IMUS)
	private val intervalAcc = DoubleArray(NUM_IMUS)
	private val hSvfScratch = DoubleArray(RLS_DIM)

	// Precomputed zero-alloc telemetry header views over two backing array sets.
	// Index 0 = disabled, 1 = enabled idle, 2 + activeCount (0..NUM_IMUS) = seated active.
	private val telemetrySlots = Array(2) {
		val idle = createEmptyTelemetry(enabledValue = true)
		Array(NUM_IMUS + 3) { index ->
			when (index) {
				0 -> idle.copy(enabled = false)
				1 -> idle
				else -> idle.copy(seatedPostureActive = true, activeSeatedCount = index - 2)
			}
		}
	}
	private var telemetryWriteIdx = 0

	@Volatile
	var latestTelemetry: SeatedDriftTelemetry = telemetrySlots[1][1]
		private set

	init {
		val invVarPcb = 1.0 / PRIOR_VAR_PCB_DPM2
		aPriorFlat[0] = invVarPcb
		aPriorFlat[6] = invVarPcb
		aPriorFlat[12] = invVarPcb
		aPriorFlat[18] = 1.0 / (SIGMA_PRIOR_WALK_DPM * SIGMA_PRIOR_WALK_DPM)
		aPriorFlat[24] = LAM_C0
		for (k in 0 until NUM_IMUS) {
			System.arraycopy(aPriorFlat, 0, aFlat[k], 0, RLS_MAT_SIZE)
			resetAInv3x3ToPriorLocked(k)
			resetSlotBlockAccumulatorsLocked(k, initialBlkSampleIdx(k))
		}
		DspFilters.initRadix2FftTables(STFT_NFFT, fftCos, fftSin)
		var wSq = 0.0
		for (i in 0 until STFT_WIN_CAP) {
			val w = stftHann1500[i]
			wSq += w * w
		}
		stftHann1500WSq = wSq
		publishTelemetryLocked()
	}

	private fun createEmptyTelemetry(enabledValue: Boolean = enabled): SeatedDriftTelemetry = SeatedDriftTelemetry(
		enabled = enabledValue,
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

	private fun resetAInv3x3ToPriorLocked(slot: Int) {
		val dst = aInv3x3[slot]
		dst.fill(0.0)
		dst[0] = PRIOR_VAR_PCB_DPM2
		dst[4] = PRIOR_VAR_PCB_DPM2
		dst[8] = PRIOR_VAR_PCB_DPM2
	}

	private fun isSlotActive(slot: Int, hasWaist: Boolean, hasLeftArm: Boolean, hasRightArm: Boolean): Boolean = when (slot) {
		IkDefaults.IMU_WAIST -> hasWaist
		IkDefaults.IMU_L_UA -> hasLeftArm
		IkDefaults.IMU_R_UA -> hasRightArm
		else -> true
	}

	private fun initialBlkSampleIdx(slot: Int): Int = if (staggerBlocks) (slot * 14) % BLK_SAMPLES else 0

	private fun resetSlotBlockAccumulatorsLocked(slot: Int, startIdx: Int = 0) {
		blkSampleIdx[slot] = startIdx
		blkBinsElapsed[slot] = 0
		blkConsecInvalid[slot] = 0
		blkMaxConsecInvalid[slot] = 0
		blkSubInIdx[slot] = 0
		blkSubCnt[slot] = 0
		blkSubWySumDps[slot] = 0.0
		blkSubWySqSumDps2[slot] = 0.0
		blkDtSum[slot] = 0.0
		blkFreshCount[slot] = 0
		blkGCount[slot] = 0
		blkWySum[slot] = 0.0
		blkWySqSum[slot] = 0.0
		blkValidDtSum[slot] = 0.0
		blkWxzSqSum[slot] = 0.0
		blkAccSqSum[slot] = 0.0
		val gOff = slot * 3
		blkGsum[gOff] = 0.0
		blkGsum[gOff + 1] = 0.0
		blkGsum[gOff + 2] = 0.0
	}

	private fun resetPartialBlockLocked() {
		binAccumDtS = 0.0
		hipBinAccSq = 0.0
		hipBinSupportS = 0.0
		hasTimeOrigin = false
		phase = 0
		pendingWy.fill(Double.NaN)
		hip5sWriteIdx = 0
		hip5sCount = 0
		hip5sAccSqRing.fill(0.0)
		hip5sFreshRing.fill(false)
		hipWalkRingIdx = 0
		hipWalkRingCount = 0
		hipWalkAccSqSum = 0.0
		hipWalkActiveNow = false
		hipWalkAccSqRing.fill(0.0)
		for (k in 0 until NUM_IMUS) {
			resetSlotBlockAccumulatorsLocked(k, initialBlkSampleIdx(k))
			hasPrevBinQ[k] = false
			clearBin(k)
		}
	}

	private fun resetSlotSlouchLocked(slot: Int) {
		val base = slot * SLOUCH_RING_CAP
		for (i in 0 until SLOUCH_RING_CAP) {
			slouchValid[base + i] = false
		}
		slouchWriteIdx[slot] = 0
		slouchCount[slot] = 0
	}

	private fun clearAllTransientSignalsLocked() {
		resetPartialBlockLocked()
		stftWriteIdx.fill(0)
		stftCount.fill(0)
		stftConsecInvalid.fill(0)
		stftLastValidWyDpm.fill(0.0)
		hasStftLastValidWy.fill(false)
		for (k in 0 until NUM_IMUS) {
			resetSlotSlouchLocked(k)
		}
	}

	/** A real clock discontinuity ages confidence without integrating the missing motion. */
	internal fun onClockGap(elapsed: Double) {
		synchronized(stateLock) {
			if (hasTimeOrigin && elapsed > 0.0) totalTimeS += elapsed
			clearAllTransientSignalsLocked()
		}
	}

	/**
	 * Factors `A = L L^T`, solves `A x = c`, and computes `(A^-1)_{0..2,0..2}` via 3 forward
	 * substitutions (`L z_j = e_j`, `(A^-1)_{ij} = sum_{r=max(i,j)}^4 z_i[r] * z_j[r]`).
	 */
	private fun solveRlsLocked(slot: Int) {
		val a = aFlat[slot]
		val l = lScratch
		if (!IkMath.solveSpdCholeskyInPlace(RLS_DIM, a, cVec[slot], xCur[slot], l, regEps = 1e-12)) return

		IkMath.inverseLeading3FromCholesky(RLS_DIM, l, aInv3x3[slot], zColScratch)

		learnedAxisCount[slot] = countLearnedAxesLocked(slot)
	}

	private fun countLearnedAxesLocked(slot: Int): Int {
		val a = aFlat[slot]
		for (r in 0 until 3) {
			val rOff = r * RLS_DIM
			val dOff = r * 3
			for (c in 0 until 3) aObsScratch3x3[dOff + c] = a[rOff + c] - aPriorFlat[rOff + c]
		}
		if (!IkMath.cyclicJacobiSymmetric(3, aObsScratch3x3, 0, eigScratch3, jacobiWork3x3, ascending = true, maxSweeps = 25)) {
			return 0
		}
		var count = 0
		if (eigScratch3[0] >= LEARNED_AXIS_INFO_THRESH) count++
		if (eigScratch3[1] >= LEARNED_AXIS_INFO_THRESH) count++
		if (eigScratch3[2] >= LEARNED_AXIS_INFO_THRESH) count++
		return count
	}

	private fun schurMarginalizeAxisLocked(slot: Int, axis: Int) {
		val a = aFlat[slot]
		val c = cVec[slot]
		val pOff = axis * RLS_DIM
		val aPP = max(a[pOff + axis], 1e-9)
		val cP = c[axis]
		for (i in 0 until RLS_DIM) {
			if (i == axis) continue
			val gain = a[i * RLS_DIM + axis] / aPP
			c[i] -= gain * cP
			val iOff = i * RLS_DIM
			for (j in i until RLS_DIM) {
				if (j == axis) continue
				val updated = a[iOff + j] - gain * a[pOff + j]
				a[iOff + j] = updated
				a[j * RLS_DIM + i] = updated
			}
		}
		for (i in 0 until RLS_DIM) {
			a[pOff + i] = 0.0
			a[i * RLS_DIM + axis] = 0.0
		}
		a[pOff + axis] = aPriorFlat[pOff + axis]
		c[axis] = 0.0
	}

	private fun schurMarginalizeC0Only(slot: Int) {
		schurMarginalizeAxisLocked(slot, 4)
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

	private fun schurMarginalizeBWalk(slot: Int) = schurMarginalizeAxisLocked(slot, 3)

	/** Empirical-Bayes Wiener shrinkage using Loewner-dominant `varPost = g^T aInv3x3 g`. */
	private fun evalShrinkageLocked(slot: Int, g3: DoubleArray): Double {
		val g0 = g3[0]
		val g1 = g3[1]
		val g2 = g3[2]
		if (!g0.isFinite() || !g1.isFinite() || !g2.isFinite()) return 0.0
		val b = xCur[slot]
		if (!b[0].isFinite() || !b[1].isFinite() || !b[2].isFinite()) return 0.0
		val rRaw = g0 * b[0] + g1 * b[1] + g2 * b[2]
		val aInv = aInv3x3[slot]
		val varPost = g0 *
			(aInv[0] * g0 + aInv[1] * g1 + aInv[2] * g2) +
			g1 *
			(aInv[3] * g0 + aInv[4] * g1 + aInv[5] * g2) +
			g2 *
			(aInv[6] * g0 + aInv[7] * g1 + aInv[8] * g2)
		if (!rRaw.isFinite() || !varPost.isFinite()) return 0.0
		val dbEff = max(DB_FLOOR_DPM, Z_DB * sqrt(max(0.0, varPost)))
		val absRaw = abs(rRaw)
		if (absRaw <= dbEff) return 0.0
		val ratio = dbEff / absRaw
		val mag = min(CAP_RATE_DPM, absRaw * max(0.0, 1.0 - ratio * ratio))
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
		val halfDiffDpm = if (halfIdx > 0 && n > halfIdx) abs(half2Sum / (n - halfIdx) - half1Sum / halfIdx) else 0.0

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
		fftRe.fill(0.0, n, STFT_NFFT)
		fftIm.fill(0.0, n, STFT_NFFT)
		DspFilters.radix2FftInPlace(fftRe, fftIm, fftCos, fftSin)

		val psdScale = 2.0 / (SAMPLE_HZ * max(wSq, 1e-12))
		val df = SAMPLE_HZ / STFT_NFFT
		val halfN = STFT_NFFT ushr 1
		var pDc = (0.5 * psdScale * fftRe[0] * fftRe[0]) * df
		var pDcAc = 0.0
		var pPost = 0.0
		val maxFreqHz = max(STFT_DC_MAX_HZ, STFT_POST_MAX_HZ)
		for (k in 1 until halfN) {
			val f = k * df
			if (f >= maxFreqHz) break
			val km = STFT_NFFT - k
			val reSum = fftRe[k] + fftRe[km]
			val reDiff = fftRe[km] - fftRe[k]
			val imSum = fftIm[k] + fftIm[km]
			val imDiff = fftIm[k] - fftIm[km]
			val uPow2 = 0.25 * (reSum * reSum + imDiff * imDiff)
			val vPow2 = 0.25 * (imSum * imSum + reDiff * reDiff)
			if (f < STFT_DC_MAX_HZ) {
				pDc += (psdScale * uPow2) * df
				pDcAc += (psdScale * vPow2) * df
			}
			if (f >= STFT_POST_MIN_HZ && f < STFT_POST_MAX_HZ) {
				pPost += (psdScale * vPow2) * df
			}
		}
		val fNyq = halfN * df
		if (fNyq < STFT_DC_MAX_HZ) pDc += (0.5 * psdScale * fftRe[halfN] * fftRe[halfN]) * df
		if (fNyq >= STFT_POST_MIN_HZ && fNyq < STFT_POST_MAX_HZ) pPost += (psdScale * fftIm[halfN] * fftIm[halfN]) * df

		lastStftPDcAc = pDcAc
		lastStftPPost = pPost
		lastStftDcSigned = dcSigned
		lastStftHalfDiffDpm = halfDiffDpm
		lastStftRatioDcPost = pDc / (pPost + 1.0)
	}

	/** Direct STFT `p_dc / (p_post + 1.0)` diagnostic helper matching internal `blk5` FFT parity. */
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
		val wIdx = stftWriteIdx[slot]
		stftWyRing[slot][wIdx] = wyDpm
		stftWriteIdx[slot] = if (wIdx + 1 == STFT_WIN_CAP) 0 else wIdx + 1
		if (stftCount[slot] < STFT_WIN_CAP) stftCount[slot]++
	}

	private fun validIntervalAcc(slot: Int, effOpticalMask: Int): Double = if (!isOpticalSlot(slot, effOpticalMask) && intervalAccSupported[slot]) {
		abs(intervalAcc[slot])
	} else {
		-1.0
	}

	private fun resolveIntervalHipAccLocked(hasWaist: Boolean, effOpticalMask: Int): Double {
		// Fall back to [WAIST, CHEST, max(L_TH, R_TH)] whenever HIP accel is absent (optical, dropped, or quarantined).
		var acc0 = validIntervalAcc(IkDefaults.IMU_HIP, effOpticalMask)
		if (acc0 < 0.0) {
			if (hasWaist) acc0 = validIntervalAcc(IkDefaults.IMU_WAIST, effOpticalMask)
			if (acc0 < 0.0) acc0 = validIntervalAcc(IkDefaults.IMU_CHEST, effOpticalMask)
			if (acc0 < 0.0) {
				acc0 = max(
					validIntervalAcc(IkDefaults.IMU_L_THIGH, effOpticalMask),
					validIntervalAcc(IkDefaults.IMU_R_THIGH, effOpticalMask),
				)
			}
		}
		return acc0
	}

	private fun finishHipBinLocked() {
		val hipFresh = hipBinSupportS >= SAMPLE_DT_S - 1e-9
		val acc2 = if (hipFresh) hipBinAccSq * SAMPLE_HZ else 0.0
		hipBinAccSq = 0.0
		hipBinSupportS = 0.0

		hip5sAccSqRing[hip5sWriteIdx] = acc2
		hip5sFreshRing[hip5sWriteIdx] = hipFresh
		hip5sWriteIdx = if (hip5sWriteIdx + 1 == BLK_SAMPLES) 0 else hip5sWriteIdx + 1
		if (hip5sCount < BLK_SAMPLES) hip5sCount++
		if (hipFresh) {
			val idx = hipWalkRingIdx
			if (hipWalkRingCount == HIP_WALK_WIN_CAP) {
				hipWalkAccSqSum = max(0.0, hipWalkAccSqSum - hipWalkAccSqRing[idx])
			} else {
				hipWalkRingCount++
			}
			hipWalkAccSqRing[idx] = acc2
			hipWalkAccSqSum += acc2
			hipWalkRingIdx = if (idx + 1 == HIP_WALK_WIN_CAP) 0 else idx + 1
			hipWalkActiveNow = sqrt(max(0.0, hipWalkAccSqSum) / hipWalkRingCount) > BLK_DYN_HIP_ACC_MAX_MPS2
		}
	}

	private fun computeHipDynamicOkLocked(): Boolean {
		if (hip5sCount < BLK_SAMPLES) return false
		var freshCnt = 0
		var consecInvalid = 0
		var maxConsecInvalid = 0
		var accSqSum = 0.0
		for (i in 0 until BLK_SAMPLES) {
			var idx = hip5sWriteIdx + i
			if (idx >= BLK_SAMPLES) idx -= BLK_SAMPLES
			if (hip5sFreshRing[idx]) {
				freshCnt++
				consecInvalid = 0
				accSqSum += hip5sAccSqRing[idx]
			} else {
				consecInvalid++
				if (consecInvalid > maxConsecInvalid) maxConsecInvalid = consecInvalid
			}
		}
		return freshCnt >= BLK_MIN_FILL_BINS &&
			maxConsecInvalid <= BLK_MAX_GAP_BINS &&
			sqrt(max(0.0, accSqSum) / freshCnt) <= BLK_DYN_HIP_ACC_MAX_MPS2
	}

	private fun clearBin(k: Int) {
		binOmegaSupportS[k] = 0.0
		binAccSupportS[k] = 0.0
		binAccSq[k] = 0.0
		integratedOmega.fill(0.0, k * 3, k * 3 + 3)
	}

	// Integrate shortest-arc angular velocity over each 40 ms interval before decimation.
	// Splitting an interval at the grid boundary gives the same arc fraction as SLERP.
	private fun addInterval(k: Int, seconds: Double) {
		if (intervalOmegaSupported[k]) {
			val off = k * 3
			for (i in off until off + 3) integratedOmega[i] += intervalOmega[i] * seconds
			binOmegaSupportS[k] += seconds
		}
		if (intervalAccSupported[k]) {
			val acc = intervalAcc[k]
			binAccSq[k] += acc * acc * seconds
			binAccSupportS[k] += seconds
		}
	}

	private fun measureInterval(
		k: Int,
		qw: Double,
		qx: Double,
		qy: Double,
		qz: Double,
		valid: Boolean,
		acc: Double,
		dt: Double,
	) {
		val prev = prevBinQ[k]
		val accAbs = abs(acc)
		val omegaSupported = valid && hasPrevBinQ[k]
		// A bracketed hitch supplies one arc. Use the higher endpoint
		// acceleration throughout the span for the quiet-motion veto.
		val accVal = if (dt > SAMPLE_DT_S) max(previousAcc[k], accAbs) else accAbs
		val accSupported = omegaSupported && accVal.isFinite()
		intervalOmegaSupported[k] = omegaSupported
		intervalAccSupported[k] = accSupported
		if (omegaSupported) {
			IkMath.quatDeltaOmegaDps(qw, qx, qy, qz, prev[0], prev[1], prev[2], prev[3], dt, intervalOmega, k * 3)
		}
		intervalAcc[k] = if (accSupported) accVal else Double.NaN
		previousAcc[k] = accAbs
		if (valid) {
			prev[0] = qw
			prev[1] = qx
			prev[2] = qy
			prev[3] = qz
		}
		hasPrevBinQ[k] = valid
	}

	private fun finishBin(k: Int, pushGravity: Boolean) {
		blkDtSum[k] += SAMPLE_DT_S
		blkSampleIdx[k]++
		blkBinsElapsed[k]++
		val off = k * 3
		val omegaSupport = binOmegaSupportS[k]
		val accSupport = binAccSupportS[k]
		val omegaFull = omegaSupport >= SAMPLE_DT_S - 1e-9
		val accFull = omegaFull && accSupport >= SAMPLE_DT_S - 1e-9
		var wx = 0.0
		var wy = 0.0
		var wz = 0.0
		var highMotion = false
		if (omegaSupport > 1e-9) {
			val invOmegaDt = if (omegaFull) SAMPLE_HZ else 1.0 / omegaSupport
			wx = integratedOmega[off] * invOmegaDt
			wy = integratedOmega[off + 1] * invOmegaDt
			wz = integratedOmega[off + 2] * invOmegaDt
			if (wx * wx + wy * wy + wz * wz > ARM_HIGH_MOTION_OMEGA_DPS_SQ) highMotion = true
		}
		var acc2 = 0.0
		if (accSupport > 1e-9) {
			acc2 = binAccSq[k] * (if (accSupport >= SAMPLE_DT_S - 1e-9) SAMPLE_HZ else 1.0 / accSupport)
			if (acc2 > ARM_HIGH_MOTION_ACC_MPS2 * ARM_HIGH_MOTION_ACC_MPS2) highMotion = true
		}
		if (highMotion) {
			val motionDt = if (omegaFull) SAMPLE_DT_S else omegaSupport
			highMotionSinceBlk5S[k] = min(ACTIVE_ARM_HIGH_MOTION_CAP_S, highMotionSinceBlk5S[k] + motionDt)
		}
		if (accFull) {
			val wyDpm = wy * 60.0
			blkConsecInvalid[k] = 0
			stftConsecInvalid[k] = 0
			stftLastValidWyDpm[k] = wyDpm
			hasStftLastValidWy[k] = true
			pushSampleToStftLocked(k, wyDpm)
			if (pushGravity) {
				val g = latestGPcb[k]
				val idx = k * BLK_SAMPLES + blkGCount[k]++
				blkGxBuf[idx] = g[0]
				blkGyBuf[idx] = g[1]
				blkGzBuf[idx] = g[2]
				for (i in 0..2) blkGsum[off + i] += g[i]
			}
			blkFreshCount[k]++
			blkWySum[k] += wyDpm * SAMPLE_DT_S
			blkWySqSum[k] += wyDpm * wyDpm
			blkValidDtSum[k] += SAMPLE_DT_S
			blkWxzSqSum[k] += wx * wx + wz * wz
			blkAccSqSum[k] += acc2
			blkSubWySumDps[k] += wy
			blkSubCnt[k]++
		} else {
			blkConsecInvalid[k]++
			if (blkConsecInvalid[k] > blkMaxConsecInvalid[k]) blkMaxConsecInvalid[k] = blkConsecInvalid[k]
			stftConsecInvalid[k]++
			if (stftCount[k] > 0) {
				if (stftConsecInvalid[k] <= BLK_MAX_GAP_BINS) {
					pushSampleToStftLocked(k, if (hasStftLastValidWy[k]) stftLastValidWyDpm[k] else 0.0)
				} else {
					stftCount[k] = 0
					stftWriteIdx[k] = 0
					stftConsecInvalid[k] = 0
					stftLastValidWyDpm[k] = 0.0
					hasStftLastValidWy[k] = false
				}
			}
		}
		blkSubInIdx[k]++
		if (blkSubInIdx[k] == BLK_SUB_BINS) {
			val subCnt = blkSubCnt[k]
			if (subCnt > 0) {
				val my = blkSubWySumDps[k] / subCnt
				blkSubWySqSumDps2[k] += subCnt * my * my
			}
			blkSubWySumDps[k] = 0.0
			blkSubCnt[k] = 0
			blkSubInIdx[k] = 0
		}
		clearBin(k)
	}

	// Spend every fraction of a measured interval once. Finish each 40 ms
	// bin before starting the next, including a staggered block boundary.
	private fun integrateBins(dt: Double, hasWaist: Boolean, opticalMask: Int): Boolean {
		var remaining = dt
		var completed = false
		val hipAcc = resolveIntervalHipAccLocked(hasWaist, opticalMask)
		while (remaining > 0.0) {
			val part = min(remaining, SAMPLE_DT_S - binAccumDtS)
			if (hipAcc >= 0.0) {
				hipBinAccSq += hipAcc * hipAcc * part
				hipBinSupportS += part
			}
			for (k in 0 until NUM_IMUS) {
				if (intervalOmegaSupported[k]) addInterval(k, part)
			}
			binAccumDtS += part
			remaining -= part
			if (binAccumDtS < SAMPLE_DT_S - 1e-9) break
			binAccumDtS = 0.0
			phase = (phase + 1) % BLK_SAMPLES
			val lastBoundary = remaining < SAMPLE_DT_S - 1e-9
			finishHipBinLocked()
			var checkedHip = false
			var hipOk = false
			for (k in 0 until NUM_IMUS) {
				if (!prevSlotActive[k]) continue
				finishBin(k, pushGravity = lastBoundary)
				if (blkSampleIdx[k] < BLK_SAMPLES) continue
				if (!checkedHip) {
					hipOk = computeHipDynamicOkLocked()
					checkedHip = true
				}
				evaluateSlotBlk5Locked(k, hipOk, hasWaist, slotFreshThisTick[k])
				completed = true
			}
		}
		return completed
	}

	private fun isStftSlowTurnVetoedLocked(k: Int, wyBlkMean: Double): Boolean {
		if (abs(wyBlkMean) <= STFT_WY_ABS_MIN_DPM) return false
		val stftN = stftCount[k]
		if (stftN < STFT_MIN_SAMPLES) return false
		val ring = stftWyRing[k]
		val start = if (stftN < STFT_WIN_CAP) 0 else stftWriteIdx[k]
		val firstPart = min(stftN, STFT_WIN_CAP - start)
		System.arraycopy(ring, start, stftSeg, 0, firstPart)
		if (firstPart < stftN) System.arraycopy(ring, 0, stftSeg, firstPart, stftN - firstPart)
		computeStftStatsLocked(stftN)
		val ratioDcAcPost = lastStftPDcAc / (lastStftPPost + 1.0)
		val isStationaryConstantBias = abs(lastStftDcSigned) <= STFT_CONST_BIAS_MAX_DPM &&
			abs(wyBlkMean) <= STFT_CONST_BIAS_MAX_DPM &&
			lastStftHalfDiffDpm <= STFT_CONST_BIAS_HALF_DIFF_MAX_DPM &&
			ratioDcAcPost <= STFT_RATIO_VETO
		if (!isStationaryConstantBias && lastStftRatioDcPost > STFT_RATIO_VETO) {
			stftVetoCount[k]++
			return true
		}
		return false
	}

	private fun isSlouchVetoedLocked(slot: Int, gbx: Double, gby: Double, gbz: Double): Boolean {
		val cnt = slouchCount[slot]
		if (cnt <= 0) return false
		val base = slot * SLOUCH_RING_CAP
		val latestPos = (slouchWriteIdx[slot] - 1 + SLOUCH_RING_CAP) % SLOUCH_RING_CAP
		val latestIdx = base + latestPos
		if (slouchValid[latestIdx]) {
			val dtLatest = totalTimeS - slouchTimeS[latestIdx]
			if (dtLatest > SLOUCH_MAX_LAG_S || dtLatest < 0.0) {
				resetSlotSlouchLocked(slot)
				return false
			}
			val ox = slouchGx[latestIdx]
			val oy = slouchGy[latestIdx]
			val oz = slouchGz[latestIdx]
			val cx = gby * oz - gbz * oy
			val cy = gbz * ox - gbx * oz
			val cz = gbx * oy - gby * ox
			val latestAngDeg = atan2(sqrt(cx * cx + cy * cy + cz * cz), gbx * ox + gby * oy + gbz * oz) * RAD_TO_DEG
			if (latestAngDeg > BLK_MAX_TILT_EXCURSION_DEG) {
				resetSlotSlouchLocked(slot)
				return false
			}
		}
		for (i in 0 until cnt) {
			val pos = (slouchWriteIdx[slot] - 1 - i + SLOUCH_RING_CAP * 2) % SLOUCH_RING_CAP
			val idx = base + pos
			if (!slouchValid[idx]) continue
			val dtLag = totalTimeS - slouchTimeS[idx]
			if (dtLag < SLOUCH_MIN_LAG_S || dtLag > SLOUCH_MAX_LAG_S) continue
			val ox = slouchGx[idx]
			val oy = slouchGy[idx]
			val oz = slouchGz[idx]
			val cx = gby * oz - gbz * oy
			val cy = gbz * ox - gbx * oz
			val cz = gbx * oy - gby * ox
			val angDeg = atan2(sqrt(cx * cx + cy * cy + cz * cz), gbx * ox + gby * oy + gbz * oz) * RAD_TO_DEG
			val maxAllowedDeg = SLOUCH_MAX_TILT_20S_DEG * max(1.0, dtLag / SLOUCH_NOMINAL_SPAN_S)
			if (angDeg > maxAllowedDeg) {
				slouchVetoCount[slot]++
				return true
			}
		}
		return false
	}

	private fun pushSlouchSlotLocked(slot: Int, gbx: Double, gby: Double, gbz: Double) {
		val w = slouchWriteIdx[slot]
		val idx = slot * SLOUCH_RING_CAP + w
		slouchGx[idx] = gbx
		slouchGy[idx] = gby
		slouchGz[idx] = gbz
		slouchTimeS[idx] = totalTimeS
		slouchValid[idx] = true
		slouchWriteIdx[slot] = (w + 1) % SLOUCH_RING_CAP
		if (slouchCount[slot] < SLOUCH_RING_CAP) slouchCount[slot]++
	}

	// Five seconds can contain a breath and a half. Independently clipping the
	// positive and negative remainders against a moving estimate favors the first
	// sign. If leakage exceeds the noise, give two disjoint blocks one robust
	// weight. Never combine across a gap, posture change or failed quiet check.
	private fun accumulateStaticBias(k: Int, gx: Double, gy: Double, gz: Double, wy: Double, sigma: Double, rms: Double) {
		val off = k * 3
		var rate = wy
		var variance = sigma * sigma
		var delta = HUBER_DELTA_BLK_DPM
		val g = hSvfScratch
		g[0] = gx
		g[1] = gy
		g[2] = gz
		val samePose = gx * pendingG[off] + gy * pendingG[off + 1] + gz * pendingG[off + 2] >= cos(BLK_MAX_TILT_EXCURSION_DEG / RAD_TO_DEG)
		if (pendingWy[k].isFinite() && samePose) {
			rate = 0.5 * (wy + pendingWy[k])
			variance = 0.25 * (variance + pendingSigma[k] * pendingSigma[k])
			for (i in 0..2) g[i] = 0.5 * (g[i] + pendingG[off + i])
			val leakage = LEAK_10S * LEAK_10S * 0.5 * (rms * rms + pendingRms[k] * pendingRms[k])
			delta = sqrt(delta * delta + leakage)
		} else if (LEAK_5S * rms > sigma) {
			pendingWy[k] = wy
			pendingSigma[k] = sigma
			pendingRms[k] = rms
			for (i in 0..2) pendingG[off + i] = g[i]
			return
		}
		pendingWy[k] = Double.NaN
		val x = xCur[k]
		val residual = abs(rate - (g[0] * x[0] + g[1] * x[1] + g[2] * x[2]))
		val w = min(1.0, delta / max(residual, 1e-6)) / variance
		for (i in 0..2) {
			cVec[k][i] += w * rate * g[i]
			for (j in 0..2) aFlat[k][i * RLS_DIM + j] += w * g[i] * g[j]
		}
		anyDataObserved[k] = true
	}

	private fun evaluateSlotBlk5Locked(k: Int, hipDynamicOk: Boolean, hasWaist: Boolean, freshNow: Boolean) {
		val blkDtS = blkDtSum[k]
		if (anyDataObserved[k] && blkDtS > 0.0) {
			val alpha = exp(-blkDtS / TAU_FORGET_S)
			val a = aFlat[k]
			val c = cVec[k]
			for (idx in 0 until RLS_MAT_SIZE) a[idx] = aPriorFlat[idx] + alpha * (a[idx] - aPriorFlat[idx])
			for (i in 0 until RLS_DIM) c[i] *= alpha
		}

		val nFresh = blkFreshCount[k]
		val nG = blkGCount[k]
		val validDt = blkValidDtSum[k]
		val blockFilled = blkBinsElapsed[k] == BLK_SAMPLES &&
			nFresh >= BLK_MIN_FILL_BINS &&
			blkMaxConsecInvalid[k] <= BLK_MAX_GAP_BINS
		var admitted = false
		var kinematicallyQuiet = false
		var gbx = 0.0
		var gby = 0.0
		var gbz = 0.0
		var wxzRms = 0.0
		var wyBlkMean = 0.0
		if (hipDynamicOk && blockFilled && nG > 0 && validDt > 1e-6) {
			val gOff = k * 3
			val gmx = blkGsum[gOff]
			val gmy = blkGsum[gOff + 1]
			val gmz = blkGsum[gOff + 2]
			val gNorm = sqrt(gmx * gmx + gmy * gmy + gmz * gmz)
			if (gNorm > 1e-9) {
				val invGNorm = 1.0 / gNorm
				gbx = gmx * invGNorm
				gby = gmy * invGNorm
				gbz = gmz * invGNorm
				val bufOff = k * BLK_SAMPLES
				var maxTiltDeg = 0.0
				for (i in 0 until nG) {
					val idx = bufOff + i
					val gx = blkGxBuf[idx]
					val gy = blkGyBuf[idx]
					val gz = blkGzBuf[idx]
					val cx = gy * gbz - gz * gby
					val cy = gz * gbx - gx * gbz
					val cz = gx * gby - gy * gbx
					val tiltDeg = atan2(sqrt(cx * cx + cy * cy + cz * cz), gx * gbx + gy * gby + gz * gbz) * RAD_TO_DEG
					if (tiltDeg > maxTiltDeg) maxTiltDeg = tiltDeg
				}
				wxzRms = sqrt(blkWxzSqSum[k] / nFresh)
				val wySubRmsDps = sqrt(blkSubWySqSumDps2[k] / nFresh)
				val accRms = sqrt(blkAccSqSum[k] / nFresh)
				wyBlkMean = blkWySum[k] / validDt
				kinematicallyQuiet = maxTiltDeg < BLK_MAX_TILT_EXCURSION_DEG &&
					wxzRms < BLK_MAX_WXZ_RMS_DPS &&
					wySubRmsDps < BLK_MAX_WY_RMS_DPS &&
					accRms < BLK_MAX_ACC_RMS_MPS2 &&
					abs(wyBlkMean) < BLK_MAX_WY_ABS_DPM
			}
		}

		if (kinematicallyQuiet) {
			val slouchVetoed = isSlouchVetoedLocked(k, gbx, gby, gbz)
			pushSlouchSlotLocked(k, gbx, gby, gbz)
			if (!slouchVetoed && !isStftSlowTurnVetoedLocked(k, wyBlkMean)) {
				val sigma = SIGMA_BLK_DPM * (1.0 + 0.35 * (wxzRms / 1.5))
				val wyRms = sqrt(max(0.0, blkWySqSum[k] / nFresh - wyBlkMean * wyBlkMean))
				accumulateStaticBias(k, gbx, gby, gbz, wyBlkMean, sigma, wyRms)
				blk5AdmittedCount[k]++
				lastAdmittedBlk5TimeS[k] = totalTimeS
				highMotionSinceBlk5S[k] = 0.0
				admitted = true
			}
		} else if (!hipDynamicOk || blockFilled) {
			resetSlotSlouchLocked(k)
		}

		if (!admitted) pendingWy[k] = Double.NaN
		if (anyDataObserved[k]) {
			solveRlsLocked(k)
			if (freshNow && hasValidGpcb[k]) estDriftDpm[k] = evalShrinkageLocked(k, latestGPcb[k])
		}
		resetSlotBlockAccumulatorsLocked(k)

		if (!hasWaist && k == IkDefaults.IMU_HIP) {
			estDriftDpm[IkDefaults.IMU_WAIST] = estDriftDpm[IkDefaults.IMU_HIP]
			appliedSeatedDeg[IkDefaults.IMU_WAIST] = appliedSeatedDeg[IkDefaults.IMU_HIP]
			learnedAxisCount[IkDefaults.IMU_WAIST] = learnedAxisCount[IkDefaults.IMU_HIP]
			blk5AdmittedCount[IkDefaults.IMU_WAIST] = blk5AdmittedCount[IkDefaults.IMU_HIP]
			stftVetoCount[IkDefaults.IMU_WAIST] = stftVetoCount[IkDefaults.IMU_HIP]
			slouchVetoCount[IkDefaults.IMU_WAIST] = slouchVetoCount[IkDefaults.IMU_HIP]
			svfAnchorCount[IkDefaults.IMU_WAIST] = svfAnchorCount[IkDefaults.IMU_HIP]
		}
	}

	private fun limitTorsoPredictionLocked(
		adjYawDeg: DoubleArray,
		adjUpY: DoubleArray,
		curAppliedYawDeg: DoubleArray,
		outDeltaAppliedDeg: DoubleArray,
	) {
		for (k in 0..2) {
			val minUp = if (k == IkDefaults.IMU_CHEST) FENCE_R_CHEST_Y_MIN else FENCE_R_HIP_Y_MIN
			if (!slotFreshThisTick[k] || !adjUpY[k].isFinite() || adjUpY[k] <= minUp) return
			val yaw = adjYawDeg[k] + curAppliedYawDeg[k]
			if (!yaw.isFinite()) return
			torsoYEff[k] = IkMath.wrapDeg(yaw)
			torsoProposed[k] = outDeltaAppliedDeg[k]
		}
		for (k in 0..2) outDeltaAppliedDeg[k] = boundedTorsoDelta(k, torsoYEff, torsoProposed)
	}

	/** Advances the estimator by `dtS` seconds on the hot loop with zero heap allocations. */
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
		outOnlineDeltaDeg7: DoubleArray? = null,
		suppressArmApplyMask: Int = 0,
	) {
		val effOpticalMask = opticalSlotMask and ((1 shl NUM_IMUS) - 1)
		opticalSlotMaskBits = effOpticalMask
		for (k in 0 until NUM_IMUS) outDeltaAppliedDeg[k] = 0.0
		outOnlineDeltaDeg7?.fill(0.0)
		if (!enabled || pausedForTracking || pausedForCalibration || !dtS.isFinite() || dtS <= 0.0) {
			synchronized(stateLock) {
				val desiredActive = enabled && !pausedForTracking && !pausedForCalibration && seatedActiveState
				if (latestTelemetry.enabled != enabled || latestTelemetry.seatedPostureActive != desiredActive) {
					if (!enabled) {
						seatedActiveState = false
						clearAllTransientSignalsLocked()
					}
					publishTelemetryLocked()
				}
			}
			return
		}

		synchronized(stateLock) {
			val gapDetected = dtS > MAX_STEP_DT_S
			val dt = if (gapDetected || !hasTimeOrigin) 0.0 else dtS
			if (gapDetected) {
				clearAllTransientSignalsLocked()
			}

			val prevSeated = seatedActiveState
			seatedActiveState = seatedPosture

			totalTimeS += dtS
			hasTimeOrigin = true

			var anyOmega = false
			for (k in 0 until NUM_IMUS) {
				val opticalK = isOpticalSlot(k, effOpticalMask)
				if (opticalK || !isSlotActive(k, hasWaist, hasLeftArm, hasRightArm)) {
					if (prevSlotActive[k]) {
						prevSlotActive[k] = false
						pendingWy[k] = Double.NaN
						hasPrevBinQ[k] = false
						clearBin(k)
						highMotionSinceBlk5S[k] = 0.0
						stftWriteIdx[k] = 0
						stftCount[k] = 0
						stftConsecInvalid[k] = 0
						stftLastValidWyDpm[k] = 0.0
						hasStftLastValidWy[k] = false
						resetSlotSlouchLocked(k)
						resetSlotBlockAccumulatorsLocked(k, initialBlkSampleIdx(k))
					}
					intervalOmegaSupported[k] = false
					intervalAccSupported[k] = false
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
					val startIdx = (phase + initialBlkSampleIdx(k)) % BLK_SAMPLES
					resetSlotBlockAccumulatorsLocked(k, startIdx)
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

				if ((freshK || !hasValidGpcb[k]) && quatFinite) {
					hasValidGpcb[k] = IkMath.computeGpcbFromQuat(qx, qy, qz, qw, latestGPcb[k])
				}
				measureInterval(k, qw, qx, qy, qz, freshK, accNormMps2[k], dt)
				if (intervalOmegaSupported[k]) anyOmega = true
			}

			// On a delayed tick the caller admits only bracketed receipts.
			// With no physical chip spanning it, start a new grid at the
			// next seed without applying spurious seated prediction.
			if (dt > SAMPLE_DT_S && !anyOmega) {
				for (k in 0 until NUM_IMUS) {
					if (!prevSlotActive[k]) continue
					estDriftDpm[k] = if (slotFreshThisTick[k] && hasValidGpcb[k]) evalShrinkageLocked(k, latestGPcb[k]) else 0.0
				}
				if (!hasWaist) {
					slotFreshThisTick[IkDefaults.IMU_WAIST] = slotFreshThisTick[IkDefaults.IMU_HIP]
					estDriftDpm[IkDefaults.IMU_WAIST] = estDriftDpm[IkDefaults.IMU_HIP]
				}
				clearAllTransientSignalsLocked()
				if (prevSeated != seatedPosture || latestTelemetry.enabled != enabled) {
					publishTelemetryLocked()
				}
				return
			}

			val dtMin = dt / 60.0
			for (k in 0 until NUM_IMUS) {
				if (!prevSlotActive[k]) continue
				val freshK = slotFreshThisTick[k]
				if (freshK && hasValidGpcb[k]) {
					val gSlot = latestGPcb[k]
					val rShrunk = evalShrinkageLocked(k, gSlot)
					estDriftDpm[k] = rShrunk
					if (dt <= SAMPLE_DT_S || intervalOmegaSupported[k]) {
						val p = phiPcb[k]
						p[0] += gSlot[0] * dtMin
						p[1] += gSlot[1] * dtMin
						p[2] += gSlot[2] * dtMin
						if (hipWalkActiveNow) phiWalk[k] += dtMin

						if (seatedPosture) {
							val isArm = k >= IkDefaults.IMU_L_UA
							val armSuppressed = isArm && (suppressArmApplyMask and (1 shl (k - IkDefaults.IMU_L_UA)) != 0)
							if (!armSuppressed) {
								val minBlk = if (isArm) MIN_BLK5_APPLY_ARM else MIN_BLK5_APPLY_BODY_LEG
								val staleLim = if (isArm) ACTIVE_BLK5_STALE_S_ARM else ACTIVE_BLK5_STALE_S_BODY_LEG
								val recentStatic = (totalTimeS - lastAdmittedBlk5TimeS[k]) <= staleLim
								val motionOk = !isArm || highMotionSinceBlk5S[k] <= ACTIVE_ARM_HIGH_MOTION_LIMIT_S
								if (blk5AdmittedCount[k] >= minBlk && recentStatic && motionOk) {
									val dThetaPredDeg = (rShrunk / 60.0) * dt
									thetaPredDeg[k] += dThetaPredDeg
									outDeltaAppliedDeg[k] = -dThetaPredDeg
								}
							}
						}
					}
				} else if (!freshK) {
					estDriftDpm[k] = 0.0
				}
			}

			if (seatedPosture) {
				// Save the causal chip prediction before consulting displayed torso yaw.
				if (outOnlineDeltaDeg7 != null) {
					outDeltaAppliedDeg.copyInto(outOnlineDeltaDeg7, endIndex = 7)
					if (!hasWaist) outOnlineDeltaDeg7[IkDefaults.IMU_WAIST] = outOnlineDeltaDeg7[IkDefaults.IMU_HIP]
				}
				if (torsoSafetyFenceEnabled && hasWaist) {
					limitTorsoPredictionLocked(adjYawDeg, adjUpY, curAppliedYawDeg, outDeltaAppliedDeg)
				}
				for (k in 0 until NUM_IMUS) appliedSeatedDeg[k] += outDeltaAppliedDeg[k]
			}
			if (!hasWaist) {
				slotFreshThisTick[IkDefaults.IMU_WAIST] = slotFreshThisTick[IkDefaults.IMU_HIP]
				outDeltaAppliedDeg[IkDefaults.IMU_WAIST] = outDeltaAppliedDeg[IkDefaults.IMU_HIP]
				estDriftDpm[IkDefaults.IMU_WAIST] = estDriftDpm[IkDefaults.IMU_HIP]
				if (seatedPosture && slotFreshThisTick[IkDefaults.IMU_HIP]) {
					appliedSeatedDeg[IkDefaults.IMU_WAIST] = appliedSeatedDeg[IkDefaults.IMU_HIP]
				}
			}

			val anyBlk5Completed = integrateBins(dt, hasWaist, effOpticalMask)
			if (anyBlk5Completed || prevSeated != seatedPosture || latestTelemetry.enabled != enabled) {
				publishTelemetryLocked()
			}
		}
	}

	/** Feeds AutoHeading SVF4 room-anchored heading observations into the 5-state RLS. */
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
				if (isOpticalSlot(k, effOpticalMask) || !svfMaskObs[k]) continue
				if ((dropWaist && k == IkDefaults.IMU_WAIST) || (dropLeftArm && k == IkDefaults.IMU_L_UA) || (dropRightArm && k == IkDefaults.IMU_R_UA)) continue

				val corDeg = svfCorObsDeg[k]
				val nodeInfRaw = svfNodeInfo[k]
				if (!corDeg.isFinite() || !nodeInfRaw.isFinite()) continue
				val infK = if (k == IkDefaults.IMU_CHEST) max(nodeInfRaw, svfChInfo) else nodeInfRaw
				if (!infK.isFinite() || infK < minEdgeInfo) continue

				val p = phiPcb[k]
				val pNorm = sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2])
				if ((pNorm < 1e-4 && phiWalk[k] < 1e-4) || totalTimeS - lastSvfAnchorTimeS[k] < MIN_SVF_ANCHOR_SPACING_S) continue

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
					if (absRes > SVF_HUBER_DELTA_DEG) huber = SVF_HUBER_DELTA_DEG / absRes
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
					for (j in 0 until RLS_DIM) a[iOff + j] += wSvf * hi * h[j]
				}

				if (pNorm >= PHI_SVF_SPAN_MAX_MIN) {
					schurMarginalizeC0Only(k)
					val w0 = huber / (sigEff * sigEff)
					a[4 * RLS_DIM + 4] += w0
					c[4] += w0 * ySvf
				}

				anyDataObserved[k] = true
				svfAnchorCount[k]++
				solveRlsLocked(k)
				if (hasValidGpcb[k]) estDriftDpm[k] = evalShrinkageLocked(k, latestGPcb[k])
				anyUpdated = true
			}
			if (anyUpdated) publishTelemetryLocked()
		}
	}

	/** Yaw reset: marginalizes `c_0` & `b_walk`, caps `tr(A_obs[:3,:3]) <= 15.0`, clears transient state. */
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
				solveRlsLocked(k)
				appliedSeatedDeg[k] = 0.0
				thetaPredDeg[k] = 0.0
				estDriftDpm[k] = if (!isOpticalSlot(k, opticalSlotMaskBits) && hasValidGpcb[k]) evalShrinkageLocked(k, latestGPcb[k]) else 0.0
			}
			clearAllTransientSignalsLocked()
			publishTelemetryLocked()
		}
	}

	/** Mounting reset: preserves physical PCB bias `b_pcb` with same reset semantics as yaw reset. */
	fun onMountingReset() = onYawReset()

	/** Playspace recenter shift: marginalizes `c_0`, preserves `b_pcb`, `b_walk`, and `appliedSeatedDeg`. */
	fun onRecenterShift() {
		synchronized(stateLock) {
			for (k in 0 until NUM_IMUS) {
				schurResetC0(k)
				solveRlsLocked(k)
				estDriftDpm[k] = if (!isOpticalSlot(k, opticalSlotMaskBits) && hasValidGpcb[k]) evalShrinkageLocked(k, latestGPcb[k]) else 0.0
			}
			clearAllTransientSignalsLocked()
			publishTelemetryLocked()
		}
	}

	private fun resetBiasLocked(k: Int) {
		System.arraycopy(aPriorFlat, 0, aFlat[k], 0, RLS_MAT_SIZE)
		cVec[k].fill(0.0)
		xCur[k].fill(0.0)
		resetAInv3x3ToPriorLocked(k)
		phiPcb[k].fill(0.0)
		latestGPcb[k].fill(0.0)
		prevBinQ[k].fill(0.0)
		phiWalk[k] = 0.0
		anyDataObserved[k] = false
		pendingWy[k] = Double.NaN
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
		slouchVetoCount[k] = 0L
		svfAnchorCount[k] = 0L
		prevSlotActive[k] = false
		hasValidGpcb[k] = false
		hasPrevBinQ[k] = false
		clearBin(k)
		stftWriteIdx[k] = 0
		stftCount[k] = 0
		stftConsecInvalid[k] = 0
		stftLastValidWyDpm[k] = 0.0
		hasStftLastValidWy[k] = false
		resetSlotSlouchLocked(k)
		resetSlotBlockAccumulatorsLocked(k, initialBlkSampleIdx(k))
	}

	/** A replacement chip has its own bias, even when it occupies the same role. */
	fun resetSlot(slot: Int) {
		if (slot !in 0 until NUM_IMUS) return
		synchronized(stateLock) {
			resetBiasLocked(slot)
			publishTelemetryLocked()
		}
	}

	fun onFullReset() {
		synchronized(stateLock) {
			totalTimeS = 0.0
			seatedActiveState = false
			for (k in 0 until NUM_IMUS) resetBiasLocked(k)
			clearAllTransientSignalsLocked()
			publishTelemetryLocked()
		}
	}

	fun setPausedForTracking(paused: Boolean) {
		val changed = (pausedForTracking != paused)
		pausedForTracking = paused
		if (!changed) return
		if (paused) {
			synchronized(stateLock) {
				clearAllTransientSignalsLocked()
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
					solveRlsLocked(k)
					appliedSeatedDeg[k] = 0.0
					thetaPredDeg[k] = 0.0
				}
			}
			clearAllTransientSignalsLocked()
			publishTelemetryLocked()
		}
	}

	fun onUnpauseTracking() {
		pausedForTracking = false
		synchronized(stateLock) {
			clearAllTransientSignalsLocked()
			publishTelemetryLocked()
		}
	}

	private fun fillTelemetryArraysLocked(dst: SeatedDriftTelemetry, activePosture: Boolean): Int {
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
			if (activePosture && abs(drift) > 0.0) activeCnt++
		}
		return activeCnt
	}

	private fun publishTelemetryLocked() {
		val writeIdx = telemetryWriteIdx
		val views = telemetrySlots[writeIdx]
		telemetryWriteIdx = writeIdx xor 1
		val en = enabled
		val activePosture = en && !pausedForTracking && !pausedForCalibration && seatedActiveState
		val activeCnt = fillTelemetryArraysLocked(views[1], activePosture)
		latestTelemetry = views[
			if (activePosture) {
				2 + activeCnt
			} else if (en) {
				1
			} else {
				0
			},
		]
	}

	@JvmOverloads
	fun getTelemetry(copyArrays: Boolean = true): SeatedDriftTelemetry {
		if (!copyArrays) return latestTelemetry
		synchronized(stateLock) {
			val en = enabled
			val activePosture = en && !pausedForTracking && !pausedForCalibration && seatedActiveState
			val dst = createEmptyTelemetry()
			val activeCnt = fillTelemetryArraysLocked(dst, activePosture)
			return dst.copy(enabled = en, seatedPostureActive = activePosture, activeSeatedCount = activeCnt)
		}
	}

	fun getEstimatedBpcb(slot: Int): DoubleArray = if (slot !in 0 until NUM_IMUS) {
		DoubleArray(3)
	} else {
		synchronized(stateLock) { doubleArrayOf(xCur[slot][0], xCur[slot][1], xCur[slot][2]) }
	}

	fun getEstimatedBWalk(slot: Int): Double = if (slot !in 0 until NUM_IMUS) 0.0 else synchronized(stateLock) { xCur[slot][3] }

	fun getThetaPredDeg(slot: Int): Double = if (slot !in 0 until NUM_IMUS) 0.0 else synchronized(stateLock) { thetaPredDeg[slot] }

	internal fun debugHip5sWriteIdx(): Int = synchronized(stateLock) { hip5sWriteIdx }

	internal fun debugHipWalkRingIdx(): Int = synchronized(stateLock) { hipWalkRingIdx }

	internal fun debugStftCount(slot: Int): Int = synchronized(stateLock) { stftCount[slot] }

	internal fun debugBlkGCount(slot: Int): Int = synchronized(stateLock) { blkGCount[slot] }

	internal fun debugBlkFreshCount(slot: Int): Int = synchronized(stateLock) { blkFreshCount[slot] }

	internal fun debugBlkSampleIdx(slot: Int): Int = synchronized(stateLock) { blkSampleIdx[slot] }

	internal fun debugGridPhase(): Int = synchronized(stateLock) { phase }

	internal fun debugHasTimeOrigin(): Boolean = synchronized(stateLock) { hasTimeOrigin }

	internal fun debugSlouchVetoCount(slot: Int): Long = if (slot !in 0 until NUM_IMUS) 0L else synchronized(stateLock) { slouchVetoCount[slot] }
}

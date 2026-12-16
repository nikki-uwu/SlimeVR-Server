package dev.slimevr.tracking.processor.ik

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Quiet 4x4 Drift Observer (`[Delta_theta, b_x, b_y, b_z]` per tracker).
 *
 * Strictly zero-alloc (`0 B/tick`) and Android API 26 clean:
 * 1. Joint 4x4 state `[Delta_theta, b_x, b_y, b_z]` with `Delta_theta` separated from inherited entry error `e_0`,
 *    exact Dianetti & Crassidis integrated process noise `Q_d`, orthogonal `P_perp` tilt inflation,
 *    freshness-decayed open-loop coasting, and exact Joseph-form 5 s interval displacement updates (`h_b = int g dt`).
 * 2. Per-tracker independence (`hipDynamicOk`-free) with strictly synchronized `5 s` (`0.000 s` skew) LOO
 *    peer + HMD common-mode swivel witness, adaptive 2-fold CV AC sway regression + direct `(wx, wz)->wy`
 *    coupling, causal `15 s` (`375`-sample) Hann Benesty Double-Talk Detector, and explicit Skog et al. (2023)
 *    stationarity probability `p_stat` dropping contaminated blocks upstream of the 4x4 KF.
 * 3. Single deduplicated directional memory buffer (`16` entries, `6`-entry protected recent tail,
 *    D-optimal minimum-leverage eviction) + 3D Winsorized Page-CUSUM changepoint fencing + reversal-safe `15 dpm` STFT.
 * 4. Uncertainty-Interval Clamp (`clamp(c, mu - k*sigma, mu + k*sigma)`, `k = 1.25`)
 *    with `35 deg` safety rail and `0.15 deg/s` slew limit.
 */
internal class Stage2QuietObserver {
	companion object {
		private const val NUM_IMUS = SeatedLyingDriftEstimator.NUM_IMUS
		private const val BODY_SLOTS = 7
		private const val BLK_SAMPLES = SeatedLyingDriftEstimator.BLK_SAMPLES
		private const val BLK_MIN_FILL = SeatedLyingDriftEstimator.BLK_MIN_FILL_BINS
		private const val BLK_MAX_GAP = SeatedLyingDriftEstimator.BLK_MAX_GAP_BINS
		private const val BLK_SUB_BINS = SeatedLyingDriftEstimator.BLK_SUB_BINS
		private const val SAMPLE_DT_S = SeatedLyingDriftEstimator.SAMPLE_DT_S
		private const val SAMPLE_HZ = SeatedLyingDriftEstimator.SAMPLE_HZ
		private const val RAD_TO_DEG = 180.0 / PI

		private const val PRIOR_VAR_PCB_DPM2 = SeatedLyingDriftEstimator.SIGMA_PRIOR_PCB_DPM * SeatedLyingDriftEstimator.SIGMA_PRIOR_PCB_DPM
		private const val MAX_VAR_THETA_DEG2 = 400.0
		private const val FTZ_THRESH = 1e-20

		// Dianetti & Crassidis continuous process noise intensities
		private const val Q_THETA_DEG2_PER_MIN = 0.03
		private const val Q_PAR_DPM2_PER_MIN = 0.050
		private const val Q_PERP_DPM2_PER_MIN = 0.015
		private const val COAST_FRESH_FULL_S = 25.0
		private const val COAST_FRESH_TAU_S = 75.0
		private const val COAST_FRESH_HARD_S = 180.0

		// Measurement calibration & breathing pairing
		private const val SIGMA_RATE_FLOOR_DPM = 0.70
		private const val LEAK_5S = 0.3072
		private const val P_STAT_MIN = 0.22
		private const val HUBER_DELTA_RATE_DPM = 4.0

		// Causal zero-DC bandpass [0.05, 1.50] Hz at 25 Hz (2-pole LPF - 2-pole LPF)
		private val BP_A_HI = 1.0 - exp(-2.0 * PI * 1.50 / SAMPLE_HZ)
		private val BP_A_LO = 1.0 - exp(-2.0 * PI * 0.05 / SAMPLE_HZ)

		// Upstream B2 sway witness & 15 s Hann Benesty DTD parameters
		private const val RING_BLOCKS = 3
		private const val RING_LEN = RING_BLOCKS * BLK_SAMPLES
		private const val R2_WARN_THRESH = 0.65
		private const val R2_FULL_THRESH = 0.90
		private const val DTD_SNR_FLOOR = 1.40
		private const val DTD_RATE_FLOOR_DPM = 0.70
		private const val CM_AC_CORR_MIN = 0.55
		private const val CM_AC_STD_MIN_DPM = 2.0
		private const val CM_DC_MIN_DPM = 0.85
		private const val CM_DC_REL_TOL = 0.75
		private const val CM_HMD_STD_MAX_DPS = 4.0
		private const val PEER_MAX_ACC_MPS2 = 1.50
		private const val PEER_MAX_WXZ_DPS = 6.50
		private const val REF_MIN_STD_DPM = 0.80
		private const val REF_MIN_CORR = 0.40
		private const val MAX_REFS = 3

		// 3D Winsorized Page-CUSUM & deduplicated directional memory
		private const val CUSUM_ALLOW = 0.85
		private const val CUSUM_THRESH = 5.2
		private const val CUSUM_JUMP_VAR_DPM2 = 4.0
		private const val MEM_CAP = 16
		private const val MEM_RECENT_PROTECT = 6
		private const val MEM_MAX_AGE_S = 900.0
		private const val COS_30_DEG = 0.8660254037844387
		private const val COS_6_DEG = 0.9945218953682733

		// Reversal-safe STFT cap, uncertainty-interval multiplier & output rails
		const val STFT_CONST_BIAS_MAX_S2_DPM = 15.0
		const val K_SIGMA = 1.25
		const val MAX_OFFSET_DEG = 35.0
		const val MAX_SLEW_DEG_PER_S = 0.15
		private const val ARM_HIGH_MOTION_LIMIT_S = 20.0
		private const val MIN_BLK5_ARM = 4L

		private fun ftz(v: Double): Double = if (abs(v) < FTZ_THRESH) 0.0 else v

		private fun makeNormalizedHann(n: Int): DoubleArray {
			val w = DspFilters.makeHannWindow(n)
			var sum = 0.0
			for (i in 0 until n) sum += w[i]
			if (sum > 0.0) {
				val inv = 1.0 / sum
				for (i in 0 until n) w[i] *= inv
			}
			return w
		}

		private fun invertSym3x3(m: DoubleArray, out: DoubleArray): Boolean {
			val a00 = m[0]
			val a01 = m[1]
			val a02 = m[2]
			val a11 = m[4]
			val a12 = m[5]
			val a22 = m[8]
			val c00 = a11 * a22 - a12 * a12
			val c01 = a02 * a12 - a01 * a22
			val c02 = a01 * a12 - a02 * a11
			val c11 = a00 * a22 - a02 * a02
			val c12 = a01 * a02 - a00 * a12
			val c22 = a00 * a11 - a01 * a01
			val det = a00 * c00 + a01 * c01 + a02 * c02
			if (!det.isFinite() || det <= 1e-12) return false
			val inv = 1.0 / det
			out[0] = c00 * inv
			out[1] = c01 * inv
			out[2] = c02 * inv
			out[3] = c01 * inv
			out[4] = c11 * inv
			out[5] = c12 * inv
			out[6] = c02 * inv
			out[7] = c12 * inv
			out[8] = c22 * inv
			return true
		}
	}

	// 4x4 state x = [Delta_theta, bx, by, bz] and covariance P (flat 4x4) per slot
	private val x4 = Array(NUM_IMUS) { DoubleArray(4) }
	private val p4 = Array(NUM_IMUS) { DoubleArray(16) }
	private val holdActive = BooleanArray(NUM_IMUS)
	private val tiltRefG = Array(NUM_IMUS) { DoubleArray(3) }
	private val hasTiltRefG = BooleanArray(NUM_IMUS)
	private val tiltInflatedQ = DoubleArray(NUM_IMUS)
	private val cusumVec = Array(NUM_IMUS) { DoubleArray(3) }
	private val cusumEpoch = IntArray(NUM_IMUS)
	private val lastAdmittedTimeS = DoubleArray(NUM_IMUS) { Double.NEGATIVE_INFINITY }
	private val admittedCount = LongArray(NUM_IMUS)

	// Pending 5 s high-breathing block for 10 s displacement pairing
	private val pendValid = BooleanArray(NUM_IMUS)
	private val pendZDeg = DoubleArray(NUM_IMUS)
	private val pendR = DoubleArray(NUM_IMUS)
	private val pendHb = DoubleArray(NUM_IMUS * 3)
	private val pendG = DoubleArray(NUM_IMUS * 3)

	// Single deduplicated directional memory buffer per slot (each block stored AT MOST ONCE)
	private val memGx = DoubleArray(NUM_IMUS * MEM_CAP)
	private val memGy = DoubleArray(NUM_IMUS * MEM_CAP)
	private val memGz = DoubleArray(NUM_IMUS * MEM_CAP)
	private val memRateVar = DoubleArray(NUM_IMUS * MEM_CAP)
	private val memTimeS = DoubleArray(NUM_IMUS * MEM_CAP)
	private val memEpoch = IntArray(NUM_IMUS * MEM_CAP)
	private val memValid = BooleanArray(NUM_IMUS * MEM_CAP)
	private val memSeq = LongArray(NUM_IMUS * MEM_CAP)
	private var nextMemSeq = 1L

	// Strictly synchronized 5 s (125-bin @ 25 Hz) block buffers shared across slots 0..8 and HMD
	private var syncBinIdx = 0
	private var syncBlockCounter = 0L
	private val blkFresh = IntArray(NUM_IMUS)
	private val blkConsecInv = IntArray(NUM_IMUS)
	private val blkMaxConsecInv = IntArray(NUM_IMUS)
	private val blkZDeg = DoubleArray(NUM_IMUS)
	private val blkValidDtS = DoubleArray(NUM_IMUS)
	private val blkHb = DoubleArray(NUM_IMUS * 3)
	private val blkGCount = IntArray(NUM_IMUS)
	private val blkGx = DoubleArray(NUM_IMUS * BLK_SAMPLES)
	private val blkGy = DoubleArray(NUM_IMUS * BLK_SAMPLES)
	private val blkGz = DoubleArray(NUM_IMUS * BLK_SAMPLES)
	private val blkWxzSq = DoubleArray(NUM_IMUS)
	private val blkWyDpmSq = DoubleArray(NUM_IMUS)
	private val blkAccSq = DoubleArray(NUM_IMUS)
	private val blkPeakAcc2 = DoubleArray(NUM_IMUS)
	private val blkSubInIdx = IntArray(NUM_IMUS)
	private val blkSubCnt = IntArray(NUM_IMUS)
	private val blkSubWySum = DoubleArray(NUM_IMUS)
	private val blkSubWySq = DoubleArray(NUM_IMUS)

	// Direct centered (wx, wz) -> wy coupling sums per block (in deg/s)
	private val sumWx = DoubleArray(NUM_IMUS)
	private val sumWy = DoubleArray(NUM_IMUS)
	private val sumWz = DoubleArray(NUM_IMUS)
	private val sumWx2 = DoubleArray(NUM_IMUS)
	private val sumWz2 = DoubleArray(NUM_IMUS)
	private val sumWxWy = DoubleArray(NUM_IMUS)
	private val sumWyWz = DoubleArray(NUM_IMUS)
	private val sumWxWz = DoubleArray(NUM_IMUS)

	// Per-bin 25 Hz zero-DC bandpass state (3 channels: wy, wx, wz per slot; 4 IIR poles each)
	private val bpInit = BooleanArray(NUM_IMUS)
	private val bpHi1 = DoubleArray(NUM_IMUS * 3)
	private val bpHi2 = DoubleArray(NUM_IMUS * 3)
	private val bpLo1 = DoubleArray(NUM_IMUS * 3)
	private val bpLo2 = DoubleArray(NUM_IMUS * 3)
	private val binValid = BooleanArray(NUM_IMUS * BLK_SAMPLES)
	private val binWyRaw = DoubleArray(NUM_IMUS * BLK_SAMPLES)
	private val binWyBp = DoubleArray(NUM_IMUS * BLK_SAMPLES)
	private val binWxBp = DoubleArray(NUM_IMUS * BLK_SAMPLES)
	private val binWzBp = DoubleArray(NUM_IMUS * BLK_SAMPLES)

	// Synchronized HMD 40 ms bin & 125-bin block accumulator
	private var hmdIntervalWyDps = 0.0
	private var hmdIntervalValid = false
	private var hmdBinWySum = 0.0
	private var hmdBinSupportS = 0.0
	private val hmdBinWyDps = DoubleArray(BLK_SAMPLES)
	private val hmdBinValid = BooleanArray(BLK_SAMPLES)

	// 15 s (3-contiguous-block) strictly causal Hann ring per slot for Benesty DTD
	private val hann375 = makeNormalizedHann(RING_LEN)
	private val hann125 = makeNormalizedHann(BLK_SAMPLES)
	private val ringBlocks = IntArray(NUM_IMUS)
	private val ringLastBlkId = LongArray(NUM_IMUS) { -10L }
	private val ringWyRaw = DoubleArray(NUM_IMUS * RING_LEN)
	private val ringSwayAc = DoubleArray(NUM_IMUS * RING_LEN)
	private val ringPeerDc = DoubleArray(NUM_IMUS * RING_BLOCKS)

	// Per-block evaluation summary scratch (0 B/tick)
	private val blkFilled = BooleanArray(NUM_IMUS)
	private val blkKinQuiet = BooleanArray(NUM_IMUS)
	private val blkPeerElig = BooleanArray(NUM_IMUS)
	private val blkGbX = DoubleArray(NUM_IMUS)
	private val blkGbY = DoubleArray(NUM_IMUS)
	private val blkGbZ = DoubleArray(NUM_IMUS)
	private val blkMaxTilt = DoubleArray(NUM_IMUS)
	private val blkWxzRms = DoubleArray(NUM_IMUS)
	private val blkWySubRms = DoubleArray(NUM_IMUS)
	private val blkAccRms = DoubleArray(NUM_IMUS)
	private val blkPeakAcc = DoubleArray(NUM_IMUS)
	private val blkWyMean = DoubleArray(NUM_IMUS)
	private val blkWyRms = DoubleArray(NUM_IMUS)
	private val blkR2Self = DoubleArray(NUM_IMUS)

	// Reusable small scratch buffers (zero heap allocation)
	private val yAcBuf = DoubleArray(BLK_SAMPLES)
	private val peerMeanAc = DoubleArray(BLK_SAMPLES)
	private val sSwayBuf = DoubleArray(BLK_SAMPLES)
	private val candBuf = DoubleArray(8 * BLK_SAMPLES)
	private val candCorr = DoubleArray(8)
	private val selIdx = IntArray(MAX_REFS)
	private val selCols = DoubleArray(MAX_REFS * BLK_SAMPLES)
	private val regA = DoubleArray(MAX_REFS * MAX_REFS)
	private val regB = DoubleArray(MAX_REFS)
	private val regL = DoubleArray(MAX_REFS * MAX_REFS)
	private val regW = DoubleArray(MAX_REFS)
	private val regWa = DoubleArray(MAX_REFS)
	private val regWb = DoubleArray(MAX_REFS)
	private val predCv = DoubleArray(BLK_SAMPLES)
	private val peerDcScratch = DoubleArray(BODY_SLOTS)
	private val ph4 = DoubleArray(4)
	private val k4 = DoubleArray(4)
	private val tmpM4 = DoubleArray(16)
	private val tmpP4 = DoubleArray(16)
	private val dOptJ = DoubleArray(9)
	private val dOptInv = DoubleArray(9)
	private val eigWork3 = DoubleArray(9)
	private val eigVals3 = DoubleArray(3)
	private val p3Copy = DoubleArray(9)

	// Temporary return fields from swivel/sway helpers (avoiding Pair/Triple allocations)
	private var tmpCmScore = 0.0
	private var tmpCmDcScore = 0.0
	private var tmpIsSwivel = false
	private var tmpPeerMedDc = 0.0
	private var tmpR2Cv = 0.0
	private var tmpResStd = 0.0

	init {
		for (k in 0 until NUM_IMUS) resetSlot(k)
	}

	fun resetSlot(k: Int) {
		x4[k].fill(0.0)
		val p = p4[k]
		p.fill(0.0)
		p[5] = PRIOR_VAR_PCB_DPM2
		p[10] = PRIOR_VAR_PCB_DPM2
		p[15] = PRIOR_VAR_PCB_DPM2
		holdActive[k] = false
		tiltRefG[k].fill(0.0)
		hasTiltRefG[k] = false
		tiltInflatedQ[k] = 0.0
		cusumVec[k].fill(0.0)
		cusumEpoch[k] = 0
		lastAdmittedTimeS[k] = Double.NEGATIVE_INFINITY
		admittedCount[k] = 0L
		pendValid[k] = false
		bpInit[k] = false
		ringBlocks[k] = 0
		ringLastBlkId[k] = -10L
		val mBase = k * MEM_CAP
		for (i in 0 until MEM_CAP) memValid[mBase + i] = false
		resetSlotSyncBlock(k)
	}

	fun onYawOrMountingReset() {
		for (k in 0 until NUM_IMUS) {
			resetHoldEpisode(k)
			// Preserve learned 3D PCB bias with a modest PSD variance floor across software resets
			val p = p4[k]
			p[5] += 0.04
			p[10] += 0.04
			p[15] += 0.04
			capDiagPreservingPsd4x4(p)
			cusumVec[k].fill(0.0)
			pendValid[k] = false
		}
		clearTransients()
	}

	fun onRecenterOrPause() {
		for (k in 0 until NUM_IMUS) {
			resetHoldEpisode(k)
			pendValid[k] = false
		}
		clearTransients()
	}

	fun clearTransients() {
		syncBinIdx = 0
		hmdIntervalWyDps = 0.0
		hmdIntervalValid = false
		hmdBinWySum = 0.0
		hmdBinSupportS = 0.0
		hmdBinValid.fill(false)
		for (k in 0 until NUM_IMUS) {
			resetSlotSyncBlock(k)
			bpInit[k] = false
			ringBlocks[k] = 0
			ringLastBlkId[k] = -10L
			pendValid[k] = false
		}
	}

	/** Reset ONLY the HOLD episode `[Delta_theta, P_{0,*}]`, preserving `b_pcb` and `P_bb`. */
	fun resetHoldEpisode(k: Int) {
		if (k !in 0 until NUM_IMUS) return
		holdActive[k] = false
		x4[k][0] = 0.0
		val p = p4[k]
		p[0] = 0.0
		p[1] = 0.0
		p[2] = 0.0
		p[3] = 0.0
		p[4] = 0.0
		p[8] = 0.0
		p[12] = 0.0
	}

	fun setHmdIntervalYawRate(hmdWyDps: Double, valid: Boolean) {
		if (valid && hmdWyDps.isFinite()) {
			hmdIntervalWyDps = hmdWyDps
			hmdIntervalValid = true
		} else {
			hmdIntervalWyDps = 0.0
			hmdIntervalValid = false
		}
	}

	fun addHmdPart(partS: Double) {
		if (hmdIntervalValid) {
			hmdBinWySum += hmdIntervalWyDps * partS
			hmdBinSupportS += partS
		}
	}

	fun finishHmdSyncBin() {
		val idx = syncBinIdx
		if (idx in 0 until BLK_SAMPLES) {
			val full = hmdBinSupportS >= SAMPLE_DT_S - 1e-9
			hmdBinValid[idx] = full
			hmdBinWyDps[idx] = if (full) hmdBinWySum * SAMPLE_HZ else 0.0
		}
		hmdBinWySum = 0.0
		hmdBinSupportS = 0.0
	}

	private fun resetSlotSyncBlock(k: Int) {
		val bStart = k * BLK_SAMPLES
		val bEnd = bStart + BLK_SAMPLES
		binValid.fill(false, bStart, bEnd)
		binWyRaw.fill(0.0, bStart, bEnd)
		binWyBp.fill(0.0, bStart, bEnd)
		binWxBp.fill(0.0, bStart, bEnd)
		binWzBp.fill(0.0, bStart, bEnd)
		blkFresh[k] = 0
		blkConsecInv[k] = syncBinIdx
		blkMaxConsecInv[k] = syncBinIdx
		blkZDeg[k] = 0.0
		blkValidDtS[k] = 0.0
		val gOff = k * 3
		blkHb[gOff] = 0.0
		blkHb[gOff + 1] = 0.0
		blkHb[gOff + 2] = 0.0
		blkGCount[k] = 0
		blkWxzSq[k] = 0.0
		blkWyDpmSq[k] = 0.0
		blkAccSq[k] = 0.0
		blkPeakAcc2[k] = 0.0
		blkSubInIdx[k] = 0
		blkSubCnt[k] = 0
		blkSubWySum[k] = 0.0
		blkSubWySq[k] = 0.0
		sumWx[k] = 0.0
		sumWy[k] = 0.0
		sumWz[k] = 0.0
		sumWx2[k] = 0.0
		sumWz2[k] = 0.0
		sumWxWy[k] = 0.0
		sumWyWz[k] = 0.0
		sumWxWz[k] = 0.0
	}

	private fun stepZeroDcBandpass(k: Int, wyDpm: Double, wxDpm: Double, wzDpm: Double, m: Int) {
		val ch = k * 3
		val bIdx = k * BLK_SAMPLES + m
		if (!bpInit[k]) {
			bpHi1[ch] = wyDpm
			bpHi2[ch] = wyDpm
			bpLo1[ch] = wyDpm
			bpLo2[ch] = wyDpm
			bpHi1[ch + 1] = wxDpm
			bpHi2[ch + 1] = wxDpm
			bpLo1[ch + 1] = wxDpm
			bpLo2[ch + 1] = wxDpm
			bpHi1[ch + 2] = wzDpm
			bpHi2[ch + 2] = wzDpm
			bpLo1[ch + 2] = wzDpm
			bpLo2[ch + 2] = wzDpm
			bpInit[k] = true
			binWyBp[bIdx] = 0.0
			binWxBp[bIdx] = 0.0
			binWzBp[bIdx] = 0.0
			return
		}
		// Channel 0: wyDpm
		var h1 = ftz(bpHi1[ch] + BP_A_HI * (wyDpm - bpHi1[ch]))
		var h2 = ftz(bpHi2[ch] + BP_A_HI * (h1 - bpHi2[ch]))
		var l1 = ftz(bpLo1[ch] + BP_A_LO * (wyDpm - bpLo1[ch]))
		var l2 = ftz(bpLo2[ch] + BP_A_LO * (l1 - bpLo2[ch]))
		bpHi1[ch] = h1
		bpHi2[ch] = h2
		bpLo1[ch] = l1
		bpLo2[ch] = l2
		binWyBp[bIdx] = h2 - l2

		// Channel 1: wxDpm
		val c1 = ch + 1
		h1 = ftz(bpHi1[c1] + BP_A_HI * (wxDpm - bpHi1[c1]))
		h2 = ftz(bpHi2[c1] + BP_A_HI * (h1 - bpHi2[c1]))
		l1 = ftz(bpLo1[c1] + BP_A_LO * (wxDpm - bpLo1[c1]))
		l2 = ftz(bpLo2[c1] + BP_A_LO * (l1 - bpLo2[c1]))
		bpHi1[c1] = h1
		bpHi2[c1] = h2
		bpLo1[c1] = l1
		bpLo2[c1] = l2
		binWxBp[bIdx] = h2 - l2

		// Channel 2: wzDpm
		val c2 = ch + 2
		h1 = ftz(bpHi1[c2] + BP_A_HI * (wzDpm - bpHi1[c2]))
		h2 = ftz(bpHi2[c2] + BP_A_HI * (h1 - bpHi2[c2]))
		l1 = ftz(bpLo1[c2] + BP_A_LO * (wzDpm - bpLo1[c2]))
		l2 = ftz(bpLo2[c2] + BP_A_LO * (l1 - bpLo2[c2]))
		bpHi1[c2] = h1
		bpHi2[c2] = h2
		bpLo1[c2] = l1
		bpLo2[c2] = l2
		binWzBp[bIdx] = h2 - l2
	}

	/** Ingest one completed 40 ms synchronized bin for slot `k`. */
	fun ingestSyncBinSlot(
		k: Int,
		accFull: Boolean,
		wx: Double,
		wy: Double,
		wz: Double,
		acc2: Double,
		gSlot: DoubleArray,
		pushGravity: Boolean,
	) {
		val m = syncBinIdx
		if (m !in 0 until BLK_SAMPLES) return
		val bIdx = k * BLK_SAMPLES + m
		val finiteBin = accFull &&
			wx.isFinite() &&
			wy.isFinite() &&
			wz.isFinite() &&
			acc2.isFinite() &&
			gSlot[0].isFinite() &&
			gSlot[1].isFinite() &&
			gSlot[2].isFinite()
		if (finiteBin) {
			val wyDpm = wy * 60.0
			binValid[bIdx] = true
			binWyRaw[bIdx] = wyDpm
			stepZeroDcBandpass(k, wyDpm, wx * 60.0, wz * 60.0, m)

			blkConsecInv[k] = 0
			blkFresh[k]++
			blkZDeg[k] += wy * SAMPLE_DT_S
			blkValidDtS[k] += SAMPLE_DT_S
			val gOff = k * 3
			val dtMin = SAMPLE_DT_S / 60.0
			blkHb[gOff] += gSlot[0] * dtMin
			blkHb[gOff + 1] += gSlot[1] * dtMin
			blkHb[gOff + 2] += gSlot[2] * dtMin
			if (pushGravity && blkGCount[k] < BLK_SAMPLES) {
				val gi = k * BLK_SAMPLES + blkGCount[k]++
				blkGx[gi] = gSlot[0]
				blkGy[gi] = gSlot[1]
				blkGz[gi] = gSlot[2]
			}
			blkWxzSq[k] += wx * wx + wz * wz
			blkWyDpmSq[k] += wyDpm * wyDpm
			blkAccSq[k] += acc2
			if (acc2 > blkPeakAcc2[k]) blkPeakAcc2[k] = acc2

			sumWx[k] += wx
			sumWy[k] += wy
			sumWz[k] += wz
			sumWx2[k] += wx * wx
			sumWz2[k] += wz * wz
			sumWxWy[k] += wx * wy
			sumWyWz[k] += wy * wz
			sumWxWz[k] += wx * wz

			blkSubWySum[k] += wy
			blkSubCnt[k]++
		} else {
			binValid[bIdx] = false
			binWyRaw[bIdx] = 0.0
			binWyBp[bIdx] = 0.0
			binWxBp[bIdx] = 0.0
			binWzBp[bIdx] = 0.0
			bpInit[k] = false
			blkConsecInv[k]++
			if (blkConsecInv[k] > blkMaxConsecInv[k]) blkMaxConsecInv[k] = blkConsecInv[k]
		}

		blkSubInIdx[k]++
		if (blkSubInIdx[k] == BLK_SUB_BINS) {
			val sc = blkSubCnt[k]
			if (sc > 0) {
				val my = blkSubWySum[k] / sc
				blkSubWySq[k] += sc * my * my
			}
			blkSubWySum[k] = 0.0
			blkSubCnt[k] = 0
			blkSubInIdx[k] = 0
		}
	}

	/**
	 * Advances the synchronized 125-bin clock. When all 125 bins (`5.000 s`) close,
	 * evaluates ALL active slots simultaneously against synchronized peers + HMD and runs 4x4 updates.
	 */
	fun advanceSyncBinAndMaybeClose(
		totalTimeS: Double,
		hasWaist: Boolean,
		prevSlotActive: BooleanArray,
		slotFreshNow: BooleanArray,
		hasValidGpcb: BooleanArray,
		latestGPcb: Array<DoubleArray>,
		owner: SeatedLyingDriftEstimator,
	): Boolean {
		syncBinIdx++
		if (syncBinIdx < BLK_SAMPLES) return false

		syncBlockCounter++
		evaluateSynchronizedBlockLocked(
			totalTimeS = totalTimeS,
			hasWaist = hasWaist,
			prevSlotActive = prevSlotActive,
			slotFreshNow = slotFreshNow,
			hasValidGpcb = hasValidGpcb,
			latestGPcb = latestGPcb,
			owner = owner,
		)
		syncBinIdx = 0
		hmdBinValid.fill(false)
		for (k in 0 until NUM_IMUS) resetSlotSyncBlock(k)
		return true
	}

	private fun computeDirectCouplingR2(k: Int, n: Int, yawVarDps2: Double): Double {
		if (n < 20) return 0.0
		val nd = n.toDouble()
		val a = sumWx2[k] - sumWx[k] * sumWx[k] / nd + nd * 0.0025
		val b = sumWz2[k] - sumWz[k] * sumWz[k] / nd + nd * 0.0025
		val c = sumWxWz[k] - sumWx[k] * sumWz[k] / nd
		val u = sumWxWy[k] - sumWx[k] * sumWy[k] / nd
		val v = sumWyWz[k] - sumWy[k] * sumWz[k] / nd
		val denom = (a * b - c * c) * nd * max(0.0001, yawVarDps2)
		if (!denom.isFinite() || denom <= 1e-12) return 0.0
		return ((b * u * u + a * v * v - 2.0 * c * u * v) / denom).coerceIn(0.0, 1.0)
	}

	private fun evaluateSynchronizedBlockLocked(
		totalTimeS: Double,
		hasWaist: Boolean,
		prevSlotActive: BooleanArray,
		slotFreshNow: BooleanArray,
		hasValidGpcb: BooleanArray,
		latestGPcb: Array<DoubleArray>,
		owner: SeatedLyingDriftEstimator,
	) {
		// Pass 1: Summarize HMD and every active slot on the exact same [t - 5.0 s, t] window
		var hmdCnt = 0
		var hmdSum = 0.0
		var hmdSq = 0.0
		for (m in 0 until BLK_SAMPLES) {
			if (hmdBinValid[m]) {
				val v = hmdBinWyDps[m]
				hmdSum += v
				hmdSq += v * v
				hmdCnt++
			}
		}
		val hmdOk = hmdCnt >= BLK_MIN_FILL
		val hmdMeanDps = if (hmdOk) hmdSum / hmdCnt else 0.0
		val hmdMeanDpm = hmdMeanDps * 60.0
		val hmdStdDps = if (hmdOk) sqrt(max(0.0, hmdSq / hmdCnt - hmdMeanDps * hmdMeanDps)) else 99.0

		for (k in 0 until NUM_IMUS) {
			blkFilled[k] = false
			blkKinQuiet[k] = false
			blkPeerElig[k] = false
			if (!prevSlotActive[k]) continue
			val nFresh = blkFresh[k]
			val nG = blkGCount[k]
			val validDt = blkValidDtS[k]
			val filled = nFresh >= BLK_MIN_FILL && blkMaxConsecInv[k] <= BLK_MAX_GAP && nG > 0 && validDt > 1e-6
			blkFilled[k] = filled
			if (!filled) continue

			val gOff = k * 3
			val hx = blkHb[gOff]
			val hy = blkHb[gOff + 1]
			val hz = blkHb[gOff + 2]
			val hNorm = sqrt(hx * hx + hy * hy + hz * hz)
			if (hNorm <= 1e-9) {
				blkFilled[k] = false
				continue
			}
			val invH = 1.0 / hNorm
			val gbx = hx * invH
			val gby = hy * invH
			val gbz = hz * invH
			blkGbX[k] = gbx
			blkGbY[k] = gby
			blkGbZ[k] = gbz

			var maxTilt = 0.0
			val bufOff = k * BLK_SAMPLES
			for (i in 0 until nG) {
				val gi = bufOff + i
				val gx = blkGx[gi]
				val gy = blkGy[gi]
				val gz = blkGz[gi]
				val cx = gy * gbz - gz * gby
				val cy = gz * gbx - gx * gbz
				val cz = gx * gby - gy * gbx
				val ang = atan2(sqrt(cx * cx + cy * cy + cz * cz), gx * gbx + gy * gby + gz * gbz) * RAD_TO_DEG
				if (ang > maxTilt) maxTilt = ang
			}
			blkMaxTilt[k] = maxTilt
			val wxzRms = sqrt(blkWxzSq[k] / nFresh)
			val wySubRms = sqrt(blkSubWySq[k] / nFresh)
			val accRms = sqrt(blkAccSq[k] / nFresh)
			val peakAcc = sqrt(blkPeakAcc2[k])
			val wyMeanDpm = (blkZDeg[k] / validDt) * 60.0
			val wyRmsDpm = sqrt(max(0.0, blkWyDpmSq[k] / nFresh - wyMeanDpm * wyMeanDpm))
			val yawVarDps2 = (wyRmsDpm / 60.0) * (wyRmsDpm / 60.0)

			blkWxzRms[k] = wxzRms
			blkWySubRms[k] = wySubRms
			blkAccRms[k] = accRms
			blkPeakAcc[k] = peakAcc
			blkWyMean[k] = wyMeanDpm
			blkWyRms[k] = wyRmsDpm
			blkR2Self[k] = computeDirectCouplingR2(k, nFresh, yawVarDps2)

			blkKinQuiet[k] = maxTilt < SeatedLyingDriftEstimator.BLK_MAX_TILT_EXCURSION_DEG &&
				wxzRms < SeatedLyingDriftEstimator.BLK_MAX_WXZ_RMS_DPS &&
				wySubRms < SeatedLyingDriftEstimator.BLK_MAX_WY_RMS_DPS &&
				accRms < SeatedLyingDriftEstimator.BLK_MAX_ACC_RMS_MPS2 &&
				abs(wyMeanDpm) < SeatedLyingDriftEstimator.BLK_MAX_WY_ABS_DPM

			if (k < BODY_SLOTS && (hasWaist || k != IkDefaults.IMU_WAIST)) {
				blkPeerElig[k] = peakAcc < PEER_MAX_ACC_MPS2 && wxzRms < PEER_MAX_WXZ_DPS
			}
		}

		// Pass 2: Per-slot synchronized screening + 15 s Hann Benesty DTD + 4x4 Joseph update
		for (k in 0 until NUM_IMUS) {
			if (!prevSlotActive[k]) continue
			if (k == IkDefaults.IMU_WAIST && !hasWaist) continue
			var keepPending = false
			if (blkKinQuiet[k]) {
				val gbx = blkGbX[k]
				val gby = blkGbY[k]
				val gbz = blkGbZ[k]
				val wyMean = blkWyMean[k]
				val wxzRms = blkWxzRms[k]
				val wySubRms = blkWySubRms[k]
				val accRms = blkAccRms[k]
				val maxTilt = blkMaxTilt[k]
				val wyRms = blkWyRms[k]
				val peakAcc = blkPeakAcc[k]

				// Per-tracker slouch history independent of hipDynamicOk
				val slouchVetoed = owner.checkAndPushSlouchS2Locked(k, gbx, gby, gbz)

				// Synchronized LOO peer + HMD swivel witness (0.000 s skew)
				computeCommonModeSwivel(k, hasWaist, hmdOk, hmdMeanDpm, hmdStdDps)
				var cmScore = tmpCmScore
				val cmDcScore = tmpCmDcScore
				var isSwivel = tmpIsSwivel
				val peerMedDc = tmpPeerMedDc

				// Adaptive 2-fold CV AC sway regression (self transverse + synchronized quiet peers)
				computeAdaptiveSwayR2Cv(k, hasWaist)
				val r2Sway = max(tmpR2Cv, blkR2Self[k])
				val resStd = tmpResStd

				// Causal 15 s (3-block) Hann ring + Benesty Double-Talk Detector (DTD)
				updateCausal15sRing(k, peerMedDc)
				val yHann15: Double
				val sSwayHann: Double
				val peerDc15: Double
				val leakBound: Double
				val rBase = k * RING_LEN
				if (ringBlocks[k] >= RING_BLOCKS) {
					var yh = 0.0
					var sh = 0.0
					for (i in 0 until RING_LEN) {
						val w = hann375[i]
						yh += w * ringWyRaw[rBase + i]
						sh += w * ringSwayAc[rBase + i]
					}
					yHann15 = yh
					sSwayHann = abs(sh)
					val pBase = k * RING_BLOCKS
					peerDc15 = (ringPeerDc[pBase] + ringPeerDc[pBase + 1] + ringPeerDc[pBase + 2]) / 3.0
					leakBound = max(0.35, sSwayHann + 0.12 * resStd / 6.0)
				} else {
					var yh = 0.0
					var sh = 0.0
					val bBase = k * BLK_SAMPLES
					for (i in 0 until BLK_SAMPLES) {
						val w = hann125[i]
						yh += w * binWyRaw[bBase + i]
						sh += w * sSwayBuf[i]
					}
					yHann15 = yh
					sSwayHann = abs(sh)
					peerDc15 = peerMedDc
					leakBound = max(0.35, 0.40 * sSwayHann + 0.15 * resStd / sqrt(12.0))
				}

				// Benesty DTD Rule 1: Solo steady DC overrides AC-only false swivel
				if (cmDcScore < 0.65 && abs(yHann15 - peerDc15) >= max(1.40, 2.0 * leakBound)) {
					isSwivel = false
					cmScore = cmDcScore
				}

				// Benesty DTD Rule 2: Solo steady drift releases AC sway brake
				var swayScore = ((r2Sway - R2_WARN_THRESH) / (R2_FULL_THRESH - R2_WARN_THRESH)).coerceIn(0.0, 1.0)
				val snrOverLeak = abs(yHann15) / max(leakBound, DTD_RATE_FLOOR_DPM)
				val dtdActive = !isSwivel && snrOverLeak >= DTD_SNR_FLOOR
				if (dtdActive) {
					val suppress = max(0.0, 1.0 - (snrOverLeak - DTD_SNR_FLOOR))
					swayScore *= suppress
				}

				// Reversal-safe STFT slow-turn veto (15 dpm max, decoupled from solo bias reversals)
				val deadStillSolo = !isSwivel &&
					cmDcScore < 0.35 &&
					wxzRms < 0.50 &&
					wySubRms < 0.45 &&
					accRms < 0.12 &&
					maxTilt < 1.5
				val stftVetoed = owner.isStftSlowTurnVetoedS2Locked(k, wyMean, deadStillSolo)
				val hardVetoed = slouchVetoed || stftVetoed || isSwivel

				// Skog et al. (2023) explicit stationarity validity probability p_stat in [0, 1]
				val pStat: Double = if (hardVetoed) {
					0.0
				} else {
					val conflict = max(cmScore, swayScore)
					val pSway = 1.0 - 0.85 * conflict * conflict
					val wxzEx = max(0.0, wxzRms - 0.45) / 0.75
					val tiltEx = max(0.0, maxTilt - 1.5) / 4.5
					val accEx = max(0.0, peakAcc - 0.28) / 0.42
					val kinPen = if (dtdActive) {
						0.25 * (wxzEx * wxzEx + tiltEx * tiltEx)
					} else {
						0.45 * wxzEx * wxzEx + 0.35 * tiltEx * tiltEx + 0.20 * accEx * accEx
					}
					val pKin = 1.0 / (1.0 + kinPen)
					(pSway * pKin).coerceIn(0.0, 1.0)
				}

				if (!hardVetoed && pStat >= P_STAT_MIN) {
					val wyMeanDps = wyMean / 60.0
					val subVarDps2 = max(0.0, blkSubWySq[k] / blkFresh[k] - wyMeanDps * wyMeanDps)
					val seRateDpm = sqrt(subVarDps2 / 25.0) * 60.0 * 1.5
					val varRateClean = SIGMA_RATE_FLOOR_DPM *
						SIGMA_RATE_FLOOR_DPM +
						seRateDpm *
						seRateDpm +
						(0.60 * wxzRms) *
						(0.60 * wxzRms)
					val varRateEff = (varRateClean / max(pStat, 0.15)).coerceIn(0.36, 144.0)
					val tBlkMin = blkValidDtS[k] / 60.0
					val rBlkDeg2 = (tBlkMin * tBlkMin) * varRateEff
					val gOff = k * 3
					ingestIntervalBlockLocked(
						k = k,
						hx = blkHb[gOff],
						hy = blkHb[gOff + 1],
						hz = blkHb[gOff + 2],
						gx = gbx,
						gy = gby,
						gz = gbz,
						zDeg = blkZDeg[k],
						rDeg2 = rBlkDeg2,
						sigmaRateDpm = sqrt(varRateEff),
						wyRmsDpm = wyRms,
						totalTimeS = totalTimeS,
						owner = owner,
					)
					keepPending = true
				}
			} else if (blkFilled[k]) {
				owner.resetSlouchS2Locked(k)
			}

			if (!keepPending) {
				pendValid[k] = false
			}
			syncToOwnerLocked(k, slotFreshNow[k] && hasValidGpcb[k], latestGPcb[k], owner)
		}

		if (!hasWaist) owner.mirrorHipToWaistTelemetryS2Locked()
	}

	private fun computeCommonModeSwivel(
		k: Int,
		hasWaist: Boolean,
		hmdOk: Boolean,
		hmdMeanDpm: Double,
		hmdStdDps: Double,
	) {
		val wyS = blkWyMean[k]
		val kBase = k * BLK_SAMPLES

		// Center target AC vector on valid bins
		var yMean = 0.0
		var yCnt = 0
		for (m in 0 until BLK_SAMPLES) {
			if (binValid[kBase + m]) {
				yMean += binWyBp[kBase + m]
				yCnt++
			}
		}
		if (yCnt > 0) yMean /= yCnt
		var ySq = 0.0
		for (m in 0 until BLK_SAMPLES) {
			val v = if (binValid[kBase + m]) binWyBp[kBase + m] - yMean else 0.0
			yAcBuf[m] = v
			ySq += v * v
		}
		val yAcStd = if (yCnt > 0) sqrt(ySq / yCnt) else 0.0

		// Accumulate synchronized eligible quiet body peers (p != k, p in 0..6)
		peerMeanAc.fill(0.0)
		var nPeersAc = 0
		var nPeersDc = 0
		for (p in 0 until BODY_SLOTS) {
			if (p == k) continue
			if (!hasWaist && p == IkDefaults.IMU_WAIST) continue
			if (!blkPeerElig[p]) continue
			peerDcScratch[nPeersDc++] = blkWyMean[p]
			val pBase = p * BLK_SAMPLES
			var pMean = 0.0
			var pCnt = 0
			for (m in 0 until BLK_SAMPLES) {
				if (binValid[pBase + m]) {
					pMean += binWyBp[pBase + m]
					pCnt++
				}
			}
			if (pCnt > 0) pMean /= pCnt
			for (m in 0 until BLK_SAMPLES) {
				if (binValid[pBase + m]) peerMeanAc[m] += binWyBp[pBase + m] - pMean
			}
			nPeersAc++
		}

		var cmAcScore = 0.0
		if (nPeersAc >= 2 && yAcStd >= CM_AC_STD_MIN_DPM) {
			val invN = 1.0 / nPeersAc
			var pSq = 0.0
			var dot = 0.0
			for (m in 0 until BLK_SAMPLES) {
				val pm = peerMeanAc[m] * invN
				peerMeanAc[m] = pm
				pSq += pm * pm
				dot += yAcBuf[m] * pm
			}
			val pStd = sqrt(pSq / BLK_SAMPLES)
			if (pStd >= CM_AC_STD_MIN_DPM && ySq > 1e-12 && pSq > 1e-12) {
				val rLoo = dot / sqrt(ySq * pSq)
				if (rLoo > CM_AC_CORR_MIN) {
					cmAcScore = ((rLoo - CM_AC_CORR_MIN) / (1.0 - CM_AC_CORR_MIN)).coerceIn(0.0, 1.0)
				}
			}
		}

		var cmDcScore = 0.0
		if (hmdOk && hmdStdDps < CM_HMD_STD_MAX_DPS && abs(hmdMeanDpm) >= CM_DC_MIN_DPM && wyS * hmdMeanDpm > 0.0) {
			val relH = abs(wyS - hmdMeanDpm) / max(abs(wyS), abs(hmdMeanDpm))
			if (relH <= CM_DC_REL_TOL) {
				cmDcScore = max(cmDcScore, 1.0 - 0.5 * (relH / CM_DC_REL_TOL))
			}
		}

		var peerMed = 0.0
		if (nPeersDc >= 2) {
			var nSame = 0
			for (i in 0 until nPeersDc) {
				val pv = peerDcScratch[i]
				if (pv * wyS > 0.0 && abs(pv) >= CM_DC_MIN_DPM) nSame++
			}
			peerMed = IkMath.medianInPlace(peerDcScratch, nPeersDc)
			val reqSame = max(2, (nPeersDc + 1) / 2)
			if (abs(peerMed) >= CM_DC_MIN_DPM && wyS * peerMed > 0.0) {
				val relP = abs(wyS - peerMed) / max(abs(wyS), abs(peerMed))
				if (relP <= CM_DC_REL_TOL && nSame >= reqSame) {
					cmDcScore = max(cmDcScore, 1.0 - 0.4 * (relP / CM_DC_REL_TOL))
				}
			}
			if (nSame >= max(3, ceil(0.65 * nPeersDc).toInt()) && abs(wyS) >= CM_DC_MIN_DPM) {
				cmDcScore = max(cmDcScore, 0.90)
			}
		} else if (nPeersDc == 1) {
			peerMed = peerDcScratch[0]
		}

		tmpCmScore = max(cmAcScore, cmDcScore)
		tmpCmDcScore = cmDcScore
		tmpIsSwivel = (cmDcScore >= 0.65) || (cmAcScore >= 0.70 && nPeersAc >= 3)
		tmpPeerMedDc = peerMed
	}

	private fun computeAdaptiveSwayR2Cv(k: Int, hasWaist: Boolean) {
		val kBase = k * BLK_SAMPLES
		var yVar = 0.0
		for (m in 0 until BLK_SAMPLES) yVar += yAcBuf[m] * yAcBuf[m]
		yVar /= BLK_SAMPLES
		if (yVar <= 1e-6) {
			sSwayBuf.fill(0.0)
			tmpR2Cv = 0.0
			tmpResStd = 0.0
			return
		}
		val yStd = sqrt(yVar)

		// Collect centered candidate AC predictors: self (wxBp, wzBp) + eligible quiet body peers (wyBp)
		var nCand = 0
		nCand = addCandidateIfCorrelated(nCand, binWxBp, kBase, kBase, yStd)
		nCand = addCandidateIfCorrelated(nCand, binWzBp, kBase, kBase, yStd)
		for (p in 0 until BODY_SLOTS) {
			if (p == k) continue
			if (!hasWaist && p == IkDefaults.IMU_WAIST) continue
			if (!blkPeerElig[p]) continue
			if (nCand >= 8) break
			nCand = addCandidateIfCorrelated(nCand, binWyBp, p * BLK_SAMPLES, kBase, yStd)
		}

		if (nCand == 0) {
			sSwayBuf.fill(0.0)
			tmpR2Cv = 0.0
			tmpResStd = yStd
			return
		}

		// Pick top MAX_REFS candidates by |corr|
		val pSel = min(nCand, MAX_REFS)
		for (s in 0 until pSel) {
			var bestIdx = -1
			var bestC = -1.0
			for (c in 0 until nCand) {
				var used = false
				for (u in 0 until s) if (selIdx[u] == c) used = true
				if (!used && candCorr[c] > bestC) {
					bestC = candCorr[c]
					bestIdx = c
				}
			}
			selIdx[s] = bestIdx
			System.arraycopy(candBuf, bestIdx * BLK_SAMPLES, selCols, s * BLK_SAMPLES, BLK_SAMPLES)
		}

		// Full-block ridge fit -> sSwayBuf (zero-DC)
		if (!fitRidgeRange(pSel, 0, BLK_SAMPLES, regW)) {
			sSwayBuf.fill(0.0)
			tmpR2Cv = 0.0
			tmpResStd = yStd
			return
		}
		var sMean = 0.0
		for (m in 0 until BLK_SAMPLES) {
			var v = 0.0
			for (j in 0 until pSel) v += selCols[j * BLK_SAMPLES + m] * regW[j]
			sSwayBuf[m] = v
			sMean += v
		}
		sMean /= BLK_SAMPLES
		var resSq = 0.0
		for (m in 0 until BLK_SAMPLES) {
			val sv = sSwayBuf[m] - sMean
			sSwayBuf[m] = sv
			val d = yAcBuf[m] - sv
			resSq += d * d
		}
		tmpResStd = sqrt(resSq / BLK_SAMPLES)

		// 2-fold half-block CV R^2 (guarding against overfitting spurious collinear noise)
		val half = BLK_SAMPLES / 2
		val okA = fitRidgeRange(pSel, 0, half, regWa)
		val okB = fitRidgeRange(pSel, half, BLK_SAMPLES, regWb)
		if (!okA || !okB) {
			tmpR2Cv = (1.0 - (resSq / BLK_SAMPLES) / yVar).coerceIn(0.0, 1.0)
			return
		}
		var pMean = 0.0
		for (m in 0 until half) {
			var v = 0.0
			for (j in 0 until pSel) v += selCols[j * BLK_SAMPLES + m] * regWb[j]
			predCv[m] = v
			pMean += v
		}
		for (m in half until BLK_SAMPLES) {
			var v = 0.0
			for (j in 0 until pSel) v += selCols[j * BLK_SAMPLES + m] * regWa[j]
			predCv[m] = v
			pMean += v
		}
		pMean /= BLK_SAMPLES
		var mseCv = 0.0
		for (m in 0 until BLK_SAMPLES) {
			val d = yAcBuf[m] - (predCv[m] - pMean)
			mseCv += d * d
		}
		mseCv /= BLK_SAMPLES
		tmpR2Cv = (1.0 - mseCv / yVar).coerceIn(0.0, 1.0)
	}

	private fun addCandidateIfCorrelated(
		nCand: Int,
		src: DoubleArray,
		srcBase: Int,
		validBase: Int,
		yStd: Double,
	): Int {
		var mean = 0.0
		var cnt = 0
		for (m in 0 until BLK_SAMPLES) {
			if (binValid[validBase + m] && binValid[srcBase + m]) {
				mean += src[srcBase + m]
				cnt++
			}
		}
		if (cnt < 40) return nCand
		mean /= cnt
		var sq = 0.0
		var dot = 0.0
		val dstBase = nCand * BLK_SAMPLES
		for (m in 0 until BLK_SAMPLES) {
			val v = if (binValid[validBase + m] && binValid[srcBase + m]) src[srcBase + m] - mean else 0.0
			candBuf[dstBase + m] = v
			sq += v * v
			dot += v * yAcBuf[m]
		}
		val std = sqrt(sq / BLK_SAMPLES)
		if (std < REF_MIN_STD_DPM) return nCand
		val corr = abs(dot / (BLK_SAMPLES * std * yStd))
		if (!corr.isFinite() || corr < REF_MIN_CORR) return nCand
		// Standardize column in-place for well-conditioned ridge regression
		val invStd = 1.0 / std
		for (m in 0 until BLK_SAMPLES) candBuf[dstBase + m] *= invStd
		candCorr[nCand] = corr
		return nCand + 1
	}

	private fun fitRidgeRange(pSel: Int, m0: Int, m1: Int, wOut: DoubleArray): Boolean {
		regA.fill(0.0, 0, pSel * pSel)
		regB.fill(0.0, 0, pSel)
		for (i in 0 until pSel) {
			val iBase = i * BLK_SAMPLES
			var bi = 0.0
			for (m in m0 until m1) bi += selCols[iBase + m] * yAcBuf[m]
			regB[i] = bi
			for (j in i until pSel) {
				val jBase = j * BLK_SAMPLES
				var aij = 0.0
				for (m in m0 until m1) aij += selCols[iBase + m] * selCols[jBase + m]
				regA[i * pSel + j] = aij
				regA[j * pSel + i] = aij
			}
		}
		var tr = 0.0
		for (i in 0 until pSel) tr += regA[i * pSel + i]
		val lam = max(1e-6, 0.05 * tr / pSel)
		for (i in 0 until pSel) regA[i * pSel + i] += lam
		return IkMath.solveSpdCholeskyInPlace(pSel, regA, regB, wOut, regL, regEps = 1e-12)
	}

	private fun updateCausal15sRing(k: Int, peerMedDc: Double) {
		if (syncBlockCounter - ringLastBlkId[k] != 1L) {
			ringBlocks[k] = 0
		}
		ringLastBlkId[k] = syncBlockCounter
		val rBase = k * RING_LEN
		val pBase = k * RING_BLOCKS
		val bBase = k * BLK_SAMPLES
		val cnt = ringBlocks[k]
		if (cnt < RING_BLOCKS) {
			val off = rBase + cnt * BLK_SAMPLES
			System.arraycopy(binWyRaw, bBase, ringWyRaw, off, BLK_SAMPLES)
			System.arraycopy(sSwayBuf, 0, ringSwayAc, off, BLK_SAMPLES)
			ringPeerDc[pBase + cnt] = peerMedDc
			ringBlocks[k] = cnt + 1
		} else {
			System.arraycopy(ringWyRaw, rBase + BLK_SAMPLES, ringWyRaw, rBase, RING_LEN - BLK_SAMPLES)
			System.arraycopy(binWyRaw, bBase, ringWyRaw, rBase + RING_LEN - BLK_SAMPLES, BLK_SAMPLES)
			System.arraycopy(ringSwayAc, rBase + BLK_SAMPLES, ringSwayAc, rBase, RING_LEN - BLK_SAMPLES)
			System.arraycopy(sSwayBuf, 0, ringSwayAc, rBase + RING_LEN - BLK_SAMPLES, BLK_SAMPLES)
			ringPeerDc[pBase] = ringPeerDc[pBase + 1]
			ringPeerDc[pBase + 1] = ringPeerDc[pBase + 2]
			ringPeerDc[pBase + 2] = peerMedDc
		}
	}

	private fun ingestIntervalBlockLocked(
		k: Int,
		hx: Double,
		hy: Double,
		hz: Double,
		gx: Double,
		gy: Double,
		gz: Double,
		zDeg: Double,
		rDeg2: Double,
		sigmaRateDpm: Double,
		wyRmsDpm: Double,
		totalTimeS: Double,
		owner: SeatedLyingDriftEstimator,
	): Boolean {
		val gOff = k * 3
		var uHx = hx
		var uHy = hy
		var uHz = hz
		var uZ = zDeg
		var uR = rDeg2
		val samePose = pendValid[k] &&
			(gx * pendG[gOff] + gy * pendG[gOff + 1] + gz * pendG[gOff + 2]) >= COS_6_DEG
		if (samePose) {
			uHx += pendHb[gOff]
			uHy += pendHb[gOff + 1]
			uHz += pendHb[gOff + 2]
			uZ += pendZDeg[k]
			uR += pendR[k]
			pendValid[k] = false
		} else {
			if (LEAK_5S * wyRmsDpm > sigmaRateDpm) {
				pendValid[k] = true
				pendZDeg[k] = zDeg
				pendR[k] = rDeg2
				pendHb[gOff] = hx
				pendHb[gOff + 1] = hy
				pendHb[gOff + 2] = hz
				pendG[gOff] = gx
				pendG[gOff + 1] = gy
				pendG[gOff + 2] = gz
				return false
			}
			pendValid[k] = false
		}
		return update4x4JosephLocked(k, uHx, uHy, uHz, uZ, uR, totalTimeS, owner)
	}

	/**
	 * Exact 4x4 Joseph-form Kalman interval displacement update:
	 * `z_blk = [0, h_x, h_y, h_z] * [Delta_theta, b_x, b_y, b_z]^T + v_blk`, `Var(v_blk) = rDeg2`.
	 */
	private fun update4x4JosephLocked(
		k: Int,
		hx: Double,
		hy: Double,
		hz: Double,
		zDeg: Double,
		rDeg2: Double,
		totalTimeS: Double,
		owner: SeatedLyingDriftEstimator,
	): Boolean {
		val hNorm = sqrt(hx * hx + hy * hy + hz * hz)
		if (!hNorm.isFinite() || hNorm <= 1e-6 || !zDeg.isFinite() || !rDeg2.isFinite() || rDeg2 <= 1e-10) return false
		val gx = hx / hNorm
		val gy = hy / hNorm
		val gz = hz / hNorm
		val x = x4[k]
		val p = p4[k]

		val zPred = hx * x[1] + hy * x[2] + hz * x[3]
		val innov = zDeg - zPred
		val ph1 = p[5] * hx + p[6] * hy + p[7] * hz
		val ph2 = p[9] * hx + p[10] * hy + p[11] * hz
		val ph3 = p[13] * hx + p[14] * hy + p[15] * hz
		val sPrior = max(1e-8, hx * ph1 + hy * ph2 + hz * ph3 + rDeg2)

		// 3D Winsorized Page-CUSUM changepoint detector (catches VQF rest-lock +5->0 and reversals)
		val zNorm = (innov / sqrt(sPrior)).coerceIn(-6.0, 6.0)
		val cv = cusumVec[k]
		val vx = cv[0] + zNorm * gx
		val vy = cv[1] + zNorm * gy
		val vz = cv[2] + zNorm * gz
		val vn = sqrt(vx * vx + vy * vy + vz * vz)
		var fired = false
		if (vn <= CUSUM_ALLOW) {
			cv[0] = 0.0
			cv[1] = 0.0
			cv[2] = 0.0
		} else {
			val rem = vn - CUSUM_ALLOW
			if (rem >= CUSUM_THRESH) {
				fired = true
				cusumEpoch[k]++
				cv[0] = 0.0
				cv[1] = 0.0
				cv[2] = 0.0
				// Inflate P_bb strictly along shocked axis g g^T (+ modest floor), preserving orthogonal memory
				p[5] += CUSUM_JUMP_VAR_DPM2 * gx * gx + 0.25
				p[6] += CUSUM_JUMP_VAR_DPM2 * gx * gy
				p[7] += CUSUM_JUMP_VAR_DPM2 * gx * gz
				p[9] = p[6]
				p[10] += CUSUM_JUMP_VAR_DPM2 * gy * gy + 0.25
				p[11] += CUSUM_JUMP_VAR_DPM2 * gy * gz
				p[13] = p[7]
				p[14] = p[11]
				p[15] += CUSUM_JUMP_VAR_DPM2 * gz * gz + 0.25
				// Decouple Delta_theta cross-covariance across shock so a VQF lock does not unwind prior earned drift
				p[1] = 0.0
				p[2] = 0.0
				p[3] = 0.0
				p[4] = 0.0
				p[8] = 0.0
				p[12] = 0.0
				capDiagPreservingPsd4x4(p)
				owner.clearStftRingS2Locked(k)
			} else {
				val sc = rem / vn
				cv[0] = vx * sc
				cv[1] = vy * sc
				cv[2] = vz * sc
			}
		}

		// Robust Huber measurement weight (full weight on CUSUM shock)
		val innovRateDpm = innov / hNorm
		val hub = if (fired) {
			1.0
		} else if (abs(innovRateDpm) > HUBER_DELTA_RATE_DPM) {
			HUBER_DELTA_RATE_DPM / abs(innovRateDpm)
		} else {
			1.0
		}
		val rEff = rDeg2 / max(hub, 1e-4)

		// Compute P * H^T where H = [0, hx, hy, hz]
		for (r in 0 until 4) {
			val rOff = r * 4
			ph4[r] = p[rOff + 1] * hx + p[rOff + 2] * hy + p[rOff + 3] * hz
		}
		val sEff = max(1e-8, hx * ph4[1] + hy * ph4[2] + hz * ph4[3] + rEff)
		val invS = 1.0 / sEff
		for (r in 0 until 4) k4[r] = ph4[r] * invS
		if (!holdActive[k]) k4[0] = 0.0

		// State update (both Delta_theta via P_{0,b} and b_pcb)
		for (r in 0 until 4) x[r] += k4[r] * innov
		val bNorm = sqrt(x[1] * x[1] + x[2] * x[2] + x[3] * x[3])
		if (bNorm > 18.0) {
			val sc = 18.0 / bNorm
			x[1] *= sc
			x[2] *= sc
			x[3] *= sc
		}

		// Exact 4x4 Joseph form: M = I_4 - K H, P_new = M P M^T + rEff * K K^T
		for (r in 0 until 4) {
			val rOff = r * 4
			val kr = k4[r]
			tmpM4[rOff] = if (r == 0) 1.0 else 0.0
			tmpM4[rOff + 1] = (if (r == 1) 1.0 else 0.0) - kr * hx
			tmpM4[rOff + 2] = (if (r == 2) 1.0 else 0.0) - kr * hy
			tmpM4[rOff + 3] = (if (r == 3) 1.0 else 0.0) - kr * hz
		}
		for (r in 0 until 4) {
			val rOff = r * 4
			for (c in 0 until 4) {
				var s = 0.0
				for (m in 0 until 4) s += tmpM4[rOff + m] * p[m * 4 + c]
				tmpP4[rOff + c] = s
			}
		}
		for (r in 0 until 4) {
			val rOff = r * 4
			for (c in r until 4) {
				val cOff = c * 4
				var s = rEff * k4[r] * k4[c]
				for (m in 0 until 4) s += tmpP4[rOff + m] * tmpM4[cOff + m]
				val clean = ftz(s)
				p[rOff + c] = clean
				p[cOff + r] = clean
			}
		}
		if (!holdActive[k]) {
			p[0] = 0.0
			p[1] = 0.0
			p[2] = 0.0
			p[3] = 0.0
			p[4] = 0.0
			p[8] = 0.0
			p[12] = 0.0
		}
		capDiagPreservingPsd4x4(p)

		// Record tilt reference, reset incremental tilt inflation, & insert ONCE into directional memory
		tiltRefG[k][0] = gx
		tiltRefG[k][1] = gy
		tiltRefG[k][2] = gz
		hasTiltRefG[k] = true
		tiltInflatedQ[k] = 0.0
		val rateVarDpm2 = max(0.25, rDeg2 / (hNorm * hNorm))
		insertDeduplicatedMemoryLocked(k, gx, gy, gz, rateVarDpm2, totalTimeS)
		admittedCount[k]++
		lastAdmittedTimeS[k] = totalTimeS
		owner.onStage2BlockAdmittedLocked(k, totalTimeS)
		return true
	}

	/** Single deduplicated directional memory buffer with D-optimal minimum-leverage eviction. */
	private fun insertDeduplicatedMemoryLocked(
		k: Int,
		gx: Double,
		gy: Double,
		gz: Double,
		rateVarDpm2: Double,
		totalTimeS: Double,
	) {
		val base = k * MEM_CAP
		val ep = cusumEpoch[k]
		var dst = -1
		for (i in 0 until MEM_CAP) {
			val idx = base + i
			if (!memValid[idx] || memEpoch[idx] != ep || (totalTimeS - memTimeS[idx]) > MEM_MAX_AGE_S) {
				dst = idx
				break
			}
		}
		if (dst < 0) {
			dst = selectDOptimalEvictIndex(k, totalTimeS)
		}
		memGx[dst] = gx
		memGy[dst] = gy
		memGz[dst] = gz
		memRateVar[dst] = rateVarDpm2
		memTimeS[dst] = totalTimeS
		memEpoch[dst] = ep
		memSeq[dst] = nextMemSeq++
		memValid[dst] = true
	}

	private fun selectDOptimalEvictIndex(k: Int, totalTimeS: Double): Int {
		val base = k * MEM_CAP
		var oldestIdx = base
		var oldestSeq = Long.MAX_VALUE
		dOptJ.fill(0.0)
		val invPrior = 1.0 / PRIOR_VAR_PCB_DPM2
		dOptJ[0] = invPrior
		dOptJ[4] = invPrior
		dOptJ[8] = invPrior
		for (i in 0 until MEM_CAP) {
			val idx = base + i
			val w = 1.0 / max(memRateVar[idx], 0.25)
			val gx = memGx[idx]
			val gy = memGy[idx]
			val gz = memGz[idx]
			dOptJ[0] += w * gx * gx
			dOptJ[1] += w * gx * gy
			dOptJ[2] += w * gx * gz
			dOptJ[4] += w * gy * gy
			dOptJ[5] += w * gy * gz
			dOptJ[8] += w * gz * gz
			if (memSeq[idx] < oldestSeq) {
				oldestSeq = memSeq[idx]
				oldestIdx = idx
			}
		}
		dOptJ[3] = dOptJ[1]
		dOptJ[6] = dOptJ[2]
		dOptJ[7] = dOptJ[5]
		if (!invertSym3x3(dOptJ, dOptInv)) return oldestIdx

		var bestEvict = oldestIdx
		var minLev = Double.POSITIVE_INFINITY
		for (i in 0 until MEM_CAP) {
			val idx = base + i
			// Protect the newest MEM_RECENT_PROTECT entries by counting how many are strictly newer
			var newerCount = 0
			val mySeq = memSeq[idx]
			for (j in 0 until MEM_CAP) {
				if (memSeq[base + j] > mySeq) newerCount++
			}
			if (newerCount < MEM_RECENT_PROTECT) continue
			val gx = memGx[idx]
			val gy = memGy[idx]
			val gz = memGz[idx]
			val quad = gx *
				(dOptInv[0] * gx + dOptInv[1] * gy + dOptInv[2] * gz) +
				gy *
				(dOptInv[3] * gx + dOptInv[4] * gy + dOptInv[5] * gz) +
				gz *
				(dOptInv[6] * gx + dOptInv[7] * gy + dOptInv[8] * gz)
			val ageBoost = 1.0 / (1.0 + max(0.0, totalTimeS - memTimeS[idx]) / 300.0)
			val lev = (quad / max(memRateVar[idx], 0.25)) * ageBoost
			if (lev < minLev) {
				minLev = lev
				bestEvict = idx
			}
		}
		return bestEvict
	}

	/** Correlation-preserving `D P D` diagonal cap (strictly PSD-preserving, zero naive clamp). */
	private fun capDiagPreservingPsd4x4(p: DoubleArray) {
		for (i in 0 until 4) {
			val dIdx = i * 4 + i
			val maxV = if (i == 0) MAX_VAR_THETA_DEG2 else PRIOR_VAR_PCB_DPM2
			val v = p[dIdx]
			if (!v.isFinite() || v < 0.0) {
				for (j in 0 until 4) {
					p[i * 4 + j] = 0.0
					p[j * 4 + i] = 0.0
				}
				p[dIdx] = if (i == 0) 0.0 else PRIOR_VAR_PCB_DPM2
			} else if (v > maxV) {
				val s = sqrt(maxV / v)
				for (j in 0 until 4) {
					if (j == i) continue
					val nv = ftz(p[i * 4 + j] * s)
					p[i * 4 + j] = nv
					p[j * 4 + i] = nv
				}
				p[dIdx] = maxV
			}
		}
	}

	private fun maybeInflateOrthogonalOnTilt(k: Int, gx: Double, gy: Double, gz: Double) {
		if (!hasTiltRefG[k]) return
		val og = tiltRefG[k]
		val cx = gy * og[2] - gz * og[1]
		val cy = gz * og[0] - gx * og[2]
		val cz = gx * og[1] - gy * og[0]
		val tiltDeg = atan2(sqrt(cx * cx + cy * cy + cz * cz), gx * og[0] + gy * og[1] + gz * og[2]) * RAD_TO_DEG
		if (tiltDeg <= 35.0) return
		val targetQ = 0.75 * PostureAndStandingState.smoothstep((tiltDeg - 35.0) / 40.0)
		val deltaQ = targetQ - tiltInflatedQ[k]
		if (deltaQ <= 0.0) return
		val p = p4[k]
		for (r in 0..2) {
			for (c in r..2) {
				val perp = (if (r == c) 1.0 else 0.0) - og[r] * og[c]
				val nv = p[(r + 1) * 4 + (c + 1)] + deltaQ * perp
				p[(r + 1) * 4 + (c + 1)] = nv
				p[(c + 1) * 4 + (r + 1)] = nv
			}
		}
		tiltInflatedQ[k] = targetQ
		capDiagPreservingPsd4x4(p)
	}

	/**
	 * Propagates the 4x4 state `[Delta_theta, b_x, b_y, b_z]` and covariance `P` by `dtS` seconds
	 * using exact Dianetti & Crassidis integrated process noise `Q_d`.
	 * When `inHold == false`, keeps `Delta_theta = 0, P_{0,*} = 0` while propagating `P_bb`.
	 */
	fun propagateTickLocked(
		k: Int,
		dtS: Double,
		inHold: Boolean,
		gSlot: DoubleArray,
		totalTimeS: Double,
		isArm: Boolean,
		highMotionSinceBlk5S: Double,
	) {
		if (!dtS.isFinite() || dtS <= 0.0) return
		val gx = gSlot[0]
		val gy = gSlot[1]
		val gz = gSlot[2]
		if (!gx.isFinite() || !gy.isFinite() || !gz.isFinite()) return

		val tMin = dtS / 60.0
		val qPar = Q_PAR_DPM2_PER_MIN
		val qPerp = Q_PERP_DPM2_PER_MIN
		val qDiff = qPar - qPerp
		val p = p4[k]
		val x = x4[k]

		maybeInflateOrthogonalOnTilt(k, gx, gy, gz)

		if (!inHold) {
			if (holdActive[k]) resetHoldEpisode(k)
			// Propagate 3x3 P_bb += Q_b * T
			p[5] = ftz(p[5] + (qPerp + qDiff * gx * gx) * tMin)
			val np12 = ftz(p[6] + (qDiff * gx * gy) * tMin)
			val np13 = ftz(p[7] + (qDiff * gx * gz) * tMin)
			p[6] = np12
			p[7] = np13
			p[9] = np12
			p[10] = ftz(p[10] + (qPerp + qDiff * gy * gy) * tMin)
			val np23 = ftz(p[11] + (qDiff * gy * gz) * tMin)
			p[11] = np23
			p[13] = np13
			p[14] = np23
			p[15] = ftz(p[15] + (qPerp + qDiff * gz * gz) * tMin)
			capDiagPreservingPsd4x4(p)
			return
		}

		if (!holdActive[k]) {
			// Entering HOLD: Delta_theta starts at 0.0 with P_{0,*} = 0.0 (separated from inherited entry error e_0)
			resetHoldEpisode(k)
			holdActive[k] = true
		}

		// Explicit freshness decay on open-loop coasting (no new corroborated blocks -> stop purchasing confidence)
		val coastAgeS = totalTimeS - lastAdmittedTimeS[k]
		val freshScale: Double = when {
			admittedCount[k] <= 0L -> 0.0
			isArm && highMotionSinceBlk5S > ARM_HIGH_MOTION_LIMIT_S -> 0.0
			coastAgeS !in 0.0..COAST_FRESH_HARD_S -> 0.0
			coastAgeS <= COAST_FRESH_FULL_S -> 1.0
			else -> exp(-(coastAgeS - COAST_FRESH_FULL_S) / COAST_FRESH_TAU_S)
		}
		val a = tMin * freshScale

		// State propagation: Delta_theta += a * (g^T b)
		val rateNow = (gx * x[1] + gy * x[2] + gz * x[3]).coerceIn(-15.0, 15.0)
		x[0] = (x[0] + a * rateNow).coerceIn(-90.0, 90.0)

		// Exact F P F^T + Q_d (Dianetti & Crassidis eq 3-7)
		val u0 = p[5] * gx + p[6] * gy + p[7] * gz
		val u1 = p[9] * gx + p[10] * gy + p[11] * gz
		val u2 = p[13] * gx + p[14] * gy + p[15] * gz
		val gPb = gx * u0 + gy * u1 + gz * u2
		val p0g = p[1] * gx + p[2] * gy + p[3] * gz

		val q00 = Q_THETA_DEG2_PER_MIN * tMin + qPar * (tMin * tMin * tMin) / 3.0
		val q0bScale = qPar * (a * tMin) * 0.5

		p[0] = ftz(p[0] + 2.0 * a * p0g + a * a * gPb + q00)
		val np01 = ftz(p[1] + a * u0 + q0bScale * gx)
		val np02 = ftz(p[2] + a * u1 + q0bScale * gy)
		val np03 = ftz(p[3] + a * u2 + q0bScale * gz)
		p[1] = np01
		p[2] = np02
		p[3] = np03
		p[4] = np01
		p[8] = np02
		p[12] = np03

		p[5] = ftz(p[5] + (qPerp + qDiff * gx * gx) * tMin)
		val np12 = ftz(p[6] + (qDiff * gx * gy) * tMin)
		val np13 = ftz(p[7] + (qDiff * gx * gz) * tMin)
		p[6] = np12
		p[7] = np13
		p[9] = np12
		p[10] = ftz(p[10] + (qPerp + qDiff * gy * gy) * tMin)
		val np23 = ftz(p[11] + (qDiff * gy * gz) * tMin)
		p[11] = np23
		p[13] = np13
		p[14] = np23
		p[15] = ftz(p[15] + (qPerp + qDiff * gz * gz) * tMin)
		capDiagPreservingPsd4x4(p)
	}

	private fun hasPostureSupportLocked(
		k: Int,
		gSlot: DoubleArray,
		totalTimeS: Double,
		isArm: Boolean,
		highMotionSinceBlk5S: Double,
	): Boolean {
		if (isArm && (admittedCount[k] < MIN_BLK5_ARM || highMotionSinceBlk5S > ARM_HIGH_MOTION_LIMIT_S)) return false
		val gx = gSlot[0]
		val gy = gSlot[1]
		val gz = gSlot[2]
		val base = k * MEM_CAP
		val ep = cusumEpoch[k]
		var sameCnt = 0
		for (i in 0 until MEM_CAP) {
			val idx = base + i
			if (!memValid[idx] || memEpoch[idx] != ep) continue
			val age = totalTimeS - memTimeS[idx]
			if (age !in 0.0..MEM_MAX_AGE_S) continue
			val dot = gx * memGx[idx] + gy * memGy[idx] + gz * memGz[idx]
			if (dot >= COS_30_DEG) sameCnt++
		}
		if (sameCnt <= 0) return false
		val p = p4[k]
		val varProj = gx *
			(p[5] * gx + p[6] * gy + p[7] * gz) +
			gy *
			(p[9] * gx + p[10] * gy + p[11] * gz) +
			gz *
			(p[13] * gx + p[14] * gy + p[15] * gz)
		val obsProj = (1.0 - varProj / PRIOR_VAR_PCB_DPM2).coerceIn(0.0, 1.0)
		return if (isArm) {
			sameCnt >= 4 && obsProj >= 0.35
		} else {
			sameCnt >= 2 || obsProj >= 0.35
		}
	}

	/**
	 * Evaluates the proposed HOLD compensation step (`deg`) for slot `k` using the
	 * Uncertainty-Interval Clamp (`c_target = clamp(c_cur, mu_corr - k*sigma, mu_corr + k*sigma)`),
	 * bounded to `+-35 deg` and slewed at `<= 0.15 deg/s`.
	 */
	fun computeHoldStepLocked(
		k: Int,
		dtS: Double,
		gSlot: DoubleArray,
		totalTimeS: Double,
		cCurrentDeg: Double,
		isArm: Boolean,
		highMotionSinceBlk5S: Double,
	): Double {
		if (!holdActive[k] || !dtS.isFinite() || dtS <= 0.0 || !cCurrentDeg.isFinite()) return 0.0
		if (!hasPostureSupportLocked(k, gSlot, totalTimeS, isArm, highMotionSinceBlk5S)) return 0.0

		val muCorr = -x4[k][0]
		val sigma = sqrt(max(0.0, p4[k][0]))
		val band = K_SIGMA * sigma
		if (!muCorr.isFinite() || !band.isFinite()) return 0.0

		val lo = muCorr - band
		val hi = muCorr + band
		val cTarget = cCurrentDeg.coerceIn(lo, hi).coerceIn(-MAX_OFFSET_DEG, MAX_OFFSET_DEG)
		val maxStep = MAX_SLEW_DEG_PER_S * dtS
		return (cTarget - cCurrentDeg).coerceIn(-maxStep, maxStep)
	}

	fun evalCurrentRateDpmLocked(k: Int, gSlot: DoubleArray): Double {
		val x = x4[k]
		val r = gSlot[0] * x[1] + gSlot[1] * x[2] + gSlot[2] * x[3]
		return if (r.isFinite()) r.coerceIn(-15.0, 15.0) else 0.0
	}

	private fun syncToOwnerLocked(
		k: Int,
		validNow: Boolean,
		gSlot: DoubleArray,
		owner: SeatedLyingDriftEstimator,
	) {
		val x = x4[k]
		val p = p4[k]
		p3Copy[0] = p[5]
		p3Copy[1] = p[6]
		p3Copy[2] = p[7]
		p3Copy[3] = p[9]
		p3Copy[4] = p[10]
		p3Copy[5] = p[11]
		p3Copy[6] = p[13]
		p3Copy[7] = p[14]
		p3Copy[8] = p[15]
		var learned = 0
		if (IkMath.cyclicJacobiSymmetric(3, p3Copy, 0, eigVals3, eigWork3, ascending = true, maxSweeps = 15)) {
			for (i in 0..2) {
				if (1.0 - eigVals3[i] / PRIOR_VAR_PCB_DPM2 >= 0.40) learned++
			}
		}
		val estRate = if (validNow) evalCurrentRateDpmLocked(k, gSlot) else 0.0
		owner.syncStage2StateToTelemetryLocked(k, x[1], x[2], x[3], learned, estRate)
	}

	fun debugBlkFresh(slot: Int): Int = if (slot in 0 until NUM_IMUS) blkFresh[slot] else 0

	fun debugBlkGCount(slot: Int): Int = if (slot in 0 until NUM_IMUS) blkGCount[slot] else 0

	fun debugSyncBinIdx(): Int = syncBinIdx
}

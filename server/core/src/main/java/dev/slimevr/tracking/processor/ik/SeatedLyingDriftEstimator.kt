package dev.slimevr.tracking.processor.ik

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Coupled Seated, Lying & HOLD 3D PCB Yaw-Drift Pre-Compensation.
 *
 * Clean-room `alpha/v2` implementation backed by `Stage2QuietObserver` (`4x4` `[Delta_theta, b_x, b_y, b_z]`):
 * - Row-1-only PCB gravity projection (`computeGpcbFromQuat`) and quaternion-delta `omega`
 *   (`IkMath.quatDeltaOmegaDps`) with zero `quatToMat3` calls on the hot loop.
 * - Strictly synchronized `5 s` (`125` samples @ `25 Hz`) breath-cycle blocks (`blk5`),
 *   upstream peer + HMD swivel screening, `15 s` Hann Benesty double-talk detection,
 *   `2048`-pt packed real-pair STFT slow-turn veto (`DspFilters.radix2FftInPlace`),
 *   `20 s` quiet-gated slouch rejection, optical 6-DoF isolation, and a one-way torso limit (`boundedTorsoDelta`).
 *
 * Strictly `0 B/tick` heap allocations and Android API 26 compatible.
 */
class SeatedLyingDriftEstimator @JvmOverloads constructor(
	@Suppress("UNUSED_PARAMETER")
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
		private const val RAD_TO_DEG = 180.0 / PI

		const val SAMPLE_HZ = 25.0
		const val SAMPLE_DT_S = 0.04
		const val MAX_STEP_DT_S = 0.25

		const val BLK_SAMPLES = 125
		const val BLK_MIN_FILL_BINS = 107
		const val BLK_MAX_GAP_BINS = 12
		const val BLK_SUB_BINS = 5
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

		const val FENCE_R_HIP_Y_MIN = 0.35
		const val FENCE_R_CHEST_Y_MIN = 0.50
		const val FENCE_DEADBAND_DEG = 25.0

		private const val STFT_WY_ABS_MIN_DPM = 2.0
		private const val STFT_CONST_BIAS_HALF_DIFF_MAX_DPM = 3.5
		private const val ARM_HIGH_MOTION_OMEGA_DPS_SQ = 100.0
		private const val ARM_HIGH_MOTION_ACC_MPS2 = 0.35
		private const val ACTIVE_ARM_HIGH_MOTION_CAP_S = 40.0

		internal fun isProbeSeatedDisabled(): Boolean = System.getProperty("probe.seated")?.trim()?.equals("false", ignoreCase = true) == true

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

	private val probeSeatedDisabled: Boolean = isProbeSeatedDisabled()

	@Volatile
	var enabled: Boolean = !probeSeatedDisabled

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

	private var suppressArmApplyMaskBits: Int = 0

	fun getOpticalSlotMask(): Int = opticalSlotMaskBits

	fun setOpticalSlotMask(mask: Int) {
		opticalSlotMaskBits = mask and ((1 shl NUM_IMUS) - 1)
	}

	private fun isOpticalSlot(slot: Int, mask: Int): Boolean = ((mask ushr slot) and 1) != 0

	private val stateLock = Any()

	internal val stage2: Stage2QuietObserver = Stage2QuietObserver()

	// Per-slot mirrored 3D PCB bias state & cumulative telemetry
	private val xCur = Array(NUM_IMUS) { DoubleArray(4) }
	private val estDriftDpm = DoubleArray(NUM_IMUS)
	private val appliedSeatedDeg = DoubleArray(NUM_IMUS)
	private val thetaPredDeg = DoubleArray(NUM_IMUS)
	private val learnedAxisCount = IntArray(NUM_IMUS)
	private val blk5AdmittedCount = LongArray(NUM_IMUS)
	private val lastAdmittedBlk5TimeS = DoubleArray(NUM_IMUS) { Double.NEGATIVE_INFINITY }
	private val highMotionSinceBlk5S = DoubleArray(NUM_IMUS)
	private val stftVetoCount = LongArray(NUM_IMUS)
	private val svfAnchorCount = LongArray(NUM_IMUS)

	// 25 Hz bin integration state
	private var totalTimeS = 0.0
	private var binAccumDtS = 0.0
	private var seatedActiveState = false
	private val integratedOmega = DoubleArray(NUM_IMUS * 3)
	private val binAccSq = DoubleArray(NUM_IMUS)
	private var hasTimeOrigin = false
	private var phase = 0
	private val slotFreshThisTick = BooleanArray(NUM_IMUS)

	// Per-slot PCB gravity, previous 25 Hz quaternion (w, x, y, z), and interval kinematics
	private val prevSlotActive = BooleanArray(NUM_IMUS)
	private val hasValidGpcb = BooleanArray(NUM_IMUS)
	private val latestGPcb = Array(NUM_IMUS) { DoubleArray(3) }
	private val hasPrevBinQ = BooleanArray(NUM_IMUS)
	private val prevBinQ = Array(NUM_IMUS) { DoubleArray(4) }
	private val binOmegaSupportS = DoubleArray(NUM_IMUS)
	private val binAccSupportS = DoubleArray(NUM_IMUS)
	private val intervalOmega = DoubleArray(NUM_IMUS * 3)
	private val intervalOmegaSupported = BooleanArray(NUM_IMUS)
	private val intervalAccSupported = BooleanArray(NUM_IMUS)
	private val previousAcc = DoubleArray(NUM_IMUS)
	private val intervalAcc = DoubleArray(NUM_IMUS)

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
	var latestTelemetry: SeatedDriftTelemetry = telemetrySlots[1][if (enabled) 1 else 0]
		private set

	init {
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

	private fun isSlotActive(slot: Int, hasWaist: Boolean, hasLeftArm: Boolean, hasRightArm: Boolean): Boolean = when (slot) {
		IkDefaults.IMU_WAIST -> hasWaist
		IkDefaults.IMU_L_UA -> hasLeftArm
		IkDefaults.IMU_R_UA -> hasRightArm
		else -> true
	}

	private fun resetPartialBlockLocked() {
		binAccumDtS = 0.0
		hasTimeOrigin = false
		phase = 0
		for (k in 0 until NUM_IMUS) {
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
		stage2.clearTransients()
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
		stage2.ingestSyncBinSlot(k, accFull, wx, wy, wz, acc2, latestGPcb[k], pushGravity && hasValidGpcb[k])
		if (accFull) {
			val wyDpm = wy * 60.0
			stftConsecInvalid[k] = 0
			stftLastValidWyDpm[k] = wyDpm
			hasStftLastValidWy[k] = true
			pushSampleToStftLocked(k, wyDpm)
		} else {
			stftConsecInvalid[k]++
			if (stftCount[k] > 0) {
				if (stftConsecInvalid[k] <= BLK_MAX_GAP_BINS) {
					pushSampleToStftLocked(k, if (hasStftLastValidWy[k]) stftLastValidWyDpm[k] else 0.0)
				} else {
					clearStftRingS2Locked(k)
				}
			}
		}
		clearBin(k)
	}

	// Spend every fraction of a measured interval once. Finish each synchronized 40 ms
	// bin across all active trackers and HMD before advancing to the next.
	private fun integrateBins(dt: Double, hasWaist: Boolean): Boolean {
		var remaining = dt
		var completed = false
		while (remaining > 0.0) {
			val part = min(remaining, SAMPLE_DT_S - binAccumDtS)
			stage2.addHmdPart(part)
			for (k in 0 until NUM_IMUS) {
				if (intervalOmegaSupported[k]) addInterval(k, part)
			}
			binAccumDtS += part
			remaining -= part
			if (binAccumDtS < SAMPLE_DT_S - 1e-9) break
			binAccumDtS = 0.0
			phase = (phase + 1) % BLK_SAMPLES
			val lastBoundary = remaining < SAMPLE_DT_S - 1e-9
			stage2.finishHmdSyncBin()
			for (k in 0 until NUM_IMUS) {
				if (!prevSlotActive[k]) continue
				finishBin(k, pushGravity = lastBoundary)
			}
			if (stage2.advanceSyncBinAndMaybeClose(
					totalTimeS,
					hasWaist,
					prevSlotActive,
					slotFreshThisTick,
					hasValidGpcb,
					latestGPcb,
					this,
				)
			) {
				completed = true
			}
		}
		return completed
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
		@Suppress("UNUSED_PARAMETER")
		adjYawDeg: DoubleArray,
		@Suppress("UNUSED_PARAMETER")
		adjUpY: DoubleArray,
		@Suppress("UNUSED_PARAMETER")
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
		val effEnabled = enabled && !probeSeatedDisabled
		if (!effEnabled || pausedForTracking || pausedForCalibration || !dtS.isFinite() || dtS <= 0.0) {
			synchronized(stateLock) {
				val desiredActive = effEnabled && !pausedForTracking && !pausedForCalibration && seatedActiveState
				if (!effEnabled) suppressArmApplyMaskBits = 0
				if (latestTelemetry.enabled != effEnabled || latestTelemetry.seatedPostureActive != desiredActive) {
					if (!effEnabled) {
						seatedActiveState = false
						clearAllTransientSignalsLocked()
					}
					publishTelemetryLocked()
				}
			}
			return
		}

		synchronized(stateLock) {
			suppressArmApplyMaskBits = suppressArmApplyMask and 0x3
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
						stage2.resetSlot(k)
						hasPrevBinQ[k] = false
						clearBin(k)
						highMotionSinceBlk5S[k] = 0.0
						clearStftRingS2Locked(k)
						resetSlotSlouchLocked(k)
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
					estDriftDpm[k] = if (slotFreshThisTick[k] && hasValidGpcb[k]) {
						stage2.evalCurrentRateDpmLocked(k, latestGPcb[k])
					} else {
						0.0
					}
				}
				if (!hasWaist) {
					slotFreshThisTick[IkDefaults.IMU_WAIST] = slotFreshThisTick[IkDefaults.IMU_HIP]
					estDriftDpm[IkDefaults.IMU_WAIST] = estDriftDpm[IkDefaults.IMU_HIP]
				}
				clearAllTransientSignalsLocked()
				if (prevSeated != seatedPosture || latestTelemetry.enabled != effEnabled) {
					publishTelemetryLocked()
				}
				return
			}

			for (k in 0 until NUM_IMUS) {
				if (!prevSlotActive[k]) continue
				val freshK = slotFreshThisTick[k]
				estDriftDpm[k] = if (freshK && hasValidGpcb[k]) {
					stage2.evalCurrentRateDpmLocked(k, latestGPcb[k])
				} else {
					0.0
				}
			}

			if (!hasWaist) {
				slotFreshThisTick[IkDefaults.IMU_WAIST] = slotFreshThisTick[IkDefaults.IMU_HIP]
				estDriftDpm[IkDefaults.IMU_WAIST] = estDriftDpm[IkDefaults.IMU_HIP]
			}

			val anyBlk5Completed = integrateBins(dt, hasWaist)
			if (anyBlk5Completed || prevSeated != seatedPosture || latestTelemetry.enabled != effEnabled) {
				publishTelemetryLocked()
			}
		}
	}

	/**
	 * Retained API compatibility hook. The 4x4 quiet observer learns strictly from
	 * synchronized quiet blocks and decouples active SVF4 heading anchors.
	 */
	@JvmOverloads
	fun feedSvfAnchors(
		@Suppress("UNUSED_PARAMETER") svfCorObsDeg: DoubleArray,
		@Suppress("UNUSED_PARAMETER") svfMaskObs: BooleanArray,
		@Suppress("UNUSED_PARAMETER") svfNodeInfo: DoubleArray,
		@Suppress("UNUSED_PARAMETER") svfChInfo: Double,
		@Suppress("UNUSED_PARAMETER") minEdgeInfo: Double,
		@Suppress("UNUSED_PARAMETER") dropWaist: Boolean,
		@Suppress("UNUSED_PARAMETER") dropLeftArm: Boolean,
		@Suppress("UNUSED_PARAMETER") dropRightArm: Boolean,
		@Suppress("UNUSED_PARAMETER") opticalSlotMask: Int = opticalSlotMaskBits,
	) {
		// Intentional no-op: quiet 4x4 bias learning is decoupled from active SVF4 anchors.
	}

	/** Yaw reset: resets HOLD episode and preserves learned 3D PCB bias with a modest PSD variance floor. */
	fun onYawReset() {
		synchronized(stateLock) {
			stage2.onYawOrMountingReset()
			for (k in 0 until NUM_IMUS) {
				appliedSeatedDeg[k] = 0.0
				thetaPredDeg[k] = 0.0
				estDriftDpm[k] = if (!isOpticalSlot(k, opticalSlotMaskBits) && hasValidGpcb[k]) {
					stage2.evalCurrentRateDpmLocked(k, latestGPcb[k])
				} else {
					0.0
				}
			}
			clearAllTransientSignalsLocked()
			publishTelemetryLocked()
		}
	}

	/** Mounting reset: preserves physical PCB bias `b_pcb` with same reset semantics as yaw reset. */
	fun onMountingReset() = onYawReset()

	/** Playspace recenter shift: resets HOLD episode while preserving `b_pcb` and `appliedSeatedDeg`. */
	fun onRecenterShift() {
		synchronized(stateLock) {
			stage2.onRecenterOrPause()
			for (k in 0 until NUM_IMUS) {
				estDriftDpm[k] = if (!isOpticalSlot(k, opticalSlotMaskBits) && hasValidGpcb[k]) {
					stage2.evalCurrentRateDpmLocked(k, latestGPcb[k])
				} else {
					0.0
				}
			}
			clearAllTransientSignalsLocked()
			publishTelemetryLocked()
		}
	}

	private fun resetBiasLocked(k: Int) {
		stage2.resetSlot(k)
		xCur[k].fill(0.0)
		latestGPcb[k].fill(0.0)
		prevBinQ[k].fill(0.0)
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
		clearStftRingS2Locked(k)
		resetSlotSlouchLocked(k)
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
			suppressArmApplyMaskBits = 0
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
				stage2.onRecenterOrPause()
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
				stage2.onRecenterOrPause()
				for (k in 0 until NUM_IMUS) {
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
		val en = enabled && !probeSeatedDisabled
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
			val en = enabled && !probeSeatedDisabled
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

	internal fun debugStftCount(slot: Int): Int = synchronized(stateLock) { stftCount[slot] }

	internal fun debugBlkGCount(slot: Int): Int = synchronized(stateLock) { stage2.debugBlkGCount(slot) }

	internal fun debugBlkFreshCount(slot: Int): Int = synchronized(stateLock) { stage2.debugBlkFresh(slot) }

	internal fun debugBlkSampleIdx(@Suppress("UNUSED_PARAMETER") slot: Int): Int = synchronized(stateLock) { stage2.debugSyncBinIdx() }

	internal fun debugGridPhase(): Int = synchronized(stateLock) { phase }

	internal fun debugHasTimeOrigin(): Boolean = synchronized(stateLock) { hasTimeOrigin }

	internal fun debugSlouchVetoCount(slot: Int): Long = if (slot !in 0 until NUM_IMUS) 0L else synchronized(stateLock) { slouchVetoCount[slot] }

	// --- Quiet 4x4 Observer internal lock-safe hooks (zero Ref$* boxes) ---

	internal fun setHmdIntervalYawRate(hmdWyDps: Double, valid: Boolean) {
		if (!enabled || probeSeatedDisabled) return
		synchronized(stateLock) {
			stage2.setHmdIntervalYawRate(hmdWyDps, valid)
		}
	}

	internal fun resetStage2HoldSlot(slot: Int) {
		if (slot !in 0 until NUM_IMUS) return
		synchronized(stateLock) {
			stage2.resetHoldEpisode(slot)
		}
	}

	internal fun resetStage2HoldAllSlots() {
		synchronized(stateLock) {
			for (k in 0 until NUM_IMUS) stage2.resetHoldEpisode(k)
		}
	}

	internal fun onDisableStage2Hold() {
		synchronized(stateLock) {
			suppressArmApplyMaskBits = 0
			stage2.onRecenterOrPause()
			clearAllTransientSignalsLocked()
			publishTelemetryLocked()
		}
	}

	internal fun checkAndPushSlouchS2Locked(k: Int, gbx: Double, gby: Double, gbz: Double): Boolean {
		val vetoed = isSlouchVetoedLocked(k, gbx, gby, gbz)
		pushSlouchSlotLocked(k, gbx, gby, gbz)
		return vetoed
	}

	internal fun resetSlouchS2Locked(k: Int) = resetSlotSlouchLocked(k)

	internal fun clearStftRingS2Locked(k: Int) {
		stftCount[k] = 0
		stftWriteIdx[k] = 0
		stftConsecInvalid[k] = 0
		stftLastValidWyDpm[k] = 0.0
		hasStftLastValidWy[k] = false
	}

	internal fun isStftSlowTurnVetoedS2Locked(k: Int, wyBlkMean: Double, deadStillSolo: Boolean): Boolean {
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
		val magOk = abs(lastStftDcSigned) <= Stage2QuietObserver.STFT_CONST_BIAS_MAX_S2_DPM &&
			abs(wyBlkMean) <= Stage2QuietObserver.STFT_CONST_BIAS_MAX_S2_DPM &&
			ratioDcAcPost <= STFT_RATIO_VETO
		val halfOk = lastStftHalfDiffDpm <= STFT_CONST_BIAS_HALF_DIFF_MAX_DPM || deadStillSolo
		if (!(magOk && halfOk) && lastStftRatioDcPost > STFT_RATIO_VETO) {
			stftVetoCount[k]++
			return true
		}
		return false
	}

	internal fun onStage2BlockAdmittedLocked(k: Int, timeS: Double) {
		blk5AdmittedCount[k]++
		lastAdmittedBlk5TimeS[k] = timeS
		highMotionSinceBlk5S[k] = 0.0
	}

	internal fun syncStage2StateToTelemetryLocked(
		k: Int,
		bx: Double,
		by: Double,
		bz: Double,
		learned: Int,
		estRateDpm: Double,
	) {
		val x = xCur[k]
		x[0] = bx
		x[1] = by
		x[2] = bz
		x[3] = 0.0
		learnedAxisCount[k] = learned
		estDriftDpm[k] = estRateDpm
	}

	internal fun mirrorHipToWaistTelemetryS2Locked() {
		estDriftDpm[IkDefaults.IMU_WAIST] = estDriftDpm[IkDefaults.IMU_HIP]
		appliedSeatedDeg[IkDefaults.IMU_WAIST] = appliedSeatedDeg[IkDefaults.IMU_HIP]
		learnedAxisCount[IkDefaults.IMU_WAIST] = learnedAxisCount[IkDefaults.IMU_HIP]
		blk5AdmittedCount[IkDefaults.IMU_WAIST] = blk5AdmittedCount[IkDefaults.IMU_HIP]
		stftVetoCount[IkDefaults.IMU_WAIST] = stftVetoCount[IkDefaults.IMU_HIP]
		slouchVetoCount[IkDefaults.IMU_WAIST] = slouchVetoCount[IkDefaults.IMU_HIP]
		svfAnchorCount[IkDefaults.IMU_WAIST] = svfAnchorCount[IkDefaults.IMU_HIP]
	}

	internal fun evaluateStage2HoldSteps(
		dtS: Double,
		holdMask: Int,
		freshMask: BooleanArray,
		cCurrentDeg9: DoubleArray,
		outProposedStepDeg9: DoubleArray,
		outRateDpm9: DoubleArray,
	) {
		if (!enabled || probeSeatedDisabled || pausedForTracking || pausedForCalibration) {
			outProposedStepDeg9.fill(0.0)
			outRateDpm9.fill(0.0)
			return
		}
		synchronized(stateLock) {
			evaluateStage2HoldStepsLocked(
				dtS,
				holdMask,
				freshMask,
				cCurrentDeg9,
				outProposedStepDeg9,
				outRateDpm9,
			)
		}
	}

	private fun evaluateStage2HoldStepsLocked(
		dtS: Double,
		holdMask: Int,
		freshMask: BooleanArray,
		cCurrentDeg9: DoubleArray,
		outProposedStepDeg9: DoubleArray,
		outRateDpm9: DoubleArray,
	) {
		var effHoldMask = holdMask
		val suppArms = suppressArmApplyMaskBits
		if ((suppArms and 1) != 0) effHoldMask = effHoldMask and (1 shl IkDefaults.IMU_L_UA).inv()
		if ((suppArms and 2) != 0) effHoldMask = effHoldMask and (1 shl IkDefaults.IMU_R_UA).inv()
		for (k in 0 until NUM_IMUS) {
			outProposedStepDeg9[k] = 0.0
			outRateDpm9[k] = 0.0
			if (!prevSlotActive[k] || !hasValidGpcb[k]) continue
			val inHold = (effHoldMask and (1 shl k)) != 0
			val gSlot = latestGPcb[k]
			val isArm = k >= IkDefaults.IMU_L_UA
			stage2.propagateTickLocked(k, dtS, inHold, gSlot, totalTimeS, isArm, highMotionSinceBlk5S[k])
			val rateNow = stage2.evalCurrentRateDpmLocked(k, gSlot)
			outRateDpm9[k] = rateNow
			if (inHold && freshMask[k]) {
				outProposedStepDeg9[k] = stage2.computeHoldStepLocked(
					k,
					dtS,
					gSlot,
					totalTimeS,
					cCurrentDeg9[k],
					isArm,
					highMotionSinceBlk5S[k],
				)
			}
		}
	}

	internal fun recordStage2CommittedSteps(hasWaist: Boolean, committedStepDeg9: DoubleArray, rateDpm9: DoubleArray) {
		if (!enabled || probeSeatedDisabled || pausedForTracking || pausedForCalibration) return
		synchronized(stateLock) {
			recordStage2CommittedStepsLocked(hasWaist, committedStepDeg9, rateDpm9)
		}
	}

	private fun recordStage2CommittedStepsLocked(hasWaist: Boolean, committedStepDeg9: DoubleArray, rateDpm9: DoubleArray) {
		for (k in 0 until NUM_IMUS) {
			val r = rateDpm9[k]
			if (r.isFinite()) estDriftDpm[k] = r
			val s = committedStepDeg9[k]
			if (s.isFinite() && s != 0.0) {
				appliedSeatedDeg[k] += s
				thetaPredDeg[k] -= s
			}
		}
		if (!hasWaist) {
			estDriftDpm[IkDefaults.IMU_WAIST] = estDriftDpm[IkDefaults.IMU_HIP]
			appliedSeatedDeg[IkDefaults.IMU_WAIST] = appliedSeatedDeg[IkDefaults.IMU_HIP]
			thetaPredDeg[IkDefaults.IMU_WAIST] = thetaPredDeg[IkDefaults.IMU_HIP]
		}
	}
}

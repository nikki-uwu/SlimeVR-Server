package dev.slimevr.tracking.processor.ik

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Unit tests for V2_MIRAGE exact (M+1)x(M+1) block-Schur mirage guard, non-collinear Ch1-only
 * `G8_NC` publication gate, `V_SCH25_SCL` preservation, and zero `_Arena` byte growth in
 * [BackgroundReferenceEstimator].
 *
 * Invariants:
 * 1. `armCh1FisherSchurPair` computes the exact global 2x2 Schur fraction
 *    `sch_g = 1 - I_pd^2 / (I_pp * I_dd)` and exact (M+1)x(M+1) block-Schur fraction
 *    `sch_blk = sum_m(I_pp,m - I_pd,m^2 / I_dd,m) / sum_m(I_pp,m)` over active non-swapped Ch1
 *    bins, separating opposite-sign `I_pd` cancellation mirages (`sch_g >= 0.45` while
 *    `sch_blk < 0.095`) from genuinely non-collinear multi-pose bins (`sch_blk >= 0.15`), and
 *    returning `(1.0, 1.0)` cleanly on degenerate inputs (`nBins = 0`, `I_pp = 0`, `I_dd = 0`, or
 *    non-finite samples / `lUa`).
 * 2. Cold Ch1 Block-Schur Mirage Guard in `runArmControllerHmmV31` fires strictly when
 *    `!isAnch && ch2BinsUsed == 0 && abCh1 >= 1 && sch_g >= 0.45 && sch_blk < 0.095`, scaling Ch1
 *    log-likelihoods by `sch_blk` and re-running the 1D circular HMM to suppress false pulls
 *    (even for `|dpsi| >= 10 deg`), while bypassing anchored arms, Ch2-assisted windows, and
 *    non-collinear windows (`sch_blk >= 0.095`), and preserving `V_SCH25_SCL`
 *    (`sch_g < 0.25, |dpsi| < 10 deg`).
 * 3. Non-collinear `G8_NC` accepts Ch1-only publication for `sig <= 13.0 deg` when
 *    `sch_g >= 0.45`, `sch_blk >= 0.095`, `sloc >= 0.92`, `mfar >= 3.5`, `ab >= 4`,
 *    `sb * 4 < ab`, and `med_res <= 0.025 m` (both cold and anchored), rejects every individual
 *    failed sub-condition through production `armG8GatePasses` (including NaN fail-closed and
 *    Case B persistent-swap `med_res > 0.025 m`) and end-to-end `runArmControllerHmmV31`
 *    (including `ch2BinsUsed > 0` and swap-contaminated `sb * 4 >= ab`), and leaves
 *    `ARM_CH2_SIG_CAL_MAX_DEG == 8.0` untouched.
 * 4. Zero `Arena` byte growth (`allocatedArenaBytes()` / `totalAllocatedBytes() <= MAX_ARENA_BYTES`)
 *    and zero-allocation `armCh1FisherSchurPair` / `prepareArmCh1SchurAndMirageGuardImpl`.
 *
 * Execution tier: Tier 1 (pure logic/physics, parallel-safe, zero shared mutable state).
 * Headroom budget: 1 thread, <= 32 MiB transient heap, < 3 s runtime.
 */
class ArmBlockSchurAndG8NcTest {
	companion object {
		private const val L_UA = 0.28
		private const val L_LA = 0.265
		private const val D_M = 0.36
		private const val U_RAD = 0.14
		private const val TILT_DEG = 45.0
		private const val D_SH = 0.40
		private const val SAMPLES_PER_BIN = 20
	}

	private data class E2eProfileOutcome(
		val mask: Int,
		val psiOutDeg: Double,
		val sigOutDeg: Double,
		val obsOut: Int,
		val binSig: Double,
		val binSloc: Double,
		val binMfar: Double,
		val ab: Int,
		val sb: Int,
		val schG: Double,
		val schBlk: Double,
		val priorPeak: Double,
		val ch2BinsStat: Double,
	)

	private fun quatFromYAxis(ux: Double, uy: Double, uz: Double, out3: FloatArray) {
		val n = sqrt(ux * ux + uy * uy + uz * uz)
		val nx = ux / n
		val ny = uy / n
		val nz = uz / n
		val c = ny.coerceIn(-1.0, 1.0)
		if (c > 1.0 - 1e-12) {
			out3[0] = 0f
			out3[1] = 0f
			out3[2] = 0f
			return
		}
		if (c < -1.0 + 1e-12) {
			out3[0] = 1f
			out3[1] = 0f
			out3[2] = 0f
			return
		}
		val ax = nz
		val az = -nx
		val an = hypot(ax, az)
		val s = sin(0.5 * acos(c)) / an
		out3[0] = (ax * s).toFloat()
		out3[1] = 0f
		out3[2] = (az * s).toFloat()
	}

	private fun buildPerBinPacked(
		psiDeg: Double,
		tMeans: DoubleArray,
		tHalfs: DoubleArray,
		wb: Double = 1.0,
	): Pair<BackgroundReferenceEstimator, BackgroundReferenceEstimator.Arena> {
		val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
		val a = bg.prepareArenaForTest(useAppliedArmState = true)
		a.trkBufA.fill(0f)
		a.gridObs.fill(0.0)
		a.gridLocW.fill(0.0)

		val nBins = tMeans.size
		val psiRad = psiDeg * BackgroundReferenceEstimator.DEG_TO_RAD
		val cp = cos(psiRad)
		val sp = sin(psiRad)
		val cv = D_M * D_M + 2.0 * L_UA * U_RAD
		val t2u = 2.0 * L_UA
		val halfN = SAMPLES_PER_BIN / 2
		var qIdx = 0

		for (m in 0 until nBins) {
			val q0 = qIdx
			val tMeanM = tMeans[m]
			val tHalfM = tHalfs[m]
			for (i in 0 until SAMPLES_PER_BIN) {
				val ti = if (i < halfN) tMeanM + tHalfM else tMeanM - tHalfM
				val av = U_RAD * cp + ti * sp
				val bv = U_RAD * sp - ti * cp
				val ra = hypot(av, bv)
				val dMin = sqrt(max(1e-12, cv - t2u * ra))
				val dMax = sqrt(max(1e-12, cv + t2u * ra))
				val bo = qIdx * BackgroundReferenceEstimator.ARM_PACK_STRIDE
				a.trkBufA[bo + 0] = (m * BackgroundReferenceEstimator.ARM_HMM_DT_BIN_S + i * 0.2).toFloat()
				a.trkBufA[bo + 1] = av.toFloat()
				a.trkBufA[bo + 2] = bv.toFloat()
				a.trkBufA[bo + 3] = cv.toFloat()
				a.trkBufA[bo + 4] = TILT_DEG.toFloat()
				a.trkBufA[bo + 5] = D_SH.toFloat()
				a.trkBufA[bo + 10] = dMin.toFloat()
				a.trkBufA[bo + 11] = dMax.toFloat()
				qIdx++
			}
			val bmo = BackgroundReferenceEstimator.HMM_BIN_META_OFF + m * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE
			val tMid = (m + 0.5) * BackgroundReferenceEstimator.ARM_HMM_DT_BIN_S
			a.gridObs[bmo + BackgroundReferenceEstimator.BM_TSESS] = tMid
			a.gridObs[bmo + BackgroundReferenceEstimator.BM_TREL] = tMid
			a.gridObs[bmo + BackgroundReferenceEstimator.BM_WEFF] = wb
			a.gridObs[bmo + BackgroundReferenceEstimator.BM_SEG] = 0.0
			a.gridObs[bmo + BackgroundReferenceEstimator.BM_Q0] = q0.toDouble()
			a.gridObs[bmo + BackgroundReferenceEstimator.BM_Q1] = qIdx.toDouble()
			a.gridObs[bmo + BackgroundReferenceEstimator.BM_THSM] = psiRad
			a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH1_WEFF + m] = wb
			a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_DEFF_BINS + m] = D_M
			a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_SWAP + m] = 0.0
		}
		return bg to a
	}

	private fun runE2eArmHmmProfile(
		psiDeg: Double,
		tMeanFn: (Double, Double) -> Double,
		tHalfFn: (Double, Double) -> Double,
		psiPrevDeg: Double = 0.0,
		anchored: Boolean = false,
		enableCh2: Boolean = false,
		tiltDeg: Double = 38.0,
		tiltDegOther: Double = Double.NaN,
		nBinsTarget: Int = 8,
		alphaAmp: Double = 0.45,
		uBase: Double = 0.12,
		uAmp: Double = 0.07,
		swapBins: Set<Int> = emptySet(),
	): E2eProfileOutcome {
		val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
		val side = 1
		val armSlot = 7 + side
		val dt = 0.02
		val durS = nBinsTarget * BackgroundReferenceEstimator.ARM_HMM_DT_BIN_S
		val nFr = (durS / dt).roundToInt()
		val wsTest = if (swapBins.isNotEmpty()) 0.18 else 0.10
		val sdTest = 0.02

		bg.runArmFixB = true
		bg.runArmCh2 = enableCh2
		bg.setBoneOffsets(
			headShift = 0.0,
			neckLength = 0.0,
			shouldersWidth = 2.0 * wsTest,
			shouldersDistance = sdTest,
			upperArmLen = L_UA,
			lowerArmLen = L_LA,
		)
		bg.setAppliedArmState(0.0, psiPrevDeg, leftAnchored = false, rightAnchored = anchored)
		val a = bg.prepareArenaForTest(useAppliedArmState = true)
		val epoch = bg.armEpoch()
		a.snapSolveStrideS = 15.0
		a.snapLastExitedTSec = -1e9
		if (enableCh2) {
			a.armCh2MRad[side] = 0.0
			a.armCh2MValid[side] = 1.0
			a.armCh2MN[side] = 5.0
			a.armCh2MT[side] = 0.0
		}

		a.segValid[0] = true
		a.segAtRcStart[0] = false
		a.segStartIdx[0] = 0
		a.segEndIdx[0] = nFr
		a.segRc[0] = 1
		a.segRstType[0] = 0
		a.chainId[0] = 0
		a.segTSess0[0] = 0.0
		a.segTSess1[0] = (nFr - 1) * dt
		a.segDtMed[0] = dt

		val mLen = floor(((nFr - 1) * dt) / 0.5).toInt() + 1
		a.segGridOff[0] = 0
		a.segGridLen[0] = mLen
		for (lm in 0 until mLen) {
			a.gridTG[lm] = lm * 0.5
			a.gridByte[lm * BackgroundReferenceEstimator.GRID_BYTE_STRIDE + BackgroundReferenceEstimator.GB_OBSST + 2] =
				BackgroundReferenceEstimator.OBS_OBSERVED.toByte()
			a.gridDiag32[lm * BackgroundReferenceEstimator.GRID_DIAG32_STRIDE + BackgroundReferenceEstimator.GD_SIGSM + 2] = 2.0f
			a.gridVec64[lm * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_THSM + 2] = 0.0
		}

		val psiRad = psiDeg * BackgroundReferenceEstimator.DEG_TO_RAD
		val reqFlags = BackgroundReferenceEstimator.RFLAG_HAS_R_ARM or
			BackgroundReferenceEstimator.RFLAG_RHAND_OK or
			(if (swapBins.isNotEmpty()) BackgroundReferenceEstimator.RFLAG_LHAND_OK else 0) or
			(1 shl armSlot) or
			(1 shl 2)
		val hmdY = 1.70
		val shY = hmdY - sdTest
		val q3 = FloatArray(3)

		for (i in 0 until nFr) {
			val tS = i * dt
			val binIdx = floor(tS / BackgroundReferenceEstimator.ARM_HMM_DT_BIN_S).toInt()
			val curTiltDeg = if (!tiltDegOther.isFinite() || binIdx == 0) tiltDeg else tiltDegOther
			val sTh = sin(curTiltDeg * BackgroundReferenceEstimator.DEG_TO_RAD)
			val cTh = cos(curTiltDeg * BackgroundReferenceEstimator.DEG_TO_RAD)

			a.ringTSec[i] = tS
			a.ringRc[i] = 1
			a.ringFlags[i] = reqFlags
			a.segFlags[i] = 0
			a.ringHmdPos[i * 3 + 0] = 0f
			a.ringHmdPos[i * 3 + 1] = hmdY.toFloat()
			a.ringHmdPos[i * 3 + 2] = 0f
			a.ringHmdQ3[i * 3 + 0] = 0f
			a.ringHmdQ3[i * 3 + 1] = 0f
			a.ringHmdQ3[i * 3 + 2] = 0f
			val chOff = i * 27 + 2 * 3
			a.ringImuQ3[chOff + 0] = 0f
			a.ringImuQ3[chOff + 1] = 0f
			a.ringImuQ3[chOff + 2] = 0f

			val tMeanI = tMeanFn(tS, durS)
			val tHalfI = tHalfFn(tS, durS)
			val tAmpI = tHalfI * sqrt(2.0)
			val alpha = alphaAmp * sin(2.0 * PI * 0.35 * tS)
			val uI = uBase + uAmp * cos(2.0 * PI * 0.21 * tS)
			val tI = tMeanI + tAmpI * sin(2.0 * PI * 0.29 * tS)

			val ca = cos(alpha)
			val sa = sin(alpha)
			val am = alpha + psiRad
			quatFromYAxis(sTh * cos(am), cTh, sTh * sin(am), q3)
			val armOff = i * 27 + armSlot * 3
			a.ringImuQ3[armOff + 0] = q3[0]
			a.ringImuQ3[armOff + 1] = q3[1]
			a.ringImuQ3[armOff + 2] = q3[2]

			val hrR = -uI / sTh
			val hrT = -tI / sTh
			val rem2 = max(1e-6, D_M * D_M - (hrR + L_UA * sTh) * (hrR + L_UA * sTh) - hrT * hrT)
			val hrY = -L_UA * cTh + sqrt(rem2)
			val hrX = hrR * ca - hrT * sa
			val hrZ = hrR * sa + hrT * ca

			if (binIdx in swapBins) {
				a.ringHandPos[i * 6 + 0] = (wsTest + hrX).toFloat()
				a.ringHandPos[i * 6 + 1] = (shY + hrY).toFloat()
				a.ringHandPos[i * 6 + 2] = hrZ.toFloat()
				a.ringHandPos[i * 6 + 3 + 0] = (-wsTest - 0.12).toFloat()
				a.ringHandPos[i * 6 + 3 + 1] = (shY - 0.10 + 0.08 * sin(2.0 * PI * 0.4 * tS)).toFloat()
				a.ringHandPos[i * 6 + 3 + 2] = (0.15 + 0.08 * cos(2.0 * PI * 0.3 * tS)).toFloat()
			} else {
				if (swapBins.isNotEmpty()) {
					a.ringHandPos[i * 6 + 0] = (-wsTest - 0.10).toFloat()
					a.ringHandPos[i * 6 + 1] = (shY - 0.25).toFloat()
					a.ringHandPos[i * 6 + 2] = 0.15f
				}
				a.ringHandPos[i * 6 + 3 + 0] = (wsTest + hrX).toFloat()
				a.ringHandPos[i * 6 + 3 + 1] = (shY + hrY).toFloat()
				a.ringHandPos[i * 6 + 3 + 2] = hrZ.toFloat()
			}
		}
		bg.forceRingSeqForTest(writeStart = nFr.toLong(), writeCommit = nFr.toLong(), validFloor = 0L)

		val mBg = DoubleArray(9)
		val mFish = DoubleArray(9)
		val tEnd = (nFr - 1) * dt
		val lagS = min(15.0, 0.35 * tEnd)
		val tNext = min(20.0, 0.45 * tEnd)
		val mask = bg.runArmControllerHmmV31(
			a = a,
			epSegStart = 0,
			nSegs = 1,
			startSeq = 0L,
			tWinEnd = tEnd,
			lagS = lagS,
			tNextStartSess = tNext,
			useWarmStart = true,
			hasLeftArm = false,
			hasRightArm = true,
			mBgOut = mBg,
			mFishOut = mFish,
			epoch = epoch,
			paced = false,
		)

		val tRelPub = max(0.0, tEnd - lagS)
		val gmP = bg.nearestGridLocal(a, 0, mLen, tRelPub)
		val psiOutDeg = IkMath.wrapDeg(
			a.gridVec64[gmP * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_THSM + armSlot] *
				BackgroundReferenceEstimator.RAD_TO_DEG,
		)
		val sigOutDeg = a.gridDiag32[gmP * BackgroundReferenceEstimator.GRID_DIAG32_STRIDE + BackgroundReferenceEstimator.GD_SIGSM + armSlot].toDouble()
		val obsOut = a.gridByte[gmP * BackgroundReferenceEstimator.GRID_BYTE_STRIDE + BackgroundReferenceEstimator.GB_OBSST + armSlot].toInt()
		var priorPeak = 0.0
		val exitOff = BackgroundReferenceEstimator.LOCW_ARM_PRIOR_CAND + side * BackgroundReferenceEstimator.ARM_HMM_K
		for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) {
			val p = exp(a.gridLocW[exitOff + k])
			if (p > priorPeak) priorPeak = p
		}

		val nBins = min(
			BackgroundReferenceEstimator.ARM_HMM_MAX_BINS,
			ceil(max(tEnd, BackgroundReferenceEstimator.ARM_HMM_DT_BIN_S) / BackgroundReferenceEstimator.ARM_HMM_DT_BIN_S).toInt(),
		)
		var ab = 0
		var sb = 0
		var nmP = 0
		var bestDt = 1e9
		for (m in 0 until nBins) {
			val bmo = BackgroundReferenceEstimator.HMM_BIN_META_OFF + m * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE
			val wM = a.gridObs[bmo + BackgroundReferenceEstimator.BM_WEFF]
			if (wM > 0.0) ab++
			if (a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_SWAP + m] > 0.5) sb++
			val dd = abs(a.gridObs[bmo + BackgroundReferenceEstimator.BM_TREL] - tRelPub)
			if (dd < bestDt) {
				bestDt = dd
				nmP = m
			}
		}
		val nmoP = BackgroundReferenceEstimator.HMM_BIN_META_OFF + nmP * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE
		val schOut2 = DoubleArray(2)
		bg.armCh1FisherSchurPair(a, nBins, L_UA, schOut2)

		return E2eProfileOutcome(
			mask = mask,
			psiOutDeg = psiOutDeg,
			sigOutDeg = sigOutDeg,
			obsOut = obsOut,
			binSig = a.gridObs[nmoP + BackgroundReferenceEstimator.BM_SIGLOC],
			binSloc = a.gridObs[nmoP + BackgroundReferenceEstimator.BM_SLOC],
			binMfar = a.gridObs[nmoP + BackgroundReferenceEstimator.BM_MFAR],
			ab = ab,
			sb = sb,
			schG = schOut2[0],
			schBlk = schOut2[1],
			priorPeak = priorPeak,
			ch2BinsStat = a.armCh2Stats[3 + side],
		)
	}

	@Test
	fun testBlockSchurMirageVsNonCollinearAndDegenerates() {
		val out2 = DoubleArray(2)

		// 1. Opposite-sign I_pd cancellation mirage: 4 bins at +0.14 +/- 0.015, 4 bins at -0.14 +/- 0.015
		val mirageMeans = doubleArrayOf(0.14, 0.14, 0.14, 0.14, -0.14, -0.14, -0.14, -0.14)
		val mirageHalfs = DoubleArray(8) { 0.015 }
		val (bgM, aM) = buildPerBinPacked(-18.0, mirageMeans, mirageHalfs)
		bgM.armCh1FisherSchurPair(aM, mirageMeans.size, L_UA, out2)
		val expBlkM = (0.015 * 0.015) / (0.14 * 0.14 + 0.015 * 0.015)
		assertTrue(out2[0] > 0.99, "Expected global cancellation sch_g ~ 1.0, got ${out2[0]}")
		assertEquals(expBlkM, out2[1], 1e-4, "Expected exact sch_blk=$expBlkM, got ${out2[1]}")
		assertTrue(out2[0] >= BackgroundReferenceEstimator.ARM_CH1_MIRAGE_SCH_G_MIN)
		assertTrue(out2[1] < BackgroundReferenceEstimator.ARM_CH1_MIRAGE_SCH_BLK_MAX)

		// Backward-compatible scalar wrapper matches sch_g exactly
		val schGScalar = bgM.armCh1FisherSchur(aM, mirageMeans.size, L_UA)
		assertEquals(out2[0], schGScalar, 1e-12)

		// 2. Genuinely non-collinear multi-pose bins (within-bin diversity t_half=0.09, t_mean=0.08)
		val divMeans = DoubleArray(6) { 0.08 }
		val divHalfs = DoubleArray(6) { 0.09 }
		val (bgD, aD) = buildPerBinPacked(15.0, divMeans, divHalfs)
		bgD.armCh1FisherSchurPair(aD, divMeans.size, L_UA, out2)
		val expD = (0.09 * 0.09) / (0.08 * 0.08 + 0.09 * 0.09)
		assertEquals(expD, out2[0], 1e-4)
		assertEquals(expD, out2[1], 1e-4)
		assertTrue(out2[1] >= 0.15)

		// 3. Degenerate cases: ab=0, I_pp=0, I_dd=0, NaN samples, and NaN lUa -> (1.0, 1.0)
		bgD.armCh1FisherSchurPair(aD, 0, L_UA, out2)
		assertEquals(1.0, out2[0], 0.0)
		assertEquals(1.0, out2[1], 0.0)

		val (bgZ, aZ) = buildPerBinPacked(0.0, DoubleArray(4) { 0.0 }, DoubleArray(4) { 0.0 })
		bgZ.armCh1FisherSchurPair(aZ, 4, L_UA, out2)
		assertEquals(1.0, out2[0], 0.0)
		assertEquals(1.0, out2[1], 0.0)

		for (m in divMeans.indices) aD.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH1_WEFF + m] = 0.0
		bgD.armCh1FisherSchurPair(aD, divMeans.size, L_UA, out2)
		assertEquals(1.0, out2[0], 0.0)
		assertEquals(1.0, out2[1], 0.0)

		val (bgN, aN) = buildPerBinPacked(10.0, DoubleArray(4) { 0.08 }, DoubleArray(4) { 0.09 })
		var q = 0
		while (q * BackgroundReferenceEstimator.ARM_PACK_STRIDE + 1 < aN.trkBufA.size && q < 4 * SAMPLES_PER_BIN) {
			aN.trkBufA[q * BackgroundReferenceEstimator.ARM_PACK_STRIDE + 1] = Float.NaN
			q++
		}
		bgN.armCh1FisherSchurPair(aN, 4, L_UA, out2)
		assertTrue(out2[0].isFinite() && out2[1].isFinite())
		assertEquals(1.0, out2[0], 0.0)
		assertEquals(1.0, out2[1], 0.0)

		bgM.armCh1FisherSchurPair(aM, mirageMeans.size, Double.NaN, out2)
		assertEquals(1.0, out2[0], 0.0)
		assertEquals(1.0, out2[1], 0.0)
	}

	@Test
	fun testColdCh1MirageGuardAndVsch25Preservation() {
		val mirageMean: (Double, Double) -> Double = { tS, durS -> if (tS < 0.5 * durS) 0.15 else -0.15 }
		val mirageHalf: (Double, Double) -> Double = { _, _ -> 0.005 }

		// 1. Cold Ch1-only mirage (even at |dpsi|=18 deg >= 10 deg where V_SCH25_SCL would NOT fire) -> BLOCKED
		val coldMirage = runE2eArmHmmProfile(
			psiDeg = -18.0,
			tMeanFn = mirageMean,
			tHalfFn = mirageHalf,
			psiPrevDeg = 0.0,
			anchored = false,
			enableCh2 = false,
			nBinsTarget = 10,
		)
		assertTrue(coldMirage.schG >= BackgroundReferenceEstimator.ARM_CH1_MIRAGE_SCH_G_MIN)
		assertTrue(coldMirage.schBlk < BackgroundReferenceEstimator.ARM_CH1_MIRAGE_SCH_BLK_MAX)
		assertEquals(0, coldMirage.mask and 2, "Cold mirage should be blocked: $coldMirage")
		assertEquals(BackgroundReferenceEstimator.OBS_UNOBSERVABLE, coldMirage.obsOut)
		assertTrue(coldMirage.binSig > BackgroundReferenceEstimator.ARM_HMM_G8_SIG_MAX_DEG)

		// 2. Anchored arm on identical mirage geometry -> NOT blocked by cold mirage guard
		val anchMirage = runE2eArmHmmProfile(
			psiDeg = -18.0,
			tMeanFn = mirageMean,
			tHalfFn = mirageHalf,
			psiPrevDeg = 0.0,
			anchored = true,
			enableCh2 = false,
			nBinsTarget = 10,
		)
		assertTrue((anchMirage.mask and 2) != 0, "Anchored arm must bypass cold mirage guard: $anchMirage")
		assertTrue(coldMirage.priorPeak < anchMirage.priorPeak)

		// 3. Ch2-assisted window on identical mirage geometry -> NOT blocked by cold mirage guard
		val ch2Mirage = runE2eArmHmmProfile(
			psiDeg = -18.0,
			tMeanFn = mirageMean,
			tHalfFn = mirageHalf,
			psiPrevDeg = 0.0,
			anchored = false,
			enableCh2 = true,
			nBinsTarget = 10,
		)
		assertTrue(ch2Mirage.ch2BinsStat >= 1.0)
		assertTrue((ch2Mirage.mask and 2) != 0, "Ch2-assisted window must bypass cold mirage guard: $ch2Mirage")

		// 4. Non-collinear multi-pose bins (sch_blk >= 0.095) -> NOT blocked
		val diverse = runE2eArmHmmProfile(
			psiDeg = -18.0,
			tMeanFn = { _, _ -> 0.04 },
			tHalfFn = { _, _ -> 0.09 },
			psiPrevDeg = 0.0,
			anchored = false,
			enableCh2 = false,
			nBinsTarget = 10,
		)
		assertTrue(diverse.schBlk >= BackgroundReferenceEstimator.ARM_CH1_MIRAGE_SCH_BLK_MAX)
		assertTrue((diverse.mask and 2) != 0)
		assertTrue(abs(IkMath.wrapDeg(diverse.psiOutDeg - (-18.0))) < 2.0)

		// 5. V_SCH25_SCL preserved: sch_g < 0.25 and |dpsi| < 10 deg -> blocked; |dpsi| = 15 deg -> allowed
		val vschSmall = runE2eArmHmmProfile(
			psiDeg = 5.5,
			tMeanFn = { _, _ -> 0.12 },
			tHalfFn = { _, _ -> 0.05 },
			psiPrevDeg = 0.0,
			anchored = false,
			enableCh2 = false,
			nBinsTarget = 10,
		)
		assertTrue(vschSmall.schG < BackgroundReferenceEstimator.ARM_CH1_SCHUR_GUARD_MAX)
		assertEquals(0, vschSmall.mask and 2)

		val vschLarge = runE2eArmHmmProfile(
			psiDeg = 15.0,
			tMeanFn = { _, _ -> 0.12 },
			tHalfFn = { _, _ -> 0.05 },
			psiPrevDeg = 0.0,
			anchored = false,
			enableCh2 = false,
			nBinsTarget = 10,
		)
		assertTrue(vschLarge.schG < BackgroundReferenceEstimator.ARM_CH1_SCHUR_GUARD_MAX)
		assertTrue((vschLarge.mask and 2) != 0)
	}

	@Test
	fun testG8NcAcceptanceAndEverySubconditionRejection() {
		// Constants & hard physical Ch2 calibration floor untouched
		assertEquals(8.0, BackgroundReferenceEstimator.ARM_CH2_SIG_CAL_MAX_DEG, 0.0)
		assertEquals(13.0, BackgroundReferenceEstimator.ARM_G8_NC_SIG_MAX_DEG, 0.0)
		assertEquals(0.45, BackgroundReferenceEstimator.ARM_G8_NC_SCH_G_MIN, 0.0)
		assertEquals(0.095, BackgroundReferenceEstimator.ARM_G8_NC_SCH_BLK_MIN, 0.0)
		assertEquals(0.92, BackgroundReferenceEstimator.ARM_G8_NC_SLOC_MIN, 0.0)
		assertEquals(3.5, BackgroundReferenceEstimator.ARM_G8_NC_MFAR_MIN_NATS, 0.0)
		assertEquals(4, BackgroundReferenceEstimator.ARM_G8_NC_AB_MIN)
		assertEquals(0.025, BackgroundReferenceEstimator.ARM_G8_NC_MED_RES_MAX_M, 0.0)

		// 1. E2E G8_NC acceptance: posterior sig strictly in (10.0, 13.0] deg with high sch_g & sch_blk
		val g8ncCold = runE2eArmHmmProfile(
			psiDeg = 14.0,
			tMeanFn = { _, _ -> 0.0 },
			tHalfFn = { _, _ -> 0.105 },
			psiPrevDeg = 0.0,
			anchored = false,
			enableCh2 = false,
			tiltDeg = 38.0,
			nBinsTarget = 6,
		)
		assertTrue(
			g8ncCold.binSig > BackgroundReferenceEstimator.ARM_HMM_G8_SIG_MAX_DEG &&
				g8ncCold.binSig <= BackgroundReferenceEstimator.ARM_G8_NC_SIG_MAX_DEG,
			"Expected sig in (10,13]: $g8ncCold",
		)
		assertTrue(g8ncCold.schG >= BackgroundReferenceEstimator.ARM_G8_NC_SCH_G_MIN)
		assertTrue(g8ncCold.schBlk >= BackgroundReferenceEstimator.ARM_G8_NC_SCH_BLK_MIN)
		assertTrue(g8ncCold.binSloc >= BackgroundReferenceEstimator.ARM_G8_NC_SLOC_MIN)
		assertTrue(g8ncCold.binMfar >= BackgroundReferenceEstimator.ARM_G8_NC_MFAR_MIN_NATS)
		assertTrue(g8ncCold.ab >= BackgroundReferenceEstimator.ARM_G8_NC_AB_MIN)
		assertTrue((g8ncCold.mask and 2) != 0, "G8_NC should publish cold non-collinear solve: $g8ncCold")
		assertTrue(abs(IkMath.wrapDeg(g8ncCold.psiOutDeg - 14.0)) < 3.0)

		// Anchored arm also computes (sch_g, sch_blk) and accepts G8_NC
		val g8ncAnch = runE2eArmHmmProfile(
			psiDeg = 14.0,
			tMeanFn = { _, _ -> 0.0 },
			tHalfFn = { _, _ -> 0.105 },
			psiPrevDeg = 0.0,
			anchored = true,
			enableCh2 = false,
			tiltDeg = 38.0,
			nBinsTarget = 6,
		)
		assertTrue(
			g8ncAnch.binSig > BackgroundReferenceEstimator.ARM_HMM_G8_SIG_MAX_DEG &&
				g8ncAnch.binSig <= BackgroundReferenceEstimator.ARM_G8_NC_SIG_MAX_DEG,
		)
		assertTrue((g8ncAnch.mask and 2) != 0)

		// 2. E2E rejection: ab < 4 (3 bins)
		val failAb = runE2eArmHmmProfile(
			psiDeg = 14.0,
			tMeanFn = { _, _ -> 0.0 },
			tHalfFn = { _, _ -> 0.22 },
			psiPrevDeg = 0.0,
			anchored = true,
			enableCh2 = false,
			tiltDeg = 55.0,
			nBinsTarget = 3,
			uBase = 0.18,
			uAmp = 0.05,
		)
		assertEquals(3, failAb.ab)
		assertTrue(
			failAb.binSig > BackgroundReferenceEstimator.ARM_HMM_G8_SIG_MAX_DEG &&
				failAb.binSig <= BackgroundReferenceEstimator.ARM_G8_NC_SIG_MAX_DEG,
			"Need sig in (10,13]: $failAb",
		)
		assertTrue(failAb.binSloc >= BackgroundReferenceEstimator.ARM_G8_NC_SLOC_MIN)
		assertTrue(failAb.binMfar >= BackgroundReferenceEstimator.ARM_G8_NC_MFAR_MIN_NATS)
		assertEquals(0, failAb.mask and 2, "ab < 4 must reject G8_NC: $failAb")

		// 3. E2E rejection: sig > 13.0 deg
		val failSig = runE2eArmHmmProfile(
			psiDeg = 14.0,
			tMeanFn = { _, _ -> 0.0 },
			tHalfFn = { _, _ -> 0.050 },
			psiPrevDeg = 0.0,
			anchored = true,
			enableCh2 = false,
			tiltDeg = 38.0,
			nBinsTarget = 6,
		)
		assertTrue(failSig.binSig > BackgroundReferenceEstimator.ARM_G8_NC_SIG_MAX_DEG)
		assertEquals(0, failSig.mask and 2, "sig > 13.0 must reject G8_NC: $failSig")

		// 4. E2E rejection: sch_g < 0.45
		val failSchG = runE2eArmHmmProfile(
			psiDeg = 14.0,
			tMeanFn = { _, _ -> 0.108 },
			tHalfFn = { _, _ -> 0.068 },
			psiPrevDeg = 0.0,
			anchored = true,
			enableCh2 = false,
			tiltDeg = 38.0,
			nBinsTarget = 7,
		)
		assertTrue(
			failSchG.binSig > BackgroundReferenceEstimator.ARM_HMM_G8_SIG_MAX_DEG &&
				failSchG.binSig <= BackgroundReferenceEstimator.ARM_G8_NC_SIG_MAX_DEG,
			"Need sig in (10,13]: $failSchG",
		)
		assertTrue(failSchG.binSloc >= BackgroundReferenceEstimator.ARM_G8_NC_SLOC_MIN)
		assertTrue(failSchG.binMfar >= BackgroundReferenceEstimator.ARM_G8_NC_MFAR_MIN_NATS)
		assertTrue(failSchG.schG < BackgroundReferenceEstimator.ARM_G8_NC_SCH_G_MIN)
		assertEquals(0, failSchG.mask and 2, "sch_g < 0.45 must reject G8_NC: $failSchG")

		// 5. E2E rejection: mirage sch_blk < 0.095 (with sch_g >= 0.45, sig in (10, 13], anchored=true)
		val failSchBlk = runE2eArmHmmProfile(
			psiDeg = 14.0,
			tMeanFn = { tS, durS -> if (tS < 0.5 * durS) 0.105 else -0.105 },
			tHalfFn = { _, _ -> 0.005 },
			psiPrevDeg = 0.0,
			anchored = true,
			enableCh2 = false,
			tiltDeg = 38.0,
			nBinsTarget = 6,
		)
		assertTrue(
			failSchBlk.binSig > BackgroundReferenceEstimator.ARM_HMM_G8_SIG_MAX_DEG &&
				failSchBlk.binSig <= BackgroundReferenceEstimator.ARM_G8_NC_SIG_MAX_DEG,
			"Need sig in (10,13]: $failSchBlk",
		)
		assertTrue(failSchBlk.binSloc >= BackgroundReferenceEstimator.ARM_G8_NC_SLOC_MIN)
		assertTrue(failSchBlk.binMfar >= BackgroundReferenceEstimator.ARM_G8_NC_MFAR_MIN_NATS)
		assertTrue(failSchBlk.schG >= BackgroundReferenceEstimator.ARM_G8_NC_SCH_G_MIN)
		assertTrue(failSchBlk.schBlk < BackgroundReferenceEstimator.ARM_G8_NC_SCH_BLK_MIN)
		assertEquals(0, failSchBlk.mask and 2, "sch_blk < 0.095 must reject G8_NC: $failSchBlk")

		// 6. E2E rejection: ch2BinsUsed > 0 with 10 < sig <= 13
		val failCh2 = runE2eArmHmmProfile(
			psiDeg = 14.0,
			tMeanFn = { _, _ -> 0.0 },
			tHalfFn = { _, _ -> 0.105 },
			psiPrevDeg = 0.0,
			anchored = true,
			enableCh2 = true,
			tiltDeg = 41.0,
			tiltDegOther = 46.0,
			nBinsTarget = 6,
		)
		assertTrue(failCh2.ch2BinsStat >= 1.0, "Need ch2BinsUsed > 0: $failCh2")
		assertTrue(
			failCh2.binSig > BackgroundReferenceEstimator.ARM_HMM_G8_SIG_MAX_DEG &&
				failCh2.binSig <= BackgroundReferenceEstimator.ARM_G8_NC_SIG_MAX_DEG,
			"Need sig in (10,13]: $failCh2",
		)
		assertTrue(failCh2.binSloc >= BackgroundReferenceEstimator.ARM_G8_NC_SLOC_MIN)
		assertTrue(failCh2.binMfar >= BackgroundReferenceEstimator.ARM_G8_NC_MFAR_MIN_NATS)
		assertTrue(failCh2.ab >= BackgroundReferenceEstimator.ARM_G8_NC_AB_MIN)
		assertTrue(failCh2.schG >= BackgroundReferenceEstimator.ARM_G8_NC_SCH_G_MIN)
		assertTrue(failCh2.schBlk >= BackgroundReferenceEstimator.ARM_G8_NC_SCH_BLK_MIN)
		assertEquals(0, failCh2.mask and 2, "ch2BinsUsed > 0 must reject G8_NC: $failCh2")

		// 7. E2E rejection: swap-contaminated window (sb * 4 >= ab) with 10 < sig <= 13
		val failSwap = runE2eArmHmmProfile(
			psiDeg = 14.0,
			tMeanFn = { _, _ -> 0.0 },
			tHalfFn = { _, _ -> 0.105 },
			psiPrevDeg = 0.0,
			anchored = true,
			enableCh2 = false,
			tiltDeg = 38.0,
			nBinsTarget = 8,
			swapBins = setOf(0, 1),
		)
		assertTrue(failSwap.sb >= 2 && failSwap.sb * 4 >= failSwap.ab, "Need sb*4 >= ab: $failSwap")
		assertTrue(failSwap.ab >= BackgroundReferenceEstimator.ARM_G8_NC_AB_MIN)
		assertTrue(
			failSwap.binSig > BackgroundReferenceEstimator.ARM_HMM_G8_SIG_MAX_DEG &&
				failSwap.binSig <= BackgroundReferenceEstimator.ARM_G8_NC_SIG_MAX_DEG,
			"Need sig in (10,13]: $failSwap",
		)
		assertTrue(failSwap.binSloc >= BackgroundReferenceEstimator.ARM_G8_NC_SLOC_MIN)
		assertTrue(failSwap.binMfar >= BackgroundReferenceEstimator.ARM_G8_NC_MFAR_MIN_NATS)
		assertTrue(failSwap.schG >= BackgroundReferenceEstimator.ARM_G8_NC_SCH_G_MIN)
		assertTrue(failSwap.schBlk >= BackgroundReferenceEstimator.ARM_G8_NC_SCH_BLK_MIN)
		assertEquals(0, failSwap.mask and 2, "sb*4 >= ab must reject G8_NC: $failSwap")

		// 8. Direct production armG8GatePasses exhaustive boundary & NaN fail-closed verification
		val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
		// Passing baseline, exact boundary, and isolated single-bin cross-arm dance (sb=1, ab=14 -> 4 < 14)
		assertTrue(bg.armG8GatePasses(4, false, 0, 0, 0.93, 12.5, 3.6, 0.50, 0.12, 0.010))
		assertTrue(bg.armG8GatePasses(4, false, 0, 0, 0.92, 13.0, 3.5, 0.45, 0.095, 0.025))
		assertTrue(bg.armG8GatePasses(14, false, 0, 1, 0.93, 12.5, 3.6, 0.50, 0.12, 0.014))
		// Every single G8_NC sub-condition rejection (including Case B persistent-swap medRes > 0.025)
		assertFalse(bg.armG8GatePasses(4, false, 0, 0, 0.93, 13.01, 3.6, 0.50, 0.12, 0.010))
		assertFalse(bg.armG8GatePasses(4, false, 0, 0, 0.919, 12.5, 3.6, 0.50, 0.12, 0.010))
		assertFalse(bg.armG8GatePasses(4, false, 0, 0, 0.93, 12.5, 3.49, 0.50, 0.12, 0.010))
		assertFalse(bg.armG8GatePasses(4, false, 0, 0, 0.93, 12.5, 3.6, 0.449, 0.12, 0.010))
		assertFalse(bg.armG8GatePasses(4, false, 0, 0, 0.93, 12.5, 3.6, 0.50, 0.094, 0.010))
		assertFalse(bg.armG8GatePasses(3, false, 0, 0, 0.93, 12.5, 3.6, 0.50, 0.12, 0.010))
		assertFalse(bg.armG8GatePasses(4, false, 1, 0, 0.93, 12.5, 3.6, 0.50, 0.12, 0.010))
		assertFalse(bg.armG8GatePasses(4, false, 0, 1, 0.93, 12.5, 3.6, 0.50, 0.12, 0.010))
		assertFalse(bg.armG8GatePasses(10, false, 0, 3, 0.93, 12.5, 3.6, 0.50, 0.12, 0.010))
		assertFalse(bg.armG8GatePasses(11, false, 0, 0, 0.99, 10.18, 6.1, 0.65, 0.60, 0.026))
		// NaN inputs fail closed
		assertFalse(bg.armG8GatePasses(4, false, 0, 0, 0.93, Double.NaN, 3.6, 0.50, 0.12, 0.010))
		assertFalse(bg.armG8GatePasses(4, false, 0, 0, Double.NaN, 12.5, 3.6, 0.50, 0.12, 0.010))
		assertFalse(bg.armG8GatePasses(4, false, 0, 0, 0.93, 12.5, Double.NaN, 0.50, 0.12, 0.010))
		assertFalse(bg.armG8GatePasses(4, false, 0, 0, 0.93, 12.5, 3.6, Double.NaN, 0.12, 0.010))
		assertFalse(bg.armG8GatePasses(4, false, 0, 0, 0.93, 12.5, 3.6, 0.50, Double.NaN, 0.010))
		assertFalse(bg.armG8GatePasses(4, false, 0, 0, 0.93, 12.5, 3.6, 0.50, 0.12, Double.NaN))
		// Standard G8 (sig <= 10.0) passes regardless of ch2BinsUsed, sb, medRes, or low schG/schBlk
		assertTrue(bg.armG8GatePasses(2, false, 1, 1, 0.86, 9.5, 3.1, 0.10, 0.02, 0.045))
		assertTrue(bg.armG8GatePasses(0, true, 0, 0, 0.86, 9.5, 3.1, 0.10, 0.02, 1.0))
		assertFalse(bg.armG8GatePasses(1, false, 0, 0, 0.86, 9.5, 3.1, 0.10, 0.02, 0.010))
	}

	@Test
	fun testZeroArenaByteGrowth() {
		val bg = BackgroundReferenceEstimator(startBackgroundWorker = false)
		val a = bg.prepareArenaForTest(useAppliedArmState = true)
		val arenaBytes = a.exactBytes()
		val totalBytes = bg.totalAllocatedBytes()
		assertTrue(arenaBytes > 0L)
		assertTrue(
			totalBytes <= BackgroundReferenceEstimator.MAX_ARENA_BYTES,
			"totalAllocatedBytes ($totalBytes B) exceeded MAX_ARENA_BYTES (${BackgroundReferenceEstimator.MAX_ARENA_BYTES} B)",
		)
		// Exact 0 B Arena growth relative to 802ab0509 baseline
		assertEquals(6_800_371L, arenaBytes, "Arena exactBytes() must remain strictly 0 B growth")
	}
}

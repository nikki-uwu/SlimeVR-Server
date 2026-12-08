package dev.slimevr.unit

import dev.slimevr.tracking.processor.ik.AutoHeadingRecovery
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator
import dev.slimevr.tracking.processor.ik.IkMath
import dev.slimevr.tracking.processor.ik.OnlineTrackerPositionEstimator
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Closed-form and end-to-end unit tests for Track 2 (`V_SCH25_SCL`): Event B 2D collinearity +
 * magnitude cold-arm Ch1 Fisher Schur guard in [BackgroundReferenceEstimator].
 *
 * Invariant:
 * - On synthetic 2D-geometry Ch1 bins (`l_ua = 0.28 m`, `d_m = 0.36 m`, `u = 0.14`, `tilt = 45 deg`,
 *   `d_sh = 0.40 m`, `n_bins = 9`, `20` samples/bin split `10/10` at `t_mean +- t_half`), the
 *   effective 2D Fisher Schur complement equals `t_half^2 / (t_mean^2 + t_half^2)` identically.
 * - Both closed-form and full end-to-end `runArmControllerHmmV31` solves verify that when
 *   `ch2BinsUsed == 0`, the arm is cold (unanchored), `|wrapDeg(psi - psi_prev)| < 10 deg`, and
 *   `sch_g < 0.25`, Ch1 log-likelihoods scale by `sch_g` and the circular HMM re-runs, widening
 *   both publication `sig_loc` (> 10 deg, blocked by G8) and exiting forward prior.
 * - Non-collinear geometry (`sch_g >= 0.25`), large rescues (`>= 10 deg`, wrap-safe), anchored arms,
 *   Ch2-supported windows (`ch2BinsUsed >= 1`), and `appliedArmStateFlags == 0` fallback semantics
 *   (including stale-rc rejection and reset/disable state clearing) all behave deterministically.
 *
 * Execution tier: Tier 1 (pure deterministic logic, parallel-safe, zero shared mutable state).
 * Headroom budget: 1 thread, <= 32 MiB transient heap per test instance.
 */
class ArmCh1SchurGuardTest {
	companion object {
		private const val L_UA = 0.28
		private const val L_LA = 0.265
		private const val D_M = 0.36
		private const val U_RAD = 0.14
		private const val TILT_DEG = 45.0
		private const val D_SH = 0.40
		private const val N_BINS = 9
		private const val SAMPLES_PER_BIN = 20
	}

	private data class ClosedFormOutcome(
		val schG: Double,
		val guardRes: Int,
		val sigBefore: Double,
		val passBefore: Boolean,
		val sigAfter: Double,
		val passAfter: Boolean,
		val exitMaxBefore: Double,
		val exitMaxAfter: Double,
		val psiOutDeg: Double,
	)

	private data class E2eOutcome(
		val mask: Int,
		val psiOutDeg: Double,
		val sigOutDeg: Double,
		val obsOut: Int,
		val priorPeak: Double,
		val ch2BinsStat: Double,
	)

	private fun runClosedFormScenario(
		tMean: Double,
		tHalf: Double,
		psiTrueDeg: Double,
		psiPrevDeg: Double = 0.0,
		side: Int = 1,
		ch2BinsUsed: Int = 0,
		useArmState: Boolean = true,
		anchored: Boolean = false,
		liveValid: Boolean = false,
		liveRc: Int = 0,
		liveObsState: Int = BackgroundReferenceEstimator.OBS_UNOBSERVABLE,
		liveArmMask: Int = 0,
		livePsiDeg: Double = 0.0,
	): ClosedFormOutcome {
		val bg = BackgroundReferenceEstimator()
		val armSlot = 7 + side
		if (useArmState) {
			val lD = if (side == 0) psiPrevDeg else 0.0
			val rD = if (side == 1) psiPrevDeg else 0.0
			bg.setAppliedArmState(lD, rD, side == 0 && anchored, side == 1 && anchored)
		} else {
			bg.setLiveResultForTest(liveValid, liveRc, armSlot, liveObsState, liveArmMask, livePsiDeg)
		}
		val a = bg.prepareArenaForTest(useAppliedArmState = useArmState)
		val epoch = bg.armEpoch()
		a.ringFlags[0] = 0
		a.segRc[0] = 0
		a.segTSess0[0] = 0.0
		a.segValid[0] = true

		val psiRad = psiTrueDeg * BackgroundReferenceEstimator.DEG_TO_RAD
		val cPsi = cos(psiRad)
		val sPsi = sin(psiRad)
		val cv = D_M * D_M + 2.0 * L_UA * U_RAD
		val d2 = BackgroundReferenceEstimator.ARM_HMM_CAUCHY_DELTA_M * BackgroundReferenceEstimator.ARM_HMM_CAUCHY_DELTA_M
		val id2 = 1.0 / d2
		val i2s2 = 0.5 / (BackgroundReferenceEstimator.ARM_HMM_SIGMA_GEOM_M * BackgroundReferenceEstimator.ARM_HMM_SIGMA_GEOM_M)
		val t2u = 2.0 * L_UA
		val wb = 1.0
		val invNu = 1.0 / SAMPLES_PER_BIN.toDouble()
		var qCur = 0
		for (m in 0 until N_BINS) {
			val q0 = qCur
			val halfN = SAMPLES_PER_BIN / 2
			for (i in 0 until SAMPLES_PER_BIN) {
				val tVal = if (i < halfN) tMean + tHalf else tMean - tHalf
				val av = U_RAD * cPsi + tVal * sPsi
				val bv = U_RAD * sPsi - tVal * cPsi
				val rad = hypot(av, bv)
				val dMin = sqrt(max(1e-12, cv - t2u * rad))
				val dMax = sqrt(max(1e-12, cv + t2u * rad))
				val bo = qCur * BackgroundReferenceEstimator.ARM_PACK_STRIDE
				a.trkBufA[bo + 0] = (m * BackgroundReferenceEstimator.ARM_HMM_DT_BIN_S + i * 0.2).toFloat()
				a.trkBufA[bo + 1] = av.toFloat()
				a.trkBufA[bo + 2] = bv.toFloat()
				a.trkBufA[bo + 3] = cv.toFloat()
				a.trkBufA[bo + 4] = TILT_DEG.toFloat()
				a.trkBufA[bo + 5] = D_SH.toFloat()
				a.trkBufA[bo + 6] = 0f
				a.trkBufA[bo + 7] = 0f
				a.trkBufA[bo + 8] = 0f
				a.trkBufA[bo + 9] = 0f
				a.trkBufA[bo + 10] = dMin.toFloat()
				a.trkBufA[bo + 11] = dMax.toFloat()
				qCur++
			}
			val bmOff = BackgroundReferenceEstimator.HMM_BIN_META_OFF + m * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE
			val tMid = (m + 0.5) * BackgroundReferenceEstimator.ARM_HMM_DT_BIN_S
			a.gridObs[bmOff + BackgroundReferenceEstimator.BM_SEG] = 0.0
			a.gridObs[bmOff + BackgroundReferenceEstimator.BM_TSESS] = tMid
			a.gridObs[bmOff + BackgroundReferenceEstimator.BM_TREL] = tMid
			a.gridObs[bmOff + BackgroundReferenceEstimator.BM_WEFF] = wb
			a.gridObs[bmOff + BackgroundReferenceEstimator.BM_Q0] = q0.toDouble()
			a.gridObs[bmOff + BackgroundReferenceEstimator.BM_Q1] = qCur.toDouble()
			a.gridObs[bmOff + BackgroundReferenceEstimator.BM_THSM] = psiRad
			a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_SWAP + m] = 0.0
			a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH1_WEFF + m] = wb
			a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_DEFF_BINS + m] = D_M

			val llOff = BackgroundReferenceEstimator.HMM_LL_OFF + m * BackgroundReferenceEstimator.ARM_HMM_K
			var maxLL = -1e30
			for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) {
				val cg = BackgroundReferenceEstimator.ARM_HMM_COS[k]
				val sg = BackgroundReferenceEstimator.ARM_HMM_SIN[k]
				var sumRho = 0.0
				for (q in q0 until qCur) {
					val bo = q * BackgroundReferenceEstimator.ARM_PACK_STRIDE
					val arg = a.trkBufA[bo + 3].toDouble() - t2u * (a.trkBufA[bo + 1].toDouble() * cg + a.trkBufA[bo + 2].toDouble() * sg)
					val res = sqrt(max(1e-12, arg)) - D_M
					sumRho += d2 * ln1p(res * res * id2)
				}
				val llK = -wb * i2s2 * (sumRho * invNu)
				a.gridObs[llOff + k] = llK
				if (llK > maxLL) maxLL = llK
			}
			for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) a.gridObs[llOff + k] -= maxLL
		}

		// Exact closed-form Schur check at true angle BM_THSM == psiRad
		val schGExact = bg.armCh1FisherSchur(a, N_BINS, L_UA)

		val tNext = 20.0
		assertTrue(
			bg.runArmCircularHmm1d(
				a, side, armSlot, N_BINS,
				isFirstResetAnchor = false,
				canUseExitPrior = false,
				snapPriorTSec = -1e9,
				tNextStartSess = tNext,
				useWarmStart = true,
				epoch = epoch,
				paced = false,
				startSeq = 0L,
			),
			"Initial circular HMM must succeed",
		)

		val mPub = N_BINS - 2
		val pubMetaOff = BackgroundReferenceEstimator.HMM_BIN_META_OFF + mPub * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE
		val tRelPub = a.gridObs[pubMetaOff + BackgroundReferenceEstimator.BM_TREL]
		val sigBefore = a.gridObs[pubMetaOff + BackgroundReferenceEstimator.BM_SIGLOC]
		val passBefore = a.gridObs[pubMetaOff + BackgroundReferenceEstimator.BM_SLOC] >= BackgroundReferenceEstimator.ARM_HMM_G8_SLOC_MIN &&
			sigBefore <= BackgroundReferenceEstimator.ARM_HMM_G8_SIG_MAX_DEG &&
			a.gridObs[pubMetaOff + BackgroundReferenceEstimator.BM_MFAR] >= BackgroundReferenceEstimator.ARM_HMM_G8_MFAR_MIN_NATS
		val pubThRad = bg.interpArmBinYawRad(a, 0, N_BINS, tRelPub)
		var exitMaxBefore = -1e30
		val exitOff = BackgroundReferenceEstimator.LOCW_ARM_PRIOR_CAND + side * BackgroundReferenceEstimator.ARM_HMM_K
		for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) {
			val lp = a.gridLocW[exitOff + k]
			if (lp > exitMaxBefore) exitMaxBefore = lp
		}

		val guardRes = bg.maybeApplyArmCh1SchurGuard(
			a, side, armSlot, 0, N_BINS, N_BINS, ch2BinsUsed, passBefore, pubThRad, L_UA,
			isFirstResetAnchor = false,
			canUseExitPrior = false,
			snapPriorTSec = -1e9,
			tNextStartSess = tNext,
			useWarmStart = true,
			epoch = epoch,
			paced = false,
			startSeq = 0L,
		)
		val sigAfter = a.gridObs[pubMetaOff + BackgroundReferenceEstimator.BM_SIGLOC]
		val passAfter = a.gridObs[pubMetaOff + BackgroundReferenceEstimator.BM_SLOC] >= BackgroundReferenceEstimator.ARM_HMM_G8_SLOC_MIN &&
			sigAfter <= BackgroundReferenceEstimator.ARM_HMM_G8_SIG_MAX_DEG &&
			a.gridObs[pubMetaOff + BackgroundReferenceEstimator.BM_MFAR] >= BackgroundReferenceEstimator.ARM_HMM_G8_MFAR_MIN_NATS
		var exitMaxAfter = -1e30
		for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) {
			val lp = a.gridLocW[exitOff + k]
			if (lp > exitMaxAfter) exitMaxAfter = lp
		}
		val psiOutDeg = IkMath.wrapDeg(bg.interpArmBinYawRad(a, 0, N_BINS, tRelPub) * BackgroundReferenceEstimator.RAD_TO_DEG)

		return ClosedFormOutcome(
			schG = schGExact,
			guardRes = guardRes,
			sigBefore = sigBefore,
			passBefore = passBefore,
			sigAfter = sigAfter,
			passAfter = passAfter,
			exitMaxBefore = exitMaxBefore,
			exitMaxAfter = exitMaxAfter,
			psiOutDeg = psiOutDeg,
		)
	}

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

	/**
	 * End-to-end test exercising the real `runArmControllerHmmV31` pipeline (4 Hz ZP filtering,
	 * `packArmGeometryAndBins`, `computeArmDeffWindowCurves`, Ch1/Ch2 likelihood evaluation,
	 * `runArmCircularHmm1d`, `maybeApplyArmCh1SchurGuard`, and G8 publication).
	 */
	private fun runE2eArmHmm(
		psiDeg: Double,
		tMean: Double,
		tHalf: Double,
		psiPrevDeg: Double = 0.0,
		anchored: Boolean = false,
		enableCh2: Boolean = false,
		useArmState: Boolean = true,
		liveValid: Boolean = false,
		liveRc: Int = 1,
		liveArmMask: Int = 0,
		livePsiDeg: Double = 0.0,
		tiltDeg: Double = 38.0,
		nBinsTarget: Int = 10,
	): E2eOutcome {
		val bg = BackgroundReferenceEstimator()
		val side = 1
		val armSlot = 7 + side
		bg.runArmFixB = true
		bg.runArmCh2 = enableCh2
		bg.setBoneOffsets(
			headShift = 0.0,
			neckLength = 0.0,
			shouldersWidth = 0.20,
			shouldersDistance = 0.02,
			upperArmLen = L_UA,
			lowerArmLen = L_LA,
		)
		if (useArmState) {
			bg.setAppliedArmState(0.0, psiPrevDeg, leftAnchored = false, rightAnchored = anchored)
		} else {
			bg.setLiveResultForTest(
				valid = liveValid,
				rc = liveRc,
				armSlot = armSlot,
				obsState = if (liveArmMask != 0) BackgroundReferenceEstimator.OBS_OBSERVED else BackgroundReferenceEstimator.OBS_UNOBSERVABLE,
				armMask = liveArmMask,
				psiDeg = livePsiDeg,
			)
		}
		val a = bg.prepareArenaForTest(useAppliedArmState = useArmState)
		val epoch = bg.armEpoch()
		a.snapSolveStrideS = 15.0
		a.snapLastExitedTSec = -1e9
		if (enableCh2) {
			a.armCh2MRad[side] = 0.0
			a.armCh2MValid[side] = 1.0
			a.armCh2MN[side] = 5.0
			a.armCh2MT[side] = 0.0
		}

		val dt = 0.02
		val durS = nBinsTarget * BackgroundReferenceEstimator.ARM_HMM_DT_BIN_S + 2.0
		val nFr = (durS / dt).roundToInt()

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
		val sTh = sin(tiltDeg * BackgroundReferenceEstimator.DEG_TO_RAD)
		val cTh = cos(tiltDeg * BackgroundReferenceEstimator.DEG_TO_RAD)
		val tAmp = tHalf * sqrt(2.0)
		val reqFlags = BackgroundReferenceEstimator.RFLAG_HAS_R_ARM or
			BackgroundReferenceEstimator.RFLAG_RHAND_OK or
			(1 shl armSlot) or
			(1 shl 2)

		// With identity chest and shouldersWidth=0.20 (ws=0.10), shouldersDistance=0.02 (sd=0.02),
		// packArmGeometryAndBins computes right shoulder at p_nk + (+0.10, -0.02, 0.0).
		val hmdY = 1.70
		val shX = 0.10
		val shY = hmdY - 0.02
		val q3 = FloatArray(3)
		for (i in 0 until nFr) {
			val tS = i * dt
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

			val alpha = 0.45 * sin(2.0 * PI * 0.35 * tS)
			val uI = 0.12 + 0.07 * cos(2.0 * PI * 0.21 * tS)
			val tI = tMean + tAmp * sin(2.0 * PI * 0.29 * tS)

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

			a.ringHandPos[i * 6 + 3 + 0] = (shX + hrX).toFloat()
			a.ringHandPos[i * 6 + 3 + 1] = (shY + hrY).toFloat()
			a.ringHandPos[i * 6 + 3 + 2] = hrZ.toFloat()
		}
		bg.forceRingSeqForTest(writeStart = nFr.toLong(), writeCommit = nFr.toLong(), validFloor = 0L)

		val mBg = DoubleArray(9)
		val mFish = DoubleArray(9)
		val tEnd = (nFr - 1) * dt
		val lagS = 15.0
		val tNext = 20.0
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
		val gmP = bg.nearestGridLocal(a, 0, mLen, max(0.0, tEnd - lagS))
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
		return E2eOutcome(
			mask = mask,
			psiOutDeg = psiOutDeg,
			sigOutDeg = sigOutDeg,
			obsOut = obsOut,
			priorPeak = priorPeak,
			ch2BinsStat = a.armCh2Stats[3 + side],
		)
	}

	@Test
	fun case1CollinearColdCurlFiresGuardBlocksG8AndWidensExitPrior() {
		// 001316-like collinear curl: t_mean=0.12, t_half=0.06 -> sch_g = 0.200 < 0.25, psi=+5.5, psi_prev=0, cold, ch2=0
		val out = runClosedFormScenario(tMean = 0.12, tHalf = 0.06, psiTrueDeg = 5.5, psiPrevDeg = 0.0)
		assertEquals(0.200, out.schG, 1e-4, "Closed-form Schur complement must match t_half^2 / (t_mean^2 + t_half^2)")
		assertTrue(out.passBefore, "Pre-guard Ch1 posterior must pass G8 so guard is actually tested")
		assertTrue(out.sigBefore <= 10.0, "Pre-guard sig_loc must be <= 10 deg, got ${out.sigBefore}")
		assertEquals(1, out.guardRes, "Guard must fire and re-run HMM on collinear cold small pull")
		assertTrue(out.sigAfter > 10.0, "Post-guard sig_loc must widen above 10 deg G8 cap, got ${out.sigAfter}")
		assertFalse(out.passAfter, "G8 must block publication after Schur scaling")
		assertTrue(
			out.exitMaxAfter < out.exitMaxBefore - 0.05,
			"Exiting forward prior peak must widen (lower max log-prob): before=${out.exitMaxBefore} after=${out.exitMaxAfter}",
		)

		// End-to-end runArmControllerHmmV31 verification (collinear cold vs anchored reference)
		val e2eBlocked = runE2eArmHmm(psiDeg = 5.5, tMean = 0.12, tHalf = 0.05, psiPrevDeg = 0.0, anchored = false, enableCh2 = false)
		val e2eAnchored = runE2eArmHmm(psiDeg = 5.5, tMean = 0.12, tHalf = 0.05, psiPrevDeg = 0.0, anchored = true, enableCh2 = false)
		assertEquals(0, e2eBlocked.mask and 2, "E2E collinear cold pull must be blocked")
		assertTrue(e2eBlocked.sigOutDeg > BackgroundReferenceEstimator.ARM_HMM_G8_SIG_MAX_DEG)
		assertEquals(BackgroundReferenceEstimator.OBS_UNOBSERVABLE, e2eBlocked.obsOut)
		assertTrue(
			e2eBlocked.priorPeak < e2eAnchored.priorPeak,
			"E2E exiting prior peak must widen on collinear cold pull: blocked=${e2eBlocked.priorPeak} anchored=${e2eAnchored.priorPeak}",
		)
	}

	@Test
	fun case2NonCollinearSmallRescueDoesNotFireGuard() {
		// 031059-like non-collinear small rescue: t_mean=0.114, t_half=0.071 -> sch_g ~ 0.2795 >= 0.25, psi=+4.8, cold, ch2=0
		val tMean = 0.114
		val tHalf = 0.071
		val expectedSch = (tHalf * tHalf) / (tMean * tMean + tHalf * tHalf)
		val out = runClosedFormScenario(tMean = tMean, tHalf = tHalf, psiTrueDeg = 4.8, psiPrevDeg = 0.0)
		assertEquals(expectedSch, out.schG, 1e-4, "Closed-form Schur complement must match exact formula")
		assertTrue(out.schG >= BackgroundReferenceEstimator.ARM_CH1_SCHUR_GUARD_MAX)
		assertEquals(0, out.guardRes, "Guard must NOT fire when sch_g >= 0.25")
		assertTrue(out.passBefore && out.passAfter, "Publication must be preserved")
		assertEquals(out.sigBefore, out.sigAfter, 1e-12, "sig_loc must be bit-identical when guard does not fire")
		assertEquals(out.exitMaxBefore, out.exitMaxAfter, 1e-12, "Exit prior must be bit-identical when guard does not fire")
		assertTrue(abs(IkMath.wrapDeg(out.psiOutDeg - 4.8)) < 1.5, "Recovered yaw must stay near +4.8 deg, got ${out.psiOutDeg}")

		// End-to-end runArmControllerHmmV31 verification
		val e2e = runE2eArmHmm(psiDeg = 4.8, tMean = 0.10, tHalf = 0.075, psiPrevDeg = 0.0, anchored = false, enableCh2 = false)
		assertTrue((e2e.mask and 2) != 0, "E2E non-collinear small rescue must remain published")
		assertTrue(abs(IkMath.wrapDeg(e2e.psiOutDeg - 4.8)) < 1.5, "E2E recovered yaw must stay near +4.8 deg, got ${e2e.psiOutDeg}")
	}

	@Test
	fun case3LargeColdRescueAndWrapAroundBoundaries() {
		// Direct large cold rescue: psi = +15.0 deg vs psi_prev = 0 -> NOT blocked
		val direct = runClosedFormScenario(tMean = 0.12, tHalf = 0.06, psiTrueDeg = 15.0, psiPrevDeg = 0.0)
		assertEquals(0.200, direct.schG, 1e-4)
		assertEquals(0, direct.guardRes, "15 deg cold rescue must NOT trigger guard")
		assertTrue(direct.passAfter, "15 deg cold rescue must remain published")
		assertTrue(abs(IkMath.wrapDeg(direct.psiOutDeg - 15.0)) < 1.5, "Recovered yaw must stay near +15 deg")

		// Wrap-around large rescue: -172 vs +173 -> |wrapDeg(-345)| = 15 deg -> NOT blocked
		val wrapLarge = runClosedFormScenario(tMean = 0.12, tHalf = 0.06, psiTrueDeg = -172.0, psiPrevDeg = 173.0)
		assertEquals(0.200, wrapLarge.schG, 1e-4)
		assertEquals(0, wrapLarge.guardRes, "Wrapped 15 deg rescue (-172 vs +173) must NOT trigger guard")
		assertTrue(wrapLarge.passAfter, "Wrapped 15 deg rescue must remain published")
		assertTrue(abs(IkMath.wrapDeg(wrapLarge.psiOutDeg - (-172.0))) < 1.5, "Wrapped recovered yaw must stay near -172 deg")

		// Wrap-around small pull: -177 vs +178 -> |wrapDeg(-355)| = 5 deg < 10 deg -> BLOCKED
		val wrapSmall = runClosedFormScenario(tMean = 0.12, tHalf = 0.06, psiTrueDeg = -177.0, psiPrevDeg = 178.0)
		assertEquals(0.200, wrapSmall.schG, 1e-4)
		assertEquals(1, wrapSmall.guardRes, "Wrapped 5 deg collinear pull (-177 vs +178) MUST trigger guard")
		assertTrue(wrapSmall.sigAfter > 10.0, "Wrapped 5 deg pull must widen sig_loc > 10 deg")
		assertFalse(wrapSmall.passAfter, "Wrapped 5 deg pull must be blocked by G8")

		// End-to-end runArmControllerHmmV31 verification for 15 deg & +/-180 wrap-around
		val e2e15 = runE2eArmHmm(psiDeg = 15.0, tMean = 0.12, tHalf = 0.05, psiPrevDeg = 0.0, anchored = false, enableCh2 = false)
		assertTrue((e2e15.mask and 2) != 0, "E2E 15 deg cold rescue must remain published")
		assertTrue(abs(IkMath.wrapDeg(e2e15.psiOutDeg - 15.0)) < 1.5)

		val e2eW15 = runE2eArmHmm(psiDeg = -172.0, tMean = 0.12, tHalf = 0.05, psiPrevDeg = 173.0, anchored = false, enableCh2 = false)
		assertTrue((e2eW15.mask and 2) != 0, "E2E wrapped 15 deg rescue must remain published")
		assertTrue(abs(IkMath.wrapDeg(e2eW15.psiOutDeg - (-172.0))) < 1.5)

		val e2eW5 = runE2eArmHmm(psiDeg = -177.0, tMean = 0.12, tHalf = 0.05, psiPrevDeg = 178.0, anchored = false, enableCh2 = false)
		assertEquals(0, e2eW5.mask and 2, "E2E wrapped 5 deg collinear pull must be blocked")
	}

	@Test
	fun case4BypassFallbackResetClearingAndRoundTrip() {
		// 4a. Anchored arm bypasses guard (closed-form + E2E)
		val anch = runClosedFormScenario(tMean = 0.12, tHalf = 0.06, psiTrueDeg = 5.5, psiPrevDeg = 0.0, anchored = true)
		assertEquals(0, anch.guardRes, "Anchored arm must bypass Schur guard")
		assertTrue(anch.passAfter, "Anchored arm publication must be preserved")
		val e2eAnch = runE2eArmHmm(psiDeg = 5.5, tMean = 0.12, tHalf = 0.05, psiPrevDeg = 0.0, anchored = true, enableCh2 = false)
		assertTrue((e2eAnch.mask and 2) != 0)

		// 4b. Ch2-supported window bypasses guard (closed-form + E2E)
		val ch2 = runClosedFormScenario(tMean = 0.12, tHalf = 0.06, psiTrueDeg = 5.5, psiPrevDeg = 0.0, ch2BinsUsed = 1)
		assertEquals(0, ch2.guardRes, "Window with ch2BinsUsed >= 1 must bypass Schur guard")
		assertTrue(ch2.passAfter, "Ch2-supported publication must be preserved")
		val e2eCh2 = runE2eArmHmm(psiDeg = 5.5, tMean = 0.12, tHalf = 0.05, psiPrevDeg = 0.0, anchored = false, enableCh2 = true)
		assertTrue(e2eCh2.ch2BinsStat >= 1.0, "E2E Ch2 pass must contribute >= 1 bin, got ${e2eCh2.ch2BinsStat}")
		assertTrue((e2eCh2.mask and 2) != 0)

		// 4c. Fallback when snapArmStateFlags == 0 (closed-form + E2E)
		val fbCold = runClosedFormScenario(
			tMean = 0.12,
			tHalf = 0.06,
			psiTrueDeg = 5.5,
			useArmState = false,
			liveValid = false,
		)
		assertEquals(1, fbCold.guardRes, "Fallback with liveResult.valid=false must fire guard")
		assertFalse(fbCold.passAfter, "Fallback with liveResult.valid=false must block G8")
		val e2eFbCold = runE2eArmHmm(
			psiDeg = 5.5,
			tMean = 0.12,
			tHalf = 0.05,
			useArmState = false,
			liveValid = false,
		)
		assertEquals(0, e2eFbCold.mask and 2)

		val fbObs = runClosedFormScenario(
			tMean = 0.12,
			tHalf = 0.06,
			psiTrueDeg = 5.5,
			useArmState = false,
			liveValid = true,
			liveRc = 0,
			liveObsState = BackgroundReferenceEstimator.OBS_OBSERVED,
			liveArmMask = 2,
			livePsiDeg = 0.0,
		)
		assertEquals(0, fbObs.guardRes, "Fallback with valid matching-rc observable liveResult must NOT block")
		assertTrue(fbObs.passAfter, "Fallback anchored by liveResult must preserve publication")
		val e2eFbObs = runE2eArmHmm(
			psiDeg = 5.5,
			tMean = 0.12,
			tHalf = 0.05,
			useArmState = false,
			liveValid = true,
			liveRc = 1,
			liveArmMask = 2,
			livePsiDeg = 0.0,
		)
		assertTrue((e2eFbObs.mask and 2) != 0)

		val fbStaleRc = runClosedFormScenario(
			tMean = 0.12,
			tHalf = 0.06,
			psiTrueDeg = 5.5,
			useArmState = false,
			liveValid = true,
			liveRc = 1,
			liveObsState = BackgroundReferenceEstimator.OBS_OBSERVED,
			liveArmMask = 2,
			livePsiDeg = 0.0,
		)
		assertEquals(1, fbStaleRc.guardRes, "Fallback with stale liveResult.rc != segRc must treat arm as cold and block")
		assertFalse(fbStaleRc.passAfter, "Stale-rc fallback must block G8")
		val e2eFbStale = runE2eArmHmm(
			psiDeg = 5.5,
			tMean = 0.12,
			tHalf = 0.05,
			useArmState = false,
			liveValid = true,
			liveRc = 0,
			liveArmMask = 2,
			livePsiDeg = 0.0,
		)
		assertEquals(0, e2eFbStale.mask and 2, "E2E stale-rc fallback must block G8")

		// 4d. EtalonReplayRunner reflection compatibility: 2-arg setAppliedArmHeading(double, double) preserved
		val m = BackgroundReferenceEstimator::class.java.getMethod(
			"setAppliedArmHeading",
			Double::class.javaPrimitiveType,
			Double::class.javaPrimitiveType,
		)
		assertNotNull(m, "2-arg setAppliedArmHeading(double, double) must remain intact for EtalonReplayRunner reflection")

		// 4e. setAppliedArmState round-trip & clearAppliedArmState across all reset/disable paths (P2-2)
		val bg = BackgroundReferenceEstimator()
		val outDeg = DoubleArray(2)
		assertEquals(0, bg.getAppliedArmStateForTest(outDeg), "Fresh estimator must start with arm state flags == 0")
		bg.setAppliedArmState(-12.5, 7.25, leftAnchored = true, rightAnchored = false)
		assertEquals(5, bg.getAppliedArmStateForTest(outDeg), "Flags must have VALID(4) | LEFT_ANCH(1) = 5")
		assertEquals(-12.5, outDeg[0], 1e-4)
		assertEquals(7.25, outDeg[1], 1e-4)

		bg.onYawReset()
		assertEquals(0, bg.getAppliedArmStateForTest(outDeg), "onYawReset must clear appliedArmStateFlags")
		assertEquals(0.0, outDeg[0], 1e-6)
		assertEquals(0.0, outDeg[1], 1e-6)

		bg.setAppliedArmState(3.75, -8.5, leftAnchored = false, rightAnchored = true)
		assertEquals(6, bg.getAppliedArmStateForTest(outDeg), "Flags must have VALID(4) | RIGHT_ANCH(2) = 6")
		bg.onMountingReset(yawResetIncluded = true)
		assertEquals(0, bg.getAppliedArmStateForTest(outDeg), "onMountingReset(true) must clear appliedArmStateFlags")

		bg.setAppliedArmState(1.0, 2.0, leftAnchored = true, rightAnchored = true)
		bg.onMountingReset(yawResetIncluded = false)
		assertEquals(0, bg.getAppliedArmStateForTest(outDeg), "onMountingReset(false) must clear appliedArmStateFlags")

		bg.setAppliedArmState(1.0, 2.0, leftAnchored = true, rightAnchored = true)
		bg.onFullReset()
		assertEquals(0, bg.getAppliedArmStateForTest(outDeg), "onFullReset must clear appliedArmStateFlags")

		bg.setAppliedArmState(1.0, 2.0, leftAnchored = true, rightAnchored = true)
		bg.releaseBuffers()
		assertEquals(0, bg.getAppliedArmStateForTest(outDeg), "releaseBuffers must clear appliedArmStateFlags")

		val ah = AutoHeadingRecovery(OnlineTrackerPositionEstimator())
		ah.backgroundRefEstimator = bg
		bg.setAppliedArmState(4.0, -6.0, leftAnchored = true, rightAnchored = true)
		ah.setEnabledState(false)
		assertEquals(0, bg.getAppliedArmStateForTest(outDeg), "AutoHeadingRecovery.setEnabledState(false) must clear appliedArmStateFlags")
	}
}

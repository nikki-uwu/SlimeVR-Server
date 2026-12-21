package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.MAX_BODY_SLOTS
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_CHEST
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_HIP
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_L_FOOT
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_L_SH
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_L_TH
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_R_FOOT
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_R_SH
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_R_TH
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_WAIST
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SolveConfig
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.StandAnchorInput
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.StandAnchorResult
import io.github.axisangles.ktmath.Quaternion
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin

/**
 * Tier 1 unit tests for Unified v5 Physics:
 * - Piece 2 (#3 whole-body bout gate): time-gap-aware Bartlett lag-1/2 ACF, Wilson-Hilferty chi2(0.999),
 *   deep-bow guard, >= 2 clean bouts / maxDepth >= 0.40 guard, and end-to-end synthetic injected-corrupt-bout solve
 * - #7 calibrated bone-length locking: freeze only g < NUM_BONES (0..12) while leaving floor free
 *
 * Tier: Tier 1 (parallel-safe, no shared mutable state).
 * Headroom budget: 1 core, < 64 MB RAM.
 */
class UnifiedV5PhysicsTest {

	private fun eye3(): DoubleArray = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

	private fun rotXMat3(rad: Double): DoubleArray {
		val c = cos(rad)
		val s = sin(rad)
		return doubleArrayOf(
			1.0, 0.0, 0.0,
			0.0, c, -s,
			0.0, s, c,
		)
	}

	private fun makeSyntheticSolveInputs(
		includeWaist: Boolean,
		includeFeet: Boolean,
		nLower: Int = 60,
		nSvf: Int = 36,
		nHead: Int = 24,
		corruptLowerBout: Int = -1,
		deepBowBout: Int = -1,
	): SyntheticSolveBundle {
		val trueHead = 0.10
		val trueNeck = 0.08
		val trueUc = 0.18
		val trueCh = 0.18
		val trueWa = 0.21
		val trueHp = 0.04
		val trueW = 0.26
		val trueTh = 0.41
		val trueTi = 0.49
		val trueAnk = 0.06
		val trueEye = trueNeck + trueUc + trueCh + trueWa + trueHp + trueTh + trueTi + trueAnk
		val trueFloor = 0.0
		val yStandHmd = trueFloor + trueEye

		val activeSlots = when {
			includeWaist && includeFeet -> intArrayOf(SLOT_HIP, SLOT_WAIST, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH, SLOT_L_FOOT, SLOT_R_FOOT)
			includeWaist -> intArrayOf(SLOT_HIP, SLOT_WAIST, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH)
			includeFeet -> intArrayOf(SLOT_HIP, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH, SLOT_L_FOOT, SLOT_R_FOOT)
			else -> intArrayOf(SLOT_HIP, SLOT_CHEST, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH)
		}
		val slotIsImu = BooleanArray(MAX_BODY_SLOTS) { true }
		val slotHasAccel = BooleanArray(MAX_BODY_SLOTS) { true }
		val quar = BooleanArray(MAX_BODY_SLOTS)
		val rRaw0 = Array(MAX_BODY_SLOTS) { eye3() }
		val stand = StandAnchorResult(
			i0 = 0,
			t0Sec = 0.0,
			yStandHmd = yStandHmd,
			yHighP95 = yStandHmd,
			rHmd0 = eye3(),
			psiHmd0 = 0.0,
			rRaw0 = rRaw0,
		)
		val standInput = StandAnchorInput(
			hasExplicitStandWindow = true,
			qRawStand = Array(MAX_BODY_SLOTS) { Quaternion.IDENTITY },
			hmdYawStandRad = 0.0,
			yStandM = yStandHmd,
		)

		val durSec = 60.0
		val lowerT = DoubleArray(nLower) { m -> durSec * (m + 0.5) / nLower }
		val lowerW = DoubleArray(nLower) { 1.0 }
		val lowerSpL = DoubleArray(nLower) { 1.0 }
		val lowerSpR = DoubleArray(nLower) { 1.0 }
		val footQL = DoubleArray(nLower - 1) { 1e-4 }
		val footQR = DoubleArray(nLower - 1) { 1e-4 }
		val pHmdLower = DoubleArray(nLower * 3)
		val rHmdLower = DoubleArray(nLower * 9)
		val rtLower = Array<DoubleArray?>(MAX_BODY_SLOTS) { null }
		val wLower = Array<DoubleArray?>(MAX_BODY_SLOTS) { null }
		for (sl in activeSlots) {
			rtLower[sl] = DoubleArray(nLower * 9)
			wLower[sl] = DoubleArray(nLower * 3)
		}
		val nBouts = 6
		for (m in 0 until nLower) {
			val b = (m * nBouts) / nLower
			val uInBout = ((m.toDouble() + 0.5) / nLower * nBouts) - b.toDouble()
			val squatPhase = sin(PI * uInBout)
			val isDeepBow = (b == deepBowBout)
			// Normal squats ~0.35 m depth, moderate knee flexion; deep bow folds forward ~0.72 m & 72 deg chest tilt
			val kneeAng = if (isDeepBow) 0.55 * squatPhase else 0.75 * squatPhase
			val thAng = -kneeAng
			val shAng = +kneeAng
			val torsoAng = if (isDeepBow) 1.26 * squatPhase else 0.25 * squatPhase
			val rHp = rotXMat3(0.0)
			val rWa = rotXMat3(0.5 * torsoAng)
			val rCh = rotXMat3(torsoAng)
			val rTh = rotXMat3(thAng)
			val rSh = rotXMat3(shAng)
			val rFt = eye3()
			val rHd = rotXMat3(0.0)
			// Exact forward kinematics from planted ankle (0, trueAnk, 0) up to HMD
			val pHipY = trueFloor + trueAnk + trueTi * rSh[4] + trueTh * rTh[4]
			val pHipZ = trueTi * rSh[7] + trueTh * rTh[7]
			val pNeckY = pHipY + trueHp * rHp[4] + trueWa * rWa[4] + (trueUc + trueCh) * rCh[4]
			val pNeckZ = pHipZ + trueHp * rHp[7] + trueWa * rWa[7] + (trueUc + trueCh) * rCh[7]
			var hmdX = 0.0
			var hmdY = pNeckY + trueNeck * rHd[4] - trueHead * rHd[5]
			var hmdZ = pNeckZ + trueNeck * rHd[7] - trueHead * rHd[8]
			if (b == corruptLowerBout) {
				// Inject huge slip/tracking burst inside 1 bout ONLY
				val burst = 0.28 * sin(PI * uInBout)
				hmdX += burst
				hmdY += 0.22 * burst
				hmdZ += 0.18 * burst
			}
			pHmdLower[m * 3 + 0] = hmdX
			pHmdLower[m * 3 + 1] = hmdY
			pHmdLower[m * 3 + 2] = hmdZ
			System.arraycopy(rHd, 0, rHmdLower, m * 9, 9)
			System.arraycopy(rHp, 0, rtLower[SLOT_HIP]!!, m * 9, 9)
			System.arraycopy(rCh, 0, rtLower[SLOT_CHEST]!!, m * 9, 9)
			System.arraycopy(rTh, 0, rtLower[SLOT_L_TH]!!, m * 9, 9)
			System.arraycopy(rTh, 0, rtLower[SLOT_R_TH]!!, m * 9, 9)
			System.arraycopy(rSh, 0, rtLower[SLOT_L_SH]!!, m * 9, 9)
			System.arraycopy(rSh, 0, rtLower[SLOT_R_SH]!!, m * 9, 9)
			if (includeWaist) System.arraycopy(rWa, 0, rtLower[SLOT_WAIST]!!, m * 9, 9)
			if (includeFeet) {
				System.arraycopy(rFt, 0, rtLower[SLOT_L_FOOT]!!, m * 9, 9)
				System.arraycopy(rFt, 0, rtLower[SLOT_R_FOOT]!!, m * 9, 9)
			}
		}

		val headT = DoubleArray(nHead) { m -> durSec * (m + 0.5) / nHead }
		val pHmdHead = DoubleArray(nHead * 3)
		val rHmdHead = DoubleArray(nHead * 9)
		for (m in 0 until nHead) {
			val yaw = 0.4 * sin(2.0 * PI * m / nHead)
			val c = cos(yaw)
			val s = sin(yaw)
			val r = doubleArrayOf(c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c)
			System.arraycopy(r, 0, rHmdHead, m * 9, 9)
			pHmdHead[m * 3 + 0] = -trueHead * r[2]
			pHmdHead[m * 3 + 1] = yStandHmd - trueHead * r[5]
			pHmdHead[m * 3 + 2] = -trueHead * r[8]
		}

		val svfT = DoubleArray(nSvf) { m -> durSec * (m + 0.5) / nSvf }
		val svfW = DoubleArray(nSvf) { 1.0 }
		val aSvf = Array<DoubleArray?>(MAX_BODY_SLOTS) { null }
		val ktSvf = Array<DoubleArray?>(MAX_BODY_SLOTS) { null }
		var validMask = 0
		for (sl in activeSlots) {
			validMask = validMask or (1 shl sl)
			aSvf[sl] = DoubleArray(nSvf * 3)
			ktSvf[sl] = DoubleArray(nSvf * 9)
		}
		val svfValid = IntArray(nSvf) { validMask }
		val svfIsWalk = BooleanArray(nSvf) { false }
		val svfSpL = FloatArray(nSvf) { 1.0f }
		val svfSpR = FloatArray(nSvf) { 1.0f }

		val coresets = ChainCoresets(
			mHead = nHead,
			headW = DoubleArray(nHead) { 1.0 },
			headEp = IntArray(nHead) { 0 },
			pHmdHead = pHmdHead,
			rHmdHead = rHmdHead,
			headTurnFrames = nHead,
			mLower = nLower,
			lowerIdx = IntArray(nLower) { it },
			lowerT = lowerT,
			lowerW = lowerW,
			lowerSpL = lowerSpL,
			lowerSpR = lowerSpR,
			footQL = footQL,
			footQR = footQR,
			pHmdLower = pHmdLower,
			rHmdLower = rHmdLower,
			vHmdLowerXZ = DoubleArray(nLower),
			vHmdLowerY = DoubleArray(nLower),
			rtLower = rtLower,
			wLower = wLower,
			squatBendFrames = nLower,
			arms = emptyList(),
			totalArmFrames = 0,
			mSvf = nSvf,
			svfT = svfT,
			svfW = svfW,
			aHmdSvf = DoubleArray(nSvf * 3),
			kHmdSvf = DoubleArray(nSvf * 9),
			aSvf = aSvf,
			ktSvf = ktSvf,
			svfValid = svfValid,
			svfIsWalk = svfIsWalk,
			svfSpL = svfSpL,
			svfSpR = svfSpR,
			peakTiltDeg = DoubleArray(MAX_BODY_SLOTS) { 35.0 },
			planarity = DoubleArray(MAX_BODY_SLOTS) { 0.9 },
			tiltSignCancelled = BooleanArray(MAX_BODY_SLOTS),
			walkFwdSamples = 0,
			headT = headT,
		)
		val s1Init = S1InitResult(
			psiBody0 = 0.0,
			phiInit = DoubleArray(MAX_BODY_SLOTS),
			dyInit = DoubleArray(MAX_BODY_SLOTS),
			lowerDamperGain = DoubleArray(nLower) { 0.0 },
		)
		val config = SolveConfig(
			fixedBoneLengths = false,
			yFloorHintM = trueFloor,
			initialBoneLengthsM = doubleArrayOf(0.10, 0.08, 0.18, 0.18, 0.21, 0.04, 0.41, 0.49, 0.26, 0.35, 0.08, 0.30, 0.28),
			standAnchor = standInput,
		)
		return SyntheticSolveBundle(activeSlots, slotIsImu, slotHasAccel, quar, durSec, stand, coresets, s1Init, config, trueEye, trueFloor)
	}

	private class SyntheticSolveBundle(
		val activeSlots: IntArray,
		val slotIsImu: BooleanArray,
		val slotHasAccel: BooleanArray,
		val quar: BooleanArray,
		val durSec: Double,
		val stand: StandAnchorResult,
		val coresets: ChainCoresets,
		val s1Init: S1InitResult,
		val config: SolveConfig,
		val trueEyeM: Double,
		val trueFloorM: Double,
	)

	@Test
	fun testBoutGapAwareBartlettAndDeepBowGuard() {
		// Time-gap Bartlett test: two same-sign blocks [2, 2, 2, -2, -2, -2] separated by a 10 s gap inflate lag-1 ACF without bridging the gap
		val tSec = doubleArrayOf(0.0, 0.1, 0.2, 10.0, 10.1, 10.2)
		val boutIds = IntArray(6) { 0 }
		val offsets = IntArray(6) { it }
		val res = doubleArrayOf(2.0, 2.0, 2.0, -2.0, -2.0, -2.0)
		val sc = scoreBoutGroupFromSamples("TEST", false, true, false, -1, -1, 1, boutIds, tSec, res, offsets, 1, null)
		assertTrue(sc.gAc[0] > 2.8, "Consecutive same-sign samples within 2.5*medianDt must inflate gAc, got ${sc.gAc[0]}")
		assertTrue(sc.chi2CritNorm[0] > computeWilsonHilfertyChi2Norm(6.0), "Autocorrelation must widen Wilson-Hilferty critical threshold")

		// Deep-bow guard: bout 2 is deep bow (depth=0.72 m) with elevated LOWER residual only -> protected!
		val rms = doubleArrayOf(0.5, 0.5, 4.5, 0.5, 0.5, 0.5)
		val tStat = DoubleArray(6) { rms[it] * rms[it] }
		val crit = DoubleArray(6) { 1.8 }
		val z = DoubleArray(6) { (rms[it] - 0.5) / 0.25 }
		val gFloor = V5BoutGroupScore("LOWER", true, false, false, -1, -1, rms, tStat, crit, DoubleArray(6) { 20.0 }, DoubleArray(6) { 1.0 }, BooleanArray(6) { true }, z, 0.5, 0.0)
		val gClean = V5BoutGroupScore("SVF_0_2", false, true, false, -1, 0, DoubleArray(6) { 0.5 }, DoubleArray(6) { 0.25 }, crit, DoubleArray(6) { 20.0 }, DoubleArray(6) { 1.0 }, BooleanArray(6) { true }, DoubleArray(6), 0.5, 0.0)
		val depth = doubleArrayOf(0.35, 0.35, 0.72, 0.35, 0.35, 0.35)
		val tilt = doubleArrayOf(20.0, 20.0, 72.0, 20.0, 20.0, 20.0)
		val decProt = selectBoutRejections(listOf(gFloor, gClean), 6, depth, tilt)
		assertTrue(decProt.deepBowProtected[2])
		assertEquals(0, decProt.totalRejectedPairs, "Deep-bow bout must be protected from floor-only rejection")

		// Catastrophic non-floor SVF failure on same deep-bow bout:
		// (a) When bout 2 is the ONLY bout with depth >= 0.40 m, SVF is dropped while LOWER stays protected by Guard 2.
		val rmsCat = doubleArrayOf(0.5, 0.5, 6.0, 0.5, 0.5, 0.5)
		val tCat = DoubleArray(6) { rmsCat[it] * rmsCat[it] }
		val zCat = DoubleArray(6) { (rmsCat[it] - 0.5) / 0.25 }
		val gCat = V5BoutGroupScore("SVF_0_2", false, true, false, -1, 0, rmsCat, tCat, crit, DoubleArray(6) { 20.0 }, DoubleArray(6) { 1.0 }, BooleanArray(6) { true }, zCat, 0.5, 0.0)
		val decOnlyDeep = selectBoutRejections(listOf(gFloor, gCat), 6, depth, tilt)
		assertTrue(decOnlyDeep.rejected[1][2])
		assertFalse(decOnlyDeep.rejected[0][2], "Guard 2 must keep the only bout with maxDepth >= 0.40 m for LOWER")

		// (b) When another bout also has depth >= 0.40 m, catastrophic non-floor failure drops BOTH SVF and LOWER.
		val depth2 = doubleArrayOf(0.35, 0.50, 0.72, 0.35, 0.35, 0.35)
		val decOver = selectBoutRejections(listOf(gFloor, gCat), 6, depth2, tilt)
		assertTrue(decOver.rejected[1][2])
		assertTrue(decOver.rejected[0][2])

		// Guard: never drop below 2 clean bouts
		val rmsSmall = doubleArrayOf(0.5, 0.5, 5.0)
		val gSmall = V5BoutGroupScore("LOWER", true, false, false, -1, -1, rmsSmall, DoubleArray(3) { rmsSmall[it] * rmsSmall[it] }, DoubleArray(3) { 1.8 }, DoubleArray(3) { 20.0 }, DoubleArray(3) { 1.0 }, BooleanArray(3) { true }, DoubleArray(3) { (rmsSmall[it] - 0.5) / 0.25 }, 0.5, 0.0)
		val decMin = selectBoutRejections(listOf(gSmall), 3, doubleArrayOf(0.2, 0.2, 0.2), DoubleArray(3))
		assertEquals(1, decMin.totalRejectedPairs)
		assertTrue(decMin.rejected[0][2])
	}

	@Test
	fun testSyntheticInjectedCorruptBoutEndToEnd() {
		// 1. Clean capture with 1 deep-bow bout: unconditional wholeBodyBout must leave it untouched
		val cleanDeep = makeSyntheticSolveInputs(includeWaist = false, includeFeet = false, corruptLowerBout = -1, deepBowBout = 3)
		val cleanRes = UnifiedCalibrationSolver.solveUnifiedMap(
			cleanDeep.activeSlots, cleanDeep.slotIsImu, cleanDeep.slotHasAccel, cleanDeep.quar, 0,
			cleanDeep.durSec, 0.0, cleanDeep.durSec, DoubleArray(0), cleanDeep.stand, cleanDeep.coresets, cleanDeep.s1Init, cleanDeep.config,
		)
		assertNull(cleanRes.ctx.v5Bout, "Clean capture with deep-bow bout must have 0 rejected bouts")

		// 2. Injected-corrupt-bout capture: 1 corrupted bout (+28 cm slip burst)
		val corr = makeSyntheticSolveInputs(includeWaist = false, includeFeet = false, corruptLowerBout = 2)
		val preCtx = UnifiedCalibrationSolver.buildMapSolveContext(
			corr.activeSlots, corr.slotIsImu, corr.slotHasAccel, corr.quar, 0,
			corr.durSec, 0.0, corr.durSec, DoubleArray(0), corr.stand, corr.coresets, corr.s1Init, corr.config,
		)
		val preBout = UnifiedCalibrationSolver.runStage3FloorFree(preCtx)
		val postBout = UnifiedCalibrationSolver.runV5WholeBodyBoutGate(preCtx, preBout)
		val onBundle = UnifiedCalibrationSolver.solveUnifiedMap(
			corr.activeSlots, corr.slotIsImu, corr.slotHasAccel, corr.quar, 0,
			corr.durSec, 0.0, corr.durSec, DoubleArray(0), corr.stand, corr.coresets, corr.s1Init, corr.config,
		)
		val offFlErr = abs(preBout.rawFloorOffsetM)
		val onFlErr = abs(postBout.rawFloorOffsetM)
		val offEyeErr = abs(preBout.xOpt[1] + preBout.xOpt[2] + preBout.xOpt[4] + preBout.xOpt[6] + preBout.xOpt[7] + preBout.xOpt[8] - corr.trueEyeM)
		val onEyeErr = abs(postBout.xOpt[1] + postBout.xOpt[2] + postBout.xOpt[4] + postBout.xOpt[6] + postBout.xOpt[7] + postBout.xOpt[8] - corr.trueEyeM)
		assertNotNull(onBundle.ctx.v5Bout, "Corrupted bout must be rejected by wholeBodyBout gate")
		val mask = onBundle.ctx.v5Bout!!.lowerOk
		assertEquals(60, mask.size, "Expected 60 lower samples in synthetic bout fixture")
		assertTrue((20..29).all { !mask[it] }, "Corrupted bout 2 (m=20..29) must be masked out")
		assertTrue(((0..19) + (30..59)).all { mask[it] }, "Clean bouts must remain unmasked")
		assertTrue(onFlErr < offFlErr, "Rejected bout must reduce floor error (off=$offFlErr -> on=$onFlErr)")
		assertTrue(onEyeErr <= offEyeErr + 1e-4, "Rejected bout must improve or preserve eyeHeight error (off=$offEyeErr -> on=$onEyeErr)")

		// 3. Foot-tracker topology (includeFeet=true) guards perLegLenL stride inside runV5WholeBodyBoutGate (B1)
		val corrFeet = makeSyntheticSolveInputs(includeWaist = false, includeFeet = true, corruptLowerBout = 2)
		val feetPreCtx = UnifiedCalibrationSolver.buildMapSolveContext(
			corrFeet.activeSlots, corrFeet.slotIsImu, corrFeet.slotHasAccel, corrFeet.quar, 0,
			corrFeet.durSec, 0.0, corrFeet.durSec, DoubleArray(0), corrFeet.stand, corrFeet.coresets, corrFeet.s1Init, corrFeet.config,
		)
		val feetPreBout = UnifiedCalibrationSolver.runStage3FloorFree(feetPreCtx)
		val feetPostBout = UnifiedCalibrationSolver.runV5WholeBodyBoutGate(feetPreCtx, feetPreBout)
		val feetOffFlErr = abs(feetPreBout.rawFloorOffsetM)
		val feetOnFlErr = abs(feetPostBout.rawFloorOffsetM)
		val feetOffEyeErr = abs(feetPreBout.xOpt[1] + feetPreBout.xOpt[2] + feetPreBout.xOpt[4] + feetPreBout.xOpt[6] + feetPreBout.xOpt[7] + feetPreBout.xOpt[8] - corrFeet.trueEyeM)
		val feetOnEyeErr = abs(feetPostBout.xOpt[1] + feetPostBout.xOpt[2] + feetPostBout.xOpt[4] + feetPostBout.xOpt[6] + feetPostBout.xOpt[7] + feetPostBout.xOpt[8] - corrFeet.trueEyeM)
		val feetOn = UnifiedCalibrationSolver.solveUnifiedMap(
			corrFeet.activeSlots, corrFeet.slotIsImu, corrFeet.slotHasAccel, corrFeet.quar, 0,
			corrFeet.durSec, 0.0, corrFeet.durSec, DoubleArray(0), corrFeet.stand, corrFeet.coresets, corrFeet.s1Init, corrFeet.config,
		)
		assertNotNull(feetOn.ctx.v5Bout, "Corrupted LOWER bout with feet must be rejected cleanly")
		val feetMask = feetOn.ctx.v5Bout!!.lowerOk
		assertEquals(60, feetMask.size, "Expected 60 lower samples in foot-tracker fixture")
		assertTrue((20..29).all { !feetMask[it] }, "Corrupted bout 2 (m=20..29) with feet must be masked out")
		assertTrue(((0..19) + (30..59)).all { feetMask[it] }, "Clean bouts with feet must remain unmasked")
		assertTrue(feetOnFlErr < feetOffFlErr, "Rejected bout with feet must reduce floor error (off=$feetOffFlErr -> on=$feetOnFlErr)")
		assertTrue(feetOnEyeErr <= feetOffEyeErr + 1e-4, "Rejected bout with feet must improve or preserve eyeHeight error (off=$feetOffEyeErr -> on=$feetOnEyeErr)")
	}

	@Test
	fun testLockCalBonesFreezesOnlyBoneLengths() {
		// Verify calibrated bone locking freezes only g < NUM_BONES (0..12) while leaving floor free.
		val s = makeSyntheticSolveInputs(includeWaist = false, includeFeet = false)
		val calBones = doubleArrayOf(0.11, 0.085, 0.19, 0.19, 0.20, 0.04, 0.42, 0.50, 0.26, 0.35, 0.08, 0.31, 0.29)
		val perturbedFloorHint = 0.25
		val cfg = s.config.copy(
			fixedBoneLengths = true,
			yFloorHintM = perturbedFloorHint,
			initialBoneLengthsM = calBones,
			priorStatus = PhysicsProportionsCalibrator.ProportionsStatus.CALIBRATED,
		)
		val locked = UnifiedCalibrationSolver.solveUnifiedMap(
			s.activeSlots, s.slotIsImu, s.slotHasAccel, s.quar, 0,
			s.durSec, 0.0, s.durSec, DoubleArray(0), s.stand, s.coresets, s.s1Init, cfg,
		)
		val refInt = UnifiedCalibrationSolver.slimevrBonesToInternal(calBones)
		for (g in 0 until UnifiedCalibrationSolver.NUM_BONES) {
			assertEquals(refInt[g], locked.stage3.xOpt[g], 1e-9, "Bone param $g must stay locked")
		}
		val lockedFloor = locked.stage3.xOpt[locked.ctx.layout.idxFloor]
		assertTrue(lockedFloor.isFinite(), "Floor param must remain finite and free")
		assertTrue(
			abs(lockedFloor - perturbedFloorHint) > 0.10,
			"Floor param must optimize away from perturbed hint $perturbedFloorHint m, got $lockedFloor m",
		)
	}
}

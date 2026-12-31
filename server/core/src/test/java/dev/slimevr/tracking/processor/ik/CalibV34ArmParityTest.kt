package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_ARM_1_5HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_BODY_3_5HZ
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BAND_GEOM
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_HEAD
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_HIP
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_HIPS_WIDTH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_LOWER_ARM
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_LOWER_LEG
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_NECK
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_SHOULDERS_DISTANCE
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_SHOULDERS_WIDTH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_UPPER_ARM
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_UPPER_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_UPPER_LEG
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.BONE_WAIST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.DT_GRID
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_CHUNK_OK
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_DERIV_OBS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_FILT_OK
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_OBSERVED
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_HIP
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_SH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_TH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_NAMES
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_SH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_TH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_WAIST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_BANDS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_BONES
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_IMU
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_SENSORS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_SUBSYS
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SENSOR_NAMES
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SUBSYS_ARM_L
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SUBSYS_ARM_R
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_HEAD
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_HIP
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_L_CTRL
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_L_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_R_CTRL
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_R_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_WAIST
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Isolated golden parity & invariant tests for Brick 4A ([CalibV34ArmSolver]):
 * - Loads frozen Python v3.4 `r1_r4.*`, `r5.*`, `r6.*`, and `r8_pre.*` directly from
 *   [CalibV34GoldenCase] with zero dependency on Bricks 1, 2, or 3B.
 * - Verifies `005400_fts` and `005400_am` R9 parity + `evalArmStatsForR11`.
 * - Verifies Invariant #8 (`lb`/`ub` active-set symmetry + `X -> -X` mirror symmetry).
 * - Verifies Invariant #14 (`> 150 s` `spline_t0` `ARM_CHA` Fisher drift gate).
 * - Verifies v4.1 unlocked `k_sta` bounds `[0.65, 1.15]` and `lockBones -> kSta = 1.0` with active drift knots.
 * - Verifies v4.1 `shoulderEvidence`, `shouldersWidthSource`, and `shouldersWidthStatus` parity.
 *
 * Execution tier: Tier 1 (pure unit/golden-parity suite, parallel-safe, zero shared mutable state).
 * Headroom budget: 1 thread, <= 128 MiB transient heap, < 10 s runtime.
 */
class CalibV34ArmParityTest {

	companion object {
		private const val DEG_TO_RAD: Double = PI / 180.0
		private const val RAD_TO_DEG: Double = 180.0 / PI

		private val ARM_REQUIRED_SENSORS: IntArray = intArrayOf(
			S_HEAD,
			S_L_CTRL,
			S_R_CTRL,
			S_CHEST,
			S_WAIST,
			S_HIP,
			S_L_UA,
			S_R_UA,
		)

		private val ARM_BAND_SENSORS: IntArray = intArrayOf(
			S_HEAD,
			S_L_CTRL,
			S_R_CTRL,
			S_CHEST,
			S_L_UA,
			S_R_UA,
		)

		private val BODY_ACTIVE_IMUS: IntArray = intArrayOf(
			IMU_CHEST,
			IMU_WAIST,
			IMU_HIP,
			IMU_L_TH,
			IMU_R_TH,
			IMU_L_SH,
			IMU_R_SH,
		)
	}

	private class ArmTestInput(
		val precond: CalibV34PrecondResult,
		val armBand: CalibV34BandCopy,
		val polarity: CalibV34PolarityResult,
		val regimes: CalibV34RegimesResult,
		val balance: CalibV34BalanceResult,
		val r8: CalibV34BodyResult,
		val config: CalibV34Config,
	)

	// -----------------------------------------------------------------------
	// 1. Isolated Golden Parity: 005400_fts & 005400_am
	// -----------------------------------------------------------------------
	@Test
	fun testGolden005400FtsArmParity() {
		val g = CalibV34GoldenCase.open("005400_fts")
		val inp = loadGoldenArmInput(arraysCase = g, stageCase = g, loadCalibratedBones = false)
		val out = CalibV34ArmSolver.runArmsSolve(
			precond = inp.precond,
			polarity = inp.polarity,
			regimes = inp.regimes,
			balance = inp.balance,
			r8 = inp.r8,
			armBand = inp.armBand,
			config = inp.config,
		)

		val l = out.left
		val se = out.shoulderEvidence
		val ftsDiag = "phi=${l.phiRad} dy=${l.dyRad} dx=${l.dxRad} dz=${l.dzRad} " +
			"lUa=${l.lUaM} kSta=${l.kSta} wSh=${l.shouldersWidthM} dSh=${l.shouldersDistanceM} " +
			"bilatW=${se?.bilateralWidth?.widthM} lUaObsL=${se?.lUaObsL?.lUaM} scurve=${se?.scurveObsValid} " +
			"wShSrc=${l.shouldersWidthSource} c1c=${l.c1cCalmHangUsed} ctrlFlag=${l.ctrlFaultFlagged}"
		assertArmMatchesGolden("005400_fts [$ftsDiag]", g, "L_UA", out.left)
		assertArmMatchesGolden("005400_fts", g, "R_UA", out.right)

		// Verify v4.1 shoulder evidence and width metadata
		val refWSrc = g.strOrNull("r9_pre.shoulders_width_source")
		val refWStatus = g.strOrNull("r9_pre.shoulders_width_status")
		if (refWSrc != null) {
			assertEquals(refWSrc, out.shouldersWidthSource, "005400_fts shouldersWidthSource mismatch")
		}
		if (refWStatus != null) {
			assertEquals(refWStatus, out.shouldersWidthStatus, "005400_fts shouldersWidthStatus mismatch")
		}
		val refSeAvail = g.strOrNull("r9_pre.shoulder_evidence.available")
		if (refSeAvail != null && refSeAvail.equals("true", ignoreCase = true)) {
			val se = out.shoulderEvidence
			assertNotNull(se, "005400_fts expected non-null shoulderEvidence")
			assertTrue(se!!.available, "005400_fts expected shoulderEvidence.available=true")
			val refBwM = g.strOrNull("r9_pre.shoulder_evidence.bilateral_width.width_m")?.toDoubleOrNull()
			if (refBwM != null) {
				assertNotNull(se.bilateralWidth, "005400_fts expected bilateralWidth")
				assertEquals(refBwM, se.bilateralWidth!!.widthM, 0.005, "005400_fts bilateralWidth.widthM")
			}
			val refLUaL = g.strOrNull("r9_pre.shoulder_evidence.l_ua_obs.L.l_ua_m")?.toDoubleOrNull()
			if (refLUaL != null) {
				assertNotNull(se.lUaObsL, "005400_fts expected lUaObsL")
				assertEquals(refLUaL, se.lUaObsL!!.lUaM, 0.005, "005400_fts lUaObsL.lUaM")
			}
			val refLUaR = g.strOrNull("r9_pre.shoulder_evidence.l_ua_obs.R.l_ua_m")?.toDoubleOrNull()
			if (refLUaR != null) {
				assertNotNull(se.lUaObsR, "005400_fts expected lUaObsR")
				assertEquals(refLUaR, se.lUaObsR!!.lUaM, 0.005, "005400_fts lUaObsR.lUaM")
			}
			val refScAvail = g.strOrNull("r9_pre.shoulder_evidence.scurve_obs.available")
			if (refScAvail != null) {
				assertEquals(refScAvail.equals("true", ignoreCase = true), se.scurveObsValid, "005400_fts scurveObsValid")
			}
		}

		// Verify evalArmStatsForR11 sensitivity to 180-deg flip perturbation
		for (side in 0..1) {
			val arm = out.bySide(side)
			val baseStats = CalibV34ArmSolver.evalArmStatsForR11(
				inp.precond, inp.polarity, inp.regimes, inp.balance, inp.r8, inp.armBand,
				inp.config, CalibV34SegmentMask(), side, arm,
				arm.phiRad, arm.dyRad, arm.dxRad, arm.dzRad,
			)
			val flipStats = CalibV34ArmSolver.evalArmStatsForR11(
				inp.precond, inp.polarity, inp.regimes, inp.balance, inp.r8, inp.armBand,
				inp.config, CalibV34SegmentMask(), side, arm,
				IkMath.wrapRad(arm.phiRad + PI), arm.dyRad, arm.dxRad, arm.dzRad,
			)
			assertTrue(baseStats[0].isFinite() && baseStats[1] > 50.0, "baseStats invalid for side=$side")
			assertTrue(
				flipStats[0] - baseStats[0] > 100.0,
				"180-deg flip must sharply increase arm deviance for side=$side: base=${baseStats[0]}, flip=${flipStats[0]}",
			)
		}

		inp.armBand.release()
		inp.precond.release()
	}

	@Test
	fun testGolden005400AmArmParity() {
		val gArrays = CalibV34GoldenCase.open("005400_fts")
		val gAm = CalibV34GoldenCase.open("005400_am")
		val inp = loadGoldenArmInput(arraysCase = gArrays, stageCase = gAm, loadCalibratedBones = true)
		val out = CalibV34ArmSolver.runArmsSolve(
			precond = inp.precond,
			polarity = inp.polarity,
			regimes = inp.regimes,
			balance = inp.balance,
			r8 = inp.r8,
			armBand = inp.armBand,
			config = inp.config,
		)

		assertArmMatchesGolden("005400_am", gAm, "L_UA", out.left)
		assertArmMatchesGolden("005400_am", gAm, "R_UA", out.right)

		inp.armBand.release()
		inp.precond.release()
	}

	private fun assertArmMatchesGolden(
		caseLabel: String,
		g: CalibV34GoldenCase,
		slotName: String,
		arm: CalibV34ArmSingleResult,
	) {
		val pfx = "r9_pre.arm.$slotName"
		assertTrue(arm.solved, "$caseLabel $slotName expected solved=true, reason=${arm.reason}")

		val refPhi = g.dbl("$pfx.phi_rad")
		val refDy = g.dbl("$pfx.dy_rad")
		val refDx = g.dbl("$pfx.dx_rad")
		val refDz = g.dbl("$pfx.dz_rad")
		val refLUa = g.dbl("$pfx.l_ua")
		val refKSta = g.dbl("$pfx.k_sta")
		val refDCtrl = g.dblList("$pfx.d_ctrl_elbow")
		val refEl3d = g.dbl("$pfx.el3d_rms_m")

		val dPhiDeg = abs(IkMath.wrapRad(arm.phiRad - refPhi)) * RAD_TO_DEG
		val dDyDeg = abs(IkMath.wrapRad(arm.dyRad - refDy)) * RAD_TO_DEG
		val dDxDeg = abs(arm.dxRad - refDx) * RAD_TO_DEG
		val dDzDeg = abs(arm.dzRad - refDz) * RAD_TO_DEG
		val dLUaMm = abs(arm.lUaM - refLUa) * 1000.0
		val dKSta = abs(arm.kSta - refKSta)
		val dCtrlNormMm = sqrt(
			sq(arm.dCtrlElbow[0] - refDCtrl[0]) +
				sq(arm.dCtrlElbow[1] - refDCtrl[1]) +
				sq(arm.dCtrlElbow[2] - refDCtrl[2]),
		) *
			1000.0
		val dEl3dMm = abs(arm.el3dRmsM - refEl3d) * 1000.0

		assertTrue(dPhiDeg < 0.10, "$caseLabel $slotName dPhi=${"%.4f".format(dPhiDeg)} deg >= 0.10")
		assertTrue(dDyDeg < 0.10, "$caseLabel $slotName dDy=${"%.4f".format(dDyDeg)} deg >= 0.10")
		assertTrue(dDxDeg < 0.10, "$caseLabel $slotName dDx=${"%.4f".format(dDxDeg)} deg >= 0.10")
		assertTrue(dDzDeg < 0.10, "$caseLabel $slotName dDz=${"%.4f".format(dDzDeg)} deg >= 0.10")
		assertTrue(dLUaMm < 1.0, "$caseLabel $slotName dLUa=${"%.3f".format(dLUaMm)} mm >= 1.0")
		assertTrue(dKSta < 0.005, "$caseLabel $slotName dKSta=${"%.5f".format(dKSta)} >= 0.005")
		assertTrue(dCtrlNormMm < 2.0, "$caseLabel $slotName dCtrlElbow=${"%.3f".format(dCtrlNormMm)} mm >= 2.0")
		assertTrue(dEl3dMm < 1.0, "$caseLabel $slotName dEl3dRms=${"%.3f".format(dEl3dMm)} mm >= 1.0")
		val refWSh = g.strOrNull("$pfx.shoulders_width_m")?.toDoubleOrNull()
		if (refWSh != null) {
			val dWShMm = abs(arm.shouldersWidthM - refWSh) * 1000.0
			assertTrue(dWShMm < 5.0, "$caseLabel $slotName dWSh=${"%.3f".format(dWShMm)} mm >= 5.0")
		}
		assertFalse(arm.driftActive, "$caseLabel $slotName expected driftActive=false")
		assertEquals(0.0, arm.driftMaxSpanDeg, 1e-9, "$caseLabel $slotName expected driftMaxSpanDeg=0")

		assertNotNull(arm.hPoseFlat, "$caseLabel $slotName expected non-null hPoseFlat for R12")
		assertTrue(arm.hPoseFlat!!.size >= 4, "$caseLabel $slotName hPoseFlat too small")
		assertTrue(arm.localSigmaDeg.isFinite() && arm.localSigmaDeg < 18.0, "$caseLabel $slotName localSigmaDeg=${arm.localSigmaDeg}")
		assertTrue(arm.localGamma.isFinite() && arm.localGamma > 0.5, "$caseLabel $slotName localGamma=${arm.localGamma}")
		assertTrue(arm.r9ChestYawInfo.isFinite() && arm.r9ChestYawInfo >= 0.0, "$caseLabel $slotName r9ChestYawInfo=${arm.r9ChestYawInfo}")
	}

	// -----------------------------------------------------------------------
	// 2. Synthetic Invariant #8: lb/ub Active-Set Symmetry + X -> -X Mirror Symmetry
	// -----------------------------------------------------------------------
	@Test
	fun testInvariant8BoxedLmActiveSetSymmetry() {
		// Coupled 2D quadratic whose unconstrained minimum sits outside the symmetric box [-1, +1]^2:
		//   f_+(x) = 0.5 * (x - c)^T Q (x - c),  c = [+1.6, +0.35]
		//   f_-(x) = 0.5 * (x + c)^T Q (x + c),  -c = [-1.6, -0.35]
		// Starting on ub (+1.0) vs lb (-1.0) AND inside the 1e-12 boundary band (ub - 5e-13 vs lb + 5e-13)
		// catches the classic `at_ub = (x >= ub + 1e-12)` sign bug immediately.
		val q00 = 4000.0
		val q01 = 1200.0
		val q11 = 2500.0

		fun makeProblem(cx: Double, cy: Double): CalibV34ArmSolver.BoxedLmProblem = object : CalibV34ArmSolver.BoxedLmProblem {
			override val nParams: Int = 2
			override val lb: DoubleArray = doubleArrayOf(-1.0, -1.0)
			override val ub: DoubleArray = doubleArrayOf(+1.0, +1.0)
			override fun evalCost(x: DoubleArray): Double {
				val d0 = x[0] - cx
				val d1 = x[1] - cy
				return 0.5 * (q00 * d0 * d0 + 2.0 * q01 * d0 * d1 + q11 * d1 * d1)
			}
			override fun evalNormalEqs(x: DoubleArray, outH: DoubleArray, outG: DoubleArray) {
				val d0 = x[0] - cx
				val d1 = x[1] - cy
				outH[0] = q00
				outH[1] = q01
				outH[2] = q01
				outH[3] = q11
				outG[0] = q00 * d0 + q01 * d1
				outG[1] = q01 * d0 + q11 * d1
			}
		}

		val starts = arrayOf(
			doubleArrayOf(+1.0, 0.0),
			doubleArrayOf(+1.0 - 5e-13, +0.2),
			doubleArrayOf(+0.5, -0.3),
		)
		val pPlus = makeProblem(+1.6, +0.35)
		val pMinus = makeProblem(-1.6, -0.35)

		for (xStart in starts) {
			val xStartNeg = doubleArrayOf(-xStart[0], -xStart[1])
			val (xPlus, nfPlus) = CalibV34ArmSolver.runBoxedLmGeneric(pPlus, xStart, maxIter = 50, ftol = 1e-10, xtol = 1e-10)
			val (xMinus, nfMinus) = CalibV34ArmSolver.runBoxedLmGeneric(pMinus, xStartNeg, maxIter = 50, ftol = 1e-10, xtol = 1e-10)

			val symErr = max(abs(xPlus[0] + xMinus[0]), abs(xPlus[1] + xMinus[1]))
			assertTrue(symErr < 1e-12, "lb/ub active-set asymmetry symErr=$symErr (xPlus=${xPlus.contentToString()}, xMinus=${xMinus.contentToString()})")
			assertEquals(nfPlus, nfMinus, "lb/ub active-set iteration count mismatch: nfPlus=$nfPlus, nfMinus=$nfMinus")

			// Exact analytical KKT solution with x0 = +1.0 active: x1 = cy - (q01 / q11) * (1.0 - cx) = 0.638.
			// Note: r9_arms_solve.py:1437 breaks when ftol < 1e-6 && gInf < 1e-3, so with arm-solve-scale
			// curvature (q11 = 2500.0) KKT stationarity holds within gInf / q11 <= 4e-7.
			val x1Exact = 0.35 - (q01 / q11) * (1.0 - 1.6)
			assertEquals(1.0, xPlus[0], 1e-12)
			assertEquals(x1Exact, xPlus[1], 1e-6)
		}
	}

	@Test
	fun testInvariant8MirrorXSymmetry() {
		// Build a clean 20 s FTS synthetic capture with non-zero (phi, dy, dx, dz, off-axis g)
		// on the Left arm, mirror the entire world by X -> -X (swapping L <-> R), and verify
		// exact mirror symmetry to < 0.01 deg.
		val orig = buildSyntheticArmScenario(
			durationS = 20.0,
			standAnchorIdx = 1000,
			side = 0,
			phiTrueRad = -1.15,
			dyTrueRad = 0.14,
			dxTrueRad = 0.055,
			dzTrueRad = -0.075,
			totalDriftDeg = 0.0,
			lockBones = false,
		)
		val mir = mirrorScenarioX(orig)

		val outOrig = CalibV34ArmSolver.runArmsSolve(
			orig.precond,
			orig.polarity,
			orig.regimes,
			orig.balance,
			orig.r8,
			orig.armBand,
			orig.config,
		)
		val outMir = CalibV34ArmSolver.runArmsSolve(
			mir.precond,
			mir.polarity,
			mir.regimes,
			mir.balance,
			mir.r8,
			mir.armBand,
			mir.config,
		)

		val lOrig = outOrig.left
		val rMir = outMir.right
		assertTrue(lOrig.solved, "orig L_UA failed: ${lOrig.reason}")
		assertTrue(rMir.solved, "mirrored R_UA failed: ${rMir.reason}")

		val phiSymDeg = abs(IkMath.wrapRad(rMir.phiRad + lOrig.phiRad)) * RAD_TO_DEG
		val dySymDeg = abs(IkMath.wrapRad(rMir.dyRad + lOrig.dyRad)) * RAD_TO_DEG
		val dxSymDeg = abs(rMir.dxRad - lOrig.dxRad) * RAD_TO_DEG
		val dzSymDeg = abs(rMir.dzRad + lOrig.dzRad) * RAD_TO_DEG
		val lUaSymMm = abs(rMir.lUaM - lOrig.lUaM) * 1000.0
		val kStaSym = abs(rMir.kSta - lOrig.kSta)
		val gSymMm = sqrt(
			sq(rMir.dCtrlElbow[0] + lOrig.dCtrlElbow[0]) +
				sq(rMir.dCtrlElbow[1] - lOrig.dCtrlElbow[1]) +
				sq(rMir.dCtrlElbow[2] - lOrig.dCtrlElbow[2]),
		) *
			1000.0

		assertTrue(phiSymDeg < 0.01, "X->-X phi mirror error=${"%.5f".format(phiSymDeg)} deg >= 0.01")
		assertTrue(dySymDeg < 0.01, "X->-X dy mirror error=${"%.5f".format(dySymDeg)} deg >= 0.01")
		assertTrue(dxSymDeg < 0.01, "X->-X dx mirror error=${"%.5f".format(dxSymDeg)} deg >= 0.01")
		assertTrue(dzSymDeg < 0.01, "X->-X dz mirror error=${"%.5f".format(dzSymDeg)} deg >= 0.01")
		assertTrue(lUaSymMm < 0.1, "X->-X lUa mirror error=${"%.4f".format(lUaSymMm)} mm >= 0.1")
		assertTrue(kStaSym < 1e-4, "X->-X kSta mirror error=$kStaSym >= 1e-4")
		assertTrue(gSymMm < 0.1, "X->-X dCtrlElbow mirror error=${"%.4f".format(gSymMm)} mm >= 0.1")

		orig.armBand.release()
		orig.precond.release()
		mir.armBand.release()
		mir.precond.release()
	}

	// -----------------------------------------------------------------------
	// 3. Synthetic Invariant #14: > 150 s spline_t0 ARM_CHA Fisher Drift Gate
	// -----------------------------------------------------------------------
	@Test
	fun testInvariant14LongCaptureSplineT0ChaFisherDriftGate() {
		// 180 s capture (> 150 s default r9DriftShortMaxS -> spline_t0 with 6 knots)
		// Stand anchor at midpoint (90.0 s) so a 60-deg total drift (-30..+30 deg) stays
		// strictly inside the spline_t0 per-knot physical bounds at both ends.
		val phiTrue = 0.85

		// Case A: Zero injected drift -> spline_t0 Fisher gate MUST block drift to 0.0 deg
		val zeroInp = buildSyntheticArmScenario(
			durationS = 180.0,
			standAnchorIdx = 9000,
			side = 0,
			phiTrueRad = phiTrue,
			dyTrueRad = 0.05,
			dxTrueRad = 0.02,
			dzTrueRad = -0.02,
			totalDriftDeg = 0.0,
			lockBones = true,
		)
		val zeroOut = CalibV34ArmSolver.runArmsSolve(
			zeroInp.precond,
			zeroInp.polarity,
			zeroInp.regimes,
			zeroInp.balance,
			zeroInp.r8,
			zeroInp.armBand,
			zeroInp.config,
		).left

		assertTrue(zeroOut.solved, "zero-drift 180 s solve failed: ${zeroOut.reason}")
		assertEquals("spline_t0", zeroOut.driftMode, "180 s capture must select spline_t0")
		assertTrue(zeroOut.knotT.size >= 5, "180 s capture must build duration-scaled knots, got ${zeroOut.knotT.size}")
		assertTrue(zeroOut.chaFisherRatio >= 2.0, "expected strong ARM_CHA Fisher ratio >= 2.0, got ${zeroOut.chaFisherRatio}")
		assertFalse(zeroOut.driftActive, "zero-drift 180 s capture must be blocked by ARM_CHA Fisher gate")
		assertEquals(0.0, zeroOut.driftMaxSpanDeg, 1e-9, "blocked zero-drift must report 0.0 deg span")
		val zeroPhiErrDeg = abs(IkMath.wrapRad(zeroOut.phiRad - phiTrue)) * RAD_TO_DEG
		assertTrue(zeroPhiErrDeg < 0.5, "zero-drift phi error=${"%.3f".format(zeroPhiErrDeg)} deg >= 0.5")

		zeroInp.armBand.release()
		zeroInp.precond.release()

		// Case B: Injected 60-deg drift (-30 deg at t=0 -> +30 deg at t=180 s) -> MUST unlock!
		val driftInp = buildSyntheticArmScenario(
			durationS = 180.0,
			standAnchorIdx = 9000,
			side = 0,
			phiTrueRad = phiTrue,
			dyTrueRad = 0.05,
			dxTrueRad = 0.02,
			dzTrueRad = -0.02,
			totalDriftDeg = 60.0,
			lockBones = true,
		)
		val driftOut = CalibV34ArmSolver.runArmsSolve(
			driftInp.precond,
			driftInp.polarity,
			driftInp.regimes,
			driftInp.balance,
			driftInp.r8,
			driftInp.armBand,
			driftInp.config,
		).left

		assertTrue(driftOut.solved, "60-deg drift 180 s solve failed: ${driftOut.reason}")
		assertEquals("spline_t0", driftOut.driftMode, "180 s drift capture must select spline_t0")
		assertTrue(driftOut.driftActive, "injected 60-deg drift must unlock ARM_CHA Fisher gate (FR=${driftOut.chaFisherRatio}, dC=${driftOut.chaDc})")
		assertTrue(driftOut.chaFisherRatio >= 2.0, "expected FR >= 2.0, got ${driftOut.chaFisherRatio}")
		assertTrue(driftOut.chaDc >= 1.5, "expected cha_dC >= 1.5, got ${driftOut.chaDc}")
		assertTrue(
			driftOut.driftMaxSpanDeg in 45.0..75.0,
			"expected recovered drift span near 60 deg (45..75), got ${"%.2f".format(driftOut.driftMaxSpanDeg)} deg",
		)
		val driftPhiErrDeg = abs(IkMath.wrapRad(driftOut.phiRad - phiTrue)) * RAD_TO_DEG
		assertTrue(driftPhiErrDeg < 2.0, "60-deg drift phi error=${"%.3f".format(driftPhiErrDeg)} deg >= 2.0")

		driftInp.armBand.release()
		driftInp.precond.release()
	}

	// -----------------------------------------------------------------------
	// 4. v4.1 Unlocked k_sta Bounds [0.65, 1.15] & lockBones -> kSta = 1.0 With Active Drift Knots
	// -----------------------------------------------------------------------
	@Test
	fun testD2aKstaBoundsAndLockBonesParityWithActiveDriftKnots() {
		// SHARK v4.1 (r9_arms_solve.py:74-75) unlocked k_sta to [0.65, 1.15] with zero soft prior.
		val kStaLb = UnifiedCalibrationSolver.ARM_KSTA_LB
		val kStaUb = UnifiedCalibrationSolver.ARM_KSTA_UB
		assertEquals(0.65, kStaLb, 1e-12)
		assertEquals(1.15, kStaUb, 1e-12)

		// (a) lockBones = true (Auto-Mount / calibrated bones) with active spline_t0 drift knots
		//     and strong injected STA lag (kStaTrue = 0.78): kSta MUST remain strictly locked at 1.0
		//     and never be clobbered by the drift bounds loop.
		val lockedInp = buildSyntheticArmScenario(
			durationS = 180.0,
			standAnchorIdx = 9000,
			side = 0,
			phiTrueRad = 0.75,
			dyTrueRad = 0.05,
			dxTrueRad = 0.02,
			dzTrueRad = -0.02,
			totalDriftDeg = 60.0,
			lockBones = true,
			kStaTrue = 0.78,
		)
		val lockedOut = CalibV34ArmSolver.runArmsSolve(
			lockedInp.precond,
			lockedInp.polarity,
			lockedInp.regimes,
			lockedInp.balance,
			lockedInp.r8,
			lockedInp.armBand,
			lockedInp.config,
		).left
		try {
			assertTrue(lockedOut.solved, "lockBones=true solve failed: ${lockedOut.reason}")
			assertTrue(lockedOut.driftActive, "Expected active drift knots in 180 s 60-deg drift lockBones=true case")
			assertEquals(1.0, lockedOut.kSta, 1e-9, "lockBones=true must hold kSta == 1.0, got ${lockedOut.kSta}")
		} finally {
			lockedInp.armBand.release()
			lockedInp.precond.release()
		}

		// (b) lockBones = false (FTS / proportions) with active spline_t0 drift knots across
		//     interior STA (0.95), low lag (0.78 -> inside [0.65, 1.15]), and overshoot (1.25 > UB):
		//     kSta MUST vary freely inside [0.65, 1.15] and strictly obey both box bounds even while
		//     drift knots are active (unclobbered by the drift loop).
		val kStaCases = doubleArrayOf(0.95, 0.78, 1.25)
		val solvedKSta = DoubleArray(kStaCases.size)
		for (cIdx in kStaCases.indices) {
			val kTrue = kStaCases[cIdx]
			val freeInp = buildSyntheticArmScenario(
				durationS = 180.0,
				standAnchorIdx = 9000,
				side = 0,
				phiTrueRad = 0.75,
				dyTrueRad = 0.05,
				dxTrueRad = 0.02,
				dzTrueRad = -0.02,
				totalDriftDeg = 60.0,
				lockBones = false,
				kStaTrue = kTrue,
			)
			val freeOut = CalibV34ArmSolver.runArmsSolve(
				freeInp.precond,
				freeInp.polarity,
				freeInp.regimes,
				freeInp.balance,
				freeInp.r8,
				freeInp.armBand,
				freeInp.config,
			).left
			try {
				assertTrue(freeOut.solved, "lockBones=false (kStaTrue=$kTrue) solve failed: ${freeOut.reason}")
				assertTrue(freeOut.driftActive, "Expected active drift knots for kStaTrue=$kTrue (FR=${freeOut.chaFisherRatio}, dC=${freeOut.chaDc})")
				assertTrue(
					freeOut.kSta in (kStaLb - 1e-9)..(kStaUb + 1e-9),
					"lockBones=false kSta=${freeOut.kSta} escaped [$kStaLb, $kStaUb] for kStaTrue=$kTrue",
				)
				solvedKSta[cIdx] = freeOut.kSta
			} finally {
				freeInp.armBand.release()
				freeInp.precond.release()
			}
		}
		assertTrue(
			abs(solvedKSta[0] - 1.0) > 0.01,
			"Expected interior free kSta to move away from 1.0 for kStaTrue=0.95, got ${solvedKSta.contentToString()}",
		)
		assertTrue(
			abs(solvedKSta[1] - 0.78) < 0.07,
			"Expected low lag (kStaTrue=0.78) to recover near 0.78 in [$kStaLb, $kStaUb], got ${solvedKSta.contentToString()}",
		)
		assertTrue(
			solvedKSta[2] >= kStaUb - 0.02,
			"Expected extreme overshoot (kStaTrue=1.25) to press against upper bound $kStaUb, got ${solvedKSta.contentToString()}",
		)
		assertTrue(
			solvedKSta[1] < solvedKSta[0] && solvedKSta[0] < solvedKSta[2],
			"Expected monotonic kSta response across (0.78, 0.95, 1.25): got ${solvedKSta.contentToString()}",
		)
	}

	// -----------------------------------------------------------------------
	// 5. Rank 1 Analytical Jacobian vs Central-FD Verification & 3x Determinism
	// -----------------------------------------------------------------------
	@Test
	fun testAnalyticalJacobianMatchesCentralFd() {
		// (a) Verify so3ExpDxzWithDerivs at zero, tiny, and large angles
		val eMat = DoubleArray(9)
		val dEdx = DoubleArray(9)
		val dEdz = DoubleArray(9)
		val eP = DoubleArray(9)
		val eM = DoubleArray(9)
		val hSo3 = 1e-6
		val so3Pts = arrayOf(
			doubleArrayOf(0.0, 0.0),
			doubleArrayOf(1e-5, -2e-5),
			doubleArrayOf(0.17, -0.15),
			doubleArrayOf(-0.12, 0.09),
		)
		var maxSo3Err = 0.0
		for (pt in so3Pts) {
			val dx = pt[0]
			val dz = pt[1]
			CalibV34ArmSolver.so3ExpDxzWithDerivs(dx, dz, eMat, dEdx, dEdz)
			CalibV34ArmSolver.so3ExpDxzInto(dx + hSo3, dz, eP)
			CalibV34ArmSolver.so3ExpDxzInto(dx - hSo3, dz, eM)
			for (i in 0 until 9) maxSo3Err = max(maxSo3Err, abs(dEdx[i] - (eP[i] - eM[i]) / (2.0 * hSo3)))
			CalibV34ArmSolver.so3ExpDxzInto(dx, dz + hSo3, eP)
			CalibV34ArmSolver.so3ExpDxzInto(dx, dz - hSo3, eM)
			for (i in 0 until 9) maxSo3Err = max(maxSo3Err, abs(dEdz[i] - (eP[i] - eM[i]) / (2.0 * hSo3)))
		}
		assertTrue(maxSo3Err < 1e-8, "so3ExpDxzWithDerivs max FD error=$maxSo3Err >= 1e-8")

		// (b) Golden 005400_fts: L/R full, chaOnly, and 1D fallback distance + gNorm <= 0.15 carry
		val gFts = CalibV34GoldenCase.open("005400_fts")
		val inpFts = loadGoldenArmInput(arraysCase = gFts, stageCase = gFts, loadCalibratedBones = false)
		var overallMaxErr = 0.0
		try {
			for (side in 0..1) {
				val xPert = doubleArrayOf(
					if (side == 0) -0.92 else 0.87,
					if (side == 0) 0.12 else -0.11,
					0.045,
					-0.062,
					0.295,
					0.365,
					0.082,
					0.955,
					0.015, // s_z
					0.020, // c_up_abd
					0.010, // c_in_abd
					0.015, // c_bk_abd
					0.010, // c_up_flx
					if (side == 0) -0.025 else 0.025,
					0.032,
					0.315,
					0.0012,
				)
				val errFull = CalibV34ArmSolver.verifyFrameJacobianVsCentralFdForTest(
					inpFts.precond, inpFts.polarity, inpFts.regimes, inpFts.balance,
					inpFts.r8, inpFts.armBand, inpFts.config, side, xPert,
					chaOnly = false, frameStride = 11,
				)
				assertTrue(errFull[0] < 1e-6, "005400_fts side=$side full maxErr=${errFull[0]} >= 1e-6")
				overallMaxErr = max(overallMaxErr, errFull[0])

				val errCha = CalibV34ArmSolver.verifyFrameJacobianVsCentralFdForTest(
					inpFts.precond, inpFts.polarity, inpFts.regimes, inpFts.balance,
					inpFts.r8, inpFts.armBand, inpFts.config, side, xPert,
					chaOnly = true, frameStride = 11,
				)
				assertTrue(errCha[0] < 1e-6, "005400_fts side=$side chaOnly maxErr=${errCha[0]} >= 1e-6")
				overallMaxErr = max(overallMaxErr, errCha[0])

				// Force 1D fallback distance + gNorm <= 0.15 carry path (tests fh-branch in ARM_pos & ARM_CARRY)
				val errNoGrip = CalibV34ArmSolver.verifyFrameJacobianVsCentralFdForTest(
					inpFts.precond, inpFts.polarity, inpFts.regimes, inpFts.balance,
					inpFts.r8, inpFts.armBand, inpFts.config, side, xPert,
					chaOnly = false, frameStride = 17, forceNoVarproGrip = true,
				)
				assertTrue(errNoGrip[0] < 1e-6, "005400_fts side=$side noVarproGrip maxErr=${errNoGrip[0]} >= 1e-6")
				overallMaxErr = max(overallMaxErr, errNoGrip[0])
			}
		} finally {
			inpFts.armBand.release()
			inpFts.precond.release()
		}

		// (c) Golden 005400_am (lockBones=true, kSta=1.0 fast path)
		val gAm = CalibV34GoldenCase.open("005400_am")
		val inpAm = loadGoldenArmInput(arraysCase = gFts, stageCase = gAm, loadCalibratedBones = true)
		try {
			for (side in 0..1) {
				val xAm = doubleArrayOf(
					if (side == 0) -0.88 else 0.91,
					if (side == 0) 0.08 else -0.09,
					0.035,
					-0.041,
					if (side == 0) -0.02 else 0.02,
					0.03,
					0.32,
					-0.0008,
				)
				val errAm = CalibV34ArmSolver.verifyFrameJacobianVsCentralFdForTest(
					inpAm.precond, inpAm.polarity, inpAm.regimes, inpAm.balance,
					inpAm.r8, inpAm.armBand, inpAm.config, side, xAm,
					chaOnly = false, frameStride = 11,
				)
				assertTrue(errAm[0] < 1e-6, "005400_am side=$side maxErr=${errAm[0]} >= 1e-6")
				overallMaxErr = max(overallMaxErr, errAm[0])
			}
		} finally {
			inpAm.armBand.release()
			inpAm.precond.release()
		}

		// (d) Synthetic 180 s spline_t0 FTS with active multi-knot drift, kSta=1.02, dx=dz=0, and mirrored X->-X
		val syn = buildSyntheticArmScenario(
			durationS = 180.0,
			standAnchorIdx = 9000,
			side = 0,
			phiTrueRad = 0.72,
			dyTrueRad = 0.11,
			dxTrueRad = 0.0,
			dzTrueRad = 0.0,
			totalDriftDeg = 45.0,
			lockBones = false,
			kStaTrue = 1.02,
		)
		val mirSyn = mirrorScenarioX(syn)
		try {
			// Active fwdDot < 0 test via intentionally rotated dy (+2.4 rad) + kSta=1.02 + dx=dz=0
			val xSyn = doubleArrayOf(
				0.72, 2.40, 0.0, 0.0,
				0.295, 0.365, 0.085, 1.02,
				0.015, 0.020, 0.010, 0.015, 0.010, // s_z + 4 scurve
				-0.02, 0.025, 0.30,
				0.04, 0.02, -0.01, -0.03, -0.05,
			)
			val errSyn = CalibV34ArmSolver.verifyFrameJacobianVsCentralFdForTest(
				syn.precond, syn.polarity, syn.regimes, syn.balance,
				syn.r8, syn.armBand, syn.config, side = 0, xOverride = xSyn,
				chaOnly = false, frameStride = 29,
			)
			assertTrue(errSyn[0] < 1e-6, "synth 180s spline_t0 maxErr=${errSyn[0]} >= 1e-6")
			overallMaxErr = max(overallMaxErr, errSyn[0])

			val xMir = doubleArrayOf(
				-0.72, -2.40, 0.0, 0.0,
				0.295, 0.365, 0.085, 1.02,
				0.015, 0.020, 0.010, 0.015, 0.010, // s_z + 4 scurve
				0.02, 0.025, 0.30,
				-0.04, -0.02, 0.01, 0.03, 0.05,
			)
			val errMir = CalibV34ArmSolver.verifyFrameJacobianVsCentralFdForTest(
				mirSyn.precond, mirSyn.polarity, mirSyn.regimes, mirSyn.balance,
				mirSyn.r8, mirSyn.armBand, mirSyn.config, side = 1, xOverride = xMir,
				chaOnly = false, frameStride = 29,
			)
			assertTrue(errMir[0] < 1e-6, "mirrored synth 180s spline_t0 maxErr=${errMir[0]} >= 1e-6")
			overallMaxErr = max(overallMaxErr, errMir[0])
		} finally {
			syn.armBand.release()
			syn.precond.release()
			mirSyn.armBand.release()
			mirSyn.precond.release()
		}

		println("[CalibV34ArmParityTest] Analytical vs central-FD Jacobian: maxSo3Err=$maxSo3Err, overallMaxErr=$overallMaxErr")
		assertTrue(overallMaxErr < 1e-6)
	}

	@Test
	fun testArmsSolve3xDeterminismAndParallelParity() {
		val gFts = CalibV34GoldenCase.open("005400_fts")
		val gAm = CalibV34GoldenCase.open("005400_am")
		val cases = arrayOf(
			Pair("005400_fts", loadGoldenArmInput(arraysCase = gFts, stageCase = gFts, loadCalibratedBones = false)),
			Pair("005400_am", loadGoldenArmInput(arraysCase = gFts, stageCase = gAm, loadCalibratedBones = true)),
		)
		try {
			for ((label, inp) in cases) {
				val seq = try {
					CalibV34Parallel.parallelEnabled = false
					CalibV34ArmSolver.runArmsSolve(
						inp.precond,
						inp.polarity,
						inp.regimes,
						inp.balance,
						inp.r8,
						inp.armBand,
						inp.config,
					)
				} finally {
					CalibV34Parallel.parallelEnabled = true
				}
				for (runIdx in 0 until 3) {
					val par = CalibV34ArmSolver.runArmsSolve(
						inp.precond,
						inp.polarity,
						inp.regimes,
						inp.balance,
						inp.r8,
						inp.armBand,
						inp.config,
					)
					assertArmBitExact("$label run=$runIdx L", seq.left, par.left)
					assertArmBitExact("$label run=$runIdx R", seq.right, par.right)
				}
			}
		} finally {
			for ((_, inp) in cases) {
				inp.armBand.release()
				inp.precond.release()
			}
		}
	}

	private fun assertArmBitExact(tag: String, expected: CalibV34ArmSingleResult, actual: CalibV34ArmSingleResult) {
		assertEquals(expected.solved, actual.solved, "$tag solved mismatch")
		assertEquals(java.lang.Double.doubleToRawLongBits(expected.phiRad), java.lang.Double.doubleToRawLongBits(actual.phiRad), "$tag phiRad")
		assertEquals(java.lang.Double.doubleToRawLongBits(expected.dyRad), java.lang.Double.doubleToRawLongBits(actual.dyRad), "$tag dyRad")
		assertEquals(java.lang.Double.doubleToRawLongBits(expected.dxRad), java.lang.Double.doubleToRawLongBits(actual.dxRad), "$tag dxRad")
		assertEquals(java.lang.Double.doubleToRawLongBits(expected.dzRad), java.lang.Double.doubleToRawLongBits(actual.dzRad), "$tag dzRad")
		assertEquals(java.lang.Double.doubleToRawLongBits(expected.lUaM), java.lang.Double.doubleToRawLongBits(actual.lUaM), "$tag lUaM")
		assertEquals(java.lang.Double.doubleToRawLongBits(expected.kSta), java.lang.Double.doubleToRawLongBits(actual.kSta), "$tag kSta")
		assertEquals(java.lang.Double.doubleToRawLongBits(expected.el3dRmsM), java.lang.Double.doubleToRawLongBits(actual.el3dRmsM), "$tag el3dRmsM")
		assertEquals(java.lang.Double.doubleToRawLongBits(expected.localSigmaDeg), java.lang.Double.doubleToRawLongBits(actual.localSigmaDeg), "$tag localSigmaDeg")
		assertEquals(java.lang.Double.doubleToRawLongBits(expected.localGamma), java.lang.Double.doubleToRawLongBits(actual.localGamma), "$tag localGamma")
		for (i in 0 until 3) {
			assertEquals(
				java.lang.Double.doubleToRawLongBits(expected.dCtrlElbow[i]),
				java.lang.Double.doubleToRawLongBits(actual.dCtrlElbow[i]),
				"$tag dCtrlElbow[$i]",
			)
		}
		val expH = expected.hPoseFlat
		val actH = actual.hPoseFlat
		assertEquals(expH?.size, actH?.size, "$tag hPoseFlat size")
		if (expH != null && actH != null) {
			for (i in expH.indices) {
				assertEquals(
					java.lang.Double.doubleToRawLongBits(expH[i]),
					java.lang.Double.doubleToRawLongBits(actH[i]),
					"$tag hPoseFlat[$i]",
				)
			}
		}
	}

	// -----------------------------------------------------------------------
	// Isolated Golden Loader (reads frozen r1_r4 / r5 / r6 / r8_pre directly)
	// -----------------------------------------------------------------------
	private fun loadGoldenArmInput(
		arraysCase: CalibV34GoldenCase,
		stageCase: CalibV34GoldenCase,
		loadCalibratedBones: Boolean,
	): ArmTestInput {
		val nGrid = stageCase.int("input.n_grid")
		val dtS = stageCase.dbl("r6.dt_s")

		val sensors = arrayOfNulls<CalibV34PrecondSensor>(NUM_SENSORS)
		val q4 = DoubleArray(4)
		for (sIdx in ARM_REQUIRED_SENSORS) {
			val name = SENSOR_NAMES[sIdx]
			val isOpt = CalibV34Contracts.isOptical(sIdx)
			val rFlat = arraysCase.readF64("r1_r4.geom.$name.R_so3")
			val chunkOk = arraysCase.readBool("r1_r4.geom.$name.chunk_ok")
			val obsMask = arraysCase.readBool("r1_r4.geom.$name.observed_mask")
			val derivMask = arraysCase.readBool("r1_r4.geom.$name.deriv_observed_mask")
			val vecFlat = if (isOpt) {
				arraysCase.readF64("r1_r4.geom.$name.pos_xyz_m")
			} else {
				arraysCase.readF64("r1_r4.geom.$name.lin_acc")
			}
			val qx = FloatArray(nGrid)
			val qy = FloatArray(nGrid)
			val qz = FloatArray(nGrid)
			val qw = FloatArray(nGrid)
			val vx = FloatArray(nGrid)
			val vy = FloatArray(nGrid)
			val vz = FloatArray(nGrid)
			val flags = ByteArray(nGrid)
			for (i in 0 until nGrid) {
				IkMath.mat3ToQuatInto(rFlat, i * 9, q4, 0)
				qx[i] = q4[0].toFloat()
				qy[i] = q4[1].toFloat()
				qz[i] = q4[2].toFloat()
				qw[i] = q4[3].toFloat()
				vx[i] = vecFlat[i * 3].toFloat()
				vy[i] = vecFlat[i * 3 + 1].toFloat()
				vz[i] = vecFlat[i * 3 + 2].toFloat()
				var f = 0
				if (chunkOk[i]) f = f or FLAG_CHUNK_OK
				if (obsMask[i]) f = f or FLAG_OBSERVED
				if (derivMask[i]) f = f or FLAG_DERIV_OBS
				flags[i] = f.toByte()
			}
			sensors[sIdx] = CalibV34PrecondSensor(
				sensorIdx = sIdx,
				isOptical = isOpt,
				hasAcceleration = !isOpt,
				present = true,
				nGrid = nGrid,
				qx = qx,
				qy = qy,
				qz = qz,
				qw = qw,
				vx = vx,
				vy = vy,
				vz = vz,
				omegaMagDps = FloatArray(0),
				flags = flags,
				bqFlags = null,
			)
		}

		val precond = CalibV34PrecondResult(
			recordingId = stageCase.str("input.case_id"),
			isSlimeHr2 = stageCase.str("input.format") == "SLIMEHR2",
			nRaw = stageCase.int("input.n_raw"),
			nGrid = nGrid,
			durationS = stageCase.dbl("input.duration_s"),
			nativeHzMedian = stageCase.dbl("input.native_hz_median"),
			sensors = sensors,
		)
		if (stageCase.hasArray("r4.ctrl_fault.L_CTRL")) {
			val kl = stageCase.readBool("r4.ctrl_fault.L_CTRL")
			if (kl.size == nGrid) {
				precond.ctrlFaultKeepL = kl
				var fl = 0
				for (b in kl) if (!b) fl++
				precond.ctrlFaultFlaggedCountL = fl
			}
		}
		if (stageCase.hasArray("r4.ctrl_fault.R_CTRL")) {
			val kr = stageCase.readBool("r4.ctrl_fault.R_CTRL")
			if (kr.size == nGrid) {
				precond.ctrlFaultKeepR = kr
				var fr = 0
				for (b in kr) if (!b) fr++
				precond.ctrlFaultFlaggedCountR = fr
			}
		}

		// Build arm_1_5hz band copy (lin_acc + chunked d2(R_lin)/dt2)
		val armSensors = arrayOfNulls<CalibV34BandSensor>(NUM_SENSORS)
		for (sIdx in ARM_BAND_SENSORS) {
			val name = SENSOR_NAMES[sIdx]
			val accFlat = arraysCase.readF64("r1_r4.arm_1_5hz.$name.lin_acc")
			val rLinFlat = arraysCase.readF64("r1_r4.arm_1_5hz.$name.R_lin")
			val chunkOk = arraysCase.readBool("r1_r4.arm_1_5hz.$name.chunk_ok")
			val ax = FloatArray(nGrid) { accFlat[it * 3].toFloat() }
			val ay = FloatArray(nGrid) { accFlat[it * 3 + 1].toFloat() }
			val az = FloatArray(nGrid) { accFlat[it * 3 + 2].toFloat() }
			val kMat = computeD2Mat3Chunked(rLinFlat, chunkOk, nGrid, dtS)
			val flags = ByteArray(nGrid) { i -> if (chunkOk[i]) FLAG_CHUNK_OK.toByte() else 0 }
			armSensors[sIdx] = CalibV34BandSensor(
				sensorIdx = sIdx,
				band = BAND_ARM_1_5HZ,
				nGrid = nGrid,
				ax = ax,
				ay = ay,
				az = az,
				flags = flags,
				k = kMat,
			)
		}
		val armBand = CalibV34BandCopy(BAND_ARM_1_5HZ, nGrid, armSensors)

		// Polarity (R4)
		val quarantined = BooleanArray(NUM_IMU)
		for (imu in 0 until NUM_IMU) {
			val qKey = "r4.${IMU_NAMES[imu]}.quarantined"
			if (stageCase.strOrNull(qKey) != null) {
				quarantined[imu] = stageCase.bool(qKey)
			}
		}
		val polarity = CalibV34PolarityResult(quarantined = quarantined)

		// Regimes (R5)
		val rStand = Array(NUM_IMU) { IkMath.identityMat3() }
		for (imu in 0 until NUM_IMU) {
			val rsKey = "r5.R_stand.${IMU_NAMES[imu]}"
			if (stageCase.strOrNull(rsKey) != null) {
				rStand[imu] = stageCase.dblList(rsKey)
			}
		}
		val i0Legacy = stageCase.int("r5.stand_anchor.i0")
		val yawLegacy = stageCase.dbl("r5.stand_anchor.hmd_yaw_stand_rad")
		val yStandLegacy = stageCase.dbl("r5.stand_anchor.y_stand_hmd_m")
		val usedFallbackClean = stageCase.strOrNull("r5.stand_anchor_clean.used_fallback")?.toBoolean() ?: false
		val useCleanAnchor = stageCase.strOrNull("r5.stand_anchor_clean.i0") != null && !usedFallbackClean
		val i0Clean = if (useCleanAnchor) stageCase.int("r5.stand_anchor_clean.i0") else i0Legacy
		val yawClean = if (useCleanAnchor) {
			stageCase.strOrNull("r5.stand_anchor_clean.hmd_yaw_stand_rad")?.toDoubleOrNull() ?: yawLegacy
		} else {
			yawLegacy
		}
		val yStandClean = if (useCleanAnchor) {
			stageCase.strOrNull("r5.stand_anchor_clean.y_stand_hmd_m")?.toDoubleOrNull() ?: yStandLegacy
		} else {
			yStandLegacy
		}
		val regimes = CalibV34RegimesResult(
			nGrid = nGrid,
			standAnchorIdx = i0Legacy,
			hmdYawStandRad = yawLegacy,
			yStandM = yStandLegacy,
			heightScaleM = yStandLegacy,
			standMask = BooleanArray(0),
			rStand = rStand,
			bodyStillW = FloatArray(0),
			nonSeatedW = FloatArray(0),
			plantedLW = FloatArray(0),
			plantedRW = FloatArray(0),
			walkSwingW = FloatArray(0),
			bendExcW = FloatArray(0),
			dropFrac = FloatArray(0),
			vXzMps = FloatArray(0),
			thighLCos = FloatArray(0),
			thighRCos = FloatArray(0),
			standAnchorCleanIdx = i0Clean,
			standAnchorCleanUsedFallback = usedFallbackClean,
			hmdYawStandCleanRad = yawClean,
			yStandCleanM = yStandClean,
		)

		// Balance (R6)
		val bandMasks = Array(NUM_BANDS) { arrayOfNulls<ByteArray>(NUM_SENSORS) }
		for (sIdx in ARM_REQUIRED_SENSORS) {
			val name = SENSOR_NAMES[sIdx]
			bandMasks[BAND_GEOM][sIdx] = packBandMask(stageCase, "geom", name, nGrid)
		}
		for (sIdx in ARM_BAND_SENSORS) {
			val name = SENSOR_NAMES[sIdx]
			bandMasks[BAND_ARM_1_5HZ][sIdx] = packBandMask(stageCase, "arm_1_5hz", name, nGrid)
		}
		for (sIdx in ARM_REQUIRED_SENSORS) {
			val name = SENSOR_NAMES[sIdx]
			if (stageCase.hasArray("r6.band.body_3_5hz.$name.deriv_ok")) {
				bandMasks[BAND_BODY_3_5HZ][sIdx] = packBandMask(stageCase, "body_3_5hz", name, nGrid)
			}
		}
		val pairedMasks = HashMap<String, ByteArray>()
		for (pk in arrayOf("arm_L_ch_a", "arm_R_ch_a")) {
			val ok = stageCase.readBool("r6.paired.${pk}_ok")
			val dok = stageCase.readBool("r6.paired.${pk}_deriv_ok")
			pairedMasks[pk] = ByteArray(nGrid) { i ->
				var f = 0
				if (ok[i]) f = f or FLAG_OBSERVED
				if (dok[i]) f = f or FLAG_DERIV_OBS
				f.toByte()
			}
		}
		val subsys = Array(NUM_SUBSYS) {
			CalibV34SubsysBalance(false, 0, 0.0, 0.0, FloatArray(0))
		}
		subsys[SUBSYS_ARM_L] = loadSubsysBalance(stageCase, "arm_L", nGrid)
		subsys[SUBSYS_ARM_R] = loadSubsysBalance(stageCase, "arm_R", nGrid)
		val balance = CalibV34BalanceResult(
			nGrid = nGrid,
			dtS = dtS,
			bandMasks = bandMasks,
			pairedMasks = pairedMasks,
			subsystems = subsys,
		)

		// Body result (R8 pre)
		val phiRad = DoubleArray(NUM_IMU)
		val dyRad = DoubleArray(NUM_IMU)
		val dxRad = DoubleArray(NUM_IMU)
		val dzRad = DoubleArray(NUM_IMU)
		val driftCoeffs = Array(NUM_IMU) { DoubleArray(0) }
		for (imu in BODY_ACTIVE_IMUS) {
			val name = IMU_NAMES[imu]
			phiRad[imu] = stageCase.dbl("r8_pre.imu.$name.phi_rad")
			dyRad[imu] = stageCase.dbl("r8_pre.imu.$name.dy_rad")
			dxRad[imu] = stageCase.dbl("r8_pre.imu.$name.dx_rad")
			dzRad[imu] = stageCase.dbl("r8_pre.imu.$name.dz_rad")
			val dKey = "r8_pre.drift_rad.$name"
			if (stageCase.hasArray(dKey)) {
				driftCoeffs[imu] = stageCase.readF64(dKey)
			}
		}
		val bonesM = loadBonesFromManifest(stageCase, "r8_pre.bones_m")
		val knotT = if (stageCase.hasArray("r8_pre.drift_knots_t_s")) {
			stageCase.readF64("r8_pre.drift_knots_t_s")
		} else {
			DoubleArray(0)
		}
		val rStandSel = resolveRStandAnchor(regimes, nGrid, i0Legacy)
		val rStandI0 = stageCase.strOrNull("r8_pre.r_stand_meta.i0")?.toIntOrNull() ?: rStandSel.i0
		val rStandAnchorSource = stageCase.strOrNull("r8_pre.r_stand_meta.anchor_source") ?: rStandSel.source
		val rStandChestYawIdx = stageCase.strOrNull("r8_pre.r_stand_meta.per_slot.CHEST.yaw_idx")?.toIntOrNull() ?: -1
		val r8 = CalibV34BodyResult(
			mode = stageCase.str("r8_pre.mode"),
			activeImus = BODY_ACTIVE_IMUS.copyOf(),
			psiBody0Rad = stageCase.dbl("r8_pre.psi_body0_rad"),
			phiRad = phiRad,
			dyRad = dyRad,
			dxRad = dxRad,
			dzRad = dzRad,
			uRt = Array(NUM_IMU) { DoubleArray(3) },
			uB = Array(NUM_IMU) { DoubleArray(3) },
			bonesM = bonesM,
			footShiftM = stageCase.dbl("r8_pre.bones_m.footShift"),
			hAnkM = 0.06,
			eyeHeightM = stageCase.dbl("r8_pre.eye_height_m"),
			yFloorM = stageCase.dbl("r8_pre.y_floor_m"),
			rawYFloorM = stageCase.dbl("r8_pre.raw_y_floor_m"),
			floorStatus = stageCase.str("r8_pre.floor_status"),
			hcYawObs = stageCase.bool("r8_pre.hc_yaw_obs"),
			hcYawInfo = stageCase.dbl("r8_pre.hc_yaw_info"),
			driftMode = stageCase.str("r8_pre.drift_model_effective"),
			knotT = knotT,
			driftCoeffs = driftCoeffs,
			driftActive = BooleanArray(NUM_IMU),
			driftMaxSpanDeg = DoubleArray(NUM_IMU),
			driftGateHRatio = DoubleArray(NUM_IMU),
			driftGateDc = DoubleArray(NUM_IMU),
			driftGateEstSpanDeg = DoubleArray(NUM_IMU),
			rStand = rStand,
			p8Result = null,
			rStandI0 = rStandI0,
			rStandAnchorSource = rStandAnchorSource,
			rStandChestYawIdx = rStandChestYawIdx,
		)

		val calBones = if (loadCalibratedBones) {
			loadBonesFromManifest(stageCase, "input.calibrated_bones_m")
		} else {
			null
		}
		return ArmTestInput(
			precond = precond,
			armBand = armBand,
			polarity = polarity,
			regimes = regimes,
			balance = balance,
			r8 = r8,
			config = CalibV34Config(calibratedBonesM = calBones),
		)
	}

	private fun packBandMask(g: CalibV34GoldenCase, bandName: String, sensorName: String, nGrid: Int): ByteArray {
		val filt = g.readBool("r6.band.$bandName.$sensorName.filt_ok")
		val obs = g.readBool("r6.band.$bandName.$sensorName.obs_ok")
		val deriv = g.readBool("r6.band.$bandName.$sensorName.deriv_ok")
		return ByteArray(nGrid) { i ->
			var f = 0
			if (filt[i]) f = f or FLAG_FILT_OK
			if (obs[i]) f = f or FLAG_OBSERVED
			if (deriv[i]) f = f or FLAG_DERIV_OBS
			f.toByte()
		}
	}

	private fun loadSubsysBalance(g: CalibV34GoldenCase, subName: String, nGrid: Int): CalibV34SubsysBalance {
		val rawW = g.readF64("r6.sub.$subName.w_bal")
		val valid = g.readBool("r6.sub.$subName.valid_mask")
		val wBal = FloatArray(nGrid)
		var nValid = 0
		var sumW = 0.0
		for (i in 0 until nGrid) {
			if (valid[i] && rawW[i].isFinite() && rawW[i] > 0.0) {
				wBal[i] = rawW[i].toFloat()
				sumW += rawW[i]
				nValid++
			}
		}
		return CalibV34SubsysBalance(
			available = nValid > 0,
			nValid = nValid,
			sumWS = sumW,
			nEff = nValid.toDouble(),
			wBal = wBal,
		)
	}

	private fun loadBonesFromManifest(g: CalibV34GoldenCase, prefix: String): DoubleArray {
		val b = DoubleArray(NUM_BONES)
		b[BONE_HEAD] = g.dbl("$prefix.headShift")
		b[BONE_NECK] = g.dbl("$prefix.neckLength")
		b[BONE_UPPER_CHEST] = g.dbl("$prefix.upperChestLength")
		b[BONE_CHEST] = g.dbl("$prefix.chestLength")
		b[BONE_WAIST] = g.dbl("$prefix.waistLength")
		b[BONE_HIP] = g.dbl("$prefix.hipLength")
		b[BONE_UPPER_LEG] = g.dbl("$prefix.upperLegLength")
		b[BONE_LOWER_LEG] = g.dbl("$prefix.lowerLegLength")
		b[BONE_HIPS_WIDTH] = g.dbl("$prefix.hipsWidth")
		b[BONE_SHOULDERS_WIDTH] = g.dbl("$prefix.shouldersWidth")
		b[BONE_SHOULDERS_DISTANCE] = g.dbl("$prefix.shouldersDistance")
		b[BONE_UPPER_ARM] = g.dbl("$prefix.upperArmLength")
		b[BONE_LOWER_ARM] = g.dbl("$prefix.lowerArmLength")
		return b
	}

	private fun computeD2Mat3Chunked(rLinFlat: DoubleArray, chunkOk: BooleanArray, n: Int, dt: Double): Array<FloatArray> {
		val out = Array(9) { FloatArray(n) }
		val invDt2 = 1.0 / (dt * dt)
		var t = 0
		while (t < n) {
			if (!chunkOk[t]) {
				t++
				continue
			}
			val s = t
			while (t < n && chunkOk[t]) t++
			val e = t
			if (e - s < 3) continue
			for (i in (s + 1) until (e - 1)) {
				val im = (i - 1) * 9
				val ic = i * 9
				val ip = (i + 1) * 9
				for (c in 0 until 9) {
					out[c][i] = ((rLinFlat[ip + c] - 2.0 * rLinFlat[ic + c] + rLinFlat[im + c]) * invDt2).toFloat()
				}
			}
			for (c in 0 until 9) {
				out[c][s] = out[c][s + 1]
				out[c][e - 1] = out[c][e - 2]
			}
		}
		return out
	}

	private fun computeD2Vec3Chunked(vFlat: DoubleArray, n: Int, dt: Double): Array<FloatArray> {
		val out = Array(3) { FloatArray(n) }
		if (n < 3) return out
		val invDt2 = 1.0 / (dt * dt)
		for (i in 1 until n - 1) {
			for (c in 0 until 3) {
				out[c][i] = ((vFlat[(i + 1) * 3 + c] - 2.0 * vFlat[i * 3 + c] + vFlat[(i - 1) * 3 + c]) * invDt2).toFloat()
			}
		}
		for (c in 0 until 3) {
			out[c][0] = out[c][1]
			out[c][n - 1] = out[c][n - 2]
		}
		return out
	}

	// -----------------------------------------------------------------------
	// Synthetic Kinematic Generator (100% physically exact across pos/omega/ChA)
	// -----------------------------------------------------------------------
	private fun buildSyntheticArmScenario(
		durationS: Double,
		standAnchorIdx: Int,
		side: Int,
		phiTrueRad: Double,
		dyTrueRad: Double,
		dxTrueRad: Double,
		dzTrueRad: Double,
		totalDriftDeg: Double,
		lockBones: Boolean,
		kStaTrue: Double = 1.0,
	): ArmTestInput {
		val dt = DT_GRID
		val nGrid = (durationS / dt).toInt() + 1
		val t0S = standAnchorIdx * dt
		val sign = if (side == 0) -1.0 else 1.0
		val uaSensor = if (side == 0) S_L_UA else S_R_UA
		val ctrlSensor = if (side == 0) S_L_CTRL else S_R_CTRL
		val subIdx = if (side == 0) SUBSYS_ARM_L else SUBSYS_ARM_R
		val pairKey = if (side == 0) "arm_L_ch_a" else "arm_R_ch_a"

		val bones = DoubleArray(NUM_BONES)
		bones[BONE_HEAD] = 0.12
		bones[BONE_NECK] = 0.08
		bones[BONE_UPPER_CHEST] = 0.19
		bones[BONE_CHEST] = 0.19
		bones[BONE_WAIST] = 0.20
		bones[BONE_HIP] = 0.04
		bones[BONE_UPPER_LEG] = 0.41
		bones[BONE_LOWER_LEG] = 0.49
		bones[BONE_HIPS_WIDTH] = 0.26
		bones[BONE_SHOULDERS_WIDTH] = 0.34
		bones[BONE_SHOULDERS_DISTANCE] = 0.08
		bones[BONE_UPPER_ARM] = 0.30
		bones[BONE_LOWER_ARM] = 0.27

		val yHead = 1.65
		val pNeckX = 0.0
		val pNeckY = yHead - bones[BONE_NECK]
		val pNeckZ = bones[BONE_HEAD]
		val pShX = pNeckX + 0.5 * sign * bones[BONE_SHOULDERS_WIDTH]
		val pShY = pNeckY - bones[BONE_SHOULDERS_DISTANCE]
		val pShZ = pNeckZ
		val lUaTrue = bones[BONE_UPPER_ARM]

		// Fixed controller wrist orientation so gTrue is genuinely off-axis while keeping
		// Laidig carry residual identically zero (pure 2-DOF elbow flexion + pronation).
		val rWristConst = DoubleArray(9)
		val rTmpA = DoubleArray(9)
		val rTmpB = DoubleArray(9)
		rotXMat3(0.35, rTmpA)
		rotZMat3(-0.25 * sign, rTmpB)
		IkMath.mat3Mul(rTmpA, 0, rTmpB, 0, rWristConst, 0)
		val lForearm = 0.32
		// gTrue = R_wrist_const^T * (0, +lForearm, 0)
		val gTrue = doubleArrayOf(
			rWristConst[3] * lForearm,
			rWristConst[4] * lForearm,
			rWristConst[5] * lForearm,
		)

		// Arbitrary constant sensor strap frame M_local on upper arm
		val mLocal = DoubleArray(9)
		IkMath.rotYMat3(0.73, rTmpA, 0)
		rotXMat3(0.19, rTmpB)
		IkMath.mat3Mul(rTmpA, 0, rTmpB, 0, mLocal, 0)

		// Standing UA pose: R_ua_stand_world = RotY(dyTrue) * Exp(dxTrue, 0, dzTrue)
		val rUaStandWorld = DoubleArray(9)
		IkMath.rotYMat3(dyTrueRad, rTmpA, 0)
		CalibV34ArmSolver.so3ExpDxzInto(dxTrueRad, dzTrueRad, rTmpB)
		IkMath.mat3Mul(rTmpA, 0, rTmpB, 0, rUaStandWorld, 0)

		val driftRateRps = (totalDriftDeg * DEG_TO_RAD) / max(durationS, 1.0)

		val rUaMeasFlat = DoubleArray(nGrid * 9)
		val rCtrlFlat = DoubleArray(nGrid * 9)
		val pCtrlFlat = DoubleArray(nGrid * 3)
		val pCtrlChaFlat = if (abs(kStaTrue - 1.0) > 1e-9) DoubleArray(nGrid * 3) else pCtrlFlat

		val rMotY = DoubleArray(9)
		val rMotX = DoubleArray(9)
		val rMotZ = DoubleArray(9)
		val rMot = DoubleArray(9)
		val rUaW = DoubleArray(9)
		val rRotDrift = DoubleArray(9)
		val rMeas = DoubleArray(9)
		val rElFlex = DoubleArray(9)
		val rPro = DoubleArray(9)
		val rCtrlW = DoubleArray(9)

		val wX = 2.0 * PI * 0.85
		val wZ = 2.0 * PI * 0.62
		val wY = 2.0 * PI * 0.31
		val wFl = 2.0 * PI * 0.53
		val wPr = 2.0 * PI * 0.41

		for (i in 0 until nGrid) {
			val s = i * dt - t0S
			IkMath.rotYMat3(0.22 * sin(wY * s), rMotY, 0)
			rotXMat3(0.42 * sin(wX * s), rMotX)
			rotZMat3(0.36 * sin(wZ * s), rMotZ)
			IkMath.mat3Mul(rMotY, 0, rMotX, 0, rTmpA, 0)
			IkMath.mat3Mul(rTmpA, 0, rMotZ, 0, rMot, 0)
			IkMath.mat3Mul(rMot, 0, rUaStandWorld, 0, rUaW, 0)

			// Measured UA rotation with mounting offset phiTrue and linear gyro drift dpsi(t)
			val dpsi = driftRateRps * s
			IkMath.rotYMat3(dpsi - phiTrueRad, rRotDrift, 0)
			IkMath.mat3Mul(rRotDrift, 0, rUaW, 0, rTmpA, 0)
			IkMath.mat3Mul(rTmpA, 0, mLocal, 0, rMeas, 0)
			System.arraycopy(rMeas, 0, rUaMeasFlat, i * 9, 9)

			// Elbow position (exact STA elevation scaling: theta_true = theta_meas / kStaTrue relative to chest +Y)
			var uElX = rUaW[1]
			var uElY = rUaW[4]
			var uElZ = rUaW[7]
			if (abs(kStaTrue - 1.0) > 1e-9) {
				val ct = uElY.coerceIn(-1.0, 1.0)
				val pn = sqrt(uElX * uElX + uElZ * uElZ)
				if (pn > 1e-9) {
					val thE = min(3.08, acos(ct) / max(kStaTrue, 1e-3))
					val ce = cos(thE)
					val se = sin(thE) / pn
					uElX *= se
					uElY = ce
					uElZ *= se
				}
			}
			val pElX = pShX - lUaTrue * uElX
			val pElY = pShY - lUaTrue * uElY
			val pElZ = pShZ - lUaTrue * uElZ

			// Pure 2-DOF elbow flexion + pronation -> controller pose & position
			val flex = 1.35 + 0.35 * sin(wFl * s)
			val pro = 0.45 * sin(wPr * s)
			rotXMat3(flex, rElFlex)
			IkMath.rotYMat3(pro, rPro, 0)
			IkMath.mat3Mul(rUaW, 0, rElFlex, 0, rTmpA, 0)
			IkMath.mat3Mul(rTmpA, 0, rPro, 0, rTmpB, 0)
			IkMath.mat3Mul(rTmpB, 0, rWristConst, 0, rCtrlW, 0)
			System.arraycopy(rCtrlW, 0, rCtrlFlat, i * 9, 9)

			pCtrlFlat[i * 3] = pElX - (rCtrlW[0] * gTrue[0] + rCtrlW[1] * gTrue[1] + rCtrlW[2] * gTrue[2])
			pCtrlFlat[i * 3 + 1] = pElY - (rCtrlW[3] * gTrue[0] + rCtrlW[4] * gTrue[1] + rCtrlW[5] * gTrue[2])
			pCtrlFlat[i * 3 + 2] = pElZ - (rCtrlW[6] * gTrue[0] + rCtrlW[7] * gTrue[1] + rCtrlW[8] * gTrue[2])
			if (pCtrlChaFlat !== pCtrlFlat) {
				// Dynamic 1.5 Hz ARM_CHA obeys rigid elbow kinematics (no kSta factor in CalibV34ArmSolver ChA)
				val pElChaX = pShX - lUaTrue * rUaW[1]
				val pElChaY = pShY - lUaTrue * rUaW[4]
				val pElChaZ = pShZ - lUaTrue * rUaW[7]
				pCtrlChaFlat[i * 3] = pElChaX - (rCtrlW[0] * gTrue[0] + rCtrlW[1] * gTrue[1] + rCtrlW[2] * gTrue[2])
				pCtrlChaFlat[i * 3 + 1] = pElChaY - (rCtrlW[3] * gTrue[0] + rCtrlW[4] * gTrue[1] + rCtrlW[5] * gTrue[2])
				pCtrlChaFlat[i * 3 + 2] = pElChaZ - (rCtrlW[6] * gTrue[0] + rCtrlW[7] * gTrue[1] + rCtrlW[8] * gTrue[2])
			}
		}

		val allOk = BooleanArray(nGrid) { true }
		val allFlags = ByteArray(nGrid) { (FLAG_CHUNK_OK or FLAG_OBSERVED or FLAG_DERIV_OBS).toByte() }
		val allBandMask = ByteArray(nGrid) { (FLAG_FILT_OK or FLAG_OBSERVED or FLAG_DERIV_OBS).toByte() }

		val sensors = arrayOfNulls<CalibV34PrecondSensor>(NUM_SENSORS)
		sensors[S_HEAD] = makeStaticSensor(S_HEAD, true, nGrid, 0.0f, yHead.toFloat(), 0.0f, allFlags)
		sensors[S_CHEST] = makeStaticSensor(S_CHEST, false, nGrid, 0f, 0f, 0f, allFlags)
		sensors[S_WAIST] = makeStaticSensor(S_WAIST, false, nGrid, 0f, 0f, 0f, allFlags)
		sensors[S_HIP] = makeStaticSensor(S_HIP, false, nGrid, 0f, 0f, 0f, allFlags)
		sensors[uaSensor] = makeDynamicSensor(uaSensor, false, nGrid, rUaMeasFlat, null, allFlags)
		sensors[ctrlSensor] = makeDynamicSensor(ctrlSensor, true, nGrid, rCtrlFlat, pCtrlFlat, allFlags)

		val precond = CalibV34PrecondResult(
			recordingId = "synth_arm_${durationS.toInt()}s",
			isSlimeHr2 = true,
			nRaw = nGrid,
			nGrid = nGrid,
			durationS = durationS,
			nativeHzMedian = 100.0,
			sensors = sensors,
		)

		val kUa = computeD2Mat3Chunked(rUaMeasFlat, allOk, nGrid, dt)
		val kCtrl = computeD2Mat3Chunked(rCtrlFlat, allOk, nGrid, dt)
		val aCtrl = computeD2Vec3Chunked(pCtrlChaFlat, nGrid, dt)
		val zeroK = Array(9) { FloatArray(nGrid) }

		val armSensors = arrayOfNulls<CalibV34BandSensor>(NUM_SENSORS)
		armSensors[S_HEAD] = CalibV34BandSensor(S_HEAD, BAND_ARM_1_5HZ, nGrid, FloatArray(nGrid), FloatArray(nGrid), FloatArray(nGrid), allFlags, k = zeroK)
		armSensors[S_CHEST] = CalibV34BandSensor(S_CHEST, BAND_ARM_1_5HZ, nGrid, FloatArray(nGrid), FloatArray(nGrid), FloatArray(nGrid), allFlags, k = zeroK)
		armSensors[uaSensor] = CalibV34BandSensor(uaSensor, BAND_ARM_1_5HZ, nGrid, FloatArray(nGrid), FloatArray(nGrid), FloatArray(nGrid), allFlags, k = kUa)
		armSensors[ctrlSensor] = CalibV34BandSensor(ctrlSensor, BAND_ARM_1_5HZ, nGrid, aCtrl[0], aCtrl[1], aCtrl[2], allFlags, k = kCtrl)
		val armBand = CalibV34BandCopy(BAND_ARM_1_5HZ, nGrid, armSensors)

		val bandMasks = Array(NUM_BANDS) { arrayOfNulls<ByteArray>(NUM_SENSORS) }
		for (sIdx in intArrayOf(S_HEAD, S_CHEST, S_WAIST, S_HIP, uaSensor, ctrlSensor)) {
			bandMasks[BAND_GEOM][sIdx] = allBandMask
			bandMasks[BAND_ARM_1_5HZ][sIdx] = allBandMask
		}
		val pairedMasks = HashMap<String, ByteArray>()
		pairedMasks[pairKey] = ByteArray(nGrid) { (FLAG_OBSERVED or FLAG_DERIV_OBS).toByte() }
		val subsys = Array(NUM_SUBSYS) {
			CalibV34SubsysBalance(false, 0, 0.0, 0.0, FloatArray(0))
		}
		subsys[subIdx] = CalibV34SubsysBalance(
			available = true,
			nValid = nGrid,
			sumWS = nGrid.toDouble(),
			nEff = nGrid.toDouble(),
			wBal = FloatArray(nGrid) { 1.0f },
		)
		val balance = CalibV34BalanceResult(
			nGrid = nGrid,
			dtS = dt,
			bandMasks = bandMasks,
			pairedMasks = pairedMasks,
			subsystems = subsys,
		)

		val rStand = Array(NUM_IMU) { IkMath.identityMat3() }
		val r8 = CalibV34BodyResult(
			mode = if (lockBones) "auto_mount" else "fts",
			activeImus = intArrayOf(IMU_CHEST, IMU_WAIST, IMU_HIP),
			psiBody0Rad = 0.0,
			phiRad = DoubleArray(NUM_IMU),
			dyRad = DoubleArray(NUM_IMU),
			dxRad = DoubleArray(NUM_IMU),
			dzRad = DoubleArray(NUM_IMU),
			uRt = Array(NUM_IMU) { DoubleArray(3) },
			uB = Array(NUM_IMU) { DoubleArray(3) },
			bonesM = bones,
			footShiftM = -0.05,
			hAnkM = 0.06,
			eyeHeightM = yHead,
			yFloorM = 0.0,
			rawYFloorM = 0.0,
			floorStatus = "FLOOR_OK",
			hcYawObs = true,
			hcYawInfo = 2000.0,
			driftMode = "linear",
			knotT = DoubleArray(0),
			driftCoeffs = Array(NUM_IMU) { DoubleArray(0) },
			driftActive = BooleanArray(NUM_IMU),
			driftMaxSpanDeg = DoubleArray(NUM_IMU),
			driftGateHRatio = DoubleArray(NUM_IMU),
			driftGateDc = DoubleArray(NUM_IMU),
			driftGateEstSpanDeg = DoubleArray(NUM_IMU),
			rStand = rStand,
			p8Result = null,
		)

		val regimes = CalibV34RegimesResult(
			nGrid = nGrid,
			standAnchorIdx = standAnchorIdx,
			hmdYawStandRad = 0.0,
			yStandM = yHead,
			heightScaleM = yHead,
			standMask = BooleanArray(0),
			rStand = rStand,
			bodyStillW = FloatArray(0),
			nonSeatedW = FloatArray(0),
			plantedLW = FloatArray(0),
			plantedRW = FloatArray(0),
			walkSwingW = FloatArray(0),
			bendExcW = FloatArray(0),
			dropFrac = FloatArray(0),
			vXzMps = FloatArray(0),
			thighLCos = FloatArray(0),
			thighRCos = FloatArray(0),
		)

		return ArmTestInput(
			precond = precond,
			armBand = armBand,
			polarity = CalibV34PolarityResult(),
			regimes = regimes,
			balance = balance,
			r8 = r8,
			config = CalibV34Config(calibratedBonesM = if (lockBones) bones.copyOf() else null),
		)
	}

	/**
	 * Exact spatial `X -> -X` reflection (`M = diag(-1, 1, 1)`):
	 * - Positions/accelerations: `v' = (-vx, +vy, +vz)`
	 * - Rotations and `K = d2(R)/dt2`: `R' = M * R * M` (flips signs of entries `(0,1), (0,2), (1,0), (2,0)`)
	 * - Left/Right swap: `L_UA <-> R_UA`, `L_CTRL <-> R_CTRL`, `arm_L <-> arm_R`.
	 */
	private fun mirrorScenarioX(src: ArmTestInput): ArmTestInput {
		val n = src.precond.nGrid
		val mirSensors = arrayOfNulls<CalibV34PrecondSensor>(NUM_SENSORS)
		val mirArmSensors = arrayOfNulls<CalibV34BandSensor>(NUM_SENSORS)
		val mirBandMasks = Array(NUM_BANDS) { arrayOfNulls<ByteArray>(NUM_SENSORS) }

		fun swapLR(sIdx: Int): Int = when (sIdx) {
			S_L_UA -> S_R_UA
			S_R_UA -> S_L_UA
			S_L_CTRL -> S_R_CTRL
			S_R_CTRL -> S_L_CTRL
			else -> sIdx
		}

		val rMat = DoubleArray(9)
		val q4 = DoubleArray(4)
		for (s in 0 until NUM_SENSORS) {
			val dst = swapLR(s)
			val ps = src.precond.sensors[s]
			if (ps != null) {
				val qx = FloatArray(n)
				val qy = FloatArray(n)
				val qz = FloatArray(n)
				val qw = FloatArray(n)
				val vx = FloatArray(n)
				val vy = FloatArray(n)
				val vz = FloatArray(n)
				for (i in 0 until n) {
					IkMath.quatToMat3(ps.qx[i].toDouble(), ps.qy[i].toDouble(), ps.qz[i].toDouble(), ps.qw[i].toDouble(), rMat, 0)
					mirrorMat3XInPlace(rMat)
					IkMath.mat3ToQuatInto(rMat, 0, q4, 0)
					qx[i] = q4[0].toFloat()
					qy[i] = q4[1].toFloat()
					qz[i] = q4[2].toFloat()
					qw[i] = q4[3].toFloat()
					vx[i] = -ps.vx[i]
					vy[i] = ps.vy[i]
					vz[i] = ps.vz[i]
				}
				mirSensors[dst] = CalibV34PrecondSensor(
					sensorIdx = dst,
					isOptical = ps.isOptical,
					hasAcceleration = ps.hasAcceleration,
					present = ps.present,
					nGrid = n,
					qx = qx,
					qy = qy,
					qz = qz,
					qw = qw,
					vx = vx,
					vy = vy,
					vz = vz,
					omegaMagDps = FloatArray(0),
					flags = ps.flags.copyOf(),
					bqFlags = null,
				)
			}
			val bs = src.armBand.sensors[s]
			if (bs != null) {
				val ax = FloatArray(n) { -bs.ax[it] }
				val ay = FloatArray(n) { bs.ay[it] }
				val az = FloatArray(n) { bs.az[it] }
				val kSrc = bs.k
				val kDst = if (kSrc != null) {
					Array(9) { c ->
						val flipSign = (c == 1 || c == 2 || c == 3 || c == 6)
						FloatArray(n) { i -> if (flipSign) -kSrc[c][i] else kSrc[c][i] }
					}
				} else {
					null
				}
				mirArmSensors[dst] = CalibV34BandSensor(
					sensorIdx = dst,
					band = BAND_ARM_1_5HZ,
					nGrid = n,
					ax = ax,
					ay = ay,
					az = az,
					flags = bs.flags.copyOf(),
					k = kDst,
				)
			}
			for (b in 0 until NUM_BANDS) {
				val m = src.balance.bandMasks[b][s]
				if (m != null) mirBandMasks[b][dst] = m.copyOf()
			}
		}

		val mirPaired = HashMap<String, ByteArray>()
		src.balance.pairedMasks["arm_L_ch_a"]?.let { mirPaired["arm_R_ch_a"] = it.copyOf() }
		src.balance.pairedMasks["arm_R_ch_a"]?.let { mirPaired["arm_L_ch_a"] = it.copyOf() }
		val mirSub = Array(NUM_SUBSYS) { i ->
			val s = when (i) {
				SUBSYS_ARM_L -> SUBSYS_ARM_R
				SUBSYS_ARM_R -> SUBSYS_ARM_L
				else -> i
			}
			val old = src.balance.subsystems[s]
			CalibV34SubsysBalance(old.available, old.nValid, old.sumWS, old.nEff, old.wBal.copyOf())
		}

		val mirPrecond = CalibV34PrecondResult(
			recordingId = "${src.precond.recordingId}_mirX",
			isSlimeHr2 = src.precond.isSlimeHr2,
			nRaw = src.precond.nRaw,
			nGrid = n,
			durationS = src.precond.durationS,
			nativeHzMedian = src.precond.nativeHzMedian,
			sensors = mirSensors,
		)
		val mirArmBand = CalibV34BandCopy(BAND_ARM_1_5HZ, n, mirArmSensors)
		val mirBalance = CalibV34BalanceResult(n, src.balance.dtS, mirBandMasks, mirPaired, mirSub)

		return ArmTestInput(
			precond = mirPrecond,
			armBand = mirArmBand,
			polarity = CalibV34PolarityResult(),
			regimes = src.regimes,
			balance = mirBalance,
			r8 = src.r8,
			config = src.config,
		)
	}

	private fun makeStaticSensor(
		sensorIdx: Int,
		isOptical: Boolean,
		nGrid: Int,
		vxVal: Float,
		vyVal: Float,
		vzVal: Float,
		flags: ByteArray,
	): CalibV34PrecondSensor = CalibV34PrecondSensor(
		sensorIdx = sensorIdx,
		isOptical = isOptical,
		hasAcceleration = !isOptical,
		present = true,
		nGrid = nGrid,
		qx = FloatArray(nGrid),
		qy = FloatArray(nGrid),
		qz = FloatArray(nGrid),
		qw = FloatArray(nGrid) { 1.0f },
		vx = FloatArray(nGrid) { vxVal },
		vy = FloatArray(nGrid) { vyVal },
		vz = FloatArray(nGrid) { vzVal },
		omegaMagDps = FloatArray(0),
		flags = flags.copyOf(),
		bqFlags = null,
	)

	private fun makeDynamicSensor(
		sensorIdx: Int,
		isOptical: Boolean,
		nGrid: Int,
		rFlat: DoubleArray,
		posFlat: DoubleArray?,
		flags: ByteArray,
	): CalibV34PrecondSensor {
		val qx = FloatArray(nGrid)
		val qy = FloatArray(nGrid)
		val qz = FloatArray(nGrid)
		val qw = FloatArray(nGrid)
		val vx = FloatArray(nGrid)
		val vy = FloatArray(nGrid)
		val vz = FloatArray(nGrid)
		val q4 = DoubleArray(4)
		for (i in 0 until nGrid) {
			IkMath.mat3ToQuatInto(rFlat, i * 9, q4, 0)
			qx[i] = q4[0].toFloat()
			qy[i] = q4[1].toFloat()
			qz[i] = q4[2].toFloat()
			qw[i] = q4[3].toFloat()
			if (posFlat != null) {
				vx[i] = posFlat[i * 3].toFloat()
				vy[i] = posFlat[i * 3 + 1].toFloat()
				vz[i] = posFlat[i * 3 + 2].toFloat()
			}
		}
		return CalibV34PrecondSensor(
			sensorIdx = sensorIdx,
			isOptical = isOptical,
			hasAcceleration = !isOptical,
			present = true,
			nGrid = nGrid,
			qx = qx,
			qy = qy,
			qz = qz,
			qw = qw,
			vx = vx,
			vy = vy,
			vz = vz,
			omegaMagDps = FloatArray(0),
			flags = flags.copyOf(),
			bqFlags = null,
		)
	}

	private fun mirrorMat3XInPlace(m: DoubleArray) {
		m[1] = -m[1]
		m[2] = -m[2]
		m[3] = -m[3]
		m[6] = -m[6]
	}

	private fun rotXMat3(ang: Double, out9: DoubleArray) {
		val c = cos(ang)
		val s = sin(ang)
		out9[0] = 1.0
		out9[1] = 0.0
		out9[2] = 0.0
		out9[3] = 0.0
		out9[4] = c
		out9[5] = -s
		out9[6] = 0.0
		out9[7] = s
		out9[8] = c
	}

	private fun rotZMat3(ang: Double, out9: DoubleArray) {
		val c = cos(ang)
		val s = sin(ang)
		out9[0] = c
		out9[1] = -s
		out9[2] = 0.0
		out9[3] = s
		out9[4] = c
		out9[5] = 0.0
		out9[6] = 0.0
		out9[7] = 0.0
		out9[8] = 1.0
	}

	private fun sq(x: Double): Double = x * x
}

package dev.slimevr.tracking.processor.ik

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
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_CHEST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_HIP
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_SH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_TH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_L_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_SH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_TH
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_R_UA
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.IMU_WAIST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_BONES
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.NUM_IMU
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import java.io.File
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Brick 5 (Stage R11 + R12 + CalibV34Pipeline) unit & golden parity tests.
 *
 * Tier 1:
 *  - Isolated math invariants (Schur/TSVD, Shin Option-B, BCLS, P8 right-tangent
 *    Jacobian & embedding, PROVISIONAL_HOLD r_right invariance, R11 cuts/conjugation):
 *    zero dependency on Bricks 1..4 (< 0.5 s, < 16 MB).
 *  - End-to-end `CalibV34Pipeline.run` golden parity tests across 6 canonical captures
 *    (`005400_fts`, `005400_0_32s_am`, `user1_134508_fts`, `user2_235908_fts`,
 *    `083107_am`, `040823_am`).
 */
class CalibV34FlipObsParityTest {

	companion object {
		private const val RAD2DEG = 180.0 / PI
	}

	// =========================================================================
	// Part 1: Isolated Pure-Math Unit Tests (zero dependency on Bricks 1..4)
	// =========================================================================

	@Test
	fun testSchurQueryVarianceAndScalarInfoSpdAndRankDeficient() {
		// 1. Exact 3x3 SPD system: H = [[4, 1, 0], [1, 3, 1], [0, 1, 2]]
		//    det(H) = 4*(6-1) - 1*(2-0) = 18
		//    H^{-1}[0,0] = (6-1)/18 = 5/18 -> Schur info for index 0 = 18/5 = 3.6
		val hSpd = doubleArrayOf(
			4.0, 1.0, 0.0,
			1.0, 3.0, 1.0,
			0.0, 1.0, 2.0,
		)
		val q0 = doubleArrayOf(1.0, 0.0, 0.0)
		val qRes = CalibV34FlipObs.schurQueryVariance(3, hSpd, q0, pinnedMask = null, ridge = 1e-12)
		assertFalse(qRes.singular)
		assertEquals(5.0 / 18.0, qRes.value, 1e-9)

		val sRes = CalibV34FlipObs.schurScalarInfo(3, hSpd, 0, pinnedMask = null, ridge = 1e-12)
		assertFalse(sRes.singular)
		assertEquals(18.0 / 5.0, sRes.value, 1e-9)

		// 2. Pinned nuisance column 1 removes coupling: Schur info for 0 becomes exact H[0,0] = 4.0
		val pin1 = booleanArrayOf(false, true, false)
		val sPin = CalibV34FlipObs.schurScalarInfo(3, hSpd, 0, pinnedMask = pin1, ridge = 1e-12)
		assertFalse(sPin.singular)
		assertEquals(4.0, sPin.value, 1e-9)

		// 3. Free unexcited query component must return (+Inf, singular=true)
		val hZeroCol = doubleArrayOf(
			4.0, 0.0, 0.0,
			0.0, 0.0, 0.0,
			0.0, 0.0, 2.0,
		)
		val qUnobs = CalibV34FlipObs.schurQueryVariance(3, hZeroCol, doubleArrayOf(0.0, 1.0, 0.0))
		assertTrue(qUnobs.singular)
		assertTrue(qUnobs.value.isInfinite())

		// 4. Exact rank-deficient gauge nullspace: H = a * [1, 1, -1]^T [1, 1, -1]
		//    Nullspace vector v_null = [-1 (psi0), +1 (dy), 0] has zero curvature;
		//    local mount contrast q_L = [-1 (psi0), -1 (dy), +1 (phi)] is colinear with [1,1,-1]
		//    and has exact variance 1 / (a * 3^2) when queried on pure rank-1 PSD via Jacobi fallback!
		val a = 25.0
		val u = doubleArrayOf(1.0, 1.0, -1.0)
		val hRank1 = DoubleArray(9) { i -> a * u[i / 3] * u[i % 3] }
		val qContrast = doubleArrayOf(-1.0, -1.0, 1.0)
		val qGauge = CalibV34FlipObs.schurQueryVariance(3, hRank1, qContrast, pinnedMask = null, ridge = 0.0)
		assertFalse(qGauge.singular)
		// Since H = a * u u^T and q = -u, H^+ = (1/(a * ||u||^4)) u u^T -> q^T H^+ q = ||u||^4 / (a * ||u||^4) = 1 / a
		assertEquals(1.0 / a, qGauge.value, 1e-6)

		// Global psi0 (idx 0) with dy (idx 1) unpinned has 0 Schur info (pure nullspace!)
		val gUnpinned = CalibV34FlipObs.schurScalarInfo(3, hRank1, 0, pinnedMask = null, ridge = 1e-12)
		assertTrue(gUnpinned.value < 1e-6)
	}

	@Test
	fun testShinOptionBVisualPreviewContinuousZeroCliff() {
		// Sweep ux across [-0.15, +0.15] at 1 mm steps with uz = -0.05 (outer shin)
		var prev = CalibV34FlipObs.shinOptionBVisualPreview(doubleArrayOf(-0.15, 0.35, -0.05))
		var maxJumpM = 0.0
		for (step in -149..150) {
			val ux = step * 0.001
			val cur = CalibV34FlipObs.shinOptionBVisualPreview(doubleArrayOf(ux, 0.35, -0.05))
			assertEquals(0.35, cur[1], 1e-12)
			assertEquals(hypot(ux, -0.05), hypot(cur[0], cur[2]), 1e-12)
			assertTrue(cur[2] <= 0.0, "uz sign must never flip when uz=-0.05")
			val jump = hypot(cur[0] - prev[0], cur[2] - prev[2])
			if (jump > maxJumpM) maxJumpM = jump
			prev = cur
		}
		assertTrue(maxJumpM < 0.003, "Expected C^0 smooth preview (< 3 mm/step), got $maxJumpM m")

		// Zero radial norm stays exact zero without NaN
		val z = CalibV34FlipObs.shinOptionBVisualPreview(doubleArrayOf(0.0, 0.30, 0.0))
		assertEquals(0.0, z[0], 1e-12)
		assertEquals(0.30, z[1], 1e-12)
		assertEquals(0.0, z[2], 1e-12)
	}

	@Test
	fun testProjectStrapEdgeRadialAndAxialBounds() {
		val bones = DoubleArray(NUM_BONES)
		bones[BONE_HIP] = 0.04
		bones[BONE_WAIST] = 0.20
		bones[BONE_CHEST] = 0.18
		bones[BONE_UPPER_CHEST] = 0.18
		bones[BONE_UPPER_LEG] = 0.41
		bones[BONE_LOWER_LEG] = 0.49
		bones[BONE_UPPER_ARM] = 0.28

		// L_TH -> L_SH: max_rp = 0.13, max_rc = 0.11, axial clamp, zero lateral bias
		val raw = doubleArrayOf(0.50, -0.80, 0.50, -0.40, 0.90, 0.40)
		val proj = CalibV34FlipObs.projectStrapEdge(IMU_L_TH, IMU_L_SH, raw, bones)
		assertTrue(hypot(proj[0], proj[2]) <= 0.13 + 1e-9)
		assertTrue(hypot(proj[3], proj[5]) <= 0.11 + 1e-9)
		assertTrue(proj[1] in (-0.95 * 0.41 - 1e-9)..(-0.10 * 0.41 + 1e-9))
		assertTrue(proj[4] in (0.10 * 0.49 - 1e-9)..(0.95 * 0.49 + 1e-9))
		assertTrue(sqrt(proj[0] * proj[0] + proj[1] * proj[1] + proj[2] * proj[2]) <= 0.44 + 1e-9)
		assertTrue(sqrt(proj[3] * proj[3] + proj[4] * proj[4] + proj[5] * proj[5]) <= 0.44 + 1e-9)
	}

	@Test
	fun testBclsRegularizedGramDebiasingAndEigenvalueFloor() {
		// Case 1: Well-conditioned excitation (lam_min(G_raw) = 10 > 2 * lam_max(B) = 4) -> BCLS applies
		val gRaw = DoubleArray(36)
		val bMat = DoubleArray(36)
		val gDiag = doubleArrayOf(10.0, 20.0, 30.0, 12.0, 25.0, 40.0)
		val bDiag = doubleArrayOf(2.0, 2.0, 2.0, 2.0, 2.0, 2.0)
		for (i in 0 until 6) {
			gRaw[i * 6 + i] = gDiag[i]
			bMat[i * 6 + i] = bDiag[i]
		}
		val r1 = CalibV34FlipObs.computeBclsRegularizedGram(gRaw, bMat)
		assertTrue(r1.applied)
		for (i in 0 until 6) {
			assertEquals(gDiag[i] - bDiag[i], r1.gEff[i * 6 + i], 1e-9)
		}

		// Case 2: Low margin (lam_min(G_raw) = 3 <= 2 * lam_max(B) = 4) -> BCLS skips cleanly
		val gWeak = gRaw.copyOf()
		gWeak[0] = 3.0
		val r2 = CalibV34FlipObs.computeBclsRegularizedGram(gWeak, bMat)
		assertFalse(r2.applied)
		assertEquals(3.0, r2.gEff[0], 1e-12)

		// Case 3: Anisotropic BCLS where subtraction hits the 0.35 * raw_diag eigenvalue floor
		val gFloor = DoubleArray(36)
		val bFloor = DoubleArray(36)
		for (i in 0 until 6) {
			gFloor[i * 6 + i] = 10.0
			bFloor[i * 6 + i] = if (i == 0) 4.9 else 1.0
		}
		// lam_min(G) = 10.0 > 2 * 4.9 = 9.8 -> applies; 10 - 4.9 = 5.1 > 3.5; now test stronger off-axis floor
		val r3 = CalibV34FlipObs.computeBclsRegularizedGram(gFloor, bFloor)
		assertTrue(r3.applied)
		assertEquals(5.1, r3.gEff[0], 1e-9)
	}

	@Test
	fun testP8RightTangentJacobianFiniteDiffAndGaugeInvariance() {
		val dx = 0.08
		val dz = -0.05
		val alpha = 0.37
		val jAnalytic = CalibV34FlipObs.rightTangentJacForRRight(dx, dz)

		// Central FD check: M(p + eps) = M(p) * exp(delta_M) -> delta_M = log(M(p)^T * M(p + eps))
		val eps = 1e-6
		val m0 = evalM(alpha, dx, dz)
		val params = doubleArrayOf(alpha, dx, dz)
		val mPlus = DoubleArray(9)
		val mMinus = DoubleArray(9)
		val rel = DoubleArray(9)
		val logP = DoubleArray(3)
		val logM = DoubleArray(3)

		for (col in 0..2) {
			val pP = params.copyOf()
			val pM = params.copyOf()
			pP[col] += eps
			pM[col] -= eps
			val mp = evalM(pP[0], pP[1], pP[2])
			val mm = evalM(pM[0], pM[1], pM[2])
			System.arraycopy(mp, 0, mPlus, 0, 9)
			System.arraycopy(mm, 0, mMinus, 0, 9)
			IkMath.mat3MulTransA(m0, 0, mPlus, 0, rel, 0)
			IkMath.so3Log(rel, 0, logP, 0)
			IkMath.mat3MulTransA(m0, 0, mMinus, 0, rel, 0)
			IkMath.so3Log(rel, 0, logM, 0)
			for (row in 0..2) {
				val fd = (logP[row] - logM[row]) / (2.0 * eps)
				assertEquals(fd, jAnalytic[row * 3 + col], 1e-6, "J3[$row,$col] mismatch")
			}
		}

		// Verify P8 embedding gauge invariance along v_null: psi0 -> psi0 - d, dy_th -> dy_th + d, dy_sh -> dy_sh + d
		val nP = 9
		val hEmb = DoubleArray(nP * nP)
		val hDyn = DoubleArray(36)
		for (i in 0 until 6) {
			hDyn[i * 6 + i] = 100.0 + 10.0 * i
		}
		hDyn[2 * 6 + 5] = -50.0
		hDyn[5 * 6 + 2] = -50.0
		CalibV34FlipObs.embedP8HessianInPlace(
			nParams = nP,
			hTargetA = hEmb,
			hTargetB = null,
			hDyn6x6 = hDyn,
			scale = 0.20 / 0.30,
			psi0Idx = 0,
			thPhiCol = 1,
			thDyCol = 2,
			thDxzCol = 3,
			thDxRad = dx,
			thDzRad = dz,
			shPhiCol = 5,
			shDyCol = 6,
			shDxzCol = 7,
			shDxRad = -0.04,
			shDzRad = 0.06,
		)
		// Check symmetry
		for (i in 0 until nP) {
			for (j in 0 until nP) {
				assertEquals(hEmb[i * nP + j], hEmb[j * nP + i], 1e-12)
			}
		}
		// Check v_null = [-1 (psi0), 0, +1 (thDy), 0, 0, 0, +1 (shDy), 0, 0] -> v_null^T H_emb v_null == 0
		val vNull = doubleArrayOf(-1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0)
		var quad = 0.0
		for (i in 0 until nP) {
			for (j in 0 until nP) quad += vNull[i] * hEmb[i * nP + j] * vNull[j]
		}
		assertEquals(0.0, quad, 1e-11)
	}

	@Test
	fun testProvisionalHoldPreservesRRightAndLocalContrasts() {
		val active = intArrayOf(IMU_CHEST, IMU_HIP, IMU_L_TH, IMU_R_TH, IMU_L_SH, IMU_R_SH)
		val phi = doubleArrayOf(1.2, 0.0, -0.8, 2.3, -2.5, 0.4, -1.7, 0.0, 0.0)
		val dy = doubleArrayOf(0.05, 0.0, -0.03, 0.12, -0.09, -0.15, 0.07, 0.0, 0.0)
		val dx = doubleArrayOf(0.0, 0.0, 0.0, 0.02, -0.03, 0.01, -0.02, 0.0, 0.0)
		val dz = doubleArrayOf(0.0, 0.0, 0.0, -0.01, 0.04, 0.02, -0.01, 0.0, 0.0)
		val dummyR8 = makeSyntheticBodyResult(active, psi0 = 0.35, phi = phi, dy = dy, dx = dx, dz = dz)
		val dummyArmL = makeSyntheticArmResult(0, IMU_L_UA, solved = true, phi = -2.1, dy = 0.01, dx = 0.04, dz = -0.06)
		val dummyArmR = makeSyntheticArmResult(1, IMU_R_UA, solved = true, phi = 1.7, dy = -0.02, dx = -0.03, dz = 0.05)
		val dummyR9 = CalibV34ArmsResult(dummyArmL, dummyArmR)

		val hmdStand = -0.42
		val held = CalibV34FlipObs.applyProvisionalHoldExport(
			globalRoomYawObs = false,
			hmdYawStandRad = hmdStand,
			r8 = dummyR8,
			r9 = dummyR9,
		)
		assertEquals("PROVISIONAL_HOLD", held.status)
		assertEquals(hmdStand, held.psiBody0ExportRad, 1e-12)

		val rY = DoubleArray(9)
		val rTilt = DoubleArray(9)
		val rExpected = DoubleArray(9)
		for (s in active) {
			// Local contrast phi - psi0 - dy must stay bit-exact!
			val cBefore = IkMath.wrapRad(phi[s] - dummyR8.psiBody0Rad - dy[s])
			val cAfter = IkMath.wrapRad(held.phiExportRad[s] - held.psiBody0ExportRad - dy[s])
			assertEquals(cBefore, cAfter, 1e-12)

			IkMath.rotYMat3(dummyR8.psiBody0Rad + dy[s] - phi[s], rY, 0)
			IkMath.so3Exp(dx[s], 0.0, dz[s], rTilt, 0)
			IkMath.mat3Mul(rY, 0, rTilt, 0, rExpected, 0)
			for (k in 0 until 9) {
				assertEquals(rExpected[k], held.rRightExport[s][k], 1e-12)
			}
		}
		for (arm in arrayOf(dummyArmL, dummyArmR)) {
			val s = arm.imuSlot
			val cBefore = IkMath.wrapRad(arm.phiRad - dummyR8.psiBody0Rad - arm.dyRad)
			val cAfter = IkMath.wrapRad(held.phiExportRad[s] - held.psiBody0ExportRad - arm.dyRad)
			assertEquals(cBefore, cAfter, 1e-12)
		}
	}

	@Test
	fun testBodyCutsAndVariantAConjugation() {
		// 9T body cuts must include all 7 singles, subtrees, and full bodyMask
		val active9 = intArrayOf(IMU_CHEST, IMU_WAIST, IMU_HIP, IMU_L_TH, IMU_R_TH, IMU_L_SH, IMU_R_SH)
		val cuts9 = CalibV34FlipObs.buildBodyCuts(active9)
		assertTrue(cuts9.any { it.name == "bodyMask" && it.slots.size == 7 })
		assertTrue(cuts9.any { it.name == "single:HIP" })
		assertTrue(cuts9.any { it.name == "sub:legs" && it.slots.size == 4 })

		// 6T body cuts (no WAIST) must deduplicate subtrees cleanly and still have bodyMask of size 6
		val active6 = intArrayOf(IMU_CHEST, IMU_HIP, IMU_L_TH, IMU_R_TH, IMU_L_SH, IMU_R_SH)
		val cuts6 = CalibV34FlipObs.buildBodyCuts(active6)
		assertTrue(cuts6.any { it.name == "bodyMask" && it.slots.size == 6 })
		val uniqueMasks = HashSet<Int>()
		for (c in cuts6) {
			var bit = 0
			for (s in c.slots) bit = bit or (1 shl s)
			assertTrue(uniqueMasks.add(bit), "Duplicate cut bitmask in 6T: ${c.name}")
		}

		// Variant A 180-deg flip must preserve sensor-frame u_rt = r_right @ u_b exactly!
		val phi = doubleArrayOf(0.5, 0.0, -1.1, 2.0, -2.0, 0.3, -0.3, 0.0, 0.0)
		val dy = doubleArrayOf(0.02, 0.0, -0.01, 0.05, -0.05, 0.04, -0.04, 0.0, 0.0)
		val dx = doubleArrayOf(0.0, 0.0, 0.0, 0.06, -0.04, 0.02, -0.03, 0.0, 0.0)
		val dz = doubleArrayOf(0.0, 0.0, 0.0, -0.05, 0.07, -0.01, 0.04, 0.0, 0.0)
		val r8 = makeSyntheticBodyResult(active6, psi0 = 0.25, phi = phi, dy = dy, dx = dx, dz = dz)
		val pertA = CalibV34FlipObs.perturbBodyState(r8, intArrayOf(IMU_L_TH), variant = 0)
		for (k in 0..2) {
			assertEquals(r8.uRt[IMU_L_TH][k], pertA.uRt[IMU_L_TH][k], 1e-11)
		}
	}

	@Test
	fun testLockedLowerBodyVerbatimZeroMmPassthrough() {
		val active = intArrayOf(IMU_CHEST, IMU_HIP, IMU_L_TH, IMU_R_TH, IMU_L_SH, IMU_R_SH)
		val base = makeSyntheticBodyResult(
			active = active,
			psi0 = 0.0,
			phi = DoubleArray(NUM_IMU),
			dy = DoubleArray(NUM_IMU),
			dx = DoubleArray(NUM_IMU),
			dz = DoubleArray(NUM_IMU),
		)
		val uHipLThP = doubleArrayOf(-0.085, -0.061, -0.092)
		val uHipLThC = doubleArrayOf(0.012, 0.273, 0.044)
		val uLThLShP = doubleArrayOf(-0.008, -0.141, 0.051)
		val uLThLShC = doubleArrayOf(0.023, 0.351, -0.023)
		val lockedEdges = listOf(IMU_HIP to IMU_L_TH, IMU_L_TH to IMU_L_SH)
		val uEdgesBoard = mapOf(
			(IMU_HIP to IMU_L_TH) to (uHipLThP to uHipLThC),
			(IMU_L_TH to IMU_L_SH) to (uLThLShP to uLThLShC),
		)
		val r8 = CalibV34BodyResult(
			mode = base.mode,
			activeImus = base.activeImus,
			psiBody0Rad = base.psiBody0Rad,
			phiRad = base.phiRad,
			dyRad = base.dyRad,
			dxRad = base.dxRad,
			dzRad = base.dzRad,
			uRt = base.uRt,
			uB = base.uB,
			bonesM = base.bonesM,
			footShiftM = base.footShiftM,
			hAnkM = base.hAnkM,
			eyeHeightM = base.eyeHeightM,
			yFloorM = base.yFloorM,
			rawYFloorM = base.rawYFloorM,
			floorStatus = base.floorStatus,
			hcYawObs = base.hcYawObs,
			hcYawInfo = base.hcYawInfo,
			driftMode = base.driftMode,
			knotT = base.knotT,
			driftCoeffs = base.driftCoeffs,
			driftActive = base.driftActive,
			driftMaxSpanDeg = base.driftMaxSpanDeg,
			driftGateHRatio = base.driftGateHRatio,
			driftGateDc = base.driftGateDc,
			driftGateEstSpanDeg = base.driftGateEstSpanDeg,
			rStand = base.rStand,
			p8Result = base.p8Result,
			lowerBodyLocks = CalibV34LowerBodyLocks(
				available = true,
				mountLocked = true,
				lockedEdges = lockedEdges,
				uEdgesBoard = uEdgesBoard,
			),
		)
		val outUB = Array(NUM_IMU) { s -> r8.uB[s].copyOf() }
		val outRaoZ = DoubleArray(NUM_IMU)
		val outWarm = LinkedHashMap<String, DoubleArray>()
		val outLocked = LinkedHashSet<String>()
		val outStatus = LinkedHashMap<String, String>()

		CalibV34FlipObs.applyLockedLowerBodyEdge(
			IMU_HIP,
			IMU_L_TH,
			r8,
			outUB,
			outRaoZ,
			outWarm,
			outLocked,
			outStatus,
		)
		CalibV34FlipObs.applyLockedLowerBodyEdge(
			IMU_L_TH,
			IMU_L_SH,
			r8,
			outUB,
			outRaoZ,
			outWarm,
			outLocked,
			outStatus,
		)

		assertEquals(setOf("HIP_L_TH", "L_TH_L_SH"), outLocked)
		assertEquals("LOCKED_LOWER_BODY", outStatus["HIP_L_TH"])
		assertEquals("LOCKED_LOWER_BODY", outStatus["L_TH_L_SH"])
		assertTrue(outRaoZ[IMU_L_TH].isNaN())
		assertTrue(outRaoZ[IMU_L_SH].isNaN())
		for (k in 0..2) {
			assertEquals(uHipLThC[k], outUB[IMU_L_TH][k], 0.0)
			assertEquals(uLThLShC[k], outUB[IMU_L_SH][k], 0.0)
			assertEquals(uHipLThP[k], outWarm["HIP_L_TH"]!![k], 0.0)
			assertEquals(uHipLThC[k], outWarm["HIP_L_TH"]!![k + 3], 0.0)
			assertEquals(uLThLShP[k], outWarm["L_TH_L_SH"]!![k], 0.0)
			assertEquals(uLThLShC[k], outWarm["L_TH_L_SH"]!![k + 3], 0.0)
		}
	}

	@Test
	fun testObsDynSquaredP8Scaling() {
		assertEquals(0.0, CalibV34FlipObs.computeP8ObsScale(-0.2), 1e-12)
		assertEquals(0.25, CalibV34FlipObs.computeP8ObsScale(0.5), 1e-12)
		assertEquals(1.0, CalibV34FlipObs.computeP8ObsScale(1.0), 1e-12)
		assertEquals(1.0, CalibV34FlipObs.computeP8ObsScale(1.5), 1e-12)
	}

	@Test
	fun testMergedBonesForStrapPolish() {
		val active = intArrayOf(IMU_CHEST, IMU_HIP, IMU_L_TH, IMU_R_TH, IMU_L_SH, IMU_R_SH)
		val r8 = makeSyntheticBodyResult(active, 0.0, DoubleArray(NUM_IMU), DoubleArray(NUM_IMU), DoubleArray(NUM_IMU), DoubleArray(NUM_IMU))
		val goodL = CalibV34ArmSingleResult(
			side = 0, imuSlot = IMU_L_UA, solved = true, mode = "fts", reason = "ok",
			phiRad = 0.0, dyRad = 0.0, dxRad = 0.0, dzRad = 0.0,
			uB = DoubleArray(3), uRt = DoubleArray(3), lUaM = 0.30, kSta = 1.0,
			dCtrlElbow = doubleArrayOf(0.0, 0.035, 0.38),
			driftMode = "zero", knotT = DoubleArray(0), driftCoeffs = DoubleArray(0),
			driftActive = false, driftMaxSpanDeg = 0.0, chaFisherRatio = 0.0, chaDc = 0.0,
			el3dRmsM = 0.01, condNumber = 5.0, svMin = 1.0, ridgeGated = false,
			localSigmaDeg = 1.5, localGamma = 0.99, shouldersWidthM = 0.36, shouldersDistanceM = 0.08,
			usedVarproGrip = true, bentElbowOk = true, armRmsM = 0.02,
		)
		val badR = CalibV34ArmSingleResult(
			side = 1, imuSlot = IMU_R_UA, solved = true, mode = "fts", reason = "ok",
			phiRad = 0.0, dyRad = 0.0, dxRad = 0.0, dzRad = 0.0,
			uB = DoubleArray(3), uRt = DoubleArray(3), lUaM = 0.40, kSta = 1.0,
			dCtrlElbow = doubleArrayOf(0.0, 0.035, 0.45),
			driftMode = "zero", knotT = DoubleArray(0), driftCoeffs = DoubleArray(0),
			driftActive = false, driftMaxSpanDeg = 0.0, chaFisherRatio = 0.0, chaDc = 0.0,
			el3dRmsM = 0.08, condNumber = 5.0, svMin = 1.0, ridgeGated = false,
			localSigmaDeg = 1.5, localGamma = 0.99, shouldersWidthM = 0.50, shouldersDistanceM = 0.14,
			usedVarproGrip = true, bentElbowOk = false, armRmsM = 0.08,
		)
		val mergedFts = CalibV34FlipObs.mergeBonesForStrapPolish(r8, CalibV34ArmsResult(goodL, badR), CalibV34Config())
		assertEquals(0.30, mergedFts[BONE_UPPER_ARM], 1e-12)
		assertEquals(0.36, mergedFts[BONE_SHOULDERS_WIDTH], 1e-12)
		assertEquals(0.08, mergedFts[BONE_SHOULDERS_DISTANCE], 1e-12)
		assertEquals(0.25, mergedFts[BONE_LOWER_ARM], 1e-12)

		val lockedBones = DoubleArray(NUM_BONES) { 0.22 }
		val mergedAm = CalibV34FlipObs.mergeBonesForStrapPolish(
			r8,
			CalibV34ArmsResult(goodL, badR),
			CalibV34Config(calibratedBonesM = lockedBones),
		)
		assertEquals(0.22, mergedAm[BONE_UPPER_ARM], 1e-12)
		assertEquals(0.22, mergedAm[BONE_LOWER_ARM], 1e-12)
	}

	@Test
	fun testHipSocketLocalYawInfoWithSyntheticHessian() {
		val active = intArrayOf(IMU_HIP)
		val r8 = makeSyntheticBodyResult(active, 0.0, DoubleArray(NUM_IMU), DoubleArray(NUM_IMU), DoubleArray(NUM_IMU), DoubleArray(NUM_IMU))
		r8.bonesM[BONE_HIPS_WIDTH] = 0.20
		// Layout: [psi0=0, phi=1, dy=2, dx=3, dz=4, uL=(5,6,7), uR=(8,9,10)]
		val nP = 11
		val hDyn = DoubleArray(nP * nP)
		for (i in 0 until 5) hDyn[i * nP + i] = 10.0
		// zL = 7, zR = 10 with diagonal Fisher info = 400.0 (sig_z = 0.05 m <= 0.08 m, diag >= 100.0)
		hDyn[7 * nP + 7] = 400.0
		hDyn[10 * nP + 10] = 400.0
		val bh = CalibV34BodyHessian(
			nParams = nP,
			activeImus = active,
			psi0Idx = 0,
			phiColByImu = IntArray(NUM_IMU) { if (it == IMU_HIP) 1 else -1 },
			dyColByImu = IntArray(NUM_IMU) { if (it == IMU_HIP) 2 else -1 },
			dxzColByImu = IntArray(NUM_IMU) { if (it == IMU_HIP) 3 else -1 },
			pinnedMask = BooleanArray(nP),
			hData = hDyn,
			hPrior = DoubleArray(nP * nP),
			hDynOnly = hDyn,
			s2Eff = 1.0,
		)
		// Without column indices, safely returns 0.0
		assertEquals(0.0, CalibV34FlipObs.computeHipSocketLocalYawInfo(bh, r8), 1e-12)
		// With column indices: Jacobi-preconditioned ridge=1e-7 matches Python cho_factor(Hn + ridge * I)
		// v_dz = (1/400 + 1/400) / (1 + 1e-7) = 0.005 / (1 + 1e-7), info = 0.20^2 / (v_dz + 0.015^2)
		val vDzExpected = 0.005 / (1.0 + 1e-7)
		val expected = (0.20 * 0.20) / (vDzExpected + 0.015 * 0.015)
		assertEquals(expected, CalibV34FlipObs.computeHipSocketLocalYawInfo(bh, r8, uHipLThCol = 5, uHipRThCol = 8), 1e-9)
		// Under-excited diag < 100.0 must return 0.0
		val hWeak = hDyn.copyOf()
		hWeak[7 * nP + 7] = 50.0
		val bhWeak = CalibV34BodyHessian(
			nP, active, 0, bh.phiColByImu, bh.dyColByImu, bh.dxzColByImu, bh.pinnedMask,
			hWeak, bh.hPrior, hWeak, 1.0,
		)
		assertEquals(0.0, CalibV34FlipObs.computeHipSocketLocalYawInfo(bhWeak, r8, uHipLThCol = 5, uHipRThCol = 8), 1e-12)
	}

	// =========================================================================
	// Part 2: End-to-End CalibV34Pipeline.run Golden Parity Tests
	// =========================================================================

	@Test
	fun testPipelineGolden_005400_fts() {
		val (golden, res) = runGoldenCase("005400_fts")
		val r11 = res.r11!!
		val r12 = res.r12!!

		assertEquals(0, r11.nEscapes)
		assertEquals("OBSERVED", r12.globalHeadingStatus)
		assertEquals(golden.bool("r12.tau_locked_zero"), r12.tauLockedZero)

		val psi0RDeg = -IkMath.wrapDeg(r12.psiBody0ExportRad * RAD2DEG)
		val ancRDeg = -IkMath.wrapDeg((r12.psiBody0ExportRad - resolvedHmdYawStandRad(res)) * RAD2DEG)
		assertEquals(-golden.dbl("r12.psi_body0_export_deg"), psi0RDeg, 0.50)
		assertEquals(golden.dbl("r12.ancR_export_deg"), ancRDeg, 0.50)
		assertEquals(golden.dbl("r12.sigma_global_deg"), r12.sigmaGlobalDeg, 0.60)
		assertEquals(golden.int("r12.local_obs_count"), r12.localObsCount)
		assertTrue(r12.localObs[IMU_L_TH] && r12.localObs[IMU_R_TH] && r12.localObs[IMU_L_SH] && r12.localObs[IMU_R_SH])
		assertLockedLowerBodyZeroDrift(golden, res.r8Final, r12)
		if (golden.manifest.containsKey("r12.deep_25p_sole_y_cm") && r12.deep25pSoleYCm.isFinite()) {
			assertEquals(golden.dbl("r12.deep_25p_sole_y_cm"), r12.deep25pSoleYCm, 1.5)
		}
		if (golden.bool("r12.floor_sensitivity.available")) {
			assertTrue(r12.floorSensitivity?.checked == true)
		}
	}

	@Test
	fun testPipelineGolden_005400_0_32s_am() {
		val (_, res) = runGoldenCase("005400_0_32s_am")
		val r12 = res.r12!!

		assertEquals("PROVISIONAL_HOLD", r12.globalHeadingStatus)
		assertTrue(r12.sigmaGlobalDeg > 1000.0, "Expected unobservable sigG > 1000 deg, got ${r12.sigmaGlobalDeg}")
		assertFalse(r12.localObs[IMU_L_TH] || r12.localObs[IMU_R_TH] || r12.localObs[IMU_L_SH] || r12.localObs[IMU_R_SH])
		assertEquals(resolvedHmdYawStandRad(res), r12.psiBody0ExportRad, 1e-12)

		// Verify dPsiHold preserves r_right identically
		val rY = DoubleArray(9)
		val rTilt = DoubleArray(9)
		val rSolved = DoubleArray(9)
		for (s in res.r8Final.activeImus) {
			IkMath.rotYMat3(res.r8Final.psiBody0Rad + res.r8Final.dyRad[s] - res.r8Final.phiRad[s], rY, 0)
			IkMath.so3Exp(res.r8Final.dxRad[s], 0.0, res.r8Final.dzRad[s], rTilt, 0)
			IkMath.mat3Mul(rY, 0, rTilt, 0, rSolved, 0)
			for (k in 0 until 9) {
				assertEquals(rSolved[k], r12.rRightExport[s][k], 1e-10)
			}
		}
	}

	@Test
	fun testPipelineGolden_user1_134508_fts() {
		val (golden, res) = runGoldenCase("user1_134508_fts")
		val r10 = res.r10!!
		val r12 = res.r12!!

		assertTrue(res.polarity.flipped[IMU_HIP], "Expected R4 HIP Rz180 flip")
		assertEquals(3, res.polarity.opIdx[IMU_HIP], "Expected Rz180 opIdx=3 on HIP")
		assertTrue(r10.gpcbSlips.any { it.imuSlot == IMU_R_TH && abs(it.splitTimeS - 32.5) < 2.0 })

		val hmdYawResolved = resolvedHmdYawStandRad(res)
		val ancRDeg = -IkMath.wrapDeg((r12.psiBody0ExportRad - hmdYawResolved) * RAD2DEG)
		val u1Diag = "hmdYaw=$hmdYawResolved src=${res.r8Final.rStandAnchorSource} cPsi0=${res.coarse.psiBody0Rad} cGlob=${res.coarse.globalRoomYawObs} " +
			"r8InitPsi0=${res.r8Initial.psiBody0Rad} r8FinPsi0=${res.r8Final.psiBody0Rad} hcObs=${res.r8Final.hcYawObs} " +
			"r12Psi0=${r12.psiBody0ExportRad} status=${r12.globalHeadingStatus} sigG=${r12.sigmaGlobalDeg}"
		assertEquals(golden.dbl("r12.ancR_export_deg"), ancRDeg, 0.60, "user1_134508_fts ancR mismatch [$u1Diag]")
		assertEquals(golden.dbl("r12.raw_y_floor_m") * 100.0, res.r8Final.rawYFloorM * 100.0, 1.5)
		assertEquals("OBSERVED", r12.globalHeadingStatus)
		assertEquals(golden.int("r12.local_obs_count"), r12.localObsCount)
		assertLockedLowerBodyZeroDrift(golden, res.r8Final, r12)
	}

	@Test
	fun testPipelineGolden_user2_235908_fts() {
		val (golden, res) = runGoldenCase("user2_235908_fts")
		val r12 = res.r12!!

		val expHipDrift = golden.bool("r8_final.imu.HIP.drift_active")
		assertEquals(expHipDrift, res.r8Final.driftActive[IMU_HIP], "user2_235908_fts HIP drift_active mismatch")
		assertEquals(golden.dbl("r8_final.imu.HIP.drift_max_span_deg"), res.r8Final.driftMaxSpanDeg[IMU_HIP], 0.50)
		val ancRDeg = -IkMath.wrapDeg((r12.psiBody0ExportRad - resolvedHmdYawStandRad(res)) * RAD2DEG)
		assertEquals(golden.dbl("r12.ancR_export_deg"), ancRDeg, 0.60)
		assertEquals("OBSERVED", r12.globalHeadingStatus)
		assertEquals(golden.int("r12.local_obs_count"), r12.localObsCount)
		assertLockedLowerBodyZeroDrift(golden, res.r8Final, r12)
	}

	@Test
	fun testPipelineGolden_083107_am() {
		val (golden, res) = runGoldenCase("083107_am")
		val r12 = res.r12!!

		assertTrue(res.r9Final.left.solved && res.r9Final.right.solved)
		assertEquals(0.0, res.r9Final.left.driftMaxSpanDeg, 1e-6)
		assertEquals(0.0, res.r9Final.right.driftMaxSpanDeg, 1e-6)
		assertEquals("OBSERVED", r12.globalHeadingStatus)
		assertEquals(golden.int("r12.local_obs_count"), r12.localObsCount)
		assertLockedLowerBodyZeroDrift(golden, res.r8Final, r12)
	}

	@Test
	fun testPipelineGolden_040823_am() {
		val (golden, res) = runGoldenCase("040823_am")
		val r12 = res.r12!!

		var maxDr = 0.0
		var maxEstSpan = 0.0
		for (s in res.r8Final.activeImus) {
			maxDr = max(maxDr, res.r8Final.driftMaxSpanDeg[s])
			maxEstSpan = max(maxEstSpan, res.r8Final.driftGateEstSpanDeg[s])
		}
		assertEquals(0.0, maxDr, 1e-6)
		assertTrue(maxEstSpan < 2.5, "Expected EMP_GAC sentinel est_span < 2.5 deg, got $maxEstSpan")
		assertEquals("OBSERVED", r12.globalHeadingStatus)
		assertEquals(golden.int("r12.local_obs_count"), r12.localObsCount)
		assertLockedLowerBodyZeroDrift(golden, res.r8Final, r12)
	}

	@Test
	fun testRank2R11ScanBodyCandidatesParallelAndRepeatabilityBitExact() {
		val caseId = "005400_0_32s_am"
		val caseDir = File(CalibV34GoldenCase.GOLDEN_ROOT, caseId)
		assumeTrue(caseDir.isDirectory, "Missing golden dir: ${caseDir.absolutePath}")
		val golden = CalibV34GoldenCase.open(caseId)
		val binFile = golden.resolveSlimebinFile()
		assumeTrue(binFile.isFile, "Missing slimebin capture: ${binFile.absolutePath}")

		val calBones = loadCalibratedBonesFromManifest(golden)
		val calFootShift = golden.strOrNull("input.calibrated_bones_m.footShift")?.toDouble()
		val config = CalibV34Config(
			calibratedBonesM = calBones,
			calibratedFootShiftM = calFootShift,
			scaleSource = golden.strOrNull("input.scale_source") ?: "none",
			useOpenVrPoseLeadTau = golden.bool("input.use_openvr_pose_lead_tau"),
		)
		val source = CalibV34SlimebinSource(binFile)
		val precond = CalibV34Precond.preconditionStreams(source)
		var bodyBand: CalibV34BandCopy? = null
		val savedPar = CalibV34Parallel.parallelEnabled
		val savedKt = CalibV34BodySolver.ktCacheEnabled
		try {
			bodyBand = CalibV34Precond.buildBandCopy(
				precond = precond,
				band = CalibV34Contracts.BAND_BODY_3_5HZ,
				sensorMask = (1 shl CalibV34Contracts.NUM_SENSORS) - 1,
				includeQuat = true,
				includeK = true,
				includeOmega = false,
			)
			val polarity = CalibV34Polarity.verifyAndFixPolarity(source, precond, bodyBand, config.polarityMode)
			val regimes = CalibV34Regimes.runRegimesAndAutoId(precond, bodyBand, polarity, runAutoid = config.runAutoid)
			val balance = CalibV34Regimes.runPoseBalance(precond, regimes, bodyBand, null, null)
			val coarse = CalibV34Coarse.runCoarseSearch(
				precond,
				polarity,
				regimes,
				balance,
				bodyBand,
				null,
				config.calibratedBonesM,
				config.scaleSource,
			)
			val r8 = CalibV34BodySolver.runBodyLegsSolve(
				precond,
				polarity,
				regimes,
				balance,
				coarse,
				bodyBand,
				config,
			)

			CalibV34Parallel.parallelEnabled = false
			CalibV34BodySolver.ktCacheEnabled = false
			val ref1tNoKt = CalibV34FlipObs.scanBodyCandidateDeltasForTest(
				precond,
				polarity,
				regimes,
				balance,
				coarse,
				bodyBand,
				r8,
				config,
			)
			assertTrue(ref1tNoKt.size > 10, "Expected > 10 body candidates, got ${ref1tNoKt.size - 2}")

			CalibV34Parallel.parallelEnabled = false
			CalibV34BodySolver.ktCacheEnabled = true
			val got1tKt = CalibV34FlipObs.scanBodyCandidateDeltasForTest(
				precond,
				polarity,
				regimes,
				balance,
				coarse,
				bodyBand,
				r8,
				config,
			)
			assertEquals(ref1tNoKt.size, got1tKt.size)
			for (i in ref1tNoKt.indices) {
				assertEquals(
					java.lang.Double.doubleToRawLongBits(ref1tNoKt[i]),
					java.lang.Double.doubleToRawLongBits(got1tKt[i]),
					"R11 1T ktCache vs fallback mismatch at idx=$i",
				)
			}

			CalibV34Parallel.parallelEnabled = true
			CalibV34BodySolver.ktCacheEnabled = true
			for (rep in 1..3) {
				val gotPar = CalibV34FlipObs.scanBodyCandidateDeltasForTest(
					precond,
					polarity,
					regimes,
					balance,
					coarse,
					bodyBand,
					r8,
					config,
				)
				assertEquals(ref1tNoKt.size, gotPar.size)
				for (i in ref1tNoKt.indices) {
					assertEquals(
						java.lang.Double.doubleToRawLongBits(ref1tNoKt[i]),
						java.lang.Double.doubleToRawLongBits(gotPar[i]),
						"R11 parallel rep$rep mismatch at idx=$i",
					)
				}
			}
		} finally {
			CalibV34Parallel.parallelEnabled = savedPar
			CalibV34BodySolver.ktCacheEnabled = savedKt
			bodyBand?.release()
			precond.release()
		}
	}

	// =========================================================================
	// Test Helpers
	// =========================================================================

	private fun assertLockedLowerBodyZeroDrift(
		golden: CalibV34GoldenCase,
		r8: CalibV34BodyResult,
		r12: CalibV34ObsResult,
	) {
		val rawLocked = golden.strOrNull("r12.locked_lower_body_edges")?.trim() ?: ""
		val expected = if (rawLocked.isEmpty()) emptySet() else rawLocked.split(",").map { it.trim() }.filter { it.isNotEmpty() }.toSet()
		assertEquals(expected, r12.lockedLowerBodyEdges)
		if (expected.isNotEmpty()) {
			assertNotNull(r8.lowerBodyLocks, "Expected non-null r8.lowerBodyLocks for locked edges $expected")
		}
		val lb = r8.lowerBodyLocks ?: return
		val lockedPairs = lb.lockedEdges
		val uEdges = lb.uEdgesBoard
		for ((p, c) in lockedPairs) {
			val eName = "${CalibV34Contracts.IMU_NAMES[p]}_${CalibV34Contracts.IMU_NAMES[c]}"
			assertEquals("LOCKED_LOWER_BODY", r12.strapStatusByEdge[eName])
			val pair = uEdges[p to c]
			val refC = if (pair != null && pair.second.size >= 3) pair.second else r8.uB[c]
			val gotC = r12.uBPolished[c]
			val driftMm = sqrt(
				(gotC[0] - refC[0]) *
					(gotC[0] - refC[0]) +
					(gotC[1] - refC[1]) *
					(gotC[1] - refC[1]) +
					(gotC[2] - refC[2]) *
					(gotC[2] - refC[2]),
			) *
				1000.0
			assertEquals(0.0, driftMm, 0.0, "Non-zero R12 lock drift on $eName: $driftMm mm")
		}
	}

	private fun resolvedHmdYawStandRad(res: CalibV34PipelineResult): Double = if (res.r8Final.rStandAnchorSource == "stand_anchor_clean") {
		res.regimes.hmdYawStandCleanRad
	} else {
		res.regimes.hmdYawStandRad
	}

	private fun runGoldenCase(caseId: String): Pair<CalibV34GoldenCase, CalibV34PipelineResult> {
		val caseDir = File(CalibV34GoldenCase.GOLDEN_ROOT, caseId)
		assumeTrue(caseDir.isDirectory, "Missing golden dir: ${caseDir.absolutePath}")
		val golden = CalibV34GoldenCase.open(caseId)
		val binFile = golden.resolveSlimebinFile()
		assumeTrue(binFile.isFile, "Missing slimebin capture: ${binFile.absolutePath}")

		val mode = golden.str("input.mode")
		val calBones = if (mode == "am") loadCalibratedBonesFromManifest(golden) else null
		val calFootShift = if (mode == "am") golden.strOrNull("input.calibrated_bones_m.footShift")?.toDouble() else null
		val config = CalibV34Config(
			calibratedBonesM = calBones,
			calibratedFootShiftM = calFootShift,
			scaleSource = golden.strOrNull("input.scale_source") ?: "none",
			useOpenVrPoseLeadTau = golden.bool("input.use_openvr_pose_lead_tau"),
		)
		val source = CalibV34SlimebinSource(binFile)
		val result = CalibV34Pipeline.run(source, config)
		return golden to result
	}

	private fun loadCalibratedBonesFromManifest(g: CalibV34GoldenCase): DoubleArray {
		val b = DoubleArray(NUM_BONES)
		b[BONE_HEAD] = g.dbl("input.calibrated_bones_m.headShift")
		b[BONE_NECK] = g.dbl("input.calibrated_bones_m.neckLength")
		b[BONE_UPPER_CHEST] = g.dbl("input.calibrated_bones_m.upperChestLength")
		b[BONE_CHEST] = g.dbl("input.calibrated_bones_m.chestLength")
		b[BONE_WAIST] = g.dbl("input.calibrated_bones_m.waistLength")
		b[BONE_HIP] = g.dbl("input.calibrated_bones_m.hipLength")
		b[BONE_UPPER_LEG] = g.dbl("input.calibrated_bones_m.upperLegLength")
		b[BONE_LOWER_LEG] = g.dbl("input.calibrated_bones_m.lowerLegLength")
		b[BONE_HIPS_WIDTH] = g.dbl("input.calibrated_bones_m.hipsWidth")
		b[BONE_SHOULDERS_WIDTH] = g.dbl("input.calibrated_bones_m.shouldersWidth")
		b[BONE_SHOULDERS_DISTANCE] = g.dbl("input.calibrated_bones_m.shouldersDistance")
		b[BONE_UPPER_ARM] = g.dbl("input.calibrated_bones_m.upperArmLength")
		b[BONE_LOWER_ARM] = g.dbl("input.calibrated_bones_m.lowerArmLength")
		return b
	}

	private fun evalM(alpha: Double, dx: Double, dz: Double): DoubleArray {
		val rY = DoubleArray(9)
		val rT = DoubleArray(9)
		val out = DoubleArray(9)
		IkMath.rotYMat3(alpha, rY, 0)
		IkMath.so3Exp(dx, 0.0, dz, rT, 0)
		IkMath.mat3Mul(rY, 0, rT, 0, out, 0)
		return out
	}

	private fun makeSyntheticBodyResult(
		active: IntArray,
		psi0: Double,
		phi: DoubleArray,
		dy: DoubleArray,
		dx: DoubleArray,
		dz: DoubleArray,
	): CalibV34BodyResult {
		val uB = Array(NUM_IMU) { s -> doubleArrayOf(0.03 * (s - 3), 0.20, -0.05) }
		val uRt = Array(NUM_IMU) { DoubleArray(3) }
		val rY = DoubleArray(9)
		val rT = DoubleArray(9)
		val rR = DoubleArray(9)
		for (s in active) {
			IkMath.rotYMat3(psi0 + dy[s] - phi[s], rY, 0)
			IkMath.so3Exp(dx[s], 0.0, dz[s], rT, 0)
			IkMath.mat3Mul(rY, 0, rT, 0, rR, 0)
			IkMath.mat3MulVec(rR, 0, uB[s][0], uB[s][1], uB[s][2], uRt[s], 0)
		}
		return CalibV34BodyResult(
			mode = "fts",
			activeImus = active,
			psiBody0Rad = psi0,
			phiRad = phi,
			dyRad = dy,
			dxRad = dx,
			dzRad = dz,
			uRt = uRt,
			uB = uB,
			bonesM = DoubleArray(NUM_BONES) { 0.25 },
			footShiftM = -0.05,
			hAnkM = 0.06,
			eyeHeightM = 1.65,
			yFloorM = 0.0,
			rawYFloorM = 0.0,
			floorStatus = "FLOOR_OK",
			hcYawObs = true,
			hcYawInfo = 100.0,
			driftMode = "zero",
			knotT = DoubleArray(0),
			driftCoeffs = Array(NUM_IMU) { DoubleArray(0) },
			driftActive = BooleanArray(NUM_IMU),
			driftMaxSpanDeg = DoubleArray(NUM_IMU),
			driftGateHRatio = DoubleArray(NUM_IMU),
			driftGateDc = DoubleArray(NUM_IMU),
			driftGateEstSpanDeg = DoubleArray(NUM_IMU),
			rStand = Array(NUM_IMU) { IkMath.identityMat3() },
			p8Result = null,
		)
	}

	private fun makeSyntheticArmResult(
		side: Int,
		imuSlot: Int,
		solved: Boolean,
		phi: Double,
		dy: Double,
		dx: Double,
		dz: Double,
	): CalibV34ArmSingleResult = CalibV34ArmSingleResult(
		side = side,
		imuSlot = imuSlot,
		solved = solved,
		mode = "fts",
		reason = "ok",
		phiRad = phi,
		dyRad = dy,
		dxRad = dx,
		dzRad = dz,
		uB = DoubleArray(3),
		uRt = DoubleArray(3),
		lUaM = 0.28,
		kSta = 1.0,
		dCtrlElbow = doubleArrayOf(0.0, 0.03, 0.30),
		driftMode = "zero",
		knotT = DoubleArray(0),
		driftCoeffs = DoubleArray(0),
		driftActive = false,
		driftMaxSpanDeg = 0.0,
		chaFisherRatio = 0.0,
		chaDc = 0.0,
		el3dRmsM = 0.01,
		condNumber = 5.0,
		svMin = 1.0,
		ridgeGated = false,
		localSigmaDeg = 1.5,
		localGamma = 0.99,
		hPoseFlat = null,
	)
}

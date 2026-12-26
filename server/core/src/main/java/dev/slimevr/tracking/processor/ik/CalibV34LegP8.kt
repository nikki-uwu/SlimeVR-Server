package dev.slimevr.tracking.processor.ik

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Brick 3A (P8): Exact Ry-invariant 3D SO(3) leg mounting kernel (Obs A1 hinge twist,
 * Obs A2 screw-home-canceling differential roll, Obs B 3D flexion plane, Obs C bilateral
 * calm straight-stance gravity gauge), fast R11 scan cache, and R12 6x6 dynamic Fisher
 * matrix (`H_dyn`).
 *
 * Streams `50 Hz` (`stride = 2` on `100 Hz`) directly from `CalibV34PrecondResult` scalar
 * `FloatArray` quaternions with scalar SoA arrays (`<= 317 KiB` @ 792 s < 512 KiB G1
 * humongous threshold) so peak heap stays well inside `-Xmx128M`.
 */
internal object CalibV34LegP8 {

	const val P8_TAU_EFF_S: Double = 0.20

	private const val KNOT_BIN_S: Double = 10.0
	private const val DEG_TO_RAD: Double = PI / 180.0
	private const val RAD_TO_DEG: Double = 180.0 / PI

	// Per-effective-observation (0.20 s) residual noise scales (offline_leg_mount_3d.py)
	private const val SIGMA_TW_RAD: Double = 7.5 * DEG_TO_RAD
	private const val SIGMA_DROLL_RAD: Double = 12.0 * DEG_TO_RAD
	private const val SIGMA_PLANE_TH_RAD: Double = 6.5 * DEG_TO_RAD
	private const val SIGMA_PLANE_SH_RAD: Double = 8.0 * DEG_TO_RAD

	private const val CAUCHY_TW_RAD: Double = 12.0 * DEG_TO_RAD
	private const val CAUCHY_DROLL_RAD: Double = 12.0 * DEG_TO_RAD
	private const val CAUCHY_PLANE_RAD: Double = 12.0 * DEG_TO_RAD

	private const val SIGMA_GRAV_ROLL_SH_RAD: Double = 4.5 * DEG_TO_RAD
	private const val SIGMA_GRAV_PITCH_SH_RAD: Double = 4.0 * DEG_TO_RAD
	private const val SIGMA_GRAV_ROLL_TH_RAD: Double = 6.0 * DEG_TO_RAD
	private const val SIGMA_GRAV_PITCH_TH_RAD: Double = 4.5 * DEG_TO_RAD

	private const val SIGMA_ID_TW_RAD: Double = 45.0 * DEG_TO_RAD
	private const val SIGMA_ID_ROLL_TH_RAD: Double = 10.0 * DEG_TO_RAD
	private const val SIGMA_ID_ROLL_SH_RAD: Double = 4.5 * DEG_TO_RAD
	private const val SIGMA_ID_PITCH_RAD: Double = 5.5 * DEG_TO_RAD

	private const val Q_WALK_TW_RAD: Double = 0.14 * DEG_TO_RAD
	private const val Q_WALK_PR_RAD: Double = 0.08 * DEG_TO_RAD

	private const val C_GRAV_RAD: Double = 6.0 * DEG_TO_RAD
	private const val MAX_STEP_RAD: Double = 25.0 * DEG_TO_RAD
	private const val CONV_TOL_RAD: Double = 0.003 * DEG_TO_RAD
	private const val CAUCHY_C: Double = 2.5
	private const val CAUCHY_C2: Double = CAUCHY_C * CAUCHY_C

	private const val INV_S_TW2: Double = 1.0 / (SIGMA_TW_RAD * SIGMA_TW_RAD)
	private const val INV_S_DR2: Double = 1.0 / (SIGMA_DROLL_RAD * SIGMA_DROLL_RAD)
	private const val INV_S_PTH2: Double = 1.0 / (SIGMA_PLANE_TH_RAD * SIGMA_PLANE_TH_RAD)
	private const val INV_S_PSH2: Double = 1.0 / (SIGMA_PLANE_SH_RAD * SIGMA_PLANE_SH_RAD)
	private const val INV_G_TH_R2: Double = 1.0 / (SIGMA_GRAV_ROLL_TH_RAD * SIGMA_GRAV_ROLL_TH_RAD)
	private const val INV_G_TH_P2: Double = 1.0 / (SIGMA_GRAV_PITCH_TH_RAD * SIGMA_GRAV_PITCH_TH_RAD)
	private const val INV_G_SH_R2: Double = 1.0 / (SIGMA_GRAV_ROLL_SH_RAD * SIGMA_GRAV_ROLL_SH_RAD)
	private const val INV_G_SH_P2: Double = 1.0 / (SIGMA_GRAV_PITCH_SH_RAD * SIGMA_GRAV_PITCH_SH_RAD)

	private val LEG_SLOTS: IntArray = intArrayOf(
		CalibV34Contracts.IMU_L_TH,
		CalibV34Contracts.IMU_R_TH,
		CalibV34Contracts.IMU_L_SH,
		CalibV34Contracts.IMU_R_SH,
	)

	/**
	 * Precomputed r_right-independent 50 Hz quantities for fast R11 flip scans.
	 * Uses strictly scalar SoA `DoubleArray(n50)` (`<= 317 KiB` @ 792 s).
	 */
	internal class FastScanCache(
		val precond: CalibV34PrecondResult,
		val rStand: Array<DoubleArray>,
		val idx50: IntArray,
		val t50: DoubleArray,
		val dt50: DoubleArray,
		val clean50NsByImu: Array<BooleanArray?>,
		val finRt50ByImu: Array<BooleanArray?>,
		val intervalOkLeft: BooleanArray?,
		val intervalOkRight: BooleanArray?,
		val wRt50X: Array<DoubleArray?>,
		val wRt50Y: Array<DoubleArray?>,
		val wRt50Z: Array<DoubleArray?>,
	)

	private class Grid50(
		val idx50: IntArray,
		val t50: DoubleArray,
		val dt50: DoubleArray,
	) {
		val n50: Int get() = idx50.size
	}

	private class ProcessData(
		val picks: IntArray,
		val tk: DoubleArray,
		val knotOfFrame: IntArray,
		val nearest: IntArray,
		val fraction: DoubleArray,
		val basis: Array<DoubleArray>, // K x (6*3=18)
	) {
		val kCount: Int get() = picks.size
	}

	private class PairSolveOut(
		val obsDyn: Double,
		val mThMean: DoubleArray,
		val mShMean: DoubleArray,
	)

	/** Exact SO(3) decomposition `M = Ry(alpha) @ exp([dx, 0, dz])` into `[alpha, dx, dz]`. */
	fun decomposeRyExpDxz(m: DoubleArray, outAlphaDxDz: DoubleArray) {
		val r9 = DoubleArray(9)
		IkMath.projectToSo3InPlace(m, 0, r9, 0, DoubleArray(9), DoubleArray(9), DoubleArray(9), DoubleArray(3))
		val m10 = r9[3]
		val m11 = r9[4].coerceIn(-1.0, 1.0)
		val m12 = r9[5]
		val sTh = hypot(m10, m12)
		val th = atan2(sTh, m11)
		val dx: Double
		val dz: Double
		if (th < 1e-10) {
			dx = -m12
			dz = m10
		} else {
			val scale = th / max(sTh, 1e-15)
			dx = -m12 * scale
			dz = m10 * scale
		}
		val rTilt = DoubleArray(9)
		val rYaw = DoubleArray(9)
		so3ExpDxz(dx, dz, rTilt)
		IkMath.mat3MulTransB(r9, 0, rTilt, 0, rYaw, 0)
		val alpha = atan2(rYaw[2] - rYaw[6], rYaw[0] + rYaw[8])
		outAlphaDxDz[0] = alpha
		outAlphaDxDz[1] = dx
		outAlphaDxDz[2] = dz
	}

	/** Re-align `Ry(alpha)` against clipped `(dxC, dzC)` via exact closed-form `atan2`. */
	fun clipRefitAlpha(m: DoubleArray, dxC: Double, dzC: Double): Double {
		val r9 = DoubleArray(9)
		IkMath.projectToSo3InPlace(m, 0, r9, 0, DoubleArray(9), DoubleArray(9), DoubleArray(9), DoubleArray(3))
		val rTilt = DoubleArray(9)
		val rYaw = DoubleArray(9)
		so3ExpDxz(dxC, dzC, rTilt)
		IkMath.mat3MulTransB(r9, 0, rTilt, 0, rYaw, 0)
		return atan2(rYaw[2] - rYaw[6], rYaw[0] + rYaw[8])
	}

	/**
	 * Exact 3x3 row-major Jacobian `d(delta_M) / d(alpha, dx, dz)` for
	 * `M = Ry(alpha) @ exp([dx, 0, dz])`, used by Brick 5 (`R12`) to embed 6x6 `H_dyn`.
	 */
	fun rightTangentJacForRRight(dx: Double, dz: Double, out9: DoubleArray) {
		val rTilt = DoubleArray(9)
		so3ExpDxz(dx, dz, rTilt)
		// col 0: R_tilt^T @ [0, 1, 0] == row 1 of R_tilt
		out9[0] = rTilt[3]
		out9[3] = rTilt[4]
		out9[6] = rTilt[5]
		val th = hypot(dx, dz)
		val c1: Double
		val c2: Double
		if (th < 1e-8) {
			c1 = 0.5
			c2 = 0.0
		} else {
			val th2 = th * th
			c1 = (1.0 - cos(th)) / th2
			c2 = (th - sin(th)) / (th2 * th)
		}
		// Jr = I - c1 * V + c2 * V^2; col 1 = Jr[:, 0], col 2 = Jr[:, 2]
		out9[1] = 1.0 - c2 * dz * dz
		out9[4] = -c1 * dz
		out9[7] = c2 * dx * dz
		out9[2] = c2 * dx * dz
		out9[5] = c1 * dx
		out9[8] = 1.0 - c2 * dx * dx
	}

	/** Evaluate R8's per-slot yaw drift `dpsi(tS)` cleanly across `linear`, `spline_t0`, `zero`. */
	fun evalDriftOnR8(r8: CalibV34BodyResult, imuSlot: Int, tS: Double, t0S: Double): Double {
		if (r8.driftMode == "zero" || imuSlot !in 0 until CalibV34Contracts.NUM_IMU) return 0.0
		val coeffs = r8.driftCoeffs[imuSlot]
		if (coeffs.isEmpty()) return 0.0
		val knotT = r8.knotT
		if (r8.driftMode == "linear" && coeffs.size == 1) {
			return coeffs[0] * (tS - t0S)
		}
		val nK = knotT.size
		if (nK == 0) return 0.0
		if (coeffs.size == nK) {
			return interpLinear(tS, knotT, coeffs)
		}
		if (coeffs.size == nK - 1 && nK >= 2) {
			val tRef = t0S.coerceIn(knotT[0], knotT[nK - 1])
			var fixedK = 0
			var bestD = abs(knotT[0] - tRef)
			for (k in 1 until nK) {
				val d = abs(knotT[k] - tRef)
				if (d < bestD) {
					bestD = d
					fixedK = k
				}
			}
			val full = DoubleArray(nK)
			var ci = 0
			for (k in 0 until nK) {
				if (k != fixedK) full[k] = coeffs[ci++]
			}
			val raw = interpLinear(tS, knotT, full)
			return if (r8.driftMode == "spline_t0") raw - interpLinear(tRef, knotT, full) else raw
		}
		return 0.0
	}

	fun solveLegMounts(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		segmentMask: CalibV34SegmentMask,
		rStand: Array<DoubleArray>,
		phiRad: DoubleArray,
		psi0Rad: Double,
		torsoDyRad: DoubleArray,
		torsoDxRad: DoubleArray,
		torsoDzRad: DoubleArray,
		driftEval: (imuSlot: Int, tS: Double) -> Double,
	): CalibV34P8Result {
		val nGrid = precond.nGrid
		if (nGrid < 10) return CalibV34P8Result(emptyMap(), 0.0, 0.0, 0.0, 0)
		val dtS = if (balance.dtS > 1e-6) balance.dtS else CalibV34Contracts.DT_GRID
		val grid = build50HzGrid(nGrid, dtS)

		val hipPresent = isImuPresent(precond, CalibV34Contracts.IMU_HIP)
		val chPresent = isImuPresent(precond, CalibV34Contracts.IMU_CHEST)
		if (!hipPresent || !chPresent) {
			return CalibV34P8Result(emptyMap(), 0.0, 0.0, 0.0, grid.n50)
		}

		// Effective right-side matrices: R_right_eff[s] = R_stand[s]^T @ pre_rr[s]
		val rRightEff = arrayOfNulls<DoubleArray>(CalibV34Contracts.NUM_IMU)
		val drift50 = arrayOfNulls<DoubleArray>(CalibV34Contracts.NUM_IMU)
		val valid50 = arrayOfNulls<BooleanArray>(CalibV34Contracts.NUM_IMU)
		val slotsToPrep = intArrayOf(
			CalibV34Contracts.IMU_HIP,
			CalibV34Contracts.IMU_CHEST,
			CalibV34Contracts.IMU_L_TH,
			CalibV34Contracts.IMU_R_TH,
			CalibV34Contracts.IMU_L_SH,
			CalibV34Contracts.IMU_R_SH,
		)
		val rTmp1 = DoubleArray(9)
		val rTmp2 = DoubleArray(9)
		val preRr = DoubleArray(9)
		for (slot in slotsToPrep) {
			if (!isImuPresent(precond, slot)) continue
			if (slot == CalibV34Contracts.IMU_HIP || slot == CalibV34Contracts.IMU_CHEST) {
				IkMath.rotYMat3(psi0Rad + torsoDyRad[slot] - phiRad[slot], rTmp1, 0)
				so3ExpDxz(torsoDxRad[slot], torsoDzRad[slot], rTmp2)
				IkMath.mat3Mul(rTmp1, 0, rTmp2, 0, preRr, 0)
			} else {
				IkMath.rotYMat3(psi0Rad - phiRad[slot], preRr, 0)
			}
			val eff = DoubleArray(9)
			IkMath.mat3MulTransA(rStand[slot], 0, preRr, 0, eff, 0)
			rRightEff[slot] = eff

			val dArr = DoubleArray(grid.n50)
			for (k in 0 until grid.n50) dArr[k] = driftEval(slot, grid.t50[k])
			drift50[slot] = dArr
			valid50[slot] = buildClean50Ns(precond, regimes, balance, segmentMask, grid, slot)
		}

		// Precompute HIP & CHEST W[1,1] (Ry leaves row 1 invariant -> dot(R_raw[row 1], eff[col 1]))
		val ryHip = computeRow1Col1(precond, CalibV34Contracts.IMU_HIP, rRightEff[CalibV34Contracts.IMU_HIP]!!, grid)
		val ryCh = computeRow1Col1(precond, CalibV34Contracts.IMU_CHEST, rRightEff[CalibV34Contracts.IMU_CHEST]!!, grid)

		// Bilateral calm upright straight-stance gate when all 4 legs are present
		var bilateralGate: DoubleArray? = null
		var standSBi = 0.0
		val all4Legs = rRightEff[CalibV34Contracts.IMU_L_TH] != null &&
			rRightEff[CalibV34Contracts.IMU_R_TH] != null &&
			rRightEff[CalibV34Contracts.IMU_L_SH] != null &&
			rRightEff[CalibV34Contracts.IMU_R_SH] != null
		if (all4Legs) {
			val gate = DoubleArray(grid.n50)
			standSBi = computeBilateralStandGate(
				precond, rRightEff, phiRad, drift50, grid, valid50, ryHip, ryCh, gate,
			)
			bilateralGate = gate
		}

		val slotsOut = LinkedHashMap<Int, CalibV34P8SlotMount>(4)
		var leftObsDyn = 0.0
		var rightObsDyn = 0.0
		val decomp = DoubleArray(3)
		for (side in 0..1) {
			val th = if (side == 0) CalibV34Contracts.IMU_L_TH else CalibV34Contracts.IMU_R_TH
			val sh = if (side == 0) CalibV34Contracts.IMU_L_SH else CalibV34Contracts.IMU_R_SH
			val effTh = rRightEff[th] ?: continue
			val effSh = rRightEff[sh] ?: continue
			val ivOk = buildIntervalOk(precond, balance, segmentMask, grid, th, sh)
			val vPair = BooleanArray(grid.n50)
			val vHip = valid50[CalibV34Contracts.IMU_HIP]!!
			val vCh = valid50[CalibV34Contracts.IMU_CHEST]!!
			val vTh = valid50[th]!!
			val vSh = valid50[sh]!!
			for (k in 0 until grid.n50) {
				vPair[k] = vHip[k] && vCh[k] && vTh[k] && vSh[k]
			}
			val solved = solveOneLegPair(
				precond, grid, th, sh, effTh, effSh, phiRad[th], phiRad[sh],
				drift50[th]!!, drift50[sh]!!, ryHip, ryCh, vPair, ivOk, bilateralGate,
			)
			if (side == 0) leftObsDyn = solved.obsDyn else rightObsDyn = solved.obsDyn
			decomposeRyExpDxz(solved.mThMean, decomp)
			slotsOut[th] = CalibV34P8SlotMount(th, decomp[0], decomp[1], decomp[2], solved.mThMean)
			decomposeRyExpDxz(solved.mShMean, decomp)
			slotsOut[sh] = CalibV34P8SlotMount(sh, decomp[0], decomp[1], decomp[2], solved.mShMean)
		}

		return CalibV34P8Result(slotsOut, leftObsDyn, rightObsDyn, standSBi, grid.n50)
	}

	/** Precompute r_right-independent 50 Hz angular velocities ONCE per R11 flip scan. */
	fun buildFastScanCache(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		segmentMask: CalibV34SegmentMask,
		rStand: Array<DoubleArray>,
	): FastScanCache? {
		val nGrid = precond.nGrid
		if (nGrid < 10) return null
		val dtS = if (balance.dtS > 1e-6) balance.dtS else CalibV34Contracts.DT_GRID
		val grid = build50HzGrid(nGrid, dtS)
		val clean50 = arrayOfNulls<BooleanArray>(CalibV34Contracts.NUM_IMU)
		val finRt50 = arrayOfNulls<BooleanArray>(CalibV34Contracts.NUM_IMU)
		val wX = arrayOfNulls<DoubleArray>(CalibV34Contracts.NUM_IMU)
		val wY = arrayOfNulls<DoubleArray>(CalibV34Contracts.NUM_IMU)
		val wZ = arrayOfNulls<DoubleArray>(CalibV34Contracts.NUM_IMU)
		val slots = intArrayOf(
			CalibV34Contracts.IMU_HIP,
			CalibV34Contracts.IMU_CHEST,
			CalibV34Contracts.IMU_L_TH,
			CalibV34Contracts.IMU_R_TH,
			CalibV34Contracts.IMU_L_SH,
			CalibV34Contracts.IMU_R_SH,
		)
		val zeroDrift = DoubleArray(grid.n50)
		val rStandT = DoubleArray(9)
		for (slot in slots) {
			if (!isImuPresent(precond, slot)) continue
			clean50[slot] = buildClean50Ns(precond, regimes, balance, segmentMask, grid, slot)
			val fin = buildFin50(precond, grid, slot)
			finRt50[slot] = fin
			if (slot in LEG_SLOTS) {
				transpose3(rStand[slot], rStandT)
				val ox = DoubleArray(grid.n50)
				val oy = DoubleArray(grid.n50)
				val oz = DoubleArray(grid.n50)
				computeWorldAngVelStreaming(precond, slot, rStandT, 0.0, zeroDrift, grid, fin, ox, oy, oz)
				wX[slot] = ox
				wY[slot] = oy
				wZ[slot] = oz
			}
		}
		val hasTorso = clean50[CalibV34Contracts.IMU_HIP] != null && clean50[CalibV34Contracts.IMU_CHEST] != null
		val ivL = if (hasTorso && clean50[CalibV34Contracts.IMU_L_TH] != null && clean50[CalibV34Contracts.IMU_L_SH] != null) {
			buildIntervalOk(precond, balance, segmentMask, grid, CalibV34Contracts.IMU_L_TH, CalibV34Contracts.IMU_L_SH)
		} else {
			null
		}
		val ivR = if (hasTorso && clean50[CalibV34Contracts.IMU_R_TH] != null && clean50[CalibV34Contracts.IMU_R_SH] != null) {
			buildIntervalOk(precond, balance, segmentMask, grid, CalibV34Contracts.IMU_R_TH, CalibV34Contracts.IMU_R_SH)
		} else {
			null
		}
		return FastScanCache(
			precond, rStand, grid.idx50, grid.t50, grid.dt50, clean50, finRt50, ivL, ivR, wX, wY, wZ,
		)
	}

	fun evalDynamicPair(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		segmentMask: CalibV34SegmentMask,
		r8: CalibV34BodyResult,
		side: Int,
		computeHessian: Boolean = false,
	): CalibV34P8PairEval {
		val nGrid = precond.nGrid
		if (nGrid < 10) return unavailableEval(side)
		val dtS = if (balance.dtS > 1e-6) balance.dtS else CalibV34Contracts.DT_GRID
		val t0S = regimes.standAnchorIdx * dtS
		val th = if (side == 0) CalibV34Contracts.IMU_L_TH else CalibV34Contracts.IMU_R_TH
		val sh = if (side == 0) CalibV34Contracts.IMU_L_SH else CalibV34Contracts.IMU_R_SH
		if (!isImuPresent(precond, CalibV34Contracts.IMU_HIP) ||
			!isImuPresent(precond, CalibV34Contracts.IMU_CHEST) ||
			!isImuPresent(precond, th) ||
			!isImuPresent(precond, sh)
		) {
			return unavailableEval(side)
		}
		val grid = build50HzGrid(nGrid, dtS)
		val cleanHip = buildClean50Ns(precond, regimes, balance, segmentMask, grid, CalibV34Contracts.IMU_HIP)
		val cleanCh = buildClean50Ns(precond, regimes, balance, segmentMask, grid, CalibV34Contracts.IMU_CHEST)
		val cleanTh = buildClean50Ns(precond, regimes, balance, segmentMask, grid, th)
		val cleanSh = buildClean50Ns(precond, regimes, balance, segmentMask, grid, sh)
		val finHip = buildFin50(precond, grid, CalibV34Contracts.IMU_HIP)
		val finCh = buildFin50(precond, grid, CalibV34Contracts.IMU_CHEST)
		val finTh = buildFin50(precond, grid, th)
		val finSh = buildFin50(precond, grid, sh)
		val ivOk = buildIntervalOk(precond, balance, segmentMask, grid, th, sh)
		val driftTh = DoubleArray(grid.n50)
		val driftSh = DoubleArray(grid.n50)
		for (k in 0 until grid.n50) {
			driftTh[k] = evalDriftOnR8(r8, th, grid.t50[k], t0S)
			driftSh[k] = evalDriftOnR8(r8, sh, grid.t50[k], t0S)
		}
		return evalDynamicPairCore(
			precond, r8.rStand, grid, side, th, sh,
			r8.psiBody0Rad, r8.phiRad, r8.dyRad, r8.dxRad, r8.dzRad,
			driftTh, driftSh,
			cleanHip, cleanCh, cleanTh, cleanSh,
			finHip, finCh, finTh, finSh, ivOk,
			null, null, null, null, null, null,
			computeHessian,
		)
	}

	/** Fast R11 evaluation reusing precomputed `w_rt_50` from [buildFastScanCache]. */
	fun evalDynamicPairFast(
		cache: FastScanCache,
		psi0Rad: Double,
		phiRad: DoubleArray,
		dyRad: DoubleArray,
		dxRad: DoubleArray,
		dzRad: DoubleArray,
		driftEval: (imuSlot: Int, tS: Double) -> Double,
		side: Int,
		computeHessian: Boolean = false,
	): CalibV34P8PairEval {
		val th = if (side == 0) CalibV34Contracts.IMU_L_TH else CalibV34Contracts.IMU_R_TH
		val sh = if (side == 0) CalibV34Contracts.IMU_L_SH else CalibV34Contracts.IMU_R_SH
		val cleanHip = cache.clean50NsByImu[CalibV34Contracts.IMU_HIP] ?: return unavailableEval(side)
		val cleanCh = cache.clean50NsByImu[CalibV34Contracts.IMU_CHEST] ?: return unavailableEval(side)
		val cleanTh = cache.clean50NsByImu[th] ?: return unavailableEval(side)
		val cleanSh = cache.clean50NsByImu[sh] ?: return unavailableEval(side)
		val ivOk = (if (side == 0) cache.intervalOkLeft else cache.intervalOkRight) ?: return unavailableEval(side)
		val grid = Grid50(cache.idx50, cache.t50, cache.dt50)
		val driftTh = DoubleArray(grid.n50)
		val driftSh = DoubleArray(grid.n50)
		for (k in 0 until grid.n50) {
			driftTh[k] = driftEval(th, grid.t50[k])
			driftSh[k] = driftEval(sh, grid.t50[k])
		}
		return evalDynamicPairCore(
			cache.precond, cache.rStand, grid, side, th, sh,
			psi0Rad, phiRad, dyRad, dxRad, dzRad,
			driftTh, driftSh,
			cleanHip, cleanCh, cleanTh, cleanSh,
			cache.finRt50ByImu[CalibV34Contracts.IMU_HIP]!!,
			cache.finRt50ByImu[CalibV34Contracts.IMU_CHEST]!!,
			cache.finRt50ByImu[th]!!,
			cache.finRt50ByImu[sh]!!,
			ivOk,
			cache.wRt50X[th], cache.wRt50Y[th], cache.wRt50Z[th],
			cache.wRt50X[sh], cache.wRt50Y[sh], cache.wRt50Z[sh],
			computeHessian,
		)
	}

	// -------------------------------------------------------------------------
	// Dynamic pair evaluation core (R11 & R12)
	// -------------------------------------------------------------------------

	private fun evalDynamicPairCore(
		precond: CalibV34PrecondResult,
		rStand: Array<DoubleArray>,
		grid: Grid50,
		side: Int,
		th: Int,
		sh: Int,
		psi0Rad: Double,
		phiRad: DoubleArray,
		dyRad: DoubleArray,
		dxRad: DoubleArray,
		dzRad: DoubleArray,
		driftTh: DoubleArray,
		driftSh: DoubleArray,
		cleanHip: BooleanArray,
		cleanCh: BooleanArray,
		cleanTh: BooleanArray,
		cleanSh: BooleanArray,
		finHip: BooleanArray,
		finCh: BooleanArray,
		finTh: BooleanArray,
		finSh: BooleanArray,
		ivOk: BooleanArray,
		wRtThX: DoubleArray?,
		wRtThY: DoubleArray?,
		wRtThZ: DoubleArray?,
		wRtShX: DoubleArray?,
		wRtShY: DoubleArray?,
		wRtShZ: DoubleArray?,
		computeHessian: Boolean,
	): CalibV34P8PairEval {
		val n50 = grid.n50
		val effHip = buildRRightEff(rStand[CalibV34Contracts.IMU_HIP], psi0Rad, phiRad[CalibV34Contracts.IMU_HIP], dyRad[CalibV34Contracts.IMU_HIP], dxRad[CalibV34Contracts.IMU_HIP], dzRad[CalibV34Contracts.IMU_HIP])
		val effCh = buildRRightEff(rStand[CalibV34Contracts.IMU_CHEST], psi0Rad, phiRad[CalibV34Contracts.IMU_CHEST], dyRad[CalibV34Contracts.IMU_CHEST], dxRad[CalibV34Contracts.IMU_CHEST], dzRad[CalibV34Contracts.IMU_CHEST])
		val effTh = buildRRightEff(rStand[th], psi0Rad, phiRad[th], dyRad[th], dxRad[th], dzRad[th])
		val effSh = buildRRightEff(rStand[sh], psi0Rad, phiRad[sh], dyRad[sh], dxRad[sh], dzRad[sh])

		val ryHip = computeRow1Col1(precond, CalibV34Contracts.IMU_HIP, effHip, grid)
		val ryCh = computeRow1Col1(precond, CalibV34Contracts.IMU_CHEST, effCh, grid)

		val wThX = DoubleArray(n50)
		val wThY = DoubleArray(n50)
		val wThZ = DoubleArray(n50)
		val wShX = DoubleArray(n50)
		val wShY = DoubleArray(n50)
		val wShZ = DoubleArray(n50)
		if (wRtThX != null && wRtThY != null && wRtThZ != null && wRtShX != null && wRtShY != null && wRtShZ != null) {
			rotateCachedOmega(wRtThX, wRtThY, wRtThZ, phiRad[th], driftTh, grid.t50, wThX, wThY, wThZ)
			rotateCachedOmega(wRtShX, wRtShY, wRtShZ, phiRad[sh], driftSh, grid.t50, wShX, wShY, wShZ)
		} else {
			computeWorldAngVelStreaming(precond, th, effTh, phiRad[th], driftTh, grid, finTh, wThX, wThY, wThZ)
			computeWorldAngVelStreaming(precond, sh, effSh, phiRad[sh], driftSh, grid, finSh, wShX, wShY, wShZ)
		}

		val cosPhi = DoubleArray(n50)
		val phiKnee = DoubleArray(n50)
		val ryTh = DoubleArray(n50)
		val sTh = precond.sensors[CalibV34Contracts.imuToSensor(th)]!!
		val sSh = precond.sensors[CalibV34Contracts.imuToSensor(sh)]!!
		val rTh = DoubleArray(9)
		val rSh = DoubleArray(9)
		val rTmp = DoubleArray(9)
		for (k in 0 until n50) {
			val gi = grid.idx50[k]
			evalWorldMat3(sTh, gi, effTh, phiRad[th] - driftTh[k], rTmp, rTh)
			evalWorldMat3(sSh, gi, effSh, phiRad[sh] - driftSh[k], rTmp, rSh)
			ryTh[k] = rTh[4]
			val c = (rTh[1] * rSh[1] + rTh[4] * rSh[4] + rTh[7] * rSh[7]).coerceIn(-1.0, 1.0)
			cosPhi[k] = c
			phiKnee[k] = acos(c)
		}

		val dphiDt = computeCentralDphiDt(phiKnee, grid.t50, finTh, finSh)
		val hDyn = if (computeHessian) DoubleArray(36) else null
		val rc = DoubleArray(9)
		val utV = DoubleArray(3)
		val usV = DoubleArray(3)

		var velEffTotal = 0.0
		var planeEffTotal = 0.0
		var devR11C25 = 0.0
		var rssR11 = 0.0
		var effN = 0.0

		for (k in 0 until n50) {
			val validPair = cleanHip[k] &&
				cleanCh[k] &&
				cleanTh[k] &&
				cleanSh[k] &&
				finHip[k] &&
				finCh[k] &&
				finTh[k] &&
				finSh[k]
			if (!validPair) continue

			val qUp = smoothstep((ryHip[k] - 0.65) / 0.20) *
				smoothstep((ryCh[k] - 0.65) / 0.20) *
				smoothstep((ryTh[k] - 0.45) / 0.25)
			val phiDeg = phiKnee[k] * RAD_TO_DEG
			val qPhi = smoothstep((phiDeg - 14.0) / 6.0) * (1.0 - smoothstep((phiDeg - 50.0) / 6.0))
			val dtEff = grid.dt50[k].coerceIn(0.0, 0.10) / P8_TAU_EFF_S
			val wp = qUp * qPhi * dtEff
			planeEffTotal += wp

			val wrx = wShX[k] - wThX[k]
			val wry = wShY[k] - wThY[k]
			val wrz = wShZ[k] - wThZ[k]
			val spdRel = sqrt(wrx * wrx + wry * wry + wrz * wrz)
			val dphi = dphiDt[k]
			val stencil = k > 0 && k < n50 - 1 && ivOk[k - 1] && ivOk[k]
			val wv = if (stencil) {
				val qSpd = smoothstep((spdRel * RAD_TO_DEG - 22.0) / 16.0)
				val flexShare = abs(dphi) / max(spdRel, 1e-6)
				val qShare = smoothstep((flexShare - 0.30) / 0.25)
				val qDphi = smoothstep((abs(dphi) * RAD_TO_DEG - 15.0) / 15.0)
				wp * qSpd * qShare * qDphi
			} else {
				0.0
			}
			velEffTotal += wv

			if (wv <= 1e-4 && wp <= 1e-4) continue
			val gi = grid.idx50[k]
			evalWorldMat3(sTh, gi, effTh, phiRad[th] - driftTh[k], rTmp, rTh)
			evalWorldMat3(sSh, gi, effSh, phiRad[sh] - driftSh[k], rTmp, rSh)

			if (wv > 1e-4) {
				val invSpd = (if (dphi >= 0.0) -1.0 else 1.0) / max(spdRel, 1e-8)
				val ux = wrx * invSpd
				val uy = wry * invSpd
				val uz = wrz * invSpd
				IkMath.mat3MulTransVec(rTh, 0, ux, uy, uz, utV, 0)
				IkMath.mat3MulTransVec(rSh, 0, ux, uy, uz, usV, 0)
				val cphi = cosPhi[k]

				val utXz = hypot(utV[0], utV[2])
				val rTwT = utXz * atan2(utV[2], utV[0])
				val zT = wv * (rTwT / SIGMA_TW_RAD) * (rTwT / SIGMA_TW_RAD)
				devR11C25 += 0.5 * CAUCHY_C2 * ln1p(zT / CAUCHY_C2)
				rssR11 += zT

				val usXz = hypot(usV[0], usV[2])
				val rTwS = usXz * atan2(usV[2], usV[0])
				val zS = wv * (rTwS / SIGMA_TW_RAD) * (rTwS / SIGMA_TW_RAD)
				devR11C25 += 0.5 * CAUCHY_C2 * ln1p(zS / CAUCHY_C2)
				rssR11 += zS

				val rDr = utV[1] - cphi * usV[1]
				val zDr = wv * (rDr / SIGMA_DROLL_RAD) * (rDr / SIGMA_DROLL_RAD)
				devR11C25 += 0.5 * CAUCHY_C2 * ln1p(zDr / CAUCHY_C2)
				rssR11 += zDr
				effN += 3.0 * wv

				if (hDyn != null) {
					val rwT = wv * INV_S_TW2 / (1.0 + (rTwT / CAUCHY_TW_RAD) * (rTwT / CAUCHY_TW_RAD))
					hDyn[1 * 6 + 1] += rwT * utXz * utXz
					val rwS = wv * INV_S_TW2 / (1.0 + (rTwS / CAUCHY_TW_RAD) * (rTwS / CAUCHY_TW_RAD))
					hDyn[4 * 6 + 4] += rwS * usXz * usXz
					val rwDr = wv * INV_S_DR2 / (1.0 + (rDr / CAUCHY_DROLL_RAD) * (rDr / CAUCHY_DROLL_RAD))
					val jDr = 0.5 * (utV[0] + cphi * usV[0])
					val wj2 = rwDr * jDr * jDr
					hDyn[2 * 6 + 2] += wj2
					hDyn[5 * 6 + 5] += wj2
					hDyn[2 * 6 + 5] -= wj2
					hDyn[5 * 6 + 2] -= wj2
				}
			}

			if (wp > 1e-4) {
				IkMath.mat3MulTransA(rTh, 0, rSh, 0, rc, 0)
				if (rc[7] < 0.15) {
					val rBt = rc[1]
					val zBt = wp * (rBt / SIGMA_PLANE_TH_RAD) * (rBt / SIGMA_PLANE_TH_RAD)
					devR11C25 += 0.5 * CAUCHY_C2 * ln1p(zBt / CAUCHY_C2)
					rssR11 += zBt

					val rBs = rc[3]
					val zBs = wp * (rBs / SIGMA_PLANE_SH_RAD) * (rBs / SIGMA_PLANE_SH_RAD)
					devR11C25 += 0.5 * CAUCHY_C2 * ln1p(zBs / CAUCHY_C2)
					rssR11 += zBs
					effN += 2.0 * wp

					if (hDyn != null) {
						val rwBt = wp * INV_S_PTH2 / (1.0 + (rBt / CAUCHY_PLANE_RAD) * (rBt / CAUCHY_PLANE_RAD))
						val j1 = -rc[7]
						val j2Bt = 0.5 * (rc[4] + rc[0])
						addRank1Sym6(hDyn, rwBt, 1, j1, 2, j2Bt, 5, -j2Bt)

						val rwBs = wp * INV_S_PSH2 / (1.0 + (rBs / CAUCHY_PLANE_RAD) * (rBs / CAUCHY_PLANE_RAD))
						val j2Bs = -0.5 * (rc[0] + rc[4])
						val j4 = -rc[5]
						addRank1Sym6(hDyn, rwBs, 2, j2Bs, 4, j4, 5, -j2Bs)
					}
				}
			}
		}

		val obsDyn = smoothstep((velEffTotal - 2.0) / 8.0) * smoothstep((planeEffTotal - 3.0) / 10.0)
		if (hDyn != null) symmetrizeInPlace(hDyn, 6)
		return CalibV34P8PairEval(
			available = true,
			side = side,
			obsDyn = obsDyn,
			velEff = velEffTotal,
			planeEff = planeEffTotal,
			devR11C25 = devR11C25,
			rssR11 = rssR11,
			effN = effN,
			hDyn6x6 = hDyn,
		)
	}

	// -------------------------------------------------------------------------
	// Static coupled SO(3) pair solver (_solve_one_leg_pair, sensor_chart=false)
	// -------------------------------------------------------------------------

	private fun solveOneLegPair(
		precond: CalibV34PrecondResult,
		grid: Grid50,
		th: Int,
		sh: Int,
		effTh: DoubleArray,
		effSh: DoubleArray,
		phiTh: Double,
		phiSh: Double,
		driftTh: DoubleArray,
		driftSh: DoubleArray,
		ryHip: DoubleArray,
		ryCh: DoubleArray,
		validPair: BooleanArray,
		intervalOk: BooleanArray,
		bilateralGate: DoubleArray?,
	): PairSolveOut {
		val n50 = grid.n50
		val finTh = buildFin50(precond, grid, th)
		val finSh = buildFin50(precond, grid, sh)
		val wThX = DoubleArray(n50)
		val wThY = DoubleArray(n50)
		val wThZ = DoubleArray(n50)
		val wShX = DoubleArray(n50)
		val wShY = DoubleArray(n50)
		val wShZ = DoubleArray(n50)
		computeWorldAngVelStreaming(precond, th, effTh, phiTh, driftTh, grid, finTh, wThX, wThY, wThZ)
		computeWorldAngVelStreaming(precond, sh, effSh, phiSh, driftSh, grid, finSh, wShX, wShY, wShZ)

		val sTh = precond.sensors[CalibV34Contracts.imuToSensor(th)]!!
		val sSh = precond.sensors[CalibV34Contracts.imuToSensor(sh)]!!
		val cosPhi = DoubleArray(n50)
		val phiKnee = DoubleArray(n50)
		val ryTh = DoubleArray(n50)
		val rySh = DoubleArray(n50)
		val rTh = DoubleArray(9)
		val rSh = DoubleArray(9)
		val rTmp = DoubleArray(9)
		for (k in 0 until n50) {
			val gi = grid.idx50[k]
			evalWorldMat3(sTh, gi, effTh, phiTh - driftTh[k], rTmp, rTh)
			evalWorldMat3(sSh, gi, effSh, phiSh - driftSh[k], rTmp, rSh)
			ryTh[k] = rTh[4]
			rySh[k] = rSh[4]
			val c = (rTh[1] * rSh[1] + rTh[4] * rSh[4] + rTh[7] * rSh[7]).coerceIn(-1.0, 1.0)
			cosPhi[k] = c
			phiKnee[k] = acos(c)
		}

		val dphiDt = computeCentralDphiDt(phiKnee, grid.t50, finTh, finSh)
		val wPlane = DoubleArray(n50)
		val wVel = DoubleArray(n50)
		val wStand = DoubleArray(n50)
		var velEffTotal = 0.0
		var planeEffTotal = 0.0
		var stTotS = 0.0
		var nVelActive = 0
		var nPlnActive = 0
		var nStActive = 0

		for (k in 0 until n50) {
			val vp = validPair[k] && finTh[k] && finSh[k]
			val dtClip = grid.dt50[k].coerceIn(0.0, 0.10)
			if (vp) {
				val qUp = smoothstep((ryHip[k] - 0.65) / 0.20) *
					smoothstep((ryCh[k] - 0.65) / 0.20) *
					smoothstep((ryTh[k] - 0.45) / 0.25)
				val phiDeg = phiKnee[k] * RAD_TO_DEG
				val qPhi = smoothstep((phiDeg - 14.0) / 6.0) * (1.0 - smoothstep((phiDeg - 50.0) / 6.0))
				val wp = qUp * qPhi * (dtClip / P8_TAU_EFF_S)
				wPlane[k] = wp
				planeEffTotal += wp
				if (wp > 1e-4) nPlnActive++

				val stencil = k > 0 && k < n50 - 1 && intervalOk[k - 1] && intervalOk[k]
				if (stencil) {
					val wrx = wShX[k] - wThX[k]
					val wry = wShY[k] - wThY[k]
					val wrz = wShZ[k] - wThZ[k]
					val spdRel = sqrt(wrx * wrx + wry * wry + wrz * wrz)
					val dphi = dphiDt[k]
					val qSpd = smoothstep((spdRel * RAD_TO_DEG - 22.0) / 16.0)
					val qShare = smoothstep((abs(dphi) / max(spdRel, 1e-6) - 0.30) / 0.25)
					val qDphi = smoothstep((abs(dphi) * RAD_TO_DEG - 15.0) / 15.0)
					val wv = wp * qSpd * qShare * qDphi
					wVel[k] = wv
					velEffTotal += wv
					if (wv > 1e-4) nVelActive++
				}
			}

			val ws = if (bilateralGate != null) {
				if (finTh[k] && finSh[k]) bilateralGate[k].coerceIn(0.0, 1.0) * dtClip else 0.0
			} else if (vp) {
				val ryMin = min(min(ryHip[k], ryCh[k]), min(ryTh[k], rySh[k]))
				val qStUp = smoothstep((ryMin - 0.955) / 0.030)
				val spdTh = sqrt(wThX[k] * wThX[k] + wThY[k] * wThY[k] + wThZ[k] * wThZ[k])
				val spdSh = sqrt(wShX[k] * wShX[k] + wShY[k] * wShY[k] + wShZ[k] * wShZ[k])
				val qStW = 1.0 - smoothstep((max(spdTh, spdSh) * RAD_TO_DEG - 10.0) / 8.0)
				val qStPhi = 1.0 - smoothstep((phiKnee[k] * RAD_TO_DEG - 10.0) / 6.0)
				qStUp * qStW * qStPhi * dtClip
			} else {
				0.0
			}
			wStand[k] = ws
			stTotS += ws
			if (ws > 1e-4) nStActive++
		}

		val obsDyn = smoothstep((velEffTotal - 2.0) / 8.0) * smoothstep((planeEffTotal - 3.0) / 10.0)
		if (obsDyn < 1e-3) {
			return PairSolveOut(obsDyn, IkMath.identityMat3(), IkMath.identityMat3())
		}

		val stScale = if (stTotS > 0.25 && obsDyn > 1e-4) obsDyn / stTotS else 0.0
		val tkRaw = buildKnots(grid.t50[0], grid.t50[n50 - 1])
		val proc = buildProcess(grid.t50, tkRaw, wVel, intervalOk)

		// Compact active-frame tables (only frames with w > 1e-4)
		val velIdx = IntArray(nVelActive)
		val uWTh = DoubleArray(nVelActive * 3)
		val uWSh = DoubleArray(nVelActive * 3)
		val plnIdx = IntArray(nPlnActive)
		val rRel0 = DoubleArray(nPlnActive * 9)
		val stIdx = IntArray(nStActive)
		val g0Th = DoubleArray(nStActive * 3)
		val g0Sh = DoubleArray(nStActive * 3)

		var ivC = 0
		var ipC = 0
		var isC = 0
		val uTmp = DoubleArray(3)
		for (k in 0 until n50) {
			val hasV = wVel[k] > 1e-4
			val hasP = wPlane[k] > 1e-4
			val hasS = wStand[k] > 1e-4
			if (!hasV && !hasP && !hasS) continue
			val gi = grid.idx50[k]
			evalWorldMat3(sTh, gi, effTh, phiTh - driftTh[k], rTmp, rTh)
			evalWorldMat3(sSh, gi, effSh, phiSh - driftSh[k], rTmp, rSh)
			if (hasV) {
				velIdx[ivC] = k
				val wrx = wShX[k] - wThX[k]
				val wry = wShY[k] - wThY[k]
				val wrz = wShZ[k] - wThZ[k]
				val invSpd = (if (dphiDt[k] >= 0.0) -1.0 else 1.0) / max(sqrt(wrx * wrx + wry * wry + wrz * wrz), 1e-8)
				val ux = wrx * invSpd
				val uy = wry * invSpd
				val uz = wrz * invSpd
				IkMath.mat3MulTransVec(rTh, 0, ux, uy, uz, uTmp, 0)
				uWTh[ivC * 3] = uTmp[0]
				uWTh[ivC * 3 + 1] = uTmp[1]
				uWTh[ivC * 3 + 2] = uTmp[2]
				IkMath.mat3MulTransVec(rSh, 0, ux, uy, uz, uTmp, 0)
				uWSh[ivC * 3] = uTmp[0]
				uWSh[ivC * 3 + 1] = uTmp[1]
				uWSh[ivC * 3 + 2] = uTmp[2]
				ivC++
			}
			if (hasP) {
				plnIdx[ipC] = k
				IkMath.mat3MulTransA(rTh, 0, rSh, 0, rRel0, ipC * 9)
				ipC++
			}
			if (hasS) {
				stIdx[isC] = k
				g0Th[isC * 3] = -rTh[3]
				g0Th[isC * 3 + 1] = -rTh[4]
				g0Th[isC * 3 + 2] = -rTh[5]
				g0Sh[isC * 3] = -rSh[3]
				g0Sh[isC * 3 + 1] = -rSh[4]
				g0Sh[isC * 3 + 2] = -rSh[5]
				isC++
			}
		}

		return runGaussNewtonChain(
			proc, obsDyn, stScale, cosPhi, wVel, wPlane, wStand,
			velIdx, uWTh, uWSh, plnIdx, rRel0, stIdx, g0Th, g0Sh,
		)
	}

	private fun runGaussNewtonChain(
		proc: ProcessData,
		obsDyn: Double,
		stScale: Double,
		cosPhi: DoubleArray,
		wVel: DoubleArray,
		wPlane: DoubleArray,
		wStand: DoubleArray,
		velIdx: IntArray,
		uWTh: DoubleArray,
		uWSh: DoubleArray,
		plnIdx: IntArray,
		rRel0: DoubleArray,
		stIdx: IntArray,
		g0Th: DoubleArray,
		g0Sh: DoubleArray,
	): PairSolveOut {
		val kCnt = proc.kCount
		val sRatio = 0.25 / max(obsDyn, 1e-3)
		val shrinkMult = (1.0 + sRatio * sRatio) / max(kCnt, 1)
		val idPrec = doubleArrayOf(
			shrinkMult / (SIGMA_ID_PITCH_RAD * SIGMA_ID_PITCH_RAD),
			shrinkMult / (SIGMA_ID_TW_RAD * SIGMA_ID_TW_RAD),
			shrinkMult / (SIGMA_ID_ROLL_TH_RAD * SIGMA_ID_ROLL_TH_RAD),
			shrinkMult / (SIGMA_ID_PITCH_RAD * SIGMA_ID_PITCH_RAD),
			shrinkMult / (SIGMA_ID_TW_RAD * SIGMA_ID_TW_RAD),
			shrinkMult / (SIGMA_ID_ROLL_SH_RAD * SIGMA_ID_ROLL_SH_RAD),
		)

		val nVelByKnot = IntArray(kCnt)
		val nPlnByKnot = IntArray(kCnt)
		for (k in velIdx) nVelByKnot[proc.nearest[k]]++
		for (k in plnIdx) nPlnByKnot[proc.nearest[k]]++

		val startTh = IkMath.identityMat3()
		val startSh = IkMath.identityMat3()
		val controls = DoubleArray(kCnt * 3)
		val uKnot = DoubleArray(kCnt * 6)
		val mThKnot = Array(kCnt) { IkMath.identityMat3() }
		val mShKnot = Array(kCnt) { IkMath.identityMat3() }
		val endsTh = Array(kCnt) { IkMath.identityMat3() }
		val endsSh = Array(kCnt) { IkMath.identityMat3() }
		val gauge = Array(kCnt) { DoubleArray(18) } // 6x3
		val aug = Array(kCnt) { DoubleArray(108) } // 9x12
		val opening = buildOpeningMatrix() // 9x6 constant
		val diag = Array(kCnt) { DoubleArray(144) } // 12x12
		val rhs = Array(kCnt) { DoubleArray(12) }
		val hDynCur = Array(kCnt) { DoubleArray(36) }
		val x0Step = DoubleArray(6)
		val dcStep = DoubleArray(kCnt * 3)
		val exp3 = DoubleArray(9)
		val mTmp = DoubleArray(9)

		for (iter in 0 until 14) {
			for (j in 0 until kCnt) {
				diag[j].fill(0.0)
				rhs[j].fill(0.0)
				hDynCur[j].fill(0.0)
			}
			evalChainKinematics(kCnt, startTh, startSh, controls, proc.basis, uKnot, mThKnot, mShKnot, endsTh, endsSh, gauge, aug)

			accumulateVelObs(proc, uKnot, mThKnot, mShKnot, cosPhi, wVel, velIdx, uWTh, uWSh, diag, rhs, hDynCur)
			accumulatePlaneObs(proc, uKnot, mThKnot, mShKnot, wPlane, plnIdx, rRel0, diag, rhs, hDynCur)
			if (stScale > 0.0 && stIdx.isNotEmpty()) {
				accumulateStandObs(proc, uKnot, mThKnot, mShKnot, wStand, stScale, stIdx, g0Th, g0Sh, gauge, diag, rhs)
			}
			accumulateIdentityPrior(kCnt, mThKnot, mShKnot, gauge, idPrec, diag, rhs)

			val ok = solveChainStep(kCnt, diag, rhs, aug, controls, opening, x0Step, dcStep)
			if (!ok) break

			var maxStep = 0.0
			for (i in 0 until 6) {
				val a = abs(x0Step[i])
				if (a > maxStep) maxStep = a
			}
			for (k in 0 until kCnt) {
				val bk = proc.basis[k]
				val c0 = dcStep[k * 3]
				val c1 = dcStep[k * 3 + 1]
				val c2 = dcStep[k * 3 + 2]
				for (r in 0 until 6) {
					val a = abs(bk[r * 3] * c0 + bk[r * 3 + 1] * c1 + bk[r * 3 + 2] * c2)
					if (a > maxStep) maxStep = a
				}
			}
			val scale = MAX_STEP_RAD / max(MAX_STEP_RAD, maxStep)
			IkMath.so3Exp(scale * x0Step[0], scale * x0Step[1], scale * x0Step[2], exp3, 0)
			IkMath.mat3Mul(startTh, 0, exp3, 0, mTmp, 0)
			System.arraycopy(mTmp, 0, startTh, 0, 9)
			IkMath.so3Exp(scale * x0Step[3], scale * x0Step[4], scale * x0Step[5], exp3, 0)
			IkMath.mat3Mul(startSh, 0, exp3, 0, mTmp, 0)
			System.arraycopy(mTmp, 0, startSh, 0, 9)
			for (i in 0 until kCnt * 3) controls[i] += scale * dcStep[i]
			if (maxStep < CONV_TOL_RAD) break
		}

		// Final knot orientations from updated start + controls
		evalChainKinematics(kCnt, startTh, startSh, controls, proc.basis, uKnot, mThKnot, mShKnot, endsTh, endsSh, gauge, aug)

		// Local 3D Fisher observability per knot (strictly from dynamic H_dyn)
		val weakDiag = doubleArrayOf(
			1.0 / ((15.0 * DEG_TO_RAD) * (15.0 * DEG_TO_RAD)),
			1.0 / ((45.0 * DEG_TO_RAD) * (45.0 * DEG_TO_RAD)),
			1.0 / ((15.0 * DEG_TO_RAD) * (15.0 * DEG_TO_RAD)),
			1.0 / ((15.0 * DEG_TO_RAD) * (15.0 * DEG_TO_RAD)),
			1.0 / ((45.0 * DEG_TO_RAD) * (45.0 * DEG_TO_RAD)),
			1.0 / ((15.0 * DEG_TO_RAD) * (15.0 * DEG_TO_RAD)),
		)
		val obsThK = DoubleArray(kCnt)
		val obsShK = DoubleArray(kCnt)
		val hPlus = DoubleArray(36)
		val l6 = DoubleArray(36)
		val diagInv = DoubleArray(6)
		val z6 = DoubleArray(6)
		for (j in 0 until kCnt) {
			val hj = hDynCur[j]
			var maxAbs = 0.0
			var allFin = true
			for (idx in 0 until 36) {
				val v = hj[idx]
				if (!v.isFinite()) {
					allFin = false
					break
				}
				val av = abs(v)
				if (av > maxAbs) maxAbs = av
			}
			if (!allFin || maxAbs < 1e-10) continue
			System.arraycopy(hj, 0, hPlus, 0, 36)
			for (i in 0 until 6) hPlus[i * 6 + i] += weakDiag[i]
			if (!IkMath.choleskyFactorSpdInPlace(6, hPlus, l6, 1e-12, true)) continue
			IkMath.invertSpdDiagFromCholesky(6, l6, diagInv, z6)
			if (!diagInv[1].isFinite() || !diagInv[4].isFinite()) continue
			val sigTwTh = sqrt(max(1e-12, diagInv[1])) * RAD_TO_DEG
			val sigTwSh = sqrt(max(1e-12, diagInv[4])) * RAD_TO_DEG
			if (nVelByKnot[j] >= 4 || nPlnByKnot[j] >= 6) {
				obsThK[j] = 1.0 / (1.0 + (sigTwTh / 3.0) * (sigTwTh / 3.0))
				obsShK[j] = 1.0 / (1.0 + (sigTwSh / 3.0) * (sigTwSh / 3.0))
			}
		}

		val mThMean = DoubleArray(9)
		val mShMean = DoubleArray(9)
		staticMeanSo3(mThKnot, obsThK, mThMean)
		staticMeanSo3(mShKnot, obsShK, mShMean)
		return PairSolveOut(obsDyn, mThMean, mShMean)
	}

	private fun evalChainKinematics(
		kCnt: Int,
		startTh: DoubleArray,
		startSh: DoubleArray,
		controls: DoubleArray,
		basis: Array<DoubleArray>,
		uKnot: DoubleArray,
		mThKnot: Array<DoubleArray>,
		mShKnot: Array<DoubleArray>,
		endsTh: Array<DoubleArray>,
		endsSh: Array<DoubleArray>,
		gauge: Array<DoubleArray>,
		aug: Array<DoubleArray>,
	) {
		val jr = DoubleArray(9)
		val jb = DoubleArray(9)
		System.arraycopy(startTh, 0, mThKnot[0], 0, 9)
		System.arraycopy(startSh, 0, mShKnot[0], 0, 9)
		for (k in 0 until kCnt) {
			val bk = basis[k]
			val c0 = controls[k * 3]
			val c1 = controls[k * 3 + 1]
			val c2 = controls[k * 3 + 2]
			for (r in 0 until 6) {
				uKnot[k * 6 + r] = bk[r * 3] * c0 + bk[r * 3 + 1] * c1 + bk[r * 3 + 2] * c2
			}
			val dxT = uKnot[k * 6]
			val dyT = uKnot[k * 6 + 1]
			val dzT = uKnot[k * 6 + 2]
			val dxS = uKnot[k * 6 + 3]
			val dyS = uKnot[k * 6 + 4]
			val dzS = uKnot[k * 6 + 5]
			IkMath.so3Exp(dxT, dyT, dzT, endsTh[k], 0)
			IkMath.so3Exp(dxS, dyS, dzS, endsSh[k], 0)
			if (k + 1 < kCnt) {
				if (dxT != 0.0 || dyT != 0.0 || dzT != 0.0) {
					IkMath.mat3Mul(mThKnot[k], 0, endsTh[k], 0, mThKnot[k + 1], 0)
				} else {
					System.arraycopy(mThKnot[k], 0, mThKnot[k + 1], 0, 9)
				}
				if (dxS != 0.0 || dyS != 0.0 || dzS != 0.0) {
					IkMath.mat3Mul(mShKnot[k], 0, endsSh[k], 0, mShKnot[k + 1], 0)
				} else {
					System.arraycopy(mShKnot[k], 0, mShKnot[k + 1], 0, 9)
				}
			}

			val ak = aug[k]
			ak.fill(0.0)
			// Top-left 6x6 = diag(endsTh^T, endsSh^T)
			val et = endsTh[k]
			val es = endsSh[k]
			for (r in 0 until 3) {
				for (c in 0 until 3) {
					ak[r * 12 + c] = et[c * 3 + r]
					ak[(r + 3) * 12 + (c + 3)] = es[c * 3 + r]
				}
			}
			// Middle 3x3 = I_3
			ak[6 * 12 + 6] = 1.0
			ak[7 * 12 + 7] = 1.0
			ak[8 * 12 + 8] = 1.0
			// Top-right 6x3 = [Jr(d_th) @ B_th; Jr(d_sh) @ B_sh]
			rightJacobian3(dxT, dyT, dzT, jr)
			IkMath.mat3Mul(jr, 0, bk, 0, jb, 0)
			for (r in 0 until 3) {
				ak[r * 12 + 9] = jb[r * 3]
				ak[r * 12 + 10] = jb[r * 3 + 1]
				ak[r * 12 + 11] = jb[r * 3 + 2]
			}
			rightJacobian3(dxS, dyS, dzS, jr)
			IkMath.mat3Mul(jr, 0, bk, 9, jb, 0)
			for (r in 0 until 3) {
				ak[(r + 3) * 12 + 9] = jb[r * 3]
				ak[(r + 3) * 12 + 10] = jb[r * 3 + 1]
				ak[(r + 3) * 12 + 11] = jb[r * 3 + 2]
			}
		}

		// Opening gauge transport: gauge[0] = [e0, e3, (e2 + e5)/sqrt(2)]
		val g0 = gauge[0]
		g0.fill(0.0)
		val invSq2 = 1.0 / sqrt(2.0)
		g0[0 * 3 + 0] = 1.0
		g0[3 * 3 + 1] = 1.0
		g0[2 * 3 + 2] = invSq2
		g0[5 * 3 + 2] = invSq2
		for (k in 1 until kCnt) {
			val prev = gauge[k - 1]
			val cur = gauge[k]
			val et = endsTh[k - 1]
			val es = endsSh[k - 1]
			for (r in 0 until 3) {
				for (c in 0 until 3) {
					cur[r * 3 + c] = et[0 * 3 + r] *
						prev[0 * 3 + c] +
						et[1 * 3 + r] *
						prev[1 * 3 + c] +
						et[2 * 3 + r] *
						prev[2 * 3 + c]
					cur[(r + 3) * 3 + c] = es[0 * 3 + r] *
						prev[3 * 3 + c] +
						es[1 * 3 + r] *
						prev[4 * 3 + c] +
						es[2 * 3 + r] *
						prev[5 * 3 + c]
				}
			}
		}
	}

	private fun accumulateVelObs(
		proc: ProcessData,
		uKnot: DoubleArray,
		mThKnot: Array<DoubleArray>,
		mShKnot: Array<DoubleArray>,
		cosPhi: DoubleArray,
		wVel: DoubleArray,
		velIdx: IntArray,
		uWTh: DoubleArray,
		uWSh: DoubleArray,
		diag: Array<DoubleArray>,
		rhs: Array<DoubleArray>,
		hDynCur: Array<DoubleArray>,
	) {
		val pTh = DoubleArray(9)
		val pSh = DoubleArray(9)
		val pathTh = DoubleArray(9)
		val pathSh = DoubleArray(9)
		val tCtrlTh = DoubleArray(9)
		val tCtrlSh = DoubleArray(9)
		val jr = DoubleArray(9)
		val ut = DoubleArray(3)
		val us = DoubleArray(3)
		val jRow = DoubleArray(6)
		val jac = DoubleArray(12)

		for (idx in velIdx.indices) {
			val n = velIdx[idx]
			val j = proc.knotOfFrame[n]
			val nk = proc.nearest[n]
			val fn = proc.fraction[n]
			val wv = wVel[n]
			evalFramePathAndT(fn, j, proc.basis[j], uKnot, mThKnot, mShKnot, pTh, pSh, pathTh, pathSh, tCtrlTh, tCtrlSh, jr)
			IkMath.mat3MulTransVec(pathTh, 0, uWTh[idx * 3], uWTh[idx * 3 + 1], uWTh[idx * 3 + 2], ut, 0)
			IkMath.mat3MulTransVec(pathSh, 0, uWSh[idx * 3], uWSh[idx * 3 + 1], uWSh[idx * 3 + 2], us, 0)

			// A1-th
			val utXz = hypot(ut[0], ut[2])
			val rTwT = utXz * atan2(ut[2], ut[0])
			val rwT = wv * INV_S_TW2 / (1.0 + (rTwT / CAUCHY_TW_RAD) * (rTwT / CAUCHY_TW_RAD))
			jRow.fill(0.0)
			jRow[1] = utXz
			addDynamicRow(jRow, rwT, rTwT, pTh, pSh, tCtrlTh, tCtrlSh, jac, diag[j], rhs[j], hDynCur[nk])

			// A1-sh
			val usXz = hypot(us[0], us[2])
			val rTwS = usXz * atan2(us[2], us[0])
			val rwS = wv * INV_S_TW2 / (1.0 + (rTwS / CAUCHY_TW_RAD) * (rTwS / CAUCHY_TW_RAD))
			jRow.fill(0.0)
			jRow[4] = usXz
			addDynamicRow(jRow, rwS, rTwS, pTh, pSh, tCtrlTh, tCtrlSh, jac, diag[j], rhs[j], hDynCur[nk])

			// A2 differential roll
			val cphi = cosPhi[n]
			val rDr = ut[1] - cphi * us[1]
			val rwDr = wv * INV_S_DR2 / (1.0 + (rDr / CAUCHY_DROLL_RAD) * (rDr / CAUCHY_DROLL_RAD))
			val jDr = 0.5 * (ut[0] + cphi * us[0])
			jRow.fill(0.0)
			jRow[2] = -jDr
			jRow[5] = jDr
			addDynamicRow(jRow, rwDr, rDr, pTh, pSh, tCtrlTh, tCtrlSh, jac, diag[j], rhs[j], hDynCur[nk])
		}
	}

	private fun accumulatePlaneObs(
		proc: ProcessData,
		uKnot: DoubleArray,
		mThKnot: Array<DoubleArray>,
		mShKnot: Array<DoubleArray>,
		wPlane: DoubleArray,
		plnIdx: IntArray,
		rRel0: DoubleArray,
		diag: Array<DoubleArray>,
		rhs: Array<DoubleArray>,
		hDynCur: Array<DoubleArray>,
	) {
		val pTh = DoubleArray(9)
		val pSh = DoubleArray(9)
		val pathTh = DoubleArray(9)
		val pathSh = DoubleArray(9)
		val tCtrlTh = DoubleArray(9)
		val tCtrlSh = DoubleArray(9)
		val jr = DoubleArray(9)
		val tmp = DoubleArray(9)
		val rc = DoubleArray(9)
		val jRow = DoubleArray(6)
		val jac = DoubleArray(12)

		for (idx in plnIdx.indices) {
			val n = plnIdx[idx]
			val j = proc.knotOfFrame[n]
			val nk = proc.nearest[n]
			val fn = proc.fraction[n]
			val wp = wPlane[n]
			evalFramePathAndT(fn, j, proc.basis[j], uKnot, mThKnot, mShKnot, pTh, pSh, pathTh, pathSh, tCtrlTh, tCtrlSh, jr)
			IkMath.mat3MulTransA(pathTh, 0, rRel0, idx * 9, tmp, 0)
			IkMath.mat3Mul(tmp, 0, pathSh, 0, rc, 0)
			if (rc[7] >= 0.15) continue

			// B-th
			val rBt = rc[1]
			val rwBt = wp * INV_S_PTH2 / (1.0 + (rBt / CAUCHY_PLANE_RAD) * (rBt / CAUCHY_PLANE_RAD))
			val jDrBt = 0.5 * (rc[4] + rc[0])
			jRow[0] = 0.0
			jRow[1] = -rc[7]
			jRow[2] = jDrBt
			jRow[3] = 0.0
			jRow[4] = 0.0
			jRow[5] = -jDrBt
			addDynamicRow(jRow, rwBt, rBt, pTh, pSh, tCtrlTh, tCtrlSh, jac, diag[j], rhs[j], hDynCur[nk])

			// B-sh
			val rBs = rc[3]
			val rwBs = wp * INV_S_PSH2 / (1.0 + (rBs / CAUCHY_PLANE_RAD) * (rBs / CAUCHY_PLANE_RAD))
			val jDrBs = -0.5 * (rc[0] + rc[4])
			jRow[0] = 0.0
			jRow[1] = 0.0
			jRow[2] = jDrBs
			jRow[3] = 0.0
			jRow[4] = -rc[5]
			jRow[5] = -jDrBs
			addDynamicRow(jRow, rwBs, rBs, pTh, pSh, tCtrlTh, tCtrlSh, jac, diag[j], rhs[j], hDynCur[nk])
		}
	}

	private fun accumulateStandObs(
		proc: ProcessData,
		uKnot: DoubleArray,
		mThKnot: Array<DoubleArray>,
		mShKnot: Array<DoubleArray>,
		wStand: DoubleArray,
		stScale: Double,
		stIdx: IntArray,
		g0Th: DoubleArray,
		g0Sh: DoubleArray,
		gauge: Array<DoubleArray>,
		diag: Array<DoubleArray>,
		rhs: Array<DoubleArray>,
	) {
		val pTh = DoubleArray(9)
		val pSh = DoubleArray(9)
		val pathTh = DoubleArray(9)
		val pathSh = DoubleArray(9)
		val tCtrlTh = DoubleArray(9)
		val tCtrlSh = DoubleArray(9)
		val jr = DoubleArray(9)
		val gt = DoubleArray(3)
		val gs = DoubleArray(3)
		val jRow = DoubleArray(6)
		val jac = DoubleArray(12)

		for (idx in stIdx.indices) {
			val n = stIdx[idx]
			val j = proc.knotOfFrame[n]
			val fn = proc.fraction[n]
			val ws = wStand[n] * stScale
			evalFramePathAndT(fn, j, proc.basis[j], uKnot, mThKnot, mShKnot, pTh, pSh, pathTh, pathSh, tCtrlTh, tCtrlSh, jr)
			IkMath.mat3MulTransVec(pathTh, 0, g0Th[idx * 3], g0Th[idx * 3 + 1], g0Th[idx * 3 + 2], gt, 0)
			IkMath.mat3MulTransVec(pathSh, 0, g0Sh[idx * 3], g0Sh[idx * 3 + 1], g0Sh[idx * 3 + 2], gs, 0)
			val gj = gauge[j]

			// Thigh roll
			var rw = ws * INV_G_TH_R2 / (1.0 + (gt[0] / C_GRAV_RAD) * (gt[0] / C_GRAV_RAD))
			jRow.fill(0.0)
			jRow[1] = -gt[2]
			jRow[2] = gt[1]
			addStaticRow(jRow, rw, gt[0], pTh, pSh, tCtrlTh, tCtrlSh, gj, jac, diag[j], rhs[j])

			// Thigh pitch
			rw = ws * INV_G_TH_P2 / (1.0 + (gt[2] / C_GRAV_RAD) * (gt[2] / C_GRAV_RAD))
			jRow.fill(0.0)
			jRow[0] = -gt[1]
			jRow[1] = gt[0]
			addStaticRow(jRow, rw, gt[2], pTh, pSh, tCtrlTh, tCtrlSh, gj, jac, diag[j], rhs[j])

			// Shin roll
			rw = ws * INV_G_SH_R2 / (1.0 + (gs[0] / C_GRAV_RAD) * (gs[0] / C_GRAV_RAD))
			jRow.fill(0.0)
			jRow[4] = -gs[2]
			jRow[5] = gs[1]
			addStaticRow(jRow, rw, gs[0], pTh, pSh, tCtrlTh, tCtrlSh, gj, jac, diag[j], rhs[j])

			// Shin pitch
			rw = ws * INV_G_SH_P2 / (1.0 + (gs[2] / C_GRAV_RAD) * (gs[2] / C_GRAV_RAD))
			jRow.fill(0.0)
			jRow[3] = -gs[1]
			jRow[4] = gs[0]
			addStaticRow(jRow, rw, gs[2], pTh, pSh, tCtrlTh, tCtrlSh, gj, jac, diag[j], rhs[j])
		}
	}

	private fun accumulateIdentityPrior(
		kCnt: Int,
		mThKnot: Array<DoubleArray>,
		mShKnot: Array<DoubleArray>,
		gauge: Array<DoubleArray>,
		idPrec: DoubleArray,
		diag: Array<DoubleArray>,
		rhs: Array<DoubleArray>,
	) {
		val rId = DoubleArray(6)
		val row9 = DoubleArray(9)
		for (j in 0 until kCnt) {
			IkMath.so3Log(mThKnot[j], 0, rId, 0)
			IkMath.so3Log(mShKnot[j], 0, rId, 3)
			val gj = gauge[j]
			val dj = diag[j]
			val rj = rhs[j]
			for (i in 0 until 6) {
				val w = idPrec[i]
				row9.fill(0.0)
				row9[i] = 1.0
				row9[6] = gj[i * 3]
				row9[7] = gj[i * 3 + 1]
				row9[8] = gj[i * 3 + 2]
				val res = rId[i]
				for (a in 0 until 9) {
					val wa = w * row9[a]
					if (wa == 0.0) continue
					rj[a] -= wa * res
					val aOff = a * 12
					for (b in a until 9) {
						val v = wa * row9[b]
						dj[aOff + b] += v
						if (b != a) dj[b * 12 + a] += v
					}
				}
			}
		}
	}

	private fun evalFramePathAndT(
		fn: Double,
		j: Int,
		bk: DoubleArray,
		uKnot: DoubleArray,
		mThKnot: Array<DoubleArray>,
		mShKnot: Array<DoubleArray>,
		pTh: DoubleArray,
		pSh: DoubleArray,
		pathTh: DoubleArray,
		pathSh: DoubleArray,
		tCtrlTh: DoubleArray,
		tCtrlSh: DoubleArray,
		jr: DoubleArray,
	) {
		if (fn == 0.0) {
			IkMath.setIdentityMat3(pTh, 0)
			IkMath.setIdentityMat3(pSh, 0)
			System.arraycopy(mThKnot[j], 0, pathTh, 0, 9)
			System.arraycopy(mShKnot[j], 0, pathSh, 0, 9)
			tCtrlTh.fill(0.0)
			tCtrlSh.fill(0.0)
			return
		}
		val phThX = fn * uKnot[j * 6]
		val phThY = fn * uKnot[j * 6 + 1]
		val phThZ = fn * uKnot[j * 6 + 2]
		val phShX = fn * uKnot[j * 6 + 3]
		val phShY = fn * uKnot[j * 6 + 4]
		val phShZ = fn * uKnot[j * 6 + 5]
		IkMath.so3Exp(phThX, phThY, phThZ, pTh, 0)
		IkMath.so3Exp(phShX, phShY, phShZ, pSh, 0)
		if (fn == 1.0 && j + 1 < mThKnot.size) {
			System.arraycopy(mThKnot[j + 1], 0, pathTh, 0, 9)
			System.arraycopy(mShKnot[j + 1], 0, pathSh, 0, 9)
		} else {
			IkMath.mat3Mul(mThKnot[j], 0, pTh, 0, pathTh, 0)
			IkMath.mat3Mul(mShKnot[j], 0, pSh, 0, pathSh, 0)
		}
		rightJacobian3(phThX, phThY, phThZ, jr)
		IkMath.mat3Mul(jr, 0, bk, 0, tCtrlTh, 0)
		for (i in 0 until 9) tCtrlTh[i] *= fn
		rightJacobian3(phShX, phShY, phShZ, jr)
		IkMath.mat3Mul(jr, 0, bk, 9, tCtrlSh, 0)
		for (i in 0 until 9) tCtrlSh[i] *= fn
	}

	private fun addDynamicRow(
		jRow: DoubleArray,
		rw: Double,
		res: Double,
		pTh: DoubleArray,
		pSh: DoubleArray,
		tCtrlTh: DoubleArray,
		tCtrlSh: DoubleArray,
		jac: DoubleArray,
		diagJ: DoubleArray,
		rhsJ: DoubleArray,
		hDynNk: DoubleArray,
	) {
		for (a in 0 until 6) {
			val ja = jRow[a]
			if (ja == 0.0) continue
			val wa = rw * ja
			val aOff = a * 6
			for (b in a until 6) {
				val jb = jRow[b]
				if (jb == 0.0) continue
				val v = wa * jb
				hDynNk[aOff + b] += v
				if (b != a) hDynNk[b * 6 + a] += v
			}
		}
		projectJToLocal(jRow, pTh, pSh, tCtrlTh, tCtrlSh, jac)
		jac[6] = 0.0
		jac[7] = 0.0
		jac[8] = 0.0
		accum12(jac, rw, res, diagJ, rhsJ)
	}

	private fun addStaticRow(
		jRow: DoubleArray,
		rw: Double,
		res: Double,
		pTh: DoubleArray,
		pSh: DoubleArray,
		tCtrlTh: DoubleArray,
		tCtrlSh: DoubleArray,
		gaugeJ: DoubleArray,
		jac: DoubleArray,
		diagJ: DoubleArray,
		rhsJ: DoubleArray,
	) {
		projectJToLocal(jRow, pTh, pSh, tCtrlTh, tCtrlSh, jac)
		for (c in 0 until 3) {
			var s = 0.0
			for (i in 0 until 6) s += jac[i] * gaugeJ[i * 3 + c]
			jac[6 + c] = s
		}
		accum12(jac, rw, res, diagJ, rhsJ)
	}

	private fun projectJToLocal(
		jRow: DoubleArray,
		pTh: DoubleArray,
		pSh: DoubleArray,
		tCtrlTh: DoubleArray,
		tCtrlSh: DoubleArray,
		jac: DoubleArray,
	) {
		// local[0..2] = P_th @ jRow[0..2], local[3..5] = P_sh @ jRow[3..5]
		jac[0] = pTh[0] * jRow[0] + pTh[1] * jRow[1] + pTh[2] * jRow[2]
		jac[1] = pTh[3] * jRow[0] + pTh[4] * jRow[1] + pTh[5] * jRow[2]
		jac[2] = pTh[6] * jRow[0] + pTh[7] * jRow[1] + pTh[8] * jRow[2]
		jac[3] = pSh[0] * jRow[3] + pSh[1] * jRow[4] + pSh[2] * jRow[5]
		jac[4] = pSh[3] * jRow[3] + pSh[4] * jRow[4] + pSh[5] * jRow[5]
		jac[5] = pSh[6] * jRow[3] + pSh[7] * jRow[4] + pSh[8] * jRow[5]
		// local[9..11] = jRow @ T_ctrl
		for (c in 0 until 3) {
			jac[9 + c] = jRow[0] *
				tCtrlTh[c] +
				jRow[1] *
				tCtrlTh[3 + c] +
				jRow[2] *
				tCtrlTh[6 + c] +
				jRow[3] *
				tCtrlSh[c] +
				jRow[4] *
				tCtrlSh[3 + c] +
				jRow[5] *
				tCtrlSh[6 + c]
		}
	}

	private fun accum12(jac: DoubleArray, rw: Double, res: Double, diagJ: DoubleArray, rhsJ: DoubleArray) {
		for (a in 0 until 12) {
			val ja = jac[a]
			if (ja == 0.0) continue
			val wa = rw * ja
			rhsJ[a] -= wa * res
			val aOff = a * 12
			for (b in a until 12) {
				val jb = jac[b]
				if (jb == 0.0) continue
				val v = wa * jb
				diagJ[aOff + b] += v
				if (b != a) diagJ[b * 12 + a] += v
			}
		}
	}

	private fun solveChainStep(
		kCnt: Int,
		diag: Array<DoubleArray>,
		rhs: Array<DoubleArray>,
		aug: Array<DoubleArray>,
		controls: DoubleArray,
		opening: DoubleArray,
		outX0: DoubleArray,
		outDc: DoubleArray,
	): Boolean {
		for (k in 0 until kCnt) {
			val dk = diag[k]
			val rk = rhs[k]
			dk[9 * 12 + 9] += 1.0
			dk[10 * 12 + 10] += 1.0
			dk[11 * 12 + 11] += 1.0
			rk[9] -= controls[k * 3]
			rk[10] -= controls[k * 3 + 1]
			rk[11] -= controls[k * 3 + 2]
		}
		val gains = Array(kCnt) { DoubleArray(30) } // 3 x 10
		val huu = DoubleArray(9)
		val l3 = DoubleArray(9)
		val rhs3 = DoubleArray(3)
		val sol3 = DoubleArray(3)
		val dMat = DoubleArray(81) // 9 x 9
		val bVec = DoubleArray(9)
		val dfTmp = DoubleArray(108) // 9 x 12

		for (k in kCnt - 1 downTo 0) {
			val hk = diag[k]
			val gk = rhs[k]
			for (r in 0 until 3) {
				for (c in 0 until 3) huu[r * 3 + c] = hk[(9 + r) * 12 + (9 + c)]
			}
			if (!IkMath.choleskyFactorSpdInPlace(3, huu, l3, 1e-12, false)) return false
			val gainK = gains[k]
			for (c in 0 until 9) {
				rhs3[0] = hk[9 * 12 + c]
				rhs3[1] = hk[10 * 12 + c]
				rhs3[2] = hk[11 * 12 + c]
				if (!IkMath.solveFromCholeskyInPlace(3, l3, rhs3, sol3)) return false
				gainK[0 * 10 + c] = sol3[0]
				gainK[1 * 10 + c] = sol3[1]
				gainK[2 * 10 + c] = sol3[2]
			}
			rhs3[0] = gk[9]
			rhs3[1] = gk[10]
			rhs3[2] = gk[11]
			if (!IkMath.solveFromCholeskyInPlace(3, l3, rhs3, sol3)) return false
			gainK[0 * 10 + 9] = sol3[0]
			gainK[1 * 10 + 9] = sol3[1]
			gainK[2 * 10 + 9] = sol3[2]

			for (r in 0 until 9) {
				val rOff = r * 12
				val h0 = hk[rOff + 9]
				val h1 = hk[rOff + 10]
				val h2 = hk[rOff + 11]
				bVec[r] = gk[r] - (h0 * gainK[9] + h1 * gainK[19] + h2 * gainK[29])
				for (c in 0 until 9) {
					dMat[r * 9 + c] = hk[rOff + c] - (h0 * gainK[c] + h1 * gainK[10 + c] + h2 * gainK[20 + c])
				}
			}
			symmetrizeInPlace(dMat, 9)

			if (k > 0) {
				val fk = aug[k - 1]
				for (r in 0 until 9) {
					val dOff = r * 9
					for (c in 0 until 12) {
						var s = 0.0
						for (p in 0 until 9) s += dMat[dOff + p] * fk[p * 12 + c]
						dfTmp[r * 12 + c] = s
					}
				}
				val hPrev = diag[k - 1]
				val gPrev = rhs[k - 1]
				for (a in 0 until 12) {
					var sb = 0.0
					for (r in 0 until 9) sb += fk[r * 12 + a] * bVec[r]
					gPrev[a] += sb
					for (c in a until 12) {
						var s = 0.0
						for (r in 0 until 9) s += fk[r * 12 + a] * dfTmp[r * 12 + c]
						hPrev[a * 12 + c] += s
						if (c != a) hPrev[c * 12 + a] += s
					}
				}
			}
		}

		// Opening solve: (opening^T D opening) x0 = opening^T b
		val tmp0 = DoubleArray(54) // 9 x 6
		for (r in 0 until 9) {
			for (c in 0 until 6) {
				var s = 0.0
				for (p in 0 until 9) s += dMat[r * 9 + p] * opening[p * 6 + c]
				tmp0[r * 6 + c] = s
			}
		}
		val a0 = DoubleArray(36)
		val b0 = DoubleArray(6)
		for (i in 0 until 6) {
			var sb = 0.0
			for (r in 0 until 9) sb += opening[r * 6 + i] * bVec[r]
			b0[i] = sb
			for (j in i until 6) {
				var s = 0.0
				for (r in 0 until 9) s += opening[r * 6 + i] * tmp0[r * 6 + j]
				a0[i * 6 + j] = s
				a0[j * 6 + i] = s
			}
		}
		val l6 = DoubleArray(36)
		if (!IkMath.solveSpdCholeskyInPlace(6, a0, b0, outX0, l6, 1e-12, false)) return false

		// Forward rollout
		val x = DoubleArray(9)
		val xNext = DoubleArray(9)
		for (r in 0 until 9) {
			var s = 0.0
			for (j in 0 until 6) s += opening[r * 6 + j] * outX0[j]
			x[r] = s
		}
		for (k in 0 until kCnt) {
			val gainK = gains[k]
			for (u in 0 until 3) {
				var s = gainK[u * 10 + 9]
				for (c in 0 until 9) s -= gainK[u * 10 + c] * x[c]
				outDc[k * 3 + u] = s
			}
			val fk = aug[k]
			val u0 = outDc[k * 3]
			val u1 = outDc[k * 3 + 1]
			val u2 = outDc[k * 3 + 2]
			for (r in 0 until 9) {
				val fOff = r * 12
				var s = fk[fOff + 9] * u0 + fk[fOff + 10] * u1 + fk[fOff + 11] * u2
				for (c in 0 until 9) s += fk[fOff + c] * x[c]
				xNext[r] = s
			}
			System.arraycopy(xNext, 0, x, 0, 9)
		}
		return true
	}

	// -------------------------------------------------------------------------
	// Grid, streaming kinematics, knots, process, and small linear-algebra helpers
	// -------------------------------------------------------------------------

	private fun computeBilateralStandGate(
		precond: CalibV34PrecondResult,
		rRightEff: Array<DoubleArray?>,
		phiRad: DoubleArray,
		drift50: Array<DoubleArray?>,
		grid: Grid50,
		valid50: Array<BooleanArray?>,
		ryHip: DoubleArray,
		ryCh: DoubleArray,
		outGate: DoubleArray,
	): Double {
		val n50 = grid.n50
		val spdMax = DoubleArray(n50)
		val wx = DoubleArray(n50)
		val wy = DoubleArray(n50)
		val wz = DoubleArray(n50)
		for (slot in LEG_SLOTS) {
			val fin = buildFin50(precond, grid, slot)
			computeWorldAngVelStreaming(precond, slot, rRightEff[slot]!!, phiRad[slot], drift50[slot]!!, grid, fin, wx, wy, wz)
			for (k in 0 until n50) {
				val sp = sqrt(wx[k] * wx[k] + wy[k] * wy[k] + wz[k] * wz[k])
				if (sp > spdMax[k]) spdMax[k] = sp
			}
		}

		val sLTh = precond.sensors[CalibV34Contracts.imuToSensor(CalibV34Contracts.IMU_L_TH)]!!
		val sRTh = precond.sensors[CalibV34Contracts.imuToSensor(CalibV34Contracts.IMU_R_TH)]!!
		val sLSh = precond.sensors[CalibV34Contracts.imuToSensor(CalibV34Contracts.IMU_L_SH)]!!
		val sRSh = precond.sensors[CalibV34Contracts.imuToSensor(CalibV34Contracts.IMU_R_SH)]!!
		val effLTh = rRightEff[CalibV34Contracts.IMU_L_TH]!!
		val effRTh = rRightEff[CalibV34Contracts.IMU_R_TH]!!
		val effLSh = rRightEff[CalibV34Contracts.IMU_L_SH]!!
		val effRSh = rRightEff[CalibV34Contracts.IMU_R_SH]!!
		val dLTh = drift50[CalibV34Contracts.IMU_L_TH]!!
		val dRTh = drift50[CalibV34Contracts.IMU_R_TH]!!
		val dLSh = drift50[CalibV34Contracts.IMU_L_SH]!!
		val dRSh = drift50[CalibV34Contracts.IMU_R_SH]!!
		val vHip = valid50[CalibV34Contracts.IMU_HIP]!!
		val vCh = valid50[CalibV34Contracts.IMU_CHEST]!!
		val vLTh = valid50[CalibV34Contracts.IMU_L_TH]!!
		val vRTh = valid50[CalibV34Contracts.IMU_R_TH]!!
		val vLSh = valid50[CalibV34Contracts.IMU_L_SH]!!
		val vRSh = valid50[CalibV34Contracts.IMU_R_SH]!!

		val rTmp = DoubleArray(9)
		val rLTh = DoubleArray(9)
		val rRTh = DoubleArray(9)
		val rLSh = DoubleArray(9)
		val rRSh = DoubleArray(9)
		var standSBi = 0.0
		for (k in 0 until n50) {
			if (!(vHip[k] && vCh[k] && vLTh[k] && vRTh[k] && vLSh[k] && vRSh[k])) {
				outGate[k] = 0.0
				continue
			}
			val gi = grid.idx50[k]
			evalWorldMat3(sLTh, gi, effLTh, phiRad[CalibV34Contracts.IMU_L_TH] - dLTh[k], rTmp, rLTh)
			evalWorldMat3(sRTh, gi, effRTh, phiRad[CalibV34Contracts.IMU_R_TH] - dRTh[k], rTmp, rRTh)
			evalWorldMat3(sLSh, gi, effLSh, phiRad[CalibV34Contracts.IMU_L_SH] - dLSh[k], rTmp, rLSh)
			evalWorldMat3(sRSh, gi, effRSh, phiRad[CalibV34Contracts.IMU_R_SH] - dRSh[k], rTmp, rRSh)

			val ryMin = min(
				min(ryHip[k], ryCh[k]),
				min(min(rLTh[4], rRTh[4]), min(rLSh[4], rRSh[4])),
			)
			val qBiUp = smoothstep((ryMin - 0.955) / 0.030)
			val qBiW = 1.0 - smoothstep((spdMax[k] * RAD_TO_DEG - 10.0) / 8.0)
			val cL = (rLTh[1] * rLSh[1] + rLTh[4] * rLSh[4] + rLTh[7] * rLSh[7]).coerceIn(-1.0, 1.0)
			val cR = (rRTh[1] * rRSh[1] + rRTh[4] * rRSh[4] + rRTh[7] * rRSh[7]).coerceIn(-1.0, 1.0)
			val phiLDeg = acos(cL) * RAD_TO_DEG
			val phiRDeg = acos(cR) * RAD_TO_DEG
			val qBiPhi = (1.0 - smoothstep((phiLDeg - 10.0) / 3.0)) * (1.0 - smoothstep((phiRDeg - 10.0) / 3.0))
			val g = qBiUp * qBiW * qBiPhi
			outGate[k] = g
			standSBi += g * grid.dt50[k].coerceIn(0.0, 0.10)
		}
		return standSBi
	}

	private fun computeWorldAngVelStreaming(
		precond: CalibV34PrecondResult,
		imuSlot: Int,
		rRightEff: DoubleArray,
		phiS: Double,
		drift50: DoubleArray,
		grid: Grid50,
		fin50: BooleanArray,
		outWx: DoubleArray,
		outWy: DoubleArray,
		outWz: DoubleArray,
	) {
		val n50 = grid.n50
		outWx.fill(0.0)
		outWy.fill(0.0)
		outWz.fill(0.0)
		if (n50 < 3) return
		val sensor = precond.sensors[CalibV34Contracts.imuToSensor(imuSlot)] ?: return
		val rPrev = DoubleArray(9)
		val rCur = DoubleArray(9)
		val rTmp = DoubleArray(9)
		val dR = DoubleArray(9)
		val log3 = DoubleArray(3)

		evalWorldMat3(sensor, grid.idx50[0], rRightEff, phiS - drift50[0], rTmp, rPrev)
		var prevStepOk = false
		var prevWx = 0.0
		var prevWy = 0.0
		var prevWz = 0.0

		for (k in 0 until n50 - 1) {
			evalWorldMat3(sensor, grid.idx50[k + 1], rRightEff, phiS - drift50[k + 1], rTmp, rCur)
			val dt = grid.t50[k + 1] - grid.t50[k]
			val curStepOk = dt.isFinite() && dt > 1e-4 && dt < 0.15 && fin50[k] && fin50[k + 1]
			var curWx = 0.0
			var curWy = 0.0
			var curWz = 0.0
			if (curStepOk) {
				IkMath.mat3MulTransB(rCur, 0, rPrev, 0, dR, 0)
				IkMath.so3Log(dR, 0, log3, 0)
				val invDt = 1.0 / dt
				curWx = log3[0] * invDt
				curWy = log3[1] * invDt
				curWz = log3[2] * invDt
			}
			if (k == 0) {
				if (curStepOk) {
					outWx[0] = curWx
					outWy[0] = curWy
					outWz[0] = curWz
				}
			} else {
				when {
					prevStepOk && curStepOk -> {
						outWx[k] = 0.5 * (prevWx + curWx)
						outWy[k] = 0.5 * (prevWy + curWy)
						outWz[k] = 0.5 * (prevWz + curWz)
					}

					curStepOk -> {
						outWx[k] = curWx
						outWy[k] = curWy
						outWz[k] = curWz
					}

					prevStepOk -> {
						outWx[k] = prevWx
						outWy[k] = prevWy
						outWz[k] = prevWz
					}
				}
			}
			if (k == n50 - 2 && curStepOk) {
				outWx[n50 - 1] = curWx
				outWy[n50 - 1] = curWy
				outWz[n50 - 1] = curWz
			}
			System.arraycopy(rCur, 0, rPrev, 0, 9)
			prevStepOk = curStepOk
			prevWx = curWx
			prevWy = curWy
			prevWz = curWz
		}
	}

	private fun rotateCachedOmega(
		wRtX: DoubleArray,
		wRtY: DoubleArray,
		wRtZ: DoubleArray,
		phiS: Double,
		drift50: DoubleArray,
		t50: DoubleArray,
		outWx: DoubleArray,
		outWy: DoubleArray,
		outWz: DoubleArray,
	) {
		val n50 = t50.size
		var maxAbsDrift = 0.0
		for (k in 0 until n50) {
			val d = drift50[k]
			val ad = abs(d)
			if (ad > maxAbsDrift) maxAbsDrift = ad
			val ang = phiS - d
			val c = cos(ang)
			val s = sin(ang)
			val vx = wRtX[k]
			val vz = wRtZ[k]
			outWx[k] = c * vx + s * vz
			outWy[k] = wRtY[k]
			outWz[k] = -s * vx + c * vz
		}
		if (maxAbsDrift > 1e-12 && n50 >= 3) {
			for (k in 1 until n50 - 1) {
				val dtC = t50[k + 1] - t50[k - 1]
				if (dtC > 1e-4 && dtC < 0.30) {
					outWy[k] -= (drift50[k + 1] - drift50[k - 1]) / dtC
				}
			}
		}
	}

	private fun computeCentralDphiDt(
		phiKnee: DoubleArray,
		t50: DoubleArray,
		finTh: BooleanArray,
		finSh: BooleanArray,
	): DoubleArray {
		val n50 = phiKnee.size
		val dphiDt = DoubleArray(n50)
		if (n50 >= 3) {
			for (k in 1 until n50 - 1) {
				val dtC = t50[k + 1] - t50[k - 1]
				if (dtC > 1e-4 && dtC < 0.30 && finTh[k + 1] && finTh[k - 1] && finSh[k + 1] && finSh[k - 1]) {
					dphiDt[k] = (phiKnee[k + 1] - phiKnee[k - 1]) / dtC
				}
			}
		}
		return dphiDt
	}

	private fun build50HzGrid(nGrid: Int, dtS: Double): Grid50 {
		val fsHz = 1.0 / max(dtS, 1e-6)
		val stride = max(1, (fsHz / 50.0).roundToInt())
		val hasExtra = (nGrid - 1) % stride != 0
		val n50 = (nGrid - 1) / stride + 1 + (if (hasExtra) 1 else 0)
		val idx50 = IntArray(n50)
		val t50 = DoubleArray(n50)
		var p = 0
		var i = 0
		while (i < nGrid) {
			idx50[p++] = i
			i += stride
		}
		if (idx50[n50 - 1] != nGrid - 1) idx50[n50 - 1] = nGrid - 1
		for (k in 0 until n50) t50[k] = idx50[k] * dtS

		val dtClip = dtS.coerceIn(0.0, 0.25)
		val dt50 = DoubleArray(n50)
		for (k in 0 until n50 - 1) {
			dt50[k] = (idx50[k + 1] - idx50[k]) * dtClip
		}
		dt50[n50 - 1] = dtClip
		return Grid50(idx50, t50, dt50)
	}

	private fun buildClean50Ns(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		segmentMask: CalibV34SegmentMask,
		grid: Grid50,
		imuSlot: Int,
	): BooleanArray {
		val out = BooleanArray(grid.n50)
		val sIdx = CalibV34Contracts.imuToSensor(imuSlot)
		val sensor = precond.sensors[sIdx] ?: return out
		val obsFlags = balance.bandMasks[CalibV34Contracts.BAND_GEOM][sIdx] ?: sensor.flags
		val segSlot = segmentMask.get(CalibV34Contracts.IMU_NAMES[imuSlot])
		val segLeg = when (imuSlot) {
			CalibV34Contracts.IMU_L_TH, CalibV34Contracts.IMU_L_SH -> segmentMask.get("LEG_L")
			CalibV34Contracts.IMU_R_TH, CalibV34Contracts.IMU_R_SH -> segmentMask.get("LEG_R")
			else -> null
		}
		val segKnee = when (imuSlot) {
			CalibV34Contracts.IMU_L_TH, CalibV34Contracts.IMU_L_SH -> segmentMask.get("KNEE_L")
			CalibV34Contracts.IMU_R_TH, CalibV34Contracts.IMU_R_SH -> segmentMask.get("KNEE_R")
			else -> null
		}
		val nonSeated = regimes.nonSeatedW
		for (k in 0 until grid.n50) {
			val gi = grid.idx50[k]
			val ns = nonSeated[gi].toDouble().coerceIn(0.0, 1.0)
			out[k] = ns > 0.25 && isFrameCleanFast(sensor, obsFlags, segSlot, segLeg, segKnee, gi)
		}
		return out
	}

	private fun buildIntervalOk(
		precond: CalibV34PrecondResult,
		balance: CalibV34BalanceResult,
		segmentMask: CalibV34SegmentMask,
		grid: Grid50,
		th: Int,
		sh: Int,
	): BooleanArray {
		val n50 = grid.n50
		val out = BooleanArray(max(0, n50 - 1))
		if (n50 < 2) return out
		val slots = intArrayOf(CalibV34Contracts.IMU_HIP, CalibV34Contracts.IMU_CHEST, th, sh)
		val sensors = Array(4) { precond.sensors[CalibV34Contracts.imuToSensor(slots[it])]!! }
		val obsFlags = Array(4) { i ->
			val sIdx = CalibV34Contracts.imuToSensor(slots[i])
			balance.bandMasks[CalibV34Contracts.BAND_GEOM][sIdx] ?: sensors[i].flags
		}
		val segSlot = Array(4) { segmentMask.get(CalibV34Contracts.IMU_NAMES[slots[it]]) }
		val segLeg = segmentMask.get(if (th == CalibV34Contracts.IMU_L_TH) "LEG_L" else "LEG_R")
		val segKnee = segmentMask.get(if (th == CalibV34Contracts.IMU_L_TH) "KNEE_L" else "KNEE_R")
		val dtStep = if (balance.dtS > 1e-6) balance.dtS else CalibV34Contracts.DT_GRID
		if (!(dtStep > 0.0 && dtStep < 0.15)) return out

		for (k in 0 until n50 - 1) {
			val dt50Diff = grid.t50[k + 1] - grid.t50[k]
			if (!(dt50Diff > 0.0 && dt50Diff < 0.15)) continue
			val a = grid.idx50[k]
			val b = grid.idx50[k + 1]
			var ok = true
			var gi = a
			while (gi <= b && ok) {
				if (!isFrameCleanFast(sensors[0], obsFlags[0], segSlot[0], null, null, gi) ||
					!isFrameCleanFast(sensors[1], obsFlags[1], segSlot[1], null, null, gi) ||
					!isFrameCleanFast(sensors[2], obsFlags[2], segSlot[2], segLeg, segKnee, gi) ||
					!isFrameCleanFast(sensors[3], obsFlags[3], segSlot[3], segLeg, segKnee, gi)
				) {
					ok = false
				}
				gi++
			}
			out[k] = ok
		}
		return out
	}

	private fun isFrameCleanFast(
		sensor: CalibV34PrecondSensor,
		obsFlags: ByteArray,
		segSlot: BooleanArray?,
		segLeg: BooleanArray?,
		segKnee: BooleanArray?,
		gi: Int,
	): Boolean {
		if (!CalibV34Contracts.hasFlag(obsFlags, gi, CalibV34Contracts.FLAG_OBSERVED)) return false
		if (segSlot != null && gi < segSlot.size && !segSlot[gi]) return false
		if (segLeg != null && gi < segLeg.size && !segLeg[gi]) return false
		if (segKnee != null && gi < segKnee.size && !segKnee[gi]) return false
		return isQuatFiniteNonZero(sensor, gi)
	}

	private fun buildFin50(precond: CalibV34PrecondResult, grid: Grid50, imuSlot: Int): BooleanArray {
		val out = BooleanArray(grid.n50)
		val sensor = precond.sensors[CalibV34Contracts.imuToSensor(imuSlot)] ?: return out
		for (k in 0 until grid.n50) out[k] = isQuatFiniteNonZero(sensor, grid.idx50[k])
		return out
	}

	private fun isQuatFiniteNonZero(s: CalibV34PrecondSensor, gi: Int): Boolean {
		val x = s.qx[gi].toDouble()
		val y = s.qy[gi].toDouble()
		val z = s.qz[gi].toDouble()
		val w = s.qw[gi].toDouble()
		val n2 = x * x + y * y + z * z + w * w
		return n2.isFinite() && n2 > 1e-24
	}

	private fun isImuPresent(precond: CalibV34PrecondResult, imuSlot: Int): Boolean {
		val s = precond.sensors[CalibV34Contracts.imuToSensor(imuSlot)]
		return s != null && s.present && s.qx.size >= precond.nGrid
	}

	private fun computeRow1Col1(
		precond: CalibV34PrecondResult,
		imuSlot: Int,
		rRightEff: DoubleArray,
		grid: Grid50,
	): DoubleArray {
		val out = DoubleArray(grid.n50)
		val s = precond.sensors[CalibV34Contracts.imuToSensor(imuSlot)] ?: return out
		val g = DoubleArray(3)
		val c0 = rRightEff[1]
		val c1 = rRightEff[4]
		val c2 = rRightEff[7]
		for (k in 0 until grid.n50) {
			val gi = grid.idx50[k]
			if (IkMath.computeGpcbFromQuat(s.qx[gi].toDouble(), s.qy[gi].toDouble(), s.qz[gi].toDouble(), s.qw[gi].toDouble(), g)) {
				out[k] = g[0] * c0 + g[1] * c1 + g[2] * c2
			} else {
				out[k] = 1.0
			}
		}
		return out
	}

	private fun evalWorldMat3(
		sensor: CalibV34PrecondSensor,
		gi: Int,
		rRightEff: DoubleArray,
		angY: Double,
		rRawTmp: DoubleArray,
		out9: DoubleArray,
	) {
		val qx = sensor.qx[gi].toDouble()
		val qy = sensor.qy[gi].toDouble()
		val qz = sensor.qz[gi].toDouble()
		val qw = sensor.qw[gi].toDouble()
		val n2 = qx * qx + qy * qy + qz * qz + qw * qw
		if (!n2.isFinite() || n2 <= 1e-24) {
			IkMath.setIdentityMat3(out9, 0)
			return
		}
		IkMath.quatToMat3(qx, qy, qz, qw, rRawTmp, 0)
		IkMath.mat3Mul(rRawTmp, 0, rRightEff, 0, out9, 0)
		if (angY != 0.0) {
			val c = cos(angY)
			val s = sin(angY)
			for (col in 0 until 3) {
				val r0 = out9[col]
				val r2 = out9[6 + col]
				out9[col] = c * r0 + s * r2
				out9[6 + col] = -s * r0 + c * r2
			}
		}
	}

	private fun buildRRightEff(
		rStand: DoubleArray,
		psi0: Double,
		phi: Double,
		dy: Double,
		dx: Double,
		dz: Double,
	): DoubleArray {
		val ry = DoubleArray(9)
		val tilt = DoubleArray(9)
		val rr = DoubleArray(9)
		val eff = DoubleArray(9)
		IkMath.rotYMat3(psi0 + dy - phi, ry, 0)
		so3ExpDxz(dx, dz, tilt)
		IkMath.mat3Mul(ry, 0, tilt, 0, rr, 0)
		IkMath.mat3MulTransA(rStand, 0, rr, 0, eff, 0)
		return eff
	}

	private fun buildKnots(t0: Double, t1: Double): DoubleArray {
		val span = max(0.0, t1 - t0)
		if (span <= 1e-6) return doubleArrayOf(t0)
		val nSeg = max(1, (span / KNOT_BIN_S).roundToInt())
		val merged = DoubleArray(nSeg + 2)
		var mCnt = 0
		merged[mCnt++] = t0
		for (i in 1..nSeg) {
			val x = t0 + span * i / nSeg
			if (x - merged[mCnt - 1] >= 0.25) merged[mCnt++] = x
		}
		if (abs(merged[mCnt - 1] - t1) > 1e-6) {
			if (t1 - merged[mCnt - 1] < 0.25 && mCnt > 1) {
				merged[mCnt - 1] = t1
			} else {
				merged[mCnt++] = t1
			}
		}
		return merged.copyOf(mCnt)
	}

	private fun observedDuration(t50: DoubleArray, measure: DoubleArray, iStart: Int, iEnd: Int): Double {
		val len = iEnd - iStart
		if (len <= 0) return 0.0
		val direct = DoubleArray(len)
		val dt = DoubleArray(len)
		val mass = DoubleArray(len)
		for (r in 0 until len) {
			val d = t50[iStart + r + 1] - t50[iStart + r]
			dt[r] = d
			val dir = min(measure[iStart + r], d)
			direct[r] = dir
			mass[r] = dir / P8_TAU_EFF_S
		}
		val before = DoubleArray(len)
		var acc = 0.0
		for (r in 1 until len) {
			acc += mass[r - 1]
			before[r] = min(1.0, acc)
		}
		val after = DoubleArray(len)
		acc = 0.0
		for (r in len - 2 downTo 0) {
			acc += mass[r + 1]
			after[r] = min(1.0, acc)
		}
		var sum = 0.0
		for (r in 0 until len) {
			sum += direct[r] + (dt[r] - direct[r]) * before[r] * after[r]
		}
		return sum
	}

	private fun buildProcess(
		t50: DoubleArray,
		tkRaw: DoubleArray,
		wVel: DoubleArray,
		intervalOk: BooleanArray,
	): ProcessData {
		val n = t50.size
		val measure = DoubleArray(max(0, n - 1))
		for (i in 0 until n - 1) {
			val spd = min(wVel[i], wVel[i + 1])
			if (intervalOk[i] && spd > 1e-4) {
				measure[i] = spd * P8_TAU_EFF_S
			}
		}
		// picks = unique(clip(searchsorted_left(t50, tkRaw), 0, n - 1))
		val tmpPicks = IntArray(tkRaw.size)
		var pCnt = 0
		for (v in tkRaw) {
			val idx = searchSortedLeft(t50, v).coerceIn(0, n - 1)
			if (pCnt == 0 || tmpPicks[pCnt - 1] != idx) {
				tmpPicks[pCnt++] = idx
			}
		}
		val picks = tmpPicks.copyOf(pCnt)
		val tk = DoubleArray(pCnt) { t50[picks[it]] }
		val fraction = DoubleArray(n)
		val basis = Array(pCnt) { DoubleArray(18) } // 6 x 3

		for (k in 0 until pCnt - 1) {
			val i = picks[k]
			val j = picks[k + 1]
			var qTot = 0.0
			for (r in i until j) qTot += measure[r]
			if (qTot == 0.0) continue
			var qAcc = 0.0
			for (r in i until j - 1) {
				qAcc += measure[r]
				fraction[r + 1] = qAcc / qTot
			}
			val dur = observedDuration(t50, measure, i, j)
			val bk = basis[k]
			val sqTw = sqrt(dur) * Q_WALK_TW_RAD
			val sqPr = sqrt(dur * 0.5) * Q_WALK_PR_RAD
			bk[1 * 3 + 0] = sqTw
			bk[4 * 3 + 1] = sqTw
			bk[2 * 3 + 2] = sqPr
			bk[5 * 3 + 2] = -sqPr
		}

		val knotOfFrame = IntArray(n)
		for (idx in 0 until n) {
			knotOfFrame[idx] = (searchSortedRight(tk, t50[idx]) - 1).coerceIn(0, pCnt - 1)
		}
		val nearest = IntArray(n)
		if (pCnt > 1) {
			val mids = DoubleArray(pCnt - 1) { 0.5 * (tk[it] + tk[it + 1]) }
			for (idx in 0 until n) {
				nearest[idx] = searchSortedLeft(mids, t50[idx])
			}
		}
		return ProcessData(picks, tk, knotOfFrame, nearest, fraction, basis)
	}

	private fun buildOpeningMatrix(): DoubleArray {
		val op = DoubleArray(54) // 9 x 6
		val invSq2 = 1.0 / sqrt(2.0)
		// Top 6x6: support @ support^T
		op[1 * 6 + 1] = 1.0
		op[4 * 6 + 4] = 1.0
		op[2 * 6 + 2] = 0.5
		op[5 * 6 + 5] = 0.5
		op[2 * 6 + 5] = -0.5
		op[5 * 6 + 2] = -0.5
		// Bottom 3x6: gauge[0]^T
		op[6 * 6 + 0] = 1.0
		op[7 * 6 + 3] = 1.0
		op[8 * 6 + 2] = invSq2
		op[8 * 6 + 5] = invSq2
		return op
	}

	private fun rightJacobian3(dx: Double, dy: Double, dz: Double, out9: DoubleArray) {
		val a2 = dx * dx + dy * dy + dz * dz
		val a = sqrt(a2)
		val c1: Double
		val c2: Double
		if (a < 1e-4) {
			c1 = 0.5 - a2 / 24.0
			c2 = 1.0 / 6.0 - a2 / 120.0
		} else {
			c1 = (1.0 - cos(a)) / a2
			c2 = (a - sin(a)) / (a2 * a)
		}
		// Jr = I - c1 * S + c2 * S^2, where S = skew(dx, dy, dz)
		val xx = dx * dx
		val yy = dy * dy
		val zz = dz * dz
		val xy = dx * dy
		val xz = dx * dz
		val yz = dy * dz
		out9[0] = 1.0 - c2 * (yy + zz)
		out9[1] = c1 * dz + c2 * xy
		out9[2] = -c1 * dy + c2 * xz
		out9[3] = -c1 * dz + c2 * xy
		out9[4] = 1.0 - c2 * (xx + zz)
		out9[5] = c1 * dx + c2 * yz
		out9[6] = c1 * dy + c2 * xz
		out9[7] = -c1 * dx + c2 * yz
		out9[8] = 1.0 - c2 * (xx + yy)
	}

	private fun staticMeanSo3(mKnots: Array<DoubleArray>, obsK: DoubleArray, out9: DoubleArray) {
		val kCnt = mKnots.size
		val wMtM = DoubleArray(9)
		val wA = DoubleArray(9)
		val wV = DoubleArray(9)
		val wEigs = DoubleArray(3)
		if (kCnt == 1) {
			IkMath.projectToSo3InPlace(mKnots[0], 0, out9, 0, wMtM, wA, wV, wEigs)
			return
		}
		var sumW = 0.0
		for (j in 0 until kCnt) {
			val v = obsK[j]
			if (v.isFinite() && v > 0.0) sumW += v
		}
		val avg = DoubleArray(9)
		if (sumW <= 1e-6) {
			val invK = 1.0 / kCnt
			for (j in 0 until kCnt) {
				val m = mKnots[j]
				for (i in 0 until 9) avg[i] += invK * m[i]
			}
		} else {
			val invW = 1.0 / sumW
			for (j in 0 until kCnt) {
				val v = obsK[j]
				if (!v.isFinite() || v <= 0.0) continue
				val w = v * invW
				val m = mKnots[j]
				for (i in 0 until 9) avg[i] += w * m[i]
			}
		}
		IkMath.projectToSo3InPlace(avg, 0, out9, 0, wMtM, wA, wV, wEigs)
	}

	private fun so3ExpDxz(dx: Double, dz: Double, out9: DoubleArray) {
		val th = hypot(dx, dz)
		if (th < 1e-10) {
			out9[0] = 1.0
			out9[1] = -dz
			out9[2] = 0.0
			out9[3] = dz
			out9[4] = 1.0
			out9[5] = -dx
			out9[6] = 0.0
			out9[7] = dx
			out9[8] = 1.0
			return
		}
		val kx = dx / th
		val kz = dz / th
		val c = cos(th)
		val s = sin(th)
		val om = 1.0 - c
		out9[0] = c + om * kx * kx
		out9[1] = -s * kz
		out9[2] = om * kx * kz
		out9[3] = s * kz
		out9[4] = c
		out9[5] = -s * kx
		out9[6] = om * kx * kz
		out9[7] = s * kx
		out9[8] = c + om * kz * kz
	}

	private fun addRank1Sym6(
		h: DoubleArray,
		rw: Double,
		i0: Int,
		v0: Double,
		i1: Int,
		v1: Double,
		i2: Int,
		v2: Double,
	) {
		h[i0 * 6 + i0] += rw * v0 * v0
		h[i1 * 6 + i1] += rw * v1 * v1
		h[i2 * 6 + i2] += rw * v2 * v2
		val d01 = rw * v0 * v1
		h[i0 * 6 + i1] += d01
		h[i1 * 6 + i0] += d01
		val d02 = rw * v0 * v2
		h[i0 * 6 + i2] += d02
		h[i2 * 6 + i0] += d02
		val d12 = rw * v1 * v2
		h[i1 * 6 + i2] += d12
		h[i2 * 6 + i1] += d12
	}

	private fun symmetrizeInPlace(m: DoubleArray, n: Int) {
		for (r in 0 until n) {
			for (c in r + 1 until n) {
				val avg = 0.5 * (m[r * n + c] + m[c * n + r])
				m[r * n + c] = avg
				m[c * n + r] = avg
			}
		}
	}

	private fun transpose3(src: DoubleArray, dst: DoubleArray) {
		dst[0] = src[0]
		dst[1] = src[3]
		dst[2] = src[6]
		dst[3] = src[1]
		dst[4] = src[4]
		dst[5] = src[7]
		dst[6] = src[2]
		dst[7] = src[5]
		dst[8] = src[8]
	}

	private fun smoothstep(x: Double): Double {
		val c = x.coerceIn(0.0, 1.0)
		return c * c * (3.0 - 2.0 * c)
	}

	private fun searchSortedLeft(arr: DoubleArray, target: Double): Int {
		var lo = 0
		var hi = arr.size
		while (lo < hi) {
			val mid = (lo + hi) ushr 1
			if (arr[mid] < target) lo = mid + 1 else hi = mid
		}
		return lo
	}

	private fun searchSortedRight(arr: DoubleArray, target: Double): Int {
		var lo = 0
		var hi = arr.size
		while (lo < hi) {
			val mid = (lo + hi) ushr 1
			if (arr[mid] <= target) lo = mid + 1 else hi = mid
		}
		return lo
	}

	private fun interpLinear(x: Double, xp: DoubleArray, fp: DoubleArray): Double {
		val n = xp.size
		if (n == 0) return 0.0
		if (n == 1 || x <= xp[0]) return fp[0]
		if (x >= xp[n - 1]) return fp[n - 1]
		val idx = (searchSortedRight(xp, x) - 1).coerceIn(0, n - 2)
		val denom = xp[idx + 1] - xp[idx]
		val u = if (denom > 1e-12) ((x - xp[idx]) / denom).coerceIn(0.0, 1.0) else 0.0
		return fp[idx] * (1.0 - u) + fp[idx + 1] * u
	}

	private fun unavailableEval(side: Int): CalibV34P8PairEval = CalibV34P8PairEval(
		available = false,
		side = side,
		obsDyn = 0.0,
		velEff = 0.0,
		planeEff = 0.0,
		devR11C25 = 0.0,
		rssR11 = 0.0,
		effN = 0.0,
		hDyn6x6 = null,
	)
}

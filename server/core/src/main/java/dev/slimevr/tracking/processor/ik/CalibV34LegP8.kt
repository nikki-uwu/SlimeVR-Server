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
import kotlin.math.pow
import kotlin.math.round
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Brick 3A (P8): SHARK v4.1 static 6-DOF leg mounting evidence and solver
 * (`leg_evidence.py` + `leg_mount_p8_adapter.py`).
 *
 * Uses exact Ry-invariant P8 physics (Obs A1 hinge twist, Obs A2 screw-home-canceling
 * differential roll, Obs B 3D flexion plane with back-hemisphere guard, Obs C bilateral
 * calm straight-stance gravity gauge) with two-pass Untwist + Refit static solving,
 * fast R11 scan cache, and R12 6x6 dynamic Fisher matrix (`H_dyn`).
 *
 * Mandatory physical guards enforced identically across `staticFit` and `evalDynamicPair`:
 * 1. `non_seated > 0.50`
 * 2. `q_up(HIP, TH) = smoothstep((R_hip[1,1] - 0.55) / 0.20) * smoothstep((R_th[1,1] - 0.25) / 0.20)`
 * 3. Back-hemisphere guard `Rc_p[2,1] < 0.15` on Obs B flexion-plane residuals
 * 4. Monotonic `max(0, cos(phi))^p` + low-angle 10-16 deg taper `q_lo = smoothstep((phi_deg - 10) / 6)`
 *    (`motion` defaults to `COS_POWER = 2.0`; `staticFit` defaults to `0.0` matching Python v4.1).
 *
 * Streams `50 Hz` (`stride = 2` on `100 Hz`) directly from `CalibV34PrecondResult` scalar
 * `FloatArray` quaternions with scalar SoA arrays (`<= 317 KiB` @ 792 s < 512 KiB G1
 * humongous threshold) so peak heap stays well inside `-Xmx128M`.
 */
internal object CalibV34LegP8 {

	const val P8_TAU_EFF_S: Double = 0.20
	const val COS_POWER: Double = 2.0
	const val BACK_HEMISPHERE_MAX_R21: Double = 0.15
	const val NON_SEATED_MIN: Double = 0.50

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

	private const val C_GRAV_RAD: Double = 6.0 * DEG_TO_RAD
	private const val MAX_STEP_RAD: Double = 25.0 * DEG_TO_RAD
	private const val CONV_TOL_RAD: Double = 0.003 * DEG_TO_RAD
	private const val CAUCHY_C: Double = 2.5
	private const val CAUCHY_C2: Double = CAUCHY_C * CAUCHY_C

	private const val INV_S_TW2: Double = 1.0 / (SIGMA_TW_RAD * SIGMA_TW_RAD)
	private const val INV_S_DR2: Double = 1.0 / (SIGMA_DROLL_RAD * SIGMA_DROLL_RAD)
	private const val INV_S_PTH2: Double = 1.0 / (SIGMA_PLANE_TH_RAD * SIGMA_PLANE_TH_RAD)
	private const val INV_S_PSH2: Double = 1.0 / (SIGMA_PLANE_SH_RAD * SIGMA_PLANE_SH_RAD)
	private const val PLANE_SCATTER2: Double =
		SIGMA_PLANE_TH_RAD * SIGMA_PLANE_TH_RAD + SIGMA_PLANE_SH_RAD * SIGMA_PLANE_SH_RAD
	private const val VEL_VARIANCE: Double = (SIGMA_TW_RAD / P8_TAU_EFF_S) * (SIGMA_TW_RAD / P8_TAU_EFF_S)

	private val PASS1_ACTIVE_IDX: IntArray = intArrayOf(0, 1, 2, 3, 5)
	private val ALL6_IDX: IntArray = intArrayOf(0, 1, 2, 3, 4, 5)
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
		val nonSeated50: DoubleArray,
		val clean50NsByImu: Array<BooleanArray?>,
		val finRt50ByImu: Array<BooleanArray?>,
		val intervalOkLeft: BooleanArray?,
		val intervalOkRight: BooleanArray?,
		val wRt50X: Array<DoubleArray?>,
		val wRt50Y: Array<DoubleArray?>,
		val wRt50Z: Array<DoubleArray?>,
	)

	/** Smooth dynamic observability summary returned by [strength]. */
	internal class StrengthInfo(
		val obsDyn: Double,
		val velEff: Double,
		val planeEff: Double,
	)

	/** Pre-mount hinge evidence arrays returned by [motion]. */
	internal class MotionEvidence(
		val cosPhi: DoubleArray,
		val axisX: DoubleArray,
		val axisY: DoubleArray,
		val axisZ: DoubleArray,
		val wVel: DoubleArray,
		val wPlane: DoubleArray,
	)

	/** Read-only bend-vs-walk knee-axis disagreement diagnostic (does not affect fit). */
	internal class BendVsWalkDiag(
		val kneeAxisDiffDeg: Double?,
		val signedShDeg: Double?,
		val signedThDeg: Double?,
		val bendVelEff: Double,
		val walkVelEff: Double,
	)

	/** Per-side static fit diagnostics matching `leg_evidence.static_fit`. */
	internal class StaticFitDiag(
		val obsDyn: Double,
		val velEff: Double,
		val planeEff: Double,
		val standS: Double,
		val iters: Int,
		val stepDeg: Double,
		val pass1StandLockDeg: Double,
		val untwistRefit: Boolean = true,
	)

	private class Grid50(
		val idx50: IntArray,
		val t50: DoubleArray,
		val dt50: DoubleArray,
		val nonSeated50: DoubleArray,
	) {
		val n50: Int get() = idx50.size
	}

	private class GnOutcome(
		val mTh: DoubleArray,
		val mSh: DoubleArray,
		val iters: Int,
		val stepDeg: Double,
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

	/** Compute smooth dynamic observability amplitude in `[0, 1]` (`leg_evidence.strength`). */
	fun strength(wVel: DoubleArray, wPlane: DoubleArray): StrengthInfo {
		var v = 0.0
		var p = 0.0
		for (x in wVel) v += x
		for (x in wPlane) p += x
		val score = smoothstep((v - 2.0) / 8.0) * smoothstep((p - 3.0) / 10.0)
		return StrengthInfo(score, v, p)
	}

	/**
	 * Compute pre-mount hinge evidence weights matching `leg_evidence.motion`.
	 * Evaluated strictly in the upright-entered pre-mount frame so candidate leg
	 * rotations cannot erase the frames that disprove them.
	 * Defaults to `cosPower = COS_POWER` (`2.0`).
	 */
	fun motion(
		t50: DoubleArray,
		dt50: DoubleArray,
		hip11: DoubleArray,
		th11: DoubleArray,
		cosRaw: DoubleArray,
		legFin: BooleanArray,
		rateX: DoubleArray,
		rateY: DoubleArray,
		rateZ: DoubleArray,
		valid: BooleanArray,
		nonSeated50: DoubleArray,
		intervalOk: BooleanArray,
		cosPower: Double = COS_POWER,
	): MotionEvidence {
		val n = t50.size
		val cosOut = DoubleArray(n) { 1.0 }
		val axX = DoubleArray(n)
		val axY = DoubleArray(n)
		val axZ = DoubleArray(n)
		val wVel = DoubleArray(n)
		val wPlane = DoubleArray(n)
		val angleRaw = DoubleArray(n)
		val validEff = BooleanArray(n)

		for (k in 0 until n) {
			val cRaw = if (legFin[k]) cosRaw[k].coerceIn(-1.0, 1.0) else 1.0
			angleRaw[k] = acos(cRaw)
			val ns = nonSeated50[k]
			val nsOk = ns.isFinite() && ns > NON_SEATED_MIN
			val ve = valid[k] &&
				nsOk &&
				legFin[k] &&
				hip11[k].isFinite() &&
				th11[k].isFinite() &&
				dt50[k].isFinite()
			validEff[k] = ve
			if (ve) {
				cosOut[k] = cRaw
			}
		}

		for (k in 0 until n) {
			if (!validEff[k]) continue
			val dtSafe = dt50[k].coerceIn(0.0, 0.10)
			val c = cosOut[k]
			val phiDeg = acos(c) * RAD_TO_DEG
			val qUp = smoothstep((hip11[k] - 0.55) / 0.20) * smoothstep((th11[k] - 0.25) / 0.20)
			val qLo = smoothstep((phiDeg - 10.0) / 6.0)
			val cosPos = max(c, 0.0)
			val cosW = if (cosPower == 0.0) 1.0 else cosPos.pow(cosPower)
			val lever2 = 1.0 - c * c
			val plane = (dtSafe / P8_TAU_EFF_S) * qUp * qLo * (lever2 / (lever2 + PLANE_SCATTER2)) * cosW
			wPlane[k] = plane

			val rxRaw = rateX[k]
			val ryRaw = rateY[k]
			val rzRaw = rateZ[k]
			val rateOk = rxRaw.isFinite() && ryRaw.isFinite() && rzRaw.isFinite()
			val rx = if (rateOk) rxRaw else 0.0
			val ry = if (rateOk) ryRaw else 0.0
			val rz = if (rateOk) rzRaw else 0.0
			val speed2 = rx * rx + ry * ry + rz * rz

			var dphi = 0.0
			var stencil = false
			if (k > 0 && k < n - 1 && k - 1 < intervalOk.size && k < intervalOk.size) {
				val span = t50[k + 1] - t50[k - 1]
				if (intervalOk[k - 1] &&
					intervalOk[k] &&
					legFin[k - 1] &&
					legFin[k] &&
					legFin[k + 1] &&
					span.isFinite() &&
					span > 1e-4 &&
					span < 0.30
				) {
					dphi = (angleRaw[k + 1] - angleRaw[k - 1]) / span
					stencil = true
				}
			}

			if (stencil) {
				val fraction = min(dphi * dphi, speed2) / (speed2 + VEL_VARIANCE)
				wVel[k] = plane * fraction
			}
			val signed = (if (dphi >= 0.0) -1.0 else 1.0) / max(sqrt(speed2), 1e-8)
			axX[k] = rx * signed
			axY[k] = ry * signed
			axZ[k] = rz * signed
		}

		return MotionEvidence(cosOut, axX, axY, axZ, wVel, wPlane)
	}

	/**
	 * Read-only diagnostic measuring functional knee-axis shift between bilateral bends
	 * and unilateral walking swing (`leg_evidence.bend_vs_walk_axis_diagnostic`).
	 */
	fun bendVsWalkAxisDiagnostic(
		precond: CalibV34PrecondResult,
		idx50: IntArray,
		thSlot: Int,
		shSlot: Int,
		effTh: DoubleArray,
		effSh: DoubleArray,
		phiTh: Double,
		phiSh: Double,
		driftTh: DoubleArray,
		driftSh: DoubleArray,
		mThSolved: DoubleArray,
		mShSolved: DoubleArray,
		ev: MotionEvidence,
		cosPhiOpp: DoubleArray?,
		validOpp: BooleanArray?,
	): BendVsWalkDiag {
		if (cosPhiOpp == null || validOpp == null) {
			return BendVsWalkDiag(null, null, null, 0.0, 0.0)
		}
		val sTh = precond.sensors[CalibV34Contracts.imuToSensor(thSlot)]
			?: return BendVsWalkDiag(null, null, null, 0.0, 0.0)
		val sSh = precond.sensors[CalibV34Contracts.imuToSensor(shSlot)]
			?: return BendVsWalkDiag(null, null, null, 0.0, 0.0)

		val n = idx50.size
		val effThSolved = DoubleArray(9)
		val effShSolved = DoubleArray(9)
		IkMath.mat3Mul(effTh, 0, mThSolved, 0, effThSolved, 0)
		IkMath.mat3Mul(effSh, 0, mShSolved, 0, effShSolved, 0)

		val rTmp = DoubleArray(9)
		val rSeg = DoubleArray(9)
		val u3 = DoubleArray(3)
		var wB = 0.0
		var wW = 0.0
		var shBx = 0.0
		var shBz = 0.0
		var shWx = 0.0
		var shWz = 0.0
		var thBx = 0.0
		var thBz = 0.0
		var thWx = 0.0
		var thWz = 0.0

		for (k in 0 until n) {
			val w = ev.wVel[k]
			if (w <= 0.0 || !validOpp[k]) continue
			val phiDeg = acos(ev.cosPhi[k].coerceIn(-1.0, 1.0)) * RAD_TO_DEG
			if (phiDeg < 20.0 || phiDeg > 50.0) continue
			val phiOppDeg = acos(cosPhiOpp[k].coerceIn(-1.0, 1.0)) * RAD_TO_DEG
			val isBend = phiOppDeg >= 18.0 && abs(phiDeg - phiOppDeg) <= 18.0
			val isWalk = phiOppDeg < 16.0 && (phiDeg - phiOppDeg) >= 12.0
			if (!isBend && !isWalk) continue

			val gi = idx50[k]
			val ax = ev.axisX[k]
			val ay = ev.axisY[k]
			val az = ev.axisZ[k]

			evalWorldMat3(sTh, gi, effThSolved, phiTh - driftTh[k], rTmp, rSeg)
			IkMath.mat3MulTransVec(rSeg, 0, ax, ay, az, u3, 0)
			val thUx = w * u3[0]
			val thUz = w * u3[2]

			evalWorldMat3(sSh, gi, effShSolved, phiSh - driftSh[k], rTmp, rSeg)
			IkMath.mat3MulTransVec(rSeg, 0, ax, ay, az, u3, 0)
			val shUx = w * u3[0]
			val shUz = w * u3[2]

			if (isBend) {
				wB += w
				thBx += thUx
				thBz += thUz
				shBx += shUx
				shBz += shUz
			} else {
				wW += w
				thWx += thUx
				thWz += thUz
				shWx += shUx
				shWz += shUz
			}
		}

		val rWb = round3(wB)
		val rWw = round3(wW)
		if (wB < 0.25 || wW < 0.25) {
			return BendVsWalkDiag(null, null, null, rWb, rWw)
		}

		val shB = meanLeftYawDeg(shBx, shBz)
		val shW = meanLeftYawDeg(shWx, shWz)
		val thB = meanLeftYawDeg(thBx, thBz)
		val thW = meanLeftYawDeg(thWx, thWz)

		var signedSh: Double? = null
		var diffAbs: Double? = null
		if (shB != null && shW != null) {
			val d = wrapDeg(shW - shB)
			signedSh = round3(d)
			diffAbs = round3(abs(d))
		}
		val signedTh = if (thB != null && thW != null) round3(wrapDeg(thW - thB)) else null
		return BendVsWalkDiag(diffAbs, signedSh, signedTh, rWb, rWw)
	}

	/**
	 * Solve one constant 3D mounting pair per leg independently via two-pass
	 * `leg_evidence.static_fit` (Untwist + Refit).
	 *
	 * Preserves the exact signature expected by `CalibV34BodySolver.kt` and tests.
	 * Optional `staticCosPower` defaults to `0.0` matching Python `leg_evidence.static_fit`.
	 */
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
		staticCosPower: Double = 0.0,
	): CalibV34P8Result {
		val nGrid = precond.nGrid
		if (nGrid < 10) return CalibV34P8Result(emptyMap(), 0.0, 0.0, 0.0, 0)
		val dtS = if (balance.dtS > 1e-6) balance.dtS else CalibV34Contracts.DT_GRID
		val grid = build50HzGrid(nGrid, dtS, regimes.nonSeatedW)

		if (!isImuPresent(precond, CalibV34Contracts.IMU_HIP)) {
			return CalibV34P8Result(emptyMap(), 0.0, 0.0, 0.0, grid.n50)
		}

		// Effective right-side matrices: R_right_eff[s] = R_stand[s]^T @ pre_rr[s]
		val rRightEff = arrayOfNulls<DoubleArray>(CalibV34Contracts.NUM_IMU)
		val drift50 = arrayOfNulls<DoubleArray>(CalibV34Contracts.NUM_IMU)
		val fin50 = arrayOfNulls<BooleanArray>(CalibV34Contracts.NUM_IMU)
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

			val finRt = buildFin50(precond, grid, slot)
			val f50 = BooleanArray(grid.n50)
			val cleanNs = buildClean50Ns(precond, regimes, balance, segmentMask, grid, slot)
			val v50 = BooleanArray(grid.n50)
			for (k in 0 until grid.n50) {
				val ok = finRt[k] && (phiRad[slot] - dArr[k]).isFinite()
				f50[k] = ok
				v50[k] = cleanNs[k] && ok
			}
			fin50[slot] = f50
			valid50[slot] = v50
		}

		// Ry leaves row 1 invariant -> W[1,1] = dot(R_raw[row 1], eff[col 1])
		val ryHip = computeRow1Col1(
			precond,
			CalibV34Contracts.IMU_HIP,
			rRightEff[CalibV34Contracts.IMU_HIP]!!,
			grid,
			fin50[CalibV34Contracts.IMU_HIP]!!,
		)
		val hasChest = rRightEff[CalibV34Contracts.IMU_CHEST] != null
		val ryCh = if (hasChest) {
			computeRow1Col1(
				precond,
				CalibV34Contracts.IMU_CHEST,
				rRightEff[CalibV34Contracts.IMU_CHEST]!!,
				grid,
				fin50[CalibV34Contracts.IMU_CHEST]!!,
			)
		} else {
			null
		}

		// Bilateral calm upright standing gate when all 6 torso+leg sensors are present
		var bilateralGate: DoubleArray? = null
		var standSBi = 0.0
		val all6 = hasChest &&
			rRightEff[CalibV34Contracts.IMU_L_TH] != null &&
			rRightEff[CalibV34Contracts.IMU_R_TH] != null &&
			rRightEff[CalibV34Contracts.IMU_L_SH] != null &&
			rRightEff[CalibV34Contracts.IMU_R_SH] != null
		if (all6 && ryCh != null) {
			val gate = DoubleArray(grid.n50)
			standSBi = computeBilateralStandGate(
				precond, rRightEff, phiRad, drift50, grid, valid50, fin50, ryHip, ryCh, gate,
			)
			bilateralGate = gate
		}

		val slotsOut = LinkedHashMap<Int, CalibV34P8SlotMount>(4)
		var leftObsDyn = 0.0
		var rightObsDyn = 0.0
		val decomp = DoubleArray(3)
		val zeros50 = DoubleArray(grid.n50)
		val vHip = valid50[CalibV34Contracts.IMU_HIP]!!
		for (side in 0..1) {
			val th = if (side == 0) CalibV34Contracts.IMU_L_TH else CalibV34Contracts.IMU_R_TH
			val sh = if (side == 0) CalibV34Contracts.IMU_L_SH else CalibV34Contracts.IMU_R_SH
			val effTh = rRightEff[th] ?: continue
			val effSh = rRightEff[sh] ?: continue
			val ivOk = buildIntervalOk(precond, balance, segmentMask, grid, th, sh)
			val vTh = valid50[th]!!
			val vSh = valid50[sh]!!
			val good = BooleanArray(grid.n50)
			for (k in 0 until grid.n50) {
				good[k] = vHip[k] && vTh[k] && vSh[k]
			}
			val standArr = bilateralGate ?: zeros50
			val pairOut = staticFit(
				precond = precond,
				grid = grid,
				th = th,
				sh = sh,
				effTh = effTh,
				effSh = effSh,
				phiTh = phiRad[th],
				phiSh = phiRad[sh],
				driftTh = drift50[th]!!,
				driftSh = drift50[sh]!!,
				ryHip = ryHip,
				finTh = fin50[th]!!,
				finSh = fin50[sh]!!,
				valid = good,
				intervalOk = ivOk,
				stand = standArr,
				cosPower = staticCosPower,
			)
			if (side == 0) leftObsDyn = pairOut.third.obsDyn else rightObsDyn = pairOut.third.obsDyn
			decomposeRyExpDxz(pairOut.first, decomp)
			slotsOut[th] = CalibV34P8SlotMount(th, decomp[0], decomp[1], decomp[2], pairOut.first)
			decomposeRyExpDxz(pairOut.second, decomp)
			slotsOut[sh] = CalibV34P8SlotMount(sh, decomp[0], decomp[1], decomp[2], pairOut.second)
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
		val grid = build50HzGrid(nGrid, dtS, regimes.nonSeatedW)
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
		// v4.1: knee interval validity depends only on the two leg sensors, gated by HIP presence
		val hasHip = clean50[CalibV34Contracts.IMU_HIP] != null
		val ivL = if (hasHip && clean50[CalibV34Contracts.IMU_L_TH] != null && clean50[CalibV34Contracts.IMU_L_SH] != null) {
			buildIntervalOk(precond, balance, segmentMask, grid, CalibV34Contracts.IMU_L_TH, CalibV34Contracts.IMU_L_SH)
		} else {
			null
		}
		val ivR = if (hasHip && clean50[CalibV34Contracts.IMU_R_TH] != null && clean50[CalibV34Contracts.IMU_R_SH] != null) {
			buildIntervalOk(precond, balance, segmentMask, grid, CalibV34Contracts.IMU_R_TH, CalibV34Contracts.IMU_R_SH)
		} else {
			null
		}
		return FastScanCache(
			precond, rStand, grid.idx50, grid.t50, grid.dt50, grid.nonSeated50,
			clean50, finRt50, ivL, ivR, wX, wY, wZ,
		)
	}

	/**
	 * Evaluate exact P8 dynamic residuals (Obs A1, A2, B), Cauchy deviance, and optional 6x6 FIM.
	 * Uses shared [motion] with `COS_POWER = 2.0` and back-hemisphere guard `Rc_p[2,1] < 0.15`.
	 */
	fun evalDynamicPair(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult,
		segmentMask: CalibV34SegmentMask,
		r8: CalibV34BodyResult,
		side: Int,
		computeHessian: Boolean = false,
		cosPower: Double = COS_POWER,
	): CalibV34P8PairEval {
		val nGrid = precond.nGrid
		if (nGrid < 10) return unavailableEval(side)
		val dtS = if (balance.dtS > 1e-6) balance.dtS else CalibV34Contracts.DT_GRID
		val t0S = regimes.standAnchorIdx * dtS
		val th = if (side == 0) CalibV34Contracts.IMU_L_TH else CalibV34Contracts.IMU_R_TH
		val sh = if (side == 0) CalibV34Contracts.IMU_L_SH else CalibV34Contracts.IMU_R_SH
		if (!isImuPresent(precond, CalibV34Contracts.IMU_HIP) ||
			!isImuPresent(precond, th) ||
			!isImuPresent(precond, sh)
		) {
			return unavailableEval(side)
		}
		val grid = build50HzGrid(nGrid, dtS, regimes.nonSeatedW)
		val cleanHip = buildClean50Ns(precond, regimes, balance, segmentMask, grid, CalibV34Contracts.IMU_HIP)
		val cleanTh = buildClean50Ns(precond, regimes, balance, segmentMask, grid, th)
		val cleanSh = buildClean50Ns(precond, regimes, balance, segmentMask, grid, sh)
		val finHip = buildFin50(precond, grid, CalibV34Contracts.IMU_HIP)
		val finTh = buildFin50(precond, grid, th)
		val finSh = buildFin50(precond, grid, sh)
		val ivOk = buildIntervalOk(precond, balance, segmentMask, grid, th, sh)
		val driftHip = DoubleArray(grid.n50)
		val driftTh = DoubleArray(grid.n50)
		val driftSh = DoubleArray(grid.n50)
		for (k in 0 until grid.n50) {
			val tk = grid.t50[k]
			driftHip[k] = evalDriftOnR8(r8, CalibV34Contracts.IMU_HIP, tk, t0S)
			driftTh[k] = evalDriftOnR8(r8, th, tk, t0S)
			driftSh[k] = evalDriftOnR8(r8, sh, tk, t0S)
		}
		return evalDynamicPairCore(
			precond, r8.rStand, grid, side, th, sh,
			r8.psiBody0Rad, r8.phiRad, r8.dyRad, r8.dxRad, r8.dzRad,
			driftHip, driftTh, driftSh,
			cleanHip, cleanTh, cleanSh,
			finHip, finTh, finSh, ivOk,
			null, null, null, null, null, null,
			computeHessian,
			cosPower,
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
		cosPower: Double = COS_POWER,
	): CalibV34P8PairEval {
		val th = if (side == 0) CalibV34Contracts.IMU_L_TH else CalibV34Contracts.IMU_R_TH
		val sh = if (side == 0) CalibV34Contracts.IMU_L_SH else CalibV34Contracts.IMU_R_SH
		val cleanHip = cache.clean50NsByImu[CalibV34Contracts.IMU_HIP] ?: return unavailableEval(side)
		val cleanTh = cache.clean50NsByImu[th] ?: return unavailableEval(side)
		val cleanSh = cache.clean50NsByImu[sh] ?: return unavailableEval(side)
		val ivOk = (if (side == 0) cache.intervalOkLeft else cache.intervalOkRight) ?: return unavailableEval(side)
		val grid = Grid50(cache.idx50, cache.t50, cache.dt50, cache.nonSeated50)
		val driftHip = DoubleArray(grid.n50)
		val driftTh = DoubleArray(grid.n50)
		val driftSh = DoubleArray(grid.n50)
		for (k in 0 until grid.n50) {
			val tk = grid.t50[k]
			driftHip[k] = driftEval(CalibV34Contracts.IMU_HIP, tk)
			driftTh[k] = driftEval(th, tk)
			driftSh[k] = driftEval(sh, tk)
		}
		return evalDynamicPairCore(
			cache.precond, cache.rStand, grid, side, th, sh,
			psi0Rad, phiRad, dyRad, dxRad, dzRad,
			driftHip, driftTh, driftSh,
			cleanHip, cleanTh, cleanSh,
			cache.finRt50ByImu[CalibV34Contracts.IMU_HIP]!!,
			cache.finRt50ByImu[th]!!,
			cache.finRt50ByImu[sh]!!,
			ivOk,
			cache.wRt50X[th], cache.wRt50Y[th], cache.wRt50Z[th],
			cache.wRt50X[sh], cache.wRt50Y[sh], cache.wRt50Z[sh],
			computeHessian,
			cosPower,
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
		driftHip: DoubleArray,
		driftTh: DoubleArray,
		driftSh: DoubleArray,
		cleanHip: BooleanArray,
		cleanTh: BooleanArray,
		cleanSh: BooleanArray,
		finRtHip: BooleanArray,
		finRtTh: BooleanArray,
		finRtSh: BooleanArray,
		ivOk: BooleanArray,
		wRtThX: DoubleArray?,
		wRtThY: DoubleArray?,
		wRtThZ: DoubleArray?,
		wRtShX: DoubleArray?,
		wRtShY: DoubleArray?,
		wRtShZ: DoubleArray?,
		computeHessian: Boolean,
		cosPower: Double,
	): CalibV34P8PairEval {
		val n50 = grid.n50
		val effHip = buildRRightEff(
			rStand[CalibV34Contracts.IMU_HIP],
			psi0Rad,
			phiRad[CalibV34Contracts.IMU_HIP],
			dyRad[CalibV34Contracts.IMU_HIP],
			dxRad[CalibV34Contracts.IMU_HIP],
			dzRad[CalibV34Contracts.IMU_HIP],
		)
		val effTh = buildRRightEff(rStand[th], psi0Rad, phiRad[th], dyRad[th], dxRad[th], dzRad[th])
		val effSh = buildRRightEff(rStand[sh], psi0Rad, phiRad[sh], dyRad[sh], dxRad[sh], dzRad[sh])
		val rawEffTh = DoubleArray(9)
		val rawEffSh = DoubleArray(9)
		transpose3(rStand[th], rawEffTh)
		transpose3(rStand[sh], rawEffSh)

		val finHip = combineFinAng(finRtHip, phiRad[CalibV34Contracts.IMU_HIP], driftHip)
		val finTh = combineFinAng(finRtTh, phiRad[th], driftTh)
		val finSh = combineFinAng(finRtSh, phiRad[sh], driftSh)

		val ryHip = computeRow1Col1(precond, CalibV34Contracts.IMU_HIP, effHip, grid, finHip)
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

		// Pre-mount leg evidence inputs (without candidate r_right mounts)
		val sTh = precond.sensors[CalibV34Contracts.imuToSensor(th)]!!
		val sSh = precond.sensors[CalibV34Contracts.imuToSensor(sh)]!!
		val ryRawTh = DoubleArray(n50)
		val cosRaw = DoubleArray(n50)
		val legFin = BooleanArray(n50)
		val validPair = BooleanArray(n50)
		val rateX = DoubleArray(n50)
		val rateY = DoubleArray(n50)
		val rateZ = DoubleArray(n50)
		val rTmp = DoubleArray(9)
		val rRawTh = DoubleArray(9)
		val rRawSh = DoubleArray(9)

		for (k in 0 until n50) {
			val gi = grid.idx50[k]
			val okTh = finTh[k]
			val okSh = finSh[k]
			if (okTh) evalWorldMat3(sTh, gi, rawEffTh, phiRad[th] - driftTh[k], rTmp, rRawTh) else IkMath.setIdentityMat3(rRawTh, 0)
			if (okSh) evalWorldMat3(sSh, gi, rawEffSh, phiRad[sh] - driftSh[k], rTmp, rRawSh) else IkMath.setIdentityMat3(rRawSh, 0)
			ryRawTh[k] = rRawTh[4]
			legFin[k] = okTh && okSh
			cosRaw[k] = if (legFin[k]) {
				(rRawTh[1] * rRawSh[1] + rRawTh[4] * rRawSh[4] + rRawTh[7] * rRawSh[7]).coerceIn(-1.0, 1.0)
			} else {
				1.0
			}
			validPair[k] = cleanHip[k] && finHip[k] && cleanTh[k] && okTh && cleanSh[k] && okSh
			rateX[k] = wShX[k] - wThX[k]
			rateY[k] = wShY[k] - wThY[k]
			rateZ[k] = wShZ[k] - wThZ[k]
		}

		val ev = motion(
			grid.t50, grid.dt50, ryHip, ryRawTh, cosRaw, legFin,
			rateX, rateY, rateZ, validPair, grid.nonSeated50, ivOk, cosPower,
		)
		val info = strength(ev.wVel, ev.wPlane)
		val hDyn = if (computeHessian) DoubleArray(36) else null
		val acc = accumulateDynamicDeviance(
			sTh, sSh, grid, effTh, effSh, phiRad[th], phiRad[sh], driftTh, driftSh, ev, hDyn,
		)
		if (hDyn != null) symmetrizeInPlace(hDyn, 6)
		return CalibV34P8PairEval(
			available = true,
			side = side,
			obsDyn = info.obsDyn,
			velEff = info.velEff,
			planeEff = info.planeEff,
			devR11C25 = acc[0],
			rssR11 = acc[1],
			effN = acc[2],
			hDyn6x6 = hDyn,
		)
	}

	private fun accumulateDynamicDeviance(
		sTh: CalibV34PrecondSensor,
		sSh: CalibV34PrecondSensor,
		grid: Grid50,
		effTh: DoubleArray,
		effSh: DoubleArray,
		phiTh: Double,
		phiSh: Double,
		driftTh: DoubleArray,
		driftSh: DoubleArray,
		ev: MotionEvidence,
		hDyn: DoubleArray?,
	): DoubleArray {
		val rTmp = DoubleArray(9)
		val rTh = DoubleArray(9)
		val rSh = DoubleArray(9)
		val rc = DoubleArray(9)
		val utV = DoubleArray(3)
		val usV = DoubleArray(3)
		var devR11C25 = 0.0
		var rssR11 = 0.0
		var effN = 0.0

		for (k in 0 until grid.n50) {
			val wv = ev.wVel[k]
			val wp = ev.wPlane[k]
			if (wv <= 0.0 && wp <= 0.0) continue
			val gi = grid.idx50[k]
			evalWorldMat3(sTh, gi, effTh, phiTh - driftTh[k], rTmp, rTh)
			evalWorldMat3(sSh, gi, effSh, phiSh - driftSh[k], rTmp, rSh)

			if (wv > 0.0) {
				val ux = ev.axisX[k]
				val uy = ev.axisY[k]
				val uz = ev.axisZ[k]
				IkMath.mat3MulTransVec(rTh, 0, ux, uy, uz, utV, 0)
				IkMath.mat3MulTransVec(rSh, 0, ux, uy, uz, usV, 0)
				val cphi = ev.cosPhi[k]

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

			if (wp > 0.0) {
				IkMath.mat3MulTransA(rTh, 0, rSh, 0, rc, 0)
				// Guard 3: Back-hemisphere guard identical to static_fit
				if (rc[7] < BACK_HEMISPHERE_MAX_R21) {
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
		return doubleArrayOf(devR11C25, rssR11, effN)
	}

	// -------------------------------------------------------------------------
	// Static two-pass Untwist + Refit solver (leg_evidence.static_fit)
	// -------------------------------------------------------------------------

	private fun staticFit(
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
		finTh: BooleanArray,
		finSh: BooleanArray,
		valid: BooleanArray,
		intervalOk: BooleanArray,
		stand: DoubleArray,
		cosPower: Double,
	): Triple<DoubleArray, DoubleArray, StaticFitDiag> {
		val n = grid.n50
		val sTh = precond.sensors[CalibV34Contracts.imuToSensor(th)]!!
		val sSh = precond.sensors[CalibV34Contracts.imuToSensor(sh)]!!

		val wThX = DoubleArray(n)
		val wThY = DoubleArray(n)
		val wThZ = DoubleArray(n)
		val wShX = DoubleArray(n)
		val wShY = DoubleArray(n)
		val wShZ = DoubleArray(n)
		computeWorldAngVelStreaming(precond, th, effTh, phiTh, driftTh, grid, finTh, wThX, wThY, wThZ)
		computeWorldAngVelStreaming(precond, sh, effSh, phiSh, driftSh, grid, finSh, wShX, wShY, wShZ)

		val ryTh = DoubleArray(n)
		val cosRaw = DoubleArray(n)
		val legFin = BooleanArray(n)
		val rateX = DoubleArray(n)
		val rateY = DoubleArray(n)
		val rateZ = DoubleArray(n)
		val rTmp = DoubleArray(9)
		val rTh = DoubleArray(9)
		val rSh = DoubleArray(9)

		for (k in 0 until n) {
			val gi = grid.idx50[k]
			val okTh = finTh[k]
			val okSh = finSh[k]
			if (okTh) evalWorldMat3(sTh, gi, effTh, phiTh - driftTh[k], rTmp, rTh) else IkMath.setIdentityMat3(rTh, 0)
			if (okSh) evalWorldMat3(sSh, gi, effSh, phiSh - driftSh[k], rTmp, rSh) else IkMath.setIdentityMat3(rSh, 0)
			ryTh[k] = rTh[4]
			legFin[k] = okTh && okSh
			cosRaw[k] = if (legFin[k]) {
				(rTh[1] * rSh[1] + rTh[4] * rSh[4] + rTh[7] * rSh[7]).coerceIn(-1.0, 1.0)
			} else {
				1.0
			}
			rateX[k] = wShX[k] - wThX[k]
			rateY[k] = wShY[k] - wThY[k]
			rateZ[k] = wShZ[k] - wThZ[k]
		}

		val ev1 = motion(
			grid.t50, grid.dt50, ryHip, ryTh, cosRaw, legFin,
			rateX, rateY, rateZ, valid, grid.nonSeated50, intervalOk, cosPower,
		)
		val d1 = strength(ev1.wVel, ev1.wPlane)
		if (!d1.obsDyn.isFinite() || d1.obsDyn < 1e-3) {
			return Triple(
				IkMath.identityMat3(),
				IkMath.identityMat3(),
				StaticFitDiag(d1.obsDyn, d1.velEff, d1.planeEff, 0.0, 0, 0.0, 0.0, true),
			)
		}

		val st = DoubleArray(n)
		var stSum = 0.0
		for (k in 0 until n) {
			val ns = grid.nonSeated50[k]
			val nsOk = ns.isFinite() && ns > NON_SEATED_MIN
			val dt = grid.dt50[k]
			val sv = stand[k]
			if (valid[k] && nsOk && dt.isFinite() && sv.isFinite()) {
				val v = max(sv, 0.0) * dt.coerceIn(0.0, 0.10)
				st[k] = v
				stSum += v
			}
		}

		val sig = doubleArrayOf(
			SIGMA_ID_PITCH_RAD,
			SIGMA_ID_TW_RAD,
			SIGMA_ID_ROLL_TH_RAD,
			SIGMA_ID_PITCH_RAD,
			SIGMA_ID_TW_RAD,
			SIGMA_ID_ROLL_SH_RAD,
		)
		val prior1 = buildPrior(sig, d1.obsDyn)
		val ws1 = DoubleArray(n)
		if (stSum > 0.25) {
			val scale = d1.obsDyn / stSum
			for (k in 0 until n) ws1[k] = st[k] * scale
		}

		// Pass 1: twist-immune thigh-side bend plane + upright gravity, ankle axial yaw frozen
		val p1 = solve1DofGn(
			sTh, sSh, grid, effTh, effSh, phiTh, phiSh, driftTh, driftSh,
			IkMath.identityMat3(), IkMath.identityMat3(), prior1,
			ev = null, twistY = null, ws = if (stSum > 0.25) ws1 else null,
			wPlane = ev1.wPlane, maxIters = 20, activeIdx = PASS1_ACTIVE_IDX, planeOnlyThigh = true,
		)

		val m1Th = p1.mTh
		val m1Sh = p1.mSh
		val alpha = lockAnkleAxialYaw(
			sTh, sSh, grid, effTh, effSh, phiTh, phiSh, driftTh, driftSh,
			m1Th, m1Sh, valid, st, stSum, ev1.cosPhi,
		)

		// Unwind ankle axial twist frame-by-frame around M1[1] bone shaft (+Y)
		val twistY = DoubleArray(n)
		val shUntwOk = BooleanArray(n)
		computeAnkleTwistSeries(
			sTh, sSh, grid, effTh, effSh, phiTh, phiSh, driftTh, driftSh,
			m1Th, m1Sh, finSh, twistY, shUntwOk,
		)

		// Pass 2: full 1-DOF refit on (thigh, untwisted ankle) starting from M1
		computeUntwistedAngVelStreaming(
			sSh, effSh, phiSh, driftSh, m1Sh, twistY, grid, shUntwOk, wShX, wShY, wShZ,
		)
		val rTmpB = DoubleArray(9)
		val rTmpC = DoubleArray(9)
		for (k in 0 until n) {
			val gi = grid.idx50[k]
			val okTh = finTh[k]
			val okSh = shUntwOk[k]
			if (okTh) evalWorldMat3(sTh, gi, effTh, phiTh - driftTh[k], rTmp, rTh) else IkMath.setIdentityMat3(rTh, 0)
			if (okSh) {
				evalUntwistedAnkleMat3(sSh, gi, effSh, phiSh - driftSh[k], m1Sh, twistY[k], rTmp, rTmpB, rTmpC, rSh)
			} else {
				IkMath.setIdentityMat3(rSh, 0)
			}
			legFin[k] = okTh && okSh
			cosRaw[k] = if (legFin[k]) {
				(rTh[1] * rSh[1] + rTh[4] * rSh[4] + rTh[7] * rSh[7]).coerceIn(-1.0, 1.0)
			} else {
				1.0
			}
			rateX[k] = wShX[k] - wThX[k]
			rateY[k] = wShY[k] - wThY[k]
			rateZ[k] = wShZ[k] - wThZ[k]
		}

		val ev2 = motion(
			grid.t50, grid.dt50, ryHip, ryTh, cosRaw, legFin,
			rateX, rateY, rateZ, valid, grid.nonSeated50, intervalOk, cosPower,
		)
		val d2 = strength(ev2.wVel, ev2.wPlane)
		if (!d2.obsDyn.isFinite() || d2.obsDyn < 1e-3) {
			return Triple(
				m1Th,
				m1Sh,
				StaticFitDiag(d1.obsDyn, d1.velEff, d1.planeEff, stSum, p1.iters, p1.stepDeg, alpha * RAD_TO_DEG, true),
			)
		}

		val prior2 = buildPrior(sig, d2.obsDyn)
		val ws2 = DoubleArray(n)
		if (stSum > 0.25) {
			val scale = d2.obsDyn / stSum
			for (k in 0 until n) ws2[k] = st[k] * scale
		}

		val p2 = solve1DofGn(
			sTh, sSh, grid, effTh, effSh, phiTh, phiSh, driftTh, driftSh,
			m1Th, m1Sh, prior2,
			ev = ev2, twistY = twistY, ws = if (stSum > 0.25) ws2 else null,
			wPlane = ev2.wPlane, maxIters = 14, activeIdx = ALL6_IDX, planeOnlyThigh = false,
		)
		return Triple(
			p2.mTh,
			p2.mSh,
			StaticFitDiag(d1.obsDyn, d1.velEff, d1.planeEff, stSum, p2.iters, p2.stepDeg, alpha * RAD_TO_DEG, true),
		)
	}

	private fun lockAnkleAxialYaw(
		sTh: CalibV34PrecondSensor,
		sSh: CalibV34PrecondSensor,
		grid: Grid50,
		effTh: DoubleArray,
		effSh: DoubleArray,
		phiTh: Double,
		phiSh: Double,
		driftTh: DoubleArray,
		driftSh: DoubleArray,
		m1Th: DoubleArray,
		m1Sh: DoubleArray,
		valid: BooleanArray,
		st: DoubleArray,
		stSum: Double,
		cosPhi: DoubleArray,
	): Double {
		val n = grid.n50
		val useStand = stSum > 0.25
		var wLkSum = 0.0
		val wLk = if (useStand) {
			wLkSum = stSum
			st
		} else {
			val tmp = DoubleArray(n)
			for (k in 0 until n) {
				val ns = grid.nonSeated50[k]
				val nsOk = ns.isFinite() && ns > NON_SEATED_MIN
				val dt = grid.dt50[k]
				if (!valid[k] || !nsOk || !dt.isFinite()) continue
				val phiDeg = acos(cosPhi[k].coerceIn(-1.0, 1.0)) * RAD_TO_DEG
				if (phiDeg < 15.0) {
					val w = (1.0 - smoothstep((phiDeg - 10.0) / 5.0)) * dt.coerceIn(0.0, 0.10)
					tmp[k] = w
					wLkSum += w
				}
			}
			if (wLkSum > 0.05) tmp else return 0.0
		}
		if (wLkSum <= 0.0) return 0.0

		val rTmp = DoubleArray(9)
		val rTh = DoubleArray(9)
		val rSh = DoubleArray(9)
		val a = DoubleArray(9)
		val b = DoubleArray(9)
		var sum00 = 0.0
		var sum02 = 0.0
		for (k in 0 until n) {
			val w = wLk[k]
			if (w <= 0.0) continue
			val gi = grid.idx50[k]
			evalWorldMat3(sTh, gi, effTh, phiTh - driftTh[k], rTmp, rTh)
			evalWorldMat3(sSh, gi, effSh, phiSh - driftSh[k], rTmp, rSh)
			IkMath.mat3Mul(rTh, 0, m1Th, 0, a, 0)
			IkMath.mat3Mul(rSh, 0, m1Sh, 0, b, 0)
			sum00 += w * (a[0] * b[0] + a[3] * b[3] + a[6] * b[6])
			sum02 += w * (a[0] * b[2] + a[3] * b[5] + a[6] * b[8])
		}
		val cLk = sum00 / wLkSum
		val sLk = sum02 / wLkSum
		if (cLk.isFinite() && sLk.isFinite() && hypot(cLk, sLk) > 1e-9) {
			val alpha = atan2(-sLk, cLk)
			val ry = DoubleArray(9)
			val updated = DoubleArray(9)
			IkMath.rotYMat3(alpha, ry, 0)
			IkMath.mat3Mul(m1Sh, 0, ry, 0, updated, 0)
			System.arraycopy(updated, 0, m1Sh, 0, 9)
			return alpha
		}
		return 0.0
	}

	private fun computeAnkleTwistSeries(
		sTh: CalibV34PrecondSensor,
		sSh: CalibV34PrecondSensor,
		grid: Grid50,
		effTh: DoubleArray,
		effSh: DoubleArray,
		phiTh: Double,
		phiSh: Double,
		driftTh: DoubleArray,
		driftSh: DoubleArray,
		m1Th: DoubleArray,
		m1Sh: DoubleArray,
		finSh: BooleanArray,
		outTwistY: DoubleArray,
		outUntwOk: BooleanArray,
	) {
		val rTmp = DoubleArray(9)
		val rTh = DoubleArray(9)
		val rSh = DoubleArray(9)
		val a = DoubleArray(9)
		val b = DoubleArray(9)
		val rTmpB = DoubleArray(9)
		val rTmpC = DoubleArray(9)
		val rUntw = DoubleArray(9)

		for (k in 0 until grid.n50) {
			val gi = grid.idx50[k]
			evalWorldMat3(sTh, gi, effTh, phiTh - driftTh[k], rTmp, rTh)
			evalWorldMat3(sSh, gi, effSh, phiSh - driftSh[k], rTmp, rSh)
			IkMath.mat3Mul(rTh, 0, m1Th, 0, a, 0)
			IkMath.mat3Mul(rSh, 0, m1Sh, 0, b, 0)
			val t00 = a[0] * b[0] + a[3] * b[3] + a[6] * b[6]
			val t02 = a[0] * b[2] + a[3] * b[5] + a[6] * b[8]
			val twRaw = atan2(t02, t00)
			val tw = if (twRaw.isFinite()) twRaw else 0.0
			outTwistY[k] = tw
			if (!finSh[k]) {
				outUntwOk[k] = false
				continue
			}
			evalUntwistedAnkleMat3(sSh, gi, effSh, phiSh - driftSh[k], m1Sh, tw, rTmp, rTmpB, rTmpC, rUntw)
			outUntwOk[k] = isMat3Finite(rUntw)
		}
	}

	private fun solve1DofGn(
		sTh: CalibV34PrecondSensor,
		sSh: CalibV34PrecondSensor,
		grid: Grid50,
		effTh: DoubleArray,
		effSh: DoubleArray,
		phiTh: Double,
		phiSh: Double,
		driftTh: DoubleArray,
		driftSh: DoubleArray,
		mInitTh: DoubleArray,
		mInitSh: DoubleArray,
		prior: DoubleArray,
		ev: MotionEvidence?,
		twistY: DoubleArray?,
		ws: DoubleArray?,
		wPlane: DoubleArray,
		maxIters: Int,
		activeIdx: IntArray,
		planeOnlyThigh: Boolean,
	): GnOutcome {
		val mTh = mInitTh.copyOf()
		val mSh = mInitSh.copyOf()
		val h = DoubleArray(36)
		val b = DoubleArray(6)
		val log3 = DoubleArray(3)
		val step = DoubleArray(6)
		val dR = DoubleArray(9)
		val mNext = DoubleArray(9)
		val rTmp = DoubleArray(9)
		val rTmpB = DoubleArray(9)
		val rTmpC = DoubleArray(9)
		val rTh = DoubleArray(9)
		val rSh = DoubleArray(9)
		val rThM = DoubleArray(9)
		val rShM = DoubleArray(9)
		val rRel = DoubleArray(9)
		val uLoc = DoubleArray(3)
		val a3 = DoubleArray(3)
		val c3 = DoubleArray(3)

		var peak = 0.0
		var iters = 0
		val hasVel = !planeOnlyThigh && ev != null
		val hasStand = ws != null
		val n = grid.n50

		for (it in 0 until maxIters) {
			iters = it + 1
			h.fill(0.0)
			for (i in 0 until 6) h[i * 6 + i] = prior[i]
			IkMath.so3Log(mTh, 0, log3, 0)
			b[0] = -prior[0] * log3[0]
			b[1] = -prior[1] * log3[1]
			b[2] = -prior[2] * log3[2]
			IkMath.so3Log(mSh, 0, log3, 0)
			b[3] = -prior[3] * log3[0]
			b[4] = -prior[4] * log3[1]
			b[5] = -prior[5] * log3[2]

			for (k in 0 until n) {
				val wv = if (hasVel) ev!!.wVel[k] else 0.0
				val wp = wPlane[k]
				val wsk = if (hasStand) ws!![k] else 0.0
				if (wv <= 0.0 && wp <= 0.0 && wsk <= 0.0) continue

				val gi = grid.idx50[k]
				evalWorldMat3(sTh, gi, effTh, phiTh - driftTh[k], rTmp, rTh)
				if (twistY != null) {
					evalUntwistedAnkleMat3(sSh, gi, effSh, phiSh - driftSh[k], mInitSh, twistY[k], rTmp, rTmpB, rTmpC, rSh)
				} else {
					evalWorldMat3(sSh, gi, effSh, phiSh - driftSh[k], rTmp, rSh)
				}

				if (wv > 0.0 && ev != null) {
					val ux = ev.axisX[k]
					val uy = ev.axisY[k]
					val uz = ev.axisZ[k]
					IkMath.mat3MulTransVec(rTh, 0, ux, uy, uz, uLoc, 0)
					IkMath.mat3MulTransVec(mTh, 0, uLoc[0], uLoc[1], uLoc[2], a3, 0)
					IkMath.mat3MulTransVec(rSh, 0, ux, uy, uz, uLoc, 0)
					IkMath.mat3MulTransVec(mSh, 0, uLoc[0], uLoc[1], uLoc[2], c3, 0)
					val cp = ev.cosPhi[k]

					val rA = hypot(a3[0], a3[2])
					val eA = rA * atan2(a3[2], a3[0])
					addGn1(h, b, eA, wv, SIGMA_TW_RAD, CAUCHY_TW_RAD, 1, rA)

					val rC = hypot(c3[0], c3[2])
					val eC = rC * atan2(c3[2], c3[0])
					addGn1(h, b, eC, wv, SIGMA_TW_RAD, CAUCHY_TW_RAD, 4, rC)

					val jRoll = 0.5 * (a3[0] + cp * c3[0])
					addGn2(h, b, a3[1] - cp * c3[1], wv, SIGMA_DROLL_RAD, CAUCHY_DROLL_RAD, 2, -jRoll, 5, jRoll)
				}

				if (wp > 0.0 || wsk > 0.0) {
					IkMath.mat3Mul(rTh, 0, mTh, 0, rThM, 0)
					IkMath.mat3Mul(rSh, 0, mSh, 0, rShM, 0)
				}

				if (wp > 0.0) {
					IkMath.mat3MulTransA(rThM, 0, rShM, 0, rRel, 0)
					// Guard 3: Back-hemisphere guard Rc_p[2,1] < 0.15
					if (rRel[7] < BACK_HEMISPHERE_MAX_R21) {
						val jRollP = 0.5 * (rRel[4] + rRel[0])
						addGn3(h, b, rRel[1], wp, SIGMA_PLANE_TH_RAD, CAUCHY_PLANE_RAD, 1, -rRel[7], 2, jRollP, 5, -jRollP)
						if (!planeOnlyThigh) {
							addGn3(h, b, rRel[3], wp, SIGMA_PLANE_SH_RAD, CAUCHY_PLANE_RAD, 4, -rRel[5], 2, -jRollP, 5, jRollP)
						}
					}
				}

				if (wsk > 0.0) {
					val gt0 = -rThM[3]
					val gt1 = -rThM[4]
					val gt2 = -rThM[5]
					addGn2(h, b, gt0, wsk, SIGMA_GRAV_ROLL_TH_RAD, C_GRAV_RAD, 1, -gt2, 2, gt1)
					addGn2(h, b, gt2, wsk, SIGMA_GRAV_PITCH_TH_RAD, C_GRAV_RAD, 0, -gt1, 1, gt0)

					val gs0 = -rShM[3]
					val gs1 = -rShM[4]
					val gs2 = -rShM[5]
					addGn2(h, b, gs0, wsk, SIGMA_GRAV_ROLL_SH_RAD, C_GRAV_RAD, 4, -gs2, 5, gs1)
					addGn2(h, b, gs2, wsk, SIGMA_GRAV_PITCH_SH_RAD, C_GRAV_RAD, 3, -gs1, 4, gs0)
				}
			}

			if (!solveSubSystem(h, b, activeIdx, step)) break
			peak = 0.0
			for (i in 0 until 6) {
				val v = abs(step[i])
				if (v > peak) peak = v
			}
			val scale = min(1.0, MAX_STEP_RAD / max(peak, 1e-15))
			IkMath.so3Exp(step[0] * scale, step[1] * scale, step[2] * scale, dR, 0)
			IkMath.mat3Mul(mTh, 0, dR, 0, mNext, 0)
			System.arraycopy(mNext, 0, mTh, 0, 9)
			IkMath.so3Exp(step[3] * scale, step[4] * scale, step[5] * scale, dR, 0)
			IkMath.mat3Mul(mSh, 0, dR, 0, mNext, 0)
			System.arraycopy(mNext, 0, mSh, 0, 9)
			if (peak < CONV_TOL_RAD) break
		}

		return GnOutcome(mTh, mSh, iters, peak * RAD_TO_DEG)
	}

	private fun addGn1(
		h: DoubleArray,
		b: DoubleArray,
		err: Double,
		w: Double,
		sigma: Double,
		robust: Double,
		i0: Int,
		v0: Double,
	) {
		val r = err / robust
		val prec = (w / (sigma * sigma)) / (1.0 + r * r)
		val z0 = prec * v0
		b[i0] -= z0 * err
		h[i0 * 6 + i0] += z0 * v0
	}

	private fun addGn2(
		h: DoubleArray,
		b: DoubleArray,
		err: Double,
		w: Double,
		sigma: Double,
		robust: Double,
		i0: Int,
		v0: Double,
		i1: Int,
		v1: Double,
	) {
		val r = err / robust
		val prec = (w / (sigma * sigma)) / (1.0 + r * r)
		val z0 = prec * v0
		val z1 = prec * v1
		b[i0] -= z0 * err
		b[i1] -= z1 * err
		h[i0 * 6 + i0] += z0 * v0
		h[i0 * 6 + i1] += z0 * v1
		h[i1 * 6 + i0] += z1 * v0
		h[i1 * 6 + i1] += z1 * v1
	}

	private fun addGn3(
		h: DoubleArray,
		b: DoubleArray,
		err: Double,
		w: Double,
		sigma: Double,
		robust: Double,
		i0: Int,
		v0: Double,
		i1: Int,
		v1: Double,
		i2: Int,
		v2: Double,
	) {
		val r = err / robust
		val prec = (w / (sigma * sigma)) / (1.0 + r * r)
		val z0 = prec * v0
		val z1 = prec * v1
		val z2 = prec * v2
		b[i0] -= z0 * err
		b[i1] -= z1 * err
		b[i2] -= z2 * err
		h[i0 * 6 + i0] += z0 * v0
		h[i0 * 6 + i1] += z0 * v1
		h[i0 * 6 + i2] += z0 * v2
		h[i1 * 6 + i0] += z1 * v0
		h[i1 * 6 + i1] += z1 * v1
		h[i1 * 6 + i2] += z1 * v2
		h[i2 * 6 + i0] += z2 * v0
		h[i2 * 6 + i1] += z2 * v1
		h[i2 * 6 + i2] += z2 * v2
	}

	private fun solveSubSystem(h6: DoubleArray, b6: DoubleArray, activeIdx: IntArray, outStep6: DoubleArray): Boolean {
		val m = activeIdx.size
		val a = DoubleArray(m * m)
		val rhs = DoubleArray(m)
		for (r in 0 until m) {
			val rr = activeIdx[r]
			val br = b6[rr]
			if (!br.isFinite()) return false
			rhs[r] = br
			for (c in 0 until m) {
				val v = h6[rr * 6 + activeIdx[c]]
				if (!v.isFinite()) return false
				a[r * m + c] = v
			}
		}
		for (p in 0 until m) {
			var pivRow = p
			var maxAbs = abs(a[p * m + p])
			for (r in p + 1 until m) {
				val v = abs(a[r * m + p])
				if (v > maxAbs) {
					maxAbs = v
					pivRow = r
				}
			}
			if (!maxAbs.isFinite() || maxAbs < 1e-18) return false
			if (pivRow != p) {
				for (c in p until m) {
					val t = a[p * m + c]
					a[p * m + c] = a[pivRow * m + c]
					a[pivRow * m + c] = t
				}
				val tr = rhs[p]
				rhs[p] = rhs[pivRow]
				rhs[pivRow] = tr
			}
			val diag = a[p * m + p]
			for (r in p + 1 until m) {
				val f = a[r * m + p] / diag
				a[r * m + p] = 0.0
				for (c in p + 1 until m) {
					a[r * m + c] -= f * a[p * m + c]
				}
				rhs[r] -= f * rhs[p]
			}
		}
		outStep6.fill(0.0)
		for (r in m - 1 downTo 0) {
			var sum = rhs[r]
			for (c in r + 1 until m) sum -= a[r * m + c] * outStep6[activeIdx[c]]
			val x = sum / a[r * m + r]
			if (!x.isFinite()) return false
			outStep6[activeIdx[r]] = x
		}
		return true
	}

	private fun buildPrior(sig: DoubleArray, obsDyn: Double): DoubleArray {
		val r = 0.25 / obsDyn
		val mult = 1.0 + r * r
		val out = DoubleArray(6)
		for (i in 0 until 6) {
			val s = sig[i]
			out[i] = mult / (s * s)
		}
		return out
	}

	// -------------------------------------------------------------------------
	// Bilateral calm upright standing gate & streaming kinematics helpers
	// -------------------------------------------------------------------------

	private fun computeBilateralStandGate(
		precond: CalibV34PrecondResult,
		rRightEff: Array<DoubleArray?>,
		phiRad: DoubleArray,
		drift50: Array<DoubleArray?>,
		grid: Grid50,
		valid50: Array<BooleanArray?>,
		fin50: Array<BooleanArray?>,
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
			computeWorldAngVelStreaming(precond, slot, rRightEff[slot]!!, phiRad[slot], drift50[slot]!!, grid, fin50[slot]!!, wx, wy, wz)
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
		val fHip = fin50[CalibV34Contracts.IMU_HIP]!!
		val fCh = fin50[CalibV34Contracts.IMU_CHEST]!!
		val fLTh = fin50[CalibV34Contracts.IMU_L_TH]!!
		val fRTh = fin50[CalibV34Contracts.IMU_R_TH]!!
		val fLSh = fin50[CalibV34Contracts.IMU_L_SH]!!
		val fRSh = fin50[CalibV34Contracts.IMU_R_SH]!!

		val rTmp = DoubleArray(9)
		val rLTh = DoubleArray(9)
		val rRTh = DoubleArray(9)
		val rLSh = DoubleArray(9)
		val rRSh = DoubleArray(9)
		var standSBi = 0.0
		for (k in 0 until n50) {
			val dt = grid.dt50[k]
			if (!(vHip[k] && vCh[k] && vLTh[k] && vRTh[k] && vLSh[k] && vRSh[k] && dt.isFinite())) {
				outGate[k] = 0.0
				continue
			}
			val gi = grid.idx50[k]
			evalWorldMat3(sLTh, gi, effLTh, phiRad[CalibV34Contracts.IMU_L_TH] - dLTh[k], rTmp, rLTh)
			evalWorldMat3(sRTh, gi, effRTh, phiRad[CalibV34Contracts.IMU_R_TH] - dRTh[k], rTmp, rRTh)
			evalWorldMat3(sLSh, gi, effLSh, phiRad[CalibV34Contracts.IMU_L_SH] - dLSh[k], rTmp, rLSh)
			evalWorldMat3(sRSh, gi, effRSh, phiRad[CalibV34Contracts.IMU_R_SH] - dRSh[k], rTmp, rRSh)

			val ryMin = min(
				min(if (fHip[k]) ryHip[k] else 0.0, if (fCh[k]) ryCh[k] else 0.0),
				min(
					min(if (fLTh[k]) rLTh[4] else 0.0, if (fRTh[k]) rRTh[4] else 0.0),
					min(if (fLSh[k]) rLSh[4] else 0.0, if (fRSh[k]) rRSh[4] else 0.0),
				),
			)
			val qBiUp = smoothstep((ryMin - 0.955) / 0.030)
			val qBiW = 1.0 - smoothstep((spdMax[k] * RAD_TO_DEG - 10.0) / 8.0)
			val cL = if (fLTh[k] && fLSh[k]) {
				(rLTh[1] * rLSh[1] + rLTh[4] * rLSh[4] + rLTh[7] * rLSh[7]).coerceIn(-1.0, 1.0)
			} else {
				1.0
			}
			val cR = if (fRTh[k] && fRSh[k]) {
				(rRTh[1] * rRSh[1] + rRTh[4] * rRSh[4] + rRTh[7] * rRSh[7]).coerceIn(-1.0, 1.0)
			} else {
				1.0
			}
			val phiLDeg = acos(cL) * RAD_TO_DEG
			val phiRDeg = acos(cR) * RAD_TO_DEG
			val qBiPhi = (1.0 - smoothstep((phiLDeg - 10.0) / 3.0)) * (1.0 - smoothstep((phiRDeg - 10.0) / 3.0))
			val g = qBiUp * qBiW * qBiPhi
			outGate[k] = g
			standSBi += g * dt.coerceIn(0.0, 0.10)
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

		if (fin50[0]) evalWorldMat3(sensor, grid.idx50[0], rRightEff, phiS - drift50[0], rTmp, rPrev) else IkMath.setIdentityMat3(rPrev, 0)
		var prevStepOk = false
		var prevWx = 0.0
		var prevWy = 0.0
		var prevWz = 0.0

		for (k in 0 until n50 - 1) {
			if (fin50[k + 1]) evalWorldMat3(sensor, grid.idx50[k + 1], rRightEff, phiS - drift50[k + 1], rTmp, rCur) else IkMath.setIdentityMat3(rCur, 0)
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
			writeAngVelSample(k, n50, prevStepOk, curStepOk, prevWx, prevWy, prevWz, curWx, curWy, curWz, outWx, outWy, outWz)
			System.arraycopy(rCur, 0, rPrev, 0, 9)
			prevStepOk = curStepOk
			prevWx = curWx
			prevWy = curWy
			prevWz = curWz
		}
	}

	private fun computeUntwistedAngVelStreaming(
		sSh: CalibV34PrecondSensor,
		effSh: DoubleArray,
		phiSh: Double,
		driftSh: DoubleArray,
		m1Sh: DoubleArray,
		twistY: DoubleArray,
		grid: Grid50,
		finUntw: BooleanArray,
		outWx: DoubleArray,
		outWy: DoubleArray,
		outWz: DoubleArray,
	) {
		val n50 = grid.n50
		outWx.fill(0.0)
		outWy.fill(0.0)
		outWz.fill(0.0)
		if (n50 < 3) return
		val rPrev = DoubleArray(9)
		val rCur = DoubleArray(9)
		val rTmp = DoubleArray(9)
		val rTmpB = DoubleArray(9)
		val rTmpC = DoubleArray(9)
		val dR = DoubleArray(9)
		val log3 = DoubleArray(3)

		if (finUntw[0]) {
			evalUntwistedAnkleMat3(sSh, grid.idx50[0], effSh, phiSh - driftSh[0], m1Sh, twistY[0], rTmp, rTmpB, rTmpC, rPrev)
		} else {
			IkMath.setIdentityMat3(rPrev, 0)
		}
		var prevStepOk = false
		var prevWx = 0.0
		var prevWy = 0.0
		var prevWz = 0.0

		for (k in 0 until n50 - 1) {
			if (finUntw[k + 1]) {
				evalUntwistedAnkleMat3(sSh, grid.idx50[k + 1], effSh, phiSh - driftSh[k + 1], m1Sh, twistY[k + 1], rTmp, rTmpB, rTmpC, rCur)
			} else {
				IkMath.setIdentityMat3(rCur, 0)
			}
			val dt = grid.t50[k + 1] - grid.t50[k]
			val curStepOk = dt.isFinite() && dt > 1e-4 && dt < 0.15 && finUntw[k] && finUntw[k + 1]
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
			writeAngVelSample(k, n50, prevStepOk, curStepOk, prevWx, prevWy, prevWz, curWx, curWy, curWz, outWx, outWy, outWz)
			System.arraycopy(rCur, 0, rPrev, 0, 9)
			prevStepOk = curStepOk
			prevWx = curWx
			prevWy = curWy
			prevWz = curWz
		}
	}

	private fun writeAngVelSample(
		k: Int,
		n50: Int,
		prevStepOk: Boolean,
		curStepOk: Boolean,
		prevWx: Double,
		prevWy: Double,
		prevWz: Double,
		curWx: Double,
		curWy: Double,
		curWz: Double,
		outWx: DoubleArray,
		outWy: DoubleArray,
		outWz: DoubleArray,
	) {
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
			if (d.isFinite()) {
				val ad = abs(d)
				if (ad > maxAbsDrift) maxAbsDrift = ad
			}
			val angRaw = phiS - d
			val ang = if (angRaw.isFinite()) angRaw else 0.0
			val c = cos(ang)
			val s = sin(ang)
			val finW = wRtX[k].isFinite() && wRtY[k].isFinite() && wRtZ[k].isFinite()
			val vx = if (finW) wRtX[k] else 0.0
			val vy = if (finW) wRtY[k] else 0.0
			val vz = if (finW) wRtZ[k] else 0.0
			outWx[k] = c * vx + s * vz
			outWy[k] = vy
			outWz[k] = -s * vx + c * vz
		}
		if (maxAbsDrift > 1e-12 && n50 >= 3) {
			for (k in 1 until n50 - 1) {
				val dtC = t50[k + 1] - t50[k - 1]
				val d0 = drift50[k - 1]
				val d1 = drift50[k + 1]
				if (dtC > 1e-4 && dtC < 0.30 && d0.isFinite() && d1.isFinite()) {
					outWy[k] -= (d1 - d0) / dtC
				}
			}
		}
	}

	private fun build50HzGrid(nGrid: Int, dtS: Double, nonSeatedFull: FloatArray): Grid50 {
		val fsHz = 1.0 / max(dtS, 1e-6)
		val stride = max(1, (fsHz / 50.0).roundToInt())
		val hasExtra = (nGrid - 1) % stride != 0
		val n50 = (nGrid - 1) / stride + 1 + (if (hasExtra) 1 else 0)
		val idx50 = IntArray(n50)
		val t50 = DoubleArray(n50)
		val ns50 = DoubleArray(n50)
		var p = 0
		var i = 0
		while (i < nGrid) {
			idx50[p++] = i
			i += stride
		}
		if (idx50[n50 - 1] != nGrid - 1) idx50[n50 - 1] = nGrid - 1
		for (k in 0 until n50) {
			val gi = idx50[k]
			t50[k] = gi * dtS
			val ns = if (gi < nonSeatedFull.size) nonSeatedFull[gi].toDouble() else Double.NaN
			ns50[k] = if (ns.isFinite()) ns.coerceIn(0.0, 1.0) else Double.NaN
		}

		val dtClip = dtS.coerceIn(0.0, 0.25)
		val dt50 = DoubleArray(n50)
		for (k in 0 until n50 - 1) {
			dt50[k] = (idx50[k + 1] - idx50[k]) * dtClip
		}
		dt50[n50 - 1] = dtClip
		return Grid50(idx50, t50, dt50, ns50)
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
		val nonSeated = grid.nonSeated50
		for (k in 0 until grid.n50) {
			val ns = nonSeated[k]
			out[k] = ns.isFinite() &&
				ns > NON_SEATED_MIN &&
				isFrameCleanFast(sensor, obsFlags, segSlot, segLeg, segKnee, grid.idx50[k])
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
		// v4.1: knee derivative depends on the two leg sensors only
		val sThIdx = CalibV34Contracts.imuToSensor(th)
		val sShIdx = CalibV34Contracts.imuToSensor(sh)
		val sTh = precond.sensors[sThIdx] ?: return out
		val sSh = precond.sensors[sShIdx] ?: return out
		val obsTh = balance.bandMasks[CalibV34Contracts.BAND_GEOM][sThIdx] ?: sTh.flags
		val obsSh = balance.bandMasks[CalibV34Contracts.BAND_GEOM][sShIdx] ?: sSh.flags
		val segTh = segmentMask.get(CalibV34Contracts.IMU_NAMES[th])
		val segSh = segmentMask.get(CalibV34Contracts.IMU_NAMES[sh])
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
				if (!isFrameCleanFast(sTh, obsTh, segTh, segLeg, segKnee, gi) ||
					!isFrameCleanFast(sSh, obsSh, segSh, segLeg, segKnee, gi)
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

	private fun combineFinAng(finRt: BooleanArray, phi: Double, drift50: DoubleArray): BooleanArray {
		val out = BooleanArray(finRt.size)
		for (k in finRt.indices) out[k] = finRt[k] && (phi - drift50[k]).isFinite()
		return out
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

	private fun isMat3Finite(m: DoubleArray): Boolean {
		for (v in m) {
			if (!v.isFinite()) return false
		}
		return true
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
		fin50: BooleanArray,
	): DoubleArray {
		val out = DoubleArray(grid.n50)
		val s = precond.sensors[CalibV34Contracts.imuToSensor(imuSlot)] ?: return out
		val g = DoubleArray(3)
		val c0 = rRightEff[1]
		val c1 = rRightEff[4]
		val c2 = rRightEff[7]
		for (k in 0 until grid.n50) {
			if (!fin50[k]) {
				out[k] = 1.0
				continue
			}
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
		if (!n2.isFinite() || n2 <= 1e-24 || !angY.isFinite()) {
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

	private fun evalUntwistedAnkleMat3(
		sSh: CalibV34PrecondSensor,
		gi: Int,
		effSh: DoubleArray,
		angSh: Double,
		m1Sh: DoubleArray,
		twistY: Double,
		rTmpA: DoubleArray,
		rTmpB: DoubleArray,
		rTmpC: DoubleArray,
		out9: DoubleArray,
	) {
		evalWorldMat3(sSh, gi, effSh, angSh, rTmpA, rTmpB)
		val c = cos(-twistY)
		val s = sin(-twistY)
		// rTmpA = m1Sh @ Ry(-twistY)
		for (row in 0 until 3) {
			val m0 = m1Sh[row * 3]
			val m2 = m1Sh[row * 3 + 2]
			rTmpA[row * 3] = m0 * c - m2 * s
			rTmpA[row * 3 + 1] = m1Sh[row * 3 + 1]
			rTmpA[row * 3 + 2] = m0 * s + m2 * c
		}
		// rTmpC = (m1Sh @ Ry(-twistY)) @ m1Sh^T
		IkMath.mat3MulTransB(rTmpA, 0, m1Sh, 0, rTmpC, 0)
		// out9 = W_sh @ rTmpC
		IkMath.mat3Mul(rTmpB, 0, rTmpC, 0, out9, 0)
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

	private fun meanLeftYawDeg(vx: Double, vz: Double): Double? {
		if (hypot(vx, vz) < 1e-9) return null
		// +X is nominal hinge; Ry(+theta)@[1,0,0] = [cos, 0, -sin] -> left-positive yaw = atan2(-vz, vx)
		return atan2(-vz, vx) * RAD_TO_DEG
	}

	private fun wrapDeg(a: Double): Double = (((a + 180.0) % 360.0) + 360.0) % 360.0 - 180.0

	private fun round3(v: Double): Double = round(v * 1000.0) / 1000.0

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

package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SolveConfig
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.StandAnchorResult
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.TridiagVarPro
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

internal fun UnifiedCalibrationSolver.computeArmBentElbowOk(ctx: MapSolveContext, xOpt: DoubleArray): Boolean {
	val layout = ctx.layout
	val iChF = ctx.slotPos[SLOT_CHEST]
	if (ctx.activeArms.isEmpty() || ctx.rLayout.r4Len <= 0 || iChF < 0) return false
	computeSlotRRight(ctx, xOpt)
	val bF = if (ctx.solveBones) xOpt else ctx.bonesFixedVec!!
	val lHeadF = bF[0]
	val lNeckF = bF[1]
	val wShF = bF[9]
	val dShF = bF[10]
	val lUaF = bF[11]
	val phiChF = xOpt[layout.phiStart + iChF]
	val iHpF = ctx.slotPos[SLOT_HIP]
	val iWaF = ctx.slotPos[SLOT_WAIST]
	val w6tF = xOpt[layout.idxW6t]
	val kStaF = if (layout.idxArmKsta >= 0) xOpt[layout.idxArmKsta] else 1.0
	val phiHpF = if (iHpF >= 0) xOpt[layout.phiStart + iHpF] else 0.0
	val phiWaF = if (iWaF >= 0) xOpt[layout.phiStart + iWaF] else 0.0
	var totalArmBalls = 0
	var nActiveArms = 0
	var bentCount = 0
	var g00 = 0.0
	var g01 = 0.0
	var g11 = 0.0
	var anyArmExcited = false

	for (aIdx in ctx.activeArms.indices) {
		val ad = ctx.activeArms[aIdx]
		val ma = ad.m
		val iUa = ctx.slotPos[ad.slot]
		if (iUa < 0 || ma <= 0) continue
		nActiveArms++
		val phiUa = xOpt[layout.phiStart + iUa]
		evalDriftForSlot(ctx, iChF, ctx.bArms[aIdx], ma, xOpt, ctx.dpsiArmCh)
		evalDriftForSlot(ctx, iUa, ctx.bArms[aIdx], ma, xOpt, ctx.dpsiArmUa)
		val useCs = ad.hasRtHip && ad.rtHip != null && iHpF >= 0
		val useWaCs = useCs && layout.hasWaist && ad.hasRtWa && ad.rtWa != null && iWaF >= 0
		if (useCs) {
			evalDriftForSlot(ctx, iHpF, ctx.bArms[aIdx], ma, xOpt, ctx.dpsiArmHp)
			if (useWaCs) {
				evalDriftForSlot(ctx, iWaF, ctx.bArms[aIdx], ma, xOpt, ctx.dpsiArmWa)
			}
		}
		val halfWSh = 0.5 * ad.sign * wShF
		var mux = 0.0
		var muy = 0.0
		var muz = 0.0
		var mpx = 0.0
		var mpy = 0.0
		var mpz = 0.0
		val rUaYArr = DoubleArray(ma * 3)
		for (m in 0 until ma) {
			IkMath.mat3Mul(ad.rtCh, m * 9, ctx.rRight, iChF * 9, ctx.mTmp1, 0)
			IkMath.rotYMat3(phiChF - ctx.dpsiArmCh[m], ctx.ryTmp, 0)
			IkMath.mat3Mul(ctx.ryTmp, 0, ctx.mTmp1, 0, ctx.mTmp2, 0)
			evalCurvedSpineArmShoulderInto(
				ctx = ctx,
				ad = ad,
				m = m,
				useCs = useCs,
				useWaCs = useWaCs,
				iHp = iHpF,
				iWa = iWaF,
				phiHp = phiHpF,
				phiWa = phiWaF,
				w6t = w6tF,
				lHead = lHeadF,
				lNeck = lNeckF,
				halfWSh = halfWSh,
				dSh = dShF,
				rChIn = ctx.mTmp2,
				outPSh3 = ctx.armPShOut,
				outUcy3 = ctx.armUcyOut,
			)

			IkMath.mat3Mul(ad.rtUa, m * 9, ctx.rRight, iUa * 9, ctx.mTmp1, 0)
			IkMath.rotYMat3(phiUa - ctx.dpsiArmUa[m], ctx.ryTmp, 0)
			IkMath.mat3Mul(ctx.ryTmp, 0, ctx.mTmp1, 0, ctx.rUaArmTmp, 0)
			applyArmKstaLagInto(ctx.rUaArmTmp, ctx.armUcyOut, kStaF, ctx.armUaOut)
			val ux = ctx.armUaOut[0]
			val uy = ctx.armUaOut[1]
			val uz = ctx.armUaOut[2]
			rUaYArr[m * 3 + 0] = ux
			rUaYArr[m * 3 + 1] = uy
			rUaYArr[m * 3 + 2] = uz
			mux += ux
			muy += uy
			muz += uz
			val hx = ad.pHand[m * 3 + 0]
			val hy = ad.pHand[m * 3 + 1]
			val hz = ad.pHand[m * 3 + 2]
			mpx += hx
			mpy += hy
			mpz += hz

			val vfx = hx - (ctx.armPShOut[0] - lUaF * ux)
			val vfy = hy - (ctx.armPShOut[1] - lUaF * uy)
			val vfz = hz - (ctx.armPShOut[2] - lUaF * uz)
			val faD = sqrt(vfx * vfx + vfy * vfy + vfz * vfz).coerceAtLeast(1e-6)
			val dotUa = (vfx * ux + vfy * uy + vfz * uz) / faD
			val flexDeg = acos((-dotUa).coerceIn(-1.0, 1.0)) * IkDefaults.RAD_TO_DEG
			if (flexDeg in 65.0..135.0) bentCount++
			val j0 = dotUa * 100.0
			val j1 = -100.0
			g00 += j0 * j0
			g01 += j0 * j1
			g11 += j1 * j1
			totalArmBalls++
		}
		if (ma >= 8) {
			val invMa = 1.0 / ma.toDouble()
			mux *= invMa
			muy *= invMa
			muz *= invMa
			mpx *= invMa
			mpy *= invMa
			mpz *= invMa
			val muN = sqrt(mux * mux + muy * muy + muz * muz).coerceAtLeast(1e-6)
			val nx = mux / muN
			val ny = muy / muN
			val nz = muz / muN
			val angs = DoubleArray(ma)
			var pVar = 0.0
			for (m in 0 until ma) {
				val ux = rUaYArr[m * 3 + 0]
				val uy = rUaYArr[m * 3 + 1]
				val uz = rUaYArr[m * 3 + 2]
				angs[m] = acos((ux * nx + uy * ny + uz * nz).coerceIn(-1.0, 1.0)) * IkDefaults.RAD_TO_DEG
				val dx = ad.pHand[m * 3 + 0] - mpx
				val dy = ad.pHand[m * 3 + 1] - mpy
				val dz = ad.pHand[m * 3 + 2] - mpz
				pVar += dx * dx + dy * dy + dz * dz
			}
			angs.sort()
			val ang95 = angs[((ma - 1) * 95) / 100]
			val posStdM = sqrt(pVar * invMa)
			if (ang95 >= 20.0 && posStdM >= 0.05) anyArmExcited = true
		}
	}
	if (totalArmBalls < 12 || !anyArmExcited) return false
	val invT = 1.0 / totalArmBalls.toDouble()
	val m00 = g00 * invT
	val m01 = g01 * invT
	val m11 = g11 * invT
	val tr = m00 + m11
	val df = m00 - m11
	val disc = sqrt(max(0.0, df * df + 4.0 * m01 * m01))
	val sv0 = sqrt(max(0.0, 0.5 * (tr + disc)))
	val sv1 = sqrt(max(0.0, 0.5 * (tr - disc)))
	val cond = if (sv1 > 1e-6) sv0 / sv1 else 999.0
	val capBent = if (nActiveArms >= 2) 12 else 8
	val reqBent = min(capBent, max(8, ceil(0.10 * totalArmBalls).toInt()))
	return bentCount >= reqBent && sv1 >= 12.0 && cond <= 12.0
}

internal fun UnifiedCalibrationSolver.accSeriesDispAndAutocorr(
	r0: DoubleArray,
	offset: Int,
	nSteps: Int,
	nCh: Int,
	acc4: DoubleArray, // [denom, num1, num2, activeCount]
) {
	if (nSteps <= 0 || nCh <= 0) return
	for (t in 0 until nSteps) {
		val base = offset + t * nCh
		for (ch in 0 until nCh) {
			val v = r0[base + ch]
			if (abs(v) > 1e-9) acc4[3] += 1.0
			acc4[0] += v * v
			if (t >= 1) acc4[1] += v * r0[base - nCh + ch]
			if (t >= 2) acc4[2] += v * r0[base - 2 * nCh + ch]
		}
	}
}

internal fun UnifiedCalibrationSolver.computeEpisodeDofScale(
	ep: IntArray,
	nEp: Int,
	weights: DoubleArray,
	mL: Int,
): Double {
	if (mL <= 1 || nEp < 2) return 1.0 // stationary single-episode capture: zero penalty
	val epW = DoubleArray(nEp)
	var sumW = 0.0
	for (m in 0 until mL) {
		val wm = weights[m]
		epW[ep[m]] += wm
		sumW += wm
	}
	if (sumW <= 1e-12) return 1.0
	var sumW2 = 0.0
	for (e in 0 until nEp) sumW2 += epW[e] * epW[e]
	val gEff = (sumW * sumW) / max(sumW2, 1e-18)
	if (gEff < 1.5) return 1.0 // dominant single bout with minor stray transition
	val dfEff = max(1.0, gEff - 1.0)
	val dofScale = gEff / dfEff // exact G / (G - 1)
	val tQuantSq = 1.0 + 1.5 / dfEff + 0.87 / (dfEff * dfEff) // exact 68.3% Student-t^2
	return (dofScale * tQuantSq).coerceIn(1.0, 8.0)
}

internal fun UnifiedCalibrationSolver.computeBlockDispersionAndAutocorr(
	ctx: MapSolveContext,
	includeR2EpisodeDof: Boolean = true,
): DoubleArray {
	val r0 = ctx.r0
	val rLayout = ctx.rLayout
	val dofRatio = ctx.nData.toDouble() / max(1, ctx.nData - ctx.pDim).toDouble()
	// [0]=R1, [1]=R2_L, [2]=R2_R, [3]=R6_Foot, [4]=R3_common, [5]=R4, [6]=R5
	val inflate = DoubleArray(7)
	inflate.fill(1.0)
	val acc = DoubleArray(4) // [denom, num1, num2, activeCount]

	// Block 0: R1 head-neck (mH x 3 interleaved)
	if (rLayout.r1Len > 0) {
		acc.fill(0.0)
		accSeriesDispAndAutocorr(r0, rLayout.r1Start, ctx.mH, 3, acc)
		inflate[0] = finalizeBlockInflate(acc, rLayout.r1Len, dofRatio)
	}

	// Blocks 1..4: R2_L, R2_R, R6_Foot, R3_common split dispersion
	if (rLayout.r236Len > 0) {
		val mL = ctx.mL
		val mDiff = max(0, mL - 1)
		val accR2L = DoubleArray(4)
		val accR2R = DoubleArray(4)
		val accR6 = DoubleArray(4)
		val accR3 = DoubleArray(4)
		var lenR2L = 0
		var lenR2R = 0
		var lenR6 = 0
		var lenR3 = 0
		var ptr = rLayout.r236Start
		for (sideI in 0 until 2) {
			val hasLeg = if (sideI == 0) ctx.hasLegL else ctx.hasLegR
			if (!hasLeg) continue
			val hasFoot = if (sideI == 0) ctx.hasFootL else ctx.hasFootR
			val accR2Side = if (sideI == 0) accR2L else accR2R
			accSeriesDispAndAutocorr(r0, ptr, mL, 2, accR2Side)
			ptr += mL * 2
			accSeriesDispAndAutocorr(r0, ptr, mDiff, 2, accR2Side)
			ptr += mDiff * 2
			if (sideI == 0) lenR2L += mL * 2 + mDiff * 2 else lenR2R += mL * 2 + mDiff * 2
			accSeriesDispAndAutocorr(r0, ptr, mL, 1, accR6) // R6y
			ptr += mL
			accSeriesDispAndAutocorr(r0, ptr, mL, 1, accR6) // R6z
			ptr += mL
			accSeriesDispAndAutocorr(r0, ptr, mL, 1, accR6) // R6tw
			ptr += mL
			lenR6 += mL * 3
			if (hasFoot) {
				for (c in 0 until 3) {
					accSeriesDispAndAutocorr(r0, ptr, mL, 1, accR6)
					ptr += mL
				}
				lenR6 += mL * 3
			}
		}
		if (ctx.hasLegL || ctx.hasLegR) {
			accSeriesDispAndAutocorr(r0, ptr, mL, 1, accR3) // R3_common
			ptr += mL
			lenR3 += mL
		}
		val wBuf = DoubleArray(mL)
		if (lenR2L > 0) {
			val baseL = finalizeBlockInflate(accR2L, lenR2L, dofRatio)
			for (m in 0 until mL) wBuf[m] = ctx.coresets.lowerW[m] * ctx.coresets.lowerSpL[m]
			val epScaleL = if (includeR2EpisodeDof) computeEpisodeDofScale(ctx.epR2L, ctx.nEpR2L, wBuf, mL) else 1.0
			inflate[1] = (baseL * epScaleL).coerceIn(1.0, 12.0)
		}
		if (lenR2R > 0) {
			val baseR = finalizeBlockInflate(accR2R, lenR2R, dofRatio)
			for (m in 0 until mL) wBuf[m] = ctx.coresets.lowerW[m] * ctx.coresets.lowerSpR[m]
			val epScaleR = if (includeR2EpisodeDof) computeEpisodeDofScale(ctx.epR2R, ctx.nEpR2R, wBuf, mL) else 1.0
			inflate[2] = (baseR * epScaleR).coerceIn(1.0, 12.0)
		}
		if (lenR6 > 0) {
			inflate[3] = finalizeBlockInflate(accR6, lenR6, dofRatio)
		}
		if (lenR3 > 0) {
			inflate[4] = finalizeBlockInflate(accR3, lenR3, dofRatio)
		}
	}

	// Block 5: R4 arms (per active arm: dist, orth, fwd each mA x 1)
	if (rLayout.r4Len > 0) {
		acc.fill(0.0)
		var ptr = rLayout.r4Start
		for (ad in ctx.activeArms) {
			val ma = ad.m
			for (c in 0 until 3) {
				accSeriesDispAndAutocorr(r0, ptr, ma, 1, acc)
				ptr += ma
			}
		}
		inflate[5] = finalizeBlockInflate(acc, rLayout.r4Len, dofRatio)
	}

	// Block 6: R5 zpSVF4 fallback summary (per-edge curvature & inflate computed below)
	if (rLayout.r5Len > 0) {
		acc.fill(0.0)
		val mS = ctx.mS
		var ptr = rLayout.r5Start
		for (e in ctx.layout.svfEdges.indices) {
			accSeriesDispAndAutocorr(r0, ptr, mS, 3, acc)
			ptr += mS * 3
		}
		if (ctx.hasHipWidthR5 && ptr < rLayout.r5Start + rLayout.r5Len) {
			val v = r0[ptr]
			if (abs(v) > 1e-9) acc[3] += 1.0
			acc[0] += v * v
		}
		inflate[6] = finalizeBlockInflate(acc, rLayout.r5Len, dofRatio)
	}
	return inflate
}

internal fun UnifiedCalibrationSolver.finalizeBlockInflate(acc4: DoubleArray, lenB: Int, dofRatio: Double): Double {
	if (lenB <= 0) return 1.0
	val denom = acc4[0]
	val nEffRows = max(1.0, acc4[3])
	val msB = denom / nEffRows
	val rho1 = acc4[1] / (denom + 1e-12)
	val rho2 = acc4[2] / (denom + 1e-12)
	val bartlett = (1.0 + 2.0 * ((2.0 / 3.0) * max(0.0, rho1) + (1.0 / 3.0) * max(0.0, rho2))).coerceIn(1.0, 4.0)
	return max(1.0, msB * dofRatio * bartlett).coerceIn(1.0, 12.0)
}

internal fun UnifiedCalibrationSolver.finalizeEdgeRaoDispersion(
	acc4: DoubleArray,
	lenB: Int,
	dofRatio: Double,
	sumWEff: Double = 0.0,
): Double {
	if (lenB <= 0 || acc4[3] < 6.0) return 1.0
	val denom = acc4[0]
	if (denom <= 1e-12) return 1.0
	val nEff = if (sumWEff >= 6.0) sumWEff else acc4[3]
	val msB = denom / nEff
	val rho1 = acc4[1] / (denom + 1e-12)
	val rho2 = acc4[2] / (denom + 1e-12)
	val r1Pos = if (rho1 > 0.0) rho1 else 0.0
	val r2Pos = if (rho2 > 0.0) rho2 else 0.0
	val bartlett = (1.0 + 2.0 * ((2.0 / 3.0) * r1Pos + (1.0 / 3.0) * r2Pos)).coerceIn(1.0, 4.0)
	// Physical soft-tissue + IMU SVF4 floor: sigma_min = 0.70 * sqrt(0.50) ~= 0.495 m/s^2
	return (msB * dofRatio * bartlett).coerceIn(0.50, 12.0)
}

// Exact nonlinear curvature ratio kappa_e = max(0, crossE_e) / selfE_e and per-edge Newey-West
// dispersion inflation for R5 (zpSVF4) edges. In 0.5*||R_y(phi_p)*a_p - R_y(phi_c)*a_c||^2,
// Gauss-Newton J^T J uses self-energy ||a_c||^2 (inflating curvature from uncorrelated noise!),
// whereas exact 2nd derivative curvature is the cross-energy a_p . a_c.
internal fun UnifiedCalibrationSolver.computeSvfEdgeCurvatureAndInflate(
	ctx: MapSolveContext,
	xEval: DoubleArray,
	wIrlsEval: DoubleArray,
	outKappa: DoubleArray,
	outInflate: DoubleArray,
) {
	val layout = ctx.layout
	val rLayout = ctx.rLayout
	val coresets = ctx.coresets
	val mS = ctx.mS
	val nEdges = layout.svfEdges.size
	if (nEdges == 0 || mS <= 0 || rLayout.r5Len <= 0) return

	computeSlotRRight(ctx, xEval)
	for (i in 0 until ctx.k) {
		evalDriftForSlot(ctx, i, ctx.bS, mS, xEval, ctx.dpsiSBuf)
		val phi = xEval[layout.phiStart + i]
		val cc = ctx.rySvfCos[i]
		val ss = ctx.rySvfSin[i]
		for (m in 0 until mS) {
			val ang = phi - ctx.dpsiSBuf[m]
			cc[m] = cos(ang)
			ss[m] = sin(ang)
		}
	}
	val b = if (ctx.solveBones) xEval else ctx.bonesFixedVec!!
	val lHead = b[0]
	val lNeck = b[1]
	for (m in 0 until mS) {
		IkMath.mat3MulVec(coresets.kHmdSvf, m * 9, 0.0, -lNeck, lHead, ctx.v3Tmp, 0)
		ctx.aHmdNeckS[m * 3 + 0] = coresets.aHmdSvf[m * 3 + 0] + ctx.v3Tmp[0]
		ctx.aHmdNeckS[m * 3 + 1] = coresets.aHmdSvf[m * 3 + 1] + ctx.v3Tmp[1]
		ctx.aHmdNeckS[m * 3 + 2] = coresets.aHmdSvf[m * 3 + 2] + ctx.v3Tmp[2]
	}

	val dofRatio = ctx.nData.toDouble() / max(1, ctx.nData - ctx.pDim).toDouble()
	val acc = DoubleArray(4)
	var uPtr = layout.uEdgesStart
	var rPtr = rLayout.r5Start
	for (e in 0 until nEdges) {
		val (pK, cK) = layout.svfEdges[e]
		var upT0 = 0.0
		var upT1 = 0.0
		var upT2 = 0.0
		val ip = if (pK == SLOT_HMD) -1 else ctx.slotPos[pK]
		if (pK != SLOT_HMD) {
			IkMath.mat3MulVec(ctx.rRight, ip * 9, xEval[uPtr], xEval[uPtr + 1], xEval[uPtr + 2], ctx.v3Tmp, 0)
			upT0 = ctx.v3Tmp[0]
			upT1 = ctx.v3Tmp[1]
			upT2 = ctx.v3Tmp[2]
			uPtr += 3
		}
		val ic = ctx.slotPos[cK]
		IkMath.mat3MulVec(ctx.rRight, ic * 9, xEval[uPtr], xEval[uPtr + 1], xEval[uPtr + 2], ctx.v3Tmp, 0)
		val ucT0 = ctx.v3Tmp[0]
		val ucT1 = ctx.v3Tmp[1]
		val ucT2 = ctx.v3Tmp[2]
		uPtr += 3

		acc.fill(0.0)
		accSeriesDispAndAutocorr(ctx.r0, rPtr, mS, 3, acc)
		outInflate[e] = finalizeBlockInflate(acc, mS * 3, dofRatio)

		val aC = coresets.aSvf[cK]
		val ktC = coresets.ktSvf[cK]
		val aP = if (pK == SLOT_HMD) null else coresets.aSvf[pK]
		val ktP = if (pK == SLOT_HMD) null else coresets.ktSvf[pK]
		if (aC == null || ktC == null || (pK != SLOT_HMD && (aP == null || ktP == null))) {
			outKappa[e] = 0.0
			rPtr += mS * 3
			continue
		}
		val cCos = ctx.rySvfCos[ic]
		val cSin = ctx.rySvfSin[ic]
		val pCos = if (ip >= 0) ctx.rySvfCos[ip] else null
		val pSin = if (ip >= 0) ctx.rySvfSin[ip] else null

		var crossE = 0.0
		var selfP = 0.0
		var selfC = 0.0
		for (m in 0 until mS) {
			val ao = m * 3
			val ko = m * 9
			val w = ctx.swS[m]
			val wx = w * wIrlsEval[rPtr + m * 3 + 0]
			val wz = w * wIrlsEval[rPtr + m * 3 + 2]
			val wx2 = wx * wx
			val wz2 = wz * wz

			val cr0 = aC[ao + 0] + ktC[ko + 0] * ucT0 + ktC[ko + 1] * ucT1 + ktC[ko + 2] * ucT2
			val cr2 = aC[ao + 2] + ktC[ko + 6] * ucT0 + ktC[ko + 7] * ucT1 + ktC[ko + 8] * ucT2
			val cc = cCos[m]
			val cs = cSin[m]
			val ajc0 = cc * cr0 + cs * cr2
			val ajc2 = -cs * cr0 + cc * cr2

			val ajp0: Double
			val ajp2: Double
			if (pK == SLOT_HMD) {
				ajp0 = ctx.aHmdNeckS[ao + 0]
				ajp2 = ctx.aHmdNeckS[ao + 2]
			} else {
				val pr0 = aP!![ao + 0] + ktP!![ko + 0] * upT0 + ktP[ko + 1] * upT1 + ktP[ko + 2] * upT2
				val pr2 = aP[ao + 2] + ktP[ko + 6] * upT0 + ktP[ko + 7] * upT1 + ktP[ko + 8] * upT2
				val pc = pCos!![m]
				val ps = pSin!![m]
				ajp0 = pc * pr0 + ps * pr2
				ajp2 = -ps * pr0 + pc * pr2
			}
			crossE += wx2 * (ajp0 * ajc0) + wz2 * (ajp2 * ajc2)
			selfP += wx2 * (ajp0 * ajp0) + wz2 * (ajp2 * ajp2)
			selfC += wx2 * (ajc0 * ajc0) + wz2 * (ajc2 * ajc2)
		}
		val selfMean = 0.5 * (selfP + selfC)
		outKappa[e] = if (selfMean > 1e-9) (max(0.0, crossE) / selfMean).coerceIn(0.0, 1.0) else 0.0
		rPtr += mS * 3
	}
}

internal class Stage4Dispersion(
	val blockInflate: DoubleArray,
	val blockInflateLl: DoubleArray,
	val svfEdgeKappa: DoubleArray,
	val svfEdgeInflate: DoubleArray,
)

internal fun UnifiedCalibrationSolver.dotColRange(
	jColMajor: DoubleArray,
	offA: Int,
	offC: Int,
	st: Int,
	en: Int,
): Double {
	var s = 0.0
	for (i in st until en) s += jColMajor[offA + i] * jColMajor[offC + i]
	return s
}

internal fun UnifiedCalibrationSolver.accR236SubBlockDots(
	ctx: MapSolveContext,
	jColMajor: DoubleArray,
	offA: Int,
	offC: Int,
	blockInflate: DoubleArray,
	outSd2: DoubleArray,
) {
	val mL = ctx.mL
	val r2Len = mL * 2 + max(0, mL - 1) * 2
	var ptr = ctx.rLayout.r236Start
	var sd = 0.0
	var sdDisp = 0.0
	if (ctx.hasLegL) {
		val sR2L = dotColRange(jColMajor, offA, offC, ptr, ptr + r2Len)
		sd += sR2L
		sdDisp += blockInflate[1] * sR2L
		ptr += r2Len
		val r6LenL = mL * 3 + (if (ctx.hasFootL) mL * 3 else 0)
		val sR6L = dotColRange(jColMajor, offA, offC, ptr, ptr + r6LenL)
		sd += sR6L
		sdDisp += blockInflate[3] * sR6L
		ptr += r6LenL
	}
	if (ctx.hasLegR) {
		val sR2R = dotColRange(jColMajor, offA, offC, ptr, ptr + r2Len)
		sd += sR2R
		sdDisp += blockInflate[2] * sR2R
		ptr += r2Len
		val r6LenR = mL * 3 + (if (ctx.hasFootR) mL * 3 else 0)
		val sR6R = dotColRange(jColMajor, offA, offC, ptr, ptr + r6LenR)
		sd += sR6R
		sdDisp += blockInflate[3] * sR6R
		ptr += r6LenR
	}
	if (ctx.hasLegL || ctx.hasLegR) {
		val sR3 = dotColRange(jColMajor, offA, offC, ptr, ptr + mL)
		sd += sR3
		sdDisp += blockInflate[4] * sR3
	}
	outSd2[0] = sd
	outSd2[1] = sdDisp
}

internal fun UnifiedCalibrationSolver.accumulateDecoupledHessians(
	ctx: MapSolveContext,
	disp: Stage4Dispersion,
	hDataBB: DoubleArray,
	hDataDispBB: DoubleArray,
	hPriorBB: DoubleArray,
	hDataAA: DoubleArray,
	hDataDispAA: DoubleArray,
	hPriorAA: DoubleArray,
	hTotAB: DoubleArray,
	hPriorAB: DoubleArray,
) {
	val layout = ctx.layout
	val pB = layout.pB
	val pA = layout.pA
	val bodyIdx = layout.bodyIdx
	val armIdx = layout.armIdx
	val nData = ctx.nData
	val nTot = ctx.nTot
	val mS = ctx.mS
	val nSvfEdges = layout.svfEdges.size
	val blockStarts = ctx.blockStarts
	val blockLens = ctx.blockLens
	val jCol = ctx.jColMajor
	val blockInflate = disp.blockInflate
	val svfEdgeKappa = disp.svfEdgeKappa
	val svfEdgeInflate = disp.svfEdgeInflate
	val armBonePriorStart = if (ctx.solveBones) nData + 11 else nTot
	val armBonePriorEnd = if (ctx.solveBones) nData + 15 else nTot
	val dot2 = DoubleArray(2)

	// 1) Body-Body blocks (zero R4, zero arm R5, zero arm-bone priors)
	for (bi in 0 until pB) {
		val a = bodyIdx[bi]
		val maskA = layout.paramMask[a]
		val offA = a * nTot
		for (ci in bi until pB) {
			val c = bodyIdx[ci]
			val shared = maskA and layout.paramMask[c]
			if (shared == 0) continue
			val offC = c * nTot
			var sd = 0.0
			var sdDisp = 0.0
			if ((shared and BIT_R1) != 0 && blockLens[0] > 0) {
				val sb = dotColRange(jCol, offA, offC, blockStarts[0], blockStarts[0] + blockLens[0])
				sd += sb
				sdDisp += blockInflate[0] * sb
			}
			if ((shared and BIT_R236) != 0 && blockLens[1] > 0) {
				accR236SubBlockDots(ctx, jCol, offA, offC, blockInflate, dot2)
				sd += dot2[0]
				sdDisp += dot2[1]
			}
			if ((shared and BIT_R5) != 0 && blockLens[3] > 0) {
				val st = blockStarts[3]
				val en = st + blockLens[3]
				if (nSvfEdges > 0 && mS > 0) {
					for (e in 0 until nSvfEdges) {
						if (layout.svfEdgeIsArm[e]) continue
						val eSt = st + e * mS * 3
						val se = dotColRange(jCol, offA, offC, eSt, eSt + mS * 3)
						sd += svfEdgeKappa[e] * se
						sdDisp += svfEdgeInflate[e] * se
					}
				}
				if (ctx.hasHipWidthR5) {
					val hwIdx = st + nSvfEdges * mS * 3
					if (hwIdx < en) {
						val shw = jCol[offA + hwIdx] * jCol[offC + hwIdx]
						sd += shw
						sdDisp += shw
					}
				}
			}
			hDataBB[bi * pB + ci] = sd
			hDataBB[ci * pB + bi] = sd
			hDataDispBB[bi * pB + ci] = sdDisp
			hDataDispBB[ci * pB + bi] = sdDisp
			if ((shared and BIT_PRIOR) != 0) {
				var sp = dotColRange(jCol, offA, offC, nData, armBonePriorStart)
				if (armBonePriorEnd < nTot) sp += dotColRange(jCol, offA, offC, armBonePriorEnd, nTot)
				hPriorBB[bi * pB + ci] = sp
				hPriorBB[ci * pB + bi] = sp
			}
		}
	}

	// 2) Arm-Arm blocks (R4 + arm R5 + arm priors)
	for (ai in 0 until pA) {
		val a = armIdx[ai]
		val maskA = layout.paramMask[a]
		val offA = a * nTot
		for (ci in ai until pA) {
			val c = armIdx[ci]
			val shared = maskA and layout.paramMask[c]
			if (shared == 0) continue
			val offC = c * nTot
			var sd = 0.0
			var sdDisp = 0.0
			if ((shared and BIT_R4) != 0 && blockLens[2] > 0) {
				val sb = dotColRange(jCol, offA, offC, blockStarts[2], blockStarts[2] + blockLens[2])
				sd += sb
				sdDisp += blockInflate[5] * sb
			}
			if ((shared and BIT_R5) != 0 && blockLens[3] > 0 && nSvfEdges > 0 && mS > 0) {
				val st = blockStarts[3]
				for (e in 0 until nSvfEdges) {
					if (!layout.svfEdgeIsArm[e]) continue
					val eSt = st + e * mS * 3
					val se = dotColRange(jCol, offA, offC, eSt, eSt + mS * 3)
					sd += svfEdgeKappa[e] * se
					sdDisp += svfEdgeInflate[e] * se
				}
			}
			hDataAA[ai * pA + ci] = sd
			hDataAA[ci * pA + ai] = sd
			hDataDispAA[ai * pA + ci] = sdDisp
			hDataDispAA[ci * pA + ai] = sdDisp
			if ((shared and BIT_PRIOR) != 0) {
				val sp = dotColRange(jCol, offA, offC, nData, nTot)
				hPriorAA[ai * pA + ci] = sp
				hPriorAA[ci * pA + ai] = sp
			}
		}
	}

	// 3) Arm-Body cross-Hessian H_AB (pA x pB)
	for (ai in 0 until pA) {
		val a = armIdx[ai]
		val maskA = layout.paramMask[a]
		val offA = a * nTot
		for (bi in 0 until pB) {
			val c = bodyIdx[bi]
			val shared = maskA and layout.paramMask[c]
			if (shared == 0) continue
			val offC = c * nTot
			var sd = 0.0
			if ((shared and BIT_R4) != 0 && blockLens[2] > 0) {
				sd += dotColRange(jCol, offA, offC, blockStarts[2], blockStarts[2] + blockLens[2])
			}
			if ((shared and BIT_R5) != 0 && blockLens[3] > 0 && nSvfEdges > 0 && mS > 0) {
				val st = blockStarts[3]
				for (e in 0 until nSvfEdges) {
					if (!layout.svfEdgeIsArm[e]) continue
					val eSt = st + e * mS * 3
					sd += svfEdgeKappa[e] * dotColRange(jCol, offA, offC, eSt, eSt + mS * 3)
				}
			}
			val sp = if (ctx.solveBones && (shared and BIT_PRIOR) != 0) {
				dotColRange(jCol, offA, offC, armBonePriorStart, armBonePriorEnd)
			} else {
				0.0
			}
			hPriorAB[ai * pB + bi] = sp
			hTotAB[ai * pB + bi] = sd + sp
		}
	}
}

internal fun UnifiedCalibrationSolver.accumulateDecoupledClusterScores(
	ctx: MapSolveContext,
	gClusterB: Array<DoubleArray>,
	gClusterA: Array<DoubleArray>,
) {
	val layout = ctx.layout
	val rLayout = ctx.rLayout
	val pB = layout.pB
	val pA = layout.pA
	val bodyIdx = layout.bodyIdx
	val armIdx = layout.armIdx
	val nTot = ctx.nTot
	val mS = ctx.mS
	val nSvfEdges = layout.svfEdges.size
	val blockStarts = ctx.blockStarts
	val blockLens = ctx.blockLens
	val blockBits = ctx.blockBits
	val jCol = ctx.jColMajor
	val r0 = ctx.r0

	for (bi in 0 until pB) {
		val j = bodyIdx[bi]
		val maskJ = layout.paramMask[j]
		val colOff = j * nTot
		for (b in 0 until 2) {
			if ((maskJ and blockBits[b]) != 0) {
				val st = blockStarts[b]
				val en = st + blockLens[b]
				for (i in st until en) {
					val lid = rLayout.clusterLocalId[rLayout.clusterIds[i]]
					gClusterB[lid][bi] += jCol[colOff + i] * r0[i]
				}
			}
		}
		if ((maskJ and BIT_R5) != 0 && blockLens[3] > 0) {
			val st = blockStarts[3]
			val en = st + blockLens[3]
			if (nSvfEdges > 0 && mS > 0) {
				for (e in 0 until nSvfEdges) {
					if (layout.svfEdgeIsArm[e]) continue
					val eSt = st + e * mS * 3
					val eEn = eSt + mS * 3
					for (i in eSt until eEn) {
						val lid = rLayout.clusterLocalId[rLayout.clusterIds[i]]
						gClusterB[lid][bi] += jCol[colOff + i] * r0[i]
					}
				}
			}
			if (ctx.hasHipWidthR5) {
				val hwIdx = st + nSvfEdges * mS * 3
				if (hwIdx < en) {
					val lid = rLayout.clusterLocalId[rLayout.clusterIds[hwIdx]]
					gClusterB[lid][bi] += jCol[colOff + hwIdx] * r0[hwIdx]
				}
			}
		}
	}

	for (ai in 0 until pA) {
		val j = armIdx[ai]
		val maskJ = layout.paramMask[j]
		val colOff = j * nTot
		if ((maskJ and BIT_R4) != 0 && blockLens[2] > 0) {
			val st = blockStarts[2]
			val en = st + blockLens[2]
			for (i in st until en) {
				val lid = rLayout.clusterLocalId[rLayout.clusterIds[i]]
				gClusterA[lid][ai] += jCol[colOff + i] * r0[i]
			}
		}
		if ((maskJ and BIT_R5) != 0 && blockLens[3] > 0 && nSvfEdges > 0 && mS > 0) {
			val st = blockStarts[3]
			for (e in 0 until nSvfEdges) {
				if (!layout.svfEdgeIsArm[e]) continue
				val eSt = st + e * mS * 3
				val eEn = eSt + mS * 3
				for (i in eSt until eEn) {
					val lid = rLayout.clusterLocalId[rLayout.clusterIds[i]]
					gClusterA[lid][ai] += jCol[colOff + i] * r0[i]
				}
			}
		}
	}
}

internal fun UnifiedCalibrationSolver.buildClusterMeatScales(
	nClust: Int,
	dim: Int,
	nFamilies: Int,
	gCluster: Array<DoubleArray>,
	familyId: IntArray,
	activeIdxOut: IntArray,
): Pair<Int, DoubleArray> {
	val famActive = IntArray(nFamilies)
	var activeCnt = 0
	for (cid in 0 until nClust) {
		val gc = gCluster[cid]
		var norm2 = 0.0
		for (j in 0 until dim) norm2 += gc[j] * gc[j]
		if (norm2 > 1e-18) {
			activeIdxOut[activeCnt++] = cid
			famActive[familyId[cid]]++
		}
	}
	val scales = DoubleArray(nClust)
	scales.fill(1.0)
	for (ai in 0 until activeCnt) {
		val cid = activeIdxOut[ai]
		val gF = famActive[familyId[cid]]
		scales[cid] = if (gF > 1) gF.toDouble() / (gF - 1).toDouble() else 1.0
	}
	return activeCnt to scales
}

internal fun UnifiedCalibrationSolver.computeCentralDiffJacobianAndHessians(
	ctx: MapSolveContext,
	xEval: DoubleArray,
	wIrlsEval: DoubleArray,
): Stage4Dispersion {
	val layout = ctx.layout
	val pDim = ctx.pDim
	val nTot = ctx.nTot
	val blockStarts = ctx.blockStarts
	val blockLens = ctx.blockLens
	val blockBits = ctx.blockBits

	evalResiduals(ctx, xEval, dataWeights = wIrlsEval, chainMask = BIT_ALL, outRes = ctx.r0, stageMode = STAGE_ALL)
	val blockInflate = computeBlockDispersionAndAutocorr(ctx, includeR2EpisodeDof = true)
	val blockInflateLl = computeBlockDispersionAndAutocorr(ctx, includeR2EpisodeDof = false)
	val nSvfEdges = layout.svfEdges.size
	val svfEdgeKappa = DoubleArray(nSvfEdges)
	svfEdgeKappa.fill(1.0)
	val svfEdgeInflate = DoubleArray(nSvfEdges)
	svfEdgeInflate.fill(1.0)
	computeSvfEdgeCurvatureAndInflate(ctx, xEval, wIrlsEval, svfEdgeKappa, svfEdgeInflate)
	ctx.jColMajor.fill(0.0)
	for (j in 0 until pDim) {
		ctx.config.pacer?.maybeYield(0L)
		val eps = if ((ctx.solveBones && j < 14) || j == layout.idxFloor) 1e-5 else 1e-4
		val xj = xEval[j]
		val xp = min(ctx.ub[j], xj + eps)
		val xm = max(ctx.lb[j], xj - eps)
		val step = xp - xm
		if (step < 1e-9) continue
		val maskJ = layout.paramMask[j]
		xEval[j] = xp
		evalResiduals(ctx, xEval, dataWeights = wIrlsEval, chainMask = maskJ, outRes = ctx.rPert, stageMode = STAGE_ALL)
		xEval[j] = xm
		evalResiduals(ctx, xEval, dataWeights = wIrlsEval, chainMask = maskJ, outRes = ctx.rTrial, stageMode = STAGE_ALL)
		xEval[j] = xj
		val invStep = 1.0 / step
		val colOff = j * nTot
		for (b in 0 until 5) {
			if ((maskJ and blockBits[b]) != 0) {
				val st = blockStarts[b]
				val en = st + blockLens[b]
				for (i in st until en) {
					ctx.jColMajor[colOff + i] = (ctx.rPert[i] - ctx.rTrial[i]) * invStep
				}
			}
		}
	}
	return Stage4Dispersion(blockInflate, blockInflateLl, svfEdgeKappa, svfEdgeInflate)
}

internal fun UnifiedCalibrationSolver.computeLaplacePrecision(
	ctx: MapSolveContext,
	xEval: DoubleArray,
	wIrlsEval: DoubleArray,
	factorEyeCond: Boolean,
): LaplaceState {
	val disp = computeCentralDiffJacobianAndHessians(ctx, xEval, wIrlsEval)
	val layout = ctx.layout
	val rLayout = ctx.rLayout
	val pDim = ctx.pDim
	val pB = layout.pB
	val pA = layout.pA

	val hDataBB = DoubleArray(pB * pB)
	val hDataDispBB = DoubleArray(pB * pB)
	val hPriorBB = DoubleArray(pB * pB)
	val hDataAA = DoubleArray(pA * pA)
	val hDataDispAA = DoubleArray(pA * pA)
	val hPriorAA = DoubleArray(pA * pA)
	val hTotAB = DoubleArray(pA * pB)
	val hPriorAB = DoubleArray(pA * pB)
	accumulateDecoupledHessians(
		ctx = ctx,
		disp = disp,
		hDataBB = hDataBB,
		hDataDispBB = hDataDispBB,
		hPriorBB = hPriorBB,
		hDataAA = hDataAA,
		hDataDispAA = hDataDispAA,
		hPriorAA = hPriorAA,
		hTotAB = hTotAB,
		hPriorAB = hPriorAB,
	)
	val hDataDispLlBB = if (rLayout.r236Len > 0 &&
		(
			abs(disp.blockInflate[1] - disp.blockInflateLl[1]) > 1e-12 ||
				abs(disp.blockInflate[2] - disp.blockInflateLl[2]) > 1e-12
			)
	) {
		val out = hDataDispBB.copyOf()
		val mLR2 = ctx.mL
		val r2LenSide = mLR2 * 2 + max(0, mLR2 - 1) * 2
		var ptrR2 = rLayout.r236Start
		val jCol = ctx.jColMajor
		val nTot = ctx.nTot
		val bodyIdx = layout.bodyIdx
		for (sideI in 0 until 2) {
			val hasLeg = if (sideI == 0) ctx.hasLegL else ctx.hasLegR
			if (!hasLeg) continue
			val hasFoot = if (sideI == 0) ctx.hasFootL else ctx.hasFootR
			val deltaInf = disp.blockInflate[1 + sideI] - disp.blockInflateLl[1 + sideI]
			if (abs(deltaInf) > 1e-12 && r2LenSide > 0) {
				val r2End = ptrR2 + r2LenSide
				for (bi in 0 until pB) {
					val a = bodyIdx[bi]
					if ((layout.paramMask[a] and BIT_R236) == 0) continue
					val offA = a * nTot
					for (ci in bi until pB) {
						val c = bodyIdx[ci]
						if ((layout.paramMask[c] and BIT_R236) == 0) continue
						val sub = deltaInf * dotColRange(jCol, offA, c * nTot, ptrR2, r2End)
						out[bi * pB + ci] -= sub
						if (ci != bi) out[ci * pB + bi] -= sub
					}
				}
			}
			ptrR2 += r2LenSide + mLR2 * (if (hasFoot) 6 else 3)
		}
		out
	} else {
		hDataDispBB
	}

	val nClustB = rLayout.nClustB
	val nClustA = rLayout.nClustA
	val gClusterB = Array(nClustB) { DoubleArray(pB) }
	val gClusterA = Array(nClustA) { DoubleArray(pA) }
	accumulateDecoupledClusterScores(ctx, gClusterB, gClusterA)

	val activeClusterIdxB = IntArray(nClustB)
	val (activeClustersB, clusterScaleB) = buildClusterMeatScales(
		nClust = nClustB,
		dim = pB,
		nFamilies = rLayout.nFamilies,
		gCluster = gClusterB,
		familyId = rLayout.bodyClusterFamilyId,
		activeIdxOut = activeClusterIdxB,
	)
	val activeClusterIdxA = IntArray(nClustA)
	val (activeClustersA, clusterScaleA) = buildClusterMeatScales(
		nClust = nClustA,
		dim = pA,
		nFamilies = rLayout.nFamilies,
		gCluster = gClusterA,
		familyId = rLayout.armClusterFamilyId,
		activeIdxOut = activeClusterIdxA,
	)

	val gEye = DoubleArray(pDim)
	val gEyeB = DoubleArray(pB)
	val wEyeCond = 1.0 / (1e-4 * 1e-4)
	if (ctx.solveBones) {
		val eyeBones = intArrayOf(1, 2, 4, 6, 7, 8)
		for (bIdx in eyeBones) {
			gEye[bIdx] = 1.0
			gEyeB[layout.paramToSubIdx[bIdx]] = 1.0
		}
	}

	// Factor body precision P_BB and conditional/prior body Cholesky factors (pB x pB)
	val lPostBB = DoubleArray(pB * pB)
	val lPostBBCond = DoubleArray(pB * pB)
	val lPriorBB = DoubleArray(pB * pB)
	val lPriorBBCond = DoubleArray(pB * pB)
	for (idx in 0 until pB * pB) ctx.hWork[idx] = hDataBB[idx] + hPriorBB[idx]
	for (j in 0 until pB) ctx.hWork[j * pB + j] += 1e-8
	val okLPostBB = IkMath.solveSpdCholeskyInPlace(pB, ctx.hWork, ctx.dummyRhs, ctx.dummyX, lPostBB, regEps = 1e-12)

	var okLPostBBCond = okLPostBB
	var okLPriorBB = false
	var okLPriorBBCond = false
	if (factorEyeCond) {
		okLPostBBCond = if (ctx.solveBones) {
			for (a in 0 until pB) {
				val ga = gEyeB[a]
				if (ga == 0.0) continue
				for (c in 0 until pB) {
					val gc = gEyeB[c]
					if (gc != 0.0) ctx.hWork[a * pB + c] += wEyeCond * ga * gc
				}
			}
			IkMath.solveSpdCholeskyInPlace(pB, ctx.hWork, ctx.dummyRhs, ctx.dummyX, lPostBBCond, regEps = 1e-12)
		} else {
			System.arraycopy(lPostBB, 0, lPostBBCond, 0, pB * pB)
			okLPostBB
		}
		System.arraycopy(hPriorBB, 0, ctx.hWork, 0, pB * pB)
		for (j in 0 until pB) ctx.hWork[j * pB + j] += 1e-8
		okLPriorBB = IkMath.solveSpdCholeskyInPlace(pB, ctx.hWork, ctx.dummyRhs, ctx.dummyX, lPriorBB, regEps = 1e-12)
		okLPriorBBCond = if (ctx.solveBones) {
			for (a in 0 until pB) {
				val ga = gEyeB[a]
				if (ga == 0.0) continue
				for (c in 0 until pB) {
					val gc = gEyeB[c]
					if (gc != 0.0) ctx.hWork[a * pB + c] += wEyeCond * ga * gc
				}
			}
			IkMath.solveSpdCholeskyInPlace(pB, ctx.hWork, ctx.dummyRhs, ctx.dummyX, lPriorBBCond, regEps = 1e-12)
		} else {
			System.arraycopy(lPriorBB, 0, lPriorBBCond, 0, pB * pB)
			okLPriorBB
		}
	}

	// Factor downstream arm precision H_AA and arm prior H_prior_AA (pA x pA)
	val lPostAA = DoubleArray(pA * pA)
	val lPriorAA = DoubleArray(pA * pA)
	var okLPostAA = true
	var okLPriorAA = true
	if (pA > 0) {
		for (idx in 0 until pA * pA) ctx.hWork[idx] = hDataAA[idx] + hPriorAA[idx]
		for (j in 0 until pA) ctx.hWork[j * pA + j] += 1e-8
		okLPostAA = IkMath.solveSpdCholeskyInPlace(pA, ctx.hWork, ctx.dummyRhs, ctx.dummyX, lPostAA, regEps = 1e-12)
		if (factorEyeCond) {
			System.arraycopy(hPriorAA, 0, ctx.hWork, 0, pA * pA)
			for (j in 0 until pA) ctx.hWork[j * pA + j] += 1e-8
			okLPriorAA = IkMath.solveSpdCholeskyInPlace(pA, ctx.hWork, ctx.dummyRhs, ctx.dummyX, lPriorAA, regEps = 1e-12)
		}
	}

	return LaplaceState(
		pDim = pDim,
		pB = pB,
		pA = pA,
		bodyIdx = layout.bodyIdx,
		armIdx = layout.armIdx,
		hDataBB = hDataBB,
		hDataDispBB = hDataDispBB,
		hDataDispLlBB = hDataDispLlBB,
		hPriorBB = hPriorBB,
		hDataAA = hDataAA,
		hDataDispAA = hDataDispAA,
		hPriorAA = hPriorAA,
		hTotAB = hTotAB,
		hPriorAB = hPriorAB,
		gClusterB = gClusterB,
		clusterScaleB = clusterScaleB,
		activeClusterIdxB = activeClusterIdxB,
		activeClustersB = activeClustersB,
		gClusterA = gClusterA,
		clusterScaleA = clusterScaleA,
		activeClusterIdxA = activeClusterIdxA,
		activeClustersA = activeClustersA,
		lPostBB = lPostBB,
		okLPostBB = okLPostBB,
		lPostBBCond = lPostBBCond,
		okLPostBBCond = okLPostBBCond,
		lPriorBB = lPriorBB,
		okLPriorBB = okLPriorBB,
		lPriorBBCond = lPriorBBCond,
		okLPriorBBCond = okLPriorBBCond,
		lPostAA = lPostAA,
		okLPostAA = okLPostAA,
		lPriorAA = lPriorAA,
		okLPriorAA = okLPriorAA,
		gEye = gEye,
		gEyeB = gEyeB,
		wEyeCond = wEyeCond,
	)
}

internal fun UnifiedCalibrationSolver.evalLaplacePostVar(
	lap: LaplaceState,
	v: DoubleArray,
	lFacBB: DoubleArray,
	okFacBB: Boolean,
	addEyeCond: Boolean,
	zPost: DoubleArray,
	floorTie: FloorTieInState? = null,
): Double {
	val pB = lap.pB
	val pA = lap.pA
	val vB = lap.vBWork
	val vA = lap.vAWork
	val zB = lap.zBWork
	val zA = lap.zAWork
	for (bi in 0 until pB) vB[bi] = v[lap.bodyIdx[bi]]
	var anyA = false
	for (ai in 0 until pA) {
		val va = v[lap.armIdx[ai]]
		vA[ai] = va
		if (abs(va) > 1e-18) anyA = true
	}

	var varNaiveA = 0.0
	var meatQuadA = 0.0
	var varDispA = 0.0
	if (anyA && pA > 0) {
		val okA = lap.okLPostAA && IkMath.solveFromCholeskyInPlace(pA, lap.lPostAA, vA, zA)
		if (okA) {
			var dotA = 0.0
			for (ai in 0 until pA) dotA += vA[ai] * zA[ai]
			varNaiveA = max(0.0, dotA)
			for (bi in 0 until pB) {
				var sub = 0.0
				for (ai in 0 until pA) sub += lap.hTotAB[ai * pB + bi] * zA[ai]
				vB[bi] -= sub
			}
			for (ci in 0 until lap.activeClustersA) {
				val cid = lap.activeClusterIdxA[ci]
				val gc = lap.gClusterA[cid]
				var d = 0.0
				for (ai in 0 until pA) d += gc[ai] * zA[ai]
				meatQuadA += lap.clusterScaleA[cid] * d * d
			}
			var priorQuadA = 0.0
			var dispDataQuadA = 0.0
			for (a in 0 until pA) {
				var hpz = 0.0
				var hdz = 0.0
				val aOff = a * pA
				for (c in 0 until pA) {
					val zc = zA[c]
					hpz += lap.hPriorAA[aOff + c] * zc
					hdz += lap.hDataDispAA[aOff + c] * zc
				}
				val za = zA[a]
				priorQuadA += za * hpz
				dispDataQuadA += za * hdz
			}
			val pqA = max(0.0, priorQuadA)
			meatQuadA += pqA
			varDispA = max(0.0, dispDataQuadA) + pqA
		} else {
			zA.fill(0.0)
			varNaiveA = 1e-4
			meatQuadA = 1e-4
			varDispA = 1e-4
		}
	} else if (pA > 0) {
		zA.fill(0.0)
	}

	var dotFl = 0.0
	if (floorTie != null && floorTie.active && !addEyeCond) {
		val uDisp = floorTie.uDisp
		for (bi in 0 until pB) dotFl += vB[bi] * uDisp[bi]
	}

	val okB = okFacBB && IkMath.solveFromCholeskyInPlace(pB, lFacBB, vB, zB)
	var varNaiveB = 0.0
	var meatQuadB = 0.0
	var varDispB = 0.0
	if (okB) {
		var dotB = 0.0
		for (bi in 0 until pB) dotB += vB[bi] * zB[bi]
		varNaiveB = max(0.0, dotB)
		for (ci in 0 until lap.activeClustersB) {
			val cid = lap.activeClusterIdxB[ci]
			val gc = lap.gClusterB[cid]
			var d = 0.0
			for (bi in 0 until pB) d += gc[bi] * zB[bi]
			meatQuadB += lap.clusterScaleB[cid] * d * d
		}
		var priorQuadB = 0.0
		var dispDataQuadB = 0.0
		for (a in 0 until pB) {
			var hpz = 0.0
			var hdz = 0.0
			val aOff = a * pB
			for (c in 0 until pB) {
				val zc = zB[c]
				hpz += lap.hPriorBB[aOff + c] * zc
				hdz += lap.hDataDispBB[aOff + c] * zc
			}
			val za = zB[a]
			priorQuadB += za * hpz
			dispDataQuadB += za * hdz
		}
		if (addEyeCond) {
			var gz = 0.0
			for (bi in 0 until pB) gz += lap.gEyeB[bi] * zB[bi]
			priorQuadB += lap.wEyeCond * gz * gz
		}
		val pqB = max(0.0, priorQuadB)
		meatQuadB += pqB
		varDispB = max(0.0, dispDataQuadB) + pqB
	} else {
		zB.fill(0.0)
		varNaiveB = 1e-4
	}

	for (bi in 0 until pB) zPost[lap.bodyIdx[bi]] = zB[bi]
	for (ai in 0 until pA) zPost[lap.armIdx[ai]] = zA[ai]

	val varNaive = max(1e-12, varNaiveB + varNaiveA)
	val varFree = max(varNaive, max(meatQuadB + meatQuadA, varDispB + varDispA))
	if (floorTie != null && floorTie.active && !addEyeCond) {
		return max(1e-12, varFree - floorTie.alphaFl * (dotFl * dotFl) / floorTie.vDisp)
	}
	return varFree
}

internal fun UnifiedCalibrationSolver.evalLaplacePostVarCondUpper(
	lap: LaplaceState,
	vB: DoubleArray,
	lFacBB: DoubleArray,
	okFacBB: Boolean,
	wUpperCond: Double,
	b1: Int,
	b2: Int,
	b4: Int,
	b6: Int,
	zBOut: DoubleArray,
): Double {
	val pB = lap.pB
	val solved = okFacBB && IkMath.solveFromCholeskyInPlace(pB, lFacBB, vB, zBOut)
	if (!solved) {
		val qFull = DoubleArray(lap.pDim)
		for (bi in 0 until pB) qFull[lap.bodyIdx[bi]] = vB[bi]
		return evalLaplacePostVar(lap, qFull, lap.lPostBB, lap.okLPostBB, addEyeCond = false, zPost = DoubleArray(lap.pDim))
	}
	var varNaive = 0.0
	for (bi in 0 until pB) varNaive += vB[bi] * zBOut[bi]
	varNaive = max(1e-12, varNaive)
	var meatQuad = 0.0
	for (ci in 0 until lap.activeClustersB) {
		val cid = lap.activeClusterIdxB[ci]
		val gc = lap.gClusterB[cid]
		var d = 0.0
		for (bi in 0 until pB) d += gc[bi] * zBOut[bi]
		meatQuad += lap.clusterScaleB[cid] * d * d
	}
	var priorQuad = 0.0
	var dispDataQuad = 0.0
	for (a in 0 until pB) {
		var hpz = 0.0
		var hdz = 0.0
		val aOff = a * pB
		for (c in 0 until pB) {
			val zc = zBOut[c]
			hpz += lap.hPriorBB[aOff + c] * zc
			hdz += lap.hDataDispLlBB[aOff + c] * zc
		}
		val za = zBOut[a]
		priorQuad += za * hpz
		dispDataQuad += za * hdz
	}
	priorQuad += wUpperCond *
		(
			zBOut[b1] *
				zBOut[b1] +
				zBOut[b2] *
				zBOut[b2] +
				zBOut[b4] *
				zBOut[b4] +
				zBOut[b6] *
				zBOut[b6]
			)
	val pq = max(0.0, priorQuad)
	meatQuad += pq
	val varDisp = max(0.0, dispDataQuad) + pq
	return max(varNaive, max(meatQuad, varDisp))
}

internal fun UnifiedCalibrationSolver.queryLaplaceObs(
	lap: LaplaceState,
	solveBones: Boolean,
	v: DoubleArray,
	condOnHeight: Boolean,
	zPost: DoubleArray,
	zPrior: DoubleArray,
	floorTie: FloorTieInState? = null,
): Pair<Double, Double> {
	val pDim = lap.pDim
	var vNorm2 = 0.0
	for (j in 0 until pDim) vNorm2 += v[j] * v[j]
	if (vNorm2 < 1e-18) return 0.0 to 1.0
	val varPost = evalLaplacePostVar(lap, v, lap.lPostBB, lap.okLPostBB, addEyeCond = false, zPost = zPost, floorTie = floorTie)
	val varPostForGamma = if (condOnHeight && solveBones) {
		evalLaplacePostVar(lap, v, lap.lPostBBCond, lap.okLPostBBCond, addEyeCond = true, zPost = zPost, floorTie = null)
	} else {
		varPost
	}
	val pB = lap.pB
	val pA = lap.pA
	val vB = lap.vBWork
	val vA = lap.vAWork
	val zB = lap.zBWork
	val zA = lap.zAWork
	for (bi in 0 until pB) vB[bi] = v[lap.bodyIdx[bi]]
	var anyA = false
	for (ai in 0 until pA) {
		val va = v[lap.armIdx[ai]]
		vA[ai] = va
		if (abs(va) > 1e-18) anyA = true
	}
	var ok0 = true
	var var0A = 0.0
	if (anyA && pA > 0) {
		ok0 = lap.okLPriorAA && IkMath.solveFromCholeskyInPlace(pA, lap.lPriorAA, vA, zA)
		if (ok0) {
			var dotA = 0.0
			for (ai in 0 until pA) dotA += vA[ai] * zA[ai]
			var0A = max(0.0, dotA)
			for (bi in 0 until pB) {
				var sub = 0.0
				for (ai in 0 until pA) sub += lap.hPriorAB[ai * pB + bi] * zA[ai]
				vB[bi] -= sub
			}
		}
	} else if (pA > 0) {
		zA.fill(0.0)
	}
	val l0BB = if (condOnHeight) lap.lPriorBBCond else lap.lPriorBB
	val okL0BB = if (condOnHeight) lap.okLPriorBBCond else lap.okLPriorBB
	val var0 = if (ok0 && okL0BB && IkMath.solveFromCholeskyInPlace(pB, l0BB, vB, zB)) {
		var dotB = 0.0
		for (bi in 0 until pB) dotB += vB[bi] * zB[bi]
		for (bi in 0 until pB) zPrior[lap.bodyIdx[bi]] = zB[bi]
		for (ai in 0 until pA) zPrior[lap.armIdx[ai]] = zA[ai]
		max(1e-12, var0A + max(0.0, dotB))
	} else {
		max(varPostForGamma, 1e-4)
	}
	val capped = min(varPostForGamma, var0)
	val gamma = (1.0 - capped / var0).coerceIn(0.0, 1.0)
	return sqrt(varPost) to gamma
}

// Compute upper-chain-conditioned lower-leg observability gLl directly from the floor-free body Laplace Hessians
// (uses local Cholesky buffers so lap.lPostBBCond / lap.lPriorBBCond remain immutable).
internal fun UnifiedCalibrationSolver.computeLowerLegObsFromLaplace(
	ctx: MapSolveContext,
	lap: LaplaceState,
): Double {
	if (!ctx.solveBones) return 1.0
	val layout = ctx.layout
	val pB = lap.pB
	val b1 = layout.paramToSubIdx[1]
	val b2 = layout.paramToSubIdx[2]
	val b4 = layout.paramToSubIdx[4]
	val b6 = layout.paramToSubIdx[6]
	val b7 = layout.paramToSubIdx[7]
	val b8 = layout.paramToSubIdx[8]
	val wUpCond = 1.0 / (1e-4 * 1e-4)
	val lPostUp = DoubleArray(pB * pB)
	val lPriorUp = DoubleArray(pB * pB)

	for (idx in 0 until pB * pB) ctx.hWork[idx] = lap.hDataBB[idx] + lap.hPriorBB[idx]
	for (j in 0 until pB) ctx.hWork[j * pB + j] += 1e-8
	ctx.hWork[b1 * pB + b1] += wUpCond
	ctx.hWork[b2 * pB + b2] += wUpCond
	ctx.hWork[b4 * pB + b4] += wUpCond
	ctx.hWork[b6 * pB + b6] += wUpCond
	val okLPostUp = IkMath.solveSpdCholeskyInPlace(
		pB,
		ctx.hWork,
		ctx.dummyRhs,
		ctx.dummyX,
		lPostUp,
		regEps = 1e-12,
	)

	System.arraycopy(lap.hPriorBB, 0, ctx.hWork, 0, pB * pB)
	for (j in 0 until pB) ctx.hWork[j * pB + j] += 1e-8
	ctx.hWork[b1 * pB + b1] += wUpCond
	ctx.hWork[b2 * pB + b2] += wUpCond
	ctx.hWork[b4 * pB + b4] += wUpCond
	ctx.hWork[b6 * pB + b6] += wUpCond
	val okLPriorUp = IkMath.solveSpdCholeskyInPlace(
		pB,
		ctx.hWork,
		ctx.dummyRhs,
		ctx.dummyX,
		lPriorUp,
		regEps = 1e-12,
	)

	val qvB = DoubleArray(pB)
	qvB[b7] = 1.0
	qvB[b8] = 1.0
	val varLlKin = evalLaplacePostVarCondUpper(
		lap = lap,
		vB = qvB,
		lFacBB = lPostUp,
		okFacBB = okLPostUp,
		wUpperCond = wUpCond,
		b1 = b1,
		b2 = b2,
		b4 = b4,
		b6 = b6,
		zBOut = lap.zBWork,
	)
	val varLlPrior = if (okLPriorUp && IkMath.solveFromCholeskyInPlace(pB, lPriorUp, qvB, lap.zBWork)) {
		var dot = 0.0
		for (j in 0 until pB) dot += qvB[j] * lap.zBWork[j]
		max(1e-12, dot)
	} else {
		max(varLlKin, 1e-4)
	}
	return (1.0 - min(varLlKin, varLlPrior) / varLlPrior).coerceIn(0.0, 1.0)
}

internal fun UnifiedCalibrationSolver.evalPureDataDeviance(
	ctx: MapSolveContext,
	res: DoubleArray,
	blockMask: Int,
): Double {
	val c2 = 2.5 * 2.5
	val r5DataLen = ctx.layout.svfEdges.size * ctx.mS * 3
	var d = 0.0
	for (b in 0 until 4) {
		if ((blockMask and ctx.blockBits[b]) == 0) continue
		val st = ctx.blockStarts[b]
		val len = if (b == 3) min(ctx.blockLens[b], r5DataLen) else ctx.blockLens[b]
		val en = st + len
		for (rIdx in st until en) {
			val r = res[rIdx]
			d += c2 * ln1p((r * r) / c2)
		}
	}
	return d
}

internal fun UnifiedCalibrationSolver.buildConnectedZ2CutMasks(activeSlots: IntArray): IntArray {
	var activeMask = 0
	for (sl in activeSlots) activeMask = activeMask or (1 shl sl)
	val rawCuts = ArrayList<Int>(activeSlots.size + 10)
	for (sl in activeSlots) rawCuts.add(1 shl sl)
	val bitHip = 1 shl SLOT_HIP
	val bitWa = 1 shl SLOT_WAIST
	val bitCh = 1 shl SLOT_CHEST
	val bitLegL = (1 shl SLOT_L_TH) or (1 shl SLOT_L_SH) or (1 shl SLOT_L_FOOT)
	val bitLegR = (1 shl SLOT_R_TH) or (1 shl SLOT_R_SH) or (1 shl SLOT_R_FOOT)
	val bitLegs = bitLegL or bitLegR
	val bodyMask = activeMask and (bitCh or bitWa or bitHip or bitLegs)
	val coupled = intArrayOf(
		bitHip or bitWa,
		bitWa or bitCh,
		bitHip or bitWa or bitCh,
		bitLegL,
		bitLegR,
		bitLegs,
		bitHip or bitLegs,
		bitWa or bitHip or bitLegs,
	)
	for (cand in coupled) {
		val m = cand and activeMask
		if (Integer.bitCount(m) >= 2 && m != bodyMask && !rawCuts.contains(m)) rawCuts.add(m)
	}
	return rawCuts.toIntArray()
}

internal fun UnifiedCalibrationSolver.applySubtreeZ2AmbiguityCheck(
	ctx: MapSolveContext,
	xOpt: DoubleArray,
	chi2PerDof: Double,
	mountSigmaDeg: DoubleArray,
	mountGamma: DoubleArray,
) {
	val layout = ctx.layout
	val dataBitMask = BIT_R1 or BIT_R236 or BIT_R4 or BIT_R5
	val s2Eff = max(1.0, chi2PerDof)

	// Evaluate pure physical data deviance once at xOpt (excludes synthetic priors & hasHipWidthR5)
	evalResiduals(ctx, xOpt, dataWeights = null, chainMask = dataBitMask, outRes = ctx.rTrial)
	val blockDOpt = DoubleArray(4) { b ->
		evalPureDataDeviance(ctx, ctx.rTrial, ctx.blockBits[b])
	}

	val cutMasks = buildConnectedZ2CutMasks(ctx.activeSlots)
	val xWork = DoubleArray(ctx.pDim)
	for (cutMask in cutMasks) {
		var anyConf = false
		var maskS = 0
		for (i in 0 until ctx.k) {
			val slot = ctx.activeSlots[i]
			if ((cutMask and (1 shl slot)) == 0) continue
			if (mountGamma[slot] >= 0.35 && mountSigmaDeg[slot] <= 20.0) anyConf = true
			maskS = maskS or (layout.paramMask[layout.phiStart + i] and dataBitMask)
		}
		if ((cutMask and ((1 shl SLOT_L_UA) or (1 shl SLOT_R_UA))) == 0) {
			maskS = maskS and BIT_R4.inv()
		}
		if (!anyConf || maskS == 0) continue

		var dOptS = 0.0
		for (b in 0 until 4) {
			if ((maskS and ctx.blockBits[b]) != 0) dOptS += blockDOpt[b]
		}

		// Variant A: exact Z_2 conjugate (phi += pi, (dx, dz) -> (-dx, -dz), (ux, uz) -> (-ux, -uz) on S)
		System.arraycopy(xOpt, 0, xWork, 0, ctx.pDim)
		for (i in 0 until ctx.k) {
			val slot = ctx.activeSlots[i]
			if ((cutMask and (1 shl slot)) == 0) continue
			val pIdx = layout.phiStart + i
			val dxIdx = layout.dxzStart + 2 * i
			xWork[pIdx] = IkMath.wrapRad(xOpt[pIdx] + PI)
			xWork[dxIdx] = -xOpt[dxIdx]
			xWork[dxIdx + 1] = -xOpt[dxIdx + 1]
		}
		var uPtr = layout.uEdgesStart
		for ((pK, cK) in layout.svfEdges) {
			if (pK != SLOT_HMD) {
				if ((cutMask and (1 shl pK)) != 0) {
					xWork[uPtr] = -xOpt[uPtr]
					xWork[uPtr + 2] = -xOpt[uPtr + 2]
				}
				uPtr += 3
			}
			if ((cutMask and (1 shl cK)) != 0) {
				xWork[uPtr] = -xOpt[uPtr]
				xWork[uPtr + 2] = -xOpt[uPtr + 2]
			}
			uPtr += 3
		}
		evalResiduals(ctx, xWork, dataWeights = null, chainMask = maskS, outRes = ctx.rTrial)
		val dVarA = evalPureDataDeviance(ctx, ctx.rTrial, maskS)

		// Variant B: unflipped (dx, dz), flipped (ux, uz) on S
		for (i in 0 until ctx.k) {
			val slot = ctx.activeSlots[i]
			if ((cutMask and (1 shl slot)) == 0) continue
			val dxIdx = layout.dxzStart + 2 * i
			xWork[dxIdx] = xOpt[dxIdx]
			xWork[dxIdx + 1] = xOpt[dxIdx + 1]
		}
		evalResiduals(ctx, xWork, dataWeights = null, chainMask = maskS, outRes = ctx.rTrial)
		val dVarB = evalPureDataDeviance(ctx, ctx.rTrial, maskS)

		val dFlip = min(dVarA, dVarB)
		if ((dFlip - dOptS) / s2Eff < 4.0) {
			for (i in 0 until ctx.k) {
				val slot = ctx.activeSlots[i]
				if ((cutMask and (1 shl slot)) != 0) {
					mountGamma[slot] = 0.0
					mountSigmaDeg[slot] = 180.0
				}
			}
		}
	}

	// Single-slot symmetric zero-mean tilt-sign cancellation guard
	for (i in 0 until ctx.k) {
		val slot = ctx.activeSlots[i]
		val hasHandArm = (slot == SLOT_L_UA || slot == SLOT_R_UA) && ctx.activeArms.any { it.slot == slot }
		if (!hasHandArm && ctx.coresets.tiltSignCancelled[slot]) {
			mountGamma[slot] = 0.0
			mountSigmaDeg[slot] = 180.0
		}
	}
}

internal fun UnifiedCalibrationSolver.svfEdgeToOtpeIndex(pK: Int, cK: Int): Int = when {
	pK == SLOT_WAIST && cK == SLOT_HIP -> 0
	pK == SLOT_CHEST && cK == SLOT_WAIST -> 1
	pK == SLOT_CHEST && cK == SLOT_HIP -> IkDefaults.EDGE_HIP_CHEST_DIRECT
	pK == SLOT_HIP && cK == SLOT_L_TH -> 2
	pK == SLOT_HIP && cK == SLOT_R_TH -> 3
	pK == SLOT_L_TH && cK == SLOT_L_SH -> 4
	pK == SLOT_R_TH && cK == SLOT_R_SH -> 5
	pK == SLOT_CHEST && cK == SLOT_L_UA -> 6
	pK == SLOT_CHEST && cK == SLOT_R_UA -> 7
	else -> -1
}

internal fun UnifiedCalibrationSolver.svfEdgeSwapsPc(pK: Int, cK: Int): Boolean = (pK == SLOT_WAIST && cK == SLOT_HIP) ||
	(pK == SLOT_CHEST && cK == SLOT_WAIST) ||
	(pK == SLOT_CHEST && cK == SLOT_HIP)

internal fun UnifiedCalibrationSolver.finiteBoneOrDefault(initB: DoubleArray, idx: Int, defaultVal: Double): Double {
	val v = if (idx in initB.indices) initB[idx] else defaultVal
	return if (v.isFinite()) v else defaultVal
}

/**
 * Build MAP prior mean vector aligned with `x[uEdgesStart until driftStart]`.
 * Uses `config.uNomPriors` across all active OTPE edges `0..8` when finite, non-zero,
 * and geometrically valid; falls back per-edge to `buildAnatColdPriors` (never `(0,0,0)`).
 */
internal fun UnifiedCalibrationSolver.buildUEdgePriorVec(
	layout: StateLayout,
	initB: DoubleArray,
	uNomPriors: Array<DoubleArray>?,
): DoubleArray {
	val nUParams = layout.driftStart - layout.uEdgesStart
	if (nUParams <= 0) return DoubleArray(0)
	val uc = finiteBoneOrDefault(initB, BONE_UPPER_CHEST, 0.180)
	val ch = finiteBoneOrDefault(initB, BONE_CHEST, 0.180)
	val wa = finiteBoneOrDefault(initB, BONE_WAIST, 0.215)
	val hp = finiteBoneOrDefault(initB, BONE_HIP, 0.040)
	val ul = finiteBoneOrDefault(initB, BONE_UPPER_LEG, 0.410)
	val ll = finiteBoneOrDefault(initB, BONE_LOWER_LEG, 0.495)
	val ua = finiteBoneOrDefault(initB, BONE_UPPER_ARM, 0.310)
	val hw = finiteBoneOrDefault(initB, BONE_HIPS_WIDTH, 0.260)
	val sw = finiteBoneOrDefault(initB, BONE_SHOULDERS_WIDTH, 0.360)

	val effPriors = OnlineTrackerPositionEstimator.buildAnatColdPriors(
		upperChestLen = uc,
		chestLen = ch,
		waistLen = wa,
		hipLen = hp,
		upperLegLen = ul,
		lowerLegLen = ll,
		upperArmLen = ua,
		hipsWidth = hw,
		shouldersWidth = sw,
	)
	if (uNomPriors != null) {
		val nRows = min(IkDefaults.TOTAL_EDGE_SLOTS, uNomPriors.size)
		for (eIdx in 0 until nRows) {
			val r = uNomPriors[eIdx]
			if (r.size < 6) continue
			val v0 = r[0]
			val v1 = r[1]
			val v2 = r[2]
			val v3 = r[3]
			val v4 = r[4]
			val v5 = r[5]
			val normSq = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3 + v4 * v4 + v5 * v5
			if (normSq.isFinite() &&
				normSq > 1e-8 &&
				OnlineTrackerPositionEstimator.isValidSingleEdgeGeometry(eIdx, v0, v1, v2, v3, v4, v5)
			) {
				val dst = effPriors[eIdx]
				dst[0] = v0
				dst[1] = v1
				dst[2] = v2
				dst[3] = v3
				dst[4] = v4
				dst[5] = v5
			}
		}
	}

	val out = DoubleArray(nUParams)
	var uPtr = 0
	for ((pK, cK) in layout.svfEdges) {
		if (pK == SLOT_HMD) {
			out[uPtr + 0] = 0.0
			out[uPtr + 1] = max(0.14, 0.45 * (uc + ch))
			out[uPtr + 2] = 0.0
			uPtr += 3
			continue
		}
		val eIdx = svfEdgeToOtpeIndex(pK, cK)
		if (eIdx >= 0) {
			val u6 = effPriors[eIdx]
			if (svfEdgeSwapsPc(pK, cK)) {
				out[uPtr + 0] = u6[3]
				out[uPtr + 1] = u6[4]
				out[uPtr + 2] = u6[5]
				out[uPtr + 3] = u6[0]
				out[uPtr + 4] = u6[1]
				out[uPtr + 5] = u6[2]
			} else {
				out[uPtr + 0] = u6[0]
				out[uPtr + 1] = u6[1]
				out[uPtr + 2] = u6[2]
				out[uPtr + 3] = u6[3]
				out[uPtr + 4] = u6[4]
				out[uPtr + 5] = u6[5]
			}
		} else {
			// Foot SVF edges (SLOT_L_SH->SLOT_L_FOOT, SLOT_R_SH->SLOT_R_FOOT): anatomical shin-to-ankle prior
			out[uPtr + 0] = 0.0
			out[uPtr + 1] = -0.30 * ll
			out[uPtr + 2] = 0.0
			out[uPtr + 3] = 0.0
			out[uPtr + 4] = 0.05
			out[uPtr + 5] = 0.0
		}
		uPtr += 6
	}
	val lim = 0.45 - 1e-4
	for (i in out.indices) {
		out[i] = out[i].coerceIn(-lim, +lim)
	}
	return out
}

internal fun UnifiedCalibrationSolver.clampStrapRadial(
	v: DoubleArray,
	off: Int,
	maxRad: Double,
) {
	val rad = hypot(v[off], v[off + 2])
	if (rad > maxRad && rad > 1e-12) {
		val sr = maxRad / rad
		v[off] *= sr
		v[off + 2] *= sr
	}
}

internal fun UnifiedCalibrationSolver.projectStrapEdgeWarmStartImpl(
	eIdx: Int,
	raw6: DoubleArray,
	bonesOut: DoubleArray,
): DoubleArray {
	// MAP already applies Bayesian shrinkage toward uEdgePrior (uNomPriors or anatCold),
	// so no second g6 blend or 15 cm midpoint deviation clamp is applied here.
	val lHpB = max(0.02, bonesOut[BONE_HIP])
	val lWaB = max(0.05, bonesOut[BONE_WAIST])
	val lChB = max(0.10, bonesOut[BONE_UPPER_CHEST] + bonesOut[BONE_CHEST])
	val lThB = max(0.10, bonesOut[BONE_UPPER_LEG])
	val lSnB = max(0.10, bonesOut[BONE_LOWER_LEG])
	val lUaB = max(0.10, bonesOut[BONE_UPPER_ARM])
	val arr6 = raw6.copyOf(6)

	val isChestEdge = (eIdx == 1) || (eIdx == IkDefaults.EDGE_HIP_CHEST_DIRECT)
	val maxRadP = when {
		isChestEdge -> 0.14
		eIdx == 2 || eIdx == 3 || eIdx == 6 || eIdx == 7 -> 0.295
		else -> 0.13
	}
	val maxRadC = when {
		isChestEdge -> 0.22
		eIdx == 4 || eIdx == 5 -> 0.11
		else -> 0.13
	}

	clampStrapRadial(arr6, 0, maxRadP)
	clampStrapRadial(arr6, 3, maxRadC)

	when (eIdx) {
		0 -> {
			arr6[1] = arr6[1].coerceIn(-0.02, lHpB)
			arr6[4] = arr6[4].coerceIn(-0.95 * lWaB, 0.02)
		}

		1 -> {
			arr6[1] = arr6[1].coerceIn(-0.02, 0.95 * lWaB)
			arr6[4] = arr6[4].coerceIn(-0.95 * lChB, -0.10 * lChB)
		}

		IkDefaults.EDGE_HIP_CHEST_DIRECT -> {
			val lHpWa = max(0.05, lHpB + lWaB)
			val lWaCh = max(0.10, lWaB + lChB)
			arr6[1] = arr6[1].coerceIn(-0.02, min(0.42, 0.95 * lHpWa))
			arr6[4] = arr6[4].coerceIn(-min(0.42, 0.95 * lWaCh), -0.10 * lChB)
		}

		2, 3 -> {
			arr6[1] = arr6[1].coerceIn(-0.18, 0.10)
			arr6[4] = arr6[4].coerceIn(0.10 * lThB, 0.95 * lThB)
		}

		4, 5 -> {
			arr6[1] = arr6[1].coerceIn(-0.95 * lThB, -0.10 * lThB)
			arr6[4] = arr6[4].coerceIn(0.10 * lSnB, 0.95 * lSnB)
		}

		6, 7 -> {
			arr6[1] = arr6[1].coerceIn(-0.05, 0.95 * lChB)
			arr6[4] = arr6[4].coerceIn(0.10 * lUaB, 0.95 * lUaB)
		}
	}

	IkDefaults.clampVec3Norm(arr6, 0, 0.44)
	IkDefaults.clampVec3Norm(arr6, 3, 0.44)

	when {
		isChestEdge -> if (arr6[4] >= -1e-3) arr6[4] = -max(1e-2, 0.10 * lChB)

		eIdx == 2 || eIdx == 3 -> if (arr6[4] <= 1e-3) arr6[4] = max(1e-2, 0.10 * lThB)

		eIdx == 4 || eIdx == 5 -> {
			if (arr6[1] >= -1e-3) arr6[1] = -max(1e-2, 0.10 * lThB)
			if (arr6[4] <= 1e-3) arr6[4] = max(1e-2, 0.10 * lSnB)
		}

		eIdx == 6 || eIdx == 7 -> if (arr6[4] <= 1e-3) arr6[4] = max(1e-2, 0.10 * lUaB)
	}
	return arr6
}

internal fun UnifiedCalibrationSolver.buildStrapWarmStart(
	ctx: MapSolveContext,
	xOpt: DoubleArray,
	bonesOut: DoubleArray,
	lap: LaplaceState,
	strapGamma: DoubleArray,
	minCompGamma: DoubleArray? = null,
): Map<String, DoubleArray>? {
	val layout = ctx.layout
	if (!ctx.config.computeStrapWarmStart || layout.svfEdges.isEmpty()) return null

	val map = LinkedHashMap<String, DoubleArray>()
	val qSlot = DoubleArray(ctx.pDim)
	val raw6 = DoubleArray(6)
	var uPtr = layout.uEdgesStart
	for ((pK, cK) in layout.svfEdges) {
		if (pK == SLOT_HMD) {
			uPtr += 3
			continue
		}
		val up0 = xOpt[uPtr + 0]
		val up1 = xOpt[uPtr + 1]
		val up2 = xOpt[uPtr + 2]
		val uc0 = xOpt[uPtr + 3]
		val uc1 = xOpt[uPtr + 4]
		val uc2 = xOpt[uPtr + 5]
		var gSum = 0.0
		var gMin = 1.0
		for (c in 0 until 6) {
			qSlot.fill(0.0)
			qSlot[uPtr + c] = 1.0
			val gVal = queryLaplaceObs(lap, ctx.solveBones, qSlot, condOnHeight = false, ctx.zPost, ctx.zPrior)
				.second.coerceIn(0.0, 1.0)
			gSum += gVal
			if (gVal < gMin) gMin = gVal
		}
		val edgeGam = gSum / 6.0
		uPtr += 6

		if (!ctx.slotIsImu[pK] || !ctx.slotHasAccel[pK] || !ctx.slotIsImu[cK] || !ctx.slotHasAccel[cK]) continue
		if (((ctx.quarantinedMask and (1 shl pK)) != 0) || ((ctx.quarantinedMask and (1 shl cK)) != 0)) continue

		val eIdx = svfEdgeToOtpeIndex(pK, cK)
		if (eIdx < 0) continue
		if (svfEdgeSwapsPc(pK, cK)) {
			raw6[0] = uc0
			raw6[1] = uc1
			raw6[2] = uc2
			raw6[3] = up0
			raw6[4] = up1
			raw6[5] = up2
		} else {
			raw6[0] = up0
			raw6[1] = up1
			raw6[2] = up2
			raw6[3] = uc0
			raw6[4] = uc1
			raw6[5] = uc2
		}
		strapGamma[eIdx] = edgeGam
		if (minCompGamma != null && eIdx < minCompGamma.size) {
			minCompGamma[eIdx] = gMin
		}
		map[OnlineTrackerPositionEstimator.ALL_EDGES[eIdx].name] = projectStrapEdgeWarmStart(eIdx, raw6, bonesOut)
	}
	return if (map.isNotEmpty()) map else null
}

private val RAO_LAMBDA_PRIOR_DIAG = doubleArrayOf(
	1.0 / (0.07 * 0.07),
	1.0 / (0.20 * 0.20),
	1.0 / (0.09 * 0.09),
	1.0 / (0.07 * 0.07),
	1.0 / (0.20 * 0.20),
	1.0 / (0.09 * 0.09),
)

private val RAO_PERM_SWAP = intArrayOf(3, 4, 5, 0, 1, 2)

private class RaoEdgeNormalEq(
	val gMat: DoubleArray,
	val bVec: DoubleArray,
	val y2: Double,
	val inflRao: Double,
	val uOptOtpe: DoubleArray,
)

internal class UnifiedMapInternalBundle(
	val ctx: MapSolveContext,
	val stage3: Stage3Result,
	val lap: LaplaceState,
	val mapOut: MapSolveOutput,
	val minCompGamma: DoubleArray,
)

internal fun UnifiedCalibrationSolver.buildEmptyStrapFitReport(
	strapGamma: DoubleArray? = null,
	minCompGamma: DoubleArray? = null,
): StrapPriorFitReport {
	val sg = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS)
	if (strapGamma != null) {
		val nC = min(IkDefaults.TOTAL_EDGE_SLOTS, strapGamma.size)
		System.arraycopy(strapGamma, 0, sg, 0, nC)
	}
	val mcg = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS)
	if (minCompGamma != null) {
		val nC = min(IkDefaults.TOTAL_EDGE_SLOTS, minCompGamma.size)
		System.arraycopy(minCompGamma, 0, mcg, 0, nC)
	}
	return StrapPriorFitReport(
		statusCode = IntArray(IkDefaults.TOTAL_EDGE_SLOTS) { StrapFitCode.COLD_UNOBSERVED.code },
		strapGamma = sg,
		minCompGamma = mcg,
		dEff = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
		relRmsPrior = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
		relRmsMap = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
		duMaxM = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
		t2Score = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
		t2Crit = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS),
		verifiedMask = 0,
		shiftedMask = 0,
		uResolved = emptyMap(),
	)
}

private fun unpackPriorRRightOldMat3(priorRRightOld: DoubleArray, slot: Int, outMat9: DoubleArray) {
	if (priorRRightOld.size == 81 && slot in 0 until 9) {
		System.arraycopy(priorRRightOld, slot * 9, outMat9, 0, 9)
		return
	}
	val off = slot * 4
	if (off + 3 < priorRRightOld.size) {
		val x = priorRRightOld[off + 0]
		val y = priorRRightOld[off + 1]
		val z = priorRRightOld[off + 2]
		val w = priorRRightOld[off + 3]
		val n2 = x * x + y * y + z * z + w * w
		if (n2.isFinite() && n2 >= 1e-12) {
			val inv = 1.0 / sqrt(n2)
			IkMath.quatToMat3(x * inv, y * inv, z * inv, w * inv, outMat9, 0)
			return
		}
	}
	outMat9.fill(0.0)
	outMat9[0] = 1.0
	outMat9[4] = 1.0
	outMat9[8] = 1.0
}

private fun isAllFinite6(v: DoubleArray): Boolean = v.size >= 6 &&
	v[0].isFinite() &&
	v[1].isFinite() &&
	v[2].isFinite() &&
	v[3].isFinite() &&
	v[4].isFinite() &&
	v[5].isFinite()

private fun dot6(a: DoubleArray, b: DoubleArray): Double = a[0] *
	b[0] +
	a[1] *
	b[1] +
	a[2] *
	b[2] +
	a[3] *
	b[3] +
	a[4] *
	b[4] +
	a[5] *
	b[5]

private fun quadForm6(u: DoubleArray, gMat: DoubleArray): Double {
	var total = 0.0
	for (r in 0 until 6) {
		val rOff = r * 6
		val ur = u[r]
		var s = 0.0
		for (c in 0 until 6) s += gMat[rOff + c] * u[c]
		total += ur * s
	}
	return total
}

private fun UnifiedCalibrationSolver.buildRaoEdgeNormalEqs(
	ctx: MapSolveContext,
	stage3: Stage3Result,
): Array<RaoEdgeNormalEq?> {
	val out = arrayOfNulls<RaoEdgeNormalEq>(IkDefaults.TOTAL_EDGE_SLOTS)
	val layout = ctx.layout
	val rLayout = ctx.rLayout
	val coresets = ctx.coresets
	val xOpt = stage3.xOpt
	val wIrls = stage3.wIrlsOpt
	val mS = ctx.mS
	if (mS <= 0 || rLayout.r5Len <= 0 || layout.svfEdges.isEmpty()) return out

	computeSlotRRight(ctx, xOpt)
	for (i in 0 until ctx.k) {
		evalDriftForSlot(ctx, i, ctx.bS, mS, xOpt, ctx.dpsiSBuf)
		val phi = xOpt[layout.phiStart + i]
		val cc = ctx.rySvfCos[i]
		val ss = ctx.rySvfSin[i]
		for (m in 0 until mS) {
			val ang = phi - ctx.dpsiSBuf[m]
			cc[m] = cos(ang)
			ss[m] = sin(ang)
		}
	}

	val dofRatio = ctx.nData.toDouble() / max(1, ctx.nData - ctx.pDim).toDouble()
	val accDisp = DoubleArray(4)
	val kPRr = DoubleArray(9)
	val kCRr = DoubleArray(9)
	val aPMat = DoubleArray(9)
	val aCMat = DoubleArray(9)
	val row6 = DoubleArray(6)
	val yRow = DoubleArray(3)
	var uPtr = layout.uEdgesStart
	var rPtr = rLayout.r5Start

	for ((pK, cK) in layout.svfEdges) {
		if (pK == SLOT_HMD) {
			uPtr += 3
			rPtr += mS * 3
			continue
		}
		val eIdx = svfEdgeToOtpeIndex(pK, cK)
		if (eIdx < 0) {
			uPtr += 6
			rPtr += mS * 3
			continue
		}
		val aP = coresets.aSvf[pK]
		val ktP = coresets.ktSvf[pK]
		val aC = coresets.aSvf[cK]
		val ktC = coresets.ktSvf[cK]
		val hasData = aP != null &&
			ktP != null &&
			aC != null &&
			ktC != null &&
			ctx.slotIsImu[pK] &&
			ctx.slotHasAccel[pK] &&
			ctx.slotIsImu[cK] &&
			ctx.slotHasAccel[cK] &&
			((ctx.quarantinedMask and (1 shl pK)) == 0) &&
			((ctx.quarantinedMask and (1 shl cK)) == 0)

		if (hasData) {
			val ip = ctx.slotPos[pK]
			val ic = ctx.slotPos[cK]
			val pCos = ctx.rySvfCos[ip]
			val pSin = ctx.rySvfSin[ip]
			val cCos = ctx.rySvfCos[ic]
			val cSin = ctx.rySvfSin[ic]
			val rOffP = ip * 9
			val rOffC = ic * 9

			accDisp.fill(0.0)
			accSeriesDispAndAutocorr(ctx.r0, rPtr, mS, 3, accDisp)

			val gRaw = DoubleArray(36)
			val bRaw = DoubleArray(6)
			var y2Val = 0.0
			var sumWEff = 0.0

			for (m in 0 until mS) {
				val ao = m * 3
				val ko = m * 9
				val wBase = ctx.swS[m]
				val svfWEst = (wBase * 0.70) * (wBase * 0.70)

				// kPRr = ktP[m] * rRight[ip], kCRr = ktC[m] * rRight[ic]
				for (r in 0 until 3) {
					val kr = ko + r * 3
					val k0 = ktP[kr + 0]
					val k1 = ktP[kr + 1]
					val k2 = ktP[kr + 2]
					val c0 = ktC[kr + 0]
					val c1 = ktC[kr + 1]
					val c2 = ktC[kr + 2]
					val ro = r * 3
					for (c in 0 until 3) {
						kPRr[ro + c] = k0 *
							ctx.rRight[rOffP + c] +
							k1 *
							ctx.rRight[rOffP + 3 + c] +
							k2 *
							ctx.rRight[rOffP + 6 + c]
						kCRr[ro + c] = c0 *
							ctx.rRight[rOffC + c] +
							c1 *
							ctx.rRight[rOffC + 3 + c] +
							c2 *
							ctx.rRight[rOffC + 6 + c]
					}
				}
				val cp = pCos[m]
				val sp = pSin[m]
				val cc = cCos[m]
				val sc = cSin[m]
				for (c in 0 until 3) {
					aPMat[c] = cp * kPRr[c] + sp * kPRr[6 + c]
					aPMat[3 + c] = kPRr[3 + c]
					aPMat[6 + c] = -sp * kPRr[c] + cp * kPRr[6 + c]
					aCMat[c] = cc * kCRr[c] + sc * kCRr[6 + c]
					aCMat[3 + c] = kCRr[3 + c]
					aCMat[6 + c] = -sc * kCRr[c] + cc * kCRr[6 + c]
				}
				val ap0 = cp * aP[ao + 0] + sp * aP[ao + 2]
				val ap1 = aP[ao + 1]
				val ap2 = -sp * aP[ao + 0] + cp * aP[ao + 2]
				val ac0 = cc * aC[ao + 0] + sc * aC[ao + 2]
				val ac1 = aC[ao + 1]
				val ac2 = -sc * aC[ao + 0] + cc * aC[ao + 2]
				yRow[0] = ac0 - ap0
				yRow[1] = ac1 - ap1
				yRow[2] = ac2 - ap2

				val wOff = rPtr + m * 3
				for (r in 0 until 3) {
					val wEdge = wIrls[wOff + r]
					sumWEff += svfWEst * (wEdge * wEdge)
					val wTot = wBase * wEdge
					val ro = r * 3
					row6[0] = aPMat[ro + 0] * wTot
					row6[1] = aPMat[ro + 1] * wTot
					row6[2] = aPMat[ro + 2] * wTot
					row6[3] = -aCMat[ro + 0] * wTot
					row6[4] = -aCMat[ro + 1] * wTot
					row6[5] = -aCMat[ro + 2] * wTot
					val yr = yRow[r] * wTot
					y2Val += yr * yr
					for (a in 0 until 6) {
						val ra = row6[a]
						bRaw[a] += ra * yr
						val gOff = a * 6
						for (b in a until 6) {
							gRaw[gOff + b] += ra * row6[b]
						}
					}
				}
			}
			for (a in 0 until 6) {
				for (b in (a + 1) until 6) {
					gRaw[b * 6 + a] = gRaw[a * 6 + b]
				}
			}
			val inflRao = finalizeEdgeRaoDispersion(accDisp, mS * 3, dofRatio, sumWEff)
			val swapPc = svfEdgeSwapsPc(pK, cK)
			val gMat = DoubleArray(36)
			val bVec = DoubleArray(6)
			val uOptOtpe = DoubleArray(6)
			if (swapPc) {
				for (a in 0 until 6) {
					val pa = RAO_PERM_SWAP[a]
					bVec[a] = bRaw[pa]
					uOptOtpe[a] = xOpt[uPtr + pa]
					for (b in 0 until 6) {
						val pb = RAO_PERM_SWAP[b]
						gMat[a * 6 + b] = 0.5 * (gRaw[pa * 6 + pb] + gRaw[pb * 6 + pa])
					}
				}
			} else {
				for (a in 0 until 6) {
					bVec[a] = bRaw[a]
					uOptOtpe[a] = xOpt[uPtr + a]
					for (b in 0 until 6) {
						gMat[a * 6 + b] = 0.5 * (gRaw[a * 6 + b] + gRaw[b * 6 + a])
					}
				}
			}
			out[eIdx] = RaoEdgeNormalEq(gMat, bVec, y2Val, inflRao, uOptOtpe)
		}
		uPtr += 6
		rPtr += mS * 3
	}
	return out
}

private fun UnifiedCalibrationSolver.classifySingleEdgeStrapFit(
	ctx: MapSolveContext,
	ed: OnlineTrackerPositionEstimator.EdgeDef,
	rec: RaoEdgeNormalEq?,
	bonesOut: DoubleArray,
	uAnatAll: Array<DoubleArray>,
	strapWarmStart: Map<String, DoubleArray>?,
	rawSlotForCanonical: IntArray,
	mountConfident: BooleanArray?,
	priorArr: Array<DoubleArray>?,
	effPriorMask: Int,
	useTransport: Boolean,
	dmSlot9: DoubleArray,
	dmDeg: DoubleArray,
	sgOut: DoubleArray,
	mcgOut: DoubleArray,
	statusCode: IntArray,
	dEffArr: DoubleArray,
	relRmsPriorArr: DoubleArray,
	relRmsMapArr: DoubleArray,
	duMaxArr: DoubleArray,
	t2ScoreArr: DoubleArray,
	t2CritArr: DoubleArray,
	uResolved: LinkedHashMap<String, DoubleArray>,
): Int {
	val eIdx = ed.index
	val ps = ed.parent
	val cs = ed.child
	val edgeName = ed.name

	var hasValidPrior = priorArr != null && ((effPriorMask and (1 shl eIdx)) != 0)
	if (hasValidPrior) {
		if ((ctx.quarantinedMask and ((1 shl ps) or (1 shl cs))) != 0) {
			hasValidPrior = false
		} else if (ps < rawSlotForCanonical.size &&
			cs < rawSlotForCanonical.size &&
			(rawSlotForCanonical[ps] != ps || rawSlotForCanonical[cs] != cs)
		) {
			hasValidPrior = false
		}
	}

	var uPriorE: DoubleArray? = null
	if (hasValidPrior && priorArr != null) {
		if (useTransport && max(dmDeg[ps], dmDeg[cs]) > OnlineTrackerPositionEstimator.MOUNT_ROT_INVALIDATE_DEG) {
			hasValidPrior = false
		} else {
			val upRaw = priorArr[eIdx]
			val uCand = DoubleArray(6)
			if (useTransport) {
				IkMath.mat3MulVec(dmSlot9, ps * 9, upRaw[0], upRaw[1], upRaw[2], uCand, 0)
				IkMath.mat3MulVec(dmSlot9, cs * 9, upRaw[3], upRaw[4], upRaw[5], uCand, 3)
			} else {
				System.arraycopy(upRaw, 0, uCand, 0, 6)
			}
			val normSq = dot6(uCand, uCand)
			if (isAllFinite6(uCand) &&
				normSq > 1e-8 &&
				OnlineTrackerPositionEstimator.isValidSingleEdgeGeometry(eIdx, uCand[0], uCand[1], uCand[2], uCand[3], uCand[4], uCand[5])
			) {
				uPriorE = uCand
			} else {
				hasValidPrior = false
			}
		}
	}

	if (rec == null) {
		if (hasValidPrior && uPriorE != null) {
			statusCode[eIdx] = StrapFitCode.REUSED_UNVERIFIED.code
			uResolved[edgeName] = uPriorE
		}
		return 0
	}

	val gMat = rec.gMat
	val bVec = rec.bVec
	val y2E = rec.y2
	val inflRao = rec.inflRao
	val uOptOtpe = rec.uOptOtpe

	val hEff = DoubleArray(36)
	val aSys = DoubleArray(36)
	val gPlusLam = DoubleArray(36)
	for (r in 0 until 6) {
		val rOff = r * 6
		for (c in 0 until 6) {
			val gRc = gMat[rOff + c]
			val hRc = gRc / inflRao
			hEff[rOff + c] = hRc
			val diagAdd = if (r == c) RAO_LAMBDA_PRIOR_DIAG[r] else 0.0
			aSys[rOff + c] = hRc + diagAdd
			gPlusLam[rOff + c] = gRc + diagAdd
		}
	}

	val lSys = DoubleArray(36)
	val colB = DoubleArray(6)
	val xCol = DoubleArray(6)
	var dEffE = 0.0
	var sysFactorOk = false
	for (r in 0 until 6) colB[r] = hEff[r * 6]
	if (IkMath.solveSpdCholeskyInPlace(6, aSys, colB, xCol, lSys, 1e-12, strictSpd = true)) {
		sysFactorOk = true
		var trM = xCol[0]
		for (j in 1 until 6) {
			for (r in 0 until 6) colB[r] = hEff[r * 6 + j]
			if (!IkMath.solveFromCholeskyInPlace(6, lSys, colB, xCol)) {
				sysFactorOk = false
				break
			}
			trM += xCol[j]
		}
		dEffE = if (sysFactorOk && trM.isFinite()) max(0.0, trM) else 0.0
	}
	dEffArr[eIdx] = dEffE

	val rssMap = max(0.0, quadForm6(uOptOtpe, gMat) - 2.0 * dot6(bVec, uOptOtpe) + y2E)
	val relRmsMapE = if (y2E > 1e-12) sqrt(rssMap / max(1e-12, y2E)) else 0.0
	relRmsMapArr[eIdx] = relRmsMapE

	val t2CritE = dEffE + 3.5 * sqrt(2.0 * max(dEffE, 1e-6))
	t2CritArr[eIdx] = t2CritE

	var fitOk = true
	val lMap = DoubleArray(36)
	if (hasValidPrior && uPriorE != null) {
		val gradRaw = DoubleArray(6)
		val gEffE = DoubleArray(6)
		for (r in 0 until 6) {
			val rOff = r * 6
			var gu = 0.0
			for (c in 0 until 6) gu += gMat[rOff + c] * uPriorE[c]
			val gr = bVec[r] - gu
			gradRaw[r] = gr
			gEffE[r] = gr / inflRao
		}
		val duRaoE = DoubleArray(6)
		if (!sysFactorOk || !IkMath.solveFromCholeskyInPlace(6, lSys, gEffE, duRaoE)) {
			duRaoE.fill(0.0)
		}
		val duMapE = DoubleArray(6)
		if (!IkMath.solveSpdCholeskyInPlace(6, gPlusLam, gradRaw, duMapE, lMap, 1e-12, strictSpd = true)) {
			duMapE.fill(0.0)
		}
		val duP = sqrt(duMapE[0] * duMapE[0] + duMapE[1] * duMapE[1] + duMapE[2] * duMapE[2])
		val duC = sqrt(duMapE[3] * duMapE[3] + duMapE[4] * duMapE[4] + duMapE[5] * duMapE[5])
		val duMaxE = max(duP, duC)
		val t2ScoreE = max(0.0, dot6(gEffE, duRaoE))
		val rssPrior = max(0.0, quadForm6(uPriorE, gMat) - 2.0 * dot6(bVec, uPriorE) + y2E)
		val relRmsPriorE = if (y2E > 1e-12) sqrt(rssPrior / max(1e-12, y2E)) else 0.0

		duMaxArr[eIdx] = duMaxE
		t2ScoreArr[eIdx] = t2ScoreE
		relRmsPriorArr[eIdx] = relRmsPriorE
		val statFail = t2ScoreE > t2CritE
		val physFail = (duMaxE > 0.055) || (relRmsPriorE > max(0.65, relRmsMapE + 0.12))
		fitOk = !(statFail && physFail)
	}

	val y2Ok = y2E >= 3.0
	val allAxesVerified = mcgOut[eIdx] >= 0.50 && dEffE >= 3.0 && y2Ok
	val partialAxesTestable = dEffE >= 1.5 && y2Ok

	val uMapProj = strapWarmStart?.get(edgeName) ?: projectStrapEdgeWarmStart(eIdx, uOptOtpe, bonesOut)
	val validUMap = isAllFinite6(uMapProj) &&
		OnlineTrackerPositionEstimator.isValidSingleEdgeGeometry(
			eIdx,
			uMapProj[0],
			uMapProj[1],
			uMapProj[2],
			uMapProj[3],
			uMapProj[4],
			uMapProj[5],
		)

	var mountOk = true
	if (mountConfident != null) {
		if (ps < mountConfident.size && !mountConfident[ps]) mountOk = false
		if (cs < mountConfident.size && !mountConfident[cs]) mountOk = false
	}

	// 5-way mutually exclusive classification
	return when {
		mountOk &&
			sgOut[eIdx] >= OnlineTrackerPositionEstimator.STRAP_GAMMA_OVERWRITE_THRESH &&
			mcgOut[eIdx] >= 0.35 &&
			y2Ok &&
			validUMap -> {
			statusCode[eIdx] = StrapFitCode.CONVERGED_SOLVE.code
			val needColdRefit = (hasValidPrior && !fitOk) ||
				(!hasValidPrior && ctx.config.usingLearnedU && ctx.config.uNomPriors != null)
			val needTransportRefit = hasValidPrior &&
				fitOk &&
				useTransport &&
				uPriorE != null &&
				max(dmDeg[ps], dmDeg[cs]) > 1.0
			if (needColdRefit || needTransportRefit) {
				val uRefPrior = if (needColdRefit) uAnatAll[eIdx] else uPriorE!!
				val rRefit = DoubleArray(6) { a -> bVec[a] + RAO_LAMBDA_PRIOR_DIAG[a] * uRefPrior[a] }
				val uClean = DoubleArray(6)
				if (IkMath.solveSpdCholeskyInPlace(6, gPlusLam, rRefit, uClean, lMap, 1e-12, strictSpd = false) &&
					isAllFinite6(uClean)
				) {
					uResolved[edgeName] = projectStrapEdgeWarmStart(eIdx, uClean, bonesOut)
				} else {
					uResolved[edgeName] = uMapProj.copyOf()
				}
			} else {
				uResolved[edgeName] = uMapProj.copyOf()
			}
			1
		}

		mountOk && hasValidPrior && uPriorE != null && allAxesVerified && fitOk -> {
			statusCode[eIdx] = StrapFitCode.VERIFIED_PRIOR.code
			uResolved[edgeName] = uPriorE.copyOf()
			1
		}

		mountOk && hasValidPrior && uPriorE != null && partialAxesTestable && !fitOk -> {
			statusCode[eIdx] = StrapFitCode.PRIOR_MISMATCH_SHIFTED.code
			2
		}

		hasValidPrior && uPriorE != null && (!mountOk || (!allAxesVerified && (!partialAxesTestable || fitOk))) -> {
			statusCode[eIdx] = StrapFitCode.REUSED_UNVERIFIED.code
			uResolved[edgeName] = uPriorE.copyOf()
			0
		}

		else -> {
			statusCode[eIdx] = StrapFitCode.COLD_UNOBSERVED.code
			0
		}
	}
}

internal fun UnifiedCalibrationSolver.evaluateStrapPriorFitReport(
	ctx: MapSolveContext,
	stage3: Stage3Result,
	bonesOut: DoubleArray,
	strapGamma: DoubleArray,
	minCompGamma: DoubleArray,
	strapWarmStart: Map<String, DoubleArray>?,
	rSensorToBone: Array<DoubleArray>,
	rawSlotForCanonical: IntArray,
	mountConfident: BooleanArray? = null,
	priorUInBnew: Array<DoubleArray>? = null,
	priorUInBnewMap: Map<String, DoubleArray>? = null,
	priorValidMask: Int = 0,
	priorRRightOldQ4: DoubleArray? = null,
	priorHasMnt: BooleanArray? = null,
): StrapPriorFitReport {
	val statusCode = IntArray(IkDefaults.TOTAL_EDGE_SLOTS) { StrapFitCode.COLD_UNOBSERVED.code }
	val sgOut = strapGamma.copyOf()
	val mcgOut = minCompGamma.copyOf()
	val dEffArr = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS)
	val relRmsPriorArr = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS)
	val relRmsMapArr = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS)
	val duMaxArr = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS)
	val t2ScoreArr = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS)
	val t2CritArr = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS)
	val uResolved = LinkedHashMap<String, DoubleArray>()

	// Normalize prior strap input into a (9 x 6) array
	var priorArr: Array<DoubleArray>? = null
	var effPriorMask = priorValidMask
	if (priorUInBnewMap != null) {
		val arr = Array(IkDefaults.TOTAL_EDGE_SLOTS) { DoubleArray(6) }
		var dictMask = 0
		for (ed in OnlineTrackerPositionEstimator.ALL_EDGES) {
			val v = priorUInBnewMap[ed.name] ?: continue
			if (v.size == 6 && isAllFinite6(v) && dot6(v, v) > 1e-8) {
				System.arraycopy(v, 0, arr[ed.index], 0, 6)
				dictMask = dictMask or (1 shl ed.index)
			}
		}
		priorArr = arr
		effPriorMask = if (effPriorMask == 0) dictMask else (effPriorMask and dictMask)
	} else if (priorUInBnew != null && priorUInBnew.isNotEmpty()) {
		val arr = Array(IkDefaults.TOTAL_EDGE_SLOTS) { DoubleArray(6) }
		val nCopy = min(IkDefaults.TOTAL_EDGE_SLOTS, priorUInBnew.size)
		for (e in 0 until nCopy) {
			val row = priorUInBnew[e]
			if (row.size >= 6) System.arraycopy(row, 0, arr[e], 0, 6)
		}
		priorArr = arr
	}

	// Build per-slot transport dM_k = R_right_new^T * R_right_old when priorHasMnt is supplied.
	// Unconfident trackers stay on R_right_old during applyOutcomeToSkeleton, so keep dM_k = I, dmDeg = 0.0.
	val dmSlot9 = DoubleArray(9 * 9)
	for (k in 0 until 9) {
		dmSlot9[k * 9 + 0] = 1.0
		dmSlot9[k * 9 + 4] = 1.0
		dmSlot9[k * 9 + 8] = 1.0
	}
	val dmDeg = DoubleArray(9)
	val useTransport = priorHasMnt != null && priorRRightOldQ4 != null
	if (useTransport) {
		val rOld9 = DoubleArray(9)
		val nSlots = min(9, priorHasMnt.size)
		for (k in 0 until nSlots) {
			if (mountConfident != null && k < mountConfident.size && !mountConfident[k]) continue
			if (!priorHasMnt[k]) continue
			unpackPriorRRightOldMat3(priorRRightOldQ4, k, rOld9)
			val rNew = rSensorToBone[k]
			val off = k * 9
			for (r in 0 until 3) {
				for (c in 0 until 3) {
					dmSlot9[off + r * 3 + c] = rNew[r] *
						rOld9[c] +
						rNew[3 + r] *
						rOld9[3 + c] +
						rNew[6 + r] *
						rOld9[6 + c]
				}
			}
			val tr = dmSlot9[off + 0] + dmSlot9[off + 4] + dmSlot9[off + 8]
			val trVal = (0.5 * (tr - 1.0)).coerceIn(-1.0, 1.0)
			dmDeg[k] = acos(trVal) * IkDefaults.RAD_TO_DEG
		}
	}

	val uAnatAll = OnlineTrackerPositionEstimator.buildAnatColdPriors(
		upperChestLen = bonesOut[BONE_UPPER_CHEST],
		chestLen = bonesOut[BONE_CHEST],
		waistLen = bonesOut[BONE_WAIST],
		hipLen = bonesOut[BONE_HIP],
		upperLegLen = bonesOut[BONE_UPPER_LEG],
		lowerLegLen = bonesOut[BONE_LOWER_LEG],
		upperArmLen = bonesOut[BONE_UPPER_ARM],
		hipsWidth = bonesOut[BONE_HIPS_WIDTH],
		shouldersWidth = bonesOut[BONE_SHOULDERS_WIDTH],
	)

	val edgeData = buildRaoEdgeNormalEqs(ctx, stage3)
	var verifiedMask = 0
	var shiftedMask = 0
	for (ed in OnlineTrackerPositionEstimator.ALL_EDGES) {
		val flag = classifySingleEdgeStrapFit(
			ctx = ctx,
			ed = ed,
			rec = edgeData[ed.index],
			bonesOut = bonesOut,
			uAnatAll = uAnatAll,
			strapWarmStart = strapWarmStart,
			rawSlotForCanonical = rawSlotForCanonical,
			mountConfident = mountConfident,
			priorArr = priorArr,
			effPriorMask = effPriorMask,
			useTransport = useTransport,
			dmSlot9 = dmSlot9,
			dmDeg = dmDeg,
			sgOut = sgOut,
			mcgOut = mcgOut,
			statusCode = statusCode,
			dEffArr = dEffArr,
			relRmsPriorArr = relRmsPriorArr,
			relRmsMapArr = relRmsMapArr,
			duMaxArr = duMaxArr,
			t2ScoreArr = t2ScoreArr,
			t2CritArr = t2CritArr,
			uResolved = uResolved,
		)
		if (flag == 1) {
			verifiedMask = verifiedMask or (1 shl ed.index)
		} else if (flag == 2) {
			shiftedMask = shiftedMask or (1 shl ed.index)
		}
	}

	return StrapPriorFitReport(
		statusCode = statusCode,
		strapGamma = sgOut,
		minCompGamma = mcgOut,
		dEff = dEffArr,
		relRmsPrior = relRmsPriorArr,
		relRmsMap = relRmsMapArr,
		duMaxM = duMaxArr,
		t2Score = t2ScoreArr,
		t2Crit = t2CritArr,
		verifiedMask = verifiedMask,
		shiftedMask = shiftedMask,
		uResolved = uResolved,
	)
}

// Exogenous 1-step dispersion-corrected Kalman floor tie-in gated by Tukey Biweight (z_c = 2.5).
// Reuses Stage 4's already-computed sandwich covariance Sigma_disp = P_BB^-1 (H_dataDisp_BB + H_prior_BB) P_BB^-1
// with zero extra LM solve, zero step cliffs (|dg/dz| <= 1.000), and zero mutation of floor-free diagnostics.
internal fun UnifiedCalibrationSolver.computeFloorTieInState(
	ctx: MapSolveContext,
	lap: LaplaceState,
	zFloorRaw: Double,
): FloorTieInState {
	val hStandM = ctx.stand.yStandHmd - ctx.yFloorHint
	if (ctx.config.fixedBoneLengths || !ctx.solveBones || hStandM !in 0.80..2.30 || zFloorRaw >= 2.5 || !lap.okLPostBB) {
		return FloorTieInState(0.0, DoubleArray(0), 0.0, false)
	}
	val uZ = zFloorRaw / 2.5
	val om = 1.0 - uZ * uZ
	val alphaFl = om * om
	if (alphaFl <= 1e-6) return FloorTieInState(0.0, DoubleArray(0), 0.0, false)
	val pB = lap.pB
	val subFl = ctx.layout.paramToSubIdx[ctx.layout.idxFloor]
	if (subFl !in 0 until pB) return FloorTieInState(0.0, DoubleArray(0), 0.0, false)
	val eFl = DoubleArray(pB)
	eFl[subFl] = 1.0
	val uNaive = DoubleArray(pB)
	if (!IkMath.solveFromCholeskyInPlace(pB, lap.lPostBB, eFl, uNaive)) {
		return FloorTieInState(0.0, DoubleArray(0), 0.0, false)
	}
	val mB = DoubleArray(pB)
	for (a in 0 until pB) {
		var s = 0.0
		val aOff = a * pB
		for (c in 0 until pB) {
			s += (lap.hDataDispBB[aOff + c] + lap.hPriorBB[aOff + c]) * uNaive[c]
		}
		mB[a] = s
	}
	val uDisp = DoubleArray(pB)
	if (!IkMath.solveFromCholeskyInPlace(pB, lap.lPostBB, mB, uDisp)) {
		return FloorTieInState(0.0, DoubleArray(0), 0.0, false)
	}
	val vDisp = uDisp[subFl]
	if (!vDisp.isFinite() || vDisp <= 1e-12) {
		return FloorTieInState(0.0, DoubleArray(0), 0.0, false)
	}
	return FloorTieInState(alphaFl, uDisp, vDisp, true)
}

internal fun UnifiedCalibrationSolver.populateSolvedBones(
	ctx: MapSolveContext,
	xOpt: DoubleArray,
	gLl: Double,
	lap: LaplaceState,
	floorTie: FloorTieInState,
	bonesOut: DoubleArray,
	bonesSigma: DoubleArray,
	bonesGamma: DoubleArray,
) {
	if (ctx.config.fixedBoneLengths) {
		for (j in 0 until NUM_BONES) {
			bonesOut[j] = ctx.config.initialBoneLengthsM.getOrElse(j) { 0.0 }
			bonesSigma[j] = 0.0
			bonesGamma[j] = 1.0
		}
		return
	}
	val lHead = xOpt[0]
	val lNeck = xOpt[1]
	val lSp = xOpt[2]
	val dSpl = xOpt[3]
	val lHip = xOpt[4]
	val wHip = xOpt[5]
	val lTh = xOpt[6]
	val lTi = xOpt[7]
	val hAnk = xOpt[8]
	val wSh = xOpt[9]
	val dSh = xOpt[10]
	val lUa = xOpt[11]
	val lLa = xOpt[12]

	val lChTot = 0.6154 * lSp + dSpl
	val initUch = ctx.config.initialBoneLengthsM.getOrElse(BONE_UPPER_CHEST) { 0.0 }
	val initCh = ctx.config.initialBoneLengthsM.getOrElse(BONE_CHEST) { 0.0 }
	val initChSum = initUch + initCh
	val uchRatio = if (initUch.isFinite() && initCh.isFinite() && initChSum > 1e-4) {
		(initUch / initChSum).coerceIn(0.15, 0.85)
	} else {
		0.5
	}
	val chRatio = 1.0 - uchRatio
	bonesOut[BONE_HEAD] = lHead
	bonesOut[BONE_NECK] = lNeck
	bonesOut[BONE_UPPER_CHEST] = uchRatio * lChTot
	bonesOut[BONE_CHEST] = chRatio * lChTot
	bonesOut[BONE_WAIST] = 0.3846 * lSp - dSpl
	bonesOut[BONE_HIP] = lHip
	bonesOut[BONE_UPPER_LEG] = lTh
	bonesOut[BONE_LOWER_LEG] = lTi + hAnk
	bonesOut[BONE_HIPS_WIDTH] = wHip
	bonesOut[BONE_SHOULDERS_WIDTH] = wSh
	bonesOut[BONE_SHOULDERS_DISTANCE] = dSh
	bonesOut[BONE_UPPER_ARM] = lUa
	bonesOut[BONE_LOWER_ARM] = lLa

	val qv = DoubleArray(ctx.pDim)
	val unitBonePairs = intArrayOf(
		BONE_HEAD, 0,
		BONE_NECK, 1,
		BONE_HIP, 4,
		BONE_UPPER_LEG, 6,
		BONE_HIPS_WIDTH, 5,
		BONE_SHOULDERS_WIDTH, 9,
		BONE_SHOULDERS_DISTANCE, 10,
		BONE_UPPER_ARM, 11,
		BONE_LOWER_ARM, 12,
	)
	var uIdx = 0
	while (uIdx < unitBonePairs.size) {
		val boneIdx = unitBonePairs[uIdx]
		val pIdx = unitBonePairs[uIdx + 1]
		qv.fill(0.0)
		qv[pIdx] = 1.0
		val boneFloorTie = if (pIdx <= 8) floorTie else null
		val (s, g) = queryLaplaceObs(lap, solveBones = true, qv, condOnHeight = true, ctx.zPost, ctx.zPrior, floorTie = boneFloorTie)
		bonesSigma[boneIdx] = s
		bonesGamma[boneIdx] = g
		uIdx += 2
	}

	qv.fill(0.0)
	qv[2] = uchRatio * 0.6154
	qv[3] = uchRatio
	val (sUch, gUch) = queryLaplaceObs(lap, solveBones = true, qv, condOnHeight = true, ctx.zPost, ctx.zPrior, floorTie = floorTie)
	bonesSigma[BONE_UPPER_CHEST] = sUch
	bonesGamma[BONE_UPPER_CHEST] = gUch

	qv.fill(0.0)
	qv[2] = chRatio * 0.6154
	qv[3] = chRatio
	val (sCh, gCh) = queryLaplaceObs(lap, solveBones = true, qv, condOnHeight = true, ctx.zPost, ctx.zPrior, floorTie = floorTie)
	bonesSigma[BONE_CHEST] = sCh
	bonesGamma[BONE_CHEST] = gCh

	qv.fill(0.0)
	qv[2] = 0.3846
	qv[3] = -1.0
	val (sWa, gWa) = queryLaplaceObs(lap, solveBones = true, qv, condOnHeight = true, ctx.zPost, ctx.zPrior, floorTie = floorTie)
	bonesSigma[BONE_WAIST] = sWa
	bonesGamma[BONE_WAIST] = gWa

	qv.fill(0.0)
	qv[7] = 1.0
	qv[8] = 1.0
	val (sLl, _) = queryLaplaceObs(lap, solveBones = true, qv, condOnHeight = true, ctx.zPost, ctx.zPrior, floorTie = floorTie)
	bonesSigma[BONE_LOWER_LEG] = sLl
	bonesGamma[BONE_LOWER_LEG] = gLl
}

// Convex exogenous standing-height fallback strictly for whole-stature unobservable captures
// (e.g. StandOnly / zero-motion aborts where neither thighs/shins nor spine observe stature).
// Strictly 0.0 on all excited captures and on shallow-bend captures where thighs observe stature.
internal fun UnifiedCalibrationSolver.applyConvexStandHeightFallback(
	ctx: MapSolveContext,
	eyeHeightM: Double,
	eyeGam: Double,
	yFloorRawSig: Double,
	bonesOut: DoubleArray,
	bonesGamma: DoubleArray,
): Double {
	if (ctx.config.fixedBoneLengths) return eyeHeightM
	val gUl = bonesGamma[BONE_UPPER_LEG]
	val gLl = bonesGamma[BONE_LOWER_LEG]
	val uGam = ((0.35 - eyeGam) / 0.25).coerceIn(0.0, 1.0)
	val uSig = ((yFloorRawSig - 0.09) / 0.08).coerceIn(0.0, 1.0)
	val uLeg = ((0.30 - max(gUl, gLl)) / 0.20).coerceIn(0.0, 1.0)
	val sGam = uGam * uGam * (3.0 - 2.0 * uGam)
	val sSig = uSig * uSig * (3.0 - 2.0 * uSig)
	val sLeg = uLeg * uLeg * (3.0 - 2.0 * uLeg)
	val wUnobs = sSig * max(sGam, sLeg)
	val hStandM = ctx.stand.yStandHmd - ctx.yFloorHint
	if (wUnobs <= 1e-4 || hStandM !in 1.00..2.25) return eyeHeightM
	val hTarget = eyeHeightM + wUnobs * (hStandM - eyeHeightM)
	val scaleH = (hTarget / max(eyeHeightM, 0.80)).coerceIn(0.75, 1.35)
	val scaleBones = intArrayOf(
		BONE_NECK,
		BONE_UPPER_CHEST,
		BONE_CHEST,
		BONE_WAIST,
		BONE_HIP,
		BONE_UPPER_LEG,
		BONE_LOWER_LEG,
		BONE_HIPS_WIDTH,
		BONE_SHOULDERS_DISTANCE,
		BONE_UPPER_ARM,
		BONE_LOWER_ARM,
	)
	for (bi in scaleBones) bonesOut[bi] *= scaleH
	if (!ctx.calibratedWShM.isFinite()) bonesOut[BONE_SHOULDERS_WIDTH] *= scaleH
	return bonesOut[BONE_NECK] +
		bonesOut[BONE_UPPER_CHEST] +
		bonesOut[BONE_CHEST] +
		bonesOut[BONE_WAIST] +
		bonesOut[BONE_HIP] +
		bonesOut[BONE_UPPER_LEG] +
		bonesOut[BONE_LOWER_LEG]
}

internal fun UnifiedCalibrationSolver.assembleMapSolveOutput(
	ctx: MapSolveContext,
	stage3: Stage3Result,
	gLl: Double,
	lap: LaplaceState,
	minCompGammaOut: DoubleArray? = null,
): MapSolveOutput {
	val layout = ctx.layout
	val xOpt = stage3.xOpt

	// Compute chi2PerDof from weighted floor-free residuals left in ctx.r0 by computeLaplacePrecision
	var sumDataSq = 0.0
	for (i in 0 until ctx.nData) sumDataSq += ctx.r0[i] * ctx.r0[i]
	val dof = max(1, ctx.nData - ctx.pDim).toDouble()
	val chi2PerDof = sumDataSq / dof

	// Unweighted residuals for foot-slide & arm-RMS diagnostics (leaves ctx.r0 intact)
	evalResiduals(
		ctx,
		xOpt,
		dataWeights = null,
		chainMask = BIT_ALL,
		outRes = ctx.rTrial,
	)
	val footSlideNewCm = computeFootSlideCm(
		ctx.rTrial,
		ctx.rLayout,
		ctx.mL,
		ctx.hasLegL,
		ctx.hasLegR,
		ctx.hasFootL,
		ctx.hasFootR,
		ctx.r2Fac,
	)
	val armRmsCm = computeArmRmsCm(ctx.rTrial, ctx.rLayout, ctx.activeArms, ctx.sqrtWArms, ctx.invSigArmDist)
	val armBentElbowOk = computeArmBentElbowOk(ctx, xOpt)

	// Frozen 100% shift-invariant floor-free statistics for mismatch detection and exogenous Tukey gate
	val qFl = DoubleArray(ctx.pDim)
	qFl[layout.idxFloor] = 1.0
	val (yFloorRawSig, _) = queryLaplaceObs(lap, ctx.solveBones, qFl, condOnHeight = false, ctx.zPost, ctx.zPrior)
	val rFl = stage3.rawFloorOffsetM
	val zFloor = abs(rFl) / max(yFloorRawSig, 1e-4)
	val floorTie = computeFloorTieInState(ctx, lap, zFloor)
	val xPost = if (floorTie.active) {
		val xp = xOpt.copyOf()
		val scale = floorTie.alphaFl * rFl / floorTie.vDisp
		for (j in 0..8) {
			val subJ = layout.paramToSubIdx[j]
			if (subJ in 0 until lap.pB) {
				xp[j] = (xOpt[j] - scale * floorTie.uDisp[subJ]).coerceIn(ctx.lb[j], ctx.ub[j])
			}
		}
		xp[layout.idxFloor] = xOpt[layout.idxFloor] - floorTie.alphaFl * rFl
		xp
	} else {
		xOpt
	}

	val bonesOut = DoubleArray(NUM_BONES)
	val bonesSigma = DoubleArray(NUM_BONES)
	val bonesGamma = DoubleArray(NUM_BONES)
	populateSolvedBones(ctx, xPost, gLl, lap, floorTie, bonesOut, bonesSigma, bonesGamma)

	val eyeHeightRawM = bonesOut[BONE_NECK] +
		bonesOut[BONE_UPPER_CHEST] +
		bonesOut[BONE_CHEST] +
		bonesOut[BONE_WAIST] +
		bonesOut[BONE_HIP] +
		bonesOut[BONE_UPPER_LEG] +
		bonesOut[BONE_LOWER_LEG]
	val (eyeSig, eyeGam) = if (!ctx.config.fixedBoneLengths) {
		queryLaplaceObs(lap, solveBones = true, lap.gEye, condOnHeight = false, ctx.zPost, ctx.zPrior, floorTie = floorTie)
	} else {
		0.0 to 1.0
	}

	val yFloorSig = if (floorTie.active) {
		queryLaplaceObs(lap, ctx.solveBones, qFl, condOnHeight = false, ctx.zPost, ctx.zPrior, floorTie = floorTie).first
	} else {
		yFloorRawSig
	}
	val yFloorHat = xPost[layout.idxFloor]
	val eyeHeightM = applyConvexStandHeightFallback(
		ctx = ctx,
		eyeHeightM = eyeHeightRawM,
		eyeGam = eyeGam,
		yFloorRawSig = yFloorRawSig,
		bonesOut = bonesOut,
		bonesGamma = bonesGamma,
	)

	val phiWorld = DoubleArray(MAX_BODY_SLOTS)
	val stanceDy = DoubleArray(MAX_BODY_SLOTS)
	val slouchXZ = DoubleArray(MAX_BODY_SLOTS * 2)
	val endDrift = DoubleArray(MAX_BODY_SLOTS)
	val mountSigmaDeg = DoubleArray(MAX_BODY_SLOTS) { 180.0 }
	val mountGamma = DoubleArray(MAX_BODY_SLOTS)
	val qSlot = DoubleArray(ctx.pDim)
	val refMountRad = 35.0 * IkDefaults.DEG_TO_RAD
	val varRefMount = refMountRad * refMountRad
	for (i in 0 until ctx.k) {
		val slot = ctx.activeSlots[i]
		phiWorld[slot] = IkMath.wrapRad(xOpt[layout.phiStart + i])
		stanceDy[slot] = IkMath.wrapRad(xOpt[layout.dyStart + i])
		slouchXZ[slot * 2 + 0] = xOpt[layout.dxzStart + 2 * i]
		slouchXZ[slot * 2 + 1] = xOpt[layout.dxzStart + 2 * i + 1]
		val dsi = layout.driftSlotIndex[i]
		if (dsi >= 0 && layout.enableDrift && ctx.nFreeK > 0) {
			ctx.fullDriftC.fill(0.0)
			val base = layout.driftStart + dsi * ctx.nFreeK
			for (c in 0 until ctx.nFreeK) ctx.fullDriftC[ctx.freeCols[c]] = xOpt[base + c]
			var edVal = ctx.fullDriftC[layout.nKnots - 1]
			if (!edVal.isFinite()) {
				edVal = 0.0
			} else {
				var anyBreak = false
				for (bk in ctx.driftIsBreak) {
					if (bk) {
						anyBreak = true
						break
					}
				}
				if (!anyBreak) {
					val dtEnd = abs(layout.knotT[layout.nKnots - 1] - layout.knotT[layout.fixedKnotIdx])
					val useTightArmBound = ctx.config.fixedBoneLengths && (slot == SLOT_L_UA || slot == SLOT_R_UA)
					val limEnd = maxPhysicalDriftRad(dtEnd, useTightArmBound)
					edVal = edVal.coerceIn(-limEnd, limEnd)
				}
			}
			endDrift[slot] = edVal
		}
		// Gauge-invariant sensor-to-bone mounting azimuth alphaMount = psi0 + dy_i - phi_i
		// Compare posterior variance against operational 35 deg reference scale (never 143 deg stabilizer).
		qSlot.fill(0.0)
		qSlot[layout.phiStart + i] = 1.0
		qSlot[layout.idxPsi0] = -1.0
		qSlot[layout.dyStart + i] = -1.0
		val (sigPhi, _) = queryLaplaceObs(lap, ctx.solveBones, qSlot, condOnHeight = false, ctx.zPost, ctx.zPrior)
		val varPhi = sigPhi * sigPhi
		mountSigmaDeg[slot] = sigPhi * IkDefaults.RAD_TO_DEG
		mountGamma[slot] = (1.0 - min(varPhi, varRefMount) / varRefMount).coerceIn(0.0, 1.0)
	}
	applySubtreeZ2AmbiguityCheck(ctx, xOpt, chi2PerDof, mountSigmaDeg, mountGamma)

	val strapGamma = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS)
	val strapWarmStart = buildStrapWarmStart(ctx, xOpt, bonesOut, lap, strapGamma, minCompGammaOut)

	return MapSolveOutput(
		bones13 = bonesOut,
		bonesSigma13 = bonesSigma,
		bonesGamma13 = bonesGamma,
		eyeHeightM = eyeHeightM,
		eyeHeightSigmaM = eyeSig,
		eyeHeightGamma = eyeGam,
		yFloorM = yFloorHat,
		rawFloorOffsetM = stage3.rawFloorOffsetM,
		yFloorSigmaM = yFloorSig,
		yFloorRawSigmaM = yFloorRawSig,
		zFloor = zFloor,
		floorBranch = stage3.floorBranch,
		w6t = xOpt[layout.idxW6t],
		psiBody0 = IkMath.wrapRad(xOpt[layout.idxPsi0]),
		phiWorld = phiWorld,
		stanceDy = stanceDy,
		slouchXZ = slouchXZ,
		endDrift = endDrift,
		mountSigmaDeg = mountSigmaDeg,
		mountGamma = mountGamma,
		strapWarmStart = strapWarmStart,
		strapGamma = strapGamma,
		footSlideOldCm = stage3.footSlideOldCm,
		footSlideNewCm = footSlideNewCm,
		armRmsCm = armRmsCm,
		armBentElbowOk = armBentElbowOk,
		chi2PerDof = chi2PerDof,
		lmIterations = ctx.totalLmIters,
	)
}

internal fun UnifiedCalibrationSolver.solveUnifiedMapInternal(
	activeSlots: IntArray,
	slotIsImu: BooleanArray,
	slotHasAccel: BooleanArray,
	quarantined: BooleanArray,
	quarantinedMask: Int,
	durSec: Double,
	tStartSec: Double,
	tEndSec: Double,
	spliceBreakTimes: DoubleArray,
	stand: StandAnchorResult,
	coresets: ChainCoresets,
	s1Init: S1InitResult,
	config: SolveConfig,
	torsoYawTravelDeg: Double = 0.0,
): UnifiedMapInternalBundle {
	val ctx = buildMapSolveContext(
		activeSlots = activeSlots,
		slotIsImu = slotIsImu,
		slotHasAccel = slotHasAccel,
		quarantined = quarantined,
		quarantinedMask = quarantinedMask,
		durSec = durSec,
		tStartSec = tStartSec,
		tEndSec = tEndSec,
		spliceBreakTimes = spliceBreakTimes,
		stand = stand,
		coresets = coresets,
		s1Init = s1Init,
		config = config,
		torsoYawTravelDeg = torsoYawTravelDeg,
	)
	val stage3 = runStage3FloorFree(ctx)
	updateFrozenWeights(ctx, stage3.xOpt, updateR3Roll = true)
	val lap = computeLaplacePrecision(
		ctx = ctx,
		xEval = stage3.xOpt,
		wIrlsEval = stage3.wIrlsOpt,
		factorEyeCond = true,
	)
	val gLl = computeLowerLegObsFromLaplace(ctx, lap)
	val minCompGamma = DoubleArray(IkDefaults.TOTAL_EDGE_SLOTS)
	val mapOut = assembleMapSolveOutput(ctx, stage3, gLl, lap, minCompGammaOut = minCompGamma)
	return UnifiedMapInternalBundle(ctx, stage3, lap, mapOut, minCompGamma)
}

internal fun UnifiedCalibrationSolver.solveUnifiedMap(
	activeSlots: IntArray,
	slotIsImu: BooleanArray,
	slotHasAccel: BooleanArray,
	quarantined: BooleanArray,
	quarantinedMask: Int,
	durSec: Double,
	tStartSec: Double,
	tEndSec: Double,
	spliceBreakTimes: DoubleArray,
	stand: StandAnchorResult,
	coresets: ChainCoresets,
	s1Init: S1InitResult,
	config: SolveConfig,
	torsoYawTravelDeg: Double = 0.0,
): MapSolveOutput = solveUnifiedMapInternal(
	activeSlots = activeSlots,
	slotIsImu = slotIsImu,
	slotHasAccel = slotHasAccel,
	quarantined = quarantined,
	quarantinedMask = quarantinedMask,
	durSec = durSec,
	tStartSec = tStartSec,
	tEndSec = tEndSec,
	spliceBreakTimes = spliceBreakTimes,
	stand = stand,
	coresets = coresets,
	s1Init = s1Init,
	config = config,
	torsoYawTravelDeg = torsoYawTravelDeg,
).mapOut

internal fun UnifiedCalibrationSolver.computeFootSlideCm(
	res: DoubleArray,
	rLayout: ResidualLayout,
	mL: Int,
	hasLegL: Boolean,
	hasLegR: Boolean,
	hasFootL: Boolean,
	hasFootR: Boolean,
	r2Fac: Array<TridiagVarPro>,
): Double {
	if (rLayout.r236Len == 0 || mL == 0) return 0.0
	var ptr = rLayout.r236Start
	var sumSqM2 = 0.0
	var sumW = 0.0
	for (sideI in 0 until 2) {
		val hasLeg = if (sideI == 0) hasLegL else hasLegR
		val hasFoot = if (sideI == 0) hasFootL else hasFootR
		if (!hasLeg) continue
		val fac = r2Fac[sideI]
		for (m in 0 until mL) {
			val rx = res[ptr++]
			val rz = res[ptr++]
			val sl = fac.sqrtLam[m]
			if (sl > 1e-3) {
				// rx = sl * dx, rz = sl * dz -> weight each frame by continuous planted precision lam = sl^2
				// so barely-planted walking steps do not inflate the planted-foot slide RMS.
				sumSqM2 += rx * rx + rz * rz
				sumW += sl * sl
			}
		}
		ptr += max(0, mL - 1) * 2 + mL * 3 + (if (hasFoot) mL * 3 else 0)
	}
	return if (sumW > 1e-9) sqrt(sumSqM2 / sumW) * 100.0 else 0.0
}

internal fun UnifiedCalibrationSolver.computeArmRmsCm(
	res: DoubleArray,
	rLayout: ResidualLayout,
	arms: List<ArmCoresetData>,
	sqrtWArms: Array<DoubleArray>,
	invSigArmDist: DoubleArray,
): Double {
	if (arms.isEmpty() || rLayout.r4Len == 0) return 0.0
	var ptr = rLayout.r4Start
	var sumSq = 0.0
	var cnt = 0
	for (aIdx in arms.indices) {
		val ma = arms[aIdx].m
		val sw = sqrtWArms[aIdx]
		val invSig = invSigArmDist[aIdx]
		for (m in 0 until ma) {
			val v = res[ptr + m]
			val scale = sw[m] * invSig
			if (scale > 1e-4) {
				val d = v / scale
				sumSq += d * d
				cnt++
			}
		}
		ptr += 3 * ma
	}
	return if (cnt > 0) sqrt(sumSq / cnt.toDouble()) * 100.0 else 0.0
}

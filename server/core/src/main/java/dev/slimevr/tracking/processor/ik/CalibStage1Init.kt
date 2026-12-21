package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.GAP_RESET_S
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.MAX_BODY_SLOTS
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.PreprocessedStream
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_CHEST
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_HIP
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_HMD
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_L_FOOT
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_L_SH
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_L_TH
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_R_FOOT
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_R_SH
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_R_TH
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_WAIST
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SolveConfig
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.StandAnchorResult
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

// -----------------------------------------------------------------------
// Stage 1C: Exact Global S^1 Basin Search for phi_i, psi_body0 & FloorDamper
// -----------------------------------------------------------------------

internal class S1InitResult(
	val psiBody0: Double,
	val phiInit: DoubleArray, // MAX_BODY_SLOTS
	val dyInit: DoubleArray, // MAX_BODY_SLOTS
	val lowerDamperGain: DoubleArray, // mLower: zero-phase 1.0 Hz FloorDamper gain in [0.15, 1.0]
)

/**
 * 3-point parabolic sub-grid refinement around a local minimum on `S^1`.
 * Returns `wrapRad(centerRad + delta)` clamped to `[-0.5, +0.5] * dGrid` when curvature is positive.
 */
internal fun refineCircular3Pt(
	centerRad: Double,
	dGrid: Double,
	cPrev: Double,
	cMid: Double,
	cNext: Double,
): Double {
	if (!cPrev.isFinite() || !cMid.isFinite() || !cNext.isFinite()) return centerRad
	val denom = cPrev + cNext - 2.0 * cMid
	if (denom <= 1e-12) return centerRad
	val delta = (0.5 * (cPrev - cNext) / denom).coerceIn(-0.5, 0.5) * dGrid
	return IkMath.wrapRad(centerRad + delta)
}

/**
 * Wrap-safe 3-point circular parabolic polish on a uniform `n`-point `[ -PI, +PI )` grid.
 * Shared with `CalibArmWristInit.kt` to keep Stage 1 `phiInit` and `dyInit` smooth (`< 0.05 deg`).
 */
internal fun refineCircularGridMin(grid: DoubleArray, costs: DoubleArray, bestIdx: Int): Double {
	val n = grid.size
	if (n < 3 || costs.size < n || bestIdx !in 0 until n) {
		return if (bestIdx in 0 until n) grid[bestIdx] else 0.0
	}
	val prev = (bestIdx - 1 + n) % n
	val next = (bestIdx + 1) % n
	return refineCircular3Pt(grid[bestIdx], 2.0 * PI / n.toDouble(), costs[prev], costs[bestIdx], costs[next])
}

/** Alias-safe `out = R_y(phi) * src` (`3x3` row-major) where `(cp, sp) = (cos(phi), sin(phi))`. */
internal fun mulRyLeftMat3(
	cp: Double,
	sp: Double,
	src: DoubleArray,
	srcOff: Int,
	out: DoubleArray,
	outOff: Int = 0,
) {
	for (j in 0 until 3) {
		val a = src[srcOff + j]
		val c = src[srcOff + 6 + j]
		out[outOff + j] = cp * a + sp * c
		out[outOff + 3 + j] = src[srcOff + 3 + j]
		out[outOff + 6 + j] = -sp * a + cp * c
	}
}

/** Alias-safe `out = src * R_y(phi)` (`3x3` row-major) where `(cp, sp) = (cos(phi), sin(phi))`. */
internal fun mulRyRightMat3(
	src: DoubleArray,
	srcOff: Int,
	cp: Double,
	sp: Double,
	out: DoubleArray,
	outOff: Int = 0,
) {
	for (r in 0 until 3) {
		val o = r * 3
		val a = src[srcOff + o]
		val c = src[srcOff + o + 2]
		out[outOff + o] = a * cp - c * sp
		out[outOff + o + 1] = src[srcOff + o + 1]
		out[outOff + o + 2] = a * sp + c * cp
	}
}

/** Rotates column 1 (world up-axis) of each stand-relative `3x3` matrix in `rtArr` by `R_y(phi)`. */
internal fun rotateStandUpTrajectory(rtArr: DoubleArray, mL: Int, phi: Double, out: DoubleArray) {
	val cp = cos(phi)
	val sp = sin(phi)
	for (m in 0 until mL) {
		val u0 = rtArr[m * 9 + 1]
		val u2 = rtArr[m * 9 + 7]
		out[m * 3 + 0] = cp * u0 + sp * u2
		out[m * 3 + 1] = rtArr[m * 9 + 4]
		out[m * 3 + 2] = -sp * u0 + cp * u2
	}
}

private fun fillDefaultUpTrajectory(mL: Int, out: DoubleArray) {
	for (m in 0 until mL) {
		out[m * 3 + 0] = 0.0
		out[m * 3 + 1] = 1.0
		out[m * 3 + 2] = 0.0
	}
}

private fun minMaxPrimitive(arr: DoubleArray, n: Int, outMinMax: DoubleArray) {
	if (n <= 0) {
		outMinMax[0] = 0.0
		outMinMax[1] = 0.0
		return
	}
	var lo = arr[0]
	var hi = arr[0]
	for (i in 1 until n) {
		val v = arr[i]
		if (v < lo) lo = v
		if (v > hi) hi = v
	}
	outMinMax[0] = lo
	outMinMax[1] = hi
}

private class Stage1Context(
	val proc: PreprocessedStream,
	val coresets: ChainCoresets,
	val activeSet: Set<Int>,
	val quarantined: BooleanArray,
	val firstSpliceBreakS1: Double,
	val usePreBreakSvf: Boolean,
	val pNeckL: DoubleArray,
	val aNeckS: DoubleArray,
	val wPlantedAny: DoubleArray,
	val facAny: TridiagVarPro,
) {
	val mL: Int = coresets.mLower
	val mS: Int = coresets.mSvf
	val grid24 = DoubleArray(24) { -PI + 2.0 * PI * it / 24.0 }
	val grid36 = DoubleArray(36) { -PI + 2.0 * PI * it / 36.0 }
	val phiInit = DoubleArray(MAX_BODY_SLOTS)
	val pxBuf = DoubleArray(mL)
	val pzBuf = DoubleArray(mL)
	val cxBuf = DoubleArray(mL)
	val czBuf = DoubleArray(mL)
	val yxBuf = DoubleArray(mL)
	val yzBuf = DoubleArray(mL)
	val pfScratch = PairFitScratch()
	val svfOut = DoubleArray(2)
}

internal fun UnifiedCalibrationSolver.isS1AccelUsable(
	proc: PreprocessedStream,
	coresets: ChainCoresets,
	activeSet: Set<Int>,
	quarantined: BooleanArray,
	k: Int,
): Boolean = k in activeSet && proc.slotIsImu[k] && proc.slotHasAccel[k] && !quarantined[k] && coresets.aSvf[k] != null

private fun selectSvfRows(src: DoubleArray, stride: Int, rows: IntArray, mUse: Int, mS: Int): DoubleArray {
	if (mUse == mS) return src
	val out = DoubleArray(mUse * stride)
	for (i in 0 until mUse) System.arraycopy(src, rows[i] * stride, out, i * stride, stride)
	return out
}

internal fun UnifiedCalibrationSolver.computeSvfRelYaw(
	proc: PreprocessedStream,
	coresets: ChainCoresets,
	activeSet: Set<Int>,
	quarantined: BooleanArray,
	firstSpliceBreakS1: Double,
	usePreBreakSvf: Boolean,
	mS: Int,
	phiInit: DoubleArray,
	pfScratch: PairFitScratch,
	parentK: Int,
	childK: Int,
	outPhiR2: DoubleArray,
) {
	if (!isS1AccelUsable(proc, coresets, activeSet, quarantined, parentK) ||
		!isS1AccelUsable(proc, coresets, activeSet, quarantined, childK) ||
		mS < 6
	) {
		outPhiR2[0] = 0.0
		outPhiR2[1] = 0.0
		return
	}
	val rows = IntArray(mS)
	var mUse = 0
	for (i in 0 until mS) {
		if (usePreBreakSvf && coresets.svfT[i] >= firstSpliceBreakS1) continue
		if (coresets.observed(i, parentK, childK)) rows[mUse++] = i
	}
	if (mUse < 6) {
		outPhiR2[0] = 0.0
		outPhiR2[1] = 0.0
		return
	}
	val ap = selectSvfRows(coresets.aSvf[parentK]!!, 3, rows, mUse, mS)
	val kp = selectSvfRows(coresets.ktSvf[parentK]!!, 9, rows, mUse, mS)
	val ac = selectSvfRows(coresets.aSvf[childK]!!, 3, rows, mUse, mS)
	val kc = selectSvfRows(coresets.ktSvf[childK]!!, 9, rows, mUse, mS)
	val pf = pairAccelFitFast(ap, kp, ac, kc, mUse, nYaw = 18, ridge = 0.05, sc = pfScratch)
	var sp2 = 0.0
	var sc2 = 0.0
	for (i in 0 until mUse * 3) {
		sp2 += ap[i] * ap[i]
		sc2 += ac[i] * ac[i]
	}
	val avgPow = 0.5 * (sp2 + sc2) / mUse.toDouble()
	val r2 = if (avgPow < 0.02) 0.0 else max(0.0, 1.0 - pf.err / (avgPow + 0.01))
	outPhiR2[0] = IkMath.wrapRad(phiInit[parentK] + pf.psi)
	outPhiR2[1] = r2
}

private fun evalHmdToSlotAccS1(
	ctx: Stage1Context,
	aSlot: DoubleArray,
	slot: Int,
	outCAcc: DoubleArray,
	outStats4: DoubleArray,
) {
	val mS = ctx.mS
	val coresets = ctx.coresets
	val aNeckS = ctx.aNeckS
	var sHmd2 = 0.0
	var sSl2 = 0.0
	var mUse = 0
	for (m in 0 until mS) {
		if (!coresets.observed(m, SLOT_HMD, slot) || (ctx.usePreBreakSvf && coresets.svfT[m] >= ctx.firstSpliceBreakS1)) continue
		val o = m * 3
		sHmd2 += aNeckS[o] * aNeckS[o] + aNeckS[o + 1] * aNeckS[o + 1] + aNeckS[o + 2] * aNeckS[o + 2]
		sSl2 += aSlot[o] * aSlot[o] + aSlot[o + 1] * aSlot[o + 1] + aSlot[o + 2] * aSlot[o + 2]
		mUse++
	}
	if (mUse < 6) {
		outCAcc.fill(0.0)
		outStats4[0] = 0.0
		outStats4[1] = 1.0
		outStats4[2] = 0.0
		outStats4[3] = 0.0
		return
	}
	val invM = 1.0 / mUse.toDouble()
	val avgPow = 0.5 * (sHmd2 + sSl2) * invM
	var minAcc = Double.POSITIVE_INFINITY
	var bestG = 0
	for (g in 0 until 36) {
		val cg = cos(ctx.grid36[g])
		val sg = sin(ctx.grid36[g])
		var s = 0.0
		for (m in 0 until mS) {
			if (!coresets.observed(m, SLOT_HMD, slot) || (ctx.usePreBreakSvf && coresets.svfT[m] >= ctx.firstSpliceBreakS1)) continue
			val o = m * 3
			val dx = (cg * aSlot[o] + sg * aSlot[o + 2]) - aNeckS[o]
			val dy = aSlot[o + 1] - aNeckS[o + 1]
			val dz = (-sg * aSlot[o] + cg * aSlot[o + 2]) - aNeckS[o + 2]
			s += dx * dx + dy * dy + dz * dz
		}
		val v = s * invM
		outCAcc[g] = v
		if (v < minAcc) {
			minAcc = v
			bestG = g
		}
	}
	outStats4[0] = if (avgPow < 0.02) 0.0 else max(0.0, 1.0 - minAcc / (avgPow + 0.01))
	outStats4[1] = IkMath.medianSmall(outCAcc, 36) + 1e-6
	outStats4[2] = refineCircularGridMin(ctx.grid36, outCAcc, bestG)
	outStats4[3] = avgPow
}

private fun buildS1VarProFac(mL: Int, w: DoubleArray, qSide: DoubleArray): TridiagVarPro {
	val invSig2 = 1.0 / (0.020 * 0.020)
	val lam = DoubleArray(mL) { w[it] * invSig2 }
	val kap = DoubleArray(max(0, mL - 1)) { 1.0 / max(qSide[it], 1e-8) }
	return TridiagVarPro.factor(lam, kap)
}

private fun UnifiedCalibrationSolver.solveTorsoChildAzimuthS1(
	ctx: Stage1Context,
	childK: Int,
	parK: Int,
	uyParW: DoubleArray,
	uyChW: DoubleArray,
	useFk: Boolean,
	chFkScale: Double,
	selfFkScale: Double,
	wAcc: Double,
) {
	checkCalculation()
	val accStats = DoubleArray(4)
	val phiAcc: Double
	val r2Acc: Double
	if (isS1AccelUsable(ctx.proc, ctx.coresets, ctx.activeSet, ctx.quarantined, parK) &&
		isS1AccelUsable(ctx.proc, ctx.coresets, ctx.activeSet, ctx.quarantined, childK)
	) {
		computeSvfRelYaw(
			ctx.proc, ctx.coresets, ctx.activeSet, ctx.quarantined, ctx.firstSpliceBreakS1,
			ctx.usePreBreakSvf, ctx.mS, ctx.phiInit, ctx.pfScratch, parK, childK, ctx.svfOut,
		)
		phiAcc = ctx.svfOut[0]
		r2Acc = ctx.svfOut[1]
	} else if (isS1AccelUsable(ctx.proc, ctx.coresets, ctx.activeSet, ctx.quarantined, childK) && ctx.mS >= 6) {
		evalHmdToSlotAccS1(ctx, ctx.coresets.aSvf[childK]!!, childK, DoubleArray(36), accStats)
		phiAcc = accStats[2]
		r2Acc = accStats[0]
	} else {
		phiAcc = 0.0
		r2Acc = 0.0
	}

	val mL = ctx.mL
	val rtChild = ctx.coresets.rtLower[childK]!!
	val cOri = DoubleArray(36)
	val cFk = DoubleArray(36)
	val totCost = DoubleArray(36)
	var sumWp = 0.0
	for (m in 0 until mL) sumWp += ctx.wPlantedAny[m]
	val invOriNorm = if (sumWp.isFinite() && sumWp > 1e-9) 1.0 / sumWp else 0.0
	for (g in 0 until 36) {
		val cg = cos(ctx.grid36[g])
		val sg = sin(ctx.grid36[g])
		var sOri = 0.0
		for (m in 0 until mL) {
			val u0 = rtChild[m * 9 + 1]
			val u1 = rtChild[m * 9 + 4]
			val u2 = rtChild[m * 9 + 7]
			val wx = cg * u0 + sg * u2
			val wz = -sg * u0 + cg * u2
			sOri -= (wx * uyParW[m * 3] + u1 * uyParW[m * 3 + 1] + wz * uyParW[m * 3 + 2]) * ctx.wPlantedAny[m]
			if (useFk) {
				ctx.pxBuf[m] = ctx.pNeckL[m * 3 + 0] - chFkScale * uyChW[m * 3 + 0] - selfFkScale * wx
				ctx.pzBuf[m] = ctx.pNeckL[m * 3 + 2] - chFkScale * uyChW[m * 3 + 2] - selfFkScale * wz
			}
		}
		cOri[g] = sOri * invOriNorm
		if (useFk) cFk[g] = ctx.facAny.evalCostXZ(ctx.pxBuf, ctx.pzBuf, ctx.cxBuf, ctx.czBuf, ctx.yxBuf, ctx.yzBuf)
	}

	val mm = DoubleArray(2)
	minMaxPrimitive(cOri, 36, mm)
	val minOri = mm[0]
	val ptpOriRaw = max(0.0, mm[1] - minOri)
	val ptpOri = ptpOriRaw + 1e-6
	// Quadratic physical tilt-energy gate (e0 = 0.05 ~= sin^2(13 deg)):
	// suppresses calm sway noise below zpSVF4 while keeping c_ori dominant on squats/bows.
	val wTiltGate = (ptpOriRaw * ptpOriRaw) / (ptpOriRaw * ptpOriRaw + 0.05 * 0.05)
	minMaxPrimitive(cFk, 36, mm)
	val minFk = mm[0]
	val ptpFk = (mm[1] - minFk) + 1e-6

	var bestG = 0
	var bestVal = Double.POSITIVE_INFINITY
	for (g in 0 until 36) {
		val cFkN = if (useFk) (cFk[g] - minFk) / ptpFk else 0.0
		val tot = (2.2 * wTiltGate) *
			((cOri[g] - minOri) / ptpOri) +
			0.5 *
			cFkN +
			(wAcc * r2Acc) *
			(0.5 * (1.0 - cos(ctx.grid36[g] - phiAcc)))
		totCost[g] = tot
		if (tot < bestVal) {
			bestVal = tot
			bestG = g
		}
	}
	ctx.phiInit[childK] = refineCircularGridMin(ctx.grid36, totCost, bestG)
}

private fun UnifiedCalibrationSolver.initTorsoAzimuthS1(ctx: Stage1Context, lSpN: Double, lHipN: Double): DoubleArray {
	val mL = ctx.mL
	// 1. CHEST phi_CH (FK + HMD->CHEST zpSVF4 gated on avgPow >= 0.02 and R^2)
	checkCalculation()
	if (SLOT_CHEST in ctx.activeSet) {
		val rtCh = ctx.coresets.rtLower[SLOT_CHEST]!!
		val cFk = DoubleArray(36)
		val cAcc = DoubleArray(36)
		val totCost = DoubleArray(36)
		val lenTorso = lSpN + lHipN
		for (g in 0 until 36) {
			val cg = cos(ctx.grid36[g])
			val sg = sin(ctx.grid36[g])
			for (m in 0 until mL) {
				val u0 = rtCh[m * 9 + 1]
				val u2 = rtCh[m * 9 + 7]
				ctx.pxBuf[m] = ctx.pNeckL[m * 3 + 0] - (cg * u0 + sg * u2) * lenTorso
				ctx.pzBuf[m] = ctx.pNeckL[m * 3 + 2] - (-sg * u0 + cg * u2) * lenTorso
			}
			cFk[g] = ctx.facAny.evalCostXZ(ctx.pxBuf, ctx.pzBuf, ctx.cxBuf, ctx.czBuf, ctx.yxBuf, ctx.yzBuf)
		}
		val medFk = IkMath.medianSmall(cFk, 36) + 1e-6
		var medAcc = 1.0
		var wAccCh = 0.0
		if (isS1AccelUsable(ctx.proc, ctx.coresets, ctx.activeSet, ctx.quarantined, SLOT_CHEST) && ctx.mS >= 6) {
			val st = DoubleArray(4)
			evalHmdToSlotAccS1(ctx, ctx.coresets.aSvf[SLOT_CHEST]!!, SLOT_CHEST, cAcc, st)
			medAcc = st[1]
			if (st[3] >= 0.02) wAccCh = 1.0 + 1.5 * st[0]
		}
		var bestG = 0
		var bestVal = Double.POSITIVE_INFINITY
		for (g in 0 until 36) {
			val tot = 1.4 * (cFk[g] / medFk) + wAccCh * (cAcc[g] / medAcc)
			totCost[g] = tot
			if (tot < bestVal) {
				bestVal = tot
				bestG = g
			}
		}
		ctx.phiInit[SLOT_CHEST] = refineCircularGridMin(ctx.grid36, totCost, bestG)
	}

	val uyChW = DoubleArray(mL * 3)
	if (SLOT_CHEST in ctx.activeSet) {
		rotateStandUpTrajectory(ctx.coresets.rtLower[SLOT_CHEST]!!, mL, ctx.phiInit[SLOT_CHEST], uyChW)
	} else {
		fillDefaultUpTrajectory(mL, uyChW)
	}

	// 2. WAIST phi_WA
	if (SLOT_WAIST in ctx.activeSet) {
		solveTorsoChildAzimuthS1(ctx, SLOT_WAIST, SLOT_CHEST, uyChW, uyChW, true, 0.615 * lSpN, 0.385 * lSpN + lHipN, 1.5)
	}

	// 3. HIP phi_HIP
	if (SLOT_HIP in ctx.activeSet) {
		val hasWaist = SLOT_WAIST in ctx.activeSet
		val parK = if (hasWaist) SLOT_WAIST else SLOT_CHEST
		val uyParW = if (hasWaist) {
			DoubleArray(mL * 3).also { rotateStandUpTrajectory(ctx.coresets.rtLower[SLOT_WAIST]!!, mL, ctx.phiInit[SLOT_WAIST], it) }
		} else {
			uyChW
		}
		solveTorsoChildAzimuthS1(ctx, SLOT_HIP, parK, uyParW, uyChW, !hasWaist, 0.72 * lSpN, 0.28 * lSpN + lHipN, 2.0)
	}
	return uyChW
}

private fun UnifiedCalibrationSolver.initLegsAzimuthS1(
	ctx: Stage1Context,
	pHipLX: DoubleArray,
	pHipLZ: DoubleArray,
	lThN: Double,
	lTiN: Double,
) {
	val mL = ctx.mL
	val legThSlots = intArrayOf(SLOT_L_TH, SLOT_R_TH)
	val legShSlots = intArrayOf(SLOT_L_SH, SLOT_R_SH)
	val vThX = Array(24) { DoubleArray(mL) }
	val vThZ = Array(24) { DoubleArray(mL) }
	val vShX = Array(24) { DoubleArray(mL) }
	val vShZ = Array(24) { DoubleArray(mL) }
	val costFk2d = DoubleArray(24 * 24)
	val tot2d = DoubleArray(24 * 24)
	val dGrid24 = 2.0 * PI / 24.0

	for (sideIdx in 0 until 2) {
		checkCalculation()
		val thK = legThSlots[sideIdx]
		val shK = legShSlots[sideIdx]
		if (thK !in ctx.activeSet || shK !in ctx.activeSet) continue
		val spSide = if (sideIdx == 0) ctx.coresets.lowerSpL else ctx.coresets.lowerSpR
		val qSide = if (sideIdx == 0) ctx.coresets.footQL else ctx.coresets.footQR
		val wSide = DoubleArray(mL) { ctx.coresets.lowerW[it] * spSide[it] }
		var sumWSide = 0.0
		for (m in 0 until mL) sumWSide += wSide[m]
		val denomSide = sumWSide * lThN * lTiN
		val invDotDenomSide = if (sumWSide.isFinite() && sumWSide > 1e-9 && denomSide > 1e-12) 1.0 / denomSide else 0.0
		val facSide = buildS1VarProFac(mL, wSide, qSide)
		val rtTh = ctx.coresets.rtLower[thK]!!
		val rtSh = ctx.coresets.rtLower[shK]!!
		for (g in 0 until 24) {
			val cg = cos(ctx.grid24[g])
			val sg = sin(ctx.grid24[g])
			val tx = vThX[g]
			val tz = vThZ[g]
			val sx = vShX[g]
			val sz = vShZ[g]
			for (m in 0 until mL) {
				val tu0 = rtTh[m * 9 + 1]
				val tu2 = rtTh[m * 9 + 7]
				tx[m] = (cg * tu0 + sg * tu2) * (-lThN)
				tz[m] = (-sg * tu0 + cg * tu2) * (-lThN)
				val su0 = rtSh[m * 9 + 1]
				val su2 = rtSh[m * 9 + 7]
				sx[m] = (cg * su0 + sg * su2) * (-lTiN)
				sz[m] = (-sg * su0 + cg * su2) * (-lTiN)
			}
		}
		var minFk = Double.POSITIVE_INFINITY
		for (gTh in 0 until 24) {
			checkCalculation()
			val tx = vThX[gTh]
			val tz = vThZ[gTh]
			for (gSh in 0 until 24) {
				val sx = vShX[gSh]
				val sz = vShZ[gSh]
				for (m in 0 until mL) {
					ctx.pxBuf[m] = pHipLX[m] + tx[m] + sx[m]
					ctx.pzBuf[m] = pHipLZ[m] + tz[m] + sz[m]
				}
				val cVal = facSide.evalCostXZ(ctx.pxBuf, ctx.pzBuf, ctx.cxBuf, ctx.czBuf, ctx.yxBuf, ctx.yzBuf)
				costFk2d[gTh * 24 + gSh] = cVal
				if (cVal < minFk) minFk = cVal
			}
		}
		val denomFk = (IkMath.medianSmall(costFk2d, 576) - minFk) + 1e-6

		val phiThAcc: Double
		val r2Ht: Double
		if (SLOT_HIP in ctx.activeSet) {
			computeSvfRelYaw(
				ctx.proc, ctx.coresets, ctx.activeSet, ctx.quarantined, ctx.firstSpliceBreakS1,
				ctx.usePreBreakSvf, ctx.mS, ctx.phiInit, ctx.pfScratch, SLOT_HIP, thK, ctx.svfOut,
			)
			phiThAcc = ctx.svfOut[0]
			r2Ht = ctx.svfOut[1]
		} else {
			phiThAcc = 0.0
			r2Ht = 0.0
		}
		computeSvfRelYaw(
			ctx.proc, ctx.coresets, ctx.activeSet, ctx.quarantined, ctx.firstSpliceBreakS1,
			ctx.usePreBreakSvf, ctx.mS, ctx.phiInit, ctx.pfScratch, thK, shK, ctx.svfOut,
		)
		val psiTs = IkMath.wrapRad(ctx.svfOut[0] - ctx.phiInit[thK])
		val r2Ts = ctx.svfOut[1]

		var bestGTh = 0
		var bestGSh = 0
		var bestTot = Double.POSITIVE_INFINITY
		for (gTh in 0 until 24) {
			checkCalculation()
			val tx = vThX[gTh]
			val tz = vThZ[gTh]
			val cAccTh = 0.5 * (1.0 - cos(ctx.grid24[gTh] - phiThAcc))
			for (gSh in 0 until 24) {
				val sx = vShX[gSh]
				val sz = vShZ[gSh]
				var dotSum = 0.0
				for (m in 0 until mL) dotSum += (tx[m] * sx[m] + tz[m] * sz[m]) * wSide[m]
				val cFkN = (costFk2d[gTh * 24 + gSh] - minFk) / denomFk
				val cAccTs = 0.5 * (1.0 - cos((ctx.grid24[gSh] - ctx.grid24[gTh]) - psiTs))
				val cKneeSign = max(0.0, dotSum * invDotDenomSide) * 3.0
				val tot = 2.0 * cFkN + (1.2 * r2Ht) * cAccTh + (1.2 * r2Ts) * cAccTs + cKneeSign
				tot2d[gTh * 24 + gSh] = tot
				if (tot < bestTot) {
					bestTot = tot
					bestGTh = gTh
					bestGSh = gSh
				}
			}
		}
		val cMid = tot2d[bestGTh * 24 + bestGSh]
		val prevTh = (bestGTh - 1 + 24) % 24
		val nextTh = (bestGTh + 1) % 24
		val prevSh = (bestGSh - 1 + 24) % 24
		val nextSh = (bestGSh + 1) % 24
		ctx.phiInit[thK] = refineCircular3Pt(ctx.grid24[bestGTh], dGrid24, tot2d[prevTh * 24 + bestGSh], cMid, tot2d[nextTh * 24 + bestGSh])
		ctx.phiInit[shK] = refineCircular3Pt(ctx.grid24[bestGSh], dGrid24, tot2d[bestGTh * 24 + prevSh], cMid, tot2d[bestGTh * 24 + nextSh])
	}
}

private fun UnifiedCalibrationSolver.initFeetAzimuthS1(ctx: Stage1Context) {
	val mL = ctx.mL
	val footShSlots = intArrayOf(SLOT_L_SH, SLOT_R_SH)
	val footFtSlots = intArrayOf(SLOT_L_FOOT, SLOT_R_FOOT)
	val cAngAlign = DoubleArray(36)
	val totCost = DoubleArray(36)
	val mm = DoubleArray(2)
	for (sideIdx in 0 until 2) {
		checkCalculation()
		val shK = footShSlots[sideIdx]
		val ftK = footFtSlots[sideIdx]
		if (ftK !in ctx.activeSet) continue
		if (shK !in ctx.activeSet) {
			ctx.phiInit[ftK] = 0.0
			continue
		}
		computeSvfRelYaw(
			ctx.proc, ctx.coresets, ctx.activeSet, ctx.quarantined, ctx.firstSpliceBreakS1,
			ctx.usePreBreakSvf, ctx.mS, ctx.phiInit, ctx.pfScratch, shK, ftK, ctx.svfOut,
		)
		val phiFtAcc = ctx.svfOut[0]
		val r2Ft = ctx.svfOut[1]
		val wSh = ctx.coresets.wLower[shK]!!
		val wFt = ctx.coresets.wLower[ftK]!!
		val cpSh = cos(ctx.phiInit[shK])
		val spSh = sin(ctx.phiInit[shK])
		for (g in 0 until 36) {
			val cg = cos(ctx.grid36[g])
			val sg = sin(ctx.grid36[g])
			var dotW = 0.0
			for (m in 0 until mL) {
				val o = m * 3
				val shx = cpSh * wSh[o] + spSh * wSh[o + 2]
				val shz = -spSh * wSh[o] + cpSh * wSh[o + 2]
				val ftx = cg * wFt[o] + sg * wFt[o + 2]
				val ftz = -sg * wFt[o] + cg * wFt[o + 2]
				dotW -= (shx * ftx + shz * ftz) * ctx.coresets.lowerW[m]
			}
			cAngAlign[g] = dotW
		}
		minMaxPrimitive(cAngAlign, 36, mm)
		val minA = mm[0]
		val ptpA = (mm[1] - minA) + 1e-6
		var bestG = 0
		var bestV = Double.POSITIVE_INFINITY
		for (g in 0 until 36) {
			val tot = ((cAngAlign[g] - minA) / ptpA) + (2.0 * r2Ft) * (0.5 * (1.0 - cos(ctx.grid36[g] - phiFtAcc)))
			totCost[g] = tot
			if (tot < bestV) {
				bestV = tot
				bestG = g
			}
		}
		ctx.phiInit[ftK] = refineCircularGridMin(ctx.grid36, totCost, bestG)
	}
}

internal fun UnifiedCalibrationSolver.globalS1AzimuthInit(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	coresets: ChainCoresets,
	quarantined: BooleanArray,
	config: SolveConfig,
	zpScratch: ZpFilterScratch? = null,
): S1InitResult {
	val activeSet = proc.activeSlots.toSet()
	val mL = coresets.mLower
	val mS = coresets.mSvf
	// Floor-shift-invariant nominal stature (1.62 m) so Stage 1 init and FloorDamper never depend
	// on raw yStandHmd or potentially wrong/default initial skeleton proportions.
	val hNom = 1.62
	val lNeckN = 0.055 * hNom
	val lHeadN = 0.11
	val lSpN = 0.365 * hNom
	val lHipN = 0.04
	val lThN = 0.255 * hNom
	val lTiN = 0.255 * hNom
	val wShN = 0.220 * hNom
	val dShN = 0.055 * hNom
	val lUaN = 0.195 * hNom

	val dyInit = DoubleArray(MAX_BODY_SLOTS)
	val pNeckL = DoubleArray(mL * 3)
	val v3 = DoubleArray(3)
	for (m in 0 until mL) {
		IkMath.mat3MulVec(coresets.rHmdLower, m * 9, 0.0, -lNeckN, lHeadN, v3, 0)
		pNeckL[m * 3 + 0] = coresets.pHmdLower[m * 3 + 0] + v3[0]
		pNeckL[m * 3 + 1] = coresets.pHmdLower[m * 3 + 1] + v3[1]
		pNeckL[m * 3 + 2] = coresets.pHmdLower[m * 3 + 2] + v3[2]
	}
	val aNeckS = DoubleArray(mS * 3)
	for (m in 0 until mS) {
		IkMath.mat3MulVec(coresets.kHmdSvf, m * 9, 0.0, -lNeckN, lHeadN, v3, 0)
		aNeckS[m * 3 + 0] = coresets.aHmdSvf[m * 3 + 0] + v3[0]
		aNeckS[m * 3 + 1] = coresets.aHmdSvf[m * 3 + 1] + v3[1]
		aNeckS[m * 3 + 2] = coresets.aHmdSvf[m * 3 + 2] + v3[2]
	}

	val wPlantedAny = DoubleArray(mL) { coresets.lowerW[it] * max(coresets.lowerSpL[it], coresets.lowerSpR[it]) }
	val qAny = DoubleArray(max(0, mL - 1)) { min(coresets.footQL[it], coresets.footQR[it]) }
	val firstSpliceBreakS1 = if (config.fixedBoneLengths && proc.spliceBreakTimes.isNotEmpty()) proc.spliceBreakTimes[0] else Double.POSITIVE_INFINITY
	var mSPre = 0
	if (firstSpliceBreakS1.isFinite()) {
		for (m in 0 until mS) if (coresets.svfT[m] < firstSpliceBreakS1) mSPre++
	}
	val ctx = Stage1Context(
		proc = proc,
		coresets = coresets,
		activeSet = activeSet,
		quarantined = quarantined,
		firstSpliceBreakS1 = firstSpliceBreakS1,
		usePreBreakSvf = firstSpliceBreakS1.isFinite() && mSPre >= 6,
		pNeckL = pNeckL,
		aNeckS = aNeckS,
		wPlantedAny = wPlantedAny,
		facAny = buildS1VarProFac(mL, wPlantedAny, qAny),
	)

	// 1-3. CHEST, WAIST, HIP azimuth init
	val uyChW = initTorsoAzimuthS1(ctx, lSpN, lHipN)

	// Estimated p_hip trajectory on lower balls
	val uyHpW = DoubleArray(mL * 3)
	if (SLOT_HIP in activeSet) {
		rotateStandUpTrajectory(coresets.rtLower[SLOT_HIP]!!, mL, ctx.phiInit[SLOT_HIP], uyHpW)
	} else {
		System.arraycopy(uyChW, 0, uyHpW, 0, mL * 3)
	}
	val uyWaW = DoubleArray(mL * 3)
	if (SLOT_WAIST in activeSet) {
		rotateStandUpTrajectory(coresets.rtLower[SLOT_WAIST]!!, mL, ctx.phiInit[SLOT_WAIST], uyWaW)
	} else {
		for (m in 0 until mL) {
			val x = 0.82 * uyChW[m * 3 + 0] + 0.18 * uyHpW[m * 3 + 0]
			val y = 0.82 * uyChW[m * 3 + 1] + 0.18 * uyHpW[m * 3 + 1]
			val z = 0.82 * uyChW[m * 3 + 2] + 0.18 * uyHpW[m * 3 + 2]
			val inv = 1.0 / (sqrt(x * x + y * y + z * z) + 1e-12)
			uyWaW[m * 3 + 0] = x * inv
			uyWaW[m * 3 + 1] = y * inv
			uyWaW[m * 3 + 2] = z * inv
		}
	}
	val pHipLX = DoubleArray(mL)
	val pHipLZ = DoubleArray(mL)
	for (m in 0 until mL) {
		pHipLX[m] = pNeckL[m * 3 + 0] - 0.6154 * lSpN * uyChW[m * 3 + 0] - 0.3846 * lSpN * uyWaW[m * 3 + 0] - lHipN * uyHpW[m * 3 + 0]
		pHipLZ[m] = pNeckL[m * 3 + 2] - 0.6154 * lSpN * uyChW[m * 3 + 2] - 0.3846 * lSpN * uyWaW[m * 3 + 2] - lHipN * uyHpW[m * 3 + 2]
	}

	// 4. LEGS: Exact 24x24 Joint Planted-Foot FK + zpSVF4 + Knee-Forward Sign + 3-pt Polish
	initLegsAzimuthS1(ctx, pHipLX, pHipLZ, lThN, lTiN)

	// 5. Optional FEET (8T / 11T): 36-pt S^1 search + 3-pt Polish
	initFeetAzimuthS1(ctx)

	// 6. Robust standing body heading psi_body0 (respects live StandLock two-evidence guard when provided)
	val psiBody0 = estimateRobustPsiBody0(proc, stand, config, activeSet, ctx.phiInit, lNeckN, lSpN, lHipN, lThN, lTiN)

	// 7. UPPER ARMS: 36-pt Forearm-Sphere Closure + Bent-Elbow Humeral Roll (CalibArmWristInit.kt)
	initUpperArmAzimuths(
		proc = proc,
		coresets = coresets,
		activeSet = activeSet,
		quarantined = quarantined,
		firstSpliceBreakS1 = firstSpliceBreakS1,
		usePreBreakSvf = ctx.usePreBreakSvf,
		mS = mS,
		grid36 = ctx.grid36,
		psiBody0 = psiBody0,
		phiInit = ctx.phiInit,
		dyInit = dyInit,
		lHeadN = lHeadN,
		lNeckN = lNeckN,
		wShN = wShN,
		dShN = dShN,
		lUaN = lUaN,
		pfScratch = ctx.pfScratch,
		svfOut = ctx.svfOut,
	)

	// 8. Zero-phase 1.0 Hz Crit2 dimensionless knee-flexion damper gain on full stream
	val lowerDamperGain = computeKneeFlexionDamperGain(proc, stand, coresets, activeSet, ctx.phiInit, zpScratch ?: ZpFilterScratch())
	return S1InitResult(psiBody0 = psiBody0, phiInit = ctx.phiInit, dyInit = dyInit, lowerDamperGain = lowerDamperGain)
}

private fun weightedCircMedianDiffYaw(
	indices: IntArray,
	rawCnt: Int,
	diffYaw: DoubleArray,
	frameDt: DoubleArray,
	fallbackRad: Double,
): Double {
	if (rawCnt <= 0) return fallbackRad
	val maxBins = 240
	val step = max(1, (rawCnt + maxBins - 1) / maxBins)
	val angs = DoubleArray(min(rawCnt, maxBins + 1))
	val wts = DoubleArray(angs.size)
	var m = 0
	var s = 0
	while (s < rawCnt && m < angs.size) {
		val e = min(rawCnt, s + step)
		var ws = 0.0
		for (p in s until e) ws += frameDt[indices[p]]
		angs[m] = diffYaw[indices[(s + e) ushr 1]]
		wts[m] = ws
		m++
		s = e
	}
	var bestA = angs[0]
	var bestC = Double.POSITIVE_INFINITY
	for (a in 0 until m) {
		if ((a and 31) == 0) checkCalculation()
		var c = 0.0
		for (b in 0 until m) c += wts[b] * abs(IkMath.wrapRad(angs[b] - angs[a]))
		if (c < bestC) {
			bestC = c
			bestA = angs[a]
		}
	}
	return IkMath.wrapRad(bestA)
}

private fun inlierDurationDiffYaw(
	indices: IntArray,
	rawCnt: Int,
	diffYaw: DoubleArray,
	frameDt: DoubleArray,
	med: Double,
	tolDeg: Double,
): Double {
	var dur = 0.0
	for (p in 0 until rawCnt) {
		val idx = indices[p]
		if (abs(IkMath.wrapDeg((diffYaw[idx] - med) * IkDefaults.RAD_TO_DEG)) <= tolDeg) dur += frameDt[idx]
	}
	return dur
}

private fun UnifiedCalibrationSolver.computeMeanThighTiltDeg(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	activeSet: Set<Int>,
	rTmp: DoubleArray,
): DoubleArray {
	val n = proc.n
	val thTilt = DoubleArray(n)
	val hasLt = SLOT_L_TH in activeSet && proc.qFilt[SLOT_L_TH] != null
	val hasRt = SLOT_R_TH in activeSet && proc.qFilt[SLOT_R_TH] != null
	if (!hasLt && !hasRt) return thTilt
	val okLt = proc.imuOk[SLOT_L_TH]
	val okRt = proc.imuOk[SLOT_R_TH]
	for (i in 0 until n) {
		var s = 0.0
		var c = 0
		if (hasLt && (okLt == null || okLt[i])) {
			s += acos(computeSlotRt11(proc, stand, SLOT_L_TH, i, rTmp)) * IkDefaults.RAD_TO_DEG
			c++
		}
		if (hasRt && (okRt == null || okRt[i])) {
			s += acos(computeSlotRt11(proc, stand, SLOT_R_TH, i, rTmp)) * IkDefaults.RAD_TO_DEG
			c++
		}
		if (c > 0) thTilt[i] = s / c.toDouble()
	}
	return thTilt
}

private fun UnifiedCalibrationSolver.estimateLiveStandLockPsiBody0(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	activeSet: Set<Int>,
	phiInit: DoubleArray,
	expBodyH: Double,
): Double {
	val torsoSlots = intArrayOf(SLOT_HIP, SLOT_WAIST, SLOT_CHEST).filter { it in activeSet }.toIntArray()
	if (torsoSlots.isEmpty() || proc.n < 3) return stand.psiHmd0

	val n = proc.n
	val tArr = proc.tSec
	val totalDur = tArr[n - 1] - tArr[0]
	val trimCut = tArr[n - 1] - if (totalDur >= 4.0) 2.2 else min(1.5, 0.35 * totalDur)
	val rTmp = DoubleArray(9)
	val rt = DoubleArray(9)
	val rH = DoubleArray(9)

	val hyArr = DoubleArray(n)
	for (i in 0 until n) {
		if (!proc.hmdOk[i]) continue
		IkMath.quatToMat3F(proc.hmdQuat, i * 4, rH, 0)
		val yaw = IkMath.hmdYawRadFromMat3(rH, 0)
		hyArr[i] = if (yaw.isFinite()) yaw else 0.0
	}

	val torsoYaw = Array(torsoSlots.size) { DoubleArray(n) }
	val maxTorsoTilt = DoubleArray(n)
	val torsoOkAll = BooleanArray(n) { true }
	val rawYawArr = DoubleArray(n)
	val rawYawOk = BooleanArray(n)
	val i0 = stand.i0.coerceIn(0, n - 1)
	for (ti in torsoSlots.indices) {
		checkCalculation()
		val slotK = torsoSlots[ti]
		val qf = proc.qFilt[slotK]!!
		val okSlot = proc.imuOk[slotK]
		val r0 = stand.rRaw0[slotK]
		val cp = cos(phiInit[slotK])
		val sp = sin(phiInit[slotK])
		for (i in 0 until n) {
			if (okSlot != null && !okSlot[i]) {
				torsoOkAll[i] = false
				rawYawOk[i] = false
				continue
			}
			IkMath.quatToMat3F(qf, i * 4, rTmp, 0)
			IkMath.mat3MulTransB(rTmp, 0, r0, 0, rt, 0)
			val tiltDeg = acos(rt[4].coerceIn(-1.0, 1.0)) * IkDefaults.RAD_TO_DEG
			if (tiltDeg.isFinite() && tiltDeg > maxTorsoTilt[i]) maxTorsoTilt[i] = tiltDeg
			val r02 = cp * rt[2] + sp * rt[8]
			val r22 = -sp * rt[2] + cp * rt[8]
			if (r02.isFinite() && r22.isFinite() && r02 * r02 + r22 * r22 >= 1e-12) {
				rawYawArr[i] = IkMath.wrapRad(atan2(r02, r22) - phiInit[slotK])
				rawYawOk[i] = true
			} else {
				torsoOkAll[i] = false
				rawYawOk[i] = false
			}
		}
		// Anchor unwrap at stand.i0 (where R_raw * r0^T == I, rawYaw ~= 0) so torso slots share one branch
		val anchorYaw = if (rawYawOk[i0]) rawYawArr[i0] else 0.0
		torsoYaw[ti][i0] = anchorYaw
		var prevFwd = anchorYaw
		for (i in (i0 + 1) until n) {
			if (rawYawOk[i]) prevFwd += IkMath.wrapRad(rawYawArr[i] - prevFwd)
			torsoYaw[ti][i] = prevFwd
		}
		var prevBwd = anchorYaw
		for (i in (i0 - 1) downTo 0) {
			if (rawYawOk[i]) prevBwd += IkMath.wrapRad(rawYawArr[i] - prevBwd)
			torsoYaw[ti][i] = prevBwd
		}
	}

	val thTilt = computeMeanThighTiltDeg(proc, stand, activeSet, rTmp)
	var firstRealSquatIdx = -1
	var lastRealSquatIdx = -1
	var nSquatF = 0
	for (i in 0 until n) {
		if (thTilt[i] >= 12.0 || maxTorsoTilt[i] >= 12.0) {
			nSquatF++
			if (firstRealSquatIdx < 0) firstRealSquatIdx = i
			lastRealSquatIdx = i
		}
	}
	if (nSquatF < 8) {
		firstRealSquatIdx = -1
		lastRealSquatIdx = -1
	}

	val validUp = BooleanArray(n)
	val bodyYaw = DoubleArray(n)
	for (i in 0 until n) {
		val hy = proc.hmdPos[i * 3 + 1].toDouble()
		if (!proc.hmdOk[i] || !torsoOkAll[i] || !hy.isFinite() || maxTorsoTilt[i] > 8.0 || hy < stand.yStandHmd - 0.10 * expBodyH) continue
		bodyYaw[i] = when (torsoSlots.size) {
			1 -> torsoYaw[0][i]

			2 -> torsoYaw[0][i] + 0.5 * IkMath.wrapRad(torsoYaw[1][i] - torsoYaw[0][i])

			else -> {
				val a = torsoYaw[0][i]
				val b = a + IkMath.wrapRad(torsoYaw[1][i] - a)
				val c = a + IkMath.wrapRad(torsoYaw[2][i] - a)
				max(min(a, b), min(max(a, b), c))
			}
		}
		validUp[i] = true
	}

	return evaluateStandLockTwoEvidence(proc, stand, trimCut, firstRealSquatIdx, lastRealSquatIdx, validUp, hyArr, bodyYaw)
}

private fun evaluateStandLockTwoEvidence(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	trimCut: Double,
	firstRealSquatIdx: Int,
	lastRealSquatIdx: Int,
	validUp: BooleanArray,
	hyArr: DoubleArray,
	bodyYaw: DoubleArray,
): Double {
	var psiBody0 = stand.psiHmd0
	val n = proc.n
	val tArr = proc.tSec
	val diffYaw = DoubleArray(n)
	val frameDt = DoubleArray(n)
	val allIdx = IntArray(n)
	var allCnt = 0
	val preEnd = if (firstRealSquatIdx > 0) firstRealSquatIdx else 0
	val preIdx = IntArray(n)
	var preCnt = 0
	var preDur = 0.0
	val postStart = if (lastRealSquatIdx >= 0) lastRealSquatIdx + 1 else n
	val postIdx = IntArray(n)
	var postCnt = 0
	var postDur = 0.0
	val walkIdx = IntArray(n)
	var walkCnt = 0
	var walkDur = 0.0

	for (i in 0 until n) {
		if (!validUp[i] || tArr[i] >= trimCut) continue
		var hWyOk = true
		if (i in 1 until n - 1) {
			val dt2 = tArr[i + 1] - tArr[i - 1]
			if (!proc.hmdOk[i - 1] || !proc.hmdOk[i + 1] || dt2 <= 1e-3 || (tArr[i] - tArr[i - 1]) > GAP_RESET_S || (tArr[i + 1] - tArr[i]) > GAP_RESET_S) {
				hWyOk = false
			} else if (abs(IkMath.wrapDeg((hyArr[i + 1] - hyArr[i - 1]) * IkDefaults.RAD_TO_DEG)) / dt2 > 12.0) {
				hWyOk = false
			}
		}
		if (!hWyOk) continue
		if (i in 1 until n - 1 && validUp[i - 1] && validUp[i + 1]) {
			val dtB = tArr[i + 1] - tArr[i - 1]
			if (dtB > 1e-3 && abs(IkMath.wrapDeg((bodyYaw[i + 1] - bodyYaw[i - 1]) * IkDefaults.RAD_TO_DEG)) / dtB > 15.0) continue
		}
		val dti = if (i + 1 < n) (tArr[i + 1] - tArr[i]).coerceIn(0.004, 0.20) else proc.dt
		diffYaw[i] = IkMath.wrapRad(hyArr[i] - bodyYaw[i])
		frameDt[i] = dti
		allIdx[allCnt++] = i
		if (i < preEnd) {
			preIdx[preCnt++] = i
			preDur += dti
		}
		if (i >= postStart) {
			postIdx[postCnt++] = i
			postDur += dti
			if (hypot(proc.hmdVel[i * 3 + 0].toDouble(), proc.hmdVel[i * 3 + 2].toDouble()) > 0.18) {
				walkIdx[walkCnt++] = i
				walkDur += dti
			}
		}
	}

	var overrode = false
	// Evidence (A): pre-squat and post-squat coherent plateaus agree (<= 4.0 deg) and both disagree (> 3.5 deg) with StandLock
	if (preDur >= 1.5 && preCnt >= 5 && postDur >= 2.0 && postCnt >= 5) {
		val medPre = weightedCircMedianDiffYaw(preIdx, preCnt, diffYaw, frameDt, stand.psiHmd0)
		val preInl = inlierDurationDiffYaw(preIdx, preCnt, diffYaw, frameDt, medPre, 5.0)
		val medPost = weightedCircMedianDiffYaw(postIdx, postCnt, diffYaw, frameDt, stand.psiHmd0)
		val postInl = inlierDurationDiffYaw(postIdx, postCnt, diffYaw, frameDt, medPost, 5.0)
		if (preInl >= 0.65 * preDur &&
			postInl >= 0.65 * postDur &&
			abs(IkMath.wrapDeg((medPre - medPost) * IkDefaults.RAD_TO_DEG)) <= 4.0 &&
			abs(IkMath.wrapDeg((medPre - stand.psiHmd0) * IkDefaults.RAD_TO_DEG)) > 3.5 &&
			abs(IkMath.wrapDeg((medPost - stand.psiHmd0) * IkDefaults.RAD_TO_DEG)) > 3.5
		) {
			psiBody0 = if (postDur >= 3.0) medPost else weightedCircMedianDiffYaw(allIdx, allCnt, diffYaw, frameDt, stand.psiHmd0)
			overrode = true
		}
	}
	// Evidence (B): sustained post-squat active walking (>= 3.0 s > 0.18 m/s, >= 65% inliers within 6 deg) disagreeing > 4.0 deg
	if (!overrode && walkDur >= 3.0 && walkCnt >= 5) {
		val medWalk = weightedCircMedianDiffYaw(walkIdx, walkCnt, diffYaw, frameDt, stand.psiHmd0)
		val walkInl = inlierDurationDiffYaw(walkIdx, walkCnt, diffYaw, frameDt, medWalk, 6.0)
		if (walkInl >= 3.0 &&
			walkInl >= 0.65 * walkDur &&
			abs(IkMath.wrapDeg((medWalk - stand.psiHmd0) * IkDefaults.RAD_TO_DEG)) > 4.0
		) {
			psiBody0 = medWalk
		}
	}
	return psiBody0
}

internal fun UnifiedCalibrationSolver.estimateRobustPsiBody0(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	config: SolveConfig,
	activeSet: Set<Int>,
	phiInit: DoubleArray,
	lNeckN: Double,
	lSpN: Double,
	lHipN: Double,
	lThN: Double,
	lTiN: Double,
): Double {
	val isLiveStandLock = config.standAnchor != null && !config.standAnchor.hasExplicitStandWindow
	if (isLiveStandLock) {
		val expBodyH = (lNeckN + lSpN + lHipN + lThN + lTiN + 0.06).coerceIn(1.10, 2.20)
		return estimateLiveStandLockPsiBody0(proc, stand, activeSet, phiInit, expBodyH)
	}
	if (SLOT_CHEST in activeSet) {
		return estimateChestAnchorHeading(proc, stand, SLOT_CHEST, phiInit[SLOT_CHEST])
	}
	return stand.psiHmd0
}

private fun computeRotatedStandUpAxis(
	qArr: FloatArray,
	qOff: Int,
	r0: DoubleArray,
	cp: Double,
	sp: Double,
	rTmp: DoubleArray,
	out3: DoubleArray,
) {
	IkMath.quatToMat3F(qArr, qOff, rTmp, 0)
	// Column 1 of (rTmp * r0^T) = rTmp * row1(r0)^T
	val u0 = rTmp[0] * r0[3] + rTmp[1] * r0[4] + rTmp[2] * r0[5]
	val u1 = rTmp[3] * r0[3] + rTmp[4] * r0[4] + rTmp[5] * r0[5]
	val u2 = rTmp[6] * r0[3] + rTmp[7] * r0[4] + rTmp[8] * r0[5]
	out3[0] = cp * u0 + sp * u2
	out3[1] = u1
	out3[2] = -sp * u0 + cp * u2
}

private fun sampleDamperGain(smooth: DoubleArray, idxArr: IntArray, m: Int, nFull: Int, gMin: Double, out: DoubleArray) {
	for (k in 0 until m) {
		val idx = idxArr[k]
		val g = if (idx in 0 until nFull) smooth[idx] else 1.0
		out[k] = if (g.isFinite()) g.coerceIn(gMin, 1.0) else 1.0
	}
}

/**
 * Dimensionless, stature- and floor-shift-invariant knee-flexion damper for Sig28:
 * `g_knee(cosK) = g_min + (1 - g_min) * smoothstep((cosK - 0.70) / (0.94 - 0.70))`
 * (`g_min = 0.15`, zero-phase `1.0 Hz` Crit2). Keeps `Sig28 = 1.0` on straight-leg forward bows
 * (`cosK >= 0.94`, knee bend `< 20 deg`) and damps smoothly to `g_min` on squats (`cosK <= 0.70`,
 * knee bend `>= 45.6 deg`, matching live `AnalyticalSmoothSpine` crouch damper).
 */
internal fun UnifiedCalibrationSolver.computeKneeFlexionDamperGain(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	coresets: ChainCoresets,
	activeSet: Set<Int>,
	phiInit: DoubleArray,
	zpScratch: ZpFilterScratch = ZpFilterScratch(),
): DoubleArray {
	val mL = coresets.mLower
	val lowerDamperGain = DoubleArray(mL) { 1.0 }
	if (mL <= 0 || proc.n <= 0 || SLOT_L_TH !in activeSet || SLOT_R_TH !in activeSet || SLOT_L_SH !in activeSet || SLOT_R_SH !in activeSet) {
		return lowerDamperGain
	}
	checkCalculation()
	val nFull = proc.n
	val gMin = 0.15
	val rawDamper = DoubleArray(nFull) { 1.0 }
	val smoothDamper = DoubleArray(nFull)
	val qLt = proc.qFilt[SLOT_L_TH]!!
	val qRt = proc.qFilt[SLOT_R_TH]!!
	val qLs = proc.qFilt[SLOT_L_SH]!!
	val qRs = proc.qFilt[SLOT_R_SH]!!
	val okLt = proc.imuOk[SLOT_L_TH]
	val okRt = proc.imuOk[SLOT_R_TH]
	val okLs = proc.imuOk[SLOT_L_SH]
	val okRs = proc.imuOk[SLOT_R_SH]
	val r0Lt = stand.rRaw0[SLOT_L_TH]
	val r0Rt = stand.rRaw0[SLOT_R_TH]
	val r0Ls = stand.rRaw0[SLOT_L_SH]
	val r0Rs = stand.rRaw0[SLOT_R_SH]
	val cLt = cos(phiInit[SLOT_L_TH])
	val sLt = sin(phiInit[SLOT_L_TH])
	val cRt = cos(phiInit[SLOT_R_TH])
	val sRt = sin(phiInit[SLOT_R_TH])
	val cLs = cos(phiInit[SLOT_L_SH])
	val sLs = sin(phiInit[SLOT_L_SH])
	val cRs = cos(phiInit[SLOT_R_SH])
	val sRs = sin(phiInit[SLOT_R_SH])
	val rTmpD = DoubleArray(9)
	val uTh = DoubleArray(3)
	val uSh = DoubleArray(3)
	val invSpan = 1.0 / (0.94 - 0.70)
	for (i in 0 until nFull) {
		if ((okLt != null && !okLt[i]) || (okRt != null && !okRt[i]) || (okLs != null && !okLs[i]) || (okRs != null && !okRs[i])) continue
		val qo = i * 4
		computeRotatedStandUpAxis(qLt, qo, r0Lt, cLt, sLt, rTmpD, uTh)
		computeRotatedStandUpAxis(qLs, qo, r0Ls, cLs, sLs, rTmpD, uSh)
		val cosL = uTh[0] * uSh[0] + uTh[1] * uSh[1] + uTh[2] * uSh[2]
		computeRotatedStandUpAxis(qRt, qo, r0Rt, cRt, sRt, rTmpD, uTh)
		computeRotatedStandUpAxis(qRs, qo, r0Rs, cRs, sRs, rTmpD, uSh)
		val cosR = uTh[0] * uSh[0] + uTh[1] * uSh[1] + uTh[2] * uSh[2]
		val meanCosK = 0.5 * (cosL + cosR)
		if (meanCosK.isFinite()) {
			val u = ((meanCosK - 0.70) * invSpan).coerceIn(0.0, 1.0)
			rawDamper[i] = gMin + (1.0 - gMin) * (u * u * (3.0 - 2.0 * u))
		}
	}
	DspFilters.zpFiltFiltExact(
		x = rawDamper,
		n = nFull,
		d = 1,
		t = proc.tSec,
		tauS = 1.0 / (2.0 * PI * 1.0),
		zeta = 1.0,
		gapResetS = GAP_RESET_S,
		out = smoothDamper,
		scratch = zpScratch,
	)
	sampleDamperGain(smoothDamper, coresets.lowerIdx, mL, nFull, gMin, lowerDamperGain)
	for (ad in coresets.arms) {
		val aIdxArr = ad.armIdx
		if (aIdxArr != null && ad.m > 0) {
			val dgA = DoubleArray(ad.m) { 1.0 }
			sampleDamperGain(smoothDamper, aIdxArr, ad.m, nFull, gMin, dgA)
			ad.damperGain = dgA
		}
	}
	return lowerDamperGain
}

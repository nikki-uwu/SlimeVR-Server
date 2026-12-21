package dev.slimevr.tracking.processor.ik

import kotlin.math.abs
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

// -----------------------------------------------------------------------
// Stage 3 & 4 (Brick 4B): Compact Stage-Indexed Box-LM Optimizer,
// Cauchy IRLS, Single-Pass Stage 4 Dispersion & SVF Curvature, and
// Decoupled Body/Arm Laplace Precision & Observability Queries.
// Strictly acyclic: depends only on CalibMapResiduals, Brick 2/3,
// IkMath, and UnifiedCalibrationSolver DTOs/constants.
// -----------------------------------------------------------------------

private const val PHI_LAPLACE_PRIOR_FLOOR = 1.0 / (2.5 * 2.5) // +0.16 zero-gradient Laplace SPD floor (Bug #6)

internal class IrlsResult(val x: DoubleArray, val costMap: Double, val wIrls: DoubleArray)

internal class Stage3Result(
	val xOpt: DoubleArray,
	val wIrlsOpt: DoubleArray,
	val floorBranch: String,
	val rawFloorOffsetM: Double,
	val footSlideOldCm: Double,
)

internal class Stage4Dispersion(
	val blockInflate: DoubleArray,
	val blockInflateLl: DoubleArray,
	val svfEdgeKappa: DoubleArray,
	val svfEdgeInflate: DoubleArray,
)

internal class FloorTieInState(
	val alphaFl: Double,
	val uDisp: DoubleArray,
	val vDisp: Double,
	val active: Boolean,
)

internal class LaplaceState(
	val pDim: Int,
	val pB: Int,
	val pA: Int,
	val bodyIdx: IntArray,
	val armIdx: IntArray,
	val hDataBB: DoubleArray,
	val hDataDispBB: DoubleArray,
	val hDataDispLlBB: DoubleArray,
	val hPriorBB: DoubleArray,
	val hDataDispAA: DoubleArray,
	val hPriorAA: DoubleArray,
	val hTotAB: DoubleArray,
	val hPriorAB: DoubleArray,
	val gClusterB: Array<DoubleArray>,
	val clusterScaleB: DoubleArray,
	val activeClusterIdxB: IntArray,
	val activeClustersB: Int,
	val gClusterA: Array<DoubleArray>,
	val clusterScaleA: DoubleArray,
	val activeClusterIdxA: IntArray,
	val activeClustersA: Int,
	val lPostBB: DoubleArray,
	val okLPostBB: Boolean,
	val lPostBBCond: DoubleArray,
	val okLPostBBCond: Boolean,
	val lPriorBB: DoubleArray,
	val okLPriorBB: Boolean,
	val lPriorBBCond: DoubleArray,
	val okLPriorBBCond: Boolean,
	val lPostAA: DoubleArray,
	val okLPostAA: Boolean,
	val lPriorAA: DoubleArray,
	val okLPriorAA: Boolean,
	val gEye: DoubleArray,
	val gEyeB: DoubleArray,
	val wEyeCond: Double,
	val vBWork: DoubleArray = DoubleArray(pB),
	val vAWork: DoubleArray = DoubleArray(pA),
	val zBWork: DoubleArray = DoubleArray(pB),
	val zAWork: DoubleArray = DoubleArray(pA),
	val sandOutA: DoubleArray = DoubleArray(3),
	val sandOutB: DoubleArray = DoubleArray(3),
)

// -----------------------------------------------------------------------
// Stage 3: Objective, Compact Stage-Indexed Forward-Diff Jacobian & Box-LM
// -----------------------------------------------------------------------

internal fun UnifiedCalibrationSolver.evalMapObjective(
	r: DoubleArray,
	nTot: Int,
	huberK: Double,
	rowIrlsScale: DoubleArray? = null,
): Double {
	var cost = 0.0
	if (huberK > 0.0) {
		val k2 = huberK * huberK
		if (rowIrlsScale != null) {
			for (i in 0 until nTot) {
				val v = r[i]
				val sc = rowIrlsScale[i]
				val az = abs(v * sc)
				val wRow = 1.0 / (sc * sc)
				cost += if (az <= huberK) 0.5 * v * v else wRow * (huberK * az - 0.5 * k2)
			}
		} else {
			for (i in 0 until nTot) {
				val v = r[i]
				val z = v * v
				cost += if (z <= k2) 0.5 * z else huberK * abs(v) - 0.5 * k2
			}
		}
	} else {
		for (i in 0 until nTot) {
			val v = r[i]
			cost += 0.5 * v * v
		}
	}
	return cost
}

private const val J_TILE = 256

private fun zeroJacParam(ctx: MapSolveContext, globalP: Int, stageMode: Int) {
	val jBlocks = ctx.jBlocks
	for (b in 0 until 6) {
		if (b == 3) continue
		val arr = jBlocks[b]
		if (globalP < arr.size) arr[globalP]?.fill(0.0)
	}
	val jR5Edges = ctx.jR5Edges
	for (e in jR5Edges.indices) {
		val isArm = ctx.layout.svfEdgeIsArm[e]
		if ((stageMode == UnifiedCalibrationSolver.STAGE_BODY && isArm) || (stageMode == UnifiedCalibrationSolver.STAGE_ARM && !isArm)) continue
		jR5Edges[e][globalP]?.fill(0.0)
	}
	if (ctx.hasHipWidthR5 && stageMode != UnifiedCalibrationSolver.STAGE_ARM) ctx.jHipWidthR5[globalP] = 0.0
}

private fun fillForwardJacParam(
	ctx: MapSolveContext,
	x: DoubleArray,
	dataWeights: DoubleArray?,
	stageMode: Int,
	stageBlockMask: Int,
	globalP: Int,
): Double {
	val layout = ctx.layout
	val r0 = ctx.r0
	val rPert = ctx.rPert
	val wLoss = ctx.wLoss
	val blockStarts = ctx.blockStarts
	val blockLens = ctx.blockLens
	val blockBits = ctx.blockBits
	val xj = x[globalP]
	val baseEps = if (globalP < 13 || globalP == layout.idxFloor) 1e-6 else 1e-5
	var hStep = baseEps * max(1.0, abs(xj))
	if (xj + hStep > ctx.ub[globalP]) hStep = -hStep
	val xNext = (xj + hStep).coerceIn(ctx.lb[globalP], ctx.ub[globalP])
	val actualH = xNext - xj
	val maskJ = layout.paramMask[globalP] and stageBlockMask
	if (abs(actualH) < 1e-12) {
		zeroJacParam(ctx, globalP, stageMode)
		return 0.0
	}
	val edgeMaskP = layout.r5EdgeMask[globalP]
	x[globalP] = xNext
	UnifiedCalibrationSolver.evalResiduals(ctx, x, dataWeights, maskJ, rPert, stageMode, edgeMaskP)
	x[globalP] = xj
	val invH = 1.0 / actualH
	var ga = 0.0
	val jBlocks = ctx.jBlocks
	for (b in 0 until 6) {
		if (b == 3 || (maskJ and blockBits[b]) == 0) continue
		val len = blockLens[b]
		if (len <= 0) continue
		val col = jBlocks[b][globalP] ?: continue
		val st = blockStarts[b]
		for (i in 0 until len) {
			val rIdx = st + i
			val jv = (rPert[rIdx] - r0[rIdx]) * invH
			col[i] = jv
			ga += jv * wLoss[rIdx] * r0[rIdx]
		}
	}
	if ((maskJ and UnifiedCalibrationSolver.BIT_R5) != 0 && blockLens[3] > 0) {
		val r5St = blockStarts[3]
		val r5EdgeLen = ctx.r5EdgeLen
		val jR5Edges = ctx.jR5Edges
		for (e in jR5Edges.indices) {
			val isArm = layout.svfEdgeIsArm[e]
			if ((stageMode == UnifiedCalibrationSolver.STAGE_BODY && isArm) || (stageMode == UnifiedCalibrationSolver.STAGE_ARM && !isArm)) continue
			if (ctx.useR5EdgeFilter && (edgeMaskP and (1L shl e)) == 0L) continue
			val col = jR5Edges[e][globalP] ?: continue
			val eSt = r5St + e * r5EdgeLen
			for (i in 0 until r5EdgeLen) {
				val rIdx = eSt + i
				val jv = (rPert[rIdx] - r0[rIdx]) * invH
				col[i] = jv
				ga += jv * wLoss[rIdx] * r0[rIdx]
			}
		}
		if (ctx.hasHipWidthR5 && stageMode != UnifiedCalibrationSolver.STAGE_ARM) {
			val hwIdx = r5St + jR5Edges.size * r5EdgeLen
			val jv = (rPert[hwIdx] - r0[hwIdx]) * invH
			ctx.jHipWidthR5[globalP] = jv
			ga += jv * wLoss[hwIdx] * r0[hwIdx]
		}
	}
	return ga
}

private fun addWeightedBlockToNormalEq(
	stageDim: Int,
	stageIdx: IntArray,
	colArr: Array<DoubleArray?>,
	wLoss: DoubleArray,
	wOff: Int,
	len: Int,
	bit: Int,
	paramMask: IntArray,
	activeLocal: IntArray,
	hMat: DoubleArray,
) {
	if (len <= 0 || colArr.isEmpty()) return
	var nAct = 0
	for (li in 0 until stageDim) {
		val g = stageIdx[li]
		if ((paramMask[g] and bit) != 0 && colArr[g] != null) {
			activeLocal[nAct++] = li
		}
	}
	if (nAct == 0) return
	var t0 = 0
	while (t0 < len) {
		val t1 = min(len, t0 + J_TILE)
		for (ai in 0 until nAct) {
			val liA = activeLocal[ai]
			val cA = colArr[stageIdx[liA]]!!
			val rowOff = liA * stageDim
			for (ci in ai until nAct) {
				val liC = activeLocal[ci]
				val cC = colArr[stageIdx[liC]]!!
				var s = 0.0
				for (i in t0 until t1) s += cA[i] * wLoss[wOff + i] * cC[i]
				hMat[rowOff + liC] += s
			}
		}
		t0 = t1
	}
}

internal fun UnifiedCalibrationSolver.computeForwardJacobianAndNormalEq(
	ctx: MapSolveContext,
	x: DoubleArray,
	dataWeights: DoubleArray?,
	huberK: Double,
	stageMode: Int,
) {
	require(stageMode == STAGE_BODY || stageMode == STAGE_ARM) {
		"computeForwardJacobianAndNormalEq requires STAGE_BODY or STAGE_ARM, got $stageMode"
	}
	val layout = ctx.layout
	val stageIdx = if (stageMode == STAGE_BODY) layout.bodyIdx else layout.armIdx
	val stageDim = stageIdx.size
	if (stageDim == 0) return

	val nTot = ctx.nTot
	val r0 = ctx.r0
	val wLoss = ctx.wLoss
	val blockStarts = ctx.blockStarts
	val blockLens = ctx.blockLens
	val blockBits = ctx.blockBits
	val stageBlockMask = if (stageMode == STAGE_BODY) {
		BIT_R1 or BIT_R236 or BIT_R5 or BIT_PRIOR or BIT_TORSO_PRIOR
	} else {
		BIT_R4 or BIT_R5 or BIT_PRIOR
	}

	if (huberK > 0.0) {
		val rowIrlsScale = ctx.rowIrlsScale
		if (rowIrlsScale != null) {
			for (i in 0 until nTot) {
				val az = abs(r0[i] * rowIrlsScale[i])
				wLoss[i] = if (az <= huberK) 1.0 else huberK / az
			}
		} else {
			for (i in 0 until nTot) {
				val av = abs(r0[i])
				wLoss[i] = if (av <= huberK) 1.0 else huberK / av
			}
		}
	} else {
		wLoss.fill(1.0)
	}

	// Block-sparse / edge-sparse FD Jacobian with streaming gVec accumulation
	val hMat = ctx.hMat
	val gVec = ctx.gVec
	hMat.fill(0.0, 0, stageDim * stageDim)
	for (localI in 0 until stageDim) {
		gVec[localI] = fillForwardJacParam(ctx, x, dataWeights, stageMode, stageBlockMask, stageIdx[localI])
	}

	// Cache-blocked (TILE=256) H += J^T W J over active stage blocks and R5 edges
	val activeLocal = ctx.activeLocalTmp
	val paramMask = layout.paramMask
	for (b in 0 until 6) {
		if (b == 3) continue
		val bit = blockBits[b]
		if ((stageBlockMask and bit) == 0 || blockLens[b] <= 0) continue
		addWeightedBlockToNormalEq(stageDim, stageIdx, ctx.jBlocks[b], wLoss, blockStarts[b], blockLens[b], bit, paramMask, activeLocal, hMat)
	}
	if ((stageBlockMask and BIT_R5) != 0 && blockLens[3] > 0) {
		val r5St = blockStarts[3]
		val r5EdgeLen = ctx.r5EdgeLen
		val jR5Edges = ctx.jR5Edges
		for (e in jR5Edges.indices) {
			val isArm = layout.svfEdgeIsArm[e]
			if ((stageMode == STAGE_BODY && isArm) || (stageMode == STAGE_ARM && !isArm)) continue
			addWeightedBlockToNormalEq(stageDim, stageIdx, jR5Edges[e], wLoss, r5St + e * r5EdgeLen, r5EdgeLen, BIT_R5, paramMask, activeLocal, hMat)
		}
		if (ctx.hasHipWidthR5 && stageMode != STAGE_ARM) {
			val hwIdx = r5St + jR5Edges.size * r5EdgeLen
			val whw = wLoss[hwIdx]
			val jHw = ctx.jHipWidthR5
			var nAct = 0
			for (li in 0 until stageDim) {
				if (jHw[stageIdx[li]] != 0.0) activeLocal[nAct++] = li
			}
			for (ai in 0 until nAct) {
				val liA = activeLocal[ai]
				val va = jHw[stageIdx[liA]] * whw
				val rowOff = liA * stageDim
				for (ci in ai until nAct) {
					val liC = activeLocal[ci]
					hMat[rowOff + liC] += va * jHw[stageIdx[liC]]
				}
			}
		}
	}
	for (a in 0 until stageDim) {
		val rowOff = a * stageDim
		for (c in a + 1 until stageDim) {
			hMat[c * stageDim + a] = hMat[rowOff + c]
		}
	}
}

private fun buildDampedStageNormalEq(ctx: MapSolveContext, stageDim: Int, lam: Double) {
	System.arraycopy(ctx.hMat, 0, ctx.aMat, 0, stageDim * stageDim)
	for (localI in 0 until stageDim) {
		if (ctx.fixedParam[localI]) {
			val rowOff = localI * stageDim
			for (c in 0 until stageDim) {
				ctx.aMat[rowOff + c] = 0.0
				ctx.aMat[c * stageDim + localI] = 0.0
			}
			ctx.aMat[rowOff + localI] = 1.0
			ctx.rhsVec[localI] = 0.0
		} else {
			val ds = ctx.dScale[localI]
			ctx.aMat[localI * stageDim + localI] += lam * ds * ds + 1e-10
			ctx.rhsVec[localI] = -ctx.gVec[localI]
		}
	}
}

private fun evalStagePredictedReduction(ctx: MapSolveContext, stageDim: Int): Double {
	var predLin = 0.0
	var predQuad = 0.0
	for (localA in 0 until stageDim) {
		val sa = ctx.sStep[localA]
		predLin += ctx.gVec[localA] * sa
		var hs = 0.0
		val aOff = localA * stageDim
		for (localC in 0 until stageDim) hs += ctx.hMat[aOff + localC] * ctx.sStep[localC]
		predQuad += sa * hs
	}
	return -(predLin + 0.5 * predQuad)
}

private fun isFrozenBoneParam(ctx: MapSolveContext, g: Int, boneLengthsOnly: Boolean = false): Boolean = if (boneLengthsOnly) {
	g < UnifiedCalibrationSolver.NUM_BONES
} else {
	g < UnifiedCalibrationSolver.NUM_BONES ||
		g == ctx.layout.idxFloor ||
		g == ctx.layout.idxW6t ||
		g == ctx.layout.idxArmKsta
}

internal fun UnifiedCalibrationSolver.runBoxLm(
	ctx: MapSolveContext,
	xInit: DoubleArray,
	dataWeights: DoubleArray?,
	huberK: Double,
	maxIter: Int,
	ftol: Double,
	xtol: Double,
	stageMode: Int,
	freezeBones: Boolean = false,
	freezeBoneLengthsOnly: Boolean = false,
): DoubleArray {
	require(stageMode == STAGE_BODY || stageMode == STAGE_ARM) {
		"runBoxLm requires STAGE_BODY or STAGE_ARM, got $stageMode"
	}
	val stageIdx = if (stageMode == STAGE_BODY) ctx.layout.bodyIdx else ctx.layout.armIdx
	val stageDim = stageIdx.size
	val pDim = ctx.pDim
	val nTot = ctx.nTot
	val lb = ctx.lb
	val ub = ctx.ub
	val x = xInit.copyOf()
	if (stageDim == 0) return x
	for (localI in 0 until stageDim) {
		val g = stageIdx[localI]
		x[g] = xInit[g].coerceIn(lb[g], ub[g])
	}
	evalResiduals(ctx, x, dataWeights, BIT_ALL_WITH_TORSO, ctx.r0, stageMode)
	var f0 = evalMapObjective(ctx.r0, nTot, huberK, ctx.rowIrlsScale)
	var lam = 1e-3

	for (iter in 0 until maxIter) {
		checkCalculation()
		ctx.totalLmIters++
		computeForwardJacobianAndNormalEq(ctx, x, dataWeights, huberK, stageMode)

		var maxProjGrad = 0.0
		for (localI in 0 until stageDim) {
			val g = stageIdx[localI]
			ctx.dScale[localI] = max(1e-3, sqrt(max(0.0, ctx.hMat[localI * stageDim + localI])))
			val atLb = x[g] <= lb[g] + 1e-12 && ctx.gVec[localI] > 0.0
			val atUb = x[g] >= ub[g] - 1e-12 && ctx.gVec[localI] < 0.0
			val frozenBone = (freezeBones && isFrozenBoneParam(ctx, g, boneLengthsOnly = false)) ||
				(freezeBoneLengthsOnly && isFrozenBoneParam(ctx, g, boneLengthsOnly = true))
			ctx.fixedParam[localI] = frozenBone || atLb || atUb
			if (!ctx.fixedParam[localI]) {
				val ag = abs(ctx.gVec[localI])
				if (ag > maxProjGrad) maxProjGrad = ag
			}
		}
		if (maxProjGrad < 1e-9) break

		var accepted = false
		for (tryIdx in 0 until 14) {
			buildDampedStageNormalEq(ctx, stageDim, lam)
			val okChol = IkMath.solveSpdCholeskyInPlace(stageDim, ctx.aMat, ctx.rhsVec, ctx.dxVec, ctx.lMat, regEps = 1e-12, strictSpd = true)
			if (!okChol) {
				lam = min(1e8, max(lam * 10.0, 1e-4))
				continue
			}
			System.arraycopy(x, 0, ctx.xTrial, 0, pDim)
			var maxStep = 0.0
			var maxX = 1.0
			for (localI in 0 until stageDim) {
				val g = stageIdx[localI]
				val xg = x[g]
				val xt = if (ctx.fixedParam[localI]) xg else (xg + ctx.dxVec[localI]).coerceIn(lb[g], ub[g])
				ctx.xTrial[g] = xt
				val sv = xt - xg
				ctx.sStep[localI] = sv
				val asv = abs(sv)
				if (asv > maxStep) maxStep = asv
				val axv = abs(xg)
				if (axv > maxX) maxX = axv
			}
			if (maxStep < 1e-13) break

			evalResiduals(ctx, ctx.xTrial, dataWeights, BIT_ALL_WITH_TORSO, ctx.rTrial, stageMode)
			val fTrial = evalMapObjective(ctx.rTrial, nTot, huberK, ctx.rowIrlsScale)
			if (fTrial.isFinite() && fTrial < f0) {
				val actRed = f0 - fTrial
				val predRed = evalStagePredictedReduction(ctx, stageDim)
				val rho = if (predRed > 1e-15) actRed / predRed else 1.0
				System.arraycopy(ctx.xTrial, 0, x, 0, pDim)
				System.arraycopy(ctx.rTrial, 0, ctx.r0, 0, nTot)
				f0 = fTrial
				if (rho > 0.75) {
					lam = max(1e-7, lam * 0.3)
				} else if (rho < 0.25) {
					lam = min(1e7, lam * 2.0)
				}
				accepted = true
				if (actRed <= ftol * max(1.0, f0) && maxStep <= xtol * maxX) return x
				break
			} else {
				lam = min(1e8, max(lam * 5.0, 1e-4))
				if (lam >= 1e8) break
			}
		}
		if (!accepted) break
	}
	return x
}

// -----------------------------------------------------------------------
// Stage 3: Decoupled Body -> Arm Cauchy IRLS Pipeline
// -----------------------------------------------------------------------

private fun buildStageRowActiveMask(ctx: MapSolveContext, stageMode: Int): BooleanArray {
	val layout = ctx.layout
	val rLayout = ctx.rLayout
	val rowActive = BooleanArray(ctx.nData)
	if (stageMode == UnifiedCalibrationSolver.STAGE_BODY) {
		if (rLayout.r4Start > 0) rowActive.fill(true, 0, rLayout.r4Start)
		var p5 = rLayout.r5Start
		for (e in layout.svfEdges.indices) {
			val next = p5 + ctx.mS * 3
			if (!layout.svfEdgeIsArm[e]) rowActive.fill(true, p5, next)
			p5 = next
		}
		if (ctx.hasHipWidthR5 && p5 < ctx.nData) {
			rowActive[p5] = true
			p5++
		}
	} else {
		if (rLayout.r4Len > 0) rowActive.fill(true, rLayout.r4Start, rLayout.r4Start + rLayout.r4Len)
		var p5 = rLayout.r5Start
		for (e in layout.svfEdges.indices) {
			val next = p5 + ctx.mS * 3
			if (layout.svfEdgeIsArm[e]) rowActive.fill(true, p5, next)
			p5 = next
		}
	}
	return rowActive
}

internal fun UnifiedCalibrationSolver.runStage3Irls(
	ctx: MapSolveContext,
	xStart: DoubleArray,
	nOuter: Int,
	stageMode: Int,
	baseWIrls: DoubleArray? = null,
	freezeBones: Boolean = false,
	freezeBoneLengthsOnly: Boolean = false,
): IrlsResult {
	require(stageMode == STAGE_BODY || stageMode == STAGE_ARM) {
		"runStage3Irls requires STAGE_BODY or STAGE_ARM, got $stageMode"
	}
	val stageIdx = if (stageMode == STAGE_BODY) ctx.layout.bodyIdx else ctx.layout.armIdx
	val rowActive = buildStageRowActiveMask(ctx, stageMode)
	var xCur = xStart.copyOf()
	for (localI in stageIdx.indices) {
		val g = stageIdx[localI]
		val isFrozen = (freezeBones && isFrozenBoneParam(ctx, g, boneLengthsOnly = false)) ||
			(freezeBoneLengthsOnly && isFrozenBoneParam(ctx, g, boneLengthsOnly = true))
		if (!isFrozen) {
			xCur[g] = xStart[g].coerceIn(ctx.lb[g] + 1e-9, ctx.ub[g] - 1e-9)
		}
	}
	val updateR3 = stageMode != STAGE_ARM
	val armsOnly = stageMode == STAGE_ARM
	updateFrozenWeights(ctx, xCur, updateR3Roll = updateR3, updateArmsOnly = armsOnly)
	evalResiduals(ctx, xCur, dataWeights = null, chainMask = BIT_ALL_WITH_TORSO, outRes = ctx.r0, stageMode = stageMode)

	val useGap2Body = stageMode == STAGE_BODY
	val rowIrlsScale = ctx.rowIrlsScale
	val wIrls = if (baseWIrls != null) baseWIrls.copyOf() else DoubleArray(ctx.nData) { 1.0 }
	for (i in 0 until ctx.nData) {
		if (rowActive[i]) {
			val sc = rowIrlsScale?.get(i) ?: 1.0
			val ar = abs(ctx.r0[i] * sc)
			wIrls[i] = if (ar <= 2.0) 1.0 else sqrt(2.0 / max(ar, 1e-12))
		}
	}
	if (useGap2Body) {
		updateInnerIrlsProjections(ctx, wIrls, ctx.r0)
	}
	try {
		for (it in 0 until nOuter) {
			xCur = runBoxLm(ctx, xCur, wIrls, huberK = 0.0, maxIter = if (it < nOuter - 1) 25 else 35, ftol = 1e-6, xtol = 1e-6, stageMode = stageMode, freezeBones = freezeBones, freezeBoneLengthsOnly = freezeBoneLengthsOnly)
			updateFrozenWeights(ctx, xCur, updateR3Roll = updateR3, updateArmsOnly = armsOnly)
			evalResiduals(ctx, xCur, dataWeights = null, chainMask = BIT_ALL_WITH_TORSO, outRes = ctx.r0, stageMode = stageMode)
			for (i in 0 until ctx.nData) {
				if (rowActive[i]) {
					val sc = rowIrlsScale?.get(i) ?: 1.0
					val u = (ctx.r0[i] * sc) / 2.5
					wIrls[i] = 1.0 / sqrt(1.0 + u * u)
				}
			}
			if (armsOnly) {
				applyArmBoutConsensusWeights(ctx, wIrls)
			}
			if (useGap2Body) {
				updateInnerIrlsProjections(ctx, wIrls, ctx.r0)
			}
		}
	} finally {
		if (useGap2Body) {
			ctx.r2FacIrls = null
			for (arr in ctx.coplW2) arr.fill(1.0)
		}
	}
	evalResiduals(ctx, xCur, dataWeights = null, chainMask = BIT_ALL_WITH_TORSO, outRes = ctx.r0, stageMode = stageMode)
	val c = 2.5
	var costData = 0.0
	for (i in 0 until ctx.nData) {
		val sc = rowIrlsScale?.get(i) ?: 1.0
		val wRow = 1.0 / (sc * sc)
		val u = (ctx.r0[i] * sc) / c
		costData += wRow * 0.5 * c * c * ln1p(u * u)
	}
	var costPrior = 0.0
	for (i in ctx.nData until ctx.nTot) {
		val v = ctx.r0[i]
		costPrior += 0.5 * v * v
	}
	return IrlsResult(xCur, costData + costPrior, wIrls)
}

private fun updateInnerIrlsProjections(ctx: MapSolveContext, wIrls: DoubleArray, r0: DoubleArray) {
	val mL = ctx.mL
	val rLayout = ctx.rLayout
	if (mL > 0 && (ctx.hasLegL || ctx.hasLegR)) {
		val mDiff = max(0, mL - 1)
		val facs = Array(2) { sideI ->
			val base = ctx.r2Fac[sideI]
			val hasLeg = if (sideI == 0) ctx.hasLegL else ctx.hasLegR
			if (!hasLeg) {
				base
			} else {
				var r2Ptr = rLayout.r236Start
				if (sideI == 1 && ctx.hasLegL) {
					r2Ptr += mL * 2 + mDiff * 2 + mL * 3 + (if (ctx.hasFootL) mL * 3 else 0)
				}
				val lamEff = DoubleArray(mL) { m ->
					val wx = wIrls[r2Ptr + 2 * m]
					val wz = wIrls[r2Ptr + 2 * m + 1]
					val wp = min(wx, wz)
					base.lam[m] * wp * wp
				}
				TridiagVarPro.factor(lamEff, base.kap)
			}
		}
		ctx.r2FacIrls = facs
	}
	if (ctx.torsoCfg.nSpineCoplSlots > 0 && mL > 0) {
		val layout = ctx.layout
		val driftRows = if (layout.enableDrift && layout.nFreeKnots > 0) layout.nDriftSlots * layout.nFreeKnots else 0
		val kstaRows = if (layout.idxArmKsta >= 0) 1 else 0
		val nCoh = ctx.slotTbl.torsoDyCohPairs.size + ctx.slotTbl.legDyCohSlots.size + ctx.slotTbl.legBilateralDyCohPairs.size
		var pPtr = rLayout.nData +
			15 +
			3 +
			layout.k +
			(2 * layout.k) +
			(3 * layout.nUVecs) +
			driftRows +
			kstaRows +
			nCoh +
			ctx.torsoCfg.nTorsoTwistPairs *
			mL +
			(if (ctx.torsoCfg.hasChestSagRoll) mL else 0)
		for (si in 0 until 2) {
			val sl = if (si == 0) UnifiedCalibrationSolver.SLOT_HIP else UnifiedCalibrationSolver.SLOT_WAIST
			val iSl = ctx.slotPos[sl]
			val activeSlot = if (si == 0) {
				iSl >= 0 && ctx.coresets.rtLower[UnifiedCalibrationSolver.SLOT_HIP] != null
			} else {
				layout.hasWaist && iSl >= 0 && ctx.coresets.rtLower[UnifiedCalibrationSolver.SLOT_WAIST] != null
			}
			if (!activeSlot) continue
			val invNorm = ctx.torsoCfg.coplNormInv[si]
			val w2Arr = ctx.coplW2[si]
			for (m in 0 until mL) {
				val rx = r0[pPtr + 2 * m]
				val rz = r0[pPtr + 2 * m + 1]
				val rStd = if (invNorm > 1e-12) kotlin.math.hypot(rx, rz) / invNorm else 0.0
				val u = rStd / 2.5
				w2Arr[m] = 1.0 / (1.0 + u * u)
			}
			pPtr += 2 * mL + 2
		}
	}
}

private fun UnifiedCalibrationSolver.applyArmBoutConsensusWeights(ctx: MapSolveContext, wIrls: DoubleArray) {
	val rLayout = ctx.rLayout
	var ptr = rLayout.r4Start
	val r0 = ctx.r0
	for (ad in ctx.activeArms) {
		val ma = ad.m
		val nCh = if (ad.hasChA) 6 else 3
		val nb = min(6, max(1, ma / 12))
		if (nb >= 3) {
			val chunkMed = DoubleArray(nb)
			val chunkCnt = IntArray(nb)
			val tmp = DoubleArray(max(1, nCh * ((ma + nb - 1) / nb + 2)))
			for (b in 0 until nb) {
				val lo = (b * ma) / nb
				val hi = ((b + 1) * ma) / nb
				var cnt = 0
				for (c in 0 until 3) {
					val base = ptr + c * ma
					for (m in lo until hi) {
						val av = abs(r0[base + m])
						if (av > 1e-9 && cnt < tmp.size) tmp[cnt++] = av
					}
				}
				if (cnt >= 3) {
					chunkMed[b] = IkMath.medianInPlace(tmp, cnt)
					chunkCnt[b] = cnt
				}
			}
			val validMeds = DoubleArray(nb)
			var nValid = 0
			for (b in 0 until nb) if (chunkCnt[b] >= 3) validMeds[nValid++] = chunkMed[b]
			if (nValid >= 3) {
				val gMed = IkMath.medianInPlace(validMeds, nValid)
				val scale = max(0.5, gMed)
				for (b in 0 until nb) {
					if (chunkCnt[b] < 3) continue
					val excess = max(0.0, chunkMed[b] - gMed) / scale
					val wb = (1.0 / sqrt(1.0 + excess * excess)).coerceIn(0.35, 1.0)
					if (wb < 0.999) {
						val lo = (b * ma) / nb
						val hi = ((b + 1) * ma) / nb
						for (c in 0 until nCh) {
							val base = ptr + c * ma
							for (m in lo until hi) wIrls[base + m] *= wb
						}
					}
				}
			}
		}
		ptr += nCh * ma
	}
}

internal fun UnifiedCalibrationSolver.runStage3Arms(
	ctx: MapSolveContext,
	xBodyOpt: DoubleArray,
	wIrlsBody: DoubleArray,
	freezeBoneLengthsOnly: Boolean = false,
): IrlsResult {
	if (ctx.layout.pA == 0) return IrlsResult(xBodyOpt, 0.0, wIrlsBody)
	updateFrozenWeights(ctx, xBodyOpt, updateR3Roll = false, updateArmsOnly = true)
	val xArmHuber = runBoxLm(ctx, xBodyOpt, dataWeights = null, huberK = 2.0, maxIter = 35, ftol = 1e-5, xtol = 1e-5, stageMode = STAGE_ARM, freezeBoneLengthsOnly = freezeBoneLengthsOnly)
	return runStage3Irls(ctx, xArmHuber, nOuter = 3, stageMode = STAGE_ARM, baseWIrls = wIrlsBody, freezeBoneLengthsOnly = freezeBoneLengthsOnly)
}

internal fun UnifiedCalibrationSolver.runStage3FloorFree(ctx: MapSolveContext): Stage3Result {
	// Stage 3A: Grounded body + legs solve with zero arm-chain feedback.
	// When saved calibrated proportions exist (CALIBRATED + fixedBoneLengths), lock bone lengths x[0..12]
	// while keeping floor/w6t free; leave RAW_DEFAULT / HEIGHT_SCALED_ONLY Auto-Mount completely free.
	val lockCalBones = ctx.useCalibratedFixedRatios
	val xFree0 = makeMapX0(ctx, ctx.yRefKin)
	updateFrozenWeights(ctx, xFree0, updateR3Roll = false)
	evalResiduals(ctx, xFree0, dataWeights = null, chainMask = BIT_R236, outRes = ctx.r0, stageMode = STAGE_BODY)
	val footSlideOldCm = computeFootSlideCm(ctx.r0, ctx.rLayout, ctx.mL, ctx.hasLegL, ctx.hasLegR, ctx.hasFootL, ctx.hasFootR, ctx.r2Fac)
	val xBodyHuber = runBoxLm(ctx, xFree0, dataWeights = null, huberK = 2.0, maxIter = 45, ftol = 1e-5, xtol = 1e-5, stageMode = STAGE_BODY, freezeBoneLengthsOnly = lockCalBones)
	val bodyIrls = runStage3Irls(ctx, xBodyHuber, nOuter = 3, stageMode = STAGE_BODY, freezeBoneLengthsOnly = lockCalBones)
	// Stage 3B: Floating arms conditioned on frozen Stage 3A body
	val finalIrls = runStage3Arms(ctx, bodyIrls.x, bodyIrls.wIrls, freezeBoneLengthsOnly = lockCalBones)
	val rawFloorOffsetM = finalIrls.x[ctx.layout.idxFloor] - ctx.yFloorHint
	val floorBranch = if (ctx.config.fixedBoneLengths) "fixed_bones_automount" else "floor_free"
	return Stage3Result(finalIrls.x, finalIrls.wIrls, floorBranch, rawFloorOffsetM, footSlideOldCm)
}

// -----------------------------------------------------------------------
// Stage 4: Single-Pass Newey-West Dispersion, R2 epScale Split & SVF Curvature
// -----------------------------------------------------------------------

internal fun UnifiedCalibrationSolver.accSeriesDispAndAutocorr(
	r0: DoubleArray,
	offset: Int,
	nSteps: Int,
	nCh: Int,
	acc4: DoubleArray, // [denom, num1, num2, activeCount]
	rowIrlsScale: DoubleArray? = null,
) {
	if (nSteps <= 0 || nCh <= 0) return
	for (t in 0 until nSteps) {
		val base = offset + t * nCh
		for (ch in 0 until nCh) {
			val idx = base + ch
			val v = r0[idx]
			val wRow = if (rowIrlsScale != null) {
				val sc = rowIrlsScale[idx]
				1.0 / (sc * sc)
			} else {
				1.0
			}
			if (abs(v) > 1e-9) acc4[3] += wRow
			acc4[0] += v * v
			if (t >= 1) acc4[1] += v * r0[idx - nCh]
			if (t >= 2) acc4[2] += v * r0[idx - 2 * nCh]
		}
	}
}

internal fun UnifiedCalibrationSolver.computeEpisodeDofScale(ep: IntArray, nEp: Int, weights: DoubleArray, mL: Int): Double {
	if (mL <= 1) return 1.0
	// Single continuous stance episode (zero foot steps): strictly less independent stance
	// replication than nEp >= 2, so apply conservative single-episode DoF inflation (~3.0x)
	// instead of dropping discontinuously to 1.0 and over-trusting floor-free yFloor_hat.
	if (nEp < 2) return 3.0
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
	if (gEff < 1.5) return 3.0 // dominant single bout with minor stray transition
	val dfEff = max(1.0, gEff - 1.0)
	val dofScale = gEff / dfEff // exact G / (G - 1)
	val tQuantSq = 1.0 + 1.5 / dfEff + 0.87 / (dfEff * dfEff) // exact 68.3% Student-t^2
	return (dofScale * tQuantSq).coerceIn(1.0, 8.0)
}

internal fun UnifiedCalibrationSolver.finalizeBlockInflate(acc4: DoubleArray, lenB: Int, dofRatio: Double): Double {
	if (lenB <= 0) return 1.0
	val denom = acc4[0]
	val denomW = if (acc4[3] > 0.0) max(1e-9, acc4[3]) else 1.0
	val msB = denom / denomW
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
	val bartlett = (1.0 + 2.0 * ((2.0 / 3.0) * max(0.0, rho1) + (1.0 / 3.0) * max(0.0, rho2))).coerceIn(1.0, 4.0)
	// Physical soft-tissue + IMU SVF4 floor: sigma_min = 0.70 * sqrt(0.50) ~= 0.495 m/s^2
	return (msB * dofRatio * bartlett).coerceIn(0.50, 12.0)
}

private fun UnifiedCalibrationSolver.fillLowerBlockDispersion(
	ctx: MapSolveContext,
	dofRatio: Double,
	inflate: DoubleArray,
	inflateLl: DoubleArray,
) {
	val r0 = ctx.r0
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
	var ptr = ctx.rLayout.r236Start
	for (sideI in 0 until 2) {
		val hasLeg = if (sideI == 0) ctx.hasLegL else ctx.hasLegR
		if (!hasLeg) continue
		val hasFoot = if (sideI == 0) ctx.hasFootL else ctx.hasFootR
		val accR2Side = if (sideI == 0) accR2L else accR2R
		accSeriesDispAndAutocorr(r0, ptr, mL, 2, accR2Side, ctx.rowIrlsScale)
		ptr += mL * 2
		accSeriesDispAndAutocorr(r0, ptr, mDiff, 2, accR2Side, ctx.rowIrlsScale)
		ptr += mDiff * 2
		if (sideI == 0) lenR2L += mL * 2 + mDiff * 2 else lenR2R += mL * 2 + mDiff * 2
		val nR6Ch = if (hasFoot) 6 else 3
		for (c in 0 until nR6Ch) {
			accSeriesDispAndAutocorr(r0, ptr, mL, 1, accR6, ctx.rowIrlsScale)
			ptr += mL
		}
		lenR6 += mL * nR6Ch
	}
	if (ctx.hasLegL || ctx.hasLegR) {
		accSeriesDispAndAutocorr(r0, ptr, mL, 1, accR3, ctx.rowIrlsScale) // R3_common
		lenR3 += mL
	}
	val wBuf = DoubleArray(mL)
	val infCap = 12.0
	if (lenR2L > 0) {
		val baseL = finalizeBlockInflate(accR2L, lenR2L, dofRatio)
		for (m in 0 until mL) wBuf[m] = ctx.coresets.lowerW[m] * ctx.coresets.lowerSpL[m]
		val epL = (baseL * computeEpisodeDofScale(ctx.epR2L, ctx.nEpR2L, wBuf, mL)).coerceIn(1.0, infCap)
		inflate[1] = epL
		inflateLl[1] = baseL
	}
	if (lenR2R > 0) {
		val baseR = finalizeBlockInflate(accR2R, lenR2R, dofRatio)
		for (m in 0 until mL) wBuf[m] = ctx.coresets.lowerW[m] * ctx.coresets.lowerSpR[m]
		val epR = (baseR * computeEpisodeDofScale(ctx.epR2R, ctx.nEpR2R, wBuf, mL)).coerceIn(1.0, infCap)
		inflate[2] = epR
		inflateLl[2] = baseR
	}
	if (lenR6 > 0) {
		val v = finalizeBlockInflate(accR6, lenR6, dofRatio)
		inflate[3] = v
		inflateLl[3] = v
	}
	if (lenR3 > 0) {
		val v = finalizeBlockInflate(accR3, lenR3, dofRatio)
		inflate[4] = v
		inflateLl[4] = v
	}
}

// Exact nonlinear curvature ratio kappa_e = max(0, crossE_e) / selfE_e and per-edge Newey-West
// dispersion inflation for R5 (zpSVF4) edges. Reuses precomputeSvfSinCos & precomputeHmdNeckAccelSvf.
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
	precomputeSvfSinCos(ctx, xEval, STAGE_ALL)
	precomputeHmdNeckAccelSvf(ctx, xEval[0], xEval[1])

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
		val edgeBoutOk = ctx.v5Bout?.svfEdgeOk?.get(e)
		for (m in 0 until mS) {
			if (!coresets.observed(m, pK, cK)) continue
			if (edgeBoutOk != null && !edgeBoutOk[m]) continue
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

// Single-pass Stage 4 dispersion: computes blockInflate (with R2 stance-episode epScale for
// y_floor_raw_sigma) and blockInflateLl (without epScale for llGamma) plus per-edge R5 curvature.
internal fun UnifiedCalibrationSolver.computeStage4Dispersion(
	ctx: MapSolveContext,
	xEval: DoubleArray,
	wIrlsEval: DoubleArray,
): Stage4Dispersion {
	val r0 = ctx.r0
	val rLayout = ctx.rLayout
	val dofRatio = ctx.nData.toDouble() / max(1, ctx.nData - ctx.pDim).toDouble()
	// [0]=R1, [1]=R2_L, [2]=R2_R, [3]=R6_Foot, [4]=R3_common, [5]=R4, [6]=R5
	val blockInflate = DoubleArray(7) { 1.0 }
	val blockInflateLl = DoubleArray(7) { 1.0 }
	val acc = DoubleArray(4)

	if (rLayout.r1Len > 0) {
		accSeriesDispAndAutocorr(r0, rLayout.r1Start, ctx.mH, 3, acc, ctx.rowIrlsScale)
		val v = finalizeBlockInflate(acc, rLayout.r1Len, dofRatio)
		blockInflate[0] = v
		blockInflateLl[0] = v
	}
	if (rLayout.r236Len > 0) {
		fillLowerBlockDispersion(ctx, dofRatio, blockInflate, blockInflateLl)
	}
	if (rLayout.r4Len > 0) {
		acc.fill(0.0)
		var ptr = rLayout.r4Start
		for (ad in ctx.activeArms) {
			val ma = ad.m
			val nCh = if (ad.hasChA) 6 else 3
			for (c in 0 until nCh) {
				accSeriesDispAndAutocorr(r0, ptr, ma, 1, acc)
				ptr += ma
			}
		}
		val v = finalizeBlockInflate(acc, rLayout.r4Len, dofRatio)
		blockInflate[5] = v
		blockInflateLl[5] = v
	}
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
			ptr++
		}
		val v = finalizeBlockInflate(acc, rLayout.r5Len, dofRatio)
		blockInflate[6] = v
		blockInflateLl[6] = v
	}

	val nSvfEdges = ctx.layout.svfEdges.size
	val svfEdgeKappa = DoubleArray(nSvfEdges) { 1.0 }
	val svfEdgeInflate = DoubleArray(nSvfEdges) { 1.0 }
	computeSvfEdgeCurvatureAndInflate(ctx, xEval, wIrlsEval, svfEdgeKappa, svfEdgeInflate)
	return Stage4Dispersion(blockInflate, blockInflateLl, svfEdgeKappa, svfEdgeInflate)
}

// -----------------------------------------------------------------------
// Stage 4: Central-Diff Jacobian, Decoupled Hessians, Cluster Scores & Laplace
// -----------------------------------------------------------------------

internal fun UnifiedCalibrationSolver.dotArrRange(cA: DoubleArray, cC: DoubleArray, st: Int, en: Int): Double {
	var s = 0.0
	for (i in st until en) s += cA[i] * cC[i]
	return s
}

internal fun UnifiedCalibrationSolver.accR236SubBlockDots(
	ctx: MapSolveContext,
	cA: DoubleArray,
	cC: DoubleArray,
	blockInflate: DoubleArray,
	blockInflateLl: DoubleArray,
	outSd3: DoubleArray,
) {
	val mL = ctx.mL
	val r2Len = mL * 2 + max(0, mL - 1) * 2
	var ptr = 0
	var sd = 0.0
	var sdDisp = 0.0
	var sdDispLl = 0.0
	if (ctx.hasLegL) {
		val sR2L = dotArrRange(cA, cC, ptr, ptr + r2Len)
		sd += sR2L
		sdDisp += blockInflate[1] * sR2L
		sdDispLl += blockInflateLl[1] * sR2L
		ptr += r2Len
		val r6LenL = mL * (if (ctx.hasFootL) 6 else 3)
		val sR6L = dotArrRange(cA, cC, ptr, ptr + r6LenL)
		val infR6L = blockInflate[3] * sR6L
		sd += sR6L
		sdDisp += infR6L
		sdDispLl += infR6L
		ptr += r6LenL
	}
	if (ctx.hasLegR) {
		val sR2R = dotArrRange(cA, cC, ptr, ptr + r2Len)
		sd += sR2R
		sdDisp += blockInflate[2] * sR2R
		sdDispLl += blockInflateLl[2] * sR2R
		ptr += r2Len
		val r6LenR = mL * (if (ctx.hasFootR) 6 else 3)
		val sR6R = dotArrRange(cA, cC, ptr, ptr + r6LenR)
		val infR6R = blockInflate[3] * sR6R
		sd += sR6R
		sdDisp += infR6R
		sdDispLl += infR6R
		ptr += r6LenR
	}
	if (ctx.hasLegL || ctx.hasLegR) {
		val sR3 = dotArrRange(cA, cC, ptr, ptr + mL)
		val infR3 = blockInflate[4] * sR3
		sd += sR3
		sdDisp += infR3
		sdDispLl += infR3
	}
	outSd3[0] = sd
	outSd3[1] = sdDisp
	outSd3[2] = sdDispLl
}

private fun UnifiedCalibrationSolver.accumulateBodyBodyHessians(
	ctx: MapSolveContext,
	disp: Stage4Dispersion,
	armBonePriorStartRel: Int,
	armBonePriorEndRel: Int,
	hDataBB: DoubleArray,
	hDataDispBB: DoubleArray,
	hDataDispLlBB: DoubleArray,
	hPriorBB: DoubleArray,
) {
	val layout = ctx.layout
	val rLayout = ctx.rLayout
	val pB = layout.pB
	val bodyIdx = layout.bodyIdx
	val r5EdgeLen = ctx.r5EdgeLen
	val nSvfEdges = layout.svfEdges.size
	val blockLens = ctx.blockLens
	val jBlocks = ctx.jBlocks
	val jR5Edges = ctx.jR5Edges
	val jHw = ctx.jHipWidthR5
	val sepLl = hDataDispLlBB !== hDataDispBB
	val dot3 = DoubleArray(3)

	for (bi in 0 until pB) {
		val a = bodyIdx[bi]
		val maskA = layout.paramMask[a]
		for (ci in bi until pB) {
			val c = bodyIdx[ci]
			val shared = maskA and layout.paramMask[c]
			if (shared == 0) continue
			var sd = 0.0
			var sdDisp = 0.0
			var sdDispLl = 0.0
			if ((shared and BIT_R1) != 0 && blockLens[0] > 0) {
				val sb = dotArrRange(jBlocks[0][a]!!, jBlocks[0][c]!!, 0, blockLens[0])
				val inf = disp.blockInflate[0] * sb
				sd += sb
				sdDisp += inf
				sdDispLl += inf
			}
			if ((shared and BIT_R236) != 0 && blockLens[1] > 0) {
				accR236SubBlockDots(ctx, jBlocks[1][a]!!, jBlocks[1][c]!!, disp.blockInflate, disp.blockInflateLl, dot3)
				sd += dot3[0]
				sdDisp += dot3[1]
				sdDispLl += dot3[2]
			}
			if ((shared and BIT_R5) != 0 && blockLens[3] > 0) {
				if (nSvfEdges > 0 && r5EdgeLen > 0) {
					for (e in 0 until nSvfEdges) {
						if (layout.svfEdgeIsArm[e]) continue
						val eA = jR5Edges[e][a] ?: continue
						val eC = jR5Edges[e][c] ?: continue
						val se = dotArrRange(eA, eC, 0, r5EdgeLen)
						val infE = disp.svfEdgeInflate[e] * se
						sd += disp.svfEdgeKappa[e] * se
						sdDisp += infE
						sdDispLl += infE
					}
				}
				if (ctx.hasHipWidthR5) {
					val shw = jHw[a] * jHw[c]
					sd += shw
					sdDisp += shw
					sdDispLl += shw
				}
			}
			val idxBC = bi * pB + ci
			val idxCB = ci * pB + bi
			hDataBB[idxBC] = sd
			hDataBB[idxCB] = sd
			hDataDispBB[idxBC] = sdDisp
			hDataDispBB[idxCB] = sdDisp
			if (sepLl) {
				hDataDispLlBB[idxBC] = sdDispLl
				hDataDispLlBB[idxCB] = sdDispLl
			}
			var sp = 0.0
			if ((shared and BIT_PRIOR) != 0 && blockLens[4] > 0) {
				val pA = jBlocks[4][a]!!
				val pC = jBlocks[4][c]!!
				sp += dotArrRange(pA, pC, 0, armBonePriorStartRel)
				if (armBonePriorEndRel < blockLens[4]) sp += dotArrRange(pA, pC, armBonePriorEndRel, blockLens[4])
			}
			if ((shared and BIT_TORSO_PRIOR) != 0 && blockLens[5] > 0) {
				sp += dotArrRange(jBlocks[5][a]!!, jBlocks[5][c]!!, 0, blockLens[5])
			}
			if (sp != 0.0) {
				hPriorBB[idxBC] = sp
				hPriorBB[idxCB] = sp
			}
		}
	}
}

private fun UnifiedCalibrationSolver.accumulateArmArmHessians(
	ctx: MapSolveContext,
	disp: Stage4Dispersion,
	hDataAA: DoubleArray,
	hDataDispAA: DoubleArray,
	hPriorAA: DoubleArray,
) {
	val layout = ctx.layout
	val pA = layout.pA
	val armIdx = layout.armIdx
	val r5EdgeLen = ctx.r5EdgeLen
	val nSvfEdges = layout.svfEdges.size
	val blockLens = ctx.blockLens
	val jBlocks = ctx.jBlocks
	val jR5Edges = ctx.jR5Edges

	for (ai in 0 until pA) {
		val a = armIdx[ai]
		val maskA = layout.paramMask[a]
		for (ci in ai until pA) {
			val c = armIdx[ci]
			val shared = maskA and layout.paramMask[c]
			if (shared == 0) continue
			var sd = 0.0
			var sdDisp = 0.0
			if ((shared and BIT_R4) != 0 && blockLens[2] > 0) {
				val sb = dotArrRange(jBlocks[2][a]!!, jBlocks[2][c]!!, 0, blockLens[2])
				sd += sb
				sdDisp += disp.blockInflate[5] * sb
			}
			if ((shared and BIT_R5) != 0 && blockLens[3] > 0 && nSvfEdges > 0 && r5EdgeLen > 0) {
				for (e in 0 until nSvfEdges) {
					if (!layout.svfEdgeIsArm[e]) continue
					val eA = jR5Edges[e][a] ?: continue
					val eC = jR5Edges[e][c] ?: continue
					val se = dotArrRange(eA, eC, 0, r5EdgeLen)
					sd += disp.svfEdgeKappa[e] * se
					sdDisp += disp.svfEdgeInflate[e] * se
				}
			}
			hDataAA[ai * pA + ci] = sd
			hDataAA[ci * pA + ai] = sd
			hDataDispAA[ai * pA + ci] = sdDisp
			hDataDispAA[ci * pA + ai] = sdDisp
			if ((shared and BIT_PRIOR) != 0 && blockLens[4] > 0) {
				val sp = dotArrRange(jBlocks[4][a]!!, jBlocks[4][c]!!, 0, blockLens[4])
				hPriorAA[ai * pA + ci] = sp
				hPriorAA[ci * pA + ai] = sp
			}
		}
	}
}

private fun UnifiedCalibrationSolver.accumulateArmBodyCrossHessian(
	ctx: MapSolveContext,
	disp: Stage4Dispersion,
	armBonePriorStartRel: Int,
	armBonePriorEndRel: Int,
	hTotAB: DoubleArray,
	hPriorAB: DoubleArray,
) {
	val layout = ctx.layout
	val rLayout = ctx.rLayout
	val pB = layout.pB
	val pA = layout.pA
	val bodyIdx = layout.bodyIdx
	val armIdx = layout.armIdx
	val r5EdgeLen = ctx.r5EdgeLen
	val nSvfEdges = layout.svfEdges.size
	val blockLens = ctx.blockLens
	val jBlocks = ctx.jBlocks
	val jR5Edges = ctx.jR5Edges

	for (ai in 0 until pA) {
		val a = armIdx[ai]
		val maskA = layout.paramMask[a]
		for (bi in 0 until pB) {
			val c = bodyIdx[bi]
			val shared = maskA and layout.paramMask[c]
			if (shared == 0) continue
			var sd = 0.0
			if ((shared and BIT_R4) != 0 && blockLens[2] > 0) sd += dotArrRange(jBlocks[2][a]!!, jBlocks[2][c]!!, 0, blockLens[2])
			if ((shared and BIT_R5) != 0 && blockLens[3] > 0 && nSvfEdges > 0 && r5EdgeLen > 0) {
				for (e in 0 until nSvfEdges) {
					if (!layout.svfEdgeIsArm[e]) continue
					val eA = jR5Edges[e][a] ?: continue
					val eC = jR5Edges[e][c] ?: continue
					sd += disp.svfEdgeKappa[e] * dotArrRange(eA, eC, 0, r5EdgeLen)
				}
			}
			val sp = if ((shared and BIT_PRIOR) != 0 && blockLens[4] > 0) {
				dotArrRange(jBlocks[4][a]!!, jBlocks[4][c]!!, armBonePriorStartRel, armBonePriorEndRel)
			} else {
				0.0
			}
			hPriorAB[ai * pB + bi] = sp
			hTotAB[ai * pB + bi] = sd + sp
		}
	}
}

internal fun UnifiedCalibrationSolver.accumulateDecoupledHessians(
	ctx: MapSolveContext,
	disp: Stage4Dispersion,
	hDataBB: DoubleArray,
	hDataDispBB: DoubleArray,
	hDataDispLlBB: DoubleArray,
	hPriorBB: DoubleArray,
	hDataAA: DoubleArray,
	hDataDispAA: DoubleArray,
	hPriorAA: DoubleArray,
	hTotAB: DoubleArray,
	hPriorAB: DoubleArray,
) {
	accumulateBodyBodyHessians(ctx, disp, 11, 15, hDataBB, hDataDispBB, hDataDispLlBB, hPriorBB)
	accumulateArmArmHessians(ctx, disp, hDataAA, hDataDispAA, hPriorAA)
	accumulateArmBodyCrossHessian(ctx, disp, 11, 15, hTotAB, hPriorAB)
}

private fun accClusterBlockRange(
	rLayout: ResidualLayout,
	colBlock: DoubleArray,
	r0: DoubleArray,
	gCluster: Array<DoubleArray>,
	subIdx: Int,
	rowOff: Int,
	len: Int,
) {
	val clusterIds = rLayout.clusterIds
	val clusterLocalId = rLayout.clusterLocalId
	for (i in 0 until len) {
		val rIdx = rowOff + i
		val lid = clusterLocalId[clusterIds[rIdx]]
		gCluster[lid][subIdx] += colBlock[i] * r0[rIdx]
	}
}

internal fun UnifiedCalibrationSolver.accumulateDecoupledClusterScores(
	ctx: MapSolveContext,
	gClusterB: Array<DoubleArray>,
	gClusterA: Array<DoubleArray>,
) {
	val layout = ctx.layout
	val rLayout = ctx.rLayout
	val r5EdgeLen = ctx.r5EdgeLen
	val nSvfEdges = layout.svfEdges.size
	val blockStarts = ctx.blockStarts
	val blockLens = ctx.blockLens
	val blockBits = ctx.blockBits
	val jBlocks = ctx.jBlocks
	val jR5Edges = ctx.jR5Edges
	val jHw = ctx.jHipWidthR5
	val r0 = ctx.r0

	for (bi in 0 until layout.pB) {
		val j = layout.bodyIdx[bi]
		val maskJ = layout.paramMask[j]
		for (b in 0 until 2) {
			if ((maskJ and blockBits[b]) != 0 && blockLens[b] > 0) {
				accClusterBlockRange(rLayout, jBlocks[b][j]!!, r0, gClusterB, bi, blockStarts[b], blockLens[b])
			}
		}
		if ((maskJ and BIT_R5) != 0 && blockLens[3] > 0) {
			val st = blockStarts[3]
			if (nSvfEdges > 0 && r5EdgeLen > 0) {
				for (e in 0 until nSvfEdges) {
					if (layout.svfEdgeIsArm[e]) continue
					val eCol = jR5Edges[e][j] ?: continue
					accClusterBlockRange(rLayout, eCol, r0, gClusterB, bi, st + e * r5EdgeLen, r5EdgeLen)
				}
			}
			if (ctx.hasHipWidthR5) {
				val hwIdx = st + nSvfEdges * r5EdgeLen
				if (hwIdx < st + blockLens[3]) {
					val lid = rLayout.clusterLocalId[rLayout.clusterIds[hwIdx]]
					gClusterB[lid][bi] += jHw[j] * r0[hwIdx]
				}
			}
		}
	}

	for (ai in 0 until layout.pA) {
		val j = layout.armIdx[ai]
		val maskJ = layout.paramMask[j]
		if ((maskJ and BIT_R4) != 0 && blockLens[2] > 0) {
			accClusterBlockRange(rLayout, jBlocks[2][j]!!, r0, gClusterA, ai, blockStarts[2], blockLens[2])
		}
		if ((maskJ and BIT_R5) != 0 && blockLens[3] > 0 && nSvfEdges > 0 && r5EdgeLen > 0) {
			val st = blockStarts[3]
			for (e in 0 until nSvfEdges) {
				if (!layout.svfEdgeIsArm[e]) continue
				val eCol = jR5Edges[e][j] ?: continue
				accClusterBlockRange(rLayout, eCol, r0, gClusterA, ai, st + e * r5EdgeLen, r5EdgeLen)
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
	val scales = DoubleArray(nClust) { 1.0 }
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
	val blockStarts = ctx.blockStarts
	val blockLens = ctx.blockLens
	val blockBits = ctx.blockBits
	val jBlocks = ctx.jBlocks
	val jR5Edges = ctx.jR5Edges
	val jHw = ctx.jHipWidthR5
	val r5EdgeLen = ctx.r5EdgeLen

	// Leave weighted floor-free residuals in ctx.r0 (consumed downstream for chi2PerDof)
	evalResiduals(ctx, xEval, dataWeights = wIrlsEval, chainMask = BIT_ALL_WITH_TORSO, outRes = ctx.r0, stageMode = STAGE_ALL)
	val disp = computeStage4Dispersion(ctx, xEval, wIrlsEval)

	for (b in 0 until 6) {
		if (b == 3) continue
		for (col in jBlocks[b]) col?.fill(0.0)
	}
	for (eCols in jR5Edges) {
		for (col in eCols) col?.fill(0.0)
	}
	if (jHw.isNotEmpty()) jHw.fill(0.0)

	for (j in 0 until ctx.pDim) {
		checkCalculation()
		val eps = if (j < 14 || j == layout.idxFloor) 1e-5 else 1e-4
		val xj = xEval[j]
		val xp = min(ctx.ub[j], xj + eps)
		val xm = max(ctx.lb[j], xj - eps)
		val step = xp - xm
		if (step < 1e-9) continue
		val maskJ = layout.paramMask[j]
		val edgeMaskJ = layout.r5EdgeMask[j]
		xEval[j] = xp
		evalResiduals(ctx, xEval, dataWeights = wIrlsEval, chainMask = maskJ, outRes = ctx.rPert, stageMode = STAGE_ALL, r5EdgeMask = edgeMaskJ)
		xEval[j] = xm
		evalResiduals(ctx, xEval, dataWeights = wIrlsEval, chainMask = maskJ, outRes = ctx.rTrial, stageMode = STAGE_ALL, r5EdgeMask = edgeMaskJ)
		xEval[j] = xj
		val invStep = 1.0 / step
		val rPert = ctx.rPert
		val rTrial = ctx.rTrial
		for (b in 0 until 6) {
			if (b == 3 || (maskJ and blockBits[b]) == 0 || blockLens[b] <= 0) continue
			val col = jBlocks[b][j] ?: continue
			val st = blockStarts[b]
			val len = blockLens[b]
			for (i in 0 until len) col[i] = (rPert[st + i] - rTrial[st + i]) * invStep
		}
		if ((maskJ and BIT_R5) != 0 && blockLens[3] > 0) {
			val r5St = blockStarts[3]
			for (e in jR5Edges.indices) {
				if (ctx.useR5EdgeFilter && (edgeMaskJ and (1L shl e)) == 0L) continue
				val col = jR5Edges[e][j] ?: continue
				val eSt = r5St + e * r5EdgeLen
				for (i in 0 until r5EdgeLen) col[i] = (rPert[eSt + i] - rTrial[eSt + i]) * invStep
			}
			if (ctx.hasHipWidthR5) {
				val hwIdx = r5St + jR5Edges.size * r5EdgeLen
				jHw[j] = (rPert[hwIdx] - rTrial[hwIdx]) * invStep
			}
		}
	}
	return disp
}

// Bug #6 SPD guard: zero-gradient isotropic diagonal floor (+0.16 = 1/2.5^2) strictly on
// phi parameters inside Laplace hPriorBB / hPriorAA ONLY. Preserves dead-still/unobserved
// SPD conditioning while keeping MAP 100% SO(2) left-yaw gauge equivariant.
private fun addPhiLaplacePriorFloor(layout: StateLayout, hPriorBB: DoubleArray, hPriorAA: DoubleArray) {
	val phiStart = layout.phiStart
	val phiEnd = phiStart + layout.k
	val pB = layout.pB
	for (bi in 0 until pB) {
		if (layout.bodyIdx[bi] in phiStart until phiEnd) hPriorBB[bi * pB + bi] += PHI_LAPLACE_PRIOR_FLOOR
	}
	val pA = layout.pA
	for (ai in 0 until pA) {
		if (layout.armIdx[ai] in phiStart until phiEnd) hPriorAA[ai * pA + ai] += PHI_LAPLACE_PRIOR_FLOOR
	}
}

private fun addRank1EyeCond(pB: Int, hWork: DoubleArray, gEyeB: DoubleArray, wEyeCond: Double) {
	for (a in 0 until pB) {
		val ga = gEyeB[a]
		if (ga == 0.0) continue
		val aOff = a * pB
		for (c in 0 until pB) {
			val gc = gEyeB[c]
			if (gc != 0.0) hWork[aOff + c] += wEyeCond * ga * gc
		}
	}
}

private fun loadAndRegSum(n: Int, a: DoubleArray, b: DoubleArray?, hWork: DoubleArray) {
	val nn = n * n
	if (b != null) {
		for (idx in 0 until nn) hWork[idx] = a[idx] + b[idx]
	} else {
		System.arraycopy(a, 0, hWork, 0, nn)
	}
	for (j in 0 until n) hWork[j * n + j] += 1e-8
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
	val hDataAA = DoubleArray(pA * pA) // local only; omitted from LaplaceState
	val hDataDispAA = DoubleArray(pA * pA)
	val hPriorAA = DoubleArray(pA * pA)
	val hTotAB = DoubleArray(pA * pB)
	val hPriorAB = DoubleArray(pA * pB)
	val sameR2Inflate = rLayout.r236Len <= 0 ||
		(abs(disp.blockInflate[1] - disp.blockInflateLl[1]) <= 1e-12 && abs(disp.blockInflate[2] - disp.blockInflateLl[2]) <= 1e-12)
	val hDataDispLlBB = if (sameR2Inflate) hDataDispBB else DoubleArray(pB * pB)
	accumulateDecoupledHessians(ctx, disp, hDataBB, hDataDispBB, hDataDispLlBB, hPriorBB, hDataAA, hDataDispAA, hPriorAA, hTotAB, hPriorAB)
	addPhiLaplacePriorFloor(layout, hPriorBB, hPriorAA)

	val nClustB = rLayout.nClustB
	val nClustA = rLayout.nClustA
	val gClusterB = Array(nClustB) { DoubleArray(pB) }
	val gClusterA = Array(nClustA) { DoubleArray(pA) }
	accumulateDecoupledClusterScores(ctx, gClusterB, gClusterA)

	val activeClusterIdxB = IntArray(nClustB)
	val (activeClustersB, clusterScaleB) = buildClusterMeatScales(nClustB, pB, rLayout.nFamilies, gClusterB, rLayout.bodyClusterFamilyId, activeClusterIdxB)
	val activeClusterIdxA = IntArray(nClustA)
	val (activeClustersA, clusterScaleA) = buildClusterMeatScales(nClustA, pA, rLayout.nFamilies, gClusterA, rLayout.armClusterFamilyId, activeClusterIdxA)

	val gEye = DoubleArray(pDim)
	val gEyeB = DoubleArray(pB)
	val wEyeCond = 1.0 / (1e-4 * 1e-4)
	for (bIdx in intArrayOf(1, 2, 4, 6, 7, 8)) {
		gEye[bIdx] = 1.0
		gEyeB[layout.paramToSubIdx[bIdx]] = 1.0
	}

	// Factor body precision P_BB and conditional/prior body Cholesky factors (pB x pB)
	val lPostBB = DoubleArray(pB * pB)
	val lPostBBCond = DoubleArray(pB * pB)
	val lPriorBB = DoubleArray(pB * pB)
	val lPriorBBCond = DoubleArray(pB * pB)
	loadAndRegSum(pB, hDataBB, hPriorBB, ctx.hWork)
	val okLPostBB = IkMath.solveSpdCholeskyInPlace(pB, ctx.hWork, ctx.dummyRhs, ctx.dummyX, lPostBB, regEps = 1e-12)
	var okLPostBBCond = okLPostBB
	var okLPriorBB = false
	var okLPriorBBCond = false
	if (factorEyeCond) {
		addRank1EyeCond(pB, ctx.hWork, gEyeB, wEyeCond)
		okLPostBBCond = IkMath.solveSpdCholeskyInPlace(pB, ctx.hWork, ctx.dummyRhs, ctx.dummyX, lPostBBCond, regEps = 1e-12)
		loadAndRegSum(pB, hPriorBB, null, ctx.hWork)
		okLPriorBB = IkMath.solveSpdCholeskyInPlace(pB, ctx.hWork, ctx.dummyRhs, ctx.dummyX, lPriorBB, regEps = 1e-12)
		addRank1EyeCond(pB, ctx.hWork, gEyeB, wEyeCond)
		okLPriorBBCond = IkMath.solveSpdCholeskyInPlace(pB, ctx.hWork, ctx.dummyRhs, ctx.dummyX, lPriorBBCond, regEps = 1e-12)
	}

	// Factor downstream arm precision H_AA and arm prior H_prior_AA (pA x pA)
	val lPostAA = DoubleArray(pA * pA)
	val lPriorAA = DoubleArray(pA * pA)
	var okLPostAA = true
	var okLPriorAA = (pA == 0)
	if (pA > 0) {
		loadAndRegSum(pA, hDataAA, hPriorAA, ctx.hWork)
		okLPostAA = IkMath.solveSpdCholeskyInPlace(pA, ctx.hWork, ctx.dummyRhs, ctx.dummyX, lPostAA, regEps = 1e-12)
		if (factorEyeCond) {
			loadAndRegSum(pA, hPriorAA, null, ctx.hWork)
			okLPriorAA = IkMath.solveSpdCholeskyInPlace(pA, ctx.hWork, ctx.dummyRhs, ctx.dummyX, lPriorAA, regEps = 1e-12)
		}
	}

	return LaplaceState(
		pDim, pB, pA, layout.bodyIdx, layout.armIdx,
		hDataBB, hDataDispBB, hDataDispLlBB, hPriorBB, hDataDispAA, hPriorAA, hTotAB, hPriorAB,
		gClusterB, clusterScaleB, activeClusterIdxB, activeClustersB,
		gClusterA, clusterScaleA, activeClusterIdxA, activeClustersA,
		lPostBB, okLPostBB, lPostBBCond, okLPostBBCond, lPriorBB, okLPriorBB, lPriorBBCond, okLPriorBBCond,
		lPostAA, okLPostAA, lPriorAA, okLPriorAA,
		gEye, gEyeB, wEyeCond,
	)
}

// -----------------------------------------------------------------------
// Stage 4: Deduplicated Laplace Sandwich & Lower-Leg Observability Queries
// -----------------------------------------------------------------------

private fun evalBlockSandwichVar(
	dim: Int,
	v: DoubleArray,
	z: DoubleArray,
	activeCount: Int,
	activeIdx: IntArray,
	gCluster: Array<DoubleArray>,
	clusterScale: DoubleArray,
	hPrior: DoubleArray,
	hDataDisp: DoubleArray,
	extraPriorQuad: Double,
	out3: DoubleArray, // [varNaive, meatQuad, varDisp]
) {
	var dot = 0.0
	for (i in 0 until dim) dot += v[i] * z[i]
	var meatQuad = 0.0
	for (ci in 0 until activeCount) {
		val cid = activeIdx[ci]
		val gc = gCluster[cid]
		var d = 0.0
		for (i in 0 until dim) d += gc[i] * z[i]
		meatQuad += clusterScale[cid] * d * d
	}
	var priorQuad = 0.0
	var dispDataQuad = 0.0
	for (a in 0 until dim) {
		var hpz = 0.0
		var hdz = 0.0
		val aOff = a * dim
		for (c in 0 until dim) {
			val zc = z[c]
			hpz += hPrior[aOff + c] * zc
			hdz += hDataDisp[aOff + c] * zc
		}
		val za = z[a]
		priorQuad += za * hpz
		dispDataQuad += za * hdz
	}
	val pq = max(0.0, priorQuad + extraPriorQuad)
	out3[0] = max(0.0, dot)
	out3[1] = meatQuad + pq
	out3[2] = max(0.0, dispDataQuad) + pq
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

	val sA = lap.sandOutA
	sA[0] = 0.0
	sA[1] = 0.0
	sA[2] = 0.0
	if (anyA && pA > 0) {
		val okA = lap.okLPostAA && IkMath.solveFromCholeskyInPlace(pA, lap.lPostAA, vA, zA)
		if (okA) {
			for (bi in 0 until pB) {
				var sub = 0.0
				for (ai in 0 until pA) sub += lap.hTotAB[ai * pB + bi] * zA[ai]
				vB[bi] -= sub
			}
			evalBlockSandwichVar(pA, vA, zA, lap.activeClustersA, lap.activeClusterIdxA, lap.gClusterA, lap.clusterScaleA, lap.hPriorAA, lap.hDataDispAA, 0.0, sA)
		} else {
			zA.fill(0.0)
			sA[0] = 1e-4
			sA[1] = 1e-4
			sA[2] = 1e-4
		}
	} else if (pA > 0) {
		zA.fill(0.0)
	}

	var dotFl = 0.0
	if (floorTie != null && floorTie.active && !addEyeCond) {
		val uDisp = floorTie.uDisp
		for (bi in 0 until pB) dotFl += vB[bi] * uDisp[bi]
	}

	val sB = lap.sandOutB
	val okB = okFacBB && IkMath.solveFromCholeskyInPlace(pB, lFacBB, vB, zB)
	if (okB) {
		var extraEye = 0.0
		if (addEyeCond) {
			var gz = 0.0
			for (bi in 0 until pB) gz += lap.gEyeB[bi] * zB[bi]
			extraEye = lap.wEyeCond * gz * gz
		}
		evalBlockSandwichVar(pB, vB, zB, lap.activeClustersB, lap.activeClusterIdxB, lap.gClusterB, lap.clusterScaleB, lap.hPriorBB, lap.hDataDispBB, extraEye, sB)
	} else {
		zB.fill(0.0)
		sB[0] = 1e-4
		sB[1] = 0.0
		sB[2] = 0.0
	}

	for (bi in 0 until pB) zPost[lap.bodyIdx[bi]] = zB[bi]
	for (ai in 0 until pA) zPost[lap.armIdx[ai]] = zA[ai]

	val varNaive = max(1e-12, sB[0] + sA[0])
	val varFree = max(varNaive, max(sB[1] + sA[1], sB[2] + sA[2]))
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
	val extraUp = wUpperCond * (zBOut[b1] * zBOut[b1] + zBOut[b2] * zBOut[b2] + zBOut[b4] * zBOut[b4] + zBOut[b6] * zBOut[b6])
	val sB = lap.sandOutB
	evalBlockSandwichVar(pB, vB, zBOut, lap.activeClustersB, lap.activeClusterIdxB, lap.gClusterB, lap.clusterScaleB, lap.hPriorBB, lap.hDataDispLlBB, extraUp, sB)
	return max(max(1e-12, sB[0]), max(sB[1], sB[2]))
}

internal fun UnifiedCalibrationSolver.queryLaplaceObs(
	lap: LaplaceState,
	solveBones: Boolean = true,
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
	val gamma = (1.0 - min(varPostForGamma, var0) / var0).coerceIn(0.0, 1.0)
	return sqrt(varPost) to gamma
}

private fun addUpperChainCondDiag(pB: Int, hWork: DoubleArray, wUpCond: Double, b1: Int, b2: Int, b4: Int, b6: Int) {
	hWork[b1 * pB + b1] += wUpCond
	hWork[b2 * pB + b2] += wUpCond
	hWork[b4 * pB + b4] += wUpCond
	hWork[b6 * pB + b6] += wUpCond
}

// Compute upper-chain-conditioned lower-leg observability gLl directly from floor-free body
// Laplace Hessians. Reuses ctx.aMat (lPostUp) and ctx.lMat (lPriorUp) unused after Stage 3
// (-558 KiB peak heap) while leaving lap.lPostBBCond / lap.lPriorBBCond immutable.
internal fun UnifiedCalibrationSolver.computeLowerLegObsFromLaplace(ctx: MapSolveContext, lap: LaplaceState): Double {
	val layout = ctx.layout
	val pB = lap.pB
	val b1 = layout.paramToSubIdx[1]
	val b2 = layout.paramToSubIdx[2]
	val b4 = layout.paramToSubIdx[4]
	val b6 = layout.paramToSubIdx[6]
	val b7 = layout.paramToSubIdx[7]
	val b8 = layout.paramToSubIdx[8]
	val wUpCond = 1.0 / (1e-4 * 1e-4)
	val lPostUp = ctx.aMat
	val lPriorUp = ctx.lMat

	loadAndRegSum(pB, lap.hDataBB, lap.hPriorBB, ctx.hWork)
	addUpperChainCondDiag(pB, ctx.hWork, wUpCond, b1, b2, b4, b6)
	val okLPostUp = IkMath.solveSpdCholeskyInPlace(pB, ctx.hWork, ctx.dummyRhs, ctx.dummyX, lPostUp, regEps = 1e-12)

	loadAndRegSum(pB, lap.hPriorBB, null, ctx.hWork)
	addUpperChainCondDiag(pB, ctx.hWork, wUpCond, b1, b2, b4, b6)
	val okLPriorUp = IkMath.solveSpdCholeskyInPlace(pB, ctx.hWork, ctx.dummyRhs, ctx.dummyX, lPriorUp, regEps = 1e-12)

	val qvB = DoubleArray(pB)
	qvB[b7] = 1.0
	qvB[b8] = 1.0
	val varLlKin = evalLaplacePostVarCondUpper(lap, qvB, lPostUp, okLPostUp, wUpCond, b1, b2, b4, b6, lap.zBWork)
	val varLlPrior = if (okLPriorUp && IkMath.solveFromCholeskyInPlace(pB, lPriorUp, qvB, lap.zBWork)) {
		var dot = 0.0
		for (j in 0 until pB) dot += qvB[j] * lap.zBWork[j]
		max(1e-12, dot)
	} else {
		max(varLlKin, 1e-4)
	}
	return (1.0 - min(varLlKin, varLlPrior) / varLlPrior).coerceIn(0.0, 1.0)
}

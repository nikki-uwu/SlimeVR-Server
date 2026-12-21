package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SolveConfig
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.StandAnchorResult
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

// -----------------------------------------------------------------------
// Stage 3 & 4 (Brick 4A): MAP State/Residual Layout, Context, Kinematics,
// Frozen Outer-Loop Weights, and R1..R8 Residual Evaluators.
// Strictly acyclic: depends only on Brick 2, Brick 3, CalibrationSig28,
// IkMath, PostureAndStandingState, and UnifiedCalibrationSolver DTOs.
// -----------------------------------------------------------------------

internal const val BIT_TORSO_PRIOR = 32
internal const val BIT_ALL_WITH_TORSO = UnifiedCalibrationSolver.BIT_ALL or BIT_TORSO_PRIOR

internal fun UnifiedCalibrationSolver.buildSplineBasis(tEval: DoubleArray, knotT: DoubleArray, fixedKnotIdx: Int): DoubleArray {
	val m = tEval.size
	val nK = knotT.size
	val nFree = max(0, nK - 1)
	if (nFree == 0 || m == 0) return DoubleArray(0)
	val out = DoubleArray(m * nFree)
	val freeCols = IntArray(nFree)
	var fp = 0
	for (j in 0 until nK) if (j != fixedKnotIdx && fp < nFree) freeCols[fp++] = j
	val fullRow = DoubleArray(nK)
	for (i in 0 until m) {
		val tv = tEval[i]
		fullRow.fill(0.0)
		if (tv <= knotT[0]) {
			fullRow[0] = 1.0
		} else if (tv >= knotT[nK - 1]) {
			fullRow[nK - 1] = 1.0
		} else {
			for (k in 0 until nK - 1) {
				val t0 = knotT[k]
				val t1 = knotT[k + 1]
				val inSeg = if (k == nK - 2) (tv >= t0 && tv <= t1) else (tv >= t0 && tv < t1)
				if (inSeg) {
					val w = (tv - t0) / max(t1 - t0, 1e-9)
					fullRow[k] += 1.0 - w
					fullRow[k + 1] += w
					break
				}
			}
		}
		val base = i * nFree
		for (c in 0 until nFree) out[base + c] = fullRow[freeCols[c]]
	}
	return out
}

internal class StateLayout(
	val activeSlots: IntArray,
	val slotPos: IntArray, // MAX_BODY_SLOTS -> 0..K-1 or -1
	val svfEdges: List<Pair<Int, Int>>,
	val hasWaist: Boolean,
	val nKnots: Int,
	val knotT: DoubleArray,
	val fixedKnotIdx: Int,
	val enableDrift: Boolean,
	val solveBones: Boolean = true,
	val driftSlotIndex: IntArray, // length K: 0..nDriftSlots-1 or -1 if optical or drift-locked
	val nDriftSlots: Int,
	val hasAnyArm: Boolean = false,
) {
	val k: Int = activeSlots.size
	val bonesStart: Int = 0
	val bonesEnd: Int = if (solveBones) UnifiedCalibrationSolver.NUM_BONES else 0
	val idxFloor: Int = bonesEnd
	val idxPsi0: Int = idxFloor + 1
	val idxW6t: Int = idxPsi0 + 1
	val phiStart: Int = idxW6t + 1
	val dyStart: Int = phiStart + k
	val dxzStart: Int = dyStart + k
	val uEdgesStart: Int = dxzStart + 2 * k
	val nUVecs: Int = svfEdges.sumOf { if (it.first == UnifiedCalibrationSolver.SLOT_HMD) 1 else 2 }
	val driftStart: Int = uEdgesStart + 3 * nUVecs
	val nFreeKnots: Int = if (enableDrift && nKnots > 1) nKnots - 1 else 0
	val driftEnd: Int = driftStart + nDriftSlots * nFreeKnots
	val idxArmKsta: Int = if (hasAnyArm) driftEnd else -1
	val nParams: Int = if (hasAnyArm) driftEnd + 1 else driftEnd
	val freeCols: IntArray = IntArray(nFreeKnots)

	// Exact chain dependency bitmask per parameter for bit-exact block-sparse Jacobian evaluation
	val paramMask: IntArray = IntArray(nParams)
	val r5EdgeMask: LongArray = LongArray(nParams)
	val svfEdgeIsArm: BooleanArray = BooleanArray(svfEdges.size)
	val armSvfSlotMask: Int
	val hasHmdArmSvfEdge: Boolean
	val isArmParam: BooleanArray = BooleanArray(nParams)
	val bodyIdx: IntArray
	val armIdx: IntArray
	val pB: Int
	val pA: Int
	val maxStageDim: Int
	val paramToSubIdx: IntArray = IntArray(nParams)

	init {
		var fp = 0
		for (j in 0 until nKnots) if (j != fixedKnotIdx && fp < nFreeKnots) freeCols[fp++] = j
		val bR236P = UnifiedCalibrationSolver.BIT_R236 or UnifiedCalibrationSolver.BIT_PRIOR
		val bR4P = UnifiedCalibrationSolver.BIT_R4 or UnifiedCalibrationSolver.BIT_PRIOR
		val bR5P = UnifiedCalibrationSolver.BIT_R5 or UnifiedCalibrationSolver.BIT_PRIOR
		val nEdges = svfEdges.size
		val allEdgesMask = if (nEdges <= 62) (if (nEdges == 0) 0L else (1L shl nEdges) - 1L) else -1L
		var hmdEdgeMask = 0L
		val slotEdgeMask = LongArray(UnifiedCalibrationSolver.MAX_BODY_SLOTS)
		if (nEdges > 62) {
			hmdEdgeMask = -1L
			slotEdgeMask.fill(-1L)
		} else {
			for (e in 0 until nEdges) {
				val bit = 1L shl e
				val (pK, cK) = svfEdges[e]
				if (pK == UnifiedCalibrationSolver.SLOT_HMD) {
					hmdEdgeMask = hmdEdgeMask or bit
				} else if (pK >= 0) {
					slotEdgeMask[pK] = slotEdgeMask[pK] or bit
				}
				if (cK >= 0) slotEdgeMask[cK] = slotEdgeMask[cK] or bit
			}
		}
		if (solveBones) {
			paramMask[0] = UnifiedCalibrationSolver.BIT_ALL // L_head (does not touch torso prior)
			paramMask[1] = UnifiedCalibrationSolver.BIT_ALL // L_neck (does not touch torso prior)
			r5EdgeMask[0] = hmdEdgeMask
			r5EdgeMask[1] = hmdEdgeMask
			for (j in 2..8) {
				paramMask[j] = if (j == 5) (bR236P or UnifiedCalibrationSolver.BIT_R5) else bR236P
			}
			for (j in 9..12) {
				paramMask[j] = bR4P
				isArmParam[j] = true
			}
		}
		paramMask[idxFloor] = bR236P
		paramMask[idxPsi0] = UnifiedCalibrationSolver.BIT_R236 or UnifiedCalibrationSolver.BIT_R4 or bR5P or BIT_TORSO_PRIOR
		r5EdgeMask[idxPsi0] = allEdgesMask
		paramMask[idxW6t] = (if (!hasWaist) (UnifiedCalibrationSolver.BIT_R236 or UnifiedCalibrationSolver.BIT_R4) else 0) or UnifiedCalibrationSolver.BIT_PRIOR

		for (i in 0 until k) {
			val slot = activeSlots[i]
			val isArmSlot = slot == UnifiedCalibrationSolver.SLOT_L_UA || slot == UnifiedCalibrationSolver.SLOT_R_UA
			val sm = when (slot) {
				UnifiedCalibrationSolver.SLOT_CHEST, UnifiedCalibrationSolver.SLOT_HIP, UnifiedCalibrationSolver.SLOT_WAIST ->
					UnifiedCalibrationSolver.BIT_R236 or UnifiedCalibrationSolver.BIT_R4 or bR5P or BIT_TORSO_PRIOR

				UnifiedCalibrationSolver.SLOT_L_UA, UnifiedCalibrationSolver.SLOT_R_UA ->
					UnifiedCalibrationSolver.BIT_R4 or bR5P

				else -> UnifiedCalibrationSolver.BIT_R236 or bR5P
			}
			val se = slotEdgeMask[slot]
			paramMask[phiStart + i] = sm
			paramMask[dyStart + i] = sm
			paramMask[dxzStart + 2 * i] = sm
			paramMask[dxzStart + 2 * i + 1] = sm
			r5EdgeMask[phiStart + i] = se
			r5EdgeMask[dyStart + i] = se
			r5EdgeMask[dxzStart + 2 * i] = se
			r5EdgeMask[dxzStart + 2 * i + 1] = se
			if (isArmSlot) {
				isArmParam[phiStart + i] = true
				isArmParam[dyStart + i] = true
				isArmParam[dxzStart + 2 * i] = true
				isArmParam[dxzStart + 2 * i + 1] = true
			}
			val dsi = driftSlotIndex[i]
			if (dsi >= 0 && nFreeKnots > 0) {
				val base = driftStart + dsi * nFreeKnots
				for (c in 0 until nFreeKnots) {
					paramMask[base + c] = sm
					r5EdgeMask[base + c] = se
					if (isArmSlot) isArmParam[base + c] = true
				}
			}
		}
		for (j in uEdgesStart until driftStart) paramMask[j] = bR5P
		if (idxArmKsta >= 0) {
			paramMask[idxArmKsta] = bR4P
			isArmParam[idxArmKsta] = true
		}

		var armMaskTmp = 0
		var hmdArmTmp = false
		var uArmPtr = uEdgesStart
		for (e in svfEdges.indices) {
			val (pK, cK) = svfEdges[e]
			val isArm = cK == UnifiedCalibrationSolver.SLOT_L_UA || cK == UnifiedCalibrationSolver.SLOT_R_UA
			svfEdgeIsArm[e] = isArm
			val nU = if (pK == UnifiedCalibrationSolver.SLOT_HMD) 3 else 6
			val eBit = if (nEdges <= 62) (1L shl e) else -1L
			for (c in 0 until nU) {
				r5EdgeMask[uArmPtr + c] = eBit
				if (isArm) isArmParam[uArmPtr + c] = true
			}
			if (isArm) {
				if (pK == UnifiedCalibrationSolver.SLOT_HMD) {
					hmdArmTmp = true
				} else if (pK >= 0) {
					armMaskTmp = armMaskTmp or (1 shl pK)
				}
				if (cK >= 0) armMaskTmp = armMaskTmp or (1 shl cK)
			}
			uArmPtr += nU
		}
		armSvfSlotMask = armMaskTmp
		hasHmdArmSvfEdge = hmdArmTmp

		var cntB = 0
		var cntA = 0
		for (j in 0 until nParams) if (isArmParam[j]) cntA++ else cntB++
		pB = cntB
		pA = cntA
		maxStageDim = max(pB, pA)
		bodyIdx = IntArray(pB)
		armIdx = IntArray(pA)
		var bi = 0
		var ai = 0
		for (j in 0 until nParams) {
			if (isArmParam[j]) {
				paramToSubIdx[j] = ai
				armIdx[ai++] = j
			} else {
				paramToSubIdx[j] = bi
				bodyIdx[bi++] = j
			}
		}
	}
}

internal class ResidualLayout(
	val r1Start: Int,
	val r1Len: Int,
	val r236Start: Int,
	val r236Len: Int,
	val r4Start: Int,
	val r4Len: Int,
	val r5Start: Int,
	val r5Len: Int,
	val nData: Int,
	val nPrior: Int,
	val clusterIds: IntArray, // length nData
	val nClusters: Int,
	val clusterFamilyId: IntArray,
	val clusterIsArm: BooleanArray,
	val clusterLocalId: IntArray,
	val bodyClusterFamilyId: IntArray,
	val armClusterFamilyId: IntArray,
	val nClustB: Int,
	val nClustA: Int,
	val nFamilies: Int,
	val nTorsoPrior: Int = 0,
) {
	val nTotal: Int = nData + nPrior
	val nScalarPrior: Int = nPrior - nTorsoPrior
	val torsoPriorStart: Int = nData + nScalarPrior
}

internal class LowerWeightTables(
	val r2Fac: Array<TridiagVarPro>,
	val sqrtLowerW: DoubleArray,
	val sqrtWSpL: DoubleArray,
	val sqrtWSpR: DoubleArray,
	val r3WeightCommon: DoubleArray,
	val r3FracL: DoubleArray,
)

internal class TorsoPriorConfig(
	val nTorsoTwistPairs: Int,
	val hasChestSagRoll: Boolean,
	val nSpineCoplSlots: Int,
	val invCoplSig: Double,
	val twistNormInv: Double,
	val sagRollNormInv: Double,
	val coplNormInv: DoubleArray,
)

internal class SlotPriorTables(
	val sigDyArr: DoubleArray,
	val sigDxArr: DoubleArray,
	val sigDzArr: DoubleArray,
	val driftKnotDt: DoubleArray,
	val driftIsBreak: BooleanArray,
	val driftInvSigBias: Double,
	val driftInvQBi: Double,
	val driftInvSigJump: Double,
	val torsoDyCohPairs: Array<IntArray>,
	val legDyCohSlots: IntArray,
	val legBilateralDyCohPairs: Array<IntArray>,
)

internal class BonePriorSpec(
	val hTarget: Double,
	val lHeadRef: Double,
	val sigHead: Double,
	val sigDSpl: Double,
	val dSplTarget: Double,
	val neckRatio: Double,
	val spRatio: Double,
	val hipRatio: Double,
	val wHipRatio: Double,
	val thRatio: Double,
	val tiRatio: Double,
	val ankRatio: Double,
	val tiThRatio: Double,
	val wShRatio: Double,
	val sigWShRatio: Double,
	val dShRatio: Double,
	val uaRatio: Double,
	val laRatio: Double,
)

internal class MapSolveContext(
	val activeSlots: IntArray,
	val slotIsImu: BooleanArray,
	val slotHasAccel: BooleanArray,
	val quarantinedMask: Int,
	val stand: StandAnchorResult,
	val coresets: ChainCoresets,
	val s1Init: S1InitResult,
	val config: SolveConfig,
	val layout: StateLayout,
	val rLayout: ResidualLayout,
	val fixedBonesRef: DoubleArray?,
	val useCalibratedFixedRatios: Boolean,
	var lowerTbl: LowerWeightTables,
	val torsoCfg: TorsoPriorConfig,
	val slotTbl: SlotPriorTables,
	val bonePriorSpec: BonePriorSpec,
	val headEpGroups: ArrayList<IntArray>,
	val bH: DoubleArray,
	val bL: DoubleArray,
	val bS: DoubleArray,
	val swS: DoubleArray,
	val hasLegL: Boolean,
	val hasLegR: Boolean,
	val hasFootL: Boolean,
	val hasFootR: Boolean,
	val activeArms: List<ArmCoresetData>,
	val hasHipWidthR5: Boolean,
	val yFloorHint: Double,
	val yRefKin: Double,
	val calibratedWShM: Double,
	val firstSpliceBreakMap: Double,
	val epR2L: IntArray,
	val nEpR2L: Int,
	val epR2R: IntArray,
	val nEpR2R: Int,
	val uEdgePrior: DoubleArray,
	val lb: DoubleArray,
	val ub: DoubleArray,
	val allocJacobian: Boolean = true,
) {
	var v5Bout: V5BoutMasks? = null
	val k: Int = layout.k
	val slotPos: IntArray = layout.slotPos
	val solveBones: Boolean = true
	var enableDyCoherence: Boolean = config.fixedBoneLengths
	val pDim: Int = layout.nParams
	val maxStageDim: Int = layout.maxStageDim
	val nFreeK: Int = layout.nFreeKnots
	val freeCols: IntArray = layout.freeCols
	val nData: Int = rLayout.nData
	val nTot: Int = rLayout.nTotal
	val mH: Int = coresets.mHead
	val mL: Int = coresets.mLower
	val mS: Int = coresets.mSvf
	val r2Fac: Array<TridiagVarPro> get() = lowerTbl.r2Fac
	val driftIsBreak: BooleanArray get() = slotTbl.driftIsBreak

	val bArms: Array<DoubleArray> = Array(activeArms.size) { DoubleArray(0) }
	val sqrtWArms: Array<DoubleArray> = Array(activeArms.size) { idx ->
		val ad = activeArms[idx]
		DoubleArray(ad.m) { m ->
			// D2a: attenuate R4 smoothly during deep torso bends (chTilt in [30, 60] deg: 1.0 -> 0.20)
			val chTiltDeg = acos(ad.rtCh[m * 9 + 4].coerceIn(-1.0, 1.0)) * IkDefaults.RAD_TO_DEG
			val wSq = 1.0 - 0.80 * PostureAndStandingState.smoothstep((chTiltDeg - 30.0) / 30.0)
			sqrt(ad.w[m] * wSq)
		}
	}
	val invSigArmDist: DoubleArray = DoubleArray(activeArms.size)
	val invSigArmOrth: DoubleArray = DoubleArray(activeArms.size)
	val invSigArmFwd: DoubleArray = DoubleArray(activeArms.size)

	// Frozen outer-loop weights updated strictly outside runBoxLm
	val r3RollScale: DoubleArray = DoubleArray(mL) { 1.0 }
	val swKn: Array<DoubleArray> = Array(2) { DoubleArray(mL) }
	val invSigR6z: Array<DoubleArray> = Array(2) { DoubleArray(mL) { 1.0 / 0.45 } }
	val invSigR6tw: Array<DoubleArray> = Array(2) { DoubleArray(mL) { 1.0 / 0.30 } }
	val swAnk: Array<DoubleArray> = Array(2) { DoubleArray(mL) }
	val wBendArms: Array<DoubleArray> = Array(activeArms.size) { idx -> DoubleArray(activeArms[idx].m) }
	val chAScale: Double = 1.0 / 0.70
	var r2FacIrls: Array<TridiagVarPro>? = null
	val coplW2: Array<DoubleArray> = Array(2) { DoubleArray(mL) { 1.0 } }
	val pC7Head: DoubleArray = DoubleArray(mH * 3)

	// Reusable zero-allocation evaluation workspace for LM iterations
	val rRight: DoubleArray = DoubleArray(k * 9)
	val dRst: DoubleArray = DoubleArray(9)
	val ryTmp: DoubleArray = DoubleArray(9)
	val mTmp1: DoubleArray = DoubleArray(9)
	val mTmp2: DoubleArray = DoubleArray(9)
	val rHpArmTmp: DoubleArray = DoubleArray(9)
	val rWaArmTmp: DoubleArray = DoubleArray(9)
	val rUaArmTmp: DoubleArray = DoubleArray(9)
	val v3Tmp: DoubleArray = DoubleArray(3)
	val armPShOut: DoubleArray = DoubleArray(3)
	val armUcyOut: DoubleArray = DoubleArray(3)
	val armUaOut: DoubleArray = DoubleArray(3)
	val rHmdSpineTmp: DoubleArray = DoubleArray(9)
	val rSlSpineTmp: DoubleArray = DoubleArray(7 * 9)
	val spineOut4Tmp: DoubleArray = DoubleArray(4)
	val pNeckH: DoubleArray = DoubleArray(mH * 3)
	val dpsiHeadBuf: DoubleArray = DoubleArray(max(1, mH))
	val rWHeadTmp: Array<DoubleArray> = Array(3) { DoubleArray(mH * 9) }
	val rWL: Array<DoubleArray?> = Array(UnifiedCalibrationSolver.MAX_BODY_SLOTS) { sl ->
		if (slotPos[sl] >= 0 && sl != UnifiedCalibrationSolver.SLOT_L_UA && sl != UnifiedCalibrationSolver.SLOT_R_UA && coresets.rtLower[sl] != null) {
			DoubleArray(mL * 9)
		} else {
			null
		}
	}
	val rWaL: DoubleArray = DoubleArray(mL * 9)
	val pNeckL: DoubleArray = DoubleArray(mL * 3)
	val pHipL: DoubleArray = DoubleArray(mL * 3)
	val pxAnk: DoubleArray = DoubleArray(mL)
	val pzAnk: DoubleArray = DoubleArray(mL)
	val cxAnk: DoubleArray = DoubleArray(mL)
	val czAnk: DoubleArray = DoubleArray(mL)
	val yxAnk: DoubleArray = DoubleArray(mL)
	val yzAnk: DoubleArray = DoubleArray(mL)
	val pSoleYL: DoubleArray = DoubleArray(mL)
	val pSoleYR: DoubleArray = DoubleArray(mL)
	val rySvfCos: Array<DoubleArray> = Array(k) { DoubleArray(mS) }
	val rySvfSin: Array<DoubleArray> = Array(k) { DoubleArray(mS) }
	val aHmdNeckS: DoubleArray = DoubleArray(mS * 3)
	val dpsiLBuf: DoubleArray = DoubleArray(mL)
	val dpsiSBuf: DoubleArray = DoubleArray(mS)
	val maxArmM: Int = activeArms.maxOfOrNull { it.m } ?: 1
	val dpsiArmCh: DoubleArray = DoubleArray(maxArmM)
	val dpsiArmUa: DoubleArray = DoubleArray(maxArmM)
	val dpsiArmHp: DoubleArray = DoubleArray(maxArmM)
	val dpsiArmWa: DoubleArray = DoubleArray(maxArmM)
	val fullDriftC: DoubleArray = DoubleArray(layout.nKnots)

	val blockStarts: IntArray = intArrayOf(
		rLayout.r1Start,
		rLayout.r236Start,
		rLayout.r4Start,
		rLayout.r5Start,
		rLayout.nData,
		rLayout.torsoPriorStart,
	)
	val blockLens: IntArray = intArrayOf(
		rLayout.r1Len,
		rLayout.r236Len,
		rLayout.r4Len,
		rLayout.r5Len,
		rLayout.nScalarPrior,
		rLayout.nTorsoPrior,
	)
	val blockBits: IntArray = intArrayOf(
		UnifiedCalibrationSolver.BIT_R1,
		UnifiedCalibrationSolver.BIT_R236,
		UnifiedCalibrationSolver.BIT_R4,
		UnifiedCalibrationSolver.BIT_R5,
		UnifiedCalibrationSolver.BIT_PRIOR,
		BIT_TORSO_PRIOR,
	)

	// Reusable LM & Stage-4 Laplace buffers: block-sparse & edge-sparse Jacobian
	// (avoids allocating dense pDim x nTot jColMajor; zero allocation when allocJacobian = false).
	val r0: DoubleArray = DoubleArray(nTot)
	val rPert: DoubleArray = DoubleArray(nTot)
	val rTrial: DoubleArray = DoubleArray(nTot)
	val wLoss: DoubleArray = DoubleArray(nTot)
	val r5EdgeLen: Int = mS * 3
	val useR5EdgeFilter: Boolean = layout.svfEdges.size <= 62
	val jBlocks: Array<Array<DoubleArray?>> = if (allocJacobian) {
		Array(6) { b ->
			val len = blockLens[b]
			val bit = blockBits[b]
			if (b == 3 || len <= 0) {
				emptyArray()
			} else {
				Array(pDim) { p ->
					if ((layout.paramMask[p] and bit) != 0) DoubleArray(len) else null
				}
			}
		}
	} else {
		Array(6) { emptyArray() }
	}
	val jR5Edges: Array<Array<DoubleArray?>> = if (allocJacobian && r5EdgeLen > 0 && layout.svfEdges.isNotEmpty()) {
		Array(layout.svfEdges.size) { e ->
			val eBit = if (useR5EdgeFilter) (1L shl e) else -1L
			Array(pDim) { p ->
				if ((layout.paramMask[p] and UnifiedCalibrationSolver.BIT_R5) != 0 &&
					(!useR5EdgeFilter || (layout.r5EdgeMask[p] and eBit) != 0L)
				) {
					DoubleArray(r5EdgeLen)
				} else {
					null
				}
			}
		}
	} else {
		emptyArray()
	}
	val jHipWidthR5: DoubleArray = if (allocJacobian && hasHipWidthR5) DoubleArray(pDim) else DoubleArray(0)
	val activeLocalTmp: IntArray = IntArray(maxStageDim)

	// Stage-only matrices/vectors strictly sized to maxStageDim = max(pB, pA) (<= 279.07 KiB/mat).
	// runBoxLm indexes 0 until stageDim (STAGE_BODY or STAGE_ARM); Stage 4 reuses aMat/lMat for lPostUp/lPriorUp.
	val hMat: DoubleArray = DoubleArray(maxStageDim * maxStageDim)
	val aMat: DoubleArray = DoubleArray(maxStageDim * maxStageDim)
	val lMat: DoubleArray = DoubleArray(maxStageDim * maxStageDim)
	val hWork: DoubleArray = DoubleArray(maxStageDim * maxStageDim)
	val gVec: DoubleArray = DoubleArray(maxStageDim)
	val rhsVec: DoubleArray = DoubleArray(maxStageDim)
	val dxVec: DoubleArray = DoubleArray(maxStageDim)
	val dScale: DoubleArray = DoubleArray(maxStageDim)
	val fixedParam: BooleanArray = BooleanArray(maxStageDim)

	// Full-parameter scratch vectors (<= 1.8 KiB each)
	val xTrial: DoubleArray = DoubleArray(pDim)
	val sStep: DoubleArray = DoubleArray(pDim)
	val dummyRhs: DoubleArray = DoubleArray(pDim)
	val dummyX: DoubleArray = DoubleArray(pDim)
	val zPost: DoubleArray = DoubleArray(pDim)
	val zPrior: DoubleArray = DoubleArray(pDim)

	// Per-row scale 1/sqrt(w_bal) on head and lower-body weighted rows.
	val rowIrlsScale: DoubleArray? = buildLowerRowIrlsScale(layout, rLayout, coresets, torsoCfg, slotTbl, hasLegL, hasLegR, hasFootL, hasFootR)

	var totalLmIters: Int = 0
}

private fun buildLowerRowIrlsScale(
	layout: StateLayout,
	rLayout: ResidualLayout,
	coresets: ChainCoresets,
	torsoCfg: TorsoPriorConfig,
	slotTbl: SlotPriorTables,
	hasLegL: Boolean,
	hasLegR: Boolean,
	hasFootL: Boolean,
	hasFootR: Boolean,
): DoubleArray {
	val sc = DoubleArray(rLayout.nTotal) { 1.0 }
	if (rLayout.r1Len > 0) {
		var hPtr = rLayout.r1Start
		val mH = coresets.mHead
		for (m in 0 until mH) {
			val s = 1.0 / sqrt(coresets.headW[m].coerceAtLeast(1e-6))
			sc[hPtr++] = s
			sc[hPtr++] = s
			sc[hPtr++] = s
		}
		require(hPtr == rLayout.r1Start + rLayout.r1Len) {
			"R1 rowIrlsScale offset mismatch: ptr=$hPtr end=${rLayout.r1Start + rLayout.r1Len}"
		}
	}
	val mL = coresets.mLower
	if (mL <= 0) return sc
	val invSqrtW = DoubleArray(mL) { m -> 1.0 / sqrt(coresets.lowerW[m].coerceAtLeast(1e-6)) }
	val mDiff = max(0, mL - 1)
	var ptr = rLayout.r236Start
	if (hasLegL) {
		for (m in 0 until mL) {
			val s = invSqrtW[m]
			sc[ptr + 2 * m] = s
			sc[ptr + 2 * m + 1] = s
		}
		ptr += mL * 2
		ptr += mDiff * 2 // R2_step stays 1.0
		for (c in 0 until 3) {
			for (m in 0 until mL) sc[ptr + c * mL + m] = invSqrtW[m]
		}
		ptr += mL * 3
		if (hasFootL) {
			for (c in 0 until 3) {
				for (m in 0 until mL) sc[ptr + c * mL + m] = invSqrtW[m]
			}
			ptr += mL * 3
		}
	}
	if (hasLegR) {
		for (m in 0 until mL) {
			val s = invSqrtW[m]
			sc[ptr + 2 * m] = s
			sc[ptr + 2 * m + 1] = s
		}
		ptr += mL * 2
		ptr += mDiff * 2 // R2_step stays 1.0
		for (c in 0 until 3) {
			for (m in 0 until mL) sc[ptr + c * mL + m] = invSqrtW[m]
		}
		ptr += mL * 3
		if (hasFootR) {
			for (c in 0 until 3) {
				for (m in 0 until mL) sc[ptr + c * mL + m] = invSqrtW[m]
			}
			ptr += mL * 3
		}
	}
	if (hasLegL || hasLegR) {
		for (m in 0 until mL) sc[ptr + m] = invSqrtW[m]
		ptr += mL
	}
	require(ptr == rLayout.r236Start + rLayout.r236Len) {
		"R236 rowIrlsScale offset mismatch: ptr=$ptr end=${rLayout.r236Start + rLayout.r236Len}"
	}
	val driftRows = if (layout.enableDrift && layout.nFreeKnots > 0) layout.nDriftSlots * layout.nFreeKnots else 0
	val kstaRows = if (layout.idxArmKsta >= 0) 1 else 0
	val nCoh = slotTbl.torsoDyCohPairs.size + slotTbl.legDyCohSlots.size + slotTbl.legBilateralDyCohPairs.size
	var pPtr = rLayout.nData + 15 + 3 + layout.k + (2 * layout.k) + (3 * layout.nUVecs) + driftRows + kstaRows + nCoh
	for (pair in 0 until torsoCfg.nTorsoTwistPairs) {
		for (m in 0 until mL) sc[pPtr + m] = invSqrtW[m]
		pPtr += mL
	}
	val sagRows = if (torsoCfg.hasChestSagRoll) mL else 0
	val coplRows = torsoCfg.nSpineCoplSlots * (2 * mL + 2)
	require(pPtr + sagRows + coplRows == rLayout.nTotal) {
		"torsoTwist rowIrlsScale offset mismatch: end=${pPtr + sagRows + coplRows} nTotal=${rLayout.nTotal}"
	}
	return sc
}

// -----------------------------------------------------------------------
// OTPE Edge Mapping, Strap Prior Builder & Foot-Slide Metric
// (Moved from MapPost to break Map <-> MapPost cycle)
// -----------------------------------------------------------------------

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

internal fun UnifiedCalibrationSolver.svfEdgeSwapsPc(pK: Int, cK: Int): Boolean = (pK == SLOT_WAIST && cK == SLOT_HIP) || (pK == SLOT_CHEST && cK == SLOT_WAIST) || (pK == SLOT_CHEST && cK == SLOT_HIP)

internal fun UnifiedCalibrationSolver.finiteBoneOrDefault(initB: DoubleArray, idx: Int, defaultVal: Double): Double {
	val v = if (idx in initB.indices) initB[idx] else defaultVal
	return if (v.isFinite()) v else defaultVal
}

/**
 * Build MAP prior mean vector aligned with `x[uEdgesStart until driftStart]`.
 * Uses `config.uNomPriors` across all active OTPE edges `0..8` when finite, non-zero,
 * and geometrically valid
 falls back per-edge to `buildAnatColdPriors` (never `(0,0,0)`).
 */
internal fun UnifiedCalibrationSolver.buildUEdgePriorVec(layout: StateLayout, initB: DoubleArray, uNomPriors: Array<DoubleArray>?): DoubleArray {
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

	val effPriors = OnlineTrackerPositionEstimator.buildAnatColdPriors(uc, ch, wa, hp, ul, ll, ua, hw, sw)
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
			if (normSq.isFinite() && normSq > 1e-8 && OnlineTrackerPositionEstimator.isValidSingleEdgeGeometry(eIdx, v0, v1, v2, v3, v4, v5)) {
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
				for (c in 0 until 6) out[uPtr + c] = u6[c]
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
	for (i in out.indices) out[i] = out[i].coerceIn(-lim, +lim)
	return out
}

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
				sumSqM2 += rx * rx + rz * rz
				sumW += sl * sl
			}
		}
		ptr += max(0, mL - 1) * 2 + mL * 3 + (if (hasFoot) mL * 3 else 0)
	}
	return if (sumW > 1e-9) sqrt(sumSqM2 / sumW) * 100.0 else 0.0
}

// -----------------------------------------------------------------------
// State Layout, Residual Layout, Box Bounds & Solve Context Builder
// -----------------------------------------------------------------------

internal fun UnifiedCalibrationSolver.isSvfSlotUsable(
	slot: Int,
	slotPos: IntArray,
	slotIsImu: BooleanArray,
	slotHasAccel: BooleanArray,
	quarantined: BooleanArray,
	coresets: ChainCoresets,
): Boolean = slotPos[slot] >= 0 &&
	slotIsImu[slot] &&
	slotHasAccel[slot] &&
	!quarantined[slot] &&
	coresets.aSvf[slot] != null &&
	coresets.ktSvf[slot] != null

internal fun UnifiedCalibrationSolver.buildMapStateLayout(
	activeSlots: IntArray,
	slotIsImu: BooleanArray,
	slotHasAccel: BooleanArray,
	quarantined: BooleanArray,
	durSec: Double,
	tStartSec: Double,
	tEndSec: Double,
	spliceBreakTimes: DoubleArray,
	stand: StandAnchorResult,
	coresets: ChainCoresets,
	config: SolveConfig,
	torsoYawTravelDeg: Double = 0.0,
): StateLayout {
	val k = activeSlots.size
	val slotPos = IntArray(MAX_BODY_SLOTS) { -1 }
	for (i in 0 until k) slotPos[activeSlots[i]] = i
	val hasWaist = slotPos[SLOT_WAIST] >= 0 && coresets.rtLower[SLOT_WAIST] != null

	val svfEdges = ArrayList<Pair<Int, Int>>(11)
	if (isSvfSlotUsable(SLOT_CHEST, slotPos, slotIsImu, slotHasAccel, quarantined, coresets)) {
		svfEdges.add(SLOT_HMD to SLOT_CHEST)
	}
	for ((pK, cK) in activeTreeEdges(activeSlots)) {
		if (isSvfSlotUsable(pK, slotPos, slotIsImu, slotHasAccel, quarantined, coresets) &&
			isSvfSlotUsable(cK, slotPos, slotIsImu, slotHasAccel, quarantined, coresets)
		) {
			svfEdges.add(pK to cK)
		}
	}

	// Drift spline knots (~18 s spacing, pinned at knot nearest t_0); optical slots get 0 drift knots.
	val baseKnots = ((durSec / 18.0).roundToInt() + 1).coerceIn(2, 7)
	val knotList = ArrayList<Double>(9)
	for (j in 0 until baseKnots) knotList.add(tStartSec + (tEndSec - tStartSec) * j / (baseKnots - 1))
	if (config.fixedBoneLengths && spliceBreakTimes.isNotEmpty() && durSec > 1.0) {
		for (tb in spliceBreakTimes) {
			if (tb <= tStartSec + 0.5 || tb >= tEndSec - 0.5) continue
			knotList.removeAll { it > tStartSec + 0.01 && it < tEndSec - 0.01 && abs(it - tb) < 1.0 }
			knotList.add(tb - 0.001)
			knotList.add(tb + 0.001)
		}
		knotList.sort()
	}
	val nKnots = knotList.size
	val knotT = DoubleArray(nKnots) { knotList[it] }
	var fixedK = 0
	var bestDist = Double.POSITIVE_INFINITY
	for (j in 0 until nKnots) {
		val d = abs(knotT[j] - stand.t0Sec)
		if (d < bestDist) {
			bestDist = d
			fixedK = j
		}
	}

	// Fix C: gate < 60 s Auto-Mount arm drift unlock strictly on torso yaw travel >= 720 deg.
	val driftSlotIndex = IntArray(k) { -1 }
	val travOk = if (torsoYawTravelDeg.isFinite()) torsoYawTravelDeg else 0.0
	val suppressShortArmDrift = config.fixedBoneLengths &&
		spliceBreakTimes.isEmpty() &&
		durSec < SHORT_CAPTURE_ARM_DRIFT_MIN_SEC &&
		travOk < SHORT_CAPTURE_ARM_DRIFT_MIN_TRAVEL_DEG
	var nDriftSlots = 0
	for (i in 0 until k) {
		val sl = activeSlots[i]
		if (!slotIsImu[sl]) continue
		if (suppressShortArmDrift && (sl == SLOT_L_UA || sl == SLOT_R_UA)) continue
		driftSlotIndex[i] = nDriftSlots++
	}

	// D2a: Auto-Mount (fixedBoneLengths == true) locks k_sta = 1.0 (idxArmKsta = -1); Proportions keeps [0.91, 1.04].
	val hasAnyArm = !config.fixedBoneLengths &&
		slotPos[SLOT_CHEST] >= 0 &&
		coresets.arms.any { slotPos[it.slot] >= 0 && it.m > 0 }

	return StateLayout(
		activeSlots, slotPos, svfEdges, hasWaist, nKnots, knotT, fixedK, nDriftSlots > 0, true, driftSlotIndex, nDriftSlots, hasAnyArm,
	)
}

internal fun UnifiedCalibrationSolver.computeStanceEpisodes(footQ: DoubleArray, spSide: DoubleArray, mL: Int): Pair<IntArray, Int> {
	val ep = IntArray(mL)
	var cur = 0
	val stepBreakQ = 0.10 * 0.10 // sqrt(footQ) > 0.10 m => physical step/swing break
	var seenPlanted = mL > 0 && spSide[0] >= 0.5
	var hadStepBreak = false
	for (m in 1 until mL) {
		if (m - 1 < footQ.size && footQ[m - 1] > stepBreakQ) hadStepBreak = true
		if (spSide[m] >= 0.5) {
			if (seenPlanted && hadStepBreak) cur++
			seenPlanted = true
			hadStepBreak = false
		}
		ep[m] = cur
	}
	return ep to (cur + 1)
}

internal fun UnifiedCalibrationSolver.fillLegClusterIds(
	clusterIds: IntArray,
	startPtr: Int,
	cOffR2: Int,
	epR2: IntArray,
	cOffR6: Int,
	mL: Int,
	nbL: Int,
	hasFoot: Boolean,
): Int {
	var rPtr = startPtr
	for (i in 0 until mL) {
		val cid = cOffR2 + epR2[i]
		clusterIds[rPtr++] = cid
		clusterIds[rPtr++] = cid
	}
	for (i in 0 until max(0, mL - 1)) {
		val cid = cOffR2 + epR2[i]
		clusterIds[rPtr++] = cid
		clusterIds[rPtr++] = cid
	}
	val nR6Blocks = if (hasFoot) 6 else 3
	for (rep in 0 until nR6Blocks) {
		for (i in 0 until mL) clusterIds[rPtr++] = cOffR6 + (i * nbL) / mL
	}
	return rPtr
}

private fun appendClusterFamily(famBuf: IntArray, armBuf: BooleanArray, cOff: Int, count: Int, famId: Int, isArm: Boolean): Int {
	for (c in 0 until count) {
		famBuf[cOff + c] = famId
		armBuf[cOff + c] = isArm
	}
	return cOff + count
}

internal fun UnifiedCalibrationSolver.buildMapResidualLayout(
	layout: StateLayout,
	coresets: ChainCoresets,
	activeArms: List<ArmCoresetData>,
	hasLegL: Boolean,
	hasLegR: Boolean,
	hasFootL: Boolean,
	hasFootR: Boolean,
	epR2L: IntArray,
	nEpR2L: Int,
	epR2R: IntArray,
	nEpR2R: Int,
	torsoCfg: TorsoPriorConfig,
	nTorsoDyCoh: Int,
	nLegDyCoh: Int,
	hasHipWidthR5: Boolean,
): ResidualLayout {
	val mH = coresets.mHead
	val mL = coresets.mLower
	val mS = coresets.mSvf
	val k = layout.k
	val nFreeK = layout.nFreeKnots

	val perLegLen = (mL * 2) + (max(0, mL - 1) * 2) + (mL * 3)
	val perFootLen = mL * 3
	val nR3 = if (hasLegL || hasLegR) mL else 0
	val r1Len = if (mH >= 5) mH * 3 else 0
	val r236Len = (if (hasLegL) perLegLen else 0) +
		(if (hasLegR) perLegLen else 0) +
		(if (hasFootL) perFootLen else 0) +
		(if (hasFootR) perFootLen else 0) +
		nR3
	var r4Len = 0
	for (ad in activeArms) r4Len += ad.m * (if (ad.hasChA) 6 else 3)
	val r5Len = layout.svfEdges.size * mS * 3 + (if (hasHipWidthR5) 1 else 0)
	val nData = r1Len + r236Len + r4Len + r5Len
	val nTorsoPrior = (torsoCfg.nTorsoTwistPairs * mL) + (if (torsoCfg.hasChestSagRoll) mL else 0) + (torsoCfg.nSpineCoplSlots * (2 * mL + 2))
	// Bug #6: omit non-gauge-invariant phi - phiInit rows (k fewer priors -> exact SO(2) left-yaw equivariance)
	val nPrior = 15 +
		3 +
		k +
		(2 * k) +
		(3 * layout.nUVecs) +
		(if (layout.enableDrift && nFreeK > 0) layout.nDriftSlots * nFreeK else 0) +
		(if (layout.idxArmKsta >= 0) 1 else 0) +
		nTorsoDyCoh +
		nLegDyCoh +
		nTorsoPrior

	val clusterIds = IntArray(nData)
	val maxCl = 4 + 2 * max(mL, 8) + 8 + activeArms.size * 4 + 13
	val famBuf = IntArray(maxCl)
	val armBuf = BooleanArray(maxCl)
	var cOff = 0
	var famOff = 0
	var rPtr = 0

	if (r1Len > 0) {
		val nbH = min(4, mH).coerceAtLeast(1)
		for (i in 0 until mH) {
			val cid = cOff + (i * nbH) / mH
			clusterIds[rPtr++] = cid
			clusterIds[rPtr++] = cid
			clusterIds[rPtr++] = cid
		}
		cOff = appendClusterFamily(famBuf, armBuf, cOff, nbH, famOff++, isArm = false)
	}
	if (r236Len > 0) {
		val nbL = min(8, mL).coerceAtLeast(1)
		val cOffR2L = cOff
		if (hasLegL) cOff = appendClusterFamily(famBuf, armBuf, cOff, nEpR2L.coerceAtLeast(1), famOff++, isArm = false)
		val cOffR2R = cOff
		if (hasLegR) cOff = appendClusterFamily(famBuf, armBuf, cOff, nEpR2R.coerceAtLeast(1), famOff++, isArm = false)
		val cOffR63 = cOff
		cOff = appendClusterFamily(famBuf, armBuf, cOff, nbL, famOff++, isArm = false)
		if (hasLegL) rPtr = fillLegClusterIds(clusterIds, rPtr, cOffR2L, epR2L, cOffR63, mL, nbL, hasFootL)
		if (hasLegR) rPtr = fillLegClusterIds(clusterIds, rPtr, cOffR2R, epR2R, cOffR63, mL, nbL, hasFootR)
		if (nR3 > 0) for (i in 0 until mL) clusterIds[rPtr++] = cOffR63 + (i * nbL) / mL
	}
	for (ad in activeArms) {
		val ma = ad.m
		val nbA = min(4, ma).coerceAtLeast(1)
		val nCh = if (ad.hasChA) 6 else 3
		for (rep in 0 until nCh) for (i in 0 until ma) clusterIds[rPtr++] = cOff + (i * nbA) / ma
		cOff = appendClusterFamily(famBuf, armBuf, cOff, nbA, famOff++, isArm = true)
	}
	if (layout.svfEdges.isNotEmpty() && mS > 0) {
		var hasBodyR5 = false
		var hasArmR5 = false
		for (e in layout.svfEdges.indices) if (layout.svfEdgeIsArm[e]) hasArmR5 = true else hasBodyR5 = true
		val nbS = min(6, mS).coerceAtLeast(1)
		var cOffR5Body = -1
		if (hasBodyR5) {
			cOffR5Body = cOff
			cOff = appendClusterFamily(famBuf, armBuf, cOff, nbS, famOff++, isArm = false)
		}
		var cOffR5Arm = -1
		if (hasArmR5) {
			cOffR5Arm = cOff
			cOff = appendClusterFamily(famBuf, armBuf, cOff, nbS, famOff++, isArm = true)
		}
		for (e in layout.svfEdges.indices) {
			val baseC = if (layout.svfEdgeIsArm[e]) cOffR5Arm else cOffR5Body
			for (i in 0 until mS) {
				val cid = baseC + (i * nbS) / mS
				clusterIds[rPtr++] = cid
				clusterIds[rPtr++] = cid
				clusterIds[rPtr++] = cid
			}
		}
	}
	if (hasHipWidthR5) {
		famBuf[cOff] = famOff++
		armBuf[cOff] = false
		clusterIds[rPtr++] = cOff++
	}

	val clusterFamilyId = famBuf.copyOf(cOff)
	val clusterIsArm = armBuf.copyOf(cOff)
	val clusterLocalId = IntArray(cOff)
	var nClustB = 0
	var nClustA = 0
	for (cid in 0 until cOff) if (clusterIsArm[cid]) nClustA++ else nClustB++
	val bodyClusterFamilyId = IntArray(nClustB)
	val armClusterFamilyId = IntArray(nClustA)
	var bi = 0
	var ai = 0
	for (cid in 0 until cOff) {
		if (clusterIsArm[cid]) {
			clusterLocalId[cid] = ai
			armClusterFamilyId[ai++] = clusterFamilyId[cid]
		} else {
			clusterLocalId[cid] = bi
			bodyClusterFamilyId[bi++] = clusterFamilyId[cid]
		}
	}
	return ResidualLayout(
		0, r1Len, r1Len, r236Len, r1Len + r236Len, r4Len, r1Len + r236Len + r4Len, r5Len,
		nData, nPrior, clusterIds, cOff, clusterFamilyId, clusterIsArm, clusterLocalId,
		bodyClusterFamilyId, armClusterFamilyId, nClustB, nClustA, famOff, nTorsoPrior,
	)
}

internal fun UnifiedCalibrationSolver.computeLowerNoiseSigmas(coresets: ChainCoresets, hasWaist: Boolean): Pair<DoubleArray, DoubleArray> {
	val mL = coresets.mLower
	val tauLagS = 0.012
	val sigmaR2T = DoubleArray(mL)
	val sigmaR3T = DoubleArray(mL)
	val rtChL = coresets.rtLower[SLOT_CHEST]
	val rtHpL = coresets.rtLower[SLOT_HIP]
	val rtLSh = coresets.rtLower[SLOT_L_SH]
	val rtRSh = coresets.rtLower[SLOT_R_SH]
	for (m in 0 until mL) {
		val vx = coresets.vHmdLowerXZ[m]
		val vy = coresets.vHmdLowerY[m]
		val sWalk = (vx * vx) / (vx * vx + 0.25 * 0.25)
		val spL = coresets.lowerSpL[m]
		val spR = coresets.lowerSpR[m]
		val sSingle = if (rtLSh != null && rtRSh != null) sigmoid((0.55 - min(spL, spR)) / 0.06) else 1.0
		val sWalkRocker = sWalk * sSingle
		val sinL = if (rtLSh != null) sqrt(max(0.0, 1.0 - rtLSh[m * 9 + 4] * rtLSh[m * 9 + 4])) else 0.0
		val sinR = if (rtRSh != null) sqrt(max(0.0, 1.0 - rtRSh[m * 9 + 4] * rtRSh[m * 9 + 4])) else 0.0
		val spSum = spL + spR
		val sinShPlanted = if (spSum > 1e-6) (spL * sinL + spR * sinR) / spSum else max(sinL, sinR)
		val sigWalkContact = 0.025 * sWalkRocker
		val sigRocker = 0.080 * sinShPlanted * sWalkRocker
		val rockVar = sigWalkContact * sigWalkContact + sigRocker * sigRocker
		val lagVx = tauLagS * vx
		val lagVy = tauLagS * vy
		if (hasWaist || rtChL == null || rtHpL == null) {
			sigmaR2T[m] = sqrt(0.016 * 0.016 + lagVx * lagVx + rockVar)
			sigmaR3T[m] = sqrt(0.013 * 0.013 + lagVy * lagVy)
		} else {
			val tiltCh = acos(rtChL[m * 9 + 4].coerceIn(-1.0, 1.0))
			val tiltHp = acos(rtHpL[m * 9 + 4].coerceIn(-1.0, 1.0))
			val kyphEx = sqrt(softplus(tiltCh - 1.13, 1.0 / 0.14) * softplus(max(0.0, tiltCh - tiltHp) - 0.62, 1.0 / 0.14))
			val kR2 = 0.20 * kyphEx
			val kR3 = 0.22 * kyphEx
			sigmaR2T[m] = sqrt(0.017 * 0.017 + lagVx * lagVx + kR2 * kR2 + rockVar)
			sigmaR3T[m] = sqrt(0.014 * 0.014 + lagVy * lagVy + kR3 * kR3)
		}
	}
	return sigmaR2T to sigmaR3T
}

internal fun UnifiedCalibrationSolver.buildMapBoxBounds(
	layout: StateLayout,
	quarantined: BooleanArray,
	quarantinedMask: Int,
	yFloorHint: Double,
	yRefKin: Double,
	hasSpliceBreaks: Boolean = false,
	fixedBoneLengths: Boolean = true,
): Pair<DoubleArray, DoubleArray> {
	val pDim = layout.nParams
	val lb = DoubleArray(pDim) { -1e9 }
	val ub = DoubleArray(pDim) { +1e9 }
	val bLb = doubleArrayOf(0.02, 0.03, 0.25, -0.10, 0.015, 0.18, 0.20, 0.20, 0.025, 0.22, 0.02, 0.15, 0.14)
	val bUb = doubleArrayOf(0.25, 0.16, 0.85, +0.10, 0.080, 0.34, 0.60, 0.58, 0.100, 0.55, 0.18, 0.46, 0.44)
	System.arraycopy(bLb, 0, lb, 0, NUM_BONES)
	System.arraycopy(bUb, 0, ub, 0, NUM_BONES)
	lb[layout.idxFloor] = min(yFloorHint, yRefKin) - 2.0
	ub[layout.idxFloor] = max(yFloorHint, yRefKin) + 2.0
	lb[layout.idxW6t] = 0.54
	ub[layout.idxW6t] = 0.82
	for (i in 0 until layout.k) {
		val slot = layout.activeSlots[i]
		val hipQuar = slot == SLOT_HIP && (quarantined[slot] || ((quarantinedMask and (1 shl slot)) != 0))
		val lim = when {
			hipQuar -> 0.0175
			slot == SLOT_HIP && !layout.hasWaist -> 0.05
			slot == SLOT_L_UA || slot == SLOT_R_UA -> 0.31
			else -> 0.175
		}
		lb[layout.dxzStart + 2 * i] = -lim
		ub[layout.dxzStart + 2 * i] = +lim
		lb[layout.dxzStart + 2 * i + 1] = -lim
		ub[layout.dxzStart + 2 * i + 1] = +lim
	}
	for (j in layout.uEdgesStart until layout.driftStart) {
		lb[j] = -0.45
		ub[j] = 0.45
	}
	for (j in layout.driftStart until layout.driftEnd) {
		lb[j] = -DRIFT_BOUND_RAD
		ub[j] = DRIFT_BOUND_RAD
	}
	if (layout.idxArmKsta >= 0) {
		lb[layout.idxArmKsta] = ARM_KSTA_LB
		ub[layout.idxArmKsta] = ARM_KSTA_UB
	}
	if (!hasSpliceBreaks && layout.enableDrift && layout.nFreeKnots > 0) {
		val freeCols = layout.freeCols
		val tFixed = layout.knotT[layout.fixedKnotIdx]
		for (i in 0 until layout.k) {
			val dsi = layout.driftSlotIndex[i]
			if (dsi < 0) continue
			val sl = layout.activeSlots[i]
			val useTightArmBound = fixedBoneLengths && (sl == SLOT_L_UA || sl == SLOT_R_UA)
			val base = layout.driftStart + dsi * layout.nFreeKnots
			for (c in 0 until layout.nFreeKnots) {
				val limD = maxPhysicalDriftRad(abs(layout.knotT[freeCols[c]] - tFixed), useTightArmBound)
				lb[base + c] = -limD
				ub[base + c] = +limD
			}
		}
	}
	return lb to ub
}

internal fun UnifiedCalibrationSolver.buildLowerWeightTables(coresets: ChainCoresets, hasWaist: Boolean): LowerWeightTables {
	val mL = coresets.mLower
	val (sigmaR2T, sigmaR3T) = computeLowerNoiseSigmas(coresets, hasWaist)
	val r2Fac = Array(2) { sideI ->
		val spSide = if (sideI == 0) coresets.lowerSpL else coresets.lowerSpR
		val qSide = if (sideI == 0) coresets.footQL else coresets.footQR
		val lam = DoubleArray(mL) { m -> (coresets.lowerW[m] * spSide[m]) / (sigmaR2T[m] * sigmaR2T[m]) }
		val kap = DoubleArray(max(0, mL - 1)) { m -> 1.0 / max(qSide[m], 1e-8) }
		TridiagVarPro.factor(lam, kap)
	}
	val sqrtLowerW = DoubleArray(mL) { sqrt(coresets.lowerW[it]) }
	val sqrtWSpL = DoubleArray(mL) { sqrt(coresets.lowerW[it] * coresets.lowerSpL[it]) / sigmaR3T[it] }
	val sqrtWSpR = DoubleArray(mL) { sqrt(coresets.lowerW[it] * coresets.lowerSpR[it]) / sigmaR3T[it] }
	val r3WeightCommon = DoubleArray(mL)
	val r3FracL = DoubleArray(mL) { 0.5 }
	for (m in 0 until mL) {
		val spL = coresets.lowerSpL[m]
		val spSum = spL + coresets.lowerSpR[m]
		if (spSum > 1e-12) {
			r3WeightCommon[m] = sqrt(coresets.lowerW[m] * spSum) / sigmaR3T[m]
			r3FracL[m] = spL / spSum
		}
	}
	return LowerWeightTables(r2Fac, sqrtLowerW, sqrtWSpL, sqrtWSpR, r3WeightCommon, r3FracL)
}

private fun UnifiedCalibrationSolver.buildTorsoPriorConfig(
	layout: StateLayout,
	coresets: ChainCoresets,
	config: SolveConfig,
	hasChestLower: Boolean,
	hasHipLower: Boolean,
	hasLegL: Boolean,
	hasLegR: Boolean,
	isLiveStandLock: Boolean,
): TorsoPriorConfig {
	val mL = coresets.mLower
	val nTorsoTwistPairs = if ((hasLegL || hasLegR) && hasChestLower && hasHipLower) {
		if (layout.hasWaist) 2 else 1
	} else {
		0
	}
	val hasWaistLower = layout.hasWaist && layout.slotPos[SLOT_WAIST] >= 0 && coresets.rtLower[SLOT_WAIST] != null
	val hasChestSagRoll = config.fixedBoneLengths && isLiveStandLock && mL > 0 && hasChestLower
	val nSpineCoplSlots = if (mL > 0 && hasChestLower) (if (hasHipLower) 1 else 0) + (if (hasWaistLower) 1 else 0) else 0
	val coplNormInv = doubleArrayOf(1.0, 1.0)
	var sagRollNormInv = 1.0
	val rtCh0 = if (mL > 0 && hasChestLower) coresets.rtLower[SLOT_CHEST] else null
	if (rtCh0 != null) {
		var sagNeff = 0.0
		for (m in 0 until mL) {
			val cCh0 = rtCh0[m * 9 + 4].coerceIn(-1.0, 1.0)
			val gateSag = ((sqrt(max(0.0, 1.0 - cCh0 * cCh0)) - 0.18) / 0.18).coerceIn(0.0, 1.0)
			sagNeff += coresets.lowerW[m] * gateSag * gateSag
		}
		sagRollNormInv = 1.0 / sqrt(max(1.0, sagNeff))
		for (si in 0 until 2) {
			val sl = if (si == 0) SLOT_HIP else SLOT_WAIST
			if (!(if (si == 0) hasHipLower else hasWaistLower)) continue
			val rtSl0 = coresets.rtLower[sl] ?: continue
			var coplNeff = 0.0
			for (m in 0 until mL) {
				val cCh0 = rtCh0[m * 9 + 4].coerceIn(-1.0, 1.0)
				val wCh = ((sqrt(max(0.0, 1.0 - cCh0 * cCh0)) - 0.34) / 0.14).coerceIn(0.0, 1.0)
				val cSl0 = rtSl0[m * 9 + 4].coerceIn(-1.0, 1.0)
				val wSl = ((sqrt(max(0.0, 1.0 - cSl0 * cSl0)) - 0.18) / 0.16).coerceIn(0.0, 1.0)
				val wProd = wCh * wSl
				coplNeff += coresets.lowerW[m] * wProd * wProd
			}
			coplNormInv[si] = 1.0 / sqrt(max(1.0, coplNeff))
		}
	}
	return TorsoPriorConfig(nTorsoTwistPairs, hasChestSagRoll, nSpineCoplSlots, 1.0 / DEFAULT_SPINE_COPL_SIGMA_RAD, 1.0, sagRollNormInv, coplNormInv)
}

private fun UnifiedCalibrationSolver.buildSlotPriorTables(
	layout: StateLayout,
	quarantined: BooleanArray,
	quarantinedMask: Int,
	spliceBreakTimes: DoubleArray,
	config: SolveConfig,
): SlotPriorTables {
	val k = layout.k
	val activeSlots = layout.activeSlots
	val slotPos = layout.slotPos
	val sigDyArr = DoubleArray(k) { i ->
		when (activeSlots[i]) {
			SLOT_L_UA, SLOT_R_UA -> 0.78
			SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH, SLOT_L_FOOT, SLOT_R_FOOT -> 0.31
			else -> 0.21
		}
	}
	val sigDxArr = DoubleArray(k) { i ->
		val sl = activeSlots[i]
		val hipQuar = sl == SLOT_HIP && (quarantined[sl] || ((quarantinedMask and (1 shl sl)) != 0))
		when {
			hipQuar -> 0.005
			sl == SLOT_HIP && !layout.hasWaist -> 0.010
			sl == SLOT_L_UA || sl == SLOT_R_UA -> 0.025
			sl == SLOT_L_TH || sl == SLOT_R_TH || sl == SLOT_L_SH || sl == SLOT_R_SH -> 0.014
			else -> 0.022
		}
	}
	val sigDzArr = DoubleArray(k) { i ->
		val sl = activeSlots[i]
		val hipQuar = sl == SLOT_HIP && (quarantined[sl] || ((quarantinedMask and (1 shl sl)) != 0))
		when {
			hipQuar -> 0.005
			sl == SLOT_HIP && !layout.hasWaist -> 0.010
			sl == SLOT_L_UA || sl == SLOT_R_UA -> 0.055
			else -> 0.022
		}
	}
	val nDriftSegs = max(0, layout.nKnots - 1)
	val driftKnotDt = DoubleArray(nDriftSegs) { j -> max(layout.knotT[j + 1] - layout.knotT[j], 1e-6) }
	val driftIsBreak = BooleanArray(nDriftSegs) { j -> config.fixedBoneLengths && (layout.knotT[j + 1] - layout.knotT[j]) <= 0.01 }

	val torsoDyPairsList = ArrayList<IntArray>(2)
	val iChP = slotPos[SLOT_CHEST]
	val iWaP = slotPos[SLOT_WAIST]
	val iHpP = slotPos[SLOT_HIP]
	if (iChP >= 0 && iWaP >= 0 && iHpP >= 0) {
		torsoDyPairsList.add(intArrayOf(iChP, iWaP))
		torsoDyPairsList.add(intArrayOf(iWaP, iHpP))
	} else if (iChP >= 0 && iHpP >= 0) {
		torsoDyPairsList.add(intArrayOf(iChP, iHpP))
	} else if (iChP >= 0 && iWaP >= 0) {
		torsoDyPairsList.add(intArrayOf(iChP, iWaP))
	} else if (iWaP >= 0 && iHpP >= 0) {
		torsoDyPairsList.add(intArrayOf(iWaP, iHpP))
	}
	val legDyList = ArrayList<Int>(6)
	val legBilateralList = ArrayList<IntArray>(3)
	if (spliceBreakTimes.isEmpty() && slotPos[SLOT_HIP] >= 0) {
		if (config.fixedBoneLengths) {
			val legCandidateSlots = intArrayOf(SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH, SLOT_L_FOOT, SLOT_R_FOOT)
			for (sl in legCandidateSlots) {
				val pos = slotPos[sl]
				if (pos >= 0) legDyList.add(pos)
			}
		} else {
			val pLTh = slotPos[SLOT_L_TH]
			val pRTh = slotPos[SLOT_R_TH]
			if (pLTh >= 0 && pRTh >= 0) legBilateralList.add(intArrayOf(pLTh, pRTh))
			val pLSh = slotPos[SLOT_L_SH]
			val pRSh = slotPos[SLOT_R_SH]
			if (pLSh >= 0 && pRSh >= 0) legBilateralList.add(intArrayOf(pLSh, pRSh))
			val pLFt = slotPos[SLOT_L_FOOT]
			val pRFt = slotPos[SLOT_R_FOOT]
			if (pLFt >= 0 && pRFt >= 0) legBilateralList.add(intArrayOf(pLFt, pRFt))
		}
	}
	return SlotPriorTables(
		sigDyArr, sigDxArr, sigDzArr, driftKnotDt, driftIsBreak,
		1.0 / (DEFAULT_R8_SIGMA_BIAS_DEG * IkDefaults.DEG_TO_RAD),
		1.0 / (DEFAULT_R8_Q_BI_DEG * IkDefaults.DEG_TO_RAD),
		1.0 / (25.0 * IkDefaults.DEG_TO_RAD),
		torsoDyPairsList.toTypedArray(), legDyList.toIntArray(), legBilateralList.toTypedArray(),
	)
}

private fun UnifiedCalibrationSolver.buildBonePriorSpec(
	layout: StateLayout,
	config: SolveConfig,
	fixedBonesRef: DoubleArray?,
	fixedHeightRef: Double,
	useCalibratedFixedRatios: Boolean,
	nActiveArms: Int,
): BonePriorSpec {
	val rawHeadInit = config.initialBoneLengthsM.getOrElse(BONE_HEAD) { 0.10 }
	val lHeadRef = (if (rawHeadInit.isFinite()) rawHeadInit else 0.10).coerceIn(0.02, 0.25)
	val sigHead = if (config.priorStatus == PhysicsProportionsCalibrator.ProportionsStatus.CALIBRATED) 0.020 else 0.08
	val sigDSpl = if (layout.hasWaist) 0.018 else 0.005
	// Bug #5: tighten single-arm shouldersWidth prior sigma (0.015 -> 0.008 of hEst) when uncalibrated
	val sigWShRatio = if (nActiveArms == 1) 0.008 else 0.015
	return if (config.fixedBoneLengths && fixedBonesRef != null && useCalibratedFixedRatios) {
		val hFix = fixedHeightRef
		BonePriorSpec(
			hFix, lHeadRef, sigHead, sigDSpl, fixedBonesRef[3],
			fixedBonesRef[1] / hFix, fixedBonesRef[2] / hFix, fixedBonesRef[4] / hFix, fixedBonesRef[5] / hFix,
			fixedBonesRef[6] / hFix, fixedBonesRef[7] / hFix, fixedBonesRef[8] / hFix,
			fixedBonesRef[7] / max(fixedBonesRef[6], 0.15),
			fixedBonesRef[9] / hFix, sigWShRatio, fixedBonesRef[10] / hFix,
			fixedBonesRef[11] / hFix, fixedBonesRef[12] / hFix,
		)
	} else {
		BonePriorSpec(
			1.62, lHeadRef, sigHead, sigDSpl, 0.0,
			0.055, 0.352, 0.025, 0.1646, 0.260, 0.260, 0.0385, 1.00,
			0.220, sigWShRatio, 0.055, 0.195, 0.180,
		)
	}
}

private fun UnifiedCalibrationSolver.initArmResidualScales(ctx: MapSolveContext) {
	val config = ctx.config
	val layout = ctx.layout
	val sigCtrlOff = hypot(0.35 * config.handOffsetZ, 0.60 * config.handOffsetY)
	val sigCtrlAng = sigCtrlOff / 0.30
	val sigDistBase = DEFAULT_ARM_SIG_DIST_M
	for (aIdx in ctx.activeArms.indices) {
		val ad = ctx.activeArms[aIdx]
		ctx.bArms[aIdx] = buildSplineBasis(ad.tSec, layout.knotT, layout.fixedKnotIdx)
		ctx.invSigArmDist[aIdx] = 1.0 / (if (ad.usesWristPos) sigDistBase else hypot(sigDistBase, sigCtrlOff))
		ctx.invSigArmOrth[aIdx] = 1.0 / (if (ad.usesWristPos) 0.16 else hypot(0.16, sigCtrlAng))
		ctx.invSigArmFwd[aIdx] = 1.0 / (if (ad.usesWristPos) 0.12 else hypot(0.12, sigCtrlAng))
	}
}

internal fun UnifiedCalibrationSolver.buildMapSolveContext(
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
	bodyOnly: Boolean = false,
	allocJacobian: Boolean = true,
): MapSolveContext {
	val layout = buildMapStateLayout(
		activeSlots, slotIsImu, slotHasAccel, quarantined, durSec, tStartSec, tEndSec,
		spliceBreakTimes, stand, coresets, config, torsoYawTravelDeg,
	)
	val slotPos = layout.slotPos
	val fixedBonesRef = if (config.fixedBoneLengths) slimevrBonesToInternal(config.initialBoneLengthsM) else null
	val fixedHeightRef = if (fixedBonesRef != null) {
		max(0.80, fixedBonesRef[1] + fixedBonesRef[2] + fixedBonesRef[4] + fixedBonesRef[6] + fixedBonesRef[7] + fixedBonesRef[8])
	} else {
		1.62
	}
	val useCalibratedFixedRatios = config.fixedBoneLengths &&
		config.priorStatus == PhysicsProportionsCalibrator.ProportionsStatus.CALIBRATED &&
		fixedBonesRef != null

	val mH = coresets.mHead
	val headEpGroups = ArrayList<IntArray>()
	if (mH >= 5) {
		val byEp = LinkedHashMap<Int, ArrayList<Int>>()
		for (i in 0 until mH) byEp.getOrPut(coresets.headEp[i]) { ArrayList() }.add(i)
		for (grp in byEp.values) headEpGroups.add(grp.toIntArray())
	}
	val bH = if (mH > 0 && layout.nFreeKnots > 0 && coresets.headT.size == mH) buildSplineBasis(coresets.headT, layout.knotT, layout.fixedKnotIdx) else DoubleArray(0)
	val mL = coresets.mLower
	val bL = buildSplineBasis(coresets.lowerT, layout.knotT, layout.fixedKnotIdx)
	val lowerTbl = buildLowerWeightTables(coresets, layout.hasWaist)
	val bS = buildSplineBasis(coresets.svfT, layout.knotT, layout.fixedKnotIdx)
	val invR5Sig = 1.0 / DEFAULT_R5_SIGMA_MPS2
	val swS = DoubleArray(coresets.mSvf) { sqrt(coresets.svfW[it]) * invR5Sig }

	val hasChestLower = slotPos[SLOT_CHEST] >= 0 && coresets.rtLower[SLOT_CHEST] != null
	val hasHipLower = slotPos[SLOT_HIP] >= 0 && coresets.rtLower[SLOT_HIP] != null
	val hasLegL = mL > 0 &&
		hasChestLower &&
		hasHipLower &&
		slotPos[SLOT_L_TH] >= 0 &&
		coresets.rtLower[SLOT_L_TH] != null &&
		coresets.wLower[SLOT_L_TH] != null &&
		slotPos[SLOT_L_SH] >= 0 &&
		coresets.rtLower[SLOT_L_SH] != null &&
		coresets.wLower[SLOT_L_SH] != null
	val hasLegR = mL > 0 &&
		hasChestLower &&
		hasHipLower &&
		slotPos[SLOT_R_TH] >= 0 &&
		coresets.rtLower[SLOT_R_TH] != null &&
		coresets.wLower[SLOT_R_TH] != null &&
		slotPos[SLOT_R_SH] >= 0 &&
		coresets.rtLower[SLOT_R_SH] != null &&
		coresets.wLower[SLOT_R_SH] != null
	val hasFootL = hasLegL && slotPos[SLOT_L_FOOT] >= 0 && coresets.rtLower[SLOT_L_FOOT] != null && coresets.wLower[SLOT_L_FOOT] != null
	val hasFootR = hasLegR && slotPos[SLOT_R_FOOT] >= 0 && coresets.rtLower[SLOT_R_FOOT] != null && coresets.wLower[SLOT_R_FOOT] != null

	val isLiveStandLock = config.standAnchor != null && !config.standAnchor.hasExplicitStandWindow
	val torsoCfg = buildTorsoPriorConfig(layout, coresets, config, hasChestLower, hasHipLower, hasLegL, hasLegR, isLiveStandLock)
	val slotTbl = buildSlotPriorTables(layout, quarantined, quarantinedMask, spliceBreakTimes, config)
	val activeArms = if (!bodyOnly && slotPos[SLOT_CHEST] >= 0) coresets.arms.filter { slotPos[it.slot] >= 0 && it.m > 0 } else emptyList()
	val hasHipWidthR5 = layout.svfEdges.any { it.first == SLOT_HIP && it.second == SLOT_L_TH } &&
		layout.svfEdges.any { it.first == SLOT_HIP && it.second == SLOT_R_TH }
	val (epR2L, nEpR2L) = if (hasLegL) computeStanceEpisodes(coresets.footQL, coresets.lowerSpL, mL) else IntArray(0) to 0
	val (epR2R, nEpR2R) = if (hasLegR) computeStanceEpisodes(coresets.footQR, coresets.lowerSpR, mL) else IntArray(0) to 0

	val rLayout = buildMapResidualLayout(
		layout, coresets, activeArms, hasLegL, hasLegR, hasFootL, hasFootR,
		epR2L, nEpR2L, epR2R, nEpR2R, torsoCfg,
		slotTbl.torsoDyCohPairs.size,
		slotTbl.legDyCohSlots.size + slotTbl.legBilateralDyCohPairs.size,
		hasHipWidthR5,
	)
	val yFloorHint = config.yFloorHintM
	val yRefKin = if (useCalibratedFixedRatios) stand.yStandHmd - fixedHeightRef else stand.yStandHmd - 1.62
	val (lb, ub) = buildMapBoxBounds(
		layout,
		quarantined,
		quarantinedMask,
		yFloorHint,
		yRefKin,
		config.fixedBoneLengths && spliceBreakTimes.isNotEmpty(),
		config.fixedBoneLengths,
	)
	val calibratedWShM = if (config.initialBoneLengthsM.size > BONE_SHOULDERS_WIDTH &&
		isCustomCalibratedShouldersWidth(config.priorStatus, config.initialBoneLengthsM[BONE_SHOULDERS_WIDTH])
	) {
		config.initialBoneLengthsM[BONE_SHOULDERS_WIDTH]
	} else {
		Double.NaN
	}
	val firstSpliceBreakMap = if (config.fixedBoneLengths && spliceBreakTimes.isNotEmpty()) spliceBreakTimes[0] else Double.POSITIVE_INFINITY
	val uEdgePrior = buildUEdgePriorVec(layout, config.initialBoneLengthsM, config.uNomPriors)
	val boneSpec = buildBonePriorSpec(layout, config, fixedBonesRef, fixedHeightRef, useCalibratedFixedRatios, activeArms.size)

	val ctx = MapSolveContext(
		activeSlots, slotIsImu, slotHasAccel, quarantinedMask, stand, coresets, s1Init, config,
		layout, rLayout, fixedBonesRef, useCalibratedFixedRatios, lowerTbl, torsoCfg, slotTbl, boneSpec,
		headEpGroups, bH, bL, bS, swS, hasLegL, hasLegR, hasFootL, hasFootR, activeArms, hasHipWidthR5,
		yFloorHint, yRefKin, calibratedWShM, firstSpliceBreakMap, epR2L, nEpR2L, epR2R, nEpR2R, uEdgePrior, lb, ub,
		allocJacobian = allocJacobian,
	)
	initArmResidualScales(ctx)
	return ctx
}

internal fun UnifiedCalibrationSolver.sanitizeInternalBonesToBounds(bf: DoubleArray, lb: DoubleArray, ub: DoubleArray, out: DoubleArray) {
	for (j in 0 until NUM_BONES) {
		val raw = if (j < bf.size) bf[j] else DEFAULT_INTERNAL_BONES13[j]
		out[j] = (if (raw.isFinite()) raw else DEFAULT_INTERNAL_BONES13[j]).coerceIn(lb[j], ub[j])
	}
}

internal fun UnifiedCalibrationSolver.makeMapX0(ctx: MapSolveContext, yFloorInit: Double): DoubleArray {
	val layout = ctx.layout
	val x0 = DoubleArray(ctx.pDim)
	val flMin = ctx.lb[layout.idxFloor] + 0.1
	val flMax = ctx.ub[layout.idxFloor] - 0.1
	val yFloorSafe = when {
		yFloorInit.isFinite() -> yFloorInit
		ctx.yRefKin.isFinite() -> ctx.yRefKin
		else -> 0.0
	}
	if (ctx.useCalibratedFixedRatios && ctx.fixedBonesRef != null) {
		sanitizeInternalBonesToBounds(ctx.fixedBonesRef, ctx.lb, ctx.ub, x0)
		if (ctx.calibratedWShM.isFinite()) x0[9] = ctx.calibratedWShM.coerceIn(ctx.lb[9], ctx.ub[9])
	} else {
		val rawH0 = ctx.stand.yStandHmd - yFloorSafe
		val h0 = (if (rawH0.isFinite()) rawH0 else 1.62).coerceIn(1.25, 2.05)
		val initHead = ctx.config.initialBoneLengthsM.getOrElse(BONE_HEAD) { 0.10 }
		x0[0] = (if (initHead.isFinite()) initHead else 0.10).coerceIn(ctx.lb[0], ctx.ub[0])
		x0[1] = 0.055 * h0
		x0[2] = 0.365 * h0
		x0[3] = 0.0
		x0[4] = 0.040
		x0[5] = 0.160 * h0
		x0[6] = 0.255 * h0
		x0[7] = 0.255 * h0
		x0[8] = 0.038 * h0
		x0[9] = if (ctx.calibratedWShM.isFinite()) ctx.calibratedWShM.coerceIn(ctx.lb[9], ctx.ub[9]) else 0.220 * h0
		x0[10] = 0.055 * h0
		x0[11] = 0.195 * h0
		x0[12] = 0.180 * h0
	}
	x0[layout.idxFloor] = yFloorSafe.coerceIn(flMin, flMax)
	x0[layout.idxPsi0] = if (ctx.s1Init.psiBody0.isFinite()) ctx.s1Init.psiBody0 else 0.0
	x0[layout.idxW6t] = 0.68
	for (i in 0 until ctx.k) {
		val slot = ctx.activeSlots[i]
		val phi = ctx.s1Init.phiInit[slot]
		val dy = ctx.s1Init.dyInit[slot]
		x0[layout.phiStart + i] = if (phi.isFinite()) phi else 0.0
		x0[layout.dyStart + i] = if (dy.isFinite()) dy else 0.0
	}
	var uOff = 0
	for (j in layout.uEdgesStart until layout.driftStart) x0[j] = ctx.uEdgePrior[uOff++].coerceIn(ctx.lb[j], ctx.ub[j])
	if (layout.idxArmKsta >= 0) x0[layout.idxArmKsta] = ARM_KSTA_PRIOR_MU
	return x0
}

// -----------------------------------------------------------------------
// Shared Zero-Alloc Kinematics Helpers (World Rot, Curved-Spine Arm, SVF)
// -----------------------------------------------------------------------

internal fun evalSlotWorldRotAt(
	rt: DoubleArray,
	mOff: Int,
	rRight: DoubleArray,
	rrOff: Int,
	yawRad: Double,
	mTmp1: DoubleArray,
	ryTmp: DoubleArray,
	out9: DoubleArray,
	outOff: Int,
) {
	IkMath.mat3Mul(rt, mOff, rRight, rrOff, mTmp1, 0)
	IkMath.rotYMat3(yawRad, ryTmp, 0)
	IkMath.mat3Mul(ryTmp, 0, mTmp1, 0, out9, outOff)
}

internal fun UnifiedCalibrationSolver.evalDriftForSlot(
	ctx: MapSolveContext,
	slotIdx: Int,
	basis: DoubleArray,
	mLen: Int,
	x: DoubleArray,
	outDpsi: DoubleArray,
) {
	val dsi = ctx.layout.driftSlotIndex[slotIdx]
	val nFreeK = ctx.nFreeK
	if (dsi < 0 || nFreeK == 0 || basis.size < mLen * nFreeK) {
		outDpsi.fill(0.0, 0, mLen)
		return
	}
	val base = ctx.layout.driftStart + dsi * nFreeK
	for (m in 0 until mLen) {
		var s = 0.0
		val bOff = m * nFreeK
		for (c in 0 until nFreeK) s += basis[bOff + c] * x[base + c]
		outDpsi[m] = s
	}
}

internal fun UnifiedCalibrationSolver.computeSlotRRight(ctx: MapSolveContext, x: DoubleArray) {
	val layout = ctx.layout
	val psi0 = x[layout.idxPsi0]
	for (i in 0 until ctx.k) {
		val phi = x[layout.phiStart + i]
		val dy = x[layout.dyStart + i]
		IkMath.so3Exp(x[layout.dxzStart + 2 * i], 0.0, x[layout.dxzStart + 2 * i + 1], ctx.dRst, 0)
		IkMath.rotYMat3(psi0 + dy - phi, ctx.ryTmp, 0)
		IkMath.mat3Mul(ctx.ryTmp, 0, ctx.dRst, 0, ctx.rRight, i * 9)
	}
}

internal fun UnifiedCalibrationSolver.fillSlotWorldRots(
	ctx: MapSolveContext,
	slotIdx: Int,
	basis: DoubleArray,
	rt: DoubleArray,
	mLen: Int,
	x: DoubleArray,
	dpsiBuf: DoubleArray,
	dst: DoubleArray,
) {
	evalDriftForSlot(ctx, slotIdx, basis, mLen, x, dpsiBuf)
	val phi = x[ctx.layout.phiStart + slotIdx]
	val rrOff = slotIdx * 9
	for (m in 0 until mLen) {
		evalSlotWorldRotAt(rt, m * 9, ctx.rRight, rrOff, phi - dpsiBuf[m], ctx.mTmp1, ctx.ryTmp, dst, m * 9)
	}
}

internal fun UnifiedCalibrationSolver.precomputeSvfSinCos(ctx: MapSolveContext, x: DoubleArray, stageMode: Int = STAGE_ALL) {
	val layout = ctx.layout
	val mS = ctx.mS
	for (i in 0 until ctx.k) {
		val slot = ctx.activeSlots[i]
		if (stageMode == STAGE_ARM && (layout.armSvfSlotMask and (1 shl slot)) == 0) continue
		evalDriftForSlot(ctx, i, ctx.bS, mS, x, ctx.dpsiSBuf)
		val phi = x[layout.phiStart + i]
		val cArr = ctx.rySvfCos[i]
		val sArr = ctx.rySvfSin[i]
		for (m in 0 until mS) {
			val ang = phi - ctx.dpsiSBuf[m]
			cArr[m] = cos(ang)
			sArr[m] = sin(ang)
		}
	}
}

internal fun UnifiedCalibrationSolver.precomputeHmdNeckAccelSvf(ctx: MapSolveContext, lHead: Double, lNeck: Double) {
	val coresets = ctx.coresets
	for (m in 0 until ctx.mS) {
		IkMath.mat3MulVec(coresets.kHmdSvf, m * 9, 0.0, -lNeck, lHead, ctx.v3Tmp, 0)
		val ao = m * 3
		ctx.aHmdNeckS[ao + 0] = coresets.aHmdSvf[ao + 0] + ctx.v3Tmp[0]
		ctx.aHmdNeckS[ao + 1] = coresets.aHmdSvf[ao + 1] + ctx.v3Tmp[1]
		ctx.aHmdNeckS[ao + 2] = coresets.aHmdSvf[ao + 2] + ctx.v3Tmp[2]
	}
}

// M1a: frozen outer-loop torso-only p_c7_head counter-sway precomputation for R1.
internal fun UnifiedCalibrationSolver.updateHeadTorsoPC7(ctx: MapSolveContext, xSrc: DoubleArray) {
	val mH = ctx.mH
	if (mH <= 0) return
	ctx.pC7Head.fill(0.0)
	val layout = ctx.layout
	val slotPos = ctx.slotPos
	val coresets = ctx.coresets
	if (slotPos[SLOT_CHEST] < 0 || !coresets.hasRtHead[SLOT_CHEST] || coresets.rtHead[SLOT_CHEST] == null) return
	val lChTotH = 0.6154 * xSrc[2] + xSrc[3]
	val lWaH = 0.3846 * xSrc[2] - xSrc[3]
	val lHipH = xSrc[4]
	val w6tH = xSrc[layout.idxW6t]
	for (slH in 0 until 3) {
		val iSlH = slotPos[slH]
		val rtSh = coresets.rtHead[slH]
		if (iSlH < 0 || !coresets.hasRtHead[slH] || rtSh == null) continue
		fillSlotWorldRots(ctx, iSlH, ctx.bH, rtSh, mH, xSrc, ctx.dpsiHeadBuf, ctx.rWHeadTmp[slH])
	}
	val rChH = ctx.rWHeadTmp[SLOT_CHEST]
	val rHpH = ctx.rWHeadTmp[SLOT_HIP]
	val rWaH = ctx.rWHeadTmp[SLOT_WAIST]
	val hasHpH = slotPos[SLOT_HIP] >= 0 && coresets.hasRtHead[SLOT_HIP] && coresets.rtHead[SLOT_HIP] != null
	val hasWaH = layout.hasWaist && slotPos[SLOT_WAIST] >= 0 && coresets.hasRtHead[SLOT_WAIST] && coresets.rtHead[SLOT_WAIST] != null
	for (m in 0 until mH) {
		val ro = m * 9
		var cx = lChTotH * rChH[ro + 1]
		var cy = lChTotH * rChH[ro + 4]
		var cz = lChTotH * rChH[ro + 7]
		if (hasHpH) {
			val wxh: Double
			val wyh: Double
			val wzh: Double
			if (hasWaH) {
				wxh = rWaH[ro + 1]
				wyh = rWaH[ro + 4]
				wzh = rWaH[ro + 7]
			} else {
				IkMath.slerpMat3(rHpH, ro, rChH, ro, w6tH, ctx.mTmp2, 0, ctx.mTmp1, ctx.v3Tmp)
				wxh = ctx.mTmp2[1]
				wyh = ctx.mTmp2[4]
				wzh = ctx.mTmp2[7]
			}
			cx += lWaH * wxh + lHipH * rHpH[ro + 1]
			cy += lWaH * wyh + lHipH * rHpH[ro + 4]
			cz += lWaH * wzh + lHipH * rHpH[ro + 7]
		}
		val po = m * 3
		ctx.pC7Head[po + 0] = cx
		ctx.pC7Head[po + 1] = cy
		ctx.pC7Head[po + 2] = cz
	}
}

internal fun UnifiedCalibrationSolver.evalCurvedSpineArmShoulderInto(
	ctx: MapSolveContext,
	ad: ArmCoresetData,
	x: DoubleArray,
	m: Int,
	csFlags: Int,
	rChIn: DoubleArray,
	outPSh3: DoubleArray,
	outUcy3: DoubleArray,
) {
	val layout = ctx.layout
	val lHead = x[0]
	val lNeck = x[1]
	val halfWSh = 0.5 * ad.sign * x[9]
	val dSh = x[10]
	val mo = m * 9
	val po = m * 3
	val pnx: Double
	val pny: Double
	val pnz: Double
	val ucy0: Double
	val ucy1: Double
	val ucy2: Double
	val rtHp = ad.rtHip
	if ((csFlags and 1) != 0 && rtHp != null) {
		val iHp = ctx.slotPos[SLOT_HIP]
		val phiHp = x[layout.phiStart + iHp]
		evalSlotWorldRotAt(rtHp, mo, ctx.rRight, iHp * 9, phiHp - ctx.dpsiArmHp[m], ctx.mTmp1, ctx.ryTmp, ctx.rHpArmTmp, 0)
		val rtWa = ad.rtWa
		if ((csFlags and 2) != 0 && rtWa != null) {
			val iWa = ctx.slotPos[SLOT_WAIST]
			val phiWa = x[layout.phiStart + iWa]
			evalSlotWorldRotAt(rtWa, mo, ctx.rRight, iWa * 9, phiWa - ctx.dpsiArmWa[m], ctx.mTmp1, ctx.ryTmp, ctx.rWaArmTmp, 0)
		} else {
			IkMath.slerpMat3(ctx.rHpArmTmp, 0, rChIn, 0, x[layout.idxW6t], ctx.rWaArmTmp, 0, ctx.mTmp1, ctx.v3Tmp)
		}
		System.arraycopy(ad.rHmd, mo, ctx.rHmdSpineTmp, 0, 9)
		System.arraycopy(ctx.rHpArmTmp, 0, ctx.rSlSpineTmp, 0, 9)
		System.arraycopy(ctx.rWaArmTmp, 0, ctx.rSlSpineTmp, 9, 9)
		System.arraycopy(rChIn, 0, ctx.rSlSpineTmp, 18, 9)
		CalibrationSig28.computeRawDeltasRad(ctx.rHmdSpineTmp, ctx.rSlSpineTmp, ctx.spineOut4Tmp)
		val dgArr = ad.damperGain
		val dg = if (dgArr != null && m < dgArr.size) dgArr[m] else 1.0
		val dn = ctx.spineOut4Tmp[0] * dg
		val dc = ctx.spineOut4Tmp[2] * dg
		val cn = cos(dn)
		val sn = sin(dn)
		val cc = cos(dc)
		val sc = sin(dc)
		pnx = ad.pHmd[po + 0] + lHead * ad.rHmd[mo + 2] - lNeck * (ad.rHmd[mo + 1] * cn + ad.rHmd[mo + 2] * sn)
		pny = ad.pHmd[po + 1] + lHead * ad.rHmd[mo + 5] - lNeck * (ad.rHmd[mo + 4] * cn + ad.rHmd[mo + 5] * sn)
		pnz = ad.pHmd[po + 2] + lHead * ad.rHmd[mo + 8] - lNeck * (ad.rHmd[mo + 7] * cn + ad.rHmd[mo + 8] * sn)
		ucy0 = rChIn[1] * cc + rChIn[2] * sc
		ucy1 = rChIn[4] * cc + rChIn[5] * sc
		ucy2 = rChIn[7] * cc + rChIn[8] * sc
	} else {
		IkMath.mat3MulVec(ad.rHmd, mo, 0.0, -lNeck, lHead, ctx.v3Tmp, 0)
		pnx = ad.pHmd[po + 0] + ctx.v3Tmp[0]
		pny = ad.pHmd[po + 1] + ctx.v3Tmp[1]
		pnz = ad.pHmd[po + 2] + ctx.v3Tmp[2]
		ucy0 = rChIn[1]
		ucy1 = rChIn[4]
		ucy2 = rChIn[7]
	}
	outPSh3[0] = pnx + halfWSh * rChIn[0] - dSh * ucy0
	outPSh3[1] = pny + halfWSh * rChIn[3] - dSh * ucy1
	outPSh3[2] = pnz + halfWSh * rChIn[6] - dSh * ucy2
	outUcy3[0] = ucy0
	outUcy3[1] = ucy1
	outUcy3[2] = ucy2
}

internal fun UnifiedCalibrationSolver.applyArmKstaLagInto(rUaIn: DoubleArray, ucy3: DoubleArray, kSta: Double, outUa3: DoubleArray) {
	var uax = rUaIn[1]
	var uay = rUaIn[4]
	var uaz = rUaIn[7]
	if (abs(kSta - 1.0) > 1e-6) {
		val ct = (uax * ucy3[0] + uay * ucy3[1] + uaz * ucy3[2]).coerceIn(-1.0, 1.0)
		val thE = min(3.08, acos(ct) / kSta)
		val px = uax - ct * ucy3[0]
		val py = uay - ct * ucy3[1]
		val pz = uaz - ct * ucy3[2]
		val pn = sqrt(px * px + py * py + pz * pz)
		if (pn > 1e-9) {
			val ce = cos(thE)
			val se = sin(thE) / pn
			uax = ce * ucy3[0] + se * px
			uay = ce * ucy3[1] + se * py
			uaz = ce * ucy3[2] + se * pz
		}
	}
	outUa3[0] = uax
	outUa3[1] = uay
	outUa3[2] = uaz
}

/**
 * Evaluates drift splines for CHEST, UA, and optional HIP/WAIST for arm `aIdx` into
 * `ctx.dpsiArmCh/Ua/Hp/Wa`. Returns bitmask: bit 0 = `useCs`, bit 1 = `useWaCs`.
 */
internal fun UnifiedCalibrationSolver.prepareArmChainDrifts(ctx: MapSolveContext, aIdx: Int, ad: ArmCoresetData, x: DoubleArray): Int {
	val iCh = ctx.slotPos[SLOT_CHEST]
	val iUa = ctx.slotPos[ad.slot]
	val ma = ad.m
	evalDriftForSlot(ctx, iCh, ctx.bArms[aIdx], ma, x, ctx.dpsiArmCh)
	evalDriftForSlot(ctx, iUa, ctx.bArms[aIdx], ma, x, ctx.dpsiArmUa)
	val iHp = ctx.slotPos[SLOT_HIP]
	val iWa = ctx.slotPos[SLOT_WAIST]
	val useCs = ad.hasRtHip && ad.rtHip != null && iHp >= 0
	val useWaCs = useCs && ctx.layout.hasWaist && ad.hasRtWa && ad.rtWa != null && iWa >= 0
	if (useCs) {
		evalDriftForSlot(ctx, iHp, ctx.bArms[aIdx], ma, x, ctx.dpsiArmHp)
		if (useWaCs) evalDriftForSlot(ctx, iWa, ctx.bArms[aIdx], ma, x, ctx.dpsiArmWa)
	}
	return (if (useCs) 1 else 0) or (if (useWaCs) 2 else 0)
}

/**
 * Evaluates single arm-ball shoulder pivot (`ctx.armPShOut`), chest-Y (`ctx.armUcyOut`),
 * upper-arm world rotation (`ctx.rUaArmTmp`), k_sta-lagged upper-arm axis (`ctx.armUaOut`),
 * and forearm vector `pHand - pElbow` (`ctx.v3Tmp`). Returns forearm distance `||pHand - pElbow||`.
 */
internal fun UnifiedCalibrationSolver.evalArmElbowKinematicsAt(
	ctx: MapSolveContext,
	ad: ArmCoresetData,
	x: DoubleArray,
	m: Int,
	csFlags: Int,
): Double {
	val layout = ctx.layout
	val iCh = ctx.slotPos[SLOT_CHEST]
	val iUa = ctx.slotPos[ad.slot]
	val mo = m * 9
	evalSlotWorldRotAt(ad.rtCh, mo, ctx.rRight, iCh * 9, x[layout.phiStart + iCh] - ctx.dpsiArmCh[m], ctx.mTmp1, ctx.ryTmp, ctx.mTmp2, 0)
	evalCurvedSpineArmShoulderInto(ctx, ad, x, m, csFlags, ctx.mTmp2, ctx.armPShOut, ctx.armUcyOut)
	evalSlotWorldRotAt(ad.rtUa, mo, ctx.rRight, iUa * 9, x[layout.phiStart + iUa] - ctx.dpsiArmUa[m], ctx.mTmp1, ctx.ryTmp, ctx.rUaArmTmp, 0)
	val kSta = if (layout.idxArmKsta >= 0) x[layout.idxArmKsta] else 1.0
	applyArmKstaLagInto(ctx.rUaArmTmp, ctx.armUcyOut, kSta, ctx.armUaOut)
	val lUa = x[11]
	val po = m * 3
	val vfx = ad.pHand[po + 0] - (ctx.armPShOut[0] - lUa * ctx.armUaOut[0])
	val vfy = ad.pHand[po + 1] - (ctx.armPShOut[1] - lUa * ctx.armUaOut[1])
	val vfz = ad.pHand[po + 2] - (ctx.armPShOut[2] - lUa * ctx.armUaOut[2])
	ctx.v3Tmp[0] = vfx
	ctx.v3Tmp[1] = vfy
	ctx.v3Tmp[2] = vfz
	return sqrt(vfx * vfx + vfy * vfy + vfz * vfz)
}

// -----------------------------------------------------------------------
// Frozen Outer-Loop Weights (Updated Strictly Outside runBoxLm)
// -----------------------------------------------------------------------

private fun UnifiedCalibrationSolver.updateR3RollScale(ctx: MapSolveContext, updateR3Roll: Boolean) {
	val mL = ctx.mL
	val iHp = ctx.slotPos[SLOT_HIP]
	val rtHpL = ctx.coresets.rtLower[SLOT_HIP]
	if (!updateR3Roll || rtHpL == null || iHp < 0 || mL <= 0) {
		ctx.r3RollScale.fill(1.0)
		return
	}
	val rrOff = iHp * 9
	val rr0 = ctx.rRight[rrOff + 0]
	val rr3 = ctx.rRight[rrOff + 3]
	val rr6 = ctx.rRight[rrOff + 6]
	for (m in 0 until mL) {
		val ro = m * 9
		val rollY = 0.28 * (rtHpL[ro + 3] * rr0 + rtHpL[ro + 4] * rr3 + rtHpL[ro + 5] * rr6)
		ctx.r3RollScale[m] = 1.0 / sqrt(1.0 + (rollY / 0.013) * (rollY / 0.013))
	}
}

private fun UnifiedCalibrationSolver.updateLowerHingeWeights(ctx: MapSolveContext, xSrc: DoubleArray) {
	val mL = ctx.mL
	if (mL <= 0 || (!ctx.hasLegL && !ctx.hasLegR)) return
	val layout = ctx.layout
	val sqrtLowerW = ctx.lowerTbl.sqrtLowerW
	for (i in 0 until ctx.k) {
		val slot = ctx.activeSlots[i]
		if (slot < SLOT_L_TH || slot == SLOT_L_UA || slot == SLOT_R_UA) continue
		val dst = ctx.rWL[slot] ?: continue
		val rt = ctx.coresets.rtLower[slot] ?: continue
		fillSlotWorldRots(ctx, i, ctx.bL, rt, mL, xSrc, ctx.dpsiLBuf, dst)
	}
	for (sideI in 0 until 2) {
		if (!(if (sideI == 0) ctx.hasLegL else ctx.hasLegR)) continue
		val thK = if (sideI == 0) SLOT_L_TH else SLOT_R_TH
		val shK = if (sideI == 0) SLOT_L_SH else SLOT_R_SH
		val rTh = ctx.rWL[thK] ?: continue
		val rSh = ctx.rWL[shK] ?: continue
		val wThRaw = ctx.coresets.wLower[thK]
		val wShRaw = ctx.coresets.wLower[shK]
		val iTh = ctx.slotPos[thK]
		val iSh = ctx.slotPos[shK]
		val phiTh = xSrc[layout.phiStart + iTh]
		val phiSh = xSrc[layout.phiStart + iSh]
		evalDriftForSlot(ctx, iTh, ctx.bL, mL, xSrc, ctx.cxAnk)
		evalDriftForSlot(ctx, iSh, ctx.bL, mL, xSrc, ctx.czAnk)
		val swKnSide = ctx.swKn[sideI]
		val invSigZSide = ctx.invSigR6z[sideI]
		val invSigTwSide = ctx.invSigR6tw[sideI]
		for (m in 0 until mL) {
			val ro = m * 9
			val phiKn = acos((rTh[ro + 1] * rSh[ro + 1] + rTh[ro + 4] * rSh[ro + 4] + rTh[ro + 7] * rSh[ro + 7]).coerceIn(-1.0, 1.0))
			val gKn = (phiKn - 0.85) / 0.55
			swKnSide[m] = sqrt(exp(-0.5 * gKn * gKn)) * sqrtLowerW[m]
			if (wThRaw != null && wShRaw != null) {
				val wo = m * 3
				val aTh = phiTh - ctx.cxAnk[m]
				val cTh = cos(aTh)
				val sTh = sin(aTh)
				val aSh = phiSh - ctx.czAnk[m]
				val cSh = cos(aSh)
				val sSh = sin(aSh)
				val dwx = (cTh * wThRaw[wo] + sTh * wThRaw[wo + 2]) - (cSh * wShRaw[wo] + sSh * wShRaw[wo + 2])
				val dwy = wThRaw[wo + 1] - wShRaw[wo + 1]
				val dwz = (-sTh * wThRaw[wo] + cTh * wThRaw[wo + 2]) - (-sSh * wShRaw[wo] + cSh * wShRaw[wo + 2])
				invSigZSide[m] = 1.0 / sqrt(0.45 * 0.45 + (0.25 * 0.25) * (dwx * dwx + dwy * dwy + dwz * dwz))
			} else {
				invSigZSide[m] = 1.0 / 0.45
			}
			invSigTwSide[m] = 1.0 / sqrt(0.30 * 0.30 + (0.15 * phiKn) * (0.15 * phiKn))
		}
		if (if (sideI == 0) ctx.hasFootL else ctx.hasFootR) {
			val rFt = ctx.rWL[if (sideI == 0) SLOT_L_FOOT else SLOT_R_FOOT] ?: continue
			val swAnkSide = ctx.swAnk[sideI]
			for (m in 0 until mL) {
				val ro = m * 9
				val phiAnk = acos((rSh[ro + 1] * rFt[ro + 1] + rSh[ro + 4] * rFt[ro + 4] + rSh[ro + 7] * rFt[ro + 7]).coerceIn(-1.0, 1.0))
				val gAnk = (phiAnk - 0.35) / 0.35
				swAnkSide[m] = sqrt(exp(-0.5 * gAnk * gAnk)) * sqrtLowerW[m]
			}
		}
	}
}

private fun UnifiedCalibrationSolver.updateArmBendWeights(ctx: MapSolveContext, xSrc: DoubleArray) {
	if (ctx.activeArms.isEmpty() || ctx.slotPos[SLOT_CHEST] < 0) return
	for (aIdx in ctx.activeArms.indices) {
		val ad = ctx.activeArms[aIdx]
		if (ctx.slotPos[ad.slot] < 0) continue
		val csFlags = prepareArmChainDrifts(ctx, aIdx, ad, xSrc)
		val swArm = ctx.sqrtWArms[aIdx]
		val wBendOut = ctx.wBendArms[aIdx]
		val rh = if (ad.hasChA && ad.chAUseRot) ad.rHand else null
		var sumUx = 0.0
		var sumUy = 0.0
		var sumUz = 0.0
		var sumVx = 0.0
		var sumVy = 0.0
		var sumVz = 0.0
		var sumW = 0.0
		var cntU = 0
		for (m in 0 until ad.m) {
			val faD = evalArmElbowKinematicsAt(ctx, ad, xSrc, m, csFlags)
			val invFa = 1.0 / (faD + 1e-9)
			val cosEl = ((-ctx.armUaOut[0]) * ctx.v3Tmp[0] + (-ctx.armUaOut[1]) * ctx.v3Tmp[1] + (-ctx.armUaOut[2]) * ctx.v3Tmp[2]) * invFa
			val cCl = cosEl.coerceIn(-1.0, 1.0)
			wBendOut[m] = sqrt(max(0.0, 1.0 - cCl * cCl)) * swArm[m]
			if (rh != null && (ad.chAValid == null || ad.chAValid[m])) {
				val wm = swArm[m] * swArm[m]
				if (wm > 0.0 && wm.isFinite()) {
					val pRaw = ad.pHandRaw ?: ad.pHand
					val po = m * 3
					val lUa = xSrc[11]
					val dx = (ctx.armPShOut[0] - lUa * ctx.armUaOut[0]) - pRaw[po + 0]
					val dy = (ctx.armPShOut[1] - lUa * ctx.armUaOut[1]) - pRaw[po + 1]
					val dz = (ctx.armPShOut[2] - lUa * ctx.armUaOut[2]) - pRaw[po + 2]
					val dn = sqrt(dx * dx + dy * dy + dz * dz).coerceAtLeast(1e-6)
					val ux = dx / dn
					val uy = dy / dn
					val uz = dz / dn
					val ro = m * 9
					sumUx += (rh[ro + 0] * ux + rh[ro + 3] * uy + rh[ro + 6] * uz) * wm
					sumUy += (rh[ro + 1] * ux + rh[ro + 4] * uy + rh[ro + 7] * uz) * wm
					sumUz += (rh[ro + 2] * ux + rh[ro + 5] * uy + rh[ro + 8] * uz) * wm
					sumVx += (rh[ro + 0] * dx + rh[ro + 3] * dy + rh[ro + 6] * dz) * wm
					sumVy += (rh[ro + 1] * dx + rh[ro + 4] * dy + rh[ro + 7] * dz) * wm
					sumVz += (rh[ro + 2] * dx + rh[ro + 5] * dy + rh[ro + 8] * dz) * wm
					sumW += wm
					cntU++
				}
			}
		}
		if (ad.hasChA && cntU >= 6) {
			val un = sqrt(sumUx * sumUx + sumUy * sumUy + sumUz * sumUz)
			// Only apply the rotational lever arm K_ctrl * v_el when the controller/wrist
			// frame tracks the forearm coherently (mean resultant length >= 0.65 for rigid grips;
			// >= 0.96 for optical wrists so +-20 deg wrist flex/pronation does not cause E[cos(theta)] shortening).
			val cohMin = if (ad.chACtrlIsWrist) 0.96 else 0.65
			if (sumW > 1e-9 && un >= cohMin * sumW) {
				ad.chAUCtrlEl[0] = sumUx / un
				ad.chAUCtrlEl[1] = sumUy / un
				ad.chAUCtrlEl[2] = sumUz / un
				ad.chACtrlElVec[0] = sumVx / sumW
				ad.chACtrlElVec[1] = sumVy / sumW
				ad.chACtrlElVec[2] = sumVz / sumW
			} else {
				ad.chAUCtrlEl[0] = 0.0
				ad.chAUCtrlEl[1] = 0.0
				ad.chAUCtrlEl[2] = 0.0
				ad.chACtrlElVec[0] = 0.0
				ad.chACtrlElVec[1] = 0.0
				ad.chACtrlElVec[2] = 0.0
			}
		} else if (ad.hasChA) {
			ad.chAUCtrlEl[0] = 0.0
			ad.chAUCtrlEl[1] = 0.0
			ad.chAUCtrlEl[2] = 0.0
			ad.chACtrlElVec[0] = 0.0
			ad.chACtrlElVec[1] = 0.0
			ad.chACtrlElVec[2] = 0.0
		}
	}
}

internal fun UnifiedCalibrationSolver.updateFrozenWeights(
	ctx: MapSolveContext,
	xSrc: DoubleArray,
	updateR3Roll: Boolean,
	updateArmsOnly: Boolean = false,
) {
	computeSlotRRight(ctx, xSrc)
	if (!updateArmsOnly) {
		updateHeadTorsoPC7(ctx, xSrc)
		updateR3RollScale(ctx, updateR3Roll)
		updateLowerHingeWeights(ctx, xSrc)
	}
	updateArmBendWeights(ctx, xSrc)
}

// -----------------------------------------------------------------------
// Residual Block Evaluators (R1, R2/R3/R6, R4, R5, Priors & Dispatcher)
// -----------------------------------------------------------------------

internal fun UnifiedCalibrationSolver.evalHeadResiduals(
	ctx: MapSolveContext,
	lHead: Double,
	lNeck: Double,
	dataWeights: DoubleArray?,
	outRes: DoubleArray,
) {
	val coresets = ctx.coresets
	val rLayout = ctx.rLayout
	for (m in 0 until ctx.mH) {
		IkMath.mat3MulVec(coresets.rHmdHead, m * 9, 0.0, -lNeck, lHead, ctx.v3Tmp, 0)
		val po = m * 3
		ctx.pNeckH[po + 0] = coresets.pHmdHead[po + 0] - ctx.pC7Head[po + 0] + ctx.v3Tmp[0]
		ctx.pNeckH[po + 1] = coresets.pHmdHead[po + 1] - ctx.pC7Head[po + 1] + ctx.v3Tmp[1]
		ctx.pNeckH[po + 2] = coresets.pHmdHead[po + 2] - ctx.pC7Head[po + 2] + ctx.v3Tmp[2]
	}
	val invSig1 = 1.0 / 0.014
	val useIrlsHead = dataWeights != null
	val headOk = ctx.v5Bout?.headOk
	for (grp in ctx.headEpGroups) {
		if (useIrlsHead) {
			var swx = 0.0
			var swy = 0.0
			var swz = 0.0
			var mx = 0.0
			var my = 0.0
			var mz = 0.0
			for (idx in grp) {
				val o = rLayout.r1Start + idx * 3
				val hw = if (headOk == null || headOk[idx]) coresets.headW[idx] else 0.0
				val wx = dataWeights[o + 0]
				val wy = dataWeights[o + 1]
				val wz = dataWeights[o + 2]
				val wex = hw * wx * wx
				val wey = hw * wy * wy
				val wez = hw * wz * wz
				swx += wex
				swy += wey
				swz += wez
				mx += ctx.pNeckH[idx * 3 + 0] * wex
				my += ctx.pNeckH[idx * 3 + 1] * wey
				mz += ctx.pNeckH[idx * 3 + 2] * wez
			}
			mx = if (swx > 1e-6) mx / swx else 0.0
			my = if (swy > 1e-6) my / swy else 0.0
			mz = if (swz > 1e-6) mz / swz else 0.0
			for (idx in grp) {
				val sc = if (headOk == null || headOk[idx]) sqrt(coresets.headW[idx]) * invSig1 else 0.0
				val o = rLayout.r1Start + idx * 3
				outRes[o + 0] = if (swx > 1e-6) (ctx.pNeckH[idx * 3 + 0] - mx) * sc else 0.0
				outRes[o + 1] = if (swy > 1e-6) (ctx.pNeckH[idx * 3 + 1] - my) * sc else 0.0
				outRes[o + 2] = if (swz > 1e-6) (ctx.pNeckH[idx * 3 + 2] - mz) * sc else 0.0
			}
		} else {
			var sw = 0.0
			var mx = 0.0
			var my = 0.0
			var mz = 0.0
			for (idx in grp) {
				val w = if (headOk == null || headOk[idx]) coresets.headW[idx] else 0.0
				sw += w
				mx += ctx.pNeckH[idx * 3 + 0] * w
				my += ctx.pNeckH[idx * 3 + 1] * w
				mz += ctx.pNeckH[idx * 3 + 2] * w
			}
			if (sw > 1e-6) {
				mx /= sw
				my /= sw
				mz /= sw
				for (idx in grp) {
					val sc = if (headOk == null || headOk[idx]) sqrt(coresets.headW[idx]) * invSig1 else 0.0
					val o = rLayout.r1Start + idx * 3
					outRes[o + 0] = (ctx.pNeckH[idx * 3 + 0] - mx) * sc
					outRes[o + 1] = (ctx.pNeckH[idx * 3 + 1] - my) * sc
					outRes[o + 2] = (ctx.pNeckH[idx * 3 + 2] - mz) * sc
				}
			} else {
				for (idx in grp) {
					val o = rLayout.r1Start + idx * 3
					outRes[o + 0] = 0.0
					outRes[o + 1] = 0.0
					outRes[o + 2] = 0.0
				}
			}
		}
	}
	if (dataWeights != null) for (i in rLayout.r1Start until rLayout.r1Start + rLayout.r1Len) outRes[i] *= dataWeights[i]
}

internal fun UnifiedCalibrationSolver.evalTorsoLegKinematicsResiduals(
	ctx: MapSolveContext,
	x: DoubleArray,
	dataWeights: DoubleArray?,
	outRes: DoubleArray,
) {
	val layout = ctx.layout
	val rLayout = ctx.rLayout
	val coresets = ctx.coresets
	val mL = ctx.mL
	for (i in 0 until ctx.k) {
		val slot = ctx.activeSlots[i]
		val dst = ctx.rWL[slot] ?: continue
		val rt = coresets.rtLower[slot] ?: continue
		fillSlotWorldRots(ctx, i, ctx.bL, rt, mL, x, ctx.dpsiLBuf, dst)
	}
	val rCh = ctx.rWL[SLOT_CHEST]
	if (rCh == null) {
		outRes.fill(0.0, rLayout.r236Start, rLayout.r236Start + rLayout.r236Len)
		return
	}
	var ptr = rLayout.r236Start
	val rHp = ctx.rWL[SLOT_HIP]
	if (rHp != null) {
		val lHead = x[0]
		val lNeck = x[1]
		val lChTot = 0.6154 * x[2] + x[3]
		val lWa = 0.3846 * x[2] - x[3]
		val lHip = x[4]
		val yFloor = x[layout.idxFloor]
		val w6t = x[layout.idxW6t]
		val rWaOpt = if (layout.hasWaist) ctx.rWL[SLOT_WAIST] else null
		val rWaSrc = if (rWaOpt != null) {
			rWaOpt
		} else {
			for (m in 0 until mL) IkMath.slerpMat3(rHp, m * 9, rCh, m * 9, w6t, ctx.rWaL, m * 9, ctx.mTmp1, ctx.v3Tmp)
			ctx.rWaL
		}
		val rLtOpt = ctx.rWL[SLOT_L_TH]
		val rRtOpt = ctx.rWL[SLOT_R_TH]
		val rLsOpt = ctx.rWL[SLOT_L_SH]
		val rRsOpt = ctx.rWL[SLOT_R_SH]
		val damperGains = ctx.s1Init.lowerDamperGain
		for (m in 0 until mL) {
			val ro = m * 9
			val po = m * 3
			System.arraycopy(coresets.rHmdLower, ro, ctx.rHmdSpineTmp, 0, 9)
			System.arraycopy(rHp, ro, ctx.rSlSpineTmp, 0, 9)
			System.arraycopy(rWaSrc, ro, ctx.rSlSpineTmp, 9, 9)
			System.arraycopy(rCh, ro, ctx.rSlSpineTmp, 18, 9)
			System.arraycopy(rLtOpt ?: rHp, ro, ctx.rSlSpineTmp, 27, 9)
			System.arraycopy(rRtOpt ?: rHp, ro, ctx.rSlSpineTmp, 36, 9)
			System.arraycopy(rLsOpt ?: rHp, ro, ctx.rSlSpineTmp, 45, 9)
			System.arraycopy(rRsOpt ?: rHp, ro, ctx.rSlSpineTmp, 54, 9)
			CalibrationSig28.computeRawDeltasRad(ctx.rHmdSpineTmp, ctx.rSlSpineTmp, ctx.spineOut4Tmp)
			val dg = damperGains[m]
			val dNk = ctx.spineOut4Tmp[0] * dg
			val dCh = ctx.spineOut4Tmp[2] * dg
			val dWa = ctx.spineOut4Tmp[3] * dg
			val cNk = cos(dNk)
			val sNk = sin(dNk)
			val cCh = cos(dCh)
			val sCh = sin(dCh)
			val cWa = cos(dWa)
			val sWa = sin(dWa)
			val pn0 = coresets.pHmdLower[po + 0] + lHead * ctx.rHmdSpineTmp[2] - lNeck * (ctx.rHmdSpineTmp[1] * cNk + ctx.rHmdSpineTmp[2] * sNk)
			val pn1 = coresets.pHmdLower[po + 1] + lHead * ctx.rHmdSpineTmp[5] - lNeck * (ctx.rHmdSpineTmp[4] * cNk + ctx.rHmdSpineTmp[5] * sNk)
			val pn2 = coresets.pHmdLower[po + 2] + lHead * ctx.rHmdSpineTmp[8] - lNeck * (ctx.rHmdSpineTmp[7] * cNk + ctx.rHmdSpineTmp[8] * sNk)
			ctx.pNeckL[po + 0] = pn0
			ctx.pNeckL[po + 1] = pn1
			ctx.pNeckL[po + 2] = pn2
			ctx.pHipL[po + 0] = pn0 - lChTot * (rCh[ro + 1] * cCh + rCh[ro + 2] * sCh) - lWa * (rWaSrc[ro + 1] * cWa + rWaSrc[ro + 2] * sWa) - lHip * rHp[ro + 1]
			ctx.pHipL[po + 1] = pn1 - lChTot * (rCh[ro + 4] * cCh + rCh[ro + 5] * sCh) - lWa * (rWaSrc[ro + 4] * cWa + rWaSrc[ro + 5] * sWa) - lHip * rHp[ro + 4]
			ctx.pHipL[po + 2] = pn2 - lChTot * (rCh[ro + 7] * cCh + rCh[ro + 8] * sCh) - lWa * (rWaSrc[ro + 7] * cWa + rWaSrc[ro + 8] * sWa) - lHip * rHp[ro + 7]
		}
		val useR2Irls = dataWeights != null && ctx.r2FacIrls != null
		val legLStart = ptr
		if (ctx.hasLegL) ptr = evalSingleLegResiduals(ctx, x, 0, rHp, ptr, outRes, useR2Irls)
		val legRStart = ptr
		if (ctx.hasLegR) ptr = evalSingleLegResiduals(ctx, x, 1, rHp, ptr, outRes, useR2Irls)
		val lt = ctx.lowerTbl
		if (ctx.hasLegL && ctx.hasLegR) {
			for (m in 0 until mL) {
				val fL = lt.r3FracL[m]
				outRes[ptr++] = (fL * ctx.pSoleYL[m] + (1.0 - fL) * ctx.pSoleYR[m] - yFloor) * (lt.r3WeightCommon[m] * ctx.r3RollScale[m])
			}
		} else if (ctx.hasLegL) {
			for (m in 0 until mL) outRes[ptr++] = (ctx.pSoleYL[m] - yFloor) * (lt.sqrtWSpL[m] * ctx.r3RollScale[m])
		} else if (ctx.hasLegR) {
			for (m in 0 until mL) outRes[ptr++] = (ctx.pSoleYR[m] - yFloor) * (lt.sqrtWSpR[m] * ctx.r3RollScale[m])
		}
		if (dataWeights != null) {
			if (useR2Irls) {
				val r2Len = mL * 2
				val r2LEnd = if (ctx.hasLegL) legLStart + r2Len else -1
				val r2REnd = if (ctx.hasLegR) legRStart + r2Len else -1
				for (i in rLayout.r236Start until rLayout.r236Start + rLayout.r236Len) {
					val inL = ctx.hasLegL && i in legLStart until r2LEnd
					val inR = ctx.hasLegR && i in legRStart until r2REnd
					if (!inL && !inR) outRes[i] *= dataWeights[i]
				}
			} else {
				for (i in rLayout.r236Start until rLayout.r236Start + rLayout.r236Len) outRes[i] *= dataWeights[i]
			}
		}
	}
}

private fun evalHingeBlock(
	mL: Int,
	rParent: DoubleArray,
	rChild: DoubleArray,
	wParentRaw: DoubleArray,
	wChildRaw: DoubleArray,
	phiParent: Double,
	phiChild: Double,
	dpsiParent: DoubleArray,
	dpsiChild: DoubleArray,
	swArr: DoubleArray,
	invSigY: Double,
	invSigZArr: DoubleArray?,
	invSigZConst: Double,
	invSigTwArr: DoubleArray?,
	invSigTwConst: Double,
	lowerT: DoubleArray?,
	firstSpliceBreak: Double,
	startPtr: Int,
	outRes: DoubleArray,
): Int {
	val yOff = startPtr
	val zOff = startPtr + mL
	val twOff = startPtr + 2 * mL
	for (m in 0 until mL) {
		val ro = m * 9
		val wo = m * 3
		val sw = swArr[m]
		val aP = phiParent - dpsiParent[m]
		val cP = cos(aP)
		val sP = sin(aP)
		val aC = phiChild - dpsiChild[m]
		val cC = cos(aC)
		val sC = sin(aC)
		val dwx = (cP * wParentRaw[wo] + sP * wParentRaw[wo + 2]) - (cC * wChildRaw[wo] + sC * wChildRaw[wo + 2])
		val dwy = wParentRaw[wo + 1] - wChildRaw[wo + 1]
		val dwz = (-sP * wParentRaw[wo] + cP * wParentRaw[wo + 2]) - (-sC * wChildRaw[wo] + cC * wChildRaw[wo + 2])
		val invZ = if (invSigZArr != null) invSigZArr[m] else invSigZConst
		outRes[yOff + m] = (dwx * rParent[ro + 1] + dwy * rParent[ro + 4] + dwz * rParent[ro + 7]) * sw * invSigY
		outRes[zOff + m] = (dwx * rParent[ro + 2] + dwy * rParent[ro + 5] + dwz * rParent[ro + 8]) * sw * invZ
		outRes[twOff + m] = if (lowerT == null || lowerT[m] < firstSpliceBreak) {
			val invTw = if (invSigTwArr != null) invSigTwArr[m] else invSigTwConst
			(rParent[ro + 0] * rChild[ro + 2] + rParent[ro + 3] * rChild[ro + 5] + rParent[ro + 6] * rChild[ro + 8]) * sw * invTw
		} else {
			0.0
		}
	}
	return startPtr + 3 * mL
}

internal fun UnifiedCalibrationSolver.evalSingleLegResiduals(
	ctx: MapSolveContext,
	x: DoubleArray,
	sideI: Int,
	rHp: DoubleArray,
	startPtr: Int,
	outRes: DoubleArray,
	useR2Irls: Boolean = false,
): Int {
	val layout = ctx.layout
	val coresets = ctx.coresets
	val mL = ctx.mL
	val thK = if (sideI == 0) SLOT_L_TH else SLOT_R_TH
	val shK = if (sideI == 0) SLOT_L_SH else SLOT_R_SH
	val ftK = if (sideI == 0) SLOT_L_FOOT else SLOT_R_FOOT
	val hasFoot = if (sideI == 0) ctx.hasFootL else ctx.hasFootR
	val expectedLen = (mL * 2) + (max(0, mL - 1) * 2) + (mL * 3) + (if (hasFoot) mL * 3 else 0)
	val pSoleSide = if (sideI == 0) ctx.pSoleYL else ctx.pSoleYR
	val rTh = ctx.rWL[thK]
	val rSh = ctx.rWL[shK]
	val wThRaw = coresets.wLower[thK]
	val wShRaw = coresets.wLower[shK]
	if (rTh == null || rSh == null || wThRaw == null || wShRaw == null) {
		pSoleSide.fill(x[layout.idxFloor])
		outRes.fill(0.0, startPtr, startPtr + expectedLen)
		return startPtr + expectedLen
	}
	var ptr = startPtr
	val halfW = (if (sideI == 0) -0.5 else +0.5) * x[5]
	val lTh = x[6]
	val lTi = x[7]
	val hAnk = x[8]
	for (m in 0 until mL) {
		val ro = m * 9
		val po = m * 3
		ctx.pxAnk[m] = (ctx.pHipL[po + 0] + halfW * rHp[ro + 0]) - lTh * rTh[ro + 1] - lTi * rSh[ro + 1]
		pSoleSide[m] = ((ctx.pHipL[po + 1] + halfW * rHp[ro + 3]) - lTh * rTh[ro + 4] - lTi * rSh[ro + 4]) - hAnk
		ctx.pzAnk[m] = (ctx.pHipL[po + 2] + halfW * rHp[ro + 6]) - lTh * rTh[ro + 7] - lTi * rSh[ro + 7]
	}

	val fac = if (useR2Irls) ctx.r2FacIrls!![sideI] else ctx.r2Fac[sideI]
	fac.solveXZ(ctx.pxAnk, ctx.pzAnk, ctx.cxAnk, ctx.czAnk, ctx.yxAnk, ctx.yzAnk)
	for (m in 0 until mL) {
		val sl = fac.sqrtLam[m]
		outRes[ptr++] = sl * (ctx.pxAnk[m] - ctx.cxAnk[m])
		outRes[ptr++] = sl * (ctx.pzAnk[m] - ctx.czAnk[m])
	}
	for (m in 0 until mL - 1) {
		val sk = fac.sqrtKap[m]
		outRes[ptr++] = sk * (ctx.cxAnk[m + 1] - ctx.cxAnk[m])
		outRes[ptr++] = sk * (ctx.czAnk[m + 1] - ctx.czAnk[m])
	}

	val iTh = ctx.slotPos[thK]
	val iSh = ctx.slotPos[shK]
	val phiTh = x[layout.phiStart + iTh]
	val phiSh = x[layout.phiStart + iSh]
	evalDriftForSlot(ctx, iTh, ctx.bL, mL, x, ctx.cxAnk)
	evalDriftForSlot(ctx, iSh, ctx.bL, mL, x, ctx.czAnk)
	ptr = evalHingeBlock(
		mL, rTh, rSh, wThRaw, wShRaw, phiTh, phiSh, ctx.cxAnk, ctx.czAnk,
		ctx.swKn[sideI], 1.0 / 0.45, ctx.invSigR6z[sideI], 1.0 / 0.45,
		ctx.invSigR6tw[sideI], 1.0 / 0.30, coresets.lowerT, ctx.firstSpliceBreakMap, ptr, outRes,
	)

	if (hasFoot) {
		val rFt = ctx.rWL[ftK]
		val wFtRaw = coresets.wLower[ftK]
		if (rFt != null && wFtRaw != null) {
			val iFt = ctx.slotPos[ftK]
			evalDriftForSlot(ctx, iFt, ctx.bL, mL, x, ctx.yxAnk)
			ptr = evalHingeBlock(
				mL, rSh, rFt, wShRaw, wFtRaw, phiSh, x[layout.phiStart + iFt], ctx.czAnk, ctx.yxAnk,
				ctx.swAnk[sideI], 1.0 / 0.65, null, 1.0 / 0.65,
				null, 1.0 / 0.40, null, Double.POSITIVE_INFINITY, ptr, outRes,
			)
		} else {
			outRes.fill(0.0, ptr, ptr + 3 * mL)
			ptr += 3 * mL
		}
	}
	return ptr
}

internal fun UnifiedCalibrationSolver.evalArmResiduals(
	ctx: MapSolveContext,
	x: DoubleArray,
	dataWeights: DoubleArray?,
	outRes: DoubleArray,
) {
	val rLayout = ctx.rLayout
	if (ctx.slotPos[SLOT_CHEST] < 0) {
		outRes.fill(0.0, rLayout.r4Start, rLayout.r4Start + rLayout.r4Len)
		return
	}
	val lHead = x[0]
	val lNeck = x[1]
	val lUa = x[11]
	val lLa = x[12]
	val dEffCtrl = hypot(lLa + ctx.config.handOffsetZ, ctx.config.handOffsetY)
	val iCh = ctx.slotPos[SLOT_CHEST]
	var ptr = rLayout.r4Start
	for (aIdx in ctx.activeArms.indices) {
		val ad = ctx.activeArms[aIdx]
		val ma = ad.m
		val nCh = if (ad.hasChA) 6 else 3
		if (ctx.slotPos[ad.slot] < 0) {
			outRes.fill(0.0, ptr, ptr + nCh * ma)
			ptr += nCh * ma
			continue
		}
		val dEff = if (ad.usesWristPos) lLa else dEffCtrl
		val invSigDist = ctx.invSigArmDist[aIdx]
		val invSigOrth = ctx.invSigArmOrth[aIdx]
		val invSigFwd = ctx.invSigArmFwd[aIdx]
		val csFlags = prepareArmChainDrifts(ctx, aIdx, ad, x)
		val swArm = ctx.sqrtWArms[aIdx]
		val wBendArm = ctx.wBendArms[aIdx]
		val r4aOff = ptr
		val r4bOrthOff = ptr + ma
		val r4bFwdOff = ptr + 2 * ma
		for (m in 0 until ma) {
			val faD = evalArmElbowKinematicsAt(ctx, ad, x, m, csFlags)
			outRes[r4aOff + m] = (faD - dEff) * (swArm[m] * invSigDist)
			val invFa = 1.0 / (faD + 1e-9)
			val fhx = ctx.v3Tmp[0] * invFa
			val fhy = ctx.v3Tmp[1] * invFa
			val fhz = ctx.v3Tmp[2] * invFa
			val wb = wBendArm[m]
			outRes[r4bOrthOff + m] = (ctx.rUaArmTmp[0] * fhx + ctx.rUaArmTmp[3] * fhy + ctx.rUaArmTmp[6] * fhz) * (wb * invSigOrth)
			val fwdDot = (-ctx.rUaArmTmp[2]) * fhx + (-ctx.rUaArmTmp[5]) * fhy + (-ctx.rUaArmTmp[8]) * fhz
			outRes[r4bFwdOff + m] = max(0.0, -fwdDot) * (wb * invSigFwd)
		}
		if (ad.hasChA) {
			val chAXOff = ptr + 3 * ma
			val chAYOff = ptr + 4 * ma
			val chAZOff = ptr + 5 * ma
			val aHmd = ad.chAAHmd!!
			val kHmd = ad.chAKHmd!!
			val kCh = ad.chAKCh!!
			val kUa = ad.chAKUa!!
			val aCtrl = ad.chAACtrl!!
			val kCtrl = ad.chAKCtrl
			val cVal = ad.chAValid!!
			val iUa = ctx.slotPos[ad.slot]
			val halfWSh = 0.5 * ad.sign * x[9]
			val dSh = x[10]
			IkMath.mat3MulVec(ctx.rRight, iCh * 9, halfWSh, -dSh, 0.0, ctx.v3Tmp, 0)
			val shRx = ctx.v3Tmp[0]
			val shRy = ctx.v3Tmp[1]
			val shRz = ctx.v3Tmp[2]
			IkMath.mat3MulVec(ctx.rRight, iUa * 9, 0.0, 1.0, 0.0, ctx.v3Tmp, 0)
			val uaRx = ctx.v3Tmp[0]
			val uaRy = ctx.v3Tmp[1]
			val uaRz = ctx.v3Tmp[2]
			val phiCh0 = x[ctx.layout.phiStart + iCh]
			val phiUa0 = x[ctx.layout.phiStart + iUa]
			val cxEl: Double
			val cyEl: Double
			val czEl: Double
			val hasU: Boolean
			if (ad.chACtrlIsWrist) {
				cxEl = ad.chAUCtrlEl[0] * lLa
				cyEl = ad.chAUCtrlEl[1] * lLa
				czEl = ad.chAUCtrlEl[2] * lLa
				hasU = (ad.chAUCtrlEl[0] * ad.chAUCtrlEl[0] + ad.chAUCtrlEl[1] * ad.chAUCtrlEl[1] + ad.chAUCtrlEl[2] * ad.chAUCtrlEl[2]) > 0.25
			} else {
				cxEl = ad.chACtrlElVec[0]
				cyEl = ad.chACtrlElVec[1]
				czEl = ad.chACtrlElVec[2]
				hasU = (cxEl * cxEl + cyEl * cyEl + czEl * czEl) > 0.01
			}
			val chAScale = ctx.chAScale
			for (m in 0 until ma) {
				if (!cVal[m]) {
					outRes[chAXOff + m] = 0.0
					outRes[chAYOff + m] = 0.0
					outRes[chAZOff + m] = 0.0
					continue
				}
				val po = m * 3
				val ko = m * 9
				val aNx = aHmd[po + 0] + kHmd[ko + 1] * (-lNeck) + kHmd[ko + 2] * lHead
				val aNy = aHmd[po + 1] + kHmd[ko + 4] * (-lNeck) + kHmd[ko + 5] * lHead
				val aNz = aHmd[po + 2] + kHmd[ko + 7] * (-lNeck) + kHmd[ko + 8] * lHead
				val c0 = kCh[ko + 0] * shRx + kCh[ko + 1] * shRy + kCh[ko + 2] * shRz
				val c1 = kCh[ko + 3] * shRx + kCh[ko + 4] * shRy + kCh[ko + 5] * shRz
				val c2 = kCh[ko + 6] * shRx + kCh[ko + 7] * shRy + kCh[ko + 8] * shRz
				val pCh = phiCh0 - ctx.dpsiArmCh[m]
				val ccC = cos(pCh)
				val csC = sin(pCh)
				val u0 = kUa[ko + 0] * uaRx + kUa[ko + 1] * uaRy + kUa[ko + 2] * uaRz
				val u1 = kUa[ko + 3] * uaRx + kUa[ko + 4] * uaRy + kUa[ko + 5] * uaRz
				val u2 = kUa[ko + 6] * uaRx + kUa[ko + 7] * uaRy + kUa[ko + 8] * uaRz
				val pUa = phiUa0 - ctx.dpsiArmUa[m]
				val ccU = cos(pUa)
				val csU = sin(pUa)
				val aElShX = aNx + (ccC * c0 + csC * c2) - lUa * (ccU * u0 + csU * u2)
				val aElShY = aNy + c1 - lUa * u1
				val aElShZ = aNz + (-csC * c0 + ccC * c2) - lUa * (-csU * u0 + ccU * u2)
				var aElCX = aCtrl[po + 0]
				var aElCY = aCtrl[po + 1]
				var aElCZ = aCtrl[po + 2]
				if (kCtrl != null && hasU) {
					aElCX += kCtrl[ko + 0] * cxEl + kCtrl[ko + 1] * cyEl + kCtrl[ko + 2] * czEl
					aElCY += kCtrl[ko + 3] * cxEl + kCtrl[ko + 4] * cyEl + kCtrl[ko + 5] * czEl
					aElCZ += kCtrl[ko + 6] * cxEl + kCtrl[ko + 7] * cyEl + kCtrl[ko + 8] * czEl
				}
				val w = swArm[m] * chAScale
				outRes[chAXOff + m] = (aElShX - aElCX) * w
				outRes[chAYOff + m] = (aElShY - aElCY) * w
				outRes[chAZOff + m] = (aElShZ - aElCZ) * w
			}
		}
		ptr += nCh * ma
	}
	if (dataWeights != null) for (i in rLayout.r4Start until rLayout.r4Start + rLayout.r4Len) outRes[i] *= dataWeights[i]
}

internal fun UnifiedCalibrationSolver.evalSvfResiduals(
	ctx: MapSolveContext,
	x: DoubleArray,
	dataWeights: DoubleArray?,
	outRes: DoubleArray,
	stageMode: Int = STAGE_ALL,
	edgeFilterMask: Long = -1L,
) {
	val layout = ctx.layout
	val rLayout = ctx.rLayout
	val coresets = ctx.coresets
	val mS = ctx.mS
	precomputeSvfSinCos(ctx, x, stageMode)
	val needHmdNeck = if (edgeFilterMask == -1L) {
		stageMode != STAGE_ARM || layout.hasHmdArmSvfEdge
	} else {
		var hmdNeeded = false
		for (e in layout.svfEdges.indices) {
			if (layout.svfEdges[e].first == SLOT_HMD && (edgeFilterMask and (1L shl e)) != 0L) {
				val isArmEdge = layout.svfEdgeIsArm[e]
				if (!((stageMode == STAGE_BODY && isArmEdge) || (stageMode == STAGE_ARM && !isArmEdge))) {
					hmdNeeded = true
					break
				}
			}
		}
		hmdNeeded
	}
	if (needHmdNeck) precomputeHmdNeckAccelSvf(ctx, x[0], x[1])

	var ptr = rLayout.r5Start
	var uPtr = layout.uEdgesStart
	var uHpLthX = 0.0
	var uHpRthX = 0.0
	for (e in layout.svfEdges.indices) {
		val (pK, cK) = layout.svfEdges[e]
		val isArmEdge = layout.svfEdgeIsArm[e]
		val skipEdge = (stageMode == STAGE_BODY && isArmEdge) || (stageMode == STAGE_ARM && !isArmEdge)
		val skipByFilter = edgeFilterMask != -1L && (edgeFilterMask and (1L shl e)) == 0L
		var upT0 = 0.0
		var upT1 = 0.0
		var upT2 = 0.0
		val ip = if (pK == SLOT_HMD) -1 else ctx.slotPos[pK]
		if (pK != SLOT_HMD) {
			val up0 = x[uPtr + 0]
			val up1 = x[uPtr + 1]
			val up2 = x[uPtr + 2]
			if (stageMode != STAGE_ARM) {
				if (pK == SLOT_HIP && cK == SLOT_L_TH) uHpLthX = up0
				if (pK == SLOT_HIP && cK == SLOT_R_TH) uHpRthX = up0
			}
			uPtr += 3
			if (!skipEdge && !skipByFilter) {
				IkMath.mat3MulVec(ctx.rRight, ip * 9, up0, up1, up2, ctx.v3Tmp, 0)
				upT0 = ctx.v3Tmp[0]
				upT1 = ctx.v3Tmp[1]
				upT2 = ctx.v3Tmp[2]
			}
		}
		val ic = ctx.slotPos[cK]
		val uc0 = x[uPtr + 0]
		val uc1 = x[uPtr + 1]
		val uc2 = x[uPtr + 2]
		uPtr += 3
		if (skipEdge) {
			outRes.fill(0.0, ptr, ptr + mS * 3)
			ptr += mS * 3
			continue
		}
		if (skipByFilter) {
			ptr += mS * 3
			continue
		}
		IkMath.mat3MulVec(ctx.rRight, ic * 9, uc0, uc1, uc2, ctx.v3Tmp, 0)
		val ucT0 = ctx.v3Tmp[0]
		val ucT1 = ctx.v3Tmp[1]
		val ucT2 = ctx.v3Tmp[2]
		val aC = coresets.aSvf[cK]
		val ktC = coresets.ktSvf[cK]
		if (aC == null || ktC == null) {
			outRes.fill(0.0, ptr, ptr + mS * 3)
			ptr += mS * 3
			continue
		}
		val cCos = ctx.rySvfCos[ic]
		val cSin = ctx.rySvfSin[ic]
		val edgeBoutOk = ctx.v5Bout?.svfEdgeOk?.get(e)
		if (pK == SLOT_HMD) {
			for (m in 0 until mS) {
				val ao = m * 3
				val ko = m * 9
				val cr0 = aC[ao + 0] + ktC[ko + 0] * ucT0 + ktC[ko + 1] * ucT1 + ktC[ko + 2] * ucT2
				val cr1 = aC[ao + 1] + ktC[ko + 3] * ucT0 + ktC[ko + 4] * ucT1 + ktC[ko + 5] * ucT2
				val cr2 = aC[ao + 2] + ktC[ko + 6] * ucT0 + ktC[ko + 7] * ucT1 + ktC[ko + 8] * ucT2
				val cc = cCos[m]
				val cs = cSin[m]
				val w = if (coresets.observed(m, pK, cK) && (edgeBoutOk == null || edgeBoutOk[m])) ctx.swS[m] else 0.0
				outRes[ptr++] = (ctx.aHmdNeckS[ao + 0] - (cc * cr0 + cs * cr2)) * w
				outRes[ptr++] = (ctx.aHmdNeckS[ao + 1] - cr1) * w
				outRes[ptr++] = (ctx.aHmdNeckS[ao + 2] - (-cs * cr0 + cc * cr2)) * w
			}
		} else {
			val aP = coresets.aSvf[pK]
			val ktP = coresets.ktSvf[pK]
			if (aP == null || ktP == null) {
				outRes.fill(0.0, ptr, ptr + mS * 3)
				ptr += mS * 3
				continue
			}
			val pCos = ctx.rySvfCos[ip]
			val pSin = ctx.rySvfSin[ip]
			for (m in 0 until mS) {
				val ao = m * 3
				val ko = m * 9
				val pr0 = aP[ao + 0] + ktP[ko + 0] * upT0 + ktP[ko + 1] * upT1 + ktP[ko + 2] * upT2
				val pr1 = aP[ao + 1] + ktP[ko + 3] * upT0 + ktP[ko + 4] * upT1 + ktP[ko + 5] * upT2
				val pr2 = aP[ao + 2] + ktP[ko + 6] * upT0 + ktP[ko + 7] * upT1 + ktP[ko + 8] * upT2
				val pc = pCos[m]
				val ps = pSin[m]
				val cr0 = aC[ao + 0] + ktC[ko + 0] * ucT0 + ktC[ko + 1] * ucT1 + ktC[ko + 2] * ucT2
				val cr1 = aC[ao + 1] + ktC[ko + 3] * ucT0 + ktC[ko + 4] * ucT1 + ktC[ko + 5] * ucT2
				val cr2 = aC[ao + 2] + ktC[ko + 6] * ucT0 + ktC[ko + 7] * ucT1 + ktC[ko + 8] * ucT2
				val cc = cCos[m]
				val cs = cSin[m]
				val w = if (coresets.observed(m, pK, cK) && (edgeBoutOk == null || edgeBoutOk[m])) ctx.swS[m] else 0.0
				outRes[ptr++] = ((pc * pr0 + ps * pr2) - (cc * cr0 + cs * cr2)) * w
				outRes[ptr++] = (pr1 - cr1) * w
				outRes[ptr++] = ((-ps * pr0 + pc * pr2) - (-cs * cr0 + cc * cr2)) * w
			}
		}
	}
	if (ctx.hasHipWidthR5) outRes[ptr++] = if (stageMode == STAGE_ARM) 0.0 else ((uHpRthX - uHpLthX) - x[5]) / 0.10
	if (dataWeights != null) {
		if (edgeFilterMask == -1L) {
			for (i in rLayout.r5Start until rLayout.r5Start + rLayout.r5Len) outRes[i] *= dataWeights[i]
		} else {
			var wp = rLayout.r5Start
			for (e in layout.svfEdges.indices) {
				if ((edgeFilterMask and (1L shl e)) != 0L) {
					val isArmEdge = layout.svfEdgeIsArm[e]
					if (!((stageMode == STAGE_BODY && isArmEdge) || (stageMode == STAGE_ARM && !isArmEdge))) {
						for (i in wp until wp + mS * 3) outRes[i] *= dataWeights[i]
					}
				}
				wp += mS * 3
			}
			if (ctx.hasHipWidthR5) {
				if (stageMode != STAGE_ARM) outRes[wp] *= dataWeights[wp]
			}
		}
	}
}

private fun evalTorsoTwistPair(
	rA: DoubleArray,
	rB: DoubleArray,
	sqrtLowerW: DoubleArray,
	mL: Int,
	twScale: Double,
	startPtr: Int,
	outRes: DoubleArray,
): Int {
	var ptr = startPtr
	for (m in 0 until mL) {
		val ro = m * 9
		val sinTw = rA[ro + 0] * rB[ro + 2] + rA[ro + 3] * rB[ro + 5] + rA[ro + 6] * rB[ro + 8]
		val cosTw = rA[ro + 0] * rB[ro + 0] + rA[ro + 3] * rB[ro + 3] + rA[ro + 6] * rB[ro + 6]
		val tw = if (sinTw * sinTw + cosTw * cosTw > 1e-12) atan2(sinTw, cosTw) else 0.0
		outRes[ptr++] = tw * (sqrtLowerW[m] * twScale)
	}
	return ptr
}

private fun UnifiedCalibrationSolver.evalSpineCoplanarity(
	ctx: MapSolveContext,
	x: DoubleArray,
	rtCh0: DoubleArray?,
	startPtr: Int,
	outRes: DoubleArray,
): Int {
	val nCopl = ctx.torsoCfg.nSpineCoplSlots
	if (nCopl <= 0) return startPtr
	val mL = ctx.mL
	// Gentle 4.0 deg zero-centered prior on the per-pair VarPro inter-plane offset beta
	// preserves planar 1-plane squat identifiability and clean-vs-quarantined stability.
	val invBetaPriorSig = 1.0 / (4.0 * Math.PI / 180.0)
	val slotRows = 2 * mL + 2
	val iCh = ctx.slotPos[SLOT_CHEST]
	if (iCh < 0 || rtCh0 == null) {
		val nExtra = nCopl * slotRows
		outRes.fill(0.0, startPtr, startPtr + nExtra)
		return startPtr + nExtra
	}
	val layout = ctx.layout
	val coresets = ctx.coresets
	val sqrtLowerW = ctx.lowerTbl.sqrtLowerW
	val phiCh = x[layout.phiStart + iCh]
	evalDriftForSlot(ctx, iCh, ctx.bL, mL, x, ctx.yxAnk)
	var ptr = startPtr
	for (si in 0 until 2) {
		val sl = if (si == 0) SLOT_HIP else SLOT_WAIST
		val iSl = ctx.slotPos[sl]
		val activeSlot = if (si == 0) (iSl >= 0 && coresets.rtLower[SLOT_HIP] != null) else (layout.hasWaist && iSl >= 0 && coresets.rtLower[SLOT_WAIST] != null)
		if (!activeSlot) continue
		val rtSl0 = coresets.rtLower[sl]
		if (rtSl0 == null) {
			outRes.fill(0.0, ptr, ptr + slotRows)
			ptr += slotRows
			continue
		}
		val phiSl = x[layout.phiStart + iSl]
		evalDriftForSlot(ctx, iSl, ctx.bL, mL, x, ctx.yzAnk)
		val coplSc = ctx.torsoCfg.invCoplSig * ctx.torsoCfg.coplNormInv[si]
		// Disable free offset when either tracker in the pair has R5 accel quarantined.
		val pairQuar = (ctx.quarantinedMask and ((1 shl SLOT_CHEST) or (1 shl sl))) != 0
		var cb = 1.0
		var sb = 0.0
		if (!pairQuar) {
			// Exact closed-form S^1 VarPro constant per-pair inter-plane offset
			// with exact zero-centered von Mises (small-angle Gaussian) prior.
			var cSum = 0.0
			var sSum = 0.0
			for (m in 0 until mL) {
				val ro = m * 9
				val cCh0 = rtCh0[ro + 4].coerceIn(-1.0, 1.0)
				val wCh = ((sqrt(max(0.0, 1.0 - cCh0 * cCh0)) - 0.34) / 0.14).coerceIn(0.0, 1.0)
				val cSl0 = rtSl0[ro + 4].coerceIn(-1.0, 1.0)
				val wSl = ((sqrt(max(0.0, 1.0 - cSl0 * cSl0)) - 0.18) / 0.16).coerceIn(0.0, 1.0)
				val uCh0x = rtCh0[ro + 1]
				val uCh0z = rtCh0[ro + 7]
				val sinCh = hypot(uCh0x, uCh0z)
				val uSl0x = rtSl0[ro + 1]
				val uSl0z = rtSl0[ro + 7]
				val sinSl = hypot(uSl0x, uSl0z)
				if (sinCh <= 1e-6 || sinSl <= 1e-6 || wCh <= 0.0 || wSl <= 0.0) continue
				val aCh = phiCh - ctx.yxAnk[m]
				val cCh = cos(aCh)
				val sCh = sin(aCh)
				val aSl = phiSl - ctx.yzAnk[m]
				val cSl = cos(aSl)
				val sSl = sin(aSl)
				val chx = (cCh * uCh0x + sCh * uCh0z) / sinCh
				val chz = (-sCh * uCh0x + cCh * uCh0z) / sinCh
				val slx = (cSl * uSl0x + sSl * uSl0z) / sinSl
				val slz = (-sSl * uSl0x + cSl * uSl0z) / sinSl
				val w = sqrtLowerW[m] * wCh * wSl
				val w2 = w * w * ctx.coplW2[si][m]
				cSum += w2 * (chx * slx + chz * slz)
				sSum += w2 * (chz * slx - chx * slz)
			}
			val priorK = if (coplSc > 1e-12) {
				val ratio = invBetaPriorSig / coplSc
				ratio * ratio
			} else {
				0.0
			}
			val cReg = cSum + priorK
			val rNorm = hypot(cReg, sSum)
			if (rNorm <= 1e-12) {
				outRes.fill(0.0, ptr, ptr + slotRows)
				ptr += slotRows
				continue
			}
			cb = cReg / rNorm
			sb = sSum / rNorm
		}
		for (m in 0 until mL) {
			val ro = m * 9
			val cCh0 = rtCh0[ro + 4].coerceIn(-1.0, 1.0)
			val wCh = ((sqrt(max(0.0, 1.0 - cCh0 * cCh0)) - 0.34) / 0.14).coerceIn(0.0, 1.0)
			val cSl0 = rtSl0[ro + 4].coerceIn(-1.0, 1.0)
			val wSl = ((sqrt(max(0.0, 1.0 - cSl0 * cSl0)) - 0.18) / 0.16).coerceIn(0.0, 1.0)
			val uCh0x = rtCh0[ro + 1]
			val uCh0z = rtCh0[ro + 7]
			val sinCh = hypot(uCh0x, uCh0z)
			val uSl0x = rtSl0[ro + 1]
			val uSl0z = rtSl0[ro + 7]
			val sinSl = hypot(uSl0x, uSl0z)
			if (sinCh <= 1e-6 || sinSl <= 1e-6 || wCh <= 0.0 || wSl <= 0.0) {
				outRes[ptr++] = 0.0
				outRes[ptr++] = 0.0
			} else {
				val aCh = phiCh - ctx.yxAnk[m]
				val cCh = cos(aCh)
				val sCh = sin(aCh)
				val aSl = phiSl - ctx.yzAnk[m]
				val cSl = cos(aSl)
				val sSl = sin(aSl)
				val chx = (cCh * uCh0x + sCh * uCh0z) / sinCh
				val chz = (-sCh * uCh0x + cCh * uCh0z) / sinCh
				val slx = (cSl * uSl0x + sSl * uSl0z) / sinSl
				val slz = (-sSl * uSl0x + cSl * uSl0z) / sinSl
				val sc = sqrtLowerW[m] * wCh * wSl * coplSc
				outRes[ptr++] = ((cb * slx - sb * slz) - chx) * sc
				outRes[ptr++] = ((sb * slx + cb * slz) - chz) * sc
			}
		}
		outRes[ptr++] = (cb - 1.0) * invBetaPriorSig
		outRes[ptr++] = sb * invBetaPriorSig
	}
	return ptr
}

internal fun UnifiedCalibrationSolver.evalTorsoPriorBlock(
	ctx: MapSolveContext,
	x: DoubleArray,
	refreshTorsoRwl: Boolean,
	startPtr: Int,
	outRes: DoubleArray,
): Int {
	val cfg = ctx.torsoCfg
	if (cfg.nTorsoTwistPairs == 0 && !cfg.hasChestSagRoll && cfg.nSpineCoplSlots == 0) return startPtr
	val coresets = ctx.coresets
	val mL = ctx.mL
	val sqrtLowerW = ctx.lowerTbl.sqrtLowerW
	if (refreshTorsoRwl && mL > 0) {
		val torsoSlots = intArrayOf(SLOT_CHEST, SLOT_WAIST, SLOT_HIP)
		for (sl in torsoSlots) {
			val i = ctx.slotPos[sl]
			if (i < 0) continue
			val dst = ctx.rWL[sl] ?: continue
			val rt = coresets.rtLower[sl] ?: continue
			fillSlotWorldRots(ctx, i, ctx.bL, rt, mL, x, ctx.dpsiLBuf, dst)
		}
	}
	var ptr = startPtr
	val rCh = ctx.rWL[SLOT_CHEST]
	val rHp = ctx.rWL[SLOT_HIP]
	val rWa = if (ctx.layout.hasWaist) ctx.rWL[SLOT_WAIST] else null
	if (cfg.nTorsoTwistPairs > 0) {
		if (rCh != null && rHp != null) {
			val twScale = (1.0 / 0.48) * cfg.twistNormInv
			if (cfg.nTorsoTwistPairs == 2 && rWa != null) {
				ptr = evalTorsoTwistPair(rCh, rWa, sqrtLowerW, mL, twScale, ptr, outRes)
				ptr = evalTorsoTwistPair(rWa, rHp, sqrtLowerW, mL, twScale, ptr, outRes)
			} else {
				ptr = evalTorsoTwistPair(rCh, rHp, sqrtLowerW, mL, twScale, ptr, outRes)
			}
		} else {
			val nZero = cfg.nTorsoTwistPairs * mL
			outRes.fill(0.0, ptr, ptr + nZero)
			ptr += nZero
		}
	}
	val rtCh0 = if (cfg.hasChestSagRoll || cfg.nSpineCoplSlots > 0) coresets.rtLower[SLOT_CHEST] else null
	if (cfg.hasChestSagRoll) {
		if (rCh != null && rtCh0 != null) {
			val sagScale = (1.0 / 0.065) * cfg.sagRollNormInv
			for (m in 0 until mL) {
				val ro = m * 9
				val c0 = rtCh0[ro + 4].coerceIn(-1.0, 1.0)
				val gate = ((sqrt(max(0.0, 1.0 - c0 * c0)) - 0.18) / 0.18).coerceIn(0.0, 1.0)
				outRes[ptr++] = rCh[ro + 3] * (sqrtLowerW[m] * gate * sagScale)
			}
		} else {
			outRes.fill(0.0, ptr, ptr + mL)
			ptr += mL
		}
	}
	return evalSpineCoplanarity(ctx, x, rtCh0, ptr, outRes)
}

internal fun UnifiedCalibrationSolver.evalBonePriorResiduals(
	ctx: MapSolveContext,
	b: DoubleArray,
	startPtr: Int,
	outRes: DoubleArray,
	stageMode: Int = STAGE_ALL,
): Int {
	val spec = ctx.bonePriorSpec
	var ptr = startPtr
	val hEst = max(0.80, b[1] + b[2] + b[4] + b[6] + b[7] + b[8])
	if (stageMode == STAGE_ARM) {
		outRes.fill(0.0, ptr, ptr + 11)
		ptr += 11
	} else {
		outRes[ptr++] = (hEst - spec.hTarget) / 0.45
		outRes[ptr++] = (b[0] - spec.lHeadRef) / spec.sigHead
		outRes[ptr++] = (b[1] / hEst - spec.neckRatio) / 0.015
		outRes[ptr++] = (b[2] / hEst - spec.spRatio) / 0.042
		outRes[ptr++] = (b[3] - spec.dSplTarget) / spec.sigDSpl
		outRes[ptr++] = (b[4] / hEst - spec.hipRatio) / 0.006
		outRes[ptr++] = (b[5] / hEst - spec.wHipRatio) / 0.0095
		outRes[ptr++] = (b[6] / hEst - spec.thRatio) / 0.028
		outRes[ptr++] = (b[7] / hEst - spec.tiRatio) / 0.028
		outRes[ptr++] = (b[8] / hEst - spec.ankRatio) / 0.008
		outRes[ptr++] = (b[7] / max(b[6], 0.15) - spec.tiThRatio) / 0.060
	}
	if (stageMode == STAGE_BODY) {
		outRes.fill(0.0, ptr, ptr + 4)
		return ptr + 4
	}
	outRes[ptr++] = if (ctx.calibratedWShM.isFinite()) (b[9] - ctx.calibratedWShM) / 0.002 else (b[9] / hEst - spec.wShRatio) / spec.sigWShRatio
	outRes[ptr++] = (b[10] / hEst - spec.dShRatio) / 0.032
	outRes[ptr++] = (b[11] / hEst - spec.uaRatio) / 0.024
	outRes[ptr++] = (b[12] / hEst - spec.laRatio) / 0.024
	return ptr
}

private fun UnifiedCalibrationSolver.evalR8DriftPrior(
	ctx: MapSolveContext,
	x: DoubleArray,
	stageMode: Int,
	startPtr: Int,
	outRes: DoubleArray,
): Int {
	val layout = ctx.layout
	if (!layout.enableDrift || ctx.nFreeK <= 0) return startPtr
	val st = ctx.slotTbl
	val nSeg = layout.nKnots - 1
	val knotT = layout.knotT
	var ptr = startPtr
	for (dsi in 0 until layout.nDriftSlots) {
		val base = layout.driftStart + dsi * ctx.nFreeK
		val isArmDrift = layout.isArmParam[base]
		if ((stageMode == STAGE_BODY && isArmDrift) || (stageMode == STAGE_ARM && !isArmDrift)) {
			outRes.fill(0.0, ptr, ptr + nSeg)
			ptr += nSeg
			continue
		}
		ctx.fullDriftC.fill(0.0)
		for (c in 0 until ctx.nFreeK) ctx.fullDriftC[ctx.freeCols[c]] = x[base + c]
		var j = 0
		while (j < nSeg) {
			if (st.driftIsBreak[j]) {
				outRes[ptr++] = (ctx.fullDriftC[j + 1] - ctx.fullDriftC[j]) * st.driftInvSigJump
				j++
			} else {
				val segStart = j
				while (j < nSeg && !st.driftIsBreak[j]) j++
				val segEnd = j
				val zRate = ((ctx.fullDriftC[segEnd] - ctx.fullDriftC[segStart]) / max(knotT[segEnd] - knotT[segStart], 1.0)) * st.driftInvSigBias
				outRes[ptr++] = if (isArmDrift) pseudoHuberResidual(zRate, DEFAULT_R8_PSEUDO_HUBER_D) else studentT1Residual(zRate, 1.0)
				for (kSeg in segStart until segEnd - 1) {
					val rCur = (ctx.fullDriftC[kSeg + 1] - ctx.fullDriftC[kSeg]) / st.driftKnotDt[kSeg]
					val rNext = (ctx.fullDriftC[kSeg + 2] - ctx.fullDriftC[kSeg + 1]) / st.driftKnotDt[kSeg + 1]
					outRes[ptr++] = (rNext - rCur) * st.driftInvQBi / sqrt(max(0.5 * (st.driftKnotDt[kSeg] + st.driftKnotDt[kSeg + 1]), 1.0))
				}
			}
		}
	}
	return ptr
}

internal fun UnifiedCalibrationSolver.evalPriorResiduals(
	ctx: MapSolveContext,
	x: DoubleArray,
	refreshTorsoRwl: Boolean,
	outRes: DoubleArray,
	stageMode: Int = STAGE_ALL,
	includeTorsoPrior: Boolean = true,
) {
	val layout = ctx.layout
	val st = ctx.slotTbl
	var ptr = evalBonePriorResiduals(ctx, x, ctx.nData, outRes, stageMode)
	if (stageMode == STAGE_ARM) {
		outRes[ptr++] = 0.0
		outRes[ptr++] = 0.0
		outRes[ptr++] = 0.0
	} else {
		outRes[ptr++] = (x[layout.idxFloor] - ctx.yRefKin) / 3.0
		outRes[ptr++] = IkMath.wrapRad(x[layout.idxPsi0] - ctx.s1Init.psiBody0) / 1.50
		outRes[ptr++] = (x[layout.idxW6t] - 0.68) / 0.045
	}

	// Stance yaw & tilt priors (Bug #6: no phi - phiInit prior -> exact SO(2) left-yaw equivariance)
	for (i in 0 until ctx.k) {
		val sl = ctx.activeSlots[i]
		val active = stageMode == STAGE_ALL || (stageMode == STAGE_ARM) == (sl == SLOT_L_UA || sl == SLOT_R_UA)
		outRes[ptr++] = if (active) IkMath.wrapRad(x[layout.dyStart + i]) / st.sigDyArr[i] else 0.0
	}
	for (i in 0 until ctx.k) {
		val sl = ctx.activeSlots[i]
		val active = stageMode == STAGE_ALL || (stageMode == STAGE_ARM) == (sl == SLOT_L_UA || sl == SLOT_R_UA)
		if (active) {
			outRes[ptr++] = x[layout.dxzStart + 2 * i] / st.sigDxArr[i]
			outRes[ptr++] = x[layout.dxzStart + 2 * i + 1] / st.sigDzArr[i]
		} else {
			outRes[ptr++] = 0.0
			outRes[ptr++] = 0.0
		}
	}

	// Strap offset priors (all-edge uNomPriors / anatCold, never zero)
	val invUx = 1.0 / 0.07
	val invUy = 1.0 / 0.20
	val invUz = 1.0 / 0.09
	val uEdgePrior = ctx.uEdgePrior
	var uIdx = layout.uEdgesStart
	var uOff = 0
	for (e in layout.svfEdges.indices) {
		val nVecs = if (layout.svfEdges[e].first == SLOT_HMD) 1 else 2
		val active = stageMode == STAGE_ALL || (stageMode == STAGE_ARM) == layout.svfEdgeIsArm[e]
		for (v in 0 until nVecs) {
			if (active) {
				outRes[ptr++] = (x[uIdx++] - uEdgePrior[uOff++]) * invUx
				outRes[ptr++] = (x[uIdx++] - uEdgePrior[uOff++]) * invUy
				outRes[ptr++] = (x[uIdx++] - uEdgePrior[uOff++]) * invUz
			} else {
				uIdx += 3
				uOff += 3
				outRes[ptr++] = 0.0
				outRes[ptr++] = 0.0
				outRes[ptr++] = 0.0
			}
		}
	}

	ptr = evalR8DriftPrior(ctx, x, stageMode, ptr, outRes)
	if (layout.idxArmKsta >= 0) {
		outRes[ptr++] = if (stageMode != STAGE_BODY) (x[layout.idxArmKsta] - ARM_KSTA_PRIOR_MU) / ARM_KSTA_PRIOR_SIG else 0.0
	}
	if (stageMode == STAGE_ARM) {
		outRes.fill(0.0, ptr, ctx.nTot)
		return
	}
	if (ctx.enableDyCoherence) {
		for (pair in st.torsoDyCohPairs) outRes[ptr++] = IkMath.wrapRad(x[layout.dyStart + pair[0]] - x[layout.dyStart + pair[1]]) / 0.12
		if (st.legDyCohSlots.isNotEmpty() || st.legBilateralDyCohPairs.isNotEmpty()) {
			val iHpCoh = ctx.slotPos[SLOT_HIP]
			val dyHp = if (iHpCoh >= 0) x[layout.dyStart + iHpCoh] else 0.0
			for (iLeg in st.legDyCohSlots) outRes[ptr++] = IkMath.wrapRad(x[layout.dyStart + iLeg] - dyHp) / 0.15
			// Orthogonal common-mode decomposition: 0.5*(dy_L + dy_R) - dy_HIP at sigma = 0.15 / sqrt(2)
			// matches the exact hip-vs-legs common-mode precision of two 0.15 rad springs while staying
			// invariant to symmetric bilateral toe-out (dy_L = -dy_R) and antisymmetric L/R drift.
			val invSigBilat = 9.428090415820634 // sqrt(2.0) / 0.15
			for (pair in st.legBilateralDyCohPairs) {
				val dL = IkMath.wrapRad(x[layout.dyStart + pair[0]] - dyHp)
				val dR = IkMath.wrapRad(x[layout.dyStart + pair[1]] - dyHp)
				outRes[ptr++] = 0.5 * (dL + dR) * invSigBilat
			}
		}
	} else {
		val nCoh = st.torsoDyCohPairs.size + st.legDyCohSlots.size + st.legBilateralDyCohPairs.size
		if (nCoh > 0) {
			outRes.fill(0.0, ptr, ptr + nCoh)
			ptr += nCoh
		}
	}
	if (includeTorsoPrior) evalTorsoPriorBlock(ctx, x, refreshTorsoRwl, ptr, outRes)
}

internal fun UnifiedCalibrationSolver.evalResiduals(
	ctx: MapSolveContext,
	x: DoubleArray,
	dataWeights: DoubleArray?,
	chainMask: Int,
	outRes: DoubleArray,
	stageMode: Int = STAGE_ALL,
	r5EdgeMask: Long = -1L,
) {
	val rLayout = ctx.rLayout
	val effMask = when (stageMode) {
		STAGE_BODY -> {
			if ((chainMask and BIT_R4) != 0 && rLayout.r4Len > 0) outRes.fill(0.0, rLayout.r4Start, rLayout.r4Start + rLayout.r4Len)
			chainMask and BIT_R4.inv()
		}

		STAGE_ARM -> {
			if ((chainMask and BIT_R1) != 0 && rLayout.r1Len > 0) outRes.fill(0.0, rLayout.r1Start, rLayout.r1Start + rLayout.r1Len)
			if ((chainMask and BIT_R236) != 0 && rLayout.r236Len > 0) outRes.fill(0.0, rLayout.r236Start, rLayout.r236Start + rLayout.r236Len)
			chainMask and (BIT_R4 or BIT_R5 or BIT_PRIOR)
		}

		else -> chainMask
	}
	val cfg = ctx.torsoCfg
	val needTorsoPrior = stageMode != STAGE_ARM && (effMask and BIT_TORSO_PRIOR) != 0
	val needRRightForTorsoPrior = needTorsoPrior &&
		(cfg.nTorsoTwistPairs > 0 || cfg.hasChestSagRoll || cfg.nSpineCoplSlots > 0) &&
		((effMask and BIT_R236) == 0 || rLayout.r236Len == 0)
	if ((effMask and (BIT_R236 or BIT_R4 or BIT_R5)) != 0 || needRRightForTorsoPrior) computeSlotRRight(ctx, x)
	if ((effMask and BIT_R1) != 0 && rLayout.r1Len > 0) evalHeadResiduals(ctx, x[0], x[1], dataWeights, outRes)
	if ((effMask and BIT_R236) != 0 && rLayout.r236Len > 0) evalTorsoLegKinematicsResiduals(ctx, x, dataWeights, outRes)
	if ((effMask and BIT_R4) != 0 && rLayout.r4Len > 0) evalArmResiduals(ctx, x, dataWeights, outRes)
	if ((effMask and BIT_R5) != 0 && rLayout.r5Len > 0) evalSvfResiduals(ctx, x, dataWeights, outRes, stageMode, r5EdgeMask)
	if ((effMask and (BIT_PRIOR or BIT_TORSO_PRIOR)) != 0) evalPriorResiduals(ctx, x, needRRightForTorsoPrior, outRes, stageMode, includeTorsoPrior = needTorsoPrior)
}

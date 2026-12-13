package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SolveConfig
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.StandAnchorResult
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.TridiagVarPro
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

// -----------------------------------------------------------------------
// Stage 3 & 4: Unified Lie-Group MAP Bundle Adjustment + Sandwich Laplace
// -----------------------------------------------------------------------

internal fun UnifiedCalibrationSolver.buildSplineBasis(tEval: DoubleArray, knotT: DoubleArray, fixedKnotIdx: Int): DoubleArray {
	val m = tEval.size
	val nK = knotT.size
	val nFree = max(0, nK - 1)
	if (nFree == 0 || m == 0) return DoubleArray(0)
	val out = DoubleArray(m * nFree)
	val freeCols = IntArray(nFree)
	var fp = 0
	for (j in 0 until nK) if (j != fixedKnotIdx) freeCols[fp++] = j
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
	val solveBones: Boolean,
	val driftSlotIndex: IntArray, // length K: index 0..nDriftSlots-1 or -1 if optical (!isImu)
	val nDriftSlots: Int,
	val hasAnyArm: Boolean = false,
) {
	val k: Int = activeSlots.size
	val bonesStart: Int = 0
	val bonesEnd: Int = if (solveBones) 13 else 0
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

	// Exact chain dependency bitmask per parameter for bit-exact block-sparse Jacobian evaluation
	val paramMask: IntArray = IntArray(nParams)
	val svfEdgeIsArm: BooleanArray = BooleanArray(svfEdges.size)
	val armSvfSlotMask: Int
	val hasHmdArmSvfEdge: Boolean
	val isArmParam: BooleanArray = BooleanArray(nParams)
	val bodyIdx: IntArray
	val armIdx: IntArray
	val pB: Int
	val pA: Int
	val paramToSubIdx: IntArray = IntArray(nParams)

	init {
		if (solveBones) {
			paramMask[0] = UnifiedCalibrationSolver.BIT_ALL // L_head
			paramMask[1] = UnifiedCalibrationSolver.BIT_ALL // L_neck
			paramMask[2] = UnifiedCalibrationSolver.BIT_R236 or UnifiedCalibrationSolver.BIT_PRIOR // L_sp
			paramMask[3] = UnifiedCalibrationSolver.BIT_R236 or UnifiedCalibrationSolver.BIT_PRIOR // d_spl
			paramMask[4] = UnifiedCalibrationSolver.BIT_R236 or UnifiedCalibrationSolver.BIT_PRIOR // L_hip
			paramMask[5] = UnifiedCalibrationSolver.BIT_R236 or UnifiedCalibrationSolver.BIT_R5 or UnifiedCalibrationSolver.BIT_PRIOR // w_hip (enters R5 hip-width!)
			paramMask[6] = UnifiedCalibrationSolver.BIT_R236 or UnifiedCalibrationSolver.BIT_PRIOR // L_th
			paramMask[7] = UnifiedCalibrationSolver.BIT_R236 or UnifiedCalibrationSolver.BIT_PRIOR // L_ti
			paramMask[8] = UnifiedCalibrationSolver.BIT_R236 or UnifiedCalibrationSolver.BIT_PRIOR // h_ank
			paramMask[9] = UnifiedCalibrationSolver.BIT_R4 or UnifiedCalibrationSolver.BIT_PRIOR // w_sh
			paramMask[10] = UnifiedCalibrationSolver.BIT_R4 or UnifiedCalibrationSolver.BIT_PRIOR // d_sh
			paramMask[11] = UnifiedCalibrationSolver.BIT_R4 or UnifiedCalibrationSolver.BIT_PRIOR // L_ua
			paramMask[12] = UnifiedCalibrationSolver.BIT_R4 or UnifiedCalibrationSolver.BIT_PRIOR // L_la
		}
		paramMask[idxFloor] = UnifiedCalibrationSolver.BIT_R236 or UnifiedCalibrationSolver.BIT_PRIOR
		paramMask[idxPsi0] = UnifiedCalibrationSolver.BIT_R236 or UnifiedCalibrationSolver.BIT_R4 or UnifiedCalibrationSolver.BIT_R5 or UnifiedCalibrationSolver.BIT_PRIOR
		paramMask[idxW6t] = (if (!hasWaist) (UnifiedCalibrationSolver.BIT_R236 or UnifiedCalibrationSolver.BIT_R4) else 0) or UnifiedCalibrationSolver.BIT_PRIOR
		for (i in 0 until k) {
			val slot = activeSlots[i]
			val sm = when (slot) {
				UnifiedCalibrationSolver.SLOT_CHEST,
				UnifiedCalibrationSolver.SLOT_HIP,
				UnifiedCalibrationSolver.SLOT_WAIST,
				-> UnifiedCalibrationSolver.BIT_R236 or UnifiedCalibrationSolver.BIT_R4 or UnifiedCalibrationSolver.BIT_R5 or UnifiedCalibrationSolver.BIT_PRIOR

				UnifiedCalibrationSolver.SLOT_L_UA, UnifiedCalibrationSolver.SLOT_R_UA -> UnifiedCalibrationSolver.BIT_R4 or UnifiedCalibrationSolver.BIT_R5 or UnifiedCalibrationSolver.BIT_PRIOR

				else -> UnifiedCalibrationSolver.BIT_R236 or UnifiedCalibrationSolver.BIT_R5 or UnifiedCalibrationSolver.BIT_PRIOR
			}
			paramMask[phiStart + i] = sm
			paramMask[dyStart + i] = sm
			paramMask[dxzStart + 2 * i] = sm
			paramMask[dxzStart + 2 * i + 1] = sm
			val dsi = driftSlotIndex[i]
			if (dsi >= 0 && nFreeKnots > 0) {
				for (c in 0 until nFreeKnots) {
					paramMask[driftStart + dsi * nFreeKnots + c] = sm
				}
			}
		}
		for (j in uEdgesStart until driftStart) {
			paramMask[j] = UnifiedCalibrationSolver.BIT_R5 or UnifiedCalibrationSolver.BIT_PRIOR
		}
		if (idxArmKsta >= 0) {
			paramMask[idxArmKsta] = UnifiedCalibrationSolver.BIT_R4 or UnifiedCalibrationSolver.BIT_PRIOR
			isArmParam[idxArmKsta] = true
		}

		var armMaskTmp = 0
		var hmdArmTmp = false
		for (e in svfEdges.indices) {
			val (pK, cK) = svfEdges[e]
			val isArm = cK == UnifiedCalibrationSolver.SLOT_L_UA || cK == UnifiedCalibrationSolver.SLOT_R_UA
			svfEdgeIsArm[e] = isArm
			if (isArm) {
				if (pK == UnifiedCalibrationSolver.SLOT_HMD) {
					hmdArmTmp = true
				} else if (pK >= 0) {
					armMaskTmp = armMaskTmp or (1 shl pK)
				}
				if (cK >= 0) armMaskTmp = armMaskTmp or (1 shl cK)
			}
		}
		armSvfSlotMask = armMaskTmp
		hasHmdArmSvfEdge = hmdArmTmp

		if (solveBones) {
			isArmParam[9] = true // w_sh
			isArmParam[10] = true // d_sh
			isArmParam[11] = true // L_ua
			isArmParam[12] = true // L_la
		}
		for (i in 0 until k) {
			val slot = activeSlots[i]
			if (slot == UnifiedCalibrationSolver.SLOT_L_UA || slot == UnifiedCalibrationSolver.SLOT_R_UA) {
				isArmParam[phiStart + i] = true
				isArmParam[dyStart + i] = true
				isArmParam[dxzStart + 2 * i] = true
				isArmParam[dxzStart + 2 * i + 1] = true
				val dsi = driftSlotIndex[i]
				if (dsi >= 0 && nFreeKnots > 0) {
					for (c in 0 until nFreeKnots) {
						isArmParam[driftStart + dsi * nFreeKnots + c] = true
					}
				}
			}
		}
		var uArmPtr = uEdgesStart
		for (e in svfEdges.indices) {
			val nU = if (svfEdges[e].first == UnifiedCalibrationSolver.SLOT_HMD) 3 else 6
			if (svfEdgeIsArm[e]) {
				for (c in 0 until nU) isArmParam[uArmPtr + c] = true
			}
			uArmPtr += nU
		}
		var cntB = 0
		var cntA = 0
		for (j in 0 until nParams) {
			if (isArmParam[j]) cntA++ else cntB++
		}
		pB = cntB
		pA = cntA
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
	val clusterFamilyId: IntArray, // length nClusters
	val clusterIsArm: BooleanArray, // length nClusters
	val clusterLocalId: IntArray, // length nClusters
	val bodyClusterFamilyId: IntArray, // length nClustB
	val armClusterFamilyId: IntArray, // length nClustA
	val nClustB: Int,
	val nClustA: Int,
	val nFamilies: Int,
) {
	val nTotal: Int = nData + nPrior
}

internal class MapSolveOutput(
	val bones13: DoubleArray,
	val bonesSigma13: DoubleArray,
	val bonesGamma13: DoubleArray,
	val eyeHeightM: Double,
	val eyeHeightSigmaM: Double,
	val eyeHeightGamma: Double,
	val yFloorM: Double,
	val rawFloorOffsetM: Double,
	val yFloorSigmaM: Double,
	val yFloorRawSigmaM: Double,
	val zFloor: Double,
	val floorBranch: String,
	val w6t: Double,
	val psiBody0: Double,
	val phiWorld: DoubleArray, // MAX_BODY_SLOTS
	val stanceDy: DoubleArray, // MAX_BODY_SLOTS
	val slouchXZ: DoubleArray, // MAX_BODY_SLOTS * 2
	val endDrift: DoubleArray, // MAX_BODY_SLOTS
	val mountSigmaDeg: DoubleArray, // MAX_BODY_SLOTS
	val mountGamma: DoubleArray, // MAX_BODY_SLOTS
	val strapWarmStart: Map<String, DoubleArray>?,
	val strapGamma: DoubleArray,
	val footSlideOldCm: Double,
	val footSlideNewCm: Double,
	val armRmsCm: Double,
	val armBentElbowOk: Boolean,
	val chi2PerDof: Double,
	val lmIterations: Int,
)

internal class IrlsResult(
	val x: DoubleArray,
	val costMap: Double,
	val wIrls: DoubleArray,
)

internal class Stage3Result(
	val xOpt: DoubleArray,
	val wIrlsOpt: DoubleArray,
	val floorBranch: String,
	val rawFloorOffsetM: Double,
	val footSlideOldCm: Double,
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
	val hDataAA: DoubleArray,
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
)

internal class FloorTieInState(
	val alphaFl: Double,
	val uDisp: DoubleArray,
	val vDisp: Double,
	val active: Boolean,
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
	val bonesFixedVec: DoubleArray?,
	val fixedBonesRef: DoubleArray?,
	val fixedHeightRef: Double,
	val useCalibratedFixedRatios: Boolean,
	val sigmaR2T: DoubleArray,
	val sigmaR3T: DoubleArray,
	val headEpGroups: ArrayList<IntArray>,
	val bH: DoubleArray,
	val bL: DoubleArray,
	val sqrtLowerW: DoubleArray,
	val sqrtWSpL: DoubleArray,
	val sqrtWSpR: DoubleArray,
	val r3WeightCommon: DoubleArray,
	val r3FracL: DoubleArray,
	val bS: DoubleArray,
	val swS: DoubleArray,
	val hasLegL: Boolean,
	val hasLegR: Boolean,
	val hasFootL: Boolean,
	val hasFootR: Boolean,
	val nTorsoTwistPairs: Int,
	val hasChestSagRoll: Boolean,
	val nSpineCoplSlots: Int,
	val invCoplSig: Double,
	val twistNormInv: Double,
	val sagRollNormInv: Double,
	val coplNormInv: DoubleArray,
	val torsoDyCohPairs: Array<IntArray>,
	val legDyCohSlots: IntArray,
	val activeArms: List<ArmCoresetData>,
	val hasHipWidthR5: Boolean,
	val isLiveStandLock: Boolean,
	val yFloorHint: Double,
	val yRefKin: Double,
	val calibratedWShM: Double,
	val firstSpliceBreakMap: Double,
	val sigDyArr: DoubleArray,
	val sigDxArr: DoubleArray,
	val sigDzArr: DoubleArray,
	val freeCols: IntArray,
	val driftKnotDt: DoubleArray,
	val driftIsBreak: BooleanArray,
	val driftInvSigBias: Double,
	val driftInvQBi: Double,
	val driftInvSigJump: Double,
	val r8UsePseudoHuber: Boolean,
	val r8ArmUsePseudoHuber: Boolean,
	val r8PseudoHuberD: Double,
	val epR2L: IntArray,
	val nEpR2L: Int,
	val epR2R: IntArray,
	val nEpR2R: Int,
	val uEdgePrior: DoubleArray,
	val lb: DoubleArray,
	val ub: DoubleArray,
) {
	val k: Int = layout.k
	val slotPos: IntArray = layout.slotPos
	val solveBones: Boolean = layout.solveBones
	val pDim: Int = layout.nParams
	val nFreeK: Int = layout.nFreeKnots
	val nData: Int = rLayout.nData
	val nTot: Int = rLayout.nTotal
	val mH: Int = coresets.mHead
	val mL: Int = coresets.mLower
	val mS: Int = coresets.mSvf

	// Inferred-type chain helpers (zero guessed element types, initialized once per solve)
	val r2Fac = Array(2) { sideI ->
		val spSide = if (sideI == 0) coresets.lowerSpL else coresets.lowerSpR
		val qSide = if (sideI == 0) coresets.footQL else coresets.footQR
		val lam = DoubleArray(mL) { m -> (coresets.lowerW[m] * spSide[m]) / (sigmaR2T[m] * sigmaR2T[m]) }
		val kap = DoubleArray(max(0, mL - 1)) { m -> 1.0 / max(qSide[m], 1e-8) }
		TridiagVarPro.factor(lam, kap)
	}
	val bArms: Array<DoubleArray> = Array(activeArms.size) { DoubleArray(0) }
	val sqrtWArms: Array<DoubleArray> = Array(activeArms.size) { idx ->
		val ad = activeArms[idx]
		DoubleArray(ad.m) { m ->
			val cosCh = ad.rtCh[m * 9 + 4].coerceIn(-1.0, 1.0)
			val chTiltDeg = acos(cosCh) * IkDefaults.RAD_TO_DEG
			val uSq = ((chTiltDeg - 30.0) / 30.0).coerceIn(0.0, 1.0)
			val wSq = 1.0 - 0.80 * (uSq * uSq * (3.0 - 2.0 * uSq))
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
	val faDArmBuf: DoubleArray = DoubleArray(maxArmM)
	val fullDriftC: DoubleArray = DoubleArray(layout.nKnots)

	// Reusable LM & Stage-4 Laplace buffers (zero alloc inside LM loops)
	val r0: DoubleArray = DoubleArray(nTot)
	val rPert: DoubleArray = DoubleArray(nTot)
	val rTrial: DoubleArray = DoubleArray(nTot)
	val wLoss: DoubleArray = DoubleArray(nTot)
	val jColMajor: DoubleArray = DoubleArray(pDim * nTot)
	val hMat: DoubleArray = DoubleArray(pDim * pDim)
	val hDataDisp: DoubleArray = DoubleArray(pDim * pDim)
	val aMat: DoubleArray = DoubleArray(pDim * pDim)
	val lMat: DoubleArray = DoubleArray(pDim * pDim)
	val gVec: DoubleArray = DoubleArray(pDim)
	val rhsVec: DoubleArray = DoubleArray(pDim)
	val dxVec: DoubleArray = DoubleArray(pDim)
	val dScale: DoubleArray = DoubleArray(pDim)
	val xTrial: DoubleArray = DoubleArray(pDim)
	val sStep: DoubleArray = DoubleArray(pDim)
	val fixedParam: BooleanArray = BooleanArray(pDim)
	val hWork: DoubleArray = DoubleArray(pDim * pDim)
	val lPost: DoubleArray = DoubleArray(pDim * pDim)
	val lPostCond: DoubleArray = DoubleArray(pDim * pDim)
	val lPrior: DoubleArray = DoubleArray(pDim * pDim)
	val lPriorCond: DoubleArray = DoubleArray(pDim * pDim)
	val dummyRhs: DoubleArray = DoubleArray(pDim)
	val dummyX: DoubleArray = DoubleArray(pDim)
	val zPost: DoubleArray = DoubleArray(pDim)
	val zPrior: DoubleArray = DoubleArray(pDim)

	val blockStarts: IntArray = intArrayOf(
		rLayout.r1Start,
		rLayout.r236Start,
		rLayout.r4Start,
		rLayout.r5Start,
		rLayout.nData,
	)
	val blockLens: IntArray = intArrayOf(
		rLayout.r1Len,
		rLayout.r236Len,
		rLayout.r4Len,
		rLayout.r5Len,
		rLayout.nPrior,
	)
	val blockBits: IntArray = intArrayOf(UnifiedCalibrationSolver.BIT_R1, UnifiedCalibrationSolver.BIT_R236, UnifiedCalibrationSolver.BIT_R4, UnifiedCalibrationSolver.BIT_R5, UnifiedCalibrationSolver.BIT_PRIOR)

	var totalLmIters: Int = 0
}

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
	// Always keep bone lengths free as weakly-anchored nuisance variables during MAP solve and Laplace
	// covariance so Auto-Mount shares identical unified physics with Proportions (zero R2 ruler buckling);
	// fixedBoneLengths = true discards solved nuisance bones at the output boundary for 0.000000 cm invariance.
	val solveBones = true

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
	// In fixedBoneLengths mode, decouple drift across detected non-physical teleport/splice breaks so
	// multi-minute gaps spliced into 1 tick do not drag t_0 mountings.
	val baseKnots = if (config.enableDriftSplines) (durSec / 18.0).roundToInt().plus(1).coerceIn(2, 7) else 1
	val knotList = ArrayList<Double>(9)
	if (baseKnots <= 1) {
		knotList.add(tStartSec)
	} else {
		for (j in 0 until baseKnots) {
			knotList.add(tStartSec + (tEndSec - tStartSec) * j.toDouble() / (baseKnots - 1).toDouble())
		}
	}
	if (config.fixedBoneLengths && config.enableDriftSplines && spliceBreakTimes.isNotEmpty() && durSec > 1.0) {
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

	val hasAnyArm = !config.fixedBoneLengths &&
		slotPos[SLOT_CHEST] >= 0 &&
		coresets.arms.any { slotPos[it.slot] >= 0 && it.m > 0 }

	return StateLayout(
		activeSlots = activeSlots,
		slotPos = slotPos,
		svfEdges = svfEdges,
		hasWaist = hasWaist,
		nKnots = nKnots,
		knotT = knotT,
		fixedKnotIdx = fixedK,
		enableDrift = config.enableDriftSplines && nDriftSlots > 0,
		solveBones = solveBones,
		driftSlotIndex = driftSlotIndex,
		nDriftSlots = nDriftSlots,
		hasAnyArm = hasAnyArm,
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
	nEpR2: Int,
	cOffR6: Int,
	mL: Int,
	nbL: Int,
	hasFoot: Boolean,
): Int {
	var rPtr = startPtr
	for (i in 0 until mL) {
		val cid = if (nEpR2 >= 2) cOffR2 + epR2[i] else cOffR2 + (i * nbL) / mL
		clusterIds[rPtr++] = cid
		clusterIds[rPtr++] = cid
	}
	for (i in 0 until max(0, mL - 1)) {
		val cid = if (nEpR2 >= 2) cOffR2 + epR2[i] else cOffR2 + (i * nbL) / mL
		clusterIds[rPtr++] = cid
		clusterIds[rPtr++] = cid
	}
	for (i in 0 until mL) clusterIds[rPtr++] = cOffR6 + (i * nbL) / mL // R6y
	for (i in 0 until mL) clusterIds[rPtr++] = cOffR6 + (i * nbL) / mL // R6z
	for (i in 0 until mL) clusterIds[rPtr++] = cOffR6 + (i * nbL) / mL // R6tw
	if (hasFoot) {
		for (i in 0 until mL) clusterIds[rPtr++] = cOffR6 + (i * nbL) / mL
		for (i in 0 until mL) clusterIds[rPtr++] = cOffR6 + (i * nbL) / mL
		for (i in 0 until mL) clusterIds[rPtr++] = cOffR6 + (i * nbL) / mL
	}
	return rPtr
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
	nTorsoTwistPairs: Int,
	hasChestSagRoll: Boolean,
	nSpineCoplSlots: Int,
	nTorsoDyCoh: Int,
	nLegDyCoh: Int,
	hasHipWidthR5: Boolean,
): ResidualLayout {
	val mH = coresets.mHead
	val mL = coresets.mLower
	val mS = coresets.mSvf
	val k = layout.k
	val nFreeK = layout.nFreeKnots
	val activeArmCounts = ArrayList<Int>(activeArms.size)
	for (ad in activeArms) activeArmCounts.add(ad.m)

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
	for (ma in activeArmCounts) r4Len += ma * 3
	val r5Len = layout.svfEdges.size * mS * 3 + (if (hasHipWidthR5) 1 else 0)
	val nData = r1Len + r236Len + r4Len + r5Len
	val nTorsoPrior = (nTorsoTwistPairs * mL) +
		(if (hasChestSagRoll) mL else 0) +
		(nSpineCoplSlots * 2 * mL)
	val nPrior = (if (layout.solveBones) 15 else 0) +
		1 +
		1 +
		1 +
		k +
		(2 * k) +
		k +
		(3 * layout.nUVecs) +
		(if (layout.enableDrift && nFreeK > 0) layout.nDriftSlots * nFreeK else 0) +
		(if (layout.idxArmKsta >= 0) 1 else 0) +
		nTorsoDyCoh +
		nLegDyCoh +
		nTorsoPrior

	// Build separated cluster families: R1, R2_L (stance-episode), R2_R (stance-episode), R6+Foot+R3, R4_a, R5_body, R5_arm, hipW
	val clusterIds = IntArray(nData)
	val maxCl = 4 + 2 * max(mL, 8) + 8 + activeArmCounts.size * 4 + 13
	val famBuf = IntArray(maxCl)
	val armBuf = BooleanArray(maxCl)
	var cOff = 0
	var famOff = 0
	var rPtr = 0
	if (r1Len > 0) {
		val nbH = min(4, mH).coerceAtLeast(1)
		val famR1 = famOff++
		for (i in 0 until mH) {
			val cid = cOff + (i * nbH) / mH
			clusterIds[rPtr++] = cid
			clusterIds[rPtr++] = cid
			clusterIds[rPtr++] = cid
		}
		for (c in 0 until nbH) {
			famBuf[cOff + c] = famR1
			armBuf[cOff + c] = false
		}
		cOff += nbH
	}
	if (r236Len > 0) {
		val nbL = min(8, mL).coerceAtLeast(1)
		var cOffR2L = 0
		if (hasLegL) {
			cOffR2L = cOff
			val nClR2L = if (nEpR2L >= 2) nEpR2L else nbL
			val famR2L = famOff++
			for (c in 0 until nClR2L) {
				famBuf[cOff + c] = famR2L
				armBuf[cOff + c] = false
			}
			cOff += nClR2L
		}
		var cOffR2R = 0
		if (hasLegR) {
			cOffR2R = cOff
			val nClR2R = if (nEpR2R >= 2) nEpR2R else nbL
			val famR2R = famOff++
			for (c in 0 until nClR2R) {
				famBuf[cOff + c] = famR2R
				armBuf[cOff + c] = false
			}
			cOff += nClR2R
		}
		val cOffR63 = cOff
		val famR63 = famOff++
		for (c in 0 until nbL) {
			famBuf[cOff + c] = famR63
			armBuf[cOff + c] = false
		}
		cOff += nbL
		if (hasLegL) rPtr = fillLegClusterIds(clusterIds, rPtr, cOffR2L, epR2L, nEpR2L, cOffR63, mL, nbL, hasFootL)
		if (hasLegR) rPtr = fillLegClusterIds(clusterIds, rPtr, cOffR2R, epR2R, nEpR2R, cOffR63, mL, nbL, hasFootR)
		if (nR3 > 0) {
			for (i in 0 until mL) clusterIds[rPtr++] = cOffR63 + (i * nbL) / mL // R3_common
		}
	}
	for (ma in activeArmCounts) {
		val nbA = min(4, ma).coerceAtLeast(1)
		val famA = famOff++
		for (rep in 0 until 3) {
			for (i in 0 until ma) clusterIds[rPtr++] = cOff + (i * nbA) / ma
		}
		for (c in 0 until nbA) {
			famBuf[cOff + c] = famA
			armBuf[cOff + c] = true
		}
		cOff += nbA
	}
	if (layout.svfEdges.isNotEmpty() && mS > 0) {
		var hasBodyR5 = false
		var hasArmR5 = false
		for (e in layout.svfEdges.indices) {
			if (layout.svfEdgeIsArm[e]) hasArmR5 = true else hasBodyR5 = true
		}
		val nbS = min(6, mS).coerceAtLeast(1)
		var cOffR5Body = -1
		if (hasBodyR5) {
			cOffR5Body = cOff
			val famR5Body = famOff++
			for (c in 0 until nbS) {
				famBuf[cOff + c] = famR5Body
				armBuf[cOff + c] = false
			}
			cOff += nbS
		}
		var cOffR5Arm = -1
		if (hasArmR5) {
			cOffR5Arm = cOff
			val famR5Arm = famOff++
			for (c in 0 until nbS) {
				famBuf[cOff + c] = famR5Arm
				armBuf[cOff + c] = true
			}
			cOff += nbS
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
		val famHw = famOff++
		famBuf[cOff] = famHw
		armBuf[cOff] = false
		clusterIds[rPtr++] = cOff++
	}

	val clusterFamilyId = famBuf.copyOf(cOff)
	val clusterIsArm = armBuf.copyOf(cOff)
	val clusterLocalId = IntArray(cOff)
	var nClustB = 0
	var nClustA = 0
	for (cid in 0 until cOff) {
		if (clusterIsArm[cid]) nClustA++ else nClustB++
	}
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
		r1Start = 0,
		r1Len = r1Len,
		r236Start = r1Len,
		r236Len = r236Len,
		r4Start = r1Len + r236Len,
		r4Len = r4Len,
		r5Start = r1Len + r236Len + r4Len,
		r5Len = r5Len,
		nData = nData,
		nPrior = nPrior,
		clusterIds = clusterIds,
		nClusters = cOff,
		clusterFamilyId = clusterFamilyId,
		clusterIsArm = clusterIsArm,
		clusterLocalId = clusterLocalId,
		bodyClusterFamilyId = bodyClusterFamilyId,
		armClusterFamilyId = armClusterFamilyId,
		nClustB = nClustB,
		nClustA = nClustA,
		nFamilies = famOff,
	)
}

internal fun UnifiedCalibrationSolver.computeLowerNoiseSigmas(
	coresets: ChainCoresets,
	hasWaist: Boolean,
): Pair<DoubleArray, DoubleArray> {
	val baseR2Waist = 0.016
	val baseR2NoWaist = 0.017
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
		if (hasWaist || rtChL == null || rtHpL == null) {
			sigmaR2T[m] = sqrt(baseR2Waist * baseR2Waist + (tauLagS * vx) * (tauLagS * vx) + rockVar)
			sigmaR3T[m] = sqrt(0.013 * 0.013 + (tauLagS * vy) * (tauLagS * vy))
		} else {
			val tiltCh = acos(rtChL[m * 9 + 4].coerceIn(-1.0, 1.0))
			val tiltHp = acos(rtHpL[m * 9 + 4].coerceIn(-1.0, 1.0))
			val lagChHp = max(0.0, tiltCh - tiltHp)
			val exCh = softplus(tiltCh - 1.13, 1.0 / 0.14)
			val exLag = softplus(lagChHp - 0.62, 1.0 / 0.14)
			val kyphEx = sqrt(exCh * exLag)
			sigmaR2T[m] = sqrt(
				baseR2NoWaist *
					baseR2NoWaist +
					(tauLagS * vx) *
					(tauLagS * vx) +
					(0.20 * kyphEx) *
					(0.20 * kyphEx) +
					rockVar,
			)
			sigmaR3T[m] = sqrt(0.014 * 0.014 + (tauLagS * vy) * (tauLagS * vy) + (0.22 * kyphEx) * (0.22 * kyphEx))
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
	if (layout.solveBones) {
		val bLb = doubleArrayOf(0.02, 0.03, 0.25, -0.10, 0.015, 0.18, 0.20, 0.20, 0.025, 0.22, 0.02, 0.15, 0.14)
		val bUb = doubleArrayOf(0.25, 0.16, 0.85, +0.10, 0.080, 0.34, 0.60, 0.58, 0.100, 0.55, 0.18, 0.46, 0.44)
		System.arraycopy(bLb, 0, lb, 0, 13)
		System.arraycopy(bUb, 0, ub, 0, 13)
	}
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
		val freeCols = IntArray(layout.nFreeKnots)
		var fp = 0
		for (j in 0 until layout.nKnots) {
			if (j != layout.fixedKnotIdx && fp < layout.nFreeKnots) {
				freeCols[fp++] = j
			}
		}
		val tFixed = layout.knotT[layout.fixedKnotIdx]
		for (i in 0 until layout.k) {
			val dsi = layout.driftSlotIndex[i]
			if (dsi < 0) continue
			val sl = layout.activeSlots[i]
			val useTightArmBound = fixedBoneLengths && (sl == SLOT_L_UA || sl == SLOT_R_UA)
			val base = layout.driftStart + dsi * layout.nFreeKnots
			for (c in 0 until layout.nFreeKnots) {
				val dtK = abs(layout.knotT[freeCols[c]] - tFixed)
				val limD = maxPhysicalDriftRad(dtK, useTightArmBound)
				lb[base + c] = -limD
				ub[base + c] = +limD
			}
		}
	}
	return lb to ub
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
): MapSolveContext {
	val layout = buildMapStateLayout(
		activeSlots = activeSlots,
		slotIsImu = slotIsImu,
		slotHasAccel = slotHasAccel,
		quarantined = quarantined,
		durSec = durSec,
		tStartSec = tStartSec,
		tEndSec = tEndSec,
		spliceBreakTimes = spliceBreakTimes,
		stand = stand,
		coresets = coresets,
		config = config,
		torsoYawTravelDeg = torsoYawTravelDeg,
	)
	val slotPos = layout.slotPos
	val k = layout.k
	val solveBones = layout.solveBones
	val bonesFixedVec = if (!solveBones) slimevrBonesToInternal(config.initialBoneLengthsM) else null
	val fixedBonesRef = if (config.fixedBoneLengths) slimevrBonesToInternal(config.initialBoneLengthsM) else null
	val fixedHeightRef = if (fixedBonesRef != null) {
		max(
			0.80,
			fixedBonesRef[1] + fixedBonesRef[2] + fixedBonesRef[4] + fixedBonesRef[6] + fixedBonesRef[7] + fixedBonesRef[8],
		)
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
	val bH = if (mH > 0 && layout.nFreeKnots > 0 && coresets.headT.size == mH) {
		buildSplineBasis(coresets.headT, layout.knotT, layout.fixedKnotIdx)
	} else {
		DoubleArray(0)
	}

	val isLiveStandLock = config.standAnchor != null && !config.standAnchor.hasExplicitStandWindow
	val mL = coresets.mLower
	val bL = buildSplineBasis(coresets.lowerT, layout.knotT, layout.fixedKnotIdx)
	val (sigmaR2T, sigmaR3T) = computeLowerNoiseSigmas(coresets, layout.hasWaist)
	val sqrtLowerW = DoubleArray(mL) { sqrt(coresets.lowerW[it]) }
	val sqrtWSpL = DoubleArray(mL) { sqrt(coresets.lowerW[it] * coresets.lowerSpL[it]) / sigmaR3T[it] }
	val sqrtWSpR = DoubleArray(mL) { sqrt(coresets.lowerW[it] * coresets.lowerSpR[it]) / sigmaR3T[it] }
	val r3WeightCommon = DoubleArray(mL)
	val r3FracL = DoubleArray(mL) { 0.5 }
	for (m in 0 until mL) {
		val spL = coresets.lowerSpL[m]
		val spR = coresets.lowerSpR[m]
		val spSum = spL + spR
		if (spSum > 1e-12) {
			r3WeightCommon[m] = sqrt(coresets.lowerW[m] * spSum) / sigmaR3T[m]
			r3FracL[m] = spL / spSum
		}
	}
	val mS = coresets.mSvf
	val bS = buildSplineBasis(coresets.svfT, layout.knotT, layout.fixedKnotIdx)
	val swS = DoubleArray(mS) { sqrt(coresets.svfW[it]) / 0.70 }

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
	val hasFootL = hasLegL &&
		slotPos[SLOT_L_FOOT] >= 0 &&
		coresets.rtLower[SLOT_L_FOOT] != null &&
		coresets.wLower[SLOT_L_FOOT] != null
	val hasFootR = hasLegR &&
		slotPos[SLOT_R_FOOT] >= 0 &&
		coresets.rtLower[SLOT_R_FOOT] != null &&
		coresets.wLower[SLOT_R_FOOT] != null
	val nTorsoTwistPairs = if ((hasLegL || hasLegR) && hasChestLower && hasHipLower) {
		if (layout.hasWaist) 2 else 1
	} else {
		0
	}
	val hasWaistLower = layout.hasWaist && slotPos[SLOT_WAIST] >= 0 && coresets.rtLower[SLOT_WAIST] != null
	val hasChestSagRoll = config.fixedBoneLengths && isLiveStandLock && mL > 0 && hasChestLower
	val nSpineCoplSlots = if (mL > 0 && hasChestLower) {
		(if (hasHipLower) 1 else 0) + (if (hasWaistLower) 1 else 0)
	} else {
		0
	}
	// Card-6 Part A: unified spineCopl sigma + N_eff normalization on squat-gated priors
	val invCoplSig = 1.0 / max(1e-6, config.spineCoplSigmaRad)
	val coplNormInv = doubleArrayOf(1.0, 1.0)
	val twistNormInv = 1.0
	var sagRollNormInv = 1.0
	if (config.spinePriorNeffNorm && mL > 0 && hasChestLower) {
		val rtCh0 = coresets.rtLower[SLOT_CHEST]
		if (rtCh0 != null) {
			var sagNeff = 0.0
			for (m in 0 until mL) {
				val cCh0 = rtCh0[m * 9 + 4].coerceIn(-1.0, 1.0)
				val sinCh0 = sqrt(max(0.0, 1.0 - cCh0 * cCh0))
				val gateSag = ((sinCh0 - 0.18) / 0.18).coerceIn(0.0, 1.0)
				sagNeff += coresets.lowerW[m] * gateSag * gateSag
			}
			sagRollNormInv = 1.0 / sqrt(max(1.0, sagNeff))
			for (si in 0 until 2) {
				val sl = if (si == 0) SLOT_HIP else SLOT_WAIST
				val activeSl = if (si == 0) hasHipLower else hasWaistLower
				if (!activeSl) continue
				val rtSl0 = coresets.rtLower[sl] ?: continue
				var coplNeff = 0.0
				for (m in 0 until mL) {
					val cCh0 = rtCh0[m * 9 + 4].coerceIn(-1.0, 1.0)
					val sinCh0 = sqrt(max(0.0, 1.0 - cCh0 * cCh0))
					val wCh = ((sinCh0 - 0.34) / 0.14).coerceIn(0.0, 1.0)
					val cSl0 = rtSl0[m * 9 + 4].coerceIn(-1.0, 1.0)
					val sinSl0 = sqrt(max(0.0, 1.0 - cSl0 * cSl0))
					val wSl = ((sinSl0 - 0.18) / 0.16).coerceIn(0.0, 1.0)
					val wProd = wCh * wSl
					coplNeff += coresets.lowerW[m] * wProd * wProd
				}
				coplNormInv[si] = 1.0 / sqrt(max(1.0, coplNeff))
			}
		}
	}
	val torsoDyPairsList = ArrayList<IntArray>(2)
	if (config.fixedBoneLengths) {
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
	}
	val torsoDyCohPairs = torsoDyPairsList.toTypedArray()
	val legDyList = ArrayList<Int>(6)
	if (config.fixedBoneLengths && spliceBreakTimes.isEmpty() && slotPos[SLOT_HIP] >= 0) {
		val legCandidateSlots = intArrayOf(SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH, SLOT_L_FOOT, SLOT_R_FOOT)
		for (sl in legCandidateSlots) {
			val pos = slotPos[sl]
			if (pos >= 0) legDyList.add(pos)
		}
	}
	val legDyCohSlots = legDyList.toIntArray()

	val activeArms = if (slotPos[SLOT_CHEST] >= 0) {
		coresets.arms.filter { ad -> slotPos[ad.slot] >= 0 && ad.m > 0 }
	} else {
		emptyList()
	}
	val hasHipWidthR5 = layout.svfEdges.any { it.first == SLOT_HIP && it.second == SLOT_L_TH } &&
		layout.svfEdges.any { it.first == SLOT_HIP && it.second == SLOT_R_TH }

	val (epR2L, nEpR2L) = if (hasLegL) computeStanceEpisodes(coresets.footQL, coresets.lowerSpL, mL) else IntArray(0) to 0
	val (epR2R, nEpR2R) = if (hasLegR) computeStanceEpisodes(coresets.footQR, coresets.lowerSpR, mL) else IntArray(0) to 0

	val rLayout = buildMapResidualLayout(
		layout = layout,
		coresets = coresets,
		activeArms = activeArms,
		hasLegL = hasLegL,
		hasLegR = hasLegR,
		hasFootL = hasFootL,
		hasFootR = hasFootR,
		epR2L = epR2L,
		nEpR2L = nEpR2L,
		epR2R = epR2R,
		nEpR2R = nEpR2R,
		nTorsoTwistPairs = nTorsoTwistPairs,
		hasChestSagRoll = hasChestSagRoll,
		nSpineCoplSlots = nSpineCoplSlots,
		nTorsoDyCoh = torsoDyCohPairs.size,
		nLegDyCoh = legDyCohSlots.size,
		hasHipWidthR5 = hasHipWidthR5,
	)

	val yFloorHint = config.yFloorHintM
	val yRefKin = when {
		bonesFixedVec != null -> {
			val hFix = bonesFixedVec[1] +
				bonesFixedVec[2] +
				bonesFixedVec[4] +
				bonesFixedVec[6] +
				bonesFixedVec[7] +
				bonesFixedVec[8]
			stand.yStandHmd - hFix
		}

		useCalibratedFixedRatios -> stand.yStandHmd - fixedHeightRef

		else -> stand.yStandHmd - 1.62
	}
	val (lb, ub) = buildMapBoxBounds(
		layout = layout,
		quarantined = quarantined,
		quarantinedMask = quarantinedMask,
		yFloorHint = yFloorHint,
		yRefKin = yRefKin,
		hasSpliceBreaks = config.fixedBoneLengths && spliceBreakTimes.isNotEmpty(),
		fixedBoneLengths = config.fixedBoneLengths,
	)

	val calibratedWShM = if (config.initialBoneLengthsM.size > BONE_SHOULDERS_WIDTH &&
		isCustomCalibratedShouldersWidth(config.priorStatus, config.initialBoneLengthsM[BONE_SHOULDERS_WIDTH])
	) {
		config.initialBoneLengthsM[BONE_SHOULDERS_WIDTH]
	} else {
		Double.NaN
	}
	val firstSpliceBreakMap = if (config.fixedBoneLengths && spliceBreakTimes.isNotEmpty()) {
		spliceBreakTimes[0]
	} else {
		Double.POSITIVE_INFINITY
	}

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

	val freeCols = IntArray(layout.nFreeKnots)
	var fp = 0
	for (j in 0 until layout.nKnots) {
		if (j != layout.fixedKnotIdx && fp < freeCols.size) {
			freeCols[fp++] = j
		}
	}
	val nDriftSegs = max(0, layout.nKnots - 1)
	val driftKnotDt = DoubleArray(nDriftSegs) { j ->
		max(layout.knotT[j + 1] - layout.knotT[j], 1e-6)
	}
	val driftIsBreak = BooleanArray(nDriftSegs) { j ->
		config.fixedBoneLengths && (layout.knotT[j + 1] - layout.knotT[j]) <= 0.01
	}
	// Card-6 unified physical MEMS yaw-drift prior (runtime-parameterized via SolveConfig)
	val sigmaBiasDeg = max(1e-6, config.r8SigmaBiasDeg)
	val qBiDeg = max(1e-6, config.r8QBiDeg)
	val driftInvSigBias = 1.0 / (sigmaBiasDeg * IkDefaults.DEG_TO_RAD)
	val driftInvQBi = 1.0 / (qBiDeg * IkDefaults.DEG_TO_RAD)
	val driftInvSigJump = 1.0 / (25.0 * IkDefaults.DEG_TO_RAD)
	val r8UsePseudoHuber = config.r8UsePseudoHuber
	val r8PseudoHuberD = max(1e-6, config.r8PseudoHuberD)
	val uEdgePrior = buildUEdgePriorVec(layout, config.initialBoneLengthsM, config.uNomPriors)

	val ctx = MapSolveContext(
		activeSlots = activeSlots,
		slotIsImu = slotIsImu,
		slotHasAccel = slotHasAccel,
		quarantinedMask = quarantinedMask,
		stand = stand,
		coresets = coresets,
		s1Init = s1Init,
		config = config,
		layout = layout,
		rLayout = rLayout,
		bonesFixedVec = bonesFixedVec,
		fixedBonesRef = fixedBonesRef,
		fixedHeightRef = fixedHeightRef,
		useCalibratedFixedRatios = useCalibratedFixedRatios,
		sigmaR2T = sigmaR2T,
		sigmaR3T = sigmaR3T,
		headEpGroups = headEpGroups,
		bH = bH,
		bL = bL,
		sqrtLowerW = sqrtLowerW,
		sqrtWSpL = sqrtWSpL,
		sqrtWSpR = sqrtWSpR,
		r3WeightCommon = r3WeightCommon,
		r3FracL = r3FracL,
		bS = bS,
		swS = swS,
		hasLegL = hasLegL,
		hasLegR = hasLegR,
		hasFootL = hasFootL,
		hasFootR = hasFootR,
		nTorsoTwistPairs = nTorsoTwistPairs,
		hasChestSagRoll = hasChestSagRoll,
		nSpineCoplSlots = nSpineCoplSlots,
		invCoplSig = invCoplSig,
		twistNormInv = twistNormInv,
		sagRollNormInv = sagRollNormInv,
		coplNormInv = coplNormInv,
		torsoDyCohPairs = torsoDyCohPairs,
		legDyCohSlots = legDyCohSlots,
		activeArms = activeArms,
		hasHipWidthR5 = hasHipWidthR5,
		isLiveStandLock = isLiveStandLock,
		yFloorHint = yFloorHint,
		yRefKin = yRefKin,
		calibratedWShM = calibratedWShM,
		firstSpliceBreakMap = firstSpliceBreakMap,
		sigDyArr = sigDyArr,
		sigDxArr = sigDxArr,
		sigDzArr = sigDzArr,
		freeCols = freeCols,
		driftKnotDt = driftKnotDt,
		driftIsBreak = driftIsBreak,
		driftInvSigBias = driftInvSigBias,
		driftInvQBi = driftInvQBi,
		driftInvSigJump = driftInvSigJump,
		r8UsePseudoHuber = r8UsePseudoHuber,
		r8ArmUsePseudoHuber = config.r8ArmUsePseudoHuber,
		r8PseudoHuberD = r8PseudoHuberD,
		epR2L = epR2L,
		nEpR2L = nEpR2L,
		epR2R = epR2R,
		nEpR2R = nEpR2R,
		uEdgePrior = uEdgePrior,
		lb = lb,
		ub = ub,
	)

	val sigCtrlOff = hypot(0.35 * config.handOffsetZ, 0.60 * config.handOffsetY)
	val sigCtrlAng = sigCtrlOff / 0.30
	val sigDistBase = max(1e-6, config.armSigDistM)
	for (aIdx in ctx.activeArms.indices) {
		val ad = ctx.activeArms[aIdx]
		ctx.bArms[aIdx] = buildSplineBasis(ad.tSec, layout.knotT, layout.fixedKnotIdx)
		val sigDist = if (ad.usesWristPos) sigDistBase else hypot(sigDistBase, sigCtrlOff)
		val sigOrth = if (ad.usesWristPos) 0.16 else hypot(0.16, sigCtrlAng)
		val sigFwd = if (ad.usesWristPos) 0.12 else hypot(0.12, sigCtrlAng)
		ctx.invSigArmDist[aIdx] = 1.0 / sigDist
		ctx.invSigArmOrth[aIdx] = 1.0 / sigOrth
		ctx.invSigArmFwd[aIdx] = 1.0 / sigFwd
	}
	return ctx
}

internal fun UnifiedCalibrationSolver.sanitizeInternalBonesToBoundsImpl(
	bf: DoubleArray,
	lb: DoubleArray,
	ub: DoubleArray,
	out: DoubleArray,
) {
	for (j in 0 until NUM_BONES) {
		val raw = if (j < bf.size) bf[j] else DEFAULT_INTERNAL_BONES13[j]
		val safe = if (raw.isFinite()) raw else DEFAULT_INTERNAL_BONES13[j]
		out[j] = safe.coerceIn(lb[j], ub[j])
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
	if (ctx.solveBones) {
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
			x0[9] = if (ctx.calibratedWShM.isFinite()) {
				ctx.calibratedWShM.coerceIn(ctx.lb[9], ctx.ub[9])
			} else {
				0.220 * h0
			}
			x0[10] = 0.055 * h0
			x0[11] = 0.195 * h0
			x0[12] = 0.180 * h0
		}
		x0[layout.idxFloor] = yFloorSafe.coerceIn(flMin, flMax)
	} else {
		val bf = ctx.bonesFixedVec!!
		val b1 = if (bf[1].isFinite()) bf[1] else DEFAULT_INTERNAL_BONES13[1]
		val b2 = if (bf[2].isFinite()) bf[2] else DEFAULT_INTERNAL_BONES13[2]
		val b4 = if (bf[4].isFinite()) bf[4] else DEFAULT_INTERNAL_BONES13[4]
		val b6 = if (bf[6].isFinite()) bf[6] else DEFAULT_INTERNAL_BONES13[6]
		val b7 = if (bf[7].isFinite()) bf[7] else DEFAULT_INTERNAL_BONES13[7]
		val b8 = if (bf[8].isFinite()) bf[8] else DEFAULT_INTERNAL_BONES13[8]
		val hFix = b1 + b2 + b4 + b6 + b7 + b8
		val rawFl = ctx.stand.yStandHmd - hFix
		x0[layout.idxFloor] = (if (rawFl.isFinite()) rawFl else 0.0).coerceIn(flMin, flMax)
	}
	x0[layout.idxPsi0] = if (ctx.s1Init.psiBody0.isFinite()) ctx.s1Init.psiBody0 else 0.0
	x0[layout.idxW6t] = 0.68
	for (i in 0 until ctx.k) {
		val slot = ctx.activeSlots[i]
		val phi = ctx.s1Init.phiInit[slot]
		val dy = ctx.s1Init.dyInit[slot]
		x0[layout.phiStart + i] = if (phi.isFinite()) phi else 0.0
		x0[layout.dyStart + i] = if (dy.isFinite()) dy else 0.0
	}
	val uEnd = layout.driftStart
	var uOff = 0
	for (j in layout.uEdgesStart until uEnd) {
		x0[j] = ctx.uEdgePrior[uOff++].coerceIn(ctx.lb[j], ctx.ub[j])
	}
	if (layout.idxArmKsta >= 0) {
		x0[layout.idxArmKsta] = ARM_KSTA_PRIOR_MU
	}
	return x0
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
		val dx = x[layout.dxzStart + 2 * i]
		val dz = x[layout.dxzStart + 2 * i + 1]
		IkMath.so3Exp(dx, 0.0, dz, ctx.dRst, 0)
		IkMath.rotYMat3(psi0 + dy - phi, ctx.ryTmp, 0)
		IkMath.mat3Mul(ctx.ryTmp, 0, ctx.dRst, 0, ctx.rRight, i * 9)
	}
}

internal fun UnifiedCalibrationSolver.updateHeadTorsoPC7(
	ctx: MapSolveContext,
	xSrc: DoubleArray,
) {
	val mH = ctx.mH
	if (mH <= 0) return
	ctx.pC7Head.fill(0.0)
	val layout = ctx.layout
	val slotPos = ctx.slotPos
	val coresets = ctx.coresets
	if (slotPos[SLOT_CHEST] < 0 || !coresets.hasRtHead[SLOT_CHEST] || coresets.rtHead[SLOT_CHEST] == null) return
	val bHVec = if (ctx.solveBones) xSrc else ctx.bonesFixedVec!!
	val lChTotH = 0.6154 * bHVec[2] + bHVec[3]
	val lWaH = 0.3846 * bHVec[2] - bHVec[3]
	val lHipH = bHVec[4]
	val w6tH = xSrc[layout.idxW6t]
	for (slH in 0 until 3) {
		val iSlH = slotPos[slH]
		val rtSh = coresets.rtHead[slH]
		if (iSlH < 0 || !coresets.hasRtHead[slH] || rtSh == null) continue
		evalDriftForSlot(ctx, iSlH, ctx.bH, mH, xSrc, ctx.dpsiHeadBuf)
		val phiH = xSrc[layout.phiStart + iSlH]
		val rrOff = iSlH * 9
		val dst = ctx.rWHeadTmp[slH]
		for (m in 0 until mH) {
			IkMath.mat3Mul(rtSh, m * 9, ctx.rRight, rrOff, ctx.mTmp1, 0)
			IkMath.rotYMat3(phiH - ctx.dpsiHeadBuf[m], ctx.ryTmp, 0)
			IkMath.mat3Mul(ctx.ryTmp, 0, ctx.mTmp1, 0, dst, m * 9)
		}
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
	m: Int,
	useCs: Boolean,
	useWaCs: Boolean,
	iHp: Int,
	iWa: Int,
	phiHp: Double,
	phiWa: Double,
	w6t: Double,
	lHead: Double,
	lNeck: Double,
	halfWSh: Double,
	dSh: Double,
	rChIn: DoubleArray,
	outPSh3: DoubleArray,
	outUcy3: DoubleArray,
) {
	val mo = m * 9
	val po = m * 3
	val pnx: Double
	val pny: Double
	val pnz: Double
	val ucy0: Double
	val ucy1: Double
	val ucy2: Double
	val rtHp = ad.rtHip
	if (useCs && rtHp != null) {
		IkMath.mat3Mul(rtHp, mo, ctx.rRight, iHp * 9, ctx.mTmp1, 0)
		IkMath.rotYMat3(phiHp - ctx.dpsiArmHp[m], ctx.ryTmp, 0)
		IkMath.mat3Mul(ctx.ryTmp, 0, ctx.mTmp1, 0, ctx.rHpArmTmp, 0)
		val rtWa = ad.rtWa
		if (useWaCs && rtWa != null) {
			IkMath.mat3Mul(rtWa, mo, ctx.rRight, iWa * 9, ctx.mTmp1, 0)
			IkMath.rotYMat3(phiWa - ctx.dpsiArmWa[m], ctx.ryTmp, 0)
			IkMath.mat3Mul(ctx.ryTmp, 0, ctx.mTmp1, 0, ctx.rWaArmTmp, 0)
		} else {
			IkMath.slerpMat3(ctx.rHpArmTmp, 0, rChIn, 0, w6t, ctx.rWaArmTmp, 0, ctx.mTmp1, ctx.v3Tmp)
		}
		System.arraycopy(ad.rHmd, mo, ctx.rHmdSpineTmp, 0, 9)
		System.arraycopy(ctx.rHpArmTmp, 0, ctx.rSlSpineTmp, 0, 9)
		System.arraycopy(ctx.rWaArmTmp, 0, ctx.rSlSpineTmp, 9, 9)
		System.arraycopy(rChIn, 0, ctx.rSlSpineTmp, 18, 9)
		AnalyticalSmoothSpine.computeRawDeltasRad(ctx.rHmdSpineTmp, ctx.rSlSpineTmp, ctx.spineOut4Tmp)
		val dgArr = ad.damperGain
		val dg = if (dgArr != null && m < dgArr.size) dgArr[m] else 1.0
		val dn = ctx.spineOut4Tmp[0] * dg
		val dc = ctx.spineOut4Tmp[2] * dg
		val cn = cos(dn)
		val sn = sin(dn)
		val cc = cos(dc)
		val sc = sin(dc)
		val nky0 = ad.rHmd[mo + 1] * cn + ad.rHmd[mo + 2] * sn
		val nky1 = ad.rHmd[mo + 4] * cn + ad.rHmd[mo + 5] * sn
		val nky2 = ad.rHmd[mo + 7] * cn + ad.rHmd[mo + 8] * sn
		pnx = ad.pHmd[po + 0] + lHead * ad.rHmd[mo + 2] - lNeck * nky0
		pny = ad.pHmd[po + 1] + lHead * ad.rHmd[mo + 5] - lNeck * nky1
		pnz = ad.pHmd[po + 2] + lHead * ad.rHmd[mo + 8] - lNeck * nky2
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

internal fun UnifiedCalibrationSolver.applyArmKstaLagInto(
	rUaIn: DoubleArray,
	ucy3: DoubleArray,
	kSta: Double,
	outUa3: DoubleArray,
) {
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

// Recompute all frozen outer-loop residual weights (pC7Head, r3RollScale, swKn, swAnk, wBendArms)
// strictly outside runBoxLm so inner LM evaluations optimize a smooth, step-invariant objective.
internal fun UnifiedCalibrationSolver.updateFrozenWeights(
	ctx: MapSolveContext,
	xSrc: DoubleArray,
	updateR3Roll: Boolean,
	updateArmsOnly: Boolean = false,
) {
	val layout = ctx.layout
	val slotPos = ctx.slotPos
	val mL = ctx.mL
	computeSlotRRight(ctx, xSrc)

	if (!updateArmsOnly) {
		updateHeadTorsoPC7(ctx, xSrc)
		// 1) Frozen lateral-pelvis roll downweight for R3
		val iHp = slotPos[SLOT_HIP]
		val rtHpL = ctx.coresets.rtLower[SLOT_HIP]
		if (!updateR3Roll || rtHpL == null || iHp < 0 || mL <= 0) {
			ctx.r3RollScale.fill(1.0)
		} else {
			val rrOff = iHp * 9
			val rr0 = ctx.rRight[rrOff + 0]
			val rr3 = ctx.rRight[rrOff + 3]
			val rr6 = ctx.rRight[rrOff + 6]
			for (m in 0 until mL) {
				val ro = m * 9
				val rHp10 = rtHpL[ro + 3] * rr0 + rtHpL[ro + 4] * rr3 + rtHpL[ro + 5] * rr6
				val rollY = 0.28 * rHp10
				ctx.r3RollScale[m] = 1.0 / sqrt(1.0 + (rollY / 0.013) * (rollY / 0.013))
			}
		}

		// 2) Frozen knee-flexion (swKn) and ankle-flexion (swAnk) Gaussian weights for R6
		if (mL > 0 && (ctx.hasLegL || ctx.hasLegR)) {
			for (i in 0 until ctx.k) {
				val slot = ctx.activeSlots[i]
				if (slot != SLOT_L_TH &&
					slot != SLOT_R_TH &&
					slot != SLOT_L_SH &&
					slot != SLOT_R_SH &&
					slot != SLOT_L_FOOT &&
					slot != SLOT_R_FOOT
				) {
					continue
				}
				val dst = ctx.rWL[slot] ?: continue
				val rt = ctx.coresets.rtLower[slot] ?: continue
				evalDriftForSlot(ctx, i, ctx.bL, mL, xSrc, ctx.dpsiLBuf)
				val phi = xSrc[layout.phiStart + i]
				val rrOff = i * 9
				for (m in 0 until mL) {
					IkMath.mat3Mul(rt, m * 9, ctx.rRight, rrOff, ctx.mTmp1, 0)
					IkMath.rotYMat3(phi - ctx.dpsiLBuf[m], ctx.ryTmp, 0)
					IkMath.mat3Mul(ctx.ryTmp, 0, ctx.mTmp1, 0, dst, m * 9)
				}
			}
			for (sideI in 0 until 2) {
				val hasLeg = if (sideI == 0) ctx.hasLegL else ctx.hasLegR
				if (!hasLeg) continue
				val thK = if (sideI == 0) SLOT_L_TH else SLOT_R_TH
				val shK = if (sideI == 0) SLOT_L_SH else SLOT_R_SH
				val rTh = ctx.rWL[thK] ?: continue
				val rSh = ctx.rWL[shK] ?: continue
				val wThRaw = ctx.coresets.wLower[thK]
				val wShRaw = ctx.coresets.wLower[shK]
				val iTh = slotPos[thK]
				val iSh = slotPos[shK]
				val phiTh = xSrc[layout.phiStart + iTh]
				val phiSh = xSrc[layout.phiStart + iSh]
				evalDriftForSlot(ctx, iTh, ctx.bL, mL, xSrc, ctx.cxAnk)
				evalDriftForSlot(ctx, iSh, ctx.bL, mL, xSrc, ctx.czAnk)
				val swKnSide = ctx.swKn[sideI]
				val invSigZSide = ctx.invSigR6z[sideI]
				val invSigTwSide = ctx.invSigR6tw[sideI]
				for (m in 0 until mL) {
					val ro = m * 9
					val cosKn = (rTh[ro + 1] * rSh[ro + 1] + rTh[ro + 4] * rSh[ro + 4] + rTh[ro + 7] * rSh[ro + 7])
						.coerceIn(-1.0, 1.0)
					val phiKn = acos(cosKn)
					val gKn = (phiKn - 0.85) / 0.55
					swKnSide[m] = sqrt(exp(-0.5 * gKn * gKn)) * ctx.sqrtLowerW[m]
					// Propagate angular thigh-STA / hinge-obliquity variance (sigma_sta = 0.25 rad) into dw . rTh[:,2] ONLY;
					// STA-free longitudinal femur axis dw . rTh[:,1] stays at sigma_R6y = 0.45 rad/s.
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
						val dwNormSq = dwx * dwx + dwy * dwy + dwz * dwz
						invSigZSide[m] = 1.0 / sqrt(0.45 * 0.45 + (0.25 * 0.25) * dwNormSq)
					} else {
						invSigZSide[m] = 1.0 / 0.45
					}
					// Flexion-coupled thigh-STA variance in R6_tw (never disabling R6_tw)
					invSigTwSide[m] = 1.0 / sqrt(0.30 * 0.30 + (0.15 * phiKn) * (0.15 * phiKn))
				}
				val hasFoot = if (sideI == 0) ctx.hasFootL else ctx.hasFootR
				if (hasFoot) {
					val ftK = if (sideI == 0) SLOT_L_FOOT else SLOT_R_FOOT
					val rFt = ctx.rWL[ftK] ?: continue
					val swAnkSide = ctx.swAnk[sideI]
					for (m in 0 until mL) {
						val ro = m * 9
						val cosAnk = (rSh[ro + 1] * rFt[ro + 1] + rSh[ro + 4] * rFt[ro + 4] + rSh[ro + 7] * rFt[ro + 7])
							.coerceIn(-1.0, 1.0)
						val phiAnk = acos(cosAnk)
						val gAnk = (phiAnk - 0.35) / 0.35
						swAnkSide[m] = sqrt(exp(-0.5 * gAnk * gAnk)) * ctx.sqrtLowerW[m]
					}
				}
			}
		}
	}

	// 3) Frozen elbow-bend sin(theta_elbow) weights (wBendArms) for R4
	val iCh = slotPos[SLOT_CHEST]
	if (ctx.activeArms.isNotEmpty() && iCh >= 0) {
		val b = if (ctx.solveBones) xSrc else ctx.bonesFixedVec!!
		val lHead = b[0]
		val lNeck = b[1]
		val wSh = b[9]
		val dSh = b[10]
		val lUa = b[11]
		val phiCh = xSrc[layout.phiStart + iCh]
		val iHpA = slotPos[SLOT_HIP]
		val iWaA = slotPos[SLOT_WAIST]
		val w6tA = xSrc[layout.idxW6t]
		val kStaW = if (layout.idxArmKsta >= 0) xSrc[layout.idxArmKsta] else 1.0
		val phiHpA = if (iHpA >= 0) xSrc[layout.phiStart + iHpA] else 0.0
		val phiWaA = if (iWaA >= 0) xSrc[layout.phiStart + iWaA] else 0.0
		for (aIdx in ctx.activeArms.indices) {
			val ad = ctx.activeArms[aIdx]
			val ma = ad.m
			val iUa = slotPos[ad.slot]
			if (iUa < 0) continue
			val phiUa = xSrc[layout.phiStart + iUa]
			evalDriftForSlot(ctx, iCh, ctx.bArms[aIdx], ma, xSrc, ctx.dpsiArmCh)
			evalDriftForSlot(ctx, iUa, ctx.bArms[aIdx], ma, xSrc, ctx.dpsiArmUa)
			val useCs = ad.hasRtHip && ad.rtHip != null && iHpA >= 0
			val useWaCs = useCs && layout.hasWaist && ad.hasRtWa && ad.rtWa != null && iWaA >= 0
			if (useCs) {
				evalDriftForSlot(ctx, iHpA, ctx.bArms[aIdx], ma, xSrc, ctx.dpsiArmHp)
				if (useWaCs) {
					evalDriftForSlot(ctx, iWaA, ctx.bArms[aIdx], ma, xSrc, ctx.dpsiArmWa)
				}
			}
			val swArm = ctx.sqrtWArms[aIdx]
			val wBendOut = ctx.wBendArms[aIdx]
			val halfWSh = 0.5 * ad.sign * wSh
			for (m in 0 until ma) {
				IkMath.mat3Mul(ad.rtCh, m * 9, ctx.rRight, iCh * 9, ctx.mTmp1, 0)
				IkMath.rotYMat3(phiCh - ctx.dpsiArmCh[m], ctx.ryTmp, 0)
				IkMath.mat3Mul(ctx.ryTmp, 0, ctx.mTmp1, 0, ctx.mTmp2, 0)
				evalCurvedSpineArmShoulderInto(
					ctx = ctx,
					ad = ad,
					m = m,
					useCs = useCs,
					useWaCs = useWaCs,
					iHp = iHpA,
					iWa = iWaA,
					phiHp = phiHpA,
					phiWa = phiWaA,
					w6t = w6tA,
					lHead = lHead,
					lNeck = lNeck,
					halfWSh = halfWSh,
					dSh = dSh,
					rChIn = ctx.mTmp2,
					outPSh3 = ctx.armPShOut,
					outUcy3 = ctx.armUcyOut,
				)

				IkMath.mat3Mul(ad.rtUa, m * 9, ctx.rRight, iUa * 9, ctx.mTmp1, 0)
				IkMath.rotYMat3(phiUa - ctx.dpsiArmUa[m], ctx.ryTmp, 0)
				IkMath.mat3Mul(ctx.ryTmp, 0, ctx.mTmp1, 0, ctx.rUaArmTmp, 0)
				applyArmKstaLagInto(ctx.rUaArmTmp, ctx.armUcyOut, kStaW, ctx.armUaOut)
				val uax = ctx.armUaOut[0]
				val uay = ctx.armUaOut[1]
				val uaz = ctx.armUaOut[2]
				val vfx = ad.pHand[m * 3 + 0] - (ctx.armPShOut[0] - lUa * uax)
				val vfy = ad.pHand[m * 3 + 1] - (ctx.armPShOut[1] - lUa * uay)
				val vfz = ad.pHand[m * 3 + 2] - (ctx.armPShOut[2] - lUa * uaz)
				val invFa = 1.0 / (sqrt(vfx * vfx + vfy * vfy + vfz * vfz) + 1e-9)
				val cosEl = (
					(-uax) *
						(vfx * invFa) +
						(-uay) *
						(vfy * invFa) +
						(-uaz) *
						(vfz * invFa)
					).coerceIn(-1.0, 1.0)
				wBendOut[m] = sqrt(max(0.0, 1.0 - cosEl * cosEl)) * swArm[m]
			}
		}
	}
}

internal fun UnifiedCalibrationSolver.evalHeadResiduals(
	ctx: MapSolveContext,
	lHead: Double,
	lNeck: Double,
	dataWeights: DoubleArray?,
	outRes: DoubleArray,
) {
	val coresets = ctx.coresets
	val rLayout = ctx.rLayout
	val mH = ctx.mH
	for (m in 0 until mH) {
		IkMath.mat3MulVec(coresets.rHmdHead, m * 9, 0.0, -lNeck, lHead, ctx.v3Tmp, 0)
		ctx.pNeckH[m * 3 + 0] = coresets.pHmdHead[m * 3 + 0] - ctx.pC7Head[m * 3 + 0] + ctx.v3Tmp[0]
		ctx.pNeckH[m * 3 + 1] = coresets.pHmdHead[m * 3 + 1] - ctx.pC7Head[m * 3 + 1] + ctx.v3Tmp[1]
		ctx.pNeckH[m * 3 + 2] = coresets.pHmdHead[m * 3 + 2] - ctx.pC7Head[m * 3 + 2] + ctx.v3Tmp[2]
	}
	val invSig1 = 1.0 / 0.014
	for (grp in ctx.headEpGroups) {
		var sw = 0.0
		var mx = 0.0
		var my = 0.0
		var mz = 0.0
		for (idx in grp) {
			val w = coresets.headW[idx]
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
				val scale = sqrt(coresets.headW[idx]) * invSig1
				val o = rLayout.r1Start + idx * 3
				outRes[o + 0] = (ctx.pNeckH[idx * 3 + 0] - mx) * scale
				outRes[o + 1] = (ctx.pNeckH[idx * 3 + 1] - my) * scale
				outRes[o + 2] = (ctx.pNeckH[idx * 3 + 2] - mz) * scale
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
	if (dataWeights != null) {
		for (i in rLayout.r1Start until rLayout.r1Start + rLayout.r1Len) outRes[i] *= dataWeights[i]
	}
}

internal fun UnifiedCalibrationSolver.evalTorsoLegKinematicsResiduals(
	ctx: MapSolveContext,
	x: DoubleArray,
	lHead: Double,
	lNeck: Double,
	lSp: Double,
	dSpl: Double,
	lHip: Double,
	wHip: Double,
	lTh: Double,
	lTi: Double,
	hAnk: Double,
	yFloor: Double,
	w6t: Double,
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
		evalDriftForSlot(ctx, i, ctx.bL, mL, x, ctx.dpsiLBuf)
		val phi = x[layout.phiStart + i]
		val rrOff = i * 9
		for (m in 0 until mL) {
			IkMath.mat3Mul(rt, m * 9, ctx.rRight, rrOff, ctx.mTmp1, 0)
			IkMath.rotYMat3(phi - ctx.dpsiLBuf[m], ctx.ryTmp, 0)
			IkMath.mat3Mul(ctx.ryTmp, 0, ctx.mTmp1, 0, dst, m * 9)
		}
	}

	// Null-guard optional torso slots for < 6T partial topologies
	val rCh = ctx.rWL[SLOT_CHEST]
	if (rCh == null) {
		outRes.fill(0.0, rLayout.r236Start, rLayout.r236Start + rLayout.r236Len)
		return
	}
	var ptr = rLayout.r236Start
	val rHp = ctx.rWL[SLOT_HIP]
	if (rHp != null) {
		val lChTot = 0.6154 * lSp + dSpl
		val lWa = 0.3846 * lSp - dSpl
		val rWaOpt = if (layout.hasWaist) ctx.rWL[SLOT_WAIST] else null
		val rWaSrc: DoubleArray
		if (rWaOpt != null) {
			rWaSrc = rWaOpt
		} else {
			for (m in 0 until mL) {
				IkMath.slerpMat3(rHp, m * 9, rCh, m * 9, w6t, ctx.rWaL, m * 9, ctx.mTmp1, ctx.v3Tmp)
			}
			rWaSrc = ctx.rWaL
		}

		val rLtOpt = ctx.rWL[SLOT_L_TH]
		val rRtOpt = ctx.rWL[SLOT_R_TH]
		val rLsOpt = ctx.rWL[SLOT_L_SH]
		val rRsOpt = ctx.rWL[SLOT_R_SH]
		val damperGains = ctx.s1Init.lowerDamperGain
		for (m in 0 until mL) {
			val ro = m * 9
			val po = m * 3
			// AnalyticalSmoothSpine Sig28 curved-spine chord geometry damped by zero-phase 1.0 Hz FloorDamper (alpha_nk = 0.0)
			System.arraycopy(coresets.rHmdLower, ro, ctx.rHmdSpineTmp, 0, 9)
			System.arraycopy(rHp, ro, ctx.rSlSpineTmp, 0 * 9, 9)
			System.arraycopy(rWaSrc, ro, ctx.rSlSpineTmp, 1 * 9, 9)
			System.arraycopy(rCh, ro, ctx.rSlSpineTmp, 2 * 9, 9)
			if (rLtOpt != null) System.arraycopy(rLtOpt, ro, ctx.rSlSpineTmp, 3 * 9, 9) else System.arraycopy(rHp, ro, ctx.rSlSpineTmp, 3 * 9, 9)
			if (rRtOpt != null) System.arraycopy(rRtOpt, ro, ctx.rSlSpineTmp, 4 * 9, 9) else System.arraycopy(rHp, ro, ctx.rSlSpineTmp, 4 * 9, 9)
			if (rLsOpt != null) System.arraycopy(rLsOpt, ro, ctx.rSlSpineTmp, 5 * 9, 9) else System.arraycopy(rHp, ro, ctx.rSlSpineTmp, 5 * 9, 9)
			if (rRsOpt != null) System.arraycopy(rRsOpt, ro, ctx.rSlSpineTmp, 6 * 9, 9) else System.arraycopy(rHp, ro, ctx.rSlSpineTmp, 6 * 9, 9)
			AnalyticalSmoothSpine.computeRawDeltasRad(ctx.rHmdSpineTmp, ctx.rSlSpineTmp, ctx.spineOut4Tmp)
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

			val nkY0 = ctx.rHmdSpineTmp[1] * cNk + ctx.rHmdSpineTmp[2] * sNk
			val nkY1 = ctx.rHmdSpineTmp[4] * cNk + ctx.rHmdSpineTmp[5] * sNk
			val nkY2 = ctx.rHmdSpineTmp[7] * cNk + ctx.rHmdSpineTmp[8] * sNk
			ctx.pNeckL[po + 0] = coresets.pHmdLower[po + 0] + lHead * ctx.rHmdSpineTmp[2] - lNeck * nkY0
			ctx.pNeckL[po + 1] = coresets.pHmdLower[po + 1] + lHead * ctx.rHmdSpineTmp[5] - lNeck * nkY1
			ctx.pNeckL[po + 2] = coresets.pHmdLower[po + 2] + lHead * ctx.rHmdSpineTmp[8] - lNeck * nkY2

			val chY0 = rCh[ro + 1] * cCh + rCh[ro + 2] * sCh
			val chY1 = rCh[ro + 4] * cCh + rCh[ro + 5] * sCh
			val chY2 = rCh[ro + 7] * cCh + rCh[ro + 8] * sCh
			val waY0 = rWaSrc[ro + 1] * cWa + rWaSrc[ro + 2] * sWa
			val waY1 = rWaSrc[ro + 4] * cWa + rWaSrc[ro + 5] * sWa
			val waY2 = rWaSrc[ro + 7] * cWa + rWaSrc[ro + 8] * sWa

			ctx.pHipL[po + 0] = ctx.pNeckL[po + 0] - lChTot * chY0 - lWa * waY0 - lHip * rHp[ro + 1]
			ctx.pHipL[po + 1] = ctx.pNeckL[po + 1] - lChTot * chY1 - lWa * waY1 - lHip * rHp[ro + 4]
			ctx.pHipL[po + 2] = ctx.pNeckL[po + 2] - lChTot * chY2 - lWa * waY2 - lHip * rHp[ro + 7]
		}

		for (sideI in 0 until 2) {
			val hasLeg = if (sideI == 0) ctx.hasLegL else ctx.hasLegR
			if (!hasLeg) continue
			ptr = evalSingleLegResiduals(ctx, x, sideI, rHp, wHip, lTh, lTi, hAnk, yFloor, ptr, outRes)
		}
		// R3 Floor height closure: R3_common only (exact Schur marginalization of collinear L-R thigh-STA)
		if (ctx.hasLegL && ctx.hasLegR) {
			for (m in 0 until mL) {
				val fL = ctx.r3FracL[m]
				val yBar = fL * ctx.pSoleYL[m] + (1.0 - fL) * ctx.pSoleYR[m]
				outRes[ptr++] = (yBar - yFloor) * (ctx.r3WeightCommon[m] * ctx.r3RollScale[m])
			}
		} else if (ctx.hasLegL) {
			for (m in 0 until mL) {
				outRes[ptr++] = (ctx.pSoleYL[m] - yFloor) * (ctx.sqrtWSpL[m] * ctx.r3RollScale[m])
			}
		} else if (ctx.hasLegR) {
			for (m in 0 until mL) {
				outRes[ptr++] = (ctx.pSoleYR[m] - yFloor) * (ctx.sqrtWSpR[m] * ctx.r3RollScale[m])
			}
		}
	}
	if (dataWeights != null) {
		for (i in rLayout.r236Start until rLayout.r236Start + rLayout.r236Len) outRes[i] *= dataWeights[i]
	}
}

internal fun UnifiedCalibrationSolver.evalSingleLegResiduals(
	ctx: MapSolveContext,
	x: DoubleArray,
	sideI: Int,
	rHp: DoubleArray,
	wHip: Double,
	lTh: Double,
	lTi: Double,
	hAnk: Double,
	yFloor: Double,
	startPtr: Int,
	outRes: DoubleArray,
): Int {
	val layout = ctx.layout
	val coresets = ctx.coresets
	val mL = ctx.mL
	val thK = if (sideI == 0) SLOT_L_TH else SLOT_R_TH
	val shK = if (sideI == 0) SLOT_L_SH else SLOT_R_SH
	val ftK = if (sideI == 0) SLOT_L_FOOT else SLOT_R_FOOT
	val signS = if (sideI == 0) -1.0 else +1.0
	val hasFoot = if (sideI == 0) ctx.hasFootL else ctx.hasFootR
	val expectedLen = (mL * 2) + (max(0, mL - 1) * 2) + (mL * 3) + (if (hasFoot) mL * 3 else 0)
	val pSoleSide = if (sideI == 0) ctx.pSoleYL else ctx.pSoleYR

	val rTh = ctx.rWL[thK]
	val rSh = ctx.rWL[shK]
	val wThRaw = coresets.wLower[thK]
	val wShRaw = coresets.wLower[shK]
	if (rTh == null || rSh == null || wThRaw == null || wShRaw == null) {
		pSoleSide.fill(yFloor)
		outRes.fill(0.0, startPtr, startPtr + expectedLen)
		return startPtr + expectedLen
	}

	var ptr = startPtr
	val halfW = 0.5 * signS * wHip
	for (m in 0 until mL) {
		val ro = m * 9
		val po = m * 3
		val hsx = ctx.pHipL[po + 0] + halfW * rHp[ro + 0]
		val hsy = ctx.pHipL[po + 1] + halfW * rHp[ro + 3]
		val hsz = ctx.pHipL[po + 2] + halfW * rHp[ro + 6]
		ctx.pxAnk[m] = hsx - lTh * rTh[ro + 1] - lTi * rSh[ro + 1]
		pSoleSide[m] = (hsy - lTh * rTh[ro + 4] - lTi * rSh[ro + 4]) - hAnk
		ctx.pzAnk[m] = hsz - lTh * rTh[ro + 7] - lTi * rSh[ro + 7]
	}

	// R2 Tridiagonal VarPro XZ residuals
	val fac = ctx.r2Fac[sideI]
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

	// R6 Mid-flexion knee hinge using frozen swKn weights
	val iTh = ctx.slotPos[thK]
	val iSh = ctx.slotPos[shK]
	val phiTh = x[layout.phiStart + iTh]
	val phiSh = x[layout.phiStart + iSh]
	evalDriftForSlot(ctx, iTh, ctx.bL, mL, x, ctx.cxAnk)
	evalDriftForSlot(ctx, iSh, ctx.bL, mL, x, ctx.czAnk)
	val swKnSide = ctx.swKn[sideI]
	val invSigZSide = ctx.invSigR6z[sideI]
	val invSigTwSide = ctx.invSigR6tw[sideI]
	val r6yOff = ptr
	val r6zOff = ptr + mL
	val r6twOff = ptr + 2 * mL
	val inv045 = 1.0 / 0.45
	for (m in 0 until mL) {
		val ro = m * 9
		val wo = m * 3
		val swK = swKnSide[m]
		val aTh = phiTh - ctx.cxAnk[m]
		val cTh = cos(aTh)
		val sTh = sin(aTh)
		val aSh = phiSh - ctx.czAnk[m]
		val cSh = cos(aSh)
		val sSh = sin(aSh)
		val dwx = (cTh * wThRaw[wo] + sTh * wThRaw[wo + 2]) - (cSh * wShRaw[wo] + sSh * wShRaw[wo + 2])
		val dwy = wThRaw[wo + 1] - wShRaw[wo + 1]
		val dwz = (-sTh * wThRaw[wo] + cTh * wThRaw[wo + 2]) - (-sSh * wShRaw[wo] + cSh * wShRaw[wo + 2])
		outRes[r6yOff + m] = (dwx * rTh[ro + 1] + dwy * rTh[ro + 4] + dwz * rTh[ro + 7]) * swK * inv045
		outRes[r6zOff + m] = (dwx * rTh[ro + 2] + dwy * rTh[ro + 5] + dwz * rTh[ro + 8]) * swK * invSigZSide[m]
		outRes[r6twOff + m] = if (coresets.lowerT[m] < ctx.firstSpliceBreakMap) {
			(rTh[ro + 0] * rSh[ro + 2] + rTh[ro + 3] * rSh[ro + 5] + rTh[ro + 6] * rSh[ro + 8]) * swK * invSigTwSide[m]
		} else {
			0.0
		}
	}
	ptr += 3 * mL

	// Optional 8T / 11T Foot Ankle Hinge using frozen swAnk weights
	if (hasFoot) {
		val rFt = ctx.rWL[ftK]
		val wFtRaw = coresets.wLower[ftK]
		if (rFt != null && wFtRaw != null) {
			val iFt = ctx.slotPos[ftK]
			val phiFt = x[layout.phiStart + iFt]
			evalDriftForSlot(ctx, iFt, ctx.bL, mL, x, ctx.yxAnk)
			val swAnkSide = ctx.swAnk[sideI]
			val fyOff = ptr
			val fzOff = ptr + mL
			val ftwOff = ptr + 2 * mL
			val inv065 = 1.0 / 0.65
			val inv040 = 1.0 / 0.40
			for (m in 0 until mL) {
				val ro = m * 9
				val wo = m * 3
				val swA = swAnkSide[m]
				val aSh = phiSh - ctx.czAnk[m]
				val cSh = cos(aSh)
				val sSh = sin(aSh)
				val aFt = phiFt - ctx.yxAnk[m]
				val cFt = cos(aFt)
				val sFt = sin(aFt)
				val dwx = (cSh * wShRaw[wo] + sSh * wShRaw[wo + 2]) - (cFt * wFtRaw[wo] + sFt * wFtRaw[wo + 2])
				val dwy = wShRaw[wo + 1] - wFtRaw[wo + 1]
				val dwz = (-sSh * wShRaw[wo] + cSh * wShRaw[wo + 2]) - (-sFt * wFtRaw[wo] + cFt * wFtRaw[wo + 2])
				outRes[fyOff + m] = (dwx * rSh[ro + 1] + dwy * rSh[ro + 4] + dwz * rSh[ro + 7]) * swA * inv065
				outRes[fzOff + m] = (dwx * rSh[ro + 2] + dwy * rSh[ro + 5] + dwz * rSh[ro + 8]) * swA * inv065
				outRes[ftwOff + m] = (rSh[ro + 0] * rFt[ro + 2] + rSh[ro + 3] * rFt[ro + 5] + rSh[ro + 6] * rFt[ro + 8]) * swA * inv040
			}
		} else {
			outRes.fill(0.0, ptr, ptr + 3 * mL)
		}
		ptr += 3 * mL
	}
	return ptr
}

internal fun UnifiedCalibrationSolver.evalArmResiduals(
	ctx: MapSolveContext,
	x: DoubleArray,
	lHead: Double,
	lNeck: Double,
	wSh: Double,
	dSh: Double,
	lUa: Double,
	lLa: Double,
	dataWeights: DoubleArray?,
	outRes: DoubleArray,
) {
	val layout = ctx.layout
	val rLayout = ctx.rLayout
	val iCh = ctx.slotPos[SLOT_CHEST]
	if (iCh < 0) {
		outRes.fill(0.0, rLayout.r4Start, rLayout.r4Start + rLayout.r4Len)
		return
	}
	val dEffCtrl = sqrt(
		(lLa + ctx.config.handOffsetZ) *
			(lLa + ctx.config.handOffsetZ) +
			ctx.config.handOffsetY *
			ctx.config.handOffsetY,
	)
	val phiCh = x[layout.phiStart + iCh]
	val iHpA = ctx.slotPos[SLOT_HIP]
	val iWaA = ctx.slotPos[SLOT_WAIST]
	val w6tA = x[layout.idxW6t]
	val kSta = if (layout.idxArmKsta >= 0) x[layout.idxArmKsta] else 1.0
	val phiHpA = if (iHpA >= 0) x[layout.phiStart + iHpA] else 0.0
	val phiWaA = if (iWaA >= 0) x[layout.phiStart + iWaA] else 0.0
	var ptr = rLayout.r4Start
	for (aIdx in ctx.activeArms.indices) {
		val ad = ctx.activeArms[aIdx]
		val ma = ad.m
		val iUa = ctx.slotPos[ad.slot]
		if (iUa < 0) {
			outRes.fill(0.0, ptr, ptr + 3 * ma)
			ptr += 3 * ma
			continue
		}
		val dEff = if (ad.usesWristPos) lLa else dEffCtrl
		val invSigDist = ctx.invSigArmDist[aIdx]
		val invSigOrth = ctx.invSigArmOrth[aIdx]
		val invSigFwd = ctx.invSigArmFwd[aIdx]
		val phiUa = x[layout.phiStart + iUa]
		evalDriftForSlot(ctx, iCh, ctx.bArms[aIdx], ma, x, ctx.dpsiArmCh)
		evalDriftForSlot(ctx, iUa, ctx.bArms[aIdx], ma, x, ctx.dpsiArmUa)
		val useCs = ad.hasRtHip && ad.rtHip != null && iHpA >= 0
		val useWaCs = useCs && layout.hasWaist && ad.hasRtWa && ad.rtWa != null && iWaA >= 0
		if (useCs) {
			evalDriftForSlot(ctx, iHpA, ctx.bArms[aIdx], ma, x, ctx.dpsiArmHp)
			if (useWaCs) {
				evalDriftForSlot(ctx, iWaA, ctx.bArms[aIdx], ma, x, ctx.dpsiArmWa)
			}
		}
		val swArm = ctx.sqrtWArms[aIdx]
		val wBendArm = ctx.wBendArms[aIdx]
		val r4aOff = ptr
		val r4bOrthOff = ptr + ma
		val r4bFwdOff = ptr + 2 * ma
		val halfWSh = 0.5 * ad.sign * wSh
		for (m in 0 until ma) {
			IkMath.mat3Mul(ad.rtCh, m * 9, ctx.rRight, iCh * 9, ctx.mTmp1, 0)
			IkMath.rotYMat3(phiCh - ctx.dpsiArmCh[m], ctx.ryTmp, 0)
			IkMath.mat3Mul(ctx.ryTmp, 0, ctx.mTmp1, 0, ctx.mTmp2, 0) // R_ch_a
			evalCurvedSpineArmShoulderInto(
				ctx = ctx,
				ad = ad,
				m = m,
				useCs = useCs,
				useWaCs = useWaCs,
				iHp = iHpA,
				iWa = iWaA,
				phiHp = phiHpA,
				phiWa = phiWaA,
				w6t = w6tA,
				lHead = lHead,
				lNeck = lNeck,
				halfWSh = halfWSh,
				dSh = dSh,
				rChIn = ctx.mTmp2,
				outPSh3 = ctx.armPShOut,
				outUcy3 = ctx.armUcyOut,
			)

			IkMath.mat3Mul(ad.rtUa, m * 9, ctx.rRight, iUa * 9, ctx.mTmp1, 0)
			IkMath.rotYMat3(phiUa - ctx.dpsiArmUa[m], ctx.ryTmp, 0)
			IkMath.mat3Mul(ctx.ryTmp, 0, ctx.mTmp1, 0, ctx.rUaArmTmp, 0) // R_ua_a
			applyArmKstaLagInto(ctx.rUaArmTmp, ctx.armUcyOut, kSta, ctx.armUaOut)

			val pelx = ctx.armPShOut[0] - lUa * ctx.armUaOut[0]
			val pely = ctx.armPShOut[1] - lUa * ctx.armUaOut[1]
			val pelz = ctx.armPShOut[2] - lUa * ctx.armUaOut[2]
			val vfx = ad.pHand[m * 3 + 0] - pelx
			val vfy = ad.pHand[m * 3 + 1] - pely
			val vfz = ad.pHand[m * 3 + 2] - pelz
			val faD = sqrt(vfx * vfx + vfy * vfy + vfz * vfz)
			outRes[r4aOff + m] = (faD - dEff) * (swArm[m] * invSigDist)
			val invFa = 1.0 / (faD + 1e-9)
			val fhx = vfx * invFa
			val fhy = vfy * invFa
			val fhz = vfz * invFa
			val wb = wBendArm[m]
			outRes[r4bOrthOff + m] = (ctx.rUaArmTmp[0] * fhx + ctx.rUaArmTmp[3] * fhy + ctx.rUaArmTmp[6] * fhz) * (wb * invSigOrth)
			val fwdDot = (-ctx.rUaArmTmp[2]) * fhx + (-ctx.rUaArmTmp[5]) * fhy + (-ctx.rUaArmTmp[8]) * fhz
			outRes[r4bFwdOff + m] = max(0.0, -fwdDot) * (wb * invSigFwd)
		}
		ptr += 3 * ma
	}
	if (dataWeights != null) {
		for (i in rLayout.r4Start until rLayout.r4Start + rLayout.r4Len) outRes[i] *= dataWeights[i]
	}
}

internal fun UnifiedCalibrationSolver.evalSvfResiduals(
	ctx: MapSolveContext,
	x: DoubleArray,
	lHead: Double,
	lNeck: Double,
	wHip: Double,
	dataWeights: DoubleArray?,
	outRes: DoubleArray,
	stageMode: Int = STAGE_ALL,
) {
	val layout = ctx.layout
	val rLayout = ctx.rLayout
	val coresets = ctx.coresets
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
	if (stageMode != STAGE_ARM || layout.hasHmdArmSvfEdge) {
		for (m in 0 until mS) {
			IkMath.mat3MulVec(coresets.kHmdSvf, m * 9, 0.0, -lNeck, lHead, ctx.v3Tmp, 0)
			ctx.aHmdNeckS[m * 3 + 0] = coresets.aHmdSvf[m * 3 + 0] + ctx.v3Tmp[0]
			ctx.aHmdNeckS[m * 3 + 1] = coresets.aHmdSvf[m * 3 + 1] + ctx.v3Tmp[1]
			ctx.aHmdNeckS[m * 3 + 2] = coresets.aHmdSvf[m * 3 + 2] + ctx.v3Tmp[2]
		}
	}

	var ptr = rLayout.r5Start
	var uPtr = layout.uEdgesStart
	var uHpLthX = 0.0
	var uHpRthX = 0.0
	for (e in layout.svfEdges.indices) {
		val (pK, cK) = layout.svfEdges[e]
		val isArmEdge = layout.svfEdgeIsArm[e]
		val skipEdge = (stageMode == STAGE_BODY && isArmEdge) || (stageMode == STAGE_ARM && !isArmEdge)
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
			if (!skipEdge) {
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

		if (pK == SLOT_HMD) {
			for (m in 0 until mS) {
				val ao = m * 3
				val ko = m * 9
				val cr0 = aC[ao + 0] + ktC[ko + 0] * ucT0 + ktC[ko + 1] * ucT1 + ktC[ko + 2] * ucT2
				val cr1 = aC[ao + 1] + ktC[ko + 3] * ucT0 + ktC[ko + 4] * ucT1 + ktC[ko + 5] * ucT2
				val cr2 = aC[ao + 2] + ktC[ko + 6] * ucT0 + ktC[ko + 7] * ucT1 + ktC[ko + 8] * ucT2
				val cc = cCos[m]
				val cs = cSin[m]
				val ajc0 = cc * cr0 + cs * cr2
				val ajc2 = -cs * cr0 + cc * cr2
				val w = ctx.swS[m]
				outRes[ptr++] = (ctx.aHmdNeckS[ao + 0] - ajc0) * w
				outRes[ptr++] = (ctx.aHmdNeckS[ao + 1] - cr1) * w
				outRes[ptr++] = (ctx.aHmdNeckS[ao + 2] - ajc2) * w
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
				val ajp0 = pc * pr0 + ps * pr2
				val ajp2 = -ps * pr0 + pc * pr2

				val cr0 = aC[ao + 0] + ktC[ko + 0] * ucT0 + ktC[ko + 1] * ucT1 + ktC[ko + 2] * ucT2
				val cr1 = aC[ao + 1] + ktC[ko + 3] * ucT0 + ktC[ko + 4] * ucT1 + ktC[ko + 5] * ucT2
				val cr2 = aC[ao + 2] + ktC[ko + 6] * ucT0 + ktC[ko + 7] * ucT1 + ktC[ko + 8] * ucT2
				val cc = cCos[m]
				val cs = cSin[m]
				val ajc0 = cc * cr0 + cs * cr2
				val ajc2 = -cs * cr0 + cc * cr2

				val w = ctx.swS[m]
				outRes[ptr++] = (ajp0 - ajc0) * w
				outRes[ptr++] = (pr1 - cr1) * w
				outRes[ptr++] = (ajp2 - ajc2) * w
			}
		}
	}
	if (ctx.hasHipWidthR5) {
		outRes[ptr++] = if (stageMode == STAGE_ARM) 0.0 else ((uHpRthX - uHpLthX) - wHip) / 0.10
	}
	if (dataWeights != null) {
		for (i in rLayout.r5Start until rLayout.r5Start + rLayout.r5Len) outRes[i] *= dataWeights[i]
	}
}

internal fun UnifiedCalibrationSolver.evalTorsoPriorBlock(
	ctx: MapSolveContext,
	x: DoubleArray,
	refreshTorsoRwl: Boolean,
	startPtr: Int,
	outRes: DoubleArray,
): Int {
	val nTorsoTwist = ctx.nTorsoTwistPairs
	val hasSagRoll = ctx.hasChestSagRoll
	val nCopl = ctx.nSpineCoplSlots
	if (nTorsoTwist == 0 && !hasSagRoll && nCopl == 0) return startPtr
	val layout = ctx.layout
	val coresets = ctx.coresets
	val mL = ctx.mL
	if (refreshTorsoRwl && mL > 0) {
		val torsoSlots = intArrayOf(SLOT_CHEST, SLOT_WAIST, SLOT_HIP)
		for (sl in torsoSlots) {
			val i = ctx.slotPos[sl]
			if (i < 0) continue
			val dst = ctx.rWL[sl] ?: continue
			val rt = coresets.rtLower[sl] ?: continue
			evalDriftForSlot(ctx, i, ctx.bL, mL, x, ctx.dpsiLBuf)
			val phi = x[layout.phiStart + i]
			val rrOff = i * 9
			for (m in 0 until mL) {
				IkMath.mat3Mul(rt, m * 9, ctx.rRight, rrOff, ctx.mTmp1, 0)
				IkMath.rotYMat3(phi - ctx.dpsiLBuf[m], ctx.ryTmp, 0)
				IkMath.mat3Mul(ctx.ryTmp, 0, ctx.mTmp1, 0, dst, m * 9)
			}
		}
	}

	var ptr = startPtr
	val rCh = ctx.rWL[SLOT_CHEST]
	val rHp = ctx.rWL[SLOT_HIP]
	val rWa = if (layout.hasWaist) ctx.rWL[SLOT_WAIST] else null

	// Non-redescending L2 anatomical spine axial-twist prior (strictly in H_prior, never in H_data)
	if (nTorsoTwist > 0) {
		if (rCh != null && rHp != null) {
			val twScale = (1.0 / 0.48) * ctx.twistNormInv
			if (nTorsoTwist == 2 && rWa != null) {
				for (m in 0 until mL) {
					val ro = m * 9
					val sinTw = rCh[ro + 0] * rWa[ro + 2] + rCh[ro + 3] * rWa[ro + 5] + rCh[ro + 6] * rWa[ro + 8]
					val cosTw = rCh[ro + 0] * rWa[ro + 0] + rCh[ro + 3] * rWa[ro + 3] + rCh[ro + 6] * rWa[ro + 6]
					val twChWa = if (sinTw * sinTw + cosTw * cosTw > 1e-12) atan2(sinTw, cosTw) else 0.0
					outRes[ptr++] = twChWa * (ctx.sqrtLowerW[m] * twScale)
				}
				for (m in 0 until mL) {
					val ro = m * 9
					val sinTw = rWa[ro + 0] * rHp[ro + 2] + rWa[ro + 3] * rHp[ro + 5] + rWa[ro + 6] * rHp[ro + 8]
					val cosTw = rWa[ro + 0] * rHp[ro + 0] + rWa[ro + 3] * rHp[ro + 3] + rWa[ro + 6] * rHp[ro + 6]
					val twWaHp = if (sinTw * sinTw + cosTw * cosTw > 1e-12) atan2(sinTw, cosTw) else 0.0
					outRes[ptr++] = twWaHp * (ctx.sqrtLowerW[m] * twScale)
				}
			} else {
				for (m in 0 until mL) {
					val ro = m * 9
					val sinTw = rCh[ro + 0] * rHp[ro + 2] + rCh[ro + 3] * rHp[ro + 5] + rCh[ro + 6] * rHp[ro + 8]
					val cosTw = rCh[ro + 0] * rHp[ro + 0] + rCh[ro + 3] * rHp[ro + 3] + rCh[ro + 6] * rHp[ro + 6]
					val twChHp = if (sinTw * sinTw + cosTw * cosTw > 1e-12) atan2(sinTw, cosTw) else 0.0
					outRes[ptr++] = twChHp * (ctx.sqrtLowerW[m] * twScale)
				}
			}
		} else {
			val nZero = nTorsoTwist * mL
			outRes.fill(0.0, ptr, ptr + nZero)
			ptr += nZero
		}
	}

	// Non-redescending spine sagittal-roll & coplanarity regularizer (strictly in H_prior, never in H_data)
	val rtCh0 = if (hasSagRoll || nCopl > 0) coresets.rtLower[SLOT_CHEST] else null
	if (hasSagRoll) {
		if (rCh != null && rtCh0 != null) {
			val sagScale = (1.0 / 0.065) * ctx.sagRollNormInv
			for (m in 0 until mL) {
				val ro = m * 9
				val c0 = rtCh0[ro + 4].coerceIn(-1.0, 1.0)
				val sinT0 = sqrt(max(0.0, 1.0 - c0 * c0))
				val gate = ((sinT0 - 0.18) / 0.18).coerceIn(0.0, 1.0)
				outRes[ptr++] = rCh[ro + 3] * (ctx.sqrtLowerW[m] * gate * sagScale)
			}
		} else {
			outRes.fill(0.0, ptr, ptr + mL)
			ptr += mL
		}
	}
	if (nCopl > 0) {
		val iCh = ctx.slotPos[SLOT_CHEST]
		if (iCh >= 0 && rtCh0 != null) {
			val invCoplSig = ctx.invCoplSig
			val phiCh = x[layout.phiStart + iCh]
			evalDriftForSlot(ctx, iCh, ctx.bL, mL, x, ctx.yxAnk)
			for (si in 0 until 2) {
				val sl = if (si == 0) SLOT_HIP else SLOT_WAIST
				val iSl = ctx.slotPos[sl]
				val activeSlot = if (si == 0) {
					iSl >= 0 && coresets.rtLower[SLOT_HIP] != null
				} else {
					layout.hasWaist && iSl >= 0 && coresets.rtLower[SLOT_WAIST] != null
				}
				if (!activeSlot) continue
				val rtSl0 = coresets.rtLower[sl]
				if (rtSl0 == null) {
					outRes.fill(0.0, ptr, ptr + 2 * mL)
					ptr += 2 * mL
					continue
				}
				val phiSl = x[layout.phiStart + iSl]
				evalDriftForSlot(ctx, iSl, ctx.bL, mL, x, ctx.yzAnk)
				val coplSc = invCoplSig * ctx.coplNormInv[si]
				// Evaluate spine coplanarity on pure slouchXZ-free R_y(phi - dpsi) * R_tilde(t) * e_y
				// to prevent standing pitch/roll slouchXZ from aliasing dz / sin(theta) into phi_HIP.
				for (m in 0 until mL) {
					val ro = m * 9
					val cCh0 = rtCh0[ro + 4].coerceIn(-1.0, 1.0)
					val sinCh0 = sqrt(max(0.0, 1.0 - cCh0 * cCh0))
					val cSl0 = rtSl0[ro + 4].coerceIn(-1.0, 1.0)
					val sinSl0 = sqrt(max(0.0, 1.0 - cSl0 * cSl0))
					val wCh = ((sinCh0 - 0.34) / 0.14).coerceIn(0.0, 1.0)
					val wSl = ((sinSl0 - 0.18) / 0.16).coerceIn(0.0, 1.0)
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
						val uxCh = (cCh * uCh0x + sCh * uCh0z) / sinCh
						val uzCh = (-sCh * uCh0x + cCh * uCh0z) / sinCh
						val aSl = phiSl - ctx.yzAnk[m]
						val cSl = cos(aSl)
						val sSl = sin(aSl)
						val uxSl = (cSl * uSl0x + sSl * uSl0z) / sinSl
						val uzSl = (-sSl * uSl0x + cSl * uSl0z) / sinSl
						val sc = ctx.sqrtLowerW[m] * wCh * wSl * coplSc
						outRes[ptr++] = (uxSl - uxCh) * sc
						outRes[ptr++] = (uzSl - uzCh) * sc
					}
				}
			}
		} else {
			val nExtra = nCopl * 2 * mL
			outRes.fill(0.0, ptr, ptr + nExtra)
			ptr += nExtra
		}
	}
	return ptr
}

internal fun UnifiedCalibrationSolver.evalBonePriorResiduals(
	ctx: MapSolveContext,
	b: DoubleArray,
	startPtr: Int,
	outRes: DoubleArray,
	stageMode: Int = STAGE_ALL,
): Int {
	val layout = ctx.layout
	var ptr = startPtr
	val lHead = b[0]
	val lNeck = b[1]
	val lSp = b[2]
	val dSpl = b[3]
	val lHip = b[4]
	val wHip = b[5]
	val lTh = b[6]
	val lTi = b[7]
	val hAnk = b[8]
	val wSh = b[9]
	val dSh = b[10]
	val lUa = b[11]
	val lLa = b[12]
	val hEst = max(0.80, lNeck + lSp + lHip + lTh + lTi + hAnk)
	val sigDSpl = if (layout.hasWaist) 0.018 else 0.005
	val bf = ctx.fixedBonesRef
	val rawHeadInit = ctx.config.initialBoneLengthsM.getOrElse(BONE_HEAD) { 0.10 }
	val lHeadRef = (if (rawHeadInit.isFinite()) rawHeadInit else 0.10).coerceIn(0.02, 0.25)
	val sigHead = if (ctx.config.priorStatus == PhysicsProportionsCalibrator.ProportionsStatus.CALIBRATED) 0.020 else 0.08
	if (ctx.config.fixedBoneLengths && bf != null && ctx.useCalibratedFixedRatios) {
		val hFix = ctx.fixedHeightRef
		if (stageMode == STAGE_ARM) {
			outRes.fill(0.0, ptr, ptr + 11)
			ptr += 11
		} else {
			outRes[ptr++] = (hEst - hFix) / 0.45
			outRes[ptr++] = (lHead - lHeadRef) / sigHead
			outRes[ptr++] = (lNeck / hEst - bf[1] / hFix) / 0.015
			outRes[ptr++] = (lSp / hEst - bf[2] / hFix) / 0.042
			outRes[ptr++] = (dSpl - bf[3]) / sigDSpl
			outRes[ptr++] = (lHip / hEst - bf[4] / hFix) / 0.006
			outRes[ptr++] = (wHip / hEst - bf[5] / hFix) / 0.0095
			outRes[ptr++] = (lTh / hEst - bf[6] / hFix) / 0.028
			outRes[ptr++] = (lTi / hEst - bf[7] / hFix) / 0.028
			outRes[ptr++] = (hAnk / hEst - bf[8] / hFix) / 0.008
			outRes[ptr++] = (lTi / max(lTh, 0.15) - bf[7] / max(bf[6], 0.15)) / 0.060
		}
		if (stageMode == STAGE_BODY) {
			outRes.fill(0.0, ptr, ptr + 4)
			return ptr + 4
		}
		outRes[ptr++] = if (ctx.calibratedWShM.isFinite()) {
			(wSh - ctx.calibratedWShM) / 0.002
		} else {
			(wSh / hEst - bf[9] / hFix) / 0.015
		}
		outRes[ptr++] = (dSh / hEst - bf[10] / hFix) / 0.032
		outRes[ptr++] = (lUa / hEst - bf[11] / hFix) / 0.024
		outRes[ptr++] = (lLa / hEst - bf[12] / hFix) / 0.024
		return ptr
	}
	if (stageMode == STAGE_ARM) {
		outRes.fill(0.0, ptr, ptr + 11)
		ptr += 11
	} else {
		outRes[ptr++] = (hEst - 1.62) / 0.45
		outRes[ptr++] = (lHead - lHeadRef) / sigHead
		outRes[ptr++] = (lNeck / hEst - 0.055) / 0.015
		outRes[ptr++] = (lSp / hEst - 0.352) / 0.042
		outRes[ptr++] = dSpl / sigDSpl
		outRes[ptr++] = (lHip / hEst - 0.025) / 0.006
		outRes[ptr++] = (wHip / hEst - 0.1646) / 0.0095
		outRes[ptr++] = (lTh / hEst - 0.260) / 0.028
		outRes[ptr++] = (lTi / hEst - 0.260) / 0.028
		outRes[ptr++] = (hAnk / hEst - 0.0385) / 0.008
		outRes[ptr++] = (lTi / max(lTh, 0.15) - 1.00) / 0.060
	}
	if (stageMode == STAGE_BODY) {
		outRes.fill(0.0, ptr, ptr + 4)
		return ptr + 4
	}
	outRes[ptr++] = if (ctx.calibratedWShM.isFinite()) {
		(wSh - ctx.calibratedWShM) / 0.002
	} else {
		(wSh / hEst - 0.220) / 0.015
	}
	outRes[ptr++] = (dSh / hEst - 0.055) / 0.032
	outRes[ptr++] = (lUa / hEst - 0.195) / 0.024
	outRes[ptr++] = (lLa / hEst - 0.180) / 0.024
	return ptr
}

internal fun UnifiedCalibrationSolver.evalPriorResiduals(
	ctx: MapSolveContext,
	x: DoubleArray,
	b: DoubleArray,
	refreshTorsoRwl: Boolean,
	outRes: DoubleArray,
	stageMode: Int = STAGE_ALL,
) {
	val layout = ctx.layout
	val lNeck = b[1]
	val lSp = b[2]
	val lHip = b[4]
	val wHip = b[5]
	val lTh = b[6]
	val lTi = b[7]
	val hAnk = b[8]
	val wSh = b[9]
	val yFloor = x[layout.idxFloor]
	val psi0 = x[layout.idxPsi0]
	val w6t = x[layout.idxW6t]

	var ptr = ctx.nData
	if (ctx.solveBones) {
		ptr = evalBonePriorResiduals(ctx, b, ptr, outRes, stageMode)
	}

	// Floor-free primary solve: ultra-weak stabilizer centered strictly on kinematic yRefKin
	// (100% invariant to yFloorHint; zero non-convex pull-to-zero mixture or fold bifurcations).
	if (stageMode == STAGE_ARM) {
		outRes[ptr++] = 0.0
		outRes[ptr++] = 0.0
		outRes[ptr++] = 0.0
	} else {
		outRes[ptr++] = (yFloor - ctx.yRefKin) / 3.0
		val psi0Sigma = 1.50
		outRes[ptr++] = IkMath.wrapRad(psi0 - ctx.s1Init.psiBody0) / psi0Sigma
		outRes[ptr++] = (w6t - 0.68) / 0.045
	}

	// Stance yaw & tilt priors + weak phi anchor
	for (i in 0 until ctx.k) {
		val slot = ctx.activeSlots[i]
		val isArm = slot == SLOT_L_UA || slot == SLOT_R_UA
		val active = stageMode == STAGE_ALL || (stageMode == STAGE_ARM) == isArm
		outRes[ptr++] = if (active) IkMath.wrapRad(x[layout.dyStart + i]) / ctx.sigDyArr[i] else 0.0
	}
	for (i in 0 until ctx.k) {
		val slot = ctx.activeSlots[i]
		val isArm = slot == SLOT_L_UA || slot == SLOT_R_UA
		val active = stageMode == STAGE_ALL || (stageMode == STAGE_ARM) == isArm
		if (active) {
			outRes[ptr++] = x[layout.dxzStart + 2 * i] / ctx.sigDxArr[i]
			outRes[ptr++] = x[layout.dxzStart + 2 * i + 1] / ctx.sigDzArr[i]
		} else {
			outRes[ptr++] = 0.0
			outRes[ptr++] = 0.0
		}
	}
	for (i in 0 until ctx.k) {
		val slot = ctx.activeSlots[i]
		val isArm = slot == SLOT_L_UA || slot == SLOT_R_UA
		val active = stageMode == STAGE_ALL || (stageMode == STAGE_ARM) == isArm
		outRes[ptr++] = if (active) {
			IkMath.wrapRad(x[layout.phiStart + i] - ctx.s1Init.phiInit[slot]) / 2.5
		} else {
			0.0
		}
	}

	// Strap offset priors (pull toward uEdgePrior: uNomPriors or anatomical cold prior, never zero)
	val invUx = 1.0 / 0.07
	val invUy = 1.0 / 0.20
	val invUz = 1.0 / 0.09
	val uEdgePrior = ctx.uEdgePrior
	var uIdx = layout.uEdgesStart
	var uOff = 0
	for (e in layout.svfEdges.indices) {
		val pK = layout.svfEdges[e].first
		val active = stageMode == STAGE_ALL || (stageMode == STAGE_ARM) == layout.svfEdgeIsArm[e]
		if (pK != SLOT_HMD) {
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

	// R8: Physical MEMS yaw-drift prior: weak constant turn-on bias rate + tight 2nd-diff curvature
	// (emits exactly nKnots - 1 = nFreeK full-rank residuals per drift slot, preserving splice breaks).
	if (layout.enableDrift && ctx.nFreeK > 0) {
		val nKnots = layout.nKnots
		val nSeg = nKnots - 1
		val knotT = layout.knotT
		val driftDt = ctx.driftKnotDt
		val isBrk = ctx.driftIsBreak
		val invSigBias = ctx.driftInvSigBias
		val invQBi = ctx.driftInvQBi
		val invSigJump = ctx.driftInvSigJump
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
				if (isBrk[j]) {
					outRes[ptr++] = (ctx.fullDriftC[j + 1] - ctx.fullDriftC[j]) * invSigJump
					j++
				} else {
					val segStart = j
					while (j < nSeg && !isBrk[j]) j++
					val segEnd = j
					val segDur = max(knotT[segEnd] - knotT[segStart], 1.0)
					val zRate = ((ctx.fullDriftC[segEnd] - ctx.fullDriftC[segStart]) / segDur) * invSigBias
					outRes[ptr++] = if (ctx.r8UsePseudoHuber || (isArmDrift && ctx.r8ArmUsePseudoHuber)) {
						pseudoHuberResidual(zRate, ctx.r8PseudoHuberD)
					} else {
						studentT1Residual(zRate, 1.0)
					}
					for (kSeg in segStart until segEnd - 1) {
						val rCur = (ctx.fullDriftC[kSeg + 1] - ctx.fullDriftC[kSeg]) / driftDt[kSeg]
						val rNext = (ctx.fullDriftC[kSeg + 2] - ctx.fullDriftC[kSeg + 1]) / driftDt[kSeg + 1]
						val dtMid = max(0.5 * (driftDt[kSeg] + driftDt[kSeg + 1]), 1.0)
						outRes[ptr++] = (rNext - rCur) * invQBi / sqrt(dtMid)
					}
				}
			}
		}
	}

	if (layout.idxArmKsta >= 0) {
		outRes[ptr++] = if (stageMode != STAGE_BODY) {
			(x[layout.idxArmKsta] - ARM_KSTA_PRIOR_MU) / ARM_KSTA_PRIOR_SIG
		} else {
			0.0
		}
	}

	if (stageMode == STAGE_ARM) {
		outRes.fill(0.0, ptr, ctx.nTot)
		return
	}

	// Continuous torso and leg standing-yaw coherence priors in fixedBoneLengths Auto-Mount
	for (pair in ctx.torsoDyCohPairs) {
		outRes[ptr++] = IkMath.wrapRad(x[layout.dyStart + pair[0]] - x[layout.dyStart + pair[1]]) / 0.12
	}
	if (ctx.legDyCohSlots.isNotEmpty()) {
		val iHpCoh = ctx.slotPos[SLOT_HIP]
		val dyHp = if (iHpCoh >= 0) x[layout.dyStart + iHpCoh] else 0.0
		for (iLeg in ctx.legDyCohSlots) {
			outRes[ptr++] = IkMath.wrapRad(x[layout.dyStart + iLeg] - dyHp) / 0.15
		}
	}
	evalTorsoPriorBlock(ctx, x, refreshTorsoRwl, ptr, outRes)
}

internal fun UnifiedCalibrationSolver.evalResiduals(
	ctx: MapSolveContext,
	x: DoubleArray,
	dataWeights: DoubleArray?,
	chainMask: Int,
	outRes: DoubleArray,
	stageMode: Int = STAGE_ALL,
) {
	val layout = ctx.layout
	val rLayout = ctx.rLayout
	val b = if (ctx.solveBones) x else ctx.bonesFixedVec!!
	val effMask = when (stageMode) {
		STAGE_BODY -> {
			if ((chainMask and BIT_R4) != 0 && rLayout.r4Len > 0) {
				outRes.fill(0.0, rLayout.r4Start, rLayout.r4Start + rLayout.r4Len)
			}
			chainMask and BIT_R4.inv()
		}

		STAGE_ARM -> {
			if ((chainMask and BIT_R1) != 0 && rLayout.r1Len > 0) {
				outRes.fill(0.0, rLayout.r1Start, rLayout.r1Start + rLayout.r1Len)
			}
			if ((chainMask and BIT_R236) != 0 && rLayout.r236Len > 0) {
				outRes.fill(0.0, rLayout.r236Start, rLayout.r236Start + rLayout.r236Len)
			}
			chainMask and (BIT_R4 or BIT_R5 or BIT_PRIOR)
		}

		else -> chainMask
	}
	val needRRightForTorsoPrior = stageMode != STAGE_ARM &&
		(effMask and BIT_PRIOR) != 0 &&
		(ctx.nTorsoTwistPairs > 0 || ctx.hasChestSagRoll || ctx.nSpineCoplSlots > 0) &&
		((effMask and BIT_R236) == 0 || rLayout.r236Len == 0)
	if ((effMask and (BIT_R236 or BIT_R4 or BIT_R5)) != 0 || needRRightForTorsoPrior) {
		computeSlotRRight(ctx, x)
	}
	if ((effMask and BIT_R1) != 0 && rLayout.r1Len > 0) {
		evalHeadResiduals(ctx, b[0], b[1], dataWeights, outRes)
	}
	if ((effMask and BIT_R236) != 0 && rLayout.r236Len > 0) {
		evalTorsoLegKinematicsResiduals(
			ctx = ctx,
			x = x,
			lHead = b[0],
			lNeck = b[1],
			lSp = b[2],
			dSpl = b[3],
			lHip = b[4],
			wHip = b[5],
			lTh = b[6],
			lTi = b[7],
			hAnk = b[8],
			yFloor = x[layout.idxFloor],
			w6t = x[layout.idxW6t],
			dataWeights = dataWeights,
			outRes = outRes,
		)
	}
	if ((effMask and BIT_R4) != 0 && rLayout.r4Len > 0) {
		evalArmResiduals(ctx, x, b[0], b[1], b[9], b[10], b[11], b[12], dataWeights, outRes)
	}
	if ((effMask and BIT_R5) != 0 && rLayout.r5Len > 0) {
		evalSvfResiduals(ctx, x, b[0], b[1], b[5], dataWeights, outRes, stageMode)
	}
	if ((effMask and BIT_PRIOR) != 0) {
		evalPriorResiduals(ctx, x, b, refreshTorsoRwl = needRRightForTorsoPrior, outRes = outRes, stageMode = stageMode)
	}
}

internal fun UnifiedCalibrationSolver.evalMapObjective(r: DoubleArray, nTot: Int, huberK: Double): Double {
	var cost = 0.0
	if (huberK > 0.0) {
		val k2 = huberK * huberK
		for (i in 0 until nTot) {
			val v = r[i]
			val z = v * v
			cost += if (z <= k2) 0.5 * z else huberK * abs(v) - 0.5 * k2
		}
	} else {
		for (i in 0 until nTot) {
			val v = r[i]
			cost += 0.5 * v * v
		}
	}
	return cost
}

internal fun UnifiedCalibrationSolver.computeForwardJacobianAndNormalEq(
	ctx: MapSolveContext,
	x: DoubleArray,
	dataWeights: DoubleArray?,
	huberK: Double,
	stageMode: Int = STAGE_ALL,
) {
	val layout = ctx.layout
	val pDim = ctx.pDim
	val nTot = ctx.nTot
	val r0 = ctx.r0
	val rPert = ctx.rPert
	val wLoss = ctx.wLoss
	val jColMajor = ctx.jColMajor
	val blockStarts = ctx.blockStarts
	val blockLens = ctx.blockLens
	val blockBits = ctx.blockBits
	val stageBlockMask = when (stageMode) {
		STAGE_BODY -> BIT_R1 or BIT_R236 or BIT_R5 or BIT_PRIOR
		STAGE_ARM -> BIT_R4 or BIT_R5 or BIT_PRIOR
		else -> BIT_ALL
	}

	if (huberK > 0.0) {
		for (i in 0 until nTot) {
			val av = abs(r0[i])
			wLoss[i] = if (av <= huberK) 1.0 else huberK / av
		}
	} else {
		wLoss.fill(1.0)
	}

	// Block-sparse forward-difference Jacobian (bit-exact with paramMask and stageMode)
	for (j in 0 until pDim) {
		if ((stageMode == STAGE_BODY && layout.isArmParam[j]) ||
			(stageMode == STAGE_ARM && !layout.isArmParam[j])
		) {
			continue
		}
		val xj = x[j]
		val baseEps = if ((ctx.solveBones && j < 13) || j == layout.idxFloor) 1e-6 else 1e-5
		var hStep = baseEps * max(1.0, abs(xj))
		if (xj + hStep > ctx.ub[j]) hStep = -hStep
		val xNext = (xj + hStep).coerceIn(ctx.lb[j], ctx.ub[j])
		val actualH = xNext - xj
		val colOff = j * nTot
		val maskJ = layout.paramMask[j] and stageBlockMask
		if (abs(actualH) < 1e-12) {
			for (b in 0 until 5) {
				if ((maskJ and blockBits[b]) != 0 && blockLens[b] > 0) {
					jColMajor.fill(0.0, colOff + blockStarts[b], colOff + blockStarts[b] + blockLens[b])
				}
			}
			continue
		}
		x[j] = xNext
		evalResiduals(ctx, x, dataWeights, maskJ, rPert, stageMode)
		x[j] = xj
		val invH = 1.0 / actualH
		for (b in 0 until 5) {
			if ((maskJ and blockBits[b]) != 0) {
				val st = blockStarts[b]
				val en = st + blockLens[b]
				for (i in st until en) {
					jColMajor[colOff + i] = (rPert[i] - r0[i]) * invH
				}
			}
		}
	}

	// Accumulate H = J^T W J and g = J^T W r0 over active block intersections
	val hMat = ctx.hMat
	val gVec = ctx.gVec
	hMat.fill(0.0)
	gVec.fill(0.0)
	for (a in 0 until pDim) {
		if ((stageMode == STAGE_BODY && layout.isArmParam[a]) ||
			(stageMode == STAGE_ARM && !layout.isArmParam[a])
		) {
			continue
		}
		val maskA = layout.paramMask[a] and stageBlockMask
		val offA = a * nTot
		var ga = 0.0
		for (b in 0 until 5) {
			if ((maskA and blockBits[b]) != 0) {
				val st = blockStarts[b]
				val en = st + blockLens[b]
				for (i in st until en) ga += jColMajor[offA + i] * wLoss[i] * r0[i]
			}
		}
		gVec[a] = ga
		for (c in a until pDim) {
			if ((stageMode == STAGE_BODY && layout.isArmParam[c]) ||
				(stageMode == STAGE_ARM && !layout.isArmParam[c])
			) {
				continue
			}
			val shared = maskA and layout.paramMask[c]
			if (shared == 0) continue
			val offC = c * nTot
			var s = 0.0
			for (b in 0 until 5) {
				if ((shared and blockBits[b]) != 0) {
					val st = blockStarts[b]
					val en = st + blockLens[b]
					for (i in st until en) s += jColMajor[offA + i] * wLoss[i] * jColMajor[offC + i]
				}
			}
			hMat[a * pDim + c] = s
			hMat[c * pDim + a] = s
		}
	}
}

internal fun UnifiedCalibrationSolver.runBoxLm(
	ctx: MapSolveContext,
	xInit: DoubleArray,
	dataWeights: DoubleArray?,
	huberK: Double,
	maxIter: Int,
	ftol: Double,
	xtol: Double,
	stageMode: Int = STAGE_ALL,
): DoubleArray {
	val layout = ctx.layout
	val pDim = ctx.pDim
	val nTot = ctx.nTot
	val lb = ctx.lb
	val ub = ctx.ub
	val x = DoubleArray(pDim)
	for (j in 0 until pDim) {
		val frozenByStage = (stageMode == STAGE_BODY && layout.isArmParam[j]) ||
			(stageMode == STAGE_ARM && !layout.isArmParam[j])
		x[j] = if (frozenByStage) xInit[j] else xInit[j].coerceIn(lb[j], ub[j])
	}
	evalResiduals(ctx, x, dataWeights, BIT_ALL, ctx.r0, stageMode)
	var f0 = evalMapObjective(ctx.r0, nTot, huberK)
	var lam = 1e-3

	for (iter in 0 until maxIter) {
		ctx.config.pacer?.maybeYield(0L)
		ctx.totalLmIters++
		computeForwardJacobianAndNormalEq(ctx, x, dataWeights, huberK, stageMode)

		var maxProjGrad = 0.0
		for (j in 0 until pDim) {
			val frozenByStage = (stageMode == STAGE_BODY && layout.isArmParam[j]) ||
				(stageMode == STAGE_ARM && !layout.isArmParam[j])
			if (frozenByStage) {
				ctx.dScale[j] = 1.0
				ctx.fixedParam[j] = true
				continue
			}
			ctx.dScale[j] = max(1e-3, sqrt(max(0.0, ctx.hMat[j * pDim + j])))
			val atLb = x[j] <= lb[j] + 1e-12 && ctx.gVec[j] > 0.0
			val atUb = x[j] >= ub[j] - 1e-12 && ctx.gVec[j] < 0.0
			ctx.fixedParam[j] = atLb || atUb
			if (!ctx.fixedParam[j]) {
				val ag = abs(ctx.gVec[j])
				if (ag > maxProjGrad) maxProjGrad = ag
			}
		}
		if (maxProjGrad < 1e-9) break

		var accepted = false
		for (tryIdx in 0 until 14) {
			System.arraycopy(ctx.hMat, 0, ctx.aMat, 0, pDim * pDim)
			for (j in 0 until pDim) {
				if (ctx.fixedParam[j]) {
					for (c in 0 until pDim) {
						ctx.aMat[j * pDim + c] = 0.0
						ctx.aMat[c * pDim + j] = 0.0
					}
					ctx.aMat[j * pDim + j] = 1.0
					ctx.rhsVec[j] = 0.0
				} else {
					ctx.aMat[j * pDim + j] += lam * ctx.dScale[j] * ctx.dScale[j] + 1e-10
					ctx.rhsVec[j] = -ctx.gVec[j]
				}
			}
			val okChol = IkMath.solveSpdCholeskyInPlace(
				pDim,
				ctx.aMat,
				ctx.rhsVec,
				ctx.dxVec,
				ctx.lMat,
				regEps = 1e-12,
				strictSpd = true,
			)
			if (!okChol) {
				lam = min(1e8, max(lam * 10.0, 1e-4))
				continue
			}
			var maxStep = 0.0
			var maxX = 1.0
			for (j in 0 until pDim) {
				val xt = if (ctx.fixedParam[j]) x[j] else (x[j] + ctx.dxVec[j]).coerceIn(lb[j], ub[j])
				ctx.xTrial[j] = xt
				ctx.sStep[j] = xt - x[j]
				val asv = abs(ctx.sStep[j])
				if (asv > maxStep) maxStep = asv
				val axv = abs(x[j])
				if (axv > maxX) maxX = axv
			}
			if (maxStep < 1e-13) break

			evalResiduals(ctx, ctx.xTrial, dataWeights, BIT_ALL, ctx.rTrial, stageMode)
			val fTrial = evalMapObjective(ctx.rTrial, nTot, huberK)
			if (fTrial.isFinite() && fTrial < f0) {
				val actRed = f0 - fTrial
				var predLin = 0.0
				var predQuad = 0.0
				for (a in 0 until pDim) {
					predLin += ctx.gVec[a] * ctx.sStep[a]
					var hs = 0.0
					val aOff = a * pDim
					for (c in 0 until pDim) hs += ctx.hMat[aOff + c] * ctx.sStep[c]
					predQuad += ctx.sStep[a] * hs
				}
				val predRed = -(predLin + 0.5 * predQuad)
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
				if (actRed <= ftol * max(1.0, f0) && maxStep <= xtol * maxX) {
					return x
				}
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

internal fun UnifiedCalibrationSolver.runCauchyIrls(
	ctx: MapSolveContext,
	xStart: DoubleArray,
	nOuter: Int,
	stageMode: Int = STAGE_ALL,
	baseWIrls: DoubleArray? = null,
): IrlsResult {
	val layout = ctx.layout
	val rLayout = ctx.rLayout
	val rowActive = BooleanArray(ctx.nData)
	when (stageMode) {
		STAGE_ALL -> rowActive.fill(true)

		STAGE_BODY -> {
			if (rLayout.r4Start > 0) rowActive.fill(true, 0, rLayout.r4Start)
			var p5 = rLayout.r5Start
			for (e in layout.svfEdges.indices) {
				val next = p5 + ctx.mS * 3
				if (!layout.svfEdgeIsArm[e]) rowActive.fill(true, p5, next)
				p5 = next
			}
			if (ctx.hasHipWidthR5 && p5 < ctx.nData) rowActive[p5] = true
		}

		STAGE_ARM -> {
			if (rLayout.r4Len > 0) rowActive.fill(true, rLayout.r4Start, rLayout.r4Start + rLayout.r4Len)
			var p5 = rLayout.r5Start
			for (e in layout.svfEdges.indices) {
				val next = p5 + ctx.mS * 3
				if (layout.svfEdgeIsArm[e]) rowActive.fill(true, p5, next)
				p5 = next
			}
		}
	}

	var xCur = DoubleArray(ctx.pDim)
	for (j in 0 until ctx.pDim) {
		val frozenByStage = (stageMode == STAGE_BODY && layout.isArmParam[j]) ||
			(stageMode == STAGE_ARM && !layout.isArmParam[j])
		xCur[j] = if (frozenByStage) xStart[j] else xStart[j].coerceIn(ctx.lb[j] + 1e-9, ctx.ub[j] - 1e-9)
	}
	updateFrozenWeights(ctx, xCur, updateR3Roll = (stageMode != STAGE_ARM), updateArmsOnly = (stageMode == STAGE_ARM))
	evalResiduals(ctx, xCur, dataWeights = null, chainMask = BIT_ALL, outRes = ctx.r0, stageMode = stageMode)
	val wIrls = if (baseWIrls != null) {
		baseWIrls.copyOf()
	} else {
		DoubleArray(ctx.nData).also { it.fill(1.0) }
	}
	for (i in 0 until ctx.nData) {
		if (rowActive[i]) {
			val ar = abs(ctx.r0[i])
			wIrls[i] = if (ar <= 2.0) 1.0 else sqrt(2.0 / max(ar, 1e-12))
		}
	}
	for (it in 0 until nOuter) {
		xCur = runBoxLm(
			ctx = ctx,
			xInit = xCur,
			dataWeights = wIrls,
			huberK = 0.0,
			maxIter = if (it < nOuter - 1) 25 else 35,
			ftol = 1e-6,
			xtol = 1e-6,
			stageMode = stageMode,
		)
		updateFrozenWeights(ctx, xCur, updateR3Roll = (stageMode != STAGE_ARM), updateArmsOnly = (stageMode == STAGE_ARM))
		evalResiduals(ctx, xCur, dataWeights = null, chainMask = BIT_ALL, outRes = ctx.r0, stageMode = stageMode)
		for (i in 0 until ctx.nData) {
			if (rowActive[i]) {
				val u = ctx.r0[i] / 2.5
				wIrls[i] = 1.0 / sqrt(1.0 + u * u)
			}
		}
	}
	evalResiduals(ctx, xCur, dataWeights = null, chainMask = BIT_ALL, outRes = ctx.r0, stageMode = stageMode)
	val c = 2.5
	var costData = 0.0
	for (i in 0 until ctx.nData) {
		val u = ctx.r0[i] / c
		costData += 0.5 * c * c * ln1p(u * u)
	}
	var costPrior = 0.0
	for (i in ctx.nData until ctx.nTot) {
		val v = ctx.r0[i]
		costPrior += 0.5 * v * v
	}
	return IrlsResult(xCur, costData + costPrior, wIrls)
}

internal fun UnifiedCalibrationSolver.runStage3Arms(
	ctx: MapSolveContext,
	xBodyOpt: DoubleArray,
	wIrlsBody: DoubleArray,
): IrlsResult {
	if (ctx.layout.pA == 0) return IrlsResult(xBodyOpt, 0.0, wIrlsBody)
	updateFrozenWeights(ctx, xBodyOpt, updateR3Roll = false, updateArmsOnly = true)
	val xArmHuber = runBoxLm(
		ctx = ctx,
		xInit = xBodyOpt,
		dataWeights = null,
		huberK = 2.0,
		maxIter = 35,
		ftol = 1e-5,
		xtol = 1e-5,
		stageMode = STAGE_ARM,
	)
	return runCauchyIrls(ctx, xArmHuber, nOuter = 3, stageMode = STAGE_ARM, baseWIrls = wIrlsBody)
}

internal fun UnifiedCalibrationSolver.runStage3FloorFree(ctx: MapSolveContext): Stage3Result {
	// Stage 3A: Grounded body + legs solve with zero arm-chain feedback
	val xFree0 = makeMapX0(ctx, ctx.yRefKin)
	updateFrozenWeights(ctx, xFree0, updateR3Roll = false)
	evalResiduals(ctx, xFree0, dataWeights = null, chainMask = BIT_R236, outRes = ctx.r0, stageMode = STAGE_BODY)
	val footSlideOldCm = computeFootSlideCm(
		ctx.r0,
		ctx.rLayout,
		ctx.mL,
		ctx.hasLegL,
		ctx.hasLegR,
		ctx.hasFootL,
		ctx.hasFootR,
		ctx.r2Fac,
	)
	val xBodyHuber = runBoxLm(
		ctx = ctx,
		xInit = xFree0,
		dataWeights = null,
		huberK = 2.0,
		maxIter = 45,
		ftol = 1e-5,
		xtol = 1e-5,
		stageMode = STAGE_BODY,
	)
	val bodyIrls = runCauchyIrls(ctx, xBodyHuber, nOuter = 3, stageMode = STAGE_BODY)
	// Stage 3B: Floating arms conditioned on frozen Stage 3A body
	val finalIrls = runStage3Arms(ctx, bodyIrls.x, bodyIrls.wIrls)
	val rawFloorOffsetM = finalIrls.x[ctx.layout.idxFloor] - ctx.yFloorHint
	val floorBranch = if (ctx.config.fixedBoneLengths) "fixed_bones_automount" else "floor_free"
	return Stage3Result(
		xOpt = finalIrls.x,
		wIrlsOpt = finalIrls.wIrls,
		floorBranch = floorBranch,
		rawFloorOffsetM = rawFloorOffsetM,
		footSlideOldCm = footSlideOldCm,
	)
}

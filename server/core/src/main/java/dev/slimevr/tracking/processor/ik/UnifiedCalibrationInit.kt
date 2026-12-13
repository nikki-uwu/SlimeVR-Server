package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.PreprocessedStream
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SolveConfig
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.StandAnchorResult
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.TridiagVarPro
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

// -----------------------------------------------------------------------
// Stage 1C: Exact Global S^1 Basin Search for phi_i & d_y_i
// -----------------------------------------------------------------------

internal class S1InitResult(
	val psiBody0: Double,
	val phiInit: DoubleArray, // MAX_BODY_SLOTS
	val dyInit: DoubleArray, // MAX_BODY_SLOTS
	val lowerDamperGain: DoubleArray, // mLower: zero-phase 1.0 Hz FloorDamper gain in [0.20, 1.0]
)

internal fun UnifiedCalibrationSolver.evalHmdToSlotAccS1(
	aNeckS: DoubleArray,
	aSlot: DoubleArray,
	svfT: DoubleArray,
	mS: Int,
	usePreBreakSvf: Boolean,
	firstSpliceBreakS1: Double,
	grid36: DoubleArray,
	outCAcc: DoubleArray,
): DoubleArray {
	var sHmd2 = 0.0
	var sSl2 = 0.0
	var mUse = 0
	for (m in 0 until mS) {
		if (usePreBreakSvf && svfT[m] >= firstSpliceBreakS1) continue
		val o = m * 3
		sHmd2 += aNeckS[o] * aNeckS[o] + aNeckS[o + 1] * aNeckS[o + 1] + aNeckS[o + 2] * aNeckS[o + 2]
		sSl2 += aSlot[o] * aSlot[o] + aSlot[o + 1] * aSlot[o + 1] + aSlot[o + 2] * aSlot[o + 2]
		mUse++
	}
	if (mUse < 6) {
		outCAcc.fill(0.0)
		return doubleArrayOf(0.0, 1.0, 0.0) // [r2, medAcc, phiBest]
	}
	val invM = 1.0 / mUse.toDouble()
	val avgPow = 0.5 * (sHmd2 + sSl2) * invM
	var minAcc = Double.POSITIVE_INFINITY
	var bestG = 0
	for (g in 0 until 36) {
		val cg = cos(grid36[g])
		val sg = sin(grid36[g])
		var s = 0.0
		for (m in 0 until mS) {
			if (usePreBreakSvf && svfT[m] >= firstSpliceBreakS1) continue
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
	val medAcc = IkMath.medianSmall(outCAcc, 36) + 1e-6
	val r2 = if (avgPow < 0.02) 0.0 else max(0.0, 1.0 - minAcc / (avgPow + 0.01))
	return doubleArrayOf(r2, medAcc, grid36[bestG], avgPow)
}

internal fun UnifiedCalibrationSolver.isS1AccelUsable(
	proc: PreprocessedStream,
	coresets: ChainCoresets,
	activeSet: Set<Int>,
	quarantined: BooleanArray,
	k: Int,
): Boolean = k in activeSet && proc.slotIsImu[k] && proc.slotHasAccel[k] && !quarantined[k] && coresets.aSvf[k] != null

internal fun UnifiedCalibrationSolver.sliceSvfPreBreak(
	coresets: ChainCoresets,
	mS: Int,
	mSPre: Int,
	firstSpliceBreakS1: Double,
	src: DoubleArray,
	stride: Int,
): DoubleArray {
	val out = DoubleArray(mSPre * stride)
	var dst = 0
	for (m in 0 until mS) {
		if (coresets.svfT[m] < firstSpliceBreakS1) {
			System.arraycopy(src, m * stride, out, dst * stride, stride)
			dst++
		}
	}
	return out
}

internal fun UnifiedCalibrationSolver.computeSvfRelYaw(
	proc: PreprocessedStream,
	coresets: ChainCoresets,
	activeSet: Set<Int>,
	quarantined: BooleanArray,
	firstSpliceBreakS1: Double,
	usePreBreakSvf: Boolean,
	mSPre: Int,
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
	val mUse = if (usePreBreakSvf) mSPre else mS
	val ap = if (usePreBreakSvf) {
		sliceSvfPreBreak(coresets, mS, mSPre, firstSpliceBreakS1, coresets.aSvf[parentK]!!, 3)
	} else {
		coresets.aSvf[parentK]!!
	}
	val kp = if (usePreBreakSvf) {
		sliceSvfPreBreak(coresets, mS, mSPre, firstSpliceBreakS1, coresets.ktSvf[parentK]!!, 9)
	} else {
		coresets.ktSvf[parentK]!!
	}
	val ac = if (usePreBreakSvf) {
		sliceSvfPreBreak(coresets, mS, mSPre, firstSpliceBreakS1, coresets.aSvf[childK]!!, 3)
	} else {
		coresets.aSvf[childK]!!
	}
	val kc = if (usePreBreakSvf) {
		sliceSvfPreBreak(coresets, mS, mSPre, firstSpliceBreakS1, coresets.ktSvf[childK]!!, 9)
	} else {
		coresets.ktSvf[childK]!!
	}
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

internal fun UnifiedCalibrationSolver.buildS1VarProFac(mL: Int, w: DoubleArray, qSide: DoubleArray): TridiagVarPro {
	val invSig2 = 1.0 / (0.020 * 0.020)
	val lam = DoubleArray(mL) { w[it] * invSig2 }
	val kap = DoubleArray(max(0, mL - 1)) { 1.0 / max(qSide[it], 1e-8) }
	return TridiagVarPro.factor(lam, kap)
}

internal fun UnifiedCalibrationSolver.initTorsoAzimuthS1(
	proc: PreprocessedStream,
	coresets: ChainCoresets,
	activeSet: Set<Int>,
	quarantined: BooleanArray,
	firstSpliceBreakS1: Double,
	usePreBreakSvf: Boolean,
	mSPre: Int,
	mL: Int,
	mS: Int,
	lSpN: Double,
	lHipN: Double,
	grid36: DoubleArray,
	pNeckL: DoubleArray,
	aNeckS: DoubleArray,
	wPlantedAny: DoubleArray,
	facAny: TridiagVarPro,
	pxBuf: DoubleArray,
	pzBuf: DoubleArray,
	cxBuf: DoubleArray,
	czBuf: DoubleArray,
	yxBuf: DoubleArray,
	yzBuf: DoubleArray,
	pfScratch: PairFitScratch,
	phiInit: DoubleArray,
	svfOut: DoubleArray,
): DoubleArray {
	// 1. CHEST phi_CH (anchored by FK + HMD->CHEST zpSVF4 gated on avgPow >= 0.02 and R^2)
	if (SLOT_CHEST in activeSet) {
		val rtCh = coresets.rtLower[SLOT_CHEST]!!
		val cFk = DoubleArray(36)
		val cAcc = DoubleArray(36)
		val lenTorso = lSpN + lHipN
		for (g in 0 until 36) {
			val cg = cos(grid36[g])
			val sg = sin(grid36[g])
			for (m in 0 until mL) {
				val u0 = rtCh[m * 9 + 1]
				val u2 = rtCh[m * 9 + 7]
				val ux = cg * u0 + sg * u2
				val uz = -sg * u0 + cg * u2
				pxBuf[m] = pNeckL[m * 3 + 0] - ux * lenTorso
				pzBuf[m] = pNeckL[m * 3 + 2] - uz * lenTorso
			}
			cFk[g] = facAny.evalCostXZ(pxBuf, pzBuf, cxBuf, czBuf, yxBuf, yzBuf)
		}
		val medFk = IkMath.medianSmall(cFk, 36) + 1e-6
		var medAcc = 1.0
		var wAccCh = 0.0
		if (isS1AccelUsable(proc, coresets, activeSet, quarantined, SLOT_CHEST) && mS >= 6) {
			val chAccStats = evalHmdToSlotAccS1(
				aNeckS,
				coresets.aSvf[SLOT_CHEST]!!,
				coresets.svfT,
				mS,
				usePreBreakSvf,
				firstSpliceBreakS1,
				grid36,
				cAcc,
			)
			val r2HmdCh = chAccStats[0]
			medAcc = chAccStats[1]
			val avgPowCh = if (chAccStats.size > 3) chAccStats[3] else 0.0
			if (avgPowCh >= 0.02) {
				wAccCh = 1.0 + 1.5 * r2HmdCh
			}
		}
		var bestG = 0
		var bestVal = Double.POSITIVE_INFINITY
		for (g in 0 until 36) {
			val tot = 1.4 * (cFk[g] / medFk) + wAccCh * (cAcc[g] / medAcc)
			if (tot < bestVal) {
				bestVal = tot
				bestG = g
			}
		}
		phiInit[SLOT_CHEST] = grid36[bestG]
	}

	// Compute CHEST world up-vector on lower balls
	val uyChW = DoubleArray(mL * 3)
	if (SLOT_CHEST in activeSet) {
		val cp = cos(phiInit[SLOT_CHEST])
		val sp = sin(phiInit[SLOT_CHEST])
		val rtCh = coresets.rtLower[SLOT_CHEST]!!
		for (m in 0 until mL) {
			val u0 = rtCh[m * 9 + 1]
			val u1 = rtCh[m * 9 + 4]
			val u2 = rtCh[m * 9 + 7]
			uyChW[m * 3 + 0] = cp * u0 + sp * u2
			uyChW[m * 3 + 1] = u1
			uyChW[m * 3 + 2] = -sp * u0 + cp * u2
		}
	} else {
		for (m in 0 until mL) uyChW[m * 3 + 1] = 1.0
	}

	// 2. WAIST phi_WA (tilt-energy gated c_ori so calm sway noise never overrides zpSVF4)
	if (SLOT_WAIST in activeSet) {
		val phiWaAcc: Double
		val r2Wa: Double
		if (isS1AccelUsable(proc, coresets, activeSet, quarantined, SLOT_CHEST) &&
			isS1AccelUsable(proc, coresets, activeSet, quarantined, SLOT_WAIST)
		) {
			computeSvfRelYaw(
				proc, coresets, activeSet, quarantined, firstSpliceBreakS1, usePreBreakSvf,
				mSPre, mS, phiInit, pfScratch, SLOT_CHEST, SLOT_WAIST, svfOut,
			)
			phiWaAcc = svfOut[0]
			r2Wa = svfOut[1]
		} else if (isS1AccelUsable(proc, coresets, activeSet, quarantined, SLOT_WAIST) && mS >= 6) {
			val tmpAcc = DoubleArray(36)
			val st = evalHmdToSlotAccS1(
				aNeckS,
				coresets.aSvf[SLOT_WAIST]!!,
				coresets.svfT,
				mS,
				usePreBreakSvf,
				firstSpliceBreakS1,
				grid36,
				tmpAcc,
			)
			phiWaAcc = st[2]
			r2Wa = st[0]
		} else {
			phiWaAcc = 0.0
			r2Wa = 0.0
		}
		val rtWa = coresets.rtLower[SLOT_WAIST]!!
		val cOri = DoubleArray(36)
		val cFk = DoubleArray(36)
		for (g in 0 until 36) {
			val cg = cos(grid36[g])
			val sg = sin(grid36[g])
			var sOri = 0.0
			for (m in 0 until mL) {
				val u0 = rtWa[m * 9 + 1]
				val u1 = rtWa[m * 9 + 4]
				val u2 = rtWa[m * 9 + 7]
				val wx = cg * u0 + sg * u2
				val wy = u1
				val wz = -sg * u0 + cg * u2
				sOri -= (wx * uyChW[m * 3] + wy * uyChW[m * 3 + 1] + wz * uyChW[m * 3 + 2]) * wPlantedAny[m]
				pxBuf[m] = pNeckL[m * 3 + 0] - 0.615 * lSpN * uyChW[m * 3 + 0] - (0.385 * lSpN + lHipN) * wx
				pzBuf[m] = pNeckL[m * 3 + 2] - 0.615 * lSpN * uyChW[m * 3 + 2] - (0.385 * lSpN + lHipN) * wz
			}
			cOri[g] = sOri / max(1, mL).toDouble()
			cFk[g] = facAny.evalCostXZ(pxBuf, pzBuf, cxBuf, czBuf, yxBuf, yzBuf)
		}
		val minOri = cOri.minOrNull() ?: 0.0
		val ptpOriRaw = max(0.0, (cOri.maxOrNull() ?: 0.0) - minOri)
		val ptpOri = ptpOriRaw + 1e-6
		// Quadratic physical tilt-energy gate (e0 = 0.05 ~= sin^2(13 deg)):
		// suppresses calm sway noise (095645 ptp ~ 0.008..0.019 -> wTiltGate ~ 0.025..0.13) below zpSVF4,
		// while keeping full c_ori dominance (> 2.0 vs 0.5 c_fk) on real squats/bows so backward hip shift never flips WAIST.
		val wTiltGate = (ptpOriRaw * ptpOriRaw) / (ptpOriRaw * ptpOriRaw + 0.05 * 0.05)
		val minFk = cFk.minOrNull() ?: 0.0
		val ptpFk = (cFk.maxOrNull() ?: 0.0) - minFk + 1e-6
		var bestG = 0
		var bestVal = Double.POSITIVE_INFINITY
		for (g in 0 until 36) {
			val tot = (2.2 * wTiltGate) *
				((cOri[g] - minOri) / ptpOri) +
				0.5 *
				((cFk[g] - minFk) / ptpFk) +
				(1.5 * r2Wa) *
				(0.5 * (1.0 - cos(grid36[g] - phiWaAcc)))
			if (tot < bestVal) {
				bestVal = tot
				bestG = g
			}
		}
		phiInit[SLOT_WAIST] = grid36[bestG]
	}

	// 3. HIP phi_HIP (tilt-energy gated c_ori + strong parent/HMD zpSVF4 anchoring)
	if (SLOT_HIP in activeSet) {
		val parK = if (SLOT_WAIST in activeSet) SLOT_WAIST else SLOT_CHEST
		val phiHpAcc: Double
		val r2Hp: Double
		if (isS1AccelUsable(proc, coresets, activeSet, quarantined, parK) &&
			isS1AccelUsable(proc, coresets, activeSet, quarantined, SLOT_HIP)
		) {
			computeSvfRelYaw(
				proc, coresets, activeSet, quarantined, firstSpliceBreakS1, usePreBreakSvf,
				mSPre, mS, phiInit, pfScratch, parK, SLOT_HIP, svfOut,
			)
			phiHpAcc = svfOut[0]
			r2Hp = svfOut[1]
		} else if (isS1AccelUsable(proc, coresets, activeSet, quarantined, SLOT_HIP) && mS >= 6) {
			val tmpAcc = DoubleArray(36)
			val st = evalHmdToSlotAccS1(
				aNeckS,
				coresets.aSvf[SLOT_HIP]!!,
				coresets.svfT,
				mS,
				usePreBreakSvf,
				firstSpliceBreakS1,
				grid36,
				tmpAcc,
			)
			phiHpAcc = st[2]
			r2Hp = st[0]
		} else {
			phiHpAcc = 0.0
			r2Hp = 0.0
		}
		val rtHp = coresets.rtLower[SLOT_HIP]!!
		val uyParW = DoubleArray(mL * 3)
		if (parK in activeSet) {
			val rtPar = coresets.rtLower[parK]!!
			val cp = cos(phiInit[parK])
			val sp = sin(phiInit[parK])
			for (m in 0 until mL) {
				val u0 = rtPar[m * 9 + 1]
				val u1 = rtPar[m * 9 + 4]
				val u2 = rtPar[m * 9 + 7]
				uyParW[m * 3 + 0] = cp * u0 + sp * u2
				uyParW[m * 3 + 1] = u1
				uyParW[m * 3 + 2] = -sp * u0 + cp * u2
			}
		} else {
			for (m in 0 until mL) uyParW[m * 3 + 1] = 1.0
		}
		val cOri = DoubleArray(36)
		val cFk = DoubleArray(36)
		val hasWaist = SLOT_WAIST in activeSet
		for (g in 0 until 36) {
			val cg = cos(grid36[g])
			val sg = sin(grid36[g])
			var sOri = 0.0
			for (m in 0 until mL) {
				val u0 = rtHp[m * 9 + 1]
				val u1 = rtHp[m * 9 + 4]
				val u2 = rtHp[m * 9 + 7]
				val wx = cg * u0 + sg * u2
				val wy = u1
				val wz = -sg * u0 + cg * u2
				sOri -= (wx * uyParW[m * 3] + wy * uyParW[m * 3 + 1] + wz * uyParW[m * 3 + 2]) * wPlantedAny[m]
				if (!hasWaist) {
					pxBuf[m] = pNeckL[m * 3 + 0] - 0.72 * lSpN * uyChW[m * 3 + 0] - (0.28 * lSpN + lHipN) * wx
					pzBuf[m] = pNeckL[m * 3 + 2] - 0.72 * lSpN * uyChW[m * 3 + 2] - (0.28 * lSpN + lHipN) * wz
				}
			}
			cOri[g] = sOri / max(1, mL).toDouble()
			if (!hasWaist) cFk[g] = facAny.evalCostXZ(pxBuf, pzBuf, cxBuf, czBuf, yxBuf, yzBuf)
		}
		val minOri = cOri.minOrNull() ?: 0.0
		val ptpOriRaw = max(0.0, (cOri.maxOrNull() ?: 0.0) - minOri)
		val ptpOri = ptpOriRaw + 1e-6
		val wTiltGate = (ptpOriRaw * ptpOriRaw) / (ptpOriRaw * ptpOriRaw + 0.05 * 0.05)
		val minFk = cFk.minOrNull() ?: 0.0
		val ptpFk = (cFk.maxOrNull() ?: 0.0) - minFk + 1e-6
		var bestG = 0
		var bestVal = Double.POSITIVE_INFINITY
		for (g in 0 until 36) {
			val cFkN = if (!hasWaist) (cFk[g] - minFk) / ptpFk else 0.0
			val tot = (2.2 * wTiltGate) *
				((cOri[g] - minOri) / ptpOri) +
				0.5 *
				cFkN +
				(2.0 * r2Hp) *
				(0.5 * (1.0 - cos(grid36[g] - phiHpAcc)))
			if (tot < bestVal) {
				bestVal = tot
				bestG = g
			}
		}
		phiInit[SLOT_HIP] = grid36[bestG]
	}
	return uyChW
}

internal fun UnifiedCalibrationSolver.globalS1AzimuthInit(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	coresets: ChainCoresets,
	quarantined: BooleanArray,
	config: SolveConfig,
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

	val grid24 = DoubleArray(24) { -PI + 2.0 * PI * it / 24.0 }
	val grid36 = DoubleArray(36) { -PI + 2.0 * PI * it / 36.0 }
	val phiInit = DoubleArray(MAX_BODY_SLOTS)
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

	val wPlantedAny = DoubleArray(mL) { m ->
		coresets.lowerW[m] * max(coresets.lowerSpL[m], coresets.lowerSpR[m])
	}
	val qAny = DoubleArray(max(0, mL - 1)) { m -> min(coresets.footQL[m], coresets.footQR[m]) }

	val facAny = buildS1VarProFac(mL, wPlantedAny, qAny)
	val pxBuf = DoubleArray(mL)
	val pzBuf = DoubleArray(mL)
	val cxBuf = DoubleArray(mL)
	val czBuf = DoubleArray(mL)
	val yxBuf = DoubleArray(mL)
	val yzBuf = DoubleArray(mL)
	val pfScratch = PairFitScratch()
	val svfOut = DoubleArray(2)

	val firstSpliceBreakS1 = if (config.fixedBoneLengths && proc.spliceBreakTimes.isNotEmpty()) proc.spliceBreakTimes[0] else Double.POSITIVE_INFINITY
	var mSPreTmp = 0
	if (firstSpliceBreakS1.isFinite()) {
		for (m in 0 until mS) if (coresets.svfT[m] < firstSpliceBreakS1) mSPreTmp++
	}
	val mSPre = mSPreTmp
	val usePreBreakSvf = firstSpliceBreakS1.isFinite() && mSPre >= 6

	// 1-3. CHEST, WAIST, HIP azimuth init (tilt-energy gated c_ori + HMD/parent zpSVF4 anchoring)
	val uyChW = initTorsoAzimuthS1(
		proc = proc,
		coresets = coresets,
		activeSet = activeSet,
		quarantined = quarantined,
		firstSpliceBreakS1 = firstSpliceBreakS1,
		usePreBreakSvf = usePreBreakSvf,
		mSPre = mSPre,
		mL = mL,
		mS = mS,
		lSpN = lSpN,
		lHipN = lHipN,
		grid36 = grid36,
		pNeckL = pNeckL,
		aNeckS = aNeckS,
		wPlantedAny = wPlantedAny,
		facAny = facAny,
		pxBuf = pxBuf,
		pzBuf = pzBuf,
		cxBuf = cxBuf,
		czBuf = czBuf,
		yxBuf = yxBuf,
		yzBuf = yzBuf,
		pfScratch = pfScratch,
		phiInit = phiInit,
		svfOut = svfOut,
	)

	// Compute estimated p_hip trajectory on lower balls
	val uyHpW = DoubleArray(mL * 3)
	if (SLOT_HIP in activeSet) {
		val rtHp = coresets.rtLower[SLOT_HIP]!!
		val cp = cos(phiInit[SLOT_HIP])
		val sp = sin(phiInit[SLOT_HIP])
		for (m in 0 until mL) {
			val u0 = rtHp[m * 9 + 1]
			val u1 = rtHp[m * 9 + 4]
			val u2 = rtHp[m * 9 + 7]
			uyHpW[m * 3 + 0] = cp * u0 + sp * u2
			uyHpW[m * 3 + 1] = u1
			uyHpW[m * 3 + 2] = -sp * u0 + cp * u2
		}
	} else {
		System.arraycopy(uyChW, 0, uyHpW, 0, mL * 3)
	}
	val uyWaW = DoubleArray(mL * 3)
	if (SLOT_WAIST in activeSet) {
		val rtWa = coresets.rtLower[SLOT_WAIST]!!
		val cp = cos(phiInit[SLOT_WAIST])
		val sp = sin(phiInit[SLOT_WAIST])
		for (m in 0 until mL) {
			val u0 = rtWa[m * 9 + 1]
			val u1 = rtWa[m * 9 + 4]
			val u2 = rtWa[m * 9 + 7]
			uyWaW[m * 3 + 0] = cp * u0 + sp * u2
			uyWaW[m * 3 + 1] = u1
			uyWaW[m * 3 + 2] = -sp * u0 + cp * u2
		}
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

	// 4. LEGS: Exact 24x24 Joint Planted-Foot FK + zpSVF4 + Knee-Forward Sign Global Search
	val legThSlots = intArrayOf(SLOT_L_TH, SLOT_R_TH)
	val legShSlots = intArrayOf(SLOT_L_SH, SLOT_R_SH)
	val vThX = Array(24) { DoubleArray(mL) }
	val vThZ = Array(24) { DoubleArray(mL) }
	val vShX = Array(24) { DoubleArray(mL) }
	val vShZ = Array(24) { DoubleArray(mL) }
	val costFk2d = DoubleArray(24 * 24)
	for (sideIdx in 0 until 2) {
		val thK = legThSlots[sideIdx]
		val shK = legShSlots[sideIdx]
		if (thK !in activeSet || shK !in activeSet) continue
		val spSide = if (sideIdx == 0) coresets.lowerSpL else coresets.lowerSpR
		val qSide = if (sideIdx == 0) coresets.footQL else coresets.footQR
		val wS = DoubleArray(mL) { coresets.lowerW[it] * spSide[it] }
		val facSide = buildS1VarProFac(mL, wS, qSide)
		val rtTh = coresets.rtLower[thK]!!
		val rtSh = coresets.rtLower[shK]!!
		for (g in 0 until 24) {
			val cg = cos(grid24[g])
			val sg = sin(grid24[g])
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
			val tx = vThX[gTh]
			val tz = vThZ[gTh]
			for (gSh in 0 until 24) {
				val sx = vShX[gSh]
				val sz = vShZ[gSh]
				for (m in 0 until mL) {
					pxBuf[m] = pHipLX[m] + tx[m] + sx[m]
					pzBuf[m] = pHipLZ[m] + tz[m] + sz[m]
				}
				val cVal = facSide.evalCostXZ(pxBuf, pzBuf, cxBuf, czBuf, yxBuf, yzBuf)
				costFk2d[gTh * 24 + gSh] = cVal
				if (cVal < minFk) minFk = cVal
			}
		}
		val medFk = IkMath.medianSmall(costFk2d, 576)
		val denomFk = (medFk - minFk) + 1e-6

		val phiThAcc: Double
		val r2Ht: Double
		if (SLOT_HIP in activeSet) {
			computeSvfRelYaw(
				proc, coresets, activeSet, quarantined, firstSpliceBreakS1, usePreBreakSvf,
				mSPre, mS, phiInit, pfScratch, SLOT_HIP, thK, svfOut,
			)
			phiThAcc = svfOut[0]
			r2Ht = svfOut[1]
		} else {
			phiThAcc = 0.0
			r2Ht = 0.0
		}
		var psiTs = 0.0
		var r2Ts = 0.0
		if (isS1AccelUsable(proc, coresets, activeSet, quarantined, thK) &&
			isS1AccelUsable(proc, coresets, activeSet, quarantined, shK) &&
			mS >= 6
		) {
			val a1 = if (usePreBreakSvf) {
				sliceSvfPreBreak(coresets, mS, mSPre, firstSpliceBreakS1, coresets.aSvf[thK]!!, 3)
			} else {
				coresets.aSvf[thK]!!
			}
			val k1 = if (usePreBreakSvf) {
				sliceSvfPreBreak(coresets, mS, mSPre, firstSpliceBreakS1, coresets.ktSvf[thK]!!, 9)
			} else {
				coresets.ktSvf[thK]!!
			}
			val a2 = if (usePreBreakSvf) {
				sliceSvfPreBreak(coresets, mS, mSPre, firstSpliceBreakS1, coresets.aSvf[shK]!!, 3)
			} else {
				coresets.aSvf[shK]!!
			}
			val k2 = if (usePreBreakSvf) {
				sliceSvfPreBreak(coresets, mS, mSPre, firstSpliceBreakS1, coresets.ktSvf[shK]!!, 9)
			} else {
				coresets.ktSvf[shK]!!
			}
			val mUse = if (usePreBreakSvf) mSPre else mS
			val pf = pairAccelFitFast(a1, k1, a2, k2, mUse, nYaw = 18, ridge = 0.05, sc = pfScratch)
			psiTs = pf.psi
			var s1 = 0.0
			var s2 = 0.0
			for (i in 0 until mUse * 3) {
				s1 += a1[i] * a1[i]
				s2 += a2[i] * a2[i]
			}
			val avgPowTs = 0.5 * (s1 + s2) / mUse.toDouble()
			r2Ts = if (avgPowTs < 0.02) 0.0 else max(0.0, 1.0 - pf.err / (avgPowTs + 0.01))
		}

		val invDotDenom = 1.0 / (mL.toDouble() * lThN * lTiN + 1e-9)
		var bestGTh = 0
		var bestGSh = 0
		var bestTot = Double.POSITIVE_INFINITY
		for (gTh in 0 until 24) {
			val tx = vThX[gTh]
			val tz = vThZ[gTh]
			val cAccTh = 0.5 * (1.0 - cos(grid24[gTh] - phiThAcc))
			for (gSh in 0 until 24) {
				val sx = vShX[gSh]
				val sz = vShZ[gSh]
				var dotSum = 0.0
				for (m in 0 until mL) dotSum += tx[m] * sx[m] + tz[m] * sz[m]
				val dotTs = dotSum * invDotDenom
				val cFkN = (costFk2d[gTh * 24 + gSh] - minFk) / denomFk
				val cAccTs = 0.5 * (1.0 - cos((grid24[gSh] - grid24[gTh]) - psiTs))
				val cKneeSign = max(0.0, dotTs) * 3.0
				val tot = 2.0 * cFkN + (1.2 * r2Ht) * cAccTh + (1.2 * r2Ts) * cAccTs + cKneeSign
				if (tot < bestTot) {
					bestTot = tot
					bestGTh = gTh
					bestGSh = gSh
				}
			}
		}
		phiInit[thK] = grid24[bestGTh]
		phiInit[shK] = grid24[bestGSh]
	}

	// 5. Optional FEET (8T / 11T): 36-pt S^1 search combining zpSVF4 + shin angular-velocity sagittal alignment
	val footShSlots = intArrayOf(SLOT_L_SH, SLOT_R_SH)
	val footFtSlots = intArrayOf(SLOT_L_FOOT, SLOT_R_FOOT)
	for (sideIdx in 0 until 2) {
		val shK = footShSlots[sideIdx]
		val ftK = footFtSlots[sideIdx]
		if (ftK !in activeSet) continue
		val phiFtAcc: Double
		val r2Ft: Double
		if (shK in activeSet) {
			computeSvfRelYaw(
				proc, coresets, activeSet, quarantined, firstSpliceBreakS1, usePreBreakSvf,
				mSPre, mS, phiInit, pfScratch, shK, ftK, svfOut,
			)
			phiFtAcc = svfOut[0]
			r2Ft = svfOut[1]
		} else {
			phiFtAcc = 0.0
			r2Ft = 0.0
		}
		if (shK in activeSet) {
			val wSh = coresets.wLower[shK]!!
			val wFt = coresets.wLower[ftK]!!
			val cpSh = cos(phiInit[shK])
			val spSh = sin(phiInit[shK])
			val cAngAlign = DoubleArray(36)
			for (g in 0 until 36) {
				val cg = cos(grid36[g])
				val sg = sin(grid36[g])
				var dotW = 0.0
				for (m in 0 until mL) {
					val o = m * 3
					val shx = cpSh * wSh[o] + spSh * wSh[o + 2]
					val shz = -spSh * wSh[o] + cpSh * wSh[o + 2]
					val ftx = cg * wFt[o] + sg * wFt[o + 2]
					val ftz = -sg * wFt[o] + cg * wFt[o + 2]
					dotW -= (shx * ftx + shz * ftz) * coresets.lowerW[m]
				}
				cAngAlign[g] = dotW
			}
			val minA = cAngAlign.minOrNull() ?: 0.0
			val ptpA = (cAngAlign.maxOrNull() ?: 0.0) - minA + 1e-6
			var bestG = 0
			var bestV = Double.POSITIVE_INFINITY
			for (g in 0 until 36) {
				val tot = 1.0 * ((cAngAlign[g] - minA) / ptpA) + (2.0 * r2Ft) * (0.5 * (1.0 - cos(grid36[g] - phiFtAcc)))
				if (tot < bestV) {
					bestV = tot
					bestG = g
				}
			}
			phiInit[ftK] = grid36[bestG]
		} else {
			phiInit[ftK] = phiFtAcc
		}
	}

	// 6. Robust standing body heading psi_body0 (respects live StandLock two-evidence guard when provided)
	val psiBody0 = estimateRobustPsiBody0(
		proc = proc,
		stand = stand,
		config = config,
		activeSet = activeSet,
		phiInit = phiInit,
		lNeckN = lNeckN,
		lSpN = lSpN,
		lHipN = lHipN,
		lThN = lThN,
		lTiN = lTiN,
	)

	// 7. UPPER ARMS: Exact 36-pt Forearm-Sphere Closure + 36-pt Bent-Elbow Humeral Roll (or SVF fallback)
	initUpperArmAzimuths(
		proc = proc,
		coresets = coresets,
		activeSet = activeSet,
		quarantined = quarantined,
		firstSpliceBreakS1 = firstSpliceBreakS1,
		usePreBreakSvf = usePreBreakSvf,
		mSPre = mSPre,
		mS = mS,
		grid36 = grid36,
		psiBody0 = psiBody0,
		phiInit = phiInit,
		dyInit = dyInit,
		lHeadN = lHeadN,
		lNeckN = lNeckN,
		wShN = wShN,
		dShN = dShN,
		lUaN = lUaN,
		pfScratch = pfScratch,
		svfOut = svfOut,
	)

	// 8. Zero-phase 1.0 Hz Crit2 dimensionless knee-flexion damper gain on full stream
	val lowerDamperGain = computeKneeFlexionDamperGain(proc, stand, coresets, activeSet, phiInit)

	return S1InitResult(
		psiBody0 = psiBody0,
		phiInit = phiInit,
		dyInit = dyInit,
		lowerDamperGain = lowerDamperGain,
	)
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
	var psiBody0 = stand.psiHmd0
	val isLiveStandLock = config.standAnchor != null && !config.standAnchor.hasExplicitStandWindow
	if (isLiveStandLock) {
		val torsoSlots = intArrayOf(SLOT_HIP, SLOT_WAIST, SLOT_CHEST).filter { it in activeSet }.toIntArray()
		if (torsoSlots.isNotEmpty() && proc.n >= 3) {
			val n = proc.n
			val tArr = proc.tSec
			val totalDur = tArr[n - 1] - tArr[0]
			val trimMargin = if (totalDur >= 4.0) 2.2 else min(1.5, 0.35 * totalDur)
			val trimCut = tArr[n - 1] - trimMargin
			val expBodyH = (lNeckN + lSpN + lHipN + lThN + lTiN + 0.06).coerceIn(1.10, 2.20)
			val rTmp = DoubleArray(9)
			val rt = DoubleArray(9)
			val rH = DoubleArray(9)

			val hyArr = DoubleArray(n)
			for (i in 0 until n) {
				if (!proc.hmdOk[i]) continue
				val qo = i * 4
				IkMath.quatToMat3(
					proc.hmdQuat[qo].toDouble(),
					proc.hmdQuat[qo + 1].toDouble(),
					proc.hmdQuat[qo + 2].toDouble(),
					proc.hmdQuat[qo + 3].toDouble(),
					rH,
					0,
				)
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
					val qo = i * 4
					IkMath.quatToMat3(qf[qo].toDouble(), qf[qo + 1].toDouble(), qf[qo + 2].toDouble(), qf[qo + 3].toDouble(), rTmp, 0)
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
					if (rawYawOk[i]) {
						prevFwd += IkMath.wrapRad(rawYawArr[i] - prevFwd)
					}
					torsoYaw[ti][i] = prevFwd
				}
				var prevBwd = anchorYaw
				for (i in (i0 - 1) downTo 0) {
					if (rawYawOk[i]) {
						prevBwd += IkMath.wrapRad(rawYawArr[i] - prevBwd)
					}
					torsoYaw[ti][i] = prevBwd
				}
			}

			val thTilt = DoubleArray(n)
			val hasLTh = SLOT_L_TH in activeSet
			val hasRTh = SLOT_R_TH in activeSet
			if (hasLTh || hasRTh) {
				val qLt = proc.qFilt[SLOT_L_TH]
				val qRt = proc.qFilt[SLOT_R_TH]
				val okLt = proc.imuOk[SLOT_L_TH]
				val okRt = proc.imuOk[SLOT_R_TH]
				val r0Lt = stand.rRaw0[SLOT_L_TH]
				val r0Rt = stand.rRaw0[SLOT_R_TH]
				for (i in 0 until n) {
					val qo = i * 4
					var s = 0.0
					var c = 0
					if (qLt != null && (okLt == null || okLt[i])) {
						IkMath.quatToMat3(qLt[qo].toDouble(), qLt[qo + 1].toDouble(), qLt[qo + 2].toDouble(), qLt[qo + 3].toDouble(), rTmp, 0)
						val rt11 = (rTmp[3] * r0Lt[3] + rTmp[4] * r0Lt[4] + rTmp[5] * r0Lt[5]).coerceIn(-1.0, 1.0)
						s += acos(rt11) * IkDefaults.RAD_TO_DEG
						c++
					}
					if (qRt != null && (okRt == null || okRt[i])) {
						IkMath.quatToMat3(qRt[qo].toDouble(), qRt[qo + 1].toDouble(), qRt[qo + 2].toDouble(), qRt[qo + 3].toDouble(), rTmp, 0)
						val rt11 = (rTmp[3] * r0Rt[3] + rTmp[4] * r0Rt[4] + rTmp[5] * r0Rt[5]).coerceIn(-1.0, 1.0)
						s += acos(rt11) * IkDefaults.RAD_TO_DEG
						c++
					}
					if (c > 0) thTilt[i] = s / c.toDouble()
				}
			}

			var firstRealSquatIdx = -1
			var lastRealSquatIdx = -1
			var nSquatF = 0
			for (i in 0 until n) {
				val isSq = thTilt[i] >= 12.0 || maxTorsoTilt[i] >= 12.0
				if (isSq) {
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
					val vxz = hypot(proc.hmdVel[i * 3 + 0].toDouble(), proc.hmdVel[i * 3 + 2].toDouble())
					if (vxz > 0.18) {
						walkIdx[walkCnt++] = i
						walkDur += dti
					}
				}
			}

			fun weightedCircMed(indices: IntArray, rawCnt: Int): Double {
				if (rawCnt <= 0) return stand.psiHmd0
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
					var c = 0.0
					for (b in 0 until m) c += wts[b] * abs(IkMath.wrapRad(angs[b] - angs[a]))
					if (c < bestC) {
						bestC = c
						bestA = angs[a]
					}
				}
				return IkMath.wrapRad(bestA)
			}

			fun inlierDur(indices: IntArray, rawCnt: Int, med: Double, tolDeg: Double): Double {
				var dur = 0.0
				for (p in 0 until rawCnt) {
					val idx = indices[p]
					if (abs(IkMath.wrapDeg((diffYaw[idx] - med) * IkDefaults.RAD_TO_DEG)) <= tolDeg) dur += frameDt[idx]
				}
				return dur
			}

			var overrode = false
			// Evidence (A): pre-squat and post-squat coherent plateaus agree (<= 4.0 deg) and both disagree (> 3.5 deg) with StandLock
			if (preDur >= 1.5 && preCnt >= 5 && postDur >= 2.0 && postCnt >= 5) {
				val medPre = weightedCircMed(preIdx, preCnt)
				val preInl = inlierDur(preIdx, preCnt, medPre, 5.0)
				val medPost = weightedCircMed(postIdx, postCnt)
				val postInl = inlierDur(postIdx, postCnt, medPost, 5.0)
				if (preInl >= 0.65 * preDur &&
					postInl >= 0.65 * postDur &&
					abs(IkMath.wrapDeg((medPre - medPost) * IkDefaults.RAD_TO_DEG)) <= 4.0 &&
					abs(IkMath.wrapDeg((medPre - stand.psiHmd0) * IkDefaults.RAD_TO_DEG)) > 3.5 &&
					abs(IkMath.wrapDeg((medPost - stand.psiHmd0) * IkDefaults.RAD_TO_DEG)) > 3.5
				) {
					psiBody0 = if (postDur >= 3.0) medPost else weightedCircMed(allIdx, allCnt)
					overrode = true
				}
			}
			// Evidence (B): sustained post-squat active walking (>= 3.0 s > 0.18 m/s, >= 65% inliers within 6 deg) disagreeing > 4.0 deg
			if (!overrode && walkDur >= 3.0 && walkCnt >= 5) {
				val medWalk = weightedCircMed(walkIdx, walkCnt)
				val walkInl = inlierDur(walkIdx, walkCnt, medWalk, 6.0)
				if (walkInl >= 3.0 &&
					walkInl >= 0.65 * walkDur &&
					abs(IkMath.wrapDeg((medWalk - stand.psiHmd0) * IkDefaults.RAD_TO_DEG)) > 4.0
				) {
					psiBody0 = medWalk
				}
			}
		}
	} else if (SLOT_CHEST in activeSet) {
		val phiCh = phiInit[SLOT_CHEST]
		val qCh = proc.qFilt[SLOT_CHEST]!!
		val okCh = proc.imuOk[SLOT_CHEST]
		val r0Ch = stand.rRaw0[SLOT_CHEST]
		val n = proc.n
		val rTmp = DoubleArray(9)
		val rt = DoubleArray(9)
		val rH = DoubleArray(9)
		val sinAll = DoubleArray(n)
		val cosAll = DoubleArray(n)
		var upCnt = 0
		val cp = cos(phiCh)
		val sp = sin(phiCh)
		for (i in 0 until n) {
			if (!proc.hmdOk[i] || (okCh != null && !okCh[i])) continue
			val qo = i * 4
			IkMath.quatToMat3(qCh[qo].toDouble(), qCh[qo + 1].toDouble(), qCh[qo + 2].toDouble(), qCh[qo + 3].toDouble(), rTmp, 0)
			val rt11 = rTmp[3] * r0Ch[3] + rTmp[4] * r0Ch[4] + rTmp[5] * r0Ch[5]
			if (!rt11.isFinite() || rt11 <= 0.85) continue
			IkMath.mat3MulTransB(rTmp, 0, r0Ch, 0, rt, 0)
			val r02 = cp * rt[2] + sp * rt[8]
			val r22 = -sp * rt[2] + cp * rt[8]
			if (!r02.isFinite() || !r22.isFinite() || r02 * r02 + r22 * r22 < 1e-12) continue
			val dpsi = IkMath.wrapRad(atan2(r02, r22) - phiCh)
			IkMath.quatToMat3(
				proc.hmdQuat[qo].toDouble(),
				proc.hmdQuat[qo + 1].toDouble(),
				proc.hmdQuat[qo + 2].toDouble(),
				proc.hmdQuat[qo + 3].toDouble(),
				rH,
				0,
			)
			val hmdYaw = IkMath.hmdYawRadFromMat3(rH, 0)
			if (!hmdYaw.isFinite()) continue
			val cand = IkMath.wrapRad(hmdYaw - dpsi)
			sinAll[upCnt] = sin(cand)
			cosAll[upCnt] = cos(cand)
			upCnt++
		}
		if (upCnt >= 15) {
			val medSin = IkMath.medianInPlace(sinAll, upCnt)
			val medCos = IkMath.medianInPlace(cosAll, upCnt)
			if (medSin.isFinite() && medCos.isFinite() && medSin * medSin + medCos * medCos >= 1e-12) {
				psiBody0 = atan2(medSin, medCos)
			}
		}
	}
	return psiBody0
}

internal fun UnifiedCalibrationSolver.initUpperArmAzimuths(
	proc: PreprocessedStream,
	coresets: ChainCoresets,
	activeSet: Set<Int>,
	quarantined: BooleanArray,
	firstSpliceBreakS1: Double,
	usePreBreakSvf: Boolean,
	mSPre: Int,
	mS: Int,
	grid36: DoubleArray,
	psiBody0: Double,
	phiInit: DoubleArray,
	dyInit: DoubleArray,
	lHeadN: Double,
	lNeckN: Double,
	wShN: Double,
	dShN: Double,
	lUaN: Double,
	pfScratch: PairFitScratch,
	svfOut: DoubleArray,
) {
	val armBySide = arrayOfNulls<ArmCoresetData>(2)
	for (ad in coresets.arms) armBySide[ad.side] = ad
	val uaSlots = intArrayOf(SLOT_L_UA, SLOT_R_UA)
	val ryChL = DoubleArray(9)
	val ryChR = DoubleArray(9)
	val rTmp1 = DoubleArray(9)
	val rChA = DoubleArray(9)
	val rUaBase = DoubleArray(9)
	val ryUaL = DoubleArray(9)
	val ryUaR = DoubleArray(9)
	val v3 = DoubleArray(3)

	for (sideIdx in 0 until 2) {
		val uaK = uaSlots[sideIdx]
		if (uaK !in activeSet) continue
		val ad = armBySide[sideIdx]
		if (ad != null && ad.m >= 5 && SLOT_CHEST in activeSet) {
			val ma = ad.m
			val pShA = DoubleArray(ma * 3)
			IkMath.rotYMat3(phiInit[SLOT_CHEST], ryChL, 0)
			IkMath.rotYMat3(psiBody0 - phiInit[SLOT_CHEST], ryChR, 0)
			for (m in 0 until ma) {
				IkMath.mat3Mul(ryChL, 0, ad.rtCh, m * 9, rTmp1, 0)
				IkMath.mat3Mul(rTmp1, 0, ryChR, 0, rChA, 0)
				IkMath.mat3MulVec(ad.rHmd, m * 9, 0.0, -lNeckN, lHeadN, v3, 0)
				val pnx = ad.pHmd[m * 3 + 0] + v3[0]
				val pny = ad.pHmd[m * 3 + 1] + v3[1]
				val pnz = ad.pHmd[m * 3 + 2] + v3[2]
				IkMath.mat3MulVec(rChA, 0, 0.5 * ad.sign * wShN, -dShN, 0.0, v3, 0)
				pShA[m * 3 + 0] = pnx + v3[0]
				pShA[m * 3 + 1] = pny + v3[1]
				pShA[m * 3 + 2] = pnz + v3[2]
			}
			val sw = ad.w.sum() + 1e-9
			val dists = DoubleArray(ma)
			var bestG = 0
			var bestScore = Double.POSITIVE_INFINITY
			for (g in 0 until 36) {
				val cg = cos(grid36[g])
				val sg = sin(grid36[g])
				var muD = 0.0
				for (m in 0 until ma) {
					val u0 = ad.rtUa[m * 9 + 1]
					val u1 = ad.rtUa[m * 9 + 4]
					val u2 = ad.rtUa[m * 9 + 7]
					val pelX = pShA[m * 3 + 0] - (cg * u0 + sg * u2) * lUaN
					val pelY = pShA[m * 3 + 1] - u1 * lUaN
					val pelZ = pShA[m * 3 + 2] - (-sg * u0 + cg * u2) * lUaN
					val dx = ad.pHand[m * 3 + 0] - pelX
					val dy = ad.pHand[m * 3 + 1] - pelY
					val dz = ad.pHand[m * 3 + 2] - pelZ
					val dn = sqrt(dx * dx + dy * dy + dz * dz)
					dists[m] = dn
					muD += dn * ad.w[m]
				}
				muD /= sw
				var varD = 0.0
				for (m in 0 until ma) {
					val d = dists[m] - muD
					varD += d * d * ad.w[m]
				}
				varD /= sw
				val pen = max(0.0, 0.18 - muD) * max(0.0, 0.18 - muD) + max(0.0, muD - 0.55) * max(0.0, muD - 0.55)
				val sc = varD + 2.0 * pen
				if (sc < bestScore) {
					bestScore = sc
					bestG = g
				}
			}
			val phiUa = grid36[bestG]
			phiInit[uaK] = phiUa

			// Bent-elbow humeral roll d_y init
			val cpU = cos(phiUa)
			val spU = sin(phiUa)
			val vFaHat = DoubleArray(ma * 3)
			val wBend = DoubleArray(ma)
			var sumBend = 0.0
			for (m in 0 until ma) {
				val u0 = ad.rtUa[m * 9 + 1]
				val u1 = ad.rtUa[m * 9 + 4]
				val u2 = ad.rtUa[m * 9 + 7]
				val uwx = cpU * u0 + spU * u2
				val uwy = u1
				val uwz = -spU * u0 + cpU * u2
				val fx = ad.pHand[m * 3 + 0] - (pShA[m * 3 + 0] - uwx * lUaN)
				val fy = ad.pHand[m * 3 + 1] - (pShA[m * 3 + 1] - uwy * lUaN)
				val fz = ad.pHand[m * 3 + 2] - (pShA[m * 3 + 2] - uwz * lUaN)
				val fn = sqrt(fx * fx + fy * fy + fz * fz) + 1e-9
				val fhx = fx / fn
				val fhy = fy / fn
				val fhz = fz / fn
				vFaHat[m * 3 + 0] = fhx
				vFaHat[m * 3 + 1] = fhy
				vFaHat[m * 3 + 2] = fhz
				val cosEl = ((-uwx) * fhx + (-uwy) * fhy + (-uwz) * fhz).coerceIn(-1.0, 1.0)
				val wb = (1.0 - cosEl * cosEl) * ad.w[m]
				wBend[m] = wb
				sumBend += wb
			}
			if (sumBend > 0.2) {
				IkMath.rotYMat3(phiUa, ryUaL, 0)
				var bestDy = 0.0
				var bestC = Double.POSITIVE_INFINITY
				for (g in 0 until 36) {
					val dy = grid36[g]
					IkMath.rotYMat3(psiBody0 + dy - phiUa, ryUaR, 0)
					val rx0 = ryUaR[0]
					val rx1 = ryUaR[3]
					val rx2 = ryUaR[6]
					val nz0 = -ryUaR[2]
					val nz1 = -ryUaR[5]
					val nz2 = -ryUaR[8]
					var cVal = 0.0
					for (m in 0 until ma) {
						IkMath.mat3Mul(ryUaL, 0, ad.rtUa, m * 9, rUaBase, 0)
						IkMath.mat3MulVec(rUaBase, 0, rx0, rx1, rx2, v3, 0)
						val fhx = vFaHat[m * 3 + 0]
						val fhy = vFaHat[m * 3 + 1]
						val fhz = vFaHat[m * 3 + 2]
						val orth = v3[0] * fhx + v3[1] * fhy + v3[2] * fhz
						IkMath.mat3MulVec(rUaBase, 0, nz0, nz1, nz2, v3, 0)
						val backPen = max(0.0, -(v3[0] * fhx + v3[1] * fhy + v3[2] * fhz))
						cVal += wBend[m] * (orth * orth + 1.5 * backPen * backPen)
					}
					if (cVal < bestC) {
						bestC = cVal
						bestDy = dy
					}
				}
				dyInit[uaK] = bestDy
			}
		} else if (SLOT_CHEST in activeSet) {
			computeSvfRelYaw(
				proc, coresets, activeSet, quarantined, firstSpliceBreakS1, usePreBreakSvf,
				mSPre, mS, phiInit, pfScratch, SLOT_CHEST, uaK, svfOut,
			)
			phiInit[uaK] = svfOut[0]
		}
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
): DoubleArray {
	val mL = coresets.mLower
	val lowerDamperGain = DoubleArray(mL) { 1.0 }
	if (mL <= 0 ||
		proc.n <= 0 ||
		SLOT_L_TH !in activeSet ||
		SLOT_R_TH !in activeSet ||
		SLOT_L_SH !in activeSet ||
		SLOT_R_SH !in activeSet
	) {
		return lowerDamperGain
	}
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
	val rtTmpD = DoubleArray(9)
	val invSpan = 1.0 / (0.94 - 0.70)
	for (i in 0 until nFull) {
		if ((okLt != null && !okLt[i]) ||
			(okRt != null && !okRt[i]) ||
			(okLs != null && !okLs[i]) ||
			(okRs != null && !okRs[i])
		) {
			continue
		}
		val qo = i * 4
		IkMath.quatToMat3(qLt[qo].toDouble(), qLt[qo + 1].toDouble(), qLt[qo + 2].toDouble(), qLt[qo + 3].toDouble(), rTmpD, 0)
		IkMath.mat3MulTransB(rTmpD, 0, r0Lt, 0, rtTmpD, 0)
		val ltx = cLt * rtTmpD[1] + sLt * rtTmpD[7]
		val lty = rtTmpD[4]
		val ltz = -sLt * rtTmpD[1] + cLt * rtTmpD[7]

		IkMath.quatToMat3(qLs[qo].toDouble(), qLs[qo + 1].toDouble(), qLs[qo + 2].toDouble(), qLs[qo + 3].toDouble(), rTmpD, 0)
		IkMath.mat3MulTransB(rTmpD, 0, r0Ls, 0, rtTmpD, 0)
		val lsx = cLs * rtTmpD[1] + sLs * rtTmpD[7]
		val lsy = rtTmpD[4]
		val lsz = -sLs * rtTmpD[1] + cLs * rtTmpD[7]

		IkMath.quatToMat3(qRt[qo].toDouble(), qRt[qo + 1].toDouble(), qRt[qo + 2].toDouble(), qRt[qo + 3].toDouble(), rTmpD, 0)
		IkMath.mat3MulTransB(rTmpD, 0, r0Rt, 0, rtTmpD, 0)
		val rtx = cRt * rtTmpD[1] + sRt * rtTmpD[7]
		val rty = rtTmpD[4]
		val rtz = -sRt * rtTmpD[1] + cRt * rtTmpD[7]

		IkMath.quatToMat3(qRs[qo].toDouble(), qRs[qo + 1].toDouble(), qRs[qo + 2].toDouble(), qRs[qo + 3].toDouble(), rTmpD, 0)
		IkMath.mat3MulTransB(rTmpD, 0, r0Rs, 0, rtTmpD, 0)
		val rsx = cRs * rtTmpD[1] + sRs * rtTmpD[7]
		val rsy = rtTmpD[4]
		val rsz = -sRs * rtTmpD[1] + cRs * rtTmpD[7]

		val meanCosK = 0.5 * ((ltx * lsx + lty * lsy + ltz * lsz) + (rtx * rsx + rty * rsy + rtz * rsz))
		if (meanCosK.isFinite()) {
			val u = ((meanCosK - 0.70) * invSpan).coerceIn(0.0, 1.0)
			val ss = u * u * (3.0 - 2.0 * u)
			rawDamper[i] = gMin + (1.0 - gMin) * ss
		}
	}
	val damperTauS = 1.0 / (2.0 * PI * 1.0)
	IkMath.zpFiltFiltExact(
		x = rawDamper,
		n = nFull,
		d = 1,
		t = proc.tSec,
		tauS = damperTauS,
		zeta = 1.0,
		gapResetS = GAP_RESET_S,
		out = smoothDamper,
	)
	for (m in 0 until mL) {
		val idx = coresets.lowerIdx[m]
		val g = if (idx in 0 until nFull) smoothDamper[idx] else 1.0
		lowerDamperGain[m] = if (g.isFinite()) g.coerceIn(gMin, 1.0) else 1.0
	}
	for (ad in coresets.arms) {
		val aIdxArr = ad.armIdx
		if (aIdxArr != null && ad.m > 0) {
			val dgA = DoubleArray(ad.m) { 1.0 }
			for (m in 0 until ad.m) {
				val idx = aIdxArr[m]
				val g = if (idx in 0 until nFull) smoothDamper[idx] else 1.0
				dgA[m] = if (g.isFinite()) g.coerceIn(gMin, 1.0) else 1.0
			}
			ad.damperGain = dgA
		}
	}
	return lowerDamperGain
}

internal class WristCand(
	val lua: Double,
	val lla: Double,
	val rmsInCm: Double,
	val svOkCond: Double,
	val flexOk: Boolean,
	val pwPerArm: Array<DoubleArray>,
	val phiPerArm: DoubleArray,
)

internal fun UnifiedCalibrationSolver.isWristCandGeomValid(c: WristCand): Boolean {
	if (!c.rmsInCm.isFinite() || !c.lua.isFinite() || !c.lla.isFinite()) return false
	for (i in c.phiPerArm.indices) {
		if (!c.phiPerArm[i].isFinite()) return false
	}
	return c.rmsInCm <= 4.0 && c.lua in 0.152..0.448 && c.lla in 0.152..0.448
}

internal fun UnifiedCalibrationSolver.isWristCandValid(c: WristCand): Boolean = isWristCandGeomValid(c) && c.svOkCond < 1000.0 && c.flexOk

internal fun UnifiedCalibrationSolver.areAllPwFinite(pwPerArm: Array<DoubleArray>): Boolean {
	for (aIdx in pwPerArm.indices) {
		val pw = pwPerArm[aIdx]
		for (k in pw.indices) {
			if (!pw[k].isFinite()) return false
		}
	}
	return true
}

internal fun UnifiedCalibrationSolver.evalArmPhiScore(
	phiCand: Double,
	ma: Int,
	pw: DoubleArray,
	pSh0: DoubleArray,
	rChY: DoubleArray,
	rtUaY0: DoubleArray,
	rtUaY1: DoubleArray,
	rtUaY2: DoubleArray,
	w: DoubleArray,
	sw: Double,
	dShN: Double,
	lUaN: Double,
	muDMax: Double,
	dists: DoubleArray,
): Double {
	val cg = cos(phiCand)
	val sg = sin(phiCand)
	var muD = 0.0
	for (m in 0 until ma) {
		val u0 = rtUaY0[m]
		val u1 = rtUaY1[m]
		val u2 = rtUaY2[m]
		val sx = pSh0[m * 3 + 0] - dShN * rChY[m * 3 + 0]
		val sy = pSh0[m * 3 + 1] - dShN * rChY[m * 3 + 1]
		val sz = pSh0[m * 3 + 2] - dShN * rChY[m * 3 + 2]
		val dx = pw[m * 3 + 0] - (sx - (cg * u0 + sg * u2) * lUaN)
		val dy = pw[m * 3 + 1] - (sy - u1 * lUaN)
		val dz = pw[m * 3 + 2] - (sz - (-sg * u0 + cg * u2) * lUaN)
		val dn = sqrt(dx * dx + dy * dy + dz * dz)
		dists[m] = dn
		muD += dn * w[m]
	}
	muD /= sw
	var varD = 0.0
	for (m in 0 until ma) {
		val d = dists[m] - muD
		varD += d * d * w[m]
	}
	varD /= sw
	val pen = max(0.0, 0.16 - muD) * max(0.0, 0.16 - muD) + max(0.0, muD - muDMax) * max(0.0, muD - muDMax)
	return varD + 2.0 * pen
}

internal fun UnifiedCalibrationSolver.refineArmPhiForWrist(
	ma: Int,
	pw: DoubleArray,
	pSh0: DoubleArray,
	rChY: DoubleArray,
	rtUaY0: DoubleArray,
	rtUaY1: DoubleArray,
	rtUaY2: DoubleArray,
	w: DoubleArray,
	sw: Double,
	s1Phi: Double,
	dShN: Double,
	lUaN: Double,
	muDMax: Double,
	grid36: DoubleArray,
): Double {
	val dists = DoubleArray(ma)
	var bestPhi = s1Phi
	var bestSc = Double.POSITIVE_INFINITY
	for (g in 0 until 36) {
		val dPhi = IkMath.wrapRad(grid36[g] - s1Phi)
		val sc = evalArmPhiScore(grid36[g], ma, pw, pSh0, rChY, rtUaY0, rtUaY1, rtUaY2, w, sw, dShN, lUaN, muDMax, dists) +
			0.002 *
			dPhi *
			dPhi
		if (sc < bestSc) {
			bestSc = sc
			bestPhi = grid36[g]
		}
	}
	val coarsePhi = bestPhi
	for (df in -9..9) {
		val candPhi = IkMath.wrapRad(coarsePhi + df * IkDefaults.DEG_TO_RAD)
		val dPhi = IkMath.wrapRad(candPhi - s1Phi)
		val sc = evalArmPhiScore(candPhi, ma, pw, pSh0, rChY, rtUaY0, rtUaY1, rtUaY2, w, sw, dShN, lUaN, muDMax, dists) +
			0.002 *
			dPhi *
			dPhi
		if (sc < bestSc) {
			bestSc = sc
			bestPhi = candPhi
		}
	}
	return bestPhi
}

internal fun UnifiedCalibrationSolver.runWristIrlsGn(
	nG: Int,
	totalM: Int,
	pSh0A: DoubleArray,
	rChYA: DoubleArray,
	rChXA: DoubleArray,
	rtUaY0A: DoubleArray,
	rtUaY1A: DoubleArray,
	rtUaY2A: DoubleArray,
	armOfObs: IntArray,
	pwA: DoubleArray,
	pwPerArm: Array<DoubleArray>,
	phiPerArm: DoubleArray,
	lUaN: Double,
	lLaN: Double,
	dShN: Double,
	wShN: Double,
	hY: Double,
	hZ: Double,
	useUnprojCtrl: Boolean,
	sigWShCm: Double,
): WristCand {
	val mObs = totalM
	val rUaYA = DoubleArray(mObs * 3)
	var lua = lUaN
	var lla = lLaN
	var sd = dShN
	var dWSh = 0.0
	val nDim = 4 + nG
	val hN = DoubleArray(nDim * nDim)
	val lN = DoubleArray(nDim * nDim)
	val gN = DoubleArray(nDim)
	val stepN = DoubleArray(nDim)
	val jRow = DoubleArray(nDim)
	val cpArm = DoubleArray(nG)
	val spArm = DoubleArray(nG)
	val pSd = ((0.15 * mObs) / (4.5 * 4.5)) * 100.0 * 100.0
	val pWSh = ((0.15 * mObs) / (sigWShCm * sigWShCm)) * 100.0 * 100.0
	val resArr = DoubleArray(mObs)
	val absResArr = DoubleArray(mObs)
	val absScratch = DoubleArray(mObs)
	val j0Arr = DoubleArray(mObs)
	val j2Arr = DoubleArray(mObs)
	val j3Arr = DoubleArray(mObs)
	val jPhiArr = DoubleArray(mObs)

	for (it in 0 until 20) {
		for (aIdx in 0 until nG) {
			cpArm[aIdx] = cos(phiPerArm[aIdx])
			spArm[aIdx] = sin(phiPerArm[aIdx])
		}
		val dEffCur = if (useUnprojCtrl) hypot(lla + hZ, hY) else lla
		val j1Lla = if (useUnprojCtrl) -100.0 * (lla + hZ) / max(dEffCur, 1e-6) else -100.0
		for (i in 0 until mObs) {
			val o = i * 3
			val aIdx = armOfObs[i]
			val u0 = rtUaY0A[i]
			val u1 = rtUaY1A[i]
			val u2 = rtUaY2A[i]
			val ry0 = cpArm[aIdx] * u0 + spArm[aIdx] * u2
			val ry1 = u1
			val ry2 = -spArm[aIdx] * u0 + cpArm[aIdx] * u2
			rUaYA[o + 0] = ry0
			rUaYA[o + 1] = ry1
			rUaYA[o + 2] = ry2
			val vx = pwA[o + 0] - (pSh0A[o + 0] + dWSh * rChXA[o + 0] - sd * rChYA[o + 0] - lua * ry0)
			val vy = pwA[o + 1] - (pSh0A[o + 1] + dWSh * rChXA[o + 1] - sd * rChYA[o + 1] - lua * ry1)
			val vz = pwA[o + 2] - (pSh0A[o + 2] + dWSh * rChXA[o + 2] - sd * rChYA[o + 2] - lua * ry2)
			val norm = sqrt(vx * vx + vy * vy + vz * vz).coerceAtLeast(1e-6)
			val ux = vx / norm
			val uy = vy / norm
			val uz = vz / norm
			val resCm = (norm - dEffCur) * 100.0
			resArr[i] = resCm
			absResArr[i] = abs(resCm)
			j0Arr[i] = (ux * ry0 + uy * ry1 + uz * ry2) * 100.0
			j2Arr[i] = (ux * rChYA[o + 0] + uy * rChYA[o + 1] + uz * rChYA[o + 2]) * 100.0
			j3Arr[i] = -(ux * rChXA[o + 0] + uy * rChXA[o + 1] + uz * rChXA[o + 2]) * 100.0
			jPhiArr[i] = lua * (ux * ry2 - uz * ry0) * 100.0
		}
		System.arraycopy(absResArr, 0, absScratch, 0, mObs)
		val medAbs = IkMath.medianInPlace(absScratch, mObs)
		val scaleC = max(2.8, 2.0 * 1.4826 * medAbs)
		hN.fill(0.0)
		gN.fill(0.0)
		hN[2 * nDim + 2] = pSd
		gN[2] = pSd * (sd - dShN)
		hN[3 * nDim + 3] = pWSh
		gN[3] = pWSh * dWSh
		for (i in 0 until mObs) {
			val r = resArr[i]
			val wt = if (it < 4) {
				1.0 / sqrt(1.0 + (r / 2.5) * (r / 2.5))
			} else {
				val u = r / scaleC
				1.0 / (1.0 + u * u)
			}
			jRow.fill(0.0)
			jRow[0] = j0Arr[i]
			jRow[1] = j1Lla
			jRow[2] = j2Arr[i]
			jRow[3] = j3Arr[i]
			jRow[4 + armOfObs[i]] = jPhiArr[i]
			for (a in 0 until nDim) {
				val wja = wt * jRow[a]
				if (wja == 0.0) continue
				gN[a] += wja * r
				val aOff = a * nDim
				for (b in a until nDim) {
					val jb = jRow[b]
					if (jb != 0.0) hN[aOff + b] += wja * jb
				}
			}
		}
		for (a in 0 until nDim) {
			for (b in a + 1 until nDim) {
				hN[b * nDim + a] = hN[a * nDim + b]
			}
		}
		for (a in 0 until 4) hN[a * nDim + a] += 1e-2
		for (a in 4 until nDim) hN[a * nDim + a] += 1.0
		if (!IkMath.solveSpdCholeskyInPlace(nDim, hN, gN, stepN, lN)) break
		val nUa = (lua - stepN[0].coerceIn(-0.04, 0.04)).coerceIn(0.15, 0.45)
		val nLa = (lla - stepN[1].coerceIn(-0.04, 0.04)).coerceIn(0.15, 0.45)
		val nSd = (sd - stepN[2].coerceIn(-0.04, 0.04)).coerceIn(0.04, 0.16)
		val nDWSh = (dWSh - stepN[3].coerceIn(-0.04, 0.04)).coerceIn(0.22 - wShN, 0.55 - wShN)
		var diff = max(max(abs(nUa - lua), abs(nLa - lla)), max(abs(nSd - sd), abs(nDWSh - dWSh)))
		lua = nUa
		lla = nLa
		sd = nSd
		dWSh = nDWSh
		for (aIdx in 0 until nG) {
			val dPhi = stepN[4 + aIdx].coerceIn(-0.25, 0.25)
			phiPerArm[aIdx] = IkMath.wrapRad(phiPerArm[aIdx] - dPhi)
			diff = max(diff, abs(dPhi) * 0.25)
		}
		if (diff < 1e-5) break
	}

	for (aIdx in 0 until nG) {
		cpArm[aIdx] = cos(phiPerArm[aIdx])
		spArm[aIdx] = sin(phiPerArm[aIdx])
	}
	for (i in 0 until mObs) {
		val o = i * 3
		val aIdx = armOfObs[i]
		val u0 = rtUaY0A[i]
		val u1 = rtUaY1A[i]
		val u2 = rtUaY2A[i]
		rUaYA[o + 0] = cpArm[aIdx] * u0 + spArm[aIdx] * u2
		rUaYA[o + 1] = u1
		rUaYA[o + 2] = -spArm[aIdx] * u0 + cpArm[aIdx] * u2
	}

	val dEffFin = if (useUnprojCtrl) hypot(lla + hZ, hY) else lla
	val j1Fin = if (useUnprojCtrl) -100.0 * (lla + hZ) / max(dEffFin, 1e-6) else -100.0
	var g00 = 0.0
	var g01 = 0.0
	var g11 = 0.0
	var bentCount = 0
	for (i in 0 until mObs) {
		val o = i * 3
		val vx = pwA[o + 0] - (pSh0A[o + 0] + dWSh * rChXA[o + 0] - sd * rChYA[o + 0] - lua * rUaYA[o + 0])
		val vy = pwA[o + 1] - (pSh0A[o + 1] + dWSh * rChXA[o + 1] - sd * rChYA[o + 1] - lua * rUaYA[o + 1])
		val vz = pwA[o + 2] - (pSh0A[o + 2] + dWSh * rChXA[o + 2] - sd * rChYA[o + 2] - lua * rUaYA[o + 2])
		val norm = sqrt(vx * vx + vy * vy + vz * vz).coerceAtLeast(1e-6)
		val resCm = (norm - dEffFin) * 100.0
		resArr[i] = resCm
		absResArr[i] = abs(resCm)
		val dotUa = (vx * rUaYA[o + 0] + vy * rUaYA[o + 1] + vz * rUaYA[o + 2]) / norm
		val flexDeg = acos((-dotUa).coerceIn(-1.0, 1.0)) * IkDefaults.RAD_TO_DEG
		if (flexDeg in 65.0..135.0) bentCount++
		val j0 = dotUa * 100.0
		val j1 = j1Fin
		g00 += j0 * j0
		g01 += j0 * j1
		g11 += j1 * j1
	}
	val invM = 1.0 / max(1, mObs).toDouble()
	val m00 = g00 * invM
	val m01 = g01 * invM
	val m11 = g11 * invM
	val tr = m00 + m11
	val df = m00 - m11
	val disc = sqrt(max(0.0, df * df + 4.0 * m01 * m01))
	val sv0 = sqrt(max(0.0, 0.5 * (tr + disc)))
	val sv1 = sqrt(max(0.0, 0.5 * (tr - disc)))
	val cond = if (sv1 > 1e-6) sv0 / sv1 else 999.0

	System.arraycopy(absResArr, 0, absScratch, 0, mObs)
	val medAbs = IkMath.medianInPlace(absScratch, mObs)
	val inlierCut = max(6.0, 3.0 * medAbs)
	var errSqIn = 0.0
	var inCnt = 0
	var errSqAll = 0.0
	for (i in 0 until mObs) {
		val e = resArr[i]
		errSqAll += e * e
		if (absResArr[i] <= inlierCut) {
			errSqIn += e * e
			inCnt++
		}
	}
	val rmsInCm = if (inCnt > 0) sqrt(errSqIn / inCnt) else sqrt(errSqAll / max(1, mObs))
	val svOkCond = if (sv1 >= 12.0 && cond <= 12.0) cond else (1000.0 + cond)
	val floorBent = if (nG >= 2) 8 else 6
	val capBent = if (nG >= 2) 12 else 6
	val reqBent = min(capBent, max(floorBent, ceil(0.10 * mObs).toInt()))
	return WristCand(lua, lla, rmsInCm, svOkCond, bentCount >= reqBent, pwPerArm, phiPerArm)
}

internal fun UnifiedCalibrationSolver.evalWristCandidate(
	group: List<ArmCoresetData>,
	totalM: Int,
	pSh0PerArm: Array<DoubleArray>,
	rChYPerArm: Array<DoubleArray>,
	rChXPerArm: Array<DoubleArray>,
	rtUaY0PerArm: Array<DoubleArray>,
	rtUaY1PerArm: Array<DoubleArray>,
	rtUaY2PerArm: Array<DoubleArray>,
	swPerArm: DoubleArray,
	s1PhiPerArm: DoubleArray,
	pSh0A: DoubleArray,
	rChYA: DoubleArray,
	rChXA: DoubleArray,
	rtUaY0A: DoubleArray,
	rtUaY1A: DoubleArray,
	rtUaY2A: DoubleArray,
	armOfObs: IntArray,
	grid36: DoubleArray,
	lUaN: Double,
	lLaN: Double,
	dShN: Double,
	wShN: Double,
	hY: Double,
	hZ: Double,
	sigWShCm: Double,
	flipExpectedZ: Boolean,
	useOpticalZero: Boolean,
	useUnprojCtrl: Boolean = false,
): WristCand {
	val nG = group.size
	val pwPerArm = Array(nG) { DoubleArray(group[it].m * 3) }
	val phiPerArm = DoubleArray(nG)
	val pwA = DoubleArray(totalM * 3)
	val muDMax = if (useUnprojCtrl) 0.62 else 0.50
	var mObs = 0

	for (aIdx in 0 until nG) {
		val ad = group[aIdx]
		val ma = ad.m
		val pw = pwPerArm[aIdx]
		val rh = ad.rHand
		val nr = ad.needReset
		for (m in 0 until ma) {
			val po = m * 3
			if (useOpticalZero || useUnprojCtrl || rh == null || nr == null) {
				pw[po + 0] = ad.pHand[po + 0]
				pw[po + 1] = ad.pHand[po + 1]
				pw[po + 2] = ad.pHand[po + 2]
			} else {
				val useNegZ = if (flipExpectedZ) !nr[m] else nr[m]
				val oz = if (useNegZ) -hZ else +hZ
				val ro = m * 9
				pw[po + 0] = ad.pHand[po + 0] + rh[ro + 1] * hY + rh[ro + 2] * oz
				pw[po + 1] = ad.pHand[po + 1] + rh[ro + 4] * hY + rh[ro + 5] * oz
				pw[po + 2] = ad.pHand[po + 2] + rh[ro + 7] * hY + rh[ro + 8] * oz
			}
		}
		phiPerArm[aIdx] = refineArmPhiForWrist(
			ma, pw, pSh0PerArm[aIdx], rChYPerArm[aIdx],
			rtUaY0PerArm[aIdx], rtUaY1PerArm[aIdx], rtUaY2PerArm[aIdx],
			ad.w, swPerArm[aIdx], s1PhiPerArm[aIdx], dShN, lUaN, muDMax, grid36,
		)
		System.arraycopy(pw, 0, pwA, mObs * 3, ma * 3)
		mObs += ma
	}
	return runWristIrlsGn(
		nG, totalM, pSh0A, rChYA, rChXA, rtUaY0A, rtUaY1A, rtUaY2A, armOfObs,
		pwA, pwPerArm, phiPerArm, lUaN, lLaN, dShN, wShN, hY, hZ, useUnprojCtrl, sigWShCm,
	)
}

internal fun UnifiedCalibrationSolver.tryRefineErgonomicGripCand(
	winner: WristCand,
	pickedFlipZ: Boolean,
	group: List<ArmCoresetData>,
	totalM: Int,
	pSh0PerArm: Array<DoubleArray>,
	rChYPerArm: Array<DoubleArray>,
	rtUaY0PerArm: Array<DoubleArray>,
	rtUaY1PerArm: Array<DoubleArray>,
	rtUaY2PerArm: Array<DoubleArray>,
	swPerArm: DoubleArray,
	s1PhiPerArm: DoubleArray,
	pSh0A: DoubleArray,
	rChYA: DoubleArray,
	rChXA: DoubleArray,
	rtUaY0A: DoubleArray,
	rtUaY1A: DoubleArray,
	rtUaY2A: DoubleArray,
	armOfObs: IntArray,
	grid36: DoubleArray,
	lUaN: Double,
	lLaN: Double,
	dShN: Double,
	wShN: Double,
	hY: Double,
	hZ: Double,
	sigWShCm: Double,
): WristCand {
	val dHand = hypot(hY, hZ)
	if (dHand <= 1e-4) return winner
	val nG = group.size
	var sumU0 = 0.0
	var sumU1 = 0.0
	var sumU2 = 0.0
	val wLuaInit = winner.lua
	for (aIdx in 0 until nG) {
		val ad = group[aIdx]
		val rh = ad.rHand ?: continue
		val nr = ad.needReset ?: continue
		val ma = ad.m
		val phiU = winner.phiPerArm[aIdx]
		val cp = cos(phiU)
		val sp = sin(phiU)
		val pSh0 = pSh0PerArm[aIdx]
		val rChY = rChYPerArm[aIdx]
		val rtUaY0 = rtUaY0PerArm[aIdx]
		val rtUaY1 = rtUaY1PerArm[aIdx]
		val rtUaY2 = rtUaY2PerArm[aIdx]
		for (m in 0 until ma) {
			val u0 = rtUaY0[m]
			val u1 = rtUaY1[m]
			val u2 = rtUaY2[m]
			val ry0 = cp * u0 + sp * u2
			val ry1 = u1
			val ry2 = -sp * u0 + cp * u2
			val po = m * 3
			val vx = (pSh0[po + 0] - dShN * rChY[po + 0] - wLuaInit * ry0) - ad.pHand[po + 0]
			val vy = (pSh0[po + 1] - dShN * rChY[po + 1] - wLuaInit * ry1) - ad.pHand[po + 1]
			val vz = (pSh0[po + 2] - dShN * rChY[po + 2] - wLuaInit * ry2) - ad.pHand[po + 2]
			val vn = sqrt(vx * vx + vy * vy + vz * vz).coerceAtLeast(1e-6)
			val ux = vx / vn
			val uy = vy / vn
			val uz = vz / vn
			val ro = m * 9
			val lx = rh[ro + 0] * ux + rh[ro + 3] * uy + rh[ro + 6] * uz
			val ly = rh[ro + 1] * ux + rh[ro + 4] * uy + rh[ro + 7] * uz
			val lz = rh[ro + 2] * ux + rh[ro + 5] * uy + rh[ro + 8] * uz
			val useNegZ = if (pickedFlipZ) !nr[m] else nr[m]
			val sgnZ = if (useNegZ) 1.0 else -1.0
			val wm = ad.w[m]
			sumU0 += (-ad.sign * lx) * wm
			sumU1 += ly * wm
			sumU2 += (sgnZ * lz) * wm
		}
	}
	val uNorm = sqrt(sumU0 * sumU0 + sumU1 * sumU1 + sumU2 * sumU2)
	if (uNorm <= 1e-6) return winner
	val cx = sumU0 / uNorm
	val cy = sumU1 / uNorm
	val cz = sumU2 / uNorm
	val cosAng = (cy * (hY / dHand) + cz * (-hZ / dHand)).coerceIn(-1.0, 1.0)
	val angDeg = acos(cosAng) * IkDefaults.RAD_TO_DEG
	if (angDeg !in 5.0..40.0 || cz >= -0.35) return winner

	val pwAdpt = Array(nG) { DoubleArray(group[it].m * 3) }
	val phiAdpt = DoubleArray(nG)
	val pwAdptA = DoubleArray(totalM * 3)
	var mObs = 0
	for (aIdx in 0 until nG) {
		val ad = group[aIdx]
		val rh = ad.rHand ?: return winner
		val nr = ad.needReset ?: return winner
		val ma = ad.m
		val pw = pwAdpt[aIdx]
		val ox = -ad.sign * cx * dHand
		val oy = cy * dHand
		for (m in 0 until ma) {
			val useNegZ = if (pickedFlipZ) !nr[m] else nr[m]
			val oz = if (useNegZ) cz * dHand else -cz * dHand
			val po = m * 3
			val ro = m * 9
			pw[po + 0] = ad.pHand[po + 0] + rh[ro + 0] * ox + rh[ro + 1] * oy + rh[ro + 2] * oz
			pw[po + 1] = ad.pHand[po + 1] + rh[ro + 3] * ox + rh[ro + 4] * oy + rh[ro + 5] * oz
			pw[po + 2] = ad.pHand[po + 2] + rh[ro + 6] * ox + rh[ro + 7] * oy + rh[ro + 8] * oz
		}
		phiAdpt[aIdx] = refineArmPhiForWrist(
			ma, pw, pSh0PerArm[aIdx], rChYPerArm[aIdx],
			rtUaY0PerArm[aIdx], rtUaY1PerArm[aIdx], rtUaY2PerArm[aIdx],
			ad.w, swPerArm[aIdx], s1PhiPerArm[aIdx], dShN, lUaN, 0.50, grid36,
		)
		System.arraycopy(pw, 0, pwAdptA, mObs * 3, ma * 3)
		mObs += ma
	}
	val candAdpt = runWristIrlsGn(
		nG, totalM, pSh0A, rChYA, rChXA, rtUaY0A, rtUaY1A, rtUaY2A, armOfObs,
		pwAdptA, pwAdpt, phiAdpt, lUaN, lLaN, dShN, wShN, hY, hZ, useUnprojCtrl = false, sigWShCm = sigWShCm,
	)
	val adptRatio = candAdpt.lla / candAdpt.lua.coerceAtLeast(1e-6)
	val adptCondOk = if (isWristCandValid(winner)) isWristCandValid(candAdpt) else isWristCandGeomValid(candAdpt)
	if (adptCondOk &&
		adptRatio in 0.62..1.25 &&
		candAdpt.rmsInCm < winner.rmsInCm - 1e-4 &&
		areAllPwFinite(candAdpt.pwPerArm)
	) {
		return candAdpt
	}
	return winner
}

/** Precomputes curved-spine shoulder pivot and chest frame axes for wrist-target selection. */
internal fun UnifiedCalibrationSolver.precomputeArmShoulderForWrist(
	ad: ArmCoresetData,
	s1Init: S1InitResult,
	lNeckN: Double,
	lHeadN: Double,
	wShN: Double,
	ryChL: DoubleArray,
	ryChR: DoubleArray,
	outPSh0: DoubleArray,
	outRChY: DoubleArray,
	outRChX: DoubleArray,
) {
	val ma = ad.m
	if (ma <= 0) return
	val rTmp1 = DoubleArray(9)
	val rChA = DoubleArray(9)
	val v3 = DoubleArray(3)
	val rtHp = ad.rtHip
	val useCs = ad.hasRtHip && rtHp != null
	val rtWa = ad.rtWa
	val useWaCs = useCs && ad.hasRtWa && rtWa != null
	val ryHpL = if (useCs) DoubleArray(9) else null
	val ryHpR = if (useCs) DoubleArray(9) else null
	val ryWaL = if (useWaCs) DoubleArray(9) else null
	val ryWaR = if (useWaCs) DoubleArray(9) else null
	val rHpA = if (useCs) DoubleArray(9) else null
	val rWaA = if (useCs) DoubleArray(9) else null
	val rh9 = if (useCs) DoubleArray(9) else null
	val rsl63 = if (useCs) DoubleArray(63) else null
	val out4 = if (useCs) DoubleArray(4) else null
	if (useCs && ryHpL != null && ryHpR != null) {
		val psi0 = s1Init.psiBody0
		val phiHp = s1Init.phiInit[SLOT_HIP]
		IkMath.rotYMat3(phiHp, ryHpL, 0)
		IkMath.rotYMat3(psi0 - phiHp, ryHpR, 0)
		if (useWaCs && ryWaL != null && ryWaR != null) {
			val phiWa = s1Init.phiInit[SLOT_WAIST]
			IkMath.rotYMat3(phiWa, ryWaL, 0)
			IkMath.rotYMat3(psi0 - phiWa, ryWaR, 0)
		}
	}
	val dgArr = ad.damperGain
	val hw = 0.5 * ad.sign * wShN
	val hs = 0.5 * ad.sign
	for (m in 0 until ma) {
		val mo = m * 9
		val po = m * 3
		IkMath.mat3Mul(ryChL, 0, ad.rtCh, mo, rTmp1, 0)
		IkMath.mat3Mul(rTmp1, 0, ryChR, 0, rChA, 0)
		val pnx: Double
		val pny: Double
		val pnz: Double
		val col1x: Double
		val col1y: Double
		val col1z: Double
		if (useCs && ryHpL != null && ryHpR != null && rHpA != null && rWaA != null && rh9 != null && rsl63 != null && out4 != null) {
			IkMath.mat3Mul(ryHpL, 0, rtHp, mo, rTmp1, 0)
			IkMath.mat3Mul(rTmp1, 0, ryHpR, 0, rHpA, 0)
			if (useWaCs && ryWaL != null && ryWaR != null) {
				IkMath.mat3Mul(ryWaL, 0, rtWa, mo, rTmp1, 0)
				IkMath.mat3Mul(rTmp1, 0, ryWaR, 0, rWaA, 0)
			} else {
				IkMath.slerpMat3(rHpA, 0, rChA, 0, 0.68, rWaA, 0, rTmp1, v3)
			}
			System.arraycopy(ad.rHmd, mo, rh9, 0, 9)
			System.arraycopy(rHpA, 0, rsl63, 0, 9)
			System.arraycopy(rWaA, 0, rsl63, 9, 9)
			System.arraycopy(rChA, 0, rsl63, 18, 9)
			AnalyticalSmoothSpine.computeRawDeltasRad(rh9, rsl63, out4)
			val dg = if (dgArr != null && m < dgArr.size) dgArr[m] else 1.0
			val dn = out4[0] * dg
			val dc = out4[2] * dg
			val cn = cos(dn)
			val sn = sin(dn)
			val cc = cos(dc)
			val sc = sin(dc)
			val nkY0 = rh9[1] * cn + rh9[2] * sn
			val nkY1 = rh9[4] * cn + rh9[5] * sn
			val nkY2 = rh9[7] * cn + rh9[8] * sn
			pnx = ad.pHmd[po + 0] + lHeadN * rh9[2] - lNeckN * nkY0
			pny = ad.pHmd[po + 1] + lHeadN * rh9[5] - lNeckN * nkY1
			pnz = ad.pHmd[po + 2] + lHeadN * rh9[8] - lNeckN * nkY2
			col1x = rChA[1] * cc + rChA[2] * sc
			col1y = rChA[4] * cc + rChA[5] * sc
			col1z = rChA[7] * cc + rChA[8] * sc
		} else {
			IkMath.mat3MulVec(ad.rHmd, mo, 0.0, -lNeckN, lHeadN, v3, 0)
			pnx = ad.pHmd[po + 0] + v3[0]
			pny = ad.pHmd[po + 1] + v3[1]
			pnz = ad.pHmd[po + 2] + v3[2]
			col1x = rChA[1]
			col1y = rChA[4]
			col1z = rChA[7]
		}
		outPSh0[po + 0] = pnx + hw * rChA[0]
		outPSh0[po + 1] = pny + hw * rChA[3]
		outPSh0[po + 2] = pnz + hw * rChA[6]
		outRChY[po + 0] = col1x
		outRChY[po + 1] = col1y
		outRChY[po + 2] = col1z
		outRChX[po + 0] = hs * rChA[0]
		outRChX[po + 1] = hs * rChA[3]
		outRChX[po + 2] = hs * rChA[6]
	}
}

/**
 * 3-candidate wrist selector (`CTRL_EXPECTED`, `CTRL_FLIPPED`, `OPTICAL_ZERO`) executed on the
 * compact arm coreset (`<= 160` balls/side) when optional hand rotations are supplied.
 * Evaluates each arm independently, projects `ad.pHand` in place onto wrist center
 * (`ad.usesWristPos = true`) only when projection succeeds cleanly, and refreshes
 * `s1Init.phiInit` / `s1Init.dyInit` for that upper-arm slot.
 */
internal fun UnifiedCalibrationSolver.resolveArmWristTargets(
	coresets: ChainCoresets,
	s1Init: S1InitResult,
	config: SolveConfig,
) {
	for (ad in coresets.arms) ad.usesWristPos = false
	if (coresets.arms.isEmpty()) return

	val bonesN = config.initialBoneLengthsM
	val lHeadN = finiteBone(bonesN, BONE_HEAD, 0.10)
	val lNeckN = finiteBone(bonesN, BONE_NECK, 0.10)
	val wShN = finiteBone(bonesN, BONE_SHOULDERS_WIDTH, 0.35)
	val dShN = finiteBone(bonesN, BONE_SHOULDERS_DISTANCE, 0.08)
	val lUaN = finiteBone(bonesN, BONE_UPPER_ARM, 0.26).coerceIn(0.16, 0.44)
	val lLaN = finiteBone(bonesN, BONE_LOWER_ARM, 0.26).coerceIn(0.16, 0.44)
	val hY = config.handOffsetY
	val hZ = config.handOffsetZ
	if (abs(hZ) <= 1e-6 && abs(hY) <= 1e-6) {
		for (ad in coresets.arms) ad.usesWristPos = true
		return
	}
	val psiBody0 = s1Init.psiBody0
	val phiCh = s1Init.phiInit[SLOT_CHEST]

	val ryChL = DoubleArray(9)
	val ryChR = DoubleArray(9)
	val v3 = DoubleArray(3)
	IkMath.rotYMat3(phiCh, ryChL, 0)
	IkMath.rotYMat3(psiBody0 - phiCh, ryChR, 0)
	val grid36 = DoubleArray(36) { -PI + 2.0 * PI * it / 36.0 }
	val ryUaL = DoubleArray(9)
	val ryUaR = DoubleArray(9)
	val rUaBase = DoubleArray(9)
	val sigWShCm = if (isCustomCalibratedShouldersWidth(config.priorStatus, wShN)) 0.25 else 7.0

	// Bilateral joint fit whenever >= 2 arms have usable hand rotations; independent per-arm fit otherwise
	val rotArms = coresets.arms.filter { it.m >= 6 && it.handRotUsable && it.rHand != null && it.needReset != null }
	val armGroups = ArrayList<List<ArmCoresetData>>(coresets.arms.size)
	if (rotArms.size >= 2) {
		armGroups.add(rotArms)
		for (ad in coresets.arms) {
			if (ad.m >= 6 && ad !in rotArms) armGroups.add(listOf(ad))
		}
	} else {
		for (ad in coresets.arms) {
			if (ad.m >= 6) armGroups.add(listOf(ad))
		}
	}

	for (group in armGroups) {
		val nG = group.size
		val totalM = group.sumOf { it.m }
		if (totalM < 6) continue
		val hasRot = group.all { it.handRotUsable && it.rHand != null && it.needReset != null }

		// Precompute shoulder base pSh0, chest Y axis, and signed half-width chest X axis per arm in group
		val pSh0PerArm = Array(nG) { DoubleArray(group[it].m * 3) }
		val rChYPerArm = Array(nG) { DoubleArray(group[it].m * 3) }
		val rChXPerArm = Array(nG) { DoubleArray(group[it].m * 3) }
		val rtUaY0PerArm = Array(nG) { aIdx -> DoubleArray(group[aIdx].m) { group[aIdx].rtUa[it * 9 + 1] } }
		val rtUaY1PerArm = Array(nG) { aIdx -> DoubleArray(group[aIdx].m) { group[aIdx].rtUa[it * 9 + 4] } }
		val rtUaY2PerArm = Array(nG) { aIdx -> DoubleArray(group[aIdx].m) { group[aIdx].rtUa[it * 9 + 7] } }
		val swPerArm = DoubleArray(nG) { group[it].w.sum() + 1e-9 }
		val s1PhiPerArm = DoubleArray(nG) { s1Init.phiInit[group[it].slot] }
		val pSh0A = DoubleArray(totalM * 3)
		val rChYA = DoubleArray(totalM * 3)
		val rChXA = DoubleArray(totalM * 3)
		val rtUaY0A = DoubleArray(totalM)
		val rtUaY1A = DoubleArray(totalM)
		val rtUaY2A = DoubleArray(totalM)
		val armOfObs = IntArray(totalM)
		var mObsAll = 0
		for (aIdx in 0 until nG) {
			val ad = group[aIdx]
			val pSh0 = pSh0PerArm[aIdx]
			val rChY = rChYPerArm[aIdx]
			val rChX = rChXPerArm[aIdx]
			val rtUaY0 = rtUaY0PerArm[aIdx]
			val rtUaY1 = rtUaY1PerArm[aIdx]
			val rtUaY2 = rtUaY2PerArm[aIdx]
			precomputeArmShoulderForWrist(ad, s1Init, lNeckN, lHeadN, wShN, ryChL, ryChR, pSh0, rChY, rChX)
			for (m in 0 until ad.m) {
				val dst = mObsAll * 3
				pSh0A[dst + 0] = pSh0[m * 3 + 0]
				pSh0A[dst + 1] = pSh0[m * 3 + 1]
				pSh0A[dst + 2] = pSh0[m * 3 + 2]
				rChYA[dst + 0] = rChY[m * 3 + 0]
				rChYA[dst + 1] = rChY[m * 3 + 1]
				rChYA[dst + 2] = rChY[m * 3 + 2]
				rChXA[dst + 0] = rChX[m * 3 + 0]
				rChXA[dst + 1] = rChX[m * 3 + 1]
				rChXA[dst + 2] = rChX[m * 3 + 2]
				rtUaY0A[mObsAll] = rtUaY0[m]
				rtUaY1A[mObsAll] = rtUaY1[m]
				rtUaY2A[mObsAll] = rtUaY2[m]
				armOfObs[mObsAll] = aIdx
				mObsAll++
			}
		}

		var winner: WristCand
		var pickedCtrlWithRot = false
		var pickedFlipZ = false
		if (!hasRot) {
			val candOptical = evalWristCandidate(
				group, totalM, pSh0PerArm, rChYPerArm, rChXPerArm, rtUaY0PerArm, rtUaY1PerArm, rtUaY2PerArm,
				swPerArm, s1PhiPerArm, pSh0A, rChYA, rChXA, rtUaY0A, rtUaY1A, rtUaY2A, armOfObs, grid36,
				lUaN, lLaN, dShN, wShN, hY, hZ, sigWShCm, flipExpectedZ = false, useOpticalZero = true,
			)
			val candCtrl = evalWristCandidate(
				group, totalM, pSh0PerArm, rChYPerArm, rChXPerArm, rtUaY0PerArm, rtUaY1PerArm, rtUaY2PerArm,
				swPerArm, s1PhiPerArm, pSh0A, rChYA, rChXA, rtUaY0A, rtUaY1A, rtUaY2A, armOfObs, grid36,
				lUaN, lLaN, dShN, wShN, hY, hZ, sigWShCm, flipExpectedZ = false, useOpticalZero = false, useUnprojCtrl = true,
			)
			val optRatio = candOptical.lla / candOptical.lua.coerceAtLeast(1e-6)
			val ctrlRatio = candCtrl.lla / candCtrl.lua.coerceAtLeast(1e-6)
			val pickOptical = isWristCandGeomValid(candOptical) &&
				optRatio in 0.55..1.25 &&
				(
					!isWristCandGeomValid(candCtrl) ||
						(ctrlRatio !in 0.65..1.25 && candOptical.rmsInCm <= candCtrl.rmsInCm + 0.3) ||
						candOptical.rmsInCm + 0.25 < candCtrl.rmsInCm
					)
			if (!pickOptical) continue
			winner = candOptical
		} else {
			val candExpected = evalWristCandidate(
				group, totalM, pSh0PerArm, rChYPerArm, rChXPerArm, rtUaY0PerArm, rtUaY1PerArm, rtUaY2PerArm,
				swPerArm, s1PhiPerArm, pSh0A, rChYA, rChXA, rtUaY0A, rtUaY1A, rtUaY2A, armOfObs, grid36,
				lUaN, lLaN, dShN, wShN, hY, hZ, sigWShCm, flipExpectedZ = false, useOpticalZero = false,
			)
			val candFlipped = evalWristCandidate(
				group, totalM, pSh0PerArm, rChYPerArm, rChXPerArm, rtUaY0PerArm, rtUaY1PerArm, rtUaY2PerArm,
				swPerArm, s1PhiPerArm, pSh0A, rChYA, rChXA, rtUaY0A, rtUaY1A, rtUaY2A, armOfObs, grid36,
				lUaN, lLaN, dShN, wShN, hY, hZ, sigWShCm, flipExpectedZ = true, useOpticalZero = false,
			)
			val expRatio = candExpected.lla / candExpected.lua.coerceAtLeast(1e-6)
			val flipRatio = candFlipped.lla / candFlipped.lua.coerceAtLeast(1e-6)
			val pickFlipped = isWristCandGeomValid(candFlipped) &&
				flipRatio in 0.65..1.25 &&
				(
					!isWristCandGeomValid(candExpected) ||
						(expRatio !in 0.60..1.25 && candFlipped.rmsInCm <= candExpected.rmsInCm + 0.3) ||
						(candFlipped.rmsInCm + 0.25 < candExpected.rmsInCm)
					)
			val bestCtrl = if (pickFlipped) candFlipped else candExpected
			val candOptical = evalWristCandidate(
				group, totalM, pSh0PerArm, rChYPerArm, rChXPerArm, rtUaY0PerArm, rtUaY1PerArm, rtUaY2PerArm,
				swPerArm, s1PhiPerArm, pSh0A, rChYA, rChXA, rtUaY0A, rtUaY1A, rtUaY2A, armOfObs, grid36,
				lUaN, lLaN, dShN, wShN, hY, hZ, sigWShCm, flipExpectedZ = false, useOpticalZero = true,
			)
			val ctrlRatio = bestCtrl.lla / bestCtrl.lua.coerceAtLeast(1e-6)
			val optRatio = candOptical.lla / candOptical.lua.coerceAtLeast(1e-6)
			winner = if (!isWristCandGeomValid(bestCtrl)) {
				if (isWristCandValid(candOptical) || candOptical.rmsInCm + 0.5 < bestCtrl.rmsInCm) candOptical else bestCtrl
			} else {
				val pickOptical = isWristCandValid(candOptical) &&
					optRatio in 0.55..1.25 &&
					(
						(ctrlRatio !in 0.68..1.18 && candOptical.rmsInCm <= bestCtrl.rmsInCm + 0.3) ||
							candOptical.rmsInCm + 0.8 < bestCtrl.rmsInCm ||
							(bestCtrl.rmsInCm > 1.0 && candOptical.rmsInCm < 0.6 * bestCtrl.rmsInCm)
						)
				if (pickOptical) candOptical else bestCtrl
			}
			if (winner === bestCtrl) {
				pickedCtrlWithRot = true
				pickedFlipZ = pickFlipped
			}
		}

		if (!isWristCandGeomValid(winner)) continue
		if (!areAllPwFinite(winner.pwPerArm)) continue

		if (pickedCtrlWithRot) {
			winner = tryRefineErgonomicGripCand(
				winner, pickedFlipZ, group, totalM,
				pSh0PerArm, rChYPerArm, rtUaY0PerArm, rtUaY1PerArm, rtUaY2PerArm,
				swPerArm, s1PhiPerArm, pSh0A, rChYA, rChXA, rtUaY0A, rtUaY1A, rtUaY2A,
				armOfObs, grid36, lUaN, lLaN, dShN, wShN, hY, hZ, sigWShCm,
			)
		}

		// Commit winning wrist positions in place for this arm group and refresh S1 upper-arm phi / dy
		for (aIdx in 0 until nG) {
			val ad = group[aIdx]
			val ma = ad.m
			val pSh0 = pSh0PerArm[aIdx]
			val rChY = rChYPerArm[aIdx]
			val rtUaY0A = rtUaY0PerArm[aIdx]
			val rtUaY1A = rtUaY1PerArm[aIdx]
			val rtUaY2A = rtUaY2PerArm[aIdx]
			System.arraycopy(winner.pwPerArm[aIdx], 0, ad.pHand, 0, ma * 3)
			ad.usesWristPos = true
			val phiUa = winner.phiPerArm[aIdx]
			s1Init.phiInit[ad.slot] = phiUa

			val cpU = cos(phiUa)
			val spU = sin(phiUa)
			val vFaHat = DoubleArray(ma * 3)
			val wBend = DoubleArray(ma)
			var sumBend = 0.0
			for (m in 0 until ma) {
				val u0 = rtUaY0A[m]
				val u1 = rtUaY1A[m]
				val u2 = rtUaY2A[m]
				val uwx = cpU * u0 + spU * u2
				val uwy = u1
				val uwz = -spU * u0 + cpU * u2
				val sx = pSh0[m * 3 + 0] - dShN * rChY[m * 3 + 0]
				val sy = pSh0[m * 3 + 1] - dShN * rChY[m * 3 + 1]
				val sz = pSh0[m * 3 + 2] - dShN * rChY[m * 3 + 2]
				val fx = ad.pHand[m * 3 + 0] - (sx - uwx * winner.lua)
				val fy = ad.pHand[m * 3 + 1] - (sy - uwy * winner.lua)
				val fz = ad.pHand[m * 3 + 2] - (sz - uwz * winner.lua)
				val fn = sqrt(fx * fx + fy * fy + fz * fz) + 1e-9
				val fhx = fx / fn
				val fhy = fy / fn
				val fhz = fz / fn
				vFaHat[m * 3 + 0] = fhx
				vFaHat[m * 3 + 1] = fhy
				vFaHat[m * 3 + 2] = fhz
				val cosEl = ((-uwx) * fhx + (-uwy) * fhy + (-uwz) * fhz).coerceIn(-1.0, 1.0)
				val wb = (1.0 - cosEl * cosEl) * ad.w[m]
				wBend[m] = wb
				sumBend += wb
			}
			if (sumBend > 0.2) {
				IkMath.rotYMat3(phiUa, ryUaL, 0)
				var bestDy = s1Init.dyInit[ad.slot]
				var bestC = Double.POSITIVE_INFINITY
				for (g in 0 until 36) {
					val dy = grid36[g]
					IkMath.rotYMat3(psiBody0 + dy - phiUa, ryUaR, 0)
					val rx0 = ryUaR[0]
					val rx1 = ryUaR[3]
					val rx2 = ryUaR[6]
					val nz0 = -ryUaR[2]
					val nz1 = -ryUaR[5]
					val nz2 = -ryUaR[8]
					var cVal = 0.0
					for (m in 0 until ma) {
						IkMath.mat3Mul(ryUaL, 0, ad.rtUa, m * 9, rUaBase, 0)
						IkMath.mat3MulVec(rUaBase, 0, rx0, rx1, rx2, v3, 0)
						val fhx = vFaHat[m * 3 + 0]
						val fhy = vFaHat[m * 3 + 1]
						val fhz = vFaHat[m * 3 + 2]
						val orth = v3[0] * fhx + v3[1] * fhy + v3[2] * fhz
						IkMath.mat3MulVec(rUaBase, 0, nz0, nz1, nz2, v3, 0)
						val backPen = max(0.0, -(v3[0] * fhx + v3[1] * fhy + v3[2] * fhz))
						cVal += wBend[m] * (orth * orth + 1.5 * backPen * backPen)
					}
					if (cVal < bestC) {
						bestC = cVal
						bestDy = dy
					}
				}
				s1Init.dyInit[ad.slot] = bestDy
			}
		}
	}
}

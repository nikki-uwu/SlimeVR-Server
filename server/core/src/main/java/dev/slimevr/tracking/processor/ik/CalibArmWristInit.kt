package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.BONE_HEAD
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.BONE_LOWER_ARM
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.BONE_NECK
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.BONE_SHOULDERS_DISTANCE
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.BONE_SHOULDERS_WIDTH
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.BONE_UPPER_ARM
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.PreprocessedStream
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_CHEST
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_HIP
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_L_UA
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_R_UA
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_WAIST
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SolveConfig
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

// -----------------------------------------------------------------------
// Stage 1D: Upper-Arm S^1 Azimuth Init & Wrist-Target / Ergonomic Grip Resolver
// -----------------------------------------------------------------------

private class WristGroupGeom(
	val group: List<ArmCoresetData>,
	val totalM: Int,
	val armOff: IntArray,
	val armLen: IntArray,
	val armOfObs: IntArray,
	val pSh0: DoubleArray,
	val rChY: DoubleArray,
	val rChX: DoubleArray,
	val rtUaY0: DoubleArray,
	val rtUaY1: DoubleArray,
	val rtUaY2: DoubleArray,
	val sw: DoubleArray,
	val s1Phi: DoubleArray,
	val lUaN: Double,
	val lLaN: Double,
	val dShN: Double,
	val wShN: Double,
	val hY: Double,
	val hZ: Double,
	val sigWShCm: Double,
) {
	val nG: Int get() = group.size
}

private class WristCand(
	val lua: Double,
	val lla: Double,
	val rmsInCm: Double,
	val mapRmsCm: Double,
	val svOkCond: Double,
	val flexOk: Boolean,
	val pwA: DoubleArray,
	val phiPerArm: DoubleArray,
)

private fun isWristCandGeomValid(c: WristCand): Boolean {
	if (!c.rmsInCm.isFinite() || !c.lua.isFinite() || !c.lla.isFinite()) return false
	for (i in c.phiPerArm.indices) {
		if (!c.phiPerArm[i].isFinite()) return false
	}
	return c.rmsInCm <= 4.0 && c.lua in 0.152..0.448 && c.lla in 0.152..0.448
}

private fun isWristCandValid(c: WristCand): Boolean = isWristCandGeomValid(c) && c.svOkCond < 1000.0 && c.flexOk

private fun areAllPwFinite(pwA: DoubleArray): Boolean {
	for (k in pwA.indices) {
		if (!pwA[k].isFinite()) return false
	}
	return true
}

/**
 * Shared weighted forearm-sphere distance-variance + `[muDMin, muDMax]` bound penalty
 * for one arm slice `[geomOff, geomOff + ma)` against `pw[pwOff * 3 ..]`.
 */
private fun evalArmPhiScore(
	phiCand: Double,
	pSh0: DoubleArray,
	rChY: DoubleArray?,
	dShN: Double,
	rtUaY0: DoubleArray,
	rtUaY1: DoubleArray,
	rtUaY2: DoubleArray,
	pw: DoubleArray,
	w: DoubleArray,
	sw: Double,
	geomOff: Int,
	pwOff: Int,
	ma: Int,
	lUaN: Double,
	muDMin: Double,
	muDMax: Double,
	dists: DoubleArray,
): Double {
	val cg = cos(phiCand)
	val sg = sin(phiCand)
	var muD = 0.0
	for (m in 0 until ma) {
		val gi = geomOff + m
		val go = gi * 3
		val po = (pwOff + m) * 3
		val u0 = rtUaY0[gi]
		val u1 = rtUaY1[gi]
		val u2 = rtUaY2[gi]
		val sx = if (rChY != null) pSh0[go + 0] - dShN * rChY[go + 0] else pSh0[go + 0]
		val sy = if (rChY != null) pSh0[go + 1] - dShN * rChY[go + 1] else pSh0[go + 1]
		val sz = if (rChY != null) pSh0[go + 2] - dShN * rChY[go + 2] else pSh0[go + 2]
		val dx = pw[po + 0] - (sx - (cg * u0 + sg * u2) * lUaN)
		val dy = pw[po + 1] - (sy - u1 * lUaN)
		val dz = pw[po + 2] - (sz - (-sg * u0 + cg * u2) * lUaN)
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
	val penLo = max(0.0, muDMin - muD)
	val penHi = max(0.0, muD - muDMax)
	return varD + 2.0 * (penLo * penLo + penHi * penHi)
}

/**
 * Shared bent-elbow humeral roll `dyInit` 36-point `S^1` search with circular 3-point
 * parabolic sub-grid polish (`< 0.05 deg`).
 */
private fun searchBentElbowDyS1(
	ad: ArmCoresetData,
	pSh0: DoubleArray,
	rChY: DoubleArray?,
	dShN: Double,
	rtUaY0: DoubleArray,
	rtUaY1: DoubleArray,
	rtUaY2: DoubleArray,
	geomOff: Int,
	lUa: Double,
	phiUa: Double,
	psiBody0: Double,
	grid36: DoubleArray,
	fallbackDy: Double,
): Double {
	val ma = ad.m
	val cpU = cos(phiUa)
	val spU = sin(phiUa)
	val d0 = DoubleArray(ma)
	val d2 = DoubleArray(ma)
	val wBend = DoubleArray(ma)
	val rUaBase = DoubleArray(9)
	var sumBend = 0.0
	for (m in 0 until ma) {
		val gi = geomOff + m
		val go = gi * 3
		val po = m * 3
		val u0 = rtUaY0[gi]
		val u1 = rtUaY1[gi]
		val u2 = rtUaY2[gi]
		val uwx = cpU * u0 + spU * u2
		val uwy = u1
		val uwz = -spU * u0 + cpU * u2
		val sx = if (rChY != null) pSh0[go + 0] - dShN * rChY[go + 0] else pSh0[go + 0]
		val sy = if (rChY != null) pSh0[go + 1] - dShN * rChY[go + 1] else pSh0[go + 1]
		val sz = if (rChY != null) pSh0[go + 2] - dShN * rChY[go + 2] else pSh0[go + 2]
		val fx = ad.pHand[po + 0] - (sx - uwx * lUa)
		val fy = ad.pHand[po + 1] - (sy - uwy * lUa)
		val fz = ad.pHand[po + 2] - (sz - uwz * lUa)
		val fn = sqrt(fx * fx + fy * fy + fz * fz) + 1e-9
		val fhx = fx / fn
		val fhy = fy / fn
		val fhz = fz / fn
		val cosEl = ((-uwx) * fhx + (-uwy) * fhy + (-uwz) * fhz).coerceIn(-1.0, 1.0)
		val wb = (1.0 - cosEl * cosEl) * ad.w[m]
		wBend[m] = wb
		sumBend += wb
		mulRyLeftMat3(cpU, spU, ad.rtUa, m * 9, rUaBase, 0)
		d0[m] = rUaBase[0] * fhx + rUaBase[3] * fhy + rUaBase[6] * fhz
		d2[m] = rUaBase[2] * fhx + rUaBase[5] * fhy + rUaBase[8] * fhz
	}
	if (sumBend <= 0.2) return fallbackDy
	checkCalculation()
	val dyCosts = DoubleArray(36)
	var bestG = 0
	var bestC = Double.POSITIVE_INFINITY
	for (g in 0 until 36) {
		val ang = psiBody0 + grid36[g] - phiUa
		val cR = cos(ang)
		val sR = sin(ang)
		var cVal = 0.0
		for (m in 0 until ma) {
			val orth = d0[m] * cR - d2[m] * sR
			val backPen = max(0.0, d0[m] * sR + d2[m] * cR)
			cVal += wBend[m] * (orth * orth + 1.5 * backPen * backPen)
		}
		dyCosts[g] = cVal
		if (cVal < bestC) {
			bestC = cVal
			bestG = g
		}
	}
	return refineCircularGridMin(grid36, dyCosts, bestG)
}

internal fun UnifiedCalibrationSolver.initUpperArmAzimuths(
	proc: PreprocessedStream,
	coresets: ChainCoresets,
	activeSet: Set<Int>,
	quarantined: BooleanArray,
	firstSpliceBreakS1: Double,
	usePreBreakSvf: Boolean,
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
	val rTmp1 = DoubleArray(9)
	val rChA = DoubleArray(9)
	val v3 = DoubleArray(3)
	val phiCosts = DoubleArray(36)

	for (sideIdx in 0 until 2) {
		checkCalculation()
		val uaK = if (sideIdx == 0) SLOT_L_UA else SLOT_R_UA
		if (uaK !in activeSet) continue
		val ad = armBySide[sideIdx]
		if (ad != null && ad.m >= 5 && SLOT_CHEST in activeSet) {
			val ma = ad.m
			val pShA = DoubleArray(ma * 3)
			val rtUaY0 = DoubleArray(ma)
			val rtUaY1 = DoubleArray(ma)
			val rtUaY2 = DoubleArray(ma)
			val phiCh = phiInit[SLOT_CHEST]
			val cChL = cos(phiCh)
			val sChL = sin(phiCh)
			val cChR = cos(psiBody0 - phiCh)
			val sChR = sin(psiBody0 - phiCh)
			var sw = 1e-9
			for (m in 0 until ma) {
				mulRyLeftMat3(cChL, sChL, ad.rtCh, m * 9, rTmp1, 0)
				mulRyRightMat3(rTmp1, 0, cChR, sChR, rChA, 0)
				IkMath.mat3MulVec(ad.rHmd, m * 9, 0.0, -lNeckN, lHeadN, v3, 0)
				val pnx = ad.pHmd[m * 3 + 0] + v3[0]
				val pny = ad.pHmd[m * 3 + 1] + v3[1]
				val pnz = ad.pHmd[m * 3 + 2] + v3[2]
				IkMath.mat3MulVec(rChA, 0, 0.5 * ad.sign * wShN, -dShN, 0.0, v3, 0)
				pShA[m * 3 + 0] = pnx + v3[0]
				pShA[m * 3 + 1] = pny + v3[1]
				pShA[m * 3 + 2] = pnz + v3[2]
				rtUaY0[m] = ad.rtUa[m * 9 + 1]
				rtUaY1[m] = ad.rtUa[m * 9 + 4]
				rtUaY2[m] = ad.rtUa[m * 9 + 7]
				sw += ad.w[m]
			}
			val dists = DoubleArray(ma)
			var bestG = 0
			var bestScore = Double.POSITIVE_INFINITY
			for (g in 0 until 36) {
				val sc = evalArmPhiScore(
					grid36[g], pShA, null, 0.0, rtUaY0, rtUaY1, rtUaY2,
					ad.pHand, ad.w, sw, 0, 0, ma, lUaN, 0.18, 0.55, dists,
				)
				phiCosts[g] = sc
				if (sc < bestScore) {
					bestScore = sc
					bestG = g
				}
			}
			val phiUa = refineCircularGridMin(grid36, phiCosts, bestG)
			phiInit[uaK] = phiUa
			dyInit[uaK] = searchBentElbowDyS1(
				ad, pShA, null, 0.0, rtUaY0, rtUaY1, rtUaY2, 0,
				lUaN, phiUa, psiBody0, grid36, dyInit[uaK],
			)
		} else if (SLOT_CHEST in activeSet) {
			computeSvfRelYaw(
				proc, coresets, activeSet, quarantined, firstSpliceBreakS1, usePreBreakSvf,
				mS, phiInit, pfScratch, SLOT_CHEST, uaK, svfOut,
			)
			phiInit[uaK] = svfOut[0]
		}
	}
}

private fun evalWristArmPhiScore(
	geom: WristGroupGeom,
	aIdx: Int,
	phiCand: Double,
	pwA: DoubleArray,
	muDMax: Double,
	dists: DoubleArray,
): Double {
	val off = geom.armOff[aIdx]
	return evalArmPhiScore(
		phiCand, geom.pSh0, geom.rChY, geom.dShN,
		geom.rtUaY0, geom.rtUaY1, geom.rtUaY2, pwA, geom.group[aIdx].w, geom.sw[aIdx],
		off, off, geom.armLen[aIdx], geom.lUaN, 0.16, muDMax, dists,
	)
}

/**
 * Coarse 36-point basin selection (gently tethered to `s1Phi`) followed by an untethered
 * `+-9 deg` 1-degree fine sweep and circular 3-point parabolic polish (`< 0.05 deg`).
 */
private fun refineArmPhiForWrist(
	geom: WristGroupGeom,
	aIdx: Int,
	pwA: DoubleArray,
	muDMax: Double,
	grid36: DoubleArray,
): Double {
	val s1Phi = geom.s1Phi[aIdx]
	val dists = DoubleArray(geom.armLen[aIdx])

	var coarsePhi = s1Phi
	var bestCoarse = Double.POSITIVE_INFINITY
	for (g in 0 until 36) {
		val dPhi = IkMath.wrapRad(grid36[g] - s1Phi)
		val sc = evalWristArmPhiScore(geom, aIdx, grid36[g], pwA, muDMax, dists) + 0.002 * dPhi * dPhi
		if (sc < bestCoarse) {
			bestCoarse = sc
			coarsePhi = grid36[g]
		}
	}

	val fineCosts = DoubleArray(19)
	var bestIdx = 9
	var bestFine = Double.POSITIVE_INFINITY
	for (idx in 0 until 19) {
		val candPhi = IkMath.wrapRad(coarsePhi + (idx - 9) * IkDefaults.DEG_TO_RAD)
		val sc = evalWristArmPhiScore(geom, aIdx, candPhi, pwA, muDMax, dists)
		fineCosts[idx] = sc
		if (sc < bestFine) {
			bestFine = sc
			bestIdx = idx
		}
	}
	val centerPhi = IkMath.wrapRad(coarsePhi + (bestIdx - 9) * IkDefaults.DEG_TO_RAD)
	val cPrev = if (bestIdx > 0) {
		fineCosts[bestIdx - 1]
	} else {
		evalWristArmPhiScore(geom, aIdx, IkMath.wrapRad(coarsePhi - 10.0 * IkDefaults.DEG_TO_RAD), pwA, muDMax, dists)
	}
	val cNext = if (bestIdx < 18) {
		fineCosts[bestIdx + 1]
	} else {
		evalWristArmPhiScore(geom, aIdx, IkMath.wrapRad(coarsePhi + 10.0 * IkDefaults.DEG_TO_RAD), pwA, muDMax, dists)
	}
	return refineCircular3Pt(centerPhi, IkDefaults.DEG_TO_RAD, cPrev, fineCosts[bestIdx], cNext)
}

private fun scoreWristSolution(
	geom: WristGroupGeom,
	pwA: DoubleArray,
	phiPerArm: DoubleArray,
	lua: Double,
	lla: Double,
	sd: Double,
	dWSh: Double,
	useUnprojCtrl: Boolean,
	rUaYA: DoubleArray,
	resArr: DoubleArray,
	absResArr: DoubleArray,
	absScratch: DoubleArray,
): WristCand {
	val nG = geom.nG
	val mObs = geom.totalM
	val cpArm = DoubleArray(nG) { cos(phiPerArm[it]) }
	val spArm = DoubleArray(nG) { sin(phiPerArm[it]) }
	val armOfObs = geom.armOfObs
	val pSh0A = geom.pSh0
	val rChYA = geom.rChY
	val rChXA = geom.rChX
	val rtUaY0A = geom.rtUaY0
	val rtUaY1A = geom.rtUaY1
	val rtUaY2A = geom.rtUaY2

	val dEffFin = if (useUnprojCtrl) hypot(lla + geom.hZ, geom.hY) else lla
	val j1Fin = if (useUnprojCtrl) -100.0 * (lla + geom.hZ) / max(dEffFin, 1e-6) else -100.0
	var g00 = 0.0
	var g01 = 0.0
	var g11 = 0.0
	var bentCount = 0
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
		val resCm = (norm - dEffFin) * 100.0
		resArr[i] = resCm
		absResArr[i] = abs(resCm)
		val dotUa = (vx * ry0 + vy * ry1 + vz * ry2) / norm
		val flexDeg = acos((-dotUa).coerceIn(-1.0, 1.0)) * IkDefaults.RAD_TO_DEG
		if (flexDeg in 65.0..135.0) bentCount++
		val j0 = dotUa * 100.0
		g00 += j0 * j0
		g01 += j0 * j1Fin
		g11 += j1Fin * j1Fin
	}
	val invM = 1.0 / max(1, mObs).toDouble()
	val svd4 = DoubleArray(4)
	IkMath.svd2x2ScatterInto(g00 * invM, g01 * invM, g11 * invM, svd4)
	val sv0 = sqrt(svd4[2])
	val sv1 = sqrt(svd4[3])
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
	// MAP-consistent score combining inlier forearm-sphere RMS with the exact Gaussian shoulder
	// priors (`4.5 cm` on `shouldersDistance`, `sigWShCm` on `shouldersWidth`, scaled to 2.5 cm
	// data sigma) so a wrong Vive-wand offset cannot cheat `rmsInCm` by distorting `(sd, dWSh)`.
	val zSd = (sd - geom.dShN) * 100.0 / 4.5
	val zWSh = dWSh * 100.0 / geom.sigWShCm
	val mapRmsCm = sqrt(rmsInCm * rmsInCm + 6.25 * 0.15 * (zSd * zSd + zWSh * zWSh))
	val svOkCond = if (sv1 >= 12.0 && cond <= 12.0) cond else (1000.0 + cond)
	// Fix B capped reqBent: min(12, max(8, ceil(0.10 * total))) for 2 arms; 6 for 1 arm
	val floorBent = if (nG >= 2) 8 else 6
	val capBent = if (nG >= 2) 12 else 6
	val reqBent = min(capBent, max(floorBent, ceil(0.10 * mObs).toInt()))
	return WristCand(lua, lla, rmsInCm, mapRmsCm, svOkCond, bentCount >= reqBent, pwA, phiPerArm)
}

private fun runWristIrlsGn(
	geom: WristGroupGeom,
	pwA: DoubleArray,
	phiPerArm: DoubleArray,
	useUnprojCtrl: Boolean,
): WristCand {
	val nG = geom.nG
	val mObs = geom.totalM
	val rUaYA = DoubleArray(mObs * 3)
	var lua = geom.lUaN
	var lla = geom.lLaN
	var sd = geom.dShN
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
	val pWSh = ((0.15 * mObs) / (geom.sigWShCm * geom.sigWShCm)) * 100.0 * 100.0
	val resArr = DoubleArray(mObs)
	val absResArr = DoubleArray(mObs)
	val absScratch = DoubleArray(mObs)
	val j0Arr = DoubleArray(mObs)
	val j2Arr = DoubleArray(mObs)
	val j3Arr = DoubleArray(mObs)
	val jPhiArr = DoubleArray(mObs)
	val armOfObs = geom.armOfObs
	val pSh0A = geom.pSh0
	val rChYA = geom.rChY
	val rChXA = geom.rChX
	val rtUaY0A = geom.rtUaY0
	val rtUaY1A = geom.rtUaY1
	val rtUaY2A = geom.rtUaY2

	for (it in 0 until 20) {
		checkCalculation()
		for (aIdx in 0 until nG) {
			cpArm[aIdx] = cos(phiPerArm[aIdx])
			spArm[aIdx] = sin(phiPerArm[aIdx])
		}
		val dEffCur = if (useUnprojCtrl) hypot(lla + geom.hZ, geom.hY) else lla
		val j1Lla = if (useUnprojCtrl) -100.0 * (lla + geom.hZ) / max(dEffCur, 1e-6) else -100.0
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
		gN[2] = pSd * (sd - geom.dShN)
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
		val nDWSh = (dWSh - stepN[3].coerceIn(-0.04, 0.04)).coerceIn(0.22 - geom.wShN, 0.55 - geom.wShN)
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

	return scoreWristSolution(
		geom, pwA, phiPerArm, lua, lla, sd, dWSh, useUnprojCtrl,
		rUaYA, resArr, absResArr, absScratch,
	)
}

private fun evalWristCandidate(
	geom: WristGroupGeom,
	grid36: DoubleArray,
	flipExpectedZ: Boolean,
	useOpticalZero: Boolean,
	useUnprojCtrl: Boolean = false,
): WristCand {
	checkCalculation()
	val nG = geom.nG
	val phiPerArm = DoubleArray(nG)
	val pwA = DoubleArray(geom.totalM * 3)
	val muDMax = if (useUnprojCtrl) 0.62 else 0.50
	val hY = geom.hY
	val hZ = geom.hZ

	for (aIdx in 0 until nG) {
		val ad = geom.group[aIdx]
		val ma = geom.armLen[aIdx]
		val off = geom.armOff[aIdx]
		val rh = ad.rHand
		val nr = ad.needReset
		for (m in 0 until ma) {
			val srcO = m * 3
			val dstO = (off + m) * 3
			if (useOpticalZero || useUnprojCtrl || rh == null || nr == null) {
				pwA[dstO + 0] = ad.pHand[srcO + 0]
				pwA[dstO + 1] = ad.pHand[srcO + 1]
				pwA[dstO + 2] = ad.pHand[srcO + 2]
			} else {
				val useNegZ = if (flipExpectedZ) !nr[m] else nr[m]
				val oz = if (useNegZ) -hZ else +hZ
				val ro = m * 9
				pwA[dstO + 0] = ad.pHand[srcO + 0] + rh[ro + 1] * hY + rh[ro + 2] * oz
				pwA[dstO + 1] = ad.pHand[srcO + 1] + rh[ro + 4] * hY + rh[ro + 5] * oz
				pwA[dstO + 2] = ad.pHand[srcO + 2] + rh[ro + 7] * hY + rh[ro + 8] * oz
			}
		}
		phiPerArm[aIdx] = refineArmPhiForWrist(geom, aIdx, pwA, muDMax, grid36)
	}
	return runWristIrlsGn(geom, pwA, phiPerArm, useUnprojCtrl)
}

/**
 * Single pass of mirror-symmetric ergonomic controller grip estimation (`c_hat`) from `src`.
 * For 1-arm groups (`nG == 1`), lateral `cx` is zeroed so single-controller lateral noise
 * cannot alias into `(wSh, dy)`; 2-arm (`nG == 2`) Quest Pro `c_hat` is untouched.
 */
private fun estimateErgonomicGripCand(
	src: WristCand,
	pickedFlipZ: Boolean,
	geom: WristGroupGeom,
	grid36: DoubleArray,
	dHand: Double,
): WristCand? {
	val nG = geom.nG
	var sumU0 = 0.0
	var sumU1 = 0.0
	var sumU2 = 0.0
	val wLuaInit = src.lua
	val dShN = geom.dShN
	for (aIdx in 0 until nG) {
		val ad = geom.group[aIdx]
		val rh = ad.rHand ?: continue
		val nr = ad.needReset ?: continue
		val ma = geom.armLen[aIdx]
		val off = geom.armOff[aIdx]
		val phiU = src.phiPerArm[aIdx]
		val cp = cos(phiU)
		val sp = sin(phiU)
		for (m in 0 until ma) {
			val gi = off + m
			val go = gi * 3
			val po = m * 3
			val u0 = geom.rtUaY0[gi]
			val u1 = geom.rtUaY1[gi]
			val u2 = geom.rtUaY2[gi]
			val ry0 = cp * u0 + sp * u2
			val ry1 = u1
			val ry2 = -sp * u0 + cp * u2
			val vx = (geom.pSh0[go + 0] - dShN * geom.rChY[go + 0] - wLuaInit * ry0) - ad.pHand[po + 0]
			val vy = (geom.pSh0[go + 1] - dShN * geom.rChY[go + 1] - wLuaInit * ry1) - ad.pHand[po + 1]
			val vz = (geom.pSh0[go + 2] - dShN * geom.rChY[go + 2] - wLuaInit * ry2) - ad.pHand[po + 2]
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
	// Bug #5 (1-arm): zero lateral cx so unilateral grip noise cannot overfit (wSh, dy)
	if (nG == 1) sumU0 = 0.0
	val uNorm = sqrt(sumU0 * sumU0 + sumU1 * sumU1 + sumU2 * sumU2)
	if (uNorm <= 1e-6) return null
	val cx = sumU0 / uNorm
	val cy = sumU1 / uNorm
	val cz = sumU2 / uNorm
	val cosAng = (cy * (geom.hY / dHand) + cz * (-geom.hZ / dHand)).coerceIn(-1.0, 1.0)
	val angDeg = acos(cosAng) * IkDefaults.RAD_TO_DEG
	if (angDeg !in 5.0..40.0 || cz >= -0.35) return null

	val phiAdpt = DoubleArray(nG)
	val pwAdptA = DoubleArray(geom.totalM * 3)
	for (aIdx in 0 until nG) {
		val ad = geom.group[aIdx]
		val rh = ad.rHand ?: return null
		val nr = ad.needReset ?: return null
		val ma = geom.armLen[aIdx]
		val off = geom.armOff[aIdx]
		val ox = -ad.sign * cx * dHand
		val oy = cy * dHand
		for (m in 0 until ma) {
			val useNegZ = if (pickedFlipZ) !nr[m] else nr[m]
			val oz = if (useNegZ) cz * dHand else -cz * dHand
			val srcO = m * 3
			val dstO = (off + m) * 3
			val ro = m * 9
			pwAdptA[dstO + 0] = ad.pHand[srcO + 0] + rh[ro + 0] * ox + rh[ro + 1] * oy + rh[ro + 2] * oz
			pwAdptA[dstO + 1] = ad.pHand[srcO + 1] + rh[ro + 3] * ox + rh[ro + 4] * oy + rh[ro + 5] * oz
			pwAdptA[dstO + 2] = ad.pHand[srcO + 2] + rh[ro + 6] * ox + rh[ro + 7] * oy + rh[ro + 8] * oz
		}
		phiAdpt[aIdx] = refineArmPhiForWrist(geom, aIdx, pwAdptA, 0.50, grid36)
	}
	return runWristIrlsGn(geom, pwAdptA, phiAdpt, useUnprojCtrl = false)
}

private fun isBetterErgonomicCand(cand: WristCand?, best: WristCand, winValid: Boolean): Boolean {
	if (cand == null || !areAllPwFinite(cand.pwA)) return false
	val ratio = cand.lla / cand.lua.coerceAtLeast(1e-6)
	val condOk = if (winValid) isWristCandValid(cand) else isWristCandGeomValid(cand)
	return condOk && ratio in 0.62..1.25 && cand.mapRmsCm < best.mapRmsCm - 1e-4
}

/**
 * 2-pass alternating ergonomic controller grip refinement (`c_hat` -> `(phi, L)` -> `c_hat`).
 * Pass 1 pulls `phi` out of any spurious Vive-wand local basin caused by angled grips (e.g.
 * Quest Pro ~24 deg pitch); Pass 2 re-estimates `c_hat` from the uncorrupted Pass-1 elbows.
 * Keeps all strict physical guards (`ang in [5, 40]`, `cz < -0.35`, `ratio in [0.62, 1.25]`,
 * `mapRms < best.mapRms - 1e-4`).
 */
private fun tryRefineErgonomicGripCand(
	winner: WristCand,
	pickedFlipZ: Boolean,
	geom: WristGroupGeom,
	grid36: DoubleArray,
): WristCand {
	checkCalculation()
	val dHand = hypot(geom.hY, geom.hZ)
	if (dHand <= 1e-4) return winner
	val cand1 = estimateErgonomicGripCand(winner, pickedFlipZ, geom, grid36, dHand) ?: return winner
	val cand2 = if (isWristCandGeomValid(cand1) && areAllPwFinite(cand1.pwA)) {
		estimateErgonomicGripCand(cand1, pickedFlipZ, geom, grid36, dHand)
	} else {
		null
	}
	val winValid = isWristCandValid(winner)
	var best = winner
	if (isBetterErgonomicCand(cand1, best, winValid)) best = cand1
	if (cand2 != null && isBetterErgonomicCand(cand2, best, winValid)) best = cand2
	return best
}

/** Precomputes curved-spine shoulder pivot and chest frame axes directly into a flat slice. */
private fun precomputeArmShoulderForWrist(
	ad: ArmCoresetData,
	s1Init: S1InitResult,
	lNeckN: Double,
	lHeadN: Double,
	wShN: Double,
	cChL: Double,
	sChL: Double,
	cChR: Double,
	sChR: Double,
	outPSh0: DoubleArray,
	outRChY: DoubleArray,
	outRChX: DoubleArray,
	outOffObs: Int,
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
	val rHpA = if (useCs) DoubleArray(9) else null
	val rWaA = if (useCs) DoubleArray(9) else null
	val rh9 = if (useCs) DoubleArray(9) else null
	val rsl27 = if (useCs) DoubleArray(27) else null
	val out4 = if (useCs) DoubleArray(4) else null
	val psi0 = s1Init.psiBody0
	val phiHp = s1Init.phiInit[SLOT_HIP]
	val cHpL = if (useCs) cos(phiHp) else 1.0
	val sHpL = if (useCs) sin(phiHp) else 0.0
	val cHpR = if (useCs) cos(psi0 - phiHp) else 1.0
	val sHpR = if (useCs) sin(psi0 - phiHp) else 0.0
	val phiWa = s1Init.phiInit[SLOT_WAIST]
	val cWaL = if (useWaCs) cos(phiWa) else 1.0
	val sWaL = if (useWaCs) sin(phiWa) else 0.0
	val cWaR = if (useWaCs) cos(psi0 - phiWa) else 1.0
	val sWaR = if (useWaCs) sin(psi0 - phiWa) else 0.0
	val dgArr = ad.damperGain
	val hw = 0.5 * ad.sign * wShN
	val hs = 0.5 * ad.sign
	for (m in 0 until ma) {
		val mo = m * 9
		val po = m * 3
		val dst = (outOffObs + m) * 3
		mulRyLeftMat3(cChL, sChL, ad.rtCh, mo, rTmp1, 0)
		mulRyRightMat3(rTmp1, 0, cChR, sChR, rChA, 0)
		val pnx: Double
		val pny: Double
		val pnz: Double
		val col1x: Double
		val col1y: Double
		val col1z: Double
		if (useCs && rHpA != null && rWaA != null && rh9 != null && rsl27 != null && out4 != null) {
			mulRyLeftMat3(cHpL, sHpL, rtHp, mo, rTmp1, 0)
			mulRyRightMat3(rTmp1, 0, cHpR, sHpR, rHpA, 0)
			if (useWaCs) {
				mulRyLeftMat3(cWaL, sWaL, rtWa, mo, rTmp1, 0)
				mulRyRightMat3(rTmp1, 0, cWaR, sWaR, rWaA, 0)
			} else {
				IkMath.slerpMat3(rHpA, 0, rChA, 0, 0.68, rWaA, 0, rTmp1, v3)
			}
			System.arraycopy(ad.rHmd, mo, rh9, 0, 9)
			System.arraycopy(rHpA, 0, rsl27, 0, 9)
			System.arraycopy(rWaA, 0, rsl27, 9, 9)
			System.arraycopy(rChA, 0, rsl27, 18, 9)
			CalibrationSig28.computeRawDeltasRad(rh9, rsl27, out4)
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
		outPSh0[dst + 0] = pnx + hw * rChA[0]
		outPSh0[dst + 1] = pny + hw * rChA[3]
		outPSh0[dst + 2] = pnz + hw * rChA[6]
		outRChY[dst + 0] = col1x
		outRChY[dst + 1] = col1y
		outRChY[dst + 2] = col1z
		outRChX[dst + 0] = hs * rChA[0]
		outRChX[dst + 1] = hs * rChA[3]
		outRChX[dst + 2] = hs * rChA[6]
	}
}

private fun buildWristGroupGeom(
	group: List<ArmCoresetData>,
	totalM: Int,
	s1Init: S1InitResult,
	lNeckN: Double,
	lHeadN: Double,
	wShN: Double,
	dShN: Double,
	lUaN: Double,
	lLaN: Double,
	hY: Double,
	hZ: Double,
	sigWShCm: Double,
	cChL: Double,
	sChL: Double,
	cChR: Double,
	sChR: Double,
): WristGroupGeom {
	val nG = group.size
	val armOff = IntArray(nG)
	val armLen = IntArray(nG)
	val armOfObs = IntArray(totalM)
	val pSh0 = DoubleArray(totalM * 3)
	val rChY = DoubleArray(totalM * 3)
	val rChX = DoubleArray(totalM * 3)
	val rtUaY0 = DoubleArray(totalM)
	val rtUaY1 = DoubleArray(totalM)
	val rtUaY2 = DoubleArray(totalM)
	val sw = DoubleArray(nG)
	val s1Phi = DoubleArray(nG)
	var obsIdx = 0
	for (aIdx in 0 until nG) {
		val ad = group[aIdx]
		val ma = ad.m
		armOff[aIdx] = obsIdx
		armLen[aIdx] = ma
		s1Phi[aIdx] = s1Init.phiInit[ad.slot]
		precomputeArmShoulderForWrist(
			ad, s1Init, lNeckN, lHeadN, wShN, cChL, sChL, cChR, sChR,
			pSh0, rChY, rChX, obsIdx,
		)
		var sumW = 1e-9
		for (m in 0 until ma) {
			rtUaY0[obsIdx] = ad.rtUa[m * 9 + 1]
			rtUaY1[obsIdx] = ad.rtUa[m * 9 + 4]
			rtUaY2[obsIdx] = ad.rtUa[m * 9 + 7]
			armOfObs[obsIdx] = aIdx
			sumW += ad.w[m]
			obsIdx++
		}
		sw[aIdx] = sumW
	}
	return WristGroupGeom(
		group, totalM, armOff, armLen, armOfObs, pSh0, rChY, rChX,
		rtUaY0, rtUaY1, rtUaY2, sw, s1Phi, lUaN, lLaN, dShN, wShN, hY, hZ, sigWShCm,
	)
}

/**
 * Selects the winning wrist hypothesis (`CTRL_EXPECTED`, `CTRL_FLIPPED`, `OPTICAL_ZERO`, or
 * `UNPROJ_CTRL`). Writes `[pickedCtrlWithRot, pickedFlipZ]` into `outFlags`.
 */
private fun selectWristWinner(
	geom: WristGroupGeom,
	hasRot: Boolean,
	grid36: DoubleArray,
	outFlags: BooleanArray,
): WristCand? {
	outFlags[0] = false
	outFlags[1] = false
	if (!hasRot) {
		val candOptical = evalWristCandidate(geom, grid36, flipExpectedZ = false, useOpticalZero = true)
		val candCtrl = evalWristCandidate(geom, grid36, flipExpectedZ = false, useOpticalZero = false, useUnprojCtrl = true)
		val optRatio = candOptical.lla / candOptical.lua.coerceAtLeast(1e-6)
		val ctrlRatio = candCtrl.lla / candCtrl.lua.coerceAtLeast(1e-6)
		val pickOptical = isWristCandGeomValid(candOptical) &&
			optRatio in 0.55..1.25 &&
			(
				!isWristCandGeomValid(candCtrl) ||
					(ctrlRatio !in 0.65..1.25 && candOptical.rmsInCm <= candCtrl.rmsInCm + 0.3) ||
					candOptical.rmsInCm + 0.25 < candCtrl.rmsInCm
				)
		return if (pickOptical) candOptical else null
	}
	val candExpected = evalWristCandidate(geom, grid36, flipExpectedZ = false, useOpticalZero = false)
	val candFlipped = evalWristCandidate(geom, grid36, flipExpectedZ = true, useOpticalZero = false)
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
	val candOptical = evalWristCandidate(geom, grid36, flipExpectedZ = false, useOpticalZero = true)
	val ctrlRatio = bestCtrl.lla / bestCtrl.lua.coerceAtLeast(1e-6)
	val optRatio = candOptical.lla / candOptical.lua.coerceAtLeast(1e-6)
	val winner = if (!isWristCandGeomValid(bestCtrl)) {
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
		outFlags[0] = true
		outFlags[1] = pickFlipped
		return winner
	}
	// When falling back off unusable hand rotation to XYZ-only, verify optical wrist vs unprojected
	// controller lever length (mirrors the !hasRot branch) so a corrupt-rotation controller never
	// gets misclassified as a wrist (usesWristPos=true -> dEff=lLa instead of dEffCtrl).
	val candUnproj = evalWristCandidate(geom, grid36, flipExpectedZ = false, useOpticalZero = false, useUnprojCtrl = true)
	val unprojRatio = candUnproj.lla / candUnproj.lua.coerceAtLeast(1e-6)
	val pickOpticalXyz = isWristCandGeomValid(candOptical) &&
		optRatio in 0.55..1.25 &&
		(
			!isWristCandGeomValid(candUnproj) ||
				(unprojRatio !in 0.65..1.25 && candOptical.rmsInCm <= candUnproj.rmsInCm + 0.3) ||
				candOptical.rmsInCm + 0.25 < candUnproj.rmsInCm
			)
	return if (pickOpticalXyz) candOptical else null
}

/**
 * 3-candidate wrist selector (`CTRL_EXPECTED`, `CTRL_FLIPPED`, `OPTICAL_ZERO`) executed on the
 * compact arm coreset (`<= 160` balls/side) when optional hand rotations are supplied.
 * Evaluates bilateral groups when `>= 2` arms have usable hand rotations, projects `ad.pHand`
 * in place onto wrist center (`ad.usesWristPos = true`) when projection succeeds cleanly, and
 * refreshes `s1Init.phiInit` / `s1Init.dyInit` for each solved upper-arm slot.
 */
internal fun UnifiedCalibrationSolver.resolveArmWristTargets(
	coresets: ChainCoresets,
	s1Init: S1InitResult,
	config: SolveConfig,
) {
	for (ad in coresets.arms) {
		ad.usesWristPos = false
		ad.chACtrlIsWrist = false
	}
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
		for (ad in coresets.arms) {
			ad.usesWristPos = true
			ad.chACtrlIsWrist = true
		}
		return
	}
	val psiBody0 = s1Init.psiBody0
	val phiCh = s1Init.phiInit[SLOT_CHEST]
	val cChL = cos(phiCh)
	val sChL = sin(phiCh)
	val cChR = cos(psiBody0 - phiCh)
	val sChR = sin(psiBody0 - phiCh)
	val grid36 = DoubleArray(36) { -PI + 2.0 * PI * it / 36.0 }
	val sigWShCm = if (isCustomCalibratedShouldersWidth(config.priorStatus, wShN)) 0.25 else 7.0

	val rotArms = ArrayList<ArmCoresetData>(coresets.arms.size)
	for (ad in coresets.arms) {
		if (ad.m >= 6 && ad.handRotUsable && ad.rHand != null && ad.needReset != null) rotArms.add(ad)
	}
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

	val flags = BooleanArray(2)
	for (group in armGroups) {
		checkCalculation()
		val nG = group.size
		var totalM = 0
		var hasRot = true
		for (aIdx in 0 until nG) {
			val ad = group[aIdx]
			totalM += ad.m
			if (!ad.handRotUsable || ad.rHand == null || ad.needReset == null) hasRot = false
		}
		if (totalM < 6) continue

		// Bug #5 parity with CalibMapResiduals: a single arm (nG == 1) cannot observe shouldersWidth
		// independently of (phi_ua, lla), so match Stage 3's tight 1-arm wSh prior (~1.3-1.5 cm).
		val groupSigWShCm = if (nG == 1) min(sigWShCm, 1.5) else sigWShCm
		val geom = buildWristGroupGeom(
			group, totalM, s1Init, lNeckN, lHeadN, wShN, dShN, lUaN, lLaN, hY, hZ, groupSigWShCm,
			cChL, sChL, cChR, sChR,
		)
		var winner = selectWristWinner(geom, hasRot, grid36, flags) ?: continue
		if (!isWristCandGeomValid(winner) || !areAllPwFinite(winner.pwA)) continue
		if (flags[0]) {
			winner = tryRefineErgonomicGripCand(winner, flags[1], geom, grid36)
		}

		for (aIdx in 0 until nG) {
			val ad = group[aIdx]
			val off = geom.armOff[aIdx]
			val ma = geom.armLen[aIdx]
			if (ad.pHandRaw == null) ad.pHandRaw = ad.pHand.copyOf()
			System.arraycopy(winner.pwA, off * 3, ad.pHand, 0, ma * 3)
			ad.usesWristPos = true
			ad.chACtrlIsWrist = !flags[0]
			val phiUa = winner.phiPerArm[aIdx]
			s1Init.phiInit[ad.slot] = phiUa
			s1Init.dyInit[ad.slot] = searchBentElbowDyS1(
				ad, geom.pSh0, geom.rChY, dShN, geom.rtUaY0, geom.rtUaY1, geom.rtUaY2, off,
				winner.lua, phiUa, psiBody0, grid36, s1Init.dyInit[ad.slot],
			)
		}
	}
}

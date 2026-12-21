package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.BIT_ALL
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_CHEST
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.STAGE_ALL
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

internal const val V5_BOUT_Z_ALPHA_999 = 3.090232306167813
internal const val V5_BOUT_Z_SCORE_MIN = 3.5
internal const val V5_BOUT_Z_DEEP_OVERRIDE = 6.0
internal const val V5_BOUT_MAD_FLOOR = 0.25
internal const val V5_BOUT_ABS_FLOOR = 1.5
internal const val V5_BOUT_DEEP_DEPTH_M = 0.65
internal const val V5_BOUT_DEEP_TILT_DEG = 65.0
internal const val V5_BOUT_PROTECT_DEPTH_M = 0.40
internal const val V5_BOUT_UPRIGHT_DEPTH_M = 0.15
internal const val V5_BOUT_LOWER_UNCORR_T_MIN = 6.25
internal const val V5_BOUT_LOWER_UNCORR_Z_MIN = 5.0

internal class V5BoutMasks(
	val nBouts: Int,
	val tMin: Double,
	val tMax: Double,
	val headOk: BooleanArray,
	val lowerOk: BooleanArray,
	val svfEdgeOk: Array<BooleanArray>,
	val armOk: Array<BooleanArray>,
)

internal class V5BoutGroupScore(
	val groupName: String,
	val isFloorSensitive: Boolean,
	val isNonFloorKinematic: Boolean,
	val isArm: Boolean,
	val armIdx: Int,
	val svfEdgeIdx: Int,
	val rms: DoubleArray,
	val tStat: DoubleArray,
	val chi2CritNorm: DoubleArray,
	val dEff: DoubleArray,
	val gAc: DoubleArray,
	val hasData: BooleanArray,
	val zScore: DoubleArray,
	val medRms: Double,
	val madRms: Double,
)

internal class V5BoutDecision(
	val rejected: Array<BooleanArray>, // [groupIdx][boutIdx]
	val deepBowProtected: BooleanArray, // [boutIdx]
	val totalRejectedPairs: Int,
	val bodyRejected: Boolean,
	val armRejected: Boolean,
)

internal fun computeMedianSorted(values: DoubleArray, count: Int): Double {
	if (count <= 0) return 0.0
	val mid = count / 2
	return if ((count and 1) == 1) values[mid] else 0.5 * (values[mid - 1] + values[mid])
}

internal fun computeWilsonHilfertyChi2Norm(dEff: Double, zAlpha: Double = V5_BOUT_Z_ALPHA_999): Double {
	val d = max(1.0, dEff)
	val a = 2.0 / (9.0 * d)
	val t = max(0.0, 1.0 - a + zAlpha * sqrt(a))
	return t * t * t
}

internal fun computeTimeGapMedianDt(tSec: DoubleArray, indices: IntArray, count: Int): Double {
	if (count < 2) return 0.0
	val dts = DoubleArray(count - 1)
	var nDt = 0
	for (i in 1 until count) {
		val dt = tSec[indices[i]] - tSec[indices[i - 1]]
		if (dt > 1e-6 && dt.isFinite()) dts[nDt++] = dt
	}
	if (nDt == 0) return 0.0
	IkMath.sortInPlace(dts, nDt)
	return computeMedianSorted(dts, nDt)
}

// Intentionally scores wBal-weighted solver residuals (dataWeights = null) rather than unit-variance
// rowIrlsScale-unweighted residuals to avoid false rejections on clean 2.4-2.8 cm squat transients (testBug1, testRegression4).
internal fun scoreBoutGroupFromSamples(
	groupName: String,
	isFloorSensitive: Boolean,
	isNonFloorKinematic: Boolean,
	isArm: Boolean,
	armIdx: Int,
	svfEdgeIdx: Int,
	nBouts: Int,
	boutIds: IntArray,
	tSec: DoubleArray,
	res: DoubleArray,
	sampleRowOffsets: IntArray,
	dim: Int,
	sampleActive: BooleanArray?,
	rowStride: Int = dim,
): V5BoutGroupScore {
	val rms = DoubleArray(nBouts)
	val tStat = DoubleArray(nBouts)
	val crit = DoubleArray(nBouts)
	val dEffArr = DoubleArray(nBouts)
	val gAcArr = DoubleArray(nBouts)
	val hasData = BooleanArray(nBouts)
	val nSamples = boutIds.size

	val bucketCount = IntArray(nBouts)
	for (m in 0 until nSamples) {
		val b = boutIds[m]
		if (b in 0 until nBouts && (sampleActive == null || sampleActive[m])) bucketCount[b]++
	}
	val bucketIdx = Array(nBouts) { b -> IntArray(bucketCount[b]) }
	val cursor = IntArray(nBouts)
	for (m in 0 until nSamples) {
		val b = boutIds[m]
		if (b in 0 until nBouts && (sampleActive == null || sampleActive[m])) {
			bucketIdx[b][cursor[b]++] = m
		}
	}

	for (b in 0 until nBouts) {
		val idxs = bucketIdx[b]
		val cnt = idxs.size
		if (cnt == 0) continue
		// Sort indices within bout strictly by timestamp for real time-gap ACF
		if (cnt > 1) {
			for (i in 1 until cnt) {
				val key = idxs[i]
				val tKey = tSec[key]
				var j = i - 1
				while (j >= 0 && tSec[idxs[j]] > tKey) {
					idxs[j + 1] = idxs[j]
					j--
				}
				idxs[j + 1] = key
			}
		}
		var sumSq = 0.0
		var nAct = 0
		val step = rowStride / dim
		for (i in 0 until cnt) {
			val m = idxs[i]
			val base = sampleRowOffsets[m]
			for (c in 0 until dim) {
				val v = res[base + c * step]
				if (abs(v) > 1e-12 && v.isFinite()) {
					sumSq += v * v
					nAct++
				}
			}
		}
		if (nAct == 0) continue
		val meanSq = sumSq / nAct.toDouble()
		val medDt = computeTimeGapMedianDt(tSec, idxs, cnt)
		val dtCap = if (medDt > 0.0) 2.5 * medDt else 0.0
		var c1 = 0.0
		var n1 = 0
		var c2 = 0.0
		var n2 = 0
		if (dtCap > 0.0) {
			for (i in 1 until cnt) {
				val mCur = idxs[i]
				val mPrev = idxs[i - 1]
				val dt1 = tSec[mCur] - tSec[mPrev]
				if (dt1 > 0.0 && dt1 <= dtCap) {
					val bCur = sampleRowOffsets[mCur]
					val bPrev = sampleRowOffsets[mPrev]
					for (c in 0 until dim) {
						val vc = res[bCur + c * step]
						val vp = res[bPrev + c * step]
						if (abs(vc) > 1e-12 && abs(vp) > 1e-12 && vc.isFinite() && vp.isFinite()) {
							c1 += vc * vp
							n1++
						}
					}
					if (i >= 2) {
						val mPrev2 = idxs[i - 2]
						val dt2 = tSec[mPrev] - tSec[mPrev2]
						if (dt2 > 0.0 && dt2 <= dtCap) {
							val bPrev2 = sampleRowOffsets[mPrev2]
							for (c in 0 until dim) {
								val vc = res[bCur + c * step]
								val vp2 = res[bPrev2 + c * step]
								if (abs(vc) > 1e-12 && abs(vp2) > 1e-12 && vc.isFinite() && vp2.isFinite()) {
									c2 += vc * vp2
									n2++
								}
							}
						}
					}
				}
			}
		}
		val rho1 = if (n1 > 0 && meanSq > 1e-18) ((c1 / n1.toDouble()) / meanSq).coerceIn(0.0, 0.99) else 0.0
		val rho2 = if (n2 > 0 && meanSq > 1e-18) ((c2 / n2.toDouble()) / meanSq).coerceIn(0.0, 0.99) else 0.0
		val gAc = max(1.0, 1.0 + 2.0 * ((2.0 / 3.0) * rho1 + (1.0 / 3.0) * rho2))
		val dEff = max(1.0, nAct.toDouble() / gAc)
		hasData[b] = true
		rms[b] = sqrt(meanSq)
		tStat[b] = meanSq // Q = sumSq / gAc, dEff = nAct / gAc -> Q / dEff == meanSq
		gAcArr[b] = gAc
		dEffArr[b] = dEff
		crit[b] = computeWilsonHilfertyChi2Norm(dEff)
	}

	val vals = DoubleArray(nBouts)
	var nVals = 0
	for (b in 0 until nBouts) if (hasData[b]) vals[nVals++] = rms[b]
	val medRms = if (nVals > 0) {
		val sorted = vals.copyOf(nVals)
		IkMath.sortInPlace(sorted, nVals)
		computeMedianSorted(sorted, nVals)
	} else {
		0.0
	}
	val devs = DoubleArray(nVals)
	var di = 0
	for (b in 0 until nBouts) if (hasData[b]) devs[di++] = abs(rms[b] - medRms)
	val madRms = if (nVals > 0) {
		IkMath.sortInPlace(devs, nVals)
		1.4826 * computeMedianSorted(devs, nVals)
	} else {
		0.0
	}
	val denom = max(V5_BOUT_MAD_FLOOR, madRms)
	val zScore = DoubleArray(nBouts) { b ->
		if (hasData[b]) (rms[b] - medRms) / denom else 0.0
	}
	return V5BoutGroupScore(
		groupName = groupName,
		isFloorSensitive = isFloorSensitive,
		isNonFloorKinematic = isNonFloorKinematic,
		isArm = isArm,
		armIdx = armIdx,
		svfEdgeIdx = svfEdgeIdx,
		rms = rms,
		tStat = tStat,
		chi2CritNorm = crit,
		dEff = dEffArr,
		gAc = gAcArr,
		hasData = hasData,
		zScore = zScore,
		medRms = medRms,
		madRms = madRms,
	)
}

internal fun selectBoutRejections(
	scores: List<V5BoutGroupScore>,
	nBouts: Int,
	maxDepthPerBout: DoubleArray,
	maxChestTiltDegPerBout: DoubleArray,
): V5BoutDecision {
	val nGroups = scores.size
	val rejected = Array(nGroups) { BooleanArray(nBouts) }
	val deepBowProtected = BooleanArray(nBouts) { b ->
		val d = if (b < maxDepthPerBout.size) maxDepthPerBout[b] else 0.0
		val t = if (b < maxChestTiltDegPerBout.size) maxChestTiltDegPerBout[b] else 0.0
		d >= V5_BOUT_DEEP_DEPTH_M || t >= V5_BOUT_DEEP_TILT_DEG
	}

	// Detect catastrophic non-floor kinematic / SVF failure per bout (can override deep-bow protection)
	val catNonFloorFail = BooleanArray(nBouts)
	for (g in 0 until nGroups) {
		val sc = scores[g]
		if (!sc.isNonFloorKinematic) continue
		for (b in 0 until nBouts) {
			if (!sc.hasData[b]) continue
			if (sc.zScore[b] > V5_BOUT_Z_DEEP_OVERRIDE && sc.tStat[b] > 3.0 * sc.chi2CritNorm[b]) {
				catNonFloorFail[b] = true
			}
		}
	}

	// Candidate rejection flags before clean-bout & vertical-excitation guards
	val candFail = Array(nGroups) { BooleanArray(nBouts) }
	val failCountPerBout = IntArray(nBouts)
	for (g in 0 until nGroups) {
		val sc = scores[g]
		for (b in 0 until nBouts) {
			if (!sc.hasData[b]) continue
			val stdTrig = sc.tStat[b] > sc.chi2CritNorm[b] && sc.zScore[b] > V5_BOUT_Z_SCORE_MIN
			val extTrig = sc.rms[b] > 3.5 * max(sc.medRms, V5_BOUT_MAD_FLOOR) &&
				sc.rms[b] > V5_BOUT_ABS_FLOOR &&
				sc.tStat[b] > 2.0 * sc.chi2CritNorm[b]
			val trig = stdTrig || extTrig
			if (!trig) continue
			if (deepBowProtected[b] && sc.isFloorSensitive && !catNonFloorFail[b]) {
				continue
			}
			candFail[g][b] = true
			if (!sc.isArm) failCountPerBout[b]++
		}
	}

	// Whole-bout corroboration: record counts of non-arm clean bouts per group
	val cleanCount = IntArray(nGroups)
	for (g in 0 until nGroups) {
		val sc = scores[g]
		var c = 0
		for (b in 0 until nBouts) if (sc.hasData[b]) c++
		cleanCount[g] = c
	}

	// Sort candidate (g, b) pairs by severity (largest zScore + tStat/crit ratio first)
	val cands = ArrayList<IntArray>()
	for (g in 0 until nGroups) {
		val sc = scores[g]
		for (b in 0 until nBouts) {
			if (candFail[g][b]) cands.add(intArrayOf(g, b))
		}
	}
	cands.sortByDescending { pair ->
		val sc = scores[pair[0]]
		val b = pair[1]
		val corrBonus = if (!sc.isArm && failCountPerBout[b] >= 2) 10.0 else 0.0
		sc.zScore[b] + sc.tStat[b] / max(sc.chi2CritNorm[b], 1e-6) + corrBonus
	}

	var totalRejected = 0
	var bodyRejected = false
	var armRejected = false
	for (pair in cands) {
		val g = pair[0]
		val b = pair[1]
		val sc = scores[g]
		// Guard 1: never leave fewer than 2 clean bouts for this group
		if (cleanCount[g] <= 2) continue
		// Guard 2: for floor-sensitive LOWER, never remove the only remaining clean bout with maxDepth >= 0.40 m
		if (sc.isFloorSensitive && b < maxDepthPerBout.size && maxDepthPerBout[b] >= V5_BOUT_PROTECT_DEPTH_M) {
			var otherDepthOk = false
			for (ob in 0 until nBouts) {
				if (ob == b) continue
				if (sc.hasData[ob] && !rejected[g][ob] && ob < maxDepthPerBout.size && maxDepthPerBout[ob] >= V5_BOUT_PROTECT_DEPTH_M) {
					otherDepthOk = true
					break
				}
			}
			if (!otherDepthOk) continue
		}
		// Guard 3: protect upright standing anchors and reject minor uncorroborated LOWER-only sway/drift
		// Only independent non-floor kinematic groups (LOWER_R6 or body SVF_*) corroborate LOWER (not HEAD or ARM).
		if (sc.groupName == "LOWER") {
			var kinCorroborated = catNonFloorFail[b]
			if (!kinCorroborated) {
				for (kg in 0 until nGroups) {
					if (scores[kg].isNonFloorKinematic && candFail[kg][b]) {
						kinCorroborated = true
						break
					}
				}
			}
			if (!kinCorroborated) {
				if (sc.tStat[b] < V5_BOUT_LOWER_UNCORR_T_MIN || sc.zScore[b] < V5_BOUT_LOWER_UNCORR_Z_MIN) continue
				if (b < maxDepthPerBout.size && maxDepthPerBout[b] < V5_BOUT_UPRIGHT_DEPTH_M) {
					var otherUpright = 0
					for (ob in 0 until nBouts) {
						if (ob == b) continue
						if (sc.hasData[ob] && !rejected[g][ob] && ob < maxDepthPerBout.size && maxDepthPerBout[ob] < V5_BOUT_UPRIGHT_DEPTH_M) {
							otherUpright++
						}
					}
					if (otherUpright < 2) continue
				}
			}
		}
		rejected[g][b] = true
		cleanCount[g]--
		totalRejected++
		if (sc.isArm) armRejected = true else bodyRejected = true
	}

	return V5BoutDecision(
		rejected = rejected,
		deepBowProtected = deepBowProtected,
		totalRejectedPairs = totalRejected,
		bodyRejected = bodyRejected,
		armRejected = armRejected,
	)
}

private fun assignBoutId(t: Double, tMin: Double, span: Double, nBouts: Int): Int {
	if (nBouts <= 1 || span <= 1e-9) return 0
	val u = ((t - tMin) / span) * nBouts.toDouble()
	return u.toInt().coerceIn(0, nBouts - 1)
}

private fun UnifiedCalibrationSolver.applyV5BoutMasksToLowerAndArms(ctx: MapSolveContext) {
	val bm = ctx.v5Bout ?: return
	val coresets = ctx.coresets
	val mL = ctx.mL
	if (mL > 0 && bm.lowerOk.size == mL && bm.lowerOk.any { !it }) {
		val maskedLowerW = DoubleArray(mL) { m -> if (bm.lowerOk[m]) coresets.lowerW[m] else 0.0 }
		val maskedSpL = DoubleArray(mL) { m -> if (bm.lowerOk[m]) coresets.lowerSpL[m] else 0.0 }
		val maskedSpR = DoubleArray(mL) { m -> if (bm.lowerOk[m]) coresets.lowerSpR[m] else 0.0 }
		val tempCoreset = ChainCoresets(
			mHead = coresets.mHead,
			headW = coresets.headW,
			headEp = coresets.headEp,
			pHmdHead = coresets.pHmdHead,
			rHmdHead = coresets.rHmdHead,
			headTurnFrames = coresets.headTurnFrames,
			mLower = mL,
			lowerIdx = coresets.lowerIdx,
			lowerT = coresets.lowerT,
			lowerW = maskedLowerW,
			lowerSpL = maskedSpL,
			lowerSpR = maskedSpR,
			footQL = coresets.footQL,
			footQR = coresets.footQR,
			pHmdLower = coresets.pHmdLower,
			rHmdLower = coresets.rHmdLower,
			vHmdLowerXZ = coresets.vHmdLowerXZ,
			vHmdLowerY = coresets.vHmdLowerY,
			rtLower = coresets.rtLower,
			wLower = coresets.wLower,
			squatBendFrames = coresets.squatBendFrames,
			arms = coresets.arms,
			totalArmFrames = coresets.totalArmFrames,
			mSvf = coresets.mSvf,
			svfT = coresets.svfT,
			svfW = coresets.svfW,
			aHmdSvf = coresets.aHmdSvf,
			kHmdSvf = coresets.kHmdSvf,
			aSvf = coresets.aSvf,
			ktSvf = coresets.ktSvf,
			svfValid = coresets.svfValid,
			svfIsWalk = coresets.svfIsWalk,
			aStrap = coresets.aStrap,
			ktStrap = coresets.ktStrap,
			svfSpL = coresets.svfSpL,
			svfSpR = coresets.svfSpR,
			svfShYL = coresets.svfShYL,
			svfShYR = coresets.svfShYR,
			peakTiltDeg = coresets.peakTiltDeg,
			planarity = coresets.planarity,
			tiltSignCancelled = coresets.tiltSignCancelled,
			walkFwdSamples = coresets.walkFwdSamples,
			headT = coresets.headT,
			hasRtHead = coresets.hasRtHead,
			rtHead = coresets.rtHead,
		)
		ctx.lowerTbl = buildLowerWeightTables(tempCoreset, ctx.layout.hasWaist)
	}
	for (aIdx in ctx.activeArms.indices) {
		val ad = ctx.activeArms[aIdx]
		val okArr = bm.armOk[aIdx]
		val swArm = ctx.sqrtWArms[aIdx]
		for (m in 0 until ad.m) {
			if (!okArr[m]) swArm[m] = 0.0
		}
	}
}

internal fun UnifiedCalibrationSolver.runV5WholeBodyBoutGate(
	ctx: MapSolveContext,
	initialStage3: Stage3Result,
): Stage3Result {
	val coresets = ctx.coresets
	val layout = ctx.layout
	val rLayout = ctx.rLayout

	val tRange = doubleArrayOf(Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY)
	fun expandT(arr: DoubleArray, len: Int, range: DoubleArray) {
		for (i in 0 until len) {
			val t = arr[i]
			if (!t.isFinite()) continue
			if (t < range[0]) range[0] = t
			if (t > range[1]) range[1] = t
		}
	}
	if (ctx.mH >= 5 && coresets.headT.size == ctx.mH) expandT(coresets.headT, ctx.mH, tRange)
	if (ctx.mL > 0) expandT(coresets.lowerT, ctx.mL, tRange)
	if (ctx.mS > 0) expandT(coresets.svfT, ctx.mS, tRange)
	for (ad in ctx.activeArms) expandT(ad.tSec, ad.m, tRange)
	val tMin = tRange[0]
	val tMax = tRange[1]
	if (!tMin.isFinite() || !tMax.isFinite() || tMax - tMin <= 0.5) return initialStage3

	val span = tMax - tMin
	val maxSamples = max(max(ctx.mH, ctx.mL), ctx.mS)
	val nBouts = min(6, max(2, maxSamples / 10)).coerceIn(2, 8)

	val headBout = IntArray(ctx.mH) { m ->
		if (m < coresets.headT.size) assignBoutId(coresets.headT[m], tMin, span, nBouts) else 0
	}
	val lowerBout = IntArray(ctx.mL) { m -> assignBoutId(coresets.lowerT[m], tMin, span, nBouts) }
	val svfBout = IntArray(ctx.mS) { m -> assignBoutId(coresets.svfT[m], tMin, span, nBouts) }
	val armBouts = Array(ctx.activeArms.size) { aIdx ->
		val ad = ctx.activeArms[aIdx]
		IntArray(ad.m) { m -> assignBoutId(ad.tSec[m], tMin, span, nBouts) }
	}

	// Unweighted clean residual evaluation at initial solution
	updateFrozenWeights(ctx, initialStage3.xOpt, updateR3Roll = true)
	evalResiduals(ctx, initialStage3.xOpt, dataWeights = null, chainMask = BIT_ALL, outRes = ctx.rTrial, stageMode = STAGE_ALL)
	val res = ctx.rTrial

	// Per-bout deep-bow stats (maxDepth, maxChestTiltDeg)
	val maxDepth = DoubleArray(nBouts)
	val maxTiltDeg = DoubleArray(nBouts)
	val rtCh = coresets.rtLower[SLOT_CHEST]
	for (m in 0 until ctx.mL) {
		val b = lowerBout[m]
		val depth = ctx.stand.yStandHmd - coresets.pHmdLower[m * 3 + 1]
		if (depth > maxDepth[b]) maxDepth[b] = depth
		if (rtCh != null) {
			val cy = rtCh[m * 9 + 4].coerceIn(-1.0, 1.0)
			val tiltDeg = acos(cy) * IkDefaults.RAD_TO_DEG
			if (tiltDeg > maxTiltDeg[b]) maxTiltDeg[b] = tiltDeg
		}
	}

	val scores = ArrayList<V5BoutGroupScore>()
	if (ctx.mH >= 5 && rLayout.r1Len > 0 && coresets.headT.size == ctx.mH) {
		val offsets = IntArray(ctx.mH) { m -> rLayout.r1Start + m * 3 }
		val act = BooleanArray(ctx.mH) { m -> coresets.headW[m] > 1e-9 }
		scores.add(
			scoreBoutGroupFromSamples(
				groupName = "HEAD",
				isFloorSensitive = true,
				isNonFloorKinematic = false,
				isArm = false,
				armIdx = -1,
				svfEdgeIdx = -1,
				nBouts = nBouts,
				boutIds = headBout,
				tSec = coresets.headT,
				res = res,
				sampleRowOffsets = offsets,
				dim = 3,
				sampleActive = act,
			),
		)
	}

	if (ctx.mL > 0 && rLayout.r236Len > 0) {
		val perLegLenL = (ctx.mL * 2) + (max(0, ctx.mL - 1) * 2) + (ctx.mL * if (ctx.hasFootL) 6 else 3)
		val lOff = rLayout.r236Start
		val rOff = lOff + (if (ctx.hasLegL) perLegLenL else 0)
		val r3Off = rLayout.r236Start + rLayout.r236Len - (if (ctx.hasLegL || ctx.hasLegR) ctx.mL else 0)
		// LOWER_FLOOR_STANCE: R2 XZ + R3 y_sole (floor-sensitive!)
		val actL = BooleanArray(ctx.mL) { m -> coresets.lowerW[m] > 1e-9 }
		val lowerStanceRes = DoubleArray(ctx.mL * 3)
		val lowerStanceOff = IntArray(ctx.mL) { m -> m * 3 }
		for (m in 0 until ctx.mL) {
			var r2x = 0.0
			var r2z = 0.0
			var cnt2 = 0
			if (ctx.hasLegL) {
				r2x += res[lOff + m * 2]
				r2z += res[lOff + m * 2 + 1]
				cnt2++
			}
			if (ctx.hasLegR) {
				r2x += res[rOff + m * 2]
				r2z += res[rOff + m * 2 + 1]
				cnt2++
			}
			val invC = if (cnt2 > 0) 1.0 / sqrt(cnt2.toDouble()) else 1.0
			lowerStanceRes[m * 3 + 0] = r2x * invC
			lowerStanceRes[m * 3 + 1] = r2z * invC
			lowerStanceRes[m * 3 + 2] = if (ctx.hasLegL || ctx.hasLegR) res[r3Off + m] else 0.0
		}
		scores.add(
			scoreBoutGroupFromSamples(
				groupName = "LOWER",
				isFloorSensitive = true,
				isNonFloorKinematic = false,
				isArm = false,
				armIdx = -1,
				svfEdgeIdx = -1,
				nBouts = nBouts,
				boutIds = lowerBout,
				tSec = coresets.lowerT,
				res = lowerStanceRes,
				sampleRowOffsets = lowerStanceOff,
				dim = 3,
				sampleActive = actL,
			),
		)

		// LOWER_NONFLOOR (R6 knee hinge only - NOT floor-sensitive, can override deep-bow protection!)
		val r6LOff = lOff + (ctx.mL * 2) + (max(0, ctx.mL - 1) * 2)
		val r6ROff = rOff + (ctx.mL * 2) + (max(0, ctx.mL - 1) * 2)
		val hingeRes = DoubleArray(ctx.mL * 3)
		val hingeOff = IntArray(ctx.mL) { m -> m * 3 }
		var anyHinge = false
		for (m in 0 until ctx.mL) {
			var h0 = 0.0
			var h1 = 0.0
			var h2 = 0.0
			var cn = 0
			if (ctx.hasLegL) {
				h0 += res[r6LOff + m]
				h1 += res[r6LOff + ctx.mL + m]
				h2 += res[r6LOff + 2 * ctx.mL + m]
				cn++
			}
			if (ctx.hasLegR) {
				h0 += res[r6ROff + m]
				h1 += res[r6ROff + ctx.mL + m]
				h2 += res[r6ROff + 2 * ctx.mL + m]
				cn++
			}
			if (cn > 0) {
				val invC = 1.0 / sqrt(cn.toDouble())
				hingeRes[m * 3 + 0] = h0 * invC
				hingeRes[m * 3 + 1] = h1 * invC
				hingeRes[m * 3 + 2] = h2 * invC
				if (abs(h0) + abs(h1) + abs(h2) > 1e-9) anyHinge = true
			}
		}
		if (anyHinge) {
			scores.add(
				scoreBoutGroupFromSamples(
					groupName = "LOWER_R6",
					isFloorSensitive = false,
					isNonFloorKinematic = true,
					isArm = false,
					armIdx = -1,
					svfEdgeIdx = -1,
					nBouts = nBouts,
					boutIds = lowerBout,
					tSec = coresets.lowerT,
					res = hingeRes,
					sampleRowOffsets = hingeOff,
					dim = 3,
					sampleActive = actL,
				),
			)
		}
	}

	if (ctx.mS > 0 && layout.svfEdges.isNotEmpty()) {
		var p5 = rLayout.r5Start
		for (e in layout.svfEdges.indices) {
			val (pK, cK) = layout.svfEdges[e]
			val isArmEdge = layout.svfEdgeIsArm[e]
			val offsets = IntArray(ctx.mS) { m -> p5 + m * 3 }
			val act = BooleanArray(ctx.mS) { m -> coresets.observed(m, pK, cK) && coresets.svfW[m] > 1e-9 }
			val matchingArmIdx = if (isArmEdge) ctx.activeArms.indexOfFirst { it.slot == cK } else -1
			scores.add(
				scoreBoutGroupFromSamples(
					groupName = "SVF_${pK}_$cK",
					isFloorSensitive = false,
					isNonFloorKinematic = !isArmEdge,
					isArm = isArmEdge,
					armIdx = matchingArmIdx,
					svfEdgeIdx = e,
					nBouts = nBouts,
					boutIds = svfBout,
					tSec = coresets.svfT,
					res = res,
					sampleRowOffsets = offsets,
					dim = 3,
					sampleActive = act,
				),
			)
			p5 += ctx.mS * 3
		}
	}

	var p4 = rLayout.r4Start
	for (aIdx in ctx.activeArms.indices) {
		val ad = ctx.activeArms[aIdx]
		val ma = ad.m
		val nCh = if (ad.hasChA) 6 else 3
		val offsets = IntArray(ma) { m -> p4 + m }
		val act = BooleanArray(ma) { m -> ctx.sqrtWArms[aIdx][m] > 1e-9 }
		scores.add(
			scoreBoutGroupFromSamples(
				groupName = "ARM_${ad.slot}",
				isFloorSensitive = false,
				isNonFloorKinematic = false,
				isArm = true,
				armIdx = aIdx,
				svfEdgeIdx = -1,
				nBouts = nBouts,
				boutIds = armBouts[aIdx],
				tSec = ad.tSec,
				res = res,
				sampleRowOffsets = offsets,
				dim = nCh,
				sampleActive = act,
				rowStride = ma * nCh,
			),
		)
		p4 += ma * nCh
	}

	val decision = selectBoutRejections(scores, nBouts, maxDepth, maxTiltDeg)
	if (decision.totalRejectedPairs > 0) {
		val sb = StringBuilder("V5_BOUT K=").append(nBouts)
		sb.append(" span=").append(formatF3(span))
		sb.append(" rejPairs=").append(decision.totalRejectedPairs)
		sb.append(" bodyRej=").append(decision.bodyRejected)
		sb.append(" armRej=").append(decision.armRejected)
		sb.append(" deepProt=[")
		for (b in 0 until nBouts) {
			if (b > 0) sb.append(',')
			sb.append(if (decision.deepBowProtected[b]) 1 else 0)
		}
		sb.append("] maxDepth=[")
		for (b in 0 until nBouts) {
			if (b > 0) sb.append(',')
			sb.append(formatF3(maxDepth[b]))
		}
		sb.append("]")
		for (g in scores.indices) {
			val sc = scores[g]
			var anyRej = false
			for (b in 0 until nBouts) if (decision.rejected[g][b]) anyRej = true
			if (anyRej) {
				sb.append(" | ").append(sc.groupName).append(":med=").append(formatF3(sc.medRms))
				sb.append(" rej=[")
				var first = true
				for (b in 0 until nBouts) {
					if (decision.rejected[g][b]) {
						if (!first) sb.append(',')
						sb.append(b).append("(z=").append(formatF2(sc.zScore[b])).append(",T=").append(formatF2(sc.tStat[b])).append(")")
						first = false
					}
				}
				sb.append(']')
			}
		}
		println(sb.toString())
	}

	if (decision.totalRejectedPairs == 0) return initialStage3

	// Propagate binary masks cleanly into context
	val headOk = BooleanArray(ctx.mH) { true }
	val lowerOk = BooleanArray(ctx.mL) { true }
	val svfEdgeOk = Array(layout.svfEdges.size) { BooleanArray(ctx.mS) { true } }
	val armOk = Array(ctx.activeArms.size) { aIdx -> BooleanArray(ctx.activeArms[aIdx].m) { true } }

	for (g in scores.indices) {
		val sc = scores[g]
		val rejB = decision.rejected[g]
		when {
			sc.groupName == "HEAD" -> {
				for (m in 0 until ctx.mH) if (rejB[headBout[m]]) headOk[m] = false
			}

			sc.groupName == "LOWER" || sc.groupName == "LOWER_R6" -> {
				for (m in 0 until ctx.mL) if (rejB[lowerBout[m]]) lowerOk[m] = false
			}

			sc.svfEdgeIdx >= 0 -> {
				val eOk = svfEdgeOk[sc.svfEdgeIdx]
				for (m in 0 until ctx.mS) if (rejB[svfBout[m]]) eOk[m] = false
			}

			sc.isArm && sc.armIdx >= 0 -> {
				val aOk = armOk[sc.armIdx]
				val ab = armBouts[sc.armIdx]
				for (m in ab.indices) if (rejB[ab[m]]) aOk[m] = false
			}
		}
	}

	ctx.v5Bout = V5BoutMasks(
		nBouts = nBouts,
		tMin = tMin,
		tMax = tMax,
		headOk = headOk,
		lowerOk = lowerOk,
		svfEdgeOk = svfEdgeOk,
		armOk = armOk,
	)
	applyV5BoutMasksToLowerAndArms(ctx)

	// Re-solve ONCE (preserve STAGE_BODY untouched if only arm bouts were rejected)
	return if (decision.bodyRejected) {
		runStage3FloorFree(ctx)
	} else {
		val armOnly = runStage3Arms(
			ctx,
			initialStage3.xOpt,
			initialStage3.wIrlsOpt,
			freezeBoneLengthsOnly = ctx.useCalibratedFixedRatios,
		)
		Stage3Result(armOnly.x, armOnly.wIrls, initialStage3.floorBranch, initialStage3.rawFloorOffsetM, initialStage3.footSlideOldCm)
	}
}

private fun formatF2(v: Double): String = if (v.isFinite()) String.format(java.util.Locale.ROOT, "%.2f", v) else "NaN"

private fun formatF3(v: Double): String = if (v.isFinite()) String.format(java.util.Locale.ROOT, "%.3f", v) else "NaN"

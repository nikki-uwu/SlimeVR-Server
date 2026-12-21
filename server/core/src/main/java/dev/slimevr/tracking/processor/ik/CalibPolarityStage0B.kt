package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.AccelPolarityFault
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.MAX_BODY_SLOTS
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.PreprocessedStream
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.SLOT_HMD
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

// -----------------------------------------------------------------------
// Stage 0B: O_24 Accel Polarity Verification via Exact All-48 Sparse Peeling
// -----------------------------------------------------------------------

internal class PolarityReport(
	val o24Idx: IntArray,
	var faults: List<AccelPolarityFault>,
	val quarantinedForSolver: BooleanArray, // true if excluded from Stage 1/3 zpSVF4
	val evaluatedForSlot: BooleanArray = BooleanArray(MAX_BODY_SLOTS),
)

private class PolarityVote(val ratio: Double, val r2: Double, val vertCorr: Double)

private class PolaritySlotCandidate(
	val slot: Int,
	val bestO: Int,
	val votes: List<PolarityVote>,
	val strongIdAgree: Int,
)

private class SlotVoteAccumulator {
	val votesByO = HashMap<Int, ArrayList<PolarityVote>>()
	var strongIdAgree = 0
	var maxStrongIdR2 = 0.0
	var affIdAgree = 0
	var maxAffIdR2 = 0.0
	var totalFaultVotes = 0
	var refEvalCount = 0
}

internal fun UnifiedCalibrationSolver.applyO24ToSlotStreamInPlace(
	proc: PreprocessedStream,
	k: Int,
	o24Op: Int,
	aSelK: DoubleArray?,
	aPcbSelK: DoubleArray?,
	rSelK: DoubleArray?,
	sel: IntArray?,
	m: Int,
	v3: DoubleArray,
	mp3: DoubleArray,
	rw3: DoubleArray,
) {
	val aFull = proc.aFilt[k] ?: return
	val qFull = proc.qFilt[k] ?: return
	val aOk = proc.accelOk[k]
	val rTmp = DoubleArray(9)
	val oOff = o24Op * 9
	for (i in 0 until proc.n) {
		if (aOk != null && !aOk[i]) continue
		val aOff = i * 3
		IkMath.quatToMat3F(qFull, i * 4, rTmp, 0)
		IkMath.mat3MulTransVec(rTmp, 0, aFull[aOff].toDouble(), aFull[aOff + 1].toDouble(), aFull[aOff + 2].toDouble(), v3, 0)
		IkMath.mat3MulVec(IkMath.OCTAHEDRAL_O24_MATS, oOff, v3[0], v3[1], v3[2], mp3, 0)
		IkMath.mat3MulVec(rTmp, 0, mp3[0], mp3[1], mp3[2], rw3, 0)
		aFull[aOff + 0] = rw3[0].toFloat()
		aFull[aOff + 1] = rw3[1].toFloat()
		aFull[aOff + 2] = rw3[2].toFloat()
	}
	val aRaw = proc.aRawU[k]
	val qRaw = proc.qRawU[k]
	if (aRaw != null && qRaw != null) {
		val aRawOk = proc.aFiltOk[k] ?: aOk
		val n = proc.n
		for (i in 0 until n) {
			if (aRawOk != null && !aRawOk[i]) continue
			val aOff = i * 3
			IkMath.quatToMat3F(qRaw, i * 4, rTmp, 0)
			IkMath.mat3MulTransVec(rTmp, 0, aRaw[aOff].toDouble(), aRaw[aOff + 1].toDouble(), aRaw[aOff + 2].toDouble(), v3, 0)
			IkMath.mat3MulVec(IkMath.OCTAHEDRAL_O24_MATS, oOff, v3[0], v3[1], v3[2], mp3, 0)
			IkMath.mat3MulVec(rTmp, 0, mp3[0], mp3[1], mp3[2], rw3, 0)
			aRaw[aOff + 0] = rw3[0].toFloat()
			aRaw[aOff + 1] = rw3[1].toFloat()
			aRaw[aOff + 2] = rw3[2].toFloat()
		}
		// Re-filter aFilt from the exact un-rotated pre-Butterworth stream so non-commuting
		// Butter2(R(t) M R(t)^T a(t)) distortion does not leak into FPS coreset selection.
		if (aRawOk != null && n > 0) {
			val buf3 = DoubleArray(n * 3) { aRaw[it].toDouble() }
			val out3 = DoubleArray(n * 3)
			val chunkIn = DoubleArray(n * 3)
			val chunkOut = DoubleArray(n * 3)
			val chunkT = DoubleArray(n)
			zeroPhaseButter2Chunks3(
				x = buf3,
				n = n,
				t = proc.tSec,
				valid = aRawOk,
				fcHz = FC_WORK_HZ,
				scratch = ZpFilterScratch(n),
				outFilt = out3,
				outD2 = null,
				chunkIn = chunkIn,
				chunkOut = chunkOut,
				chunkD2 = null,
				chunkT = chunkT,
				pacer = null,
			)
			// Preserve point-wise un-rotated aFull on the outer edgePad samples (which were filtered
			// with real pre-trim padding in preprocessCapture) while replacing the interior with
			// exact re-filtered out3 so mid-motion capture truncation does not suffer reflected
			// Butterworth boundary distortion.
			val edgePad = min(20, n / 10)
			for (i in edgePad until (n - edgePad)) {
				if (aOk != null && !aOk[i]) continue
				val aOff = i * 3
				aFull[aOff + 0] = out3[aOff + 0].toFloat()
				aFull[aOff + 1] = out3[aOff + 1].toFloat()
				aFull[aOff + 2] = out3[aOff + 2].toFloat()
			}
		}
	}
	if (aSelK != null && aPcbSelK != null && rSelK != null && sel != null) {
		for (t in 0 until m) {
			val i = sel[t]
			val ao = t * 3
			aSelK[ao + 0] = aFull[i * 3 + 0].toDouble()
			aSelK[ao + 1] = aFull[i * 3 + 1].toDouble()
			aSelK[ao + 2] = aFull[i * 3 + 2].toDouble()
			IkMath.mat3MulTransVec(rSelK, t * 9, aSelK[ao], aSelK[ao + 1], aSelK[ao + 2], v3, 0)
			aPcbSelK[ao + 0] = v3[0]
			aPcbSelK[ao + 1] = v3[1]
			aPcbSelK[ao + 2] = v3[2]
		}
	}
}

private fun UnifiedCalibrationSolver.finalizeUnpeeledSlotsAndSurvivingPriors(
	proc: PreprocessedStream,
	mode: String,
	unresolved: List<Int>,
	decidedIdentity: BooleanArray,
	o24Idx: IntArray,
	quarantined: BooleanArray,
	evaluated: BooleanArray,
	v3: DoubleArray,
	mp3: DoubleArray,
	rw3: DoubleArray,
) {
	for (k in unresolved) {
		if (decidedIdentity[k]) {
			o24Idx[k] = IkMath.O24_IDX_IDENTITY
			quarantined[k] = false
			evaluated[k] = true
		} else {
			evaluated[k] = false
			val priorQuar = proc.priorPolarityQuarantined[k]
			val pOp = proc.priorPolarityO24Idx[k]
			if (priorQuar) {
				o24Idx[k] = IkMath.O24_IDX_IDENTITY
				quarantined[k] = true
			} else if (pOp in 1 until IkMath.O24_COUNT) {
				o24Idx[k] = pOp
				if (mode == "auto") {
					applyO24ToSlotStreamInPlace(proc, k, pOp, null, null, null, null, 0, v3, mp3, rw3)
					quarantined[k] = false
				} else {
					quarantined[k] = true
				}
			} else {
				o24Idx[k] = IkMath.O24_IDX_IDENTITY
				quarantined[k] = false
			}
		}
	}
}

private fun sumSqVec3(a: DoubleArray, m: Int): Double {
	var sum = 0.0
	for (t in 0 until m) {
		val ao = t * 3
		sum += a[ao] * a[ao] + a[ao + 1] * a[ao + 1] + a[ao + 2] * a[ao + 2]
	}
	return sum
}

private fun buildAll24WorldAccels(
	rk: DoubleArray,
	apk: DoubleArray,
	m: Int,
	acAll: Array<DoubleArray>,
	mp3: DoubleArray,
	rw3: DoubleArray,
) {
	for (o in 0 until IkMath.O24_COUNT) {
		val oOff = o * 9
		val dst = acAll[o]
		for (t in 0 until m) {
			val ao = t * 3
			IkMath.mat3MulVec(IkMath.OCTAHEDRAL_O24_MATS, oOff, apk[ao], apk[ao + 1], apk[ao + 2], mp3, 0)
			IkMath.mat3MulVec(rk, t * 9, mp3[0], mp3[1], mp3[2], rw3, 0)
			dst[ao + 0] = rw3[0]
			dst[ao + 1] = rw3[1]
			dst[ao + 2] = rw3[2]
		}
	}
}

private fun tallyRefPairVote(
	acAll: Array<DoubleArray>,
	ar: DoubleArray,
	m: Int,
	varK: Double,
	varR: Double,
	hasPriorOp: Boolean,
	priorQuar: Boolean,
	res: All48PairResult,
	acc: SlotVoteAccumulator,
) {
	val eI = res.eI
	val bestO = res.bestO
	val bestE = res.bestE
	val bestImpO = res.bestImpO
	val bestImpE = res.bestImpE

	val ratio = bestE / (eI + 1e-12)
	val r2B = 1.0 - bestE / varR
	val r2Imp = 1.0 - bestImpE / varR
	val ratioImp = bestImpE / (eI + 1e-12)
	val r2IBoth = 1.0 - eI / min(varK, varR)

	var numP = 0.0
	var d1P = 0.0
	var d2R = 0.0
	var numImp = 0.0
	var d1Imp = 0.0
	val acBest = acAll[bestO]
	val acImpSrc = acAll[bestImpO]
	for (t in 0 until m) {
		val ayP = acBest[t * 3 + 1]
		val ayImp = -acImpSrc[t * 3 + 1]
		val ayR = ar[t * 3 + 1]
		numP += ayP * ayR
		d1P += ayP * ayP
		numImp += ayImp * ayR
		d1Imp += ayImp * ayImp
		d2R += ayR * ayR
	}
	val vcProper = if (d1P > 1e-12 && d2R > 1e-12) numP / sqrt(d1P * d2R) else 0.0
	val vcImp = if (d1Imp > 1e-12 && d2R > 1e-12) numImp / sqrt(d1Imp * d2R) else 0.0
	val impBeatsProper = r2Imp >= 0.35 &&
		ratioImp < 0.55 &&
		bestImpE < bestE &&
		(
			(r2Imp > r2B + 0.10 && (r2Imp >= 0.70 || vcImp > 0.0)) ||
				(bestImpE < 0.50 * bestE && vcImp > 0.35) ||
				(vcProper < -0.25 && vcImp > 0.35)
			)

	if (impBeatsProper) {
		acc.votesByO.getOrPut(-(bestImpO + 1)) { ArrayList() }.add(PolarityVote(ratioImp, r2Imp, vcImp))
		acc.totalFaultVotes++
	} else if (bestO != IkMath.O24_IDX_IDENTITY && ratio < 0.55 && r2B > 0.25) {
		acc.votesByO.getOrPut(bestO) { ArrayList() }.add(PolarityVote(ratio, r2B, vcProper))
		acc.totalFaultVotes++
	} else if (r2IBoth > 0.65 && ratio >= 0.80) {
		acc.strongIdAgree++
		if (r2IBoth > acc.maxStrongIdR2) acc.maxStrongIdR2 = r2IBoth
		if (ratioImp >= 0.80) {
			var priorBeaten = true
			if (hasPriorOp && !(eI < 0.55 * res.ePrior)) priorBeaten = false
			if (priorQuar && !(eI < 0.70 * bestImpE)) priorBeaten = false
			if (priorBeaten) {
				acc.affIdAgree++
				if (r2IBoth > acc.maxAffIdR2) acc.maxAffIdR2 = r2IBoth
			}
		}
	}
}

private fun resolveSlotVotes(k: Int, acc: SlotVoteAccumulator, decidedIdentity: BooleanArray): PolaritySlotCandidate? {
	decidedIdentity[k] = (acc.affIdAgree >= 2 && acc.affIdAgree > acc.totalFaultVotes) ||
		(acc.refEvalCount == 1 && acc.affIdAgree == 1 && acc.totalFaultVotes == 0 && acc.maxAffIdR2 >= 0.75)

	if (acc.votesByO.isEmpty()) return null
	var topCandR2 = Double.NEGATIVE_INFINITY
	var maxMultiOrTightLeafR2 = Double.NEGATIVE_INFINITY
	for (list in acc.votesByO.values) {
		var listMax = Double.NEGATIVE_INFINITY
		var hasTightLeaf = false
		for (v in list) {
			if (v.r2 > listMax) listMax = v.r2
			if (v.ratio < 0.32) hasTightLeaf = true
		}
		if (listMax > topCandR2) topCandR2 = listMax
		if ((list.size >= 2 || hasTightLeaf) && listMax > maxMultiOrTightLeafR2) {
			maxMultiOrTightLeafR2 = listMax
		}
	}
	// Multi-voter (>= 2) consensus cannot be evicted by a weak (ratio >= 0.32) 1-vote distal outlier,
	// while a tight joint-neighbor leaf fit (ratio < 0.32, r2 >= 0.80) still clears weak non-neighbor votes.
	val multiAnchorR2 = max(maxMultiOrTightLeafR2, acc.maxStrongIdR2)
	val singleAnchorR2 = max(topCandR2, acc.maxStrongIdR2)
	val minKeepMultiR2 = if (multiAnchorR2 >= 0.80) multiAnchorR2 - 0.15 else Double.NEGATIVE_INFINITY
	val minKeepSingleR2 = if (singleAnchorR2 >= 0.80) singleAnchorR2 - 0.15 else Double.NEGATIVE_INFINITY

	var bestO = IkMath.O24_IDX_IDENTITY
	var bestList: List<PolarityVote> = emptyList()
	var bestMeanRat = 1e9
	for ((o, list) in acc.votesByO) {
		val candMaxR2 = list.maxOf { it.r2 }
		val minKeepR2 = if (list.size >= 2) minKeepMultiR2 else minKeepSingleR2
		if (candMaxR2 < minKeepR2) continue
		val meanRat = list.sumOf { it.ratio } / list.size.toDouble()
		if (list.size > bestList.size || (list.size == bestList.size && meanRat < bestMeanRat)) {
			bestO = o
			bestList = list
			bestMeanRat = meanRat
		}
	}
	if (bestList.isEmpty()) return null
	return PolaritySlotCandidate(k, bestO, bestList, acc.strongIdAgree)
}

private fun scoreSlotGlobal(
	k: Int,
	proc: PreprocessedStream,
	imuAccelSlots: List<Int>,
	validRefs: Set<Int>,
	m: Int,
	rSel: Array<DoubleArray?>,
	kSel: Array<DoubleArray?>,
	aSel: Array<DoubleArray?>,
	aPcbSel: Array<DoubleArray?>,
	rmsA: DoubleArray,
	aHmdSel: DoubleArray,
	kHmdSel: DoubleArray,
	acAll: Array<DoubleArray>,
	gramCache: PairGramCache,
	pairRes: All48PairResult,
	decidedIdentity: BooleanArray,
	mp3: DoubleArray,
	rw3: DoubleArray,
): PolaritySlotCandidate? {
	decidedIdentity[k] = false
	if (rmsA[k] < 0.16) return null
	val rk = rSel[k]!!
	val apk = aPcbSel[k]!!
	val kk = kSel[k]!!
	val ak = aSel[k]!!
	val priorOp = proc.priorPolarityO24Idx[k]
	val priorQuar = proc.priorPolarityQuarantined[k]
	val hasPriorOp = (priorOp in 1 until IkMath.O24_COUNT) && !priorQuar
	val rawSumA2K = sumSqVec3(ak, m)
	val varK = rawSumA2K / m.toDouble() + 1e-6

	buildAll24WorldAccels(rk, apk, m, acAll, mp3, rw3)
	gramCache.prepareCandidateSlot(kk, acAll, rawSumA2K, m)

	val refAs = ArrayList<DoubleArray>(validRefs.size + 1)
	val refKs = ArrayList<DoubleArray>(validRefs.size + 1)
	refAs.add(aHmdSel)
	refKs.add(kHmdSel)
	for (j in imuAccelSlots) {
		if (j != k && j in validRefs) {
			refAs.add(aSel[j]!!)
			refKs.add(kSel[j]!!)
		}
	}

	val acc = SlotVoteAccumulator()
	for (ri in refAs.indices) {
		checkCalculation()
		val ar = refAs[ri]
		val kr = refKs[ri]
		val rawSumA2R = sumSqVec3(ar, m)
		val varR = rawSumA2R / m.toDouble() + 1e-6
		if (sqrt(varR) < 0.16) continue
		acc.refEvalCount++
		gramCache.evalAll48AgainstRef(acAll, kk, ar, kr, rawSumA2R, m, priorOp, hasPriorOp, pairRes)
		tallyRefPairVote(acAll, ar, m, varK, varR, hasPriorOp, priorQuar, pairRes, acc)
	}
	return resolveSlotVotes(k, acc, decidedIdentity)
}

/** Per-pair `(k, r)` dropout fallback when global all-slot overlap has `< 30` frames (Bug #3 Part 4). */
private fun UnifiedCalibrationSolver.scoreSlotPerPair(
	k: Int,
	proc: PreprocessedStream,
	imuAccelSlots: List<Int>,
	validRefs: Set<Int>,
	gramCache: PairGramCache,
	pairRes: All48PairResult,
	decidedIdentity: BooleanArray,
	v3: DoubleArray,
	mp3: DoubleArray,
	rw3: DoubleArray,
): PolaritySlotCandidate? {
	decidedIdentity[k] = false
	val priorOp = proc.priorPolarityO24Idx[k]
	val priorQuar = proc.priorPolarityQuarantined[k]
	val hasPriorOp = (priorOp in 1 until IkMath.O24_COUNT) && !priorQuar
	val aOkK = proc.accelOk[k] ?: return null
	val aFiltK = proc.aFilt[k] ?: return null
	val acc = SlotVoteAccumulator()
	val acAll = Array(IkMath.O24_COUNT) { DoubleArray(220 * 3) }
	val pairExc = DoubleArray(proc.n)

	val refIds = IntArray(validRefs.size + 1)
	var nRefs = 0
	refIds[nRefs++] = SLOT_HMD
	for (j in imuAccelSlots) {
		if (j != k && j in validRefs) refIds[nRefs++] = j
	}

	for (ri in 0 until nRefs) {
		checkCalculation()
		val refSlot = refIds[ri]
		val aOkR = if (refSlot == SLOT_HMD) null else proc.accelOk[refSlot] ?: continue
		val aFiltR = if (refSlot == SLOT_HMD) proc.hmdAcc else proc.aFilt[refSlot] ?: continue
		for (i in 0 until proc.n) {
			if (!proc.hmdOk[i] || !aOkK[i] || (aOkR != null && !aOkR[i])) {
				pairExc[i] = 0.0
			} else {
				val o = i * 3
				val kx = aFiltK[o].toDouble()
				val ky = aFiltK[o + 1].toDouble()
				val kz = aFiltK[o + 2].toDouble()
				val rx = aFiltR[o].toDouble()
				val ry = aFiltR[o + 1].toDouble()
				val rz = aFiltR[o + 2].toDouble()
				val nk = sqrt(kx * kx + ky * ky + kz * kz)
				val nr = sqrt(rx * rx + ry * ry + rz * rz)
				pairExc[i] = max(nk, nr)
			}
		}
		val pSel = selectExcitedIndices(pairExc, thresh = 0.35, minCount = 30, maxCount = 220, fallbackTop = 120)
		val mP = pSel.size
		if (mP < 10) continue

		val rk = DoubleArray(mP * 9)
		val kk = DoubleArray(mP * 9)
		val ak = DoubleArray(mP * 3)
		sliceSlotMatricesAndK(proc, k, pSel, rRaw0 = null, outR = rk, outK = kk, outA = ak)
		val rawSumA2K = sumSqVec3(ak, mP)
		val varK = rawSumA2K / mP.toDouble() + 1e-6
		if (sqrt(rawSumA2K / mP.toDouble()) < 0.16) continue

		val rr = DoubleArray(mP * 9)
		val kr = DoubleArray(mP * 9)
		val ar = DoubleArray(mP * 3)
		if (refSlot == SLOT_HMD) {
			sliceHmdKAndA(proc, pSel, rr, kr, ar)
		} else {
			sliceSlotMatricesAndK(proc, refSlot, pSel, rRaw0 = null, outR = rr, outK = kr, outA = ar)
		}
		val rawSumA2R = sumSqVec3(ar, mP)
		val varR = rawSumA2R / mP.toDouble() + 1e-6
		if (sqrt(varR) < 0.16) continue

		val apk = DoubleArray(mP * 3)
		for (t in 0 until mP) {
			val ao = t * 3
			IkMath.mat3MulTransVec(rk, t * 9, ak[ao], ak[ao + 1], ak[ao + 2], v3, 0)
			apk[ao + 0] = v3[0]
			apk[ao + 1] = v3[1]
			apk[ao + 2] = v3[2]
		}
		buildAll24WorldAccels(rk, apk, mP, acAll, mp3, rw3)
		gramCache.prepareCandidateSlot(kk, acAll, rawSumA2K, mP)
		acc.refEvalCount++
		gramCache.evalAll48AgainstRef(acAll, kk, ar, kr, rawSumA2R, mP, priorOp, hasPriorOp, pairRes)
		tallyRefPairVote(acAll, ar, mP, varK, varR, hasPriorOp, priorQuar, pairRes, acc)
	}
	return resolveSlotVotes(k, acc, decidedIdentity)
}

private fun choosePeelCandidate(cands: List<PolaritySlotCandidate>): PolaritySlotCandidate? {
	val multi = cands.filter { it.votes.size >= 2 && it.votes.size > it.strongIdAgree }
	if (multi.isNotEmpty()) {
		return multi.maxWithOrNull(
			compareBy<PolaritySlotCandidate> { it.votes.size - it.strongIdAgree }
				.thenBy { it.votes.size }
				.thenBy { -(it.votes.sumOf { v -> v.ratio } / it.votes.size.toDouble()) },
		)
	}
	val leaf = cands.filter {
		it.votes.size == 1 && it.strongIdAgree == 0 && it.votes[0].ratio < 0.32 && it.votes[0].r2 > 0.55
	}
	return leaf.maxWithOrNull(compareBy<PolaritySlotCandidate> { -it.votes[0].ratio }.thenBy { it.votes[0].r2 })
}

internal fun UnifiedCalibrationSolver.detectAndHandleAccelPolarity(
	proc: PreprocessedStream,
	mode: String = "auto",
): PolarityReport {
	val o24Idx = IntArray(MAX_BODY_SLOTS)
	val quarantined = BooleanArray(MAX_BODY_SLOTS)
	val evaluated = BooleanArray(MAX_BODY_SLOTS)
	val decidedIdentity = BooleanArray(MAX_BODY_SLOTS)
	val faults = ArrayList<AccelPolarityFault>()
	val imuAccelSlots = proc.activeSlots.filter { proc.slotIsImu[it] && proc.slotHasAccel[it] && proc.aFilt[it] != null }
	if (mode == "off") {
		return PolarityReport(o24Idx, faults, quarantined, evaluated)
	}
	val unresolved = imuAccelSlots.toMutableList()
	val v3 = DoubleArray(3)
	val mp3 = DoubleArray(3)
	val rw3 = DoubleArray(3)
	if (imuAccelSlots.size < 2) {
		finalizeUnpeeledSlotsAndSurvivingPriors(proc, mode, unresolved, decidedIdentity, o24Idx, quarantined, evaluated, v3, mp3, rw3)
		return PolarityReport(o24Idx, faults, quarantined, evaluated)
	}

	val exc = jointExcitation(proc, imuAccelSlots)
	val sel = selectExcitedIndices(exc, thresh = 0.35, minCount = 30, maxCount = 220, fallbackTop = 120)
	val useGlobalSel = sel.size >= 30
	val m = sel.size

	val rHmdSel = if (useGlobalSel) DoubleArray(m * 9) else null
	val kHmdSel = if (useGlobalSel) DoubleArray(m * 9) else null
	val aHmdSel = if (useGlobalSel) DoubleArray(m * 3) else null
	val rSel = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
	val kSel = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
	val aSel = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
	val aPcbSel = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
	val rmsA = DoubleArray(MAX_BODY_SLOTS)
	if (useGlobalSel) {
		sliceHmdKAndA(proc, sel, rHmdSel!!, kHmdSel!!, aHmdSel!!)
		for (k in imuAccelSlots) {
			val rk = DoubleArray(m * 9)
			val kk = DoubleArray(m * 9)
			val ak = DoubleArray(m * 3)
			sliceSlotMatricesAndK(proc, k, sel, rRaw0 = null, outR = rk, outK = kk, outA = ak)
			val apk = DoubleArray(m * 3)
			val sum2 = sumSqVec3(ak, m)
			for (t in 0 until m) {
				val ao = t * 3
				IkMath.mat3MulTransVec(rk, t * 9, ak[ao], ak[ao + 1], ak[ao + 2], v3, 0)
				apk[ao + 0] = v3[0]
				apk[ao + 1] = v3[1]
				apk[ao + 2] = v3[2]
			}
			rSel[k] = rk
			kSel[k] = kk
			aSel[k] = ak
			aPcbSel[k] = apk
			rmsA[k] = sqrt(sum2 / m.toDouble())
		}
	}

	val validRefs = imuAccelSlots.toMutableSet()
	val acAll = if (useGlobalSel) Array(IkMath.O24_COUNT) { DoubleArray(m * 3) } else null
	val gramCache = PairGramCache()
	val pairRes = All48PairResult()

	for (round in 0 until imuAccelSlots.size) {
		val cands = ArrayList<PolaritySlotCandidate>()
		for (k in unresolved) {
			val sc = if (useGlobalSel) {
				scoreSlotGlobal(
					k, proc, imuAccelSlots, validRefs, m, rSel, kSel, aSel, aPcbSel, rmsA,
					aHmdSel!!, kHmdSel!!, acAll!!, gramCache, pairRes, decidedIdentity, mp3, rw3,
				)
			} else {
				scoreSlotPerPair(k, proc, imuAccelSlots, validRefs, gramCache, pairRes, decidedIdentity, v3, mp3, rw3)
			}
			if (sc != null) cands.add(sc)
		}
		val chosen = choosePeelCandidate(cands) ?: break
		val k = chosen.slot
		val bestO = chosen.bestO
		val maxR2 = chosen.votes.maxOf { it.r2 }
		val meanVert = chosen.votes.sumOf { it.vertCorr } / chosen.votes.size.toDouble()
		val isImproper = bestO < 0
		o24Idx[k] = if (isImproper) IkMath.O24_IDX_IDENTITY else bestO
		evaluated[k] = true
		faults.add(
			AccelPolarityFault(
				slot = k,
				o24Index = if (isImproper) IkMath.O24_IDX_IDENTITY else bestO,
				label = if (isImproper) "IMPROPER_REFLECTION" else IkMath.OCTAHEDRAL_O24_LABELS[bestO],
				votes = chosen.votes.size,
				r2 = maxR2,
				vertCorr = meanVert,
			),
		)
		unresolved.remove(k)

		if (!isImproper && mode == "auto" && maxR2 >= 0.42) {
			if (useGlobalSel) {
				applyO24ToSlotStreamInPlace(proc, k, bestO, aSel[k], aPcbSel[k], rSel[k], sel, m, v3, mp3, rw3)
			} else {
				applyO24ToSlotStreamInPlace(proc, k, bestO, null, null, null, null, 0, v3, mp3, rw3)
			}
		} else {
			validRefs.remove(k)
			quarantined[k] = true
		}
	}

	finalizeUnpeeledSlotsAndSurvivingPriors(proc, mode, unresolved, decidedIdentity, o24Idx, quarantined, evaluated, v3, mp3, rw3)
	return PolarityReport(o24Idx, faults, quarantined, evaluated)
}

package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.PreprocessedStream
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.StandAnchorInput
import dev.slimevr.tracking.processor.ik.UnifiedCalibrationSolver.StandAnchorResult
import kotlin.math.PI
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
import kotlin.math.tanh

// -----------------------------------------------------------------------
// Stage 1A: Floor-Invariant Stand Anchor t_0 + Optional StandLock Passthrough
// -----------------------------------------------------------------------

internal fun UnifiedCalibrationSolver.selectStandAnchorImpl(
	proc: PreprocessedStream,
	standAnchor: StandAnchorInput?,
): StandAnchorResult {
	val n = proc.n
	val hy = DoubleArray(n) { proc.hmdPos[it * 3 + 1].toDouble() }
	val hmdVxz = DoubleArray(n) {
		hypot(proc.hmdVel[it * 3 + 0].toDouble(), proc.hmdVel[it * 3 + 2].toDouble())
	}
	// Pure body angular speed (excludes HMD so head shakes never starve stand lock)
	val wBody = DoubleArray(n)
	val invK = 1.0 / proc.activeSlots.size.toDouble()
	for (i in 0 until n) {
		var s2 = 0.0
		for (k in proc.activeSlots) {
			val wf = proc.wFilt[k]!!
			val wx = wf[i * 3 + 0].toDouble()
			val wy = wf[i * 3 + 1].toDouble()
			val wz = wf[i * 3 + 2].toDouble()
			s2 += wx * wx + wy * wy + wz * wz
		}
		wBody[i] = sqrt(s2 * invK)
	}

	val win = max(3, (0.35 * proc.fs).roundToInt())
	val hmdTilt = DoubleArray(n)
	val rTmp0 = DoubleArray(9)
	for (i in 0 until n) {
		val o = i * 4
		IkMath.quatToMat3(
			proc.hmdQuat[o].toDouble(),
			proc.hmdQuat[o + 1].toDouble(),
			proc.hmdQuat[o + 2].toDouble(),
			proc.hmdQuat[o + 3].toDouble(),
			rTmp0,
			0,
		)
		hmdTilt[i] = acos(rTmp0[4].coerceIn(-1.0, 1.0))
	}
	val wSm = DoubleArray(n)
	val vSm = DoubleArray(n)
	val ySm = DoubleArray(n)
	val tiltSm = DoubleArray(n)
	rollingMeanSame(wBody, win, wSm)
	rollingMeanSame(hmdVxz, win, vSm)
	rollingMeanSame(hy, win, ySm)
	rollingMeanSame(hmdTilt, win, tiltSm)

	// Compute 95th-percentile standing height over level-head frames (tilt <= 18 deg) so looking up at the ceiling
	// during head-nod calibration cannot bias yHigh / StandLock upward by +3..+5 cm.
	val levelY = DoubleArray(n)
	var levelCnt = 0
	for (i in 0 until n) {
		if (tiltSm[i] <= 0.314159265) levelY[levelCnt++] = ySm[i]
	}
	val yHigh = if (levelCnt >= 10) {
		percentileCopy(levelY.copyOf(levelCnt), 95.0)
	} else {
		percentileCopy(ySm, 95.0)
	}
	val isLiveStandLock = standAnchor != null && !standAnchor.hasExplicitStandWindow
	val edge = max(4, win / 2)
	val cpL = proc.ctrlPos[0]
	val cvL = proc.ctrlValid[0]
	val cpR = proc.ctrlPos[1]
	val cvR = proc.ctrlValid[1]
	var bestI0 = 0
	var bestScore = Double.POSITIVE_INFINITY
	for (i in 0 until n) {
		val dyDown = max(0.0, yHigh - ySm[i])
		val tiltPen = tiltSm[i] / 0.18
		var sc = (dyDown / 0.05) *
			(dyDown / 0.05) +
			(wSm[i] / 0.12) *
			(wSm[i] / 0.12) +
			(vSm[i] / 0.12) *
			(vSm[i] / 0.12) +
			tiltPen *
			tiltPen
		// Prefer hands-down relaxed standing when controllers are tracked so raised UI clicks do not bias rRaw0[L_UA/R_UA]
		if (!isLiveStandLock && cpL != null && cvL[i]) {
			val dropL = hy[i] - cpL[i * 3 + 1].toDouble()
			if (dropL < 0.55) {
				val r = (0.55 - dropL) / 0.18
				sc += 0.5 * r * r
			}
		}
		if (!isLiveStandLock && cpR != null && cvR[i]) {
			val dropR = hy[i] - cpR[i * 3 + 1].toDouble()
			if (dropR < 0.55) {
				val r = (0.55 - dropR) / 0.18
				sc += 0.5 * r * r
			}
		}
		if (n > 2 * edge + 4 && (i < edge || i >= n - edge)) sc += 1e3
		if (sc < bestScore) {
			bestScore = sc
			bestI0 = i
		}
	}

	val hw = max(1, (0.15 * proc.fs).roundToInt())
	val lo = max(0, bestI0 - hw)
	val hi = min(n, bestI0 + hw + 1)
	val cnt = max(1, hi - lo).toDouble()

	val workMtM = DoubleArray(9)
	val workA = DoubleArray(9)
	val workV = DoubleArray(9)
	val workE = DoubleArray(3)
	val sum9 = DoubleArray(9)
	val rTmp = DoubleArray(9)

	val rRaw0 = Array(MAX_BODY_SLOTS) { IkMath.identityMat3() }
	for (k in proc.activeSlots) {
		// If external StandLock provides a valid stand quaternion for this slot, use it directly
		val extQ = standAnchor?.qRawStand?.getOrNull(k)
		if (extQ != null && IkMath.isFiniteNonZeroQuat(extQ)) {
			IkMath.quatToMat3(extQ, rRaw0[k], 0)
		} else {
			sum9.fill(0.0)
			val qf = proc.qFilt[k]!!
			for (i in lo until hi) {
				val o = i * 4
				IkMath.quatToMat3(qf[o].toDouble(), qf[o + 1].toDouble(), qf[o + 2].toDouble(), qf[o + 3].toDouble(), rTmp, 0)
				for (c in 0 until 9) sum9[c] += rTmp[c]
			}
			for (c in 0 until 9) sum9[c] /= cnt
			IkMath.projectToSo3InPlace(sum9, 0, rRaw0[k], 0, workMtM, workA, workV, workE)
		}
	}

	sum9.fill(0.0)
	var yMean = 0.0
	for (i in lo until hi) {
		val o = i * 4
		IkMath.quatToMat3(
			proc.hmdQuat[o].toDouble(),
			proc.hmdQuat[o + 1].toDouble(),
			proc.hmdQuat[o + 2].toDouble(),
			proc.hmdQuat[o + 3].toDouble(),
			rTmp,
			0,
		)
		for (c in 0 until 9) sum9[c] += rTmp[c]
		yMean += hy[i]
	}
	for (c in 0 until 9) sum9[c] /= cnt
	val rHmd0 = DoubleArray(9)
	IkMath.projectToSo3InPlace(sum9, 0, rHmd0, 0, workMtM, workA, workV, workE)

	val yStand = if (standAnchor != null && standAnchor.yStandM.isFinite() && standAnchor.yStandM > 0.3) {
		standAnchor.yStandM
	} else {
		yMean / cnt
	}
	val psiHmd0 = if (standAnchor != null && standAnchor.hmdYawStandRad.isFinite()) {
		IkMath.wrapRad(standAnchor.hmdYawStandRad)
	} else {
		IkMath.hmdYawRadFromMat3(rHmd0, 0)
	}

	return StandAnchorResult(
		i0 = bestI0,
		t0Sec = if (isLiveStandLock) proc.tSec[0] else proc.tSec[bestI0],
		yStandHmd = yStand,
		yHighP95 = yHigh,
		rHmd0 = rHmd0,
		psiHmd0 = psiHmd0,
		rRaw0 = rRaw0,
	)
}

// -----------------------------------------------------------------------
// Stage 1B: Centered Bayes-Factor Role Verification + Forearm Sphere
// -----------------------------------------------------------------------

internal fun UnifiedCalibrationSolver.activeTreeEdges(active: IntArray): List<Pair<Int, Int>> {
	val s = active.toSet()
	val edges = ArrayList<Pair<Int, Int>>(10)
	if (SLOT_CHEST in s && SLOT_WAIST in s) {
		edges.add(SLOT_CHEST to SLOT_WAIST)
		if (SLOT_HIP in s) edges.add(SLOT_WAIST to SLOT_HIP)
	} else if (SLOT_CHEST in s && SLOT_HIP in s) {
		edges.add(SLOT_CHEST to SLOT_HIP)
	}
	if (SLOT_HIP in s) {
		if (SLOT_L_TH in s) edges.add(SLOT_HIP to SLOT_L_TH)
		if (SLOT_R_TH in s) edges.add(SLOT_HIP to SLOT_R_TH)
	}
	if (SLOT_L_TH in s && SLOT_L_SH in s) edges.add(SLOT_L_TH to SLOT_L_SH)
	if (SLOT_R_TH in s && SLOT_R_SH in s) edges.add(SLOT_R_TH to SLOT_R_SH)
	if (SLOT_CHEST in s) {
		if (SLOT_L_UA in s) edges.add(SLOT_CHEST to SLOT_L_UA)
		if (SLOT_R_UA in s) edges.add(SLOT_CHEST to SLOT_R_UA)
	}
	if (SLOT_L_SH in s && SLOT_L_FOOT in s) edges.add(SLOT_L_SH to SLOT_L_FOOT)
	if (SLOT_R_SH in s && SLOT_R_FOOT in s) edges.add(SLOT_R_SH to SLOT_R_FOOT)
	return edges
}

internal fun UnifiedCalibrationSolver.hingeAxisResidual(w1: FloatArray, w2: FloatArray, n: Int): Double {
	var actCnt = 0
	val g1 = DoubleArray(9)
	val g2 = DoubleArray(9)
	for (i in 0 until n) {
		val o = i * 3
		val x1 = w1[o].toDouble()
		val y1 = w1[o + 1].toDouble()
		val z1 = w1[o + 2].toDouble()
		val x2 = w2[o].toDouble()
		val y2 = w2[o + 1].toDouble()
		val z2 = w2[o + 2].toDouble()
		val n1 = sqrt(x1 * x1 + y1 * y1 + z1 * z1)
		val n2 = sqrt(x2 * x2 + y2 * y2 + z2 * z2)
		if (n1 + n2 > 0.6) {
			actCnt++
			g1[0] += x1 * x1
			g1[1] += x1 * y1
			g1[2] += x1 * z1
			g1[4] += y1 * y1
			g1[5] += y1 * z1
			g1[8] += z1 * z1
			g2[0] += x2 * x2
			g2[1] += x2 * y2
			g2[2] += x2 * z2
			g2[4] += y2 * y2
			g2[5] += y2 * z2
			g2[8] += z2 * z2
		}
	}
	if (actCnt < 20) return 0.5
	g1[3] = g1[1]
	g1[6] = g1[2]
	g1[7] = g1[5]
	g2[3] = g2[1]
	g2[6] = g2[2]
	g2[7] = g2[5]
	val eigs = DoubleArray(3)
	val workA = DoubleArray(9)
	val v1 = DoubleArray(9)
	val v2 = DoubleArray(9)
	if (!IkMath.cyclicJacobiSymmetric(3, g1, 0, eigs, workA, v1, ascending = false)) return 0.5
	if (!IkMath.cyclicJacobiSymmetric(3, g2, 0, eigs, workA, v2, ascending = false)) return 0.5
	val j1x = v1[0]
	val j1y = v1[3]
	val j1z = v1[6]
	val j2x = v2[0]
	val j2y = v2[3]
	val j2z = v2[6]
	var sumC1 = 0.0
	var sumC2 = 0.0
	var sumDiff2 = 0.0
	for (i in 0 until n) {
		val o = i * 3
		val x1 = w1[o].toDouble()
		val y1 = w1[o + 1].toDouble()
		val z1 = w1[o + 2].toDouble()
		val x2 = w2[o].toDouble()
		val y2 = w2[o + 1].toDouble()
		val z2 = w2[o + 2].toDouble()
		if (sqrt(x1 * x1 + y1 * y1 + z1 * z1) + sqrt(x2 * x2 + y2 * y2 + z2 * z2) <= 0.6) continue
		val cx1 = y1 * j1z - z1 * j1y
		val cy1 = z1 * j1x - x1 * j1z
		val cz1 = x1 * j1y - y1 * j1x
		val c1 = sqrt(cx1 * cx1 + cy1 * cy1 + cz1 * cz1)
		val cx2 = y2 * j2z - z2 * j2y
		val cy2 = z2 * j2x - x2 * j2z
		val cz2 = x2 * j2y - y2 * j2x
		val c2 = sqrt(cx2 * cx2 + cy2 * cy2 + cz2 * cz2)
		sumC1 += c1 * c1
		sumC2 += c2 * c2
		val d = c1 - c2
		sumDiff2 += d * d
	}
	val invCnt = 1.0 / actCnt.toDouble()
	val denom = sqrt((sumC1 + sumC2) * invCnt) + 0.1
	return sqrt(sumDiff2 * invCnt) / denom
}

internal class RoleCheckResult(
	val swapped: Boolean,
	val permToCanonical: IntArray, // length MAX_BODY_SLOTS: canonical slot c -> raw slot r (-1 if inactive)
	val scoreUser: Double,
	val scoreBest: Double,
	val margin: Double,
	val lrSignedM: Double,
	val swapCandidates: List<SwapCandidate>,
)

internal fun UnifiedCalibrationSolver.verifyAndReassignRoles(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	quarantined: BooleanArray,
	enable: Boolean,
	blindMode: Boolean,
	pacer: CooperativePacer?,
	excludeMask: BooleanArray? = null,
): RoleCheckResult {
	val active = proc.activeSlots
	val idMap = IntArray(MAX_BODY_SLOTS) { -1 }
	for (k in active) idMap[k] = k
	if (!enable || active.size < 4) {
		return RoleCheckResult(false, idMap, 0.0, 0.0, 0.0, 0.0, emptyList())
	}

	// Accel-eligible slots: IMU + accel + not quarantined
	val accelOk = BooleanArray(MAX_BODY_SLOTS) { k ->
		proc.slotIsImu[k] && proc.slotHasAccel[k] && proc.aFilt[k] != null && !quarantined[k]
	}
	val cleanAccelSlots = active.filter { accelOk[it] }

	val n = proc.n
	val exc = DoubleArray(n)
	val tmpMed = DoubleArray(max(1, cleanAccelSlots.size))
	for (i in 0 until n) {
		if (excludeMask != null && excludeMask[i]) {
			exc[i] = 0.0
			continue
		}
		var medA = 0.0
		if (cleanAccelSlots.isNotEmpty()) {
			for (idx in cleanAccelSlots.indices) {
				val aArr = proc.aFilt[cleanAccelSlots[idx]]!!
				val ax = aArr[i * 3 + 0].toDouble()
				val ay = aArr[i * 3 + 1].toDouble()
				val az = aArr[i * 3 + 2].toDouble()
				tmpMed[idx] = sqrt(ax * ax + ay * ay + az * az)
			}
			medA = IkMath.medianInPlace(tmpMed, cleanAccelSlots.size)
		}
		val hx = proc.hmdAcc[i * 3 + 0].toDouble()
		val hy = proc.hmdAcc[i * 3 + 1].toDouble()
		val hz = proc.hmdAcc[i * 3 + 2].toDouble()
		exc[i] = max(medA, sqrt(hx * hx + hy * hy + hz * hz))
	}
	val sel = selectExcitedIndices(exc, thresh = 0.30, minCount = 40, maxCount = 260, fallbackTop = 180)
	val m = sel.size
	if (m < 10 || (!blindMode && (n < 60 || m < 30))) return RoleCheckResult(false, idMap, 0.0, 0.0, 0.0, 0.0, emptyList())

	val rtSel = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
	val ktSel = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
	val aSel = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
	val rmsA = DoubleArray(MAX_BODY_SLOTS)
	val rmsW = DoubleArray(MAX_BODY_SLOTS)
	val cAcc = DoubleArray(MAX_BODY_SLOTS)
	val cAng = DoubleArray(MAX_BODY_SLOTS)

	for (k in active) {
		val rtk = DoubleArray(m * 9)
		val ktk = DoubleArray(m * 9)
		val ak = DoubleArray(m * 3)
		sliceSlotMatricesAndK(proc, k, sel, rRaw0 = stand.rRaw0[k], outR = rtk, outK = ktk, outA = ak)
		rtSel[k] = rtk
		ktSel[k] = ktk
		aSel[k] = ak
		var sa2 = 0.0
		var sw2 = 0.0
		val wf = proc.wFilt[k]!!
		val aNormTmp = if (accelOk[k]) DoubleArray(m) else null
		for (t in 0 until m) {
			val ao = t * 3
			if (accelOk[k] && aNormTmp != null) {
				aNormTmp[t] = sqrt(ak[ao] * ak[ao] + ak[ao + 1] * ak[ao + 1] + ak[ao + 2] * ak[ao + 2])
			}
			val wi = sel[t] * 3
			val wx = wf[wi].toDouble()
			val wy = wf[wi + 1].toDouble()
			val wz = wf[wi + 2].toDouble()
			sw2 += wx * wx + wy * wy + wz * wz
		}
		if (accelOk[k] && aNormTmp != null) {
			val sortedN = aNormTmp.copyOf()
			IkMath.sortInPlace(sortedN, m)
			val capA = max(2.5, 3.0 * IkMath.percentileSorted(sortedN, m, 75.0))
			for (t in 0 until m) {
				val v = min(aNormTmp[t], capA)
				sa2 += v * v
			}
		}
		rmsA[k] = sqrt(sa2 / m.toDouble())
		rmsW[k] = sqrt(sw2 / m.toDouble())
		cAcc[k] = if (accelOk[k]) (rmsA[k] * rmsA[k]) / (rmsA[k] * rmsA[k] + 0.09 * 0.09) else 0.0
		cAng[k] = (rmsW[k] * rmsW[k]) / (rmsW[k] * rmsW[k] + 0.12 * 0.12)
	}

	// Pairwise accel coupling matrices
	val nres = Array(MAX_BODY_SLOTS) { DoubleArray(MAX_BODY_SLOTS) { NR_NULL_EDGE } }
	val pairPsi = Array(MAX_BODY_SLOTS) { DoubleArray(MAX_BODY_SLOTS) }
	val pairUi = Array(MAX_BODY_SLOTS) { Array(MAX_BODY_SLOTS) { DoubleArray(3) } }
	val pairUj = Array(MAX_BODY_SLOTS) { Array(MAX_BODY_SLOTS) { DoubleArray(3) } }
	val pfScratch = PairFitScratch()

	for (aiIdx in active.indices) {
		val i = active[aiIdx]
		for (ajIdx in aiIdx + 1 until active.size) {
			val j = active[ajIdx]
			pacer?.maybeYield(0L)
			if (!accelOk[i] || !accelOk[j]) {
				nres[i][j] = NR_NULL_EDGE
				nres[j][i] = NR_NULL_EDGE
				continue
			}
			val pf = pairAccelFitFast(aSel[i]!!, ktSel[i]!!, aSel[j]!!, ktSel[j]!!, m, nYaw = 12, ridge = 0.04, sc = pfScratch, robustCauchy = true)
			val scale = sqrt(0.5 * (rmsA[i] * rmsA[i] + rmsA[j] * rmsA[j]) + 0.08 * 0.08)
			val nr = sqrt(pf.err) / scale
			nres[i][j] = nr
			nres[j][i] = nr
			pairPsi[i][j] = pf.psi
			pairPsi[j][i] = IkMath.wrapRad(-pf.psi)
			pairUi[i][j] = pf.ui
			pairUj[i][j] = pf.uj
			pairUi[j][i] = pf.uj
			pairUj[j][i] = pf.ui
		}
	}

	// HMD -> node coupling
	val rHmdSel = DoubleArray(m * 9)
	val kHmdSel = DoubleArray(m * 9)
	val aHmdSel = DoubleArray(m * 3)
	sliceHmdKAndA(proc, sel, rHmdSel, kHmdSel, aHmdSel)
	val aNeckNom = DoubleArray(m * 3)
	var sh2 = 0.0
	val v3 = DoubleArray(3)
	for (t in 0 until m) {
		val ao = t * 3
		sh2 += aHmdSel[ao] * aHmdSel[ao] + aHmdSel[ao + 1] * aHmdSel[ao + 1] + aHmdSel[ao + 2] * aHmdSel[ao + 2]
		IkMath.mat3MulVec(kHmdSel, t * 9, 0.0, -0.085, 0.11, v3, 0)
		aNeckNom[ao + 0] = aHmdSel[ao + 0] + v3[0]
		aNeckNom[ao + 1] = aHmdSel[ao + 1] + v3[1]
		aNeckNom[ao + 2] = aHmdSel[ao + 2] + v3[2]
	}
	val rmsH = sqrt(sh2 / m.toDouble())
	val cAccHmd = (rmsH * rmsH) / (rmsH * rmsH + 0.09 * 0.09)
	val hmdNres = DoubleArray(MAX_BODY_SLOTS) { NR_NULL_EDGE }
	val hmdPsi = DoubleArray(MAX_BODY_SLOTS)
	val hmdU = Array(MAX_BODY_SLOTS) { DoubleArray(3) }
	val emptyK = DoubleArray(0)
	for (i in active) {
		if (!accelOk[i]) continue
		val pf = pairAccelFitFast(aSel[i]!!, ktSel[i]!!, aNeckNom, emptyK, m, zeroKj = true, nYaw = 12, ridge = 0.06, sc = pfScratch, robustCauchy = true)
		val scale = sqrt(0.5 * (rmsA[i] * rmsA[i] + rmsH * rmsH) + 0.08 * 0.08)
		hmdNres[i] = sqrt(pf.err) / scale
		hmdPsi[i] = pf.psi
		hmdU[i] = pf.ui
	}

	// Hinge coupling matrix (orientation-only: works even for optical trackers and quarantined slots!)
	val hingeMat = Array(MAX_BODY_SLOTS) { DoubleArray(MAX_BODY_SLOTS) { 0.5 } }
	for (aiIdx in active.indices) {
		val i = active[aiIdx]
		for (ajIdx in aiIdx + 1 until active.size) {
			val j = active[ajIdx]
			val hr = hingeAxisResidual(proc.wFilt[i]!!, proc.wFilt[j]!!, n)
			hingeMat[i][j] = hr
			hingeMat[j][i] = hr
		}
	}

	// Controller-to-arm coupling (independent controller-excited frame selection!)
	val ctrlNres = Array(MAX_BODY_SLOTS) { DoubleArray(2) { NR_NULL_CTRL } }
	val ctrlObsW = Array(MAX_BODY_SLOTS) { DoubleArray(2) }
	val hasCtrl = BooleanArray(2) { s ->
		if (proc.ctrlPos[s] == null) {
			false
		} else {
			var c = 0
			for (i in 0 until n) if (proc.ctrlValid[s][i]) c++
			c.toDouble() / n.toDouble() > 0.25
		}
	}
	for (s in 0 until 2) {
		if (!hasCtrl[s]) continue
		val validIdx = ArrayList<Int>()
		for (i in 0 until n) if (proc.ctrlValid[s][i]) validIdx.add(i)
		if (validIdx.size < 25) continue
		val ca = proc.ctrlAcc[s]!!
		val excC = DoubleArray(validIdx.size) { idx ->
			val f = validIdx[idx]
			val x = ca[f * 3].toDouble()
			val y = ca[f * 3 + 1].toDouble()
			val z = ca[f * 3 + 2].toDouble()
			sqrt(x * x + y * y + z * z)
		}
		val localSel = selectExcitedIndices(excC, thresh = 0.35, minCount = 35, maxCount = 220, fallbackTop = 160)
		val csel = IntArray(localSel.size) { validIdx[localSel[it]] }
		val mc = csel.size
		val ac = DoubleArray(mc * 3)
		var sc2 = 0.0
		for (t in 0 until mc) {
			val f = csel[t]
			val x = ca[f * 3].toDouble()
			val y = ca[f * 3 + 1].toDouble()
			val z = ca[f * 3 + 2].toDouble()
			ac[t * 3 + 0] = x
			ac[t * 3 + 1] = y
			ac[t * 3 + 2] = z
			sc2 += x * x + y * y + z * z
		}
		val rmsC = sqrt(sc2 / mc.toDouble())
		val cCtrlS = (rmsC * rmsC) / (rmsC * rmsC + 0.35 * 0.35)
		val rtTmp = DoubleArray(mc * 9)
		val ktTmp = DoubleArray(mc * 9)
		val aiTmp = DoubleArray(mc * 3)
		for (i in active) {
			if (!accelOk[i]) continue
			sliceSlotMatricesAndK(proc, i, csel, rRaw0 = stand.rRaw0[i], outR = rtTmp, outK = ktTmp, outA = aiTmp)
			var sai2 = 0.0
			for (t in 0 until mc) {
				val o = t * 3
				sai2 += aiTmp[o] * aiTmp[o] + aiTmp[o + 1] * aiTmp[o + 1] + aiTmp[o + 2] * aiTmp[o + 2]
			}
			val rmsAiC = sqrt(sai2 / mc.toDouble())
			val cAiC = (rmsAiC * rmsAiC) / (rmsAiC * rmsAiC + 0.09 * 0.09)
			val pf = pairAccelFitFast(aiTmp, ktTmp, ac, emptyK, mc, zeroKj = true, nYaw = 12, ridge = 0.05, uCap = 0.55, sc = pfScratch, robustCauchy = true)
			val scale = sqrt(0.5 * (rmsAiC * rmsAiC + rmsC * rmsC) + 0.10 * 0.10)
			ctrlNres[i][s] = sqrt(pf.err) / scale
			ctrlObsW[i][s] = sqrt(cCtrlS * cAiC)
		}
	}

	// Lazy-cached Forearm-Sphere Distance-Constancy Bayes factor (works for BOTH IMU & optical UA!)
	val ctrlSub = arrayOfNulls<IntArray>(2)
	for (s in 0 until 2) {
		if (!hasCtrl[s]) continue
		val vs = ArrayList<Int>()
		for (i in 0 until n) if (proc.ctrlValid[s][i] && proc.hmdOk[i]) vs.add(i)
		if (vs.size >= 25) {
			val take = min(160, vs.size)
			ctrlSub[s] = IntArray(take) { j ->
				val pos = if (take > 1) ((j.toLong() * (vs.size - 1).toLong()) / (take - 1).toLong()).toInt() else 0
				vs[pos]
			}
		}
	}
	val sphCos24 = DoubleArray(24) { cos(-PI + 2.0 * PI * it / 24.0) }
	val sphSin24 = DoubleArray(24) { sin(-PI + 2.0 * PI * it / 24.0) }
	val treeEdges = activeTreeEdges(active)
	val activeSet = active.toSet()

	val roleCtx = RoleVerificationContext(
		proc = proc,
		stand = stand,
		active = active,
		activeSet = activeSet,
		treeEdges = treeEdges,
		idMap = idMap,
		quarantined = quarantined,
		accelOk = accelOk,
		rmsA = rmsA,
		cAcc = cAcc,
		cAccHmd = cAccHmd,
		cAng = cAng,
		hmdNres = hmdNres,
		hmdPsi = hmdPsi,
		hmdU = hmdU,
		hasCtrl = hasCtrl,
		ctrlObsW = ctrlObsW,
		ctrlNres = ctrlNres,
		ctrlSub = ctrlSub,
		nres = nres,
		pairPsi = pairPsi,
		pairUi = pairUi,
		pairUj = pairUj,
		hingeMat = hingeMat,
		blindMode = blindMode,
		sphCos24 = sphCos24,
		sphSin24 = sphSin24,
	)

	val userScore = scoreRoleAssignment(roleCtx, idMap)
	val idLrSigned = computeRoleLrSigned(roleCtx, idMap)
	var bestAssign = idMap.copyOf()
	var bestScore = userScore
	var bestAgree = active.size

	// Warm-start with all single-pair IMU swaps (O(K^2)) to tighten B&B upper bound immediately
	for (iIdx in active.indices) {
		val a = active[iIdx]
		if (!proc.slotIsImu[a]) continue
		for (jIdx in iIdx + 1 until active.size) {
			val b = active[jIdx]
			if (!proc.slotIsImu[b]) continue
			val cand = idMap.copyOf()
			cand[a] = idMap[b]
			cand[b] = idMap[a]
			val sc = scoreRoleAssignment(roleCtx, cand)
			if (sc < bestScore - 1e-9) {
				bestScore = sc
				bestAssign = cand
				bestAgree = roleAgreeCount(active, idMap, cand)
			}
		}
	}

	val bnbState = runRoleTreeBranchAndBound(
		ctx = roleCtx,
		userScore = userScore,
		idLrSigned = idLrSigned,
		initBestAssign = bestAssign,
		initBestScore = bestScore,
		initBestAgree = bestAgree,
		pacer = pacer,
	)
	bestAssign = bnbState.bestAssign
	bestScore = bnbState.bestScore

	return resolveRoleSymmetryAndBuildResult(
		ctx = roleCtx,
		userScore = userScore,
		idLrSigned = idLrSigned,
		initBestAssign = bestAssign,
		initBestScore = bestScore,
	)
}

internal class RoleVerificationContext(
	val proc: PreprocessedStream,
	val stand: StandAnchorResult,
	val active: IntArray,
	val activeSet: Set<Int>,
	val treeEdges: List<Pair<Int, Int>>,
	val idMap: IntArray,
	val quarantined: BooleanArray,
	val accelOk: BooleanArray,
	val rmsA: DoubleArray,
	val cAcc: DoubleArray,
	val cAccHmd: Double,
	val cAng: DoubleArray,
	val hmdNres: DoubleArray,
	val hmdPsi: DoubleArray,
	val hmdU: Array<DoubleArray>,
	val hasCtrl: BooleanArray,
	val ctrlObsW: Array<DoubleArray>,
	val ctrlNres: Array<DoubleArray>,
	val ctrlSub: Array<IntArray?>,
	val nres: Array<DoubleArray>,
	val pairPsi: Array<DoubleArray>,
	val pairUi: Array<Array<DoubleArray>>,
	val pairUj: Array<Array<DoubleArray>>,
	val hingeMat: Array<DoubleArray>,
	val blindMode: Boolean,
	val sphCos24: DoubleArray,
	val sphSin24: DoubleArray,
) {
	val sphereCache: Array<DoubleArray?> = arrayOfNulls(UnifiedCalibrationSolver.MAX_BODY_SLOTS * 2)
	val v3 = DoubleArray(3)
}

internal class RoleBnbState(
	val ctx: RoleVerificationContext,
	val pacer: CooperativePacer?,
	val order: IntArray,
	val kOrd: Int,
	val parentDepth: IntArray,
	val parentCanon: IntArray,
	val unaryCost: Array<DoubleArray>,
	val edgeCost: Array<DoubleArray>,
	val hasSphereSide: IntArray,
	val activeImuSlots: IntArray,
	val minFromParent: Array<DoubleArray>,
	val minNodeUnbound: DoubleArray,
	val hasLegSep: Boolean,
	val dLsh: Int,
	val dRth: Int,
	val dRsh: Int,
	val legHalfLb: DoubleArray,
	val minLegHalfLb: Double,
	val canBreakLegSym: Boolean,
	val curAssign: IntArray,
	val usedRaw: BooleanArray,
	val candRaw: Array<IntArray>,
	val candDelta: Array<DoubleArray>,
	var bestAssign: IntArray,
	var bestScore: Double,
	var bestAgree: Int,
	var bnbCutoff: Double,
	var nodesVisited: Int,
	val maxBnbNodes: Int,
)

internal fun UnifiedCalibrationSolver.pairAccWeight(accelOk: BooleanArray, rmsA: DoubleArray, i: Int, j: Int): Double {
	if (!accelOk[i] || !accelOk[j]) return 0.0
	val p2 = 0.5 * (rmsA[i] * rmsA[i] + rmsA[j] * rmsA[j])
	return p2 / (p2 + 0.10 * 0.10)
}

internal fun UnifiedCalibrationSolver.roleAgreeCount(active: IntArray, idMap: IntArray, a: IntArray): Int {
	var cnt = 0
	for (c in active) if (a[c] == idMap[c]) cnt++
	return cnt
}

internal fun UnifiedCalibrationSolver.computeRobustBodyHeadingForChest(ctx: RoleVerificationContext, rch: Int, phiCh: Double): Double {
	val proc = ctx.proc
	val stand = ctx.stand
	val n = proc.n
	val qCh = proc.qFilt[rch]!!
	val r0Ch = stand.rRaw0[rch]
	val rTmp = DoubleArray(9)
	val rt = DoubleArray(9)
	val rH = DoubleArray(9)
	val sinList = DoubleArray(n)
	val cosList = DoubleArray(n)
	var upCnt = 0
	val cp = cos(phiCh)
	val sp = sin(phiCh)
	for (i in 0 until n) {
		if (!proc.hmdOk[i]) continue
		val qo = i * 4
		IkMath.quatToMat3(qCh[qo].toDouble(), qCh[qo + 1].toDouble(), qCh[qo + 2].toDouble(), qCh[qo + 3].toDouble(), rTmp, 0)
		// rt[1,1] = row1(rTmp) . row1(r0Ch)
		val rt11 = rTmp[3] * r0Ch[3] + rTmp[4] * r0Ch[4] + rTmp[5] * r0Ch[5]
		if (rt11 <= 0.85) continue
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
		sinList[upCnt] = sin(cand)
		cosList[upCnt] = cos(cand)
		upCnt++
	}
	if (upCnt < 15) return stand.psiHmd0
	val medS = IkMath.medianInPlace(sinList, upCnt)
	val medC = IkMath.medianInPlace(cosList, upCnt)
	if (medS * medS + medC * medC < 1e-12) return stand.psiHmd0
	return atan2(medS, medC)
}

internal fun UnifiedCalibrationSolver.getRoleSphereScores(ctx: RoleVerificationContext, rch: Int, sideS: Int): DoubleArray {
	val key = rch * 2 + sideS
	val cached = ctx.sphereCache[key]
	if (cached != null) return cached
	val scores = DoubleArray(MAX_BODY_SLOTS)
	val sub = ctx.ctrlSub[sideS]
	if (sub == null) {
		ctx.sphereCache[key] = scores
		return scores
	}
	val proc = ctx.proc
	val stand = ctx.stand
	val v3 = ctx.v3
	val ms = sub.size
	val phiCh = IkMath.wrapRad(-ctx.hmdPsi[rch])
	val psiB0 = computeRobustBodyHeadingForChest(ctx, rch, phiCh)
	val ryLeft = DoubleArray(9)
	val ryRight = DoubleArray(9)
	IkMath.rotYMat3(phiCh, ryLeft, 0)
	IkMath.rotYMat3(psiB0 - phiCh, ryRight, 0)
	val signS = if (sideS == 0) -1.0 else 1.0
	val dpSh = DoubleArray(ms * 3)
	val rTmp = DoubleArray(9)
	val rtTmp = DoubleArray(9)
	val rChW = DoubleArray(9)
	val qCh = proc.qFilt[rch]!!
	val r0Ch = stand.rRaw0[rch]
	val cpArr = proc.ctrlPos[sideS]!!
	var muDpX = 0.0
	var muDpY = 0.0
	var muDpZ = 0.0
	val nullD = DoubleArray(ms)
	var nullSum = 0.0
	for (t in 0 until ms) {
		val f = sub[t]
		val qo = f * 4
		val po = f * 3
		IkMath.quatToMat3(
			proc.hmdQuat[qo].toDouble(),
			proc.hmdQuat[qo + 1].toDouble(),
			proc.hmdQuat[qo + 2].toDouble(),
			proc.hmdQuat[qo + 3].toDouble(),
			rTmp,
			0,
		)
		IkMath.mat3MulVec(rTmp, 0, 0.0, -0.085, 0.11, v3, 0)
		val pnx = proc.hmdPos[po + 0].toDouble() + v3[0]
		val pny = proc.hmdPos[po + 1].toDouble() + v3[1]
		val pnz = proc.hmdPos[po + 2].toDouble() + v3[2]

		IkMath.quatToMat3(qCh[qo].toDouble(), qCh[qo + 1].toDouble(), qCh[qo + 2].toDouble(), qCh[qo + 3].toDouble(), rTmp, 0)
		IkMath.mat3MulTransB(rTmp, 0, r0Ch, 0, rtTmp, 0)
		IkMath.mat3Mul(ryLeft, 0, rtTmp, 0, rTmp, 0)
		IkMath.mat3Mul(rTmp, 0, ryRight, 0, rChW, 0)
		val psx = pnx + 0.18 * signS * rChW[0] - 0.09 * rChW[1]
		val psy = pny + 0.18 * signS * rChW[3] - 0.09 * rChW[4]
		val psz = pnz + 0.18 * signS * rChW[6] - 0.09 * rChW[7]

		val dpx = cpArr[po + 0].toDouble() - psx
		val dpy = cpArr[po + 1].toDouble() - psy
		val dpz = cpArr[po + 2].toDouble() - psz
		dpSh[t * 3 + 0] = dpx
		dpSh[t * 3 + 1] = dpy
		dpSh[t * 3 + 2] = dpz
		muDpX += dpx
		muDpY += dpy
		muDpZ += dpz
		val dn = sqrt(dpx * dpx + dpy * dpy + dpz * dpz)
		nullD[t] = dn
		nullSum += dn
	}
	muDpX /= ms.toDouble()
	muDpY /= ms.toDouble()
	muDpZ /= ms.toDouble()
	var dpVar = 0.0
	for (t in 0 until ms) {
		val dx = dpSh[t * 3 + 0] - muDpX
		val dy = dpSh[t * 3 + 1] - muDpY
		val dz = dpSh[t * 3 + 2] - muDpZ
		dpVar += dx * dx + dy * dy + dz * dz
	}
	val dpStd = sqrt(dpVar / ms.toDouble())
	val wSph = (dpStd * dpStd) / (dpStd * dpStd + 0.12 * 0.12)
	val nullMu = nullSum / ms.toDouble()
	var nullVar = 0.0
	for (t in 0 until ms) {
		val d = nullD[t] - nullMu
		nullVar += d * d
	}
	val nullErr = sqrt(nullVar / ms.toDouble()) + 0.8 * (max(0.0, 0.22 - nullMu) + max(0.0, nullMu - 0.58))
	val denom = max(nullErr, 0.05)

	val uyK = DoubleArray(ms * 3)
	val dists = DoubleArray(ms)
	val sphCos24 = ctx.sphCos24
	val sphSin24 = ctx.sphSin24
	for (k in ctx.active) {
		val qk = proc.qFilt[k]!!
		val r0k = stand.rRaw0[k]
		for (t in 0 until ms) {
			val f = sub[t]
			val qo = f * 4
			IkMath.quatToMat3(qk[qo].toDouble(), qk[qo + 1].toDouble(), qk[qo + 2].toDouble(), qk[qo + 3].toDouble(), rTmp, 0)
			IkMath.mat3MulTransB(rTmp, 0, r0k, 0, rtTmp, 0)
			uyK[t * 3 + 0] = rtTmp[1]
			uyK[t * 3 + 1] = rtTmp[4]
			uyK[t * 3 + 2] = rtTmp[7]
		}
		var bestErr = Double.POSITIVE_INFINITY
		for (g in 0 until 24) {
			val cg = sphCos24[g]
			val sg = sphSin24[g]
			var sumD = 0.0
			for (t in 0 until ms) {
				val u0 = uyK[t * 3 + 0]
				val u1 = uyK[t * 3 + 1]
				val u2 = uyK[t * 3 + 2]
				val vx = (cg * u0 + sg * u2) * (-0.30)
				val vy = u1 * (-0.30)
				val vz = (-sg * u0 + cg * u2) * (-0.30)
				val ex = dpSh[t * 3 + 0] - vx
				val ey = dpSh[t * 3 + 1] - vy
				val ez = dpSh[t * 3 + 2] - vz
				val dn = sqrt(ex * ex + ey * ey + ez * ez)
				dists[t] = dn
				sumD += dn
			}
			val muD = sumD / ms.toDouble()
			var varD = 0.0
			for (t in 0 until ms) {
				val d = dists[t] - muD
				varD += d * d
			}
			val pen = max(0.0, 0.22 - muD) + max(0.0, muD - 0.58)
			val errG = sqrt(varD / ms.toDouble()) + 0.8 * pen
			if (errG < bestErr) bestErr = errG
		}
		val relImp = ((bestErr - nullErr) / denom).coerceIn(-0.8, 0.4)
		scores[k] = 1.0 * wSph * relImp
	}
	ctx.sphereCache[key] = scores
	return scores
}

internal fun UnifiedCalibrationSolver.scoreRoleAssignment(ctx: RoleVerificationContext, assign: IntArray): Double {
	val activeSet = ctx.activeSet
	val accelOk = ctx.accelOk
	val rmsA = ctx.rmsA
	val cAcc = ctx.cAcc
	val cAng = ctx.cAng
	val nres = ctx.nres
	val quarantined = ctx.quarantined
	val slotIsImu = ctx.proc.slotIsImu
	val hasCtrl = ctx.hasCtrl
	val ctrlObsW = ctx.ctrlObsW
	val ctrlNres = ctx.ctrlNres
	var total = 0.0
	if (SLOT_CHEST in activeSet) {
		val rc = assign[SLOT_CHEST]
		val wHc = sqrt(cAcc[rc] * ctx.cAccHmd)
		total += 1.8 * wHc * (ctx.hmdNres[rc] - NR_NULL_EDGE)
		val ucY = ctx.hmdU[rc][1]
		if (ucY < -0.06) {
			total += 0.6 * wHc * cAng[rc] * (-ucY - 0.06)
		}
	}
	for ((pSlot, cSlot) in ctx.treeEdges) {
		val rp = assign[pSlot]
		val rc = assign[cSlot]
		val nr = nres[rp][rc]
		val wAccPc = pairAccWeight(accelOk, rmsA, rp, rc)
		val wAngPc = sqrt(cAng[rp] * cAng[rc])
		val wE = if (pSlot == SLOT_CHEST || pSlot == SLOT_WAIST || pSlot == SLOT_HIP) 1.6 else 1.4
		if ((quarantined[rp] || quarantined[rc]) && slotIsImu[rp] && slotIsImu[rc]) {
			total -= 0.35 * wE * wAngPc
		} else {
			total += wE * wAccPc * (nr - NR_NULL_EDGE)
		}
		val up = ctx.pairUi[rp][rc]
		val uc = ctx.pairUj[rp][rc]
		if (cSlot != SLOT_L_UA && cSlot != SLOT_R_UA) {
			val wVert = sqrt(wAccPc * wAngPc)
			val vertSep = uc[1] - up[1]
			if (vertSep < -0.02) total += 2.5 * wVert * (-vertSep - 0.02)
			if (up[1] > 0.06) total += 1.5 * wVert * (up[1] - 0.06)
			if (uc[1] < -0.06) total += 1.5 * wVert * (-uc[1] - 0.06)
		}
		if ((pSlot == SLOT_L_TH && cSlot == SLOT_L_SH) || (pSlot == SLOT_R_TH && cSlot == SLOT_R_SH)) {
			val wHinge = if (ctx.blindMode || quarantined[rp] || quarantined[rc]) wAngPc else (wAngPc * wAccPc)
			total += 0.6 * wHinge * (ctx.hingeMat[rp][rc] - NR_NULL_HINGE)
		}
	}
	if (SLOT_L_TH in activeSet && SLOT_R_TH in activeSet && SLOT_L_SH in activeSet && SLOT_R_SH in activeSet) {
		val rlt = assign[SLOT_L_TH]
		val rrt = assign[SLOT_R_TH]
		val rls = assign[SLOT_L_SH]
		val rrs = assign[SLOT_R_SH]
		val wLegSep = sqrt(pairAccWeight(accelOk, rmsA, rlt, rls) * pairAccWeight(accelOk, rmsA, rrt, rrs))
		val sameLeg = nres[rlt][rls] + nres[rrt][rrs]
		val crossLeg = nres[rlt][rrs] + nres[rrt][rls]
		total += 0.8 * wLegSep * (sameLeg - crossLeg)
	}
	val rchCur = if (SLOT_CHEST in activeSet) assign[SLOT_CHEST] else -1
	if (SLOT_L_UA in activeSet && hasCtrl[0]) {
		val rl = assign[SLOT_L_UA]
		total += 1.2 * ctrlObsW[rl][0] * (ctrlNres[rl][0] - NR_NULL_CTRL)
		if (hasCtrl[1]) total -= 0.4 * ctrlObsW[rl][1] * (ctrlNres[rl][1] - NR_NULL_CTRL)
		if (rchCur >= 0 && accelOk[rchCur]) total += getRoleSphereScores(ctx, rchCur, 0)[rl]
	}
	if (SLOT_R_UA in activeSet && hasCtrl[1]) {
		val rr = assign[SLOT_R_UA]
		total += 1.2 * ctrlObsW[rr][1] * (ctrlNres[rr][1] - NR_NULL_CTRL)
		if (hasCtrl[0]) total -= 0.4 * ctrlObsW[rr][0] * (ctrlNres[rr][0] - NR_NULL_CTRL)
		if (rchCur >= 0 && accelOk[rchCur]) total += getRoleSphereScores(ctx, rchCur, 1)[rr]
	}
	return total
}

// Signed bilateral L<->R leg chirality check (with WAIST/CHEST fallback if HIP accel is quarantined)
internal fun UnifiedCalibrationSolver.computeRoleLrSigned(ctx: RoleVerificationContext, assign: IntArray): Double {
	val activeSet = ctx.activeSet
	if (SLOT_HIP !in activeSet || SLOT_CHEST !in activeSet || SLOT_L_TH !in activeSet || SLOT_R_TH !in activeSet) return 0.0
	val accelOk = ctx.accelOk
	val rhp = assign[SLOT_HIP]
	val rch = assign[SLOT_CHEST]
	val rlt = assign[SLOT_L_TH]
	val rrt = assign[SLOT_R_TH]
	if (!accelOk[rlt] || !accelOk[rrt] || !accelOk[rch]) return 0.0
	val phiCh = IkMath.wrapRad(-ctx.hmdPsi[rch])
	val pairPsi = ctx.pairPsi
	val rRef: Int
	val phiRef: Double
	if (accelOk[rhp]) {
		rRef = rhp
		phiRef = if (SLOT_WAIST in activeSet && accelOk[assign[SLOT_WAIST]]) {
			val rwa = assign[SLOT_WAIST]
			IkMath.wrapRad(phiCh + pairPsi[rch][rwa] + pairPsi[rwa][rhp])
		} else {
			IkMath.wrapRad(phiCh + pairPsi[rch][rhp])
		}
	} else if (SLOT_WAIST in activeSet && accelOk[assign[SLOT_WAIST]]) {
		val rwa = assign[SLOT_WAIST]
		rRef = rwa
		phiRef = IkMath.wrapRad(phiCh + pairPsi[rch][rwa])
	} else {
		rRef = rch
		phiRef = phiCh
	}
	val uRefLt = ctx.pairUi[rRef][rlt]
	val uRefRt = ctx.pairUi[rRef][rrt]
	val psiBodyRob = computeRobustBodyHeadingForChest(ctx, rch, phiCh)
	val rightX = cos(psiBodyRob)
	val rightZ = -sin(psiBodyRob)
	val dux = uRefRt[0] - uRefLt[0]
	val duz = uRefRt[2] - uRefLt[2]
	val cp = cos(phiRef)
	val sp = sin(phiRef)
	val duVrX = cp * dux + sp * duz
	val duVrZ = -sp * dux + cp * duz
	val cAng = ctx.cAng
	val cAcc = ctx.cAcc
	val prod = cAng[rRef] * min(cAng[rlt], cAng[rrt]) * cAcc[rRef] * min(cAcc[rlt], cAcc[rrt])
	val wLrExc = sqrt(sqrt(max(0.0, prod)))
	return (duVrX * rightX + duVrZ * rightZ) * wLrExc
}

internal fun UnifiedCalibrationSolver.dfsRoleBnb(st: RoleBnbState, d: Int, accScore: Double) {
	if (st.nodesVisited >= st.maxBnbNodes) return
	st.nodesVisited++
	if ((st.nodesVisited and 4095) == 0) st.pacer?.maybeYield(0L)

	val ctx = st.ctx
	val curAssign = st.curAssign
	if (d == st.kOrd) {
		if (accScore < st.bestScore - 1e-9) {
			st.bestScore = accScore
			st.bestAssign = curAssign.copyOf()
			st.bestAgree = roleAgreeCount(ctx.active, ctx.idMap, curAssign)
			if (st.bestScore < st.bnbCutoff) st.bnbCutoff = st.bestScore
		} else if (abs(accScore - st.bestScore) <= 1e-9) {
			val ag = roleAgreeCount(ctx.active, ctx.idMap, curAssign)
			if (ag > st.bestAgree) {
				st.bestScore = accScore
				st.bestAssign = curAssign.copyOf()
				st.bestAgree = ag
			}
		}
		return
	}

	// Compute exact admissible lower bound for remaining depths j in d until kOrd
	var remLb = 0.0
	val parentDepth = st.parentDepth
	val parentCanon = st.parentCanon
	val minFromParent = st.minFromParent
	val minNodeUnbound = st.minNodeUnbound
	for (j in d until st.kOrd) {
		val pj = parentDepth[j]
		remLb += if (pj in 0 until d) minFromParent[j][curAssign[parentCanon[j]]] else minNodeUnbound[j]
	}
	if (st.hasLegSep && d <= st.dRsh) {
		remLb += if (d <= st.dLsh) {
			2.0 * st.minLegHalfLb
		} else {
			st.legHalfLb[curAssign[SLOT_L_TH] * MAX_BODY_SLOTS + curAssign[SLOT_L_SH]] + st.minLegHalfLb
		}
	}
	if (accScore + remLb > st.bnbCutoff + 1e-9) return

	val cSlot = st.order[d]
	val pSlot = parentCanon[d]
	val rp = if (pSlot >= 0) curAssign[pSlot] else -1
	val sphSide = st.hasSphereSide[d]
	val accelOk = ctx.accelOk
	val sphScores = if (sphSide >= 0) {
		val rch = curAssign[SLOT_CHEST]
		if (rch >= 0 && accelOk[rch]) getRoleSphereScores(ctx, rch, sphSide) else null
	} else {
		null
	}

	val cands = st.candRaw[d]
	val deltas = st.candDelta[d]
	val unaryD = st.unaryCost[d]
	val edgeD = st.edgeCost[d]
	val slotIsImu = ctx.proc.slotIsImu
	val rmsA = ctx.rmsA
	val nres = ctx.nres
	var nCands = 0
	if (!slotIsImu[cSlot]) {
		val r = cSlot
		var delta = unaryD[r]
		if (rp >= 0) delta += edgeD[rp * MAX_BODY_SLOTS + r]
		if (sphScores != null) delta += sphScores[r]
		if (st.hasLegSep && d == st.dRsh) {
			val rlt = curAssign[SLOT_L_TH]
			val rls = curAssign[SLOT_L_SH]
			val rrt = curAssign[SLOT_R_TH]
			val wLeg = sqrt(pairAccWeight(accelOk, rmsA, rlt, rls) * pairAccWeight(accelOk, rmsA, rrt, r))
			delta += 0.8 * wLeg * ((nres[rlt][rls] + nres[rrt][r]) - (nres[rlt][r] + nres[rrt][rls]))
		}
		cands[0] = r
		deltas[0] = delta
		nCands = 1
	} else {
		val minRth = if (st.canBreakLegSym && d == st.dRth) curAssign[SLOT_L_TH] else -1
		val activeImuSlots = st.activeImuSlots
		val usedRaw = st.usedRaw
		for (idx in activeImuSlots.indices) {
			val r = activeImuSlots[idx]
			if (usedRaw[r] || r < minRth) continue
			var delta = unaryD[r]
			if (rp >= 0) delta += edgeD[rp * MAX_BODY_SLOTS + r]
			if (sphScores != null) delta += sphScores[r]
			if (st.hasLegSep && d == st.dRsh) {
				val rlt = curAssign[SLOT_L_TH]
				val rls = curAssign[SLOT_L_SH]
				val rrt = curAssign[SLOT_R_TH]
				val wLeg = sqrt(pairAccWeight(accelOk, rmsA, rlt, rls) * pairAccWeight(accelOk, rmsA, rrt, r))
				delta += 0.8 * wLeg * ((nres[rlt][rls] + nres[rrt][r]) - (nres[rlt][r] + nres[rrt][rls]))
			}
			cands[nCands] = r
			deltas[nCands] = delta
			nCands++
		}
		// Inline insertion sort cheapest-first (nCands <= 11, zero heap alloc)
		for (i in 1 until nCands) {
			val rKey = cands[i]
			val dKey = deltas[i]
			var j = i - 1
			while (j >= 0 && deltas[j] > dKey) {
				cands[j + 1] = cands[j]
				deltas[j + 1] = deltas[j]
				j--
			}
			cands[j + 1] = rKey
			deltas[j + 1] = dKey
		}
	}

	val isImuSlot = slotIsImu[cSlot]
	val usedRaw = st.usedRaw
	for (ci in 0 until nCands) {
		val r = cands[ci]
		curAssign[cSlot] = r
		if (isImuSlot) usedRaw[r] = true
		dfsRoleBnb(st, d + 1, accScore + deltas[ci])
		if (isImuSlot) usedRaw[r] = false
		if (st.nodesVisited >= st.maxBnbNodes) return
	}
}

internal fun UnifiedCalibrationSolver.runRoleTreeBranchAndBound(
	ctx: RoleVerificationContext,
	userScore: Double,
	idLrSigned: Double,
	initBestAssign: IntArray,
	initBestScore: Double,
	initBestAgree: Int,
	pacer: CooperativePacer?,
): RoleBnbState {
	val slotIsImu = ctx.proc.slotIsImu
	val active = ctx.active
	val activeSet = ctx.activeSet
	val idMap = ctx.idMap
	val quarantined = ctx.quarantined
	val accelOk = ctx.accelOk
	val rmsA = ctx.rmsA
	val cAcc = ctx.cAcc
	val cAccHmd = ctx.cAccHmd
	val cAng = ctx.cAng
	val hmdNres = ctx.hmdNres
	val hmdU = ctx.hmdU
	val hasCtrl = ctx.hasCtrl
	val ctrlObsW = ctx.ctrlObsW
	val ctrlNres = ctx.ctrlNres
	val nres = ctx.nres
	val pairUi = ctx.pairUi
	val pairUj = ctx.pairUj
	val hingeMat = ctx.hingeMat
	val blindMode = ctx.blindMode

	// Exact Tree Branch-and-Bound over ALL active IMU permutations (arbitrary cross-region recovery, pinned opticals)
	val canonicalTreeOrder = intArrayOf(
		SLOT_CHEST, SLOT_WAIST, SLOT_HIP,
		SLOT_L_TH, SLOT_L_SH, SLOT_R_TH, SLOT_R_SH,
		SLOT_L_UA, SLOT_R_UA, SLOT_L_FOOT, SLOT_R_FOOT,
	)
	val order = canonicalTreeOrder.filter { it in activeSet }.toIntArray()
	val kOrd = order.size
	val posOf = IntArray(MAX_BODY_SLOTS) { -1 }
	for (d in 0 until kOrd) posOf[order[d]] = d
	val parentDepth = IntArray(kOrd) { -1 }
	val parentCanon = IntArray(kOrd) { -1 }
	for ((pSlot, cSlot) in ctx.treeEdges) {
		val dc = posOf[cSlot]
		val dp = posOf[pSlot]
		if (dc >= 0 && dp in 0 until dc) {
			parentDepth[dc] = dp
			parentCanon[dc] = pSlot
		}
	}

	// Precompute exact unary & tree-edge cost tables matching scoreRoleAssignment bit-for-bit
	val unaryCost = Array(kOrd) { DoubleArray(MAX_BODY_SLOTS) }
	val edgeCost = Array(kOrd) { DoubleArray(MAX_BODY_SLOTS * MAX_BODY_SLOTS) }
	val hasSphereSide = IntArray(kOrd) { -1 }
	for (d in 0 until kOrd) {
		val cSlot = order[d]
		for (r in active) {
			var u = 0.0
			if (cSlot == SLOT_CHEST) {
				val wHc = sqrt(cAcc[r] * cAccHmd)
				u += 1.8 * wHc * (hmdNres[r] - NR_NULL_EDGE)
				val ucY = hmdU[r][1]
				if (ucY < -0.06) u += 0.6 * wHc * cAng[r] * (-ucY - 0.06)
			} else if (cSlot == SLOT_L_UA && hasCtrl[0]) {
				u += 1.2 * ctrlObsW[r][0] * (ctrlNres[r][0] - NR_NULL_CTRL)
				if (hasCtrl[1]) u -= 0.4 * ctrlObsW[r][1] * (ctrlNres[r][1] - NR_NULL_CTRL)
			} else if (cSlot == SLOT_R_UA && hasCtrl[1]) {
				u += 1.2 * ctrlObsW[r][1] * (ctrlNres[r][1] - NR_NULL_CTRL)
				if (hasCtrl[0]) u -= 0.4 * ctrlObsW[r][0] * (ctrlNres[r][0] - NR_NULL_CTRL)
			}
			unaryCost[d][r] = u
		}
		if (cSlot == SLOT_L_UA && hasCtrl[0] && SLOT_CHEST in activeSet) hasSphereSide[d] = 0
		if (cSlot == SLOT_R_UA && hasCtrl[1] && SLOT_CHEST in activeSet) hasSphereSide[d] = 1

		val pSlot = parentCanon[d]
		if (pSlot >= 0) {
			val wE = if (pSlot == SLOT_CHEST || pSlot == SLOT_WAIST || pSlot == SLOT_HIP) 1.6 else 1.4
			val isVert = (cSlot != SLOT_L_UA && cSlot != SLOT_R_UA)
			val isKnee = (pSlot == SLOT_L_TH && cSlot == SLOT_L_SH) || (pSlot == SLOT_R_TH && cSlot == SLOT_R_SH)
			val tbl = edgeCost[d]
			tbl.fill(1e9)
			for (rp in active) {
				for (rc in active) {
					if (rp == rc) continue
					val wAccPc = pairAccWeight(accelOk, rmsA, rp, rc)
					val wAngPc = sqrt(cAng[rp] * cAng[rc])
					var e = if ((quarantined[rp] || quarantined[rc]) && slotIsImu[rp] && slotIsImu[rc]) {
						-0.35 * wE * wAngPc
					} else {
						wE * wAccPc * (nres[rp][rc] - NR_NULL_EDGE)
					}
					if (isVert) {
						val up = pairUi[rp][rc]
						val uc = pairUj[rp][rc]
						val wVert = sqrt(wAccPc * wAngPc)
						val vertSep = uc[1] - up[1]
						if (vertSep < -0.02) e += 2.5 * wVert * (-vertSep - 0.02)
						if (up[1] > 0.06) e += 1.5 * wVert * (up[1] - 0.06)
						if (uc[1] < -0.06) e += 1.5 * wVert * (-uc[1] - 0.06)
					}
					if (isKnee) {
						val wHinge = if (blindMode || quarantined[rp] || quarantined[rc]) wAngPc else (wAngPc * wAccPc)
						e += 0.6 * wHinge * (hingeMat[rp][rc] - NR_NULL_HINGE)
					}
					tbl[rp * MAX_BODY_SLOTS + rc] = e
				}
			}
		}
	}

	// Exact admissible per-depth lower bounds (parent-known and parent-unknown)
	val activeImuSlots = active.filter { slotIsImu[it] }.toIntArray()
	val minFromParent = Array(kOrd) { DoubleArray(MAX_BODY_SLOTS) }
	val minNodeUnbound = DoubleArray(kOrd)
	for (d in 0 until kOrd) {
		val cSlot = order[d]
		val cPinned = !slotIsImu[cSlot]
		val pSlot = parentCanon[d]
		val sphLb = if (hasSphereSide[d] >= 0) -0.8 else 0.0
		var bestAll = Double.POSITIVE_INFINITY
		if (pSlot >= 0) {
			val pPinned = !slotIsImu[pSlot]
			for (rp in active) {
				if (pPinned && rp != pSlot) continue
				if (!pPinned && !slotIsImu[rp]) continue
				var bestForRp = Double.POSITIVE_INFINITY
				for (rc in active) {
					if (rc == rp) continue
					if (cPinned && rc != cSlot) continue
					if (!cPinned && !slotIsImu[rc]) continue
					val v = unaryCost[d][rc] + edgeCost[d][rp * MAX_BODY_SLOTS + rc] + sphLb
					if (v < bestForRp) bestForRp = v
				}
				minFromParent[d][rp] = if (bestForRp.isFinite()) bestForRp else 0.0
				if (bestForRp < bestAll) bestAll = bestForRp
			}
		} else {
			for (rc in active) {
				if (cPinned && rc != cSlot) continue
				if (!cPinned && !slotIsImu[rc]) continue
				val v = unaryCost[d][rc] + sphLb
				if (v < bestAll) bestAll = v
			}
		}
		minNodeUnbound[d] = if (bestAll.isFinite()) bestAll else 0.0
	}

	// Exact admissible 4-way leg separation lower bound: 0.8*sqrt(w1*w2)*(x1+x2) >= legHalfLb[rlt][rls] + legHalfLb[rrt][rrs]
	val hasLegSep = (SLOT_L_TH in activeSet && SLOT_R_TH in activeSet && SLOT_L_SH in activeSet && SLOT_R_SH in activeSet)
	val dLsh = posOf[SLOT_L_SH]
	val dRth = posOf[SLOT_R_TH]
	val dRsh = posOf[SLOT_R_SH]
	val legHalfLb = DoubleArray(MAX_BODY_SLOTS * MAX_BODY_SLOTS)
	var minLegHalfLb = 0.0
	if (hasLegSep) {
		val maxNresFrom = DoubleArray(MAX_BODY_SLOTS)
		for (a in active) {
			var mx = Double.NEGATIVE_INFINITY
			for (b in active) {
				if (b != a && nres[a][b] > mx) mx = nres[a][b]
			}
			maxNresFrom[a] = if (mx.isFinite()) mx else NR_NULL_EDGE
		}
		for (a in active) {
			for (b in active) {
				if (a == b) continue
				val d = min(0.0, nres[a][b] - maxNresFrom[a])
				val lb = 0.8 * sqrt(pairAccWeight(accelOk, rmsA, a, b)) * d
				legHalfLb[a * MAX_BODY_SLOTS + b] = lb
				if (lb < minLegHalfLb) minLegHalfLb = lb
			}
		}
	}

	// Canonical leg mirror symmetry breaking (both orientations tested explicitly after B&B)
	val hasBothImuFeet = (SLOT_L_FOOT in activeSet && SLOT_R_FOOT in activeSet && slotIsImu[SLOT_L_FOOT] && slotIsImu[SLOT_R_FOOT])
	val hasNoFeet = (SLOT_L_FOOT !in activeSet && SLOT_R_FOOT !in activeSet)
	val canBreakLegSym = hasLegSep &&
		slotIsImu[SLOT_L_TH] &&
		slotIsImu[SLOT_R_TH] &&
		slotIsImu[SLOT_L_SH] &&
		slotIsImu[SLOT_R_SH] &&
		(hasNoFeet || hasBothImuFeet)

	// Preallocated zero-heap DFS scratch buffers
	val curAssign = idMap.copyOf()
	val usedRaw = BooleanArray(MAX_BODY_SLOTS)
	for (c in active) {
		if (!slotIsImu[c]) usedRaw[c] = true
	}
	val candRaw = Array(kOrd) { IntArray(MAX_BODY_SLOTS) }
	val candDelta = Array(kOrd) { DoubleArray(MAX_BODY_SLOTS) }
	val bnbCutoff = if (!blindMode && idLrSigned >= -0.12) min(initBestScore, userScore - 0.64) else initBestScore

	val state = RoleBnbState(
		ctx = ctx,
		pacer = pacer,
		order = order,
		kOrd = kOrd,
		parentDepth = parentDepth,
		parentCanon = parentCanon,
		unaryCost = unaryCost,
		edgeCost = edgeCost,
		hasSphereSide = hasSphereSide,
		activeImuSlots = activeImuSlots,
		minFromParent = minFromParent,
		minNodeUnbound = minNodeUnbound,
		hasLegSep = hasLegSep,
		dLsh = dLsh,
		dRth = dRth,
		dRsh = dRsh,
		legHalfLb = legHalfLb,
		minLegHalfLb = minLegHalfLb,
		canBreakLegSym = canBreakLegSym,
		curAssign = curAssign,
		usedRaw = usedRaw,
		candRaw = candRaw,
		candDelta = candDelta,
		bestAssign = initBestAssign,
		bestScore = initBestScore,
		bestAgree = initBestAgree,
		bnbCutoff = bnbCutoff,
		nodesVisited = 0,
		maxBnbNodes = 150_000,
	)
	dfsRoleBnb(state, 0, 0.0)
	return state
}

internal fun UnifiedCalibrationSolver.resolveRoleSymmetryAndBuildResult(
	ctx: RoleVerificationContext,
	userScore: Double,
	idLrSigned: Double,
	initBestAssign: IntArray,
	initBestScore: Double,
): RoleCheckResult {
	val slotIsImu = ctx.proc.slotIsImu
	val active = ctx.active
	val activeSet = ctx.activeSet
	val idMap = ctx.idMap
	val blindMode = ctx.blindMode

	var bestAssign = initBestAssign
	var bestScore = initBestScore
	var lrSignedM = computeRoleLrSigned(ctx, bestAssign)

	val hasLegSep = (SLOT_L_TH in activeSet && SLOT_R_TH in activeSet && SLOT_L_SH in activeSet && SLOT_R_SH in activeSet)
	val hasBothImuFeet = (SLOT_L_FOOT in activeSet && SLOT_R_FOOT in activeSet && slotIsImu[SLOT_L_FOOT] && slotIsImu[SLOT_R_FOOT])
	val hasNoFeet = (SLOT_L_FOOT !in activeSet && SLOT_R_FOOT !in activeSet)

	// Resolve full-leg L<->R mirror symmetry (including L_FT<->R_FT if both feet are IMUs)
	if (hasLegSep &&
		slotIsImu[SLOT_L_TH] &&
		slotIsImu[SLOT_R_TH] &&
		slotIsImu[SLOT_L_SH] &&
		slotIsImu[SLOT_R_SH] &&
		(hasNoFeet || hasBothImuFeet)
	) {
		val bLt = bestAssign[SLOT_L_TH]
		val bRt = bestAssign[SLOT_R_TH]
		val bLs = bestAssign[SLOT_L_SH]
		val bRs = bestAssign[SLOT_R_SH]
		val mirror = bestAssign.copyOf()
		mirror[SLOT_L_TH] = bRt
		mirror[SLOT_R_TH] = bLt
		mirror[SLOT_L_SH] = bRs
		mirror[SLOT_R_SH] = bLs
		if (hasBothImuFeet) {
			mirror[SLOT_L_FOOT] = bestAssign[SLOT_R_FOOT]
			mirror[SLOT_R_FOOT] = bestAssign[SLOT_L_FOOT]
		}
		val scMirr = scoreRoleAssignment(ctx, mirror)
		val lrMirr = -lrSignedM
		var agreeBest = (if (bLt == idMap[SLOT_L_TH]) 1 else 0) +
			(if (bRt == idMap[SLOT_R_TH]) 1 else 0) +
			(if (bLs == idMap[SLOT_L_SH]) 1 else 0) +
			(if (bRs == idMap[SLOT_R_SH]) 1 else 0)
		var agreeMirr = (if (bRt == idMap[SLOT_L_TH]) 1 else 0) +
			(if (bLt == idMap[SLOT_R_TH]) 1 else 0) +
			(if (bRs == idMap[SLOT_L_SH]) 1 else 0) +
			(if (bLs == idMap[SLOT_R_SH]) 1 else 0)
		if (hasBothImuFeet) {
			if (bestAssign[SLOT_L_FOOT] == idMap[SLOT_L_FOOT]) agreeBest++
			if (bestAssign[SLOT_R_FOOT] == idMap[SLOT_R_FOOT]) agreeBest++
			if (mirror[SLOT_L_FOOT] == idMap[SLOT_L_FOOT]) agreeMirr++
			if (mirror[SLOT_R_FOOT] == idMap[SLOT_R_FOOT]) agreeMirr++
		}
		if (abs(scMirr - bestScore) < 0.10) {
			if (lrMirr > 0.06 && lrSignedM < -0.06) {
				bestAssign = mirror
				bestScore = scMirr
				lrSignedM = lrMirr
			} else if (!blindMode && abs(lrSignedM) <= 0.06 && agreeMirr > agreeBest) {
				bestAssign = mirror
				bestScore = scMirr
				lrSignedM = lrMirr
			}
		}
	}

	// Tie-break symmetric L_UA<->R_UA and L_FT<->R_FT in assigned mode when unobservable
	if (!blindMode && SLOT_L_UA in activeSet && SLOT_R_UA in activeSet && slotIsImu[SLOT_L_UA] && slotIsImu[SLOT_R_UA]) {
		val armMirr = bestAssign.copyOf()
		armMirr[SLOT_L_UA] = bestAssign[SLOT_R_UA]
		armMirr[SLOT_R_UA] = bestAssign[SLOT_L_UA]
		val scArmMirr = scoreRoleAssignment(ctx, armMirr)
		val agCur = (if (bestAssign[SLOT_L_UA] == idMap[SLOT_L_UA]) 1 else 0) + (if (bestAssign[SLOT_R_UA] == idMap[SLOT_R_UA]) 1 else 0)
		val agMir = (if (armMirr[SLOT_L_UA] == idMap[SLOT_L_UA]) 1 else 0) + (if (armMirr[SLOT_R_UA] == idMap[SLOT_R_UA]) 1 else 0)
		if (abs(scArmMirr - bestScore) < 0.10 && agMir > agCur) {
			bestAssign = armMirr
			bestScore = scArmMirr
		}
	}
	if (!blindMode && hasBothImuFeet) {
		val ftMirr = bestAssign.copyOf()
		ftMirr[SLOT_L_FOOT] = bestAssign[SLOT_R_FOOT]
		ftMirr[SLOT_R_FOOT] = bestAssign[SLOT_L_FOOT]
		val scFtMirr = scoreRoleAssignment(ctx, ftMirr)
		val agCur = (if (bestAssign[SLOT_L_FOOT] == idMap[SLOT_L_FOOT]) 1 else 0) + (if (bestAssign[SLOT_R_FOOT] == idMap[SLOT_R_FOOT]) 1 else 0)
		val agMir = (if (ftMirr[SLOT_L_FOOT] == idMap[SLOT_L_FOOT]) 1 else 0) + (if (ftMirr[SLOT_R_FOOT] == idMap[SLOT_R_FOOT]) 1 else 0)
		if (abs(scFtMirr - bestScore) < 0.10 && agMir > agCur) {
			bestAssign = ftMirr
			bestScore = scFtMirr
		}
	}

	// Per-cycle ablation pruning in assigned mode: drop any disjoint noisy static-limb cycle (< 0.40 gain)
	if (!blindMode) {
		val cycVis = BooleanArray(MAX_BODY_SLOTS)
		val cycles = ArrayList<IntArray>()
		for (c in active) {
			if (cycVis[c] || bestAssign[c] == c) continue
			val cyc = ArrayList<Int>()
			var cur = c
			while (!cycVis[cur]) {
				cycVis[cur] = true
				cyc.add(cur)
				cur = bestAssign[cur]
			}
			if (cyc.size >= 2) cycles.add(cyc.toIntArray())
		}
		if (cycles.size >= 2) {
			for (cyc in cycles) {
				val rev = bestAssign.copyOf()
				for (s in cyc) rev[s] = idMap[s]
				val scRev = scoreRoleAssignment(ctx, rev)
				val lrRev = computeRoleLrSigned(ctx, rev)
				val breaksLr = (lrSignedM > 0.12 && lrRev < -0.06)
				if (!breaksLr && scRev - bestScore < 0.40) {
					bestAssign = rev
					bestScore = scRev
					lrSignedM = lrRev
				}
			}
		}
	}

	val margin = userScore - bestScore
	val diffFromId = active.any { bestAssign[it] != idMap[it] }
	val accept = if (blindMode) {
		diffFromId
	} else {
		diffFromId && (margin > 0.65 || (margin >= -0.05 && lrSignedM > 0.12 && idLrSigned < -0.12))
	}
	val finalMap = if (accept) bestAssign else idMap

	// Build human-readable SwapCandidate pairs via clean cycle decomposition (handles 2-cycles & k-cycles)
	val swapList = ArrayList<SwapCandidate>()
	if (accept) {
		val visited = BooleanArray(MAX_BODY_SLOTS)
		for (c in active) {
			if (visited[c] || finalMap[c] == c) continue
			val cyc = ArrayList<Int>()
			var cur = c
			while (!visited[cur]) {
				visited[cur] = true
				cyc.add(cur)
				cur = finalMap[cur]
			}
			for (ci in 0 until cyc.size - 1) {
				val a = cyc[ci]
				val b = cyc[ci + 1]
				val lbl = "${SLOT_NAMES[a]}<->${SLOT_NAMES[b]}"
				swapList.add(
					SwapCandidate(
						roleA = a,
						roleB = b,
						label = lbl,
						gapScore = margin,
						reason = if (abs(lrSignedM) > 0.12) "UnifiedSysID Bayes+LR" else "UnifiedSysID Bayes-Factor",
					),
				)
			}
		}
	}

	return RoleCheckResult(
		swapped = accept,
		permToCanonical = finalMap,
		scoreUser = userScore,
		scoreBest = bestScore,
		margin = margin,
		lrSignedM = lrSignedM,
		swapCandidates = swapList,
	)
}

internal fun UnifiedCalibrationSolver.applyRolePermutationInPlace(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	pol: PolarityReport,
	perm: IntArray,
) {
	val origQ = proc.qFilt.copyOf()
	val origA = proc.aFilt.copyOf()
	val origW = proc.wFilt.copyOf()
	val origAl = proc.alphaFilt.copyOf()
	val origOk = proc.imuOk.copyOf()
	val origPos = proc.trackerPosOpt.copyOf()
	val origIsImu = proc.slotIsImu.copyOf()
	val origHasAcc = proc.slotHasAccel.copyOf()
	val origRawIdx = proc.rawIdxForSlot.copyOf()
	val origArmsModes = proc.armsResetModes.copyOf()
	val origPriorO24 = proc.priorPolarityO24Idx.copyOf()
	val origPriorQuar = proc.priorPolarityQuarantined.copyOf()
	val origR0 = stand.rRaw0.copyOf()
	val origQuar = pol.quarantinedForSolver.copyOf()
	val origO24 = pol.o24Idx.copyOf()
	val origEval = pol.evaluatedForSlot.copyOf()
	val rawToCanon = IntArray(MAX_BODY_SLOTS) { it }

	for (c in proc.activeSlots) {
		val r = perm[c]
		rawToCanon[r] = c
		proc.qFilt[c] = origQ[r]
		proc.aFilt[c] = origA[r]
		proc.wFilt[c] = origW[r]
		proc.alphaFilt[c] = origAl[r]
		proc.imuOk[c] = origOk[r]
		proc.trackerPosOpt[c] = origPos[r]
		proc.slotIsImu[c] = origIsImu[r]
		proc.slotHasAccel[c] = origHasAcc[r]
		proc.rawIdxForSlot[c] = origRawIdx[r]
		proc.armsResetModes[c] = origArmsModes[r]
		proc.priorPolarityO24Idx[c] = origPriorO24[r]
		proc.priorPolarityQuarantined[c] = origPriorQuar[r]
		stand.rRaw0[c] = origR0[r]
		pol.quarantinedForSolver[c] = origQuar[r]
		pol.o24Idx[c] = origO24[r]
		pol.evaluatedForSlot[c] = origEval[r]
	}
	if (pol.faults.isNotEmpty()) {
		pol.faults = pol.faults.map { f ->
			val newSlot = if (f.slot in 0 until MAX_BODY_SLOTS) rawToCanon[f.slot] else f.slot
			f.copy(slot = newSlot)
		}
	}
}

// -----------------------------------------------------------------------
// Stage 2: Per-Chain Pose-Space FPS ("White Balls on Water") + Foot Mobility
// -----------------------------------------------------------------------

internal class FpsResult(
	val idx: IntArray,
	val w: DoubleArray,
	val nEff: Double,
)

internal fun UnifiedCalibrationSolver.fpsWhiteBalls(
	z: DoubleArray, // n * d
	n: Int,
	d: Int,
	validW: DoubleArray,
	h: Double,
	maxBalls: Int,
	uniformSampling: Boolean,
): FpsResult {
	var goodCnt = 0
	for (i in 0 until n) if (validW[i] > 0.04) goodCnt++
	val good = if (goodCnt > 0) {
		val g = IntArray(goodCnt)
		var p = 0
		for (i in 0 until n) if (validW[i] > 0.04) g[p++] = i
		g
	} else {
		IntArray(n) { it }
	}
	val m = good.size
	if (m == 0) return FpsResult(IntArray(0), DoubleArray(0), 0.0)

	if (!uniformSampling) {
		val idx = if (m <= maxBalls) {
			good
		} else {
			IntArray(maxBalls) { j ->
				good[((j.toLong() * (m - 1).toLong()) / (maxBalls - 1).toLong()).toInt()]
			}
		}
		val w = DoubleArray(idx.size) { validW[idx[it]] }
		val wSum = w.sum()
		if (wSum > 1e-9) {
			val scale = min(idx.size.toDouble(), 80.0) / wSum
			for (i in w.indices) w[i] *= scale
		}
		return FpsResult(idx, w, w.sum())
	}

	if (m <= 1) {
		val w = doubleArrayOf(validW[good[0]])
		return FpsResult(good, w, w[0])
	}

	// Component-wise median in pose space to pick calm representative start ball
	val med = DoubleArray(d)
	val colBuf = DoubleArray(m)
	for (c in 0 until d) {
		for (i in 0 until m) colBuf[i] = z[good[i] * d + c]
		med[c] = IkMath.medianInPlace(colBuf, m)
	}
	var start = 0
	var bestStartScore = Double.POSITIVE_INFINITY
	for (i in 0 until m) {
		val zOff = good[i] * d
		var d0 = 0.0
		for (c in 0 until d) {
			val diff = z[zOff + c] - med[c]
			d0 += diff * diff
		}
		val sc = d0 / (validW[good[i]] + 1e-3)
		if (sc < bestStartScore) {
			bestStartScore = sc
			start = i
		}
	}

	val chosen = IntArray(min(maxBalls, m))
	var nChosen = 1
	chosen[0] = start
	val minD2 = DoubleArray(m)
	val sOff = good[start] * d
	for (i in 0 until m) {
		val iOff = good[i] * d
		var d2 = 0.0
		for (c in 0 until d) {
			val diff = z[iOff + c] - z[sOff + c]
			d2 += diff * diff
		}
		minD2[i] = d2
	}
	val r2 = h * h
	while (nChosen < maxBalls) {
		var nxt = -1
		var bestVal = -1.0
		for (i in 0 until m) {
			if (validW[good[i]] <= 0.18) continue
			val v = minD2[i]
			if (v > bestVal) {
				bestVal = v
				nxt = i
			}
		}
		if (nxt < 0 || minD2[nxt] < r2) break
		chosen[nChosen++] = nxt
		val nOff = good[nxt] * d
		for (i in 0 until m) {
			val iOff = good[i] * d
			var d2 = 0.0
			for (c in 0 until d) {
				val diff = z[iOff + c] - z[nOff + c]
				d2 += diff * diff
			}
			if (d2 < minD2[i]) minD2[i] = d2
		}
	}
	// Clean low-dimensional pose manifolds (e.g. disciplined planar squats/bends) span large pose arcs with
	// modest volumetric ball count at nominal h; refine down to 0.18*h (above static jitter) ONLY when genuine
	// multi-pose motion filled 8..35 balls, matching real-capture ~130-ball density without inflating
	// tiny 1D/static captures (< 8) or over-packing rich noisy real captures (> 35).
	val targetRefinedBalls = min(maxBalls, 130)
	if (nChosen in 8..35 && nChosen < targetRefinedBalls) {
		val r2Fine = (0.18 * h) * (0.18 * h)
		while (nChosen < targetRefinedBalls) {
			var nxt = -1
			var bestVal = -1.0
			for (i in 0 until m) {
				if (validW[good[i]] <= 0.18) continue
				val v = minD2[i]
				if (v > bestVal) {
					bestVal = v
					nxt = i
				}
			}
			if (nxt < 0 || minD2[nxt] < r2Fine) break
			chosen[nChosen++] = nxt
			val nOff = good[nxt] * d
			for (i in 0 until m) {
				val iOff = good[i] * d
				var d2 = 0.0
				for (c in 0 until d) {
					val diff = z[iOff + c] - z[nOff + c]
					d2 += diff * diff
				}
				if (d2 < minD2[i]) minD2[i] = d2
			}
		}
	}

	val idx = IntArray(nChosen) { good[chosen[it]] }
	idx.sort()

	// Voronoi cell support mass for smooth spike damping
	val kBalls = idx.size
	val ballSumW = DoubleArray(kBalls)
	for (i in 0 until m) {
		val gIdx = good[i]
		val iOff = gIdx * d
		var bestB = 0
		var bestD2 = Double.POSITIVE_INFINITY
		for (b in 0 until kBalls) {
			val bOff = idx[b] * d
			var d2 = 0.0
			for (c in 0 until d) {
				val diff = z[iOff + c] - z[bOff + c]
				d2 += diff * diff
			}
			if (d2 < bestD2) {
				bestD2 = d2
				bestB = b
			}
		}
		ballSumW[bestB] += validW[gIdx]
	}
	val wBall = DoubleArray(kBalls) { b ->
		val damp = ballSumW[b] / (ballSumW[b] + 1.5)
		(damp * validW[idx[b]]).coerceIn(0.05, 1.0)
	}
	return FpsResult(idx, wBall, wBall.sum())
}

internal class ArmCoresetData(
	val side: Int,
	val sign: Double,
	val slot: Int,
	val m: Int,
	val tSec: DoubleArray,
	val w: DoubleArray,
	val pHmd: DoubleArray, // m * 3
	val rHmd: DoubleArray, // m * 9
	val pHand: DoubleArray, // m * 3
	val rtCh: DoubleArray, // m * 9
	val rtUa: DoubleArray, // m * 9
	val rHand: DoubleArray? = null, // m * 9 optional filtered controller/hand rotation
	val needReset: BooleanArray? = null, // m optional controller needReset
	val handRotUsable: Boolean = false,
	var usesWristPos: Boolean = false,
	val armIdx: IntArray? = null, // m frame indices into proc
	val hasRtHip: Boolean = false,
	val rtHip: DoubleArray? = null, // m * 9
	val hasRtWa: Boolean = false,
	val rtWa: DoubleArray? = null, // m * 9
	var damperGain: DoubleArray? = null, // m (updated by computeKneeFlexionDamperGain)
)

internal class ChainCoresets(
	// Head R1
	val mHead: Int,
	val headW: DoubleArray,
	val headEp: IntArray,
	val pHmdHead: DoubleArray,
	val rHmdHead: DoubleArray,
	val headTurnFrames: Int,
	// Lower R2/R3/R6
	val mLower: Int,
	val lowerIdx: IntArray,
	val lowerT: DoubleArray,
	val lowerW: DoubleArray,
	val lowerSpL: DoubleArray,
	val lowerSpR: DoubleArray,
	val footQL: DoubleArray, // max(0, mLower - 1)
	val footQR: DoubleArray,
	val pHmdLower: DoubleArray,
	val rHmdLower: DoubleArray,
	val vHmdLowerXZ: DoubleArray,
	val vHmdLowerY: DoubleArray,
	val rtLower: Array<DoubleArray?>, // MAX_BODY_SLOTS x (mLower * 9)
	val wLower: Array<DoubleArray?>, // MAX_BODY_SLOTS x (mLower * 3)
	val optPosLower: Array<DoubleArray?>, // optional 6-DoF optical world pos on lower balls
	val squatBendFrames: Int,
	// Arms R4
	val arms: List<ArmCoresetData>,
	val totalArmFrames: Int,
	// zpSVF4 R5
	val mSvf: Int,
	val svfT: DoubleArray,
	val svfW: DoubleArray,
	val aHmdSvf: DoubleArray,
	val kHmdSvf: DoubleArray,
	val aSvf: Array<DoubleArray?>, // MAX_BODY_SLOTS x (mSvf * 3)
	val ktSvf: Array<DoubleArray?>, // MAX_BODY_SLOTS x (mSvf * 9)
	val svfIsWalk: BooleanArray, // mSvf upright forward-walk mask
	// Diagnostics computed before releasing full stream
	val peakTiltDeg: DoubleArray,
	val planarity: DoubleArray,
	val tiltSignCancelled: BooleanArray,
	val walkFwdSamples: Int,
	val robustPsiBody0ForChest: Double?, // computed across all upright frames once phi_CH known
	val headT: DoubleArray = DoubleArray(0),
	val hasRtHead: BooleanArray = BooleanArray(UnifiedCalibrationSolver.MAX_BODY_SLOTS),
	val rtHead: Array<DoubleArray?> = arrayOfNulls(UnifiedCalibrationSolver.MAX_BODY_SLOTS),
)

internal fun UnifiedCalibrationSolver.computeSlotRt11(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	slot: Int,
	frame: Int,
	rTmp: DoubleArray,
): Double {
	val qf = proc.qFilt[slot]!!
	val r0 = stand.rRaw0[slot]
	val qo = frame * 4
	IkMath.quatToMat3(qf[qo].toDouble(), qf[qo + 1].toDouble(), qf[qo + 2].toDouble(), qf[qo + 3].toDouble(), rTmp, 0)
	return (rTmp[3] * r0[3] + rTmp[4] * r0[4] + rTmp[5] * r0[5]).coerceIn(-1.0, 1.0)
}

internal fun UnifiedCalibrationSolver.computePlantedAndRockerRates(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	activeSet: Set<Int>,
	sPlantL: DoubleArray,
	sPlantR: DoubleArray,
	mFootRateL: DoubleArray,
	mFootRateR: DoubleArray,
	rockRateL: DoubleArray,
	rockRateR: DoubleArray,
	legImuOkL: BooleanArray,
	legImuOkR: BooleanArray,
) {
	val n = proc.n
	val smWin = max(3, (0.18 * proc.fs).roundToInt())
	val aBuf = DoubleArray(n)
	val wBuf = DoubleArray(n)
	val wyBuf = DoubleArray(n)
	val aSm = DoubleArray(n)
	val wSm = DoubleArray(n)
	val wySm = DoubleArray(n)
	val rTmp = DoubleArray(9)
	val chOk = if (SLOT_CHEST in activeSet) proc.imuOk[SLOT_CHEST] else null
	val hpOk = if (SLOT_HIP in activeSet) proc.imuOk[SLOT_HIP] else null
	val shSlots = intArrayOf(SLOT_L_SH, SLOT_R_SH)
	val thSlots = intArrayOf(SLOT_L_TH, SLOT_R_TH)
	for (sIdx in 0 until 2) {
		val shK = shSlots[sIdx]
		val thK = thSlots[sIdx]
		if (shK !in activeSet) continue
		val aSh = proc.aFilt[shK]
		val wSh = proc.wFilt[shK]!!
		val shOk = proc.imuOk[shK]
		val thOk = if (thK in activeSet) proc.imuOk[thK] else null
		for (i in 0 until n) {
			if (shOk != null && !shOk[i]) {
				aBuf[i] = 0.0
				wBuf[i] = 0.0
				wyBuf[i] = 0.0
				continue
			}
			val o = i * 3
			aBuf[i] = if (aSh != null) {
				sqrt(aSh[o] * aSh[o] + aSh[o + 1] * aSh[o + 1] + aSh[o + 2] * aSh[o + 2]).toDouble()
			} else {
				0.0
			}
			val wx = wSh[o].toDouble()
			val wy = wSh[o + 1].toDouble()
			val wz = wSh[o + 2].toDouble()
			wBuf[i] = sqrt(wx * wx + wy * wy + wz * wz)
			wyBuf[i] = abs(wy)
		}
		rollingMeanSame(aBuf, smWin, aSm)
		rollingMeanSame(wBuf, smWin, wSm)
		rollingMeanSame(wyBuf, smWin, wySm)
		val spDst = if (sIdx == 0) sPlantL else sPlantR
		val mrDst = if (sIdx == 0) mFootRateL else mFootRateR
		val rockDst = if (sIdx == 0) rockRateL else rockRateR
		val legOkDst = if (sIdx == 0) legImuOkL else legImuOkR
		for (i in 0 until n) {
			val legImuOk = (shOk == null || shOk[i]) &&
				(thOk == null || thOk[i]) &&
				(chOk == null || chOk[i]) &&
				(hpOk == null || hpOk[i])
			legOkDst[i] = legImuOk
			val rShY = computeSlotRt11(proc, stand, shK, i, rTmp)
			val rThY = if (thK in activeSet) computeSlotRt11(proc, stand, thK, i, rTmp) else 1.0
			val wUp = sigmoid((rShY - 0.52) / 0.08)
			val wThNotInv = sigmoid((rThY + 0.15) / 0.15)
			val exWPl = max(0.0, wSm[i] - 0.85)
			spDst[i] = if (proc.hmdOk[i] && legImuOk) {
				exp(-0.5 * (aSm[i] / 1.15) * (aSm[i] / 1.15)) *
					exp(-0.5 * (exWPl / 1.45) * (exWPl / 1.45)) *
					wUp *
					wThNotInv
			} else {
				0.0
			}
			val exA = softplus(aSm[i] - 0.80, 7.0)
			val exW = softplus(wSm[i] - 0.95, 6.0)
			val exWy = softplus(wySm[i] - 0.55, 7.0)
			val exUp = softplus(0.68 - rShY, 12.0)
			mrDst[i] = (exA / 0.80) *
				(exA / 0.80) +
				(exW / 1.05) *
				(exW / 1.05) +
				(exWy / 0.70) *
				(exWy / 0.70) +
				(exUp / 0.20) *
				(exUp / 0.20)
			val vx = if (proc.hmdOk[i]) {
				hypot(proc.hmdVel[i * 3 + 0].toDouble(), proc.hmdVel[i * 3 + 2].toDouble())
			} else {
				0.0
			}
			val vWalk = (vx * vx) / (vx * vx + 0.20 * 0.20)
			val rRockSq = (0.050 * 0.050) * vWalk
			val rPivSq = 0.040 * 0.040
			rockDst[i] = if (shOk == null || shOk[i]) (rRockSq * wBuf[i] + rPivSq * wyBuf[i]) else 0.0
		}
	}
	// Monotonic heel-toe rocker / pivot foot progression requires single-support unweighting of the opposite leg;
	// during double-support flat-foot squats (both sPlantL and sPlantR > 0.9), dorsiflexion is reversible with zero net drift.
	if (SLOT_L_SH in activeSet && SLOT_R_SH in activeSet) {
		for (i in 0 until n) {
			rockRateL[i] *= sigmoid((0.55 - sPlantR[i]) / 0.06)
			rockRateR[i] *= sigmoid((0.55 - sPlantL[i]) / 0.06)
		}
	}
}

internal fun UnifiedCalibrationSolver.buildLowerValidImuMask(
	proc: PreprocessedStream,
	activeSet: Set<Int>,
): BooleanArray {
	val n = proc.n
	val coreOk = BooleanArray(n)
	coreOk.fill(true)
	val coreSlots = intArrayOf(SLOT_CHEST, SLOT_WAIST, SLOT_HIP, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH)
	for (s in coreSlots) {
		if (s !in activeSet) continue
		val okArr = proc.imuOk[s] ?: continue
		for (i in 0 until n) {
			if (!okArr[i]) coreOk[i] = false
		}
	}
	val footSlots = intArrayOf(SLOT_L_FOOT, SLOT_R_FOOT)
	var hasFootMask = false
	for (s in footSlots) {
		if (s in activeSet && proc.imuOk[s] != null) hasFootMask = true
	}
	if (!hasFootMask) return coreOk
	val allOk = coreOk.copyOf()
	for (s in footSlots) {
		if (s !in activeSet) continue
		val okArr = proc.imuOk[s] ?: continue
		for (i in 0 until n) {
			if (!okArr[i]) allOk[i] = false
		}
	}
	var allCnt = 0
	for (i in 0 until n) {
		if (allOk[i]) allCnt++
	}
	return if (allCnt >= 10) allOk else coreOk
}

internal class HeadCoresetBundle(
	val mHead: Int,
	val headW: DoubleArray,
	val headEp: IntArray,
	val pHmdHead: DoubleArray,
	val rHmdHead: DoubleArray,
	val headTurnFrames: Int,
	val headT: DoubleArray,
	val hasRtHead: BooleanArray,
	val rtHead: Array<DoubleArray?>,
)

internal class LowerDiagnosticsBundle(
	val thTiltAvg: DoubleArray,
	val peakTiltDeg: DoubleArray,
	val planarity: DoubleArray,
	val tiltSignCancelled: BooleanArray,
	val walkFwdSamples: Int,
	val squatBendFrames: Int,
)

internal class LowerCoresetBundle(
	val mLower: Int,
	val lowerIdx: IntArray,
	val lowerT: DoubleArray,
	val lowerW: DoubleArray,
	val lowerSpL: DoubleArray,
	val lowerSpR: DoubleArray,
	val footQL: DoubleArray,
	val footQR: DoubleArray,
	val pHmdLower: DoubleArray,
	val rHmdLower: DoubleArray,
	val vHmdLowerXZ: DoubleArray,
	val vHmdLowerY: DoubleArray,
	val rtLower: Array<DoubleArray?>,
	val wLower: Array<DoubleArray?>,
	val optPosLower: Array<DoubleArray?>,
	val diag: LowerDiagnosticsBundle,
)

internal class ArmCoresetBundle(
	val arms: ArrayList<ArmCoresetData>,
	val totalArmFrames: Int,
)

internal class SvfCoresetBundle(
	val mSvf: Int,
	val svfT: DoubleArray,
	val svfW: DoubleArray,
	val aHmdSvf: DoubleArray,
	val kHmdSvf: DoubleArray,
	val aSvf: Array<DoubleArray?>,
	val ktSvf: Array<DoubleArray?>,
	val svfIsWalk: BooleanArray,
)

internal fun UnifiedCalibrationSolver.buildHeadNeckCoreset(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	activeSet: Set<Int>,
	uniformSampling: Boolean,
	rTmp: DoubleArray,
	rtTmp: DoubleArray,
): HeadCoresetBundle {
	val n = proc.n
	// 1. Body stillness score for Head-Neck R1 (ZERO HMD speed gate!)
	val sBodyStill = DoubleArray(n)
	val wChArr = proc.wFilt[SLOT_CHEST]
	val wHpArr = proc.wFilt[SLOT_HIP]
	val aChArr = proc.aFilt[SLOT_CHEST]
	val chOkH = proc.imuOk[SLOT_CHEST]
	val hpOkH = proc.imuOk[SLOT_HIP]
	for (i in 0 until n) {
		if (!proc.hmdOk[i] || (chOkH != null && !chOkH[i]) || (hpOkH != null && !hpOkH[i])) continue
		val o = i * 3
		val wCh = if (wChArr != null) sqrt(wChArr[o] * wChArr[o] + wChArr[o + 1] * wChArr[o + 1] + wChArr[o + 2] * wChArr[o + 2]).toDouble() else 0.0
		val wHp = if (wHpArr != null) sqrt(wHpArr[o] * wHpArr[o] + wHpArr[o + 1] * wHpArr[o + 1] + wHpArr[o + 2] * wHpArr[o + 2]).toDouble() else 0.0
		val aCh = if (aChArr != null) sqrt(aChArr[o] * aChArr[o] + aChArr[o + 1] * aChArr[o + 1] + aChArr[o + 2] * aChArr[o + 2]).toDouble() else 0.0
		sBodyStill[i] = exp(-0.5 * (wCh / 0.30) * (wCh / 0.30)) *
			exp(-0.5 * (wHp / 0.30) * (wHp / 0.30)) *
			exp(-0.5 * (aCh / 0.60) * (aCh / 0.60))
	}
	val headEpAll = IntArray(n)
	var epId = 0
	var inGap = false
	var gapLen = 0
	val minHeadGap = max(1, (0.35 * proc.fs).roundToInt())
	for (i in 0 until n) {
		if (sBodyStill[i] < 0.25) {
			gapLen++
			if (gapLen >= minHeadGap) inGap = true
		} else {
			if (inGap) {
				epId++
				inGap = false
			}
			gapLen = 0
		}
		headEpAll[i] = epId
	}

	// Head pose feature log(R_hmd * R_hmd0^T)
	val zHead = DoubleArray(n * 3)
	var headTurnFrames = 0
	for (i in 0 until n) {
		val qo = i * 4
		IkMath.quatToMat3(
			proc.hmdQuat[qo].toDouble(),
			proc.hmdQuat[qo + 1].toDouble(),
			proc.hmdQuat[qo + 2].toDouble(),
			proc.hmdQuat[qo + 3].toDouble(),
			rTmp,
			0,
		)
		IkMath.mat3MulTransB(rTmp, 0, stand.rHmd0, 0, rtTmp, 0)
		IkMath.so3Log(rtTmp, 0, zHead, i * 3)
		val ang = sqrt(zHead[i * 3] * zHead[i * 3] + zHead[i * 3 + 1] * zHead[i * 3 + 1] + zHead[i * 3 + 2] * zHead[i * 3 + 2])
		if (sBodyStill[i] > 0.35 && ang > 0.20) headTurnFrames++
	}
	val headFps = fpsWhiteBalls(zHead, n, 3, sBodyStill, h = 0.14, maxBalls = 180, uniformSampling = uniformSampling)

	// Extract FP64 head chain arrays
	val mHead = headFps.idx.size
	val pHmdHead = DoubleArray(mHead * 3)
	val rHmdHead = DoubleArray(mHead * 9)
	val headEp = IntArray(mHead)
	for (m in 0 until mHead) {
		val f = headFps.idx[m]
		headEp[m] = headEpAll[f]
		pHmdHead[m * 3 + 0] = proc.hmdPos[f * 3 + 0].toDouble()
		pHmdHead[m * 3 + 1] = proc.hmdPos[f * 3 + 1].toDouble()
		pHmdHead[m * 3 + 2] = proc.hmdPos[f * 3 + 2].toDouble()
		IkMath.quatToMat3(
			proc.hmdQuat[f * 4 + 0].toDouble(),
			proc.hmdQuat[f * 4 + 1].toDouble(),
			proc.hmdQuat[f * 4 + 2].toDouble(),
			proc.hmdQuat[f * 4 + 3].toDouble(),
			rHmdHead,
			m * 9,
		)
	}
	val headT = DoubleArray(mHead) { proc.tSec[headFps.idx[it]] }
	val hasRtHead = BooleanArray(MAX_BODY_SLOTS)
	val rtHead = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
	if (mHead > 0) {
		val torsoSlots = intArrayOf(SLOT_HIP, SLOT_WAIST, SLOT_CHEST)
		for (k in torsoSlots) {
			val qf = if (k in activeSet) proc.qFilt[k] else null
			if (qf != null) {
				val rtk = DoubleArray(mHead * 9)
				val r0 = stand.rRaw0[k]
				for (m in 0 until mHead) {
					val f = headFps.idx[m]
					val qo = f * 4
					IkMath.quatToMat3(
						qf[qo].toDouble(),
						qf[qo + 1].toDouble(),
						qf[qo + 2].toDouble(),
						qf[qo + 3].toDouble(),
						rTmp,
						0,
					)
					IkMath.mat3MulTransB(rTmp, 0, r0, 0, rtk, m * 9)
				}
				rtHead[k] = rtk
				hasRtHead[k] = true
			}
		}
	}
	return HeadCoresetBundle(
		mHead = mHead,
		headW = headFps.w,
		headEp = headEp,
		pHmdHead = pHmdHead,
		rHmdHead = rHmdHead,
		headTurnFrames = headTurnFrames,
		headT = headT,
		hasRtHead = hasRtHead,
		rtHead = rtHead,
	)
}

internal fun UnifiedCalibrationSolver.computeLowerStreamDiagnostics(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	activeSet: Set<Int>,
	sPlantL: DoubleArray,
	sPlantR: DoubleArray,
	rTmp: DoubleArray,
	rtTmp: DoubleArray,
): LowerDiagnosticsBundle {
	val n = proc.n
	// Per-tracker diagnostics (peakTiltDeg, planarity, tiltSignCancelled, walkFwdSamples) computed cleanly on stream
	// Row 1 of rtTmp (rtTmp[3], rtTmp[4], rtTmp[5]) = rtTmp^T * e_y is identically invariant to arbitrary body-Y turns.
	val peakTiltDeg = DoubleArray(MAX_BODY_SLOTS)
	val planarity = DoubleArray(MAX_BODY_SLOTS)
	val tiltSignCancelled = BooleanArray(MAX_BODY_SLOTS)
	val scOut4 = DoubleArray(4)
	val gxBuf = DoubleArray(n)
	val gzBuf = DoubleArray(n)
	val tiltBuf = DoubleArray(n)
	val isUprightWalk = BooleanArray(n)
	val thTiltAvg = DoubleArray(n)
	run {
		val hasLTh = SLOT_L_TH in activeSet
		val hasRTh = SLOT_R_TH in activeSet
		if (hasLTh || hasRTh) {
			val thValidCnt = IntArray(n)
			for (thK in intArrayOf(SLOT_L_TH, SLOT_R_TH)) {
				if (thK !in activeSet) continue
				val qf = proc.qFilt[thK]!!
				val r0 = stand.rRaw0[thK]
				val thOk = proc.imuOk[thK]
				for (i in 0 until n) {
					if (thOk != null && !thOk[i]) continue
					val qo = i * 4
					IkMath.quatToMat3(qf[qo].toDouble(), qf[qo + 1].toDouble(), qf[qo + 2].toDouble(), qf[qo + 3].toDouble(), rTmp, 0)
					val uy = (rTmp[3] * r0[3] + rTmp[4] * r0[4] + rTmp[5] * r0[5]).coerceIn(-1.0, 1.0)
					thTiltAvg[i] += acos(uy) * IkDefaults.RAD_TO_DEG
					thValidCnt[i]++
				}
			}
			for (i in 0 until n) {
				if (thValidCnt[i] > 0) thTiltAvg[i] /= thValidCnt[i].toDouble()
			}
		}
		for (i in 0 until n) {
			if (!proc.hmdOk[i]) continue
			val vxz = hypot(proc.hmdVel[i * 3 + 0].toDouble(), proc.hmdVel[i * 3 + 2].toDouble())
			if (vxz > 0.35 && proc.hmdPos[i * 3 + 1].toDouble() >= stand.yHighP95 - 0.24 && thTiltAvg[i] < 25.0) {
				isUprightWalk[i] = true
			}
		}
	}
	for (k in proc.activeSlots) {
		val qf = proc.qFilt[k]!!
		val r0 = stand.rRaw0[k]
		val kOk = proc.imuOk[k]
		var pk = 0.0
		var sxxAct = 0.0
		var sxzAct = 0.0
		var szzAct = 0.0
		var nAct = 0
		var sxxAll = 0.0
		var sxzAll = 0.0
		var szzAll = 0.0
		var bestBoutPlan = 0.0
		var bSxx = 0.0
		var bSxz = 0.0
		var bSzz = 0.0
		var bPeak = 0.0
		var bCnt = 0
		for (i in 0 until n) {
			if (kOk != null && !kOk[i]) {
				gxBuf[i] = 0.0
				gzBuf[i] = 0.0
				tiltBuf[i] = -1.0
				if (bPeak >= 15.0 && bCnt >= 5) {
					IkMath.svd2x2ScatterInto(bSxx, bSxz, bSzz, scOut4)
					val bp = if (scOut4[2] > 1e-12) sqrt(scOut4[2]) / max(sqrt(scOut4[3]), 1e-6) else 0.0
					if (bp > bestBoutPlan) bestBoutPlan = bp
				}
				bSxx = 0.0
				bSxz = 0.0
				bSzz = 0.0
				bPeak = 0.0
				bCnt = 0
				continue
			}
			val qo = i * 4
			IkMath.quatToMat3(qf[qo].toDouble(), qf[qo + 1].toDouble(), qf[qo + 2].toDouble(), qf[qo + 3].toDouble(), rTmp, 0)
			IkMath.mat3MulTransB(rTmp, 0, r0, 0, rtTmp, 0)
			val uy = rtTmp[4].coerceIn(-1.0, 1.0)
			val tilt = acos(uy) * IkDefaults.RAD_TO_DEG
			if (tilt > pk) pk = tilt
			val gx = rtTmp[3]
			val gz = rtTmp[5]
			gxBuf[i] = gx
			gzBuf[i] = gz
			tiltBuf[i] = tilt
			sxxAll += gx * gx
			sxzAll += gx * gz
			szzAll += gz * gz
			if (tilt >= 3.0) {
				sxxAct += gx * gx
				sxzAct += gx * gz
				szzAct += gz * gz
				nAct++
			}
			if (!isUprightWalk[i] && tilt >= 5.0) {
				if (tilt > bPeak) bPeak = tilt
				bSxx += gx * gx
				bSxz += gx * gz
				bSzz += gz * gz
				bCnt++
			} else {
				if (bPeak >= 15.0 && bCnt >= 5) {
					IkMath.svd2x2ScatterInto(bSxx, bSxz, bSzz, scOut4)
					val bp = if (scOut4[2] > 1e-12) sqrt(scOut4[2]) / max(sqrt(scOut4[3]), 1e-6) else 0.0
					if (bp > bestBoutPlan) bestBoutPlan = bp
				}
				bSxx = 0.0
				bSxz = 0.0
				bSzz = 0.0
				bPeak = 0.0
				bCnt = 0
			}
		}
		if (bPeak >= 15.0 && bCnt >= 5) {
			IkMath.svd2x2ScatterInto(bSxx, bSxz, bSzz, scOut4)
			val bp = if (scOut4[2] > 1e-12) sqrt(scOut4[2]) / max(sqrt(scOut4[3]), 1e-6) else 0.0
			if (bp > bestBoutPlan) bestBoutPlan = bp
		}
		peakTiltDeg[k] = pk
		if (bestBoutPlan > 0.0) {
			planarity[k] = bestBoutPlan
		} else {
			if (nAct >= 5) {
				IkMath.svd2x2ScatterInto(sxxAct, sxzAct, szzAct, scOut4)
			} else {
				IkMath.svd2x2ScatterInto(sxxAll, sxzAll, szzAll, scOut4)
			}
			planarity[k] = if (scOut4[2] > 1e-12) sqrt(scOut4[2]) / max(sqrt(scOut4[3]), 1e-6) else 0.0
		}
		if (pk >= 10.0 && nAct >= 5) {
			val deepCut = 0.70 * pk
			var sxDeep = 0.0
			var szDeep = 0.0
			var nDeep = 0
			for (i in 0 until n) {
				if (tiltBuf[i] >= deepCut) {
					sxDeep += gxBuf[i]
					szDeep += gzBuf[i]
					nDeep++
				}
			}
			if (nDeep > 0) {
				val signNorm = hypot(sxDeep / nDeep, szDeep / nDeep)
				val rmsTilt = sqrt(max(0.0, (sxxAct + szzAct) / nAct))
				if (signNorm < max(0.08, 0.25 * rmsTilt)) {
					tiltSignCancelled[k] = true
				}
			}
		}
	}

	var walkFwdSamples = 0
	var squatBendFrames = 0
	for (i in 0 until n) {
		if (!proc.hmdOk[i]) continue
		val vxz = hypot(proc.hmdVel[i * 3 + 0].toDouble(), proc.hmdVel[i * 3 + 2].toDouble())
		if (vxz > 0.20) walkFwdSamples++
		val dy = stand.yHighP95 - proc.hmdPos[i * 3 + 1].toDouble()
		if (dy > 0.08 && max(sPlantL[i], sPlantR[i]) > 0.3) squatBendFrames++
	}
	return LowerDiagnosticsBundle(
		thTiltAvg = thTiltAvg,
		peakTiltDeg = peakTiltDeg,
		planarity = planarity,
		tiltSignCancelled = tiltSignCancelled,
		walkFwdSamples = walkFwdSamples,
		squatBendFrames = squatBendFrames,
	)
}

internal fun UnifiedCalibrationSolver.buildLowerBodyCoreset(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	activeSet: Set<Int>,
	uniformSampling: Boolean,
	excludeMask: BooleanArray?,
	rTmp: DoubleArray,
	rtTmp: DoubleArray,
): LowerCoresetBundle {
	val n = proc.n
	// 2. Purely shin-driven planted score s_plant, shuffle mobility rate m_foot_rate, and rocker rate
	val sPlantL = DoubleArray(n)
	val sPlantR = DoubleArray(n)
	val mFootRateL = DoubleArray(n)
	val mFootRateR = DoubleArray(n)
	val rockRateL = DoubleArray(n)
	val rockRateR = DoubleArray(n)
	val legImuOkL = BooleanArray(n)
	val legImuOkR = BooleanArray(n)
	legImuOkL.fill(true)
	legImuOkR.fill(true)
	val dtWork = 1.0 / max(proc.fs, 1.0)
	computePlantedAndRockerRates(
		proc = proc,
		stand = stand,
		activeSet = activeSet,
		sPlantL = sPlantL,
		sPlantR = sPlantR,
		mFootRateL = mFootRateL,
		mFootRateR = mFootRateR,
		rockRateL = rockRateL,
		rockRateR = rockRateR,
		legImuOkL = legImuOkL,
		legImuOkR = legImuOkR,
	)

	val diag = computeLowerStreamDiagnostics(proc, stand, activeSet, sPlantL, sPlantR, rTmp, rtTmp)

	// Lower-body pose feature for FPS
	val lowerFeatureSlots = intArrayOf(SLOT_CHEST, SLOT_WAIST, SLOT_HIP, SLOT_L_TH, SLOT_R_TH, SLOT_L_SH, SLOT_R_SH)
		.filter { it in activeSet }.toIntArray()
	val hasCh = SLOT_CHEST in activeSet
	val dLow = lowerFeatureSlots.size + 1 + (if (hasCh) 2 else 0)
	val invScaleLow = 1.0 / sqrt((lowerFeatureSlots.size + 1).toDouble())
	val zLower = DoubleArray(n * dLow)
	for (si in lowerFeatureSlots.indices) {
		val k = lowerFeatureSlots[si]
		val qf = proc.qFilt[k]!!
		val r0 = stand.rRaw0[k]
		for (i in 0 until n) {
			val qo = i * 4
			IkMath.quatToMat3(qf[qo].toDouble(), qf[qo + 1].toDouble(), qf[qo + 2].toDouble(), qf[qo + 3].toDouble(), rTmp, 0)
			val rt11 = (rTmp[3] * r0[3] + rTmp[4] * r0[4] + rTmp[5] * r0[5]).coerceIn(-1.0, 1.0)
			zLower[i * dLow + si] = acos(rt11) * invScaleLow
		}
	}
	for (i in 0 until n) {
		val base = i * dLow + lowerFeatureSlots.size
		zLower[base] = ((stand.yHighP95 - proc.hmdPos[i * 3 + 1].toDouble()) / 0.35) * invScaleLow
		if (hasCh) {
			val qf = proc.qFilt[SLOT_CHEST]!!
			val r0 = stand.rRaw0[SLOT_CHEST]
			val qo = i * 4
			IkMath.quatToMat3(qf[qo].toDouble(), qf[qo + 1].toDouble(), qf[qo + 2].toDouble(), qf[qo + 3].toDouble(), rTmp, 0)
			val rt01 = rTmp[0] * r0[3] + rTmp[1] * r0[4] + rTmp[2] * r0[5]
			val rt21 = rTmp[6] * r0[3] + rTmp[7] * r0[4] + rTmp[8] * r0[5]
			zLower[base + 1] = 0.15 * rt01 * invScaleLow
			zLower[base + 2] = 0.15 * rt21 * invScaleLow
		}
	}
	val lowerImuOk = buildLowerValidImuMask(proc, activeSet)
	val hasAnyShin = SLOT_L_SH in activeSet || SLOT_R_SH in activeSet
	val sLowerValid = DoubleArray(n)
	for (i in 0 until n) {
		if ((excludeMask != null && excludeMask[i]) || !proc.hmdOk[i] || !lowerImuOk[i]) {
			sPlantL[i] = 0.0
			sPlantR[i] = 0.0
			sLowerValid[i] = 0.0
		} else if (hasAnyShin) {
			sLowerValid[i] = max(sPlantL[i], sPlantR[i])
		} else {
			sLowerValid[i] = 1.0
		}
	}
	val lowFps = fpsWhiteBalls(zLower, n, dLow, sLowerValid, h = 0.055, maxBalls = 220, uniformSampling = uniformSampling)

	// Guarantee stand anchor i0 is represented in lower coreset
	var lowerIdx = lowFps.idx
	var lowerW = lowFps.w
	if (lowerIdx.none { it == stand.i0 }) {
		val ins = lowerIdx.binarySearch(stand.i0).let { if (it < 0) -(it + 1) else it }
		val newIdx = IntArray(lowerIdx.size + 1)
		val newW = DoubleArray(lowerW.size + 1)
		System.arraycopy(lowerIdx, 0, newIdx, 0, ins)
		System.arraycopy(lowerW, 0, newW, 0, ins)
		newIdx[ins] = stand.i0
		newW[ins] = 1.0
		System.arraycopy(lowerIdx, ins, newIdx, ins + 1, lowerIdx.size - ins)
		System.arraycopy(lowerW, ins, newW, ins + 1, lowerW.size - ins)
		lowerIdx = newIdx
		lowerW = newW
	}
	val mLower = lowerIdx.size

	// Prefix-sum transition variance foot_Q[m] [m^2]
	val footQL = DoubleArray(max(0, mLower - 1)) { 1e-4 }
	val footQR = DoubleArray(max(0, mLower - 1)) { 1e-4 }
	if (mLower > 1) {
		val csumL = DoubleArray(n + 1)
		val csumR = DoubleArray(n + 1)
		val csumRockL = DoubleArray(n + 1)
		val csumRockR = DoubleArray(n + 1)
		val csumBadL = IntArray(n + 1)
		val csumBadR = IntArray(n + 1)
		for (i in 0 until n) {
			csumL[i + 1] = csumL[i] + mFootRateL[i] * dtWork
			csumR[i + 1] = csumR[i] + mFootRateR[i] * dtWork
			csumRockL[i + 1] = csumRockL[i] + rockRateL[i] * dtWork
			csumRockR[i + 1] = csumRockR[i] + rockRateR[i] * dtWork
			csumBadL[i + 1] = csumBadL[i] + (if (proc.hmdOk[i] && legImuOkL[i]) 0 else 1)
			csumBadR[i + 1] = csumBadR[i] + (if (proc.hmdOk[i] && legImuOkR[i]) 0 else 1)
		}
		for (m in 0 until mLower - 1) {
			val iA = lowerIdx[m]
			val iB = lowerIdx[m + 1]
			val dtL = max(proc.tSec[iB] - proc.tSec[iA], dtWork)
			val sL = max(0.0, csumL[iB] - csumL[iA])
			val sR = max(0.0, csumR[iB] - csumR[iA])
			val rockL = max(0.0, csumRockL[iB] - csumRockL[iA])
			val rockR = max(0.0, csumRockR[iB] - csumRockR[iA])
			val gapBreakQL = if (csumBadL[iB] > csumBadL[iA]) 4.0 else 0.0
			val gapBreakQR = if (csumBadR[iB] > csumBadR[iA]) 4.0 else 0.0
			footQL[m] = (0.0025 * 0.0025) * dtL + (0.30 * 0.30) * sL + rockL + gapBreakQL
			footQR[m] = (0.0025 * 0.0025) * dtL + (0.30 * 0.30) * sR + rockR + gapBreakQR
		}
	}

	// Extract FP64 lower chain arrays
	val lowerT = DoubleArray(mLower) { proc.tSec[lowerIdx[it]] }
	val lowerSpL = DoubleArray(mLower) { sPlantL[lowerIdx[it]] }
	val lowerSpR = DoubleArray(mLower) { sPlantR[lowerIdx[it]] }
	val pHmdLower = DoubleArray(mLower * 3)
	val rHmdLower = DoubleArray(mLower * 9)
	val vHmdLowerXZ = DoubleArray(mLower)
	val vHmdLowerY = DoubleArray(mLower)
	for (m in 0 until mLower) {
		val f = lowerIdx[m]
		pHmdLower[m * 3 + 0] = proc.hmdPos[f * 3 + 0].toDouble()
		pHmdLower[m * 3 + 1] = proc.hmdPos[f * 3 + 1].toDouble()
		pHmdLower[m * 3 + 2] = proc.hmdPos[f * 3 + 2].toDouble()
		IkMath.quatToMat3(
			proc.hmdQuat[f * 4 + 0].toDouble(),
			proc.hmdQuat[f * 4 + 1].toDouble(),
			proc.hmdQuat[f * 4 + 2].toDouble(),
			proc.hmdQuat[f * 4 + 3].toDouble(),
			rHmdLower,
			m * 9,
		)
		vHmdLowerXZ[m] = hypot(proc.hmdVel[f * 3 + 0].toDouble(), proc.hmdVel[f * 3 + 2].toDouble())
		vHmdLowerY[m] = abs(proc.hmdVel[f * 3 + 1].toDouble())
	}
	val rtLower = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
	val wLower = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
	val optPosLower = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
	for (k in proc.activeSlots) {
		val rtk = DoubleArray(mLower * 9)
		val wk = DoubleArray(mLower * 3)
		val qf = proc.qFilt[k]!!
		val wf = proc.wFilt[k]!!
		val r0 = stand.rRaw0[k]
		for (m in 0 until mLower) {
			val f = lowerIdx[m]
			val qo = f * 4
			IkMath.quatToMat3(qf[qo].toDouble(), qf[qo + 1].toDouble(), qf[qo + 2].toDouble(), qf[qo + 3].toDouble(), rTmp, 0)
			IkMath.mat3MulTransB(rTmp, 0, r0, 0, rtk, m * 9)
			wk[m * 3 + 0] = wf[f * 3 + 0].toDouble()
			wk[m * 3 + 1] = wf[f * 3 + 1].toDouble()
			wk[m * 3 + 2] = wf[f * 3 + 2].toDouble()
		}
		rtLower[k] = rtk
		wLower[k] = wk
		val op = proc.trackerPosOpt[k]
		if (op != null) {
			val sliced = DoubleArray(mLower * 3)
			for (m in 0 until mLower) {
				val f = lowerIdx[m]
				sliced[m * 3 + 0] = op[f * 3 + 0].toDouble()
				sliced[m * 3 + 1] = op[f * 3 + 1].toDouble()
				sliced[m * 3 + 2] = op[f * 3 + 2].toDouble()
			}
			optPosLower[k] = sliced
		}
	}
	return LowerCoresetBundle(
		mLower = mLower,
		lowerIdx = lowerIdx,
		lowerT = lowerT,
		lowerW = lowerW,
		lowerSpL = lowerSpL,
		lowerSpR = lowerSpR,
		footQL = footQL,
		footQR = footQR,
		pHmdLower = pHmdLower,
		rHmdLower = rHmdLower,
		vHmdLowerXZ = vHmdLowerXZ,
		vHmdLowerY = vHmdLowerY,
		rtLower = rtLower,
		wLower = wLower,
		optPosLower = optPosLower,
		diag = diag,
	)
}

internal fun UnifiedCalibrationSolver.buildArmCoresets(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	activeSet: Set<Int>,
	uniformSampling: Boolean,
	rTmp: DoubleArray,
): ArmCoresetBundle {
	val n = proc.n
	// 3. Independent arm coresets (L_UA, R_UA + controllers)
	val arms = ArrayList<ArmCoresetData>(2)
	var totalArmFrames = 0
	val uaSlots = intArrayOf(SLOT_L_UA, SLOT_R_UA)
	val chOkA = proc.imuOk[SLOT_CHEST]
	for (sideIdx in 0 until 2) {
		val uaK = uaSlots[sideIdx]
		if (uaK !in activeSet || SLOT_CHEST !in activeSet) continue
		val cp = proc.ctrlPos[sideIdx] ?: continue
		val cv = DoubleArray(n)
		var cvSum = 0.0
		val uaOkA = proc.imuOk[uaK]
		for (i in 0 until n) {
			if (proc.ctrlValid[sideIdx][i] &&
				proc.hmdOk[i] &&
				(chOkA == null || chOkA[i]) &&
				(uaOkA == null || uaOkA[i])
			) {
				cv[i] = 1.0
				cvSum += 1.0
			}
		}
		if (cvSum < 25.0) continue
		totalArmFrames += cvSum.toInt()
		val zArm = DoubleArray(n * 6)
		val invS2 = 1.0 / sqrt(2.0)
		val qCh = proc.qFilt[SLOT_CHEST]!!
		val r0Ch = stand.rRaw0[SLOT_CHEST]
		val qUa = proc.qFilt[uaK]!!
		val r0Ua = stand.rRaw0[uaK]
		for (i in 0 until n) {
			val qo = i * 4
			IkMath.quatToMat3(qCh[qo].toDouble(), qCh[qo + 1].toDouble(), qCh[qo + 2].toDouble(), qCh[qo + 3].toDouble(), rTmp, 0)
			val rtCh11 = (rTmp[3] * r0Ch[3] + rTmp[4] * r0Ch[4] + rTmp[5] * r0Ch[5]).coerceIn(-1.0, 1.0)
			IkMath.quatToMat3(qUa[qo].toDouble(), qUa[qo + 1].toDouble(), qUa[qo + 2].toDouble(), qUa[qo + 3].toDouble(), rTmp, 0)
			val rtUa11 = (rTmp[3] * r0Ua[3] + rTmp[4] * r0Ua[4] + rTmp[5] * r0Ua[5]).coerceIn(-1.0, 1.0)
			val dx = (cp[i * 3 + 0] - proc.hmdPos[i * 3 + 0]).toDouble() / 0.45
			val dy = (cp[i * 3 + 1] - proc.hmdPos[i * 3 + 1]).toDouble() / 0.45
			val dz = (cp[i * 3 + 2] - proc.hmdPos[i * 3 + 2]).toDouble() / 0.45
			val zo = i * 6
			zArm[zo + 0] = acos(rtUa11) * invS2
			zArm[zo + 1] = acos(rtCh11) * invS2
			zArm[zo + 2] = sqrt(dx * dx + dy * dy + dz * dz) * invS2
			zArm[zo + 3] = dx * invS2
			zArm[zo + 4] = dy * invS2
			zArm[zo + 5] = dz * invS2
		}
		val aFpsRaw = fpsWhiteBalls(zArm, n, 6, cv, h = 0.14, maxBalls = 160, uniformSampling = uniformSampling)
		val aFps = stratifyArmFpsIfSaturated(
			aFpsRaw = aFpsRaw,
			zArm = zArm,
			n = n,
			cv = cv,
			cp = cp,
			hmdPos = proc.hmdPos,
			yStandHmd = stand.yStandHmd,
			uniformSampling = uniformSampling,
		)
		val ma = aFps.idx.size
		val tArm = DoubleArray(ma)
		val pHmdA = DoubleArray(ma * 3)
		val rHmdA = DoubleArray(ma * 9)
		val pHandA = DoubleArray(ma * 3)
		val rtChA = DoubleArray(ma * 9)
		val rtUaA = DoubleArray(ma * 9)
		val qHpA = if (SLOT_HIP in activeSet) proc.qFilt[SLOT_HIP] else null
		val hasRtHipA = qHpA != null
		val rtHipA = if (hasRtHipA) DoubleArray(ma * 9) else null
		val r0HpA = if (hasRtHipA) stand.rRaw0[SLOT_HIP] else null
		val qWaA = if (SLOT_WAIST in activeSet) proc.qFilt[SLOT_WAIST] else null
		val hasRtWaA = qWaA != null
		val rtWaA = if (hasRtWaA) DoubleArray(ma * 9) else null
		val r0WaA = if (hasRtWaA) stand.rRaw0[SLOT_WAIST] else null
		val rotUsable = proc.hasHandRotInput && proc.ctrlRotUsable[sideIdx] && proc.ctrlRot[sideIdx] != null
		val rHandA = if (rotUsable) DoubleArray(ma * 9) else null
		val nrA = if (rotUsable) BooleanArray(ma) else null
		val cRot = if (rotUsable) proc.ctrlRot[sideIdx]!! else null
		val cNr = if (rotUsable) proc.ctrlNeedReset[sideIdx] else null
		for (m in 0 until ma) {
			val f = aFps.idx[m]
			tArm[m] = proc.tSec[f]
			val po = f * 3
			val qo = f * 4
			pHmdA[m * 3 + 0] = proc.hmdPos[po + 0].toDouble()
			pHmdA[m * 3 + 1] = proc.hmdPos[po + 1].toDouble()
			pHmdA[m * 3 + 2] = proc.hmdPos[po + 2].toDouble()
			pHandA[m * 3 + 0] = cp[po + 0].toDouble()
			pHandA[m * 3 + 1] = cp[po + 1].toDouble()
			pHandA[m * 3 + 2] = cp[po + 2].toDouble()
			IkMath.quatToMat3(
				proc.hmdQuat[qo].toDouble(),
				proc.hmdQuat[qo + 1].toDouble(),
				proc.hmdQuat[qo + 2].toDouble(),
				proc.hmdQuat[qo + 3].toDouble(),
				rHmdA,
				m * 9,
			)
			IkMath.quatToMat3(qCh[qo].toDouble(), qCh[qo + 1].toDouble(), qCh[qo + 2].toDouble(), qCh[qo + 3].toDouble(), rTmp, 0)
			IkMath.mat3MulTransB(rTmp, 0, r0Ch, 0, rtChA, m * 9)
			IkMath.quatToMat3(qUa[qo].toDouble(), qUa[qo + 1].toDouble(), qUa[qo + 2].toDouble(), qUa[qo + 3].toDouble(), rTmp, 0)
			IkMath.mat3MulTransB(rTmp, 0, r0Ua, 0, rtUaA, m * 9)
			if (rtHipA != null && qHpA != null && r0HpA != null) {
				IkMath.quatToMat3(qHpA[qo].toDouble(), qHpA[qo + 1].toDouble(), qHpA[qo + 2].toDouble(), qHpA[qo + 3].toDouble(), rTmp, 0)
				IkMath.mat3MulTransB(rTmp, 0, r0HpA, 0, rtHipA, m * 9)
			}
			if (rtWaA != null && qWaA != null && r0WaA != null) {
				IkMath.quatToMat3(qWaA[qo].toDouble(), qWaA[qo + 1].toDouble(), qWaA[qo + 2].toDouble(), qWaA[qo + 3].toDouble(), rTmp, 0)
				IkMath.mat3MulTransB(rTmp, 0, r0WaA, 0, rtWaA, m * 9)
			}
			if (rHandA != null && cRot != null && nrA != null) {
				IkMath.quatToMat3(
					cRot[qo + 0].toDouble(),
					cRot[qo + 1].toDouble(),
					cRot[qo + 2].toDouble(),
					cRot[qo + 3].toDouble(),
					rHandA,
					m * 9,
				)
				nrA[m] = if (cNr != null && f < cNr.size) cNr[f] else true
			}
		}
		arms.add(
			ArmCoresetData(
				side = sideIdx,
				sign = if (sideIdx == 0) -1.0 else 1.0,
				slot = uaK,
				m = ma,
				tSec = tArm,
				w = aFps.w,
				pHmd = pHmdA,
				rHmd = rHmdA,
				pHand = pHandA,
				rtCh = rtChA,
				rtUa = rtUaA,
				rHand = rHandA,
				needReset = nrA,
				handRotUsable = rotUsable,
				usesWristPos = false,
				armIdx = aFps.idx.copyOf(),
				hasRtHip = hasRtHipA,
				rtHip = rtHipA,
				hasRtWa = hasRtWaA,
				rtWa = rtWaA,
				damperGain = DoubleArray(ma) { 1.0 },
			),
		)
	}
	return ArmCoresetBundle(
		arms = arms,
		totalArmFrames = totalArmFrames,
	)
}

private fun UnifiedCalibrationSolver.stratifyArmFpsIfSaturated(
	aFpsRaw: FpsResult,
	zArm: DoubleArray,
	n: Int,
	cv: DoubleArray,
	cp: FloatArray,
	hmdPos: FloatArray,
	yStandHmd: Double,
	uniformSampling: Boolean,
): FpsResult {
	val aIdx = aFpsRaw.idx
	if (aIdx.size < 160) return aFpsRaw
	val standH = max(1.10, yStandHmd)
	val bentMask = BooleanArray(n)
	var nBentAll = 0
	var nRestAll = 0
	for (i in 0 until n) {
		if (cv[i] <= 0.0) continue
		val po = i * 3
		val dxSh = cp[po + 0].toDouble() - hmdPos[po + 0].toDouble()
		val dySh = cp[po + 1].toDouble() - (hmdPos[po + 1].toDouble() - 0.14 * standH)
		val dzSh = cp[po + 2].toDouble() - hmdPos[po + 2].toDouble()
		val dRel = sqrt(dxSh * dxSh + dySh * dySh + dzSh * dzSh) / standH
		if (dRel < 0.38) {
			bentMask[i] = true
			nBentAll++
		} else {
			nRestAll++
		}
	}
	var nBentSel = 0
	for (k in aIdx.indices) {
		if (bentMask[aIdx[k]]) nBentSel++
	}
	if (nBentSel >= 32 || nBentAll <= 0 || nRestAll <= 0) return aFpsRaw
	val cvBent = DoubleArray(n)
	val cvRest = DoubleArray(n)
	for (i in 0 until n) {
		if (cv[i] > 0.0) {
			if (bentMask[i]) cvBent[i] = 1.0 else cvRest[i] = 1.0
		}
	}
	val fpsB = fpsWhiteBalls(zArm, n, 6, cvBent, h = 0.14, maxBalls = 40, uniformSampling = uniformSampling)
	val remBalls = max(1, 160 - fpsB.idx.size)
	val fpsR = fpsWhiteBalls(zArm, n, 6, cvRest, h = 0.14, maxBalls = remBalls, uniformSampling = uniformSampling)
	val nB = fpsB.idx.size
	val nR = fpsR.idx.size
	val tot = nB + nR
	val mergedIdx = IntArray(tot)
	val mergedW = DoubleArray(tot)
	System.arraycopy(fpsB.idx, 0, mergedIdx, 0, nB)
	System.arraycopy(fpsR.idx, 0, mergedIdx, nB, nR)
	System.arraycopy(fpsB.w, 0, mergedW, 0, nB)
	System.arraycopy(fpsR.w, 0, mergedW, nB, nR)
	for (i in 1 until tot) {
		val keyIdx = mergedIdx[i]
		val keyW = mergedW[i]
		var j = i - 1
		while (j >= 0 && mergedIdx[j] > keyIdx) {
			mergedIdx[j + 1] = mergedIdx[j]
			mergedW[j + 1] = mergedW[j]
			j--
		}
		mergedIdx[j + 1] = keyIdx
		mergedW[j + 1] = keyW
	}
	return FpsResult(mergedIdx, mergedW, fpsB.nEff + fpsR.nEff)
}

internal fun UnifiedCalibrationSolver.computeTorsoYawTravelDeg(proc: PreprocessedStream): Double {
	val n = proc.n
	if (n < 2) return 0.0
	var wArr: FloatArray? = null
	var okArr: BooleanArray? = null
	val candidates = intArrayOf(SLOT_CHEST, SLOT_HIP, SLOT_WAIST)
	for (sl in candidates) {
		val wf = proc.wFilt[sl]
		val ok = proc.imuOk[sl]
		if (wf != null && ok != null) {
			wArr = wf
			okArr = ok
			break
		}
	}
	val wUse = wArr ?: proc.hmdW
	val okUse = okArr ?: proc.hmdOk
	val tSec = proc.tSec
	var sumRad = 0.0
	for (i in 1 until n) {
		if (!okUse[i - 1] || !okUse[i]) continue
		val dt = tSec[i] - tSec[i - 1]
		if (!dt.isFinite() || dt <= 0.0 || dt > 0.15) continue
		val wy = wUse[i * 3 + 1].toDouble()
		if (!wy.isFinite()) continue
		sumRad += abs(wy) * dt
	}
	return sumRad * IkDefaults.RAD_TO_DEG
}

internal fun UnifiedCalibrationSolver.buildSvfExcitedCoreset(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	thTiltAvg: DoubleArray,
	uniformSampling: Boolean,
	pacer: CooperativePacer?,
	excludeMask: BooleanArray?,
): SvfCoresetBundle {
	val n = proc.n
	val wChArr = proc.wFilt[SLOT_CHEST]
	// 4. zpSVF4 excited motion coreset
	val accelSlots = proc.activeSlots.filter { proc.slotHasAccel[it] && proc.aFilt[it] != null }
	val nActiveSvf = proc.activeSlots.size
	val minHalfImuOk = max(1, (nActiveSvf + 1) / 2)
	val allImuOkFrame = BooleanArray(n)
	val halfImuOkFrame = BooleanArray(n)
	var nAllImuOk = 0
	for (i in 0 until n) {
		var okCnt = 0
		for (idx in proc.activeSlots.indices) {
			val okArr = proc.imuOk[proc.activeSlots[idx]]
			if (okArr == null || okArr[i]) okCnt++
		}
		if (okCnt == nActiveSvf) {
			allImuOkFrame[i] = true
			nAllImuOk++
		}
		if (okCnt >= minHalfImuOk) {
			halfImuOkFrame[i] = true
		}
	}
	val imuExcOk = if (nAllImuOk >= 20) allImuOkFrame else halfImuOkFrame
	val sExc = DoubleArray(n)
	val zSvf = DoubleArray(n * 7)
	val invS3 = 1.0 / sqrt(3.0)
	val anTmp = DoubleArray(max(1, accelSlots.size))
	val wnTmp = DoubleArray(proc.activeSlots.size)
	for (i in 0 until n) {
		val po = i * 3
		val excA = if (accelSlots.isNotEmpty()) {
			for (idx in accelSlots.indices) {
				val af = proc.aFilt[accelSlots[idx]]!!
				anTmp[idx] = sqrt(af[po] * af[po] + af[po + 1] * af[po + 1] + af[po + 2] * af[po + 2]).toDouble()
			}
			IkMath.sortInPlace(anTmp, accelSlots.size)
			IkMath.percentileSorted(anTmp, accelSlots.size, 75.0)
		} else {
			sqrt(proc.hmdAcc[po] * proc.hmdAcc[po] + proc.hmdAcc[po + 1] * proc.hmdAcc[po + 1] + proc.hmdAcc[po + 2] * proc.hmdAcc[po + 2]).toDouble()
		}
		for (idx in proc.activeSlots.indices) {
			val wf = proc.wFilt[proc.activeSlots[idx]]!!
			wnTmp[idx] = sqrt(wf[po] * wf[po] + wf[po + 1] * wf[po + 1] + wf[po + 2] * wf[po + 2]).toDouble()
		}
		IkMath.sortInPlace(wnTmp, proc.activeSlots.size)
		val excW = IkMath.percentileSorted(wnTmp, proc.activeSlots.size, 75.0)
		sExc[i] = if (proc.hmdOk[i] && imuExcOk[i] && (excludeMask == null || !excludeMask[i])) {
			((excA * excA) / (excA * excA + 0.35 * 0.35)) * 0.7 + ((excW * excW) / (excW * excW + 0.80 * 0.80)) * 0.3
		} else {
			0.0
		}
		val ahx = proc.hmdAcc[po + 0].toDouble()
		val ahy = proc.hmdAcc[po + 1].toDouble()
		val ahz = proc.hmdAcc[po + 2].toDouble()
		val ahn = sqrt(ahx * ahx + ahy * ahy + ahz * ahz) + 0.3
		val zo = i * 7
		zSvf[zo + 0] = (ahx / ahn) * invS3
		zSvf[zo + 1] = (ahy / ahn) * invS3
		zSvf[zo + 2] = (ahz / ahn) * invS3
		if (wChArr != null) {
			val wcx = wChArr[po + 0].toDouble()
			val wcy = wChArr[po + 1].toDouble()
			val wcz = wChArr[po + 2].toDouble()
			val wcn = sqrt(wcx * wcx + wcy * wcy + wcz * wcz) + 0.3
			zSvf[zo + 3] = (wcx / wcn) * invS3
			zSvf[zo + 4] = (wcy / wcn) * invS3
			zSvf[zo + 5] = (wcz / wcn) * invS3
		}
		zSvf[zo + 6] = tanh(excA / 2.0) * invS3
	}
	val svfFps = fpsWhiteBalls(zSvf, n, 7, sExc, h = 0.22, maxBalls = 180, uniformSampling = uniformSampling)
	val mSvf = svfFps.idx.size
	val svfT = DoubleArray(mSvf) { proc.tSec[svfFps.idx[it]] }
	val svfIsWalk = BooleanArray(mSvf) { m ->
		val f = svfFps.idx[m]
		val vxz = hypot(proc.hmdVel[f * 3 + 0].toDouble(), proc.hmdVel[f * 3 + 2].toDouble())
		proc.hmdOk[f] && vxz > 0.20 && thTiltAvg[f] < 35.0
	}
	val rHmdSvf = DoubleArray(mSvf * 9)
	val kHmdSvf = DoubleArray(mSvf * 9)
	val aHmdSvf = DoubleArray(mSvf * 3)
	sliceHmdKAndA(proc, svfFps.idx, rHmdSvf, kHmdSvf, aHmdSvf)
	val aSvf = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
	val ktSvf = arrayOfNulls<DoubleArray>(MAX_BODY_SLOTS)
	val rtSvfTmp = DoubleArray(mSvf * 9)
	for (k in proc.activeSlots) {
		pacer?.maybeYield(0L)
		val kt = DoubleArray(mSvf * 9)
		val ak = DoubleArray(mSvf * 3)
		sliceSlotMatricesAndK(proc, k, svfFps.idx, rRaw0 = stand.rRaw0[k], outR = rtSvfTmp, outK = kt, outA = ak)
		aSvf[k] = ak
		ktSvf[k] = kt
	}
	return SvfCoresetBundle(
		mSvf = mSvf,
		svfT = svfT,
		svfW = svfFps.w,
		aHmdSvf = aHmdSvf,
		kHmdSvf = kHmdSvf,
		aSvf = aSvf,
		ktSvf = ktSvf,
		svfIsWalk = svfIsWalk,
	)
}

internal fun UnifiedCalibrationSolver.buildChainCoresets(
	proc: PreprocessedStream,
	stand: StandAnchorResult,
	uniformSampling: Boolean,
	pacer: CooperativePacer?,
	excludeMask: BooleanArray? = null,
): ChainCoresets {
	val activeSet = proc.activeSlots.toSet()
	val rTmp = DoubleArray(9)
	val rtTmp = DoubleArray(9)

	val head = buildHeadNeckCoreset(proc, stand, activeSet, uniformSampling, rTmp, rtTmp)
	val lower = buildLowerBodyCoreset(proc, stand, activeSet, uniformSampling, excludeMask, rTmp, rtTmp)
	val arm = buildArmCoresets(proc, stand, activeSet, uniformSampling, rTmp)
	val svf = buildSvfExcitedCoreset(proc, stand, lower.diag.thTiltAvg, uniformSampling, pacer, excludeMask)

	return ChainCoresets(
		mHead = head.mHead,
		headW = head.headW,
		headEp = head.headEp,
		pHmdHead = head.pHmdHead,
		rHmdHead = head.rHmdHead,
		headTurnFrames = head.headTurnFrames,
		mLower = lower.mLower,
		lowerIdx = lower.lowerIdx,
		lowerT = lower.lowerT,
		lowerW = lower.lowerW,
		lowerSpL = lower.lowerSpL,
		lowerSpR = lower.lowerSpR,
		footQL = lower.footQL,
		footQR = lower.footQR,
		pHmdLower = lower.pHmdLower,
		rHmdLower = lower.rHmdLower,
		vHmdLowerXZ = lower.vHmdLowerXZ,
		vHmdLowerY = lower.vHmdLowerY,
		rtLower = lower.rtLower,
		wLower = lower.wLower,
		optPosLower = lower.optPosLower,
		squatBendFrames = lower.diag.squatBendFrames,
		arms = arm.arms,
		totalArmFrames = arm.totalArmFrames,
		mSvf = svf.mSvf,
		svfT = svf.svfT,
		svfW = svf.svfW,
		aHmdSvf = svf.aHmdSvf,
		kHmdSvf = svf.kHmdSvf,
		aSvf = svf.aSvf,
		ktSvf = svf.ktSvf,
		svfIsWalk = svf.svfIsWalk,
		peakTiltDeg = lower.diag.peakTiltDeg,
		planarity = lower.diag.planarity,
		tiltSignCancelled = lower.diag.tiltSignCancelled,
		walkFwdSamples = lower.diag.walkFwdSamples,
		robustPsiBody0ForChest = null,
		headT = head.headT,
		hasRtHead = head.hasRtHead,
		rtHead = head.rtHead,
	)
}

package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.CalibV34Contracts.DT_GRID
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.FLAG_CHUNK_OK
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.SUBSYS_LOWER
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_HEAD
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.S_WAIST
import dev.slimevr.tracking.processor.ik.CalibV34Contracts.hasFlag
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Unbiased 3-part physical floor-uncertainty guard (port of `floor_sensitivity.py`).
 *
 * Named `CalibV34FloorSensitivityCheck` to avoid colliding with the frozen data class
 * [CalibV34FloorSensitivity] in `CalibV34Contracts.kt`.
 *
 * Never mutates [CalibV34BodyResult] or any input structure in place.
 *
 * Evaluates on a prospective `FLOOR_OK` FTS result:
 * - Part 1: Local posterior 1-sigma uncertainty `sigmaFloorCm` around `rawYFloorM`
 *           -> triggers if `|rawYFloorCm| + 1.25 * sigmaFloorCm >= 7.5 cm`.
 * - Part 2: Descent-vs-return floor spread `drSpreadCm`
 *           (omit `v_y < -0.10 m/s` vs omit `v_y > +0.10 m/s` at `drop >= 0.08`)
 *           -> triggers if `drSpreadCm >= 5.0 cm` and `|rawYFloorCm| + 0.5 * drSpreadCm >= 7.5 cm`.
 * - Part 3: Leave-one-bout-out (LOO) on eligible `drop_frac >= 0.25` bouts (>= 2 eligible,
 *           capped at top-6 deepest / highest-weight bouts)
 *           -> triggers `FLOOR_MOVEMENT_DISAGREEMENT` if any LOO bout is non-finite or crosses
 *           `7.5 cm`.
 */
internal object CalibV34FloorSensitivityCheck {

	private const val FLOOR_WARN_THRESH_M: Double = 0.075
	private const val SIGMA_FLOOR_MULT: Double = 1.25
	private const val DR_SPREAD_MIN_CM: Double = 5.0
	private const val DR_DROP_MIN: Double = 0.08
	private const val DR_VY_THRESH_MPS: Double = 0.10
	private const val DR_SUPP_MIN: Double = 0.15
	private const val MAX_LOO_BOUTS: Int = 6
	private const val PROTECT_DROP_FRAC: Double = 0.25
	private const val CAUCHY_F_SCALE: Double = 2.5
	private const val MIN_KEEP_FRAMES: Int = 20

	private val DR_MASK_KEYS: Array<String> = arrayOf("LEG_L", "LEG_R")
	private val LOO_MASK_KEYS: Array<String> = arrayOf(
		"LEG_L", "LEG_R", "HEAD", "HIP", "WAIST", "CHEST", "L_TH", "R_TH", "L_SH", "R_SH",
	)

	private class BoutCandidate(val id: Int, val maxDrop: Double, val sumW: Double)

	private val BOUT_SCORE_DESC: Comparator<BoutCandidate> = Comparator { a, b ->
		val cDrop = b.maxDrop.compareTo(a.maxDrop)
		if (cDrop != 0) return@Comparator cDrop
		val cW = b.sumW.compareTo(a.sumW)
		if (cW != 0) return@Comparator cW
		a.id.compareTo(b.id)
	}

	/**
	 * Cap LOO bout candidates to the top-K deepest / highest-weight bouts deterministically,
	 * returning selected bout IDs sorted ascending (matches `_select_top_loo_bouts`).
	 */
	internal fun selectTopLooBouts(
		allCands: IntArray,
		observed: BooleanArray,
		groupL: IntArray,
		drop: FloatArray,
		wL: FloatArray,
		maxBouts: Int = MAX_LOO_BOUTS,
	): IntArray {
		if (allCands.size <= maxBouts) {
			val out = allCands.copyOf()
			out.sort()
			return out
		}
		val m = observed.size
		val scored = ArrayList<BoutCandidate>(allCands.size)
		for (bId in allCands) {
			var maxD = 0.0
			var hasAny = false
			var sumW = 0.0
			for (k in 0 until m) {
				if (observed[k] && groupL[k] == bId) {
					val d = drop[k].toDouble()
					if (!hasAny || d > maxD) {
						maxD = d
						hasAny = true
					}
					sumW += wL[k].toDouble()
				}
			}
			scored.add(BoutCandidate(bId, if (hasAny) maxD else 0.0, sumW))
		}
		scored.sortWith(BOUT_SCORE_DESC)
		val take = min(maxBouts, scored.size)
		val out = IntArray(take)
		for (i in 0 until take) out[i] = scored[i].id
		out.sort()
		return out
	}

	/**
	 * Compute local IRLS posterior 1-sigma uncertainty (cm) on `y_floor` from a symmetric
	 * free-floor Hessian matrix `hSym` (`nParams x nParams` row-major), matching the
	 * Jacobi-preconditioned eigendecomposition pseudoinverse in `_compute_local_sigma_floor_cm`.
	 */
	internal fun computeLocalSigmaFloorCm(
		hSym: DoubleArray,
		nParams: Int,
		ifl: Int,
	): Double {
		if (nParams <= 0 || ifl !in 0 until nParams || hSym.size < nParams * nParams) {
			return 0.0
		}
		val nn = nParams * nParams
		val invD = DoubleArray(nParams)
		for (i in 0 until nParams) {
			val diag = hSym[i * nParams + i]
			val d = sqrt(max(diag, 1e-18))
			invD[i] = 1.0 / d
		}
		val hPre = DoubleArray(nn)
		for (i in 0 until nParams) {
			val rowOff = i * nParams
			val idI = invD[i]
			for (j in i until nParams) {
				val sym = 0.5 * (hSym[rowOff + j] + hSym[j * nParams + i])
				val v = sym * idI * invD[j]
				hPre[rowOff + j] = v
				hPre[j * nParams + i] = v
			}
		}
		val eigs = DoubleArray(nParams)
		val work = DoubleArray(nn)
		val vecs = DoubleArray(nn)
		if (!IkMath.cyclicJacobiSymmetric(nParams, hPre, 0, eigs, work, vecs, ascending = true, maxSweeps = 30)) {
			return 0.0
		}
		var maxAbsEig = 0.0
		for (k in 0 until nParams) {
			val ae = abs(eigs[k])
			if (ae > maxAbsEig) maxAbsEig = ae
		}
		val tol = max(1e-8, 1e-10 * maxAbsEig)
		var quad = 0.0
		val flRowOff = ifl * nParams
		for (k in 0 until nParams) {
			val lam = eigs[k]
			if (lam > tol) {
				val e = vecs[flRowOff + k]
				quad += (e * e) / max(lam, tol)
			}
		}
		val varFl = quad * invD[ifl] * invD[ifl]
		if (!varFl.isFinite() || varFl < 0.0) return 0.0
		return sqrt(varFl) * 100.0
	}

	/**
	 * Convenience overload summing `hData + hPrior` projected onto free (unpinned) columns
	 * of a free-floor [CalibV34BodyHessian], matching `floor_sensitivity.py`.
	 * Returns `Double.NaN` if `y_floor` is missing or pinned.
	 */
	internal fun computeLocalSigmaFloorCm(bodyHessian: CalibV34BodyHessian): Double {
		val n = bodyHessian.nParams
		val ifl = bodyHessian.yFloorIdx
		if (n <= 0 || ifl !in 0 until n) return Double.NaN
		val nn = n * n
		if (bodyHessian.hData.size < nn || bodyHessian.hPrior.size < nn) return Double.NaN
		val mask = bodyHessian.pinnedMask
		if (mask.size != n) {
			val hSym = DoubleArray(nn)
			for (i in 0 until nn) {
				hSym[i] = bodyHessian.hData[i] + bodyHessian.hPrior[i]
			}
			return computeLocalSigmaFloorCm(hSym, n, ifl)
		}
		if (mask[ifl]) return Double.NaN
		var nFree = 0
		for (j in 0 until n) {
			if (!mask[j]) nFree++
		}
		if (nFree == 0) return Double.NaN
		val freeCols = IntArray(nFree)
		var flLi = -1
		var p = 0
		for (j in 0 until n) {
			if (!mask[j]) {
				if (j == ifl) flLi = p
				freeCols[p++] = j
			}
		}
		if (flLi < 0) return Double.NaN
		val hFree = DoubleArray(nFree * nFree)
		for (a in 0 until nFree) {
			val srcRow = freeCols[a] * n
			val dstRow = a * nFree
			for (b in 0 until nFree) {
				val jb = freeCols[b]
				hFree[dstRow + b] = bodyHessian.hData[srcRow + jb] + bodyHessian.hPrior[srcRow + jb]
			}
		}
		return computeLocalSigmaFloorCm(hFree, nFree, flLi)
	}

	/**
	 * Conservative diagonal lower-bound on `sigma_floor_cm` derived directly from R8 exported
	 * `R3_FLOOR_L` / `R3_FLOOR_R` residuals when a full free-floor Hessian is not supplied.
	 *
	 * Because marginal variance is always >= conditional diagonal variance `1 / H[ifl, ifl]`,
	 * any trigger from this bound guarantees the full marginal sigma would also trigger.
	 */
	internal fun computeLocalSigmaFloorFromR3Cm(
		precond: CalibV34PrecondResult,
		r8Out: CalibV34BodyResult,
	): Double {
		val chL = r8Out.channelResiduals["R3_FLOOR_L"]
		val chR = r8Out.channelResiduals["R3_FLOOR_R"]
		if (chL == null && chR == null) return Double.NaN
		val hasWaist = precond.sensors.getOrNull(S_WAIST)?.present == true
		val baseR3 = if (hasWaist) 0.013 else 0.015
		val baseR3Sq = baseR3 * baseR3
		val tauLag = 0.012
		val c2 = CAUCHY_F_SCALE * CAUCHY_F_SCALE
		val head = precond.sensors.getOrNull(S_HEAD)

		var info = 0.0
		info += accumR3FloorInfo(chL, head, baseR3Sq, tauLag, c2)
		info += accumR3FloorInfo(chR, head, baseR3Sq, tauLag, c2)
		if (!info.isFinite() || info <= 1e-12) return Double.NaN
		return 100.0 / sqrt(info)
	}

	private fun accumR3FloorInfo(
		ch: CalibV34ChannelResidual?,
		head: CalibV34PrecondSensor?,
		baseR3Sq: Double,
		tauLag: Double,
		c2: Double,
	): Double {
		if (ch == null || ch.nSamples <= 0) return 0.0
		var info = 0.0
		val m = ch.nSamples
		val nGrid = head?.nGrid ?: 0
		val inv2Dt = 0.5 / DT_GRID
		for (k in 0 until m) {
			val w = ch.weight[k].toDouble()
			if (!w.isFinite() || w <= 0.0) continue
			val rRaw = ch.res[k].toDouble()
			if (!rRaw.isFinite()) continue
			val r2Full = w * rRaw * rRaw
			val wIrls = 1.0 / (1.0 + r2Full / c2)
			var vy = 0.0
			if (head != null && head.present && k < ch.timeIdx.size) {
				val g = ch.timeIdx[k]
				if (g > 0 && g + 1 < nGrid && hasFlag(head.flags, g - 1, FLAG_CHUNK_OK) && hasFlag(head.flags, g + 1, FLAG_CHUNK_OK)) {
					val y0 = head.vy[g - 1].toDouble()
					val y1 = head.vy[g + 1].toDouble()
					if (y0.isFinite() && y1.isFinite()) vy = (y1 - y0) * inv2Dt
				}
			}
			val sigmaSq = baseR3Sq + (tauLag * vy) * (tauLag * vy)
			info += (wIrls * w) / sigmaSq
		}
		return info
	}

	/**
	 * Run the 3-part unbiased physical floor-uncertainty guard on an FTS R8 result.
	 *
	 * Preserves `FLOOR_HEIGHT_SUSPECT` and its `suggestedFloorOffsetM` when `|rawYFloor| >= 7.5 cm`;
	 * only challenges a prospective `FLOOR_OK` latch. Sets `suggestedFloorOffsetM = null` when
	 * `FLOOR_UNCERTAIN` or `FLOOR_MOVEMENT_DISAGREEMENT` triggers.
	 */
	fun checkFloorMovements(
		precond: CalibV34PrecondResult,
		r8Out: CalibV34BodyResult,
		r10Out: CalibV34RejectResult?,
		regimes: CalibV34RegimesResult? = null,
		balance: CalibV34BalanceResult? = null,
		polarity: CalibV34PolarityResult? = null,
		coarse: CalibV34CoarseResult? = null,
		bodyBand: CalibV34BandCopy? = null,
		config: CalibV34Config? = null,
		resolveFloorAtSegmentMask: ((CalibV34SegmentMask) -> Double)? = null,
		bodyHessian: CalibV34BodyHessian? = null,
	): CalibV34FloorSensitivity {
		val limitM = FLOOR_WARN_THRESH_M
		val limitCm = limitM * 100.0
		val yFloorHintM = config?.yFloorHintM ?: 0.0
		val rawYFloorM = r8Out.rawYFloorM
		val rawYFloorCm = rawYFloorM * 100.0
		val relYFloorM = rawYFloorM - yFloorHintM
		val relYFloorCm = relYFloorM * 100.0

		// Skip non-FTS, LOCKED_AM, and lying-only clips, preserving existing R8 floor metadata.
		if (r8Out.mode != "fts" || r8Out.floorStatus == "LOCKED_AM" || r8Out.lyingOnlyClip) {
			return CalibV34FloorSensitivity(
				checked = false,
				rawYFloorCm = rawYFloorCm,
				floorStatus = r8Out.floorStatus,
				floorHeightWarning = r8Out.floorHeightWarning,
				suggestedFloorOffsetM = r8Out.suggestedFloorOffsetM,
			)
		}

		// Preserve existing non-OK floor status (e.g. FLOOR_HEIGHT_SUSPECT).
		if (r8Out.floorStatus != "FLOOR_OK") {
			return CalibV34FloorSensitivity(
				checked = false,
				rawYFloorCm = rawYFloorCm,
				floorStatus = r8Out.floorStatus,
				floorHeightWarning = r8Out.floorHeightWarning,
				suggestedFloorOffsetM = r8Out.suggestedFloorOffsetM,
			)
		}

		// Post-R10 promotion: R10 masking shifted a borderline clip from < limit to >= limit.
		if (abs(relYFloorCm) >= limitCm) {
			return CalibV34FloorSensitivity(
				checked = false,
				rawYFloorCm = rawYFloorCm,
				floorStatus = "FLOOR_HEIGHT_SUSPECT",
				floorHeightWarning = true,
				suggestedFloorOffsetM = relYFloorM,
				part2Checked = false,
				part3Checked = false,
			)
		}

		// Part 1: Local posterior/profile uncertainty sigma_floor_cm around raw_y_floor.
		val sigmaFloorCm = if (bodyHessian != null && !bodyHessian.lockCalBones && bodyHessian.yFloorIdx in 0 until bodyHessian.nParams) {
			computeLocalSigmaFloorCm(bodyHessian)
		} else {
			computeLocalSigmaFloorFromR3Cm(precond, r8Out)
		}
		val part1Checked = sigmaFloorCm.isFinite()
		val part1Trigger = part1Checked && (abs(relYFloorCm) + SIGMA_FLOOR_MULT * sigmaFloorCm >= limitCm)

		val baseMask = r10Out?.segmentMask ?: CalibV34SegmentMask()
		val dtS = max(balance?.dtS ?: DT_GRID, 1e-4)

		// Shared lower-body frame subset and weights for Parts 2 and 3.
		val lower = if (regimes != null && resolveFloorAtSegmentMask != null) {
			buildLowerFloorSubset(precond, regimes, balance, r8Out, baseMask)
		} else {
			null
		}

		// Part 2: Descent-vs-return floor spread dr_spread_cm.
		val part2Checked = lower != null && resolveFloorAtSegmentMask != null
		var drSpreadCm = Double.NaN
		var part2Trigger = false
		if (part2Checked && lower != null && resolveFloorAtSegmentMask != null) {
			drSpreadCm = evalDescentReturnSpreadCm(precond, lower, baseMask, dtS, resolveFloorAtSegmentMask)
			part2Trigger = drSpreadCm.isFinite() &&
				(drSpreadCm >= DR_SPREAD_MIN_CM) &&
				(abs(relYFloorCm) + 0.5 * drSpreadCm >= limitCm)
		}

		// Part 3: Leave-one-bout-out (LOO) capped at top-6 deepest / highest-weight bouts.
		val part3Checked = lower != null && regimes != null && r10Out != null && resolveFloorAtSegmentMask != null
		var looMaxAbsFloorCm = Double.NaN
		var part3Trigger = false
		if (part3Checked && lower != null && regimes != null && r10Out != null && resolveFloorAtSegmentMask != null) {
			val looRes = evalLooBouts(precond, regimes, lower, baseMask, limitM, yFloorHintM, resolveFloorAtSegmentMask)
			looMaxAbsFloorCm = looRes.maxAbsFloorCm
			part3Trigger = looRes.triggered
		}

		val evaluated = part1Checked && part2Checked && part3Checked
		val uncertainTriggered = part1Trigger || part2Trigger
		val looTriggered = part3Trigger

		val floorStatus: String
		val floorHeightWarning: Boolean
		val suggestedFloorOffsetM: Double?
		when {
			looTriggered -> {
				floorStatus = "FLOOR_MOVEMENT_DISAGREEMENT"
				floorHeightWarning = true
				suggestedFloorOffsetM = null
			}

			uncertainTriggered -> {
				floorStatus = "FLOOR_UNCERTAIN"
				floorHeightWarning = true
				suggestedFloorOffsetM = null
			}

			else -> {
				floorStatus = "FLOOR_OK"
				floorHeightWarning = false
				suggestedFloorOffsetM = r8Out.suggestedFloorOffsetM
			}
		}

		return CalibV34FloorSensitivity(
			checked = evaluated,
			rawYFloorCm = rawYFloorCm,
			sigmaFloorCm = sigmaFloorCm,
			drSpreadCm = drSpreadCm,
			looMaxAbsFloorCm = looMaxAbsFloorCm,
			looTriggered = looTriggered,
			uncertainTriggered = uncertainTriggered,
			floorStatus = floorStatus,
			floorHeightWarning = floorHeightWarning,
			suggestedFloorOffsetM = suggestedFloorOffsetM,
			part2Checked = part2Checked,
			part3Checked = part3Checked,
		)
	}

	private class LowerSubset(
		val idxL: IntArray,
		val drop: FloatArray,
		val wL: FloatArray,
		val minPlanted: FloatArray,
		val epOk: BooleanArray,
		val legClean: BooleanArray,
	)

	private fun buildLowerFloorSubset(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		balance: CalibV34BalanceResult?,
		r8Out: CalibV34BodyResult,
		baseMask: CalibV34SegmentMask,
	): LowerSubset? {
		val n = precond.nGrid
		if (n <= 0 || regimes.dropFrac.size < n || regimes.plantedLW.size < n || regimes.plantedRW.size < n) {
			return null
		}
		val chL = r8Out.channelResiduals["R3_FLOOR_L"]
		val chR = r8Out.channelResiduals["R3_FLOOR_R"]
		val idxL: IntArray
		val wL: FloatArray
		if (chL != null && chL.nSamples > 0) {
			val m = chL.nSamples
			idxL = chL.timeIdx
			wL = FloatArray(m)
			for (k in 0 until m) {
				val wl = chL.weight[k].toDouble()
				val wr = if (chR != null && k < chR.nSamples && chR.timeIdx[k] == idxL[k]) {
					chR.weight[k].toDouble()
				} else {
					0.0
				}
				val wlOk = if (wl.isFinite() && wl > 0.0) wl else 0.0
				val wrOk = if (wr.isFinite() && wr > 0.0) wr else 0.0
				wL[k] = (wlOk + wrOk).toFloat()
			}
		} else {
			val subLowerBal = balance?.subsystems?.getOrNull(SUBSYS_LOWER)?.wBal
			val hasSubW = subLowerBal != null && subLowerBal.size >= n
			var count = 0
			for (g in 0 until n) {
				val wBal = if (hasSubW) subLowerBal!![g] else 1f
				if (wBal.isFinite() && wBal > 0f && min(regimes.plantedLW[g], regimes.plantedRW[g]) > DR_SUPP_MIN) {
					count++
				}
			}
			if (count == 0) return null
			idxL = IntArray(count)
			wL = FloatArray(count)
			var c = 0
			for (g in 0 until n) {
				val wBal = if (hasSubW) subLowerBal!![g] else 1f
				val mp = min(regimes.plantedLW[g], regimes.plantedRW[g])
				if (wBal.isFinite() && wBal > 0f && mp > DR_SUPP_MIN) {
					idxL[c] = g
					wL[c] = wBal
					c++
				}
			}
		}
		val m = idxL.size
		val drop = FloatArray(m)
		val minPlanted = FloatArray(m)
		val epOk = BooleanArray(m)
		val legClean = BooleanArray(m)
		val hasNonSeated = regimes.nonSeatedW.size >= n
		for (k in 0 until m) {
			val g = idxL[k]
			if (g in 0 until n) {
				drop[k] = regimes.dropFrac[g]
				minPlanted[k] = min(regimes.plantedLW[g], regimes.plantedRW[g])
				if (hasNonSeated) {
					val ns = regimes.nonSeatedW[g].toDouble().coerceIn(0.0, 1.0)
					val pwL = regimes.plantedLW[g].toDouble().coerceIn(0.0, 1.0) * ns
					val pwR = regimes.plantedRW[g].toDouble().coerceIn(0.0, 1.0) * ns
					epOk[k] = (pwL > DR_SUPP_MIN) && (pwR > DR_SUPP_MIN)
				}
				legClean[k] = segOk(baseMask, "LEG_L", g) &&
					segOk(baseMask, "LEG_R", g) &&
					segOk(baseMask, "L_TH", g) &&
					segOk(baseMask, "R_TH", g) &&
					segOk(baseMask, "L_SH", g) &&
					segOk(baseMask, "R_SH", g)
			} else {
				drop[k] = Float.NaN
			}
		}
		return LowerSubset(idxL, drop, wL, minPlanted, epOk, legClean)
	}

	private fun evalDescentReturnSpreadCm(
		precond: CalibV34PrecondResult,
		lower: LowerSubset,
		baseMask: CalibV34SegmentMask,
		dtS: Double,
		resolveFloor: (CalibV34SegmentMask) -> Double,
	): Double {
		val m = lower.idxL.size
		if (m < 5) return 0.0
		val head = precond.sensors.getOrNull(S_HEAD) ?: return 0.0
		if (!head.present || head.nGrid < precond.nGrid) return 0.0

		val vy = computeHmdVyOnSubset(head, lower.idxL, dtS)
		val n = precond.nGrid
		val omitUp = BooleanArray(n)
		val omitDn = BooleanArray(n)
		var anyUp = false
		var anyDn = false
		var keepUpCnt = 0
		var keepDnCnt = 0

		for (k in 0 until m) {
			val g = lower.idxL[k]
			val d = lower.drop[k].toDouble()
			val v = vy[k].toDouble()
			val supp = lower.minPlanted[k] > DR_SUPP_MIN && lower.epOk[k] && lower.legClean[k]
			val isDn = supp && d.isFinite() && d >= DR_DROP_MIN && v.isFinite() && v < -DR_VY_THRESH_MPS
			val isUp = supp && d.isFinite() && d >= DR_DROP_MIN && v.isFinite() && v > DR_VY_THRESH_MPS
			if (isUp) {
				omitUp[g] = true
				anyUp = true
			}
			if (isDn) {
				omitDn[g] = true
				anyDn = true
			}
			if (lower.wL[k] > 0f) {
				if (!isUp) keepUpCnt++
				if (!isDn) keepDnCnt++
			}
		}
		if (!anyUp || !anyDn || keepUpCnt < MIN_KEEP_FRAMES || keepDnCnt < MIN_KEEP_FRAMES) {
			return 0.0
		}

		val maskOmitUp = buildOmittedMask(baseMask, n, omitUp, DR_MASK_KEYS, maskAllExisting = false)
		val maskOmitDn = buildOmittedMask(baseMask, n, omitDn, DR_MASK_KEYS, maskAllExisting = false)
		val flUpCm = resolveFloor(maskOmitUp) * 100.0
		val flDnCm = resolveFloor(maskOmitDn) * 100.0
		if (!flUpCm.isFinite() || !flDnCm.isFinite()) return 0.0
		return abs(flDnCm - flUpCm)
	}

	private fun computeHmdVyOnSubset(
		head: CalibV34PrecondSensor,
		idxL: IntArray,
		dtS: Double,
	): FloatArray {
		val m = idxL.size
		val vy = FloatArray(m) { Float.NaN }
		val sigma = max(1.0, 0.06 / dtS)
		val radius = max(1, ceil(4.0 * sigma).toInt())
		val kernel = buildGaussianKernel(sigma, radius)
		val ySm = FloatArray(m)
		val maxGap = 2.5 * dtS
		val pY = head.vy
		val n = head.nGrid

		var runS = 0
		while (runS < m) {
			val g0 = idxL[runS]
			if (g0 !in 0 until n || !pY[g0].isFinite()) {
				runS++
				continue
			}
			var runE = runS + 1
			while (runE < m) {
				val gCur = idxL[runE]
				val gPrev = idxL[runE - 1]
				val dtGap = (gCur - gPrev) * DT_GRID
				if (gCur !in 0 until n || !pY[gCur].isFinite() || dtGap <= 1e-6 || dtGap > maxGap) break
				runE++
			}
			val len = runE - runS
			if (len >= 3) {
				gaussianSmoothSubsetRun(pY, idxL, runS, len, kernel, radius, ySm)
				computeGradientRun(ySm, idxL, runS, len, vy)
			}
			runS = runE
		}
		return vy
	}

	private fun buildGaussianKernel(sigma: Double, radius: Int): DoubleArray {
		val kLen = 2 * radius + 1
		val kernel = DoubleArray(kLen)
		val inv2S2 = 0.5 / (sigma * sigma)
		var sum = 0.0
		for (d in -radius..radius) {
			val v = exp(-d * d * inv2S2)
			kernel[d + radius] = v
			sum += v
		}
		val invSum = 1.0 / sum
		for (i in 0 until kLen) kernel[i] *= invSum
		return kernel
	}

	private fun gaussianSmoothSubsetRun(
		srcGrid: FloatArray,
		idxL: IntArray,
		runS: Int,
		len: Int,
		kernel: DoubleArray,
		radius: Int,
		dst: FloatArray,
	) {
		for (j in 0 until len) {
			var acc = 0.0
			for (d in -radius..radius) {
				val rIdx = reflectIdx(j + d, len)
				acc += srcGrid[idxL[runS + rIdx]].toDouble() * kernel[d + radius]
			}
			dst[runS + j] = acc.toFloat()
		}
	}

	private fun computeGradientRun(
		ySm: FloatArray,
		idxL: IntArray,
		runS: Int,
		len: Int,
		vyOut: FloatArray,
	) {
		val dt0 = (idxL[runS + 1] - idxL[runS]) * DT_GRID
		vyOut[runS] = ((ySm[runS + 1].toDouble() - ySm[runS].toDouble()) / dt0).toFloat()
		for (j in 1 until len - 1) {
			val hs = (idxL[runS + j] - idxL[runS + j - 1]) * DT_GRID
			val hd = (idxL[runS + j + 1] - idxL[runS + j]) * DT_GRID
			val f0 = ySm[runS + j - 1].toDouble()
			val f1 = ySm[runS + j].toDouble()
			val f2 = ySm[runS + j + 1].toDouble()
			val g = (hs * hs * f2 + (hd * hd - hs * hs) * f1 - hd * hd * f0) / (hs * hd * (hs + hd))
			vyOut[runS + j] = g.toFloat()
		}
		val last = runS + len - 1
		val dtLast = (idxL[last] - idxL[last - 1]) * DT_GRID
		vyOut[last] = ((ySm[last].toDouble() - ySm[last - 1].toDouble()) / dtLast).toFloat()
	}

	private fun reflectIdx(idx: Int, len: Int): Int {
		if (len <= 1) return 0
		val period = 2 * len
		var r = idx % period
		if (r < 0) r += period
		return if (r < len) r else period - 1 - r
	}

	private class LooOutcome(val maxAbsFloorCm: Double, val triggered: Boolean)

	private fun evalLooBouts(
		precond: CalibV34PrecondResult,
		regimes: CalibV34RegimesResult,
		lower: LowerSubset,
		baseMask: CalibV34SegmentMask,
		limitM: Double,
		yFloorHintM: Double,
		resolveFloor: (CalibV34SegmentMask) -> Double,
	): LooOutcome {
		val m = lower.idxL.size
		if (m == 0) return LooOutcome(Double.NaN, false)
		val boundaries = CalibV34SlipReject.buildMotionAwareBouts(precond, regimes)
		val groupL = IntArray(m)
		val observed = BooleanArray(m)
		val seen = HashSet<Int>()
		for (k in 0 until m) {
			val b = assignBoutRight(lower.idxL[k] * DT_GRID, boundaries)
			groupL[k] = b
			val d = lower.drop[k].toDouble()
			if (d.isFinite() && d >= PROTECT_DROP_FRAC && lower.epOk[k] && lower.legClean[k]) {
				observed[k] = true
				seen.add(b)
			}
		}
		if (seen.size < 2) return LooOutcome(Double.NaN, false)
		val allCands = IntArray(seen.size)
		var ci = 0
		for (b in seen) allCands[ci++] = b
		allCands.sort()

		val evalBouts = selectTopLooBouts(allCands, observed, groupL, lower.drop, lower.wL, MAX_LOO_BOUTS)
		val n = precond.nGrid
		val omitFrame = BooleanArray(n)
		var maxAbsCm = 0.0
		var triggered = false

		for (omit in evalBouts) {
			for (i in 0 until n) {
				omitFrame[i] = assignBoutRight(i * DT_GRID, boundaries) == omit
			}
			val maskOmit = buildOmittedMask(baseMask, n, omitFrame, LOO_MASK_KEYS, maskAllExisting = true)
			val flM = resolveFloor(maskOmit)
			if (!flM.isFinite()) {
				triggered = true
				maxAbsCm = Double.POSITIVE_INFINITY
			} else {
				val relFlM = flM - yFloorHintM
				val absCm = abs(relFlM * 100.0)
				if (absCm > maxAbsCm) maxAbsCm = absCm
				if (abs(relFlM) >= limitM) triggered = true
			}
		}
		return LooOutcome(maxAbsCm, triggered)
	}

	private fun buildOmittedMask(
		baseMask: CalibV34SegmentMask,
		n: Int,
		omitFrame: BooleanArray,
		keysToApply: Array<String>,
		maskAllExisting: Boolean,
	): CalibV34SegmentMask {
		val out = LinkedHashMap<String, BooleanArray>(baseMask.masks.size + keysToApply.size)
		for ((k, arr) in baseMask.masks) {
			if (maskAllExisting && arr.size == n) {
				val copy = arr.copyOf()
				for (i in 0 until n) {
					if (omitFrame[i]) copy[i] = false
				}
				out[k] = copy
			} else {
				out[k] = arr
			}
		}
		for (k in keysToApply) {
			val existing = out[k]
			if (existing != null) {
				if (!maskAllExisting && existing.size == n) {
					val copy = existing.copyOf()
					for (i in 0 until n) {
						if (omitFrame[i]) copy[i] = false
					}
					out[k] = copy
				}
			} else {
				val arr = BooleanArray(n)
				for (i in 0 until n) arr[i] = !omitFrame[i]
				out[k] = arr
			}
		}
		return CalibV34SegmentMask(out)
	}

	private fun segOk(mask: CalibV34SegmentMask, key: String, g: Int): Boolean {
		val arr = mask.get(key) ?: return true
		return g !in arr.indices || arr[g]
	}

	/** Matches `np.searchsorted(boundaries, t_s, side="right")`. */
	private fun assignBoutRight(tS: Double, boundaries: DoubleArray): Int {
		var lo = 0
		var hi = boundaries.size
		while (lo < hi) {
			val mid = (lo + hi) ushr 1
			if (boundaries[mid] <= tS) lo = mid + 1 else hi = mid
		}
		return lo
	}
}

package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.Arena
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.ResetType
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.asin
import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.ln
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

// -------------------------------------------------------------------------
// Spatial 9x9 S^1 Factor Graph, Edge Streaming, Fix A & Fix B
// -------------------------------------------------------------------------

internal fun BackgroundReferenceEstimator.markHipWindowRmsGate(a: Arena, segOff: Int, segSeq0: Long, nCache: Int, mOff: Int, mLen: Int) {
	val t0Abs = a.ringTSec[ringIdx(segSeq0)]
	for (lm in 0 until mLen) {
		if ((lm and 7) == 0 && checkAbortActiveNow()) return
		val gm = mOff + lm
		val tc = a.gridTG[gm]
		var nWin = 0
		var nUp = 0
		var nSit = 0
		var nKneel = 0
		var nLie = 0
		var sumA2 = 0.0
		var sumAy2 = 0.0
		var sumAxz2 = 0.0
		var j = findCacheStartIdx(a, segSeq0, nCache, t0Abs, tc - BackgroundReferenceEstimator.WIN_HALF_S)
		while (j < nCache) {
			if ((j and 63) == 0 && checkAbortActive()) return
			val i50 = j shl 1
			val tr = a.ringTSec[ringIdx(segSeq0 + i50)] - t0Abs
			if (tr > tc + BackgroundReferenceEstimator.WIN_HALF_S) break
			val fl = a.segFlags[segOff + i50].toInt()
			nWin++
			if ((fl and BackgroundReferenceEstimator.SFLAG_SIT) != 0) nSit++
			if ((fl and BackgroundReferenceEstimator.SFLAG_KNEEL) != 0) nKneel++
			if ((fl and BackgroundReferenceEstimator.SFLAG_LIE) != 0) nLie++
			if ((fl and BackgroundReferenceEstimator.SFLAG_UPRIGHT_ACT) != 0) {
				nUp++
				val bOff = j * 12
				val ax = a.trkBufA[bOff + 0].toDouble()
				val ay = a.trkBufA[bOff + 1].toDouble()
				val az = a.trkBufA[bOff + 2].toDouble()
				val axz2 = ax * ax + az * az
				sumAxz2 += axz2
				sumAy2 += ay * ay
				sumA2 += axz2 + ay * ay
			}
			j++
		}
		val dOff = gm * BackgroundReferenceEstimator.GRID_DIAG32_STRIDE
		val invN = if (nWin > 0) 1.0f / nWin.toFloat() else 0.0f
		a.gridDiag32[dOff + BackgroundReferenceEstimator.GD_UP_F] = nUp * invN
		a.gridDiag32[dOff + BackgroundReferenceEstimator.GD_SIT_F] = nSit * invN
		a.gridDiag32[dOff + BackgroundReferenceEstimator.GD_KNEEL_F] = nKneel * invN
		a.gridDiag32[dOff + BackgroundReferenceEstimator.GD_LIE_F] = nLie * invN
		var pass = 0
		if (nWin >= 5 && nUp >= 6 && (nUp * invN) >= 0.45f) {
			val acRms = sqrt(sumA2 / nUp)
			val ayRms = sqrt(sumAy2 / nUp)
			val axzRms = sqrt(sumAxz2 / nUp)
			if (acRms in 0.16..2.40 && ayRms <= 2.0 * max(axzRms, 0.05)) {
				pass = 1
			}
		}
		a.gridByte[gm * BackgroundReferenceEstimator.GRID_BYTE_STRIDE + BackgroundReferenceEstimator.GB_HIP_OK] = pass.toByte()
	}
}

internal fun BackgroundReferenceEstimator.extractEdgeWindowObsFromCache(
	a: Arena,
	edgeIdx: Int,
	segOff: Int,
	segSeq0: Long,
	nCache: Int,
	mOff: Int,
	mLen: Int,
	uArr: DoubleArray,
	uOff: Int,
	applyCalDebias: Boolean,
	skipUnlockedBodyEdges: Boolean,
): Boolean {
	val u0 = uArr[uOff + 0]
	val u1 = uArr[uOff + 1]
	val u2 = uArr[uOff + 2]
	val u3 = uArr[uOff + 3]
	val u4 = uArr[uOff + 4]
	val u5 = uArr[uOff + 5]
	val t0Abs = a.ringTSec[ringIdx(segSeq0)]
	if (applyCalDebias && !a.calEdgeLocked[edgeIdx] && (skipUnlockedBodyEdges || edgeIdx == 6 || edgeIdx == 7)) {
		for (lm in 0 until mLen) {
			val oOff = (mOff + lm) * BackgroundReferenceEstimator.GRID_OBS_STRIDE
			a.gridObs[oOff + BackgroundReferenceEstimator.GOBS_DNET + edgeIdx] = 0.0
			a.gridObs[oOff + BackgroundReferenceEstimator.GOBS_INFE + edgeIdx] = 0.0
			a.gridObs[oOff + BackgroundReferenceEstimator.GOBS_RE + edgeIdx] = 0.0
		}
		return true
	}
	val calYaw = if (applyCalDebias && a.calEdgeLocked[edgeIdx]) a.calEdgeYaw[edgeIdx] else 0.0
	for (lm in 0 until mLen) {
		if (checkAbortActiveNow()) return false
		val gm = mOff + lm
		val oOff = gm * BackgroundReferenceEstimator.GRID_OBS_STRIDE
		if (a.gridByte[gm * BackgroundReferenceEstimator.GRID_BYTE_STRIDE + BackgroundReferenceEstimator.GB_HIP_OK].toInt() == 0) {
			a.gridObs[oOff + BackgroundReferenceEstimator.GOBS_DNET + edgeIdx] = 0.0
			a.gridObs[oOff + BackgroundReferenceEstimator.GOBS_INFE + edgeIdx] = 0.0
			a.gridObs[oOff + BackgroundReferenceEstimator.GOBS_RE + edgeIdx] = 0.0
			continue
		}
		val tc = a.gridTG[gm]
		var cnt = 0
		var j = findCacheStartIdx(a, segSeq0, nCache, t0Abs, tc - BackgroundReferenceEstimator.WIN_HALF_S)
		while (j < nCache && cnt < BackgroundReferenceEstimator.HUBER_CAP) {
			if ((j and 63) == 0 && checkAbortActive()) return false
			val i50 = j shl 1
			val tr = a.ringTSec[ringIdx(segSeq0 + i50)] - t0Abs
			if (tr > tc + BackgroundReferenceEstimator.WIN_HALF_S) break
			if ((a.segFlags[segOff + i50].toInt() and BackgroundReferenceEstimator.SFLAG_UPRIGHT_ACT) != 0) {
				val bOff = j * 12
				a.huberTx[cnt] = a.trkBufA[bOff + 0].toDouble() +
					a.trkBufA[bOff + 3] *
					u0 +
					a.trkBufA[bOff + 4] *
					u1 +
					a.trkBufA[bOff + 5] *
					u2
				a.huberTz[cnt] = a.trkBufA[bOff + 2].toDouble() +
					a.trkBufA[bOff + 9] *
					u0 +
					a.trkBufA[bOff + 10] *
					u1 +
					a.trkBufA[bOff + 11] *
					u2
				a.huberSx[cnt] = a.trkBufB[bOff + 0].toDouble() +
					a.trkBufB[bOff + 3] *
					u3 +
					a.trkBufB[bOff + 4] *
					u4 +
					a.trkBufB[bOff + 5] *
					u5
				a.huberSz[cnt] = a.trkBufB[bOff + 2].toDouble() +
					a.trkBufB[bOff + 9] *
					u3 +
					a.trkBufB[bOff + 10] *
					u4 +
					a.trkBufB[bOff + 11] *
					u5
				cnt++
			}
			j++
		}
		BackgroundReferenceEstimator.huber2dYawAlign3Out(
			a.huberTx, a.huberTz, a.huberSx, a.huberSz, cnt,
			a.huberActIdx, a.huberW, 0.5, 6, 0.25, 1.0, a.vec9A,
		)
		a.gridObs[oOff + BackgroundReferenceEstimator.GOBS_DNET + edgeIdx] = IkMath.wrapRad(a.vec9A[0] - calYaw)
		a.gridObs[oOff + BackgroundReferenceEstimator.GOBS_INFE + edgeIdx] = a.vec9A[1]
		a.gridObs[oOff + BackgroundReferenceEstimator.GOBS_RE + edgeIdx] = a.vec9A[2]
	}
	return true
}

internal fun BackgroundReferenceEstimator.extractChestWindowObsFromCache(
	a: Arena,
	segOff: Int,
	segSeq0: Long,
	nCache: Int,
	mOff: Int,
	mLen: Int,
	uCh3: DoubleArray,
	mode6T: Boolean,
): Boolean {
	val u0 = uCh3[0]
	val u1 = uCh3[1]
	val u2 = uCh3[2]
	val t0Abs = a.ringTSec[ringIdx(segSeq0)]
	for (lm in 0 until mLen) {
		if (checkAbortActiveNow()) return false
		val gm = mOff + lm
		val oOff = gm * BackgroundReferenceEstimator.GRID_OBS_STRIDE
		val bOff = gm * BackgroundReferenceEstimator.GRID_BYTE_STRIDE
		if (a.gridByte[bOff + BackgroundReferenceEstimator.GB_HIP_OK].toInt() == 0) {
			a.gridByte[bOff + BackgroundReferenceEstimator.GB_WIN_ACT] = 0
			a.gridObs[oOff + BackgroundReferenceEstimator.GOBS_DCH] = 0.0
			a.gridObs[oOff + BackgroundReferenceEstimator.GOBS_INFCH] = 0.0
			a.gridObs[oOff + BackgroundReferenceEstimator.GOBS_RCH] = 0.0
			continue
		}
		// Torso coherence gate across active {E0, E1, E8} with inf >= 20 (exclude E0/E1 on 6T)
		var torsoCnt = 0
		var torsoMinR = 1.0
		for (te in BackgroundReferenceEstimator.TORSO_CHECK_EDGES) {
			if (mode6T && (te == 0 || te == 1)) continue
			if (a.gridObs[oOff + BackgroundReferenceEstimator.GOBS_INFE + te] >= 20.0) {
				torsoCnt++
				torsoMinR = min(torsoMinR, a.gridObs[oOff + BackgroundReferenceEstimator.GOBS_RE + te])
			}
		}
		if (torsoCnt >= 2 && torsoMinR < 0.70) {
			a.gridByte[bOff + BackgroundReferenceEstimator.GB_WIN_ACT] = 0
			continue
		}
		a.gridByte[bOff + BackgroundReferenceEstimator.GB_WIN_ACT] = 1
		val tc = a.gridTG[gm]
		val jStart = findCacheStartIdx(a, segSeq0, nCache, t0Abs, tc - BackgroundReferenceEstimator.WIN_HALF_S)
		var cnt = 0
		var nv = 0
		var sv2 = 0.0
		var swh2 = 0.0
		var swc2 = 0.0
		var j = jStart
		while (j < nCache) {
			if ((j and 63) == 0 && checkAbortActive()) return false
			val i50 = j shl 1
			val tr = a.ringTSec[ringIdx(segSeq0 + i50)] - t0Abs
			if (tr > tc + BackgroundReferenceEstimator.WIN_HALF_S) break
			if ((a.segFlags[segOff + i50].toInt() and BackgroundReferenceEstimator.SFLAG_UPRIGHT_ACT) != 0 &&
				a.trkBufB[BackgroundReferenceEstimator.COM_WHMD_OFF + j] <= 180.0f
			) {
				nv++
				val vn = a.trkBufB[BackgroundReferenceEstimator.COM_VNECK_OFF + j].toDouble()
				val wh = a.trkBufB[BackgroundReferenceEstimator.COM_WHMD_OFF + j].toDouble() * BackgroundReferenceEstimator.DEG_TO_RAD
				val wc = a.trkBufB[BackgroundReferenceEstimator.COM_WCH_OFF + j].toDouble() * BackgroundReferenceEstimator.DEG_TO_RAD
				sv2 += vn * vn
				swh2 += wh * wh
				swc2 += wc * wc
				if (cnt < BackgroundReferenceEstimator.HUBER_CAP) {
					val cOff = j * 12
					a.huberTx[cnt] = a.hmdAhf[j * 3 + 0].toDouble()
					a.huberTz[cnt] = a.hmdAhf[j * 3 + 2].toDouble()
					a.huberSx[cnt] = a.trkBufA[cOff + 0].toDouble() +
						a.trkBufA[cOff + 3] *
						u0 +
						a.trkBufA[cOff + 4] *
						u1 +
						a.trkBufA[cOff + 5] *
						u2
					a.huberSz[cnt] = a.trkBufA[cOff + 2].toDouble() +
						a.trkBufA[cOff + 9] *
						u0 +
						a.trkBufA[cOff + 10] *
						u1 +
						a.trkBufA[cOff + 11] *
						u2
					cnt++
				}
			}
			j++
		}
		val jEnd = j
		var effD = 0.0
		var effI = 0.0
		var effR = 0.0
		if (cnt >= 5) {
			BackgroundReferenceEstimator.huber2dYawAlign3Out(
				a.huberTx, a.huberTz, a.huberSx, a.huberSz, cnt,
				a.huberActIdx, a.huberW, 0.5, 6, 0.25, 1.0, a.vec9A,
			)
			val dch = a.vec9A[0]
			val ich = a.vec9A[1]
			val rch = a.vec9A[2]
			// CoM [0.25, 0.90] Hz anchor fusion from trkBufB
			var cntC = 0
			for (jc in jStart until jEnd) {
				if ((jc and 63) == 0 && checkAbortActive()) return false
				val i50 = jc shl 1
				if ((a.segFlags[segOff + i50].toInt() and BackgroundReferenceEstimator.SFLAG_UPRIGHT_ACT) != 0 &&
					a.trkBufB[BackgroundReferenceEstimator.COM_WHMD_OFF + jc] <= 180.0f
				) {
					a.huberTx[cntC] = a.trkBufB[jc * 3 + 0].toDouble()
					a.huberTz[cntC] = a.trkBufB[jc * 3 + 2].toDouble()
					a.huberSx[cntC] = a.trkBufB[BackgroundReferenceEstimator.COM_ACH_OFF + jc * 3 + 0].toDouble()
					a.huberSz[cntC] = a.trkBufB[BackgroundReferenceEstimator.COM_ACH_OFF + jc * 3 + 2].toDouble()
					cntC++
					if (cntC >= BackgroundReferenceEstimator.HUBER_CAP) break
				}
			}
			BackgroundReferenceEstimator.huber2dYawAlign3Out(
				a.huberTx, a.huberTz, a.huberSx, a.huberSz, cntC,
				a.huberActIdx, a.huberW, 0.15, 6, 0.10, 1.0, a.vec9B,
			)
			val invNv: Double
			val vDen: Double
			val rho: Double
			if (nv > 0) {
				invNv = 1.0 / nv.toDouble()
				vDen = max(sqrt(sv2 * invNv), BackgroundReferenceEstimator.CH_VNECK_FLOOR_MS)
				val whRms = sqrt(swh2 * invNv)
				val wcRms = sqrt(swc2 * invNv)
				rho = (BackgroundReferenceEstimator.CH_LEV_ERR_HMD_M * whRms + BackgroundReferenceEstimator.CH_LEV_ERR_CHEST_M * wcRms) / vDen
			} else {
				invNv = 0.0
				vDen = BackgroundReferenceEstimator.CH_VNECK_FLOOR_MS
				rho = 1e9
			}
			val dcom = a.vec9B[0]
			val icom = a.vec9B[1]
			val rcom = a.vec9B[2]
			effD = dch
			effI = ich
			effR = rch
			if (icom >= 15.0 && rcom >= 0.90) {
				val rhoComR = rho / BackgroundReferenceEstimator.CH_COM_RHO_HALF
				val wl = (2.0 * icom) / (1.0 + rhoComR * rhoComR)
				val df = IkMath.wrapRad(dcom - dch)
				if (ich >= 0.5 * BackgroundReferenceEstimator.MIN_EDGE_INFO_BG) {
					val diffDeg = abs(IkMath.wrapDeg(df * BackgroundReferenceEstimator.RAD_TO_DEG))
					if (diffDeg <= 12.0) {
						effD = IkMath.wrapRad(dch + (wl / max(ich + wl, 1e-12)) * df)
						effI = ich + wl
					}
				} else if (rcom >= 0.94 && icom >= 25.0 && rho < BackgroundReferenceEstimator.CH_COM_SOLO_MAX_RHO) {
					effD = dcom
					effI = wl
					effR = rcom
				}
			}
			if (effI < 0.5 * BackgroundReferenceEstimator.MIN_EDGE_INFO_BG || effR < 0.72 || nv <= 0) {
				effI = 0.0
			} else {
				var ssin2 = 0.0
				for (jg in jStart until jEnd) {
					val i50 = jg shl 1
					if ((a.segFlags[segOff + i50].toInt() and BackgroundReferenceEstimator.SFLAG_UPRIGHT_ACT) != 0 &&
						a.trkBufB[BackgroundReferenceEstimator.COM_WHMD_OFF + jg] <= 180.0f
					) {
						val sg = sin(IkMath.wrapRad(a.trkBufB[BackgroundReferenceEstimator.COM_GAZE_OFF + jg].toDouble() - effD))
						ssin2 += sg * sg
					}
				}
				val sin2Gaze = ssin2 * invNv
				val rRatio = rho / BackgroundReferenceEstimator.CH_RHO_REF
				val sigRotDeg = BackgroundReferenceEstimator.CH_SIG_ROT_REF_DEG * (rRatio * rRatio * rRatio)
				val eta = (BackgroundReferenceEstimator.CH_TRANS_ETA_V_MS * (1.0 + BackgroundReferenceEstimator.CH_GAZE_COUPLE_GAIN * sin2Gaze)) / vDen
				val sigTransDeg = BackgroundReferenceEstimator.CH_SIG_TRANS_REF_DEG * (eta * eta)
				val sigSysSq = sigRotDeg * sigRotDeg + sigTransDeg * sigTransDeg
				val rf = max(0.15, (min(0.999, effR) - 0.50) / 0.50)
				effI = 1.0 / (1.0 / max(effI, 1e-6) + (rf * rf * sigSysSq) / 871.2)
			}
		}
		a.gridObs[oOff + BackgroundReferenceEstimator.GOBS_DCH] = effD
		a.gridObs[oOff + BackgroundReferenceEstimator.GOBS_INFCH] = effI
		a.gridObs[oOff + BackgroundReferenceEstimator.GOBS_RCH] = effR
	}
	return true
}

/**
 * Streams the 4 cache-reusing edge groups (11 tracker passes instead of 18!) to solve strap `u`
 * and populate `gridObs` for either Pass 0 (`passIdx == 0`) or Pass 1 (`passIdx == 1`).
 */
internal fun BackgroundReferenceEstimator.runEdgeGroupsForPass(
	a: Arena,
	segIdx: Int,
	passIdx: Int,
	usePrior: Boolean,
	accumExit: Boolean,
	applyCalForSeg: Boolean,
	recomputeCal: Boolean,
	mode6T: Boolean,
	hasLeftArm: Boolean,
	hasRightArm: Boolean,
	epoch: Long,
	paced: Boolean,
	startSeq: Long,
	inCurEp: Boolean = false,
	ycSlot: Int = -1,
): Int {
	val segOff = a.segStartIdx[segIdx]
	val segEnd = a.segEndIdx[segIdx]
	val nSeg = segEnd - segOff
	val nCache = (nSeg + 1) ushr 1
	val segSeq0 = startSeq + segOff
	val dtMed = a.segDtMed[segIdx]
	val mOff = a.segGridOff[segIdx]
	val mLen = a.segGridLen[segIdx]
	val durS = a.segTSess1[segIdx] - a.segTSess0[segIdx]
	val useAlign = (passIdx == 1)
	val uDst = if (passIdx == 0) a.uPass0 else a.uPass1
	val uChDst = if (passIdx == 0) a.uChPass0 else a.uChPass1
	val applyCal = (passIdx == 1 && applyCalForSeg)
	val doComputeCal = applyCal && recomputeCal
	val skipUnlockedBodyInCalWindow = doComputeCal && (durS <= BackgroundReferenceEstimator.CAL_WINDOW_MAX_S)
	val canUseFrzEp = inCurEp && snapHasFrozenOnlineU
	var exitFrames = 0
	var segTrkStatsMask = 0

	// Group 1: parent HIP=0 in trkBufA -> E0(0,1), E2(0,3), E3(0,4), E8(0,2)
	if (!streamTrackerToCache(a, segSeq0, nSeg, dtMed, 0, a.trkBufA, epoch, paced, startSeq)) return -1
	if (passIdx == 1 && (segTrkStatsMask and 1) == 0) {
		if (!accumulateTrackerQualityStatsForSeg(a, segOff, segSeq0, nSeg, nCache, dtMed, 0, a.trkBufA, epoch, paced, startSeq)) return -1
		segTrkStatsMask = segTrkStatsMask or 1
	}
	if (passIdx == 0) markHipWindowRmsGate(a, segOff, segSeq0, nCache, mOff, mLen)
	for (e in BackgroundReferenceEstimator.GROUP1_EDGES) {
		if (!isEdgeActiveForTopology(e, mode6T, hasLeftArm, hasRightArm)) {
			clearInactiveEdgeBuffers(a, e, passIdx, mOff, mLen, uDst)
			continue
		}
		val child = BackgroundReferenceEstimator.EDGE_CHILD[e]
		if (!streamTrackerToCache(a, segSeq0, nSeg, dtMed, child, a.trkBufB, epoch, paced, startSeq)) return -1
		if (passIdx == 1 && child < BackgroundReferenceEstimator.MOUNT_SLOTS && (segTrkStatsMask and (1 shl child)) == 0) {
			if (!accumulateTrackerQualityStatsForSeg(a, segOff, segSeq0, nSeg, nCache, dtMed, child, a.trkBufB, epoch, paced, startSeq)) return -1
			segTrkStatsMask = segTrkStatsMask or (1 shl child)
		}
		val useFrzCand = canUseFrzEp && ((snapFrozenOnlineLockedMask and (1 shl e)) != 0)
		val eig = solveEdgeStrapFromCache(
			a, e, segOff, segSeq0, nSeg, nCache, useAlign, mOff, mLen, usePrior,
			uDst, e * 6, if (passIdx == 1) a.gDataSeg else null, e * 36, if (passIdx == 1) a.rhsDataSeg else null, e * 6,
			useFrozenAnchor = useFrzCand,
		)
		if (eig < 0.0) return -1
		if (passIdx == 1) {
			a.segMinEig[e] = eig
			if (e < BackgroundReferenceEstimator.M4A_EDGE_COUNT && !accumulateEdgeRelRmsForSeg(a, e, segOff, segSeq0, nSeg, nCache, mOff, mLen)) return -1
			if (doComputeCal) computeCalEdgeYawFromCache(a, e, segOff, segSeq0, nSeg, nCache, durS, e * 6, computeEdgeOmYawCompDelta(e, ycSlot))
			if (accumExit) {
				val ef = accumulateExitingEdgeGram(a, e, segOff, segSeq0, nSeg, nCache, mOff, mLen, e * 6)
				if (ef < 0) return -1
				exitFrames += ef
			}
		}
		if (!extractEdgeWindowObsFromCache(a, e, segOff, segSeq0, nCache, mOff, mLen, uDst, e * 6, applyCal, skipUnlockedBodyInCalWindow)) return -1
	}

	// Group 2: E1(1,2) [skipped on 6T], then CHEST=2 in trkBufA -> E6(2,7), E7(2,8), CH->HMD
	if (!mode6T) {
		if (!streamTrackerToCache(a, segSeq0, nSeg, dtMed, 1, a.trkBufA, epoch, paced, startSeq)) return -1
		if (passIdx == 1 && (segTrkStatsMask and (1 shl 1)) == 0) {
			if (!accumulateTrackerQualityStatsForSeg(a, segOff, segSeq0, nSeg, nCache, dtMed, 1, a.trkBufA, epoch, paced, startSeq)) return -1
			segTrkStatsMask = segTrkStatsMask or (1 shl 1)
		}
		if (!streamTrackerToCache(a, segSeq0, nSeg, dtMed, 2, a.trkBufB, epoch, paced, startSeq)) return -1
		if (passIdx == 1 && (segTrkStatsMask and (1 shl 2)) == 0) {
			if (!accumulateTrackerQualityStatsForSeg(a, segOff, segSeq0, nSeg, nCache, dtMed, 2, a.trkBufB, epoch, paced, startSeq)) return -1
			segTrkStatsMask = segTrkStatsMask or (1 shl 2)
		}
		run {
			val e = 1
			val useFrzCand = canUseFrzEp && ((snapFrozenOnlineLockedMask and (1 shl e)) != 0)
			val eig = solveEdgeStrapFromCache(
				a, e, segOff, segSeq0, nSeg, nCache, useAlign, mOff, mLen, usePrior,
				uDst, e * 6, if (passIdx == 1) a.gDataSeg else null, e * 36, if (passIdx == 1) a.rhsDataSeg else null, e * 6,
				useFrozenAnchor = useFrzCand,
			)
			if (eig < 0.0) return -1
			if (passIdx == 1) {
				a.segMinEig[e] = eig
				if (!accumulateEdgeRelRmsForSeg(a, e, segOff, segSeq0, nSeg, nCache, mOff, mLen)) return -1
				if (doComputeCal) computeCalEdgeYawFromCache(a, e, segOff, segSeq0, nSeg, nCache, durS, e * 6, computeEdgeOmYawCompDelta(e, ycSlot))
				if (accumExit) {
					val ef = accumulateExitingEdgeGram(a, e, segOff, segSeq0, nSeg, nCache, mOff, mLen, e * 6)
					if (ef < 0) return -1
					exitFrames += ef
				}
			}
			if (!extractEdgeWindowObsFromCache(a, e, segOff, segSeq0, nCache, mOff, mLen, uDst, e * 6, applyCal, skipUnlockedBodyInCalWindow)) return -1
		}
		// Copy cached CHEST(2) from trkBufB into trkBufA (saves 1 full 12-ch filter pass!)
		System.arraycopy(a.trkBufB, 0, a.trkBufA, 0, nCache * 12)
	} else {
		clearInactiveEdgeBuffers(a, 1, passIdx, mOff, mLen, uDst)
		if (!streamTrackerToCache(a, segSeq0, nSeg, dtMed, 2, a.trkBufA, epoch, paced, startSeq)) return -1
		if (passIdx == 1 && (segTrkStatsMask and (1 shl 2)) == 0) {
			if (!accumulateTrackerQualityStatsForSeg(a, segOff, segSeq0, nSeg, nCache, dtMed, 2, a.trkBufA, epoch, paced, startSeq)) return -1
			segTrkStatsMask = segTrkStatsMask or (1 shl 2)
		}
	}
	for (e in BackgroundReferenceEstimator.GROUP2_CHEST_PARENT_EDGES) {
		if (!isEdgeActiveForTopology(e, mode6T, hasLeftArm, hasRightArm)) {
			clearInactiveEdgeBuffers(a, e, passIdx, mOff, mLen, uDst)
			continue
		}
		val child = BackgroundReferenceEstimator.EDGE_CHILD[e]
		if (!streamTrackerToCache(a, segSeq0, nSeg, dtMed, child, a.trkBufB, epoch, paced, startSeq)) return -1
		val useFrzCand = canUseFrzEp && ((snapFrozenOnlineLockedMask and (1 shl e)) != 0)
		val eig = solveEdgeStrapFromCache(
			a, e, segOff, segSeq0, nSeg, nCache, useAlign, mOff, mLen, usePrior,
			uDst, e * 6, if (passIdx == 1) a.gDataSeg else null, e * 36, if (passIdx == 1) a.rhsDataSeg else null, e * 6,
			useFrozenAnchor = useFrzCand,
		)
		if (eig < 0.0) return -1
		if (passIdx == 1) {
			a.segMinEig[e] = eig
			if (doComputeCal) computeCalEdgeYawFromCache(a, e, segOff, segSeq0, nSeg, nCache, durS, e * 6, computeEdgeOmYawCompDelta(e, ycSlot))
			if (accumExit) {
				val ef = accumulateExitingEdgeGram(a, e, segOff, segSeq0, nSeg, nCache, mOff, mLen, e * 6)
				if (ef < 0) return -1
				exitFrames += ef
			}
		}
		if (!extractEdgeWindowObsFromCache(a, e, segOff, segSeq0, nCache, mOff, mLen, uDst, e * 6, applyCal, skipUnlockedBodyInCalWindow)) return -1
	}
	// CHEST=2 is already hot in trkBufA -> solve CH->HMD right here!
	if (passIdx == 0 && !streamHmdToCache(a, segSeq0, nSeg, dtMed, epoch, paced, startSeq)) return -1
	if (!solveChestHeadUFromCache(a, segOff, segSeq0, nSeg, nCache, useAlign, mOff, mLen, uChDst)) return -1
	if (!streamComAndWhmdToBufB(a, segSeq0, nSeg, dtMed, uChDst, epoch, paced, startSeq)) return -1
	if (!extractChestWindowObsFromCache(a, segOff, segSeq0, nCache, mOff, mLen, uChDst, mode6T)) return -1

	// Group 3 & 4: legs E4(3,5) and E5(4,6)
	for (e in BackgroundReferenceEstimator.LEG_EDGES) {
		val pSlot = BackgroundReferenceEstimator.EDGE_PARENT[e]
		val cSlot = BackgroundReferenceEstimator.EDGE_CHILD[e]
		if (!streamTrackerToCache(a, segSeq0, nSeg, dtMed, pSlot, a.trkBufA, epoch, paced, startSeq)) return -1
		if (passIdx == 1 && pSlot < BackgroundReferenceEstimator.MOUNT_SLOTS && (segTrkStatsMask and (1 shl pSlot)) == 0) {
			if (!accumulateTrackerQualityStatsForSeg(a, segOff, segSeq0, nSeg, nCache, dtMed, pSlot, a.trkBufA, epoch, paced, startSeq)) return -1
			segTrkStatsMask = segTrkStatsMask or (1 shl pSlot)
		}
		if (!streamTrackerToCache(a, segSeq0, nSeg, dtMed, cSlot, a.trkBufB, epoch, paced, startSeq)) return -1
		if (passIdx == 1 && cSlot < BackgroundReferenceEstimator.MOUNT_SLOTS && (segTrkStatsMask and (1 shl cSlot)) == 0) {
			if (!accumulateTrackerQualityStatsForSeg(a, segOff, segSeq0, nSeg, nCache, dtMed, cSlot, a.trkBufB, epoch, paced, startSeq)) return -1
			segTrkStatsMask = segTrkStatsMask or (1 shl cSlot)
		}
		val useFrzCand = canUseFrzEp && ((snapFrozenOnlineLockedMask and (1 shl e)) != 0)
		val eig = solveEdgeStrapFromCache(
			a, e, segOff, segSeq0, nSeg, nCache, useAlign, mOff, mLen, usePrior,
			uDst, e * 6, if (passIdx == 1) a.gDataSeg else null, e * 36, if (passIdx == 1) a.rhsDataSeg else null, e * 6,
			useFrozenAnchor = useFrzCand,
		)
		if (eig < 0.0) return -1
		if (passIdx == 1) {
			a.segMinEig[e] = eig
			if (!accumulateEdgeRelRmsForSeg(a, e, segOff, segSeq0, nSeg, nCache, mOff, mLen)) return -1
			if (doComputeCal) computeCalEdgeYawFromCache(a, e, segOff, segSeq0, nSeg, nCache, durS, e * 6, computeEdgeOmYawCompDelta(e, ycSlot))
			if (accumExit) {
				val ef = accumulateExitingEdgeGram(a, e, segOff, segSeq0, nSeg, nCache, mOff, mLen, e * 6)
				if (ef < 0) return -1
				exitFrames += ef
			}
		}
		if (!extractEdgeWindowObsFromCache(a, e, segOff, segSeq0, nCache, mOff, mLen, uDst, e * 6, applyCal, skipUnlockedBodyInCalWindow)) return -1
	}
	return exitFrames
}

/**
 * Spatial 9x9 circular `S^1` factor graph at grid index [gm]:
 * Widest-Path Dijkstra spanning-tree init from CHEST(2) + 8-iter Cauchy-IRLS Gauss-Newton.
 * Stores `thetaLoc[9]` into `gridVec64`, exact 10 weights (`wCh + rw[0..8]`) into `gridLocW`,
 * and `obsLocal[9]` into `gridByte`.
 */
internal fun BackgroundReferenceEstimator.solveSpatialFactorGraph(
	a: Arena,
	gm: Int,
	calArmL: Boolean,
	calArmR: Boolean,
	mode6T: Boolean,
	hasLeftArm: Boolean,
	hasRightArm: Boolean,
) {
	val oOff = gm * BackgroundReferenceEstimator.GRID_OBS_STRIDE
	val wOff = gm * BackgroundReferenceEstimator.GRID_LOCW_STRIDE
	val vOff = gm * BackgroundReferenceEstimator.GRID_VEC64_STRIDE
	val bOff = gm * BackgroundReferenceEstimator.GRID_BYTE_STRIDE
	for (i in 0 until BackgroundReferenceEstimator.GRID_LOCW_STRIDE) a.gridLocW[wOff + i] = 0.0
	for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
		a.gridVec64[vOff + BackgroundReferenceEstimator.GV_THLOC + k] = 0.0
		a.gridByte[bOff + BackgroundReferenceEstimator.GB_OBSLOC + k] = 0
	}
	if (a.gridByte[bOff + BackgroundReferenceEstimator.GB_WIN_ACT].toInt() == 0) return

	val infCh = a.gridObs[oOff + BackgroundReferenceEstimator.GOBS_INFCH]
	val rCh = a.gridObs[oOff + BackgroundReferenceEstimator.GOBS_RCH]
	val dChNet = a.gridObs[oOff + BackgroundReferenceEstimator.GOBS_DCH]
	if (infCh <= 0.0 || rCh < 0.72) return

	val qCh = max(0.15, (min(0.999, rCh) - 0.50) / 0.50)
	val varCh = (
		(1.5 * BackgroundReferenceEstimator.DEG_TO_RAD) *
			(1.5 * BackgroundReferenceEstimator.DEG_TO_RAD) +
			(180.0 / max(infCh, 1e-4)) *
			(2.2 * BackgroundReferenceEstimator.DEG_TO_RAD) *
			(2.2 * BackgroundReferenceEstimator.DEG_TO_RAD)
		) /
		(qCh * qCh) *
		BackgroundReferenceEstimator.OVERLAP_DIV
	val wCh = 1.0 / varCh

	// Edge weights & eligibility
	for (e in 0 until BackgroundReferenceEstimator.NUM_EDGES_TOTAL) {
		a.vec9A[e] = 0.0 // wEdge
		if (!isEdgeActiveForTopology(e, mode6T, hasLeftArm, hasRightArm)) continue
		if ((e == 6 && !calArmL) || (e == 7 && !calArmR)) continue
		val ie = a.gridObs[oOff + BackgroundReferenceEstimator.GOBS_INFE + e]
		val re = a.gridObs[oOff + BackgroundReferenceEstimator.GOBS_RE + e]
		if (ie >= BackgroundReferenceEstimator.MIN_EDGE_INFO_BG && re >= 0.70) {
			val qr = max(0.10, (min(0.999, re) - 0.50) / 0.50)
			val varE = (
				(1.2 * BackgroundReferenceEstimator.DEG_TO_RAD) *
					(1.2 * BackgroundReferenceEstimator.DEG_TO_RAD) +
					(300.0 / max(ie, 1.0)) *
					(2.0 * BackgroundReferenceEstimator.DEG_TO_RAD) *
					(2.0 * BackgroundReferenceEstimator.DEG_TO_RAD)
				) /
				(qr * qr) *
				BackgroundReferenceEstimator.OVERLAP_DIV
			a.vec9A[e] = 1.0 / varE
		}
	}

	// 1. Widest-path Dijkstra spanning tree rooted at CHEST(2)
	val th = a.vec9B
	val bestBot = a.vec9C
	th.fill(0.0)
	bestBot.fill(0.0)
	var visitedMask = 0
	var nodeOkMask = 1 shl 2
	th[2] = dChNet
	bestBot[2] = infCh

	for (step in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
		var uBest = -1
		var vBest = 0.0
		for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
			if ((visitedMask and (1 shl k)) == 0 && bestBot[k] > vBest) {
				vBest = bestBot[k]
				uBest = k
			}
		}
		if (uBest < 0) break
		visitedMask = visitedMask or (1 shl uBest)
		for (e in 0 until BackgroundReferenceEstimator.NUM_EDGES_TOTAL) {
			if (a.vec9A[e] <= 0.0) continue
			val p = BackgroundReferenceEstimator.EDGE_PARENT[e]
			val c = BackgroundReferenceEstimator.EDGE_CHILD[e]
			val cand = min(vBest, a.gridObs[oOff + BackgroundReferenceEstimator.GOBS_INFE + e])
			val dn = a.gridObs[oOff + BackgroundReferenceEstimator.GOBS_DNET + e]
			if (uBest == p && (visitedMask and (1 shl c)) == 0 && cand > bestBot[c]) {
				bestBot[c] = cand
				th[c] = IkMath.wrapRad(th[p] + dn)
				nodeOkMask = nodeOkMask or (1 shl c)
			} else if (uBest == c && (visitedMask and (1 shl p)) == 0 && cand > bestBot[p]) {
				bestBot[p] = cand
				th[p] = IkMath.wrapRad(th[c] - dn)
				nodeOkMask = nodeOkMask or (1 shl p)
			}
		}
	}

	// 2. 8-iteration Cauchy-IRLS Circular Gauss-Newton
	val deltaC = 7.0 * BackgroundReferenceEstimator.DEG_TO_RAD
	val invDeltaC = 1.0 / deltaC
	val invChScale = 1.0 / (10.0 * BackgroundReferenceEstimator.DEG_TO_RAD)
	for (it in 0 until 8) {
		a.mat9A.fill(0.0)
		a.vec9D.fill(0.0) // rhs
		for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
			if ((nodeOkMask and (1 shl k)) == 0) a.mat9A[k * 9 + k] = 1.0
		}
		val resCh = IkMath.wrapRad(th[2] - dChNet)
		val uCh = resCh * invChScale
		val wc = wCh / (1.0 + uCh * uCh)
		a.mat9A[2 * 9 + 2] += wc
		a.vec9D[2] -= wc * resCh
		for (e in 0 until BackgroundReferenceEstimator.NUM_EDGES_TOTAL) {
			val we = a.vec9A[e]
			if (we <= 0.0) continue
			val p = BackgroundReferenceEstimator.EDGE_PARENT[e]
			val c = BackgroundReferenceEstimator.EDGE_CHILD[e]
			if ((nodeOkMask and (1 shl p)) == 0 || (nodeOkMask and (1 shl c)) == 0) continue
			val res = IkMath.wrapRad(th[c] - th[p] - a.gridObs[oOff + BackgroundReferenceEstimator.GOBS_DNET + e])
			val u = res * invDeltaC
			val rw = we / (1.0 + u * u)
			a.mat9A[c * 9 + c] += rw
			a.mat9A[p * 9 + p] += rw
			a.mat9A[p * 9 + c] -= rw
			a.mat9A[c * 9 + p] -= rw
			a.vec9D[c] -= rw * res
			a.vec9D[p] += rw * res
		}
		for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) a.mat9A[k * 9 + k] += 1e-9
		if (!IkMath.solveSpdCholeskyInPlace(9, a.mat9A, a.vec9D, a.vec9E, a.mat9B)) break
		var maxDx = 0.0
		for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
			if ((nodeOkMask and (1 shl k)) != 0) {
				val dx = a.vec9E[k].coerceIn(-0.35, 0.35)
				th[k] = IkMath.wrapRad(th[k] + dx)
				maxDx = max(maxDx, abs(dx))
			}
		}
		if (maxDx < 1e-6) break
	}

	// Store final thetaLoc and exact 10 Cauchy weights
	for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
		a.gridVec64[vOff + BackgroundReferenceEstimator.GV_THLOC + k] = th[k]
		a.gridByte[bOff + BackgroundReferenceEstimator.GB_OBSLOC + k] =
			if ((nodeOkMask and (1 shl k)) != 0 && infCh >= BackgroundReferenceEstimator.CH_OBS_MIN_EQUIV) 1 else 0
	}
	val resChF = IkMath.wrapRad(th[2] - dChNet)
	val uChF = resChF * invChScale
	a.gridLocW[wOff + 0] = wCh / (1.0 + uChF * uChF)
	for (e in 0 until BackgroundReferenceEstimator.NUM_EDGES_TOTAL) {
		val we = a.vec9A[e]
		val p = BackgroundReferenceEstimator.EDGE_PARENT[e]
		val c = BackgroundReferenceEstimator.EDGE_CHILD[e]
		if (we > 0.0 && (nodeOkMask and (1 shl p)) != 0 && (nodeOkMask and (1 shl c)) != 0) {
			val res = IkMath.wrapRad(th[c] - th[p] - a.gridObs[oOff + BackgroundReferenceEstimator.GOBS_DNET + e])
			val u = res * invDeltaC
			a.gridLocW[wOff + 1 + e] = we / (1.0 + u * u)
		}
	}
}

/**
 * Reference v3 Fix A: Diagonal Cauchy + Bayesian-mixture continuity covariance `Q_rob`
 * across a pure-yaw reset boundary (`sigma_cont=0.25 deg`, `cauchy=3.0 deg`, `slip=35 deg`, `p_slip=0.04`).
 * On the live latest segment boundary (`isLiveLatestBoundary = true`), replaces the offline
 * `iPost < 10` rigid bypass with smooth Corroborated Causal Continuity (`alpha = I_post / (I_post + I_conf)`),
 * preventing uncorroborated pre-tap strap slips from yanking standing posture while preserving fast
 * continuity once walking corroborates the pre-reset state.
 */
internal fun BackgroundReferenceEstimator.computeRobustContinuityQ(
	a: Arena,
	muPreOff: Int,
	lPreOff: Int,
	muPostOff: Int,
	lPostOff: Int,
	dhwOff: Int,
	lDiffOff: Int,
	dtGapS: Double,
	stepActive: Boolean,
	isLiveLatestBoundary: Boolean,
	outQDiagOff: Int,
) {
	val qv = if (stepActive) BackgroundReferenceEstimator.Q_ACT_VAR else BackgroundReferenceEstimator.Q_DEAD_VAR
	val dtClamped = if (dtGapS.isFinite()) dtGapS.coerceIn(0.0, 300.0) else 0.0
	val qInVar = BackgroundReferenceEstimator.YAW_CONT_SIGMA_RAD * BackgroundReferenceEstimator.YAW_CONT_SIGMA_RAD + qv * dtClamped
	val cRad = BackgroundReferenceEstimator.YAW_CONT_CAUCHY_RAD
	val slipVar = BackgroundReferenceEstimator.YAW_CONT_SLIP_RAD * BackgroundReferenceEstimator.YAW_CONT_SLIP_RAD
	val maxQVar = max(qInVar, slipVar)
	val logPriorOdds = ln(BackgroundReferenceEstimator.YAW_CONT_P_SLIP / (1.0 - BackgroundReferenceEstimator.YAW_CONT_P_SLIP))

	// Marginal info & variance of L_pre and L_post via zero-alloc Cholesky diag inverse
	marginalVar9x9(a.chainLPre, lPreOff, a.vec9A, a.mat9A, a.mat9B, a.vec9E) // vPre
	marginalVar9x9(a.chainLPost, lPostOff, a.vec9B, a.mat9A, a.mat9B, a.vec9E) // vPost

	for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
		if (a.chainLDiff[lDiffOff + k] >= 5.0) {
			a.chainQRob[outQDiagOff + k] = slipVar
			continue
		}
		val vPre = a.vec9A[k]
		val vPost = a.vec9B[k]
		if (!vPre.isFinite() || !vPost.isFinite()) {
			a.chainQRob[outQDiagOff + k] = slipVar
			continue
		}
		val iPre = max(0.0, (1.0 / max(vPre, 1e-12)) - 1e-4)
		val iPost = max(0.0, (1.0 / max(vPost, 1e-12)) - 1e-4)
		if (!isLiveLatestBoundary) {
			if (iPre < 10.0 || iPost < 10.0) {
				a.chainQRob[outQDiagOff + k] = qInVar
				continue
			}
		} else if (iPost <= 1e-6) {
			a.chainQRob[outQDiagOff + k] = slipVar
			continue
		}
		val predPost = IkMath.wrapRad(a.chainMuPre[muPreOff + k] - a.chainDhw[dhwOff + k])
		val ek = IkMath.wrapRad(predPost - a.chainMuPost[muPostOff + k])
		if (!ek.isFinite()) {
			a.chainQRob[outQDiagOff + k] = slipVar
			continue
		}
		val vComb = vPre + vPost + qInVar
		val zK = abs(ek) / sqrt(max(vComb, 1e-12))
		val u = ek / cRad
		val wc = 1.0 / (1.0 + u * u)
		val rawLogOdds = logPriorOdds +
			0.5 *
			ln(vComb / (vComb + slipVar)) +
			0.5 *
			(ek * ek) *
			(1.0 / vComb - 1.0 / (vComb + slipVar))
		val logOdds = if (rawLogOdds.isFinite()) rawLogOdds.coerceIn(-50.0, 50.0) else 50.0
		val pIn = 1.0 / (1.0 + exp(logOdds))
		val wEff = if (zK > 2.2) wc * wc else wc
		val iRob = pIn * (wEff / qInVar) + (1.0 - pIn) * (1.0 / slipVar)
		val qRobRaw = 1.0 / max(iRob, 1.0 / slipVar)
		if (!qRobRaw.isFinite()) {
			a.chainQRob[outQDiagOff + k] = slipVar
			continue
		}
		if (isLiveLatestBoundary) {
			val alpha = iPost / (iPost + BackgroundReferenceEstimator.YAW_CONT_CONF_INFO_RAD2)
			val oneMinusAlpha = 1.0 - alpha
			val qEffNum = vPre * (alpha * qRobRaw + oneMinusAlpha * slipVar) + qRobRaw * slipVar
			val qEffDen = max(1e-12, vPre + alpha * slipVar + oneMinusAlpha * qRobRaw)
			val qEff = qEffNum / qEffDen
			a.chainQRob[outQDiagOff + k] = if (qEff.isFinite()) qEff.coerceIn(qInVar, maxQVar) else slipVar
		} else {
			a.chainQRob[outQDiagOff + k] = qRobRaw.coerceIn(qInVar, maxQVar)
		}
	}
}

/**
 * Atomic `O(1)` snapshot of persistent circular-HMM arm priors (`logPExitArm`, `armPrior*`, `armDeffPrev`)
 * into solve-local `gridLocW` (`LOCW_ARM_PRIOR_SNAP`) with zero allocation and zero lock nesting.
 */
internal fun BackgroundReferenceEstimator.snapshotArmPriorsLocked(a: Arena, epoch: Long): Boolean = synchronized(arenaLock) {
	if (solveEpoch.get() != epoch || arena !== a || !enabled || pausedForCalibration || pausedForTracking) {
		return@synchronized false
	}
	System.arraycopy(a.logPExitArm, 0, a.gridLocW, BackgroundReferenceEstimator.LOCW_ARM_PRIOR_SNAP, 2 * BackgroundReferenceEstimator.ARM_HMM_K)
	System.arraycopy(a.logPExitArmCh1, 0, a.gridLocW, BackgroundReferenceEstimator.LOCW_ARM_SNAP_LOGP_CH1, 2 * BackgroundReferenceEstimator.ARM_HMM_K)
	a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_SNAP_META + 0] = if (a.armPriorValid[0]) 1.0 else 0.0
	a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_SNAP_META + 1] = if (a.armPriorValid[1]) 1.0 else 0.0
	a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_SNAP_META + 2] = a.armPriorRc[0].toDouble()
	a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_SNAP_META + 3] = a.armPriorRc[1].toDouble()
	a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_SNAP_META + 4] = a.armPriorTSec[0]
	a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_SNAP_META + 5] = a.armPriorTSec[1]
	a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_SNAP_META + 6] = a.armDeffPrev[0]
	a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_SNAP_META + 7] = a.armDeffPrev[1]
	a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_SNAP_META_CH1 + 0] = if (a.armPriorValidCh1[0]) 1.0 else 0.0
	a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_SNAP_META_CH1 + 1] = if (a.armPriorValidCh1[1]) 1.0 else 0.0
	a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_SNAP_META_CH1 + 2] = a.armPriorRcCh1[0].toDouble()
	a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_SNAP_META_CH1 + 3] = a.armPriorRcCh1[1].toDouble()
	a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_SNAP_META_CH1 + 4] = a.armPriorTSecCh1[0]
	a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_SNAP_META_CH1 + 5] = a.armPriorTSecCh1[1]
	for (i in 0 until 2 * BackgroundReferenceEstimator.ARM_DEFF_GRID_MAX) {
		a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_ACC_SNAP_LOSS + i] = a.armDeffAccLoss[i].toDouble()
	}
	a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_ACC_SNAP_W + 0] = a.armDeffAccW[0]
	a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_ACC_SNAP_W + 1] = a.armDeffAccW[1]
	a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_SNAP_M_RAD + 0] = a.armCh2MRad[0]
	a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_SNAP_M_RAD + 1] = a.armCh2MRad[1]
	a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_SNAP_M_VALID + 0] = a.armCh2MValid[0]
	a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_SNAP_M_VALID + 1] = a.armCh2MValid[1]
	a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_SNAP_M_N + 0] = a.armCh2MN[0]
	a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_SNAP_M_N + 1] = a.armCh2MN[1]
	a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_SNAP_M_T + 0] = a.armCh2MT[0]
	a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_SNAP_M_T + 1] = a.armCh2MT[1]
	true
}

private fun resetArmSolveCandidates(a: Arena) {
	a.armOutActiveMask = 0
	a.armOutDeff[0] = 0f
	a.armOutDeff[1] = 0f
	a.armOutSigmaDeg[0] = 90f
	a.armOutSigmaDeg[1] = 90f
	a.armCandValid[0] = false
	a.armCandValid[1] = false
	a.armCandRc[0] = -1
	a.armCandRc[1] = -1
	a.armCandTSec[0] = 0.0
	a.armCandTSec[1] = 0.0
	a.armCandValidCh1[0] = false
	a.armCandValidCh1[1] = false
	a.armCandRcCh1[0] = -1
	a.armCandRcCh1[1] = -1
	a.armCandTSecCh1[0] = 0.0
	a.armCandTSecCh1[1] = 0.0
	a.armCandDeff[0] = 0.0
	a.armCandDeff[1] = 0.0
	a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_ACC_CAND_ACT + 0] = 0.0
	a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_ACC_CAND_ACT + 1] = 0.0
	a.armCh2CandMRad[0] = 0.0
	a.armCh2CandMRad[1] = 0.0
	a.armCh2CandMValid[0] = 0.0
	a.armCh2CandMValid[1] = 0.0
	a.armCh2CandMN[0] = 0.0
	a.armCh2CandMN[1] = 0.0
	a.armCh2CandMT[0] = -1e9
	a.armCh2CandMT[1] = -1e9
	a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_PACKED_SIDE] = -1.0
	for (i in 0 until 2 * BackgroundReferenceEstimator.ARM_DEFF_META_STRIDE) a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_DEFF_META + i] = 0.0
}

/**
 * Reference v3.1 Fix B: Guarded 1D circular `S^1` multimodal Forward-Backward HMM per-arm
 * VR controller solver (`dt_bin = 8.0 s`, `M <= 46`, `K = 180`, 7-tap banded convolution,
 * post-mount `CHEST` geometry, and complete 8-layer `G1..G8` live safety guards).
 *
 * Runs AFTER Step 9 (`runMountingPassForLatestEpoch`) and reuses dead `gridObs`, `gridLocW`,
 * `trkBufA`, `trkBufB`, `hmdAhf`, and `segUpY7` scratch at `0 B/slice` allocation.
 * Preserves `vec9E/F/G/I/J`, `gRun/rhsRun`, `gExitNext/rhsExitNext`, `uPass1`, and `segFlags`.
 */
internal fun BackgroundReferenceEstimator.runArmControllerHmmV31Impl(
	a: Arena,
	epSegStart: Int,
	nSegs: Int,
	startSeq: Long,
	tWinEnd: Double,
	lagS: Double,
	tNextStartSess: Double,
	useWarmStart: Boolean,
	hasLeftArm: Boolean,
	hasRightArm: Boolean,
	mBgOut: DoubleArray,
	mFishOut: DoubleArray,
	epoch: Long,
	paced: Boolean,
): Int {
	resetArmSolveCandidates(a)
	val ch2Enabled = runArmCh2
	if (ch2Enabled) a.armCh2Stats[0] += 1.0
	if (!runArmFixB || (!hasLeftArm && !hasRightArm)) return 0
	if (!snapshotArmPriorsLocked(a, epoch)) return -1

	// Locate last valid segment & latest pure-yaw chain containing it
	var lastSeg = nSegs - 1
	while (lastSeg > 0 && !a.segValid[lastSeg]) lastSeg--
	if (!a.segValid[lastSeg]) return 0
	val mOffPub = a.segGridOff[lastSeg]
	val mLenPub = a.segGridLen[lastSeg]
	val tSeg0Pub = a.segTSess0[lastSeg]
	val tPub = max(tSeg0Pub, tWinEnd - max(0.0, lagS))
	val tRelPub = max(0.0, tPub - tSeg0Pub)
	val lmPub = nearestGridLocal(a, mOffPub, mLenPub, tRelPub)
	val gmPub = mOffPub + lmPub
	val chObsPub = a.gridByte[gmPub * BackgroundReferenceEstimator.GRID_BYTE_STRIDE + BackgroundReferenceEstimator.GB_OBSST + 2].toInt()
	val chSigPub = a.gridDiag32[gmPub * BackgroundReferenceEstimator.GRID_DIAG32_STRIDE + BackgroundReferenceEstimator.GD_SIGSM + 2].toDouble()
	if (chObsPub == BackgroundReferenceEstimator.OBS_UNOBSERVABLE || !chSigPub.isFinite() || chSigPub > 15.0) return 0
	val lastChainId = a.chainId[lastSeg]
	var chainHead = lastSeg
	while (chainHead > 0 && a.chainId[chainHead - 1] == lastChainId) chainHead--
	val winEndIdx = a.segEndIdx[nSegs - 1]

	// Fast exit if neither active arm has any valid non-frozen hand frames in the latest chain
	var anyLeftHand = false
	var anyRightHand = false
	for (s in chainHead until nSegs) {
		if (!a.segValid[s]) continue
		val segOff = a.segStartIdx[s]
		val nSeg = a.segEndIdx[s] - segOff
		val segSeq0 = startSeq + segOff
		for (i in 0 until nSeg) {
			if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return -1
			val rfl = a.ringFlags[ringIdx(segSeq0 + i)]
			if ((rfl and BackgroundReferenceEstimator.RFLAG_PAUSE) != 0) continue
			if (hasLeftArm && (rfl and BackgroundReferenceEstimator.RFLAG_HAS_L_ARM) != 0 && (rfl and BackgroundReferenceEstimator.RFLAG_LHAND_OK) != 0 && (rfl and BackgroundReferenceEstimator.RFLAG_LHAND_FROZEN) == 0) {
				anyLeftHand = true
			}
			if (hasRightArm && (rfl and BackgroundReferenceEstimator.RFLAG_HAS_R_ARM) != 0 && (rfl and BackgroundReferenceEstimator.RFLAG_RHAND_OK) != 0 && (rfl and BackgroundReferenceEstimator.RFLAG_RHAND_FROZEN) == 0) {
				anyRightHand = true
			}
			if ((!hasLeftArm || anyLeftHand) && (!hasRightArm || anyRightHand)) break
		}
	}
	if (!anyLeftHand && !anyRightHand) return 0

	val ws = 0.5 * boneShouldersWidth
	val sd = boneShouldersDist
	val lUa = boneUpperArmLen
	val lLa = boneLowerArmLen
	val maxNeckReach = max(1.45, ws + sd + lUa + lLa + 0.40)
	val maxShReachInit = min(lUa + lLa + 0.25, 1.10)
	val tau4 = 1.0 / (2.0 * PI * 4.0)
	val hs = headShiftM
	val nl = neckLengthM
	val tWinStart = a.ringTSec[ringIdx(startSeq)]
	val chMountRadLatest = if (mFishOut[2] > 1e-6) mBgOut[2] * BackgroundReferenceEstimator.DEG_TO_RAD else 0.0

	// Shared pre-step (ONCE across both arms): 4 Hz ZP p_nk -> hmdAhf, post-mount CHEST col0/col1 -> trkBufB[0..45000)
	for (s in chainHead until nSegs) {
		if (!a.segValid[s]) continue
		val segOff = a.segStartIdx[s]
		val segEnd = a.segEndIdx[s]
		val nSeg = segEnd - segOff
		if (nSeg < 25) continue
		val segSeq0 = startSeq + segOff
		val dtMed = a.segDtMed[s]
		val mOff = a.segGridOff[s]
		val mLen = a.segGridLen[s]
		val t0Abs = a.ringTSec[ringIdx(segSeq0)]
		val jStart = (segOff + 1) ushr 1
		val jEnd = (segEnd + 1) ushr 1
		val mChRad = if (s >= epSegStart) chMountRadLatest else 0.0
		val cmCh = cos(mChRad)
		val smCh = sin(mChRad)

		// 1. Shared 4 Hz ZP neck pivot p_nk -> a.hmdAhf[j*3 + axis]
		for (axis in 0 until 3) {
			val rCol2 = axis * 3 + 2
			val rCol1 = axis * 3 + 1
			for (i in 0 until nSeg) {
				if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return -1
				val rIdx = ringIdx(segSeq0 + i)
				a.filtFwd[i] = a.ringHmdPos[rIdx * 3 + axis].toDouble() +
					hs *
					unpackQuat3MatElem(a.ringHmdQ3, rIdx * 3, rCol2) -
					nl *
					unpackQuat3MatElem(a.ringHmdQ3, rIdx * 3, rCol1)
			}
			if (!zpFiltFilt1ChPaced(a, segSeq0, nSeg, dtMed, tau4, BackgroundReferenceEstimator.Z_BUTTER, BackgroundReferenceEstimator.GAP_RESET_S, epoch, paced, startSeq)) return -1
			for (j in jStart until jEnd) {
				if ((j and 63) == 0 && checkAbort(paced, epoch, startSeq)) return -1
				a.hmdAhf[j * 3 + axis] = a.filtFwd[(j shl 1) - segOff].toFloat()
			}
		}

		// 2. Shared 4 Hz ZP post-mount CHEST col0 -> trkBufB[0..22500), col1 -> trkBufB[22500..45000)
		//    R_ch_postmount = R_y(+psi_ch) * R_ch_raw * R_y(-m_ch)
		for (colIdx in 0 until 2) {
			val dstBase = if (colIdx == 0) 0 else BackgroundReferenceEstimator.ARM_CH_COL1_OFF
			for (axis in 0 until 3) {
				for (i in 0 until nSeg) {
					if ((i and 31) == 0 && checkAbortNow(paced, epoch, startSeq)) return -1
					val rIdx = ringIdx(segSeq0 + i)
					val tRel = a.ringTSec[rIdx] - t0Abs
					val th2 = interpGridYawRad(a, mOff, mLen, tRel, 2)
					val c2 = cos(th2)
					val s2 = sin(th2)
					val qOff = rIdx * 27 + 2 * 3
					if (colIdx == 0) {
						val r00 = unpackQuat3MatElem(a.ringImuQ3, qOff, 0)
						val r10 = unpackQuat3MatElem(a.ringImuQ3, qOff, 3)
						val r20 = unpackQuat3MatElem(a.ringImuQ3, qOff, 6)
						val r02 = unpackQuat3MatElem(a.ringImuQ3, qOff, 2)
						val r12 = unpackQuat3MatElem(a.ringImuQ3, qOff, 5)
						val r22 = unpackQuat3MatElem(a.ringImuQ3, qOff, 8)
						val al0 = when (axis) {
							0 -> c2 * r00 + s2 * r20
							1 -> r10
							else -> -s2 * r00 + c2 * r20
						}
						val al2 = when (axis) {
							0 -> c2 * r02 + s2 * r22
							1 -> r12
							else -> -s2 * r02 + c2 * r22
						}
						a.filtFwd[i] = cmCh * al0 + smCh * al2
					} else {
						val r01 = unpackQuat3MatElem(a.ringImuQ3, qOff, 1)
						val r11 = unpackQuat3MatElem(a.ringImuQ3, qOff, 4)
						val r21 = unpackQuat3MatElem(a.ringImuQ3, qOff, 7)
						a.filtFwd[i] = when (axis) {
							0 -> c2 * r01 + s2 * r21
							1 -> r11
							else -> -s2 * r01 + c2 * r21
						}
					}
				}
				if (!zpFiltFilt1ChPaced(a, segSeq0, nSeg, dtMed, tau4, BackgroundReferenceEstimator.Z_BUTTER, BackgroundReferenceEstimator.GAP_RESET_S, epoch, paced, startSeq)) return -1
				for (j in jStart until jEnd) {
					if ((j and 63) == 0 && checkAbort(paced, epoch, startSeq)) return -1
					a.trkBufB[dstBase + j * 3 + axis] = a.filtFwd[(j shl 1) - segOff].toFloat()
				}
			}
		}
	}

	val dLo = max(0.05, lLa - 0.06)
	val dHi = lLa + 0.145
	val nGrid = min(BackgroundReferenceEstimator.ARM_DEFF_GRID_MAX - 1, (((dHi - dLo) / 0.01) + 1e-6).toInt() + 1)
	val isFirstResetAnchor = a.segAtRcStart[chainHead] &&
		(
			a.segRstType[chainHead] == ResetType.MOUNTING.code ||
				a.segRstType[chainHead] == ResetType.MOUNTING_ONLY.code ||
				a.segRstType[chainHead] == ResetType.FULL.code
			)

	// Pass 1: Per-arm G2 pack, bin partition, G4/G5(b) pre-check, and streaming d_eff curves
	var packedSide = -1
	for (side in 0 until 2) {
		val hasArm = if (side == 0) hasLeftArm else hasRightArm
		val anyHand = if (side == 0) anyLeftHand else anyRightHand
		if (!hasArm || !anyHand) continue
		if (!packArmGeometryAndBins(
				a, side, chainHead, nSegs, startSeq, winEndIdx, tWinStart,
				ws, sd, lUa, maxNeckReach, maxShReachInit, tau4, epoch, paced,
			)
		) {
			return -1
		}
		packedSide = side
		val metaOff = BackgroundReferenceEstimator.LOCW_ARM_DEFF_META + side * BackgroundReferenceEstimator.ARM_DEFF_META_STRIDE
		val nOk = a.gridLocW[metaOff + BackgroundReferenceEstimator.ADM_NOK].roundToInt()
		val nBins = a.gridLocW[metaOff + BackgroundReferenceEstimator.ADM_NBINS].roundToInt()
		val hotPlugInChain = a.gridLocW[metaOff + BackgroundReferenceEstimator.ADM_HOTPLUG] > 0.5
		val snapPriorValid = a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_SNAP_META + side] > 0.5
		val snapPriorRc = a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_SNAP_META + 2 + side].roundToInt()
		val canUseExitPrior = useWarmStart &&
			chainHead == 0 &&
			snapPriorValid &&
			snapPriorRc == a.segRc[0] &&
			!isFirstResetAnchor &&
			!hotPlugInChain
		val snapAccW = a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_ACC_SNAP_W + side]
		if (snapAccW > 0.0) {
			val snapDLo = a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_ACC_SNAP_LOSS + side * BackgroundReferenceEstimator.ARM_DEFF_GRID_MAX + BackgroundReferenceEstimator.ARM_DEFF_GRID_MAX - 1]
			val dLoMismatch = useWarmStart && !isFirstResetAnchor && (!snapDLo.isFinite() || abs(snapDLo - dLo) > 0.002)
			if (hotPlugInChain || dLoMismatch) {
				a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_ACC_CAND_ACT + side] = -1.0
			}
		}
		if ((nOk < 10 && !canUseExitPrior) || nBins == 0) continue
		if (!computeArmDeffWindowCurves(
				a, side, chainHead, nSegs, nBins, tWinStart, tNextStartSess,
				useWarmStart, isFirstResetAnchor, hotPlugInChain,
				lUa, lLa, dLo, dHi, nGrid, epoch, paced, startSeq,
			)
		) {
			return -1
		}
	}

	// Pass 2: Final d_eff (with 0.5x G45-gated L+R pooling), G3..G8 circular HMM & publication
	val firstSide = if (packedSide == 1) 1 else 0
	for (passIdx in 0 until 2) {
		val side = if (passIdx == 0) firstSide else 1 - firstSide
		val hasArm = if (side == 0) hasLeftArm else hasRightArm
		val anyHand = if (side == 0) anyLeftHand else anyRightHand
		if (!hasArm || !anyHand) continue

		val armSlot = 7 + side
		val otherHandFlag = if (side == 0) BackgroundReferenceEstimator.RFLAG_RHAND_OK else BackgroundReferenceEstimator.RFLAG_LHAND_OK
		val otherHandFrozenFlag = if (side == 0) BackgroundReferenceEstimator.RFLAG_RHAND_FROZEN else BackgroundReferenceEstimator.RFLAG_LHAND_FROZEN
		val otherHandOff = (1 - side) * 3
		val sgn = if (side == 0) -1.0 else 1.0

		val snapPriorValid = a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_SNAP_META + side] > 0.5
		val snapPriorRc = a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_SNAP_META + 2 + side].roundToInt()
		val snapPriorTSec = a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_SNAP_META + 4 + side]
		val snapDeffPrev = a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_SNAP_META + 6 + side]
		val snapPriorValidCh1 = a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_SNAP_META_CH1 + side] > 0.5
		val snapPriorRcCh1 = a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_SNAP_META_CH1 + 2 + side].roundToInt()
		val snapPriorTSecCh1 = a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_SNAP_META_CH1 + 4 + side]

		val metaOff = BackgroundReferenceEstimator.LOCW_ARM_DEFF_META + side * BackgroundReferenceEstimator.ARM_DEFF_META_STRIDE
		val nOk = a.gridLocW[metaOff + BackgroundReferenceEstimator.ADM_NOK].roundToInt()
		val nBins = a.gridLocW[metaOff + BackgroundReferenceEstimator.ADM_NBINS].roundToInt()
		val hotPlugInChain = a.gridLocW[metaOff + BackgroundReferenceEstimator.ADM_HOTPLUG] > 0.5
		val canUseExitPrior = useWarmStart &&
			chainHead == 0 &&
			snapPriorValid &&
			snapPriorRc == a.segRc[0] &&
			!isFirstResetAnchor &&
			!hotPlugInChain
		val canUseExitPriorCh1 = useWarmStart &&
			chainHead == 0 &&
			snapPriorValidCh1 &&
			snapPriorRcCh1 == a.segRc[0] &&
			!isFirstResetAnchor &&
			!hotPlugInChain
		if ((nOk < 10 && !canUseExitPrior && !canUseExitPriorCh1) || nBins == 0) continue

		if (side != packedSide) {
			if (!packArmGeometryAndBins(
					a, side, chainHead, nSegs, startSeq, winEndIdx, tWinStart,
					ws, sd, lUa, maxNeckReach, maxShReachInit, tau4, epoch, paced,
				)
			) {
				return -1
			}
			packedSide = side
		}

		// F4_G45_acc24_halfLR: Exact Bayes d_eff with cross-window accumulation + 0.5x G45-gated L+R pooling
		var dEff = selectArmFinalDeff(
			a, side, hasLeftArm, hasRightArm, useWarmStart,
			isFirstResetAnchor, hotPlugInChain, snapDeffPrev, lLa, dLo, dHi, nGrid,
		)
		val originalDeff = dEff
		a.gridLocW[metaOff + BackgroundReferenceEstimator.ADM_ORIG_D] = dEff
		for (m in 0 until nBins) a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_DEFF_BINS + m] = dEff

		// Evaluate bin log-likelihoods with G3, G5(a), G7 (G4 & G5(b) already cached in LOCW_BIN_G45_OK)
		for (m in 0 until nBins) {
			if (!evalArmBinLogLik(
					a, m, startSeq, sgn, ws, sd, lUa, dEff,
					otherHandFlag, otherHandFrozenFlag, otherHandOff,
					epoch, paced,
				)
			) {
				return -1
			}
		}

		// G6: Mid-window > 5 cm optical <-> controller mode-switch re-solve (>= 2 consecutive failed tight shifted bins)
		var baseMed = 0.0
		var baseCnt = 0
		var stepStreak = 0
		var stepSign = 0
		var absStreak = 0
		var absSign = 0
		var switchBin = -1
		var absSwitchBin = -1
		for (m in 0 until nBins) {
			val hasRes = a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_HAS_RES + m]
			if (hasRes < 0.5 || a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_SWAP + m] > 0.5) {
				stepStreak = 0
				stepSign = 0
				absStreak = 0
				absSign = 0
				continue
			}
			val bmOff = BackgroundReferenceEstimator.HMM_BIN_META_OFF + m * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE
			val medR = a.gridObs[bmOff + BackgroundReferenceEstimator.BM_MED_RES]
			val madR = a.gridObs[bmOff + BackgroundReferenceEstimator.BM_MAD_RES]
			val medAbsR = a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_MED_ABS + m]
			if (madR > 0.015) {
				stepStreak = 0
				stepSign = 0
				absStreak = 0
				absSign = 0
				continue
			}
			val binFailed = medAbsR > 0.055 || hasRes >= 1.5
			val absCur = if (!binFailed) {
				0
			} else if (medR > 0.05) {
				1
			} else if (medR < -0.05) {
				-1
			} else {
				0
			}
			if (absCur != 0) {
				if (absCur == absSign) {
					absStreak += 1
				} else {
					absStreak = 1
					absSign = absCur
				}
				if (absStreak >= 2 && absSwitchBin < 0) absSwitchBin = m - 1
			} else {
				absStreak = 0
				absSign = 0
			}
			if (baseCnt == 0) {
				if (!binFailed) {
					baseMed = medR
					baseCnt = 1
				}
			} else {
				val delta = medR - baseMed
				val stepCur = if (!binFailed) {
					0
				} else if (delta > 0.05) {
					1
				} else if (delta < -0.05) {
					-1
				} else {
					0
				}
				if (stepCur != 0) {
					if (stepCur == stepSign) {
						stepStreak += 1
					} else {
						stepStreak = 1
						stepSign = stepCur
					}
					if (stepStreak >= 2) {
						switchBin = m - 1
						break
					}
				} else {
					stepStreak = 0
					stepSign = 0
					if (!binFailed) {
						baseMed = (baseMed * baseCnt + medR) / (baseCnt + 1)
						baseCnt += 1
					}
				}
			}
		}
		if (switchBin < 0) switchBin = absSwitchBin
		var g6Switched = false
		if (switchBin >= 0) {
			val swQ0 = a.gridObs[BackgroundReferenceEstimator.HMM_BIN_META_OFF + switchBin * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE + BackgroundReferenceEstimator.BM_Q0].roundToInt()
			val dEffPost = estimateArmDeff(
				a, swQ0, nOk, lUa, lLa,
				dEffPrev = 0.0,
				useContinuity = false,
				epoch = epoch,
				paced = paced,
				startSeq = startSeq,
			)
			if (!dEffPost.isFinite()) return -1
			var dEffPre = dEff
			if (switchBin > 0 && swQ0 >= 15) {
				dEffPre = estimateArmDeff(
					a, 0, swQ0, lUa, lLa,
					dEffPrev = 0.0,
					useContinuity = false,
					epoch = epoch,
					paced = paced,
					startSeq = startSeq,
				)
				if (!dEffPre.isFinite()) return -1
			}
			if (abs(dEffPost - dEff) > 0.03 || abs(dEffPre - dEff) > 0.03) {
				val dEffOrig = dEff
				var nOrigPost = 0
				for (m in switchBin until nBins) {
					if (a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_HAS_RES + m] > 0.5 && a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_SWAP + m] < 0.5) {
						a.sortBuf[nOrigPost++] = a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_MED_ABS + m]
					}
				}
				val origPostMedAbs = if (nOrigPost >= 2) IkMath.medianInPlace(a.sortBuf, nOrigPost) else 0.0
				for (m in switchBin until nBins) {
					if (!evalArmBinLogLik(
							a, m, startSeq, sgn, ws, sd, lUa, dEffPost,
							otherHandFlag, otherHandFrozenFlag, otherHandOff,
							epoch, paced,
						)
					) {
						return -1
					}
				}
				var nPostRes = 0
				for (m in switchBin until nBins) {
					if (a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_HAS_RES + m] > 0.5 && a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_SWAP + m] < 0.5) {
						a.sortBuf[nPostRes++] = a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_MED_ABS + m]
					}
				}
				val postMedAbs = if (nPostRes >= 2) IkMath.medianInPlace(a.sortBuf, nPostRes) else 1.0
				if (postMedAbs < 0.035 && postMedAbs < origPostMedAbs - 0.010) {
					dEff = dEffPost
					g6Switched = true
					for (m in switchBin until nBins) a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_DEFF_BINS + m] = dEffPost
					if (switchBin > 0 && abs(dEffPre - dEffOrig) > 0.015) {
						for (m in 0 until switchBin) {
							a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_DEFF_BINS + m] = dEffPre
							if (!evalArmBinLogLik(
									a, m, startSeq, sgn, ws, sd, lUa, dEffPre,
									otherHandFlag, otherHandFrozenFlag, otherHandOff,
									epoch, paced,
								)
							) {
								return -1
							}
						}
					}
				} else {
					for (m in switchBin until nBins) {
						if (!evalArmBinLogLik(
								a, m, startSeq, sgn, ws, sd, lUa, dEffOrig,
								otherHandFlag, otherHandFrozenFlag, otherHandOff,
								epoch, paced,
							)
						) {
							return -1
						}
					}
				}
			}
		}

		var abCh1 = 0
		var sbCh1 = 0
		for (m in 0 until nBins) {
			val w1 = a.gridObs[BackgroundReferenceEstimator.HMM_BIN_META_OFF + m * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE + BackgroundReferenceEstimator.BM_WEFF]
			a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH1_WEFF + m] = w1
			if (w1 > 0.0) abCh1++
			if (a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_SWAP + m] > 0.5) sbCh1++
		}
		var ch2BinsUsed = 0
		if (ch2Enabled) {
			ch2BinsUsed = runArmCh2Pass(
				a, side, armSlot, chainHead, nSegs, nBins, nOk, startSeq, sgn, ws, sd, lUa, tau4,
				isFirstResetAnchor, hotPlugInChain, canUseExitPriorCh1, snapPriorTSecCh1, useWarmStart,
				tNextStartSess, tWinEnd,
				otherHandFlag, otherHandFrozenFlag, abCh1, sbCh1, epoch, paced,
			)
			if (ch2BinsUsed < 0) return -1
		}

		// Count active passing bins and check G7 persistent swapped-hand guard
		var activeBins = 0
		var swappedBins = 0
		for (m in 0 until nBins) {
			if (a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_SWAP + m] > 0.5) swappedBins++
			if (a.gridObs[BackgroundReferenceEstimator.HMM_BIN_META_OFF + m * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE + BackgroundReferenceEstimator.BM_WEFF] > 0.0) activeBins++
		}
		if (swappedBins >= 1 && swappedBins >= activeBins) {
			a.armCandValidCh1[side] = false
			a.armCandRcCh1[side] = -1
			a.armCandTSecCh1[side] = 0.0
			continue
		}
		if (activeBins == 0 && !canUseExitPrior) continue

		// G8: Exact 1D circular S^1 Forward-Backward HMM (7-tap banded conv + reset Delta_hw + exiting prior)
		if (!runArmCircularHmm1d(
				a, side, armSlot, nBins, isFirstResetAnchor, canUseExitPrior,
				snapPriorTSec, tNextStartSess, useWarmStart, epoch, paced, startSeq,
			)
		) {
			return -1
		}

		// Right-edge readout scoped strictly to lastSeg / gmPub
		var lastSegBin0 = -1
		var lastSegBin1 = -1
		for (m in 0 until nBins) {
			val bSeg = a.gridObs[BackgroundReferenceEstimator.HMM_BIN_META_OFF + m * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE + BackgroundReferenceEstimator.BM_SEG].roundToInt()
			if (bSeg == lastSeg) {
				if (lastSegBin0 < 0) lastSegBin0 = m
				lastSegBin1 = m + 1
			}
		}
		if (lastSegBin0 < 0) continue

		var mPub = lastSegBin0
		var bestDtPub = 1e9
		for (m in lastSegBin0 until lastSegBin1) {
			val dt = abs(a.gridObs[BackgroundReferenceEstimator.HMM_BIN_META_OFF + m * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE + BackgroundReferenceEstimator.BM_TREL] - tRelPub)
			if (dt < bestDtPub) {
				bestDtPub = dt
				mPub = m
			}
		}

		val pubMetaOff = BackgroundReferenceEstimator.HMM_BIN_META_OFF + mPub * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE
		var pubSLoc = a.gridObs[pubMetaOff + BackgroundReferenceEstimator.BM_SLOC]
		var pubSigLoc = a.gridObs[pubMetaOff + BackgroundReferenceEstimator.BM_SIGLOC]
		var pubMFar = a.gridObs[pubMetaOff + BackgroundReferenceEstimator.BM_MFAR]
		var pubWEff = a.gridObs[pubMetaOff + BackgroundReferenceEstimator.BM_WEFF]
		var pubThRad = interpArmBinYawRad(a, lastSegBin0, lastSegBin1, tRelPub)

		val schGuardRes = prepareArmCh1SchurAndMirageGuardImpl(
			a, side, armSlot, lastSeg, nBins, activeBins, swappedBins, abCh1, ch2BinsUsed,
			pubSLoc, pubSigLoc, pubMFar, pubThRad, lUa,
			isFirstResetAnchor, canUseExitPrior, snapPriorTSec, tNextStartSess, useWarmStart,
			epoch, paced, startSeq, a.vec6C,
		)
		if (schGuardRes < 0) return -1
		if (schGuardRes > 0) {
			pubSLoc = a.gridObs[pubMetaOff + BackgroundReferenceEstimator.BM_SLOC]
			pubSigLoc = a.gridObs[pubMetaOff + BackgroundReferenceEstimator.BM_SIGLOC]
			pubMFar = a.gridObs[pubMetaOff + BackgroundReferenceEstimator.BM_MFAR]
			pubWEff = a.gridObs[pubMetaOff + BackgroundReferenceEstimator.BM_WEFF]
			pubThRad = interpArmBinYawRad(a, lastSegBin0, lastSegBin1, tRelPub)
		}
		val schGCur = a.vec6C[0]
		val schBlkCur = a.vec6C[1]
		val medResCur = a.vec6C[2]
		val pubPass = armG8GatePassesImpl(
			activeBins, canUseExitPrior, ch2BinsUsed, swappedBins,
			pubSLoc, pubSigLoc, pubMFar, schGCur, schBlkCur, medResCur,
		)

		// Interpolate smoothed arm yaw onto lastSeg 0.5 s grid & write exact gmPub publication entry
		for (lm in 0 until mLenPub) {
			if ((lm and 31) == 0 && checkAbortNow(paced, epoch, startSeq)) return -1
			val gm = mOffPub + lm
			val tRelG = a.gridTG[gm]
			val thG = interpArmBinYawRad(a, lastSegBin0, lastSegBin1, tRelG)
			var nearM = lastSegBin0
			var nearDt = 1e9
			for (m in lastSegBin0 until lastSegBin1) {
				val dt = abs(a.gridObs[BackgroundReferenceEstimator.HMM_BIN_META_OFF + m * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE + BackgroundReferenceEstimator.BM_TREL] - tRelG)
				if (dt < nearDt) {
					nearDt = dt
					nearM = m
				}
			}
			val nOff = BackgroundReferenceEstimator.HMM_BIN_META_OFF + nearM * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE
			val nPass = armG8GatePassesImpl(
				activeBins, canUseExitPrior, ch2BinsUsed, swappedBins,
				a.gridObs[nOff + BackgroundReferenceEstimator.BM_SLOC],
				a.gridObs[nOff + BackgroundReferenceEstimator.BM_SIGLOC],
				a.gridObs[nOff + BackgroundReferenceEstimator.BM_MFAR],
				schGCur, schBlkCur, medResCur,
			)
			val vOff = gm * BackgroundReferenceEstimator.GRID_VEC64_STRIDE
			val dOff = gm * BackgroundReferenceEstimator.GRID_DIAG32_STRIDE
			val bOff = gm * BackgroundReferenceEstimator.GRID_BYTE_STRIDE
			val lfDiagIdx = BackgroundReferenceEstimator.sym9Index(armSlot, armSlot)
			if (nPass) {
				val sigG = a.gridObs[nOff + BackgroundReferenceEstimator.BM_SIGLOC]
				val sigFloorRad = max(sigG, BackgroundReferenceEstimator.ARM_HMM_PUB_SIG_FLOOR_DEG) * BackgroundReferenceEstimator.DEG_TO_RAD
				a.gridVec64[vOff + BackgroundReferenceEstimator.GV_THSM + armSlot] = thG
				a.gridDiag32[dOff + BackgroundReferenceEstimator.GD_SIGSM + armSlot] = sigG.toFloat()
				a.gridByte[bOff + BackgroundReferenceEstimator.GB_OBSST + armSlot] = (if (a.gridObs[nOff + BackgroundReferenceEstimator.BM_WEFF] > 0.0) BackgroundReferenceEstimator.OBS_OBSERVED else BackgroundReferenceEstimator.OBS_BRIDGED).toByte()
				a.gridLf[gm * BackgroundReferenceEstimator.GRID_LF_STRIDE + lfDiagIdx] = 1.0 / (sigFloorRad * sigFloorRad)
			} else {
				a.gridDiag32[dOff + BackgroundReferenceEstimator.GD_SIGSM + armSlot] = 90f
				a.gridByte[bOff + BackgroundReferenceEstimator.GB_OBSST + armSlot] = BackgroundReferenceEstimator.OBS_UNOBSERVABLE.toByte()
				a.gridLf[gm * BackgroundReferenceEstimator.GRID_LF_STRIDE + lfDiagIdx] = 0.0
			}
		}

		val gmLfDiag = gmPub * BackgroundReferenceEstimator.GRID_LF_STRIDE + BackgroundReferenceEstimator.sym9Index(armSlot, armSlot)
		if (pubPass) {
			val sigFloorRad = max(pubSigLoc, BackgroundReferenceEstimator.ARM_HMM_PUB_SIG_FLOOR_DEG) * BackgroundReferenceEstimator.DEG_TO_RAD
			a.gridVec64[gmPub * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_THSM + armSlot] = pubThRad
			a.gridDiag32[gmPub * BackgroundReferenceEstimator.GRID_DIAG32_STRIDE + BackgroundReferenceEstimator.GD_SIGSM + armSlot] = pubSigLoc.toFloat()
			a.gridByte[gmPub * BackgroundReferenceEstimator.GRID_BYTE_STRIDE + BackgroundReferenceEstimator.GB_OBSST + armSlot] = (if (pubWEff > 0.0) BackgroundReferenceEstimator.OBS_OBSERVED else BackgroundReferenceEstimator.OBS_BRIDGED).toByte()
			a.gridLf[gmLfDiag] = 1.0 / (sigFloorRad * sigFloorRad)
			a.armOutActiveMask = a.armOutActiveMask or (1 shl side)
			a.armOutDeff[side] = dEff.toFloat()
			a.armOutSigmaDeg[side] = pubSigLoc.toFloat()
			a.armCandDeff[side] = dEff
			val exitW = a.gridLocW[metaOff + BackgroundReferenceEstimator.ADM_EXIT_W]
			val accCleared = a.gridLocW[metaOff + BackgroundReferenceEstimator.ADM_ACC_CLEARED] > 0.5
			if (g6Switched) {
				a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_ACC_CAND_ACT + side] = -1.0
			} else if (useWarmStart && exitW > 0.0) {
				val base = side * BackgroundReferenceEstimator.ARM_DEFF_GRID_MAX
				val snapBase = BackgroundReferenceEstimator.LOCW_ARM_ACC_SNAP_LOSS + base
				val exitBase = BackgroundReferenceEstimator.LOCW_ARM_EXIT_CURVE + base
				val candBase = BackgroundReferenceEstimator.LOCW_ARM_ACC_CAND_LOSS + base
				val prevW = a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_ACC_SNAP_W + side]
				val snapExA = a.snapLastExitedTSec
				val strideA = max(1.0, a.snapSolveStrideS)
				val exitDtA = if (snapExA > -1e8 && tNextStartSess > snapExA + 1e-6) {
					tNextStartSess - snapExA
				} else {
					strideA
				}
				val accDecay = exp(-exitDtA / BackgroundReferenceEstimator.ARM_DEFF_ACC_TAU_S)
				var nextW = prevW * accDecay + exitW
				for (di in 0 until nGrid) {
					a.gridLocW[candBase + di] = a.gridLocW[snapBase + di] *
						accDecay +
						exitW *
						a.gridLocW[exitBase + di]
				}
				if (nextW > BackgroundReferenceEstimator.ARM_DEFF_ACC_W_MAX) {
					val sc = BackgroundReferenceEstimator.ARM_DEFF_ACC_W_MAX / nextW
					for (di in 0 until nGrid) a.gridLocW[candBase + di] *= sc
					nextW = BackgroundReferenceEstimator.ARM_DEFF_ACC_W_MAX
				}
				for (di in nGrid until BackgroundReferenceEstimator.ARM_DEFF_GRID_MAX - 1) a.gridLocW[candBase + di] = 0.0
				a.gridLocW[candBase + BackgroundReferenceEstimator.ARM_DEFF_GRID_MAX - 1] = dLo
				a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_ACC_CAND_W + side] = nextW
				a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_ACC_CAND_ACT + side] = 1.0
			} else if (accCleared) {
				a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_ACC_CAND_ACT + side] = -1.0
			}
			if (a.armOutActiveMask == (1 shl side) &&
				acquiredArmEpoch != epoch &&
				abs(originalDeff - dEff) <= 1e-7 &&
				holdFirstArm(a, side, nBins, lastSeg, dEff, pubThRad * BackgroundReferenceEstimator.RAD_TO_DEG, pubSigLoc, lUa, lLa, sgn * ws, sd)
			) {
				a.armHoldCandidates = a.armHoldCandidates or (1 shl side)
			}
		} else {
			a.gridDiag32[gmPub * BackgroundReferenceEstimator.GRID_DIAG32_STRIDE + BackgroundReferenceEstimator.GD_SIGSM + armSlot] = 90f
			a.gridByte[gmPub * BackgroundReferenceEstimator.GRID_BYTE_STRIDE + BackgroundReferenceEstimator.GB_OBSST + armSlot] = BackgroundReferenceEstimator.OBS_UNOBSERVABLE.toByte()
			a.gridLf[gmLfDiag] = 0.0
			a.armOutActiveMask = a.armOutActiveMask and (1 shl side).inv()
			a.armOutDeff[side] = 0f
			a.armOutSigmaDeg[side] = 90f
		}
	}
	a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_PACKED_SIDE] = packedSide.toDouble()
	return a.armOutActiveMask
}

/**
 * Per-arm `G2` despike/pad/4 Hz ZP filter, 25 Hz geometry pack into `trkBufA`, `8.0 s` bin
 * partition into `HMM_BIN_META_OFF`, and lightweight `G4` + `G5(b)` bin pre-check cached in
 * `LOCW_BIN_G45_OK`. Extracted from `runArmControllerHmmV31` to stay well below HotSpot C2's
 * `8,000 B` `HugeMethodLimit` at `0 B/slice` allocation.
 */
internal fun BackgroundReferenceEstimator.packArmGeometryAndBins(
	a: Arena,
	side: Int,
	chainHead: Int,
	nSegs: Int,
	startSeq: Long,
	winEndIdx: Int,
	tWinStart: Double,
	ws: Double,
	sd: Double,
	lUa: Double,
	maxNeckReach: Double,
	maxShReachInit: Double,
	tau4: Double,
	epoch: Long,
	paced: Boolean,
): Boolean {
	val armSlot = 7 + side
	val handFlag = if (side == 0) BackgroundReferenceEstimator.RFLAG_LHAND_OK else BackgroundReferenceEstimator.RFLAG_RHAND_OK
	val handFrozenFlag = if (side == 0) BackgroundReferenceEstimator.RFLAG_LHAND_FROZEN else BackgroundReferenceEstimator.RFLAG_RHAND_FROZEN
	val hasArmFlag = if (side == 0) BackgroundReferenceEstimator.RFLAG_HAS_L_ARM else BackgroundReferenceEstimator.RFLAG_HAS_R_ARM
	val handOff = side * 3
	val sgn = if (side == 0) -1.0 else 1.0
	val armFreshBit = 1 shl armSlot
	val chFreshBit = 1 shl 2

	// Gap #1: detect mid-window arm hot-plug (0 -> 1 transition of RFLAG_HAS_*_ARM)
	var sawArmAbsent = false
	var hotPlugTSess = -1e9
	var hotPlugInChain = false
	for (i in 0 until winEndIdx) {
		if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
		val rIdx = ringIdx(startSeq + i)
		val present = (a.ringFlags[rIdx] and hasArmFlag) != 0
		if (!present) {
			sawArmAbsent = true
		} else if (sawArmAbsent) {
			val tHp = a.ringTSec[rIdx]
			if (tHp >= a.segTSess0[chainHead]) {
				hotPlugInChain = true
				hotPlugTSess = tHp
			}
			sawArmAbsent = false
		}
	}

	// G2: Per-segment pre-ZP despike, transition pad (+-18 frames), >=25 clean sub-seg 4 Hz ZP filter
	var nOk = 0
	for (s in 0 until BackgroundReferenceEstimator.MAX_SEGS) {
		a.gridLocW[BackgroundReferenceEstimator.LOCW_SEG_OK_START + s] = 0.0
		a.gridLocW[BackgroundReferenceEstimator.LOCW_SEG_OK_END + s] = 0.0
	}
	for (s in chainHead until nSegs) {
		a.gridLocW[BackgroundReferenceEstimator.LOCW_SEG_OK_START + s] = nOk.toDouble()
		if (!a.segValid[s]) {
			a.gridLocW[BackgroundReferenceEstimator.LOCW_SEG_OK_END + s] = nOk.toDouble()
			continue
		}
		val segOff = a.segStartIdx[s]
		val segEnd = a.segEndIdx[s]
		val nSeg = segEnd - segOff
		if (nSeg < 25) {
			a.gridLocW[BackgroundReferenceEstimator.LOCW_SEG_OK_END + s] = nOk.toDouble()
			continue
		}
		val segSeq0 = startSeq + segOff
		val dtMed = a.segDtMed[s]
		val jStart = (segOff + 1) ushr 1
		val jEnd = (segEnd + 1) ushr 1

		// Pass A: raw valid per-sample mask into segUpY7[segOff .. segEnd)
		for (i in 0 until nSeg) {
			if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
			val rIdx = ringIdx(segSeq0 + i)
			val rfl = a.ringFlags[rIdx]
			var rawOk = (rfl and handFlag) != 0 &&
				(rfl and handFrozenFlag) == 0 &&
				(rfl and hasArmFlag) != 0 &&
				(rfl and BackgroundReferenceEstimator.RFLAG_PAUSE) == 0
			if (rawOk) {
				val hx = a.ringHandPos[rIdx * 6 + handOff + 0].toDouble()
				val hy = a.ringHandPos[rIdx * 6 + handOff + 1].toDouble()
				val hz = a.ringHandPos[rIdx * 6 + handOff + 2].toDouble()
				val n2 = hx * hx + hy * hy + hz * hz
				if (!n2.isFinite() || n2 <= 1e-8) rawOk = false
			}
			if (rawOk && hotPlugInChain && a.ringTSec[rIdx] < hotPlugTSess) rawOk = false
			a.segUpY7[segOff + i] = if (rawOk) 1 else 0
			a.segUpY7[BackgroundReferenceEstimator.MAX_WIN + segOff + i] = 0
		}

		// Pass B: detect transitions (0 <-> 1), freeze/hot-plug edges, dt gaps, and raw teleports > max(0.08, 4.5*dt)
		for (i in 1 until nSeg) {
			if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
			val curOk = a.segUpY7[segOff + i].toInt() != 0
			val prevOk = a.segUpY7[segOff + i - 1].toInt() != 0
			if (curOk != prevOk) {
				a.segUpY7[BackgroundReferenceEstimator.MAX_WIN + segOff + i] = 1
			} else if (curOk) {
				val rIdx = ringIdx(segSeq0 + i)
				val pIdx = ringIdx(segSeq0 + i - 1)
				val dt = a.ringTSec[rIdx] - a.ringTSec[pIdx]
				if (dt <= 0.0 || dt > BackgroundReferenceEstimator.GAP_RESET_S) {
					a.segUpY7[BackgroundReferenceEstimator.MAX_WIN + segOff + i] = 1
				} else {
					val dx = a.ringHandPos[rIdx * 6 + handOff + 0].toDouble() - a.ringHandPos[pIdx * 6 + handOff + 0].toDouble()
					val dy = a.ringHandPos[rIdx * 6 + handOff + 1].toDouble() - a.ringHandPos[pIdx * 6 + handOff + 1].toDouble()
					val dz = a.ringHandPos[rIdx * 6 + handOff + 2].toDouble() - a.ringHandPos[pIdx * 6 + handOff + 2].toDouble()
					val dp = sqrt(dx * dx + dy * dy + dz * dz)
					if (dp > max(0.08, BackgroundReferenceEstimator.ARM_HMM_MAX_HAND_SPD_MS * dt)) {
						a.segUpY7[BackgroundReferenceEstimator.MAX_WIN + segOff + i] = 1
					}
				}
			}
		}

		// Pass C: pad +-18 frames (+-0.35 s) around every discontinuity
		for (i in 0 until nSeg) {
			if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
			if (a.segUpY7[BackgroundReferenceEstimator.MAX_WIN + segOff + i].toInt() != 0) {
				val lo = max(0, i - BackgroundReferenceEstimator.DISCONT_PAD_FRAMES)
				val hi = min(nSeg - 1, i + BackgroundReferenceEstimator.DISCONT_PAD_FRAMES)
				for (kPad in lo..hi) a.segUpY7[segOff + kPad] = 0
			}
		}

		// Pass D: enforce clean contiguous sub-segment length >= 25 samples (0.50 s)
		var cleanCount = 0
		var runStart = 0
		while (runStart < nSeg) {
			while (runStart < nSeg && a.segUpY7[segOff + runStart].toInt() == 0) runStart++
			if (runStart >= nSeg) break
			var runEnd = runStart + 1
			var prevT = a.ringTSec[ringIdx(segSeq0 + runStart)]
			while (runEnd < nSeg && a.segUpY7[segOff + runEnd].toInt() != 0) {
				val curT = a.ringTSec[ringIdx(segSeq0 + runEnd)]
				val dt = curT - prevT
				if (dt <= 0.0 || dt > BackgroundReferenceEstimator.GAP_RESET_S) break
				prevT = curT
				runEnd++
			}
			val runLen = runEnd - runStart
			if (runLen < BackgroundReferenceEstimator.ARM_MIN_CLEAN_SUBSEG) {
				for (kClr in runStart until runEnd) a.segUpY7[segOff + kClr] = 0
			} else {
				cleanCount += runLen
			}
			runStart = runEnd
		}
		if (cleanCount < BackgroundReferenceEstimator.ARM_MIN_CLEAN_SUBSEG) {
			a.gridLocW[BackgroundReferenceEstimator.LOCW_SEG_OK_END + s] = nOk.toDouble()
			continue
		}

		// Filter p_hand strictly per clean contiguous sub-segment -> trkBufB[ARM_PHF_OFF..]
		for (axis in 0 until 3) {
			for (i in 0 until nSeg) {
				if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				a.filtFwd[i] = if (a.segUpY7[segOff + i].toInt() != 0) {
					a.ringHandPos[ringIdx(segSeq0 + i) * 6 + handOff + axis].toDouble()
				} else {
					0.0
				}
			}
			if (!zpFiltFiltMasked1ChPaced(
					a, segSeq0, nSeg, a.segUpY7, segOff, BackgroundReferenceEstimator.ARM_MIN_CLEAN_SUBSEG,
					dtMed, tau4, BackgroundReferenceEstimator.Z_BUTTER, BackgroundReferenceEstimator.GAP_RESET_S, epoch, paced, startSeq,
				)
			) {
				return false
			}
			for (j in jStart until jEnd) {
				if ((j and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				a.trkBufB[BackgroundReferenceEstimator.ARM_PHF_OFF + j * 3 + axis] = a.filtFwd[(j shl 1) - segOff].toFloat()
			}
		}

		// Filter raw R_ua col 1 (up-axis -> u_arm = -col1) -> trkBufB[ARM_UARM_OFF..]
		for (axis in 0 until 3) {
			val elem = axis * 3 + 1
			for (i in 0 until nSeg) {
				if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				a.filtFwd[i] = unpackQuat3MatElem(a.ringImuQ3, ringIdx(segSeq0 + i) * 27 + armSlot * 3, elem)
			}
			if (!zpFiltFilt1ChPaced(a, segSeq0, nSeg, dtMed, tau4, BackgroundReferenceEstimator.Z_BUTTER, BackgroundReferenceEstimator.GAP_RESET_S, epoch, paced, startSeq)) return false
			for (j in jStart until jEnd) {
				if ((j and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				a.trkBufB[BackgroundReferenceEstimator.ARM_UARM_OFF + j * 3 + axis] = a.filtFwd[(j shl 1) - segOff].toFloat()
			}
		}

		// Pack valid 25 Hz geometry into trkBufA (12 floats/sample) with initial G3 reach & filtered speed gate
		var prevValidT = -1e9
		var prevPhx = 0.0
		var prevPhy = 0.0
		var prevPhz = 0.0
		for (j in jStart until jEnd) {
			if ((j and 31) == 0 && checkAbortNow(paced, epoch, startSeq)) return false
			val winI = j shl 1
			if (a.segUpY7[winI].toInt() == 0) continue
			val rIdx = ringIdx(startSeq + winI)
			val rfl = a.ringFlags[rIdx]
			val sfl = a.segFlags[winI].toInt()
			if ((rfl and armFreshBit) == 0 || (rfl and chFreshBit) == 0) continue
			if ((sfl and (BackgroundReferenceEstimator.SFLAG_BAD_GLOBAL or BackgroundReferenceEstimator.SFLAG_SIT or BackgroundReferenceEstimator.SFLAG_KNEEL or BackgroundReferenceEstimator.SFLAG_LIE)) != 0) continue

			val pnkx = a.hmdAhf[j * 3 + 0].toDouble()
			val pnky = a.hmdAhf[j * 3 + 1].toDouble()
			val pnkz = a.hmdAhf[j * 3 + 2].toDouble()
			val phx = a.trkBufB[BackgroundReferenceEstimator.ARM_PHF_OFF + j * 3 + 0].toDouble()
			val phy = a.trkBufB[BackgroundReferenceEstimator.ARM_PHF_OFF + j * 3 + 1].toDouble()
			val phz = a.trkBufB[BackgroundReferenceEstimator.ARM_PHF_OFF + j * 3 + 2].toDouble()
			val dnx = phx - pnkx
			val dny = phy - pnky
			val dnz = phz - pnkz
			if (sqrt(dnx * dnx + dny * dny + dnz * dnz) > maxNeckReach) continue

			val pshx = pnkx + (sgn * ws) * a.trkBufB[j * 3 + 0].toDouble() - sd * a.trkBufB[BackgroundReferenceEstimator.ARM_CH_COL1_OFF + j * 3 + 0].toDouble()
			val pshy = pnky + (sgn * ws) * a.trkBufB[j * 3 + 1].toDouble() - sd * a.trkBufB[BackgroundReferenceEstimator.ARM_CH_COL1_OFF + j * 3 + 1].toDouble()
			val pshz = pnkz + (sgn * ws) * a.trkBufB[j * 3 + 2].toDouble() - sd * a.trkBufB[BackgroundReferenceEstimator.ARM_CH_COL1_OFF + j * 3 + 2].toDouble()
			val hrx = phx - pshx
			val hry = phy - pshy
			val hrz = phz - pshz
			val dShH = sqrt(hrx * hrx + hry * hry + hrz * hrz)
			if (dShH < 0.10 || dShH > maxShReachInit) continue

			val tAbs = a.ringTSec[rIdx]
			val dtH = tAbs - prevValidT
			var okSpd = true
			if (prevValidT > -1e8 && dtH > 1e-4 && dtH <= 0.25) {
				val sdx = phx - prevPhx
				val sdy = phy - prevPhy
				val sdz = phz - prevPhz
				if (sqrt(sdx * sdx + sdy * sdy + sdz * sdz) / dtH > BackgroundReferenceEstimator.ARM_HMM_MAX_HAND_SPD_MS) okSpd = false
			}
			prevValidT = tAbs
			prevPhx = phx
			prevPhy = phy
			prevPhz = phz
			if (!okSpd) continue

			var ux = a.trkBufB[BackgroundReferenceEstimator.ARM_UARM_OFF + j * 3 + 0].toDouble()
			var uy = a.trkBufB[BackgroundReferenceEstimator.ARM_UARM_OFF + j * 3 + 1].toDouble()
			var uz = a.trkBufB[BackgroundReferenceEstimator.ARM_UARM_OFF + j * 3 + 2].toDouble()
			val un = sqrt(ux * ux + uy * uy + uz * uz)
			if (un > 1e-6) {
				val inv = 1.0 / un
				ux *= inv
				uy *= inv
				uz *= inv
			} else {
				ux = 0.0
				uy = 1.0
				uz = 0.0
			}
			val tiltDeg = acos(uy.coerceIn(-1.0, 1.0)) * BackgroundReferenceEstimator.RAD_TO_DEG
			val uax = -ux
			val uay = -uy
			val uaz = -uz
			val aVal = hrx * uax + hrz * uaz
			val bVal = hrx * uaz - hrz * uax
			val cVal = hrx * hrx + hry * hry + hrz * hrz + lUa * lUa - 2.0 * lUa * (hry * uay)
			val rAmp = hypot(aVal, bVal)
			val dMin = sqrt(max(1e-12, cVal - 2.0 * lUa * rAmp))
			val dMax = sqrt(max(1e-12, cVal + 2.0 * lUa * rAmp))

			if (nOk < BackgroundReferenceEstimator.MAX_CACHE) {
				val dst = nOk * BackgroundReferenceEstimator.ARM_PACK_STRIDE
				a.trkBufA[dst + 0] = (tAbs - tWinStart).toFloat()
				a.trkBufA[dst + 1] = aVal.toFloat()
				a.trkBufA[dst + 2] = bVal.toFloat()
				a.trkBufA[dst + 3] = cVal.toFloat()
				a.trkBufA[dst + 4] = tiltDeg.toFloat()
				a.trkBufA[dst + 5] = dShH.toFloat()
				a.trkBufA[dst + 6] = phx.toFloat()
				a.trkBufA[dst + 7] = phy.toFloat()
				a.trkBufA[dst + 8] = phz.toFloat()
				a.trkBufA[dst + 9] = j.toFloat()
				a.trkBufA[dst + 10] = dMin.toFloat()
				a.trkBufA[dst + 11] = dMax.toFloat()
				nOk++
			}
		}
		a.gridLocW[BackgroundReferenceEstimator.LOCW_SEG_OK_END + s] = nOk.toDouble()
	}

	// Partition latest chain segments into non-overlapping dt_bin = 8.0 s bins (M <= 46)
	var nBins = 0
	for (s in chainHead until nSegs) {
		if (!a.segValid[s] || nBins >= BackgroundReferenceEstimator.ARM_HMM_MAX_BINS) continue
		val segT0 = a.segTSess0[s]
		val segT1 = a.segTSess1[s]
		val dur = max(0.0, segT1 - segT0)
		val rawBins = max(1, ceil(max(dur, BackgroundReferenceEstimator.ARM_HMM_DT_BIN_S) / BackgroundReferenceEstimator.ARM_HMM_DT_BIN_S).toInt())
		val nBinsSeg = min(rawBins, BackgroundReferenceEstimator.ARM_HMM_MAX_BINS - nBins)
		val binW = if (dur > 1e-6) dur / nBinsSeg else BackgroundReferenceEstimator.ARM_HMM_DT_BIN_S
		val sOk0 = a.gridLocW[BackgroundReferenceEstimator.LOCW_SEG_OK_START + s].roundToInt()
		val sOk1 = a.gridLocW[BackgroundReferenceEstimator.LOCW_SEG_OK_END + s].roundToInt()
		var qCursor = sOk0
		for (b in 0 until nBinsSeg) {
			val tEdgeHi = (segT0 - tWinStart) + (b + 1) * binW
			val q0 = qCursor
			if (b == nBinsSeg - 1) {
				qCursor = sOk1
			} else {
				while (qCursor < sOk1 && a.trkBufA[qCursor * BackgroundReferenceEstimator.ARM_PACK_STRIDE].toDouble() < tEdgeHi) {
					qCursor++
				}
			}
			val q1 = qCursor
			val tRelMid = (b + 0.5) * binW
			val bmOff = BackgroundReferenceEstimator.HMM_BIN_META_OFF + nBins * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE
			a.gridObs[bmOff + BackgroundReferenceEstimator.BM_TSESS] = segT0 + tRelMid
			a.gridObs[bmOff + BackgroundReferenceEstimator.BM_TREL] = tRelMid
			a.gridObs[bmOff + BackgroundReferenceEstimator.BM_WEFF] = 0.0
			a.gridObs[bmOff + BackgroundReferenceEstimator.BM_SEG] = s.toDouble()
			a.gridObs[bmOff + BackgroundReferenceEstimator.BM_Q0] = q0.toDouble()
			a.gridObs[bmOff + BackgroundReferenceEstimator.BM_Q1] = q1.toDouble()
			a.gridObs[bmOff + BackgroundReferenceEstimator.BM_MED_RES] = 0.0
			a.gridObs[bmOff + BackgroundReferenceEstimator.BM_MAD_RES] = 0.0
			a.gridObs[bmOff + BackgroundReferenceEstimator.BM_THSM] = 0.0
			a.gridObs[bmOff + BackgroundReferenceEstimator.BM_SIGLOC] = 90.0
			a.gridObs[bmOff + BackgroundReferenceEstimator.BM_SLOC] = 0.0
			a.gridObs[bmOff + BackgroundReferenceEstimator.BM_MFAR] = 0.0
			a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_SWAP + nBins] = 0.0
			a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_HAS_RES + nBins] = 0.0
			a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_MED_ABS + nBins] = 0.0
			a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_G45_OK + nBins] = 0.0
			nBins++
		}
	}

	// Lightweight G4 + G5(b) bin pre-check ONCE per bin (independent of d_eff)
	var cleanG45Bins = 0
	for (m in 0 until nBins) {
		val g45 = evalArmBinG45Precheck(a, m, startSeq, armSlot, epoch, paced)
		if (g45 < 0) return false
		if (g45 > 0) {
			cleanG45Bins++
			a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_G45_OK + m] = 1.0
		} else {
			a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_G45_OK + m] = 0.0
		}
	}

	val metaOff = BackgroundReferenceEstimator.LOCW_ARM_DEFF_META + side * BackgroundReferenceEstimator.ARM_DEFF_META_STRIDE
	a.gridLocW[metaOff + BackgroundReferenceEstimator.ADM_NOK] = nOk.toDouble()
	a.gridLocW[metaOff + BackgroundReferenceEstimator.ADM_NBINS] = nBins.toDouble()
	a.gridLocW[metaOff + BackgroundReferenceEstimator.ADM_HOTPLUG] = if (hotPlugInChain) 1.0 else 0.0
	a.gridLocW[metaOff + BackgroundReferenceEstimator.ADM_CLEAN_G45_BINS] = cleanG45Bins.toDouble()
	return true
}

/**
 * Lightweight `d_eff`-independent `G4` (desk/stomach rest + sub-mm lock) and `G5(b)`
 * (IMU-vs-controller motion coherence) bin pre-check. Returns `1` on pass, `0` on fail,
 * `-1` on cooperative abort.
 */
internal fun BackgroundReferenceEstimator.evalArmBinG45Precheck(
	a: Arena,
	m: Int,
	startSeq: Long,
	armSlot: Int,
	epoch: Long,
	paced: Boolean,
	minStd: Double = 0.04,
): Int {
	val bmOff = BackgroundReferenceEstimator.HMM_BIN_META_OFF + m * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE
	val q0 = a.gridObs[bmOff + BackgroundReferenceEstimator.BM_Q0].roundToInt()
	val q1 = a.gridObs[bmOff + BackgroundReferenceEstimator.BM_Q1].roundToInt()
	val nRaw = q1 - q0
	if (nRaw < 5) return 0

	// G4: Desk-rest & stomach-rest rejection (std(p_hand_world) >= 0.04 && std(p_hand - p_neck) >= 0.04)
	var mWx = 0.0
	var mWy = 0.0
	var mWz = 0.0
	var mRx = 0.0
	var mRy = 0.0
	var mRz = 0.0
	for (q in q0 until q1) {
		if ((q and 31) == 0 && checkAbortNow(paced, epoch, startSeq)) return -1
		val o = q * BackgroundReferenceEstimator.ARM_PACK_STRIDE
		val phx = a.trkBufA[o + 6].toDouble()
		val phy = a.trkBufA[o + 7].toDouble()
		val phz = a.trkBufA[o + 8].toDouble()
		val j = a.trkBufA[o + 9].toInt()
		val rx = phx - a.hmdAhf[j * 3 + 0].toDouble()
		val ry = phy - a.hmdAhf[j * 3 + 1].toDouble()
		val rz = phz - a.hmdAhf[j * 3 + 2].toDouble()
		mWx += phx
		mWy += phy
		mWz += phz
		mRx += rx
		mRy += ry
		mRz += rz
	}
	val invRaw = 1.0 / nRaw
	mWx *= invRaw
	mWy *= invRaw
	mWz *= invRaw
	mRx *= invRaw
	mRy *= invRaw
	mRz *= invRaw
	var varW = 0.0
	var varR = 0.0
	for (q in q0 until q1) {
		if ((q and 31) == 0 && checkAbortNow(paced, epoch, startSeq)) return -1
		val o = q * BackgroundReferenceEstimator.ARM_PACK_STRIDE
		val phx = a.trkBufA[o + 6].toDouble()
		val phy = a.trkBufA[o + 7].toDouble()
		val phz = a.trkBufA[o + 8].toDouble()
		val j = a.trkBufA[o + 9].toInt()
		val dxw = phx - mWx
		val dyw = phy - mWy
		val dzw = phz - mWz
		varW += dxw * dxw + dyw * dyw + dzw * dzw
		val dxr = (phx - a.hmdAhf[j * 3 + 0].toDouble()) - mRx
		val dyr = (phy - a.hmdAhf[j * 3 + 1].toDouble()) - mRy
		val dzr = (phz - a.hmdAhf[j * 3 + 2].toDouble()) - mRz
		varR += dxr * dxr + dyr * dyr + dzr * dzr
	}
	if (sqrt(varW * invRaw) < minStd || sqrt(varR * invRaw) < minStd) return 0

	// G4 sub-mm lock check: maxSpread(p_hand) < 0.002 m over >= 1.5 s while deltaAng(UA) > 10 deg or disp(HMD) > 0.03 m
	var qs = q0
	while (qs < q1) {
		if (checkAbortNow(paced, epoch, startSeq)) return -1
		val tS = a.trkBufA[qs * BackgroundReferenceEstimator.ARM_PACK_STRIDE].toDouble()
		var qe = qs + 1
		while (qe < q1 && (a.trkBufA[qe * BackgroundReferenceEstimator.ARM_PACK_STRIDE].toDouble() - tS) < 1.5) qe++
		if (qe < q1 && (qe - qs) >= 10) {
			var minX = 1e9
			var maxX = -1e9
			var minY = 1e9
			var maxY = -1e9
			var minZ = 1e9
			var maxZ = -1e9
			for (q in qs..qe) {
				val o = q * BackgroundReferenceEstimator.ARM_PACK_STRIDE
				val px = a.trkBufA[o + 6].toDouble()
				val py = a.trkBufA[o + 7].toDouble()
				val pz = a.trkBufA[o + 8].toDouble()
				if (px < minX) minX = px
				if (px > maxX) maxX = px
				if (py < minY) minY = py
				if (py > maxY) maxY = py
				if (pz < minZ) minZ = pz
				if (pz > maxZ) maxZ = pz
			}
			val spread = max(maxX - minX, max(maxY - minY, maxZ - minZ))
			if (spread < 0.002) {
				val j0 = a.trkBufA[qs * BackgroundReferenceEstimator.ARM_PACK_STRIDE + 9].toInt()
				val j1 = a.trkBufA[qe * BackgroundReferenceEstimator.ARM_PACK_STRIDE + 9].toInt()
				val r0 = ringIdx(startSeq + (j0 shl 1))
				val r1 = ringIdx(startSeq + (j1 shl 1))
				val dUa = quatAngleDegFromUnit3(a.ringImuQ3, r0 * 27 + armSlot * 3, r1 * 27 + armSlot * 3)
				val hdx = a.ringHmdPos[r1 * 3 + 0].toDouble() - a.ringHmdPos[r0 * 3 + 0].toDouble()
				val hdy = a.ringHmdPos[r1 * 3 + 1].toDouble() - a.ringHmdPos[r0 * 3 + 1].toDouble()
				val hdz = a.ringHmdPos[r1 * 3 + 2].toDouble() - a.ringHmdPos[r0 * 3 + 2].toDouble()
				if (dUa > 10.0 || sqrt(hdx * hdx + hdy * hdy + hdz * hdz) > 0.03) return 0
			}
		}
		qs += 10
	}

	// G5(b): Quest Pro IMU-vs-controller motion coherence (hand translates >= 0.08 m over 2 s while UA & CHEST IMUs static)
	var qm = q0
	while (qm < q1) {
		if (checkAbortNow(paced, epoch, startSeq)) return -1
		val t0 = a.trkBufA[qm * BackgroundReferenceEstimator.ARM_PACK_STRIDE].toDouble()
		var q2 = qm + 1
		while (q2 < q1 && (a.trkBufA[q2 * BackgroundReferenceEstimator.ARM_PACK_STRIDE].toDouble() - t0) < 2.0) q2++
		if (q2 < q1 && (q2 - qm) >= 8) {
			val o0 = qm * BackgroundReferenceEstimator.ARM_PACK_STRIDE
			val o1 = q2 * BackgroundReferenceEstimator.ARM_PACK_STRIDE
			val j0 = a.trkBufA[o0 + 9].toInt()
			val j1 = a.trkBufA[o1 + 9].toInt()
			val drx = (a.trkBufA[o1 + 6] - a.hmdAhf[j1 * 3 + 0]) - (a.trkBufA[o0 + 6] - a.hmdAhf[j0 * 3 + 0])
			val dry = (a.trkBufA[o1 + 7] - a.hmdAhf[j1 * 3 + 1]) - (a.trkBufA[o0 + 7] - a.hmdAhf[j0 * 3 + 1])
			val drz = (a.trkBufA[o1 + 8] - a.hmdAhf[j1 * 3 + 2]) - (a.trkBufA[o0 + 8] - a.hmdAhf[j0 * 3 + 2])
			if (sqrt((drx * drx + dry * dry + drz * drz).toDouble()) >= 0.08) {
				val r0 = ringIdx(startSeq + (j0 shl 1))
				val r1 = ringIdx(startSeq + (j1 shl 1))
				val dAngUa = quatAngleDegFromUnit3(a.ringImuQ3, r0 * 27 + armSlot * 3, r1 * 27 + armSlot * 3)
				if (dAngUa < 4.0) {
					var maxW = 0.0
					var qStep = qm + 1
					while (qStep <= q2) {
						val jP = a.trkBufA[(qStep - 1) * BackgroundReferenceEstimator.ARM_PACK_STRIDE + 9].toInt()
						val jC = a.trkBufA[qStep * BackgroundReferenceEstimator.ARM_PACK_STRIDE + 9].toInt()
						val rP = ringIdx(startSeq + (jP shl 1))
						val rC = ringIdx(startSeq + (jC shl 1))
						val dtS = a.ringTSec[rC] - a.ringTSec[rP]
						if (dtS > 1e-4 && dtS <= 0.25) {
							val wUa = quatAngleDegFromUnit3(a.ringImuQ3, rP * 27 + armSlot * 3, rC * 27 + armSlot * 3) / dtS
							val wCh = quatAngleDegFromUnit3(a.ringImuQ3, rP * 27 + 2 * 3, rC * 27 + 2 * 3) / dtS
							val wm = max(wUa, wCh)
							if (wm > maxW) maxW = wm
							if (maxW >= 8.0) break
						}
						qStep += 2
					}
					if (maxW < 8.0) return 0
				}
			}
		}
		qm += 12
	}
	return 1
}

/**
 * Evaluates exact coarse-angle `min_phi` Cauchy loss across the `1 cm` `d_eff` grid for
 * `a.huberActIdx[0 until nSub]`, caching `sqrt(arg)` per angle in `a.sortBuf` (21x fewer sqrts).
 */
internal fun BackgroundReferenceEstimator.evalArmDeffSubsetCurve(
	a: Arena,
	nSub: Int,
	lUa: Double,
	dLo: Double,
	nGrid: Int,
	outCurveOff: Int,
	epoch: Long,
	paced: Boolean,
	startSeq: Long,
): Boolean {
	for (di in 0 until nGrid) a.gridLocW[outCurveOff + di] = 1e30
	val delta = BackgroundReferenceEstimator.ARM_HMM_CAUCHY_DELTA_M
	val d2 = delta * delta
	val invD2 = 1.0 / d2
	val twoLua = 2.0 * lUa
	val invNSub = 1.0 / nSub
	var k = 0
	while (k < BackgroundReferenceEstimator.ARM_HMM_K) {
		if (checkAbortNow(paced, epoch, startSeq)) return false
		val cg = BackgroundReferenceEstimator.ARM_HMM_COS[k]
		val sg = BackgroundReferenceEstimator.ARM_HMM_SIN[k]
		for (u in 0 until nSub) {
			val o = a.huberActIdx[u] * BackgroundReferenceEstimator.ARM_PACK_STRIDE
			val arg = a.trkBufA[o + 3].toDouble() - twoLua * (a.trkBufA[o + 1].toDouble() * cg + a.trkBufA[o + 2].toDouble() * sg)
			a.sortBuf[u] = sqrt(max(1e-12, arg))
		}
		for (di in 0 until nGrid) {
			if ((di and 3) == 0 && checkAbortNow(paced, epoch, startSeq)) return false
			val dC = dLo + di * 0.01
			var sumRho = 0.0
			for (u in 0 until nSub) {
				val r = a.sortBuf[u] - dC
				sumRho += d2 * ln1p((r * r) * invD2)
			}
			val meanRho = sumRho * invNSub
			if (meanRho < a.gridLocW[outCurveOff + di]) a.gridLocW[outCurveOff + di] = meanRho
		}
		k += 2 // 4 deg coarse step matching ref_v3_2
	}
	return true
}

/**
 * Computes per-segment `min_phi` Cauchy loss curve over `G45`-passing (or all) bins with
 * `tMinRel <= tRel < tMaxRel`. Returns effective duration in seconds (`>= 0.0`), `-1.0` if
 * `< 15` samples pass, or `Double.NaN` on cooperative abort.
 */
internal fun BackgroundReferenceEstimator.computeArmDeffCurveFromBins(
	a: Arena,
	chainHead: Int,
	nSegs: Int,
	nBins: Int,
	onlyG45: Boolean,
	tMinRel: Double,
	tMaxRel: Double,
	lUa: Double,
	lLa: Double,
	dLo: Double,
	nGrid: Int,
	outCurveOff: Int,
	epoch: Long,
	paced: Boolean,
	startSeq: Long,
): Double {
	val dRef = lLa + BackgroundReferenceEstimator.ARM_HMM_GRIP_CTRL_M
	val dMaxFixed = sqrt(lUa * lUa + dRef * dRef + 2.0 * lUa * dRef * BackgroundReferenceEstimator.COS_40_DEG)
	val dMinFixed = max(0.10, abs(lUa - lLa) + 0.04)
	val maxSub = min(BackgroundReferenceEstimator.HUBER_CAP, BackgroundReferenceEstimator.SORT_BUF_CAP)

	var nPassTotal = 0
	var nSegWithPass = 0
	var lastCountedSeg = -1
	for (m in 0 until nBins) {
		if (onlyG45 && a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_G45_OK + m] < 0.5) continue
		val bmOff = BackgroundReferenceEstimator.HMM_BIN_META_OFF + m * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE
		val q0 = a.gridObs[bmOff + BackgroundReferenceEstimator.BM_Q0].roundToInt()
		val q1 = a.gridObs[bmOff + BackgroundReferenceEstimator.BM_Q1].roundToInt()
		val bSeg = a.gridObs[bmOff + BackgroundReferenceEstimator.BM_SEG].roundToInt()
		for (q in q0 until q1) {
			if ((q and 63) == 0 && checkAbort(paced, epoch, startSeq)) return Double.NaN
			val o = q * BackgroundReferenceEstimator.ARM_PACK_STRIDE
			val tq = a.trkBufA[o + 0].toDouble()
			if (tq < tMinRel || tq >= tMaxRel) continue
			val tilt = a.trkBufA[o + 4].toDouble()
			val dSh = a.trkBufA[o + 5].toDouble()
			val dSpan = a.trkBufA[o + 11].toDouble() - a.trkBufA[o + 10].toDouble()
			if (tilt >= BackgroundReferenceEstimator.ARM_HMM_TILT_MIN_DEG && dSh in dMinFixed..dMaxFixed && dSpan >= BackgroundReferenceEstimator.ARM_HMM_D_SPAN_MIN_M) {
				nPassTotal++
				if (bSeg != lastCountedSeg) {
					nSegWithPass++
					lastCountedSeg = bSeg
				}
			}
		}
	}
	if (nPassTotal < 15) return -1.0

	// Multi-segment chain: solve separate min_phi per rc segment to eliminate yaw-reset smearing
	if (nSegWithPass > 1) {
		for (di in 0 until nGrid) a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_SEG_ACC + di] = 0.0
		var wTot = 0.0
		var durTot = 0.0
		for (s in chainHead until nSegs) {
			var nPassSeg = 0
			var firstTSeg = 0.0
			var lastTSeg = 0.0
			for (m in 0 until nBins) {
				if (onlyG45 && a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_G45_OK + m] < 0.5) continue
				val bmOff = BackgroundReferenceEstimator.HMM_BIN_META_OFF + m * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE
				if (a.gridObs[bmOff + BackgroundReferenceEstimator.BM_SEG].roundToInt() != s) continue
				val q0 = a.gridObs[bmOff + BackgroundReferenceEstimator.BM_Q0].roundToInt()
				val q1 = a.gridObs[bmOff + BackgroundReferenceEstimator.BM_Q1].roundToInt()
				for (q in q0 until q1) {
					if ((q and 63) == 0 && checkAbort(paced, epoch, startSeq)) return Double.NaN
					val o = q * BackgroundReferenceEstimator.ARM_PACK_STRIDE
					val tq = a.trkBufA[o + 0].toDouble()
					if (tq < tMinRel || tq >= tMaxRel) continue
					val tilt = a.trkBufA[o + 4].toDouble()
					val dSh = a.trkBufA[o + 5].toDouble()
					val dSpan = a.trkBufA[o + 11].toDouble() - a.trkBufA[o + 10].toDouble()
					if (tilt >= BackgroundReferenceEstimator.ARM_HMM_TILT_MIN_DEG && dSh in dMinFixed..dMaxFixed && dSpan >= BackgroundReferenceEstimator.ARM_HMM_D_SPAN_MIN_M) {
						if (nPassSeg == 0) firstTSeg = tq
						lastTSeg = tq
						nPassSeg++
					}
				}
			}
			if (nPassSeg < 10) continue
			val stride = max(1, nPassSeg / 150)
			var nSub = 0
			var seen = 0
			for (m in 0 until nBins) {
				if (onlyG45 && a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_G45_OK + m] < 0.5) continue
				val bmOff = BackgroundReferenceEstimator.HMM_BIN_META_OFF + m * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE
				if (a.gridObs[bmOff + BackgroundReferenceEstimator.BM_SEG].roundToInt() != s) continue
				val q0 = a.gridObs[bmOff + BackgroundReferenceEstimator.BM_Q0].roundToInt()
				val q1 = a.gridObs[bmOff + BackgroundReferenceEstimator.BM_Q1].roundToInt()
				for (q in q0 until q1) {
					if ((q and 63) == 0 && checkAbort(paced, epoch, startSeq)) return Double.NaN
					val o = q * BackgroundReferenceEstimator.ARM_PACK_STRIDE
					val tq = a.trkBufA[o + 0].toDouble()
					if (tq < tMinRel || tq >= tMaxRel) continue
					val tilt = a.trkBufA[o + 4].toDouble()
					val dSh = a.trkBufA[o + 5].toDouble()
					val dSpan = a.trkBufA[o + 11].toDouble() - a.trkBufA[o + 10].toDouble()
					if (tilt >= BackgroundReferenceEstimator.ARM_HMM_TILT_MIN_DEG && dSh in dMinFixed..dMaxFixed && dSpan >= BackgroundReferenceEstimator.ARM_HMM_D_SPAN_MIN_M) {
						if ((seen % stride) == 0 && nSub < maxSub) a.huberActIdx[nSub++] = q
						seen++
					}
				}
			}
			if (nSub < 10) continue
			if (!evalArmDeffSubsetCurve(a, nSub, lUa, dLo, nGrid, BackgroundReferenceEstimator.LOCW_ARM_SUB_CURVE, epoch, paced, startSeq)) {
				return Double.NaN
			}
			val durS = max(0.0, lastTSeg - firstTSeg)
			val wS = max(1.0, durS / 8.0)
			for (di in 0 until nGrid) {
				a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_SEG_ACC + di] += wS * a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_SUB_CURVE + di]
			}
			wTot += wS
			durTot += durS
		}
		if (wTot > 0.0) {
			val invW = 1.0 / wTot
			for (di in 0 until nGrid) a.gridLocW[outCurveOff + di] = a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_SEG_ACC + di] * invW
			return durTot
		}
	}

	// Single segment (or fallback when every individual segment had < 10 samples)
	val stride = max(1, nPassTotal / 150)
	var nSub = 0
	var seen = 0
	var firstT = 0.0
	var lastT = 0.0
	for (m in 0 until nBins) {
		if (onlyG45 && a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_G45_OK + m] < 0.5) continue
		val bmOff = BackgroundReferenceEstimator.HMM_BIN_META_OFF + m * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE
		val q0 = a.gridObs[bmOff + BackgroundReferenceEstimator.BM_Q0].roundToInt()
		val q1 = a.gridObs[bmOff + BackgroundReferenceEstimator.BM_Q1].roundToInt()
		for (q in q0 until q1) {
			if ((q and 63) == 0 && checkAbort(paced, epoch, startSeq)) return Double.NaN
			val o = q * BackgroundReferenceEstimator.ARM_PACK_STRIDE
			val tq = a.trkBufA[o + 0].toDouble()
			if (tq < tMinRel || tq >= tMaxRel) continue
			val tilt = a.trkBufA[o + 4].toDouble()
			val dSh = a.trkBufA[o + 5].toDouble()
			val dSpan = a.trkBufA[o + 11].toDouble() - a.trkBufA[o + 10].toDouble()
			if (tilt >= BackgroundReferenceEstimator.ARM_HMM_TILT_MIN_DEG && dSh in dMinFixed..dMaxFixed && dSpan >= BackgroundReferenceEstimator.ARM_HMM_D_SPAN_MIN_M) {
				if (seen == 0) firstT = tq
				lastT = tq
				if ((seen % stride) == 0 && nSub < maxSub) a.huberActIdx[nSub++] = q
				seen++
			}
		}
	}
	if (nSub < 10) return -1.0
	if (!evalArmDeffSubsetCurve(a, nSub, lUa, dLo, nGrid, outCurveOff, epoch, paced, startSeq)) {
		return Double.NaN
	}
	return max(0.0, lastT - firstT)
}

internal fun BackgroundReferenceEstimator.minimizeDeffGridParabolic(
	buf: DoubleArray,
	off: Int,
	nGrid: Int,
	dLo: Double,
	dHi: Double,
	scale: Double,
): Double {
	var bestIdx = 0
	var bestVal = buf[off] * scale
	for (di in 1 until nGrid) {
		val v = buf[off + di] * scale
		if (v < bestVal) {
			bestVal = v
			bestIdx = di
		}
	}
	var dBest = dLo + bestIdx * 0.01
	if (bestIdx > 0 && bestIdx < nGrid - 1) {
		val y0 = buf[off + bestIdx - 1] * scale
		val y1 = buf[off + bestIdx] * scale
		val y2 = buf[off + bestIdx + 1] * scale
		val denom = y0 - 2.0 * y1 + y2
		if (denom > 1e-12) {
			dBest += (0.5 * (y0 - y2) / denom).coerceIn(-0.5, 0.5) * 0.01
		}
	}
	return dBest.coerceIn(dLo, dHi)
}

internal fun BackgroundReferenceEstimator.minimizeCombinedDeffWithPrior(
	a: Arena,
	numBufOff: Int,
	wUse: Double,
	addOtherCombOff: Int,
	otherWeight: Double,
	lLa: Double,
	dLo: Double,
	dHi: Double,
	nGrid: Int,
): Double {
	val sigG2 = BackgroundReferenceEstimator.ARM_HMM_SIGMA_GEOM_M * BackgroundReferenceEstimator.ARM_HMM_SIGMA_GEOM_M
	val priorScale = 2.0 * sigG2 / max(wUse, 1.0)
	val invW = 1.0 / max(wUse, 1e-12)
	for (di in 0 until nGrid) {
		val dC = dLo + di * 0.01
		val gOff = dC - lLa
		val zCtrl = (gOff - BackgroundReferenceEstimator.ARM_HMM_GRIP_CTRL_M) / BackgroundReferenceEstimator.ARM_HMM_GRIP_CTRL_SIG_M
		val zHand = (gOff - BackgroundReferenceEstimator.ARM_HMM_GRIP_HAND_M) / BackgroundReferenceEstimator.ARM_HMM_GRIP_HAND_SIG_M
		val priorPen = min(0.5 * zCtrl * zCtrl, 0.5 * zHand * zHand + 2.5) * priorScale
		val numDi = if (addOtherCombOff >= 0) {
			a.gridLocW[numBufOff + di] + otherWeight * a.gridLocW[addOtherCombOff + di]
		} else {
			a.gridLocW[numBufOff + di]
		}
		a.gridLocW[BackgroundReferenceEstimator.LOCW_DEFF_SCORES + di] = numDi * invW + priorPen
	}
	return minimizeDeffGridParabolic(a.gridLocW, BackgroundReferenceEstimator.LOCW_DEFF_SCORES, nGrid, dLo, dHi, 1.0)
}

/**
 * Wave 4A `F4_G45_acc24_halfLR` per-arm `d_eff` curve builder: evaluates `G45`-clean per-segment
 * `winCurve` and exiting-slice `exitCurve`, guards accumulated history against resets/hot-plugs/
 * `> 5.5 cm` mode switches, and computes single-arm combined curves + `singleD` into `gridLocW`.
 */
internal fun BackgroundReferenceEstimator.computeArmDeffWindowCurves(
	a: Arena,
	side: Int,
	chainHead: Int,
	nSegs: Int,
	nBins: Int,
	tWinStart: Double,
	tNextStartSess: Double,
	useWarmStart: Boolean,
	isFirstResetAnchor: Boolean,
	hotPlugInChain: Boolean,
	lUa: Double,
	lLa: Double,
	dLo: Double,
	dHi: Double,
	nGrid: Int,
	epoch: Long,
	paced: Boolean,
	startSeq: Long,
): Boolean {
	val base = side * BackgroundReferenceEstimator.ARM_DEFF_GRID_MAX
	val snapBase = BackgroundReferenceEstimator.LOCW_ARM_ACC_SNAP_LOSS + base
	val winBase = BackgroundReferenceEstimator.LOCW_ARM_WIN_CURVE + base
	val exitBase = BackgroundReferenceEstimator.LOCW_ARM_EXIT_CURVE + base
	val combBase = BackgroundReferenceEstimator.LOCW_ARM_COMB_NUM + base
	val metaOff = BackgroundReferenceEstimator.LOCW_ARM_DEFF_META + side * BackgroundReferenceEstimator.ARM_DEFF_META_STRIDE
	val cleanG45Bins = a.gridLocW[metaOff + BackgroundReferenceEstimator.ADM_CLEAN_G45_BINS].roundToInt()

	// 1. Current-window per-segment curve strictly over G45-passing bins (fallback to all bins only if < 15 pass)
	val durG45 = computeArmDeffCurveFromBins(
		a, chainHead, nSegs, nBins, onlyG45 = true, tMinRel = 0.0, tMaxRel = Double.POSITIVE_INFINITY,
		lUa = lUa, lLa = lLa, dLo = dLo, nGrid = nGrid, outCurveOff = winBase,
		epoch = epoch, paced = paced, startSeq = startSeq,
	)
	if (durG45.isNaN()) return false
	val hasG45Curve = durG45 >= 0.0
	var winDur = durG45
	var hasWinCurve = hasG45Curve
	if (!hasG45Curve) {
		val durAll = computeArmDeffCurveFromBins(
			a, chainHead, nSegs, nBins, onlyG45 = false, tMinRel = 0.0, tMaxRel = Double.POSITIVE_INFINITY,
			lUa = lUa, lLa = lLa, dLo = dLo, nGrid = nGrid, outCurveOff = winBase,
			epoch = epoch, paced = paced, startSeq = startSeq,
		)
		if (durAll.isNaN()) return false
		if (durAll >= 0.0) {
			winDur = durAll
			hasWinCurve = true
		}
	}

	// 2. Exiting-slice G45 curve (snapLastExitedTSec <= t < tNextStartSess, zero double-counting across strides)
	val snapLastExitedTSec = a.snapLastExitedTSec
	val exitMinRel = if (snapLastExitedTSec > -1e8 && snapLastExitedTSec > tWinStart) {
		snapLastExitedTSec - tWinStart
	} else {
		0.0
	}
	var exitW = 0.0
	if (useWarmStart &&
		tNextStartSess > tWinStart + 1.0 &&
		tNextStartSess > snapLastExitedTSec + 1.0 &&
		hasG45Curve
	) {
		val durEx = computeArmDeffCurveFromBins(
			a, chainHead, nSegs, nBins, onlyG45 = true,
			tMinRel = exitMinRel, tMaxRel = tNextStartSess - tWinStart,
			lUa = lUa, lLa = lLa, dLo = dLo, nGrid = nGrid, outCurveOff = exitBase,
			epoch = epoch, paced = paced, startSeq = startSeq,
		)
		if (durEx.isNaN()) return false
		if (durEx >= 0.0) {
			val strideS = a.snapSolveStrideS
			val minExitW = 0.5 * min(1.0, max(1.0, strideS) / 30.0)
			exitW = max(minExitW, min(max(30.0, strideS), durEx) / 10.0)
		}
	}

	// 3. Validate snapshotted accumulator & apply > 5.5 cm mode-switch divergence guard
	var accW = a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_ACC_SNAP_W + side]
	var accCleared = false
	var hardClear = false
	if (!useWarmStart || isFirstResetAnchor || hotPlugInChain) {
		if (hotPlugInChain && accW > 0.0) {
			accCleared = true
			hardClear = true
		}
		accW = 0.0
		for (di in 0 until nGrid) a.gridLocW[snapBase + di] = 0.0
	} else if (accW > 0.0) {
		val snapDLo = a.gridLocW[snapBase + BackgroundReferenceEstimator.ARM_DEFF_GRID_MAX - 1]
		if (!snapDLo.isFinite() || abs(snapDLo - dLo) > 0.002) {
			accW = 0.0
			accCleared = true
			hardClear = true
			for (di in 0 until nGrid) a.gridLocW[snapBase + di] = 0.0
		}
	}

	var winW = 0.0
	var combW = 0.0
	var singleD = lLa + BackgroundReferenceEstimator.ARM_HMM_GRIP_CTRL_M
	var armCleanOk = false
	if (hasWinCurve) {
		winW = max(1.0, min(120.0, winDur) / 10.0)
		armCleanOk = cleanG45Bins >= BackgroundReferenceEstimator.ARM_DEFF_LR_MIN_G45_BINS && hasG45Curve
		if (accW > 0.5 && hasG45Curve && winW >= BackgroundReferenceEstimator.ARM_DEFF_DIV_GUARD_MIN_WIN_W) {
			val dAcc = minimizeDeffGridParabolic(a.gridLocW, snapBase, nGrid, dLo, dHi, 1.0 / accW)
			for (di in 0 until nGrid) {
				a.gridLocW[combBase + di] = winW * a.gridLocW[winBase + di]
			}
			val dCurReg = minimizeCombinedDeffWithPrior(a, combBase, winW, -1, 0.0, lLa, dLo, dHi, nGrid)
			if (abs(dCurReg - dAcc) > BackgroundReferenceEstimator.ARM_DEFF_DIV_GUARD_M) {
				accW = 0.0
				accCleared = true
				for (di in 0 until nGrid) a.gridLocW[snapBase + di] = 0.0
			}
		}
		if (accW > 0.0) {
			for (di in 0 until nGrid) {
				a.gridLocW[combBase + di] = a.gridLocW[snapBase + di] + winW * a.gridLocW[winBase + di]
			}
			combW = accW + winW
		} else {
			for (di in 0 until nGrid) {
				a.gridLocW[combBase + di] = winW * a.gridLocW[winBase + di]
			}
			combW = winW
		}
		singleD = minimizeCombinedDeffWithPrior(a, combBase, combW, -1, 0.0, lLa, dLo, dHi, nGrid)
	} else if (accW > 0.0) {
		for (di in 0 until nGrid) a.gridLocW[combBase + di] = a.gridLocW[snapBase + di]
		combW = accW
		singleD = minimizeCombinedDeffWithPrior(a, combBase, combW, -1, 0.0, lLa, dLo, dHi, nGrid)
	}

	a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_ACC_SNAP_W + side] = accW
	a.gridLocW[metaOff + BackgroundReferenceEstimator.ADM_WIN_W] = winW
	a.gridLocW[metaOff + BackgroundReferenceEstimator.ADM_EXIT_W] = exitW
	a.gridLocW[metaOff + BackgroundReferenceEstimator.ADM_COMB_W] = combW
	a.gridLocW[metaOff + BackgroundReferenceEstimator.ADM_SINGLE_D] = singleD
	a.gridLocW[metaOff + BackgroundReferenceEstimator.ADM_CLEAN_OK] = if (armCleanOk) 1.0 else 0.0
	a.gridLocW[metaOff + BackgroundReferenceEstimator.ADM_ACC_CLEARED] = if (accCleared) 1.0 else 0.0
	if (hardClear) {
		a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_ACC_CAND_ACT + side] = -1.0
	}
	return true
}

internal fun BackgroundReferenceEstimator.selectArmFinalDeff(
	a: Arena,
	side: Int,
	hasLeftArm: Boolean,
	hasRightArm: Boolean,
	useWarmStart: Boolean,
	isFirstResetAnchor: Boolean,
	hotPlugInChain: Boolean,
	snapDeffPrev: Double,
	lLa: Double,
	dLo: Double,
	dHi: Double,
	nGrid: Int,
): Double {
	val dRef = lLa + BackgroundReferenceEstimator.ARM_HMM_GRIP_CTRL_M
	val metaOff = BackgroundReferenceEstimator.LOCW_ARM_DEFF_META + side * BackgroundReferenceEstimator.ARM_DEFF_META_STRIDE
	val combW = a.gridLocW[metaOff + BackgroundReferenceEstimator.ADM_COMB_W]
	if (combW <= 0.0) {
		return if (useWarmStart && !isFirstResetAnchor && !hotPlugInChain && snapDeffPrev > 0.0) {
			snapDeffPrev.coerceIn(dLo, dHi)
		} else {
			dRef
		}
	}
	val other = 1 - side
	val otherMetaOff = BackgroundReferenceEstimator.LOCW_ARM_DEFF_META + other * BackgroundReferenceEstimator.ARM_DEFF_META_STRIDE
	val useLrPool = hasLeftArm &&
		hasRightArm &&
		a.gridLocW[metaOff + BackgroundReferenceEstimator.ADM_CLEAN_OK] > 0.5 &&
		a.gridLocW[otherMetaOff + BackgroundReferenceEstimator.ADM_CLEAN_OK] > 0.5 &&
		a.gridLocW[otherMetaOff + BackgroundReferenceEstimator.ADM_COMB_W] >= 1.0 &&
		abs(a.gridLocW[metaOff + BackgroundReferenceEstimator.ADM_SINGLE_D] - a.gridLocW[otherMetaOff + BackgroundReferenceEstimator.ADM_SINGLE_D]) <= BackgroundReferenceEstimator.ARM_DEFF_LR_GATE_M
	val combBase = BackgroundReferenceEstimator.LOCW_ARM_COMB_NUM + side * BackgroundReferenceEstimator.ARM_DEFF_GRID_MAX
	val otherCombBase = if (useLrPool) BackgroundReferenceEstimator.LOCW_ARM_COMB_NUM + other * BackgroundReferenceEstimator.ARM_DEFF_GRID_MAX else -1
	val wUse = if (useLrPool) combW + BackgroundReferenceEstimator.ARM_DEFF_LR_WEIGHT * a.gridLocW[otherMetaOff + BackgroundReferenceEstimator.ADM_COMB_W] else combW
	return minimizeCombinedDeffWithPrior(
		a, combBase, wUse, otherCombBase, BackgroundReferenceEstimator.ARM_DEFF_LR_WEIGHT, lLa, dLo, dHi, nGrid,
	)
}

/**
 * Continuous per-arm `d_eff` estimation matching `ref_v3_1` `_estimate_arm_chain_d_eff`
 * from `max(0.05, L_la - 0.06)` to `L_la + 0.145` (`1 cm` grid + parabolic interpolation,
 * Cauchy loss `delta = 0.055 m`, dual controller/optical prior + optional gentle continuity anchor).
 * Returns `Double.NaN` on cooperative abort.
 */
internal fun BackgroundReferenceEstimator.estimateArmDeff(
	a: Arena,
	qStart: Int,
	qEnd: Int,
	lUa: Double,
	lLa: Double,
	dEffPrev: Double,
	useContinuity: Boolean,
	epoch: Long,
	paced: Boolean,
	startSeq: Long,
): Double {
	val dRef = lLa + BackgroundReferenceEstimator.ARM_HMM_GRIP_CTRL_M
	val dLo = max(0.05, lLa - 0.06)
	val dHi = lLa + 0.145
	val dMaxFixed = sqrt(lUa * lUa + dRef * dRef + 2.0 * lUa * dRef * BackgroundReferenceEstimator.COS_40_DEG)
	val dMinFixed = max(0.10, abs(lUa - lLa) + 0.04)

	var nPass = 0
	var firstT = 0.0
	var lastT = 0.0
	for (q in qStart until qEnd) {
		if ((q and 63) == 0 && checkAbort(paced, epoch, startSeq)) return Double.NaN
		val o = q * BackgroundReferenceEstimator.ARM_PACK_STRIDE
		val tilt = a.trkBufA[o + 4].toDouble()
		val dSh = a.trkBufA[o + 5].toDouble()
		val dSpan = a.trkBufA[o + 11].toDouble() - a.trkBufA[o + 10].toDouble()
		if (tilt >= BackgroundReferenceEstimator.ARM_HMM_TILT_MIN_DEG && dSh in dMinFixed..dMaxFixed && dSpan >= BackgroundReferenceEstimator.ARM_HMM_D_SPAN_MIN_M) {
			val tq = a.trkBufA[o + 0].toDouble()
			if (nPass == 0) firstT = tq
			lastT = tq
			nPass++
		}
	}
	if (nPass < 15) return if (useContinuity && dEffPrev > 0.0) dEffPrev.coerceIn(dLo, dHi) else dRef

	val stride = max(1, nPass / 150)
	var nSub = 0
	var seen = 0
	for (q in qStart until qEnd) {
		val o = q * BackgroundReferenceEstimator.ARM_PACK_STRIDE
		val tilt = a.trkBufA[o + 4].toDouble()
		val dSh = a.trkBufA[o + 5].toDouble()
		val dSpan = a.trkBufA[o + 11].toDouble() - a.trkBufA[o + 10].toDouble()
		if (tilt >= BackgroundReferenceEstimator.ARM_HMM_TILT_MIN_DEG && dSh in dMinFixed..dMaxFixed && dSpan >= BackgroundReferenceEstimator.ARM_HMM_D_SPAN_MIN_M) {
			if ((seen % stride) == 0 && nSub < BackgroundReferenceEstimator.HUBER_CAP) {
				a.huberActIdx[nSub++] = q
			}
			seen++
		}
	}
	if (nSub < 10) return if (useContinuity && dEffPrev > 0.0) dEffPrev.coerceIn(dLo, dHi) else dRef

	val durEff = min(120.0, max(0.0, lastT - firstT))
	val wSum = max(1.0, durEff / 10.0)
	val delta = BackgroundReferenceEstimator.ARM_HMM_CAUCHY_DELTA_M
	val d2 = delta * delta
	val invD2 = 1.0 / d2
	val twoLua = 2.0 * lUa
	val sigG2 = BackgroundReferenceEstimator.ARM_HMM_SIGMA_GEOM_M * BackgroundReferenceEstimator.ARM_HMM_SIGMA_GEOM_M
	val invNSub = 1.0 / nSub

	val nGrid = (((dHi - dLo) / 0.01) + 1e-6).toInt() + 1
	val nGridClamped = min(nGrid, 64)
	var bestIdx = 0
	var bestScore = 1e30
	for (di in 0 until nGridClamped) {
		val dC = dLo + di * 0.01
		var minLoss = 1e30
		var g = 0
		var k = 0
		while (k < BackgroundReferenceEstimator.ARM_HMM_K) {
			if ((g and 3) == 0 && checkAbortNow(paced, epoch, startSeq)) return Double.NaN
			val cg = BackgroundReferenceEstimator.ARM_HMM_COS[k]
			val sg = BackgroundReferenceEstimator.ARM_HMM_SIN[k]
			var sumRho = 0.0
			for (u in 0 until nSub) {
				val o = a.huberActIdx[u] * BackgroundReferenceEstimator.ARM_PACK_STRIDE
				val arg = a.trkBufA[o + 3].toDouble() - twoLua * (a.trkBufA[o + 1].toDouble() * cg + a.trkBufA[o + 2].toDouble() * sg)
				val r = sqrt(max(1e-12, arg)) - dC
				sumRho += d2 * ln1p((r * r) * invD2)
			}
			val meanRho = sumRho * invNSub
			if (meanRho < minLoss) minLoss = meanRho
			k += 2 // 4 deg coarse step matching ref_v3_1
			g++
		}
		val gOff = dC - lLa
		val zCtrl = (gOff - BackgroundReferenceEstimator.ARM_HMM_GRIP_CTRL_M) / BackgroundReferenceEstimator.ARM_HMM_GRIP_CTRL_SIG_M
		val zHand = (gOff - BackgroundReferenceEstimator.ARM_HMM_GRIP_HAND_M) / BackgroundReferenceEstimator.ARM_HMM_GRIP_HAND_SIG_M
		val priorCtrl = 0.5 * zCtrl * zCtrl
		val priorHand = 0.5 * zHand * zHand + (if (useContinuity) 2.5 else 0.0)
		val priorScale = (if (useContinuity) 2.0 else 0.5) * sigG2 / wSum
		var priorPen = min(priorCtrl, priorHand) * priorScale
		if (useContinuity && dEffPrev > 0.0) {
			val zPrev = (dC - dEffPrev) / 0.030
			priorPen += 0.5 * zPrev * zPrev * priorScale
		}
		val score = minLoss + priorPen
		a.gridLocW[BackgroundReferenceEstimator.LOCW_DEFF_SCORES + di] = score
		if (score < bestScore) {
			bestScore = score
			bestIdx = di
		}
	}

	var dBest = dLo + bestIdx * 0.01
	if (bestIdx > 0 && bestIdx < nGridClamped - 1) {
		val y0 = a.gridLocW[BackgroundReferenceEstimator.LOCW_DEFF_SCORES + bestIdx - 1]
		val y1 = a.gridLocW[BackgroundReferenceEstimator.LOCW_DEFF_SCORES + bestIdx]
		val y2 = a.gridLocW[BackgroundReferenceEstimator.LOCW_DEFF_SCORES + bestIdx + 1]
		val denom = y0 - 2.0 * y1 + y2
		if (denom > 1e-12) {
			dBest += (0.5 * (y0 - y2) / denom).coerceIn(-0.5, 0.5) * 0.01
		}
	}
	return dBest.coerceIn(dLo, dHi)
}

internal fun BackgroundReferenceEstimator.selectArmBinSamples(a: Arena, q0: Int, q1: Int, lUa: Double, dEff: Double): Int {
	// G3: Per-frame physical arm reach, bent elbow (>= 40 deg), UA tilt (>= 22 deg), span >= 0.08 m, sphere intersection
	val dMaxReach = lUa + dEff + 0.15
	val dMaxBend = sqrt(lUa * lUa + dEff * dEff + 2.0 * lUa * dEff * BackgroundReferenceEstimator.COS_40_DEG)
	val dHiAllowed = min(dMaxBend, dMaxReach)
	val dMinBend = max(0.10, abs(lUa - dEff) + 0.04)
	var nPass = 0
	for (q in q0 until q1) {
		val o = q * BackgroundReferenceEstimator.ARM_PACK_STRIDE
		val tilt = a.trkBufA[o + 4].toDouble()
		val dSh = a.trkBufA[o + 5].toDouble()
		val dMin = a.trkBufA[o + 10].toDouble()
		val dMax = a.trkBufA[o + 11].toDouble()
		if (tilt >= BackgroundReferenceEstimator.ARM_HMM_TILT_MIN_DEG &&
			dSh >= dMinBend &&
			dSh <= dHiAllowed &&
			(dMax - dMin) >= BackgroundReferenceEstimator.ARM_HMM_D_SPAN_MIN_M &&
			dMin <= dEff + BackgroundReferenceEstimator.ARM_HMM_D_REACH_MARGIN_M &&
			dMax >= dEff - BackgroundReferenceEstimator.ARM_HMM_D_REACH_MARGIN_M
		) {
			nPass++
		}
	}
	if (nPass < 5) return nPass

	val stride = max(1, nPass / 60)
	var nUse = 0
	var seen = 0
	for (q in q0 until q1) {
		val o = q * BackgroundReferenceEstimator.ARM_PACK_STRIDE
		val tilt = a.trkBufA[o + 4].toDouble()
		val dSh = a.trkBufA[o + 5].toDouble()
		val dMin = a.trkBufA[o + 10].toDouble()
		val dMax = a.trkBufA[o + 11].toDouble()
		if (tilt >= BackgroundReferenceEstimator.ARM_HMM_TILT_MIN_DEG &&
			dSh >= dMinBend &&
			dSh <= dHiAllowed &&
			(dMax - dMin) >= BackgroundReferenceEstimator.ARM_HMM_D_SPAN_MIN_M &&
			dMin <= dEff + BackgroundReferenceEstimator.ARM_HMM_D_REACH_MARGIN_M &&
			dMax >= dEff - BackgroundReferenceEstimator.ARM_HMM_D_REACH_MARGIN_M
		) {
			if ((seen % stride) == 0 && nUse < BackgroundReferenceEstimator.HUBER_CAP) {
				a.huberActIdx[nUse++] = q
			}
			seen++
		}
	}
	return nPass
}

internal fun BackgroundReferenceEstimator.selectedSampleCount(nPass: Int): Int {
	val stride = max(1, nPass / 60)
	return min(BackgroundReferenceEstimator.HUBER_CAP, (nPass + stride - 1) / stride)
}

/**
 * Global 2x2 Schur fraction `sch_g = 1 - I_{psi,d}^2 / (I_{psi,psi} * I_{d,d})` (`out2[0]`) and
 * exact `(M+1)x(M+1)` block-Schur fraction `sch_blk = sum_m(I_{pp,m} - I_{pd,m}^2 / I_{dd,m}) / I_{pp}`
 * (`out2[1]`) across non-swapped Ch1 bins at each bin's smoothed MAP angle `BM_THSM`.
 * Strictly `0 B` Arena growth and `0 B/slice` allocation; returns `false` on cooperative abort.
 */
internal fun BackgroundReferenceEstimator.armCh1FisherSchurPairPacedImpl(
	a: Arena,
	nBins: Int,
	lUa: Double,
	out2: DoubleArray,
	epoch: Long,
	paced: Boolean,
	startSeq: Long,
): Boolean {
	if (!lUa.isFinite()) {
		out2[0] = 1.0
		out2[1] = 1.0
		return true
	}
	val d2 = BackgroundReferenceEstimator.ARM_HMM_CAUCHY_DELTA_M * BackgroundReferenceEstimator.ARM_HMM_CAUCHY_DELTA_M
	val id2 = 1.0 / d2
	val t2u = 2.0 * lUa
	var ipp = 0.0
	var ipd = 0.0
	var idd = 0.0
	var ippBlk = 0.0
	for (m in 0 until nBins) {
		if (checkAbortNow(paced, epoch, startSeq)) return false
		val wm = a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH1_WEFF + m]
		if (!(wm.isFinite() && wm > 0.0) || a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_SWAP + m] > 0.5) continue
		val bmo = BackgroundReferenceEstimator.HMM_BIN_META_OFF + m * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE
		val q0d = a.gridObs[bmo + BackgroundReferenceEstimator.BM_Q0]
		val q1d = a.gridObs[bmo + BackgroundReferenceEstimator.BM_Q1]
		if (!(q0d.isFinite() && q1d.isFinite())) continue
		val q0 = q0d.roundToInt()
		val q1 = q1d.roundToInt()
		if (q1 - q0 < 5) continue
		val dM = a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_DEFF_BINS + m]
		val psiM = a.gridObs[bmo + BackgroundReferenceEstimator.BM_THSM]
		if (!(dM.isFinite() && psiM.isFinite())) continue
		val nPass = selectArmBinSamples(a, q0, q1, lUa, dM)
		if (nPass < 5) continue
		val nUse = selectedSampleCount(nPass)
		if (nUse < 5) continue
		val ca = cos(psiM)
		val sa = sin(psiM)
		val sc = wm / nUse.toDouble()
		var bIpp = 0.0
		var bIpd = 0.0
		var bIdd = 0.0
		for (i in 0 until nUse) {
			val bo = a.huberActIdx[i] * BackgroundReferenceEstimator.ARM_PACK_STRIDE
			val av = a.trkBufA[bo + 1].toDouble()
			val bv = a.trkBufA[bo + 2].toDouble()
			val cv = a.trkBufA[bo + 3].toDouble()
			if (!(av.isFinite() && bv.isFinite() && cv.isFinite())) continue
			val r = sqrt(max(1e-12, cv - t2u * (av * ca + bv * sa)))
			val g = lUa * (av * sa - bv * ca) / r
			val res = r - dM
			val wc = 1.0 / (1.0 + res * res * id2)
			val w = sc * wc
			bIpp += w * g * g
			bIpd -= w * g
			bIdd += w
		}
		if (bIpp.isFinite() && bIpd.isFinite() && bIdd.isFinite()) {
			ipp += bIpp
			ipd += bIpd
			idd += bIdd
			if (bIpp > 1e-12 && bIdd > 1e-12) {
				val bEff = bIpp - (bIpd * bIpd) / bIdd
				if (bEff.isFinite() && bEff > 0.0) {
					ippBlk += bEff
				}
			}
		}
	}
	if (ipp.isFinite() && ipd.isFinite() && idd.isFinite() && ippBlk.isFinite() && ipp > 1e-12 && idd > 1e-12) {
		val sg = 1.0 - (ipd * ipd) / (ipp * idd)
		out2[0] = if (sg > 1.0) {
			1.0
		} else if (sg > 0.0) {
			sg
		} else {
			0.0
		}
		val sb = ippBlk / ipp
		out2[1] = if (sb > 1.0) {
			1.0
		} else if (sb > 0.0) {
			sb
		} else {
			0.0
		}
		return true
	}
	out2[0] = 1.0
	out2[1] = 1.0
	return true
}

internal fun BackgroundReferenceEstimator.armCh1FisherSchurPairImpl(
	a: Arena,
	nBins: Int,
	lUa: Double,
	out2: DoubleArray,
) {
	armCh1FisherSchurPairPacedImpl(a, nBins, lUa, out2, 0L, false, 0L)
}

/**
 * Backward-compatible global 2D Fisher Schur complement scalar wrapper (`sch_g`).
 * Strictly `0 B/slice` via `a.vec6B`.
 */
internal fun BackgroundReferenceEstimator.armCh1FisherSchurImpl(a: Arena, nBins: Int, lUa: Double): Double {
	armCh1FisherSchurPairImpl(a, nBins, lUa, a.vec6B)
	return a.vec6B[0]
}

/**
 * Unified G8 arm publication gate combining standard `G8` (`sig <= 10.0 deg`) and Ch1-only
 * non-collinear `G8_NC` (`sig <= 13.0 deg`). All NaN inputs fail closed.
 */
internal fun armG8GatePassesImpl(
	ab: Int,
	useEp: Boolean,
	ch2BinsUsed: Int,
	sb: Int,
	sloc: Double,
	sg: Double,
	mfar: Double,
	schG: Double,
	schBlk: Double,
	medRes: Double,
): Boolean {
	if ((ab >= 2 || useEp) &&
		sloc >= BackgroundReferenceEstimator.ARM_HMM_G8_SLOC_MIN &&
		sg <= BackgroundReferenceEstimator.ARM_HMM_G8_SIG_MAX_DEG &&
		mfar >= BackgroundReferenceEstimator.ARM_HMM_G8_MFAR_MIN_NATS
	) {
		return true
	}
	return ch2BinsUsed == 0 &&
		sb * 4 < ab &&
		ab >= BackgroundReferenceEstimator.ARM_G8_NC_AB_MIN &&
		schG >= BackgroundReferenceEstimator.ARM_G8_NC_SCH_G_MIN &&
		schBlk >= BackgroundReferenceEstimator.ARM_G8_NC_SCH_BLK_MIN &&
		medRes <= BackgroundReferenceEstimator.ARM_G8_NC_MED_RES_MAX_M &&
		sloc >= BackgroundReferenceEstimator.ARM_G8_NC_SLOC_MIN &&
		sg <= BackgroundReferenceEstimator.ARM_G8_NC_SIG_MAX_DEG &&
		mfar >= BackgroundReferenceEstimator.ARM_G8_NC_MFAR_MIN_NATS
}

/**
 * Unified V2_MIRAGE Cold Ch1 Block-Schur Mirage Guard + `V_SCH25_SCL` collinearity guard +
 * `G8_NC` Schur pair & median-residual preparation. Writes `[schGCur, schBlkCur, medResCur]`
 * into [out3] (`0 B` Arena growth, `0 B/slice` alloc).
 * Returns `1` if HMM re-ran, `0` if untouched, `-1` on cooperative abort.
 */
internal fun BackgroundReferenceEstimator.prepareArmCh1SchurAndMirageGuardImpl(
	a: Arena,
	side: Int,
	armSlot: Int,
	lastSeg: Int,
	nBins: Int,
	activeBins: Int,
	swappedBins: Int,
	abCh1: Int,
	ch2BinsUsed: Int,
	pubSLoc: Double,
	pubSigLoc: Double,
	pubMFar: Double,
	pubThRad: Double,
	lUa: Double,
	isFirstResetAnchor: Boolean,
	canUseExitPrior: Boolean,
	snapPriorTSec: Double,
	tNextStartSess: Double,
	useWarmStart: Boolean,
	epoch: Long,
	paced: Boolean,
	startSeq: Long,
	out3: DoubleArray,
): Int {
	var schComputed = false
	var schGCur = 1.0
	var schBlkCur = 1.0
	var medResCur = 1.0
	if (ch2BinsUsed == 0 && swappedBins * 4 < activeBins && abCh1 >= BackgroundReferenceEstimator.ARM_G8_NC_AB_MIN) {
		var nMr = 0
		for (mm in 0 until nBins) {
			if (a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH1_WEFF + mm] > 0.0 &&
				a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_SWAP + mm] < 0.5 &&
				nMr < BackgroundReferenceEstimator.SORT_BUF_CAP
			) {
				a.sortBuf[nMr++] = a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_MED_ABS + mm]
			}
		}
		if (nMr >= 1) {
			medResCur = IkMath.medianInPlace(a.sortBuf, nMr)
		}
	}
	var reran = 0
	if (ch2BinsUsed == 0 && abCh1 >= 1) {
		val psiPrevDeg: Double
		val isAnch: Boolean
		if ((a.snapArmStateFlags and BackgroundReferenceEstimator.APPLIED_ARM_STATE_VALID) != 0) {
			psiPrevDeg = heldArmYaw(a.snapHeldArmPair, side)
			isAnch = (a.snapArmStateFlags and (1 shl side)) != 0
		} else {
			val pub = liveResult
			val pubHas = pub.valid &&
				pub.rc == a.segRc[lastSeg] &&
				((pub.armCtrlActiveMask and (1 shl side)) != 0 || pub.obsState[armSlot] != BackgroundReferenceEstimator.OBS_UNOBSERVABLE)
			psiPrevDeg = if (pubHas) pub.psiBgDeg[armSlot] else 0.0
			isAnch = pubHas
		}
		if (!isAnch) {
			val stdOkP = armG8GatePassesImpl(
				activeBins, canUseExitPrior, ch2BinsUsed, swappedBins,
				pubSLoc, pubSigLoc, pubMFar, 0.0, 0.0, 1.0,
			)
			if (armG8GatePassesImpl(
					activeBins, canUseExitPrior, ch2BinsUsed, swappedBins,
					pubSLoc, pubSigLoc, pubMFar, 1.0, 1.0, medResCur,
				)
			) {
				if (!armCh1FisherSchurPairPacedImpl(a, nBins, lUa, a.vec6B, epoch, paced, startSeq)) return -1
				schGCur = a.vec6B[0]
				schBlkCur = a.vec6B[1]
				schComputed = true
				var sclUse = 1.0
				if (schGCur >= BackgroundReferenceEstimator.ARM_CH1_MIRAGE_SCH_G_MIN &&
					schBlkCur < BackgroundReferenceEstimator.ARM_CH1_MIRAGE_SCH_BLK_MAX
				) {
					sclUse = schBlkCur
				} else if (stdOkP) {
					val psiCandDeg = IkMath.wrapDeg(pubThRad * BackgroundReferenceEstimator.RAD_TO_DEG)
					if (abs(IkMath.wrapDeg(psiCandDeg - psiPrevDeg)) < BackgroundReferenceEstimator.ARM_CH1_SCHUR_GUARD_DPSI_DEG &&
						schGCur < BackgroundReferenceEstimator.ARM_CH1_SCHUR_GUARD_MAX
					) {
						sclUse = schGCur
					}
				}
				if (sclUse < 1.0) {
					for (mm in 0 until nBins) {
						if (a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH1_WEFF + mm] > 0.0 &&
							a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_SWAP + mm] < 0.5
						) {
							val lloM = BackgroundReferenceEstimator.HMM_LL_OFF + mm * BackgroundReferenceEstimator.ARM_HMM_K
							for (kk in 0 until BackgroundReferenceEstimator.ARM_HMM_K) {
								a.gridObs[lloM + kk] *= sclUse
							}
						}
					}
					if (!runArmCircularHmm1d(
							a, side, armSlot, nBins, isFirstResetAnchor, canUseExitPrior,
							snapPriorTSec, tNextStartSess, useWarmStart, epoch, paced, startSeq,
						)
					) {
						return -1
					}
					schComputed = false
					reran = 1
				}
			}
		}
	}
	if (ch2BinsUsed == 0 &&
		swappedBins * 4 < activeBins &&
		abCh1 >= BackgroundReferenceEstimator.ARM_G8_NC_AB_MIN &&
		medResCur <= BackgroundReferenceEstimator.ARM_G8_NC_MED_RES_MAX_M
	) {
		if (!schComputed) {
			if (!armCh1FisherSchurPairPacedImpl(a, nBins, lUa, a.vec6B, epoch, paced, startSeq)) return -1
			schGCur = a.vec6B[0]
			schBlkCur = a.vec6B[1]
		}
	} else {
		schGCur = 0.0
		schBlkCur = 0.0
	}
	out3[0] = schGCur
	out3[1] = schBlkCur
	out3[2] = medResCur
	return reran
}

/**
 * Event B (`V_SCH25_SCL`) 2D collinearity + magnitude cold-arm Ch1 guard.
 * Scales non-swapped Ch1 bin log-likelihoods by `schG` and re-runs `runArmCircularHmm1d`
 * when Ch2 contributed 0 bins, an unanchored arm proposes a `< 10 deg` step, and Ch1
 * `(psi, d_eff)` Schur complement is `< 0.25`.
 * Returns `1` if re-ran, `0` if untouched, `-1` on cooperative abort.
 */
internal fun BackgroundReferenceEstimator.maybeApplyArmCh1SchurGuardImpl(
	a: Arena,
	side: Int,
	armSlot: Int,
	lastSeg: Int,
	nBins: Int,
	abCh1: Int,
	ch2BinsUsed: Int,
	pubPass: Boolean,
	pubThRad: Double,
	lUa: Double,
	isFirstResetAnchor: Boolean,
	canUseExitPrior: Boolean,
	snapPriorTSec: Double,
	tNextStartSess: Double,
	useWarmStart: Boolean,
	epoch: Long,
	paced: Boolean,
	startSeq: Long,
): Int {
	if (ch2BinsUsed != 0 || abCh1 < 1 || !pubPass) return 0
	val psiPrevDeg: Double
	val isAnch: Boolean
	if ((a.snapArmStateFlags and BackgroundReferenceEstimator.APPLIED_ARM_STATE_VALID) != 0) {
		psiPrevDeg = heldArmYaw(a.snapHeldArmPair, side)
		isAnch = (a.snapArmStateFlags and (1 shl side)) != 0
	} else {
		val pub = liveResult
		val pubHas = pub.valid &&
			pub.rc == a.segRc[lastSeg] &&
			((pub.armCtrlActiveMask and (1 shl side)) != 0 || pub.obsState[armSlot] != BackgroundReferenceEstimator.OBS_UNOBSERVABLE)
		psiPrevDeg = if (pubHas) pub.psiBgDeg[armSlot] else 0.0
		isAnch = pubHas
	}
	if (isAnch) return 0
	val psiCandDeg = IkMath.wrapDeg(pubThRad * BackgroundReferenceEstimator.RAD_TO_DEG)
	if (abs(IkMath.wrapDeg(psiCandDeg - psiPrevDeg)) >= BackgroundReferenceEstimator.ARM_CH1_SCHUR_GUARD_DPSI_DEG) return 0
	val schG = armCh1FisherSchur(a, nBins, lUa)
	if (schG >= BackgroundReferenceEstimator.ARM_CH1_SCHUR_GUARD_MAX) return 0
	for (m in 0 until nBins) {
		if (a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH1_WEFF + m] > 0.0 && a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_SWAP + m] < 0.5) {
			val lloM = BackgroundReferenceEstimator.HMM_LL_OFF + m * BackgroundReferenceEstimator.ARM_HMM_K
			for (kk in 0 until BackgroundReferenceEstimator.ARM_HMM_K) {
				a.gridObs[lloM + kk] *= schG
			}
		}
	}
	if (!runArmCircularHmm1d(
			a, side, armSlot, nBins, isFirstResetAnchor, canUseExitPrior,
			snapPriorTSec, tNextStartSess, useWarmStart, epoch, paced, startSeq,
		)
	) {
		return -1
	}
	return 1
}

/** G6 evidence that the measurements may straddle a grip change. */
internal fun BackgroundReferenceEstimator.possibleGripSwitch(a: Arena, bins: Int): Boolean {
	var firstClean = Double.NaN
	var previousAbsolute = 0
	var previousRelative = 0
	for (i in 0 until bins) {
		val off = BackgroundReferenceEstimator.HMM_BIN_META_OFF + i * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE
		val quality = a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_HAS_RES + i]
		if (quality < 0.5 || a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_SWAP + i] > 0.5 || a.gridObs[off + BackgroundReferenceEstimator.BM_MAD_RES] > 0.015) {
			previousAbsolute = 0
			previousRelative = 0
			continue
		}
		val med = a.gridObs[off + BackgroundReferenceEstimator.BM_MED_RES]
		val failed = a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_MED_ABS + i] > 0.055 || quality >= 1.5
		val absolute = excursionSign(failed, med)
		if (absolute != 0 && absolute == previousAbsolute) return true
		previousAbsolute = absolute
		if (!firstClean.isFinite()) {
			if (!failed) firstClean = med
			continue
		}
		val relative = excursionSign(failed, med - firstClean)
		if (relative != 0 && relative == previousRelative) return true
		previousRelative = relative
	}
	return false
}

internal fun BackgroundReferenceEstimator.excursionSign(failed: Boolean, shift: Double): Int = when {
	!failed -> 0
	shift > 0.05 -> 1
	shift < -0.05 -> -1
	else -> 0
}

/** Runs after this side's HMM has finished using its likelihood/forward scratch. */
internal fun BackgroundReferenceEstimator.holdFirstArm(
	a: Arena,
	side: Int,
	bins: Int,
	lastSeg: Int,
	radius: Double,
	target: Double,
	sigma: Double,
	length: Double,
	forearm: Double,
	signedWidth: Double,
	shoulderDistance: Double,
): Boolean {
	val held = heldArmYaw(a.snapHeldArmPair, side)
	if (!ArmAcquisitionGuard.isUnresolved(held, target, sigma) || possibleGripSwitch(a, bins)) return false
	val guard = a.armGuard
	guard.begin()
	for (m in 0 until bins) {
		val off = BackgroundReferenceEstimator.HMM_BIN_META_OFF + m * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE
		val weight = a.gridObs[off + BackgroundReferenceEstimator.BM_WEFF]
		val seg = a.gridObs[off + BackgroundReferenceEstimator.BM_SEG].roundToInt()
		if (weight <= 0.0 || a.segRc[seg] != a.segRc[lastSeg]) continue
		val q0 = a.gridObs[off + BackgroundReferenceEstimator.BM_Q0].roundToInt()
		val q1 = a.gridObs[off + BackgroundReferenceEstimator.BM_Q1].roundToInt()
		val passed = selectArmBinSamples(a, q0, q1, length, radius)
		guard.addBin(
			a.trkBufA, a.trkBufB, a.hmdAhf, BackgroundReferenceEstimator.ARM_CH_COL1_OFF, BackgroundReferenceEstimator.ARM_PACK_STRIDE, a.huberActIdx,
			selectedSampleCount(passed), weight, signedWidth, shoulderDistance, length, held,
		)
	}
	return guard.prefersHolding(
		a.trkBufA,
		length,
		forearm,
		held,
		target,
		BackgroundReferenceEstimator.ARM_HMM_CAUCHY_DELTA_M,
		BackgroundReferenceEstimator.ARM_HMM_SIGMA_GEOM_M,
		paceArmGuard,
	)
}

/**
 * Evaluates one `dt_bin = 8.0 s` bin's circular Cauchy log-likelihood (`K = 180`) with full
 * `G3` (reach/bent/tilt/span), `G5(a)` (best-fit residual/inlier), and `G7` (swapped hand),
 * reusing the `G4` + `G5(b)` bin pre-check cached in `LOCW_BIN_G45_OK`.
 * Returns `false` on cooperative abort.
 */
internal fun BackgroundReferenceEstimator.evalArmBinLogLik(
	a: Arena,
	m: Int,
	startSeq: Long,
	sgn: Double,
	ws: Double,
	sd: Double,
	lUa: Double,
	dEff: Double,
	otherHandFlag: Int,
	otherHandFrozenFlag: Int,
	otherHandOff: Int,
	epoch: Long,
	paced: Boolean,
): Boolean {
	val llOff = BackgroundReferenceEstimator.HMM_LL_OFF + m * BackgroundReferenceEstimator.ARM_HMM_K
	val bmOff = BackgroundReferenceEstimator.HMM_BIN_META_OFF + m * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE
	for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) a.gridObs[llOff + k] = 0.0
	a.gridObs[bmOff + BackgroundReferenceEstimator.BM_WEFF] = 0.0
	a.gridObs[bmOff + BackgroundReferenceEstimator.BM_MED_RES] = 0.0
	a.gridObs[bmOff + BackgroundReferenceEstimator.BM_MAD_RES] = 0.0
	a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_SWAP + m] = 0.0
	a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_HAS_RES + m] = 0.0
	a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_MED_ABS + m] = 0.0

	if (a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_G45_OK + m] < 0.5) return true
	val q0 = a.gridObs[bmOff + BackgroundReferenceEstimator.BM_Q0].roundToInt()
	val q1 = a.gridObs[bmOff + BackgroundReferenceEstimator.BM_Q1].roundToInt()
	if (q1 - q0 < 5) return true

	val nPass = selectArmBinSamples(a, q0, q1, lUa, dEff)
	if (nPass < 5) return true
	val nUse = selectedSampleCount(nPass)
	if (nUse < 5) return true

	// Exact ref_v3_1 Cauchy log-likelihood across K = 180 angles (2.0 deg step)
	val delta = BackgroundReferenceEstimator.ARM_HMM_CAUCHY_DELTA_M
	val d2 = delta * delta
	val invD2 = 1.0 / d2
	val inv2Sig2 = 0.5 / (BackgroundReferenceEstimator.ARM_HMM_SIGMA_GEOM_M * BackgroundReferenceEstimator.ARM_HMM_SIGMA_GEOM_M)
	val twoLua = 2.0 * lUa
	val nFullBin = max(10.0, 0.35 * BackgroundReferenceEstimator.ARM_HMM_DT_BIN_S * 25.0)
	val wb = (BackgroundReferenceEstimator.ARM_HMM_DT_BIN_S / BackgroundReferenceEstimator.ARM_HMM_TAU_CORR_S) * min(1.0, nPass / nFullBin)
	val invUse = 1.0 / nUse
	val dLoDeff = max(0.05, boneLowerArmLen - 0.06)
	val dHiDeff = boneLowerArmLen + 0.145
	var kMap = 0
	var maxLL = -1e30
	var kMinVar = -1
	var minVarD = 1e30
	for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) {
		if ((k and 7) == 0 && checkAbortNow(paced, epoch, startSeq)) return false
		val cg = BackgroundReferenceEstimator.ARM_HMM_COS[k]
		val sg = BackgroundReferenceEstimator.ARM_HMM_SIN[k]
		var sumRho = 0.0
		var sumD = 0.0
		var sumD2 = 0.0
		for (u in 0 until nUse) {
			val o = a.huberActIdx[u] * BackgroundReferenceEstimator.ARM_PACK_STRIDE
			val arg = a.trkBufA[o + 3].toDouble() - twoLua * (a.trkBufA[o + 1].toDouble() * cg + a.trkBufA[o + 2].toDouble() * sg)
			val dU = sqrt(max(1e-12, arg))
			val r = dU - dEff
			sumRho += d2 * ln1p((r * r) * invD2)
			sumD += dU
			sumD2 += dU * dU
		}
		val meanD = sumD * invUse
		val varD = max(0.0, sumD2 * invUse - meanD * meanD)
		if (varD < minVarD && meanD in dLoDeff..dHiDeff) {
			minVarD = varD
			kMinVar = k
		}
		val llK = -wb * inv2Sig2 * (sumRho * invUse)
		a.gridObs[llOff + k] = llK
		if (llK > maxLL) {
			maxLL = llK
			kMap = k
		}
	}

	// G5(a): Best-fit forearm residual quality at bin MAP angle psi* + G6 median/MAD diagnostics
	val cMap = BackgroundReferenceEstimator.ARM_HMM_COS[kMap]
	val sMap = BackgroundReferenceEstimator.ARM_HMM_SIN[kMap]
	var inlCnt = 0
	var closerOtherCnt = 0
	var otherValidCnt = 0
	for (u in 0 until nUse) {
		val o = a.huberActIdx[u] * BackgroundReferenceEstimator.ARM_PACK_STRIDE
		val arg = a.trkBufA[o + 3].toDouble() - twoLua * (a.trkBufA[o + 1].toDouble() * cMap + a.trkBufA[o + 2].toDouble() * sMap)
		val sr = sqrt(max(1e-12, arg)) - dEff
		val ar = abs(sr)
		a.huberTx[u] = sr
		a.sortBuf[u] = ar
		if (ar <= 0.07) inlCnt++

		val j = a.trkBufA[o + 9].toInt()
		val rIdx = ringIdx(startSeq + (j shl 1))
		val rfl = a.ringFlags[rIdx]
		if ((rfl and otherHandFlag) != 0 && (rfl and otherHandFrozenFlag) == 0) {
			otherValidCnt++
			val pShOtherX = a.hmdAhf[j * 3 + 0].toDouble() + (-sgn * ws) * a.trkBufB[j * 3 + 0].toDouble() - sd * a.trkBufB[BackgroundReferenceEstimator.ARM_CH_COL1_OFF + j * 3 + 0].toDouble()
			val pShOtherY = a.hmdAhf[j * 3 + 1].toDouble() + (-sgn * ws) * a.trkBufB[j * 3 + 1].toDouble() - sd * a.trkBufB[BackgroundReferenceEstimator.ARM_CH_COL1_OFF + j * 3 + 1].toDouble()
			val pShOtherZ = a.hmdAhf[j * 3 + 2].toDouble() + (-sgn * ws) * a.trkBufB[j * 3 + 2].toDouble() - sd * a.trkBufB[BackgroundReferenceEstimator.ARM_CH_COL1_OFF + j * 3 + 2].toDouble()
			val odx = a.trkBufA[o + 6].toDouble() - pShOtherX
			val ody = a.trkBufA[o + 7].toDouble() - pShOtherY
			val odz = a.trkBufA[o + 8].toDouble() - pShOtherZ
			if (a.trkBufA[o + 5].toDouble() > sqrt(odx * odx + ody * ody + odz * odz) + 0.15) {
				closerOtherCnt++
			}
		}
	}
	val medAbsRes = IkMath.medianInPlace(a.sortBuf, nUse)
	val inlFrac = inlCnt.toDouble() * invUse
	var medSignedRes = IkMath.medianInPlace(a.huberTx, nUse)
	for (u in 0 until nUse) a.sortBuf[u] = abs(a.huberTx[u] - medSignedRes)
	var madRes = IkMath.medianInPlace(a.sortBuf, nUse)
	// G6: Only inspect d_eff-invariant minimum-variance angle kMinVar when the current d_eff fit
	// ALREADY failed (medAbsRes > 0.055 || abs(medSignedRes) > 0.04) OR when stale d_eff forced
	// kMap off truth into a sloppy spread (madRes > 0.018 && medAbsRes > 0.020) that kMinVar
	// tightens by > 2x to <= 0.012 m with a > 5 cm forearm shift. Never overwrite a clean fit!
	val curFitFailed = medAbsRes > 0.055 || abs(medSignedRes) > 0.04
	val curFitSloppy = madRes > 0.018 && medAbsRes > 0.020
	var kMinVarUsed = false
	if ((curFitFailed || curFitSloppy) && kMinVar >= 0 && kMinVar != kMap) {
		val cMv = BackgroundReferenceEstimator.ARM_HMM_COS[kMinVar]
		val sMv = BackgroundReferenceEstimator.ARM_HMM_SIN[kMinVar]
		for (u in 0 until nUse) {
			val o = a.huberActIdx[u] * BackgroundReferenceEstimator.ARM_PACK_STRIDE
			val arg = a.trkBufA[o + 3].toDouble() - twoLua * (a.trkBufA[o + 1].toDouble() * cMv + a.trkBufA[o + 2].toDouble() * sMv)
			a.huberTx[u] = sqrt(max(1e-12, arg)) - dEff
		}
		val medMv = IkMath.medianInPlace(a.huberTx, nUse)
		for (u in 0 until nUse) a.sortBuf[u] = abs(a.huberTx[u] - medMv)
		val madMv = IkMath.medianInPlace(a.sortBuf, nUse)
		val acceptMv = if (curFitFailed) {
			madMv <= 0.015 && (madMv < madRes || (abs(medMv) > 0.05 && abs(medSignedRes) <= 0.05))
		} else {
			madMv <= 0.012 && madMv < 0.5 * madRes && abs(medMv) > 0.05
		}
		if (acceptMv) {
			medSignedRes = medMv
			madRes = madMv
			kMinVarUsed = true
		}
	}
	a.gridObs[bmOff + BackgroundReferenceEstimator.BM_MED_RES] = medSignedRes
	a.gridObs[bmOff + BackgroundReferenceEstimator.BM_MAD_RES] = madRes
	a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_MED_ABS + m] = medAbsRes
	a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_HAS_RES + m] = if (kMinVarUsed) 2.0 else 1.0

	// G7: Swapped L/R controller guard (persistent cross-shoulder proximity OR cross-hand residual fit < 0.04 m when own > 0.07 m)
	var binSwapped = otherValidCnt >= 5 && (closerOtherCnt * 10 >= otherValidCnt * 6)
	if (!binSwapped && medAbsRes > 0.07 && otherValidCnt >= 5) {
		var bestCrossMed = 1e9
		var kC = 0
		while (kC < BackgroundReferenceEstimator.ARM_HMM_K) {
			if ((kC and 7) == 0 && checkAbortNow(paced, epoch, startSeq)) return false
			val cc = BackgroundReferenceEstimator.ARM_HMM_COS[kC]
			val sc = BackgroundReferenceEstimator.ARM_HMM_SIN[kC]
			var nCross = 0
			for (u in 0 until nUse) {
				val o = a.huberActIdx[u] * BackgroundReferenceEstimator.ARM_PACK_STRIDE
				val j = a.trkBufA[o + 9].toInt()
				val rIdx = ringIdx(startSeq + (j shl 1))
				val rfl = a.ringFlags[rIdx]
				if ((rfl and otherHandFlag) == 0 || (rfl and otherHandFrozenFlag) != 0) continue
				val ohx = a.ringHandPos[rIdx * 6 + otherHandOff + 0].toDouble()
				val ohy = a.ringHandPos[rIdx * 6 + otherHandOff + 1].toDouble()
				val ohz = a.ringHandPos[rIdx * 6 + otherHandOff + 2].toDouble()
				if (!ohx.isFinite() || !ohy.isFinite() || !ohz.isFinite() || (ohx * ohx + ohy * ohy + ohz * ohz) <= 1e-8) continue
				val pShOwnX = a.hmdAhf[j * 3 + 0].toDouble() + (sgn * ws) * a.trkBufB[j * 3 + 0].toDouble() - sd * a.trkBufB[BackgroundReferenceEstimator.ARM_CH_COL1_OFF + j * 3 + 0].toDouble()
				val pShOwnY = a.hmdAhf[j * 3 + 1].toDouble() + (sgn * ws) * a.trkBufB[j * 3 + 1].toDouble() - sd * a.trkBufB[BackgroundReferenceEstimator.ARM_CH_COL1_OFF + j * 3 + 1].toDouble()
				val pShOwnZ = a.hmdAhf[j * 3 + 2].toDouble() + (sgn * ws) * a.trkBufB[j * 3 + 2].toDouble() - sd * a.trkBufB[BackgroundReferenceEstimator.ARM_CH_COL1_OFF + j * 3 + 2].toDouble()
				var ux = a.trkBufB[BackgroundReferenceEstimator.ARM_UARM_OFF + j * 3 + 0].toDouble()
				var uy = a.trkBufB[BackgroundReferenceEstimator.ARM_UARM_OFF + j * 3 + 1].toDouble()
				var uz = a.trkBufB[BackgroundReferenceEstimator.ARM_UARM_OFF + j * 3 + 2].toDouble()
				val un = sqrt(ux * ux + uy * uy + uz * uz)
				if (un > 1e-6) {
					val invU = 1.0 / un
					ux *= invU
					uy *= invU
					uz *= invU
				}
				val uax = -ux
				val uay = -uy
				val uaz = -uz
				val elX = pShOwnX + lUa * (cc * uax + sc * uaz)
				val elY = pShOwnY + lUa * uay
				val elZ = pShOwnZ + lUa * (-sc * uax + cc * uaz)
				val dx = ohx - elX
				val dy = ohy - elY
				val dz = ohz - elZ
				if (nCross < BackgroundReferenceEstimator.SORT_BUF_CAP) a.sortBuf[nCross++] = abs(sqrt(dx * dx + dy * dy + dz * dz) - dEff)
			}
			if (nCross >= 5) {
				val medC = IkMath.medianInPlace(a.sortBuf, nCross)
				if (medC < bestCrossMed) bestCrossMed = medC
			}
			kC += 4 // 8 deg cross-arm check
		}
		if (bestCrossMed < 0.04) binSwapped = true
	}

	if (binSwapped) {
		a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_SWAP + m] = 1.0
		for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) a.gridObs[llOff + k] = 0.0
		return true
	}

	if (medAbsRes > 0.055 || inlFrac < 0.60) {
		for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) a.gridObs[llOff + k] = 0.0
		return true
	}

	for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) a.gridObs[llOff + k] -= maxLL
	a.gridObs[bmOff + BackgroundReferenceEstimator.BM_WEFF] = wb
	return true
}

/**
 * Meter-space bent-elbow Channel 2 pass: Pass-1 zero-feedback Ch1-only `m_ua_eff` calibration
 * (`sig_cal <= 8.0 deg`, `tilt_cal < 45.0 deg`, `phi_cal >= 55.0 deg`, `near_c1 <= 60.0 s`)
 * followed by forward-only meter-space plane residual log-likelihood addition (`sigma_plane = 0.08 m`).
 * Split into private zero-alloc helpers to keep hot methods well below 8,000 B bytecode.
 * Returns `ch2BinsUsed >= 0`, or `-1` on cooperative abort.
 */
internal fun BackgroundReferenceEstimator.runArmCh2Pass(
	a: Arena,
	side: Int,
	armSlot: Int,
	chainHead: Int,
	nSegs: Int,
	nBins: Int,
	nOk: Int,
	startSeq: Long,
	sgn: Double,
	ws: Double,
	sd: Double,
	lUa: Double,
	tau4: Double,
	isFirstResetAnchor: Boolean,
	hotPlugInChain: Boolean,
	canUseExitPriorCh1: Boolean,
	snapPriorTSecCh1: Double,
	useWarmStart: Boolean,
	tNextStartSess: Double,
	tWinEnd: Double,
	otherHandFlag: Int,
	otherHandFrozenFlag: Int,
	abCh1: Int,
	sbCh1: Int,
	epoch: Long,
	paced: Boolean,
): Int {
	a.armCh2Stats[5 + side] += abCh1.toDouble()
	if (sbCh1 >= 1 && sbCh1 >= abCh1) return 0

	if (nOk > 0) {
		if (!filterArmCh2Col0(a, armSlot, chainHead, nSegs, startSeq, tau4, epoch, paced)) return -1
	}

	// Preserve calibrated m_ua_eff across the initial 300 s startup window; reset only on hot-plug
	var mCur = a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_SNAP_M_RAD + side]
	var mVal = a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_SNAP_M_VALID + side]
	var mN = a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_SNAP_M_N + side]
	var mT = a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_SNAP_M_T + side]
	if (hotPlugInChain) {
		mCur = 0.0
		mVal = 0.0
		mN = 0.0
		mT = -1e9
	}

	if (abCh1 >= (if (canUseExitPriorCh1) 0 else 2)) {
		// Pass-1 dedicated pure-Ch1 HMM (zero Ch2 self-feedback; leaves HMM_LL_OFF intact)
		if (!runArmCircularHmm1d(
				a, side, armSlot, nBins, isFirstResetAnchor,
				canUseExitPrior = canUseExitPriorCh1,
				snapPriorTSec = snapPriorTSecCh1,
				tNextStartSess = tNextStartSess,
				useWarmStart = useWarmStart,
				epoch = epoch,
				paced = paced,
				startSeq = startSeq,
				snapOff = BackgroundReferenceEstimator.LOCW_ARM_SNAP_LOGP_CH1,
				candOff = BackgroundReferenceEstimator.LOCW_ARM_CAND_LOGP_CH1,
				candValid = a.armCandValidCh1,
				candRc = a.armCandRcCh1,
				candTSec = a.armCandTSecCh1,
			)
		) {
			return -1
		}
		if (abCh1 >= 1) {
			for (m in 0 until nBins) {
				a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_PSI_C + m] = 0.0
				a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_MSK_C + m] = 0.0
				if (a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_SWAP + m] > 0.5) continue
				val bmo = BackgroundReferenceEstimator.HMM_BIN_META_OFF + m * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE
				if (a.gridObs[bmo + BackgroundReferenceEstimator.BM_SIGLOC] <= BackgroundReferenceEstimator.ARM_CH2_SIG_CAL_MAX_DEG &&
					a.gridObs[bmo + BackgroundReferenceEstimator.BM_SLOC] >= BackgroundReferenceEstimator.ARM_HMM_G8_SLOC_MIN &&
					a.gridObs[bmo + BackgroundReferenceEstimator.BM_MFAR] >= BackgroundReferenceEstimator.ARM_HMM_G8_MFAR_MIN_NATS
				) {
					val tMm = a.gridObs[bmo + BackgroundReferenceEstimator.BM_TSESS]
					var nearC1 = false
					for (j1 in 0 until nBins) {
						if (a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH1_WEFF + j1] > 0.0 &&
							abs(a.gridObs[BackgroundReferenceEstimator.HMM_BIN_META_OFF + j1 * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE + BackgroundReferenceEstimator.BM_TSESS] - tMm) <= BackgroundReferenceEstimator.ARM_CH2_NEAR_C1_S
						) {
							nearC1 = true
							break
						}
					}
					if (nearC1) {
						a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_PSI_C + m] = a.gridObs[bmo + BackgroundReferenceEstimator.BM_THSM]
						a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_MSK_C + m] = 1.0
					}
				}
			}
			val mWin = calArmCh2M(a, nBins, lUa, sgn, sgn * ws, sd, epoch, paced, startSeq)
			if (mWin == -999.0) return -1
			if (mWin.isFinite()) {
				if (mVal < 0.5) {
					mCur = mWin
					mVal = 1.0
					mN = 1.0
					mT = tWinEnd
				} else {
					val dtM = if (mT > -1e8) max(0.0, tWinEnd - mT) else max(1.0, a.snapSolveStrideS)
					if (dtM > 1e-6) {
						val dtEff = min(dtM, 30.0)
						val dn = dtEff / 30.0
						val alpSs = 1.0 - exp(-dtEff / BackgroundReferenceEstimator.ARM_CH2_M_TAU_S)
						val alp = if (mN < 3.0) max(alpSs, dn / (mN + dn)) else alpSs
						mCur = IkMath.wrapRad(mCur + alp * IkMath.wrapRad(mWin - mCur))
						if (mCur > BackgroundReferenceEstimator.ARM_CH2_M_CLAMP_RAD) {
							mCur = BackgroundReferenceEstimator.ARM_CH2_M_CLAMP_RAD
						} else if (mCur < -BackgroundReferenceEstimator.ARM_CH2_M_CLAMP_RAD) {
							mCur = -BackgroundReferenceEstimator.ARM_CH2_M_CLAMP_RAD
						}
						mN += dn
						mT = tWinEnd
					}
				}
			}
		}
	}

	a.armCh2CandMRad[side] = mCur
	a.armCh2CandMValid[side] = mVal
	a.armCh2CandMN[side] = mN
	a.armCh2CandMT[side] = mT

	var ch2BinsUsed = 0
	if (mVal > 0.5 && nOk > 0) {
		for (m in 0 until nBins) {
			if (a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_SWAP + m] > 0.5) continue
			val wbP = evalArmBinCh2LogLik(
				a, m, startSeq, armSlot, sgn, ws, sd, lUa,
				a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_DEFF_BINS + m], mCur,
				otherHandFlag, otherHandFrozenFlag,
				a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH1_WEFF + m] > 0.0,
				epoch, paced,
			)
			if (wbP < 0.0) return -1
			if (wbP > 0.0) ch2BinsUsed++
		}
		if (ch2BinsUsed > 0) {
			a.armCh2Stats[1 + side] += 1.0
			a.armCh2Stats[3 + side] += ch2BinsUsed.toDouble()
		}
	}
	return ch2BinsUsed
}

/**
 * Filters raw upper-arm `col0` at 4 Hz ZP into reused `trkBufB[ARM_PHF_OFF .. ARM_UARM_OFF)` (`MAX_CACHE * 3` floats).
 * Returns `false` on cooperative abort.
 */
internal fun BackgroundReferenceEstimator.filterArmCh2Col0(
	a: Arena,
	armSlot: Int,
	chainHead: Int,
	nSegs: Int,
	startSeq: Long,
	tau4: Double,
	epoch: Long,
	paced: Boolean,
): Boolean {
	a.trkBufB.fill(0f, BackgroundReferenceEstimator.ARM_PHF_OFF, BackgroundReferenceEstimator.ARM_UARM_OFF)
	for (s in chainHead until nSegs) {
		if (!a.segValid[s]) continue
		val segOff = a.segStartIdx[s]
		val segEnd = a.segEndIdx[s]
		val nSeg = segEnd - segOff
		if (nSeg < 25) continue
		val segSeq0 = startSeq + segOff
		val dtMed = a.segDtMed[s]
		val jStart = (segOff + 1) ushr 1
		val jEnd = (segEnd + 1) ushr 1
		for (axis in 0 until 3) {
			val matIdx = axis * 3
			for (p in 0 until nSeg) {
				if ((p and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				val rIdx = ringIdx(segSeq0 + p)
				a.filtFwd[p] = unpackQuat3MatElem(a.ringImuQ3, rIdx * 27 + armSlot * 3, matIdx)
			}
			if (!zpFiltFilt1ChPaced(a, segSeq0, nSeg, dtMed, tau4, BackgroundReferenceEstimator.Z_BUTTER, BackgroundReferenceEstimator.GAP_RESET_S, epoch, paced, startSeq)) return false
			for (j in jStart until jEnd) {
				if (j < BackgroundReferenceEstimator.MAX_CACHE) {
					a.trkBufB[BackgroundReferenceEstimator.ARM_PHF_OFF + j * 3 + axis] = a.filtFwd[(j shl 1) - segOff].toFloat()
				}
			}
		}
	}
	return true
}

/** Computes the 6 meter-space Channel 2 frame coefficients for packed sample `q` into `out6[0..5]` (zero alloc). */
internal fun BackgroundReferenceEstimator.computeArmCh2Frame(
	a: Arena,
	q: Int,
	signedWs: Double,
	sd: Double,
	out6: DoubleArray,
) {
	val bo = q * BackgroundReferenceEstimator.ARM_PACK_STRIDE
	val j = a.trkBufA[bo + 9].toInt()
	val j3 = j * 3
	var ux = a.trkBufB[BackgroundReferenceEstimator.ARM_UARM_OFF + j3 + 0].toDouble()
	var uy = a.trkBufB[BackgroundReferenceEstimator.ARM_UARM_OFF + j3 + 1].toDouble()
	var uz = a.trkBufB[BackgroundReferenceEstimator.ARM_UARM_OFF + j3 + 2].toDouble()
	val un = sqrt(ux * ux + uy * uy + uz * uz)
	if (un > 1e-6) {
		ux /= un
		uy /= un
		uz /= un
	} else {
		ux = 0.0
		uy = 1.0
		uz = 0.0
	}
	var jx = a.trkBufB[BackgroundReferenceEstimator.ARM_PHF_OFF + j3 + 0].toDouble()
	var jy = a.trkBufB[BackgroundReferenceEstimator.ARM_PHF_OFF + j3 + 1].toDouble()
	var jz = a.trkBufB[BackgroundReferenceEstimator.ARM_PHF_OFF + j3 + 2].toDouble()
	val duj = jx * ux + jy * uy + jz * uz
	jx -= duj * ux
	jy -= duj * uy
	jz -= duj * uz
	val jn = sqrt(jx * jx + jy * jy + jz * jz)
	if (jn > 1e-6) {
		jx /= jn
		jy /= jn
		jz /= jn
	} else {
		jx = 1.0
		jy = 0.0
		jz = 0.0
	}
	val fxv = uy * jz - uz * jy
	val fyv = uz * jx - ux * jz
	val fzv = ux * jy - uy * jx
	val sx = a.hmdAhf[j3 + 0].toDouble() + signedWs * a.trkBufB[j3 + 0].toDouble() - sd * a.trkBufB[BackgroundReferenceEstimator.ARM_CH_COL1_OFF + j3 + 0].toDouble()
	val sy = a.hmdAhf[j3 + 1].toDouble() + signedWs * a.trkBufB[j3 + 1].toDouble() - sd * a.trkBufB[BackgroundReferenceEstimator.ARM_CH_COL1_OFF + j3 + 1].toDouble()
	val sz = a.hmdAhf[j3 + 2].toDouble() + signedWs * a.trkBufB[j3 + 2].toDouble() - sd * a.trkBufB[BackgroundReferenceEstimator.ARM_CH_COL1_OFF + j3 + 2].toDouble()
	val hrx = a.trkBufA[bo + 6].toDouble() - sx
	val hry = a.trkBufA[bo + 7].toDouble() - sy
	val hrz = a.trkBufA[bo + 8].toDouble() - sz
	out6[0] = hrx * jx + hrz * jz
	out6[1] = hrx * jz - hrz * jx
	out6[2] = hry * jy
	out6[3] = hrx * fxv + hrz * fzv
	out6[4] = hrx * fzv - hrz * fxv
	out6[5] = hry * fyv
}

/**
 * Calibrates effective upper-arm twist `m_ua_eff` (rad) from confident Ch1-only bins.
 * Returns calibrated `m_win` in `[-ARM_CH2_M_CLAMP_RAD, ARM_CH2_M_CLAMP_RAD]`,
 * `Double.NaN` if insufficient samples, or `-999.0` on cooperative abort.
 */
internal fun BackgroundReferenceEstimator.calArmCh2M(
	a: Arena,
	nBins: Int,
	lUa: Double,
	sgn: Double,
	signedWs: Double,
	sd: Double,
	epoch: Long,
	paced: Boolean,
	startSeq: Long,
): Double {
	var nB = 0
	var totF = 0
	val f6 = a.vec6A
	for (m in 0 until nBins) {
		if (a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_MSK_C + m] < 0.5) continue
		val bmo = BackgroundReferenceEstimator.HMM_BIN_META_OFF + m * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE
		val q0 = a.gridObs[bmo + BackgroundReferenceEstimator.BM_Q0].roundToInt()
		val q1 = a.gridObs[bmo + BackgroundReferenceEstimator.BM_Q1].roundToInt()
		if (q1 - q0 < 10) continue
		val dEff = a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_DEFF_BINS + m]
		val inv2ld = 1.0 / max(1e-6, 2.0 * lUa * dEff)
		val l2d2 = lUa * lUa + dEff * dEff
		val psi = a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_PSI_C + m]
		val cs = cos(psi)
		val sn = sin(psi)
		var na = 0
		for (q in q0 until q1) {
			if ((q and 31) == 0 && checkAbortNow(paced, epoch, startSeq)) return -999.0
			val bo = q * BackgroundReferenceEstimator.ARM_PACK_STRIDE
			val tl = a.trkBufA[bo + 4].toDouble()
			val dSh = a.trkBufA[bo + 5].toDouble()
			val dMin = a.trkBufA[bo + 10].toDouble()
			val dMax = a.trkBufA[bo + 11].toDouble()
			if (tl >= BackgroundReferenceEstimator.ARM_CH2_TILT_CAL_MAX_DEG || dSh < 0.12 || dSh > lUa + dEff + 0.08) continue
			if (dMin > min(0.45, dEff + 0.08) || dMax < max(0.16, dEff - 0.08)) continue
			val cPhi = ((dSh * dSh - l2d2) * inv2ld).coerceIn(-1.0, 1.0)
			val phi = acos(cPhi)
			if (phi < BackgroundReferenceEstimator.ARM_CH2_PHI_CAL_MIN_RAD) continue
			computeArmCh2Frame(a, q, signedWs, sd, f6)
			val xn = f6[0] * cs + f6[1] * sn + f6[2]
			val zn = f6[3] * cs + f6[4] * sn + f6[5]
			if (zn <= 0.05) continue
			val rp = hypot(xn, zn)
			if (rp < 0.12) continue
			val beta = sgn * BackgroundReferenceEstimator.ARM_CH2_BETA_EXT_RAD * max(0.0, 1.0 - phi / BackgroundReferenceEstimator.ARM_CH2_PHI0_RAD)
			val xt = dEff * sin(beta)
			val rat = (xt / rp).coerceIn(-0.90, 0.90)
			if (na < a.filtTExt.size) {
				a.filtTExt[na++] = IkMath.wrapRad(atan2(xn, zn) - asin(rat))
			}
		}
		if (na >= 10) {
			a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_BIN_MEDS + nB] = armCircMedRad(a, a.filtTExt, 0, na)
			nB++
			totF += na
		}
	}
	if (nB < 2 && totF < 40) return Double.NaN
	var mv = armCircMedRad(a, a.gridLocW, BackgroundReferenceEstimator.LOCW_ARM_CH2_BIN_MEDS, nB)
	if (mv > BackgroundReferenceEstimator.ARM_CH2_M_CLAMP_RAD) {
		mv = BackgroundReferenceEstimator.ARM_CH2_M_CLAMP_RAD
	} else if (mv < -BackgroundReferenceEstimator.ARM_CH2_M_CLAMP_RAD) {
		mv = -BackgroundReferenceEstimator.ARM_CH2_M_CLAMP_RAD
	}
	return mv
}

/**
 * Evaluates one bin's meter-space bent-elbow Channel 2 circular log-likelihood and adds it
 * onto `gridObs[HMM_LL_OFF + m * ARM_HMM_K ..]` and `BM_WEFF`.
 * Returns `wb_p >= 0.0`, or `-1.0` on cooperative abort.
 */
internal fun BackgroundReferenceEstimator.evalArmBinCh2LogLik(
	a: Arena,
	m: Int,
	startSeq: Long,
	armSlot: Int,
	sgn: Double,
	ws: Double,
	sd: Double,
	lUa: Double,
	dEff: Double,
	mRad: Double,
	otherHandFlag: Int,
	otherHandFrozenFlag: Int,
	hasCh1: Boolean,
	epoch: Long,
	paced: Boolean,
): Double {
	val llOff = BackgroundReferenceEstimator.HMM_LL_OFF + m * BackgroundReferenceEstimator.ARM_HMM_K
	val bmOff = BackgroundReferenceEstimator.HMM_BIN_META_OFF + m * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE
	val q0 = a.gridObs[bmOff + BackgroundReferenceEstimator.BM_Q0].roundToInt()
	val q1 = a.gridObs[bmOff + BackgroundReferenceEstimator.BM_Q1].roundToInt()
	if (q1 - q0 < 5) return 0.0

	val g45 = evalArmBinG45Precheck(a, m, startSeq, armSlot, epoch, paced, BackgroundReferenceEstimator.ARM_CH2_MIN_STD_M)
	if (g45 < 0) return -1.0
	if (g45 == 0) return 0.0

	val inv2ld = 1.0 / max(1e-6, 2.0 * lUa * dEff)
	val l2d2 = lUa * lUa + dEff * dEff
	val maxReach = lUa + dEff + 0.08
	val maxDMin = min(0.45, dEff + 0.08)
	val minDMax = max(0.16, dEff - 0.08)
	var nEl = 0
	var sumWAll = 0.0
	for (q in q0 until q1) {
		if ((q and 31) == 0 && checkAbortNow(paced, epoch, startSeq)) return -1.0
		val bo = q * BackgroundReferenceEstimator.ARM_PACK_STRIDE
		val tl = a.trkBufA[bo + 4].toDouble()
		val dSh = a.trkBufA[bo + 5].toDouble()
		val dMin = a.trkBufA[bo + 10].toDouble()
		val dMax = a.trkBufA[bo + 11].toDouble()
		if (tl >= BackgroundReferenceEstimator.ARM_CH2_TILT_MAX_DEG || dSh < 0.12 || dSh > maxReach) continue
		if (dMin > maxDMin || dMax < minDMax) continue
		val cPhi = ((dSh * dSh - l2d2) * inv2ld).coerceIn(-1.0, 1.0)
		val phi = acos(cPhi)
		if (phi <= BackgroundReferenceEstimator.ARM_CH2_PHI_MIN_RAD) continue
		val wp = armSmoothstep(phi, BackgroundReferenceEstimator.ARM_CH2_PHI_MIN_RAD, BackgroundReferenceEstimator.ARM_CH2_PHI_FULL_RAD)
		val wt = 1.0 - armSmoothstep(tl, BackgroundReferenceEstimator.ARM_CH2_TILT_FULL_DEG, BackgroundReferenceEstimator.ARM_CH2_TILT_MAX_DEG)
		val wi = wp * wt
		if (wi <= 0.01) continue
		sumWAll += wi
		nEl++
	}
	if (nEl < 5 || sumWAll < 8.0) return 0.0

	val st = max(1, nEl / 60)
	var nu = 0
	var seen = 0
	var swSub = 0.0
	for (q in q0 until q1) {
		val bo = q * BackgroundReferenceEstimator.ARM_PACK_STRIDE
		val tl = a.trkBufA[bo + 4].toDouble()
		val dSh = a.trkBufA[bo + 5].toDouble()
		val dMin = a.trkBufA[bo + 10].toDouble()
		val dMax = a.trkBufA[bo + 11].toDouble()
		if (tl >= BackgroundReferenceEstimator.ARM_CH2_TILT_MAX_DEG || dSh < 0.12 || dSh > maxReach) continue
		if (dMin > maxDMin || dMax < minDMax) continue
		val cPhi = ((dSh * dSh - l2d2) * inv2ld).coerceIn(-1.0, 1.0)
		val phi = acos(cPhi)
		if (phi <= BackgroundReferenceEstimator.ARM_CH2_PHI_MIN_RAD) continue
		val wp = armSmoothstep(phi, BackgroundReferenceEstimator.ARM_CH2_PHI_MIN_RAD, BackgroundReferenceEstimator.ARM_CH2_PHI_FULL_RAD)
		val wt = 1.0 - armSmoothstep(tl, BackgroundReferenceEstimator.ARM_CH2_TILT_FULL_DEG, BackgroundReferenceEstimator.ARM_CH2_TILT_MAX_DEG)
		val wi = wp * wt
		if (wi <= 0.01) continue
		if ((seen % st) == 0 && nu < BackgroundReferenceEstimator.HUBER_CAP) {
			val beta = sgn * BackgroundReferenceEstimator.ARM_CH2_BETA_EXT_RAD * max(0.0, 1.0 - phi / BackgroundReferenceEstimator.ARM_CH2_PHI0_RAD)
			a.huberActIdx[nu] = q
			a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_USE_W + nu] = wi
			a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_USE_XT + nu] = dEff * sin(beta)
			swSub += wi
			nu++
		}
		seen++
	}
	if (nu < 5 || swSub <= 1e-6) return 0.0

	if (!hasCh1) {
		var ov = 0
		var co = 0
		val osw = -sgn * ws
		for (i in 0 until nu) {
			val bo = a.huberActIdx[i] * BackgroundReferenceEstimator.ARM_PACK_STRIDE
			val ju = a.trkBufA[bo + 9].toInt()
			val flr = a.ringFlags[ringIdx(startSeq + (ju shl 1))]
			if ((flr and otherHandFlag) != 0 && (flr and otherHandFrozenFlag) == 0) {
				ov++
				val j3 = ju * 3
				val sx = a.hmdAhf[j3 + 0].toDouble() + osw * a.trkBufB[j3 + 0].toDouble() - sd * a.trkBufB[BackgroundReferenceEstimator.ARM_CH_COL1_OFF + j3 + 0].toDouble()
				val sy = a.hmdAhf[j3 + 1].toDouble() + osw * a.trkBufB[j3 + 1].toDouble() - sd * a.trkBufB[BackgroundReferenceEstimator.ARM_CH_COL1_OFF + j3 + 1].toDouble()
				val sz = a.hmdAhf[j3 + 2].toDouble() + osw * a.trkBufB[j3 + 2].toDouble() - sd * a.trkBufB[BackgroundReferenceEstimator.ARM_CH_COL1_OFF + j3 + 2].toDouble()
				val dx = a.trkBufA[bo + 6].toDouble() - sx
				val dy = a.trkBufA[bo + 7].toDouble() - sy
				val dz = a.trkBufA[bo + 8].toDouble() - sz
				if (a.trkBufA[bo + 5].toDouble() > sqrt(dx * dx + dy * dy + dz * dz) + 0.15) co++
			}
		}
		if (ov >= 5 && co * 10 >= ov * 6) {
			a.gridLocW[BackgroundReferenceEstimator.LOCW_BIN_SWAP + m] = 1.0
			return 0.0
		}
	}

	val cm = cos(mRad)
	val sm = sin(mRad)
	val signedWs = sgn * ws
	val f6 = a.vec6A
	for (i in 0 until nu) {
		computeArmCh2Frame(a, a.huberActIdx[i], signedWs, sd, f6)
		a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_CA + i] = cm * f6[0] - sm * f6[3]
		a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_CB + i] = cm * f6[1] - sm * f6[4]
		a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_CC + i] = cm * f6[2] - sm * f6[5]
		a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_ZA + i] = sm * f6[0] + cm * f6[3]
		a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_ZB + i] = sm * f6[1] + cm * f6[4]
		a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_ZC + i] = sm * f6[2] + cm * f6[5]
	}

	val dp = 1.2 * BackgroundReferenceEstimator.ARM_CH2_SIGMA_PLANE_M
	val dp2 = dp * dp
	val invDp2 = 1.0 / dp2
	val inv2s2 = 0.5 / (BackgroundReferenceEstimator.ARM_CH2_SIGMA_PLANE_M * BackgroundReferenceEstimator.ARM_CH2_SIGMA_PLANE_M)
	val invSw = 1.0 / swSub
	val wbP = (BackgroundReferenceEstimator.ARM_HMM_DT_BIN_S / BackgroundReferenceEstimator.ARM_HMM_TAU_CORR_S) *
		min(1.0, sumWAll / max(10.0, 0.35 * BackgroundReferenceEstimator.ARM_HMM_DT_BIN_S * 25.0))
	var mxll = -1e30
	for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) {
		if ((k and 31) == 0 && checkAbortNow(paced, epoch, startSeq)) return -1.0
		val cs = BackgroundReferenceEstimator.ARM_HMM_COS[k]
		val sn = BackgroundReferenceEstimator.ARM_HMM_SIN[k]
		var sr = 0.0
		for (i in 0 until nu) {
			val xc = a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_CA + i] * cs + a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_CB + i] * sn + a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_CC + i]
			val zc = a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_ZA + i] * cs + a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_ZB + i] * sn + a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_ZC + i]
			val rl = xc - a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_USE_XT + i]
			val rb = if (zc < 0.0) -zc else 0.0
			sr += a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_CH2_USE_W + i] * dp2 * ln1p((rl * rl + rb * rb) * invDp2)
		}
		val llTot = a.gridObs[llOff + k] - wbP * inv2s2 * (sr * invSw)
		a.gridObs[llOff + k] = llTot
		if (llTot > mxll) mxll = llTot
	}
	for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) a.gridObs[llOff + k] -= mxll
	a.gridObs[bmOff + BackgroundReferenceEstimator.BM_WEFF] += wbP
	return wbP
}

internal fun BackgroundReferenceEstimator.armSmoothstep(x: Double, lo: Double, hi: Double): Double {
	if (hi <= lo) return if (x >= hi) 1.0 else 0.0
	val t = (x - lo) / (hi - lo)
	if (t <= 0.0) return 0.0
	if (t >= 1.0) return 1.0
	return t * t * (3.0 - 2.0 * t)
}

internal fun BackgroundReferenceEstimator.armCircMedRad(a: Arena, src: DoubleArray, srcOff: Int, n: Int): Double {
	if (n <= 0) return 0.0
	if (n == 1) return src[srcOff]
	var sc = 0.0
	var ss = 0.0
	for (i in 0 until n) {
		val ang = src[srcOff + i]
		sc += cos(ang)
		ss += sin(ang)
	}
	val mu0 = atan2(ss, sc)
	for (i in 0 until n) {
		a.filtXExt[i] = IkMath.wrapRad(src[srcOff + i] - mu0)
	}
	return IkMath.wrapRad(mu0 + IkMath.medianInPlace(a.filtXExt, n))
}

/**
 * Exact 1D circular `S^1` Forward-Backward HMM smoother (`K = 180`, 7-tap banded convolution,
 * pure-yaw `Delta_hw` reset boundaries, and zero-double-counting forward exiting prior capture).
 * Returns `false` on cooperative abort.
 */
internal fun BackgroundReferenceEstimator.runArmCircularHmm1dImpl(
	a: Arena,
	side: Int,
	armSlot: Int,
	nBins: Int,
	isFirstResetAnchor: Boolean,
	canUseExitPrior: Boolean,
	snapPriorTSec: Double,
	tNextStartSess: Double,
	useWarmStart: Boolean,
	epoch: Long,
	paced: Boolean,
	startSeq: Long,
	snapOff: Int = BackgroundReferenceEstimator.LOCW_ARM_PRIOR_SNAP,
	candOff: Int = BackgroundReferenceEstimator.LOCW_ARM_PRIOR_CAND,
	candValid: BooleanArray = a.armCandValid,
	candRc: IntArray = a.armCandRc,
	candTSec: DoubleArray = a.armCandTSec,
): Boolean {
	val qRad = BackgroundReferenceEstimator.ARM_HMM_Q_DEG_RT_S * BackgroundReferenceEstimator.DEG_TO_RAD
	val slipSigRad = BackgroundReferenceEstimator.ARM_HMM_RST_SLIP_SIG_DEG * BackgroundReferenceEstimator.DEG_TO_RAD
	val unifLogP = -ln(BackgroundReferenceEstimator.ARM_HMM_K.toDouble())
	val workA = BackgroundReferenceEstimator.HMM_WORK_A_OFF
	val workB = BackgroundReferenceEstimator.HMM_WORK_B_OFF

	// 1. Forward pass (m = 0 until nBins)
	for (m in 0 until nBins) {
		if ((m and 3) == 0 && checkAbortNow(paced, epoch, startSeq)) return false
		val bmOff = BackgroundReferenceEstimator.HMM_BIN_META_OFF + m * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE
		val curSeg = a.gridObs[bmOff + BackgroundReferenceEstimator.BM_SEG].roundToInt()
		val llOff = BackgroundReferenceEstimator.HMM_LL_OFF + m * BackgroundReferenceEstimator.ARM_HMM_K
		val alphaOff = BackgroundReferenceEstimator.HMM_ALPHA_OFF + m * BackgroundReferenceEstimator.ARM_HMM_K

		if (m == 0) {
			if (canUseExitPrior) {
				val dtGap = max(0.0, a.gridObs[bmOff + BackgroundReferenceEstimator.BM_TSESS] - snapPriorTSec)
				val sigGap = qRad * sqrt(min(300.0, max(dtGap, 0.1)))
				for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) a.gridObs[workB + k] = a.gridLocW[snapOff + side * BackgroundReferenceEstimator.ARM_HMM_K + k]
				if (dtGap <= 0.1) {
					for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) a.gridObs[workA + k] = a.gridObs[workB + k]
				} else if (sigGap <= 2.5 * BackgroundReferenceEstimator.DEG_TO_RAD) {
					buildArm7TapKernel(sigGap, a.vec9A)
					convolveArmLog7Tap(a, a.gridObs, workB, a.vec9A, a.gridObs, workA)
				} else {
					buildArmWrappedGaussianKernel(0.0, sigGap, 0.0, slipSigRad, a.gridLocW, BackgroundReferenceEstimator.LOCW_KERN_WORK)
					convolveArmLogFull(a, a.gridObs, workB, a.gridLocW, BackgroundReferenceEstimator.LOCW_KERN_WORK, a.gridObs, workA)
				}
			} else if (isFirstResetAnchor) {
				for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) a.gridObs[workA + k] = BackgroundReferenceEstimator.ARM_HMM_LP_RST[k]
			} else {
				for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) a.gridObs[workA + k] = unifLogP
			}
		} else {
			val prevBmOff = BackgroundReferenceEstimator.HMM_BIN_META_OFF + (m - 1) * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE
			val prevSeg = a.gridObs[prevBmOff + BackgroundReferenceEstimator.BM_SEG].roundToInt()
			val prevAlphaOff = BackgroundReferenceEstimator.HMM_ALPHA_OFF + (m - 1) * BackgroundReferenceEstimator.ARM_HMM_K
			val dtM = max(0.1, a.gridObs[bmOff + BackgroundReferenceEstimator.BM_TSESS] - a.gridObs[prevBmOff + BackgroundReferenceEstimator.BM_TSESS])
			if (curSeg != prevSeg) {
				// Pure-yaw reset boundary: exact Delta_hw shift + slip mixture + wide reset prior
				val dhw = a.chainDhw[curSeg * BackgroundReferenceEstimator.NUM_IMUS + armSlot]
				val lDiff = a.chainLDiff[curSeg * BackgroundReferenceEstimator.NUM_IMUS + armSlot]
				val sigC = hypot(BackgroundReferenceEstimator.ARM_HMM_RST_CONT_SIG_DEG * BackgroundReferenceEstimator.DEG_TO_RAD, qRad * sqrt(min(300.0, dtM)))
				if (lDiff >= 5.0) {
					buildArmWrappedGaussianKernel(-dhw, slipSigRad, 0.0, slipSigRad, a.gridLocW, BackgroundReferenceEstimator.LOCW_KERN_WORK)
				} else {
					buildArmWrappedGaussianKernel(-dhw, sigC, BackgroundReferenceEstimator.ARM_HMM_RST_P_SLIP, slipSigRad, a.gridLocW, BackgroundReferenceEstimator.LOCW_KERN_WORK)
				}
				if (checkAbortNow(paced, epoch, startSeq)) return false
				convolveArmLogFull(a, a.gridObs, prevAlphaOff, a.gridLocW, BackgroundReferenceEstimator.LOCW_KERN_WORK, a.gridObs, workA)
				for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) a.gridObs[workA + k] += BackgroundReferenceEstimator.ARM_HMM_LP_RST[k]
				normalizeLogDistInPlace(a.gridObs, workA)
			} else if (abs(dtM - BackgroundReferenceEstimator.ARM_HMM_DT_BIN_S) < 0.05) {
				convolveArmLog7Tap(a, a.gridObs, prevAlphaOff, BackgroundReferenceEstimator.ARM_HMM_K7_STEP, a.gridObs, workA)
			} else {
				buildArm7TapKernel(qRad * sqrt(min(300.0, dtM)), a.vec9A)
				convolveArmLog7Tap(a, a.gridObs, prevAlphaOff, a.vec9A, a.gridObs, workA)
			}
		}
		for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) a.gridObs[alphaOff + k] = a.gridObs[workA + k] + a.gridObs[llOff + k]
		normalizeLogDistInPlace(a.gridObs, alphaOff)
	}

	// Capture strictly exiting-only forward logAlpha prior for next 30 s stride (zero double-counting!)
	if (useWarmStart) {
		var mExit = -1
		for (m in 0 until nBins) {
			if (a.gridObs[BackgroundReferenceEstimator.HMM_BIN_META_OFF + m * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE + BackgroundReferenceEstimator.BM_TSESS] < tNextStartSess) {
				mExit = m
			}
		}
		if (mExit >= 0) {
			val exitOff = BackgroundReferenceEstimator.HMM_ALPHA_OFF + mExit * BackgroundReferenceEstimator.ARM_HMM_K
			val exitBmOff = BackgroundReferenceEstimator.HMM_BIN_META_OFF + mExit * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE
			var exitSeg = a.gridObs[exitBmOff + BackgroundReferenceEstimator.BM_SEG].roundToInt()
			var exitT = a.gridObs[exitBmOff + BackgroundReferenceEstimator.BM_TSESS]
			for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) a.gridObs[workA + k] = a.gridObs[exitOff + k]
			// If a pure-yaw reset lies inside [exitT, tNextStartSess), transport forward to match next window's segRc[0]
			if (mExit + 1 < nBins) {
				val nextSeg = a.gridObs[BackgroundReferenceEstimator.HMM_BIN_META_OFF + (mExit + 1) * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE + BackgroundReferenceEstimator.BM_SEG].roundToInt()
				if (nextSeg != exitSeg && a.segTSess0[nextSeg] <= tNextStartSess) {
					val dhw = a.chainDhw[nextSeg * BackgroundReferenceEstimator.NUM_IMUS + armSlot]
					val lDiff = a.chainLDiff[nextSeg * BackgroundReferenceEstimator.NUM_IMUS + armSlot]
					val dtGap = max(0.0, a.segTSess0[nextSeg] - exitT)
					val sigC = hypot(BackgroundReferenceEstimator.ARM_HMM_RST_CONT_SIG_DEG * BackgroundReferenceEstimator.DEG_TO_RAD, qRad * sqrt(min(300.0, dtGap)))
					if (lDiff >= 5.0) {
						buildArmWrappedGaussianKernel(-dhw, slipSigRad, 0.0, slipSigRad, a.gridLocW, BackgroundReferenceEstimator.LOCW_KERN_WORK)
					} else {
						buildArmWrappedGaussianKernel(-dhw, sigC, BackgroundReferenceEstimator.ARM_HMM_RST_P_SLIP, slipSigRad, a.gridLocW, BackgroundReferenceEstimator.LOCW_KERN_WORK)
					}
					convolveArmLogFull(a, a.gridObs, workA, a.gridLocW, BackgroundReferenceEstimator.LOCW_KERN_WORK, a.gridObs, workB)
					for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) a.gridObs[workA + k] = a.gridObs[workB + k] + BackgroundReferenceEstimator.ARM_HMM_LP_RST[k]
					normalizeLogDistInPlace(a.gridObs, workA)
					exitSeg = nextSeg
					exitT = a.segTSess0[nextSeg]
				}
			}
			System.arraycopy(a.gridObs, workA, a.gridLocW, candOff + side * BackgroundReferenceEstimator.ARM_HMM_K, BackgroundReferenceEstimator.ARM_HMM_K)
			candValid[side] = true
			candRc[side] = a.segRc[exitSeg]
			candTSec[side] = exitT
		}
	}

	// 2. Streaming backward pass (2-row logBetaCur / logBetaNext) + marginal posterior stats
	var betaCurOff = BackgroundReferenceEstimator.HMM_BETA_CUR_OFF
	var betaNextOff = BackgroundReferenceEstimator.HMM_BETA_NEXT_OFF
	for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) a.gridObs[betaCurOff + k] = 0.0

	for (m in (nBins - 1) downTo 0) {
		if ((m and 3) == 0 && checkAbortNow(paced, epoch, startSeq)) return false
		val bmOff = BackgroundReferenceEstimator.HMM_BIN_META_OFF + m * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE
		val alphaOff = BackgroundReferenceEstimator.HMM_ALPHA_OFF + m * BackgroundReferenceEstimator.ARM_HMM_K

		// Combine logAlpha + logBetaCur -> normalized posterior logPost in workA
		var maxLp = -1e30
		var kMap = 0
		for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) {
			val lp = a.gridObs[alphaOff + k] + a.gridObs[betaCurOff + k]
			a.gridObs[workA + k] = lp
			if (lp > maxLp) {
				maxLp = lp
				kMap = k
			}
		}
		var sumExp = 0.0
		for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) {
			val p = exp(a.gridObs[workA + k] - maxLp)
			a.gridObs[workB + k] = p
			sumExp += p
		}
		val invSum = 1.0 / max(sumExp, 1e-300)
		val lse = maxLp + ln(max(sumExp, 1e-300))

		// MAP-centered +-30 deg (+-15 cells) circular mean, local mass s_loc, local std sig_loc
		var sLoc = 0.0
		var cLoc = 0.0
		var sLocSin = 0.0
		for (d in -BackgroundReferenceEstimator.ARM_HMM_LOC_HALF_CELLS..BackgroundReferenceEstimator.ARM_HMM_LOC_HALF_CELLS) {
			var idx = kMap + d
			if (idx < 0) {
				idx += BackgroundReferenceEstimator.ARM_HMM_K
			} else if (idx >= BackgroundReferenceEstimator.ARM_HMM_K) {
				idx -= BackgroundReferenceEstimator.ARM_HMM_K
			}
			val pk = a.gridObs[workB + idx] * invSum
			sLoc += pk
			cLoc += pk * BackgroundReferenceEstimator.ARM_HMM_COS[idx]
			sLocSin += pk * BackgroundReferenceEstimator.ARM_HMM_SIN[idx]
		}
		val phiMap = BackgroundReferenceEstimator.ARM_HMM_PHI[kMap]
		val rLocHyp = hypot(cLoc, sLocSin)
		val thSm = if (sLoc > 0.1 && rLocHyp > 1e-12) atan2(sLocSin, cLoc) else phiMap
		val rLocNorm = (rLocHyp / max(sLoc, 1e-12)).coerceIn(1e-12, 1.0 - 1e-12)
		val sigLoc = (sqrt(max(0.0, -2.0 * ln(rLocNorm))) * BackgroundReferenceEstimator.RAD_TO_DEG).coerceIn(BackgroundReferenceEstimator.ARM_HMM_SIG_MIN_DEG, BackgroundReferenceEstimator.ARM_HMM_SIG_MAX_DEG)

		// Far-mode (|psi - psi_MAP| > 45 deg -> cell distance > 22) log-odds margin in nats
		var maxFarLp = -1e30
		for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) {
			var distCell = abs(k - kMap)
			if (distCell > BackgroundReferenceEstimator.ARM_HMM_K - distCell) distCell = BackgroundReferenceEstimator.ARM_HMM_K - distCell
			if (distCell > BackgroundReferenceEstimator.ARM_HMM_FAR_CELLS) {
				val lp = a.gridObs[workA + k]
				if (lp > maxFarLp) maxFarLp = lp
			}
		}
		val mFar = (a.gridObs[workA + kMap] - lse) - (maxFarLp - lse)

		a.gridObs[bmOff + BackgroundReferenceEstimator.BM_THSM] = thSm
		a.gridObs[bmOff + BackgroundReferenceEstimator.BM_SIGLOC] = sigLoc
		a.gridObs[bmOff + BackgroundReferenceEstimator.BM_SLOC] = sLoc
		a.gridObs[bmOff + BackgroundReferenceEstimator.BM_MFAR] = mFar

		// Step backward from m to m - 1
		if (m > 0) {
			val curSeg = a.gridObs[bmOff + BackgroundReferenceEstimator.BM_SEG].roundToInt()
			val prevBmOff = BackgroundReferenceEstimator.HMM_BIN_META_OFF + (m - 1) * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE
			val prevSeg = a.gridObs[prevBmOff + BackgroundReferenceEstimator.BM_SEG].roundToInt()
			val llOff = BackgroundReferenceEstimator.HMM_LL_OFF + m * BackgroundReferenceEstimator.ARM_HMM_K
			val dtM = max(0.1, a.gridObs[bmOff + BackgroundReferenceEstimator.BM_TSESS] - a.gridObs[prevBmOff + BackgroundReferenceEstimator.BM_TSESS])
			if (curSeg != prevSeg) {
				for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) a.gridObs[workA + k] = a.gridObs[betaCurOff + k] + a.gridObs[llOff + k] + BackgroundReferenceEstimator.ARM_HMM_LP_RST[k]
				normalizeLogDistInPlace(a.gridObs, workA)
				val dhw = a.chainDhw[curSeg * BackgroundReferenceEstimator.NUM_IMUS + armSlot]
				val lDiff = a.chainLDiff[curSeg * BackgroundReferenceEstimator.NUM_IMUS + armSlot]
				val sigC = hypot(BackgroundReferenceEstimator.ARM_HMM_RST_CONT_SIG_DEG * BackgroundReferenceEstimator.DEG_TO_RAD, qRad * sqrt(min(300.0, dtM)))
				if (lDiff >= 5.0) {
					buildArmWrappedGaussianKernel(+dhw, slipSigRad, 0.0, slipSigRad, a.gridLocW, BackgroundReferenceEstimator.LOCW_KERN_WORK)
				} else {
					buildArmWrappedGaussianKernel(+dhw, sigC, BackgroundReferenceEstimator.ARM_HMM_RST_P_SLIP, slipSigRad, a.gridLocW, BackgroundReferenceEstimator.LOCW_KERN_WORK)
				}
				if (checkAbortNow(paced, epoch, startSeq)) return false
				convolveArmLogFull(a, a.gridObs, workA, a.gridLocW, BackgroundReferenceEstimator.LOCW_KERN_WORK, a.gridObs, betaNextOff)
			} else {
				for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) a.gridObs[workA + k] = a.gridObs[betaCurOff + k] + a.gridObs[llOff + k]
				normalizeLogDistInPlace(a.gridObs, workA)
				if (abs(dtM - BackgroundReferenceEstimator.ARM_HMM_DT_BIN_S) < 0.05) {
					convolveArmLog7Tap(a, a.gridObs, workA, BackgroundReferenceEstimator.ARM_HMM_K7_STEP, a.gridObs, betaNextOff)
				} else {
					buildArm7TapKernel(qRad * sqrt(min(300.0, dtM)), a.vec9A)
					convolveArmLog7Tap(a, a.gridObs, workA, a.vec9A, a.gridObs, betaNextOff)
				}
			}
			val tmp = betaCurOff
			betaCurOff = betaNextOff
			betaNextOff = tmp
		}
	}
	return true
}

internal fun BackgroundReferenceEstimator.interpArmBinYawRadImpl(a: Arena, bin0: Int, bin1: Int, tRel: Double): Double {
	if (bin1 <= bin0) return 0.0
	if (bin1 - bin0 == 1) return a.gridObs[BackgroundReferenceEstimator.HMM_BIN_META_OFF + bin0 * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE + BackgroundReferenceEstimator.BM_THSM]
	var lo = bin0
	var hi = bin1 - 1
	while (lo < hi) {
		val mid = (lo + hi) ushr 1
		if (a.gridObs[BackgroundReferenceEstimator.HMM_BIN_META_OFF + mid * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE + BackgroundReferenceEstimator.BM_TREL] < tRel) lo = mid + 1 else hi = mid
	}
	if (lo == bin0) return a.gridObs[BackgroundReferenceEstimator.HMM_BIN_META_OFF + bin0 * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE + BackgroundReferenceEstimator.BM_THSM]
	val off0 = BackgroundReferenceEstimator.HMM_BIN_META_OFF + (lo - 1) * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE
	val off1 = BackgroundReferenceEstimator.HMM_BIN_META_OFF + lo * BackgroundReferenceEstimator.HMM_BIN_META_STRIDE
	val t0 = a.gridObs[off0 + BackgroundReferenceEstimator.BM_TREL]
	val t1 = a.gridObs[off1 + BackgroundReferenceEstimator.BM_TREL]
	val th0 = a.gridObs[off0 + BackgroundReferenceEstimator.BM_THSM]
	val th1 = a.gridObs[off1 + BackgroundReferenceEstimator.BM_THSM]
	val frac = ((tRel - t0) / max(1e-6, t1 - t0)).coerceIn(0.0, 1.0)
	return IkMath.wrapRad(th0 + frac * IkMath.wrapRad(th1 - th0))
}

internal fun BackgroundReferenceEstimator.normalizeLogDistInPlace(buf: DoubleArray, off: Int) {
	var m = -1e30
	for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) {
		val v = buf[off + k]
		if (v > m) m = v
	}
	if (!m.isFinite()) {
		val u = -ln(BackgroundReferenceEstimator.ARM_HMM_K.toDouble())
		for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) buf[off + k] = u
		return
	}
	var sum = 0.0
	for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) sum += exp(buf[off + k] - m)
	val lse = m + ln(max(sum, 1e-300))
	for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) buf[off + k] -= lse
}

internal fun BackgroundReferenceEstimator.buildArm7TapKernel(sigmaRad: Double, out7: DoubleArray) {
	val dphi = 2.0 * PI / BackgroundReferenceEstimator.ARM_HMM_K
	val sEff = max(sigmaRad, 0.25 * dphi)
	val inv2s2 = 0.5 / (sEff * sEff)
	var sum = 0.0
	for (d in -3..3) {
		val x = d * dphi
		val w = exp(-(x * x) * inv2s2)
		out7[d + 3] = w
		sum += w
	}
	val inv = 1.0 / max(sum, 1e-300)
	for (i in 0 until 7) out7[i] *= inv
}

internal fun BackgroundReferenceEstimator.convolveArmLog7Tap(
	a: Arena,
	srcBuf: DoubleArray,
	srcOff: Int,
	k7: DoubleArray,
	dstBuf: DoubleArray,
	dstOff: Int,
) {
	var m = -1e30
	for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) {
		val v = srcBuf[srcOff + k]
		if (v > m) m = v
	}
	if (!m.isFinite()) {
		val u = -ln(BackgroundReferenceEstimator.ARM_HMM_K.toDouble())
		for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) dstBuf[dstOff + k] = u
		return
	}
	var sumP = 0.0
	for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) {
		val p = exp(srcBuf[srcOff + k] - m)
		a.huberTx[k] = p
		sumP += p
	}
	val invSum = 1.0 / max(sumP, 1e-300)
	for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) a.huberTx[k] *= invSum
	val keep = 1.0 - BackgroundReferenceEstimator.ARM_HMM_UNIF_SLIP
	val slipUnif = BackgroundReferenceEstimator.ARM_HMM_UNIF_SLIP / BackgroundReferenceEstimator.ARM_HMM_K
	for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) {
		var conv = 0.0
		for (d in -3..3) {
			var idx = k - d
			if (idx < 0) {
				idx += BackgroundReferenceEstimator.ARM_HMM_K
			} else if (idx >= BackgroundReferenceEstimator.ARM_HMM_K) {
				idx -= BackgroundReferenceEstimator.ARM_HMM_K
			}
			conv += k7[d + 3] * a.huberTx[idx]
		}
		dstBuf[dstOff + k] = ln(max(keep * conv + slipUnif, 1e-300))
	}
	normalizeLogDistInPlace(dstBuf, dstOff)
}

internal fun BackgroundReferenceEstimator.buildArmWrappedGaussianKernel(
	shiftRad: Double,
	sigmaRad: Double,
	pSlip: Double,
	slipSigRad: Double,
	outBuf: DoubleArray,
	outOff: Int,
) {
	val dphi = 2.0 * PI / BackgroundReferenceEstimator.ARM_HMM_K
	val sEff = max(sigmaRad, 0.25 * dphi)
	val inv2s2 = 0.5 / (sEff * sEff)
	val twoPi = 2.0 * PI
	var sumG = 0.0
	for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) {
		val d1 = IkMath.wrapRad(k * dphi - shiftRad)
		val d2 = d1 + twoPi
		val d3 = d1 - twoPi
		val g = exp(-(d1 * d1) * inv2s2) + exp(-(d2 * d2) * inv2s2) + exp(-(d3 * d3) * inv2s2)
		outBuf[outOff + k] = g
		sumG += g
	}
	val invG = 1.0 / max(sumG, 1e-300)
	for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) outBuf[outOff + k] *= invG
	if (pSlip > 0.0) {
		val ssEff = max(slipSigRad, dphi)
		val inv2ss2 = 0.5 / (ssEff * ssEff)
		var sumS = 0.0
		for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) {
			val d1 = IkMath.wrapRad(k * dphi - shiftRad)
			val d2 = d1 + twoPi
			val d3 = d1 - twoPi
			sumS += exp(-(d1 * d1) * inv2ss2) + exp(-(d2 * d2) * inv2ss2) + exp(-(d3 * d3) * inv2ss2)
		}
		val invS = 1.0 / max(sumS, 1e-300)
		var sumTot = 0.0
		for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) {
			val d1 = IkMath.wrapRad(k * dphi - shiftRad)
			val d2 = d1 + twoPi
			val d3 = d1 - twoPi
			val gs = (exp(-(d1 * d1) * inv2ss2) + exp(-(d2 * d2) * inv2ss2) + exp(-(d3 * d3) * inv2ss2)) * invS
			val v = (1.0 - pSlip) * outBuf[outOff + k] + pSlip * gs
			outBuf[outOff + k] = v
			sumTot += v
		}
		val invTot = 1.0 / max(sumTot, 1e-300)
		for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) outBuf[outOff + k] *= invTot
	}
}

internal fun BackgroundReferenceEstimator.convolveArmLogFull(
	a: Arena,
	srcBuf: DoubleArray,
	srcOff: Int,
	kernBuf: DoubleArray,
	kernOff: Int,
	dstBuf: DoubleArray,
	dstOff: Int,
) {
	var m = -1e30
	for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) {
		val v = srcBuf[srcOff + k]
		if (v > m) m = v
	}
	if (!m.isFinite()) {
		val u = -ln(BackgroundReferenceEstimator.ARM_HMM_K.toDouble())
		for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) dstBuf[dstOff + k] = u
		return
	}
	var sumP = 0.0
	for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) {
		val p = exp(srcBuf[srcOff + k] - m)
		a.huberTx[k] = p
		sumP += p
	}
	val invSum = 1.0 / max(sumP, 1e-300)
	for (j in 0 until BackgroundReferenceEstimator.ARM_HMM_K) a.huberTx[j] *= invSum
	for (k in 0 until BackgroundReferenceEstimator.ARM_HMM_K) {
		var conv = 0.0
		for (j in 0 until BackgroundReferenceEstimator.ARM_HMM_K) {
			var d = k - j
			if (d < 0) d += BackgroundReferenceEstimator.ARM_HMM_K
			conv += kernBuf[kernOff + d] * a.huberTx[j]
		}
		dstBuf[dstOff + k] = ln(max(conv, 1e-300))
	}
	normalizeLogDistInPlace(dstBuf, dstOff)
}

package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.Arena
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

// -------------------------------------------------------------------------
// Mounting Pass (Cue A/C/B + Circular Fisher Prior)
// -------------------------------------------------------------------------

/**
 * Non-causal Cue A (full-torso bends) + Cue C (drift-separated walk torso) + Cue B (indoor walk legs)
 * mounting estimator on slots `0..6` ONLY (NO parked knee-hinge!), fused with strictly exiting-only
 * circular Fisher prior (`f_scale = (1 / 0.20) / (3.5 deg)^2`).
 */
internal fun BackgroundReferenceEstimator.runMountingPassForLatestEpoch(
	a: Arena,
	epSegStart: Int,
	nSegs: Int,
	startSeq: Long,
	tNextStartSess: Double,
	mountClearedInWin: Boolean,
	useWarmStart: Boolean,
	mode6T: Boolean,
	standHmdY: Double,
	epoch: Long,
	paced: Boolean,
	outMBgDeg: DoubleArray,
	outMountFisher: DoubleArray,
): Int {
	outMBgDeg.fill(0.0)
	outMountFisher.fill(0.0)
	a.vec9E.fill(0.0)
	a.vec9F.fill(0.0)
	a.vec9G.fill(0.0)
	if (!runMountingPass || epSegStart >= nSegs) return 0
	val epOff = a.segStartIdx[epSegStart]
	val epEnd = a.segEndIdx[nSegs - 1]
	val ns = epEnd - epOff
	if (ns < 25) return 0
	val epSeq0 = startSeq + epOff
	val dtMed = a.segDtMed[epSegStart]
	val t0Abs = a.ringTSec[ringIdx(epSeq0)]

	// 1. Zero-phase 3.0 Hz HMD position -> trkBufA[0 .. ns*3)
	val tau3 = 1.0 / (2.0 * PI * 3.0)
	for (axis in 0 until 3) {
		for (i in 0 until ns) {
			if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return -1
			a.filtFwd[i] = a.ringHmdPos[ringIdx(epSeq0 + i) * 3 + axis].toDouble()
		}
		if (!zpFiltFilt1ChPaced(a, epSeq0, ns, dtMed, tau3, BackgroundReferenceEstimator.Z_BUTTER, BackgroundReferenceEstimator.GAP_RESET_S, epoch, paced, startSeq)) return -1
		for (i in 0 until ns) {
			if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return -1
			a.trkBufA[i * 3 + axis] = a.filtFwd[i].toFloat()
		}
	}

	// 2. Zero-phase CHEST 4.2 Hz accel XZ envelope (0.35 s fwd-bwd EMA) -> trkBufB[0 .. ns),
	//    followed by chest Y |accel| kept in a.filtFwd[0 .. ns) (never overwritten during mounting!)
	a.trkBufB.fill(0f, 0, ns)
	for (axisIdx in 0 until 2) {
		val axis = if (axisIdx == 0) 0 else 2
		for (i in 0 until ns) {
			if ((i and 31) == 0 && checkAbortNow(paced, epoch, startSeq)) return -1
			val rIdx = ringIdx(epSeq0 + i)
			val ax = a.ringImuAcc[rIdx * 27 + 2 * 3 + 0].toDouble()
			val az = a.ringImuAcc[rIdx * 27 + 2 * 3 + 2].toDouble()
			val th2 = interpWindowYawRad(a, epSegStart, nSegs, epOff + i, startSeq, 2)
			val c2 = cos(th2)
			val s2 = sin(th2)
			a.filtFwd[i] = if (axis == 0) (c2 * ax + s2 * az) else (-s2 * ax + c2 * az)
		}
		if (!zpSvf41ChPaced(a, epSeq0, ns, dtMed, BackgroundReferenceEstimator.SVF4_FC_HZ, BackgroundReferenceEstimator.GAP_RESET_S, epoch, paced, startSeq)) return -1
		for (i in 0 until ns) {
			if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return -1
			val v = a.filtFwd[i].toFloat()
			a.trkBufB[i] += v * v
		}
	}
	for (i in 0 until ns) {
		if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return -1
		a.filtFwd[i] = sqrt(max(0.0, a.trkBufB[i].toDouble()))
	}
	emaSmoothFwdBwdInPlace(a, epSeq0, ns, 0.35)
	if (checkAbortNow(paced, epoch, startSeq)) return -1
	for (i in 0 until ns) {
		if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return -1
		a.trkBufB[i] = a.filtFwd[i].toFloat()
	}
	// Now filter chest Y accel LAST so |a_ch_y| remains intact in a.filtFwd[0 .. ns)
	for (i in 0 until ns) {
		if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return -1
		a.filtFwd[i] = a.ringImuAcc[ringIdx(epSeq0 + i) * 27 + 2 * 3 + 1].toDouble()
	}
	if (!zpSvf41ChPaced(a, epSeq0, ns, dtMed, BackgroundReferenceEstimator.SVF4_FC_HZ, BackgroundReferenceEstimator.GAP_RESET_S, epoch, paced, startSeq)) return -1
	for (i in 0 until ns) {
		if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return -1
		a.filtFwd[i] = abs(a.filtFwd[i])
	}

	// 3. HMD yaw (zenith -r[5]>0 branch), centered +-0.20 s speed/wdir/vy, h_ratio, strict_up & dist_up_s
	var sumStandY = 0.0
	var nStandY = 0
	val reqAllMountMask = if (mode6T) 0x7D else 0x7F
	for (i in 0 until ns) {
		// Heavy per-frame 7-slot angular-rate check: check clock every 16 frames to cap slice <= 0.37 ms.
		if ((i and 15) == 0 && checkAbortNow(paced, epoch, startSeq)) return -1
		val rIdx = ringIdx(epSeq0 + i)
		unpackQuat3ToMat3(a.ringHmdQ3, rIdx * 3, a.vec9A, 0)
		a.trkBufA[BackgroundReferenceEstimator.MNT_HY_OFF + i] = IkMath.hmdYawRadFromMat3(a.vec9A, 0).toFloat()
		val fl = a.segFlags[epOff + i].toInt()
		val rfl = a.ringFlags[rIdx]
		val hmdOk = (fl and (BackgroundReferenceEstimator.SFLAG_BAD_GLOBAL or BackgroundReferenceEstimator.SFLAG_SIT or BackgroundReferenceEstimator.SFLAG_KNEEL or BackgroundReferenceEstimator.SFLAG_LIE)) == 0 &&
			(rfl and BackgroundReferenceEstimator.RFLAG_NAT_OK) != 0 &&
			(rfl and BackgroundReferenceEstimator.RFLAG_PAUSE) == 0 &&
			(rfl and reqAllMountMask) == reqAllMountMask
		var minRy = 1.0
		var maxOmDeg = 0.0
		if (hmdOk) {
			for (k in 0 until BackgroundReferenceEstimator.MOUNT_SLOTS) {
				if (mode6T && k == 1) continue
				minRy = min(minRy, a.segUpY7[(epOff + i) * BackgroundReferenceEstimator.MOUNT_SLOTS + k].toDouble() * BackgroundReferenceEstimator.INV_I16)
				val omK = slotOmMagDegAt(a, epSeq0, i, k)
				if (omK > maxOmDeg) maxOmDeg = omK
			}
		}
		val px = a.trkBufA[i * 3 + 0].toDouble()
		val py = a.trkBufA[i * 3 + 1].toDouble()
		val pz = a.trkBufA[i * 3 + 2].toDouble()
		val hmdPosNz = (px * px + py * py + pz * pz) > 1e-6
		val strictUp = hmdOk && hmdPosNz && minRy > 0.86 && maxOmDeg < 60.0 && py > 0.80
		if (strictUp) {
			sumStandY += py
			nStandY++
		}
		// Temporarily mark strict_up in bit 7 of segFlags
		if (strictUp) {
			a.segFlags[epOff + i] = (fl or BackgroundReferenceEstimator.SFLAG_STRICT_UP).toByte()
		} else {
			a.segFlags[epOff + i] = (fl and BackgroundReferenceEstimator.SFLAG_STRICT_UP.inv()).toByte()
		}
	}
	val yStandRef = if (nStandY >= 15) sumStandY / nStandY else max(0.85, standHmdY)
	val bodyH = expectedBodyHeightM.coerceIn(1.00, 2.20)
	for (i in 0 until ns) {
		if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return -1
		val py = a.trkBufA[i * 3 + 1].toDouble()
		a.trkBufB[BackgroundReferenceEstimator.MNT_HRAT_OFF + i] = (1.0 - (yStandRef - py) / bodyH).toFloat()
	}
	// Nearest upright distance (forward + backward) -> trkBufB[MNT_DISTUP_OFF..]
	var lastUpT = -1e9
	for (i in 0 until ns) {
		if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return -1
		val ti = a.ringTSec[ringIdx(epSeq0 + i)] - t0Abs
		if ((a.segFlags[epOff + i].toInt() and BackgroundReferenceEstimator.SFLAG_STRICT_UP) != 0) lastUpT = ti
		a.trkBufB[BackgroundReferenceEstimator.MNT_DISTUP_OFF + i] = (ti - lastUpT).toFloat()
	}
	var nextUpT = 1e9
	for (i in (ns - 1) downTo 0) {
		if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return -1
		val ti = a.ringTSec[ringIdx(epSeq0 + i)] - t0Abs
		if ((a.segFlags[epOff + i].toInt() and BackgroundReferenceEstimator.SFLAG_STRICT_UP) != 0) nextUpT = ti
		val bwd = (nextUpT - ti).toFloat()
		if (bwd < a.trkBufB[BackgroundReferenceEstimator.MNT_DISTUP_OFF + i]) a.trkBufB[BackgroundReferenceEstimator.MNT_DISTUP_OFF + i] = bwd
	}

	// Centered +-0.20 s HMD velocity (spd, wdir, vy)
	val hLag = max(1, (0.20 / max(dtMed, 1e-3)).roundToInt())
	for (i in 0 until ns) {
		if ((i and 31) == 0 && checkAbortActiveNow()) return -1
		val i0 = max(0, i - hLag)
		val i1 = min(ns - 1, i + hLag)
		val dtv = a.ringTSec[ringIdx(epSeq0 + i1)] - a.ringTSec[ringIdx(epSeq0 + i0)]
		if (dtv >= 0.15) {
			val invDt = 1.0 / dtv
			val vx = (a.trkBufA[i1 * 3 + 0] - a.trkBufA[i0 * 3 + 0]) * invDt
			val vy = (a.trkBufA[i1 * 3 + 1] - a.trkBufA[i0 * 3 + 1]) * invDt
			val vz = (a.trkBufA[i1 * 3 + 2] - a.trkBufA[i0 * 3 + 2]) * invDt
			a.trkBufA[BackgroundReferenceEstimator.MNT_SPD_OFF + i] = hypot(vx, vz).toFloat()
			a.trkBufA[BackgroundReferenceEstimator.MNT_WDIR_OFF + i] = atan2(-vx, -vz).toFloat()
			a.hmdAhf[i] = vy.toFloat()
		} else {
			a.trkBufA[BackgroundReferenceEstimator.MNT_SPD_OFF + i] = 0f
			a.trkBufA[BackgroundReferenceEstimator.MNT_WDIR_OFF + i] = 0f
			a.hmdAhf[i] = 0f
		}
	}

	// Compute Cue C and Cue B contiguous walk bout durations into trkBufB
	computeMountWalkBouts(a, epOff, epSeq0, ns, hLag)
	if (checkAbortNow(paced, epoch, startSeq)) return -1

	// Evaluate Cue A + Cue C (slots 0..2) and Cue B (slots 3..6) every 0.20 s -> pool via Cauchy IRLS + Fisher
	val sigWRad = 3.5 * BackgroundReferenceEstimator.DEG_TO_RAD
	val fScale = (1.0 / 0.20) / (sigWRad * sigWRad)
	val durS = a.ringTSec[ringIdx(epSeq0 + ns - 1)] - t0Abs
	val nTicks = min(1501, (durS / 0.20).toInt() + 1)
	val useMp = useWarmStart && !mountClearedInWin

	// Clear exiting accumulators (read by Step 13 atomic arenaLock commit!)
	val exC = a.vec9E
	val exS = a.vec9F
	val exF = a.vec9G
	exC.fill(0.0)
	exS.fill(0.0)
	exF.fill(0.0)

	// Torso slots 0..2: Cue A (full-torso bends) + Cue C (walk torso), pooled SEPARATELY (okA / okC)
	val nBMin = max(14, (0.70 / max(dtMed, 1e-3)).roundToInt())
	val cueCBase = 4600 // disjoint slice inside gridObs (18,910 doubles)
	for (k in 0 until 3) {
		if (mode6T && k == 1) continue
		if (checkAbortNow(paced, epoch, startSeq)) return -1
		var nObsA = 0
		var nObsC = 0
		var nExitA = 0
		var nExitC = 0
		val thCos = if (k == 2) BackgroundReferenceEstimator.COS_20_DEG else BackgroundReferenceEstimator.COS_25_DEG
		val limAz = if (k == 1) 22.0 else 12.0
		for (ti in 0 until nTicks) {
			if (checkAbortActiveNow()) return -1
			val tc = ti * 0.20
			val cIdx = lowerBoundRingT(a, epSeq0, ns, t0Abs, tc)
			val isExit = (a.segFlags[epOff + cIdx].toInt() and BackgroundReferenceEstimator.SFLAG_EXIT_SLICE) != 0
			// Cue A centered 2.5 s bend window (center-tick gated: a_valid[c_idx, k])
			val a0 = lowerBoundRingT(a, epSeq0, ns, t0Abs, tc - 1.25)
			val a1 = upperBoundRingT(a, epSeq0, ns, t0Abs, tc + 1.25)
			if (a1 - a0 >= 4 &&
				evalCueATorsoWindow(a, epSegStart, nSegs, epOff, epSeq0, ns, startSeq, hLag, k, mode6T, thCos, limAz, cIdx, a0, a1, a.vec9A)
			) {
				if (nObsA < 1500) {
					a.gridObs[nObsA * 3 + 0] = tc
					a.gridObs[nObsA * 3 + 1] = a.vec9A[0] // m_a rad
					a.gridObs[nObsA * 3 + 2] = a.vec9A[1] // sig_a rad
					nObsA++
					if (isExit) nExitA++
				}
			}
			// Cue C centered 3.0 s walk torso window (center-tick gated on walk step + sharp obs on 3, 4, k)
			if (a.trkBufB[BackgroundReferenceEstimator.MNT_BOUTC_OFF + cIdx] >= 0.80f &&
				isMountWalkStep(a, epOff, epSeq0, ns, hLag, cIdx, 0, 3) &&
				isGridObsAndSharp(a, epSegStart, nSegs, epOff + cIdx, startSeq, 3) &&
				isGridObsAndSharp(a, epSegStart, nSegs, epOff + cIdx, startSeq, 4) &&
				isGridObsAndSharp(a, epSegStart, nSegs, epOff + cIdx, startSeq, k)
			) {
				val b0 = lowerBoundRingT(a, epSeq0, ns, t0Abs, tc - 1.50)
				val b1 = upperBoundRingT(a, epSeq0, ns, t0Abs, tc + 1.50)
				if (b1 - b0 >= nBMin &&
					evalCueCWalkTorsoWindow(a, epSegStart, nSegs, epOff, epSeq0, ns, startSeq, hLag, k, mode6T, nBMin, b0, b1, a.vec9A)
				) {
					if (nObsC < 1500) {
						a.gridObs[cueCBase + nObsC * 3 + 0] = tc
						a.gridObs[cueCBase + nObsC * 3 + 1] = a.vec9A[0]
						a.gridObs[cueCBase + nObsC * 3 + 2] = 4.5 * BackgroundReferenceEstimator.DEG_TO_RAD
						nObsC++
						if (isExit) nExitC++
					}
				}
			}
		}
		val okA = nObsA >= 3 && (nObsA * 0.20 >= 0.60)
		val okC = nObsC >= 10 && (nObsC * 0.20 >= 2.00)
		if (okA || okC) {
			val poolBase: Int
			val nUse: Int
			val nExUse: Int
			if (okA && okC) {
				System.arraycopy(a.gridObs, cueCBase, a.gridObs, nObsA * 3, nObsC * 3)
				poolBase = 0
				nUse = nObsA + nObsC
				nExUse = nExitA + nExitC
			} else if (okA) {
				poolBase = 0
				nUse = nObsA
				nExUse = nExitA
			} else {
				poolBase = cueCBase
				nUse = nObsC
				nExUse = nExitC
			}
			val muRad = cauchyPoolMountRad(a, poolBase, nUse)
			if (checkAbortNow(paced, epoch, startSeq)) return -1
			val mClampedRad = muRad.coerceIn(-30.0 * BackgroundReferenceEstimator.DEG_TO_RAD, 30.0 * BackgroundReferenceEstimator.DEG_TO_RAD)
			val fWin = (nUse * 0.20) * fScale
			fuseMountWithPrior(a, k, mClampedRad, fWin, nExUse * 0.20 * fScale, useMp, outMBgDeg, outMountFisher, exC, exS, exF)
		} else if (useMp && a.snapMountPriorF[k] > 1e-6) {
			outMountFisher[k] = a.snapMountPriorF[k]
			outMBgDeg[k] = atan2(a.snapMountPriorS[k], a.snapMountPriorC[k]) * BackgroundReferenceEstimator.RAD_TO_DEG
		}
	}

	// Leg zones (3,5) and (4,6): Cue B indoor forward walk + knee-roll & calm-stance knee-yaw guards
	for (zIdx in 0 until 2) {
		if (checkAbortNow(paced, epoch, startSeq)) return -1
		val thK = if (zIdx == 0) 3 else 4
		val shK = if (zIdx == 0) 5 else 6
		val boutOff = if (zIdx == 0) BackgroundReferenceEstimator.MNT_BOUTZ0_OFF else BackgroundReferenceEstimator.MNT_BOUTZ1_OFF
		var nTh = 0
		var nSh = 0
		var nExTh = 0
		var nExSh = 0
		val shBase = 4600 // disjoint slot inside gridObs (18,910 doubles)
		for (ti in 0 until nTicks) {
			if (checkAbortActiveNow()) return -1
			val tc = ti * 0.20
			val cIdx = lowerBoundRingT(a, epSeq0, ns, t0Abs, tc)
			if (a.trkBufB[boutOff + cIdx] < 0.80f) continue
			val b0 = lowerBoundRingT(a, epSeq0, ns, t0Abs, tc - 1.50)
			val b1 = upperBoundRingT(a, epSeq0, ns, t0Abs, tc + 1.50)
			if (b1 - b0 < nBMin) continue
			val isExit = (a.segFlags[epOff + cIdx].toInt() and BackgroundReferenceEstimator.SFLAG_EXIT_SLICE) != 0
			val maskOk = evalCueBLegZoneWindow(a, epSegStart, nSegs, epOff, epSeq0, ns, startSeq, hLag, thK, shK, nBMin, cIdx, b0, b1, a.vec9A)
			if (maskOk < 0) return -1
			if ((maskOk and 1) != 0 && nTh < 1500) {
				a.gridObs[nTh * 3 + 0] = tc
				a.gridObs[nTh * 3 + 1] = a.vec9A[0]
				a.gridObs[nTh * 3 + 2] = a.vec9A[1]
				nTh++
				if (isExit) nExTh++
			}
			if ((maskOk and 2) != 0 && nSh < 1500) {
				a.gridObs[shBase + nSh * 3 + 0] = tc
				a.gridObs[shBase + nSh * 3 + 1] = a.vec9A[2]
				a.gridObs[shBase + nSh * 3 + 2] = a.vec9A[3]
				nSh++
				if (isExit) nExSh++
			}
		}
		// Thigh validation: deadband 5.5 deg + flexed-knee valgus/varus roll guard
		if (nTh >= 10 && nTh * 0.20 >= 2.00) {
			val muTh = IkMath.rampDeadbandRad(cauchyPoolMountRad(a, 0, nTh), 5.5, 4.0).coerceIn(-30.0 * BackgroundReferenceEstimator.DEG_TO_RAD, 30.0 * BackgroundReferenceEstimator.DEG_TO_RAD)
			if (checkAbortNow(paced, epoch, startSeq)) return -1
			val thRollOk = abs(muTh * BackgroundReferenceEstimator.RAD_TO_DEG) <= 5.5 || validateThighKneeRoll(a, epSegStart, nSegs, epOff, epSeq0, ns, startSeq, thK, shK, muTh)
			if (checkAbortNow(paced, epoch, startSeq)) return -1
			if (thRollOk) {
				fuseMountWithPrior(a, thK, muTh, (nTh * 0.20) * fScale, (nExTh * 0.20) * fScale, useMp, outMBgDeg, outMountFisher, exC, exS, exF)
			} else if (useMp && a.snapMountPriorF[thK] > 1e-6) {
				outMountFisher[thK] = a.snapMountPriorF[thK]
				outMBgDeg[thK] = atan2(a.snapMountPriorS[thK], a.snapMountPriorC[thK]) * BackgroundReferenceEstimator.RAD_TO_DEG
			}
		} else if (useMp && a.snapMountPriorF[thK] > 1e-6) {
			outMountFisher[thK] = a.snapMountPriorF[thK]
			outMBgDeg[thK] = atan2(a.snapMountPriorS[thK], a.snapMountPriorC[thK]) * BackgroundReferenceEstimator.RAD_TO_DEG
		}
		// Shin validation: deadband 10.0 deg + calm-stance vs walk knee-yaw guard (<= 6.5 deg)
		if (nSh >= 10 && nSh * 0.20 >= 2.00) {
			val muSh = IkMath.rampDeadbandRad(cauchyPoolMountRad(a, shBase, nSh), 10.0, 4.0).coerceIn(-30.0 * BackgroundReferenceEstimator.DEG_TO_RAD, 30.0 * BackgroundReferenceEstimator.DEG_TO_RAD)
			if (checkAbortNow(paced, epoch, startSeq)) return -1
			val shCalmOk = abs(muSh * BackgroundReferenceEstimator.RAD_TO_DEG) <= 5.0 ||
				validateShinCalmVsWalkYaw(a, epSegStart, nSegs, epOff, epSeq0, ns, startSeq, thK, shK, mode6T, shBase, nSh, t0Abs)
			if (checkAbortNow(paced, epoch, startSeq)) return -1
			if (shCalmOk) {
				fuseMountWithPrior(a, shK, muSh, (nSh * 0.20) * fScale, (nExSh * 0.20) * fScale, useMp, outMBgDeg, outMountFisher, exC, exS, exF)
			} else if (useMp && a.snapMountPriorF[shK] > 1e-6) {
				outMountFisher[shK] = a.snapMountPriorF[shK]
				outMBgDeg[shK] = atan2(a.snapMountPriorS[shK], a.snapMountPriorC[shK]) * BackgroundReferenceEstimator.RAD_TO_DEG
			}
		} else if (useMp && a.snapMountPriorF[shK] > 1e-6) {
			outMountFisher[shK] = a.snapMountPriorF[shK]
			outMBgDeg[shK] = atan2(a.snapMountPriorS[shK], a.snapMountPriorC[shK]) * BackgroundReferenceEstimator.RAD_TO_DEG
		}
	}

	// Persistent mountPriorC/S/F update is deferred to Step 13 atomic arenaLock commit!
	return 1
}

internal fun BackgroundReferenceEstimator.fuseMountWithPrior(
	a: Arena,
	k: Int,
	mRad: Double,
	fWin: Double,
	fEx: Double,
	useMp: Boolean,
	outDeg: DoubleArray,
	outF: DoubleArray,
	exC: DoubleArray,
	exS: DoubleArray,
	exF: DoubleArray,
) {
	val cPr = if (useMp) a.snapMountPriorC[k] else 0.0
	val sPr = if (useMp) a.snapMountPriorS[k] else 0.0
	val fPr = if (useMp) a.snapMountPriorF[k] else 0.0
	val fTot = fPr + fWin
	outF[k] = fTot
	outDeg[k] = if (fTot > 1e-6) atan2(sPr + fWin * sin(mRad), cPr + fWin * cos(mRad)) * BackgroundReferenceEstimator.RAD_TO_DEG else 0.0
	if (fEx > 1e-6) {
		exF[k] = fEx
		exC[k] = fEx * cos(mRad)
		exS[k] = fEx * sin(mRad)
	}
}

internal fun BackgroundReferenceEstimator.computeMountWalkBouts(a: Arena, epOff: Int, epSeq0: Long, ns: Int, hLag: Int) {
	for (z in 0 until 3) {
		val dstOff = when (z) {
			0 -> BackgroundReferenceEstimator.MNT_BOUTC_OFF
			1 -> BackgroundReferenceEstimator.MNT_BOUTZ0_OFF
			else -> BackgroundReferenceEstimator.MNT_BOUTZ1_OFF
		}
		a.trkBufB.fill(0f, dstOff, dstOff + ns)
		val thK = if (z == 1) 3 else 4
		var ir = 0
		while (ir < ns) {
			if ((ir and 31) == 0 && checkAbortActiveNow()) return
			if (!isMountWalkStep(a, epOff, epSeq0, ns, hLag, ir, z, thK)) {
				ir++
				continue
			}
			var jr = ir
			var ga = 0.0
			var lt = ir
			while (jr < ns && ga <= 0.25) {
				if ((jr and 31) == 0 && checkAbortActiveNow()) return
				val step = isMountWalkStep(a, epOff, epSeq0, ns, hLag, jr, z, thK)
				val soft = step || isMountWalkSoft(a, epOff, epSeq0, ns, hLag, jr)
				if (!soft) break
				if (step) {
					lt = jr
					ga = 0.0
				} else if (jr > ir) {
					ga += (a.ringTSec[ringIdx(epSeq0 + jr)] - a.ringTSec[ringIdx(epSeq0 + jr - 1)]).coerceIn(0.0, 0.25)
				}
				jr++
			}
			val dur = (a.ringTSec[ringIdx(epSeq0 + lt)] - a.ringTSec[ringIdx(epSeq0 + ir)]).toFloat()
			for (i in ir..lt) {
				if ((i and 63) == 0 && checkAbortActive()) return
				a.trkBufB[dstOff + i] = dur
			}
			ir = max(jr, lt + 1)
		}
	}
}

internal fun BackgroundReferenceEstimator.isMountWalkSoft(a: Arena, epOff: Int, epSeq0: Long, ns: Int, hLag: Int, i: Int): Boolean {
	val fl = a.segFlags[epOff + i].toInt()
	val rfl = a.ringFlags[ringIdx(epSeq0 + i)]
	if ((fl and (BackgroundReferenceEstimator.SFLAG_BAD_GLOBAL or BackgroundReferenceEstimator.SFLAG_SIT or BackgroundReferenceEstimator.SFLAG_KNEEL or BackgroundReferenceEstimator.SFLAG_LIE)) != 0) return false
	if ((rfl and BackgroundReferenceEstimator.RFLAG_NAT_OK) == 0 || (rfl and BackgroundReferenceEstimator.RFLAG_PAUSE) != 0) return false
	if (a.trkBufA[BackgroundReferenceEstimator.MNT_SPD_OFF + i] < 0.38f) return false
	return abs(centeredHmdTurnRateDeg(a, epSeq0, ns, hLag, i)) <= 26.0
}

internal fun BackgroundReferenceEstimator.isMountWalkStep(a: Arena, epOff: Int, epSeq0: Long, ns: Int, hLag: Int, i: Int, mode: Int, thK: Int): Boolean {
	val fl = a.segFlags[epOff + i].toInt()
	val rfl = a.ringFlags[ringIdx(epSeq0 + i)]
	if ((fl and (BackgroundReferenceEstimator.SFLAG_BAD_GLOBAL or BackgroundReferenceEstimator.SFLAG_SIT or BackgroundReferenceEstimator.SFLAG_KNEEL or BackgroundReferenceEstimator.SFLAG_LIE)) != 0) return false
	if ((rfl and BackgroundReferenceEstimator.RFLAG_NAT_OK) == 0 || (rfl and BackgroundReferenceEstimator.RFLAG_PAUSE) != 0) return false
	if ((rfl and (1 shl 0)) == 0 || (rfl and (1 shl 2)) == 0) return false
	if (a.trkBufB[BackgroundReferenceEstimator.MNT_HRAT_OFF + i] < 0.80f) return false
	val vy = a.hmdAhf[i]
	if (vy < -0.15f || abs(vy) > 0.25f) return false
	val acXz = a.trkBufB[i]
	val acY = a.filtFwd[i]
	if (acXz < 0.12f || acXz > 1.35f || acY > 2.8) return false
	if (a.trkBufA[BackgroundReferenceEstimator.MNT_SPD_OFF + i] < 0.48f) return false
	if (abs(centeredHmdTurnRateDeg(a, epSeq0, ns, hLag, i)) > 26.0) return false
	if (abs(centeredHipTurnRateDeg(a, epSeq0, ns, hLag, i)) > 34.0) return false
	val hpY = a.segUpY7[(epOff + i) * BackgroundReferenceEstimator.MOUNT_SLOTS + 0] * BackgroundReferenceEstimator.INV_I16
	val chY = a.segUpY7[(epOff + i) * BackgroundReferenceEstimator.MOUNT_SLOTS + 2] * BackgroundReferenceEstimator.INV_I16
	if (hpY < 0.80 || chY < 0.78) return false
	val dw = abs(IkMath.wrapDeg((a.trkBufA[BackgroundReferenceEstimator.MNT_WDIR_OFF + i] - a.trkBufA[BackgroundReferenceEstimator.MNT_HY_OFF + i]) * BackgroundReferenceEstimator.RAD_TO_DEG))
	if (mode == 0) {
		return dw <= 16.0 || dw >= 164.0
	}
	if (dw > 16.0 || (rfl and (1 shl thK)) == 0) return false
	return (a.segUpY7[(epOff + i) * BackgroundReferenceEstimator.MOUNT_SLOTS + thK] * BackgroundReferenceEstimator.INV_I16) >= 0.58
}

internal fun BackgroundReferenceEstimator.centeredHmdTurnRateDeg(a: Arena, epSeq0: Long, ns: Int, hLag: Int, i: Int): Double {
	val i0 = max(0, i - hLag)
	val i1 = min(ns - 1, i + hLag)
	val dt = a.ringTSec[ringIdx(epSeq0 + i1)] - a.ringTSec[ringIdx(epSeq0 + i0)]
	if (dt < 0.15) return 999.0
	return IkMath.wrapRad((a.trkBufA[BackgroundReferenceEstimator.MNT_HY_OFF + i1] - a.trkBufA[BackgroundReferenceEstimator.MNT_HY_OFF + i0]).toDouble()) * BackgroundReferenceEstimator.RAD_TO_DEG / dt
}

internal fun BackgroundReferenceEstimator.centeredHipTurnRateDeg(a: Arena, epSeq0: Long, ns: Int, hLag: Int, i: Int): Double {
	val i0 = max(0, i - hLag)
	val i1 = min(ns - 1, i + hLag)
	val dt = a.ringTSec[ringIdx(epSeq0 + i1)] - a.ringTSec[ringIdx(epSeq0 + i0)]
	if (dt < 0.15) return 999.0
	unpackQuat3ToMat3(a.ringImuQ3, ringIdx(epSeq0 + i0) * 27, a.vec9H, 0)
	val y0 = IkMath.verticalYawRadFromMat3(a.vec9H, 0)
	unpackQuat3ToMat3(a.ringImuQ3, ringIdx(epSeq0 + i1) * 27, a.vec9H, 0)
	val y1 = IkMath.verticalYawRadFromMat3(a.vec9H, 0)
	return IkMath.wrapRad(y1 - y0) * BackgroundReferenceEstimator.RAD_TO_DEG / dt
}

internal fun BackgroundReferenceEstimator.slotOmMagDegAt(a: Arena, epSeq0: Long, i: Int, k: Int): Double {
	if (i <= 0) return 0.0
	val rIdx = ringIdx(epSeq0 + i)
	val pIdx = ringIdx(epSeq0 + i - 1)
	val dt = a.ringTSec[rIdx] - a.ringTSec[pIdx]
	if (dt <= 1e-4 || dt > 0.12) return 0.0
	return quatAngleDegFromUnit3(a.ringImuQ3, pIdx * 27 + k * 3, rIdx * 27 + k * 3) / dt
}

internal fun BackgroundReferenceEstimator.slotWorldOmegaAt(
	a: Arena,
	epSegStart: Int,
	nSegs: Int,
	epOff: Int,
	epSeq0: Long,
	startSeq: Long,
	i: Int,
	k: Int,
	out3: DoubleArray,
	outOff: Int,
): Boolean {
	if (i <= 0) {
		out3[outOff + 0] = 0.0
		out3[outOff + 1] = 0.0
		out3[outOff + 2] = 0.0
		return false
	}
	val dt = a.ringTSec[ringIdx(epSeq0 + i)] - a.ringTSec[ringIdx(epSeq0 + i - 1)]
	if (dt <= 1e-4 || dt > 0.12) {
		out3[outOff + 0] = 0.0
		out3[outOff + 1] = 0.0
		out3[outOff + 2] = 0.0
		return false
	}
	alignedMat3At(a, epSegStart, nSegs, epOff + i - 1, startSeq, k, a.vec9C)
	alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, k, a.vec9D)
	val inv2Dt = 0.5 / dt
	// M = R_cur @ R_prev^T -> M[r,c] = sum_m R_cur[r,m] * R_prev[c,m]
	val m21 = a.vec9D[6] * a.vec9C[3] + a.vec9D[7] * a.vec9C[4] + a.vec9D[8] * a.vec9C[5]
	val m12 = a.vec9D[3] * a.vec9C[6] + a.vec9D[4] * a.vec9C[7] + a.vec9D[5] * a.vec9C[8]
	val m02 = a.vec9D[0] * a.vec9C[6] + a.vec9D[1] * a.vec9C[7] + a.vec9D[2] * a.vec9C[8]
	val m20 = a.vec9D[6] * a.vec9C[0] + a.vec9D[7] * a.vec9C[1] + a.vec9D[8] * a.vec9C[2]
	val m10 = a.vec9D[3] * a.vec9C[0] + a.vec9D[4] * a.vec9C[1] + a.vec9D[5] * a.vec9C[2]
	val m01 = a.vec9D[0] * a.vec9C[3] + a.vec9D[1] * a.vec9C[4] + a.vec9D[2] * a.vec9C[5]
	out3[outOff + 0] = (m21 - m12) * inv2Dt
	out3[outOff + 1] = (m02 - m20) * inv2Dt
	out3[outOff + 2] = (m10 - m01) * inv2Dt
	return true
}

internal fun BackgroundReferenceEstimator.torsoEdgeOmegaDiffDegAt(
	a: Arena,
	epSegStart: Int,
	nSegs: Int,
	epOff: Int,
	epSeq0: Long,
	startSeq: Long,
	i: Int,
	k: Int,
	mode6T: Boolean,
): Double {
	if (!slotWorldOmegaAt(a, epSegStart, nSegs, epOff, epSeq0, startSeq, i, k, a.vec6B, 0)) return 0.0
	var best = 1e9
	val nb1 = when {
		k == 0 -> if (mode6T) 2 else 1
		k == 1 -> 0
		else -> if (mode6T) 0 else 1
	}
	if (slotWorldOmegaAt(a, epSegStart, nSegs, epOff, epSeq0, startSeq, i, nb1, a.vec6B, 3)) {
		val dx = a.vec6B[0] - a.vec6B[3]
		val dy = a.vec6B[1] - a.vec6B[4]
		val dz = a.vec6B[2] - a.vec6B[5]
		best = sqrt(dx * dx + dy * dy + dz * dz) * BackgroundReferenceEstimator.RAD_TO_DEG
	}
	if (k == 1 && !mode6T) {
		if (slotWorldOmegaAt(a, epSegStart, nSegs, epOff, epSeq0, startSeq, i, 2, a.vec6B, 3)) {
			val dx = a.vec6B[0] - a.vec6B[3]
			val dy = a.vec6B[1] - a.vec6B[4]
			val dz = a.vec6B[2] - a.vec6B[5]
			val d2 = sqrt(dx * dx + dy * dy + dz * dz) * BackgroundReferenceEstimator.RAD_TO_DEG
			if (d2 < best) best = d2
		}
	}
	return if (best < 1e8) best else 0.0
}

internal fun BackgroundReferenceEstimator.isCueAFrameValid(
	a: Arena,
	epSegStart: Int,
	nSegs: Int,
	epOff: Int,
	epSeq0: Long,
	ns: Int,
	startSeq: Long,
	hLag: Int,
	i: Int,
	k: Int,
	mode6T: Boolean,
	thCos: Double,
	limAz: Double,
): Boolean {
	val fl = a.segFlags[epOff + i].toInt()
	val rIdx = ringIdx(epSeq0 + i)
	val rfl = a.ringFlags[rIdx]
	val reqMask = (if (mode6T) 0x7D else 0x7F) or (1 shl k)
	if ((fl and (BackgroundReferenceEstimator.SFLAG_BAD_GLOBAL or BackgroundReferenceEstimator.SFLAG_SIT or BackgroundReferenceEstimator.SFLAG_KNEEL or BackgroundReferenceEstimator.SFLAG_LIE)) != 0) return false
	if ((rfl and BackgroundReferenceEstimator.RFLAG_NAT_OK) == 0 || (rfl and BackgroundReferenceEstimator.RFLAG_PAUSE) != 0 || (rfl and reqMask) != reqMask) return false
	if (a.trkBufB[BackgroundReferenceEstimator.MNT_DISTUP_OFF + i] > 5.0f) return false
	val hr = a.trkBufB[BackgroundReferenceEstimator.MNT_HRAT_OFF + i]
	if (hr < 0.52f || hr > 0.87f) return false
	if (abs(centeredHmdTurnRateDeg(a, epSeq0, ns, hLag, i)) > 35.0) return false
	if (abs(centeredHipTurnRateDeg(a, epSeq0, ns, hLag, i)) > 40.0) return false
	val uBase = (epOff + i) * BackgroundReferenceEstimator.MOUNT_SLOTS
	if (a.segUpY7[uBase + 5] * BackgroundReferenceEstimator.INV_I16 <= 0.84 || a.segUpY7[uBase + 6] * BackgroundReferenceEstimator.INV_I16 <= 0.84) return false
	if (a.segUpY7[uBase + 3] * BackgroundReferenceEstimator.INV_I16 <= 0.45 || a.segUpY7[uBase + 4] * BackgroundReferenceEstimator.INV_I16 <= 0.45) return false
	val ryHp = a.segUpY7[uBase + 0] * BackgroundReferenceEstimator.INV_I16
	val ryWa = a.segUpY7[uBase + 1] * BackgroundReferenceEstimator.INV_I16
	val ryCh = a.segUpY7[uBase + 2] * BackgroundReferenceEstimator.INV_I16
	val ryK = a.segUpY7[uBase + k] * BackgroundReferenceEstimator.INV_I16
	if (ryHp >= BackgroundReferenceEstimator.COS_25_DEG || (!mode6T && ryWa >= BackgroundReferenceEstimator.COS_25_DEG) || ryCh >= BackgroundReferenceEstimator.COS_20_DEG) return false
	if (ryK <= BackgroundReferenceEstimator.COS_82_DEG || ryK >= thCos) return false
	if (slotOmMagDegAt(a, epSeq0, i, k) > 150.0) return false
	if (torsoEdgeOmegaDiffDegAt(a, epSegStart, nSegs, epOff, epSeq0, startSeq, i, k, mode6T) > 55.0) return false

	val hy = a.trkBufA[BackgroundReferenceEstimator.MNT_HY_OFF + i].toDouble()
	alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, 0, a.vec9C)
	val azHp = atan2(-a.vec9C[1], -a.vec9C[7])
	alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, 2, a.vec9D)
	val azCh = atan2(-a.vec9D[1], -a.vec9D[7])
	if (abs(IkMath.wrapDeg((azCh - azHp) * BackgroundReferenceEstimator.RAD_TO_DEG)) > 12.0) return false
	if (abs(IkMath.wrapDeg((azCh - hy) * BackgroundReferenceEstimator.RAD_TO_DEG)) > 12.0) return false
	val rk = if (k == 0) {
		a.vec9C
	} else if (k == 2) {
		a.vec9D
	} else {
		alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, 1, a.vec9B)
		a.vec9B
	}
	val azK = atan2(-rk[1], -rk[7])
	return abs(IkMath.wrapDeg((azK - hy) * BackgroundReferenceEstimator.RAD_TO_DEG)) <= limAz
}

internal fun BackgroundReferenceEstimator.evalCueATorsoWindow(
	a: Arena,
	epSegStart: Int,
	nSegs: Int,
	epOff: Int,
	epSeq0: Long,
	ns: Int,
	startSeq: Long,
	hLag: Int,
	k: Int,
	mode6T: Boolean,
	thCos: Double,
	limAz: Double,
	cIdx: Int,
	a0: Int,
	a1: Int,
	out2: DoubleArray,
): Boolean {
	if (!isCueAFrameValid(a, epSegStart, nSegs, epOff, epSeq0, ns, startSeq, hLag, cIdx, k, mode6T, thCos, limAz)) {
		return false
	}
	var sxx = 0.0
	var sxz = 0.0
	var szz = 0.0
	var sumX = 0.0
	var sumZ = 0.0
	var sumSin = 0.0
	var cnt = 0
	for (i in a0 until a1) {
		if ((i and 31) == 0 && checkAbortActiveNow()) return false
		if (!isCueAFrameValid(a, epSegStart, nSegs, epOff, epSeq0, ns, startSeq, hLag, i, k, mode6T, thCos, limAz)) {
			continue
		}
		val ryK = a.segUpY7[(epOff + i) * BackgroundReferenceEstimator.MOUNT_SLOTS + k] * BackgroundReferenceEstimator.INV_I16
		val rk = if (k == 0) {
			a.vec9C
		} else if (k == 2) {
			a.vec9D
		} else {
			a.vec9B
		}
		val oyK = IkMath.verticalYawRadFromMat3(rk, 0)
		val cOy = cos(-oyK)
		val sOy = sin(-oyK)
		val vox = cOy * rk[1] + sOy * rk[7]
		val voz = -sOy * rk[1] + cOy * rk[7]
		sxx += vox * vox
		sxz += vox * voz
		szz += voz * voz
		sumX += vox
		sumZ += voz
		sumSin += sqrt(max(1e-4, 1.0 - ryK * ryK))
		cnt++
	}
	if (cnt < 4) return false
	IkMath.svd2x2MountAxisInto(sxx, sxz, szz, a.vec6A)
	var vx = a.vec6A[0]
	var vz = a.vec6A[1]
	val plan = a.vec6A[2]
	val mx = sumX / cnt
	val mz = sumZ / cnt
	if (mx * vx + mz * vz < 0.0) {
		vx = -vx
		vz = -vz
	}
	if (plan < 2.5 || hypot(mx, mz) < 0.20) return false
	val mA = atan2(vx, -vz)
	if (abs(mA) > 40.0 * BackgroundReferenceEstimator.DEG_TO_RAD) return false
	val meanSin = sumSin / cnt
	val baseSig = if (meanSin >= 0.5) 2.0 else 3.0
	out2[0] = mA
	out2[1] = (baseSig * BackgroundReferenceEstimator.DEG_TO_RAD) / max(0.40, meanSin)
	return true
}

internal fun BackgroundReferenceEstimator.evalCueCWalkTorsoWindow(
	a: Arena,
	epSegStart: Int,
	nSegs: Int,
	epOff: Int,
	epSeq0: Long,
	ns: Int,
	startSeq: Long,
	hLag: Int,
	k: Int,
	mode6T: Boolean,
	nBMin: Int,
	b0: Int,
	b1: Int,
	out2: DoubleArray,
): Boolean {
	var nL = 0
	var nR = 0
	var sLx = 0.0
	var sLz = 0.0
	var sRx = 0.0
	var sRz = 0.0
	var nDiff = 0
	val reqMaskC = if (mode6T) 0x1D else 0x1F
	for (i in b0 until b1) {
		if ((i and 31) == 0 && checkAbortActiveNow()) return false
		if (!isMountWalkStep(a, epOff, epSeq0, ns, hLag, i, 0, 3)) continue
		val rfl = a.ringFlags[ringIdx(epSeq0 + i)]
		if ((rfl and reqMaskC) != reqMaskC) continue
		if (!isGridObsAndSharp(a, epSegStart, nSegs, epOff + i, startSeq, 3) ||
			!isGridObsAndSharp(a, epSegStart, nSegs, epOff + i, startSeq, 4) ||
			!isGridObsAndSharp(a, epSegStart, nSegs, epOff + i, startSeq, k)
		) {
			continue
		}
		val hy = a.trkBufA[BackgroundReferenceEstimator.MNT_HY_OFF + i].toDouble()
		val ch = cos(-hy)
		val sh = sin(-hy)
		alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, 3, a.vec9C)
		val lxh = ch * a.vec9C[1] + sh * a.vec9C[7]
		val lzh = -sh * a.vec9C[1] + ch * a.vec9C[7]
		alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, 4, a.vec9D)
		val rxh = ch * a.vec9D[1] + sh * a.vec9D[7]
		val rzh = -sh * a.vec9D[1] + ch * a.vec9D[7]
		if (nL < BackgroundReferenceEstimator.HUBER_CAP) {
			a.huberTx[nL] = lxh
			a.huberTz[nL] = lzh
			sLx += lxh
			sLz += lzh
			nL++
			a.huberSx[nR] = rxh
			a.huberSz[nR] = rzh
			sRx += rxh
			sRz += rzh
			nR++
		}
		alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, k, a.vec9B)
		val oyK = IkMath.verticalYawRadFromMat3(a.vec9B, 0)
		if (nDiff < BackgroundReferenceEstimator.SORT_BUF_CAP) a.sortBuf[nDiff++] = IkMath.wrapRad(oyK - hy)
	}
	if (nL < nBMin || nDiff < nBMin) return false
	val angL = thighSwingAxisAngle(a.huberTx, a.huberTz, nL, sLx / nL, sLz / nL, a.vec6A)
	val angR = thighSwingAxisAngle(a.huberSx, a.huberSz, nR, sRx / nR, sRz / nR, a.vec6A)
	if (!angL.isFinite() || !angR.isFinite()) return false
	if (abs(IkMath.wrapDeg((angL - angR) * BackgroundReferenceEstimator.RAD_TO_DEG)) > 12.0) return false
	val thBias = 0.5 * (angL + angR)
	val medDiff = IkMath.medianInPlace(a.sortBuf, nDiff)
	val mc = IkMath.wrapRad(medDiff - thBias)
	if (abs(mc) > 40.0 * BackgroundReferenceEstimator.DEG_TO_RAD) return false
	out2[0] = mc
	return true
}

internal fun BackgroundReferenceEstimator.thighSwingAxisAngle(xs: DoubleArray, zs: DoubleArray, n: Int, mx: Double, mz: Double, scratch6: DoubleArray): Double {
	var sxx = 0.0
	var sxz = 0.0
	var szz = 0.0
	for (i in 0 until n) {
		val dx = xs[i] - mx
		val dz = zs[i] - mz
		sxx += dx * dx
		sxz += dx * dz
		szz += dz * dz
	}
	IkMath.svd2x2MountAxisInto(sxx, sxz, szz, scratch6)
	var vx = scratch6[0]
	var vz = scratch6[1]
	val pv = scratch6[2]
	val l1 = scratch6[3]
	if (vz > 0.0) {
		vx = -vx
		vz = -vz
	}
	if (pv < 2.2 || l1 < 0.05) return Double.NaN
	val ang = atan2(-vx, -vz)
	return if (abs(ang * BackgroundReferenceEstimator.RAD_TO_DEG) <= 22.0) ang else Double.NaN
}

internal fun BackgroundReferenceEstimator.evalCueBLegZoneWindow(
	a: Arena,
	epSegStart: Int,
	nSegs: Int,
	epOff: Int,
	epSeq0: Long,
	ns: Int,
	startSeq: Long,
	hLag: Int,
	thK: Int,
	shK: Int,
	nBMin: Int,
	cIdx: Int,
	b0: Int,
	b1: Int,
	out4: DoubleArray,
): Int {
	val walkMode = if (thK == 3) 1 else 2
	val cThValid = isMountWalkStep(a, epOff, epSeq0, ns, hLag, cIdx, walkMode, thK)
	if (!cThValid) return 0
	val cRfl = a.ringFlags[ringIdx(epSeq0 + cIdx)]
	val cShValid = (cRfl and (1 shl shK)) != 0 &&
		(a.segUpY7[(epOff + cIdx) * BackgroundReferenceEstimator.MOUNT_SLOTS + shK] * BackgroundReferenceEstimator.INV_I16) >= 0.65
	var mask = 0
	var wAngTh = Double.NaN
	var wAngSh = Double.NaN
	val wdirC = a.trkBufA[BackgroundReferenceEstimator.MNT_WDIR_OFF + cIdx].toDouble()
	val rxDir = cos(wdirC)
	val rzDir = -sin(wdirC)

	for (legIdx in 0 until 2) {
		val k = if (legIdx == 0) thK else shK
		val isTh = (legIdx == 0)
		if (!isTh && !cShValid) continue
		var cnt = 0
		var sxx = 0.0
		var sxz = 0.0
		var szz = 0.0
		var wy2 = 0.0
		var wSxx = 0.0
		var wSxz = 0.0
		var wSzz = 0.0
		var sumVox = 0.0
		var sumVoz = 0.0
		var lastSign = 0
		var reversals = 0
		for (i in max(1, b0) until b1) {
			if ((i and 31) == 0 && checkAbortActiveNow()) return -1
			if (!isMountWalkStep(a, epOff, epSeq0, ns, hLag, i, walkMode, thK)) continue
			if (!isTh) {
				val rfl = a.ringFlags[ringIdx(epSeq0 + i)]
				if ((rfl and (1 shl shK)) == 0 || a.segUpY7[(epOff + i) * BackgroundReferenceEstimator.MOUNT_SLOTS + shK] * BackgroundReferenceEstimator.INV_I16 < 0.65) continue
			}
			val dt = (a.ringTSec[ringIdx(epSeq0 + i)] - a.ringTSec[ringIdx(epSeq0 + i - 1)]).coerceIn(1e-3, 0.25)
			if (dt > 0.12) continue
			alignedMat3At(a, epSegStart, nSegs, epOff + i - 1, startSeq, k, a.vec9C)
			alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, k, a.vec9D)
			// dR = R_prev^T @ R_cur
			val invDt = 1.0 / dt
			val omx = 0.5 * (IkMath.mat3TransMulElem(a.vec9C, a.vec9D, 2, 1) - IkMath.mat3TransMulElem(a.vec9C, a.vec9D, 1, 2)) * invDt
			val omy = 0.5 * (IkMath.mat3TransMulElem(a.vec9C, a.vec9D, 0, 2) - IkMath.mat3TransMulElem(a.vec9C, a.vec9D, 2, 0)) * invDt
			val omz = 0.5 * (IkMath.mat3TransMulElem(a.vec9C, a.vec9D, 1, 0) - IkMath.mat3TransMulElem(a.vec9C, a.vec9D, 0, 1)) * invDt
			if (sqrt(omx * omx + omy * omy + omz * omz) * BackgroundReferenceEstimator.RAD_TO_DEG > 520.0) continue
			if (isTh && abs(omx) >= 0.35) {
				val sg = if (omx > 0.0) 1 else -1
				if (lastSign != 0 && sg != lastSign) reversals++
				lastSign = sg
			}
			sxx += omx * omx
			sxz += omx * omz
			szz += omz * omz
			wy2 += omy * omy
			// World bone swing cross(u, du/dt)
			val ux0 = a.vec9C[1]
			val uy0 = a.vec9C[4]
			val uz0 = a.vec9C[7]
			val dux = (a.vec9D[1] - ux0) * invDt
			val duy = (a.vec9D[4] - uy0) * invDt
			val duz = (a.vec9D[7] - uz0) * invDt
			val swx = uy0 * duz - uz0 * duy
			val swz = ux0 * duy - uy0 * dux
			wSxx += swx * swx
			wSxz += swx * swz
			wSzz += swz * swz

			val oy = IkMath.verticalYawRadFromMat3(a.vec9D, 0)
			val cOy = cos(-oy)
			val sOy = sin(-oy)
			val vox = cOy * a.vec9D[1] + sOy * a.vec9D[7]
			val voz = -sOy * a.vec9D[1] + cOy * a.vec9D[7]
			if (cnt < BackgroundReferenceEstimator.HUBER_CAP) {
				a.huberTx[cnt] = vox
				a.huberTz[cnt] = voz
			}
			sumVox += vox
			sumVoz += voz
			cnt++
		}
		if (cnt < nBMin || (isTh && reversals < 1)) {
			if (isTh) return 0
			continue
		}
		val invC = 1.0 / cnt
		IkMath.svd2x2MountAxisInto(sxx * invC, sxz * invC, szz * invC, a.vec6A)
		var vx = a.vec6A[0]
		var vz = a.vec6A[1]
		val planOm = a.vec6A[2]
		val l1Om = a.vec6A[3]
		if (vx < 0.0) {
			vx = -vx
			vz = -vz
		}
		val l1Sqrt = sqrt(max(0.0, l1Om))
		val minL1 = if (isTh) 0.95 else 1.25
		val maxWy = if (isTh) 1.35 else 0.55
		val wyRat = sqrt(max(0.0, wy2 * invC)) / max(1e-6, l1Sqrt)
		if (planOm < BackgroundReferenceEstimator.SQRT_4P5 || l1Sqrt < minL1 || wyRat > maxWy) continue
		val angOm = atan2(vz, vx)

		val nV = min(cnt, BackgroundReferenceEstimator.HUBER_CAP)
		val mvx = sumVox / cnt
		val mvz = sumVoz / cnt
		var vSxx = 0.0
		var vSxz = 0.0
		var vSzz = 0.0
		for (q in 0 until nV) {
			if ((q and 63) == 0 && checkAbortActive()) return -1
			val dx = a.huberTx[q] - mvx
			val dz = a.huberTz[q] - mvz
			vSxx += dx * dx
			vSxz += dx * dz
			vSzz += dz * dz
		}
		IkMath.svd2x2MountAxisInto(vSxx, vSxz, vSzz, a.vec6A)
		var ux = a.vec6A[0]
		var uz = a.vec6A[1]
		val planV = a.vec6A[2]
		if (ux * sin(angOm) + uz * (-cos(angOm)) < 0.0) {
			ux = -ux
			uz = -uz
		}
		if (planV < 2.2) continue
		val angVown = atan2(ux, -uz)
		if (abs(IkMath.wrapDeg((angVown - angOm) * BackgroundReferenceEstimator.RAD_TO_DEG)) > 12.0) continue
		val mRaw = IkMath.wrapRad(0.70 * angOm + 0.30 * angVown)
		if (abs(mRaw) > 40.0 * BackgroundReferenceEstimator.DEG_TO_RAD) continue

		IkMath.svd2x2MountAxisInto(wSxx * invC, wSxz * invC, wSzz * invC, a.vec6A)
		var wvx = a.vec6A[0]
		var wvz = a.vec6A[1]
		if (wvx * rxDir + wvz * rzDir < 0.0) {
			wvx = -wvx
			wvz = -wvz
		}
		val wAng = atan2(wvz, wvx)
		val sigB = (3.8 * BackgroundReferenceEstimator.DEG_TO_RAD) * sqrt(6.0 / min(planOm * planOm, 25.0))
		if (isTh) {
			wAngTh = wAng
			out4[0] = mRaw
			out4[1] = sigB
			mask = mask or 1
		} else {
			wAngSh = wAng
			out4[2] = mRaw
			out4[3] = sigB
			mask = mask or 2
		}
	}
	if ((mask and 2) != 0) {
		if (!wAngTh.isFinite() || abs(IkMath.wrapDeg((wAngSh - wAngTh) * BackgroundReferenceEstimator.RAD_TO_DEG)) > 14.0) {
			mask = mask and 1
		}
	}
	return mask
}

internal fun BackgroundReferenceEstimator.validateThighKneeRoll(
	a: Arena,
	epSegStart: Int,
	nSegs: Int,
	epOff: Int,
	epSeq0: Long,
	ns: Int,
	startSeq: Long,
	thK: Int,
	shK: Int,
	mThRad: Double,
): Boolean {
	val cm = cos(-mThRad)
	val sm = sin(-mThRad)
	var nFl = 0
	val st = max(1, ns / BackgroundReferenceEstimator.SORT_BUF_CAP)
	var i = 0
	while (i < ns && nFl < BackgroundReferenceEstimator.SORT_BUF_CAP) {
		if ((nFl and 15) == 0 && checkAbortActiveNow()) return false
		val fl = a.segFlags[epOff + i].toInt()
		if ((fl and (BackgroundReferenceEstimator.SFLAG_BAD_GLOBAL or BackgroundReferenceEstimator.SFLAG_SIT or BackgroundReferenceEstimator.SFLAG_KNEEL or BackgroundReferenceEstimator.SFLAG_LIE)) == 0) {
			alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, thK, a.vec9C)
			alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, shK, a.vec9D)
			val r01 = IkMath.mat3TransMulElem(a.vec9C, a.vec9D, 0, 1)
			val r11 = IkMath.mat3TransMulElem(a.vec9C, a.vec9D, 1, 1)
			val r21 = IkMath.mat3TransMulElem(a.vec9C, a.vec9D, 2, 1)
			val pitch = atan2(-r21, r11) * BackgroundReferenceEstimator.RAD_TO_DEG
			if (abs(pitch) > 22.0) {
				a.sortBuf[nFl] = abs(atan2(r01, r11) * BackgroundReferenceEstimator.RAD_TO_DEG)
				// Apply R_th * R_y(-mThRad) -> col 0 & 2 mix; (R_th*Ry(-m))^T @ R_sh col 1
				val x01 = cm * r01 - sm * r21
				a.huberTx[nFl] = abs(atan2(x01, r11) * BackgroundReferenceEstimator.RAD_TO_DEG)
				nFl++
			}
		}
		i += st
	}
	if (nFl < 15) return true
	val rBef = IkMath.medianInPlace(a.sortBuf, nFl)
	val rAft = IkMath.medianInPlace(a.huberTx, nFl)
	return rAft <= rBef + 2.0
}

internal fun BackgroundReferenceEstimator.validateShinCalmVsWalkYaw(
	a: Arena,
	epSegStart: Int,
	nSegs: Int,
	epOff: Int,
	epSeq0: Long,
	ns: Int,
	startSeq: Long,
	thK: Int,
	shK: Int,
	mode6T: Boolean,
	shBase: Int,
	nSh: Int,
	t0Abs: Double,
): Boolean {
	var nSt = 0
	val st = max(1, ns / BackgroundReferenceEstimator.SORT_BUF_CAP)
	var i = 0
	while (i < ns && nSt < BackgroundReferenceEstimator.SORT_BUF_CAP) {
		if ((i and 31) == 0 && checkAbortActiveNow()) return false
		val fl = a.segFlags[epOff + i].toInt()
		if ((fl and (BackgroundReferenceEstimator.SFLAG_BAD_GLOBAL or BackgroundReferenceEstimator.SFLAG_SIT or BackgroundReferenceEstimator.SFLAG_KNEEL or BackgroundReferenceEstimator.SFLAG_LIE)) == 0) {
			val rIdx = ringIdx(epSeq0 + i)
			val rfl = a.ringFlags[rIdx]
			val hmdOk = (rfl and BackgroundReferenceEstimator.RFLAG_NAT_OK) != 0 && (rfl and BackgroundReferenceEstimator.RFLAG_PAUSE) == 0
			val reqMask = if (mode6T) 0x7D else 0x7F
			val allTkOk = (rfl and reqMask) == reqMask
			var minUp = 1.0
			if (hmdOk && allTkOk) {
				val uBase = (epOff + i) * BackgroundReferenceEstimator.MOUNT_SLOTS
				for (k in 0 until BackgroundReferenceEstimator.MOUNT_SLOTS) {
					if (mode6T && k == 1) continue
					val uy = a.segUpY7[uBase + k] * BackgroundReferenceEstimator.INV_I16
					if (uy < minUp) minUp = uy
				}
			} else {
				minUp = 0.0
			}
			var isStand = minUp > 0.94
			if (isStand && i > 0) {
				val dt = a.ringTSec[rIdx] - a.ringTSec[ringIdx(epSeq0 + i - 1)]
				if (dt > 1e-4 && dt <= 0.12) {
					val pIdx = ringIdx(epSeq0 + i - 1)
					val omTh = quatAngleDegFromUnit3(a.ringImuQ3, pIdx * 27 + thK * 3, rIdx * 27 + thK * 3) / dt
					val omSh = quatAngleDegFromUnit3(a.ringImuQ3, pIdx * 27 + shK * 3, rIdx * 27 + shK * 3) / dt
					if (omTh >= 40.0 || omSh >= 40.0) isStand = false
				}
			}
			if (isStand) {
				alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, thK, a.vec9C)
				alignedMat3At(a, epSegStart, nSegs, epOff + i, startSeq, shK, a.vec9D)
				a.sortBuf[nSt++] = IkMath.wrapDeg((IkMath.verticalYawRadFromMat3(a.vec9D, 0) - IkMath.verticalYawRadFromMat3(a.vec9C, 0)) * BackgroundReferenceEstimator.RAD_TO_DEG)
			}
		}
		i += st
	}
	// Sample walk knee-yaw directly across the nSh walk ticks (never striding ns/256 and dropping 80% of walk!)
	var nWk = 0
	val wkStep = max(1, nSh / BackgroundReferenceEstimator.HUBER_CAP)
	var wi = 0
	while (wi < nSh && nWk < BackgroundReferenceEstimator.HUBER_CAP) {
		if ((nWk and 15) == 0 && checkAbortActiveNow()) return false
		val tc = a.gridObs[shBase + wi * 3 + 0]
		val cIdx = lowerBoundRingT(a, epSeq0, ns, t0Abs, tc)
		val fl = a.segFlags[epOff + cIdx].toInt()
		if ((fl and (BackgroundReferenceEstimator.SFLAG_BAD_GLOBAL or BackgroundReferenceEstimator.SFLAG_SIT or BackgroundReferenceEstimator.SFLAG_KNEEL or BackgroundReferenceEstimator.SFLAG_LIE)) == 0) {
			alignedMat3At(a, epSegStart, nSegs, epOff + cIdx, startSeq, thK, a.vec9C)
			alignedMat3At(a, epSegStart, nSegs, epOff + cIdx, startSeq, shK, a.vec9D)
			a.huberTx[nWk++] = IkMath.wrapDeg((IkMath.verticalYawRadFromMat3(a.vec9D, 0) - IkMath.verticalYawRadFromMat3(a.vec9C, 0)) * BackgroundReferenceEstimator.RAD_TO_DEG)
		}
		wi += wkStep
	}
	if (nSt < 10 || nWk < 8) return true
	val kSt = IkMath.medianInPlace(a.sortBuf, nSt)
	val kWk = IkMath.medianInPlace(a.huberTx, nWk)
	return abs(IkMath.wrapDeg(kWk - kSt)) <= 6.5
}

internal fun BackgroundReferenceEstimator.cauchyPoolMountRad(a: Arena, baseOff: Int, nObs: Int): Double {
	if (nObs <= 0) return 0.0
	var sw = 0.0
	var cw = 0.0
	val minSig = 1.5 * BackgroundReferenceEstimator.DEG_TO_RAD
	for (i in 0 until nObs) {
		if ((i and 63) == 0 && checkAbortActive()) return 0.0
		val th = a.gridObs[baseOff + i * 3 + 1]
		val sg = max(a.gridObs[baseOff + i * 3 + 2], minSig)
		val w0 = 1.0 / (sg * sg)
		sw += w0 * sin(th)
		cw += w0 * cos(th)
	}
	var mu = if (sw * sw + cw * cw > 1e-12) atan2(sw, cw) else 0.0
	val invSc = 1.0 / (6.0 * BackgroundReferenceEstimator.DEG_TO_RAD)
	for (it in 0 until 12) {
		if (checkAbortActiveNow()) return 0.0
		var num = 0.0
		var den = 0.0
		for (i in 0 until nObs) {
			if ((i and 63) == 0 && checkAbortActive()) return 0.0
			val th = a.gridObs[baseOff + i * 3 + 1]
			val sg = max(a.gridObs[baseOff + i * 3 + 2], minSig)
			val w0 = 1.0 / (sg * sg)
			val res = IkMath.wrapRad(th - mu)
			val u = res * invSc
			val wc = w0 / (1.0 + u * u)
			num += wc * res
			den += wc
		}
		if (den <= 1e-12) break
		mu = IkMath.wrapRad(mu + num / den)
	}
	return mu
}

internal fun BackgroundReferenceEstimator.emaSmoothFwdBwdInPlace(a: Arena, segSeq0: Long, ns: Int, tauS: Double) {
	if (ns < 2 || tauS <= 1e-6) return
	var yf = a.filtFwd[0]
	a.filtXExt[0] = yf
	for (i in 1 until ns) {
		if ((i and 63) == 0 && checkAbortActive()) return
		val dt = (a.ringTSec[ringIdx(segSeq0 + i)] - a.ringTSec[ringIdx(segSeq0 + i - 1)]).coerceIn(1e-4, 0.25)
		val al = if (dt > 0.15) 1.0 else (1.0 - exp(-dt / tauS))
		yf += al * (a.filtFwd[i] - yf)
		a.filtXExt[i] = yf
	}
	var yb = a.filtXExt[ns - 1]
	a.filtFwd[ns - 1] = yb
	for (i in (ns - 2) downTo 0) {
		if ((i and 63) == 0 && checkAbortActive()) return
		val dt = (a.ringTSec[ringIdx(segSeq0 + i + 1)] - a.ringTSec[ringIdx(segSeq0 + i)]).coerceIn(1e-4, 0.25)
		val al = if (dt > 0.15) 1.0 else (1.0 - exp(-dt / tauS))
		yb += al * (a.filtXExt[i] - yb)
		a.filtFwd[i] = yb
	}
}

internal fun BackgroundReferenceEstimator.isGridObsAndSharp(a: Arena, epSegStart: Int, nSegs: Int, winIdx: Int, startSeq: Long, k: Int): Boolean {
	for (s in epSegStart until nSegs) {
		if (winIdx >= a.segStartIdx[s] && winIdx < a.segEndIdx[s]) {
			val mOff = a.segGridOff[s]
			val mLen = a.segGridLen[s]
			if (mLen <= 0) return false
			val tRel = a.ringTSec[ringIdx(startSeq + winIdx)] - a.ringTSec[ringIdx(startSeq + a.segStartIdx[s])]
			val gm = mOff + nearestGridLocal(a, mOff, mLen, tRel)
			val st = a.gridByte[gm * BackgroundReferenceEstimator.GRID_BYTE_STRIDE + BackgroundReferenceEstimator.GB_OBSST + k].toInt()
			val sig = a.gridDiag32[gm * BackgroundReferenceEstimator.GRID_DIAG32_STRIDE + BackgroundReferenceEstimator.GD_SIGSM + k]
			return st == BackgroundReferenceEstimator.OBS_OBSERVED && sig <= 6.0f
		}
	}
	return false
}

internal fun BackgroundReferenceEstimator.alignedMat3At(a: Arena, epSegStart: Int, nSegs: Int, winIdx: Int, startSeq: Long, k: Int, out9: DoubleArray) {
	val rIdx = ringIdx(startSeq + winIdx)
	unpackQuat3ToMat3(a.ringImuQ3, rIdx * 27 + k * 3, a.vec9H, 0)
	val th = interpWindowYawRad(a, epSegStart, nSegs, winIdx, startSeq, k)
	val c = cos(th)
	val s = sin(th)
	// R_y(th) @ R_adj
	for (col in 0 until 3) {
		val r0 = a.vec9H[col]
		val r1 = a.vec9H[3 + col]
		val r2 = a.vec9H[6 + col]
		out9[col] = c * r0 + s * r2
		out9[3 + col] = r1
		out9[6 + col] = -s * r0 + c * r2
	}
}

internal fun BackgroundReferenceEstimator.interpWindowYawRad(a: Arena, epSegStart: Int, nSegs: Int, winIdx: Int, startSeq: Long, k: Int): Double {
	for (s in epSegStart until nSegs) {
		if (winIdx >= a.segStartIdx[s] && winIdx < a.segEndIdx[s]) {
			val tRel = a.ringTSec[ringIdx(startSeq + winIdx)] - a.ringTSec[ringIdx(startSeq + a.segStartIdx[s])]
			return interpGridYawRad(a, a.segGridOff[s], a.segGridLen[s], tRel, k)
		}
	}
	return 0.0
}

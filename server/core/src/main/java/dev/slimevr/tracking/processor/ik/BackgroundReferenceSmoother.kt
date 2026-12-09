package dev.slimevr.tracking.processor.ik

import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.Arena
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.BackgroundReferenceResult
import dev.slimevr.tracking.processor.ik.BackgroundReferenceEstimator.ResetType
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

// -------------------------------------------------------------------------
// 9x9 S^1 Forward-Backward Smoother, Fix A Chain & Solve Pipeline
// -------------------------------------------------------------------------

internal fun BackgroundReferenceEstimator.snapshotPriorsForSolveLocked(
	epoch: Long,
	heldArmPair: Long,
	armStateFlags: Int,
	workerStartNs: Long = 0L,
): Arena? = synchronized(arenaLock) {
	val a = arena ?: return@synchronized null
	if (solveEpoch.get() != epoch || !enabled || pausedForCalibration || pausedForTracking || hmdStabilizing) return@synchronized null
	if (workerStartNs != 0L) lastSolveStartNs = workerStartNs
	a.snapUseWarmStart = warmStartEnabled
	a.snapHeldArmPair = heldArmPair
	a.snapArmStateFlags = armStateFlags
	a.armHoldCandidates = 0
	a.snapMountEpoch = currentMountEpoch
	a.snapLastExitedTSec = lastExitedTSec
	a.snapLastSolveTSec = lastSolveTSec
	a.snapSolveStrideS = safeSolveStrideS()
	a.snapCausalStandHmdY = causalStandHmdY
	a.snapCausalStandCount = causalStandCount
	a.snapYawPriorValid = yawPriorValid
	a.snapYawPriorRc = yawPriorRc
	a.snapYawPriorTSec = yawPriorTSec
	System.arraycopy(yawPriorMu, 0, a.snapYawPriorMu, 0, BackgroundReferenceEstimator.NUM_IMUS)
	System.arraycopy(yawPriorL, 0, a.snapYawPriorL, 0, BackgroundReferenceEstimator.NUM_IMUS * BackgroundReferenceEstimator.NUM_IMUS)
	System.arraycopy(mountPriorC, 0, a.snapMountPriorC, 0, BackgroundReferenceEstimator.MOUNT_SLOTS)
	System.arraycopy(mountPriorS, 0, a.snapMountPriorS, 0, BackgroundReferenceEstimator.MOUNT_SLOTS)
	System.arraycopy(mountPriorF, 0, a.snapMountPriorF, 0, BackgroundReferenceEstimator.MOUNT_SLOTS)
	System.arraycopy(calPriorRc, 0, a.snapCalPriorRc, 0, BackgroundReferenceEstimator.CAL_PRIOR_HIST_CAP)
	a.snapCalPriorWriteIdx = calPriorWriteIdx
	a.snapCalPriorLastSlot = calPriorLastSlot
	System.arraycopy(calPriorEdgeYaw, 0, a.snapCalPriorEdgeYaw, 0, BackgroundReferenceEstimator.CAL_PRIOR_HIST_CAP * BackgroundReferenceEstimator.NUM_EDGES_TOTAL)
	System.arraycopy(calPriorEdgeLocked, 0, a.snapCalPriorEdgeLocked, 0, BackgroundReferenceEstimator.CAL_PRIOR_HIST_CAP * BackgroundReferenceEstimator.NUM_EDGES_TOTAL)
	val pendingReanchor = pendingStrapPriorReanchorMask.getAndSet(0)
	if (pendingReanchor != 0) {
		for (e in 0 until BackgroundReferenceEstimator.M4A_EDGE_COUNT) {
			if ((pendingReanchor and (1 shl e)) != 0) {
				a.gPrior.fill(0.0, e * 36, e * 36 + 36)
				a.rhsPrior.fill(0.0, e * 6, e * 6 + 6)
			}
		}
		strapPriorHasData = hasNonZeroGram(a.gPrior)
	}
	System.arraycopy(frozenOnlineU, 0, snapFrozenOnlineU, 0, BackgroundReferenceEstimator.NUM_EDGES_TOTAL * 6)
	snapFrozenOnlineLockedMask = frozenOnlineLockedMask
	snapHasFrozenOnlineU = hasFrozenOnlineU
	snapHasOmYawComp = hasOmYawComp
	if (snapHasOmYawComp) {
		System.arraycopy(omYcRc, 0, snapOmYcRc, 0, BackgroundReferenceEstimator.CAL_PRIOR_HIST_CAP)
		System.arraycopy(omYcRad, 0, snapOmYcRad, 0, BackgroundReferenceEstimator.CAL_PRIOR_HIST_CAP * BackgroundReferenceEstimator.MOUNT_SLOTS)
	}
	if (a.snapUseWarmStart && strapPriorHasData) {
		System.arraycopy(a.gPrior, 0, a.gRun, 0, BackgroundReferenceEstimator.NUM_EDGES_TOTAL * 36)
		System.arraycopy(a.rhsPrior, 0, a.rhsRun, 0, BackgroundReferenceEstimator.NUM_EDGES_TOTAL * 6)
	} else {
		a.gRun.fill(0.0)
		a.rhsRun.fill(0.0)
	}
	a
}

internal fun BackgroundReferenceEstimator.commitIdlePriorsLocked(
	a: Arena,
	epoch: Long,
	startSeq: Long,
	standUpdated: Boolean,
	mountClearedInWin: Boolean,
	idleYawAdv: Boolean,
	tNextStartSess: Double,
): Boolean = synchronized(arenaLock) {
	if (solveEpoch.get() != epoch ||
		arena !== a ||
		isRingOverwritten(startSeq) ||
		!enabled ||
		pausedForCalibration ||
		pausedForTracking
	) {
		recordAbort(startSeq, epoch)
		return@synchronized false
	}
	if (standUpdated) {
		causalStandHmdY = a.snapCausalStandHmdY
		causalStandCount = a.snapCausalStandCount
	}
	if (mountClearedInWin) {
		strapPriorHasData = false
		a.gPrior.fill(0.0)
		a.rhsPrior.fill(0.0)
		a.logPExitArm.fill(0.0)
		a.armPriorValid.fill(false)
		a.armPriorRc.fill(-1)
		a.armPriorTSec.fill(0.0)
		a.logPExitArmCh1.fill(0.0)
		a.armPriorValidCh1.fill(false)
		a.armPriorRcCh1.fill(-1)
		a.armPriorTSecCh1.fill(0.0)
		a.armDeffPrev.fill(0.0)
		a.armDeffAccLoss.fill(0f)
		a.armDeffAccW.fill(0.0)
		a.armCh2MRad.fill(0.0)
		a.armCh2MValid.fill(0.0)
		a.armCh2MN.fill(0.0)
		a.armCh2MT.fill(-1e9)
		mountPriorC.fill(0.0)
		mountPriorS.fill(0.0)
		mountPriorF.fill(0.0)
	}
	if (idleYawAdv) {
		System.arraycopy(a.mat9H, 0, yawPriorL, 0, 81)
		yawPriorTSec = tNextStartSess
	}
	true
}

internal fun BackgroundReferenceEstimator.publishIdleCarryLocked(
	a: Arena,
	epoch: Long,
	startSeq: Long,
	publishDirect: Boolean,
	replayPublishAtNs: Long,
	tWinEnd: Double,
	tPubIdle: Double,
	rcRight: Int,
	snapMountEpoch: Int,
	mode6T: Boolean,
	hasLeftArm: Boolean,
	hasRightArm: Boolean,
): Boolean = synchronized(publishLock) {
	if (solveEpoch.get() != epoch || !enabled || pausedForCalibration || pausedForTracking) {
		recordAbort(startSeq, epoch)
		return@synchronized false
	}
	val dst = if (publishDirect) publishSlots[nextPublishSlotIdx] else pendingReplayResult
	populateIdleCarryResult(
		a, tWinEnd, tPubIdle, rcRight, snapMountEpoch, mode6T, hasLeftArm, hasRightArm, dst,
	)
	dst.armSolveEpoch = epoch
	if (publishDirect) {
		liveResult = dst
		nextPublishSlotIdx = 1 - nextPublishSlotIdx
	} else {
		pendingReplayEpoch = epoch
		pendingReplayPublishAtNs = replayPublishAtNs
		pendingReplayValid = true
	}
	true
}

internal fun BackgroundReferenceEstimator.commitFullSolvePriorsLocked(
	a: Arena,
	epoch: Long,
	startSeq: Long,
	standUpdated: Boolean,
	useWarmStart: Boolean,
	calPriorDirty: Boolean,
	mountPassRan: Boolean,
	mountClearedInExit: Boolean,
	strapClearedInExit: Boolean,
	totalExitStrapFrames: Int,
	tNextStartSess: Double,
	tWinEnd: Double,
): Boolean = synchronized(arenaLock) {
	if (solveEpoch.get() != epoch ||
		arena !== a ||
		isRingOverwritten(startSeq) ||
		!enabled ||
		pausedForCalibration ||
		pausedForTracking
	) {
		recordAbort(startSeq, epoch)
		return@synchronized false
	}
	if (standUpdated) {
		causalStandHmdY = a.snapCausalStandHmdY
		causalStandCount = a.snapCausalStandCount
	}
	lastSolveTSec = tWinEnd
	if (useWarmStart) {
		if (calPriorDirty) {
			System.arraycopy(a.snapCalPriorRc, 0, calPriorRc, 0, BackgroundReferenceEstimator.CAL_PRIOR_HIST_CAP)
			calPriorWriteIdx = a.snapCalPriorWriteIdx
			calPriorLastSlot = a.snapCalPriorLastSlot
			System.arraycopy(a.snapCalPriorEdgeYaw, 0, calPriorEdgeYaw, 0, BackgroundReferenceEstimator.CAL_PRIOR_HIST_CAP * BackgroundReferenceEstimator.NUM_EDGES_TOTAL)
			System.arraycopy(a.snapCalPriorEdgeLocked, 0, calPriorEdgeLocked, 0, BackgroundReferenceEstimator.CAL_PRIOR_HIST_CAP * BackgroundReferenceEstimator.NUM_EDGES_TOTAL)
		}
		if (yawCandValid) {
			System.arraycopy(yawCandMu, 0, yawPriorMu, 0, BackgroundReferenceEstimator.NUM_IMUS)
			System.arraycopy(yawCandL, 0, yawPriorL, 0, 81)
			yawPriorRc = yawCandRc
			yawPriorTSec = yawCandTSec
			yawPriorValid = true
		}
		if (mountPassRan) {
			if (mountClearedInExit) {
				mountPriorC.fill(0.0)
				mountPriorS.fill(0.0)
				mountPriorF.fill(0.0)
			}
			for (k in 0 until BackgroundReferenceEstimator.MOUNT_SLOTS) {
				if (a.vec9G[k] > 1e-6) {
					mountPriorC[k] += a.vec9E[k]
					mountPriorS[k] += a.vec9F[k]
					mountPriorF[k] += a.vec9G[k]
				}
			}
		}
		val pendingReanchor = pendingStrapPriorReanchorMask.getAndSet(0)
		if (strapClearedInExit) {
			a.gPrior.fill(0.0)
			a.rhsPrior.fill(0.0)
			strapPriorHasData = false
		} else {
			val exitDurS = if (lastExitedTSec > -1e8 && tNextStartSess > lastExitedTSec + 1e-6) {
				tNextStartSess - lastExitedTSec
			} else {
				0.0
			}
			if (strapPriorHasData && exitDurS > 0.0) {
				val decay = exp(-exitDurS / BackgroundReferenceEstimator.STRAP_PRIOR_TAU_S)
				decayStrapGramBodyLegs(a.gPrior, a.rhsPrior, decay)
			}
		}
		if (pendingReanchor != 0) {
			for (e in 0 until BackgroundReferenceEstimator.M4A_EDGE_COUNT) {
				if ((pendingReanchor and (1 shl e)) != 0) {
					a.gPrior.fill(0.0, e * 36, e * 36 + 36)
					a.rhsPrior.fill(0.0, e * 6, e * 6 + 6)
				}
			}
		}
		if (totalExitStrapFrames > 0) {
			var addedAny = false
			for (e in 0 until BackgroundReferenceEstimator.NUM_EDGES_TOTAL) {
				if ((pendingReanchor and (1 shl e)) != 0) continue
				if (!winEdgeExitGateOk[e]) continue
				val gOff = e * 36
				val rOff = e * 6
				for (i in 0 until 36) a.gPrior[gOff + i] += a.gExitNext[gOff + i]
				for (i in 0 until 6) a.rhsPrior[rOff + i] += a.rhsExitNext[rOff + i]
				addedAny = true
			}
			if (addedAny) strapPriorHasData = true
		}
		if (strapClearedInExit || pendingReanchor != 0) {
			strapPriorHasData = hasNonZeroGram(a.gPrior)
		}
		if (mountClearedInExit) {
			a.logPExitArm.fill(0.0)
			a.armPriorValid.fill(false)
			a.armPriorRc.fill(-1)
			a.armPriorTSec.fill(0.0)
			a.logPExitArmCh1.fill(0.0)
			a.armPriorValidCh1.fill(false)
			a.armPriorRcCh1.fill(-1)
			a.armPriorTSecCh1.fill(0.0)
			a.armDeffPrev.fill(0.0)
			a.armDeffAccLoss.fill(0f)
			a.armDeffAccW.fill(0.0)
			a.armCh2MRad.fill(0.0)
			a.armCh2MValid.fill(0.0)
			a.armCh2MN.fill(0.0)
			a.armCh2MT.fill(-1e9)
		}
		for (side in 0 until 2) {
			if (a.armCandValid[side]) {
				System.arraycopy(a.gridLocW, BackgroundReferenceEstimator.LOCW_ARM_PRIOR_CAND + side * BackgroundReferenceEstimator.ARM_HMM_K, a.logPExitArm, side * BackgroundReferenceEstimator.ARM_HMM_K, BackgroundReferenceEstimator.ARM_HMM_K)
				a.armPriorValid[side] = true
				a.armPriorRc[side] = a.armCandRc[side]
				a.armPriorTSec[side] = a.armCandTSec[side]
			}
			if (a.armCandValidCh1[side]) {
				System.arraycopy(a.gridLocW, BackgroundReferenceEstimator.LOCW_ARM_CAND_LOGP_CH1 + side * BackgroundReferenceEstimator.ARM_HMM_K, a.logPExitArmCh1, side * BackgroundReferenceEstimator.ARM_HMM_K, BackgroundReferenceEstimator.ARM_HMM_K)
				a.armPriorValidCh1[side] = true
				a.armPriorRcCh1[side] = a.armCandRcCh1[side]
				a.armPriorTSecCh1[side] = a.armCandTSecCh1[side]
			} else if (a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_DEFF_META + side * BackgroundReferenceEstimator.ARM_DEFF_META_STRIDE + BackgroundReferenceEstimator.ADM_HOTPLUG] > 0.5) {
				val base = side * BackgroundReferenceEstimator.ARM_HMM_K
				a.logPExitArmCh1.fill(0.0, base, base + BackgroundReferenceEstimator.ARM_HMM_K)
				a.armPriorValidCh1[side] = false
				a.armPriorRcCh1[side] = -1
				a.armPriorTSecCh1[side] = 0.0
			}
			if (a.armCandDeff[side] > 0.0) {
				a.armDeffPrev[side] = a.armCandDeff[side]
			}
			val accAct = a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_ACC_CAND_ACT + side]
			if (accAct > 0.5) {
				val base = side * BackgroundReferenceEstimator.ARM_DEFF_GRID_MAX
				for (di in 0 until BackgroundReferenceEstimator.ARM_DEFF_GRID_MAX) {
					a.armDeffAccLoss[base + di] = a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_ACC_CAND_LOSS + base + di].toFloat()
				}
				a.armDeffAccW[side] = a.gridLocW[BackgroundReferenceEstimator.LOCW_ARM_ACC_CAND_W + side]
			} else if (accAct < -0.5) {
				val base = side * BackgroundReferenceEstimator.ARM_DEFF_GRID_MAX
				a.armDeffAccLoss.fill(0f, base, base + BackgroundReferenceEstimator.ARM_DEFF_GRID_MAX)
				a.armDeffAccW[side] = 0.0
			}
			if (a.armCh2CandMValid[side] > 0.5) {
				a.armCh2MRad[side] = a.armCh2CandMRad[side]
				a.armCh2MValid[side] = a.armCh2CandMValid[side]
				a.armCh2MN[side] = a.armCh2CandMN[side]
				a.armCh2MT[side] = a.armCh2CandMT[side]
			}
		}
		if (tNextStartSess > lastExitedTSec) {
			lastExitedTSec = tNextStartSess
		}
	}
	true
}

internal fun BackgroundReferenceEstimator.publishFullSolveResultLocked(
	a: Arena,
	epoch: Long,
	startSeq: Long,
	publishDirect: Boolean,
	replayPublishAtNs: Long,
	nSegs: Int,
	tWinEnd: Double,
	lagS: Double,
	snapMountEpoch: Int,
	mode6T: Boolean,
	hasLeftArm: Boolean,
	hasRightArm: Boolean,
	armMask: Int,
	mBgOut: DoubleArray,
	mFishOut: DoubleArray,
): Double = synchronized(publishLock) {
	if (solveEpoch.get() != epoch || !enabled || pausedForCalibration || pausedForTracking) {
		recordAbort(startSeq, epoch)
		return@synchronized Double.NaN
	}
	val dst = if (publishDirect) publishSlots[nextPublishSlotIdx] else pendingReplayResult
	populatePublishedResult(
		a, nSegs, tWinEnd, lagS, snapMountEpoch, mode6T, hasLeftArm, hasRightArm, armMask, mBgOut, mFishOut, dst,
	)
	dst.armSolveEpoch = epoch
	val mask = dst.armCtrlActiveMask
	if ((mask == 1 || mask == 2) && (a.armHoldCandidates and mask) != 0 && acquiredArmEpoch != epoch) {
		dst.armGuardHeldMask = mask
		dst.armGuardHeldYawDeg = heldArmYaw(a.snapHeldArmPair, if (mask == 1) 0 else 1)
	}
	val tPub = dst.tPubSec
	if (publishDirect) {
		markArmAcquired(dst)
		liveResult = dst
		nextPublishSlotIdx = 1 - nextPublishSlotIdx
	} else {
		pendingReplayEpoch = epoch
		pendingReplayPublishAtNs = replayPublishAtNs
		pendingReplayValid = true
	}
	tPub
}

internal fun BackgroundReferenceEstimator.executeWindowSolve(
	endSeq: Long,
	tNowSec: Double,
	epoch: Long,
	paced: Boolean,
	lagS: Double,
	publishDirect: Boolean,
	replayPublishAtNs: Long = 0L,
	armStateFlags: Int = appliedArmStateFlags,
	heldArmPair: Long = appliedArmPair,
	workerStartNs: Long = 0L,
): Boolean {
	val a = snapshotPriorsForSolveLocked(epoch, heldArmPair, armStateFlags, workerStartNs) ?: return false
	val useWarmStart = a.snapUseWarmStart
	val effectiveCalDebias = useCalDebias && !calibratedMountingMode
	val snapMountEpoch = a.snapMountEpoch
	val snapLastExitedTSec = a.snapLastExitedTSec
	val wallStartNs = System.nanoTime()
	if (paced) getPacer().beginPass(epoch)
	try {
		val floorSeq = validFloorSeq.get()
		if (endSeq <= floorSeq) return false
		val minSeq = max(floorSeq, endSeq - BackgroundReferenceEstimator.MAX_WIN)
		val tWinEnd = a.ringTSec[ringIdx(endSeq - 1L)]
		val tWinTarget = tWinEnd - BackgroundReferenceEstimator.WINDOW_S
		var startSeq = minSeq
		if (a.ringTSec[ringIdx(minSeq)] < tWinTarget) {
			var lo = minSeq
			var hi = endSeq - 1L
			while (lo < hi) {
				val mid = lo + ((hi - lo) ushr 1)
				if (a.ringTSec[ringIdx(mid)] < tWinTarget) {
					lo = mid + 1L
				} else {
					hi = mid
				}
			}
			startSeq = lo
		}
		val nWin = (endSeq - startSeq).toInt()
		if (nWin < 25) return false
		curSolveEpoch = epoch
		curSolveStartSeq = startSeq
		curSolvePaced = paced
		if (checkAbort(paced, epoch, startSeq)) {
			recordAbort(startSeq, epoch)
			return false
		}

		val tWinStart = a.ringTSec[ringIdx(startSeq)]
		val strideS = a.snapSolveStrideS
		val tNextStartSess = max(0.0, tWinEnd + strideS - BackgroundReferenceEstimator.WINDOW_S)
		val lastRfl = a.ringFlags[ringIdx(endSeq - 1L)]
		val mode6T = (lastRfl and BackgroundReferenceEstimator.RFLAG_MODE_6T) != 0
		val hasLeftArm = (lastRfl and BackgroundReferenceEstimator.RFLAG_HAS_L_ARM) != 0
		val hasRightArm = (lastRfl and BackgroundReferenceEstimator.RFLAG_HAS_R_ARM) != 0

		// 1. Causal discontinuity padding (+-18 frames) & conservative upright candidate scan
		a.segFlags.fill(0, 0, nWin)
		val padLoSeq = max(floorSeq, startSeq - BackgroundReferenceEstimator.DISCONT_PAD_FRAMES)
		for (seq in padLoSeq until endSeq) {
			if ((seq and 63L) == 0L && checkAbort(paced, epoch, startSeq)) {
				recordAbort(startSeq, epoch)
				return false
			}
			if ((a.ringFlags[ringIdx(seq)] and BackgroundReferenceEstimator.RFLAG_DISCONT) != 0) {
				val rel = (seq - startSeq).toInt()
				val lo = max(0, rel - BackgroundReferenceEstimator.DISCONT_PAD_FRAMES)
				val hi = min(nWin - 1, rel + BackgroundReferenceEstimator.DISCONT_PAD_FRAMES)
				for (i in lo..hi) {
					a.segFlags[i] = (a.segFlags[i].toInt() or BackgroundReferenceEstimator.SFLAG_BAD_GLOBAL).toByte()
				}
			}
		}
		var standSum = 0.0
		var standN = 0
		var upCandCount = 0
		for (i in 0 until nWin) {
			if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) {
				recordAbort(startSeq, epoch)
				return false
			}
			val rIdx = ringIdx(startSeq + i)
			val rfl = a.ringFlags[rIdx]
			var fl = a.segFlags[i].toInt()
			if ((rfl and BackgroundReferenceEstimator.RFLAG_BAD_BASE) != 0) fl = fl or BackgroundReferenceEstimator.SFLAG_BAD_GLOBAL
			val reqMask = if (mode6T) 0x7D else 0x7F
			val allFresh = (rfl and reqMask) == reqMask
			if ((fl and BackgroundReferenceEstimator.SFLAG_BAD_GLOBAL) == 0 && allFresh) fl = fl or BackgroundReferenceEstimator.SFLAG_ALL_VALID
			val tFrame = a.ringTSec[rIdx]
			if (tFrame >= snapLastExitedTSec && tFrame < tNextStartSess) fl = fl or BackgroundReferenceEstimator.SFLAG_EXIT_SLICE
			a.segFlags[i] = fl.toByte()
			if ((rfl and BackgroundReferenceEstimator.RFLAG_BAD_BASE) == 0 && (rfl and BackgroundReferenceEstimator.RFLAG_NAT_OK) != 0) {
				val py = a.ringHmdPos[rIdx * 3 + 1].toDouble()
				if (py > 0.85) {
					val hpY = unpackQuat3UpY(a.ringImuQ3, rIdx * 27 + 0)
					val chY = unpackQuat3UpY(a.ringImuQ3, rIdx * 27 + 2 * 3)
					val tlY = unpackQuat3UpY(a.ringImuQ3, rIdx * 27 + 3 * 3)
					val trY = unpackQuat3UpY(a.ringImuQ3, rIdx * 27 + 4 * 3)
					if (hpY > 0.72 && chY > 0.72 && tlY > 0.70 && trY > 0.70) {
						standSum += py
						standN++
					}
				}
			}
		}
		var standUpdated = false
		if (standN >= 25) {
			val estY = max(0.85, standSum / standN)
			if (a.snapCausalStandCount == 0) {
				a.snapCausalStandHmdY = estY
			} else {
				val prevSt = a.snapLastSolveTSec
				val dtStRaw = if (prevSt > -1e8 && tWinEnd > prevSt + 1e-6) tWinEnd - prevSt else strideS
				val dtSt = min(120.0, max(1.0, dtStRaw))
				val alphaSt = 1.0 - exp(-dtSt / BackgroundReferenceEstimator.STAND_Y_TAU_S)
				a.snapCausalStandHmdY = (1.0 - alphaSt) * a.snapCausalStandHmdY + alphaSt * estY
			}
			a.snapCausalStandCount++
			standUpdated = true
		}
		val standY = max(0.85, a.snapCausalStandHmdY)
		for (i in 0 until nWin) {
			if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) {
				recordAbort(startSeq, epoch)
				return false
			}
			if ((a.segFlags[i].toInt() and BackgroundReferenceEstimator.SFLAG_BAD_GLOBAL) != 0) continue
			val rIdx = ringIdx(startSeq + i)
			val hpY = unpackQuat3UpY(a.ringImuQ3, rIdx * 27 + 0)
			val chY = unpackQuat3UpY(a.ringImuQ3, rIdx * 27 + 2 * 3)
			val phY = a.ringHmdPos[rIdx * 3 + 1].toDouble()
			if (hpY > 0.50 && chY > 0.50 && phY > 0.65 * standY) upCandCount++
		}

		// 2. Segment splitting on rc transitions (capped at MAX_SEGS = 8)
		val nSegs = splitWindowSegments(a, startSeq, nWin)
		if (nSegs <= 0) {
			recordAbort(startSeq, epoch)
			return false
		}
		val rcRight = a.segRc[nSegs - 1]
		var mountClearedInWin = false
		var mountClearedInExit = false
		for (s in 0 until nSegs) {
			val isMountRst = a.segAtRcStart[s] &&
				(
					a.segRstType[s] == ResetType.MOUNTING.code ||
						a.segRstType[s] == ResetType.MOUNTING_ONLY.code ||
						a.segRstType[s] == ResetType.FULL.code
					)
			if (isMountRst) {
				mountClearedInWin = true
				if (a.segTSess0[s] < tNextStartSess) mountClearedInExit = true
			}
		}

		// 3. Fast idle / non-upright skip (< 0.1 ms, analytical Q_dead Markov carry)
		if (upCandCount < 25) {
			if (mountClearedInWin) {
				a.snapMountPriorC.fill(0.0)
				a.snapMountPriorS.fill(0.0)
				a.snapMountPriorF.fill(0.0)
			}
			val tPubIdle = max(tWinStart, tWinEnd - max(0.0, lagS))
			val hasIdleCarry = (nSegs == 1 && useWarmStart && a.snapYawPriorValid && a.snapYawPriorRc == rcRight)
			var idleYawAdv = false
			if (hasIdleCarry) {
				val dtPub = max(0.0, tPubIdle - a.snapYawPriorTSec)
				for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) a.vec9B[k] = BackgroundReferenceEstimator.Q_DEAD_VAR * dtPub
				BackgroundReferenceEstimator.woodburyInfoPredict9x9(a.snapYawPriorL, a.vec9B, a.mat9F, a.mat9C, a.mat9D, a.mat9E)
				marginalVar9x9(a.mat9F, 0, a.vec9C, a.mat9B, a.mat9C, a.vec9D)
				if (tNextStartSess > a.snapYawPriorTSec) {
					val dtAdv = tNextStartSess - a.snapYawPriorTSec
					for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) a.vec9B[k] = BackgroundReferenceEstimator.Q_DEAD_VAR * dtAdv
					BackgroundReferenceEstimator.woodburyInfoPredict9x9(a.snapYawPriorL, a.vec9B, a.mat9H, a.mat9C, a.mat9D, a.mat9E)
					idleYawAdv = true
				}
			}
			onBeforePriorCommitForTest?.invoke()
			if (!commitIdlePriorsLocked(a, epoch, startSeq, standUpdated, mountClearedInWin, idleYawAdv, tNextStartSess)) {
				return false
			}
			val publishedIdle = if (hasIdleCarry) {
				if (!publishIdleCarryLocked(
						a, epoch, startSeq, publishDirect, replayPublishAtNs,
						tWinEnd, tPubIdle, rcRight, snapMountEpoch, mode6T, hasLeftArm, hasRightArm,
					)
				) {
					return false
				}
				true
			} else {
				false
			}
			solvesSkippedIdle++
			finishTelemetry(wallStartNs, paced, tWinEnd, tPubIdle, 0, 0, 0, 0, 0, 0)
			return publishedIdle
		}

		// 4. Posture classification (7-slot zp4 up-vector quantized to segUpY7 + propped_lie)
		if (!classifyWindowPosture(a, startSeq, nWin, nSegs, standY, epoch, paced)) {
			recordAbort(startSeq, epoch)
			return false
		}

		// 5. Assign contiguous 0.5 s grid slices across all segments inside MAX_GRID = 610
		var gridCursor = 0
		for (s in 0 until nSegs) {
			val nSeg = a.segEndIdx[s] - a.segStartIdx[s]
			val durS = max(0.0, a.segTSess1[s] - a.segTSess0[s])
			val rawM = if (nSeg < 10) 0 else max(1, ((max(BackgroundReferenceEstimator.GRID_STEP_S, durS) - 0.5 * BackgroundReferenceEstimator.GRID_STEP_S) / BackgroundReferenceEstimator.GRID_STEP_S).toInt() + 1)
			val mLen = min(rawM, BackgroundReferenceEstimator.MAX_GRID - gridCursor)
			a.segGridOff[s] = gridCursor
			a.segGridLen[s] = mLen
			a.segValid[s] = (nSeg >= 10 && mLen > 0)
			for (lm in 0 until mLen) {
				val gm = gridCursor + lm
				val tc = if (mLen == 1 && durS < BackgroundReferenceEstimator.GRID_STEP_S) 0.5 * durS else (0.5 + lm) * BackgroundReferenceEstimator.GRID_STEP_S
				a.gridTG[gm] = tc
			}
			gridCursor += mLen
		}

		// 6. Initialize intra-window exiting accumulators & solve-local candidates
		//    (a.gRun / a.rhsRun were already snapshotted atomically from a.gPrior / a.rhsPrior under arenaLock)
		if (useWarmStart && snapLastExitedTSec > -1e8 && tWinStart > snapLastExitedTSec + 1e-6) {
			val priorGapS = tWinStart - snapLastExitedTSec
			decayStrapGramBodyLegs(a.gRun, a.rhsRun, exp(-priorGapS / BackgroundReferenceEstimator.STRAP_PRIOR_TAU_S))
		}
		a.gDataSeg.fill(0.0)
		a.rhsDataSeg.fill(0.0)
		a.gExitNext.fill(0.0)
		a.rhsExitNext.fill(0.0)
		resetWindowStrapQualityStats()
		var winEpochStartTSec = tWinStart
		yawCandValid = false
		yawCandRc = -1
		yawCandSeg = -1
		yawCandTSec = -1e9
		var calPriorDirty = false
		var strapClearedInExit = false
		var totalExitStrapFrames = 0
		var totalSlips = 0
		var totalBumps = 0
		var segsSolved = 0
		a.segSlipFound.fill(false)

		// 7. Per-segment Pass 0 + Pass 1 strap + spatial FG + single-seg FB + slip/bump detection
		var epSegStart = nSegs - 1
		while (epSegStart > 0) {
			val isMr = a.segAtRcStart[epSegStart] &&
				(
					a.segRstType[epSegStart] == ResetType.MOUNTING.code ||
						a.segRstType[epSegStart] == ResetType.MOUNTING_ONLY.code ||
						a.segRstType[epSegStart] == ResetType.FULL.code
					)
			if (isMr) break
			epSegStart--
		}
		for (s in 0 until nSegs) {
			val isMountRst = a.segAtRcStart[s] &&
				(
					a.segRstType[s] == ResetType.MOUNTING.code ||
						a.segRstType[s] == ResetType.MOUNTING_ONLY.code ||
						a.segRstType[s] == ResetType.FULL.code
					)
			if (isMountRst) {
				a.gRun.fill(0.0)
				a.rhsRun.fill(0.0)
				a.gDataSeg.fill(0.0)
				a.rhsDataSeg.fill(0.0)
				resetWindowStrapQualityStats()
				a.segSlipFound.fill(false)
				winEpochStartTSec = a.segTSess0[s]
				if (a.segTSess0[s] < tNextStartSess) {
					strapClearedInExit = true
					a.gExitNext.fill(0.0)
					a.rhsExitNext.fill(0.0)
				}
			} else if (s > 0 &&
				(a.ringFlags[ringIdx(startSeq + a.segStartIdx[s])] and BackgroundReferenceEstimator.RFLAG_PAUSE) != 0 &&
				(a.segTSess0[s] - a.segTSess1[s - 1]) > 30.0
			) {
				applyLongPauseStrapDecay(a, s, tNextStartSess)
				winEpochStartTSec = a.segTSess0[s]
			}
			if (!a.segValid[s]) continue
			val mOff = a.segGridOff[s]
			val mLen = a.segGridLen[s]
			val isResetAnchor = a.segAtRcStart[s] &&
				(
					a.segRstType[s] == ResetType.MOUNTING.code ||
						a.segRstType[s] == ResetType.FULL.code ||
						a.segRstType[s] == ResetType.YAW.code
					)
			val useYawPrior = useWarmStart && s == 0 && a.snapYawPriorValid && a.snapYawPriorRc == a.segRc[s] && !isResetAnchor
			val useStrapPrior = useWarmStart && hasNonZeroGram(a.gRun)

			// Restore persistent per-rc cal_edge_yaw warm-start prior from 8-slot snapshot table
			// Apply post-reset stance debias ONLY on segments anchored by an actual FULL/MOUNTING/YAW reset
			// (never on mid-session START rc=0 where initial offset may be pre-existing drift).
			var hasCalPriorForSeg = false
			val calSlot = if (effectiveCalDebias && useWarmStart && !isResetAnchor) {
				findCalPriorSlot(a.snapCalPriorRc, a.segRc[s])
			} else {
				-1
			}
			if (calSlot >= 0) {
				val cOff = calSlot * BackgroundReferenceEstimator.NUM_EDGES_TOTAL
				for (e in 0 until BackgroundReferenceEstimator.NUM_EDGES_TOTAL) {
					if (e == 6 || e == 7) continue
					if (isEdgeActiveForTopology(e, mode6T, hasLeftArm, hasRightArm) && a.snapCalPriorEdgeLocked[cOff + e]) {
						hasCalPriorForSeg = true
						break
					}
				}
			}
			if (hasCalPriorForSeg) {
				val cOff = calSlot * BackgroundReferenceEstimator.NUM_EDGES_TOTAL
				for (e in 0 until BackgroundReferenceEstimator.NUM_EDGES_TOTAL) {
					if (isEdgeActiveForTopology(e, mode6T, hasLeftArm, hasRightArm)) {
						a.calEdgeYaw[e] = a.snapCalPriorEdgeYaw[cOff + e]
						a.calEdgeLocked[e] = a.snapCalPriorEdgeLocked[cOff + e]
					} else {
						a.calEdgeYaw[e] = 0.0
						a.calEdgeLocked[e] = false
					}
				}
			} else {
				a.calEdgeYaw.fill(0.0)
				a.calEdgeLocked.fill(false)
			}
			val applyCalForSeg = effectiveCalDebias && (isResetAnchor || hasCalPriorForSeg)
			val recomputeCal = applyCalForSeg && !hasCalPriorForSeg
			val inCurEp = s >= epSegStart
			val ycSlot = if (snapHasOmYawComp && recomputeCal) findCalPriorSlot(snapOmYcRc, a.segRc[s]) else -1

			// Pass 0: unaligned strap -> spatial FG -> FB pre-alignment
			if (runEdgeGroupsForPass(
					a, s, 0, useStrapPrior, false, false, false,
					mode6T, hasLeftArm, hasRightArm, epoch, paced, startSeq,
					inCurEp = inCurEp, ycSlot = -1,
				) < 0
			) {
				recordAbort(startSeq, epoch)
				return false
			}
			for (lm in 0 until mLen) {
				if (checkAbortNow(paced, epoch, startSeq)) {
					recordAbort(startSeq, epoch)
					return false
				}
				solveSpatialFactorGraph(a, mOff + lm, calArmL = false, calArmR = false, mode6T = mode6T, hasLeftArm = hasLeftArm, hasRightArm = hasRightArm)
			}
			buildBaseQStepsForSeg(a, mOff, mLen)
			runFbPassesSingleSeg(a, s, isResetAnchor, useYawPrior, saveDiag = false, captureExitPrior = false, tNextStartSess = tNextStartSess, mode6T = mode6T)
			if (checkAbortNow(paced, epoch, startSeq)) {
				recordAbort(startSeq, epoch)
				return false
			}

			// Pass 1: aligned strap + exiting Gram + spatial FG + Pass 1/2 FB with slip/bump Q_adapt
			val accumExit = useWarmStart && tNextStartSess > tWinStart + 1e-6
			val exF = runEdgeGroupsForPass(
				a, s, 1, useStrapPrior, accumExit, applyCalForSeg, recomputeCal,
				mode6T, hasLeftArm, hasRightArm, epoch, paced, startSeq,
				inCurEp = inCurEp, ycSlot = ycSlot,
			)
			if (exF < 0) {
				recordAbort(startSeq, epoch)
				return false
			}
			totalExitStrapFrames += exF
			if (applyCalForSeg && useWarmStart && recomputeCal) {
				var anyLocked = false
				for (e in 0 until BackgroundReferenceEstimator.NUM_EDGES_TOTAL) {
					if (e == 6 || e == 7) continue
					if (isEdgeActiveForTopology(e, mode6T, hasLeftArm, hasRightArm) && a.calEdgeLocked[e]) {
						anyLocked = true
						break
					}
				}
				if (anyLocked) {
					putCalPriorInSnap(a, a.segRc[s], a.calEdgeYaw, a.calEdgeLocked)
					calPriorDirty = true
				}
			}
			val calArmL = hasLeftArm && applyCalForSeg && a.calEdgeLocked[6]
			val calArmR = hasRightArm && applyCalForSeg && a.calEdgeLocked[7]
			for (lm in 0 until mLen) {
				if (checkAbortNow(paced, epoch, startSeq)) {
					recordAbort(startSeq, epoch)
					return false
				}
				solveSpatialFactorGraph(a, mOff + lm, calArmL = calArmL, calArmR = calArmR, mode6T = mode6T, hasLeftArm = hasLeftArm, hasRightArm = hasRightArm)
			}
			buildBaseQStepsForSeg(a, mOff, mLen)
			runFbPassesSingleSeg(a, s, isResetAnchor, useYawPrior, saveDiag = true, captureExitPrior = false, tNextStartSess = tNextStartSess, mode6T = mode6T)
			if (checkAbortNow(paced, epoch, startSeq)) {
				recordAbort(startSeq, epoch)
				return false
			}
			val sbPack = detectSlipsAndBumpsAndInflateQ(a, mOff, mLen, calArmL, calArmR, mode6T)
			val nSlipsSeg = sbPack ushr 16
			val nBumpsSeg = sbPack and 0xFFFF
			totalSlips += nSlipsSeg
			totalBumps += nBumpsSeg
			if (nSlipsSeg > 0 || nBumpsSeg > 0) {
				runFbPassesSingleSeg(a, s, isResetAnchor, useYawPrior, saveDiag = false, captureExitPrior = useWarmStart, tNextStartSess = tNextStartSess, mode6T = mode6T)
			} else {
				runBackwardFuseOnlyForSeg(a, s, captureExitPrior = useWarmStart, tNextStartSess = tNextStartSess)
			}
			if (checkAbortNow(paced, epoch, startSeq)) {
				recordAbort(startSeq, epoch)
				return false
			}
			recomputeObsStateForSeg(a, mOff, mLen)
			segsSolved++
		}
		if (segsSolved == 0) return false

		// 8. Reference v3 Fix A: Multi-segment pure-yaw reset chain smoothing (when cal_debias is disabled or calibrated)
		var yawChainsSmoothed = 0
		if (!effectiveCalDebias) {
			var lastValidSeg = nSegs - 1
			while (lastValidSeg > 0 && !a.segValid[lastValidSeg]) lastValidSeg--
			var sHead = 0
			while (sHead < nSegs) {
				val cid = a.chainId[sHead]
				var sTail = sHead + 1
				while (sTail < nSegs && a.chainId[sTail] == cid) sTail++
				if (sTail - sHead >= 2) {
					smoothPureYawChainFixA(a, sHead, sTail, lastValidSeg, tNextStartSess, useWarmStart)
					if (checkAbortNow(paced, epoch, startSeq)) {
						recordAbort(startSeq, epoch)
						return false
					}
					yawChainsSmoothed++
				}
				sHead = sTail
			}
		}

		// 9. Mounting Pass on latest mounting epoch (Cue A + Cue C + Cue B + Fisher prior; NO knee-hinge!)
		//    Runs BEFORE Step 10 so VR controller arm shoulder geometry p_sh uses post-mount CHEST.
		val mBgOut = a.vec9I
		val mFishOut = a.vec9J
		val mountPassRes = runMountingPassForLatestEpoch(
			a, epSegStart, nSegs, startSeq, tNextStartSess,
			mountClearedInWin, useWarmStart, mode6T, standY, epoch, paced, mBgOut, mFishOut,
		)
		if (mountPassRes < 0) {
			recordAbort(startSeq, epoch)
			return false
		}
		val mountPassRan = (mountPassRes > 0)

		// 10. Reference v3.1 Fix B: Guarded 1D circular-HMM VR controller arm closure (diagonal slots 7..8 only)
		val armMask = runArmControllerHmmV31(
			a, epSegStart, nSegs, startSeq, tWinEnd, lagS, tNextStartSess,
			useWarmStart, hasLeftArm, hasRightArm, mBgOut, mFishOut, epoch, paced,
		)
		if (armMask < 0) {
			recordAbort(startSeq, epoch)
			return false
		}

		// 11. Precompute final edge minEig + Wave 4B M3/M4a window strap quality outside locks
		for (e in 0 until BackgroundReferenceEstimator.NUM_EDGES_TOTAL) {
			if (checkAbortNow(paced, epoch, startSeq)) {
				recordAbort(startSeq, epoch)
				return false
			}
			a.segMinEig[e] = if (isEdgeActiveForTopology(e, mode6T, hasLeftArm, hasRightArm)) {
				BackgroundReferenceEstimator.cyclicJacobi6x6Eigenvalues(a.gRun, e * 36, a.vec6C, a.mat6B)
			} else {
				0.0
			}
		}
		if (!finalizeWindowStrapMetricsAndM4a(
				a,
				max(0.0, tWinEnd - winEpochStartTSec),
				mode6T,
				hasLeftArm,
				hasRightArm,
				epoch,
				paced,
				startSeq,
			)
		) {
			recordAbort(startSeq, epoch)
			return false
		}

		// 12. Final overwrite/epoch guard BEFORE atomic commit + publish
		if (checkAbortNow(paced, epoch, startSeq)) {
			recordAbort(startSeq, epoch)
			return false
		}
		onBeforePriorCommitForTest?.invoke()

		// 13a. Atomic persistent prior commit under arenaLock (re-checking epoch, arena, ring & control state)
		if (!commitFullSolvePriorsLocked(
				a, epoch, startSeq, standUpdated, useWarmStart, calPriorDirty,
				mountPassRan, mountClearedInExit, strapClearedInExit, totalExitStrapFrames, tNextStartSess, tWinEnd,
			)
		) {
			return false
		}

		// 13b. Atomic publication under publishLock (no lock nesting with arenaLock; zero race with releaseBuffers!)
		val publishedTPubSec = publishFullSolveResultLocked(
			a, epoch, startSeq, publishDirect, replayPublishAtNs, nSegs,
			tWinEnd, lagS, snapMountEpoch, mode6T, hasLeftArm, hasRightArm, armMask, mBgOut, mFishOut,
		)
		if (!publishedTPubSec.isFinite()) return false
		solvesCompleted++
		finishTelemetry(
			wallStartNs,
			paced,
			tWinEnd,
			publishedTPubSec,
			segsSolved,
			yawChainsSmoothed,
			armMask,
			totalSlips,
			totalBumps,
			totalExitStrapFrames,
		)
		return true
	} finally {
		if (paced) getPacer().endPass()
	}
}

internal fun BackgroundReferenceEstimator.applyLongPauseStrapDecay(a: Arena, s: Int, tNextStartSess: Double) {
	a.gDataSeg.fill(0.0)
	a.rhsDataSeg.fill(0.0)
	val pDecay = exp(-(a.segTSess0[s] - a.segTSess1[s - 1]) / BackgroundReferenceEstimator.STRAP_PRIOR_TAU_S)
	decayStrapGramBodyLegs(a.gRun, a.rhsRun, pDecay)
	if (a.segTSess0[s] < tNextStartSess) {
		decayStrapGramBodyLegs(a.gExitNext, a.rhsExitNext, pDecay)
		resetWindowStrapQualityStats()
	} else {
		resetNonExitWindowStrapQualityStats()
	}
}

internal fun BackgroundReferenceEstimator.splitWindowSegments(a: Arena, startSeq: Long, nWin: Int): Int {
	var nSegs = 0
	var s0 = 0
	while (s0 < nWin && nSegs < BackgroundReferenceEstimator.MAX_SEGS) {
		if (checkAbortActiveNow()) return 0
		val rcVal = a.ringRc[ringIdx(startSeq + s0)]
		var s1 = s0 + 1
		if (nSegs == BackgroundReferenceEstimator.MAX_SEGS - 1) {
			s1 = nWin
		} else {
			while (s1 < nWin) {
				if ((s1 and 63) == 0 && checkAbortActive()) return 0
				val riCur = ringIdx(startSeq + s1)
				if (a.ringRc[riCur] != rcVal) break
				val riPrv = ringIdx(startSeq + s1 - 1)
				if ((a.ringFlags[riCur] and BackgroundReferenceEstimator.RFLAG_PAUSE) != 0 &&
					(a.ringTSec[riCur] - a.ringTSec[riPrv]) > 30.0
				) {
					break
				}
				s1++
			}
		}
		a.segStartIdx[nSegs] = s0
		a.segEndIdx[nSegs] = s1
		a.segRc[nSegs] = rcVal
		val t0 = a.ringTSec[ringIdx(startSeq + s0)]
		val t1 = a.ringTSec[ringIdx(startSeq + s1 - 1)]
		a.segTSess0[nSegs] = t0
		a.segTSess1[nSegs] = t1
		a.segDtMed[nSegs] = estimateSegDtMed(a, startSeq + s0, s1 - s0)

		// Match ResetEventRing for reset type, exact Delta_hw, and atRcStart
		var rType = ResetType.START.code
		var atStart = false
		val dhwOff = nSegs * BackgroundReferenceEstimator.NUM_IMUS
		for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
			a.chainDhw[dhwOff + k] = 0.0
			a.chainLDiff[dhwOff + k] = 0.0
		}
		// Volatile acquire on resetRingWriteIdx before reading resetRingCount and a.rst* arrays
		val wr = resetRingWriteIdx
		val maxWr = if (wr >= BackgroundReferenceEstimator.RESET_RING_CAP) BackgroundReferenceEstimator.RESET_RING_CAP else max(0, wr)
		val cnt = min(resetRingCount, maxWr)
		for (ri in 0 until cnt) {
			val slot = (wr - 1 - ri) and (BackgroundReferenceEstimator.RESET_RING_CAP - 1)
			if (a.rstRcNew[slot] == rcVal) {
				rType = a.rstType[slot]
				atStart = abs(t0 - a.rstTSec[slot]) <= 3.0
				val src = slot * BackgroundReferenceEstimator.NUM_IMUS
				for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
					a.chainDhw[dhwOff + k] = a.rstDeltaHw[src + k]
					a.chainLDiff[dhwOff + k] = a.rstLDiff[src + k]
				}
				break
			}
		}
		a.segRstType[nSegs] = rType
		a.segAtRcStart[nSegs] = atStart
		val isYawCont = (nSegs > 0) && (rType == ResetType.YAW.code) && atStart
		a.chainId[nSegs] = if (isYawCont) a.chainId[nSegs - 1] else nSegs
		nSegs++
		s0 = s1
	}
	return nSegs
}

internal fun BackgroundReferenceEstimator.classifyWindowPosture(
	a: Arena,
	startSeq: Long,
	nWin: Int,
	nSegs: Int,
	standYFallback: Double,
	epoch: Long,
	paced: Boolean,
): Boolean {
	val tau4 = 1.0 / (2.0 * PI * 4.0)
	for (s in 0 until nSegs) {
		val segOff = a.segStartIdx[s]
		val nSeg = a.segEndIdx[s] - segOff
		if (nSeg < 4) continue
		val segSeq0 = startSeq + segOff
		val dtMed = a.segDtMed[s]
		for (k in 0 until BackgroundReferenceEstimator.MOUNT_SLOTS) {
			val qOff = k * 3
			for (i in 0 until nSeg) {
				if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				a.filtFwd[i] = unpackQuat3UpY(a.ringImuQ3, ringIdx(segSeq0 + i) * 27 + qOff)
			}
			if (!zpFiltFilt1ChPaced(a, segSeq0, nSeg, dtMed, tau4, BackgroundReferenceEstimator.Z_BUTTER, BackgroundReferenceEstimator.GAP_RESET_S, epoch, paced, startSeq)) {
				return false
			}
			for (i in 0 until nSeg) {
				if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
				val qv = (a.filtFwd[i].coerceIn(-1.0, 1.0) * 32767.0).roundToInt().coerceIn(-32767, 32767)
				a.segUpY7[(segOff + i) * BackgroundReferenceEstimator.MOUNT_SLOTS + k] = qv.toShort()
			}
		}
		// Estimate segment standHmdY (80th pct on upright_leg frames, else 95th pct)
		var nUpLeg = 0
		val st = max(1, (nSeg + BackgroundReferenceEstimator.SORT_BUF_CAP - 1) / BackgroundReferenceEstimator.SORT_BUF_CAP)
		var si = 0
		while (si < nSeg) {
			if ((nUpLeg and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
			val uB = (segOff + si) * BackgroundReferenceEstimator.MOUNT_SLOTS
			val cy = a.segUpY7[uB + 2] * BackgroundReferenceEstimator.INV_I16
			val tl = a.segUpY7[uB + 3] * BackgroundReferenceEstimator.INV_I16
			val tr = a.segUpY7[uB + 4] * BackgroundReferenceEstimator.INV_I16
			val sl = a.segUpY7[uB + 5] * BackgroundReferenceEstimator.INV_I16
			val sr = a.segUpY7[uB + 6] * BackgroundReferenceEstimator.INV_I16
			if (cy > 0.72 && tl > 0.70 && tr > 0.70 && sl > 0.70 && sr > 0.70 && nUpLeg < BackgroundReferenceEstimator.SORT_BUF_CAP) {
				a.sortBuf[nUpLeg++] = a.ringHmdPos[ringIdx(segSeq0 + si) * 3 + 1].toDouble()
			}
			si += st
		}
		val segStandY = if (nUpLeg >= 10) {
			IkMath.sortInPlace(a.sortBuf, nUpLeg)
			max(0.80, IkMath.percentileSorted(a.sortBuf, nUpLeg, 80.0))
		} else {
			// Never fall back to a lying/sitting window's own 95th percentile height (which collapses
			// segStandY to ~0.80 m and falsely marks bed-lying frames as upright!); use causalStandHmdY.
			max(0.85, standYFallback)
		}
		val invSy = 1.0 / max(segStandY, 0.80)
		for (i in 0 until nSeg) {
			if ((i and 63) == 0 && checkAbort(paced, epoch, startSeq)) return false
			val uB = (segOff + i) * BackgroundReferenceEstimator.MOUNT_SLOTS
			val hpY = a.segUpY7[uB + 0] * BackgroundReferenceEstimator.INV_I16
			val waY = a.segUpY7[uB + 1] * BackgroundReferenceEstimator.INV_I16
			val chY = a.segUpY7[uB + 2] * BackgroundReferenceEstimator.INV_I16
			val tlY = a.segUpY7[uB + 3] * BackgroundReferenceEstimator.INV_I16
			val trY = a.segUpY7[uB + 4] * BackgroundReferenceEstimator.INV_I16
			val slY = a.segUpY7[uB + 5] * BackgroundReferenceEstimator.INV_I16
			val srY = a.segUpY7[uB + 6] * BackgroundReferenceEstimator.INV_I16
			val phY = a.ringHmdPos[ringIdx(segSeq0 + i) * 3 + 1].toDouble()
			val hRel = phY * invSy
			val dropM = segStandY - phY
			val shMax = max(slY, srY)
			val baseLie = (chY < 0.45 && hRel < 0.70)
			val proppedLie = baseLie || (dropM >= 0.85 && hpY < 0.45 && (tlY < 0.50 || trY < 0.50 || shMax < 0.55 || chY < 0.88))
			val isLie = proppedLie
			val isKneel = !isLie && slY < 0.35 && srY < 0.35 && (tlY > 0.50 || trY > 0.50)
			val isSit = !isLie && !isKneel && tlY < 0.40 && trY < 0.40 && hRel < 0.88
			val isUp = !isLie && !isKneel && !isSit && chY > 0.60 && waY > 0.60 && hRel > 0.75
			var fl = a.segFlags[segOff + i].toInt()
			if (isLie) fl = fl or BackgroundReferenceEstimator.SFLAG_LIE
			if (isKneel) fl = fl or BackgroundReferenceEstimator.SFLAG_KNEEL
			if (isSit) fl = fl or BackgroundReferenceEstimator.SFLAG_SIT
			if (isUp && (fl and BackgroundReferenceEstimator.SFLAG_ALL_VALID) != 0) fl = fl or BackgroundReferenceEstimator.SFLAG_UPRIGHT_ACT
			a.segFlags[segOff + i] = fl.toByte()
		}
	}
	return true
}

internal fun BackgroundReferenceEstimator.buildBaseQStepsForSeg(a: Arena, mOff: Int, mLen: Int) {
	for (lm in 0 until max(0, mLen - 1)) {
		val gm = mOff + lm
		val dtM = max(0.0, a.gridTG[gm + 1] - a.gridTG[gm])
		val act = a.gridByte[gm * BackgroundReferenceEstimator.GRID_BYTE_STRIDE + BackgroundReferenceEstimator.GB_WIN_ACT].toInt() != 0 ||
			a.gridByte[(gm + 1) * BackgroundReferenceEstimator.GRID_BYTE_STRIDE + BackgroundReferenceEstimator.GB_WIN_ACT].toInt() != 0
		val qv = (if (act) BackgroundReferenceEstimator.Q_ACT_VAR else BackgroundReferenceEstimator.Q_DEAD_VAR) * dtM
		val vOff = gm * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_QDIAG
		for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) a.gridVec64[vOff + k] = qv
	}
}

internal fun BackgroundReferenceEstimator.captureForwardExitYawPriorCandidate(a: Arena, segIdx: Int, tNextStartSess: Double) {
	if (!a.segValid[segIdx]) return
	val mOff = a.segGridOff[segIdx]
	val mLen = a.segGridLen[segIdx]
	val tSeg0 = a.segTSess0[segIdx]
	for (lm in 0 until mLen) {
		val gm = mOff + lm
		val tSessG = tSeg0 + a.gridTG[gm]
		if (tSessG < tNextStartSess && (!yawCandValid || tSessG >= yawCandTSec)) {
			System.arraycopy(a.gridVec64, gm * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_MUF, yawCandMu, 0, BackgroundReferenceEstimator.NUM_IMUS)
			unpackSym9(a.gridLf, gm * BackgroundReferenceEstimator.GRID_LF_STRIDE, yawCandL)
			yawCandRc = a.segRc[segIdx]
			yawCandSeg = segIdx
			yawCandTSec = tSessG
			yawCandValid = true
		}
	}
}

internal fun BackgroundReferenceEstimator.runBackwardFuseOnlyForSeg(
	a: Arena,
	segIdx: Int,
	captureExitPrior: Boolean,
	tNextStartSess: Double,
) {
	val mOff = a.segGridOff[segIdx]
	val mLen = a.segGridLen[segIdx]
	if (captureExitPrior) {
		captureForwardExitYawPriorCandidate(a, segIdx, tNextStartSess)
	}
	val curMu = a.vec9A
	val curL = a.mat9A
	curMu.fill(0.0)
	curL.fill(0.0)
	for (lm in (mLen - 1) downTo 0) {
		if (checkAbortActiveNow()) return
		val gm = mOff + lm
		if (lm < mLen - 1) {
			val qOff = gm * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_QDIAG
			for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
				a.vec9B[k] = a.gridVec64[qOff + k]
			}
			BackgroundReferenceEstimator.woodburyInfoPredict9x9(curL, a.vec9B, a.mat9B, a.mat9C, a.mat9D, a.mat9E)
			System.arraycopy(a.mat9B, 0, curL, 0, 81)
		}
		unpackSym9(a.gridLf, gm * BackgroundReferenceEstimator.GRID_LF_STRIDE, a.mat9G)
		fusePairToGrid(a, gm, a.gridVec64, gm * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_MUF, a.mat9G, curMu, curL, writeSig = true)
		if (a.gridByte[gm * BackgroundReferenceEstimator.GRID_BYTE_STRIDE + BackgroundReferenceEstimator.GB_WIN_ACT].toInt() != 0) {
			reconstructLocPrecision9x9(a, gm, a.mat9F)
			assimilateInfoLinear9x9(curMu, curL, a.gridVec64, gm * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_THLOC, a.mat9F, a)
		}
	}
}

internal fun BackgroundReferenceEstimator.runFbPassesSingleSeg(
	a: Arena,
	segIdx: Int,
	isResetAnchor: Boolean,
	useYawPrior: Boolean,
	saveDiag: Boolean,
	captureExitPrior: Boolean,
	tNextStartSess: Double,
	mode6T: Boolean,
) {
	val mOff = a.segGridOff[segIdx]
	val mLen = a.segGridLen[segIdx]
	val curMu = a.vec9A
	val curL = a.mat9A
	if (useYawPrior) {
		System.arraycopy(a.snapYawPriorMu, 0, curMu, 0, BackgroundReferenceEstimator.NUM_IMUS)
		System.arraycopy(a.snapYawPriorL, 0, curL, 0, 81)
		val dtGap = max(0.25, a.segTSess0[segIdx] + 0.25 - a.snapYawPriorTSec)
		for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) a.vec9B[k] = BackgroundReferenceEstimator.Q_DEAD_VAR * dtGap
		BackgroundReferenceEstimator.woodburyInfoPredict9x9(curL, a.vec9B, a.mat9B, a.mat9C, a.mat9D, a.mat9E)
		System.arraycopy(a.mat9B, 0, curL, 0, 81)
	} else {
		curMu.fill(0.0)
		fillResetPriorDiag(curL, isResetAnchor)
	}

	// Forward pass: stores (muF, L_f) in gridVec64 & gridLf
	for (lm in 0 until mLen) {
		if (checkAbortActiveNow()) return
		val gm = mOff + lm
		if (lm > 0) {
			val qOff = (gm - 1) * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_QDIAG
			for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
				a.vec9B[k] = a.gridVec64[qOff + k]
			}
			BackgroundReferenceEstimator.woodburyInfoPredict9x9(curL, a.vec9B, a.mat9B, a.mat9C, a.mat9D, a.mat9E)
			System.arraycopy(a.mat9B, 0, curL, 0, 81)
		}
		if (saveDiag) {
			val dOff = gm * BackgroundReferenceEstimator.GRID_DIAG32_STRIDE
			marginalRelVar9x9(curL, 0, mode6T, a.vec9C, a.mat9B, a.mat9C, a.mat9D, a.vec9D)
			for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
				a.gridDiag32[dOff + BackgroundReferenceEstimator.GD_MUFP + k] = curMu[k].toFloat()
				a.gridDiag32[dOff + BackgroundReferenceEstimator.GD_PFD + k] = a.vec9C[k].toFloat()
				a.gridDiag32[dOff + BackgroundReferenceEstimator.GD_LFPD + k] = curL[k * 9 + k].toFloat()
			}
		}
		if (a.gridByte[gm * BackgroundReferenceEstimator.GRID_BYTE_STRIDE + BackgroundReferenceEstimator.GB_WIN_ACT].toInt() != 0) {
			reconstructLocPrecision9x9(a, gm, a.mat9F)
			assimilateInfoLinear9x9(curMu, curL, a.gridVec64, gm * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_THLOC, a.mat9F, a)
		}
		val vOff = gm * BackgroundReferenceEstimator.GRID_VEC64_STRIDE
		System.arraycopy(curMu, 0, a.gridVec64, vOff + BackgroundReferenceEstimator.GV_MUF, BackgroundReferenceEstimator.NUM_IMUS)
		packSym9(curL, a.gridLf, gm * BackgroundReferenceEstimator.GRID_LF_STRIDE)
	}

	// Capture strictly forward-only exiting prior BEFORE backward pass overwrites gridLf with smoothed Ls!
	if (captureExitPrior) {
		captureForwardExitYawPriorCandidate(a, segIdx, tNextStartSess)
	}

	// Backward pass + immediate fusion into GV_THSM & GD_SIGSM (zero extra L_b/L_bp arrays!)
	curMu.fill(0.0)
	curL.fill(0.0)
	for (lm in (mLen - 1) downTo 0) {
		if (checkAbortActiveNow()) return
		val gm = mOff + lm
		if (lm < mLen - 1) {
			val qOff = gm * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_QDIAG
			for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
				a.vec9B[k] = a.gridVec64[qOff + k]
			}
			BackgroundReferenceEstimator.woodburyInfoPredict9x9(curL, a.vec9B, a.mat9B, a.mat9C, a.mat9D, a.mat9E)
			System.arraycopy(a.mat9B, 0, curL, 0, 81)
		}
		if (saveDiag) {
			val dOff = gm * BackgroundReferenceEstimator.GRID_DIAG32_STRIDE
			marginalRelVar9x9(curL, 0, mode6T, a.vec9C, a.mat9B, a.mat9C, a.mat9D, a.vec9D)
			for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
				a.gridDiag32[dOff + BackgroundReferenceEstimator.GD_MUBP + k] = curMu[k].toFloat()
				a.gridDiag32[dOff + BackgroundReferenceEstimator.GD_PBD + k] = a.vec9C[k].toFloat()
				a.gridDiag32[dOff + BackgroundReferenceEstimator.GD_LBPD + k] = curL[k * 9 + k].toFloat()
			}
		}
		// Fuse forward posterior (gridLf[gm], GV_MUF) with backward predictive (curL, curMu)
		unpackSym9(a.gridLf, gm * BackgroundReferenceEstimator.GRID_LF_STRIDE, a.mat9G)
		fusePairToGrid(a, gm, a.gridVec64, gm * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_MUF, a.mat9G, curMu, curL, writeSig = !saveDiag)

		if (a.gridByte[gm * BackgroundReferenceEstimator.GRID_BYTE_STRIDE + BackgroundReferenceEstimator.GB_WIN_ACT].toInt() != 0) {
			reconstructLocPrecision9x9(a, gm, a.mat9F)
			assimilateInfoLinear9x9(curMu, curL, a.gridVec64, gm * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_THLOC, a.mat9F, a)
		}
	}
}

internal fun BackgroundReferenceEstimator.detectSlipsAndBumpsAndInflateQ(
	a: Arena,
	mOff: Int,
	mLen: Int,
	calArmL: Boolean,
	calArmR: Boolean,
	mode6T: Boolean,
): Int {
	if (mLen < 6) return 0
	val kSep = max(1, (BackgroundReferenceEstimator.WIN_HALF_S / BackgroundReferenceEstimator.GRID_STEP_S).roundToInt())
	val sep = max(1, (12.0 / BackgroundReferenceEstimator.GRID_STEP_S).roundToInt())
	val wRad = max(1, (2.5 / BackgroundReferenceEstimator.GRID_STEP_S).roundToInt())
	val wBump = max(1, (4.0 / BackgroundReferenceEstimator.GRID_STEP_S).roundToInt())
	var nSlips = 0
	var nBumps = 0

	val coreBuf = a.vec9A
	for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
		if ((mode6T && k == 1) || (k == 7 && !calArmL) || (k == 8 && !calArmR)) continue
		val p = slipRefNode(k, mode6T)
		var nCand = 0
		for (lm in 0 until mLen) {
			val ml = mOff + max(0, lm - kSep)
			val mr = mOff + min(mLen - 1, lm + kSep)
			val dL = ml * BackgroundReferenceEstimator.GRID_DIAG32_STRIDE
			val dR = mr * BackgroundReferenceEstimator.GRID_DIAG32_STRIDE
			if (
				a.gridDiag32[dL + BackgroundReferenceEstimator.GD_LFPD + k] > 35.0f &&
				a.gridDiag32[dR + BackgroundReferenceEstimator.GD_LBPD + k] > 35.0f &&
				a.gridDiag32[dL + BackgroundReferenceEstimator.GD_LFPD + p] > 35.0f &&
				a.gridDiag32[dR + BackgroundReferenceEstimator.GD_LBPD + p] > 35.0f
			) {
				val dtSpan = max(0.0, a.gridTG[mr] - a.gridTG[ml])
				val daK = IkMath.wrapDeg((a.gridDiag32[dR + BackgroundReferenceEstimator.GD_MUBP + k].toDouble() - a.gridDiag32[dL + BackgroundReferenceEstimator.GD_MUFP + k].toDouble()) * BackgroundReferenceEstimator.RAD_TO_DEG)
				val daP = IkMath.wrapDeg((a.gridDiag32[dR + BackgroundReferenceEstimator.GD_MUBP + p].toDouble() - a.gridDiag32[dL + BackgroundReferenceEstimator.GD_MUFP + p].toDouble()) * BackgroundReferenceEstimator.RAD_TO_DEG)
				val diffRel = IkMath.wrapDeg(daK - daP)
				val sigRel = sqrt(max(0.0, a.gridDiag32[dL + BackgroundReferenceEstimator.GD_PFD + k].toDouble() + a.gridDiag32[dR + BackgroundReferenceEstimator.GD_PBD + k].toDouble() + 2.0 * BackgroundReferenceEstimator.Q_ACT_VAR * dtSpan)) * BackgroundReferenceEstimator.RAD_TO_DEG
				val ad = abs(diffRel)
				val zRel = ad / max(2.0, sigRel)
				if (zRel >= 2.15 && ad >= 4.5) {
					var nCore = 0
					for (j in 0 until 7) {
						if (mode6T && j == 1) continue
						if (a.gridDiag32[dL + BackgroundReferenceEstimator.GD_LFPD + j] > 35.0f && a.gridDiag32[dR + BackgroundReferenceEstimator.GD_LBPD + j] > 35.0f) {
							val daJ = IkMath.wrapDeg((a.gridDiag32[dR + BackgroundReferenceEstimator.GD_MUBP + j].toDouble() - a.gridDiag32[dL + BackgroundReferenceEstimator.GD_MUFP + j].toDouble()) * BackgroundReferenceEstimator.RAD_TO_DEG)
							coreBuf[nCore++] = IkMath.wrapDeg(daJ - daP)
						}
					}
					val dbP: Double
					val dbK: Double
					if (nCore >= 3) {
						val dMedRelP = IkMath.medianInPlace(coreBuf, nCore)
						dbP = IkMath.wrapDeg(-dMedRelP)
						dbK = IkMath.wrapDeg(diffRel - dMedRelP)
					} else {
						dbP = daP
						dbK = daK
					}
					if (dbK * diffRel > 0.0 && abs(dbK) >= abs(dbP)) {
						a.filtTExt[nCand++] = lm.toDouble()
					}
				}
			}
		}
		a.filtFwd.fill(0.0, 0, mLen)
		// Greedy peak picking by |diff_rel| * z_rel (reusing dead filtTExt/filtFwd to reclaim 3,050 B)
		for (pass in 0 until nCand) {
			var bestP = -1
			var bestScore = -1.0
			var bestDiff = 0.0
			for (ci in 0 until nCand) {
				val lm = a.filtTExt[ci].toInt()
				if (a.filtFwd[lm] != 0.0) continue
				val ml = mOff + max(0, lm - kSep)
				val mr = mOff + min(mLen - 1, lm + kSep)
				val dL = ml * BackgroundReferenceEstimator.GRID_DIAG32_STRIDE
				val dR = mr * BackgroundReferenceEstimator.GRID_DIAG32_STRIDE
				val dtSpan = max(0.0, a.gridTG[mr] - a.gridTG[ml])
				val daK = IkMath.wrapDeg((a.gridDiag32[dR + BackgroundReferenceEstimator.GD_MUBP + k].toDouble() - a.gridDiag32[dL + BackgroundReferenceEstimator.GD_MUFP + k].toDouble()) * BackgroundReferenceEstimator.RAD_TO_DEG)
				val daP = IkMath.wrapDeg((a.gridDiag32[dR + BackgroundReferenceEstimator.GD_MUBP + p].toDouble() - a.gridDiag32[dL + BackgroundReferenceEstimator.GD_MUFP + p].toDouble()) * BackgroundReferenceEstimator.RAD_TO_DEG)
				val diffRel = IkMath.wrapDeg(daK - daP)
				val sigRel = sqrt(max(0.0, a.gridDiag32[dL + BackgroundReferenceEstimator.GD_PFD + k].toDouble() + a.gridDiag32[dR + BackgroundReferenceEstimator.GD_PBD + k].toDouble() + 2.0 * BackgroundReferenceEstimator.Q_ACT_VAR * dtSpan)) * BackgroundReferenceEstimator.RAD_TO_DEG
				val ad = abs(diffRel)
				val sc = ad * (ad / max(2.0, sigRel))
				if (sc > bestScore) {
					bestScore = sc
					bestP = lm
					bestDiff = diffRel
				}
			}
			if (bestP < 0) break
			val uLo = max(0, bestP - sep)
			val uHi = min(mLen - 1, bestP + sep)
			for (u in uLo..uHi) a.filtFwd[u] = 1.0

			val tc = a.gridTG[mOff + bestP]
			var nPre = 0
			var nPst = 0
			for (lm2 in 0 until mLen) {
				if ((lm2 and 63) == 0 && checkAbortActive()) return 0
				val gm2 = mOff + lm2
				val bOff2 = gm2 * BackgroundReferenceEstimator.GRID_BYTE_STRIDE + BackgroundReferenceEstimator.GB_OBSLOC
				if (a.gridByte[bOff2 + k].toInt() == 0 || a.gridByte[bOff2 + p].toInt() == 0) continue
				val dt2 = a.gridTG[gm2] - tc
				val vOff2 = gm2 * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_THLOC
				val thRelDeg = IkMath.wrapDeg((a.gridVec64[vOff2 + k] - a.gridVec64[vOff2 + p]) * BackgroundReferenceEstimator.RAD_TO_DEG)
				if (dt2 in -14.0..-3.0 && nPre < BackgroundReferenceEstimator.SORT_BUF_CAP) {
					a.sortBuf[nPre++] = thRelDeg
				} else if (dt2 in 3.0..14.0 && nPst < BackgroundReferenceEstimator.HUBER_CAP) {
					a.huberTx[nPst++] = thRelDeg
				}
			}
			if (nPre >= 3 && nPst >= 3) {
				val stepPersist = abs(IkMath.wrapDeg(IkMath.medianInPlace(a.huberTx, nPst) - IkMath.medianInPlace(a.sortBuf, nPre)))
				if (stepPersist < 3.5) continue
			}
			a.segSlipFound[k] = true
			nSlips++
			val j0 = max(0, bestP - wRad)
			val j1 = min(max(0, mLen - 2), bestP + wRad)
			if (j1 >= j0) {
				val jv = (max(abs(bestDiff), 8.0) * BackgroundReferenceEstimator.DEG_TO_RAD)
				val addQ = (jv * jv) / (j1 - j0 + 1)
				for (j in j0..j1) a.gridVec64[(mOff + j) * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_QDIAG + k] += addQ
			}
		}

		// Bump check (|pre - post| < 3 deg && |exc| >= 5.5 deg)
		var lastBumpT = -1e9
		for (lm in 0 until mLen) {
			val gm = mOff + lm
			if (a.gridByte[gm * BackgroundReferenceEstimator.GRID_BYTE_STRIDE + BackgroundReferenceEstimator.GB_OBSLOC + k].toInt() == 0) continue
			val lkk = locDiagPrecision(a, gm, k)
			val sigK = if (lkk > 1e-6) (1.0 / sqrt(lkk)) * BackgroundReferenceEstimator.RAD_TO_DEG else 99.0
			if (sigK > 4.5) continue
			val tc = a.gridTG[gm]
			if (tc - lastBumpT <= 8.0) continue
			var nPre = 0
			var nPst = 0
			for (lm2 in 0 until mLen) {
				if ((lm2 and 63) == 0 && checkAbortActive()) return 0
				val gm2 = mOff + lm2
				if (a.gridByte[gm2 * BackgroundReferenceEstimator.GRID_BYTE_STRIDE + BackgroundReferenceEstimator.GB_OBSLOC + k].toInt() == 0) continue
				val l2 = locDiagPrecision(a, gm2, k)
				if (l2 <= 1e-6 || (1.0 / sqrt(l2)) * BackgroundReferenceEstimator.RAD_TO_DEG > 5.5) continue
				val dt2 = a.gridTG[gm2] - tc
				val thDeg = IkMath.wrapDeg(a.gridVec64[gm2 * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_THLOC + k] * BackgroundReferenceEstimator.RAD_TO_DEG)
				if (dt2 in -22.0..-6.5 && nPre < BackgroundReferenceEstimator.SORT_BUF_CAP) {
					a.sortBuf[nPre++] = thDeg
				} else if (dt2 in 6.5..22.0 && nPst < BackgroundReferenceEstimator.HUBER_CAP) {
					a.huberTx[nPst++] = thDeg
				}
			}
			if (nPre < 5 || nPst < 5) continue
			val vPre = IkMath.medianInPlace(a.sortBuf, nPre)
			val vPst = IkMath.medianInPlace(a.huberTx, nPst)
			if (abs(IkMath.wrapDeg(vPst - vPre)) >= 3.0) continue
			val baseMid = 0.5 * (vPre + vPst)
			val vCur = IkMath.wrapDeg(a.gridVec64[gm * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_THLOC + k] * BackgroundReferenceEstimator.RAD_TO_DEG)
			val exc = IkMath.wrapDeg(vCur - baseMid)
			if (abs(exc) < 5.5) continue
			var nNb = 0
			for (lm2 in 0 until mLen) {
				val gm2 = mOff + lm2
				if (a.gridByte[gm2 * BackgroundReferenceEstimator.GRID_BYTE_STRIDE + BackgroundReferenceEstimator.GB_OBSLOC + k].toInt() == 0) continue
				val l2 = locDiagPrecision(a, gm2, k)
				if (l2 <= 1e-6 || (1.0 / sqrt(l2)) * BackgroundReferenceEstimator.RAD_TO_DEG > 5.0) continue
				if (abs(a.gridTG[gm2] - tc) <= 2.5 && nNb < BackgroundReferenceEstimator.SORT_BUF_CAP) {
					a.sortBuf[nNb++] = IkMath.wrapDeg(a.gridVec64[gm2 * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_THLOC + k] * BackgroundReferenceEstimator.RAD_TO_DEG - baseMid)
				}
			}
			if (nNb >= 7) {
				val nbMed = IkMath.medianInPlace(a.sortBuf, nNb)
				if ((nbMed >= 0.0) == (exc >= 0.0) && abs(nbMed) >= 5.0) {
					lastBumpT = tc
					nBumps++
					val j0 = max(0, lm - wBump)
					val j1 = min(max(0, mLen - 2), lm + wBump)
					if (j1 >= j0) {
						val bv = max(abs(exc), 6.0) * BackgroundReferenceEstimator.DEG_TO_RAD
						val addQ = (bv * bv) / (j1 - j0 + 1)
						for (j in j0..j1) a.gridVec64[(mOff + j) * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_QDIAG + k] += addQ
					}
				}
			}
		}
	}
	return (nSlips shl 16) or (nBumps and 0xFFFF)
}

/** Reference v3 Fix A: 2-pass chained `Q_rob` + unified `S^1` FB smoothing across pure yaw resets. */
internal fun BackgroundReferenceEstimator.smoothPureYawChainFixA(
	a: Arena,
	sHead: Int,
	sTail: Int,
	lastValidSeg: Int,
	tNextStartSess: Double,
	useWarmStart: Boolean,
) {
	val slipVar = BackgroundReferenceEstimator.YAW_CONT_SLIP_RAD * BackgroundReferenceEstimator.YAW_CONT_SLIP_RAD
	for (s in (sHead + 1) until sTail) {
		for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) a.chainQRob[s * BackgroundReferenceEstimator.NUM_IMUS + k] = slipVar
	}
	// Pass 0 & Pass 1: pure-kinematic Q_rob estimation
	for (qPass in 0 until 2) {
		runUnifiedChainFb(a, sHead, sTail, useResetPrior = false, writeSmooth = false, tNextStartSess = tNextStartSess, useWarmStart = useWarmStart)
		for (s in (sHead + 1) until sTail) {
			if (!a.segValid[s - 1] || !a.segValid[s]) continue
			val mPrevEnd = a.segGridOff[s - 1] + a.segGridLen[s - 1] - 1
			val mCurStart = a.segGridOff[s]
			val dtGap = (a.segTSess0[s] + a.gridTG[mCurStart]) -
				(a.segTSess0[s - 1] + a.gridTG[mPrevEnd])
			val act = a.gridByte[mPrevEnd * BackgroundReferenceEstimator.GRID_BYTE_STRIDE + BackgroundReferenceEstimator.GB_WIN_ACT].toInt() != 0 ||
				a.gridByte[mCurStart * BackgroundReferenceEstimator.GRID_BYTE_STRIDE + BackgroundReferenceEstimator.GB_WIN_ACT].toInt() != 0
			computeRobustContinuityQ(
				a, (s - 1) * BackgroundReferenceEstimator.NUM_IMUS, (s - 1) * 81, s * BackgroundReferenceEstimator.NUM_IMUS, s * 81,
				s * BackgroundReferenceEstimator.NUM_IMUS, s * BackgroundReferenceEstimator.NUM_IMUS, dtGap, act, s == lastValidSeg, s * BackgroundReferenceEstimator.NUM_IMUS,
			)
		}
	}
	// Final unified pass with WIDE_RESET_PRIOR_SIGMA_DEG (no 1.5 deg pull-to-zero ramp!)
	runUnifiedChainFb(a, sHead, sTail, useResetPrior = true, writeSmooth = true, tNextStartSess = tNextStartSess, useWarmStart = useWarmStart)
	for (s in sHead until sTail) {
		if (a.segValid[s]) recomputeObsStateForSeg(a, a.segGridOff[s], a.segGridLen[s])
	}
}

internal fun BackgroundReferenceEstimator.runUnifiedChainFb(
	a: Arena,
	sHead: Int,
	sTail: Int,
	useResetPrior: Boolean,
	writeSmooth: Boolean,
	tNextStartSess: Double,
	useWarmStart: Boolean,
) {
	val firstRst = a.segAtRcStart[sHead] &&
		(
			a.segRstType[sHead] == ResetType.MOUNTING.code ||
				a.segRstType[sHead] == ResetType.FULL.code ||
				a.segRstType[sHead] == ResetType.YAW.code
			)
	val useHeadYawPrior = useResetPrior &&
		useWarmStart &&
		sHead == 0 &&
		a.snapYawPriorValid &&
		a.snapYawPriorRc == a.segRc[sHead] &&
		!firstRst
	val curMu = a.vec9A
	val curL = a.mat9A

	// Forward across chain
	for (s in sHead until sTail) {
		if (!a.segValid[s]) continue
		val mOff = a.segGridOff[s]
		val mLen = a.segGridLen[s]
		if (s == sHead) {
			if (useHeadYawPrior) {
				System.arraycopy(a.snapYawPriorMu, 0, curMu, 0, BackgroundReferenceEstimator.NUM_IMUS)
				System.arraycopy(a.snapYawPriorL, 0, curL, 0, 81)
				val dtGap = max(0.25, a.segTSess0[sHead] + 0.25 - a.snapYawPriorTSec)
				for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) a.vec9B[k] = BackgroundReferenceEstimator.Q_DEAD_VAR * dtGap
				BackgroundReferenceEstimator.woodburyInfoPredict9x9(curL, a.vec9B, a.mat9B, a.mat9C, a.mat9D, a.mat9E)
				System.arraycopy(a.mat9B, 0, curL, 0, 81)
			} else {
				curMu.fill(0.0)
				if (useResetPrior) fillResetPriorDiag(curL, firstRst) else curL.fill(0.0)
			}
		} else {
			val dhwOff = s * BackgroundReferenceEstimator.NUM_IMUS
			for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
				curMu[k] = IkMath.wrapRad(a.chainMuPre[(s - 1) * BackgroundReferenceEstimator.NUM_IMUS + k] - a.chainDhw[dhwOff + k])
				a.vec9B[k] = a.chainQRob[dhwOff + k]
			}
			System.arraycopy(a.chainLPre, (s - 1) * 81, a.mat9G, 0, 81)
			BackgroundReferenceEstimator.woodburyInfoPredict9x9(a.mat9G, a.vec9B, curL, a.mat9C, a.mat9D, a.mat9E)
			if (useResetPrior) {
				fillResetPriorDiag(a.mat9F, isResetAnchor = true)
				a.vec9G.fill(0.0)
				assimilateInfoLinear9x9(curMu, curL, a.vec9G, 0, a.mat9F, a)
			}
		}
		for (lm in 0 until mLen) {
			if (checkAbortActiveNow()) return
			val gm = mOff + lm
			if (lm > 0) {
				val qOff = (gm - 1) * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_QDIAG
				for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
					a.vec9B[k] = a.gridVec64[qOff + k]
				}
				BackgroundReferenceEstimator.woodburyInfoPredict9x9(curL, a.vec9B, a.mat9B, a.mat9C, a.mat9D, a.mat9E)
				System.arraycopy(a.mat9B, 0, curL, 0, 81)
			}
			if (a.gridByte[gm * BackgroundReferenceEstimator.GRID_BYTE_STRIDE + BackgroundReferenceEstimator.GB_WIN_ACT].toInt() != 0) {
				reconstructLocPrecision9x9(a, gm, a.mat9F)
				assimilateInfoLinear9x9(curMu, curL, a.gridVec64, gm * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_THLOC, a.mat9F, a)
			}
			if (writeSmooth) {
				System.arraycopy(curMu, 0, a.gridVec64, gm * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_MUF, BackgroundReferenceEstimator.NUM_IMUS)
				packSym9(curL, a.gridLf, gm * BackgroundReferenceEstimator.GRID_LF_STRIDE)
			}
		}
		System.arraycopy(curMu, 0, a.chainMuPre, s * BackgroundReferenceEstimator.NUM_IMUS, BackgroundReferenceEstimator.NUM_IMUS)
		System.arraycopy(curL, 0, a.chainLPre, s * 81, 81)
	}

	// Capture strictly forward-only chain exiting prior BEFORE backward pass overwrites gridLf with smoothed Ls!
	if (writeSmooth && useWarmStart) {
		if (yawCandValid && yawCandSeg in sHead until sTail) {
			yawCandValid = false
			yawCandTSec = -1e9
		}
		for (s in sHead until sTail) {
			captureForwardExitYawPriorCandidate(a, s, tNextStartSess)
		}
	}

	// Backward across chain
	for (s in (sTail - 1) downTo sHead) {
		if (!a.segValid[s]) continue
		val mOff = a.segGridOff[s]
		val mLen = a.segGridLen[s]
		if (s == sTail - 1) {
			curMu.fill(0.0)
			curL.fill(0.0)
		} else {
			System.arraycopy(a.chainMuPost, (s + 1) * BackgroundReferenceEstimator.NUM_IMUS, curMu, 0, BackgroundReferenceEstimator.NUM_IMUS)
			System.arraycopy(a.chainLPost, (s + 1) * 81, curL, 0, 81)
			if (useResetPrior) {
				fillResetPriorDiag(a.mat9F, isResetAnchor = true)
				a.vec9G.fill(0.0)
				assimilateInfoLinear9x9(curMu, curL, a.vec9G, 0, a.mat9F, a)
			}
			val dhwOff = (s + 1) * BackgroundReferenceEstimator.NUM_IMUS
			for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
				curMu[k] = IkMath.wrapRad(curMu[k] + a.chainDhw[dhwOff + k])
				a.vec9B[k] = a.chainQRob[dhwOff + k]
			}
			BackgroundReferenceEstimator.woodburyInfoPredict9x9(curL, a.vec9B, a.mat9B, a.mat9C, a.mat9D, a.mat9E)
			System.arraycopy(a.mat9B, 0, curL, 0, 81)
		}
		for (lm in (mLen - 1) downTo 0) {
			if (checkAbortActiveNow()) return
			val gm = mOff + lm
			if (lm < mLen - 1) {
				val qOff = gm * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_QDIAG
				for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
					a.vec9B[k] = a.gridVec64[qOff + k]
				}
				BackgroundReferenceEstimator.woodburyInfoPredict9x9(curL, a.vec9B, a.mat9B, a.mat9C, a.mat9D, a.mat9E)
				System.arraycopy(a.mat9B, 0, curL, 0, 81)
			}
			if (writeSmooth) {
				unpackSym9(a.gridLf, gm * BackgroundReferenceEstimator.GRID_LF_STRIDE, a.mat9G)
				fusePairToGrid(a, gm, a.gridVec64, gm * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_MUF, a.mat9G, curMu, curL, writeSig = true)
			}
			if (a.gridByte[gm * BackgroundReferenceEstimator.GRID_BYTE_STRIDE + BackgroundReferenceEstimator.GB_WIN_ACT].toInt() != 0) {
				reconstructLocPrecision9x9(a, gm, a.mat9F)
				assimilateInfoLinear9x9(curMu, curL, a.gridVec64, gm * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_THLOC, a.mat9F, a)
			}
		}
		System.arraycopy(curMu, 0, a.chainMuPost, s * BackgroundReferenceEstimator.NUM_IMUS, BackgroundReferenceEstimator.NUM_IMUS)
		System.arraycopy(curL, 0, a.chainLPost, s * 81, 81)
	}
}

// -------------------------------------------------------------------------
// S^1 Helpers, Publication, Idle Carry, Queries & Companion Math
// -------------------------------------------------------------------------

internal fun BackgroundReferenceEstimator.zeroInactiveResultSlots(
	outRes: BackgroundReferenceResult,
	mode6T: Boolean,
	hasLeftArm: Boolean,
	hasRightArm: Boolean,
) {
	for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
		if (!isSlotActiveForTopology(k, mode6T, hasLeftArm, hasRightArm)) {
			for (j in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
				outRes.lsPub9x9[k * BackgroundReferenceEstimator.NUM_IMUS + j] = 0.0
				outRes.lsPub9x9[j * BackgroundReferenceEstimator.NUM_IMUS + k] = 0.0
			}
			outRes.psiBgDeg[k] = 0.0
			outRes.sigmaBgDeg[k] = 90.0
			outRes.obsState[k] = BackgroundReferenceEstimator.OBS_UNOBSERVABLE
		}
	}
}

/** Populates precomputed idle-carry result under `publishLock` (`O(1)` copy, zero math). */
internal fun BackgroundReferenceEstimator.populateIdleCarryResult(
	a: Arena,
	tWinEnd: Double,
	tPub: Double,
	rcRight: Int,
	mountEpoch: Int,
	mode6T: Boolean,
	hasLeftArm: Boolean,
	hasRightArm: Boolean,
	outRes: BackgroundReferenceResult,
) {
	outRes.clear()
	outRes.rc = rcRight
	outRes.mountEpoch = mountEpoch
	outRes.tSolveSec = tWinEnd
	outRes.windowEndTSec = tWinEnd
	outRes.windowDurSec = 0.0
	outRes.tPubSec = tPub
	outRes.topologyMode6T = mode6T
	outRes.hasLeftArm = hasLeftArm
	outRes.hasRightArm = hasRightArm
	System.arraycopy(a.mat9F, 0, outRes.lsPub9x9, 0, BackgroundReferenceEstimator.NUM_IMUS * BackgroundReferenceEstimator.NUM_IMUS)
	for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
		outRes.psiBgDeg[k] = IkMath.wrapDeg(a.snapYawPriorMu[k] * BackgroundReferenceEstimator.RAD_TO_DEG)
		outRes.sigmaBgDeg[k] = sqrt(max(0.0, a.vec9C[k])) * BackgroundReferenceEstimator.RAD_TO_DEG
		outRes.obsState[k] = BackgroundReferenceEstimator.OBS_UNOBSERVABLE
	}
	zeroInactiveResultSlots(outRes, mode6T, hasLeftArm, hasRightArm)
	for (k in 0 until BackgroundReferenceEstimator.MOUNT_SLOTS) {
		if (!(mode6T && k == 1) && a.snapMountPriorF[k] > 1e-6) {
			outRes.mountFisher[k] = a.snapMountPriorF[k]
			outRes.mBgDeg[k] = atan2(a.snapMountPriorS[k], a.snapMountPriorC[k]) * BackgroundReferenceEstimator.RAD_TO_DEG
		}
	}
	zeroOpticalResultSlots(outRes, latestOpticalSlotMask)
	outRes.solveSeq = ++solveSeqCounter
	outRes.valid = true
}

/** Populates final solved result under `publishLock` (`O(1)` copy using precomputed `a.segMinEig`). */
internal fun BackgroundReferenceEstimator.populatePublishedResult(
	a: Arena,
	nSegs: Int,
	tWinEnd: Double,
	lagS: Double,
	mountEpoch: Int,
	mode6T: Boolean,
	hasLeftArm: Boolean,
	hasRightArm: Boolean,
	armMask: Int,
	mBgOut: DoubleArray,
	mFishOut: DoubleArray,
	outRes: BackgroundReferenceResult,
) {
	var lastSeg = nSegs - 1
	while (lastSeg > 0 && !a.segValid[lastSeg]) lastSeg--
	val mOff = a.segGridOff[lastSeg]
	val mLen = a.segGridLen[lastSeg]
	val tSeg0 = a.segTSess0[lastSeg]
	val tPub = max(tSeg0, tWinEnd - max(0.0, lagS))
	val tRelPub = max(0.0, tPub - tSeg0)
	val lmPub = nearestGridLocal(a, mOff, mLen, tRelPub)
	val gmPub = mOff + lmPub

	outRes.clear()
	outRes.valid = true
	outRes.solveSeq = ++solveSeqCounter
	outRes.rc = a.segRc[lastSeg]
	outRes.mountEpoch = mountEpoch
	outRes.tPubSec = tSeg0 + a.gridTG[gmPub]
	outRes.tSolveSec = tWinEnd
	outRes.windowEndTSec = tWinEnd
	outRes.windowDurSec = winEpochDurSec
	outRes.topologyMode6T = mode6T
	outRes.hasLeftArm = hasLeftArm
	outRes.hasRightArm = hasRightArm

	val vOff = gmPub * BackgroundReferenceEstimator.GRID_VEC64_STRIDE
	val dOff = gmPub * BackgroundReferenceEstimator.GRID_DIAG32_STRIDE
	val bOff = gmPub * BackgroundReferenceEstimator.GRID_BYTE_STRIDE
	unpackSym9(a.gridLf, gmPub * BackgroundReferenceEstimator.GRID_LF_STRIDE, outRes.lsPub9x9)
	for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
		outRes.psiBgDeg[k] = IkMath.wrapDeg(a.gridVec64[vOff + BackgroundReferenceEstimator.GV_THSM + k] * BackgroundReferenceEstimator.RAD_TO_DEG)
		outRes.sigmaBgDeg[k] = a.gridDiag32[dOff + BackgroundReferenceEstimator.GD_SIGSM + k].toDouble()
		outRes.obsState[k] = a.gridByte[bOff + BackgroundReferenceEstimator.GB_OBSST + k].toInt()
	}
	// Require CHEST (slot 2) to be observed/bridged with credible uncertainty before publishing controller arms
	val chestCredible = outRes.obsState[2] != BackgroundReferenceEstimator.OBS_UNOBSERVABLE &&
		outRes.sigmaBgDeg[2].isFinite() &&
		outRes.sigmaBgDeg[2] <= 15.0
	val effectiveArmMask = if (chestCredible) armMask else 0
	// Ensure ref_v3_1 arm controller slots stay strictly diagonal when active, and cleanly HOLD (0.0) when inactive
	outRes.armCtrlActiveMask = effectiveArmMask
	for (armIdx in 0 until 2) {
		val ak = 7 + armIdx
		if ((effectiveArmMask and (1 shl armIdx)) != 0) {
			outRes.armCtrlDeffM[armIdx] = a.armOutDeff[armIdx]
			outRes.armCtrlSigmaDeg[armIdx] = a.armOutSigmaDeg[armIdx]
			val diagVal = outRes.lsPub9x9[ak * 9 + ak]
			for (j in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
				if (j != ak) {
					outRes.lsPub9x9[ak * 9 + j] = 0.0
					outRes.lsPub9x9[j * 9 + ak] = 0.0
				}
			}
			outRes.lsPub9x9[ak * 9 + ak] = max(0.0, diagVal)
		} else {
			outRes.armCtrlDeffM[armIdx] = 0f
			outRes.armCtrlSigmaDeg[armIdx] = 90f
			if (runArmFixB || !chestCredible) {
				for (j in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
					outRes.lsPub9x9[ak * 9 + j] = 0.0
					outRes.lsPub9x9[j * 9 + ak] = 0.0
				}
				outRes.sigmaBgDeg[ak] = 90.0
				outRes.obsState[ak] = BackgroundReferenceEstimator.OBS_UNOBSERVABLE
			}
		}
	}
	zeroInactiveResultSlots(outRes, mode6T, hasLeftArm, hasRightArm)

	// Publish raw unmounted r_adj strap lever arms + unbiased total Gram/RHS + precomputed GREEN minEig + slipClean + M4a uWinBg
	var cleanMask = 0
	for (e in 0 until BackgroundReferenceEstimator.NUM_EDGES_TOTAL) {
		if (!isEdgeActiveForTopology(e, mode6T, hasLeftArm, hasRightArm)) {
			System.arraycopy(uNom, e * 6, outRes.uBg[e], 0, 6)
			outRes.gBg[e].fill(0.0)
			outRes.rhsBg[e].fill(0.0)
			outRes.minEigBg[e] = 0.0
			outRes.hasRhsBg[e] = false
			outRes.slipCleanBg[e] = false
			System.arraycopy(uNom, e * 6, outRes.uWinBg, e * 6, 6)
			outRes.windowStrapClean[e] = false
			continue
		}
		System.arraycopy(a.uPass1, e * 6, outRes.uBg[e], 0, 6)
		System.arraycopy(a.gRun, e * 36, outRes.gBg[e], 0, 36)
		System.arraycopy(a.rhsRun, e * 6, outRes.rhsBg[e], 0, 6)
		val p = BackgroundReferenceEstimator.EDGE_PARENT[e]
		val c = BackgroundReferenceEstimator.EDGE_CHILD[e]
		val noSlip = !a.segSlipFound[p] && !a.segSlipFound[c]
		var minEig = a.segMinEig[e]
		if (snapHasFrozenOnlineU &&
			((snapFrozenOnlineLockedMask and (1 shl e)) != 0) &&
			noSlip &&
			minEig < BackgroundReferenceEstimator.GREEN_MIN_EIG_BG
		) {
			minEig = BackgroundReferenceEstimator.GREEN_MIN_EIG_BG
		}
		outRes.minEigBg[e] = minEig
		outRes.hasRhsBg[e] = (minEig >= BackgroundReferenceEstimator.GREEN_MIN_EIG_BG)
		outRes.slipCleanBg[e] = noSlip && (minEig >= BackgroundReferenceEstimator.GREEN_MIN_EIG_BG)
		System.arraycopy(winEdgeUWin, e * 6, outRes.uWinBg, e * 6, 6)
		val wClean = (e in 0 until BackgroundReferenceEstimator.M4A_EDGE_COUNT) && winEdgeStrapClean[e]
		outRes.windowStrapClean[e] = wClean
		if (wClean) cleanMask = cleanMask or (1 shl e)
	}
	outRes.windowStrapCleanMask = cleanMask

	// Publish mounting offsets (slots 0..6 ONLY)
	for (k in 0 until BackgroundReferenceEstimator.MOUNT_SLOTS) {
		outRes.mBgDeg[k] = if (mode6T && k == 1) 0.0 else mBgOut[k]
		outRes.mountFisher[k] = if (mode6T && k == 1) 0.0 else mFishOut[k]
	}
	zeroOpticalResultSlots(outRes, latestOpticalSlotMask)
}

internal fun BackgroundReferenceEstimator.zeroOpticalResultSlots(outRes: BackgroundReferenceResult, optMask: Int) {
	if (optMask == 0) return
	for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
		if ((optMask and (1 shl k)) == 0) continue
		outRes.psiBgDeg[k] = 0.0
		outRes.sigmaBgDeg[k] = 90.0
		outRes.obsState[k] = BackgroundReferenceEstimator.OBS_UNOBSERVABLE
		for (j in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
			outRes.lsPub9x9[k * BackgroundReferenceEstimator.NUM_IMUS + j] = 0.0
			outRes.lsPub9x9[j * BackgroundReferenceEstimator.NUM_IMUS + k] = 0.0
		}
		if (k in 7..8) {
			val armIdx = k - 7
			outRes.armCtrlActiveMask = outRes.armCtrlActiveMask and (1 shl armIdx).inv()
			outRes.armCtrlDeffM[armIdx] = 0f
			outRes.armCtrlSigmaDeg[armIdx] = 90f
		}
		if (k < BackgroundReferenceEstimator.MOUNT_SLOTS) {
			outRes.mBgDeg[k] = 0.0
			outRes.mountFisher[k] = 0.0
		}
	}
	for (e in 0 until BackgroundReferenceEstimator.NUM_EDGES_TOTAL) {
		val p = BackgroundReferenceEstimator.EDGE_PARENT[e]
		val c = BackgroundReferenceEstimator.EDGE_CHILD[e]
		if ((optMask and ((1 shl p) or (1 shl c))) != 0) {
			System.arraycopy(uNom, e * 6, outRes.uBg[e], 0, 6)
			outRes.gBg[e].fill(0.0)
			outRes.rhsBg[e].fill(0.0)
			outRes.minEigBg[e] = 0.0
			outRes.hasRhsBg[e] = false
			outRes.slipCleanBg[e] = false
			System.arraycopy(uNom, e * 6, outRes.uWinBg, e * 6, 6)
			outRes.windowStrapClean[e] = false
			outRes.windowStrapCleanMask = outRes.windowStrapCleanMask and (1 shl e).inv()
		}
	}
}

internal fun BackgroundReferenceEstimator.recomputeObsStateForSeg(a: Arena, mOff: Int, mLen: Int) {
	for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
		var anyObs = false
		for (lm in 0 until mLen) {
			if (a.gridByte[(mOff + lm) * BackgroundReferenceEstimator.GRID_BYTE_STRIDE + BackgroundReferenceEstimator.GB_OBSLOC + k].toInt() != 0) {
				anyObs = true
				break
			}
		}
		for (lm in 0 until mLen) {
			val gm = mOff + lm
			val bOff = gm * BackgroundReferenceEstimator.GRID_BYTE_STRIDE
			if (!anyObs) {
				a.gridByte[bOff + BackgroundReferenceEstimator.GB_OBSST + k] = BackgroundReferenceEstimator.OBS_UNOBSERVABLE.toByte()
				continue
			}
			if (a.gridByte[bOff + BackgroundReferenceEstimator.GB_OBSLOC + k].toInt() != 0) {
				a.gridByte[bOff + BackgroundReferenceEstimator.GB_OBSST + k] = BackgroundReferenceEstimator.OBS_OBSERVED.toByte()
				continue
			}
			val tc = a.gridTG[gm]
			var dMin = 1e9
			for (lm2 in 0 until mLen) {
				if ((lm2 and 63) == 0 && checkAbortActive()) return
				val gm2 = mOff + lm2
				if (a.gridByte[gm2 * BackgroundReferenceEstimator.GRID_BYTE_STRIDE + BackgroundReferenceEstimator.GB_OBSLOC + k].toInt() != 0) {
					val d = abs(a.gridTG[gm2] - tc)
					if (d < dMin) dMin = d
				}
			}
			val dOff = gm * BackgroundReferenceEstimator.GRID_DIAG32_STRIDE
			val sig = a.gridDiag32[dOff + BackgroundReferenceEstimator.GD_SIGSM + k]
			val st = if (dMin <= 10.0 &&
				sig <= 6.0f &&
				a.gridDiag32[dOff + BackgroundReferenceEstimator.GD_SIT_F] < 0.45f &&
				a.gridDiag32[dOff + BackgroundReferenceEstimator.GD_LIE_F] < 0.25f &&
				a.gridDiag32[dOff + BackgroundReferenceEstimator.GD_KNEEL_F] < 0.45f
			) {
				BackgroundReferenceEstimator.OBS_BRIDGED
			} else {
				BackgroundReferenceEstimator.OBS_UNOBSERVABLE
			}
			a.gridByte[bOff + BackgroundReferenceEstimator.GB_OBSST + k] = st.toByte()
		}
	}
}

internal fun BackgroundReferenceEstimator.fillResetPriorDiag(mat81: DoubleArray, isResetAnchor: Boolean) {
	mat81.fill(0.0)
	for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
		val sigDeg = if (isResetAnchor) BackgroundReferenceEstimator.WIDE_RESET_PRIOR_SIGMA_DEG[k] else 120.0
		val sigRad = sigDeg * BackgroundReferenceEstimator.DEG_TO_RAD
		mat81[k * 9 + k] = 1.0 / (sigRad * sigRad)
	}
}

internal fun BackgroundReferenceEstimator.reconstructLocPrecision9x9(a: Arena, gm: Int, out81: DoubleArray) {
	out81.fill(0.0)
	val wOff = gm * BackgroundReferenceEstimator.GRID_LOCW_STRIDE
	out81[2 * 9 + 2] += a.gridLocW[wOff + 0]
	for (e in 0 until BackgroundReferenceEstimator.NUM_EDGES_TOTAL) {
		val rw = a.gridLocW[wOff + 1 + e]
		if (rw <= 0.0) continue
		val p = BackgroundReferenceEstimator.EDGE_PARENT[e]
		val c = BackgroundReferenceEstimator.EDGE_CHILD[e]
		out81[p * 9 + p] += rw
		out81[c * 9 + c] += rw
		out81[p * 9 + c] -= rw
		out81[c * 9 + p] -= rw
	}
}

internal fun BackgroundReferenceEstimator.locDiagPrecision(a: Arena, gm: Int, k: Int): Double {
	val wOff = gm * BackgroundReferenceEstimator.GRID_LOCW_STRIDE
	var s = if (k == 2) a.gridLocW[wOff + 0] else 0.0
	for (e in 0 until BackgroundReferenceEstimator.NUM_EDGES_TOTAL) {
		if (BackgroundReferenceEstimator.EDGE_PARENT[e] == k || BackgroundReferenceEstimator.EDGE_CHILD[e] == k) s += a.gridLocW[wOff + 1 + e]
	}
	return s
}

internal fun BackgroundReferenceEstimator.assimilateInfoLinear9x9(
	curMu: DoubleArray,
	curL: DoubleArray,
	thLocArr: DoubleArray,
	thLocOff: Int,
	lLoc81: DoubleArray,
	a: Arena,
) {
	var maxLoc = 0.0
	for (i in 0 until 81) {
		val v = abs(lLoc81[i])
		if (v > maxLoc) maxLoc = v
	}
	var trPred = 0.0
	var trLoc = 0.0
	for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
		trPred += curL[k * 9 + k]
		trLoc += lLoc81[k * 9 + k]
	}
	for (i in 0 until 81) a.mat9H[i] = curL[i] + lLoc81[i]
	if (maxLoc < 1e-12) {
		System.arraycopy(a.mat9H, 0, curL, 0, 81)
		return
	}
	val basePred = trPred >= trLoc
	for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
		a.vec9H[k] = if (basePred) {
			IkMath.wrapRad(thLocArr[thLocOff + k] - curMu[k])
		} else {
			IkMath.wrapRad(curMu[k] - thLocArr[thLocOff + k])
		}
	}
	val weightMat = if (basePred) lLoc81 else curL
	for (r in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
		var s = 0.0
		val rOff = r * 9
		for (c in 0 until BackgroundReferenceEstimator.NUM_IMUS) s += weightMat[rOff + c] * a.vec9H[c]
		a.vec9I[r] = s
	}
	System.arraycopy(a.mat9H, 0, a.mat9B, 0, 81)
	for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) a.mat9B[k * 9 + k] += 1e-9
	if (IkMath.solveSpdCholeskyInPlace(9, a.mat9B, a.vec9I, a.vec9J, a.mat9C)) {
		for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
			val base = if (basePred) curMu[k] else thLocArr[thLocOff + k]
			curMu[k] = IkMath.wrapRad(base + a.vec9J[k])
		}
	}
	System.arraycopy(a.mat9H, 0, curL, 0, 81)
}

internal fun BackgroundReferenceEstimator.fusePairToGrid(
	a: Arena,
	gm: Int,
	muFwdArr: DoubleArray,
	muFwdOff: Int,
	lFwd81: DoubleArray,
	muBwd: DoubleArray,
	lBwd81: DoubleArray,
	writeSig: Boolean,
) {
	var trF = 0.0
	var trB = 0.0
	for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
		trF += lFwd81[k * 9 + k]
		trB += lBwd81[k * 9 + k]
	}
	for (i in 0 until 81) a.mat9H[i] = lFwd81[i] + lBwd81[i]
	// Pack smoothed Ls into gridLf[gm] once backward pass finishes!
	if (writeSig) packSym9(a.mat9H, a.gridLf, gm * BackgroundReferenceEstimator.GRID_LF_STRIDE)
	val useFwdBase = trF >= trB
	for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
		a.vec9H[k] = if (useFwdBase) {
			IkMath.wrapRad(muBwd[k] - muFwdArr[muFwdOff + k])
		} else {
			IkMath.wrapRad(muFwdArr[muFwdOff + k] - muBwd[k])
		}
	}
	val wMat = if (useFwdBase) lBwd81 else lFwd81
	for (r in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
		var s = 0.0
		val rOff = r * 9
		for (c in 0 until BackgroundReferenceEstimator.NUM_IMUS) s += wMat[rOff + c] * a.vec9H[c]
		a.vec9I[r] = s
	}
	System.arraycopy(a.mat9H, 0, a.mat9B, 0, 81)
	for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) a.mat9B[k * 9 + k] += 1e-4
	val vOff = gm * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_THSM
	if (IkMath.solveSpdCholeskyInPlace(9, a.mat9B, a.vec9I, a.vec9J, a.mat9C)) {
		for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
			val base = if (useFwdBase) muFwdArr[muFwdOff + k] else muBwd[k]
			a.gridVec64[vOff + k] = IkMath.wrapRad(base + a.vec9J[k])
		}
	} else {
		for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) a.gridVec64[vOff + k] = if (useFwdBase) muFwdArr[muFwdOff + k] else muBwd[k]
	}
	if (writeSig) {
		System.arraycopy(a.mat9H, 0, a.mat9B, 0, 81)
		val sigReg = 1.0 / ((90.0 * BackgroundReferenceEstimator.DEG_TO_RAD) * (90.0 * BackgroundReferenceEstimator.DEG_TO_RAD))
		for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) a.mat9B[k * 9 + k] += sigReg
		a.vec9H.fill(0.0)
		if (IkMath.solveSpdCholeskyInPlace(9, a.mat9B, a.vec9H, a.vec9I, a.mat9C)) {
			IkMath.invertSpdDiagFromCholesky(9, a.mat9C, a.vec9J, a.vec9H)
			val dOff = gm * BackgroundReferenceEstimator.GRID_DIAG32_STRIDE + BackgroundReferenceEstimator.GD_SIGSM
			for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
				a.gridDiag32[dOff + k] = (sqrt(max(0.0, a.vec9J[k])) * BackgroundReferenceEstimator.RAD_TO_DEG).toFloat()
			}
		}
	}
}

internal fun BackgroundReferenceEstimator.marginalVar9x9(
	lArr: DoubleArray,
	lOff: Int,
	outVar9: DoubleArray,
	work81A: DoubleArray,
	work81L: DoubleArray,
	scratch9: DoubleArray,
) {
	for (i in 0 until 81) work81A[i] = lArr[lOff + i]
	for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) work81A[k * 9 + k] += 1e-4
	scratch9.fill(0.0)
	if (IkMath.solveSpdCholeskyInPlace(9, work81A, scratch9, outVar9, work81L)) {
		IkMath.invertSpdDiagFromCholesky(9, work81L, outVar9, scratch9)
	} else {
		outVar9.fill(1e4)
	}
}

internal fun slipRefNode(k: Int, mode6T: Boolean): Int = when (k) {
	0 -> if (mode6T) 2 else 1
	1 -> 2
	2 -> if (mode6T) 0 else 1
	3, 4 -> 0
	5 -> 3
	6 -> 4
	else -> 2
}

internal fun BackgroundReferenceEstimator.marginalRelVar9x9(
	lArr: DoubleArray,
	lOff: Int,
	mode6T: Boolean,
	outRelVar9: DoubleArray,
	work81A: DoubleArray,
	work81L: DoubleArray,
	work81Inv: DoubleArray,
	scratch9: DoubleArray,
) {
	for (i in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
		val iOff = i * 9
		for (j in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
			work81A[iOff + j] = 0.5 * (lArr[lOff + iOff + j] + lArr[lOff + j * 9 + i])
		}
	}
	for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) work81A[k * 9 + k] += 1e-4
	scratch9.fill(0.0)
	if (!IkMath.solveSpdCholeskyInPlace(9, work81A, scratch9, outRelVar9, work81L)) {
		outRelVar9.fill(1e4)
		return
	}
	// Invert lower-triangular Cholesky factor L_chol: column k stored at work81Inv[k * 9 + i]
	for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
		val colOff = k * 9
		for (i in 0 until k) work81Inv[colOff + i] = 0.0
		for (i in k until BackgroundReferenceEstimator.NUM_IMUS) {
			val iOff = i * 9
			var rhs = if (i == k) 1.0 else 0.0
			for (m in k until i) {
				rhs -= work81L[iOff + m] * work81Inv[colOff + m]
			}
			work81Inv[colOff + i] = rhs / work81L[iOff + i]
		}
	}
	for (k in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
		val p = slipRefNode(k, mode6T)
		val kOff = k * 9
		val pOff = p * 9
		val iStart = if (k < p) k else p
		var sumSq = 0.0
		for (i in iStart until BackgroundReferenceEstimator.NUM_IMUS) {
			val d = work81Inv[kOff + i] - work81Inv[pOff + i]
			sumSq += d * d
		}
		outRelVar9[k] = sumSq
	}
}

internal fun BackgroundReferenceEstimator.packSym9(m81: DoubleArray, dst: DoubleArray, off: Int) {
	var idx = off
	for (r in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
		val rOff = r * 9
		for (c in r until BackgroundReferenceEstimator.NUM_IMUS) {
			dst[idx++] = 0.5 * (m81[rOff + c] + m81[c * 9 + r])
		}
	}
}

internal fun BackgroundReferenceEstimator.unpackSym9(src: DoubleArray, off: Int, dst81: DoubleArray) {
	var idx = off
	for (r in 0 until BackgroundReferenceEstimator.NUM_IMUS) {
		val rOff = r * 9
		for (c in r until BackgroundReferenceEstimator.NUM_IMUS) {
			val v = src[idx++]
			dst81[rOff + c] = v
			dst81[c * 9 + r] = v
		}
	}
}

internal fun BackgroundReferenceEstimator.recordAbort(startSeq: Long, epoch: Long) {
	solvesAborted++
	diagSegmentsSolved = 0
	diagYawChainsSmoothed = 0
	diagArmFixBActiveMask = 0
	diagSlipCount = 0
	diagBumpCount = 0
	diagExitingStrapFrames = 0
	diagAbortedByOverwrite = isRingOverwritten(startSeq)
	diagAbortedByEpoch = solveEpoch.get() != epoch
}

internal fun BackgroundReferenceEstimator.finishTelemetry(
	wallStartNs: Long,
	paced: Boolean,
	tWinEnd: Double,
	tPubSec: Double,
	segmentsSolved: Int,
	yawChainsSmoothed: Int,
	armFixBActiveMask: Int,
	slipCount: Int,
	bumpCount: Int,
	exitingStrapFrames: Int,
) {
	val wallMs = (System.nanoTime() - wallStartNs) * 1e-6
	lastSolveWallMs = wallMs
	lastSolveCpuMs = if (paced) getPacer().totalWorkNs * 1e-6 else wallMs
	lastDutyCycle = if (paced) getPacer().dutyCycle() else 1.0
	lastPubLagSec = max(0.0, tWinEnd - tPubSec)
	diagSegmentsSolved = segmentsSolved
	diagYawChainsSmoothed = yawChainsSmoothed
	diagArmFixBActiveMask = armFixBActiveMask
	diagSlipCount = slipCount
	diagBumpCount = bumpCount
	diagExitingStrapFrames = exitingStrapFrames
	diagAbortedByOverwrite = false
	diagAbortedByEpoch = false
}

internal fun BackgroundReferenceEstimator.estimateSegDtMed(a: Arena, segSeq0: Long, nSeg: Int): Double {
	if (nSeg < 2) return 0.02
	val nSamp = min(BackgroundReferenceEstimator.SORT_BUF_CAP, nSeg - 1)
	val st = max(1, (nSeg - 1) / nSamp)
	var cnt = 0
	var i = 0
	while (i < nSeg - 1 && cnt < BackgroundReferenceEstimator.SORT_BUF_CAP) {
		val d = a.ringTSec[ringIdx(segSeq0 + i + 1)] - a.ringTSec[ringIdx(segSeq0 + i)]
		if (d in 1e-4..0.15) a.sortBuf[cnt++] = d
		i += st
	}
	return if (cnt > 0) IkMath.medianInPlace(a.sortBuf, cnt) else 0.02
}

internal fun BackgroundReferenceEstimator.hasNonZeroGram(g: DoubleArray): Boolean {
	for (i in g.indices) if (abs(g[i]) > 1e-12) return true
	return false
}

internal fun BackgroundReferenceEstimator.findCacheStartIdx(a: Arena, segSeq0: Long, nCache: Int, t0Abs: Double, targetRel: Double): Int {
	var lo = 0
	var hi = nCache
	while (lo < hi) {
		val mid = (lo + hi) ushr 1
		val tr = a.ringTSec[ringIdx(segSeq0 + (mid shl 1))] - t0Abs
		if (tr < targetRel) lo = mid + 1 else hi = mid
	}
	return lo
}

internal fun BackgroundReferenceEstimator.lowerBoundRingT(a: Arena, seq0: Long, n: Int, t0Abs: Double, targetRel: Double): Int {
	var lo = 0
	var hi = n
	while (lo < hi) {
		val mid = (lo + hi) ushr 1
		if ((a.ringTSec[ringIdx(seq0 + mid)] - t0Abs) < targetRel) lo = mid + 1 else hi = mid
	}
	return lo.coerceIn(0, max(0, n - 1))
}

internal fun BackgroundReferenceEstimator.upperBoundRingT(a: Arena, seq0: Long, n: Int, t0Abs: Double, targetRel: Double): Int {
	var lo = 0
	var hi = n
	while (lo < hi) {
		val mid = (lo + hi) ushr 1
		if ((a.ringTSec[ringIdx(seq0 + mid)] - t0Abs) <= targetRel) lo = mid + 1 else hi = mid
	}
	return lo
}

internal fun BackgroundReferenceEstimator.nearestGridLocalImpl(a: Arena, mOff: Int, mLen: Int, tRel: Double): Int {
	if (mLen <= 1) return 0
	var lo = 0
	var hi = mLen - 1
	while (lo < hi) {
		val mid = (lo + hi) ushr 1
		if (a.gridTG[mOff + mid] < tRel) lo = mid + 1 else hi = mid
	}
	if (lo > 0) {
		val d0 = abs(tRel - a.gridTG[mOff + lo - 1])
		val d1 = abs(tRel - a.gridTG[mOff + lo])
		if (d0 < d1) return lo - 1
	}
	return lo
}

internal fun BackgroundReferenceEstimator.interpGridYawRad(a: Arena, mOff: Int, mLen: Int, tRel: Double, k: Int): Double {
	if (mLen <= 0) return 0.0
	if (mLen == 1) return a.gridVec64[mOff * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_THSM + k]
	var lo = 0
	var hi = mLen - 1
	while (lo < hi) {
		val mid = (lo + hi) ushr 1
		if (a.gridTG[mOff + mid] < tRel) lo = mid + 1 else hi = mid
	}
	if (lo == 0) return a.gridVec64[mOff * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_THSM + k]
	val t0 = a.gridTG[mOff + lo - 1]
	val t1 = a.gridTG[mOff + lo]
	val th0 = a.gridVec64[(mOff + lo - 1) * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_THSM + k]
	val th1 = a.gridVec64[(mOff + lo) * BackgroundReferenceEstimator.GRID_VEC64_STRIDE + BackgroundReferenceEstimator.GV_THSM + k]
	val frac = ((tRel - t0) / max(1e-6, t1 - t0)).coerceIn(0.0, 1.0)
	return IkMath.wrapRad(th0 + frac * IkMath.wrapRad(th1 - th0))
}
